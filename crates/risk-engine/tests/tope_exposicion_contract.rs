//! ARRANQUE-FRIO, arreglo 2 (r2, 2026-12-06):
//! `TG_APALANCAMIENTO_MAX_TAMANO` = L.
//! 1. Cota apagada = bit a bit identica al oraculo independiente de M en todo el flujo.
//! 2. La suma de nocionales abiertos mas la orden nueva no pasa de L*C, alineada a lote.
//! 3. El host acota la cantidad real por min(reserva, cota disponible, techo de envolvente)
//!    sin superar ninguno de los tres al precio de riesgo ni al de entrada, y veta si
//!    cae por debajo del minimo ejecutable (sin subir nunca el tamano).
//! 4. Configuracion invalida o no Unicode: falla cerrado.

use quantum_arena::GlobalArena;
use risk_engine::capital_regime::{effective_min_notional, micro_weight};
use risk_engine::kelly_envelope::RiskEnvelope;
use risk_engine::tope_exposicion::{
    acotar_cantidad_envio, decidir_con_lote, nocional_abierto_sin_ranura, DecisionCantidad,
    DecisionTope, RestriccionEnvio, TopeExposicion,
};
use risk_engine::{RiskEngine, ValidatedOrder, REJECT_NAMES};
use signal_engine::{SignalIntent, SignalType};
use std::sync::{atomic::Ordering::Relaxed, Arc, Mutex, Once};

static SERIAL: Mutex<()> = Mutex::new(());
const MINIMO: f64 = 5.0;
const PRECIO: f64 = 100.0;

// Oraculo independiente de M (commit 39d04470242ce3babacc0f4593a68c5dda10c4af)
// en fixture determinista racional sin funciones trascendentes:
// - `arena(50.0, 1.0)` con `global_leverage = 1.0`, `trade_count = 0`, `step_size = 0.001`,
//   `min_notional = 5.0`, `current_price = 100.0`, `tp_price_target = 102.0`, `sl_price_target = 99.0`:
//   `safe_min_notional = (51.0 * 0.001) * 100.0 = 0x4014666666666667`,
//   `volume_usd = safe_min_notional * 1.0005 = 0x40146902de00d1b7`, `leverage = 1.0`,
//   `tp_target = 102.0`, `sl_target = 99.0`.
const M_ORACULO_SONDA_VOLUMEN_BITS: u64 = 0x4014_6902_de00_d1b7;
const M_ORACULO_SONDA_LEV_BITS: u64 = 0x3ff0_0000_0000_0000;
const M_ORACULO_TP_BITS: u64 = 0x4059_8000_0000_0000;
const M_ORACULO_SL_BITS: u64 = 0x4058_c000_0000_0000;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn registro() {
    static R: Once = Once::new();
    R.call_once(|| {
        quantum_arena::symbol_registry::update_registry(
            [
                ("BTCUSDT", 0.001, 0.01, 0.001, MINIMO),
                ("ETHUSDT", 0.001, 0.01, 0.001, MINIMO),
                ("SOLUSDT", 0.001, 0.01, 0.001, MINIMO),
                ("BNBUSDT", 0.01, 0.01, 0.01, MINIMO),
            ]
            .iter()
            .map(
                |&(s, step, tick, mq, mn)| quantum_arena::symbol_registry::SymbolSpec {
                    symbol: s.into(),
                    step_size: step,
                    tick_size: tick,
                    min_qty: mq,
                    min_notional: mn,
                    max_leverage: 20,
                    maker_fee: 0.0002,
                    taker_fee: 0.0004,
                    is_shadow: false,
                },
            )
            .collect(),
        )
    });
}

fn arena(capital: f64, atr: f64) -> Arc<GlobalArena> {
    registro();
    let a = GlobalArena::build_in_own_stack(capital);
    for coin in &a.coins[0..4] {
        coin.current_price.store(PRECIO, Relaxed);
        coin.current_atr.store(atr, Relaxed);
        coin.hurst_exponent.store(0.5, Relaxed);
    }
    a.coins[3].current_price.store(600.0, Relaxed);
    a.coins[3].current_atr.store(6.0, Relaxed);
    a.config.sl_atr_mult_btc.store(1.0, Relaxed);
    a.config.sl_atr_multiplier.store(1.0, Relaxed);
    a.config.tp_rr_ratio_btc.store(2.0, Relaxed);
    a.config.latency_penalty_ms.store(0.0, Relaxed);
    a.config.live_taker_fee.store(0.0004, Relaxed);
    a.config.base_slippage_floor.store(0.00001, Relaxed);
    a.config.global_max_drawdown.store(0.5, Relaxed);
    a.config.kelly_clamp_min.store(0.01, Relaxed);
    a.config.kelly_clamp_max.store(0.25, Relaxed);
    a.config.global_correlation_threshold.store(0.5, Relaxed);
    a.riesgo_por_operacion.store(1e-4, Relaxed);
    a
}

fn con_historial(a: &GlobalArena, coin: usize) {
    let m = &a.coins[coin].metrics;
    m.trade_count.store(100, Relaxed);
    m.win_rate.store(0.75, Relaxed);
    m.gross_wins.store(200.0, Relaxed);
    m.gross_losses.store(100.0, Relaxed);
    m.profit_factor.store(2.0, Relaxed);
    m.kelly_fraction.store(0.15, Relaxed);
}

fn abrir(a: &GlobalArena, coin: usize, slot: usize, nocional: f64) {
    let p = &a.coins[coin].positions.slots()[slot];
    let px = a.coins[coin].current_price.load(Relaxed);
    p.open(true, px, nocional / px, 1.0, 1_000, px * 1.02, px * 0.99);
    assert!(p.is_open());
}

fn larga() -> SignalIntent {
    SignalIntent {
        signal: SignalType::Long,
        confidence: 0.9,
        win_probability: 0.60,
        expected_duration_ms: 60_000,
        ..SignalIntent::default()
    }
}

fn larga_objetivos_explicitos() -> SignalIntent {
    SignalIntent {
        signal: SignalType::Long,
        confidence: 0.9,
        win_probability: 0.60,
        expected_duration_ms: 60_000,
        tp_price_target: 102.0,
        sl_price_target: 99.0,
        ..SignalIntent::default()
    }
}

fn evaluar_con(
    motor: RiskEngine,
    a: &GlobalArena,
    coin: usize,
    intent: &SignalIntent,
) -> Result<ValidatedOrder, &'static str> {
    let mut motor = motor;
    let o = motor.evaluate_quantum_order(coin, intent, a);
    if o.signal == SignalType::Flat {
        Err(risk_engine::ultimo_rechazo().map_or("sin motivo", |i| REJECT_NAMES[i]))
    } else {
        Ok(o)
    }
}

fn evaluar(
    motor: RiskEngine,
    a: &GlobalArena,
    coin: usize,
) -> Result<ValidatedOrder, &'static str> {
    evaluar_con(motor, a, coin, &larga())
}

fn nocional(o: &ValidatedOrder) -> f64 {
    o.volume_usd * o.leverage
}

fn motor(capital: f64, tope: TopeExposicion) -> RiskEngine {
    RiskEngine::new(capital).con_tope_exposicion(tope)
}

/// Paridad bit a bit contra el oraculo independiente de M cuando la cota esta apagada,
/// incluida la frontera de la envolvente en N=10 (`micro_weight(50, 5) == 0 => veto`),
/// junto al control activo con L = 1 que si recorta el historial.
#[test]
fn tope_apagado_coincide_con_oraculo_m_y_l1_muerde() {
    let _g = serial();
    assert_eq!(
        TopeExposicion::desde_entorno(),
        TopeExposicion::Apagado,
        "la variable no debe estar definida en el entorno de prueba"
    );

    // 1. Oraculo de M sobre la sonda en fixture racional determinista.
    let a_sonda = arena(50.0, 1.0);
    a_sonda.config.global_leverage.store(1.0, Relaxed);
    let sonda_m = evaluar_con(
        RiskEngine::new(50.0),
        &a_sonda,
        0,
        &larga_objetivos_explicitos(),
    )
    .expect("la sonda de M pasa");
    assert_eq!(sonda_m.volume_usd.to_bits(), M_ORACULO_SONDA_VOLUMEN_BITS);
    assert_eq!(sonda_m.leverage.to_bits(), M_ORACULO_SONDA_LEV_BITS);
    assert_eq!(sonda_m.tp_target.to_bits(), M_ORACULO_TP_BITS);
    assert_eq!(sonda_m.sl_target.to_bits(), M_ORACULO_SL_BITS);

    // 2. Oraculo de M sobre frontera N=10 en envolvente sin ventaja (40 cierres neutros): veta.
    assert_eq!(micro_weight(50.0, MINIMO), 0.0);
    let mut env = RiskEnvelope::new();
    env.posterior.alpha = 20.0;
    env.posterior.beta = 20.0;
    let (env_lev_n10, operable_n10) =
        env.max_leverage_spectral(50.0, 0.005, MINIMO, 0.85, 10.0, 1.0, 1.0);
    assert!(!operable_n10, "en M, N=10 sin ventaja veta");
    assert_eq!(env_lev_n10.to_bits(), 0.0_f64.to_bits());

    // 3. Control activo: con historial y 40 USD abiertos, Apagado iguala al maximo libre (~45 USD*L)
    // mientras L = 1 recorta estrictamente a <= disponible (10 USD).
    let a_hist = arena(50.0, 0.5);
    con_historial(&a_hist, 0);
    con_historial(&a_hist, 1);
    abrir(&a_hist, 1, 0, 40.0);
    let libre = evaluar(motor(50.0, TopeExposicion::Apagado), &a_hist, 0).expect("libre pasa");
    assert!(
        nocional(&libre) > 10.0,
        "libre debe exceder 10 USD para que L=1 muerda"
    );
    let l1 = evaluar(motor(50.0, TopeExposicion::Activo(1.0)), &a_hist, 0).expect("L=1 pasa");
    assert!(
        (nocional(&l1) - 10.0).abs() <= 1e-9,
        "L=1 debe recortar a 10 USD: {}",
        nocional(&l1)
    );
}

/// Con L = 1, 3 y 5: la suma de nocionales abiertos mas la orden nueva no pasa de L*C.
#[test]
fn tope_l_1_3_5_acota_la_suma_de_nocionales() {
    let _g = serial();
    let capital = 50.0;
    for abierto in [0.0, 20.0, 40.0] {
        for l in [1.0, 3.0, 5.0] {
            let a = arena(capital, 0.5);
            con_historial(&a, 0);
            con_historial(&a, 1);
            if abierto > 0.0 {
                abrir(&a, 1, 0, abierto);
            }
            let libre = evaluar(motor(capital, TopeExposicion::Apagado), &a, 0).expect("pasa");
            let r = evaluar(motor(capital, TopeExposicion::Activo(l)), &a, 0);
            let disponible = l * capital - abierto;
            let esperado = nocional(&libre).min(disponible);
            if esperado < (MINIMO + 0.1) {
                assert_eq!(r.map(|o| nocional(&o)), Err("tope_exposicion"));
                continue;
            }
            let o = r.expect("cabe");
            assert!(
                abierto + nocional(&o) <= l * capital * (1.0 + 1e-12),
                "suma > L*C"
            );
            assert!(
                (nocional(&o) - esperado).abs() <= 1e-9 * esperado,
                "{} vs {esperado}",
                nocional(&o)
            );
            assert_eq!(o.leverage, libre.leverage, "el apalancamiento no cambia");
            assert_eq!(
                o.sl_target.to_bits(),
                libre.sl_target.to_bits(),
                "el stop no cambia"
            );
        }
    }
}

/// La orden recortada bajo la orden minima del simbolo se veta: no se sube al minimo.
/// Con L = 1, 50 USD y 46 abiertos quedan 4 USD < 5,1.
#[test]
fn tope_recortada_bajo_el_minimo_se_veta() {
    let _g = serial();
    let a = arena(50.0, 0.5);
    con_historial(&a, 0);
    con_historial(&a, 1);
    abrir(&a, 1, 0, 46.0);
    assert!(
        evaluar(motor(50.0, TopeExposicion::Apagado), &a, 0).is_ok(),
        "control: sin tope pasa"
    );
    assert_eq!(
        evaluar(motor(50.0, TopeExposicion::Activo(1.0)), &a, 0).map(|o| nocional(&o)),
        Err("tope_exposicion")
    );
}

/// Disponible exactamente en el minimo ejecutable pasa; un step debajo o lote grueso
/// incompatible con la cota devuelve `tope_exposicion` antes de reservar.
#[test]
fn tope_disponible_exacto_en_el_minimo_y_lote_grueso() {
    let _g = serial();
    let a = arena(50.0, 0.5);
    con_historial(&a, 0);
    con_historial(&a, 1);
    let min_btc = (51.0_f64 * 0.001) * PRECIO;
    let abierto_exacto = 50.0 - min_btc;
    abrir(&a, 1, 0, abierto_exacto);
    let ok = evaluar(motor(50.0, TopeExposicion::Activo(1.0)), &a, 0).expect("minimo exacto cabe");
    assert!(
        (nocional(&ok) - 5.1).abs() <= 1e-9,
        "recorte exacto al minimo: {}",
        nocional(&ok)
    );

    // Un paso por debajo (abierto = 45.0 => disponible = 5.0 < 5.1): veto antes de reservar.
    let a_bajo = arena(50.0, 0.5);
    con_historial(&a_bajo, 0);
    con_historial(&a_bajo, 1);
    abrir(&a_bajo, 1, 0, 45.0);
    assert_eq!(
        evaluar(motor(50.0, TopeExposicion::Activo(1.0)), &a_bajo, 0).map(|o| nocional(&o)),
        Err("tope_exposicion")
    );

    // Lote grueso (BNBUSDT a 600 USD, step 0.01 => 6.0 USD min) con disponible 5.5 USD => veto antes de reservar.
    let a_bnb = arena(50.0, 0.5);
    con_historial(&a_bnb, 3);
    let veto_bnb = evaluar(motor(50.0, TopeExposicion::Activo(5.5 / 50.0)), &a_bnb, 3);
    assert_eq!(veto_bnb.map(|o| nocional(&o)), Err("tope_exposicion"));

    // Con disponible 11.5 USD en BNB (step 0.01 a 600), el recorte en riesgo baja al multiplo de lote (6.0 USD).
    let rec_bnb = evaluar(motor(50.0, TopeExposicion::Activo(11.5 / 50.0)), &a_bnb, 3)
        .expect("un lote de 6.0 cabe en 11.5");
    assert!(
        (nocional(&rec_bnb) - 6.0).abs() <= 1e-9,
        "debe alinear al lote 6.0: {}",
        nocional(&rec_bnb)
    );
}

/// Valor invalido, cero, negativo o no Unicode => falla cerrado: ni la sonda entra.
#[test]
fn tope_invalido_falla_cerrado() {
    let _g = serial();
    for valor in ["0", "-3", "abc", "", "1_0"] {
        let tope = TopeExposicion::desde_valor(Some(valor));
        assert_eq!(tope, TopeExposicion::Invalido);
        let a = arena(50.0, 1.0);
        assert!(
            evaluar(motor(50.0, TopeExposicion::Apagado), &a, 0).is_ok(),
            "control"
        );
        assert_eq!(
            evaluar(motor(50.0, tope), &a, 0).map(|o| nocional(&o)),
            Err("tope_exposicion"),
            "{valor:?}"
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let tope = TopeExposicion::desde_valor_os(Some(std::ffi::OsStr::from_bytes(&[0xff])));
        assert_eq!(tope, TopeExposicion::Invalido);
        let a = arena(50.0, 1.0);
        assert_eq!(
            evaluar(motor(50.0, tope), &a, 0).map(|o| nocional(&o)),
            Err("tope_exposicion")
        );
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStringExt;
        let os = std::ffi::OsString::from_wide(&[0xD800]);
        let tope = TopeExposicion::desde_valor_os(Some(os.as_os_str()));
        assert_eq!(tope, TopeExposicion::Invalido);
        let a = arena(50.0, 1.0);
        assert_eq!(
            evaluar(motor(50.0, tope), &a, 0).map(|o| nocional(&o)),
            Err("tope_exposicion")
        );
    }
}

/// La sonda de 5,1 USD cabe con cualquier L >= 1 y no cambia respecto al modo libre.
#[test]
fn tope_no_toca_la_sonda() {
    let _g = serial();
    for l in [1.0, 3.0, 5.0] {
        let a = arena(50.0, 1.0);
        let libre = evaluar(motor(50.0, TopeExposicion::Apagado), &a, 0).expect("pasa");
        let o = evaluar(motor(50.0, TopeExposicion::Activo(l)), &a, 0).expect("pasa");
        assert_eq!(o.volume_usd.to_bits(), libre.volume_usd.to_bits());
    }
}

/// Integracion nucleo -> reserva en arena -> host (`nocional_abierto_sin_ranura` +
/// `acotar_cantidad_envio`): la propia ranura abierta no se doble cuenta, la cantidad
/// reservada queda acotada por min(reserva, cota, techo de sonda), y cuando el precio
/// de entrada o el paso impiden respetar el techo sin caer bajo minimo el host veta.
#[test]
fn tope_integracion_reserva_y_veto_del_host() {
    let _g = serial();
    // 1. Posicion previa en moneda 1 (20 USD) + reserva en moneda 0 (0.20 BTC = 20 USD).
    // Cota L=1 con 50 USD => disponible ajeno = 30 USD; envolvente con sonda 5 USD => manda 5 USD.
    let a = arena(50.0, 1.0);
    abrir(&a, 1, 0, 20.0);
    abrir(&a, 0, 0, 20.0); // simula ranura recien reservada del propio envio (coin 0, slot 0)
    let ajeno = nocional_abierto_sin_ranura(&a, 0, 0);
    assert!(
        (ajeno - 20.0).abs() <= 1e-12,
        "no debe doble-contar ranura propia: {ajeno}"
    );

    let d_sonda = acotar_cantidad_envio(RestriccionEnvio {
        tope: TopeExposicion::Activo(1.0),
        capital: 50.0,
        nocional_abierto: ajeno,
        qty_reservada: 0.20,
        precio_riesgo: 100.0,
        precio_entrada: 100.0,
        techo_envolvente: Some(5.0),
        step_size: 0.001,
        min_qty: 0.001,
        min_notional: effective_min_notional(MINIMO),
    });
    assert_eq!(d_sonda, DecisionCantidad::Recortar(0.05));

    // 2. Precio de marcado 102 y de entrada 99.8, lote 0.01, cota 5.1 USD: el nucleo aprobo 5.1
    // en marcado (0.05*102), la reserva al precio de entrada subio a 0.06 (= 5.988 entrada / 6.12 marca).
    // El host acota y, al no caber un lote valido bajo 5.1 con entrada*q >= 5.0, veta antes del envio.
    let d_veto = acotar_cantidad_envio(RestriccionEnvio {
        tope: TopeExposicion::Activo(5.1 / 50.0),
        capital: 50.0,
        nocional_abierto: 0.0,
        qty_reservada: 0.06,
        precio_riesgo: 102.0,
        precio_entrada: 99.8,
        techo_envolvente: None,
        step_size: 0.01,
        min_qty: 0.01,
        min_notional: effective_min_notional(MINIMO),
    });
    assert_eq!(d_veto, DecisionCantidad::Vetar);

    // 3. Caso de lote compatible en riesgo (11.5 USD, BNB 600 USD, step 0.01) tras decidir_con_lote:
    // decidir_con_lote recorta a 6.0 USD y acotar_cantidad_envio conserva exactamente 0.01 BNB (6.0 <= 11.5).
    let d_riesgo = decidir_con_lote(
        TopeExposicion::Activo(11.5 / 50.0),
        20.0,
        0.0,
        50.0,
        600.0,
        0.01,
        0.01,
        6.0,
    );
    assert_eq!(d_riesgo, DecisionTope::Recortar(6.0));
    let d_host = acotar_cantidad_envio(RestriccionEnvio {
        tope: TopeExposicion::Activo(11.5 / 50.0),
        capital: 50.0,
        nocional_abierto: 0.0,
        qty_reservada: 0.01,
        precio_riesgo: 600.0,
        precio_entrada: 600.0,
        techo_envolvente: None,
        step_size: 0.01,
        min_qty: 0.01,
        min_notional: 5.0,
    });
    assert_eq!(d_host, DecisionCantidad::SinCambio);
}

/// Revalida el lote despues del mismo redondeo que ejecuta la ruta IOC: nunca
/// serializa un lote que exceda reserva/cota o quede bajo el minimo ejecutable.
#[test]
fn tope_redondeo_ioc_nunca_excede_reserva_cota_o_cae_bajo_minimo() {
    let _g = serial();

    let entrada = 5.1 / 0.05099999999;
    let snap = acotar_cantidad_envio(RestriccionEnvio {
        tope: TopeExposicion::Activo(50.0 - 44.9),
        capital: 50.0,
        nocional_abierto: 0.0,
        qty_reservada: 0.05099999999,
        precio_riesgo: entrada,
        precio_entrada: entrada,
        techo_envolvente: None,
        step_size: 0.001,
        min_qty: 0.001,
        min_notional: 5.0,
    });
    assert_eq!(snap, DecisionCantidad::Recortar(0.05));

    let bajo_minimo = acotar_cantidad_envio(RestriccionEnvio {
        tope: TopeExposicion::Activo(5.25 / 50.0),
        capital: 50.0,
        nocional_abierto: 0.0,
        qty_reservada: 0.051,
        precio_riesgo: 100.0,
        precio_entrada: 100.0,
        techo_envolvente: None,
        step_size: 0.02,
        min_qty: 0.02,
        min_notional: 5.0,
    });
    assert_eq!(bajo_minimo, DecisionCantidad::Vetar);

    let lote_positivo = acotar_cantidad_envio(RestriccionEnvio {
        tope: TopeExposicion::Activo(6.25 / 50.0),
        capital: 50.0,
        nocional_abierto: 0.0,
        qty_reservada: 0.061,
        precio_riesgo: 100.0,
        precio_entrada: 100.0,
        techo_envolvente: None,
        step_size: 0.02,
        min_qty: 0.02,
        min_notional: 5.0,
    });
    assert_eq!(lote_positivo, DecisionCantidad::Recortar(0.06));
}
