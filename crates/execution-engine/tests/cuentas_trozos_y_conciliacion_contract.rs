//! Un objetivo que espera en el libro se puede llenar en varios trozos, con la conciliación de cada minuto por
//! medio. La ranura baja entonces a lo que queda: cada trozo tiene que seguir teniendo su parte de la comisión
//! de entrada, y entre todos, la que se pagó y ni un céntimo más.

use execution_engine::client::BinanceClient;
use execution_engine::order_registry::OrderRegistry;
use execution_engine::reconciliation::{reconcile_arena_checked, PositionRiskEntry};
use execution_engine::trade_accounting::{anticipar_par, BracketClose};
use execution_engine::user_data_stream::{AccountSink, RemotePosition, UserDataStreamer};
use quantum_arena::{position::PositionHorizon, symbol_registry, symbols, GlobalArena};
use std::sync::{atomic::Ordering, Arc, Mutex};

const T0: u64 = 1_798_170_000_000;
static UNA: Mutex<()> = Mutex::new(());

#[derive(Default)]
struct Cierres(Mutex<Vec<BracketClose>>);
impl AccountSink for Cierres {
    fn on_capital(&self, _: f64) {}
    fn on_positions(&self, _: &[RemotePosition]) {}
    fn on_bracket_close(&self, c: &BracketClose) {
        self.0.lock().unwrap().push(c.clone());
    }
}

/// Un trozo: orden, tipo, cantidad, acumulado y segundos desde la entrada.
type Trozo = (u64, &'static str, f64, f64, u64);

fn comisiones(ranuras: usize, trozos: &[Trozo]) -> Vec<Option<f64>> {
    let c = cierres(ranuras, None, trozos);
    c.iter().map(|c| c.comision_entrada_usdt).collect()
}

/// `ranuras` largos de 0,004 a 60.000 con 0,12 de comisión; entre trozo y trozo, una conciliación. Con `par`, lo que se
/// llena es su parada, y el objetivo es el paciente.
fn cierres(ranuras: usize, par: Option<&str>, trozos: &[Trozo]) -> Vec<BracketClose> {
    let _una = UNA.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var(
        "TG_OBJETIVO_PACIENTE",
        if par.is_some() { "1" } else { "0" },
    );
    symbol_registry::update_registry(vec![symbol_registry::get_official_binance_spec("BTCUSDT")]);
    symbols::update_dynamic_universe(vec!["BTCUSDT".to_string()]);
    let arena = GlobalArena::build_in_own_stack(1_000.0);
    for i in 0..ranuras {
        let p = arena.coins[0].positions.get_slot(i);
        assert!(p.open_with_fee(
            true,
            60_000.0,
            0.004,
            24.0,
            T0,
            61_000.0,
            59_000.0,
            PositionHorizon::Continuous,
            0.6,
            0.6,
            0.12,
        ));
        p.exchange_confirmed.store(true, Ordering::Release);
        if let Some(par) = par {
            let reserva = (i, p.generation.load(Ordering::Acquire));
            anticipar_par(
                &arena.coins[0].positions,
                "BTCUSDT",
                true,
                reserva,
                par,
                true,
            );
        }
    }
    let cierres = Arc::new(Cierres::default());
    let flujo = UserDataStreamer::new(
        BinanceClient::new(String::new(), true),
        Arc::new(OrderRegistry::new()),
    )
    .with_sink(cierres.clone())
    .with_arena(arena.clone());
    let mut queda = 0.004 * ranuras as f64;
    for (n, (orden, tipo, cantidad, acumulado, segundos)) in trozos.iter().enumerate() {
        let ms = T0 + segundos * 1_000;
        let id = par.map_or(format!("wdTP_GTX_{orden}"), |par| format!("{par}_SL"));
        let aviso = serde_json::json!({"e":"ORDER_TRADE_UPDATE","E":ms,"o":{"s":"BTCUSDT",
            "c":id,"S":"SELL","ps":"LONG","o":tipo,"x":"TRADE","X":"PARTIALLY_FILLED",
            "i":orden,"q":"0.004","l":cantidad.to_string(),"z":acumulado.to_string(),"L":"61000","n":"0.01",
            "N":"USDT","T":ms,"t":n + 1}});
        flujo.dispatch(aviso.to_string().as_bytes());
        queda -= cantidad;
        let r = reconcile_arena_checked(
            &[PositionRiskEntry {
                symbol: "BTCUSDT".into(),
                position_amt: queda,
                entry_price: 60_000.0,
                unrealized_pnl: 0.0,
                liquidation_price: 0.0,
                precio_marca: 61_000.0,
                leverage: 10.0,
                position_side: "LONG".into(),
                update_time: ms,
            }],
            &arena,
            ms + 1,
        );
        assert!(ranuras > 1 || r.unresolved.is_empty());
    }
    let cierres = cierres.0.lock().unwrap();
    assert_eq!(cierres.len(), trozos.len());
    cierres.clone()
}

fn pagado(c: &[Option<f64>]) -> f64 {
    c.iter()
        .map(|c| c.expect("cada trozo lleva su comisión de entrada"))
        .sum()
}

#[test]
fn un_objetivo_en_dos_trozos_reparte_la_comision_que_se_pago() {
    let c = comisiones(
        1,
        &[
            (8, "LIMIT", 0.001, 0.001, 30),
            (8, "LIMIT", 0.003, 0.004, 90),
        ],
    );
    assert!((pagado(&c) - 0.12).abs() < 1e-12, "{c:?}");
}

#[test]
fn si_el_stop_cierra_el_resto_no_paga_la_comision_del_primer_trozo() {
    let c = comisiones(
        1,
        &[
            (8, "LIMIT", 0.001, 0.001, 30),
            (9, "STOP_MARKET", 0.003, 0.003, 90),
        ],
    );
    assert!((pagado(&c) - 0.12).abs() < 1e-12, "{c:?}");
}

/// El caso que debe fallar: el acumulado de la parada ya no cabe en lo que dejó la conciliación, y su último trozo se queda sin
/// precio ni comisión de entrada.
#[test]
fn una_parada_en_dos_trozos_tampoco_pierde_su_entrada() {
    let trozos = [
        (9, "STOP_MARKET", 0.001, 0.001, 30),
        (9, "STOP_MARKET", 0.003, 0.004, 90),
    ];
    let c = cierres(1, Some("CONT_oco_7"), &trozos);
    assert!(c.iter().all(|c| c.entry_price == 60_000.0), "{c:?}");
    let c: Vec<_> = c.iter().map(|c| c.comision_entrada_usdt).collect();
    assert!((pagado(&c) - 0.12).abs() < 1e-12, "{c:?}");
}

#[test]
fn con_dos_entradas_abiertas_del_mismo_lado_no_se_adivina() {
    let c = comisiones(
        2,
        &[
            (9, "STOP_MARKET", 0.004, 0.004, 30),
            (9, "STOP_MARKET", 0.004, 0.008, 31),
        ],
    );
    assert_eq!(c, [None, None]);
}
