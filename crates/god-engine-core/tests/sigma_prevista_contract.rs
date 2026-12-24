//! La σ prevista con velas de una hora llena las anclas de más de una hora sólo donde el banco espectral
//! calla. Sin publicarla, el núcleo hace lo de siempre.
use god_engine_core::GodEngineCore;
use quantum_arena::GlobalArena;
use quantum_arena::spectral_tape::ANCLAS_PRONOSTICO;
use quantum_arena::state::SIGMA_PREVISTA_VIDA_MS;
use std::sync::atomic::Ordering::Relaxed;

const T0: u64 = 1_700_000_000_000;
/// La τ de las órdenes de la rama 11: 4,9 horas.
const TAU: f64 = 17_592_186.0;

fn trade(core: &mut GodEngineCore, t: u64) {
    let (px, bid, ask) = (100.0, 99.99, 100.01);
    core.process_event(
        0, true, false, false, px, 1.0, bid, ask, 5.0, 5.0, 0.0, 0.0, t, false, &[0.0; 54], false,
    );
}

fn nucleo() -> GodEngineCore {
    GodEngineCore::new(GlobalArena::build_in_own_stack(1_000.0))
}

#[test]
fn sin_publicar_no_cambia_nada() {
    let mut core = nucleo();
    trade(&mut core, T0);
    trade(&mut core, T0 + 1_000);
    let coin = &core.arena.coins[0];
    assert!(coin.sigma_forecast.iter().all(|s| s.load(Relaxed) == 0.0));
    assert_eq!(coin.sigma_forecast_at(TAU), None);
}

#[test]
fn publicada_la_usan_las_ordenes_de_horas_y_no_las_de_minutos() {
    let mut core = nucleo();
    core.arena.coins[0].publicar_sigma_prevista([0.008, 0.016, 0.032], T0);
    trade(&mut core, T0);
    trade(&mut core, T0 + 1_000);
    let coin = &core.arena.coins[0];
    for (i, sigma) in [(4, 0.008), (5, 0.016), (6, 0.032)] {
        let leida = coin
            .sigma_forecast_at(ANCLAS_PRONOSTICO[i])
            .expect("ancla llena");
        assert!((leida / sigma - 1.0).abs() < 1e-9, "ancla {i}: {leida}");
    }
    assert!((coin.sigma_forecast_at(TAU).expect("4,9 h") / 0.016 - 1.0).abs() < 1e-3);
    for tau in [30_000.0, 60_000.0, 1_099_512.0] {
        assert_eq!(coin.sigma_forecast_at(tau), None, "τ de {tau} ms");
    }
    // una moneda sin publicar no hereda la de otra
    assert_eq!(core.arena.coins[1].sigma_prevista_en_ancla(5, T0), 0.0);
}

#[test]
fn vieja_o_rota_no_se_usa() {
    let mut core = nucleo();
    core.arena.coins[0].publicar_sigma_prevista([0.008, 0.016, 0.032], T0);
    trade(&mut core, T0);
    assert!(core.arena.coins[0].sigma_forecast_at(TAU).is_some());
    for (rota, t) in [
        ([0.008, f64::NAN, 0.032], T0 + 1),
        ([0.0, 0.016, 0.032], T0 + 1),
        ([1.0; 3], 0),
    ] {
        core.arena.coins[0].publicar_sigma_prevista(rota, t);
    }
    assert_eq!(
        core.arena.coins[0].sigma_prevista_en_ancla(5, T0),
        0.016,
        "la buena sigue"
    );
    trade(&mut core, T0 + SIGMA_PREVISTA_VIDA_MS + 1);
    assert_eq!(core.arena.coins[0].sigma_forecast_at(TAU), None, "caducada");
}
