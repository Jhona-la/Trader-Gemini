//! Consenso de las voces (`TG_CONSENSO=voces`): apagado, nadie nota nada;
//! encendido, la escala dominante no sustituye a las voces y los modelos sólo
//! pesan con acierto demostrado.
use god_engine_core::pesos_de_voces;
use omniscient_registry::OmniscientRegistry;
use quantum_arena::GlobalArena;
use signal_engine::orchestrator::{solo_voces_del_entorno, TensorVoteOrchestrator};
use std::sync::Arc;
use strategy_core::{QuantumStrategy, SignalType};

struct Voz(&'static str, f64);
impl QuantumStrategy for Voz {
    fn name(&self) -> &str {
        self.0
    }
    fn init(&mut self, _: Arc<OmniscientRegistry>) -> Result<(), String> {
        Ok(())
    }
    fn evaluate(&self) -> f64 {
        self.1
    }
}

/// Dos voces de acuerdo en comprar y una escala dominante operable que manda vender.
fn orquestador(voto: f64) -> TensorVoteOrchestrator {
    let arena = Arc::new(GlobalArena::new(1_000.0));
    for (k, v) in [
        ("consenso_espectral_dominante", -0.9),
        ("consenso_espectral_media", -0.9),
        ("consenso_espectral_tau", 60_000.0),
    ] {
        arena.registry.set_for_coin(0, k, v);
    }
    let mut o = TensorVoteOrchestrator::new(arena);
    o.try_add_strategy(Box::new(Voz("A", voto))).expect("voz A");
    o.try_add_strategy(Box::new(Voz("B", voto))).expect("voz B");
    o
}

#[test]
fn apagado_manda_la_escala_como_siempre() {
    let mut o = orquestador(0.9);
    o.fijar_solo_voces(false);
    let d = o.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
    assert_eq!(d.signal, SignalType::Short);
    assert!((d.net_confidence - 0.9).abs() < 1e-12);
    assert_eq!(d.expected_lifetime_ms, 60_000);
    assert_eq!(o.consenso_neto(0), 0.0, "apagado no publica nada");
}

#[test]
fn encendido_mandan_las_voces() {
    let mut o = orquestador(0.9);
    o.fijar_solo_voces(true);
    let d = o.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
    assert_eq!(d.signal, SignalType::Long, "las voces compran");
    assert!(o.consenso_neto(0) > 0.0);
    assert!((o.consenso_neto(0) - d.net_confidence).abs() < 1e-12);
}

/// El caso que debe fallar si el corte se colara en el consenso neto: un voto
/// débil no abre por la rama 11, pero la nota sí lo oye, con su signo.
#[test]
fn un_consenso_debil_no_abre_pero_se_oye() {
    let mut o = orquestador(-0.05);
    o.fijar_solo_voces(true);
    let d = o.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
    assert_eq!(d.signal, SignalType::Flat);
    assert!(o.consenso_neto(0) < 0.0, "neto {}", o.consenso_neto(0));
}

#[test]
fn sin_votos_el_consenso_neto_no_se_queda_viejo() {
    let mut o = orquestador(0.0);
    o.fijar_solo_voces(true);
    let d = o.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
    assert_eq!(d.signal, SignalType::Flat);
    assert_eq!(o.consenso_neto(0), 0.0);
    assert_eq!(o.consenso_neto(usize::MAX), 0.0, "moneda inexistente");
}

#[test]
fn solo_la_palabra_exacta_lo_enciende() {
    assert!(solo_voces_del_entorno(Some("voces")));
    assert!(solo_voces_del_entorno(Some(" voces ")));
    for v in [None, Some(""), Some("1"), Some("VOCES"), Some("todas")] {
        assert!(!solo_voces_del_entorno(v), "{v:?}");
    }
}

#[test]
fn los_modelos_pesan_solo_con_acierto_demostrado() {
    for z in [-3.0, 0.0, f64::NAN] {
        assert_eq!(pesos_de_voces(z), (0.1, 0.0, 0.9), "z={z}");
    }
    let (f, m, v) = pesos_de_voces(1.96);
    assert!((m - 0.45).abs() < 1e-3 && (v - 0.45).abs() < 1e-3 && f == 0.1);
    assert_eq!(pesos_de_voces(50.0), pesos_de_voces(2.5), "tope");
    for z in [-1.0, 0.3, 1.0, 1.9, 9.0] {
        let (f, m, v) = pesos_de_voces(z);
        assert!((f + m + v - 1.0).abs() < 1e-12);
    }
}
