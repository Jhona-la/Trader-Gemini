pub mod birch_swinnerton_dyer;
pub mod bolsa_abierta;
pub mod bolsa_cerrada;
mod bosque;
pub mod cartera_junta;
pub mod cartera_seis;
pub mod chromodynamic_gauge_su3;
pub mod connes_spectral_geometry;
pub mod kahler_hodge;
pub mod maker;
pub mod momentum_booster;
pub mod multivariate_coint;
pub mod plazas;
pub mod prueba_reversion;
pub mod seis_entrena;
pub mod seis_red;
pub mod stat_arb;
pub mod types;
pub mod vecm_arbitrage;
pub mod yang_mills_gauge;

pub use birch_swinnerton_dyer::{
    bsd_hermite_c1, frobenius_trace_mod_p, legendre_symbol, BirchSwinnertonDyerEngine,
    BirchSwinnertonDyerMetrics, BSD_NUM_PRIMES, BSD_ODD_PRIMES,
};
pub use chromodynamic_gauge_su3::{
    AssetColorState, ChromodynamicGaugeSu3Engine, Su3GaugeParams, Su3GaugeReport, SU3_COLORS,
    SU3_GENERATORS,
};
pub use connes_spectral_geometry::{
    mat4_add, mat4_mul, mat4_trace, ConnesSpectralGeometryEngine, ConnesSpectralParams,
    ConnesSpectralReport, DiracGammaAlgebra, Matrix4c, C64, DIRAC_DIM,
};
pub use kahler_hodge::{KahlerHodgeEngine, KahlerHodgeMetrics, KahlerHodgeParams};
pub use multivariate_coint::MultivariateCointegrationEngine;
use omniscient_registry::OmniscientRegistry;
use std::sync::Arc;
pub use types::*;
pub use vecm_arbitrage::{ContinuousOrnsteinUhlenbeckSde, JohansenVecmEngine, VecmArbitrageParams};
pub use yang_mills_gauge::{YangMillsGaugeEngine, YangMillsParams};

pub trait QuantumStrategy: Send + Sync {
    fn name(&self) -> &str;

    /// Initializes and registers strategy-specific parameters in the OmniscientRegistry
    fn init(&mut self, registry: Arc<OmniscientRegistry>) -> Result<(), String>;

    /// Main entry point to evaluate the strategy state on a new tick/bar
    fn evaluate(&self) -> f64; // returns signal strength or alpha

    /// D-101 & D-111: Entrada multiactivo escopada por moneda y símbolo
    fn evaluate_for_coin(&self, _coin_id: usize, _symbol: &str) -> f64 {
        self.evaluate()
    }

    /// OLA Ω145: Declara si la estrategia es contextualmente elegible/operable para este activo en este tick.
    /// Si una estrategia requiere condiciones de datos o dimensionales no cumplidas (e.g. universo
    /// multiactivo N >= 3, feed spot síncrono, o inputs ausentes), devuelve `false`.
    /// Estrategias inoperables se excluyen del denominador de fuentes del ensamble (no diluyen
    /// artificialmente la convicción del consenso). Toda estrategia operable que decida abstenerse
    /// (emitiendo 0.0) mantiene `is_operable_for_coin == true` y sí diluye la convicción como
    /// abstención legítima de mercado.
    fn is_operable_for_coin(&self, _coin_id: usize, _symbol: &str) -> bool {
        true
    }

    /// Admisión fija a la calibración RMT y HEDGE. Sólo devuelve `false` para
    /// una voz de censo que permanece inoperable en todos los activos y ticks.
    fn participates_in_ensemble_calibration(&self) -> bool {
        true
    }

    /// GEOM2 (DQ-1): voto y operabilidad contextual en una sola evaluación.
    /// Permite a las estrategias reusar las lecturas del registro entre
    /// `evaluate_for_coin` e `is_operable_for_coin` dentro del mismo tick,
    /// sin lecturas duplicadas ni cambio de ámbito. La implementación por
    /// defecto reproduce exactamente la semántica del orquestador: el voto
    /// se evalúa siempre y `is_operable_for_coin` sólo se consulta cuando
    /// la salida es finita y |voto| <= 1e-9.
    fn evaluate_operable_for_coin(&self, coin_id: usize, symbol: &str) -> (f64, bool) {
        let output = self.evaluate_for_coin(coin_id, symbol);
        if !output.is_finite() {
            return (output, false);
        }
        let operable = output.abs() > 1e-9 || self.is_operable_for_coin(coin_id, symbol);
        (output, operable)
    }
}

#[cfg(test)]
mod geom2_tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    // GEOM2 DQ-1: la implementacion por defecto de
    // `evaluate_operable_for_coin` debe reproducir exactamente la semantica
    // del orquestador anterior: voto = evaluate_for_coin; si |voto|>1e-9 es
    // voto activo (operable sin consultar); si no, operable =
    // is_operable_for_coin; salida no finita => (voto, false) sin consultar.
    struct Mock {
        voto: f64,
        operable: bool,
        consultas: AtomicU32,
    }

    impl QuantumStrategy for Mock {
        fn name(&self) -> &str {
            "MockGeom2"
        }
        fn init(&mut self, _registry: Arc<OmniscientRegistry>) -> Result<(), String> {
            Ok(())
        }
        fn evaluate(&self) -> f64 {
            self.voto
        }
        fn is_operable_for_coin(&self, _coin_id: usize, _symbol: &str) -> bool {
            self.consultas.fetch_add(1, Ordering::Relaxed);
            self.operable
        }
    }

    #[test]
    fn dq1_default_reproduce_semantica_orquestador() {
        let votos = [
            0.0,
            1e-9,
            -1e-9,
            1e-10,
            0.5,
            -0.5,
            1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for voto in votos {
            for operable in [true, false] {
                let m = Mock {
                    voto,
                    operable,
                    consultas: AtomicU32::new(0),
                };
                let (v, o) = m.evaluate_operable_for_coin(1, "X");
                assert_eq!(v.to_bits(), voto.to_bits(), "voto {voto}");
                let esperado = if voto.is_finite() {
                    voto.abs() > 1e-9 || operable
                } else {
                    false
                };
                assert_eq!(o, esperado, "operable voto={voto} operable={operable}");
                let consultas_esperadas = u32::from(voto.is_finite() && voto.abs() <= 1e-9);
                assert_eq!(
                    m.consultas.load(Ordering::Relaxed),
                    consultas_esperadas,
                    "consultas voto={voto}"
                );
            }
        }
    }
}
