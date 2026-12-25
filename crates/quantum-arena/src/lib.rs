pub mod active_universe;
pub mod adaptive_quantiles;
pub mod atomic_float;
pub mod capital_entrada;
pub mod config;
pub mod continuous_spectral_portfolio;
pub mod dimensionable;
pub mod espectral_multiactivo;
pub mod evalues;
pub mod fee_schedule;
pub mod feed_health;
#[cfg(feature = "http")]
pub mod freno_binance;
pub mod genome;
pub mod genome_store;
pub mod horizon_policy;
pub mod mantenimiento;
#[cfg(feature = "http")]
pub mod net_multiplexer;
pub mod paths;
pub mod position;
pub mod protection_health;
pub mod quantum_phase;
pub mod reconexion_ws;
pub mod spectral_regime;
pub mod spectral_tape;
pub mod state;
#[cfg(feature = "http")]
pub mod symbol_ranker_engine;
pub mod symbol_registry;
pub mod symbols;
pub mod temporal_spectrum;
pub mod tick_source;
pub mod topological_persistence;
pub mod wasserstein_kantorovich;

// Re-exportamos los componentes principales
pub use adaptive_quantiles::{
    AdaptiveQuantileEngine, P2Quantile, RingQuantile, CAPACIDAD_VENTANA_CUANTIL,
    MUESTRAS_MADURAS_CUANTIL,
};
pub use atomic_float::AtomicF64;
pub use config::QuantumConfig;
pub use continuous_spectral_portfolio::{
    AssetSpectralAllocation, ContinuousPortfolioParams, ContinuousPortfolioReport,
    ContinuousSpectralPortfolioEngine, MAX_PORTFOLIO_ASSETS,
};
pub use espectral_multiactivo::{
    credibilidad_continua, familia_honesta, EspectralMultiactivo, EspectralMultiactivoParams,
    SnapshotParEscala,
};
pub use fee_schedule::{FeeSchedule, FeeScheduleError, SymbolFees};
pub use genome::{GenomeError, SuperGenotype};
#[cfg(feature = "http")]
pub use net_multiplexer::get_global_client;
pub use position::{Position, PositionManager};
pub use quantum_phase::{
    calcular_factor_cuantico, clasificar_fase, evaluar_fase_cuantica, FaseCuantica,
    QuantumCouplingParams, QuantumPhaseState,
};
pub use spectral_regime::{SpectralRegimeField, SpectralRegimeParams};
pub use state::GlobalArena;
pub use tick_source::TickEvent;
pub use topological_persistence::{
    MicroPoint3D, TopologicalMetrics, TopologicalPersistenceEngine, NUM_FILTRATION_SCALES,
    TOPOLOGICAL_WINDOW_CAP,
};
pub use wasserstein_kantorovich::{
    exact_empirical_w2_distance_8, wasserstein_hermite_c1, WassersteinKantorovichEngine,
    WassersteinKantorovichMetrics, WASSERSTEIN_HALF_CAP, WASSERSTEIN_WINDOW_CAP,
};
