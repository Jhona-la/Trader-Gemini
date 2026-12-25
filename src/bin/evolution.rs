use backtest_engine::booktick_replay::{medir_ventana, ReplayStats};
use chrono::{DateTime, Utc};
use god_engine_core::ml_inference::NanoForest;
use quantum_arena::genome::SuperGenotype as Genotype;
use std::fs::File;
use std::time::Instant;

use std::sync::atomic::{AtomicU64, Ordering};

static RNG_STATE: AtomicU64 = AtomicU64::new(0);

/// xorshift64 PRNG — fast, well-distributed, no correlation between calls
fn random_f64(min: f64, max: f64) -> f64 {
    let mut s = RNG_STATE.fetch_add(1, Ordering::Relaxed).wrapping_add(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64,
    );
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    RNG_STATE.store(s, Ordering::Relaxed);
    let norm = (s as f64) / (u64::MAX as f64); // [0.0, 1.0)
    min + norm * (max - min)
}

fn main() {
    // GodEngineCore necesita stack grande — el hilo main de Rust solo tiene
    // 2MB y process_event con su anidamiento desborda en backtests largos.
    let child = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(evolve_main)
        .expect("spawn evolution worker");
    match child.join() {
        Ok(()) => {}
        Err(e) => {
            eprintln!("❌ evolution worker panic: {:?}", e);
            std::process::exit(1);
        }
    }
}

fn promovible(seleccion: &ReplayStats, validacion: &ReplayStats) -> bool {
    seleccion.aprueba() && validacion.aprueba() && validacion.trades >= 15
}

fn evolve_main() {
    let args: Vec<String> = std::env::args().collect();
    let mut symbol = "BTCUSDT".to_string();
    let mut initial_capital = 0.0;

    for i in 1..args.len() {
        if args[i] == "--symbol" && i + 1 < args.len() {
            symbol = args[i + 1].clone();
        } else if let Ok(parsed_bal) = args[i].parse::<f64>() {
            if parsed_bal > 0.0 && parsed_bal.is_finite() {
                initial_capital = parsed_bal;
            }
        }
    }

    // GLM-179 (§25, CL-15): sin capital no hay simulación — el «fallback
    // inteligente» de $13.00 del FIX #1528 ERA el hardcode prohibido por el
    // operador. CLI (número posicional válido) → INITIAL_CAPITAL → exit(2).
    if initial_capital <= 0.0 || !initial_capital.is_finite() {
        initial_capital = quantum_arena::capital_entrada::exigir_inicial();
    }

    println!("============================================================");
    println!("🌌 RUST QUANTUM EVOLUTION ENGINE (SIMULATED ANNEALING)");
    println!("============================================================");

    // --file admite directamente un tramo del conversor junto a su manifiesto L1.
    let file_path = args
        .windows(2)
        .find(|p| p[0] == "--file")
        .map(|p| p[1].clone())
        .unwrap_or_else(|| format!("data/{}_ticks.bin", symbol));
    let file = match File::open(&file_path) {
        Ok(f) => f,
        Err(_) => {
            println!("❌ Failed to open data file: {}", file_path);
            return;
        }
    };

    // FIX #1529: Mapeo MMAP seguro sin expect
    let mmap = match unsafe { memmap2::MmapOptions::new().map(&file) } {
        Ok(m) => m,
        Err(e) => {
            println!("❌ Failed to mmap file {}: {}", file_path, e);
            return;
        }
    };

    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    struct BinTick {
        pub timestamp: u64,
        pub bid_price: f64,
        pub ask_price: f64,
        pub bid_qty: f64,
        pub ask_qty: f64,
    }

    // LG-15: los registros empiezan tras la cabecera de 8 B del tape.
    let (_origen, cuerpo) = match backtest_engine::tick_replayer::try_cuerpo_de_ticks(&mmap) {
        Ok(cinta) => cinta,
        Err(e) => {
            eprintln!("❌ cuerpo de ticks rechazado: {e}");
            std::process::exit(1);
        }
    };
    let bytes_len = cuerpo.len();
    let tick_size = std::mem::size_of::<BinTick>();
    let original_len = bytes_len / tick_size;

    let max_ticks = 300_000;
    let offset = if original_len > max_ticks {
        original_len - max_ticks
    } else {
        0
    };
    let len = original_len - offset;

    if len == 0 {
        println!("❌ No data loaded or file is empty.");
        return;
    }

    // RA-OOS-F01: validar soporte estructural ANTES de activar modelos,
    // consultar FRED, ensayar o promover. No cambia el split ni añade un
    // mínimo de aprendizaje: dos segmentos presentes no acreditan calidad.
    let requested_train_len = (len as f64 * 0.7) as usize;
    let train_len = match backtest_engine::oos_context::validate_is_oos_split(
        len,
        requested_train_len,
    ) {
        Ok(split) => split,
        Err(reason) => {
            eprintln!(
                "❌ Evolution dataset rejected: {:?} (ticks={}, IS={}, OOS={}). No trials or promotion performed.",
                reason, len, requested_train_len, len.saturating_sub(requested_train_len)
            );
            return;
        }
    };

    let path = format!("models/{}_MOTOR.json", symbol);
    if let Err(_) = NanoForest::load_global(&format!("{}_MOTOR", symbol), &path) {
        println!(
            "⚠️ Failed to load NanoForest from {}. It might not exist yet.",
            path
        );
    } else {
        println!("✅ NanoForest Loaded for Evolution: {}", path);
    }

    // LG-15: el mmap está alineado a página y la cabecera mide 8 B, así que
    // el cuerpo queda alineado a 8 (la alineación de BinTick).
    let ptr = cuerpo.as_ptr() as *const BinTick;
    debug_assert_eq!(ptr as usize % std::mem::align_of::<BinTick>(), 0);
    let ticks = unsafe { std::slice::from_raw_parts(ptr.add(offset), len) };

    let mut timestamps = Vec::with_capacity(len);
    let mut closes = Vec::with_capacity(len);
    let mut highs = Vec::with_capacity(len);
    let mut lows = Vec::with_capacity(len);
    let mut volumes = Vec::with_capacity(len);

    // F2.3 — FIX MAPEO: antes lows=bid_qty y volumes=ask_qty — el evolutivo
    // optimizaba sobre CANTIDADES disfrazadas de OHLC (bug de auditoría).
    // Mapeo honesto desde un book tick: el quote solo acota high/low por sus
    // precios; el "volumen" es liquidez descansando, NO volumen operado
    // (eso llega con aggTrades en F3).
    for t in ticks {
        timestamps.push(t.timestamp as f64);
        let mid = (t.bid_price + t.ask_price) * 0.5;
        closes.push(mid);
        highs.push(t.ask_price);
        lows.push(t.bid_price);
        volumes.push(t.bid_qty + t.ask_qty);
    }

    // ── X-006 (REHAB-2b): preparación ÚNICA del motor honesto ──────────────
    // Ticks reales → ReplayTick (repr del disco), omni FRED histórico, config.
    let train_replay: Vec<backtest_engine::booktick_replay::ReplayTick> = ticks[..train_len]
        .iter()
        .map(|t| backtest_engine::booktick_replay::ReplayTick {
            ts_ms: t.timestamp,
            bid: t.bid_price,
            ask: t.ask_price,
            bid_qty: t.bid_qty,
            ask_qty: t.ask_qty,
        })
        .collect();
    let oos_replay: Vec<backtest_engine::booktick_replay::ReplayTick> = ticks[train_len..]
        .iter()
        .map(|t| backtest_engine::booktick_replay::ReplayTick {
            ts_ms: t.timestamp,
            bid: t.bid_price,
            ask: t.ask_price,
            bid_qty: t.bid_qty,
            ask_qty: t.ask_qty,
        })
        .collect();
    println!("🌐 [X-006] Cargando historia macro FRED para el replay...");
    let omni_hist = backtest_engine::booktick_replay::OmniHistory::fetch();
    match &omni_hist {
        Some(_) => println!("   ✅ 6 series FRED cargadas — omni REAL por fecha en cada tick."),
        None => println!("   ⚠️ Sin red: omni NEUTRO documentado (stats.omni_neutral=true)."),
    }
    let libro = backtest_engine::libro_observado(std::path::Path::new(&file_path), &symbol, &mmap);
    let replay_cfg = backtest_engine::booktick_replay::ReplayConfig {
        initial_capital,
        warmup_ticks: 200,
        trade_only: !libro,
        shift_atr_frac: 0.10, // histórico (DIV-1)
    };
    // El LLAMADOR registra specs del símbolo bajo evaluación (la función de
    // biblioteca no muta globals — lección de la carrera con el golden test).
    quantum_arena::symbol_registry::update_registry(vec![
        quantum_arena::symbol_registry::SymbolSpec {
            symbol: symbol.clone(),
            step_size: 0.001,
            tick_size: 0.01,
            min_qty: 0.001,
            min_notional: 5.0,
            max_leverage: 20,
            maker_fee: 0.0002,
            taker_fee: 0.0005,
            is_shadow: false,
        },
    ]);
    // ──────────────────────────────────────────────────────────────────────
    let test_len = len - train_len;

    println!(
        "✅ Memory-Mapped {} ticks (Train: 70% = {}, Test: 30% = {}) [FAST OPTIMIZATION]",
        len, train_len, test_len
    );

    // GLM 135 (F1 de Sol): parámetros del SA RESUELTOS, no hardcodeados.
    // Env del operador (TG_SA_*) > defaults históricos — bit-paridad de
    // conducta si nadie configura nada. Guards: fuera-de-rango/NaN ⇒
    // default con telemetría, jamás aborta. Ver src/sa_params.rs.
    // (La lib del paquete raíz se llama `quantum_engine` — Cargo.toml:189.)
    let sa = quantum_engine::sa_params::resolve_sa_params();
    let iterations = sa.iterations;
    let initial_temp = sa.initial_temp;
    let cooling_rate = sa.cooling_rate;

    let mut current_config = Genotype::load_or_default();

    let mut best_config = current_config.clone();
    // No numerical sentinel may outrank an evaluated finite loss.
    let mut selection = evolution_engine::sa_selection::SaScoreState::new();
    let mut temp = initial_temp;
    // F1-085: Umbral de tolerancia de drawdown del Simulated Annealing (desacoplado de
    // SuperGenotype.global_max_drawdown, que vive congelado en [0.50, 0.99] y está gobernado en vivo por freno_duro).
    let mut sa_dd_limit = 0.20_f64;

    println!(
        "🚀 Starting Simulated Annealing: {} Iterations (Quantum Tunneling)",
        iterations
    );
    let start_time = Instant::now();

    for i in 0..iterations {
        let mut test_cfg = current_config.clone();

        // Random Neighbor Generation
        test_cfg.scalp_sl_base += random_f64(-0.001, 0.001) * temp / initial_temp;
        test_cfg.scalp_tp_base += random_f64(-0.005, 0.005) * temp / initial_temp;
        test_cfg.ml_threshold_long += random_f64(-0.1, 0.1) * temp / initial_temp;
        test_cfg.ml_threshold_short += random_f64(-0.1, 0.1) * temp / initial_temp;
        test_cfg.trend_threshold += random_f64(-0.05, 0.05) * temp / initial_temp;
        test_cfg.global_leverage += random_f64(-5.0, 5.0) * temp / initial_temp;

        test_cfg.dynamic_obi_threshold += random_f64(-0.05, 0.05) * temp / initial_temp;
        test_cfg.dynamic_ofi_threshold += random_f64(-0.02, 0.02) * temp / initial_temp;
        test_cfg.weight_obi += random_f64(-0.1, 0.1) * temp / initial_temp;
        test_cfg.weight_ofi += random_f64(-0.1, 0.1) * temp / initial_temp;
        test_cfg.weight_vpin += random_f64(-0.05, 0.05) * temp / initial_temp;
        test_cfg.dynamic_atr_min += random_f64(-0.0002, 0.0002) * temp / initial_temp;

        // Genome Limit Mutations (Eradicating hardcoded biases)
        // F1-085: Mutación de tolerancia SA en variable local; el gen global_max_drawdown no se corrompe
        let test_sa_dd_limit =
            (sa_dd_limit + random_f64(-0.02, 0.02) * temp / initial_temp).clamp(0.05, 0.30);
        test_cfg.min_trades_per_day += random_f64(-1.0, 1.0) * temp / initial_temp;
        test_cfg.survival_capital_threshold += random_f64(-0.05, 0.05) * temp / initial_temp;

        // Micro-Capital Adaptive Constraints
        // D-641 (completo): techos de apalancamiento del evolver sin escalones en
        // $10 y $50. El mínimo es el apalancamiento que exige el notional mínimo
        // —continuo por construcción—; el máximo se funde entre 50× y 100× según
        // las operaciones mínimas que caben en el capital.
        let evo_w = risk_engine::capital_regime::micro_weight(initial_capital, 5.0);
        let max_safe_leverage = risk_engine::capital_regime::log_lerp(100.0, 50.0, evo_w);
        let min_required_leverage = ((5.0 / initial_capital.max(1e-9)) * 1.05).max(1.0);

        test_cfg.global_leverage = test_cfg.global_leverage.clamp(
            min_required_leverage,
            max_safe_leverage.max(min_required_leverage),
        );

        // Give it space to breathe (stop loss max 5% instead of 2%)
        test_cfg.scalp_sl_base = test_cfg.scalp_sl_base.clamp(0.001, 0.050);
        test_cfg.scalp_tp_base = test_cfg.scalp_tp_base.clamp(0.001, 0.100);

        test_cfg.survival_capital_threshold = test_cfg.survival_capital_threshold.clamp(0.50, 0.95);
        test_cfg.min_trades_per_day = test_cfg.min_trades_per_day.clamp(1.0, 50.0);

        test_cfg.ml_threshold_long = test_cfg.ml_threshold_long.clamp(0.0, 0.999);
        test_cfg.ml_threshold_short = test_cfg.ml_threshold_short.clamp(0.0, 0.999);
        test_cfg.trend_threshold = test_cfg.trend_threshold.clamp(0.1, 0.8);

        test_cfg.dynamic_obi_threshold = test_cfg.dynamic_obi_threshold.clamp(0.01, 0.30);
        test_cfg.dynamic_ofi_threshold = test_cfg.dynamic_ofi_threshold.clamp(0.01, 0.20);
        test_cfg.weight_obi = test_cfg.weight_obi.clamp(0.1, 0.8);
        test_cfg.weight_ofi = test_cfg.weight_ofi.clamp(0.1, 0.8);
        test_cfg.weight_vpin = test_cfg.weight_vpin.clamp(0.05, 0.5);
        // Force minimum EV threshold to be slightly higher to only take the best trades
        test_cfg.dynamic_atr_min = test_cfg.dynamic_atr_min.clamp(0.0001, 0.01);
        // F3.6 — LOS FEES SE PAGAN TAMBIÉN AL EVOLUCIONAR: antes multiplier=0
        // ("permitir exploración") ⇒ el GA seleccionaba estrategias que solo
        // viven en un mundo sin costos y mueren al primer fill real.
        test_cfg.ev_fee_multiplier = 1.0;

        let mut out_stats = [0.0; 10];

        // X-006 (REHAB-2b) — EVALUACIÓN HONESTA: el candidato se puntúa
        // contra los BOOK-TICKS REALES del disco mediante el MISMO camino de
        // entrada que producción (GodEngineCore::process_event, doble evento
        // depth+trade, slippage ATR real, omni FRED histórico) — no contra
        // micro-ticks sintéticos. El motor sintético queda solo para
        // exploración rápida de otros bins; el SA QUE PROMUEVE evalúa honesto.
        // (train_replay/omni_hist/replay_cfg se preparan UNA vez antes del bucle.)
        let Some(rep) = medir_ventana(
            &format!("IS {i}"),
            &train_replay,
            &test_cfg,
            omni_hist.as_ref(),
            &replay_cfg,
            libro,
        ) else {
            return;
        };
        let _out_pnl: Vec<f64> = Vec::new();
        out_stats[0] = rep.wr_net();
        out_stats[1] = rep.trades as f64;
        out_stats[2] = rep.final_capital;
        out_stats[3] = rep.max_dd;
        out_stats[4] = rep.sharpe;
        out_stats[5] = rep.gross_pnl;
        out_stats[6] = rep.net_pnl;
        out_stats[7] = rep.wr_gross(); // LC-F0-20: sobre cierres con recibo

        let _net_win_rate = out_stats[0];
        let trades = out_stats[1];
        let capital = out_stats[2];
        let dd = out_stats[3];
        let _gross_pnl = out_stats[5];
        let _net_pnl = out_stats[6];
        let _gross_win_rate = out_stats[7];

        let days_simulated =
            (timestamps[train_len - 1] - timestamps[0]) / (1000.0 * 60.0 * 60.0 * 24.0);
        let days_simulated = if days_simulated < 0.1 {
            1.0
        } else {
            days_simulated
        };
        let periods_of_3_days = days_simulated / 3.0;

        // removed starting_capital declaration

        let initial_cap_f64 = initial_capital;

        let _compound_rate_3d = if capital > 0.0 && periods_of_3_days > 0.0 {
            let exp_growth = (capital / initial_cap_f64).powf(1.0_f64 / periods_of_3_days);
            exp_growth
        } else {
            0.0
        };

        // F3.6 — FITNESS HONESTO: antes, x2 cada 3 días recibía ^4×50000 —
        // presión de selección hacia leverage extremo (la meta absurda de
        // ARCHITECTURE.md horneada en el fitness). Ahora: crecimiento NETO de
        // fees en escala logarítmica — premia compounding suave y sostenido,
        // sin bono explosivo; el castigo al drawdown sigue abajo.
        let total_growth = if capital > 0.0 && initial_cap_f64 > 0.0 {
            capital / initial_cap_f64
        } else {
            1e-6
        };
        let mut score = total_growth.ln().max(-20.0) * 10_000.0; // 1.0x = 0 pts; e^x crece lineal en log

        // RA-SA-F01 / F1-085: retención heurística de drawdown con umbral local del SA
        // (desacoplado de SuperGenotype.global_max_drawdown congelado).
        let dd_threshold = test_sa_dd_limit / 3.0; // Deseable is 1/3 of max drawdown
        if dd > dd_threshold {
            let decay = f64::exp(-(dd - dd_threshold) * 20.0).clamp(0.01, 1.0);
            score = match evolution_engine::score_retention::penalize_signed_score(score, decay) {
                Ok(penalized) => penalized,
                Err(reason) => {
                    eprintln!("⚠️ Iter {i}: invalid drawdown score ({reason:?}); candidate excluded");
                    // Invalid utility reaches selection as a rejection, not a rank.
                    // Keep the unconditional cooling/reheating step below.
                    f64::NAN
                }
            };
        }

        // Regularity Penalties
        if trades < (days_simulated * test_cfg.min_trades_per_day) {
            score -= 10000.0;
        }

        // Asymmetric Master Rule Penalties
        let survival_threshold = initial_capital * test_cfg.survival_capital_threshold;
        if capital < survival_threshold {
            score -= 200000.0;
        } else if capital < initial_capital {
            score -= 10000.0 * (initial_capital - capital); // Linear penalty instead of flat wall
        }

        if dd > test_sa_dd_limit {
            score -= dd * 200000.0;
        } // Aniquilación inmediata (Penalización Absoluta)

        // F1-021 (Ola Ω153): Conectar el panel ex-post (rep.metrics) a la función de aptitud del SA:
        // 1. Penalizar CVaR95 que supere el presupuesto de ruina (> 10% del capital inicial).
        // 2. Penalizar turnover excesivo (> 100x/día) que destruye el capital en comisiones/slippage.
        // 3. Premiar ratio Calmar (retorno compuesto normalizado por Max Drawdown).
        if rep.metrics.cvar_95.is_finite() && rep.metrics.cvar_95 > 0.0 && initial_cap_f64 > 0.0 {
            let cvar_fraction = rep.metrics.cvar_95 / initial_cap_f64;
            if cvar_fraction > 0.10 {
                score -= (cvar_fraction - 0.10) * 50_000.0;
            }
        }
        if rep.metrics.turnover_per_day.is_finite() && rep.metrics.turnover_per_day > 100.0 {
            score -= (rep.metrics.turnover_per_day - 100.0) * 100.0;
        }
        if rep.metrics.calmar.is_finite() && rep.metrics.calmar > 0.0 {
            score += rep.metrics.calmar.min(10.0) * 500.0;
        }

        if !rep.aprueba() {
            score = f64::NAN;
        }

        if i % 20 == 0 {
            println!("🔄 Iter {}: Curr Score = {:.2} (Best: {:.2}) | IS Cap: {:.2}, Trades: {}, WinRate: {:.2} | Temp: {:.2}", i, score, selection.best_score().unwrap_or(f64::NEG_INFINITY), capital, trades, out_stats[0], temp);
        }

        // Acceptance Probability (Metropolis-Hastings)
        let decision = selection.consider(score, temp, || random_f64(0.0, 1.0));
        if decision.accepted {
            current_config = test_cfg.clone();
            sa_dd_limit = test_sa_dd_limit;
        }
        if decision.improved_best {
            best_config = test_cfg.clone();
        }

        temp *= cooling_rate;
        if temp < 0.01 {
            temp = initial_temp;
        } // Re-heating (Quantum Tunneling)

        if i % 1000 == 0 || i == iterations - 1 {
            let best_score = selection.best_score().unwrap_or(f64::NEG_INFINITY);
            println!(
                "🧬 Iter {}: Best Score = {:.2} | Scaled utility (score/10000, NOT 3D growth) = {:.6} | Temp: {:.2}",
                i,
                best_score,
                best_score / 10000.0,
                temp
            );
        }
    }

    let Some(best_score) = selection.best_score() else {
        eprintln!("❌ No finite SA candidate was evaluated; no champion, OOS test or promotion");
        return;
    };
    println!("📋 Evaluated champion utility: {best_score:.2} points (not a capital factor)");

    let _best_out_pnl = vec![0.0; train_len];
    let mut best_out_stats = [0.0; 10];
    // X-006: reporte IS del campeón sobre el MOTOR HONESTO (ticks reales).
    let Some(best_rep) = medir_ventana(
        "IS campeón",
        &train_replay,
        &best_config,
        omni_hist.as_ref(),
        &replay_cfg,
        libro,
    ) else {
        return;
    };
    best_out_stats[0] = best_rep.wr_net();
    best_out_stats[1] = best_rep.trades as f64;
    best_out_stats[2] = best_rep.final_capital;
    best_out_stats[3] = best_rep.max_dd;
    best_out_stats[4] = best_rep.sharpe;
    best_out_stats[5] = best_rep.gross_pnl;
    best_out_stats[6] = best_rep.net_pnl;
    best_out_stats[7] = best_rep.wr_gross(); // LC-F0-20: sobre cierres con recibo
    let best_is_net_win_rate = best_out_stats[0];
    let best_is_trades = best_out_stats[1];
    let best_is_capital = best_out_stats[2];
    let best_is_dd = best_out_stats[3];
    let best_is_sharpe = best_out_stats[4];
    let best_is_gross_pnl = best_out_stats[5];
    let best_is_net_pnl = best_out_stats[6];
    let best_is_gross_win_rate = best_out_stats[7];

    let elapsed = start_time.elapsed();
    println!("============================================================");
    println!(
        "✅ Evolution Complete in {:.2}ms",
        elapsed.as_secs_f64() * 1000.0
    );
    println!("🏆 Best Config Found (In-Sample):");
    println!("   SL %      : {:.4}", best_config.scalp_sl_base);
    println!("   TP %      : {:.4}", best_config.scalp_tp_base);
    println!("   ML Thresh L: {:.4}", best_config.ml_threshold_long);
    println!("   ML Thresh S: {:.4}", best_config.ml_threshold_short);
    let train_start =
        DateTime::<Utc>::from_timestamp((timestamps[0] / 1000.0) as i64, 0).unwrap_or_default();
    let train_end = DateTime::<Utc>::from_timestamp((timestamps[train_len - 1] / 1000.0) as i64, 0)
        .unwrap_or_default();
    let days_train = (timestamps[train_len - 1] - timestamps[0]) / (1000.0 * 60.0 * 60.0 * 24.0);

    println!("   Tech L     : {:.4}", best_config.trend_threshold);
    println!("   Tech S     : {:.4}", best_config.trend_threshold);
    println!("------------------------------------------------------------");
    println!(
        "🗓️ IS Period : {} to {} ({:.2} days)",
        train_start.format("%Y-%m-%d %H:%M:%S"),
        train_end.format("%Y-%m-%d %H:%M:%S"),
        days_train
    );
    println!("------------------------------------------------------------");
    println!("   IS Capital: ${:.2}", best_is_capital);
    println!(
        "   IS Gross Win Rate: {:.2}%",
        best_is_gross_win_rate * 100.0
    );
    println!("   IS Net Win Rate: {:.2}%", best_is_net_win_rate * 100.0);
    println!("   IS Trades : {}", best_is_trades);
    println!("   IS Max DD : {:.2}%", best_is_dd * 100.0);
    println!("   IS Sharpe : {:.4}", best_is_sharpe);
    println!(
        "   IS Gross PnL: ${:.4} (ROI: {:.2}%)",
        best_is_gross_pnl,
        (best_is_gross_pnl / initial_capital) * 100.0
    );
    // LC-F0-20: el bruto y el WR bruto sólo cuentan cierres con recibo del núcleo.
    if best_rep.closes_without_receipt > 0 {
        println!(
            "   IS AVISO cierres sin recibo del núcleo: {} (fuera del bruto y del WR bruto)",
            best_rep.closes_without_receipt
        );
    }
    println!(
        "   IS Net PnL: ${:.4} (ROI: {:.2}%)",
        best_is_net_pnl,
        (best_is_net_pnl / initial_capital) * 100.0
    );

    println!("============================================================");
    println!("🧪 RUNNING OUT-OF-SAMPLE TEST (Walk-Forward Validation)");

    let _out_pnl_test = vec![0.0; test_len];
    let mut out_stats_test = [0.0; 10];

    // X-006 (REHAB-2b): OOS sobre el MOTOR HONESTO con CONTEXTO IS —
    // el walk-forward estándar usa el final del training como warmup
    // para que Hurst/EMAs/espectro estén calientes al iniciar el test.
    // Sin esto: OOS arranca frío → Hurst=0.5 → price-action muerto → 0 trades.
    let (oos_with_context, warmup_ticks) =
        backtest_engine::oos_context::prepend_is_context(&train_replay, &oos_replay, 50_000);
    let oos_cfg = backtest_engine::booktick_replay::ReplayConfig {
        warmup_ticks, // sólo el prefijo IS realmente disponible (PnL no se cuenta)
        ..replay_cfg
    };
    let Some(oos_rep) = medir_ventana(
        "OOS",
        &oos_with_context,
        &best_config,
        omni_hist.as_ref(),
        &oos_cfg,
        libro,
    ) else {
        return;
    };
    out_stats_test[0] = oos_rep.wr_net();
    out_stats_test[1] = oos_rep.trades as f64;
    out_stats_test[2] = oos_rep.final_capital;
    out_stats_test[3] = oos_rep.max_dd;
    out_stats_test[4] = oos_rep.sharpe;
    out_stats_test[5] = oos_rep.gross_pnl;
    out_stats_test[6] = oos_rep.net_pnl;
    out_stats_test[7] = oos_rep.wr_gross(); // LC-F0-20: sobre cierres con recibo

    let oos_net_win_rate = out_stats_test[0];
    let oos_trades = out_stats_test[1];
    let oos_capital = out_stats_test[2];
    let oos_dd = out_stats_test[3];
    let oos_sharpe = out_stats_test[4];
    let oos_gross_pnl = out_stats_test[5];
    let oos_net_pnl = out_stats_test[6];
    let oos_gross_win_rate = out_stats_test[7];

    let test_start = DateTime::<Utc>::from_timestamp((timestamps[train_len] / 1000.0) as i64, 0)
        .unwrap_or_default();
    let test_end = DateTime::<Utc>::from_timestamp((timestamps[len - 1] / 1000.0) as i64, 0)
        .unwrap_or_default();
    let days_test = (timestamps[len - 1] - timestamps[train_len]) / (1000.0 * 60.0 * 60.0 * 24.0);

    println!("📊 Out-Of-Sample Results ({} ticks):", test_len);
    println!(
        "🗓️ Period        : {} to {} ({:.2} days)",
        test_start.format("%Y-%m-%d %H:%M:%S"),
        test_end.format("%Y-%m-%d %H:%M:%S"),
        days_test
    );
    println!(
        "   Final Capital : ${:.2} (Starting: ${:.2})",
        oos_capital, initial_capital
    );
    println!("   Gross Win Rate: {:.2}%", oos_gross_win_rate * 100.0);
    println!("   Net Win Rate  : {:.2}%", oos_net_win_rate * 100.0);
    println!("   Total Trades  : {}", oos_trades);
    println!("   Max Drawdown  : {:.2}%", oos_dd * 100.0);
    println!("   Sharpe Ratio  : {:.4}", oos_sharpe);
    println!(
        "   Gross PnL     : ${:.4} (ROI: {:.2}%)",
        oos_gross_pnl,
        (oos_gross_pnl / initial_capital) * 100.0
    );
    // LC-F0-20: el bruto y el WR bruto sólo cuentan cierres con recibo del núcleo.
    if oos_rep.closes_without_receipt > 0 {
        println!(
            "   AVISO cierres sin recibo del núcleo: {} (fuera del bruto y del WR bruto)",
            oos_rep.closes_without_receipt
        );
    }
    println!(
        "   Net PnL       : ${:.4} (ROI: {:.2}%)",
        oos_net_pnl,
        (oos_net_pnl / initial_capital) * 100.0
    );

    let days_test_for_compound = if days_test < 0.1 { 0.5 } else { days_test };
    let periods_test = days_test_for_compound / 3.0;
    let compound_test = if oos_capital > 0.0 && periods_test > 0.0 {
        let oos_exp_growth = (oos_capital / initial_capital).powf(1.0_f64 / periods_test);
        oos_exp_growth
    } else {
        0.0
    };
    println!(
        "   Compound Rate : {:.2}x every 3 days (Goal: 2.0x)",
        compound_test
    );
    println!("============================================================");

    // X-014 (REHAB-2): el campeón del SA se promueve por el EMBUDO del
    // almacén de genomas (raíz demo por defecto — circuito vivo: god_engine
    // demo lo recarga vía refresh_models cada 1000 ticks). Antes: 8 campos
    // exportados a data/dynamic_config.json que NADIE leía en runtime — el
    // campeón moría con el proceso. Gate de honestidad: solo se promueve si
    // el OOS es positivo NETO (jamás promover un perdedor de walk-forward).
    if promovible(&best_rep, &oos_rep) {
        match quantum_arena::genome_store::GenomeEnvelope::promote(
            best_config.clone(),
            "sa_evolver",
            &format!(
                "SA campeón: IS {:+.2}% / OOS {:+.2}% neto, WR OOS {:.1}%, {} trades OOS, sharpe IS {:.2}",
                (best_is_net_pnl / initial_capital) * 100.0,
                (oos_net_pnl / initial_capital) * 100.0,
                oos_net_win_rate * 100.0,
                oos_trades as u64,
                best_is_sharpe
            ),
        ) {
            Ok(env) => println!(
                "🧬 ✅ [X-014] Campeón SA promovido al almacén (generación {}, fuente {}, raíz {}) — god_engine demo lo absorberá en vivo.",
                env.generation,
                env.source,
                if std::env::var("TG_GENOME_ENV").unwrap_or_default().trim().is_empty() {
                    "demo (default)"
                } else {
                    "explícita"
                }
            ),
            Err(e) => {
                println!("❌ [X-014] Promoción al almacén falló: {}", e);
                return;
            }
        }
    } else {
        println!(
            "🛡️ [X-014] Sin promoción ni exportación. Neto visible IS {best_is_net_pnl:+.4}, OOS {oos_net_pnl:+.4} ({oos_trades} cierres)."
        );
        return;
    }

    // Read existing config to preserve fields we don't optimize (symbols, leverage)
    let existing_json: serde_json::Value = std::fs::read_to_string("data/dynamic_config.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(serde_json::json!({}));

    let symbols = existing_json
        .get("symbols")
        .map(|v| v.to_string())
        .unwrap_or("[\"btcusdt\", \"ethusdt\"]".to_string());
    let scalp_lev = existing_json
        .get("scalp_leverage")
        .and_then(|v| v.as_f64())
        .unwrap_or(50.0);
    let swing_lev = existing_json
        .get("swing_leverage")
        .and_then(|v| v.as_f64())
        .unwrap_or(15.0);

    let out_json = format!(
        "{{\n  \"sl_pct\": {:.4},\n  \"tp_pct\": {:.4},\n  \"ml_threshold_l\": {:.4},\n  \"ml_threshold_s\": {:.4},\n  \"tech_threshold_l\": {:.4},\n  \"tech_threshold_s\": {:.4},\n  \"scalp_leverage\": {:.1},\n  \"swing_leverage\": {:.1},\n  \"symbols\": {}\n}}",
        best_config.scalp_sl_base, best_config.scalp_tp_base, best_config.ml_threshold_long, best_config.ml_threshold_short,
        best_config.trend_threshold, best_config.trend_threshold,
        scalp_lev, swing_lev, symbols
    );

    std::fs::write("data/dynamic_config.json", out_json)
        .expect("Unable to write dynamic_config.json");
    println!("💾 Exported to data/dynamic_config.json (all fields preserved).");
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn promocion_exige_ambos_netos_visibles_y_quince_cierres_oos() {
        let bien = ReplayStats {
            net_pnl: 1.0,
            final_capital: 101.0,
            trades: 15,
            ..Default::default()
        };
        assert!(promovible(&bien, &bien));
        assert!(!promovible(&bien, &ReplayStats { trades: 14, ..bien }));
        for neto in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let mal = ReplayStats {
                net_pnl: neto,
                ..bien
            };
            assert!(!promovible(&mal, &bien));
            assert!(!promovible(&bien, &mal));
        }
    }
}
