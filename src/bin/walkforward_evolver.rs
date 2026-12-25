//! EVOLUCIONADOR WALK-FORWARD SOBRE EL INSTRUMENTO DE REFERENCIA (D-686).
//!
//! # Por qué existe
//!
//! La verificación forense de la Décima Ola demostró que el genoma de
//! producción se seleccionó contra un motor con errores que se compensaban:
//! corregido el motor, sus genes quedaron calibrados para una física que ya no
//! existe. Los evolucionadores disponibles no servían para re-evolucionarlo:
//!
//! * `evolver` recorre `process_tick` (no el camino `process_event` de
//!   producción), inicializa islas «scalp» y «swing», usa su propia aptitud y
//!   puede promover un genoma que pierde.
//! * `evolution` evalúa con `booktick_replay`, que modela el deslizamiento de
//!   otra forma que el forense, y muta sólo quince genes, varios de ellos vistas
//!   que `derive_anchors_from_curves` sobrescribe.
//!
//! # Qué hace
//!
//! * **Evaluador único:** cada candidato se evalúa ejecutando el binario
//!   `audit_forensic_backtest` —el instrumento con el que se midió todo— sobre
//!   una ventana de ticks, con el genoma pasado por fichero y fijado para que el
//!   almacén no lo sustituya. Varias evaluaciones corren en paralelo.
//! * **Variación:** por defecto, `mutate_cmaes`. Con `WF_BUSCADOR=cma`, la misma
//!   primera tanda alimenta al CMA/PSO. Si faltan padres viables vuelve a la
//!   mutación habitual por una tanda. En ambos casos se reconstruyen las curvas.
//! * **Aptitud única:** `evolution_engine::fitness::compute` (crecimiento
//!   logarítmico penalizado por drawdown y por degradación fuera de muestra).
//! * **Walk-forward:** la selección usa sólo la partición de entrenamiento; los
//!   finalistas y el genoma semilla se evalúan después en la de validación, que
//!   ninguna decisión anterior ha visto.
//! * **Puerta de promoción:** validación con PnL neto positivo, al menos
//!   `WF_MIN_TRADES` operaciones y aptitud combinada superior a la de la semilla
//!   medida del mismo modo. Sin puerta superada no se promueve nada.
//!
//! # Uso
//!
//! ```text
//! cargo build --release --bin audit_forensic_backtest --bin walkforward_evolver
//! target/release/walkforward_evolver
//! ```
//!
//! Variables: `WF_GENERATIONS` (8), `WF_POPULATION` (16), `WF_ELITE` (4),
//! `WF_PARALLEL` (8), `WF_TRAIN_FRACTION` (0,6), `WF_TOP_K` (4),
//! `WF_MIN_TRADES` (15, el mínimo muestral de la regla X-014), `WF_SEED_ENV`
//! (prod), `WF_DATA`, `WF_FORENSIC_BIN`, `WF_PROMOTE` (0/1: promueve al entorno
//! backtest) y `WF_PROMOTE_ENVS` (p. ej. `demo,prod`: cruces adicionales, que
//! exigen `TG_GENOME_PROMOTE_ARMED=1` y `TG_GENOME_PROMOTE_OPERATOR`).

use evolution_engine::cma_es::{CmaEsOptimizer, UpdateOutcome};
use evolution_engine::fitness::{compute, FitnessInputs, INVIABLE};
use quantum_arena::genome::SuperGenotype;
use quantum_arena::genome_store::GenomeEnvelope;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Tamaño de `BinTick` en disco: `u64` + 4 × `f64`.
const BIN_TICK_BYTES: u64 = 40;

#[derive(Clone, Debug, Default)]
struct Eval {
    ok: bool,
    initial_capital: f64,
    final_capital: f64,
    net_roi: f64,
    trades: u32,
    net_wins: u32,
    max_drawdown: f64,
    tp: u32,
    sl: u32,
    trail: u32,
    zombie: u32,
    #[allow(dead_code)]
    toxic: u32,
}

impl Eval {
    fn net_pnl(&self) -> f64 {
        self.final_capital - self.initial_capital
    }

    fn line(&self) -> String {
        if !self.ok {
            return "evaluación fallida".to_string();
        }
        format!(
            "ROI {:+6.2} % · {:>3} ops · acierto {:>4.1} % · DD {:>5.2} % · TP {} SL {} TRAIL {} ZOMBIE {}",
            self.net_roi * 100.0,
            self.trades,
            if self.trades > 0 { self.net_wins as f64 / self.trades as f64 * 100.0 } else { 0.0 },
            self.max_drawdown * 100.0,
            self.tp,
            self.sl,
            self.trail,
            self.zombie
        )
    }
}

fn env_num<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Ejecuta el forense sobre `[start, start + len)` con el genoma dado.
fn evaluate(
    bin: &Path,
    data: &str,
    genome: &SuperGenotype,
    start: u64,
    len: u64,
    tag: &str,
    dir: &Path,
) -> Eval {
    let path = dir.join(format!("{tag}.json"));
    let json = match serde_json::to_string(genome) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("⚠️ {tag}: no se pudo serializar el genoma: {e}");
            return Eval::default();
        }
    };
    if let Err(e) = std::fs::write(&path, json) {
        eprintln!("⚠️ {tag}: no se pudo escribir {}: {e}", path.display());
        return Eval::default();
    }
    let output = Command::new(bin)
        .env("FORENSIC_GENOME_PATH", &path)
        .env("FORENSIC_START_TICK", start.to_string())
        .env("MAX_TICKS", len.to_string())
        .env("FORENSIC_DATA_PATH", data)
        .env("TG_GENOME_ENV", "backtest")
        .output();
    let _ = std::fs::remove_file(&path);
    let output = match output {
        Ok(o) => o,
        Err(e) => {
            eprintln!("⚠️ {tag}: no se pudo lanzar {}: {e}", bin.display());
            return Eval::default();
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let Some(line) = stdout
        .lines()
        .rev()
        .find(|l| l.starts_with("FORENSIC_JSON "))
    else {
        eprintln!(
            "⚠️ {tag}: la corrida no emitió FORENSIC_JSON (código {:?})",
            output.status.code()
        );
        return Eval::default();
    };
    let value: serde_json::Value = match serde_json::from_str(&line["FORENSIC_JSON ".len()..]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("⚠️ {tag}: FORENSIC_JSON ilegible: {e}");
            return Eval::default();
        }
    };
    let num = |k: &str| value.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
    Eval {
        ok: true,
        initial_capital: num("initial_capital"),
        final_capital: num("final_capital"),
        net_roi: num("net_roi"),
        trades: num("trades") as u32,
        net_wins: num("net_wins") as u32,
        max_drawdown: num("max_drawdown"),
        tp: num("tp") as u32,
        sl: num("sl") as u32,
        trail: num("trail") as u32,
        zombie: num("zombie") as u32,
        toxic: num("toxic") as u32,
    }
}

/// Aptitud única. Con `oos`, la degradación fuera de muestra amplifica el
/// castigo y atenúa el premio.
fn fitness(train: &Eval, min_trades: u32, oos: Option<&Eval>) -> f64 {
    if !train.ok {
        return INVIABLE;
    }
    let (oos_start, oos_end) = match oos {
        Some(o) if o.ok => (o.initial_capital, o.final_capital),
        Some(_) => return INVIABLE,
        None => (train.initial_capital, train.initial_capital),
    };
    compute(&FitnessInputs {
        initial_capital: train.initial_capital,
        final_capital: train.final_capital,
        max_drawdown_pct: train.max_drawdown,
        total_trades: train.trades,
        min_trades_required: min_trades,
        oos_start_capital: oos_start,
        oos_end_capital: oos_end,
    })
}

/// Proyecta un genoma a los bounds del almacén. `from_vector` acota cada gen,
/// re-deriva vistas y curvas continuas y restablece la invariante RR. Todo
/// candidato —semilla incluida— se evalúa ya proyectado, de modo que lo evaluado
/// es exactamente lo que podría promoverse: el gate de validación del almacén no
/// puede rechazar al campeón por un gen fuera de banda (las bandas de mutación
/// no siempre coinciden con los bounds, D-644).
fn sanitize(genome: SuperGenotype) -> SuperGenotype {
    SuperGenotype::from_vector(&genome.to_vector())
}

fn fmt_fit(f: f64) -> String {
    if f.is_finite() {
        format!("{f:+.4}")
    } else {
        "inviable".to_string()
    }
}

// genome.rs, mutate_with_rng. Se heredan 67 posiciones (incluido el coste)
// y las vistas 13–16 se reconstruyen desde los cuatro coeficientes finales.
const GENES_CMA: &[usize] = &[
    1, 2, 3, 4, 5, 7, 8, 9, 12, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 35, 38, 39,
    40, 41, 44, 45, 48, 49, 50, 53, 54, 55, 56, 57, 58, 60, 61, 62, 66, 67, 75, 76, 80, 81, 82, 86,
    87, 88, 89, 95, 96, 98, 99, 106, 107, 109, 110, 112, 113, 114, 129, 130, 131, 137, 139, 140,
    141, 142, 143,
];

fn comprobar_cotas(genoma: &SuperGenotype) -> Result<(), String> {
    let valores = genoma.to_vector();
    let minimos = SuperGenotype::get_lower_bounds();
    let maximos = SuperGenotype::get_upper_bounds();
    if valores.len() != SuperGenotype::DIMENSION {
        return Err("dimensión de genoma incorrecta".into());
    }
    for (i, &x) in valores.iter().enumerate() {
        if !x.is_finite() || !(minimos[i]..=maximos[i]).contains(&x) {
            return Err(format!("gen {i} fuera de límites ({x})"));
        }
    }
    Ok(())
}

fn coordenadas_cma(genoma: &SuperGenotype) -> Result<Vec<f64>, String> {
    // La normalización recorta, así que primero hay que rechazar el dato inválido.
    comprobar_cotas(genoma)?;
    let u = genoma.to_normalized_vector();
    Ok(GENES_CMA.iter().map(|&i| u[i]).collect())
}

fn iniciar_cma(
    modo: Option<&str>,
    semilla: &SuperGenotype,
    poblacion: usize,
) -> Result<Option<CmaEsOptimizer>, String> {
    if modo != Some("cma") {
        return Ok(None);
    }
    // Misma desviación que U(-0,10, 0,10) antes de acotar.
    let sigma = 0.20 / 12.0_f64.sqrt();
    let mut motor = CmaEsOptimizer::try_new(GENES_CMA.len(), sigma, Some(poblacion))
        .map_err(|e| format!("configuración CMA inválida ({e:?})"))?;
    motor.mean = coordenadas_cma(semilla)?;
    Ok(Some(motor))
}

fn candidato_cma(semilla: &SuperGenotype, muestra: &[f64]) -> Result<SuperGenotype, String> {
    if muestra.len() != GENES_CMA.len() {
        return Err("dimensión de muestra CMA incorrecta".into());
    }
    // Copia física para preservar bit a bit los genes congelados, incluso los costes.
    let mut valores = semilla.to_vector();
    let minimos = SuperGenotype::get_lower_bounds();
    let maximos = SuperGenotype::get_upper_bounds();
    for (&i, &u) in GENES_CMA.iter().zip(muestra) {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(format!("gen {i} normalizado fuera de límites ({u})"));
        }
        // Tres bandas de mutate_with_rng son más estrechas que las del almacén.
        let techo = match i {
            8 => 0.85,
            38 => 0.99,
            81 => 1.5,
            _ => maximos[i],
        };
        valores[i] = (minimos[i] + u * (maximos[i] - minimos[i])).min(techo);
    }
    let candidato = SuperGenotype::try_from_vector(&valores).map_err(|e| e.to_string())?;
    comprobar_cotas(&candidato)?;
    Ok(candidato)
}

fn siguiente_cma(
    motor: &mut CmaEsOptimizer,
    semilla: &SuperGenotype,
    tanda: &[(SuperGenotype, Eval, f64)],
) -> Result<Option<Vec<SuperGenotype>>, String> {
    // Aprender de los genomas proyectados que vio el forense, en orden de índice.
    let mut vectores = Vec::with_capacity(tanda.len());
    let mut notas = Vec::with_capacity(tanda.len());
    for (i, (genoma, evaluacion, aptitud)) in tanda.iter().enumerate() {
        vectores.push(coordenadas_cma(genoma)?);
        // Los dos Sharpe no intervienen en update_backtest_only.
        notas.push((
            i,
            *aptitud,
            evaluacion.net_pnl(),
            evaluacion.trades as usize,
            0.0,
            0.0,
        ));
    }
    match motor.update_backtest_only(&vectores, &mut notas, 0.0) {
        UpdateOutcome::Rejected(e) => Err(format!("tanda CMA rechazada ({e:?})")),
        UpdateOutcome::InsufficientValidParents => {
            eprintln!("CMA sin suficientes padres viables. Se usa la mutación habitual esta vez.");
            Ok(None)
        }
        UpdateOutcome::Updated => motor
            .sample_population(0.7, 1.4, 1.4)
            .iter()
            .map(|u| candidato_cma(semilla, u))
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
    }
}

fn detener_cma(dir: &Path, error: String) -> ! {
    eprintln!("❌ {error}");
    let _ = std::fs::remove_dir_all(dir);
    std::process::exit(1);
}

fn main() {
    let generations: usize = env_num("WF_GENERATIONS", 8usize).max(1);
    let population: usize = env_num("WF_POPULATION", 16usize).max(2);
    let elite: usize = env_num("WF_ELITE", 4usize).clamp(1, population - 1);
    let parallel: usize = env_num("WF_PARALLEL", 8usize).max(1);
    let train_fraction: f64 = env_num("WF_TRAIN_FRACTION", 0.6f64).clamp(0.2, 0.9);
    let top_k: usize = env_num("WF_TOP_K", 4usize).max(1);
    let min_trades: u32 = env_num("WF_MIN_TRADES", 15u32);
    let data = std::env::var("WF_DATA").unwrap_or_else(|_| "data/BTCUSDT_ticks.bin".to_string());
    let bin = PathBuf::from(std::env::var("WF_FORENSIC_BIN").unwrap_or_else(|_| {
        format!(
            "target/release/audit_forensic_backtest{}",
            std::env::consts::EXE_SUFFIX
        )
    }));

    // TGB-E: tamaño del ORIGINAL verificado (con `.bin.tgb`, restituido entero), no el del archivo físico.
    let total_ticks = match tick_tape::logica::largo_logico(std::path::Path::new(&data)) {
        Ok(n) => n / BIN_TICK_BYTES,
        Err(e) => {
            eprintln!("❌ {data}: {e}");
            std::process::exit(1);
        }
    };
    if total_ticks < 10_000 {
        eprintln!("❌ {data}: {total_ticks} ticks; se necesitan al menos 10 000.");
        std::process::exit(1);
    }
    if !bin.exists() {
        eprintln!(
            "❌ No existe {}. Compílalo con: cargo build --release --bin audit_forensic_backtest",
            bin.display()
        );
        std::process::exit(1);
    }
    let train_len = (total_ticks as f64 * train_fraction) as u64;
    let val_start = train_len;
    let val_len = total_ticks - train_len;

    let dir = std::env::temp_dir().join(format!("tg_walkforward_{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("❌ No se pudo crear {}: {e}", dir.display());
        std::process::exit(1);
    }
    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(parallel)
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            eprintln!("❌ No se pudo crear el pool de evaluación: {e}");
            std::process::exit(1);
        }
    };

    let seed_env = std::env::var("WF_SEED_ENV").unwrap_or_else(|_| "prod".to_string());
    std::env::set_var("TG_GENOME_ENV", &seed_env);
    let seed = sanitize(SuperGenotype::load_or_default());

    println!("════════════════════════════════════════════════════════════════════");
    println!(
        "🧬 EVOLUCIONADOR WALK-FORWARD · evaluador: {}",
        bin.display()
    );
    println!(
        "   datos {data} · {total_ticks} ticks · entrenamiento [0, {train_len}) · validación [{val_start}, {total_ticks})"
    );
    println!(
        "   {generations} generaciones · población {population} · élite {elite} · {parallel} en paralelo · semilla: entorno {seed_env}"
    );
    println!("════════════════════════════════════════════════════════════════════");

    // QSR FEE-03: la línea base entra con el coste de la semilla. La mutación
    // copia el coste del padre, así que sin esto los dos linajes competirían
    // con costes distintos (la semilla del almacén frente a e·5 ms y 1 pb).
    let mut candidates: Vec<SuperGenotype> = vec![
        seed.clone(),
        sanitize(SuperGenotype::new_baseline(0.0002, 0.0005).con_coste_de(&seed)),
    ];
    while candidates.len() < population {
        candidates.push(sanitize(seed.mutate_cmaes(0.20)));
    }

    let mut buscador = iniciar_cma(
        std::env::var("WF_BUSCADOR").ok().as_deref(),
        &seed,
        population,
    )
    .unwrap_or_else(|e| detener_cma(&dir, e));
    let mut ranked: Vec<(SuperGenotype, Eval, f64)> = Vec::new();
    let mut seed_train = Eval::default();

    for generacion in 1..=generations {
        let progress = if generations > 1 {
            (generacion - 1) as f64 / (generations - 1) as f64
        } else {
            1.0
        };
        let rate = 0.20 + (0.04 - 0.20) * progress;
        let t0 = std::time::Instant::now();
        let batch: Vec<(usize, SuperGenotype)> = candidates.iter().cloned().enumerate().collect();
        let results: Vec<(SuperGenotype, Eval)> = pool.install(|| {
            batch
                .par_iter()
                .map(|(i, g)| {
                    let e = evaluate(
                        &bin,
                        &data,
                        g,
                        0,
                        train_len,
                        &format!("g{generacion}_c{i}"),
                        &dir,
                    );
                    (g.clone(), e)
                })
                .collect()
        });
        if generacion == 1 {
            seed_train = results[0].1.clone();
        }
        let inicio_tanda = ranked.len();
        for (g, e) in results {
            let f = fitness(&e, min_trades, None);
            ranked.push((g, e, f));
        }
        // Antes de ordenar o truncar, cada candidata tiene exactamente una nota de entrenamiento.
        let propuestas = match buscador.as_mut() {
            Some(motor) if generacion < generations => {
                siguiente_cma(motor, &seed, &ranked[inicio_tanda..])
                    .unwrap_or_else(|e| detener_cma(&dir, e))
            }
            _ => None,
        };
        ranked.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(elite.max(top_k));

        let best = &ranked[0];
        let variacion = match &buscador {
            Some(motor) => format!("CMA σ {:.4}", motor.sigma),
            None => format!("mutación {rate:.3}"),
        };
        println!(
            "G{generacion}/{generations} · {variacion} · {:.0} s · mejor aptitud {} · {}",
            t0.elapsed().as_secs_f64(),
            fmt_fit(best.2),
            best.1.line()
        );
        if generacion == generations {
            break;
        }
        if let Some(nueva_tanda) = propuestas {
            candidates = nueva_tanda;
            continue;
        }
        let parents = elite.min(ranked.len());
        candidates = (0..population)
            .map(|i| sanitize(ranked[i % parents].0.mutate_cmaes(rate)))
            .collect();
    }

    // ── Validación: finalistas y semilla sobre datos que la selección no vio ──
    let finalists: Vec<(SuperGenotype, Eval, f64)> = ranked.into_iter().take(top_k).collect();
    let mut to_validate: Vec<SuperGenotype> = finalists.iter().map(|f| f.0.clone()).collect();
    to_validate.push(seed.clone());
    let validation: Vec<Eval> = pool.install(|| {
        to_validate
            .par_iter()
            .enumerate()
            .map(|(i, g)| {
                evaluate(
                    &bin,
                    &data,
                    g,
                    val_start,
                    val_len,
                    &format!("val_{i}"),
                    &dir,
                )
            })
            .collect()
    });
    let seed_val = validation.last().cloned().unwrap_or_default();
    let seed_combined = fitness(&seed_train, min_trades, Some(&seed_val));

    println!("────────────────────────────────────────────────────────────────────");
    println!("VALIDACIÓN FUERA DE MUESTRA");
    println!("  semilla   · entrenamiento: {}", seed_train.line());
    println!("            · validación:    {}", seed_val.line());
    println!("            · aptitud combinada {}", fmt_fit(seed_combined));

    let mut champion: Option<(usize, f64)> = None;
    for (i, (_, train, _)) in finalists.iter().enumerate() {
        let val = &validation[i];
        let combined = fitness(train, min_trades, Some(val));
        println!("  finalista {i} · entrenamiento: {}", train.line());
        println!("            · validación:    {}", val.line());
        println!("            · aptitud combinada {}", fmt_fit(combined));
        if combined.is_finite() && champion.map_or(true, |(_, c)| combined > c) {
            champion = Some((i, combined));
        }
    }

    let decision = match champion {
        None => Err("ningún finalista es viable en validación".to_string()),
        Some((i, combined)) => {
            let val = &validation[i];
            if !val.ok || val.net_pnl() <= 0.0 {
                Err(format!(
                    "el mejor finalista pierde en validación ({:+.4} $)",
                    val.net_pnl()
                ))
            } else if val.trades < min_trades {
                Err(format!(
                    "el mejor finalista opera {} veces en validación (< {min_trades})",
                    val.trades
                ))
            } else if seed_combined.is_finite() && combined <= seed_combined {
                Err(format!(
                    "el mejor finalista no supera a la semilla ({} ≤ {})",
                    fmt_fit(combined),
                    fmt_fit(seed_combined)
                ))
            } else {
                Ok((i, combined))
            }
        }
    };

    println!("────────────────────────────────────────────────────────────────────");
    match decision {
        Err(motivo) => {
            println!("🛡️ NO SE PROMUEVE: {motivo}.");
        }
        Ok((i, combined)) => {
            let champ = &finalists[i];
            let val = &validation[i];
            let reason = format!(
                "walk-forward: entrenamiento ROI {:+.2} % ({} ops, DD {:.2} %) · validación ROI {:+.2} % ({} ops, DD {:.2} %) · aptitud {:+.4} frente a semilla {}",
                champ.1.net_roi * 100.0,
                champ.1.trades,
                champ.1.max_drawdown * 100.0,
                val.net_roi * 100.0,
                val.trades,
                val.max_drawdown * 100.0,
                combined,
                fmt_fit(seed_combined)
            );
            println!("✅ PUERTA SUPERADA · finalista {i} · {reason}");
            if env_num("WF_PROMOTE", 0u8) == 1 {
                std::env::set_var("TG_GENOME_ENV", "backtest");
                match GenomeEnvelope::promote(champ.0.clone(), "walkforward_evolver", &reason) {
                    Ok(env) => println!("🧬 Promovido a backtest: generación {}.", env.generation),
                    Err(e) => {
                        println!("❌ El almacén rechazó la promoción a backtest: {e}");
                        let _ = std::fs::remove_dir_all(&dir);
                        return;
                    }
                }
                let targets = std::env::var("WF_PROMOTE_ENVS").unwrap_or_default();
                for target in targets.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                    std::env::set_var("TG_GENOME_ENV", target);
                    match GenomeEnvelope::promote_across_env("backtest", &reason) {
                        Ok(env) => {
                            println!("🧬 Promovido a {target}: generación {}.", env.generation)
                        }
                        Err(e) => println!("❌ Promoción a {target} rechazada: {e}"),
                    }
                }
            } else {
                println!("ℹ️ WF_PROMOTE no vale 1: el campeón no se escribe en el almacén.");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
mod pruebas_buscador {
    use super::*;

    fn semilla() -> SuperGenotype {
        sanitize(SuperGenotype::default())
    }

    fn motor(g: &SuperGenotype) -> CmaEsOptimizer {
        iniciar_cma(Some("cma"), g, 4).unwrap().unwrap()
    }

    fn tanda(g: &SuperGenotype) -> Vec<(SuperGenotype, Eval, f64)> {
        (0..4)
            .map(|i| {
                let mut candidato = g.clone();
                candidato.global_leverage = 5.0 + i as f64;
                let e = Eval {
                    ok: true,
                    initial_capital: 100.0,
                    final_capital: 101.0 + i as f64,
                    trades: 15,
                    ..Eval::default()
                };
                let f = fitness(&e, 15, None);
                (candidato, e, f)
            })
            .collect()
    }

    #[test]
    fn por_defecto_y_con_valores_desconocidos_sigue_el_azar() {
        for modo in [None, Some(""), Some("azar"), Some("CMA"), Some("1")] {
            assert!(iniciar_cma(modo, &semilla(), 16).unwrap().is_none());
        }
    }

    #[test]
    fn arranca_en_la_semilla_con_la_poblacion_pedida() {
        let g = semilla();
        let cma = motor(&g);
        assert_eq!((cma.dimension, cma.lambda, cma.mu), (73, 4, 2));
        assert_eq!(cma.mean, coordenadas_cma(&g).unwrap());
        assert_eq!(cma.mean[0], (g.global_leverage - 1.0) / 49.0);
        assert!((cma.sigma.powi(2) - 0.04 / 12.0).abs() < 1e-15);
        assert!(iniciar_cma(Some("cma"), &g, 1).is_err());
    }

    #[test]
    fn rechaza_gen_fisico_fuera_de_limites_antes_del_recorte() {
        let g = semilla();
        let mut cma = motor(&g);
        let mut lote = tanda(&g);
        lote[3].0.global_leverage = SuperGenotype::get_upper_bounds()[1] + 1.0;
        let error = siguiente_cma(&mut cma, &g, &lote).unwrap_err();
        assert!(error.contains("gen 1 fuera de límites"));
        assert_eq!(cma.generation, 0);
        assert_eq!(cma.global_best_fitness, f64::MIN);
    }

    #[test]
    fn rechaza_muestras_invalidas_sin_sustituir_por_la_base() {
        let g = semilla();
        let mut u = coordenadas_cma(&g).unwrap();
        assert!(candidato_cma(&g, &u[1..]).is_err());
        for valor in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            u[0] = valor;
            assert!(candidato_cma(&g, &u).is_err());
        }
    }

    #[test]
    fn extremos_respetan_cotas_y_bandas_de_mutacion() {
        let g = semilla();
        for u in [0.0, 1.0] {
            let hijo = candidato_cma(&g, &vec![u; GENES_CMA.len()]).unwrap();
            comprobar_cotas(&hijo).unwrap();
            assert_eq!(hijo.global_leverage, 1.0 + 49.0 * u);
            assert!(hijo.trend_threshold <= 0.85);
            assert!(hijo.explosive_confidence_threshold <= 0.99);
            assert!(hijo.turbo_z_score_stdev <= 1.5);
            let mut derivado = hijo.clone();
            derivado.derive_anchors_from_curves();
            assert_eq!(&hijo.to_vector()[13..17], &derivado.to_vector()[13..17]);
        }
    }

    #[test]
    fn conserva_costes_y_todos_los_congelados_bit_a_bit() {
        let mut g = semilla();
        g.latency_penalty_ms = 37.125;
        g.base_slippage_floor = 0.000231;
        let hijo = candidato_cma(&g, &vec![0.37; GENES_CMA.len()]).unwrap();
        let antes = g.to_vector();
        for (i, x) in hijo.to_vector().iter().enumerate() {
            if !GENES_CMA.contains(&i) && !(13..17).contains(&i) {
                assert_eq!(x.to_bits(), antes[i].to_bits(), "gen {i}");
            }
        }
        assert_eq!(hijo.latency_penalty_ms, g.latency_penalty_ms);
        assert_eq!(hijo.base_slippage_floor, g.base_slippage_floor);
    }

    #[test]
    fn la_mascara_coincide_con_la_mutacion_del_genoma() {
        let g = semilla();
        let base = g.to_vector();
        let mut cambia = vec![false; base.len()];
        for s in 0..32 {
            let mutado = g.mutate_cmaes_seeded(0.20, s).to_vector();
            for i in 0..base.len() {
                cambia[i] |= mutado[i] != base[i];
            }
        }
        let indices: Vec<_> = (0..base.len())
            .filter(|i| cambia[*i] && !(13..17).contains(i))
            .collect();
        assert_eq!(indices.as_slice(), GENES_CMA);
    }

    #[test]
    fn lote_incompleto_se_rechaza_sin_actualizar() {
        let g = semilla();
        let mut cma = motor(&g);
        assert!(siguiente_cma(&mut cma, &g, &tanda(&g)[..3]).is_err());
        assert_eq!(cma.generation, 0);
    }

    #[test]
    fn sin_padres_suficientes_conserva_memoria_y_pide_mutacion() {
        let g = semilla();
        let mut cma = motor(&g);
        let mut lote = tanda(&g);
        siguiente_cma(&mut cma, &g, &lote).unwrap().unwrap();
        let antes = format!("{cma:?}");
        for (_, e, f) in &mut lote[..3] {
            e.trades = 0;
            *f = fitness(e, 15, None);
            assert_eq!(*f, INVIABLE);
        }
        assert!(siguiente_cma(&mut cma, &g, &lote).unwrap().is_none());
        assert_eq!(format!("{cma:?}"), antes);
    }

    #[test]
    fn aprende_de_la_aptitud_de_entrenamiento_y_no_del_pnl() {
        let g = semilla();
        let mut cma = motor(&g);
        let mut lote = tanda(&g);
        lote[3].1.max_drawdown = 0.5;
        lote[3].2 = fitness(&lote[3].1, 15, None);
        let nuevos = siguiente_cma(&mut cma, &g, &lote).unwrap().unwrap();
        assert_eq!(nuevos.len(), 4);
        assert_eq!(cma.global_best, coordenadas_cma(&lote[2].0).unwrap());
        assert_eq!(cma.global_best_fitness, lote[2].2);
        assert_eq!(cma.generation, 1);
        assert_eq!(lote[0].0.global_leverage, 5.0);
        for hijo in nuevos {
            comprobar_cotas(&hijo).unwrap();
        }
    }

    #[test]
    fn aprende_del_candidato_reconstruido_y_persiste_entre_tandas() {
        let g = semilla();
        let mut cma = motor(&g);
        let mut lote = tanda(&g);
        let u = vec![1.0; GENES_CMA.len()];
        lote[3].0 = candidato_cma(&g, &u).unwrap();
        let esperado = coordenadas_cma(&lote[3].0).unwrap();
        assert_ne!(esperado, u);
        for generacion in 1..=2 {
            siguiente_cma(&mut cma, &g, &lote).unwrap().unwrap();
            assert_eq!(cma.generation, generacion);
            assert_eq!(cma.global_best, esperado);
        }
    }
}
