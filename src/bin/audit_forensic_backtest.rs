use backtest_engine::tick_replayer::cuerpo_de_ticks;
use execution_engine::executor::ExecutionProvider;
use god_engine_core::{close_accounting::LocalCloseAccounting, GodEngineCore};
use quantum_arena::genome::SuperGenotype;
use quantum_arena::position::MAX_SPECTRAL_SLOTS;
use sha2::{Digest, Sha256};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::BufWriter;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
/// 🛡️ AUDIT FORENSIC BACKTEST — Paridad 1:1 con Producción (Zero Mutation)
///
/// Este binario ejecuta un backtest usando EXACTAMENTE los mismos parámetros
/// que `live_trader.rs` cargaría al arrancar (`Genome::load_and_unify_genome(true)`).
/// NO aplica mutaciones evolutivas (UnifiedConfig) ni optimización CMA-ES.
///
/// Objetivo: Responder a la pregunta forense:
///   "Si hubiera ejecutado el bot con la configuración actual sobre datos históricos,
///    ¿qué habría pasado con mi capital real?"
///
/// Flujo:
///   1. Carga el Genoma de Producción (quantum_champion.json → moe_champion.bin → bootstrap_seed)
///   2. Construye QuantumConfig y GlobalArena idénticos a producción
///   3. Instancia GodEngineCore con los mismos modelos ML (NanoForest, DarkAlpha)
///   4. Inyecta ticks históricos de `data/BTCUSDT_ticks.bin` al motor
///   5. Reporta métricas: PnL, WinRate, Drawdown, Sharpe, Capital Final
///
/// PROHIBIDO: Alterar parámetros del Genoma dentro de este binario.
use std::sync::Arc;
use std::time::Instant;

mod forense_lote;
mod forense_resumen;
use forense_lote::{
    decodificar_tick, ejecutar_en_orden, rutas_genoma, variable_opcional, Candidato, ForensicJson,
    RegistroTick, Resultado,
};
use forense_resumen::{nombre_motivo, resumir, AperturaCsv, Cierre, CsvOperaciones};

const PILA_FORENSE: usize = 64 * 1024 * 1024;

macro_rules! log_genoma {
    ($g:expr) => {
        println!("[G{}]", $g)
    };
    ($g:expr, $($mensaje:tt)+) => {{
        let mensaje = format!($($mensaje)+);
        for linea in mensaje.lines() {
            println!("[G{}] {linea}", $g);
        }
    }};
}

const FORENSIC_COIN_ID: usize = 0;

const VARIABLE_CSV: &str = "FORENSIC_TRADES_CSV";
const LONGITUD_SHA_CORTO: usize = 8;

fn error_csv(ruta: &Path, error: std::io::Error) -> String {
    format!("{VARIABLE_CSV} {}: {error}", ruta.display())
}

fn sha_genoma_csv(candidato: &Candidato) -> Resultado<String> {
    if let Some(origen) = &candidato.origen {
        // Reutiliza la huella de los bytes que cargo el lote para FORENSIC_JSON.
        return serde_json::to_value(origen)
            .map_err(|error| format!("{VARIABLE_CSV}: {error}"))?
            .get("genome_sha256")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| format!("{VARIABLE_CSV}: falta genome_sha256 del candidato"));
    }
    let bytes = serde_json::to_vec(&candidato.genoma)
        .map_err(|error| format!("{VARIABLE_CSV}: genoma activo: {error}"))?;
    Ok(hex::encode(Sha256::digest(bytes)))
}

struct DestinoCsv {
    carpeta: PathBuf,
    prefijo: OsString,
}

impl DestinoCsv {
    fn preparar(ruta: &Path) -> Resultado<Self> {
        if ruta.as_os_str().is_empty() {
            return Err(format!("{VARIABLE_CSV}: ruta vacia"));
        }
        let (carpeta, prefijo) = if !ruta.is_dir()
            && ruta
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
        {
            let carpeta = ruta
                .parent()
                .filter(|padre| !padre.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
            let prefijo = ruta
                .file_stem()
                .map(OsStr::to_os_string)
                .ok_or("FORENSIC_TRADES_CSV: falta el nombre de archivo")?;
            (carpeta, prefijo)
        } else {
            (ruta.to_path_buf(), OsString::new())
        };
        fs::create_dir_all(&carpeta).map_err(|error| error_csv(&carpeta, error))?;
        Ok(Self { carpeta, prefijo })
    }

    fn archivo(&self, g: usize, sha: &str) -> Resultado<PathBuf> {
        let sha_corto = sha
            .get(..LONGITUD_SHA_CORTO)
            .ok_or_else(|| format!("{VARIABLE_CSV}: SHA256 incompleto"))?;
        let mut nombre = self.prefijo.clone();
        if !nombre.is_empty() {
            nombre.push("_");
        }
        nombre.push(format!("[G{g}]_{sha_corto}.csv"));
        Ok(self.carpeta.join(nombre))
    }
}

struct RegistroCsv {
    ruta: PathBuf,
    csv: CsvOperaciones<BufWriter<File>>,
    abiertas: [Option<AperturaCsv>; MAX_SPECTRAL_SLOTS],
}

impl RegistroCsv {
    fn nuevo(
        destino: &DestinoCsv,
        g: usize,
        candidato: &Candidato,
        simbolo: &str,
    ) -> Resultado<Self> {
        let sha = sha_genoma_csv(candidato)?;
        let ruta = destino.archivo(g, &sha)?;
        let archivo = File::options()
            .write(true)
            .create_new(true)
            .open(&ruta)
            .map_err(|error| error_csv(&ruta, error))?;
        let csv = CsvOperaciones::nuevo(BufWriter::new(archivo), sha, simbolo.to_owned())
            .map_err(|error| error_csv(&ruta, error))?;
        Ok(Self {
            ruta,
            csv,
            abiertas: std::array::from_fn(|_| None),
        })
    }

    fn observar(&mut self, precio: f64) {
        for apertura in self.abiertas.iter_mut().flatten() {
            apertura.observar(precio);
        }
    }

    fn abrir(&mut self, core: &GodEngineCore, precio: f64) -> Resultado<()> {
        let reserva = core
            .entry_reservation(FORENSIC_COIN_ID)
            .ok_or("FORENSIC_TRADES_CSV: apertura sin reserva del nucleo")?;
        let posicion = core
            .arena
            .coins
            .get(FORENSIC_COIN_ID)
            .and_then(|moneda| moneda.positions.slots().get(reserva.slot).copied())
            .and_then(|ranura| ranura.snapshot())
            .filter(|posicion| posicion.generation == reserva.generation)
            .ok_or("FORENSIC_TRADES_CSV: apertura sin snapshot de su generacion")?;
        let rama = core
            .entry_learning_evidence
            .get(FORENSIC_COIN_ID)
            .and_then(|ramas| ramas.get(reserva.slot))
            .and_then(Option::as_ref)
            .filter(|entrada| entrada.generation == reserva.generation)
            .and_then(|entrada| entrada.branch);
        let slot = self
            .abiertas
            .get_mut(reserva.slot)
            .filter(|slot| slot.is_none())
            .ok_or("FORENSIC_TRADES_CSV: ranura invalida o ya ocupada al abrir")?;
        let mut apertura = AperturaCsv::nueva(posicion, rama);
        apertura.observar(precio);
        *slot = Some(apertura);
        Ok(())
    }

    fn cerrar(
        &mut self,
        core: &GodEngineCore,
        ranuras: [&quantum_arena::position::Position; MAX_SPECTRAL_SLOTS],
        recibo: LocalCloseAccounting,
        cierre: Cierre,
    ) -> Resultado<()> {
        // La transicion de generacion sigue visible si el evento reabre la ranura.
        let apertura = self
            .abiertas
            .iter_mut()
            .zip(ranuras)
            .find_map(|(abierta, ranura)| {
                let generacion = abierta.as_ref()?.generacion;
                if ranura.ultimo_pnl_gen.load(Ordering::Relaxed) == generacion
                    && ranura.generation.load(Ordering::Acquire) != generacion
                {
                    abierta.take()
                } else {
                    None
                }
            })
            .ok_or("FORENSIC_TRADES_CSV: cierre sin apertura de su generacion")?;
        let nocional = recibo.quantity * recibo.exit_price;
        let coincide =
            |maker| core.reality.commission_for_notional(nocional, maker) == Some(recibo.exit_fee);
        let salida_maker = match (coincide(true), coincide(false)) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        self.csv
            .registrar(&apertura, recibo, cierre, salida_maker)
            .map_err(|error| error_csv(&self.ruta, error))
    }

    fn terminar(&mut self) -> Resultado<()> {
        self.csv
            .terminar()
            .map_err(|error| error_csv(&self.ruta, error))
    }
}

fn capturar_evento(
    core: &mut GodEngineCore,
    orden: Option<(bool, f64, f64)>,
    abrio: bool,
    mut csv: Option<&mut RegistroCsv>,
    precio: f64,
) -> Resultado<Option<Cierre>> {
    let cierre = if let Some((es_long, neto, _)) = orden {
        // El nucleo limpia esta contabilidad al procesar el siguiente evento.
        let (contabilidad, moneda) = core
            .take_local_close_accounting(FORENSIC_COIN_ID)
            .zip(core.arena.coins.get(FORENSIC_COIN_ID))
            .ok_or("Cierre sin contabilidad local del nucleo")?;
        let cierre = Cierre {
            es_long,
            motivo: moneda.last_close_reason.load(Ordering::Relaxed),
            neto,
            bruto: contabilidad.gross_pnl,
            fee_entrada: contabilidad.entry_fee,
            fee_salida: contabilidad.exit_fee,
        };
        if let Some(csv) = &mut csv {
            csv.cerrar(core, moneda.positions.slots(), contabilidad, cierre)?;
        }
        Some(cierre)
    } else {
        None
    };
    if let Some(csv) = csv.filter(|_| abrio) {
        csv.abrir(core, precio)?;
    }
    Ok(cierre)
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    if let Err(error) = iniciar_forense() {
        eprintln!("ERROR [FORENSE] {error}");
        std::process::exit(1);
    }
}

fn iniciar_forense() -> Resultado<()> {
    let coordinador = std::thread::Builder::new()
        .name("forensic_backtest".into())
        .stack_size(PILA_FORENSE)
        .spawn(|| {
            if let Some(ruta) = std::env::var_os("FORENSIC_CINTA_BOT").filter(|r| !r.is_empty()) {
                let f = File::open(ruta).map_err(|e| e.to_string())?;
                let r = quantum_engine::cinta_bot::repetir(f).map_err(|e| e.to_string())?;
                println!("{}", serde_json::to_string(&r).map_err(|e| e.to_string())?);
                return if r.coincide() {
                    Ok(())
                } else {
                    Err("divergencia en la cinta".into())
                };
            }
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| format!("No se pudo iniciar Tokio: {error}"))?;
            rt.block_on(run_forensic_backtest())
        })
        .map_err(|error| format!("No se pudo iniciar el coordinador: {error}"))?;
    coordinador
        .join()
        .map_err(|_| "El coordinador forense termino abruptamente".to_string())?
}

async fn run_forensic_backtest() -> Resultado<()> {
    println!("🛡️ ═══════════════════════════════════════════════════════════════");
    println!("🛡️  AUDIT FORENSIC BACKTEST — Paridad 1:1 con LAUNCH_GOD_MODE.bat");
    println!("🛡️ ═══════════════════════════════════════════════════════════════");
    println!();

    // ═══════════════════════════════════════════════════════════════════════
    // PASO 1: Cargar Genoma de Producción (IDÉNTICO a live_trader.rs línea 26)
    // ═══════════════════════════════════════════════════════════════════════
    let offline = std::env::var("FORENSIC_OFFLINE").is_ok_and(|valor| valor.trim() == "1");
    if offline {
        println!(
            "[FORENSIC_OFFLINE] Sin .env ni consultas de red. Macro FRED: cache local o cero."
        );
    } else {
        dotenvy::dotenv().ok();
    }
    std::env::set_var("GOD_NO_HOT_RELOAD", "1");
    let (api_key, api_secret, is_testnet) = if offline {
        (String::new(), String::new(), true)
    } else {
        let is_testnet = std::env::var("USE_TESTNET")
            .unwrap_or("true".to_string())
            .trim()
            .to_lowercase()
            == "true";
        let api_key = if is_testnet {
            std::env::var("BINANCE_DEMO_API_KEY")
                .or_else(|_| std::env::var("BINANCE_TESTNET_API_KEY"))
                .unwrap_or_default()
        } else {
            std::env::var("BINANCE_API_KEY").unwrap_or_default()
        }
        .trim()
        .to_string();
        let api_secret = if is_testnet {
            std::env::var("BINANCE_DEMO_SECRET_KEY")
                .or_else(|_| std::env::var("BINANCE_TESTNET_SECRET_KEY"))
                .unwrap_or_default()
        } else {
            std::env::var("BINANCE_SECRET_KEY").unwrap_or_default()
        }
        .trim()
        .to_string();

        (api_key, api_secret, is_testnet)
    };
    if std::env::var("TG_GENOME_ENV").is_err() {
        std::env::set_var("TG_GENOME_ENV", "prod");
    }
    // D-686 (DÉCIMA OLA): el evolucionador walk-forward evalúa cada candidato
    // pasando su genoma en un fichero. Sin la variable se carga el genoma
    // activo del entorno, como hasta ahora.
    let destino_csv = variable_opcional(VARIABLE_CSV)?
        .as_deref()
        .map(Path::new)
        .map(DestinoCsv::preparar)
        .transpose()?;
    let lote = variable_opcional("FORENSIC_GENOME_PATHS")?;
    let individual = if lote.is_none() {
        variable_opcional("FORENSIC_GENOME_PATH")?
    } else {
        None
    };
    let rutas = rutas_genoma(lote.as_deref(), individual.as_deref())?;
    let mut candidatos = rutas
        .into_iter()
        .map(Candidato::cargar)
        .collect::<Resultado<Vec<_>>>()?;
    let hilos = match variable_opcional("FORENSIC_THREADS")? {
        Some(valor) => valor
            .trim()
            .parse::<NonZeroUsize>()
            .map_err(|error| format!("FORENSIC_THREADS debe ser un entero positivo: {error}"))?,
        None => std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN),
    };
    // QuantumConfig::new usaba este mismo genoma antes de aplicar el candidato.
    let genoma_base = SuperGenotype::load_or_default();
    if candidatos.is_empty() {
        candidatos.push(Candidato {
            genoma: genoma_base.clone(),
            origen: None,
        });
    }

    // F1-089d: el capital de un backtest forense NO es el balance real —el real
    // sólo entra por la wallet en `god_engine`, que lo pide por API con
    // reintento fail-closed—, así que un valor por defecto no puede ser
    // silencioso: se anuncia su origen junto al número y se validan las
    // guardas (finito y positivo) en vez de aceptar cualquier parseo.
    let (initial_capital, origen_capital) = match std::env::var("INITIAL_CAPITAL")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        Some(v) if v.is_finite() && v > 0.0 => (v, "INITIAL_CAPITAL"),
        _ => (
            13.0,
            "ESCENARIO FORENSE por defecto (NO es el balance real de la wallet)",
        ),
    };

    // F3.1 — FIX PARIDAD REAL: antes se instanciaba una NN ALEATORIA
    // (DarkAlphaEngine::new) y el "backtest forense" evaluaba ruido.
    let model_res = dark_alpha_engine::DarkAlphaEngine::load_json("models/DarkAlpha_BTCUSDT.json");
    let nn = match model_res {
        Ok(mut m) => {
            // Verificar si los pesos contienen NaN o Infinito
            let is_corrupt = m
                .layer1
                .weights
                .iter()
                .any(|&w| w.is_nan() || w.is_infinite());
            if is_corrupt {
                println!("⚠️ [DARK ALPHA] Pesos no finitos detectados en models/DarkAlpha_BTCUSDT.json. Regenerando modelo Xavier 54D.");
                let clean = dark_alpha_engine::DarkAlphaEngine::default_model();
                let _ = clean.save_json("models/DarkAlpha_BTCUSDT.json");
                clean
            } else {
                m.init_buffers();
                m.sanitize_denormals();
                m.freeze(); // T-04: inferencia siempre congelada para paridad 1:1 con producción
                println!("🧠 DarkAlpha (Swing NN) REAL cargado y congelado: models/DarkAlpha_BTCUSDT.json");
                m
            }
        }
        Err(e) => {
            println!(
                "⚠️ DarkAlpha_BTCUSDT.json no disponible ({}). Creando modelo 54D inicializado.",
                e
            );
            let clean = dark_alpha_engine::DarkAlphaEngine::default_model();
            let _ = clean.save_json("models/DarkAlpha_BTCUSDT.json");
            clean
        }
    };

    // D-699 (DÉCIMA OLA · auditoría integral): EL FORENSE CARGA LOS MISMOS
    // MODELOS QUE EL BOT VIVO.
    //
    // `god_engine` registra al arrancar TODOS los ficheros de `models/` en el
    // registro global de `NanoForest`, por su nombre de fichero, y el núcleo
    // busca el bosque del símbolo con la clave `{SÍMBOLO}_SCALP`. El forense no
    // registraba ninguno: `NanoForest::get_global("BTCUSDT_SCALP")` devolvía
    // `None` y el ensamble corría sin bosque —sólo red y espectro—. Desde que
    // «la predicción decide» (gate de ensamble en toda entrada), medir sin el
    // bosque es medir otro motor. `backtest_windows` y `evolution` ya lo
    // cargaban; el forense, que es el que valida, no.
    let mut rutas_bosques = std::collections::BTreeMap::new();
    match std::fs::read_dir("models") {
        Ok(entries) => {
            for entry in entries.filter_map(Result::ok) {
                let path = entry.path();
                let ext = path.extension().and_then(|s| s.to_str());
                if ext != Some("json") && ext != Some("bin") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                rutas_bosques.entry(stem.to_owned()).or_insert(path);
            }
        }
        Err(error) => println!("[MODELOS] No se pudo leer models/: {error}"),
    }
    use god_engine_core::ml_inference::NanoForest;
    let bosques: std::collections::HashMap<_, _> = rutas_bosques
        .into_iter()
        .filter_map(|(stem, path)| {
            let bosque = NanoForest::load_model(path.to_str()?).ok()?;
            Some((stem, Arc::new(bosque)))
        })
        .collect();
    let forests_cargados = bosques.len();
    NanoForest::replace_global_map(Arc::new(bosques));

    // D-748 — EL SÍMBOLO DEL FORENSE ES UN PARÁMETRO, NO UN LITERAL.
    //
    // El binario fijaba «BTCUSDT» en el registro, en la clave del modelo y en la
    // consulta de comisiones, así que medir cualquier otra moneda era imposible
    // aunque su tape y su modelo existieran. Y hoy eso importa: desde que la
    // puerta de entrada exige modelo validado del roster (B3.25) y los modelos
    // pasaron a llamarse {SÍMBOLO}_MOTOR, BTCUSDT —que nunca se reentrenó con
    // ese nombre— no puede abrir una sola posición: en la corrida de junio la
    // puerta vetó 99 351 entradas. Un medidor que sólo sabe mirar a la moneda
    // paralizada no mide nada.
    //
    // FORENSIC_SYMBOL fija el símbolo; los filtros (paso, tick, mínimos) salen
    // del registro si el binario los conoce, y si no, de los del instrumento
    // declarado en el propio entorno. El resto del motor es idéntico.
    let forensic_symbol =
        std::env::var("FORENSIC_SYMBOL").unwrap_or_else(|_| "BTCUSDT".to_string());
    let forensic_symbol = forensic_symbol.trim().to_uppercase();
    let (spec_step, spec_tick, spec_min_qty) = match forensic_symbol.as_str() {
        "BTCUSDT" => (0.001, 0.10, 0.001),
        "ETHUSDT" => (0.001, 0.01, 0.001),
        "BNBUSDT" => (0.01, 0.01, 0.01),
        "SOLUSDT" => (1.0, 0.001, 1.0),
        "ATOMUSDT" => (0.01, 0.001, 0.01),
        "NEARUSDT" => (1.0, 0.0001, 1.0),
        // Sin ficha conocida: se declara la rejilla más fina que el tape puede
        // resolver (un paso de 1e-3 y un tick de 1e-5 relativo) y se dice.
        _ => (0.001, 0.00001, 0.001),
    };
    println!(
        "🪙 [SÍMBOLO] Forense sobre {} (paso {}, tick {})",
        forensic_symbol, spec_step, spec_tick
    );
    quantum_arena::symbol_registry::update_registry(vec![
        quantum_arena::symbol_registry::SymbolSpec {
            symbol: forensic_symbol.clone(),
            step_size: spec_step,
            tick_size: spec_tick,
            min_qty: spec_min_qty,
            min_notional: 5.0,
            max_leverage: 125,
            maker_fee: 0.0002,
            taker_fee: 0.0005,
            is_shadow: false,
        },
    ]);

    quantum_arena::symbols::update_dynamic_universe(vec![forensic_symbol.clone()]);
    let fuera_de_roster = risk_engine::copulas_store::pares_fuera_de_roster();
    let riesgo = risk_engine::RiesgoForense::cargar();
    let motor = if NanoForest::get_global(&format!("{forensic_symbol}_MOTOR")).is_some() {
        "presente"
    } else {
        "ausente"
    };
    println!("[MODELOS] {forests_cargados} bosques registrados, {forensic_symbol}_MOTOR {motor}");
    println!(
        "[COPULAS] Pares fuera del universo: {}",
        fuera_de_roster.len()
    );

    // Configurar fees dinámicamente desde API real o baseline VIP0
    // D-694 (DÉCIMA OLA): con claves en `.env` el forense consultaba siempre las
    // comisiones reales de la cuenta (taker 0,04 %) y sin ellas usaba VIP0
    // (0,05 %): el mismo binario daba resultados distintos según el directorio,
    // y hacía una llamada autenticada a Binance en cada corrida. Un backtest de
    // validación fija sus costes de forma explícita: la consulta en vivo sólo
    // ocurre si se pide con FORENSIC_LIVE_FEES=1.
    let live_fees_requested =
        !offline && std::env::var("FORENSIC_LIVE_FEES").is_ok_and(|v| v.trim() == "1");
    let (maker_fee, taker_fee) = if live_fees_requested
        && !api_key.is_empty()
        && !api_secret.is_empty()
    {
        let executor =
            execution_engine::executor::OrderExecutor::new(api_key, api_secret, is_testnet);
        match executor.fetch_commission_rate(&forensic_symbol).await {
            Ok((m, t)) if m > 0.0 && t > 0.0 => {
                println!(
                    "🌍 [API] Comisiones Reales de Binance Extraídas: Maker {:.4}%, Taker {:.4}%",
                    m * 100.0,
                    t * 100.0
                );
                (m, t)
            }
            _ => {
                println!("🌍 [API] Usando comisiones estándar VIP0 de Binance (Maker 0.02%, Taker 0.05%)");
                (0.0002, 0.0005)
            }
        }
    } else {
        println!("🌍 [API] Modo Offline / Sin claves API: Usando comisiones estándar VIP0 (Maker 0.02%, Taker 0.05%)");
        (0.0002, 0.0005)
    };
    // ═══════════════════════════════════════════════════════════════════════
    // PASO 3: Cargar datos históricos de ticks
    // ═══════════════════════════════════════════════════════════════════════
    let mut argumentos: Vec<_> = std::env::args().collect();
    let tope = backtest_engine::tope_cinta(&argumentos)?;
    if let Some(i) = argumentos.iter().position(|a| a == "--max-records") {
        argumentos.drain(i..i + 2);
    }
    let mut posicionales = argumentos.into_iter().skip(1);
    let cli_sym = posicionales.next();
    let data_path = if let Some(sym) = cli_sym {
        if sym.ends_with(".bin") {
            sym
        } else {
            format!("data/{}_ticks.bin", sym.to_uppercase())
        }
    } else {
        std::env::var("FORENSIC_DATA_PATH").unwrap_or_else(|_| "data/BTCUSDT_ticks.bin".to_string())
    };

    // TGB-E: cinta lógica (`.bin`, o `.bin.tgb` verificado entero si el `.bin` no existe). FIX #1475 sigue:
    // ningún expect; un fallo de apertura, de mapeo o de integridad TGB termina con su mensaje.
    let tape = tick_tape::logica::open_logical_tape(
        std::path::Path::new(&data_path),
        tick_tape::tgb::Presupuesto::hasta(tope),
    )
    .map_err(|error| format!("No se pudo abrir {data_path}: {error}"))?;
    let bytes = tape.as_bytes();
    let (origen, payload) =
        cuerpo_de_ticks(bytes).map_err(|error| format!("{data_path}: {error}"))?;
    let (registros, resto) = payload.as_chunks::<{ std::mem::size_of::<RegistroTick>() }>();
    if !resto.is_empty() {
        return Err(format!("{data_path}: registro de tick incompleto"));
    }
    println!("📦 Origen de los datos: {}", origen.descripcion());
    if !origen.es_real() {
        println!(
            "⚠️  [VALIDEZ] Este veredicto NO puede sostener conclusiones de microestructura ni de coste: los datos no son ticks del exchange (D-691)."
        );
    }
    let total_file_ticks = registros.len();
    let max_ticks_env = posicionales
        .next()
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| std::env::var("MAX_TICKS").ok().and_then(|v| v.parse::<usize>().ok()))
        .unwrap_or(total_file_ticks);
    // D-686: FORENSIC_START_TICK desplaza el inicio de la ventana, de modo que
    // las particiones de entrenamiento y validación se evalúan sin copiar datos.
    let start_tick = posicionales
        .next()
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| std::env::var("FORENSIC_START_TICK").ok().and_then(|v| v.parse::<usize>().ok()))
        .unwrap_or(0)
        .min(total_file_ticks);
    let num_ticks = (total_file_ticks - start_tick).min(max_ticks_env);
    if num_ticks < 1000 {
        return Err(format!(
            "Datos insuficientes: {num_ticks} ticks (minimo 1000)"
        ));
    }
    let ticks = registros
        .get(start_tick..start_tick + num_ticks)
        .ok_or("Ventana fuera de la cinta")?;
    let primero = decodificar_tick(ticks.first().ok_or("Cinta sin ticks")?)?;
    let ultimo = decodificar_tick(ticks.last().ok_or("Cinta sin ticks")?)?;
    println!(
        "[DATOS] {num_ticks} ticks cargados desde {data_path} ({:.1} MB)",
        bytes.len() as f64 / 1_048_576.0
    );
    println!(
        "[DATOS] Primer precio: ${:.2} | Ultimo precio: ${:.2}",
        primero.bid_price, ultimo.bid_price,
    );

    let warmup_ticks = 15000.min(num_ticks / 10);
    let primer_tick = decodificar_tick(ticks.get(warmup_ticks).ok_or("Ventana sin replay")?)?;

    // ═══════════════════════════════════════════════════════════════════════
    // F3.1 — MACRO HISTÓRICO REAL (era &[0.0; 54]: la NN swing evaluaba ceros)
    // FRED entrega la serie COMPLETA con fechas: alineamos VIX/S&P/Nasdaq/
    // US10Y/DXY/WTI por fecha a cada barra. Las features crypto cross-exchange
    // no tienen serie histórica accesible — quedan en default y CONSTAN;
    // el macro (la mitad informativa del vector omni) es el REAL de cada día.
    // ═══════════════════════════════════════════════════════════════════════
    if !offline {
        println!("🌐 [MACRO-HIST] Descargando series históricas FRED...");
    }
    let ts_first_ms = primer_tick.timestamp;
    let cosd = chrono::DateTime::<chrono::Utc>::from_timestamp((ts_first_ms / 1000) as i64, 0)
        .map(|d| d.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| "2024-01-01".to_string());

    let fred_series: [(&str, u8); 6] = [
        ("SP500", 0),
        ("NASDAQCOM", 1),
        ("VIXCLS", 2),
        ("DGS10", 3),
        ("DTWEXBGS", 4),
        ("DCOILWTICO", 5),
    ];
    let http = (!offline).then(|| {
        reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(1500))
            .build()
            .unwrap_or_default()
    });
    let mut macro_hist: Vec<Vec<(i64, f64)>> = Vec::new(); // (días desde epoch, valor)
    for (series, _) in &fred_series {
        let cache_path = format!("data/fred_{}_{}.csv", series, cosd);
        let csv_text = if let Ok(cached) = std::fs::read_to_string(&cache_path) {
            println!("   {} → cargado desde caché local {}", series, cache_path);
            cached
        } else if let Some(http) = &http {
            let url = format!(
                "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}&cosd={}",
                series, cosd
            );
            match http.get(&url).send().await {
                Ok(res) if res.status().is_success() => {
                    let text = res.text().await.unwrap_or_default();
                    if !text.is_empty() {
                        let _ = std::fs::write(&cache_path, &text);
                    }
                    text
                }
                _ => String::new(),
            }
        } else {
            String::new()
        };

        let parsed: Vec<(i64, f64)> = csv_text
            .lines()
            .skip(1)
            .filter_map(|l| {
                let mut p = l.split(',');
                let d = p.next()?.trim();
                let v = p.next()?.trim().parse::<f64>().ok()?;
                let date = chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok()?;
                Some((date.and_hms_opt(0, 0, 0)?.and_utc().timestamp() / 86_400, v))
            })
            .collect();
        println!("   {} → {} puntos", series, parsed.len());
        macro_hist.push(parsed);
    }
    let escenario = Escenario {
        ticks,
        start_tick,
        warmup_ticks,
        initial_capital,
        origen_capital,
        genoma_base: &genoma_base,
        nn: &nn,
        riesgo: &riesgo,
        maker_fee,
        taker_fee,
        macro_hist: &macro_hist,
        destino_csv: destino_csv.as_ref(),
        simbolo: &forensic_symbol,
    };
    let resumenes = ejecutar_en_orden(&candidatos, hilos, |g, candidato| {
        simular_genoma(g, candidato, &escenario)
    })?;
    for json in resumenes {
        // Conserva el protocolo de walkforward_evolver.
        println!("FORENSIC_JSON {json}");
    }
    // El contador es global. Los embudos por direccion se emiten por genoma.
    println!(
        "RISK_REJECT agregado_proceso {}",
        risk_engine::reject_report()
    );
    Ok(())
}

struct Escenario<'a> {
    ticks: &'a [RegistroTick],
    start_tick: usize,
    warmup_ticks: usize,
    initial_capital: f64,
    origen_capital: &'a str,
    genoma_base: &'a SuperGenotype,
    nn: &'a dark_alpha_engine::DarkAlphaEngine,
    riesgo: &'a risk_engine::RiesgoForense,
    maker_fee: f64,
    taker_fee: f64,
    macro_hist: &'a [Vec<(i64, f64)>],
    destino_csv: Option<&'a DestinoCsv>,
    simbolo: &'a str,
}

fn simular_genoma(g: usize, candidato: &Candidato, escenario: &Escenario<'_>) -> Resultado<String> {
    let t0 = Instant::now();
    let genome = &candidato.genoma;
    let (initial_capital, origen_capital) = (escenario.initial_capital, escenario.origen_capital);
    let warmup_ticks = escenario.warmup_ticks;
    let num_ticks = escenario.ticks.len();
    let mut ticks = escenario.ticks.iter().map(decodificar_tick);

    log_genoma!(
        g,
        "[GENOMA] Capital Base: ${:.4} [{}]",
        initial_capital,
        origen_capital
    );
    log_genoma!(g, "[GENOMA] Scalp TP Base: {:.6}", genome.scalp_tp_base);
    log_genoma!(g, "[GENOMA] Scalp SL Base: {:.6}", genome.scalp_sl_base);
    log_genoma!(g, "[GENOMA] Swing TP Base: {:.6}", genome.swing_tp_base);
    log_genoma!(g, "[GENOMA] Swing SL Base: {:.6}", genome.swing_sl_base);
    log_genoma!(g);

    // El hilo del genoma ya tiene la pila necesaria para construir el arena.
    let arena = Arc::new(quantum_arena::GlobalArena::from_genome(
        initial_capital,
        escenario.genoma_base,
    ));
    genome.apply_to_arena(&arena);
    let mut core = escenario
        .riesgo
        .construir(|| god_engine_core::GodEngineCore::new(Arc::clone(&arena)));
    core.swing_nn = Some(escenario.nn.clone());
    if candidato.origen.is_some() {
        core.applied_generation.store(u64::MAX, Ordering::Relaxed);
    }
    arena
        .config
        .live_taker_fee
        .store(escenario.taker_fee, Ordering::Relaxed);
    arena
        .config
        .live_maker_fee
        .store(escenario.maker_fee, Ordering::Relaxed);

    // ═══════════════════════════════════════════════════════════════════════
    // PASO 4: Calentamiento (Warm-Up), sin contar operaciones
    // ═══════════════════════════════════════════════════════════════════════
    log_genoma!(
        g,
        "[WARM-UP] Alimentando {} ticks de calentamiento profundo al motor...",
        warmup_ticks
    );

    let features = core
        .feature_engines
        .get_mut(FORENSIC_COIN_ID)
        .ok_or("Motor de caracteristicas ausente")?;
    let mut prev_price = None;
    for tick in ticks.by_ref().take(warmup_ticks) {
        let t = tick?;
        let price = (t.bid_price + t.ask_price) / 2.0;
        // D-747: la cantidad del aggTrade es |bq − aq| (el lado del agresor
        // lleva qty + base y el pasivo sólo base), no su suma. El lado ya se
        // leía bien desde D-717.
        let vol = (t.bid_qty - t.ask_qty).abs();
        let is_buyer_maker = t.ask_qty > t.bid_qty;
        core.arena.update_market_data(
            0,
            t.bid_price,
            t.ask_price,
            t.bid_qty,
            t.ask_qty,
            t.timestamp,
        );
        // D-708: el flujo agregado lo actualiza el núcleo en `process_event`.
        core.arena.update_l2_depth(0, t.bid_qty, t.ask_qty);
        features.process_tick(price, vol, t.timestamp);
        features.update_trade_flow(vol, is_buyer_maker);
        features.update_ofi(t.bid_price, t.ask_price, t.bid_qty, t.ask_qty);
        prev_price = Some(price);
    }
    arena
        .unified_capital
        .store(initial_capital, Ordering::Relaxed);

    log_genoma!(
        g,
        "[WARM-UP] Completado. Los tensores y EMAs estan 100% calibrados."
    );
    log_genoma!(g);

    let macro_lookup = |idx: usize, days: i64| -> f64 {
        let Some(serie) = escenario.macro_hist.get(idx) else {
            return 0.0;
        };
        // Ultimo dato conocido al cierre del dia solicitado.
        let anterior = match serie.binary_search_by_key(&days, |&(dia, _)| dia) {
            Ok(indice) => indice,
            Err(indice) => indice.saturating_sub(1),
        };
        serie.get(anterior).map_or(0.0, |&(_, valor)| valor)
    };
    let omni_state = data_pipeline::omni_multiplexer::OmniState::new();
    let mut last_macro_day = i64::MIN;

    // ═══════════════════════════════════════════════════════════════════════
    // PASO 5: Simulación Forense (tick-by-tick, idéntico a producción)
    // ═══════════════════════════════════════════════════════════════════════
    log_genoma!(
        g,
        "[SIMULACION] Iniciando procesamiento forense de {} ticks...",
        num_ticks - warmup_ticks
    );

    let sim_start = Instant::now();
    let mut total_opens = 0u64;
    let mut cierres = Vec::new();
    let mut csv = escenario
        .destino_csv
        .map(|destino| RegistroCsv::nuevo(destino, g, candidato, escenario.simbolo))
        .transpose()?;
    let mut peak_capital = initial_capital;
    let mut max_drawdown = 0.0f64;
    let mut pnl_series: Vec<f64> = Vec::with_capacity((num_ticks - warmup_ticks) / 100);

    // D-718: piso del medio spread = medio tick del símbolo registrado (el
    // mínimo físicamente representable en ese instrumento), no un importe en
    // dólares. Para BTCUSDT (tick 0,10) vale 0,05, el literal que había; para
    // cualquier otro símbolo deja de ser una fricción inventada.
    let min_half_spread = quantum_arena::symbol_registry::try_spec(0)
        .map(|spec| spec.tick_size * 0.5)
        .unwrap_or(0.0)
        .max(0.0);
    log_genoma!(
        g,
        "[FRICCION] Piso de medio spread: {:.8} (medio tick del simbolo registrado)",
        min_half_spread
    );

    let mut prev_ts: u64 = 0;
    let mut prev_is_buyer_maker = false;

    let (start_timestamp, end_timestamp) = (
        decodificar_tick(
            escenario
                .ticks
                .get(warmup_ticks)
                .ok_or("Ventana sin replay")?,
        )?
        .timestamp,
        decodificar_tick(escenario.ticks.last().ok_or("Cinta sin ticks")?)?.timestamp,
    );
    for (i, tick) in (warmup_ticks..).zip(ticks) {
        let t = tick?;
        let price = (t.bid_price + t.ask_price) / 2.0;
        // D-747: la cantidad del aggTrade es |bq − aq|. La suma (≈1,5·qty con
        // el suelo del codificador) inflaba el tamaño de CADA trade que el
        // núcleo ve en el forense —CVD, VPIN, detección de bloques— frente al
        // vivo, que recibe la cantidad real del exchange.
        let vol = (t.bid_qty - t.ask_qty).abs();
        let anterior = prev_price.replace(price).unwrap_or(price);
        // D-717 (DÉCIMA OLA · auditoría integral): EL LADO AGRESOR VIAJA EN EL
        // DATO, NO SE DEDUCE DEL PRECIO SIMULADO.
        //
        // `binance_vision_sync` codifica el `isBuyerMaker` oficial de cada
        // aggTrade en las cantidades: maker ⇒ (bid = base, ask = qty + base), es
        // decir `bid_qty < ask_qty`.
        // Si las cantidades son simétricas (|bid_qty - ask_qty| < 1e-9, común en sub-ticks
        // de apertura de velas sintéticas), se desambigua bilateralmente con el signo de delta P
        // (tick rule canónica), eliminando el sesgo artificial alcista que asfixiaba los Shorts.
        let is_buyer_maker = if (t.bid_qty - t.ask_qty).abs() < 1e-9 {
            if price < anterior {
                true // Downtick: agresor vendedor (buyer maker)
            } else if price > anterior {
                false // Uptick: agresor comprador (seller maker)
            } else {
                prev_is_buyer_maker
            }
        } else {
            t.bid_qty < t.ask_qty
        };
        prev_is_buyer_maker = is_buyer_maker;

        // Emulación de Slippage Microestructural Realista (Binance L2 Top-of-Book)
        // D-718 (DÉCIMA OLA · auditoría integral): el piso del medio spread es
        // una propiedad del INSTRUMENTO, no un importe en dólares. `0,05` es
        // exactamente medio tick de BTCUSDT: en XRP (~0,55 $) ese mismo piso
        // añade un 9 % por lado y toda operación nace con una pérdida
        // instantánea de ese orden, de modo que el forense era inutilizable
        // fuera de BTC —y las validaciones cruzadas en XRP/SOL/BNB se midieron
        // con él—. Ahora sale del `tick_size` del símbolo registrado.
        //
        // D-752 — EL FORENSE COBRABA EL SPREAD DOS VECES. El tape YA trae el
        // libro: `bid_price` y `ask_price` son las dos puntas. Restar otro
        // medio spread al bid y sumárselo al ask no aplica un suelo: DUPLICA
        // la horquilla (spread simulado = spread del fichero + 2·medio = 2×).
        // Toda la fricción medida por este binario —y con ella las aptitudes
        // de −0,12 a −0,15 con las que se declaró que el motor pierde— se
        // calculó pagando el doble de horquilla en cada entrada y cada salida.
        // El suelo se aplica donde debe: sobre el semi-spread, alrededor del
        // punto medio.
        let mid_tape = (t.bid_price + t.ask_price) * 0.5;
        let half_spread = ((t.ask_price - t.bid_price) / 2.0).max(min_half_spread);
        let sim_bid = mid_tape - half_spread;
        let sim_ask = mid_tape + half_spread;
        let bid_qty = t.bid_qty;
        let ask_qty = t.ask_qty;

        // Update AggTrade and L2 (same as backtest-engine/lib.rs lines 163-165)
        // D-708: el flujo agregado lo actualiza el núcleo en `process_event`.
        core.arena.update_l2_depth(0, bid_qty, ask_qty);

        let ts = t.timestamp;
        let is_minute_kline = prev_ts == 0 || (ts / 60_000) != (prev_ts / 60_000);
        prev_ts = ts;

        // Compute real OBI from bid/ask quantities for depth_obi parameter
        let real_obi = if (bid_qty + ask_qty) > 0.0 {
            (bid_qty - ask_qty) / (bid_qty + ask_qty)
        } else {
            0.0
        };

        // F3.1: features omni con MACRO REAL del día de esta barra.
        // Solo re-consultamos cuando cambia el día (macro es diaria).
        // D-719 (DÉCIMA OLA · auditoría integral): EL MACRO DISPONIBLE EN t ES
        // EL CIERRE DE t−1. `macro_lookup` devuelve el valor con fecha ≤ día, es
        // decir el CIERRE DEL PROPIO DÍA: a las 00:01 UTC el motor ya conocía el
        // S&P, el Nasdaq, el VIX, el DGS10, el DXY y el WTI de la jornada que aún
        // no ha ocurrido, y cuatro de esos seis son features directas del bosque.
        // El evaluador del GA (`booktick_replay`) ya usa t−1 y lo documenta; el
        // binario que dicta el veredicto y alimenta al walk-forward usaba t, de
        // modo que medía con información del futuro y además divergía de la
        // selección y del contrato con el que se entrenó el bosque.
        let day = ((ts / 86_400_000) as i64 - 1).max(0);
        if day != last_macro_day {
            last_macro_day = day;
            use std::sync::atomic::Ordering as Ord2;
            omni_state
                .sp500
                .store(macro_lookup(0, day).to_bits(), Ord2::Relaxed);
            omni_state
                .nasdaq
                .store(macro_lookup(1, day).to_bits(), Ord2::Relaxed);
            omni_state
                .vix
                .store(macro_lookup(2, day).to_bits(), Ord2::Relaxed);
            omni_state
                .us10y
                .store(macro_lookup(3, day).to_bits(), Ord2::Relaxed);
            omni_state
                .dxy
                .store(macro_lookup(4, day).to_bits(), Ord2::Relaxed);
            omni_state
                .oil_wti
                .store(macro_lookup(5, day).to_bits(), Ord2::Relaxed);
        }
        let omni_features = omni_state.get_features();

        if let Some(csv) = &mut csv {
            csv.observar(price);
        }
        let (new_ord_1, closed_ord_1) = core.process_event(
            FORENSIC_COIN_ID,
            false, // is_trade = false for Depth event
            is_minute_kline,
            true, // is_depth = true
            price,
            vol,
            sim_bid,
            sim_ask,
            bid_qty,
            ask_qty,
            real_obi,
            0.0,
            ts,
            false,
            &omni_features,
            false,
        );
        let cierre_1 = capturar_evento(
            &mut core,
            closed_ord_1,
            new_ord_1.is_some(),
            csv.as_mut(),
            price,
        )?;
        // D-717: el lado agresor es el del dato, no una comparación con el
        // libro simulado (que era falsa siempre).
        let sim_trade_buyer_maker = is_buyer_maker;
        let (new_ord_2, closed_ord_2) = core.process_event(
            FORENSIC_COIN_ID,
            true,  // is_trade = true for Trade event
            false, // is_kline_closed = false (already processed)
            false, // is_depth = false
            price,
            vol,
            sim_bid,
            sim_ask,
            bid_qty,
            ask_qty,
            real_obi,
            0.0,
            ts,
            false,
            &omni_features,
            sim_trade_buyer_maker,
        );

        let cierre_2 = capturar_evento(
            &mut core,
            closed_ord_2,
            new_ord_2.is_some(),
            csv.as_mut(),
            price,
        )?;

        let new_ords: [Option<(bool, f64, f64, f64, f64)>; 2] = [new_ord_1, new_ord_2];
        for _new_ord in new_ords.into_iter().flatten() {
            total_opens += 1;
        }

        // DEEP DIAGNOSTIC: Log ML predictions, features, and signal flow every 100k ticks
        if i < warmup_ticks + 5 || (i % 100_000 == 0) {
            let features = core
                .feature_engines
                .get(FORENSIC_COIN_ID)
                .ok_or("Motor de caracteristicas ausente")?;
            let atr_pct = features.get_atr_pct();
            let ml_prob = core.last_ml_prob;
            let regime = features.get_market_regime();
            let hurst = features.get_features().get(1).copied().unwrap_or(f32::NAN);
            let fast_intent = core
                .last_fast_intent
                .get(FORENSIC_COIN_ID)
                .ok_or("Intencion rapida ausente")?;
            let current_cap = arena.unified_capital.load(Ordering::Relaxed);
            let ml_threshold = arena.config.ml_threshold_long.load(Ordering::Relaxed);

            log_genoma!(g, "[DEEP TRACE] i={}: atr={:.8} ml_prob={:.4} ml_thresh={:.4} regime={:?} fast_sig={:?} cap={:.2} obi={:.4} hurst={:.4}",
                i, atr_pct, ml_prob, ml_threshold, regime, fast_intent.signal, current_cap, real_obi, hurst);
        }

        for cierre in [cierre_1, cierre_2].into_iter().flatten() {
            cierres.push(cierre);
            log_genoma!(
                g,
                "[TRADE #{:02}] dir={:5} reason={:7} net=${:+.4} gross=${:+.4} cap=${:.4}",
                cierres.len(),
                if cierre.es_long { "LONG" } else { "SHORT" },
                nombre_motivo(cierre.motivo),
                cierre.neto,
                cierre.bruto,
                arena.unified_capital.load(Ordering::Relaxed)
            );
        }

        // Drawdown tracking
        let current_cap = arena.unified_capital.load(Ordering::Relaxed);
        if current_cap > peak_capital {
            peak_capital = current_cap;
        }
        let dd = if peak_capital > 0.0 {
            (peak_capital - current_cap) / peak_capital
        } else {
            0.0
        };
        if dd > max_drawdown {
            max_drawdown = dd;
        }

        // Sample equity curve every 1000 ticks
        if (i - warmup_ticks) % 1000 == 0 {
            pnl_series.push(current_cap);
        }

        // Margin Call
        if current_cap <= 0.0 {
            log_genoma!(
                g,
                "[MARGIN CALL] Capital agotado en tick {}. Abortando simulacion.",
                i
            );
            break;
        }

        // Progress report every 10% of ticks
        if (i - warmup_ticks) % ((num_ticks - warmup_ticks) / 10).max(1) == 0 && i > warmup_ticks {
            let pct = ((i - warmup_ticks) as f64 / (num_ticks - warmup_ticks) as f64) * 100.0;
            log_genoma!(
                g,
                "    {:.0}% - Capital: ${:.4} | Trades: {} | DD: {:.2}%",
                pct,
                current_cap,
                cierres.len(),
                max_drawdown * 100.0
            );
        }
    }

    let fecha = |timestamp: u64| {
        i64::try_from(timestamp)
            .ok()
            .and_then(chrono::DateTime::<chrono::Utc>::from_timestamp_millis)
            .map_or_else(
                || timestamp.to_string(),
                |fecha| fecha.format("%Y-%m-%d %H:%M:%S").to_string(),
            )
    };

    let sim_elapsed = sim_start.elapsed();
    if let Some(csv) = &mut csv {
        csv.terminar()?;
    }
    let total_trades = cierres.len();
    let resumen = resumir(&cierres);
    let reason_tp = resumen.salidas_por("TP");
    let reason_sl = resumen.salidas_por("SL");
    let reason_trail = resumen.salidas_por("TRAIL");
    let reason_zombie = resumen.salidas_por("ZOMBIE");
    let reason_toxic = resumen.salidas_por("TOXIC");
    let reason_decay = resumen.salidas_por("DECAY");
    let reason_harvest = resumen.salidas_por("HARVEST");
    let gross_roi = if initial_capital > 0.0 {
        resumen.gross_pnl / initial_capital
    } else {
        0.0
    };
    let final_capital = arena.unified_capital.load(Ordering::Relaxed);
    let roi = if initial_capital > 0.0 {
        (final_capital - initial_capital) / initial_capital
    } else {
        0.0
    };
    let gross_win_rate = if total_trades > 0 {
        resumen.gross_wins as f64 / total_trades as f64
    } else {
        0.0
    };
    let net_win_rate = if total_trades > 0 {
        resumen.wins as f64 / total_trades as f64
    } else {
        0.0
    };

    // Calcular Sharpe simplificado sobre la curva de equity
    let sharpe = if pnl_series.len() > 2 {
        let returns: Vec<f64> = pnl_series
            .windows(2)
            .map(|w| (w[1] - w[0]) / w[0].max(1e-10))
            .collect();
        let mean_ret = returns.iter().sum::<f64>() / returns.len() as f64;
        let variance = returns.iter().map(|r| (r - mean_ret).powi(2)).sum::<f64>()
            / (returns.len() - 1) as f64;
        let std_dev = variance.sqrt();
        if std_dev > 0.0 {
            mean_ret / std_dev
        } else {
            0.0
        }
    } else {
        0.0
    };

    // ═══════════════════════════════════════════════════════════════════════
    // PASO 6: Reporte Final
    // ═══════════════════════════════════════════════════════════════════════
    log_genoma!(g);
    log_genoma!(g, "  VEREDICTO FORENSE - PARIDAD 1:1 CON PRODUCCION");
    log_genoma!(g);
    log_genoma!(
        g,
        "   Periodo:           {} a {}",
        fecha(start_timestamp),
        fecha(end_timestamp)
    );
    log_genoma!(g, "   Capital Inicial:   ${:.4}", initial_capital);
    log_genoma!(g, "   Capital Final:     ${:.4}", final_capital);
    log_genoma!(
        g,
        "   GROSS PnL:         ${:.4} (Antes de fees)",
        resumen.gross_pnl
    );
    log_genoma!(g, "   Total Fees Paid:   ${:.4}", resumen.fees_total);
    log_genoma!(
        g,
        "   NET PnL:           ${:.4} (Despues de fees)",
        resumen.net_pnl
    );
    log_genoma!(g, "   GROSS ROI:         {:.2}%", gross_roi * 100.0);
    log_genoma!(g, "   NET ROI:           {:.2}%", roi * 100.0);
    log_genoma!(g, "   Trades Totales:    {}", total_trades);
    log_genoma!(
        g,
        "   GROSS Wins:        {} ({:.1}%) [Sin comisiones]",
        resumen.gross_wins,
        gross_win_rate * 100.0
    );
    log_genoma!(
        g,
        "   NET Wins:          {} ({:.1}%) [Post-Comisiones]",
        resumen.wins,
        net_win_rate * 100.0
    );
    log_genoma!(g, "   NET Losses:        {}", resumen.losses);
    log_genoma!(
        g,
        "   LONG Trades:       {} | NET Wins: {} ({:.1}%) | Net PnL: ${:.4}",
        resumen.trades_long,
        resumen.long_wins,
        if resumen.trades_long > 0 {
            resumen.long_wins as f64 / resumen.trades_long as f64 * 100.0
        } else {
            0.0
        },
        resumen.net_long
    );
    log_genoma!(
        g,
        "   SHORT Trades:      {} | NET Wins: {} ({:.1}%) | Net PnL: ${:.4}",
        resumen.trades_short,
        resumen.short_wins,
        if resumen.trades_short > 0 {
            resumen.short_wins as f64 / resumen.trades_short as f64 * 100.0
        } else {
            0.0
        },
        resumen.net_short
    );
    log_genoma!(g,
        "   Exit Reasons:      TP: {} | SL: {} | TRAIL: {} | HARVEST: {} | ZOMBIE: {} | TOXIC: {} | DECAY: {}",
        reason_tp, reason_sl, reason_trail, reason_harvest, reason_zombie, reason_toxic, reason_decay
    );
    log_genoma!(g, "   Max Drawdown:      {:.2}%", max_drawdown * 100.0);
    log_genoma!(g, "   Sharpe Ratio:      {:.4}", sharpe);
    log_genoma!(g, "   Continuous Opens:  {}", total_opens);
    log_genoma!(g, "   Continuous Closes: {}", total_trades);
    log_genoma!(g, "    Tiempo Simulacion: {:?}", sim_elapsed);
    log_genoma!(g, "    Tiempo Total:      {:?}", t0.elapsed());
    log_genoma!(g, "   Ticks Procesados:  {}", num_ticks - warmup_ticks);
    log_genoma!(
        g,
        "   Velocidad:         {:.0} ticks/seg",
        (num_ticks - warmup_ticks) as f64 / sim_elapsed.as_secs_f64()
    );
    log_genoma!(g);

    // Diagnóstico de divergencia
    if total_trades == 0 {
        log_genoma!(g, "[DIAGNOSTICO] CERO TRADES generados. Posibles causas:");
        log_genoma!(g, "   1. ML thresholds demasiado altos (Scalp OBI: {:.4}, Swing L: {:.4}, Swing S: {:.4})",
            genome.scalp_obi_threshold, genome.ml_threshold_long, genome.ml_threshold_short);
        log_genoma!(
            g,
            "   2. ATR thresholds muy restrictivos (ATR min: {:.6})",
            genome.dynamic_atr_min
        );
        log_genoma!(
            g,
            "   3. Capital insuficiente para notional minimo con el leverage actual"
        );
        log_genoma!(g, "   4. Kill switch activado (verificar macro features)");
    } else if roi < -0.5 {
        log_genoma!(
            g,
            "[DIAGNOSTICO] PERDIDA SEVERA (>{:.0}%). Este genoma NO es seguro para produccion.",
            roi.abs() * 100.0
        );
        log_genoma!(
            g,
            "   Recomendacion: Ejecutar el Evolver antes de pasar a mainnet."
        );
    } else if roi > 0.0 {
        log_genoma!(
            g,
            "[DIAGNOSTICO] Rendimiento POSITIVO. Genoma potencialmente apto para produccion."
        );
        if roi > 1.0 {
            log_genoma!(g, "    PRECAUCION: ROI > 100% puede indicar overfitting o falta de penalizacion de slippage.");
        }
    }

    let informe = ForensicJson {
        start_tick: escenario.start_tick,
        ticks: num_ticks,
        start_ts: start_timestamp,
        end_ts: end_timestamp,
        initial_capital,
        final_capital,
        net_roi: roi,
        gross_roi,
        trades: total_trades,
        net_wins: resumen.wins,
        max_drawdown,
        sharpe: if sharpe.is_finite() { sharpe } else { 0.0 },
        tp: reason_tp,
        sl: reason_sl,
        trail: reason_trail,
        zombie: reason_zombie,
        toxic: reason_toxic,
        resumen: &resumen,
        origen: candidato.origen.as_ref(),
    };
    let json = informe.serializar()?;
    // Diagnóstico por dirección del embudo de entrada (sólo telemetría).
    log_genoma!(g, "{}", core.diag_dir.report());
    // CL-166: el libro de la sombra Kelly (CL-164), LH-04 frente al Kelly
    // legado, por moneda con cierres (sólo telemetría).
    for coin_id in 0..arena.coins.len() {
        if let Some(linea) = risk_engine::RiskEngine::informe_sombra_kelly(&arena, coin_id) {
            log_genoma!(g, "SOMBRA_KELLY {linea}");
        }
    }

    log_genoma!(g);
    log_genoma!(g, "FIN DE AUDITORIA FORENSE");
    Ok(json)
}
