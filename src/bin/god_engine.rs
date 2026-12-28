#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use futures_util::StreamExt;
use quantum_engine::host_oms::cartera::{self, FaseCartera, FrenoCartera};
use quantum_engine::parsers;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio::time::{sleep, Duration};

use audit_engine::drift_auditor::{DictamenControl, DriftAuditor, PasoControl, VentanaControl};
use god_engine_core::orchestrator::PhaseOrchestrator;
use quantum_engine::cinta_bot::{EventoControl, Grabador};

use execution_engine::executor::{ActivePosition, ExecutionProvider};
mod cartera_f1_control;
use execution_engine::OrderRegistry;
use redb::{Database, ReadableTable, TableDefinition};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
const CAPITAL_TABLE: TableDefinition<u32, f64> = TableDefinition::new("capital_state");

// Removed ActiveExecutor

use quantum_engine::config::TensorConfig;
use quantum_engine::env_manager::EnvManager;
use telemetry_engine::telemetry;

/// MW: startup and polling share source selection and success-only bookkeeping.
/// Loading is not statistical promotion; errors must remain visible and retryable.
fn refresh_ml_models(tracker: &mut god_engine_core::model_reload::ModelReloadTracker) {
    let scan = tracker.scan(std::path::Path::new("models"), |key, path| {
        let source = path
            .to_str()
            .ok_or_else(|| "model path is not UTF-8".to_string())?;
        god_engine_core::ml_inference::NanoForest::load_global_from_source(key, source)
            .map_err(|error| error.to_string())
    });
    match scan {
        Ok(events) => {
            for event in events {
                match event.result {
                Ok(()) => telemetry_server::telemetry_log!(
                    "🧠 [ML-RELOAD] Loaded {} (requested path: {})", event.key, event.path.display()),
                // CL-141: el reintento sigue cada 10 s; el aviso sólo cuando
                // el rechazo es nuevo (otra fuente u otro error).
                Err(_) if event.repetido => {}
                Err(error) => telemetry_server::telemetry_log!(
                    "⚠️ [ML-RELOAD] Rejected {} (requested path: {}): {} (will retry; no se repite mientras no cambie)",
                    event.key, event.path.display(), error),
            }
            }
        }
        Err(error) => {
            let error = error.to_string();
            if tracker.error_de_escaneo_nuevo(&error) {
                telemetry_server::telemetry_log!(
                    "⚠️ [ML-RELOAD] Cannot scan models: {} (will retry; no se repite mientras no cambie)", error);
            }
        }
    }
}

/// B1.2/B1.3: precios de protección desde las CURVAS del genoma — mismo
/// criterio del camino en vivo (X-030/X-016): curva de horizonte por dos
/// puntos (bases scalp/swing del arena.config, ambas genes) evaluada en la
/// τ de ENTRADA de la posición; τ desconocida (posición adoptada tras
/// reinicio) ⇒ ancla rápida (comportamiento conservador). Sustituye los
/// ±2.5%/±1.5% hardcodeados del restore de arranque.
/// LG-8 (Línea G, G046) — FEE-BREAKER CON EVIDENCIA, NO CON TRES CIERRES.
///
/// QUÉ ESTABA MAL: el breaker suspendía un símbolo hasta 12 h con `trades ≥ 3`,
/// `neto < 0` y `fees > bruto ganador`. `trades` contaba registros
/// REALIZED_PNL (llenados, no operaciones) y tres cierres sin ganadora pasan
/// por azar con frecuencia (1−p)³ aunque la esperanza sea positiva: con RR
/// 2,25 y p = 0,40 ≈ 22 % de falsas suspensiones. La duración era «4 h por
/// unidad de ofensa», un literal.
///
/// QUÉ GARANTIZA: (i) un cierre es un grupo de registros REALIZED_PNL del
/// mismo símbolo separados ≤ 1 s (los llenados de una misma orden); (ii) se
/// suspende sólo si además la cola binomial P(X ≤ ganadoras | n, p*) ≤ α, con
/// p* el equilibrio de la geometría del genoma a la τ de la ventana: si la
/// esperanza es positiva (p ≥ p*) la tasa de falsas suspensiones es ≤ α;
/// (iii) la suspensión dura hasta que el cierre más antiguo de la evidencia
/// sale de la ventana: sin operaciones nuevas, la evidencia caduca sola.
#[derive(Debug, Clone, Copy, PartialEq)]
struct CierreAgregado {
    t_ms: u64,
    bruto: f64,
}

/// CL-120: escribe una foto del estado aprendido. Un fallo se registra y no
/// detiene al motor (el siguiente cierre vuelve a intentarlo).
fn escribir_estado_aprendido(
    ruta: &std::path::Path,
    foto: &god_engine_core::estado_aprendido::EstadoAprendido,
) -> std::io::Result<()> {
    let resultado = god_engine_core::estado_aprendido::guardar(ruta, foto);
    if let Err(e) = &resultado {
        telemetry_server::telemetry_log!(
            "⚠️ [ESTADO] no se pudo guardar {}: {}",
            ruta.display(),
            e
        );
    }
    resultado
}

/// CL-120: entrega la foto al hilo escritor. Si ese hilo no existe (no se
/// pudo crear al arrancar), el canal está cerrado y la foto se escribe aquí.
fn enviar_estado_aprendido(
    tx: &std::sync::mpsc::Sender<god_engine_core::estado_aprendido::EstadoAprendido>,
    ruta: &std::path::Path,
    foto: god_engine_core::estado_aprendido::EstadoAprendido,
) {
    if let Err(std::sync::mpsc::SendError(foto)) = tx.send(foto) {
        let _ = escribir_estado_aprendido(ruta, &foto);
    }
}

/// Agrupa registros (tiempo, PnL realizado) de UN símbolo en cierres: un
/// registro a ≤ `separacion_ms` del anterior pertenece al mismo cierre.
fn agrupar_cierres(mut registros: Vec<(u64, f64)>, separacion_ms: u64) -> Vec<CierreAgregado> {
    registros.retain(|(_, v)| v.is_finite() && *v != 0.0);
    registros.sort_by_key(|(t, _)| *t);
    let mut out: Vec<CierreAgregado> = Vec::new();
    let mut ultimo_t = 0u64;
    for (t, v) in registros {
        match out.last_mut() {
            Some(c) if t.saturating_sub(ultimo_t) <= separacion_ms => c.bruto += v,
            _ => out.push(CierreAgregado { t_ms: t, bruto: v }),
        }
        ultimo_t = t;
    }
    out
}

// CABLEADOV7 §2 (pedido CABLEADO HOST v7): productor de `outputs/income_demo.jsonl`.
// Exporta TODAS las filas de income de la pasada del FEE-BREAKER, antes de la
// partición por activo y del filtro por símbolo, sin mutarlas ni consultar otra
// vez el exchange. Es solo E/S: ninguna decisión lee este archivo. No acredita
// cobertura del exchange ni conciliación: los campos salen como llegaron
// (`trade_id` vacío y `tran_id` 0 se exportan así, sin fabricarlos).
const INCOME_DEMO_DIR: &str = "outputs";
const INCOME_DEMO_ARCHIVO: &str = "income_demo.jsonl";
const MS_POR_DIA_UTC: u64 = 86_400_000;

/// Publica `bytes` en `destino`: temporal propio en la misma carpeta, `sync_all`
/// y renombrado sobre el final. Si algo falla solo se retira el temporal propio;
/// el archivo final anterior queda como estaba.
fn publicar_archivo_atomico(destino: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let nombre = destino
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let temporal = destino.with_file_name(format!(".{nombre}.tmp-{}", std::process::id()));
    let escrito = (|| {
        let mut f = std::fs::File::create(&temporal)?;
        f.write_all(bytes)?;
        f.sync_all()
    })();
    let publicado = escrito.and_then(|()| std::fs::rename(&temporal, destino));
    if publicado.is_err() {
        let _ = std::fs::remove_file(&temporal);
    }
    publicado
}

/// Una fila con el contrato de `parse_income_jsonl` (`report_demo_run.rs`):
/// `symbol`, `income_type`, `income`, `time_ms`, `trade_id`, `tran_id`, `asset`.
fn fila_income_jsonl(e: &execution_engine::order_types::IncomeEntry) -> String {
    serde_json::json!({
        "symbol": e.symbol,
        "income_type": e.income_type,
        "income": e.income,
        "time_ms": e.time,
        "trade_id": e.trade_id,
        "tran_id": e.tran_id,
        "asset": e.asset,
    })
    .to_string()
}

/// Día UTC `AAAAMMDD` de una marca epoch-ms (nombre del histórico rotado).
fn dia_utc(epoch_ms: u64) -> String {
    i64::try_from(epoch_ms)
        .ok()
        .and_then(chrono::DateTime::from_timestamp_millis)
        .map(|d| d.format("%Y%m%d").to_string())
        .unwrap_or_else(|| format!("dia{}", epoch_ms / MS_POR_DIA_UTC))
}

/// Rotación diaria: si el final es de otro día UTC (por su fecha de
/// modificación), se renombra a `income_demo.<AAAAMMDD>[.n].jsonl` sin pisar un
/// histórico existente. Nunca borra.
fn rotar_income_si_cambio_el_dia(
    final_income: &std::path::Path,
    ahora_ms: u64,
) -> std::io::Result<Option<std::path::PathBuf>> {
    let meta = match std::fs::metadata(final_income) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let modificado_ms = meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    if modificado_ms / MS_POR_DIA_UTC == ahora_ms / MS_POR_DIA_UTC {
        return Ok(None);
    }
    let dir = final_income
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let dia = dia_utc(modificado_ms);
    for n in 0..u32::MAX {
        let nombre = if n == 0 {
            format!("income_demo.{dia}.jsonl")
        } else {
            format!("income_demo.{dia}.{n}.jsonl")
        };
        let destino = dir.join(nombre);
        if !destino.exists() {
            std::fs::rename(final_income, &destino)?;
            return Ok(Some(destino));
        }
    }
    Err(std::io::Error::other(
        "sin nombre libre para el histórico de income",
    ))
}

/// Escribe las filas de la pasada en `dir/income_demo.jsonl` (unión con lo ya
/// publicado ese día; una fila idéntica byte a byte no se repite). Devuelve
/// cuántas filas nuevas añadió. Las líneas previas se conservan tal cual.
fn escribir_income_jsonl(
    dir: &std::path::Path,
    entries: &[execution_engine::order_types::IncomeEntry],
    ahora_ms: u64,
) -> std::io::Result<usize> {
    std::fs::create_dir_all(dir)?;
    let final_income = dir.join(INCOME_DEMO_ARCHIVO);
    rotar_income_si_cambio_el_dia(&final_income, ahora_ms)?;
    // Un final ilegible (no UTF-8) devuelve error y no se reescribe.
    let previo = match std::fs::read_to_string(&final_income) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    let filas: Vec<String> = entries.iter().map(fila_income_jsonl).collect();
    let mut vistas: std::collections::HashSet<&str> =
        previo.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut salida = previo.clone();
    if !salida.is_empty() && !salida.ends_with('\n') {
        salida.push('\n');
    }
    let mut nuevas = 0usize;
    for f in &filas {
        if vistas.insert(f.as_str()) {
            salida.push_str(f);
            salida.push('\n');
            nuevas += 1;
        }
    }
    if nuevas == 0 && final_income.exists() {
        return Ok(0);
    }
    publicar_archivo_atomico(&final_income, salida.as_bytes())?;
    Ok(nuevas)
}

// CABLEADOV7 §3: embudo del host (`FunnelCounter` de telemetry-server). Mide; no
// decide: ninguna rama del motor lee este contador.
/// Cubo horario de la clave del embudo: `epoch-ms / 3_600_000` (convención de `FunnelKey`).
const EMBUDO_MS_POR_CUBO: u64 = 3_600_000;
/// Clave agregada del aplanado inmune: `flatten_*` devuelve un conteo sin símbolos,
/// así que no se atribuye a ninguno.
const EMBUDO_CLAVE_APLANADO_INMUNE: &str = "AGREGADO_APLANADO_INMUNE";
/// Retención de la deduplicación FLATTEN: el tope de la ventana rodante del
/// FEE-BREAKER (`window_ms`, acotada a 48 h). Un cierre más viejo ya no vuelve en
/// ninguna pasada.
const EMBUDO_RETENCION_FLATTEN_MS: u64 = 48 * 3_600_000;
const EMBUDO_DEMO_DIR: &str = "outputs";
const EMBUDO_DEMO_ARCHIVO: &str = "funnel_demo.json";

/// Contador del embudo del proceso.
static EMBUDO_HOST: std::sync::LazyLock<telemetry_server::funnel::FunnelCounter> =
    std::sync::LazyLock::new(telemetry_server::funnel::FunnelCounter::new);

fn epoch_ms_host() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Posiciones cerradas por un intento del aplanado: el SEGUNDO componente de
/// `Ok((cancelaciones, cerradas))` (`executor.rs`, `aplanar_cuenta`). Un `Err` no
/// aporta un conteo observado (puede haber efectos parciales): `None`, no cero.
fn cierres_del_aplanado(resultado: &Result<(usize, usize), String>) -> Option<u64> {
    match resultado {
        Ok((_cancelaciones, cerradas)) => u64::try_from(*cerradas).ok(),
        Err(_) => None,
    }
}

/// Suma al embudo (`IMMUNE_SYSTEM`) los cierres observados de un intento, bajo la
/// clave agregada y el cubo horario de `epoch_ms` (reloj de pared del host al
/// terminar el intento). Devuelve lo sumado.
fn registrar_aplanado_inmune_en_embudo(
    contador: &telemetry_server::funnel::FunnelCounter,
    resultado: &Result<(usize, usize), String>,
    epoch_ms: u64,
) -> Option<u64> {
    let cerradas = cierres_del_aplanado(resultado)?;
    contador.record_immune_veto(
        EMBUDO_CLAVE_APLANADO_INMUNE,
        epoch_ms / EMBUDO_MS_POR_CUBO,
        cerradas,
    );
    Some(cerradas)
}

/// Cierres agrupados de una pasada del FEE-BREAKER al embudo (`FLATTEN`), una vez
/// por `(símbolo, t_ms)` aunque la ventana rodante los traiga en varias pasadas.
/// Mide cierres agrupados del breaker; no prueba que los causara el inmune.
fn registrar_flatten_en_embudo(
    contador: &telemetry_server::funnel::FunnelCounter,
    vistos: &mut std::collections::HashSet<(String, u64)>,
    simbolo: &str,
    cierres: &[CierreAgregado],
    ahora_ms: u64,
) -> u64 {
    let desde = ahora_ms.saturating_sub(EMBUDO_RETENCION_FLATTEN_MS);
    vistos.retain(|(_, t)| *t >= desde);
    let mut nuevos = 0u64;
    for c in cierres {
        if vistos.insert((simbolo.to_string(), c.t_ms)) {
            contador.record_death(
                telemetry_server::funnel::FunnelGate::Flatten,
                simbolo,
                c.t_ms / EMBUDO_MS_POR_CUBO,
            );
            nuevos += 1;
        }
    }
    nuevos
}

/// Vuelca los totales por compuerta (`funnel_totals_by_gate`, mapa de cadenas) a
/// `dir/funnel_demo.json`, publicación temporal + final. Es lo que lee `--funnel`.
fn volcar_embudo_json(
    contador: &telemetry_server::funnel::FunnelCounter,
    dir: &std::path::Path,
) -> std::io::Result<std::collections::BTreeMap<String, u64>> {
    std::fs::create_dir_all(dir)?;
    let mapa = telemetry_server::report_demo_run::funnel_totals_by_gate(contador);
    let texto = serde_json::to_string_pretty(&mapa).map_err(std::io::Error::other)?;
    publicar_archivo_atomico(&dir.join(EMBUDO_DEMO_ARCHIVO), texto.as_bytes())?;
    Ok(mapa)
}

// CABLEADOV7 §4: banco de contadores de la sección C (`demo_counters`). Mide; no
// decide: ninguna rama del motor lee estos contadores. Se publica con
// `render_registry` al apagar.
static CONTADORES_DEMO: std::sync::LazyLock<telemetry_server::demo_counters::ContadoresDemo> =
    std::sync::LazyLock::new(telemetry_server::demo_counters::ContadoresDemo::new);
/// Motivo de cierre de las piernas del bracket (`trade_accounting`, `trigger_kind`).
const MOTIVO_CIERRE_BRACKET: &str = "BRACKET_EXCHANGE";

/// Una entrada dimensionada por la rama bootstrap de la envolvente (sin
/// evidencia: `posterior.n() < 30`). `!operable` = la envolvente la habría vetado.
/// Cuenta la entrada preparada en bootstrap, no una orden confirmada por el exchange.
fn contar_bootstrap(
    contadores: &telemetry_server::demo_counters::ContadoresDemo,
    operable: bool,
) -> u64 {
    contadores.registrar_bootstrap(!operable)
}

/// Un cierre bracket CONTABILIZADO (no el suprimido por la deduplicación con el
/// core), con su neto ya admitido por `checked_numeric_net_pnl`. Es dinero del
/// host, no conciliado con el income del exchange.
fn contar_cierre_bracket(
    contadores: &telemetry_server::demo_counters::ContadoresDemo,
    net_bc: f64,
) -> Result<u64, telemetry_server::demo_counters::ErrorContador> {
    contadores.registrar_cierre(MOTIVO_CIERRE_BRACKET, net_bc)
}

/// P(X ≤ k) con X ~ Binomial(n, p), sumando en espacio logarítmico.
fn cola_binomial_izquierda(n: usize, k: usize, p: f64) -> f64 {
    if !(p.is_finite() && p > 0.0 && p < 1.0) || k >= n {
        return 1.0;
    }
    let (lp, lq) = (p.ln(), (1.0 - p).ln());
    let mut log_comb = 0.0f64; // ln C(n, 0)
    let mut total = 0.0f64;
    for i in 0..=k {
        if i > 0 {
            log_comb += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        total += (log_comb + i as f64 * lp + (n - i) as f64 * lq).exp();
    }
    total.min(1.0)
}

/// Decisión del breaker para un símbolo: `Some(hasta_ms)` si suspende.
fn decision_fee_breaker(
    cierres: &[CierreAgregado],
    funding: f64,
    fees: f64,
    p_equilibrio: f64,
    alfa: f64,
    ventana_ms: u64,
) -> Option<u64> {
    let n = cierres.len();
    if n == 0 || !fees.is_finite() {
        return None;
    }
    let bruto: f64 = cierres.iter().map(|c| c.bruto).sum();
    let bruto_ganador: f64 = cierres
        .iter()
        .filter(|c| c.bruto > 0.0)
        .map(|c| c.bruto)
        .sum();
    let ganadoras = cierres.iter().filter(|c| c.bruto > 0.0).count();
    let neto = bruto + if funding.is_finite() { funding } else { 0.0 } - fees;
    if !(neto < 0.0 && fees > bruto_ganador) {
        return None;
    }
    if cola_binomial_izquierda(n, ganadoras, p_equilibrio) > alfa {
        return None;
    }
    let mas_antiguo = cierres.iter().map(|c| c.t_ms).min()?;
    Some(mas_antiguo.saturating_add(ventana_ms))
}

/// LG-2 (Línea G) — FILTRO DE SALTO: UN PICO AISLADO NO ES UN CAMBIO DE NIVEL.
///
/// QUÉ ESTABA MAL: el filtro de «flash crash» comparaba cada tick con el
/// último tick ACEPTADO del anillo y descartaba los que saltaban más que el
/// gen `flash_crash_jump_pct`. Los descartados no entran al anillo, así que
/// tras un salto REAL de nivel (un hueco del WS, una cascada) todos los ticks
/// siguientes —ya al nuevo nivel— se comparaban con el precio viejo y se
/// descartaban para siempre: la moneda quedaba ciega (sin gestión de sus
/// posiciones en el núcleo, sin señales) hasta reiniciar el proceso.
///
/// QUÉ GARANTIZA: un tick anómalo se descarta y se recuerda. Si el siguiente
/// tick anómalo confirma el mismo nivel (dista del recordado no más que el
/// propio gen), el salto es un cambio de nivel y se acepta. Un pico aislado
/// —el siguiente tick vuelve al nivel previo y pasa el filtro normal— sigue
/// descartado, y el recuerdo se borra con cualquier tick aceptado. Devuelve
/// `(aceptar, nuevo_pendiente)`; `pendiente = 0` significa sin recuerdo.
fn filtro_de_salto(precio_previo: f64, pendiente: f64, precio: f64, max_salto: f64) -> (bool, f64) {
    if !(precio_previo > 0.0) || !(max_salto > 0.0) || !max_salto.is_finite() {
        return (true, 0.0);
    }
    let salto = (precio - precio_previo).abs() / precio_previo;
    if salto <= max_salto {
        return (true, 0.0);
    }
    if pendiente > 0.0 && (precio - pendiente).abs() / pendiente <= max_salto {
        // Segundo tick anómalo en el mismo nivel: cambio de nivel confirmado.
        return (true, 0.0);
    }
    (false, precio)
}

fn genome_protection_prices(
    arena: &quantum_arena::GlobalArena,
    symbol: &str,
    is_long: bool,
    entry_price: f64,
    entry_tau_ms: u64,
) -> (f64, f64) {
    use quantum_arena::temporal_spectrum::{TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS};
    // C-05 (informe decimocuarto) — CLAMP AL DOMINIO DE LAS ANCLAS: la
    // fusión espectral viva puede degenerar (journal con tau_ms =
    // 4 611 686 018 427 ≈ 146 años) y la extrapolación exponencial
    // fuera de banda producía desnudez (+65%/−32%). La curva sólo tiene
    // validez ENTRE sus anclas: τ≤0 (adoptada sin diario) colapsa al
    // ancla rápida y τ degenerada colapsa al ancla lenta.
    let tau_eff = (entry_tau_ms as f64).clamp(TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS);
    let o = Ordering::Relaxed;
    // G0-5 (Ola Ω14): FUENTE ÚNICA de brackets continuos desde arena.config.tp_at_tau / sl_at_tau.
    // Erradica la reconstrucción manual mediante anclas escalares legacy,
    // preservando la geometría continua cuando el genoma muta (a, b) en caliente.
    let tp_frac = arena.config.tp_at_tau(tau_eff);
    let sl_frac = arena.config.sl_at_tau(tau_eff);
    // B3.2: VIABILIDAD POR FRICCIÓN como invariante de TODA protección
    // (entrada-fallback, watchdog, restore, adopción). La curva del genoma
    // decide la forma; la fricción pone el suelo: stop ≥ mínimo viable y
    // TP ≥ stop · RR_mínimo(fee). Modelo D-645: taker en ambas piernas +
    // piso de slippage por lado — el mismo que usa el gate del risk-engine.
    // B3.19 — + término de LATENCIA: el gate lo incluye y los brackets no
    // (hallazgo de auditoría: brackets menos conservadores que el gate que
    // los aprueba). XLIV-8: con la MISMA ley que el gate (difusión, D-747),
    // no la lineal `atr·lat/umbral_de_pánico`.
    let atr_pct = quantum_arena::symbol_registry::try_index(symbol)
        .and_then(|ci| arena.coins.get(ci))
        .map(|c| {
            let px = c.current_price.load(o).max(1e-12);
            c.current_atr.load(o) / px
        })
        .filter(|a| a.is_finite() && *a > 0.0)
        .unwrap_or(0.0);
    // Defensive protection must still be placed when current account fees are unknown.
    // The explicit VIP0 scenario below is only geometry for an existing position; it
    // never authorizes a new entry or claims a rate observed for another account/symbol.
    let taker_fee = quantum_arena::symbol_registry::try_index(symbol)
        .and_then(|ci| arena.config.fee_rates_for(ci))
        .map(|(_, taker)| taker)
        .unwrap_or(0.0005);
    let fee_rt = risk_engine::tp_sl::roundtrip_friction(
        taker_fee,
        arena.config.base_slippage_floor.load(o).max(0.00001),
        atr_pct,
        arena.config.latency_penalty_ms.load(o).max(0.0),
    );
    let (sl_frac, tp_frac) =
        quantum_arena::genome::SuperGenotype::friction_floors(fee_rt, sl_frac, tp_frac);
    let tp = if is_long {
        entry_price * (1.0 + tp_frac)
    } else {
        entry_price * (1.0 - tp_frac)
    };
    let sl = if is_long {
        entry_price * (1.0 - sl_frac)
    } else {
        entry_price * (1.0 + sl_frac)
    };
    (tp, sl)
}

fn horizonte_del_lado(posiciones: &quantum_arena::PositionManager, largo: bool) -> u64 {
    posiciones
        .slots()
        .into_iter()
        .filter_map(|p| p.snapshot())
        .find(|p| p.is_long == largo)
        .map_or(0, |p| p.entry_tau_ms)
}

#[derive(Default)]
struct ControlLiquidacion {
    reponer: bool,
    avisadas: Mutex<std::collections::HashSet<(String, bool)>>,
}

impl ControlLiquidacion {
    fn primer_aviso(&self, simbolo: &str, largo: bool) -> bool {
        self.avisadas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((simbolo.to_owned(), largo))
    }

    fn conservar_abiertas(&self, abiertas: &std::collections::HashSet<(String, bool)>) {
        self.avisadas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k| abiertas.contains(k));
    }
}

fn posiciones_de_arranque(
    primera: Option<Vec<ActivePosition>>,
    respaldo: &[execution_engine::PositionRiskEntry],
) -> Vec<ActivePosition> {
    // reconcile ya aplicó PositionRiskEntry::is_open, sin umbral de cantidad.
    primera.unwrap_or_else(|| {
        respaldo
            .iter()
            .map(|p| ActivePosition {
                is_long: p.is_long(),
                symbol: p.symbol.clone(),
                qty: p.position_amt.abs(),
                entry_price: p.entry_price,
                leverage: p.leverage,
                update_time: p.update_time,
            })
            .collect()
    })
}

/// La posición viva cuya cobertura TP/SL audita `ensure_position_protected`.
struct PosicionAProteger<'a> {
    symbol: &'a str,
    is_long: bool,
    /// Cantidad de la posición, en valor absoluto (unidades del activo).
    qty: f64,
    entry_price: f64,
    /// τ de entrada que recuerda el arena; 0 si no la conoce (ancla rápida).
    entry_tau_ms: u64,
    riesgo: Option<&'a execution_engine::PositionRiskEntry>,
    consulta: Instant,
    control: &'a ControlLiquidacion,
}

impl<'a> PosicionAProteger<'a> {
    fn riesgo_del_lado(&self, hedge: bool) -> Option<&'a execution_engine::PositionRiskEntry> {
        let lado = if !hedge {
            "BOTH"
        } else if self.is_long {
            "LONG"
        } else {
            "SHORT"
        };
        self.riesgo.filter(|p| {
            p.symbol == self.symbol
                && p.position_side == lado
                && p.is_open()
                && (p.position_amt > 0.0) == self.is_long
                && p.liquidation_price.is_finite()
                && p.liquidation_price > 0.0
        })
    }

    fn ajuste_stop(&self, disparo: f64, referencia: &str, tick: f64) -> Option<f64> {
        use execution_engine::vigilante::{margen_stop, proponer_stop, MargenStop};
        let p = self.riesgo?;
        let limite = p.liquidation_price;
        if margen_stop(self.is_long, disparo, Some(limite), tick) != MargenStop::LiquidaAntes {
            return None;
        }
        let edad = self.consulta.elapsed();
        let propuesta = proponer_stop(self.is_long, limite, p.precio_marca, tick);
        if self.control.primer_aviso(self.symbol, self.is_long) {
            let margen = if self.is_long {
                disparo - limite
            } else {
                limite - disparo
            };
            let precio =
                propuesta.map_or_else(|| "sin espacio o sin marca".into(), |p| p.to_string());
            telemetry_engine::telemetry_err!(
                "[LIQUIDACIÓN] {} {} stop {} ({}) frente a liquidación {}. Margen nominal {:+.3} ticks, edad {} ms, propuesta MARK_PRICE {}, reposición activa={}",
                self.symbol, p.position_side, disparo, referencia, limite, margen / tick,
                edad.as_millis(), precio, self.control.reponer
            );
        }
        // updateTime fecha la última modificación, no la consulta. Una auditoría
        // nominal después, esperar otra foto antes de añadir una orden.
        propuesta.filter(|_| {
            self.control.reponer
                && edad.as_secs() < 5 * u64::from(execution_engine::vigilante::CICLOS_NOMINALES)
        })
    }

    // El primer par usa la misma referencia, edad y redondeo que la reposición.
    fn stop_inicial(
        &self,
        dual: bool,
        precio: f64,
        tick: f64,
    ) -> Result<Option<f64>, &'static str> {
        use execution_engine::vigilante::{margen_stop, MargenStop};
        let Some(p) = self.riesgo_del_lado(dual).filter(|_| self.control.reponer) else {
            return Ok(None);
        };
        let sl = execution_engine::executor::OrderExecutor::round_stop_away_from_entry(
            precio,
            tick,
            self.is_long,
        );
        if margen_stop(self.is_long, sl, Some(p.liquidation_price), tick)
            != MargenStop::LiquidaAntes
        {
            return Ok(None);
        }
        self.ajuste_stop(sl, "CONTRACT_PRICE", tick)
            .map(Some)
            .ok_or("SL posterior a la liquidación sin ajuste seguro")
    }
}

// Un -4116 confirma el nombre, pero puede seguir puesta la cantidad de otro intento.
fn revisar_parada(actual: f64, prevista: f64, anterior: Option<f64>) -> bool {
    actual < prevista || anterior.is_some_and(|q| q != actual)
}

/// N34c: positionRisk puede tardar en enseñar una entrada recién llenada. Si la auditoría que sigue tampoco la ve, sin
/// esto su protección esperaría a la de cada minuto.
fn vuelve_a_mirar() {
    tokio::spawn(async {
        for _ in 0..3 {
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            quantum_arena::protection_health::mark_dirty();
        }
    });
}

/// Las mejoras que se encienden por variable, tal como las ve este proceso. De una ruta sólo se dice que está.
fn interruptores(valor: impl Fn(&str) -> Option<String>) -> String {
    [
        "TG_COBERTURA_VERIFICADA",
        "TG_STOP_ANTES_DE_LIQUIDAR",
        "TG_FILTRO_IOC",
        "TG_SIGMA_PREVISTA",
        "TG_CONSENSO",
        "TG_OBJETIVO_PACIENTE",
        "TG_DIRECCION_SEIS",
        "TG_CONGELAR_DESCUADRE",
        "TG_KELLY_PRECIO_REAL",
        "TG_PUERTA_LIBRO",
        "TG_PAREDES",
    ]
    .map(|n| {
        let v = valor(n).filter(|v| !v.is_empty()).unwrap_or("no".into());
        let v = if ["0", "1", "no", "voces"].contains(&v.as_str()) {
            &v
        } else {
            "sí"
        };
        format!("{}={v}", &n[3..])
    })
    .join(" ")
}

/// Resultado de una auditoría de cobertura (B1.3 + HOST-024).
struct ProtectionAudit {
    /// Gap TP/SL restante tras el intento de top-up (unidades del activo).
    tp_gap: f64,
    sl_gap: f64,
    /// I-14 (N44): el error del filtro del símbolo si no se pudo leer. Las
    /// piernas sí se leyeron y los huecos cuentan como antes, pero no se
    /// colocó nada y la auditoría del vigilante no está completa.
    sin_filtro: Option<String>,
    /// I-14 (N44): el error de la primera pierna cuya colocación no dejaron
    /// salir el freno temporal o la cuota crítica agotada
    /// (`freno_temporal`). La auditoría del vigilante se repite en el ciclo
    /// siguiente; antes cerraba completa y la pierna esperaba a la nominal.
    colocacion_frenada: Option<String>,
}

/// I-9 (N15b del censo C-F7b): las piernas de (símbolo, lado) siguen vivas
/// tras un cierre, porque su purga falló o no llegó a intentarse. Quedan
/// pendientes en `PURGAS_PENDIENTES`: el símbolo no admite entradas hasta que
/// el vigilante, despierto aquí, las purgue (antes, una reentrada abría con
/// la pierna vieja armada encima y el vigilante la contaba como protección).
fn anotar_purga_pendiente(symbol: &str, is_long: bool) {
    execution_engine::purga_pendiente::PURGAS_PENDIENTES.anotar(symbol, is_long);
    quantum_arena::protection_health::mark_dirty();
}

/// I-14 (N34): la huérfana que el vigilante no pudo cancelar queda como purga
/// pendiente (I-9). Sólo despierta al vigilante si es nueva: una que ya estaba
/// pendiente se reintenta igual, y marcarla en cada auditoría la adelantaría
/// sin fin. Devuelve si marcó la bandera (un evento terminal más).
fn anotar_huerfana_pendiente(symbol: &str, is_long: bool) -> bool {
    let nueva = execution_engine::purga_pendiente::PURGAS_PENDIENTES.anotar(symbol, is_long);
    if nueva {
        quantum_arena::protection_health::mark_dirty();
    }
    nueva
}

/// I-9: el vigilante reintenta las purgas pendientes con la foto de
/// posiciones de su auditoría, antes de la purga de huérfanas.
///
/// I-14 (N34): devuelve las posiciones (símbolo, lado) purgadas. El listado de
/// huérfanas de la auditoría se tomó antes que el reintento, y las piernas
/// que canceló cada purga no se juzgan en esta auditoría
/// (`vigilante::quitar_las_purgadas`); en hedge, las del otro lado sí.
async fn reintentar_purgas_pendientes(
    executor: &execution_engine::executor::OrderExecutor,
    positions: &[execution_engine::PositionRiskEntry],
) -> std::collections::HashSet<(String, bool)> {
    use execution_engine::purga_pendiente::{Reintento, PURGAS_PENDIENTES};
    let mut purgados = std::collections::HashSet::new();
    for ((symbol, is_long), r) in PURGAS_PENDIENTES.reintentar(executor, positions).await {
        let lado = if is_long { "LONG" } else { "SHORT" };
        match r {
            Reintento::Purgada(n) => {
                telemetry_server::telemetry_log!(
                    "🧹 [PURGA-PENDIENTE] {} {}: {} pierna(s) cancelada(s); el símbolo vuelve a admitir entradas",
                    symbol, lado, n
                );
                purgados.insert((symbol, is_long));
            }
            Reintento::Aplazada => telemetry_engine::telemetry_err!(
                "🧹 [PURGA-PENDIENTE] {} {}: hay una posición abierta que sus piernas podrían proteger; no se purga a ciegas y el símbolo sigue sin entradas",
                symbol, lado
            ),
            Reintento::Fallida(e) => telemetry_engine::telemetry_err!(
                "🧹 [PURGA-PENDIENTE] {} {}: la purga volvió a fallar ({}); el símbolo sigue sin entradas",
                symbol, lado, e
            ),
        }
    }
    purgados
}

/// B2.6 / D-698 — purga las piernas TP/SL sin posición debajo (en hedge,
/// sin posición de su lado). Las usan el vigilante en cada auditoría y el
/// apagado tras el aplanado final (CL-44b).
///
/// I-14 (N34): recibe el listado (`openAlgoOrders` sin símbolo), que quien
/// llama lee ANTES de `positions`. Juzgado con posiciones anteriores, una
/// entrada que colocaba su bracket entre las dos lecturas lo veía cancelado
/// como huérfano. Antes el error del listado se tragaba (`if let Ok`) y la
/// auditoría limpiaba la bandera sin haber visto las piernas. Una huérfana
/// cuya cancelación falla queda como purga pendiente (I-9): el símbolo no
/// admite entradas hasta que el vigilante la purgue, porque una reentrada
/// abriría con ella armada encima y la contaría como su protección. Antes de
/// anotarla se releen las piernas de su símbolo: una pierna que disparó o se
/// canceló tras el listado ya no existe y su cancelación falla, pero no queda
/// nada que purgar (`vigilante::sigue_abierta`). Devuelve cuántas marcas hizo
/// en la bandera (purgas pendientes nuevas).
async fn purge_orphan_legs(
    executor: &execution_engine::executor::OrderExecutor,
    all_legs: &[execution_engine::order_types::OpenAlgoOrder],
    positions: &[execution_engine::PositionRiskEntry],
) -> u64 {
    use execution_engine::vigilante::{es_huerfana, lado_de_la_purga, sigue_abierta};
    // B2.6 — PURGA DE PIERNAS HUÉRFANAS: piernas TP/SL cuya
    // posición ya cerró disparan al vacío (REJECTED benigno
    // que quema slots algo y ensucia el stream). Cancelarlas.
    let mut marcas = 0u64;
    for leg in all_legs {
        // D-698 (DÉCIMA OLA · auditoría integral): `positionSide` vacío es
        // DESCONOCIDO, no «no coincide» (`vigilante::es_huerfana`). Con el
        // predicado anterior, una pierna sin ese campo —el mismo que ya llegó
        // vacío con `algoStatus` (B1.3-fix)— daba `side_open = false` para
        // toda posición LARGA viva, y el watchdog purgaba su TP y su SL
        // dejándola desnuda.
        if !es_huerfana(leg, positions) {
            continue;
        }
        // D-698: se cancela por `algoId` y el fallo se reporta: una pierna
        // que sobrevive a la purga dispara sobre la posición siguiente.
        match executor
            .cancel_algo_order_ids(&leg.symbol, leg.algo_id, &leg.client_algo_id)
            .await
        {
            Ok(()) => telemetry_server::telemetry_log!(
                "🧹 [PROTECTION-WATCHDOG] Pierna huérfana purgada: {} {} algoId {} (posición ya cerrada)",
                leg.symbol, leg.order_type, leg.algo_id
            ),
            Err(e) => {
                let releida = executor.fetch_open_algo_orders(&leg.symbol).await;
                if !sigue_abierta(leg, &releida) {
                    telemetry_server::telemetry_log!(
                        "🧹 [PROTECTION-WATCHDOG] Pierna huérfana {} {} algoId {}: la cancelación falló ({}) pero ya no está abierta (disparó o se canceló tras el listado)",
                        leg.symbol, leg.order_type, leg.algo_id, e
                    );
                    continue;
                }
                telemetry_engine::telemetry_err!(
                    "🚨 [PROTECTION-WATCHDOG] Pierna huérfana VIVA: {} {} algoId {} no se pudo cancelar: {}; queda como purga pendiente y, mientras el proceso siga, el símbolo no admite entradas hasta purgarla",
                    leg.symbol, leg.order_type, leg.algo_id, e
                );
                if anotar_huerfana_pendiente(&leg.symbol, lado_de_la_purga(leg)) {
                    marcas += 1;
                }
            }
        }
    }
    marcas
}

/// I-14 (N34, N44): cierra las lecturas de una auditoría del vigilante y
/// dice si se completaron. Con alguna fallida o frenada la bandera no se
/// limpia y la relectura la decide `ReintentoLectura`. `eventos` son los
/// terminales al empezar la auditoría más sus propias marcas: un evento ajeno
/// que llegue durante ella adelanta la relectura, uno suyo no. No vuelve a
/// marcar la bandera: `mark_dirty` cuenta un evento y la adelantaría en cada
/// ciclo.
fn cerrar_lecturas_del_vigilante(
    reintento: &mut execution_engine::vigilante::ReintentoLectura,
    ciclo: u32,
    eventos: u64,
    lecturas: &execution_engine::vigilante::Lecturas,
) -> bool {
    use execution_engine::vigilante::{Cierre, CICLOS_NOMINALES};
    let cierre = reintento.cerrar(ciclo, eventos, lecturas);
    match &cierre {
        Cierre::Completa {
            incompletas_previas,
            frenadas_previas,
        } => {
            if *incompletas_previas > 0 || *frenadas_previas > 0 {
                telemetry_server::telemetry_log!(
                    "🐕 [PROTECTION-WATCHDOG] Lecturas completas de nuevo tras {} auditoría(s) sin completar: {} con fallo o sin cuota y {} frenada(s)",
                    incompletas_previas.saturating_add(*frenadas_previas),
                    incompletas_previas,
                    frenadas_previas
                );
            }
        }
        Cierre::Fallida {
            error,
            espera_ciclos,
        } => telemetry_engine::telemetry_err!(
            "⚠️ [PROTECTION-WATCHDOG] Auditoría sin completar ({}): no se coloca ni se purga sobre lo no leído; se relee en {} s como mucho",
            error,
            u64::from(*espera_ciclos) * 5
        ),
        Cierre::PorCuota { espera_ciclos } => telemetry_server::telemetry_log!(
            "🐕 [PROTECTION-WATCHDOG] Auditoría sin la cuota de lectura: no se coloca ni se purga sobre lo no leído; se relee en {} s como mucho",
            u64::from(*espera_ciclos) * 5
        ),
        // Un baneo 418 puede durar minutos: un aviso al empezar y otro por
        // minuto, no uno cada 5 s. Un fallo de la misma auditoría se avisa
        // siempre.
        Cierre::Frenada { seguidas, fallo } => {
            if *seguidas == 1 || *seguidas % CICLOS_NOMINALES == 0 {
                telemetry_server::telemetry_log!(
                    "🐕 [PROTECTION-WATCHDOG] Auditoría frenada (un 429/418, su freno o la cuota crítica agotada, en una lectura o una colocación; {} seguida(s)): se relee en cada ciclo hasta que se libere",
                    seguidas
                );
            }
            if let Some(error) = fallo {
                telemetry_engine::telemetry_err!(
                    "⚠️ [PROTECTION-WATCHDOG] Auditoría frenada y además con una lectura fallida ({}): no se coloca ni se purga sobre lo no leído; se relee en el ciclo siguiente",
                    error
                );
            }
        }
    }
    cierre.completa()
}

/// CL-44b (ADR-0015): antes de un aplanado total espera a que acabe la
/// auditoría del vigilante que estuviera en curso; las nuevas no empiezan
/// mientras el aplanado está anunciado. Tope de 10 s: el vigilante sólo
/// coloca piernas reductoras y el aplanado no espera indefinidamente.
async fn esperar_auditoria_en_curso() -> bool {
    for _ in 0..200 {
        if quantum_arena::protection_health::audits_in_progress() == 0 {
            return true;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    telemetry_server::telemetry_log!(
        "⚠️ [APLANADO] La auditoría del vigilante sigue en curso tras 10 s: no hay confirmacion de quietud."
    );
    false
}

/// I-10 (N19): el apagado y un reintento del aplanado inmune no se solapan.
/// Antes el inmune sólo aplanaba en su disparo; con los reintentos, uno podía
/// coincidir con el aplanado del apagado y enviar cierres dobles. El apagado
/// anuncia `APAGANDO` y espera al intento en curso; el inmune anuncia el suyo
/// y no empieza si el apagado ya está anunciado (los dos con SeqCst: al menos
/// uno ve al otro).
static APAGANDO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static APLANADO_INMUNE_EN_CURSO: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Mientras vive, hay un intento del aplanado inmune en curso.
struct AplanadoInmuneEnCurso;

impl AplanadoInmuneEnCurso {
    fn anunciar() -> Self {
        APLANADO_INMUNE_EN_CURSO.store(true, Ordering::SeqCst);
        Self
    }
}

impl Drop for AplanadoInmuneEnCurso {
    fn drop(&mut self) {
        APLANADO_INMUNE_EN_CURSO.store(false, Ordering::SeqCst);
    }
}

/// I-10: el apagado espera al intento del aplanado inmune en curso. Tope de
/// 30 s (cada petición del aplanado tiene su propio plazo): el apagado no
/// espera indefinidamente.
async fn esperar_aplanado_inmune_en_curso() -> bool {
    for _ in 0..600 {
        if !APLANADO_INMUNE_EN_CURSO.load(Ordering::SeqCst) {
            return true;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    telemetry_server::telemetry_log!(
        "⚠️ [SHUTDOWN] El aplanado del sistema inmune sigue en curso tras 30 s: no hay confirmacion de quietud."
    );
    false
}

/// CAPITAL-UNICO V3 (opción A pura) — aplica al arena el arranque del pico de
/// un espacio (`drawdown::decidir_arranque_pico`, que sólo lee). Con
/// `cambio_de_espacio` (transición que cambió de verdad la cuenta o el venue)
/// el pico en memoria del espacio anterior se descarta primero. Devuelve
/// (pico ilegible, marca de la definición pendiente).
fn aplicar_arranque_pico(
    arena: &quantum_arena::GlobalArena,
    rutas: &risk_engine::drawdown::RutasPico,
    cambio_de_espacio: bool,
) -> (bool, bool) {
    let arranque = risk_engine::drawdown::decidir_arranque_pico(rutas);
    for aviso in &arranque.avisos {
        telemetry_server::telemetry_log!("⚠️ [IMMUNE] {}", aviso);
    }
    // CAPITAL-UNICO V4J (punto 5): con el libro derivado el pico es el de la equity del puente:
    // nace vacio (sin foto no se escribe) salvo el pico persistido compatible de este espacio.
    if !cambio_de_espacio && arena.config.dimensionable_derivado.load(Ordering::Acquire) {
        arena.pico_capital.store(0.0, Ordering::Release);
    }
    if cambio_de_espacio {
        arena.pico_capital.store(0.0, Ordering::Release);
        arena.pico_ilegible.store(false, Ordering::Release);
        telemetry_server::telemetry_log!(
            "🛡️ [IMMUNE] la cuenta o el venue cambiaron: el pico pasa a {}",
            rutas.pico.display()
        );
    }
    // V4J (punto 5): una marca de otra magnitud (legado) se reescribe con la vigente tras el
    // primer pico guardado de esta magnitud.
    let mut marca_pendiente = !risk_engine::drawdown::marca_vigente(&rutas.marca);
    let mut ilegible = false;
    match arranque.carga {
        risk_engine::drawdown::CargaPico::Ausente if !arranque.rearmar_stops => {
            telemetry_server::telemetry_log!(
                "🛡️ [IMMUNE] Pico nuevo en {} (espacio sin pico propio): nace vacío, el primer ciclo guarda el capital actual; el freno duro en stops se conserva.",
                rutas.pico.display()
            );
        }
        risk_engine::drawdown::CargaPico::Leido(guardado) => {
            let pico = risk_engine::drawdown::registrar_pico(&arena.pico_capital, guardado);
            telemetry_server::telemetry_log!(
                "🛡️ [IMMUNE] pico del capital restaurado: ${:.4} (guardado ${:.4})",
                pico,
                guardado
            );
        }
        risk_engine::drawdown::CargaPico::Ilegible(m) => {
            ilegible = true;
            marca_pendiente = false;
            arena.pico_ilegible.store(true, Ordering::Relaxed);
            telemetry_server::telemetry_log!(
                "🚨 [IMMUNE] pico del capital ILEGIBLE ({}): no entran posiciones nuevas y el archivo no se sobrescribe hasta que el operador lo repare o lo retire.",
                m
            );
        }
        risk_engine::drawdown::CargaPico::Ausente => {
            // F1-011: pico retirado por el operador (hay marca de la
            // definición) -> rearme limpio de contadores en stops sin
            // destruir el estado aprendido de los modelos.
            arena.resultado_en_stops.store(0.0, Ordering::Relaxed);
            arena.pico_en_stops.store(0.0, Ordering::Relaxed);
            arena.reset_ventana_stops();
            telemetry_server::telemetry_log!(
                "🛡️ [IMMUNE] Archivo de pico retirado por el operador: freno duro de stops rearmado a 0.0"
            );
        }
    }
    // CAPITAL-UNICO V4K (F6): el pico persistido de este ambito ya esta aplicado (o vetado por
    // ilegible): desde aqui la equity del puente vuelve a ser evidencia lista del freno y de Risk.
    risk_engine::drawdown::pico_restaurado(arena);
    (ilegible, marca_pendiente)
}

// F2 puede cambiar de directorio de trabajo. Toda la familia del día viaja junta.
fn ruta_diaria_f2(cuenta: u64, local: &Path, datos: &Path) -> std::io::Result<PathBuf> {
    let archivo = Path::new("demo").join(FaseCartera::F2.archivo_diario(cuenta));
    let anterior = local.join(&archivo);
    let comun = datos.join(archivo);
    let existe = |ruta: &Path| {
        ["txt", "tmp", "generacion", "cierre"]
            .iter()
            .any(|ext| ruta.with_extension(ext).try_exists().unwrap_or(true))
    };
    if datos.is_absolute() {
        if !existe(&anterior) {
            return Ok(comun);
        }
        if existe(&comun) && local.canonicalize()? != datos.canonicalize()? {
            return Err(std::io::Error::other("F2: dos diarios de la misma cuenta"));
        }
    }
    Ok(anterior)
}

fn ruta_pico_del_host(nombre: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(quantum_arena::paths::env_data_path(nombre))
}

fn catalogo_cartera_del_host() -> execution_engine::colateral_index::CatalogoColateral {
    use execution_engine::colateral_index::CatalogoColateral;
    CatalogoColateral::con_ventanas(
        CatalogoColateral::ventana_frescura_ws(0.0),
        CatalogoColateral::ventana_frescura_rest(),
    )
}

fn mando_cartera(fase: FaseCartera, linea: String) -> String {
    match fase {
        FaseCartera::F1 => linea,
        FaseCartera::F2 => linea.replace("mando=USDT_F1", "mando=FRENO_CARTERA_F2"),
    }
}

fn aplicar_arranque_pico_cartera(
    arena: &quantum_arena::GlobalArena,
    rutas: &risk_engine::drawdown::RutasPico,
    cambio_de_espacio: bool,
) -> (bool, bool) {
    let (carga, avisos, marca_pendiente) = cartera::aplicar_pico_cartera(arena, rutas);
    for aviso in avisos {
        telemetry_server::telemetry_log!("[CARTERA] {}", aviso);
    }
    if cambio_de_espacio {
        telemetry_server::telemetry_log!(
            "[CARTERA] cambio de espacio del pico V5 a {}",
            rutas.pico.display()
        );
    }
    let ilegible = matches!(&carga, risk_engine::drawdown::CargaPico::Ilegible(_));
    match carga {
        risk_engine::drawdown::CargaPico::Leido(pico) => {
            telemetry_server::telemetry_log!(
                "[CARTERA] fase=F2 pico_v5=cargado equity={:.8}",
                pico
            );
        }
        risk_engine::drawdown::CargaPico::Ausente => {
            telemetry_server::telemetry_log!(
                "[CARTERA] fase=F2 pico_v5=pendiente_de_primera_cartera_completa"
            );
        }
        risk_engine::drawdown::CargaPico::Ilegible(motivo) => {
            telemetry_server::telemetry_log!("[CARTERA] fase=F2 pico_v5=ilegible {}", motivo);
        }
    }
    (ilegible, marca_pendiente)
}

fn informar_pico_v5_creado(paso: &cartera::PasoCartera) {
    if paso.pico_creado {
        telemetry_server::telemetry_log!(
            "[CARTERA] fase=F2 pico_v5=creado equity={:.8}",
            paso.freno.pico
        );
    }
}

#[derive(Default)]
enum RearmePicoInmune {
    #[default]
    Historico,
    Cartera(std::path::PathBuf),
    SinPico,
}

struct AvisosAplanadoInmune {
    frenado: telemetry_server::estrangulador::Estrangulador,
    rearme: RearmePicoInmune,
}

impl RearmePicoInmune {
    fn para_disparo(fase: FaseCartera, por_capital: bool, ruta: &std::path::Path) -> Self {
        match (fase, por_capital) {
            (FaseCartera::F1, _) => Self::Historico,
            (FaseCartera::F2, true) => Self::Cartera(ruta.to_path_buf()),
            (FaseCartera::F2, false) => Self::SinPico,
        }
    }

    fn acreditar_capital_sobrevenido(&mut self, por_capital: bool, ruta: &std::path::Path) {
        if por_capital && matches!(self, Self::SinPico) {
            *self = Self::para_disparo(FaseCartera::F2, true, ruta);
        }
    }

    fn mensaje_v5(&self) -> String {
        match self {
            Self::Cartera(ruta) => format!(
                " Rearme manual: si fue por drawdown, reiniciar no basta (el pico se guarda); hay que retirar {} del entorno, que acepta el capital actual como nuevo pico.",
                ruta.display()
            ),
            _ => String::new(),
        }
    }
}

/// I-10 (N19): un intento del aplanado del sistema inmune, el del disparo o
/// un reintento. Lo anota en `reintento`, que decide cuándo toca el
/// siguiente si no se completó. `reloj` es el reloj monótono del inmune: el
/// intento se anota con el instante en que TERMINA, y la espera hasta el
/// siguiente cuenta desde ahí.
async fn aplanado_inmune(
    executor: &execution_engine::executor::OrderExecutor,
    arena: &quantum_arena::GlobalArena,
    reintento: &mut execution_engine::aplanado_inmune::ReintentoAplanado,
    reloj: std::time::Instant,
    avisos: &mut AvisosAplanadoInmune,
) {
    use execution_engine::aplanado_inmune::TrasAplanado;
    let _en_curso = AplanadoInmuneEnCurso::anunciar();
    if APAGANDO.load(Ordering::SeqCst) {
        // El apagado aplana todo él.
        return;
    }
    // CL-44b (ADR-0015): el aplanado cierra en el exchange sin tocar las
    // ranuras locales, que el núcleo sigue gestionando bajo el latch (CL-43).
    // Sin consumir su confirmación, un SL o TP local posterior se aprendía
    // como cierre real a un precio inventado. En un reintento consume las
    // que se hayan confirmado desde el intento anterior.
    // CAPITAL-UNICO V4L (L-F6): el consumo queda ordenado con el relevo (candado de escritor del
    // plano): tras un relevo a otro ambito, las ranuras son del sucesor y no se consumen.
    let consumidas = match execution_engine::aplanado_inmune::permiso_de_consumo(arena) {
        Some(_permiso) => arena.consume_exchange_confirmations(),
        None => {
            telemetry_server::telemetry_log!(
                "🛡️ [SISTEMA INMUNE] aplanado de un ambito patrimonial anterior: no consume confirmaciones del sucesor; opera solo sobre su ejecutor."
            );
            0
        }
    };
    let resultado = {
        // CL-44b: el vigilante no audita mientras se aplana (re-armaba
        // piernas que quedaban huérfanas).
        let _aplanado = quantum_arena::protection_health::begin_flatten();
        esperar_auditoria_en_curso().await;
        // El resultado solo es completo despues de purgar las ordenes observadas.
        // Cada reintento vuelve a leer la cuenta; una purga anterior fallida sigue pendiente.
        executor.flatten_all_positions().await
    };
    let ahora_ms = reloj.elapsed().as_millis() as u64;
    let tras = reintento.registrar(&resultado, ahora_ms);
    // CABLEADOV7 §3: cierres del intento (segundo componente de Ok) al embudo,
    // observados por referencia; un Err no aporta conteo. El reintento y su
    // manejo de errores siguen igual.
    let _ = registrar_aplanado_inmune_en_embudo(&EMBUDO_HOST, &resultado, epoch_ms_host());
    let intento = reintento.intentos();
    match &resultado {
        Ok((cancelaciones, positions)) if matches!(avisos.rearme, RearmePicoInmune::Historico) => telemetry_server::telemetry_log!(
            "🧹 [SISTEMA INMUNE] Aplanado (intento {}): {} cancelaciones de órdenes, {} posiciones cerradas, {} ranuras dejan de contar como reales. Rearme manual: si fue por drawdown, reiniciar no basta (el pico se guarda); hay que retirar {} del entorno, que acepta el capital actual como nuevo pico.",
            intento,
            cancelaciones,
            positions,
            consumidas,
            quantum_arena::paths::env_data_path(&risk_engine::drawdown::archivo_pico())
        ),
        Ok((cancelaciones, positions)) => telemetry_server::telemetry_log!(
            "🧹 [SISTEMA INMUNE] Aplanado (intento {}): {} cancelaciones de órdenes, {} posiciones cerradas, {} ranuras dejan de contar como reales.{}",
            intento,
            cancelaciones,
            positions,
            consumidas,
            avisos.rearme.mensaje_v5()
        ),
        Err(e) if tras == TrasAplanado::Frenado => {
            // Un baneo 418 puede durar minutos: un aviso por minuto, no uno
            // por ciclo.
            if let Some(n) = avisos.frenado.admitir(ahora_ms) {
                telemetry_engine::telemetry_err!(
                    "⏸️ [SISTEMA INMUNE] Aplanado (intento {}) frenado por el exchange, sin enviar cierres: {}. Se reintenta en cada ciclo del inmune hasta que acabe el freno; mientras tanto el vigilante mantiene la protección. (+{} avisos suprimidos)",
                    intento,
                    e,
                    n
                );
            }
        }
        Err(e) => telemetry_server::telemetry_log!(
            "🚨 [SISTEMA INMUNE] Aplanado (intento {}) FALLÓ: {}. Se reintenta en {} s mientras el inmune siga disparado; mientras tanto el vigilante mantiene la protección. INTERVENCIÓN MANUAL URGENTE si se repite.",
            intento,
            e,
            reintento
                .proximo_ms()
                .map_or(0, |p| p.saturating_sub(ahora_ms) / 1_000)
        ),
    }
    // CL-44 / CL-44b (ADR-0015): el vigilante audita ya, no a los 60 s,
    // también si el aplanado devolvió Ok: `flatten_all_positions` devuelve
    // Ok aunque la purga de un símbolo falle tras su cierre.
    quantum_arena::protection_health::mark_dirty();
}

/// B1.3: audita la cobertura TP/SL de una posición viva contra las algo
/// orders REALES del exchange y hace top-up QUIRÚRGICO por lado (solo el
/// lado con shortfall — un OCO completo sobre-protegería el sano y el
/// exchange rechaza por qty > posición). Devuelve el estado de la
/// cobertura tras el intento. `tag` identifica el llamador en telemetría.
///
/// I-14 (N44): devuelve Err si no pudo leer las piernas, sin colocar nada.
/// Antes las leía con `unwrap_or_default`: un error (5xx, red, cuerpo
/// ilegible, cuota) era «ninguna pierna» y colocaba TP y SL encima de las
/// que quizá seguían vivas. Sin el filtro del símbolo tampoco coloca nada,
/// pero devuelve los huecos leídos (`sin_filtro`), como antes.
async fn ensure_position_protected(
    executor: &execution_engine::executor::OrderExecutor,
    arena: &quantum_arena::GlobalArena,
    mut posicion: PosicionAProteger<'_>,
    tag: &str,
) -> Result<ProtectionAudit, String> {
    posicion.riesgo = posicion.riesgo_del_lado(executor.is_hedge_mode.load(Ordering::SeqCst));
    let PosicionAProteger {
        symbol,
        is_long,
        qty: pos_qty,
        entry_price,
        entry_tau_ms,
        ..
    } = posicion;
    // B1.3: STOP_MARKET y TRAILING_STOP_MARKET cuentan como cobertura de
    // pérdida (`vigilante::cobertura_leida`). Los errores se devuelven tal
    // cual: el vigilante los clasifica con `freno_temporal`.
    let algos = executor.fetch_open_algo_orders(symbol).await;
    let algos =
        algos.and_then(|filas| execution_engine::vigilante::sin_cierres_a_medias(filas, is_long));
    let tardio = posicion
        .riesgo
        .and_then(|p| execution_engine::vigilante::stop_tardio(p, algos.as_deref().ok()?));
    let paciente = executor.usa_objetivo_paciente();
    let dual = executor.is_hedge_mode.load(Ordering::SeqCst);
    let (tp_covered, sl_covered) = if paciente {
        // La conciliación descuenta los dos libros con la posición fresca: aquí sólo cuenta el stop.
        let sl = execution_engine::executor::cobertura_stop_paciente(
            &algos?, symbol, is_long, dual, pos_qty,
        );
        (0.0, sl)
    } else if std::env::var("TG_COBERTURA_VERIFICADA").as_deref() == Ok("1") {
        execution_engine::vigilante::cobertura_verificada(algos, symbol, is_long, dual)?
    } else {
        execution_engine::vigilante::cobertura_leida(algos, is_long)?
    };
    let tp_gap = (pos_qty - tp_covered).max(0.0);
    let sl_gap = (pos_qty - sl_covered).max(0.0);
    // I-14 (N44): cubierta sin stop tardío, sin el filtro. Antes lo pedía igual, y
    // un símbolo cuyo filtro no se podía leer dejaba incompleta cada
    // auditoría de una posición que no necesitaba nada.
    if tp_gap <= 0.0 && sl_gap <= 0.0 && tardio.is_none() {
        return Ok(ProtectionAudit {
            tp_gap: 0.0,
            sl_gap: 0.0,
            sin_filtro: None,
            colocacion_frenada: None,
        });
    }
    let f = match executor.get_symbol_filter(symbol).await {
        Ok(f) => f,
        Err(e) => {
            return Ok(ProtectionAudit {
                tp_gap,
                sl_gap,
                sin_filtro: Some(e),
                colocacion_frenada: None,
            })
        }
    };
    let mut audit = ProtectionAudit {
        tp_gap,
        sl_gap,
        sin_filtro: None,
        colocacion_frenada: None,
    };
    if let Some((orden, cantidad)) = tardio {
        if let Some(precio) =
            posicion.ajuste_stop(orden.trigger_price, &orden.referencia, f.tick_size)
        {
            // Solo añadir. Mismo identificador ante una respuesta perdida o un
            // RESTORE concurrente. Su rechazo no abre un hueco de cantidad.
            let cantidad = execution_engine::executor::OrderExecutor::round_to_step_size(
                cantidad.min(pos_qty),
                f.step_size,
            );
            if orden.algo_id != 0 && cantidad > 0.0 {
                let id = format!("wdSL_liq_{}", orden.algo_id);
                if let Err(e) = executor
                    .place_algo_leg(
                        symbol,
                        is_long,
                        "STOP_MARKET",
                        cantidad,
                        precio,
                        f.step_size,
                        f.tick_size,
                        &id,
                        true,
                        true,
                    )
                    .await
                {
                    if execution_engine::freno_temporal::es_freno_temporal(&e) {
                        audit.colocacion_frenada = Some(e);
                    } else {
                        telemetry_engine::telemetry_err!(
                            "[{}] {} refuerzo SL sin confirmar, se conserva el anterior: {}",
                            tag,
                            symbol,
                            e
                        );
                    }
                }
            }
        }
    }
    // El cierre total no envía cantidad, también protege un resto inferior al paso.
    let reponer_stop = sl_gap >= f.step_size || (paciente && sl_gap > 0.0);
    if tp_gap < f.step_size && !reponer_stop {
        audit.tp_gap = 0.0;
        audit.sl_gap = 0.0;
        return Ok(audit);
    }
    if entry_price <= 0.0 {
        telemetry_server::telemetry_log!(
            "⚠️ [{}] {} sin entryPrice en positionRisk — no se puede re-bracketear",
            tag,
            symbol
        );
        return Ok(audit);
    }
    let (tp_price, sl_price) =
        genome_protection_prices(arena, symbol, is_long, entry_price, entry_tau_ms);
    // Con la hora de Binance: por ella se sabe qué entrada cierra esta pierna (`limite_entrada`). Los tres últimos
    // dígitos, del reloj de aquí, sólo la distinguen de otra del mismo milisegundo.
    let micros = executor.get_synced_timestamp() * 1_000
        + u64::from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_micros()
                % 1_000,
        );
    // Precio VIVO del arena para el reintento -2021: cuando la posición
    // deriva más allá del nivel del genoma calculado desde el ENTRY, el
    // trigger "dispararía inmediatamente". Reposicionar la MISMA fracción
    // del genoma sobre el precio actual mantiene la semántica (distancia
    // relativa) sin hardcodes ni clamps arbitrarios.
    let live_price = quantum_arena::symbol_registry::try_index(symbol)
        .and_then(|ci| arena.coins.get(ci))
        .map(|c| c.current_price.load(Ordering::Relaxed))
        .filter(|p| *p > 0.0);
    // CL-17 — las piernas con gap se ENVÍAN aunque su nocional quede bajo el
    // minNotional. HOST-024 las omitía suponiendo que «el exchange jamás
    // aceptará esa orden», sin prueba: una orden de cierre (reduce-only en
    // one-way, positionSide en hedge) no abre riesgo y el propio texto de
    // -4164 exceptúa las reduce-only. Si el exchange la rechaza,
    // `note_rejection` lo cuenta y el watchdog escala con EVIDENCIA (B3.5b),
    // no con una suposición; si la acepta, la posición queda cubierta.
    // Primero el stop: mientras falta, cada petición de más es tiempo sin protección.
    if reponer_stop {
        let mut trig = sl_price;
        let frac_sl = ((sl_price - entry_price).abs() / entry_price).max(0.0015);
        for intent in 0..2 {
            let final_sl = execution_engine::executor::OrderExecutor::round_stop_away_from_entry(
                trig,
                f.tick_size,
                is_long,
            );
            let ajuste = posicion.ajuste_stop(final_sl, "CONTRACT_PRICE", f.tick_size);
            let enviado = ajuste.unwrap_or(trig);
            let id = format!("wdSL_{}_{}", micros, intent);
            match executor
                .place_algo_leg(
                    symbol,
                    is_long,
                    "STOP_MARKET",
                    sl_gap,
                    enviado,
                    f.step_size,
                    f.tick_size,
                    &id,
                    ajuste.is_some(),
                    false,
                )
                .await
            {
                Ok(()) => {
                    telemetry_server::telemetry_log!(
                        "🛡️ [{}] SL re-armado para {} ({:.6} @ {:.4}) — cobertura era {:.6}/{:.6}",
                        tag,
                        symbol,
                        sl_gap,
                        enviado,
                        sl_covered,
                        pos_qty
                    );
                    audit.sl_gap = 0.0;
                    break;
                }
                Err(e) if intent == 0 && e.contains("-2021") => match live_price {
                    Some(cur) => {
                        trig = if is_long {
                            cur * (1.0 - frac_sl)
                        } else {
                            cur * (1.0 + frac_sl)
                        };
                        telemetry_server::telemetry_log!(
                            "↪️ [{}] SL de {} reposicionado al precio vivo ({:.4} → {:.4})",
                            tag,
                            symbol,
                            sl_price,
                            trig
                        );
                    }
                    None => {
                        telemetry_server::telemetry_log!(
                            "⚠️ [{}] top-up SL {} falló (-2021 sin precio vivo): {}",
                            tag,
                            symbol,
                            e
                        );
                        break;
                    }
                },
                Err(e) => {
                    // B3.5b: evidencia positiva de rechazo para el
                    // escalado, de esta posición (símbolo y lado). Sólo
                    // cuenta un código del exchange; la red, un 5xx y los
                    // -1000, -1006 y -1007 (ejecución desconocida) no
                    // (I-14, N44).
                    let rechazo =
                        quantum_arena::protection_health::note_rejection(symbol, is_long, &e);
                    // I-14 (N44): frenada sin salir, se reintenta en el
                    // ciclo siguiente.
                    let frenada = execution_engine::freno_temporal::es_freno_temporal(&e);
                    telemetry_server::telemetry_log!(
                        "⚠️ [{}] top-up SL {} falló ({}): {}",
                        tag,
                        symbol,
                        if rechazo {
                            "rechazo del exchange"
                        } else if frenada {
                            "frenada: se reintenta en el ciclo siguiente"
                        } else {
                            "no cuenta como rechazo"
                        },
                        e
                    );
                    if frenada && audit.colocacion_frenada.is_none() {
                        audit.colocacion_frenada = Some(e);
                    }
                    break;
                }
            }
        }
    }
    if !paciente && tp_gap >= f.step_size {
        let mut trig = tp_price;
        let frac_tp = ((tp_price - entry_price).abs() / entry_price).max(0.0015);
        for intent in 0..2 {
            let id = format!("wdTP_{}_{}", micros, intent);
            match executor
                .place_algo_leg(
                    symbol,
                    is_long,
                    "TAKE_PROFIT_MARKET",
                    tp_gap,
                    trig,
                    f.step_size,
                    f.tick_size,
                    &id,
                    false,
                    false,
                )
                .await
            {
                Ok(()) => {
                    telemetry_server::telemetry_log!(
                        "🛡️ [{}] TP re-armado para {} ({:.6} @ {:.4}) — cobertura era {:.6}/{:.6}",
                        tag,
                        symbol,
                        tp_gap,
                        trig,
                        tp_covered,
                        pos_qty
                    );
                    audit.tp_gap = 0.0;
                    break;
                }
                Err(e) if intent == 0 && e.contains("-2021") => match live_price {
                    Some(cur) => {
                        trig = if is_long {
                            cur * (1.0 + frac_tp)
                        } else {
                            cur * (1.0 - frac_tp)
                        };
                        telemetry_server::telemetry_log!(
                            "↪️ [{}] TP de {} reposicionado al precio vivo ({:.4} → {:.4})",
                            tag,
                            symbol,
                            tp_price,
                            trig
                        );
                    }
                    None => {
                        telemetry_server::telemetry_log!(
                            "⚠️ [{}] top-up TP {} falló (-2021 sin precio vivo): {}",
                            tag,
                            symbol,
                            e
                        );
                        break;
                    }
                },
                Err(e) => {
                    // B3.5b: evidencia positiva de rechazo para el
                    // escalado, de esta posición (símbolo y lado). Sólo
                    // cuenta un código del exchange; la red, un 5xx y los
                    // -1000, -1006 y -1007 (ejecución desconocida) no
                    // (I-14, N44).
                    let rechazo =
                        quantum_arena::protection_health::note_rejection(symbol, is_long, &e);
                    // I-14 (N44): frenada sin salir, se reintenta en el
                    // ciclo siguiente.
                    let frenada = execution_engine::freno_temporal::es_freno_temporal(&e);
                    telemetry_server::telemetry_log!(
                        "⚠️ [{}] top-up TP {} falló ({}): {}",
                        tag,
                        symbol,
                        if rechazo {
                            "rechazo del exchange"
                        } else if frenada {
                            "frenada: se reintenta en el ciclo siguiente"
                        } else {
                            "no cuenta como rechazo"
                        },
                        e
                    );
                    if frenada && audit.colocacion_frenada.is_none() {
                        audit.colocacion_frenada = Some(e);
                    }
                    break;
                }
            }
        }
    }
    if paciente && audit.sl_gap == 0.0 {
        // El TP explícito de la ranura manda. Una adopción puede no tenerlo.
        let precio = quantum_arena::symbol_registry::try_index(symbol)
            .and_then(|i| arena.coins.get(i))
            .and_then(|c| {
                c.positions
                    .slots()
                    .into_iter()
                    .find(|p| p.is_open() && p.is_long.load(Ordering::Relaxed) == is_long)
            })
            .map(|p| p.tp_price.load(Ordering::Relaxed))
            .filter(|p| p.is_finite() && *p > 0.0);
        audit.tp_gap = executor
            .conciliar_meta(
                symbol,
                is_long,
                tp_gap,
                precio.unwrap_or(tp_price),
                f,
                precio.is_none(),
            )
            .await?;
    }
    Ok(audit)
}

/// B3.6 — CIRCUIT BREAKER POR SÍMBOLO (anti-horno de comisiones).
///
/// Criterio (medido en testnet 2026-09-15: SOL 7 trades, 0 wins, fees
/// −$3.21 vs bruto −$1.23): un símbolo cuyas FEES superan su bruto
/// ganador con neto negativo NO PUEDE PAGAR SU PROPIA FRICCIÓN — cada
/// trade lo hunde más, sin importar qué tan bien apunte el modelo. Se
/// suspenden sus NUEVAS entradas 4h (las posiciones vivas siguen con sus
/// brackets intocados). Estado en memoria: se reinicia con el motor —
/// deliberado, el breaker protege la sesión, no es un veto permanente.
static SYMBOL_SUSPENDED_UNTIL: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, u64>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// CAPITAL-UNICO V4E (P1-b, INV-5; P1-c, INV-6): el publicador del puente de
/// la cuenta. Corre bajo el mutex del puente (orden de candados: puente y
/// después la sesión OMS, el mismo de la transición) y no vuelve a entrar en él.
///
/// - Con `veta`: el veto de entradas se alza.
/// - En el alza (`saldo`): si el testigo vigente del OMS es de la sesión de la
///   era (`p.sesion`), `publish_current_balance` publica el saldo dimensionable
///   (arena y espejo del freno) y DESPUÉS, en este mismo paso, se suelta el veto
///   (`Release`; Risk lo adquiere antes de leer el saldo). Si la sesión ya no es
///   esa, nada se publica y el veto sigue.
/// - CAPITAL-UNICO V4G (INV-B): sin `veta`, en CADA cambio (también con la
///   admisión ya abierta), el saldo aceptado vigente (`p.vigente`) llega al
///   saldo dimensionable en este mismo paso: el libro del arena
///   ([`quantum_arena::dimensionable::LibroDimensionable`], bajo la puerta de
///   publicación) deriva `unified_capital = saldo aceptado - reservas que el
///   exchange aún no refleja`. Si no puede llegar (la sesión OMS ya no es la de
///   la era), la admisión se veta y el puente lo vuelve a ofrecer.
///   Orden de candados: puente, sesión OMS, puerta.
/// - V4G (RED de Codex `red_risk_no_admite_saldo_anterior_si_publicador_espera_puerta`):
///   mientras el saldo ya aceptado espera la puerta, la admisión queda vetada;
///   el espejo del freno se escribe después del libro.
fn publicar_capital_de_sesion(
    oms: &quantum_engine::host_oms::OmsSession,
    arena: &quantum_arena::GlobalArena,
    espejo: &AtomicU64,
    p: &execution_engine::puente_cuenta::Publicacion,
) -> bool {
    // V4H (INV-G): un veto del puente posterior a un cierre externo habilita que el saldo que
    // entregue al soltar (una REST pedida despues) suelte el veto del libro.
    if p.veta {
        arena
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .veto_del_puente();
    }
    let suelto = match (p.veta, p.vigente) {
        (true, _) | (false, None) => false,
        (false, Some((saldo, marca))) => {
            arena.capital_incompleto.store(true, Ordering::Release);
            let token = oms.snapshot_token();
            token.generation() == p.sesion
                && oms.publish_current_balance(&token, saldo, |balance| {
                    let mut libro = arena
                        .config
                        .entry_publication_gate
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    // V4H (INV-D): el orden por marca vale dentro de la era y la sesion.
                    libro.fijar_alcance(p.era, p.sesion);
                    libro.saldo_aceptado(arena, balance, marca);
                    drop(libro);
                    espejo.store(balance.to_bits(), Ordering::Relaxed);
                })
        }
    };
    arena.capital_incompleto.store(!suelto, Ordering::Release);
    suelto
}

type ResultadoRestF1 = Result<execution_engine::puente_cuenta::Ticket, ()>;

struct ConfirmacionRestF1 {
    sello: execution_engine::puente_cuenta::Ticket,
    resultado: tokio::sync::oneshot::Receiver<ResultadoRestF1>,
}

enum EstadoEntregaF1 {
    EnCurso(execution_engine::puente_cuenta::Ticket),
    Terminada,
    Reintentar,
}

impl ConfirmacionRestF1 {
    fn revisar(
        &mut self,
        puente: &execution_engine::puente_cuenta::PuenteCuenta,
        pausa: &mut execution_engine::resincronizar_cuenta::Pausa,
    ) -> EstadoEntregaF1 {
        use tokio::sync::oneshot::error::TryRecvError;

        match self.resultado.try_recv() {
            Ok(Ok(ticket)) => {
                if puente.ticket_rest_f1_vigente(ticket) {
                    pausa.exito();
                }
                EstadoEntregaF1::Terminada
            }
            Ok(Err(())) | Err(TryRecvError::Closed)
                if puente.ticket_rest_f1_vigente(self.sello) =>
            {
                pausa.fallo();
                EstadoEntregaF1::Reintentar
            }
            Err(TryRecvError::Empty) if puente.ticket_rest_f1_vigente(self.sello) => {
                EstadoEntregaF1::EnCurso(self.sello)
            }
            _ => EstadoEntregaF1::Terminada,
        }
    }
}

fn suspend_symbol_until(symbol: &str, until_ms: u64) {
    SYMBOL_SUSPENDED_UNTIL
        .lock()
        .unwrap()
        .insert(symbol.to_string(), until_ms);
}

/// DEMO-B: la evidencia del roster que la guarda diaria congela al abrir el dia. El host tiene UNA
/// envolvente para la cuenta (no una por simbolo): el roster es esa entrada (win rate medio del
/// posterior y n neto). Sin guarda (otros perfiles) no hace nada.
fn publicar_evidencia_diaria(
    guarda: &Option<Arc<quantum_engine::host_oms::GuardaDiariaHost>>,
    envolvente: &risk_engine::kelly_envelope::RiskEnvelope,
) {
    if let Some(g) = guarda {
        g.publicar_evidencia(vec![(
            envolvente.posterior.mean(),
            envolvente.posterior.n(),
        )]);
    }
}

/// CAPITAL-UNICO V4I (INV-D): identidad estable de la cuenta del ejecutor (venue y clave publica;
/// nunca el secreto). El libro del dimensionable empieza de cero si cambia: nada leido en otra
/// cuenta ordena ni prueba inclusion en esta.
fn identidad_de_cuenta(testnet: bool, clave_publica: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    testnet.hash(&mut h);
    clave_publica.hash(&mut h);
    h.finish()
}

/// CAPITAL-UNICO V4I (INV-D): el libro entro en un suelo sin marca (o espera la evidencia de un
/// cierre externo): se pide evidencia perdida al puente (veta hasta una REST pedida despues) fuera
/// de su mutex, en un hilo aparte, porque el publicador corre dentro de el.
fn pedir_evidencia_si_espera(
    arena: &quantum_arena::GlobalArena,
    puente: &std::sync::Weak<execution_engine::puente_cuenta::PuenteCuenta>,
) {
    let espera = arena
        .config
        .entry_publication_gate
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .espera_evidencia();
    if espera {
        if let Some(puente) = puente.upgrade() {
            std::thread::spawn(move || {
                let _ = puente.evidencia_perdida(puente.era());
            });
        }
    }
}

fn capital_para_entradas(arena: &quantum_arena::GlobalArena, fase: FaseCartera) -> f64 {
    if fase == FaseCartera::F2 {
        return arena.unified_capital.load(Ordering::Acquire);
    }
    let margen: f64 = arena
        .coins
        .iter()
        .map(|c| c.positions.total_margin_used())
        .sum();
    (arena.unified_capital.load(Ordering::Relaxed) - margen).max(0.0)
}

/// CORR-T1 (N1 CODEX2, T1): veto previo al envío de una entrada.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VetoPrevioAlEnvio {
    /// Apalancamiento 0: la envolvente bayesiana no sostiene el riesgo mínimo.
    Envolvente,
    /// B3.6: el símbolo está suspendido por el breaker de fees.
    FeeBreaker,
}

/// Sólo la ruta IOC de apertura. Ningún cierre pasa por esta puerta.
fn ruta_ioc_de_entrada(
    comprobar: bool,
    filtro: execution_engine::executor::SymbolFilter,
    cantidad: f64,
    precio_crudo: f64,
    limite: f64,
    largo: bool,
) -> Option<execution_engine::entry_dispatch::EntryRoute> {
    use execution_engine::entry_dispatch::EntryRoute;
    if comprobar {
        if !execution_engine::executor::OrderExecutor::ioc_coincide_con_filtro(
            filtro,
            cantidad,
            precio_crudo,
            limite,
            largo,
        ) {
            return None;
        }
        return Some(EntryRoute::Ioc { price: limite });
    }
    Some(if limite > 0.0 && limite.is_finite() {
        EntryRoute::Ioc { price: limite }
    } else {
        EntryRoute::Market
    })
}

/// CORR-T1: los dos primeros vetos previos al envío, en su orden (antes en línea en la decisión
/// de envío; la purga pendiente sigue en línea después, contrato I-9). Sólo nuevas entradas:
/// posiciones vivas y sus brackets no pasan por aquí.
fn veto_previo_al_envio(exec_leverage: u32, simbolo: &str) -> Option<VetoPrevioAlEnvio> {
    if exec_leverage == 0 {
        return Some(VetoPrevioAlEnvio::Envolvente);
    }
    // B3.6 — veto del breaker de fees: el símbolo demostró (contabilidad del exchange) que no
    // paga su propia fricción.
    if is_symbol_suspended(simbolo) {
        return Some(VetoPrevioAlEnvio::FeeBreaker);
    }
    None
}

fn is_symbol_suspended(symbol: &str) -> bool {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    SYMBOL_SUSPENDED_UNTIL
        .lock()
        .unwrap()
        .get(symbol)
        .is_some_and(|until| *until > now_ms)
}

/// B3.6b (auditoría) — persiste las suspensiones VIVAS en
/// data/{demo|prod}/fee_breaker.json (CL-48) con escritura ATÓMICA (tmp + rename): un crash a
/// media escritura dejaba JSON corrupto que la restauración del arranque
/// descartaba EN SILENCIO — una mañana mala perdonada por corrupción.
/// Las entradas expiradas se purgan: el archivo no crece sin cota.
fn persist_fee_breaker(now_ms: u64) {
    let Ok(guard) = SYMBOL_SUSPENDED_UNTIL.lock() else {
        return;
    };
    let live: Vec<(&String, &u64)> = guard.iter().filter(|(_, u)| **u > now_ms).collect();
    let file_body = live
        .iter()
        .map(|(k, v)| format!("\"{k}\":{v}"))
        .collect::<Vec<_>>()
        .join(",");
    drop(guard);
    // CL-48: por entorno (`data/{demo|prod}/`), como la envolvente Kelly.
    let path = quantum_arena::paths::env_data_path("fee_breaker.json");
    let tmp = format!("{path}.tmp");
    if std::fs::write(&tmp, format!("{{{file_body}}}")).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// HOST-005 (informe decimocuarto) — PERSISTENCIA DE LA ENVOLVENTE KELLY.
/// 32 reinicios = 32 bootstraps del posterior de Jeffreys: el motor vivía
/// re-aprendiendo su edge desde cero en cada lanzamiento (n<3 ⇒ f=0 ⇒
/// sesgo de sizing sistemático de arranque). Se persisten los contadores
/// que alimentan el posterior (α/β ≡ wins/losses sobre el prior de
/// Jeffreys) y los payoffs medios; `payoff_ratio` se re-deriva al restaurar
/// (es función de los anteriores). Escritura atómica (tmp + rename).
fn linea_recibo_apagado(
    recibo: &quantum_engine::host_oms::ReciboApagado,
    conteos: Option<(usize, usize)>,
    ts: u64,
) -> Option<String> {
    let (canceladas, cerradas) = conteos.filter(|_| recibo.completo())?;
    let linea = format!(
        "DEMO_TEL event=AUDIT_SUMMARY ts={} status=ORDERLY_SHUTDOWN closed_positions={} cancelled_orders={}",
        ts, cerradas, canceladas
    );
    Some(linea)
}

// El último informe periódico es anterior al aplanado. Un ACK no prueba ni el precio ni el cargo.
fn resumen_al_apagar(registro: &OrderRegistry, meta: Option<usize>, plazo: Duration) -> String {
    let inicio = Instant::now();
    let plazo = plazo.min(execution_engine::fuente_fills::TOPE_DRENE);
    let mut saldo = registro.resumen_ejecuciones();
    while meta.is_some_and(|n| saldo.aplanadas < n) && inicio.elapsed() < plazo {
        std::thread::sleep(Duration::from_millis(10));
        saldo = registro.resumen_ejecuciones();
    }
    if meta.is_none_or(|n| saldo.aplanadas < n) {
        saldo.bruto = f64::NAN;
        saldo.comisiones = f64::NAN;
    }
    let neto = saldo.bruto - saldo.comisiones;
    telemetry_server::profiler::update_financials_atomic(saldo.bruto, neto, f64::NAN, f64::NAN);
    let mostrar = |v: f64| match v.is_finite() {
        true => format!("{v:.8}"),
        false => "N/D".into(),
    };
    let [bruto, neto, cargos] = [saldo.bruto, neto, saldo.comisiones].map(mostrar);
    // Lo que se cobró o se pagó por tener la posición abierta no viene en las ejecuciones: se dice, y no se da por contado
    format!("[SHUTDOWN] Gross PnL: {bruto} | Net PnL: {neto} (sin financiación) | Fees: {cargos}")
}

type Ejecuciones = std::collections::HashSet<(String, u64, u64)>;

#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
struct CierresContados {
    /// Archivo anterior, sin fechas. Se conserva una ventana entera desde el primer aviso fechado.
    #[serde(default)]
    ejecuciones: Ejecuciones,
    #[serde(default)]
    por_dia: std::collections::BTreeMap<u64, Ejecuciones>,
    /// Van en el mismo archivo que sus ejecuciones: un reinicio no las separa.
    #[serde(default)]
    en_curso: Vec<CierreEnCurso>,
    #[serde(skip)]
    sin_id: std::collections::HashMap<(String, bool), u64>,
}

impl CierresContados {
    // Una meta en curso puede necesitar tratos anteriores a la ventana del stream.
    fn conocida(&self, clave: &(String, u64, u64), dia: u64) -> bool {
        self.por_dia
            .keys()
            .next_back()
            .is_some_and(|&d| d > dia + 7 && !self.en_curso.iter().any(|e| e.es_meta(clave)))
            || self.ejecuciones.contains(clave)
            || self.por_dia.values().any(|v| v.contains(clave))
    }

    fn admitir(&mut self, c: &execution_engine::trade_accounting::BracketClose) -> bool {
        if c.id_orden != 0 && c.id_operacion != 0 {
            let dia = c.ts_ms / 86_400_000;
            if self.por_dia.keys().next_back().is_some_and(|&d| dia > d) {
                let abiertas = &self.en_curso;
                self.por_dia.retain(|&d, ids| {
                    if d + 7 < dia {
                        ids.retain(|k| abiertas.iter().any(|e| e.es_meta(k)));
                    }
                    !ids.is_empty()
                });
            }
            if dia > 0 && !self.ejecuciones.is_empty() {
                self.por_dia
                    .entry(dia)
                    .or_default()
                    .extend(std::mem::take(&mut self.ejecuciones));
            }
            let clave = (c.symbol.clone(), c.id_orden, c.id_operacion);
            if self.conocida(&clave, dia) {
                return false;
            }
            return self.por_dia.entry(dia).or_default().insert(clave);
        }
        // Sólo Binance sin identidad completa necesita la heurística temporal.
        let ultima = self
            .sin_id
            .entry((c.symbol.clone(), c.was_long))
            .or_default();
        if c.ts_ms == 0 || (*ultima != 0 && c.ts_ms.abs_diff(*ultima) <= 5_000) {
            return false;
        }
        *ultima = c.ts_ms;
        true
    }
}

/// Una orden de cierre que aún se está llenando. Para aprender, una orden es una operación, aunque Binance
/// la ejecute en diez trozos.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct CierreEnCurso {
    simbolo: String,
    orden: u64,
    neto: f64,
    del_nucleo: bool,
    ultima_ms: u64,
    llena: bool,
    #[serde(default)]
    objetivo_paciente: Option<String>,
    #[serde(default)]
    cantidad: f64,
    #[serde(default)]
    ausencias: u8,
    // Lado, precio y comisión por unidad del primer trato, incluso tras compactar el diario.
    #[serde(default)]
    compra: Option<(bool, f64, f64)>,
    /// Algún trozo llegó sin precio de entrada o con la comisión sin valorar: la orden no enseña.
    dudosa: bool,
}

impl CierreEnCurso {
    // Sólo los cierres inmediatos tienen plazo. Una GTX puede seguir en el libro.
    const ESPERA_MS: u64 = 3_600_000;

    fn es_meta(&self, k: &(String, u64, u64)) -> bool {
        self.orden == k.1 && self.simbolo == k.0 && self.objetivo_paciente.is_some()
    }

    fn puede_consultar(&self, ahora: u64) -> bool {
        self.ausencias == 0 || ahora.saturating_sub(self.ultima_ms) >= 60_000
    }

    fn anotar_consulta(&mut self, ausente: bool, ahora: u64) {
        if !ausente {
            self.ausencias = 0;
        } else if self.puede_consultar(ahora) {
            self.ultima_ms = ahora;
            self.ausencias = self.ausencias.saturating_add(1);
            if self.ausencias >= 3 {
                self.dudosa = true;
                self.llena = true;
                eprintln!(
                    "[GTX] {} orden {} sin resultado tras tres -2013",
                    self.simbolo, self.orden
                );
            }
        }
    }

    fn terminal(&self, o: &execution_engine::TrackedOrder) -> bool {
        use execution_engine::OrderStatus::*;
        o.symbol == self.simbolo
            && o.order_id == self.orden
            && matches!(o.status, Canceled | Expired | Filled)
    }

    fn acabada(&self, ahora_ms: u64) -> bool {
        self.llena
            || (self.objetivo_paciente.is_none()
                && ahora_ms.saturating_sub(self.ultima_ms) >= Self::ESPERA_MS)
    }
}

impl CierresContados {
    /// Lo que llega de Binance. Dice si había algo nuevo que contar. Una ejecución ya valorada puede volver
    /// tras un reinicio sin el cambio de la comisión: no es una duda nueva.
    fn apunta(
        &mut self,
        c: &execution_engine::trade_accounting::BracketClose,
        neto: Option<f64>,
        ahora_ms: u64,
    ) -> bool {
        // Un aviso con número y sin hora se perdería por viejo, y uno con una hora que no ha llegado dejaría fuera
        // todos los siguientes. Los dos cuentan como de ahora.
        let corregido;
        let sin_hora = c.ts_ms == 0 || c.ts_ms > ahora_ms.saturating_add(86_400_000);
        let c = if sin_hora && c.id_orden != 0 && c.id_operacion != 0 {
            corregido = execution_engine::trade_accounting::BracketClose {
                ts_ms: ahora_ms,
                ..c.clone()
            };
            &corregido
        } else {
            c
        };
        let clave = (c.symbol.clone(), c.id_orden, c.id_operacion);
        let nueva = match neto {
            Some(_) => self.admitir(c),
            None if c.objetivo_paciente.is_some() => self.admitir(c),
            None => !self.conocida(&clave, c.ts_ms / 86_400_000),
        };
        if nueva {
            self.suma(c, neto, ahora_ms);
        }
        nueva
    }

    /// `neto` ausente: ese trozo no se puede valorar.
    fn suma(
        &mut self,
        c: &execution_engine::trade_accounting::BracketClose,
        neto: Option<f64>,
        ahora_ms: u64,
    ) {
        // Sin número de orden no hay con qué juntarlo: cada trozo va solo.
        let suya = |e: &&mut CierreEnCurso| {
            c.id_orden != 0 && e.orden == c.id_orden && e.simbolo == c.symbol
        };
        let llena = c.orden_llena || c.id_orden == 0;
        if let Some(e) = self.en_curso.iter_mut().find(suya) {
            e.neto += neto.unwrap_or(0.0);
            e.cantidad += c.qty;
            e.dudosa |= neto.is_none();
            e.llena |= llena
                && (e.objetivo_paciente.is_none()
                    || c.cantidad_acumulada <= e.cantidad * (1.0 + 1e-12));
            e.ausencias = 0;
            e.ultima_ms = ahora_ms;
            return;
        }
        self.en_curso.push(CierreEnCurso {
            simbolo: c.symbol.clone(),
            orden: c.id_orden,
            neto: neto.unwrap_or(0.0),
            del_nucleo: c.trigger == "CORE",
            objetivo_paciente: c.objetivo_paciente.clone(),
            cantidad: c.qty,
            ultima_ms: ahora_ms,
            ausencias: 0,
            compra: c
                .comision_entrada_usdt
                .filter(|_| c.objetivo_paciente.is_some() && c.qty > 0.0)
                .map(|f| (c.was_long, c.entry_price, f / c.qty)),
            llena,
            dudosa: neto.is_none(),
        });
    }

    // Tras reiniciar, el registro no conoce las órdenes del diario. Alternar para que una sin respuesta no tape al resto.
    fn objetivo_ausente(
        &self,
        registro: &execution_engine::order_registry::OrderRegistry,
        turno: &mut usize,
        ahora: u64,
    ) -> Option<(String, String, u64)> {
        let n = self.en_curso.len();
        for _ in 0..n {
            let i = *turno % n;
            *turno = i + 1;
            let e = &self.en_curso[i];
            if let Some(id) = &e.objetivo_paciente {
                if !e.llena
                    && e.puede_consultar(ahora)
                    && registro
                        .get(id)
                        .is_none_or(|o| e.terminal(&o) && o.executed_qty > e.cantidad)
                {
                    return Some((e.simbolo.clone(), id.clone(), e.orden));
                }
            }
        }
        None
    }

    // Un estado terminal sólo vale si también han llegado todas sus ejecuciones.
    fn revisar_objetivos(&mut self, registro: &execution_engine::order_registry::OrderRegistry) {
        for e in &mut self.en_curso {
            if let Some(id) = &e.objetivo_paciente {
                e.llena = e.llena
                    || registro.get(id).is_some_and(|o| {
                        e.terminal(&o)
                            && e.cantidad > 0.0
                            && (o.executed_qty - e.cantidad).abs() <= e.cantidad * 1e-12
                    });
            }
        }
    }

    // Comprobar la página entera antes de publicar nada. Una respuesta parcial se vuelve a pedir.
    fn faltantes(
        &self,
        o: &execution_engine::TrackedOrder,
        cuerpo: &str,
    ) -> Option<Vec<execution_engine::trade_accounting::BracketClose>> {
        use execution_engine::trade_accounting::{entrada_de_cierre, gross_pnl, BracketClose};
        let id = &o.client_order_id;
        let e = self
            .en_curso
            .iter()
            .find(|e| e.terminal(o) && e.objetivo_paciente.as_ref() == Some(id) && !e.llena)?;
        let filas: Vec<serde_json::Value> = serde_json::from_str(cuerpo).ok()?;
        let mut vistos = std::collections::HashSet::new();
        let mut cantidad = e.cantidad;
        let mut nuevos = Vec::new();
        for t in filas {
            if t["symbol"] != o.symbol || t["orderId"] != o.order_id {
                continue;
            }
            let n = t["id"].as_u64().filter(|&n| n != 0)?;
            let clave = (o.symbol.clone(), o.order_id, n);
            if !vistos.insert(n) || self.conocida(&clave, 0) {
                continue;
            }
            let ms = t["time"].as_u64().filter(|&ms| ms > 0)?;
            if t["side"] != o.side || t.get("commission").is_none() {
                return None;
            }
            let largo = o.side == "SELL";
            let f: execution_engine::Fill = serde_json::from_value(t).ok()?;
            if f.qty <= 0.0 || f.price <= 0.0 || !matches!(o.side.as_str(), "BUY" | "SELL") {
                return None;
            }
            let (precio, cargo) = if let Some((lado, px, coste)) = e.compra {
                if lado != largo {
                    return None;
                }
                (px, Some(coste * f.qty))
            } else {
                let hasta = execution_engine::user_data_stream::limite_entrada(id, ms);
                entrada_de_cierre(None, &o.symbol, largo, hasta, id)
                    .map_or((0.0, None), |a| (a.precio, a.prorrata(f.qty)))
            };
            cantidad += f.qty;
            nuevos.push(BracketClose {
                symbol: o.symbol.clone(),
                id_orden: o.order_id,
                id_operacion: n,
                ts_ms: ms,
                objetivo_paciente: Some(id.clone()),
                was_long: largo,
                qty: f.qty,
                cantidad_acumulada: cantidad,
                entry_price: precio,
                exit_price: f.price,
                pnl_gross: gross_pnl(largo, precio, f.price, f.qty),
                comision_entrada_usdt: cargo,
                comision: Some(f.commission),
                activo_comision: f.commission_asset,
                trigger: "TP",
                ..Default::default()
            });
        }
        if !cantidad.is_finite() || (cantidad - o.executed_qty).abs() > cantidad * 1e-12 {
            return None;
        }
        nuevos.last_mut()?.orden_llena = true;
        Some(nuevos)
    }

    /// El neto de las que ya acabaron y si las cerró el núcleo. Las dudosas salen sin enseñar.
    fn acabadas(&mut self, ahora_ms: u64) -> Vec<(f64, bool)> {
        let (salen, siguen) = std::mem::take(&mut self.en_curso)
            .into_iter()
            .partition::<Vec<_>, _>(|e| e.acabada(ahora_ms));
        self.en_curso = siguen;
        salen
            .into_iter()
            .filter(|e| !e.dudosa)
            .map(|e| (e.neto, e.del_nucleo))
            .collect()
    }
}

static KELLY_ESCRITOR: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn persist_kelly_envelope(
    env: &risk_engine::kelly_envelope::RiskEnvelope,
    cierres: &CierresContados,
) -> std::io::Result<()> {
    let _escritor = KELLY_ESCRITOR.lock().unwrap_or_else(|e| e.into_inner());
    guardar_kelly(env, cierres)
}

fn guardar_kelly(
    env: &risk_engine::kelly_envelope::RiskEnvelope,
    cierres: &CierresContados,
) -> std::io::Result<()> {
    let body = serde_json::json!({
        "alpha": env.posterior.alpha,
        "beta": env.posterior.beta,
        "avg_win": env.avg_win,
        "avg_loss": env.avg_loss,
        "cierres": cierres,
    });
    // CL-48: por entorno. Antes `data/kelly_envelope.json` era común a demo
    // y producción: los cierres de testnet sembraban el posterior real.
    let path = quantum_arena::paths::env_data_path("kelly_envelope.json");
    quantum_engine::host_oms::publicar_duradero(
        std::path::Path::new(&path),
        body.to_string().as_bytes(),
    )
}

/// F1-059 (Ola Ω170): Persistencia asíncrona no bloqueante de la envolvente de Kelly.
/// Evita llamadas síncronas a `std::fs::write` + `fsync` en el bucle caliente de eventos del host.
fn persist_kelly_envelope_async(
    rt_handle: &tokio::runtime::Handle,
    env: &risk_engine::kelly_envelope::RiskEnvelope,
    cierres: &Arc<CierresContados>,
) {
    static VERSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let version = VERSION.fetch_add(1, Ordering::AcqRel) + 1;
    let env = env.clone();
    let cierres = Arc::clone(cierres);
    rt_handle.spawn_blocking(move || {
        let _escritor = KELLY_ESCRITOR.lock().unwrap_or_else(|e| e.into_inner());
        if !APAGANDO.load(Ordering::Acquire) && version == VERSION.load(Ordering::Acquire) {
            if let Err(e) = guardar_kelly(&env, &cierres) {
                telemetry_engine::telemetry_err!(
                    "[KELLY] No se pudo guardar la envolvente y sus ejecuciones: {}",
                    e
                );
            }
        }
    });
}

/// HOST-005 — restaura la envolvente desde el kelly_envelope.json del
/// entorno (CL-48).
/// Tolerante a archivo ausente/corrupto/incompleto (false ⇒ el llamador
/// continúa con el posterior fresco de Jeffreys — degradación, no pánico).
fn restore_kelly_envelope(
    env: &mut risk_engine::kelly_envelope::RiskEnvelope,
    cierres: &mut CierresContados,
) -> bool {
    let Ok(content) =
        std::fs::read_to_string(quantum_arena::paths::env_data_path("kelly_envelope.json"))
    else {
        return false; // primera ejecución — nada que restaurar
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&content) else {
        telemetry_server::telemetry_log!(
            "⚠️ [KELLY] kelly_envelope.json corrupto — envolvente fresca"
        );
        return false;
    };
    let g = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let (Some(alpha), Some(beta), Some(avg_win), Some(avg_loss)) =
        (g("alpha"), g("beta"), g("avg_win"), g("avg_loss"))
    else {
        telemetry_server::telemetry_log!(
            "⚠️ [KELLY] kelly_envelope.json incompleto — envolvente fresca"
        );
        return false;
    };
    // Saneo: el posterior jamás baja del prior de Jeffreys (0.5/0.5) y los
    // payoffs son magnitudes finitas no negativas — un archivo manipulado
    // o de otra era no inyecta un edge fantasma.
    if !alpha.is_finite()
        || !beta.is_finite()
        || alpha < 0.5
        || beta < 0.5
        || !avg_win.is_finite()
        || !avg_loss.is_finite()
        || avg_win < 0.0
        || avg_loss < 0.0
    {
        telemetry_server::telemetry_log!(
            "⚠️ [KELLY] kelly_envelope.json con valores inválidos — envolvente fresca"
        );
        return false;
    }
    // Un archivo de antes no trae la lista: lo aprendido se conserva, porque tirarlo levantaría un veto.
    if let Some(datos) = v.get("cierres") {
        let Ok(vistos) = serde_json::from_value(datos.clone()) else {
            telemetry_server::telemetry_log!("⚠️ [KELLY] Identidades ilegibles en la envolvente");
            return false;
        };
        *cierres = vistos;
    }
    env.posterior.alpha = alpha;
    env.posterior.beta = beta;
    env.avg_win = avg_win;
    env.avg_loss = avg_loss;
    env.payoff_ratio = (avg_win + 1e-3) / (avg_loss + 1e-3);
    true
}

/// HOST-016 (informe decimocuarto) — UN SOLO sincronizador NTP vivo.
/// El spawn de la transición demo→mainnet dejaba DOS loops NTP infinitos
/// compitiendo por `server_time_offset_ms` (el offset oscilaba cada 15s
/// según qué loop ganara el fetch). Generación monótona: al lanzar un
/// sincronizador nuevo, los anteriores observan su generación obsoleta en
/// su guardia y salen.
///
/// RB-N1 (Codex RB, 2026-11-10): …y el que queda, CORRE. La guardia
/// original comparaba el contador con el valor previo de `fetch_add` y toda
/// generación —también la única— se daba por reemplazada en su primer
/// chequeo: desde 97996eba0 (2026-09-17) el bucle Kalman no tomó una sola
/// muestra en producción y la deriva del reloj entró entera en la edad del
/// dato (a3d: 97 812 LATENCY PANIC con la deriva en −4 863 ms). La guardia
/// vive ahora en `execution_engine::ntp::SincronizadorUnico`, con contratos
/// de conducta, y guarda también el estado del reloj (ancla + Kalman) que
/// comparten todas las generaciones: la de la transición a mainnet sigue
/// corrigiendo contra la misma ancla en vez de reiniciar la corrección.
static SINCRONIZADOR_NTP: execution_engine::ntp::SincronizadorUnico =
    execution_engine::ntp::SincronizadorUnico::new();

#[derive(Clone, Copy)]
struct MuestraPublicaLatencia {
    secuencia: u64,
    acotada: Option<(
        data_ingest::edad_feed::EdadAcotada,
        execution_engine::ntp::EvidenciaProyeccion,
    )>,
}

impl MuestraPublicaLatencia {
    fn publicar(destino: &Mutex<Option<Self>>, es_publico: bool, muestra: Option<Self>) {
        if !es_publico {
            return;
        }
        let mut ultima = destino.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(muestra) = muestra {
            *ultima = Some(muestra);
        } else if let Some(anterior) = ultima.as_mut() {
            // Un evento sin sello retira la evidencia y conserva la secuencia.
            anterior.acotada = None;
        }
    }

    fn edad_vigente(
        self,
        actual: execution_engine::ntp::EvidenciaProyeccion,
        ahora: Instant,
    ) -> Option<data_ingest::edad_feed::EdadAcotada> {
        let (edad, reloj) = self.acotada?;
        reloj.compatible_en(actual, ahora).then_some(edad)
    }
}

fn spawn_ntp_synchronizer(
    handle: &tokio::runtime::Handle,
    client: Arc<execution_engine::client::BinanceClient>,
    arena: Arc<quantum_arena::GlobalArena>,
    ventana_rtt_min: bool,
) {
    let generacion = SINCRONIZADOR_NTP.reclamar();
    if generacion > 1 {
        telemetry_server::telemetry_log!(
            "🔁 [NTP-SYNC] Generación {} — sincronizadores anteriores abortados (HOST-016: un solo loop vivo)",
            generacion
        );
    }
    if ventana_rtt_min {
        SINCRONIZADOR_NTP
            .activar_ventana_rtt_min(execution_engine::ntp::VENTANA_RTT_MIN_POR_DEFECTO);
        telemetry_server::telemetry_log!(
            "🕐 [RELOJ-VIVO] {}=1: la corrección del reloj es la muestra de menor RTT de las últimas {} (una cada 15 s)",
            execution_engine::ntp::ENV_RELOJ_VENTANA_RTT_MIN,
            execution_engine::ntp::VENTANA_RTT_MIN_POR_DEFECTO
        );
    }
    handle.spawn(async move {
        let mut muestras_vistas: u64 = 0;
        let observador = move |m: execution_engine::ntp::MuestraNtp| {
            muestras_vistas = muestras_vistas.saturating_add(1);
            if ventana_rtt_min && execution_engine::ntp::merece_linea_por_minuto(muestras_vistas) {
                if let Some(reloj) = SINCRONIZADOR_NTP.evidencia_proyeccion() {
                    let ahora = Instant::now();
                    telemetry_server::telemetry_log!(
                        "🕐 [RELOJ-VIVO] generación {}: corrección de la proyección {} ms (RTT monótono elegido {:?}, antigüedad {:?}; RTT monótono último {:?}, antigüedad {:?}; intervalo vigente {:?} ms), offset de pared {} ms",
                        generacion,
                        reloj.correccion_ms(),
                        reloj.rtt_elegida(),
                        reloj.antiguedad_elegida(ahora),
                        reloj.rtt_ultima(),
                        reloj.antiguedad_ultima(ahora),
                        reloj.correcciones_vigentes(ahora),
                        m.offset_pared_ms
                    );
                }
            }
            if !execution_engine::ntp::merece_aviso(&m) {
                return;
            }
            if m.aceptada {
                let correccion = match m.correccion_ms {
                    Some(c) => format!("{} ms", c),
                    None => "— (ancla fijada)".to_string(),
                };
                telemetry_server::telemetry_log!(
                    "🕐 [NTP-SYNC] Generación {} viva — muestra #{}: offset de pared {} ms, corrección de la proyección {}, RTT {} ms",
                    generacion,
                    m.aceptadas,
                    m.offset_pared_ms,
                    correccion,
                    m.rtt_ms
                );
            } else {
                telemetry_server::telemetry_log!(
                    "⚠️ [NTP-SYNC] Generación {}: {} mediciones seguidas descartadas por RTT (la última {} ms) — el reloj no se corrige mientras dure",
                    generacion,
                    m.rechazadas_seguidas,
                    m.rtt_ms
                );
            }
        };
        let sync = execution_engine::ntp::start_ntp_synchronizer(
            client,
            arena,
            SINCRONIZADOR_NTP.estado(),
            observador,
        );
        let fin = execution_engine::ntp::correr_mientras_vigente(
            &SINCRONIZADOR_NTP,
            generacion,
            std::time::Duration::from_millis(500),
            sync,
        )
        .await;
        if fin == execution_engine::ntp::FinSincronizador::Relevado {
            telemetry_server::telemetry_log!(
                "🛑 [NTP-SYNC] Sincronizador de generación {} superseded — loop detenido (HOST-016)",
                generacion
            );
        }
    });
}

/// Contexto recuperado de una posición desde el diario de entradas.
struct RecoveredContext {
    tau_ms: u64,
    ml: f64,
    age_hours: f64,
}

// ── PARCHE r1 (escrituras de fondo): 0 escrituras síncronas a disco en el
// camino de órdenes. Copia el patrón vigente del repo (trade-fills-io en
// crates/execution-engine/src/trade_accounting.rs:221-271 y
// dark-alpha-dataset-writer en crates/god-engine-core/src/dataset_recorder.rs):
// canal acotado, try_send no bloqueante, contador de descartes y hilo
// escritor propio. DURABILIDAD: las posiciones tras una caída se restauran del
// EXCHANGE (FASE 5, reconcile con positionRisk); el diario sólo recupera τ/ml
// y sin él la re-protección cae al piso espectral conservador (ancla rápida),
// así que una línea pendiente en el canal degrada el contexto, no la posición.
const DIARIO_COLA_CAPACIDAD: usize = 1024;

/// Mensaje del escritor de fondo: una línea para una ruta, o el comprobante
/// de drenado del apagado.
enum DiarioMsg {
    Linea {
        ruta: std::path::PathBuf,
        linea: String,
    },
    Volcar(std::sync::mpsc::Sender<()>),
}

/// Líneas descartadas por canal lleno o escritor muerto (nunca se bloquea el
/// hilo de órdenes por el diario).
static DIARIO_DESCARTADAS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Marca (ms de reloj) del último aviso de descarte: máx. 1 aviso por minuto.
static DIARIO_ULTIMO_AVISO_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static DIARIO_TX: std::sync::LazyLock<std::sync::mpsc::SyncSender<DiarioMsg>> =
    std::sync::LazyLock::new(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<DiarioMsg>(DIARIO_COLA_CAPACIDAD);
        // Hilo demonio por diseño: el proceso vive mientras el motor viva.
        let spawned = std::thread::Builder::new()
            .name("position-journal-io".to_string())
            .spawn(move || drenar_diario_en_hilo(rx));
        if let Err(ref e) = spawned {
            telemetry_server::telemetry_log!(
                "⚠️ [DIARIO] no se pudo lanzar el hilo position-journal-io ({}): las líneas del diario se descartan contadas",
                e
            );
        }
        tx
    });

/// Bucle del escritor de fondo: handle de archivo abierto UNA vez por ruta y
/// `write_all` por línea, SIN BufWriter: el lector vivo
/// `entrada_diario` en trade_accounting firma el archivo por
/// (mtime, len) y un búfer retrasaría esa firma.
fn drenar_diario_en_hilo(rx: std::sync::mpsc::Receiver<DiarioMsg>) {
    use std::io::Write;
    let mut handles: std::collections::HashMap<std::path::PathBuf, std::fs::File> =
        std::collections::HashMap::new();
    while let Ok(msg) = rx.recv() {
        match msg {
            DiarioMsg::Linea { ruta, linea } => {
                let escrito = handles
                    .get_mut(&ruta)
                    .is_some_and(|f| f.write_all(linea.as_bytes()).is_ok());
                if !escrito {
                    // Primera línea de la ruta, o handle podrido (disco caído
                    // y vuelto): abrir una vez más y reintentar esa línea.
                    if let Some(dir) = ruta.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    if let Ok(f) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&ruta)
                    {
                        handles.insert(ruta.clone(), f);
                        if let Some(f) = handles.get_mut(&ruta) {
                            let _ = f.write_all(linea.as_bytes());
                        }
                    }
                }
            }
            DiarioMsg::Volcar(ack) => {
                // File::write_all ya está en el SO; el ack certifica que el
                // canal quedó procesado hasta este punto.
                let _ = ack.send(());
            }
        }
    }
}

/// Encola una línea al escritor de fondo. `try_send`: nunca bloquea el hilo de
/// órdenes; canal lleno o muerto ⇒ descarte contado y aviso (máx. 1/min).
fn encolar_linea_diario(
    tx: &std::sync::mpsc::SyncSender<DiarioMsg>,
    ruta: &std::path::Path,
    linea: String,
) -> bool {
    match tx.try_send(DiarioMsg::Linea {
        ruta: ruta.to_path_buf(),
        linea,
    }) {
        Ok(()) => true,
        Err(_) => {
            let n = DIARIO_DESCARTADAS.fetch_add(1, Ordering::Relaxed) + 1;
            aviso_diario_limitado(n);
            false
        }
    }
}

/// Aviso de descartes del diario, como máximo una vez por minuto.
fn aviso_diario_limitado(n: u64) {
    let ahora_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let ultimo = DIARIO_ULTIMO_AVISO_MS.load(Ordering::Relaxed);
    if ahora_ms.saturating_sub(ultimo) >= 60_000
        && DIARIO_ULTIMO_AVISO_MS
            .compare_exchange(ultimo, ahora_ms, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok()
    {
        telemetry_server::telemetry_log!(
            "⚠️ [DIARIO] canal del escritor lleno o muerto: {} líneas descartadas; el arranque reconcilia con el exchange y el contexto espectral cae al piso conservador",
            n
        );
    }
}

/// Drenado del diario para el apagado ordenado y la compactación del arranque:
/// encola un comprobante detrás de todo lo pendiente y espera el ack. Acotado
/// (5 s de reintento + 5 s de ack): nunca cuelga el cierre.
fn drenar_diario_de_posicion() -> bool {
    let tx = &*DIARIO_TX;
    let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
    let plazo = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < plazo {
        match tx.try_send(DiarioMsg::Volcar(ack_tx.clone())) {
            Ok(()) => {
                return ack_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .is_ok();
            }
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => return false,
        }
    }
    false
}

/// B2.7 — DIARIO DE CONTEXTO de una entrada confirmada: la τ con la que se
/// dimensionó la ranura y el ml que la motivó, para re-protegerla con rigor
/// espectral tras un reinicio (`recover_position_context`). CL-45b: con la
/// cantidad llenada y la τ de la ranura de ESTA reserva; antes, la cantidad
/// pedida y la τ de la primera ranura abierta del lado.
fn anotar_diario_de_posicion(
    arena: &quantum_arena::GlobalArena,
    reserva: &god_engine_core::entry_reservation::EntryReservation,
    symbol: &str,
    is_long: bool,
    qty: f64,
    px: f64,
    oco: Option<&str>,
) {
    let ruta = quantum_arena::paths::env_data_path("position_journal.jsonl");
    anotar_diario_de_posicion_en(
        std::path::Path::new(&ruta),
        arena,
        reserva,
        symbol,
        is_long,
        qty,
        px,
        oco,
    );
}

#[allow(clippy::too_many_arguments)]
fn anotar_diario_de_posicion_en(
    ruta: &std::path::Path,
    arena: &quantum_arena::GlobalArena,
    reserva: &god_engine_core::entry_reservation::EntryReservation,
    symbol: &str,
    is_long: bool,
    qty: f64,
    px: f64,
    oco: Option<&str>,
) {
    let posicion = arena
        .coins
        .get(reserva.coin_id)
        .map(|c| c.positions.get_slot(reserva.slot));
    let marca = posicion.map_or(0, |p| p.marca_fill_entrada_ms.load(Ordering::Acquire));
    let entrada = posicion.and_then(|p| p.snapshot()).filter(|p| {
        p.generation == reserva.generation && p.is_long == is_long && reserva.symbol == symbol
    });
    let px = if *execution_engine::trade_accounting::PRECIO_REAL_KELLY {
        entrada.map_or(px, |p| p.precio_contable)
    } else {
        px
    };
    let tau_ms = entrada.map_or(0, |p| p.entry_tau_ms);
    let ml = arena
        .coins
        .get(reserva.coin_id)
        .map(|c| c.ml_prob.load(Ordering::Relaxed))
        .unwrap_or(0.5);
    let jr = serde_json::json!({
        "ts": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default().as_millis() as u64,
        "sym": symbol, "long": is_long, "qty": qty, "px": px, "tau_ms": tau_ms, "ml": ml,
        "entrada_ms": entrada.map(|p| p.entry_time_ms.max(marca)),
        "reserva": (reserva.slot, reserva.generation), "oco": oco,
        "conjunto": oco.and_then(|id| execution_engine::trade_accounting::parada_compartida(symbol, is_long, id)),
        "comision_usdt": entrada.filter(|p| p.quantity == qty).map(|p| p.entry_fee),
    })
    .to_string()
        + "\n";
    // PARCHE r1: la syscall de disco (open+write_all por entrada) sale del
    // hilo de órdenes; el escritor de fondo abre el archivo UNA vez por ruta.
    let _ = encolar_linea_diario(&DIARIO_TX, ruta, jr);
}

/// B2.7: lee el position_journal.jsonl del entorno (CL-48) y devuelve el ÚLTIMO registro que
/// matchea símbolo+lado — la τ espectral y la predicción ML que motivaron la
/// entrada. Tolerante a diario ausente/corrupto (None ⇒ el llamador usa el
/// piso espectral conservador).
fn recover_position_context(symbol: &str, is_long: bool) -> Option<RecoveredContext> {
    let content = std::fs::read_to_string(quantum_arena::paths::env_data_path(
        "position_journal.jsonl",
    ))
    .ok()?;
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let mut best: Option<(u64, u64, f64)> = None; // (ts, tau, ml)
    for line in content.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let sym = v.get("sym").and_then(|x| x.as_str()).unwrap_or("");
        if sym != symbol || v.get("long").and_then(|x| x.as_bool()) != Some(is_long) {
            continue;
        }
        let ts = v.get("ts").and_then(|x| x.as_u64()).unwrap_or(0);
        if best.map(|(b, _, _)| ts >= b).unwrap_or(true) {
            best = Some((
                ts,
                v.get("tau_ms").and_then(|x| x.as_u64()).unwrap_or(0),
                v.get("ml").and_then(|x| x.as_f64()).unwrap_or(0.5),
            ));
        }
    }
    best.map(|(ts, tau_ms, ml)| RecoveredContext {
        tau_ms,
        ml,
        age_hours: now_ms.saturating_sub(ts) as f64 / 3_600_000.0,
    })
}

/// La entrada que va a cerrar una salida de emergencia, buscada antes de mandarla: la orden se la lleva y el
/// aviso de Binance enseña el resultado de verdad. Sin ella Kelly no veía estas salidas, que suelen perder. Si el
/// núcleo ya soltó la posición, no enseña.
fn entrada_de_emergencia(
    arena: &quantum_arena::GlobalArena,
    symbol: &str,
    was_long: bool,
) -> Option<execution_engine::trade_accounting::EntradaCierre> {
    let i = quantum_arena::symbol_registry::try_index(symbol)?;
    execution_engine::trade_accounting::entrada_abierta(&arena.coins.get(i)?.positions, was_long)
}

/// Manda la orden de una salida de emergencia con su entrada, si se sabe cuál es.
async fn con_su_entrada<T>(
    entrada: Option<execution_engine::trade_accounting::EntradaCierre>,
    orden: impl std::future::Future<Output = T>,
) -> T {
    match entrada {
        Some(_) => {
            execution_engine::order_registry::CIERRE_LOCAL
                .scope(entrada, orden)
                .await
        }
        None => orden.await,
    }
}

/// B3.19 — CIERRE DE EMERGENCIA a la contabilidad: los reduce-only de
/// emergencia (naked-escalation B3.5, X-009 del OCO de entrada) cerraban
/// posiciones reales que ni el core ni B3.7 veían — invisibles al diario y
/// al posterior de Kelly (sólo el income del fee-breaker las registraba).
/// El precio vivo es una estimación. Sin comisión real de salida
/// queda evidencia en el diario pero ningún neto para Kelly.
fn record_emergency_close(
    symbol: &str,
    was_long: bool,
    qty: f64,
    arena: &Arc<quantum_arena::GlobalArena>,
    entrada: Option<execution_engine::trade_accounting::EntradaCierre>,
    trigger: &'static str,
) {
    let ts_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let moneda = quantum_arena::symbol_registry::try_index(symbol).and_then(|i| arena.coins.get(i));
    let entry_price = entrada.map_or(0.0, |e| e.precio);
    let exit_price = moneda.map_or(0.0, |c| c.current_price.load(Ordering::Relaxed));
    // Shared direction convention: a long gains when exit > entry.
    // This remains a local estimate, NOT fill-confirmed accounting evidence.
    let pnl_gross = match execution_engine::trade_accounting::checked_gross_pnl(
        was_long,
        entry_price,
        exit_price,
        qty,
    ) {
        Ok(pnl) => pnl,
        Err(execution_engine::trade_accounting::AccountingError::InvalidEntryPrice) => {
            quantum_arena::protection_health::mark_dirty();
            0.0 // El diario conserva la estimación con entrada y resultado nulos.
        }
        Err(reason) => {
            quantum_arena::protection_health::mark_dirty();
            telemetry_engine::telemetry_err!(
                "[EMERGENCY ACCOUNTING] numeric evidence unavailable: {:?}; no fabricated outcome",
                reason
            );
            return;
        }
    };
    execution_engine::trade_accounting::record_bracket_close(
        execution_engine::trade_accounting::BracketClose {
            ts_ms,
            symbol: symbol.to_string(),
            was_long,
            qty,
            entry_price,
            exit_price,
            stop_price: 0.0,
            pnl_gross,
            reserva: entrada.and_then(|e| e.reserva),
            comision_entrada_usdt: entrada.and_then(|e| e.prorrata(qty)),
            trigger,
            slippage_bps: 0.0,
            ..Default::default() // Sin comisión de salida real, no enseña.
        },
    );
}

/// Además del contexto reciente, conservar cada par que aún pueda cerrar una posición.
fn compact_position_journal(
    path: &str,
    abiertas: &std::collections::HashSet<(&str, bool)>,
    riesgos_leidos: bool,
) {
    // PARCHE r1: drenar el escritor de fondo antes de leer, para no compactar
    // por encima de líneas aún pendientes en el canal.
    if !riesgos_leidos || !drenar_diario_de_posicion() {
        return;
    }
    const COMPACT_THRESHOLD: usize = 500;
    let Ok(content) = std::fs::read_to_string(path) else {
        return; // diario ausente: primera ejecución — nada que compactar
    };
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() <= COMPACT_THRESHOLD {
        return;
    }
    let corte = lines.len().saturating_sub(COMPACT_THRESHOLD);
    let mut recientes = Vec::with_capacity(COMPACT_THRESHOLD);
    let mut latest: std::collections::HashMap<(String, bool), (u64, &str)> =
        std::collections::HashMap::new();
    let mut discarded = 0usize;
    for (i, line) in lines.iter().enumerate() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            discarded += 1;
            continue;
        };
        let key = (
            v.get("sym")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            v.get("long").and_then(|x| x.as_bool()).unwrap_or(false),
        );
        let ts = v.get("ts").and_then(|x| x.as_u64()).unwrap_or(0);
        let vivo = v["oco"].is_string() && abiertas.contains(&(key.0.as_str(), key.1));
        if i >= corte || vivo {
            latest.remove(&key);
            recientes.push((ts, *line));
        } else if latest.get(&key).map(|(b, _)| ts >= *b).unwrap_or(true) {
            latest.insert(key, (ts, line));
        }
    }
    use std::io::Write;
    // Orden por ts: el diario queda determinista y legible.
    let mut ordered: Vec<_> = latest.into_values().chain(recientes).collect();
    ordered.sort_by_key(|(ts, _)| *ts);
    if let Err(e) = guardar_compactado(path, &ordered, |f, linea| writeln!(f, "{linea}")) {
        telemetry_server::telemetry_log!("[DIARIO] No se pudo compactar {path}: {e}");
    } else {
        telemetry_server::telemetry_log!(
            "🧹 [DIARIO] compactado: {} → {} registros ({} corruptos descartados) — rotación B3.8",
            lines.len(),
            ordered.len(),
            discarded
        );
    }
}

fn guardar_compactado(
    ruta: &str,
    filas: &[(u64, &str)],
    escribir: impl Fn(&mut std::fs::File, &str) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let temporal = format!("{ruta}.tmp");
    let mut archivo = std::fs::File::create(&temporal)?;
    let resultado = filas
        .iter()
        .try_for_each(|&(_, linea)| escribir(&mut archivo, linea))
        .and_then(|()| archivo.sync_all());
    drop(archivo);
    resultado
        .and_then(|()| std::fs::rename(&temporal, ruta))
        .inspect_err(|_| {
            if let Err(e) = std::fs::remove_file(&temporal) {
                telemetry_server::telemetry_log!("[DIARIO] No se pudo retirar {temporal}: {e}");
            }
        })
}

// ── D110 (DEMO V2, PARCHE r1): productor del ambito de arranque y del certificado de ciclos ──
// La Demo en Testnet fija la identidad con que el arranque de Produccion compara el recibo v2
// (ambito_arranque.json) y, al cerrar la ventana, produce el recibo (evidencia_ciclos_v2.json).

/// D110: duracion de la ventana de certificacion de la Demo en Testnet, fijada por el encargo
/// del productor del ambito y del certificador de 30 ciclos (90 minutos). Es la ventana que el
/// ambito declara y a la que el recibo debe cuadrar exacto.
const VENTANA_CERTIFICACION_DEMO_MS: u64 = 90 * 60 * 1_000;

/// D110: SHA256 de unos bytes, en hex lowercase (el mismo formato que `hash_de` del recibo).
fn sha256_de_bytes(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    let mut h = sha2::Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// D110: SHA256 del binario en ejecucion, leyendo `current_exe` (patron del medidor del camino
/// caliente). Sin binario legible no hay ambito (fail-closed), nunca un hash parcial.
fn sha256_del_ejecutable() -> Option<String> {
    std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| sha256_de_bytes(&b))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CamposAmbitoArranque {
    estrategia: String,
    sha_binario: String,
    sha_config: String,
}

/// D110: resuelve la estrategia del ambito de arranque en `demo-testnet`.
/// Con GenomeEnvelope activo mantiene su generacion; sin envelope en Demo
/// deriva `"baseline-<sha256>"` del genoma baseline serializado. Fuera de
/// `demo-testnet` devuelve `None`.
fn resolver_estrategia_ambito(
    es_demo_testnet: bool,
    estrategia_genoma: Option<String>,
    genoma_baseline: &quantum_arena::genome::SuperGenotype,
) -> Option<String> {
    if !es_demo_testnet {
        return None;
    }
    estrategia_genoma.or_else(|| {
        serde_json::to_vec(genoma_baseline)
            .ok()
            .map(|b| format!("baseline-{}", sha256_de_bytes(&b)))
    })
}

/// D110: exige estrategia, SHA del binario y SHA de configuracion para emitir
/// el ambito en `demo-testnet` (fail-closed ante cualquier campo faltante).
fn validar_campos_ambito_arranque(
    es_demo_testnet: bool,
    estrategia: Option<String>,
    sha_binario: Option<String>,
    sha_config: Option<String>,
) -> Result<Option<CamposAmbitoArranque>, &'static str> {
    match (es_demo_testnet, estrategia, sha_binario, sha_config) {
        (false, _, _, _) => Ok(None),
        (true, None, _, _) => Err("sin_estrategia"),
        (true, _, None, _) => Err("sin_sha_binario"),
        (true, _, _, None) => Err("sin_sha_config"),
        (true, Some(estrategia), Some(sha_binario), Some(sha_config)) => {
            Ok(Some(CamposAmbitoArranque {
                estrategia,
                sha_binario,
                sha_config,
            }))
        }
    }
}

/// D110: cantidad del venue (f64 del transporte) a la escala de cantidad 1e-8, SOLO si el valor
/// es exactamente representable en esa escala. La reconstruccion de ciclos no admite una cantidad
/// redondeada: si no cabe, `None` (N/D), nunca un cero a ojo.
fn e8_exacto(x: f64) -> Option<i64> {
    if !x.is_finite() {
        return None;
    }
    let escalado = x * 1e8;
    let redondeado = escalado.round();
    if redondeado >= i64::MAX as f64 || redondeado <= i64::MIN as f64 {
        return None;
    }
    let e8 = redondeado as i64;
    (e8 as f64 / 1e8 == x).then_some(e8)
}

/// D110: foto de borde de positionRisk por simbolo. En hedge el venue trae una fila por pierna y
/// la SHORT con signo negativo: se guarda su magnitud. Una fila con lado desconocido, signo
/// inconsistente o cantidad fuera de la escala invalida la FOTO ENTERA (`None`:
/// `FotoBordeAusente`), nunca esa pierna a cero: la foto incompleta no prueba el plano.
fn foto_de_position_risk(
    filas: &[execution_engine::reconciliation::PositionRiskEntry],
) -> Option<std::collections::BTreeMap<String, quantum_engine::ciclos_completos::Foto>> {
    let mut fotos: std::collections::BTreeMap<String, quantum_engine::ciclos_completos::Foto> =
        std::collections::BTreeMap::new();
    for f in filas {
        if f.symbol.is_empty() {
            return None;
        }
        let foto = fotos.entry(f.symbol.clone()).or_default();
        match f.position_side.as_str() {
            "BOTH" => foto.both_e8 = e8_exacto(f.position_amt)?,
            "LONG" => {
                let q = e8_exacto(f.position_amt)?;
                if q < 0 {
                    return None;
                }
                foto.long_e8 = q;
            }
            "SHORT" => {
                let q = e8_exacto(f.position_amt)?;
                if q > 0 {
                    return None;
                }
                foto.short_e8 = -q;
            }
            _ => return None,
        }
    }
    Some(fotos)
}

/// D110 (parche r1) + DINERO-EXACTO r1 (Anexo F): `EntradaCiclos` de la Demo en
/// Testnet al cerrar la ventana, con el dinero del venue como TEXTO DECIMAL EXACTO:
/// - CAJA: filas exactas de `fuente_caja` (registradas por `fetch_income_page` desde el
///   body crudo de /fapi/v1/income). El importe viaja como `DecimalExacto` con su causa
///   N/D si el venue mando un numero JSON sin texto (CICLOS-3 C6), nunca un f64.
/// - FILLS: fuente por fill con identidad (simbolo, orderId, tradeId) e importes exactos
///   (`fuente_fills`: `on_order_trade_update` solo ENCOLA, r1b D1; registra un hilo de fondo
///   y `ventana` drena antes de leer). Canal WS:
///   `cobertura_fills_completa` sigue false en r1 (la reconciliacion REST de fills que
///   acredita continuidad/paginacion es el paso siguiente), asi que sin esa acreditacion
///   el recibo sigue N/D: fail-closed, nunca cobertura inventada.
/// - SALDOS: `walletBalance` de borde con su texto exacto (`fetch_saldo_venue` sobre
///   /fapi/v2/account): T0 se captura al fijar la ventana (junto a la foto T0) y T1 aqui.
///
/// El estado ND se escribe igual como diagnostico y la puerta sigue cerrada; VALIDO solo con
/// cuadratura exacta.
async fn entrada_ciclos_de_la_demo(
    esperado: &quantum_engine::ciclos_completos::AmbitoEsperado,
    foto_t0: Option<&std::collections::BTreeMap<String, quantum_engine::ciclos_completos::Foto>>,
    saldo_t0: Option<quantum_engine::ciclos_completos::SaldoVenue>,
    window_start: u64,
    executor: &execution_engine::executor::OrderExecutor,
) -> quantum_engine::ciclos_completos::EntradaCiclos {
    let desde = esperado.ventana_desde_ms;
    let hasta = esperado.ventana_hasta_ms;
    let mut caja: Vec<quantum_engine::ciclos_completos::CajaVenue> = Vec::new();
    for f in execution_engine::fuente_caja::ventana(desde, hasta) {
        if !f.symbol.is_empty() && !execution_engine::reparto::del_bot(&f.symbol) {
            continue;
        }
        let tipo = match f.income_type.as_str() {
            "REALIZED_PNL" => quantum_engine::ciclos_completos::TipoCaja::RealizedPnl,
            "COMMISSION" => quantum_engine::ciclos_completos::TipoCaja::Comision,
            "FUNDING_FEE" => quantum_engine::ciclos_completos::TipoCaja::Funding,
            "INSURANCE_CLEAR" => quantum_engine::ciclos_completos::TipoCaja::CargoForzoso,
            t if risk_engine::drawdown::es_flujo_externo(t) => {
                quantum_engine::ciclos_completos::TipoCaja::Externo
            }
            // Tipo sin mapeo en r1: la fila no entra en la caja. Sin cobertura de fills
            // acreditada el recibo no puede ser VALIDO, asi que no hay cuadratura falsa; el
            // inventario completo de tipos del venue queda para el paso siguiente.
            _ => continue,
        };
        let libro = quantum_engine::ciclos_completos::Libro {
            entorno: esperado.ambito.entorno.clone(),
            venue: esperado.ambito.venue.clone(),
            cuenta: esperado.ambito.cuenta.clone(),
            simbolo: f.symbol.clone(),
        };
        caja.push(quantum_engine::ciclos_completos::CajaVenue {
            libro,
            tipo,
            tran_id: f.tran_id,
            trade_id: f.trade_id.trim().parse().ok().filter(|t| *t != 0),
            tiempo_ms: f.time,
            asset: f.asset.clone(),
            importe: f.importe,
            tramo: None,
        });
    }
    let foto_t1 = match executor.fetch_position_risk().await {
        Ok(filas) => foto_de_position_risk(&filas),
        Err(e) => {
            telemetry_server::telemetry_log!(
                "⚠️ [D110] foto T1 de positionRisk no disponible: {e}"
            );
            None
        }
    };
    let saldo_t1 = match executor.fetch_saldo_venue().await {
        Ok(importe) => Some(quantum_engine::ciclos_completos::SaldoVenue {
            asset: quantum_engine::ciclos_completos::ACTIVO_DE_CUENTA.to_string(),
            importe,
        }),
        Err(e) => {
            telemetry_server::telemetry_log!(
                "⚠️ [D110] saldo T1 de /fapi/v2/account no disponible: {e}"
            );
            None
        }
    };
    // Fills WS de la ventana, con identidad e importes exactos. Un fill con pierna
    // irreconocible se descarta con su aviso (evidencia degradada, no fabricada).
    let fills: Vec<quantum_engine::ciclos_completos::FillVenue> =
        execution_engine::fuente_fills::ventana(desde, hasta)
            .into_iter()
            .filter(|fill| execution_engine::reparto::del_bot(&fill.simbolo))
            .filter_map(|fill| fill_venue_de_ws(esperado, fill))
            .collect();
    quantum_engine::ciclos_completos::EntradaCiclos {
        ambito: esperado.ambito.clone(),
        // El pre-flight garantiza hedge (ensure_hedge_mode): fuera de el toda orden falla con
        // -4061, asi que los fills de la ventana solo pueden ser hedge.
        modo: quantum_engine::ciclos_completos::ModoPosicion::Hedge,
        ventana_desde_ms: desde,
        ventana_hasta_ms: hasta,
        fills,
        caja,
        foto_t0: foto_t0.cloned(),
        foto_t1,
        // r1 no acredita paginacion ni continuidad de fills: la fuente es WS y no hay
        // bitacora de cobertura (`CoberturaFillsIncompleta`, fail-closed).
        cobertura_fills_completa: false,
        // El funding si, cuando la pasada agotada del income (IngresosAgotados de esta misma
        // iteracion) empieza antes que la ventana de certificacion: su ausencia queda acreditada.
        cobertura_funding_completa: !execution_engine::reparto::activo() && window_start <= desde,
        saldo_t0,
        saldo_t1,
    }
}

/// DINERO-EXACTO r1: mapea un `FillExacto` de la fuente WS al `FillVenue` del
/// certificado. Cantidad y precio van a la escala de cantidades (1e-8) SOLO si el
/// exacto cabe sin redondeo (`en_unidades`); `rp` viaja como importe exacto; un
/// importe ilegible llega con su causa N/D. Pierna (`ps`) irreconocible: el fill
/// se descarta con aviso (no se fabrica una pierna).
fn fill_venue_de_ws(
    esperado: &quantum_engine::ciclos_completos::AmbitoEsperado,
    fill: execution_engine::fuente_fills::FillExacto,
) -> Option<quantum_engine::ciclos_completos::FillVenue> {
    let lado = match fill.lado.as_str() {
        "BUY" => Some(quantum_engine::ciclos_completos::Lado::Compra),
        "SELL" => Some(quantum_engine::ciclos_completos::Lado::Venta),
        _ => None,
    };
    let pierna = match fill.pierna.as_str() {
        "BOTH" => quantum_engine::ciclos_completos::Pierna::Both,
        "LONG" => quantum_engine::ciclos_completos::Pierna::Long,
        "SHORT" => quantum_engine::ciclos_completos::Pierna::Short,
        otro => {
            telemetry_server::telemetry_log!(
                "⚠️ [D110] fill {} (orden {}, trade {}) con positionSide irreconocible '{otro}': se descarta de la fuente por fill",
                fill.simbolo,
                fill.order_id,
                fill.trade_id
            );
            return None;
        }
    };
    let en_e8 = |r: &Result<
        execution_engine::importe_venue::ImporteVenue,
        execution_engine::importe_venue::CausaImporteNd,
    >|
     -> Option<i64> {
        r.as_ref()
            .ok()
            .and_then(|i| i.valor.en_unidades(8))
            .and_then(|v| i64::try_from(v).ok())
    };
    Some(quantum_engine::ciclos_completos::FillVenue {
        libro: quantum_engine::ciclos_completos::Libro {
            entorno: esperado.ambito.entorno.clone(),
            venue: esperado.ambito.venue.clone(),
            cuenta: esperado.ambito.cuenta.clone(),
            simbolo: fill.simbolo.clone(),
        },
        trade_id: fill.trade_id,
        order_id: fill.order_id,
        lado,
        pierna,
        qty_e8: en_e8(&fill.qty),
        precio_e8: en_e8(&fill.precio),
        tiempo_ms: fill.tiempo_ms,
        rp: fill.rp,
        canal: quantum_engine::ciclos_completos::Canal::Ws,
        causa: quantum_engine::ciclos_completos::CausaSalida::Normal,
    })
}

fn registrar_muestra_latencia(histograma: &flight_recorder::LzcntLogHistogram, latencia_ns: u128) {
    flight_recorder::LzcntLogHistogram::record(
        histograma,
        u64::try_from(latencia_ns).unwrap_or(u64::MAX),
    );
}

fn abrir_cinta_diagnostico(
    ruta: &std::path::Path,
    tope: u64,
) -> std::io::Result<(tick_tape::logica::Transporte, usize)> {
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::{self, Read};
    use tick_tape::logica::{ruta_tgb, Transporte};
    use tick_tape::tgb::{
        restituir_tgb, ErrorTgb, FalloTgb, Presupuesto, MAGIA_TGB, MINIMO_CONTENEDOR,
    };

    let verificar_tope = |bytes| {
        if bytes > tope {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ErrorTgb {
                    fallo: FalloTgb::Presupuesto,
                    detalle: format!("{bytes} B > presupuesto de {tope} B"),
                },
            ));
        }
        Ok(())
    };

    let mut archivo = match File::open(ruta) {
        Ok(bin) => {
            let bytes = bin.metadata()?.len();
            verificar_tope(bytes)?;
            let len = usize::try_from(bytes).map_err(|_| io::ErrorKind::InvalidData)?;
            // SAFETY: como en la apertura logica del paquete, el BIN se mapea en solo lectura.
            // El diagnostico no accede a los bytes mapeados.
            let mapa = unsafe { memmap2::MmapOptions::new().len(len).map(&bin)? };
            return Ok((Transporte::Bin, mapa.len()));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => File::open(ruta_tgb(ruta))?,
        Err(error) => return Err(error),
    };

    let bytes_contenedor = archivo.metadata()?.len();
    verificar_tope(bytes_contenedor)?;
    if bytes_contenedor < MINIMO_CONTENEDOR as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            ErrorTgb {
                fallo: FalloTgb::Cortado,
                detalle: "contenedor incompleto".into(),
            },
        ));
    }

    // TGB00001: magia seguida del largo original como u64 little endian (tick-tape, tgb.rs).
    let mut magia = [0; MAGIA_TGB.len()];
    archivo.read_exact(&mut magia)?;
    if &magia != MAGIA_TGB {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            ErrorTgb {
                fallo: FalloTgb::Magia,
                detalle: "no empieza por TGB00001".into(),
            },
        ));
    }
    let mut largo_original = 0_u64.to_le_bytes();
    archivo.read_exact(&mut largo_original)?;
    verificar_tope(u64::from_le_bytes(largo_original))?;

    // El mismo descriptor y un buffer de largo fijo acotan la lectura si cambia el archivo.
    let len = usize::try_from(bytes_contenedor).map_err(|_| io::ErrorKind::InvalidData)?;
    let mut contenedor = Vec::new();
    contenedor
        .try_reserve_exact(len)
        .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
    contenedor.extend_from_slice(&magia);
    contenedor.extend_from_slice(&largo_original);
    let prefijo = contenedor.len();
    contenedor.resize(len, 0);
    archivo.read_exact(&mut contenedor[prefijo..])?;
    if archivo.metadata()?.len() != bytes_contenedor {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "el contenedor cambio de tamano",
        ));
    }

    let original = restituir_tgb(&contenedor, Presupuesto::hasta(tope))?;
    Ok((
        Transporte::Tgb {
            bytes_contenedor,
            sha256_contenedor: Sha256::digest(&contenedor).into(),
            modo: original.modo(),
        },
        original.len(),
    ))
}

fn diagnosticar_datos_locales(
    raiz_cache: Option<&std::path::Path>,
    pares_cache: Option<&str>,
    cinta: Option<&std::path::Path>,
    tope_cinta: Option<&str>,
) -> Vec<String> {
    let mut lineas = Vec::new();
    match (
        raiz_cache,
        pares_cache.filter(|pares| !pares.trim().is_empty()),
    ) {
        (None, _) => lineas.push("WARN [CACHE-COLUMNAS] falta TG_DIAG_CACHE_COLUMNAS_RAIZ".into()),
        (_, None) => lineas.push("WARN [CACHE-COLUMNAS] falta TG_DIAG_CACHE_COLUMNAS_PARES".into()),
        (Some(raiz), Some(pares)) => {
            for par in pares.split(',') {
                let Some((fuente, simbolo)) = par.split_once(':') else {
                    lineas.push("WARN [CACHE-COLUMNAS] se esperaba un par fuente:simbolo".into());
                    continue;
                };
                let (fuente, simbolo) = (fuente.trim(), simbolo.trim());
                if fuente.is_empty() || simbolo.is_empty() || simbolo.contains(':') {
                    lineas.push("WARN [CACHE-COLUMNAS] se esperaba un par fuente:simbolo".into());
                    continue;
                }
                let estado = match cache_columnas::lector::rango_pub(raiz, fuente, simbolo) {
                    Ok(Some((min, max))) => format!(
                        "INFO [CACHE-COLUMNAS] fuente={fuente:?} simbolo={simbolo:?} pub_min_ms={min} pub_max_ms={max}"
                    ),
                    Ok(None) => format!(
                        "WARN [CACHE-COLUMNAS] fuente={fuente:?} simbolo={simbolo:?} sin rango publicado"
                    ),
                    Err(_) => format!(
                        "WARN [CACHE-COLUMNAS] fuente={fuente:?} simbolo={simbolo:?} error al leer el manifiesto"
                    ),
                };
                lineas.push(estado);
            }
        }
    }

    let tope_cinta = tope_cinta.and_then(|tope| tope.trim().parse::<std::num::NonZeroU64>().ok());
    lineas.push(match (cinta, tope_cinta) {
        (None, _) => "WARN [TICK-TAPE] falta TG_DIAG_TICK_TAPE".into(),
        (_, None) => "WARN [TICK-TAPE] TG_DIAG_TICK_TAPE_MAX_BYTES debe ser positivo".into(),
        (Some(ruta), Some(tope)) => match abrir_cinta_diagnostico(ruta, tope.get()) {
            Ok((transporte, bytes)) => {
                format!("INFO [TICK-TAPE] transporte={transporte:?} bytes_original={bytes}")
            }
            Err(error) => format!(
                "WARN [TICK-TAPE] error al abrir la cinta tipo={:?} causa_tgb={:?}",
                error.kind(),
                tick_tape::tgb::fallo_de(&error)
            ),
        },
    });
    lineas
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ENTORNO v2 (D128): el `.env` YA NO se exporta entero al proceso. `--verificar-entorno
    // <perfil>` hace la verificacion previa (sin red, sin estado, sin ordenes) e imprime la
    // tabla completa sin valores; si no, se evalua proceso + `.env` en memoria contra la
    // lista blanca del perfil y solo lo blanqueado se publica al proceso despues de sellar.
    let args_arranque: Vec<String> = std::env::args().skip(1).collect();
    if let Some(codigo) = quantum_engine::arranque_entorno::verificacion_previa(&args_arranque) {
        std::process::exit(codigo);
    }
    quantum_arena::freno_binance::iniciar();
    // Guarda los resultados hasta que el log este conectado.
    let diagnostico_local = {
        let raiz = std::env::var_os("TG_DIAG_CACHE_COLUMNAS_RAIZ").filter(|ruta| !ruta.is_empty());
        let pares = std::env::var("TG_DIAG_CACHE_COLUMNAS_PARES").ok();
        let cinta = std::env::var_os("TG_DIAG_TICK_TAPE").filter(|ruta| !ruta.is_empty());
        let tope = std::env::var("TG_DIAG_TICK_TAPE_MAX_BYTES").ok();
        diagnosticar_datos_locales(
            raiz.as_deref().map(std::path::Path::new),
            pares.as_deref(),
            cinta.as_deref().map(std::path::Path::new),
            tope.as_deref(),
        )
    };
    let evaluacion_entorno = quantum_engine::arranque_entorno::evaluar_proceso();

    // DEMO-A (contrato de arranque, especificacion Demo §A.2): perfil explicito, USE_TESTNET
    // con lectura tolerante (D138), al menos una pareja de llaves de la familia del perfil y feed canonico, validados AQUI,
    // antes del logger, de cualquier cliente, socket, OMS, puente, feed o pre-flight hedge. Un
    // rechazo es UNA linea en stderr (campo y motivo, nunca valores) y codigo 2, sin transporte.
    // ENTORNO v2: si rechaza, ademas se imprime la tabla entera (todos los conflictos, no solo
    // el primero), nunca con valores.
    let contexto_arranque = match &evaluacion_entorno.resultado {
        Ok(ctx) => ctx.clone(),
        Err(rechazo) => {
            eprintln!("{}", rechazo.linea());
            eprintln!("{}", evaluacion_entorno.tabla());
            std::process::exit(quantum_engine::arranque_entorno::CODIGO_RECHAZO);
        }
    };
    let saldo_papel = evaluacion_entorno.saldo_papel.clone();
    let cuenta_papel = match contexto_arranque.cuenta_papel(|_| saldo_papel) {
        Ok(cuenta) => cuenta,
        Err(motivo) => {
            eprintln!(
                "{} {motivo}",
                quantum_engine::arranque_entorno::PREFIJO_RECHAZO
            );
            std::process::exit(quantum_engine::arranque_entorno::CODIGO_RECHAZO);
        }
    };
    let privada = cuenta_papel.is_none();
    // Lo que el `.env` trae y NO esta en la lista blanca del perfil se ignora: una linea de
    // registro por nombre, nunca el valor.
    for nombre in &evaluacion_entorno.ignoradas {
        // El literal del estado de tabla (`ESTADO_IGNORADA`) es la misma raiz del
        // mensaje: codigo, filtro y pruebas no divergen.
        eprintln!(
            "INFO {}_POR_PERFIL nombre={nombre}",
            quantum_engine::arranque_entorno::ESTADO_IGNORADA
        );
    }
    quantum_engine::arranque_entorno::sellar(contexto_arranque.clone());
    execution_engine::reparto::inicializar()?;
    if execution_engine::reparto::activo() && !contexto_arranque.testnet() {
        return Err("El reparto de símbolos sólo está habilitado en Testnet".into());
    }
    if contexto_arranque.testnet()
        && !execution_engine::reparto::activo()
        && quantum_engine::cartera_viva::hay_cartera_en_marcha(&std::env::temp_dir())
    {
        return Err("Hay una cartera en marcha en este equipo: se para, o se reparten las monedas con TG_MONEDAS_BOT".into());
    }
    let (fase_cartera, linea_fase_cartera) = FaseCartera::de_arranque(
        std::env::var_os("CARTERA_FASE")
            .as_deref()
            .filter(|_| privada),
        contexto_arranque.testnet(),
    );
    // Publica al proceso SOLO los nombres blanqueados del `.env` que el proceso no trae ya
    // (el proceso manda: dotenv nunca lo pisa, y aqui tampoco).
    for (k, v) in evaluacion_entorno.exportaciones() {
        if std::env::var_os(&k).is_none() {
            std::env::set_var(&k, v);
        }
    }
    // D138: un flag booleano que ya trae el proceso se reescribe con su literal unico (mismo
    // valor de verdad): los lectores del motor solo entienden "true"/"false".
    for nombre in
        std::iter::once("USE_TESTNET").chain(quantum_engine::arranque_entorno::FLAGS_AUXILIARES)
    {
        if let Some(v) = std::env::var_os(nombre) {
            if let Ok(b) =
                quantum_engine::arranque_entorno::booleano_tolerante(&v.to_string_lossy())
            {
                std::env::set_var(nombre, if b { "true" } else { "false" });
            }
        }
    }

    // LG-11 (Línea G): `telemetry_log!` encola en vez de imprimir en el hilo
    // del bucle vivo (≈8,5 MB de cola; el consumidor duerme si está vacía).
    // CL-144: con TG_LOG_FILE el log del motor rota y se comprime solo
    // (TG_LOG_MAX_MB, TG_LOG_KEEP); sin ella, stdout como antes.
    match telemetry_server::macros::Rotacion::desde_entorno() {
        Some(rot) => telemetry_server::macros::init_telemetry_logger_rotativo(16_384, rot),
        None => telemetry_server::macros::init_telemetry_logger_con_capacidad(16_384),
    };

    // CERT-M4-H02 — SHUTDOWN GRACEFUL: Registrar un atexit handler que
    // mata el trainer hijo. En Windows, Ctrl+C pasa por el console handler
    // del OS que termina el proceso — este thread daemon detecta que el
    // padre está saliendo (cerrando) y limpia antes de morir.
    std::thread::Builder::new()
        .name("shutdown-cleanup".into())
        .spawn(|| {
            // Dormir indefinidamente: este thread muere cuando el proceso
            // termina (panic=abort o Ctrl+C). El trainer hijo se limpia
            // porque el supervisor thread lo espera (M4-H01) y al morir
            // el padre, Windows termina los hijos del JobObject.
            loop {
                std::thread::sleep(std::time::Duration::from_secs(3600));
            }
        })
        .ok();

    // os_guardian init happens inside init_guardian or similar, we just use the module's time_critical if needed
    // FASE 12 / RET-51b (CL-160, censo C-F7b, F155): `telemetry!` y
    // `telemetry_err!` escriben en la cola del log, en el hilo que los emite,
    // como `telemetry_log!`. Antes iban a una segunda cola (33 MiB) que un
    // hilo sondeaba cada ≈1 ms cuando estaba vacía y pasaba a ésta: el
    // apagado no la vaciaba y sus líneas podían salir después de otras
    // posteriores. cf6_logs_acotados fija que `main` no emite `telemetry!`
    // antes de este punto.
    if !telemetry_engine::conectar(telemetry_server::macros::linea_de_telemetria) {
        telemetry_server::telemetry_log!(
            "⚠️ [TELEMETRY] telemetry_engine ya tenía un destino; no se cambia"
        );
    }

    for linea in diagnostico_local {
        telemetry_engine::telemetry!("{linea}");
    }

    telemetry_engine::telemetry!("========================================================");
    telemetry_server::telemetry_log!(
        "🚀 GOD ENGINE - NATIVE RUST ORCHESTRATOR (UNIFIED SCALP/SWING)"
    );
    telemetry_server::telemetry_log!("⚡ Sub-Microsecond Execution Core initialized.");
    telemetry_server::telemetry_log!("🛡️ OS Guardian active: strict resource isolation.");
    telemetry_server::telemetry_log!("========================================================");

    // HOST-012 (INFORME DECIMOCUARTO): run_god_engine.ps1 inyecta
    // BINANCE_API_KEY="shadow" ANTES de arrancar; dotenvy NO sobreescribe
    // variables ya presentes en el proceso, así que la clave "shadow"
    // TIENE PRIORIDAD sobre el .env real. Identidad demo: si se detecta,
    // telemetría roja — jamás debe llegar a mainnet (para producción:
    // LAUNCH_PRODUCTION.bat sin ese script).
    // DEMO-A: la llave es la del contexto sellado (en Demo, BINANCE_API_KEY ya se rechazo).
    if contexto_arranque.llave() == "shadow" {
        eprintln!("\x1b[31m🔴 [HOST-012][SHADOW-KEY] BINANCE_API_KEY=='shadow' detectada tras dotenvy — CLAVE 'shadow' CON PRIORIDAD SOBRE .env (identidad demo inyectada por run_god_engine.ps1). ESTE ENTORNO NO ES PRODUCCIÓN. NUNCA usar para mainnet: usar LAUNCH_PRODUCTION.bat sin ese script.\x1b[0m");
        telemetry_server::telemetry_log!(
            "🔴 [HOST-012][SHADOW-KEY] BINANCE_API_KEY=='shadow' tiene prioridad sobre .env — entorno DEMO inyectado por run_god_engine.ps1. NUNCA usar para mainnet: usar LAUNCH_PRODUCTION.bat sin ese script."
        );
    }

    telemetry_server::telemetry_log!("\n========================================================");
    // FASE 28 + F5.2 + PUERTA HUMANA DE MAINNET (Plan Maestro 7.4), DEMO-A: el modo sale del
    // perfil sellado. `mainnet-live` exige `--force-live` una vez, `config_dir/MAINNET_ARMED` en la
    // ruta canonica y ningun STOP_TRADING.LOCK; cualquier otra combinacion ya se rechazo arriba
    // (antes caia en silencio a Demo).
    let is_demo_mode = contexto_arranque.modo_demo();
    if is_demo_mode {
        telemetry_server::telemetry_log!(
            "🧪 [ARRANQUE] perfil {}: modo Demo",
            contexto_arranque.perfil().nombre()
        );
    } else {
        telemetry_server::telemetry_log!(
            "🔴 [MODO PRODUCCION ARMADO] perfil mainnet-live con MAINNET_ARMED — fuego real AUTORIZADO por el operador."
        );
    }

    // E3 — ENTORNO DE GENOMA por modo de operación: demo y producción
    // mantienen linajes SEPARADOS (y separados del backtest). Sin esto, el
    // active.json compartido cruzaba overfits de backtest hacia dinero real.
    unsafe {
        std::env::set_var("TG_GENOME_ENV", if is_demo_mode { "demo" } else { "prod" });
    }

    let darwin_approved = Arc::new(std::sync::atomic::AtomicBool::new(false));
    // Testnet uses a live executor too. Local paper is identified only after executor construction.
    let oms_reconciled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let orchestrator = Arc::new(std::sync::RwLock::new(PhaseOrchestrator::new_with_oms(
        120,
        is_demo_mode,
        Arc::clone(&darwin_approved),
        Arc::clone(&oms_reconciled),
    )));
    // GLM-216 (bloqueante #2 del A1): en modo Producción, cargar el
    // certificado demo persistido (lo escribe la corrida demo desde el
    // agregado del income). Sin él — o con EV ≤ 0 / cierres insuficientes —
    // la puerta DemoVerify→ProductionMainnet permanece CERRADA (fail-closed):
    // nunca más transición inmediata sin métrica.
    if !is_demo_mode {
        // CICLOS-2 (pedido 20261118-0535-cicloscompletos): la puerta solo consume el recibo v2 de
        // CICLOS COMPLETOS, con version, ambito Testnet, estado y revocacion validos. El legado por
        // filas (`evidencia_demo.json`) ya no autoriza: solo se anota como diagnostico.
        let ruta_legado = quantum_arena::paths::env_data_path_for(true, "evidencia_demo.json");
        if std::path::Path::new(&ruta_legado).exists() {
            telemetry_server::telemetry_log!(
                "📋 [ORCHESTRATOR] certificado legado por filas presente ({}): solo diagnostico, no autoriza Producción",
                ruta_legado
            );
        }
        let ruta = quantum_arena::paths::env_data_path_for(
            true,
            quantum_engine::ciclos_completos::ARCHIVO_CERTIFICADO_V2,
        );
        match quantum_engine::ciclos_completos::cargar_evidencia_ciclos_v2(
            std::path::Path::new(&ruta),
            quantum_engine::ciclos_completos::AmbitoEsperado::del_arranque().as_ref(),
        ) {
            Ok(ev) => {
                telemetry_server::telemetry_log!(
                    "📋 [ORCHESTRATOR] certificado de ciclos v2 cargado: {} ciclos completos, EV neto {:+.6} USDT/ciclo (mínimo {} ciclos y EV > 0 para Producción)",
                    ev.cierres,
                    ev.ev_neto_por_trade,
                    god_engine_core::orchestrator::MIN_CIERRES_PARA_PROD
                );
                orchestrator
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .set_evidencia_demo(Some(ev));
            }
            Err(motivo) => {
                telemetry_server::telemetry_log!(
                    "🔒 [ORCHESTRATOR] SIN certificado de ciclos v2 ({}: {:?}): la puerta a Producción permanecerá cerrada — correr Demo primero",
                    ruta,
                    motivo
                );
            }
        }
    }

    if is_demo_mode {
        telemetry_server::telemetry_log!(
            "🔥 [MODO WARMUP/DEMO ACTIVO] El sistema inicia en Paper Trading para simulación."
        );
    } else {
        telemetry_server::telemetry_log!(
            "🔴 [MODO PRODUCCION ACTIVO] El sistema inicia en MAINNET con fuego real."
        );
    }

    // FASE 38: Gestión de Memoria Estricta para Host de 16GB (Cero Swapping)
    // Asignamos 6144 MB (6GB) como límite de JobObject y VirtualLock.
    // Esto garantiza 10GB libres para Windows, erradicando por completo el Page Swap.
    // (Movido a la inicialización de arena_real)

    // ==========================================
    // FASE 1 Y 2 (BOOTLOADER CUÁNTICO INTEGRADO)
    // ==========================================
    let (_ntp_offset_ms, symbols) = god_engine_core::bootloader::SystemDiagnostics::execute_phase_1_and_2(false).await.unwrap_or_else(|e| {
        panic!("⚠️ [CRITICAL] Fallo en la Secuencia de Lanzamiento: {}. El sistema no puede operar a ciegas sin datos de red o símbolos. Abortando.", e);
    });

    // B3.38 — IDENTIDAD coin_id↔símbolo. El registry arranca VACÍO
    // (get_default_specs = []) y nada lo poblaba con la lista del
    // bootloader: el primer update_registry en correr era el del daemon
    // (pool de momentum del escáner), cuyo ORDEN no tiene nada que ver con
    // `symbols_clone`/`symbol_to_id` del handler. Resultado medido en vivo
    // (v41-v46): el slot 2 streameaba bnbusdt pero el core creía que era
    // el 3er símbolo del pool — coin_model_key equivocado ⇒ forest jamás
    // encontrado ⇒ ml_prob clavado en 0.5000 y el gate B3.25 vetando TODO
    // con modelos sanos (el NN BTC-only y el lead-lag BTC/ETH también
    // leían identidades falsas). v40 funcionó por ALINEACIÓN LUCKY del
    // pool con la lista del bootloader. FIX: registrar la lista del
    // bootloader COMO LAS PRIMERAS ENTRADAS del registry, EN ORDEN — el
    // merge append-only (FIX #905) del daemon respeta esas posiciones.
    let boot_specs: Vec<quantum_arena::symbol_registry::SymbolSpec> = symbols
        .iter()
        .map(|s| quantum_arena::symbol_registry::get_official_binance_spec(&s.to_uppercase()))
        .collect();
    // DEMO_TEL (T1): antes de que `update_registry` consuma el vector.
    // T2: la fuente es la semilla local `get_official_binance_spec` (tabla del
    // registro), no `exchangeInfo`: `exchange_info=N/D` hasta que haya esa lectura.
    for spec in &boot_specs {
        telemetry_server::telemetry_log!(
            "DEMO_TEL event=SYMBOL_SPEC symbol={} min_notional={:.4} tick_size={:.8} step_size={:.8} fuente=SEMILLA_LOCAL exchange_info=N/D",
            spec.symbol, spec.min_notional, spec.tick_size, spec.step_size
        );
    }
    quantum_arena::symbol_registry::update_registry(boot_specs);
    telemetry_server::telemetry_log!(
        "🧬 [B3.38] Identidad registrada: {} símbolos del bootloader en orden de slot (core≡handler)",
        symbols.len()
    );

    let (telemetry_tx, _) = tokio::sync::broadcast::channel(100);

    // let dashboard_tx = telemetry_tx.clone(); // Removed unused variable
    // [FASE 23] Deprecated old dashboard in favor of zero-copy telemetry_server
    /*
    tokio::spawn(async move {
        if let Err(e) = quantum_engine::dashboard::start_server(dashboard_tx).await {
            telemetry_server::telemetry_log!("❌ [DASHBOARD] Failed to start server: {}", e);
        }
    });
    */

    // I-1b (Línea I): los streams del feed y sus URLs salen de
    // `data_ingest::rutas_feed` (fuente única): por símbolo `@trade` y
    // `@depth5` (categoría pública) y `@kline_1m` (mercado), más
    // `!forceOrder@arr` (mercado). Notas históricas de esa lista:
    // Flujo pesado para TODO el universo dinámico (30 activos), permitiendo paralelismo masivo
    // D-705 (DÉCIMA OLA · auditoría integral): EL RELOJ DE CALIBRACIÓN ES EL
    // MISMO EN CALENTAMIENTO, VALIDACIÓN Y VIVO.
    //
    // La vela cerrada es, por diseño del núcleo, el reloj que evalúa las
    // predicciones del ensamble contra la dirección realizada del bar
    // (`update_with_outcome`, F4.7) y el que mueve las EMAs de kline del
    // escudo macro. El calentamiento las llena con velas de 1 MINUTO
    // (bootloader: `interval=1m`) y el forense marca frontera de vela cada
    // minuto, pero en vivo se suscribía `@kline_1h`: 24 muestras diarias por
    // símbolo, con los pesos del ensamble en su valor inicial [0,5; 0,5]
    // durante la primera hora de cada arranque —y los arranques son
    // frecuentes—. Desde B3.18 ese ensamble decide TODAS las entradas, así
    // que su calibración no puede ir 60 veces más lenta que la decisión, ni
    // el motor vivo puede alimentar con velas horarias unas EMAs calentadas
    // con velas de un minuto.
    // P-4 (PREDICTORES): stream de LIQUIDACIONES de todo el mercado. Cada
    // forceOrder conserva símbolo y reloj; alimenta snapshots locales del core.
    // La semivida actual es una configuración heredada, no calibración genómica.
    // LG-28 (auditoría de panics del camino vivo): un BEST_WS_ENDPOINT que no
    // forma una URL válida abortaba el proceso en el hilo del WS
    // (`Url::parse(..).expect`). Se valida aquí y, si no sirve, se ignora y
    // decide la selección por latencia. Sólo un host (con puerto opcional):
    // vacío, con esquema, ruta, consulta o credenciales no es un host.
    // DEMO-A (A5): el host del feed es el canonico del perfil sellado (`BEST_WS_ENDPOINT`, si
    // vino, ya se valido contra ese mismo literal antes de nada). Ya no hay seleccion por
    // latencia ni un host elegido por sintaxis: CL-54 (solo USDⓈ-M) queda cumplido por
    // construccion. La publicacion final de `DYNAMIC_UNIVERSE`, config y URLs WS ocurre tras
    // el warmup para excluir simbolos no listados o estancados (>10 min) en Testnet.
    let (tx_events, rx_events) = crossbeam_channel::bounded::<data_ingest::cola_ws::MensajeWs>(
        data_ingest::cola_ws::CAPACIDAD_COLA_WS,
    );
    let rx_events_dropper = rx_events.clone();
    // CERT-M4-H02 — SHUTDOWN GRACEFUL: ^C #1 despierta el event loop con un
    // centinela para que drene ordenado (flatten-all + persistir estado);
    // ^C #2 fuerza la salida. Antes: un Ctrl+C con posiciones abiertas
    // mataba el proceso y la posición quedaba huérfana hasta la
    // reconciliación del siguiente arranque.
    let shutdown_requested = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let flag = Arc::clone(&shutdown_requested);
        let wake = tx_events.clone();
        tokio::spawn(async move {
            loop {
                if tokio::signal::ctrl_c().await.is_ok() {
                    if flag.swap(true, std::sync::atomic::Ordering::SeqCst) {
                        telemetry_server::telemetry_log!(
                            "🛑 [SHUTDOWN] Segundo ^C — salida forzada."
                        );
                        // PARCHE r1: mejor esfuerzo de drenado de los
                        // escritores de fondo antes de la salida forzada; los
                        // drenados son acotados y no cuelgan la salida.
                        let _ = drenar_diario_de_posicion();
                        let _ = metacortex_engine::immune_system::drenar_traumas();
                        let _ = execution_engine::trade_accounting::drenar_diario_de_fills();
                        // DINERO-EXACTO r1b (D1): drena lo encolado del registro exacto de fills.
                        let _ = execution_engine::fuente_fills::drenar(
                            execution_engine::fuente_fills::TOPE_DRENE,
                        );
                        telemetry_server::macros::vaciar_telemetria(); // LG-11
                        std::process::exit(130);
                    }
                    telemetry_server::telemetry_log!(
                        "🛑 [SHUTDOWN] ^C recibido — drenando posiciones y estado..."
                    );
                    // despierta el event loop
                    let _ =
                        wake.try_send(data_ingest::cola_ws::MensajeWs::recibido_ahora(vec![0xFF]));
                }
            }
        });
    }
    // CERT-M1-H01: contador de eventos descartados por backpressure —
    // antes los ticks se perdían silenciosamente sin evidencia forense.
    // CL-52: la cola cuenta TODO descarte (antes sólo los de la ruta del
    // centinela) y recuerda si se llevó un centinela de reconexión.
    let estado_cola = Arc::new(data_ingest::cola_ws::EstadoCola::new());
    // I-2c (Línea I): una línea por minuto con la contrapresión del periodo
    // (descartes, profundidad de la cola y espera local máxima), por la cola
    // de telemetría. Antes sólo se imprimía el total por stdout y sólo con
    // la cola ya llena: el atraso que la precede no se veía.
    {
        let estado_cola = Arc::clone(&estado_cola);
        let rx_profundidad = rx_events.clone();
        let lanzado = std::thread::Builder::new().name("ws-backpressure-monitor".into()).spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
                let descartes = estado_cola.tomar_descartes_del_periodo();
                let espera_max = estado_cola.tomar_espera_max();
                let profundidad = rx_profundidad.len();
                let etiqueta = if descartes > 0 { "BACKPRESSURE" } else { "COLA-WS" };
                telemetry_server::telemetry_log!(
                    "📥 [{}] 60 s: descartes={} (total {}) profundidad={}/{} espera_local_max={} ms",
                    etiqueta,
                    descartes,
                    estado_cola.descartados(),
                    profundidad,
                    data_ingest::cola_ws::CAPACIDAD_COLA_WS,
                    espera_max
                );
            }
        });
        if let Err(e) = lanzado {
            telemetry_server::telemetry_log!(
                "⚠️ [COLA-WS] monitor de contrapresión no lanzado: {}",
                e
            );
        }
    }

    // FASE 3A: FETCH CLAVES Y CONEXIÓN API REST PARA CHEQUEO DE COMISIONES Y CAPITAL ANTES DEL WARMUP Y ENTRENAMIENTO
    // DEMO-A (A3): las llaves salen SOLO del contexto sellado: una pareja completa de la familia
    // del perfil (papel: ninguna). La otra familia queda vacia: el relevo no puede cambiar de
    // venue ni de cuenta. Sin auto-mapeo entre nombres ni aviso de «ambas familias».
    let (testnet_key, testnet_secret, mainnet_key, mainnet_secret) = if contexto_arranque.testnet()
    {
        (
            contexto_arranque.llave().to_string(),
            contexto_arranque.secreto().to_string(),
            String::new(),
            String::new(),
        )
    } else {
        (
            String::new(),
            String::new(),
            contexto_arranque.llave().to_string(),
            contexto_arranque.secreto().to_string(),
        )
    };

    let is_env_testnet = contexto_arranque.testnet();
    let (active_key, active_secret, is_testnet) = if is_env_testnet {
        telemetry_server::telemetry_log!(
            "🌐 [ENV DETECTED] Using BINANCE TESTNET for API connections."
        );
        (testnet_key.clone(), testnet_secret.clone(), true)
    } else {
        telemetry_server::telemetry_log!(
            "🌐 [ENV DETECTED] Using BINANCE MAINNET for API connections."
        );
        (mainnet_key.clone(), mainnet_secret.clone(), false)
    };

    // CAPITAL-UNICO V4I (INV-D): identidad de la cuenta de arranque (sin el secreto).
    let cuenta_de_arranque = identidad_de_cuenta(is_testnet, &active_key);
    // DEMO-A (A7): sin respaldo a `Client::new()` ni cabecera vacia: un cliente que no se puede
    // construir con lo sellado es un rechazo del arranque (antes del primer transporte).
    let mut order_executor = match execution_engine::executor::OrderExecutor::try_new(
        active_key,
        active_secret,
        is_testnet,
    ) {
        Ok(ejecutor) => ejecutor,
        Err(fallo) => {
            let campo = match fallo {
                execution_engine::client::FalloConstruccionCliente::ClienteHttp => "cliente_http",
                execution_engine::client::FalloConstruccionCliente::CabeceraLlave => {
                    "cabecera_llave"
                }
            };
            telemetry_server::macros::vaciar_telemetria();
            eprintln!(
                "{} campo={} motivo=INVALIDO perfil={}",
                quantum_engine::arranque_entorno::PREFIJO_RECHAZO,
                campo,
                contexto_arranque.perfil().nombre()
            );
            std::process::exit(quantum_engine::arranque_entorno::CODIGO_RECHAZO);
        }
    };
    // D-700 (DÉCIMA OLA · auditoría integral): LA PUERTA HUMANA GOBIERNA EL
    // FUEGO REAL DESDE EL PRIMER EJECUTOR.
    //
    // `is_paper_trading` nace en `false` (executor.rs), y aquí la única línea que
    // lo tocaba era `if is_env_testnet { set_paper_trading(false) }`, que no hace
    // nada porque ya vale false. Resultado: arrancar SIN `--force-live`, o con él
    // pero sin `config_dir/MAINNET_ARMED`, imprimía «MODO DEMO» y sin embargo el
    // ejecutor inicial disparaba contra la cuenta REAL con las claves de mainnet
    // —`ensure_hedge_mode` cambia el modo de posición de la cuenta, y las rutas de
    // restauración y protección colocan órdenes— hasta la transición de fase.
    //
    // El discriminador correcto no es el entorno (testnet o mainnet), que es
    // ortogonal, sino la MISMA puerta de capital que decide `is_demo_mode`: en
    // testnet se opera nativamente contra su API; en mainnet sin armado humano,
    // papel local.
    // DEMO-A: el papel es del perfil (`paper-testnet` y `paper-mainnet`), no una deduccion.
    order_executor.set_paper_trading(contexto_arranque.papel());
    if contexto_arranque.papel() {
        telemetry_server::telemetry_log!(
            "🧻 [PUERTA MAINNET] Ejecutor en PAPEL local (perfil {}): no sale ninguna orden a ninguna cuenta.",
            contexto_arranque.perfil().nombre()
        );
    }
    // DEMO-A: recibo sellado del arranque (sin valores de credenciales).
    telemetry_server::telemetry_log!(
        "{} cuenta={:016x}",
        contexto_arranque.recibo(),
        cuenta_de_arranque
    );
    // De varias mejoras no queda otro rastro: sólo hablan cuando actúan.
    telemetry_server::telemetry_log!(
        "🎛️ [INTERRUPTORES] {}",
        interruptores(|n| std::env::var(n).ok())
    );
    let exec = Arc::new(arc_swap::ArcSwap::from_pointee(order_executor));
    let oms_session = Arc::new(quantum_engine::host_oms::OmsSession::new(
        Arc::clone(&exec),
        Arc::clone(&oms_reconciled),
    ));
    if let Some(ruta) = std::env::var_os("TG_DIRECCION_SEIS").filter(|r| !r.is_empty()) {
        if let Err(e) = oms_session.seguir_direccion_seis(ruta.into()) {
            telemetry_engine::telemetry_err!("[SEIS] sin lector de dirección: {e}");
        }
    }
    // DEMO-B (perdida diaria, especificacion Demo §B): solo en `demo-testnet`. Estado por cuenta
    // (venue Testnet + identidad de la cuenta) y dia UTC, recuperado al arrancar (mismo dia: misma
    // base y latch). La guarda veta aperturas en la entrada del OMS y en la frontera del POST.
    let guarda_por_unidad: Option<Arc<quantum_engine::host_oms::GuardaDiariaHost>> =
        if fase_cartera == FaseCartera::F2 {
            let raiz = quantum_arena::paths::data_root();
            let ruta = ruta_diaria_f2(cuenta_de_arranque, Path::new("data"), Path::new(&raiz))?;
            Some(Arc::new(
                quantum_engine::host_oms::GuardaDiariaHost::recuperar_cartera(
                    cuenta_de_arranque,
                    ruta,
                    quantum_engine::host_oms::reloj_utc_ms,
                ),
            ))
        } else if contexto_arranque.es_demo_testnet() {
            let ruta = std::path::PathBuf::from(quantum_arena::paths::env_data_path_for(
                true,
                &format!("perdida_diaria_{:016x}.txt", cuenta_de_arranque),
            ));
            Some(Arc::new(
                quantum_engine::host_oms::GuardaDiariaHost::recuperar(
                    cuenta_de_arranque,
                    ruta,
                    quantum_engine::host_oms::reloj_utc_ms,
                ),
            ))
        } else {
            None
        };
    let guarda_diaria = guarda_por_unidad.inspect(|g| {
        let _ = oms_session.vincular_guarda_diaria(Arc::clone(g));
        // CORR-B2: la persistencia diaria corre en su propio hilo: el inmune no espera al disco.
        let persistidor = g.iniciar_persistidor(Box::new(|linea: String| {
            telemetry_server::telemetry_log!("🛡️ [DIA-UTC] {}", linea);
        }));
        telemetry_server::telemetry_log!(
            "🛡️ [DIA-UTC] persistidor diario lanzado: {}",
            persistidor
        );
        telemetry_server::telemetry_log!(
            "🛡️ [DIA-UTC] guarda de perdida diaria activa (estado de hoy recuperado: {})",
            g.estado().is_some()
        );
    });

    // CAPITAL-UNICO V3 (P1.4, opción A pura): el espacio del pico es venue +
    // cuenta (huella de la clave API) + definición. Ningún pico ajeno se adopta.
    let espacio_pico = {
        let clave = exec.load().client().api_key.load();
        risk_engine::drawdown::espacio_pico(
            is_testnet,
            &risk_engine::drawdown::huella_cuenta(clave.as_bytes()),
        )
    };
    risk_engine::drawdown::fijar_espacio_pico(&espacio_pico);
    telemetry_server::telemetry_log!("🛡️ [IMMUNE] espacio del pico: {}", espacio_pico);
    // CARTERA-3a (F1 sombra): la cartera de la lectura REST de arranque sale
    // del bucle del capital por su propia variable; la tupla del capital queda
    // como antes (contrato capital_v4f_qra_aceptacion, p1a).
    let cuenta_cartera_arranque;

    // CAPITAL-UNICO V2 (decisión 1 del coordinador; P1.1 y P1.4 de Codex QRA):
    // un solo puente de la cuenta por proceso, compartido con el user-data
    // stream. SALDO (walletBalance de USDT) siembra el arena y el tamaño;
    // EQUITY (saldo + PnL no realizado de las posiciones con margen en USDT)
    // es la observación del freno. V3: cada componente con su marca; el cero
    // explícito de 3a llega al puente (plano de seguridad) aunque el arranque
    // lo rechace como capital con que operar.
    // CAPITAL-UNICO V4E (P1-c): la era 1 queda ligada a la sesión OMS vigente.
    let puente_cuenta = Arc::new(execution_engine::puente_cuenta::PuenteCuenta::con_sesion(
        oms_session.snapshot_token().generation(),
    ));
    let enlace_control_f1 = if privada && is_testnet && fase_cartera == FaseCartera::F1 {
        cartera_f1_control::iniciar(&puente_cuenta)
    } else {
        None
    };
    // CAPITAL-UNICO V4F (P1-c): testigo de la sesión OMS. Toda escritura del
    // puente lo comprueba bajo el mutex del puente, en el mismo paso: tras un
    // relevo del OMS nada de la sesión anterior escribe saldo, equity ni espejo.
    {
        let oms_testigo = Arc::clone(&oms_session);
        puente_cuenta.vincular_testigo_de_sesion(move || oms_testigo.snapshot_token().generation());
    }
    // V4E (P1-a, dictamen de Codex QRA sobre V4D): sin socket privado desde que
    // nace la era, antes del GET y del streamer (no solo desde el primer poll de
    // `start`). La REST de arranque llega al freno; las entradas esperan al
    // primer handshake y a una REST posterior. Los cierres no lo leen.
    if let Err(e) = puente_cuenta.sin_socket(puente_cuenta.era()) {
        telemetry_server::telemetry_log!(
            "🔌 [CAPITAL] arranque sin socket ignorado por el puente: {}",
            e
        );
    }
    // CAPITAL-UNICO V3 (P1.4): rutas del pico de un espacio nuevo, que la
    // transición deja al inmune si cambia de verdad la cuenta o el venue.
    // CAPITAL-UNICO V4J (F8): flujos externos vistos en el ambito vigente del pico.
    let flujos_externos = Arc::new(std::sync::Mutex::new(
        risk_engine::drawdown::FlujosExternos::default(),
    ));
    let buzon_espacio_pico: Arc<std::sync::Mutex<Option<risk_engine::drawdown::RutasPico>>> =
        Arc::new(std::sync::Mutex::new(None));
    let mut catalogo_arranque_f2 = None;
    if fase_cartera == FaseCartera::F2 {
        puente_cuenta.activar_uso_cartera();
    }
    let mut inicio_caja;
    let (initial_capital, initial_equity) = loop {
        // V4E (P1-c): ejecutor y sesión del mismo testigo del OMS.
        let token_arranque = oms_session.snapshot_token();
        inicio_caja = token_arranque.executor().get_synced_timestamp();
        if let Some(cuenta) = cuenta_papel {
            cuenta_cartera_arranque = None;
            break (cuenta.saldo, cuenta.saldo);
        }
        let ticket = puente_cuenta.ticket();
        if fase_cartera == FaseCartera::F2 {
            let executor = token_arranque.executor();
            let ticket_uso = puente_cuenta.ticket_uso_cartera(|| executor.get_synced_timestamp());
            let semilla = async {
                let cuenta = executor
                    .fetch_account_uso_cartera()
                    .await
                    .map_err(|e| e.to_string())?;
                let recepcion_ms = executor.get_synced_timestamp();
                let mut catalogo = catalogo_cartera_del_host();
                match executor.obtener_asset_index().await {
                    Ok(filas) => {
                        for fila in filas {
                            catalogo.insertar(fila);
                        }
                    }
                    Err(e) => telemetry_server::telemetry_log!(
                        "[CARTERA] indice de arranque no acreditado: {}",
                        e.chars().take(160).collect::<String>()
                    ),
                }
                let capital = puente_cuenta.aceptar_semilla_uso_cartera(
                    ticket_uso,
                    token_arranque.generation(),
                    &cuenta,
                    recepcion_ms,
                    &catalogo,
                )?;
                Ok::<_, String>((cuenta.cuenta, catalogo, capital))
            }
            .await;
            match semilla {
                Ok((cuenta, catalogo, capital)) => {
                    telemetry_server::telemetry_log!(
                        "[CARTERA] saldo_operable_arranque={:.8} equity={:.8} (USDT-eq)",
                        capital.saldo_bruto,
                        capital.equity
                    );
                    cuenta_cartera_arranque = Some(cuenta);
                    catalogo_arranque_f2 = Some(catalogo);
                    break (capital.saldo_bruto, capital.equity);
                }
                Err(e) => {
                    telemetry_server::telemetry_log!(
                        "[CARTERA] arranque pendiente: {}",
                        e.chars().take(220).collect::<String>()
                    );
                    tokio::time::sleep(execution_engine::resincronizar_cuenta::Pausa::PRIMER_FALLO)
                        .await;
                    continue;
                }
            }
        }
        // CARTERA-3a (F1 sombra): UNA petición; la misma respuesta alimenta la
        // lectura operativa y la cartera completa (`parse_account_cartera`).
        let lectura_cartera = token_arranque
            .executor()
            .fetch_account_cartera_completa()
            .await;
        let cartera_cuenta = lectura_cartera.as_ref().ok().and_then(|(_, c)| c.clone());
        let lectura = lectura_cartera.and_then(|(l, _)| {
            let obs = puente_cuenta
                .observar_rest_de_sesion(ticket, token_arranque.generation(), &l)
                .map_err(|e| format!("ACCOUNT_EVIDENCE_INVALID: {e}"));
            // DEMO_TEL T3 (T3-1): la revisión REST que el puente aceptó, al log (sólo registro).
            if let Ok(aceptada) = &obs {
                quantum_engine::demo_tel::capital_rest_aceptado(&ticket, &l, aceptada);
            }
            match l.rechazo_arranque {
                Some(rechazo) => Err(rechazo),
                None => obs,
            }
        });
        match lectura {
            Ok(obs) => {
                let bal = obs.saldo;
                telemetry_server::telemetry_log!(
                    "🌍 [OMNI-AWARENESS] API Real Balance Extracted: ${:.4}",
                    bal
                );
                telemetry_server::telemetry_log!(
                    "🧮 [CAPITAL] saldo USDT ${:.4} (arena y tamaño) · equity ${:.4} (saldo + PnL no realizado USDT, freno)",
                    obs.saldo,
                    obs.equity
                );
                // CAPITAL-UNICO: saldo fuera de USDT o modo multi-activo, dicho
                // en el arranque en vez de resolverlo en silencio.
                let aviso = execution_engine::execution_evidence::tomar_aviso_capital();
                if let Some(aviso) = &aviso {
                    telemetry_server::telemetry_log!("⚠️ [CAPITAL] {}", aviso);
                }
                cuenta_cartera_arranque = cartera_cuenta;
                break (bal, obs.equity);
            }
            Err(e) => {
                telemetry_server::telemetry_log!("⚠️ [CRITICAL] Failed to fetch balance from API (Testnet/Mainnet): {}. Retrying in 5s to enforce 100% Reality Parity...", e);
                tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
            }
        }
    };
    // Saldo de partida + resultado + financiación − comisiones + ingresos − retiradas = saldo.
    if privada {
        let congela = std::env::var("TG_CONGELAR_DESCUADRE").as_deref() == Ok("1");
        oms_session.vincular_capital(&puente_cuenta, inicio_caja, congela);
    }

    // CARTERA-3a (F1 sombra): catálogo vivo del host, lectura REST de
    // arranque y líneas `[CARTERA]` junto a `[CAPITAL]`. Nada de esto
    // decide: el mando sigue siendo USDT_F1 y el plano USDT/EMBUDO/CAPITAL
    // intacto. (E) 1 (diseno_cartera.txt:267): cada línea nueva < 260 B.
    // La ventana WS toma el suelo de T_ws (50 ms, colateral_index.rs:39):
    // T_inmune (PERIODO_CICLO_INMUNE_MS = 5000 ms) domina el max() de la
    // ventana en cualquier caso realista, así que el catálogo no depende
    // del genoma en este punto del arranque.
    let catalogo_cartera = Arc::new(std::sync::Mutex::new(
        catalogo_arranque_f2.unwrap_or_else(catalogo_cartera_del_host),
    ));
    let mercado_control_f1 = enlace_control_f1.as_ref().map(|canal| {
        catalogo_cartera
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .habilitar_control_f1();
        (Arc::clone(canal), Arc::clone(&catalogo_cartera))
    });
    if let Some(linea) = linea_fase_cartera {
        telemetry_server::telemetry_log!("{}", linea);
    }
    let freno_cartera = (fase_cartera == FaseCartera::F2).then(|| {
        Arc::new(FrenoCartera::nuevo(
            &puente_cuenta,
            Arc::clone(&catalogo_cartera),
        ))
    });
    if let Some(freno) = &freno_cartera {
        let _ = oms_session.vincular_freno_cartera(Arc::clone(freno));
        let oms_cierre = Arc::clone(&oms_session);
        puente_cuenta.vincular_testigo_cierre_v5(move || oms_cierre.intentar_generacion());
    }
    // totalMarginBalance de la ultima lectura REST de cuenta; lo usa la
    // línea `[CARTERA] 60 s` para `div_srv` (N/D si no hay lectura).
    let srv_margin_cartera: Arc<std::sync::Mutex<Option<f64>>> = Arc::new(std::sync::Mutex::new(
        cuenta_cartera_arranque
            .as_ref()
            .and_then(|c| c.total_margin_balance),
    ));
    // El respaldo de arranque depende del mismo cuerpo y del FX que requiere.
    let falta_fx_arranque = fase_cartera == FaseCartera::F1
        && cuenta_cartera_arranque.as_ref().is_some_and(|cuenta| {
            let cat = catalogo_cartera.lock().unwrap_or_else(|e| e.into_inner());
            execution_engine::resincronizar_cuenta::arranque_f1_requiere_indice(cuenta, &cat)
        });
    if falta_fx_arranque {
        let token_idx = oms_session.snapshot_token();
        let exec_idx = Arc::clone(token_idx.executor());
        match exec_idx.obtener_asset_index().await {
            Ok(filas) => {
                if let Ok(mut cat) = catalogo_cartera.lock() {
                    for f in filas {
                        cat.insertar(f);
                    }
                }
            }
            Err(e) => telemetry_server::telemetry_log!(
                "⚠️ [CARTERA] arranque: GET /fapi/v1/assetIndex falló ({}); la cartera puede quedar INCOMPLETA",
                e.chars().take(160).collect::<String>()
            ),
        }
    }
    // Lectura de arranque sobre el MISMO cuerpo del GET de cuenta que ya se
    // hizo arriba (ningún GET extra): `observacion_cartera` + líneas (E) 2.
    if let Some(cuenta) = cuenta_cartera_arranque
        .as_ref()
        .filter(|_| fase_cartera == FaseCartera::F1)
    {
        puente_cuenta.observar_cartera_rest(
            &execution_engine::puente_cuenta::LecturaCartera::from(cuenta),
        );
    }
    if privada {
        let cat = catalogo_cartera.lock().unwrap_or_else(|e| e.into_inner());
        let obs_cartera = puente_cuenta.observacion_cartera(&cat);
        for linea in
            lineas_cartera_arranque(cuenta_cartera_arranque.as_ref(), obs_cartera.as_ref(), &cat)
        {
            telemetry_server::telemetry_log!("{}", mando_cartera(fase_cartera, linea));
        }
        // CARTERA-3b (F1 sombra): CARTERA_UPDATE tras las líneas [CARTERA].
        let srv_arr = *srv_margin_cartera.lock().unwrap_or_else(|e| e.into_inner());
        emitir_cartera_update_tel(&puente_cuenta, obs_cartera.as_ref(), &cat, srv_arr, "REST");
    }

    // Inject Dynamic Capital into Institutional Telemetry Projections
    audit_engine::telemetry::update_dynamic_capital(initial_capital);

    let (live_maker, live_taker) = if let Some(cuenta) = cuenta_papel {
        telemetry_server::telemetry_log!(
            "[PAPEL] saldo_usd={} maker={} taker={}",
            cuenta.saldo,
            cuenta.tarifas.0,
            cuenta.tarifas.1
        );
        cuenta.tarifas
    } else if let Some(first_sym) = symbols.first() {
        loop {
            match exec.load().fetch_commission_rate(first_sym).await {
                Ok((m, t)) => {
                    telemetry_server::telemetry_log!("🌍 [OMNI-AWARENESS] API Real VIP Fees Extracted: Maker {:.4}%, Taker {:.4}%", m * 100.0, t * 100.0);
                    // Legacy diagnostic artifact for this first symbol only. The active host
                    // obtains a complete per-symbol schedule through OmsSession::refresh;
                    // this file does not establish that a running replay consumes these rates.
                    let now_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as u64;
                    let _ = std::fs::write(
                        "data/live_fees.json",
                        format!("{{\"maker\":{m},\"taker\":{t},\"ts\":{now_ms}}}"),
                    );
                    break (m, t);
                }
                Err(e) => {
                    telemetry_server::telemetry_log!("⚠️ [CRITICAL] Failed to fetch fees from API: {}. Retrying in 5s to enforce 100% Reality Parity...", e);
                    tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
                }
            }
        }
    } else {
        panic!("⚠️ [CRITICAL] No symbols defined. Cannot extract fees.");
    };

    // F1-071: Política fail-closed de carga de genomas.
    // En producción (is_demo_mode == false), es estrictamente obligatorio contar con un
    // GenomeEnvelope activo y certificado en config_dir/genomes/prod/active.json.
    // Se prohíbe operar dinero real con genomas huérfanos o fallbacks crudos sin envelope.
    // D110 (parche r1): el ambito de arranque necesita la generacion del genoma (estrategia);
    // se captura aqui, en la misma carga que alimenta al arena.
    let (initial_genome, generacion_del_genoma) = if !is_demo_mode {
        match quantum_arena::genome_store::GenomeEnvelope::load_active() {
            Some(envelope) => {
                telemetry_server::telemetry_log!(
                    "🧬 [INIT] Verified Active Genome Envelope Loaded for 'prod': gen {} (source: {}, parent: {}) — {}",
                    envelope.generation,
                    envelope.source,
                    envelope.parent_generation,
                    envelope.promotion_reason
                );
                (envelope.genome, Some(envelope.generation))
            }
            None => {
                telemetry_server::telemetry_log!(
                    "🛑 [FATAL] MODO PRODUCCION FAIL-CLOSED: No existe GenomeEnvelope activo para el entorno 'prod'. Se prohíbe operar con capital real sin linaje certificado en config_dir/genomes/prod/active.json."
                );
                eprintln!("🛑 [FATAL] Producción fail-closed: config_dir/genomes/prod/active.json no encontrado o inválido.");
                std::process::exit(1);
            }
        }
    } else {
        match quantum_arena::genome_store::GenomeEnvelope::load_active() {
            Some(envelope) => {
                telemetry_server::telemetry_log!(
                    "🧬 [INIT] Active Genome Envelope Loaded for 'demo': gen {} (source: {}, parent: {}) — {}",
                    envelope.generation,
                    envelope.source,
                    envelope.parent_generation,
                    envelope.promotion_reason
                );
                (envelope.genome, Some(envelope.generation))
            }
            None => {
                telemetry_server::telemetry_log!(
                    "⚠️ [INIT] No active GenomeEnvelope for 'demo'; falling back to sanitized baseline/champion."
                );
                (
                    quantum_arena::genome::SuperGenotype::load_or_baseline(live_maker, live_taker),
                    None,
                )
            }
        }
    };
    telemetry_server::telemetry_log!(
        "🧬 [INIT] Genome Initialized Successfully. DarwinDaemon is ready to evolve."
    );

    // CL-156 (G021): el calentamiento REST usa el venue del ejecutor, no el modo demo.
    let historical_klines = god_engine_core::bootloader::SystemDiagnostics::execute_phase_3_warmup(
        is_testnet, &symbols,
    )
    .await;

    let (symbols, excluidos_testnet) =
        god_engine_core::bootloader::filtrar_roster_operativo_testnet(
            is_testnet,
            &symbols,
            &historical_klines,
        );
    if !excluidos_testnet.is_empty() {
        telemetry_server::telemetry_log!(
            "🧹 [BOOT][TESTNET] {} fuera del roster operativo y sonda ({} activos): {:?}",
            excluidos_testnet.len(),
            symbols.len(),
            excluidos_testnet
        );
    }
    if symbols.is_empty() {
        telemetry_server::telemetry_log!(
            "🛑 [BOOT] Sin simbolos operativos validos tras warmup: salida fail-closed."
        );
        telemetry_server::macros::vaciar_telemetria();
        std::process::exit(1);
    }

    quantum_arena::symbols::update_dynamic_universe(symbols.clone());

    let dynamic_config_bin_path = EnvManager::data_path("dynamic_config.bin");
    let dynamic_config_json_path = EnvManager::data_path("dynamic_config.json");
    let config_bytes = std::fs::read(&dynamic_config_bin_path).unwrap_or_default();
    let mut config: TensorConfig = bincode::deserialize(&config_bytes).unwrap_or_else(|_| {
        let config_str =
            std::fs::read_to_string(&dynamic_config_json_path).unwrap_or_else(|_| "".to_string());
        serde_json::from_str(&config_str).unwrap_or_else(|_| TensorConfig {
            symbols: symbols.clone(),
            is_testnet: false, // We always use mainnet data, paper trading intercepts execution
        })
    });
    // F1-064 (Ola Ω172): sincronizar y persistir config con los simbolos autoritativos.
    if config.symbols != symbols {
        config.symbols = symbols.clone();
        if let Ok(encoded) = bincode::serialize(&config) {
            let _ = std::fs::write(&dynamic_config_bin_path, encoded);
        }
        if let Ok(json_str) = serde_json::to_string_pretty(&config) {
            let _ = std::fs::write(&dynamic_config_json_path, json_str);
        }
    }

    let initial_ws_host = contexto_arranque.host_feed().to_string();
    let urls_del_feed = match data_ingest::rutas_feed::urls_feed(&initial_ws_host, &symbols) {
        Ok(urls) => urls,
        Err(e) => {
            telemetry_server::telemetry_log!(
                "❌ [WS] Error al armar URLs del feed ({}); salida ordenada.",
                e
            );
            telemetry_server::macros::vaciar_telemetria();
            std::process::exit(1);
        }
    };
    telemetry_server::telemetry_log!(
        "🔗 [WS] Feed por categoria en {}: /public (libro/trades) y /market (velas/liq)",
        initial_ws_host
    );
    let ws_url = Arc::new(arc_swap::ArcSwap::from_pointee(urls_del_feed.publica));
    let ws_url_mercado = Arc::new(arc_swap::ArcSwap::from_pointee(urls_del_feed.mercado));

    let (tx_ws_control, rx_ws_control) = tokio::sync::mpsc::channel::<()>(1);
    {
        let ws_url_for_sm = Arc::clone(&ws_url);
        let ws_ctrl_for_sm = tx_ws_control.clone();
        tokio::spawn(async move {
            quantum_engine::symbol_manager::evolve_symbols_daemon_with_resubscribe(
                ws_url_for_sm,
                ws_ctrl_for_sm,
            )
            .await;
        });
    }

    let global_learning_rate = 0.001 * (1.0 + initial_genome.quantum_mutation_rate);
    let training_epochs = (10.0 * (1.0 + initial_genome.quantum_mutation_rate)).max(5.0) as usize;

    let entrenamiento_fase4 =
        god_engine_core::bootloader::SystemDiagnostics::execute_phase_4_training(
            &symbols,
            &historical_klines,
            global_learning_rate,
            training_epochs,
        )
        .await;
    match &entrenamiento_fase4 {
        Some(r) => {
            let skill_txt = match r.skill_brier {
                Some(s) => format!("{s:.6}"),
                None => "None".to_string(),
            };
            telemetry_server::telemetry_log!(
                "[IGNICION] fase 4: brier_oos = {:.6}, brier_referencia = {:.6}, skill_brier = {}, n_validacion = {}, n_train = {}, particion = {}, embargo = {} muestras",
                r.metrica,
                r.brier_referencia,
                skill_txt,
                r.muestras_validacion,
                r.muestras_entrenamiento,
                r.particion,
                r.embargo_muestras
            )
        }
        None => telemetry_server::telemetry_log!(
            "[IGNICION] fase 4: sin datos suficientes para entrenar; metrica None honesta"
        ),
    }

    // F1-067 (Ω173): El sniffer perpetuo a Hyperliquid DEX WS operaba como arista muerta
    // sin consumidor decisorio y generaba reconexiones espurias en runtime Tokio.
    // La telemetría de liquidaciones se deriva causalmente del feed de Binance (!forceOrder@arr).

    // FASE A-A2 (GLM-204, PLAN MAESTRO DE EVIDENCIA): la aprobación de
    // Darwin deja de ser incondicional (BLOQUEANTE #1 de la auditoría A1:
    // un training NO-OP bastaba). Ahora es FUNCIÓN de evidencia medida:
    // el contrato EvidenciaIgnicion (god-engine-core) decide, con la
    // coherencia venue/OMS (el papel local NUNCA reconcilia) y el
    // entrenamiento REAL (no-op ⇒ Rechazado). Puerta de escape explícita
    // y auditable para la corrida A3 mientras el entrenamiento real no
    // exista: TG_IGNICION_SIN_DARWIN=1 (decisión del consejo, nunca un
    // default silencioso) — se registra en el log del arranque.
    let klines_por_simbolo: u32 = historical_klines
        .values()
        .map(|v| v.len())
        .min()
        .unwrap_or(0) as u32;
    let venue_evidencia = if privada {
        god_engine_core::evidencia_ignicion::Venue::CuentaViva
    } else {
        god_engine_core::evidencia_ignicion::Venue::PapelLocal
    };
    // IGN-01: la evidencia se construye en una función reutilizable para
    // que la reevaluación tras el primer `oms_session.refresh` del arranque
    // (hilo unificado, más abajo) aplique la MISMA política: mismo
    // `aprueba_darwin`, mismo mínimo 500 y mismas métricas de fase 4, sin
    // duplicar la construcción ni tocar el bypass auditable.
    fn construir_evidencia_ignicion(
        klines: u32,
        venue: god_engine_core::evidencia_ignicion::Venue,
        entrenamiento: Option<god_engine_core::bootloader::ResultadoEntrenamientoFase4>,
        oms_ok: bool,
    ) -> god_engine_core::evidencia_ignicion::EvidenciaIgnicion {
        god_engine_core::evidencia_ignicion::EvidenciaIgnicion {
            klines_warmup_por_simbolo: klines,
            // A1 midió BOOT:255 con limit=1000; el mínimo 500 es la mitad —
            // holgura configurable del host, no un literal de aprobación.
            minimo_klines_por_simbolo: 500,
            venue,
            epochs_entrenamiento_efectivas: entrenamiento.map(|r| r.epochs_efectivas).unwrap_or(0),
            metrica_entrenamiento: entrenamiento.map(|r| r.metrica),
            oms_reconciled: oms_ok,
        }
    }
    let evidencia = construir_evidencia_ignicion(
        klines_por_simbolo,
        venue_evidencia,
        entrenamiento_fase4,
        privada && oms_reconciled.load(Ordering::Relaxed),
    );
    match evidencia.aprueba_darwin() {
        god_engine_core::evidencia_ignicion::VeredictoDarwin::Aprobado => {
            telemetry_server::telemetry_log!(
                "✅ [IGNICIÓN] Darwin APROBADO por evidencia: warmup_min={} klines/símb, venue={:?}, epochs={}",
                klines_por_simbolo,
                venue_evidencia,
                evidencia.epochs_entrenamiento_efectivas
            );
            darwin_approved.store(true, Ordering::Relaxed);
        }
        god_engine_core::evidencia_ignicion::VeredictoDarwin::Rechazado(razon) => {
            if std::env::var("TG_IGNICION_SIN_DARWIN").as_deref() == Ok("1") {
                telemetry_server::telemetry_log!(
                    "⚠️ [IGNICIÓN] Darwin RECHAZADO ({}) — habilitado SOLO por TG_IGNICION_SIN_DARWIN=1 (auditable; decisión del consejo)",
                    razon
                );
                darwin_approved.store(true, Ordering::Relaxed);
            } else {
                telemetry_server::telemetry_log!(
                    "🛑 [IGNICIÓN] Darwin RECHAZADO ({}) — el Orchestrator NO recibirá el permiso (FASE A-A2; puerta auditable TG_IGNICION_SIN_DARWIN=1 si el consejo lo decide)",
                    razon
                );
            }
        }
    }

    let mut forest_reload = god_engine_core::model_reload::ModelReloadTracker::default();
    refresh_ml_models(&mut forest_reload);

    // XLVII·C: copia para el diagnóstico de cobertura (el closure del
    // watcher no debe capturar `symbols`, usado más abajo).
    let roster_symbols = symbols.clone();
    tokio::spawn(async move {
        telemetry_server::telemetry_log!(
            "👀 [HOT-RELOAD] Watcher started. Monitoring DNA and ML Weights..."
        );
        // XLVII·C — la cobertura de modelos del roster es el cuello de
        // botella MEDIDO de la meta (BRECHA_META_2026-09-29): los símbolos
        // sin modelo promovido quedan en la sonda única de B3.25. Visible
        // en cada arranque; el watcher de abajo desbloquea en caliente a
        // los que se promuevan durante la sesión.
        {
            let cov = god_engine_core::ml_coverage::roster_coverage(
                &roster_symbols,
                std::path::Path::new("models"),
            );
            telemetry_server::telemetry_log!("{}", cov.telemetry_line());
        }
        let dynamic_config_json_path = EnvManager::data_path("dynamic_config.json");
        let mut last_config_ts = std::fs::metadata(&dynamic_config_json_path)
            .and_then(|m| m.modified())
            .ok();

        loop {
            sleep(Duration::from_secs(10)).await;

            if let Ok(meta) = std::fs::metadata(&dynamic_config_json_path) {
                if let Ok(modified) = meta.modified() {
                    if Some(modified) != last_config_ts {
                        last_config_ts = Some(modified);
                        let count = std::fs::read_to_string(&dynamic_config_json_path)
                            .ok()
                            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                            .and_then(|v| {
                                v.get("symbols")
                                    .and_then(|arr| arr.as_array().map(|a| a.len()))
                            })
                            .unwrap_or(0);
                        telemetry_server::telemetry_log!("👀 [HOT-RELOAD] dynamic_config.json changed on disk ({} proposed symbols). Changes will apply on next restart.", count);
                    }
                }
            }

            refresh_ml_models(&mut forest_reload);
        }
    });

    // FASE 15: Quantum Leap - Automatic Transition from Demo to Live
    // El Hot-Swap ahora se delega completamente y de forma síncrona y cuántica al PhaseOrchestrator
    // dentro del loop principal, eliminando condiciones de carrera y spaghetti code.

    // Initialize Redb Zero-Copy Persistence and Real Balance

    // E4b — GHOST TASK ELIMINADA: cada 6h esta tarea lanzaba
    // `cargo run --bin evolution` que (a) compilaba en el host MIENTRAS el
    // HFT operaba (jitter de CPU/disco en el camino crítico), (b) bloqueaba
    // su task tokio con child.wait() y (c) su salida (dynamic_config.json)
    // no la recargaba nadie en runtime — CPU pura, impacto cero. La
    // evolución en vivo ya la realizan LiveEvolutionDaemon y DarwinDaemon
    // a través del embudo versionado del almacén de genomas.
    let _ = initial_capital;

    std::fs::create_dir_all("data").unwrap_or_default();

    let state_redb_path = EnvManager::data_path("state.redb");
    let db = Arc::new(
        Database::create(&state_redb_path).expect("CRITICAL: Failed to create redb database"),
    );

    if let Ok(write_txn) = db.begin_write() {
        {
            let mut table = write_txn.open_table(CAPITAL_TABLE).unwrap();
            let cap_val = table.get(1).unwrap_or(None).map(|v| v.value());
            if let Some(_val) = cap_val {
                // DB has a value, but we trust the API value over DB now.
            } else {
                let _ = table.insert(1, initial_capital);
            }
        }
        let _ = write_txn.commit();
        telemetry_server::telemetry_log!(
            "💾 [PERSISTENCE] Capital Redb Zero-Copy loaded: ${:.4}",
            initial_capital
        );
    }

    // Shared Atomic Capital Pool (Dynamically scaled from API extraction)
    // Axiom V: Unified Cross-Margin Pool
    let unified_capital = Arc::new(AtomicU64::new(initial_capital.to_bits()));
    // CAPITAL-UNICO V2: espejo de la EQUITY del exchange, aparte del saldo,
    // para lectores del host; el freno la lee del puente (coherente con el saldo).
    let equity_exchange = Arc::new(AtomicU64::new(initial_equity.to_bits()));

    // F412/F413/F271 (Sol, censo C-F7b §3): canal INDEPENDIENTE del Auditor
    // Interno. El productor es el hilo del user-data stream (fills del
    // exchange, dedupe por trade_id); el consumidor es el loop principal,
    // que drena hacia GodEngineCore::registrar_fill_independiente_host.
    // Bounded (512) = buffer circular acotado: sin crecimiento de RAM ante
    // ráfagas; try_send en el productor = jamás bloquea el streamer.
    let mut canal_auditor = audit_engine::auditor_interno::CanalAuditor::nuevo();

    // Non-blocking Zero-Copy persistence channel
    let (db_tx, mut db_rx) = mpsc::channel::<(f64, f64)>(5000);
    let db_clone = Arc::clone(&db);
    tokio::spawn(async move {
        while let Some((sc, sw)) = db_rx.recv().await {
            let total = sc + sw;
            if let Ok(write_txn) = db_clone.begin_write() {
                if let Ok(mut table) = write_txn.open_table(CAPITAL_TABLE) {
                    let _ = table.insert(1, total);
                }
                let _ = write_txn.commit();
            }
        }
    });

    let exec = Arc::clone(&exec);
    let loop_telemetry_tx = telemetry_tx.clone();

    let symbols_clone = symbols.clone();
    let mut symbol_to_id: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for (i, sym) in symbols_clone.iter().enumerate() {
        symbol_to_id.insert(sym.clone(), i);
        symbol_to_id.insert(sym.to_uppercase(), i);
        symbol_to_id.insert(sym.to_lowercase(), i);
    }

    // 🔍 FETCH FORENSE DE POSICIONES ACTIVAS CON BINANCE API
    // B1.2-fix + QRA-BOOT-01: El estado de exposición remoto es DESCONOCIDO
    // si la consulta falla. Nunca fabricar un Vec vacío como ausencia de posiciones.
    let mut restored_positions = if exec.load().is_paper_trading() {
        telemetry_server::telemetry_log!(
            "⚠️ [PAPER LOCAL] Ignorando posiciones REST — no hay cuenta viva que reconciliar."
        );
        Some(Vec::new())
    } else {
        match exec.load().fetch_open_positions().await {
            Ok(pos) => {
                telemetry_server::telemetry_log!(
                    "🔍 [BOOT_OMS] fetch_open_positions exitoso: {} posiciones recibidas.",
                    pos.len()
                );
                Some(pos)
            }
            Err(e) => {
                telemetry_server::telemetry_log!(
                    "🚨 [BOOT_OMS] Error consultando fetch_open_positions en Binance API: {}. Exposición es DESCONOCIDA (fail-closed). Intentando vía positionRisk...",
                    e
                );
                None
            }
        }
    };

    // ── F1.11 MODO HEDGE ─────────────────────────────────────────────────────
    // El motor envía positionSide=LONG/SHORT siempre; si la cuenta está en
    // one-way, TODA orden falla con -4061. Verificar/activar antes de operar.
    // B1.2-fix: también en testnet (cuenta viva), no solo mainnet.
    // ARRANQUE C3-6: este pre-flight (POST firmado dualSidePosition=true, muta la
    // cuenta) corre SOLO con venue Testnet. En mainnet no-papel el modo lo verifica
    // y garantiza la ruta OMS (OmsSession::refresh, host_oms.rs, fail-closed
    // OMS_MODE_UNCONFIRMED), que no se toca. En papel no corre ninguno de los dos.
    if is_testnet && !exec.load().is_paper_trading() {
        match exec.load().ensure_hedge_mode().await {
            Ok(true) => {
                telemetry_server::telemetry_log!("🔀 [PRE-FLIGHT] Cuenta migrada a modo HEDGE")
            }
            Ok(false) => telemetry_server::telemetry_log!("🔀 [PRE-FLIGHT] Modo HEDGE ya activo"),
            Err(e) if execution_engine::reparto::activo() => {
                return Err(format!("Reparto sin modo hedge confirmado: {e}").into());
            }
            Err(e) => telemetry_server::telemetry_log!(
                "🚨 [PRE-FLIGHT] No se pudo garantizar modo hedge: {} — TODA orden fallará (-4061)",
                e
            ),
        }
    }

    let consulta_arranque = Instant::now();
    let mut riesgos_arranque = Vec::new();
    let mut riesgos_leidos = false;
    // ── F1.7 RECONCILIACIÓN AL ARRANQUE ──────────────────────────────────────
    // positionRisk (verdad del exchange) diff contra OrderRegistry (F1.5).
    // Directiva: saber SIEMPRE si hay posiciones abiertas antes de operar.
    // B1.2-fix: también en testnet (cuenta viva), no solo mainnet.
    if !exec.load().is_paper_trading() {
        match exec.load().fetch_position_risk().await {
            Ok(entries) => {
                let report =
                    execution_engine::reconciliation::reconcile(&entries, &exec.load().registry());
                telemetry_server::telemetry_log!("🧾 [RECONCILIACIÓN ARRANQUE] {}", report.summary);
                for p in &report.open_positions {
                    telemetry_server::telemetry_log!(
                        "   📍 {} {} @ {:.4} (uPnL {:+.4}, liq {:.2}, lev {:.0}x)",
                        p.symbol,
                        p.position_amt,
                        p.entry_price,
                        p.unrealized_pnl,
                        p.liquidation_price,
                        p.leverage
                    );
                }
                for s in &report.suspicious_active_orders {
                    telemetry_server::telemetry_log!("   ⚠️ ORDEN SOSPECHOSA: {}", s);
                }
                if restored_positions.is_none() {
                    telemetry_server::telemetry_log!(
                        "🧾 [RECONCILIACIÓN ARRANQUE] Exposición reconstruida vía positionRisk."
                    );
                }
                restored_positions = Some(posiciones_de_arranque(
                    restored_positions,
                    &report.open_positions,
                ));
                riesgos_arranque = report.open_positions;
                riesgos_leidos = true;
            }
            Err(e) => {
                telemetry_server::telemetry_log!(
                    "⚠️ [RECONCILIACIÓN ARRANQUE] positionRisk no disponible: {}",
                    e
                );
            }
        }
    }

    // ── D110 (DEMO V2, PARCHE r1): AMBITO DE ARRANQUE DE LA DEMO EN TESTNET ──
    // La Demo en Testnet fija la identidad con que el arranque de Produccion comparara el recibo
    // v2 (`AmbitoEsperado::del_arranque` lee ambito_arranque.json): cuenta = huella FNV-1a de la
    // clave publica (estable entre binarios, a diferencia de identidad_de_cuenta/DefaultHasher),
    // sesion = generacion OMS, estrategia = generacion del genoma activo, roster = universo
    // vigente, SHA256 del binario en ejecucion (current_exe) y SHA256 de la configuracion
    // resuelta, mas la ventana de certificacion. SOLO en demo-testnet: en Produccion, papel y
    // cualquier otro perfil no se escribe y `del_arranque` devuelve None (puerta cerrada).
    // Fail-closed: falta cualquier campo y no hay ambito.
    let es_demo_testnet_arranque = contexto_arranque.es_demo_testnet();
    let (estrategia_del_arranque, sha_binario_arranque, sha_config_arranque) =
        if es_demo_testnet_arranque {
            (
                generacion_del_genoma.map(|g| g.to_string()),
                sha256_del_ejecutable(),
                serde_json::to_vec(&config)
                    .ok()
                    .map(|b| sha256_de_bytes(&b)),
            )
        } else {
            (None, None, None)
        };
    let mut foto_t0_del_arranque: Option<
        std::collections::BTreeMap<String, quantum_engine::ciclos_completos::Foto>,
    > = None;
    // DINERO-EXACTO r1 (Anexo F): saldo de borde T0 con su texto exacto, capturado al
    // fijar la ventana (el mismo borde que la foto T0).
    let mut saldo_t0_del_arranque: Option<quantum_engine::ciclos_completos::SaldoVenue> = None;
    let estrategia_es_baseline = es_demo_testnet_arranque && generacion_del_genoma.is_none();
    let estrategia_del_arranque = resolver_estrategia_ambito(
        es_demo_testnet_arranque,
        estrategia_del_arranque,
        &initial_genome,
    );
    let validacion_ambito = validar_campos_ambito_arranque(
        es_demo_testnet_arranque,
        estrategia_del_arranque,
        sha_binario_arranque,
        sha_config_arranque,
    );
    let ambito_del_arranque: Option<_> = match validacion_ambito {
        Ok(None) => None,
        Err("sin_estrategia") => {
            telemetry_server::telemetry_log!(
                "⚠️ [D110] {} (fail-closed).",
                "sin estrategia ni baseline serializable en la demo: sin ambito de arranque"
            );
            None
        }
        Err("sin_sha_binario") => {
            telemetry_server::telemetry_log!(
                "⚠️ [D110] {} (fail-closed).",
                "sin SHA256 del binario en ejecucion: no hay ambito de arranque"
            );
            None
        }
        Err(_) => {
            telemetry_server::telemetry_log!(
                "⚠️ [D110] {} (fail-closed).",
                "sin SHA256 de la configuracion resuelta: no hay ambito de arranque"
            );
            None
        }
        Ok(Some(CamposAmbitoArranque {
            estrategia,
            sha_binario,
            sha_config,
        })) => {
            if estrategia_es_baseline {
                telemetry_server::telemetry_log!(
                    "🧬 [D110] {}: {}",
                    "demo sin envelope activo; estrategia fijada por baseline",
                    estrategia
                );
            }
            let clave_publica = exec.load().client().api_key.load();
            let ventana_desde_ms = quantum_engine::host_oms::reloj_utc_ms();
            let ventana_hasta_ms = ventana_desde_ms.saturating_add(VENTANA_CERTIFICACION_DEMO_MS);
            let esperado = quantum_engine::ciclos_completos::AmbitoEsperado {
                ambito: quantum_engine::ciclos_completos::AmbitoCertificado {
                    entorno: quantum_engine::ciclos_completos::ENTORNO_TESTNET.to_string(),
                    venue: quantum_engine::ciclos_completos::VENUE_USDM.to_string(),
                    cuenta: risk_engine::drawdown::huella_cuenta(clave_publica.as_bytes()),
                    sesion: oms_session.snapshot_token().generation().to_string(),
                    estrategia,
                    sha_binario,
                    sha_config,
                    roster: quantum_arena::symbols::get_active_universe(),
                },
                ventana_desde_ms,
                ventana_hasta_ms,
            };
            // Foto de borde T0: la misma verdad del exchange que la reconciliacion (positionRisk).
            foto_t0_del_arranque = match exec.load().fetch_position_risk().await {
                Ok(filas) => foto_de_position_risk(&filas),
                Err(e) => {
                    telemetry_server::telemetry_log!(
                        "⚠️ [D110] foto T0 de positionRisk no disponible: {e}"
                    );
                    None
                }
            };
            // DINERO-EXACTO r1 (Anexo F): saldo de borde T0 con su TEXTO exacto (el
            // importe ilegible viaja como causa N/D; sin saldo no hay cuadratura).
            saldo_t0_del_arranque = match exec.load().fetch_saldo_venue().await {
                Ok(importe) => Some(quantum_engine::ciclos_completos::SaldoVenue {
                    asset: quantum_engine::ciclos_completos::ACTIVO_DE_CUENTA.to_string(),
                    importe,
                }),
                Err(e) => {
                    telemetry_server::telemetry_log!(
                        "⚠️ [D110] saldo T0 de /fapi/v2/account no disponible: {e}"
                    );
                    None
                }
            };
            let ruta_ambito = quantum_arena::paths::env_data_path_for(
                true,
                quantum_engine::ciclos_completos::ARCHIVO_AMBITO_ARRANQUE,
            );
            if let Some(dir) = std::path::Path::new(&ruta_ambito).parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            match quantum_engine::ciclos_completos::escribir_ambito_arranque(
                std::path::Path::new(&ruta_ambito),
                &esperado,
            ) {
                Ok(()) => {
                    telemetry_server::telemetry_log!(
                        "🧾 [D110] ambito de arranque de la Demo escrito ({ruta_ambito}): cuenta={} sesion={} estrategia={} roster={} ventana {}..{} ms (recibo al cerrar)",
                        esperado.ambito.cuenta,
                        esperado.ambito.sesion,
                        esperado.ambito.estrategia,
                        esperado.ambito.roster.len(),
                        ventana_desde_ms,
                        ventana_hasta_ms
                    );
                    Some(esperado)
                }
                Err(e) => {
                    telemetry_server::telemetry_log!(
                        "⚠️ [D110] ambito de arranque NO escrito ({ruta_ambito}): {e}"
                    );
                    None
                }
            }
        }
    };

    // ── F1.6 USER-DATA STREAM (fills en tiempo real) ─────────────────────────
    // ORDER_TRADE_UPDATE → OrderRegistry; ACCOUNT_UPDATE → puente de capital.
    // La adopción de posiciones al arena es dueño el mapa de estado (F4.9);
    // aquí garantizamos que el capital dinámico refleje la verdad del exchange.
    // CAPITAL-UNICO V2: `on_capital` es el SALDO (sin PnL no realizado) y
    // `on_equity` la EQUITY; las dos salen del puente de la cuenta.
    // DEMO_TEL T2: el sink vive en `quantum_engine::demo_tel` (mismo
    // comportamiento) para que su CAPITAL_UPDATE por revisión tenga prueba real.
    use quantum_engine::demo_tel::CapitalBridgeSink;

    /// F412/F413/F271 (Sol, censo C-F7b §3): puente del cierre confirmado por
    /// el exchange hacia el canal independiente del Auditor Interno. El
    /// BracketClose del streamer trae PnL bruto y comisiones REALES del fill
    /// (fuente única `gross_pnl` + comisión proporcional de entrada) — es la
    /// evidencia ajena al cierre interno del núcleo que la puerta de
    /// discrepancia necesita para no ser tautológica.
    struct AuditorCloseSink {
        emisor: Arc<audit_engine::auditor_interno::EmisorAuditor>,
    }
    impl execution_engine::user_data_stream::AccountSink for AuditorCloseSink {
        fn on_capital(&self, _usdt: f64) {}
        fn on_positions(&self, _p: &[execution_engine::user_data_stream::RemotePosition]) {}
        fn on_bracket_close(&self, c: &execution_engine::trade_accounting::BracketClose) {
            // Un cierre sin contexto o con la comisión sin precio no enseña, pero cuenta como ausente: el
            // canal lo apunta y el informe dice «muestra incompleta».
            let comisiones = match c.checked_numeric_net_pnl() {
                Ok(_) => c.comisiones_usdt().unwrap_or(f64::NAN),
                Err(_) => f64::NAN,
            };
            let fill = audit_engine::auditor_interno::ExchangeFillRecord {
                timestamp_ns: c.ts_ms.saturating_mul(1_000_000),
                // Métricas del auditor de portafolio; el id por símbolo Via
                // symbol_registry cuando existe (higiene: el registro lleva
                // el símbolo real aunque el veredicto no lo use).
                symbol_id: quantum_arena::symbol_registry::try_index(&c.symbol)
                    .map(|i| i as u16)
                    .unwrap_or(0),
                is_buyer: !c.was_long, // SELL cierra long
                price: c.exit_price,
                qty: c.qty,
                fee_usd: comisiones,
                realized_pnl: c.pnl_gross,
                is_closed_position: true,
            };
            self.emisor.enviar(fill);
        }
    }

    /// Sink compuesto: capital (CapitalBridgeSink) + auditor (AuditorCloseSink).
    /// Un streamer acepta un sink; este wrapper enruta cada evento a su puente
    /// sin que ninguno conozca al otro.
    struct SinkHost {
        fase: FaseCartera,
        capital: CapitalBridgeSink,
        auditor: AuditorCloseSink,
    }
    impl execution_engine::user_data_stream::AccountSink for SinkHost {
        fn on_capital(&self, usdt: f64) {
            if self.fase == FaseCartera::F1 {
                self.capital.on_capital(usdt);
            }
        }
        fn on_capital_aceptado(
            &self,
            usdt: f64,
            revision: &execution_engine::user_data_stream::RevisionSaldo,
        ) {
            if self.fase == FaseCartera::F1 {
                self.capital.on_capital_aceptado(usdt, revision);
            }
        }
        fn on_equity(&self, usdt: f64) {
            if self.fase == FaseCartera::F1 {
                self.capital.on_equity(usdt);
            }
        }
        fn on_positions(&self, positions: &[execution_engine::user_data_stream::RemotePosition]) {
            self.capital.on_positions(positions);
        }
        fn on_bracket_close(&self, c: &execution_engine::trade_accounting::BracketClose) {
            self.auditor.on_bracket_close(c);
        }
    }
    // X-011 (REHAB-4): bandera de apagado del streamer de la era inicial —
    // la transición demo→mainnet la activará antes de spawnear el nuevo
    // (antes: DOS streamers vivos; el de testnet pisaba el capital mainnet).
    let demo_streamer_abort = Arc::new(std::sync::atomic::AtomicBool::new(false));
    if privada {
        let streamer = execution_engine::user_data_stream::UserDataStreamer::new(
            exec.load().client().clone(),
            exec.load().registry(),
        )
        .con_ejecutor(exec.load_full())
        .with_sink(std::sync::Arc::new(SinkHost {
            fase: fase_cartera,
            capital: CapitalBridgeSink {
                unified_capital: Arc::clone(&unified_capital),
                equity_exchange: Arc::clone(&equity_exchange),
            },
            // F412/F413/F271: canal independiente del Auditor Interno.
            auditor: AuditorCloseSink {
                emisor: Arc::clone(&canal_auditor.emisor),
            },
        }))
        // CAPITAL-UNICO V2: el mismo puente que sembró el REST del arranque.
        .with_puente(Arc::clone(&puente_cuenta))
        .con_catalogo(Arc::clone(&catalogo_cartera))
        .with_shutdown(Arc::clone(&demo_streamer_abort));
        tokio::spawn(async move {
            streamer.start().await;
        });
        telemetry_server::telemetry_log!(
            "🔌 [USER-DATA] Stream privado spawned (fills en tiempo real + capital vivo)"
        );
    }

    let rx_events = rx_events;

    // FASE 15: GLOBAL ROI & PnL TRACKERS (Motor Universal Continuo)
    let mut total_gross_pnl = 0.0;
    let mut total_net_pnl = 0.0;
    let mut total_fees = 0.0;
    let mut total_trades = 0;
    let mut total_wins = 0;

    let rt_handle = tokio::runtime::Handle::current();

    // RB-N1: la hora que responde el servidor es la del PUNTO MEDIO del
    // viaje, no la de la llegada. Antes se le restaba la pared tomada al
    // recibir y el ancla del host (`epoch_baseline_ms`) nacía ~RTT/2 por
    // detrás del servidor. Si la petición falla, el offset es 0 (la hora
    // local es la mejor estimación disponible) y el sincronizador lo corrige.
    let pared_antes_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64);
    let server_time_ms = match exec.load().fetch_server_time().await {
        Ok(time) => {
            telemetry_server::telemetry_log!(
                "⏱️ [NTP SYNC] Binance Server Time retrieved: {}",
                time
            );
            Some(time)
        }
        Err(_) => {
            telemetry_server::telemetry_log!(
                "⚠️ [NTP SYNC FAILED] Falling back to local SystemTime"
            );
            None
        }
    };
    let local_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64;
    let ntp_offset_ms = match (server_time_ms, pared_antes_ms) {
        (Some(servidor), Ok(antes)) => servidor - (antes + (local_ms - antes) / 2),
        _ => 0,
    };
    telemetry_server::telemetry_log!(
        "⏱️ [NTP SYNC] Local Time: {}, Offset to Binance: {}ms",
        local_ms,
        ntp_offset_ms
    );

    let num_symbols = symbols.len();

    // ── F4.1: OMNI FEATURES REALES EN PRODUCCIÓN ────────────────────────────
    // El swing NN recibía &[0.0;54] SIEMPRE: el subsistema macro era un
    // fantasma — god_engine jamás creó el OmniState. Ahora: estado vivo +
    // pollers REST ligeros (macro FRED/PAXG + sentiment). Los WS cross-exchange
    // pesados quedan desconectados (documentado) — pero la mitad macro del
    // vector es REAL en vivo, con staleness medible.
    let omni_state_live = Arc::new(data_pipeline::omni_multiplexer::OmniState::new());
    omni_state_live.actualizar_posiciones(
        restored_positions
            .iter()
            .flatten()
            .map(|p| p.symbol.as_str()),
    );
    let _ = omni_state_live
        .roster
        .set(symbols.iter().map(|s| s.to_uppercase()).collect());
    {
        // CORR-A1: los pollers omni reciben el venue del contexto sellado (no releen USE_TESTNET).
        let venue_omni = contexto_arranque.testnet();
        let st = Arc::clone(&omni_state_live);
        tokio::spawn(async move {
            data_pipeline::omni_multiplexer::run_macro_rest_poller_en(st, venue_omni).await;
        });
        let st = Arc::clone(&omni_state_live);
        tokio::spawn(async move {
            data_pipeline::omni_multiplexer::run_sentiment_onchain_poller_en(st, venue_omni).await;
        });
        let st = Arc::clone(&omni_state_live);
        tokio::spawn(async move {
            let mut backoff = 30u64;
            loop {
                data_pipeline::omni_multiplexer::run_world_bank_poller(Arc::clone(&st)).await;
                telemetry_server::telemetry_log!(
                    "⚠️ [OMNI] World Bank Poller reiniciando en {}s...",
                    backoff
                );
                tokio::time::sleep(std::time::Duration::from_secs(backoff)).await;
                backoff = (backoff * 2).min(300);
            }
        });
        // DVOL: desde el CSV local de Deribit (sin red); publica sólo si la fila es fresca.
        let st = Arc::clone(&omni_state_live);
        tokio::spawn(async move {
            data_pipeline::omni_multiplexer::run_dvol_csv_poller(st).await;
        });
        // FUNDING OKX: desde el CSV local de OKX (sin red); publica sólo si la fila es fresca.
        let st = Arc::clone(&omni_state_live);
        tokio::spawn(async move {
            data_pipeline::omni_multiplexer::run_funding_okx_csv_poller(st).await;
        });
        telemetry_server::telemetry_log!(
            "🌐 [OMNI] Features macro REALES cableadas al swing NN (FRED/PAXG + sentiment, 60s/120s)"
        );
    }

    // I-6 (Línea I): los lectores WS esperan a que el consumidor termine de
    // inicializarse (VirtualLock, OMS, calentamiento, bosque sombra). Antes
    // conectaban al arrancar y la cola acumulaba hasta 5000 eventos viejos
    // que el bucle procesaba como vivos: cada arranque daba un LATENCY_PANIC,
    // un KILL_SWITCH y unos segundos de entradas bloqueadas. Nadie envía por
    // este canal: el consumidor suelta el emisor al quedar listo (y, si su
    // hilo termina antes, el emisor se suelta igual) y eso despierta a todos
    // los lectores.
    let (consumidor_listo, consumidor_listo_rx) = crossbeam_channel::bounded::<()>(0);
    let unified_handle = std::thread::Builder::new().stack_size(32 * 1024 * 1024).spawn({
        let historical_klines = historical_klines.clone();
        let omni_state_hot = Arc::clone(&omni_state_live);
        let rt_handle_for_thread = rt_handle.clone();
        let shutdown_flag = Arc::clone(&shutdown_requested);
        let estado_cola = Arc::clone(&estado_cola);
        let wake_imm = tx_events.clone();
        let enlace_control_f1 = enlace_control_f1.clone();
        let darwin_approved_ignicion = Arc::clone(&darwin_approved);
        let oms_reconciled_ignicion = Arc::clone(&oms_reconciled);
        move || {
        if let Some(core_ids) = core_affinity::get_core_ids() {
            if core_ids.len() > 1 {
                core_affinity::set_for_current(core_ids[1]);
                telemetry_server::telemetry_log!("🔒 [CPU PINNING] Unified Core pinned to CPU Core {}", core_ids[1].id);
            }
        }
        os_guardian::set_current_thread_time_critical();
        telemetry_server::telemetry_log!("🧠 [UNIFIED CORE] Initialized. Target latency: <500ns.");

        // Axiom XIV: Superposición Cuántica - Mentes Aisladas (Scalp vs Swing)
        let arena_real = Arc::new(quantum_arena::GlobalArena::new(initial_capital));
        let ventana_rtt_min = execution_engine::ntp::ventana_rtt_min_pedida(
            std::env::var(execution_engine::ntp::ENV_RELOJ_VENTANA_RTT_MIN)
                .ok()
                .as_deref(),
        );
        let latencia_publica_acotada =
            ventana_rtt_min.then(|| Arc::new(Mutex::new(None::<MuestraPublicaLatencia>)));
        // CAPITAL-UNICO V3 (P1.2/P1.3): sin saldo vigente de la era o con la
        // equity incompleta, el puente veta las entradas (riesgo y OMS) por
        // esta bandera, escrita bajo el mutex del puente. Los cierres no la leen.
        // V4E (P1-b, INV-5): la escribe sólo el publicador del puente, que suelta
        // el veto DESPUÉS de publicar el saldo dimensionable de la sesión
        // vigente, en el mismo paso (`publicar_capital_de_sesion`).
        // V4G (INV-A): el saldo dimensionable del arena vivo se DERIVA del saldo
        // aceptado por el puente menos las reservas que el exchange aún no refleja
        // (libro bajo la puerta de publicación). Se activa antes de vincular el
        // publicador: desde aquí el cierre local y la reconciliación no lo suben.
        if privada {
            let mut libro = arena_real.config.entry_publication_gate.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(parte) = execution_engine::reparto::fraccion_bot() {
                if let Err(e) = libro.fijar_parte_inicial(parte) {
                    telemetry_server::telemetry_log!("[REPARTO] {e}: el motor no arranca");
                    return;
                }
                arena_real.unified_capital.store(initial_capital * parte, Ordering::Relaxed);
            }
            libro.activar(&arena_real);
        }
        // V4I (INV-D): la cuenta del ejecutor de arranque.
        arena_real
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fijar_cuenta(&arena_real, cuenta_de_arranque);
        // V4J (punto 5): el puente sabe de que cuenta es cada era (la equity de otra cuenta no
        // queda como evidencia del freno).
        puente_cuenta.anunciar_cuenta(cuenta_de_arranque);
        // CAPITAL-UNICO V4K (F6): el ambito del pico se prepara ANTES de vincular el observador del
        // freno: hasta que el inmune restaure el pico persistido compatible
        // (`aplicar_arranque_pico`), ninguna equity es evidencia lista (ni escribe pico ni admite).
        risk_engine::drawdown::preparar_ambito_del_pico(&arena_real);
        // CAPITAL-UNICO V4J (punto 5): la magnitud del freno (equity conservadora del puente) y su
        // pico se publican en el mismo paso en que el puente acepta cada observacion (bajo su
        // mutex): Risk decide con la vista vigente, no con la del ultimo ciclo del inmune.
        if privada && fase_cartera == FaseCartera::F1 {
            let arena_freno = Arc::clone(&arena_real);
            puente_cuenta.vincular_freno(move |equity| {
                risk_engine::drawdown::publicar_equity_del_freno(&arena_freno, equity);
            });
        }
        // V4H (INV-G): un cierre externo que detecte el OMS pide evidencia perdida al puente
        // (veta hasta una REST pedida despues); ese saldo suelta el veto del libro.
        if privada {
            let puente_cierre = Arc::clone(&puente_cuenta);
            oms_session.vincular_cierre_externo(move || {
                let _ = puente_cierre.evidencia_perdida(puente_cierre.era());
            });
        }
        if fase_cartera == FaseCartera::F2 {
            arena_real.cartera_uso.store(true, Ordering::Release);
            arena_real.publicar_margen_cartera(None);
            let arena_veto = Arc::clone(&arena_real);
            puente_cuenta.vincular_uso_cartera(move || {
                arena_veto.publicar_margen_cartera(None);
            });
        } else if privada {
            let arena_veto = Arc::clone(&arena_real);
            let oms_veto = Arc::clone(&oms_session);
            let espejo_veto = Arc::clone(&unified_capital);
            let arena_relevo = Arc::clone(&arena_real);
            let oms_relevo = Arc::clone(&oms_session);
            let saldo_relevo = Arc::clone(&unified_capital);
            let db_relevo = db_tx.clone();
            puente_cuenta.vincular_relevo_f1(move |ticket, obs, rechazo_arranque| {
                // El cero 3a ya llegó al freno. El relevo se resuelve sin siembra.
                if rechazo_arranque {
                    telemetry_server::telemetry_log!("🚨 [TRANSITION] cero 3a en el freno, el arena no se siembra (era {})", ticket.era());
                    return true;
                }
                let token = oms_relevo.snapshot_token();
                let publicado = token.generation() == ticket.sesion()
                    && oms_relevo.publish_current_balance(&token, obs.saldo, |balance| {
                        saldo_relevo.store(balance.to_bits(), Ordering::Relaxed);
                        arena_relevo.config.base_capital.store(balance, Ordering::Relaxed);
                        let _ = db_relevo.try_send((balance, 0.0));
                    });
                if publicado {
                    telemetry_server::telemetry_log!("🌍 [TRANSITION] Balance de sesión vigente publicado: ${:.4} (era {})", obs.saldo, ticket.era());
                }
                publicado
            });
            let puente_evidencia = Arc::downgrade(&puente_cuenta);
            puente_cuenta.vincular_publicador(move |p| {
                let suelto = publicar_capital_de_sesion(&oms_veto, &arena_veto, &espejo_veto, p);
                // V4I (INV-D): del suelo sin marca solo se sale con evidencia positiva.
                if !p.veta {
                    pedir_evidencia_si_espera(&arena_veto, &puente_evidencia);
                }
                suelto
            });
        }
        oms_session.initialize_arena(&arena_real);
        // X-020 (REHAB-6): arena_shadow ELIMINADA — 40+MB VirtualLock muertos. Jamás procesó un tick (todas sus referencias eran init-only) y su canal tx_shadow encolaba modelos NN eternamente. La "mente sombra" real vive en shadow_forest + ShadowForest del online_daemon.

        // E-01 — INICIALIZAR BUS DE TELEMETRÍA MMAP: sin esto, el writer
        // global es no-op perpetuo y el daemon lee un archivo que nadie
        // escribe (el lazo de autoevolución queda seco). Una línea que
        // conecta el circuito predicción→realidad→shadow forest.
        god_engine_core::reexport_storage::mmap_bus::init_global_telemetry(
            &quantum_arena::paths::data_join("telemetry.mmap"),
        );
        arena_real.config.live_maker_fee.store(live_maker, Ordering::Relaxed);
        arena_real.config.live_taker_fee.store(live_taker, Ordering::Relaxed);

        // FASE 38 & 14: Guardian Activo (Memory Panic)
        // F5.3 — FIX AFINIDAD: 0xFFFF asumía 16 cores — en una máquina de 8 el
        // guardian pedía cores inexistentes. Máscara derivada del hardware REAL.
        let cpu_mask = {
            let cores = core_affinity::get_core_ids().map(|c| c.len()).unwrap_or(1);
            if cores >= 64 {
                usize::MAX
            } else {
                (1usize << cores) - 1
            }
        };
        let memory_per_symbol_mb = 128;
        let dynamic_memory_limit = (num_symbols * memory_per_symbol_mb) + 2048; // Escala dinámica basada en el Universo
        os_guardian::init_guardian(cpu_mask, dynamic_memory_limit, Arc::clone(&arena_real));

        unsafe {
            if os_guardian::memory_compaction::lock_critical_memory(&*arena_real) {
                telemetry_server::telemetry_log!("🔒 [OS-GUARDIAN] arena_real asegurada en RAM física (Zero Swapping)");
            }
            if os_guardian::memory_compaction::lock_critical_memory_slice(&*arena_real.coins) {
                telemetry_server::telemetry_log!("🔒 [OS-GUARDIAN] arena_real.coins (TickRings) asegurados en RAM física");
            }
        }

        let (pico_apagado_tx, pico_apagado_rx) = std::sync::mpsc::sync_channel(1);

        // ── F5.2: SISTEMA INMUNE — el kill-switch por fin ARMADO ──────────────
        // Auditoría: arena.kill_switch_active NUNCA se armaba (ningún writer en
        // el camino vivo) y STOP_TRADING.LOCK no lo leía nadie (decorativo).
        // El candado solicita el drenaje del host desde una tarea independiente.
        // El inmune vigila drawdown, insolvencia y latencia. La latencia pura
        // puede rearmar con evidencia reciente; el drawdown conserva el pico
        // en disco y vuelve a disparar si se mantiene la caida al reiniciar. Para rearmarlo hay que
        // retirar el archivo del pico de este venue y definición
        // (`drawdown::archivo_pico()`) del entorno, que es aceptar el capital
        // actual como el nuevo pico (T1-07 de la Línea G).
        {
            let arena_imm = Arc::clone(&arena_real);
            let latencia_publica_inmune = latencia_publica_acotada.clone();
            let exec_imm = Arc::clone(&exec);
            // X-013 (REHAB-4): plano de capital del EXCHANGE (CapitalBridgeSink
            // lo escribe desde ACCOUNT_UPDATE). El inmune mide el drawdown
            // sobre el MÁS CONSERVADOR de los planos (arena simulado vs
            // exchange real) — antes solo leía el arena: en live el funding/
            // slippage real invisibilizaban el drawdown contable verdadero.
            let exchange_capital_imm = Arc::clone(&unified_capital);
            // CAPITAL-UNICO V2: el freno mide con la EQUITY del puente (saldo +
            // PnL no realizado USDT), no con el saldo: sigue viendo las
            // pérdidas abiertas. Tras una reconexión del stream, el inmune
            // resincroniza el puente por REST (con ticket de frescura).
            let puente_imm = Arc::clone(&puente_cuenta);
            // CL-99 (LC-F4-10, LC-F0-10): el pico del capital es uno, el del
            // arena, compartido con el veto de entradas del riesgo, y se
            // guarda por entorno para que un reinicio no borre la caída
            // acumulada (antes el pico nacía en el capital ya caído). Para
            // empezar de cero tras un retiro de fondos se borra el archivo del
            // pico de ESTE venue; la pata en stops del freno duro (CL-130)
            // vive en el estado aprendido (`resultado_en_stops` y
            // `pico_en_stops`), y su caída no depende del capital, así que
            // un retiro no la cambia (PR70-INT-12 de la Línea G).
            // CL-133 (R5 de la revisión del PR #62): un archivo por venue.
            // CL-133 (B2): un pico ilegible no es un pico ausente: no entran
            // posiciones nuevas y no se sobrescribe, como el estado (CL-108f).
            //
            // CAPITAL-UNICO V3 (opción A pura, decisión 4 del coordinador): el
            // espacio del pico es venue + cuenta + definición
            // (`pico_capital_{venue}_{cuenta}_usdt.txt`). El pico de un espacio
            // nuevo nace vacío SIEMPRE: ningún archivo de otra definición o de
            // otro espacio se adopta, se borra ni se renombra (una línea de
            // aviso). Un pico ausente rearma los stops sólo si existe la marca
            // de la definición del espacio (lo retiró el operador). Si una
            // transición cambia de verdad la cuenta o el venue, el host deja
            // las rutas del espacio nuevo en `buzon_imm` y el inmune las adopta.
            let buzon_imm = Arc::clone(&buzon_espacio_pico);
            let flujos_imm = Arc::clone(&flujos_externos);
            let freno_cartera_imm = freno_cartera.clone();
            let oms_imm = Arc::clone(&oms_session);
            let demo_imm = is_demo_mode;
            let rt_rearme_imm = rt_handle.clone();
            let shutdown_imm = Arc::clone(&shutdown_requested);
            {
                let arena_lock = Arc::clone(&arena_imm);
                let exec_lock = Arc::clone(&exec_imm);
                let shutdown_lock = Arc::clone(&shutdown_imm);
                rt_rearme_imm.spawn(async move {
                    while !shutdown_lock.load(Ordering::SeqCst) {
                        if hay_candado_operador() {
                            execution_engine::aplanado_inmune::marcar_lock_fijo(
                                &arena_lock,
                                &exec_lock.load_full(),
                            );
                            telemetry_server::telemetry_log!("[LOCK] apagado solicitado.");
                            shutdown_lock.store(true, Ordering::SeqCst);
                            let _ = wake_imm.try_send(
                                data_ingest::cola_ws::MensajeWs::recibido_ahora(vec![0xFF]),
                            );
                            return;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(
                            execution_engine::aplanado_inmune::PERIODO_CICLO_INMUNE_MS,
                        ))
                        .await;
                    }
                });
            }

            // CORR-B4: el inmune es un productor registrado de la guarda diaria: el cierre no se
            // confirma mientras viva, y se retira solo tras publicar su ultimo turno.
            let productor_diario_imm = guarda_diaria.as_ref().and_then(|g| g.productor());
            let rutas_pico = match fase_cartera {
                FaseCartera::F1 => risk_engine::drawdown::RutasPico::del_espacio(&espacio_pico, ruta_pico_del_host),
                FaseCartera::F2 => fase_cartera.rutas_pico(&espacio_pico, ruta_pico_del_host),
            };
            // CAPITAL-UNICO V4L (L-F2/F5 y L-F6, cambio 3 de la adenda): el primer arranque del pico
            // corre en el MISMO orden de escritor unico que el resto del plano: bajo el mutex del
            // puente y dentro de una escritura del plano. El observador del freno (que ya puede estar
            // publicando la primera foto) no se intercala entre restaurar y publicar, y la vista no
            // queda lista hasta que haya equity comparable del ambito (`vista_del_freno`).
            let (pico_ilegible, marca_pendiente) = puente_imm.con_equity_del_freno(|_| {
                let _plano = risk_engine::drawdown::EscrituraDelPlano::abrir(&arena_imm);
                match fase_cartera {
                    FaseCartera::F1 => aplicar_arranque_pico(&arena_imm, &rutas_pico, false),
                    FaseCartera::F2 => aplicar_arranque_pico_cartera(&arena_imm, &rutas_pico, false),
                }
            });
            if !pico_ilegible {
                puente_imm.con_equity_del_freno(|equity| {
                    risk_engine::drawdown::publicar_equity_del_freno(&arena_imm, equity);
                });
            }
            // CAPITAL-UNICO V4N (F2/F5): el estado del pico del lazo del inmune (antes, cinco
            // variables locales) es el que recibe el paso de host_oms.
            let mut pico_imm = quantum_engine::host_oms::PicoDelInmune {
                pico_ilegible,
                marca_pendiente,
                ruta_pico: rutas_pico.pico.clone(),
                ruta_marca: rutas_pico.marca.clone(),
                pico_guardado: match fase_cartera {
                    FaseCartera::F1 => 0.0,
                    FaseCartera::F2 => arena_imm.pico_capital.load(Ordering::Acquire),
                },
            };
            // CAPITAL-UNICO V3 (P1.2/P1.3): RESINCRONIZADOR del puente, fuera
            // del lazo que protege posiciones. Mientras el puente vete entradas
            // (era nueva sin saldo, reconexión, evidencia incompleta), pide
            // `/fapi/v2/account` con ticket de su era y reintenta los fallos
            // (5 s, doblando hasta 30 s). Cada GET con tope de 15 s. El inmune
            // no lo espera: sólo lee el puente.
            if privada {
                let puente_rs = Arc::clone(&puente_cuenta);
                let oms_rs = Arc::clone(&oms_session);
                let saldo_rs = Arc::clone(&exchange_capital_imm);
                let arena_rs = Arc::clone(&arena_imm);
                // CARTERA-3a (F1 sombra): catálogo y margen REST compartidos.
                let catalogo_rs = Arc::clone(&catalogo_cartera);
                let srv_margin_rs = Arc::clone(&srv_margin_cartera);
                // El trabajador F1 conserva la evidencia admitida más reciente.
                let (tx_lectura_f1, mut rx_lectura_f1) = tokio::sync::watch::channel::<Option<(
                    Arc<execution_engine::resincronizar_cuenta::CuentaAdmitidaF1>,
                    Arc<execution_engine::executor::OrderExecutor>,
                    Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Sender<ResultadoRestF1>>>>,
                )>>(None);
                if fase_cartera == FaseCartera::F1 {
                    let puente_rs = Arc::clone(&puente_rs);
                    let catalogo_rs = Arc::clone(&catalogo_rs);
                    let srv_margin_rs = Arc::clone(&srv_margin_rs);
                    rt_handle.spawn(async move {
                        while rx_lectura_f1.changed().await.is_ok() {
                            let candidato = (*rx_lectura_f1.borrow_and_update()).clone();
                            let Some((evidencia, executor, confirmar)) = candidato else {
                                continue;
                            };
                            let Some(confirmar) = confirmar.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                                continue;
                            };
                            if APAGANDO.load(Ordering::Acquire) {
                                break;
                            }
                            let restauracion = execution_engine::resincronizar_cuenta::rescatar_cartera_f1(
                                &puente_rs,
                                &evidencia,
                                &catalogo_rs,
                                async { executor.obtener_asset_index().await },
                                std::time::Duration::from_secs(15),
                                || !APAGANDO.load(Ordering::Acquire),
                                |margen| *srv_margin_rs.lock().unwrap_or_else(|e| e.into_inner()) = margen,
                            ).await;
                            let _ = confirmar.send(restauracion.as_ref().map(|foto| foto.ticket).map_err(|_| ()));
                            match restauracion {
                                Ok(foto) => {
                                    telemetry_server::telemetry_log!(
                                        "🔄 [CARTERA] cartera resincronizada por REST: {}",
                                        linea_cartera_60s(foto.observacion.as_ref(), foto.margen)
                                    );
                                    emitir_cartera_update_capturada(
                                        foto.observacion.as_ref(), foto.ticket, foto.marca_indice_ms,
                                        foto.margen, "REST",
                                    );
                                }
                                Err(e) => telemetry_server::telemetry_log!(
                                    "[CARTERA] resinc sin aplicar ({})",
                                    e.chars().take(200).collect::<String>()
                                ),
                            }
                        }
                    });
                }
                if let Some(freno) = freno_cartera.clone() {
                    let puente_rs = Arc::clone(&puente_rs);
                    let oms_rs = Arc::clone(&oms_rs);
                    let catalogo_rs = Arc::clone(&catalogo_rs);
                    let srv_margin_rs = Arc::clone(&srv_margin_rs);
                    let arena_uso = Arc::clone(&arena_rs);
                    let saldo_uso = Arc::clone(&saldo_rs);
                    rt_handle.spawn(async move {
                        let mut ultima_lectura_uso: Option<Instant> = None;
                        let mut pausa_cartera = execution_engine::resincronizar_cuenta::Pausa::nueva();
                        loop {
                            tokio::time::sleep(pausa_cartera.actual()).await;
                            if fase_cartera == FaseCartera::F2 && APAGANDO.load(Ordering::Acquire) {
                                break;
                            }
                            use execution_engine::resincronizar_cuenta::Pausa;
                            let periodo_rest = execution_engine::colateral_index::CatalogoColateral::ventana_frescura_rest()
                                .saturating_sub(Pausa::PRIMER_FALLO);
                            if puente_rs.cartera_necesita_resincronizar()
                                || freno.incompleta()
                                || ultima_lectura_uso.is_none_or(|t| t.elapsed() >= periodo_rest)
                            {
                                let inicio = Instant::now();
                                let era = puente_rs.era();
                                let rc = freno.refrescar_uso_cartera(&oms_rs, std::time::Duration::from_secs(15)).await;
                                if APAGANDO.load(Ordering::Acquire) {
                                    break;
                                }
                                match rc {
                                    Ok(margen) => {
                                        ultima_lectura_uso = Some(inicio);
                                        *srv_margin_rs.lock().unwrap_or_else(|e| e.into_inner()) = margen;
                                        pausa_cartera.exito();
                                        let foto = capturar_cartera_tel(&puente_rs, &catalogo_rs);
                                        if let Some((obs, ticket, marca_idx_ms)) = foto {
                                            telemetry_server::telemetry_log!(
                                                "🔄 [CARTERA] cartera resincronizada por REST: {}",
                                                mando_cartera(fase_cartera, linea_cartera_60s(obs.as_ref(), margen))
                                            );
                                            emitir_cartera_update_capturada(obs.as_ref(), ticket, marca_idx_ms, margen, "REST");
                                        }
                                    }
                                    Err(e) => {
                                        puente_rs.interrumpir_recuperacion_margen(era);
                                        pausa_cartera.fallo();
                                        telemetry_server::telemetry_log!(
                                            "[CARTERA] lectura operativa no aplicada: {}",
                                            e.chars().take(200).collect::<String>()
                                        );
                                    }
                                }
                            }
                            freno.publicar_uso_cartera(&oms_rs, &arena_uso, &saldo_uso);
                        }
                    });
                }
                let control_pulso_f1 = enlace_control_f1.clone();
                rt_handle.spawn(async move {
                    use execution_engine::resincronizar_cuenta::Pausa;
                    let mut pausa = Pausa::nueva();
                    let mut espera = Pausa::REPOSO;
                    let mut entrega_f1: Option<ConfirmacionRestF1> = None;
                    // V4B (solo medida): cada 60 s, entradas que vetó el puente,
                    // el motivo del veto y los rechazos con fuente, T, E y motivo.
                    let mut ultima_medida = std::time::Instant::now();
                    if let Some(canal) = &control_pulso_f1 {
                        canal.abrir_corrida(ultima_medida);
                    }
                    loop {
                        tokio::time::sleep(espera).await;
                        espera = Pausa::REPOSO;
                        if ultima_medida.elapsed() >= std::time::Duration::from_secs(60) {
                            // El evaluador F1 pide una lectura del servidor en cada ventana y solo
                            // perdona una de cada cien. Va justo antes del pulso y solo a la sombra:
                            // no toca saldo, veto ni pausas. Una operación durante el GET lo anula;
                            // con el motor operando, dos intentos no bastan.
                            if control_pulso_f1.is_some() {
                                let token = oms_rs.snapshot_token();
                                for _ in 0..5 {
                                    if execution_engine::resincronizar_cuenta::comparar_rest_f1(
                                        &puente_rs,
                                        token.generation(),
                                        token.executor().fetch_account_cartera_sombra(),
                                        Pausa::PRIMER_FALLO,
                                    )
                                    .await
                                    {
                                        break;
                                    }
                                }
                            }
                            ultima_medida = std::time::Instant::now();
                            // CARTERA-3a: línea hermana `[CARTERA] 60 s` junto a
                            // la de veto; en F1 `div_ws_rest` es N/D (la
                            // cartera aún no tiene fuente WS propia).
                            {
                                if fase_cartera == FaseCartera::F2 {
                                    // La captura no espera candados. Un pulso perdido deja un hueco de
                                    // dos periodos y tira la corrida: se reintenta un segundo.
                                    let mut foto = capturar_cartera_tel(&puente_rs, &catalogo_rs);
                                    for _ in 0..20 {
                                        if foto.is_some() {
                                            break;
                                        }
                                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                                        foto = capturar_cartera_tel(&puente_rs, &catalogo_rs);
                                    }
                                    let srv = *srv_margin_rs.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some((obs, ticket, marca_idx_ms)) = foto {
                                        telemetry_server::telemetry_log!(
                                            "{}",
                                            mando_cartera(fase_cartera, linea_cartera_60s(obs.as_ref(), srv))
                                        );
                                        emitir_cartera_update_capturada(obs.as_ref(), ticket, marca_idx_ms, srv, "WS");
                                    }
                                } else {
                                    let cat = catalogo_rs.lock().unwrap_or_else(|e| e.into_inner());
                                    let (obs_60, ticket, pulso_en) = if let Some(canal) = &control_pulso_f1 {
                                        puente_rs.observacion_cartera_f1_en_y_emitir(&cat, Instant::now, |sello, foto, corte, incompleta| {
                                            canal.pulso_en(sello, foto, &cat, corte, incompleta);
                                        })
                                    } else {
                                        let pulso_en = Instant::now();
                                        let (obs, ticket) = puente_rs.observacion_cartera_f1_en(&cat, pulso_en);
                                        (obs, ticket, pulso_en)
                                    };
                                    let srv = *srv_margin_rs.lock().unwrap_or_else(|e| e.into_inner());
                                    let marca_indice_ms = cat.filas()
                                        .filter(|fila| fila.recibido_mono <= pulso_en)
                                        .map(|fila| fila.marca_exchange_ms)
                                        .max();
                                    drop(cat);
                                    telemetry_server::telemetry_log!(
                                        "{}",
                                        mando_cartera(fase_cartera, linea_cartera_60s(obs_60.as_ref(), srv))
                                    );
                                    // CARTERA-3b (F1 sombra): CARTERA_UPDATE en el
                                    // mismo ciclo de 60 s (fuente WS: estado vivo
                                    // del puente alimentado por el stream).
                                    emitir_cartera_update_capturada(
                                        obs_60.as_ref(), ticket, marca_indice_ms, srv, "WS",
                                    );
                                }
                            }
                            if fase_cartera == FaseCartera::F2 {
                                let cartera = risk_engine::orchestrator::PortfolioOrchestrator::new(&arena_rs);
                                let minimo = arena_rs.config.min_notional.load(Ordering::Relaxed);
                                telemetry_server::telemetry_log!(
                                    "[CARTERA] operativa 60 s saldo_operable={:.8} margen_largo={:.8} margen_corto={:.8}",
                                    arena_rs.unified_capital.load(Ordering::Acquire),
                                    cartera.available_margin_headroom(true, minimo),
                                    cartera.available_margin_headroom(false, minimo),
                                );
                            }
                            let d = puente_rs.tomar_diagnostico();
                            let rechazos: Vec<String> = d.rechazos.iter().map(|(f, m, n)| format!("{f}/{m}={n}")).collect();
                            telemetry_server::telemetry_log!(
                                "[CAPITAL] veto del puente, 60 s: entradas vetadas riesgo={} oms={}; veto={} motivo={}; rechazos [{}]; ultimo: {}",
                                arena_rs.vetos_capital_riesgo.swap(0, Ordering::Relaxed),
                                arena_rs.vetos_capital_oms.swap(0, Ordering::Relaxed),
                                if d.veta { "si" } else { "no" },
                                d.motivo_veto.unwrap_or("-"),
                                rechazos.join(" "),
                                d.ultimo_rechazo.as_deref().unwrap_or("-")
                            );
                        }
                        if fase_cartera == FaseCartera::F2 {
                            pausa.exito();
                            continue;
                        }
                        // V4E (P1-c, INV-6): ejecutor y sesión del mismo testigo
                        // del OMS; el puente rechaza la lectura si la sesión no
                        // es la de su era, y el saldo y el veto los publica el
                        // publicador del puente (`publicar_capital_de_sesion`).
                        let token = oms_rs.snapshot_token();
                        let executor = Arc::clone(token.executor());
                        let en_entrega = match entrega_f1.as_mut()
                            .map(|entrega| entrega.revisar(&puente_rs, &mut pausa))
                        {
                            Some(EstadoEntregaF1::EnCurso(sello)) => Some(sello),
                            Some(EstadoEntregaF1::Reintentar) => {
                                entrega_f1 = None;
                                espera = pausa.actual();
                                continue;
                            }
                            _ => {
                                entrega_f1 = None;
                                None
                            }
                        };
                        let Some((ticket, falta_cartera)) = puente_rs.plan_rest_f1(
                            token.generation(),
                            en_entrega,
                        ) else {
                            if en_entrega.is_none() {
                                pausa.exito();
                            }
                            continue;
                        };
                        // DEMO_TEL T3 (T3-1): testigo de la lectura (devuelve lo mismo) para
                        // registrar la revisión REST aceptada; no cambia la pasada.
                        let rest_anotada = quantum_engine::demo_tel::LecturaRestAnotada::default();
                        let resultado = execution_engine::resincronizar_cuenta::resincronizar_una_vez_f1_con_ticket(
                            &puente_rs,
                            ticket,
                            token.generation(),
                            async {
                                let (lectura, cartera, recibido) =
                                    executor.fetch_account_cartera_con_recepcion().await?;
                                let lectura = rest_anotada.anotar(
                                    &puente_rs, std::future::ready(Ok(lectura)),
                                ).await?;
                                Ok((lectura, cartera, recibido))
                            },
                            std::time::Duration::from_secs(15),
                            // El publicador del puente ya escribe el espejo con el testigo y el veto.
                            |_| {},
                        ).await;
                        let r = resultado.map(|(obs, evidencia)| {
                            match evidencia {
                                Some(evidencia) if falta_cartera => {
                                    let sello = evidencia.sello();
                                    let (confirmar, resultado) = tokio::sync::oneshot::channel();
                                    let entrega = (
                                        Arc::new(evidencia),
                                        Arc::clone(&executor),
                                        Arc::new(std::sync::Mutex::new(Some(confirmar))),
                                    );
                                    if tx_lectura_f1.send(Some(entrega)).is_ok() {
                                        entrega_f1 = Some(ConfirmacionRestF1 { sello, resultado });
                                    } else {
                                        pausa.fallo();
                                        espera = pausa.actual();
                                        telemetry_server::telemetry_log!(
                                            "[CARTERA] evidencia REST admitida sin consumidor F1"
                                        );
                                    }
                                }
                                Some(_) => pausa.exito(),
                                None => {
                                    pausa.fallo();
                                    espera = pausa.actual();
                                }
                            }
                            obs
                        });
                        if let Some(aviso) = execution_engine::execution_evidence::tomar_aviso_capital() {
                            telemetry_server::telemetry_log!("⚠️ [CAPITAL] {}", aviso);
                        }
                        match &r {
                            Ok(obs) => {
                                rest_anotada.registrar(obs);
                                telemetry_server::telemetry_log!(
                                    "🔄 [CAPITAL] puente resincronizado por REST: saldo ${:.4} · equity ${:.4}",
                                    obs.saldo,
                                    obs.equity
                                );
                            }
                            Err(e) => {
                                pausa.fallo();
                                espera = pausa.actual();
                                telemetry_server::telemetry_log!(
                                    "⚠️ [CAPITAL] resincronización REST sin aplicar ({}); entradas vetadas, cierres disponibles; reintento en {} s",
                                    e.chars().take(300).collect::<String>(),
                                    pausa.actual().as_secs()
                                );
                            }
                        }
                    }
                });
            }
            rt_handle.spawn(async move {
                let mut productor_diario_imm = productor_diario_imm;
                let mut latched = false;
                // 0 ⇒ el primer ciclo guarda el pico aunque no haya subido (`pico_imm.pico_guardado`).
                let mut latency_strikes: u32 = 0;
                // I-3a (Línea I): frescura de la edad medida y avisos estrangulados.
                let reloj_imm = std::time::Instant::now();
                let mut eventos_publicos_previos: u64 = 0;
                let mut ultima_recepcion_feed_ms: Option<u64> = None;
                let mut reconexion_feed_previo_ms: i64 = 0;
                let mut red_negativa_seguida: u32 = 0;
                let mut primer_strike_ms: u64 = 0;
                let mut motivo_ultimo_strike = "";
                let mut aviso_strike = telemetry_server::estrangulador::Estrangulador::new(60_000);
                let mut aviso_stall = telemetry_server::estrangulador::Estrangulador::new(60_000);
                let mut aviso_atraso_local = telemetry_server::estrangulador::Estrangulador::new(60_000);
                let mut aviso_feed_quieto = telemetry_server::estrangulador::Estrangulador::new(60_000);
                let mut aviso_reloj = telemetry_server::estrangulador::Estrangulador::new(600_000);
                // I-10 (N19): el aplanado del disparo que no se completó se
                // reintenta mientras el inmune siga disparado.
                let mut reintento_aplanado =
                    execution_engine::aplanado_inmune::ReintentoAplanado::nuevo();
                // V4L (L-F6): autoria del latch vigente (causa y ambito del disparo).
                let mut autoria_del_latch: Option<execution_engine::aplanado_inmune::AutoriaDelDisparo> = None;
                let mut aviso_aplanado_frenado = AvisosAplanadoInmune {
                    frenado: telemetry_server::estrangulador::Estrangulador::new(60_000),
                    rearme: RearmePicoInmune::default(),
                };
                // KILL1-b: estado del rearme verificado tras LATENCIA (solo demo/testnet).
                let mut gestor_rearme =
                    execution_engine::aplanado_inmune::GestorRearmeLatencia::nuevo();
                let mut disparo_latencia_mono: Option<std::time::Instant> = None;
                let refrescos_rearme = quantum_engine::host_oms::ReintentoTransicion::new();
                let mut motivo_latencia_activo = String::new();
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(
                        execution_engine::aplanado_inmune::PERIODO_CICLO_INMUNE_MS,
                    ))
                    .await;


                    if shutdown_imm.load(Ordering::SeqCst) {
                        // Al terminar la tarea se retira el productor del diario.
                        break;
                    }
                    // F1-011: Comando de rearme explícito por archivo: rearme_frenos.txt
                    let ruta_rearme = std::path::PathBuf::from(quantum_arena::paths::env_data_path("rearme_frenos.txt"));
                    if ruta_rearme.exists() {
                        let _ = std::fs::remove_file(&ruta_rearme);
                        arena_imm.resultado_en_stops.store(0.0, Ordering::Relaxed);
                        arena_imm.pico_en_stops.store(0.0, Ordering::Relaxed);
                        arena_imm.reset_ventana_stops();
                        latched = false;
                        // I-3b (Línea I): tras un disparo por latencia los strikes
                        // quedaban en 3 (el `continue` del latch no los toca); el
                        // primer ciclo tras rearmar volvía a aplanar con una sola
                        // muestra lenta, o con un stall puro, que CERT-M4-H04 excluye.
                        latency_strikes = 0;
                        gestor_rearme.reiniciar_manual();
                        disparo_latencia_mono = None;
                        motivo_latencia_activo.clear();
                        // I-10 (N19): el operador toma el control; si el
                        // disparador sigue, el inmune vuelve a aplanar.
                        let aplanado_pendiente = reintento_aplanado.pendiente();
                        reintento_aplanado.olvidar();
                        let ks_armado = arena_imm.kill_switch_active.load(Ordering::Relaxed);
                        telemetry_server::telemetry_log!(
                            "🛡️ [IMMUNE] Archivo rearme_frenos.txt consumido: frenos en stops rearmados, latch liberado y strikes de latencia a 0.{}{}",
                            if aplanado_pendiente {
                                " Se abandona el aplanado pendiente: las posiciones que no cerró siguen abiertas con la protección del vigilante."
                            } else {
                                ""
                            },
                            if ks_armado {
                                " El kill-switch de arena y ejecutor sigue armado hasta reiniciar."
                            } else {
                                ""
                            }
                        );
                    }

                    // CAPITAL-UNICO V3 (P1.4): la transición cambió de verdad la
                    // cuenta o el venue: el pico pasa al espacio nuevo (nace
                    // vacío si no tiene el suyo; nada ajeno se adopta).
                    // V4J (punto 5): el cambio de espacio se aplica bajo el mutex del puente (el mismo
                    // paso que el relevo y que cada observacion aceptada).
                    if fase_cartera == FaseCartera::F2 {
                        cartera::adoptar_cartera_del_relevo(
                            &puente_imm, &arena_imm, &buzon_imm, &flujos_imm,
                            &mut pico_imm, aplicar_arranque_pico_cartera,
                        );
                    } else {
                        puente_imm.con_equity_del_freno(|_| {
                            let _plano = risk_engine::drawdown::EscrituraDelPlano::abrir(&arena_imm);
                            let espacio_nuevo = buzon_imm.lock().unwrap_or_else(|p| p.into_inner()).take();
                            if let Some(rutas) = espacio_nuevo {
                                // V4J (punto 5): nada del ambito anterior mide el pico nuevo.
                                arena_imm.capital_exchange.store(f64::NAN, Ordering::Release);
                                *flujos_imm.lock().unwrap_or_else(|p| p.into_inner()) =
                                    risk_engine::drawdown::FlujosExternos::default();
                                (pico_imm.pico_ilegible, pico_imm.marca_pendiente) = aplicar_arranque_pico(&arena_imm, &rutas, true);
                                pico_imm.ruta_pico = rutas.pico.clone();
                                pico_imm.ruta_marca = rutas.marca.clone();
                                pico_imm.pico_guardado = 0.0;
                            }
                        });
                    }

                    // CAPITAL-UNICO V4L (L-F6): un latch patrimonial de un ambito que ya no es el
                    // vigente (relevo a otra cuenta o venue) no bloquea al sucesor ni se reintenta
                    // sobre el: el ciclo evalua al sucesor con su propia evidencia. Las causas
                    // globales y el mismo ambito conservan su latch y su reintento.
                    if latched && autoria_del_latch.is_some_and(|a| !a.vigente(&arena_imm)) {
                        let pendiente = reintento_aplanado.pendiente();
                        reintento_aplanado.olvidar();
                        autoria_del_latch = None;
                        latched = false;
                        telemetry_server::telemetry_log!(
                            "🛡️ [IMMUNE] latch patrimonial del ambito anterior relevado: el sucesor se evalua con su evidencia.{}",
                            if pendiente { " El aplanado pendiente del ambito anterior no se reintenta sobre el sucesor." } else { "" }
                        );
                    }
                    if latched {
                        // AB8 (H1): `host_oms::vuelta_del_inmune_disparado` atiende primero el retiro
                        // diario pedido por el cierre (el productor se suelta; lo encolado lo drena el
                        // cierre) y despues corre este reintento, igual que antes. El latch no cambia.
                        quantum_engine::host_oms::vuelta_del_inmune_disparado(&mut productor_diario_imm, async {
                        // I-10 (N19): antes el aplanado que no se completó no
                        // se volvía a intentar. Frenado, se reintenta en cada
                        // ciclo (no envía cierres); tras otro error, con la
                        // espera doble de `ReintentoAplanado`.
                        let ahora_reintento = reloj_imm.elapsed().as_millis() as u64;
                        if reintento_aplanado.toca(ahora_reintento) {
                            // CAPITAL-UNICO V4M (F6): vigencia de la autoria y toma del ejecutor en
                            // UN paso bajo el mutex del relevo. Si el relevo gano antes, el reintento
                            // del ambito anterior no toca al sucesor.
                            let sujeto = execution_engine::aplanado_inmune::sujeto_del_reintento(
                                &puente_imm,
                                &arena_imm,
                                &exec_imm,
                                autoria_del_latch,
                            );
                            if sujeto.is_none() {
                                reintento_aplanado.olvidar();
                                autoria_del_latch = None;
                                latched = false;
                                telemetry_server::telemetry_log!(
                                    "🛡️ [IMMUNE] reintento patrimonial del ambito anterior descartado: el relevo gano antes de tomar el ejecutor; el sucesor no recibe el aplanado."
                                );
                            }
                            if let Some(executor) = sujeto {
                            if matches!(aviso_aplanado_frenado.rearme, RearmePicoInmune::SinPico)
                                && otra_causa_sobrevenida_en_latch(
                                    &puente_imm,
                                    &arena_imm,
                                    &buzon_imm,
                                    &flujos_imm,
                                    &mut pico_imm,
                                    freno_cartera_imm.as_deref().map(|cartera| {
                                        (cartera, &mut aviso_aplanado_frenado.rearme)
                                    }),
                                    (&executor, &exec_imm),
                                )
                            {
                                gestor_rearme.escalar_a_causa_fija();
                                disparo_latencia_mono = None;
                            }
                            aplanado_inmune(
                                &executor,
                                &arena_imm,
                                &mut reintento_aplanado,
                                reloj_imm,
                                &mut aviso_aplanado_frenado,
                            )
                            .await;
                            // El rearme necesita una lectura posterior al ultimo reintento.
                            disparo_latencia_mono =
                                disparo_latencia_mono.map(|_| std::time::Instant::now());
                            }
                        }
                        })
                        .await;
                        if gestor_rearme.activo_por_latencia() {
                            let habilitado = execution_engine::aplanado_inmune::rearme_latencia_habilitado(
                                demo_imm,
                                std::env::var("TG_REARME_LATENCIA").ok().as_deref(),
                            );
                            let ex_rearme = exec_imm.load_full();
                            if !habilitado
                                || otra_causa_sobrevenida_en_latch(
                                    &puente_imm,
                                    &arena_imm,
                                    &buzon_imm,
                                    &flujos_imm,
                                    &mut pico_imm,
                                    freno_cartera_imm.as_deref().map(|cartera| {
                                        (cartera, &mut aviso_aplanado_frenado.rearme)
                                    }),
                                    (&ex_rearme, &exec_imm),
                                )
                            {
                                gestor_rearme.escalar_a_causa_fija();
                                disparo_latencia_mono = None;
                            } else if let Some(t_disp) = disparo_latencia_mono {
                                let requiere_refresco = !reintento_aplanado.pendiente()
                                    && oms_imm
                                        .ultimo_resumen()
                                        .is_none_or(|r| !r.es_listo_sin_pendientes(t_disp))
                                    && !oms_imm.ocupada(&arena_imm);
                                let testigo = if requiere_refresco {
                                    refrescos_rearme.tomar_refresco()
                                } else {
                                    None
                                };
                                if let Some(testigo) = testigo {
                                    let oms_r = Arc::clone(&oms_imm);
                                    let arena_r = Arc::clone(&arena_imm);
                                    rt_rearme_imm.spawn(async move {
                                        let _testigo = testigo;
                                        let _ = oms_r.refresh(&arena_r).await;
                                    });
                                }
                                let lat_thresh_rearme = arena_imm
                                    .config
                                    .latency_ms_panic_threshold
                                    .load(Ordering::Relaxed)
                                    .max(50.0) as u64;
                                let ciclo_sano = ciclo_latencia_sano_para_rearme(
                                    &arena_imm,
                                    lat_thresh_rearme,
                                    &mut eventos_publicos_previos,
                                    latencia_publica_inmune.as_deref(),
                                    || {
                                        let correccion = arena_imm
                                            .server_time_correction_ms
                                            .load(Ordering::Relaxed);
                                        SINCRONIZADOR_NTP.proyeccion_ahora_ms(correccion)
                                    },
                                );
                                let reconciliacion_lista = !reintento_aplanado.pendiente()
                                    && !oms_imm.ocupada(&arena_imm)
                                    && oms_imm
                                        .ultimo_resumen()
                                        .is_some_and(|r| r.es_listo_sin_pendientes(t_disp));
                                let ahora_ciclo_ms = reloj_imm.elapsed().as_millis() as u64;
                                let ntp_en_reloj_ms = SINCRONIZADOR_NTP
                                    .ultimo_acepte_mono()
                                    .and_then(|t_ntp| t_ntp.checked_duration_since(reloj_imm))
                                    .map(|d| d.as_millis() as u64);
                                let ntp_ok = execution_engine::aplanado_inmune::es_ntp_actualizado_en_periodo(
                                    ahora_ciclo_ms,
                                    gestor_rearme.ultimo_disparo_ms(),
                                    ntp_en_reloj_ms,
                                );
                                let sin_otra_causa =
                                    !execution_engine::aplanado_inmune::hay_otra_causa_activa(
                                        &arena_imm,
                                        &ex_rearme,
                                    );
                                if let Some(ciclos_ok) = gestor_rearme.evaluar_ciclo(
                                    habilitado,
                                    ciclo_sano,
                                    reconciliacion_lista,
                                    ntp_ok,
                                    sin_otra_causa,
                                ) {
                                    let rearmado = puente_imm.con_equity_del_freno(|_| {
                                        intentar_rearme_final_latencia(
                                            shutdown_imm.as_ref(),
                                            hay_candado_operador,
                                            || {
                                                oms_imm
                                                    .ultimo_resumen()
                                                    .is_some_and(|r| r.es_listo_sin_pendientes(t_disp))
                                            },
                                            || {
                                                let ex_actual = exec_imm.load_full();
                                                execution_engine::aplanado_inmune::rearmar_solo_latencia(
                                                    &arena_imm,
                                                    &ex_actual,
                                                )
                                            },
                                        )
                                    });
                                    if rearmado == Some(true) {
                                        latched = false;
                                        autoria_del_latch = None;
                                        reintento_aplanado.olvidar();
                                        latency_strikes = 0;
                                        red_negativa_seguida = 0;
                                        primer_strike_ms = 0;
                                        disparo_latencia_mono = None;
                                        quantum_arena::feed_health::clear();
                                        gestor_rearme.confirmar_rearme();
                                        telemetry_server::telemetry_log!(
                                            "🛡️ [SISTEMA INMUNE] REARME VERIFICADO tras LATENCIA: {} ({} ciclos sanos)",
                                            motivo_latencia_activo,
                                            ciclos_ok
                                        );
                                        motivo_latencia_activo.clear();
                                    } else if rearmado == Some(false) {
                                        gestor_rearme.escalar_a_causa_fija();
                                        disparo_latencia_mono = None;
                                    } else {
                                        // Perder la foto reinicia la racha, no convierte el motivo en fijo.
                                        let _ = gestor_rearme.evaluar_ciclo(
                                            habilitado, ciclo_sano, false, ntp_ok, sin_otra_causa,
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // (2) Drawdown sobre pico observado (muestreo 5s).
                    // X-013: mínimo entre plano arena y plano exchange — el
                    // más conservador gobierna la defensa.
                    // CL-132 (R3 de la revisión del PR #62): el host publica el
                    // plano del exchange en el arena y el pico se registra y se
                    // mide con el MISMO capital que usa el riesgo
                    // (`drawdown::capital_del_freno`, el más conservador de los
                    // dos planos). Antes el riesgo subía el pico con el arena y
                    // el host medía con el mínimo: en papel sobre mainnet,
                    // ganar en papel se veía como una caída del saldo real.
                    // CAPITAL-UNICO V3 (P1.3): el lazo del inmune NO espera un GET:
                    // la resincronización REST corre en su propia tarea
                    // (`resincronizador`, arriba). Aquí sólo se lee el puente.
                    // Con la evidencia incompleta, el freno ve la equity
                    // conservada (las pérdidas pasan, las ganancias esperan); sin
                    // saldo de esta era, la última de la era anterior.
                    // V4J (punto 5): lectura de la equity, publicacion de la magnitud y escritura del
                    // pico en UN paso bajo el mutex del puente: un relevo o un cambio de espacio no se
                    // intercala entre la lectura y la escritura. La ruta que se persiste es la del
                    // mismo paso (la escritura del archivo, fuera del mutex).
                    // CAPITAL-UNICO V4N (F2/F5, dictamen V4L :83 y :118): este paso (adopcion del
                    // espacio nuevo, magnitud, pico y revision del plano en UN paso bajo el mutex del
                    // puente; persistencia del pico y de la marca fuera de el) es
                    // `host_oms::paso_del_freno_del_inmune`, la MISMA funcion que ejercitan las pruebas.
                    let (paso_del_freno, atribucion_cartera) = if let Some(cartera) = &freno_cartera_imm {
                        let paso = cartera.paso(
                            &puente_imm, &arena_imm, &buzon_imm, &flujos_imm, &mut pico_imm,
                            aplicar_arranque_pico_cartera,
                        );
                        informar_pico_v5_creado(&paso);
                        (paso.freno, Some((paso.completa, paso.respaldo_rest, paso.desglose)))
                    } else {
                        let paso_del_freno = quantum_engine::host_oms::paso_del_freno_del_inmune(
                            &puente_imm,
                            &arena_imm,
                            &buzon_imm,
                            &flujos_imm,
                            &mut pico_imm,
                            aplicar_arranque_pico,
                        );
                        (paso_del_freno, None)
                    };
                    if let Some(e) = &paso_del_freno.error_de_marca {
                        telemetry_server::telemetry_log!("⚠️ [IMMUNE] no se pudo escribir la marca {}", e);
                    }
                    let (cap, peak_capital, revision_de_la_evidencia, ambito_de_la_evidencia) =
                        (paso_del_freno.cap, paso_del_freno.pico, paso_del_freno.revision, paso_del_freno.ambito);
                    // CL-106 → CL-130 (R1 de la revisión del PR #62): el MISMO
                    // freno duro que el veto de entradas del riesgo. Dispara
                    // cuando la caída de los cierres, contada en stops de SUS
                    // posiciones, llega al cuantil 95 % de la caída máxima en
                    // 200 operaciones con H0 = +0,05 R, o cuando la caída del
                    // capital desde el pico llega a d*. Antes la caída en USD
                    // se dividía por la EWMA del riesgo de las últimas órdenes,
                    // que encoge en una racha perdedora (LH-04): disparaba tras
                    // 13 SL en vez de 31.
                    let freno = risk_engine::drawdown::freno_duro(&arena_imm, peak_capital, cap);
                    // DEMO-B: la guarda diaria observa la MISMA equity y pico de este paso del freno
                    // (abre el dia en el corte UTC y enclava el latch). No toca el freno duro.
                    // CORR-B2: la observacion se ENTREGA al persistidor y el lazo sigue: STOP, freno
                    // duro, kill-switch y aplanado no esperan al mutex diario ni al disco.
                    // CORR-B4: un turno del productor registrado (cupo antes de leer la fase; si el
                    // cierre pidio el retiro, publica este ultimo turno y se suelta). Es
                    // `host_oms::paso_diario_del_inmune`, la MISMA funcion que ejercitan las pruebas.
                    let limite_diario = arena_imm.config.global_max_drawdown.load(Ordering::Relaxed);
                    productor_diario_imm = publicar_diario_del_inmune(
                        productor_diario_imm,
                        cap,
                        peak_capital,
                        limite_diario,
                        atribucion_cartera.map(|(completa, respaldo_rest, _)| (completa, respaldo_rest)),
                        |mut productor_diario_imm| {
                            // Conserva el literal que comprueban CORR-B4 y DEMO-B.
                            #[rustfmt::skip]
                            let _ = quantum_engine::host_oms::paso_diario_del_inmune(
                        &mut productor_diario_imm,
                        cap,
                        peak_capital,
                        limite_diario,
                            );
                            productor_diario_imm
                        },
                    );
                    // Una cuenta liquidada (cap <= 0) debe DISPARAR el sistema
                    // inmune, no desarmarlo: el guard `cap > 0.0` anterior
                    // dejaba todos los frenos apagados exactamente en el único
                    // escenario donde son críticos.
                    let insolvent = cap <= 0.0;
                    let dd_breach = freno.echado();

                    // (3) Latencia: 3 strikes desde el último ciclo con el feed
                    // sano (reglas en I-3a, más abajo).
                    let lat = arena_imm.last_ws_latency_ms.load(Ordering::Relaxed);
                    let lat_thresh = arena_imm
                        .config
                        .latency_ms_panic_threshold
                        .load(Ordering::Relaxed)
                        .max(50.0) as u64;
                    // X-010: la rama incluye el flag global del watchdog —
                    // muerte silenciosa del feed (5s sin datos) cuenta como
                    // strike aunque la última latencia medida estuviera sana.
                    // CERT-M4-H04: el stall flag POR SÍ SOLO ya NO basta para
                    // el strike 3/3 — una desconexión transitoria de red (WS
                    // backoff capped 5s pero DNS+reconnect >15s) convertía
                    // en flatten-all-at-market en el peor spread. Ahora el
                    // stall cuenta strike SÓLO si la latencia MEDIDA también
                    // está breach (evidencia de degradación real, no sólo
                    // transport). El flag puro genera WARNING, no strike.
                    let stalled = quantum_arena::feed_health::is_stalled();
                    // I-3a (Línea I): los strikes se cuentan con la componente
                    // red+reloj de la edad (I-2b), vía
                    // `data_ingest::edad_feed::ciclo_strikes`. Frente a
                    // CERT-M4-H04 cambian dos cosas y ninguna suma un strike que
                    // antes no se sumara: si el exceso de edad viene de la cola
                    // local (red+reloj ≤ umbral/2) los strikes se conservan en
                    // vez de sumar, porque un atraso del consumidor no se arregla
                    // aplanando a mercado (el núcleo bloquea ENTRADAS con la edad
                    // total); y sin eventos públicos nuevos desde el ciclo
                    // anterior se conservan en vez de reiniciarse, porque la
                    // muestra es la del último evento, congelada.
                    let red = arena_imm.last_ws_red_reloj_ms.load(Ordering::Relaxed);
                    let espera_local = arena_imm.last_ws_espera_local_ms.load(Ordering::Relaxed);
                    let deriva = arena_imm.deriva_reloj_pared_ms.load(Ordering::Relaxed);
                    let eventos_publicos = arena_imm.ws_eventos_publicos.load(Ordering::Relaxed);
                    let muestra_publica = latencia_publica_inmune.as_ref().and_then(|muestra| {
                        *muestra.lock().unwrap_or_else(|e| e.into_inner())
                    });
                    let edad_acotada = muestra_publica.and_then(|muestra| {
                        let actual = SINCRONIZADOR_NTP.evidencia_proyeccion()?;
                        muestra.edad_vigente(actual, Instant::now())
                    });
                    let eventos_publicos = if latencia_publica_inmune.is_some() {
                        muestra_publica.map_or(0, |muestra| muestra.secuencia)
                    } else {
                        eventos_publicos
                    };
                    let feed_avanza = eventos_publicos != eventos_publicos_previos;
                    eventos_publicos_previos = eventos_publicos;
                    let ahora_imm = reloj_imm.elapsed().as_millis() as u64;
                    // En modo acotado, el silencio se mide desde la recepcion
                    // local o la reconexion. Una correccion puntual no vuelve
                    // a fechar el ultimo evento publico.
                    let reconexion_ms =
                        arena_imm.last_ws_reconexion_srv_ms.load(Ordering::Relaxed);
                    if feed_avanza {
                        ultima_recepcion_feed_ms = Some(ahora_imm);
                    }
                    if reconexion_ms != reconexion_feed_previo_ms {
                        reconexion_feed_previo_ms = reconexion_ms;
                        ultima_recepcion_feed_ms = Some(ahora_imm);
                    }
                    let edad_actual_ms = if !feed_avanza {
                        let ultimo_evento_ms =
                            arena_imm.last_ws_event_time_ms.load(Ordering::Relaxed);
                        let referencia_ms = if ultimo_evento_ms > 0 {
                            ultimo_evento_ms
                        } else {
                            reconexion_ms
                        };
                        let ahora_srv = if latencia_publica_inmune.is_none() {
                            let corr_ntp =
                                arena_imm.server_time_correction_ms.load(Ordering::Relaxed);
                            SINCRONIZADOR_NTP.proyeccion_ahora_ms(corr_ntp)
                        } else {
                            None
                        };
                        edad_feed_silencioso(
                            ahora_srv,
                            referencia_ms,
                            ahora_imm,
                            ultima_recepcion_feed_ms,
                        )
                    } else {
                        None
                    };
                    let ciclo = if latencia_publica_inmune.is_some() && feed_avanza {
                        data_ingest::edad_feed::ciclo_strikes_acotado(
                            edad_acotada,
                            lat_thresh,
                            stalled,
                            !feed_avanza,
                        )
                    } else {
                        data_ingest::edad_feed::ciclo_strikes_con_edad_actual(
                            red,
                            espera_local,
                            lat_thresh,
                            stalled,
                            !feed_avanza,
                            edad_actual_ms,
                        )
                    };
                    let (red, espera_local, lat) = edad_acotada.map_or(
                        (red, espera_local, lat),
                        |edad| {
                            let maxima = edad.maxima;
                            (maxima.red_reloj_ms, maxima.espera_local_ms.max(0) as u64, maxima.total_ms.max(0) as u64)
                        },
                    );
                    let strikes_previos = latency_strikes;
                    latency_strikes = ciclo.aplicar(strikes_previos);
                    let conserva = ciclo == data_ingest::edad_feed::CicloStrikes::Conserva;
                    if latency_strikes > strikes_previos {
                        if strikes_previos == 0 {
                            primer_strike_ms = ahora_imm;
                        }
                        motivo_ultimo_strike = ciclo.motivo();
                        if let Some(n) = aviso_strike.admitir(ahora_imm) {
                            telemetry_server::telemetry_log!(
                                "⚠️ [IMMUNE] Strike de latencia {}/3: {} (red+reloj {}ms, umbral {}ms, cola local {}ms, stall {}, eventos públicos nuevos {}). (+{} avisos suprimidos)",
                                latency_strikes,
                                motivo_ultimo_strike,
                                red,
                                lat_thresh,
                                espera_local,
                                stalled,
                                feed_avanza,
                                n
                            );
                        }
                    }
                    let reloj_sin_evidencia = latencia_publica_inmune.is_some() && edad_acotada.is_none();
                    if reloj_sin_evidencia && conserva {
                        if let Some(n) = aviso_feed_quieto.admitir(ahora_imm) {
                            telemetry_server::telemetry_log!(
                                "⚠️ [IMMUNE] Reloj sin evidencia vigente para el último evento público: {} strikes conservados. (+{} avisos suprimidos)",
                                latency_strikes,
                                n
                            );
                        }
                    }
                    if !reloj_sin_evidencia && stalled && latency_strikes == 0 {
                        // stall puro: warning sin strike (transport, no datos)
                        if let Some(n) = aviso_stall.admitir(ahora_imm) {
                            telemetry_server::telemetry_log!(
                                "⚠️ [IMMUNE] WS stalled pero red+reloj OK ({}ms) — strike NO aplicado (sólo transport). (+{} avisos suprimidos)",
                                red,
                                n
                            );
                        }
                    }
                    if conserva && !feed_avanza && !stalled && eventos_publicos > 0 && !reloj_sin_evidencia {
                        if let Some(n) = aviso_feed_quieto.admitir(ahora_imm) {
                            telemetry_server::telemetry_log!(
                                "⚠️ [IMMUNE] Sin eventos públicos nuevos en 5 s: la edad medida es la del último evento (red+reloj {}ms, cola local {}ms); {} strikes conservados. (+{} avisos suprimidos)",
                                red,
                                espera_local,
                                latency_strikes,
                                n
                            );
                        }
                    }
                    let posible_red_media = edad_acotada.is_some_and(|edad| {
                        u64::try_from(edad.maxima.red_reloj_ms).unwrap_or(0) > lat_thresh / 2
                    });
                    if conserva && feed_avanza && !stalled && !reloj_sin_evidencia && !posible_red_media {
                        // Con el feed avanzando y sin stall, conservar sólo
                        // ocurre con la edad por encima del umbral y red+reloj
                        // por debajo de su mitad: el exceso es de la cola local.
                        if let Some(n) = aviso_atraso_local.admitir(ahora_imm) {
                            telemetry_server::telemetry_log!(
                                "⚠️ [IMMUNE] Atraso local: el dato espera {} ms en la cola (edad {} ms > umbral {} ms) con red+reloj {} ms (deriva del reloj {} ms). Este atraso no suma strikes ({} conservados): el núcleo bloquea entradas con datos viejos y las piernas protectoras siguen en el exchange. (+{} avisos suprimidos)",
                                espera_local,
                                lat,
                                lat_thresh,
                                red,
                                deriva,
                                latency_strikes,
                                n
                            );
                        }
                    }
                    // Una red negativa es físicamente imposible: delata error de
                    // reloj, que hasta I-5 sube en silencio el umbral efectivo.
                    red_negativa_seguida = if !reloj_sin_evidencia && feed_avanza && red < 0 {
                        red_negativa_seguida.saturating_add(1)
                    } else {
                        0
                    };
                    if red_negativa_seguida >= 3 {
                        if let Some(n) = aviso_reloj.admitir(ahora_imm) {
                            telemetry_server::telemetry_log!(
                                "⚠️ [IMMUNE] red+reloj negativo sostenido ({} ms, deriva del reloj de pared {} ms): error de reloj de al menos {} ms, que sube en al menos esa cifra el umbral efectivo de los strikes (I-5). (+{} avisos suprimidos)",
                                red,
                                deriva,
                                red.unsigned_abs(),
                                n
                            );
                        }
                    }
                    let lat_breach = latency_strikes >= 3;

                    if insolvent || dd_breach || lat_breach {
                        let reason = if insolvent {
                            format!(
                                "cuenta INSOLVENTE/LIQUIDADA (capital {:.4} <= 0) — recuperación sobre cuenta sin fondos deshabilitada",
                                cap
                            )
                        } else if dd_breach {
                            // V4J (F8): sin politica de ajuste por flujos, un retiro no se
                            // etiqueta como perdida de mercado: la linea lo atribuye.
                            let flujos = flujos_imm.lock().unwrap_or_else(|p| p.into_inner());
                            match flujos.origen_de_la_caida() {
                                risk_engine::drawdown::OrigenDeLaCaida::Patrimonio => format!("drawdown: {freno}"),
                                risk_engine::drawdown::OrigenDeLaCaida::FlujoIncierto => format!(
                                    "drawdown: {freno}; atribucion: {} flujo(s) externo(s) incierto(s), neto {:.8} USDT, sin politica de ajuste (no se etiqueta como perdida de mercado; pico y freno se conservan)",
                                    flujos.cantidad(),
                                    flujos.neto_incierto()
                                ),
                            }
                        } else {
                            format!(
                                "{} strikes de latencia en {} s, el último por {} (red+reloj {}ms, umbral {}ms, edad total {}ms, cola local {}ms, deriva del reloj {}ms)",
                                latency_strikes,
                                ahora_imm.saturating_sub(primer_strike_ms) / 1_000,
                                motivo_ultimo_strike,
                                red,
                                lat_thresh,
                                lat,
                                espera_local,
                                deriva
                            )
                        };
                        // V4K (F6): una decision PATRIMONIAL (insolvencia o drawdown) formada con la
                        // evidencia de un ambito no aplica sus efectos en otro: si entre la captura
                        // (arriba, bajo el mutex del puente) y aqui un relevo cambio de cuenta o venue,
                        // se descarta y el ciclo siguiente decide con la evidencia del sucesor. El
                        // candado del operador y la latencia no dependen del ambito.
                        // V4L (L-F6): la autoria se encapsula y sus EFECTOS locales (kill-switch de la
                        // arena y del ejecutor, causa registrada) se comprometen en el mismo paso que
                        // la comprobacion del ambito, bajo el mutex del relevo
                        // (`aplanado_inmune::comprometer_disparo`): un relevo posterior ve la causa y
                        // no la exporta al sucesor; el reintento solo corre en el ambito del disparo.
                        let patrimonial = !lat_breach;
                        let Some((executor, autoria)) = puente_imm.con_equity_del_freno(|_| {
                            execution_engine::aplanado_inmune::marcar_causa_del_disparo(
                                &arena_imm,
                                false,
                                insolvent,
                                dd_breach,
                                lat_breach,
                            );
                            execution_engine::aplanado_inmune::comprometer_disparo(
                                &arena_imm,
                                || exec_imm.load_full(),
                                patrimonial.then_some(ambito_de_la_evidencia),
                            )
                        }) else {
                            telemetry_server::telemetry_log!(
                                "🛡️ [IMMUNE] decision patrimonial del ambito anterior descartada tras un relevo ({}): se reevalua con la evidencia del sucesor.",
                                reason
                            );
                            continue;
                        };
                        // V4L (L-F6): la linea ACTIVADO sale tras adquirir el efecto.
                        telemetry_server::telemetry_log!(
                            "🚨 [SISTEMA INMUNE] ACTIVADO: {}. Kill-switch ARMADO + aplanado total.{}",
                            reason,
                            match autoria.ambito_patrimonial {
                                Some(a) => format!(" Causa patrimonial del ambito {a} (evidencia de la revision {revision_de_la_evidencia} del plano): no se exporta a otra cuenta o venue."),
                                None => String::new(),
                            }
                        );
                        if let Some((_, respaldo, desglose)) = atribucion_cartera.filter(|_| insolvent || dd_breach) {
                            let origen = if respaldo && (insolvent || freno.por_capital()) {
                                "REST_TOTAL_MARGIN_BREACH"
                            } else {
                                "EQUITY_CARTERA"
                            };
                            if let Some(d) = desglose {
                                let pnl = if d.pnl_trading.is_finite() {
                                    format!("{:.8}", d.pnl_trading)
                                } else {
                                    "N/D".to_string()
                                };
                                telemetry_server::telemetry_log!(
                                    "[CARTERA] IMMUNE_TRIGGER origen={} pnl_trading={} reval_colateral={:.8} flujo_externo={:.8}",
                                    origen, pnl, d.reval_colateral, d.flujo_externo
                                );
                            } else {
                                telemetry_server::telemetry_log!("[CARTERA] IMMUNE_TRIGGER origen={}", origen);
                            }
                        }
                        // DEMO_TEL (T1, IMMUNE_TRIGGER): solo registro; el freno y el pico no
                        // se tocan (T7). T2: cada dato con su nombre real y su plano, todos
                        // calculados ANTES de la decisión de este ciclo (sin relecturas del
                        // arena ni del puente, sin búsqueda de símbolo). El
                        // disparo es de cuenta (`alcance=CUENTA`); la equity del freno ausente
                        // queda AUSENTE (no se sustituye por otro plano); la revisión de esa
                        // equity no está en alcance aquí: N/D.
                        // C3 (decisión del coordinador D1-D3): la línea sale SOLO con el disparo
                        // ya comprometido por `aplanado_inmune::comprometer_disparo` (arriba, bajo
                        // el mutex del puente), junto a la línea ACTIVADO; si un relevo descarta la
                        // decisión (`continue`), no hay ACTIVADO ni IMMUNE_TRIGGER. El host ya no
                        // arma el kill-switch: el emisor sólo usa valores ya capturados.
                        let ts_imm = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_millis() as u64;
                        let motivo_imm = if insolvent {
                            "INSOLVENTE"
                        } else if dd_breach {
                            "DRAWDOWN"
                        } else {
                            "LATENCIA"
                        };
                        // T3 (T3-5): el mismo emisor que prueba `demo_tel_lines_contract.rs`
                        // (`quantum_engine::demo_tel::emitir_immune_trigger`): planos con código
                        // corto y dominio acotado, para que la línea entera quepa en el logger
                        // acotado. La equity del freno no finita sigue siendo AUSENTE (NaN).
                        // C3 (D3): en V4 el `cap` del paso ES la equity del puente publicada como
                        // magnitud del freno: `host_oms::paso_del_freno_del_inmune` (host_oms.rs
                        // :1463-1471) guarda `equity` del puente en `capital_exchange` y toma
                        // `cap = capital_del_freno(arena)` en el mismo paso bajo el mutex. Con el
                        // libro derivado (`dimensionable_derivado`) es esa equity tal cual
                        // (drawdown.rs:421-428); sin él, `capital_del_freno` la acota por
                        // `unified_capital`. No hay otra lectura del puente para la telemetría.
                        let equity_del_freno_imm = if cap.is_finite() { cap } else { f64::NAN };
                        quantum_engine::demo_tel::emitir_immune_trigger(&quantum_engine::demo_tel::DisparoInmune {
                            ts_ms: ts_imm,
                            motivo: motivo_imm,
                            freno_capital: cap,
                            peak_capital,
                            equity_del_freno: equity_del_freno_imm,
                            caida_capital_pct: freno.caida_capital * 100.0,
                            tope_capital_pct: freno.tope_capital * 100.0,
                            operator_lock: false,
                            insolvent,
                            dd_breach,
                            lat_breach,
                            latency_strikes,
                        });
                        autoria_del_latch = Some(autoria);
                        aviso_aplanado_frenado.rearme = RearmePicoInmune::para_disparo(
                            fase_cartera, insolvent || freno.por_capital(), &paso_del_freno.ruta_del_pico,
                        );
                        // I-10 (N19): el aplanado (CL-44b) en `aplanado_inmune`,
                        // que deja anotado si hay que reintentarlo.
                        aplanado_inmune(
                            &executor,
                            &arena_imm,
                            &mut reintento_aplanado,
                            reloj_imm,
                            &mut aviso_aplanado_frenado,
                        )
                        .await;
                        latched = true;
                        let ahora_disp_mono = std::time::Instant::now();
                        let ahora_disp_ms = reloj_imm.elapsed().as_millis() as u64;
                        let solo_latencia_efectivo = lat_breach
                            && !insolvent
                            && !dd_breach
                            && !pico_imm.pico_ilegible
                            && !execution_engine::aplanado_inmune::hay_otra_causa_activa(
                                &arena_imm,
                                &executor,
                            );
                        if let Some((conteo, limite)) =
                            gestor_rearme.registrar_disparo(solo_latencia_efectivo, ahora_disp_ms)
                        {
                            execution_engine::aplanado_inmune::marcar_lock_fijo(
                                &arena_imm,
                                &executor,
                            );
                            telemetry_server::telemetry_log!(
                                "🚨 [SISTEMA INMUNE] Limite de disparos por LATENCIA alcanzado ({}/{} en {} min): rearme automatico bloqueado hasta reiniciar.",
                                conteo,
                                limite,
                                execution_engine::aplanado_inmune::VENTANA_LIMITE_LATENCIA_MS
                                    / 60_000,
                            );
                        }
                        if solo_latencia_efectivo && !gestor_rearme.bloqueado_por_limite() {
                            disparo_latencia_mono = Some(ahora_disp_mono);
                            motivo_latencia_activo = reason;
                        } else {
                            disparo_latencia_mono = None;
                            motivo_latencia_activo.clear();
                        }
                    }
                }
                let _ = pico_apagado_tx.send(pico_imm);
            });
        }

        // Update fees dynamically
        arena_real.config.live_maker_fee.store(live_maker, Ordering::Relaxed);
        arena_real.config.live_taker_fee.store(live_taker, Ordering::Relaxed);
        arena_real.server_time_offset_ms.store(ntp_offset_ms, Ordering::Relaxed);

        // Inject arena into OrderExecutor
        exec.load().arena.store(Some(Arc::clone(&arena_real)));

        // Spawn NTP Synchronizer for live timestamp drift correction
        // HOST-016 — vía spawn_ntp_synchronizer: guardia de generación que
        // garantiza UN solo loop NTP vivo a la vez.
        spawn_ntp_synchronizer(
            &rt_handle_for_thread,
            Arc::new(exec.load().client().clone()),
            Arc::clone(&arena_real),
            ventana_rtt_min,
        );

        // C-02 (Ola Ω57): Feed Spot-Futuro en vivo para StatArb y SDE continua OU
        // CORR-A1: la decision Spot es la del perfil sellado (`transportes_perfil`): en Testnet no
        // arranca (sin host Spot canonico; el nucleo se abstiene sin spot).
        let arranque_spot = data_pipeline::start_spot_feed_sync(
            &rt_handle_for_thread,
            Arc::clone(&arena_real),
            Arc::clone(&omni_state_hot),
            symbols_clone.clone(),
            quantum_engine::transportes_perfil::decision_spot_del_perfil(&contexto_arranque),
        );
        telemetry_server::telemetry_log!("📡 [SPOT-FEED] {:?}", arranque_spot);

        // Reality Physics: Shadow Simulator uses identical dynamic fees extracted from exchange

        // Phase 17: Apply Genotype Object Directly
        telemetry_server::telemetry_log!("🧬 [GENOMA] Applying Active Genome to Unified Core...");
        initial_genome.apply_to_arena(&arena_real);

        // FASE 5 (ADOPCIÓN DE ESTADO: Recuperar posiciones abiertas tras caída)
        telemetry_server::telemetry_log!("========================================================");
        telemetry_server::telemetry_log!("🔍 [FASE 5] ADOPCIÓN DE ESTADO (RECONCILIACIÓN DE POSICIONES)");
        telemetry_server::telemetry_log!("========================================================");
        let control_liquidacion = Arc::new(ControlLiquidacion {
            reponer: matches!(std::env::var("TG_STOP_ANTES_DE_LIQUIDAR").as_deref(), Ok("1")),
            ..Default::default()
        });
        let control_altas = Arc::clone(&control_liquidacion);
        // Si se desconoce la exposición, tampoco se sabe qué pares se pueden olvidar.
        if let Some(filas) = &restored_positions {
            let abiertas = filas.iter().map(|p| (p.symbol.as_str(), p.is_long))
                .chain(riesgos_arranque.iter().map(|p| (p.symbol.as_str(), p.is_long()))).collect();
            compact_position_journal(&quantum_arena::paths::env_data_path("position_journal.jsonl"), &abiertas, riesgos_leidos);
        }
        let positions_snapshot_ok = restored_positions.is_some();
        let restored_positions = restored_positions.unwrap_or_default();
        if !positions_snapshot_ok && !exec.load().is_paper_trading() {
            telemetry_server::telemetry_log!("🚨 [RECONCILIATION] Fallaron ambas consultas de posiciones iniciales. Exposición remota es DESCONOCIDA (fail-closed). oms_reconciled=FALSE. Trading BLOQUEADO hasta snapshot exitoso en segundo plano.");
        } else if !privada {
            telemetry_server::telemetry_log!("[BOOT_OMS] Papel local sin posiciones iniciales.");
        } else if restored_positions.is_empty() {
            telemetry_server::telemetry_log!("🔍 [RECONCILIATION] Confirmado: Cero posiciones abiertas en Binance. Arena inicializada limpia.");
            telemetry_server::telemetry_log!("🔒 [BOOT_OMS] Posiciones vacías observadas; falta confirmar también órdenes abiertas de esta sesión.");
        } else {
            telemetry_server::telemetry_log!("🔍 [RECONCILIATION] Detectadas {} posiciones abiertas en Binance API:", restored_positions.len());
            let mut all_positions_adopted = true;
            let exec_restore = Arc::clone(&exec);
            for pos in &restored_positions {
                telemetry_server::telemetry_log!("   👉 Símbolo activo en exchange: {} (Qty: {})", pos.symbol, pos.qty);
                // LG-28: el universo del bootloader puede tener más símbolos que
                // ranuras del arena (MAX_COINS); un índice fuera de rango iba a
                // `coins[coin_idx]` y abortaba la adopción.
                if let Some(&coin_idx) = symbol_to_id
                    .get(&pos.symbol)
                    .filter(|&&i| i < arena_real.coins.len())
                {
                    let now_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64;
                    // La palanca debe proceder de la misma fila que la exposición.
                    let margen = execution_engine::reconciliation::margen_de_posicion(
                        pos.qty, pos.entry_price, pos.leverage,
                    );
                    // CL-16: cada pierna en su PROPIA ranura libre; el margen
                    // sólo se reserva si la apertura se aceptó. Antes se
                    // escribía siempre en `positions.position` (en hedge la
                    // segunda pierna pisaba a la primera y su margen quedaba
                    // fugado en used_margin) y se reservaba antes de abrir.
                    let adopted_slot = execution_engine::reconciliation::adoptar_en_ranura_libre(
                        &arena_real.coins[coin_idx].positions,
                        pos.is_long,
                        pos.entry_price,
                        pos.qty.abs(),
                        margen.unwrap_or_default(),
                        // #595: edad honesta — updateTime del exchange (cota
                        // inferior), no el arranque del proceso. 0/desconocido
                        // o reloj adelantado → cae a now.
                        if pos.update_time > 0 && pos.update_time <= now_ms {
                            pos.update_time
                        } else {
                            now_ms
                        },
                    );
                    if let Some(slot) = adopted_slot {
                        if let Some(calculated_margin) = margen {
                            arena_real.used_margin.fetch_add(calculated_margin, Ordering::Relaxed);
                            telemetry_server::telemetry_log!("   ✅ {} adoptada en ranura {}, margen reservado ${} a {}x", pos.symbol, slot, calculated_margin, pos.leverage);
                        } else {
                            quantum_arena::protection_health::mark_dirty();
                            telemetry_engine::telemetry_err!("[FASE 5] {} adoptada en ranura {}, margen pendiente de positionRisk", pos.symbol, slot);
                        }
                    } else {
                        all_positions_adopted = false;
                        quantum_arena::protection_health::mark_dirty();
                        telemetry_engine::telemetry_err!(
                            "🚨 [FASE 5] {} {}: sin ranura libre o entrada no adoptable (px {}, qty {}) — no se reserva margen; la protección remota se re-arma igual",
                            pos.symbol,
                            if pos.is_long { "LONG" } else { "SHORT" },
                            pos.entry_price,
                            pos.qty
                        );
                    }

                    // B2.7 — RECUPERACIÓN DE CONTEXTO (directriz del operador):
                    // qué τ y qué predicción ML seguían esta posición vive en
                    // el diario de entrada; sin él, la re-protección caería al
                    // ancla rápida (τ=0) perdiendo el rigor espectral.
                    let ctx = recover_position_context(&pos.symbol, pos.is_long);
                    // B3.14 — la posición adoptada EXISTE en el exchange:
                    // sus cierres contabilizan.
                    if let (Some(c), Some(slot)) = (arena_real.coins.get(coin_idx), adopted_slot) {
                        c.positions
                            .get_slot(slot)
                            .exchange_confirmed
                            .store(true, Ordering::Relaxed);
                    }
                    if let Some(rc) = &ctx {
                        if let (Some(c), Some(slot)) = (arena_real.coins.get(coin_idx), adopted_slot) {
                            c.positions.get_slot(slot).entry_tau_ms.store(rc.tau_ms, Ordering::Relaxed);
                        }
                        telemetry_server::telemetry_log!(
                            "   🧠 [CONTEXTO] {} {}: τ_entrada={}ms ({}), ml_entrada={:.3}, edad {:.1}h",
                            pos.symbol,
                            if pos.is_long { "LONG" } else { "SHORT" },
                            rc.tau_ms,
                            format_tau(rc.tau_ms as f64),
                            rc.ml,
                            rc.age_hours
                        );
                    } else {
                        telemetry_server::telemetry_log!(
                            "   ⚠️ [CONTEXTO] {} sin registro en el diario — τ ancla rápida",
                            pos.symbol
                        );
                    }
                    // FIX #348 → B1.2: re-armar protección remota para
                    // posiciones restauradas. AHORA: curvas del genoma
                    // (HorizonCurve) evaluadas en la τ RECUPERADA — el rigor
                    // matemático completo: la curva evolucionada por SA sobre
                    // backtest, decidida por el espectro que motivó la entrada.
                    // Sin diario ⇒ piso espectral (ancla rápida = mínimo de la
                    // curva por construcción: conservador por diseño).
                    let pos_sym = pos.symbol.clone();
                    let pos_is_long = pos.is_long;
                    let pos_qty = pos.qty.abs();
                    let pos_entry = pos.entry_price;
                    let exec_oco = Arc::clone(&exec_restore);
                    let arena_restore = Arc::clone(&arena_real);
                    let riesgo = riesgos_arranque.iter()
                        .find(|p| p.symbol == pos_sym && p.is_long() == pos_is_long).cloned();
                    let control_restore = Arc::clone(&control_liquidacion);
                    let recovered_tau = ctx.as_ref().map(|c| c.tau_ms).unwrap_or(0);

                    rt_handle.spawn(async move {
                        // I-14 (N44): sin leer las piernas o el filtro no se
                        // coloca nada, y con una colocación frenada la pierna
                        // no salió; la posición queda para el vigilante. Una
                        // colocación rechazada o ambigua espera, como en sus
                        // auditorías, a la nominal.
                        if let Ok(ProtectionAudit {
                            sin_filtro: Some(e),
                            ..
                        })
                        | Ok(ProtectionAudit {
                            colocacion_frenada: Some(e),
                            ..
                        })
                        | Err(e) = ensure_position_protected(
                            &exec_oco.load(),
                            &arena_restore,
                            PosicionAProteger {
                                symbol: &pos_sym,
                                is_long: pos_is_long,
                                qty: pos_qty,
                                entry_price: pos_entry,
                                riesgo: riesgo.as_ref(),
                                consulta: consulta_arranque,
                                control: &control_restore,
                                entry_tau_ms: recovered_tau,
                            },
                            "RESTORE",
                        )
                        .await
                        {
                            telemetry_engine::telemetry_err!(
                                "⚠️ [RESTORE] {} {}: protección sin re-armar ({}); la audita el vigilante",
                                pos_sym,
                                if pos_is_long { "LONG" } else { "SHORT" },
                                e
                            );
                            quantum_arena::protection_health::mark_dirty();
                        }
                    });
                } else {
                    // LG-28: una posición del exchange sin ranura (símbolo fuera
                    // del universo o índice ≥ MAX_COINS) no se adopta; antes se
                    // saltaba en silencio. Que quede dicho y que el vigilante
                    // la audite. Su margen no entra en `used_margin`.
                    all_positions_adopted = false;
                    telemetry_engine::telemetry_err!(
                        "[FASE 5] posición en {} (qty {}) sin ranura en el arena: no adoptada; margen no reservado",
                        pos.symbol,
                        pos.qty
                    );
                    quantum_arena::protection_health::mark_dirty();
                }
            }
            if all_positions_adopted {
                telemetry_server::telemetry_log!("🔒 [FASE 5] Posiciones adoptadas; autorización pendiente del snapshot conjunto posiciones + órdenes abiertas.");
            } else {
                telemetry_engine::telemetry_err!(
                    "🚨 [FASE 5] ADVERTENCIA CRÍTICA: Hay posiciones remotas no adoptadas en la arena. oms_reconciled permanece en FALSE (fail-closed) para prevenir sobremargen."
                );
            }
        }

        async fn actualizar_tramos(
            oms: &quantum_engine::host_oms::OmsSession,
            puente: &execution_engine::puente_cuenta::PuenteCuenta,
            arena: &quantum_arena::GlobalArena,
        ) {
            let era = puente.era();
            let token = oms.snapshot_token();
            let tablas = token.executor().descargar_tramos().await.map(Arc::new).unwrap_or_else(|_| {
                telemetry_engine::telemetry_err!("[MARGEN] sin actualización, sigue la última tabla o la tasa de respaldo");
                arena.tramos_mantenimiento.load_full().unwrap_or_default()
            });
            // El relevo también toma el candado del puente. Una respuesta tardía no cruza cuentas.
            let _ = puente.con_era_vigente(era, |_| {
                arena.tramos_mantenimiento.store(Some(tablas));
            });
        }
        rt_handle.block_on(actualizar_tramos(&oms_session, &puente_cuenta, &arena_real));
        let inicio_tramos = Instant::now();
        // Same production operation is used at boot, periodically and after executor replacement.
        // No positions-only shortcut can authorize a live session.
        let boot_oms = rt_handle.block_on(oms_session.refresh(&arena_real));
        telemetry_server::telemetry_log!("🧾 [BOOT_OMS] Resultado de snapshot conjunto: {:?}", boot_oms);

        // IGN-01: la evidencia de ignición se construyó antes del primer
        // snapshot OMS, así que en cuenta viva `oms_reconciled` era false y
        // el veredicto inicial rechaza con `oms_no_reconciliado` aunque el
        // resto de la evidencia esté completa. Ahora que `refresh` ya corrió,
        // si Darwin sigue sin aprobar se reevalúa con la MISMA función de
        // evidencia y el MISMO `aprueba_darwin` (mínimo 500, métricas de
        // fase 4); el bypass auditable queda sólo en la evaluación inicial.
        // En papel el OMS listo permite operar localmente, sin acreditar conciliación remota.
        if !darwin_approved_ignicion.load(Ordering::Relaxed) {
            let evidencia_oms = construir_evidencia_ignicion(
                klines_por_simbolo,
                venue_evidencia,
                entrenamiento_fase4,
                privada && oms_reconciled_ignicion.load(Ordering::Relaxed),
            );
            match evidencia_oms.aprueba_darwin() {
                god_engine_core::evidencia_ignicion::VeredictoDarwin::Aprobado => {
                    telemetry_server::telemetry_log!(
                        "✅ [IGNICIÓN] reevaluación tras el OMS: Darwin APROBADO por evidencia"
                    );
                    darwin_approved_ignicion.store(true, Ordering::Relaxed);
                }
                god_engine_core::evidencia_ignicion::VeredictoDarwin::Rechazado(razon) => {
                    telemetry_server::telemetry_log!(
                        "🛑 [IGNICIÓN] reevaluación tras el OMS: Darwin sigue RECHAZADO ({})",
                        razon
                    );
                }
            }
        }

        let arena_telemetry = Arc::clone(&arena_real);
        let telemetry_tx_for_server = telemetry_tx.clone();
        rt_handle.spawn(async move {
            telemetry_server::start_telemetry_server(arena_telemetry, telemetry_tx_for_server).await;
        });

        let (tx_real, rx_real) = std::sync::mpsc::channel();
        // X-020 (REHAB-6): canal tx_shadow ELIMINADO — su receptor jamás se
        // drenaba: cada re-entrenamiento encolaba una NN completa (54→64→32)
        // para siempre, leak de heap ilimitado en la máquina de 16GB.

        let rt_for_darwin = rt_handle.clone();

        // La evaluación de Warmup en hilo separado fue removida para centralizar la orquestación en el PhaseOrchestrator del motor HFT, evitando colisiones.

        // Spawn Auto-Evolucion (Model Watcher)
        rt_for_darwin.spawn(async move {
            telemetry_server::telemetry_log!("🧠 [MODEL WATCHER] Escaneando mutaciones en models/DarkAlpha_BTCUSDT.json cada 10s...");
            let mut last_mtime = std::time::SystemTime::UNIX_EPOCH;
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                if let Ok(metadata) = std::fs::metadata("models/DarkAlpha_BTCUSDT.json") {
                    if let Ok(mtime) = metadata.modified() {
                        if mtime > last_mtime {
                            last_mtime = mtime;
                            if let Ok(model) = dark_alpha_engine::DarkAlphaEngine::load_json("models/DarkAlpha_BTCUSDT.json") {
                                telemetry_server::telemetry_log!("🧬 [MODEL WATCHER] Nueva genetica detectada. Desplegando en Zero-Copy...");
                                let _ = tx_real.send(model);
                            }
                        }
                    }
                }
            }
        });

        let rt_for_gc = rt_handle.clone();
        rt_for_gc.spawn(async move {
            // LG-13 (Línea G): compactar sólo con presión de memoria medida
            // (disponible < working set), comprobada cada minuto; antes se
            // vaciaba el working set del proceso vivo cada hora, siempre.
            telemetry_server::telemetry_log!("🧹 [OS-GUARDIAN] Compactación de memoria por presión medida (comprobación cada 60 s)");
            loop {
                tokio::time::sleep(tokio::time::Duration::from_secs(60)).await;
                if os_guardian::memory_compaction::compactar_si_hay_presion() {
                    telemetry_server::telemetry_log!("🧹 [OS-GUARDIAN] Presión de memoria: working set compactado");
                }
            }
        });

        // D-433: Erradicación de la Guerra de Demonios Evolutivos
        // LiveEvolutionDaemon es el motor evolutivo primario (CMA-ES 140D continuo).
        // DarwinDaemon legacy solo se activa si se solicita explícitamente vía variable de entorno,
        // eliminando la colisión y sobrescritura concurrente sobre active_genome.json.
        let enable_legacy_darwin = std::env::var("ENABLE_LEGACY_DARWIN_DAEMON")
            .map(|v| v.trim() == "true")
            .unwrap_or(false);
        if enable_legacy_darwin {
            // R4-Q1: conserve trial multiplicity across worker invocations.
            // Rebuilding the daemon per round resets cumulative_trials to zero.
            // This retains in-process history; restart persistence is separate.
            let daemon = Arc::new(god_engine_core::darwin::DarwinDaemon::new(Arc::clone(&arena_real)));
            rt_for_darwin.spawn(async move {
                telemetry_server::telemetry_log!("🧬 [DARWIN-DAEMON] Iniciando Motor Cuántico Evolutivo Legacy...");
                loop {
                    tokio::time::sleep(tokio::time::Duration::from_secs(60)).await;
                    let daemon_clone = Arc::clone(&daemon);
                    let _ = tokio::task::spawn_blocking(move || {
                        daemon_clone.evolve_online();
                    }).await;
                }
            });
        }

        // F4.7 — ONLINE LEARNING DAEMON CABLEADO (era fantasma desde su creación):
        // ingesta telemetría mmap → shadow forest → umbrales ML vivos →
        // promociones vía el EMBUDO del almacén de genomas (linaje auditable).
        // Sus protecciones F4.5 activas: sharpe de estrategia real (no beta del
        // mercado) y kill-switch intocable por métricas.
        {
            let ledger_path = EnvManager::data_path("evolution_ledger.redb");
            let mut online_daemon = evolution_engine::online_daemon::LiveEvolutionDaemon::new(
                evolution_engine::online_daemon::QuantumHotSwapState::new(),
                Arc::clone(&arena_real),
                orchestrator
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_demo_mode,
                &ledger_path,
                "config_dir/genotypes/online_champion.json",
            );
            if !evolution_engine::online_daemon::live_evolution_armed_for_env() {
                telemetry_server::telemetry_log!(
                    "🔒 [D-689] Evolución en vivo DESARMADA: umbrales ML y genoma sólo cambian por promoción validada (TG_LIVE_GENOME_EVOLUTION_ARMED=1 para armarla). Deriva, kill-switch y rollback siguen activos."
                );
            } else {
                // QO-E1: primera vez que la autoevolución vive ARMADA — la
                // auditoría halló prod/history con 0 generaciones: los tres
                // lazos jamás corrieron. Las redes de seguridad (rollback
                // t≤−2.0, kill EWMA, validación bounds/RR) están SIEMPRE.
                telemetry_server::telemetry_log!(
                    "🧬 [QO-E1] Autoevolución en vivo ARMADA (entorno demo): mutación 2000-candidatos sobre returns reales + cosecha shadow-forest (≥15 trades) + umbrales del forest online. Rollback y kill-switch activos. Prod desarmado (paso humano)."
                );
            }
            rt_for_darwin.spawn(async move {
                telemetry_server::telemetry_log!(
                    "🌐 [ONLINE-DAEMON] Aprendizaje online vivo (shadow forest + drift EWMA)"
                );
                online_daemon.run_online_learning_loop().await;
            });

            // #26: Supervisor de Memoria Inmune Metacortex
            rt_for_darwin.spawn(async move {
                telemetry_server::telemetry_log!(
                    "🧠 [METACORTEX] Iniciando supervisor de memoria de trauma (pruebas inmunes)..."
                );
                let metacortex = metacortex_engine::MetacortexEngine::new(".");
                if let Ok(tests) = metacortex.immune_system.generate_immune_tests() {
                    if !tests.is_empty() {
                        telemetry_server::telemetry_log!(
                            "🛡️ [METACORTEX] {} pruebas inmunes sintetizadas contra traumas históricos",
                            tests.len()
                        );
                    }
                }
            });
        }

        // QO-E2b — AUTO-TRAINER NN como proceso hijo SUPERVISADO (demo).
        // CERT-M4-H01: el Child anterior se dropeaba inmediatamente —
        // nunca esperado, nunca reiniciado en crash, nunca terminado al
        // salir el engine: múltiples reinicios acumulaban múltiples
        // trainers compitiendo por el mismo dataset. Ahora un thread
        // supervisor hace wait+restart-with-backoff y un JobObject-like
        // kill al salir.
        if std::env::var("TG_NN_TRAINER").map(|v| v.trim() == "0").unwrap_or(false) {
            telemetry_server::telemetry_log!(
                "⏸️ [QO-E2b] Auto-trainer NN desactivado por TG_NN_TRAINER=0"
            );
        } else {
            let exe = std::env::current_exe().ok();
            let trainer_path = exe
                .as_ref()
                .and_then(|p| p.parent().map(|d| d.join("auto_trainer_daemon.exe")))
                .filter(|p| p.exists());
            if let Some(tp) = trainer_path {
                let tp = tp.to_string_lossy().to_string();
                std::thread::Builder::new()
                    .name("nn-trainer-supervisor".into())
                    .spawn(move || {
                        let mut backoff_secs = 5u64;
                        let mut total_restarts = 0u32;
                        loop {
                            let mut child = match std::process::Command::new(&tp)
                                .arg("BTCUSDT")
                                .stdout(std::process::Stdio::null())
                                .stderr(std::process::Stdio::null())
                                .spawn()
                            {
                                Ok(c) => c,
                                Err(e) => {
                                    eprintln!("⚠️ [QO-E2b] trainer spawn falló: {e} — reintentando en 60s");
                                    std::thread::sleep(std::time::Duration::from_secs(60));
                                    continue;
                                }
                            };
                            println!(
                                "🤖 [QO-E2b] Auto-trainer NN lanzado (pid {}, restart #{})",
                                child.id(),
                                total_restarts
                            );
                            // Esperar a que termine (bloqueante en este thread dedicado)
                            match child.wait() {
                                Ok(status) if status.success() => {
                                    println!("✅ [QO-E2b] trainer terminó limpio — reiniciando en 30s");
                                    std::thread::sleep(std::time::Duration::from_secs(30));
                                }
                                Ok(_) => {
                                    println!(
                                        "⚠️ [QO-E2b] trainer terminó con error — reiniciando en {}s (backoff)",
                                        backoff_secs
                                    );
                                    std::thread::sleep(std::time::Duration::from_secs(backoff_secs));
                                    backoff_secs = (backoff_secs * 2).min(300); // cap 5 min
                                }
                                Err(e) => {
                                    eprintln!("⚠️ [QO-E2b] trainer wait falló: {e} — reintentando en 60s");
                                    std::thread::sleep(std::time::Duration::from_secs(60));
                                }
                            }
                            total_restarts += 1;
                            if total_restarts > 50 {
                                eprintln!("🛑 [QO-E2b] trainer excedió 50 reinicios — abandonando");
                                break;
                            }
                        }
                    })
                    .ok();
            } else {
                telemetry_server::telemetry_log!(
                    "⚠️ [QO-E2b] auto_trainer_daemon.exe no encontrado junto al binario — compílalo para cerrar el lazo NN"
                );
            }
        }

        // R3.5 — RECONCILIACIÓN PERIÓDICA OMNISCIENTE (cada 60s)
        // Detecta y corrige discrepancias entre el Exchange y el estado local:
        // - Adopta posiciones abiertas en OrderRegistry y GlobalArena (Swing)
        // - Cierra posiciones fantasma en GlobalArena si Binance está FLAT
        // - Corrige drift en cantidades por fills parciales
        // - Purga órdenes terminadas mayores a 10 min (600_000 ms)
        {
            let arena_reconcile = Arc::clone(&arena_real);
            let oms_reconcile = Arc::clone(&oms_session);
            let puente_tramos = Arc::clone(&puente_cuenta);
            rt_handle.spawn(async move {
                telemetry_server::telemetry_log!("🔄 [RECONCILIATION-LOOP] Iniciando bucle periódico de reconciliación (60s)...");
                let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(60));
                interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut ultima_tabla = inicio_tramos;
                // DINERO-EXACTO r1b (M2): ultima cifra publicada de contadores que nadie
                // leia (fills descartados o sin marca, filas de caja descartadas, eventos
                // descartados por un importe ilegible).
                let mut fuentes_publicadas = (0u64, 0u64, 0u64, 0u64);
                loop {
                    interval.tick().await;
                    let outcome = oms_reconcile.refresh(&arena_reconcile).await;
                    telemetry_server::telemetry_log!("🔄 [RECONCILIATION] {:?}", outcome);
                    if ultima_tabla.elapsed().as_secs() >= 86_400 || arena_reconcile.tramos_mantenimiento.load().is_none() {
                        actualizar_tramos(&oms_reconcile, &puente_tramos, &arena_reconcile).await;
                        ultima_tabla = Instant::now();
                    }

                    // Una linea por minuto, solo si algun contador cambio.
                    let fuentes = (
                        execution_engine::fuente_fills::descartados(),
                        execution_engine::fuente_fills::sin_marca(),
                        execution_engine::fuente_caja::descartados(),
                        execution_engine::user_data_stream::eventos_con_importe_ilegible(),
                    );
                    if fuentes != fuentes_publicadas {
                        fuentes_publicadas = fuentes;
                        telemetry_server::telemetry_log!(
                            "⚠️ [D110] fuentes exactas: fills_descartados={} fills_sin_marca={} caja_descartadas={} eventos_importe_ilegible={}",
                            fuentes.0,
                            fuentes.1,
                            fuentes.2,
                            fuentes.3
                        );
                    }
                }
            });
        }

        // B3.6 — EVALUADOR DEL BREAKER DE FEES: cada 5 min, contabilidad
        // REAL del exchange (/fapi/v1/income). Un símbolo con ≥3 cierres,
        // neto negativo y fees > bruto ganador queda suspendido 4h para
        // nuevas entradas (veto en la ruta de entrada). Detecta tanto el
        // churn sin edge (bruto plano, fees acumulando) como el anti-edge
        // (bruto negativo). Medición que lo motiva: SOL 7 trades 0 wins —
        // fees −$3.21 dominaron el −$4.44 neto del día.
        // B3.6b — VENTANA RODANTE 24h (antes: desde el arranque — un símbolo
        // que quemó fees ayer amanecía limpio tras cada reinicio) y
        // SUSPENSIONES PERSISTIDAS en data/{demo|prod}/fee_breaker.json: sobreviven
        // reinicios del motor. Una mañana mala ahora cuesta el día entero,
        // no un arranque.
        if privada {
            // V4I (punto 5b): el testigo de era del funding (ver el bucle).
            let puente_brk = Arc::clone(&puente_cuenta);
            let oms_brk = Arc::clone(&oms_session);
            let flujos_brk = Arc::clone(&flujos_externos);
            let freno_cartera_brk = freno_cartera.clone();
            let control_brk_f1 = enlace_control_f1.as_ref().map(|canal| {
                (Arc::clone(canal), Arc::clone(&oms_session))
            });
            let guarda_diaria_brk = guarda_diaria.clone();
            let exec_brk = Arc::clone(&exec);
            let arena_brk = Arc::clone(&arena_real);
            // GLM-219 (bloqueante #3): el breaker Prod→Demo se alimenta aquí,
            // con el desempeño REAL del income de la cuenta de Producción.
            let orch_brk = Arc::clone(&orchestrator);
            let prod_breaker = !is_demo_mode;
            // D110 (DEMO V2, PARCHE r1): ambito de arranque y foto T0 de la Demo en Testnet para
            // el certificador de ciclos (sin ambito no hay certificado: fail-closed).
            let ambito_brk = ambito_del_arranque;
            let foto_t0_brk = foto_t0_del_arranque;
            let saldo_t0_brk = saldo_t0_del_arranque;
            let es_demo_testnet_brk = es_demo_testnet_arranque;
            rt_handle.spawn(async move {
                let now0 = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64;
                // Restaurar suspensiones vivas del disco.
                if let Ok(content) = std::fs::read_to_string(
                    quantum_arena::paths::env_data_path("fee_breaker.json"),
                ) {
                    match serde_json::from_str::<serde_json::Value>(&content) {
                        Ok(v) if v.as_object().is_some() => {
                            let map = v.as_object().unwrap();
                            let restored = map
                                .iter()
                                .filter(|(_, x)| x.as_u64().unwrap_or(0) > now0)
                                .count();
                            for (sym, until) in map {
                                if let Some(u) = until.as_u64() {
                                    if u > now0 {
                                        suspend_symbol_until(sym, u);
                                    }
                                }
                            }
                            if restored > 0 {
                                telemetry_server::telemetry_log!(
                                    "🛑 [FEE-BREAKER] {restored} suspensión(es) restauradas del disco"
                                );
                            }
                        }
                        Ok(_) => {
                            telemetry_server::telemetry_log!(
                                "⚠️ [FEE-BREAKER] fee_breaker.json con esquema inesperado — se ignora (fail-safe: sin suspensiones)"
                            );
                        }
                        Err(e) => {
                            // B3.6b (auditoría): la corrupción ya no es
                            // silenciosa — se reporta; la próxima suspensión
                            // reescribe el archivo saneado.
                            telemetry_server::telemetry_log!(
                                "⚠️ [FEE-BREAKER] fee_breaker.json corrupto ({}) — se ignora y se reescribirá al próximo disparo",
                                e
                            );
                        }
                    }
                }
                let mut tick = tokio::time::interval(std::time::Duration::from_secs(300));
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                tick.tick().await; // primer tick inmediato: alinear al ciclo de 5 min
                // D110: el recibo v2 de la ventana se emite UNA vez por proceso (la ventana
                // nace con el ambito de arranque; un reinicio escribe otro ambito y otra ventana).
                let mut certificado_v2_emitido = false;
                // CABLEADOV7 §3: cierres agrupados ya sumados al embudo FLATTEN, entre pasadas.
                let mut flatten_vistos: std::collections::HashSet<(String, u64)> = std::collections::HashSet::new();
                loop {
                    tick.tick().await;
                    // V4I (punto 5b): la era se toma ANTES que el ejecutor; la respuesta solo
                    // escribe el libro si esa era (y su sesion OMS) siguen vigentes al aplicarla.
                    let era_brk = puente_brk.era();
                    let executor = exec_brk.load_full();
                    let ingreso_f1 = control_brk_f1.as_ref().and_then(|(canal, oms)| {
                        let ticket = puente_brk.ticket_de_era(era_brk)?;
                        let token = oms.snapshot_token();
                        (ticket.sesion() == token.generation()
                            && Arc::ptr_eq(&executor, token.executor()))
                            .then_some((canal, ticket))
                    });
                    if executor.is_kill_switch_active() {
                        continue;
                    }
                    // B3.6b — ventana RODANTE: la evidencia de fees no expira
                    // con el arranque del motor. S-5 (ESPECTRALIZACIÓN): la
                    // ventana escala con la τ dominante del SÍMBOLO — un
                    // símbolo de τ 5min es juzgado en su propia escala de
                    // evidencia (24×τ, clamp [1h, 48h]; τ~1h ⇒ 24h como
                    // antes), no en un día de reloj arbitrario. Paginado: el
                    // endpoint trae máx 1000 entradas.
                    let now_breaker = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as u64;
                    // S-5: τ de la escala que el genoma opera (temporal_scale
                    // s∈[0,1] → τ log-lineal) — el breaker corre en su propio
                    // daemon sin acceso al espectro vivo del core; el genoma
                    // es la escala estable de referencia para la ventana.
                    let l_fast = quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS.ln();
                    let l_slow = quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS.ln();
                    let s_gen = arena_brk
                        .config
                        .temporal_scale
                        .load(std::sync::atomic::Ordering::Relaxed)
                        .clamp(0.0, 1.0);
                    let tau_scale = (l_fast + s_gen * (l_slow - l_fast))
                        .exp()
                        .clamp(30_000.0, 43_200_000.0);
                    let window_ms = (24.0 * tau_scale).clamp(3_600_000.0, 48.0 * 3_600_000.0) as u64;
                    let window_start = now_breaker.saturating_sub(window_ms);
                    let hasta_cartera = freno_cartera_brk.as_ref()
                        .map(|_| executor.get_synced_timestamp());
                    let consulta = if let Some(hasta) = hasta_cartera {
                        executor.fetch_income_paged_hasta(&[], window_start, hasta, 4).await
                    } else {
                        executor.fetch_income_paged(&[], window_start, 4).await
                    };
                    oms_brk.conciliar_capital(era_brk, &executor, consulta.as_ref().ok());
                    if let Some((canal, ticket)) = ingreso_f1 {
                        canal.ingresos(&puente_brk, ticket, Instant::now(), consulta.as_ref().ok().cloned());
                    }
                    let entries = match consulta {
                        Ok(entries) => entries,
                        Err(reason) => {
                            telemetry_server::telemetry_log!("[FEE-BREAKER] evidencia no utilizable: {}; sin nueva evaluación ni liberación explícita de suspensiones", reason);
                            continue;
                        }
                    };
                    // CABLEADOV7 §2: income de TODA la pasada, antes de la partición y del
                    // filtro de abajo. Solo E/S: un fallo se anota y la pasada sigue igual.
                    if let Err(e) = escribir_income_jsonl(std::path::Path::new(INCOME_DEMO_DIR), &entries, now_breaker) {
                        telemetry_server::telemetry_log!("[INCOME-JSONL] {}/{} no publicado: {}", INCOME_DEMO_DIR, INCOME_DEMO_ARCHIVO, e);
                    }
                    // No FX conversion: quarantine only the affected symbol's
                    // fee evidence; this is not an instruction to clear its veto.
                    // El puente, la paridad y los flujos externos conservan el historial completo.
                    // También la financiación por cobrar: la paga el mismo saldo, sea de quien sea la moneda.
                    let fee_partition = execution_engine::income_evidence::partition_legacy_fee_evidence(&entries);
                    for (symbol, reason) in fee_partition.rejected_by_symbol.iter().filter(|(s, _)| execution_engine::reparto::del_bot(s)) {
                        telemetry_server::telemetry_log!("[FEE-BREAKER] {} numerario no utilizable: {:?}; requiere reconciliación", symbol, reason);
                    }
                    // LG-8: los registros REALIZED_PNL se agrupan en cierres por
                    // símbolo; funding y comisiones se suman aparte.
                    #[derive(Default)]
                    struct Agg {
                        registros: Vec<(u64, f64)>, // (time, REALIZED_PNL)
                        funding: f64,
                        fees: f64, // signed cost = -COMMISSION cash flow; rebates reduce expense
                    }
                    let mut per: std::collections::HashMap<String, Agg> =
                        std::collections::HashMap::new();
                    for e in fee_partition.same_asset_by_symbol.values().flatten() {
                        if e.symbol.is_empty() {
                            continue;
                        }
                        if !execution_engine::reparto::del_bot(&e.symbol) {
                            continue;
                        }
                        let a = per.entry(e.symbol.clone()).or_default();
                        // DEMO_TEL (T1): la fila FUNDING_FEE de esta pasada (el brazo del match
                        // queda intacto: lo anclan los contratos de capital).
                        // T2: con su alcance (pasada rodante del FEE-BREAKER, ya filtrada por
                        // mismo activo y símbolo no vacío, hasta 4 páginas) y sin deducir
                        // cobertura: `cobertura=N/D`. tranId 0 = AUSENTE.
                        if e.income_type == "FUNDING_FEE" {
                            let tran_id_funding = if e.tran_id == 0 { "AUSENTE".to_string() } else { e.tran_id.to_string() };
                            telemetry_server::telemetry_log!(
                                "DEMO_TEL event=FUNDING ts={} symbol={} income={:.8} asset={} tran_id={} income_type=FUNDING_FEE alcance=FEE_BREAKER_VENTANA_RODANTE ventana_desde_ms={} ventana_hasta_ms={} filtro=MISMO_ACTIVO_Y_SIMBOLO_NO_VACIO paginas_max=4 cobertura=N/D",
                                e.time, e.symbol, e.income, e.asset, tran_id_funding, window_start, now_breaker
                            );
                        }
                        match e.income_type.as_str() {
                            "REALIZED_PNL" => a.registros.push((e.time, e.income)),
                            "FUNDING_FEE" => a.funding += e.income,
                            "COMMISSION" => {
                                if let Some(cost) = quantum_engine::host_oms::signed_commission_cost(e.income) {
                                    a.fees += cost;
                                }
                            }
                            _ => {}
                        }
                    }
                    // CAPITAL-UNICO V4H (INV-G): funding PAGADO visto en el historial de
                    // ingresos y aun no reflejado en el saldo vigente: resta del dimensionable
                    // hasta un saldo con marca posterior. El cobrado no suma.
                    // V4I (punto 5b): testigo y candado en el mismo paso (mutex del puente, era y
                    // sesion vigentes; despues la puerta). Una respuesta de la sesion anterior que
                    // llega despues del relevo no escribe el libro.
                    let _ = puente_brk.con_era_vigente(era_brk, |_| {
                        let mut libro = arena_brk
                            .config
                            .entry_publication_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        for e in fee_partition.same_asset_by_symbol.values().flatten() {
                            if e.income_type == "FUNDING_FEE" && e.income < 0.0 {
                                // Identidad: tranId del exchange (o simbolo y hora si falta).
                                let id = if e.tran_id != 0 {
                                    e.tran_id
                                } else {
                                    e.symbol.bytes().fold(e.time, |h, b| h.rotate_left(5) ^ u64::from(b))
                                };
                                libro.debito_funding(&arena_brk, id, -e.income, e.time);
                            }
                        }
                    });
                    // CAPITAL-UNICO V4J (F8): flujos externos de la cuenta por su tranId y la era
                    // en que se vieron; un replay no cuenta otra vez. Solo atribucion: no ajustan
                    // pico ni freno (no hay politica de transferencias).
                    // Testigo de era: una respuesta de la sesion anterior no registra nada; el ambito
                    // es la cuenta vigente del libro y el activo, el de cada movimiento.
                    // V4K (F8): el registro vive en `host_oms::registrar_flujos_externos_de_era` (el
                    // contrato lo atraviesa con el relevo); aqui solo la linea de cada flujo nuevo.
                    // CAPITAL-UNICO V4M (D2): con las filas sin identidad nativa que el transporte
                    // separa (incertidumbre sin cifra ni deduplicacion; no entran en ningun agregado).
                    let flujos_de_la_consulta = entries.con_sin_identidad();
                    let fx_cartera = freno_cartera_brk.as_ref().map(|cartera| {
                        flujos_de_la_consulta.iter()
                            .filter(|e| e.tran_id != 0 && risk_engine::drawdown::es_flujo_externo(&e.income_type))
                            .map(|e| (e.tran_id, cartera.fx_del_flujo(&e.asset, e.income, e.time)))
                            .collect::<std::collections::HashMap<_, _>>()
                    });
                    let registros = if let Some(fx) = &fx_cartera {
                        quantum_engine::host_oms::registrar_flujos_externos_con_fx_de_era(
                            &puente_brk, era_brk, &arena_brk, &flujos_brk, &flujos_de_la_consulta,
                            Some(fx), hasta_cartera.map(|hasta| (window_start, hasta)),
                        )
                    } else {
                        quantum_engine::host_oms::registrar_flujos_externos_de_era(
                            &puente_brk,
                            era_brk,
                            &arena_brk,
                            &flujos_brk,
                            &flujos_de_la_consulta,
                        )
                    };
                    if let Some(registros) = registros {
                        let externos = flujos_de_la_consulta.iter().filter(|e| risk_engine::drawdown::es_flujo_externo(&e.income_type));
                        for (e, (id, r)) in externos.zip(registros) {
                            if matches!(r, risk_engine::drawdown::RegistroDeFlujo::Nuevo | risk_engine::drawdown::RegistroDeFlujo::OtroActivo | risk_engine::drawdown::RegistroDeFlujo::SinIdentidad) {
                                telemetry_server::telemetry_log!("[CAPITAL] flujo externo {} {:.8} {} (tranId {}, era {}): incierto, sin ajuste de pico ni freno", e.income_type, e.income, e.asset, id, era_brk);
                            }
                        }
                        // DEMO-B: el ledger propio de la perdida diaria (F_D), con la misma
                        // respuesta vigente: una vez por tranId; sin identidad u otro activo, N/D.
                        if let Some(g) = &guarda_diaria_brk {
                            for e in flujos_de_la_consulta.iter().filter(|e| risk_engine::drawdown::es_flujo_externo(&e.income_type)) {
                                let registrado = if let Some(tasas) = &fx_cartera {
                                    let vacia = risk_engine::drawdown::FxPorActivo::new();
                                    puente_brk.con_era_vigente(era_brk, |_| {
                                        g.registrar_flujo_cartera(
                                            e.time,
                                            risk_engine::drawdown::FlujoExterno { id: e.tran_id, activo: &e.asset, importe: e.income },
                                            tasas.get(&e.tran_id).unwrap_or(&vacia),
                                        )
                                    }).unwrap_or(Ok(()))
                                } else {
                                    g.registrar_flujo(e.time, e.tran_id, &e.asset, e.income)
                                };
                                if let Err(causa) = registrado {
                                    telemetry_server::telemetry_log!("🛡️ [DIA-UTC] flujo externo tranId {}: {}", e.tran_id, causa);
                                }
                            }
                        }
                        // CARTERA-3a (F1 sombra): el mismo income alimenta la
                        // cartera por activo con el tranId real del exchange
                        // (sin tranId no hay identidad: no se inventa, igual
                        // que en `registrar_flujos_externos_de_era`). El puente
                        // deduplica por tranId; no toca el plano USDT.
                        if freno_cartera_brk.is_none() {
                            for e in flujos_de_la_consulta.iter().filter(|e| {
                                e.tran_id != 0 && risk_engine::drawdown::es_flujo_externo(&e.income_type)
                            }) {
                                puente_brk.registrar_flujo_externo(
                                    &e.asset,
                                    e.income,
                                    Some(e.time),
                                    &e.tran_id.to_string(),
                                );
                            }
                        }
                    }
                    // GLM-214 (H2): publicar la VERDAD DEL EXCHANGE de la
                    // ventana para el display financiero (seqlock del
                    // profiler). El contador interno sólo suma receipts de
                    // cierres internos y la corrida A3 lo mostró en 0.0000
                    // con el exchange cobrando de verdad; con closes > 0 el
                    // único escritor del seqlock prefiere estos valores.
                    {
                        // SIGNO-COMISION: `x_fees` es el FLUJO firmado (funding - costo de
                        // comision; negativo = gasto), el que leen profiler, breaker y certificado.
                        let (x_gross, x_fees, x_closes, x_wins) = quantum_engine::host_oms::agregado_income_de_cuenta(
                            per.values().map(|a| (a.registros.as_slice(), a.funding, a.fees)),
                        );
                        // CAPITAL-UNICO V4L (L-F8): la respuesta se aplica con el MISMO testigo con el
                        // que se capturo la consulta (era y sesion del puente, tomadas antes del
                        // ejecutor). Los agregados se prepararon fuera; los efectos que consumen el
                        // profiler y el breaker se comprometen bajo el mutex del puente (el del
                        // relevo), sin sostenerlo durante la red. Una respuesta caducada (llega tras el
                        // relevo) no muta el sucesor: ni profiler, ni breaker, ni certificado, ni
                        // suspensiones.
                        let aplicada = puente_brk.con_era_vigente(era_brk, |_| {
                        telemetry_server::profiler::record_exchange_income(
                            x_gross, x_fees, x_closes, x_wins,
                        );
                        // GLM-219 (bloqueante #3 del A1): en Producción, el
                        // freno evalúa el desempeño real de la cuenta con
                        // cada refresh del income — EV neto ≤ 0 o no finito
                        // con cierres suficientes devuelve el sistema a DemoVerify
                        // y exige re-certificación (evidencia limpiada).
                        (prod_breaker && x_closes > 0).then(|| {
                                let mut orch = orch_brk.write().unwrap_or_else(|e| e.into_inner());
                                registrar_breaker_ingreso(&mut *orch, x_closes, x_gross, x_fees)
                        })
                        });
                        let Some(disparo_del_breaker) = aplicada else {
                            telemetry_server::telemetry_log!(
                                "🛡️ [FEE-BREAKER] respuesta de income de la era {} caducada (relevo durante la consulta): sin efectos en el sucesor",
                                era_brk
                            );
                            continue;
                        };
                        if prod_breaker && x_closes > 0 {
                            let ev_prod = (x_gross + x_fees) / x_closes as f64;
                            let disparo = disparo_del_breaker.unwrap_or(false);
                            if disparo {
                                telemetry_server::telemetry_log!(
                                    "🛑 [BREAKER Prod→Demo] disparado por income real: EV {ev_prod:+.6} con {x_closes} cierres — operativa bloqueada, re-certificar en Demo"
                                );
                                // CICLOS-2: la revocacion del recibo v2 persiste en disco (sobrevive al reinicio).
                                let ruta_v2 = quantum_arena::paths::env_data_path_for(true, quantum_engine::ciclos_completos::ARCHIVO_CERTIFICADO_V2);
                                if let Err(e) = quantum_engine::ciclos_completos::revocar_certificado_v2(std::path::Path::new(&ruta_v2), "BREAKER_PROD_DEMO") {
                                    telemetry_server::telemetry_log!("⚠️ [ORCHESTRATOR] revocacion del recibo v2 no persistida ({ruta_v2}): {e}");
                                }
                            }
                        }
                        // GLM-216 (bloqueante #2): en demo, persistir el
                        // certificado de rentabilidad que la puerta a
                        // Producción exige (cierres ≥ 30 y EV neto > 0).
                        // CICLOS-2: el recibo por filas queda como diagnostico con otro nombre, para que un
                        // binario anterior (que lee `evidencia_demo.json`) no se autorice con el.
                        let ruta = quantum_arena::paths::env_data_path_for(true, "evidencia_filas_diagnostico.json");
                        // CAPITAL-UNICO V4M (F8): el certificado se publica con el testigo de la
                        // consulta (`era_brk`), bajo el mutex del relevo; un relevo posterior a la
                        // guarda del profiler ya no deja escribir la evidencia de la cuenta anterior.
                        match quantum_engine::host_oms::certificado_demo_de_era(
                            &puente_brk,
                            era_brk,
                            is_demo_mode,
                            std::path::Path::new(&ruta),
                            x_closes,
                            x_gross,
                            x_fees,
                            x_wins,
                        ) {
                            Some(Err(e)) => telemetry_server::telemetry_log!(
                                "⚠️ [ORCHESTRATOR] certificado demo no persistido ({ruta:?}): {e}"
                            ),
                            None => telemetry_server::telemetry_log!(
                                "🛡️ [ORCHESTRATOR] certificado demo de la era {} descartado: relevo durante la evaluacion",
                                era_brk
                            ),
                            Some(Ok(_)) => {}
                        }
                    }
                    // D110 (DEMO V2, PARCHE r1): CERTIFICADOR DE 30 CICLOS. Cerrada la ventana de
                    // la Demo en Testnet (90 minutos desde el arranque), construir EntradaCiclos y
                    // escribir el recibo v2 en data/demo/evidencia_ciclos_v2.json. El estado ND
                    // tambien se escribe (diagnostico: cuenta filas y publica las causas) y la
                    // puerta sigue cerrada; VALIDO solo con cuadratura exacta. El dinero ya viaja
                    // como texto decimal exacto (DINERO-EXACTO r1, Anexo F); el recibo sigue ND
                    // mientras no se acredite la cobertura de fills (ver entrada_ciclos_de_la_demo).
                    // Una sola emision por proceso; si la escritura falla, reintenta en la proxima
                    // pasada (la ventana y sus datos no cambian).
                    if es_demo_testnet_brk && !certificado_v2_emitido {
                        if let Some(esperado_brk) = &ambito_brk {
                            if now_breaker >= esperado_brk.ventana_hasta_ms {
                                let entrada = entrada_ciclos_de_la_demo(
                                    esperado_brk,
                                    foto_t0_brk.as_ref(),
                                    saldo_t0_brk.clone(),
                                    window_start,
                                    &executor,
                                )
                                .await;
                                let cert = quantum_engine::ciclos_completos::certificar_ciclos(&entrada);
                                let ruta_v2 = quantum_arena::paths::env_data_path_for(
                                    true,
                                    quantum_engine::ciclos_completos::ARCHIVO_CERTIFICADO_V2,
                                );
                                if let Some(dir) = std::path::Path::new(&ruta_v2).parent() {
                                    let _ = std::fs::create_dir_all(dir);
                                }
                                match quantum_engine::ciclos_completos::escribir_certificado_v2(
                                    std::path::Path::new(&ruta_v2),
                                    &cert,
                                ) {
                                    Ok(()) => {
                                        certificado_v2_emitido = true;
                                        telemetry_server::telemetry_log!(
                                            "🧾 [D110] recibo v2 de ciclos completos escrito ({ruta_v2}): estado={} ciclos_validos={} filas_realized_pnl={} causas_nd={:?}",
                                            cert.estado,
                                            cert.n_ciclos_validos,
                                            cert.filas_realized_pnl,
                                            cert.causas_nd
                                        );
                                    }
                                    Err(e) => {
                                        telemetry_server::telemetry_log!(
                                            "⚠️ [D110] recibo v2 de ciclos completos no escrito ({ruta_v2}): {e} (reintenta en la proxima pasada)"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    // LG-8: p* de la geometría del genoma a la τ de la ventana.
                    let tp_brk = arena_brk.config.tp_at_tau(tau_scale);
                    let sl_brk = arena_brk.config.sl_at_tau(tau_scale);
                    for (sym, a) in per {
                        let Some((_, taker_fee)) = quantum_arena::symbols::get_coin_id(&sym)
                            .and_then(|ci| arena_brk.config.fee_rates_for(ci)) else {
                            telemetry_server::telemetry_log!("[FEE-BREAKER] {} sin fee vigente del símbolo/sesión: no hay evidencia para una nueva decisión", sym);
                            continue;
                        };
                        let friccion_brk = risk_engine::tp_sl::roundtrip_friction(
                            taker_fee,
                            arena_brk.config.base_slippage_floor.load(std::sync::atomic::Ordering::Relaxed),
                            0.0, 0.0,
                        );
                        let Some(p_star_brk) = god_engine_core::p_equilibrio(tp_brk, sl_brk, friccion_brk) else {
                            continue;
                        };
                        let cierres = agrupar_cierres(a.registros, 1_000);
                        // CABLEADOV7 §3: cada cierre agrupado (símbolo, t_ms) una sola vez al embudo.
                        let _ = registrar_flatten_en_embudo(&EMBUDO_HOST, &mut flatten_vistos, &sym, &cierres, now_breaker);
                        let bruto: f64 = cierres.iter().map(|c| c.bruto).sum();
                        let gross_pos: f64 = cierres.iter().filter(|c| c.bruto > 0.0).map(|c| c.bruto).sum();
                        let net = bruto + a.funding - a.fees;
                        let decision = decision_fee_breaker(
                            &cierres,
                            a.funding,
                            a.fees,
                            p_star_brk,
                            risk_engine::drawdown::ALFA_FALSACION,
                            window_ms,
                        );
                        if let Some(until_ms) = decision.filter(|&u| u > now_breaker) {
                            // B3.6b (auditoría): la condición se re-evalúa cada
                            // 5min y extiende until_ms en +4h por diseño (una
                            // mañana mala cuesta el día). ANTES se logueaba y
                            // re-escribía el archivo EN CADA ciclo — spam cada
                            // 5min por símbolo suspendido. Ahora: el LOG sólo
                            // en el PRIMER evento (suspensión nueva o
                            // re-activación tras expirar); las extensiones
                            // silenciosas persisten igual.
                            let was_suspended = SYMBOL_SUSPENDED_UNTIL
                                .lock()
                                .map(|g| g.get(&sym).copied().unwrap_or(0))
                                .unwrap_or(0)
                                > now_breaker;
                            // LG-8: hasta que el cierre más antiguo de la
                            // evidencia sale de la ventana.
                            let suspend_hours = (until_ms - now_breaker) as f64 / 3_600_000.0;
                            // V4L (L-F8): la suspension tambien se compromete con el testigo de la
                            // consulta; si un relevo gano entretanto, el sucesor no la recibe.
                            if puente_brk.con_era_vigente(era_brk, |_| suspend_symbol_until(&sym, until_ms)).is_none() {
                                telemetry_server::telemetry_log!(
                                    "🛡️ [FEE-BREAKER] suspension de {} de la era {} descartada: relevo durante la evaluacion",
                                    sym, era_brk
                                );
                                break;
                            }
                            // B3.6b — persistir (atómico, purga expirados): la
                            // suspensión sobrevive reinicios del motor.
                            persist_fee_breaker(now_breaker);
                            if !was_suspended {
                                telemetry_server::telemetry_log!(
                                    "🛑 [FEE-BREAKER] {} suspendido {:.1}h para nuevas entradas (persistido): {} cierres, bruto_ganador ${:.2} < fees ${:.2}, neto ${:.2}, p*={:.3} — el símbolo no paga su fricción (P ≤ α)",
                                    sym, suspend_hours, cierres.len(), gross_pos, a.fees, net, p_star_brk
                                );
                            }
                        }
                    }
                }
            });
        }

        // Movimiento previsto por moneda para las órdenes de más de una hora. Apagado por defecto.
        if quantum_engine::sigma_prevista::encendida(
            std::env::var("TG_SIGMA_PREVISTA").ok().as_deref(),
        ) {
            rt_handle.spawn(quantum_engine::sigma_prevista::cada_hora(
                Arc::clone(&arena_real),
                symbols_clone.iter().map(|s| s.to_uppercase()).collect(),
                data_pipeline::omni_multiplexer::base_binance_publica(
                    quantum_engine::arranque_entorno::venue_testnet_auxiliar(),
                ),
            ));
        }

        // P-3b — POLLER DE OPEN INTEREST PER-SÍMBOLO: el dinero apalancado
        // DENTRO de cada moneda (/fapi/v1/openInterest, 120s, fuera del hot
        // path). Normalización log contra $100M de contratos abiertos por
        // símbolo (BTC global vive en omni[12] como proxy de régimen).
        // Alimenta el asiento Ente del Mercado vía coin.open_interest_norm.
        {
            let arena_oi = Arc::clone(&arena_real);
            let omni_for_funding = Arc::clone(&omni_state_hot);
            let syms_oi: Vec<(String, usize)> = symbols_clone
                .iter()
                .enumerate()
                .map(|(i, s)| (s.to_uppercase(), i))
                .collect();
            rt_handle.spawn(async move {
                // DEMO-A (A10): el venue del OI es el del contexto sellado (antes `is_demo_env`,
                // que SHADOW_MODE o BINANCE_USE_DEMO podian contradecir), sin cliente de respaldo
                // y sin seguir 3xx: si el cliente no se construye, no hay poller (OI ausente).
                let is_testnet = quantum_engine::arranque_entorno::venue_testnet_auxiliar();
                let base_url = if is_testnet {
                    execution_engine::client::BINANCE_TESTNET_URL
                } else {
                    execution_engine::client::BINANCE_BASE_URL
                };
                let client = match reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(8))
                    .redirect(reqwest::redirect::Policy::none())
                    .build()
                {
                    Ok(c) => c,
                    Err(_) => {
                        telemetry_server::telemetry_log!("⚠️ [OI-POLLER] cliente no construible: OI ausente en esta sesión (sin respaldo)");
                        return;
                    }
                };
                let mut ticker = tokio::time::interval(std::time::Duration::from_secs(120));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                telemetry_server::telemetry_log!(
                    "👁️ [OI-POLLER] open interest per-símbolo activo ({} símbolos, 120s)",
                    syms_oi.len()
                );
                loop {
                    ticker.tick().await;
                    if let Ok(tasas) = omni_for_funding.funding_by_symbol.read() {
                        arena_oi.publicar_financiacion(
                            &syms_oi, &tasas, execution_engine::executor::current_timestamp_ms(),
                        );
                    }
                    // QO-U2 — takers comprando desesperadamente (ratio alto) al
                    // registry (contrarian): riesgo de squeeze.
                    if let Ok(tkmap) = omni_for_funding.taker_ratio_by_symbol.read() {
                        for (sym, _cid) in syms_oi.iter() {
                            if let Some(r) = tkmap.get(sym) {
                                arena_oi.registry.set_scoped(sym, "taker_ratio", *r);
                            }
                        }
                    }
                    for (sym, coin_id) in syms_oi.iter() {
                        if *coin_id >= arena_oi.coins.len() {
                            continue;
                        }
                        let url = format!("{}/fapi/v1/openInterest?symbol={}", base_url, sym);
                        if let Ok(res) = quantum_arena::freno_binance::leer(client.get(&url)).await {
                            if let Ok(json) = res.json::<serde_json::Value>().await {
                                if let Some(oi_str) =
                                    json.get("openInterest").and_then(|v| v.as_str())
                                {
                                    if let Ok(oi) = oi_str.parse::<f64>() {
                                        if oi.is_finite() && oi > 0.0 {
                                            // CERT-M1-M02 — OI EN NOTIONAL USD,
                                            // cross-comparable. El endpoint da
                                            // unidades de la BASE: con la vieja
                                            // normalización ln(oi)/ln(1e8), DOGE
                                            // (billones de unidades) saturaba a 1.0
                                            // permanente y BTC (~100k) leía ~0.63 —
                                            // una tabla de lookup por símbolo, no
                                            // una señal. Ahora: notional = oi ×
                                            // precio vivo del coin, escala log
                                            // [$100M … $10B] (ln 11.51→23.03) que
                                            // cubre el rango real de futuros perp.
                                            // El asiento Ente lee apalancamiento
                                            // REAL comparado entre símbolos.
                                            let px = arena_oi.coins[*coin_id]
                                                .current_price
                                                .load(std::sync::atomic::Ordering::Relaxed);
                                            let oi_usd = oi * px.max(0.0);
                                            let norm = if oi_usd > 0.0 {
                                                ((oi_usd.ln() - 11.5129_f64)
                                                    / (23.0259_f64 - 11.5129_f64))
                                                    .clamp(0.0, 1.0)
                                            } else {
                                                0.0
                                            };
                                            arena_oi.coins[*coin_id]
                                                .open_interest_norm
                                                .store(norm, std::sync::atomic::Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }

        // B1.3 — WATCHDOG DE POSICIÓN DESNUDA.
        // "Toda posición tiene TP/SL" pasa de intención a INVARIANTE auditable:
        // cada 60s (o a los 5s si un ALGO_UPDATE terminal marcó
        // protection_dirty) cruza positionRisk contra openAlgoOrders y hace
        // top-up quirúrgico del lado con shortfall. Cubre: pierna cancelada
        // manualmente, EXPIRED por GTE_GTC, REJECTED por margin check, y el
        // remanente de fills parciales posteriores al bracket.
        if privada {
            let omni_wd = Arc::clone(&omni_state_hot);
            let exec_wd = Arc::clone(&exec);
            let arena_wd = Arc::clone(&arena_real);            rt_handle.spawn(async move {
                telemetry_server::telemetry_log!(
                    "🐕 [PROTECTION-WATCHDOG] Vigilante de posición desnuda activo (60s nominal, 5s reactivo)"
                );
                let mut fast = tokio::time::interval(std::time::Duration::from_secs(5));
                fast.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut ticks: u32 = 0;
                // B3.5 — ESCALADO ANTI-DESNUDEZ PERSISTENTE (caso peligroso
                // del roadmap: SL-REJECTED por margin-check en el disparo
                // solo generaba telemetría). Si el gap de protección de un
                // símbolo SOBREVIVE a 3 auditorías consecutivas, el
                // re-bracket falló 3 veces (margin-check persistente:
                // reintentar la MISMA orden vuelve a fallar) y el invariante
                // "toda posición con TP/SL" ya no es exigible vía brackets:
                // se cierra la posición a mercado — pérdida realizada y
                // ACOTADA en vez de riesgo desnudo ilimitado. Umbral 3
                // absorbe los estados transitorios (bracket en vuelo tras
                // una entrada, 1 auditoría).
                // I-14 (N42): por posición, (símbolo, lado). Con la racha por
                // símbolo, en hedge el lado cubierto la borraba en cada
                // auditoría y el lado desnudo no llegaba nunca a 3.
                let mut naked_streak: std::collections::HashMap<(String, bool), u32> =
                    std::collections::HashMap::new();
                // B3.5b — base de rechazos por posición entre auditorías.
                // I-14 (N42): ya no se borra al quedar la posición cubierta o
                // cerrada; se fija al acumulado de ese momento.
                let mut naked_rejections = execution_engine::vigilante::BaseDeRechazos::new();
                // I-14 (N34, N44): espera entre relecturas tras una auditoría
                // con lecturas fallidas.
                let mut reintento_lectura = execution_engine::vigilante::ReintentoLectura::new();
                const NAKED_ESCALATION_LIMIT: u32 = 3;
                loop {
                    fast.tick().await;
                    ticks = ticks.wrapping_add(1);
                    let dirty = quantum_arena::protection_health::is_dirty();
                    // B3.5b (auditoría) — generación de eventos: un ALGO_UPDATE
                    // terminal que llegue EN MEDIO de una auditoría se perdía —
                    // clear_dirty() al final borraba su bandera y la reacción
                    // caía al ciclo nominal de 60s (hasta 60s desnuda). Con el
                    // contador de eventos, sólo se limpia la bandera si NO
                    // llegó evento nuevo durante la auditoría.
                    let events_at_start = quantum_arena::protection_health::terminal_events_seen();
                    // Cadencia: reactiva si hay señal terminal; nominal cada
                    // 12 ticks de 5s (=60s, alineado con la reconciliación).
                    // I-14: tras una auditoría incompleta decide
                    // `ReintentoLectura`. Tras un fallo de lectura o sin la
                    // cuota de lectura relee 1, 2, 4, 8 y luego 12 disparos de
                    // este intervalo después del disparo en que empezó la
                    // auditoría: como mucho 5, 10, 20, 40 y 60 s tras acabar
                    // ella (`Skip` pierde los disparos que caen durante una
                    // auditoría larga). Tras un 429/418, su freno o la cuota
                    // crítica agotada, en una lectura o una colocación, en el
                    // disparo siguiente. Aparte de la auditoría nominal, sólo
                    // un evento terminal ajeno adelanta la relectura.
                    let nominal = ticks.is_multiple_of(execution_engine::vigilante::CICLOS_NOMINALES);
                    if !nominal && !reintento_lectura.toca(ticks, events_at_start, dirty) {
                        continue;
                    }
                    // CL-44b (ADR-0015): no audita durante un aplanado total.
                    // Sus cancelaciones despiertan al vigilante, que veía la
                    // posición aún abierta y le colocaba piernas nuevas antes
                    // del cierre. La bandera sigue sucia: se audita al acabar.
                    let Some(_auditoria) = quantum_arena::protection_health::try_begin_audit() else {
                        continue;
                    };
                    let executor = exec_wd.load_full();
                    // CL-44 (FMT-232, ADR-0015): la auditoría corre también con
                    // el kill-switch armado. Antes lo saltaba entera: tras X-009
                    // o un aplanado fallido la posición viva quedaba sin
                    // re-bracket ni cierre de escalada. Todo lo que hace aquí
                    // reduce riesgo: piernas protectoras (CL-20), purga de
                    // huérfanas y cierre reduce-only (CL-3).
                    let mut lecturas = execution_engine::vigilante::Lecturas::new();
                    // I-14: las marcas de la bandera que hace esta auditoría
                    // (purgas pendientes nuevas) no adelantan su relectura.
                    let mut marcas_propias = 0u64;
                    // I-14 (N34): el listado de piernas va antes que las
                    // posiciones, y las huérfanas se juzgan con posiciones
                    // leídas después. Con la foto anterior, el bracket que una
                    // entrada colocaba entre las dos lecturas salía huérfano y
                    // se cancelaba.
                    let purgas = &execution_engine::purga_pendiente::PURGAS_PENDIENTES;
                    let turno_cierres = purgas.inicio_revision();
                    let listado = executor.fetch_all_open_algo_orders().await;
                    let objetivos = if executor.usa_objetivo_paciente() {
                        executor.fetch_all_open_orders().await
                    } else {
                        Ok(Vec::new())
                    };
                    let consulta = Instant::now();
                    let positions = match executor.posiciones_vigilante().await {
                        Ok(positions) => positions,
                        Err(e) => {
                            if let Err(el) = &listado {
                                lecturas.error("openAlgoOrders", el);
                            }
                            lecturas.error("positionRisk", &e);
                            cerrar_lecturas_del_vigilante(
                                &mut reintento_lectura,
                                ticks,
                                events_at_start + marcas_propias,
                                &lecturas,
                            );
                            continue;
                        }
                    };
                    omni_wd.actualizar_posiciones(
                        positions.iter().filter(|p| p.is_open()).map(|p| p.symbol.as_str()),
                    );
                    // B3.5b (auditoría) — posiciones (símbolo, lado) ABIERTAS
                    // en esta auditoría: al salir del loop se purga el streak
                    // de las YA CERRADAS y su base de rechazos se fija al
                    // acumulado de ahora (I-14, N42). Sin esto, un streak=2
                    // sobrevivía al cierre de la posición (TP/manual) y una
                    // RE-ENTRADA horas después heredaba el conteo: 1 rechazo
                    // nuevo → streak 3 → CIERRE DE EMERGENCIA de una posición
                    // sana cuyo bracket apenas estaba en vuelo.
                    let mut abiertas: std::collections::HashSet<(String, bool)> =
                        std::collections::HashSet::new();
                    let purgados = reintentar_purgas_pendientes(&executor, &positions).await;
                    // I-14 (N34): sin el listado de piernas la auditoría no
                    // está completa: no se limpia la bandera y la relectura la
                    // decide `ReintentoLectura`. El listado es anterior al
                    // reintento: las piernas que acaba de cancelar cada purga
                    // no se juzgan en esta auditoría (en hedge, las del otro
                    // lado del símbolo sí).
                    match listado {
                        Ok(mut piernas) => {
                            execution_engine::vigilante::quitar_las_purgadas(
                                &mut piernas,
                                &purgados,
                                executor.is_hedge_mode.load(Ordering::SeqCst),
                            );
                            marcas_propias += purge_orphan_legs(&executor, &piernas, &positions).await;
                        }
                        Err(e) => lecturas.error("openAlgoOrders", &e),
                    }
                    match objetivos {
                        Err(e) => lecturas.error("openOrders", &e),
                        Ok(ordenes) => {
                            let hedge = executor.is_hedge_mode.load(Ordering::SeqCst);
                            for orden in ordenes {
                                let Some(largo) = orden.lado_objetivo(hedge) else { continue };
                                // Con la posición abierta no se quita nada aquí: esta lista es anterior a la de
                                // posiciones y pudo haber un llenado entre las dos. Si sobra, lo ve
                                // `conciliar_objetivo`, que relee las dos justo antes de decidir.
                                if purgados.contains(&(orden.symbol.clone(), largo))
                                    || execution_engine::reconciliation::cantidad_abierta_del_lado(
                                        &positions, &orden.symbol, largo,
                                    ).is_some()
                                {
                                    continue;
                                }
                                if let Err(e) = executor.cancelar_objetivo(&orden).await {
                                    lecturas.error(&orden.symbol, &e);
                                    if anotar_huerfana_pendiente(&orden.symbol, largo) {
                                        marcas_propias += 1;
                                    }
                                }
                            }
                        }
                    }
                    let mut naked_total = 0usize;
                    let mut sin_leer = 0usize;
                    for p in positions
                        .iter()
                        .filter(|p| p.is_open() && p.position_amt.abs() > 0.0)
                    {
                        let is_long = p.position_amt > 0.0;
                        let clave = (p.symbol.clone(), is_long);
                        abiertas.insert(clave.clone());
                        // I-14 (N42): la primera mirada a la posición siembra
                        // su base con el acumulado de ahora, antes de colocar
                        // nada: los rechazos anotados antes (los de un RESTORE
                        // que ya terminó) no son de esta racha. Los de un
                        // RESTORE que termina después cuentan como nuevos
                        // (N44c).
                        naked_rejections.sembrar(
                            &p.symbol,
                            is_long,
                            quantum_arena::protection_health::rejections_of(&p.symbol, is_long),
                        );
                        let qty = p.position_amt.abs();
                        // τ de entrada: la que recuerda el arena local si el
                        // símbolo está mapeado; si no, ancla rápida.
                        let tau = quantum_arena::symbol_registry::try_index(&p.symbol)
                            .and_then(|ci| arena_wd.coins.get(ci))
                            .map_or(0, |c| horizonte_del_lado(&c.positions, is_long));
                        let prot = match ensure_position_protected(
                            &executor,
                            &arena_wd,
                            PosicionAProteger {
                                symbol: &p.symbol,
                                is_long,
                                qty,
                                entry_price: p.entry_price,
                                riesgo: Some(p),
                                consulta,
                                control: &control_liquidacion,
                                entry_tau_ms: tau,
                            },
                            "WATCHDOG",
                        )
                        .await
                        {
                            Ok(prot) => prot,
                            Err(e) => {
                                // I-14 (N44): sin las piernas no se coloca nada
                                // ni cambia la racha de la posición, y su base
                                // de rechazos sólo se siembra si era nueva; se
                                // relee.
                                sin_leer += 1;
                                lecturas.error(&p.symbol, &e);
                                continue;
                            }
                        };
                        if let Some(e) = &prot.sin_filtro {
                            // I-14 (N44): sin el filtro no se colocó nada; los
                            // huecos leídos cuentan para la escalada como antes,
                            // pero la auditoría no está completa.
                            lecturas.error(&p.symbol, e);
                        }
                        if prot.colocacion_frenada.is_some() {
                            // I-14 (N44): la pierna no salió; se reintenta en el
                            // ciclo siguiente, no en la auditoría nominal.
                            lecturas.colocacion_frenada();
                        }
                        let (g_tp, g_sl) = (prot.tp_gap, prot.sl_gap);
                        quantum_engine::host_oms::release_confirmed_side(
                            &arena_wd,
                            &p.symbol,
                            is_long,
                            g_tp <= 0.0 && g_sl <= 0.0,
                        );
                        // CL-17 — sólo un gap de STOP deja la posición
                        // desnuda. Un TP ausente con el SL completo no es
                        // riesgo: se re-intenta en cada auditoría, pero nunca
                        // justifica cerrar TODA la posición a mercado.
                        if g_tp > 0.0 && g_sl <= 0.0 {
                            telemetry_server::telemetry_log!(
                                "🐕 [WATCHDOG] {} con gap de TP ({:.6}) y SL completo — no escala",
                                p.symbol,
                                g_tp
                            );
                        }
                        if g_sl > 0.0 {
                            naked_total += 1;
                            // B3.5b — el streak SOLO sube con evidencia
                            // positiva: rechazos NUEVOS del exchange desde la
                            // auditoría anterior. Un gap sin rechazos nuevos
                            // = fallo de red o estado transitorio: se loguea,
                            // no se cuenta (un blip de 3 ciclos ya no cierra
                            // posiciones sanas a mercado).
                            // CL-17: la excepción HOST-024 (contar gaps bajo
                            // minNotional sin rechazo) se retira: esas piernas
                            // ahora se envían y su rechazo, si llega, es la
                            // evidencia.
                            let rejections_now =
                                quantum_arena::protection_health::rejections_of(&p.symbol, is_long);
                            let rejections_prev =
                                naked_rejections.tomar(&p.symbol, is_long, rejections_now);
                            if rejections_now <= rejections_prev {
                                telemetry_server::telemetry_log!(
                                    "🐕 [WATCHDOG] {} con gap pero sin rechazos nuevos — no escala (¿red?)",
                                    p.symbol
                                );
                                continue;
                            }
                            let streak = naked_streak
                                .entry(clave.clone())
                                .and_modify(|c| *c += 1)
                                .or_insert(1);
                            if *streak >= NAKED_ESCALATION_LIMIT {
                                // B3.5 — el bracket es inaplicable; el cierre
                                // es la única protección que queda. Protocolo
                                // X-009: cerrar PRIMERO con la qty REAL del
                                // exchange (reduce-only), purgar brackets
                                // después. Fallo NO resetea el streak: el
                                // siguiente ciclo reintenta el cierre.
                                telemetry_server::telemetry_log!(
                                    "🚨 [NAKED-ESCALATION] {} desnuda tras {} auditorías (re-bracket inaplicable) — CIERRE DE EMERGENCIA a mercado",
                                    p.symbol, streak
                                );
                                let close_sym = p.symbol.clone();
                                let close_long = is_long;
                                let exec_esc = exec_wd.load_full();
                                // Cantidad REAL re-fetcheada tras la decisión de
                                // cerrar (protocolo X-009). B3.5 (auditoría):
                                // (a) match de LADO — en hedge hay DOS registros
                                //     por símbolo; el find anterior podía tomar
                                //     el lado OPUESTO y cerrar con la qty
                                //     equivocada (-2022 eterno);
                                // (b) Err de red ≠ posición inexistente: el
                                //     `.ok()` anterior confundía un fallo de
                                //     fetch con "ya no existe" y RESETEABA el
                                //     streak — el ciclo siguiente empezaba de
                                //     cero. Ahora Err conserva el streak y
                                //     reintenta el cierre.
                                match exec_esc.fetch_position_risk().await {
                                    Err(fe) => {
                                        telemetry_server::telemetry_log!(
                                            "⚠️ [NAKED-ESCALATION] re-fetch de {} falló ({}) — streak conservado, reintento en el próximo ciclo",
                                            close_sym, fe
                                        );
                                    }
                                    Ok(ps) => {
                                        let real_qty = ps
                                            .iter()
                                            .find(|r| {
                                                r.symbol == close_sym
                                                    && r.position_amt.abs() > 0.0
                                                    && (r.position_amt > 0.0) == close_long
                                            })
                                            .map(|r| r.position_amt.abs());
                                        if let Some(rq) = real_qty {
                                            let entrada =
                                                entrada_de_emergencia(&arena_wd, &close_sym, close_long);
                                            let close_res = match exec_esc
                                                .get_symbol_filter(&close_sym)
                                                .await
                                            {
                                                Ok(f) => {
                                                    let orden = exec_esc.execute_reduce_only_market(
                                                        &close_sym, close_long, rq, f.step_size,
                                                    );
                                                    con_su_entrada(entrada, orden).await
                                                }
                                                Err(e) => Err(format!("filtro: {e}")),
                                            };
                                            match close_res {
                                                Ok(()) => {
                                                    // N15 / CL-176 (censo C-F7b), como
                                                    // D-698: el fallo de la purga se
                                                    // reporta, porque una pierna que
                                                    // sobrevive dispara sobre la posición
                                                    // siguiente, y el log ya no dice
                                                    // «purgados» si no lo están. I-9
                                                    // (N15b): el fallo deja la purga
                                                    // pendiente; el vigilante la reintenta
                                                    // y el símbolo no admite entradas
                                                    // mientras tanto (purge_orphan_legs no
                                                    // la recogería con una reentrada ya
                                                    // abierta en el símbolo o el lado).
                                                    let purga = exec_esc
                                                        .cancel_position_oco_orders(
                                                            &close_sym,
                                                            close_long,
                                                        )
                                                        .await;
                                                    if let Err(e) = &purga {
                                                        telemetry_engine::telemetry_err!(
                                                            "⚠️ [NAKED-ESCALATION] {} cerrada pero brackets sin purgar: {}",
                                                            close_sym, e
                                                        );
                                                        anotar_purga_pendiente(&close_sym, close_long);
                                                        marcas_propias += 1;
                                                    }
                                                    naked_streak.remove(&clave);
                                                    // B3.19 — la emergencia también
                                                    // queda en el diario como estimación sin neto.
                                                    record_emergency_close(
                                                        &close_sym,
                                                        close_long,
                                                        rq,
                                                        &arena_wd,
                                                        entrada,
                                                        "NAKED-ESC",
                                                    );
                                                    if purga.is_ok() {
                                                        telemetry_server::telemetry_log!(
                                                            "🛑 [NAKED-ESCALATION] {} cerrada por emergencia — brackets purgados",
                                                            close_sym
                                                        );
                                                    } else {
                                                        telemetry_server::telemetry_log!(
                                                            "🛑 [NAKED-ESCALATION] {} cerrada por emergencia",
                                                            close_sym
                                                        );
                                                    }
                                                }
                                                Err(e) => {
                                                    telemetry_server::telemetry_log!(
                                                        "⚠️ [NAKED-ESCALATION] cierre de {} falló ({}) — streak conservado, reintento en el próximo ciclo",
                                                        close_sym, e
                                                    );
                                                }
                                            }
                                        } else {
                                            // La posición ya no existe (TP disparó o
                                            // cierre externo) y sus piernas pueden
                                            // seguir vivas: la purga de huérfanas de
                                            // esta auditoría corrió antes del bucle,
                                            // con la posición abierta. I-9 (N15b):
                                            // queda pendiente para el vigilante y el
                                            // símbolo no admite entradas hasta purgarla.
                                            naked_streak.remove(&clave);
                                            anotar_purga_pendiente(&close_sym, close_long);
                                            marcas_propias += 1;
                                        }
                                    }
                                }
                            }
                        } else {
                            naked_streak.remove(&clave);
                            // I-14 (N42): cubierta, la base pasa al acumulado de
                            // ahora; antes se borraba y el hueco siguiente
                            // contaba los rechazos viejos como nuevos.
                            naked_rejections.fijar(
                                &p.symbol,
                                is_long,
                                quantum_arena::protection_health::rejections_of(&p.symbol, is_long),
                            );
                        }
                    }
                    // B3.5b (auditoría) — posiciones cerradas: el streak
                    // heredado por una re-entrada futura era la receta del
                    // falso positivo de escalado y se purga; su base de
                    // rechazos se fija al acumulado de ahora (I-14, N42), así
                    // que la re-entrada sólo cuenta rechazos nuevos.
                    control_liquidacion.conservar_abiertas(&abiertas);
                    naked_streak.retain(|k, _| abiertas.contains(k));
                    naked_rejections.fijar_los_cerrados(
                        &abiertas,
                        quantum_arena::protection_health::rejections_of,
                    );
                    let completa = cerrar_lecturas_del_vigilante(
                        &mut reintento_lectura,
                        ticks,
                        events_at_start + marcas_propias,
                        &lecturas,
                    );
                    if completa {
                        purgas.fin_revision(turno_cierres);
                    }
                    if dirty {
                        if sin_leer > 0 {
                            telemetry_server::telemetry_log!(
                                "⚠️ [PROTECTION-WATCHDOG] {} posición(es) sin leer su protección: nada se coloca sobre ellas; se releen",
                                sin_leer
                            );
                        }
                        if naked_total > 0 {
                            telemetry_server::telemetry_log!(
                                "⚠️ [PROTECTION-WATCHDOG] {} posición(es) con gap de protección residual",
                                naked_total
                            );
                        } else if sin_leer == 0 {
                            telemetry_server::telemetry_log!(
                                "🐕 [PROTECTION-WATCHDOG] Auditoría reactiva: todas las posiciones cubiertas"
                            );
                        }
                        // B3.5b (auditoría) — sólo limpiar la bandera si NO
                        // llegó un evento terminal NUEVO durante esta
                        // auditoría (generación estable); si llegó, dejarla
                        // sucia para re-auditar en 5s, no en 60s.
                        // I-14 (N34, N44): ni con una lectura fallida.
                        if completa
                            && quantum_arena::protection_health::terminal_events_seen()
                                == events_at_start
                        {
                            quantum_arena::protection_health::clear_dirty();
                        }
                        // Un cierre que llega entre la comparación y el borrado no espera un minuto.
                        if completa
                            && !quantum_arena::protection_health::is_dirty()
                            && quantum_arena::protection_health::terminal_events_seen()
                                != events_at_start
                        {
                            quantum_arena::protection_health::mark_dirty();
                        }
                    }
                }
            });
        }

        // The PhaseOrchestrator is injected into the execution context
        let _msg_count: u64 = 0;
        let mut has_transitioned = false;
        // I-12 (Línea I, N48): a lo sumo un refresco de reintento de la transición en curso.
        let reintento_transicion = quantum_engine::host_oms::ReintentoTransicion::new();
        // The host is execution-backed (including demo-live). Its local close
        // estimates need entry evidence; research constructors remain isolated.
        // This is not proof of exchange exit settlement or account-generation identity.
        let mut engine_real = god_engine_core::GodEngineCore::new_with_outcome_context(
            Arc::clone(&arena_real),
            god_engine_core::outcome_context::OutcomeContext::ExchangeLocalEstimate,
        );
        engine_real.objetivo_paciente = exec.load().usa_objetivo_paciente();

        // ── F5.1: ENVOLVENTE KELLY BAYESIANA ───────────────────────────────────
        // El leverage YA NO sale de hardcodes (10/5): emerge del posterior del
        // edge con guard de ruina. Sin evidencia ⇒ f=0 ⇒ NO se opera hasta
        // acumular historial (directriz: la matemática decide, no constantes).
        let mut risk_envelope = risk_engine::kelly_envelope::RiskEnvelope::new();
        // CL-48: el estado aprendido de antes vivía en `data/` común a demo y
        // producción. No se migra (su procedencia no se puede atribuir): se
        // avisa y cada entorno arranca con el suyo.
        for heredado in [
            "kelly_envelope.json",
            "fee_breaker.json",
            "position_journal.jsonl",
            "trade_fills.jsonl",
        ] {
            if std::path::Path::new("data").join(heredado).exists() {
                telemetry_server::telemetry_log!(
                    "⚠️ [ESTADO] data/{} (común a demo y producción) se ignora; este entorno usa {}",
                    heredado,
                    quantum_arena::paths::env_data_path(heredado)
                );
            }
        }
        // HOST-005 — RESTAURAR la envolvente persistida: sin esto cada
        // reinicio borraba el posterior del edge (bootstrap perpetuo).
        let mut cierres = Arc::new(CierresContados::default());
        let mut revision_objetivos_ms = 0;
        let (mut consulta_objetivo_ms, mut turno_objetivo) = (0, 0);
        let (avisar_meta, avisos_meta) = std::sync::mpsc::channel::<(String, u64, bool)>();
        if restore_kelly_envelope(&mut risk_envelope, Arc::make_mut(&mut cierres)) {
            telemetry_server::telemetry_log!(
                "🧬 [KELLY] Envolvente restaurada de disco: n={:.0} trades (α={:.1}/β={:.1}), avg_win=${:.4}, avg_loss=${:.4} — sin bootstrap (HOST-005)",
                risk_envelope.posterior.n(),
                risk_envelope.posterior.alpha,
                risk_envelope.posterior.beta,
                risk_envelope.avg_win,
                risk_envelope.avg_loss
            );
        } else {
            telemetry_server::telemetry_log!(
                "🧬 [KELLY] Sin envolvente previa — posterior fresco de Jeffreys (HOST-005)"
            );
        }
        // DEMO-B: la guarda diaria congela al abrir el dia la evidencia que publica el nucleo (aqui,
        // tras restaurar la envolvente, y tras cada cierre que la actualiza).
        publicar_evidencia_diaria(&guarda_diaria, &risk_envelope);
        // CL-108 (C-F8, decisión del dueño «Guardar todo»): el estado
        // aprendido (cierres y evidencia por moneda, calibradores, freno de la
        // estrategia, riesgo y geometría medidos) se restaura antes de operar
        // y se guarda en cada cierre. Para empezar de cero, se borra el archivo.
        let ruta_estado = std::path::PathBuf::from(quantum_arena::paths::env_data_path(
            "estado_aprendido.json",
        ));
        // CL-108f (T2-1 de la Línea G): un archivo ilegible o de otra
        // versión no es un archivo ausente. El núcleo echa el freno de la
        // estrategia y esta sesión no guarda nada: el archivo queda intacto
        // hasta que el operador lo repare o lo retire.
        use god_engine_core::estado_aprendido::Arranque;
        let arranque = engine_real
            .arrancar_con_estado(god_engine_core::estado_aprendido::cargar(&ruta_estado));
        let guardar_estado = arranque.permite_guardar();
        match &arranque {
            Arranque::Restaurado { monedas, freno_echado } => telemetry_server::telemetry_log!(
                "🧠 [ESTADO] restaurado de {}: {} monedas, freno de la estrategia {}",
                ruta_estado.display(),
                monedas,
                if *freno_echado { "ECHADO" } else { "suelto" }
            ),
            Arranque::SinEstado => telemetry_server::telemetry_log!(
                "🧠 [ESTADO] sin estado aprendido previo en {}",
                ruta_estado.display()
            ),
            Arranque::Bloqueado(motivo) => telemetry_server::telemetry_log!(
                "⛔ [ESTADO] {} ilegible ({}): se conserva intacto y esta sesión no guarda nada; el freno de la estrategia queda ECHADO (no entran posiciones nuevas) hasta que el operador lo repare o lo retire",
                ruta_estado.display(),
                motivo
            ),
        }
        // CL-120 (T2-4 y T2-6 de la Línea G): el estado se escribe en un hilo
        // aparte, no en el del bucle de eventos (serializar y escribir unos
        // 0,5 MB por cierre). El bucle envía una foto cuando cambia la firma
        // del estado: con cada cierre aprendido (no con uno de papel) y, al
        // comprobarla cada 4 096 mensajes, con los ajustes del recuento que
        // hace la reconciliación. El escritor sólo escribe la foto más
        // reciente. Al apagar se envía la última y se espera a que termine.
        let (tx_estado, rx_estado) =
            std::sync::mpsc::channel::<god_engine_core::estado_aprendido::EstadoAprendido>();
        let escritor_estado = {
            let ruta = ruta_estado.clone();
            std::thread::Builder::new()
                .name("estado-aprendido".into())
                .spawn(move || {
                    while let Ok(mut foto) = rx_estado.recv() {
                        while let Ok(mas_reciente) = rx_estado.try_recv() {
                            foto = mas_reciente;
                        }
                        let _ = escribir_estado_aprendido(&ruta, &foto);
                    }
                })
        };
        if let Err(e) = &escritor_estado {
            telemetry_server::telemetry_log!(
                "⚠️ [ESTADO] sin hilo escritor ({}): el estado se escribe en el bucle",
                e
            );
        }
        let mut firma_estado = engine_real.firma_estado_aprendido();
        let mut mensajes_desde_firma: u32 = 0;
        let mut ultimo_envio_estado_ms: u64 = 0;
        const MIN_ESTADO_SAVE_INTERVAL_MS: u64 = 2_000;

        engine_real.reality.mode = god_engine_core::reality_physics::EngineMode::HyperRealistic;
        engine_real.set_model_rx(rx_real);

        // FASE AI ACTIVA: Carga de modelo inicial DarkAlpha 54D para inferencia inmediata en arranque (Punto #12)
        if let Ok(mut initial_nn) = dark_alpha_engine::DarkAlphaEngine::load_json("models/DarkAlpha_BTCUSDT.json") {
            let is_corrupt = initial_nn
                .layer1
                .weights
                .iter()
                .any(|&w| w.is_nan() || w.is_infinite());
            if !is_corrupt {
                initial_nn.init_buffers();
                engine_real.swing_nn = Some(initial_nn);
                telemetry_server::telemetry_log!("🧠 [GOD_ENGINE] DarkAlphaEngine 54D inicial cargado y activo desde el arranque (Punto #12).");
            }
        }

        // --- PHASE 3 WARMUP INJECTION ---
        telemetry_server::telemetry_log!("📥 [PHASE 3] Inyectando historial REST K-lines para calentar SwingState...");
        for (_i, sym) in symbols_clone.iter().enumerate() {
            // F5.4: índice acotado — universo dinámico mayor que los slots del
            // motor ya no pánico (abort) sino skip documentado.
            if _i >= engine_real.feature_engines.len() {
                telemetry_server::telemetry_log!(
                    "⚠️ [WARMUP] {} fuera de rango de feature_engines ({} slots) — omitido",
                    sym,
                    engine_real.feature_engines.len()
                );
                continue;
            }
            if let Some(klines) = historical_klines.get(sym) {
                // X-017 (REHAB-6): OHLCV REAL del REST — antes: closes con
                // banda sintética ±0.05% y volumen fijo 10 ⇒ v_t/ATR plano,
                // stops des-calibrados por horas. Ahora el rango y volumen
                // históricos verdaderos calibran hurst/spectral/omni Y v_t.
                for k in klines.iter() {
                    let [o, h, l, c, v] = *k;
                    if c > 0.0 {
                        engine_real.feature_engines[_i].process_kline(o, h, l, c, v);
                    }
                }
                telemetry_server::telemetry_log!(
                    "   ✅ Inyectadas {} K-lines 1m OHLCV real para {}",
                    klines.len(),
                    sym
                );
            }
        }
        // --------------------------------

        let mut shadow_forest = evolution_engine::random_forest::ShadowForest::new(initial_capital, initial_genome.clone(), 10);
        let pruebas = Arc::new(god_engine_core::CierresDePrueba::default());
        for motor in shadow_forest.engines.iter_mut().chain(std::iter::once(&mut engine_real)) {
            motor.cierres_de_prueba = Some(Arc::clone(&pruebas));
        }
        // CL-40: los universos del bosque evalúan SU genoma (no adoptan el
        // activo por su cuenta); se anota la generación de la que se
        // plantaron (si el almacén trae ya otro genoma, se replanta).
        // Fecha del `active.json` que el bosque ya leyó: sólo se relee cuando
        // cambia (mismo filtro que `refresh_models` del núcleo). Se toma ANTES
        // de leer: una escritura entre medias se vuelve a leer, no se pierde.
        let mtime_bosque = std::fs::metadata(quantum_arena::genome_store::active_json_path())
            .and_then(|m| m.modified())
            .ok();
        if let Some(env) = quantum_arena::genome_store::GenomeEnvelope::load_active() {
            shadow_forest.seguir_generacion(env.generation, &env.genome);
        }

        // I-7 (Línea I, rescate GLM-170): CERO E/S del almacén de genomas en
        // el hilo caliente. Antes el borde de cada 5000 mensajes ejecutaba
        // `metadata` + `load_active` (lectura+parse) y, en cosecha,
        // `promote` (escritura tmp + fsync + rename) + relectura DENTRO del
        // bucle: un fsync es un stall de 10-100+ ms con riesgo de watchdog.
        // Ahora un worker propietario ejecuta toda esa E/S fuera; el borde
        // pide SIN bloquear y aplica la respuesta en el borde SIGUIENTE
        // (aplicación diferida ≤5000 mensajes). El espejo de mtime (CL-40)
        // vive en el worker como única fuente.
        enum PedidoAlmacen {
            Sincronizar,
            Promover {
                genoma: Box<quantum_arena::genome::SuperGenotype>,
                razon: String,
            },
        }
        enum RespuestaAlmacen {
            Sincronizada {
                cambio: Option<(quantum_arena::genome_store::GenomeEnvelope, std::time::SystemTime)>,
            },
            Promocion(Result<(quantum_arena::genome_store::GenomeEnvelope, std::time::SystemTime), String>),
        }
        fn mtime_almacen() -> Option<std::time::SystemTime> {
            std::fs::metadata(quantum_arena::genome_store::active_json_path())
                .and_then(|m| m.modified())
                .ok()
        }
        let (tx_almacen, rx_almacen) = std::sync::mpsc::channel::<PedidoAlmacen>();
        let (tx_desde_almacen, rx_desde_almacen) = std::sync::mpsc::channel::<RespuestaAlmacen>();
        let _hilo_almacen = {
            let espejo_inicial = mtime_bosque;
            std::thread::Builder::new()
                .name("almacen-genomas".to_string())
                .spawn(move || {
                    let mut espejo = espejo_inicial;
                    while let Ok(pedido) = rx_almacen.recv() {
                        match pedido {
                            PedidoAlmacen::Sincronizar => {
                                // CL-40: sólo se relee cuando cambió la fecha
                                // del `active.json` (mismo filtro que
                                // `refresh_models` del núcleo).
                                let mtime = mtime_almacen();
                                let cambio = if mtime.is_some() && mtime != espejo {
                                    espejo = mtime;
                                    quantum_arena::genome_store::GenomeEnvelope::load_active()
                                        .map(|env| (env, mtime.unwrap_or(std::time::UNIX_EPOCH)))
                                } else {
                                    None
                                };
                                let _ = tx_desde_almacen.send(RespuestaAlmacen::Sincronizada { cambio });
                            }
                            PedidoAlmacen::Promover { genoma, razon } => {
                                // T-03 — EMBUDO ÚNICO con el gate de
                                // bounds/RR del almacén; CL-40c: se relee lo
                                // que quedará en disco (serde sin
                                // `float_roundtrip` puede mover 1 ulp).
                                let r = quantum_arena::genome_store::GenomeEnvelope::promote(
                                    *genoma,
                                    "shadow_forest_harvest",
                                    &razon,
                                )
                                .map_err(|e| e.to_string())
                                .and_then(|env| {
                                    let mtime = mtime_almacen();
                                    let leido =
                                        quantum_arena::genome_store::GenomeEnvelope::load_active()
                                            .filter(|l| l.generation == env.generation)
                                            .unwrap_or(env);
                                    espejo = mtime;
                                    Ok((leido, mtime.unwrap_or(std::time::UNIX_EPOCH)))
                                });
                                let _ = tx_desde_almacen.send(RespuestaAlmacen::Promocion(r));
                            }
                        }
                    }
                })
        };

        // Control diagnóstico sin muestreo. Un canal lleno deja un salto visible
        // en el ordinal. Nunca se espera al simulador para decidir ni despachar.
        let (tx_parejo, rx_parejo) = crossbeam_channel::bounded::<EventoControl>(512);
        let mut seguimiento_bot = SeguimientoControl::default();
        for (i, ranuras) in seguimiento_bot.anteriores.iter_mut().enumerate() {
            *ranuras = ranuras_abiertas(&engine_real.arena, i);
            seguimiento_bot.ocupadas += usize::from(ranuras.iter().any(Option::is_some));
        }
        let mut ordinal_parejo = u64::from(seguimiento_bot.ocupadas != 0);
        let mut epoca_pareja = (estado_cola.descartados(), quantum_arena::symbol_registry::generacion(), shadow_forest.generacion_base);
        let mut cinta;
        let hilo_parejo = {
            let registro = Arc::clone(&engine_real.arena.registry);
            for clave in ["drift_control_parejo_pct", "drift_control_parejo_aviso"] {
                registro.register_or_update(clave, omniscient_registry::ParameterKind::Fixed, f64::NAN, "control_parejo");
            }
            let genoma = shadow_forest.genomes[0].clone();
            let mut historia = historical_klines;
            let velas: Vec<Vec<[f64; 5]>> = symbols_clone.iter().take(quantum_arena::state::MAX_COINS)
                .map(|s| historia.remove(s).unwrap_or_default()).collect();
            cinta = Grabador::abrir(contexto_arranque.perfil(), &engine_real, &initial_genome,
                initial_capital, &symbols_clone, &velas, sha256_del_ejecutable);
            std::thread::Builder::new()
                .name("control-parejo".into())
                .stack_size(32 * 1024 * 1024)
                .spawn(move || medir_control(rx_parejo, registro, genoma, initial_capital, velas))
        };
        if hilo_parejo.is_err() {
            publicar_control(&engine_real.arena.registry, DictamenControl::SinDato);
        }

        // XXXVI: per-observation accounting proxy, NOT independent backtest/live evidence.
        // Recovery owns only a core entry veto; global/executor latches are independent.
        let drift_auditor = audit_engine::drift_auditor::DriftAuditor::new(0.05);
        // Ten observations is retained policy, not a calibrated confidence level.
        let mut drift_recovery = audit_engine::drift_auditor::DriftRecovery::new(
            std::num::NonZeroU32::new(10).expect("nonzero fixed recovery policy"),
        );

        // F4.8 — TrajectoryAuditor CONECTADO (era fantasma: solo sus tests lo
        // usaban): track por posición viva de la coherencia entre la
        // trayectoria esperada (magnitud/volumen/duración del genoma) y la
        // REALIDAD tick a tick. Detecta VolumeStarvation, MomentumReversal y
        // TimeExhaustion mientras la posición está abierta — no después, cuando
        // el PnL ya se perdió.
        let mut trajectory_auditor =
            audit_engine::trajectory_auditor::TrajectoryAuditor::new(30);

        let instant_baseline = std::time::Instant::now();
        let local_ms_now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as i64;
        let epoch_baseline_ms = local_ms_now + ntp_offset_ms;
        // RB-N1: el sincronizador mide su corrección contra ESTA proyección
        // (la que consume la edad del dato), no contra un ancla propia: así
        // absorbe también el error del offset de arranque y el relevo de
        // generación en la transición a mainnet no la reinicia.
        SINCRONIZADOR_NTP.fijar_ancla(epoch_baseline_ms, instant_baseline);
        // I-2b (Línea I): deriva D del reloj de pared frente a la proyección
        // de arriba; se mide cada 100 mensajes y acompaña a los avisos.
        let mut deriva_reloj_ms: i64 = 0;

        // RET-45 / F472 (RB-M1a, 2026-10-19): ya no hay un libro con BTreeMap
        // por símbolo. Se alimentaba con el nivel 0 de cada @depth5, nunca
        // borraba un nivel (un snapshot no trae cantidad 0) y nadie lo leía:
        // crecía hasta la reconexión. El OBI y el microprecio salen de
        // `orderbook::microestructura_mejor_nivel` sobre el snapshot del
        // mensaje. Slots del universo de arranque (indexación de `symbol_to_id`):
        let n_slots_libro = symbols_clone.len();
        // P-5 (PREDICTORES / ENTES): tracker de volumen institucional por
        // símbolo — z-score de burst sobre el flujo @trade REAL (la clase
        // estaba exportada con CERO call sites). `whale_burst_z` al registry.
        let mut whale_trackers: Vec<feature_engine::InstitutionalVolumeTracker> = symbols_clone
            .iter()
            .map(|_| feature_engine::InstitutionalVolumeTracker::default())
            .collect();
        // P-6 — detector de spoofing por símbolo: evaporación de muros L2
        // (los 5 niveles del stream alimentan evaluate_wall_decay).
        let mut spoof_detectors: Vec<feature_engine::SpoofingDetector> = symbols_clone
            .iter()
            .map(|_| feature_engine::SpoofingDetector::default())
            .collect();
        // LG-2: precio del último tick descartado por el filtro de salto, por moneda.
        let mut salto_pendiente: Vec<f64> = vec![0.0; quantum_arena::state::MAX_COINS];
        let mut msg_count: u64 = 0;
        let histograma_latencia = flight_recorder::LzcntLogHistogram::new();
        // D-610: guardia de secuencia del libro, un estado por símbolo del
        // universo (misma indexación que `symbol_to_id`).
        let mut book_seq_guard = parsers::BookSequenceGuard::new(n_slots_libro);
        use god_engine_core::puerta_libro::{Comparacion, Libro};
        let puerta_activa = std::env::var("TG_PUERTA_LIBRO").as_deref() == Ok("1");
        let mut libros_puerta: Vec<_> = (0..engine_real.arena.coins.len())
            .map(|_| Libro::nuevo())
            .collect();
        let mut descartes_libro = estado_cola.descartados();
        let mut consecutive_slow_ticks: u32 = 0;
        // CL-139 (C-F6): avisos con tope por tiempo, no por evento. Sin él,
        // LATENCY_PANIC escribía una línea por evento lento (≈ 3,7 GB/día a
        // 500 ev/s), LIQUIDATION REJECT una por liquidación rechazada y el
        // espectro, contado en mensajes, crecía con la tasa del feed. El
        // reloj es el monótono del proceso (`instant_baseline`).
        let mut aviso_latencia = telemetry_server::estrangulador::Estrangulador::new(10_000);
        let mut aviso_liquidacion = telemetry_server::estrangulador::Estrangulador::new(60_000);
        let mut cadencia_espectro = telemetry_server::estrangulador::Estrangulador::new(60_000);
        // CL-139b: el kill switch avisa al entrar en pánico, no en cada racha.
        let mut aviso_kill_switch = telemetry_server::estrangulador::Estrangulador::new(60_000);
        // RB-E2: embudo vivo. Una línea por minuto con lo que detiene cada
        // entrada (ticks bloqueados por causa, escudos, ranura, riesgo por
        // motivo, consejo, ML-GATE, margen y fase) y su cuello de botella; cada
        // 60 ventanas, el informe completo de `direction_diag`. Sólo lee
        // contadores: ninguna decisión depende de ellos.
        let mut embudo_vivo = god_engine_core::embudo_vivo::EmbudoVivo::new(60_000);
        let mut ventanas_embudo: u64 = 0;
        let mut margen_cartera_sin_evidencia_anterior = 0;
        let mut ordenes_sin_permiso_de_fase: u64 = 0;

        // FASE 6 (EVENT LOOP)
        god_engine_core::bootloader::SystemDiagnostics::execute_phase_6_hft();

        // I-6 (Línea I): consumidor listo; los lectores WS conectan ahora.
        drop(consumidor_listo);
        telemetry_server::telemetry_log!("🔗 [WS] consumidor listo: los lectores conectan");

        let mut rx_events = parsers::Rafagas::nueva(rx_events, &estado_cola);
        while let Ok(mensaje_ws) = rx_events.recv() {
            // I-2a (Línea I): el instante de recepción en el lector viaja con
            // el mensaje; separa la espera en cola de la red (I-2b).
            let recibido_ws = mensaje_ws.recibido;
            let mut msg_bytes = mensaje_ws.datos;
            // CERT-M4-H02: el centinela de shutdown despierta el recv; el
            // flag ordena el drenaje (el mensaje mismo se descarta).
            if shutdown_flag.load(std::sync::atomic::Ordering::SeqCst) {
                break;
            }
            if let Some(cobertura) = engine_real.drenar_auditor(&mut canal_auditor) {
                telemetry_engine::telemetry_err!(
                    "[AUDITOR] muestra incompleta ({} sin entregar) {:?}",
                    cobertura.faltan, cobertura
                );
            }
            // CL-120 (T2-4): los ajustes de la reconciliación (otra tarea)
            // cambian el recuento sin pasar por un cierre del núcleo.
            mensajes_desde_firma = mensajes_desde_firma.wrapping_add(1);
            if guardar_estado && mensajes_desde_firma % 4_096 == 0 {
                let ahora_ms = instant_baseline.elapsed().as_millis() as u64;
                if ahora_ms.saturating_sub(ultimo_envio_estado_ms) >= MIN_ESTADO_SAVE_INTERVAL_MS {
                    let firma = engine_real.firma_estado_aprendido();
                    if firma != firma_estado {
                        firma_estado = firma;
                        ultimo_envio_estado_ms = ahora_ms;
                        enviar_estado_aprendido(&tx_estado, &ruta_estado, engine_real.estado_aprendido());
                    }
                }
            }
            // F1-062 (Ola Ω171): Prevención de estado absorbente en DriftRecovery.
            // Si el veto de deriva está activo con 0 posiciones abiertas y 60s sin incidentes,
            // se auto-libera para que el motor pueda reanudar operaciones sin reinicio de proceso.
            if drift_recovery.is_blocked() && mensajes_desde_firma % 256 == 0 {
                let ahora_ms = instant_baseline.elapsed().as_millis() as u64;
                let hay_abiertas = engine_real.arena.coins.iter().any(|c| c.positions.open_positions_count() > 0);
                if !hay_abiertas && drift_recovery.try_idle_recovery(ahora_ms, 60_000, 0) {
                    engine_real.set_drift_entry_veto(false);
                    telemetry_engine::telemetry!(
                        "✅ [DRIFT-PROXY] Auto-recuperación: 0 posiciones abiertas y 60s sin fallos contables (liberación de estado absorbente F1-062)"
                    );
                }
            }
            // CL-52: la reconexión llega en banda (centinela) o, si la cola
            // llena se llevó el centinela, por la marca de la cola; en ese
            // caso el mensaje en la mano ya es posterior y se procesa tras
            // reiniciar. Va antes de cualquier consumo del mensaje. CL-52b:
            // la marca se publica justo después del descarte, así que en una
            // carrera el reinicio puede llegar unos mensajes tarde (ver
            // `EstadoCola::tomar_reconexion_perdida`).
            let descartes = rx_events.marca.0;
            if descartes != descartes_libro {
                // La cola no identifica la moneda del mensaje perdido.
                libros_puerta.iter_mut().for_each(Libro::reiniciar);
                engine_real.reiniciar_paredes();
                descartes_libro = descartes;
            }
            let es_centinela = msg_bytes == data_ingest::cola_ws::CENTINELA_RECONEXION;
            let centinela_perdido = rx_events.marca.1;
            if es_centinela || centinela_perdido {
                telemetry_server::telemetry_log!("🧹 [AUTO-HEALING] Reconnect signal received. Resetting feed sequence state (preserving warm multi-scale K-line/ATR estimators)...");
                // KILL1-a: al reconectar el WS se invalida la muestra previa de latencia/edad
                // para que un valor congelado anterior al corte no dispare strikes falsos.
                engine_real.arena.last_ws_event_time_ms.store(0, Ordering::Release);
                if let Some(publica) = &latencia_publica_acotada {
                    MuestraPublicaLatencia::publicar(publica, true, None);
                }
                engine_real
                    .arena
                    .last_ws_red_reloj_ms
                    .store(0, Ordering::Relaxed);
                engine_real
                    .arena
                    .last_ws_espera_local_ms
                    .store(0, Ordering::Relaxed);
                engine_real
                    .arena
                    .last_ws_latency_ms
                    .store(if ventana_rtt_min { u64::MAX } else { 0 }, Ordering::Relaxed);
                let corr_reconn = engine_real
                    .arena
                    .server_time_correction_ms
                    .load(Ordering::Relaxed);
                let ahora_reconn = Instant::now();
                let trans_reconn = i64::try_from(
                    ahora_reconn
                        .saturating_duration_since(instant_baseline)
                        .as_millis(),
                )
                .unwrap_or(i64::MAX);
                let now_reconn_ms = epoch_baseline_ms
                    .saturating_add(corr_reconn)
                    .saturating_add(trans_reconn);
                engine_real
                    .arena
                    .last_ws_reconexion_srv_ms
                    .store(now_reconn_ms, Ordering::Relaxed);
                engine_real.reset_engines();
                if let Some(c) = &mut cinta { c.reiniciar(); }
                ordinal_parejo = ordinal_parejo.wrapping_add(1);
                // CERT-M1-H02: resetear el guard de secuencia del libro —
                // sin esto, cada símbolo descartaba hasta 50 mensajes depth
                // consecutivos tras la reconexión (>1300 actualizaciones de
                // libro perdidas por reconnect con 26+ símbolos).
                book_seq_guard = parsers::BookSequenceGuard::new(n_slots_libro);
                libros_puerta.iter_mut().for_each(Libro::reiniciar);
                telemetry_server::telemetry_log!("✅ [AUTO-HEALING] Book sequence guard and micro buffers reset. Multi-scale feature calibration preserved.");

                if privada {
                    let rx_rest = Arc::clone(&exec);
                    rt_handle.spawn(async move {
                        telemetry_server::telemetry_log!("🔄 [REST-SYNC] Fetching truth from Binance API...");
                        if let Ok(positions) = rx_rest.load().fetch_open_positions().await {
                            telemetry_server::telemetry_log!("✅ [REST-SYNC] Binance reports {} active open positions.", positions.len());
                        }
                    });
                }
                if es_centinela {
                    continue;
                }
            }

            let start = Instant::now();

            let is_trade = memchr::memmem::find(&msg_bytes, b"\"e\":\"trade\"").is_some();
            let is_kline = memchr::memmem::find(&msg_bytes, b"\"e\":\"kline\"").is_some();
            let is_depth = memchr::memmem::find(&msg_bytes, b"\"e\":\"depthUpdate\"").is_some();
            // XXXIII: sampled forceOrder snapshots, not a complete liquidation tape.
            // Checked JSON preserves symbol/time and distinguishes UM from CM units.
            let is_force_order = memchr::memmem::find(&msg_bytes, b"forceOrder").is_some();
            if is_force_order && !is_trade && !is_kline && !is_depth {
                match data_ingest::liquidation::decode_liquidation_snapshots(&msg_bytes) {
                    Ok(batch) => {
                        let reloj_ms = instant_baseline.elapsed().as_millis() as u64;
                        for (index, reason) in batch.rejected {
                            if let Some(n) = aviso_liquidacion.admitir(reloj_ms) {
                                telemetry_server::telemetry_log!("[LIQUIDATION REJECT] record={} reason={:?} (+{} rechazos sin aviso desde el anterior)", index, reason, n);
                            }
                        }
                        for snapshot in batch.snapshots {
                            let observation = god_engine_core::liquidation_feed::LiquidationObservation {
                                symbol: snapshot.symbol,
                                event_time_ms: snapshot.event_time_ms,
                                trade_time_ms: snapshot.trade_time_ms,
                                is_buy: snapshot.side == data_ingest::liquidation::LiquidationSide::Buy,
                                reported_filled_notional: snapshot.reported_filled_notional,
                            };
                            if let Err(reason) = engine_real.observe_liquidation(observation) {
                                if let Some(n) = aviso_liquidacion.admitir(reloj_ms) {
                                    telemetry_server::telemetry_log!("[LIQUIDATION REJECT] reason={} (+{} rechazos sin aviso desde el anterior)", reason, n);
                                }
                            }
                        }
                    }
                    Err(reason) => {
                        if let Some(n) = aviso_liquidacion.admitir(instant_baseline.elapsed().as_millis() as u64) {
                            telemetry_server::telemetry_log!("[LIQUIDATION REJECT] frame reason={:?} (+{} rechazos sin aviso desde el anterior)", reason, n);
                        }
                    }
                }
                msg_count += 1;
                continue;
            }

            // CARTERA-3a (F1 sombra): `!assetIndex@arr` del socket de mercado.
            // Rama propia y barata: un memmem por mensaje (sin asignaciones);
            // el parseo y la inserción sólo ocurren en el frame del índice
            // (~1/s), nunca en el camino de los trades.
            if !is_trade
                && !is_kline
                && !is_depth
                && !is_force_order
                && memchr::memmem::find(&msg_bytes, b"assetIndex").is_some()
            {
                if let Some(cartera) = &freno_cartera {
                    cartera.aplicar_indice_de_mercado(&msg_bytes, recibido_ws);
                } else {
                    execution_engine::colateral_index::CatalogoColateral::aplicar_frame_ws(
                        &catalogo_cartera,
                        &msg_bytes,
                        recibido_ws,
                    );
                }
                msg_count += 1;
                continue;
            }

            let mut parsed_sym_opt = None;
            let mut current_price = 0.0;
            let mut qty = 0.0;
            let mut is_kline_closed = false;
            let mut event_time = 0i64;
            let mut depth_obi = 0.0;
            let mut depth_micro_div = 0.0;
            let mut dbp = 0.0;
            let mut dap = 0.0;
            let mut dbq = 0.0;
            let mut daq = 0.0;

            // F5.4 — FIX UB: from_utf8_unchecked sobre bytes de RED era UB
            // instantáneo ante payload corrupto. Los parsers son zero-copy
            // in-place (necesitan &mut str): VALIDAR UTF-8 primero y solo
            // entonces mutar — la mutación de los parsers preserva ASCII
            // (invariante documentada), la validez se mantiene. Inválido: fuera.
            if std::str::from_utf8(&msg_bytes).is_err() {
                libros_puerta.iter_mut().for_each(Libro::reiniciar);
                engine_real.reiniciar_paredes();
                msg_count += 1;
                continue;
            }
            let msg_str = unsafe { std::str::from_utf8_unchecked_mut(&mut msg_bytes) };

            let mut is_buyer_maker = false;
            let mut foto_puerta = None;
            let mut operacion_puerta = None;
            if is_trade {
                if let Some((e, t, p, q, m, sym, id)) = parsers::parse_binance_trade_con_id(msg_str) {
                    operacion_puerta = Some((id, if t > 0 && t <= e { t as u64 } else { 0 }));
                    event_time = e;
                    parsed_sym_opt = Some(sym);
                    current_price = p;
                    qty = q;
                    is_buyer_maker = m;
                }
            } else if is_kline {
                if let Some((e, sym, _, _, _, p, v, c)) = parsers::parse_binance_kline(msg_str) {
                    event_time = e;
                    parsed_sym_opt = Some(sym);
                    current_price = p;
                    qty = v;
                    is_kline_closed = c;
                }
            } else if is_depth {
                // P-6 — UN solo parse con TODOS los niveles (@depth5): el
                // best se deriva del nivel 0 y los muros máximos alimentan
                // el SpoofingDetector por símbolo (mismo costo: un parse
                // simd_json, arrays del caller, zero-alloc).
                let mut lvl_bids = [(0.0f64, 0.0f64); 5];
                let mut lvl_asks = [(0.0f64, 0.0f64); 5];
                if let Some((e, sym, update_id, n_lv, corte, previo)) =
                    parsers::parse_binance_depth5_con_secuencia(msg_str, &mut lvl_bids, &mut lvl_asks)
                {
                    let (bp, bq) = lvl_bids[0];
                    let (ap, aq) = lvl_asks[0];
                    // D-610 (DÉCIMA OLA): el `u` del libro se extraía y se descartaba.
                    // Un mensaje no posterior al último aceptado —rancio tras una
                    // reconexión, reordenado o duplicado— ya no actualiza el libro
                    // local ni alimenta OBI, OFI y microprecio.
                    if let Some(sym_id) = symbol_to_id.get(sym).copied() {
                        match book_seq_guard.check(sym_id, update_id) {
                            parsers::SeqVerdict::Accept => {}
                            parsers::SeqVerdict::Stale => {
                                if let Some(paredes) = engine_real.paredes_de(sym_id, sym) {
                                    *paredes = Default::default();
                                }
                                if let Some(libro) = libros_puerta.get_mut(sym_id) {
                                    libro.reiniciar();
                                }
                                if book_seq_guard.dropped.is_power_of_two() {
                                    telemetry_engine::telemetry_err!(
                                        "⚠️ [D-610 LIBRO] {} update_id {} no posterior al último aceptado: mensaje rancio, duplicado o fuera de orden descartado ({} descartes).",
                                        sym, update_id, book_seq_guard.dropped
                                    );
                                }
                                msg_count += 1;
                                continue;
                            }
                            parsers::SeqVerdict::Resync => {
                                if let Some(paredes) = engine_real.paredes_de(sym_id, sym) {
                                    *paredes = Default::default();
                                }
                                if let Some(libro) = libros_puerta.get_mut(sym_id) {
                                    libro.reiniciar();
                                }
                                telemetry_engine::telemetry_err!(
                                    "🔄 [D-610 LIBRO] {} secuencia resincronizada en update_id {} tras {} descartes consecutivos (reinicio de secuencia del exchange).",
                                    sym, update_id, parsers::BookSequenceGuard::RESYNC_AFTER
                                );
                            }
                        }
                    }
                    event_time = e;
                    parsed_sym_opt = Some(sym);
                    dbp = bp; dap = ap; dbq = bq; daq = aq;
                    // El parser clásico compacta niveles defectuosos. Solo una foto completa
                    // sirve para comparar L1 con L2–L5.
                    if n_lv == 5 && update_id > 0 {
                        foto_puerta = Some((corte, update_id as u64, previo, [lvl_bids, lvl_asks]));
                    }
                    current_price = (bp + ap) * 0.5;
                    qty = (bq + aq) * 0.5;
                    // RET-45 (UNIFICAR): una sola fórmula, certificada bit a
                    // bit contra el cálculo en línea que había aquí.
                    (depth_obi, depth_micro_div) =
                        quantum_engine::orderbook::microestructura_mejor_nivel(bp, bq, ap, aq);
                    // P-6 — ENTE SPOOFING: muros máximos por lado (notional
                    // del peor nivel lleno) → detector de evaporación por
                    // símbolo; score publicado al registry. Fuera del camino
                    // de decisión: sólo computa y publica.
                    if n_lv >= 2 {
                        if let Some(sym_id) = symbol_to_id.get(sym).copied() {
                            if sym_id < spoof_detectors.len() {
                                let mut max_bid_wall = 0.0f64;
                                let mut max_ask_wall = 0.0f64;
                                for &(p, q) in lvl_bids.iter().take(n_lv) {
                                    max_bid_wall = max_bid_wall.max(p * q);
                                }
                                for &(p, q) in lvl_asks.iter().take(n_lv) {
                                    max_ask_wall = max_ask_wall.max(p * q);
                                }
                                let score = spoof_detectors[sym_id].evaluate_wall_decay(
                                    max_bid_wall,
                                    max_ask_wall,
                                    e as u64,
                                );
                                // CL-49: se publica cada evaluación, también el
                                // valor nulo. Antes sólo un score > 0,05: el
                                // último pico quedaba pegado aunque el detector
                                // ya lo hubiera dejado decaer.
                                god_engine_core::entes_consejo::publicar(
                                    &engine_real.arena.registry,
                                    sym_id,
                                    sym,
                                    god_engine_core::entes_consejo::SPOOF,
                                    god_engine_core::entes_consejo::valor_spoof(score),
                                );
                            }
                        }
                    }
                }
            }

            if (is_depth || is_trade) && parsed_sym_opt.is_none() {
                libros_puerta.iter_mut().for_each(Libro::reiniciar);
                engine_real.reiniciar_paredes();
            }

            // FASE 23: QUANTUM LATENCY KILL-SWITCH (Optimized via TSC)
            // I-5 (Línea I, GLM-173) — el reloj de la edad es la PROYECCIÓN
            // MONÓTONA: epoch_baseline (época del arranque, ya alineada al
            // servidor con el offset inicial) + tiempo monótono transcurrido
            // + la corrección del sincronizador medida contra ESA MISMA
            // proyección (deriva del oscilador, sin saltos de w32time). El
            // viejo camino (#657) releía el offset NTP referido al reloj de
            // pared ACTUAL: una corrección de w32time de −2 s a mitad de
            // sesión entraba en red+reloj como +2000 ms fantasma (mezcla de
            // épocas). El offset de pared (server_time_offset_ms) sigue
            // usándolo la firma de órdenes, que SÍ quiere la pared corregida.
            let reloj = if ventana_rtt_min {
                SINCRONIZADOR_NTP.evidencia_proyeccion()
            } else {
                None
            };
            let correccion_proyeccion = reloj.map_or_else(
                || engine_real.arena.server_time_correction_ms.load(Ordering::Relaxed),
                execution_engine::ntp::EvidenciaProyeccion::correccion_ms,
            );
            // I-2b (Línea I): un solo instante para la edad total y para la
            // espera local; la edad se descompone en red+reloj y cola local.
            // Las decisiones de entrada siguen con la edad TOTAL: un dato
            // viejo no debe abrir posiciones aunque la red esté sana. Sólo
            // el sistema inmune (aplanado total) pasa a red+reloj (I-3a).
            let ahora_mono = Instant::now();
            let now_ms = epoch_baseline_ms + correccion_proyeccion
                + ahora_mono.saturating_duration_since(instant_baseline).as_millis() as i64;
            let edad = data_ingest::edad_feed::EdadEvento::medir(
                event_time,
                now_ms,
                ahora_mono.saturating_duration_since(recibido_ws),
            );
            let latency_ms = edad.total_ms;
            let edad_acotada = reloj.and_then(|reloj| {
                let correcciones = reloj.correcciones_vigentes(ahora_mono)?;
                let proyeccion = execution_engine::ntp::proyeccion_srv(
                    epoch_baseline_ms,
                    ahora_mono.saturating_duration_since(instant_baseline),
                );
                let edad = data_ingest::edad_feed::EdadAcotada::medir(
                    event_time,
                    proyeccion,
                    correcciones,
                    ahora_mono.saturating_duration_since(recibido_ws),
                )?;
                Some((edad, reloj))
            });
            let edad_para_freno = if ventana_rtt_min {
                edad_acotada.map(|(edad, _)| edad.maxima.total_ms)
            } else {
                Some(latency_ms)
            };
            estado_cola.registrar_espera_local(edad.espera_local_ms.max(0) as u64);
            let mut latency_panic = false;

            // X-010 (REHAB-4): WRITER de latencia en el feed real. La métrica
            // arena.last_ws_latency_ms estaba SIEMPRE en 0 (sus writers vivían
            // solo en código muerto) ⇒ el interlock del core y la rama de
            // latencia del sistema inmune jamás disparaban — ni ante muerte
            // silenciosa del feed. Ahora: cada evento vivo escribe la latencia
            // real y LIMPIA el flag de stall del watchdog (puente global).
            // I-1b (Línea I): las señales de salud del feed de decisión las
            // escriben sólo los eventos públicos (libro y trades). Con un lector
            // por categoría, una vela del lector de mercado borraría la marca de
            // stall que pone el lector público y ocultaría su corte.
            let es_publico = is_trade || is_depth;
            if es_publico && (event_time > 0 || ventana_rtt_min) {
                engine_real
                    .arena
                    .last_ws_latency_ms
                    .store(edad_para_freno.map_or(u64::MAX, |ms| ms.max(0) as u64), Ordering::Relaxed);
            }
            let muestra_publica = if event_time > 0 && es_publico {
                engine_real
                    .arena
                    .last_ws_red_reloj_ms
                    .store(edad.red_reloj_ms, Ordering::Relaxed);
                engine_real
                    .arena
                    .last_ws_espera_local_ms
                    .store(edad.espera_local_ms.max(0) as u64, Ordering::Relaxed);
                engine_real
                    .arena
                    .last_ws_event_time_ms
                    .store(event_time, Ordering::Relaxed);
                engine_real
                    .arena
                    .last_ws_reconexion_srv_ms
                    .store(0, Ordering::Relaxed);
                let secuencia = engine_real
                    .arena
                    .ws_eventos_publicos
                    .fetch_add(1, Ordering::Release)
                    .wrapping_add(1);
                Some(MuestraPublicaLatencia { secuencia, acotada: edad_acotada })
            } else {
                None
            };
            if let Some(publica) = &latencia_publica_acotada {
                MuestraPublicaLatencia::publicar(publica, es_publico, muestra_publica);
            }
            if muestra_publica.is_some() {
                quantum_arena::feed_health::clear();
            }

            let panic_threshold = engine_real.arena.config.latency_ms_panic_threshold.load(std::sync::atomic::Ordering::Relaxed) as i64;

            // Phase 4: Synthetic Volatility Kill Switch
            // T-3 (pedido 20261111-1540): la decisión vive en una función
            // pura con pruebas (`edad_feed::decidir_freno_latencia`); misma
            // regla de siempre: edad TOTAL contra el gen, racha de 10.
            let freno = data_ingest::edad_feed::decidir_freno_latencia(
                event_time > 0,
                edad_para_freno,
                panic_threshold,
                consecutive_slow_ticks,
            );
            consecutive_slow_ticks = freno.racha;
            latency_panic |= freno.vetar_entradas;

            if freno.armar_kill_switch {
                if let Some(n) = aviso_kill_switch.admitir(instant_baseline.elapsed().as_millis() as u64) {
                    telemetry_server::telemetry_log!("🚨 [KILL_SWITCH] Latencia > {}ms detectada por 10 ticks (última: red+reloj {} ms, cola local {} ms, deriva del reloj {} ms). Volatilidad Sintética activada. SCALP DESACTIVADO. (+{} rachas sin aviso desde el anterior)", panic_threshold, edad.red_reloj_ms, edad.espera_local_ms, deriva_reloj_ms, n);
                }
            }

            if freno.evento_lento {
                if let Some(n) = aviso_latencia.admitir(instant_baseline.elapsed().as_millis() as u64) {
                    telemetry_server::telemetry_log!("⚠️ [LATENCY_PANIC] Delta = {}ms (>{panic_threshold}ms limit; red+reloj {} ms, cola local {} ms, deriva del reloj {} ms). Skiping O(1) Scalp execution. (+{} eventos lentos sin aviso desde el anterior)", edad_para_freno.unwrap_or(latency_ms), edad.red_reloj_ms, edad.espera_local_ms, deriva_reloj_ms, n);
                }
            }

            if let Some(parsed_sym) = parsed_sym_opt {
                // Incluye las rotaciones en vivo. Conservamos los índices del registro de mercado.
                if !execution_engine::reparto::del_bot(parsed_sym) {
                    msg_count += 1;
                    continue;
                }
                // CERT-M1-C01: symbol_to_id está CONGELADO al arranque —
                // cuando el universe manager rota símbolos, los NUEVOS
                // llegan por el WS pero el HashMap no los conoce y son
                // silenciosamente descartados (universo fantasma en el
                // CONSUMIDOR). Ahora: primero el HashMap (rápido), y si
                // no está, el REGISTRY DINÁMICO (que SÍ se actualiza en
                // vivo por update_registry). Si el registry lo conoce,
                // procesarlo; si no, descartar como antes.
                let coin_id = match symbol_to_id.get(parsed_sym).copied() {
                    Some(id) => id,
                    None => {
                        // Fallback dinámico: el registry se actualiza al rotar
                        match quantum_arena::symbol_registry::try_index(parsed_sym) {
                            Some(id) if id < engine_real.arena.coins.len() => {
                                id
                            }
                            _ => {
                                msg_count += 1;
                                continue;
                            }
                        }
                    }
                };

                // F5.4 — GUARD DE ORIGEN: acota TODOS los índices aguas abajo
                // (coins[coin_id], feature_engines[coin_id] en core y aquí).
                // Antes: símbolo fuera del universo ⇒ índice pánico ⇒ abort
                // del proceso con posiciones abiertas.
                if coin_id >= engine_real.arena.coins.len() {
                    msg_count += 1;
                    continue;
                }

                // L-1: Ingesta de Microestructura Física en la Arena Viva (CVD y Muros L2)
                // Corrige la ceguera de volumen agresivo y profundidad del libro en vivo (Causa Forense #D117).
                // D-708: el flujo agregado (CVD) lo actualiza el núcleo dentro de
                // `process_event` —misma fuente para vivo, forense y replay—;
                // llamarlo también aquí lo contaría DOS veces. Al host le queda
                // lo que es sólo del host.
                if is_trade {
                    // P-5 — ENTE BALLENA: z-score de burst sobre el volumen
                    // del trade real; publicado al registry por símbolo.
                    if coin_id < whale_trackers.len() {
                        let notional = qty * current_price;
                        if notional.is_finite() && notional > 0.0 {
                            let (z, _accel, is_burst) = whale_trackers[coin_id].update(notional);
                            // CL-49: cada trade publica su valor (0 si no es
                            // burst). Antes sólo el burst: su z quedaba pegado
                            // hasta el siguiente burst, horas después.
                            god_engine_core::entes_consejo::publicar(
                                &engine_real.arena.registry,
                                coin_id,
                                parsed_sym,
                                god_engine_core::entes_consejo::BALLENA,
                                god_engine_core::entes_consejo::valor_ballena(z, is_burst),
                            );
                        }
                    }
                } else if is_depth {
                    engine_real.arena.update_l2_depth(coin_id, dbq, daq);
                }

                // --- SANITY CHECKS (DATA INTEGRITY & NORMALIZATION) ---
                if current_price <= 0.0 || qty < 0.0 || current_price.is_nan() || qty.is_nan() {
                    libros_puerta[coin_id].reiniciar();
                    if let Some(paredes) = engine_real.paredes_de(coin_id, parsed_sym) {
                        *paredes = Default::default();
                    }
                    continue; // Drop corrupt data
                }

                // --- OUTLIER REJECTION (> 15% FLASH CRASH FILTER) ---
                // X-039 (REHAB-6): snapshot a buffer ESTÁTICO — el Vec por
                // tick era heap alloc/free en el hilo TIME_CRITICAL.
                let mut tick_buf = [quantum_arena::state::CompactTick::default(); 1];
                let n_recent = engine_real.arena.coins[coin_id]
                    .tick_ring
                    .snapshot_recent_into(1, &mut tick_buf);
                if n_recent > 0 {
                    let prev_price = tick_buf[0].bid_price;
                    if prev_price > 0.0 {
                        let max_jump = engine_real.arena.config.flash_crash_jump_pct.load(std::sync::atomic::Ordering::Relaxed);
                        let pendiente = salto_pendiente.get(coin_id).copied().unwrap_or(0.0);
                        let (aceptar, nuevo_pendiente) =
                            filtro_de_salto(prev_price, pendiente, current_price, max_jump);
                        if let Some(p) = salto_pendiente.get_mut(coin_id) {
                            *p = nuevo_pendiente;
                        }
                        if !aceptar {
                            libros_puerta[coin_id].reiniciar();
                            if let Some(paredes) = engine_real.paredes_de(coin_id, parsed_sym) {
                                *paredes = Default::default();
                            }
                            let jump_pct = (current_price - prev_price).abs() / prev_price;
                            telemetry_server::telemetry_log!("⚠️ [DATA INTEGRITY] Dropping anomalous tick for {}! Jump: {:.2}%", parsed_sym, jump_pct * 100.0);
                            continue;
                        }
                    }
                }
                // --- 1. DELEGATE TO UNIFIED GOD ENGINE CORE ---
                // F4.1: features omni REALES (macro FRED/PAXG + sentiment vivos).
                // Antes: &[0.0; 54] — la NN swing evaluaba ceros en producción.
                let omni_features_hot = omni_state_hot.get_features();
                let macro_staleness_ms = omni_state_hot.macro_staleness_ms(event_time as u64);
                engine_real.arena.registry.set("macro_staleness_ms", macro_staleness_ms as f64);
                // D-707 (DÉCIMA OLA · auditoría integral): EL LIBRO NO DESAPARECE
                // ENTRE EVENTOS DE DEPTH.
                //
                // `dbq`/`daq` sólo se rellenan en un evento @depth5; en un trade o
                // en una vela llegaban en 0, y el núcleo fabricaba cantidades
                // SIMÉTRICAS a partir del volumen del trade, de modo que
                // `obi_val = 0` exactamente y `book_absent` era cierto SIEMPRE en
                // esos eventos: el bot vivo corría el generador de señales «sin
                // libro» —el que se escribió para el backtest trade-only, con
                // confianzas literales— mientras el forense, que sí recibe
                // cantidades por tick, corría el otro. Era una divergencia
                // backtest↔producción en la rama de decisión, no en un parámetro.
                //
                // El último libro conocido vive en el arena (`update_l2_depth` lo
                // escribe en cada @depth5). En un evento sin libro propio se usa
                // ése: el estado del libro es del mercado, no del tipo de evento.
                let (eff_dbq, eff_daq) = if is_depth || (dbq > 0.0 && daq > 0.0) {
                    (dbq, daq)
                } else {
                    let c = &engine_real.arena.coins[coin_id];
                    (
                        c.l2_bid_wall.load(std::sync::atomic::Ordering::Relaxed),
                        c.l2_ask_wall.load(std::sync::atomic::Ordering::Relaxed),
                    )
                };
                // CL-140c: generación de cada ranura abierta antes del evento;
                // la traza de una ranura que el núcleo cierre en él da su TCE.
                let ranuras_antes = ranuras_abiertas(&engine_real.arena, coin_id);
                let epoca = (estado_cola.descartados(), quantum_arena::symbol_registry::generacion(), shadow_forest.generacion_base);
                ordinal_parejo = ordinal_parejo.wrapping_add(1 + u64::from(epoca != epoca_pareja));
                epoca_pareja = epoca;
                let origen_financiacion_ms = engine_real.arena.coins[coin_id].funding_rate_ts_ms.load(Ordering::Acquire);
                let financiacion = engine_real.arena.coins[coin_id].funding_rate_next.load(Ordering::Relaxed);
                let latencia_ws_ms = engine_real.arena.last_ws_latency_ms.load(Ordering::Relaxed);
                let antes_parejo = AntesControl::leer(&engine_real.arena, coin_id, ranuras_antes);
                let libro = &mut libros_puerta[coin_id];
                let ms_libro = u64::try_from(event_time).unwrap_or_default();
                let coincide = quantum_arena::symbol_registry::slot_es_simbolo(coin_id, parsed_sym);
                if !coincide || !libro.vincular(parsed_sym) || ms_libro == 0 {
                    libro.reiniciar();
                } else if is_depth {
                    if let Some((corte, u, pu, niveles)) = foto_puerta {
                        libro.observar(ms_libro, corte, u, pu, niveles);
                    } else {
                        libro.reiniciar();
                    }
                } else if let Some((id, ms)) = operacion_puerta {
                    libro.registrar_operacion(id, ms, current_price, qty, is_buyer_maker);
                }
                // Misma foto admitida y misma cinta que la puerta de profundidad.
                if es_publico {
                    if let Some(paredes) = engine_real.paredes_de(coin_id, parsed_sym) {
                        if let Some((id, ms)) = operacion_puerta {
                            paredes.operacion(i64::try_from(id).ok(), ms as i64, current_price, qty, is_buyer_maker);
                        } else if let Some((corte, u, pu, niveles)) = foto_puerta {
                            let enlace = pu.and_then(|p| i64::try_from(p).ok())
                                .filter(|_| corte > 0 && corte <= ms_libro)
                                .map(|p| (p, corte as i64));
                            paredes.libro(u as i64, enlace, niveles);
                        } else {
                            *paredes = Default::default();
                        }
                    }
                }
                engine_real.puerta_libro = Some(Comparacion::nueva(puerta_activa, libro.leer(ms_libro)));
                let turno_entrada = rx_events.turno(is_trade.then_some(parsed_sym), latency_panic, Instant::now());
                let decidir = |engine_real: &mut god_engine_core::GodEngineCore| {
                    let emissions = engine_real.process_event_multi(
                        coin_id, is_trade, is_kline_closed, is_depth, current_price, qty, dbp, dap,
                        eff_dbq, eff_daq, depth_obi, depth_micro_div, event_time as u64,
                        turno_entrada, &omni_features_hot, is_buyer_maker);
                    if let Some(c) = engine_real.puerta_libro.take() { c.registrar(parsed_sym, ms_libro); }
                    let mut bot = seguimiento_bot.registrar(engine_real, coin_id, ordinal_parejo,
                        antes_parejo, emissions.closed_order);
                    bot.completo &= quantum_arena::symbol_registry::slot_es_simbolo(coin_id, parsed_sym)
                        && epoca.0 == estado_cola.descartados()
                        && origen_financiacion_ms == engine_real.arena.coins[coin_id].funding_rate_ts_ms.load(Ordering::Acquire)
                        && financiacion.to_bits() == engine_real.arena.coins[coin_id].funding_rate_next.load(Ordering::Relaxed).to_bits()
                        && epoca.1 == quantum_arena::symbol_registry::generacion();
                    (emissions, EventoControl {
                        bot,
                        mercado: quantum_arena::TickEvent {
                            coin_id, timestamp: event_time as u64, bid_price: dbp, ask_price: dap,
                            bid_qty: eff_dbq, ask_qty: eff_daq,
                        },
                        generacion_simbolos: epoca.1,
                        edad_macro_ms: macro_staleness_ms as f64,
                        latencia_ws_ms, financiacion, origen_financiacion_ms,
                        precio: current_price, cantidad: qty,
                        desequilibrio: depth_obi, divergencia_micro: depth_micro_div,
                        rasgos: omni_features_hot,
                        operacion: is_trade, vela_cerrada: is_kline_closed, profundidad: is_depth,
                        turno_entrada, comprador_pasivo: is_buyer_maker, paciente: engine_real.objetivo_paciente,
                    })
                };
                let (emissions, evento) = match &mut cinta {
                    Some(c) => c.llamar(&mut engine_real, coin_id, decidir),
                    None => decidir(&mut engine_real),
                };
                let mut entry_orders = emissions.entries;
                let closed_order = emissions.closed_order;
                if !engine_real.arena.panic_memory_dump.load(Ordering::Relaxed) {
                    let _ = tx_parejo.try_send(evento);
                }

                // L-0 + X-018 (REHAB-6): los 10 universos sombra con omni real
                // (D100) pero MUESTREADOS 1-in-10 — antes: 11 evaluaciones
                // completas por evento en el hilo TIME_CRITICAL (la sombra
                // costaba 10× el motor). El shadow-forest aprende umbrales
                // estadísticos: muestreo uniforme preserva la señal, divide
                // el costo por 10.
                // I-3c (Línea I, GLM-174): además, el bosque CEDE el hilo
                // cuando la cola local está atrasada — este evento esperó
                // más de la mitad del umbral de pánico (gen, adaptativo):
                // con el núcleo ido, evaluar 10 universos suma retraso al
                // retraso, y el aprendizaje estadístico tolera perder
                // muestras mejor de lo que el trading tolera la cola.
                if msg_count % 10 == 0
                    && data_ingest::edad_feed::toca_sombra(
                        edad.espera_local_ms.max(0) as u64,
                        (panic_threshold / 2).max(1) as u64,
                    )
                {
                    shadow_forest.broadcast_tick(
                        // D-707: los universos sombra ven el mismo libro que el
                        // motor real, o compararían dos mundos distintos.
                        coin_id, is_trade, is_kline_closed, is_depth,
                        current_price, qty, dbp, dap, eff_dbq, eff_daq,
                        depth_obi, depth_micro_div, event_time as u64,
                        &engine_real.arena,
                        &omni_features_hot,
                        is_buyer_maker,
                        latency_panic, // CERT-M8-H04: paridad de física con el motor real
                    );
                }

                // F4.8 — TRAYECTORIA VIVA: mientras la posición está abierta,
                // cada tick evalúa coherencia esperado-vs-real. Divergencia =
                // alerta ANTES de que el SL la cobre (VolumeStarvation /
                // MomentumReversal / TimeExhaustion).
                {
                    // U-ERR-1: UNA trayectoria por posición. El auditor tenía
                    // dos ranuras por moneda y el host sólo escribía en la
                    // «scalp»: la mitad de la herramienta vivía vacía y la otra
                    // mitad se consultaba dos veces por tick.
                    // CL-140c: una traza por ranura. La de una ranura que ya
                    // no está abierta con su generación se cierra con TCE si
                    // la cerró el núcleo en este evento (F4.8: el score final
                    // resume cuán fiel fue la realidad a la tesis del entry) y
                    // se descarta si se fue fuera del núcleo (reserva revertida
                    // por el host, cierre por bracket).
                    let ts_traj = event_time as u64;
                    let cerradas = trajectory_auditor.conciliar(
                        coin_id,
                        ranuras_antes,
                        ranuras_abiertas(&engine_real.arena, coin_id),
                        current_price,
                        ts_traj,
                    );
                    for (ranura, score) in cerradas.into_iter().enumerate() {
                        if let Some(s) = score {
                            telemetry_engine::telemetry!(
                                "🎯 [TRAYECTORIA CIERRE] {} ranura {} score fidelidad {:.2} (1.0 = la realidad siguió la tesis)",
                                parsed_sym, ranura, s
                            );
                        }
                    }
                    for ranura in 0..audit_engine::trajectory_auditor::RANURAS {
                        let status = trajectory_auditor.evaluate_tick(
                            coin_id,
                            ranura,
                            current_price,
                            qty * current_price,
                            ts_traj,
                        );
                        if let audit_engine::trajectory_auditor::TrajectoryStatus::Divergent { reason, score } = status {
                            if trajectory_auditor.divergencia_nueva(coin_id, ranura, &status) {
                                telemetry_engine::telemetry!(
                                    "📉 [TRAYECTORIA] {} ranura {} divergente ({:?}, score {:.2}) — la tesis se está rompiendo EN VIVO",
                                    parsed_sym,
                                    ranura,
                                    reason,
                                    score
                                );
                            }
                        }
                    }
                }

                // --- 2. EXECUTE ORDERS ---
                let current_phase: god_engine_core::orchestrator::SystemPhase;
                let is_trading_allowed: bool;
                let is_paper_trading: bool;
                {
                    let mut orch = orchestrator.write().unwrap_or_else(|e| e.into_inner());
                    current_phase = orch.on_tick();
                    is_trading_allowed = orch.is_trading_allowed();
                    is_paper_trading = orch.is_paper_trading();
                }

                let newly_transitioned = privada && is_trading_allowed && !has_transitioned;
                if newly_transitioned {
                    has_transitioned = true;
                }
                // RB-E2: la orden que el núcleo propuso y la fase no deja salir
                // (auditoría del orquestador o refresco del OMS en curso).
                // Con varias entradas por evento (F28) cuenta cada orden de entrada.
                if !is_trading_allowed && !entry_orders.is_empty() {
                    ordenes_sin_permiso_de_fase =
                        ordenes_sin_permiso_de_fase.saturating_add(entry_orders.len() as u64);
                }
                let ahora_embudo_ms =
                    ahora_mono.saturating_duration_since(instant_baseline).as_millis() as u64;
                if embudo_vivo.toca(ahora_embudo_ms) {
                    let instantanea = god_engine_core::embudo_vivo::Instantanea::de(
                        &engine_real,
                        ordenes_sin_permiso_de_fase,
                    );
                    if fase_cartera == FaseCartera::F2 {
                        let capital = engine_real.arena.unified_capital.load(Ordering::Acquire);
                        let base = if engine_real.arena.margen_cartera_publicado().is_none() || !capital.is_finite() {
                            "N/D".to_string()
                        } else {
                            format!("{capital:.8}")
                        };
                        let acumulado = engine_real.diag_cartera_margen_sin_evidencia;
                        let sin_evidencia = acumulado.saturating_sub(margen_cartera_sin_evidencia_anterior);
                        margen_cartera_sin_evidencia_anterior = acumulado;
                        telemetry_server::telemetry_log!(
                            "{} · fase {:?} · capital_unificado_usdt_eq={} · margen_sin_evidencia={}",
                            embudo_vivo.cerrar(instantanea, ahora_embudo_ms),
                            current_phase,
                            base,
                            sin_evidencia
                        );
                    } else {
                        telemetry_server::telemetry_log!(
                            "{} · fase {:?}",
                            embudo_vivo.cerrar(instantanea, ahora_embudo_ms),
                            current_phase
                        );
                    }
                    ventanas_embudo = ventanas_embudo.saturating_add(1);
                    if ventanas_embudo.is_multiple_of(60) {
                        telemetry_server::telemetry_log!(
                            "{}",
                            engine_real.diag_dir.report()
                        );
                    }
                }

                // M6-H02 (CIERRE 2026-09-24) — CIERRES POR BRACKET:
                // contabilidad + aprendizaje, INCONDICIONAL. Este bloque
                // vivía sólo en la rama `else` (trading permitido) y el veto
                // drenaba la cola con `let _ = bc` — descartando fills
                // REALES del exchange. Doctrina B3.14 aplicada a su lado
                // correcto: los cierres del CORE durante veto son papel (sin
                // despacho — no contabilizan, correcto); pero los TP/SL del
                // bracket DESCANSAN en el exchange y se disparan aunque el
                // core esté vetado: son dinero real. Un veto por drawdown es
                // por definición una racha de pérdidas — cada SL que dispara
                // durante el veto es exactamente la evidencia que el
                // posterior de Kelly MÁS necesita para desinflar el sizing;
                // descartarla mantenía el envelope inflado al levantarse el
                // veto. (Histórico X-013: este drenaje nunca toca el plano
                // de capital — escritor único on_capital.)
                let mut sumados = false;
                while let Ok((simbolo, orden, ausente)) = avisos_meta.try_recv() {
                    if let Some(e) = Arc::make_mut(&mut cierres).en_curso.iter_mut()
                        .find(|e| e.simbolo == simbolo && e.orden == orden && !e.llena)
                    {
                        let antes = e.ausencias;
                        e.anotar_consulta(ausente, epoch_ms_host());
                        sumados |= antes != e.ausencias;
                    }
                }
                if execution_engine::trade_accounting::has_pending_bracket_closes() {
                    for bc in execution_engine::trade_accounting::drain_bracket_closes() {
                        let net_bc = match bc.checked_numeric_net_pnl() {
                            Ok(net) => net,
                            Err(reason) => {
                                telemetry_engine::telemetry_err!("[BRACKET EVIDENCE] {} not used for learning: {:?}; requires reconciliation", bc.symbol, reason);
                                // Sin este trozo, el neto de su orden sería otro: tampoco enseña.
                                sumados |= Arc::make_mut(&mut cierres).apunta(&bc, None, epoch_ms_host());
                                continue;
                            }
                        };
                        let Some(comisiones) = bc.comisiones_usdt() else { continue };
                        if !Arc::make_mut(&mut cierres).apunta(&bc, Some(net_bc), epoch_ms_host()) {
                            continue;
                        }
                        sumados = true;
                        total_gross_pnl += bc.pnl_gross;
                        total_net_pnl += net_bc;
                        total_fees += comisiones;
                        if bc.trigger == "CORE" {
                            let capital = if fase_cartera == FaseCartera::F2 {
                                engine_real.arena.unified_capital.load(Ordering::Acquire)
                            } else {
                                f64::from_bits(unified_capital.load(Ordering::Relaxed))
                            };
                            let _ = db_tx.try_send((capital, 0.0));
                            if let Some(i) = quantum_arena::symbol_registry::try_index(&bc.symbol)
                                .filter(|&i| i < engine_real.arena.coins.len()) {
                                let _ = loop_telemetry_tx.send(telemetry_server::TelemetryEvent::TradeClosed {
                                    coin_id: i, trade_type: "CONTINUOUS".to_string(), pnl: net_bc,
                                    roi_pct: net_bc / (bc.qty * bc.exit_price) * 100.0,
                                    duration_ms: 0,
                                    ml_prob: engine_real.arena.coins[i].ml_prob.load(Ordering::Relaxed),
                                });
                            }
                        }
                        telemetry!(
                            "🎯 [BRACKET CLOSE] {} {} qty {:.6}: entry {:.6} → fill {:.6} (trigger {:.6}, slip {:.1}bps adversos) | bruto {:.4} | fees {:.4} | neto {:.4}{}",
                            bc.symbol,
                            bc.trigger,
                            bc.qty,
                            bc.entry_price,
                            bc.exit_price,
                            bc.stop_price,
                            bc.slippage_bps,
                            bc.pnl_gross,
                            comisiones,
                            net_bc,
                            if bc.pnl_gross == 0.0 { " — bruto cero con contexto numérico válido" } else { "" }
                        );
                    }
                }
                // Lo que enseña a Kelly y cuenta como operación es la orden entera.
                if sumados || !cierres.en_curso.is_empty() {
                    let ahora = epoch_ms_host();
                    if ahora >= revision_objetivos_ms
                        && cierres.en_curso.iter().any(|e| e.objetivo_paciente.is_some())
                    {
                        revision_objetivos_ms = ahora.saturating_add(1_000);
                        let sesion = oms_session.snapshot_token();
                        let registro = sesion.executor().registry();
                        Arc::make_mut(&mut cierres).revisar_objetivos(&registro);
                        if ahora >= consulta_objetivo_ms {
                            consulta_objetivo_ms = ahora.saturating_add(30_000);
                            if let Some((simbolo, id, orden)) = cierres.objetivo_ausente(&registro, &mut turno_objetivo, ahora) {
                                let ejecutor = Arc::clone(sesion.executor());
                                let avisar = avisar_meta.clone();
                                let estado = Arc::clone(&cierres);
                                rt_handle.spawn(async move {
                                    if let Some(o) = registro.get(&id) {
                                        let Ok(datos) = ejecutor.tratos_meta(&simbolo, orden).await else { return };
                                        for trato in estado.faltantes(&o, &datos).unwrap_or_default() {
                                            execution_engine::trade_accounting::record_bracket_close(trato);
                                        }
                                    } else if ejecutor.usa_objetivo_paciente() {
                                        let falta = ejecutor.meta_inexistente(&simbolo, &id).await;
                                        let _ = avisar.send((simbolo, orden, falta));
                                    } else {
                                        let _ = ejecutor.resolve_via_rest(&simbolo, &id).await;
                                    }
                                });
                            }
                        }
                    }
                    let acaban = cierres.en_curso.iter().any(|e| e.acabada(ahora));
                    if acaban {
                        for (net_bc, del_nucleo) in Arc::make_mut(&mut cierres).acabadas(ahora) {
                            risk_envelope.record_net_pnl(net_bc);
                            total_trades += 1;
                            if net_bc > 0.0 { total_wins += 1; }
                            if !del_nucleo {
                                let _ = contar_cierre_bracket(&CONTADORES_DEMO, net_bc);
                            }
                        }
                        publicar_evidencia_diaria(&guarda_diaria, &risk_envelope);
                    }
                    // Un trozo suelto también se guarda: si el programa se cae, su orden no pierde ese neto.
                    if acaban || sumados {
                        persist_kelly_envelope_async(&rt_handle, &risk_envelope, &cierres);
                    }
                }

                if !is_trading_allowed {
                    // Readiness revocation applies to new exposure. Refund only the exact
                    // unsent reservation; confirmed/reducing closes below remain dispatchable.
                    for reserved in &entry_orders {
                        if let Err(reason) = reserved.reservation.cancel(&engine_real.arena) {
                            quantum_arena::protection_health::mark_dirty();
                            telemetry_engine::telemetry_err!("[ENTRY OMS VETO] reserva no cancelable: {:?}", reason);
                        }
                    }
                    entry_orders.clear();
                }
                if !is_trading_allowed && closed_order.is_none() {
                    if msg_count > 0 && msg_count.is_multiple_of(5000) {
                        telemetry_server::telemetry_log!("🔥 [ORCHESTRATOR] Syncing buffers... {} ticks (Fase: {:?}).", msg_count, current_phase);
                    }
                    // M6-H02: los cierres de bracket ya fueron drenados y
                    // contabilizados ARRIBA, incondicionalmente. Los cierres
                    // del core durante veto siguen SIN contarse: son papel
                    // sin despacho (B3.14).
                } else {
                    if newly_transitioned {
                        // I-12 (Línea I, N48): el tick de la transición no abre exposición. Su
                        // reserva (ranura abierta sin confirmar) se suelta ANTES de sustituir el
                        // ejecutor: con ella `replace_executor` rehusaba siempre, y la transición
                        // se aplazaba mientras el núcleo siguiera proponiendo entradas. Mientras
                        // tanto, cada mensaje construía otro ejecutor y encolaba otro refresco.
                        for reserved in &entry_orders {
                            if let Err(reason) = reserved.reservation.cancel(&engine_real.arena) {
                                quantum_arena::protection_health::mark_dirty();
                                telemetry_engine::telemetry_err!("[OMS TRANSITION] reserva no cancelable: {:?}", reason);
                            }
                        }
                        entry_orders.clear();
                        // CAPITAL-UNICO V4F (P1-c, dictamen de Codex QRA sobre V4E): el
                        // relevo del OMS y la era nueva del puente van en un solo paso,
                        // bajo el mutex del puente (orden de candados: puente y después
                        // la sesión OMS, el del publicador). Un GET o un evento de la
                        // sesión anterior espera al mutex y después encuentra otra era:
                        // no hay ventana entre publicar el ejecutor y cambiar de era.
                        let (paso, era_del_relevo) = puente_cuenta.relevar_sesion(|| {
                        let paso = oms_session.paso_transicion(
                            &arena_real,
                            None,
                            &reintento_transicion,
                            || {
                                // DEMO-A (A8): el relevo consume la instantanea sellada del arranque:
                                // ni el entorno mutable ni otra familia de llaves abren otro perfil.
                                let is_env_testnet = contexto_arranque.testnet();
                                let (target_key, target_secret, target_is_testnet) = if is_env_testnet {
                                    (testnet_key.clone(), testnet_secret.clone(), true)
                                } else {
                                    (mainnet_key.clone(), mainnet_secret.clone(), false)
                                };

                                // R3.2 / K-06: Hot-swap preservando el registry y la arena viva.
                                // I-13 (Línea I, N26): el sucesor hereda del ejecutor vigente el
                                // freno 429/418, su reloj y el uso del exchange, que miden la IP y
                                // la cuenta: con uno nuevo volvía a enviar dentro del Retry-After
                                // de un 429 o del ban de un 418. Aquí la URL y la arena son las del
                                // arranque, así que no compartir es una anomalía. El kill-switch del
                                // vigente cruza siempre (N58): el latch dura hasta reiniciar.
                                let previo = exec.load_full();
                                // DEMO-A (A7/A8): sin respaldo a `Client::new()`. Si el cliente
                                // sellado no se puede construir, se vuelve a publicar el ejecutor
                                // vigente (transporte ya acreditado: cancelaciones y reducciones
                                // siguen disponibles) y ningun cliente sin comprobar recibe permiso.
                                let (mut mainnet_executor, herencia) = match execution_engine::executor::OrderExecutor::try_sucesor_de(
                                    &previo,
                                    target_key,
                                    target_secret,
                                    target_is_testnet,
                                    Arc::clone(&arena_real),
                                ) {
                                    Ok(par) => par,
                                    Err(fallo) => {
                                        telemetry_engine::telemetry_err!("[OMS TRANSITION] ENTORNO_RECHAZADO campo=cliente_relevo motivo={:?}: se conserva el ejecutor vigente", fallo);
                                        return previo;
                                    }
                                };
                                if let Some(motivo) = herencia.motivo_sin_herencia() {
                                    telemetry_engine::telemetry_err!("[OMS TRANSITION] el ejecutor nuevo estrena freno 429/418 y uso del exchange ({}): puede enviar dentro del Retry-After o del ban del anterior", motivo);
                                }
                                if contexto_arranque.papel() {
                                    mainnet_executor.set_paper_trading(true);
                                } else if is_env_testnet {
                                    mainnet_executor.set_paper_trading(false);
                                } else {
                                    mainnet_executor.set_paper_trading(is_paper_trading);
                                }
                                Arc::new(mainnet_executor)
                            },
                        );
                        let sesion_publicada = match &paso.resultado {
                            quantum_engine::host_oms::ResultadoTransicion::Publicada { generacion, .. } => Some(*generacion),
                            _ => None,
                        };
                        // V4I (INV-D): el relevo puede cambiar de cuenta (testnet o mainnet): con
                        // otra cuenta el libro empieza sin saldo, antes de la era nueva y bajo el
                        // mutex del puente (orden puente, puerta).
                        if sesion_publicada.is_some() {
                            // DEMO-A (A8): el rotulo de la cuenta del relevo sale del contexto sellado.
                            let testnet_del_relevo = contexto_arranque.testnet();
                            let cuenta_del_relevo = if testnet_del_relevo {
                                identidad_de_cuenta(true, &testnet_key)
                            } else {
                                identidad_de_cuenta(false, &mainnet_key)
                            };
                            // V4J (punto 5): la era que abre este relevo es de esta cuenta; con
                            // otra cuenta, la equity del freno pasa a ausencia en el mismo paso (ni
                            // el inmune ni Risk escriben el pico sucesor con la de la anterior).
                            puente_cuenta.anunciar_cuenta(cuenta_del_relevo);
                            let mut libro_relevo = arena_real
                                .config
                                .entry_publication_gate
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            let mut ambito_relevado = false;
                            if libro_relevo.cuenta().is_some_and(|c| c != cuenta_del_relevo) {
                                arena_real.tramos_mantenimiento.store(None);
                                // V4L (L-F2/F5, L4 del dictamen): la ausencia, el pico vacio y el ambito
                                // nuevo se escriben en UNA revision del plano (escritor unico): ningun
                                // lector ve la equity anulada con el ambito anterior.
                                risk_engine::drawdown::escribir_plano_del_freno(&arena_real, || {
                                    arena_real.capital_exchange.store(f64::NAN, Ordering::Release);
                                    arena_real.pico_capital.store(0.0, Ordering::Release);
                                    // V4K (F6): ambito nuevo con el pico pendiente de restaurar (lo
                                    // restaura el inmune desde el buzon); ninguna equity es lista antes.
                                    risk_engine::drawdown::preparar_ambito_del_pico(&arena_real);
                                });
                                ambito_relevado = true;
                            }
                            libro_relevo.fijar_cuenta(&arena_real, cuenta_del_relevo);
                            drop(libro_relevo);
                            if ambito_relevado {
                                oms_session.reiniciar_capital_por_cambio_de_cuenta();
                            }
                            // CAPITAL-UNICO V3 (P1.4) y V4J (punto 5): si la transicion cambio de verdad
                            // la cuenta o el venue, el pico pasa a su espacio EN ESTE MISMO PASO (bajo el
                            // mutex del puente, antes de la era nueva y de su primera foto).
                            if let quantum_engine::host_oms::ResultadoTransicion::Publicada { ejecutor, .. } = &paso.resultado {
                                // CAPITAL-UNICO V4L (L-F6): una causa patrimonial del ambito anterior
                                // (latch de la arena y el que el sucesor heredo, N58) no se exporta
                                // al ambito nuevo. Las causas globales cruzan. Mismo mutex del relevo.
                                if ambito_relevado
                                    && execution_engine::aplanado_inmune::relevar_causa_patrimonial(
                                        &arena_real,
                                        ejecutor,
                                        risk_engine::drawdown::ambito_del_plano(&arena_real),
                                    )
                                {
                                    telemetry_server::telemetry_log!(
                                        "🛡️ [IMMUNE] relevo a otra cuenta o venue: el kill-switch patrimonial del ambito anterior no se exporta al sucesor (las causas globales se conservan)."
                                    );
                                }
                                let clave = ejecutor.client().api_key.load();
                                let testnet = ejecutor
                                    .client()
                                    .is_testnet
                                    .load(std::sync::atomic::Ordering::Relaxed);
                                let espacio = risk_engine::drawdown::espacio_pico(
                                    testnet,
                                    &risk_engine::drawdown::huella_cuenta(clave.as_bytes()),
                                );
                                // V4K (F6): con el pico pendiente (otra cuenta en este relevo) las rutas
                                // del espacio se encolan siempre, tambien al volver al espacio original.
                                let pico_pendiente_del_relevo = arena_real.pico_pendiente.load(Ordering::Acquire);
                                if espacio == espacio_pico && pico_pendiente_del_relevo {
                                    *buzon_espacio_pico.lock().unwrap_or_else(|p| p.into_inner()) =
                                        Some(fase_cartera.rutas_pico(&espacio, ruta_pico_del_host));
                                }
                                if espacio != espacio_pico {
                                    risk_engine::drawdown::fijar_espacio_pico(&espacio);
                                    *buzon_espacio_pico.lock().unwrap_or_else(|p| p.into_inner()) =
                                        Some(fase_cartera.rutas_pico(&espacio, ruta_pico_del_host));
                                    telemetry_server::telemetry_log!(
                                        "🛡️ [IMMUNE] la transición cambia el espacio del pico: {} → {}",
                                        espacio_pico,
                                        espacio
                                    );
                                }
                            }
                        }
                        (paso, sesion_publicada)
                        });
                        if let Some(motivo) = paso.reserva_no_cancelable {
                            telemetry_engine::telemetry_err!("[OMS TRANSITION] reserva del tick no cancelable: {:?}", motivo);
                        }
                        // Revoke before publishing a new executor; in-flight observations from
                        // the previous generation cannot mutate the arena or reauthorize it.
                        let (sesion_mainnet, new_exec_arc) = match paso.resultado {
                            quantum_engine::host_oms::ResultadoTransicion::Publicada { generacion, ejecutor } => {
                                telemetry_server::telemetry_log!("✅ [WARMUP COMPLETE] System state synchronized & Darwin Approved. Transitioning to {:?} (sesión OMS {})", current_phase, generacion);
                                (generacion, ejecutor)
                            }
                            quantum_engine::host_oms::ResultadoTransicion::Esperando => {
                                has_transitioned = false;
                                continue;
                            }
                            quantum_engine::host_oms::ResultadoTransicion::Ocupada { primer_aviso } => {
                                if primer_aviso {
                                    telemetry_engine::telemetry_err!("[OMS TRANSITION] {}: transición aplazada sin construir otro ejecutor; entradas bloqueadas", quantum_engine::host_oms::OMS_EXECUTOR_BUSY);
                                }
                                has_transitioned = false;
                                continue;
                            }
                            quantum_engine::host_oms::ResultadoTransicion::Rechazada { motivo, refresco } => {
                                telemetry_engine::telemetry_err!("[OMS TRANSITION] {}: executor conservado, entradas bloqueadas", motivo);
                                has_transitioned = false;
                                if let Some(refresco) = refresco {
                                    let oms_retry = Arc::clone(&oms_session);
                                    let arena_retry = Arc::clone(&arena_real);
                                    rt_handle.spawn(async move {
                                        // El testigo vive lo que dura el refresco: hasta soltarlo,
                                        // la transición no construye otro ejecutor.
                                        let _refresco = refresco;
                                        let outcome = oms_retry.refresh(&arena_retry).await;
                                        telemetry_server::telemetry_log!("[OMS TRANSITION RETRY] sesión conservada reconciliada: {:?}", outcome);
                                    });
                                }
                                continue;
                            }
                        };
                        engine_real.objetivo_paciente = new_exec_arc.usa_objetivo_paciente();
                        // CAPITAL-UNICO V3 (P1.2): era nueva del puente ANTES de
                        // encolar el refresco del OMS y de crear el streamer de
                        // mainnet. Desde aquí el puente veta las entradas (bandera
                        // del arena, que leen el riesgo y `check_entry`) hasta una
                        // lectura aceptada de ESTA era, aunque el OMS quede Ready.
                        // Lo que llegue aún de la era demo se rechaza. Los cierres
                        // siguen disponibles.
                        // V4E (P1-c): la era nueva queda ligada a la sesión OMS que
                        // acaba de publicar el ejecutor; una lectura de un ejecutor
                        // de otra sesión no la toca.
                        // V4E (P1-a): la era nueva nace sin socket privado, antes de
                        // encolar el GET, el refresco del OMS y el streamer.
                        // V4F (P1-c): las dos cosas las hizo `relevar_sesion`, en el
                        // mismo paso que el relevo del OMS.
                        let Some(era_mainnet) = era_del_relevo else {
                            telemetry_engine::telemetry_err!("[OMS TRANSITION] sesión OMS {} publicada sin era del puente: entradas vetadas", sesion_mainnet);
                            has_transitioned = false;
                            continue;
                        };
                        telemetry_server::telemetry_log!(
                            "🔌 [CAPITAL] puente de la cuenta: era {} (mainnet); entradas vetadas hasta el saldo de esta era",
                            era_mainnet
                        );
                        // CAPITAL-UNICO V3 (P1.4): el cambio de espacio del pico ya se hizo dentro del
                        // relevo (V4J, punto 5: mismo paso que la era nueva).
                        {
                            let oms_transition = Arc::clone(&oms_session);
                            let arena_transition = Arc::clone(&arena_real);
                            rt_handle.spawn(async move {
                                let outcome = oms_transition.refresh(&arena_transition).await;
                                telemetry_server::telemetry_log!("🧾 [OMS TRANSITION] {:?}", outcome);
                            });
                        }
                        // D-178: Re-spawn UserDataStreamer con las credenciales y cliente de Mainnet
                        let mainnet_streamer = execution_engine::user_data_stream::UserDataStreamer::new(
                            new_exec_arc.client().clone(),
                            new_exec_arc.registry(),
                        )
                        .con_ejecutor(Arc::clone(&new_exec_arc))
                        .with_puente(Arc::clone(&puente_cuenta))
                        .con_catalogo(Arc::clone(&catalogo_cartera))
                        .with_sink(std::sync::Arc::new(SinkHost {
                            fase: fase_cartera,
                            capital: CapitalBridgeSink {
                                unified_capital: Arc::clone(&unified_capital),
                                equity_exchange: Arc::clone(&equity_exchange),
                            },
                            // F412/F413/F271: mismo canal independiente — la
                            // era mainnet es la que tiene cierres reales.
                            auditor: AuditorCloseSink {
                                emisor: Arc::clone(&canal_auditor.emisor),
                            },
                        }))
                        // D-702: el streamer de mainnet también necesita el arena
                        // para atribuir el PnL de los cierres por bracket.
                        .with_arena(Arc::clone(&arena_real));
                        // X-011: matar el streamer de la era demo ANTES de
                        // spawnear el de mainnet — su ACCOUNT_UPDATE de testnet
                        // pisaría el capital real en el plano compartido.
                        demo_streamer_abort.store(true, std::sync::atomic::Ordering::Release);
                        telemetry_server::telemetry_log!(
                            "🔌 [USER-DATA] Streamer de era demo marcado para apagado"
                        );
                        rt_handle.spawn(async move {
                            mainnet_streamer.start().await;
                        });
                        telemetry_server::telemetry_log!(
                            "🔌 [USER-DATA] Stream privado Mainnet spawned (fills en tiempo real + capital vivo)"
                        );

                        // Re-spawn NTP synchronizer con el nuevo cliente para mantener sincronizado el reloj en mainnet
                        // HOST-016 — el guard de generación aborta el loop de la era demo: sin esto quedaban DOS loops infinitos compitiendo por server_time_offset_ms.
                        spawn_ntp_synchronizer(
                            &rt_handle,
                            Arc::new(new_exec_arc.client().clone()),
                            Arc::clone(&arena_real),
                            ventana_rtt_min,
                        );

                        // CL-50b: la transición ya no re-suscribe el WS. Relee
                        // el mismo USE_TESTNET que eligió el host al arrancar,
                        // así que el entorno nunca cambia: sólo forzaba una
                        // reconexión (y con ella `reset_engines` y la pérdida
                        // del calentamiento) y en mainnet abandonaba el host
                        // elegido por latencia o por BEST_WS_ENDPOINT.
                        // La tarea periódica F1 produce la lectura de cuenta de la era
                        // nueva. TRANSITION deja pendiente sólo su publicación de relevo.
                        let balance_token = oms_session.snapshot_token();
                        let balance_executor = Arc::clone(balance_token.executor());
                        rt_handle.spawn(async move {
                            if let Ok(real_positions) = balance_executor.fetch_open_positions().await {
                                telemetry_server::telemetry_log!("🔍 [TRUTH-SYNC] Reconciling Mainnet API Positions...");
                                for pos in real_positions {
                                    if pos.qty.abs() > 0.0 {
                                        telemetry_server::telemetry_log!("🚨 [GHOST-DETECTED] Binance has an open position on {}: {:.4} (Long: {}). Alerting for manual or auto reconciliation.", pos.symbol, pos.qty, pos.is_long);
                                    }
                                }
                            }
                        });
                    }

                    if let Some((is_long, pnl, qty)) = closed_order {
                        // CL-108: un cierre aprendido cambia el estado (salvo
                        // con el estado ilegible, CL-108f). CL-120: se envía la
                        // foto al escritor sólo si cambió la firma (un cierre
                        // de papel no enseña nada).
                        if guardar_estado {
                            let ahora_ms = instant_baseline.elapsed().as_millis() as u64;
                            if ahora_ms.saturating_sub(ultimo_envio_estado_ms) >= MIN_ESTADO_SAVE_INTERVAL_MS {
                                let firma = engine_real.firma_estado_aprendido();
                                if firma != firma_estado {
                                    firma_estado = firma;
                                    ultimo_envio_estado_ms = ahora_ms;
                                    enviar_estado_aprendido(&tx_estado, &ruta_estado, engine_real.estado_aprendido());
                                }
                            }
                        }
                        // B3.14 — sólo contabiliza lo que EXISTIÓ en el
                        // exchange. Cierres de entradas vetadas/rechazadas
                        // (round-trips locales de papel, caso KOMA) no
                        // contaminan totales, WR ni el posterior de Kelly.
                        // R7-R4-C-1: Verificar TODAS las ranuras activas (scalp, swing, position).
                        // El núcleo cierra en cualquiera de los slots dinámicos, no sólo en slot 2.
                        // Consumimos atómicamente con swap(false) en el mismo tick del evento de cierre.
                        let entrada_cierre = engine_real.tomar_cierre_con_reserva(coin_id)
                            .and_then(|(recibo, clave)| {
                                let r = quantum_engine::host_oms::matching_local_close(
                                    Some(recibo), event_time as u64, qty,
                                )?;
                                let p = engine_real.arena.coins.get(coin_id)?.positions.get_slot(clave.slot);
                                let precio = if *execution_engine::trade_accounting::PRECIO_REAL_KELLY {
                                    p.precio_contable.load(Ordering::Acquire)
                                } else {
                                    r.entry_price
                                };
                                (p.last_close_confirmed.load(Ordering::Acquire)
                                    && p.is_long.load(Ordering::Relaxed) == is_long
                                    && p.generation.load(Ordering::Acquire) == clave.generation.wrapping_add(1))
                                    .then_some(execution_engine::trade_accounting::EntradaCierre {
                                        precio,
                                        cantidad: r.quantity,
                                        comision_usdt: Some(r.entry_fee),
                                        reserva: Some((clave.slot, clave.generation)),
                                    })
                            });
                        let close_was_real = engine_real
                            .arena
                            .coins
                            .get(coin_id)
                            .map(|c| {
                                c.positions
                                    .slots()
                                    .iter()
                                    .any(|p| p.last_close_confirmed.swap(false, Ordering::Relaxed))
                            })
                            .unwrap_or(false);
                        if !close_was_real {
                            telemetry_engine::telemetry!(
                                "📝 [PAPER CLOSE] {} {:+.4} — entrada nunca ejecutada en exchange; NO contabiliza",
                                parsed_sym, pnl
                            );
                            // HOST-004 (informe decimocuarto) — el reduce-only
                            // de respaldo usa la qty de este cierre de PAPEL:
                            // si el core re-abrió y la posición ACTUAL del
                            // arena está confirmada por el exchange (fill real
                            // o adopción), dispararlo cerraría la posición
                            // NUEVA legítima. El "papel" ya fue resuelto —
                            // el respaldo sólo corre contra una posición que
                            // NADIE confirmó.
                            // HOST-004 & R7-R4-C-1 residual: verificar TODAS las ranuras activas (slots),
                            // impidiendo que una re-entrada legítima en scalp (slot 0) o swing (slot 1) sea
                            // inadvertidamente liquidada por una orden reduce-only de respaldo.
                            let current_pos_confirmed = engine_real
                                .arena
                                .coins
                                .get(coin_id)
                                .map(|c| {
                                    c.positions
                                        .slots()
                                        .iter()
                                        .any(|p| p.exchange_confirmed.load(Ordering::Relaxed))
                                })
                                .unwrap_or(false);
                            if current_pos_confirmed {
                                telemetry_engine::telemetry!(
                                    "📝 [PAPER CLOSE] {} respaldo OMITIDO: posición actual confirmada por exchange (re-entrada legítima vive) — HOST-004",
                                    parsed_sym
                                );
                            } else {
                                // El despacho de cierre igual corre: si algo
                                // coló en el exchange, X-008 lo aterriza.
                                let parsed_sym_str_paper = parsed_sym.to_string();
                                let exec_paper = Arc::clone(&exec);
                                let long_paper = is_long;
                                rt_handle.spawn(async move {
                                    if let Ok(f) = exec_paper
                                        .load()
                                        .get_symbol_filter(&parsed_sym_str_paper)
                                        .await
                                    {
                                        let _ = exec_paper
                                            .load()
                                            .execute_reduce_only_market(
                                                &parsed_sym_str_paper,
                                                long_paper,
                                                qty.abs(),
                                                f.step_size,
                                            )
                                            .await;
                                    }
                                });
                            }
                        }
                        // B3.14 — TODO el bloque de contabilidad/aprendizaje
                        // es exclusivo de cierres con entrada REAL.
                        if close_was_real {
                        // Local close estimate divided by exit notional, not equity ROI
                        // or an exchange-confirmed fill. Invalid notional is missing
                        // evidence, never a fabricated zero-return healthy observation.
                        let exit_notional = qty * current_price;
                        let real_pnl_pct = if qty.is_finite() && qty > 0.0
                            && current_price.is_finite() && current_price > 0.0
                            && exit_notional.is_finite() && exit_notional > 0.0 {
                            pnl / exit_notional
                        } else { f64::NAN };
                        {
                            // LG-35: el bloqueo se fecha con el mismo reloj monótono del proceso
                            // con que `try_idle_recovery` mide la espera (antes ms epoch: la
                            // espera de 60 s no se cumplía nunca).
                            let ts_now = instant_baseline.elapsed().as_millis() as u64;
                            // F1-062 (Ola Ω171): Centinela contable directo en O(1) con cero asignaciones.
                            // Erradica la sombra sintética real·0.95 que requería |real| > 100% y
                            // evita la creación de dos TradeResult ficticios en el camino crítico.
                            let audit = drift_auditor.centinela_contable(real_pnl_pct);
                            let was_blocked = drift_recovery.is_blocked();
                            drift_recovery.observe_at(&audit, ts_now);
                            engine_real.set_drift_entry_veto(drift_recovery.is_blocked());
                            if let Err(reason) = audit {
                                telemetry_engine::telemetry!(
                                    "🚨 [DRIFT-PROXY] {:?}: entradas vetadas; racha reiniciada; bloqueos globales intactos", reason
                                );
                            } else if was_blocked && !drift_recovery.is_blocked() {
                                telemetry_engine::telemetry!(
                                    "✅ [DRIFT-PROXY] 10 observaciones válidas consecutivas: veto propio liberado; no certifica recuperación del modelo"
                                );
                            }
                        }

                        // El recibo es una propuesta. Sólo el fill asociado aporta identidad y comisión.
                        if entrada_cierre.is_none() {
                            telemetry_engine::telemetry_err!("[CLOSE ACCOUNTING] {} sin recibo atribuible, pendiente de conciliación", parsed_sym);
                        }

                        // FIX #590 + X-008 (REHAB-3): despacho de cierre con
                        // protocolo CORRECTO — CERRAR PRIMERO, purgar brackets
                        // DESPUÉS. Antes se cancelaba el OCO primero: si el close
                        // fallaba, la posición quedaba naked (sin TP/SL) con el
                        // core ya cerrado localmente. Ahora la protección vive
                        // hasta que la posición está plana en el exchange.
                        let parsed_sym_str = parsed_sym.to_string();
                        let exec_clone = Arc::clone(&exec);
                        let is_long_close = is_long;
                        let _arena_emerg = Arc::clone(&engine_real.arena);
                        rt_handle.spawn(async move {
                            let sym_filter = match exec_clone.load().get_symbol_filter(&parsed_sym_str).await {
                                Ok(f) => f,
                                Err(e) => {
                                    // D-631: sin filtro real no se envía un cierre con la
                                    // precisión de otro activo. Mismo protocolo que un
                                    // cierre fallido: los brackets siguen protegiendo y la
                                    // reconciliación toma el mando.
                                    telemetry_engine::telemetry_err!(
                                        "🚨 [X-008 CLOSE FALLIDO] {} sin filtro de precisión ({}): BRACKETS CONSERVADOS como protección. Reconciliación tomará el mando.",
                                        parsed_sym_str, e
                                    );
                                    return;
                                }
                            };
                            let ejecutor = exec_clone.load();
                            let orden = ejecutor.execute_reduce_only_market_with_reconciliation(
                                &parsed_sym_str, is_long_close, qty, sym_filter.step_size,
                            );
                            let close_res = execution_engine::order_registry::CIERRE_LOCAL
                                .scope(entrada_cierre, orden).await;
                            match close_res {
                                Ok(()) => {
                                    // Posición plana en el exchange: purgar los
                                    // brackets huérfanos (ya sin subyacente).
                                    if let Err(e) = exec_clone.load().cancel_position_oco_orders(&parsed_sym_str, is_long_close).await {
                                        telemetry_engine::telemetry_err!("⚠️ [PURGE OCO] {} cerrada pero brackets sin purgar: {}", parsed_sym_str, e);
                                        // I-9 (N15b): pendiente hasta que el vigilante la purgue.
                                        anotar_purga_pendiente(&parsed_sym_str, is_long_close);
                                    } else {
                                        telemetry_engine::telemetry!("🛡️ [CLOSE SUCCESS] {} cerrada y brackets purgados.", parsed_sym_str);
                                    }
                                }
                                Err(es) => {
                                    // Close fallido: brackets NO se tocan — siguen
                                    // protegiendo la posición viva. El core ya cerró
                                    // local: el ciclo de reconciliación/inmune adoptará
                                    // o aplanará. Alerta crítica (no silencio).
                                    telemetry_engine::telemetry_err!(
                                        "🚨 [X-008 CLOSE FALLIDO] {} no cerró ({}): BRACKETS CONSERVADOS como protección. Reconciliación tomará el mando.",
                                        parsed_sym_str, es
                                    );
                                }
                            }
                        });
                        } // B3.14 — fin del bloque close_was_real
                    }

                    // BUG-617: Veto de nuevas entradas por pánico de memoria RAM (>85% en OS-Guardian)
                    let is_mem_panic = engine_real.arena.panic_memory_dump.load(Ordering::Relaxed);
                    if (is_mem_panic || engine_real.drift_entry_veto()) && !entry_orders.is_empty() {
                        for reserved in &entry_orders {
                            if let Err(reason) = reserved.reservation.cancel(&engine_real.arena) {
                                quantum_arena::protection_health::mark_dirty();
                                telemetry_engine::telemetry_err!("[ENTRY VETO] cancellation requires reconciliation: {:?}", reason);
                            }
                        }
                        entry_orders.clear();
                    }
                    // SEIS-DIR: el núcleo repite su señal en cada tick. Lo que iría contra los seis
                    // modelos se suelta aquí, antes de pedir filtros, apalancar o escribir órdenes.
                    entry_orders.retain(|reserved| {
                        let contra = oms_session.contra_los_seis(parsed_sym, reserved.order);
                        if contra {
                            if let Err(reason) = reserved.reservation.cancel(&engine_real.arena) {
                                quantum_arena::protection_health::mark_dirty();
                                telemetry_engine::telemetry_err!("[SEIS] cancellation requires reconciliation: {:?}", reason);
                            }
                        }
                        !contra
                    });

                    // Una sola lectura para todo el lote, incluso si se cancela su primera reserva.
                    let capital_lote = std::cell::LazyCell::new(|| {
                        capital_para_entradas(&engine_real.arena, fase_cartera)
                    });
                    let mut prepared_entries = Vec::with_capacity(entry_orders.len());

                    for reserved_entry in &entry_orders {
                        let cap_now = *capital_lote;
                        let (is_long, entry_price, _qty, core_tp, core_sl) = reserved_entry.order;
                        let entry_reservation = &reserved_entry.reservation;
                        let mut order_tp_price = 0.0;
                        let mut order_sl_price = 0.0;
                        let mut is_high_confidence = false;
                        let exec_leverage;
                        // D-442: Usar la distancia de stop real de la orden (core_sl) para dimensionar la envolvente de riesgo
                        let stop_pct = if core_sl > 0.0 && entry_price > 0.0 {
                            ((entry_price - core_sl).abs() / entry_price).max(0.0015)
                        } else {
                            // R4-A1 (G0-5 paridad Ω14): tercer sitio que leía el
                            // ancla cruda `scalp_sl_base` — fuente única: la
                            // curva viva evaluada al ancla rápida (hot-swap
                            // seguro si el genoma muta curvas en caliente).
                            engine_real
                                .arena
                                .config
                                .sl_at_tau(quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS)
                                .max(engine_real.feature_engines.get(coin_id).map(|fe| fe.get_atr_pct()).unwrap_or(0.0) * 1.5)
                                .max(0.0015)
                        };
                        // D-641 (completo): la envolvente deja de cambiar de golpe su
                        // nivel de confianza (z 0,85 → 1,64) y su contracción
                        // (k 10 → 50) en $50. Micro pleno a ≤3 operaciones mínimas,
                        // estándar a ≥10, transición continua entre ambos. A $13
                        // el resultado es idéntico al anterior (peso micro = 1).
                        // CL-11: el mínimo del símbolo, no el literal 5,0.
                        let env_min_notional = risk_engine::capital_regime::min_notional_del_simbolo(coin_id);
                        let env_w =
                            risk_engine::capital_regime::micro_weight(cap_now, env_min_notional);
                        let env_z = risk_engine::capital_regime::lerp(1.64, 0.85, env_w);
                        let env_k = risk_engine::capital_regime::log_lerp(50.0, 10.0, env_w);
                        let (koop_mod, koop_bif) = engine_real
                            .feature_engines
                            .get(coin_id)
                            .map(|fe| (fe.koopman_modulo as f64, fe.koopman_bifurcacion as f64))
                            .unwrap_or((f64::NAN, f64::NAN));
                        let (env_lev, operable) = risk_envelope.max_leverage_spectral(
                            cap_now,
                            stop_pct,
                            env_min_notional,
                            env_z,
                            env_k,
                            koop_mod,
                            koop_bif,
                        );
                        // D-116 (evolucionado por X-022/REHAB-4): la ENVOLVENTE
                        // es AUTORITATIVA — PERO con BOOTSTRAP EXPLORATORIO:
                        // sin evidencia (posterior.n() < 30), el sistema DEBE
                        // poder operar con riesgo mínimo (leverage 1) para
                        // GENERAR la evidencia que la envolvente necesita.
                        // Sin esto: deadlock (0 trades → 0 evidencia → 0 trades).
                        // Es epsilon-greedy estándar: exploración forzada inicial.
                        let envelope_n = risk_envelope.posterior.n();
                        let ranura = engine_real.arena.coins[coin_id]
                            .positions
                            .get_slot(entry_reservation.slot);
                        let margen = ranura.margin_used.load(Ordering::Relaxed);
                        let nocional = ranura.quantity.load(Ordering::Relaxed).abs()
                            * ranura.entry_price.load(Ordering::Relaxed);
                        let apalancamiento_validado =
                            risk_engine::envio::apalancamiento_validado(nocional, margen);

                        let mut techo_envolvente: Option<f64> = None;
                        if envelope_n < 30.0 {
                            // CABLEADOV7 §4: una observación por entrada dimensionada en bootstrap.
                            let _ = contar_bootstrap(&CONTADORES_DEMO, operable);
                            // F4-H2 / R5-H3 (BOOTSTRAP MICRO): acumular evidencia con el apalancamiento
                            // validado por el core/arena, garantizando que el nocional mínimo de Binance
                            // ($5 USDT) no consuma más del margen presupuestado en una cuenta micro ($13 USDT).
                            exec_leverage = apalancamiento_validado.unwrap_or(5).clamp(1, 10);
                        } else if operable {
                            let mut raw_techo_env = env_lev * cap_now;
                            if raw_techo_env.is_finite()
                                && raw_techo_env >= env_min_notional * (1.0 - 1e-12)
                                && raw_techo_env < env_min_notional
                            {
                                raw_techo_env = env_min_notional;
                            }
                            techo_envolvente = Some(raw_techo_env);
                            // F1-061 (Ola Ω170): Unificación de autoridad de dimensionamiento.
                            // La cantidad (notional / qty) y margen son autoritativos del RiskEngine del core.
                            // La envolvente bayesiana (LCB + shrinkage + guard de ruina) actúa como supervisor
                            // de admisibilidad (operable) y techo de apalancamiento (env_cap = env_lev * vol_brake).
                            let vol_fc = engine_real
                                .arena
                                .registry
                                .get_for_coin_or(coin_id, "vol_forecast_pct", 0.0);
                            let vol_base = engine_real
                                .arena
                                .registry
                                .get_for_coin_or(coin_id, "vol_forecast_base", 0.0);
                            let mut vol_brake = 1.0;
                            if vol_base > 1e-9 && vol_fc > 1e-9 {
                                let ratio = vol_fc / vol_base;
                                if ratio > 1.25 {
                                    vol_brake = ((1.25 / ratio).max(0.4)).min(1.0);
                                    telemetry_server::telemetry_log!(
                                        "🛑 [VOL-BRAKE] coin {} σ_pronosticada {:.4} = ×{:.2} la base {:.4} — riesgo ×{:.2}",
                                        coin_id, vol_fc, ratio, vol_base, vol_brake
                                    );
                                }
                            }
                            let env_cap = ((env_lev.floor() * vol_brake) as u32).clamp(1, risk_engine::envio::TOPE_ENVIO);
                            exec_leverage = apalancamiento_validado.unwrap_or(1).min(env_cap).max(1);
                        } else {
                            exec_leverage = 0; // SIN ORDEN: la matemática dijo NO (veto de la envolvente)
                        }

                        let ml_prob = engine_real.arena.coins[coin_id].ml_prob.load(Ordering::Relaxed);
                        if ml_prob > 0.80 || ml_prob < 0.20 {
                            is_high_confidence = true;
                        }

                        // D-108: Sincronización 1:1 OCO — Consumir directamente los targets calculados por RiskEngine.
                        // X-030/X-016 (REHAB-1): el fallback YA NO es ±40/±30 bps
                        // fijos (arbitrariedad que ignoraba τ y ATR): reconstruye
                        // la CURVA de horizonte desde las vistas vivas del arena
                        // (ambas son derivados de la misma curva post X-003) y la
                        // evalúa en la τ DOMINANTE del espectro de este símbolo.
                        // Sin espectro aún ⇒ ancla rápida (comportamiento scalp).
                        if core_tp > 0.0 || core_sl > 0.0 {
                            order_tp_price = if core_tp > 0.0 { core_tp } else { order_tp_price };
                            order_sl_price = if core_sl > 0.0 { core_sl } else { order_sl_price };
                        } else {
                            let tau_eff = engine_real
                                .temporal_spectrum
                                .get(coin_id)
                                .filter(|s| s.dominant_tau_ms > 0.0)
                                .map(|s| s.dominant_tau_ms)
                                .unwrap_or(quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS)
                                .clamp(
                                    quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS,
                                    quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS,
                                );
                            // G0-5 (Ola Ω14): FUENTE ÚNICA de brackets continuos desde arena.config.tp_at_tau / sl_at_tau.
                            let tp_frac = engine_real.arena.config.tp_at_tau(tau_eff);
                            let sl_frac = engine_real.arena.config.sl_at_tau(tau_eff);
                            // B3.2: el fallback de entrada también nace viable —
                            // pisos de fricción idénticos a genome_protection_prices.
                            // B3.19: + deslizamiento por latencia, como el gate.
                            // XLIV-8: misma ley (difusión) y misma función.
                            let atr_pct_entry = engine_real
                                .arena
                                .coins
                                .get(coin_id)
                                .map(|c| {
                                    let px = c.current_price.load(Ordering::Relaxed).max(1e-12);
                                    c.current_atr.load(Ordering::Relaxed) / px
                                })
                                .filter(|a| a.is_finite() && *a > 0.0)
                                .unwrap_or(0.0);
                            let Some((_, taker_fee_entry)) = engine_real.arena.config.fee_rates_for(coin_id) else {
                                if let Err(reason) = entry_reservation.cancel(&engine_real.arena) {
                                    quantum_arena::protection_health::mark_dirty();
                                    telemetry_engine::telemetry_err!("[ENTRY] fee desconocida, reserva no cancelable: {:?}", reason);
                                }
                                telemetry_engine::telemetry_err!("[ENTRY] {} sin fee observada para su símbolo/sesión: entrada retenida", parsed_sym);
                                continue;
                            };
                            let fee_rt_entry = risk_engine::tp_sl::roundtrip_friction(
                                taker_fee_entry,
                                engine_real.arena.config.base_slippage_floor.load(Ordering::Relaxed).max(0.00001),
                                atr_pct_entry,
                                engine_real.arena.config.latency_penalty_ms.load(Ordering::Relaxed).max(0.0),
                            );
                            let (sl_frac, tp_frac) =
                                quantum_arena::genome::SuperGenotype::friction_floors(fee_rt_entry, sl_frac, tp_frac);
                            order_tp_price = if is_long { entry_price * (1.0 + tp_frac) } else { entry_price * (1.0 - tp_frac) };
                            order_sl_price = if is_long { entry_price * (1.0 - sl_frac) } else { entry_price * (1.0 + sl_frac) };
                        }

                        // F4.8: la tesis del track de trayectoria — expectativas
                        // REALES del genoma (magnitud=distancia al TP del core,
                        // volumen=notional, duración=base_duration_ms evolucionable).
                        // CL-140c: nace más abajo, sólo si la entrada se envía.
                        let dur_ms = engine_real
                            .arena
                            .config
                            .base_duration_ms
                            .load(Ordering::Relaxed)
                            .max(1.0) as u64;
                        let tesis_de_trayectoria = Some((
                            is_long,
                            entry_price,
                            ((core_tp - entry_price) / entry_price).abs(),
                            _qty.abs() * entry_price,
                            dur_ms,
                        ));
                        prepared_entries.push((
                            reserved_entry.clone(),
                            order_tp_price,
                            order_sl_price,
                            is_high_confidence,
                            exec_leverage,
                            tesis_de_trayectoria,
                            techo_envolvente,
                        ));
                    }

                    for (
                        reserved_entry,
                        order_tp_price,
                        order_sl_price,
                        is_high_confidence,
                        exec_leverage,
                        tesis_de_trayectoria,
                        techo_envolvente,
                    ) in prepared_entries {
                        let (final_is_long, reserve_entry_price, final_qty, _, _) = reserved_entry.order;
                        let paredes = reserved_entry.paredes;
                        let reservation = reserved_entry.reservation;
                        let parsed_sym_str = parsed_sym.to_string();
                        let entry_oms = Arc::clone(&oms_session);
                        let entry_session = entry_oms.snapshot_token();
                        let arena_clone = Arc::clone(&engine_real.arena);
                        let entry_task = match entry_oms.begin_entry_task(&entry_session, &arena_clone) {
                            Ok(permit) => permit,
                            Err(reason) => {
                                if let Err(cancel_error) = reservation.cancel(&arena_clone) {
                                    quantum_arena::protection_health::mark_dirty();
                                    telemetry_engine::telemetry_err!("[ENTRY] reserva sin enviar no cancelable: {:?}", cancel_error);
                                }
                                telemetry_engine::telemetry_err!("[ENTRY] {}: {}", parsed_sym_str, reason);
                                continue;
                            }
                        };

                        // B3.29 — MAKER DESACTIVADO PARA MOMENTUM (adverse
                        // selection estructural). Medido en 39 entradas: 0%
                        // fills pasivos con ventanas de 15ms Y 400ms, con
                        // mid Y con bid/ask. Causa: las entradas por momentum
                        // compran cuando el precio YA se mueve a favor — una
                        // orden pasiva al bid sólo llena si el precio RETRO-
                        // CEDE (contradiciendo la señal). Es adverse selection
                        // clásico: maker fills = señal equivocada, taker fills
                        // = señal correcta. La ruta maker añade 400ms de
                        // latencia al 100% de las entradas para capturar ~0%
                        // de ahorro. DESACTIVADA hasta que existan señales
                        // B3.29 / CL-14 / R6-C5 (OLA Ω40/Ω42) — DESPACHO CANÓNICO IOC CON PROTECCIÓN DINÁMICA:
                        // La política operativa canónica (B3.29 / CL-14) impone `force_maker = false` incondicionalmente,
                        // despachando mediante IOC con guardia dinámica de slippage (AGY-AUD-P32). Esto elimina los
                        // 400ms de latencia pasiva y la selección adversa probada empíricamente (38/38 órdenes pasivas
                        // rechazadas o ejecutadas en retroceso adverso).
                        // La rotación de Hodge (`curl_share`) y la curvatura de Yang-Mills (`ym_action`) se preservan
                        // activamente en el OmniscientRegistry para la gobernanza continua del Consejo
                        // (SeniorMicroestructura modula por componente laminar 1.0 - 0.70*curl_share) y para
                        // telemetría forense de vórtices multiactivo.
                        let curl_share = engine_real.arena.registry.get_for_coin_or(coin_id, "hodge_curl_share", 0.0);
                        let ym_action = engine_real.arena.registry.get_value_or("yang_mills_action", 0.0);
                        let _is_mean_reversion_vortex = (curl_share > 0.75 || (curl_share > 0.60 && ym_action > 0.10))
                            && dbp > 0.0 && dap > 0.0 && dbp < dap;
                        let force_maker = false;
                        // B3.28 — PRECIO PASIVO AL LIBRO VIVO, no al mid
                        // congelado. Con maker_price = mid del tick
                        // desencadenante, el post-only a 400ms después o
                        // cruza (→taker con RTT extra) o queda lejos del
                        // libro movido (0% pasivo medido en 38 entradas).
                        // Pasivo al BID (para long) o ASK (para short): si
                        // el libro no se movió, descansa en top of book y
                        // llena con el próximo agresor opuesto.
                        let maker_price = if dbp > 0.0 && dap > 0.0 && dbp < dap {
                            if final_is_long { dbp } else { dap }
                        } else {
                            current_price
                        };
                        let iceberg_threshold = engine_real.arena.config.iceberg_volume_threshold.load(Ordering::Relaxed);
                        let iceberg_slices = engine_real.arena.config.iceberg_slice_count.load(Ordering::Relaxed).max(2.0);
                        let mut notional_volume = final_qty.abs() * current_price;
                        let mut final_qty = final_qty.abs();
                        let entry_atr_pct = engine_real
                            .arena
                            .coins
                            .get(coin_id)
                            .map(|c| {
                                let px = c.current_price.load(Ordering::Relaxed).max(1e-12);
                                c.current_atr.load(Ordering::Relaxed) / px
                            })
                            .filter(|a| a.is_finite() && *a > 0.0)
                            .unwrap_or(0.0);

                        // CL-41: lo que el riesgo validó para ESTA orden se lee
                        // de la ranura reservada (no de la primera abierta):
                        // su margen, que ya está en `used_margin`, y el
                        // apalancamiento validado (nocional / margen).
                        let (margen_propio, apalancamiento_validado) = {
                            let ranura = engine_real.arena.coins[coin_id].positions.get_slot(reservation.slot);
                            let margen = ranura.margin_used.load(Ordering::Relaxed);
                            let nocional = ranura.quantity.load(Ordering::Relaxed).abs()
                                * ranura.entry_price.load(Ordering::Relaxed);
                            (margen, risk_engine::envio::apalancamiento_validado(nocional, margen))
                        };
                        let rejected_reservation = reservation.clone();
                        let rollback_positions = move |arena: &Arc<quantum_arena::GlobalArena>| {
                            match rejected_reservation.cancel(arena) {
                                Ok(()) => true,
                                Err(reason) => {
                                    quantum_arena::protection_health::mark_dirty();
                                    telemetry_engine::telemetry_err!("[ENTRY ROLLBACK] exact reservation not cancellable: {:?}; other slots untouched", reason);
                                    false
                                }
                            }
                        };

                        // CL-41c: la decisión de envío y el reajuste de la reserva
                        // corren aquí, en el hilo del núcleo y antes del siguiente
                        // evento, como en el replay: la validación de la siguiente
                        // entrada ya ve el margen del exchange y ningún cierre del
                        // núcleo se intercala con el reajuste. El spawn sólo hace
                        // la E/S con el exchange.
                        let mut tope_spawn_guard: Option<(
                            risk_engine::tope_exposicion::TopeExposicion,
                            f64,
                            f64,
                            f64,
                            f64,
                        )> = None;
                        let decision_envio: Option<u32> = 'envio: {
                            // CORR-T1: los dos primeros vetos previos al envío (envolvente y
                            // FEE-BREAKER), en su orden, en `veto_previo_al_envio` (probada en este
                            // binario). Cualquiera revierte la reserva y NO envía.
                            if let Some(veto) = veto_previo_al_envio(exec_leverage, &parsed_sym_str) {
                                match veto {
                                    VetoPrevioAlEnvio::Envolvente => telemetry_engine::telemetry!(
                                        "🛡️ [ENVOLVENTE] Entrada bloqueada: evidencia insuficiente o capital no sostiene el riesgo mínimo (Kelly bayesiano). Ejecutando Rollback de estado."
                                    ),
                                    VetoPrevioAlEnvio::FeeBreaker => telemetry_engine::telemetry!(
                                        "🛑 [FEE-BREAKER] Entrada de {} vetada (símbolo suspendido — fees > bruto ganador). Rollback de estado.",
                                        parsed_sym_str
                                    ),
                                }
                                rollback_positions(&engine_real.arena);
                                break 'envio None;
                            }

                            // I-9 (N15b): el símbolo tiene piernas de un cierre
                            // anterior sin purgar. Una entrada ahora abriría con
                            // ellas armadas encima, al precio de la posición vieja.
                            if execution_engine::purga_pendiente::PURGAS_PENDIENTES
                                .bloquea_entrada(&parsed_sym_str)
                            {
                                telemetry_engine::telemetry!(
                                    "🧹 [PURGA-PENDIENTE] Entrada de {} vetada: piernas de un cierre anterior sin purgar. Rollback de estado.",
                                    parsed_sym_str
                                );
                                rollback_positions(&engine_real.arena);
                                break 'envio None;
                            }

                            let tope_exp = engine_real.risk_engine.tope_exposicion();
                            if tope_exp != risk_engine::tope_exposicion::TopeExposicion::Apagado {
                                let Some(spec) = quantum_arena::symbol_registry::try_spec(coin_id) else {
                                    rollback_positions(&engine_real.arena);
                                    break 'envio None;
                                };
                                let nocional_abierto =
                                    risk_engine::tope_exposicion::nocional_abierto_sin_ranura(
                                        &engine_real.arena,
                                        coin_id,
                                        reservation.slot,
                                    );
                                let capital_tope =
                                    engine_real.arena.unified_capital.load(Ordering::Relaxed);
                                let precio_entrada =
                                    if reserve_entry_price.is_finite() && reserve_entry_price > 0.0 {
                                        reserve_entry_price
                                    } else {
                                        current_price
                                    };
                                let min_notional_sym =
                                    risk_engine::capital_regime::effective_min_notional(
                                        spec.min_notional,
                                    );
                                match risk_engine::tope_exposicion::acotar_cantidad_envio_decimal(
                                    risk_engine::tope_exposicion::RestriccionEnvio {
                                        tope: tope_exp,
                                        capital: capital_tope,
                                        nocional_abierto,
                                        qty_reservada: final_qty,
                                        precio_riesgo: current_price,
                                        precio_entrada,
                                        techo_envolvente,
                                        step_size: spec.step_size,
                                        min_qty: spec.min_qty,
                                        min_notional: min_notional_sym,
                                    },
                                    execution_engine::fixed_filter::try_count_decimals(spec.step_size),
                                ) {
                                    risk_engine::tope_exposicion::DecisionCantidad::SinCambio => {}
                                    risk_engine::tope_exposicion::DecisionCantidad::Recortar(q_acotada) => {
                                        final_qty = q_acotada;
                                        notional_volume = final_qty * current_price;
                                        engine_real.arena.coins[coin_id]
                                            .positions
                                            .get_slot(reservation.slot)
                                            .quantity
                                            .store(final_qty, Ordering::Relaxed);
                                    }
                                    risk_engine::tope_exposicion::DecisionCantidad::Vetar => {
                                        telemetry_server::telemetry_err!(
                                            "[TOPE-HOST] Entrada {} vetada antes del envio: excede cota/envolvente o cae bajo minimo ejecutable.",
                                            parsed_sym_str
                                        );
                                        rollback_positions(&engine_real.arena);
                                        break 'envio None;
                                    }
                                }
                                tope_spawn_guard = Some((
                                    tope_exp,
                                    capital_tope,
                                    nocional_abierto,
                                    spec.min_qty,
                                    precio_entrada,
                                ));
                            }

                            // Sincronización Binance Leverage con Core Sizing y protección -2019 (D-382).
                            // CL-41: misma función que el replay; el margen libre
                            // no descuenta la reserva de esta orden y el
                            // apalancamiento enviado nunca supera el validado.
                            let free_margin = risk_engine::envio::margen_libre_sin_la_propia(
                                engine_real.arena.unified_capital.load(Ordering::Relaxed),
                                engine_real.arena.used_margin.load(Ordering::Relaxed),
                                margen_propio,
                            );
                            let free_margin = if fase_cartera == FaseCartera::F2 {
                                let is_long = final_is_long;
                                let arena = &engine_real.arena;
                                quantum_arena::symbol_registry::try_spec(reservation.coin_id).map_or(0.0, |spec| {
                                    risk_engine::orchestrator::PortfolioOrchestrator::new(arena).margen_cartera_publicado_para_orden(
                                        is_long, spec.min_notional, Some(reservation.clave()),
                                    )
                                })
                            } else {
                                free_margin
                            };
                            let effective_leverage = match risk_engine::envio::apalancamiento_de_envio(
                                exec_leverage,
                                apalancamiento_validado,
                                notional_volume,
                                free_margin,
                            ) {
                                Ok(apalancamiento) => {
                                    if apalancamiento != exec_leverage {
                                        telemetry_engine::telemetry!(
                                            "⚡ [LEVERAGE-ADAPT] {} de {}x a {}x (validado {:?}x, notional: {:.2} USDT, margen libre: {:.2} USDT)",
                                            parsed_sym_str, exec_leverage, apalancamiento, apalancamiento_validado, notional_volume, free_margin
                                        );
                                    }
                                    apalancamiento
                                }
                                Err(veto) => {
                                    telemetry_engine::telemetry!(
                                        "🚨 [MARGIN-GUARD] Orden abortada para {}: {:?} (notional {:.2} USDT, margen libre {:.2} USDT, validado {:?}x). Ejecutando Rollback.",
                                        parsed_sym_str, veto, notional_volume, free_margin, apalancamiento_validado
                                    );
                                    rollback_positions(&engine_real.arena);
                                    break 'envio None;
                                }
                            };
                            // CL-41b: la reserva retiene el margen que retendrá el
                            // exchange a este apalancamiento (≥ el validado):
                            // el margen libre de la siguiente entrada es el real.
                            if let Err(reason) = reservation.reajustar_margen(
                                &engine_real.arena,
                                risk_engine::envio::margen_de_envio(notional_volume, effective_leverage),
                            ) {
                                telemetry_engine::telemetry_err!(
                                    "[ENTRY] {}: reserva no reajustable ({:?}); envío retenido. Rollback.",
                                    parsed_sym_str, reason
                                );
                                rollback_positions(&engine_real.arena);
                                break 'envio None;
                            }
                            Some(effective_leverage)
                        };
                        // CL-140c: con la entrada vetada en el hilo del núcleo la
                        // reserva ya se revirtió; su traza no llega a nacer. Las
                        // reversiones del spawn las retira `conciliar`.
                        if let (Some(_), Some((t_long, t_precio, t_magnitud, t_nocional, t_dur_ms))) =
                            (decision_envio, tesis_de_trayectoria)
                        {
                            let nocional_audit = if tope_spawn_guard.is_some() {
                                final_qty * t_precio
                            } else {
                                t_nocional
                            };
                            trajectory_auditor.record_entry(
                                coin_id,
                                reservation.slot,
                                reservation.generation,
                                t_long,
                                t_precio,
                                event_time as u64,
                                t_magnitud,
                                nocional_audit,
                                t_dur_ms,
                            );
                        }

                        let control_alta = Arc::clone(&control_altas);
                        rt_handle.spawn(async move {
                            // Retain account identity through fills, rollback and the last OCO/
                            // emergency-close callback, even after submit itself has returned.
                            let _entry_task = entry_task;
                            // Vetada en el hilo del núcleo: la reserva ya se revirtió.
                            let Some(effective_leverage) = decision_envio else {
                                return;
                            };
                            let _settlement = quantum_engine::host_oms::EntrySettlement::acquire(
                                reservation.clone(),
                                final_is_long,
                            )
                            .await;

                            if let Err(reason) = entry_oms.check_entry(&entry_session, &arena_clone) {
                                telemetry_engine::telemetry_err!("[ENTRY] {}: {}", parsed_sym_str, reason);
                                if rollback_positions(&arena_clone) {
                                    quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                }
                                return;
                            }
                            let entry_executor = Arc::clone(entry_session.executor());
                            let sym_filter = match entry_executor.get_symbol_filter(&parsed_sym_str).await {
                                Ok(f) => f,
                                Err(e) => {
                                    // D-631: una entrada sin filtro real se aborta antes de
                                    // tocar el exchange y se revierte el estado local.
                                    telemetry_engine::telemetry_err!(
                                        "❌ [ENTRY] {} abortada: {} — Rollback de posición local.",
                                        parsed_sym_str, e
                                    );
                                    if rollback_positions(&arena_clone) {
                                        quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                    }
                                    return;
                                }
                            };
                            let dyn_step_size = sym_filter.step_size;
                            let dyn_tick_size = sym_filter.tick_size;
                            if let Some((
                                tope_exp,
                                capital_tope,
                                nocional_abierto,
                                spec_min_qty,
                                precio_entrada,
                            )) = tope_spawn_guard
                            {
                                let min_notional_vivo =
                                    risk_engine::capital_regime::effective_min_notional(
                                        sym_filter.min_notional,
                                    );
                                match risk_engine::tope_exposicion::acotar_cantidad_envio_decimal(
                                    risk_engine::tope_exposicion::RestriccionEnvio {
                                        tope: tope_exp,
                                        capital: capital_tope,
                                        nocional_abierto,
                                        qty_reservada: final_qty,
                                        precio_riesgo: current_price,
                                        precio_entrada,
                                        techo_envolvente,
                                        step_size: dyn_step_size,
                                        min_qty: spec_min_qty,
                                        min_notional: min_notional_vivo,
                                    },
                                    execution_engine::fixed_filter::try_count_decimals(dyn_step_size),
                                ) {
                                    risk_engine::tope_exposicion::DecisionCantidad::SinCambio => {}
                                    risk_engine::tope_exposicion::DecisionCantidad::Recortar(q_viva) => {
                                        final_qty = q_viva;
                                        notional_volume = final_qty * current_price;
                                    }
                                    risk_engine::tope_exposicion::DecisionCantidad::Vetar => {
                                        telemetry_server::telemetry_err!(
                                            "[TOPE-HOST] Entrada {} vetada tras filtro vivo: excede cota/envolvente o cae bajo minimo ejecutable.",
                                            parsed_sym_str
                                        );
                                        if rollback_positions(&arena_clone) {
                                            quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                        }
                                        return;
                                    }
                                }
                            }

                            // FMT-220/221: one named request and identity for every entry route.
                            // The dispatcher confirms leverage (including 1x) before submission;
                            // unsupported capabilities fail before any leverage/account mutation.
                            use execution_engine::entry_dispatch::{
                                new_entry_client_id, EntryRequest, EntryRoute,
                            };
                            let client_id = new_entry_client_id(final_is_long);
                            let route = if force_maker {
                                EntryRoute::Maker { price: maker_price }
                            } else if execution_engine::entry_dispatch::admite_iceberg(
                                execution_engine::binance_api::SUPPORTS_NATIVE_ICEBERG,
                                notional_volume,
                                iceberg_threshold,
                            ) {
                                let iceberg_qty = final_qty / iceberg_slices;
                                EntryRoute::Iceberg {
                                    price: maker_price,
                                    visible_quantity: iceberg_qty,
                                }
                            } else {
                                // AGY-AUD-P32: Dynamic Slippage Guarded IOC Entry Routing.
                                // Instead of unconditional taker Market order with unbounded slippage risk,
                                // route as Immediate-Or-Cancel (IOC) with an adaptive limit ceiling derived from
                                // the evolved base_slippage_floor and instantaneous volatility (atr_pct).
                                let base_slip = arena_clone.config.base_slippage_floor.load(Ordering::Relaxed).max(0.0001);
                                let dyn_slip = (base_slip + entry_atr_pct * 0.20).clamp(0.0005, 0.0035);
                                let ref_price = if final_is_long {
                                    if dap > 0.0 { dap } else { current_price }
                                } else {
                                    if dbp > 0.0 { dbp } else { current_price }
                                };
                                let raw_ioc_price = if final_is_long {
                                    ref_price * (1.0 + dyn_slip)
                                } else {
                                    ref_price * (1.0 - dyn_slip)
                                };
                                let ioc_price = execution_engine::executor::OrderExecutor::round_price_to_tick(
                                    raw_ioc_price,
                                    dyn_tick_size,
                                    !final_is_long,
                                );
                                let comprobar = std::env::var("TG_FILTRO_IOC").as_deref() == Ok("1");
                                let Some(ruta) = ruta_ioc_de_entrada(
                                    comprobar, sym_filter, final_qty, raw_ioc_price, ioc_price, final_is_long,
                                ) else {
                                    telemetry_engine::telemetry_err!(
                                        "[FILTRO-IOC] {}: límite, lote o nocional sin validar", parsed_sym_str
                                    );
                                    if rollback_positions(&arena_clone) {
                                        quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                    }
                                    return;
                                };
                                ruta
                            };
                            let entry_request = EntryRequest {
                                symbol: &parsed_sym_str,
                                is_long: final_is_long,
                                quantity: final_qty,
                                step_size: dyn_step_size,
                                tick_size: dyn_tick_size,
                                leverage: effective_leverage,
                                client_order_id: &client_id,
                                route,
                            };
                            if let Some(lectura) = paredes {
                                entry_executor.registry().guardar_paredes(&entry_request, lectura);
                            }
                            // Mismo evento y misma reserva que PUERTA_LIBRO. La cantidad pudo
                            // cambiar con los filtros del host. ORDER_SEND conserva su contrato.
                            telemetry_server::telemetry_log!(
                                "PUERTA_ENVIO ts={} symbol={} slot={} gen={} client_order_id={} qty={:e} paso={:e} tick={:e}",
                                ms_libro, parsed_sym_str, reservation.slot, reservation.generation,
                                client_id, final_qty, dyn_step_size, dyn_tick_size
                            );
                            // DEMO_TEL (T1): intento de envío de entrada, una vez por orden (no por tick).
                            // T2: declarado como INTENTO (sale antes de la revalidación y de la
                            // entrega; cantidad y ruta solicitadas, no el paquete final).
                            let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
                            telemetry_server::telemetry_log!(
                                "DEMO_TEL event=ORDER_SEND tipo=INTENTO ts={} symbol={} is_long={} qty={:.6} client_order_id={} lev={} route={:?}",
                                ts, parsed_sym_str, final_is_long, final_qty, client_id, effective_leverage, route
                            );
                            // V4H (INV-F): el guardia revalida la reserva contra el libro
                            // justo antes de cada llamada al exchange.
                            let entry_result = entry_oms.dispatch_entry_reservada(
                                &entry_session, entry_executor.as_ref(), &entry_request, &arena_clone,
                                Some(reservation.clave()),
                            ).await;
                            // DEMO_TEL T2: testigo del resultado del despacho (solo registro; las
                            // ramas de abajo deciden igual que antes). AMBIGUA = las mismas dos
                            // marcas que el primer brazo del match.
                            let resultado_envio = match &entry_result {
                                Ok(()) => "ENTREGADA",
                                Err(e) if e.starts_with("AMBIGUOUS") || e.starts_with("MAKER_CHASE_UNVERIFIED") => "AMBIGUA",
                                Err(_) => "RECHAZADA",
                            };
                            telemetry_server::telemetry_log!(
                                "DEMO_TEL event=ORDER_RESULT ts={} symbol={} client_order_id={} resultado={}",
                                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64,
                                parsed_sym_str, client_id, resultado_envio
                            );

                            // CAPITAL-UNICO V4M (D1, L-A1H): el host ejecuta la MISMA resolucion que
                            // prueba la bateria (`host_oms::resolver_resultado_de_entrada`, con su
                            // reserva y su settlement reales): consulta de esta identidad sin reenvio
                            // ante un envio ambiguo, reversion exacta una vez ante un rechazo firme
                            // sin ejecucion, borde de A2, padre e hija maker por su evidencia
                            // terminal y confirmacion con la marca terminal.
                            let envio_descrito = match &entry_result {
                                Ok(()) => "Ok".to_string(),
                                Err(e) => e.clone(),
                            };
                            let desenlace = quantum_engine::host_oms::resolver_resultado_de_entrada(
                                entry_result,
                                &entry_oms,
                                &entry_session,
                                &arena_clone,
                                &entry_executor,
                                &reservation,
                                &client_id,
                                final_qty.abs(),
                                execution_engine::entry_dispatch::ENTRY_RECOVERY_DEADLINE,
                            )
                            .await;
                            use quantum_engine::host_oms::DesenlaceDeEntrada;
                            let orden_seis = (final_is_long, reserve_entry_price, final_qty, order_tp_price, order_sl_price);
                            entry_oms.anotar_seis(&entry_request, orden_seis, ts, &envio_descrito, desenlace);
                            let ejecutada = match desenlace {
                                DesenlaceDeEntrada::Confirmada { ejecutada, envio_ambiguo: false } => ejecutada,
                                DesenlaceDeEntrada::Confirmada { ejecutada, envio_ambiguo: true } => {
                                    telemetry_engine::telemetry!(
                                        "✅ [ENTRY] {} id={} envío={}: ejecutada {:.8} — reserva confirmada; protección por el vigilante.",
                                        parsed_sym_str, client_id, envio_descrito, ejecutada
                                    );
                                    // CL-46b: el diario B2.7 también aquí.
                                    anotar_diario_de_posicion(
                                        &arena_clone,
                                        &reservation,
                                        &parsed_sym_str,
                                        final_is_long,
                                        ejecutada.min(final_qty.abs()),
                                        reserve_entry_price,
                                        None,
                                    );
                                    if order_tp_price <= 0.0 || order_sl_price <= 0.0 {
                                        quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                    }
                                    quantum_arena::protection_health::mark_dirty();
                                    return;
                                }
                                DesenlaceDeEntrada::Revertida => {
                                    telemetry_engine::telemetry!(
                                        "❌ [ENTRY] {} id={} envío={}: rechazo o terminal sin ejecución — Rollback exacto de la reserva.",
                                        parsed_sym_str, client_id, envio_descrito
                                    );
                                    return;
                                }
                                DesenlaceDeEntrada::ReversionImposible => {
                                    telemetry_engine::telemetry_err!("[ENTRY ROLLBACK] {} id={}: reserva exacta no cancelable; otras ranuras intactas", parsed_sym_str, client_id);
                                    return;
                                }
                                DesenlaceDeEntrada::ConfirmacionRechazada => {
                                    telemetry_engine::telemetry_err!("[ENTRY CONFIRM] {} id={}: stale/mismatched reservation; reconcile fill, do not confirm another slot", parsed_sym_str, client_id);
                                    return;
                                }
                                DesenlaceDeEntrada::CanceladaPorDeadline => {
                                    telemetry_engine::telemetry_err!(
                                        "⏰ [ENTRY RECOVERY DEADLINE] {} id={}: admisión revocada; cancelación local sin certificar fill ni OCO",
                                        parsed_sym_str, client_id
                                    );
                                    return;
                                }
                                DesenlaceDeEntrada::Conservada => {
                                    telemetry_engine::telemetry_err!(
                                        "⏳ [ENTRY PENDING RECONCILIATION] {} id={} envío={}. Reserva, cargo y settlement conservados; NO se certifica fill ni se hace rollback.",
                                        parsed_sym_str, client_id, envio_descrito
                                    );
                                    return;
                                }
                            };
                            {
                                    // CL-45b: lo llenado (≤ lo pedido) dimensiona el
                                    // bracket y el diario. Con la cantidad pedida, un
                                    // parcial apilado sobre otra ranura del mismo lado
                                    // ponía TP/SL de esta ranura sobre la ajena.
                                    let cantidad_llenada = ejecutada.min(final_qty.abs());
                                    if order_tp_price > 0.0 && order_sl_price > 0.0 {
                                        let tag = if is_high_confidence { "🎯 [OCO TENSOR]" } else { "🛡️ [OCO GUARD]" };
                                        telemetry_engine::telemetry!(
                                            "{} Protección para {} (TP: {:.4}, SL: {:.4})",
                                            tag, parsed_sym_str, order_tp_price, order_sl_price
                                        );
                                        // D-125: Resiliencia OCO con 3 retries y cierre de emergencia si falla
                                        // Con la guarda activa sólo esperamos si todavía no se ve el lado.
                                        let paciente = entry_executor.usa_objetivo_paciente();
                                        let revisar_alta = control_alta.reponer && !paciente;
                                        let preparar_par = |intento| {
                                            let micros = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_micros();
                                            let id = format!("CONT_oco_{micros}_{intento}");
                                            execution_engine::trade_accounting::anticipar_par(
                                                &arena_clone.coins[reservation.coin_id].positions, &parsed_sym_str,
                                                final_is_long, (reservation.slot, reservation.generation), &id, paciente,
                                            );
                                            id
                                        };
                                        // La parada anterior ya cubre esta compra durante la espera.
                                        let mut base_previa = paciente.then(|| preparar_par(1));
                                        if let Some(id) = base_previa.as_deref() {
                                            anotar_diario_de_posicion(&arena_clone, &reservation, &parsed_sym_str,
                                                final_is_long, cantidad_llenada, reserve_entry_price, Some(id));
                                        }
                                        if !revisar_alta {
                                            tokio::time::sleep(tokio::time::Duration::from_millis(350)).await;
                                        }
                                        let (mut cantidad_stop, mut cambio_stop) = (None, false);
                                        let mut oco_success = false;
                                        let mut position_evidence_unknown = false;
                                        // I-8 (N18): los rechazos de cada intento,
                                        // para distinguir el freno temporal del
                                        // exchange de un bracket inaplicable.
                                        let mut errores_bracket: Vec<String> = Vec::with_capacity(3);
                                        for retry in 1..=3 {
                                            {
                                                let still_open = match entry_executor.fetch_position_risk().await {
                                                    Ok(ps) => {
                                                        execution_engine::reconciliation::cantidad_abierta_del_lado(
                                                            &ps, &parsed_sym_str, final_is_long,
                                                        )
                                                        .is_some()
                                                    }
                                                    Err(e) => {
                                                        position_evidence_unknown = true;
                                                        errores_bracket.push(format!("POSITION_EVIDENCE_UNKNOWN: {e}"));
                                                        quantum_arena::protection_health::mark_dirty();
                                                        telemetry_engine::telemetry_err!(
                                                            "⚠️ [OCO UNKNOWN] {} positionRisk falló ({}): cero OCO; cantidad desconocida y reconciliación pendiente",
                                                            parsed_sym_str, e
                                                        );
                                                        break;
                                                    }
                                                };
                                                if !still_open && revisar_alta && retry == 1 {
                                                    tokio::time::sleep(tokio::time::Duration::from_millis(350)).await;
                                                } else if !still_open {
                                                    // I-14 (N34): la fila plana puede ser un
                                                    // cierre (el SL local, el aplanado inmune,
                                                    // un TP de un intento anterior) o una
                                                    // posición que positionRisk aún no muestra.
                                                    // La bandera sucia hace que el vigilante
                                                    // audite en su disparo siguiente, no en la
                                                    // nominal. Si positionRisk sigue sin
                                                    // mostrarla entonces, se vuelve a mirar
                                                    // tres veces en medio minuto (N34c).
                                                    telemetry_engine::telemetry!(
                                                        "✅ [OCO-SKIP] {} sin posición abierta en positionRisk antes de bracket retry {}/3 (cerrada o aún sin mostrar) — la audita el vigilante",
                                                        parsed_sym_str, retry
                                                    );
                                                    quantum_arena::protection_health::mark_dirty();
                                                    vuelve_a_mirar();
                                                    oco_success = true; // no más retries
                                                    break;
                                                }
                                            }
                                            let qty_intent = cantidad_llenada;
                                            let mut marca = None;
                                            let consulta = Instant::now();
                                            let qty_bracket = match entry_executor.fetch_position_risk().await {
                                                Ok(ps) => {
                                                    if revisar_alta {
                                                        let alta = PosicionAProteger {
                                                            symbol: &parsed_sym_str, is_long: final_is_long,
                                                            qty: qty_intent, entry_price: reserve_entry_price, entry_tau_ms: 0,
                                                            riesgo: ps.iter().find(|p| p.symbol == parsed_sym_str
                                                                && p.is_open() && p.is_long() == final_is_long),
                                                            consulta, control: &control_alta,
                                                        };
                                                        let dual = entry_executor.is_hedge_mode.load(Ordering::SeqCst);
                                                        match alta.stop_inicial(dual, order_sl_price, dyn_tick_size) {
                                                            Ok(precio) => marca = precio,
                                                            Err(e) => {
                                                                telemetry_engine::telemetry_err!("[LIQUIDACIÓN] {}: {}", parsed_sym_str, e);
                                                                errores_bracket.push(e.to_string());
                                                                break; // X-009 relee y cierra el saldo real.
                                                            }
                                                        }
                                                    }
                                                    match execution_engine::reconciliation::cantidad_abierta_del_lado(
                                                        &ps, &parsed_sym_str, final_is_long,
                                                    ) {
                                                        Some(real) if real > 0.0 => real.min(qty_intent),
                                                        _ => {
                                                            // I-14 (N34): la misma fila plana que
                                                            // arriba, ahora en la segunda lectura:
                                                            // un cierre o una posición que
                                                            // positionRisk aún no muestra. Sin la
                                                            // bandera, el vigilante no la audita
                                                            // hasta la nominal.
                                                            telemetry_engine::telemetry!(
                                                                "✅ [OCO-SKIP] {} sin posición abierta en positionRisk antes de bracket retry {}/3 (cerrada o aún sin mostrar) — la audita el vigilante",
                                                                parsed_sym_str, retry
                                                            );
                                                            quantum_arena::protection_health::mark_dirty();
                                                            vuelve_a_mirar();
                                                            oco_success = true;
                                                            break;
                                                        }
                                                    }
                                                }
                                                Err(e) => {
                                                    position_evidence_unknown = true;
                                                    errores_bracket.push(format!("POSITION_EVIDENCE_UNKNOWN: {e}"));
                                                    quantum_arena::protection_health::mark_dirty();
                                                    telemetry_engine::telemetry_err!(
                                                        "⚠️ [OCO UNKNOWN] {} positionRisk falló ({}): cero OCO; cantidad desconocida y reconciliación pendiente",
                                                        parsed_sym_str, e
                                                    );
                                                    break;
                                                }
                                            };
                                            if qty_bracket < qty_intent {
                                                telemetry_engine::telemetry!(
                                                    "⏳ [OCO] {} posición real {:.4} < intent {:.4} — bracketeando lo existente (intento {}/3)",
                                                    parsed_sym_str, qty_bracket, qty_intent, retry
                                                );
                                            }
                                            let base_id = base_previa.clone().unwrap_or_else(|| preparar_par(retry));
                                            let proteccion = if let Some(precio) = marca {
                                                base_previa = Some(base_id.clone());
                                                cambio_stop |= revisar_parada(qty_bracket, qty_intent, cantidad_stop.replace(qty_bracket));
                                                let stop = entry_executor.place_algo_leg(
                                                    &parsed_sym_str, final_is_long, "STOP_MARKET", qty_bracket, precio,
                                                    dyn_step_size, dyn_tick_size, &format!("{base_id}_SL"), true, false,
                                                ).await;
                                                if stop.is_ok() {
                                                    if let Err(e) = entry_executor.place_algo_leg(
                                                        &parsed_sym_str, final_is_long, "TAKE_PROFIT_MARKET", qty_bracket,
                                                        order_tp_price, dyn_step_size, dyn_tick_size, &format!("{base_id}_TP"), false, false,
                                                    ).await {
                                                        telemetry_engine::telemetry_err!("[TP] {} con stop confirmado y objetivo pendiente: {}", parsed_sym_str, e);
                                                        quantum_arena::protection_health::mark_dirty();
                                                    }
                                                }
                                                stop
                                            } else {
                                                entry_executor.execute_oco_order(&parsed_sym_str, final_is_long, qty_bracket, order_tp_price, order_sl_price, dyn_step_size, dyn_tick_size, &base_id).await
                                            };
                                            match proteccion {
                                                Ok(_) => {
                                                    oco_success = true;
                                                    if revisar_alta && (cambio_stop || qty_bracket < qty_intent) {
                                                        quantum_arena::protection_health::mark_dirty();
                                                    }
                                                    if paciente { break; }
                                                    // B2.7 — DIARIO DE CONTEXTO: persistir qué procesos y
                                                    // predicciones seguían esta posición (directriz del
                                                    // operador: al reconectar, recuperar NO solo la posición
                                                    // sino su contexto). entry_tau_ms del Position NUNCA se
                                                    // seteaba (capacidad fantasma) — este diario es la única
                                                    // fuente de τ de entrada y ml de motivación.
                                                    // B3.1: τ REAL — el core guarda la τ dominante
                                                    // del espectro en Position.entry_tau_ms al abrir
                                                    // (REHAB-1b); este spawn alcanza el arena
                                                    // compartido, que expone ese atomic. La
                                                    // capacidad fantasma muere aquí: el diario
                                                    // persiste la τ que motivó la entrada y la
                                                    // recuperación B2.7 re-protege con rigor
                                                    // espectral en vez del ancla rápida.
                                                    // CL-45b: con lo ejecutado y la τ de la ranura
                                                    // de ESTA reserva (antes: la cantidad pedida y la
                                                    // primera ranura abierta del lado).
                                                    anotar_diario_de_posicion(
                                                        &arena_clone,
                                                        &reservation,
                                                        &parsed_sym_str,
                                                        final_is_long,
                                                        cantidad_llenada,
                                                        reserve_entry_price,
                                                        Some(&base_id),
                                                    );
                                                    break;
                                                }
                                                Err(e) => {
                                                    telemetry_engine::telemetry_err!("⚠️ [OCO RETRY {}/3] Falló bracket para {}: {}", retry, parsed_sym_str, e);
                                                    errores_bracket.push(e);
                                                    tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
                                                }
                                            }
                                        }
                                        if position_evidence_unknown {
                                            quantum_arena::protection_health::mark_dirty();
                                            telemetry_engine::telemetry_err!(
                                                "⚠️ [OCO UNKNOWN] {} queda sin nuevas órdenes ni cierre teórico; sólo reconciliación",
                                                parsed_sym_str
                                            );
                                        } else if !oco_success
                                            && execution_engine::freno_temporal::tras_bracket_fallido(&errores_bracket)
                                                == execution_engine::freno_temporal::TrasBracketFallido::DiferirAlVigilante
                                        {
                                            // I-8 (Línea I, fila N18 del censo C-F7b): los
                                            // tres intentos los rechazó el freno temporal
                                            // del exchange (429/418 o su cuota) sin enviarlos.
                                            // El cierre de emergencia y la purga los rechazaría
                                            // el mismo freno, y X-009 armaba por eso el
                                            // kill-switch PERMANENTE (rearme humano) por un
                                            // freno que el exchange levanta solo (M4-C02). La
                                            // posición sigue viva y llenada: su diario se
                                            // anota, y la protección queda sucia para que el
                                            // vigilante (CL-44) le ponga el bracket al acabar el
                                            // freno (mientras dura, su lectura de posiciones
                                            // también frena). Las entradas nuevas ya las para
                                            // el propio freno. Con un solo rechazo genuino del
                                            // exchange se sigue el X-009 de siempre.
                                            telemetry_engine::telemetry_err!(
                                                "⏸️ [OCO DIFERIDO] {}: los {} intentos de bracket los rechazó el freno temporal del exchange; sin cierre de emergencia ni kill-switch, el vigilante re-protege al acabar el freno. Último: {:?}",
                                                parsed_sym_str,
                                                errores_bracket.len(),
                                                errores_bracket.last()
                                            );
                                            if !paciente {
                                                anotar_diario_de_posicion(&arena_clone, &reservation, &parsed_sym_str,
                                                    final_is_long, cantidad_llenada, reserve_entry_price, None);
                                            }
                                            quantum_arena::protection_health::mark_dirty();
                                        } else if !oco_success {
                                            // X-009 (REHAB-3): protocolo de emergencia
                                            // CORRECTO: cerrar PRIMERO (la protección
                                            // sigue viva hasta el aterrizaje del close),
                                            // purgar órdenes después, y ESCALAR si el
                                            // cierre falla — antes los errores se
                                            // tragaban con `let _` dejando posiciones
                                            // naked en el exchange con estado local limpio.
                                            telemetry_engine::telemetry_err!("🚨 [EMERGENCY CLOSE] Sin stop seguro para {}. Cerrando posición a mercado ANTES de purgar órdenes.", parsed_sym_str);
                                            let is_long_close = final_is_long;
                                            // OCO-F2: cerrar la posición REAL del exchange,
                                            // no la qty teórica (reduceOnly con qty > posición
                                            // ⇒ rechazo -2022 y posición naked).
                                            'close_with_known_quantity: {
                                            let close_qty = match entry_executor.fetch_position_risk().await {
                                                Ok(ps) => {
                                                    match execution_engine::reconciliation::cantidad_abierta_del_lado(
                                                        &ps, &parsed_sym_str, is_long_close,
                                                    ) {
                                                        Some(quantity) if quantity > 0.0 => quantity,
                                                        _ => break 'close_with_known_quantity,
                                                    }
                                                }
                                                Err(e) => {
                                                    quantum_arena::protection_health::mark_dirty();
                                                    telemetry_engine::telemetry_err!(
                                                        "⚠️ [EMERGENCY UNKNOWN] POSITION_EVIDENCE_UNKNOWN {}: {}; cero cierre/purga con cantidad teórica; sólo reconciliación",
                                                        parsed_sym_str, e
                                                    );
                                                    break 'close_with_known_quantity;
                                                }
                                            };
                                            let entrada = entrada_de_emergencia(
                                                &arena_clone, &parsed_sym_str, is_long_close,
                                            );
                                            let orden = entry_executor
                                                .execute_reduce_only_market_with_reconciliation(
                                                    &parsed_sym_str,
                                                    is_long_close,
                                                    close_qty,
                                                    dyn_step_size,
                                                );
                                            let close_res = con_su_entrada(entrada, orden).await;
                                            // La purga sólo sigue a un cierre completo o
                                            // a una posición plana comprobada, nunca a un
                                            // residual/unknown ni a un fallo de snapshot.
                                            if close_res.is_ok() {
                                                if let Err(ce) = entry_executor.cancel_position_oco_orders(&parsed_sym_str, is_long_close).await {
                                                    telemetry_engine::telemetry_err!("⚠️ [EMERGENCY] Purga de órdenes de {} falló: {}", parsed_sym_str, ce);
                                                    anotar_purga_pendiente(&parsed_sym_str, is_long_close);
                                                }
                                            }
                                            match close_res {
                                                Ok(()) => {
                                                    // Legacy local exit estimate; identity, fill
                                                    // confirmation and exactly-once learning remain
                                                    // pending. Do not treat it as a rejected entry.
                                                    record_emergency_close(
                                                        &parsed_sym_str,
                                                        is_long_close,
                                                        close_qty,
                                                        &arena_clone,
                                                        entrada,
                                                        "X-009",
                                                    );
                                                    // Confirmed exposure is NOT an unfilled reservation.
                                                    // Keep accounting until execution/reconciliation resolves
                                                    // the exit; never refund entry fees as a rejected order.
                                                    quantum_arena::protection_health::mark_dirty();
                                                    quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                                }
                                                Err(es) => {
                                                    // ESCALADA X-009: posición viva en el
                                                    // exchange SIN protección y sin estado
                                                    // local — esto es incidente, no log.
                                                    telemetry_engine::telemetry_err!(
                                                        "🚨🚨 [X-009 ESCALADA] {} SIN CERRAR tras retry ({}): posición potencialmente naked en el exchange. Kill-switch ARMADO + estado local conservado para el ciclo de reconciliación.",
                                                        parsed_sym_str, es
                                                    );
                                                    entry_executor.trigger_kill_switch();
                                                    arena_clone.kill_switch_active.store(true, Ordering::SeqCst);
                                                    // V4L (L-F6): causa global (posicion desnuda): cruza relevos (N58).
                                                    arena_clone.latch_global.store(true, Ordering::SeqCst);
                                                    arena_clone.latch_global_fijo.store(true, Ordering::SeqCst);
                                                    // CL-44 (ADR-0015): el latch no abandona
                                                    // la posición. El vigilante la audita en
                                                    // 5 s: re-bracket o, con rechazos
                                                    // repetidos, cierre de escalada; y el
                                                    // núcleo sigue gestionando su SL local.
                                                    quantum_arena::protection_health::mark_dirty();
                                                    // SIN rollback: el estado local refleja la
                                                    // posición que el exchange aún sostiene.
                                                }
                                            }
                                            }
                                        }
                                        if oco_success {
                                            quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                        }
                                    } else {
                                        quantum_engine::host_oms::EntrySettlement::release_for(&reservation);
                                    }
                                }
                        });
                    }
                }
            }

            msg_count += 1;
            if msg_count.is_multiple_of(100) {
                // I-2b (Línea I): D = pared − (pared del arranque del bucle +
                // tiempo monótono). Entra en red+reloj con el signo contrario
                // hasta que I-5 unifique el reloj; sin D, una corrección de
                // w32time se confunde con red.
                if let Ok(pared) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                    deriva_reloj_ms = data_ingest::edad_feed::deriva_pared_frente_monotono(
                        i64::try_from(pared.as_millis()).unwrap_or(i64::MAX),
                        local_ms_now,
                        instant_baseline.elapsed(),
                    );
                    engine_real
                        .arena
                        .deriva_reloj_pared_ms
                        .store(deriva_reloj_ms, Ordering::Relaxed);
                }
                // LG-12: los límites de peticiones son los del exchange
                // (constantes del ejecutor), no genes evolucionados.

                // X-016/X-044 (REHAB-1): el espectro respira en telemetría —
                // fusión y τ dominante por símbolo. Primera visibilidad del
                // continuo en operación (antes: cero consumidores visibles).
                // X-044 (REHAB-5): y los PESOS del ensamble (Hedge/Brier) junto a
                // él — la calibración viva deja de ser invisible.
                // CL-139: una vez por minuto del reloj del proceso, no cada
                // 100 mensajes (≤ 26·1 440 líneas/día sea cual sea el feed).
                let toca_espectro =
                    cadencia_espectro.admitir(instant_baseline.elapsed().as_millis() as u64).is_some();
                for (ci, sym) in symbols_clone.iter().enumerate().filter(|_| toca_espectro) {
                    if let Some(spec) = engine_real.temporal_spectrum.get(ci) {
                        let ens_w = engine_real
                            .ensembles
                            .get(ci)
                            .map(|e| e.weights())
                            .unwrap_or([0.5, 0.5]);
                        let ml_p = engine_real.arena.coins[ci].ml_prob.load(Ordering::Relaxed);
                            if ci < 3 || spec.fused_score.abs() > 0.5 {
                                telemetry_engine::telemetry!(
                                    "🌈 [ESPECTRO] {} fusión {:+.3} τ_dom {}ms pers[{:.2},{:.2}] ensamble[F:{:.4} NN:{:.4}] ml={:.4}",
                                sym,
                                spec.fused_score,
                                format_tau(spec.dominant_tau_ms),
                                spec.scales[8].persistence,
                                spec.scales[14].persistence,
                                ens_w[0],
                                ens_w[1],
                                ml_p
                            );
                        }
                    }
                }

                let mut total_unrealized_pnl = 0.0;

                for coin in engine_real.arena.coins.iter() {
                    if coin.positions.is_any_open() {
                        // D-183: Leer de coin.metrics.pnl_unrealized
                        total_unrealized_pnl += coin.metrics.pnl_unrealized.load(Ordering::Relaxed);
                    }
                }
                // DEMO_TEL (T1): dentro del bloque de cada 100 mensajes, no por tick.
                let open_positions = engine_real.arena.coins.iter().filter(|c| c.positions.is_any_open()).count();
                let ts_now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
                telemetry_server::telemetry_log!(
                    "DEMO_TEL event=UNREALIZED_PNL ts={} total_upnl={:.6} open_positions={}",
                    ts_now, total_unrealized_pnl, open_positions
                );

                let win_rate = if total_trades > 0 { (total_wins as f64 / total_trades as f64) * 100.0 } else { 0.0 };

                // GLM-214 (H2): cuando el FEE-BREAKER ya publicó la VERDAD DEL
                // EXCHANGE (/fapi/v1/income), el display financiero la prefiere
                // sobre los receipts internos — el interno quedó en 0.0000 con
                // el exchange cobrando de verdad (corrida A3). Sin closes
                // todavía se conserva la fuente interna: no se fabrican ceros
                // (contrato F1-099). Este sigue siendo el ÚNICO escritor del
                // seqlock.
                let (x_gross, x_fees, x_closes, x_wins) =
                    telemetry_server::profiler::read_exchange_income();
                let (gross_display, net_display, wr_display) = if x_closes > 0
                    && x_gross.is_finite()
                    && x_fees.is_finite()
                {
                    (
                        x_gross,
                        x_gross + x_fees,
                        (x_wins as f64 / x_closes as f64) * 100.0,
                    )
                } else {
                    (total_gross_pnl, total_net_pnl, win_rate)
                };

                // Update Central Profiler for Financial Dashboarding (Zero-Allocation Atomic)
                telemetry_server::profiler::update_financials_atomic(
                    gross_display,
                    net_display,
                    wr_display,
                    if privada {
                        f64::from_bits(unified_capital.load(std::sync::atomic::Ordering::Relaxed))
                    } else {
                        engine_real.arena.unified_capital.load(Ordering::Acquire)
                    },
                );

                // FASE 18 (XCIII, F7-A-H1): los emits al Zero-Copy Bus se
                // RETIRAN — ver comentario de abajo. El payload que alimentaban
                // se retira con ellos (era sólo para esos emits).

                // XCIII (F7-A-H1 del barrido): los emits a zero_copy_bus se
                // RETIRAN — el anillo de 64MB con RAM clavada (VirtualLock)
                // no tiene LECTOR (read_recent_events/ghost_flusher: 0 callers;
                // el flusher era simulado). Cada emit materializaba el Lazy y
                // fijaba 64MB para escribir a /dev/null. El consumidor vivo de
                // predicción-vs-realidad es storage-engine::mmap_bus (seqlock,
                // persistido, el daemon lo lee) vía write_prediction_vs_reality_ext
                // en god-engine-core — esa ruta NO se toca. Si algún día se
                // cablea un lector real para este bus, restaurar los emits.

                // Enviar también al ws clásico temporalmente si es estricto, o preferiblemente
                // dejar que un background task procese el ring buffer.
                // Como es refactorización cuántica, delegamos OmniUpdate al background.
                let _ = loop_telemetry_tx.send(telemetry_server::TelemetryEvent::OmniUpdate {
                    latency_ms: if event_time > 0 { latency_ms as u64 } else { 0 },
                    latency_panic,
                    dark_alpha: {
                        let liq_as_of = if event_time > 0 { event_time as u64 } else { now_ms.max(0) as u64 };
                        engine_real.liquidation_severity_at(0, liq_as_of).ok().flatten().unwrap_or(0.0)
                    },
                    unrealized_pnl: total_unrealized_pnl,
                    gross_pnl: total_gross_pnl,
                    net_pnl: total_net_pnl,
                    win_rate,
                    trade_duration_avg: 0.0,
                });

                // FASE 8: Legacy process respawn removed in favor of in-memory Hot-Swap via PhaseOrchestrator.
            }
            if msg_count.is_multiple_of(5000) {
                let latencia_ns = start.elapsed().as_nanos();
                registrar_muestra_latencia(&histograma_latencia, latencia_ns);
                telemetry_server::telemetry_log!(
                    "⏱️ [TELEMETRY] Processed 5000 ticks/klines. Cumulative Fees: ${:.4}. Last tick: {} ns. Flight recorder: samples={} p99_est_ns={}",
                    total_fees,
                    latencia_ns,
                    histograma_latencia.sample_count(),
                    histograma_latencia.percentile(0.99),
                );

                // I-7: primero CONSUMIR las respuestas del borde anterior
                // (aplicación diferida, sin bloquear: try_recv y nada más).
                while let Ok(respuesta) = rx_desde_almacen.try_recv() {
                    match respuesta {
                        RespuestaAlmacen::Sincronizada { cambio: Some((env, _mtime)) } => {
                            // CL-40: el almacén sancionó una generación más
                            // nueva; el bosque se replanta a su alrededor.
                            if shadow_forest.seguir_generacion(env.generation, &env.genome) {
                                telemetry!(
                                    "🌲 [SHADOW FOREST] Replantado alrededor de la generación {}",
                                    env.generation
                                );
                            }
                        }
                        RespuestaAlmacen::Sincronizada { cambio: None } => {}
                        RespuestaAlmacen::Promocion(Ok((env, _mtime))) => {
                            // CL-40c: el arena y el bosque usan el genoma tal
                            // como quedó en el almacén (lo que leerán el
                            // demonio y el próximo arranque).
                            env.genome.apply_to_arena(&engine_real.arena);
                            shadow_forest.seguir_generacion(env.generation, &env.genome);
                            telemetry!(
                                "🧬 [I-7] Hot-Swap diferido aplicado: generación {} (aplicada un borde después de la cosecha)",
                                env.generation
                            );
                        }
                        RespuestaAlmacen::Promocion(Err(e)) => telemetry!(
                            "🚫 [T-03] Cosecha rechazada por el gate del almacén — arena intacto: {}",
                            e
                        ),
                    }
                }

                // CL-40 (I-7): vigilar la sanción del almacén — la metadata
                // y la relectura viven en el worker, no aquí.
                let _ = tx_almacen.send(PedidoAlmacen::Sincronizar);

                // FASE 12: Cosecha Cuántica en vivo (ShadowForest) — CPU pura.
                let (winner, leaderboard) = shadow_forest.harvest_best_genome();
                let _ = loop_telemetry_tx.send(telemetry_server::TelemetryEvent::ShadowLeaderboard(leaderboard));
                // D-689: la cosecha sólo cambia el genoma de producción con la
                // evolución en vivo armada explícitamente.
                let winner = winner.filter(|_| evolution_engine::online_daemon::live_evolution_armed_for_env());

                if let Some((new_alpha, pnl_gained)) = winner {
                    telemetry!("🧬 [SHADOW FOREST] ¡Cosecha Exitosa! Universo Mutante generó +${:.2} extra. Promoción diferida vía worker...", pnl_gained);
                    // T-03 — EMBUDO ÚNICO: la cosecha pasa ANTES por
                    // GenomeEnvelope::promote (gate de bounds/RR). I-7: el
                    // promote (fsync) lo ejecuta el worker; el hot-swap se
                    // aplica en el borde SIGUIENTE con la respuesta.
                    let _ = tx_almacen.send(PedidoAlmacen::Promover {
                        genoma: Box::new(new_alpha.clone()),
                        razon: format!("cosecha shadow forest: +${:.2} vs control", pnl_gained),
                    });

                    let _ = loop_telemetry_tx.send(telemetry_server::TelemetryEvent::GenomeUpdate(Box::new(new_alpha)));
                } else {
                    // Si no hubo cosecha, enviamos el genoma actual
                    let current_genome = quantum_arena::genome::SuperGenotype::current_from_arena(&engine_real.arena);
                    let _ = loop_telemetry_tx.send(telemetry_server::TelemetryEvent::GenomeUpdate(Box::new(current_genome)));
                }
            }
        }
        telemetry_server::telemetry_log!("✅ [UNIFIED CORE] Unified Event Loop safely terminated.");
        drop(tx_parejo);

        // CERT-M4-H02 — DRENAJE GRACEFUL: kill-switch + flatten-all de TODO
        // lo vivo + persistencia del estado aprendido, ANTES de salir.
        // (El bucle normal nunca termina: sólo se llega aquí por shutdown.)
        {
            execution_engine::aplanado_inmune::marcar_lock_fijo(
                &engine_real.arena,
                &exec.load_full(),
            );
            APAGANDO.store(true, Ordering::SeqCst);
            if fase_cartera == FaseCartera::F2 {
                puente_cuenta.retirar_observadores_cartera_v5();
            }
            let mut recibo = quantum_engine::host_oms::ReciboApagado::default();
            let inmune_quieto =
                rt_handle_for_thread.block_on(esperar_aplanado_inmune_en_curso());
            let _aplanado = quantum_arena::protection_health::begin_flatten();
            let vigilante_quieto =
                rt_handle_for_thread.block_on(esperar_auditoria_en_curso());
            recibo.confirmar("aplanado inmune sin quietud", inmune_quieto);
            recibo.confirmar("vigilante sin quietud", vigilante_quieto);
            // El aplanado se intenta siempre: salir sin intentarlo deja la posicion abierta sin
            // proceso que la vigile. Un cierre que coincida con el del inmune no invierte (reduceOnly,
            // o positionSide en hedge). Sin quietud no acredita: el recibo ya lleva su error.
            let registro_final = oms_session.snapshot_token().executor().registry();
            let aplanadas_antes = registro_final.resumen_ejecuciones().aplanadas;
            let mut pasadas_aplanado = 0;
            let conteos = recibo
                .registrar(
                    "aplanado verificado",
                    rt_handle_for_thread.block_on(quantum_engine::host_oms::completar_aplanado(
                        || { pasadas_aplanado += 1; oms_session.aplanar_y_confirmar_apagado(&engine_real.arena) },
                    )),
                )
                .filter(|_| inmune_quieto && vigilante_quieto);
            if let Some((canceladas, cerradas)) = conteos {
                telemetry_server::telemetry_log!(
                    "[SHUTDOWN] Flatten-all confirmado: {} posiciones cerradas, {} cancelaciones.",
                    cerradas, canceladas
                );
            }

            let plazo = std::time::Duration::from_millis(
                quantum_engine::host_oms::PLAZO_CIERRE_DIARIO_MS,
            );
            let inicio_retiro_pico_v5 = freno_cartera.as_ref().map(|_| std::time::Instant::now());
            if let Some(mut pico) = recibo.registrar(
                "retirar productor del pico",
                pico_apagado_rx.recv_timeout(plazo),
            ) {
                let confirmacion_pico = if let Some((cartera, inicio)) =
                    freno_cartera.as_ref().zip(inicio_retiro_pico_v5)
                {
                    let restante = plazo.saturating_sub(inicio.elapsed());
                    let confirmacion = cartera.paso_final_con_plazo(
                        &puente_cuenta, &engine_real.arena, &buzon_espacio_pico,
                        &flujos_externos, &mut pico, restante,
                    ).map_err(str::to_owned).and_then(|paso| {
                        informar_pico_v5_creado(&paso);
                        match paso.freno.error_de_marca.as_ref() {
                            Some(error) => Err(error.clone()),
                            None => cartera::confirmar_pico_cartera(&mut pico, &paso),
                        }
                    });
                    recibo.registrar("confirmar pico o marca", confirmacion)
                } else {
                    let paso = quantum_engine::host_oms::paso_del_freno_del_inmune(
                        &puente_cuenta,
                        &engine_real.arena,
                        &buzon_espacio_pico,
                        &flujos_externos,
                        &mut pico,
                        aplicar_arranque_pico,
                    );
                    if let Some(error) = paso.error_de_marca {
                        let _ = recibo.registrar::<(), _>("escribir pico o marca", Err(error));
                        None
                    } else {
                        recibo.registrar("confirmar pico o marca", pico.confirmar_pico_al_apagar(paso.pico))
                    }
                };
                if confirmacion_pico == Some(false) {
                    telemetry_server::telemetry_log!("[SHUTDOWN] Sin pico valido en la corrida, no se guardo.");
                }
            }
            if privada {
                let meta = conteos.map(|(_, n)| aplanadas_antes.saturating_add(n));
                // La última pasada no cuenta lo cerrado por una anterior cuya verificación falló.
                let meta = meta.filter(|_| pasadas_aplanado == 1);
                let resumen_final = resumen_al_apagar(&registro_final, meta, plazo);
                telemetry_server::telemetry_log!("{resumen_final}");
            }
            let _ = recibo.registrar("guardar envolvente Kelly", persist_kelly_envelope(&risk_envelope, &cierres));
            recibo.confirmar("drenar diario de posicion", drenar_diario_de_posicion());
            recibo.confirmar("drenar traumas", metacortex_engine::immune_system::drenar_traumas());
            recibo.confirmar(
                "drenar diario de fills",
                execution_engine::trade_accounting::drenar_diario_de_fills(),
            );
            recibo.confirmar(
                "drenar fuente de fills",
                execution_engine::fuente_fills::drenar(execution_engine::fuente_fills::TOPE_DRENE),
            );

            drop(tx_estado);
            if let Ok(escritor) = escritor_estado {
                recibo.confirmar("juntar escritor de estado", escritor.join().is_ok());
            }
            if let Some(mapa) = recibo.registrar(
                "publicar embudo",
                volcar_embudo_json(&EMBUDO_HOST, std::path::Path::new(EMBUDO_DEMO_DIR)),
            ) {
                telemetry_server::telemetry_log!(
                    "[EMBUDO-HOST] {}/{} publicado: {:?}",
                    EMBUDO_DEMO_DIR, EMBUDO_DEMO_ARCHIVO, mapa
                );
            }
            telemetry_server::telemetry_log!("{}", CONTADORES_DEMO.render_registry());

            recibo.finalizar_parte_local(
                conteos.is_some(),
                guarda_diaria.as_deref(),
                plazo,
                guardar_estado.then_some(|| {
                    escribir_estado_aprendido(&ruta_estado, &engine_real.estado_aprendido())
                }),
            );
            if let Some(linea) = linea_recibo_apagado(&recibo, conteos, epoch_ms_host()) {
                if guardar_estado {
                    telemetry_server::telemetry_log!(
                        "[SHUTDOWN] Estado persistido. Cierre limpio completo."
                    );
                } else {
                    telemetry_server::telemetry_log!(
                        "[SHUTDOWN] Cierre limpio completo: estado bloqueado de origen, no se guardo."
                    );
                }
                telemetry_server::telemetry_log!("{linea}");
            } else {
                telemetry_server::telemetry_log!("[SHUTDOWN] Cierre sin confirmar: {:?}", recibo.errores());
            }
            if let Some(canal) = &enlace_control_f1 {
                let token = oms_session.snapshot_token();
                // Llega hasta la marca de la base, que es la del último cambio de saldo antes de
                // arrancar: la consulta normal sólo mira unas horas atrás.
                let desde = epoch_ms_host().saturating_sub(48 * 3_600_000);
                rt_handle_for_thread.block_on(canal.ingresos_al_apagar(
                    &puente_cuenta,
                    token.generation(),
                    || token.executor().fetch_income_paged(&[], desde, 10),
                ));
                if !rt_handle_for_thread.block_on(canal.finalizar()) {
                    telemetry_server::telemetry_log!("[CARTERA] F1 cierre sin confirmacion del escritor");
                }
            }
            if let Some(c) = cinta { c.cerrar(); }
            // El último envío perdido también invalida, aunque no llegue otro evento.
            if let Ok(hilo) = hilo_parejo {
                if hilo.join().ok() != Some(ordinal_parejo) {
                    publicar_control(&engine_real.arena.registry, DictamenControl::SinDato);
                }
            }
            telemetry_server::macros::vaciar_telemetria();
            std::process::exit(recibo.codigo());
        }
        }
    }).unwrap();

    telemetry_server::telemetry_log!(
        "🔗 [WS] lectores lanzados para {} símbolos: conectan cuando el consumidor esté listo",
        symbols.len()
    );

    // I-1b (Línea I): un lector por categoría sobre la misma cola. El público
    // (libro y trades) sigue anclado a su núcleo con prioridad crítica; el de
    // mercado (velas y liquidaciones, ~4 mensajes/s por símbolo) no compite
    // por ese núcleo. Antes, un único lector con la URL heredada: en
    // producción las velas y las liquidaciones no llegaban.
    let lector_publico = LectorWs {
        nombre: "publico",
        url: Arc::clone(&ws_url),
        anuncia_reconexion: true,
        marca_stall: true,
        control_f1: None,
    };
    let lector_mercado = LectorWs {
        nombre: "mercado",
        url: ws_url_mercado,
        anuncia_reconexion: false,
        marca_stall: false,
        control_f1: mercado_control_f1,
    };
    {
        let tx_events = tx_events.clone();
        let rx_events_dropper = rx_events_dropper.clone();
        let estado_cola = Arc::clone(&estado_cola);
        let consumidor_listo_rx = consumidor_listo_rx.clone();
        let lanzado = std::thread::Builder::new()
            .name("ws-reader".to_string())
            .spawn(move || {
                if let Some(core_ids) = core_affinity::get_core_ids() {
                    if core_ids.len() > 2 {
                        core_affinity::set_for_current(core_ids[2]);
                        telemetry_server::telemetry_log!(
                            "🔒 [CPU PINNING] WS Reader pinned to CPU Core {}",
                            core_ids[2].id
                        );
                    }
                }
                os_guardian::set_current_thread_time_critical();
                esperar_consumidor(&consumidor_listo_rx);
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt.block_on(bucle_lector_ws(
                        lector_publico,
                        tx_events,
                        rx_events_dropper,
                        estado_cola,
                        Some(rx_ws_control),
                    )),
                    Err(e) => {
                        telemetry_server::telemetry_log!(
                            "❌ [WS:publico] runtime no disponible: {}; feed de decisión caído",
                            e
                        );
                        quantum_arena::feed_health::stall();
                    }
                }
            });
        if let Err(e) = lanzado {
            telemetry_server::telemetry_log!("❌ [WS:publico] no se pudo lanzar el lector: {}. Sin feed no se opera: salida ordenada.", e);
            telemetry_server::macros::vaciar_telemetria();
            std::process::exit(1);
        }
    }
    {
        let lanzado = std::thread::Builder::new()
            .name("ws-reader-mercado".to_string())
            .spawn(move || {
                esperar_consumidor(&consumidor_listo_rx);
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt.block_on(bucle_lector_ws(
                        lector_mercado,
                        tx_events,
                        rx_events_dropper,
                        estado_cola,
                        None,
                    )),
                    Err(e) => telemetry_server::telemetry_log!(
                    "❌ [WS:mercado] runtime no disponible: {}; sin velas ni liquidaciones en vivo",
                    e
                ),
                }
            });
        if let Err(e) = lanzado {
            telemetry_server::telemetry_log!(
                "❌ [WS:mercado] no se pudo lanzar el lector: {}; sin velas ni liquidaciones en vivo",
                e
            );
        }
    }

    let _ = unified_handle.join();

    Ok(())
}

/// I-6 (Línea I): bloquea hasta que el consumidor suelte su emisor, es
/// decir, hasta que esté listo para drenar la cola o su hilo haya terminado.
/// Nadie envía por ese canal, así que `recv` sólo vuelve con `Err` al
/// soltarse el emisor.
fn esperar_consumidor(listo: &crossbeam_channel::Receiver<()>) {
    while listo.recv().is_ok() {}
}

/// I-1b (Línea I): un lector WS del feed (una categoría de streams).
struct LectorWs {
    /// `publico` o `mercado`, para los avisos.
    nombre: &'static str,
    url: Arc<arc_swap::ArcSwap<String>>,
    /// Sólo el público anuncia sus reconexiones: el reinicio que provoca el
    /// centinela (motores y guardia de secuencia D-610) depende del libro.
    anuncia_reconexion: bool,
    /// Sólo el público marca el feed como caído: el inmune y el interlock de
    /// entradas vigilan el feed de decisión.
    marca_stall: bool,
    control_f1: Option<(
        Arc<cartera_f1_control::Canal>,
        Arc<std::sync::Mutex<execution_engine::colateral_index::CatalogoColateral>>,
    )>,
}

/// Espera una orden de reconexión del canal de control. Sin canal, o con el
/// canal cerrado (nadie puede pedir ya una reconexión), no se completa nunca:
/// un canal cerrado no debe forzar reconexiones en bucle.
async fn esperar_control(rx: &mut Option<tokio::sync::mpsc::Receiver<()>>) {
    if let Some(r) = rx.as_mut() {
        if r.recv().await.is_some() {
            return;
        }
        *rx = None;
    }
    std::future::pending::<()>().await
}

/// Bucle de un lector WS: conecta, encola cada mensaje en la cola contada y
/// reconecta con espera exponencial acotada.
async fn bucle_lector_ws(
    cfg: LectorWs,
    tx_events: crossbeam_channel::Sender<data_ingest::cola_ws::MensajeWs>,
    rx_events_dropper: crossbeam_channel::Receiver<data_ingest::cola_ws::MensajeWs>,
    estado_cola: Arc<data_ingest::cola_ws::EstadoCola>,
    mut rx_ws_control: Option<tokio::sync::mpsc::Receiver<()>>,
) {
    // I-11 (N56): espera creciente entre reconexiones; vuelve a cero con el
    // primer mensaje recibido, no con el handshake.
    let mut espera = execution_engine::reconexion_ws::EsperaReconexion::lector();
    // I-6b (Línea I, rescate GLM-168): la política de espera (watchdog)
    // también gobierna la FASE DE CONEXIÓN — DNS, carrera TCP y handshake
    // TLS —, no sólo la lectura. Antes `TcpStream::connect` y
    // `client_async_tls` no tenían timeout: un handshake TLS colgado (TCP
    // aceptado, servidor mudo) dejaba el feed mudo para siempre SIN
    // disparar el stall, porque el watchdog sólo vigilaba tras conectar.
    // DEMO-A (A9): el venue del lector es el del contexto sellado, no el entorno mutable.
    let is_testnet_cfg = quantum_engine::arranque_entorno::venue_testnet_auxiliar();
    let watchdog_secs: u64 = std::env::var("BINANCE_WS_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if is_testnet_cfg { 30 } else { 15 });
    let to_conexion = std::time::Duration::from_secs(watchdog_secs);
    // CL-50: sólo una reconexión se anuncia; la primera conexión no
    // debe reiniciar los motores recién calentados. I-1b: el lector de
    // mercado no anuncia nunca.
    let mut conexiones = if cfg.anuncia_reconexion {
        data_ingest::cola_ws::ConexionesWs::new()
    } else {
        data_ingest::cola_ws::ConexionesWs::sin_anuncio()
    };
    loop {
        let current_url = cfg.url.load().to_string();
        // LG-28: sin `expect` en el hilo del WS (con panic = "abort" una URL
        // inválida mataba el proceso con posiciones abiertas).
        let url = match url::Url::parse(&current_url) {
            Ok(url) => url,
            Err(e) => {
                telemetry_server::telemetry_log!(
                    "❌ [WS] URL inválida «{}»: {}; reintento",
                    current_url,
                    e
                );
                tokio::time::sleep(std::time::Duration::from_millis(5_000)).await;
                continue;
            }
        };
        // DEMO-A (A9): cada conexion y reconexion valida la URL efectiva contra el feed del
        // contexto sellado: otro host, esquema, puerto o usuario no se conecta (cero conexiones
        // al host indebido, cero frames y cero permisos derivados de ellos).
        if !quantum_engine::arranque_entorno::sellado()
            .is_none_or(|ctx| ctx.url_de_feed_admitida(&current_url))
        {
            telemetry_server::telemetry_log!(
                "🛑 [WS:{}] FEED_BLOQUEADO: la URL de conexión no es el feed canónico del perfil sellado; no se conecta",
                cfg.nombre
            );
            // Misma pausa que la URL invalida de arriba (LG-28).
            tokio::time::sleep(std::time::Duration::from_millis(5_000)).await;
            continue;
        }
        let host = url
            .host_str()
            .unwrap_or("stream.binancefuture.com")
            .to_owned();
        quantum_arena::freno_binance::esperar(&host).await;
        let port = url.port_or_known_default().unwrap_or(443);

        // FASE 8: Happy Eyeballs TCP Parallel Connection
        // Resolve IPs dynamically instead of hardcoding AWS endpoints
        let host_port = format!("{}:{}", host, port);
        // I-6b: DNS acotado por la misma política de espera (timeout =
        // vec vacío → sigue la ruta de IPs por ENV/fallback, como un fallo
        // de resolución).
        let mut resolved_addrs =
            match tokio::time::timeout(to_conexion, tokio::net::lookup_host(&host_port)).await {
                Ok(Ok(addrs)) => addrs.collect::<Vec<std::net::SocketAddr>>(),
                Ok(Err(e)) => {
                    telemetry_server::telemetry_log!(
                        "⚠️ [WS] DNS Resolution failed for {}: {}",
                        host_port,
                        e
                    );
                    vec![]
                }
                Err(_) => {
                    telemetry_server::telemetry_log!(
                        "⚠️ [WS:{}] DNS sin responder en {}s (I-6b): reintento",
                        cfg.nombre,
                        watchdog_secs
                    );
                    vec![]
                }
            };

        // Allow manual IP injection via ENV to bypass DNS if desired
        // DEMO-A (A9): con perfil sellado no hay IPs inyectadas (el contrato rechaza la variable).
        if let Ok(env_ips) = std::env::var("BINANCE_WS_IPS")
            .map_err(|_| ())
            .and_then(|v| {
                if quantum_engine::arranque_entorno::sellado().is_some() {
                    Err(())
                } else {
                    Ok(v)
                }
            })
        {
            for ip_str in env_ips.split(',') {
                if let Ok(addr) = ip_str.trim().parse::<std::net::SocketAddr>() {
                    if !resolved_addrs.contains(&addr) {
                        resolved_addrs.push(addr);
                    }
                }
            }
        }

        if resolved_addrs.is_empty() {
            // Safe fallback in worst case
            if let Ok(fallback) = format!("{}:{}", host, port).parse::<std::net::SocketAddr>() {
                resolved_addrs.push(fallback);
            } else {
                telemetry_server::telemetry_log!(
                    "❌ [WS] No IPs could be resolved or parsed. Retrying..."
                );
                tokio::time::sleep(espera.fallo(None)).await;
                continue;
            }
        }

        telemetry_server::telemetry_log!(
            "🔄 [WS] Parallel TCP Connection Race (Happy Eyeballs) to {} endpoints...",
            resolved_addrs.len()
        );

        let mut tasks = Vec::new();
        for addr in resolved_addrs.iter() {
            tasks.push(Box::pin(tokio::net::TcpStream::connect(*addr)));
        }

        // For TLS SNI, we still pass the original URL with the hostname (e.g. stream.binancefuture.com)
        // but the underlying TCP stream is connected directly to the fastest raw IP.
        // I-6b: timeout de CONEXIÓN — la carrera Happy Eyeballs deja de ser
        // indefinida; un intento que no complete en watchdog_secs se
        // abandona (stall de conexión) y se reintenta.
        let tcp_stream =
            match tokio::time::timeout(to_conexion, futures_util::future::select_ok(tasks)).await {
                Ok(Ok((stream, _))) => stream,
                Ok(Err(e)) => {
                    telemetry_server::telemetry_log!(
                        "❌ [WS] Happy Eyeballs Parallel Connect failed on all IPs: {}",
                        e
                    );
                    tokio::time::sleep(espera.fallo(None)).await;
                    continue;
                }
                Err(_) => {
                    telemetry_server::telemetry_log!(
                        "⚠️ [WS:{}] conexión TCP sin completar en {}s (I-6b): reintento",
                        cfg.nombre,
                        watchdog_secs
                    );
                    tokio::time::sleep(espera.fallo(None)).await;
                    continue;
                }
            };

        // LG-28: el par puede cortar entre el connect y getpeername
        // (WSAENOTCONN); antes el `unwrap` abortaba el proceso.
        let target_addr = match tcp_stream.peer_addr() {
            Ok(addr) => addr,
            Err(e) => {
                telemetry_server::telemetry_log!(
                    "⚠️ [WS] conexión cortada antes de usarla: {}; reconecto",
                    e
                );
                tokio::time::sleep(espera.fallo(None)).await;
                continue;
            }
        };
        telemetry_server::telemetry_log!(
            "✅ [WS] Fast-Lane TCP Connection established to {}...",
            target_addr
        );

        // FASE 22: Conexión directa TCP con Zero-Nagle para latencia nula.
        // I-1b: un fallo se registra (antes `let _ =` lo descartaba).
        if let Err(e) = tcp_stream.set_nodelay(true) {
            telemetry_server::telemetry_log!(
                "⚠️ [WS:{}] TCP_NODELAY no aplicado: {}",
                cfg.nombre,
                e
            );
        }

        // I-6b: timeout de HANDSHAKE — un TLS colgado (TCP aceptado pero
        // servidor mudo) ya no deja el feed mudo sin stall: se abandona el
        // intento tras watchdog_secs y se reintenta.
        match tokio::time::timeout(
            to_conexion,
            tokio_tungstenite::client_async_tls(url, tcp_stream),
        )
        .await
        {
            Err(_) => {
                telemetry_server::telemetry_log!(
                    "⚠️ [WS:{}] handshake TLS sin completar en {}s (I-6b): reintento",
                    cfg.nombre,
                    watchdog_secs
                );
                tokio::time::sleep(espera.fallo(None)).await;
                continue;
            }
            Ok(Err(e)) => {
                // I-11: un 429/418 de Binance al abrir el WS trae Retry-After.
                let pausa = espera.fallo(execution_engine::reconexion_ws::espera_pedida_por_error(
                    &host, &e,
                ));
                telemetry_server::telemetry_log!(
                    "❌ [WS:{}] handshake TLS falló: {}; reintento en {} ms",
                    cfg.nombre,
                    e,
                    pausa.as_millis()
                );
                tokio::time::sleep(pausa).await;
                continue;
            }
            Ok(Ok((ws_stream, _))) => {
                if let Some((canal, catalogo)) = &cfg.control_f1 {
                    canal.mercado(true, catalogo);
                }
                telemetry_server::telemetry_log!(
                    "✅ [WS] WebSocket TLS Connected with TCP_NODELAY. ({})",
                    cfg.nombre
                );
                if conexiones.establecida() {
                    data_ingest::cola_ws::encolar(
                        &tx_events,
                        &rx_events_dropper,
                        data_ingest::cola_ws::MensajeWs::recibido_ahora(
                            data_ingest::cola_ws::CENTINELA_RECONEXION.to_vec(),
                        ),
                        &estado_cola,
                    );
                }
                let (_, mut read) = ws_stream.split();

                // I-6b: watchdog_secs está hoisted al inicio de la función
                // (la misma política gobierna conexión y lectura).

                loop {
                    tokio::select! {
                        msg_opt = tokio::time::timeout(std::time::Duration::from_secs(watchdog_secs), read.next()) => {
                            match msg_opt {
                                Ok(Some(Ok(msg))) => {
                                    // I-11: un Close del servidor no prueba que
                                    // esté sano (acepta y corta).
                                    if !msg.is_close() {
                                        espera.datos_recibidos();
                                    }
                                    // Bounded Drop Oldest, contado (CL-52). I-2a:
                                    // sellado en el instante de recepción.
                                    data_ingest::cola_ws::encolar(
                                        &tx_events,
                                        &rx_events_dropper,
                                        data_ingest::cola_ws::MensajeWs::recibido_ahora(msg.into_data()),
                                        &estado_cola,
                                    );
                                }
                                Ok(Some(Err(e))) => {
                                    telemetry_server::telemetry_log!("⚠️ [WS] Connection Error: {:?}", e);
                                    break;
                                }
                                Ok(None) => {
                                    telemetry_server::telemetry_log!("⚠️ [WS] Stream ended.");
                                    break;
                                }
                                Err(_) => {
                                    telemetry_server::telemetry_log!(
                                        "🚨 [WS] Watchdog Timeout: No data received for {} seconds! Forcing reconnect to prevent Zombie Stream.",
                                        watchdog_secs
                                    );
                                    // X-010: el inmune y el interlock SABEN que el
                                    // feed murió (antes la latencia quedaba
                                    // congelada en el último latido sano).
                                    // I-1b: sólo el lector público vigila el feed de
                                    // decisión; un corte del de mercado reconecta.
                                    if cfg.marca_stall {
                                        quantum_arena::feed_health::stall();
                                    }
                                    break;
                                }
                            }
                        }
                        _ = esperar_control(&mut rx_ws_control) => {
                            telemetry_server::telemetry_log!("🔌 [WS] Control signal received. Dropping connection to reconnect to new URL...");
                            break;
                        }
                    }
                }
                if let Some((canal, catalogo)) = &cfg.control_f1 {
                    canal.mercado(false, catalogo);
                }
                telemetry_server::telemetry_log!("⚠️ [WS] Reconnecting... ({})", cfg.nombre);
            }
        }

        // I-11: tras el corte, la escalera (una conexión que no entregó nada
        // sigue subiendo; una que sí, empieza en el primer escalón).
        let pausa = espera.fallo(None);
        telemetry_server::telemetry_log!(
            "⏳ [WS] Waiting {}ms before next attempt...",
            pausa.as_millis()
        );
        sleep(pausa).await;
    }
}

/// X-040 (REHAB-4): STOP_TRADING.LOCK por RUTA ABSOLUTA. Antes: relativo al
/// CWD — lanzando el motor desde otro directorio, el bloqueo de emergencia
/// del operador era INVISIBLE. Ahora: se busca en CWD y junto al ejecutable.
/// CL-140c: generación de cada ranura abierta de la moneda (`None` si está
/// cerrada o la lectura no es coherente).
fn ranuras_abiertas(
    arena: &quantum_arena::GlobalArena,
    coin_id: usize,
) -> [Option<u64>; audit_engine::trajectory_auditor::RANURAS] {
    match arena.coins.get(coin_id) {
        Some(coin) => coin
            .positions
            .slots()
            .map(|p| p.snapshot().map(|s| s.generation)),
        None => [None; audit_engine::trajectory_auditor::RANURAS],
    }
}

type RanurasControl = [Option<u64>; audit_engine::trajectory_auditor::RANURAS];

struct AntesControl {
    capital: f64,
    costes: Option<[f64; 4]>,
    cierres: usize,
    ranuras: RanurasControl,
}

impl AntesControl {
    fn leer(arena: &quantum_arena::GlobalArena, moneda: usize, ranuras: RanurasControl) -> Self {
        let config = &arena.config;
        Self {
            capital: arena.unified_capital.load(Ordering::Acquire),
            costes: config.fee_rates_for(moneda).map(|(maker, taker)| {
                [
                    maker,
                    taker,
                    config.base_slippage_floor.load(Ordering::Relaxed),
                    config.latency_penalty_ms.load(Ordering::Relaxed),
                ]
            }),
            cierres: arena.coins[moneda]
                .metrics
                .trade_count
                .load(Ordering::Relaxed),
            ranuras,
        }
    }
}

// Sólo lee el cierre emitido y el contador económico. No consume el recibo
// del OMS ni la confirmación que pertenece al centinela contable.
#[derive(Default)]
struct SeguimientoControl {
    anteriores: [RanurasControl; quantum_arena::state::MAX_COINS],
    ocupadas: usize,
}

impl SeguimientoControl {
    fn registrar(
        &mut self,
        motor: &god_engine_core::GodEngineCore,
        moneda: usize,
        evento: u64,
        antes: AntesControl,
        cierre: Option<(bool, f64, f64)>,
    ) -> PasoControl {
        let despues = ranuras_abiertas(&motor.arena, moneda);
        let previas = std::mem::replace(&mut self.anteriores[moneda], despues);
        self.ocupadas -= usize::from(previas.iter().any(Option::is_some));
        self.ocupadas += usize::from(despues.iter().any(Option::is_some));
        let salidas = antes
            .ranuras
            .iter()
            .zip(despues)
            .filter(|(a, d)| a.is_some() && **a != *d)
            .count();
        let n = usize::from(cierre.is_some());
        let total = motor.arena.coins[moneda]
            .metrics
            .trade_count
            .load(Ordering::Relaxed);
        let completo = previas == antes.ranuras
            && salidas == n
            && antes.cierres.checked_add(n) == Some(total)
            && cierre.is_none_or(|(_, neto, cantidad)| {
                neto.is_finite() && cantidad.is_finite() && cantidad > 0.0
            })
            && antes.costes.is_some_and(|[maker, taker, piso, latencia]| {
                motor.reality_fees() == (maker, taker)
                    && motor
                        .arena
                        .config
                        .base_slippage_floor
                        .load(Ordering::Relaxed)
                        == piso
                    && motor
                        .arena
                        .config
                        .latency_penalty_ms
                        .load(Ordering::Relaxed)
                        == latencia
            });
        PasoControl {
            evento,
            capital: antes.capital,
            costes: antes.costes,
            cierre_neto: cierre.map(|(_, neto, _)| neto),
            plana: self.ocupadas == 0,
            completo,
        }
    }
}

fn publicar_control(registro: &omniscient_registry::OmniscientRegistry, dictamen: DictamenControl) {
    let (diferencia, aviso) = match dictamen {
        DictamenControl::SinDato => (f64::NAN, f64::NAN),
        DictamenControl::Medido {
            diferencia, aviso, ..
        } => (diferencia, if aviso { 1.0 } else { 0.0 }),
    };
    registro.set("drift_control_parejo_pct", diferencia);
    registro.set("drift_control_parejo_aviso", aviso);
    telemetry_engine::telemetry!("[CONTROL-PAREJO] {:?}", dictamen);
}

// El árbol 0 del bosque participa en la cosecha. Para no cambiarla, fijamos
// aquí su genoma de arranque, con arena y aprendizaje propios, sin ejecutor.
fn medir_control(
    entrada: crossbeam_channel::Receiver<EventoControl>,
    registro: Arc<omniscient_registry::OmniscientRegistry>,
    genoma: quantum_arena::SuperGenotype,
    capital: f64,
    velas_iniciales: Vec<Vec<[f64; 5]>>,
) -> u64 {
    let arena = Arc::new(quantum_arena::GlobalArena::from_genome(capital, &genoma));
    genoma.apply_to_arena(&arena);
    let mut motor = god_engine_core::GodEngineCore::new_auxiliar(arena);
    motor.reality.mode = god_engine_core::reality_physics::EngineMode::HyperRealistic;
    for (rasgos, velas) in motor.feature_engines.iter_mut().zip(velas_iniciales) {
        for [o, h, l, c, v] in velas {
            if c > 0.0 {
                rasgos.process_kline(o, h, l, c, v);
            }
        }
    }
    let auditor = DriftAuditor::default();
    let mut seguimiento = SeguimientoControl::default();
    let mut ventana = VentanaControl::default();
    let mut ultimo = 0_u64;
    let mut sin_dato = false;
    for e in entrada {
        let m = e.mercado;
        let i = m.coin_id;
        if ultimo.checked_add(1) != Some(e.bot.evento) {
            motor.reset_engines();
        }
        ultimo = e.bot.evento;
        let config = &motor.arena.config;
        if ventana.disponible() && e.bot.capital.is_finite() && e.bot.capital > 0.0 {
            motor
                .arena
                .unified_capital
                .store(e.bot.capital, Ordering::Relaxed);
            config.base_capital.store(e.bot.capital, Ordering::Relaxed);
        }
        let misma_moneda = e.generacion_simbolos == quantum_arena::symbol_registry::generacion();
        let costes = e.bot.costes_validos();
        let control = if let Some(tasas) = costes.filter(|_| misma_moneda) {
            e.preparar(&motor.arena, tasas);
            if e.profundidad && !e.operacion {
                motor.arena.update_l2_depth(i, m.bid_qty, m.ask_qty);
            }
            let antes = AntesControl::leer(&motor.arena, i, ranuras_abiertas(&motor.arena, i));
            let emisiones = e.procesar(&mut motor);
            let mut paso = seguimiento.registrar(&motor, i, ultimo, antes, emisiones.closed_order);
            paso.completo &= e.generacion_simbolos == quantum_arena::symbol_registry::generacion();
            paso
        } else {
            PasoControl {
                evento: ultimo,
                completo: false,
                plana: seguimiento.ocupadas == 0,
                capital: motor.arena.unified_capital.load(Ordering::Acquire),
                costes: None,
                cierre_neto: None,
            }
        };
        let estaba_disponible = ventana.disponible();
        if let Some(dictamen) = ventana.observar(&auditor, e.bot, control) {
            // Un fallo persistente de las tarifas, en plano, no genera un log por tick.
            if !sin_dato || !estaba_disponible || dictamen != DictamenControl::SinDato {
                publicar_control(&registro, dictamen);
            }
            sin_dato = dictamen == DictamenControl::SinDato;
        } else if estaba_disponible && !ventana.disponible() {
            sin_dato = false;
        }
    }
    if !ventana.disponible() && !sin_dato {
        publicar_control(&registro, DictamenControl::SinDato);
    }
    ultimo
}

fn operator_lock_exists() -> bool {
    // CORR-B2 (T1): la misma regla, en `host_oms::candado_del_operador` (probada funcionalmente).
    let exe = std::env::current_exe().ok();
    quantum_engine::host_oms::candado_del_operador(
        std::path::Path::new(""),
        exe.as_deref().and_then(std::path::Path::parent),
    )
}

fn hay_candado_operador() -> bool {
    operator_lock_exists()
}

fn intentar_rearme_final_latencia(
    shutdown: &std::sync::atomic::AtomicBool,
    hay_candado: impl FnOnce() -> bool,
    oms_lista: impl FnOnce() -> bool,
    rearmar: impl FnOnce() -> bool,
) -> Option<bool> {
    if !shutdown.load(Ordering::SeqCst) && !hay_candado() && oms_lista() {
        Some(rearmar())
    } else {
        None
    }
}

/// Edad del ultimo dato cuando no llegan eventos. Un sello futuro no acredita una edad.
fn edad_feed_silencioso(
    ahora_srv: Option<i64>,
    referencia_srv: i64,
    ahora_mono: u64,
    ultima_recepcion_mono: Option<u64>,
) -> Option<u64> {
    ahora_srv
        .filter(|_| referencia_srv > 0)
        .and_then(|ahora| u64::try_from(ahora.saturating_sub(referencia_srv)).ok())
        .or_else(|| ultima_recepcion_mono.and_then(|recibido| ahora_mono.checked_sub(recibido)))
}

/// KILL1-b: evalua si el ciclo actual del feed publico es sano para contar hacia el rearme
/// (nuevas muestras publicas, sin stall ni atraso, con `red+reloj` y edad bajo umbral).
fn ciclo_latencia_sano_para_rearme(
    arena: &quantum_arena::GlobalArena,
    lat_thresh: u64,
    eventos_publicos_previos: &mut u64,
    latencia_publica: Option<&Mutex<Option<MuestraPublicaLatencia>>>,
    proyectar_ahora_srv: impl FnOnce() -> Option<i64>,
) -> bool {
    let eventos_publicos = arena.ws_eventos_publicos.load(Ordering::Acquire);
    let feed_avanza = eventos_publicos != *eventos_publicos_previos;
    *eventos_publicos_previos = eventos_publicos;
    let ultimo_evento_ms = arena.last_ws_event_time_ms.load(Ordering::Acquire);
    if !feed_avanza || ultimo_evento_ms <= 0 {
        return false;
    }
    let red = arena.last_ws_red_reloj_ms.load(Ordering::Relaxed);
    let espera_local = arena.last_ws_espera_local_ms.load(Ordering::Relaxed);
    let stall_activo = quantum_arena::feed_health::is_stalled();
    if let Some(publica) = latencia_publica {
        let muestra = *publica.lock().unwrap_or_else(|e| e.into_inner());
        let edad_acotada = muestra
            .filter(|muestra| muestra.secuencia == eventos_publicos)
            .and_then(|muestra| {
                let actual = SINCRONIZADOR_NTP.evidencia_proyeccion()?;
                muestra.edad_vigente(actual, Instant::now())
            });
        if data_ingest::edad_feed::ciclo_strikes_acotado(
            edad_acotada,
            lat_thresh,
            stall_activo,
            false,
        ) != data_ingest::edad_feed::CicloStrikes::Reinicia
        {
            return false;
        }
    }
    let ciclo = data_ingest::edad_feed::ciclo_strikes_con_edad_actual(
        red,
        espera_local,
        lat_thresh,
        stall_activo,
        false,
        None,
    );
    let Some(ahora_srv) = proyectar_ahora_srv() else {
        return false;
    };
    ciclo == data_ingest::edad_feed::CicloStrikes::Reinicia
        && u64::try_from(ahora_srv.saturating_sub(ultimo_evento_ms))
            .is_ok_and(|edad_viva_ms| edad_viva_ms <= lat_thresh)
        && arena.last_ws_event_time_ms.load(Ordering::Acquire) > 0
}

/// KILL1-b: comprueba durante el latch por latencia si aparecio candado del operador,
/// insolvencia, drawdown o pico ilegible. Devuelve `true` si aparecio otra causa.
fn otra_causa_sobrevenida_en_latch(
    puente: &execution_engine::puente_cuenta::PuenteCuenta,
    arena: &quantum_arena::GlobalArena,
    buzon: &std::sync::Mutex<Option<risk_engine::drawdown::RutasPico>>,
    flujos: &std::sync::Mutex<risk_engine::drawdown::FlujosExternos>,
    pico: &mut quantum_engine::host_oms::PicoDelInmune,
    cartera: Option<(&FrenoCartera, &mut RearmePicoInmune)>,
    ejecutores: (
        &Arc<execution_engine::executor::OrderExecutor>,
        &arc_swap::ArcSwap<execution_engine::executor::OrderExecutor>,
    ),
) -> bool {
    let (ejecutor, vigente) = ejecutores;
    let paso = if let Some((cartera, _)) = cartera.as_ref() {
        let paso = cartera.paso(
            puente,
            arena,
            buzon,
            flujos,
            pico,
            aplicar_arranque_pico_cartera,
        );
        informar_pico_v5_creado(&paso);
        paso.freno
    } else {
        quantum_engine::host_oms::paso_del_freno_del_inmune(
            puente,
            arena,
            buzon,
            flujos,
            pico,
            aplicar_arranque_pico,
        )
    };
    let freno = risk_engine::drawdown::freno_duro(arena, paso.pico, paso.cap);
    let insolvent = paso.cap <= 0.0;
    let dd_breach = freno.echado();
    if insolvent || dd_breach {
        let ambito = paso.ambito;
        let comprometido = puente.con_equity_del_freno(|_| {
            // En F2, la foto no acredita el aviso para un ejecutor relevado.
            if cartera.is_some() && !Arc::ptr_eq(ejecutor, &vigente.load_full()) {
                return None;
            }
            execution_engine::aplanado_inmune::marcar_causa_del_disparo(
                arena, false, insolvent, dd_breach, false,
            );
            execution_engine::aplanado_inmune::comprometer_disparo(
                arena,
                || Arc::clone(ejecutor),
                Some(ambito),
            )
        });
        if let Some((_, rearme)) = cartera {
            rearme.acreditar_capital_sobrevenido(
                comprometido.is_some() && (insolvent || freno.por_capital()),
                &paso.ruta_del_pico,
            );
        }
        return true;
    }
    pico.pico_ilegible
        || hay_candado_operador()
        || execution_engine::aplanado_inmune::hay_otra_causa_activa(arena, ejecutor)
}

/// X-016: tau legible para telemetría (ms → s/min/h/d legible).
fn format_tau(tau_ms: f64) -> String {
    if tau_ms <= 0.0 {
        "-".to_string()
    } else if tau_ms < 1000.0 {
        format!("{}ms", tau_ms as u64)
    } else if tau_ms < 60_000.0 {
        format!("{:.0}s", tau_ms / 1000.0)
    } else if tau_ms < 3_600_000.0 {
        format!("{:.0}min", tau_ms / 60_000.0)
    } else if tau_ms < 86_400_000.0 {
        format!("{:.1}h", tau_ms / 3_600_000.0)
    } else {
        format!("{:.1}d", tau_ms / 86_400_000.0)
    }
}

fn registrar_breaker_ingreso(
    orch: &mut god_engine_core::orchestrator::PhaseOrchestrator,
    cierres: u64,
    bruto: f64,
    fees: f64,
) -> bool {
    // SIGNO-COMISION: la logica vive en host_oms (probada sin red con el agregado de cuenta).
    quantum_engine::host_oms::breaker_de_ingreso(orch, cierres, bruto, fees)
}

fn persistir_evidencia_demo_en_modo(
    is_demo_mode: bool,
    ruta: &std::path::Path,
    cierres: u64,
    bruto: f64,
    fees: f64,
    wins: u64,
) -> Result<bool, String> {
    // CAPITAL-UNICO V4M (F8): la logica vive en host_oms (la misma que publica con testigo de era).
    quantum_engine::host_oms::persistir_evidencia_demo_en_modo(
        is_demo_mode,
        ruta,
        cierres,
        bruto,
        fees,
        wins,
    )
}

// ---------------------------------------------------------------------------
// CARTERA-3a (F1 sombra): líneas `[CARTERA]` de visibilidad. Funciones puras
// (sin I/O) para que el formato se pruebe sin red ni cuenta.
// (E) 1 (diseno_cartera.txt:264-270): el escritor del log recorta cada línea
// alrededor de ~482 B, así que cada línea `[CARTERA]` se mantiene < 260 B.
// ---------------------------------------------------------------------------

/// Número acotado para las líneas `[CARTERA]`: `N/D` si no es finito (nunca
/// un 0 inventado); notación fija hasta 1e15 (<= ~25 B) y científica fuera de
/// ese rango para que un f64 de ancho máximo no reviente el tope de línea.
fn cartera_num(v: f64) -> String {
    if !v.is_finite() {
        return "N/D".to_string();
    }
    let a = v.abs();
    if a != 0.0 && (a < 1e-6 || a >= 1e15) {
        return format!("{v:.6e}");
    }
    let s = format!("{v:.8}");
    let t = s.trim_end_matches('0').trim_end_matches('.');
    match t {
        "" | "-" | "-0" => "0".to_string(),
        _ => t.to_string(),
    }
}

/// `Option<f64>` -> `cartera_num` o `N/D`.
fn cartera_opt(v: Option<f64>) -> String {
    match v {
        Some(x) => cartera_num(x),
        None => "N/D".to_string(),
    }
}

/// Activo con actividad para las líneas de arranque: saldo o upnl distinto
/// de cero (misma regla de (E) 2 para elegir las líneas por activo).
fn cartera_activo_con_actividad(a: &execution_engine::puente_cuenta::ActivoCarteraObs) -> bool {
    a.saldo != 0.0 || a.upnl != 0.0
}

/// Agregados USDT-eq de la observación de cartera para las líneas `[CARTERA]`:
/// `usdt` (valor del activo USDT), `otros` (resto de elegibles), `upnl`
/// (suma de upnl por precio efectivo) y `sin_precio` (activos con actividad
/// sin `valor_usdt`).
fn cartera_agregados(
    obs: &execution_engine::puente_cuenta::ObservacionCartera,
) -> (f64, f64, f64, usize) {
    let mut usdt = 0.0;
    let mut otros = 0.0;
    let mut upnl = 0.0;
    let mut sin_precio = 0usize;
    for a in &obs.activos {
        if cartera_activo_con_actividad(a) && a.valor_usdt.is_none() {
            sin_precio += 1;
        }
        match a.valor_usdt {
            Some(v) if v.is_finite() => {
                if a.activo == "USDT" {
                    usdt += v;
                } else {
                    otros += v;
                }
            }
            _ => {}
        }
        if let (Some(px), true) = (a.precio_efectivo, a.upnl.is_finite()) {
            if let Some(u) = px.is_finite().then_some(a.upnl * px) {
                upnl += u;
            }
        }
    }
    (usdt, otros, upnl, sin_precio)
}

/// Divergencia relativa (%) entre `eq` y `srv` (`totalMarginBalance`): valor
/// absoluto sobre `|srv|`; `None` si falta alguno o `srv == 0` (nunca 0
/// inventado).
fn cartera_div_srv_pct(eq: Option<f64>, srv: Option<f64>) -> Option<f64> {
    match (eq, srv) {
        (Some(e), Some(s)) if e.is_finite() && s.is_finite() && s != 0.0 => {
            Some((e - s).abs() / s.abs() * 100.0)
        }
        _ => None,
    }
}

/// Líneas `[CARTERA]` de arranque (E) 2: cabecera + una por activo con
/// actividad + cierre con cuadre contra el servidor. Cada una < 260 B.
fn lineas_cartera_arranque(
    cuenta: Option<&execution_engine::execution_evidence::CuentaCartera>,
    obs: Option<&execution_engine::puente_cuenta::ObservacionCartera>,
    catalogo: &execution_engine::colateral_index::CatalogoColateral,
) -> Vec<String> {
    let modo = match cuenta.and_then(|c| c.multi_assets_margin) {
        Some(true) => "multi",
        _ => "single",
    };
    let estado = match obs {
        Some(o) if o.completa => "COMPLETA",
        _ => "INCOMPLETA",
    };
    let ahora = std::time::Instant::now();
    let activos: Vec<&execution_engine::puente_cuenta::ActivoCarteraObs> = obs
        .map(|o| {
            o.activos
                .iter()
                .filter(|a| cartera_activo_con_actividad(a))
                .collect()
        })
        .unwrap_or_default();
    let elegibles = activos.iter().filter(|a| a.valor_usdt.is_some()).count();
    let equity_total = obs.and_then(|o| o.equity);
    let mut lineas = Vec::with_capacity(activos.len() + 2);
    lineas.push(format!(
        "[CARTERA] arranque modo={modo} estado={estado} mando=USDT_F1 activos_act={} elegibles={}",
        activos.len(),
        elegibles
    ));
    for a in &activos {
        let fila = catalogo.fila_activo(&a.activo);
        let estado_precio = match fila {
            None => "SIN_PRECIO",
            Some(f) if !catalogo.es_fresca(f, ahora) => "CADUCADO",
            Some(_) => "OK",
        };
        let descuento_pct = fila.map(|f| f.bid_buffer * 100.0);
        let upnl_usdt = match (a.upnl.is_finite(), a.precio_efectivo) {
            (true, Some(px)) if px.is_finite() => Some(a.upnl * px),
            _ => None,
        };
        let peso_pct = match (a.valor_usdt, equity_total) {
            (Some(v), Some(e)) if v.is_finite() && e.is_finite() && e != 0.0 => Some(v / e * 100.0),
            _ => None,
        };
        lineas.push(format!(
            "[CARTERA] activo={} saldo={} precio_usdt={} descuento_pct={} valor_usdt={} upnl_usdt={} peso_pct={} colateral={} estado_precio={}",
            a.activo,
            cartera_num(a.saldo),
            cartera_opt(a.precio_efectivo),
            cartera_opt(descuento_pct),
            cartera_opt(a.valor_usdt),
            cartera_opt(upnl_usdt),
            cartera_opt(peso_pct),
            if a.valor_usdt.is_some() { "si" } else { "no" },
            estado_precio,
        ));
    }
    let (usdt, otros_elegibles, upnl, no_elegibles) =
        obs.map(cartera_agregados)
            .unwrap_or((f64::NAN, f64::NAN, f64::NAN, 0));
    let (equity, saldo, srv_margin) = match (obs, cuenta) {
        (Some(o), Some(c)) => (
            cartera_opt(o.equity),
            cartera_opt(o.saldo_cartera),
            cartera_opt(c.total_margin_balance),
        ),
        (Some(o), None) => (
            cartera_opt(o.equity),
            cartera_opt(o.saldo_cartera),
            "N/D".to_string(),
        ),
        _ => (
            "N/D".to_string(),
            "N/D".to_string(),
            cartera_opt(cuenta.and_then(|c| c.total_margin_balance)),
        ),
    };
    lineas.push(format!(
        "[CARTERA] total equity={} saldo={} usdt={} otros_elegibles={} no_elegibles={} upnl={} srv_margin={} div_srv_pct={}",
        equity,
        saldo,
        cartera_num(usdt),
        cartera_num(otros_elegibles),
        no_elegibles,
        cartera_num(upnl),
        srv_margin,
        cartera_opt(cartera_div_srv_pct(
            obs.and_then(|o| o.equity),
            cuenta.and_then(|c| c.total_margin_balance),
        )),
    ));
    lineas
}

/// Línea hermana `[CARTERA] 60 s` (E) 4: misma cadencia que `[EMBUDO]` y
/// `[CAPITAL] veto del puente, 60 s`. `mando=USDT_F1` en F1; los valores
/// ausentes salen `N/D` (nunca 0 inventado). En F1 `div_ws_rest` es N/D: la
/// cartera aún no tiene una segunda fuente WS que comparar.
fn linea_cartera_60s(
    obs: Option<&execution_engine::puente_cuenta::ObservacionCartera>,
    srv_margin: Option<f64>,
) -> String {
    let estado = match obs {
        Some(o) if o.completa => "COMPLETA",
        _ => "INCOMPLETA",
    };
    let (eq, saldo, libre, usdt, otros, upnl, trading, reval, flujo) = match obs {
        Some(o) => {
            let (u, ot, up, _) = cartera_agregados(o);
            (
                cartera_opt(o.equity),
                cartera_opt(o.saldo_cartera),
                cartera_opt(o.margen_libre_cartera),
                cartera_num(u),
                cartera_num(ot),
                cartera_num(up),
                cartera_num(o.pnl_trading_acum),
                cartera_num(o.reval_colateral_acum),
                cartera_num(o.flujo_externo_acum),
            )
        }
        None => (
            "N/D".to_string(),
            "N/D".to_string(),
            "N/D".to_string(),
            "N/D".to_string(),
            "N/D".to_string(),
            "N/D".to_string(),
            "N/D".to_string(),
            "N/D".to_string(),
            "N/D".to_string(),
        ),
    };
    let div_srv = cartera_opt(cartera_div_srv_pct(obs.and_then(|o| o.equity), srv_margin));
    format!(
        "[CARTERA] 60 s · mando=USDT_F1 estado={estado} · eq={eq} saldo={saldo} libre={libre} usdt={usdt} otros={otros} upnl={upnl} · trading={trading} reval={reval} flujo={flujo} · div_ws_rest=N/D div_srv={div_srv}"
    )
}

/// CARTERA-3b (F1 sombra): emite `DEMO_TEL event=CARTERA_UPDATE` con la
/// observación de cartera vigente. Función de enlace (sin lógica nueva): los
/// campos salen de `ObservacionCartera` + catálogo + ticket del puente; lo que
/// falta viaja `N/D`. `fuente` la declara el llamador (REST en arranque y
/// resincronización aceptada, WS en el pulso periódico de 60 s).
fn emitir_cartera_update_tel(
    puente: &execution_engine::puente_cuenta::PuenteCuenta,
    obs: Option<&execution_engine::puente_cuenta::ObservacionCartera>,
    catalogo: &execution_engine::colateral_index::CatalogoColateral,
    srv_margin: Option<f64>,
    fuente: &'static str,
) {
    emitir_cartera_update_con_metadatos(obs, srv_margin, fuente, || {
        (
            puente.ticket(),
            catalogo.filas().map(|f| f.marca_exchange_ms).max(),
        )
    });
}

type FotoCarteraTel = (
    Option<execution_engine::puente_cuenta::ObservacionCartera>,
    execution_engine::puente_cuenta::Ticket,
    Option<u64>,
);

fn capturar_cartera_tel(
    puente: &execution_engine::puente_cuenta::PuenteCuenta,
    catalogo: &std::sync::Mutex<execution_engine::colateral_index::CatalogoColateral>,
) -> Option<FotoCarteraTel> {
    let catalogo = catalogo.try_lock().ok()?;
    let (obs, ticket) = puente.observacion_cartera_para_telemetria(&catalogo)?;
    let marca_idx_ms = catalogo.filas().map(|f| f.marca_exchange_ms).max();
    Some((obs, ticket, marca_idx_ms))
}

fn emitir_cartera_update_capturada(
    obs: Option<&execution_engine::puente_cuenta::ObservacionCartera>,
    ticket: execution_engine::puente_cuenta::Ticket,
    marca_idx_ms: Option<u64>,
    srv_margin: Option<f64>,
    fuente: &'static str,
) {
    emitir_cartera_update_con_metadatos(obs, srv_margin, fuente, || (ticket, marca_idx_ms));
}

fn emitir_cartera_update_con_metadatos(
    obs: Option<&execution_engine::puente_cuenta::ObservacionCartera>,
    srv_margin: Option<f64>,
    fuente: &'static str,
    metadatos: impl FnOnce() -> (execution_engine::puente_cuenta::Ticket, Option<u64>),
) {
    use execution_engine::puente_cuenta::ObservacionCartera;
    let vacio = ObservacionCartera {
        equity: None,
        completa: false,
        techo: None,
        activos: Vec::new(),
        pnl_trading_acum: f64::NAN,
        reval_colateral_acum: f64::NAN,
        flujo_externo_acum: f64::NAN,
        residuo_acum: None,
        t0_ms: None,
        saldo_cartera: None,
        margen_libre_cartera: None,
    };
    let o = obs.unwrap_or(&vacio);
    let (usdt, otros, upnl, _) = cartera_agregados(o);
    let (ticket, marca_idx_ms) = metadatos();
    let marca_ms = o.activos.iter().filter_map(|a| a.marca_ms).max();
    let cu = quantum_engine::demo_tel::CarteraUpdate {
        ts_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64,
        equity_cartera: o.equity.filter(|v| v.is_finite()),
        saldo_cartera: o.saldo_cartera.filter(|v| v.is_finite()),
        wallet_usdt: obs.map(|_| usdt).filter(|v| v.is_finite()),
        otros_usdt: obs.map(|_| otros).filter(|v| v.is_finite()),
        total_upnl: obs.map(|_| upnl).filter(|v| v.is_finite()),
        pnl_trading_acum: o.pnl_trading_acum,
        reval_colateral_acum: o.reval_colateral_acum,
        flujo_externo_acum: o.flujo_externo_acum,
        completa: obs.map(|x| x.completa).unwrap_or(false),
        fuente,
        era: Some(ticket.era()),
        socket: Some(ticket.socket()),
        marca_ms,
        marca_idx_ms,
        div_srv_pct: cartera_div_srv_pct(o.equity, srv_margin),
    };
    quantum_engine::demo_tel::emitir_cartera_update(&cu);
}

/// Publica un solo turno diario con la evidencia del paso del freno.
fn publicar_diario_del_inmune(
    mut productor_diario_imm: Option<quantum_engine::host_oms::ProductorDiario>,
    cap: f64,
    peak_capital: f64,
    global_max_drawdown: f64,
    cartera: Option<(bool, bool)>,
    historico: impl FnOnce(
        Option<quantum_engine::host_oms::ProductorDiario>,
    ) -> Option<quantum_engine::host_oms::ProductorDiario>,
) -> Option<quantum_engine::host_oms::ProductorDiario> {
    if let Some((completa, respaldo_rest)) = cartera {
        use risk_engine::perdida_diaria::FuenteEquityDiaria;
        let fuente = if completa {
            FuenteEquityDiaria::Completa
        } else if respaldo_rest {
            FuenteEquityDiaria::RespaldoRest
        } else {
            FuenteEquityDiaria::Defensiva
        };
        let _ = quantum_engine::host_oms::paso_diario_cartera_del_inmune(
            &mut productor_diario_imm,
            cap,
            peak_capital,
            global_max_drawdown,
            fuente,
        );
        return productor_diario_imm;
    }
    historico(productor_diario_imm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quantum_arena::temporal_spectrum::{TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS};
    use std::sync::atomic::Ordering;

    #[test]
    fn f2_apagado_suma_la_salida_y_ambas_comisiones_una_vez() {
        // Aísla los diarios del streamer y captura las líneas emitidas de verdad.
        const MARCA: &str = "F2_PRUEBA_APAGADO_AISLADA";
        if std::env::var_os(MARCA).is_none() {
            let dir = std::env::temp_dir().join(format!(
                "f2-flujo-{}-{}",
                std::process::id(),
                epoch_ms_host()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let hijo = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--nocapture",
                    "--test-threads=1",
                    "f2_apagado_suma_la_salida_y_ambas_comisiones_una_vez",
                ])
                .env(MARCA, "1")
                .env("TGM_DATA_DIR", &dir)
                .current_dir(&dir)
                .output()
                .unwrap();
            assert!(
                hijo.status.success(),
                "{}",
                String::from_utf8_lossy(&hijo.stderr)
            );
            let log = String::from_utf8(hijo.stdout).unwrap();
            assert_eq!(log.matches("event=TRADE_FEE ").count(), 4, "{log}");
            assert_eq!(log.matches("alcance=SALIDA").count(), 1, "{log}");
            assert_eq!(log.matches("event=TRADE_CLOSE ").count(), 1, "{log}");
            assert!(
                log.contains("gross_pnl=0.061724 reason=FLATTEN origen=REAL"),
                "{log}"
            );
            return;
        }
        use execution_engine::{client::BinanceClient, user_data_stream::UserDataStreamer};
        let registro = Arc::new(execution_engine::OrderRegistry::new());
        let flujo =
            UserDataStreamer::new(BinanceClient::new(String::new(), true), registro.clone());
        let entrada = "cS_prueba_f2";
        registro.register_intent(entrada, "VETUSDT", "SELL", "SHORT", "LIMIT", 1187.0, 1);
        let enviar =
            |cliente: &str, id: u64, cantidad: u64, acumulada: u64, cargo: &str, activo: &str| {
                let venta = cliente == entrada;
                let evento = serde_json::json!({"e":"ORDER_TRADE_UPDATE","E":id,"o":{
                    "s":"VETUSDT","c":cliente,"ps":"SHORT","q":"1187","x":"TRADE",
                    "i":if venta { 41 } else { 42 }, "t":id, "T":id,
                    "o":if venta { "LIMIT" } else { "MARKET" },
                    "S":if venta { "SELL" } else { "BUY" },
                    "X":if acumulada == 1187 { "FILLED" } else { "PARTIALLY_FILLED" },
                    "l":cantidad.to_string(), "z":acumulada.to_string(),
                    "L":if venta { "0.004311" } else { "0.004259" }, "n":cargo,"N":activo
                }});
                flujo.dispatch(evento.to_string().as_bytes());
            };
        enviar(entrada, 1, 3, 3, "0", "BNB");
        enviar(entrada, 2, 1162, 1165, "0.00200375", "USDT");
        enviar(entrada, 3, 22, 1187, "0.00003793", "USDT");
        let antes = registro.resumen_ejecuciones().aplanadas;
        let salida = "0000000000007000a000000000000001";
        registro.vincular_aplanado(
            salida,
            &execution_engine::PositionRiskEntry {
                symbol: "VETUSDT".into(),
                position_side: "SHORT".into(),
                position_amt: -1187.0,
                entry_price: 0.004311,
                ..Default::default()
            },
            Some(0),
        );
        let sin_fill = resumen_al_apagar(&registro, Some(antes + 1), Duration::ZERO);
        assert!(sin_fill.contains("Gross PnL: N/D"), "{sin_fill}");
        // Cargo de salida sintético. El registro histórico no permite conocerlo.
        for _ in 0..2 {
            enviar(salida, 4, 1187, 1187, "0.00200000", "USDT");
        }
        let linea = resumen_al_apagar(&registro, Some(antes + 1), Duration::ZERO);
        assert!(linea.contains("Gross PnL: 0.06172400"), "{linea}");
        assert!(linea.contains("Fees: 0.00404168"), "{linea}");
        assert!(linea.contains("Net PnL: 0.05768232"), "{linea}");
        assert_eq!(registro.resumen_ejecuciones().aplanadas, 1);
        // Si una pasada anterior pudo cerrar otra posición, el total conocido sólo es parcial.
        let parcial = resumen_al_apagar(&registro, None, Duration::ZERO);
        assert!(parcial.contains("Net PnL: N/D") && parcial.contains("Fees: N/D"));
        enviar(
            "0000000000007000a000000000000002",
            5,
            1187,
            1187,
            "0.001",
            "USDT",
        );
        assert_eq!(
            resumen_al_apagar(&registro, Some(antes + 1), Duration::ZERO),
            linea
        );
    }

    #[test]
    fn f2_otro_directorio_recupera_el_corte_valido_y_conserva_el_bloqueo() {
        use quantum_engine::host_oms::GuardaDiariaHost;
        const CORTE: u64 = 1_798_329_600_000;
        let temporal =
            std::env::temp_dir().join(format!("f2-dia-{}-{}", std::process::id(), epoch_ms_host()));
        let comun = temporal.join("comun");
        let abrir = |carpeta: &str| {
            let ruta = ruta_diaria_f2(7, &temporal.join(carpeta), &comun).unwrap();
            GuardaDiariaHost::recuperar_cartera(7, ruta, || CORTE + 5)
        };
        let primera = abrir("a");
        primera.publicar_evidencia(vec![(0.0, 0.0)]);
        primera
            .observar_en(CORTE - 1, 101.0, 101.0, 0.10)
            .1
            .unwrap();
        primera
            .observar_en(CORTE + 1, 100.99, 101.0, 0.10)
            .1
            .unwrap();
        primera
            .cerrar_limpio(std::time::Duration::from_secs(3))
            .unwrap();
        let segunda = abrir("b");
        assert_eq!(segunda.estado().unwrap().e0, 101.0);
        segunda.observar_en(CORTE + 2, 50.0, 101.0, 0.10).1.unwrap();
        segunda
            .cerrar_limpio(std::time::Duration::from_secs(3))
            .unwrap();
        let tercera = abrir("c");
        assert!(tercera.estado().unwrap().bloqueado);
        let sin_historial = GuardaDiariaHost::recuperar_cartera(
            8,
            ruta_diaria_f2(8, &temporal.join("d"), &comun).unwrap(),
            || CORTE + 5,
        );
        sin_historial.observar(150.0, 150.0, 0.10).1.unwrap();
        assert!(sin_historial.estado().is_none());
        let otra = temporal.join("anterior");
        let ruta = ruta_diaria_f2(7, &otra, Path::new("data")).unwrap();
        std::fs::create_dir_all(ruta.parent().unwrap()).unwrap();
        std::fs::write(ruta.with_extension("tmp"), "sin sellar").unwrap();
        assert!(ruta_diaria_f2(7, &otra, &comun).is_err());
        assert_eq!(ruta_diaria_f2(7, &otra, &otra).unwrap(), ruta);
        assert_eq!(
            ruta_diaria_f2(7, &otra, &temporal.join("nueva")).unwrap(),
            ruta
        );
    }

    #[test]
    fn capital_del_lote_respeta_margen_y_fase() {
        let genoma = quantum_arena::SuperGenotype::new_baseline(0.0002, 0.0005);
        let arena = quantum_arena::GlobalArena::from_genome_in_own_stack(100.0, &genoma);
        assert!(arena.coins[0].positions.slot_0.open_with_horizon(
            true,
            100.0,
            1.0,
            10.0,
            1_000,
            101.0,
            99.0,
            quantum_arena::position::PositionHorizon::Continuous
        ));
        assert!(arena
            .coins
            .last()
            .unwrap()
            .positions
            .slot_2
            .open_with_horizon(
                false,
                100.0,
                1.0,
                20.0,
                1_000,
                99.0,
                101.0,
                quantum_arena::position::PositionHorizon::Continuous
            ));
        assert_eq!(capital_para_entradas(&arena, FaseCartera::F1), 70.0);
        assert_eq!(capital_para_entradas(&arena, FaseCartera::F2), 100.0);
        arena.unified_capital.store(25.0, Ordering::Relaxed);
        assert_eq!(capital_para_entradas(&arena, FaseCartera::F1), 0.0);
        assert_eq!(capital_para_entradas(&arena, FaseCartera::F2), 25.0);
    }

    fn trato(
        simbolo: &str,
        id: u64,
        precio: f64,
        recibido: Instant,
    ) -> data_ingest::cola_ws::MensajeWs {
        let datos = format!(
            r#"{{"e":"trade","E":2000,"T":2000,"s":"{simbolo}","t":{id},"p":"{precio}","q":"1","m":false}}"#
        ).into_bytes();
        data_ingest::cola_ws::MensajeWs { datos, recibido }
    }

    /// El caso que debe fallar: el control parejo no sabe que la meta espera en el libro, la cierra él, y la deriva que sale es
    /// entre dos cosas distintas.
    #[test]
    fn la_meta_paciente_espera_pero_el_stop_sigue_cerrando() {
        let _universo = universe_guard();
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into()]);
        let genoma = quantum_arena::SuperGenotype::new_baseline(0.0002, 0.0005);
        for (paciente, precio, cierra) in [
            (false, 101.1, true),
            (true, 101.1, false),
            (true, 98.5, true),
        ] {
            let arena = quantum_arena::GlobalArena::from_genome_in_own_stack(100.0, &genoma);
            let mut motor = god_engine_core::GodEngineCore::new_auxiliar(arena.clone());
            let posicion = &arena.coins[0].positions.slot_2;
            assert!(posicion.open_with_horizon(
                true,
                100.0,
                1.0,
                10.0,
                1000,
                101.0,
                99.0,
                quantum_arena::position::PositionHorizon::Continuous
            ));
            posicion.exchange_confirmed.store(true, Ordering::Relaxed);
            arena.used_margin.store(10.0, Ordering::Relaxed);
            let evento = EventoControl {
                bot: PasoControl {
                    evento: 1,
                    completo: true,
                    plana: false,
                    capital: 100.0,
                    costes: None,
                    cierre_neto: None,
                },
                mercado: quantum_arena::TickEvent {
                    coin_id: 0,
                    timestamp: 1001,
                    bid_price: precio - 0.01,
                    ask_price: precio + 0.01,
                    bid_qty: 1.0,
                    ask_qty: 1.0,
                },
                generacion_simbolos: 0,
                edad_macro_ms: 0.0,
                latencia_ws_ms: 0,
                financiacion: 0.0,
                origen_financiacion_ms: 0,
                precio,
                cantidad: 1.0,
                desequilibrio: 0.0,
                divergencia_micro: 0.0,
                rasgos: [0.0; 54],
                operacion: true,
                vela_cerrada: false,
                profundidad: false,
                turno_entrada: god_engine_core::TurnoEntrada::PANICO,
                comprador_pasivo: false,
                paciente,
            };
            let salida = evento.procesar(&mut motor);
            assert_eq!(salida.closed_order.is_some(), cierra);
            assert_eq!(posicion.is_open(), !cierra);
        }
    }

    // Sin guardar el siguiente mensaje se pierde el 42. Sin procesar el 41 se pierde el cierre.
    #[test]
    fn rafaga_solo_decide_con_el_ultimo_y_conserva_el_stop_intermedio() {
        use data_ingest::cola_ws::{encolar, EstadoCola};
        let _universo = universe_guard();
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into()]);
        let genoma = quantum_arena::SuperGenotype::new_baseline(0.0002, 0.0005);
        let arena = quantum_arena::GlobalArena::from_genome_in_own_stack(100.0, &genoma);
        let mut motor = god_engine_core::GodEngineCore::new_auxiliar(Arc::clone(&arena));
        motor.reality.mode = god_engine_core::reality_physics::EngineMode::HyperRealistic;
        assert!(arena.coins[0].positions.slot_2.open_with_horizon(
            true,
            100.0,
            1.0,
            10.0,
            1_000,
            101.0,
            99.0,
            quantum_arena::position::PositionHorizon::Continuous
        ));
        arena.used_margin.store(10.0, Ordering::Relaxed);

        let (emisor, receptor) = crossbeam_channel::bounded(2);
        let cola = EstadoCola::new();
        let recibido = Instant::now();
        for (id, precio) in [(41, 98.50), (42, 100.00)] {
            assert!(encolar(
                &emisor,
                &receptor,
                trato("BTCUSDT", id, precio, recibido),
                &cola
            ));
        }
        drop(emisor);
        let mut receptor = parsers::Rafagas::nueva(receptor, &cola);
        let mut cierres = Vec::new();
        let mut decisiones = Vec::new();
        while let Ok(mut mensaje) = receptor.recv() {
            let texto = std::str::from_utf8_mut(&mut mensaje.datos).unwrap();
            let (ms, _, precio, cantidad, pasivo, simbolo, id) =
                parsers::parse_binance_trade_con_id(texto).unwrap();
            assert_eq!(simbolo, "BTCUSDT");
            let admitidos =
                |b: &god_engine_core::embudo_vivo::BloqueosEntrada| b.ticks - b.bloqueados();
            let antes = admitidos(&motor.diag_embudo.bloqueos);
            let turno = receptor.turno(Some(simbolo), false, recibido);
            let salida = motor.process_event_multi(
                0, true, false, false, precio, cantidad, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ms as u64,
                turno, &[0.0; 54], pasivo,
            );
            assert_eq!(arena.coins[0].current_price.load(Ordering::Relaxed), precio);
            if id == 41 {
                assert!(salida.entries.is_empty());
                assert_eq!(motor.diag_embudo.bloqueos.ticks, 0);
            }
            if salida.closed_order.is_some() {
                cierres.push(id);
            }
            if admitidos(&motor.diag_embudo.bloqueos) > antes {
                decisiones.push(id);
            }
        }
        assert_eq!(cola.descartados(), 0);
        assert_eq!(cierres, [41], "el rebote no puede ocultar el stop");
        assert_eq!(motor.diag_embudo.bloqueos.bloqueados(), 0);
        assert_eq!(motor.diag_embudo.panico_host, 0);
        assert_eq!(
            decisiones,
            [42],
            "solo el último trade debe evaluar entradas"
        );
    }

    #[test]
    fn rafaga_mezclada_decide_con_el_ultimo_de_cada_simbolo() {
        // Quitar la comparación del símbolo confunde el último de ETH con el de BTC.
        let _universo = universe_guard();
        let nombres = ["BTCUSDT", "ETHUSDT", "SOLUSDT"];
        quantum_arena::symbols::update_dynamic_universe(nombres.map(String::from).to_vec());
        let genoma = quantum_arena::SuperGenotype::new_baseline(0.0002, 0.0005);
        let arena = quantum_arena::GlobalArena::from_genome_in_own_stack(100.0, &genoma);
        let mut motor = god_engine_core::GodEngineCore::new_auxiliar(Arc::clone(&arena));
        let (tx, rx) = crossbeam_channel::bounded(8);
        let ahora = Instant::now();
        let mezcla = [0, 1, 2, 1, 0, 2, 0];
        for (k, i) in mezcla.into_iter().enumerate() {
            tx.try_send(trato(nombres[i], k as u64, 100.0 + k as f64, ahora))
                .unwrap();
        }
        drop(tx);
        let estado = data_ingest::cola_ws::EstadoCola::new();
        let mut receptor = parsers::Rafagas::nueva(rx, &estado);
        let mut vistos = Vec::new();
        let mut decisiones = Vec::new();
        while let Ok(mut m) = receptor.recv() {
            let texto = std::str::from_utf8_mut(&mut m.datos).unwrap();
            let (ms, _, p, q, pasivo, s, id) = parsers::parse_binance_trade_con_id(texto).unwrap();
            let i = nombres.iter().position(|&nombre| nombre == s).unwrap();
            let antes = motor.diag_embudo.bloqueos.ticks;
            let turno = receptor.turno(Some(s), false, ahora);
            motor.process_event_multi(
                i, true, false, false, p, q, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ms as u64, turno,
                &[0.0; 54], pasivo,
            );
            assert_eq!(arena.coins[i].current_price.load(Ordering::Relaxed), p);
            vistos.push(id);
            if motor.diag_embudo.bloqueos.ticks != antes {
                decisiones.push((i, id));
            }
        }
        assert_eq!(vistos, [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(decisiones, [(1, 3), (2, 5), (0, 6)]);
        assert_eq!(motor.diag_embudo.bloqueos.bloqueados(), 0);
    }

    #[test]
    fn rafaga_inagotable_decide_cada_25_ms_y_cuenta_solo_los_vetos_reales() {
        // Sin el vencimiento no hay ninguna consulta. La cola siempre conserva un sucesor.
        let _universo = universe_guard();
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into()]);
        let genoma = quantum_arena::SuperGenotype::new_baseline(0.0002, 0.0005);
        let arena = quantum_arena::GlobalArena::from_genome_in_own_stack(100.0, &genoma);
        let mut motor = god_engine_core::GodEngineCore::new_auxiliar(arena);
        let (tx, rx) = crossbeam_channel::bounded(3);
        let estado = data_ingest::cola_ws::EstadoCola::new();
        let mut receptor = parsers::Rafagas::nueva(rx, &estado);
        let inicio = Instant::now();
        tx.try_send(trato("BTCUSDT", 0, 100.0, inicio)).unwrap();
        tx.try_send(trato("BTCUSDT", 1, 100.0, inicio)).unwrap();
        let mut consultas = Vec::new();
        for ms in 0..=51 {
            let mut m = receptor.recv().unwrap();
            tx.try_send(trato("BTCUSDT", ms + 2, 100.0, inicio))
                .unwrap();
            let texto = std::str::from_utf8_mut(&mut m.datos).unwrap();
            let (_, _, p, q, pasivo, s, id) = parsers::parse_binance_trade_con_id(texto).unwrap();
            assert_eq!(id, ms);
            let antes = motor.diag_embudo.bloqueos.ticks;
            let turno = receptor.turno(Some(s), ms >= 50, inicio + Duration::from_millis(ms));
            motor.process_event_multi(
                0,
                true,
                false,
                false,
                p,
                q,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                2_000 + ms,
                turno,
                &[0.0; 54],
                pasivo,
            );
            if motor.diag_embudo.bloqueos.ticks != antes {
                consultas.push(ms);
            }
        }
        assert_eq!(consultas, [25, 50]);
        assert_eq!(motor.diag_embudo.bloqueos.bloqueados(), 1);
        assert_eq!(motor.diag_embudo.panico_host, 1);
    }

    #[test]
    fn rafaga_no_cruza_reconexion_ni_confunde_libro_o_trato_corrupto() {
        use data_ingest::cola_ws::{MensajeWs, CENTINELA_RECONEXION};
        use god_engine_core::TurnoEntrada;
        let ahora = Instant::now();
        let (tx, rx) = crossbeam_channel::bounded(5);
        tx.try_send(trato("BTCUSDT", 1, 100.0, ahora)).unwrap();
        tx.try_send(MensajeWs::recibido_ahora(
            br#"{"e":"depthUpdate","s":"BTCUSDT"}"#.to_vec(),
        ))
        .unwrap();
        tx.try_send(trato("BTCUSDT", 2, -1.0, ahora)).unwrap();
        tx.try_send(MensajeWs::recibido_ahora(CENTINELA_RECONEXION.to_vec()))
            .unwrap();
        tx.try_send(trato("BTCUSDT", 3, 101.0, ahora)).unwrap();
        drop(tx);
        let estado = data_ingest::cola_ws::EstadoCola::new();
        let mut receptor = parsers::Rafagas::nueva(rx, &estado);
        assert_eq!(receptor.recv().unwrap().recibido, ahora);
        // Lo que hay detrás es una reconexión: ese precio ya no es el último
        assert_eq!(
            receptor.turno(Some("BTCUSDT"), false, ahora),
            TurnoEntrada::INTERMEDIO
        );
        assert!(receptor
            .recv()
            .unwrap()
            .datos
            .starts_with(br#"{"e":"depthUpdate""#));
        assert_eq!(receptor.recv().unwrap(), trato("BTCUSDT", 2, -1.0, ahora));
        assert!(receptor.recv().unwrap().es_centinela());
        assert_eq!(receptor.recv().unwrap(), trato("BTCUSDT", 3, 101.0, ahora));
        assert_eq!(
            receptor.turno(Some("BTCUSDT"), false, ahora),
            TurnoEntrada::EVALUAR
        );
        assert!(receptor.recv().is_err());
    }

    #[test]
    fn rafaga_no_adelanta_una_reconexion_perdida_por_desborde() {
        use data_ingest::cola_ws::{encolar, EstadoCola, MensajeWs, CENTINELA_RECONEXION};
        use god_engine_core::TurnoEntrada;
        let (tx, rx) = crossbeam_channel::bounded(2);
        let estado = EstadoCola::new();
        let mut receptor = parsers::Rafagas::nueva(rx.clone(), &estado);
        let ahora = Instant::now();
        let btc = |id| trato("BTCUSDT", id, 100.0, ahora);
        for id in 1..=2 {
            assert!(encolar(&tx, &rx, btc(id), &estado));
        }
        assert_eq!(receptor.recv().unwrap(), btc(1));
        assert_eq!(
            receptor.turno(Some("BTCUSDT"), false, ahora),
            TurnoEntrada::INTERMEDIO
        );
        let corte = MensajeWs::recibido_ahora(CENTINELA_RECONEXION.to_vec());
        for m in [corte, btc(3), btc(4)] {
            assert!(encolar(&tx, &rx, m, &estado));
        }
        assert_eq!(estado.descartados(), 1);
        assert_eq!(receptor.recv().unwrap(), btc(2));
        assert_eq!(receptor.marca, (0, false));
        assert_eq!(
            receptor.turno(Some("BTCUSDT"), false, ahora),
            TurnoEntrada::INTERMEDIO
        );
        // Si la cola no se vacía, a los 25 ms se decide igual
        let luego = ahora + Duration::from_millis(25);
        assert_eq!(
            receptor.turno(Some("BTCUSDT"), false, luego),
            TurnoEntrada::EVALUAR
        );
        assert_eq!(receptor.recv().unwrap(), btc(3));
        assert_eq!(receptor.marca, (1, true));
        assert_eq!(receptor.recv().unwrap(), btc(4));
        assert_eq!(receptor.marca, (1, false));
        assert_eq!(
            receptor.turno(Some("BTCUSDT"), false, ahora),
            TurnoEntrada::EVALUAR
        );
    }

    #[test]
    fn control_parejo_dos_nucleos_iguales_cierran_sin_aviso() {
        // La apertura se fija como en close_outcome_contract. El núcleo calcula
        // el precio efectivo, las comisiones y el cierre defensivo en los dos casos.
        fn recorrido() -> (PasoControl, PasoControl) {
            let genoma = quantum_arena::SuperGenotype::new_baseline(0.0002, 0.0005);
            let arena = quantum_arena::GlobalArena::from_genome_in_own_stack(100.0, &genoma);
            let mut motor = god_engine_core::GodEngineCore::new_auxiliar(Arc::clone(&arena));
            motor.reality.mode = god_engine_core::reality_physics::EngineMode::HyperRealistic;
            let mut seguimiento = SeguimientoControl::default();
            let antes = AntesControl::leer(&arena, 0, ranuras_abiertas(&arena, 0));
            assert!(arena.coins[0].positions.slot_2.open_with_horizon(
                true,
                100.0,
                1.0,
                10.0,
                1_000,
                101.0,
                99.0,
                quantum_arena::position::PositionHorizon::Continuous,
            ));
            arena.used_margin.store(10.0, Ordering::Relaxed);
            let apertura = seguimiento.registrar(&motor, 0, 1, antes, None);
            let antes = AntesControl::leer(&arena, 0, ranuras_abiertas(&arena, 0));
            let (_, cierre, _) =
                motor.process_tick_dual(0, 98.5, 98.51, 5.0, 5.0, 2_000, &[0.0; 54], true, false);
            assert!(cierre.is_some());
            (apertura, seguimiento.registrar(&motor, 0, 2, antes, cierre))
        }
        let (inicio_a, fin_a) = recorrido();
        let (inicio_b, fin_b) = recorrido();
        let mut ventana = VentanaControl::default();
        let auditor = DriftAuditor::default();
        assert_eq!(ventana.observar(&auditor, inicio_a, inicio_b), None);
        assert!(matches!(
            ventana.observar(&auditor, fin_a, fin_b),
            Some(DictamenControl::Medido {
                diferencia: 0.0,
                aviso: false,
                ..
            })
        ));
    }

    #[test]
    fn control_parejo_sin_dato_borra_el_aviso_anterior() {
        let registro = omniscient_registry::OmniscientRegistry::new();
        publicar_control(
            &registro,
            DictamenControl::Medido {
                inicio: 1,
                fin: 2,
                cierres: [1, 1],
                bot_pct: 0.02,
                control_pct: 0.06,
                diferencia: 0.04,
                aviso: true,
            },
        );
        assert_eq!(
            registro.get_value_fast("drift_control_parejo_aviso"),
            Some(1.0)
        );
        assert_eq!(
            registro.get_value_fast("drift_control_parejo_pct"),
            Some(0.04)
        );
        publicar_control(&registro, DictamenControl::SinDato);
        for clave in ["drift_control_parejo_aviso", "drift_control_parejo_pct"] {
            assert!(registro.get_value_fast(clave).is_some_and(f64::is_nan));
        }
    }

    #[test]
    fn control_parejo_mide_cada_evento_y_no_alimenta_el_veto() {
        let fuente = include_str!("god_engine.rs").replace('\r', "");
        let produccion = fuente.split_once("#[cfg(test)]\nmod tests {").unwrap().0;
        let evento = produccion
            .split_once("let emissions = engine_real.process_event_multi(")
            .unwrap()
            .1;
        let antes_del_muestreo = evento.split_once("if msg_count % 10 == 0").unwrap().0;
        assert!(antes_del_muestreo.contains("tx_parejo.try_send(evento)"));
        assert_eq!(produccion.matches("drift_recovery.observe_at(").count(), 1);
        let contabilidad = produccion
            .split_once("let audit = drift_auditor.centinela_contable(real_pnl_pct);")
            .unwrap()
            .1;
        let hasta_el_veto = contabilidad
            .split_once("engine_real.set_drift_entry_veto(")
            .unwrap()
            .0;
        assert!(hasta_el_veto.contains("drift_recovery.observe_at(&audit, ts_now);"));
        assert!(!hasta_el_veto.contains("control"));
        assert!(!produccion.contains("control_realized_pnl_pct()"));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn control_parejo_presupuesto_de_memoria_fija() {
        use std::mem::size_of;
        assert_eq!(size_of::<RanurasControl>(), 48);
        assert_eq!(
            size_of::<SeguimientoControl>(),
            48 * quantum_arena::state::MAX_COINS + 8
        );
        assert_eq!(size_of::<VentanaControl>(), 64);
        assert_eq!(size_of::<EventoControl>(), 640);
    }

    fn ejecucion(
        orden: u64,
        operacion: u64,
        ms: u64,
    ) -> execution_engine::trade_accounting::BracketClose {
        execution_engine::trade_accounting::BracketClose {
            symbol: "XUSDT".into(),
            ts_ms: ms,
            id_orden: orden,
            id_operacion: operacion,
            trigger: "TP",
            ..Default::default()
        }
    }

    #[test]
    fn un_objetivo_paciente_espera_la_misma_orden_y_suma_ambas_comisiones() {
        let mut o = CierresContados::default();
        let mut c = ejecucion(7, 1, 0);
        c.objetivo_paciente = Some("wdTP_GTX_7".into());
        (c.was_long, c.qty, c.entry_price, c.exit_price, c.pnl_gross) =
            (true, 0.5, 100.0, 101.0, 0.5);
        c.activo_comision = "USDT".into();
        c.comision_entrada_usdt = Some(0.0);
        c.comision = Some(0.01);
        assert!(o.apunta(&c, c.checked_numeric_net_pnl().ok(), 0));
        let mut o: CierresContados =
            serde_json::from_value(serde_json::to_value(o).unwrap()).unwrap();
        let tarde = 90 * 60_000;
        assert!(o.acabadas(tarde).is_empty());
        c.ts_ms = tarde;
        c.id_operacion = 2;
        c.orden_llena = true;
        c.comision = Some(0.02);
        assert!(o.apunta(&c, c.checked_numeric_net_pnl().ok(), tarde));
        let [(neto, false)] = o.acabadas(tarde)[..] else {
            panic!("una sola operación")
        };
        assert!((neto - 0.97).abs() < 1e-12);
        assert!(o.acabadas(tarde).is_empty());
    }

    /// El caso que debe fallar: un aviso con la hora de dentro de un año no puede dejar fuera los de hoy.
    #[test]
    fn una_hora_que_falta_o_que_no_ha_llegado_no_deja_fuera_a_nadie() {
        const DIA: u64 = 86_400_000;
        let hoy = 20_000 * DIA;
        let mut o = CierresContados::default();
        assert!(o.apunta(&ejecucion(7, 1, hoy), Some(1.0), hoy));
        assert!(o.apunta(&ejecucion(7, 2, 0), Some(1.0), hoy));
        assert!(o.apunta(&ejecucion(7, 3, hoy + 365 * DIA), Some(1.0), hoy));
        assert!(o.apunta(&ejecucion(7, 4, hoy), Some(1.0), hoy));
        for i in 1..=4 {
            assert!(
                !o.apunta(&ejecucion(7, i, hoy), Some(1.0), hoy),
                "{i} repetida"
            );
        }
    }

    #[test]
    fn un_objetivo_abierto_una_semana_sigue_siendo_una_sola_operacion() {
        const DIA: u64 = 86_400_000;
        let mut o = CierresContados::default();
        let mut c = ejecucion(7, 1, 1);
        c.objetivo_paciente = Some("wdTP_GTX_7".into());
        assert!(o.apunta(&c, Some(2.0), 1));
        assert!(o.acabadas(8 * DIA).is_empty());
        c.id_operacion = 2;
        c.ts_ms = 8 * DIA;
        c.orden_llena = true;
        assert!(o.apunta(&c, Some(-3.0), c.ts_ms));
        assert_eq!(o.acabadas(c.ts_ms), [(-1.0, false)]);
    }

    #[test]
    fn tres_ausencias_separadas_sacan_la_meta_sin_ensenar() {
        let mut o = CierresContados::default();
        let mut c = ejecucion(7, 1, 1);
        c.objetivo_paciente = Some("wdTP_GTX_7".into());
        o.suma(&c, Some(1.0), 1);
        for (ms, falta) in [(1, true), (60_001, false), (90_001, true), (150_001, true)] {
            o.en_curso[0].anotar_consulta(falta, ms);
        }
        let registro = execution_engine::OrderRegistry::new();
        assert!(o.objetivo_ausente(&registro, &mut 0, 210_000).is_none());
        assert!(o.objetivo_ausente(&registro, &mut 0, 210_001).is_some());
        o.en_curso[0].anotar_consulta(true, 210_001);
        assert!(o.acabadas(210_001).is_empty() && o.en_curso.is_empty());
    }

    #[test]
    fn meta_caducada_recupera_solo_el_trato_que_falta() {
        let mut o = CierresContados::default();
        let mut c = ejecucion(7, 1, 1);
        c.objetivo_paciente = Some("wdTP_GTX_7".into());
        c.qty = 0.5;
        c.was_long = true;
        c.entry_price = 100.0;
        c.exit_price = 105.0;
        c.pnl_gross = 2.5;
        c.comision_entrada_usdt = Some(0.05);
        c.comision = Some(0.05);
        c.activo_comision = "USDT".into();
        assert!(o.apunta(&c, c.checked_numeric_net_pnl().ok(), 1));
        let mut o: CierresContados =
            serde_json::from_value(serde_json::to_value(o).unwrap()).unwrap();
        let registro = execution_engine::order_registry::OrderRegistry::new();
        let mut turno = 0;
        assert_eq!(
            o.objetivo_ausente(&registro, &mut turno, 1),
            Some((c.symbol.clone(), "wdTP_GTX_7".into(), 7))
        );
        registro.apply_ack(
            &execution_engine::OrderAck {
                client_order_id: "wdTP_GTX_7".into(),
                symbol: c.symbol.clone(),
                order_id: 7,
                executed_qty: 0.75,
                status: "EXPIRED".into(),
                side: "SELL".into(),
                ..Default::default()
            },
            2,
        );
        o.revisar_objetivos(&registro);
        assert!(o.objetivo_ausente(&registro, &mut turno, 2).is_some());
        assert!(o.acabadas(8 * 86_400_000).is_empty()); // Aún falta un trozo.
        assert!(o.admitir(&ejecucion(8, 9, 10 * 86_400_000)));
        let orden = registro.get("wdTP_GTX_7").unwrap();
        assert!(o.faltantes(&orden, "[]").is_none());
        let t = r#"{"symbol":"XUSDT","orderId":7,"id":2,"time":3,"side":"SELL","qty":"0.25","price":"105","commission":"0.025","commissionAsset":"USDT"}"#;
        let cuerpo = format!("[{{\"symbol\":\"XUSDT\",\"orderId\":7,\"id\":1}},{t},{t}]");
        let faltan = o.faltantes(&orden, &cuerpo).unwrap();
        assert_eq!(faltan.len(), 1);
        let c = &faltan[0];
        assert_eq!((c.id_operacion, c.qty, c.pnl_gross), (2, 0.25, 1.25));
        assert!(o.apunta(c, c.checked_numeric_net_pnl().ok(), 3));
        assert!(!o.apunta(c, Some(1.2), 4));
        o.revisar_objetivos(&registro);
        let [(neto, false)] = o.acabadas(4)[..] else {
            panic!()
        };
        assert!((neto - 3.6).abs() < 1e-12);
    }

    #[tokio::test(start_paused = true)]
    async fn una_entrada_que_no_se_ve_se_vuelve_a_mirar_en_medio_minuto() {
        let antes = quantum_arena::protection_health::terminal_events_seen();
        vuelve_a_mirar();
        tokio::time::sleep(std::time::Duration::from_secs(31)).await;
        assert!(quantum_arena::protection_health::terminal_events_seen() >= antes + 3);
    }

    #[test]
    fn el_arranque_dice_que_mejoras_estan_encendidas() {
        let dice = interruptores(|n| match n {
            "TG_FILTRO_IOC" => Some("1".into()),
            "TG_CONSENSO" => Some("voces".into()),
            "TG_DIRECCION_SEIS" => Some(r"C:\Users\alguien\direccion.json".into()),
            "TG_PAREDES" => Some("p.json".into()),
            "TG_SIGMA_PREVISTA" => Some(String::new()),
            _ => None,
        });
        assert_eq!(
            dice,
            "COBERTURA_VERIFICADA=no STOP_ANTES_DE_LIQUIDAR=no FILTRO_IOC=1 SIGMA_PREVISTA=no CONSENSO=voces \
             OBJETIVO_PACIENTE=no DIRECCION_SEIS=sí CONGELAR_DESCUADRE=no KELLY_PRECIO_REAL=no PUERTA_LIBRO=no \
             PAREDES=sí"
        );
    }

    #[test]
    fn una_orden_llena_en_trozos_es_una_sola_operacion() {
        const MINUTO: u64 = 60_000;
        let mut o = CierresContados::default();
        let mut c = ejecucion(7, 1, 0);
        o.suma(&c, Some(0.3), 0);
        o.suma(&c, Some(-0.1), 0);
        let mut otra = ejecucion(8, 9, 0);
        (otra.trigger, otra.orden_llena) = ("CORE", true);
        o.suma(&otra, Some(-0.5), 1);
        assert_eq!(o.acabadas(1), [(-0.5, true)], "la 7 sigue abierta");
        // Una salida que espera en el libro: el último trozo llega media hora después de un reinicio.
        let guardado = serde_json::to_string(&o).unwrap();
        let mut o: CierresContados = serde_json::from_str(&guardado).unwrap();
        assert!(o.acabadas(30 * MINUTO).is_empty());
        c.orden_llena = true;
        o.suma(&c, Some(-0.5), 30 * MINUTO);
        let [(neto, false)] = o.acabadas(30 * MINUTO)[..] else {
            panic!("tenía que salir una")
        };
        assert!(
            (neto + 0.3).abs() < 1e-12,
            "una pérdida, no dos operaciones"
        );
        // Un resto que no llega cuenta a la hora del último trozo, y una sola vez.
        c.orden_llena = false;
        o.suma(&c, Some(0.1), 100 * MINUTO);
        assert!(o.acabadas(159 * MINUTO).is_empty());
        assert_eq!(o.acabadas(160 * MINUTO), [(0.1, false)]);
        assert!(o.acabadas(999 * MINUTO).is_empty());
        // Sin número de orden, cada trozo va solo.
        let sola = ejecucion(0, 0, 5);
        o.suma(&sola, Some(1.0), 0);
        o.suma(&sola, Some(2.0), 0);
        assert_eq!(o.acabadas(0).len(), 2);
    }

    #[test]
    fn una_orden_con_un_trozo_sin_valorar_no_ensena() {
        for dudosa_primero in [true, false] {
            let mut o = CierresContados::default();
            let mut c = ejecucion(7, 1, 0);
            let netos = if dudosa_primero {
                [None, Some(2.0)]
            } else {
                [Some(2.0), None]
            };
            o.suma(&c, netos[0], 0);
            c.orden_llena = true;
            o.suma(&c, netos[1], 1);
            assert!(o.acabadas(1).is_empty() && o.en_curso.is_empty());
        }
    }

    /// −5, se guarda, se cae el programa, vuelve el mismo −5 sin el cambio de la comisión, y +2 que la llena.
    #[test]
    fn una_ejecucion_ya_valorada_que_vuelve_a_medias_no_ensucia_su_orden() {
        let mut antes = CierresContados::default();
        assert!(antes.apunta(&ejecucion(7, 1, 0), Some(-5.0), 0));
        let guardado = serde_json::to_string(&antes).unwrap();
        let mut tras: CierresContados = serde_json::from_str(&guardado).unwrap();
        assert!(!tras.apunta(&ejecucion(7, 1, 0), None, 10));
        assert!(!tras.apunta(&ejecucion(7, 1, 0), Some(-5.0), 20));
        let mut ultima = ejecucion(7, 2, 30);
        ultima.orden_llena = true;
        assert!(tras.apunta(&ultima, Some(2.0), 30));
        assert_eq!(tras.acabadas(30), [(-3.0, false)]);
        // Una que llega por primera vez sin valorar sí deja su orden fuera.
        assert!(tras.apunta(&ejecucion(8, 3, 40), None, 40));
        ultima.id_orden = 8;
        ultima.id_operacion = 4;
        assert!(tras.apunta(&ultima, Some(2.0), 50));
        assert!(tras.acabadas(50).is_empty());
    }

    #[test]
    fn cien_mil_ejecuciones_en_treinta_dias_conservan_solo_la_ventana() {
        const DIA: u64 = 86_400_000;
        let mut o: CierresContados =
            serde_json::from_str(r#"{"ejecuciones":[["XUSDT",7,100001]]}"#).unwrap();
        assert!(!o.admitir(&ejecucion(7, 100_001, DIA)));
        for i in 1..=100_000 {
            let t = DIA + (i - 1) * 30 * DIA / 100_000;
            assert!(o.admitir(&ejecucion(7, i, t)));
        }
        assert!(o.ejecuciones.is_empty());
        assert_eq!(o.por_dia.len(), 8);
        assert!(o.por_dia.values().map(|v| v.len()).sum::<usize>() <= 26_667);
        let mut o: CierresContados =
            serde_json::from_value(serde_json::to_value(o).unwrap()).unwrap();
        assert!(!o.admitir(&ejecucion(7, 100_000, 30 * DIA)));
        assert!(!o.admitir(&ejecucion(7, 1, DIA))); // Ya podada: tampoco se readmite.
        assert!(o.admitir(&ejecucion(7, 100_002, 23 * DIA))); // Borde inclusivo.
        assert!(!o.admitir(&ejecucion(7, 100_002, 30 * DIA)));
    }

    #[test]
    fn cuentas_dos_rutas_a_un_ms_y_reenvio_a_5001_en_ambos_ordenes() {
        let a = ejecucion(7, 10, 10_000);
        let mut b = ejecucion(8, 11, 10_001);
        b.trigger = "CORE";
        for par in [[&a, &b], [&b, &a]] {
            let mut vistos = CierresContados::default();
            assert!(vistos.admitir(par[0]));
            assert!(vistos.admitir(par[1]));
            let mut copia = ejecucion(7, 10, 15_001);
            copia.trigger = "CORE";
            assert!(!vistos.admitir(&copia));
        }
    }

    #[test]
    fn cuentas_parciales_y_reinicio_conservan_la_clave_completa() {
        let mut vistos = CierresContados::default();
        assert!(vistos.admitir(&ejecucion(7, 10, 1)));
        assert!(vistos.admitir(&ejecucion(7, 11, 1)));
        assert!(vistos.admitir(&ejecucion(8, 10, 1)));
        let mut otro = ejecucion(7, 10, 1);
        otro.symbol = "YUSDT".into();
        assert!(vistos.admitir(&otro));
        let guardado = serde_json::to_value(&vistos).unwrap();
        let mut tras_reinicio: CierresContados = serde_json::from_value(guardado).unwrap();
        assert!(!tras_reinicio.admitir(&ejecucion(7, 10, 50_000)));
    }

    #[test]
    fn parada_duplicada_no_acredita_la_cantidad_nueva() {
        assert!(revisar_parada(0.009, 0.009, Some(0.006)));
        assert!(!revisar_parada(0.009, 0.009, Some(0.009)));
        assert!(revisar_parada(0.006, 0.009, None));
    }

    #[test]
    fn cuentas_solo_sin_identidad_se_usa_la_ventana_inclusiva() {
        let mut vistos = CierresContados::default();
        assert!(vistos.admitir(&ejecucion(7, 0, 10_000)));
        assert!(!vistos.admitir(&ejecucion(0, 12, 15_000)));
        assert!(vistos.admitir(&ejecucion(7, 0, 15_001)));
        assert!(vistos.admitir(&ejecucion(7, 12, 15_001)));
    }
    #[test]
    fn liquidacion_avisa_por_lado_y_se_rearma_tras_el_cierre() {
        let control = ControlLiquidacion::default();
        assert!(control.primer_aviso("BTC", true));
        assert!(!control.primer_aviso("BTC", true));
        assert!(control.primer_aviso("BTC", false));
        control.conservar_abiertas(&[("BTC".to_string(), false)].into_iter().collect());
        assert!(control.primer_aviso("BTC", true));
        assert!(!control.primer_aviso("BTC", false));
    }

    #[test]
    fn liquidacion_ajusta_solo_activada_y_con_lectura_del_lado() {
        let p = execution_engine::PositionRiskEntry {
            symbol: "BTC".into(),
            position_side: "LONG".into(),
            position_amt: 1.0,
            liquidation_price: 91.0,
            precio_marca: 100.0,
            ..Default::default()
        };
        for reponer in [false, true] {
            let control = ControlLiquidacion {
                reponer,
                ..Default::default()
            };
            let mut posicion = PosicionAProteger {
                symbol: "BTC",
                is_long: true,
                qty: 1.0,
                entry_price: 100.0,
                entry_tau_ms: 0,
                riesgo: Some(&p),
                consulta: Instant::now(),
                control: &control,
            };
            assert_eq!(posicion.ajuste_stop(95.0, "CONTRACT_PRICE", 1.0), None);
            // El primer precio es seguro. El reintento, redondeado por el ejecutor, ya no.
            let reintento = execution_engine::executor::OrderExecutor::round_stop_away_from_entry(
                91.9, 1.0, true,
            );
            assert_eq!(
                posicion.ajuste_stop(reintento, "CONTRACT_PRICE", 1.0),
                reponer.then_some(93.0)
            );
            assert_eq!(posicion.stop_inicial(true, 95.0, 1.0), Ok(None));
            assert_eq!(
                posicion.stop_inicial(true, 91.9, 1.0),
                Ok(reponer.then_some(93.0))
            );
            let estrecha = execution_engine::PositionRiskEntry {
                precio_marca: 93.0,
                ..p.clone()
            };
            posicion.riesgo = Some(&estrecha);
            assert_eq!(posicion.stop_inicial(true, 91.9, 1.0).is_err(), reponer);
            posicion.riesgo = Some(&p);
            posicion.is_long = false;
            assert!(posicion.riesgo_del_lado(true).is_none());
            posicion.is_long = true;
            assert!(posicion.riesgo_del_lado(false).is_none());
            posicion.consulta = Instant::now() - std::time::Duration::from_secs(61);
            assert!(posicion.ajuste_stop(90.0, "MARK_PRICE", 1.0).is_none());
        }
    }

    #[test]
    fn horizonte_de_cada_pierna_y_ancla_si_solo_queda_la_opuesta() {
        let posiciones = quantum_arena::PositionManager::default();
        for (i, largo, tau) in [(0, true, 15_000), (1, false, 3_600_000)] {
            let p = posiciones.get_slot(i);
            p.open(largo, 100.0, 1.0, 10.0, 1_000, 105.0, 95.0);
            p.entry_tau_ms.store(tau, Ordering::Relaxed);
        }
        assert_eq!(horizonte_del_lado(&posiciones, true), 15_000);
        assert_eq!(horizonte_del_lado(&posiciones, false), 3_600_000);
        posiciones.get_slot(1).close();
        assert_eq!(horizonte_del_lado(&posiciones, false), 0);
    }

    #[test]
    fn arranque_respaldo_recupera_las_cuatro_exposiciones_diminutas() {
        use execution_engine::{
            execution_evidence::parse_active_positions, reconcile, OrderRegistry,
        };

        let mut filas = serde_json::json!([
            {"symbol":"A","positionSide":"BOTH","positionAmt":"0","entryPrice":"0","leverage":"5"},
            {"symbol":"B","positionSide":"LONG","positionAmt":"0.000000001","entryPrice":"10","leverage":"5"},
            {"symbol":"B","positionSide":"SHORT","positionAmt":"-0.000000001","entryPrice":"10","leverage":"5"},
            {"symbol":"C","positionSide":"BOTH","positionAmt":"0.00000001","entryPrice":"10","leverage":"5"},
            {"symbol":"D","positionSide":"BOTH","positionAmt":"-0.00000001","entryPrice":"10","leverage":"5"}
        ]);
        let esperadas = parse_active_positions(&filas.to_string()).unwrap();
        filas[4].as_object_mut().unwrap().remove("leverage");
        let primera = parse_active_positions(&filas.to_string());
        assert!(primera.is_err());
        let entradas: Vec<execution_engine::PositionRiskEntry> =
            serde_json::from_value(filas).unwrap();
        let informe = reconcile(&entradas, &OrderRegistry::default());
        let recuperadas = posiciones_de_arranque(primera.ok(), &informe.open_positions);
        assert_eq!(recuperadas.len(), 4);
        for (pos, real) in recuperadas.iter().zip(esperadas) {
            assert_eq!(
                (&pos.symbol, pos.qty, pos.is_long),
                (&real.symbol, real.qty, real.is_long)
            );
        }
        assert_eq!(recuperadas[3].leverage, 0.0);
    }

    #[test]
    fn arranque_no_sustituye_una_lectura_plana_valida() {
        let mut informe = execution_engine::ReconciliationReport::default();
        informe
            .open_positions
            .push(execution_engine::PositionRiskEntry {
                position_amt: 1.0,
                ..Default::default()
            });
        assert!(posiciones_de_arranque(Some(Vec::new()), &informe.open_positions).is_empty());
    }

    #[test]
    fn veto_rearme_latencia_con_candado_tardio() {
        use std::cell::Cell;
        use std::sync::atomic::AtomicBool;

        let puente = execution_engine::puente_cuenta::PuenteCuenta::new();
        let shutdown = AtomicBool::new(false);
        // Proyección de la aptitud del mismo resumen OMS para el mismo t_disp.
        let aptitud_del_resumen_oms = Some(true);

        let intentar = |candado_tardio| {
            let candado = Cell::new(false);
            let leer_candado = || candado.get();
            assert!(!leer_candado(), "candado ausente en el control preliminar");
            assert_eq!(aptitud_del_resumen_oms, Some(true));
            // Intercalado después del control preliminar y de la elegibilidad.
            candado.set(candado_tardio);

            let mut lecturas_oms = 0;
            let mut llamadas = 0;
            let resultado = puente.con_equity_del_freno(|_| {
                intentar_rearme_final_latencia(
                    &shutdown,
                    leer_candado,
                    || {
                        lecturas_oms += 1;
                        aptitud_del_resumen_oms.is_some_and(|apto| apto)
                    },
                    || {
                        llamadas += 1;
                        true
                    },
                )
            });
            (resultado, llamadas, lecturas_oms)
        };

        assert_eq!(intentar(false), (Some(true), 1, 1), "ciclo sano");
        assert_eq!(intentar(true), (None, 0, 0), "candado tardío");
    }

    #[test]
    fn veto_rearme_latencia_con_apagado_tardio() {
        use std::sync::atomic::AtomicBool;

        let puente = execution_engine::puente_cuenta::PuenteCuenta::new();
        let shutdown = AtomicBool::new(false);

        assert!(!shutdown.load(Ordering::SeqCst));
        // Intercalado tras el control preliminar y antes del intento final.
        shutdown.store(true, Ordering::SeqCst);

        let mut lecturas_candado = 0;
        let mut lecturas_oms = 0;
        let mut llamadas_rearme = 0;
        let resultado = puente.con_equity_del_freno(|_| {
            intentar_rearme_final_latencia(
                &shutdown,
                || {
                    lecturas_candado += 1;
                    false
                },
                || {
                    lecturas_oms += 1;
                    true
                },
                || {
                    llamadas_rearme += 1;
                    true
                },
            )
        });

        assert_eq!(
            (resultado, lecturas_candado, lecturas_oms, llamadas_rearme),
            (None, 0, 0, 0),
            "apagado tardio"
        );
    }

    #[test]
    fn veto_rearme_latencia_con_resumen_oms_ausente_o_no_apto() {
        use std::cell::Cell;
        use std::sync::atomic::AtomicBool;

        let puente = execution_engine::puente_cuenta::PuenteCuenta::new();
        let shutdown = AtomicBool::new(false);

        for (caso, aptitud_final) in [("resumen ausente", None), ("resumen no apto", Some(false))] {
            // Proyeccion de la aptitud de cada resumen para el mismo t_disp.
            let aptitud_del_resumen_oms = Cell::new(Some(true));
            assert!(aptitud_del_resumen_oms.get().is_some_and(|apto| apto));
            aptitud_del_resumen_oms.set(aptitud_final);

            let mut lecturas_candado = 0;
            let mut lecturas_oms = 0;
            let mut llamadas_rearme = 0;
            let resultado = puente.con_equity_del_freno(|_| {
                intentar_rearme_final_latencia(
                    &shutdown,
                    || {
                        lecturas_candado += 1;
                        false
                    },
                    || {
                        lecturas_oms += 1;
                        aptitud_del_resumen_oms.get().is_some_and(|apto| apto)
                    },
                    || {
                        llamadas_rearme += 1;
                        true
                    },
                )
            });

            assert_eq!(
                (resultado, lecturas_candado, lecturas_oms, llamadas_rearme),
                (None, 1, 1, 0),
                "{caso}"
            );
        }
    }

    #[tokio::test]
    async fn r_rest_f1_loopback_429_fallo_tardio_y_normalizacion() {
        use execution_engine::colateral_index::CatalogoColateral;
        use execution_engine::executor::OrderExecutor;
        use execution_engine::puente_cuenta::PuenteCuenta;
        use execution_engine::resincronizar_cuenta::{
            rescatar_cartera_f1, resincronizar_una_vez_f1_con_ticket, Pausa,
        };
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::sync::oneshot;

        const CUENTA: &str = "/fapi/v2/account";
        const INDICE: &str = "/fapi/v1/assetIndex";
        const FOTO: &str = r#"{"assets":[{"asset":"USDT","walletBalance":"90","updateTime":20},{"asset":"BTC","walletBalance":"0.5","updateTime":20}],"positions":[],"multiAssetsMargin":true}"#;
        const SIN_P: &str = r#"{"assets":[{"asset":"USDT","walletBalance":"90","updateTime":20}]}"#;
        const FX: &str = concat!(
            r#"[{"symbol":"BTCUSD","time":20,"index":"10","bidBuffer":"0","askBuffer":"0","bidRate":"10","askRate":"10"},"#,
            r#"{"symbol":"USDTUSD","time":20,"index":"1","bidBuffer":"0","askBuffer":"0","bidRate":"1","askRate":"1"}]"#,
        );
        const OK: &str = "200 OK";
        let guion = [
            (CUENTA, OK, FOTO),
            (INDICE, "429 Too Many Requests", "{}"),
            (CUENTA, OK, SIN_P),
            (CUENTA, OK, FOTO),
            (INDICE, OK, "[]"),
            (CUENTA, OK, FOTO),
            (INDICE, OK, "[]"),
            (CUENTA, OK, FOTO),
            (INDICE, OK, "[]"),
            (CUENTA, OK, FOTO),
            (INDICE, OK, FX),
        ];
        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", oyente.local_addr().unwrap());
        let servidor = async {
            let mut vistos = Vec::new();
            for (ruta, estado, cuerpo) in guion {
                let (mut conexion, _) = oyente.accept().await.unwrap();
                let mut lector = BufReader::new(&mut conexion);
                let mut linea = String::new();
                lector.read_line(&mut linea).await.unwrap();
                let peticion = linea.split_whitespace().nth(1).unwrap();
                assert!(linea.starts_with("GET "));
                assert_eq!(peticion.split('?').next(), Some(ruta));
                vistos.push(ruta);
                loop {
                    linea.clear();
                    assert_ne!(lector.read_line(&mut linea).await.unwrap(), 0);
                    if linea == "\r\n" {
                        break;
                    }
                }
                let wire = format!(
                    "HTTP/1.1 {estado}\r\nRetry-After: 0\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{cuerpo}",
                    cuerpo.len(),
                );
                conexion.write_all(wire.as_bytes()).await.unwrap();
                conexion.shutdown().await.unwrap();
            }
            vistos
        };
        let prueba = async {
            let executor = OrderExecutor::new(String::new(), "offline-contract".into(), true)
                .con_base_de_prueba(&base);
            let puente = PuenteCuenta::new();
            let sesion = puente.sesion() + 1;
            let (_, era) = puente.relevar_sesion(|| ((), Some(sesion)));
            puente.abrir_socket(era.unwrap()).unwrap();
            let ventana = CatalogoColateral::ventana_frescura_rest();
            let catalogo = std::sync::Mutex::new(CatalogoColateral::con_ventanas(ventana, ventana));
            let mut pausa = Pausa::nueva();
            for segundos in [5, 10, 20, 30] {
                let (ticket, falta_cartera) = puente.plan_rest_f1(sesion, None).unwrap();
                assert!(falta_cartera);
                let (_, evidencia) = resincronizar_una_vez_f1_con_ticket(
                    &puente,
                    ticket,
                    sesion,
                    executor.fetch_account_cartera_con_recepcion(),
                    Pausa::PRIMER_FALLO,
                    |_| {},
                )
                .await
                .unwrap();
                if let Some(evidencia) = evidencia {
                    let sello = evidencia.sello();
                    let (confirmar, resultado) = oneshot::channel();
                    let mut entrega = super::ConfirmacionRestF1 { sello, resultado };
                    assert!(matches!(entrega.revisar(&puente, &mut pausa),
                        super::EstadoEntregaF1::EnCurso(t) if t == sello));
                    assert!(puente.plan_rest_f1(sesion, Some(sello)).is_none());
                    let rescate = rescatar_cartera_f1(
                        &puente,
                        &evidencia,
                        &catalogo,
                        executor.obtener_asset_index(),
                        Pausa::PRIMER_FALLO,
                        || true,
                        |_| panic!("un índice fallido no publica"),
                    )
                    .await;
                    let error = rescate.err().expect("índice fallido");
                    if segundos == Pausa::PRIMER_FALLO.as_secs() {
                        assert!(error.contains("HTTP_429_RATE_LIMITED"), "{error}");
                    } else {
                        assert!(error.contains("índice incompleto"), "{error}");
                    }
                    confirmar.send(Err(())).unwrap();
                    assert!(matches!(
                        entrega.revisar(&puente, &mut pausa),
                        super::EstadoEntregaF1::Reintentar
                    ));
                } else {
                    assert_eq!(
                        segundos, 10,
                        "solo la foto sin P omite la entrega al índice"
                    );
                    pausa.fallo();
                }
                assert_eq!(pausa.actual(), std::time::Duration::from_secs(segundos));
                assert!(pausa.actual() > Pausa::REPOSO);
            }

            let (ticket, _) = puente.plan_rest_f1(sesion, None).unwrap();
            let (_, vieja) = resincronizar_una_vez_f1_con_ticket(
                &puente,
                ticket,
                sesion,
                executor.fetch_account_cartera_con_recepcion(),
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .unwrap();
            let vieja = vieja.unwrap();
            let (confirmar_vieja, resultado_viejo) = oneshot::channel();
            let mut entrega_vieja = super::ConfirmacionRestF1 {
                sello: vieja.sello(),
                resultado: resultado_viejo,
            };
            let (llego_indice, esperando_indice) = oneshot::channel();
            let (abrir_paso, esperar_relevo) = oneshot::channel();
            let consume_vieja = async {
                let rescate = rescatar_cartera_f1(
                    &puente,
                    &vieja,
                    &catalogo,
                    async {
                        let respuesta = executor.obtener_asset_index().await;
                        assert!(respuesta.as_ref().is_ok_and(Vec::is_empty));
                        llego_indice.send(()).unwrap();
                        esperar_relevo.await.unwrap();
                        respuesta
                    },
                    Pausa::PRIMER_FALLO,
                    || true,
                    |_| panic!("un índice antiguo no publica"),
                )
                .await;
                assert!(rescate.is_err());
                confirmar_vieja.send(Err(())).unwrap();
            };
            let cambiar_ticket = async {
                esperando_indice.await.unwrap();
                let nueva_sesion = sesion + 1;
                let (_, era) = puente.relevar_sesion(|| ((), Some(nueva_sesion)));
                puente.abrir_socket(era.unwrap()).unwrap();
                let (ticket, _) = puente
                    .plan_rest_f1(nueva_sesion, Some(vieja.sello()))
                    .unwrap();
                let (_, nueva) = resincronizar_una_vez_f1_con_ticket(
                    &puente,
                    ticket,
                    nueva_sesion,
                    executor.fetch_account_cartera_con_recepcion(),
                    Pausa::PRIMER_FALLO,
                    |_| {},
                )
                .await
                .unwrap();
                abrir_paso.send(()).unwrap();
                nueva.unwrap()
            };
            let ((), nueva) = tokio::join!(consume_vieja, cambiar_ticket);
            assert!(matches!(
                entrega_vieja.revisar(&puente, &mut pausa),
                super::EstadoEntregaF1::Terminada
            ));
            assert_eq!(pausa.actual(), Pausa::MAXIMA);
            let (confirmar, resultado) = oneshot::channel();
            let mut entrega = super::ConfirmacionRestF1 {
                sello: nueva.sello(),
                resultado,
            };
            assert!(matches!(
                entrega.revisar(&puente, &mut pausa),
                super::EstadoEntregaF1::EnCurso(_)
            ));
            let foto = rescatar_cartera_f1(
                &puente,
                &nueva,
                &catalogo,
                executor.obtener_asset_index(),
                Pausa::PRIMER_FALLO,
                || true,
                |_| {},
            )
            .await
            .unwrap();
            assert!(foto.observacion.unwrap().completa);
            confirmar.send(Ok(foto.ticket)).unwrap();
            assert!(matches!(
                entrega.revisar(&puente, &mut pausa),
                super::EstadoEntregaF1::Terminada
            ));
            assert_eq!(pausa.actual(), Pausa::REPOSO);
            assert!(puente.plan_rest_f1(puente.sesion(), None).is_none());
        };
        let (vistos, ()) =
            tokio::time::timeout(Pausa::MAXIMA, async { tokio::join!(servidor, prueba) })
                .await
                .expect("guion HTTP completado");
        assert_eq!(vistos.iter().filter(|ruta| **ruta == CUENTA).count(), 6);
        assert_eq!(vistos.iter().filter(|ruta| **ruta == INDICE).count(), 5);
    }

    #[test]
    fn r_rest_f1_pulso_libre_comparte_sello_y_conserva_la_foto_emitida() {
        use execution_engine::colateral_index::{CatalogoColateral, OrigenPrecio, PrecioColateral};
        use execution_engine::puente_cuenta::{FilaSaldoActivo, LecturaCartera, PuenteCuenta};

        let w = CatalogoColateral::ventana_frescura_rest();
        let tick = std::time::Duration::from_nanos(1);
        let t0 = std::time::Instant::now();
        let t1 = t0 + w;
        let mut catalogo = CatalogoColateral::con_ventanas(w, w);
        let lectura = LecturaCartera {
            activos: vec![(
                "BTC".into(),
                FilaSaldoActivo {
                    wallet_balance: Some(1.0),
                    margin_available: Some(0.5),
                    ..FilaSaldoActivo::default()
                },
            )],
            posiciones: Some(Vec::new()),
        };

        let f1 = PuenteCuenta::new();
        f1.observar_cartera_rest(&lectura);
        let (antes, _) = f1.observacion_cartera_f1_en(&catalogo, t0);
        let antes = antes.expect("foto previa a FX");
        let emitida = linea_cartera_60s(Some(&antes), None);
        assert!(emitida.contains(" libre=N/D "));

        for (simbolo, activo, index) in [("BTCUSD", "BTC", 10.0), ("USDTUSD", "USDT", 1.0)] {
            assert!(catalogo.insertar(PrecioColateral {
                simbolo: simbolo.into(),
                activo: activo.into(),
                index,
                bid_buffer: 0.0,
                ask_buffer: 0.0,
                bid_rate: index,
                ask_rate: index,
                marca_exchange_ms: 1,
                recibido_mono: t1,
                origen: OrigenPrecio::Rest,
            }));
        }

        let f2 = PuenteCuenta::new();
        f2.activar_cartera_v5();
        f2.activar_uso_cartera();
        f2.observar_cartera_rest(&lectura);
        // El reloj anterior del catálogo trata una recepción futura como edad cero.
        let (f2, _) = f2
            .observacion_cartera_para_telemetria(&catalogo)
            .expect("ticket F2");
        let f2 = f2.expect("foto F2");
        assert_eq!(f2.margen_libre_cartera, Some(5.0));
        assert!(linea_cartera_60s(Some(&f2), None).contains(" libre=5 "));

        for (sello, libre, valor_btc, campo) in [
            (t0, None, None, " libre=N/D "),
            (t1 - tick, None, None, " libre=N/D "),
            (t1, Some(5.0), Some(10.0), " libre=5 "),
            (t1 + w, Some(5.0), Some(10.0), " libre=5 "),
            (t1 + w + tick, None, None, " libre=N/D "),
        ] {
            let (foto, _) = f1.observacion_cartera_f1_en(&catalogo, sello);
            let foto = foto.expect("BTC presente");
            assert_eq!(foto.margen_libre_cartera, libre);
            assert_eq!(foto.activos[0].valor_usdt, valor_btc);
            assert_eq!(foto.completa, valor_btc.is_some());
            assert!(linea_cartera_60s(Some(&foto), None).contains(campo));
        }
        assert_eq!(antes.margen_libre_cartera, None);
        assert_eq!(antes.activos[0].valor_usdt, None);
        assert_eq!(linea_cartera_60s(Some(&antes), None), emitida);
    }

    #[test]
    fn cartera4b_r2_h8_telemetria_puede_retener_su_foto_sin_retener_el_catalogo() {
        use execution_engine::{colateral_index::CatalogoColateral, puente_cuenta::PuenteCuenta};
        let catalogo = std::sync::Mutex::new(CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(0.0),
            CatalogoColateral::ventana_frescura_rest(),
        ));
        let puente = PuenteCuenta::new();
        puente.activar_cartera_v5();
        let foto = capturar_cartera_tel(&puente, &catalogo).expect("foto copiada");
        let ocupado = catalogo
            .try_lock()
            .expect("catalogo libre mientras se emite");
        assert!(capturar_cartera_tel(&puente, &catalogo).is_none());
        drop(ocupado);
        puente.retirar_observadores_cartera_v5();
        assert!(capturar_cartera_tel(&puente, &catalogo).is_none());
        assert_eq!(foto.1.era(), puente.era());
    }

    #[test]
    fn cartera4b_r2_h10_aviso_del_reintento_conserva_ruta_y_unidad_original() {
        let destino = std::env::temp_dir();
        let f1 = FaseCartera::F1.rutas_pico("origen", |n| destino.join(n));
        let v5 = FaseCartera::F2.rutas_pico("origen", |n| destino.join(n));
        let sucesor = FaseCartera::F2.rutas_pico("sucesor", |n| destino.join(n));
        let aviso = RearmePicoInmune::para_disparo(FaseCartera::F2, true, &v5.pico);
        for _ in 0..2 {
            let mensaje = aviso.mensaje_v5();
            assert!(mensaje.contains(v5.pico.to_string_lossy().as_ref()));
            assert!(!mensaje.contains(f1.pico.to_string_lossy().as_ref()));
            assert!(!mensaje.contains(sucesor.pico.to_string_lossy().as_ref()));
        }
        assert!(
            RearmePicoInmune::para_disparo(FaseCartera::F2, false, &v5.pico)
                .mensaje_v5()
                .is_empty()
        );
        assert!(matches!(
            RearmePicoInmune::para_disparo(FaseCartera::F1, true, &f1.pico),
            RearmePicoInmune::Historico
        ));
    }

    #[test]
    fn cartera4b_r4_el_inmune_publica_un_solo_turno_diario_y_respeta_el_retiro() {
        use quantum_engine::host_oms::{GuardaDiariaHost, PLAZO_CIERRE_DIARIO_MS};
        use risk_engine::{
            drawdown::UnidadPico,
            perdida_diaria::{self as diaria, FuenteEquityDiaria::*},
        };

        const CUENTA: u64 = 125;
        const CORTE: u64 = diaria::MS_POR_DIA_UTC * 20_943;
        const DRAWDOWN: f64 = 0.20;
        static HORA: AtomicU64 = AtomicU64::new(CORTE);
        static TURNOS: AtomicU64 = AtomicU64::new(0);
        fn ahora() -> u64 {
            TURNOS.fetch_add(1, Ordering::SeqCst);
            HORA.load(Ordering::SeqCst)
        }
        let publicar = |productor, cap, cartera| {
            publicar_diario_del_inmune(
                productor,
                cap,
                1_000.0,
                DRAWDOWN,
                cartera,
                |mut productor| {
                    let _ = quantum_engine::host_oms::paso_diario_del_inmune(
                        &mut productor,
                        cap,
                        1_000.0,
                        DRAWDOWN,
                    );
                    productor
                },
            )
        };

        for (cartera, fuente) in [
            (None, Completa),
            (Some((false, false)), Defensiva),
            (Some((false, true)), RespaldoRest),
            (Some((true, false)), Completa),
        ] {
            let sufijo = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let ruta = std::env::temp_dir().join(format!(
                "cartera4b_r4_diario_{}_{sufijo}.txt",
                std::process::id()
            ));
            HORA.store(CORTE - 1, Ordering::SeqCst);
            let (diario, unidad) = if cartera.is_some() {
                (
                    GuardaDiariaHost::recuperar_cartera(CUENTA, ruta.clone(), ahora),
                    UnidadPico::CarteraV5,
                )
            } else {
                (
                    GuardaDiariaHost::recuperar(CUENTA, ruta.clone(), ahora),
                    UnidadPico::UsdtV4J,
                )
            };
            let diario = Arc::new(diario);
            diario.publicar_evidencia(vec![(0.0, 0.0)]);
            assert!(diario.iniciar_persistidor(Box::new(|_| {})));
            let completa = cartera.map(|_| (true, false));
            let productor = publicar(diario.productor(), 1_000.0, completa);
            assert!(productor.is_some());

            // El reloj se lee al observar en el turno real, una vez por entrega.
            TURNOS.store(0, Ordering::SeqCst);
            HORA.store(CORTE + 1, Ordering::SeqCst);
            let productor = publicar(productor, 1_000.0, cartera);
            assert_eq!(TURNOS.load(Ordering::SeqCst), 1, "{cartera:?} {fuente:?}");
            assert!(productor.is_some());

            let plazo = Duration::from_millis(PLAZO_CIERRE_DIARIO_MS);
            std::thread::scope(|scope| {
                let cierre = scope.spawn(|| diario.cerrar_limpio(plazo));
                let inicio = Instant::now();
                while !productor.as_ref().unwrap().retiro_solicitado() {
                    assert!(inicio.elapsed() < plazo, "el cierre no pidio el retiro");
                    std::thread::yield_now();
                }

                TURNOS.store(0, Ordering::SeqCst);
                HORA.store(CORTE + 2, Ordering::SeqCst);
                let respaldo = cartera.map(|_| (false, true));
                let productor = publicar(productor, 500.0, respaldo);
                assert_eq!(TURNOS.load(Ordering::SeqCst), 1, "ultimo turno");
                assert!(productor.is_none());
                let productor = publicar(productor, 500.0, respaldo);
                assert_eq!(TURNOS.load(Ordering::SeqCst), 1, "turno tras el retiro");
                assert!(productor.is_none());
                cierre.join().unwrap().expect("persistidor drenado");
            });

            let estado =
                diaria::cargar_estado_con_unidad(&ruta, CUENTA, diaria::dia_utc(CORTE), unidad)
                    .unwrap();
            if fuente == Completa {
                let estado = estado.expect("dia acreditado");
                assert_eq!(estado.e0, 1_000.0);
                assert!(estado.bloqueado);
            } else {
                assert!(estado.is_none(), "la fuente {fuente:?} no abre el dia");
            }
        }
    }

    #[test]
    fn cartera4b_r3_capital_sobrevenido_acredita_la_ruta_del_reintento() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        arena
            .config
            .global_max_drawdown
            .store(0.2, Ordering::Relaxed);
        let ejecutor = Arc::new(execution_engine::executor::OrderExecutor::new(
            String::new(),
            "offline-cartera-reintento".into(),
            true,
        ));
        let vigente = arc_swap::ArcSwap::from(Arc::clone(&ejecutor));
        let puente = Arc::new(execution_engine::puente_cuenta::PuenteCuenta::new());
        let catalogo = Arc::new(std::sync::Mutex::new(
            execution_engine::colateral_index::CatalogoColateral::con_ventanas(
                std::time::Duration::ZERO,
                std::time::Duration::ZERO,
            ),
        ));
        let cartera = FrenoCartera::nuevo(&puente, catalogo);
        let r = FaseCartera::F2.rutas_pico("reintento", |nombre| std::env::temp_dir().join(nombre));
        let mut pico = quantum_engine::host_oms::PicoDelInmune {
            pico_ilegible: false,
            marca_pendiente: false,
            ruta_pico: r.pico.clone(),
            ruta_marca: r.marca,
            pico_guardado: 100.0,
        };
        let buzon = std::sync::Mutex::new(None);
        let flujos = std::sync::Mutex::new(risk_engine::drawdown::FlujosExternos::default());
        let mut rearme = RearmePicoInmune::para_disparo(FaseCartera::F2, false, &r.pico);
        assert!(rearme.mensaje_v5().is_empty());
        let evaluar = |saldo,
                       pico: &mut quantum_engine::host_oms::PicoDelInmune,
                       rearme: &mut RearmePicoInmune| {
            puente.observar_cartera_rest(&execution_engine::puente_cuenta::LecturaCartera {
                activos: vec![(
                    "USDT".into(),
                    execution_engine::puente_cuenta::FilaSaldoActivo {
                        wallet_balance: Some(saldo),
                        ..Default::default()
                    },
                )],
                posiciones: Some(Vec::new()),
            });
            otra_causa_sobrevenida_en_latch(
                &puente,
                &arena,
                &buzon,
                &flujos,
                pico,
                Some((&cartera, rearme)),
                (&ejecutor, &vigente),
            )
        };
        arena.pico_capital.store(100.0, Ordering::Release);
        assert!(evaluar(0.0, &mut pico, &mut rearme));
        assert!(arena.kill_switch_active.load(Ordering::Acquire));
        assert!(rearme
            .mensaje_v5()
            .contains(r.pico.to_string_lossy().as_ref()));
        let sucesor = r.pico.with_extension("sucesor");
        rearme.acreditar_capital_sobrevenido(true, &sucesor);
        assert!(rearme
            .mensaje_v5()
            .contains(r.pico.to_string_lossy().as_ref()));
        assert!(!rearme
            .mensaje_v5()
            .contains(sucesor.to_string_lossy().as_ref()));
    }

    static UNIVERSE_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn flight_recorder_cuenta_muestras_de_telemetria() {
        let histograma = flight_recorder::LzcntLogHistogram::new();
        assert_eq!(histograma.sample_count(), 0);

        registrar_muestra_latencia(&histograma, 0);
        registrar_muestra_latencia(&histograma, 128);

        assert_eq!(histograma.sample_count(), 2);
        assert_eq!(histograma.max_latency_ns(), 128);

        registrar_muestra_latencia(&histograma, u128::from(u64::MAX) + 1);

        assert_eq!(histograma.sample_count(), 3);
        assert_eq!(histograma.max_latency_ns(), u64::MAX);
    }

    #[test]
    fn publico_sin_sello_tras_snapshot_consumido_veta_y_conserva_strikes() {
        use data_ingest::edad_feed::{ciclo_strikes_acotado, decidir_freno_latencia, EdadAcotada};
        use std::time::Duration;

        const EPOCH: i64 = 1_794_000_000_000;
        const UMBRAL: u64 = 3_141;
        let base = Instant::now();
        let recibido = base + Duration::from_millis(220);
        let mut reloj = reloj_latencia_fixture::reloj_con_ventana_min(EPOCH, base);
        reloj
            .procesar(
                EPOCH as u64,
                EPOCH as u64,
                (EPOCH + 110) as u64,
                base,
                recibido,
            )
            .unwrap();
        let evidencia = reloj.evidencia_proyeccion().unwrap();
        let anterior = EdadAcotada::medir(
            EPOCH - 4_000,
            EPOCH + 220,
            evidencia.correcciones_vigentes(recibido).unwrap(),
            Duration::ZERO,
        )
        .unwrap();
        let publica = Mutex::new(None);
        let muestra = MuestraPublicaLatencia {
            secuencia: 1,
            acotada: Some((anterior, evidencia)),
        };
        MuestraPublicaLatencia::publicar(&publica, true, Some(muestra));
        let consumida = publica.lock().unwrap().unwrap();
        let previos = ciclo_strikes_acotado(
            consumida.edad_vigente(evidencia, recibido),
            UMBRAL,
            false,
            false,
        )
        .aplicar(1);
        assert_eq!(previos, 2, "el snapshot anterior ya se consumio");

        let despues = recibido
            + Duration::from_millis(execution_engine::aplanado_inmune::PERIODO_CICLO_INMUNE_MS);
        MuestraPublicaLatencia::publicar(&publica, false, None);
        assert!(publica
            .lock()
            .unwrap()
            .unwrap()
            .edad_vigente(evidencia, despues)
            .is_some());

        let sin_sello = EdadAcotada::medir(
            0,
            EPOCH + 220,
            evidencia.correcciones_vigentes(despues).unwrap(),
            Duration::ZERO,
        );
        let freno = decidir_freno_latencia(
            false,
            sin_sello.map(|edad| edad.maxima.total_ms),
            UMBRAL as i64,
            0,
        );
        assert!(freno.vetar_entradas);
        MuestraPublicaLatencia::publicar(&publica, true, None);
        let ultima = publica.lock().unwrap().unwrap();
        let sin_eventos_nuevos = ultima.secuencia == consumida.secuencia;
        assert!(sin_eventos_nuevos);
        let edad = ultima.edad_vigente(evidencia, despues);
        let strikes =
            ciclo_strikes_acotado(edad, UMBRAL, false, sin_eventos_nuevos).aplicar(previos);
        assert_eq!(
            strikes, 2,
            "reutilizar el snapshot lento sumaria el tercer strike"
        );

        let sana = EdadAcotada::medir(
            EPOCH + 110,
            EPOCH + 220,
            evidencia.correcciones_vigentes(despues).unwrap(),
            Duration::ZERO,
        )
        .unwrap();
        let nueva = MuestraPublicaLatencia {
            secuencia: 2,
            acotada: Some((sana, evidencia)),
        };
        MuestraPublicaLatencia::publicar(&publica, true, Some(nueva));
        let ultima = publica.lock().unwrap().unwrap();
        let edad = ultima.edad_vigente(evidencia, despues);
        assert_eq!(
            ciclo_strikes_acotado(edad, UMBRAL, false, ultima.secuencia == consumida.secuencia)
                .aplicar(strikes),
            0
        );
    }

    #[test]
    fn censo_ioc_decide_antes_de_configurar_apalancamiento() {
        use execution_engine::entry_dispatch::EntryRoute;
        use execution_engine::executor::{OrderExecutor, SymbolFilter};
        let filtro = SymbolFilter {
            tick_size: 0.001,
            step_size: 0.1,
            min_qty: 0.1,
            min_notional: 5.0,
            ..Default::default()
        };
        let crudo = 1.219 * (1.0 + 0.00059);
        let limite = OrderExecutor::round_price_to_tick(crudo, filtro.tick_size, false);
        assert_eq!(limite, 1.219);
        let elegir = |activo, cantidad, precio| {
            ruta_ioc_de_entrada(activo, filtro, cantidad, crudo, precio, true)
        };
        // 41 lotes * 0,1 * 1,219 = 4,9979. Con 42 sí cabe.
        assert_eq!(
            elegir(false, 4.15, limite),
            Some(EntryRoute::Ioc { price: limite })
        );
        assert_eq!(elegir(true, 4.15, limite), None);
        assert_eq!(
            elegir(true, 4.25, limite),
            Some(EntryRoute::Ioc { price: limite })
        );
        assert_eq!(elegir(false, 4.25, 0.0), Some(EntryRoute::Market));
        assert_eq!(elegir(true, 4.25, 0.0), None);
        assert_eq!(elegir(true, 4.25, f64::NAN), None);
        assert_eq!(
            ruta_ioc_de_entrada(
                true,
                SymbolFilter {
                    min_qty: 0.0,
                    ..filtro
                },
                4.25,
                crudo,
                limite,
                true
            ),
            None
        );
        let venta = OrderExecutor::round_price_to_tick(crudo, filtro.tick_size, true);
        assert_eq!(
            ruta_ioc_de_entrada(true, filtro, 4.25, crudo, venta, false),
            Some(EntryRoute::Ioc { price: venta })
        );
    }

    #[test]
    fn censo_ioc_la_ruta_del_host_revierte_sin_despachar() {
        let fuente = include_str!("god_engine.rs");
        let tramo = fuente
            .split_once("let raw_ioc_price =")
            .expect("precio")
            .1
            .split_once("let entry_request = EntryRequest")
            .expect("pedido")
            .0;
        let codigo: String = tramo
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .flat_map(str::split_whitespace)
            .collect();
        assert!(
            codigo.contains("letcomprobar=std::env::var(\"TG_FILTRO_IOC\").as_deref()==Ok(\"1\");")
        );
        assert!(codigo.contains(concat!(
            "letSome(ruta)=ruta_ioc_de_entrada(",
            "comprobar,sym_filter,final_qty,raw_ioc_price,ioc_price,final_is_long,",
            ")else{"
        )));
        assert!(codigo.contains(concat!(
            "ifrollback_positions(&arena_clone){",
            "quantum_engine::host_oms::EntrySettlement::release_for(&reservation);",
            "}return;};ruta"
        )));
        assert!(!codigo.contains("EntryRoute::Market"));
    }

    /// CORR-T1 (N1 CODEX2, T1): el FEE-BREAKER veta FUNCIONALMENTE la entrada del símbolo
    /// suspendido (la decisión de envío del host revierte y hace `break 'envio None`), sólo
    /// mientras dura la suspensión, y respeta el orden de los vetos.
    #[test]
    fn corr_t1_fee_breaker_veta_la_entrada_del_simbolo_suspendido() {
        let simbolo = "T1FEEBREAKERUSDT";
        let ahora = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        assert_eq!(
            veto_previo_al_envio(10, simbolo),
            None,
            "sin suspensión: se envía"
        );
        SYMBOL_SUSPENDED_UNTIL
            .lock()
            .unwrap()
            .insert(simbolo.to_string(), ahora + 60_000);
        assert_eq!(
            veto_previo_al_envio(10, simbolo),
            Some(VetoPrevioAlEnvio::FeeBreaker)
        );
        assert_eq!(
            veto_previo_al_envio(0, simbolo),
            Some(VetoPrevioAlEnvio::Envolvente),
            "orden: envolvente primero"
        );
        assert_eq!(
            veto_previo_al_envio(10, "OTROSIMBOLOUSDT"),
            None,
            "sólo el símbolo suspendido"
        );
        SYMBOL_SUSPENDED_UNTIL
            .lock()
            .unwrap()
            .insert(simbolo.to_string(), ahora.saturating_sub(1));
        assert_eq!(
            veto_previo_al_envio(10, simbolo),
            None,
            "suspensión vencida: se envía"
        );
        SYMBOL_SUSPENDED_UNTIL.lock().unwrap().remove(simbolo);
    }

    #[test]
    fn d110_baseline_identidad_honesta_y_fail_closed_por_campos() {
        let base_a = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let mut base_b = base_a.clone();
        base_b.global_leverage += 1.0;

        let est_a = resolver_estrategia_ambito(true, None, &base_a)
            .expect("demo sin envelope deriva baseline");
        let est_a2 = resolver_estrategia_ambito(true, None, &base_a)
            .expect("hash determinista del baseline");
        let est_b = resolver_estrategia_ambito(true, None, &base_b)
            .expect("genoma distinto produce otro hash");
        assert!(est_a.starts_with("baseline-"), "{est_a}");
        assert_eq!(est_a.len(), "baseline-".len() + 64);
        assert_eq!(est_a, est_a2);
        assert_ne!(est_a, est_b);

        // Con envelope activo mantiene la generacion intacta; fuera de demo-testnet es None.
        assert_eq!(
            resolver_estrategia_ambito(true, Some("42".to_string()), &base_a),
            Some("42".to_string())
        );
        assert_eq!(resolver_estrategia_ambito(false, None, &base_a), None);
        assert_eq!(
            resolver_estrategia_ambito(false, Some("42".to_string()), &base_a),
            None
        );

        // Otros campos faltantes siguen cerrando el ambito (fail-closed).
        assert_eq!(
            validar_campos_ambito_arranque(true, None, Some("b".into()), Some("c".into())),
            Err("sin_estrategia")
        );
        assert_eq!(
            validar_campos_ambito_arranque(true, Some(est_a.clone()), None, Some("c".into())),
            Err("sin_sha_binario")
        );
        assert_eq!(
            validar_campos_ambito_arranque(true, Some(est_a.clone()), Some("b".into()), None),
            Err("sin_sha_config")
        );
        assert_eq!(
            validar_campos_ambito_arranque(false, None, None, None),
            Ok(None)
        );
        assert_eq!(
            validar_campos_ambito_arranque(
                true,
                Some(est_a.clone()),
                Some("b".into()),
                Some("c".into()),
            ),
            Ok(Some(CamposAmbitoArranque {
                estrategia: est_a,
                sha_binario: "b".into(),
                sha_config: "c".into(),
            }))
        );
    }

    struct UniverseGuard {
        previous: Vec<String>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Drop for UniverseGuard {
        fn drop(&mut self) {
            quantum_arena::symbols::update_dynamic_universe(std::mem::take(&mut self.previous));
        }
    }

    fn universe_guard() -> UniverseGuard {
        let lock = UNIVERSE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let previous = quantum_arena::symbols::get_active_universe();
        UniverseGuard {
            previous,
            _lock: lock,
        }
    }

    struct DirectorioCertificado {
        raiz: std::path::PathBuf,
    }

    impl DirectorioCertificado {
        fn nuevo(etiqueta: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("reloj del fixture")
                .as_nanos();
            let raiz = std::env::temp_dir().join(format!(
                "god-engine-certificado-{etiqueta}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&raiz).expect("directorio temporal del certificado");
            Self { raiz }
        }

        fn ruta(&self) -> std::path::PathBuf {
            self.raiz.join("evidencia_demo.json")
        }
    }

    impl Drop for DirectorioCertificado {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.raiz);
        }
    }

    #[test]
    fn evidencia_demo_produccion_no_toca_bytes_ni_timestamp() {
        let fixture = DirectorioCertificado::nuevo("produccion");
        let ruta = fixture.ruta();
        let originales = b"certificado-demo-independiente";
        std::fs::write(&ruta, originales).expect("fixture del certificado");
        let timestamp = std::fs::metadata(&ruta)
            .and_then(|m| m.modified())
            .expect("timestamp inicial");

        let escribio = persistir_evidencia_demo_en_modo(false, &ruta, 10, 12.0, -1.0, 7)
            .expect("ruta Producción sin error de E/S");
        let bytes = std::fs::read(&ruta).expect("bytes posteriores");
        let timestamp_despues = std::fs::metadata(&ruta)
            .and_then(|m| m.modified())
            .expect("timestamp posterior");

        assert_eq!(
            bytes, originales,
            "Producción sobrescribió el certificado: escribio={escribio}"
        );
        assert_eq!(timestamp_despues, timestamp);
        assert!(!escribio);
    }

    #[test]
    fn evidencia_demo_demo_si_escribe_segun_politica() {
        let fixture = DirectorioCertificado::nuevo("demo");
        let ruta = fixture.ruta();
        assert!(persistir_evidencia_demo_en_modo(true, &ruta, 30, 10.0, -1.0, 20).unwrap());

        let evidencia: god_engine_core::orchestrator::EvidenciaDemo = serde_json::from_str(
            &std::fs::read_to_string(&ruta).expect("certificado Demo escrito"),
        )
        .expect("certificado Demo válido");
        assert_eq!(evidencia.cierres, 30);
        assert_eq!(evidencia.wins, 20);
        assert!((evidencia.ev_neto_por_trade - 0.3).abs() < 1e-12);
    }

    #[test]
    fn evidencia_demo_no_finita_no_escribe() {
        let fixture = DirectorioCertificado::nuevo("no-finita");
        let ruta = fixture.ruta();
        let originales = b"certificado-independiente";
        for (bruto, fees) in [
            (f64::NAN, 0.0),
            (f64::INFINITY, 0.0),
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::NAN),
            (0.0, f64::INFINITY),
            (0.0, f64::NEG_INFINITY),
            (f64::MAX, f64::MAX),
        ] {
            std::fs::write(&ruta, originales).expect("fixture por caso");
            let timestamp = std::fs::metadata(&ruta)
                .and_then(|m| m.modified())
                .expect("timestamp por caso");
            assert!(!persistir_evidencia_demo_en_modo(true, &ruta, 10, bruto, fees, 5).unwrap());
            assert_eq!(std::fs::read(&ruta).unwrap(), originales);
            let despues = std::fs::metadata(&ruta)
                .and_then(|m| m.modified())
                .expect("timestamp posterior por caso");
            assert_eq!(despues, timestamp);
        }

        let inexistente = fixture.raiz.join("inexistente.json");
        assert!(
            !persistir_evidencia_demo_en_modo(true, &inexistente, 10, f64::NAN, 0.0, 0).unwrap()
        );
        assert!(!inexistente.exists());
    }

    #[test]
    fn cl45_cl46_diario_usa_llenado_y_tau_de_esta_reserva() {
        let previous = quantum_arena::symbols::get_active_universe();
        let failed = std::panic::catch_unwind(|| {
            let _universe = universe_guard();
            quantum_arena::symbols::update_dynamic_universe(vec!["RESFUSDT".into()]);
            panic!("fallo deliberado: la guarda debe restaurar el universo");
        });
        assert!(failed.is_err());
        assert_eq!(quantum_arena::symbols::get_active_universe(), previous);

        let _universe = universe_guard();
        quantum_arena::symbols::update_dynamic_universe(vec!["RESFUSDT".into()]);
        let fixture = DirectorioCertificado::nuevo("diario-posicion");
        let ruta = fixture.raiz.join("position_journal.jsonl");
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
        ]);
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        for (slot, tau_ms) in [(0, 30_000), (2, 90_000)] {
            assert!(arena.coins[0]
                .positions
                .get_slot(slot)
                .open_with_tau_and_fee(
                    true,
                    100.0,
                    1.0,
                    10.0,
                    1_000,
                    101.0,
                    99.0,
                    quantum_arena::position::PositionHorizon::Continuous,
                    0.6,
                    0.7,
                    0.25,
                    tau_ms,
                ));
        }
        arena.used_margin.store(20.0, Ordering::Relaxed);
        arena.unified_capital.store(99.5, Ordering::Relaxed);
        let symbol = quantum_arena::symbol_registry::try_symbol(0)
            .expect("el slot de la reserva tiene símbolo");
        let reserva = god_engine_core::entry_reservation::EntryReservation {
            coin_id: 0,
            slot: 0,
            generation: arena.coins[0]
                .positions
                .slot_0
                .generation
                .load(Ordering::Acquire),
            symbol: symbol.clone(),
        };
        reserva
            .confirmar_llenado(&arena, Some(0.4))
            .expect("la reserva propia confirma su llenado parcial");

        anotar_diario_de_posicion_en(
            &ruta,
            &arena,
            &reserva,
            &symbol,
            true,
            0.4,
            100.0,
            Some("oco"),
        );
        // PARCHE r1: el diario se escribe en el hilo de fondo; el drenado
        // espera el ack del escritor antes de leer el archivo.
        assert!(drenar_diario_de_posicion());

        let contenido = std::fs::read_to_string(&ruta).expect("diario escrito");
        let registro: serde_json::Value =
            serde_json::from_str(contenido.lines().next().expect("una línea de diario"))
                .expect("diario JSON válido");
        assert_eq!(registro["qty"].as_f64(), Some(0.4));
        assert_eq!(registro["oco"], "oco");
        assert_eq!(registro["reserva"][1], reserva.generation);
        assert_eq!(registro["comision_usdt"], 0.1);
        assert_eq!(registro["tau_ms"].as_u64(), Some(30_000));
        assert_ne!(registro["tau_ms"].as_u64(), Some(90_000));
    }

    #[test]
    fn la_entrada_paciente_se_anota_antes_de_poder_saltar_el_oco() {
        let fuente = include_str!("god_engine.rs");
        let (_, alta) = fuente
            .split_once("paciente.then(|| preparar_par(1))")
            .unwrap();
        let (antes, _) = alta.split_once("tokio::time::sleep").unwrap();
        assert!(antes.contains("anotar_diario_de_posicion(") && antes.contains("Some(id)"));
    }

    #[test]
    fn un_error_en_una_de_501_filas_conserva_el_diario_original() {
        use std::io::Write;
        let carpeta = DirectorioCertificado::nuevo("compactar-error");
        let ruta = carpeta.raiz.join("diario");
        let original = "original\n".repeat(501);
        std::fs::write(&ruta, &original).unwrap();
        let mut filas = vec![(0, "fila"); 501];
        filas[250].1 = "fallo";
        let resultado = guardar_compactado(ruta.to_str().unwrap(), &filas, |f, linea| {
            if linea == "fallo" {
                return Err(std::io::Error::other("sin espacio"));
            }
            writeln!(f, "{linea}")
        });
        assert!(resultado.is_err());
        assert!(!ruta.with_extension("tmp").exists());
        assert_eq!(std::fs::read_to_string(ruta).unwrap(), original);
    }

    #[test]
    fn compactar_conserva_el_par_antiguo_del_lado_abierto() {
        let carpeta = DirectorioCertificado::nuevo("compactar-pares");
        let ruta = carpeta.raiz.join("diario");
        let fila = |n| format!(r#"{{"ts":{n},"sym":"X","long":true,"oco":"CONT_oco_{n}"}}"#);
        let diario = (1..=501).map(fila).collect::<Vec<_>>().join("\n");
        std::fs::write(&ruta, &diario).unwrap();
        compact_position_journal(ruta.to_str().unwrap(), &Default::default(), false);
        assert_eq!(std::fs::read_to_string(&ruta).unwrap(), diario);
        compact_position_journal(ruta.to_str().unwrap(), &[("X", true)].into(), true);
        let queda = std::fs::read_to_string(&ruta).unwrap();
        assert_eq!(queda.lines().next(), Some(fila(1).as_str()));
        compact_position_journal(ruta.to_str().unwrap(), &Default::default(), true);
        assert_eq!(std::fs::read_to_string(ruta).unwrap().lines().count(), 500);
    }

    /// PARCHE r1, prueba (a): N escrituras por el canal llegan TODAS y en
    /// orden al archivo tras el drenado del escritor de fondo.
    #[test]
    fn r1_diario_de_fondo_llega_todo_y_en_orden() {
        let _universe = universe_guard();
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
        ]);
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let symbol = quantum_arena::symbol_registry::try_symbol(0).expect("símbolo del slot 0");
        let reserva = god_engine_core::entry_reservation::EntryReservation {
            coin_id: 0,
            slot: 0,
            generation: arena.coins[0]
                .positions
                .slot_0
                .generation
                .load(Ordering::Acquire),
            symbol: symbol.clone(),
        };
        let fixture = DirectorioCertificado::nuevo("diario-fondo-r1");
        let ruta = fixture.raiz.join("position_journal.jsonl");
        let n = 64u32;
        for i in 0..n {
            anotar_diario_de_posicion_en(
                &ruta,
                &arena,
                &reserva,
                &symbol,
                true,
                0.4,
                100.0 + i as f64,
                None,
            );
        }
        assert!(
            drenar_diario_de_posicion(),
            "el escritor confirma el drenado"
        );
        let contenido = std::fs::read_to_string(&ruta).expect("diario escrito tras el drenado");
        let lineas: Vec<&str> = contenido.lines().collect();
        assert_eq!(lineas.len(), n as usize, "llegan todas las líneas");
        let mut px_prev: Option<f64> = None;
        for linea in lineas {
            let v: serde_json::Value = serde_json::from_str(linea).expect("diario JSON válido");
            let px = v["px"].as_f64().expect("px");
            assert!(
                px_prev.map(|p| px > p).unwrap_or(true),
                "orden FIFO del canal: px={px} tras {:?}",
                px_prev
            );
            px_prev = Some(px);
        }
    }

    /// PARCHE r1, prueba (b): con el canal lleno y el escritor parado,
    /// try_send no bloquea (vuelve en < 1 ms) y el contador de descartes sube.
    #[test]
    fn r1_diario_try_send_no_bloquea_con_canal_lleno() {
        let (tx, _rx) = std::sync::mpsc::sync_channel::<DiarioMsg>(2);
        // Escritor parado: nadie consume _rx. Se llena el canal a mano.
        for l in ["a\n", "b\n"] {
            let _ = tx.try_send(DiarioMsg::Linea {
                ruta: std::path::PathBuf::from("fixture_no_usado"),
                linea: l.to_string(),
            });
        }
        let antes = DIARIO_DESCARTADAS.load(Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        let aceptado = encolar_linea_diario(
            &tx,
            std::path::Path::new("fixture_no_usado"),
            "c\n".to_string(),
        );
        let duracion = t0.elapsed();
        assert!(
            !aceptado,
            "canal lleno: la línea se descarta, nunca bloquea"
        );
        assert!(
            duracion < std::time::Duration::from_millis(1),
            "try_send vuelve en < 1 ms (tardó {duracion:?})"
        );
        assert_eq!(
            DIARIO_DESCARTADAS.load(Ordering::Relaxed),
            antes + 1,
            "el contador de descartes sube"
        );
    }

    fn fase_produccion_para_breaker() -> god_engine_core::orchestrator::PhaseOrchestrator {
        let approval = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let oms = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut p =
            god_engine_core::orchestrator::PhaseOrchestrator::new_with_oms(1, false, approval, oms);
        p.set_evidencia_demo(Some(god_engine_core::orchestrator::EvidenciaDemo {
            cierres: 30,
            ev_neto_por_trade: 0.001,
            wins: 20,
        }));
        for _ in 0..4 {
            p.on_tick();
        }
        assert_eq!(
            p.current_phase,
            god_engine_core::orchestrator::SystemPhase::ProductionMainnet
        );
        assert!(p.is_trading_allowed());
        p
    }

    #[test]
    fn breaker_ingreso_no_finito_cierra_trading() {
        let mut fallos = Vec::new();
        for (bruto, fees) in [
            (f64::NAN, 0.0),
            (f64::INFINITY, 0.0),
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::NAN),
            (0.0, f64::INFINITY),
            (0.0, f64::NEG_INFINITY),
            (f64::MAX, f64::MAX),
            (f64::MIN, f64::MIN),
        ] {
            let mut p = fase_produccion_para_breaker();
            if !registrar_breaker_ingreso(&mut p, 10, bruto, fees) {
                fallos.push(format!("bruto={bruto}, fees={fees}: no disparó"));
            }
            if p.current_phase != god_engine_core::orchestrator::SystemPhase::DemoVerify {
                fallos.push(format!("bruto={bruto}, fees={fees}: fase insegura"));
            }
            if p.is_trading_allowed() {
                fallos.push(format!("bruto={bruto}, fees={fees}: trading autorizado"));
            }
            if p.evidencia_demo.is_some() {
                fallos.push(format!("bruto={bruto}, fees={fees}: evidencia favorable"));
            }

            p.set_evidencia_demo(Some(god_engine_core::orchestrator::EvidenciaDemo {
                cierres: 30,
                ev_neto_por_trade: 0.002,
                wins: 21,
            }));
            p.on_tick();
            if p.current_phase != god_engine_core::orchestrator::SystemPhase::ProductionMainnet
                || !p.is_trading_allowed()
            {
                fallos.push(format!(
                    "bruto={bruto}, fees={fees}: no recuperó con evidencia válida"
                ));
            }
        }
        assert!(fallos.is_empty(), "{fallos:?}");
    }

    /// I-11 (N56): un servidor que acepta el WS y corta sin enviar datos no
    /// se reintenta cada 100 ms: la espera crece (0; 0,1; 0,3; 0,7; 1,5;
    /// 3,1 s…). Antes el contador volvía a cero con el handshake y el lector
    /// abría una conexión cada ~100 ms.
    #[test]
    fn i11_un_servidor_que_acepta_y_corta_no_se_reintenta_sin_espera() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("runtime de prueba");
        let aceptadas = rt.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind local");
            let puerto = listener.local_addr().expect("puerto local").port();
            let cuenta = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let c = cuenta.clone();
            let servidor = tokio::spawn(async move {
                while let Ok((tcp, _)) = listener.accept().await {
                    c.fetch_add(1, Ordering::SeqCst);
                    tokio::spawn(async move {
                        if let Ok(mut ws) = tokio_tungstenite::accept_async(tcp).await {
                            ws.close(None).await.ok();
                        }
                    });
                }
            });
            let (tx, rx) = crossbeam_channel::bounded(64);
            let cfg = LectorWs {
                nombre: "prueba",
                url: Arc::new(arc_swap::ArcSwap::from_pointee(format!(
                    "ws://127.0.0.1:{puerto}/ws"
                ))),
                anuncia_reconexion: false,
                marca_stall: false,
                control_f1: None,
            };
            let estado = Arc::new(data_ingest::cola_ws::EstadoCola::new());
            let lector = tokio::spawn(bucle_lector_ws(cfg, tx, rx, estado, None));
            tokio::time::sleep(std::time::Duration::from_millis(3_000)).await;
            lector.abort();
            servidor.abort();
            cuenta.load(Ordering::SeqCst)
        });
        assert!(
            (3..=6).contains(&aceptadas),
            "en 3 s la escalera abre a lo sumo 6 conexiones (0; 0,1; 0,3; 0,7; 1,5; 3,1 s) y al menos 3: {aceptadas}"
        );
    }

    /// LG-10: con el adaptador de Binance (sin iceberg nativo) ningún nocional
    /// enruta a Iceberg; antes todo nocional sobre el gen se rechazaba.
    #[test]
    fn lg10_sin_iceberg_nativo_ningun_nocional_enruta_a_iceberg() {
        use execution_engine::entry_dispatch::admite_iceberg;
        assert!(!execution_engine::binance_api::SUPPORTS_NATIVE_ICEBERG);
        for nocional in [5.1, 600.0, 10_001.0, 1e9] {
            assert!(!admite_iceberg(
                execution_engine::binance_api::SUPPORTS_NATIVE_ICEBERG,
                nocional,
                500.0
            ));
        }
        assert!(admite_iceberg(true, 600.0, 500.0));
        assert!(!admite_iceberg(true, 400.0, 500.0));
        assert!(!admite_iceberg(true, f64::NAN, 500.0));
    }

    /// LG-8: los llenados de una orden cuentan como un cierre; tres cierres
    /// sin ganadora ya no suspenden (la cola binomial con p* ≈ 0,35 vale
    /// 0,27 > α) y la falsa suspensión con esperanza positiva queda ≤ α.
    #[test]
    fn lg8_el_fee_breaker_exige_evidencia_y_cuenta_operaciones() {
        let c = agrupar_cierres(
            vec![(1_000, -0.4), (1_300, -0.3), (1_900, -0.2), (60_000, 0.5)],
            1_000,
        );
        assert_eq!(c.len(), 2, "tres llenados a ≤ 1 s son un cierre: {c:?}");
        assert!((c[0].bruto + 0.9).abs() < 1e-12);
        // Antes bastaban 3 cierres perdedores: ahora no hay evidencia.
        let perdedores: Vec<CierreAgregado> = (0..3)
            .map(|i| CierreAgregado {
                t_ms: 1_000 + i * 60_000,
                bruto: -0.5,
            })
            .collect();
        assert_eq!(
            decision_fee_breaker(&perdedores, 0.0, 0.3, 0.35, 0.05, 3_600_000),
            None
        );
        // Con 8 perdedores la cola es 0,65⁸ ≈ 0,032 ≤ α: suspende hasta que el
        // más antiguo sale de la ventana.
        let ocho: Vec<CierreAgregado> = (0..8)
            .map(|i| CierreAgregado {
                t_ms: 1_000 + i * 60_000,
                bruto: -0.5,
            })
            .collect();
        assert_eq!(
            decision_fee_breaker(&ocho, 0.0, 0.3, 0.35, 0.05, 3_600_000),
            Some(1_000 + 3_600_000)
        );
        // Monte Carlo: p = 0,40 > p* = 0,35 (esperanza positiva), ventanas de 3 a
        // 12 cierres. La tasa de falsas suspensiones queda ≤ α.
        let mut estado = 0x2545_f491_4f6c_dd1du64;
        let mut suspensiones = 0u32;
        let ensayos = 20_000u32;
        for _ in 0..ensayos {
            estado ^= estado << 13;
            estado ^= estado >> 7;
            estado ^= estado << 17;
            let n = 3 + (estado % 10) as u64;
            let mut cierres = Vec::new();
            for j in 0..n {
                estado ^= estado << 13;
                estado ^= estado >> 7;
                estado ^= estado << 17;
                let u = (estado >> 11) as f64 / (1u64 << 53) as f64;
                let bruto = if u < 0.40 { 2.25 } else { -1.0 };
                cierres.push(CierreAgregado {
                    t_ms: 1 + j * 1_000,
                    bruto,
                });
            }
            let fees = 0.12 * n as f64;
            if decision_fee_breaker(&cierres, 0.0, fees, 0.35, 0.05, 3_600_000).is_some() {
                suspensiones += 1;
            }
        }
        let tasa = suspensiones as f64 / ensayos as f64;
        assert!(tasa <= 0.05, "falsas suspensiones {tasa}");
        // Cola binomial: valores exactos.
        assert!((cola_binomial_izquierda(3, 0, 0.35) - 0.65f64.powi(3)).abs() < 1e-12);
        assert!((cola_binomial_izquierda(4, 1, 0.5) - 5.0 / 16.0).abs() < 1e-12);
        assert_eq!(cola_binomial_izquierda(4, 4, 0.5), 1.0);
    }

    /// LG-2: tras un cambio de nivel real la moneda no queda ciega; un pico
    /// aislado sigue descartado.
    #[test]
    fn lg2_un_cambio_de_nivel_no_deja_ciega_a_la_moneda() {
        let max = 0.15;
        // Antes: cada tick al nuevo nivel (100 → 80) se comparaba con 100 y se
        // descartaba para siempre. Ahora el primero se descarta y se recuerda,
        // el segundo confirma el nivel y entra.
        let (a1, p1) = filtro_de_salto(100.0, 0.0, 80.0, max);
        assert!(!a1, "el primer tick anómalo se descarta");
        assert_eq!(p1, 80.0);
        let (a2, p2) = filtro_de_salto(100.0, p1, 80.4, max);
        assert!(a2, "el segundo tick al mismo nivel confirma el cambio");
        assert_eq!(p2, 0.0);
        // Pico aislado: 100 → 130 → 100,2. El pico se descarta y el regreso
        // pasa el filtro normal y borra el recuerdo.
        let (b1, q1) = filtro_de_salto(100.0, 0.0, 130.0, max);
        assert!(!b1);
        let (b2, q2) = filtro_de_salto(100.0, q1, 100.2, max);
        assert!(b2);
        assert_eq!(q2, 0.0);
        // Dos picos anómalos en direcciones opuestas no se confirman entre sí.
        let (c1, r1) = filtro_de_salto(100.0, 0.0, 130.0, max);
        let (c2, r2) = filtro_de_salto(100.0, r1, 70.0, max);
        assert!(!c1 && !c2);
        assert_eq!(r2, 70.0);
        // Sin referencia o con gen inválido no se filtra.
        assert_eq!(filtro_de_salto(0.0, 0.0, 80.0, max), (true, 0.0));
        assert_eq!(filtro_de_salto(100.0, 0.0, 80.0, f64::NAN), (true, 0.0));
        // Movimiento normal: se acepta sin recuerdo.
        assert_eq!(filtro_de_salto(100.0, 0.0, 101.0, max), (true, 0.0));
    }

    #[test]
    fn omega14_g0_5_genome_protection_prices_usa_fuente_unica_curva() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);

        // Mutamos las curvas continuas en caliente para verificar que genome_protection_prices
        // responde a la curva activa y no a las anclas fijas obsoletas.
        // Curva TP: a = ln(0.04), b = 0.0 (plana en 4%)
        // Curva SL: a = ln(0.02), b = 0.0 (plana en 2%)
        arena
            .config
            .tp_curve_a
            .store(0.04f64.ln(), Ordering::Relaxed);
        arena.config.tp_curve_b.store(0.0, Ordering::Relaxed);
        arena
            .config
            .sl_curve_a
            .store(0.02f64.ln(), Ordering::Relaxed);
        arena.config.sl_curve_b.store(0.0, Ordering::Relaxed);

        // Sin fricción artificial para aislar la paridad geométrica
        arena.config.live_taker_fee.store(0.0001, Ordering::Relaxed);
        arena
            .config
            .base_slippage_floor
            .store(0.00001, Ordering::Relaxed);
        arena
            .config
            .latency_penalty_ms
            .store(0.0, Ordering::Relaxed);

        let entry_price = 50_000.0;
        let tau_test_ms = 120_000; // 2 minutos

        let (tp, sl) = genome_protection_prices(&arena, "BTCUSDT", true, entry_price, tau_test_ms);

        let expected_tp_frac = arena.config.tp_at_tau(tau_test_ms as f64);
        let expected_sl_frac = arena.config.sl_at_tau(tau_test_ms as f64);

        // Verificamos que las curvas entreguen exactamente los valores mutados
        assert!(
            (expected_tp_frac - 0.04).abs() < 1e-6,
            "expected_tp_frac debe ser 0.04"
        );
        assert!(
            (expected_sl_frac - 0.02).abs() < 1e-6,
            "expected_sl_frac debe ser 0.02"
        );

        // Verificamos que TP > entry_price y SL < entry_price para long
        assert!(
            tp > entry_price,
            "TP debe ser superior al precio de entrada"
        );
        assert!(
            sl < entry_price,
            "SL debe ser inferior al precio de entrada"
        );

        // Calculamos paridad esperada considerando posibles friction_floors
        let fee_rt = risk_engine::tp_sl::roundtrip_friction(0.0001, 0.00001, 0.0, 0.0);
        let (expected_sl_floor, expected_tp_floor) =
            quantum_arena::genome::SuperGenotype::friction_floors(
                fee_rt,
                expected_sl_frac,
                expected_tp_frac,
            );

        let expected_tp = entry_price * (1.0 + expected_tp_floor);
        let expected_sl = entry_price * (1.0 - expected_sl_floor);

        assert!(
            (tp - expected_tp).abs() < 1e-4,
            "TP calculado ({}) debe coincidir bit a bit con fuente única ({})",
            tp,
            expected_tp
        );
        assert!(
            (sl - expected_sl).abs() < 1e-4,
            "SL calculado ({}) debe coincidir bit a bit con fuente única ({})",
            sl,
            expected_sl
        );
    }

    #[test]
    fn omega14_g0_5_c05_clamp_anclas_invariante() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let entry_price = 100.0;

        // Caso tau degenerada / no inicializada (0 ms) -> debe clamar a TAU_ANCHOR_FAST_MS
        let (tp_fast, sl_fast) = genome_protection_prices(&arena, "ETHUSDT", true, entry_price, 0);
        let (tp_anchor_fast, sl_anchor_fast) = genome_protection_prices(
            &arena,
            "ETHUSDT",
            true,
            entry_price,
            TAU_ANCHOR_FAST_MS as u64,
        );
        assert_eq!(
            tp_fast, tp_anchor_fast,
            "Tau = 0 debe colapsar a ancla rápida"
        );
        assert_eq!(
            sl_fast, sl_anchor_fast,
            "Tau = 0 debe colapsar a ancla rápida"
        );

        // Caso tau degenerada cósmica (146 años) -> debe clamar a TAU_ANCHOR_SLOW_MS
        let (tp_slow, sl_slow) =
            genome_protection_prices(&arena, "ETHUSDT", true, entry_price, 4_611_686_018_427);
        let (tp_anchor_slow, sl_anchor_slow) = genome_protection_prices(
            &arena,
            "ETHUSDT",
            true,
            entry_price,
            TAU_ANCHOR_SLOW_MS as u64,
        );
        assert_eq!(
            tp_slow, tp_anchor_slow,
            "Tau cósmica debe colapsar a ancla lenta"
        );
        assert_eq!(
            sl_slow, sl_anchor_slow,
            "Tau cósmica debe colapsar a ancla lenta"
        );
    }

    /// CABLEADOV7 (pedido CABLEADO HOST v7): income, embudo y contadores del host.
    /// Fixtures sin exchange, sin credenciales y sin arrancar el motor.
    mod cableado_v7 {
        use super::*;
        use execution_engine::order_types::IncomeEntry;

        const FUENTE_HOST: &str = include_str!("god_engine.rs");

        fn fuente() -> String {
            FUENTE_HOST.replace("\r\n", "\n")
        }

        /// Texto entre la primera aparición de `desde` y la siguiente de `hasta`.
        fn tramo(desde: &str, hasta: &str) -> String {
            let f = fuente();
            let a = f
                .split_once(desde)
                .unwrap_or_else(|| panic!("ancla ausente: {desde}"))
                .1;
            a.split_once(hasta)
                .unwrap_or_else(|| panic!("ancla ausente: {hasta}"))
                .0
                .to_string()
        }

        fn carpeta(nombre: &str) -> std::path::PathBuf {
            let d =
                std::env::temp_dir().join(format!("tg_cablev7_{nombre}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            d
        }

        fn fila(
            symbol: &str,
            income_type: &str,
            income: f64,
            asset: &str,
            time: u64,
            tran_id: u64,
            trade_id: &str,
        ) -> IncomeEntry {
            IncomeEntry {
                symbol: symbol.to_string(),
                income_type: income_type.to_string(),
                income,
                asset: asset.to_string(),
                time,
                tran_id,
                trade_id: trade_id.to_string(),
            }
        }

        fn ahora_ms() -> u64 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64
        }

        #[test]
        fn income_jsonl_se_escribe_rotado_y_atomico() {
            use telemetry_server::report_demo_run::{
                parse_income_jsonl, parse_income_jsonl_auditado, Ambito,
            };
            let dir = carpeta("income");
            let out = dir.join("outputs");
            let hoy = ahora_ms();
            let pasada = vec![
                fila(
                    "VETUSDT",
                    "REALIZED_PNL",
                    0.0199,
                    "USDT",
                    hoy - 5_000,
                    9001,
                    "777",
                ),
                // Sin identidad nativa: trade_id vacío y tran_id 0 salen así.
                fila("VETUSDT", "COMMISSION", -0.0051, "USDT", hoy - 5_000, 0, ""),
                // El filtro del breaker (mismo activo) la excluiría: la exportación no la pierde.
                fila(
                    "VETUSDT",
                    "COMMISSION",
                    -0.0002,
                    "BNB",
                    hoy - 4_000,
                    9003,
                    "778",
                ),
                // Símbolo vacío: el bucle del breaker la salta; aquí también se exporta.
                fila("", "FUNDING_FEE", 0.0001, "USDT", hoy - 3_000, 9004, ""),
            ];
            assert_eq!(escribir_income_jsonl(&out, &pasada, hoy).unwrap(), 4);
            let final_income = out.join(INCOME_DEMO_ARCHIVO);
            let texto = std::fs::read_to_string(&final_income).unwrap();
            let filas = parse_income_jsonl(&texto);
            assert_eq!(filas.len(), 4, "toda la colección de la pasada: {texto}");
            assert_eq!(
                (
                    filas[0].symbol.as_str(),
                    filas[0].income_type.as_str(),
                    filas[0].trade_id.as_str(),
                    filas[0].tran_id
                ),
                ("VETUSDT", "REALIZED_PNL", "777", 9001)
            );
            assert_eq!(filas[0].income, 0.0199);
            assert_eq!(filas[0].time_ms, hoy - 5_000);
            assert_eq!(
                (filas[1].trade_id.as_str(), filas[1].tran_id),
                ("", 0),
                "no se fabrica identidad"
            );
            assert!(
                filas.iter().any(|f| f.asset == "BNB"),
                "la fila de otro activo sigue ahí"
            );
            let ambito = Ambito {
                venue: "binance-testnet".to_string(),
                cuenta: "demo".to_string(),
            };
            let leido = parse_income_jsonl_auditado(&texto, &ambito);
            assert_eq!(leido.filas.len(), 3, "{:?}", leido.diagnosticos);
            assert_eq!(
                leido.diagnosticos.len(),
                1,
                "la fila sin símbolo queda como diagnóstico"
            );

            // Segunda pasada: la ventana solapa y trae una fila nueva. Lo publicado se conserva.
            let mut pasada2 = pasada.clone();
            pasada2.push(fila(
                "VETUSDT",
                "FUNDING_FEE",
                -0.0003,
                "USDT",
                hoy - 1_000,
                9005,
                "",
            ));
            assert_eq!(escribir_income_jsonl(&out, &pasada2, hoy).unwrap(), 1);
            let texto2 = std::fs::read_to_string(&final_income).unwrap();
            assert!(
                texto2.starts_with(&texto),
                "las líneas previas se conservan tal cual"
            );
            assert_eq!(texto2.lines().count(), 5, "sin duplicar lo ya publicado");
            let nombres: Vec<String> = std::fs::read_dir(&out)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            assert_eq!(
                nombres,
                vec![INCOME_DEMO_ARCHIVO.to_string()],
                "sin temporales tras publicar"
            );

            // Rotación diaria: el final es de ayer; pasa a histórico sin perder un byte.
            let ayer_ms = hoy - MS_POR_DIA_UTC;
            std::fs::OpenOptions::new()
                .write(true)
                .open(&final_income)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_millis(ayer_ms))
                .unwrap();
            assert_eq!(escribir_income_jsonl(&out, &pasada[..1], hoy).unwrap(), 1);
            let historico = out.join(format!("income_demo.{}.jsonl", dia_utc(ayer_ms)));
            assert_eq!(dia_utc(ayer_ms).len(), 8);
            assert_eq!(
                std::fs::read_to_string(&historico).unwrap(),
                texto2,
                "histórico íntegro"
            );
            assert_eq!(
                std::fs::read_to_string(&final_income)
                    .unwrap()
                    .lines()
                    .count(),
                1
            );

            // Fallos del sistema de archivos: no se pisa ni se borra nada.
            let ilegible = vec![0xffu8, 0xfe, b'\n'];
            std::fs::write(&final_income, &ilegible).unwrap();
            assert!(
                escribir_income_jsonl(&out, &pasada, hoy).is_err(),
                "un final ilegible no se reescribe"
            );
            assert_eq!(std::fs::read(&final_income).unwrap(), ilegible);
            let ocupado = dir.join("ocupado");
            std::fs::write(&ocupado, b"x").unwrap();
            assert!(
                escribir_income_jsonl(&ocupado, &pasada, hoy).is_err(),
                "la carpeta destino es un archivo"
            );
            assert_eq!(std::fs::read(&ocupado).unwrap(), b"x");

            // Sitio: sobre `entries`, antes de la partición y fuera del filtro posterior.
            let antes = tramo(
                ".fetch_income_paged(&[], window_start, 4)",
                "partition_legacy_fee_evidence(&entries)",
            );
            assert!(
                antes.contains("escribir_income_jsonl(std::path::Path::new(INCOME_DEMO_DIR), &entries, now_breaker)"),
                "el productor va antes de la partición"
            );
            assert!(
                !tramo("partition_legacy_fee_evidence(&entries)", "struct Agg {")
                    .contains("escribir_income_jsonl")
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn embudo_cuenta_inmune_y_flatten_y_se_vuelca() {
            use telemetry_server::funnel::{FunnelCounter, FunnelGate};
            let c = FunnelCounter::new();
            let t = 1_794_494_603_627u64;
            // Inmune: cuenta el SEGUNDO componente (cerradas), no las cancelaciones.
            assert_eq!(
                registrar_aplanado_inmune_en_embudo(&c, &Ok((5, 2)), t),
                Some(2)
            );
            assert_eq!(
                c.deaths_by_gate(FunnelGate::ImmuneSystem),
                2,
                "5 cancelaciones no son cierres"
            );
            assert_eq!(
                c.deaths(
                    FunnelGate::ImmuneSystem,
                    EMBUDO_CLAVE_APLANADO_INMUNE,
                    t / EMBUDO_MS_POR_CUBO
                ),
                2,
                "clave agregada y cubo epoch-ms / 3_600_000"
            );
            assert_eq!(
                registrar_aplanado_inmune_en_embudo(&c, &Err("418".to_string()), t),
                None
            );
            assert_eq!(
                registrar_aplanado_inmune_en_embudo(&c, &Ok((3, 0)), t),
                Some(0)
            );
            assert_eq!(
                c.deaths_by_gate(FunnelGate::ImmuneSystem),
                2,
                "un Err no se cuenta como conteo"
            );
            assert_eq!(cierres_del_aplanado(&Ok((7, 4))), Some(4));
            assert_eq!(cierres_del_aplanado(&Err("x".to_string())), None);

            // FLATTEN: cierres agrupados únicos por (símbolo, t_ms) entre pasadas.
            let mut vistos = std::collections::HashSet::new();
            let pasada1 =
                agrupar_cierres(vec![(t, -0.4), (t + 300, -0.3), (t + 60_000, 0.5)], 1_000);
            assert_eq!(pasada1.len(), 2);
            assert_eq!(
                registrar_flatten_en_embudo(&c, &mut vistos, "VETUSDT", &pasada1, t + 120_000),
                2
            );
            let pasada2 = agrupar_cierres(
                vec![
                    (t, -0.4),
                    (t + 300, -0.3),
                    (t + 60_000, 0.5),
                    (t + 300_000, 0.1),
                ],
                1_000,
            );
            assert_eq!(
                registrar_flatten_en_embudo(&c, &mut vistos, "VETUSDT", &pasada2, t + 360_000),
                1,
                "la ventana rodante repite dos cierres: no se vuelven a sumar"
            );
            assert_eq!(
                registrar_flatten_en_embudo(&c, &mut vistos, "BTCUSDT", &pasada1, t + 360_000),
                2,
                "otro símbolo"
            );
            assert_eq!(c.deaths_by_gate(FunnelGate::Flatten), 5);
            assert_eq!(
                c.deaths(FunnelGate::Flatten, "VETUSDT", t / EMBUDO_MS_POR_CUBO),
                3
            );
            // Retención: pasada la ventana máxima del breaker se olvidan.
            assert_eq!(
                registrar_flatten_en_embudo(
                    &c,
                    &mut vistos,
                    "VETUSDT",
                    &[],
                    t + EMBUDO_RETENCION_FLATTEN_MS + 400_000
                ),
                0
            );
            assert!(
                vistos.is_empty(),
                "retención acotada por la ventana real: {vistos:?}"
            );

            // Volcado: mapa de cadenas, el que consume `demo_report --funnel`.
            let dir = carpeta("embudo");
            let mapa = volcar_embudo_json(&c, &dir).unwrap();
            let leido: std::collections::BTreeMap<String, u64> = serde_json::from_str(
                &std::fs::read_to_string(dir.join(EMBUDO_DEMO_ARCHIVO)).unwrap(),
            )
            .unwrap();
            assert_eq!(leido, mapa);
            assert_eq!(leido.get("FLATTEN"), Some(&5));
            assert_eq!(leido.get("IMMUNE_SYSTEM"), Some(&2));
            assert_eq!(leido.len(), 2, "solo compuertas con muertes: {leido:?}");
            assert_eq!(
                std::fs::read_dir(&dir).unwrap().count(),
                1,
                "sin temporales"
            );
            let _ = std::fs::remove_dir_all(&dir);

            // Sitios de producción.
            assert!(
                tramo("let tras = reintento.registrar(&resultado, ahora_ms);", "match &resultado {")
                    .contains("registrar_aplanado_inmune_en_embudo(&EMBUDO_HOST, &resultado, epoch_ms_host())"),
                "el inmune se registra al terminar el intento, por referencia"
            );
            assert!(
                tramo("let cierres = agrupar_cierres(a.registros, 1_000);", "let decision = decision_fee_breaker(")
                    .contains("registrar_flatten_en_embudo(&EMBUDO_HOST, &mut flatten_vistos, &sym, &cierres, now_breaker)"),
                "FLATTEN tras agrupar_cierres, con el sym del llamador"
            );
            assert!(
                tramo("fee_breaker.json corrupto", "let era_brk = puente_brk.era();")
                    .contains("let mut flatten_vistos: std::collections::HashSet<(String, u64)> = std::collections::HashSet::new();\n                loop {"),
                "estado de deduplicación entre pasadas, declarado fuera del lazo del breaker"
            );
            assert!(
                tramo(
                    "if let Ok(escritor) = escritor_estado {",
                    "std::process::exit(recibo.codigo());"
                )
                .contains(
                    "volcar_embudo_json(&EMBUDO_HOST, std::path::Path::new(EMBUDO_DEMO_DIR))"
                ),
                "volcado tras detener el lazo y persistir, fuera del aplanado"
            );
        }

        /// Código de producción del host (sin el módulo de pruebas).
        fn produccion() -> String {
            let f = fuente();
            f.split_once("#[cfg(test)]\nmod tests {")
                .map(|(p, _)| p.to_string())
                .unwrap_or(f)
        }

        #[test]
        fn contadores_bootstrap_y_cierres_sobre_el_lazo_real() {
            use telemetry_server::demo_counters::ContadoresDemo;
            let c = ContadoresDemo::new();
            // Bootstrap: una entrada con la envolvente que vetaba y otra que no.
            assert_eq!(contar_bootstrap(&c, false), 1);
            assert_eq!(contar_bootstrap(&c, true), 2);
            // Bracket contabilizado con el neto C-VERDE (0.0148 USDT = 1 centavo).
            assert_eq!(contar_cierre_bracket(&c, 0.0148).ok(), Some(1));
            let s = c.snapshot();
            assert_eq!(s.get("bootstrap_orders_sent").copied(), Some(2));
            assert_eq!(
                s.get("bootstrap_orders_sent_envolvente_vetaba").copied(),
                Some(1)
            );
            assert_eq!(
                s.get("exit_reason_counts.BRACKET_EXCHANGE").copied(),
                Some(1)
            );
            assert_eq!(
                s.get("exit_pnl_net_by_reason.BRACKET_EXCHANGE.centavos")
                    .copied(),
                Some(1)
            );
            assert_eq!(
                s.get("exit_reason_counts.TP").copied(),
                Some(0),
                "sin neto acreditado del core no se registra"
            );
            assert_eq!(
                s.get("exit_reason_counts.IMMUNE_FLATTEN").copied(),
                Some(0),
                "un conteo agregado no es neto por cierre"
            );
            assert_eq!(s.get("_cableado").copied(), Some(1));

            // Sitios reales del lazo (lógica en línea: se anclan con el texto de la fuente).
            let p = produccion();
            assert_eq!(
                p.matches("contar_bootstrap(&CONTADORES_DEMO, operable)")
                    .count(),
                1,
                "una sola observación"
            );
            assert!(
                tramo("if envelope_n < 30.0 {", "} else if operable {")
                    .contains("contar_bootstrap(&CONTADORES_DEMO, operable)"),
                "en la rama bootstrap, con el operable de max_leverage_spectral"
            );
            let bracket = tramo(
                "if !Arc::make_mut(&mut cierres).apunta(&bc, Some(net_bc), epoch_ms_host()) {",
                "if !is_trading_allowed {",
            );
            let (suprimida, contabilizada) = bracket.split_once("continue;").unwrap();
            assert!(!suprimida.contains("sumados") && !suprimida.contains("contar_"));
            // Se suma por orden y se aprende de la orden entera, no de cada trozo.
            let (trozos, contabilizada) = contabilizada.split_once(".acabadas(ahora)").unwrap();
            assert!(!trozos.contains("record_net_pnl") && !trozos.contains("contar_"));
            let neto = contabilizada
                .find("risk_envelope.record_net_pnl(net_bc);")
                .unwrap();
            let cuenta = contabilizada
                .find("contar_cierre_bracket(&CONTADORES_DEMO, net_bc)")
                .unwrap();
            assert!(neto < cuenta, "se cuenta donde el cierre se contabiliza");
            assert!(
                !p.contains("CONTADORES_DEMO.registrar_cierre"),
                "cierres del core e inmune sin neto acreditado: no se registran"
            );
            assert!(
                tramo(
                    "if let Ok(escritor) = escritor_estado {",
                    "std::process::exit(recibo.codigo());"
                )
                .contains("CONTADORES_DEMO.render_registry()"),
                "publicación del registry al apagar"
            );
        }

        /// Usos de `nombre` en producción que podrían intervenir en una decisión:
        /// todo lo que no sea su definición, un comentario, un resultado
        /// descartado (`let _ =`), el volcado del apagado o una línea de log.
        fn usos_que_deciden(produccion: &str, nombre: &str) -> Vec<String> {
            produccion
                .lines()
                .map(str::trim)
                .filter(|l| l.contains(nombre))
                .filter(|l| {
                    !(l.starts_with("//")
                        || l.starts_with("static ")
                        || l.starts_with("let _ = ")
                        || l.starts_with("match volcar_embudo_json(&EMBUDO_HOST")
                        || *l == "volcar_embudo_json(&EMBUDO_HOST, std::path::Path::new(EMBUDO_DEMO_DIR)),"
                        || l.starts_with("telemetry_server::telemetry_log!("))
                })
                .map(str::to_string)
                .collect()
        }

        #[test]
        fn embudo_no_altera_la_decision() {
            let p = produccion();
            assert!(p.contains("EMBUDO_HOST"));
            assert_eq!(usos_que_deciden(&p, "EMBUDO_HOST"), Vec::<String>::new());
            // Control: un uso que decide se detecta.
            let mutado = format!("{p}\nif registrar_flatten_en_embudo(&EMBUDO_HOST, &mut v, s, &c, 0) > 0 {{ continue; }}\n");
            assert_eq!(usos_que_deciden(&mutado, "EMBUDO_HOST").len(), 1);
        }

        #[test]
        fn contadores_no_alteran_decisiones() {
            let p = produccion();
            assert!(p.contains("CONTADORES_DEMO"));
            assert_eq!(
                usos_que_deciden(&p, "CONTADORES_DEMO"),
                Vec::<String>::new()
            );
            let mutado = format!(
                "{p}\nlet exec_leverage = contar_bootstrap(&CONTADORES_DEMO, operable) as u32;\n"
            );
            assert_eq!(usos_que_deciden(&mutado, "CONTADORES_DEMO").len(), 1);
        }

        #[test]
        fn kill1b_rearme_verificado_y_ciclo_latencia_en_host() {
            let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
            quantum_arena::feed_health::clear();
            let mut prev = 0_u64;
            let proyectar = || Some(1_250);
            // Sin avance de eventos publicos -> no es ciclo sano para rearme.
            assert!(!ciclo_latencia_sano_para_rearme(
                &arena, 3_141, &mut prev, None, proyectar
            ));
            arena.last_ws_event_time_ms.store(1_000, Ordering::Release);
            // Con evento publico nuevo y red+reloj bajo umbral -> ciclo sano.
            arena.last_ws_red_reloj_ms.store(250, Ordering::Relaxed);
            arena.last_ws_espera_local_ms.store(40, Ordering::Relaxed);
            arena.ws_eventos_publicos.fetch_add(1, Ordering::Release);
            assert!(ciclo_latencia_sano_para_rearme(
                &arena, 3_141, &mut prev, None, proyectar
            ));
            // Con evento nuevo pero red+reloj sobre umbral -> ciclo no sano.
            arena.last_ws_red_reloj_ms.store(4_000, Ordering::Relaxed);
            arena.ws_eventos_publicos.fetch_add(1, Ordering::Release);
            assert!(!ciclo_latencia_sano_para_rearme(
                &arena, 3_141, &mut prev, None, proyectar
            ));

            let p = produccion();
            assert!(p.contains("execution_engine::aplanado_inmune::marcar_causa_del_disparo("));
            assert!(p.contains("execution_engine::aplanado_inmune::rearmar_solo_latencia("));
            assert!(p.contains("[SISTEMA INMUNE] REARME VERIFICADO tras LATENCIA:"));
            assert!(p.contains("arena_clone.latch_global_fijo.store(true, Ordering::SeqCst);"));
        }

        #[test]
        fn kill2r2_feed_ciego_con_sello_futuro_conserva_la_edad_local() {
            use data_ingest::edad_feed::{ciclo_strikes_con_edad_actual, CicloStrikes};
            let umbral = execution_engine::aplanado_inmune::PERIODO_CICLO_INMUNE_MS;
            let recibo_local = 10;
            let transcurrido = umbral + 1;
            let ahora = recibo_local + transcurrido;
            let servidor = 1_000;
            let futura = servidor + 1;
            let edad = super::super::edad_feed_silencioso(
                Some(servidor),
                futura,
                ahora,
                Some(recibo_local),
            );
            assert_eq!(edad, Some(transcurrido));
            assert_eq!(
                ciclo_strikes_con_edad_actual(0, 0, umbral, false, true, edad),
                CicloStrikes::SumaFeedCiego
            );
            assert_eq!(
                super::super::edad_feed_silencioso(Some(servidor), futura, ahora, None),
                None
            );
            assert_eq!(
                super::super::edad_feed_silencioso(
                    Some(servidor),
                    servidor - 1,
                    ahora,
                    Some(recibo_local)
                ),
                Some(1)
            );
        }

        #[test]
        fn kill2_kill_rearme_no_cuenta_centinela_ni_marca_futura() {
            let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
            quantum_arena::feed_health::clear();
            let mut prev = 0;
            let evaluar = |prev: &mut u64, marca, reloj| {
                arena.last_ws_event_time_ms.store(marca, Ordering::Release);
                arena.ws_eventos_publicos.fetch_add(1, Ordering::Release);
                ciclo_latencia_sano_para_rearme(&arena, 3_141, prev, None, || reloj)
            };
            assert!(!evaluar(&mut prev, 0, Some(5_000)));
            assert!(!evaluar(&mut prev, 5_001, Some(5_000)));
            assert!(!evaluar(&mut prev, 5_000, None));
            assert!(!evaluar(&mut prev, 1, Some(5_000)));
            assert!(evaluar(&mut prev, 5_000, Some(5_000)));
        }

        #[test]
        fn kill2_tn4_espera_el_pid_y_solo_acepta_recibo_final_acreditado() {
            use std::io::Read;
            use std::process::{Command, Stdio};

            const CASO: &str = "TG_KILL2_PRUEBA_HIJO";
            if let Ok(caso) = std::env::var(CASO) {
                let _ = std::io::stdin().read_exact(&mut [0]);
                if caso == "arranque" {
                    std::process::exit(quantum_engine::arranque_entorno::CODIGO_RECHAZO);
                }
                let mut recibo = quantum_engine::host_oms::ReciboApagado::default();
                recibo.finalizar_parte_local(
                    true,
                    None,
                    std::time::Duration::ZERO,
                    (caso != "bloqueado").then_some(|| {
                        if caso == "fallo" {
                            Err(std::io::Error::other("escritura simulada"))
                        } else {
                            Ok(())
                        }
                    }),
                );
                if let Some(linea) = super::super::linea_recibo_apagado(&recibo, Some((0, 0)), 1) {
                    println!("{linea}");
                }
                std::process::exit(recibo.codigo());
            }

            for caso in ["limpio", "bloqueado", "fallo", "arranque"] {
                let mut hijo = Command::new(std::env::current_exe().expect("ejecutable de prueba"))
                    .args([
                        "--nocapture",
                        "kill2_tn4_espera_el_pid_y_solo_acepta_recibo_final_acreditado",
                    ])
                    .env(CASO, caso)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                    .expect("proceso hijo de prueba");
                let pid = hijo.id();
                let pendiente = hijo.try_wait().expect("consultar PID").is_none();
                drop(hijo.stdin.take());
                let salida = hijo.wait_with_output().expect("salida del PID de prueba");
                assert!(pendiente, "PID {pid} seguia vivo sin recibo final");
                let marca = String::from_utf8_lossy(&salida.stdout)
                    .contains(concat!("status=", "ORDERLY_SHUTDOWN"));
                assert_eq!(
                    salida.status.success() && marca,
                    matches!(caso, "limpio" | "bloqueado")
                );
                if caso == "arranque" {
                    assert_eq!(
                        salida.status.code(),
                        Some(quantum_engine::arranque_entorno::CODIGO_RECHAZO)
                    );
                }
            }
        }

        #[test]
        fn lock1_apagado_ordenado_cableado_al_lazo_real() {
            let p = produccion();
            assert!(p.contains("if hay_candado_operador() {"));
            assert!(p.contains("[LOCK] apagado solicitado."));
            assert!(p.contains("shutdown_lock.store(true, Ordering::SeqCst);"));
            assert!(p.contains("wake_imm.try_send("));
            let cierre = tramo(
                "if shutdown_flag.load(",
                "std::process::exit(recibo.codigo());",
            );
            assert!(cierre.contains("oms_session.aplanar_y_confirmar_apagado"));
            assert!(cierre.contains("recibo.finalizar_parte_local("));
            assert!(cierre.contains("conteos.is_some()"));
            assert!(cierre.contains("linea_recibo_apagado(&recibo"));
            assert!(p.contains("status=ORDERLY_SHUTDOWN"));
            assert!(cierre.contains("Estado persistido"));
            assert!(cierre.contains("Flatten-all"));
        }
    }

    /// CARTERA-3a (F1 sombra): contrato de cableado por texto del host y
    /// prueba del formato de las líneas `[CARTERA]` (< 260 B, N/D para
    /// ausentes). Mismo patrón que `cableado_v7`: fuente propia con CRLF
    /// normalizado y código de producción antes de `#[cfg(test)]`.
    mod cableado_cartera {
        use crate::{linea_cartera_60s, lineas_cartera_arranque};

        const FUENTE_HOST: &str = include_str!("god_engine.rs");

        fn fuente() -> String {
            FUENTE_HOST.replace("\r\n", "\n")
        }

        /// Código de producción del host (sin el módulo de pruebas).
        fn produccion() -> String {
            let f = fuente();
            f.split_once("#[cfg(test)]\nmod tests {")
                .map(|(p, _)| p.to_string())
                .unwrap_or(f)
        }

        /// Texto entre la primera aparición de `desde` y la siguiente de `hasta`.
        fn tramo(desde: &str, hasta: &str) -> String {
            let f = produccion();
            let a = f
                .split_once(desde)
                .unwrap_or_else(|| panic!("ancla ausente: {desde}"))
                .1;
            a.split_once(hasta)
                .unwrap_or_else(|| panic!("ancla ausente: {hasta}"))
                .0
                .to_string()
        }

        #[test]
        fn cartera3a_suscripcion_asset_index_en_socket_mercado() {
            // La suscripción vive en `streams_del_host` (data-ingest): el host
            // consume `urls_feed` y despacha el frame en el lazo del consumidor.
            let rutas =
                include_str!("../../crates/data-ingest/src/rutas_feed.rs").replace("\r\n", "\n");
            assert!(
                rutas.contains("streams.push(STREAM_ASSET_INDEX.to_string())"),
                "!assetIndex@arr suscrito en la lista del host"
            );
            let p = produccion();
            assert!(
                p.contains("urls_feed("),
                "el host arma las URLs del feed con urls_feed"
            );
            // Despacho del frame en el lazo del consumidor de mercado.
            let despacho = tramo(
                "CARTERA-3a (F1 sombra): `!assetIndex@arr` del socket de mercado.",
                "let mut parsed_sym_opt = None;",
            );
            assert!(despacho.contains("assetIndex"));
            assert!(despacho.contains("CatalogoColateral::aplicar_frame_ws"));
            assert!(despacho.contains("recibido_ws"));
            assert!(!despacho.contains(".await"));
        }

        #[test]
        fn cartera3a_arranque_sobre_el_mismo_cuerpo_get_cuenta() {
            let p = produccion();
            assert!(
                p.contains("fetch_account_cartera_completa()"),
                "una sola petición de cuenta para las dos lecturas"
            );
            // `parse_account_cartera` corre dentro de esa misma petición
            // (executor.rs); el host observa la cartera con la lectura
            // adaptada y emite las líneas de arranque.
            assert!(p.contains("LecturaCartera::from(cuenta)"));
            assert!(p.contains("observar_cartera_rest"));
            assert!(p.contains("lineas_cartera_arranque"));
            // La lectura de cartera sale del MISMO cuerpo: no hay un segundo
            // GET de cuenta para la sombra.
            let arranque = tramo(
                "let lectura_cartera = token_arranque",
                "break (bal, obs.equity);",
            );
            assert_eq!(
                arranque.matches("fetch_account_cartera_completa").count(),
                1,
                "una sola llamada por intento de arranque"
            );
            assert!(
                !arranque.contains("fetch_account_lectura"),
                "el arranque debe usar el mismo GET de cuenta para cartera y saldo"
            );
            assert!(
                !arranque.contains("fapi/v2/account?"),
                "el host no arma otro GET de cuenta para la cartera"
            );
        }

        #[test]
        fn cartera3a_resinc_acoplada_en_su_propia_tarea() {
            let sombra = tramo(
                "El trabajador F1 conserva",
                "if let Some(freno) = freno_cartera.clone()",
            );
            assert!(sombra.contains("rt_handle.spawn(async move"));
            assert!(sombra.contains("rescatar_cartera_f1("));
            assert!(sombra.contains("executor.obtener_asset_index().await"));
            assert!(sombra.contains("confirmar.send(restauracion.as_ref()"));
            assert!(!sombra.contains("fetch_account"));
            let operativo = tramo("let mut pausa = ", "let mut productor_diario_imm =");
            assert!(operativo.contains("resincronizar_una_vez_f1_con_ticket("));
            assert!(operativo.contains("tx_lectura_f1.send("));
            let confirmacion = tramo("impl ConfirmacionRestF1 {", "fn suspend_symbol_until");
            assert!(confirmacion.contains("puente.ticket_rest_f1_vigente(self.sello)"));
            assert!(confirmacion.contains("pausa.fallo();"));
            let reintento = tramo(
                "Some(EstadoEntregaF1::Reintentar) =>",
                "puente_rs.plan_rest_f1(",
            );
            assert!(reintento.contains("espera = pausa.actual();"));
            assert!(reintento.contains("continue;"));
            assert!(!operativo.contains("resincronizar_cartera_una_vez("));
        }

        #[test]
        fn kill2_cartera_emite_solo_en_arranque_pulso_y_resinc_aceptada() {
            let p = produccion();
            assert_eq!(p.matches("emitir_cartera_update_tel(").count(), 2);
            let arranque = tramo("let srv_arr =", "emitir_cartera_update_tel(&puente_cuenta");
            assert!(arranque.contains("srv_margin_cartera"));
            let pulso = tramo(
                "if ultima_medida.elapsed()",
                "let d = puente_rs.tomar_diagnostico()",
            );
            assert!(pulso.contains("Duration::from_secs(60)"));
            assert!(pulso.contains("observacion_cartera_f1_en("));
            assert_eq!(pulso.matches("emitir_cartera_update_capturada(").count(), 2);
            assert!(pulso.contains("linea_cartera_60s"));
            let aceptada = tramo("Ok(foto) => {", "Err(e) => telemetry_server");
            assert_eq!(
                aceptada.matches("emitir_cartera_update_capturada(").count(),
                1
            );
            assert!(aceptada.contains("linea_cartera_60s"));
            let tick = tramo("CARTERA-3a (F1 sombra):", "let mut parsed_sym_opt = None;");
            let rama = tick
                .rsplit("memchr::memmem::find(&msg_bytes, b")
                .next()
                .expect("tick");
            assert!(!rama.contains("emitir_cartera_update_tel("));
        }

        #[test]
        fn cartera3a_flujos_externos_con_tranid_real() {
            let bloque = tramo(
                "CARTERA-3a (F1 sombra): el mismo income alimenta la",
                "// GLM-214 (H2)",
            );
            assert!(bloque.contains("es_flujo_externo"));
            assert!(bloque.contains("e.tran_id != 0"));
            assert!(bloque.contains("registrar_flujo_externo"));
            assert!(bloque.contains("&e.tran_id.to_string()"));
            assert!(bloque.contains("Some(e.time)"));
        }

        #[test]
        fn cartera3a_linea_60s_junto_a_veto_y_embudo_sin_tocarlos() {
            let p = produccion();
            assert!(p.contains("fn linea_cartera_60s("));
            // La línea hermana se emite en el mismo ciclo de 60 s que el veto.
            let ciclo = tramo(
                "if ultima_medida.elapsed() >= std::time::Duration::from_secs(60)",
                "let d = puente_rs.tomar_diagnostico();",
            );
            assert!(ciclo.contains("linea_cartera_60s"));
            // El literal de la línea vive en la función de formato.
            assert!(p.contains("\"[CARTERA] 60 s · mando=USDT_F1"));
            // [CAPITAL] veto y [EMBUDO] conservan su texto intacto.
            assert!(p.contains("[CAPITAL] veto del puente, 60 s"));
        }

        fn obs_cartera_prueba() -> execution_engine::puente_cuenta::ObservacionCartera {
            use execution_engine::puente_cuenta::{ActivoCarteraObs, ObservacionCartera};
            ObservacionCartera {
                equity: Some(123_456_789.12345678),
                completa: true,
                techo: Some(123_456_789.12345678),
                activos: vec![
                    ActivoCarteraObs {
                        activo: "USDT".to_string(),
                        saldo: 100_000.12345678,
                        upnl: -1_234.5,
                        equity_nativa: 98_765.62345678,
                        valor_usdt: Some(98_765.62345678),
                        precio_efectivo: Some(1.0),
                        marca_ms: Some(1_700_000_000_000),
                    },
                    ActivoCarteraObs {
                        activo: "BTC".to_string(),
                        saldo: 0.00000001,
                        upnl: f64::NAN,
                        equity_nativa: 0.00000001,
                        valor_usdt: Some(1.23456789e300),
                        precio_efectivo: Some(f64::INFINITY),
                        marca_ms: None,
                    },
                ],
                pnl_trading_acum: -987_654.321,
                reval_colateral_acum: 1.5e-9,
                flujo_externo_acum: 42.0,
                residuo_acum: Some(0.0),
                t0_ms: Some(1_700_000_000_000),
                saldo_cartera: Some(99_999.99999999),
                margen_libre_cartera: Some(88_888.88888888),
            }
        }

        fn cuenta_cartera_prueba() -> execution_engine::execution_evidence::CuentaCartera {
            use execution_engine::execution_evidence::{
                ActivoCartera, CuentaCartera, PosicionCartera,
            };
            CuentaCartera {
                activos: vec![ActivoCartera {
                    activo: "USDT".to_string(),
                    wallet_balance: Some(100_000.0),
                    unrealized_profit: Some(-1_234.5),
                    margin_balance: Some(99_000.0),
                    available_balance: Some(50_000.0),
                    margin_available: Some(40_000.0),
                    update_time: Some(1_700_000_000_000),
                }],
                posiciones: Some(vec![PosicionCartera {
                    simbolo: "BTCUSDT".to_string(),
                    position_side: Some("BOTH".to_string()),
                    position_amt: Some(0.5),
                    unrealized_profit: Some(-1_234.5),
                    margin_asset: Some("USDT".to_string()),
                    update_time: Some(1_700_000_000_000),
                }]),
                available_balance: Some(50_000.0),
                total_margin_balance: Some(123_400.0),
                margen_holgado: false,
                total_wallet_balance: Some(100_000.0),
                multi_assets_margin: Some(true),
            }
        }

        #[test]
        fn cartera3a_formato_lineas_acotadas_y_nombres_exactos() {
            let catalogo = execution_engine::colateral_index::CatalogoColateral::con_ventanas(
                std::time::Duration::from_secs(30),
                std::time::Duration::from_secs(30),
            );
            let obs = obs_cartera_prueba();
            let cuenta = cuenta_cartera_prueba();
            // Ancho máximo: f64 grandes, negativos, NaN e infinito -> N/D.
            let lineas = lineas_cartera_arranque(Some(&cuenta), Some(&obs), &catalogo);
            assert!(lineas.len() >= 3, "cabecera + activos + total");
            assert!(lineas[0].starts_with(
                "[CARTERA] arranque modo=multi estado=COMPLETA mando=USDT_F1 activos_act="
            ));
            assert!(lineas[0].contains("elegibles="));
            for l in &lineas {
                assert!(l.len() < 260, "línea {l} excede 260 B: {} B", l.len());
            }
            let por_activo: Vec<&String> = lineas
                .iter()
                .filter(|l| l.contains("[CARTERA] activo="))
                .collect();
            assert_eq!(por_activo.len(), 2);
            assert!(por_activo[0].contains("estado_precio=SIN_PRECIO"));
            assert!(por_activo[0].contains("colateral=si"));
            assert!(por_activo[1].contains("upnl_usdt=N/D"), "NaN -> N/D");
            assert!(por_activo[1].contains("precio_usdt=N/D"), "infinito -> N/D");
            let total = lineas.last().unwrap();
            assert!(total.starts_with("[CARTERA] total equity="));
            for campo in [
                "saldo=",
                "usdt=",
                "otros_elegibles=",
                "no_elegibles=",
                "upnl=",
                "srv_margin=",
                "div_srv_pct=",
            ] {
                assert!(total.contains(campo), "falta {campo} en {total}");
            }
            // Sin observación ni cuenta: todo N/D, nunca 0 inventado.
            let vacias = lineas_cartera_arranque(None, None, &catalogo);
            assert!(vacias[0].contains("estado=INCOMPLETA"));
            assert!(vacias[0].contains("modo=single"));
            assert!(vacias.last().unwrap().contains("equity=N/D"));
            assert!(vacias.last().unwrap().contains("div_srv_pct=N/D"));
            for l in &vacias {
                assert!(l.len() < 260);
            }
        }

        #[test]
        fn cartera3a_linea_60s_acotada_y_nombres_exactos() {
            let obs = obs_cartera_prueba();
            let l = linea_cartera_60s(Some(&obs), Some(123_400.0));
            assert!(l.starts_with("[CARTERA] 60 s · mando=USDT_F1 estado=COMPLETA"));
            for campo in [
                "eq=",
                "saldo=",
                "libre=",
                "usdt=",
                "otros=",
                "upnl=",
                "trading=",
                "reval=",
                "flujo=",
                "div_ws_rest=N/D",
                "div_srv=",
            ] {
                assert!(l.contains(campo), "falta {campo} en {l}");
            }
            assert!(l.len() < 260, "{} B", l.len());
            let vacia = linea_cartera_60s(None, None);
            assert!(vacia.contains("estado=INCOMPLETA"));
            assert!(vacia.contains("eq=N/D"));
            assert!(vacia.contains("div_srv=N/D"));
            assert!(vacia.len() < 260);
        }
    }
}

#[cfg(test)]
#[path = "god_engine/diagnostico_datos_tests.rs"]
mod diagnostico_datos_tests;

#[cfg(test)]
#[path = "god_engine/reloj_latencia_fixture.rs"]
mod reloj_latencia_fixture;
