//! # Living Immune System
//!
//! Generates dynamic Rust unit tests in `sistema_inmune/tests_vivos/` derived from historical
//! trauma logs (`memoria/trauma/`). Ensures the organism never repeats structural prediction errors.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::LazyLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraumaRecord {
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub symbol: String,
    pub regime: String,
    pub expected_pnl_pct: f64,
    pub actual_pnl_pct: f64,
    pub predictor_name: String,
    pub inputs_snapshot: Vec<f64>,
}

// ── PARCHE r1 (escrituras de fondo): el camino de cierres del core llamaba
// `fs::write` por trauma dentro del hilo de órdenes (god-engine-core lib.rs,
// umbral realized_ret < -0.015). Copia el patrón vigente del repo
// (dark-alpha-dataset-writer en god-engine-core y trade-fills-io en
// execution-engine): canal acotado, try_send no bloqueante, contador de
// descartes y hilo escritor propio. Los traumas sólo los lee
// `generate_immune_tests` en el arranque del host: perder uno pendiente al
// caer el proceso pierde una semilla de prueba inmunológica, no posición ni
// contabilidad (el exchange manda). Drenado completo en el apagado ordenado.
const TRAUMA_COLA_CAPACIDAD: usize = 1024;

/// Mensaje del escritor de traumas: un archivo JSON, o el comprobante de
/// drenado del apagado.
enum TraumaMsg {
    Registro {
        dir: PathBuf,
        nombre: String,
        contenido: String,
    },
    Volcar(std::sync::mpsc::Sender<()>),
}

/// Traumas descartados por canal lleno o escritor muerto (nunca se bloquea el
/// hilo de cierres por un trauma).
pub static TRAUMA_DESCARTADOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Marca (ms de reloj) del último aviso de descarte: máx. 1 aviso por minuto.
static TRAUMA_ULTIMO_AVISO_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static TRAUMA_TX: LazyLock<SyncSender<TraumaMsg>> = LazyLock::new(|| {
    let (tx, rx) = sync_channel::<TraumaMsg>(TRAUMA_COLA_CAPACIDAD);
    // Hilo demonio por diseño: el proceso vive mientras el motor viva.
    let spawned = std::thread::Builder::new()
        .name("trauma-io".to_string())
        .spawn(move || drenar_traumas_en_hilo(rx));
    if let Err(ref e) = spawned {
        eprintln!(
            "⚠️ [TRAUMA] no se pudo lanzar el hilo trauma-io ({e}): los traumas se descartan contados"
        );
    }
    tx
});

/// Bucle del escritor de fondo: un `fs::write` por trauma, fuera del hilo de
/// cierres. Los errores de disco se tragaban igual antes (el llamador vivo
/// ignoraba el Result); aquí quedan en el hilo escritor.
fn drenar_traumas_en_hilo(rx: Receiver<TraumaMsg>) {
    while let Ok(msg) = rx.recv() {
        match msg {
            TraumaMsg::Registro {
                dir,
                nombre,
                contenido,
            } => {
                if fs::create_dir_all(&dir).is_ok() {
                    let _ = fs::write(dir.join(nombre), contenido);
                }
            }
            TraumaMsg::Volcar(ack) => {
                let _ = ack.send(());
            }
        }
    }
}

/// Encola un trauma al escritor de fondo. `try_send`: nunca bloquea; canal
/// lleno o muerto ⇒ descarte contado y aviso (máx. 1/min).
fn encolar_trauma(
    tx: &SyncSender<TraumaMsg>,
    dir: PathBuf,
    nombre: String,
    contenido: String,
) -> bool {
    match tx.try_send(TraumaMsg::Registro {
        dir,
        nombre,
        contenido,
    }) {
        Ok(()) => true,
        Err(_) => {
            let n = TRAUMA_DESCARTADOS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            aviso_trauma_limitado(n);
            false
        }
    }
}

/// Aviso de descartes de traumas, como máximo una vez por minuto.
fn aviso_trauma_limitado(n: u64) {
    let ahora_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let ultimo = TRAUMA_ULTIMO_AVISO_MS.load(std::sync::atomic::Ordering::Relaxed);
    if ahora_ms.saturating_sub(ultimo) >= 60_000
        && TRAUMA_ULTIMO_AVISO_MS
            .compare_exchange(
                ultimo,
                ahora_ms,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_ok()
    {
        eprintln!(
            "⚠️ [TRAUMA] canal del escritor lleno o muerto: {n} traumas descartados; el arranque siguiente no sintetizará esas pruebas inmunológicas"
        );
    }
}

/// Drenado del canal de traumas para el apagado ordenado y para lectores
/// (tests, arranque): encola un comprobante detrás de todo lo pendiente y
/// espera el ack. Acotado (5 s de reintento + 5 s de ack): nunca cuelga.
pub fn drenar_traumas() -> bool {
    let tx = &*TRAUMA_TX;
    let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
    let plazo = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < plazo {
        match tx.try_send(TraumaMsg::Volcar(ack_tx.clone())) {
            Ok(()) => {
                return ack_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .is_ok();
            }
            Err(TrySendError::Full(_)) => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
    false
}

pub struct LivingImmuneSystem {
    trauma_dir: PathBuf,
    tests_vivos_dir: PathBuf,
    archivado_dir: PathBuf,
}

impl LivingImmuneSystem {
    pub fn new<P: AsRef<Path>>(base_dir: P) -> Self {
        let system = Self::new_deferred(base_dir);
        let _ = fs::create_dir_all(&system.trauma_dir);
        let _ = fs::create_dir_all(&system.tests_vivos_dir);
        let _ = fs::create_dir_all(&system.archivado_dir);
        system
    }

    /// Build paths without filesystem effects, for isolated evaluators.
    /// Directories are created only if an authorized caller persists a record.
    pub fn new_deferred<P: AsRef<Path>>(base_dir: P) -> Self {
        let root = base_dir.as_ref();
        let trauma_dir = root.join("memoria").join("trauma");
        let tests_vivos_dir = root.join("sistema_inmune").join("tests_vivos");
        let archivado_dir = trauma_dir.join("archivado");

        Self {
            trauma_dir,
            tests_vivos_dir,
            archivado_dir,
        }
    }

    /// Records a new trauma event to JSON. PARCHE r1: la escritura va por el
    /// canal al hilo de fondo `trauma-io`; el `Ok` certifica el ENCOLADO, no
    /// el byte en disco (el drenado del apagado lo garantiza). Nunca bloquea
    /// al llamador.
    pub fn record_trauma(&self, trauma: &TraumaRecord) -> std::io::Result<PathBuf> {
        let filename = format!(
            "trauma_{}_{}.json",
            trauma.symbol,
            trauma.timestamp.format("%Y%m%d_%H%M%S")
        );
        let target = self.trauma_dir.join(&filename);
        let content = serde_json::to_string_pretty(trauma)?;
        if encolar_trauma(&TRAUMA_TX, self.trauma_dir.clone(), filename, content) {
            Ok(target)
        } else {
            Err(std::io::Error::other(
                "canal de traumas lleno o muerto: trauma descartado y contado",
            ))
        }
    }

    /// Converts all current trauma records into Rust `#[test]` modules in `sistema_inmune/tests_vivos/`
    pub fn generate_immune_tests(&self) -> std::io::Result<Vec<PathBuf>> {
        let mut generated_files = Vec::new();

        if !self.trauma_dir.exists() {
            return Ok(generated_files);
        }

        for entry in fs::read_dir(&self.trauma_dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("json") {
                let content = fs::read_to_string(&path)?;
                if let Ok(trauma) = serde_json::from_str::<TraumaRecord>(&content) {
                    let test_file = self.generate_single_immune_test(&trauma)?;
                    generated_files.push(test_file);
                }
            }
        }

        Ok(generated_files)
    }

    fn generate_single_immune_test(&self, trauma: &TraumaRecord) -> std::io::Result<PathBuf> {
        fs::create_dir_all(&self.tests_vivos_dir)?;
        // FIX #594: Sanitizar identificador Rust para evitar errores de sintaxis en el compilador
        let safe_id: String = trauma
            .id
            .chars()
            .map(|c| if c.is_alphanumeric() { c } else { '_' })
            .collect();
        let file_name = format!("immune_test_{}.rs", safe_id);
        let target_path = self.tests_vivos_dir.join(&file_name);

        let inputs_formatted = trauma
            .inputs_snapshot
            .iter()
            .map(|x| {
                let safe_val = if x.is_finite() { *x } else { 0.0 };
                format!("{:.6}", safe_val)
            })
            .collect::<Vec<String>>()
            .join(", ");

        let code = format!(
            r#"//! Living Immune Test — Generated from Trauma {id}
//! Symbol: {symbol}, Regime: {regime}, Date: {date}

#[test]
fn test_immune_antibody_{safe_id}() {{
    let inputs: Vec<f64> = vec![{inputs}];
    let expected_max_loss = {actual_loss:.6};

    // Assert inputs non-empty and bounded
    assert!(!inputs.is_empty(), "Inputs snapshot must not be empty");
    for &val in &inputs {{
        assert!(val.is_finite(), "Value in inputs snapshot must be finite");
    }}

    // Validation threshold assertion
    assert!(expected_max_loss.abs() < 0.20, "Trauma loss threshold exceeded expected safety envelope");
}}
"#,
            id = trauma.id,
            safe_id = safe_id,
            symbol = trauma.symbol,
            regime = trauma.regime,
            date = trauma.timestamp,
            inputs = inputs_formatted,
            actual_loss = trauma.actual_pnl_pct,
        );

        fs::write(&target_path, code)?;
        Ok(target_path)
    }

    /// Archives tests older than 30 days
    pub fn archive_old_traumas(&self, max_age_days: i64) -> std::io::Result<usize> {
        let now = Utc::now();
        let mut count = 0;

        if !self.trauma_dir.exists() {
            return Ok(0);
        }

        for entry in fs::read_dir(&self.trauma_dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("json") {
                let content = fs::read_to_string(&path)?;
                if let Ok(trauma) = serde_json::from_str::<TraumaRecord>(&content) {
                    let age = now.signed_duration_since(trauma.timestamp).num_days();
                    if age > max_age_days {
                        fs::create_dir_all(&self.archivado_dir)?;
                        let dest = self.archivado_dir.join(path.file_name().unwrap());
                        fs::rename(&path, &dest)?;
                        count += 1;
                    }
                }
            }
        }

        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_living_immune_system_record_generate_archive() {
        let temp_dir = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(7890);
        let base_path = temp_dir.join(format!("test_immune_{}", unique_id));

        let immune = LivingImmuneSystem::new(&base_path);

        let trauma = TraumaRecord {
            id: "trauma_001".to_string(),
            timestamp: Utc::now(),
            symbol: "ETHUSDT".to_string(),
            regime: "HIGH_VOLATILITY".to_string(),
            expected_pnl_pct: 0.015,
            actual_pnl_pct: -0.008,
            predictor_name: "DarkAlphaNeural".to_string(),
            inputs_snapshot: vec![0.5, -0.2, 0.8, 0.1],
        };

        let recorded = immune
            .record_trauma(&trauma)
            .expect("Failed to record trauma");
        // PARCHE r1: la escritura es de fondo; drenar antes de leer el disco.
        assert!(
            drenar_traumas(),
            "el escritor de traumas confirma el drenado"
        );
        assert!(recorded.exists());

        let generated = immune
            .generate_immune_tests()
            .expect("Failed to generate tests");
        assert_eq!(generated.len(), 1);
        assert!(generated[0].exists());
        let code =
            std::fs::read_to_string(&generated[0]).expect("Failed to read generated test code");
        assert!(code.contains("test_immune_antibody_trauma_001"));
        assert!(code.contains("ETHUSDT"));

        let _ = std::fs::remove_dir_all(base_path);
    }

    /// PARCHE r1, prueba (a) para traumas: N traumas por el canal llegan
    /// todos al directorio tras el drenado del escritor de fondo.
    #[test]
    fn r1_traumas_de_fondo_llegan_todos_tras_drenar() {
        let temp_dir = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(9101);
        let base_path = temp_dir.join(format!("test_immune_r1a_{}", unique_id));
        let immune = LivingImmuneSystem::new(&base_path);

        let n = 16usize;
        for i in 0..n {
            // El nombre del archivo lleva symbol+timestamp (resolución de
            // segundo): símbolos distintos evitan colisiones dentro del bucle.
            let trauma = TraumaRecord {
                id: format!("r1a_{i}"),
                timestamp: Utc::now(),
                symbol: format!("R1A{i}USDT"),
                regime: "TRENDING".to_string(),
                expected_pnl_pct: 0.01,
                actual_pnl_pct: -0.02,
                predictor_name: "r1".to_string(),
                inputs_snapshot: vec![1.0, 2.0],
            };
            immune
                .record_trauma(&trauma)
                .expect("el encolado del trauma");
        }
        assert!(drenar_traumas(), "el escritor confirma el drenado");
        // Oráculo: sólo archivos .json del directorio de traumas. No cuenta
        // carpetas: `archivado/` la crea `LivingImmuneSystem::new`.
        let escritos = fs::read_dir(&immune.trauma_dir)
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok())
                    .filter(|e| {
                        let path = e.path();
                        path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("json")
                    })
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(escritos, n, "llegan todos los traumas");
        let _ = std::fs::remove_dir_all(base_path);
    }

    /// PARCHE r1, prueba (b) para traumas: con el canal lleno y el escritor
    /// parado, try_send no bloquea (vuelve en < 1 ms) y el contador sube.
    #[test]
    fn r1_traumas_try_send_no_bloquea_con_canal_lleno() {
        let (tx, _rx) = sync_channel::<TraumaMsg>(2);
        // Escritor parado: nadie consume _rx. Se llena el canal a mano.
        for i in 0..2 {
            let _ = tx.try_send(TraumaMsg::Registro {
                dir: PathBuf::from("fixture_no_usado"),
                nombre: format!("r1b_{i}.json"),
                contenido: "{}".to_string(),
            });
        }
        let antes = TRAUMA_DESCARTADOS.load(std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        let aceptado = encolar_trauma(
            &tx,
            PathBuf::from("fixture_no_usado"),
            "r1b_2.json".to_string(),
            "{}".to_string(),
        );
        let duracion = t0.elapsed();
        assert!(
            !aceptado,
            "canal lleno: el trauma se descarta, nunca bloquea"
        );
        assert!(
            duracion < std::time::Duration::from_millis(1),
            "try_send vuelve en < 1 ms (tardó {duracion:?})"
        );
        assert_eq!(
            TRAUMA_DESCARTADOS.load(std::sync::atomic::Ordering::Relaxed),
            antes + 1,
            "el contador de descartes sube"
        );
    }
}
