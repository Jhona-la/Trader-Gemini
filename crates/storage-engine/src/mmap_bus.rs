use memmap2::{MmapMut, MmapOptions};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{__m128i, _mm_set_epi64x, _mm_stream_si128};
use std::cell::UnsafeCell;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Un frame de telemetría de 64 bytes (1 cache line exacto)
/// repr(C) fixes this process ABI layout; it does not guarantee persistence,
/// a portable wire format, atomic publication, or interprocess consistency.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct TelemetryFrame {
    pub timestamp_ns: u64, // 8 bytes
    pub subsystem_id: u8,  // 1 byte (Ej: 0 = Risk, 1 = ML, 2 = Execution, 3 = OS Memory)
    pub frame_type: u8,    // 1 byte (Ej: 0 = Base, 1 = Tensor State, 2 = Quant Stats, 3 = OS Meta)
    pub padding: [u8; 2],  // 2 bytes
    /// CERT-M6-H01 — SEQLOCK por frame: escritor marca seq impar antes de
    /// modificar el slot y seq par al commit; lector descarta si seq cambió
    /// o quedó impar (frame rasgado en reuso de slot). Vive en bytes 12-15
    /// (bits 32-63 de meta_u64), antes padding muerto.
    pub seq: u32, // 4 bytes (total 16)
    pub payload: [f64; 6], // 48 bytes (total 64). Multiplexado según frame_type.
}

/// Feedback de autoevolución: predicción ML vs resultado real.
/// Consumido por online_daemon para el Shadow Forest.
pub const SUBSYSTEM_TENSOR_PREDICTOR: u8 = 12;
pub const FRAME_PREDICTION_VS_REALITY: u8 = 30;

/// Writer global lazy: el hot path del god-engine escribe frames de
/// predicción-vs-realidad sin construir el bus cada tick.
static GLOBAL_TELEMETRY_WRITER: std::sync::OnceLock<Option<MmapTelemetryBus>> =
    std::sync::OnceLock::new();

/// Inicializa el bus global (llamar UNA vez al arranque desde god_engine).
pub fn init_global_telemetry(path: &str) {
    GLOBAL_TELEMETRY_WRITER.get_or_init(|| {
        let bus = MmapTelemetryBus::new(path).ok()?;
        // Sólo el arranque del productor global abre una generación, no cada apertura.
        bus.cabecera().generacion.fetch_add(1, Ordering::AcqRel);
        Some(bus)
    });
}

/// #23: Escribe predicción-vs-realidad con el vector completo de 6 variables microestructurales
/// al bus global (si inicializado). No-op si el bus no existe (compatible con tests y
/// backtests sin telemetría).
pub fn write_prediction_vs_reality_ext(
    ml_prob: f64,
    is_long: bool,
    net_pnl_pct: f64,
    atr_pct: f64,
    obi: f64,
    hurst: f64,
) {
    if let Some(Some(bus)) = GLOBAL_TELEMETRY_WRITER.get() {
        bus.write_trace(
            SUBSYSTEM_TENSOR_PREDICTOR,
            FRAME_PREDICTION_VS_REALITY,
            [
                ml_prob,
                if is_long { 1.0 } else { 0.0 },
                obi,
                net_pnl_pct,
                atr_pct,
                hurst,
            ],
        );
    }
}

const RING_CAPACITY: usize = 1_000_000; // ~64 MB
const HEADER_SIZE: usize = 64; // Guardamos metadatos atómicos al principio

// Segunda palabra del encabezado reservado de 64 B. El cursor conserva su posición.
#[repr(C)]
struct Cabecera {
    cabeza: AtomicUsize,
    generacion: AtomicUsize,
}

/// Legacy best-effort mmap telemetry. No picosecond/lock-free guarantee is
/// certified here; the concurrent publication protocol remains under audit.
pub struct MmapTelemetryBus {
    mmap: UnsafeCell<MmapMut>,
}

unsafe impl Send for MmapTelemetryBus {}
unsafe impl Sync for MmapTelemetryBus {}

impl MmapTelemetryBus {
    /// Inicializa o abre el archivo mapeado en memoria (RAM transparente sobre SSD).
    pub fn new<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file_size = HEADER_SIZE + (RING_CAPACITY * std::mem::size_of::<TelemetryFrame>());

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;

        let metadata = file.metadata()?;
        // XXX / FMT-233: never zero existing evidence to "repair" a partial
        // file. Only an empty/new file can be initialized by this legacy API.
        if metadata.len() > 0 && metadata.len() < file_size as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "incomplete telemetry file: preserve it and recover explicitly",
            ));
        }
        if metadata.len() == 0 {
            file.set_len(file_size as u64)?;
            // Pre-fault the file with zeros to prevent allocation latencies during runtime
            file.write_all(&vec![0; file_size])?;
            file.flush()?;
        }

        let mmap = unsafe { MmapOptions::new().map_mut(&file)? };

        Ok(Self {
            mmap: UnsafeCell::new(mmap),
        })
    }

    /// Obtiene una referencia a los punteros atómicos en el header
    #[inline(always)]
    fn cabecera(&self) -> &Cabecera {
        // El mapa está alineado a página y new garantiza HEADER_SIZE bytes.
        unsafe {
            let mmap = &*self.mmap.get();
            &*mmap.as_ptr().cast::<Cabecera>()
        }
    }

    /// Reserve a slot and write a trace. This is not a durable economic commit;
    /// volatile/SIMD accesses do not by themselves certify atomic publication.
    #[inline(always)]
    pub fn write_trace(&self, subsystem: u8, frame_type: u8, payload: [f64; 6]) {
        // FIX #658: Sanitizar finitud de los flotantes en payload
        let mut safe_payload = payload;
        for p in &mut safe_payload {
            if !p.is_finite() {
                *p = 0.0;
            }
        }

        let head = &self.cabecera().cabeza;
        // Atomic fetch_add reserves a unique slot in the ring buffer across all concurrent threads
        let slot_idx = head.fetch_add(1, Ordering::AcqRel);
        let current_idx = slot_idx % RING_CAPACITY;

        let timestamp_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);

        unsafe {
            let mmap = &mut *self.mmap.get();
            let base_ptr = mmap.as_mut_ptr().add(HEADER_SIZE);
            let frame_ptr = (base_ptr as *mut TelemetryFrame).add(current_idx);

            // CERT-M6-H01 — El truco "commit al final" (FIX #1002) NO ordena
            // non-temporal stores: sin fence intermedio, el lector podía ver
            // chunk1 (commit) ANTES que el payload — frame rasgado invisible
            // al filtro timestamp != 0. Seqlock clásico por frame:
            //   (1) invalidate  → seq IMPAR visible,
            //   (2) payload,
            //   (3) commit      → seq PAR + timestamp/meta.
            // Lector: seq par e igual antes/después ⇒ frame íntegro.
            let seq_ptr = (frame_ptr as *mut u8).add(12) as *const u32;
            let seq_begin = seq_ptr.read_volatile() | 1; // impar SIEMPRE
            let seq_end = seq_begin.wrapping_add(1); // par
            let meta_base = (subsystem as u64) | ((frame_type as u64) << 8);

            // FASE XLII: Zero-Latency Telemetry (Non-Temporal Store)
            // Evitamos golpear el Caché L1/L2 del procesador usando intrínsecos SIMD
            #[cfg(target_arch = "x86_64")]
            {
                let ptr = frame_ptr as *mut __m128i;

                // (1) INVALIDATE: chunk1 con seq impar — el slot queda "en obra".
                let chunk1_odd = _mm_set_epi64x(
                    (meta_base | ((seq_begin as u64) << 32)) as i64,
                    timestamp_ns as i64,
                );
                _mm_stream_si128(ptr, chunk1_odd);
                // CRITICAL: seq impar debe ser visible ANTES del payload —
                // los NT stores entre sí NO están ordenados (núcleo de M6-H01).
                std::arch::x86_64::_mm_sfence();

                // (2) PAYLOAD: chunks 2-4 [f64; 6] (bits IEEE-754 exactos).
                let payload_ptr = safe_payload.as_ptr();
                let chunk2 = _mm_set_epi64x(
                    payload_ptr.add(1).read().to_bits() as i64,
                    payload_ptr.read().to_bits() as i64,
                );
                _mm_stream_si128(ptr.add(1), chunk2);

                let chunk3 = _mm_set_epi64x(
                    payload_ptr.add(3).read().to_bits() as i64,
                    payload_ptr.add(2).read().to_bits() as i64,
                );
                _mm_stream_si128(ptr.add(2), chunk3);

                let chunk4 = _mm_set_epi64x(
                    payload_ptr.add(5).read().to_bits() as i64,
                    payload_ptr.add(4).read().to_bits() as i64,
                );
                _mm_stream_si128(ptr.add(3), chunk4);

                // (3) COMMIT: timestamp + metadata + seq par.
                let chunk1_commit = _mm_set_epi64x(
                    (meta_base | ((seq_end as u64) << 32)) as i64,
                    timestamp_ns as i64,
                );
                _mm_stream_si128(ptr, chunk1_commit);
                std::arch::x86_64::_mm_sfence();
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let seq_mut = (frame_ptr as *mut u8).add(12) as *mut u32;
                seq_mut.write_volatile(seq_begin);
                std::sync::atomic::fence(Ordering::Release);
                let frame = TelemetryFrame {
                    timestamp_ns,
                    subsystem_id: subsystem,
                    frame_type,
                    padding: [0; 2],
                    seq: seq_end,
                    payload: safe_payload,
                };
                std::ptr::write_volatile(frame_ptr, frame);
                std::sync::atomic::fence(Ordering::Release);
            }
        }
    }
}

#[derive(Default)]
pub struct LoteTelemetria {
    pub tramas: Vec<TelemetryFrame>,
    /// Intervalo de transporte [inicio, fin). Su longitud no equivale a etiquetas perdidas.
    pub omitidas: std::ops::Range<usize>,
    pub generacion: usize,
    pub reinicio: bool,
    pub en_curso: bool,
}

/// Legacy reader of the telemetry ring. Work scales with the attempted batch;
/// cached mapping avoids reopening a valid file on every poll, not all I/O.
pub struct MmapTelemetryReader {
    mmap: Option<memmap2::Mmap>,
    path: std::path::PathBuf,
    last_read_idx: usize,
    generacion: Option<usize>,
}

impl MmapTelemetryReader {
    /// Abre el archivo mapeado en memoria en modo SÓLO LECTURA.
    // Infallible construction; open/format errors are retried and reported by read.
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        let path_buf = path.as_ref().to_path_buf();
        let mmap = Self::open_mmap(&path_buf).ok();
        Self {
            mmap,
            path: path_buf,
            last_read_idx: 0,
            generacion: None,
        }
    }

    fn open_mmap(path: &std::path::Path) -> std::io::Result<memmap2::Mmap> {
        #[cfg(windows)]
        use std::os::windows::fs::OpenOptionsExt;

        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(windows)]
        opts.share_mode(3); // FILE_SHARE_READ | FILE_SHARE_WRITE

        let file = opts.open(path)?;
        // XXX / FMT-231: mapping an empty file can succeed on a platform;
        // dereferencing its header is still invalid. Check before mapping.
        Self::validate_len(file.metadata()?.len())?;
        unsafe { MmapOptions::new().map(&file) }
    }

    fn validate_len(len: u64) -> std::io::Result<()> {
        let required = HEADER_SIZE + RING_CAPACITY * std::mem::size_of::<TelemetryFrame>();
        if len < required as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "incomplete telemetry header/ring",
            ));
        }
        Ok(())
    }

    /// Attempts a bounded batch from the legacy ring; not a lossless journal.
    /// Cached mapping avoids handle churn, but batch work is not constant time.
    /// LXXXXIV (B-M3 del barrido F6): avanza el cursor de lectura al HEAD
    /// actual SIN ingerir nada. Para SESIONES NUEVAS del consumidor: el bus
    /// persiste su head entre corridas y un lector que arranque en 0
    /// re-ingiere hasta MAX_BATCH_READ frames de sesiones ANTERIORES ya
    /// aprendidos — duplicación sistemática del dataset (contaminación, no
    /// anticipación: los frames son completos y pasados). Con esto, la
    /// primera lectura de una sesión devuelve sólo lo escrito desde su
    /// arranque.
    pub fn skip_to_head(&mut self) -> std::io::Result<usize> {
        if self.mmap.is_none() {
            self.mmap = Some(Self::open_mmap(&self.path)?);
        }
        let mmap = match &self.mmap {
            Some(m) => m,
            None => return Ok(0),
        };
        Self::validate_len(mmap.len() as u64)?;
        let cabecera = unsafe { &*mmap.as_ptr().cast::<Cabecera>() };
        self.generacion = Some(cabecera.generacion.load(Ordering::Acquire));
        let current_head = cabecera.cabeza.load(Ordering::Acquire);
        let saltado = current_head.saturating_sub(self.last_read_idx);
        self.last_read_idx = current_head;
        Ok(saltado)
    }

    pub fn read_latest_frames(&mut self) -> std::io::Result<LoteTelemetria> {
        if self.mmap.is_none() {
            // Absence/corruption is not an observed empty batch. Keep None
            // on failure so the next call can retry after external recovery.
            self.mmap = Some(Self::open_mmap(&self.path)?);
        }

        let mmap = match &self.mmap {
            Some(m) => m,
            None => return Err(std::io::ErrorKind::NotFound.into()),
        };

        // Validate the actual mapping too, before constructing ANY header
        // reference. This does not authorize concurrent truncation/replacement
        // or certify the legacy volatile publication protocol.
        Self::validate_len(mmap.len() as u64)?;
        let cabecera = unsafe { &*mmap.as_ptr().cast::<Cabecera>() };
        let generacion = cabecera.generacion.load(Ordering::Acquire);
        let current_head = cabecera.cabeza.load(Ordering::Acquire);
        let retroceso = current_head < self.last_read_idx;
        if retroceso {
            self.last_read_idx = 0;
        }
        const MAX_BATCH_READ: usize = 10_000;
        let inicio = self.last_read_idx;
        self.last_read_idx = inicio.max(current_head.saturating_sub(MAX_BATCH_READ));
        let omitidas = inicio..self.last_read_idx;
        let mut frames = Vec::new();
        let ring_ptr = unsafe { mmap.as_ptr().add(HEADER_SIZE).cast::<TelemetryFrame>() };

        while self.last_read_idx < current_head {
            let slot = self.last_read_idx % RING_CAPACITY;

            // CERT-M6-H01 — validación seqlock: el frame sólo es íntegro si
            // seq estaba PAR (escritor no en medio) y NO cambió durante la
            // copia (reuso de slot por wraparound del anillo). El filtro
            // timestamp != 0 (FIX #602) SOLO cubría slots jamás inicializados,
            // no tearing en reuso.
            let integro = unsafe {
                let frame_ptr = ring_ptr.add(slot);
                let seq_ptr = (frame_ptr as *const u8).add(12) as *const u32;
                let seq_before = seq_ptr.read_volatile();
                let frame = std::ptr::read_volatile(frame_ptr);
                let seq_after = seq_ptr.read_volatile();
                if (seq_before & 1) == 0 && seq_before == seq_after && frame.timestamp_ns != 0 {
                    Some(frame)
                } else {
                    None
                }
            };

            match integro {
                Some(frame) => {
                    frames.push(frame);
                    self.last_read_idx += 1;
                }
                None => {
                    // TRIAJE B (GLM 105) — STOP-AT-FIRST-INVALID: el slot está
                    // reservado (seq impar, escritor mid-commit) o torn. El
                    // cursor NO lo consume: cuando el escritor commitee, el
                    // PRÓXIMO ciclo lo lee — la pérdida permanente se vuelve
                    // latencia de un ciclo. (Antes el cursor avanzaba igual y
                    // el frame commiteado después se perdía para siempre para
                    // esta instancia — pérdida SISTEMÁTICA en el dataset del
                    // Shadow Forest, que consume este bus cada 500 ms.)
                    //
                    // LIVENESS garantizada por el clamp MAX_BATCH_READ de
                    // arriba: si el backlog supera 10_000 frames (escritor
                    // muerto mid-write incluido), el cursor salta a
                    // head−10_000 — el slot atascado queda atrás y el lector
                    // sigue la corriente. Dentro de un backlog ≤ 10_000,
                    // esperar al commit del escritor es lo correcto.
                    break;
                }
            }
        }

        let reinicio = retroceso
            || self.generacion.is_some_and(|g| g != generacion)
            || cabecera.generacion.load(Ordering::Acquire) != generacion;
        self.generacion = Some(generacion);
        Ok(LoteTelemetria {
            tramas: frames,
            omitidas,
            generacion,
            reinicio,
            en_curso: self.last_read_idx < current_head,
        })
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn lxxxxiv_skip_to_head_salta_sin_ingerir() {
        // B-M3: sesion nueva no re-ingiere lo previo. El contrato usa el
        // mismo path de archivo temporal del resto de tests del modulo.
        let dir = std::env::temp_dir().join(format!("mmap_bm3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mmap");
        let _ = std::fs::remove_file(&path);
        {
            let bus = MmapTelemetryBus::new(&path).unwrap();
            bus.write_trace(12, 30, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            bus.write_trace(12, 30, [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        }
        let mut lector = MmapTelemetryReader::new(&path);
        let saltados = lector.skip_to_head().unwrap();
        assert!(
            saltados >= 2,
            "debe saltar al menos los 2 frames escritos: {saltados}"
        );
        let frames = lector.read_latest_frames().unwrap().tramas;
        assert!(
            frames.is_empty(),
            "tras skip, la lectura sin escritas nuevas debe ser vacia: {}",
            frames.len()
        );
        let _ = std::fs::remove_file(&path);
    }

    use super::*;

    // Ids de prueba con los valores de las constantes retiradas en RET-43a
    // (sólo las usaban estos tests): los frames escritos no cambian.
    const SUBSYSTEM_RISK_KELLY: u8 = 0;
    const SUBSYSTEM_TENSOR_ML: u8 = 1;
    const SUBSYSTEM_QUANT_MATH: u8 = 2;
    const FRAME_TYPE_TENSOR_ENTROPY: u8 = 10;
    const FRAME_TYPE_BAYESIAN_PROB: u8 = 11;
    const FRAME_TYPE_HURST_EXPONENT: u8 = 12;

    #[test]
    fn test_mmap_telemetry_bus_write_and_read() {
        let temp_dir = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(12345);
        let path = temp_dir.join(format!("test_mmap_bus_{}.dat", unique_id));

        {
            let bus = MmapTelemetryBus::new(&path).expect("Failed to create mmap bus");
            bus.write_trace(
                SUBSYSTEM_RISK_KELLY,
                FRAME_TYPE_BAYESIAN_PROB,
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            );
            bus.write_trace(
                SUBSYSTEM_TENSOR_ML,
                FRAME_TYPE_TENSOR_ENTROPY,
                [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            );
        }

        {
            let mut reader = MmapTelemetryReader::new(&path);
            let frames = reader
                .read_latest_frames()
                .expect("Failed to read frames")
                .tramas;
            assert_eq!(frames.len(), 2);
            assert_eq!(frames[0].subsystem_id, SUBSYSTEM_RISK_KELLY);
            assert_eq!(frames[0].payload[0], 1.0);
            assert_eq!(frames[1].subsystem_id, SUBSYSTEM_TENSOR_ML);
            assert_eq!(frames[1].payload[0], 0.5);
            drop(reader);
        }

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_mmap_telemetry_bus_nan_payload_sanitization() {
        let temp_dir = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(54321);
        let path = temp_dir.join(format!("test_mmap_bus_nan_{}.dat", unique_id));

        {
            let bus = MmapTelemetryBus::new(&path).expect("Failed to create mmap bus");
            bus.write_trace(
                SUBSYSTEM_QUANT_MATH,
                FRAME_TYPE_HURST_EXPONENT,
                [f64::NAN, f64::INFINITY, -f64::INFINITY, 0.75, 10.0, 20.0],
            );
        }

        {
            let mut reader = MmapTelemetryReader::new(&path);
            let frames = reader
                .read_latest_frames()
                .expect("Failed to read frames")
                .tramas;
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].payload[0], 0.0); // Sanitized NaN -> 0.0
            assert_eq!(frames[0].payload[1], 0.0); // Sanitized Inf -> 0.0
            assert_eq!(frames[0].payload[2], 0.0); // Sanitized -Inf -> 0.0
            assert_eq!(frames[0].payload[3], 0.75);
            drop(reader);
        }

        let _ = std::fs::remove_file(path);
    }

    /// CERT-M6-H01 — regresión del seqlock: un slot con seq IMPAR (escritor
    /// a mitad de update, estado que el filtro timestamp != 0 dejaba pasar
    /// como frame "válido" con payload viejo) DEBE ser descartado por el
    /// lector. Y un frame comprometido correctamente lleva seq PAR.
    #[test]
    fn test_mmap_seqlock_discards_torn_frames() {
        let temp_dir = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(99999);
        let path = temp_dir.join(format!("test_mmap_seqlock_{}.dat", unique_id));

        {
            let bus = MmapTelemetryBus::new(&path).expect("Failed to create mmap bus");
            bus.write_trace(
                SUBSYSTEM_RISK_KELLY,
                FRAME_TYPE_BAYESIAN_PROB,
                [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
            );
            bus.write_trace(SUBSYSTEM_TENSOR_ML, FRAME_TYPE_TENSOR_ENTROPY, [9.9; 6]);

            // Simular escritor interrumpido en el slot 1: seq impar in-place
            // (segundo mapping del mismo archivo, mismo mecanismo que un
            // segundo proceso escritor).
            let corruptor = MmapTelemetryBus::new(&path).expect("Failed to reopen mmap bus");
            unsafe {
                let mmap = &*corruptor.mmap.get();
                let base_ptr = mmap.as_ptr().add(HEADER_SIZE) as *const u8;
                let seq_ptr =
                    base_ptr.add(1 * std::mem::size_of::<TelemetryFrame>() + 12) as *mut u32;
                let cur = seq_ptr.read_volatile();
                assert_eq!(cur % 2, 0, "frame comprometido debe tener seq PAR");
                seq_ptr.write_volatile(cur | 1); // escritor "congelado" a mitad
            }
        }

        {
            let mut reader = MmapTelemetryReader::new(&path);
            let frames = reader
                .read_latest_frames()
                .expect("Failed to read frames")
                .tramas;
            // Slot 0 íntegro; slot 1 rasgado (seq impar) → descartado.
            // (GLM 105: con stop-at-first-invalid el cursor se DETIENE en el
            // slot 1 — el frame rasgado sigue sin pasar; sólo cambia que el
            // slot no se consume.)
            assert_eq!(frames.len(), 1, "frame rasgado NO debe pasar el lector");
            assert_eq!(frames[0].subsystem_id, SUBSYSTEM_RISK_KELLY);
            assert_eq!(frames[0].seq % 2, 0);
            assert_eq!(frames[0].payload[0], 1.5);
            drop(reader);
        }

        let _ = std::fs::remove_file(path);
    }

    /// TRIAJE B (GLM 105) — LIVENESS del stop-at-first-invalid: un slot
    /// congelado (escritor muerto mid-write) NO clava al lector para
    /// siempre. La garantía la da el clamp MAX_BATCH_READ: cuando el
    /// backlog supera 10_000 frames, el cursor salta a head−10_000 y el
    /// slot atascado queda atrás. Protocolo REAL con write_trace.
    #[test]
    fn triaje_b_liveness_clamp_supera_slot_congelado() {
        let temp_dir = std::env::temp_dir();
        let unique_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or(std::time::Duration::from_secs(42))
            .as_nanos();
        let path = temp_dir.join(format!("test_mmap_valvula_{}.dat", unique_id));

        {
            let bus = MmapTelemetryBus::new(&path).expect("crear bus");
            bus.write_trace(SUBSYSTEM_RISK_KELLY, FRAME_TYPE_BAYESIAN_PROB, [1.5; 6]);
            // Congelar el slot 0: escritor "muerto" a mitad de escritura.
            let corruptor = MmapTelemetryBus::new(&path).expect("reabrir bus");
            unsafe {
                let mmap = &*corruptor.mmap.get();
                let base_ptr = mmap.as_ptr().add(HEADER_SIZE) as *const u8;
                let seq_ptr = base_ptr.add(12) as *mut u32;
                let cur = seq_ptr.read_volatile();
                seq_ptr.write_volatile(cur | 1);
            }
            // El lector se DETIENE en el slot congelado (backlog pequeño).
            let mut reader = MmapTelemetryReader::new(&path);
            let primera = reader.read_latest_frames().expect("primera lectura").tramas;
            assert!(primera.is_empty(), "slot congelado: nada íntegro aún");
            // El escritor vivo sigue: backlog > MAX_BATCH_READ (10_000).
            let viviente = MmapTelemetryBus::new(&path).expect("reabrir vivo");
            for _ in 0..10_200 {
                viviente.write_trace(SUBSYSTEM_TENSOR_ML, FRAME_TYPE_TENSOR_ENTROPY, [9.9; 6]);
            }
            // La lectura NO se cuelga: el clamp salta el slot congelado y
            // entrega los frames recientes de la corriente viva.
            let frames = reader
                .read_latest_frames()
                .expect("lectura post-burst")
                .tramas;
            assert!(
                !frames.is_empty(),
                "el clamp rescata al lector del slot congelado"
            );
            assert!(frames.len() <= 10_000, "lote acotado: {}", frames.len());
            for f in &frames {
                assert_eq!(
                    f.subsystem_id, SUBSYSTEM_TENSOR_ML,
                    "sólo corriente viva; el congelado (RISK_KELLY) no puede estar"
                );
            }
            // El cursor alcanzó la cabeza: sin cuelgue residual.
            let segunda = reader.read_latest_frames().expect("segunda lectura").tramas;
            assert!(segunda.is_empty(), "cursor en cabeza: nada nuevo");
        }

        let _ = std::fs::remove_file(path);
    }
}
