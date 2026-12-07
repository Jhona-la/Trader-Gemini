use super::*;
use crate::{cli_retorno_tgll, tgll2};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const PARAMS: codec::Params = codec::Params {
    zstd_level: 3,
    window_log: 18,
    // Small enough to exercise multiple codec blocks in the synthetic case.
    block_raw_bytes: 24,
};
const FIRST_ROW: &[u8] = b"{\"v\":\"0001\"}\r\n";
const MIDDLE_ROW: &[u8] = b"{\"v\":\"0002\"}\n";
const LAST_ROW: &[u8] = b"{\"v\":3}";
const TRAILING_BYTES: &[u8] = b"extra";

struct CaseDir(PathBuf);

impl CaseDir {
    fn new() -> Self {
        let dir =
            std::env::temp_dir().join(format!("captura-v2-retorno-{:016x}", fastrand::u64(..)));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn assert_entries(&self, expected: &[&str]) {
        let mut actual: Vec<_> = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        actual.sort();
        let mut expected: Vec<_> = expected
            .iter()
            .map(|&name| std::ffi::OsString::from(name))
            .collect();
        expected.sort();
        assert_eq!(actual, expected);
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        // Private synthetic directory created by this case.
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture() -> (Vec<u8>, Vec<u8>) {
    let raw = [FIRST_ROW, MIDDLE_ROW, LAST_ROW].concat();
    let mut tgll2 = Vec::new();
    tgll2::encode(raw.as_slice(), &mut tgll2).unwrap();
    (raw, tgll2)
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn retorno_materializado_igual_byte_a_byte_y_receta() {
    let dir = CaseDir::new();
    let (raw, packed) = fixture();
    let input = dir.path("entrada.tgll2");
    let plain = dir.path("control.jsonl");
    let control = dir.path("control.tgll");
    let output = dir.path("flujo.tgll");
    fs::write(&input, &packed).unwrap();

    let d = decode_tgll2_strict(File::open(&input).unwrap(), new_file(&plain).unwrap()).unwrap();
    let m = codec::encode(
        File::open(&plain).unwrap(),
        new_file(&control).unwrap(),
        PARAMS,
    )
    .unwrap();
    cli_retorno_tgll(&[
        input.to_str().unwrap().to_owned(),
        output.to_str().unwrap().to_owned(),
        format!("zstd_level={}", PARAMS.zstd_level),
        format!("window_log={}", PARAMS.window_log),
        format!("block_raw_bytes={}", PARAMS.block_raw_bytes),
    ])
    .unwrap();

    let materialized = fs::read(&plain).unwrap();
    assert_eq!(materialized, raw);
    let a = fs::read(&control).unwrap();
    let b = fs::read(&output).unwrap();
    assert_eq!(a, b);
    assert_eq!(hash(&a), hash(&b));
    let mut decoded_again = Vec::new();
    codec::decode(b.as_slice(), &mut decoded_again).unwrap();
    assert_eq!(decoded_again, raw);

    let raw_sha = hash(&raw);
    for (rows, bytes, sha) in [
        (d.lines, d.raw_bytes, d.raw_sha256),
        (m.lines, m.raw_bytes, m.raw_sha256),
    ] {
        assert_eq!(rows as usize, [FIRST_ROW, MIDDLE_ROW, LAST_ROW].len());
        assert_eq!(bytes as usize, raw.len());
        assert_eq!(sha, raw_sha);
    }
    println!(
        "tgll2_sha256={} raw_sha256={} tgll1_sha256={} receta={PARAMS:?}",
        hash(&packed),
        raw_sha,
        hash(&b),
    );
    dir.assert_entries(&[
        "entrada.tgll2",
        "control.jsonl",
        "control.tgll",
        "flujo.tgll",
    ]);
}

#[test]
fn retorno_rechaza_cola_extra_y_elimina_provisional() {
    let dir = CaseDir::new();
    let (raw, mut packed) = fixture();
    packed.extend_from_slice(TRAILING_BYTES);

    // Negative control: the permissive decoder accepts the verified prefix.
    let mut loose = Vec::new();
    tgll2::decode(packed.as_slice(), &mut loose).unwrap();
    assert_eq!(loose, raw);

    let input = dir.path("entrada.tgll2");
    let output = dir.path("flujo.tgll");
    fs::write(&input, packed).unwrap();
    let err = convert(&input, &output, PARAMS)
        .err()
        .expect("cola extra aceptada");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("datos despues de la cola"));
    dir.assert_entries(&["entrada.tgll2"]);
}

struct FailAfterMagic<'a>(&'a mut File, bool);

impl Write for FailAfterMagic<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.1 {
            return Err(io::Error::other("fallo de escritor inyectado"));
        }
        self.0.write_all(bytes)?;
        self.1 = true;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

#[test]
fn retorno_error_del_escritor_post_cabecera_limpia() {
    let dir = CaseDir::new();
    let (_, packed) = fixture();
    let output = dir.path("flujo.tgll");
    let err = stage_and_publish(&output, |file| {
        let result = transcode(packed.as_slice(), FailAfterMagic(&mut *file, false), PARAMS);
        assert_eq!(file.metadata()?.len(), codec::MAGIC.len() as u64);
        result
    })
    .err()
    .expect("fallo de escritor ignorado");
    assert!(err.to_string().contains("fallo de escritor inyectado"));
    dir.assert_entries(&[]);
}

#[test]
fn retorno_preserva_destino_previo_y_destino_creado_durante_conversion() {
    let dir = CaseDir::new();
    let (_, packed) = fixture();
    let input = dir.path("entrada.tgll2");
    let output = dir.path("flujo.tgll");
    let concurrent = dir.path("concurrente.tgll");
    let sentinel = b"contenido que pertenece al operador";
    fs::write(&input, &packed).unwrap();
    fs::write(&output, sentinel).unwrap();
    assert_eq!(
        convert(&input, &output, PARAMS).err().unwrap().kind(),
        io::ErrorKind::AlreadyExists,
    );
    assert_eq!(fs::read(&output).unwrap(), sentinel);

    let err = stage_and_publish(&concurrent, |file| {
        let report = transcode(packed.as_slice(), file, PARAMS)?;
        new_file(&concurrent)?.write_all(sentinel)?;
        Ok(report)
    })
    .err()
    .expect("destino concurrente reemplazado");
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&concurrent).unwrap(), sentinel);
    dir.assert_entries(&["entrada.tgll2", "flujo.tgll", "concurrente.tgll"]);
}

#[test]
fn retorno_contrapresion_y_desconexion() {
    let (tx, rx) = mpsc::sync_channel(QUEUED_CHUNKS);
    let mut writer = PipeWriter(tx);
    let large = vec![b'a'; CHUNK_BYTES + 1];
    let pushed = writer.write(&large).unwrap();
    assert_eq!(pushed, CHUNK_BYTES);
    for _ in 1..QUEUED_CHUNKS {
        writer.write_all(b"llena").unwrap();
    }
    assert!(matches!(
        writer.0.try_send(Packet::End),
        Err(mpsc::TrySendError::Full(Packet::End))
    ));

    let reader = PipeReader::new(rx);
    thread::scope(|scope| {
        let (started_tx, started_rx) = mpsc::sync_channel(0);
        let (done_tx, done_rx) = mpsc::channel();
        let producer = scope.spawn(move || {
            started_tx.send(()).unwrap();
            done_tx.send(writer.write_all(b"sobrante")).unwrap();
        });
        started_rx.recv().unwrap();
        assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        drop(reader);
        assert_eq!(
            done_rx.recv().unwrap().unwrap_err().kind(),
            io::ErrorKind::BrokenPipe,
        );
        producer.join().unwrap();
    });
}

const LARGE_PARAMS: codec::Params = codec::Params {
    block_raw_bytes: CHUNK_BYTES / 4,
    ..PARAMS
};
const ROW_PAYLOAD: usize = 4096;
const FIRST_BLOCK_ROWS: usize = (QUEUED_CHUNKS + 1) * CHUNK_BYTES / ROW_PAYLOAD + 1;
const CASE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

fn large_fixture() -> (Vec<u8>, Vec<u8>, usize) {
    let mut rng = fastrand::Rng::with_seed(0);
    let mut raw = Vec::new();
    for _ in 0..FIRST_BLOCK_ROWS + 1 {
        raw.extend_from_slice(b"{\"v\":\"");
        raw.extend((0..ROW_PAYLOAD).map(|_| rng.u8(b'a'..=b'z')));
        raw.extend_from_slice(b"\"}\n");
    }
    let (packed, second_block) = tgll2::encode_two_blocks_for_return_bank(&raw, FIRST_BLOCK_ROWS);
    (raw, packed, second_block)
}

#[test]
fn retorno_cruza_un_mib_sin_jsonl_en_disco() {
    let dir = CaseDir::new();
    let (raw, packed, second_block) = large_fixture();
    assert!(raw.len() > CHUNK_BYTES);
    let source = dir.path("entrada.tgll2");
    let destination = dir.path("flujo.tgll");
    fs::write(&source, &packed).unwrap();

    let mut control = Vec::new();
    codec::encode(raw.as_slice(), &mut control, LARGE_PARAMS).unwrap();
    let report = convert(&source, &destination, LARGE_PARAMS).unwrap();
    let published = fs::read(&destination).unwrap();
    let raw_sha = hash(&raw);
    assert_eq!(published, control);
    assert_eq!(report.lines as usize, FIRST_BLOCK_ROWS + 1);
    assert_eq!(report.raw_bytes as usize, raw.len());
    assert_eq!(report.raw_sha256, raw_sha);
    println!(
        "large_return rows={} raw_bytes={} raw_sha256={} tgll2_bytes={} \
         second_block_offset={} tgll2_sha256={} tgll1_bytes={} tgll1_sha256={}",
        report.lines,
        raw.len(),
        raw_sha,
        packed.len(),
        second_block,
        hash(&packed),
        published.len(),
        hash(&published),
    );
    dir.assert_entries(&["entrada.tgll2", "flujo.tgll"]);
}

fn within_deadline(case: impl FnOnce() + Send + 'static) {
    let (done_tx, done_rx) = mpsc::channel();
    let worker = thread::spawn(move || {
        case();
        done_tx.send(()).unwrap();
    });
    assert_ne!(
        done_rx.recv_timeout(CASE_TIMEOUT),
        Err(mpsc::RecvTimeoutError::Timeout),
        "el retorno no termino dentro de {CASE_TIMEOUT:?}",
    );
    worker.join().unwrap();
}

struct EofAfterPayload {
    payload: Option<mpsc::Receiver<u64>>,
    observed: mpsc::Sender<u64>,
}

impl Read for EofAfterPayload {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if !out.is_empty() {
            if let Some(payload) = self.payload.take() {
                let bytes = payload
                    .recv_timeout(CASE_TIMEOUT)
                    .map_err(io::Error::other)?;
                assert!(bytes > codec::MAGIC.len() as u64);
                self.observed.send(bytes).map_err(io::Error::other)?;
            }
        }
        Ok(0)
    }
}

struct SignalAfterPayload<'a> {
    file: &'a mut File,
    notify: Option<mpsc::Sender<u64>>,
}

impl Write for SignalAfterPayload<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file.write_all(bytes)?;
        if let Some(notify) = &self.notify {
            let len = self.file.metadata()?.len();
            if len > codec::MAGIC.len() as u64 {
                notify.send(len).map_err(io::Error::other)?;
                self.notify = None;
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[test]
fn retorno_truncado_en_segundo_bloque_con_provisional_activo() {
    let (_, packed, second_block) = large_fixture();
    within_deadline(move || {
        let dir = CaseDir::new();
        let destination = dir.path("flujo.tgll");
        let cut = second_block + 1; // Keep just the first byte of the second block header.
        let (payload_tx, payload_rx) = mpsc::channel();
        let (eof_tx, eof_rx) = mpsc::channel();
        let input = (&packed[..cut]).chain(EofAfterPayload {
            payload: Some(payload_rx),
            observed: eof_tx,
        });
        let err = stage_and_publish(&destination, |file| {
            let err = transcode(
                input,
                SignalAfterPayload { file: &mut *file, notify: Some(payload_tx) },
                LARGE_PARAMS,
            )
            .err()
            .expect("TGLL2 truncado aceptado");
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
            let message = err.to_string();
            assert!(message.contains("lector TGLL0002:"), "{message}");
            assert!(message.contains("escritor TGLL0001: el lector cerro el canal sin verificar TGLL0002"), "{message}");
            let bytes = file.metadata()?.len();
            let before_eof = eof_rx.try_recv().expect("no se libero el EOF del segundo bloque");
            assert!(bytes >= before_eof && before_eof > codec::MAGIC.len() as u64);
            assert_eq!(fs::symlink_metadata(&destination).unwrap_err().kind(), io::ErrorKind::NotFound);
            let mut entries = fs::read_dir(&dir.0)?;
            let provisional = entries.next().expect("falta provisional")?;
            assert!(provisional.file_name().to_string_lossy().ends_with(".retorno.partial"));
            assert_eq!(fs::metadata(provisional.path())?.len(), bytes);
            assert!(entries.next().is_none());
            println!("midstream_eof second_block_offset={second_block} cut={cut} before_eof_bytes={before_eof} staged_bytes={bytes} final_absent=true error={err}");
            Err(err)
        })
        .err()
        .expect("se publico un retorno truncado");
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        dir.assert_entries(&[]);
    });
}

struct FullProbe {
    remaining: usize,
    notify: mpsc::Sender<()>,
}

thread_local! {
    static FULL_PROBE: std::cell::RefCell<Option<FullProbe>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn observe_pending_send(tx: &SyncSender<Packet>, waiting: &Packet) {
    FULL_PROBE.with_borrow_mut(|probe| {
        let Some(armed) = probe.as_mut() else { return };
        if armed.remaining != 0 {
            armed.remaining -= 1;
            return;
        }
        // The encoder is still writing MAGIC. There has been no receive.
        // Full returns the probe packet, so the production send remains pending.
        assert!(matches!(waiting, Packet::Bytes(_)));
        assert!(matches!(
            tx.try_send(Packet::End),
            Err(mpsc::TrySendError::Full(Packet::End))
        ));
        probe.take().unwrap().notify.send(()).unwrap();
    });
}

struct ProbedInput<'a> {
    packed: &'a [u8],
    probe: Option<FullProbe>,
}

impl Read for ProbedInput<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if let Some(probe) = self.probe.take() {
            FULL_PROBE.with_borrow_mut(|slot| *slot = Some(probe));
        }
        self.packed.read(out)
    }
}

const INJECTED_ERROR: &str = "fallo de escritor con envio pendiente";

struct FailOnFull<'a> {
    file: &'a mut File,
    full: mpsc::Receiver<()>,
    wrote_prefix: bool,
}

impl Write for FailOnFull<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if !self.wrote_prefix {
            assert_eq!(bytes, codec::MAGIC.as_slice());
            self.file.write_all(&bytes[..1])?;
            self.wrote_prefix = true;
            return Ok(1);
        }
        self.full
            .recv_timeout(CASE_TIMEOUT)
            .map_err(io::Error::other)?;
        Err(io::Error::other(INJECTED_ERROR))
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[test]
fn retorno_fallo_del_escritor_desbloquea_envio_pendiente() {
    let (_, packed, _) = large_fixture();
    within_deadline(move || {
        let start = std::time::Instant::now();
        let dir = CaseDir::new();
        let destination = dir.path("flujo.tgll");
        let (full_tx, full_rx) = mpsc::channel();
        let err = stage_and_publish(&destination, |file| {
            let result = transcode(
                ProbedInput {
                    packed: &packed,
                    probe: Some(FullProbe {
                        remaining: QUEUED_CHUNKS,
                        notify: full_tx,
                    }),
                },
                FailOnFull {
                    file: &mut *file,
                    full: full_rx,
                    wrote_prefix: false,
                },
                LARGE_PARAMS,
            );
            assert_eq!(file.metadata()?.len(), 1);
            assert_eq!(
                fs::symlink_metadata(&destination).unwrap_err().kind(),
                io::ErrorKind::NotFound
            );
            result
        })
        .err()
        .expect("el fallo del escritor publico el retorno");
        assert_eq!(err.kind(), io::ErrorKind::Other);
        let message = err.to_string();
        assert!(
            message.contains("lector TGLL0002: el codificador cerro el canal"),
            "{message}"
        );
        assert!(
            message.contains(&format!("escritor TGLL0001: {INJECTED_ERROR}")),
            "{message}"
        );
        dir.assert_entries(&[]);
        println!(
            "writer_failure queue_full=true send_failed=true elapsed={:?} final_absent=true error={err}",
            start.elapsed()
        );
    });
}

#[test]
fn retorno_cli_rechaza_bloque_cero_y_acepta_flags_validos() {
    let dir = CaseDir::new();
    let (_, packed) = fixture();
    let source = dir.path("entrada.tgll2");
    let destination = dir.path("flujo.tgll");
    fs::write(&source, packed).unwrap();
    let mut args = [
        source.to_str().unwrap().to_owned(),
        destination.to_str().unwrap().to_owned(),
        format!("zstd_level={}", PARAMS.zstd_level),
        format!("window_log={}", PARAMS.window_log),
        "block_raw_bytes=0".to_owned(),
    ];
    let err = cli_retorno_tgll(&args).expect_err("la CLI acepto block_raw_bytes=0");
    assert_eq!(err.to_string(), "block_raw_bytes debe ser mayor que cero");
    dir.assert_entries(&["entrada.tgll2"]);
    *args.last_mut().unwrap() = format!("block_raw_bytes={}", PARAMS.block_raw_bytes);
    cli_retorno_tgll(&args).unwrap();
    dir.assert_entries(&["entrada.tgll2", "flujo.tgll"]);
}

#[test]
fn retorno_lectura_consumidor_con_oraculo_independiente() {
    let dir = CaseDir::new();
    let (raw, tgll2) = fixture();
    let source = dir.path("entrada.tgll2");
    let destination = dir.path("flujo.tgll");
    fs::write(&source, &tgll2).unwrap();
    convert(&source, &destination, PARAMS).unwrap();
    let tgll1 = fs::read(&destination).unwrap();
    let rows = [FIRST_ROW, MIDDLE_ROW, LAST_ROW];
    let expected = (rows.len() as u64, raw.len() as u64, hash(&raw));
    for packed in [&tgll1, &tgll2] {
        let mut decoded = Vec::new();
        let got = crate::decode_cli_input(packed.as_slice(), &mut decoded).unwrap();
        assert_eq!(got, expected);
        assert_eq!(decoded, raw);
    }

    let max_line = rows.iter().map(|row| row.len()).max().unwrap();
    let mut decoded = Vec::new();
    let got = codec::visit_file(
        &destination,
        codec::VisitLimits::capture(max_line, CHUNK_BYTES),
        |row| {
            decoded.extend_from_slice(row);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!((got.lines, got.raw_bytes, got.raw_sha256), expected);
    assert_eq!(decoded, raw);
    let err = codec::visit_file(
        &destination,
        codec::VisitLimits::capture(max_line - 1, CHUNK_BYTES),
        |_| Ok(()),
    )
    .err()
    .expect("el consumidor ignoro el limite de linea");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    dir.assert_entries(&["entrada.tgll2", "flujo.tgll"]);
}
