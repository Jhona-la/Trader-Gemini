//! Conversion offline de TGLL0002 a TGLL0001 con publicacion sin reemplazo.

use super::{codec, decode_tgll2_strict, new_file};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Cursor, Read, Write},
    path::Path,
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
};

// One queued piece allows overlap while keeping backpressure on the decoder.
const QUEUED_CHUNKS: usize = 1;
const CHUNK_BYTES: usize = codec::VisitLimits::CAPTURE_IO_BUFFER_BYTES;

enum Packet {
    Bytes(Box<[u8]>),
    End,
}

struct PipeWriter(SyncSender<Packet>);

impl PipeWriter {
    fn send(&self, packet: Packet) -> io::Result<()> {
        #[cfg(test)]
        banco::observe_pending_send(&self.0, &packet);
        self.0
            .send(packet)
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "el codificador cerro el canal"))
    }
}

impl Write for PipeWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let len = bytes.len().min(CHUNK_BYTES);
        if len != 0 {
            self.send(Packet::Bytes(Box::from(&bytes[..len])))?;
        }
        Ok(len)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct PipeReader {
    rx: Option<Receiver<Packet>>,
    pending: Cursor<Box<[u8]>>,
}

impl PipeReader {
    fn new(rx: Receiver<Packet>) -> Self {
        Self {
            rx: Some(rx),
            pending: Cursor::default(),
        }
    }
}

impl Read for PipeReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let n = self.pending.read(out)?;
        if n != 0 {
            return Ok(n);
        }
        self.pending = Cursor::default();
        let Some(rx) = &self.rx else {
            return Ok(0);
        };
        match rx.recv() {
            Ok(Packet::Bytes(chunk)) => {
                self.pending = Cursor::new(chunk);
                self.pending.read(out)
            }
            Ok(Packet::End) => {
                self.rx = None;
                Ok(0)
            }
            Err(_) => Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "el lector cerro el canal sin verificar TGLL0002",
            )),
        }
    }
}

fn transcode(
    input: impl Read + Send,
    output: impl Write,
    params: codec::Params,
) -> io::Result<codec::Report> {
    let (tx, rx) = mpsc::sync_channel(QUEUED_CHUNKS);
    thread::scope(|scope| {
        let reader = thread::Builder::new().spawn_scoped(scope, move || {
            let mut writer = PipeWriter(tx);
            let report = decode_tgll2_strict(input, &mut writer)?;
            writer.send(Packet::End)?;
            Ok(report)
        })?;

        // encode owns the receiver. Its return (including unwind) wakes a
        // producer blocked in send before we join the decoding thread.
        let encoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            codec::encode(PipeReader::new(rx), output, params)
        }))
        .unwrap_or_else(|_| Err(io::Error::other("panico del codificador TGLL0001")));
        let decoded = reader
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("panico del lector TGLL0002")));

        let (d, e) = match (decoded, encoded) {
            (Ok(d), Ok(e)) => (d, e),
            (Err(d), Ok(_)) => return Err(d),
            (Ok(_), Err(e)) => return Err(e),
            (Err(d), Err(e)) => {
                let kind = if d.kind() == io::ErrorKind::BrokenPipe {
                    e.kind()
                } else {
                    d.kind()
                };
                return Err(io::Error::new(
                    kind,
                    format!("lector TGLL0002: {d}; escritor TGLL0001: {e}"),
                ));
            }
        };
        if (d.lines, d.raw_bytes, d.raw_sha256.as_str())
            != (e.lines, e.raw_bytes, e.raw_sha256.as_str())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "los informes del lector y el codificador difieren",
            ));
        }
        Ok(e)
    })
}

fn stage_and_publish(
    destination: &Path,
    write_tgll1: impl FnOnce(&mut File) -> io::Result<codec::Report>,
) -> io::Result<codec::Report> {
    match fs::symlink_metadata(destination) {
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "destino existente",
            ));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut name = destination
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "destino sin nombre"))?
        .to_os_string();
    name.push(format!(".{:016x}.retorno.partial", fastrand::u64(..)));
    let temporary = destination.with_file_name(name);
    let mut file = new_file(&temporary)?;
    let result = write_tgll1(&mut file).and_then(|report| {
        file.sync_all()?;
        Ok(report)
    });
    drop(file);

    // A same-directory hard link publishes a complete file or fails if the
    // name was claimed concurrently. rename may replace a destination.
    let result = result.and_then(|report| {
        fs::hard_link(&temporary, destination)?;
        Ok(report)
    });
    match (result, fs::remove_file(&temporary)) {
        (result, Ok(())) => result,
        (result, Err(cleanup)) => {
            let message = format!("no se pudo limpiar {}: {cleanup}", temporary.display());
            match result {
                Ok(_) => Err(io::Error::new(
                    cleanup.kind(),
                    format!("TGLL0001 completo publicado; {message}"),
                )),
                Err(e) => Err(io::Error::new(e.kind(), format!("{e}; {message}"))),
            }
        }
    }
}

pub(super) fn convert(
    input: &Path,
    destination: &Path,
    params: codec::Params,
) -> io::Result<codec::Report> {
    let source = File::open(input)?;
    stage_and_publish(destination, move |file| {
        transcode(source, BufWriter::new(file), params)
    })
}

#[cfg(test)]
mod banco;
