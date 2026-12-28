use crate::{config::fields, lista::Fila};
use std::{
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

const LIMIT: u64 = 512 * 1024;
pub const GIB: f64 = 1_073_741_824.0;

/// La hora del PC, y el día pegado para los nombres de archivo.
#[cfg(not(windows))]
pub fn fecha() -> (String, String) {
    ("2026-12-27T00:00:00".into(), "20261227".into())
}

#[cfg(windows)]
pub fn fecha() -> (String, String) {
    use windows_sys::Win32::{Foundation::SYSTEMTIME, System::SystemInformation::GetLocalTime};
    let mut t: SYSTEMTIME = unsafe { std::mem::zeroed() };
    unsafe { GetLocalTime(&mut t) };
    (
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
            t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond
        ),
        format!("{:04}{:02}{:02}", t.wYear, t.wMonth, t.wDay),
    )
}

pub fn json_text(text: &str) -> String {
    let mut result = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            c if c.is_control() => {
                use fmt::Write;
                let _ = write!(result, "\\u{:04x}", c as u32);
            }
            c => result.push(c),
        }
    }
    result.push('"');
    result
}

pub fn replace_json(path: &Path, content: &str) -> io::Result<()> {
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&temporary, content)?;
    fs::rename(temporary, path)
}

pub struct Events {
    path: PathBuf,
    file: Option<File>,
    bytes: u64,
}

fn append(path: &Path) -> io::Result<File> {
    OpenOptions::new().append(true).create(true).open(path)
}

impl Events {
    pub fn new(dir: &Path) -> io::Result<Self> {
        let path = dir.join("eventos.log");
        let file = append(&path)?;
        let bytes = file.metadata()?.len();
        Ok(Self {
            path,
            file: Some(file),
            bytes,
        })
    }

    pub fn log(&mut self, message: fmt::Arguments<'_>) -> io::Result<()> {
        let line = format!("{} {message}\n", fecha().0);
        if self.bytes + line.len() as u64 > LIMIT {
            self.file.take();
            for (source, destination) in [
                (
                    self.path.with_extension("log.2"),
                    self.path.with_extension("log.3"),
                ),
                (
                    self.path.with_extension("log.1"),
                    self.path.with_extension("log.2"),
                ),
                (self.path.clone(), self.path.with_extension("log.1")),
            ] {
                match fs::rename(source, destination) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            self.file = Some(append(&self.path)?);
            self.bytes = 0;
        }
        self.file.as_mut().unwrap().write_all(line.as_bytes())?;
        self.bytes += line.len() as u64;
        Ok(())
    }
}

#[derive(Default)]
pub struct Compilation {
    pub cargo: usize,
    pub rustc: usize,
    pub rustc_sum: f64,
    pub rustc_max: f64,
    pub linkers: usize,
}

impl Compilation {
    pub fn observe(processes: &[Fila]) -> Self {
        let mut out = Self::default();
        for p in processes {
            match p.nombre.as_str() {
                "cargo" | "cargo-nextest" => out.cargo += 1,
                "rustc" => {
                    out.rustc += 1;
                    let gib = p.en_ram as f64 / GIB;
                    out.rustc_sum += gib;
                    out.rustc_max = out.rustc_max.max(gib);
                }
                "rust-lld" | "lld-link" | "link" => out.linkers += 1,
                _ => {}
            }
        }
        out
    }
}

pub struct Peaks {
    since: String,
    min_free: f64,
    rustc_max_count: usize,
    rustc_max_total: f64,
    rustc_max_one: f64,
    low_seconds: f64,
}

impl Peaks {
    pub fn read(path: &Path) -> Self {
        let mut peaks = Self {
            since: fecha().0,
            min_free: 999.0,
            rustc_max_count: 0,
            rustc_max_total: 0.0,
            rustc_max_one: 0.0,
            low_seconds: 0.0,
        };
        if let Ok(raw) = fs::read_to_string(path)
            && let Ok(pairs) = fields(&raw)
        {
            for (key, value) in pairs.flatten() {
                match key {
                    "desde" => peaks.since = value.trim_matches('"').into(),
                    "ram_libre_min_gib" => peaks.min_free = value.parse().unwrap_or(peaks.min_free),
                    "rustc_simultaneos" => peaks.rustc_max_count = value.parse().unwrap_or(0),
                    "rustc_total_gib" => peaks.rustc_max_total = value.parse().unwrap_or(0.0),
                    "rustc_uno_gib" => peaks.rustc_max_one = value.parse().unwrap_or(0.0),
                    "minutos_bajo_minima" => {
                        peaks.low_seconds = value.parse::<f64>().unwrap_or(0.0) * 60.0
                    }
                    _ => {}
                }
            }
        }
        peaks
    }

    pub fn update(&mut self, free: f64, compile: &Compilation, low: bool, elapsed: f64) {
        self.min_free = self.min_free.min(free);
        self.rustc_max_count = self.rustc_max_count.max(compile.rustc);
        self.rustc_max_total = self.rustc_max_total.max(compile.rustc_sum);
        self.rustc_max_one = self.rustc_max_one.max(compile.rustc_max);
        if low {
            self.low_seconds += elapsed;
        }
    }

    pub fn write(&self, path: &Path) -> io::Result<()> {
        replace_json(
            path,
            &format!(
                "{{\"desde\":{},\"rustc_simultaneos\":{},\"rustc_total_gib\":{:.2},\"rustc_uno_gib\":{:.2},\"ram_libre_min_gib\":{:.2},\"minutos_bajo_minima\":{:.4}}}\n",
                json_text(&self.since),
                self.rustc_max_count,
                self.rustc_max_total,
                self.rustc_max_one,
                self.min_free,
                self.low_seconds / 60.0
            ),
        )
    }
}

pub fn csv(path: &Path, header: &str, line: fmt::Arguments<'_>) -> io::Result<()> {
    let mut file = append(path)?;
    if file.metadata()?.len() == 0 {
        writeln!(file, "{header}")?;
    }
    writeln!(file, "{line}")
}
