use std::{
    env, fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

/// TURBO_RUTAS indica un JSON privado fuera del proyecto. Ejemplo ficticio
/// `{"control":"D:/Taller","proyecto":"D:/Laboratorio","vista":"D:/Panel"}`.
pub struct Rutas {
    pub control: PathBuf,
    pub proyecto: PathBuf,
    pub vista: PathBuf,
}

impl Rutas {
    pub fn leer() -> io::Result<Self> {
        let ruta = env::var_os("TURBO_RUTAS")
            .map(PathBuf::from)
            .filter(|r| r.is_absolute())
            .ok_or_else(|| io::Error::other("TURBO_RUTAS debe indicar un archivo absoluto"))?;
        Self::de(&fs::read_to_string(ruta)?)
    }

    fn de(texto: &str) -> io::Result<Self> {
        let v: serde_json::Value = serde_json::from_str(texto.trim_start_matches('\u{feff}'))?;
        let ruta = |nombre: &str| {
            v[nombre]
                .as_str()
                .map(PathBuf::from)
                .filter(|r| r.is_absolute())
                .ok_or_else(|| io::Error::other(format!("falta la ruta absoluta de {nombre}")))
        };
        Ok(Self {
            control: ruta("control")?,
            proyecto: ruta("proyecto")?,
            vista: ruta("vista")?,
        })
    }
}

pub struct Config {
    pub capacity: u32,
    pub abundant: f64,
    pub minimum: f64,
    pub critical: f64,
    pub interval: Duration,
    pub idle: Duration,
    pub pool: String,
    /// Si puede cerrar al que se desboque cuando la memoria se acaba de verdad.
    /// Desactivado hasta que se autorice en la configuración local.
    pub close_runaways: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            capacity: 6,
            abundant: 6.0,
            minimum: 2.5,
            critical: 1.5,
            interval: Duration::from_secs(5),
            idle: Duration::from_secs(30),
            pool: "tg_trader_gemini_fichas".into(),
            close_runaways: false,
        }
    }
}

/// The legacy file contains a flat object with scalar values.
pub fn fields(document: &str) -> io::Result<impl Iterator<Item = io::Result<(&str, &str)>>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "se esperaba un objeto JSON plano",
        )
    };
    let body = document
        .trim_start_matches('\u{feff}')
        .trim()
        .strip_prefix('{')
        .and_then(|text| text.strip_suffix('}'))
        .ok_or_else(invalid)?;
    Ok(body
        .trim()
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .map(move |item| {
            let (key, value) = item.split_once(':').ok_or_else(invalid)?;
            let key = key
                .trim()
                .strip_prefix('"')
                .and_then(|text| text.strip_suffix('"'))
                .ok_or_else(invalid)?;
            Ok((key, value.trim()))
        }))
}

fn number<T: std::str::FromStr>(value: &str) -> io::Result<T> {
    value.parse().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("número inválido: {value}"),
        )
    })
}

impl Config {
    pub fn read(path: &Path) -> io::Result<Self> {
        let raw = match fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(error) => return Err(error),
        };
        Self::parse(&raw)
    }

    fn parse(raw: &str) -> io::Result<Self> {
        let mut config = Self::default();
        for field in fields(raw)? {
            let (key, value) = field?;
            match key {
                "fichas_max" => config.capacity = number(value)?,
                "ram_holgada_gib" => config.abundant = number(value)?,
                "ram_minima_gib" => config.minimum = number(value)?,
                "ram_critica_gib" => config.critical = number(value)?,
                "intervalo_s" => config.interval = Duration::from_secs(number(value)?),
                "reposo_s" => config.idle = Duration::from_secs(number(value)?),
                "cerrar_desbocados" => config.close_runaways = number(value)?,
                "nombre_pool" => {
                    config.pool = value
                        .strip_prefix('"')
                        .and_then(|text| text.strip_suffix('"'))
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "nombre_pool debe ser texto")
                        })?
                        .replace("\\\\", "\\");
                }
                _ => {}
            }
        }
        if config.capacity == 0
            || config.capacity > i32::MAX as u32
            || !config.abundant.is_finite()
            || !config.minimum.is_finite()
            || !config.critical.is_finite()
            || config.abundant <= config.minimum
            || config.minimum < 0.0
            || config.critical < 0.0
            || config.interval.is_zero()
            || config.idle.is_zero()
            || config.pool.is_empty()
            || config.pool.contains(['\0', '\n', '\r', '"'])
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "configuración de guardián inválida",
            ));
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn las_rutas_salen_del_archivo_privado() {
        let raiz = env::temp_dir();
        let mut v = serde_json::json!({
            "control": raiz.join("Taller"),
            "proyecto": raiz.join("Laboratorio"),
            "vista": raiz.join("Panel"),
        });
        let rutas = Rutas::de(&v.to_string()).unwrap();
        assert_eq!(rutas.vista, raiz.join("Panel"));
        assert_eq!(rutas.proyecto, raiz.join("Laboratorio"));
        assert_eq!(rutas.control, raiz.join("Taller"));
        v["vista"] = serde_json::json!("relativa");
        assert!(Rutas::de(&v.to_string()).is_err());
        assert!(Rutas::de("{}").is_err());
    }

    #[test]
    fn reads_legacy_values_and_defaults() {
        let c = Config::parse("\u{feff}{\"fichas_max\": 4, \"nombre_pool\": \"Local\\\\compilar\", \"intervalo_s\": 2}")
            .unwrap();
        assert_eq!(c.capacity, 4);
        assert_eq!(c.interval, Duration::from_secs(2));
        assert_eq!(c.pool, "Local\\compilar");
        assert_eq!(c.abundant, 6.0);
        assert!(!c.close_runaways);
        assert!(
            Config::parse("{\"cerrar_desbocados\": true}")
                .unwrap()
                .close_runaways
        );
    }

    #[test]
    fn rejects_impossible_threshold_and_zero_interval() {
        assert!(Config::parse("{\"ram_holgada_gib\": 2}").is_err());
        assert!(Config::parse("{\"intervalo_s\": 0}").is_err());
    }
}
