//! Despacho previo a casts. El espacio TGM/TGLL nunca cae al legado sin cabecera.
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFormat {
    LegacyRaw,
    Tick1,
    Synthetic1,
    Observed1,
    Event1,
    Tgll1,
}

pub fn probe_input_format(bytes: &[u8]) -> io::Result<InputFormat> {
    let format = match bytes.get(..8) {
        Some(b"TGMTICK1") => InputFormat::Tick1,
        Some(b"TGMSYNT1") => InputFormat::Synthetic1,
        Some(b"TGMOBS01") => InputFormat::Observed1,
        Some(b"TGMEVT01") => InputFormat::Event1,
        Some(b"TGLL0001") => InputFormat::Tgll1,
        _ if bytes.starts_with(b"TGM") || bytes.starts_with(b"TGL") => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cabecera TGM/TGLL desconocida o truncada",
            ));
        }
        _ => InputFormat::LegacyRaw,
    };
    Ok(format)
}

pub fn require_tick_input(bytes: &[u8]) -> io::Result<InputFormat> {
    match probe_input_format(bytes)? {
        f @ (InputFormat::LegacyRaw | InputFormat::Tick1 | InputFormat::Synthetic1) => Ok(f),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "el lector de ticks no soporta esta entrada observada",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unsupported_observed_input_rejected() {
        for magic in [
            b"TGMOBS01",
            b"TGMEVT01",
            b"TGLL0001",
            b"TGMOBS99",
            b"TGLL9999",
        ] {
            let mut bytes = vec![0; 40];
            bytes[..8].copy_from_slice(magic);
            assert!(require_tick_input(&bytes).is_err());
        }
        assert!(require_tick_input(b"TGM").is_err());
    }
    #[test]
    fn legacy_results_unchanged() {
        let raw = [0u8; 40];
        assert_eq!(require_tick_input(&raw).unwrap(), InputFormat::LegacyRaw);
        for (magic, expected) in [
            (b"TGMTICK1", InputFormat::Tick1),
            (b"TGMSYNT1", InputFormat::Synthetic1),
        ] {
            let mut bytes = magic.to_vec();
            bytes.extend_from_slice(&raw);
            assert_eq!(require_tick_input(&bytes).unwrap(), expected);
            assert_eq!(&bytes[8..], &raw);
        }
    }
}
