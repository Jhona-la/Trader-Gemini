//! Vigila el portátil y los proyectos y avisa cuando aún se puede intervenir.
//! El guardián y `cuida_disco` se encargan de actuar.

pub mod libro;
pub mod ritmo;
pub mod senales;

#[cfg(windows)]
pub mod canal;
#[cfg(windows)]
pub mod casa;
#[cfg(windows)]
pub mod ronda;

/// Un minuto, en milisegundos: todas las horas van en milisegundos UTC.
pub const MINUTO: u64 = 60_000;
pub const HORA: u64 = 60 * MINUTO;

/// Cuánto tiempo, como se dice hablando: «40 segundos», «12 minutos», «2 h 10 min», «3 días».
pub fn tiempo(ms: u64) -> String {
    let s = ms / 1000;
    let (min, h) = (s.div_ceil(60), s / 3600);
    match s {
        0..=89 => format!("{s} segundos"),
        90..=5_399 => format!("{min} minutos"),
        5_400..=172_799 => match s % 3600 / 60 {
            0 => format!("{h} h"),
            m => format!("{h} h {m} min"),
        },
        _ => format!("{} días", s / 86_400),
    }
}
