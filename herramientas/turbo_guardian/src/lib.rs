//! Piezas compartidas por el guardián de recursos y los avisos al celular.
// Fuera de Windows sólo sirven las cuentas y `--repasa`.
#![cfg_attr(not(windows), allow(dead_code))]

pub mod avisa;
pub mod config;
pub mod crecen;
pub mod desborde;
pub mod guion;
pub mod informe;
pub mod lista;
pub mod memoria;
pub mod nacen;
pub mod policy;
pub mod repasa;
pub mod sonda;
pub mod telemetry;

#[cfg(windows)]
pub mod guardia;
#[cfg(windows)]
pub mod pool;
#[cfg(windows)]
pub mod windows;
