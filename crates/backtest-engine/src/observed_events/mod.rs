//! Entrada observada versionada. Ningun evento se exporta a BinTick/TGMTICK1.
use std::io;
pub type Result<T> = io::Result<T>;
pub(crate) fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
pub(crate) fn require(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(bad(message)) }
}
mod book;
mod capture;
pub mod contract;
pub mod core_path;
pub mod history;
mod replay;
mod tgll;
pub mod training;
pub use book::Quote;
pub use capture::{SealedBundle, seal_bundle};
pub use replay::{EnginePath, Frozen, MacroRow, PriceContext, Replay, Sample, TraceCall};

#[cfg(test)]
mod tests;
