//! Cuota lógica de la carpeta completa. Un único escritor y un ejecutor de un hilo.
use super::*;
use std::cell::Cell;

const TOTAL: u64 = 32_000_000_000;
const LIMITE: u64 = 32 * 1024 * 1024;
thread_local! {
    static RESTA: Cell<u64> = const { Cell::new(TOTAL) };
    #[cfg(test)]
    pub(super) static FALLO: Cell<&'static str> = const { Cell::new("") };
}
pub(super) fn reserva(n: u64) -> Resultado<()> {
    RESTA.set(
        RESTA
            .get()
            .checked_sub(n)
            .ok_or("sin sitio en la cuota total del repaso")?,
    );
    Ok(())
}
pub(super) fn inicia(raiz: &Path) -> Resultado<()> {
    RESTA.set(TOTAL);
    let mut carpetas = vec![raiz.to_owned()];
    while let Some(dir) = carpetas.pop() {
        for entrada in fs::read_dir(dir)? {
            let e = entrada?;
            let tipo = e.file_type()?;
            if tipo.is_dir() {
                carpetas.push(e.path());
            } else if tipo.is_file() {
                reserva(e.metadata()?.len())?;
            } else {
                return Err("enlace o archivo especial en el repaso".into());
            }
        }
    }
    Ok(())
}
pub(super) fn escribe(p: &Path, b: &[u8]) -> Resultado<()> {
    let n = b.len() as u64;
    let nombre = p.file_name().and_then(|s| s.to_str()).ok_or("sin nombre")?;
    if matches!(nombre, "repaso.jsonl" | "pares.csv" | "SESIONES.csv") && n > LIMITE
        || p.extension().is_some_and(|s| s == "json") && n > LIMITE / 2
    {
        return Err("salida demasiado grande para releer".into());
    }
    #[cfg(test)]
    if FALLO.get() == nombre {
        return Err(format!("sin sitio para {nombre}").into());
    }
    reserva(n)?;
    write_atomic(p, b)?;
    Ok(())
}
#[test]
fn cuota_incluye_lo_anterior() -> Resultado<()> {
    RESTA.set(10);
    reserva(7)?;
    assert!(reserva(4).is_err());
    reserva(3)?;
    RESTA.set(TOTAL);
    Ok(())
}
