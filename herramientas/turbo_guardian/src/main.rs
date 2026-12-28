//! El guardián del PC: decide quién va primero en el procesador, la memoria y
//! el disco, y vigila que la memoria no se desborde. Uno solo para todo.
#![cfg_attr(windows, windows_subsystem = "windows")]
use std::{env, io, process::ExitCode};
use turbo_guardian::repasa;
#[cfg(windows)]
use turbo_guardian::{guardia, sonda, windows};

#[cfg(windows)]
#[global_allocator]
static HEAP: windows::WithReserve = windows::WithReserve;

const USO: &str = "turbo_guardian --activo | --sombra [--segundos 600] [--salida carpeta] | --mide-ahorro archivo.json | --repasa limite_gb techo_gb archivos.csv";

fn mal_pedido() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, USO)
}

#[cfg(windows)]
fn opciones(mut args: impl Iterator<Item = String>) -> io::Result<guardia::Opciones> {
    use std::time::Duration;

    let mut activo = None;
    let mut duracion = None;
    let mut salida = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--sombra" if activo.is_none() => activo = Some(false),
            "--activo" if activo.is_none() => activo = Some(true),
            "--segundos" if duracion.is_none() => {
                let segundos = args.next().and_then(|v| v.parse().ok());
                let segundos = segundos.filter(|&s| s > 0).ok_or_else(mal_pedido)?;
                duracion = Some(Duration::from_secs(segundos));
            }
            "--salida" if salida.is_none() => {
                salida = Some(args.next().ok_or_else(mal_pedido)?.into());
            }
            _ => return Err(mal_pedido()),
        }
    }
    let activo = activo.ok_or_else(mal_pedido)?;
    if !activo {
        duracion = duracion.or(Some(Duration::from_secs(600)));
    }
    Ok(guardia::Opciones {
        activo,
        duracion,
        salida,
    })
}

fn corre() -> io::Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--repasa") {
        return repasa::repasa(&args[1..]);
    }
    #[cfg(windows)]
    if let [pide, archivo] = &args[..]
        && pide == "--mide-ahorro"
    {
        let (normal, ahorro) = sonda::mide_ahorro()?;
        let json = format!("{{\"normal_us\":{normal:.2},\"ahorro_us\":{ahorro:.2}}}\n");
        return std::fs::write(archivo, json);
    }
    #[cfg(windows)]
    return guardia::corre(opciones(args.into_iter())?);
    #[cfg(not(windows))]
    Err(mal_pedido())
}

fn main() -> ExitCode {
    match corre() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("turbo_guardian: {error}");
            ExitCode::FAILURE
        }
    }
}
