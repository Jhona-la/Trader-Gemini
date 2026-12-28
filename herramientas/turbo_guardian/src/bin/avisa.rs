//! Avisa al celular cuando hay problemas en el portátil o en los proyectos.
#![cfg_attr(windows, windows_subsystem = "windows")]

use std::process::ExitCode;

#[cfg(windows)]
fn corre() -> std::io::Result<()> {
    use std::{env, io, time::Duration};
    use turbo_guardian::avisa::ronda::{self, Opciones};

    let args: Vec<_> = env::args_os().skip(1).collect();
    let opciones = match args.as_slice() {
        [carpeta] => Opciones {
            carpeta: carpeta.into(),
            ensayo: None,
        },
        [ensayo, segundos, carpeta] if ensayo == "--ensayo" => Opciones {
            carpeta: carpeta.into(),
            ensayo: Some(Duration::from_secs(
                segundos
                    .to_str()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::other("los segundos no son un número"))?,
            )),
        },
        _ => return Err(io::Error::other("avisa [--ensayo segundos] carpeta")),
    };
    match turbo_guardian::windows::only_one("avisa")? {
        Some(_unico) => ronda::corre(opciones),
        None => Ok(()),
    }
}

#[cfg(not(windows))]
fn corre() -> std::io::Result<()> {
    Err(std::io::Error::other("sólo corre en Windows"))
}

fn main() -> ExitCode {
    match corre() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("avisa: {error}");
            ExitCode::FAILURE
        }
    }
}
