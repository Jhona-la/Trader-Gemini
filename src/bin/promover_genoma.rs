use quantum_arena::genome_store::{current_env, Coherencia, GenomeEnvelope};
use std::ffi::OsStr;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

const USO: &str = "Uso: promover_genoma --origen <env> [--motivo <texto>] | --archivo <ruta> --motivo <texto> | --solo-comprobar [env]. --archivo no repara un active.json o active.bin presente pero corrupto; un destino sin par se promueve igual";

fn texto<'a>(valor: &'a OsStr, argumento: &str) -> Result<&'a str, String> {
    valor
        .to_str()
        .ok_or_else(|| format!("{argumento} debe ser texto UTF-8"))
}

fn comprobar(env: &str) -> Result<(), String> {
    match GenomeEnvelope::comprobar_entorno(env)? {
        Coherencia::Coherente => writeln!(io::stdout().lock(), "{env}: Coherente")
            .map_err(|e| format!("no se pudo escribir el resultado: {e}")),
        Coherencia::Incoherente { detalle } => Err(format!("{env}: Incoherente ({detalle})")),
        Coherencia::SoloUno => Err(format!("{env}: SoloUno")),
    }
}

fn ejecutar() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let promoted = match args.as_slice() {
        [op] if op == "--solo-comprobar" => return comprobar(&current_env()?),
        [op, env] if op == "--solo-comprobar" => return comprobar(texto(env, "entorno")?),
        [op, env] if op == "--origen" => {
            GenomeEnvelope::promote_across_env(texto(env, "--origen")?, "promocion manual")
        }
        [op, env, flag, reason] if op == "--origen" && flag == "--motivo" => {
            GenomeEnvelope::promote_across_env(texto(env, "--origen")?, texto(reason, "--motivo")?)
        }
        [op, path, flag, reason] if op == "--archivo" && flag == "--motivo" => {
            GenomeEnvelope::promote_from_file(Path::new(path), texto(reason, "--motivo")?)
        }
        _ => return Err(USO.to_string()),
    }?;
    writeln!(
        io::stdout().lock(),
        "Promovido genoma de generacion {}",
        promoted.generation
    )
    .map_err(|e| format!("no se pudo escribir el resultado: {e}"))
}

fn main() -> ExitCode {
    match ejecutar() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            ExitCode::FAILURE
        }
    }
}
