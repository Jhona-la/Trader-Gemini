//! Qué guion corre un intérprete, para poder decir «powershell vigila.ps1» y
//! no sólo «powershell». Del resto de la orden no se guarda nada: puede llevar
//! claves.

const INTERPRETES: &[&str] = &[
    "powershell",
    "pwsh",
    "cmd",
    "wscript",
    "cscript",
    "python",
    "pythonw",
    "py",
    "uv",
    "node",
    "bun",
    "bash",
    "sh",
];
const EXTENSIONES: &[&str] = &[
    ".ps1", ".cmd", ".bat", ".vbs", ".py", ".pyw", ".js", ".mjs", ".cjs", ".ts", ".sh",
];
/// Lo que sigue a estas es la orden misma, no un archivo.
const SUELTAS: &[&str] = &["-c", "-command", "-e", "-ec", "-enc", "-encodedcommand"];
const LARGO: usize = 60;

pub fn es_interprete(programa: &str) -> bool {
    INTERPRETES.contains(&programa)
}

/// `carpeta/archivo.ps1`, `-m modulo`, `(orden)` si va escrita en la propia
/// línea o nada si no se reconoce.
pub fn de_la_orden(argumentos: &[String]) -> Option<String> {
    let mut quedan = argumentos.iter().skip(1);
    while let Some(argumento) = quedan.next() {
        let bajo = argumento.to_ascii_lowercase();
        if SUELTAS.contains(&bajo.as_str()) {
            return Some("(orden)".into());
        }
        if bajo == "/c" || bajo == "/k" {
            return Some(
                quedan
                    .next()
                    .and_then(|a| archivo(a))
                    .unwrap_or_else(|| "(orden)".into()),
            );
        }
        if bajo == "-m" {
            return quedan.next().map(|modulo| format!("-m {}", limpio(modulo)));
        }
        if let Some(nombre) = archivo(argumento) {
            return Some(nombre);
        }
    }
    None
}

/// Quién está detrás de un proceso, cuando decirlo sirve de algo.
pub fn detras<'a>(programa: &str, dueno: &'a str) -> &'a str {
    match dueno {
        "explorer" | "services" | "wininit" | "winlogon" | "userinit" => "",
        "svchost" if es_interprete(programa) => "tarea de Windows",
        "svchost" => "",
        _ if dueno == programa => "",
        _ => dueno,
    }
}

/// El nombre y la carpeta donde está, si es un guion.
fn archivo(argumento: &str) -> Option<String> {
    let bajo = argumento.to_ascii_lowercase();
    if !EXTENSIONES.iter().any(|e| bajo.ends_with(e)) {
        return None;
    }
    let mut partes = argumento.rsplit(['\\', '/']);
    let nombre = limpio(partes.next()?);
    Some(match partes.next().map(limpio) {
        Some(carpeta) if !carpeta.is_empty() && carpeta.len() + nombre.len() < LARGO => {
            format!("{carpeta}/{nombre}")
        }
        _ => nombre,
    })
}

fn limpio(texto: &str) -> String {
    texto
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, '.' | '_' | '-' | ' '))
        .take(LARGO)
        .collect()
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn dice(argumentos: &[&str]) -> Option<String> {
        let argumentos: Vec<String> = argumentos.iter().map(|a| (*a).into()).collect();
        de_la_orden(&argumentos)
    }

    #[test]
    fn se_queda_con_el_archivo_y_su_carpeta() {
        for (orden, sale) in [
            (
                &[
                    "powershell.exe",
                    "-NoProfile",
                    "-File",
                    r"C:\Muestra\vigia\Vigila.ps1",
                    "-Clave",
                    "abc",
                ][..],
                Some("vigia/Vigila.ps1"),
            ),
            (
                &["python", "servidor.py", "--token", "abc"],
                Some("servidor.py"),
            ),
            (&["node", "/opt/mcp/dist/index.js"], Some("dist/index.js")),
            (
                &["cmd.exe", "/c", r"C:\a\arranca.cmd"],
                Some("a/arranca.cmd"),
            ),
            (
                &["python", "-m", "http.server", "8000"],
                Some("-m http.server"),
            ),
            (
                &["wscript.exe", r"C:\Muestra\342_oculto.vbs"],
                Some("Muestra/342_oculto.vbs"),
            ),
            (&["node"], None),
            (&["uv", "tool", "run", "serena"], None),
        ] {
            assert_eq!(dice(orden).as_deref(), sale, "{orden:?}");
        }
    }

    #[test]
    fn solo_se_dice_de_quien_es_cuando_aclara_algo() {
        assert_eq!(detras("powershell", "claude"), "claude");
        assert_eq!(detras("powershell", "svchost"), "tarea de Windows");
        assert_eq!(detras("git", "qoder"), "qoder");
        for (programa, dueno) in [
            ("wmiprvse", "svchost"),
            ("svchost", "services"),
            ("msedge", "msedge"),
            ("notepad", "explorer"),
            ("python", ""),
        ] {
            assert_eq!(detras(programa, dueno), "", "{programa} de {dueno}");
        }
    }

    #[test]
    fn de_una_orden_suelta_no_se_guarda_nada() {
        for orden in [
            &[
                "powershell",
                "-NoProfile",
                "-Command",
                "curl -H 'Bearer abc' x.ps1",
            ][..],
            &["pwsh", "-EncodedCommand", "YWJj"],
            &["python", "-c", "clave='abc'"],
            &["cmd", "/c", "set CLAVE=abc && x"],
            &["bash", "-c", "abc.sh"],
        ] {
            assert_eq!(dice(orden).as_deref(), Some("(orden)"), "{orden:?}");
        }
        // Un nombre raro no rompe el registro ni se alarga.
        let raro = format!("a,\"b\n{}.py", "x".repeat(200));
        let sale = dice(&["python", &raro]).unwrap();
        assert!(sale.starts_with("abxx") && sale.len() == LARGO, "{sale}");
    }
}
