//! El ensayo: una cuenta con mucho más dinero que se porta en todo como si sólo tuviera cincuenta dólares. Lo que sobra se apunta
//! una vez, al estrenarla, y desde entonces se descuenta de lo que dice Binance: el tamaño, la hoja, el freno, el suelo y lo que
//! puede quedar a oscuras salen todos de la misma resta. Con dinero de verdad no hace falta: la cuenta tiene lo que tiene.
use super::{write_atomic, Deserialize, Path, PathBuf, Resultado, Serialize};

pub(super) const DOLARES: f64 = 50.0;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Aparte {
    cuenta: String,
    sobra: f64,
}

/// El archivo de lo que sobra, si se pide. El mismo para la hoja y para la cartera.
pub(super) fn ruta() -> Option<PathBuf> {
    std::env::var_os("TG_CARTERA_ENSAYO")
        .filter(|r| !r.is_empty())
        .map(PathBuf::from)
}

/// Lo que sobra en esa cuenta, que se conoce por su huella o por cómo empieza. `None` si todavía no se ha estrenado.
pub(super) fn sobra(ruta: &Path, cuenta: &str) -> Resultado<Option<f64>> {
    if !ruta.try_exists().map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let datos = std::fs::read(ruta).map_err(|e| e.to_string())?;
    let a: Aparte = serde_json::from_slice(&datos).map_err(|_| "ensayo ilegible")?;
    let suya = cuenta.len() >= 6 && a.cuenta.starts_with(cuenta);
    if !suya || !a.sobra.is_finite() || a.sobra < 0.0 {
        return Err("el ensayo es de otra cuenta o no vale".into());
    }
    Ok(Some(a.sobra))
}

/// Qué se aparta al arrancar.
#[derive(Debug, PartialEq)]
pub(super) enum Toca {
    Nada,
    Esto(f64),
    Estrenar,
}

/// Manda el diario: un ensayo empezado sigue siéndolo aunque ya no se pida o el archivo diga otra cosa. Para sólo cerrar no se
/// empieza ninguno. Con la cuenta repartida entre dos programas no hay ensayo, ni nuevo ni empezado: se quitaría dos veces.
pub(super) fn toca(
    diario: Option<f64>,
    ruta: Option<&Path>,
    cuenta: &str,
    hay_diario: bool,
    cierra: bool,
    repartida: bool,
) -> Resultado<Toca> {
    let ruta = ruta.filter(|_| !cierra);
    if repartida && !cierra && (diario.is_some() || ruta.is_some()) {
        return Err("el ensayo pide la cuenta entera".into());
    }
    if let Some(x) = diario {
        return Ok(Toca::Esto(x));
    }
    let Some(ruta) = ruta else {
        return Ok(Toca::Nada);
    };
    if hay_diario {
        // El freno de ese diario se mide con el dinero de la cuenta entera
        return Err("el ensayo empieza sin diario".into());
    }
    Ok(sobra(ruta, cuenta)?.map_or(Toca::Estrenar, Toca::Esto))
}

pub(super) fn estrena(ruta: &Path, cuenta: &str, patrimonio: f64) -> Resultado<f64> {
    let sobra = patrimonio - DOLARES;
    if !(0.0..f64::INFINITY).contains(&sobra) {
        return Err(format!("el ensayo necesita al menos {DOLARES} dólares"));
    }
    let a = Aparte {
        cuenta: cuenta.into(),
        sobra,
    };
    let datos = serde_json::to_vec(&a).map_err(|e| e.to_string())?;
    write_atomic(ruta, &datos).map_err(|e| e.to_string())?;
    Ok(sobra)
}

/// Con cuánto se hace la hoja: lo que queda al apartar lo que sobra, o cincuenta si aún no se ha estrenado.
pub(super) fn capital(total: f64, sobra: &Resultado<Option<f64>>) -> Option<f64> {
    match sobra {
        Ok(Some(s)) => Some(total - s),
        Ok(None) => Some(total.min(DOLARES)),
        Err(_) => None,
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// El caso que debe fallar: que al arrancar otra vez, con la cuenta en 45, se vuelvan a apartar 6.395 y haya otra vez cincuenta.
    #[test]
    fn lo_que_sobra_se_aparta_una_vez() {
        let ruta = std::env::temp_dir().join(format!("ensayo-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&ruta);
        let huella = "abcdef0123456789";
        assert_eq!(sobra(&ruta, huella), Ok(None));
        let arranca = |diario, pide: bool, hay, cierra| {
            let ruta = pide.then_some(ruta.as_path());
            toca(diario, ruta, huella, hay, cierra, false)
        };
        // Repartida: ni nuevo, ni empezado, ni con el archivo de otra vez. Cerrar, siempre
        let repartida = |diario, pide: bool, cierra| {
            let ruta = pide.then_some(ruta.as_path());
            toca(diario, ruta, huella, false, cierra, true)
        };
        assert_eq!(arranca(None, false, false, false), Ok(Toca::Nada));
        assert_eq!(arranca(None, true, false, false), Ok(Toca::Estrenar));
        assert_eq!(arranca(None, true, true, true), Ok(Toca::Nada));
        assert!(arranca(None, true, true, false).is_err());
        assert_eq!(capital(6_400.0, &sobra(&ruta, huella)), Some(50.0));
        assert!(estrena(&ruta, huella, 49.99).is_err() && !ruta.exists());
        assert_eq!(estrena(&ruta, huella, 6_400.0), Ok(6_350.0));
        assert_eq!(arranca(None, true, false, false), Ok(Toca::Esto(6_350.0)));
        assert!(repartida(None, true, false).is_err());
        assert!(repartida(Some(6_000.0), false, false).is_err());
        assert_eq!(repartida(None, false, false), Ok(Toca::Nada));
        assert_eq!(repartida(None, true, true), Ok(Toca::Nada));
        let cerrando = repartida(Some(6_000.0), true, true);
        assert_eq!(cerrando, Ok(Toca::Esto(6_000.0)));
        for pide in [true, false] {
            let sigue = arranca(Some(6_000.0), pide, true, false);
            assert_eq!(sigue, Ok(Toca::Esto(6_000.0)));
        }
        for (cuenta, vale) in [
            (huella, true),
            ("abcdef", true),
            ("abcdee", false),
            ("", false),
        ] {
            let hay = sobra(&ruta, cuenta);
            assert_eq!(hay.is_ok(), vale, "{cuenta}");
            assert_eq!(capital(6_395.0, &hay), vale.then_some(45.0), "{cuenta}");
        }
        std::fs::write(&ruta, r#"{"cuenta":"abcdef0123456789","sobra":-1}"#).unwrap();
        assert!(sobra(&ruta, huella).is_err());
        std::fs::remove_file(ruta).unwrap();
    }
}
