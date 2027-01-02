//! Las opciones de la cartera. Con dinero de verdad, una mal escrita cuesta: si el nombre no es de ninguna, o si un interruptor
//! dice algo que no se entiende, no se arranca. docs/OPCIONES_DE_LA_CARTERA.md las explica una a una, y
//! scripts/tests/test_opciones.py mira que estén todas.
use super::{espera_bolsa, Resultado};
use std::ffi::OsString;

/// Se encienden con un 1.
const INTERRUPTORES: [&str; 7] = [
    "TG_CARTERA_SEIS",
    "TG_CARTERA_BOLSA",
    "TG_CARTERA_BOLSA_CADA_PRECIO",
    "TG_CARTERA_BOLSA_DELANTE",
    "TG_CARTERA_BOLSA_PARADA",
    "TG_CARTERA_MUEVE",
    "TG_CARTERA_RELEVO",
];
/// Las que llevan un número, una lista o un archivo: su valor lo mira quien las usa.
const OTRAS: [&str; 41] = [
    "TG_CARTERA_A_OSCURAS",
    "TG_CARTERA_BOLSA_APERTURAS",
    "TG_CARTERA_BOLSA_APERTURAS_SHA256",
    "TG_CARTERA_BOLSA_APRENDIDO",
    "TG_CARTERA_BOLSA_APRENDIDO_SHA256",
    "TG_CARTERA_BOLSA_CADA",
    "TG_CARTERA_BOLSA_CONTRATOS",
    "TG_CARTERA_BOLSA_EN_UNO",
    "TG_CARTERA_BOLSA_FAMILIAS",
    "TG_CARTERA_BOLSA_FAMILIAS_SHA256",
    "TG_CARTERA_BOLSA_JUNTOS",
    "TG_CARTERA_BOLSA_PIERDE",
    "TG_CARTERA_BOLSA_QUITA",
    "TG_CARTERA_BOLSA_RESULTADOS",
    "TG_CARTERA_BOLSA_RESULTADOS_SHA256",
    "TG_CARTERA_BOLSA_SEMANA",
    "TG_CARTERA_BOLSA_SEMANA_CADA",
    "TG_CARTERA_BOLSA_SEMANA_DOLARES",
    "TG_CARTERA_BOLSA_SEMANA_QUITA",
    "TG_CARTERA_BOLSA_SEMANA_REGLA",
    "TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256",
    "TG_CARTERA_BOLSA_SEMANA_SHA256",
    "TG_CARTERA_BOLSA_SUELTA",
    "TG_CARTERA_BOLSA_TAMANO",
    "TG_CARTERA_BOLSA_VUELVE",
    "TG_CARTERA_CALENDARIO",
    "TG_CARTERA_CALENDARIO_SHA256",
    "TG_CARTERA_CAMBIA",
    "TG_CARTERA_CESTA",
    "TG_CARTERA_EMPRESAS",
    "TG_CARTERA_ENSAYO",
    "TG_CARTERA_FRENO",
    "TG_CARTERA_HASTA",
    "TG_CARTERA_PAREJAS",
    "TG_CARTERA_RECOGE",
    "TG_CARTERA_SALTO",
    "TG_CARTERA_SUELO",
    "TG_CARTERA_TAMANO",
    "TG_CARTERA_TOPE",
    "TG_CARTERA_VELAS",
    // La pone el lanzador para sí mismo
    "TG_CARTERA_VIGIA",
];

/// Lo que hay en el entorno, ¿se entiende todo?
pub fn opciones(entorno: impl Iterator<Item = (OsString, OsString)>) -> Resultado<()> {
    for (nombre, valor) in entorno {
        // Windows no distingue mayúsculas al leerlas
        let nombre = nombre.to_string_lossy().to_ascii_uppercase();
        let valor = valor.to_string_lossy();
        if !nombre.starts_with("TG_CARTERA_") {
            continue;
        }
        let bien = match nombre.as_str() {
            n if INTERRUPTORES.contains(&n) => ["", "0", "1"].contains(&valor.as_ref()),
            "TG_CARTERA_BOLSA_VUELVE" => {
                valor.is_empty() || espera_bolsa(true, Some(valor.as_ref())).is_some()
            }
            n if OTRAS.contains(&n) => true,
            _ => return Err(format!("{nombre} no es ninguna opción de la cartera")),
        };
        if !bien {
            return Err(format!("{nombre} no puede ser «{valor}»"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// El caso que debe fallar: `TG_CARTERA_BOLSA=true` dejaba la bolsa apagada, y una letra de menos en el nombre de la parada,
    /// las posiciones sin ella, y nadie lo decía.
    #[test]
    fn una_opcion_mal_escrita_no_deja_arrancar() {
        let mira = |x: &[(&str, &str)]| {
            opciones(x.iter().map(|(n, v)| (n.into(), v.into()))).map_err(|e| {
                assert!(e.contains(&x.last().unwrap().0.to_uppercase()), "{e}");
            })
        };
        for bien in [
            ("TG_CARTERA_BOLSA", "1"),
            ("TG_CARTERA_BOLSA_PARADA", "0"),
            ("TG_CARTERA_A_OSCURAS", "2"),
            ("TG_CARTERA_MUEVE", ""),
            ("TG_CARTERA_RELEVO", ""),
            ("TG_CARTERA_RELEVO", "0"),
            ("TG_CARTERA_RELEVO", "1"),
            ("TG_CARTERA_BOLSA_VUELVE", "60"),
            ("TG_CARTERA_BOLSA_VUELVE", ""),
            ("TG_CARTERA_HASTA", "1"),
            ("TG_SIMULA_PARTE", "lo que sea"),
            ("PATH", "true"),
        ] {
            assert_eq!(mira(&[bien]), Ok(()), "{bien:?}");
        }
        for mal in [
            ("TG_CARTERA_BOLSA", "true"),
            ("TG_CARTERA_RELEVO", "true"),
            ("TG_CARTERA_BOLSA_DELANTE", " 1"),
            ("TG_CARTERA_BOLSA_PARDA", "1"),
            ("TG_CARTERA_BOLSA_VUELVE", "10"),
            ("TG_CARTERA_BOLSA_VUELVE", "una hora"),
            ("TG_CARTERA_", ""),
            ("tg_cartera_bolsa", "true"),
        ] {
            assert!(mira(&[("TG_CARTERA_SEIS", "1"), mal]).is_err(), "{mal:?}");
        }
        let todas = INTERRUPTORES.iter().chain(&OTRAS);
        let distintas: std::collections::BTreeSet<_> = todas.collect();
        assert_eq!(distintas.len(), INTERRUPTORES.len() + OTRAS.len());
    }
}
