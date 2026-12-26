//! Pasa la regla de la bolsa cerrada por una historia entera, para compararla con el estudio.
//!
//! `bolsa_cerrada CIERRES DINERO SE_OPERA PRIMERA_MS SALIDA`: matrices de f64, un contrato por fila y una hora por
//! columna; SE_OPERA, un byte por contrato, 0 o 1. Escribe, con la misma forma, los pesos al empezar cada hora.

use std::error::Error;
use strategy_core::bolsa_cerrada::{foto, Serie, HORAS};

fn numeros(ruta: &str) -> std::io::Result<Vec<f64>> {
    let bytes = std::fs::read(ruta)?;
    let (ocho, _) = bytes.as_chunks::<8>();
    Ok(ocho.iter().map(|b| f64::from_le_bytes(*b)).collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let [cierres, dinero, opera, primera, salida] = a.as_slice() else {
        return Err("bolsa_cerrada CIERRES DINERO SE_OPERA PRIMERA_MS SALIDA".into());
    };
    let (cierres, dinero) = (numeros(cierres)?, numeros(dinero)?);
    let (opera, primera) = (std::fs::read(opera)?, primera.parse::<u64>()?);
    let n = cierres.len() / opera.len();
    let mut todo = vec![0.0; cierres.len()];
    for fin in HORAS..=n {
        let series: Vec<_> = (0..opera.len())
            .map(|i| Serie {
                cierre: &cierres[i * n + fin - HORAS..][..HORAS],
                dinero: &dinero[i * n + fin - HORAS..][..HORAS],
                se_opera: opera[i] == 1,
            })
            .collect();
        let vela = primera + (fin as u64 - 1) * 3_600_000;
        let precios: Vec<_> = series.iter().map(|s| s.cierre[HORAS - 1]).collect();
        let pesos = foto(&series, vela).and_then(|f| f.pesos(&precios, vela + 3_600_000));
        for (i, w) in pesos.into_iter().flatten().enumerate() {
            todo[i * n + fin - 1] = w;
        }
    }
    let bytes: Vec<u8> = todo.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok(std::fs::write(salida, bytes)?)
}
