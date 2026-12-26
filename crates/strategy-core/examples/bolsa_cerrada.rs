//! Pasa la regla de la bolsa cerrada por un cierre entero, minuto a minuto, para compararla con el estudio.
//!
//! `bolsa_cerrada CIERRES DINERO SE_OPERA EMPIEZA_MS PRECIOS TOPE SALIDA [APRENDIDO]`: matrices de f64, un contrato por fila. En las
//! dos primeras, una hora por columna: las [`HORAS`] de antes de EMPIEZA_MS, que es cuando cierra la bolsa, y las del
//! cierre. En PRECIOS, un minuto por columna desde entonces, con lo que vale al acabar. SE_OPERA, un byte por contrato,
//! 0 o 1. Escribe, con la forma de PRECIOS, los pesos al acabar cada minuto, como si se llenara todo lo que se pide.

use std::error::Error;
use strategy_core::bolsa_cerrada::{foto, Aprendido, Serie, Vistos, HORAS};

const HORA_MS: u64 = 3_600_000;

fn numeros(ruta: &str) -> std::io::Result<Vec<f64>> {
    let bytes = std::fs::read(ruta)?;
    let (ocho, _) = bytes.as_chunks::<8>();
    Ok(ocho.iter().map(|b| f64::from_le_bytes(*b)).collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let [cierres, dinero, opera, empieza, precios, tope, salida, sabe @ ..] = a.as_slice() else {
        return Err("bolsa_cerrada CIERRES DINERO SE_OPERA EMPIEZA_MS PRECIOS TOPE SALIDA".into());
    };
    let (cierres, dinero, precios) = (numeros(cierres)?, numeros(dinero)?, numeros(precios)?);
    let (opera, empieza) = (std::fs::read(opera)?, empieza.parse::<u64>()?);
    let tope = tope.parse()?;
    let sabe = match sabe.first() {
        Some(ruta) => Some(Aprendido::lee(&std::fs::read(ruta)?).ok_or("no es lo aprendido")?),
        None => None,
    };
    let (horas, minutos) = (cierres.len() / opera.len(), precios.len() / opera.len());
    let mut todo = vec![0.0; precios.len()];
    let mut lleva = vec![0.0; opera.len()];
    let todos = vec![true; opera.len()];
    let mut vistos: Vec<Vistos> = Vec::new();
    for h in 0..horas + 1 - HORAS {
        let series: Vec<_> = (0..opera.len())
            .map(|i| Serie {
                cierre: &cierres[i * horas + h..][..HORAS],
                dinero: &dinero[i * horas + h..][..HORAS],
                se_opera: opera[i] == 1,
            })
            .collect();
        let hora = empieza + h as u64 * HORA_MS;
        let Some(f) = foto(&series, hora - HORA_MS) else {
            continue;
        };
        for m in h * 60..((h + 1) * 60).min(minutos) {
            let ms = empieza + (m as u64 + 1) * 60_000;
            vistos.retain(|v| ms - v.ms <= 3 * HORA_MS);
            vistos.push(Vistos {
                ms,
                precios: precios.iter().skip(m).step_by(minutos).copied().collect(),
            });
            let pesos = f.pesos(&vistos, &lleva, &todos, tope, sabe.as_ref());
            for (i, w) in pesos.into_iter().flatten().enumerate() {
                lleva[i] = if w.is_finite() { w } else { 0.0 };
                todo[i * minutos + m] = lleva[i];
            }
        }
    }
    let bytes: Vec<u8> = todo.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok(std::fs::write(salida, bytes)?)
}
