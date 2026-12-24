//! Saca las medidas de `riesgo_previsto` sobre historia, para entrenar sus pesos (scripts/riesgo_entrena.py).
//!
//! `riesgo_medidas PANEL SALIDA`. PANEL: u64 monedas, horas, decisiones y hora de la primera vela (horas
//! desde 1970); u64 por decisión; f64 [6][monedas][horas]: cierre, alto, bajo, volumen, flujo y prima.
//! SALIDA: f32 [decisiones][monedas][MEDIDAS], `NaN` donde la moneda no entra.

use signal_engine::riesgo_previsto::{medidas, Velas, HORAS, MEDIDAS};
use std::io::Write;

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let b = std::fs::read(&a[1])?;
    let ocho = |i: usize| <[u8; 8]>::try_from(&b[8 * i..8 * i + 8]).expect("panel cortado");
    let u = |i: usize| u64::from_le_bytes(ocho(i)) as usize;
    let (monedas, horas, decisiones, primera) = (u(0), u(1), u(2), u(3));
    let base = 4 + decisiones;
    let d: Vec<f64> = (base..base + 6 * monedas * horas)
        .map(|i| f64::from_le_bytes(ocho(i)))
        .collect();
    let hilos = std::thread::available_parallelism().map_or(1, usize::from);
    let turno = decisiones.div_ceil(hilos);
    let partes: Vec<Vec<f32>> = std::thread::scope(|s| {
        let h: Vec<_> = (0..hilos)
            .map(|h| {
                let (d, u) = (&d, &u);
                s.spawn(move || {
                    let mut o = Vec::new();
                    for j in h * turno..((h + 1) * turno).min(decisiones) {
                        let t = u(4 + j);
                        let velas: Vec<Velas> = (0..monedas)
                            .map(|i| {
                                let x = |q: usize| {
                                    let p = (q * monedas + i) * horas + t + 1;
                                    if t + 1 >= HORAS {
                                        &d[p - HORAS..p]
                                    } else {
                                        &d[..0]
                                    }
                                };
                                Velas {
                                    cierre: x(0),
                                    alto: x(1),
                                    bajo: x(2),
                                    volumen_usdt: x(3),
                                    flujo: x(4),
                                    prima: x(5),
                                }
                            })
                            .collect();
                        for m in medidas(&velas, (primera + t) as u64 * 3_600_000) {
                            o.extend(m.map_or([f32::NAN; MEDIDAS], |m| m.map(|x| x as f32)));
                        }
                    }
                    o
                })
            })
            .collect();
        h.into_iter().map(|h| h.join().expect("hilo")).collect()
    });
    let mut w = std::io::BufWriter::new(std::fs::File::create(&a[2])?);
    for x in partes.iter().flatten() {
        w.write_all(&x.to_le_bytes())?;
    }
    println!("{decisiones} decisiones, {monedas} monedas, {MEDIDAS} medidas");
    Ok(())
}
