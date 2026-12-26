//! Lo que debe tener la cartera de los seis modelos con unas velas dadas.
//! cartera_seis MODELOS SERIES [SIN_COMISION]: SERIES son f32 seguidos, 8 series de 3000 horas por moneda, en el
//! orden de `Serie`; SIN_COMISION, un 1 o un 0 por moneda. Imprime un peso por línea. Lo usa
//! scripts/seis_exporta.py para comprobar que Rust y el examen dan lo mismo. Sin velas de otras plazas: esas
//! medidas valen cero.
use strategy_core::cartera_seis::{Seis, Serie, HORAS, PLAZAS};

fn main() {
    let lee = |i: usize| std::fs::read(std::env::args().nth(i).expect("falta un argumento"));
    let seis = Seis::lee(&lee(1).expect("modelos")).expect("modelos rotos");
    let x: Vec<f64> = (lee(2).expect("series").as_chunks().0.iter())
        .map(|b| f64::from(f32::from_le_bytes(*b)))
        .collect();
    let sin_comision = (std::env::args().nth(3))
        .map(|p| std::fs::read(p).expect("sin comisión"))
        .unwrap_or_default();
    let series: Vec<Serie> = x
        .as_chunks::<{ 8 * HORAS }>()
        .0
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let s = |k: usize| &m[k * HORAS..(k + 1) * HORAS];
            Serie {
                cierre: s(0),
                alto: s(1),
                bajo: s(2),
                volumen_usdt: s(3),
                operaciones: s(4),
                compra_usdt: s(5),
                prima: s(6),
                pago: s(7),
                fuera: [&[]; PLAZAS],
                sin_comision: sin_comision.get(i) == Some(&b'1'),
            }
        })
        .collect();
    for w in seis.objetivo(&series).expect("sin cartera") {
        println!("{w:.9e}");
    }
}
