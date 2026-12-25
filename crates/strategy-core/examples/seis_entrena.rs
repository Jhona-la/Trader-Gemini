//! seis_entrena X Y HILOS SALIDA: X e Y son f32 seguidos (46 por fila y 1 por fila). Escribe el mismo
//! modelo en los tres plazos, para compararlo con scikit-learn.
use strategy_core::seis_entrena::{entrena, escribe};
fn lee(i: usize) -> Vec<f32> {
    let b = std::fs::read(std::env::args().nth(i).expect("falta un argumento")).expect("archivo");
    b.as_chunks()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}
fn main() {
    let (x, y) = (lee(1), lee(2));
    let hilos = std::env::args().nth(3).unwrap().parse().unwrap();
    let t = std::time::Instant::now();
    let m = entrena(&x, &y, hilos).expect("no entrena");
    println!(
        "{} filas, {hilos} hilos, {:.1} s",
        y.len(),
        t.elapsed().as_secs_f64()
    );
    let mut f = std::fs::File::create(std::env::args().nth(4).unwrap()).unwrap();
    escribe(&mut f, [&m, &m, &m]).unwrap();
}
