//! Las 52 medidas que se suman a las de la cartera (idea 32, PREREGISTRO_TODAS_LAS_MEDIDAS.md): las cinco de la app, el
//! mercado al contado, el interés abierto, lo que el mercado no explica, lo que pasa dentro de la hora y los quince
//! algoritmos que nadie usaba, que los calcula signal_engine::dormidas. La cinta no entra: sin ella se pierde menos de un punto al año.
//!
//! Cuentas puras sobre velas de una hora, iguales a las del estudio. `NaN` donde no hay dato.

use crate::cartera_seis::{Serie, HORAS};

pub const DE_LA_APP: usize = 5;
pub const DEL_CONTADO: usize = 7;
pub const DEL_ABIERTO: usize = 9;
pub const DE_RESIDUO: usize = 7;
pub const DE_DENTRO: usize = 9;
pub const DORMIDAS: usize = 15;
/// Las que no son de la app. Van en ese orden: contado, abierto, residuos, dentro y dormidas.
pub const NUEVAS: usize = DEL_CONTADO + DEL_ABIERTO + DE_RESIDUO + DE_DENTRO + DORMIDAS;
/// Un mes de horas: lo que mira la medida que más atrás va.
const MES: usize = 720;

/// Una hora por dentro, sumada de sus velas de un minuto. Ver [`horas`].
pub type Hora = [f64; 12];

/// Lo que se añade a una [`Serie`]. Cada lista acaba en la misma hora que ella y puede ser más corta.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mas<'a> {
    /// Volumen en monedas.
    pub volumen: &'a [f64],
    /// Al contado: cierre, volumen y compras agresivas, en dólares.
    pub contado: &'a [[f64; 3]],
    /// Contratos abiertos, lo mismo en dólares, largos entre cortos de los grandes (posiciones) y de todos (cuentas).
    pub abierto: &'a [[f64; 4]],
    pub dentro: &'a [Hora],
    /// Lo que dijeron los algoritmos dormidos en cada decisión, la última la de ahora.
    pub dormidas: &'a [[f64; DORMIDAS]],
}

/// La posición en una lista que acaba a la vez que la serie. `None` si no llega tan atrás.
fn en<T: Copy>(x: &[T], t: usize) -> Option<T> {
    (x.len() + t).checked_sub(HORAS).map(|k| x[k])
}

/// Suma de `k` horas que acaban en `t`, con `min` datos o más.
fn suma(k: usize, min: usize, t: usize, f: impl Fn(usize) -> f64) -> f64 {
    let (s, n) = ((t + 1).saturating_sub(k)..=t)
        .map(f)
        .filter(|x| x.is_finite())
        .fold((0.0, 0), |(s, n), x| (s + x, n + 1));
    if n >= min.max(1) {
        s
    } else {
        f64::NAN
    }
}

/// Media de `k` horas, con la mitad de los datos o más.
fn media(k: usize, t: usize, f: impl Fn(usize) -> f64 + Copy) -> f64 {
    suma(k, k / 2, t, f) / suma(k, 1, t, |i| if f(i).is_finite() { 1.0 } else { f64::NAN })
}

fn ln(x: f64) -> f64 {
    if x > 0.0 {
        x.ln()
    } else {
        f64::NAN
    }
}

pub fn o_cero(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// El futuro contra el contado: cuánto más caro está que en el último mes, cuánto se negocia de más y quién compra.
pub fn contado(s: &Serie, t: usize) -> [f64; DEL_CONTADO] {
    if s.mas.contado.is_empty() {
        return [f64::NAN; DEL_CONTADO];
    }
    let alli = |t: usize, j: usize| en(s.mas.contado, t).map_or(f64::NAN, |x| x[j]);
    let caro = |t: usize| ln(s.cierre[t]) - ln(alli(t, 0));
    let aqui = |t: usize| suma(24, 1, t, |i| o_cero(s.volumen_usdt[i]));
    let parte = |t: usize| ln(suma(24, 12, t, |i| alli(i, 1))) - ln(aqui(t));
    let compran = |k: usize| {
        2.0 * suma(k, k / 2, t, |i| alli(i, 2)) / (suma(k, k / 2, t, |i| alli(i, 1)) + 1e-9) - 1.0
    };
    let aqui_compran = 2.0 * suma(24, 1, t, |i| o_cero(s.compra_usdt[i])) / (aqui(t) + 1e-9) - 1.0;
    [
        caro(t) - media(MES, t, caro),
        parte(t),
        parte(t) - media(MES, t, parte),
        compran(4),
        compran(24),
        compran(168),
        compran(24) - aqui_compran,
    ]
}

/// Cuánto dinero hay apostado, cómo cambia y de qué lado están los grandes y los demás.
pub fn abierto(s: &Serie, t: usize) -> [f64; DEL_ABIERTO] {
    // un dato vale hasta seis horas más
    let v = |t: usize, j: usize| {
        (t.saturating_sub(6)..=t)
            .rev()
            .filter_map(|i| en(s.mas.abierto, i))
            .map(|x| x[j])
            .find(|x| x.is_finite())
            .map_or(f64::NAN, ln)
    };
    let cambio = |j: usize, k: usize| v(t, j) - v(t - k, j);
    let (grandes, todos) = (v(t, 2), v(t, 3));
    let precio = ln(s.cierre[t]) - ln(s.cierre[t - 24]);
    let sentido = if precio == 0.0 { 0.0 } else { precio.signum() };
    [
        cambio(0, 4),
        cambio(0, 24),
        cambio(0, 168),
        v(t, 1) - ln(suma(24, 1, t, |i| o_cero(s.volumen_usdt[i])) + 1e-9),
        grandes,
        todos,
        grandes - todos,
        cambio(3, 24),
        cambio(0, 24) * sentido,
    ]
}

/// De velas de un minuto seguidas (cierre, volumen y compras, en dólares), empezando en punto, a horas: compra de más en
/// los minutos 0, 15, 30 y 45 contra los cinco después, cuántos de esos hay, volumen de esos cuatro, volumen, movimiento
/// al cuadrado, al cubo, al cuadrado sólo hacia arriba, el mayor, cada uno por el anterior, movimiento por volumen, lo
/// mismo sin signo, y minutos con dato.
pub fn horas(minutos: &[[f64; 3]]) -> Vec<Hora> {
    let r = |i: usize| -> f64 {
        let x = if i == 0 {
            f64::NAN
        } else {
            ln(minutos[i][0]) - ln(minutos[i - 1][0])
        };
        if x.abs() <= 0.3 {
            x
        } else {
            f64::NAN
        }
    };
    let compra = |i: usize| {
        let [_, q, c] = minutos[i].map(o_cero);
        if q > 0.0 {
            2.0 * c / q - 1.0
        } else {
            f64::NAN
        }
    };
    (0..minutos.len() / 60)
        .map(|h| {
            let mut o = [0.0; 12];
            for (i, minuto) in minutos.iter().enumerate().skip(h * 60).take(60) {
                let (cruda, q) = (r(i), o_cero(minuto[1]));
                let x = o_cero(cruda);
                let antes = if i == 0 { 0.0 } else { o_cero(r(i - 1)) };
                if i % 15 == 0 {
                    let d = compra(i) - compra(i + 5);
                    o[0] += o_cero(d);
                    o[1] += f64::from(u8::from(d.is_finite()));
                    o[2] += q;
                }
                o[3] += q;
                o[4] += x * x;
                o[5] += x * x * x;
                o[6] += x.max(0.0).powi(2);
                o[7] = f64::max(o[7], x.abs());
                o[8] += x * antes;
                o[9] += x * q;
                o[10] += x.abs() * q;
                o[11] += f64::from(u8::from(cruda.is_finite()));
            }
            o
        })
        .collect()
}

/// Lo que se ve dentro de la hora y no en su vela.
pub fn dentro(s: &Serie, t: usize) -> [f64; DE_DENTRO] {
    let v = |t: usize, j: usize| {
        let h = en(s.mas.dentro, t).filter(|h| h[11] >= 30.0);
        h.map_or(f64::NAN, |h| h[j])
    };
    let s = |j: usize, k: usize| suma(k, k * 3 / 4, t, |i| v(i, j));
    let e = 1e-12;
    let (r24, r168) = (s(4, 24), s(4, 168));
    if r24.is_nan() || r24 <= 0.0 {
        return [f64::NAN; DE_DENTRO];
    }
    let mayor = (t - 23..=t).map(|i| v(i, 7)).filter(|x| x.is_finite());
    let mayor = if s(7, 24).is_finite() {
        mayor.fold(f64::NAN, f64::max)
    } else {
        f64::NAN
    };
    [
        s(0, 4) / (s(1, 4) + e),
        s(0, 24) / (s(1, 24) + e),
        s(2, 24) / (s(3, 24) + e),
        (2.0 * s(6, 24) - r24) / (r24 + e),
        (2.0 * s(6, 168) - r168) / (r168 + e),
        s(5, 24) / (r24 + e).powf(1.5),
        mayor / (r24 + e).sqrt(),
        s(8, 24) / (r24 + e),
        s(9, 24) / (s(10, 24) + e),
    ]
}

/// Valores y vectores propios de una matriz simétrica, por giros de Jacobi. Los vectores, por columnas.
fn propios(a: &mut [Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for _ in 0..60 {
        let fuera: f64 = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if fuera < 1e-22 * (n * n) as f64 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q] == 0.0 {
                    continue;
                }
                let z = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = z.signum() / (z.abs() + (z * z + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for f in a.iter_mut() {
                    let (x, y) = (f[p], f[q]);
                    (f[p], f[q]) = (c * x - s * y, s * x + c * y);
                }
                let (antes, desde_q) = a.split_at_mut(q);
                for (x, y) in antes[p].iter_mut().zip(&mut desde_q[0]) {
                    (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
                }
                for f in v.iter_mut() {
                    let (x, y) = (f[p], f[q]);
                    (f[p], f[q]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
    }
    ((0..n).map(|i| a[i][i]).collect(), v)
}

/// Lo que hace cada moneda y no explican los diez movimientos comunes más grandes del último mes. Una fila por moneda,
/// con sus [`MES`] pasos de una hora.
pub fn residuos(pasos: &[Vec<f64>]) -> Vec<[f64; DE_RESIDUO]> {
    let n = pasos.len();
    if n < 30 {
        return vec![[f64::NAN; DE_RESIDUO]; n];
    }
    let w = MES as f64;
    let z: Vec<Vec<f64>> = pasos
        .iter()
        .map(|x| {
            let m = x.iter().sum::<f64>() / w;
            let s = (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / w).sqrt() + 1e-9;
            x.iter().map(|v| (v - m) / s).collect()
        })
        .collect();
    let mut c: Vec<Vec<f64>> = z
        .iter()
        .map(|a| {
            z.iter()
                .map(|b| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / w)
                .collect()
        })
        .collect();
    let (valores, v) = propios(&mut c);
    let mut orden: Vec<usize> = (0..n).collect();
    orden.sort_by(|a, b| valores[*b].total_cmp(&valores[*a]));
    let comunes: Vec<Vec<f64>> = orden[..10]
        .iter()
        .map(|&k| {
            (0..MES)
                .map(|h| (0..n).map(|i| v[i][k] * z[i][h]).sum())
                .collect()
        })
        .collect();
    (0..n)
        .map(|i| {
            let e: Vec<f64> = (0..MES)
                .map(|h| {
                    z[i][h]
                        - orden[..10]
                            .iter()
                            .zip(&comunes)
                            .map(|(&k, f)| v[i][k] * f[h])
                            .sum::<f64>()
                })
                .collect();
            let m = e.iter().sum::<f64>() / w;
            let var = e.iter().map(|x| (x - m).powi(2)).sum::<f64>() / w;
            let se = var.sqrt() + 1e-9;
            let ultimas = |k: usize| e[MES - k..].iter().sum::<f64>();
            let camino: Vec<f64> = e
                .iter()
                .scan(0.0, |s, x| {
                    *s += x;
                    Some(*s)
                })
                .collect();
            let mc = camino.iter().sum::<f64>() / w;
            let sc = (camino.iter().map(|x| (x - mc).powi(2)).sum::<f64>() / w).sqrt() + 1e-9;
            let tarde = &camino[MES / 4..];
            let raiz = |k: usize| se * (k as f64).sqrt();
            [
                ultimas(4) / raiz(4),
                ultimas(24) / raiz(24),
                ultimas(72) / raiz(72),
                ultimas(168) / raiz(168),
                (camino[MES - 1] - tarde.iter().sum::<f64>() / tarde.len() as f64) / sc,
                (ultimas(24) - ultimas(168) / 168.0 * 24.0) / raiz(24),
                1.0 - var,
            ]
        })
        .collect()
}

fn mediana(x: &mut [f64]) -> f64 {
    x.sort_by(f64::total_cmp);
    let n = x.len();
    0.5 * (x[(n - 1) / 2] + x[n / 2])
}

/// El valor por debajo del que queda la parte `q`, entre los dos vecinos.
fn corte(ordenado: &[f64], q: f64) -> f64 {
    let p = q * (ordenado.len() - 1) as f64;
    let (a, b) = (ordenado[p.floor() as usize], ordenado[p.ceil() as usize]);
    a + (b - a) * p.fract()
}

/// Los pasos de cuatro horas de una moneda, `k` de ellos, o nada si falta alguno o salta demasiado.
fn pasos_de_cuatro(cierre: &[f64], t: usize, k: usize) -> Option<Vec<f64>> {
    let p: Vec<f64> = (0..=k).rev().map(|i| ln(cierre[t - 4 * i])).collect();
    let r: Vec<f64> = p.windows(2).map(|w| w[1] - w[0]).collect();
    r.iter().all(|x| x.abs() <= 0.7).then_some(r)
}

/// Lo que se han movido en doce horas las cinco que más se le parecen, elegidas sin mirar esas doce horas.
fn pares(series: &[&Serie], t: usize) -> Vec<f64> {
    let mut sale = vec![f64::NAN; series.len()];
    let mut r: Vec<(usize, Vec<f64>)> = (series.iter().enumerate())
        .filter_map(|(i, s)| Some((i, pasos_de_cuatro(s.cierre, t, 171)?)))
        .collect();
    if r.len() < 10 {
        return sale;
    }
    for h in 0..171 {
        let m = mediana(&mut r.iter().map(|x| x.1[h]).collect::<Vec<_>>());
        r.iter_mut().for_each(|x| x.1[h] -= m);
    }
    let z: Vec<(usize, Vec<f64>, f64)> = r
        .iter()
        .filter_map(|(i, x)| {
            let (antes, ahora) = x.split_at(168);
            let m = antes.iter().sum::<f64>() / 168.0;
            let escala = antes.iter().map(|v| (v - m).powi(2)).sum::<f64>().sqrt();
            let mov = ahora.iter().sum::<f64>() / (escala / 168f64.sqrt());
            (escala > 1e-10).then(|| (*i, antes.iter().map(|v| (v - m) / escala).collect(), mov))
        })
        .collect();
    if z.len() < 10 {
        return sale;
    }
    for (a, (i, x, _)) in z.iter().enumerate() {
        let mut o: Vec<(f64, usize)> = (z.iter().enumerate())
            .filter(|(b, _)| *b != a)
            .map(|(b, y)| (x.iter().zip(&y.1).map(|(p, q)| p * q).sum(), b))
            .collect();
        o.sort_by(|p, q| q.0.total_cmp(&p.0).then(p.1.cmp(&q.1)));
        sale[*i] = mediana(&mut o[..5].iter().map(|(_, b)| z[*b].2).collect::<Vec<_>>());
    }
    sale
}

/// Si cae con el mercado los días malos más de lo que sube con él los buenos.
fn colas(series: &[&Serie], t: usize) -> Vec<f64> {
    let mut sale = vec![f64::NAN; series.len()];
    let r: Vec<(usize, Vec<f64>)> = (series.iter().enumerate())
        .filter_map(|(i, s)| Some((i, pasos_de_cuatro(s.cierre, t, 168)?)))
        .collect();
    if r.len() < 10 {
        return sale;
    }
    let ordena = |x: &[f64]| {
        let mut o = x.to_vec();
        o.sort_by(f64::total_cmp);
        [corte(&o, 0.1), corte(&o, 0.9)]
    };
    let m: Vec<f64> = (0..168)
        .map(|h| mediana(&mut r.iter().map(|x| x.1[h]).collect::<Vec<_>>()))
        .collect();
    let [mal, bien] = ordena(&m);
    if mal >= bien {
        return sale;
    }
    for (i, x) in &r {
        let [bajo, alto] = ordena(x);
        let junto = |dia: &dyn Fn(f64) -> bool, suyo: &dyn Fn(f64) -> bool| {
            let q: Vec<bool> = m
                .iter()
                .zip(x)
                .filter(|(m, _)| dia(**m))
                .map(|(_, x)| suyo(*x))
                .collect();
            q.iter().filter(|x| **x).count() as f64 / q.len() as f64
        };
        if bajo < alto {
            sale[*i] = junto(&|m| m <= mal, &|x| x <= bajo) - junto(&|m| m >= bien, &|x| x >= alto);
        }
    }
    sale
}

/// Dinero de la semana negociado algo por encima del precio de ahora, menos el negociado algo por debajo.
fn inventario(s: &Serie, t: usize) -> f64 {
    let c = &s.cierre[t - 168..=t];
    let r: Vec<f64> = c.windows(2).map(|w| ln(w[1]) - ln(w[0])).collect();
    let me = r.iter().sum::<f64>() / 168.0;
    let sd = (r.iter().map(|x| (x - me).powi(2)).sum::<f64>() / 168.0).sqrt();
    let (mut neto, mut todo) = (0.0, 0.0);
    for i in t - 167..=t {
        let (q, v) = (s.volumen_usdt[i], en(s.mas.volumen, i).unwrap_or(f64::NAN));
        let d = ln(q / v / s.cierre[t]) / sd;
        if !(d.is_finite() && q > 0.0 && v > 0.0 && sd > 1e-10) {
            return f64::NAN;
        }
        todo += q;
        if (0.5..=2.0).contains(&d.abs()) {
            neto += d.signum() * q;
        }
    }
    neto / todo
}

/// Cuánto se aparta el reparto de operaciones del último día, en seis trozos, del de las cuatro semanas anteriores.
fn horario(s: &Serie, t: usize) -> f64 {
    let dia = |semana: usize| -> [f64; 6] {
        let fin = t - 168 * semana;
        let x: [f64; 6] = std::array::from_fn(|k| {
            s.operaciones[fin - 23 + 4 * k..fin - 19 + 4 * k]
                .iter()
                .sum()
        });
        let todo: f64 = x.iter().sum();
        x.map(|v| v / todo)
    };
    let hoy = dia(0);
    let otros: Vec<_> = (1..5).map(dia).collect();
    let d = (0..6).map(|k| {
        let normal = otros.iter().map(|x| x[k]).sum::<f64>() / 4.0;
        (hoy[k].sqrt() - normal.sqrt()).powi(2)
    });
    (0.5 * d.sum::<f64>()).sqrt()
}

/// Si dentro de cada hora el precio acaba lejos o cerca de donde se negoció más.
fn fase(s: &Serie, t: usize) -> f64 {
    let (mut suma, mut n) = (0.0, 0);
    for i in t - 23..=t {
        let (alto, bajo, q) = (s.alto[i], s.bajo[i], s.volumen_usdt[i]);
        let v = en(s.mas.volumen, i).unwrap_or(f64::NAN);
        let (antes, fin, medio) = (s.cierre[i - 1], s.cierre[i], q / v);
        let bien = alto > bajo && bajo > 0.0 && q > 0.0 && v > 0.0 && antes > 0.0;
        if bien && (bajo..=alto).contains(&fin) && (bajo..=alto).contains(&medio) {
            let inicio = antes.clamp(bajo, alto);
            suma += ((fin - medio).abs() - (inicio - medio).abs()) / (alto - bajo);
            n += 1;
        }
    }
    if n >= 20 {
        suma / f64::from(n)
    } else {
        f64::NAN
    }
}

/// Las cinco que propuso la app, para las cien monedas de una decisión.
pub fn de_la_app(series: &[&Serie], t: usize) -> Vec<[f64; DE_LA_APP]> {
    let (pares, colas) = (pares(series, t), colas(series, t));
    (series.iter().zip(pares.into_iter().zip(colas)))
        .map(|(s, (pares, colas))| [pares, inventario(s, t), horario(s, t), colas, fase(s, t)])
        .collect()
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::cartera_seis::PLAZAS;

    const N: usize = 40;

    struct Moneda {
        velas: [Vec<f64>; 7],
        contado: Vec<[f64; 3]>,
        abierto: Vec<[f64; 4]>,
        dentro: Vec<Hora>,
    }

    /// Dos familias que se mueven con el mercado, cada una con lo suyo, y algo propio de cada moneda.
    fn mercado() -> Vec<Moneda> {
        let mut x: u64 = 20_261_225;
        let mut azar = || {
            x = (x.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0 - 0.5
        };
        let comun: Vec<[f64; 3]> = (0..HORAS)
            .map(|_| std::array::from_fn(|_| azar() * 0.02))
            .collect();
        (0..N)
            .map(|i| {
                let (mut p, mut oi) = (10.0 + i as f64, 1e6);
                let mut m = Moneda {
                    velas: std::array::from_fn(|_| Vec::new()),
                    contado: vec![],
                    abierto: vec![],
                    dentro: vec![],
                };
                for c in &comun {
                    p *= (c[0] + c[1 + i % 2] + azar() * 0.004).exp();
                    oi *= (azar() * 0.02).exp();
                    let (q, n) = (1e6 * (1.5 + azar()), 1000.0 * (1.5 + azar()));
                    let compra = q * (0.5 + 0.2 * azar());
                    let v = q / (p * (1.0 + 0.001 * azar()));
                    for (s, x) in m
                        .velas
                        .iter_mut()
                        .zip([p, p * 1.004, p * 0.996, q, n, compra, v])
                    {
                        s.push(x);
                    }
                    m.contado.push([
                        p * (1.0 + 0.002 * azar()),
                        q * 0.3 * (1.5 + azar()),
                        q * 0.2,
                    ]);
                    m.abierto.push([oi, oi * p, 1.5 + azar(), 1.2 + azar()]);
                    let mut h: Hora = std::array::from_fn(|_| 1e-4 * (1.5 + azar()));
                    (h[1], h[11]) = (4.0, 60.0);
                    m.dentro.push(h);
                }
                m
            })
            .collect()
    }

    fn series(m: &[Moneda]) -> Vec<Serie<'_>> {
        m.iter()
            .map(|m| Serie {
                cierre: &m.velas[0],
                alto: &m.velas[1],
                bajo: &m.velas[2],
                volumen_usdt: &m.velas[3],
                operaciones: &m.velas[4],
                compra_usdt: &m.velas[5],
                prima: &m.velas[6],
                pago: &m.velas[6],
                fuera: [&[]; PLAZAS],
                mas: Mas {
                    volumen: &m.velas[6],
                    contado: &m.contado,
                    abierto: &m.abierto,
                    dentro: &m.dentro,
                    dormidas: &[],
                },
            })
            .collect()
    }

    /// Todas las cuentas de todas las monedas en una hora.
    fn todo(m: &[Moneda], t: usize) -> Vec<Vec<f64>> {
        let s = series(m);
        let quienes: Vec<&Serie> = s.iter().collect();
        let paso = |s: &&Serie, k: usize| (s.cierre[k] / s.cierre[k - 1]).ln();
        let pasos: Vec<Vec<f64>> = (quienes.iter())
            .map(|s| (t + 1 - MES..=t).map(|k| paso(s, k)).collect())
            .collect();
        let (app, resto) = (de_la_app(&quienes, t), residuos(&pasos));
        (s.iter().zip(app.iter().zip(&resto)))
            .map(|(s, (a, r))| [&a[..], &contado(s, t), &abierto(s, t), r, &dentro(s, t)].concat())
            .collect()
    }

    #[test]
    fn nada_mira_lo_que_viene_despues() {
        let mut m = mercado();
        let t = HORAS - 30;
        let antes = todo(&m, t);
        assert!(antes.iter().flatten().all(|x| x.is_finite()));
        for m in &mut m {
            m.velas.iter_mut().for_each(|v| v[t + 1..].fill(1.0));
            m.contado[t + 1..].fill([1.0; 3]);
            m.abierto[t + 1..].fill([1.0; 4]);
            m.dentro[t + 1..].fill([1.0; 12]);
        }
        assert_eq!(todo(&m, t), antes);
        // y la prueba lo notaría: con una hora más, casi todo cambia
        let despues = todo(&m, t + 1);
        let distintas = (antes.iter().flatten())
            .zip(despues.iter().flatten())
            .filter(|(a, b)| a != b);
        assert!(distintas.count() > N * 30);
    }

    #[test]
    fn lo_que_explica_el_mercado_no_es_residuo() {
        let mut m = mercado();
        let t = HORAS - 1;
        // una moneda sube un 6 % por su cuenta en el último día
        for (k, p) in m[4].velas[0].iter_mut().skip(HORAS - 24).enumerate() {
            *p *= 1.0 + 0.0025 * (k + 1) as f64;
        }
        let f = todo(&m, t);
        let r = |i: usize, k: usize| f[i][DE_LA_APP + DEL_CONTADO + DEL_ABIERTO + k];
        assert!(
            (0..N).all(|i| (0.5..1.0).contains(&r(i, 6))),
            "lo explicado"
        );
        let otras = (0..N)
            .filter(|i| *i != 4)
            .map(|i| r(i, 1).abs())
            .fold(0.0, f64::max);
        assert!(r(4, 1) > 1.5 * otras, "{} y {otras}", r(4, 1));
        // las de su familia son sus vecinas: sus movimientos se parecen y los de la otra no
        let familia = |k: usize| {
            (0..N)
                .filter(move |i| i % 2 == k)
                .map(|i| f[i][0])
                .sum::<f64>()
                / 20.0
        };
        let suya = |i: usize, k: usize| (f[i][0] - familia(k)).abs();
        assert!((0..N).all(|i| suya(i, i % 2) < suya(i, 1 - i % 2)), "pares");
    }

    #[test]
    fn el_contado_que_va_igual_no_dice_nada() {
        let mut m = mercado();
        for m in &mut m {
            for (t, c) in m.contado.iter_mut().enumerate() {
                *c = [
                    m.velas[0][t] / 1000.0,
                    m.velas[3][t] / 2.0,
                    m.velas[5][t] / 2.0,
                ];
            }
        }
        let f = contado(&series(&m)[3], HORAS - 1);
        for (k, sale) in [(0, 0.0), (1, 0.5f64.ln()), (2, 0.0), (6, 0.0)] {
            assert!((f[k] - sale).abs() < 1e-9, "{k}: {}", f[k]);
        }
        m[3].contado.clear();
        assert!(contado(&series(&m)[3], HORAS - 1)
            .iter()
            .all(|x| x.is_nan()));
    }

    #[test]
    fn el_interes_abierto_vale_seis_horas_mas() {
        let mut m = mercado();
        let t = HORAS - 1;
        let hace = |m: &[Moneda], t: usize| abierto(&series(m)[0], t)[4];
        let ultimo = m[0].abierto[t - 6][2].ln();
        m[0].abierto[t - 5..].fill([f64::NAN; 4]);
        assert_eq!(hace(&m, t), ultimo);
        m[0].abierto[t - 6] = [f64::NAN; 4];
        assert!(hace(&m, t).is_nan());
    }

    #[test]
    fn una_hora_a_mano() {
        let mut minutos = vec![[100.0, 10.0, 6.0]; 60];
        minutos[1][0] = 101.0;
        minutos[15][2] = 10.0; // en el minuto 15 sólo se compra
        let h = horas(&minutos);
        assert_eq!(h.len(), 1);
        let a = 1.01f64.ln();
        let bien = [
            0.8,
            4.0,
            40.0,
            600.0,
            2.0 * a * a,
            0.0,
            a * a,
            a,
            -a * a,
            0.0,
            20.0 * a,
            59.0,
        ];
        for (k, (x, y)) in h[0].iter().zip(bien).enumerate() {
            assert!((x - y).abs() < 1e-12, "{k}: {x} y {y}");
        }
        // con menos de media hora de minutos, esa hora no cuenta
        minutos[..31].fill([f64::NAN; 3]);
        assert!(horas(&minutos)[0][11] < 30.0);
    }

    #[test]
    fn los_giros_dan_los_vectores_propios() {
        let a = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, -0.2],
            vec![0.5, -0.2, 1.0],
        ];
        let (valores, v) = propios(&mut a.clone());
        for k in 0..3 {
            for i in 0..3 {
                let av: f64 = (0..3).map(|j| a[i][j] * v[j][k]).sum();
                assert!((av - valores[k] * v[i][k]).abs() < 1e-10);
            }
        }
        assert!((valores.iter().sum::<f64>() - 8.0).abs() < 1e-10);
    }
}
