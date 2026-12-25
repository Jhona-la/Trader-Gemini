//! La tercera clase de modelo de la cartera: por plazo, la misma red neuronal entrenada desde diez
//! arranques distintos, y la media de todas. Dos capas ocultas de 64 y 32.
//!
//! Aprende como `MLPRegressor` de scikit-learn, que es con lo que se midió (PREREGISTRO_REDES.md, Consejo,
//! 24 dic 2026): Adam, error cuadrático, lotes de 8.192 y ocho pasadas. Con tres arranques, cambiar el azar
//! cambiaba la mitad del resultado; por eso son diez.

use crate::cartera_seis::MEDIDAS;

const A: usize = 64;
const B: usize = 32;
// Todos los números de una red van seguidos: pesos y constantes de cada capa.
const B1: usize = MEDIDAS * A;
const W2: usize = B1 + A;
const B2: usize = W2 + A * B;
const W3: usize = B2 + B;
const B3: usize = W3 + B;
const NUMEROS: usize = B3 + 1;

const ARRANQUES: u64 = 10;
const PASADAS: usize = 8;
const LOTE: usize = 8192;
const RITMO: f32 = 1e-3;
const CASTIGO: f32 = 1e-3;
/// Una entrada tipificada no pasa de aquí.
const EXTREMO: f32 = 6.0;
/// Ni una medida, ni una etiqueta, ni un número de la red: así ninguna cuenta puede desbordar.
const TOPE: f32 = 1e3;

#[derive(Clone, Debug, PartialEq)]
pub struct Redes {
    media: [f32; MEDIDAS],
    desvio: [f32; MEDIDAS],
    redes: Vec<Vec<f32>>,
}

/// Lo que sale de cada capa con una fila.
struct Salida {
    h1: [f32; A],
    h2: [f32; B],
    y: f32,
}

fn suma(destino: &mut [f32], por: f32, fila: &[f32]) {
    for (d, f) in destino.iter_mut().zip(fila) {
        *d += por * f;
    }
}

fn adelante(p: &[f32], x: &[f32; MEDIDAS]) -> Salida {
    let mut h1 = [0.0; A];
    h1.copy_from_slice(&p[B1..W2]);
    for (x, w) in x.iter().zip(p.as_chunks::<A>().0) {
        suma(&mut h1, *x, w);
    }
    let h1 = h1.map(|v| v.max(0.0));
    let mut h2 = [0.0; B];
    h2.copy_from_slice(&p[B2..W3]);
    for (x, w) in h1.iter().zip(p[W2..].as_chunks::<B>().0) {
        suma(&mut h2, *x, w);
    }
    let h2 = h2.map(|v| v.max(0.0));
    let y = p[B3] + h2.iter().zip(&p[W3..]).map(|(a, b)| a * b).sum::<f32>();
    Salida { h1, h2, y }
}

/// Suma a `g` lo que cambia el error de una fila con cada número de la red.
fn atras(p: &[f32], g: &mut [f32], x: &[f32; MEDIDAS], s: &Salida, error: f32) {
    let mut d2 = [0.0; B];
    for (k, d) in d2.iter_mut().enumerate() {
        g[W3 + k] += s.h2[k] * error;
        if s.h2[k] > 0.0 {
            *d = p[W3 + k] * error;
        }
    }
    g[B3] += error;
    suma(&mut g[B2..W3], 1.0, &d2);
    let mut d1 = [0.0; A];
    for (j, d) in d1.iter_mut().enumerate() {
        if s.h1[j] > 0.0 {
            let fila = W2 + j * B..W2 + (j + 1) * B;
            *d = p[fila.clone()].iter().zip(&d2).map(|(a, b)| a * b).sum();
            suma(&mut g[fila], s.h1[j], &d2);
        }
    }
    suma(&mut g[B1..W2], 1.0, &d1);
    for (x, g) in x.iter().zip(g[..B1].as_chunks_mut::<A>().0) {
        suma(g, *x, &d1);
    }
}

/// splitmix64.
struct Azar(u64);

impl Azar {
    fn siguiente(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Entre -1 y 1.
    fn parejo(&mut self) -> f32 {
        ((self.siguiente() >> 11) as f64 / (1u64 << 52) as f64 - 1.0) as f32
    }

    fn baraja(&mut self, orden: &mut [u32]) {
        for i in (1..orden.len()).rev() {
            let j = (u128::from(self.siguiente()) * (i as u128 + 1)) >> 64;
            orden.swap(i, j as usize);
        }
    }
}

impl Redes {
    /// Una fila por etiqueta, como `seis_entrena::entrena`. Cada arranque va en su hilo: el resultado no
    /// depende de cuántos núcleos haya.
    pub fn entrena(x: &[f32], y: &[f32]) -> Result<Self, &'static str> {
        Self::con(ARRANQUES, x, y)
    }

    fn con(arranques: u64, x: &[f32], y: &[f32]) -> Result<Self, &'static str> {
        let n = y.len();
        if n == 0 || u32::try_from(n).is_err() || n.checked_mul(MEDIDAS) != Some(x.len()) {
            return Err("se necesita una fila de medidas por etiqueta");
        }
        if !x.iter().chain(y).all(|v| v.abs() <= TOPE) {
            return Err("medida o etiqueta fuera de escala");
        }
        let columna = |j: usize| x.iter().skip(j).step_by(MEDIDAS).map(|v| f64::from(*v));
        let media: [f64; MEDIDAS] = std::array::from_fn(|j| columna(j).sum::<f64>() / n as f64);
        let desvio = std::array::from_fn(|j| {
            let q = columna(j).map(|v| (v - media[j]).powi(2)).sum::<f64>();
            ((q / n as f64).sqrt() + 1e-6) as f32
        });
        let mut modelo = Self {
            media: media.map(|v| v as f32),
            desvio,
            redes: Vec::new(),
        };
        let comun = &modelo;
        let redes = std::thread::scope(|s| {
            let hilos: Vec<_> = (1..=arranques)
                .map(|semilla| s.spawn(move || comun.ajusta(x, y, Azar(semilla))))
                .collect();
            hilos
                .into_iter()
                .map(|h| h.join())
                .collect::<Result<_, _>>()
        });
        modelo.redes = redes.map_err(|_| "se rompió un entrenamiento")?;
        if !modelo.redes.iter().flatten().all(|v| v.abs() <= TOPE) {
            return Err("la red no aprendió: se le fue un número");
        }
        Ok(modelo)
    }

    fn tipifica(&self, x: impl Iterator<Item = f32>) -> [f32; MEDIDAS] {
        let mut z = [0.0; MEDIDAS];
        for ((z, x), (m, d)) in z.iter_mut().zip(x).zip(self.media.iter().zip(&self.desvio)) {
            *z = ((x - m) / d).clamp(-EXTREMO, EXTREMO);
        }
        z
    }

    fn ajusta(&self, x: &[f32], y: &[f32], mut azar: Azar) -> Vec<f32> {
        let mut p = vec![0.0f32; NUMEROS];
        for (zona, entran, salen) in [(0..W2, MEDIDAS, A), (W2..W3, A, B), (W3..NUMEROS, B, 1)] {
            let tope = (6.0 / (entran + salen) as f32).sqrt();
            p[zona].fill_with(|| tope * azar.parejo());
        }
        let (mut m, mut v) = (vec![0.0f32; NUMEROS], vec![0.0f32; NUMEROS]);
        let (mut m1, mut v1) = (1.0f64, 1.0f64);
        let mut orden: Vec<u32> = (0..y.len() as u32).collect();
        for _ in 0..PASADAS {
            azar.baraja(&mut orden);
            for lote in orden.chunks(LOTE) {
                let mut g = vec![0.0f32; NUMEROS];
                for i in lote.iter().map(|i| *i as usize) {
                    let z = self.tipifica(x[i * MEDIDAS..][..MEDIDAS].iter().copied());
                    let s = adelante(&p, &z);
                    atras(&p, &mut g, &z, &s, s.y - y[i]);
                }
                // el castigo es a los pesos, no a las constantes
                for zona in [0..B1, W2..B2, W3..B3] {
                    suma(&mut g[zona.clone()], CASTIGO, &p[zona]);
                }
                m1 *= 0.9;
                v1 *= 0.999;
                let ritmo = RITMO * ((1.0 - v1).sqrt() / (1.0 - m1)) as f32;
                for ((p, g), (m, v)) in p.iter_mut().zip(&g).zip(m.iter_mut().zip(&mut v)) {
                    let g = g / lote.len() as f32;
                    *m = 0.9 * *m + 0.1 * g;
                    *v = 0.999 * *v + 0.001 * g * g;
                    *p -= ritmo * *m / (v.sqrt() + 1e-8);
                }
            }
        }
        p
    }

    /// La media de las redes.
    pub fn nota(&self, x: &[f64; MEDIDAS]) -> f64 {
        let z = self.tipifica(x.iter().map(|v| *v as f32));
        let notas = self.redes.iter().map(|p| f64::from(adelante(p, &z).y));
        notas.sum::<f64>() / self.redes.len() as f64
    }

    pub fn escribe(&self, destino: &mut Vec<u8>) {
        let mut pon = |x: &[f32]| x.iter().for_each(|v| destino.extend(v.to_le_bytes()));
        pon(&self.media);
        pon(&self.desvio);
        pon(&[self.redes.len() as f32]);
        self.redes.iter().for_each(|p| pon(p));
    }

    /// `trae` da el siguiente número del archivo, o `None` si se acaba. El archivo es de `medidas`, y la `k` suya va en
    /// `sitio(k)`; las que no conoce entran con peso cero.
    pub fn lee(
        medidas: usize,
        sitio: impl Fn(usize) -> usize,
        mut trae: impl FnMut() -> Option<f32>,
    ) -> Option<Self> {
        let mut uno = || trae().filter(|v| v.abs() <= TOPE);
        let mut varios = |n: usize| (0..n).map(|_| uno()).collect::<Option<Vec<f32>>>();
        let (mut media, mut desvio) = ([0.0; MEDIDAS], [1.0; MEDIDAS]);
        for x in [&mut media, &mut desvio] {
            for (k, v) in varios(medidas)?.into_iter().enumerate() {
                x[sitio(k)] = v;
            }
        }
        let cuantas = varios(1)?[0];
        let mut una = || {
            let mut p = vec![0.0; B1];
            let entran = varios(medidas * A)?;
            for (k, w) in entran.as_chunks::<A>().0.iter().enumerate() {
                p[sitio(k) * A..][..A].copy_from_slice(w);
            }
            p.extend(varios(NUMEROS - B1)?);
            Some(p)
        };
        let redes = (0..cuantas as u32).map(|_| una()).collect::<Option<_>>()?;
        let bien = cuantas >= 1.0 && cuantas.fract() == 0.0 && desvio.iter().all(|d| *d > 0.0);
        bien.then_some(Self {
            media,
            desvio,
            redes,
        })
    }
}

/// Redes de mentira que repiten la medida `k`, con su signo.
#[cfg(test)]
pub(crate) fn que_repite(k: usize, signo: f32) -> Redes {
    let mut p = vec![0.0; NUMEROS];
    for (j, s) in [(0, 1.0), (1, -1.0)] {
        p[k * A + j] = s;
        p[W2 + j * B + j] = 1.0;
        p[W3 + j] = s * signo;
    }
    Redes {
        media: [0.0; MEDIDAS],
        desvio: [1.0; MEDIDAS],
        redes: vec![p; 2],
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn fila(azar: &mut Azar) -> [f32; MEDIDAS] {
        std::array::from_fn(|_| azar.parejo())
    }

    /// Cada número de la red, movido un poco, cambia el error lo que dice `atras`.
    #[test]
    fn el_gradiente_es_el_de_verdad() {
        let mut azar = Azar(7);
        let p: Vec<f32> = (0..NUMEROS).map(|_| 0.3 * azar.parejo()).collect();
        let (x, y) = (fila(&mut azar), 0.7f32);
        let s = adelante(&p, &x);
        assert!(s.h2.iter().any(|h| *h > 0.0) && s.h2.contains(&0.0));
        let mut g = vec![0.0; NUMEROS];
        atras(&p, &mut g, &x, &s, s.y - y);
        let error = |p: &[f32]| f64::from(adelante(p, &x).y - y).powi(2) / 2.0;
        let mut distintos = 0;
        for i in (0..NUMEROS).step_by(7).chain([B1, B2, W3, B3]) {
            let mueve = |d: f32| {
                let mut q = p.clone();
                q[i] += d;
                error(&q)
            };
            let medido = (mueve(1e-2) - mueve(-1e-2)) / 2e-2;
            // junto a un codo la recta no vale: se admiten unos pocos
            distintos += usize::from((medido - f64::from(g[i])).abs() > 2e-3);
        }
        assert!(distintos < NUMEROS / 7 / 50, "{distintos}");
    }

    /// Un dibujo que ninguna recta aprende: el producto de dos medidas.
    #[test]
    fn aprende_lo_que_una_recta_no_puede() {
        let mut azar = Azar(11);
        let n = 120_000;
        let filas: Vec<_> = (0..n).map(|_| fila(&mut azar)).collect();
        let verdad = |x: &[f32; MEDIDAS]| 3.0 * x[4] * x[9] + 0.5 * x[20];
        let y: Vec<f32> = filas.iter().map(|x| verdad(x) + azar.parejo()).collect();
        let x: Vec<f32> = filas.iter().flatten().copied().collect();
        let r = Redes::con(2, &x, &y).unwrap();
        let nuevas: Vec<_> = (0..4000).map(|_| fila(&mut azar)).collect();
        let (mut falta, mut todo) = (0.0, 0.0);
        for x in &nuevas {
            let v = f64::from(verdad(x));
            falta += (r.nota(&x.map(f64::from)) - v).powi(2);
            todo += v * v;
        }
        assert!(falta < 0.5 * todo, "deja sin explicar {}", falta / todo);
        assert_eq!(r, Redes::con(2, &x, &y).unwrap(), "no es repetible");

        let mut b = Vec::new();
        r.escribe(&mut b);
        assert_eq!(b.len(), 4 * (2 * MEDIDAS + 1 + 2 * NUMEROS));
        let lee = |b: &[u8]| {
            let mut n = b.as_chunks::<4>().0.iter();
            Redes::lee(MEDIDAS, |k| k, || Some(f32::from_le_bytes(*n.next()?)))
        };
        assert_eq!(lee(&b).as_ref(), Some(&r));
        assert!(lee(&b[..b.len() - 4]).is_none(), "cortado");
        for (donde, malo) in [
            (MEDIDAS, 0.0f32),
            (2 * MEDIDAS, 0.0),
            (2 * MEDIDAS, 2.5),
            (2 * MEDIDAS, 3.0),
            (2 * MEDIDAS + 1 + B1, f32::MAX),
            (0, f32::NAN),
        ] {
            let mut b = b.clone();
            b[4 * donde..][..4].copy_from_slice(&malo.to_le_bytes());
            assert!(lee(&b).is_none(), "{malo} en el sitio {donde}");
        }

        // De un archivo que no conoce la medida 7 sale la misma red con esa medida a peso cero.
        let sin = |x: &[f32], a: usize| [&x[..7 * a], &x[8 * a..]].concat();
        let mut corto = [sin(&r.media, 1), sin(&r.desvio, 1), vec![2.0]].concat();
        let mut ciega = r;
        (ciega.media[7], ciega.desvio[7]) = (0.0, 1.0);
        for p in &mut ciega.redes {
            corto.extend(sin(&p[..B1], A));
            corto.extend(&p[B1..]);
            p[7 * A..8 * A].fill(0.0);
        }
        let mut n = corto.into_iter();
        let leida = Redes::lee(MEDIDAS - 1, |k| k + usize::from(k >= 7), || n.next());
        assert_eq!((leida, n.next()), (Some(ciega), None));
    }

    /// El último lote puede ser de una fila, y también enseña.
    #[test]
    fn una_fila_sola_tambien_ensena() {
        let nota = |y| {
            let r = Redes::entrena(&[0.0; MEDIDAS], &[y]).unwrap();
            r.nota(&[0.0; MEDIDAS])
        };
        assert!(nota(100.0) > nota(-100.0));
    }

    #[test]
    fn no_entrena_con_datos_rotos() {
        assert!(Redes::entrena(&[], &[]).is_err());
        assert!(Redes::entrena(&[0.0; MEDIDAS - 1], &[1.0]).is_err());
        let mut x = [0.0; MEDIDAS];
        x[3] = f32::NAN;
        assert!(Redes::entrena(&x, &[1.0]).is_err());
        for y in [f32::INFINITY, 1e21] {
            assert!(Redes::entrena(&[0.0; MEDIDAS], &[y]).is_err());
        }
    }
}
