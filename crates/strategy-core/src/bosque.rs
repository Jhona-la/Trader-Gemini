//! Un bosque: muchos árboles de decisión que se suman. Lo usan los modelos de las monedas y lo aprendido de los cierres de
//! la bolsa.

/// Lee números seguidos de un archivo.
pub(crate) struct Lector<'a>(pub(crate) &'a [u8]);

impl Lector<'_> {
    pub(crate) fn trae<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (a, b) = self.0.split_first_chunk::<N>()?;
        self.0 = b;
        Some(*a)
    }
    pub(crate) fn u32(&mut self) -> Option<usize> {
        self.trae().map(|b| u32::from_le_bytes(b) as usize)
    }
    pub(crate) fn f64(&mut self) -> Option<f64> {
        self.trae()
            .map(f64::from_le_bytes)
            .filter(|x| x.is_finite())
    }
    pub(crate) fn f32(&mut self) -> Option<f32> {
        self.trae()
            .map(f32::from_le_bytes)
            .filter(|x| x.is_finite())
    }
    fn u16(&mut self) -> Option<u16> {
        self.trae().map(u16::from_le_bytes)
    }
}

/// Un nodo: si `medida` es [`HOJA`] vale `valor`; si no, a `menor` cuando no pasa de `corte`.
#[derive(Clone, Copy, Debug)]
struct Nodo {
    medida: u8,
    corte: f32,
    valor: f32,
    menor: u16,
    mayor: u16,
}
pub(crate) const HOJA: u8 = u8::MAX;

#[derive(Clone, Debug)]
pub(crate) struct Bosque {
    base: f64,
    arboles: Vec<Vec<Nodo>>,
}

impl Bosque {
    /// `None` si está cortado, si mira una medida que no hay o si un árbol no termina.
    pub(crate) fn lee(l: &mut Lector, medidas: usize) -> Option<Self> {
        let (base, cuantos) = (l.f64()?, l.u32()?);
        let mut arboles = Vec::new();
        for _ in 0..cuantos {
            let n = l.u32()?;
            let mut a = Vec::new();
            for i in 0..n {
                let nodo = Nodo {
                    medida: l.trae::<4>()?[0],
                    corte: l.f32()?,
                    valor: l.f32()?,
                    menor: l.u16()?,
                    mayor: l.u16()?,
                };
                // los hijos van siempre detrás: así ningún recorrido da vueltas
                let bien = nodo.medida == HOJA
                    || usize::from(nodo.medida) < medidas
                        && [nodo.menor, nodo.mayor]
                            .iter()
                            .all(|h| (i + 1..n).contains(&usize::from(*h)));
                if !bien {
                    return None;
                }
                a.push(nodo);
            }
            if a.is_empty() {
                return None;
            }
            arboles.push(a);
        }
        (!arboles.is_empty()).then_some(Self { base, arboles })
    }

    pub(crate) fn nota(&self, x: &[f64]) -> f64 {
        debug_assert!(x.iter().all(|x| x.is_finite()));
        let hoja = |a: &Vec<Nodo>| {
            let mut n = a[0];
            while n.medida != HOJA {
                // aprendió con números de 32 bits, y muchos cortes caen justo en un dato
                let va = x[usize::from(n.medida)] as f32 <= n.corte;
                n = a[usize::from(if va { n.menor } else { n.mayor })];
            }
            f64::from(n.valor)
        };
        self.base + self.arboles.iter().map(hoja).sum::<f64>()
    }
}
