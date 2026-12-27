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

pub(crate) const HOJA: u8 = u8::MAX;

/// Un nodo, en ocho bytes: a `menor` cuando la medida no pasa de `corte`, y si pasa, al que va detrás. Una hoja no lleva a
/// ningún sitio: vuelve a sí misma.
#[derive(Clone, Copy, Debug)]
struct Nodo {
    corte: f32,
    medida: u8,
    menor: u16,
}

/// Dónde empieza cada árbol y cuántos pasos hay hasta su hoja más honda.
#[derive(Clone, Copy, Debug)]
struct Arbol {
    empieza: usize,
    hondo: usize,
}

/// Todos los árboles seguidos en memoria. Se bajan de ocho en ocho y sin una sola bifurcación, que es lo que tarda: el
/// procesador no puede adivinar hacia qué lado va un dato, y equivocarse le cuesta más que la cuenta.
#[derive(Clone, Debug)]
pub(crate) struct Bosque {
    base: f64,
    arboles: Vec<Arbol>,
    nodos: Vec<Nodo>,
    /// Lo que vale cada nodo si es una hoja.
    valen: Vec<f32>,
}

/// Un nodo como viene escrito: si `medida` es [`HOJA`] vale `valor`; si no, a `hijos[0]` cuando no pasa de `corte`.
struct Escrito {
    medida: u8,
    corte: f32,
    valor: f32,
    hijos: [u16; 2],
}

impl Bosque {
    /// `None` si está cortado, si mira una medida que no hay o si un árbol no termina.
    pub(crate) fn lee(l: &mut Lector, medidas: usize) -> Option<Self> {
        let (base, cuantos) = (l.f64()?, l.u32()?);
        let mut b = Self {
            base,
            arboles: Vec::new(),
            nodos: Vec::new(),
            valen: Vec::new(),
        };
        for _ in 0..cuantos {
            let n = l.u32()?;
            let mut a = Vec::new();
            for i in 0..n {
                let nodo = Escrito {
                    medida: l.trae::<4>()?[0],
                    corte: l.f32()?,
                    valor: l.f32()?,
                    hijos: [l.u16()?, l.u16()?],
                };
                // los hijos van siempre detrás: así ningún recorrido da vueltas
                let bien = nodo.medida == HOJA
                    || usize::from(nodo.medida) < medidas
                        && (nodo.hijos.iter()).all(|h| (i + 1..n).contains(&usize::from(*h)));
                if !bien {
                    return None;
                }
                a.push(nodo);
            }
            b.planta(&a)?;
        }
        // Los de parecida hondura juntos: así ninguno espera a otro mucho más hondo
        b.arboles.sort_by_key(|a| a.hondo);
        (!b.arboles.is_empty()).then_some(b)
    }

    /// Pone un árbol detrás de los demás, con los dos hijos de cada nodo juntos.
    fn planta(&mut self, a: &[Escrito]) -> Option<()> {
        let empieza = self.nodos.len();
        // De cada sitio, qué nodo de los escritos va en él y a cuántos pasos está
        let mut sitios = vec![(0usize, 0usize)];
        let mut i = 0;
        while let Some(&(escrito, pasos)) = sitios.get(i) {
            let e = a.get(escrito)?;
            let menor = if e.medida == HOJA { i } else { sitios.len() };
            let hoja = e.medida == HOJA;
            self.nodos.push(Nodo {
                corte: if hoja { f32::INFINITY } else { e.corte },
                medida: if hoja { 0 } else { e.medida },
                menor: u16::try_from(menor).ok()?,
            });
            self.valen.push(if hoja { e.valor } else { 0.0 });
            if !hoja {
                sitios.extend(e.hijos.map(|h| (usize::from(h), pasos + 1)));
            }
            i += 1;
        }
        let hondo = sitios.last()?.1;
        self.arboles.push(Arbol { empieza, hondo });
        Some(())
    }

    pub(crate) fn nota(&self, x: &[f64]) -> f64 {
        debug_assert!(x.iter().all(|x| x.is_finite()));
        // Aprendió con números de 32 bits, y muchos cortes caen justo en un dato. Con sitio para cualquier medida no hay que
        // mirar si se sale
        let mut mira = [0f32; 256];
        mira.iter_mut().zip(x).for_each(|(m, x)| *m = *x as f32);
        let mut suma = self.base;
        for juntos in self.arboles.chunks(8) {
            let mut va = [0usize; 8];
            let hondo = juntos.iter().map(|a| a.hondo).max().unwrap_or(0);
            for _ in 0..hondo {
                for (va, a) in va.iter_mut().zip(juntos) {
                    let n = self.nodos[a.empieza + *va];
                    *va = usize::from(n.menor) + usize::from(mira[usize::from(n.medida)] > n.corte);
                }
            }
            for (va, a) in va.iter().zip(juntos) {
                suma += f64::from(self.valen[a.empieza + va]);
            }
        }
        suma
    }
}
