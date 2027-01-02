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
        let mut vistos = vec![false; a.len()];
        let mut i = 0;
        while let Some(&(escrito, pasos)) = sitios.get(i) {
            let e = a.get(escrito)?;
            if std::mem::replace(&mut vistos[escrito], true) {
                return None;
            }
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
        if i != a.len() {
            return None;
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

    /// Lo que da [`Bosque::nota`] con cada fila, mucho antes. Se va árbol a árbol y no fila a fila: un árbol cabe en la memoria
    /// que el procesador tiene más a mano, y el bosque entero, no.
    pub(crate) fn notas<const N: usize>(&self, filas: &[[f64; N]]) -> Vec<f64> {
        // Con más de dieciséis no compila
        let () = const { [(); 17][N] };
        debug_assert!(filas.iter().flatten().all(|x| x.is_finite()));
        let en_corto = |x: &[f64; N]| {
            let mut mira = [0f32; 16];
            mira.iter_mut().zip(x).for_each(|(m, x)| *m = *x as f32);
            mira
        };
        let miran: Vec<_> = filas.iter().map(en_corto).collect();
        let mut sumas = vec![self.base; filas.len()];
        for a in &self.arboles {
            let (nodos, valen) = (&self.nodos[a.empieza..], &self.valen[a.empieza..]);
            for (sumas, miran) in sumas.chunks_mut(8).zip(miran.chunks(8)) {
                let mut va = [0usize; 8];
                for _ in 0..a.hondo {
                    for (va, mira) in va.iter_mut().zip(miran) {
                        let n = nodos[*va];
                        // Al leerlo se miró que no pide ninguna medida que no haya
                        let x = mira[usize::from(n.medida) % 16];
                        *va = usize::from(n.menor) + usize::from(x > n.corte);
                    }
                }
                for (suma, va) in sumas.iter_mut().zip(va) {
                    *suma += f64::from(valen[va]);
                }
            }
        }
        sumas
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn lee(nodos: &[(u8, [u16; 2])]) -> Option<Bosque> {
        let mut b = 0.5f64.to_le_bytes().to_vec();
        b.extend(1u32.to_le_bytes());
        b.extend((nodos.len() as u32).to_le_bytes());
        for (k, &(medida, hijos)) in nodos.iter().enumerate() {
            b.extend([medida, 0, 0, 0]);
            b.extend(0f32.to_le_bytes());
            b.extend((k as f32).to_le_bytes());
            for h in hijos {
                b.extend(h.to_le_bytes());
            }
        }
        Bosque::lee(&mut Lector(&b), 1)
    }

    #[test]
    fn de_golpe_y_fila_a_fila_dan_lo_mismo() {
        let mut x = 88_172_645_463_325_252u64;
        let mut azar = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        // Cincuenta árboles al azar, unos de una hoja y otros de muchos pasos, con cortes que caen justo en los datos
        let mut b = 0.25f64.to_le_bytes().to_vec();
        b.extend(50u32.to_le_bytes());
        for _ in 0..50 {
            let ramas = azar(40) as u16;
            let mut nodos = vec![(HOJA, [0u16; 2])];
            for _ in 0..ramas {
                let hojas: Vec<_> = (0..nodos.len()).filter(|i| nodos[*i].0 == HOJA).collect();
                let i = hojas[azar(hojas.len() as u64) as usize];
                let n = nodos.len() as u16;
                nodos[i] = (azar(12) as u8, [n, n + 1]);
                nodos.extend([(HOJA, [0; 2]); 2]);
            }
            b.extend((nodos.len() as u32).to_le_bytes());
            for (medida, hijos) in nodos {
                b.extend([medida, 0, 0, 0]);
                b.extend((azar(9) as f32 / 4.0 - 1.0).to_le_bytes());
                b.extend((azar(1_000) as f32 / 977.0).to_le_bytes());
                b.extend(hijos.map(u16::to_le_bytes).as_flattened());
            }
        }
        let bosque = Bosque::lee(&mut Lector(&b), 12).unwrap();
        for cuantas in [0, 1, 7, 8, 9, 195] {
            let filas: Vec<[f64; 12]> = (0..cuantas)
                .map(|_| std::array::from_fn(|_| azar(9) as f64 / 4.0 - 1.0))
                .collect();
            let una_a_una: Vec<_> = filas.iter().map(|x| bosque.nota(x).to_bits()).collect();
            let de_golpe = bosque.notas(&filas).into_iter().map(f64::to_bits);
            assert!(de_golpe.eq(una_a_una), "{cuantas}");
        }
    }

    #[test]
    fn desde_la_raiz_se_llega_una_vez_a_cada_nodo() {
        let hoja = (HOJA, [0, 0]);
        let rama = (0, [1, 2]);
        let bien = lee(&[rama, hoja, hoja]).unwrap();
        assert_eq!(bien.nota(&[0.0]).to_bits(), 1.5f64.to_bits());
        assert_eq!(bien.nota(&[1.0]).to_bits(), 2.5f64.to_bits());
        assert!(lee(&[rama, hoja, hoja, hoja]).is_none(), "una hoja suelta");
        // Hay tres visitas y tres nodos, pero uno se repite y otro queda suelto.
        assert!(lee(&[(0, [1, 1]), hoja, hoja]).is_none());
        assert!(lee(&[rama, (0, [3, 4]), (0, [4, 5]), hoja, hoja, hoja]).is_none());
    }
}
