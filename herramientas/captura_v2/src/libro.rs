//! Un lado del libro de precios, hecho para lo que la cinta hace con el: dar
//! unos pasos desde el ultimo precio que toco, leerlo y cambiarlo.
//!
//! Los precios van en orden y en trozos seguidos en memoria, y el libro
//! recuerda donde toco por ultima vez. Hace lo mismo que un `BTreeMap` de
//! precio a cantidad, que buscaba desde arriba cada vez, y un diccionario con
//! la cantidad que tenia antes cada precio.

use super::Mapa;

const CABEN: usize = 64;

struct Trozo {
    n: usize,
    precio: [i64; CABEN],
    cantidad: [i64; CABEN],
    antes: [i64; CABEN],
    /// Un bit por precio: si se sabe lo que tenia antes.
    con_antes: u64,
}

/// Donde esta un precio, o donde iria: el primero que no es menor.
#[derive(Clone, Copy)]
struct Sitio {
    precio: i64,
    trozo: usize,
    i: usize,
    esta: bool,
}

#[derive(Default)]
pub struct Libro {
    trozos: Vec<Box<Trozo>>,
    /// El ultimo precio de cada trozo, juntos para buscar.
    techos: Vec<i64>,
    /// Lo que tenia cada precio que ya no esta.
    idos: Mapa<i64, i64>,
    dedo: Option<Sitio>,
}

impl Libro {
    pub fn primero(&self) -> Option<i64> {
        self.trozos.first().map(|t| t.precio[0])
    }

    pub fn ultimo(&self) -> Option<i64> {
        self.techos.last().copied()
    }

    fn sitio(&mut self, precio: i64) -> Sitio {
        if let Some(d) = self.dedo.filter(|d| d.precio == precio) {
            return d;
        }
        let trozo = self.techos.partition_point(|t| *t < precio);
        let (i, esta) = self.trozos.get(trozo).map_or((0, false), |t| {
            let i = t.precio[..t.n].partition_point(|p| *p < precio);
            (i, t.precio[i] == precio)
        });
        let d = Sitio {
            precio,
            trozo,
            i,
            esta,
        };
        self.dedo = Some(d);
        d
    }

    /// Su trozo y su lugar en el, si esta.
    fn donde(&mut self, precio: i64) -> Option<(&mut Trozo, usize)> {
        let d = self.sitio(precio);
        d.esta.then(|| (&mut *self.trozos[d.trozo], d.i))
    }

    pub fn cantidad(&mut self, precio: i64) -> Option<i64> {
        self.donde(precio).map(|(t, i)| t.cantidad[i])
    }

    /// La cantidad que tenia antes de la de ahora, si alguna vez cambio.
    pub fn antes(&mut self, precio: i64) -> Option<i64> {
        let (t, i) = self.donde(precio)?;
        (t.con_antes >> i & 1 == 1).then(|| t.antes[i])
    }

    /// El que esta `pasos` por encima de este sitio: con 0, el del sitio.
    fn subiendo(&self, mut trozo: usize, i: usize, pasos: u64) -> Option<i64> {
        let mut i = usize::try_from(pasos).ok()?.checked_add(i)?;
        loop {
            let t = self.trozos.get(trozo)?;
            if i < t.n {
                return Some(t.precio[i]);
            }
            i -= t.n;
            trozo += 1;
        }
    }

    /// El que esta `pasos` por debajo: con 1, el anterior al sitio.
    fn bajando(&self, mut trozo: usize, i: usize, pasos: u64) -> Option<(usize, usize)> {
        let mut faltan = usize::try_from(pasos).ok()?;
        let mut i = i;
        while faltan > i {
            faltan -= i;
            trozo = trozo.checked_sub(1)?;
            i = self.trozos[trozo].n;
        }
        Some((trozo, i - faltan))
    }

    /// El que esta `r` puestos por encima de `cima`, o por debajo si es
    /// negativo; con 0, ella misma si esta.
    pub fn desde(&mut self, cima: i64, r: i64) -> Option<i64> {
        let d = self.sitio(cima);
        let pasos = r.unsigned_abs();
        if r < 0 {
            let (t, i) = self.bajando(d.trozo, d.i, pasos)?;
            return Some(self.trozos[t].precio[i]);
        }
        if d.esta {
            return self.subiendo(d.trozo, d.i, pasos);
        }
        self.subiendo(d.trozo, d.i, pasos.checked_sub(1)?)
    }

    /// El numero `r` + 1 de los que estan por encima de `precio`.
    pub fn despues(&mut self, precio: i64, r: u64) -> Option<i64> {
        let d = self.sitio(precio);
        self.subiendo(d.trozo, d.i, r.checked_add(u64::from(d.esta))?)
    }

    /// Cuantos hay desde `a`, contandolo, hasta `b`, sin contarlo; en
    /// negativo si `b` esta por debajo.
    pub fn entre(&mut self, a: i64, b: i64) -> i64 {
        let (x, y) = (self.sitio(a), self.sitio(b));
        let (de, a, signo) = match (x.trozo, x.i) <= (y.trozo, y.i) {
            true => (x, y, 1),
            false => (y, x, -1),
        };
        let enteros: usize = self.trozos[de.trozo..a.trozo].iter().map(|t| t.n).sum();
        signo * (enteros as i64 + a.i as i64 - de.i as i64)
    }

    /// Cuantos hay entre los dos, sin contar a ninguno.
    pub fn saltos(&mut self, abajo: i64, arriba: i64) -> u64 {
        let esta = self.sitio(abajo).esta;
        (self.entre(abajo, arriba) - i64::from(esta)) as u64
    }

    /// La cantidad del vecino de abajo.
    pub fn debajo(&mut self, precio: i64) -> Option<i64> {
        let d = self.sitio(precio);
        let (t, i) = self.bajando(d.trozo, d.i, 1)?;
        Some(self.trozos[t].cantidad[i])
    }

    /// La cantidad del vecino de arriba.
    pub fn encima(&mut self, precio: i64) -> Option<i64> {
        let d = self.sitio(precio);
        let i = d.i + usize::from(d.esta);
        let t = self.trozos.get(d.trozo)?;
        if i < t.n {
            return Some(t.cantidad[i]);
        }
        self.trozos.get(d.trozo + 1).map(|t| t.cantidad[0])
    }

    /// Deja `cantidad` en ese precio; con 0, lo quita.
    pub fn pon(&mut self, precio: i64, cantidad: i64) {
        let d = self.sitio(precio);
        match (d.esta, cantidad) {
            (true, 0) => self.quita(d),
            (true, _) => {
                let t = &mut self.trozos[d.trozo];
                t.antes[d.i] = t.cantidad[d.i];
                t.con_antes |= 1 << d.i;
                t.cantidad[d.i] = cantidad;
            }
            (false, 0) => {}
            (false, _) => self.mete(d, cantidad),
        }
    }

    fn quita(&mut self, d: Sitio) {
        let t = &mut self.trozos[d.trozo];
        self.idos.insert(d.precio, t.cantidad[d.i]);
        for x in [&mut t.precio, &mut t.cantidad, &mut t.antes] {
            x.copy_within(d.i + 1..t.n, d.i);
        }
        let bajos = t.con_antes & ((1 << d.i) - 1);
        t.con_antes = bajos | (t.con_antes >> d.i >> 1) << d.i;
        t.n -= 1;
        let mut sitio = Sitio { esta: false, ..d };
        if t.n == 0 {
            self.trozos.remove(d.trozo);
            self.techos.remove(d.trozo);
        } else if d.i == t.n {
            self.techos[d.trozo] = t.precio[t.n - 1];
            (sitio.trozo, sitio.i) = (d.trozo + 1, 0);
        }
        self.dedo = Some(sitio);
    }

    fn mete(&mut self, d: Sitio, cantidad: i64) {
        let (mut trozo, mut i) = (d.trozo, d.i);
        if trozo == self.trozos.len() {
            // Por encima de todos: al final del ultimo trozo.
            match self.trozos.last() {
                Some(t) => (trozo, i) = (trozo - 1, t.n),
                None => {
                    self.trozos.push(Box::new(Trozo {
                        n: 0,
                        precio: [0; CABEN],
                        cantidad: [0; CABEN],
                        antes: [0; CABEN],
                        con_antes: 0,
                    }));
                    self.techos.push(d.precio);
                }
            }
        }
        if self.trozos[trozo].n == CABEN {
            self.parte(trozo);
            let n = self.trozos[trozo].n;
            if i > n {
                (trozo, i) = (trozo + 1, i - n);
            }
        }
        let antes = self.idos.remove(&d.precio);
        let t = &mut self.trozos[trozo];
        for (x, v) in [
            (&mut t.precio, d.precio),
            (&mut t.cantidad, cantidad),
            (&mut t.antes, antes.unwrap_or(0)),
        ] {
            x.copy_within(i..t.n, i + 1);
            x[i] = v;
        }
        let bajos = t.con_antes & ((1 << i) - 1);
        let altos = t.con_antes >> i << i << 1;
        t.con_antes = bajos | altos | u64::from(antes.is_some()) << i;
        t.n += 1;
        self.techos[trozo] = t.precio[t.n - 1];
        self.dedo = Some(Sitio {
            precio: d.precio,
            trozo,
            i,
            esta: true,
        });
    }

    /// Pasa la mitad de arriba de un trozo lleno a otro nuevo.
    fn parte(&mut self, trozo: usize) {
        const MITAD: usize = CABEN / 2;
        let t = &mut self.trozos[trozo];
        let mut alto = Box::new(Trozo {
            n: CABEN - MITAD,
            precio: t.precio,
            cantidad: t.cantidad,
            antes: t.antes,
            con_antes: t.con_antes >> MITAD,
        });
        for x in [&mut alto.precio, &mut alto.cantidad, &mut alto.antes] {
            x.copy_within(MITAD.., 0);
        }
        t.n = MITAD;
        t.con_antes &= (1 << MITAD) - 1;
        self.techos.insert(trozo, t.precio[MITAD - 1]);
        self.trozos.insert(trozo + 1, alto);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::collections::{BTreeMap, HashMap};

    /// Contra el arbol y el diccionario que habia antes, con precios que se
    /// apelotonan, se van y vuelven.
    #[test]
    fn hace_lo_mismo_que_un_arbol() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut azar = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for ancho in [3, 40, 700, 20_000] {
            let (mut l, mut arbol, mut antes) = (
                Libro::default(),
                BTreeMap::<i64, i64>::new(),
                HashMap::new(),
            );
            for vuelta in 0..60_000u64 {
                let centro = (vuelta / 40) as i64;
                let p = centro + azar(ancho) as i64 - (ancho / 2) as i64;
                assert_eq!(l.primero(), arbol.keys().next().copied());
                assert_eq!(l.ultimo(), arbol.keys().next_back().copied());
                match azar(8) {
                    0 => assert_eq!(l.cantidad(p), arbol.get(&p).copied()),
                    1 => {
                        let r = azar(6);
                        let hay = arbol.range(p + 1..).nth(r as usize).map(|x| *x.0);
                        assert_eq!(l.despues(p, r), hay);
                    }
                    2 => {
                        let r = azar(9) as i64 - 4;
                        let hay = match r {
                            0 => arbol.contains_key(&p).then_some(p),
                            1.. => arbol.range(p + 1..).nth(r as usize - 1).map(|x| *x.0),
                            _ => {
                                let abajo = arbol.range(..p).rev();
                                abajo.map(|x| *x.0).nth(-r as usize - 1)
                            }
                        };
                        assert_eq!(l.desde(p, r), hay);
                    }
                    3 => {
                        let q = p + azar(ancho) as i64;
                        let hay = arbol.range(p..q).count() as i64;
                        assert_eq!((l.entre(p, q), l.entre(q, p)), (hay, -hay));
                    }
                    4 => {
                        let abajo = arbol.range(..p).next_back().map(|x| *x.1);
                        assert_eq!(l.debajo(p), abajo);
                        let arriba = arbol.range(p + 1..).next().map(|x| *x.1);
                        assert_eq!(l.encima(p), arriba);
                    }
                    _ => {
                        let viejo = arbol.get(&p).copied();
                        assert_eq!(l.cantidad(p), viejo);
                        if let Some(o) = viejo {
                            assert_eq!(l.antes(p), antes.get(&p).copied());
                            antes.insert(p, o);
                        }
                        let q = azar(5) as i64 - 1;
                        l.pon(p, q);
                        match q {
                            0 => arbol.remove(&p),
                            _ => arbol.insert(p, q),
                        };
                    }
                }
            }
            assert!(!arbol.is_empty(), "la prueba tiene que llenar el libro");
        }
    }
}
