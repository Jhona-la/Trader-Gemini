//! Los contratos de bolsa de lunes a viernes, mirando el precio de la acción de verdad.
//!
//! Con la bolsa abierta cada contrato tiene un precio de fuera que lo sujeta, y Binance lo publica cada segundo: su índice.
//! Lo que el contrato se separa de él se deshace en minutos. Tres veces se cerró la puerta de lunes a viernes por no
//! mirarlo: quien llenaba nuestras órdenes sí lo miraba.
//!
//! De los días pasados se aprende cuánto se va a mover cada contrato, aparte de los demás, en el cuarto de hora y en la hora
//! siguientes. La suma de las dos es su nota, en puntos básicos. Se compra lo que pasa de [`ENTRA`] y se vende lo que baja de
//! −[`ENTRA`], primero lo de más nota y todos con el mismo dinero, y se suelta cuando la nota va en contra otro tanto. Entre
//! medias no se toca nada: la orden que se llena suele ser la mala. Mientras Nueva York negocia no entra ninguno, y los más
//! grandes no entran nunca: ahí el contrato va pegado a su acción y no deja nada. Regla y pruebas:
//! PREREGISTRO_EL_PRECIO_DE_LA_ACCION_DE_VERDAD.md (Consejo, 26 dic 2026).
//!
//! Dos pasos, como con la bolsa cerrada. [`dia`] mira, al acabar cada hora, qué contratos cuentan y qué se mueve junto, y
//! [`Dia::pesos`] le suma los minutos de los dos últimos días, y se puede llamar tantas veces como se quiera.

use crate::bolsa_cerrada::{
    cambios, con_tope, cuentas, en_nueva_york, reparto, Contado, Dentro, Reparto, Serie, ANTES,
    DE_GOLPE, DIA_MS, HORAS, MINUTO_MS, ORDEN, SALTO,
};
use crate::bosque::{Bosque, Lector};

/// Lo que tiene que esperarse de uno, en puntos básicos, para entrar, y lo que tiene que ir en contra para salir.
const ENTRA: f64 = 6.0;
/// Los que mueven más dólares al día no se abren.
const GRANDE: f64 = 5e7;
/// Entre estos minutos del día en Nueva York, de nueve a cuatro, tampoco se abre ninguno.
const NEGOCIA: std::ops::Range<u64> = 9 * 60..16 * 60;
/// Cuando una acción se parte, o junta varias en una, Binance cambia el contrato de unidad: el precio salta, y durante un rato el
/// suyo y el del índice no hablan de lo mismo. A los tantos minutos se suelta lo que hubiera. Antes no se toca, y no se vuelve a
/// abrir hasta que el salto se olvida.
const REVUELTO: usize = 120;
/// Lo que se lleva espera en el libro a venderse cuando el precio haya hecho estas veces lo que se esperaba, y estos puntos
/// básicos más.
const GANA: [f64; 2] = [2.0, 10.0];
/// Lo que se aguanta uno que ya no promete nada, en milisegundos.
pub const AGUANTA_MS: u64 = 60 * MINUTO_MS;
/// Ruido que se supone en cada uno además del que se ve, en desviaciones al cuadrado. La décima parte que con la bolsa
/// cerrada: aquí es sólo una de las medidas, y lo aprendido ya sabe cuánto creerla.
const SUELO: f64 = 0.1;
/// Las medidas de los árboles.
const MEDIDAS: usize = 28;
/// Lo que se prevé: a cuántos minutos.
const PLAZOS: [f64; 2] = [15.0, 60.0];
/// A los tantos minutos, lo que se movió pesa la mitad.
const MITADES: [f64; 5] = [5.0, 15.0, 60.0, 240.0, 480.0];
/// Y lo mismo para la media de lo que se separa cada uno de su índice.
const DEL_INDICE: [f64; 3] = [10.0, 60.0, 240.0];
/// Un minuto que se sale de aquí, en desviaciones, cuenta como si no se saliera.
const COLA: f64 = 30.0;
const COLA_INDICE: f64 = 40.0;
/// Minutos que cuentan en la memoria larga: (1 + u / 5) elevado a −0,5.
const LARGA: usize = 2 * 24 * 60;

/// Un contrato minuto a minuto, del más viejo al de ahora: lo que valía él y lo que valía su acción. `NaN` si no se sabe.
#[derive(Clone, Debug, Default)]
pub struct Minutos {
    pub precio: Vec<f64>,
    pub indice: Vec<f64>,
    /// La mitad del hueco entre la compra y la venta de ahora, en puntos básicos.
    pub hueco: f64,
}

/// Cuántos minutos hacen falta a una hora: los del día, y los de la víspera entera. Así aprendieron los árboles.
pub fn minutos(ahora_ms: u64) -> usize {
    (DIA_MS / MINUTO_MS + ahora_ms % DIA_MS / MINUTO_MS) as usize
}

/// Lo que cambia de una hora a otra: qué contratos cuentan, cuánto se mueve cada uno y qué se mueve junto.
pub struct Dia {
    series: usize,
    contratos: Vec<Contado>,
    /// Lleva lo que se ha movido cada uno a lo que se ha apartado de los demás. Por filas.
    filtro: Vec<f64>,
}

/// Lo que se sabe al acabar la última vela de `series`. `None` si no hay contratos bastantes.
pub fn dia(series: &[Serie]) -> Option<Dia> {
    if (series.iter()).any(|s| s.cierre.len() != HORAS || s.dinero.len() != HORAS) {
        return None;
    }
    let dentro: Vec<_> = (series.iter().enumerate())
        .filter_map(|(i, s)| Dentro::mira(i, &cambios(&s.cierre[HORAS - ANTES - 1..]), s.dinero))
        .collect();
    let (contratos, filtro) = reparto(&dentro, series, SUELO)?;
    Some(Dia {
        series: series.len(),
        contratos,
        filtro,
    })
}

/// Lo aprendido de los días pasados: cuánto se va a mover cada uno en cada plazo, en sus desviaciones.
#[derive(Clone, Debug)]
pub struct Aprendido {
    /// Hasta cuándo ha mirado, en milisegundos.
    pub hasta: u64,
    bosques: [Bosque; PLAZOS.len()],
}

impl Aprendido {
    /// Lee lo que escribe scripts/aprende_abierta.py. `None` si está cortado, si es de otra versión o si un árbol no termina.
    pub fn lee(datos: &[u8]) -> Option<Self> {
        let mut l = Lector(datos);
        if &l.trae::<8>()? != b"BOLSA2\0\0" || l.u32()? != MEDIDAS {
            return None;
        }
        let hasta = u64::from_le_bytes(l.trae()?);
        let bosques = [Bosque::lee(&mut l, MEDIDAS)?, Bosque::lee(&mut l, MEDIDAS)?];
        l.0.is_empty().then_some(Self { hasta, bosques })
    }

    /// Lo que se espera que suba un contrato, en puntos básicos. `mueve`, lo que se mueve en un minuto normal, en lo mismo.
    fn nota(&self, x: &[f64; MEDIDAS], mueve: f64) -> f64 {
        (self.bosques.iter().zip(PLAZOS))
            .map(|(b, plazo)| b.nota(x) * mueve * plazo.sqrt())
            .sum()
    }
}

/// Qué hacer con un contrato en un minuto.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nota {
    /// Lo que se espera que suba, en puntos básicos.
    Puntos(f64),
    /// Falta algún dato, o acaba de cambiar de unidad: ni se abre ni se toca lo que haya.
    NoSeSabe,
    /// Cambió de unidad hace un rato: lo que haya se suelta.
    Fuera,
}

/// Lo que se quiere de un contrato cuando cada uno lleva lo suyo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quiero {
    /// Parte del total, con su signo. `NaN` si no se opera.
    pub peso: f64,
    /// Si ya se lleva, a qué distancia del precio medio se vende con ganancia, en tanto por uno. Cero, en ningún sitio.
    pub gana: f64,
}

/// Lo que miran los árboles, o por qué no se les pregunta.
type Visto = Result<[f64; MEDIDAS], Nota>;

/// Media de lo que hay, con lo de hace `mitad` minutos pesando la mitad. Los huecos no cuentan, pero el tiempo pasa.
struct Media {
    queda: f64,
    suma: f64,
    peso: f64,
    cuantos: usize,
}

impl Media {
    fn de(x: &[f64], mitad: f64) -> f64 {
        let mut m = Self {
            queda: 0.5f64.powf(1.0 / mitad),
            suma: 0.0,
            peso: 0.0,
            cuantos: 0,
        };
        for x in x {
            m.suma *= m.queda;
            m.peso *= m.queda;
            if x.is_finite() {
                m.suma += x;
                m.peso += 1.0;
                m.cuantos += 1;
            }
        }
        if m.cuantos >= mitad.min(30.0) as usize {
            m.suma / m.peso
        } else {
            f64::NAN
        }
    }
}

/// Lo de un contrato, antes de compararlo con los demás.
struct Suyo {
    /// Lo que se ha movido, en desviaciones: el último minuto, con cada una de [`MITADES`] y con la memoria larga.
    movido: [f64; MITADES.len() + 2],
    /// Lo que se separa de su índice menos lo que suele, con cada una de [`DEL_INDICE`], en desviaciones.
    separado: [f64; DEL_INDICE.len()],
    /// Lo que se separa, en puntos básicos.
    entero: f64,
    /// Lo que se ha movido el índice en 1, 5 y 15 minutos.
    indice: [f64; 3],
    /// Lo que se ha movido él y no el índice en el último minuto.
    solo_el: f64,
    /// Cuánto se mueve el índice comparado con él, en la última hora.
    vivo: f64,
    /// Lo que se ha movido de media en la última hora, sin signo, y en cada uno de los cinco últimos minutos.
    agitado: f64,
    ultimos: f64,
    /// Los minutos que hace del último cambio de unidad, suyo o de su índice.
    salto: Option<usize>,
}

/// Lo que cambia cada minuto, sin los saltos que no pueden ser de verdad, y los minutos que hace del último.
fn sin_saltos(x: &[f64]) -> (Vec<f64>, Option<usize>) {
    let cambia: Vec<_> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let salta = |x: &f64| x.abs() > SALTO;
    let hace = cambia.iter().rev().position(salta);
    let quieto = |x: f64| if salta(&x) { 0.0 } else { x };
    (cambia.into_iter().map(quieto).collect(), hace)
}

impl Suyo {
    fn mira(m: &Minutos, desvio: f64, larga: &[f64], ahora: usize) -> Option<Self> {
        if m.precio.len() != ahora || m.indice.len() != ahora || ahora < 2 {
            return None;
        }
        // Sin dato se queda el de antes, y al principio, el primero que haya. Del que no hay ninguno no se sabe nada, y para los
        // demás es como si no se hubiera movido
        let Some(primero) = m.precio.iter().find(|p| p.is_finite()).map(|p| p.ln()) else {
            return Some(Self {
                movido: [0.0; MITADES.len() + 2],
                separado: [f64::NAN; DEL_INDICE.len()],
                entero: f64::NAN,
                indice: [f64::NAN; 3],
                solo_el: f64::NAN,
                vivo: f64::NAN,
                agitado: 0.0,
                ultimos: 0.0,
                salto: None,
            });
        };
        let precio: Vec<_> = (m.precio.iter())
            .scan(primero, |va, p| {
                *va = if p.is_finite() { p.ln() } else { *va };
                Some(*va)
            })
            .collect();
        let indice: Vec<_> = m.indice.iter().map(|p| p.ln()).collect();
        let (suyo, salta) = sin_saltos(&precio);
        let (del_indice, salta_indice) = sin_saltos(&indice);
        let z: Vec<_> = (suyo.iter())
            .map(|x| (x / desvio).clamp(-COLA, COLA))
            .collect();
        let mut movido = [*z.last()?; MITADES.len() + 2];
        for (x, mitad) in movido[1..].iter_mut().zip(MITADES) {
            let queda = 0.5f64.powf(1.0 / mitad);
            *x = z.iter().fold(0.0, |va, z| va * queda + z) * (1.0 - queda * queda).sqrt();
        }
        movido[MITADES.len() + 1] = z.iter().rev().zip(larga).map(|(z, p)| z * p).sum();
        let separa: Vec<_> = precio.iter().zip(&indice).map(|(p, i)| p - i).collect();
        let hoy = *separa.last()?;
        let corta = |x: f64| (x / desvio).clamp(-COLA_INDICE, COLA_INDICE);
        let ultimos = |x: &[f64], n: usize| -> f64 {
            (x[x.len().saturating_sub(n)..].iter())
                .filter(|x| x.is_finite())
                .sum()
        };
        let mide = |x: &[f64]| -> f64 {
            (x[x.len().saturating_sub(60)..].iter())
                .filter(|x| x.is_finite())
                .map(|x| x.abs())
                .sum()
        };
        Some(Self {
            movido,
            separado: DEL_INDICE.map(|mitad| corta(hoy - Media::de(&separa, mitad))),
            entero: (hoy * 1e4).clamp(-200.0, 200.0),
            indice: [1, 5, 15].map(|n| corta(ultimos(&del_indice, n) / (n as f64).sqrt())),
            solo_el: corta(suyo.last()? - del_indice.last()?),
            vivo: (mide(&del_indice) / (mide(&suyo) + 1e-9)).clamp(0.0, 3.0),
            agitado: mide(&z) / 60.0,
            ultimos: z[z.len().saturating_sub(5)..]
                .iter()
                .map(|x| x.abs())
                .sum::<f64>()
                / 5.0,
            salto: [salta, salta_indice].into_iter().flatten().min(),
        })
    }
}

impl Dia {
    /// Lo que se ha apartado cada uno de lo que dicen los demás.
    fn apartado(&self, movido: &[f64]) -> Vec<f64> {
        (self.filtro.chunks_exact(self.contratos.len()))
            .map(|fila| fila.iter().zip(movido).map(|(f, m)| f * m).sum())
            .collect()
    }

    /// Lo que miran los árboles de cada contrato que cuenta. Positivo, a favor de comprar.
    fn medidas(&self, minutos: &[Minutos], ahora_ms: u64) -> Option<Vec<Visto>> {
        let largo = self::minutos(ahora_ms);
        let norma = (0..LARGA)
            .map(|u| (1.0 + u as f64 / 5.0).recip())
            .sum::<f64>()
            .sqrt();
        let larga: Vec<_> = (0..LARGA)
            .map(|u| (1.0 + u as f64 / 5.0).sqrt().recip() / norma)
            .collect();
        let suyos: Vec<_> = (self.contratos.iter())
            .map(|c| Suyo::mira(&minutos[c.i], c.desvio / 60f64.sqrt(), &larga, largo))
            .collect::<Option<_>>()?;
        let ruido: [Vec<f64>; MITADES.len() + 2] = std::array::from_fn(|j| {
            self.apartado(&suyos.iter().map(|s| s.movido[j]).collect::<Vec<_>>())
        });
        // Los que no se sabe, para los demás es como si no se hubieran separado
        let sin_huecos = |s: &Suyo| match (s.separado[1], s.salto) {
            (x, None) if x.is_finite() => x,
            _ => 0.0,
        };
        let del_indice = self.apartado(&suyos.iter().map(sin_huecos).collect::<Vec<_>>());
        let todos = suyos.iter().map(|s| s.ultimos).sum::<f64>() / suyos.len() as f64;
        let hora = en_nueva_york(ahora_ms) as f64 / 60.0;
        let de_uno = |(k, (s, c)): (usize, (&Suyo, &Contado))| {
            let en_pb = c.desvio / 60f64.sqrt() * 1e4;
            let hueco = minutos[c.i].hueco;
            let x = [
                -ruido[1][k],
                -ruido[2][k],
                -ruido[3][k],
                -ruido[4][k],
                -ruido[5][k],
                -ruido[6][k],
                -s.movido[1],
                -s.movido[3],
                -ruido[0][k],
                ruido[0][k] - s.movido[0],
                ruido[1][k] - s.movido[1],
                hueco,
                hueco / en_pb,
                c.mueve.log10(),
                en_pb,
                s.agitado,
                todos,
                hora,
                -s.separado[0],
                -s.separado[1],
                -s.separado[2],
                -s.entero,
                s.indice[0],
                s.indice[1],
                s.indice[2],
                -s.solo_el,
                s.vivo,
                -del_indice[k],
            ];
            match s.salto {
                Some(hace) if hace >= REVUELTO => Err(Nota::Fuera),
                None if x.iter().all(|x| x.is_finite()) => Ok(x),
                _ => Err(Nota::NoSeSabe),
            }
        };
        Some(
            suyos
                .iter()
                .zip(&self.contratos)
                .enumerate()
                .map(de_uno)
                .collect(),
        )
    }

    /// La nota de cada uno, en el orden de las series.
    pub fn notas(&self, minutos: &[Minutos], ahora_ms: u64, sabe: &Aprendido) -> Option<Vec<Nota>> {
        if minutos.len() != self.series {
            return None;
        }
        let mut notas = vec![Nota::NoSeSabe; self.series];
        for (c, x) in self.contratos.iter().zip(self.medidas(minutos, ahora_ms)?) {
            notas[c.i] = match x {
                Ok(x) => Nota::Puntos(sabe.nota(&x, c.desvio / 60f64.sqrt() * 1e4)),
                Err(nota) => nota,
            };
        }
        Some(notas)
    }

    /// Parte del capital que debe haber ahora en cada contrato, con su signo. `lleva`, `llega` y `tope`, como en
    /// [`crate::bolsa_cerrada::Foto::pesos`]. `NaN` en los que no se operan. `None` si se opera en menos de seis.
    /// Devuelve también los índices por prioridad, primero los que siguen.
    pub fn pesos(
        &self,
        notas: &[Nota],
        ahora_ms: u64,
        lleva: &[f64],
        llega: &[bool],
        tope: f64,
    ) -> Option<(Vec<f64>, Vec<usize>)> {
        if [notas.len(), lleva.len(), llega.len()] != [self.series; 3] {
            return None;
        }
        let abre = !NEGOCIA.contains(&en_nueva_york(ahora_ms));
        let mut salida = vec![f64::NAN; self.series];
        let mut entran = Vec::new();
        let mut orden = Vec::new();
        let (mut hay, mut puestos) = (0, 0);
        for c in self.contratos.iter().filter(|c| c.se_opera) {
            hay += 1;
            salida[c.i] = 0.0;
            if lleva[c.i] != 0.0 {
                // Ocupa su sitio hasta que sale del todo
                puestos += 1;
                let lado = lleva[c.i].signum();
                let sigue = match notas[c.i] {
                    Nota::Puntos(x) => x * lado >= -ENTRA,
                    Nota::NoSeSabe => true,
                    Nota::Fuera => false,
                };
                if sigue {
                    salida[c.i] = lado * tope;
                    orden.push(c.i);
                }
            } else if let Nota::Puntos(x) = notas[c.i] {
                if abre && llega[c.i] && c.mueve < GRANDE && x.abs() > ENTRA {
                    entran.push((c.i, x));
                }
            }
        }
        if hay < 6 {
            return None;
        }
        entran.sort_by(|(_, a), (_, b)| b.abs().total_cmp(&a.abs()));
        let caben = (1.0 / tope + 1e-9) as usize;
        entran.truncate(caben.saturating_sub(puestos));
        (entran.iter()).for_each(|(i, x)| salida[*i] = x.signum() * tope);
        let entran: Vec<_> = entran.into_iter().map(|(i, _)| i).collect();
        con_tope(&mut salida, &entran, lleva, &self.contratos);
        orden.extend(entran);
        Some((salida, orden))
    }

    /// Lo que puede llevar cada contrato, en partes del total. `NaN` en los que no cuentan o no se operan.
    pub fn topes(&self, reparto: &Reparto) -> Vec<f64> {
        reparto.topes(self.series, &self.contratos)
    }

    /// Como [`Dia::pesos`], pero cada contrato lleva lo suyo. Lo que ya se lleva no se toca: espera en el libro a venderse
    /// con ganancia, y sale si la nota va en contra o si, pasada una hora, ya no va a favor. El sitio que queda es para el que
    /// más se espera que gane por lo que se mueve, hasta su tope, después para el siguiente, y así hasta llenar el total. El
    /// que inclinaría la cartera más de la cuenta no entra. `viejos`, los que se llevan desde hace una hora. `llega`, si su
    /// tope da para su orden más pequeña. Regla y examen: PREREGISTRO_CADA_CONTRATO_LO_SUYO_ENTRE_SEMANA.md (26 dic 2026).
    /// Devuelve también los índices de las entradas por orden de preferencia.
    pub fn pesos_por_riesgo(
        &self,
        notas: &[Nota],
        ahora_ms: u64,
        lleva: &[f64],
        llega: &[bool],
        viejos: &[bool],
        reparto: &Reparto,
    ) -> Option<(Vec<Quiero>, Vec<usize>)> {
        if [notas.len(), lleva.len(), llega.len(), viejos.len()] != [self.series; 4]
            || self.contratos.iter().filter(|c| c.se_opera).count() < 6
        {
            return None;
        }
        let abre = !NEGOCIA.contains(&en_nueva_york(ahora_ms));
        let nada = |peso| Quiero { peso, gana: 0.0 };
        let mut salida = vec![nada(f64::NAN); self.series];
        let mut entran = Vec::new();
        for c in self.contratos.iter().filter(|c| c.se_opera) {
            let hay = lleva[c.i];
            salida[c.i] = nada(0.0);
            match notas[c.i] {
                Nota::Puntos(x) if hay != 0.0 => {
                    let a_favor = x * hay.signum();
                    if a_favor >= -ENTRA && !(viejos[c.i] && a_favor < 0.0) {
                        salida[c.i] = Quiero {
                            peso: hay,
                            gana: (GANA[0] * a_favor.max(0.0) + GANA[1]) * 1e-4,
                        };
                    }
                }
                Nota::Puntos(x) if abre && llega[c.i] && c.mueve < GRANDE && x.abs() > ENTRA => {
                    entran.push((x.abs() / c.desvio, x.signum() * reparto.tope(c), c));
                }
                Nota::NoSeSabe if hay != 0.0 => salida[c.i] = nada(hay),
                _ => {}
            }
        }
        entran.sort_by(|a, b| b.0.total_cmp(&a.0));
        let cuentas = cuentas(self.series, &self.contratos);
        let mut va =
            (cuentas.each_ref()).map(|x| lleva.iter().zip(x).map(|(l, x)| l * x).sum::<f64>());
        let mut orden = Vec::new();
        let mut queda = 1.0 - lleva.iter().map(|l| l.abs()).sum::<f64>();
        for (_, pide, c) in entran {
            let peso = pide.signum() * pide.abs().min(queda);
            let iria: [f64; 2] = std::array::from_fn(|j| va[j] + peso * cuentas[j][c.i]);
            let inclina = |(antes, iria): (&f64, &f64)| {
                iria.abs() > DE_GOLPE + 1e-9 && iria.abs() > antes.abs()
            };
            // Con lo poco que quede no se pone una orden: el sitio espera a que salga otro
            if queda <= 0.0
                || peso.abs() < pide.abs().min(ORDEN)
                || va.iter().zip(&iria).any(inclina)
            {
                continue;
            }
            salida[c.i].peso = peso;
            orden.push(c.i);
            queda -= peso.abs();
            va = iria;
        }
        Some((salida, orden))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::bosque::HOJA;

    const N: usize = 20;
    /// Lunes 14 de septiembre de 2026, 02:00 UTC.
    const T: u64 = 1_789_351_200_000;

    fn contado(i: usize, con_todos: f64) -> Contado {
        Contado {
            i,
            desvio: 0.01,
            con_todos,
            mueve: 1e6,
            se_opera: true,
        }
    }

    /// Veinte contratos que no tienen nada que ver entre sí.
    fn sueltos() -> Dia {
        Dia {
            series: N,
            contratos: (0..N).map(|i| contado(i, 1.0)).collect(),
            filtro: (0..N * N)
                .map(|k| if k % (N + 1) == 0 { 1.0 } else { 0.0 })
                .collect(),
        }
    }

    const TOPE: f64 = 0.02;

    fn puntos(notas: &[f64]) -> Vec<Nota> {
        notas.iter().map(|x| Nota::Puntos(*x)).collect()
    }

    fn puestos(p: &[f64]) -> Vec<usize> {
        (0..p.len()).filter(|i| p[*i] != 0.0).collect()
    }

    #[test]
    fn se_entra_con_seis_y_no_se_sale_hasta_que_va_seis_en_contra() {
        let mut notas = puntos(&[0.0; N]);
        let mut lleva = [0.0; N];
        for (i, x) in [6.1, -6.1, 5.9].into_iter().enumerate() {
            notas[i] = Nota::Puntos(x);
        }
        for (i, nota, hay) in [
            (3, Nota::Puntos(-5.9), TOPE),
            (4, Nota::Puntos(-6.1), TOPE),
            (5, Nota::Puntos(6.1), -TOPE),
            (6, Nota::NoSeSabe, -TOPE),
            (7, Nota::NoSeSabe, 0.0),
            (8, Nota::Fuera, TOPE),
            (9, Nota::Fuera, 0.0),
        ] {
            (notas[i], lleva[i]) = (nota, hay);
        }
        let (p, _) = sueltos()
            .pesos(&notas, T, &lleva, &[true; N], TOPE)
            .unwrap();
        let espera = [TOPE, -TOPE, 0.0, TOPE, 0.0, 0.0, -TOPE, 0.0, 0.0, 0.0];
        assert_eq!(p[..10], espera);
    }

    #[test]
    fn mientras_nueva_york_negocia_y_en_los_mas_grandes_no_se_entra_pero_si_se_sale() {
        let mut d = sueltos();
        d.contratos[1].mueve = GRANDE;
        d.contratos[2].mueve = GRANDE;
        let mut notas = puntos(&[0.0; N]);
        notas[..4].fill(Nota::Puntos(9.0));
        let mut lleva = [0.0; N];
        (lleva[2], lleva[3]) = (-TOPE, -TOPE);
        // En Nueva York T son las diez de la noche, y lo pequeño entra
        let minuto = |m: u64| T - 22 * 60 * MINUTO_MS + (24 * 60 + m) * MINUTO_MS;
        for (ahora, entra) in [
            (T, true),
            (minuto(9 * 60 - 1), true),
            (minuto(9 * 60), false),
            (minuto(16 * 60 - 1), false),
            (minuto(16 * 60), true),
        ] {
            let (p, _) = d.pesos(&notas, ahora, &lleva, &[true; N], TOPE).unwrap();
            let espera = if entra { vec![0] } else { vec![] };
            assert_eq!(puestos(&p), espera, "{ahora}");
        }
    }

    #[test]
    fn entran_los_de_mas_nota_y_el_que_sale_aun_ocupa_su_sitio() {
        // Caben diez de una décima, y hay cuatro puestos, uno de ellos saliendo
        let mut notas: Vec<_> = (0..N)
            .map(|i| (7.0 + i as f64) * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut lleva = [0.0; N];
        for i in 0..4 {
            lleva[i] = 0.1 * notas[i].signum();
        }
        notas[0] = -7.0;
        let (d, notas) = (sueltos(), puntos(&notas));
        // Hay sitio para seis más, los últimos. La venta del que sale también inclina: con ella y tres más serían cuatro
        // décimas, así que la que menos convence espera
        let mut llega = [true; N];
        let (p, _) = d.pesos(&notas, T, &lleva, &llega, 0.1).unwrap();
        assert_eq!(puestos(&p), [1, 2, 3, 14, 16, 17, 18, 19]);
        llega[19] = false;
        let (p, _) = d.pesos(&notas, T, &lleva, &llega, 0.1).unwrap();
        let espera = (0.0, -0.1);
        assert_eq!(
            (p[19], p[15]),
            espera,
            "el que no llega a una orden deja su sitio"
        );
    }

    #[test]
    fn si_se_llenan_todas_las_de_un_lado_no_se_inclina_mas_de_un_treinta_por_ciento() {
        let mut d = sueltos();
        let notas = puntos(&std::array::from_fn::<_, N, _>(|i| 7.0 + i as f64));
        let nada = [0.0; N];
        let (p, _) = d.pesos(&notas, T, &nada, &[true; N], 0.05).unwrap();
        assert_eq!(
            puestos(&p),
            [14, 15, 16, 17, 18, 19],
            "seis de cinco, los que más convencen"
        );
        // Uno que se mueve el triple gasta el sitio de tres
        d.contratos[19].con_todos = 3.0;
        let (p, _) = d.pesos(&notas, T, &nada, &[true; N], 0.05).unwrap();
        assert_eq!(puestos(&p), [16, 17, 18, 19]);
    }

    /// Con el desvío de los de prueba, 0,01, el peor salto que se supone es de un 21 %: cada uno lleva 0,09 / 0,21 de la cuenta.
    const REPARTO: Reparto = Reparto {
        cuenta: 50.0,
        veces: 7.0,
        margen: 0.0,
        exige: 0.0,
        en_uno: 0.56,
    };
    const SUYO: f64 = 0.09 / 0.21 / 7.0;

    #[test]
    fn cada_uno_lo_suyo_y_primero_el_que_mas_promete_por_lo_que_se_mueve() {
        let mut d = sueltos();
        // El cero se mueve el doble: con más nota, promete menos por lo que se mueve, y le cabe menos
        d.contratos[0].desvio = 0.02;
        // Al uno casi no se le negocia nada: cien dólares al día por cada dólar de cuenta
        d.contratos[1].mueve = 5e3;
        let topes = d.topes(&REPARTO);
        let cerca = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} {b}");
        cerca(topes[0], 0.09 / 0.30 / 7.0);
        cerca(topes[1], 0.2 / 7.0);
        cerca(topes[2], SUYO);
        let mut notas = puntos(&[0.0; N]);
        for (i, x) in [18.0, -7.0, 10.0, -9.5, 6.0].into_iter().enumerate() {
            notas[i] = Nota::Puntos(x);
        }
        let con = |notas: &[Nota], lleva: &[f64], llega: &[bool]| {
            d.pesos_por_riesgo(notas, T, lleva, llega, &[false; N], &REPARTO)
                .unwrap()
                .0
        };
        let q = con(&notas, &[0.0; N], &[true; N]);
        assert!(q.iter().all(|q| q.gana == 0.0));
        let p: Vec<_> = q.iter().map(|q| q.peso).collect();
        assert_eq!(p[..5], [topes[0], -topes[1], SUYO, -SUYO, 0.0]);
        // Con el total casi lleno va primero el dos, que promete más por lo que se mueve, y no le cabe lo suyo entero
        let mut lleva = [0.0; N];
        (lleva[10], lleva[11]) = (0.48, -0.48);
        let mut otras = notas.clone();
        (otras[10], otras[11]) = (Nota::Puntos(1.0), Nota::Puntos(-1.0));
        let q = con(&otras, &lleva, &[true; N]);
        cerca(q[2].peso, 0.04);
        assert!([0, 1, 3].iter().all(|i| q[*i].peso == 0.0));
        // El que no llega a su orden más pequeña no ocupa sitio
        let mut llega = [true; N];
        llega[2] = false;
        let q = con(&otras, &lleva, &llega);
        assert_eq!(q[2].peso, 0.0);
        cerca(q[3].peso, -0.04);
        // Sin sitio no entra nadie
        lleva[12] = 0.04;
        assert!((0..5).all(|i| con(&otras, &lleva, &[true; N])[i].peso == 0.0));
    }

    /// El caso que debe fallar: vender en pérdidas, a la hora, uno que todavía promete, o quedarse con uno que ya no.
    #[test]
    fn lo_que_se_lleva_espera_ganar_y_a_la_hora_se_suelta_si_no_promete() {
        let casos = [
            // Nota, si es viejo, lo que lleva, si sigue y a cuántos puntos se vende
            (Nota::Puntos(8.0), false, 0.05, true, 26.0),
            (Nota::Puntos(8.0), true, 0.05, true, 26.0),
            (Nota::Puntos(-8.0), true, -0.05, true, 26.0),
            (Nota::Puntos(-3.0), false, 0.05, true, 10.0),
            (Nota::Puntos(-3.0), true, 0.05, false, 0.0),
            (Nota::Puntos(0.0), true, 0.05, true, 10.0),
            (Nota::Puntos(-6.1), false, 0.05, false, 0.0),
            (Nota::Puntos(6.1), false, -0.05, false, 0.0),
            (Nota::NoSeSabe, true, 0.05, true, 0.0),
            (Nota::Fuera, false, 0.05, false, 0.0),
        ];
        let mut notas = puntos(&[0.0; N]);
        let (mut lleva, mut viejos) = ([0.0; N], [false; N]);
        for (i, (nota, viejo, hay, ..)) in casos.into_iter().enumerate() {
            (notas[i], viejos[i], lleva[i]) = (nota, viejo, hay);
        }
        // También mientras Nueva York negocia, y los más grandes
        let mut d = sueltos();
        d.contratos[0].mueve = GRANDE;
        for ahora in [T, T + 14 * 60 * MINUTO_MS] {
            let (q, _) = d
                .pesos_por_riesgo(&notas, ahora, &lleva, &[true; N], &viejos, &REPARTO)
                .unwrap();
            for (q, (nota, viejo, hay, sigue, gana)) in q.iter().zip(casos) {
                assert_eq!(q.peso, if sigue { hay } else { 0.0 }, "{nota:?} {viejo}");
                assert!((q.gana * 1e4 - gana).abs() < 1e-9, "{nota:?} {}", q.gana);
            }
        }
    }

    /// El caso que debe fallar: todo baja a la vez y se compra todo.
    #[test]
    fn repartiendo_por_riesgo_tampoco_se_inclina_ni_se_abre_donde_no_se_debe() {
        let mut d = sueltos();
        for lado in [1.0, -1.0] {
            let notas = puntos(&[9.0 * lado; N]);
            let suma = |d: &Dia, lleva: &[f64], ahora| {
                let (q, _) = d
                    .pesos_por_riesgo(&notas, ahora, lleva, &[true; N], &[false; N], &REPARTO)
                    .unwrap();
                q.iter().map(|q| q.peso * lado).sum::<f64>()
            };
            let caben = (DE_GOLPE / SUYO).floor() * SUYO;
            assert!((suma(&d, &[0.0; N], T) - caben).abs() < 1e-9);
            // Lo que ya se lleva cuenta. Del otro lado, mientras no sale, hace sitio
            let mut lleva = [0.0; N];
            lleva[0] = 0.25 * lado;
            assert!((suma(&d, &lleva, T) - 0.25).abs() < 1e-9);
            lleva[0] = -0.25 * lado;
            let caben = ((DE_GOLPE + 0.25) / SUYO).floor() * SUYO;
            assert!((suma(&d, &lleva, T) - caben).abs() < 1e-9);
            // Mientras Nueva York negocia no entra ninguno
            assert_eq!(suma(&d, &[0.0; N], T + 14 * 60 * MINUTO_MS), 0.0);
            // Si se mueven el triple cuando se mueven todos, cuentan por tres
            d.contratos.iter_mut().for_each(|c| c.con_todos = 3.0);
            assert!((suma(&d, &[0.0; N], T) - SUYO).abs() < 1e-9);
            d.contratos.iter_mut().for_each(|c| c.con_todos = 1.0);
            // Los más grandes tampoco
            d.contratos.iter_mut().for_each(|c| c.mueve = GRANDE);
            assert_eq!(suma(&d, &[0.0; N], T), 0.0);
            d.contratos.iter_mut().for_each(|c| c.mueve = 1e6);
        }
        let mal = |lleva: &[f64], viejos: &[bool]| {
            let notas = puntos(&[9.0; N]);
            d.pesos_por_riesgo(&notas, T, lleva, &[true; N], viejos, &REPARTO)
                .is_none()
        };
        assert!(mal(&[0.0; N - 1], &[false; N]) && mal(&[0.0; N], &[false; N - 1]));
        d.contratos[5..].iter_mut().for_each(|c| c.se_opera = false);
        let q = d.pesos_por_riesgo(
            &puntos(&[9.0; N]),
            T,
            &[0.0; N],
            &[true; N],
            &[false; N],
            &REPARTO,
        );
        assert!(q.is_none());
    }

    #[test]
    fn con_menos_de_seis_no_se_opera() {
        let mut d = sueltos();
        let notas = puntos(&[7.0; N]);
        let con =
            |d: &Dia, notas: &[Nota]| d.pesos(notas, T, &[0.0; N], &[true; N], TOPE).map(|p| p.0);
        d.contratos[6..].iter_mut().for_each(|c| c.se_opera = false);
        assert!(con(&d, &notas).unwrap()[6].is_nan());
        d.contratos[5].se_opera = false;
        assert!(con(&d, &notas).is_none());
        assert!(con(&sueltos(), &notas[..3]).is_none());
    }

    #[test]
    fn la_media_olvida_a_la_mitad_y_se_salta_los_huecos() {
        // Uno, un hueco y tres, con mitad de un minuto: el uno pesa la cuarta parte que el tres
        let m = Media::de(&[1.0, f64::NAN, 3.0], 1.0);
        assert!((m - (0.25 + 3.0) / 1.25).abs() < 1e-12, "{m}");
        assert!(Media::de(&[f64::NAN; 9], 10.0).is_nan());
        assert!(Media::de(&[1.0; 9], 10.0).is_nan(), "faltan datos");
        assert_eq!(Media::de(&[1.0; 10], 10.0), 1.0);
    }

    /// Cada contrato quieto, y su índice con él, salvo lo que se cambie.
    fn quietos(largo: usize) -> Vec<Minutos> {
        (0..N)
            .map(|i| Minutos {
                precio: (0..largo)
                    .map(|k| (100 + i) as f64 * (1.0 + 1e-5 * (k % 2) as f64))
                    .collect(),
                indice: vec![(100 + i) as f64; largo],
                hueco: 2.0,
            })
            .collect()
    }

    #[test]
    fn el_que_se_queda_por_encima_de_su_accion_se_nota() {
        assert_eq!(
            (minutos(T), minutos(T + 59_999), minutos(T + 60_000)),
            (1560, 1560, 1561)
        );
        let d = sueltos();
        let mut m = quietos(1560);
        // Al tres le sube la acción un uno por ciento en el último minuto y él no se entera; el cuatro sube solo
        m[3].indice[1559] *= 1.01;
        m[4].precio[1559] *= 1.01;
        m[5].indice[1559] = f64::NAN;
        let x = d.medidas(&m, T).unwrap();
        let (barato, caro) = (x[3].unwrap(), x[4].unwrap());
        // Se separa, se ha movido el índice, y él no
        assert!((18..22).all(|j| barato[j] > 1.0 && caro[j] < -1.0));
        assert!(barato[22] > 7.0 && barato[25] > 7.0 && caro[22].abs() < 1e-6 && caro[25] < -7.0);
        assert!(
            barato[8].abs() < 0.1 && caro[8] < -7.0,
            "lo que se ha movido él solo"
        );
        assert!(
            (x[0].unwrap()[17] - 22.0).abs() < 1e-9,
            "a las dos, en verano, son las diez de la noche"
        );
        assert_eq!(x[5], Err(Nota::NoSeSabe), "sin índice no se sabe");
        m[6].precio.fill(f64::NAN);
        let x = d.medidas(&m, T).unwrap();
        assert_eq!(x[6], Err(Nota::NoSeSabe), "sin precio tampoco");
        assert_eq!(
            x[3].unwrap()[..16],
            barato[..16],
            "a los demás les da igual"
        );
        // Con otro número de minutos no se atreve
        m[7].precio.pop();
        assert!(d.medidas(&m, T).is_none());
    }

    #[test]
    fn un_desdoble_no_es_una_subida() {
        let d = sueltos();
        let igual = d.medidas(&quietos(1560), T).unwrap()[0].unwrap();
        // El uno junta diez acciones en una hace una hora; su índice se entera tarde. El dos, hace dos horas justas
        for (hace, nota) in [
            (60, Nota::NoSeSabe),
            (121, Nota::Fuera),
            (1559, Nota::Fuera),
        ] {
            let mut m = quietos(1560);
            m[1].precio[1560 - hace..]
                .iter_mut()
                .for_each(|p| *p *= 10.0);
            let tarde = hace.min(1500) - 40;
            m[1].indice[1560 - tarde.max(1)..]
                .iter_mut()
                .for_each(|p| *p *= 10.0);
            let x = d.medidas(&m, T).unwrap();
            let nota = if tarde.max(1) <= REVUELTO {
                Nota::NoSeSabe
            } else {
                nota
            };
            assert_eq!(x[1], Err(nota), "{hace}");
            assert_eq!(x[0].unwrap(), igual, "a los demás les da igual");
        }
    }

    /// Un bosque de un árbol que mira una medida y dice `si` cuando no pasa de cero, y si no, `no`.
    fn arbol(medida: u8, si: f32, no: f32) -> Vec<u8> {
        let nodo = |medida: u8, valor: f32, hijos: [u16; 2]| {
            let mut b = vec![medida, 0, 0, 0];
            b.extend(0f32.to_le_bytes());
            b.extend(valor.to_le_bytes());
            hijos.iter().for_each(|h| b.extend(h.to_le_bytes()));
            b
        };
        let mut b = 0f64.to_le_bytes().to_vec();
        b.extend(1u32.to_le_bytes());
        b.extend(3u32.to_le_bytes());
        b.extend(nodo(medida, 0.0, [1, 2]));
        b.extend(nodo(HOJA, si, [0, 0]));
        b.extend(nodo(HOJA, no, [0, 0]));
        b
    }

    fn escrito() -> Vec<u8> {
        let mut b = b"BOLSA2\0\0".to_vec();
        b.extend((MEDIDAS as u32).to_le_bytes());
        b.extend(T.to_le_bytes());
        b.extend(arbol(19, -0.1, 0.1));
        b.extend(arbol(19, -0.2, 0.2));
        b
    }

    #[test]
    fn la_nota_suma_los_dos_plazos_en_puntos_basicos() {
        let sabe = Aprendido::lee(&escrito()).unwrap();
        assert_eq!(sabe.hasta, T);
        let mut m = quietos(1560);
        m[3].indice[1559] *= 1.01;
        m[4].precio[1559] *= 1.01;
        let notas = sueltos().notas(&m, T, &sabe).unwrap();
        let esperada = 100.0 / 60f64.sqrt() * (0.1 * 15f64.sqrt() + 0.2 * 60f64.sqrt());
        for (nota, esperada) in [(notas[3], esperada), (notas[4], -esperada)] {
            assert!(
                matches!(nota, Nota::Puntos(x) if (x - esperada).abs() < 1e-5),
                "{nota:?}"
            );
        }
    }

    #[test]
    fn lo_aprendido_cortado_o_de_otra_cosa_no_vale() {
        let bien = escrito();
        for corta in [0, 7, 12, 20, bien.len() - 1] {
            assert!(Aprendido::lee(&bien[..corta]).is_none(), "{corta}");
        }
        let mut sobra = bien.clone();
        sobra.push(0);
        assert!(Aprendido::lee(&sobra).is_none());
        let mut otra = bien;
        otra[5] = b'1';
        assert!(Aprendido::lee(&otra).is_none(), "lo de la bolsa cerrada");
    }

    /// Los mismos precios inventados que scripts/bolsa_abierta_ref.py.
    fn inventa() -> Vec<Minutos> {
        const CONTRATOS: usize = 24;
        let mut x: u64 = 26_122_026;
        let mut azar = || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0 - 0.5
        };
        let mut accion: Vec<_> = (0..CONTRATOS).map(|i| 100.0 + 10.0 * i as f64).collect();
        let mut ruido = [0.0; CONTRATOS];
        let mut m = vec![
            Minutos {
                hueco: 2.5,
                ..Minutos::default()
            };
            CONTRATOS
        ];
        for _ in 0..1500 {
            let comun = 0.001 * azar();
            for i in 0..CONTRATOS {
                let suyo = 0.0005 * (1.0 + (i % 3) as f64) * azar();
                accion[i] *= (comun * (1.0 + i as f64 / CONTRATOS as f64) + suyo).exp();
                ruido[i] = 0.95 * ruido[i] + 0.002 * azar();
                m[i].indice.push(accion[i]);
                m[i].precio.push(accion[i] * f64::exp(ruido[i]));
            }
        }
        m[2].precio[1200..1230].fill(f64::NAN);
        m[4].indice[..700].fill(f64::NAN);
        m[5].precio[1499] *= 1.05;
        m[7].precio[1400..].iter_mut().for_each(|p| *p *= 10.0);
        m[7].indice[1410..].iter_mut().for_each(|p| *p *= 10.0);
        m
    }

    #[test]
    fn lo_mismo_que_la_referencia() {
        let cierres = crate::bolsa_cerrada::pruebas::inventa();
        let dinero = [1e6; HORAS];
        let series: Vec<_> = (cierres.iter())
            .map(|c| Serie {
                cierre: c,
                dinero: &dinero,
                se_opera: true,
            })
            .collect();
        let x = (dia(&series).unwrap())
            .medidas(&inventa(), T - 60 * MINUTO_MS)
            .unwrap();
        #[rustfmt::skip]
        let son = [
            (0, [4.328340, 1.950304, 1.464860, 1.964995, 1.927523, 2.490567, 1.613969, -0.679451, 4.324953, -3.743956, -2.714371, 2.500000, 0.638916, 7.380211, 3.912875, 1.543891, 1.245245, 21.000000, 0.430355, -1.216467, -0.528639, 1.592881, 0.214419, -1.197975, -0.976681, 0.795416, 0.477617, 1.690926]),
            (2, [-0.506970, 0.497655, 0.033793, -0.321263, -0.476101, -0.487977, 0.451502, -0.622680, -1.061763, 1.286001, 0.958472, 2.500000, 0.401054, 7.380211, 6.233582, 1.032320, 1.245245, 21.000000, 1.604699, 3.661671, 3.943305, 21.834664, 0.975319, -0.440522, -0.282867, 1.199557, 0.626696, 5.074831]),
            (5, [-22.835746, -13.950864, -7.155885, -2.912272, -1.641737, -7.642440, -13.300083, -5.079755, -48.917385, 18.917385, 9.535663, 2.500000, 0.433240, 7.380211, 5.770472, 1.677977, 1.245245, 21.000000, -40.000000, -40.000000, -40.000000, -200.000000, -1.181090, -1.410829, -0.353629, -40.000000, 0.340341, -64.037442]),
            (23, [0.002150, 1.067686, 0.124087, -1.075026, -0.999874, -0.411691, 0.457892, -0.915128, 2.406730, -1.753347, 0.455741, 2.500000, 0.296230, 7.380211, 8.439380, 0.909631, 1.245245, 21.000000, -0.804597, 0.662224, 0.640984, 4.874889, -0.284107, -1.056109, -0.916086, 0.369276, 0.725945, 5.118226])
        ];
        for (i, son) in son {
            for (j, (mia, suya)) in x[i].unwrap().iter().zip(son).enumerate() {
                assert!(
                    (mia - suya).abs() < 2e-6,
                    "contrato {i}, medida {j}: {mia} y {suya}"
                );
            }
        }
        // El que juntó diez acciones en una no se toca aún
        assert_eq!(x[7], Err(Nota::NoSeSabe));
        assert_eq!(x.iter().filter(|x| x.is_ok()).count(), 23);
    }

    /// Lo mismo que saca el estudio en un minuto de verdad. TG_ABIERTA_SABE es lo aprendido y TG_ABIERTA_VOLCADO, lo que
    /// deja exporta126.py: contratos, minutos y hora; de cada contrato, lo que se mueve, su dinero y su hueco; el filtro, los
    /// precios, los índices, las medidas y las notas.
    #[test]
    #[ignore = "necesita los archivos del estudio"]
    fn lo_mismo_que_el_estudio() {
        let sabe =
            Aprendido::lee(&std::fs::read(std::env::var("TG_ABIERTA_SABE").unwrap()).unwrap())
                .unwrap();
        for ruta in std::env::var("TG_ABIERTA_VOLCADO").unwrap().split(',') {
            let b = std::fs::read(ruta).unwrap();
            let u32_en = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
            let (m, largo) = (u32_en(0), u32_en(4));
            let ahora = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let mut x = (b[16..].as_chunks::<8>().0.iter()).map(|c| f64::from_le_bytes(*c));
            let mut trae = |n: usize| x.by_ref().take(n).collect::<Vec<_>>();
            assert_eq!(largo, minutos(ahora));
            let (fichas, filtro) = (trae(3 * m), trae(m * m));
            let (precios, indices) = (trae(m * largo), trae(m * largo));
            let (medidas, notas) = (trae(m * MEDIDAS), trae(m));
            let d = Dia {
                series: m,
                contratos: (0..m)
                    .map(|i| Contado {
                        desvio: fichas[3 * i],
                        mueve: fichas[3 * i + 1],
                        ..contado(i, 1.0)
                    })
                    .collect(),
                filtro,
            };
            let min: Vec<_> = (0..m)
                .map(|i| Minutos {
                    precio: precios[i * largo..][..largo].to_vec(),
                    indice: indices[i * largo..][..largo].to_vec(),
                    hueco: fichas[3 * i + 2],
                })
                .collect();
            let mias = d.medidas(&min, ahora).unwrap();
            let suyas = d.notas(&min, ahora, &sabe).unwrap();
            let (mut peor, mut lejos, mut hay) = ([0f64; MEDIDAS], 0, 0);
            for i in 0..m {
                let (Ok(mia), Nota::Puntos(suya)) = (mias[i], suyas[i]) else {
                    continue;
                };
                hay += 1;
                for j in 0..MEDIDAS {
                    let otra = medidas[i * MEDIDAS + j];
                    peor[j] = peor[j].max((mia[j] - otra).abs() / otra.abs().max(1.0));
                }
                if (suya - notas[i]).abs() > 0.05 {
                    lejos += 1;
                    println!("contrato {i}: nota {} y el estudio {}", suya, notas[i]);
                }
            }
            println!("{ruta}: {hay} de {m}, {lejos} notas distintas, peor de cada medida {peor:?}");
            assert!(hay * 10 >= m * 9 && lejos * 50 <= hay && peor.iter().all(|p| *p < 1e-3));
        }
    }
}
