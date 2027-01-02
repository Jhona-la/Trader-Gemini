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
    cambios, con_todos, con_tope, cuentas, en_nueva_york, juntos, media_sesion, parecidos, reparto, Contado,
    Dentro, Reparto, Serie, ANTES, DIA_MS, HORAS, MINUTO_MS, ORDEN, SALTO,
};
use crate::bosque::{Bosque, Lector};

mod en_vivo;
mod junta;
pub use en_vivo::EnVivo;
pub use junta::{Espera, Vista};

/// Lo que tiene que esperarse de uno, en puntos básicos, para entrar, y lo que tiene que ir en contra para salir.
pub const ENTRA: f64 = 6.0;
/// Los que mueven más dólares al día no se abren.
const GRANDE: f64 = 5e7;
/// Entre estos minutos del día en Nueva York, de nueve a cuatro, tampoco se abre ninguno.
const NEGOCIA: std::ops::Range<u64> = 9 * 60..16 * 60;

/// ¿Está Nueva York en esas horas? Entonces no se abre nada, tampoco con lo que se decidió antes.
pub fn negocia(ms: u64) -> bool {
    NEGOCIA.contains(&en_nueva_york(ms))
}
/// Desde que suena la campana, a las nueve y media, los minutos que pasan hasta que cierra.
pub const ABIERTA: u64 = 390;
/// ¿Abre Nueva York dentro de `antes` minutos, o hace menos de `tras` que abrió? Cuando cierra ya no cuenta.
pub fn por_abrir(ms: u64, antes: u64, tras: u64) -> bool {
    let abre = NEGOCIA.end - ABIERTA;
    (abre - antes.min(abre)..abre + tras.min(ABIERTA)).contains(&en_nueva_york(ms))
}
/// ¿Está abierta Nueva York desde hace hora y media, y falta más de una hora para que cierre? De once a tres. Al abrir y al cerrar
/// los precios van a donde manda otra gente. Los días que cierra a la una, a ninguna hora.
pub fn con_ella(ms: u64) -> bool {
    (11 * 60..15 * 60).contains(&en_nueva_york(ms)) && !media_sesion(ms)
}
/// Cuando una acción se parte, o junta varias en una, Binance cambia el contrato de unidad: el precio salta, y durante un rato el
/// suyo y el del índice no hablan de lo mismo. A los tantos minutos se suelta lo que hubiera. Antes no se toca, y no se vuelve a
/// abrir hasta que el salto se olvida.
const REVUELTO: usize = 120;
/// Lo que se lleva espera en el libro a venderse cuando el precio haya hecho estas veces lo que se esperaba, y estos puntos
/// básicos más.
pub const GANA: [f64; 2] = [2.0, 10.0];
/// Lo que tiene que faltar de lo suyo, en partes de ello, para completar el que se llenó a medias.
pub const A_MEDIAS: f64 = 0.25;
/// Lo que se aguanta uno que ya no promete nada, en milisegundos.
pub const AGUANTA_MS: u64 = 60 * MINUTO_MS;
/// El que en una hora se ha movido más de tantas veces lo suyo no se abre durante estos minutos: es una noticia, y el contrato
/// la sabe antes que el índice. El 8 de septiembre de 2026 uno subió un 60 % en una mañana, y la regla lo vendía cada vez más
/// arriba. Regla y examen: PREREGISTRO_HASTA_DONDE_ARRIESGAR_ENTRE_SEMANA.md (26 dic 2026).
const NOTICIA: f64 = 7.0;
pub const CALLA: usize = 6 * 60;
/// Ruido que se supone en cada uno además del que se ve, en desviaciones al cuadrado. La décima parte que con la bolsa
/// cerrada: aquí es sólo una de las medidas, y lo aprendido ya sabe cuánto creerla.
const SUELO: f64 = 0.1;
/// Las medidas de los árboles.
const MEDIDAS: usize = 28;
/// Las que no cambian de signo si se mira para vender en vez de para comprar: el hueco, lo que se negocia y se mueve, la hora y
/// lo que vive el índice.
const SIN_LADO: [usize; 8] = [11, 12, 13, 14, 15, 16, 17, 26];
/// Lo que miran los árboles que saben de salidas: lo mismo, la nota y la de cada plazo.
const CON_NOTAS: usize = MEDIDAS + 1 + PLAZOS.len();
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

/// Los minutos que se miran uno a uno. Los de antes se resumen en [`Viejos`].
pub const CERCA: usize = 60;

/// La última hora de un contrato, del más viejo al de ahora y de minuto en minuto: los logaritmos de lo que valía él y de lo
/// que valía su acción. `NaN` si no se sabe.
#[derive(Clone, Debug)]
pub struct Cerca {
    pub precio: [f64; CERCA],
    pub indice: [f64; CERCA],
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
    /// Lo que pesa en la memoria larga lo de hace cero, uno, dos… minutos.
    larga: Vec<f64>,
    /// Cuánto se mueven a la vez, por filas.
    juntos: Vec<f32>,
    /// De cada uno, los que se le parecen y lo que pesan.
    parecidos: Vec<Vec<(usize, f64)>>,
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
        parecidos: parecidos(&dentro, &contratos, junta::PARECIDOS),
        contratos,
        filtro,
        larga: larga(),
        juntos: junta::encoge(juntos(&dentro), dentro.len()),
    })
}

fn larga() -> Vec<f64> {
    let pesa = |u: usize| (1.0 + u as f64 / 5.0).recip();
    let norma = (0..LARGA).map(pesa).sum::<f64>().sqrt();
    (0..LARGA).map(|u| pesa(u).sqrt() / norma).collect()
}

/// Lo aprendido de los días pasados: cuánto se va a mover cada uno en cada plazo, en sus desviaciones.
#[derive(Clone, Debug)]
pub struct Aprendido {
    /// Hasta cuándo ha mirado, en milisegundos.
    pub hasta: u64,
    bosques: [Bosque; PLAZOS.len()],
    /// Lo que gana una orden si se llena, que no es lo que se mueve el precio en un minuto cualquiera: se llena cuando el precio
    /// viene hacia ella. Uno dice lo que gana en el cuarto de hora siguiente, aparte de los demás y en sus desviaciones. El otro,
    /// lo que gana hasta que sale con las reglas de este archivo, en puntos básicos. `None`, no se aprendió.
    sitio: Option<[Bosque; 2]>,
}

impl Aprendido {
    /// Lee lo que escribe scripts/aprende_abierta.py. `None` si está cortado, si es de otra versión o si un árbol no termina.
    pub fn lee(datos: &[u8]) -> Option<Self> {
        let mut l = Lector(datos);
        let con_sitio = match &l.trae::<8>()? {
            b"BOLSA2\0\0" => false,
            b"BOLSA3\0\0" => true,
            _ => return None,
        };
        if l.u32()? != MEDIDAS {
            return None;
        }
        let hasta = u64::from_le_bytes(l.trae()?);
        let bosques = [Bosque::lee(&mut l, MEDIDAS)?, Bosque::lee(&mut l, MEDIDAS)?];
        let sitio = match con_sitio {
            true => Some([
                Bosque::lee(&mut l, MEDIDAS)?,
                Bosque::lee(&mut l, CON_NOTAS)?,
            ]),
            false => None,
        };
        l.0.is_empty().then_some(Self {
            hasta,
            bosques,
            sitio,
        })
    }

    /// ¿Aprendió también lo que gana una orden cuando se llena?
    pub fn sabe_lo_que_cuesta(&self) -> bool {
        self.sitio.is_some()
    }

    /// Lo que se espera que suba un contrato en cada plazo, en puntos básicos. `mueve`, lo que se mueve en un minuto normal, en
    /// lo mismo.
    fn notas(&self, x: &[f64; MEDIDAS], mueve: f64) -> [f64; PLAZOS.len()] {
        std::array::from_fn(|j| self.bosques[j].nota(x) * mueve * PLAZOS[j].sqrt())
    }

    /// La nota del que tiene estas medidas. `noticia`, los minutos que hace de la última, si la hay.
    fn nota(&self, x: &[f64; MEDIDAS], mueve: f64, noticia: Option<usize>) -> Nota {
        self.nota_y_hora(x, mueve, noticia).0
    }

    /// La nota, y lo que se espera que suba en la hora que viene, en puntos básicos.
    fn nota_y_hora(&self, x: &[f64; MEDIDAS], mueve: f64, noticia: Option<usize>) -> (Nota, f64) {
        let plazos = self.notas(x, mueve);
        let puntos: f64 = plazos.iter().sum();
        let nota = match noticia {
            Some(hace) => Nota::Noticia(puntos, hace),
            None if puntos.abs() > ENTRA => (self.vale(x, mueve, plazos))
                .map_or(Nota::Puntos(puntos), |vale| Nota::Sitio(puntos, vale)),
            None => Nota::Puntos(puntos),
        };
        (nota, junta::en_una_hora(plazos))
    }

    /// Lo que cuesta de verdad comprar uno, y venderlo, en puntos básicos y sin la comisión. Al que ya lo lleva, la nota de un
    /// cuarto de hora le llega entera. Al que espera a comprarlo, no: su orden se llena cuando el precio viene hacia ella. Lo que
    /// cuesta es la diferencia. `NaN` si este archivo no lo aprendió.
    fn cuestan(&self, x: &[f64; MEDIDAS], mueve: f64) -> [f64; 2] {
        let Some([llena, _]) = &self.sitio else {
            return [f64::NAN; 2];
        };
        let [corta, _] = self.notas(x, mueve);
        [1.0, -1.0]
            .map(|lado| lado * corta - llena.nota(&de_lado(x, lado)) * mueve * PLAZOS[0].sqrt())
    }

    /// Lo que vale darle el sitio al que tiene estas `notas`: lo que gana su orden si se llena, en puntos básicos y sumando lo
    /// que dicen los dos. Se compara un contrato con otro; por sí solo no es lo que se va a ganar.
    fn vale(&self, x: &[f64; MEDIDAS], mueve: f64, notas: [f64; PLAZOS.len()]) -> Option<f64> {
        let [llena, sale] = self.sitio.as_ref()?;
        let nota: f64 = notas.iter().sum();
        let lado = nota.signum();
        let mut suyo = [0.0; CON_NOTAS];
        suyo[..MEDIDAS].copy_from_slice(&de_lado(x, lado));
        suyo[MEDIDAS] = nota.abs();
        (suyo[MEDIDAS + 1..].iter_mut().zip(notas)).for_each(|(suyo, n)| *suyo = lado * n);
        Some(llena.nota(&suyo[..MEDIDAS]) * mueve * PLAZOS[0].sqrt() + sale.nota(&suyo))
    }
}

/// Las medidas de uno, vistas para comprarlo o, con `lado` negativo, para venderlo.
fn de_lado(x: &[f64; MEDIDAS], lado: f64) -> [f64; MEDIDAS] {
    let signo = |j| if SIN_LADO.contains(&j) { 1.0 } else { lado };
    std::array::from_fn(|j| signo(j) * x[j])
}

/// Qué hacer con un contrato en un minuto.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nota {
    /// Lo que se espera que suba, en puntos básicos.
    Puntos(f64),
    /// Lo mismo, de uno que tiene nota para entrar, y lo que vale darle el sitio: véase [`Aprendido::vale`].
    Sitio(f64, f64),
    /// Lo mismo, de uno que acaba de moverse como si hubiera una noticia, y los minutos que hace: véase [`NOTICIA`].
    Noticia(f64, usize),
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

/// Lo que miran los árboles y los minutos que hace de la última noticia, o por qué no se les pregunta.
type Visto = Result<([f64; MEDIDAS], Option<usize>), Nota>;

/// Lo que queda al minuto siguiente si a los `mitad` minutos queda la mitad.
fn queda(mitad: f64) -> f64 {
    0.5f64.powf(1.0 / mitad)
}

/// Media de lo que hay, con lo de hace `mitad` minutos pesando la mitad. Los huecos no cuentan, pero el tiempo pasa.
#[derive(Clone, Copy, Debug, Default)]
struct Media {
    suma: f64,
    peso: f64,
    cuantos: usize,
}

impl Media {
    fn con(mut self, x: &[f64], mitad: f64) -> Self {
        let queda = queda(mitad);
        for x in x {
            self.suma *= queda;
            self.peso *= queda;
            if x.is_finite() {
                self.suma += x;
                self.peso += 1.0;
                self.cuantos += 1;
            }
        }
        self
    }

    fn vale(&self, mitad: f64) -> f64 {
        if self.cuantos >= mitad.min(30.0) as usize {
            self.suma / self.peso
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
    /// Los minutos que hace de la última vez que en una hora se había movido demasiado.
    noticia: Option<usize>,
}

/// Lo que cambia de un minuto a otro empezando en `antes`, sin los saltos que no pueden ser de verdad. Con `sigue`, donde no
/// hay dato vale el de antes. Devuelve los minutos que hace del último salto.
fn cambia(mut antes: f64, x: &[f64], sigue: bool, sale: &mut [f64]) -> Option<usize> {
    let mut salto = None;
    for (i, (x, sale)) in x.iter().zip(sale).enumerate() {
        let ahora = if sigue && x.is_nan() { antes } else { *x };
        let va = ahora - antes;
        antes = ahora;
        let salta = va.abs() > SALTO;
        *sale = if salta { 0.0 } else { va };
        if salta {
            salto = Some(i);
        }
    }
    salto.map(|i| x.len() - 1 - i)
}

/// 7:5, 3:2 u 8:5 en ambos sentidos. Se confirma tras diez cierres más, incluso si cambia la hora.
#[derive(Clone, Copy, Debug, Default)]
struct Fraccion {
    antes: Option<[f64; 2]>,
    pendiente: Option<([f64; 2], usize)>,
    hace: Option<usize>,
}

impl Fraccion {
    fn con(mut self, precio: &[f64], indice: &[f64]) -> Self {
        const ESPERA: usize = 10;
        for (&p, &i) in precio.iter().zip(indice) {
            self.hace = self.hace.map(|h| h + 1);
            if let Some(([a, b], n)) = self.pendiente.take() {
                if (p - a).abs() <= 0.02 && (i - b).abs() <= 0.02 {
                    if n + 1 == ESPERA {
                        self.hace = Some(ESPERA);
                    } else {
                        self.pendiente = Some(([a, b], n + 1));
                    }
                }
            }
            if let Some([a, b]) = self.antes.replace([p, i]) {
                let salto = p - a;
                let cerca = |x: f64| {
                    let r = x.ln().copysign(salto);
                    (salto - r).abs() <= 0.01 && (i - b - r).abs() <= 0.01
                };
                if salto.abs() > 0.3 && [1.4, 1.5, 1.6].into_iter().any(cerca) {
                    self.pendiente = Some(([p, i], 0));
                }
            }
        }
        self
    }
}

/// Lo de un contrato hasta hace una hora, resumido: hasta que no acaba otro minuto, no cambia, y entonces se sigue desde aquí.
#[derive(Clone, Debug)]
struct Viejo {
    /// Lo último que valían él y su índice.
    precio: f64,
    indice: f64,
    /// Lo que se ha movido, en desviaciones, con cada una de [`MITADES`] y con la memoria larga.
    movido: [f64; MITADES.len()],
    larga: f64,
    /// Lo que se separa de su índice, con cada una de [`DEL_INDICE`].
    separa: [Media; DEL_INDICE.len()],
    salto: Option<usize>,
    fraccion: Fraccion,
    /// Lo que se movió en cada minuto de la última hora de entonces.
    hora: [f64; CERCA],
    noticia: Option<usize>,
    /// De qué sale: lo que se mueve en un minuto, y todos los minutos de él y de su índice.
    desvio: f64,
    minutos: [Vec<f64>; 2],
    /// Lo que se movió en cada uno, en desviaciones.
    z: Vec<f64>,
    /// Con lo que siguen [`cambia`] y [`noticia`]: lo último que se supo que valía, y lo que se movió en la última hora.
    ultimo: f64,
    va: f64,
}

/// Lo de todos los que cuentan hasta hace una hora.
#[derive(Clone, Debug)]
pub struct Viejos {
    /// De cuántos minutos es.
    largo: usize,
    suyos: Vec<Viejo>,
}

impl Viejo {
    /// Sin haber visto ningún minuto.
    fn nada(desvio: f64) -> Self {
        Self {
            precio: f64::NAN,
            indice: f64::NAN,
            movido: [0.0; MITADES.len()],
            larga: 0.0,
            separa: Default::default(),
            salto: None,
            fraccion: Fraccion::default(),
            hora: [0.0; CERCA],
            noticia: None,
            desvio,
            minutos: Default::default(),
            z: Vec::new(),
            ultimo: f64::NAN,
            va: 0.0,
        }
    }

    /// Si es de lo mismo y sólo faltan los minutos de después: lo de antes no ha cambiado en nada.
    fn vale(&self, minutos: [&[f64]; 2], desvio: f64) -> bool {
        let igual = |(a, b): (&Vec<f64>, &[f64])| {
            let iguales = |(a, b): (&f64, &f64)| a.to_bits() == b.to_bits();
            a.len() <= b.len() && a.iter().zip(b).all(iguales)
        };
        self.desvio.to_bits() == desvio.to_bits() && self.minutos.iter().zip(minutos).all(igual)
    }

    /// `minutos`, los de él y los de su índice, en logaritmos y de minuto en minuto, hasta hace una hora. Con `antes`, el resumen
    /// de cuando había menos, sólo se miran los nuevos y sale lo mismo.
    fn de(minutos: [&[f64]; 2], desvio: f64, larga: &[f64], antes: Option<Self>) -> Self {
        let mut v =
            (antes.filter(|v| v.vale(minutos, desvio))).unwrap_or_else(|| Self::nada(desvio));
        let van = v.z.len();
        let [precio, indice] = minutos.map(|x| &x[van..]);
        let n = precio.len();
        if n > 0 {
            let mut z = vec![0.0; n];
            let salta_indice = cambia(v.indice, indice, false, &mut z);
            let salta = cambia(v.ultimo, precio, true, &mut z);
            let salto = [salta, salta_indice].into_iter().flatten().min();
            v.salto = salto.or(v.salto.map(|hace| hace + n));
            let (va, nueva) = noticia(v.va, &v.hora, &z, desvio);
            v.va = va;
            v.noticia = nueva.or(v.noticia.map(|hace| hace + n));
            let hora: Vec<_> = v.hora.iter().chain(&z).copied().collect();
            v.hora.copy_from_slice(&hora[n..]);
            z.iter_mut().for_each(|x| *x = en_su_medida(*x, desvio));
            let separa: Vec<_> = (precio.iter().zip(indice))
                .map(|(p, i)| {
                    v.precio = if p.is_finite() { *p } else { v.precio };
                    v.precio - i
                })
                .collect();
            for (media, mitad) in v.separa.iter_mut().zip(DEL_INDICE) {
                *media = media.con(&separa, mitad);
            }
            for (movido, mitad) in v.movido.iter_mut().zip(MITADES) {
                *movido = suma(*movido, &z, queda(mitad));
            }
            v.fraccion = v.fraccion.con(precio, indice);
            v.ultimo = (precio.iter().copied().rfind(|x| !x.is_nan())).unwrap_or(v.ultimo);
            v.indice = indice[n - 1];
            v.z.append(&mut z);
            for (suyos, nuevos) in v.minutos.iter_mut().zip([precio, indice]) {
                suyos.extend_from_slice(nuevos);
            }
        }
        // Lo que pesa cada minuto en la memoria larga cambia cada vez
        let pesan = v.z.iter().rev().zip(&larga[CERCA..]);
        v.larga = pesan.map(|(z, p)| z * p).sum();
        v
    }
}

/// Los minutos que hace de la última vez que lo movido en una hora pasó de [`NOTICIA`]. `antes`, lo de la hora de antes, que en
/// total es `va`. Devuelve también en cuánto queda.
fn noticia(mut va: f64, antes: &[f64; CERCA], suyo: &[f64], desvio: f64) -> (f64, Option<usize>) {
    let tope = NOTICIA * desvio * (CERCA as f64).sqrt();
    let cuanto = |x: &f64| if x.is_nan() { 0.0 } else { *x };
    let salen = antes.iter().chain(suyo).map(cuanto);
    let mut hace = None;
    for (i, (entra, sale)) in suyo.iter().map(cuanto).zip(salen).enumerate() {
        va += entra - sale;
        if va.abs() > tope {
            hace = Some(suyo.len() - 1 - i);
        }
    }
    (va, hace)
}

/// Lo que se mueve en un minuto, en desviaciones. Del que no se sabe, como si no se hubiera movido.
fn en_su_medida(x: f64, desvio: f64) -> f64 {
    if x.is_nan() {
        return 0.0;
    }
    (x / desvio).clamp(-COLA, COLA)
}

/// Suma `z` a lo que había, que cada minuto se queda en `queda`.
fn suma(habia: f64, z: &[f64], queda: f64) -> f64 {
    z.iter().fold(habia, |va, z| va * queda + z)
}

impl Suyo {
    fn mira(viejo: &Viejo, m: &Cerca, desvio: f64, larga: &[f64]) -> Self {
        // Del que hace una hora no tenía ningún precio no se sabe nada, y para los demás es como si no se hubiera movido
        let Some(antes) = Some(viejo.precio).filter(|p| p.is_finite()) else {
            return Self {
                movido: [0.0; MITADES.len() + 2],
                separado: [f64::NAN; DEL_INDICE.len()],
                entero: f64::NAN,
                indice: [f64::NAN; 3],
                solo_el: f64::NAN,
                vivo: f64::NAN,
                agitado: 0.0,
                ultimos: 0.0,
                salto: None,
                noticia: None,
            };
        };
        let [mut suyo, mut del_indice] = [[0.0; CERCA]; 2];
        let salta = cambia(antes, &m.precio, true, &mut suyo);
        let salta_indice = cambia(viejo.indice, &m.indice, false, &mut del_indice);
        let fraccion = viejo.fraccion.con(&m.precio, &m.indice).hace;
        let cuanto = |x: &f64| if x.is_nan() { 0.0 } else { *x };
        let va = viejo.hora.iter().map(cuanto).sum();
        let (_, nueva) = noticia(va, &viejo.hora, &suyo, desvio);
        let mut z: [f64; CERCA] = std::array::from_fn(|k| en_su_medida(suyo[k], desvio));
        let mut movido = [z[CERCA - 1]; MITADES.len() + 2];
        for (x, (mitad, habia)) in movido[1..].iter_mut().zip(MITADES.iter().zip(viejo.movido)) {
            let queda = queda(*mitad);
            *x = suma(habia, &z, queda) * (1.0 - queda * queda).sqrt();
        }
        movido[MITADES.len() + 1] =
            z.iter().rev().zip(larga).map(|(z, p)| z * p).sum::<f64>() + viejo.larga;
        if fraccion.is_some() {
            movido.fill(0.0);
            z.fill(0.0);
        }
        let mut va = antes;
        let separa: [f64; CERCA] = std::array::from_fn(|k| {
            va = if m.precio[k].is_finite() {
                m.precio[k]
            } else {
                va
            };
            va - m.indice[k]
        });
        let hoy = separa[CERCA - 1];
        let corta = |x: f64| (x / desvio).clamp(-COLA_INDICE, COLA_INDICE);
        let ultimos = |n: usize| -> f64 {
            (del_indice[CERCA - n..].iter())
                .filter(|x| x.is_finite())
                .sum()
        };
        let mide =
            |x: &[f64]| -> f64 { (x.iter().filter(|x| x.is_finite())).map(|x| x.abs()).sum() };
        let mut separado = DEL_INDICE;
        for (x, media) in separado.iter_mut().zip(viejo.separa) {
            *x = corta(hoy - media.con(&separa, *x).vale(*x));
        }
        // Lo viejo acabó hace una hora
        let [viejo, sabida] = [viejo.salto, viejo.noticia].map(|x| x.map(|hace| hace + CERCA));
        Self {
            movido,
            separado,
            entero: (hoy * 1e4).clamp(-200.0, 200.0),
            indice: [1, 5, 15].map(|n| corta(ultimos(n) / (n as f64).sqrt())),
            solo_el: corta(suyo[CERCA - 1] - del_indice[CERCA - 1]),
            vivo: (mide(&del_indice) / (mide(&suyo) + 1e-9)).clamp(0.0, 3.0),
            agitado: mide(&z) / 60.0,
            ultimos: mide(&z[CERCA - 5..]) / 5.0,
            salto: [salta, salta_indice, viejo, fraccion]
                .into_iter()
                .flatten()
                .min(),
            noticia: nueva.or(sabida),
        }
    }
}

/// Lo que se compara con los demás: lo que se ha movido, de siete maneras, y lo que se separa de su índice.
const JUNTAS: usize = MITADES.len() + 3;

impl Dia {
    pub fn saltos(&self) -> Vec<(usize, f64)> {
        self.contratos.iter().map(|c| (c.i, c.salto())).collect()
    }

    /// Lo que se ha apartado cada uno de lo que dicen los demás.
    fn apartados(&self, movidos: &[[f64; JUNTAS]]) -> Vec<[f64; JUNTAS]> {
        (self.filtro.chunks_exact(self.contratos.len()))
            .map(|fila| {
                let mut va = [0.0; JUNTAS];
                for (f, m) in fila.iter().zip(movidos) {
                    va.iter_mut().zip(m).for_each(|(va, m)| *va += f * m);
                }
                va
            })
            .collect()
    }

    /// Lo de cada uno hasta hace una hora, en logaritmos y de minuto en minuto desde las 00:00 UTC de la víspera: él y su
    /// índice. `None` si no son todos igual de largos. Con `antes`, lo del minuto anterior, cuesta poco: véase [`Viejo::de`].
    pub fn viejos<'a>(
        &self,
        minutos: impl Fn(usize) -> Option<[&'a [f64]; 2]>,
        antes: Option<Viejos>,
    ) -> Option<Viejos> {
        let suyos: Vec<_> = (self.contratos.iter())
            .map(|c| Some((c, minutos(c.i)?)))
            .collect::<Option<_>>()?;
        let largo = suyos.first()?.1[0].len();
        if suyos
            .iter()
            .any(|(_, m)| m.iter().any(|x| x.len() != largo))
        {
            return None;
        }
        let mut antes = antes.map(|v| v.suyos).unwrap_or_default().into_iter();
        let suyos = (suyos.into_iter())
            .map(|(c, m)| Viejo::de(m, c.desvio / 60f64.sqrt(), &self.larga, antes.next()))
            .collect();
        Some(Viejos { largo, suyos })
    }

    /// Lo que miran los árboles de cada contrato que cuenta. Positivo, a favor de comprar.
    fn medidas(
        &self,
        viejos: &Viejos,
        cerca: impl Fn(usize) -> Option<Cerca>,
        ahora_ms: u64,
    ) -> Option<Vec<Visto>> {
        if viejos.largo + CERCA != minutos(ahora_ms) || viejos.suyos.len() != self.contratos.len() {
            return None;
        }
        let mut huecos = Vec::with_capacity(self.contratos.len());
        let suyos: Vec<_> = (self.contratos.iter().zip(&viejos.suyos))
            .map(|(c, viejo)| {
                let m = cerca(c.i)?;
                huecos.push(m.hueco);
                Some(Suyo::mira(viejo, &m, c.desvio / 60f64.sqrt(), &self.larga))
            })
            .collect::<Option<_>>()?;
        let juntas = |s: &Suyo| {
            let mut x = [0.0; JUNTAS];
            x[..JUNTAS - 1].copy_from_slice(&s.movido);
            // Los que no se sabe, para los demás es como si no se hubieran separado
            if s.salto.is_none() && s.separado[1].is_finite() {
                x[JUNTAS - 1] = s.separado[1];
            }
            x
        };
        let ruido = self.apartados(&suyos.iter().map(juntas).collect::<Vec<_>>());
        let todos = suyos.iter().map(|s| s.ultimos).sum::<f64>() / suyos.len() as f64;
        let hora = en_nueva_york(ahora_ms) as f64 / 60.0;
        let de_uno = |(k, (s, c)): (usize, (&Suyo, &Contado))| {
            let en_pb = c.desvio / 60f64.sqrt() * 1e4;
            let (hueco, ruido) = (huecos[k], &ruido[k]);
            let x = [
                -ruido[1],
                -ruido[2],
                -ruido[3],
                -ruido[4],
                -ruido[5],
                -ruido[6],
                -s.movido[1],
                -s.movido[3],
                -ruido[0],
                ruido[0] - s.movido[0],
                ruido[1] - s.movido[1],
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
                -ruido[JUNTAS - 1],
            ];
            match s.salto {
                Some(hace) if hace >= REVUELTO => Err(Nota::Fuera),
                None if x.iter().all(|x| x.is_finite()) => {
                    Ok((x, s.noticia.filter(|hace| *hace < CALLA)))
                }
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

    /// La nota de cada uno, en el orden de las series. Lo viejo se resume una vez por minuto, y con eso y la última hora de
    /// cada uno, preguntar otra vez cuesta poco: se puede hacer con cada precio que llega.
    pub fn notas(
        &self,
        viejos: &Viejos,
        cerca: impl Fn(usize) -> Option<Cerca>,
        ahora_ms: u64,
        sabe: &Aprendido,
    ) -> Option<Vec<Nota>> {
        let todos = self.notas_y_espera(viejos, cerca, ahora_ms, sabe, false)?;
        Some(todos.0)
    }

    /// Las notas, y lo que se espera de cada uno en la hora que viene. Con `cuestan`, también lo que cuesta de verdad comprarlo y
    /// venderlo, si `sabe` lo aprendió.
    pub fn notas_y_espera(
        &self,
        viejos: &Viejos,
        cerca: impl Fn(usize) -> Option<Cerca>,
        ahora_ms: u64,
        sabe: &Aprendido,
        cuestan: bool,
    ) -> Option<(Vec<Nota>, Vec<Espera>)> {
        let mut notas = vec![Nota::NoSeSabe; self.series];
        let mut espera = vec![Espera::NADA; self.series];
        let medidas = self.medidas(viejos, &cerca, ahora_ms)?;
        let siguen = self.siguen(viejos, &cerca);
        for ((c, x), sigue) in self.contratos.iter().zip(medidas).zip(siguen) {
            match x {
                Ok((x, noticia)) => {
                    let mueve = c.desvio / 60f64.sqrt() * 1e4;
                    let suyo = &mut espera[c.i];
                    (notas[c.i], suyo.sube) = sabe.nota_y_hora(&x, mueve, noticia);
                    suyo.sigue = sigue * mueve;
                    if cuestan {
                        suyo.cuesta = sabe.cuestan(&x, mueve);
                    }
                }
                Err(nota) => notas[c.i] = nota,
            }
        }
        Some((notas, espera))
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
        let abre = !negocia(ahora_ms);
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
                    Nota::Puntos(x) | Nota::Sitio(x, _) | Nota::Noticia(x, _) => x * lado >= -ENTRA,
                    Nota::NoSeSabe => true,
                    Nota::Fuera => false,
                };
                if sigue {
                    salida[c.i] = match notas[c.i] {
                        Nota::NoSeSabe => lleva[c.i],
                        _ => lado * tope,
                    };
                    orden.push(c.i);
                }
            } else if let Nota::Puntos(x) | Nota::Sitio(x, _) | Nota::Noticia(x, _) = notas[c.i] {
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

    /// A los que ganarían esos `puntos` básicos o más si su orden se llena, lo que se les coge ahora mismo del otro lado del
    /// libro: hasta esos `dolares`, el doble si negocian al día diez millones o más, y nunca más de lo que negocian en un
    /// minuto corriente. Y al lado, en tanto por uno, lo que se puede pagar por encima del precio al que esperarían: lo que
    /// prometen de más. PREREGISTRO_CRUZAR_LO_MEJOR.md (28 dic 2026).
    pub fn coge(&self, notas: &[Nota], puntos: f64, dolares: f64) -> Vec<(usize, f64, f64)> {
        let mucho = |mueve: f64| if mueve < 1e7 { dolares } else { 2.0 * dolares };
        let sobra = |i: usize| match notas.get(i) {
            Some(Nota::Sitio(_, vale)) if *vale >= puntos => Some((vale - puntos) * 1e-4),
            _ => None,
        };
        (self.contratos.iter())
            .filter_map(|c| Some((c.i, mucho(c.mueve).min(c.mueve / 1_440.0), sobra(c.i)?)))
            .collect()
    }

    /// Lo que puede llevar cada contrato, en partes del total. `NaN` en los que no cuentan o no se operan.
    pub fn topes(&self, reparto: &Reparto) -> Vec<f64> {
        reparto.topes(self.series, &self.contratos)
    }

    /// Como [`crate::bolsa_cerrada::Foto::con_todos`].
    pub fn con_todos(&self) -> Vec<f64> {
        con_todos(self.series, &self.contratos)
    }

    /// Como [`Dia::pesos`], pero cada contrato lleva lo suyo. Lo que ya se lleva espera en el libro a venderse con ganancia,
    /// y sale si la nota va en contra o si, pasada una hora, ya no va a favor. Al que se llenó a medias y promete como para
    /// entrar se le pide lo que falta, como una entrada más: trae a la vez el peso nuevo y a cuánto se vendería si al final no
    /// se pide (PREREGISTRO_COMPLETAR_LO_LLENADO_A_MEDIAS.md). El sitio que queda es para el que más gana si su orden se llena, y
    /// si eso no se aprendió, para el de más nota por lo que se mueve (PREREGISTRO_A_QUIEN_DARLE_EL_SITIO.md): hasta su tope,
    /// después para el siguiente, y así hasta llenar el total. Al que no ganaría nada no se le abre ni se le completa. No
    /// entra el que inclinaría la cartera más de la cuenta si sólo se llenaran las entradas de su lado, ni el que acaba de tener
    /// una noticia. Con Nueva York abierta no entra ninguno, y si se pide ([`Reparto::con_ella`]), a unas horas sólo los que más
    /// prometen: PREREGISTRO_LOS_LUNES_Y_LOS_VIERNES_ANEXO_2.md. No es un tope de lo inclinada que puede quedar: si además salen a la vez los del otro lado, se inclina más.
    /// Contarlos se probó y no pasó: PREREGISTRO_EL_FRENO_CONTANDO_LAS_SALIDAS.md. `viejos`, los que se llevan desde hace una hora. `llega`, si su tope da para su orden más
    /// pequeña. Devuelve también los que entran o se completan, del que más promete al que menos. Reglas y exámenes:
    /// PREREGISTRO_CADA_CONTRATO_LO_SUYO_ENTRE_SEMANA.md y PREREGISTRO_HASTA_DONDE_ARRIESGAR_ENTRE_SEMANA.md (26 dic 2026).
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
        let abre = !por_abrir(ahora_ms, reparto.antes, ABIERTA);
        let tarde = reparto.con_ella.filter(|_| con_ella(ahora_ms));
        let vale =
            |c: &Contado| matches!(notas[c.i], Nota::Sitio(_, v) if tarde.is_some_and(|x| v > x));
        let entra = |c: &Contado| (abre || vale(c)) && llega[c.i] && c.mueve < GRANDE;
        // A quién primero, y con cero o menos no entra
        let primero = |c: &Contado| match notas[c.i] {
            Nota::Sitio(_, vale) => vale,
            Nota::Puntos(x) => x.abs() / c.desvio,
            _ => 0.0,
        };
        let entra = |c: &Contado| entra(c) && primero(c) > 0.0;
        let nada = |peso| Quiero { peso, gana: 0.0 };
        let mut salida = vec![nada(f64::NAN); self.series];
        let mut entran = Vec::new();
        for c in self.contratos.iter().filter(|c| c.se_opera) {
            let hay = lleva[c.i];
            salida[c.i] = nada(0.0);
            match notas[c.i] {
                Nota::Puntos(x) | Nota::Sitio(x, _) if hay != 0.0 => {
                    let a_favor = x * hay.signum();
                    if a_favor >= -reparto.contra && !(viejos[c.i] && a_favor < 0.0) {
                        let gana = reparto.por_nota * a_favor.max(0.0) + reparto.gana;
                        salida[c.i] = Quiero {
                            peso: hay,
                            gana: if reparto.gana > 0.0 { gana * 1e-4 } else { 0.0 },
                        };
                    }
                    let suyo = reparto.tope(c);
                    let falta = suyo - hay.abs();
                    if entra(c) && a_favor > ENTRA && falta >= reparto.a_medias * suyo {
                        entran.push((primero(c), hay.signum() * falta, c));
                    }
                }
                Nota::Puntos(x) | Nota::Sitio(x, _) if entra(c) && x.abs() > ENTRA => {
                    entran.push((primero(c), x.signum() * reparto.tope(c), c));
                }
                // De lo que no se sabe nada, y de lo que tiene una noticia, se espera lo mismo que con nota cero
                Nota::NoSeSabe | Nota::Noticia(..) if hay != 0.0 => {
                    salida[c.i] = Quiero {
                        peso: hay,
                        gana: reparto.gana * 1e-4,
                    };
                }
                _ => {}
            }
        }
        entran.sort_by(|a, b| b.0.total_cmp(&a.0));
        let cuentas = cuentas(self.series, &self.contratos);
        let neto =
            (cuentas.each_ref()).map(|x| lleva.iter().zip(x).map(|(l, x)| l * x).sum::<f64>());
        // Lo que quedaría en cada cuenta si sólo se llenaran las compras, y si sólo se llenaran las ventas
        let mut lados = [neto; 2];
        let mut orden = Vec::new();
        let mut queda = 1.0 - lleva.iter().map(|l| l.abs()).sum::<f64>();
        // Todo lo que se lleva espera en el libro a venderse: lo que cubre a otro de su familia puede salir antes
        let mut cupos = reparto.cupos(&self.contratos, lleva);
        for (i, hay) in lleva.iter().enumerate() {
            cupos.reserva(i, -hay);
        }
        for (_, pide, c) in entran {
            let peso = pide.signum() * pide.abs().min(queda);
            let peso = cupos.limita(c.i, peso, lleva[c.i]);
            let va = &mut lados[usize::from(pide < 0.0)];
            let iria: [f64; 2] = std::array::from_fn(|j| va[j] + peso * cuentas[j][c.i]);
            let inclina = |(antes, iria): (&f64, &f64)| {
                iria.abs() > reparto.inclina + 1e-9 && iria.abs() > antes.abs()
            };
            // Con lo poco que quede no se pone una orden: el sitio espera a que salga otro
            if queda <= 0.0
                || peso.abs() < pide.abs().min(ORDEN)
                || va.iter().zip(&iria).any(inclina)
            {
                continue;
            }
            cupos.reserva(c.i, peso);
            salida[c.i].peso = lleva[c.i] + peso;
            orden.push(c.i);
            queda -= peso.abs();
            *va = iria;
        }
        Some((salida, orden))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::bolsa_cerrada::{DE_GOLPE, DE_SU_DINERO};
    use crate::bosque::HOJA;

    #[test]
    fn seis_exactos_no_abren_ni_cierran() {
        let mut notas = puntos(&[0.0; N]);
        notas[0] = Nota::Puntos(-6.0);
        notas[1] = Nota::Puntos(6.0);
        let mut lleva = [0.0; N];
        lleva[0] = 0.1;
        let (p, _) = sueltos().pesos(&notas, T, &lleva, &[true; N], 0.1).unwrap();
        assert_eq!((p[0], p[1]), (0.1, 0.0));
    }

    #[test]
    fn diez_millones_ya_duplican_la_orden() {
        let mut d = sueltos();
        d.contratos[0].mueve = 10_000_000.0;
        let mut notas = vec![Nota::Fuera; N];
        notas[0] = Nota::Sitio(30.0, 46.0);
        let v = d.coge(&notas, 45.0, 150.0);
        assert_eq!((v.len(), v[0].0, v[0].1), (1, 0, 300.0));
    }

    mod en_vivo;
    mod junta;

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
            larga: larga(),
            juntos: solos(N),
            parecidos: vec![Vec::new(); N],
        }
    }

    /// Cada uno, a lo suyo.
    fn solos(n: usize) -> Vec<f32> {
        (0..n * n).map(|k| f32::from(k % (n + 1) == 0)).collect()
    }

    /// Un contrato minuto a minuto, con sus precios, del más viejo al de ahora.
    #[derive(Clone, Debug, Default)]
    struct Minutos {
        precio: Vec<f64>,
        indice: Vec<f64>,
        hueco: f64,
    }

    /// Lo de hace más de una hora resumido, y lo demás minuto a minuto.
    fn parte(d: &Dia, m: &[Minutos]) -> Option<(Viejos, Vec<Cerca>)> {
        let ln = |x: &Vec<f64>| x.iter().map(|x| x.ln()).collect::<Vec<_>>();
        let todo: Vec<_> = (m.iter()).map(|m| [&m.precio, &m.indice].map(ln)).collect();
        let viejos = |i: usize| Some(todo[i].each_ref().map(|x| &x[..x.len() - CERCA]));
        let viejos = d.viejos(viejos, None)?;
        let fin = |x: &Vec<f64>| *x.last_chunk().unwrap();
        let cerca = (m.iter().zip(&todo))
            .map(|(m, [precio, indice])| Cerca {
                precio: fin(precio),
                indice: fin(indice),
                hueco: m.hueco,
            })
            .collect();
        Some((viejos, cerca))
    }

    /// El caso que debe fallar: coger con prisa lo que no promete bastante o no se sabe cuánto vale, o coger de uno que casi no
    /// se negocia como si fuera de los grandes.
    #[test]
    fn se_coge_de_los_que_mas_prometen_y_segun_lo_que_se_negocian() {
        let mut d = sueltos();
        for (i, mueve) in [(0, 1e6), (1, 9.9e6), (2, 2e7), (3, 72_000.0), (4, 1e6)] {
            d.contratos[i].mueve = mueve;
        }
        let mut notas = vec![Nota::Sitio(30.0, 44.9); N];
        for i in 0..4 {
            notas[i] = Nota::Sitio([30.0, -30.0][i % 2], 45.0);
        }
        (notas[4], notas[5], notas[6], notas[7]) = (
            Nota::Puntos(90.0),
            Nota::Noticia(90.0, 1),
            Nota::NoSeSabe,
            Nota::Fuera,
        );
        let v = d.coge(&notas, 45.0, 150.0);
        let cuanto: Vec<_> = v.iter().map(|x| (x.0, x.1)).collect();
        assert_eq!(cuanto, [(0, 150.0), (1, 150.0), (2, 300.0), (3, 50.0)]);
        assert!(v.iter().all(|x| x.2 == 0.0));
        assert!(d.coge(&notas, 45.1, 150.0).is_empty());
        // Lo que prometen de más es lo que se puede pagar de más
        let v = d.coge(&notas, 20.0, 150.0);
        assert_eq!(v.len(), N - 4);
        let mas = |i| v.iter().find(|x| x.0 == i).map(|x| x.2).unwrap();
        assert!((mas(0) - 25.0e-4).abs() < 1e-12 && (mas(N - 1) - 24.9e-4).abs() < 1e-12);
    }

    fn medidas(d: &Dia, m: &[Minutos], ahora: u64) -> Option<Vec<Result<[f64; MEDIDAS], Nota>>> {
        let (viejos, cerca) = parte(d, m)?;
        let x = d.medidas(&viejos, |i| cerca.get(i).cloned(), ahora)?;
        Some(x.into_iter().map(|x| x.map(|(x, _)| x)).collect())
    }

    #[test]
    fn seguir_desde_el_minuto_anterior_da_lo_mismo_que_empezar() {
        let mut semilla = 7u64;
        let mut azar = || {
            semilla = semilla.wrapping_mul(6_364_136_223_846_793_005) + 1;
            (semilla >> 33) as f64 / (1u64 << 31) as f64
        };
        // Se mueven, callan a ratos, uno tiene una noticia, otro se parte en dos y medio y otro vale cero un minuto
        let largo = 4 * CERCA;
        let mut todo: Vec<[Vec<f64>; 2]> = (0..N)
            .map(|i| {
                let mut va = 4.0;
                let minutos = (0..largo).map(|k| {
                    va += 2e-3 * (azar() - 0.5);
                    va += if i == 3 && k == 90 { 0.05 } else { 0.0 };
                    va += if i == 4 && k == 100 { 1.5f64.ln() } else { 0.0 };
                    let precio = match azar() {
                        _ if i == 5 && k == 110 => f64::NEG_INFINITY,
                        x if x < 0.2 => f64::NAN,
                        _ => va + 1e-4 * azar(),
                    };
                    (precio, if azar() < 0.05 { f64::NAN } else { va })
                });
                minutos.unzip::<_, _, Vec<_>, Vec<_>>().into()
            })
            .collect();
        let mut d = sueltos();
        let mira = |d: &Dia, todo: &[[Vec<f64>; 2]], k: usize, antes: Option<Viejos>| {
            d.viejos(|i| Some(todo[i].each_ref().map(|x| &x[..k])), antes)
                .unwrap()
        };
        let mut antes = None;
        for k in (1..largo).filter(|k| k % 50 < 40) {
            match k {
                // Llega un minuto que faltaba, cambia lo que se mueve cada uno, y empieza otro día
                120 => todo[6][0][33] = 4.1,
                160 => d.contratos.iter_mut().for_each(|c| c.desvio *= 1.1),
                200 => (todo.iter_mut().flatten()).for_each(|x| drop(x.drain(..20))),
                _ => {}
            }
            let k = if k < 200 { k } else { k - 20 };
            let (sigue, nuevo) = (mira(&d, &todo, k, antes.take()), mira(&d, &todo, k, None));
            assert_eq!(format!("{sigue:?}"), format!("{nuevo:?}"), "{k}");
            antes = Some(sigue);
        }
        // Y sigue de verdad: si lo de antes fuera otra cosa, se notaría
        let (mut otro, hasta) = (antes.unwrap(), largo - 20);
        otro.suyos[0].movido[4] += 1.0;
        let [sigue, nuevo] =
            [Some(otro), None].map(|antes| mira(&d, &todo, hasta, antes).suyos[0].movido[4]);
        assert!(sigue > nuevo + 0.5, "{sigue} {nuevo}");
    }

    const TOPE: f64 = 0.02;

    fn puntos(notas: &[f64]) -> Vec<Nota> {
        notas.iter().map(|x| Nota::Puntos(*x)).collect()
    }

    fn puestos(p: &[f64]) -> Vec<usize> {
        (0..p.len()).filter(|i| p[*i] != 0.0).collect()
    }

    #[test]
    fn sin_dato_no_completa_ni_recorta() {
        let mut lleva = [0.0; N];
        lleva[..4].copy_from_slice(&[0.01, -0.01, 0.06, -0.06]);
        let (p, _) = sueltos()
            .pesos(&[Nota::NoSeSabe; N], T, &lleva, &[true; N], 0.04)
            .unwrap();
        assert_eq!(p.as_slice(), &lleva[..]);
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
        quita: 0.09,
        suyo: DE_SU_DINERO,
        contra: ENTRA,
        gana: GANA[1],
        por_nota: GANA[0],
        a_medias: A_MEDIAS,
        antes: 30,
        con_ella: None,
        inclina: DE_GOLPE,
        familias: Vec::new(),
        suelta: None,
        aversion: None,
        sin_tope: false,
        entre_todos: None,
        garantia: crate::bolsa_cerrada::GARANTIA,
        coste: 0.0,
        sigue: 0.0,
        palancas: Vec::new(),
    };
    const SUYO: f64 = 0.09 / 0.21 / 7.0;

    /// La campana suena a las 13:30 UTC en verano y a las 14:30 en invierno. El caso que debe fallar: contar desde las nueve,
    /// o volver a dejar entrar mientras se negocia.
    #[test]
    fn antes_de_que_abra_nueva_york_son_los_minutos_que_se_digan() {
        // 14 de septiembre y 14 de diciembre de 2026, a las 00:00 UTC
        for (dia, abre) in [(1_789_344_000_000, 810), (1_797_206_400_000, 870)] {
            for (antes, tras, minuto, espera) in [
                (30, 390, abre - 31, false),
                (30, 390, abre - 30, true),
                (150, 390, abre - 151, false),
                (150, 390, abre - 150, true),
                (150, 390, abre, true),
                (150, 390, abre + 389, true),
                (150, 390, abre + 390, false),
                (150, 9_999, abre + 390, false),
                (30, 120, abre + 119, true),
                (30, 120, abre + 120, false),
                (30, 0, abre - 1, true),
                (30, 0, abre, false),
                (570, 390, abre - 571, false),
                (570, 390, abre - 570, true),
                (9_999, 390, abre - 571, false),
            ] {
                let hay = por_abrir(dia + minuto * MINUTO_MS, antes, tras);
                assert_eq!(hay, espera, "{dia} {antes} {tras} {minuto}");
            }
            // Con media hora es lo de siempre
            for minuto in 0..24 * 60 {
                let t = dia + minuto * MINUTO_MS;
                assert_eq!(por_abrir(t, 30, ABIERTA), negocia(t), "{dia} {minuto}");
            }
        }
    }

    /// De once a tres en Nueva York, y sólo el que promete más de veinte. El caso que debe fallar: que entre cualquiera, que entre
    /// alguno cerca de la campana o del cierre, o que sin pedirlo entre el que más promete.
    #[test]
    fn con_nueva_york_abierta_entra_lo_que_mas_promete_si_se_pide() {
        let mut d = sueltos();
        d.contratos[3].mueve = GRANDE;
        let mut notas = puntos(&[0.0; N]);
        notas[0] = Nota::Sitio(30.0, 20.1);
        notas[1] = Nota::Sitio(30.0, 20.0);
        notas[2] = Nota::Puntos(90.0);
        notas[3] = Nota::Sitio(30.0, 90.0);
        // 14 de septiembre y 14 de diciembre de 2026: las doce de la noche en Nueva York
        for noche in [1_789_358_400_000, 1_797_224_400_000] {
            for (hora, entran) in [
                (8 * 60 + 59, vec![0, 1, 2]),
                (9 * 60, vec![]),
                (11 * 60 - 1, vec![]),
                (11 * 60, vec![0]),
                (15 * 60 - 1, vec![0]),
                (15 * 60, vec![]),
                (16 * 60 - 1, vec![]),
                (16 * 60, vec![0, 1, 2]),
            ] {
                for pide in [None, Some(20.0)] {
                    let r = Reparto {
                        con_ella: pide,
                        ..REPARTO
                    };
                    let ahora = noche + hora * MINUTO_MS;
                    let (p, _) = d
                        .pesos_por_riesgo(&notas, ahora, &[0.0; N], &[true; N], &[false; N], &r)
                        .unwrap();
                    let hay: Vec<_> = (0..N).filter(|i| p[*i].peso > 0.0).collect();
                    let negocia = (9 * 60..16 * 60).contains(&hora);
                    let espera = if pide.is_none() && negocia {
                        &[][..]
                    } else {
                        &entran
                    };
                    assert_eq!(hay, espera, "{noche} {hora} {pide:?}");
                }
            }
        }
        // El 27 de noviembre de 2026 se cierra a la una, y a las doce ya falta menos de una hora
        for minuto in 0..24 * 60 {
            assert!(
                !con_ella(1_795_755_600_000 + minuto * MINUTO_MS),
                "{minuto}"
            );
        }
    }

    /// Suena la campana a las 13:30 UTC, el minuto 810. El caso que debe fallar: que la última media hora siga cerrada aunque se
    /// pida entrar hasta el final, o que se entre mientras se negocia.
    #[test]
    fn repartiendo_por_riesgo_se_entra_hasta_los_minutos_que_se_digan() {
        let (d, notas) = (sueltos(), puntos(&[9.0; N]));
        for (antes, minuto, entra) in [
            (30, 779, true),
            (30, 780, false),
            (0, 809, true),
            (0, 810, false),
            (0, 1_199, false),
            (0, 1_200, true),
        ] {
            let r = Reparto { antes, ..REPARTO };
            let ahora = T + (minuto - 120) * MINUTO_MS;
            let (nada, si, no) = ([0.0; N], [true; N], [false; N]);
            let (q, _) = (d.pesos_por_riesgo(&notas, ahora, &nada, &si, &no, &r)).unwrap();
            assert_eq!(q.iter().any(|q| q.peso != 0.0), entra, "{antes} {minuto}");
        }
    }

    /// Un contrato que negocia un millón al día. El caso que debe fallar: que la parte de lo que se negocia no se mire.
    #[test]
    fn de_lo_que_se_negocia_se_lleva_la_parte_que_se_diga() {
        let d = sueltos();
        for (suyo, dolares) in [(0.002, 2_000.0), (0.01, 10_000.0), (0.02, 20_000.0)] {
            let r = Reparto {
                cuenta: 100_000.0,
                en_uno: 1.12,
                suyo,
                ..REPARTO
            };
            let tope = d.topes(&r)[3] * 7.0 * 100_000.0;
            assert!((tope - dolares).abs() < 1e-6, "{suyo} {tope}");
        }
    }

    fn familia(signos: &[f64]) -> Reparto {
        use crate::bolsa_cerrada::Miembro;
        let grupo = signos.iter().enumerate().map(|(i, &signo)| Miembro {
            i,
            signo,
            lote: 0.0,
            minimo: ORDEN,
        });
        Reparto {
            familias: vec![grupo.collect()],
            ..REPARTO
        }
    }

    fn reparte_grupo(d: &Dia, r: &Reparto, hay: &[f64], nota: &[f64]) -> (Vec<Quiero>, Vec<usize>) {
        let mut lleva = [0.0; N];
        lleva[..hay.len()].copy_from_slice(hay);
        let mut notas = [Nota::NoSeSabe; N];
        notas[..nota.len()].copy_from_slice(&puntos(nota));
        d.pesos_por_riesgo(&notas, T, &lleva, &[true; N], &[false; N], r)
            .unwrap()
    }

    #[test]
    fn gemelos_empatados_y_el_siguiente() {
        let d = sueltos();
        let r = familia(&[1.0, 1.0]);
        let (q, orden) = reparte_grupo(&d, &r, &[], &[9.0, 9.0, 8.0]);
        assert_eq!(orden, [0, 2]);
        assert_eq!([q[0].peso, q[1].peso, q[2].peso], [SUYO, 0.0, SUYO]);
        let (sin, _) = reparte_grupo(&d, &REPARTO, &[], &[9.0, 9.0, 8.0]);
        assert!(sin[..3].iter().all(|q| q.peso.to_bits() == SUYO.to_bits()));
    }

    #[test]
    fn el_triple_usa_su_propio_tope_y_respeta_el_lote() {
        let mut d = sueltos();
        d.contratos[1].desvio = 0.02;
        let mut r = familia(&[1.0, 1.0]);
        let pide = |r: &Reparto| reparte_grupo(&d, r, &[SUYO / 2.0], &[0.0, 20.0, 8.0]);
        let (q, _) = pide(&r);
        assert!((q[1].peso - 0.15 / 7.0).abs() < 1e-12);
        r.familias[0][1].lote = 0.008;
        assert_eq!(pide(&r).0[1].peso, 0.016);
        r.familias[0][1].minimo = 0.017;
        assert_eq!(pide(&r).1, [2]);
    }

    #[test]
    fn el_inverso_que_espera_venderse_no_deja_sitio() {
        let d = sueltos();
        let r = familia(&[1.0, -1.0, 1.0]);
        let mitad = SUYO / 2.0;
        let con = |x| reparte_grupo(&d, &r, &[mitad; 2], &[0.0, x, 9.0]).0[2].peso;
        // Se quede o salga: si se llenan su venta y la entrada, la familia llevaría una vez y media su tope
        assert_eq!(con(0.0), mitad);
        assert_eq!(con(-9.0), mitad);
        for lado in [-1.0, 1.0] {
            // Comprar el directo y vender el inverso gastan el mismo lado.
            let (_, orden) = reparte_grupo(&d, &r, &[], &[10.0 * lado, 9.0 * lado, 8.0 * lado]);
            assert_eq!(orden, [0, 1]);
            assert_eq!(
                reparte_grupo(&d, &r, &[], &[10.0 * lado, -9.0 * lado]).1,
                [0]
            );
        }
    }

    #[test]
    fn la_familia_pasada_del_tope_no_crece_ni_se_liquida() {
        let d = sueltos();
        let r = familia(&[1.0; 3]);
        for lado in [-1.0, 1.0] {
            let hay = 0.65 * lado * SUYO;
            let (q, orden) = reparte_grupo(&d, &r, &[hay, hay], &[9.0 * lado; 3]);
            assert!(orden.is_empty());
            assert_eq!([q[0].peso, q[1].peso, q[2].peso], [hay, hay, 0.0]);
            assert!(q[0].gana > 0.0);
        }
    }

    #[test]
    fn el_que_no_se_opera_solo_frena_si_lleva_algo() {
        let mut d = sueltos();
        d.contratos[0].se_opera = false;
        let r = familia(&[1.0; 2]);
        let pide = |hay| reparte_grupo(&d, &r, &[hay], &[9.0, 9.0, 8.0]);
        assert_eq!(pide(0.0).1, [1, 2]);
        let (q, orden) = pide(-SUYO);
        assert!(q[0].peso.is_nan());
        assert_eq!(orden, [2]);
    }

    #[test]
    fn cada_uno_lo_suyo_y_primero_el_que_mas_promete_por_lo_que_se_mueve() {
        let mut d = sueltos();
        // El cero se mueve el doble: con más nota, promete menos por lo que se mueve, y le cabe menos
        d.contratos[0].desvio = 0.02;
        // Al uno casi no se le negocia nada: cien dólares al día por cada dólar de cuenta
        d.contratos[1].mueve = 5e3;
        let topes = d.topes(&REPARTO);
        let cerca = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} {b}");
        let saltos = d.saltos();
        assert_eq!(saltos[0].0, 0);
        cerca(saltos[0].1, 0.30);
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
            (Nota::NoSeSabe, true, 0.05, true, 10.0),
            (Nota::Noticia(-80.0, 9), true, 0.05, true, 10.0),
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
            // Lo que pide la regla vale para todos, también para lo que no se sabe cuánto vale, y si no pide nada no se
            // pone a la venta nada
            for pide in [40.0, 0.0] {
                let otro = Reparto {
                    contra: 7.0,
                    gana: pide,
                    ..REPARTO
                };
                let q = d.pesos_por_riesgo(&notas, ahora, &lleva, &[true; N], &viejos, &otro);
                for (q, (nota, viejo, hay, sigue, gana)) in q.unwrap().0.iter().zip(casos) {
                    let aguanta = matches!(nota, Nota::Puntos(x) if !viejo && x.abs() < 7.0);
                    let peso = if sigue || aguanta { hay } else { 0.0 };
                    let gana = if peso == 0.0 || pide == 0.0 {
                        0.0
                    } else {
                        pide + (gana - GANA[1]).max(0.0)
                    };
                    assert_eq!(q.peso, peso, "{nota:?} {viejo} {pide}");
                    assert!((q.gana * 1e4 - gana).abs() < 1e-9, "{nota:?} {}", q.gana);
                }
            }
        }
    }

    /// El caso que debe fallar: añadir a uno que ya no promete, o fuera de hora, o del que no se sabe nada.
    #[test]
    fn el_que_se_lleno_a_medias_se_completa_mientras_prometa_como_para_entrar() {
        let casos = [
            // Nota, lo que lleva y lo que debe llevar, en partes de lo suyo
            (Nota::Puntos(8.0), 0.3, 1.0),
            (Nota::Puntos(-8.0), -0.3, -1.0),
            (Nota::Puntos(8.0), 0.76, 0.76),
            (Nota::Puntos(5.9), 0.3, 0.3),
            (Nota::Puntos(-8.0), 0.3, 0.0),
            (Nota::NoSeSabe, 0.3, 0.3),
            (Nota::Noticia(80.0, 9), 0.3, 0.3),
        ];
        let mut notas = puntos(&[0.0; N]);
        let mut lleva = [0.0; N];
        for (i, (nota, hay, _)) in casos.into_iter().enumerate() {
            (notas[i], lleva[i]) = (nota, hay * SUYO);
        }
        let mut d = sueltos();
        let con = |d: &Dia, ahora, llega: &[bool], lleva: &[f64]| {
            // Aunque lleve más de una hora
            d.pesos_por_riesgo(&notas, ahora, lleva, llega, &[true; N], &REPARTO)
                .unwrap()
        };
        let (q, orden) = con(&d, T, &[true; N], &lleva);
        assert_eq!(orden, [0, 1]);
        for (q, (nota, hay, debe)) in q.iter().zip(casos) {
            assert!(
                (q.peso / SUYO - debe).abs() < 1e-12,
                "{nota:?} {hay}: {}",
                q.peso
            );
            // Si al final no se pide, sigue esperando a venderse
            assert_eq!(q.gana > 0.0, debe != 0.0);
        }
        // Mientras Nueva York negocia, si no llega a su orden más pequeña o si es de los grandes, se queda como está
        let queda = |(q, orden): (Vec<Quiero>, Vec<usize>)| {
            assert!(orden.is_empty() && q[0].peso == lleva[0] && q[0].gana > 0.0);
        };
        queda(con(&d, T + 14 * 60 * MINUTO_MS, &[true; N], &lleva));
        queda(con(&d, T, &[false; N], &lleva));
        d.contratos.iter_mut().for_each(|c| c.mueve = GRANDE);
        queda(con(&d, T, &[true; N], &lleva));
        d.contratos.iter_mut().for_each(|c| c.mueve = 1e6);
        // Lo que se añade gasta sitio como lo demás
        let sitio = 1.0 - 0.5 * SUYO - lleva.iter().map(|l| l.abs()).sum::<f64>();
        (lleva[10], lleva[11]) = (sitio / 2.0, -sitio / 2.0);
        let (q, orden) = con(&d, T, &[true; N], &lleva);
        let suma: f64 = q.iter().map(|q| q.peso.abs()).sum();
        assert!(orden == [0] && suma <= 1.0 + 1e-12, "{orden:?} {suma}");
    }

    /// El caso que debe fallar: contar con que las ventas pedidas compensen las compras. Si sólo se llenaran las compras, la
    /// cartera quedaba inclinada un 48 % (Codex, 26 de diciembre).
    #[test]
    fn el_freno_cuenta_cada_lado_como_si_el_otro_no_se_llenara() {
        let mut d = sueltos();
        (d.contratos.iter_mut()).for_each(|c| c.desvio = 0.004);
        // Por orden: +18, −17, … +8, −7. Cada uno pide 28 de 350
        let mut notas = puntos(&[0.0; N]);
        for (i, nota) in notas.iter_mut().take(12).enumerate() {
            let lado = if i % 2 == 0 { 1.0 } else { -1.0 };
            *nota = Nota::Puntos(lado * (18.0 - i as f64));
        }
        let (nada, si) = ([0.0; N], [true; N]);
        let q = d.pesos_por_riesgo(&notas, T, &nada, &si, &[false; N], &REPARTO);
        let (q, _) = q.unwrap();
        for lado in [1.0, -1.0] {
            let lleno: f64 = q.iter().map(|q| (q.peso * lado).max(0.0)).sum();
            assert!((0.2..=DE_GOLPE + 1e-9).contains(&lleno), "{lado}: {lleno}");
        }
    }

    /// El caso que debe fallar: vender cada vez más arriba el que sube por una noticia.
    #[test]
    fn al_que_tiene_una_noticia_no_se_le_abre_y_si_ya_se_lleva_se_queda() {
        let (d, sabe) = (sueltos(), Aprendido::lee(&escrito()).unwrap());
        let nota = |hace: usize, sube: f64| {
            let mut m = quietos(1560);
            // El tres sube en media hora, su índice no, y después se queda quieto
            for (k, p) in m[3].precio[1560 - hace..].iter_mut().enumerate() {
                *p *= (sube * ((k + 1) as f64 / 30.0).min(1.0)).exp();
            }
            let (viejos, cerca) = parte(&d, &m).unwrap();
            let notas = d.notas(&viejos, |i| cerca.get(i).cloned(), T, &sabe);
            notas.unwrap()
        };
        // Se mueve un uno por ciento en una hora: siete veces eso, sí; seis, no. Y a las seis horas y media se olvida
        for (hace, sube, hay) in [
            (30, 0.071, true),
            (30, 0.06, false),
            (200, 0.071, true),
            (389, 0.071, true),
            (440, 0.071, false),
            (440, -0.071, false),
            (100, -0.071, true),
        ] {
            let nota = nota(hace, sube)[3];
            assert_eq!(
                matches!(nota, Nota::Noticia(_, desde) if desde == usize::saturating_sub(hace, 60)),
                hay,
                "{hace} {sube}: {nota:?}"
            );
        }
        let notas = nota(30, 0.071);
        assert!(matches!(notas[3], Nota::Noticia(x, _) if x < -ENTRA));
        let (si, no) = ([true; N], [false; N]);
        let quiere = |lleva: f64| {
            let mut lleva_todo = [0.0; N];
            lleva_todo[3] = lleva;
            let q = d.pesos_por_riesgo(&notas, T, &lleva_todo, &si, &no, &REPARTO);
            q.unwrap().0[3]
        };
        assert_eq!(quiere(0.0).peso, 0.0);
        // Comprado o vendido, ni se suelta ni se completa: espera a diez puntos del medio
        for lleva in [0.05, -0.05] {
            let q = quiere(lleva);
            assert_eq!((q.peso, q.gana), (lleva, 1e-3));
        }
        // La regla de antes no lo mira
        let (p, _) = d.pesos(&notas, T, &[0.0; N], &si, 0.05).unwrap();
        assert_eq!(p[3], -0.05);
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
            // O lo que diga la regla
            let menos = Reparto {
                inclina: 0.15,
                ..REPARTO
            };
            let (nada, si, no) = ([0.0; N], [true; N], [false; N]);
            let (q, _) = (d.pesos_por_riesgo(&notas, T, &nada, &si, &no, &menos)).unwrap();
            let caben = (0.15 / SUYO).floor() * SUYO;
            assert!((q.iter().map(|q| q.peso * lado).sum::<f64>() - caben).abs() < 1e-9);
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
        let de = |x: &[f64], mitad| Media::default().con(x, mitad).vale(mitad);
        let m = de(&[1.0, f64::NAN, 3.0], 1.0);
        assert!((m - (0.25 + 3.0) / 1.25).abs() < 1e-12, "{m}");
        let seguida = (Media::default().con(&[1.0, f64::NAN], 1.0)).con(&[3.0], 1.0);
        assert_eq!(seguida.vale(1.0), m, "en dos veces, lo mismo");
        assert!(de(&[f64::NAN; 9], 10.0).is_nan());
        assert!(de(&[1.0; 9], 10.0).is_nan(), "faltan datos");
        assert_eq!(de(&[1.0; 10], 10.0), 1.0);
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
        let x = medidas(&d, &m, T).unwrap();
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
        let x = medidas(&d, &m, T).unwrap();
        assert_eq!(x[6], Err(Nota::NoSeSabe), "sin precio tampoco");
        assert_eq!(
            x[3].unwrap()[..16],
            barato[..16],
            "a los demás les da igual"
        );
        // Con otro número de minutos no se atreve
        m[7].precio.pop();
        assert!(medidas(&d, &m, T).is_none());
    }

    #[test]
    fn sin_precio_al_cortar_la_hora_no_aporta_nada_a_los_demas() {
        let mut d = sueltos();
        d.filtro[1] = 0.5;
        let mut m = quietos(1560);
        m[1].precio.fill(f64::NAN);
        let antes = medidas(&d, &m, T).unwrap();
        m[1].precio[1500..].fill(101.0);
        m[1].precio[1559] = 102.0;
        let x = medidas(&d, &m, T).unwrap();
        assert_eq!(x[1], Err(Nota::NoSeSabe));
        assert_eq!(x[0], antes[0]);
        m[1].precio[1499] = 101.0;
        assert!(medidas(&d, &m, T).unwrap()[1].is_ok());
    }

    #[test]
    fn un_desdoble_no_es_una_subida() {
        let mut d = sueltos();
        d.filtro[1] = 0.5; // El cero sí nota los movimientos y la separación del uno.
        let mut antes = quietos(1560);
        antes[1].precio.fill(101.0);
        let igual = medidas(&d, &antes, T).unwrap()[0].unwrap();
        // Edad del último cierre que saltó, contando desde cero. El índice puede tardar.
        for (hace, indice, nota) in [
            (0, None, Nota::NoSeSabe),
            (125, Some(5), Nota::NoSeSabe),
            (159, Some(119), Nota::NoSeSabe),
            (160, Some(120), Nota::Fuera),
            (1558, Some(1459), Nota::Fuera),
        ] {
            let mut m = antes.clone();
            let junta = |x: &mut [f64], edad: usize| {
                x[1559 - edad..].iter_mut().for_each(|p| *p *= 10.0);
            };
            junta(&mut m[1].precio, hace);
            if let Some(edad) = indice {
                junta(&mut m[1].indice, edad);
            }
            let x = medidas(&d, &m, T).unwrap();
            assert_eq!(x[1], Err(nota), "{hace}");
            assert_eq!(x[0].unwrap(), igual, "a los demás les da igual");
        }
    }

    #[test]
    fn tres_por_dos_se_confirma_sin_adelantarse_ni_perder_el_cambio_de_hora() {
        let mut d = sueltos();
        d.filtro[1] = 0.5;
        let mut antes = quietos(1560);
        antes[1].precio.fill(101.0);
        let igual = medidas(&d, &antes, T).unwrap()[0].unwrap();
        for hace in [9, 10, 59, 60, 65, 69, 70, 119, 120] {
            let mut m = antes.clone();
            m[1].precio[1559 - hace..].fill(101.0 / 1.5);
            m[1].indice[1559 - hace..].fill(101.0 / 1.5);
            let x = medidas(&d, &m, T).unwrap();
            if hace == 9 {
                assert!(x[1].is_ok());
            } else {
                let nota = if hace < 120 {
                    Nota::NoSeSabe
                } else {
                    Nota::Fuera
                };
                assert_eq!(x[1], Err(nota), "{hace}");
                assert_eq!(x[0].unwrap(), igual);
            }
        }
    }

    #[test]
    fn ni_una_noticia_ni_un_salto_sin_indice_cambian_la_unidad() {
        let d = sueltos();
        let mut m = quietos(1560);
        for k in 0..=10 {
            let noticia = 1.35 - 0.0175 * k as f64;
            m[1].precio[1549 + k] *= noticia;
            m[1].indice[1549 + k] *= noticia;
            m[2].precio[1549 + k] *= 1.5;
            m[3].precio[1549 + k] *= 1.5;
            m[3].indice[1549 + k] *= 1.5;
        }
        m[3].indice[1554] = f64::NAN;
        let (viejos, cerca) = parte(&d, &m).unwrap();
        let sabe = Aprendido::lee(&escrito()).unwrap();
        let notas = d
            .notas(&viejos, |i| cerca.get(i).cloned(), T, &sabe)
            .unwrap();
        for nota in &notas[1..=3] {
            assert!(matches!(nota, Nota::Noticia(..)), "{nota:?}");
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
        let d = sueltos();
        let (viejos, cerca) = parte(&d, &m).unwrap();
        let notas = |ahora| d.notas(&viejos, |i| cerca.get(i).cloned(), ahora, &sabe);
        assert!(notas(T + MINUTO_MS).is_none(), "lo viejo es de otro minuto");
        let notas = notas(T).unwrap();
        // 0,1 y 0,2 escritos como f32, con los mismos redondeos de la nota de la base.
        assert_eq!(
            notas[3],
            Nota::Puntos(f64::from_bits(0x4039_0000_0640_0000))
        );
        assert_eq!(
            notas[4],
            Nota::Puntos(f64::from_bits(0xc039_0000_0640_0000))
        );
        let esperada = 100.0 / 60f64.sqrt() * (0.1 * 15f64.sqrt() + 0.2 * 60f64.sqrt());
        for (nota, esperada) in [(notas[3], esperada), (notas[4], -esperada)] {
            assert!(
                matches!(nota, Nota::Puntos(x) if (x - esperada).abs() < 1e-5),
                "{nota:?}"
            );
        }
    }

    /// Lo de siempre y los dos que dicen lo que vale el sitio.
    fn con_sitio(llena: Vec<u8>, sale: Vec<u8>) -> Vec<u8> {
        let mut b = escrito();
        b[5] = b'3';
        b.extend(llena);
        b.extend(sale);
        b
    }

    /// El caso que debe fallar: mirar al que se vende como si se comprara.
    #[test]
    fn el_sitio_se_mira_desde_el_lado_de_la_orden() {
        let mut m = quietos(1560);
        m[3].indice[1559] *= 1.01;
        m[4].precio[1559] *= 1.01;
        let d = sueltos();
        let (viejos, cerca) = parte(&d, &m).unwrap();
        let notas = |llena: Vec<u8>, sale: Vec<u8>| {
            let sabe = Aprendido::lee(&con_sitio(llena, sale)).unwrap();
            let cerca = |i: usize| cerca.get(i).cloned();
            d.notas(&viejos, cerca, T, &sabe).unwrap()
        };
        let mueve = 100.0 / 60f64.sqrt();
        // Lo que se separa del índice, a favor de los dos. El hueco no tiene lado. La nota, sin signo; la de cada plazo, a favor
        for (llena, sale) in [(19, 28), (11, 29), (19, 30), (17, 11)] {
            let notas = notas(arbol(llena, -0.1, 0.1), arbol(sale, -5.0, 5.0));
            let esperado = 0.1 * mueve * 15f64.sqrt() + 5.0;
            for (nota, lado) in [(notas[3], 1.0), (notas[4], -1.0)] {
                assert!(
                    matches!(nota, Nota::Sitio(x, vale) if x * lado > ENTRA && (vale - esperado).abs() < 1e-5),
                    "{llena} {sale}: {nota:?}"
                );
            }
        }
    }

    /// Las veintiocho, una a una: al vender cambian de signo las que miran hacia un lado, y las demás no.
    #[test]
    fn cada_medida_se_pone_del_lado_de_la_orden() {
        let m = inventa();
        let n = m.len();
        let d = Dia {
            series: n,
            contratos: (0..n).map(|i| contado(i, 1.0)).collect(),
            filtro: (0..n * n)
                .map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.1 })
                .collect(),
            larga: larga(),
            juntos: solos(n),
            parecidos: vec![Vec::new(); n],
        };
        // Los minutos inventados acaban a la una de la madrugada
        let ahora = T - T % DIA_MS + (m[0].precio.len() as u64 - 1440) * MINUTO_MS;
        let (x, (viejos, cerca)) = (medidas(&d, &m, ahora).unwrap(), parte(&d, &m).unwrap());
        let sin_lado = [11, 12, 13, 14, 15, 16, 17, 26];
        for j in 0..MEDIDAS {
            let datos = con_sitio(arbol(j as u8, -1.0, 1.0), arbol(28, 0.0, 0.0));
            let sabe = Aprendido::lee(&datos).unwrap();
            let notas = d.notas(&viejos, |i| cerca.get(i).cloned(), ahora, &sabe);
            let mut venden = 0;
            for (nota, x) in notas.unwrap().into_iter().zip(&x) {
                let (Nota::Sitio(puntos, vale), Ok(x)) = (nota, x) else {
                    continue;
                };
                let lado = if sin_lado.contains(&j) {
                    1.0
                } else {
                    puntos.signum()
                };
                let a_favor = if x[j] * lado > 0.0 { 1.0 } else { -1.0 };
                assert_eq!(vale.signum(), a_favor, "medida {j}: {x:?}");
                venden += usize::from(puntos < 0.0 && x[j] != 0.0);
            }
            assert!(venden > 2, "de la medida {j} no se ve ninguno que venda");
        }
    }

    /// El caso que debe fallar: darle el sitio al de más nota, aunque su orden no gane nada si se llena.
    #[test]
    fn el_sitio_es_para_la_orden_que_mas_gana_si_se_llena() {
        let d = sueltos();
        let mut notas = puntos(&[0.0; N]);
        notas[0] = Nota::Sitio(30.0, 1.0);
        notas[1] = Nota::Sitio(-7.0, 9.0);
        notas[2] = Nota::Sitio(40.0, -0.1);
        notas[3] = Nota::Sitio(8.0, 4.0);
        // Dos que se llenaron a medias: uno sigue valiendo la pena y el otro no
        notas[4] = Nota::Sitio(9.0, 2.0);
        notas[5] = Nota::Sitio(9.0, 0.0);
        let mut lleva = [0.0; N];
        lleva[4..6].fill(0.3 * SUYO);
        let q = d.pesos_por_riesgo(&notas, T, &lleva, &[true; N], &[false; N], &REPARTO);
        let (q, orden) = q.unwrap();
        assert_eq!(orden, [1, 3, 4, 0]);
        let espera = [1.0, -1.0, 0.0, 1.0, 1.0, 0.3].map(|x| x * SUYO);
        for (i, (q, espera)) in q.iter().zip(espera).enumerate() {
            assert!((q.peso - espera).abs() < 1e-12, "{i}: {q:?}");
        }
        // El que se lleva sigue esperando a venderse con lo que dice su nota
        assert!((q[5].gana - (GANA[0] * 9.0 + GANA[1]) * 1e-4).abs() < 1e-12);
        // Donde no se reparte por riesgo no cambia nada: el de más nota
        let (p, _) = (d.pesos(&notas, T, &[0.0; N], &[true; N], TOPE)).unwrap();
        assert_eq!(p[..3], [TOPE, -TOPE, TOPE]);
    }

    #[test]
    fn lo_aprendido_cortado_o_de_otra_cosa_no_vale() {
        let bien = escrito();
        for corta in [0, 7, 12, 20, bien.len() - 1] {
            assert!(Aprendido::lee(&bien[..corta]).is_none(), "{corta}");
        }
        // Con lo del sitio tiene que traer los dos, y sin decirlo, ninguno
        let mut entero = con_sitio(arbol(0, 0.0, 0.0), arbol(30, 0.0, 0.0));
        assert!(Aprendido::lee(&entero).is_some_and(|sabe| sabe.sitio.is_some()));
        assert!(Aprendido::lee(&entero[..entero.len() - 1]).is_none());
        assert!(Aprendido::lee(&con_sitio(arbol(0, 0.0, 0.0), Vec::new())).is_none());
        assert!(Aprendido::lee(&con_sitio(arbol(28, 0.0, 0.0), arbol(0, 0.0, 0.0))).is_none());
        entero[5] = b'2';
        assert!(Aprendido::lee(&entero).is_none());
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
        let x = medidas(&dia(&series).unwrap(), &inventa(), T - 60 * MINUTO_MS).unwrap();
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
            let (estudio, notas) = (trae(m * MEDIDAS), trae(m));
            // Lo que vale el sitio de cada uno, si se aprendió
            let valen = trae(m);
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
                larga: larga(),
                juntos: solos(m),
                parecidos: vec![Vec::new(); m],
            };
            let min: Vec<_> = (0..m)
                .map(|i| Minutos {
                    precio: precios[i * largo..][..largo].to_vec(),
                    indice: indices[i * largo..][..largo].to_vec(),
                    hueco: fichas[3 * i + 2],
                })
                .collect();
            let mias = medidas(&d, &min, ahora).unwrap();
            let (viejos, cerca) = parte(&d, &min).unwrap();
            let suyas = d
                .notas(&viejos, |i| cerca.get(i).cloned(), ahora, &sabe)
                .unwrap();
            let (mut peor, mut lejos, mut hay, mut sitios) = ([0f64; MEDIDAS], 0, 0, 0);
            for i in 0..m {
                let (Ok(mia), Nota::Puntos(suya) | Nota::Sitio(suya, _)) = (mias[i], suyas[i])
                else {
                    continue;
                };
                hay += 1;
                if let Nota::Sitio(_, vale) = suyas[i] {
                    sitios += 1;
                    if (vale - valen[i]).abs() > 0.05 {
                        lejos += 1;
                        println!("contrato {i}: vale {vale} y en el estudio {}", valen[i]);
                    }
                }
                for j in 0..MEDIDAS {
                    let otra = estudio[i * MEDIDAS + j];
                    peor[j] = peor[j].max((mia[j] - otra).abs() / otra.abs().max(1.0));
                }
                if (suya - notas[i]).abs() > 0.05 {
                    lejos += 1;
                    println!("contrato {i}: nota {} y el estudio {}", suya, notas[i]);
                }
            }
            println!("{ruta}: {hay} de {m}, {sitios} quieren entrar, {lejos} distintos, peor de cada medida {peor:?}");
            // Lo mejor de muchas veces: lo que tarda la cuenta, sin lo que estorbe otro programa
            let tarda = |f: &dyn Fn() -> usize| {
                let una = |_| {
                    let desde = std::time::Instant::now();
                    std::hint::black_box(f());
                    desde.elapsed()
                };
                (0..200).map(una).min().unwrap()
            };
            println!(
                "resumir lo viejo de {m}: {:?}; preguntar por todos: {:?}; sólo los árboles: {:?}",
                tarda(&|| parte(&d, &min).unwrap().1.len()),
                tarda(&|| {
                    let notas = d.notas(&viejos, |i| cerca.get(i).cloned(), ahora, &sabe);
                    notas.unwrap().len()
                }),
                tarda(&|| {
                    (mias.iter().flatten())
                        .filter(|x| sabe.notas(x, 1.0).iter().sum::<f64>() > 0.0)
                        .count()
                }),
            );
            assert!(hay * 10 >= m * 9 && lejos * 50 <= hay && peor.iter().all(|p| *p < 1e-3));
        }
    }
}
