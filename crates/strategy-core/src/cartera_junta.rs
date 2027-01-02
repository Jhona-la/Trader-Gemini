//! Cuánto llevar en cada contrato, mirándolos todos a la vez. Nadie elige la palanca: es lo que sale de sumarlos.
//!
//! Se busca la cartera que más hace crecer la cuenta en la hora que viene: lo que se espera ganar con cada contrato, menos lo
//! que cuesta cambiar, menos lo que se puede mover todo junto en contra. Dos que se mueven a la vez cuentan casi como uno, y
//! uno comprado y otro vendido se tapan. El margen que pide Binance tiene un precio, el mismo para todos: el que hace que lo
//! que se lleva quepa justo. Cuando no cabe todo, sobra primero lo que menos da por cada dólar de margen.
//!
//! Aquí sólo hay cuentas: no sabe de horas, ni de Binance, ni de dónde sale lo que se espera ganar. Lo usa
//! [`crate::bolsa_cerrada`]. Estudio: PALANCA_QUE_SALE_SOLA_20261228.md.

use std::collections::VecDeque;

const MINUTO_MS: u64 = 60_000;
/// Los minutos entre los dos precios con los que se mide lo que se mueve uno. Más cerca, el salto entre comprador y vendedor
/// parece movimiento.
const PASO: u64 = 5;
/// Lo que se movió hace tantos minutos pesa ya la tercera parte.
const MEMORIA: f64 = 30.0;
/// Lo que se mueve en una hora un contrato corriente con la bolsa cerrada, en desviaciones de siempre y al cuadrado.
const EN_CALMA: f64 = 0.09;
/// Lo más que cuenta un salto, en lo mismo: ocho desviaciones.
const SALTO: f64 = 64.0;
/// En cuántos minutos se mira si todo se mueve a la vez. Una caída lenta no se ve de cinco en cinco.
const RATOS: [u64; 4] = [5, 15, 30, 60];

/// Lo que se está moviendo cada contrato, y lo que se mueven todos a la vez. Se le van enseñando los precios, del más viejo al
/// de ahora.
#[derive(Clone, Debug)]
pub struct Movimiento {
    /// Lo que se mueve cada uno en una hora de las de siempre, en tanto por uno.
    desvio: Vec<f64>,
    /// Logaritmos de los precios de la última hora larga.
    vistos: VecDeque<(u64, Vec<f64>)>,
    varia: Vec<f64>,
}

/// Lo que se ve en un momento: [`Movimiento::varia`] y [`Movimiento::conjunto`].
#[derive(Clone, Debug, PartialEq)]
pub struct Ahora {
    pub varia: Vec<f64>,
    pub conjunto: f64,
}

impl Movimiento {
    pub fn nuevo(desvio: Vec<f64>) -> Self {
        Self {
            varia: vec![EN_CALMA; desvio.len()],
            desvio,
            vistos: VecDeque::new(),
        }
    }

    /// Los precios de ese momento, uno por contrato. Un precio que falta no cuenta, ni ahora ni cuando le toque comparar.
    pub fn apunta(&mut self, ms: u64, precios: impl Iterator<Item = f64>) {
        let antes = self.vistos.back().map(|v| v.0);
        if antes.is_some_and(|t| t >= ms) {
            return;
        }
        let ahora: Vec<_> = precios.map(f64::ln).collect();
        let mut varia = std::mem::take(&mut self.varia);
        if let (Some(antes), Some((minutos, viejos))) = (antes, self.hace(ms, PASO)) {
            let hace = ((ms - antes) as f64 / MINUTO_MS as f64).min(PASO as f64);
            let pesa = 1.0 - (-hace / MEMORIA).exp();
            let cada_uno = varia.iter_mut().zip(&self.desvio);
            for ((varia, desvio), (x, viejo)) in cada_uno.zip(ahora.iter().zip(viejos)) {
                let r = (x - viejo) / desvio;
                if r.is_finite() {
                    *varia += pesa * ((r * r * 60.0 / minutos).min(SALTO) - *varia);
                }
            }
        }
        self.varia = varia;
        self.vistos.push_back((ms, ahora));
        let sobra = |v: &(u64, Vec<f64>)| v.0 + 2 * RATOS[3] * MINUTO_MS < ms;
        while self.vistos.front().is_some_and(sobra) {
            self.vistos.pop_front();
        }
    }

    /// Lo último que se vio hace esos minutos o más, sin pasar del doble, y cuántos hace.
    fn hace(&self, ms: u64, minutos: u64) -> Option<(f64, &[f64])> {
        let tope = ms.checked_sub(minutos * MINUTO_MS)?;
        let i = self
            .vistos
            .partition_point(|v| v.0 <= tope)
            .checked_sub(1)?;
        let (t, precios) = &self.vistos[i];
        (*t + minutos * MINUTO_MS >= tope).then_some(((ms - t) as f64 / MINUTO_MS as f64, precios))
    }

    pub fn ahora(&self) -> Ahora {
        Ahora {
            varia: self.varia.clone(),
            conjunto: self.conjunto(),
        }
    }

    /// Lo que se está moviendo cada uno en una hora, en desviaciones de siempre y al cuadrado.
    pub fn varia(&self) -> &[f64] {
        &self.varia
    }

    /// Lo que se mueve la media de todos en una hora, en tanto por uno y sin signo: lo más que sale mirando cinco minutos, un
    /// cuarto de hora, media hora y una.
    pub fn conjunto(&self) -> f64 {
        let Some((ms, ahora)) = self.vistos.back() else {
            return 0.0;
        };
        (RATOS.iter())
            .filter_map(|rato| {
                let (minutos, viejos) = self.hace(*ms, *rato)?;
                let (mut n, mut suma) = (0.0, 0.0);
                for r in ahora.iter().zip(viejos).map(|(x, y)| x - y) {
                    if r.is_finite() {
                        (n, suma) = (n + 1.0, suma + r);
                    }
                }
                (n > 0.0).then(|| (suma / n).abs() * (60.0 / minutos).sqrt())
            })
            .fold(0.0, f64::max)
    }
}

/// Un contrato tal como está ahora. Lo que lleva y lo que puede llevar, en veces la cuenta. Las ganancias y los movimientos,
/// de una hora y en tanto por uno.
#[derive(Clone, Copy, Debug)]
pub struct Contrato {
    /// Lo que se espera que suba: con signo menos, que baje.
    pub gana: f64,
    /// Lo que se puede mover, arriba o abajo. De esto, una parte es a la vez que los demás.
    pub mueve: f64,
    /// Lo que se puede mover además por algo que es sólo suyo.
    pub suyo: f64,
    /// Lo que cuesta comprar un dólar, y lo que cuesta venderlo.
    pub cuesta: [f64; 2],
    /// Lo que se mueve cuando la media de todos se mueve uno.
    pub con_todos: f64,
    /// Lo más que puede llevar, a cualquier lado. Con cero no entra.
    pub tope: f64,
    /// Cuántos dólares deja llevar Binance por cada uno de margen.
    pub palanca: f64,
    /// Lo que lleva ahora, con su signo.
    pub lleva: f64,
    /// Ya no se opera: lo que lleva sale.
    pub sale: bool,
}

/// Hasta dónde se puede llegar.
#[derive(Clone, Copy, Debug)]
pub struct Limites {
    /// Cuánto pesa el riesgo contra la ganancia. Con el doble, la mitad de cartera si no hay otro límite.
    pub aversion: f64,
    /// La parte de la cuenta que puede ocupar el margen.
    pub margen: f64,
    /// Lo que puede quedar de más a un lado, en veces la cuenta, si de golpe se llenan sólo las órdenes de ese lado.
    pub inclinada: f64,
}

/// Lo que se quiere llevar.
#[derive(Clone, Debug)]
pub struct Cartera {
    /// De cada uno, en veces la cuenta y con su signo.
    pub pesos: Vec<f64>,
    /// Lo que gana la cartera por haber cambiado cada uno: por este orden se atiende si no hay sitio para todos.
    pub mejora: Vec<f64>,
    /// La parte de la cuenta que ocuparía el margen.
    pub margen: f64,
    /// Lo que se puede mover la cartera en una hora, en tanto por uno de la cuenta.
    pub riesgo: f64,
}

/// Las veces que se prueba un precio para el margen: con dieciséis queda a menos de una diezmilésima del que lo llena justo.
const PRUEBAS: usize = 16;
/// Las vueltas que se dan como mucho hasta que ninguno cambia. Lo corriente son menos de diez.
const VUELTAS: usize = 40;

/// Lo que va cambiando mientras se busca.
#[derive(Clone)]
struct Van {
    cartera: Cartera,
    /// Lo que añade al riesgo un dólar más de cada uno.
    aprieta: Vec<f64>,
    /// Lo que inclinarían las compras y las ventas que faltan: en dólares y según lo que se mueve cada uno.
    ordenes: [[f64; 2]; 2],
}

impl Contrato {
    /// Lo que se mueve en total, al cuadrado.
    fn varia(&self) -> f64 {
        self.mueve * self.mueve + self.suyo * self.suyo
    }

    fn cuentas(&self) -> [f64; 2] {
        [1.0, self.con_todos]
    }

    /// Lo que cuesta cambiar en `x` lo que se lleva: comprar si es más, vender si es menos.
    fn cambiar(&self, x: f64) -> f64 {
        let [compra, vende] = lados(x);
        self.cuesta[0] * compra + self.cuesta[1] * vende
    }

    /// Lo que se manda ahora para acabar llevando `x`: el que se da la vuelta, primero sale.
    fn orden(&self, x: f64) -> f64 {
        if x * self.lleva < 0.0 {
            -self.lleva
        } else {
            x - self.lleva
        }
    }

    fn sirve(&self) -> bool {
        let bien = [
            self.gana,
            self.mueve,
            self.suyo,
            self.cuesta[0],
            self.cuesta[1],
            self.con_todos,
        ];
        // Si comprar y vender lo mismo dejara dinero, cuanto más se cambiara, mejor
        let cobra = self.cuesta[0] + self.cuesta[1] < 0.0;
        bien.iter().all(|x| x.is_finite()) && !cobra && self.varia() > 0.0 && self.palanca >= 1.0
    }
}

/// Las compras y las ventas de una orden, por separado.
fn lados(x: f64) -> [f64; 2] {
    [x.max(0.0), (-x).max(0.0)]
}

/// Lo que conviene llevar. `juntos`, cuánto se mueven a la vez, de −1 a 1, por filas y con unos en la diagonal.
/// `None` si las medidas no casan o algún límite no lo es.
pub fn reparte(contratos: &[Contrato], juntos: &[f32], limites: &Limites) -> Option<Cartera> {
    let n = contratos.len();
    let bien = juntos.len() == n * n
        && limites.aversion > 0.0
        && limites.margen > 0.0
        && limites.inclinada >= 0.0
        && [limites.aversion, limites.margen, limites.inclinada]
            .iter()
            .all(|x| x.is_finite())
        && contratos.iter().all(|c| c.lleva.is_finite());
    if n == 0 || !bien {
        return None;
    }
    // Los datos rotos no entran: lo que se lleve de uno así, sale
    let contratos: Vec<_> = (contratos.iter())
        .map(|c| match c.sirve() && c.tope.is_finite() {
            true => *c,
            false => Contrato {
                gana: 0.0,
                mueve: 0.0,
                suyo: 1.0,
                cuesta: [0.0; 2],
                con_todos: 0.0,
                tope: 0.0,
                palanca: c.palanca.max(1.0),
                sale: true,
                ..*c
            },
        })
        .collect();
    let busca = Busca {
        contratos: &contratos,
        juntos,
        limites,
    };
    let empieza = busca.empieza();
    let mut mejor = busca.vuelta(empieza.clone(), 0.0);
    if mejor.cartera.margen > limites.margen {
        // El margen pasa a tener precio. Primero se busca uno con el que quepa, y después el más bajo
        let da = |c: &Contrato| c.gana.abs() * c.palanca;
        let mut caro = contratos.iter().map(da).sum::<f64>() / n as f64 + 1e-9;
        let mut barato = 0.0;
        for _ in 0..PRUEBAS {
            mejor = busca.vuelta(empieza.clone(), caro);
            if mejor.cartera.margen <= limites.margen {
                break;
            }
            (barato, caro) = (caro, 2.0 * caro);
        }
        for _ in 0..PRUEBAS {
            let medio = (barato + caro) / 2.0;
            let otra = busca.vuelta(empieza.clone(), medio);
            if otra.cartera.margen <= limites.margen {
                (caro, mejor) = (medio, otra);
            } else {
                barato = medio;
            }
        }
    }
    let Van {
        mut cartera,
        aprieta,
        ..
    } = mejor;
    let varia: f64 = cartera.pesos.iter().zip(&aprieta).map(|(w, a)| w * a).sum();
    cartera.riesgo = varia.max(0.0).sqrt();
    Some(cartera)
}

struct Busca<'a> {
    contratos: &'a [Contrato],
    juntos: &'a [f32],
    limites: &'a Limites,
}

impl Busca<'_> {
    /// Lo que se lleva, sin pasar de lo que puede llevar cada uno.
    fn empieza(&self) -> Van {
        let n = self.contratos.len();
        let mut van = Van {
            cartera: Cartera {
                pesos: vec![0.0; n],
                mejora: vec![0.0; n],
                margen: 0.0,
                riesgo: 0.0,
            },
            aprieta: vec![0.0; n],
            ordenes: [[0.0; 2]; 2],
        };
        for (i, c) in self.contratos.iter().enumerate() {
            let cabe = if c.sale { 0.0 } else { c.tope.max(0.0) };
            for (o, x) in van.ordenes.iter_mut().zip(c.cuentas()) {
                let [compra, vende] = lados(c.orden(0.0) * x);
                *o = [o[0] + compra, o[1] + vende];
            }
            self.cambia(&mut van, i, c.lleva.clamp(-cabe, cabe));
        }
        van
    }

    /// Pone `x` en el contrato `i`, y todo lo demás al día.
    fn cambia(&self, van: &mut Van, i: usize, x: f64) {
        let c = &self.contratos[i];
        let antes = std::mem::replace(&mut van.cartera.pesos[i], x);
        if x == antes {
            return;
        }
        van.cartera.margen += (x.abs() - antes.abs()) / c.palanca;
        for (o, cuenta) in van.ordenes.iter_mut().zip(c.cuentas()) {
            let (ahora, antes) = (lados(c.orden(x) * cuenta), lados(c.orden(antes) * cuenta));
            *o = [o[0] + ahora[0] - antes[0], o[1] + ahora[1] - antes[1]];
        }
        let n = self.contratos.len();
        let cambia = (x - antes) * c.mueve;
        let fila = &self.juntos[i * n..][..n];
        for ((a, otro), junto) in van.aprieta.iter_mut().zip(self.contratos).zip(fila) {
            *a += cambia * otro.mueve * f64::from(*junto);
        }
        van.aprieta[i] += (x - antes) * c.suyo * c.suyo;
    }

    /// Entre qué y qué puede quedar el contrato `i` sin que las órdenes de un lado inclinen demasiado la cartera. Reducir se
    /// puede siempre.
    fn cabe(&self, van: &Van, va: &[f64; 2], i: usize) -> [f64; 2] {
        let c = &self.contratos[i];
        let tope = c.tope.max(0.0);
        let (mut bajo, mut alto) = (-tope, tope);
        for ((o, va), x) in van.ordenes.iter().zip(va).zip(c.cuentas()) {
            if x == 0.0 {
                continue;
            }
            let suya = lados(c.orden(van.cartera.pesos[i]) * x);
            let sube = (self.limites.inclinada - va - (o[0] - suya[0])).max(0.0);
            let baja = (self.limites.inclinada + va - (o[1] - suya[1])).max(0.0);
            let [mas, menos] = if x > 0.0 { [sube, baja] } else { [baja, sube] };
            let mut entre = [c.lleva - menos / x.abs(), c.lleva + mas / x.abs()];
            if c.lleva > 0.0 {
                entre[0] = entre[0].min(0.0);
            } else if c.lleva < 0.0 {
                entre[1] = entre[1].max(0.0);
            }
            (bajo, alto) = (bajo.max(entre[0]), alto.min(entre[1]));
        }
        [bajo, alto]
    }

    /// Los que salen se deciden a la vez que los que entran, y también inclinan. Si entre todos se pasan, lo que menos mejora la
    /// cartera de lo que iba a entrar espera.
    fn recorta(&self, van: &mut Van) {
        let mejora = van.cartera.mejora.clone();
        let mut orden: Vec<_> = (0..mejora.len()).collect();
        orden.sort_by(|a, b| mejora[*a].total_cmp(&mejora[*b]));
        let va = self.va();
        for (cual, lado) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            for &i in &orden {
                let inclinaria = van.ordenes[cual][lado] + [va[cual], -va[cual]][lado];
                let sobra = inclinaria - self.limites.inclinada;
                if sobra <= 0.0 {
                    break;
                }
                let c = &self.contratos[i];
                let x = van.cartera.pesos[i];
                let suya = lados(c.orden(x) * c.cuentas()[cual])[lado];
                if suya > 0.0 && (x - c.lleva) * c.lleva >= 0.0 {
                    let queda = 1.0 - (sobra / suya).min(1.0);
                    self.cambia(van, i, c.lleva + queda * (x - c.lleva));
                }
            }
        }
    }

    /// Lo que va inclinada la cartera que se lleva: en dólares y según lo que se mueve cada uno.
    fn va(&self) -> [f64; 2] {
        [0, 1].map(|cual| {
            (self.contratos.iter())
                .map(|c| c.lleva * c.cuentas()[cual])
                .sum()
        })
    }

    /// Lo que se espera que gane la cartera en una hora, quitado lo que cuesta cambiar, el riesgo y el margen que ocupa.
    fn vale(&self, van: &Van, precio: f64) -> f64 {
        let suyos = (van.cartera.pesos.iter()).zip(&van.aprieta);
        (self.contratos.iter().zip(suyos))
            .map(|(c, (w, aprieta))| {
                let desde = c.lleva.clamp(-c.tope.max(0.0), c.tope.max(0.0));
                let riesgo = 0.5 * self.limites.aversion * w * aprieta;
                c.gana * w - c.cambiar(w - desde) - precio / c.palanca * w.abs() - riesgo
            })
            .sum()
    }

    /// Cada contrato se lleva a lo que más conviene con los demás quietos, y se repite hasta que ninguno cambia. Una vuelta sola
    /// dejaba sin coger la décima parte, y si no había sitio para todos se lo quedaba el primero de la lista: ahora elige primero
    /// el que más da por cada dólar que inclina. Si al final de una vuelta no cabe todo, cede lo que menos mejora; y de todas las
    /// vueltas se queda la mejor, que con poco sitio y posiciones por cerrar no siempre es la última. `precio`, lo que cuesta en una
    /// hora ocupar el margen de toda la cuenta.
    fn vuelta(&self, mut van: Van, precio: f64) -> Van {
        let va = self.va();
        let aversion = self.limites.aversion;
        // Lo que aprieta un dólar de cada uno por culpa de los demás
        let otros =
            |van: &Van, i: usize, c: &Contrato| van.aprieta[i] - c.varia() * van.cartera.pesos[i];
        let da = |(i, c): (usize, &Contrato)| {
            let gana = c.gana - aversion * otros(&van, i, c);
            let cuesta = c.cuesta[usize::from(gana < 0.0)] + precio / c.palanca;
            let inclina = c.cuentas().into_iter().map(f64::abs).fold(1e-9, f64::max);
            (i, (gana.abs() - cuesta) / inclina)
        };
        let suyos = self.contratos.iter().enumerate();
        let mut orden: Vec<_> = suyos.filter(|(_, c)| !c.sale).map(da).collect();
        orden.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut mejor_vuelta = (f64::NEG_INFINITY, van.clone());
        for _ in 0..VUELTAS {
            let mut movido = 0.0f64;
            for &(i, _) in &orden {
                let c = &self.contratos[i];
                let (varia, otros) = (c.varia(), otros(&van, i, c));
                let ocupa = precio / c.palanca;
                let desde = c.lleva.clamp(-c.tope.max(0.0), c.tope.max(0.0));
                let vale = |x: f64| {
                    c.gana * x
                        - c.cambiar(x - desde)
                        - ocupa * x.abs()
                        - aversion * (otros * x + 0.5 * varia * x * x)
                };
                let [bajo, alto] = self.cabe(&van, &va, i);
                // Lo que se gana sube y luego baja, con un pico en no llevar nada y otro en no cambiar. El mejor sitio es uno
                // de esos dos, o donde se iguala en cada tramo
                let mut mejor = (desde.clamp(bajo, alto), 0.0);
                mejor.1 = vale(mejor.0);
                let mut prueba = |x: f64| {
                    let x = x.clamp(bajo, alto);
                    let y = vale(x);
                    if y > mejor.1 {
                        mejor = (x, y);
                    }
                };
                prueba(0.0);
                for lado in [1.0, -1.0] {
                    for (cambia, cuesta) in [1.0, -1.0].into_iter().zip(c.cuesta) {
                        let x = (c.gana - cuesta * cambia - ocupa * lado - aversion * otros)
                            / (aversion * varia);
                        if x * lado > 0.0 && (x - desde) * cambia >= 0.0 {
                            prueba(x);
                        }
                    }
                }
                van.cartera.mejora[i] = mejor.1 - vale(desde);
                movido = movido.max((mejor.0 - van.cartera.pesos[i]).abs());
                self.cambia(&mut van, i, mejor.0);
            }
            self.recorta(&mut van);
            let vale = self.vale(&van, precio);
            if vale > mejor_vuelta.0 {
                mejor_vuelta = (vale, van.clone());
            }
            if movido < 1e-6 {
                break;
            }
        }
        mejor_vuelta.1
    }
}

/// Lo que hay que soltar ahora mismo, cruzando el libro, si todo se está moviendo a la vez y lo que se lleva inclinado puede
/// quitar en una hora más de `quita` de la cuenta. `conjunto`, lo que se mueve la media de todos en una hora, sin signo. En
/// veces la cuenta y con el signo de lo que se lleva. Se suelta hasta la mitad de ese límite, empezando por lo que menos se
/// espera que gane por cada dólar inclinado.
///
/// Esperar no sirve: cuando todo cae, lo que se quiere vender no se llena, y lo que se quiere comprar, sí.
pub fn suelta(contratos: &[Contrato], conjunto: f64, quita: f64) -> Vec<f64> {
    let mut sale = vec![0.0; contratos.len()];
    let inclina = |c: &Contrato| c.lleva * c.con_todos;
    let va: f64 = (contratos.iter().map(inclina))
        .filter(|x| x.is_finite())
        .sum();
    if !(va.abs() * conjunto > quita && quita > 0.0 && conjunto.is_finite()) {
        return sale;
    }
    let mut sobra = va.abs() - 0.5 * quita / conjunto;
    let mut cuales: Vec<_> = (contratos.iter().enumerate())
        .filter(|(_, c)| inclina(c) * va > 0.0)
        .map(|(i, c)| (i, c.gana * c.lleva.signum() / c.con_todos.abs()))
        .collect();
    cuales.sort_by(|a, b| a.1.total_cmp(&b.1));
    for (i, _) in cuales {
        let suya = inclina(&contratos[i]).abs();
        let parte = (sobra / suya).min(1.0);
        sale[i] = parte * contratos[i].lleva;
        sobra -= parte * suya;
        if sobra <= 0.0 {
            break;
        }
    }
    sale
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const UNO: Contrato = Contrato {
        gana: 0.0,
        mueve: 0.004,
        suyo: 0.0,
        cuesta: [1e-4; 2],
        con_todos: 1.0,
        tope: 100.0,
        palanca: 20.0,
        lleva: 0.0,
        sale: false,
    };
    const HOLGADO: Limites = Limites {
        aversion: 20.0,
        margen: 1e3,
        inclinada: 1e3,
    };

    fn gana(gana: f64) -> Contrato {
        Contrato { gana, ..UNO }
    }

    /// Todos se mueven igual de juntos.
    fn juntos(n: usize, cuanto: f32) -> Vec<f32> {
        (0..n * n)
            .map(|k| if k.is_multiple_of(n + 1) { 1.0 } else { cuanto })
            .collect()
    }

    /// Hasta que no cambia: cada vuelta empieza en lo que dejó la anterior, ya llevado.
    fn asienta(todos: &mut [Contrato], juntos: &[f32], limites: &Limites) -> Cartera {
        let mut c = reparte(todos, juntos, limites).unwrap();
        for _ in 0..200 {
            (todos.iter_mut().zip(&c.pesos)).for_each(|(t, w)| t.lleva = *w);
            c = reparte(todos, juntos, limites).unwrap();
        }
        c
    }

    #[test]
    fn uno_solo_es_la_cuenta_de_siempre() {
        for x in [0.001, -0.001] {
            let c = reparte(&[gana(x)], &[1.0], &HOLGADO).unwrap();
            // Ganancia menos coste, entre la aversión por lo que se mueve al cuadrado
            let espera = x.signum() * (0.001 - 1e-4) / (20.0 * 0.004 * 0.004);
            assert!((c.pesos[0] - espera).abs() < 1e-9, "{}", c.pesos[0]);
            assert!((c.margen - espera.abs() / 20.0).abs() < 1e-12);
            assert!((c.riesgo - espera.abs() * 0.004).abs() < 1e-12);
            assert!(c.mejora[0] > 0.0);
        }
        // Si no da ni para pagar el cambio, no se entra
        let c = reparte(&[gana(0.9e-4)], &[1.0], &HOLGADO).unwrap();
        assert_eq!((c.pesos[0], c.mejora[0]), (0.0, 0.0));
    }

    #[test]
    fn por_poco_no_se_cambia() {
        let espera = 0.001 / (20.0 * 0.004 * 0.004);
        // Entre lo que se compraría de más y lo que se vendería de más hay un hueco: dentro, se queda como está
        for (lleva, quieto) in [(espera, true), (0.95 * espera, true), (0.5 * espera, false)] {
            let c = reparte(
                &[Contrato {
                    lleva,
                    ..gana(0.001)
                }],
                &[1.0],
                &HOLGADO,
            );
            assert_eq!(c.unwrap().pesos[0] == lleva, quieto, "{lleva}");
        }
    }

    /// Se llena la orden que el precio viene a buscar: comprar lo que se espera que suba cuesta más que venderlo.
    #[test]
    fn comprar_y_vender_pueden_no_costar_lo_mismo() {
        let entre = 20.0 * 0.004 * 0.004;
        let caro = Contrato {
            cuesta: [6e-4, 1e-5],
            ..gana(0.001)
        };
        let lleva = |c: Contrato, lleva| {
            let c = Contrato { lleva, ..c };
            reparte(&[c], &[1.0], &HOLGADO).unwrap().pesos[0]
        };
        let espera = [(0.001 - 6e-4) / entre, (0.001 + 1e-5) / entre];
        assert!((lleva(caro, 0.0) - espera[0]).abs() < 1e-9);
        // Lo que ya se lleva se queda hasta que sobra lo que cuesta venderlo, que es casi nada
        assert_eq!(lleva(caro, 0.9 * espera[1]), 0.9 * espera[1]);
        assert!((lleva(caro, 2.0 * espera[1]) - espera[1]).abs() < 1e-9);
        // Con la señal del otro lado, lo caro es comprar: sale entero y vende sin pensarlo
        let baja = Contrato {
            gana: -0.001,
            ..caro
        };
        assert!((lleva(baja, 0.0) + (0.001 - 1e-5) / entre).abs() < 1e-9);
        // Que comprar y vender lo mismo deje dinero es un dato roto
        let cobra = Contrato {
            cuesta: [-2e-4, 1e-4],
            ..gana(0.001)
        };
        assert_eq!(lleva(cobra, 0.0), 0.0);
    }

    #[test]
    fn dos_que_se_mueven_igual_cuentan_como_uno() {
        let uno = reparte(&[gana(0.001)], &[1.0], &HOLGADO).unwrap().pesos[0];
        let suma = |cuanto: f32| {
            let mut dos = [gana(0.001), gana(0.001)];
            let c = asienta(&mut dos, &juntos(2, cuanto), &HOLGADO);
            c.pesos.iter().sum::<f64>()
        };
        assert!((suma(1.0) - uno).abs() < 0.1 * uno, "{} {uno}", suma(1.0));
        assert!(
            (suma(0.0) - 2.0 * uno).abs() < 0.1 * uno,
            "{} {uno}",
            suma(0.0)
        );
    }

    /// El caso que debe fallar: quedarse a medias, y que lo de la siguiente decisión, con todo igual, sea otra cosa.
    #[test]
    fn de_una_vez_llega_a_donde_llegaria_en_doscientas() {
        let notas = [0.0011, -0.0008, 0.0005, 0.0014, -0.0003, 0.0007];
        for limites in [
            HOLGADO,
            Limites {
                aversion: 6.0,
                margen: 0.8,
                inclinada: 1e3,
            },
        ] {
            let gratis = notas.map(|x| Contrato {
                cuesta: [0.0; 2],
                ..gana(x)
            });
            let junto = juntos(notas.len(), 0.6);
            let una = reparte(&gratis, &junto, &limites).unwrap().pesos;
            let muchas = asienta(&mut gratis.clone(), &junto, &limites).pesos;
            for (a, b) in una.iter().zip(&muchas) {
                assert!((a - b).abs() < 0.01 * (1.0 + b.abs()), "{una:?} {muchas:?}");
            }
        }
    }

    /// El caso que debe fallar: el sitio se lo queda el primero de la lista y no el que más da.
    #[test]
    fn si_no_hay_sitio_para_todos_entra_el_que_mas_da_este_donde_este() {
        let limites = Limites {
            aversion: 5.0,
            margen: 1e3,
            inclinada: 1.0,
        };
        let mut todos = vec![gana(0.0006); 8];
        todos.push(gana(0.003));
        let junto = juntos(todos.len(), 0.0);
        let ultimo = reparte(&todos, &junto, &limites).unwrap().pesos;
        assert!(ultimo[8] > 0.99, "{ultimo:?}");
        todos.swap(0, 8);
        let primero = reparte(&todos, &junto, &limites).unwrap().pesos;
        assert!((primero[0] - ultimo[8]).abs() < 1e-9, "{primero:?}");
        let suma = |w: &[f64]| w.iter().sum::<f64>();
        assert!(suma(&primero) <= 1.0 + 1e-9 && suma(&ultimo) <= 1.0 + 1e-9);
    }

    /// El caso que debe fallar: al cerrar uno, en la segunda vuelta cedía el sitio el que más da, que es el primero que se mira.
    #[test]
    fn si_al_cerrar_uno_falta_sitio_cede_el_que_menos_da() {
        let limites = Limites {
            aversion: 5.0,
            margen: 1e3,
            inclinada: 0.6,
        };
        let medio = |gana, lleva| Contrato {
            gana,
            lleva,
            tope: 0.5,
            ..UNO
        };
        // Hay sitio para comprar 1: lo que se lleva vendido, 0,4, se cierra seguro
        let todos = [medio(0.003, 0.0), medio(0.0015, 0.0), medio(0.0003, -0.4)];
        let w = reparte(&todos, &juntos(3, 0.0), &limites).unwrap().pesos;
        assert!((w[0] - 0.5).abs() < 1e-9 && w[2] >= 0.0, "{w:?}");
        assert!((w[1] - 0.1).abs() < 1e-9, "{w:?}");
    }

    /// El caso que debe fallar: con casi todo por cerrar y poco sitio, la última vuelta soltaba el que tapaba a los demás.
    #[test]
    fn de_todas_las_vueltas_se_queda_la_mejor() {
        let limites = Limites {
            aversion: 5.0,
            margen: 1e3,
            inclinada: 1.0,
        };
        let suyos = [
            (-0.002, 0.0),
            (0.0025, -0.3),
            (0.0, 0.3),
            (0.0005, -0.4),
            (0.001, -0.2),
        ];
        let todos = suyos.map(|(gana, lleva)| Contrato {
            gana,
            lleva,
            tope: 0.5,
            ..UNO
        });
        let junto = juntos(todos.len(), 0.9);
        let w = reparte(&todos, &junto, &limites).unwrap().pesos;
        assert!(w[0] < -0.3 && w[2] > 0.2, "{w:?}");
    }

    #[test]
    fn uno_comprado_y_otro_vendido_se_tapan() {
        let uno = reparte(&[gana(0.001)], &[1.0], &HOLGADO).unwrap().pesos[0];
        let mut dos = [gana(0.001), gana(-0.001)];
        let c = asienta(&mut dos, &juntos(2, 0.8), &HOLGADO);
        assert!(
            c.pesos[0] > 3.0 * uno && c.pesos[1] < -3.0 * uno,
            "{:?}",
            c.pesos
        );
    }

    #[test]
    fn el_margen_se_llena_justo_y_sobra_lo_que_menos_da() {
        let limites = Limites {
            aversion: 2.0,
            margen: 0.7,
            ..HOLGADO
        };
        // El último gana lo mismo que el primero, pero Binance deja llevar la cuarta parte por cada dólar de margen
        let mut todos = [
            gana(0.001),
            gana(0.0005),
            gana(0.0002),
            Contrato {
                palanca: 5.0,
                ..gana(0.001)
            },
        ];
        todos.iter_mut().for_each(|c| c.tope = 9.0);
        let c = reparte(&todos, &juntos(4, 0.0), &limites).unwrap();
        assert!(c.margen <= 0.7 && c.margen > 0.68, "{}", c.margen);
        // Primero el que más da, hasta su tope, y con lo que queda, el segundo
        assert_eq!([c.pesos[0], c.pesos[2], c.pesos[3]], [9.0, 0.0, 0.0]);
        assert!((c.pesos[1] - 5.0).abs() < 0.4, "{:?}", c.pesos);
    }

    #[test]
    fn si_se_llenan_solo_las_compras_no_se_inclina_mas() {
        let limites = Limites {
            inclinada: 2.0,
            ..HOLGADO
        };
        // Cuatro que comprar y cuatro que vender: iguales, y aun así un lado se puede llenar antes que el otro
        let todos: Vec<_> = (0..8)
            .map(|i| Contrato {
                tope: 1.0,
                con_todos: if i % 4 == 0 { 1.5 } else { 0.8 },
                ..gana(if i < 4 { 0.001 } else { -0.001 })
            })
            .collect();
        let c = reparte(&todos, &juntos(8, 0.3), &limites).unwrap();
        for cuenta in 0..2 {
            for lado in [1.0, -1.0] {
                let va: f64 = (todos.iter().zip(&c.pesos))
                    .map(|(t, w)| (w * lado * t.cuentas()[cuenta]).max(0.0))
                    .sum();
                assert!(va <= 2.0 + 1e-9 && va > 1.5, "{cuenta} {lado}: {va}");
            }
        }
    }

    #[test]
    fn salir_se_puede_siempre() {
        let limites = Limites {
            inclinada: 0.5,
            ..HOLGADO
        };
        // Ya va inclinada muy por encima de lo que se admite, y el que sale la inclina más
        let todos = [
            Contrato {
                lleva: -3.0,
                ..gana(0.002)
            },
            Contrato {
                lleva: -2.0,
                ..gana(-0.002)
            },
            Contrato {
                lleva: 1.0,
                ..gana(-0.002)
            },
            Contrato {
                lleva: 1.0,
                sale: true,
                ..gana(0.002)
            },
        ];
        let c = reparte(&todos, &juntos(4, 0.0), &limites).unwrap();
        // El que está vendido y se espera que suba, sale, y no se da la vuelta hasta que haya sitio
        assert!(c.pesos[0] >= 0.0, "{:?}", c.pesos);
        assert_eq!(c.pesos[1], -2.0, "no cabe vender más");
        assert_eq!((c.pesos[2], c.pesos[3]), (0.0, 0.0));
    }

    #[test]
    fn el_que_pasa_de_su_tope_baja_hasta_el() {
        let c = Contrato {
            lleva: 4.0,
            tope: 1.5,
            ..gana(0.01)
        };
        let limites = Limites {
            inclinada: 0.0,
            ..HOLGADO
        };
        for l in [&HOLGADO, &limites] {
            assert_eq!(reparte(&[c], &[1.0], l).unwrap().pesos[0], 1.5);
        }
    }

    #[test]
    fn con_un_dato_roto_sale_ese_y_los_demas_siguen() {
        let sano = reparte(&[gana(0.001)], &[1.0], &HOLGADO).unwrap().pesos[0];
        for rompe in [
            |c: &mut Contrato| c.gana = f64::NAN,
            |c: &mut Contrato| c.mueve = f64::INFINITY,
            |c: &mut Contrato| c.mueve = 0.0,
            |c: &mut Contrato| c.con_todos = f64::NAN,
            |c: &mut Contrato| c.palanca = 0.0,
            |c: &mut Contrato| c.tope = f64::NAN,
        ] {
            let mut roto = Contrato {
                lleva: 1.0,
                ..gana(0.001)
            };
            rompe(&mut roto);
            let c = reparte(&[roto, gana(0.001)], &juntos(2, 0.0), &HOLGADO).unwrap();
            assert_eq!(c.pesos[0], 0.0);
            assert!((c.pesos[1] - sano).abs() < 1e-9, "{:?}", c.pesos);
        }
        // Y si no casan las medidas, no se decide nada
        assert!(reparte(&[UNO], &[], &HOLGADO).is_none());
        assert!(reparte(&[], &[], &HOLGADO).is_none());
        let nada = Limites {
            aversion: 0.0,
            ..HOLGADO
        };
        assert!(reparte(&[UNO], &[1.0], &nada).is_none());
    }

    #[test]
    fn nunca_se_pasa_de_ningun_limite() {
        // Doscientas carteras al azar, cada una desde lo que dejó la anterior
        let mut x = 88_172_645_463_325_252u64;
        let mut azar = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 40;
        let limites = Limites {
            aversion: 12.0,
            margen: 0.7,
            inclinada: 3.0,
        };
        let mut todos: Vec<_> = (0..n)
            .map(|_| Contrato {
                con_todos: 2.0 * azar() - 0.2,
                tope: 0.3 + azar(),
                palanca: [5.0, 10.0, 20.0, 50.0][(4.0 * azar()) as usize],
                ..UNO
            })
            .collect();
        let j = juntos(n, 0.3);
        for vez in 0..200 {
            for c in &mut todos {
                c.gana = 0.003 * (azar() - 0.5);
                c.mueve = 0.001 + 0.006 * azar();
                c.sale = azar() < 0.02;
            }
            let c = reparte(&todos, &j, &limites).unwrap();
            assert!(c.margen <= 0.7 + 1e-9, "{vez}: {}", c.margen);
            let ocupa: f64 = (todos.iter().zip(&c.pesos))
                .map(|(t, w)| w.abs() / t.palanca)
                .sum();
            assert!((ocupa - c.margen).abs() < 1e-9, "{vez}");
            for cuenta in 0..2 {
                let va: f64 = todos.iter().map(|t| t.lleva * t.cuentas()[cuenta]).sum();
                for lado in [1.0, -1.0] {
                    // Lo que ya iba, y las órdenes de ese lado que añaden: las que salen se cuentan, y no se frenan
                    let suma = |solo_entran: bool| -> f64 {
                        (todos.iter().zip(&c.pesos))
                            .filter(|(t, w)| !solo_entran || (**w - t.lleva) * t.lleva >= 0.0)
                            .map(|(t, w)| (t.orden(*w) * lado * t.cuentas()[cuenta]).max(0.0))
                            .sum()
                    };
                    let cabe = va * lado + suma(false) <= 3.0 + 1e-9;
                    assert!(cabe || suma(true) < 1e-9, "{vez} {cuenta} {lado}");
                }
            }
            for (t, w) in todos.iter_mut().zip(&c.pesos) {
                assert!(w.abs() <= t.tope + 1e-12 && (!t.sale || *w == 0.0));
                // Se llenan unas sí y otras no
                if azar() < 0.6 {
                    t.lleva += t.orden(*w);
                }
            }
        }
    }

    /// Precios cada quince segundos: tantos contratos, y lo que vale cada uno en cada paso.
    fn mira(n: usize, pasos: u64, vale: impl Fn(usize, u64) -> f64) -> Movimiento {
        let mut m = Movimiento::nuevo(vec![0.01; n]);
        for k in 0..pasos {
            m.apunta(1_000_000 + 15_000 * k, (0..n).map(|i| vale(i, k)));
        }
        m
    }

    #[test]
    fn se_nota_el_que_se_mueve_y_no_los_demas() {
        // El primero sube y baja medio por ciento cada diez minutos. El segundo está quieto
        let m = mira(2, 720, |i, k| match i {
            0 => 100.0 * (1.0 + 0.005 * f64::from(u8::from(k / 20 % 2 == 1))),
            _ => 50.0,
        });
        // De cinco en cinco minutos cambia siempre medio por ciento: media desviación, doce veces en una hora
        assert!((m.varia()[0] - 0.25 * 12.0).abs() < 0.2, "{:?}", m.varia());
        assert!(m.varia()[1] < 0.001, "{:?}", m.varia());
        // Recién arrancado, lo de un contrato corriente
        assert_eq!(mira(2, 20, |_, _| 1.0).varia(), [EN_CALMA; 2]);
        // Un salto enorme no pesa más de lo que cuenta un salto
        let salta = mira(1, 720, |_, k| if k < 700 { 1.0 } else { 9.0 });
        assert!(salta.varia()[0] < SALTO, "{:?}", salta.varia());
    }

    #[test]
    fn una_caida_lenta_se_ve() {
        // Todos caen un diez por ciento en dos horas, en línea recta: en una hora, un cinco
        let m = mira(7, 480, |i, k| {
            10.0 * (1.0 + i as f64) * (0.9f64.ln() * k as f64 / 480.0).exp()
        });
        let espera = -0.9f64.ln() / 2.0;
        assert!((m.conjunto() - espera).abs() < 1e-9, "{}", m.conjunto());
        // De cinco en cinco parece la tercera parte
        let cinco = mira(7, 21, |_, k| (0.9f64.ln() * k as f64 / 480.0).exp());
        assert!((cinco.conjunto() - espera / 12f64.sqrt()).abs() < 1e-9);
        // Unos arriba y otros abajo no es todo a la vez
        let m = mira(8, 480, |i, k| {
            (0.05 * if i % 2 == 0 { 1.0 } else { -1.0 } * k as f64 / 480.0).exp()
        });
        assert!(m.conjunto() < 1e-12);
        assert_eq!(Movimiento::nuevo(vec![0.01]).conjunto(), 0.0);
    }

    #[test]
    fn un_precio_que_falta_no_cuenta() {
        let entero = mira(3, 480, |_, k| (0.0001 * k as f64).exp());
        let m = mira(3, 480, |i, k| match (i, k) {
            (1, 100..300) => f64::NAN,
            (2, _) => 0.0,
            _ => (0.0001 * k as f64).exp(),
        });
        assert!(
            (m.conjunto() - entero.conjunto()).abs() < 1e-9,
            "{}",
            m.conjunto()
        );
        assert!(m.varia().iter().all(|x| x.is_finite()), "{:?}", m.varia());
        assert_eq!(m.varia()[2], EN_CALMA);
        // Ni la misma hora dos veces, ni una de antes, cambian nada
        let mut otra = m.clone();
        otra.apunta(1_000_000, [9.0; 3].into_iter());
        assert_eq!(otra.varia(), m.varia());
        // Después de media hora sin mirar no se compara con lo de antes
        let mut m = entero;
        let antes = m.varia().to_vec();
        m.apunta(
            1_000_000 + 479 * 15_000 + 30 * MINUTO_MS,
            [99.0; 3].into_iter(),
        );
        assert_eq!(m.varia(), antes);
    }

    #[test]
    fn solo_se_suelta_cuando_todo_se_mueve() {
        let todos = [
            Contrato {
                lleva: 3.0,
                ..gana(0.002)
            },
            Contrato {
                lleva: 2.0,
                ..gana(0.0)
            },
            Contrato {
                lleva: -1.0,
                ..gana(-0.001)
            },
        ];
        // Va inclinada en cuatro. En calma no pasa nada
        assert_eq!(suelta(&todos, 0.004, 0.05), [0.0; 3]);
        // Moviéndose un dos por ciento por hora puede quitar un ocho: se queda en 1,25, que es la mitad de un cinco
        let v = suelta(&todos, 0.02, 0.05);
        assert!(
            (v[0] - 0.75).abs() < 1e-12 && v[1] == 2.0 && v[2] == 0.0,
            "{v:?}"
        );
        // Al revés, lo mismo
        let vueltos = todos.map(|c| Contrato {
            lleva: -c.lleva,
            gana: -c.gana,
            ..c
        });
        let w = suelta(&vueltos, 0.02, 0.05);
        assert!(v.iter().zip(&w).all(|(a, b)| (a + b).abs() < 1e-12));
        assert_eq!(suelta(&todos, f64::NAN, 0.05), [0.0; 3]);
    }
}
