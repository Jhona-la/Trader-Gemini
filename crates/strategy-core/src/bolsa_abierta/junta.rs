//! De lunes a viernes, cuánto llevar de cada contrato mirándolos todos a la vez, con las mismas cuentas que con la bolsa cerrada:
//! [`cartera_junta`]. Nadie elige cuántas veces: es lo que sale de sumarlos, hasta el tope que se dé.
//!
//! De cada uno cuentan lo que se espera que suba en la hora que viene, lo que cuesta cambiarlo, lo que se está moviendo ahora
//! y lo que se mueve a la vez que los demás. Uno que se ha puesto a moverse tres veces más de lo suyo pesa menos, y dos que van
//! juntos casi cuentan como uno. No hay hora de salida ni venta con ganancia puesta: se suelta lo que ya no compensa llevar.
//!
//! En 85 días de agosto a diciembre, contra la regla de cada uno lo suyo y con las mismas notas, gana la mitad más con 50 dólares
//! y cuatro veces más con 500, y dentro del día cae la mitad. Estudio: PALANCA_QUE_SALE_SOLA_20261228.md.

use super::{Cerca, Dia, Nota, Viejos, CERCA, PLAZOS};
use crate::bolsa_cerrada::{Contado, Decision, Reparto, SALTO};
use crate::cartera_junta::{self, Ahora, Limites};

/// Lo que se cumple de cada nota en la hora que viene: de la de un cuarto de hora, casi todo; de la de una hora, menos de la
/// mitad, que el resto tarda más. Medido en 978.000 casos de octubre a diciembre: 0,71 y 0,38.
const EN_UNA_HORA: [f64; PLAZOS.len()] = [0.7, 0.4];
/// Lo que se mueve ahora se mide con cambios de tantos minutos: más cerca, el salto entre comprador y vendedor parece movimiento.
const PASO: usize = 5;
/// A los tantos minutos, lo que se movió pesa la tercera parte.
const MEMORIA: f64 = 45.0;
/// Lo más que cuenta un salto, en desviaciones y al cuadrado.
const LO_MAS: f64 = 64.0;
/// Lo que se va a mover uno en la hora que viene, en desviaciones de siempre y al cuadrado: algo fijo, y casi todo lo de ahora.
const SE_MOVERA: [f64; 2] = [0.3, 0.7];
/// Lo que cuesta cambiar: algo fijo, y en desviaciones, algo de lo de siempre y algo de lo de ahora. La orden que espera se llena
/// cuando el precio viene hacia ella.
const CAMBIAR: [f64; 3] = [2e-4, 0.05, 0.05];
/// Lo menos que se cree que cuesta cambiar: medio punto básico.
const CASI_NADA: f64 = 5e-5;
/// De lo que dos se movieron a la vez en dos semanas, lo que se cree: medido en tan poco, siempre sale algo más de lo que hay.
const JUNTOS: f32 = 0.8;
/// Lo que tiene que cambiar uno, en partes de lo más que cabe en él, para mandar una orden. Con la cuarta parte, que es lo que se
/// pide a cada uno por su lado, la cartera se queda lejos de lo que se calcula: medio punto menos al día.
const MEDIAS: f64 = 0.1;
/// Desde cuánto se mueven dos a la vez, aparte de lo que hacen todos, para contar como parecidos.
pub(super) const PARECIDOS: f64 = 0.25;
/// Lo que sigue en la hora que viene, en lo que se mueve un minuto: por cada desviación que se han movido aparte los parecidos en la
/// última hora, y por cada una que se ha movido aparte su propia acción en las dos últimas. Aprendido con 85 días de agosto a
/// diciembre de 2026; con lo de agosto y septiembre solo, en los meses de después da lo mismo.
const SIGUE: [f64; 2] = [0.116, 0.034];
/// Las horas de cada uno de los dos.
const HORAS_SIGUE: [f64; 2] = [1.0, 2.0];
/// Lo más que cuenta, en desviaciones.
const TOPE_SIGUE: f64 = 4.0;
/// En cuántos minutos se mira si todo se mueve a la vez.
const RATOS: [usize; 4] = [5, 15, 30, CERCA - 1];

/// Lo que se cree de lo que `n` se mueven a la vez. Cada uno consigo mismo, entero.
pub(super) fn encoge(mut juntos: Vec<f32>, n: usize) -> Vec<f32> {
    for (k, x) in juntos.iter_mut().enumerate() {
        *x *= if k % (n + 1) == 0 { 1.0 } else { JUNTOS };
    }
    juntos
}

/// Lo que se espera que suba uno en la hora que viene, en puntos básicos, según lo que dice cada plazo.
pub(super) fn en_una_hora(plazos: [f64; PLAZOS.len()]) -> f64 {
    plazos.iter().zip(EN_UNA_HORA).map(|(x, se)| x * se).sum()
}

/// Lo que se mueve ahora un contrato, en desviaciones de siempre y al cuadrado. De lo que no se vio se supone lo de siempre: uno.
fn se_mueve(precio: &[f64; CERCA], desvio: f64) -> f64 {
    let (mut suma, mut falta, mut pesa) = (0.0, 1.0, 1.0 / MEMORIA);
    for ahora in (PASO..CERCA).rev() {
        let r = (precio[ahora] - precio[ahora - PASO]) / desvio;
        if r.is_finite() {
            suma += pesa * (r * r * 60.0 / PASO as f64).min(LO_MAS);
            falta -= pesa;
        }
        pesa *= 1.0 - 1.0 / MEMORIA;
    }
    suma + falta
}

/// Lo que se espera de uno en la hora que viene, en puntos básicos: [`Dia::notas_y_espera`]. `NaN` si no se sabe.
#[derive(Clone, Copy, Debug)]
pub struct Espera {
    /// Lo que sube.
    pub sube: f64,
    /// Lo que sube de más, aparte de lo que dicen los árboles, porque lo suyo sigue: lo que ha hecho su acción en dos horas y lo que
    /// han hecho los contratos que se le parecen en una. Los árboles miran a cada uno contra todos los demás, y eso no lo ven.
    pub sigue: f64,
    /// Lo que cuesta de verdad comprarlo, y venderlo, sin la comisión, según las órdenes que se llenaron.
    pub cuesta: [f64; 2],
}

impl Espera {
    pub const NADA: Self = Self {
        sube: f64::NAN,
        sigue: 0.0,
        cuesta: [f64::NAN; 2],
    };
}

/// Lo que se sabe de todos en un momento, en el orden de las series.
pub struct Vista<'a> {
    pub notas: &'a [Nota],
    pub espera: &'a [Espera],
    /// De los que cuentan: [`Dia::se_mueven`].
    pub ahora: &'a Ahora,
}

impl Dia {
    /// Lo que se está moviendo cada uno de los que cuentan, y todos a la vez.
    pub fn se_mueven(&self, cerca: impl Fn(usize) -> Option<Cerca>) -> Ahora {
        let precios: Vec<_> = (self.contratos.iter())
            .map(|c| cerca(c.i).map_or([f64::NAN; CERCA], |m| m.precio))
            .collect();
        let media = |rato: usize| {
            let (mut n, mut suma) = (0.0, 0.0);
            for p in &precios {
                let r = p[CERCA - 1] - p[CERCA - 1 - rato];
                if r.is_finite() {
                    (n, suma) = (n + 1.0, suma + r);
                }
            }
            (n > 0.0).then(|| (suma / n).abs() * (60.0 / rato as f64).sqrt())
        };
        Ahora {
            varia: (self.contratos.iter().zip(&precios))
                .map(|(c, p)| se_mueve(p, c.desvio))
                .collect(),
            conjunto: RATOS.into_iter().filter_map(media).fold(0.0, f64::max),
        }
    }

    /// Lo que sigue cada uno de los que cuentan: [`Espera::sigue`], en lo que se mueve un minuto.
    pub(super) fn siguen(
        &self,
        viejos: &Viejos,
        cerca: impl Fn(usize) -> Option<Cerca>,
    ) -> Vec<f64> {
        // Lo que se ha movido el contrato en una hora, y su acción en dos
        let movidos: Vec<[f64; 2]> = (self.contratos.iter().zip(&viejos.suyos))
            .map(|(c, viejo)| {
                let Some(m) = cerca(c.i) else {
                    return [0.0; 2];
                };
                let precio = m.precio.iter().rfind(|x| x.is_finite());
                let antes = Some(m.precio[0])
                    .filter(|x| x.is_finite())
                    .unwrap_or(viejo.precio);
                let hace_dos = (viejo.minutos[1].iter().rev().nth(CERCA - 1)).unwrap_or(&f64::NAN);
                let va = [
                    precio.unwrap_or(&viejo.precio) - antes,
                    m.indice[CERCA - 1] - hace_dos,
                ];
                va.map(|x| if x.abs() <= SALTO { x } else { 0.0 })
            })
            .collect();
        let n = movidos.len().max(1) as f64;
        let todos: [f64; 2] =
            std::array::from_fn(|j| movidos.iter().map(|m| m[j]).sum::<f64>() / n);
        let aparte: Vec<[f64; 2]> = (self.contratos.iter().zip(&movidos))
            .map(|(c, m)| {
                std::array::from_fn(|j| {
                    (m[j] - c.con_todos * todos[j]) / (c.desvio * HORAS_SIGUE[j].sqrt())
                })
            })
            .collect();
        (self.parecidos.iter().zip(&aparte))
            .map(|(suyos, suyo)| {
                let ellos: f64 = suyos.iter().map(|(k, pesa)| pesa * aparte[*k][0]).sum();
                ([ellos, suyo[1]].iter().zip(SIGUE))
                    .map(|(x, cuanto)| cuanto * x.clamp(-TOPE_SIGUE, TOPE_SIGUE))
                    .sum()
            })
            .collect()
    }

    /// Cuánto debe haber de cada uno, mirándolos a todos a la vez. `lleva`, como en [`Dia::pesos_por_riesgo`]. `llega`, si en ese se
    /// puede entrar ahora: la hora la mira quien llama. El que no se sabe se queda como está. El que acaba de tener una noticia no
    /// sube, y sólo baja si pesa demasiado.
    /// `None` si las medidas no casan, si se opera en menos de seis o si no se dice la aversión.
    pub fn decide(
        &self,
        vista: &Vista,
        lleva: &[f64],
        llega: &[bool],
        reparto: &Reparto,
    ) -> Option<Decision> {
        let largos = [
            vista.notas.len(),
            vista.espera.len(),
            lleva.len(),
            llega.len(),
        ];
        if largos != [self.series; 4]
            || vista.ahora.varia.len() != self.contratos.len()
            || self.contratos.iter().filter(|c| c.se_opera).count() < 6
        {
            return None;
        }
        let como_esta = |(c, varia): (&Contado, &f64)| {
            let hay = lleva[c.i];
            let Espera {
                sube,
                sigue,
                cuesta,
            } = vista.espera[c.i];
            let sube = sube + reparto.sigue * sigue;
            let (gana, entra, sale) = match vista.notas[c.i] {
                Nota::Puntos(_) | Nota::Sitio(..) if sube.is_finite() => (sube, llega[c.i], false),
                Nota::Fuera => (0.0, false, true),
                _ => (0.0, false, false),
            };
            let [fijo, segun, segun_ahora] = CAMBIAR;
            let [siempre, moviendose] = SE_MOVERA;
            let supone = fijo + c.desvio * (segun + segun_ahora * varia.sqrt());
            // Lo aprendido no se cree entero: mira un cuarto de hora, y lo que se compra ahora habrá que venderlo
            let cree = |x: f64| match x.is_finite() {
                true => supone + reparto.coste * (fijo + x * 1e-4 - supone),
                false => supone,
            };
            cartera_junta::Contrato {
                gana: gana * 1e-4,
                mueve: c.desvio * (siempre + moviendose * varia).sqrt(),
                suyo: 0.0,
                cuesta: cuesta.map(|x| cree(x).max(CASI_NADA)),
                con_todos: c.con_todos,
                tope: if entra { reparto.tope(c) } else { hay.abs() } * reparto.veces,
                palanca: reparto.palanca(c.i),
                lleva: hay * reparto.veces,
                sale: sale || !c.se_opera,
            }
        };
        let contratos: Vec<_> = (self.contratos.iter().zip(&vista.ahora.varia))
            .map(como_esta)
            .collect();
        // Moviéndose todo, la mitad de lo que se puede llevar: la otra mitad es para lo que tarde en salir
        let conjunto = vista.ahora.conjunto;
        let inclinada = (reparto.suelta.filter(|_| conjunto > 0.0)).map_or(reparto.inclina, |f| {
            (reparto.inclina).min(0.5 * f / conjunto / reparto.veces)
        });
        let limites = Limites {
            aversion: reparto.aversion?,
            margen: reparto.garantia,
            inclinada: inclinada * reparto.veces,
        };
        let cartera = cartera_junta::reparte(&contratos, &self.juntos, &limites)?;
        let mut d = Decision {
            pesos: vec![f64::NAN; self.series],
            orden: Vec::new(),
            ya: vec![0.0; self.series],
        };
        let mut suben = Vec::new();
        let todos = self.contratos.iter().zip(&cartera.pesos);
        for ((c, peso), mejora) in todos.zip(&cartera.mejora).filter(|((c, _), _)| c.se_opera) {
            let hay = lleva[c.i];
            // El que se da la vuelta, primero sale. Y por poco no se cambia nada: cada orden que se llena cuesta
            let peso = if peso * hay < 0.0 {
                0.0
            } else {
                peso / reparto.veces
            };
            let poco = peso != 0.0 && (peso - hay).abs() < MEDIAS * reparto.tope(c);
            let no_se_sabe = matches!(vista.notas[c.i], Nota::NoSeSabe);
            d.pesos[c.i] = if poco || no_se_sabe { hay } else { peso };
            if d.pesos[c.i].abs() > hay.abs() {
                suben.push((c.i, *mejora));
            }
        }
        suben.sort_by(|a, b| b.1.total_cmp(&a.1));
        d.orden = suben.into_iter().map(|(i, _)| i).collect();
        if !reparto.familias.is_empty() {
            let nadie = vec![false; self.series];
            reparto.en_familia(&self.topes(reparto), lleva, &nadie, &mut d.pesos, &d.orden);
        }
        if let Some(quita) = reparto.suelta {
            let sale = cartera_junta::suelta(&contratos, conjunto, quita);
            for (c, sale) in self.contratos.iter().zip(sale) {
                d.ya[c.i] = sale / reparto.veces;
            }
        }
        Some(d)
    }
}
