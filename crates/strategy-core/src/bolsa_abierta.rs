//! Los contratos de bolsa de lunes a viernes, mirando el precio de la acción de verdad.
//!
//! Con la bolsa abierta cada contrato tiene un precio de fuera que lo sujeta, y Binance lo publica cada segundo: su índice.
//! Lo que el contrato se separa de él se deshace en minutos. Tres veces se cerró la puerta de lunes a viernes por no
//! mirarlo: quien llenaba nuestras órdenes sí lo miraba.
//!
//! De los días pasados se aprende cuánto se va a mover cada contrato, aparte de los demás, en el cuarto de hora y en la hora
//! siguientes. La suma de las dos es su nota, en puntos básicos. Se compra lo que pasa de [`ENTRA`] y se vende lo que baja de
//! −[`ENTRA`], primero lo de más nota y todos con el mismo dinero, y se suelta cuando la nota va en contra otro tanto. Entre
//! medias no se toca nada: la orden que se llena suele ser la mala. Regla y pruebas:
//! PREREGISTRO_EL_PRECIO_DE_LA_ACCION_DE_VERDAD.md (Consejo, 26 dic 2026).
//!
//! Dos pasos, como con la bolsa cerrada. [`dia`] mira, al acabar cada hora, qué contratos cuentan y qué se mueve junto, y
//! [`Dia::pesos`] le suma los minutos de los dos últimos días, y se puede llamar tantas veces como se quiera.

use crate::bolsa_cerrada::{
    cambios, con_tope, reparto, Contado, Dentro, Serie, ANTES, DIA_MS, HORAS, MINUTO_MS,
};
use crate::bosque::{Bosque, Lector};

/// Lo que tiene que esperarse de uno, en puntos básicos, para entrar, y lo que tiene que ir en contra para salir.
const ENTRA: f64 = 6.0;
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
            });
        };
        let precio: Vec<_> = (m.precio.iter())
            .scan(primero, |va, p| {
                *va = if p.is_finite() { p.ln() } else { *va };
                Some(*va)
            })
            .collect();
        let indice: Vec<_> = m.indice.iter().map(|p| p.ln()).collect();
        let suyo: Vec<_> = precio.windows(2).map(|w| w[1] - w[0]).collect();
        let del_indice: Vec<_> = indice.windows(2).map(|w| w[1] - w[0]).collect();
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

    /// Lo que miran los árboles de cada contrato que cuenta. Positivo, a favor de comprar. `None` en el que no se sabe.
    fn medidas(&self, minutos: &[Minutos], ahora_ms: u64) -> Option<Vec<Option<[f64; MEDIDAS]>>> {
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
        let sin_huecos = |s: &Suyo| match s.separado[1] {
            x if x.is_finite() => x,
            _ => 0.0,
        };
        let del_indice = self.apartado(&suyos.iter().map(sin_huecos).collect::<Vec<_>>());
        let todos = suyos.iter().map(|s| s.ultimos).sum::<f64>() / suyos.len() as f64;
        let hora = crate::bolsa_cerrada::en_nueva_york(ahora_ms) as f64 / 60.0;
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
            x.iter().all(|x| x.is_finite()).then_some(x)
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

    /// Lo que se espera que suba cada uno, en puntos básicos, en el orden de las series. `NaN` si no se sabe.
    pub fn notas(&self, minutos: &[Minutos], ahora_ms: u64, sabe: &Aprendido) -> Option<Vec<f64>> {
        if minutos.len() != self.series {
            return None;
        }
        let mut notas = vec![f64::NAN; self.series];
        for (c, x) in self.contratos.iter().zip(self.medidas(minutos, ahora_ms)?) {
            if let Some(x) = x {
                notas[c.i] = sabe.nota(&x, c.desvio / 60f64.sqrt() * 1e4);
            }
        }
        Some(notas)
    }

    /// Parte del capital que debe haber ahora en cada contrato, con su signo. `lleva`, `llega` y `tope`, como en
    /// [`crate::bolsa_cerrada::Foto::pesos`]. `NaN` en los que no se operan. `None` si se opera en menos de seis.
    pub fn pesos(
        &self,
        notas: &[f64],
        lleva: &[f64],
        llega: &[bool],
        tope: f64,
    ) -> Option<Vec<f64>> {
        if [notas.len(), lleva.len(), llega.len()] != [self.series; 3] {
            return None;
        }
        let mut salida = vec![f64::NAN; self.series];
        let mut entran = Vec::new();
        let (mut hay, mut puestos) = (0, 0);
        for c in self.contratos.iter().filter(|c| c.se_opera) {
            let (nota, lado) = (notas[c.i], lleva[c.i].signum());
            hay += 1;
            salida[c.i] = 0.0;
            if lleva[c.i] != 0.0 {
                // Ocupa su sitio hasta que sale del todo. Sin nota, sigue como está
                puestos += 1;
                if nota.is_nan() || nota * lado >= -ENTRA {
                    salida[c.i] = lado * tope;
                }
            } else if llega[c.i] && nota.abs() > ENTRA {
                entran.push((c.i, nota));
            }
        }
        if hay < 6 {
            return None;
        }
        entran.sort_by(|(_, a), (_, b)| b.abs().total_cmp(&a.abs()));
        let caben = (1.0 / tope + 1e-9) as usize;
        entran.truncate(caben.saturating_sub(puestos));
        (entran.iter()).for_each(|(i, nota)| salida[*i] = nota.signum() * tope);
        let entran: Vec<_> = entran.into_iter().map(|(i, _)| i).collect();
        con_tope(&mut salida, &entran, lleva, &self.contratos);
        Some(salida)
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

    fn reparte(d: &Dia, notas: &[f64], lleva: &[f64]) -> Vec<f64> {
        d.pesos(notas, lleva, &[true; N], TOPE).unwrap()
    }

    #[test]
    fn se_entra_con_seis_y_no_se_sale_hasta_que_va_seis_en_contra() {
        let mut notas = [0.0; N];
        let mut lleva = [0.0; N];
        (notas[0], notas[1], notas[2]) = (6.1, -6.1, 5.9);
        (notas[3], lleva[3]) = (-5.9, TOPE);
        (notas[4], lleva[4]) = (-6.1, TOPE);
        (notas[5], lleva[5]) = (6.1, -TOPE);
        // Sin nota, sigue como está
        (notas[6], lleva[6]) = (f64::NAN, -TOPE);
        notas[7] = f64::NAN;
        let p = reparte(&sueltos(), &notas, &lleva);
        assert_eq!(p[..8], [TOPE, -TOPE, 0.0, TOPE, 0.0, 0.0, -TOPE, 0.0]);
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
        let d = sueltos();
        let p = d.pesos(&notas, &lleva, &[true; N], 0.1).unwrap();
        let dentro: Vec<_> = (0..N).filter(|i| p[*i] != 0.0).collect();
        // Hay sitio para seis más, los últimos. La venta del que sale también inclina: con ella y tres más serían cuatro
        // décimas, así que la que menos convence espera
        assert_eq!(dentro, [1, 2, 3, 14, 16, 17, 18, 19]);
        let mut llega = [true; N];
        llega[19] = false;
        let p = d.pesos(&notas, &lleva, &llega, 0.1).unwrap();
        assert_eq!(
            (p[19], p[15]),
            (0.0, -0.1),
            "el que no llega a una orden deja su sitio"
        );
    }

    #[test]
    fn si_se_llenan_todas_las_de_un_lado_no_se_inclina_mas_de_un_treinta_por_ciento() {
        let mut d = sueltos();
        let notas: Vec<_> = (0..N).map(|i| 7.0 + i as f64).collect();
        let nada = [0.0; N];
        let puestos = |p: &[f64]| (0..N).filter(|i| p[*i] != 0.0).collect::<Vec<_>>();
        let p = d.pesos(&notas, &nada, &[true; N], 0.05).unwrap();
        assert_eq!(
            puestos(&p),
            [14, 15, 16, 17, 18, 19],
            "seis de cinco, los que más convencen"
        );
        // Uno que se mueve el triple gasta el sitio de tres
        d.contratos[19].con_todos = 3.0;
        let p = d.pesos(&notas, &nada, &[true; N], 0.05).unwrap();
        assert_eq!(puestos(&p), [16, 17, 18, 19]);
    }

    #[test]
    fn con_menos_de_seis_no_se_opera() {
        let mut d = sueltos();
        d.contratos[6..].iter_mut().for_each(|c| c.se_opera = false);
        assert!(d.pesos(&[7.0; N], &[0.0; N], &[true; N], TOPE).is_some());
        assert!(d.pesos(&[7.0; N], &[0.0; N], &[true; N], TOPE).unwrap()[6].is_nan());
        d.contratos[5].se_opera = false;
        assert!(d.pesos(&[7.0; N], &[0.0; N], &[true; N], TOPE).is_none());
        assert!(d.pesos(&[7.0; 3], &[0.0; N], &[true; N], TOPE).is_none());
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
        assert!(x[5].is_none(), "sin índice no se sabe");
        m[6].precio.fill(f64::NAN);
        let x = d.medidas(&m, T).unwrap();
        assert!(x[6].is_none(), "sin precio tampoco");
        assert_eq!(
            x[3].unwrap()[..16],
            barato[..16],
            "a los demás les da igual"
        );
        // Con otro número de minutos no se atreve
        m[7].precio.pop();
        assert!(d.medidas(&m, T).is_none());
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
        assert!((notas[3] - esperada).abs() < 1e-5 && (notas[4] + esperada).abs() < 1e-5);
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
            (0, [4.328340, 1.951435, 1.482630, 1.986035, 1.944700, 2.504802, 1.613969, -0.679451, 4.324953, -3.743956, -2.714371, 2.500000, 0.638916, 7.380211, 3.912875, 1.543891, 1.245245, 21.000000, 0.430355, -1.216467, -0.528639, 1.592881, 0.214419, -1.197975, -0.976681, 0.795416, 0.477617, 1.183593]),
            (2, [-0.506970, 0.497697, 0.034452, -0.320482, -0.475464, -0.487449, 0.451502, -0.622680, -1.061763, 1.286001, 0.958472, 2.500000, 0.401054, 7.380211, 6.233582, 1.032320, 1.245245, 21.000000, 1.604699, 3.661671, 3.943305, 21.834664, 0.975319, -0.440522, -0.282867, 1.199557, 0.626696, 5.056007]),
            (5, [-22.835746, -13.950878, -7.156099, -2.912526, -1.641944, -7.642612, -13.300083, -5.079755, -48.917385, 18.917385, 9.535663, 2.500000, 0.433240, 7.380211, 5.770472, 1.677977, 1.245245, 21.000000, -40.000000, -40.000000, -40.000000, -200.000000, -1.181090, -1.410829, -0.353629, -40.000000, 0.340341, -64.031325]),
            (23, [0.002150, 1.067952, 0.128275, -1.070067, -0.995826, -0.408336, 0.457892, -0.915128, 2.406730, -1.753347, 0.455741, 2.500000, 0.296230, 7.380211, 8.439380, 0.909631, 1.245245, 21.000000, -0.804597, 0.662224, 0.640984, 4.874889, -0.284107, -1.056109, -0.916086, 0.369276, 0.725945, 4.998658])
        ];
        for (i, son) in son {
            for (j, (mia, suya)) in x[i].unwrap().iter().zip(son).enumerate() {
                assert!(
                    (mia - suya).abs() < 2e-6,
                    "contrato {i}, medida {j}: {mia} y {suya}"
                );
            }
        }
        assert!(x.iter().all(Option::is_some));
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
            let mut x =
                (b[16..].chunks_exact(8)).map(|c| f64::from_le_bytes(c.try_into().unwrap()));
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
                let Some(mia) = mias[i] else { continue };
                hay += 1;
                for j in 0..MEDIDAS {
                    let otra = medidas[i * MEDIDAS + j];
                    peor[j] = peor[j].max((mia[j] - otra).abs() / otra.abs().max(1.0));
                }
                if (suyas[i] - notas[i]).abs() > 0.05 {
                    lejos += 1;
                    println!("contrato {i}: nota {} y el estudio {}", suyas[i], notas[i]);
                }
            }
            println!("{ruta}: {hay} de {m}, {lejos} notas distintas, peor de cada medida {peor:?}");
            assert!(hay * 10 >= m * 9 && lejos * 50 <= hay && peor.iter().all(|p| *p < 1e-3));
        }
    }
}
