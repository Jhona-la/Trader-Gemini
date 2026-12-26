//! Los contratos de bolsa mientras la bolsa está cerrada.
//!
//! De viernes a las 20:00 a domingo a las 20:00 de Nueva York, y en sus fiestas, no hay ningún precio de fuera que
//! sujete a TSLAUSDT: el índice sale del propio libro del contrato. Lo que uno se aparta entonces de los demás se
//! devuelve en unas horas. Aquí se compra lo que se ha quedado atrás y se vende lo que se ha pasado, por la misma
//! cantidad, y se suelta al volver la bolsa. Reglas y pruebas: PREREGISTRO_BOLSA_CERRADA.md,
//! PREREGISTRO_BOLSA_CERRADA_AL_MINUTO.md y PREREGISTRO_EL_FILTRO_DE_WIENER.md (Consejo, 25 dic 2026).
//!
//! Lo que se aparta cada uno es lo que no explican todos los demás a la vez, según cómo se movían juntos antes del
//! cierre: es el filtro de Wiener, (C + 1)⁻¹ por lo que se ha movido cada uno. Así dos veces NVDA y NVDA se miran entre
//! sí, y no sólo con el conjunto.
//!
//! Dos pasos. [`foto`] mira, al acabar cada hora, qué contratos cuentan, qué se mueve junto y cuánto se ha movido
//! cada uno. [`Foto::pesos`] le suma lo de la hora en curso con el precio de ahora, y se puede llamar cada minuto sin
//! pedir una vela más. Decidir cada minuto en vez de cada hora gana casi el triple: 96 puntos básicos por cierre y no
//! 35, en treinta cierres y operación a operación.
//!
//! Sin memoria: la foto sale entera de las últimas [`HORAS`] velas, así que un reinicio no la cambia.

use crate::plazas::fecha;

const HORA_MS: u64 = 3_600_000;
const DIA_MS: u64 = 24 * HORA_MS;
/// Horas de antes del cierre con las que se mira qué se mueve junto.
const ANTES: usize = 336;
/// Horas hacia atrás que cuentan en la señal.
const ATRAS: usize = 48;
/// Velas de una hora que pide [`foto`]: las de antes y las de un cierre de cuatro días.
pub const HORAS: usize = ANTES + 1 + 96;
/// Lo que tiene que mover un contrato al día, en la semana anterior al cierre.
const DINERO: f64 = 2e6;
const SEMANA: usize = 168;
/// De las horas de antes, cuántas tienen que traer dato.
const CON_DATO: usize = 120;
const CONTRATOS: usize = 15;
/// Lo de hace estas horas pesa la mitad.
const MEMORIA: f64 = 8.0;
/// Con menos horas de cierre por delante no se abre nada, y cada hora queda esta parte.
const FRENA: usize = 3;
const QUEDA: f64 = 0.75;
/// Ni un contrato pasa de esta parte del total.
const TOPE: f64 = 0.05;
/// Ruido que se supone en cada uno además del que se ve, en desviaciones al cuadrado. Con muchos contratos y pocas
/// horas, lo que parece moverse junto es en parte casualidad.
const SUELO: f64 = 1.0;
/// Un cambio mayor en una hora es un dato roto.
const SALTO: f64 = 0.5;

/// Un contrato en una rejilla horaria común. La última posición es la última vela cerrada; `NaN` donde no hay dato.
#[derive(Clone, Copy, Debug)]
pub struct Serie<'a> {
    pub cierre: &'a [f64],
    pub dinero: &'a [f64],
    /// Si se puede operar. Los que no, ayudan igual a saber qué se mueve junto.
    pub se_opera: bool,
}

/// El día de bolsa empieza a las 20:00 de la víspera. Nueva York va cinco horas por detrás de la hora universal, y
/// cuatro en verano, de marzo a noviembre. Los dos cambios caen de madrugada en domingo, con la bolsa cerrada.
fn dia_de_bolsa(ms: u64) -> u64 {
    let dia = ms / DIA_MS;
    let (_, mes, d) = fecha(dia);
    let domingo = d as i64 - ((dia + 4) % 7) as i64; // qué día del mes fue el último domingo
    let verano = match mes {
        3 => domingo >= 8,
        11 => domingo < 1,
        _ => (4..11).contains(&mes),
    };
    (ms - if verano { 0 } else { HORA_MS }) / DIA_MS
}

/// Mes y día del domingo de Pascua (algoritmo gregoriano anónimo).
fn pascua(ano: u64) -> (u64, u64) {
    let (a, b, c) = (ano % 19, ano / 100, ano % 100);
    let h = (19 * a + b - b / 4 - (b - (b + 8) / 25 + 1) / 3 + 15) % 30;
    let l = (32 + 2 * (b % 4) + 2 * (c / 4) - h - c % 4) % 7;
    let x = h + l + 114 - 7 * ((a + 11 * h + 22 * l) / 451);
    (x / 31, x % 31 + 1)
}

/// Fiestas de la bolsa de Nueva York. Las de fecha fija se guardan el viernes si caen en sábado, menos Año Nuevo, y el
/// lunes si caen en domingo.
fn fiesta(dia: u64) -> bool {
    let (ano, mes, d) = fecha(dia);
    let semana = (dia + 3) % 7; // lunes es 0
    let fija = |f| {
        let (_, m1, d1) = fecha(dia + 1);
        let (_, m0, d0) = fecha(dia - 1);
        (mes, d) == f || semana == 0 && (m0, d0) == f || semana == 4 && (m1, d1) == f && f != (1, 1)
    };
    let (_, m2, d2) = fecha(dia + 2);
    [(1, 1), (6, 19), (7, 4), (12, 25)].into_iter().any(fija)
        || semana == 4 && (m2, d2) == pascua(ano)
        || semana == 3 && mes == 11 && (22..=28).contains(&d)
        || semana == 0
            && match mes {
                1 | 2 => (15..=21).contains(&d),
                5 => d >= 25,
                9 => d <= 7,
                _ => false,
            }
}

/// ¿Está cerrada la bolsa de Nueva York a esa hora?
pub fn cerrada(ms: u64) -> bool {
    let dia = dia_de_bolsa(ms);
    (dia + 3) % 7 >= 5 || fiesta(dia)
}

/// Velas de una hora que lleva cerrada la bolsa, contando la que empieza en `vela_ms`, y las que quedan. `None` si está
/// abierta.
fn cierre(vela_ms: u64) -> Option<(usize, usize)> {
    let hacia = |paso: i64| {
        (1..HORAS as i64)
            .take_while(|k| cerrada(vela_ms.saturating_add_signed(paso * k * HORA_MS as i64)))
            .count()
    };
    cerrada(vela_ms).then(|| (hacia(-1) + 1, hacia(1)))
}

/// Cambio de cada hora, el último al final. Sin dato, o con un salto imposible, `NaN`.
fn cambios(cierre: &[f64]) -> Vec<f64> {
    (cierre.windows(2))
        .map(|w| (w[1] / w[0]).ln())
        .map(|r| if r.abs() <= SALTO { r } else { f64::NAN })
        .collect()
}

/// Un contrato que cuenta: cuál es, cuánto se mueve en una hora y sus cambios de antes del cierre, en desviaciones.
struct Dentro {
    i: usize,
    desvio: f64,
    antes: Vec<f64>,
}

impl Dentro {
    fn mira(i: usize, cambios: &[f64], dinero: &[f64]) -> Option<Self> {
        let con_dato = cambios.iter().filter(|r| r.is_finite()).count();
        let r: Vec<_> = (cambios.iter())
            .map(|r| if r.is_finite() { *r } else { 0.0 })
            .collect();
        let media = r.iter().sum::<f64>() / ANTES as f64;
        let desvio = (r.iter().map(|x| (x - media).powi(2)).sum::<f64>() / ANTES as f64).sqrt();
        let semana = dinero[dinero.len() - SEMANA..].iter();
        let mueve = semana.filter(|x| x.is_finite()).sum::<f64>() / 7.0;
        let sirve = cambios.last().is_some_and(|r| r.is_finite())
            && con_dato >= CON_DATO
            && desvio > 2e-4
            && mueve >= DINERO;
        sirve.then(|| Self {
            i,
            desvio,
            antes: r.iter().map(|x| (x - media) / desvio).collect(),
        })
    }
}

/// La inversa de una matriz simétrica definida positiva de `n` por `n`, por filas. No hace falta cambiar filas de sitio.
fn inversa(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for k in 0..n {
        let pivote = std::mem::replace(&mut a[k * n + k], 1.0);
        a[k * n..][..n].iter_mut().for_each(|x| *x /= pivote);
        let fila = a[k * n..][..n].to_vec();
        for i in (0..n).filter(|i| *i != k) {
            let veces = std::mem::replace(&mut a[i * n + k], 0.0);
            (a[i * n..][..n].iter_mut().zip(&fila)).for_each(|(x, f)| *x -= veces * f);
        }
    }
    a
}

/// Un contrato que cuenta en este cierre, con el precio al que acabó la última vela.
struct Contrato {
    i: usize,
    desvio: f64,
    ultimo: f64,
    se_opera: bool,
}

/// Un cierre de la bolsa tal como está al acabar una vela.
pub struct Foto {
    series: usize,
    acaba_ms: u64,
    contratos: Vec<Contrato>,
    /// Lleva lo que se ha movido cada uno a lo que se ha apartado de los demás. Por filas.
    filtro: Vec<f64>,
    /// Lo que se ha movido cada uno en las horas ya acabadas, en desviaciones. Lo de la última cuenta entero.
    movido: Vec<f64>,
    /// Horas desde que dejó de abrirse, contando la que empieza.
    quita: usize,
}

/// La foto al acabar la vela que empezó en `vela_ms`, para la hora que viene. `None` si en esa hora la bolsa está
/// abierta o si no hay contratos bastantes.
pub fn foto(series: &[Serie], vela_ms: u64) -> Option<Foto> {
    let (van, quedan) = cierre(vela_ms + HORA_MS)?;
    // Al final del cierre se mira la última hora en que aún se abría
    let quita = FRENA.saturating_sub(quedan);
    let sobran = quita.saturating_sub(1);
    let van = (van - 1).checked_sub(sobran)?;
    let fin = HORAS - sobran;
    let empieza = fin.checked_sub(van + ANTES + 1)?;
    if (series.iter()).any(|s| s.cierre.len() != HORAS || s.dinero.len() != HORAS) {
        return None;
    }
    let cambios: Vec<_> = series
        .iter()
        .map(|s| cambios(&s.cierre[empieza..fin]))
        .collect();
    let dentro: Vec<_> = (series.iter().zip(&cambios).enumerate())
        .filter_map(|(i, (s, r))| Dentro::mira(i, &r[..ANTES], &s.dinero[..fin - van]))
        .collect();
    let n = dentro.len();
    if n < CONTRATOS {
        return None;
    }
    let producto = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut juntos: Vec<f64> = (dentro.iter())
        .flat_map(|a| (dentro.iter()).map(|b| producto(&a.antes, &b.antes) / ANTES as f64))
        .collect();
    juntos.iter_mut().step_by(n + 1).for_each(|x| *x += SUELO);

    let mut movido = vec![0.0; n];
    for hora in van.saturating_sub(ATRAS)..van {
        for (m, d) in movido.iter_mut().zip(&dentro) {
            *m = *m * olvida() + en_desviaciones(cambios[d.i][ANTES + hora], d.desvio);
        }
    }
    let contratos = (dentro.iter())
        .map(|d| Contrato {
            i: d.i,
            desvio: d.desvio,
            ultimo: series[d.i].cierre[fin - 1],
            se_opera: series[d.i].se_opera,
        })
        .collect();
    Some(Foto {
        series: series.len(),
        acaba_ms: vela_ms + HORA_MS,
        contratos,
        filtro: inversa(juntos, n),
        movido,
        quita,
    })
}

/// Lo que queda de una señal al pasar una hora.
fn olvida() -> f64 {
    0.5f64.powf(1.0 / MEMORIA)
}

/// Sin dato, o con un salto imposible, es como si no se hubiera movido.
fn en_desviaciones(cambio: f64, desvio: f64) -> f64 {
    if cambio.abs() <= SALTO {
        cambio / desvio
    } else {
        0.0
    }
}

impl Foto {
    /// ¿Se puede abrir algo, o el cierre se acaba y sólo se quita?
    pub fn abre(&self) -> bool {
        self.quita == 0
    }

    /// Parte del capital que debe haber en cada contrato en `ahora_ms`, con su signo: lo comprado es lo vendido y entre
    /// todo no pasa de una vez el capital. `precios`, uno por serie, es lo último que vale cada uno; `NaN` si no se
    /// sabe. `None` si se opera en menos de seis.
    pub fn pesos(&self, precios: &[f64], ahora_ms: u64) -> Option<Vec<f64>> {
        if precios.len() != self.series {
            return None;
        }
        let mut movido = self.movido.clone();
        let mut queda = 1.0;
        if self.quita == 0 {
            for (m, c) in movido.iter_mut().zip(&self.contratos) {
                *m = *m * olvida() + en_desviaciones((precios[c.i] / c.ultimo).ln(), c.desvio);
            }
        } else {
            let lleva = ahora_ms.saturating_sub(self.acaba_ms) as f64 / HORA_MS as f64;
            queda = QUEDA.powf((self.quita - 1) as f64 + lleva);
        }
        // Se compra lo que se ha quedado por debajo de lo que dicen los demás, y se vende lo que se ha pasado
        let filas = self.filtro.chunks_exact(self.contratos.len());
        let formas: Vec<_> = (self.contratos.iter().zip(filas))
            .map(|(c, fila)| {
                let aparte: f64 = fila.iter().zip(&movido).map(|(f, m)| f * m).sum();
                if c.se_opera {
                    -aparte / c.desvio
                } else {
                    0.0
                }
            })
            .collect();
        let operan = self.contratos.iter().filter(|c| c.se_opera).count();
        if operan < 6 {
            return None;
        }
        // Nada más cerrar puede que aún no se haya movido ninguno
        let bruto = (formas.iter().map(|w| w.abs()).sum::<f64>()).max(f64::MIN_POSITIVE);
        let tope = TOPE.max(1.5 / operan as f64);
        let mut salida = vec![0.0; self.series];
        for (c, w) in self.contratos.iter().zip(formas) {
            salida[c.i] = (w / bruto).clamp(-tope, tope) * queda;
        }
        salida.iter().all(|w| w.is_finite()).then_some(salida)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn dia(ano: u64, mes: u64, d: u64) -> u64 {
        (18_000..40_000)
            .find(|x| fecha(*x) == (ano, mes, d))
            .unwrap()
    }

    fn hora(ano: u64, mes: u64, d: u64, h: u64) -> u64 {
        dia(ano, mes, d) * DIA_MS + h * HORA_MS
    }

    #[test]
    fn las_fiestas_de_dos_anos() {
        let hay: Vec<_> = (dia(2026, 1, 1)..=dia(2027, 12, 31))
            .filter(|d| (d + 3) % 7 < 5 && fiesta(*d))
            .map(fecha)
            .collect();
        let son = [
            [
                (1, 1),
                (1, 19),
                (2, 16),
                (4, 3),
                (5, 25),
                (6, 19),
                (7, 3),
                (9, 7),
                (11, 26),
                (12, 25),
            ],
            // El 1 de enero de 2028 es sábado y no se guarda el viernes
            [
                (1, 1),
                (1, 18),
                (2, 15),
                (3, 26),
                (5, 31),
                (6, 18),
                (7, 5),
                (9, 6),
                (11, 25),
                (12, 24),
            ],
        ];
        let son: Vec<_> = (son.iter().zip(2026..))
            .flat_map(|(f, a)| f.iter().map(move |(m, d)| (a, *m, *d)))
            .collect();
        assert_eq!(hay, son);
    }

    #[test]
    fn de_viernes_a_domingo_en_invierno_y_en_verano() {
        for (primera, horas) in [
            (hora(2026, 12, 19, 1), 48),
            (hora(2026, 7, 18, 0), 48),
            // Navidad en viernes, y el lunes del trabajo
            (hora(2026, 12, 25, 1), 72),
            (hora(2026, 9, 5, 0), 72),
            // Los dos cambios de hora
            (hora(2026, 10, 31, 0), 49),
            (hora(2027, 3, 13, 1), 47),
            // Una fiesta suelta
            (hora(2026, 11, 26, 1), 24),
        ] {
            assert_eq!(cierre(primera - HORA_MS), None);
            assert_eq!(cierre(primera), Some((1, horas - 1)));
            let ultima = primera + (horas as u64 - 1) * HORA_MS;
            assert_eq!(cierre(ultima), Some((horas, 0)));
            assert_eq!(cierre(ultima + HORA_MS), None);
        }
    }

    const CONTRATOS_PRUEBA: usize = 24;

    /// Los mismos precios inventados que scripts/bolsa_cerrada_ref.py.
    fn inventa() -> Vec<Vec<f64>> {
        let mut x: u64 = 25_122_026;
        let mut azar = || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0 - 0.5
        };
        let mut precio: Vec<_> = (0..CONTRATOS_PRUEBA)
            .map(|i| 100.0 + 10.0 * i as f64)
            .collect();
        let mut cierres = vec![Vec::new(); CONTRATOS_PRUEBA];
        for _ in 0..HORAS {
            let comun = 0.01 * azar();
            for (i, p) in precio.iter_mut().enumerate() {
                let suyo = 0.004 * (1.0 + (i % 3) as f64) * azar();
                *p *= (comun * (1.0 + i as f64 / CONTRATOS_PRUEBA as f64) + suyo).exp();
                cierres[i].push(*p);
            }
        }
        cierres
    }

    fn retrata(
        cierres: &[Vec<f64>],
        vela_ms: u64,
        se_opera: impl Fn(usize) -> bool,
    ) -> Option<Foto> {
        let dinero = vec![1e6; HORAS];
        let series: Vec<_> = (cierres.iter().enumerate())
            .map(|(i, c)| Serie {
                cierre: c,
                dinero: &dinero,
                se_opera: se_opera(i),
            })
            .collect();
        foto(&series, vela_ms)
    }

    fn ultimos(cierres: &[Vec<f64>]) -> Vec<f64> {
        cierres.iter().map(|c| c[HORAS - 1]).collect()
    }

    /// La vela que acaba justo cuando empieza el cierre de Navidad, que dura 72.
    fn vispera() -> u64 {
        hora(2026, 12, 25, 0)
    }

    #[test]
    fn lo_mismo_que_la_referencia() {
        let cierres = inventa();
        let mut precios = ultimos(&cierres);
        for (i, p) in precios.iter_mut().enumerate() {
            *p *= match i {
                i if i.is_multiple_of(2) => 1.01,
                i if i.is_multiple_of(5) => 0.995,
                _ => 1.0,
            };
        }
        for (van, lleva, son, bruto) in [
            // Al cuarto de hora de cerrar ya se opera, sólo con lo de ese cuarto de hora
            (
                0,
                4,
                [-0.0625, 0.028707249252, -0.033945971623, 0.054662213719],
                0.902907207689,
            ),
            (
                30,
                2,
                [-0.0625, 0.0625, -0.057188356631, 0.036794977349],
                0.912520882181,
            ),
            // Con menos de tres horas por delante no se mira el precio: lo que había, y cada hora queda tres cuartos
            (
                69,
                2,
                [
                    0.020435446678,
                    0.054126587737,
                    -0.039215760592,
                    -0.018053422055,
                ],
                0.788479028638,
            ),
            (
                71,
                2,
                [
                    0.022940970194,
                    0.021631714022,
                    -0.003424323429,
                    0.008940378228,
                ],
                0.385510049276,
            ),
        ] {
            let vela = vispera() + van * HORA_MS;
            let f = retrata(&cierres, vela, |_| true).unwrap();
            let w = f.pesos(&precios, vela + HORA_MS + HORA_MS / lleva).unwrap();
            for (w, x) in w.iter().zip(son) {
                assert!((w - x).abs() < 1e-9, "{van}: {w} {x}");
            }
            assert!((w.iter().map(|w| w.abs()).sum::<f64>() - bruto).abs() < 1e-9);
        }
    }

    #[test]
    fn abierta_no_hay_foto_y_sin_datos_tampoco() {
        let c = inventa();
        assert!(retrata(&c, vispera() - HORA_MS, |_| true).is_none());
        assert!(retrata(&c, vispera() + 71 * HORA_MS, |_| true).is_some());
        assert!(retrata(&c, vispera() + 72 * HORA_MS, |_| true).is_none());
        // En un cierre se necesitan quince con datos
        let mut rotas = inventa();
        for c in &mut rotas[..10] {
            c[..400].fill(f64::NAN);
        }
        let vela = vispera() + HORA_MS;
        assert!(retrata(&rotas, vela, |_| true).is_none());
        // Con nueve menos, las que no traen datos se quedan a cero
        rotas[9] = inventa()[9].clone();
        let f = retrata(&rotas, vela, |_| true).unwrap();
        let w = f.pesos(&ultimos(&rotas), vela + HORA_MS).unwrap();
        assert!(w[..9].iter().all(|w| *w == 0.0) && w[9..].iter().all(|w| *w != 0.0));
        // Un precio que no llega es como si no se hubiera movido, y uno imposible, también
        let mut precios = ultimos(&rotas);
        precios[12] = f64::NAN;
        precios[13] *= 3.0;
        assert_eq!(f.pesos(&precios, vela + HORA_MS).unwrap(), w);
        assert_eq!(f.pesos(&precios[1..], vela + HORA_MS), None);
    }

    #[test]
    fn se_vende_el_que_se_ha_pasado_y_lo_comun_no_cuenta() {
        let (c, vela) = (inventa(), vispera() + 6 * HORA_MS);
        let f = retrata(&c, vela, |_| true).unwrap();
        let pesos = |p: &[f64]| f.pesos(p, vela + HORA_MS + 60_000).unwrap();
        let antes = pesos(&ultimos(&c));
        let i = (0..CONTRATOS_PRUEBA)
            .max_by(|a, b| antes[*a].total_cmp(&antes[*b]))
            .unwrap();
        let mut precios = ultimos(&c);
        precios[i] *= 1.05;
        let w = pesos(&precios);
        assert!(antes[i] > 0.02 && w[i] < -0.02, "{} {}", antes[i], w[i]);
        // Todos a la vez, y más los que más se mueven con los demás: cambia poco. Lo mismo sólo en la mitad, mucho
        let cambia = |hasta: usize| -> f64 {
            let mut precios = ultimos(&c);
            for (i, p) in precios
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| i % 2 < hasta)
            {
                *p *= (0.01 * (1.0 + i as f64 / CONTRATOS_PRUEBA as f64)).exp();
            }
            (pesos(&precios).iter().zip(&antes))
                .map(|(a, b)| (a - b).abs())
                .sum()
        };
        assert!(
            cambia(2) < 0.25 && cambia(1) > 0.9,
            "{} {}",
            cambia(2),
            cambia(1)
        );
    }

    /// Al dar la hora, la foto nueva con el mismo precio dice lo mismo que la vieja: no hay salto.
    #[test]
    fn al_cambiar_de_hora_no_salta() {
        let c = inventa();
        let vela = vispera() + 20 * HORA_MS;
        let corta: Vec<Vec<f64>> = (c.iter())
            .map(|c| [&[c[0]], &c[..HORAS - 1]].concat())
            .collect();
        let antes = retrata(&corta, vela - HORA_MS, |_| true).unwrap();
        let despues = retrata(&c, vela, |_| true).unwrap();
        let p = ultimos(&c);
        let (a, b) = (
            antes.pesos(&p, vela + HORA_MS),
            despues.pesos(&p, vela + HORA_MS),
        );
        let salta: f64 = (a.unwrap().iter().zip(b.unwrap()))
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(salta < 0.12, "{salta}");
    }

    #[test]
    fn la_inversa_por_la_matriz_es_uno() {
        let (n, c) = (CONTRATOS_PRUEBA, inventa());
        let r: Vec<_> = c.iter().map(|c| cambios(c)).collect();
        let mut a: Vec<f64> = (0..n * n)
            .map(|k| {
                (r[k / n].iter().zip(&r[k % n]))
                    .map(|(a, b)| a * b * 1e4)
                    .sum()
            })
            .collect();
        a.iter_mut().step_by(n + 1).for_each(|x| *x += SUELO);
        let b = inversa(a.clone(), n);
        for k in 0..n * n {
            let x: f64 = (0..n).map(|j| a[k / n * n + j] * b[j * n + k % n]).sum();
            assert!((x - f64::from(k / n == k % n)).abs() < 1e-9, "{k}: {x}");
        }
    }

    /// Dos contratos que son casi el mismo: si uno sube y el otro no, se vende uno y se compra el otro, aunque los
    /// demás no digan nada. Quitando sólo los movimientos más grandes, eso no se veía.
    #[test]
    fn el_que_se_separa_de_su_gemelo_se_nota() {
        let mut c = inventa();
        c[1] = c[0].iter().map(|x| 2.0 * x).collect();
        let vela = vispera() + 6 * HORA_MS;
        let f = retrata(&c, vela, |_| true).unwrap();
        let pesos = |p: &[f64]| f.pesos(p, vela + HORA_MS + 60_000).unwrap();
        let antes = pesos(&ultimos(&c));
        let mut precios = ultimos(&c);
        precios[0] *= 1.01;
        let w = pesos(&precios);
        assert!(w[0] < antes[0] - 0.02 && w[1] > antes[1] + 0.02, "{w:?}");
        // Los demás apenas cambian
        assert!((2..CONTRATOS_PRUEBA).all(|i| (w[i] - antes[i]).abs() < 0.03));
    }

    #[test]
    fn solo_pesa_lo_que_se_opera() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let f = retrata(&c, vela, |i| i % 3 == 0).unwrap();
        let w = f.pesos(&ultimos(&c), vela + HORA_MS).unwrap();
        assert!((w.iter().enumerate()).all(|(i, w)| (*w != 0.0) == (i % 3 == 0)));
        // Con pocos que operar no se fuerza
        let f = retrata(&c, vela, |i| i < 5).unwrap();
        assert_eq!(f.pesos(&ultimos(&c), vela + HORA_MS), None);
        // Al cerrar, sin que se haya movido ninguno, no se quiere nada
        let f = retrata(&c, vispera(), |_| true).unwrap();
        let nada = vec![0.0; CONTRATOS_PRUEBA];
        assert_eq!(f.pesos(&ultimos(&c), vispera() + HORA_MS), Some(nada));
    }
}
