//! Cuánto se va a mover cada moneda en la próxima hora, en las 5 y en las 20 siguientes. Regresión lineal
//! sobre 42 medidas corrientes de sus velas de una hora y de las del mercado.
//!
//! En 261 monedas y año y medio que no vio (24 dic 2026) explica el 49, 52 y 50 % de cuánto se movió cada
//! una; la mejor medida suelta, el 40 %; estirar la última hora, el 27, el 1 y menos que nada. Entrenarla:
//! scripts/riesgo_entrena.py.
//!
//! Sin memoria: sale entero de las últimas [`HORAS`] velas cerradas. Las medidas con las que se entrenó
//! las calculó este mismo código ([`medidas`]), así que entrenar y operar no pueden diferir.

/// Velas de una hora que pide [`prevision`]. Caben en una sola petición a Binance (máximo 1500).
pub const HORAS: usize = 1500;
const EDAD: usize = 1440;
const PROPIAS: usize = 22;
/// Seno y coseno de una, dos y tres vueltas al día.
const HORA: usize = 6;
/// Medidas propias cuya media entre monedas también entra: lo que pasa en todo el mercado.
const DEL_MERCADO: [usize; 8] = [0, 1, 3, 5, 7, 9, 11, 20];
pub const MEDIDAS: usize = PROPIAS + DEL_MERCADO.len() + 6 + HORA;

/// Uno por plazo. Entrenados con 299 monedas de Binance, también las retiradas, de julio de 2021 a junio
/// de 2024. El último es la constante; ya lleva el ajuste para que el recorrido entre lo previsto tenga
/// desviación 1.
#[rustfmt::skip]
const PESOS: [[f64; MEDIDAS + 1]; 3] = [
    [
        -0.0124980716,
        0.048023825,
        -0.0742835996,
        0.0659829504,
        0.136103249,
        0.138172529,
        0.0863006412,
        0.0130198669,
        0.129047014,
        0.0810852881,
        0.0563520617,
        0.0375153268,
        0.0303828348,
        -0.0545122683,
        -0.0260221593,
        -0.0900126418,
        0.00791864159,
        0.0033270374,
        0.00288900967,
        -0.00696877121,
        0.162946764,
        0.100262446,
        0.0328308268,
        -0.0072951925,
        0.125790389,
        -0.170143245,
        0.102648251,
        -0.137297099,
        0.0289922598,
        0.119893894,
        0.0271535108,
        0.0373592778,
        0.0362771594,
        0.0225200726,
        -0.00388533228,
        -0.0578082919,
        -0.00350843205,
        -0.030528961,
        0.0271579272,
        0.0593635038,
        -0.043049822,
        0.0432068009,
        0.0655517516,
    ],
    [
        -0.0189590988,
        0.0109990008,
        0.0425398037,
        -0.0484061955,
        0.206171422,
        0.137585484,
        0.0416469229,
        0.0852240215,
        0.0328898784,
        0.127260977,
        0.115779322,
        0.00927259698,
        0.0480525564,
        -0.0166572148,
        -0.0354204751,
        -0.12095818,
        0.00794818946,
        0.00457057642,
        0.00393522019,
        -0.00808241105,
        0.0877695743,
        0.0851525599,
        0.0169758409,
        0.0480498844,
        0.0679796696,
        -0.161854611,
        0.0428768066,
        -0.0113085947,
        0.073513747,
        0.0536012573,
        0.0162269324,
        0.0173933001,
        0.0267558214,
        0.00162100458,
        -0.032517353,
        -0.130100261,
        0.00426204928,
        -0.0545669496,
        -0.0437378858,
        0.0805007823,
        -0.0601237818,
        -0.0181970902,
        0.757811652,
    ],
    [
        -0.00841980966,
        -0.0190424887,
        0.0370093857,
        -0.0497194712,
        0.200419832,
        0.100598331,
        0.130450755,
        0.00794586606,
        0.0600244376,
        0.176831255,
        0.138422306,
        -0.0207546175,
        0.0712375622,
        -0.0160231487,
        -0.0443990305,
        -0.0973292246,
        0.00755222137,
        0.00398782927,
        0.00588637768,
        -0.00862411691,
        0.0452431464,
        0.0428839463,
        0.0147359962,
        0.03343527,
        0.103953029,
        -0.192610773,
        0.0665482397,
        -0.0117517462,
        0.12552407,
        0.0223600278,
        -0.0231365926,
        -0.0226854124,
        -0.0198290206,
        -0.0607133946,
        -0.112997329,
        -0.205740799,
        0.0346536774,
        0.00187709071,
        -0.0241398915,
        0.0270649402,
        -0.0124780994,
        -0.010447341,
        1.23309431,
    ],
];

/// Horas por delante que se prevén.
pub const PLAZOS: [usize; 3] = [1, 5, 20];

/// Una moneda en una rejilla horaria común; la última posición es la última vela cerrada y `NaN` es que
/// no hay dato.
#[derive(Clone, Copy, Debug)]
pub struct Velas<'a> {
    pub cierre: &'a [f64],
    pub alto: &'a [f64],
    pub bajo: &'a [f64],
    pub volumen_usdt: &'a [f64],
    pub prima: &'a [f64],
}

impl Velas<'static> {
    /// Una moneda sin datos: no se prevé, y no cuenta para el mercado.
    pub const VACIA: Self = Self {
        cierre: &[],
        alto: &[],
        bajo: &[],
        volumen_usdt: &[],
        prima: &[],
    };
}

fn cero(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

fn propias(v: &Velas) -> Option<[f64; PROPIAS]> {
    let todas = [v.cierre, v.alto, v.bajo, v.volumen_usdt, v.prima];
    if todas.iter().any(|x| x.len() != HORAS)
        || !v.cierre[HORAS - 1].is_finite()
        || v.cierre.iter().filter(|x| x.is_finite()).count() < EDAD
    {
        return None;
    }
    // Una vela que falta no es una hora quieta: contada como cero, baja la previsión. Ninguna del último
    // día (25, para tener sus 24 pasos) y no más de una de cada 24 en las ventanas largas.
    let faltan = |k: usize| {
        let falta = |t: usize| todas[..4].iter().any(|x| !x[t].is_finite());
        (HORAS - k..HORAS).filter(|&t| falta(t)).count()
    };
    if faltan(25) > 0 || [72, 168, 720].iter().any(|&k| 24 * faltan(k) > k) {
        return None;
    }
    let paso = |t: usize| {
        let r = if t == 0 {
            0.0
        } else {
            cero((v.cierre[t] / v.cierre[t - 1]).ln())
        };
        if r.abs() <= 0.7 {
            r
        } else {
            0.0
        }
    };
    let r: Vec<f64> = (0..HORAS).map(paso).collect();
    let rango = |t: usize| cero((v.alto[t] / v.bajo[t]).ln()).max(0.0);
    let ultimas = |k: usize| HORAS - k..HORAS;
    let ln = |x: f64| x.max(1e-5).ln();
    let mueve = |k: usize| ln((ultimas(k).map(|t| r[t] * r[t]).sum::<f64>() / k as f64).sqrt());
    let baja = |k: usize| {
        let s: f64 = ultimas(k).map(|t| r[t].min(0.0).powi(2)).sum();
        ln((2.0 * s / k as f64).sqrt())
    };
    let ancho = |k: usize| {
        let s: f64 = ultimas(k).map(|t| rango(t).powi(2)).sum();
        ln((s / k as f64 / 2.77).sqrt())
    };
    let dinero = |k: usize| {
        let s: f64 = ultimas(k).map(|t| cero(v.volumen_usdt[t])).sum();
        (s / k as f64).max(1.0).ln()
    };
    let recorre = |k: usize| cero((v.cierre[HORAS - 1] / v.cierre[HORAS - 1 - k]).ln()).abs();
    let (mes, volumen) = (mueve(720), dinero(720));
    let prima: f64 = ultimas(24).map(|t| cero(v.prima[t])).sum::<f64>() / 24.0;
    Some([
        mueve(4),
        mueve(24),
        mueve(72),
        mueve(168),
        mes,
        ancho(4),
        ancho(12),
        ancho(24),
        ancho(72),
        ancho(168),
        ancho(720),
        dinero(4) - volumen,
        dinero(24) - volumen,
        dinero(168) - volumen,
        baja(24) - mueve(24),
        baja(168) - mueve(168),
        recorre(24) / mes.exp(),
        recorre(168) / mes.exp(),
        prima.abs() * 1e3,
        volumen,
        ancho(1),
        ancho(2),
    ])
}

/// Las [`MEDIDAS`] de cada moneda, o `None` si le faltan datos. `ultima_ms` es la apertura de la última
/// vela cerrada.
pub fn medidas(velas: &[Velas], ultima_ms: u64) -> Vec<Option<[f64; MEDIDAS]>> {
    let x: Vec<_> = velas.iter().map(propias).collect();
    let vivas = x.iter().flatten().count().max(1) as f64;
    let mercado = DEL_MERCADO.map(|i| x.iter().flatten().map(|m| m[i]).sum::<f64>() / vivas);
    // el modelo aprendió con la hora de cierre: lunes 0
    let horas = ultima_ms / 3_600_000 + 1;
    let (dia, hora) = ((horas / 24 + 3) % 7, horas % 24);
    x.into_iter()
        .map(|m| {
            m.map(|m| {
                let mut y = [0.0; MEDIDAS];
                y[..PROPIAS].copy_from_slice(&m);
                let (m1, m2) = (PROPIAS + mercado.len(), PROPIAS + mercado.len() + 6);
                y[PROPIAS..m1].copy_from_slice(&mercado);
                (0..6).for_each(|d| y[m1 + d] = f64::from(u8::from(dia == d as u64)));
                for v in 0..HORA / 2 {
                    let giro = std::f64::consts::TAU * (v + 1) as f64 * hora as f64 / 24.0;
                    (y[m2 + 2 * v], y[m2 + 2 * v + 1]) = giro.sin_cos();
                }
                y
            })
        })
        .collect()
}

/// Desviación típica del recorrido de cada moneda en las próximas [`PLAZOS`] horas, en tanto por uno.
/// `None` si a la moneda le faltan datos.
pub fn prevision(velas: &[Velas], ultima_ms: u64) -> Vec<Option<[f64; 3]>> {
    let suma = |m: [f64; MEDIDAS]| {
        let y =
            PESOS.map(|w| (m.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() + w[MEDIDAS]).exp());
        y.iter().all(|y| y.is_finite()).then_some(y)
    };
    medidas(velas, ultima_ms)
        .into_iter()
        .map(|m| m.and_then(suma))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    type Moneda = [Vec<f64>; 5];

    /// Mercado de mentira: la moneda `i` se mueve `i + 1` veces 0,3 % por hora.
    fn mercado(n: usize) -> Vec<Moneda> {
        let mut x: u64 = 7;
        let mut azar = || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0
        };
        (0..n)
            .map(|i| {
                let mut p = 100.0;
                let mut m: Moneda = Default::default();
                for _ in 0..HORAS {
                    let antes: f64 = p;
                    p *= ((azar() - 0.5) * 0.0104 * (i + 1) as f64).exp();
                    let (alto, bajo) = (antes.max(p) * 1.001, antes.min(p) * 0.999);
                    for (s, v) in m.iter_mut().zip([
                        p,
                        alto,
                        bajo,
                        1e6 * (1.0 + azar()),
                        1e-4 * (azar() - 0.5),
                    ]) {
                        s.push(v);
                    }
                }
                m
            })
            .collect()
    }

    fn velas(m: &[Moneda]) -> Vec<Velas<'_>> {
        m.iter()
            .map(|m| Velas {
                cierre: &m[0],
                alto: &m[1],
                bajo: &m[2],
                volumen_usdt: &m[3],
                prima: &m[4],
            })
            .collect()
    }

    /// Acierta la escala con un mercado cuya respuesta se sabe, y ordena bien las monedas.
    #[test]
    fn preve_lo_que_se_mueve_cada_una() {
        let m = mercado(5);
        let p: Vec<_> = prevision(&velas(&m), 0).into_iter().flatten().collect();
        assert_eq!(p.len(), 5);
        for (i, p) in p.iter().enumerate() {
            for (p, horas) in p.iter().zip(PLAZOS) {
                let verdad = 0.003 * (i + 1) as f64 * (horas as f64).sqrt();
                assert!(
                    (0.6..1.6).contains(&(p / verdad)),
                    "moneda {i} a {horas} h: {p}, y es {verdad}"
                );
            }
        }
        for h in 0..3 {
            assert!(p.windows(2).all(|w| w[0][h] < w[1][h]), "{p:?}");
        }
    }

    #[test]
    fn un_susto_sube_la_prevision() {
        let mut m = mercado(5);
        let antes = prevision(&velas(&m), 0);
        for (q, serie) in m[0].iter_mut().take(4).enumerate() {
            for (t, x) in serie.iter_mut().enumerate().skip(HORAS - 3) {
                *x *= match (q, t % 2) {
                    (3, _) => 10.0,
                    (_, 0) => 1.05,
                    _ => 0.95,
                };
            }
        }
        let despues = prevision(&velas(&m), 0);
        let (antes, despues) = (antes[0].unwrap(), despues[0].unwrap());
        for h in 0..3 {
            assert!(despues[h] > 1.1 * antes[h], "{antes:?} {despues:?}");
        }
        assert!(
            despues[0] / antes[0] > despues[2] / antes[2],
            "lo reciente pesa más en lo cercano"
        );
    }

    #[test]
    fn sin_datos_no_hay_prevision() {
        let mut m = mercado(3);
        m[1][0][..100].fill(f64::NAN);
        m[2][0][HORAS - 1] = f64::NAN;
        let mut v = velas(&m);
        let p = prevision(&v, 0);
        assert!(p[0].is_some() && p[1].is_none() && p[2].is_none());
        v[0].prima = &m[0][4][1..];
        assert!(prevision(&v, 0)[0].is_none(), "una serie corta");
        assert!(prevision(&[], 0).is_empty());
    }

    /// Una vela que falta no es una hora quieta: contarla como cero baja la previsión justo después de
    /// un corte, que es cuando más se mueve el precio.
    #[test]
    fn un_hueco_reciente_no_es_calma() {
        let entero = mercado(2);
        let quita = |t: usize| {
            let mut m = entero.clone();
            m[0][..4].iter_mut().for_each(|serie| serie[t] = f64::NAN);
            prevision(&velas(&m), 0)
        };
        for t in [HORAS - 2, HORAS - 5, HORAS - 25] {
            let p = quita(t);
            assert!(p[0].is_none(), "falta la vela {t} y da {:?}", p[0]);
            assert!(p[1].is_some(), "la otra moneda no tiene la culpa");
        }
        // en las ventanas largas una vela suelta no cambia nada: menos de un 3 %
        let (antes, p) = (prevision(&velas(&entero), 0)[0].unwrap(), quita(HORAS - 60));
        let p = p[0].expect("un hueco de hace dos días no calla a la moneda");
        assert!(
            (0..3).all(|h| (p[h] / antes[h] - 1.0).abs() < 0.03),
            "{antes:?} {p:?}"
        );
    }

    /// Un corte largo dentro de la semana o del mes tampoco pasa por calma.
    #[test]
    fn un_corte_largo_calla_a_la_moneda() {
        for (desde, cuantas) in [(60, 5), (160, 9), (700, 32)] {
            let mut m = mercado(1);
            for serie in &mut m[0][..4] {
                serie[HORAS - desde..][..cuantas].fill(f64::NAN);
            }
            assert!(
                prevision(&velas(&m), 0)[0].is_none(),
                "{cuantas} velas desde hace {desde}"
            );
        }
    }

    /// Lunes 5 de enero de 1970, última vela la de las 3: cierra a las 4.
    #[test]
    fn el_dia_y_la_hora() {
        let m = mercado(1);
        let y = medidas(&velas(&m), (4 * 24 + 3) * 3_600_000)[0].unwrap();
        assert_eq!(y[PROPIAS + 8..PROPIAS + 14], [1., 0., 0., 0., 0., 0.]);
        // las 4 de la mañana son un sexto de vuelta
        let (seno, coseno) = (0.75f64.sqrt(), 0.5);
        assert!((y[PROPIAS + 14] - seno).abs() < 1e-12 && (y[PROPIAS + 15] - coseno).abs() < 1e-12);
    }
}
