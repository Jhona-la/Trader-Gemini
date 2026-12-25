//! Los contratos de bolsa mientras la bolsa está cerrada.
//!
//! De viernes a las 20:00 a domingo a las 20:00 de Nueva York, y en sus fiestas, no hay ningún precio de fuera que
//! sujete a TSLAUSDT: el índice sale del propio libro del contrato. Lo que uno se aparta entonces de los demás se
//! devuelve en unas horas. Aquí se compra lo que se ha quedado atrás y se vende lo que se ha pasado, por la misma
//! cantidad, y se suelta al volver la bolsa. Regla y prueba: PREREGISTRO_BOLSA_CERRADA.md (Consejo, 25 dic 2026).
//!
//! Sin memoria: los pesos salen enteros de las últimas [`HORAS`] velas, así que un reinicio no los cambia.

use crate::plazas::fecha;
use feature_engine::matriz_rmt::modos_comunes;

const HORA_MS: u64 = 3_600_000;
const DIA_MS: u64 = 24 * HORA_MS;
/// Horas de antes del cierre con las que se mira qué se mueve junto.
const ANTES: usize = 336;
/// Horas hacia atrás que cuentan en la señal.
const ATRAS: usize = 48;
/// Velas de una hora que pide [`pesos`]: las de antes y las de un cierre de cuatro días.
pub const HORAS: usize = ANTES + 1 + 96;
/// Lo que tiene que mover un contrato al día, en la semana anterior al cierre.
const DINERO: f64 = 2e6;
const SEMANA: usize = 168;
/// De las horas de antes, cuántas tienen que traer dato.
const CON_DATO: usize = 120;
const CONTRATOS: usize = 15;
/// Lo de hace estas horas pesa la mitad.
const MEMORIA: f64 = 8.0;
/// Parte del camino que se anda cada hora, al entrar y al salir.
const PASO: f64 = 0.25;
/// Con menos horas de cierre por delante no se abre nada y se empieza a quitar.
const FRENA: usize = 3;
/// Ni una señal pasa de aquí, en desviaciones, ni un contrato de esta parte del total.
const EXTREMO: f64 = 3.0;
const TOPE: f64 = 0.05;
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

/// Quita de `x` lo que se mueve con los demás.
fn aparte(x: &mut [f64], modos: &[Vec<f64>]) {
    for modo in modos {
        let junto: f64 = modo.iter().zip(&*x).map(|(m, x)| m * x).sum();
        x.iter_mut().zip(modo).for_each(|(x, m)| *x -= junto * m);
    }
}

/// Cuánto pesa en la señal lo que pasó hace `atras` horas cuando la bolsa lleva `van` cerrada: la suma de lo que se
/// habría andado en cada una, con lo que entonces se recordaba.
fn recuerda(atras: usize, van: usize) -> f64 {
    (0..van.min(atras + 1))
        .map(|k| PASO * (1.0 - PASO).powi(k as i32) * 0.5f64.powf((atras - k) as f64 / MEMORIA))
        .sum()
}

/// Parte del capital que debe haber en cada contrato al acabar la vela que empieza en `vela_ms`, con su signo: lo
/// comprado es lo vendido y entre todo no pasa de una vez el capital. Todo cero con la bolsa abierta. `None` si no hay
/// contratos bastantes.
pub fn pesos(series: &[Serie], vela_ms: u64) -> Option<Vec<f64>> {
    let mut salida = vec![0.0; series.len()];
    let Some((van, quedan)) = cierre(vela_ms) else {
        return Some(salida);
    };
    // Al final del cierre se mira la última hora en que aún se abría, y se quita una parte por cada una que ha pasado
    let quita = FRENA.saturating_sub(quedan);
    let Some(van) = van.checked_sub(quita).filter(|v| *v > 0) else {
        return Some(salida);
    };
    let fin = HORAS - quita;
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
    let juntos: Vec<f64> = (dentro.iter())
        .flat_map(|a| (dentro.iter()).map(|b| producto(&a.antes, &b.antes) / ANTES as f64))
        .collect();
    let mut modos = modos_comunes(&juntos, n, ANTES as f64).ok()?;
    modos.truncate(n / 3);

    let andado = 1.0 - (1.0 - PASO).powi(van as i32);
    let escala = (1.0 - 0.25f64.powf(1.0 / MEMORIA)).sqrt() / andado;
    let mut senal = vec![0.0; n];
    for atras in 0..ATRAS {
        let hora = ANTES + van - 1 - atras;
        let mut x: Vec<f64> = (dentro.iter())
            .map(|d| cambios[d.i][hora] / d.desvio)
            .map(|x| if x.is_finite() { x } else { 0.0 })
            .collect();
        aparte(&mut x, &modos);
        let cuenta = recuerda(atras, van) * escala;
        senal.iter_mut().zip(x).for_each(|(s, x)| *s -= cuenta * x);
    }
    senal
        .iter_mut()
        .for_each(|s| *s = s.clamp(-EXTREMO, EXTREMO));
    aparte(&mut senal, &modos);
    let opera = |d: &Dentro| f64::from(u8::from(series[d.i].se_opera));
    let formas: Vec<_> = (dentro.iter().zip(senal))
        .map(|(d, s)| s / d.desvio * opera(d))
        .collect();
    let bruto: f64 = formas.iter().map(|w| w.abs()).sum();
    let operan = dentro.iter().map(opera).sum::<f64>();
    if operan < 6.0 || bruto <= 0.0 {
        return None;
    }
    let tope = TOPE.max(1.5 / operan);
    let queda = andado * (1.0 - PASO).powi(quita as i32);
    for (d, w) in dentro.iter().zip(formas) {
        salida[d.i] = (w / bruto).clamp(-tope, tope) * queda;
    }
    salida.iter().all(|w| w.is_finite()).then_some(salida)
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
            .map(|d| fecha(d))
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

    fn calcula(cierres: &[Vec<f64>], vela_ms: u64) -> Option<Vec<f64>> {
        let dinero = vec![1e6; HORAS];
        let series: Vec<_> = (cierres.iter())
            .map(|c| Serie {
                cierre: c,
                dinero: &dinero,
                se_opera: true,
            })
            .collect();
        pesos(&series, vela_ms)
    }

    /// La primera vela del cierre de Navidad, que dura 72.
    fn navidad() -> u64 {
        hora(2026, 12, 25, 1)
    }

    #[test]
    fn lo_mismo_que_la_referencia() {
        for (van, son, bruto) in [
            (
                1,
                [0.005064765103, 0.015625, -0.014179316138, -0.003874729017],
                0.222175609402,
            ),
            (
                30,
                [
                    0.039238209730,
                    0.051773519136,
                    -0.037224833678,
                    0.011354638770,
                ],
                0.842693961216,
            ),
            // Le queda una hora: lo de hace dos, menos dos cuartas partes
            (
                71,
                [
                    0.033091761459,
                    0.024837653905,
                    -0.008273140807,
                    0.015733588212,
                ],
                0.436733413752,
            ),
        ] {
            let w = calcula(&inventa(), navidad() + (van - 1) * HORA_MS).unwrap();
            for (w, x) in w.iter().zip(son) {
                assert!((w - x).abs() < 1e-9, "{van}: {w} {x}");
            }
            assert!((w.iter().map(|w| w.abs()).sum::<f64>() - bruto).abs() < 1e-9);
        }
    }

    #[test]
    fn abierta_no_hay_nada_y_sin_datos_tampoco() {
        let nada = Some(vec![0.0; CONTRATOS_PRUEBA]);
        assert_eq!(calcula(&inventa(), navidad() - HORA_MS), nada);
        assert_eq!(calcula(&inventa(), navidad() + 72 * HORA_MS), nada);
        // En un cierre se necesitan quince con datos
        let mut rotas = inventa();
        for c in &mut rotas[..10] {
            c[..400].fill(f64::NAN);
        }
        assert_eq!(calcula(&rotas, navidad()), None);
        // Con nueve menos, las que no traen datos se quedan a cero
        rotas[9] = inventa()[9].clone();
        let w = calcula(&rotas, navidad()).unwrap();
        assert!(w[..9].iter().all(|w| *w == 0.0) && w[9..].iter().all(|w| *w != 0.0));
    }

    #[test]
    fn se_vende_el_que_se_ha_pasado_y_lo_comun_no_cuenta() {
        let vela = navidad() + 5 * HORA_MS;
        let antes = calcula(&inventa(), vela).unwrap();
        let i = (0..CONTRATOS_PRUEBA)
            .max_by(|a, b| antes[*a].total_cmp(&antes[*b]))
            .unwrap();
        let mut c = inventa();
        c[i][HORAS - 1] *= 1.05;
        let w = calcula(&c, vela).unwrap();
        assert!(antes[i] > 0.02 && w[i] < -0.02, "{} {}", antes[i], w[i]);
        // Todos a la vez, y más los que más se mueven con los demás: nada cambia mucho
        let mut c = inventa();
        for (i, c) in c.iter_mut().enumerate() {
            c[HORAS - 1] *= (0.05 * (1.0 + i as f64 / CONTRATOS_PRUEBA as f64)).exp();
        }
        let w = calcula(&c, vela).unwrap();
        let cambia: f64 = w.iter().zip(&antes).map(|(a, b)| (a - b).abs()).sum();
        assert!(cambia < 0.25, "{cambia}");
    }

    #[test]
    fn solo_pesa_lo_que_se_opera() {
        let (cierres, dinero) = (inventa(), vec![1e6; HORAS]);
        let series: Vec<_> = (cierres.iter().enumerate())
            .map(|(i, c)| Serie {
                cierre: c,
                dinero: &dinero,
                se_opera: i % 3 == 0,
            })
            .collect();
        let w = pesos(&series, navidad() + 20 * HORA_MS).unwrap();
        assert!((w.iter().enumerate()).all(|(i, w)| (*w != 0.0) == (i % 3 == 0)));
        // Con pocos que operar no se fuerza
        let pocos: Vec<_> = (series.iter().enumerate())
            .map(|(i, s)| Serie {
                se_opera: i < 5,
                ..*s
            })
            .collect();
        assert_eq!(pesos(&pocos, navidad() + 20 * HORA_MS), None);
    }
}
