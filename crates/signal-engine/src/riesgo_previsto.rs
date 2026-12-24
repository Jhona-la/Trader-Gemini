//! Cuánto se va a mover cada moneda en las 24 horas siguientes. Regresión lineal sobre 38 medidas
//! corrientes y siete de seis algoritmos que el motor tenía sin usar.
//!
//! En monedas y años que no vio (24 dic 2026) explica el 44 % de cuánto se movió cada una. La volatilidad
//! de las últimas 24 horas, el 32 %, y la de 30 días, el 19 %. Entrenarla: scripts/riesgo_entrena.py.
//!
//! Sin memoria: sale entero de las últimas [`HORAS`] velas de una hora cerradas. Las medidas con las que
//! se entrenó las calculó este mismo código ([`medidas`]), así que entrenar y operar no pueden diferir.

use crate::fractional_rough_volatility::{
    FractionalRoughVolatilityEngine, FractionalRoughVolatilityParams,
};
use crate::quantum_behavioral_field::QuantumBehavioralFieldEngine;
use feature_engine::homological_mirror_symmetry::{
    HomologicalMirrorSymmetryConfig, HomologicalMirrorSymmetryEngine,
};
use feature_engine::landauer_bec_hopfield::LandauerThermodynamicEngine;
use feature_engine::spot_futures_abl_iceberg::AharonovBergmannLebowitzEngine;
use feature_engine::voiculescu_jarzynski_svgd::VoiculescuFreeProbabilityEngine;

/// Velas de una hora que pide [`prevision`]. Caben en una sola petición a Binance (máximo 1500).
pub const HORAS: usize = 1500;
const EDAD: usize = 1440;
const PROPIAS: usize = 20;
const DORMIDAS: usize = 7;
/// Medidas propias cuya media entre monedas también entra: lo que pasa en todo el mercado.
const DEL_MERCADO: [usize; 7] = [0, 1, 3, 5, 7, 9, 11];
pub const MEDIDAS: usize = PROPIAS + DEL_MERCADO.len() + 6 + 5 + DORMIDAS;

/// Entrenado con 38 monedas, de julio de 2021 a junio de 2024 (scripts/riesgo_entrena.py). El último es la
/// constante. En el año y medio que no vio al elegirse explica el 52,8 % de cuánto se movió cada moneda;
/// sin los seis algoritmos, el 51,3 %.
#[rustfmt::skip]
const PESOS: [f64; MEDIDAS + 1] = [
    0.00738807279,
    0.00300656685,
    0.0514770692,
    0.102918315,
    0.274055736,
    0.113836512,
    0.157473758,
    0.0255219903,
    0.0374176201,
    0.0496578835,
    0.0477514236,
    -0.00559865436,
    0.0378538895,
    -0.0115757277,
    -0.0503093819,
    -0.0443013896,
    0.00871489347,
    0.00471204783,
    0.00653155828,
    -0.00963841929,
    0.0144949191,
    -0.0918342306,
    0.10126275,
    -0.119041616,
    0.119433966,
    -0.000951077211,
    0.100972264,
    -0.0322747208,
    -0.0469209131,
    -0.0356953688,
    -0.0821448037,
    -0.158841437,
    -0.258253409,
    -0.00545566195,
    0.0130272918,
    -0.00520474237,
    -0.0542604282,
    -0.0307372239,
    -1.1409177,
    0.413780095,
    -136.955099,
    -0.436149474,
    -0.187764649,
    -0.364939149,
    -0.000408624678,
    -1.35853443,
];

/// Una moneda en una rejilla horaria común; la última posición es la última vela cerrada y `NaN` es que
/// no hay dato. `flujo` va de −1 (todo ventas) a 1 (todo compras).
#[derive(Clone, Copy, Debug)]
pub struct Velas<'a> {
    pub cierre: &'a [f64],
    pub alto: &'a [f64],
    pub bajo: &'a [f64],
    pub volumen_usdt: &'a [f64],
    pub flujo: &'a [f64],
    pub prima: &'a [f64],
}

fn cero(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

fn propias(v: &Velas) -> Option<[f64; PROPIAS + DORMIDAS]> {
    let todas = [v.cierre, v.alto, v.bajo, v.volumen_usdt, v.flujo, v.prima];
    if todas.iter().any(|x| x.len() != HORAS)
        || !v.cierre[HORAS - 1].is_finite()
        || v.cierre.iter().filter(|x| x.is_finite()).count() < EDAD
    {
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
    let d = dormidas(v, &r, &rango);
    let mut x = [0.0; PROPIAS + DORMIDAS];
    x[..PROPIAS].copy_from_slice(&[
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
    ]);
    x[PROPIAS..].copy_from_slice(&d);
    Some(x)
}

/// Las siete de los seis algoritmos. Reciben velas donde esperaban el libro, así que lo que miden aquí
/// es: el ángulo entre el recorrido de la última hora y la agitación reciente, lo repartido que está el
/// volumen de las últimas 8 y 16 horas, el último movimiento con las pérdidas pesando más y la rugosidad.
fn dormidas(v: &Velas, r: &[f64], rango: &impl Fn(usize) -> f64) -> [f64; DORMIDAS] {
    let mut espejo =
        HomologicalMirrorSymmetryEngine::new(HomologicalMirrorSymmetryConfig::default());
    let mut rugosa =
        FractionalRoughVolatilityEngine::new(FractionalRoughVolatilityParams::default());
    let (mut corta, mut larga, mut media_volumen) = (1e-4f64, 1e-4f64, f64::NAN);
    let (mut z, mut w) = (vec![0.0; HORAS], vec![1.0; HORAS]);
    let (mut t_re, mut yukawa, mut hurst) = (0.0, 0.0, 0.0);
    for t in 1..HORAS {
        if !v.cierre[t].is_finite() {
            continue;
        }
        let sd = corta.sqrt().max(1e-5);
        let volumen = cero(v.volumen_usdt[t]).max(1.0).ln();
        if media_volumen.is_nan() {
            media_volumen = volumen;
        }
        w[t] = ((volumen - media_volumen).clamp(-4.0, 4.0) / 2.0).exp();
        z[t] = (r[t] / sd).clamp(-8.0, 8.0);
        let agitacion = (sd / larga.sqrt().max(1e-5)).clamp(0.05, 20.0);
        let recorrido = (rango(t) * 200.0).clamp(0.1, 50.0);
        let e = espejo.update(
            r[t],
            cero(v.flujo[t]).clamp(-1.0, 1.0),
            agitacion,
            recorrido,
        );
        (t_re, yukawa) = (e.symplectic_kahler_modulus_re, e.instanton_yukawa_coupling);
        hurst = rugosa
            .update_and_evaluate(r[t], sd, t as u64 * 3_600_000)
            .adaptive_hurst_estimate;
        corta += (r[t] * r[t] - corta) / 168.0;
        larga += (r[t] * r[t] - larga) / 2160.0;
        media_volumen += (volumen - media_volumen) / 720.0;
    }
    let reparto = |k: usize| {
        let s: f64 = w[HORAS - k..].iter().sum();
        w[HORAS - k..].iter().map(|x| x / s).collect::<Vec<f64>>()
    };
    let ocho: [f64; 8] = reparto(8).try_into().unwrap_or([0.125; 8]);
    let cuatro: [f64; 4] = reparto(4).try_into().unwrap_or([0.25; 4]);
    let estado: [f64; 4] = std::array::from_fn(|i| z[HORAS - 4 + i]);
    let agitacion = (corta.sqrt() / larga.sqrt().max(1e-5)).clamp(0.05, 20.0);
    let ultimo = r[HORAS - 1];
    [
        t_re,
        LandauerThermodynamicEngine::default()
            .evaluate(&ocho, agitacion, ultimo.abs())
            .info_entropy_bits,
        VoiculescuFreeProbabilityEngine::default()
            .evaluate(&reparto(16))
            .kappa_2,
        AharonovBergmannLebowitzEngine::default()
            .evaluate_weak_measurement(&estado, &estado, &cuatro)
            .weak_value_aw,
        QuantumBehavioralFieldEngine::new().evaluate_prospect_value(ultimo),
        hurst,
        yukawa,
    ]
}

/// Las [`MEDIDAS`] de cada moneda, o `None` si le faltan datos. `ultima_ms` es la apertura de la última
/// vela cerrada.
pub fn medidas(velas: &[Velas], ultima_ms: u64) -> Vec<Option<[f64; MEDIDAS]>> {
    let x: Vec<_> = velas.iter().map(propias).collect();
    let vivas = x.iter().flatten().count().max(1) as f64;
    let mercado = DEL_MERCADO.map(|i| x.iter().flatten().map(|m| m[i]).sum::<f64>() / vivas);
    // el modelo aprendió con la hora de cierre: lunes 0; la hora se da en tramos de cuatro
    let horas = ultima_ms / 3_600_000 + 1;
    let (dia, hora) = ((horas / 24 + 3) % 7, horas % 24);
    x.into_iter()
        .map(|m| {
            m.map(|m| {
                let mut y = [0.0; MEDIDAS];
                y[..PROPIAS].copy_from_slice(&m[..PROPIAS]);
                y[PROPIAS..PROPIAS + 7].copy_from_slice(&mercado);
                (0..6).for_each(|d| y[PROPIAS + 7 + d] = f64::from(u8::from(dia == d as u64)));
                (0..5).for_each(|h| {
                    y[PROPIAS + 13 + h] = f64::from(u8::from(hora == 4 * (h as u64 + 1)))
                });
                y[PROPIAS + 18..].copy_from_slice(&m[PROPIAS..]);
                y
            })
        })
        .collect()
}

/// Movimiento típico por hora que se espera de cada moneda en las 24 horas siguientes, en tanto por uno.
/// `None` si a la moneda le faltan datos.
pub fn prevision(velas: &[Velas], ultima_ms: u64) -> Vec<Option<f64>> {
    let suma = |m: [f64; MEDIDAS]| {
        let x = m.iter().zip(&PESOS).map(|(a, b)| a * b).sum::<f64>() + PESOS[MEDIDAS];
        x.is_finite().then(|| x.exp())
    };
    medidas(velas, ultima_ms)
        .into_iter()
        .map(|m| m.and_then(suma))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    type Moneda = [Vec<f64>; 6];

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
                        azar() - 0.5,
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
                flujo: &m[4],
                prima: &m[5],
            })
            .collect()
    }

    /// Acierta la escala con un mercado cuya respuesta se sabe, y ordena bien las monedas.
    #[test]
    fn preve_lo_que_se_mueve_cada_una() {
        let m = mercado(5);
        let p: Vec<f64> = prevision(&velas(&m), 0).into_iter().flatten().collect();
        assert_eq!(p.len(), 5);
        for (i, p) in p.iter().enumerate() {
            let verdad = 0.003 * (i + 1) as f64;
            assert!(
                (0.6..1.6).contains(&(p / verdad)),
                "moneda {i}: {p}, y es {verdad}"
            );
        }
        assert!(p.windows(2).all(|w| w[0] < w[1]), "{p:?}");
    }

    #[test]
    fn un_susto_sube_la_prevision() {
        let mut m = mercado(5);
        let antes = prevision(&velas(&m), 0);
        for t in HORAS - 3..HORAS {
            for q in 0..3 {
                m[0][q][t] *= if t % 2 == 0 { 1.05 } else { 0.95 };
            }
            m[0][3][t] *= 10.0;
        }
        let despues = prevision(&velas(&m), 0);
        assert!(
            despues[0] > antes[0].map(|p| p * 1.1),
            "{antes:?} {despues:?}"
        );
    }

    /// Los seis algoritmos dicen algo distinto de cada moneda y el modelo los usa.
    #[test]
    fn los_seis_algoritmos_cuentan() {
        let m = mercado(3);
        let x: Vec<_> = medidas(&velas(&m), 0).into_iter().flatten().collect();
        for k in MEDIDAS - DORMIDAS..MEDIDAS {
            assert!(x.iter().all(|x| x[k].is_finite()));
            assert!(
                x[0][k] != x[1][k] && x[1][k] != x[2][k],
                "medida {k}: {}",
                x[0][k]
            );
            assert!(PESOS[k] != 0.0);
        }
    }

    #[test]
    fn sin_datos_no_hay_prevision() {
        let mut m = mercado(3);
        m[1][0][..100].fill(f64::NAN);
        m[2][0][HORAS - 1] = f64::NAN;
        let mut v = velas(&m);
        let p = prevision(&v, 0);
        assert!(p[0].is_some() && p[1].is_none() && p[2].is_none());
        v[0].flujo = &m[0][4][1..];
        assert!(prevision(&v, 0)[0].is_none(), "una serie corta");
        assert!(prevision(&[], 0).is_empty());
    }

    /// Lunes 5 de enero de 1970, última vela la de las 3: cierra a las 4.
    #[test]
    fn el_dia_y_la_hora() {
        let m = mercado(1);
        let y = medidas(&velas(&m), (4 * 24 + 3) * 3_600_000)[0].unwrap();
        assert_eq!(
            y[PROPIAS + 7..PROPIAS + 18],
            [1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0.]
        );
    }
}
