//! Lo que pasa con cada moneda en otras plazas: cuánto más cara está allí que en Binance y cuánta atención recibe
//! frente a lo suyo normal. Reglas y prueba: PREREGISTRO_OTRAS_PLAZAS.md (Consejo, 25 dic 2026).
//!
//! Una vela por decisión, la que acaba de cerrar cuando se decide; `NaN` donde no hay.

use crate::cartera_seis::PASO;

/// Precio y volumen en la moneda de la plaza. Aquí, en Binance: precio y dólares de las últimas 24 horas.
pub type Vela = [f64; 2];

const DIA: usize = 24 / PASO;
const SEMANA: usize = 7 * DIA;
const MES: usize = 30 * DIA;
/// Cuántas velas hacen falta para medir una decisión.
pub const VELAS: usize = MES + DIA - 1;
/// Con menos monedas no se sabe cuánto es lo que se paga de más en toda la plaza.
const MINIMO: usize = 10;
/// Una diferencia mayor es otra moneda u otra escala, no una prima.
const OTRA: f64 = 0.7;

/// Cómo se llama en otra plaza lo que en Binance es `simbolo`, y cuántas hacen una de aquí: 1000PEPEUSDT son mil
/// PEPE. Comprobado moneda a moneda por Codex (20261225-0045-codex-otras-plazas).
pub fn nombre(simbolo: &str) -> Option<(&str, f64)> {
    let base = simbolo.strip_suffix("USDT")?;
    let juntas = [("1000000", 1e6), ("1000", 1e3), ("1M", 1e6)];
    let una = juntas
        .iter()
        .find_map(|(p, n)| Some((base.strip_prefix(p)?, *n)));
    Some(una.filter(|(b, _)| !b.is_empty()).unwrap_or((base, 1.0)))
}

/// Mercado de Upbit contra el won.
pub fn upbit(simbolo: &str) -> Option<(String, f64)> {
    let (b, n) = nombre(simbolo)?;
    let b = match b {
        "BTTC" => "BTT",
        "BEAMX" => "BEAM",
        _ => b,
    };
    Some((format!("KRW-{b}"), n))
}

/// Producto de Coinbase contra el dólar.
pub fn coinbase(simbolo: &str) -> Option<(String, f64)> {
    let (b, n) = nombre(simbolo)?;
    let b = match b {
        "CELO" => "CGLD",
        "DYDX" => "COSMOSDYDX",
        // Nombres nuevos de 2026, comprobados por precio el 23 de diciembre
        "BEAMX" => "BEAM",
        "JUP" => "JUPITER",
        "LIT" => "LIGHTER",
        _ => b,
    };
    Some((format!("{b}-USD"), n))
}

/// Si se puede mirar la vela que cierra en ese segundo. Cuando nadie operó en la primera hora de una semana o de un
/// mes, Coinbase da en su lugar la vela de la semana o del mes entero, con su cierre y su volumen (Codex, 25 dic
/// 2026: NEAR, LIT). En el pasado eso es saber lo que va a venir. Las primeras cuatro horas de cada lunes y de cada
/// día 1 no se miran nunca allí, ni al aprender ni al operar.
pub fn se_mira(plaza: usize, cierra: u64) -> bool {
    let abre = cierra.saturating_sub(PASO as u64 * 3600);
    let dia = abre / 86_400;
    let lunes = dia % 7 == 4; // el 1 de enero de 1970 fue jueves
    plaza != 1 || !abre.is_multiple_of(86_400) || !lunes && dia_del_mes(dia) != 1
}

fn dia_del_mes(dias: u64) -> u64 {
    fecha(dias).2
}

/// Año, mes y día, contando los días desde el 1 de enero de 1970 (Hinnant, «days_from_civil» al revés).
pub(crate) fn fecha(dias: u64) -> (u64, u64, u64) {
    let (era, doe) = ((dias + 719_468) / 146_097, (dias + 719_468) % 146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let mes = if mp < 10 { mp + 3 } else { mp - 9 };
    let ano = yoe + era * 400 + u64::from(mes <= 2);
    (ano, mes, doy - (153 * mp + 2) / 5 + 1)
}

/// Media de lo que hay en las últimas `k` velas hasta `t`, si hay al menos `min`.
fn media(x: &[f64], t: usize, k: usize, min: usize) -> f64 {
    let ventana = x.get((t + 1).saturating_sub(k)..=t).unwrap_or(&[]);
    let (s, n) =
        (ventana.iter().filter(|v| v.is_finite())).fold((0.0, 0), |(s, n), v| (s + v, n + 1));
    if n >= min {
        s / n as f64
    } else {
        f64::NAN
    }
}

/// Logaritmo de lo que lo tiene.
fn ln(x: f64) -> f64 {
    let l = x.ln();
    if l.is_finite() {
        l
    } else {
        f64::NAN
    }
}

/// Todas las monedas en una plaza.
pub struct Plaza {
    /// Por moneda, cuánto se aparta su precio del de Binance, en logaritmo y quitado lo que es de todas.
    aparte: Vec<Vec<f64>>,
    /// Por moneda, el volumen de 24 horas entre el de Binance, en logaritmo.
    parte: Vec<Vec<f64>>,
}

impl Plaza {
    /// `alli` y `aqui`, una moneda detrás de otra y con las mismas decisiones. Vacía la que no está.
    pub fn nueva(alli: &[&[Vela]], aqui: &[&[Vela]]) -> Self {
        let mut aparte: Vec<Vec<f64>> = (alli.iter().zip(aqui))
            .map(|(a, b)| a.iter().zip(*b).map(|(a, b)| ln(a[0] / b[0])).collect())
            .collect();
        for t in 0..alli.iter().map(|x| x.len()).max().unwrap_or(0) {
            let mut hay: Vec<f64> = (aparte.iter())
                .filter_map(|d| d.get(t).copied())
                .filter(|d| d.is_finite())
                .collect();
            hay.sort_by(f64::total_cmp);
            let n = hay.len();
            let comun = if n >= MINIMO {
                0.5 * (hay[(n - 1) / 2] + hay[n / 2])
            } else {
                f64::NAN
            };
            for d in aparte.iter_mut().filter_map(|d| d.get_mut(t)) {
                *d -= comun;
                if d.abs() > OTRA {
                    *d = f64::NAN;
                }
            }
        }
        let parte = (alli.iter().zip(aqui))
            .map(|(a, b)| {
                let volumen: Vec<f64> = a.iter().map(|v| v[1]).collect();
                let dia = |t: usize| {
                    let hay = volumen[(t + 1).saturating_sub(DIA)..=t].iter();
                    media(&volumen, t, DIA, DIA / 2) * hay.filter(|v| v.is_finite()).count() as f64
                };
                (0..a.len()).map(|t| ln(dia(t) / b[t][1])).collect()
            })
            .collect();
        Self { aparte, parte }
    }

    /// Cuánto más cara está allí, en la media de un día.
    pub fn cara(&self, i: usize, t: usize) -> f64 {
        media(&self.aparte[i], t, DIA, DIA / 2)
    }

    /// Lo que ha cambiado eso en una semana.
    pub fn cambio(&self, i: usize, t: usize) -> f64 {
        t.checked_sub(SEMANA)
            .map_or(f64::NAN, |antes| self.cara(i, t) - self.cara(i, antes))
    }

    /// Cuánto se negocia allí respecto a su media de treinta días.
    pub fn atencion(&self, i: usize, t: usize) -> f64 {
        let ahora = self.parte[i].get(t).copied().unwrap_or(f64::NAN);
        ahora - media(&self.parte[i], t, MES, MES / 3)
    }

    /// Si lo que hay es de verdad la misma moneda: casi siempre vale lo mismo que en Binance.
    pub fn es_la_misma(&self, i: usize) -> bool {
        let mut d: Vec<_> = (self.aparte[i].iter())
            .filter(|d| d.is_finite())
            .map(|d| d.abs())
            .collect();
        d.sort_by(f64::total_cmp);
        let lejos = d.iter().filter(|d| **d > 0.1).count();
        !d.is_empty() && d[d.len() / 2] <= 0.05 && lejos * 10 <= d.len()
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const N: usize = 240;

    /// Doce monedas parecidas: allí valen 1.300 veces más, por el cambio, y se negocia la mitad.
    fn doce(cambia: impl Fn(usize, usize) -> Vela) -> (Vec<Vec<Vela>>, Vec<Vec<Vela>>) {
        let aqui: Vec<Vec<Vela>> = (0..12)
            .map(|i| {
                (0..N)
                    .map(|t| [10.0 + i as f64 + (t % 7) as f64 * 0.01, 1e6])
                    .collect()
            })
            .collect();
        let alli = (aqui.iter().enumerate())
            .map(|(i, x)| {
                let una = |(t, v): (usize, &Vela)| {
                    let [p, q] = cambia(i, t);
                    [v[0] * 1300.0 * p, v[1] * 0.5 / 6.0 * q]
                };
                x.iter().enumerate().map(una).collect()
            })
            .collect();
        (alli, aqui)
    }

    fn plaza(alli: &[Vec<Vela>], aqui: &[Vec<Vela>]) -> Plaza {
        let (a, b): (Vec<&[Vela]>, Vec<&[Vela]>) = (
            alli.iter().map(Vec::as_slice).collect(),
            aqui.iter().map(Vec::as_slice).collect(),
        );
        Plaza::nueva(&a, &b)
    }

    #[test]
    fn cada_plaza_la_llama_a_su_manera() {
        assert_eq!(upbit("1000PEPEUSDT"), Some(("KRW-PEPE".into(), 1e3)));
        assert_eq!(upbit("1000BTTCUSDT"), Some(("KRW-BTT".into(), 1e3)));
        assert_eq!(
            coinbase("1MBABYDOGEUSDT"),
            Some(("BABYDOGE-USD".into(), 1e6))
        );
        assert_eq!(coinbase("CELOUSDT"), Some(("CGLD-USD".into(), 1.0)));
        assert_eq!(coinbase("ZETAUSDT"), Some(("ZETA-USD".into(), 1.0)));
        assert_eq!(coinbase("JUPUSDT"), Some(("JUPITER-USD".into(), 1.0)));
        assert_eq!(coinbase("1INCHUSDT"), Some(("1INCH-USD".into(), 1.0)));
        assert_eq!(nombre("BTCUSDC"), None);
    }

    /// El caso que debe fallar: NEAR, 1 de septiembre de 2022 a las 00:00, daba el cierre de todo el mes.
    #[test]
    fn coinbase_no_se_mira_al_empezar_la_semana_ni_el_mes() {
        const HORA: u64 = 3600;
        let near = 1_661_990_400 + 4 * HORA; // jueves 1 de septiembre de 2022, la que cierra a las 04:00
        let lit = 1_687_132_800 + 4 * HORA; // lunes 19 de junio de 2023
        for t in [near, lit] {
            assert!(!se_mira(1, t) && se_mira(0, t));
            for otra in [t - 4 * HORA, t + 4 * HORA, t + 24 * HORA] {
                assert!(se_mira(1, otra), "{otra}");
            }
        }
        // de 2020 a 2027 hay 417 lunes y 96 días 1, y 15 caen a la vez
        let (desde, hasta) = (1_577_836_800 / 14_400, 1_830_297_600 / 14_400);
        let quitadas = (desde + 1..=hasta).filter(|k| !se_mira(1, k * 14_400));
        assert_eq!(quitadas.count(), 417 + 96 - 15);
        assert_eq!(
            [0, 30, 31, 58, 59, 11_016, 11_017].map(dia_del_mes),
            [1, 31, 1, 28, 1, 29, 1]
        );
    }

    #[test]
    fn el_cambio_de_moneda_no_cuenta_y_lo_de_cada_una_si() {
        // la 3 se paga un 2 % más desde hace dos días
        let (alli, aqui) = doce(|i, t| [if i == 3 && t >= N - 12 { 1.02 } else { 1.0 }, 1.0]);
        let p = plaza(&alli, &aqui);
        assert!(p.cara(0, N - 1).abs() < 1e-12);
        assert!((p.cara(3, N - 1) - 1.02f64.ln()).abs() < 1e-12);
        assert!((p.cambio(3, N - 1) - 1.02f64.ln()).abs() < 1e-12);
        assert!(
            p.cambio(3, SEMANA - 1).is_nan(),
            "sin una semana detrás no hay cambio"
        );
    }

    #[test]
    fn atencion_es_frente_a_lo_suyo_normal() {
        // la 5 negocia el doble el último día; la 6, siempre el doble
        let (alli, aqui) = doce(|i, t| {
            [
                1.0,
                if i == 6 || i == 5 && t >= N - DIA {
                    2.0
                } else {
                    1.0
                },
            ]
        });
        let p = plaza(&alli, &aqui);
        assert!(p.atencion(6, N - 1).abs() < 1e-12);
        // el último día trae 1, 2... 6 velas dobles de 6: su media de treinta días sube con ellas
        let sube: f64 = (1..=DIA).map(|k| (1.0 + k as f64 / DIA as f64).ln()).sum();
        let esperado = 2.0f64.ln() - sube / MES as f64;
        assert!((p.atencion(5, N - 1) - esperado).abs() < 1e-12);
    }

    /// El caso que debe fallar: si algo mirase una vela posterior, este puesto se movería.
    #[test]
    fn lo_que_viene_despues_no_mueve_nada() {
        let (alli, aqui) = doce(|i, t| {
            [
                1.0 + ((i * 7 + t * 3) % 11) as f64 * 1e-3,
                1.0 + ((i + t) % 5) as f64,
            ]
        });
        let mut otras = alli.clone();
        let t = N - 30;
        for x in &mut otras {
            for v in &mut x[t + 1..] {
                *v = [v[0] * 5.0, 0.0];
            }
        }
        let (a, b) = (plaza(&alli, &aqui), plaza(&otras, &aqui));
        for i in 0..12 {
            assert_eq!(a.cara(i, t), b.cara(i, t));
            assert_eq!(a.cambio(i, t), b.cambio(i, t));
            assert_eq!(a.atencion(i, t), b.atencion(i, t));
        }
    }

    #[test]
    fn huecos_otra_moneda_y_pocas_monedas() {
        let (mut alli, aqui) = doce(|_, _| [1.0, 1.0]);
        // la 1 es otra moneda; la 2 no cotiza allí; la 4 perdió cuatro de las seis últimas velas
        alli[1].iter_mut().for_each(|v| v[0] *= 3.0);
        alli[2].clear();
        alli[4][N - 4..].fill([f64::NAN; 2]);
        let p = plaza(&alli, &aqui);
        assert!(p.cara(1, N - 1).is_nan() && !p.es_la_misma(1));
        assert!(p.cara(2, N - 1).is_nan() && p.atencion(2, N - 1).is_nan() && !p.es_la_misma(2));
        assert!(p.cara(4, N - 1).is_nan() && p.atencion(4, N - 1).is_nan() && p.es_la_misma(4));
        assert!(p.es_la_misma(0));
        // con nueve monedas no se sabe qué parte es de todas
        assert!(plaza(&alli[3..], &aqui[3..]).cara(0, N - 1).is_nan());
    }
}
