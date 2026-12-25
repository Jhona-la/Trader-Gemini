//! Los algoritmos que estaban escritos y nadie usaba, puestos a mirar las velas de una hora de cada moneda. De los 67,
//! catorce dicen algo que las medidas de la cartera no saben (PREREGISTRO_DORMIDOS_SOBRE_SEIS.md): quince cifras.

use std::collections::VecDeque;
use strategy_core::cartera_mas::{o_cero, DORMIDAS};
use strategy_core::cartera_seis::Serie;

/// El volumen de las últimas `N` horas, cada una en su parte del total.
fn reparto<const N: usize>(v: &VecDeque<f64>) -> [f64; N] {
    let x: [f64; N] = std::array::from_fn(|i| v[v.len() - N + i] + 1e-9);
    let todo: f64 = x.iter().sum();
    x.map(|x| x / todo)
}

/// Quince cifras de catorce algoritmos que estaban escritos y nadie usaba, sobre las velas de una moneda. Llevan memoria:
/// se les pasa toda la serie y se apunta lo que dicen en cada hora de `cuando`, que va en orden.
pub fn dormidas(s: &Serie, cuando: &[usize]) -> Vec<[f64; DORMIDAS]> {
    use crate as g;
    use feature_engine as f;
    let mut sale = vec![[f64::NAN; DORMIDAS]; cuando.len()];
    // un cierre que falta vale lo que el anterior, tres horas como mucho
    let mut hueco = 4;
    let mut ultimo = f64::NAN;
    let c: Vec<f64> = (s.cierre.iter())
        .map(|&x| {
            if x > 0.0 {
                (ultimo, hueco) = (x, 0);
            } else {
                hueco += 1;
            }
            if hueco <= 3 {
                ultimo
            } else {
                f64::NAN
            }
        })
        .collect();
    let Some(ini) = c.iter().position(|x| x.is_finite()) else {
        return sale;
    };
    let mut nudo =
        f::chern_simons_witten_knot::ChernSimonsWittenKnotEngine::new(Default::default());
    let calor = f::landauer_bec_hopfield::LandauerThermodynamicEngine::default();
    let mut choque =
        g::riemann_burgers_shockwave::RiemannBurgersShockwaveEngine::new(Default::default());
    let mut escala = g::wheeler_dewitt_minisuperspace::WheelerDeWittMinisuperspaceEngine::new(
        Default::default(),
    );
    let mut rugosa =
        g::fractional_rough_volatility::FractionalRoughVolatilityEngine::new(Default::default());
    let libre = f::voiculescu_jarzynski_svgd::VoiculescuFreeProbabilityEngine::default();
    let mut gas = f::gross_pitaevskii_bec::GrossPitaevskiiBecEngine::new(Default::default());
    let suelo = f::cover_orabona_wfr_ville::GrossmanZhouKyleFloorEngine::new(1.0, 1.0);
    let mut infla = g::starobinsky_inflationary_attractor::StarobinskyInflationaryEngine::new(
        Default::default(),
    );
    let mut caos = g::srb_kolmogorov_entropy::SrbKolmogorovEntropyEngine::new(Default::default());
    let mut red = f::peps_hypergraph_ricci::PepsHypergraphRicciEngine::new(Default::default());
    let mut grupo =
        g::wilson_exact_renormalization::WilsonExactRenormalizationEngine::new(Default::default());
    let camino =
        g::feynman_path_integral_routing::FeynmanPathIntegralRoutingEngine::new(Default::default());
    let mut onda = g::kdv_soliton_dispersion::KdvSolitonDispersionEngine::new(Default::default());
    let (mut vv, mut vl, mut lvm, mut techo) = (1e-4f64, 1e-4f64, f64::NAN, 0.0f64);
    let mut volumenes = VecDeque::from([1.0; 32]);
    for t in ini + 1..c.len() {
        let r = (c[t] / c[t - 1]).ln();
        if !r.is_finite() || r.abs() > 0.7 {
            continue;
        }
        let o_cierre = |x: f64| if x > 0.0 { x } else { c[t] };
        let (alto, bajo) = (o_cierre(s.alto[t]), o_cierre(s.bajo[t]));
        let q = o_cero(s.volumen_usdt[t]);
        let sd = vv.sqrt().max(1e-5);
        let lv = q.max(1.0).ln();
        if !lvm.is_finite() {
            lvm = lv;
        }
        let vn = ((lv - lvm).clamp(-4.0, 4.0) / 2.0).exp();
        techo = techo.max(c[t]);
        volumenes.pop_front();
        volumenes.push_back(vn);
        let compra = 2.0 * s.compra_usdt[t] / if q > 0.0 { q } else { f64::NAN } - 1.0;
        let ofi = o_cero(compra).clamp(-1.0, 1.0);
        let obi = ((2.0 * c[t] - alto - bajo) / (alto - bajo).max(1e-12)).clamp(-1.0, 1.0);
        let sr = (sd / vl.sqrt().max(1e-5)).clamp(0.05, 20.0);
        let ancho = ((alto / bajo).ln().max(0.0) * 200.0).clamp(0.1, 50.0);
        let ms = t as u64 * 3_600_000;
        let k = libre.evaluate(&reparto::<32>(&volumenes));
        let dice = [
            nudo.update(obi, r, ancho, sd).khovanov_quantum_degree,
            calor
                .evaluate(&reparto(&volumenes), sr.max(0.05), r.abs())
                .info_entropy_bits,
            choque
                .evaluate_shockwave(ofi, obi, ancho * 1e-4, vn)
                .liquidity_density_at_front,
            escala.evaluate(vn, ofi, sd, 1.0).scale_factor_a,
            rugosa
                .update_and_evaluate(r, sd, ms)
                .rough_fractional_integral,
            k.kappa_4,
            gas.update(r, ofi, obi, ancho, sd).condensate_fraction,
            k.kappa_1,
            suelo.evaluate(c[t] / techo, 1.0, sd, r, vn).kyle_lambda,
            infla.evaluate(r, ofi, ancho, sr, 1.0).e_folding_estimate,
            caos.update_and_evaluate(c[t], ofi, sd, ancho, ms)
                .kolmogorov_sinai_entropy,
            red.update(r, ancho, ofi, vn, sd).ollivier_ricci_curvature,
            grupo
                .update_and_evaluate(r, ofi, sd, ms)
                .anomalous_dimension,
            camino.evaluate(vn, ofi, sr).action_mean,
            onda.update(r, ofi, ancho, sd).soliton_propagation_velocity,
        ];
        if let Ok(j) = cuando.binary_search(&t) {
            sale[j] = dice;
        }
        vv += (r * r - vv) / 168.0;
        vl += (r * r - vl) / 2160.0;
        lvm += (lv - lvm) / 720.0;
    }
    sale
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use strategy_core::cartera_seis::{HORAS, PLAZAS};

    #[test]
    fn dan_quince_cifras_y_no_miran_lo_que_viene_despues() {
        let mut x: u64 = 20_261_225;
        let mut azar = || {
            x = (x.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0 - 0.5
        };
        let mut v: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
        let mut p = 100.0f64;
        for _ in 0..HORAS {
            p *= (azar() * 0.02).exp();
            let q = 1e6 * (1.5 + azar());
            for (v, x) in
                v.iter_mut()
                    .zip([p, p * 1.003, p * 0.996, q, 1e3, q * (0.5 + 0.3 * azar())])
            {
                v.push(x);
            }
        }
        let mira = |v: &[Vec<f64>; 6]| {
            let s = Serie {
                cierre: &v[0],
                alto: &v[1],
                bajo: &v[2],
                volumen_usdt: &v[3],
                operaciones: &v[4],
                compra_usdt: &v[5],
                prima: &v[4],
                pago: &v[4],
                fuera: [&[]; PLAZAS],
                mas: Default::default(),
            };
            dormidas(&s, &[HORAS - 41, HORAS - 1])
        };
        let antes = mira(&v);
        assert!(antes.iter().flatten().all(|x| x.is_finite()), "{antes:?}");
        v.iter_mut().for_each(|v| v[HORAS - 40..].fill(1.0));
        let despues = mira(&v);
        assert_eq!(antes[0], despues[0]);
        assert_ne!(antes[1], despues[1]);
        assert_eq!(mira(&v), despues, "la misma serie, lo mismo");
    }
}
