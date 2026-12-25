//! ESTUDIO 2 · CARRIL E1 · CONTRATO PBO + SHARPE DEFLACTADO EN SOMBRA.
//!
//! Seis contratos rojo → verde de `pedido_E1.md` §4.2. Cada prueba lleva el
//! prefijo de su contrato (`c1_` … `c6_`). Anclas numéricas del diseño v2:
//! `.agent_tx/diagnostics/auditoria_perdidas/codex_app_compuerta_pbo_dsr_v2.md`
//! (abreviado «v2:LÍNEA»). Ninguna cifra de decisión del motor se fija aquí:
//! las cotas, conteos y cortes salen de funciones puras del núcleo; los números
//! literales son las anclas del diseño y sus tolerancias, o la forma de los
//! bancos sintéticos inyectados. Sólo bancos sintéticos: sin datos reales.

use std::cell::Cell;
use std::collections::BTreeSet;

use risk_engine::selection_stats::calibration::{
    ajustar_par, confirmar_par, cota_inferior_cp, cota_superior_cp, decidir_sombra,
    familias_minimas, geometria_minima, rejilla_reproducible, repartir_epsilon, BancoCalibracion,
    EstadoSombra, GeneradorDeterminista, GeometriaDiseno, ParCortes, ReplicaFamilia,
    M_MINIMO_DISENO, N_MINIMO_DISENO, PAR_REFERENCIA_SOMBRA, S_BLOQUES_DISENO,
};
use risk_engine::selection_stats::estudio2::*;
use risk_engine::selection_stats::{
    compute_moments, expected_max_sharpe, sharpe_std_error, ReturnMoments,
};

// --------------------------------------------------------------------------
// Fixtures sintéticas
// --------------------------------------------------------------------------

/// v2:167 — S=4, N=3, dos retornos 0,01(m−1) y 0,01(m+1) por bloque y columna.
const M_S4: [[f64; 3]; 4] = [
    [3.0, 1.0, -1.0],
    [3.0, 1.0, -1.0],
    [-1.0, 1.0, 3.0],
    [-1.0, 1.0, 3.0],
];
/// Variante favorable: la columna 0 domina en todos los bloques.
const M_FAVORABLE: [[f64; 3]; 4] = [
    [3.0, 1.0, -1.0],
    [3.0, 1.0, -1.0],
    [3.0, 1.0, -1.0],
    [3.0, 1.0, -1.0],
];
const IDS_S4: [u32; 3] = [10, 11, 12];

fn filas_tiempo(m: &[[f64; 3]; 4]) -> Vec<[f64; 3]> {
    let mut filas = Vec::new();
    for bloque in m {
        let mut a = [0.0; 3];
        let mut b = [0.0; 3];
        for j in 0..3 {
            a[j] = 0.01 * (bloque[j] - 1.0);
            b[j] = 0.01 * (bloque[j] + 1.0);
        }
        filas.push(a);
        filas.push(b);
    }
    filas
}

fn matriz_tiempo(m: &[[f64; 3]; 4]) -> MatrizRetornos {
    let filas = filas_tiempo(m);
    MatrizRetornos {
        datos: filas.iter().flat_map(|f| f.iter().copied()).collect(),
        filas: filas.len(),
        columnas: 3,
        orientacion: Orientacion::FilasSonTiempo,
    }
}

fn matriz_politicas(m: &[[f64; 3]; 4]) -> MatrizRetornos {
    let filas = filas_tiempo(m);
    let mut datos = Vec::new();
    for j in 0..3 {
        for f in &filas {
            datos.push(f[j]);
        }
    }
    MatrizRetornos {
        datos,
        filas: 3,
        columnas: filas.len(),
        orientacion: Orientacion::FilasSonPoliticas,
    }
}

fn banco(m: &[[f64; 3]; 4], id: u64) -> BancoSintetico {
    BancoSintetico {
        id,
        ids_politicas: IDS_S4.to_vec(),
        dias: (100..108).collect(),
        f_inicio: 200,
        cscv: matriz_tiempo(m),
        dsr: matriz_tiempo(m),
        ids_dsr: IDS_S4.to_vec(),
    }
}

fn entrada(b: BancoSintetico) -> EntradaSeleccion {
    EntradaSeleccion {
        banco_esperado: b.id,
        banco: b,
        s_bloques: 4,
        nominado: 10,
    }
}

fn cerca(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() < tol
}

/// v2:169 — caso de dependencia M=4, ρ̄=0,5, T=1000, SR=0,07, σ×=0,02, γ₃=0, γ₄=3.
fn entrada_dependencia(rho: f64, gamma4: f64) -> EntradaDsr {
    EntradaDsr {
        sr: 0.07,
        sigma_x: 0.02,
        m: 4,
        rho,
        t: 1000,
        gamma3: 0.0,
        gamma4,
    }
}

// --------------------------------------------------------------------------
// Contrato 1 · CSCV y orientación (v2:63-73, v2:167, v2:29)
// --------------------------------------------------------------------------

#[test]
fn c1_pbo_un_tercio_y_logits_ln3() {
    let r = cscv_pbo(&matriz_tiempo(&M_S4), &IDS_S4, 4).expect("CSCV del fixture S=4 válido");
    let ln3 = 3.0_f64.ln();
    assert_eq!(r.k_esperado, 6, "C(4,2) combinaciones dirigidas");
    assert_eq!(r.k_valido, 6);
    assert!(
        cerca(r.pbo_inclusivo, 1.0 / 3.0, 1e-12),
        "v2:167 PBO 1/3, medido {}",
        r.pbo_inclusivo
    );
    assert!(cerca(r.pbo_estricto, 1.0 / 3.0, 1e-12));
    let mut casos = 0;
    for sp in &r.splits {
        let extremo = sp.mascara_is == 0b0011 || sp.mascara_is == 0b1100;
        let esperado = if extremo { -ln3 } else { ln3 };
        assert!(
            cerca(sp.eval.logit, esperado, 1e-12),
            "split {:04b}: logit {} vs {}",
            sp.mascara_is,
            sp.eval.logit,
            esperado
        );
        if sp.mascara_is == 0b0011 {
            assert_eq!(
                sp.eval.ganador_id, 10,
                "IS bloques 1-2: gana la columna 0 y cae primera desde el peor"
            );
            assert_eq!(sp.eval.rango_oos, 1.0);
        }
        if sp.mascara_is == 0b1100 {
            assert_eq!(sp.eval.ganador_id, 12);
            assert_eq!(sp.eval.rango_oos, 1.0);
        }
        casos += 1;
    }
    assert_eq!(casos, 6, "recuento de splits no vacío");
}

#[test]
fn c1_orientacion_explicita_y_rechazo_de_la_incorrecta() {
    let directa = cscv_pbo(&matriz_tiempo(&M_S4), &IDS_S4, 4).expect("filas = tiempo");
    let traspuesta =
        cscv_pbo(&matriz_politicas(&M_S4), &IDS_S4, 4).expect("filas = políticas declarada");
    assert_eq!(
        directa, traspuesta,
        "la misma matriz con su orientación declarada da el mismo CSCV"
    );
    let mut mal = matriz_tiempo(&M_S4);
    mal.orientacion = Orientacion::FilasSonPoliticas;
    assert_eq!(
        cscv_pbo(&mal, &IDS_S4, 4),
        Err(CausaNd::GeometriaInvalida),
        "orientación incorrecta: rechazo explícito"
    );
}

#[test]
fn c1_rango_dos_de_tres_logit_cero_solo_inclusivo() {
    let ev = evaluar_split(&[1.0, 0.0, 0.0], &[0.5, 1.0, 0.0], &[1, 2, 3]).expect("split válido");
    assert_eq!(ev.ganador_id, 1);
    assert_eq!(ev.rango_oos, 2.0, "v2:167 ganador en rango 2 de tres");
    assert_eq!(ev.omega, 0.5);
    assert_eq!(ev.logit, 0.0);
    assert!(
        lambda_no_positivo(ev.rango_oos, 3, true),
        "logit 0 cuenta en el inclusivo"
    );
    assert!(
        !lambda_no_positivo(ev.rango_oos, 3, false),
        "logit 0 no cuenta en el estricto"
    );
}

#[test]
fn c1_rango_medio_empate_is_por_id_e_invariancia() {
    let medio =
        evaluar_split(&[1.0, 0.0, 0.0], &[0.5, 0.5, 0.0], &[1, 2, 3]).expect("split válido");
    assert_eq!(medio.rango_oos, 2.5, "rango medio en empate OOS");
    assert!(cerca(medio.omega, 2.5 / 4.0, 1e-15));
    let a = evaluar_split(&[1.0, 1.0, 0.0], &[0.0, 1.0, 2.0], &[7, 3, 5]).expect("empate IS");
    let b =
        evaluar_split(&[1.0, 1.0, 0.0], &[1.0, 0.0, 2.0], &[3, 7, 5]).expect("empate IS permutado");
    assert!(a.empate_is && b.empate_is);
    assert_eq!(
        a.ganador_id, 3,
        "desempate IS por ID ascendente, no por posición"
    );
    assert_eq!(b.ganador_id, 3);
    assert_eq!(a.rango_oos, b.rango_oos);
    // Permutación de columnas con ID fijo: mismo PBO y mismos ganadores por split.
    let base = cscv_pbo(&matriz_tiempo(&M_S4), &IDS_S4, 4).expect("base");
    let perm = [2usize, 0, 1];
    let mut mp = [[0.0; 3]; 4];
    for (k, fila) in M_S4.iter().enumerate() {
        for (j, &p) in perm.iter().enumerate() {
            mp[k][j] = fila[p];
        }
    }
    let ids_p = [IDS_S4[2], IDS_S4[0], IDS_S4[1]];
    let permutado = cscv_pbo(&matriz_tiempo(&mp), &ids_p, 4).expect("permutado");
    assert_eq!(base.pbo_inclusivo, permutado.pbo_inclusivo);
    for (x, y) in base.splits.iter().zip(permutado.splits.iter()) {
        assert_eq!(
            x.eval.ganador_id, y.eval.ganador_id,
            "split {:04b}",
            x.mascara_is
        );
    }
}

#[test]
fn c1_s16_da_12870_combinaciones_dirigidas() {
    let combos = combinaciones_dirigidas(16).expect("S=16");
    assert_eq!(combos.len(), 12_870, "v2:29 y v2:65: C(16,8) = 12 870");
    assert_ne!(combos.len(), 12_780, "errata histórica corregida");
    assert_eq!(combos.len() as u64, binomial(16, 8));
    assert_eq!(
        combinaciones_dirigidas(4).expect("S=4"),
        vec![0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100]
    );
    assert_eq!(
        combinaciones_dirigidas(5),
        Err(CausaNd::GeometriaInvalida),
        "S impar"
    );
    for s in [18, 30, 64] {
        assert_eq!(
            combinaciones_dirigidas(s),
            Err(CausaNd::GeometriaInvalida),
            "S={s} dejaría la compuerta sin acabar"
        );
    }
}

// --------------------------------------------------------------------------
// Contrato 2 · DSR publicado (v2:77-93, v2:168)
// --------------------------------------------------------------------------

const ANCLA_SR0: f64 = 0.113_172_001_9;
const ANCLA_Z: f64 = 1.283_816_036_5;
const ANCLA_DSR: f64 = 0.900_396_834_4;

fn caso_v2_168() -> (f64, f64, Result<Dsr, CausaNd>) {
    let (sr, sx) = a_escala_diaria(&EscalaAnual {
        sharpe_anual: 2.5,
        varianza_anual_sharpes: 0.5,
        dias_por_anio: 250.0,
    });
    (sr, sx, dsr_publicado(sr, sx, 100, 1250, -3.0, 10.0))
}

#[test]
fn c2_dsr_publicado_anclas_v2_168() {
    let (sr, sx, r) = caso_v2_168();
    assert!(
        cerca(sr, 2.5 / 250.0_f64.sqrt(), 1e-15),
        "Sharpe diario 2,5/√250"
    );
    assert!(
        cerca(sx, (0.5_f64 / 250.0).sqrt(), 1e-15),
        "σ× = √(0,5/250)"
    );
    let r = r.expect("DSR válido");
    assert!(
        cerca(r.sr0, ANCLA_SR0, 1e-8),
        "SR0 {} vs {}",
        r.sr0,
        ANCLA_SR0
    );
    assert!(cerca(r.z, ANCLA_Z, 1e-8), "z {} vs {}", r.z, ANCLA_Z);
    assert!(
        cerca(r.prob, ANCLA_DSR, 1e-7),
        "DSR {} vs {}",
        r.prob,
        ANCLA_DSR
    );
    assert_eq!(r.n, 100);
}

#[test]
fn c2_formula_privada_y_grados_de_libertad_divergen() {
    let (sr, sx, r) = caso_v2_168();
    let r = r.expect("DSR válido");
    assert!(
        cerca(r.z, ANCLA_Z, 1e-8),
        "la fórmula publicada reproduce el ancla"
    );
    // Grados de libertad mezclados: √T en lugar de √(T−1).
    let z_t = (sr - r.sr0) * 1250.0_f64.sqrt() / r.q.sqrt();
    assert!(
        !cerca(z_t, ANCLA_Z, 1e-8),
        "√T no reproduce el ancla: {z_t}"
    );
    // Fórmula privada heredada: escala = SE del ganador, no la dispersión transversal.
    let m = ReturnMoments {
        mean: sr,
        sd: 1.0,
        skewness: -3.0,
        kurtosis: 10.0,
        n: 1250,
    };
    let sr0_privado = expected_max_sharpe(100, sharpe_std_error(&m, sr));
    assert!(
        !cerca(sr0_privado, ANCLA_SR0, 1e-3),
        "SE del ganador como escala: {sr0_privado}"
    );
    // Escalas mezcladas: Sharpe anual con σ× diaria.
    let mezcla = dsr_publicado(2.5, sx, 100, 1250, -3.0, 10.0).expect("cálculo definido");
    assert!(
        !cerca(mezcla.prob, ANCLA_DSR, 1e-3),
        "anual con diaria: {}",
        mezcla.prob
    );
}

#[test]
fn c2_sr0_de_un_ensayo_es_cero_y_entradas_invalidas() {
    assert_eq!(sr0_esperado_max(1, 0.5), Ok(0.0), "v2:85 SR0(1) = 0");
    assert_eq!(sr0_esperado_max(0, 0.5), Err(CausaNd::GeometriaInvalida));
    assert_eq!(sr0_esperado_max(2, f64::NAN), Err(CausaNd::DatosNoFinitos));
    assert_eq!(
        dsr_publicado(0.1, 0.02, 4, 1, 0.0, 3.0),
        Err(CausaNd::MuestraInsuficiente),
        "T < 2"
    );
}

// --------------------------------------------------------------------------
// Contrato 3 · Momentos, q y dependencia (v2:77-97, v2:169)
// --------------------------------------------------------------------------

const ANCLA_Q_0004: f64 = 0.505_983_064_1;
const ANCLA_DSR_NEFF: f64 = 0.952_673_713_5;
const ANCLA_DSR_M: f64 = 0.938_888_172_7;

#[test]
fn c3_q_del_vector_0004() {
    let x = [0.0, 0.0, 0.0, 4.0];
    let m = momentos_pearson(&x).expect("momentos de Pearson");
    assert_eq!(m.t, 4);
    assert!(cerca(m.sr, 0.5, 1e-12), "v2:169 Sharpe 0,5");
    assert!(
        cerca(m.gamma3, 2.0 / 3.0_f64.sqrt(), 1e-12),
        "asimetría 2/√3"
    );
    assert!(cerca(m.gamma4, 7.0 / 3.0, 1e-12), "curtosis 7/3 sin piso");
    assert!(
        cerca(m.q_identidad, ANCLA_Q_0004, 1e-10),
        "q identidad {}",
        m.q_identidad
    );
    assert!(cerca(
        q_desde_momentos(m.sr, m.gamma3, m.gamma4),
        ANCLA_Q_0004,
        1e-10
    ));
    assert!(cerca(
        q_de_serie(&x).expect("q válido"),
        ANCLA_Q_0004,
        1e-10
    ));
    assert!(
        compute_moments(&x).is_none(),
        "la convención heredada no evalúa este vector"
    );
}

#[test]
fn c3_q_desplazado_es_nd_por_degeneracion() {
    let c = 2.0 * 3.0_f64.sqrt() - 1.0;
    let x = [c, c, c, 4.0 + c];
    let m = momentos_pearson(&x).expect("momentos definidos");
    assert!(
        m.q_identidad <= Q_TOLERANCIA,
        "q = 0 en aritmética exacta: {}",
        m.q_identidad
    );
    assert_eq!(
        q_de_serie(&x),
        Err(CausaNd::QDegenerado),
        "v2:169 N/D por degeneración"
    );
    assert_eq!(
        dsr_publicado(m.sr, 0.02, 4, 4, m.gamma3, m.gamma4),
        Err(CausaNd::QDegenerado)
    );
}

#[test]
fn c3_dependencia_neff_tres_y_rechazo_conjunto() {
    let ne = numero_efectivo(0.5, 4).expect("ρ̄ válida");
    assert!(cerca(ne.n_hat, 2.5, 1e-12));
    assert_eq!(ne.n_eff, 3, "v2:169 n_eff = 3");
    let r = evaluar_dsr(&entrada_dependencia(0.5, 3.0));
    let nominal = r.nominal.expect("DSR(M)");
    let efectivo = r.efectivo.expect("DSR(n_eff)");
    assert_eq!((nominal.n, efectivo.n), (4, 3));
    assert!(
        cerca(efectivo.prob, ANCLA_DSR_NEFF, 1e-7),
        "DSR(3) {}",
        efectivo.prob
    );
    assert!(
        cerca(nominal.prob, ANCLA_DSR_M, 1e-7),
        "DSR(4) {}",
        nominal.prob
    );
    assert_eq!(r.d, Some(nominal.prob), "d = min de ambos DSR");
    assert!(
        r.sensibilidad.is_none(),
        "γ₄ = 3: sin escenario de sensibilidad"
    );
    assert!(
        efectivo.prob > PAR_REFERENCIA_SOMBRA.dsr_min,
        "control: sólo el efectivo pasaría"
    );
    assert_eq!(
        decidir_dsr(&r, PAR_REFERENCIA_SOMBRA.dsr_min),
        EstadoConjunto::NoSupera,
        "rechazo bajo la referencia conjunta"
    );
}

#[test]
fn c3_correlacion_negativa_nominal_y_nd_conjunto() {
    let r = evaluar_dsr(&entrada_dependencia(-0.2, 3.0));
    let nominal = r.nominal.expect("diagnóstico nominal disponible");
    assert!(cerca(nominal.prob, ANCLA_DSR_M, 1e-7));
    assert_eq!(r.n_efectivo, Err(CausaNd::DependenciaNegativa));
    assert!(r.efectivo.is_none() && r.d.is_none());
    assert_eq!(
        decidir_dsr(&r, PAR_REFERENCIA_SOMBRA.dsr_min),
        EstadoConjunto::Nd(CausaNd::DependenciaNegativa)
    );
}

#[test]
fn c3_sensibilidad_a_curtosis_tres_cambia_el_resultado() {
    let r = evaluar_dsr(&entrada_dependencia(0.5, 2.0));
    let sens = r.sensibilidad.expect("γ₄ < 3: escenario Pearson 3");
    let d_emp = r.d.expect("d empírico");
    let d3 = sens
        .nominal
        .prob
        .min(sens.efectivo.expect("efectivo γ₄=3").prob);
    assert!(d_emp > d3, "curtosis menor eleva el DSR: {d_emp} vs {d3}");
    // Corte en el punto medio de los dos scores (regla de rejilla, v2:105).
    let d0 = 0.5 * (d_emp + d3);
    assert_eq!(
        decidir_dsr(&r, d0),
        EstadoConjunto::Nd(CausaNd::SensibilidadCurtosis)
    );
    let r3 = evaluar_dsr(&entrada_dependencia(0.5, 3.0));
    assert_eq!(
        decidir_dsr(&r3, d0),
        EstadoConjunto::NoSupera,
        "control con γ₄ = 3"
    );
    let d0_bajo = d3 - 0.5 * (d_emp - d3);
    assert_eq!(
        decidir_dsr(&r, d0_bajo),
        EstadoConjunto::Supera,
        "sin sensibilidad si ambos superan"
    );
}

#[test]
fn c3_rho_medio_exacto() {
    let x = [1.0, -1.0, 1.0, -1.0];
    let y = [1.0, 1.0, -1.0, -1.0];
    let mut datos = Vec::new();
    for t in 0..4 {
        datos.extend_from_slice(&[x[t], x[t], y[t]]);
    }
    let m = MatrizRetornos {
        datos,
        filas: 4,
        columnas: 3,
        orientacion: Orientacion::FilasSonTiempo,
    };
    let rho = rho_medio(&m).expect("ρ̄ definida");
    assert!(cerca(rho, 1.0 / 3.0, 1e-12), "(1 + 0 + 0)/3, medido {rho}");
    let una = MatrizRetornos {
        datos: x.to_vec(),
        filas: 4,
        columnas: 1,
        orientacion: Orientacion::FilasSonTiempo,
    };
    assert_eq!(rho_medio(&una), Err(CausaNd::UnSoloCandidato));
}

// --------------------------------------------------------------------------
// Contrato 4 · Identidad y cobertura (v2:57-61, v2:170)
// --------------------------------------------------------------------------

#[test]
fn c4_cada_combinacion_dirigida_una_sola_vez() {
    let combos = combinaciones_dirigidas(16).expect("S=16");
    let todas: u32 = (1 << 16) - 1;
    let unicas: BTreeSet<u32> = combos.iter().copied().collect();
    assert!(!combos.is_empty(), "recuento vacío no acredita nada");
    assert_eq!(unicas.len(), combos.len(), "sin repetidas");
    let mut casos = 0usize;
    for &is in &combos {
        let oos = !is & todas;
        assert_eq!(is.count_ones(), 8);
        assert_eq!(is & oos, 0, "IS y OOS disjuntos");
        assert_eq!(is | oos, todas, "OOS = complemento exacto");
        assert!(
            unicas.contains(&oos),
            "la orientación opuesta también se enumera"
        );
        casos += 1;
    }
    assert_eq!(casos as u64, binomial(16, 8));
}

#[test]
fn c4_cobertura_por_bloque_completa() {
    let cob = cobertura_de_bloques(16).expect("S=16");
    assert_eq!(cob.len(), 16);
    let total = binomial(16, 8);
    for (b, &veces) in cob.iter().enumerate() {
        assert_eq!(veces, binomial(15, 7), "bloque {b} en IS");
        assert_eq!(total - veces, binomial(15, 7), "bloque {b} en OOS");
    }
    assert_eq!(cob.iter().sum::<u64>(), 8 * total);
}

#[test]
fn c4_banco_valido_con_cobertura_completa() {
    let b = banco(&M_S4, 41);
    let cob = validar_banco(&b, 41, 4).expect("banco válido");
    assert_eq!(
        cob,
        Cobertura {
            dias: 8,
            bloques: 4,
            n: 3,
            m: 3,
            completa: true
        }
    );
    let rec = calcular_recibo(&entrada(b), None);
    assert_eq!(rec.cobertura, Ok(cob));
    let cscv = rec.cscv.expect("CSCV del banco");
    assert!(cerca(cscv.pbo_inclusivo, 1.0 / 3.0, 1e-12));
    assert!(rec.momentos.is_ok() && rec.sigma_x.is_ok() && rec.dsr.is_some());
}

#[test]
fn c4_causas_nd_especificas() {
    let base = banco(&M_S4, 41);
    let mut casos: Vec<(&str, BancoSintetico, u64, CausaNd)> = Vec::new();
    let mut b = base.clone();
    b.cscv.datos[4] = f64::NAN;
    casos.push(("dato no finito", b, 41, CausaNd::DatosNoFinitos));
    let mut b = base.clone();
    for f in 0..8 {
        b.cscv.datos[f * 3 + 1] = 0.01;
    }
    casos.push(("varianza degenerada", b, 41, CausaNd::VarianzaDegenerada));
    let mut b = base.clone();
    b.cscv = MatrizRetornos {
        datos: (0..8).map(|t| t as f64).collect(),
        filas: 8,
        columnas: 1,
        orientacion: Orientacion::FilasSonTiempo,
    };
    b.ids_politicas = vec![10];
    casos.push(("un candidato", b, 41, CausaNd::UnSoloCandidato));
    let mut b = base.clone();
    b.dias[7] = 108;
    casos.push(("hueco", b, 41, CausaNd::HuecoCalendario));
    let mut b = base.clone();
    b.f_inicio = 107;
    casos.push(("cruza F", b, 41, CausaNd::CruzaVentanaF));
    casos.push(("banco ajeno", base.clone(), 42, CausaNd::BancoAjeno));
    let mut n = 0usize;
    for (nombre, b, esperado, causa) in &casos {
        assert_eq!(validar_banco(b, *esperado, 4), Err(*causa), "{nombre}");
        let mut e = entrada(b.clone());
        e.banco_esperado = *esperado;
        let rec = calcular_recibo(&e, None);
        assert_eq!(rec.cscv, Err(*causa), "{nombre}: la causa llega al recibo");
        assert!(!rec.decision.promueve);
        n += 1;
    }
    let mut ajeno = entrada(base);
    ajeno.nominado = 99;
    assert_eq!(
        calcular_recibo(&ajeno, None).momentos,
        Err(CausaNd::CandidatoAjeno),
        "candidato ajeno"
    );
    n += 1;
    assert_eq!(n, 7, "recuento de causas N/D no vacío");
}

// --------------------------------------------------------------------------
// Contrato 5 · Calibración pura (v2:99-108, v2:48, v2:171)
// --------------------------------------------------------------------------

/// Banco sintético: nulo con PBO ∈ [0,4; 1) y d ∈ [0; 0,6); efecto con PBO ∈ [0; 0,05) y d ∈ [0,97; 1).
fn banco_calibracion(
    id: u64,
    semilla: u64,
    familia0: u64,
    b_nulo: usize,
    b_efecto: usize,
    sin_portadora: usize,
) -> BancoCalibracion {
    let mut g = GeneradorDeterminista::new(semilla);
    let nulo = (0..b_nulo)
        .map(|i| ReplicaFamilia {
            familia: familia0 + i as u64,
            pbo: 0.4 + 0.6 * g.siguiente_unitario(),
            d: 0.6 * g.siguiente_unitario(),
            porta_ventaja: false,
        })
        .collect();
    let efecto_pequeno = (0..b_efecto)
        .map(|i| ReplicaFamilia {
            familia: familia0 + (b_nulo + i) as u64,
            pbo: 0.05 * g.siguiente_unitario(),
            d: 0.97 + 0.03 * g.siguiente_unitario(),
            porta_ventaja: i >= sin_portadora,
        })
        .collect();
    BancoCalibracion {
        id,
        nulo,
        efecto_pequeno,
    }
}

const LIMITE_FP: f64 = 0.05; // v2:106 límite de falsa promoción
const PI_MIN: f64 = 0.80; // v2:105 propuesta para firma de Coordinación
const EPS_TOTAL: f64 = 0.05; // v2:106 propuesta de diseño

#[test]
fn c5_clopper_pearson_58_y_59_familias() {
    let u58 = cota_superior_cp(0, 58, 0.05).expect("cota 58");
    let u59 = cota_superior_cp(0, 59, 0.05).expect("cota 59");
    assert!(cerca(u58, 0.050_339, 5e-7), "v2:171 58 familias: {u58}");
    assert!(cerca(u59, 0.049_508, 5e-7), "v2:171 59 familias: {u59}");
    assert!(
        u58 > LIMITE_FP && u59 <= LIMITE_FP,
        "58 rebasa y 59 cumple el 5 %"
    );
    assert_eq!(familias_minimas(LIMITE_FP, 0.05, 10_000), Some(59));
    assert_eq!(cota_superior_cp(59, 59, 0.05), Ok(1.0), "U = 1 si x = B");
    assert_eq!(cota_inferior_cp(0, 59, 0.05), Ok(0.0), "L = 0 si x = 0");
    let l59 = cota_inferior_cp(59, 59, 0.05).expect("L todo éxito");
    assert!(
        cerca(l59, 0.05_f64.powf(1.0 / 59.0), 1e-9),
        "L(B,B) = ε^(1/B)"
    );
}

#[test]
fn c5_minimos_de_diseno() {
    let g = geometria_minima(16 * M_MINIMO_DISENO, N_MINIMO_DISENO).expect("mínimo exacto");
    assert_eq!(
        g,
        GeometriaDiseno {
            t: 16 * M_MINIMO_DISENO,
            s: S_BLOQUES_DISENO,
            m: M_MINIMO_DISENO,
            n: N_MINIMO_DISENO
        }
    );
    assert_eq!(
        (S_BLOQUES_DISENO, M_MINIMO_DISENO, N_MINIMO_DISENO),
        (16, 5, 12),
        "v2:48 T=16m, m≥5, N≥12"
    );
    assert_eq!(
        geometria_minima(16 * 4, 12),
        Err(CausaNd::MuestraInsuficiente),
        "m = 4"
    );
    assert_eq!(
        geometria_minima(81, 12),
        Err(CausaNd::GeometriaInvalida),
        "T no múltiplo de 16"
    );
    assert_eq!(
        geometria_minima(80, 11),
        Err(CausaNd::MuestraInsuficiente),
        "N = 11"
    );
}

#[test]
fn c5_sin_par_confirmado_nd_sin_promocion() {
    let sin_metricas = decidir_sombra(None, None, None);
    assert_eq!(
        sin_metricas.estado,
        EstadoSombra::Nd(CausaNd::SinParConfirmado)
    );
    assert!(!sin_metricas.promueve);
    let r = evaluar_dsr(&entrada_dependencia(0.5, 3.0));
    let d = decidir_sombra(None, Some(0.0), Some(&r));
    assert_eq!(
        d.estado,
        EstadoSombra::Nd(CausaNd::SinParConfirmado),
        "0,10/0,95 no acredita"
    );
    assert_eq!(
        d.referencia_diagnostica,
        Some(false),
        "diagnóstico frente a 0,10/0,95 sólo informativo"
    );
    assert!(!d.promueve);
    let rec = calcular_recibo(&entrada(banco(&M_FAVORABLE, 7)), None);
    assert_eq!(
        rec.decision.estado,
        EstadoSombra::Nd(CausaNd::SinParConfirmado)
    );
    assert!(!rec.decision.promueve);
}

#[test]
fn c5_ajuste_y_confirmacion_en_bancos_independientes() {
    let ajuste = banco_calibracion(1, 11, 1_000, 30, 30, 0);
    let rejilla = rejilla_reproducible(&ajuste, 20);
    assert!(!rejilla.is_empty());
    let aj = ajustar_par(&ajuste, &rejilla, LIMITE_FP, PI_MIN).expect("par ajustado");
    assert_eq!((aj.falsa_promocion, aj.potencia), (0.0, 1.0));
    assert_eq!(
        aj.par.pbo_max,
        1.0 / 20.0,
        "PBO más estricto de la rejilla k/K con potencia plena"
    );
    let max_nulo = ajuste.nulo.iter().map(|r| r.d).fold(f64::MIN, f64::max);
    let min_efecto = ajuste
        .efecto_pequeno
        .iter()
        .map(|r| r.d)
        .fold(f64::MAX, f64::min);
    assert!(aj.par.dsr_min > max_nulo && aj.par.dsr_min < min_efecto);
    let eps = repartir_epsilon(EPS_TOTAL, 2);
    assert!(cerca(eps, 0.025, 1e-15), "dos afirmaciones confirmatorias");
    let b = familias_minimas(LIMITE_FP, eps, 10_000).expect("B por escenario");
    assert!(cota_superior_cp(0, b, eps).expect("U") <= LIMITE_FP);
    assert!(cota_superior_cp(0, b - 1, eps).expect("U") > LIMITE_FP);
    let conf = banco_calibracion(2, 22, 50_000, b, b, 0);
    let pc = confirmar_par(&aj, &ajuste, &conf, eps, LIMITE_FP, PI_MIN).expect("par confirmado");
    assert_eq!(pc.par(), aj.par);
    assert_eq!(pc.bancos(), (1, 2));
    let (u, l) = pc.cotas();
    assert!(u <= LIMITE_FP && l >= PI_MIN, "U {u} L {l}");
    let r = evaluar_dsr(&entrada_dependencia(0.5, 3.0));
    let dec = decidir_sombra(Some(&pc), Some(0.0), Some(&r));
    assert!(matches!(dec.estado, EstadoSombra::Evaluado { .. }));
    assert!(
        !dec.promueve,
        "sombra: ni con par confirmado se promueve en E1"
    );
}

#[test]
fn c5_desempate_del_ajuste_y_caso_sin_par() {
    let ajuste = banco_calibracion(1, 11, 1_000, 30, 30, 0);
    let rejilla = [
        ParCortes {
            pbo_max: 1.0,
            dsr_min: 0.0,
        },
        ParCortes {
            pbo_max: 0.2,
            dsr_min: 0.6,
        },
        ParCortes {
            pbo_max: 0.1,
            dsr_min: 0.6,
        },
        ParCortes {
            pbo_max: 0.1,
            dsr_min: 0.7,
        },
        ParCortes {
            pbo_max: 0.0,
            dsr_min: 0.5,
        },
    ];
    let aj = ajustar_par(&ajuste, &rejilla, LIMITE_FP, PI_MIN).expect("par");
    assert_eq!(
        aj.par,
        ParCortes {
            pbo_max: 0.1,
            dsr_min: 0.7
        },
        "potencia, fp, PBO estricto y DSR estricto"
    );
    let sin_par = [
        ParCortes {
            pbo_max: 0.0,
            dsr_min: 0.5,
        },
        ParCortes {
            pbo_max: 1.0,
            dsr_min: 0.0,
        },
    ];
    assert_eq!(
        ajustar_par(&ajuste, &sin_par, LIMITE_FP, PI_MIN),
        Err(CausaNd::SinSolucionDeAjuste)
    );
}

#[test]
fn c5_par_congelado_que_falla_potencia_no_se_reajusta() {
    let ajuste = banco_calibracion(1, 11, 1_000, 30, 30, 0);
    let aj = ajustar_par(
        &ajuste,
        &rejilla_reproducible(&ajuste, 20),
        LIMITE_FP,
        PI_MIN,
    )
    .expect("par");
    let eps = repartir_epsilon(EPS_TOTAL, 2);
    let b = familias_minimas(LIMITE_FP, eps, 10_000).expect("B");
    let conf = banco_calibracion(2, 33, 60_000, b, b, b / 3);
    let rech = confirmar_par(&aj, &ajuste, &conf, eps, LIMITE_FP, PI_MIN)
        .expect_err("potencia insuficiente");
    assert_eq!(rech.causa, CausaNd::PotenciaNoConfirmada);
    assert_eq!(rech.par, aj.par, "el par congelado no cambia al fallar");
    assert!(rech.u_nulo.expect("U calculada") <= LIMITE_FP);
    assert!(rech.l_pequeno.expect("L calculada") < PI_MIN);
}

#[test]
fn c5_independencia_familias_unicas_y_58_familias() {
    let ajuste = banco_calibracion(1, 11, 1_000, 30, 30, 0);
    let aj = ajustar_par(
        &ajuste,
        &rejilla_reproducible(&ajuste, 20),
        LIMITE_FP,
        PI_MIN,
    )
    .expect("par");
    let mismo_id = banco_calibracion(1, 22, 50_000, 59, 59, 0);
    let solapado = banco_calibracion(2, 22, 1_010, 59, 59, 0);
    let mut repetida = banco_calibracion(2, 22, 50_000, 59, 59, 0);
    repetida.nulo[1].familia = repetida.nulo[0].familia;
    let corto = banco_calibracion(2, 22, 50_000, 58, 59, 0);
    let mut n = 0usize;
    for (nombre, conf, causa) in [
        ("mismo banco", mismo_id, CausaNd::BancosNoIndependientes),
        (
            "familias solapadas",
            solapado,
            CausaNd::BancosNoIndependientes,
        ),
        (
            "split contado como réplica",
            repetida,
            CausaNd::FamiliaRepetida,
        ),
        ("58 familias", corto, CausaNd::FalsaPromocionNoAcotada),
    ] {
        let rech = confirmar_par(&aj, &ajuste, &conf, 0.05, LIMITE_FP, PI_MIN).expect_err(nombre);
        assert_eq!(rech.causa, causa, "{nombre}");
        assert_eq!(rech.par, aj.par);
        n += 1;
    }
    assert_eq!(n, 4);
}

// --------------------------------------------------------------------------
// Contrato 6 · Paridad del adaptador sintético (v2:121, v2:172)
// --------------------------------------------------------------------------

struct FuenteFija(EntradaSeleccion);
impl FuenteSintetica for FuenteFija {
    fn entrada(&self) -> EntradaSeleccion {
        self.0.clone()
    }
}

struct ObservadorRegistro {
    recibidos: Vec<ReciboSeleccion>,
    respuesta: Result<(), FalloObservador>,
}
impl Observador for ObservadorRegistro {
    fn recibir(&mut self, recibo: &ReciboSeleccion) -> Result<(), FalloObservador> {
        self.recibidos.push(recibo.clone());
        self.respuesta
    }
}

struct LectorContado {
    accesos: Cell<usize>,
}
impl LectorVentanaF for LectorContado {
    fn leer(&self, _dia: u32) -> Option<f64> {
        self.accesos.set(self.accesos.get() + 1);
        None
    }
}

fn decision_vigente() -> DecisionVigente {
    DecisionVigente {
        nominado: Some(10),
        promueve: true,
        vetos: vec!["drawdown"],
        causas: vec!["c07_ruina"],
        fallback: Some(11),
        publicacion: Publicacion::Publicar(10),
    }
}

fn fuentes() -> Vec<(&'static str, FuenteFija)> {
    let mut hueco = banco(&M_S4, 41);
    hueco.dias[7] = 108;
    vec![
        ("favorable", FuenteFija(entrada(banco(&M_FAVORABLE, 40)))),
        ("adverso", FuenteFija(entrada(banco(&M_S4, 41)))),
        ("nd", FuenteFija(entrada(hueco))),
    ]
}

#[test]
fn c6_paridad_observador_desactivado_y_activado() {
    let lector = LectorContado {
        accesos: Cell::new(0),
    };
    let mut n = 0usize;
    let mut recibos = Vec::new();
    for (nombre, f) in fuentes() {
        let sin = adaptador_sombra(decision_vigente(), &f, None, None, &lector);
        let mut obs = ObservadorRegistro {
            recibidos: Vec::new(),
            respuesta: Ok(()),
        };
        let con = adaptador_sombra(decision_vigente(), &f, Some(&mut obs), None, &lector);
        assert_eq!(
            verificar_paridad(&sin.decision, &con.decision),
            Ok(()),
            "{nombre}"
        );
        assert_eq!(
            con.decision,
            decision_vigente(),
            "{nombre}: decisión vigente intacta"
        );
        assert!(
            sin.recibo.is_none(),
            "{nombre}: sin observador no se calcula nada"
        );
        let directo = calcular_recibo(&f.entrada(), None);
        assert_eq!(
            con.recibo.as_ref(),
            Some(&directo),
            "{nombre}: adaptador = núcleo directo"
        );
        assert_eq!(
            obs.recibidos,
            vec![directo.clone()],
            "{nombre}: un recibo entregado"
        );
        assert!(!directo.decision.promueve);
        recibos.push(directo);
        n += 1;
    }
    assert_eq!(n, 3);
    assert_eq!(lector.accesos.get(), 0, "F sellada: cero accesos");
    let pbo_fav = recibos[0].cscv.as_ref().map(|c| c.pbo_inclusivo);
    let pbo_adv = recibos[1].cscv.as_ref().map(|c| c.pbo_inclusivo);
    assert_eq!(pbo_fav, Ok(0.0), "recibo favorable");
    assert!(
        matches!(pbo_adv, Ok(p) if cerca(p, 1.0 / 3.0, 1e-12)),
        "recibo adverso"
    );
    assert_eq!(
        recibos[2].cobertura,
        Err(CausaNd::HuecoCalendario),
        "recibo N/D"
    );
}

#[test]
fn c6_observador_fallido_o_saturado_no_altera_la_decision() {
    let lector = LectorContado {
        accesos: Cell::new(0),
    };
    let f = FuenteFija(entrada(banco(&M_S4, 41)));
    let mut n = 0usize;
    for fallo in [FalloObservador::Fallido, FalloObservador::Saturado] {
        let mut obs = ObservadorRegistro {
            recibidos: Vec::new(),
            respuesta: Err(fallo),
        };
        let con = adaptador_sombra(decision_vigente(), &f, Some(&mut obs), None, &lector);
        assert_eq!(
            con.fallo_observador,
            Some(fallo),
            "el fallo queda registrado fuera de la decisión"
        );
        assert_eq!(con.decision, decision_vigente());
        assert!(con.recibo.is_some());
        n += 1;
    }
    assert_eq!(n, 2);
    assert_eq!(lector.accesos.get(), 0);
}

#[test]
fn c6_divergencia_controlada_aborta() {
    let dv = decision_vigente();
    assert_eq!(verificar_paridad(&dv, &dv), Ok(()));
    let mut casos: Vec<(&str, DecisionVigente)> = Vec::new();
    let mut d = dv.clone();
    d.nominado = Some(12);
    casos.push(("nominado", d));
    let mut d = dv.clone();
    d.promueve = false;
    casos.push(("promueve", d));
    let mut d = dv.clone();
    d.vetos.push("ruina");
    casos.push(("vetos", d));
    let mut d = dv.clone();
    d.causas.clear();
    casos.push(("causas", d));
    let mut d = dv.clone();
    d.fallback = None;
    casos.push(("fallback", d));
    let mut d = dv.clone();
    d.publicacion = Publicacion::Recargar;
    casos.push(("publicacion", d));
    let mut n = 0usize;
    for (campo, alterada) in &casos {
        assert_eq!(
            verificar_paridad(&dv, alterada),
            Err(Divergencia { campo }),
            "{campo}"
        );
        n += 1;
    }
    assert_eq!(n, 6);
}
