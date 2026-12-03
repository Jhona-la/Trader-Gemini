//! Contratos del observable Ricci-q en StatefulEngine (GLM 223, wiring del
//! núcleo del ciclo 221). Determinista (LCG propio), sin cambio de conducta
//! del engine: el observable se publica en frontera %64, NaN en warmup —
//! patrón σz/λ_KS/β_RG/D^α/LPPLS/FR.

use god_engine_core::stateful_engine::{RICCI_Q_FIJO, StatefulEngine};

/// LCG determinista (mismo generador de los contratos del 221).
fn lcg(estado: &mut u64) -> f64 {
    *estado = estado
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*estado >> 11) as f64) / (1u64 << 53) as f64
}

/// Aproximación determinista a una normal estándar (suma de 12 uniforms − 6).
fn normal(estado: &mut u64) -> f64 {
    (0..12).map(|_| lcg(estado)).sum::<f64>() - 6.0
}

/// Cambio A (r1): el precio vive en el LLAMADOR y continúa entre tandas (el
/// feed es UNA sola serie; sin retorno de empalme artificial dentro del
/// anillo). Reiniciar el precio en 100 entre tandas metía un salto (≈ −4,7 %
/// con estas semillas, unas 46σ) que entra en el anillo como un solo outlier y
/// lleva R a ≈ −2,6: la población deja de ser casi gaussiana. Devuelve los
/// precios alimentados para que la prueba reconstruya la MISMA ventana que
/// leyó el motor. Generador, semillas y número de ticks intactos.
fn feed_gaussiano(engine: &mut StatefulEngine, n: usize, semilla: u64, p: &mut f64) -> Vec<f64> {
    let mut e = semilla;
    let mut precios = Vec::with_capacity(n);
    for _ in 0..n {
        *p *= 1.0 + 0.001 * normal(&mut e);
        engine.process_tick(*p, 1.0, 0);
        precios.push(*p);
    }
    precios
}

fn feed_colas(engine: &mut StatefulEngine, n: usize, semilla: u64) {
    // Mezcla: normal suave + saltos gruesos (5% de los ticks, ±8σ):
    // población con colas EFECTIVAS mucho más pesadas que la gaussiana.
    let mut e = semilla;
    let mut p = 100.0_f64;
    for _ in 0..n {
        let z = normal(&mut e);
        let salto = if lcg(&mut e) < 0.05 { 8.0 * z } else { z };
        p *= 1.0 + 0.001 * salto;
        engine.process_tick(p, 1.0, 0);
    }
}

#[test]
fn glm223_warmup_nan_y_publicacion_en_frontera() {
    // Warmup: sin 600 retornos, el observable es NaN (ausencia honesta).
    let mut e1 = StatefulEngine::new();
    let mut p = 100.0_f64;
    let lote1 = feed_gaussiano(&mut e1, 599, 0x5EED11, &mut p);
    assert!(e1.ricci_q.is_nan(), "warmup: NaN, no cero");

    // Con el anillo lleno, la frontera %64 publica LO QUE FEATURE-ENGINE
    // DERIVA DE LA MISMA VENTANA (oráculo derivado del cableado) y ese valor
    // es el de la física del modelo: con q = 1.2 (ν = 9) la propia familia da
    // R = −(ν+3)/ν = −4/3; la métrica es model-relative y esta población
    // (suma de 12 uniformes, casi gaussiana y con colas algo más finas que el
    // modelo) la curva un poco más: R → −1.476 con N → ∞ (−1.455 para una
    // gaussiana exacta) y dispersión ≈ 0.057 con 600 muestras. La banda
    // (−1.75, −1.20) es ±5 SE alrededor de ese valor, no un rango a mano.
    let lote2 = feed_gaussiano(&mut e1, 64, 0x5EED12, &mut p); // cruza fronteras con anillo lleno

    // Esta población no es degenerada: el observable se publica. Sin esta
    // comprobación, un estimador que cerrase siempre en falso (Err ⇒ NaN)
    // pasaría el contrato por la rama fail-closed.
    assert!(
        e1.ricci_q.is_finite(),
        "con datos suficientes el observable se publica, no queda colgado en NaN"
    );

    // Reconstruccion de la ventana del motor con el mismo feed: los
    // retornos consecutivos de la serie son exactamente los del anillo
    // (stateful_engine.rs:948) y la frontera publicada es el ultimo
    // multiplo de 64 con el anillo lleno (stateful_engine.rs:1084-1095).
    let precios: Vec<f64> = [lote1, lote2].concat();
    let retornos: Vec<f64> = precios
        .windows(2)
        .map(|w| (w[1] - w[0]) / w[0])
        .collect();
    let ticks = precios.len();
    let frontera = (600..ticks)
        .rev()
        .find(|k| k % 64 == 0)
        .expect("frontera con anillo lleno");
    let ventana: Vec<f64> = retornos[frontera - 600..frontera].to_vec();
    // mu_hat y sigma_hat como el motor (stateful_engine.rs:1096-1107 en
    // 1dacc831): media muestral /600 y varianza muestral /599 sobre la
    // MISMA ventana de 600 retornos.
    let media = ventana.iter().sum::<f64>() / 600.0;
    let var = ventana
        .iter()
        .map(|r| (r - media) * (r - media))
        .sum::<f64>()
        / 599.0;
    let sigma = var.sqrt();
    match feature_engine::metrica_fisher_empirica::ricci_q_gaussiana(1.2, media, sigma, &ventana) {
        Ok(r) => {
            // Tolerancia por precision de f32: el motor guarda `r as f32`
            // (stateful_engine.rs:1121-1122), medio ULP de f32 = 2^-24 ~
            // 6e-8 rel; ademas la prueba suma mu/sigma y la metrica en orden
            // cronologico mientras el motor usa el orden del anillo (~1e-8
            // rel, medido por replica). 1e-5 cubre ambas con margen >100x y
            // sigue cazando cualquier error de cableado (ventana, mu/sigma o
            // q equivocados mueven R en decenas por ciento).
            let error = ((e1.ricci_q as f64 - r) / r).abs();
            assert!(
                error < 1e-5,
                "oraculo derivado: motor {} vs feature-engine {} (error relativo {})",
                e1.ricci_q,
                r,
                error
            );
            assert!(
                e1.ricci_q < -1.20 && e1.ricci_q > -1.75,
                "R de población casi gaussiana con q = 1.2: ≈ −1.48, obtenido {}",
                e1.ricci_q
            );
        }
        Err(_) => {
            // Con esta población el estimador no debe cerrar: la comprobación
            // de publicación de arriba ya falla si el motor propagó NaN (no la
            // quites por redundante). Si se llega aquí con el motor publicado,
            // el fallo es otro: el estimador cerró y el motor fabricó un valor
            // en vez de propagar NaN.
            assert!(
                e1.ricci_q.is_nan(),
                "fail-closed del estimador: NaN en el motor, no valor fabricado (obtenido {})",
                e1.ricci_q
            );
        }
    }
    // El mínimo de época sólo existe tras una época COMPLETA con datos.
    feed_gaussiano(&mut e1, 128, 0x5EED13, &mut p);
    if e1.ricci_q_min_epoca.is_finite() {
        assert!(e1.ricci_q_min_epoca <= e1.ricci_q || e1.ricci_q.is_nan());
    }
}

#[test]
fn glm223_conducta_invariante_bit_a_bit() {
    // Mismo feed ⇒ mismo observable, bit a bit (determinismo del anillo y
    // del estimador; el consumo del consejo exige reproducibilidad).
    let mut a = StatefulEngine::new();
    let mut b = StatefulEngine::new();
    // Cambio A: precio propio por motor, MISMO precio inicial 100.0: el feed
    // de a y b sigue siendo identico (una sola tanda por motor).
    let (mut pa, mut pb) = (100.0_f64, 100.0_f64);
    feed_gaussiano(&mut a, 900, 0xC0FFEE, &mut pa);
    feed_gaussiano(&mut b, 900, 0xC0FFEE, &mut pb);
    assert_eq!(a.ricci_q.to_bits(), b.ricci_q.to_bits());
    assert_eq!(a.ricci_q_min_epoca.to_bits(), b.ricci_q_min_epoca.to_bits());
}

#[test]
fn glm223_colas_efectivas_aplanan_la_geometria() {
    // LA SEÑAL DE RÉGIMEN (hipótesis §3.4×221): una población con colas
    // efectivas pesadas APLANA la geometría — |R(colas)| < |R(gaussiano)|.
    // Si este contrato falla, la hipótesis del observable queda REFUTADA y
    // el wiring se replantea (honestidad antes que señal decorativa).
    let mut g = StatefulEngine::new();
    let mut pg = 100.0_f64; // Cambio A: una sola tanda; arranca en 100.0 como siempre.
    feed_gaussiano(&mut g, 1200, 0x5EED21, &mut pg);
    let mut c = StatefulEngine::new();
    feed_colas(&mut c, 1200, 0x5EED22);
    assert!(
        g.ricci_q.is_finite() && c.ricci_q.is_finite(),
        "ambos regímenes publican (g={}, c={})",
        g.ricci_q,
        c.ricci_q
    );
    assert!(
        c.ricci_q.abs() < g.ricci_q.abs(),
        "colas efectivas deben aplanar: |R_colas|={} < |R_gauss|={}",
        c.ricci_q,
        g.ricci_q
    );
}

#[test]
fn glm223_q_fijo_dentro_del_rango_certificado() {
    // El núcleo 221 certifica (1, 5/3) abierto; el wiring debe respetarlo.
    assert!(RICCI_Q_FIJO > 1.0 && RICCI_Q_FIJO < 5.0 / 3.0);
}
