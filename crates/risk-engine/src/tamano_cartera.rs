//! Módulo para risk-engine. Cálculo al cierre del día, fuera del envío de órdenes.
//! Cada rendimiento es neto por unidad de capital de la cartera base (g = 1).
//! Solo días fuera de muestra ya disponibles, en orden. NaN corta la serie.

use crate::cramer_lundberg::EstimadorSiniestros;
use crate::drawdown::{drawdown_de_falsacion, ALFA_FALSACION, FRACCION_KELLY_MAXIMA};
use crate::ville_e_process::VilleEProcess;

const BLOQUE: usize = 20;
const CAMINOS: usize = 20_000;
const SEMILLA: u64 = 20_261_224;

/// Caída desde pico y probabilidad anual en (0, 1). El margen se expresa en g.
/// Solo None (archivo ausente) conserva el tamaño anterior, siempre sujeto al margen.
/// Con archivo vacío, inválido o evidencia insuficiente devuelve cero.
pub fn multiplicador(
    rendimientos: Option<&[f64]>,
    caida_maxima: f64,
    probabilidad_maxima: f64,
    limite_margen: f64,
) -> f64 {
    if !limite_margen.is_finite() || limite_margen <= 0.0 {
        return 0.0;
    }
    let Some(datos) = rendimientos else {
        return 1.0_f64.min(limite_margen);
    };
    elegir(datos, caida_maxima, probabilidad_maxima, limite_margen, 1.0)
        .filter(|g| g.is_finite() && *g > 0.0)
        .unwrap_or(0.0)
        .min(limite_margen)
}

fn elegir(datos: &[f64], caida: f64, prob: f64, margen: f64, incertidumbre: f64) -> Option<f64> {
    if !(caida > 0.0 && caida < 1.0 && prob > 0.0 && prob < 1.0) {
        return None;
    }
    // Banda unilateral uniforme para el error de Monte Carlo al buscar g.
    let error_mc = (-ALFA_FALSACION.ln() / (2 * CAMINOS) as f64).sqrt();
    if prob <= error_mc {
        return None;
    }
    let mut evidencia = VilleEProcess::new(ALFA_FALSACION).ok()?;
    let mut siniestros = EstimadorSiniestros::new();
    let mut ventanas: Vec<&[f64]> = Vec::new();
    let mut suma = 0.0;
    let mut peor = 0.0_f64;
    let mut cubiertos = 0;
    for tramo in datos.split(|r| r.is_nan()) {
        for &r in tramo {
            if !r.is_finite() || r <= -1.0 {
                return None;
            }
            suma += r;
            peor = peor.min(r);
            evidencia.update(r);
        }
        if tramo.len() >= BLOQUE {
            cubiertos += tramo.len();
            ventanas.extend(tramo.windows(BLOQUE));
        }
        // El error de R no admite contar 20 veces el mismo día como independiente.
        for bloque in tramo.rchunks_exact(BLOQUE).rev() {
            siniestros.observar(bloque.iter().sum());
        }
    }
    if !(suma.is_finite() && suma > 0.0 && evidencia.e_value.is_finite())
        || evidencia.is_exhausted()
    {
        return None;
    }
    // Referencia aditiva a origen fijo. Sin R inferior positivo no hay apuesta.
    let r = siniestros.lundberg_lcb(1.645 * incertidumbre)?;
    let perdida = EstimadorSiniestros::margen_de_cota(r, prob)?;
    let techo_lineal = caida / perdida;
    let sumas: Vec<f64> = ventanas.iter().map(|b| b.iter().sum()).collect();
    let m = sumas.len() as f64;
    let media_bloque = sumas.iter().sum::<f64>() / m;
    let varianza = sumas
        .iter()
        .map(|s| (s - media_bloque).powi(2))
        .sum::<f64>()
        / m;
    let error = (varianza / (BLOQUE * cubiertos) as f64).sqrt();
    let media = suma / evidencia.count as f64 - incertidumbre * error;
    if !media.is_finite() || media <= 0.0 {
        return None;
    }
    // La media de las ventanas solapadas da menos peso a los días de los extremos.
    let descuento = media_bloque / BLOQUE as f64 - media;
    let bloques: Vec<[f64; BLOQUE]> = ventanas
        .iter()
        .map(|b| std::array::from_fn(|i| b[i] - descuento))
        .collect();
    let optimo = maximo_log(&bloques)?;
    // También protege un día adverso aislado que no entre en ninguna ventana.
    let peor_dia = peor.min(peor - descuento);
    if peor_dia >= 0.0 {
        return None;
    }
    let techo = margen
        .min(techo_lineal)
        .min(FRACCION_KELLY_MAXIMA * optimo)
        .min(-1.0 / peor_dia * (1.0 - f64::EPSILON));
    if !techo.is_finite() || techo <= 0.0 {
        return None;
    }
    let admisible = |g: f64| {
        drawdown_de_falsacion(g / optimo, prob) <= caida
            && frecuencia_de_caida(&bloques, g, caida) + error_mc <= prob
    };
    if admisible(techo) {
        return Some(techo);
    }
    // Para todo intervalo, la suma de log(1+g*r) es cóncava y vale cero en g=0.
    // Cruzar un umbral negativo persiste al aumentar g. Se repiten los sorteos.
    let (mut bajo, mut alto) = (0.0, techo);
    for _ in 0..32 {
        let g = (bajo + alto) / 2.0;
        if admisible(g) {
            bajo = g;
        } else {
            alto = g;
        }
    }
    Some(bajo)
}

// La búsqueda de optimal_ergodic_fraction está limitada a [0.001, 0.25].
// Para g libre basta el signo de la derivada del log en TODAS las ventanas.
fn maximo_log(bloques: &[[f64; BLOQUE]]) -> Option<f64> {
    let peor = bloques.iter().flatten().copied().fold(0.0_f64, f64::min);
    if peor >= 0.0 || !(-1.0 / peor).is_finite() {
        return None;
    }
    let (mut bajo, mut alto) = (0.0, -1.0 / peor);
    for _ in 0..48 {
        let g = (bajo + alto) / 2.0;
        let pendiente: f64 = bloques.iter().flatten().map(|&r| r / (1.0 + g * r)).sum();
        if pendiente > 0.0 {
            bajo = g;
        } else {
            alto = g;
        }
    }
    (bajo > 0.0).then_some(bajo)
}

#[derive(Default, Clone, Copy)]
struct Recorrido {
    total: f64,
    pico: f64,
    valle: f64,
    caida: f64,
}

fn resumir(incrementos: &[f64]) -> Recorrido {
    let mut b = Recorrido::default();
    for &x in incrementos {
        b.total += x;
        b.pico = b.pico.max(b.total);
        b.valle = b.valle.min(b.total);
        b.caida = b.caida.max(b.pico - b.total);
    }
    b
}

// SplitMix64, misma semilla y reducción de rango que generar_tabla.py.
fn sortear(estado: &mut u64, cantidad: usize) -> usize {
    *estado = estado.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = *estado;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((x ^ (x >> 31)) as u128 * cantidad as u128) >> 64) as usize
}

fn frecuencia_de_caida(bloques: &[[f64; BLOQUE]], g: f64, caida: f64) -> f64 {
    let mut largos = Vec::with_capacity(bloques.len());
    let mut cortos = Vec::with_capacity(4 * bloques.len());
    for bloque in bloques {
        let cambios = bloque.map(|r| (g * r).ln_1p());
        if !cambios.iter().all(|x| x.is_finite()) {
            return 1.0;
        }
        largos.push(resumir(&cambios));
        cortos.extend(cambios.as_chunks::<5>().0.iter().map(|c| resumir(c)));
    }
    let umbral = -(-caida).ln_1p();
    let mut estado = SEMILLA;
    let mut casos = 0_usize;
    for _ in 0..CAMINOS {
        let mut distancia = 0.0_f64;
        let mut cruzo = false;
        for j in 0..19 {
            let i = sortear(&mut estado, cortos.len());
            let b = if j == 18 { cortos[i] } else { largos[i / 4] };
            cruzo |= b.caida >= umbral || distancia - b.valle >= umbral;
            distancia = distancia.max(b.pico) - b.total;
        }
        casos += cruzo as usize;
    }
    casos as f64 / CAMINOS as f64
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn favorable() -> Vec<f64> {
        (0..2_000)
            .map(|i| if (i / BLOQUE) % 5 < 3 { 0.002 } else { -0.001 })
            .collect()
    }

    fn calcular(datos: &[f64]) -> f64 {
        multiplicador(Some(datos), 0.20, 0.05, 3.0)
    }

    #[test]
    fn sin_ventaja_no_apuesta() {
        assert_eq!(calcular(&[0.0; 800]), 0.0);
        assert_eq!(calcular(&[0.01, -0.01].repeat(500)), 0.0);
    }

    #[test]
    fn mas_incertidumbre_no_aumenta_el_tamano() {
        let datos = favorable();
        let mut anterior = f64::INFINITY;
        for u in [0.0, 0.5, 1.0, 1.25, 2.0, 5.0] {
            let g = elegir(&datos, 0.20, 0.05, 3.0, u).unwrap_or(0.0);
            assert!(g >= 0.0 && g <= anterior, "{u}: {g} > {anterior}");
            if u == 1.0 {
                assert!(g > 0.0);
            }
            anterior = g;
        }
        assert_eq!(anterior, 0.0);
    }

    #[test]
    fn manda_el_margen_incluso_por_debajo_del_piso_antiguo() {
        let datos = favorable();
        assert!(calcular(&datos) > 0.1);
        for limite in [0.0, 0.00001, 0.1] {
            assert_eq!(multiplicador(Some(&datos), 0.20, 0.05, limite), limite);
        }
    }

    #[test]
    fn un_hueco_no_se_convierte_en_cero_ni_une_rachas() {
        let datos = favorable();
        let mut con_hueco = datos.clone();
        con_hueco.push(f64::NAN);
        assert_eq!(calcular(&con_hueco), calcular(&datos));
        *con_hueco.last_mut().unwrap() = 0.0;
        assert_ne!(calcular(&con_hueco), calcular(&datos));
        let separados: Vec<_> = datos.iter().flat_map(|&r| [r, f64::NAN]).collect();
        assert_eq!(calcular(&separados), 0.0);
    }

    #[test]
    fn repeticion_exacta_y_semilla_compartida() {
        let mut estado = SEMILLA;
        assert_eq!(sortear(&mut estado, 4 * 864) / 4, 680);
        assert_eq!(sortear(&mut estado, 4 * 864) / 4, 808);
        let datos = favorable();
        let g = calcular(&datos);
        assert!(g > 0.0);
        assert_eq!(calcular(&datos).to_bits(), g.to_bits());
    }

    fn exigir_cero_en_perdedora(regla: impl Fn(&[f64]) -> f64) {
        // Nueve ganancias pequeñas no compensan la décima pérdida.
        let mut ciclo = [0.001; 10];
        ciclo[9] = -0.011;
        let datos = ciclo.repeat(100);
        assert!(datos.iter().sum::<f64>() < 0.0);
        assert_eq!(regla(&datos), 0.0, "apuesta en serie perdedora");
    }

    #[test]
    fn una_serie_perdedora_prohibe_cualquier_apuesta() {
        exigir_cero_en_perdedora(calcular);
    }

    #[test]
    #[should_panic(expected = "apuesta en serie perdedora")]
    fn el_mismo_control_detecta_un_mutante_que_apuesta() {
        exigir_cero_en_perdedora(|datos| calcular(datos).max(0.00001));
    }

    #[test]
    fn solo_el_archivo_ausente_conserva_el_tamano_base() {
        assert_eq!(multiplicador(None, 0.20, 0.05, 3.0), 1.0);
        assert_eq!(multiplicador(None, 0.20, 0.05, 0.4), 0.4);
        assert_eq!(calcular(&[]), 0.0);
        assert_eq!(calcular(&favorable()[..599]), 0.0);
        assert_eq!(calcular(&[0.001; 800]), 0.0); // Sin pérdida no se estima R.
    }

    #[test]
    fn sin_parametros_validos_o_resolucion_suficiente_no_apuesta() {
        let mut datos = favorable();
        for x in [-1.0, 0.0, 1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(multiplicador(Some(&datos), x, 0.05, 3.0), 0.0);
            assert_eq!(multiplicador(Some(&datos), 0.20, x, 3.0), 0.0);
        }
        assert_eq!(multiplicador(Some(&datos), 0.2, 0.05, f64::NAN), 0.0);
        assert_eq!(multiplicador(Some(&datos), 0.2, 1e-6, 3.0), 0.0);
        datos[0] = f64::INFINITY;
        assert_eq!(calcular(&datos), 0.0);
        datos[0] = -1.0;
        assert_eq!(calcular(&datos), 0.0);
    }

    #[test]
    fn la_caida_cruza_bloques_y_cuenta_desde_el_pico() {
        let mut bloque = [0.0; BLOQUE];
        bloque[0] = -0.12;
        bloque[5] = 0.5;
        bloque[19] = -0.12;
        // Cada bloque aislado cae 12 %, dos seguidos caen 22,56 % desde el pico.
        assert_eq!(frecuencia_de_caida(&[bloque], 1.0, 0.20), 1.0);
        assert_eq!(frecuencia_de_caida(&[bloque], 1.0, 0.23), 0.0);
    }

    #[test]
    fn el_optimo_es_un_multiplicador_y_no_una_fraccion_al_stop() {
        let mut bloque = [0.02; BLOQUE];
        bloque[10..].fill(-0.01);
        // 0.02/(1+0.02g) = 0.01/(1-0.01g).
        assert!((maximo_log(&[bloque]).unwrap() - 25.0).abs() < 1e-10);
    }
}
