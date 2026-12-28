//! Módulo para risk-engine. Cálculo al cierre del día, fuera del envío de órdenes.
//! Cada rendimiento es neto por unidad de capital de la cartera base (g = 1).
//! Solo días fuera de muestra ya disponibles, en orden. NaN corta la serie.
//!
//! La bolsa cerrada no va por días, sino por cierres: [`mejor_manera`] dice cuánto llevar en cada contrato y cuánta
//! palanca. El tamaño de una cartera se decide aquí y en ningún otro sitio.

use crate::cramer_lundberg::EstimadorSiniestros;
use crate::drawdown::{drawdown_de_falsacion, ALFA_FALSACION, FRACCION_KELLY_MAXIMA};
use crate::ville_e_process::VilleEProcess;

/// Los días, o los trozos de un cierre, que van juntos.
pub const BLOQUE: usize = 20;
const CAMINOS: usize = 20_000;
const SEMILLA: u64 = 20_261_224;
/// Un golpe que ningún cierre ha traído se cuenta una vez de cada tantas. En 1.043 fines de semana y fiestas, de 1999 a 2018,
/// el Nasdaq no bajó un 10 % ninguno: con un 95 % de confianza, pasa menos de tres veces de cada 1.043.
const UN_GOLPE_CADA: usize = 348;
/// Los cierres de verdad que pesan tanto como suponer que se cumple la mitad de lo simulado.
const CREE: f64 = 4.0;

/// Los cierres de la bolsa que hay en un año.
pub const CIERRES_AL_ANO: usize = 52;

/// Cuántos bloques hay en un año: 18 y cinco días, o las sesiones que digan.
#[derive(Clone, Copy, PartialEq)]
enum Anio {
    Dias,
    Sesiones(usize),
}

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

/// Una manera de llevar la bolsa cerrada y lo que da en cada cierre, en [`BLOQUE`] trozos iguales de tiempo. `golpe`, lo que
/// da en un cierre en el que todo cae un 10 % en dos horas: el peor de los que se han probado.
#[derive(Clone, Copy)]
pub struct Manera<'a> {
    pub cierres: &'a [[f64; BLOQUE]],
    pub golpe: &'a [f64; BLOQUE],
    /// Cuántas veces al año se lleva: cada una es otra ocasión de caer. [`CIERRES_AL_ANO`], o más si se opera más a menudo.
    pub al_ano: usize,
}

/// De varias maneras, la que más hace crecer la cuenta a la larga, y qué parte de ella usar, de 0 a 1. `cumple`, la parte de
/// lo que ganan de media esos cierres con la que se cuenta: la da [`lo_que_se_cumple`]. De eso se quita además un error
/// típico, y los sustos se cuentan enteros. Nunca más de media apuesta de Kelly, ni tanto que al año haya más de un 5 % de
/// probabilidad de caer `caida_maxima` desde lo más alto. `None` si no se puede defender ninguna.
pub fn mejor_manera(
    maneras: &[Manera<'_>],
    cumple: f64,
    caida_maxima: f64,
) -> Option<(usize, f64)> {
    if !(0.0..=1.0).contains(&cumple) || !(caida_maxima > 0.0 && caida_maxima < 1.0) {
        return None;
    }
    let valora = |m: &Manera<'_>| {
        // Con uno solo no se sabe cuánto cambia de uno a otro
        let n = Some(m.cierres.len()).filter(|n| *n > 1)?;
        let sumas: Vec<f64> = m.cierres.iter().map(|c| c.iter().sum()).collect();
        let media = sumas.iter().sum::<f64>() / n as f64;
        let varia = sumas.iter().map(|s| (s - media).powi(2)).sum::<f64>() / (n as f64 - 1.0);
        // Si de media pierden no hay de qué desconfiar: quitar una parte de una pérdida la haría más pequeña
        let quita = ((1.0 - cumple) * media.max(0.0) + (varia / n as f64).sqrt()) / BLOQUE as f64;
        // Tantas veces cada cierre como hagan falta para que el golpe pese lo suyo
        let veces = ((UN_GOLPE_CADA + n / 2) / n).max(1);
        let golpes = ((n * veces + UN_GOLPE_CADA / 2) / UN_GOLPE_CADA).max(1);
        let bloques: Vec<_> = (m.cierres.iter())
            .flat_map(|c| std::iter::repeat_n(c, veces))
            .chain(std::iter::repeat_n(m.golpe, golpes))
            .map(|c| c.map(|r| r - quita))
            .collect();
        let peor = bloques.iter().flatten().copied().fold(0.0, f64::min);
        limitar(
            &bloques,
            peor,
            [caida_maxima, ALFA_FALSACION, 1.0],
            Anio::Sesiones(m.al_ano),
        )
    };
    (maneras.iter().enumerate())
        .filter_map(|(i, m)| valora(m).map(|(g, crece)| (i, g, crece)))
        .filter(|(_, g, crece)| *g > 0.0 && *crece > 0.0)
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(i, g, _)| (i, g))
}

/// Qué parte de lo simulado se cumple, de 0 a 1, con lo que dio cada cierre de verdad y lo que da simular ese mismo cierre.
/// Antes del primero se cuenta con la mitad, y suponerlo pesa como [`CREE`] cierres.
pub fn lo_que_se_cumple(de_verdad_y_simulado: &[(f64, f64)]) -> f64 {
    let suma = |f: fn(&(f64, f64)) -> f64| de_verdad_y_simulado.iter().map(f).sum::<f64>();
    let (juntos, simulado) = (suma(|(r, s)| r * s), suma(|(_, s)| s * s));
    if de_verdad_y_simulado.is_empty() {
        return 0.5;
    }
    let pesa = CREE * simulado / de_verdad_y_simulado.len() as f64;
    let cumple = (0.5 * pesa + juntos) / (pesa + simulado);
    if cumple.is_finite() {
        cumple.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn elegir(datos: &[f64], caida: f64, prob: f64, margen: f64, incertidumbre: f64) -> Option<f64> {
    if !(caida > 0.0 && caida < 1.0 && prob > 0.0 && prob < 1.0) {
        return None;
    }
    if prob <= error_del_sorteo() {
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
    // También protege un día adverso aislado que no entre en ninguna ventana.
    let peor_dia = peor.min(peor - descuento);
    let limites = [caida, prob, margen.min(techo_lineal)];
    limitar(&bloques, peor_dia, limites, Anio::Dias).map(|(g, _)| g)
}

/// Lo más que se puede poner con esos bloques y lo que crece así la cuenta en cada uno, en logaritmos. Los límites: la caída
/// desde lo más alto, la probabilidad de verla en un año, y el margen.
fn limitar(
    bloques: &[[f64; BLOQUE]],
    peor_dia: f64,
    [caida, prob, margen]: [f64; 3],
    anio: Anio,
) -> Option<(f64, f64)> {
    let error_mc = error_del_sorteo();
    let optimo = maximo_log(bloques)?;
    if peor_dia >= 0.0 {
        return None;
    }
    let techo = margen
        .min(FRACCION_KELLY_MAXIMA * optimo)
        .min(-1.0 / peor_dia * (1.0 - f64::EPSILON));
    if !techo.is_finite() || techo <= 0.0 {
        return None;
    }
    let admisible = |g: f64| {
        drawdown_de_falsacion(g / optimo, prob) <= caida
            && frecuencia_de_caida(bloques, g, caida, anio) + error_mc <= prob
    };
    let con = |g: f64| {
        let crece: f64 = bloques.iter().flatten().map(|r| (g * r).ln_1p()).sum();
        Some((g, crece / bloques.len() as f64))
    };
    if admisible(techo) {
        return con(techo);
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
    con(bajo)
}

/// Banda unilateral uniforme para el error de Monte Carlo al buscar g.
fn error_del_sorteo() -> f64 {
    (-ALFA_FALSACION.ln() / (2 * CAMINOS) as f64).sqrt()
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

fn frecuencia_de_caida(bloques: &[[f64; BLOQUE]], g: f64, caida: f64, anio: Anio) -> f64 {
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
    let caben = match anio {
        Anio::Dias => 18,
        Anio::Sesiones(n) => n,
    };
    let mut estado = SEMILLA;
    let mut casos = 0_usize;
    for _ in 0..CAMINOS {
        let mut distancia = 0.0_f64;
        let mut cruzo = false;
        for j in 0..caben + usize::from(anio == Anio::Dias) {
            let i = sortear(&mut estado, cortos.len());
            let b = if j == caben { cortos[i] } else { largos[i / 4] };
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
        let cae = |caida| frecuencia_de_caida(&[bloque], 1.0, caida, Anio::Dias);
        assert_eq!((cae(0.20), cae(0.23)), (1.0, 0.0));
        // En un año caben 18 bloques de días y cinco más, o 52 cierres: a uno malo de cada cien, 17 años de cada cien o 41
        let mut bloques = [[0.0; BLOQUE]; 100];
        bloques[3][0] = -0.5;
        let cae = |anio| frecuencia_de_caida(&bloques, 1.0, 0.4, anio);
        assert!((cae(Anio::Dias) - 0.168).abs() < 0.01);
        assert!((cae(Anio::Sesiones(CIERRES_AL_ANO)) - 0.407).abs() < 0.01);
        // Con cinco por semana son 260: 93 de cada cien años
        assert!((cae(Anio::Sesiones(260)) - 0.927).abs() < 0.01);
    }

    /// Treinta y un cierres que ganan de media `media`, unos más y otros menos, y que bajan `baja` a mitad de camino.
    fn cierres(media: f64, varia: f64, baja: f64) -> Vec<[f64; BLOQUE]> {
        let uno = |k: usize| {
            let gana = media + varia * ((k * 7 % 31) as f64 - 15.0) / 9.0;
            let mut c = [(gana + baja) / BLOQUE as f64; BLOQUE];
            c[9] -= baja;
            c
        };
        (0..31).map(uno).collect()
    }

    fn golpe(quita: f64) -> [f64; BLOQUE] {
        let mut c = [0.0; BLOQUE];
        c[7] = -quita;
        c
    }

    /// Lo que elige entre varias maneras, cada una con sus cierres y lo que quita el golpe.
    fn elige(
        maneras: &[(Vec<[f64; BLOQUE]>, f64)],
        cumple: f64,
        caida: f64,
    ) -> Option<(usize, f64)> {
        let golpes: Vec<_> = maneras.iter().map(|(_, quita)| golpe(*quita)).collect();
        let maneras: Vec<_> = (maneras.iter().zip(&golpes))
            .map(|((cierres, _), golpe)| Manera {
                cierres,
                golpe,
                al_ano: CIERRES_AL_ANO,
            })
            .collect();
        mejor_manera(&maneras, cumple, caida)
    }

    /// El caso que debe fallar: como ningún cierre ha perdido, no saber qué hacer y no poner nada.
    #[test]
    fn con_cierres_que_nunca_han_perdido_tambien_decide() {
        let ganan = cierres(0.2, 0.04, 0.02);
        assert!(ganan.iter().all(|c| c.iter().sum::<f64>() > 0.0));
        // Como si fueran días no se atreve: sin una racha mala no sabe medir la ruina
        let dias: Vec<_> = (ganan.iter())
            .flat_map(|c| c.iter().copied().chain([f64::NAN]))
            .collect();
        assert_eq!(multiplicador(Some(&dias), 0.6, 0.05, 1.0), 0.0);
        assert_eq!(elige(&[(ganan, 0.2)], 0.5, 0.6), Some((0, 1.0)));
        assert_eq!(elige(&[], 0.5, 0.6), None);
        assert_eq!(elige(&[(Vec::new(), 0.2)], 0.5, 0.6), None);
    }

    /// El caso que debe fallar: desconfiar de una pérdida hasta convertirla en ganancia. Lo vio el revisor de GitHub.
    #[test]
    fn con_cierres_que_pierden_no_pone_nada() {
        let siempre = vec![[-0.01; BLOQUE]; 31];
        for cumple in [0.0, 0.5, 1.0] {
            assert_eq!(elige(&[(siempre.clone(), 0.1)], cumple, 0.6), None);
            assert_eq!(
                elige(&[(cierres(-0.05, 0.04, 0.02), 0.1)], cumple, 0.6),
                None
            );
        }
    }

    /// El caso que debe fallar: elegir siempre la misma y con todo, se cumpla lo que se cumpla.
    #[test]
    fn cuanto_menos_se_cumple_menos_arriesga() {
        // La primera gana la mitad que la segunda y se mueve una cuarta parte
        let maneras = [
            (cierres(0.12, 0.02, 0.01), 0.1),
            (cierres(0.24, 0.08, 0.04), 0.3),
        ];
        let se_mueve = [0.02, 0.08];
        let pone = |cumple| elige(&maneras, cumple, 0.6).map_or(0.0, |(i, g)| g * se_mueve[i]);
        let pone: Vec<_> = (0..=20).map(|k| pone(k as f64 / 20.0)).collect();
        assert!(pone.is_sorted(), "{pone:?}");
        assert_eq!((pone[0], pone[20]), (0.0, 0.08));
        // Con poco, la tranquila
        assert!(pone.iter().any(|x| *x > 0.0 && *x <= 0.02), "{pone:?}");
        for mal in [f64::NAN, -0.1, 1.1] {
            assert_eq!(elige(&maneras, mal, 0.6), None);
            assert_eq!(elige(&maneras, 0.5, mal), None);
        }
    }

    /// El caso que debe fallar: creerse la mejor en los cierres vistos, aunque un golpe la deje en nada.
    #[test]
    fn el_golpe_que_no_ha_pasado_tambien_cuenta() {
        let con = |mucho| {
            let fuerte = (cierres(0.21, 0.04, 0.03), mucho);
            elige(&[fuerte, (cierres(0.2, 0.04, 0.03), 0.1)], 0.5, 0.6)
        };
        assert_eq!((con(0.1), con(0.95)), (Some((0, 1.0)), Some((1, 1.0))));
        // Una vez cada 348 cierres pasa más de un 5 % de los años: ese día tampoco se puede perder más de lo que se acepta
        let sola = [(cierres(0.2, 0.04, 0.03), 0.5)];
        let pone = |caida| elige(&sola, 0.5, caida).unwrap().1;
        assert!((0.4..0.62).contains(&pone(0.3)) && (0.9..1.0).contains(&pone(0.7)));
        // Con muchos más cierres que ésos, el golpe sigue pesando lo mismo
        let muchos: Vec<_> = (sola[0].0.iter().copied().cycle())
            .take(3 * UN_GOLPE_CADA)
            .collect();
        let con_muchos = elige(&[(muchos, 0.5)], 0.5, 0.3).unwrap().1;
        assert!((con_muchos / pone(0.3) - 1.0).abs() < 0.25, "{con_muchos}");
    }

    /// Lo mismo cinco veces por semana tiene cinco veces más ocasiones de caer. El caso que debe fallar: ponerle lo que a uno
    /// por semana. Lo vio el revisor de GitHub.
    #[test]
    fn cuantas_mas_veces_al_ano_menos_se_pone() {
        // Cierres que ganan poco y cambian mucho: ahí manda la caída de un año entero, y no el golpe
        let (cierres, golpe) = (cierres(0.05, 0.08, 0.05), golpe(0.1));
        let pone = |al_ano| {
            let m = Manera {
                cierres: &cierres,
                golpe: &golpe,
                al_ano,
            };
            mejor_manera(&[m], 0.5, 0.3).unwrap().1
        };
        let [una, cinco] = [CIERRES_AL_ANO, 5 * CIERRES_AL_ANO].map(pone);
        assert!(cinco > 0.0 && cinco < 0.7 * una, "{una} {cinco}");
    }

    #[test]
    fn lo_que_se_cumple_empieza_en_la_mitad_y_lo_dicen_los_cierres() {
        let cumple = |real, veces| lo_que_se_cumple(&vec![(real, 0.2); veces]);
        // Cuatro cierres que dan lo simulado pesan como la suposición
        for (real, veces, da) in [(0.2, 0, 0.5), (0.2, 4, 0.75), (0.1, 4, 0.5), (0.0, 4, 0.25)] {
            assert!((cumple(real, veces) - da).abs() < 1e-12, "{real} {veces}");
        }
        assert_eq!((cumple(-0.3, 4), cumple(0.9, 40)), (0.0, 1.0));
        // Un dato roto no es permiso para apostar
        assert_eq!(cumple(f64::NAN, 1), 0.0);
        assert_eq!(lo_que_se_cumple(&[(0.1, 0.0)]), 0.0);
    }

    #[test]
    fn el_optimo_es_un_multiplicador_y_no_una_fraccion_al_stop() {
        let mut bloque = [0.02; BLOQUE];
        bloque[10..].fill(-0.01);
        // 0.02/(1+0.02g) = 0.01/(1-0.01g).
        assert!((maximo_log(&[bloque]).unwrap() - 25.0).abs() < 1e-10);
    }
}
