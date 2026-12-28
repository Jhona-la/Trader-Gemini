//! Escenario de marcas, no una predicción de las señales ni de los llenados.
use super::*;
use strategy_core::bolsa_cerrada::DE_GOLPE;

type Plaza = (String, f64, f64); // símbolo, nocional máximo en lotes y palanca efectiva

pub(super) fn estimar(h: &mut Hoja, c: &Cuenta, mut plazas: Vec<Plaza>) -> DatoLeido<()> {
    if plazas.len() < 2 {
        return Err("faltan contratos aptos para simular ambos lados");
    }
    // Antes los que más mantenimiento piden por dólar. Desempata el orden del catálogo.
    let coste =
        |(s, n, _): &Plaza| mantenimiento::margen(&c.tramos[s], *n).unwrap_or_default() / *n;
    plazas.sort_by(|a, b| coste(b).total_cmp(&coste(a)));
    let capital = c.patrimonio;
    let maximo = capital * BRUTO_MAXIMO;
    let parte = (1.0 + DE_GOLPE) / 2.0;
    // Dos grupos disjuntos. El último de cada grupo puede llevar una fracción
    // del nocional: así se mide exactamente la inclinación pedida, sin órdenes.
    let todo = plazas.iter().map(|p| p.1).sum::<f64>();
    let (mut bruto, mut suma, mut corte) = (0.0, 0.0, 0);
    for (i, p) in plazas.iter().enumerate().take(plazas.len() - 1) {
        suma += p.1;
        let posible = maximo.min(suma / parte).min((todo - suma) / (1.0 - parte));
        if posible > bruto {
            (bruto, corte) = (posible, i + 1);
        }
    }
    if bruto <= 0.0 || !bruto.is_finite() {
        return Err("no hay tamaño para el escenario");
    }
    h.anotar(
        true,
        format!(
            "Inclinación máxima de entrada · {:.0}% del total",
            100.0 * DE_GOLPE
        ),
    );
    h.anotar(
        bruto + 1e-8 >= maximo,
        format!(
            "Escenario {bruto:.2} USDT · objetivo {BRUTO_MAXIMO}× · hasta {EN_UNO}× por contrato"
        ),
    );
    for (titulo, fraccion, ambos) in [
        ("Subida conjunta", parte, false),
        ("Ambos lados pierden", parte, true),
        ("Todo en cortos", 1.0, false),
    ] {
        let mut cartera = vec![];
        let mut inicial = 0.0;
        let mut poner = |grupo: &[Plaza], mut falta: f64, corto: bool| {
            for (s, n, x) in grupo {
                if falta <= 0.0 {
                    break;
                }
                let importe = (*n).min(falta);
                cartera.push((s.clone(), importe, corto));
                inicial += importe / *x;
                falta -= importe;
            }
            falta <= 1e-8
        };
        let k = if fraccion == 1.0 { plazas.len() } else { corte };
        if !poner(&plazas[..k], fraccion * bruto, true)
            || !poner(&plazas[k..], (1.0 - fraccion) * bruto, false)
        {
            return Err("no se completa la cesta");
        }
        let (distancia, mm) =
            liquidacion(c, &cartera, ambos).ok_or("liquidación fuera de los tramos conocidos")?;
        let valida = inicial <= 0.8 * capital + 1e-8 && !c.frena(mm, 0) && distancia > 0.0;
        h.anotar(valida,format!("{titulo} · {:.0}% cortos · liquidación ≈ {:.2} % · margen inicial {inicial:.2} y mantenimiento {mm:.2} USDT",
            100.0*fraccion,100.0*distancia));
        if !valida {
            h.anotar(
                false,
                "No cabe en el 80 % de margen o salta el freno de mantenimiento",
            );
        }
        // Precios de la foto. Un pago adverso por posición, sin compensar cobros posibles.
        let (mut cruce, mut financiacion) = (0.0, 0.0);
        for (s, n, corto) in &cartera {
            let ficha = h
                .contratos
                .iter()
                .find(|f| f["simbolo"].as_str() == Some(s.as_str()))
                .ok_or("falta la ficha de costes")?;
            let tasa = ficha["tasa_indicativa"]
                .as_f64()
                .ok_or("sin financiación")?;
            cruce += *n * ficha["cruzar"].as_f64().ok_or("sin tarifa de cruce")?;
            financiacion += *n * (if *corto { -tasa } else { tasa }).max(0.);
        }
        h.lineas.push(format!("{titulo} · salir cruzando {cruce:.4} USDT · un pago adverso a la tasa indicada {financiacion:.4} USDT"));
        h.escenarios.push(json!({"caso":titulo,"bruto":bruto,"fraccion_corta":fraccion,
            "cruzar_usdt":cruce, "pago_adverso_usdt":financiacion,
            "inicial":inicial,"mantenimiento":mm,"variacion":distancia,"cesta_simbolo_importe_corto":cartera}));
    }
    h.lineas.push("CUIDADO Las distancias de liquidación excluyen comisiones, financiación y deslizamiento. Los costes se muestran aparte y el próximo pago puede cambiar.".into());
    Ok(())
}

fn liquidacion(c: &Cuenta, cartera: &[(String, f64, bool)], ambos: bool) -> Option<(f64, f64)> {
    // En la subida común los largos ganan. En el segundo escenario caen.
    // La equidad menos el mantenimiento es cóncava. Se busca su primer cero
    // desde una cuenta solvente, sin extender la última tasa fuera de tabla.
    let mut perdida = 0.0;
    let mut hasta = 1.0_f64;
    for (s, n, corto) in cartera {
        perdida += if *corto || ambos { *n } else { -*n };
        if *corto || !ambos {
            hasta = hasta.min(c.tramos.get(s)?.last()?.techo / *n - 1.0);
        }
    }
    let margen = |x: f64| {
        cartera.iter().try_fold(0.0, |suma, (s, n, corto)| {
            let nuevo = *n * if *corto || !ambos { 1.0 + x } else { 1.0 - x };
            Some(suma + mantenimiento::margen(c.tramos.get(s)?, nuevo)?)
        })
    };
    let inicial = margen(0.0)?;
    if inicial >= c.patrimonio {
        return Some((0.0, inicial));
    }
    let sobra = |x: f64| Some(c.patrimonio - perdida * x - margen(x)?);
    if hasta <= 0.0 || sobra(hasta)? > 0.0 {
        return None;
    }
    let mut desde = 0.0;
    for _ in 0..60 {
        let medio = (desde + hasta) * 0.5;
        if sobra(medio)? > 0.0 {
            desde = medio;
        } else {
            hasta = medio;
        }
    }
    Some((hasta, inicial))
}
