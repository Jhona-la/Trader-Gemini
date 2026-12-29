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

// Cesta explícita de (contrato, nominal firmado, beta). Sin ella se prueban los escenarios de la hoja.
pub(super) fn exigir(h: &mut Hoja, c: &Cuenta, salto: f64, cesta: Value) -> DatoLeido<()> {
    if !(salto > 0. && salto < 1.) {
        return Err("salto inválido");
    }
    let explicita = !cesta.is_null();
    let mut grupos = Vec::new();
    if !cesta.is_null() && !cesta.is_array() {
        return Err("falta TG_CARTERA_CESTA o es inválida");
    }
    if cesta.is_null() {
        for e in &h.escenarios {
            let filas: Vec<(String, f64, bool)> =
                serde_json::from_value(e["cesta_simbolo_importe_corto"].clone())
                    .map_err(|_| "escenario inválido")?;
            grupos.push(
                filas
                    .into_iter()
                    .map(|(s, n, corto)| (s, if corto { -n } else { n }, 1.))
                    .collect::<Vec<_>>(),
            );
        }
    } else {
        grupos.push(
            serde_json::from_value::<Vec<(String, f64, f64)>>(cesta)
                .map_err(|_| "cesta inválida")?,
        );
    }
    if grupos.is_empty() {
        return Err("sin escenarios");
    }
    let mut resiste = true;
    for grupo in grupos {
        if grupo.is_empty() {
            return Err("cesta vacía");
        }
        let mut vistos = BTreeSet::new();
        let mut lados = [0_f64; 2];
        let (mut inicial, mut mantenimiento_inicial, mut bruto) = (0., 0., 0.);
        let mut filas = Vec::new();
        for (s, q, beta) in grupo {
            if !vistos.insert(s.clone()) || q == 0. || !q.is_finite() || !beta.is_finite() {
                return Err("posición inválida o repetida");
            }
            lados[usize::from((q < 0.) != (beta < 0.))] += q.abs() * beta.abs().max(0.2);
            let f = h
                .contratos
                .iter()
                .find(|f| f["simbolo"].as_str() == Some(s.as_str()))
                .ok_or("empresa fuera de la hoja")?;
            if f.get("error").is_some() {
                return Err("contrato excluido de la cesta");
            }
            if explicita {
                let n = q.abs();
                let ts = c.tramos.get(&s).ok_or("sin tramos de la cesta")?;
                let maxima = mantenimiento::tramo(ts, n)
                    .and_then(|t| t.palanca)
                    .filter(|x| *x > 0)
                    .ok_or("tramo sin palanca en la cesta")?;
                if c.palancas.get(&s).is_none_or(|p| *p > maxima) {
                    return Err("palanca incompatible con el tramo de la cesta");
                }
                mantenimiento_inicial +=
                    mantenimiento::margen(ts, n).ok_or("fuera de tramo inicial")?;
                if c.techos.get(&s).is_none_or(|techo| n > *techo)
                    || n > c.cabe(&s, 0.8 * c.patrimonio)
                {
                    return Err("cesta fuera del techo de la cuenta");
                }
                inicial += n / c.palanca(&s, n);
                bruto += n;
            }
            let tasa = f["tasa_indicativa"].as_f64().ok_or("sin financiación")?;
            let coste = 2. * f["cruzar"].as_f64().ok_or("sin cruce")?
                + tasa.abs()
                + f["hueco"].as_f64().ok_or("sin hueco")?;
            filas.push((s, q, coste, beta));
        }
        if explicita {
            h.anotar(bruto <= c.patrimonio*BRUTO_MAXIMO + 1e-8
                && inicial <= 0.8*c.patrimonio + 1e-8 && !c.frena(mantenimiento_inicial,0),
                format!("Cesta aportada · bruto {bruto:.2} · inicial {inicial:.2} · mantenimiento {mantenimiento_inicial:.2}"));
            h.cuenta["cesta_evaluada"] = json!(filas
                .iter()
                .map(|(s, q, coste, _)| json!({"simbolo":s,"nominal":q,"coste_unitario":coste}))
                .collect::<Vec<_>>());
        }
        // Entero en el lado que peor lo lleve, con el otro quieto. Eso cubre también la mitad en los dos a la
        // vez, porque el lado más cargado lleva al menos la mitad de todo.
        let golpes = [[salto, 0.], [0., salto]];
        let sobra = |escala: f64| -> Option<f64> {
            let mut peor = f64::INFINITY;
            for (golpe, ponderar) in golpes.iter().flat_map(|g| [(g, false), (g, true)]) {
                let mut saldo = c.patrimonio;
                for (s, q, coste, beta) in &filas {
                    let inverso = ponderar && *beta < 0.;
                    let factor = if ponderar { beta.abs().max(0.2) } else { 1. };
                    let mueve = golpe[usize::from((*q < 0.) != inverso)] * factor;
                    if *q > 0. && mueve >= 1. {
                        return None;
                    }
                    let n = escala * q.abs();
                    let tras_salto = n * (1. - q.signum() * mueve);
                    saldo -= n * mueve
                        + n.max(tras_salto) * coste
                        + mantenimiento::margen(c.tramos.get(s)?, tras_salto)?;
                }
                peor = peor.min(saldo);
            }
            Some(peor)
        };
        let margen = sobra(1.).ok_or("salto fuera de tramos")?;
        h.lineas.push(format!("Saldo tras el salto en el peor de los dos lados, mantenimiento, dos cruces, hueco y un pago adverso · {margen:.4} USDT"));
        let lado = lados[0].max(lados[1]) / c.patrimonio;
        // Un céntimo al menos: quedarse a cero no es aguantar, y sumando decimales el cero sale a veces un pelo por encima
        if margen < 0.01 {
            resiste = false;
            let (mut bajo, mut alto) = (0., 1.);
            for _ in 0..48 {
                let medio = (bajo + alto) / 2.;
                if sobra(medio).is_some_and(|x| x >= 0.01) {
                    bajo = medio;
                } else {
                    alto = medio;
                }
            }
            let seguro = (lado * bajo * 100.).floor() / 100.;
            h.cuenta["lado_prudente"] = json!(seguro);
            h.anotar(false, format!("Lado {lado:.2} · salto del {:.2} % en un lado · faltan {:.4} USDT · reducir proporcionalmente a lado {seguro:.2} o menos", salto*100., 0.01-margen));
        }
    }
    h.cuenta["salto_exigido"] = json!(salto);
    h.cuenta["resiste_salto"] = json!(resiste);
    if salto == 0.10 {
        h.cuenta["resiste_salto_10"] = json!(resiste);
    }
    h.anotar(
        resiste,
        format!("Salto con costes del {:.2} % en un lado", salto * 100.),
    );
    Ok(())
}
