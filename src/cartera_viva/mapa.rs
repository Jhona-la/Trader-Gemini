//! El mapa: de cada moneda, hacia dónde esperan los modelos que vaya, cuánto y hasta cuándo, en una página que se
//! abre con el navegador. Se rehace en cada decisión y no decide nada (pedido de Jhonatan del 25 dic 2026).
//!
//! Lo que se promete es lo que los modelos han cumplido, no lo que dicen: sale de comparar sus notas con lo que pasó
//! de julio de 2024 a noviembre de 2026.
use super::*;
use std::fmt::Write;
use strategy_core::cartera_seis::Nota;

/// Título, horas, cuánto se ha movido una moneda por cada desviación de nota y cuánto se mueve de todas formas, las
/// dos cosas en veces lo que se mueve en una hora por la raíz de las horas.
const PLAZOS: [(&str, f64, f64, f64); 4] = [
    ("4 horas", 4.0, 0.0144, 0.728),
    ("12 horas", 12.0, 0.0191, 0.702),
    ("1 día", 24.0, 0.0193, 0.709),
    ("3 días", 72.0, 0.0184, 0.713),
];

/// Lo que se espera frente a la media de las demás, lo que se suele apartar de ella y con qué probabilidad acaba de
/// ese lado, todo en tanto por ciento.
fn plazo(nota: Nota, (_, horas, cumple, suele): (&str, f64, f64, f64)) -> [f64; 3] {
    let escala = 100.0 * nota.hora * horas.sqrt();
    // Con lo poco que se sabe de una sola moneda la campana es una recta
    let lado = 50.0 + 100.0 * 0.3989 * (cumple * nota.valor / suele).abs();
    [cumple * nota.valor * escala, suele * escala, lado.min(99.0)]
}

const CABEZA: &str = r#"<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="refresh" content="300"><title>Qué esperan los modelos</title><style>
:root{color-scheme:light dark}body{font:15px/1.45 system-ui,sans-serif;margin:2rem auto;max-width:64rem;padding:0 1rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:.35rem .6rem;text-align:right;
border-bottom:1px solid #8884}th:first-child,td:first-child{text-align:left}small{opacity:.65;display:block}
.a{color:#0a7d46}.b{color:#c0392b}@media(prefers-color-scheme:dark){.a{color:#4cd08a}.b{color:#ff8a7a}}</style>
"#;

/// La página, de la moneda más clara a la menos. `pesos`, lo que se lleva de cada una, en veces el capital.
pub(super) fn pagina(
    ultima: u64,
    nombres: &[String],
    notas: &[Option<Nota>],
    pesos: &[f64],
) -> String {
    let mut filas: Vec<_> = (nombres.iter().zip(notas).zip(pesos))
        .filter_map(|((s, n), p)| n.map(|n| (s, n, *p)))
        .collect();
    filas.sort_by(|a, b| b.1.valor.abs().total_cmp(&a.1.valor.abs()));
    let mut h = CABEZA.to_owned();
    let hora = chrono::DateTime::from_timestamp_millis((ultima + HORA_MS) as i64)
        .map(|t| {
            (t - chrono::Duration::hours(5))
                .format("%d/%m/%Y a las %H:%M")
                .to_string()
        })
        .unwrap_or_default();
    let _ = write!(
        h,
        "<h1>Qué esperan los modelos</h1><p>Decisión del {hora}, hora de Bogotá. {} monedas, comparada cada una con la \
         media de las demás. Debajo, lo que se suele apartar de ella y las veces de cada cien que acaba de ese lado. Una \
         sola no dice casi nada: se gana porque son cien a la vez.</p><table><tr><th>Moneda<th>Lado",
        filas.len()
    );
    for p in PLAZOS {
        let _ = write!(h, "<th>{}", p.0);
    }
    h.push_str("<th>En cartera");
    for (s, n, peso) in filas {
        let (clase, lado) = if n.valor > 0.0 {
            ("a", "sube")
        } else {
            ("b", "baja")
        };
        let _ = write!(h, "<tr><td>{s}<td class={clase}>{lado}");
        for p in PLAZOS {
            let [espera, suele, veces] = plazo(n, p);
            let _ = write!(
                h,
                "<td>{espera:+.2} %<small>±{suele:.1} · {veces:.0}</small>"
            );
        }
        let _ = write!(h, "<td>{:+.2} %", 100.0 * peso);
    }
    h.push_str("</table></html>\n");
    h
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_mapa_dice_lado_cuanto_y_con_que_seguridad() {
        let nota = |valor| Some(Nota { valor, hora: 0.01 });
        let nombres = ["AUSDT", "BUSDT", "CUSDT"].map(String::from);
        let h = pagina(
            0,
            &nombres,
            &[nota(0.5), None, nota(-2.0)],
            &[0.01, 0.0, -0.02],
        );
        let (a, c) = (h.find("AUSDT").unwrap(), h.find("CUSDT").unwrap());
        assert!(
            c < a && !h.contains("BUSDT"),
            "la más clara, primero; la que está fuera, no sale"
        );
        assert!(h.contains("CUSDT<td class=b>baja") && h.contains("AUSDT<td class=a>sube"));
        assert!(
            h.contains("31/12/1969 a las 20:00"),
            "la hora es la de Bogotá"
        );
        // Nota de 2 desviaciones, 0,05 cumplido por desviación y 1,3 de vaivén, a cuatro horas
        let [espera, suele, veces] = plazo(nota(-2.0).unwrap(), ("", 4.0, 0.05, 1.3));
        assert!((espera + 0.2).abs() < 1e-9 && (suele - 2.6).abs() < 1e-9);
        assert!((veces - 53.07).abs() < 0.01, "{veces}");
    }
}
