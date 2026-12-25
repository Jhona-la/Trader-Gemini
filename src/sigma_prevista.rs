//! Cada hora, prevé cuánto se moverá cada moneda y lo deja en la arena para las órdenes de más de una
//! hora. Sólo con `TG_SIGMA_PREVISTA=1`; sin ella no se pide nada y el bot no cambia.

use data_pipeline::velas_hora::{pedir, ultima_cerrada, Fallo, VelasHora, HORA_MS};
use quantum_arena::spectral_tape::ANCLAS_PRONOSTICO;
use quantum_arena::GlobalArena;
use signal_engine::riesgo_previsto::{prevision, Velas, HORAS, PLAZOS};
use std::sync::Arc;
use std::time::Duration;

/// Las velas de la última hora tardan unos segundos en estar completas.
const MARGEN_MS: u64 = 15_000;
/// Entre moneda y moneda: 30 monedas son 600 de peso al minuto como mucho, de 2.400.
const RESPIRO: Duration = Duration::from_millis(2_000);

/// Sólo la palabra exacta `1` la enciende.
pub fn encendida(valor: Option<&str>) -> bool {
    valor.map(str::trim) == Some("1")
}

/// σ del recorrido en las tres últimas anclas del bot, por moneda y en su orden.
pub fn en_anclas(velas: &[Option<VelasHora>], ultima_ms: u64) -> Vec<Option<[f64; 3]>> {
    let vistas: Vec<Velas> = velas
        .iter()
        .map(|v| {
            v.as_ref().map_or(Velas::VACIA, |v| Velas {
                cierre: &v.cierre,
                alto: &v.alto,
                bajo: &v.bajo,
                volumen_usdt: &v.volumen_usdt,
                prima: &v.prima,
            })
        })
        .collect();
    prevision(&vistas, ultima_ms)
        .into_iter()
        .map(|p| {
            p.map(|p| {
                std::array::from_fn(|i| {
                    let horas = ANCLAS_PRONOSTICO[4 + i] / HORA_MS as f64;
                    p[i] * (horas / PLAZOS[i] as f64).sqrt()
                })
            })
        })
        .collect()
}

/// Deja cada previsión con la hora en que cerró su última vela, no con la de ahora: si Binance obligó a
/// esperar, lo viejo caduca cuando le toca.
fn publicar(arena: &GlobalArena, sigmas: &[Option<[f64; 3]>], ultima_ms: u64) {
    for (moneda, s) in arena.coins.iter().zip(sigmas) {
        if let Some(s) = s {
            moneda.publicar_sigma_prevista(*s, ultima_ms + HORA_MS);
        }
    }
}

/// Pide, prevé y publica cada hora. No acaba.
pub async fn cada_hora(arena: Arc<GlobalArena>, simbolos: Vec<String>, base: &'static str) {
    let Some(cliente) = data_pipeline::http_cliente::cliente_compartido() else {
        eprintln!("⚠️ [SIGMA] sin transporte HTTP: no hay previsión del movimiento");
        return;
    };
    let reloj = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64)
    };
    loop {
        let ultima = ultima_cerrada(reloj());
        let mut velas = Vec::with_capacity(simbolos.len());
        for s in &simbolos {
            let mut v = pedir(&cliente, base, s, ultima, HORAS).await;
            if let Err(Fallo::Espera(e)) = v {
                eprintln!(
                    "⚠️ [SIGMA] Binance pide parar: {} s sin pedir velas",
                    e.as_secs()
                );
                tokio::time::sleep(e).await;
                v = pedir(&cliente, base, s, ultima, HORAS).await;
                if let Err(Fallo::Espera(e)) = v {
                    // Dos veces seguidas: se deja la hora entera sin previsión.
                    tokio::time::sleep(e).await;
                    break;
                }
            }
            velas.push(v.ok());
            tokio::time::sleep(RESPIRO).await;
        }
        velas.resize_with(simbolos.len(), || None);
        let sigmas = en_anclas(&velas, ultima);
        publicar(&arena, &sigmas, ultima);
        let hay = sigmas.iter().flatten().count();
        println!(
            "📏 [SIGMA] movimiento previsto de {hay} de {} monedas",
            simbolos.len()
        );
        for (s, p) in simbolos.iter().zip(&sigmas) {
            if let Some([una, cinco, veinte]) = p {
                println!(
                    "📏 [SIGMA] {s} 73m={:.3}% 4.9h={:.3}% 19.5h={:.3}%",
                    100.0 * una,
                    100.0 * cinco,
                    100.0 * veinte
                );
            }
        }
        let falta = (ultima + 2 * HORA_MS + MARGEN_MS).saturating_sub(reloj());
        tokio::time::sleep(Duration::from_millis(falta)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moneda(paso: f64) -> VelasHora {
        let cierre: Vec<f64> = (0..HORAS)
            .map(|t| 100.0 * (paso * ((t * t) as f64 * 0.7).sin()).exp())
            .collect();
        VelasHora {
            alto: cierre.iter().map(|c| c * (1.0 + paso)).collect(),
            bajo: cierre.iter().map(|c| c * (1.0 - paso)).collect(),
            volumen_usdt: vec![1e6; HORAS],
            prima: vec![0.0; HORAS],
            cierre,
        }
    }

    #[test]
    fn cada_moneda_en_su_sitio() {
        let v = [Some(moneda(0.004)), None, Some(moneda(0.02))];
        let s = en_anclas(&v, 500 * HORA_MS);
        assert_eq!(s.len(), 3);
        assert!(s[1].is_none(), "sin velas no hay previsión");
        let (a, b) = (s[0].unwrap(), s[2].unwrap());
        assert!((0..3).all(|i| b[i] > 2.0 * a[i]), "{a:?} {b:?}");
        assert!(
            a[0] < a[1] && a[1] < a[2],
            "más tiempo, más recorrido: {a:?}"
        );
    }

    /// Tras una espera larga, las velas de hace horas no pasan por recientes.
    #[test]
    fn la_prevision_caduca_desde_su_vela() {
        use quantum_arena::state::SIGMA_PREVISTA_VIDA_MS;
        let arena = GlobalArena::build_in_own_stack(100.0);
        let ultima = 500 * HORA_MS;
        publicar(&arena, &[Some([0.008, 0.016, 0.032])], ultima);
        let vence = ultima + HORA_MS + SIGMA_PREVISTA_VIDA_MS;
        let leida = |t| arena.coins[0].sigma_prevista_en_ancla(5, t);
        assert_eq!((leida(vence), leida(vence + 1)), (0.016, 0.0));
        assert_eq!(arena.coins[1].sigma_prevista_en_ancla(5, vence), 0.0);
        // dos vueltas seguidas de 100 monedas caben en su vida: perder una hora no la apaga
        let siguiente = ultima + 3 * HORA_MS + MARGEN_MS + 100 * 2 * RESPIRO.as_millis() as u64;
        assert!(siguiente < vence, "{siguiente} {vence}");
    }

    #[test]
    fn solo_se_enciende_con_un_uno() {
        assert!(encendida(Some(" 1 ")));
        for v in [None, Some(""), Some("0"), Some("si"), Some("true")] {
            assert!(!encendida(v), "{v:?}");
        }
    }
}
