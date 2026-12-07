use backtest_engine::tick_replayer::BinTick;
use quantum_arena::genome::SuperGenotype;
use quantum_arena::genome_store::GenomeEnvelope;
use sha2::{Digest, Sha256};
use std::num::NonZeroUsize;

use super::{forense_resumen::Resumen, PILA_FORENSE};

pub(super) type Resultado<T> = Result<T, String>;
pub(super) type RegistroTick = [u8; std::mem::size_of::<BinTick>()];

pub(super) fn decodificar_tick(registro: &RegistroTick) -> Resultado<BinTick> {
    let ([timestamp, bid_price, ask_price, bid_qty, ask_qty], []) =
        registro.as_chunks::<{ std::mem::size_of::<u64>() }>()
    else {
        return Err("El registro de la cinta debe tener cinco palabras de 64 bits".into());
    };
    Ok(BinTick {
        timestamp: u64::from_le_bytes(*timestamp),
        bid_price: f64::from_le_bytes(*bid_price),
        ask_price: f64::from_le_bytes(*ask_price),
        bid_qty: f64::from_le_bytes(*bid_qty),
        ask_qty: f64::from_le_bytes(*ask_qty),
    })
}

pub(super) fn variable_opcional(nombre: &str) -> Resultado<Option<String>> {
    match std::env::var(nombre) {
        Ok(valor) => Ok(Some(valor)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(format!("{nombre}: {error}")),
    }
}

pub(super) fn rutas_genoma<'a>(
    lote: Option<&'a str>,
    individual: Option<&'a str>,
) -> Resultado<Vec<&'a str>> {
    if let Some(lote) = lote {
        let rutas: Vec<_> = lote.split(';').map(str::trim).collect();
        if rutas.iter().any(|ruta| ruta.is_empty()) {
            return Err("FORENSIC_GENOME_PATHS contiene una ruta vacia".into());
        }
        Ok(rutas)
    } else {
        Ok(individual.into_iter().collect())
    }
}

#[derive(serde::Serialize)]
pub(super) struct OrigenGenoma {
    genome_path: String,
    genome_sha256: String,
}

pub(super) struct Candidato {
    pub(super) genoma: SuperGenotype,
    pub(super) origen: Option<OrigenGenoma>,
}

impl Candidato {
    pub(super) fn cargar(ruta: &str) -> Resultado<Self> {
        let bytes = std::fs::read(ruta).map_err(|error| format!("{ruta}: {error}"))?;
        Self::desde_bytes(ruta, &bytes)
    }

    fn desde_bytes(ruta: &str, bytes: &[u8]) -> Resultado<Self> {
        let genoma = match serde_json::from_slice::<GenomeEnvelope>(bytes) {
            Ok(envelope) => envelope.genome,
            Err(_) => serde_json::from_slice(bytes)
                .map_err(|error| format!("{ruta}: genoma invalido: {error}"))?,
        };
        Ok(Self {
            genoma,
            origen: Some(OrigenGenoma {
                genome_path: ruta.into(),
                genome_sha256: hex::encode(Sha256::digest(bytes)),
            }),
        })
    }
}

pub(super) fn ejecutar_en_orden<T: Sync, R: Send>(
    candidatos: &[T],
    hilos: NonZeroUsize,
    simular: impl Fn(usize, &T) -> Resultado<R> + Sync,
) -> Resultado<Vec<R>> {
    std::thread::scope(|ambito| {
        let mut resultados = Vec::with_capacity(candidatos.len());
        let mut ordinales = 1..;
        let simular = &simular;
        for tanda in candidatos.chunks(hilos.get()) {
            let trabajadores: Vec<_> = ordinales
                .by_ref()
                .zip(tanda)
                .map(|(g, candidato)| {
                    let hilo = std::thread::Builder::new()
                        .name(format!("forense-G{g}"))
                        .stack_size(PILA_FORENSE)
                        .spawn_scoped(ambito, move || simular(g, candidato));
                    (g, hilo)
                })
                .collect();
            let mut primer_error = None;
            for (g, hilo) in trabajadores {
                let resultado = match hilo {
                    Ok(hilo) => match hilo.join() {
                        Ok(resultado) => resultado.map_err(|error| format!("[G{g}] {error}")),
                        Err(_) => Err(format!("[G{g}] El hilo de simulacion termino abruptamente")),
                    },
                    Err(error) => Err(format!("[G{g}] No se pudo crear el hilo: {error}")),
                };
                match resultado {
                    Ok(resumen) => resultados.push(resumen),
                    Err(error) => {
                        primer_error.get_or_insert(error);
                    }
                }
            }
            if let Some(error) = primer_error {
                return Err(error);
            }
        }
        Ok(resultados)
    })
}

#[derive(serde::Serialize)]
pub(super) struct ForensicJson<'a> {
    pub(super) start_tick: usize,
    pub(super) ticks: usize,
    pub(super) start_ts: u64,
    pub(super) end_ts: u64,
    pub(super) initial_capital: f64,
    pub(super) final_capital: f64,
    pub(super) net_roi: f64,
    pub(super) gross_roi: f64,
    pub(super) trades: usize,
    pub(super) net_wins: usize,
    pub(super) max_drawdown: f64,
    pub(super) sharpe: f64,
    pub(super) tp: usize,
    pub(super) sl: usize,
    pub(super) trail: usize,
    pub(super) zombie: usize,
    pub(super) toxic: usize,
    #[serde(flatten)]
    pub(super) resumen: &'a Resumen,
    #[serde(flatten)]
    pub(super) origen: Option<&'a OrigenGenoma>,
}

impl ForensicJson<'_> {
    pub(super) fn serializar(&self) -> Resultado<String> {
        serde_json::to_string(self)
            .map_err(|error| format!("No se pudo serializar el resumen forense: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forense_resumen::{resumir, Cierre};
    use std::sync::mpsc;

    #[test]
    fn ruta_unica_y_lote_de_un_genoma_emiten_el_mismo_resumen() -> Resultado<()> {
        let ruta = "candidato.json";
        let bytes = serde_json::to_vec(&SuperGenotype::default()).map_err(|e| e.to_string())?;
        let cierre = Cierre {
            es_long: true,
            motivo: 1,
            neto: 2.0,
            bruto: 3.0,
            fee_entrada: 0.5,
            fee_salida: 0.5,
        };
        let resumen = resumir(&[cierre]);
        let informe = |ruta: &str| {
            let candidato = Candidato::desde_bytes(ruta, &bytes)?;
            ForensicJson {
                start_tick: 0,
                ticks: 2,
                start_ts: 1,
                end_ts: 2,
                initial_capital: 10.0,
                final_capital: 12.0,
                net_roi: 0.2,
                gross_roi: 0.3,
                trades: 1,
                net_wins: resumen.wins,
                max_drawdown: 0.0,
                sharpe: 0.0,
                tp: resumen.salidas_por("TP"),
                sl: 0,
                trail: 0,
                zombie: 0,
                toxic: 0,
                resumen: &resumen,
                origen: candidato.origen.as_ref(),
            }
            .serializar()
        };

        let individual = rutas_genoma(None, Some(ruta))?;
        let lote = rutas_genoma(Some(ruta), None)?;
        let individual = individual
            .into_iter()
            .map(informe)
            .collect::<Resultado<Vec<_>>>()?;
        let lote = lote
            .into_iter()
            .map(informe)
            .collect::<Resultado<Vec<_>>>()?;
        assert_eq!(individual, lote);
        let json = lote.first().ok_or("Falta la linea de resumen")?;
        let json: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let sha = hex::encode(Sha256::digest(&bytes));
        assert_eq!(
            json.get("genome_sha256")
                .and_then(serde_json::Value::as_str),
            Some(sha.as_str())
        );
        assert_eq!(
            json.get("genome_path").and_then(serde_json::Value::as_str),
            Some(ruta)
        );
        assert_eq!(
            json.get("net_pnl").and_then(serde_json::Value::as_f64),
            Some(cierre.neto)
        );
        Ok(())
    }

    #[test]
    fn el_lote_conserva_el_orden_aunque_el_segundo_trabajador_llegue_primero() -> Resultado<()> {
        let (aviso, listo) = mpsc::channel();
        let listo = std::sync::Mutex::new(listo);
        let orden_listos = std::sync::Mutex::new(Vec::new());
        let rutas = rutas_genoma(Some("z.json; a.json; m.json"), Some("ignorado.json"))?;
        let hilos = NonZeroUsize::new(2).ok_or("Tope de hilos invalido")?;
        let resultados = ejecutar_en_orden(&rutas, hilos, |g, ruta| {
            if g == 1 {
                listo
                    .lock()
                    .map_err(|error| error.to_string())?
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .map_err(|error| error.to_string())?;
            }
            orden_listos
                .lock()
                .map_err(|error| error.to_string())?
                .push(g);
            if g == 2 {
                aviso.send(()).map_err(|error| error.to_string())?;
            }
            Ok((g, *ruta))
        })?;
        assert_eq!(resultados, [(1, "z.json"), (2, "a.json"), (3, "m.json")]);
        assert_eq!(
            orden_listos
                .into_inner()
                .map_err(|error| error.to_string())?,
            [2, 1, 3]
        );
        assert!(rutas_genoma(Some("z.json;;m.json"), None).is_err());
        Ok(())
    }

    #[test]
    fn decodifica_el_registro_little_endian_sin_depender_de_su_alineacion() -> Resultado<()> {
        let campos = [
            123_u64.to_le_bytes(),
            4.0_f64.to_le_bytes(),
            5.0_f64.to_le_bytes(),
            6.0_f64.to_le_bytes(),
            7.0_f64.to_le_bytes(),
        ];
        let registro: RegistroTick = campos
            .as_flattened()
            .try_into()
            .map_err(|_| "Tamano inesperado del registro de prueba")?;
        let tick = decodificar_tick(&registro)?;
        assert_eq!(
            (
                tick.timestamp,
                tick.bid_price,
                tick.ask_price,
                tick.bid_qty,
                tick.ask_qty
            ),
            (123, 4.0, 5.0, 6.0, 7.0)
        );
        Ok(())
    }
}
