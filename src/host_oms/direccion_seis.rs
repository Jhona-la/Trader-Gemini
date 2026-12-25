//! Solo aperturas. El lector publica un objetivo entero o retira su opinión.
use super::{reloj_utc_ms, DesenlaceDeEntrada, EntryRequest, OmsSession};
use serde::de::{Error, MapAccess, Visitor};
use std::{collections::HashMap, io::Read, path::PathBuf, sync::Arc, time::Duration};

const HORA: u64 = 3_600_000;
const MAX_BYTES: usize = 64 * 1024;
const MARCA: &str = "DIRECCION_SEIS ";
pub(super) type ObjetivoActual = arc_swap::ArcSwapOption<Objetivo>;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Objetivo {
    vela: u64,
    #[serde(deserialize_with = "pesos")]
    pesos: HashMap<String, f64>,
}

// Un mapa ordinario se quedaría en silencio con el último de dos pesos opuestos.
fn pesos<'de, D: serde::Deserializer<'de>>(d: D) -> Result<HashMap<String, f64>, D::Error> {
    struct Pesos;
    impl<'a> Visitor<'a> for Pesos {
        type Value = HashMap<String, f64>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("símbolos únicos con [peso, precio]")
        }

        fn visit_map<M: MapAccess<'a>>(self, mut mapa: M) -> Result<Self::Value, M::Error> {
            let mut salida = HashMap::new();
            while let Some((s, (p, precio))) = mapa.next_entry::<String, (f64, f64)>()? {
                if s.is_empty()
                    || !p.is_finite()
                    || !precio.is_finite()
                    || precio <= 0.0
                    || salida.insert(s.to_ascii_uppercase(), p).is_some()
                {
                    return Err(M::Error::custom("peso inválido o repetido"));
                }
            }
            Ok(salida)
        }
    }
    d.deserialize_map(Pesos)
}

impl Objetivo {
    fn contrario(&self, moneda: &str, largo: bool, ahora: u64) -> Option<f64> {
        // La cartera decide cada 4 h, pero vela es la APERTURA de la última hora.
        let cierre = self.vela.checked_add(HORA)?;
        if ahora.checked_sub(cierre)? > 5 * HORA {
            return None;
        }
        let &peso = self.pesos.get(moneda)?;
        (if largo { peso < 0.0 } else { peso > 0.0 }).then_some(peso)
    }
}

fn recargar(ruta: &std::path::Path, anterior: &mut Option<Vec<u8>>, actual: &ObjetivoActual) {
    let mut datos = Vec::new();
    let lectura = std::fs::File::open(ruta)
        .and_then(|f| f.take(MAX_BYTES as u64 + 1).read_to_end(&mut datos));
    if lectura.is_err() || datos.len() > MAX_BYTES {
        datos.clear();
    }
    if anterior.as_ref() != Some(&datos) {
        actual.store(interpretar(&datos));
        *anterior = Some(datos);
    }
}

fn interpretar(datos: &[u8]) -> Option<Arc<Objetivo>> {
    let objetivo = datos
        .trim_ascii_start()
        .starts_with(b"{")
        .then(|| serde_json::from_slice::<Objetivo>(datos).ok())
        .flatten();
    if objetivo.is_none() {
        telemetry_engine::telemetry_err!("[SEIS] objetivo ilegible o inválido, sin opinión");
    }
    objetivo.map(Arc::new)
}

impl OmsSession {
    // La primera lectura es al arrancar, antes de crear el hilo de decisión.
    pub fn seguir_direccion_seis(&self, ruta: PathBuf) -> std::io::Result<()> {
        let mut anterior = None;
        let actual = Arc::new(ObjetivoActual::empty());
        recargar(&ruta, &mut anterior, &actual);
        let lector = Arc::downgrade(&actual);
        std::thread::Builder::new()
            .name("direccion-seis".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_secs(1));
                let Some(destino) = lector.upgrade() else {
                    break;
                };
                recargar(&ruta, &mut anterior, &destino);
            })?;
        self.direccion_seis
            .set(actual)
            .map_err(|_| std::io::Error::other("dirección ya vinculada"))
    }

    pub(super) fn admitir_seis(&self, pedido: &EntryRequest<'_>) -> Result<(), String> {
        self.revisar_seis(pedido, false)
            .map_err(|m| format!("OMS_ENTRY_WITHHELD: {m}"))
    }

    pub(super) fn revisar_seis(
        &self,
        pedido: &EntryRequest<'_>,
        remanente: bool,
    ) -> Result<(), String> {
        let Some(datos) = self.direccion_seis.get() else {
            return Ok(());
        };
        let actual = datos.load();
        let Some(o) = actual.as_ref() else {
            return Ok(());
        };
        let ahora = reloj_utc_ms();
        let Some(peso) = o.contrario(pedido.symbol, pedido.is_long, ahora) else {
            return Ok(());
        };
        let tipo = if remanente { "REMANENTE" } else { "RETENIDA" };
        Err(format!(
            "{MARCA}{tipo} peso={peso} vela={} veto_ms={ahora}",
            o.vela
        ))
    }

    // Mismo precio de la reserva y mismo instante de intento en las dos muestras.
    pub fn anotar_seis(
        &self,
        pedido: &EntryRequest<'_>,
        precio: f64,
        hora: u64,
        envio: &str,
        desenlace: DesenlaceDeEntrada,
    ) {
        if self.direccion_seis.get().is_none() {
            return;
        }
        let estado = match envio.split_once(MARCA) {
            Some((_, veto)) => veto,
            None if matches!(desenlace, DesenlaceDeEntrada::Confirmada { .. }) => "EJECUTADA",
            None => return,
        };
        telemetry_engine::telemetry!(
            "SEIS_OMS id={} moneda={} lado={} precio={} hora_ms={} {}",
            pedido.client_order_id,
            pedido.symbol,
            if pedido.is_long { "LARGO" } else { "CORTO" },
            precio,
            hora,
            estado
        );
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const CIERRE: u64 = 4 * HORA;
    const DATOS: &[u8] =
        br#"{"vela":10800000,"pesos":{"BTCUSDT":[0.2,90],"ETHUSDT":[-0.3,9],"SOLUSDT":[-0.0,5]}}"#;

    #[test]
    fn positivo_solo_retiene_corto() {
        let o = interpretar(DATOS).unwrap();
        assert_eq!(o.contrario("BTCUSDT", false, CIERRE), Some(0.2));
        assert_eq!(o.contrario("BTCUSDT", true, CIERRE), None);
    }

    #[test]
    fn negativo_solo_retiene_largo() {
        let o = interpretar(DATOS).unwrap();
        assert_eq!(o.contrario("ETHUSDT", true, CIERRE), Some(-0.3));
        assert_eq!(o.contrario("ETHUSDT", false, CIERRE), None);
    }

    #[test]
    fn cero_y_ausente_no_opinan() {
        let o = interpretar(DATOS).unwrap();
        for largo in [false, true] {
            assert_eq!(o.contrario("SOLUSDT", largo, CIERRE), None);
            assert_eq!(o.contrario("BTC", largo, CIERRE), None);
        }
    }

    #[test]
    fn vence_un_ms_despues_de_cinco_horas_desde_el_cierre() {
        let o = interpretar(DATOS).unwrap();
        let limite = CIERRE + 5 * HORA;
        assert_eq!(o.contrario("BTCUSDT", false, limite), Some(0.2));
        assert_eq!(o.contrario("BTCUSDT", false, limite + 1), None);
    }

    #[test]
    fn vela_abierta_o_desbordada_no_opina() {
        let mut o: Objetivo = serde_json::from_slice(DATOS).unwrap();
        assert_eq!(o.contrario("BTCUSDT", false, CIERRE - 1), None);
        o.vela = u64::MAX;
        assert_eq!(o.contrario("BTCUSDT", false, CIERRE), None);
    }

    #[test]
    fn ningun_prefijo_incompleto_ni_dos_objetivos() {
        for n in 0..DATOS.len() {
            assert!(interpretar(&DATOS[..n]).is_none());
        }
        assert!(interpretar(&[DATOS, DATOS].concat()).is_none());
    }

    #[test]
    fn recarga_por_contenido_retira_y_recupera_la_opinion() {
        let ruta = std::env::temp_dir().join(format!("seis-{}.json", uuid::Uuid::now_v7()));
        let actual = ObjetivoActual::empty();
        let mut anterior = None;
        let mut consultar = || {
            recargar(&ruta, &mut anterior, &actual);
            actual
                .load()
                .as_ref()
                .and_then(|o| o.contrario("BTCUSDT", false, CIERRE))
        };
        let otros = String::from_utf8(DATOS.to_vec())
            .unwrap()
            .replace("0.2,", "0.7,");
        for (datos, peso) in [
            (DATOS, Some(0.2)),
            (otros.as_bytes(), Some(0.7)),
            (&DATOS[..45], None),
            (DATOS, Some(0.2)),
        ] {
            crate::model_manifest::write_atomic(&ruta, datos).unwrap();
            assert_eq!(consultar(), peso);
        }
        std::fs::remove_file(&ruta).unwrap();
        assert_eq!(consultar(), None);
    }

    #[test]
    fn una_fila_invalida_o_repetida_invalida_todo() {
        for fila in [
            r#""A":[-1,2]"#,
            r#""B":[1]"#,
            r#""B":[1e999,2]"#,
            r#""B":[1,0]"#,
        ] {
            let datos = format!(r#"{{"vela":10800000,"pesos":{{"A":[1,2],{fila}}}}}"#);
            assert!(interpretar(datos.as_bytes()).is_none());
        }
    }
}
