//! Solo aperturas. El lector publica un objetivo entero o retira su opinión.
use super::{reloj_utc_ms, DesenlaceDeEntrada, EntryRequest, OmsSession};
use serde::de::{Error, MapAccess, Visitor};
use std::collections::{HashMap, HashSet};
use std::{io::Read, path::PathBuf, sync::Arc, sync::Mutex, time::Duration};

const HORA: u64 = 3_600_000;
const MAX_BYTES: usize = 64 * 1024;
const MARCA: &str = "DIRECCION_SEIS ";
type ObjetivoActual = arc_swap::ArcSwapOption<Objetivo>;

pub(super) struct Seguidor {
    actual: Arc<ObjetivoActual>,
    anotadas: Mutex<Anotadas>,
}

/// La vela de las entradas descartadas y cuáles van anotadas (moneda, largo).
#[derive(Default)]
struct Anotadas(u64, HashSet<(String, bool)>);

impl Anotadas {
    /// El motor repite su señal en cada tick: una muestra repetida no es otra muestra.
    fn primera(&mut self, vela: u64, moneda: &str, largo: bool) -> bool {
        if self.0 != vela {
            *self = Self(vela, HashSet::new());
        }
        self.1.insert((moneda.to_owned(), largo))
    }
}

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
    /// El peso que pide la cartera, o por qué no opina de esa moneda.
    fn opinion(&self, moneda: &str, ahora: u64) -> Result<f64, &'static str> {
        // La cartera decide cada 4 h, pero vela es la APERTURA de la última hora.
        let cierre = self.vela.checked_add(HORA).ok_or("FUTURO")?;
        if ahora.checked_sub(cierre).ok_or("FUTURO")? > 5 * HORA {
            return Err("VENCIDO");
        }
        match self.pesos.get(moneda) {
            Some(&peso) if peso != 0.0 => Ok(peso),
            Some(_) => Err("CERO"),
            None => Err("AUSENTE"),
        }
    }

    fn contrario(&self, moneda: &str, largo: bool, ahora: u64) -> Option<f64> {
        self.opinion(moneda, ahora)
            .ok()
            .filter(|&peso| largo != (peso > 0.0))
    }
}

fn describir(objetivo: Option<&Objetivo>, moneda: &str, ahora: u64) -> String {
    match objetivo.map(|o| (o.vela, o.opinion(moneda, ahora))) {
        Some((vela, Ok(peso))) => format!("peso={peso} vela={vela}"),
        Some((vela, Err(motivo))) => format!("peso={motivo} vela={vela}"),
        None => "peso=SIN_OBJETIVO vela=0".into(),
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
            .set(Seguidor {
                actual,
                anotadas: Mutex::default(),
            })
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
        let Some(seguidor) = self.direccion_seis.get() else {
            return Ok(());
        };
        let actual = seguidor.actual.load();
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

    /// ¿Esta entrada del núcleo iría contra los seis? Se pregunta antes de preparar nada, y la
    /// primera de cada moneda, lado y vela queda anotada con su propia salida (`tp`, `sl`): así
    /// se puede medir después cuánto habría ganado o perdido.
    pub fn contra_los_seis(&self, moneda: &str, orden: (bool, f64, f64, f64, f64)) -> bool {
        let Some(seguidor) = self.direccion_seis.get() else {
            return false;
        };
        let actual = seguidor.actual.load();
        let ahora = reloj_utc_ms();
        let (largo, precio, qty, tp, sl) = orden;
        let Some((vela, peso)) = actual
            .as_ref()
            .and_then(|o| Some((o.vela, o.contrario(moneda, largo, ahora)?)))
        else {
            return false;
        };
        let mut anotadas = seguidor.anotadas.lock().unwrap_or_else(|e| e.into_inner());
        if anotadas.primera(vela, moneda, largo) {
            telemetry_engine::telemetry!(
                "SEIS_OMS id=- moneda={moneda} lado={} precio={precio} hora_ms={ahora} qty={qty} tp={tp} sl={sl} ejecutada=0 DESCARTADA peso={peso} vela={vela}",
                lado(largo)
            );
        }
        true
    }

    /// Lo que pasó con una entrada que sí se envió, con la opinión de la cartera en ese momento.
    pub fn anotar_seis(
        &self,
        pedido: &EntryRequest<'_>,
        orden: (bool, f64, f64, f64, f64),
        hora: u64,
        envio: &str,
        desenlace: DesenlaceDeEntrada,
    ) {
        let Some(seguidor) = self.direccion_seis.get() else {
            return;
        };
        let ejecutada = match desenlace {
            DesenlaceDeEntrada::Confirmada { ejecutada, .. } => ejecutada,
            _ => 0.0,
        };
        let estado = match envio.split_once(MARCA) {
            Some((_, veto)) => veto.to_owned(),
            None if ejecutada > 0.0 => format!(
                "EJECUTADA {}",
                describir(
                    seguidor.actual.load().as_deref(),
                    pedido.symbol,
                    reloj_utc_ms()
                )
            ),
            None => return,
        };
        let (_, precio, _, tp, sl) = orden;
        telemetry_engine::telemetry!(
            "SEIS_OMS id={} moneda={} lado={} precio={precio} hora_ms={hora} qty={} tp={tp} sl={sl} ejecutada={ejecutada} {estado}",
            pedido.client_order_id,
            pedido.symbol,
            lado(pedido.is_long),
            pedido.quantity,
        );
    }
}

fn lado(largo: bool) -> &'static str {
    if largo {
        "LARGO"
    } else {
        "CORTO"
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
    fn la_muestra_dice_el_peso_o_por_que_no_lo_hay() {
        let o = interpretar(DATOS).unwrap();
        let tarde = CIERRE + 5 * HORA + 1;
        for (objetivo, moneda, ahora, texto) in [
            (Some(&*o), "BTCUSDT", CIERRE, "peso=0.2 vela=10800000"),
            (Some(&*o), "SOLUSDT", CIERRE, "peso=CERO vela=10800000"),
            (Some(&*o), "XRPUSDT", CIERRE, "peso=AUSENTE vela=10800000"),
            (Some(&*o), "BTCUSDT", tarde, "peso=VENCIDO vela=10800000"),
            (
                Some(&*o),
                "BTCUSDT",
                CIERRE - 1,
                "peso=FUTURO vela=10800000",
            ),
            (None, "BTCUSDT", CIERRE, "peso=SIN_OBJETIVO vela=0"),
        ] {
            assert_eq!(describir(objetivo, moneda, ahora), texto);
        }
    }

    #[test]
    fn una_descartada_se_anota_una_vez_por_moneda_lado_y_vela() {
        let mut a = Anotadas::default();
        assert!(a.primera(1, "BTCUSDT", true));
        assert!(!a.primera(1, "BTCUSDT", true));
        assert!(a.primera(1, "BTCUSDT", false));
        assert!(a.primera(1, "ETHUSDT", true));
        assert!(a.primera(2, "BTCUSDT", true));
        assert!(!a.primera(2, "BTCUSDT", true));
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
