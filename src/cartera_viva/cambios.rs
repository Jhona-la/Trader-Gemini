//! Los dos motores toman la misma versión entre decisiones.
use super::*;

const HASTA: &str = "TG_CARTERA_HASTA";
const NOMBRES: [&str; 18] = [
    HASTA,
    "TG_CARTERA_BOLSA_QUITA",
    "TG_CARTERA_BOLSA_EN_UNO",
    "TG_CARTERA_BOLSA_PIERDE",
    "TG_CARTERA_BOLSA_SEMANA_DOLARES",
    "TG_CARTERA_BOLSA_APRENDIDO",
    "TG_CARTERA_BOLSA_APRENDIDO_SHA256",
    "TG_CARTERA_BOLSA_SEMANA",
    "TG_CARTERA_BOLSA_SEMANA_SHA256",
    "TG_CARTERA_BOLSA_RESULTADOS",
    "TG_CARTERA_BOLSA_RESULTADOS_SHA256",
    "TG_CARTERA_BOLSA_APERTURAS",
    "TG_CARTERA_BOLSA_APERTURAS_SHA256",
    "TG_CARTERA_BOLSA_FAMILIAS",
    "TG_CARTERA_BOLSA_FAMILIAS_SHA256",
    "TG_CARTERA_BOLSA_SEMANA_QUITA",
    "TG_CARTERA_BOLSA_SEMANA_REGLA",
    "TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256",
];

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub(super) struct Hecho {
    pub(super) numero: u64,
    entorno: Mapa<String>,
}

impl Hecho {
    /// Lo que se sabe de un cambio que hizo otro programa: cuál fue, y no con qué archivos.
    pub(super) fn solo_numero(numero: u64) -> Self {
        Self {
            numero,
            entorno: Mapa::new(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Orden {
    numero: u64,
    desde: Value,
    entorno: Mapa<String>,
}

#[cfg_attr(feature = "repaso-noche", derive(Clone))]
pub(super) struct Lote {
    pub(super) hecho: Arc<Hecho>,
    desde: u64,
    pub(super) hasta: Option<u64>,
    pub(super) ajustes: cerrada::Ajustes,
    pub(super) solo_hora: Option<u64>,
}

fn plazo(antes: Option<u64>, nuevo: Option<u64>, t: u64) -> Resultado<()> {
    if antes != nuevo
        && (nuevo.is_none_or(|h| h <= t) || antes.is_some_and(|h| h.saturating_sub(t) <= HORA_MS))
    {
        return Err("HASTA vencida o en la última hora".into());
    }
    Ok(())
}

#[derive(Default)]
struct Cola {
    #[cfg(feature = "repaso-noche")]
    siguientes: std::collections::VecDeque<Arc<Lote>>,
    #[cfg(feature = "repaso-noche")]
    ultimo_grabado: u64,
    vigente: Option<Arc<Lote>>,
    pendiente: Option<Arc<Lote>>,
    anterior: Option<u64>,
}

#[derive(Clone)]
pub struct Cambios {
    ruta: PathBuf,
    cola: Arc<Mutex<Cola>>,
}

pub(super) struct Lector {
    cambios: Cambios,
    base: Configuracion<'static>,
    inicial: Mapa<String>,
    piso: u64,
    /// Cuándo se rechazó el archivo que hay sólo por la hora: si el reloj vuelve atrás, se mira otra vez.
    rechazo_desde: Option<u64>,
    visto: Option<Resultado<Vec<u8>>>,
}

impl Cambios {
    /// Reconstruye los lotes en orden, sin sondeo ni entorno del ordenador actual. Los que ya habían entrado a la hora en que se
    /// `empieza` mandan desde el principio, con su plazo, sin volver a pedir permiso.
    #[cfg(feature = "repaso-noche")]
    pub fn grabados(
        c: &Configuracion<'_>,
        valores: &BTreeMap<String, String>,
        versiones: &[(String, Value)],
        empieza: u64,
    ) -> Resultado<Option<Self>> {
        if versiones.is_empty() {
            return Ok(None);
        }
        let cambios = Self::nuevo(PathBuf::new());
        let inicial = NOMBRES
            .into_iter()
            .filter_map(|k| Some((k.into(), valores.get(k)?.clone())))
            .collect();
        let mut lector = cambios.lector(c, inicial, None)?;
        let mut lotes = std::collections::VecDeque::new();
        let mut anterior = 0;
        for (anuncio, orden) in versiones {
            let error = |e: String| format!("TG_CARTERA_CAMBIA {anuncio}: {e}");
            lector
                .aplicar(serde_json::to_vec(orden).map_err(|e| e.to_string()), 0)
                .map_err(error)?;
            let mut cola = oido::abre(&cambios.cola);
            let p = cola
                .pendiente
                .take()
                .ok_or_else(|| error("falta lote".into()))?;
            // Si el archivo llegó después de su hora, entró entonces y no antes
            let entra: u64 = (anuncio.split_whitespace())
                .find_map(|x| x.strip_prefix("entra=")?.parse().ok())
                .ok_or_else(|| error("no consta cuándo entró".into()))?;
            let (n, desde, hasta) = (p.hecho.numero, p.desde, p.hasta);
            let huellas: Mapa<_> = p
                .hecho
                .entorno
                .iter()
                .filter(|(k, _)| k.ends_with("_SHA256"))
                .map(|(k, v)| (k.clone(), v))
                .collect();
            if entra <= anterior
                || entra < desde
                || *anuncio
                    != format!("CAMBIO HECHO numero={n} desde={desde} entra={entra} hasta={hasta:?} {huellas:?}")
                || p.ajustes.semana.as_ref().is_some_and(|m| m.hasta > desde)
                || p.ajustes.sabe.as_ref().is_some_and(|m| m.hasta > desde)
            {
                return Err(error("hora, versión o huella incompatible".into()));
            }
            plazo(cola.anterior, hasta, entra).map_err(error)?;
            anterior = entra;
            let p = Arc::new(Lote {
                desde: entra,
                ..Lote::clone(&p)
            });
            cola.anterior = hasta;
            cola.vigente = Some(p.clone());
            lotes.push_back(p);
        }
        let ultimo_grabado = lotes.back().unwrap().hecho.numero;
        let mut vigente = None;
        while lotes.front().is_some_and(|p| p.desde <= empieza) {
            vigente = lotes.pop_front();
        }
        let pendiente = lotes.pop_front();
        *oido::abre(&cambios.cola) = Cola {
            anterior: vigente.as_ref().map_or(c.hasta, |p| p.hasta),
            vigente,
            pendiente,
            ultimo_grabado,
            siguientes: lotes,
            ..Default::default()
        };
        Ok(Some(cambios))
    }

    #[cfg(feature = "repaso-noche")]
    pub(super) fn completo(&self) -> bool {
        let c = oido::abre(&self.cola);
        c.pendiente.is_none()
            && c.siguientes.is_empty()
            && c.vigente
                .as_ref()
                .is_some_and(|p| p.hecho.numero == c.ultimo_grabado)
    }

    pub fn nuevo(ruta: PathBuf) -> Self {
        Self {
            ruta,
            cola: Arc::default(),
        }
    }

    pub(super) fn lector(
        &self,
        c: &Configuracion<'_>,
        mut inicial: Mapa<String>,
        ultimo: Option<&Arc<Hecho>>,
    ) -> Resultado<Lector> {
        if let Some(h) = c.hasta {
            inicial.insert(HASTA.into(), h.to_string());
        }
        let ultimo = ultimo.map(|h| match h.entorno.is_empty() {
            true => Arc::new(Hecho {
                numero: h.numero,
                entorno: inicial.clone(),
            }),
            false => h.clone(),
        });
        let base = Configuracion {
            bolsa: c.bolsa,
            tamano: c.tamano,
            tamano_bolsa: c.tamano_bolsa,
            parejas: c.parejas,
            cada_bolsa: c.cada_bolsa,
            cada_semana: c.cada_semana,
            delante_bolsa: c.delante_bolsa,
            contratos_bolsa: c.contratos_bolsa,
            juntos_bolsa: c.juntos_bolsa,
            ..Default::default()
        };
        let l = Lector {
            cambios: self.clone(),
            base,
            inicial,
            piso: ultimo.as_ref().map_or(0, |h| h.numero),
            rechazo_desde: None,
            visto: None,
        };
        let mut cola = oido::abre(&self.cola);
        cola.anterior = c.hasta;
        if let Some(h) = ultimo {
            // Sin lo que ya había tomado no sigue: con lo de antes decidiría con unos modelos, una lista y una hora viejos.
            let (n, v) = (h.numero, l.cargar(h, 0));
            let v = v.map_err(|e| format!("no se puede volver al cambio {n}: {e}"))?;
            cola.anterior = v.hasta;
            cola.vigente = Some(Arc::new(v));
        }
        Ok(l)
    }

    pub(super) fn iniciar(
        &self,
        c: &Configuracion<'_>,
        r: &Registro,
        otro: Option<&Registro>,
        hora_bolsa: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> Resultado<JoinSet<()>> {
        let ultimo = std::iter::once(r)
            .chain(otro)
            .filter_map(|r| r.diario.cambio.as_ref())
            .max_by_key(|h| h.numero);
        let inicial = NOMBRES
            .into_iter()
            .filter_map(|n| Some((n.into(), std::env::var(n).ok()?)))
            .collect();
        let mut lector = self.lector(c, inicial, ultimo)?;
        // Antes de la primera decisión.
        lector.mirar(hora_bolsa());
        let lector = Arc::new(Mutex::new(lector));
        let mut tareas = JoinSet::new();
        tareas.spawn(async move {
            let mut reloj = tokio::time::interval(Duration::from_secs(5));
            reloj.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            reloj.tick().await;
            loop {
                reloj.tick().await;
                let l = lector.clone();
                let ahora = hora_bolsa();
                if let Err(e) =
                    tokio::task::spawn_blocking(move || oido::abre(&l).mirar(ahora)).await
                {
                    rechazo(e.to_string());
                }
            }
        });
        Ok(tareas)
    }

    pub(super) fn toca(&self, t: u64, n: u64) -> bool {
        let c = oido::abre(&self.cola);
        c.pendiente.as_ref().is_some_and(|p| p.desde <= t)
            || c.vigente.as_ref().is_some_and(|p| p.hecho.numero > n)
    }

    pub(super) fn tomar(&self, t: u64, n: u64) -> Option<Arc<Lote>> {
        let mut c = oido::abre(&self.cola);
        if let Some(p) = c.pendiente.take_if(|p| p.desde <= t) {
            match plazo(c.anterior, p.hasta, t) {
                Ok(()) => {
                    c.anterior = p.hasta;
                    let huellas: Mapa<_> = p
                        .hecho
                        .entorno
                        .iter()
                        .filter(|(k, _)| k.ends_with("_SHA256"))
                        .map(|(k, v)| (k.clone(), v))
                        .collect();
                    let (n, desde, hasta) = (p.hecho.numero, p.desde, p.hasta);
                    println!("CAMBIO HECHO numero={n} desde={desde} entra={t} hasta={hasta:?} {huellas:?}");
                    c.vigente = Some(p);
                    #[cfg(feature = "repaso-noche")]
                    {
                        c.pendiente = c.siguientes.pop_front();
                    }
                }
                Err(e) => rechazo(e),
            }
        }
        c.vigente.as_ref().filter(|p| p.hecho.numero > n).cloned()
    }
}

fn rechazo(e: String) {
    println!("CAMBIO NO {}", e.replace(['\r', '\n'], " "));
}

impl Lector {
    fn mirar(&mut self, ahora: u64) {
        if let Err(e) = self.revisar(ahora) {
            rechazo(e);
        }
    }

    pub(super) fn revisar(&mut self, t: u64) -> Resultado<()> {
        let lectura = match std::fs::read(&self.cambios.ruta) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.visto = None;
                return Ok(());
            }
            r => r.map_err(|e| e.to_string()),
        };
        self.aplicar(lectura, t)
    }

    fn aplicar(&mut self, lectura: Resultado<Vec<u8>>, t: u64) -> Resultado<()> {
        let atras = self.rechazo_desde.is_some_and(|h| t < h);
        if self.visto.as_ref() == Some(&lectura) && !atras {
            return Ok(());
        }
        self.rechazo_desde = None;
        let bytes = self.visto.insert(lectura).as_ref().map_err(Clone::clone)?;
        let orden: Orden =
            serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes))
                .map_err(|e| e.to_string())?;
        let desde = orden
            .desde
            .as_u64()
            .or_else(|| {
                let s = orden.desde.as_str().filter(|s| s.ends_with('Z'))?;
                let h = chrono::DateTime::parse_from_rfc3339(s).ok()?;
                u64::try_from(h.timestamp_millis()).ok()
            })
            .ok_or("desde debe ser UTC")?;
        let numero = orden.numero;
        let (vigente, anterior) = {
            let c = oido::abre(&self.cambios.cola);
            let actual = c.vigente.as_ref().map_or(self.piso, |p| p.hecho.numero);
            if numero == self.piso && numero == actual && actual != 0 {
                return Ok(());
            }
            if numero <= actual
                || c.pendiente
                    .as_ref()
                    .is_some_and(|p| p.hecho.numero >= numero)
            {
                return Err("numero no creciente".into());
            }
            (c.vigente.clone(), c.anterior)
        };
        let mut entorno = vigente
            .as_ref()
            .map_or(&self.inicial, |p| &p.hecho.entorno)
            .clone();
        let solo_hora = orden.entorno.keys().all(|k| k == HASTA);
        for (k, v) in orden.entorno {
            if !NOMBRES.contains(&k.as_str()) {
                return Err(format!("opción no permitida {k}"));
            }
            if v.is_empty() {
                entorno.remove(&k);
            } else {
                entorno.insert(k, v);
            }
        }
        let mut p = self.cargar(Arc::new(Hecho { numero, entorno }), desde)?;
        p.solo_hora = solo_hora.then(|| vigente.as_ref().map_or(0, |v| v.hecho.numero));
        if let Err(error) = plazo(anterior, p.hasta, t.max(desde)) {
            if plazo(anterior, p.hasta, desde).is_ok() {
                self.rechazo_desde = Some(t);
            }
            return Err(error);
        }
        let mut c = oido::abre(&self.cambios.cola);
        if c.vigente.as_ref().map(|v| v.hecho.numero) != vigente.as_ref().map(|v| v.hecho.numero) {
            self.visto = None; // Rehacer sobre la versión que acaba de entrar.
            return Ok(());
        }
        if let Some(p) = c.pendiente.replace(Arc::new(p)) {
            let n = p.hecho.numero;
            println!("CAMBIO SUSTITUIDO numero={n}: lo suyo no entra");
        }
        println!("CAMBIO PREPARADO numero={numero} desde={desde}");
        Ok(())
    }

    fn cargar(&self, hecho: Arc<Hecho>, desde: u64) -> Resultado<Lote> {
        let e = &hecho.entorno;
        let pide = |i: usize| e.get(NOMBRES[i]).map(|x| OsString::from(x.as_str()));
        let numero = |i: usize| {
            e.get(NOMBRES[i])
                .map(|x| x.parse::<f64>())
                .transpose()
                .map_err(|_| format!("{} no es un número", NOMBRES[i]))
        };
        let hasta = e
            .get(HASTA)
            .map(|x| x.parse::<u64>())
            .transpose()
            .map_err(|_| "HASTA no es una hora")?;
        let en_uno = numero(2)?;
        let sabe = aprendido(pide(5), pide(6))?;
        let semana = de_semana(pide(7), pide(8))?;
        let resultados = resultados(pide(9), pide(10))?;
        let aperturas = aperturas(pide(11), pide(12))?;
        let familias = familias(pide(13), pide(14), en_uno)?;
        let repartidor = repartidor(pide(16), pide(17))?;
        let config = Configuracion {
            hasta,
            en_uno,
            pierde_bolsa: numero(3)?,
            dolares_semana: numero(4)?,
            quita_bolsa: e.get(NOMBRES[1]).map(String::as_str),
            quita_semana: e.get(NOMBRES[15]).map(String::as_str),
            aprendido: sabe.as_ref(),
            semana: semana.as_ref(),
            resultados: resultados.as_ref(),
            aperturas: aperturas.as_ref(),
            familias: familias.as_ref(),
            repartidor: repartidor.as_ref(),
            ..self.base
        };
        config.limites()?;
        let ajustes = ajustes(&config)?;
        Ok(Lote {
            hecho,
            desde,
            hasta,
            ajustes,
            solo_hora: None,
        })
    }
}

impl Ronda {
    pub(super) fn actualizar(&mut self, o: &Objetivo, c: &Cuenta, reglas: &Mapa<Reglas>) {
        let Some(v) = &o.vivo else { return };
        self.contratos = Some(v.contratos());
        self.al_segundo = v.cada() == 1_000;
        for (s, &(_, precio)) in &o.pesos {
            let Err(i) = self.nombres.binary_search(s) else {
                continue;
            };
            let Some(&r) = reglas.get(s) else { continue };
            let f = r.limite;
            self.nombres.insert(i, s.clone());
            self.filtros.insert(i, r);
            self.reales.insert(i, Some(precio));
            self.mesa.insertar(
                i,
                Regla {
                    paso: f.step_size,
                    minimo_usdt: f.min_notional,
                    escalon: if o.delante { f.tick_size } else { 0. },
                },
                c.posiciones.get(s).copied().unwrap_or_default(),
            );
        }
        for (i, s) in self.nombres.iter().enumerate() {
            if v.ajustes.quita.contains(s) {
                self.mesa.quiero(i, 0.);
            }
        }
    }
}

#[cfg(all(test, feature = "repaso-noche"))]
#[test]
fn cambios_archivados_validan_el_plazo_al_entrar() {
    let c = Configuracion {
        bolsa: true,
        hasta: Some(4_000_000),
        ..Default::default()
    };
    let orden = serde_json::json!({
        "numero": 1, "desde": 1000, "entorno": {"TG_CARTERA_HASTA": "9000000"}
    });
    // El cambio se pidió a tiempo. A los 400000 ms queda exactamente una hora.
    for (entra, vale) in [(399_999, true), (400_000, false), (400_001, false)] {
        let aviso =
            format!("CAMBIO HECHO numero=1 desde=1000 entra={entra} hasta=Some(9000000) {{}}");
        let versiones = [(aviso, orden.clone())];
        for empieza in [0, entra, 3_999_000] {
            let resultado = Cambios::grabados(&c, &Mapa::new(), &versiones, empieza);
            if vale {
                let cambios = resultado.unwrap().unwrap();
                assert_eq!(cambios.completo(), empieza >= entra);
                let lote = cambios.tomar(empieza.max(entra), 0).unwrap();
                assert_eq!(lote.hasta, Some(9_000_000));
                assert!(cambios.completo());
            } else {
                assert!(matches!(resultado, Err(e) if e.contains("HASTA vencida")));
            }
        }
    }
}
