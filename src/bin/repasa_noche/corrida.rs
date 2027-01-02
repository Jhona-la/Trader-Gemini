//! Sólo las líneas de configuración y de cuenta del mismo arranque.
//! El nombre de salida es hora local. La unión se hace por milisegundos UTC.
use super::*;
use chrono::NaiveDateTime;
use quantum_engine::cartera_viva as cartera;
use std::ffi::OsString;
use strategy_core::{bolsa_abierta::negocia, bolsa_cerrada::cerrada};

pub(super) fn ventana(fecha: NaiveDate) -> Resultado<(u64, u64)> {
    let cero = fecha.and_time(chrono::NaiveTime::MIN);
    let cero = cero.and_utc().timestamp_millis();
    if cero < 1000 * DIA as i64 {
        return Err("fecha fuera del calendario".into());
    }
    let cero = cero as u64;
    let hasta = (13..=15)
        .map(|h| cero + h * HORA)
        .find(|&t| negocia(t))
        .ok_or("sin apertura")?
        + HORA / 2;
    let desde = (0..=6)
        .map(|h| cero - 5 * HORA + h * HORA)
        .find(|&t| !negocia(t) && !cerrada(t));
    let desde = desde.ok_or("fecha de bolsa cerrada")?;
    if (desde..hasta).step_by(HORA as usize).any(cerrada) {
        return Err("fecha de bolsa cerrada".into());
    }
    Ok((desde, hasta))
}

const FIRMADOS: [(&str, &str); 6] = [
    ("SEMANA", "SEMANA"),
    ("APRENDIDO", "APRENDIDO"),
    ("REPARTIDOR", "SEMANA_REGLA"),
    ("RESULTADOS", "RESULTADOS"),
    ("APERTURAS", "APERTURAS"),
    ("FAMILIAS", "FAMILIAS"),
];

#[derive(Deserialize)]
struct Original {
    origen_de_verdad: Option<String>,
    bolsa: bool,
    bolsa_tamano: Option<f64>,
    #[serde(default)]
    parejas: f64,
    hasta: Option<String>,
    entorno: BTreeMap<String, Value>,
}

#[derive(Clone)]
pub(super) struct Opciones {
    pub(super) origen: String,
    valores: BTreeMap<String, String>,
    pub(super) modelo: String,
    pub(super) regla: String,
    pub(super) opciones: String,
    pub(super) fin: Option<u64>,
}

fn hora_local(s: &str) -> Resultado<u64> {
    if let Ok(t) = chrono::DateTime::parse_from_rfc3339(s) {
        return Ok(t.timestamp_millis().try_into()?);
    }
    let t = NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f")?;
    Ok((t.and_utc().timestamp_millis() + 5 * HORA as i64).try_into()?)
}

/// Si el repaso cumple esa opción. Falso, si no cambia nada de lo que se opera; error, si la cambia y no sabe. Es aparte de lo que
/// admite el programa: una opción nueva hay que clasificarla aquí, o el día se aparta.
pub(super) fn se_repite(clave: &str) -> Resultado<bool> {
    match clave.strip_prefix("TG_CARTERA_").unwrap_or_default() {
        "CESTA" | "SALTO" | "VELAS" | "VIGIA" => Ok(false),
        "EMPRESAS" | "CALENDARIO" | "CALENDARIO_SHA256" => {
            Err(format!("{clave}: faltan catálogo, tramos y revisión de la cuenta dedicada").into())
        }
        "TAMANO"
        | "TOPE"
        | "PAREJAS"
        | "BOLSA_TAMANO"
        | "BOLSA_EN_UNO"
        | "BOLSA_PIERDE"
        | "BOLSA_SUELTA"
        | "BOLSA_JUNTOS"
        | "BOLSA_SEMANA_DOLARES"
        | "SEIS"
        | "BOLSA"
        | "BOLSA_APRENDIDO"
        | "BOLSA_APRENDIDO_SHA256"
        | "BOLSA_SEMANA"
        | "BOLSA_SEMANA_SHA256"
        | "BOLSA_RESULTADOS"
        | "BOLSA_RESULTADOS_SHA256"
        | "BOLSA_APERTURAS"
        | "BOLSA_APERTURAS_SHA256"
        | "BOLSA_FAMILIAS"
        | "BOLSA_FAMILIAS_SHA256"
        | "BOLSA_QUITA"
        | "BOLSA_SEMANA_QUITA"
        | "BOLSA_SEMANA_REGLA"
        | "BOLSA_SEMANA_REGLA_SHA256"
        | "BOLSA_CADA"
        | "BOLSA_SEMANA_CADA"
        | "BOLSA_CADA_PRECIO"
        | "BOLSA_PARADA"
        | "A_OSCURAS"
        | "FRENO"
        | "SUELO"
        | "ENSAYO"
        | "BOLSA_VUELVE"
        | "MUEVE"
        | "HASTA"
        | "RELEVO"
        | "RECOGE"
        | "BOLSA_CONTRATOS"
        | "BOLSA_DELANTE"
        | "CAMBIA" => Ok(true),
        _ => Err(format!("{clave} sin clasificar en el repaso").into()),
    }
}

impl Opciones {
    pub(super) fn lee(ruta: &Path, salidas: &Path) -> Resultado<Self> {
        if ruta.extension().and_then(|x| x.to_str()) != Some("json") {
            return Err("se esperaba una configuración JSON".into());
        }
        let origen = ruta.canonicalize()?;
        if origen.starts_with(salidas.canonicalize()?)
            && origen.file_name().and_then(|x| x.to_str()) != Some("configuracion.json")
        {
            return Err("sólo se admite configuracion.json dentro de SALIDAS".into());
        }
        let original: Original = lee_json(ruta)?;
        if !original.bolsa || original.parejas != 0. {
            return Err("TG_CARTERA_BOLSA ausente o TG_CARTERA_PAREJAS distintas de cero".into());
        }
        let mut valores = BTreeMap::new();
        for (clave, v) in original.entorno {
            let clave = clave.to_ascii_uppercase();
            if matches!(&*clave, "TG_MONEDAS_BOT" | "TG_PARTE_CAPITAL") {
                return Err(format!("{clave}: cuenta repartida").into());
            }
            if !clave.starts_with("TG_CARTERA_") {
                continue;
            }
            if !se_repite(&clave)? {
                continue;
            }
            let x = match v {
                Value::String(x) => x,
                Value::Number(n) => n.to_string(),
                _ => return Err(format!("{clave} con tipo inválido").into()),
            };
            if valores.insert(clave, x).is_some() {
                return Err("opción repetida".into());
            }
        }
        if let Some(t) = original.bolsa_tamano {
            if valores
                .get("TG_CARTERA_BOLSA_TAMANO")
                .is_some_and(|v| v.parse::<f64>().ok() != Some(t))
            {
                return Err("dos tamaños de bolsa".into());
            }
            valores.insert("TG_CARTERA_BOLSA_TAMANO".into(), t.to_string());
        }
        cartera::opciones(valores.iter().map(|(k, v)| (k.into(), v.into())))?;
        let origen = match original.origen_de_verdad.as_deref() {
            Some("cinta") => "cinta",
            Some("cuenta") => "cuenta",
            None => "sin_acreditar",
            _ => return Err("origen_de_verdad inválido".into()),
        };
        let mut o = Self {
            origen: origen.into(),
            valores,
            modelo: String::new(),
            regla: String::new(),
            opciones: String::new(),
            fin: None,
        };
        if o.texto("BOLSA").is_some_and(|x| x != "1")
            || o.texto("RELEVO") == Some("1")
            || o.numero::<f64>("PAREJAS")?.unwrap_or(0.) != 0.
        {
            return Err(
                "TG_CARTERA_BOLSA, TG_CARTERA_RELEVO o TG_CARTERA_PAREJAS incompatibles".into(),
            );
        }
        if o.texto("SEIS").is_some_and(|x| x != "1") {
            return Err("TG_CARTERA_SEIS apagada".into());
        }
        if o.numero::<f64>("A_OSCURAS")?
            .is_some_and(|x| !x.is_finite() || x <= 0. || o.texto("TOPE").is_none())
        {
            return Err("TG_CARTERA_A_OSCURAS requiere valor positivo y TG_CARTERA_TOPE".into());
        }
        o.fin = match o.numero("HASTA")? {
            Some(t) => Some(t),
            None => original.hasta.as_deref().map(hora_local).transpose()?,
        };
        for (_, nombre) in FIRMADOS {
            let (p, h) = o.archivo(nombre);
            match (p, h) {
                (None, None) => continue,
                (Some(p), Some(h)) => {
                    let p = PathBuf::from(p);
                    let extension = if matches!(nombre, "SEMANA" | "APRENDIDO") {
                        "bin"
                    } else {
                        "json"
                    };
                    if p.extension().and_then(|e| e.to_str()) != Some(extension)
                        || p.canonicalize()?.starts_with(salidas.canonicalize()?)
                        || fs::metadata(&p)?.len() > 64 * 1024 * 1024
                        || h != OsString::from(huella(&p)?)
                    {
                        return Err(format!("archivo o huella inválida para {nombre}").into());
                    }
                }
                _ => return Err(format!("falta archivo o huella de {nombre}").into()),
            }
        }
        o.modelo = o
            .texto("BOLSA_SEMANA_SHA256")
            .ok_or("falta lo aprendido entre semana")?
            .into();
        let mut efectivos = o.valores.clone();
        for (_, nombre) in FIRMADOS {
            efectivos.remove(&format!("TG_CARTERA_BOLSA_{nombre}"));
        }
        for nombre in ["HASTA", "SEIS", "ENSAYO"] {
            efectivos.remove(&format!("TG_CARTERA_{nombre}"));
        }
        o.opciones = firma(&(&efectivos, o.fin))?;
        efectivos.remove("TG_CARTERA_BOLSA_SEMANA_SHA256");
        efectivos.remove("TG_CARTERA_BOLSA_APRENDIDO_SHA256");
        o.regla = match o.texto("BOLSA_SEMANA_REGLA_SHA256") {
            Some(h) => h.into(),
            None => firma(&efectivos)?,
        };
        Ok(o)
    }
    pub(super) fn texto(&self, n: &str) -> Option<&str> {
        self.valores
            .get(&format!("TG_CARTERA_{n}"))
            .map(String::as_str)
    }
    fn numero<T: std::str::FromStr>(&self, n: &str) -> Resultado<Option<T>> {
        Ok(self
            .texto(n)
            .map(str::parse)
            .transpose()
            .map_err(|_| format!("número inválido en {n}"))?)
    }
    fn archivo(&self, nombre: &str) -> (Option<OsString>, Option<OsString>) {
        let n = format!("BOLSA_{nombre}");
        (
            self.texto(&n).map(Into::into),
            self.texto(&format!("{n}_SHA256")).map(Into::into),
        )
    }
    fn tamano(&self) -> Resultado<f64> {
        Ok(self
            .numero("BOLSA_TAMANO")?
            .or(self.numero("TAMANO")?)
            .unwrap_or(1.))
    }

    pub(super) fn repartidor(&self) -> Resultado<Option<std::sync::Arc<cartera::Repartidor>>> {
        let (r, h) = self.archivo("SEMANA_REGLA");
        Ok(cartera::repartidor(r, h)?)
    }

    pub(super) fn simula(
        &self,
        carpeta: &Path,
        c: &Lectura,
        id: &Identidad,
        previa: Option<Simulacion>,
        plan: Option<&sesiones::Plan>,
    ) -> Resultado<(Simulacion, Option<sesiones::Sesion>)> {
        let (r, h) = self.archivo("SEMANA");
        let semana = cartera::de_semana(r, h)?.ok_or("falta el modelo de semana")?;
        let (r, h) = self.archivo("APRENDIDO");
        let sabe = cartera::aprendido(r, h)?;
        if semana.hasta > c.desde || sabe.as_ref().is_some_and(|s| s.hasta > c.desde) {
            return Err("modelo posterior al arranque".into());
        }
        let regla = match plan {
            Some(p) => Some(p.original.clone()),
            None => self.repartidor()?,
        };
        let (r, h) = self.archivo("RESULTADOS");
        let resultados = cartera::resultados(r, h)?;
        let (r, h) = self.archivo("APERTURAS");
        let aperturas = cartera::aperturas(r, h)?;
        let (r, h) = self.archivo("FAMILIAS");
        let en_uno = self.numero("BOLSA_EN_UNO")?;
        let familias = cartera::familias(r, h, en_uno)?;
        let comun = cartera::Configuracion {
            activa: true,
            bolsa: true,
            hasta: self.fin,
            recoge: self.numero("RECOGE")?.unwrap_or(0),
            tamano: self.numero("TAMANO")?.unwrap_or(1.),
            tamano_bolsa: Some(self.tamano()?),
            tope: self.numero("TOPE")?,
            freno: self.numero("FRENO")?,
            suelo: self.numero("SUELO")?,
            referencia: Some((c.desde / DIA, c.base)),
            aprendido: sabe.as_ref(),
            semana: Some(&semana),
            cada_bolsa: self.numero("BOLSA_CADA")?,
            cada_semana: self.numero("BOLSA_SEMANA_CADA")?,
            en_uno,
            cada_precio: self.texto("BOLSA_CADA_PRECIO") == Some("1"),
            pierde_bolsa: self.numero("BOLSA_PIERDE")?,
            dolares_semana: self.numero("BOLSA_SEMANA_DOLARES")?,
            delante_bolsa: self.texto("BOLSA_DELANTE") == Some("1"),
            contratos_bolsa: self.numero("BOLSA_CONTRATOS")?,
            quita_bolsa: self.texto("BOLSA_QUITA"),
            quita_semana: self.texto("BOLSA_SEMANA_QUITA"),
            suelta_bolsa: self.numero("BOLSA_SUELTA")?,
            juntos_bolsa: self.numero("BOLSA_JUNTOS")?,
            resultados: resultados.as_ref(),
            aperturas: aperturas.as_ref(),
            familias: familias.as_ref(),
            ..Default::default()
        };
        // Un reloj, directorio, registro y Grabada nuevos incluso para dos reglas iguales.
        type Ensayo = (f64, u64, BTreeMap<String, f64>);
        let una = |r: Option<&std::sync::Arc<cartera::Repartidor>>| -> Resultado<Ensayo> {
            let trabajo = carpeta.join(format!("motor-{}", uuid::Uuid::now_v7()));
            fs::create_dir(&trabajo)?;
            let cambios = cartera::Cambios::grabados(&comun, &self.valores, &c.cambios, c.desde)?;
            let config = cartera::Configuracion {
                cambia: cambios.as_ref(),
                estado: &trabajo.join("estado.json"),
                alto: &trabajo.join("ALTO"),
                repartidor: r,
                ..comun
            };
            let (desde, hasta, patrimonio, decisiones, volumen) =
                tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .start_paused(true)
                    .build()?
                    .block_on(cartera::repasa_bolsa(
                        carpeta,
                        c.desde,
                        c.hasta,
                        c.dinero,
                        &c.inicial,
                        self.texto("BOLSA_PARADA") == Some("1"),
                        self.numero("A_OSCURAS")?,
                        config,
                    ))?;
            if (desde, hasta) != (c.desde, c.hasta) || decisiones == 0 || !patrimonio.is_finite() {
                return Err("simulación incompleta o de otra noche".into());
            }
            Ok((patrimonio, decisiones, volumen))
        };
        let s = match previa {
            Some(s) => s,
            None => {
                let (patrimonio, decisiones, volumen) = una(regla.as_ref())?;
                Simulacion {
                    identidad: id.clone(),
                    patrimonio,
                    decisiones,
                    volumen,
                }
            }
        };
        s.coteja(id)?;
        let grupo = plan
            .map(|p| p.compara(c, &s, |r| una(Some(r)).map(|(p, d, _)| (p, d))))
            .transpose()?;
        Ok((s, grupo))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(super) struct Lectura {
    pub(super) desde: u64,
    pub(super) hasta: u64,
    pub(super) dinero: f64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) inicial: BTreeMap<String, (f64, f64, f64)>,
    pub(super) final_real: f64,
    pub(super) volumen: BTreeMap<String, f64>,
    /// Hora, contrato y tipo de cada pago por mantener.
    pub(super) pagos: Vec<(u64, String, f64)>,
    /// Con cuánto empezó el día UTC: de ahí sale el freno.
    pub(super) base: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) cambios: Vec<(String, Value)>,
    evidencia: String,
    muestras: usize,
    mayor_pausa_ms: u64,
    salida: String,
    pierde_anunciado: bool,
}

fn es_salida(s: &str) -> bool {
    let Some(n) = s
        .strip_prefix("salida_")
        .and_then(|n| n.strip_suffix(".txt"))
    else {
        return false;
    };
    n.len() == 15
        && n.as_bytes()[8] == b'_'
        && NaiveDateTime::parse_from_str(n, "%Y%m%d_%H%M%S").is_ok()
}

fn cuenta(linea: &str) -> Resultado<(u64, f64, Option<usize>)> {
    let mut p = linea.split_whitespace();
    let ms = p.next().ok_or("cuenta sin hora")?.parse()?;
    let x: f64 = p
        .next()
        .and_then(|v| v.strip_prefix("patrimonio="))
        .ok_or("cuenta sin patrimonio")?
        .parse()?;
    if !(x.is_finite() && x > 0.) {
        return Err("patrimonio inválido".into());
    }
    let posiciones = p
        .find_map(|v| v.strip_prefix("posiciones="))
        .map(str::parse)
        .transpose()?;
    Ok((ms, x, posiciones))
}

fn contrasta(lineas: &[String], o: &Opciones, desde: u64) -> Resultado<bool> {
    let mut firmas = BTreeSet::new();
    let mut vistas = BTreeSet::new();
    for linea in lineas {
        let p: Vec<_> = linea.split_whitespace().collect();
        let igual = |x: &str, n: &str, defecto: Option<f64>| -> Resultado<()> {
            if Some(x.trim_end_matches(':').parse::<f64>()?) != o.numero(n)?.or(defecto) {
                return Err(format!("cambió la regla: {n}").into());
            }
            Ok(())
        };
        match p.as_slice() {
            ["BOLSA", tipo, resto @ ..] if FIRMADOS.iter().any(|a| a.0 == *tipo) => {
                let firmado = FIRMADOS.iter().find(|a| a.0 == *tipo);
                let (_, n) = firmado.ok_or("anuncio sin firma")?;
                let h = resto
                    .iter()
                    .find_map(|x| x.strip_prefix("sha256="))
                    .ok_or("anuncio sin huella")?;
                if o.texto(&format!("BOLSA_{n}_SHA256")) != Some(h) {
                    return Err(format!("cambió la regla o el modelo: {tipo}").into());
                }
                if matches!(*tipo, "SEMANA" | "APRENDIDO") {
                    let t: u64 = resto
                        .iter()
                        .find_map(|x| x.strip_prefix("hasta="))
                        .ok_or("modelo sin fecha")?
                        .parse()?;
                    if t > desde {
                        return Err("aprendido con datos del futuro".into());
                    }
                }
                firmas.insert(*tipo);
            }
            // La misma regla firmada puede pasar de escalón sin un CAMBIO HECHO.
            ["BOLSA", "ENTRE", "SEMANA,", "CON", ..] if o.texto("BOLSA_SEMANA_REGLA").is_some() => {
            }
            ["BOLSA", "CADA", "PRECIO", ..] if o.texto("BOLSA_CADA_PRECIO") == Some("1") => {}
            ["BOLSA", "CADA", x, "s"] => {
                igual(x, "BOLSA_CADA", Some(60.))?;
                vistas.insert("cada");
            }
            ["BOLSA", "ENTRE", "SEMANA,", "CADA", x, "s"] => {
                igual(x, "BOLSA_SEMANA_CADA", Some(60.))?;
                vistas.insert("semana");
            }
            ["BOLSA", "ENTRE", "SEMANA,", "COMO", "MUCHO", x, "DOLARES", "EN", "UNO"] => {
                igual(x, "BOLSA_SEMANA_DOLARES", None)?;
                vistas.insert("dolares");
            }
            ["BOLSA", "TAMANO", x, "veces", ..] => {
                if x.parse::<f64>()? != o.tamano()? {
                    return Err("cambió la regla: tamaño".into());
                }
                vistas.insert("tamano");
            }
            ["BOLSA", "EN", "UNO", x, otros @ ..] => {
                igual(x, "BOLSA_EN_UNO", None)?;
                vistas.insert("uno");
                if let ["PIERDE", pierde, ..] = otros {
                    igual(pierde, "BOLSA_PIERDE", Some(0.09))?;
                    vistas.insert("pierde");
                } else if !x.ends_with(':') {
                    return Err("anuncio de riesgo incompleto".into());
                }
            }
            ["BOLSA", "SIN", ..] => {
                let texto = linea
                    .strip_prefix("BOLSA SIN ")
                    .ok_or("exclusiones ilegibles")?;
                let lista: BTreeSet<String> =
                    serde_json::from_str(&texto.replace('{', "[").replace('}', "]"))?;
                let esperada: BTreeSet<String> = o
                    .texto("BOLSA_QUITA")
                    .unwrap_or("")
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                if lista != esperada {
                    return Err("cambió la regla: exclusiones".into());
                }
                vistas.insert("quita");
            }
            _ => return Err("cambió la regla o hay un anuncio ilegible".into()),
        }
    }
    for (tipo, n) in FIRMADOS {
        if o.texto(&format!("BOLSA_{n}")).is_some() && !firmas.contains(tipo) {
            return Err(format!("falta confirmar {tipo} en la salida").into());
        }
    }
    if !["cada", "semana", "tamano"]
        .iter()
        .all(|s| vistas.contains(s))
        || [
            ("BOLSA_EN_UNO", "uno"),
            ("BOLSA_SEMANA_DOLARES", "dolares"),
            ("BOLSA_QUITA", "quita"),
        ]
        .iter()
        .any(|(k, v)| o.texto(k).is_some_and(|s| !s.is_empty()) && !vistas.contains(v))
    {
        return Err("no constan todas las opciones en la salida".into());
    }
    Ok(vistas.contains("pierde"))
}

/// El programa habla una vez por minuto. Dos minutos de silencio ya no
/// distinguen una parada de una cuenta quieta.
pub(super) fn lectura(salidas: &Path, o: &Opciones, inicio: u64, fin: u64) -> Resultado<Lectura> {
    con_escalon(salidas, o, inicio, fin, None)
}

pub(super) fn con_escalon(
    salidas: &Path,
    o: &Opciones,
    inicio: u64,
    fin: u64,
    escalon: Option<f64>,
) -> Resultado<Lectura> {
    const PAUSA: u64 = 120_000;
    let mut elegida = None;
    for e in fs::read_dir(salidas)? {
        let e = e?;
        let nombre = e.file_name().to_string_lossy().into_owned();
        if !es_salida(&nombre) || !e.file_type()?.is_file() {
            continue;
        }
        let mut avisos = Vec::new();
        let mut bytes_avisos = 0;
        let mut datos = Vec::new();
        let mut cambios = Vec::new();
        let mut ensayo = None;
        let mut ajenas = false;
        let mut coincide = true;
        let mut corte = 0;
        let mut arranque = false;
        let mut lector = std::io::BufReader::new(fs::File::open(e.path())?);
        let mut bytes = Vec::new();
        loop {
            bytes.clear();
            if lector
                .by_ref()
                .take(1024 * 1024)
                .read_until(b'\n', &mut bytes)?
                == 0
            {
                break;
            }
            if !bytes.ends_with(b"\n") {
                if bytes.len() == 1024 * 1024 {
                    return Err("línea de salida demasiado larga".into());
                }
                break;
            }
            let texto = String::from_utf8_lossy(&bytes);
            let l = texto.trim().trim_start_matches('\u{feff}');
            if let Some(x) = l.strip_prefix("ENSAYO de 50 dólares, aparte ") {
                ensayo = x.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.);
            }
            if let Some(x) = l.strip_prefix("CUENTA ") {
                if let Ok((t, _, posiciones)) = cuenta(x) {
                    ajenas |= (inicio..fin).contains(&t) && posiciones != Some(0);
                }
            }
            if let Some(resto) = l.strip_prefix("BOLSA CUENTA ") {
                let ms = resto
                    .split_whitespace()
                    .next()
                    .ok_or("sin hora")?
                    .parse::<u64>()?;
                if ms < inicio {
                    if !datos.is_empty() {
                        return Err("reloj de cuenta invertido".into());
                    }
                    continue;
                }
                if ms >= fin {
                    break;
                }
                if !coincide {
                    return Err("el escalón anunciado no coincide con el del libro".into());
                }
                if datos.is_empty() {
                    arranque = avisos
                        .iter()
                        .any(|a: &String| a.starts_with("BOLSA SEMANA "));
                }
                if datos.len() > 2000 {
                    return Err("demasiadas lecturas de cuenta".into());
                }
                datos.push(cuenta(resto)?);
                corte = avisos.len();
            } else if l.starts_with("CAMBIO HECHO ")
                || l.starts_with("BOLSA CAMBIO ")
                || [
                    "BOLSA CADA ",
                    "BOLSA ENTRE SEMANA,",
                    "BOLSA TAMANO ",
                    "BOLSA EN UNO ",
                    "BOLSA SIN ",
                ]
                .iter()
                .any(|s| l.starts_with(*s))
                || FIRMADOS
                    .iter()
                    .any(|(tipo, _)| l.starts_with(&format!("BOLSA {tipo} ")))
            {
                if l.starts_with("BOLSA CAMBIO ") {
                    return Err("TG_CARTERA_CAMBIA: falta CAMBIO HECHO identificable".into());
                }
                if l.starts_with("CAMBIO HECHO ") {
                    let t = l
                        .split_whitespace()
                        .find_map(|x| x.strip_prefix("entra="))
                        .and_then(|s| s.parse::<u64>().ok());
                    if t.is_some_and(|t| t >= fin) {
                        continue;
                    }
                    cambios.push(l.to_owned());
                    if cambios.len() > 128 || l.len() > 4096 {
                        return Err("TG_CARTERA_CAMBIA: historial excesivo".into());
                    }
                    continue;
                }
                bytes_avisos += l.len();
                if avisos.len() > 50_000 || bytes_avisos > 8 * 1024 * 1024 {
                    return Err("salida demasiado grande".into());
                }
                if l.len() > 4096 {
                    return Err("anuncio demasiado largo".into());
                }
                if l.starts_with("BOLSA ENTRE SEMANA, CON ") {
                    if let Some(esperado) = escalon {
                        let dicho = l.split_once("Manda { desde: ").and_then(|(_, s)| {
                            s.split([',', ' ', '}']).next()?.parse::<f64>().ok()
                        });
                        coincide = (datos.is_empty() || coincide) && dicho == Some(esperado);
                    }
                    avisos.push("BOLSA ENTRE SEMANA, CON".to_owned());
                } else if l.starts_with("BOLSA CADA PRECIO ") {
                    avisos.push("BOLSA CADA PRECIO".to_owned());
                } else if l.starts_with("BOLSA TAMANO ") {
                    avisos.push(l.split_whitespace().take(4).collect::<Vec<_>>().join(" "));
                } else {
                    avisos.push(l.to_owned());
                }
            }
        }
        let (Some(&(desde, dinero, posiciones)), Some(&(hasta, acaba, finales))) =
            (datos.first(), datos.last())
        else {
            continue;
        };
        if elegida.is_some() {
            return Err("programa interrumpido: más de una corrida".into());
        }
        if o.texto("ENSAYO").is_some_and(|x| !x.is_empty()) && ensayo.is_none() {
            return Err("TG_CARTERA_ENSAYO: falta el anuncio de la reserva".into());
        }
        // CUENTA y empieza.0 son patrimonio e inicio del diario, ambos ya netos.
        let mut versiones = Vec::new();
        let mut acumulado = 0;
        for anuncio in cambios {
            let n = anuncio
                .split_whitespace()
                .nth(2)
                .and_then(|x| x.strip_prefix("numero="))
                .and_then(|x| x.parse::<u64>().ok())
                .ok_or("TG_CARTERA_CAMBIA sin número")?;
            let nombre = format!("cambio-{n}.json");
            let error = format!("cambió la regla: TG_CARTERA_CAMBIA requiere {nombre}");
            if o.texto("CAMBIA").is_none_or(str::is_empty) || escalon.is_some() {
                return Err(format!("{error} y corrida sin libro alternativo").into());
            }
            acumulado += fs::metadata(salidas.join(&nombre))
                .map_err(|e| format!("{error}: {e}"))?
                .len();
            if acumulado > 1024 * 1024 {
                return Err(format!("{error}: historial excesivo").into());
            }
            let orden: Value =
                lee_json(&salidas.join(&nombre)).map_err(|e| format!("{error}: {e}"))?;
            versiones.push((anuncio, orden));
        }
        if !arranque {
            return Err("no consta el arranque de la regla".into());
        }
        let pierde_anunciado = contrasta(&avisos[..corte], o, desde)?;
        let mut mayor_pausa_ms = 0;
        for p in datos.windows(2) {
            if p[1].0 <= p[0].0 {
                return Err("cuenta repetida o fuera de orden".into());
            }
            mayor_pausa_ms = mayor_pausa_ms.max(p[1].0 - p[0].0);
        }
        if desde - inicio > PAUSA
            || fin - hasta > PAUSA
            || mayor_pausa_ms > PAUSA
            || datos.len() < 2
            || versiones.is_empty() && o.fin.is_some_and(|t| t < hasta)
        {
            return Err("programa interrumpido: extremos o continuidad sin acreditar".into());
        }
        let ruta = salidas.join(format!("llenados-{inicio}.json"));
        let evidencia = huella(&ruta).map_err(|e| format!("sin evidencia de llenados: {e}"))?;
        let registro: Registro = lee_json(&ruta)?;
        if o.texto("TOPE").is_some() && (registro.otro_motor != Some(false) || ajenas) {
            return Err(
                "TG_CARTERA_TOPE: otro motor activo o sin constancia de inactividad en llenados"
                    .into(),
            );
        }
        let pagos = registro.pagos.clone();
        let (base, frenada, abiertas) = registro.empieza;
        if frenada || !base.is_finite() || base <= 0. {
            return Err("empezó con el freno echado o sin base del día".into());
        }
        if abiertas != 0 {
            return Err("empezó con órdenes ya puestas".into());
        }
        let inicial = registro.inicial.clone();
        let (volumen, ganado) = registro.concilia(desde, hasta, posiciones, finales)?;
        // El freno mira la cuenta entera. Si con lo que puso o quitó el otro motor pudo cambiar, no se puede repetir
        let otro = acaba - dinero - ganado;
        if o.texto("TOPE").is_some() && otro.abs() > 0.01 {
            return Err("TG_CARTERA_TOPE: saldo incompatible con Bolsa sola".into());
        }
        let peor = datos.iter().map(|d| d.1).fold(f64::INFINITY, f64::min);
        let (freno, suelo) = (o.numero("FRENO")?, o.numero("SUELO")?);
        let piso = cartera::piso_del_dia(base.max(dinero), freno, o.tamano()?, suelo);
        if otro.abs() > 0.01 && peor - otro.max(0.) <= piso {
            return Err("el freno del día dependió del otro motor".into());
        }
        if huella(&ruta)? != evidencia {
            return Err("cambiaron los llenados".into());
        }
        let evidencia = if versiones.is_empty() && ensayo.is_none() {
            evidencia
        } else {
            firma(&(&evidencia, ensayo, &versiones))?
        };
        elegida = Some(Lectura {
            cambios: versiones,
            inicial,
            volumen,
            pagos,
            base,
            evidencia,
            desde,
            hasta,
            dinero,
            // En la cuenta también gana y pierde el otro motor: aquí sólo entra lo de estos contratos
            final_real: dinero + ganado,
            muestras: datos.len(),
            mayor_pausa_ms,
            salida: nombre,
            pierde_anunciado,
        });
    }
    elegida.ok_or_else(|| "no son la misma noche o faltan lecturas del programa".into())
}

// Cantidades con signo. El resumen por orden procede del extracto independiente.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registro {
    desde: u64,
    hasta: u64,
    /// Cantidad con signo, entrada media y marca en desde.
    inicial: BTreeMap<String, (f64, f64, f64)>,
    /// Lo que se lleva al acabar, y a qué marca.
    cierre: BTreeMap<String, (f64, f64)>,
    ordenes: Vec<(String, String, f64, f64)>,
    ejecuciones: Vec<(u64, String, String, String, f64, f64, f64)>,
    pagos: Vec<(u64, String, f64)>,
    /// Lo que cobró la cuenta, o pagó si es negativo, en cada pago por mantener de lo que llevaba.
    cobros: Vec<(u64, String, f64)>,
    /// Si el otro motor tuvo algo puesto, llevó algo u operó en esas horas, según la cuenta. `None`, no consta.
    otro_motor: Option<bool>,
    /// Al empezar: la base del freno, si ya estaba echado, y cuántas órdenes había puestas.
    empieza: (f64, bool, usize),
}
impl Registro {
    fn concilia(
        self,
        desde: u64,
        hasta: u64,
        iniciales: Option<usize>,
        finales: Option<usize>,
    ) -> Resultado<(BTreeMap<String, f64>, f64)> {
        if (self.desde, self.hasta) != (desde, hasta)
            || iniciales != Some(self.inicial.len())
            || finales != Some(self.cierre.len())
        {
            return Err("inventario o intervalo sin acreditar".into());
        }
        let mut cobrados = BTreeSet::new();
        for (t, s, tipo) in &self.pagos {
            // La bolsa los fecha unos milisegundos después de la hora
            if *t <= desde
                || *t > hasta
                || t % HORA >= 1000
                || !(-0.1..=0.1).contains(tipo)
                || !cobrados.insert((t / HORA, s))
            {
                return Err("pago inválido o repetido".into());
            }
        }
        let mut ganado = 0.;
        let mut posiciones = BTreeMap::<String, f64>::new();
        for (s, &(q, entrada, marca)) in &self.inicial {
            if s.trim().is_empty()
                || !q.is_finite()
                || q.abs() <= 1e-10
                || !(entrada.is_finite() && entrada > 0. && marca.is_finite() && marca > 0.)
                || !(q * (marca - entrada)).is_finite()
            {
                return Err("posición inicial inválida".into());
            }
            posiciones.insert(s.clone(), q);
            ganado -= q * marca;
        }
        let mut cobros = BTreeMap::new();
        for (t, s, x) in &self.cobros {
            if !x.is_finite() || cobros.insert((t / HORA, s), x).is_some() {
                return Err("cobro inválido o repetido".into());
            }
            ganado += x;
        }
        // Un cobro por cada pago de lo que se llevaba a esa hora, y con el signo que toca
        for (t, s, tipo) in &self.pagos {
            let antes = (self.ejecuciones.iter()).filter(|e| e.1 == *s && e.0 <= t / HORA * HORA);
            let mut cantidad = antes.map(|e| e.4).sum::<f64>();
            if let Some(q) = posiciones.get(s) {
                if t / HORA * HORA <= desde {
                    return Err("pago ambiguo en la foto inicial".into());
                }
                cantidad += q;
            }
            let paga = cantidad * tipo;
            let cobra = cobros.remove(&(t / HORA, s)).copied().unwrap_or(0.);
            if match paga.abs() > 1e-15 {
                true => paga * cobra >= 0.,
                false => cobra != 0.,
            } {
                return Err(format!("no cuadra lo que {s} pagó por mantener").into());
            }
        }
        if !cobros.is_empty() {
            return Err("cobro sin pago".into());
        }
        let mut pendientes = BTreeMap::new();
        for (s, o, q, coste) in self.ordenes {
            if s.is_empty()
                || o.is_empty()
                || q == 0.
                || pendientes.insert((s, o), (q, coste)).is_some()
            {
                return Err("orden inválida o repetida".into());
            }
        }
        let mut vistos = BTreeSet::new();
        let mut volumen = BTreeMap::<String, f64>::new();
        for (t, s, o, id, q, p, coste) in self.ejecuciones {
            if t <= desde
                || t > hasta
                || id.is_empty()
                || q == 0.
                || p <= 0.
                || !vistos.insert((s.clone(), id))
            {
                return Err("ejecución inválida o duplicada".into());
            }
            let (resto, gasto) = pendientes
                .get_mut(&(s.clone(), o))
                .ok_or("ejecución sin orden")?;
            if resto.signum() != q.signum() {
                return Err("lado contrario al de la orden".into());
            }
            *resto -= q;
            *gasto -= coste;
            ganado -= q * p + coste;
            *posiciones.entry(s.clone()).or_default() += q;
            *volumen.entry(s).or_default() += q.abs() * p;
        }
        if pendientes
            .values()
            .any(|(q, c)| q.abs() > 1e-10 || c.abs() > 1e-10)
        {
            return Err("orden sin conciliar: faltan cantidades o costes".into());
        }
        posiciones.retain(|_, q| q.abs() > 1e-10);
        ganado += self.cierre.values().map(|(q, p)| q * p).sum::<f64>();
        if posiciones.len() != self.cierre.len()
            || self.cierre.iter().any(|(s, (q, p))| {
                !(*p > 0.) || *q == 0. || posiciones.get(s).is_none_or(|x| (x - q).abs() > 1e-10)
            })
            || volumen.values().any(|v| !v.is_finite())
            || !ganado.is_finite()
        {
            return Err("posición final sin explicar".into());
        }
        Ok((volumen, ganado))
    }
}

#[test]
fn hereda_cobra_y_cambia_de_lado() {
    let foto = || {
        serde_json::from_value::<Registro>(json!({
            "desde": 1, "hasta": HORA + 2, "empieza": [1000, false, 0],
            "inicial": {"X": [2, 80, 100]}, "cierre": {"X": [-1, 105]},
            "ordenes": [["X", "a", -3, 1]],
            "ejecuciones": [[HORA + 1, "X", "a", "1", -3, 110, 1]],
            "pagos": [[HORA, "X", 0.01]], "cobros": [[HORA, "X", -2]]
        }))
        .unwrap()
    };
    let concilia = |r: Registro| r.concilia(1, HORA + 2, Some(1), Some(1));
    let (volumen, ganado) = concilia(foto()).unwrap();
    assert_eq!((volumen["X"], ganado), (330., 22.));
    let mut plana = foto();
    plana.inicial.clear();
    plana.cierre.insert("X".into(), (-3., 105.));
    plana.cobros.clear();
    let (_, g) = plana.concilia(1, HORA + 2, Some(0), Some(1)).unwrap();
    assert_eq!(g.to_bits(), (330_f64 - 1. - 315.).to_bits());
    assert!(foto().concilia(1, HORA + 2, Some(0), Some(1)).is_err());
    let mut r = foto();
    r.cobros.clear();
    assert!(concilia(r).is_err());
    let mut r = foto();
    r.inicial.get_mut("X").unwrap().2 = 0.;
    assert!(concilia(r).is_err());
}
