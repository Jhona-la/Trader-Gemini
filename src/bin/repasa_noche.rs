//! repasa_noche GRABACION SALIDAS CONFIGURACION CARPETA AAAA-MM-DD [LIBRO.json]
//! La fecha es la mañana de Nueva York. Sólo lee material local y ZIP públicos.
use chrono::{NaiveDate, Utc};
use quantum_engine::model_manifest::{sha256_file, sha256_hex, write_atomic};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{BufRead, Read},
    path::{Path, PathBuf},
};

#[path = "repasa_noche/conversion.rs"]
mod conversion;
#[path = "repasa_noche/corrida.rs"]
mod corrida;
#[allow(dead_code)]
#[path = "dirige.rs"]
mod dirige;
#[path = "repasa_noche/mercado.rs"]
mod mercado;
#[path = "repasa_noche/recursos.rs"]
mod recursos;
#[path = "repasa_noche/sesiones.rs"]
mod sesiones;
// El origen BULK ya pertenece a este archivo de la lista blanca.
#[cfg(test)]
#[path = "repasa_noche/pruebas.rs"]
mod pruebas;
#[allow(dead_code)]
#[path = "binance_vision_sync.rs"]
mod vision;

type Resultado<T> = Result<T, Box<dyn std::error::Error>>;
const MINUTO: u64 = 60_000;
const HORA: u64 = 60 * MINUTO;
const DIA: u64 = 24 * HORA;
const VERSION: &str = "e640c935-noche-1";
const ESTRATEGIA: &str = "bolsa_abierta";

fn fecha_utc(t: u64) -> Resultado<NaiveDate> {
    Ok(
        chrono::DateTime::<Utc>::from_timestamp_millis(t.try_into()?)
            .ok_or("fecha inválida")?
            .date_naive(),
    )
}
fn firma(x: &impl Serialize) -> Resultado<String> {
    Ok(sha256_hex(&serde_json::to_vec(x)?))
}
fn huella(p: &Path) -> Resultado<String> {
    Ok(sha256_file(p)?.1)
}
fn lee_json<T: DeserializeOwned>(p: &Path) -> Resultado<T> {
    if fs::metadata(p)?.len() > 16 * 1024 * 1024 {
        return Err("JSON demasiado grande".into());
    }
    let b = fs::read(p)?;
    Ok(serde_json::from_slice(
        b.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&b),
    )?)
}
fn guarda_json(p: &Path, x: &impl Serialize) -> Resultado<()> {
    Ok(write_atomic(p, &serde_json::to_vec(x)?)?)
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Clone)]
struct Identidad {
    noche: String,
    estrategia: String,
    desde: u64,
    hasta: u64,
    dinero: String,
    aprendido: String,
    regla: String,
    opciones: String,
    mercado: String,
    version: String,
}

impl Identidad {
    fn nueva(noche: NaiveDate, c: &corrida::Lectura, o: &corrida::Opciones, mercado: &str) -> Self {
        Self {
            noche: noche.to_string(),
            estrategia: ESTRATEGIA.into(),
            desde: c.desde,
            hasta: c.hasta,
            dinero: c.dinero.to_string(),
            aprendido: o.modelo.clone(),
            regla: o.regla.clone(),
            opciones: o.opciones.clone(),
            mercado: mercado.into(),
            version: VERSION.into(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct Simulacion {
    identidad: Identidad,
    patrimonio: f64,
    decisiones: u64,
}
impl Simulacion {
    fn coteja(&self, id: &Identidad) -> Resultado<()> {
        let s = &self.identidad;
        if (s.noche.as_str(), s.desde, s.hasta) != (id.noche.as_str(), id.desde, id.hasta) {
            return Err("no son la misma noche: fecha o extremos UTC distintos".into());
        }
        if s != id {
            return Err(
                "la simulación tiene otro capital, modelo, regla, versión o mercado".into(),
            );
        }
        if self.decisiones == 0 || !self.patrimonio.is_finite() {
            return Err("simulación incompleta".into());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Par {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sesion: Option<sesiones::Sesion>,
    simulacion: Simulacion,
    lectura: corrida::Lectura,
    mercado: mercado::Mercado,
    de_verdad: f64,
    simulado: f64,
    parada: bool,
}

fn empareja(
    id: &Identidad,
    c: corrida::Lectura,
    s: Simulacion,
    m: mercado::Mercado,
    parada: bool,
) -> Resultado<Par> {
    s.coteja(id)?;
    if (c.desde, c.hasta, c.dinero.to_string()) != (id.desde, id.hasta, id.dinero.clone())
        || m.huella != id.mercado
    {
        return Err("no son la misma noche: cuenta o grabación ajenas".into());
    }
    let de_verdad = (c.final_real - c.dinero) / c.dinero;
    let simulado = (s.patrimonio - c.dinero) / c.dinero;
    if !de_verdad.is_finite() || !simulado.is_finite() {
        return Err("comparación no finita".into());
    }
    Ok(Par {
        sesion: None,
        simulacion: s,
        lectura: c,
        mercado: m,
        de_verdad,
        simulado,
        parada,
    })
}

#[derive(Serialize, Deserialize)]
struct Apunte {
    hora: String,
    noche: String,
    estado: String,
    motivo: Option<String>,
    bytes_descargados: u64,
    peticiones: usize,
    par: Option<Par>,
}

fn diario(raiz: &Path) -> Resultado<Vec<Apunte>> {
    let p = raiz.join("repaso.jsonl");
    if !p.try_exists()? {
        return Ok(vec![]);
    }
    if fs::metadata(&p)?.len() > 32 * 1024 * 1024 {
        return Err("diario demasiado grande".into());
    }
    let mut apuntes = Vec::new();
    for linea in fs::read_to_string(p)?.lines() {
        let a: Apunte = serde_json::from_str(linea)?;
        if let Some(par) = &a.par {
            let id = &par.simulacion.identidad;
            let c = &par.lectura;
            if let Some(s) = &par.sesion {
                s.comprueba(id)?;
            }
            if a.noche != id.noche || (c.desde, c.hasta) != (id.desde, id.hasta) {
                return Err("no son la misma noche: el diario mezcla fechas o extremos UTC".into());
            }
            if a.estado != "aceptada"
                || c.dinero.to_string() != id.dinero
                || par.mercado.huella != id.mercado
                || id.estrategia != ESTRATEGIA
                || par.simulacion.decisiones == 0
                || !(c.dinero > 0.)
                || par.de_verdad != (c.final_real - c.dinero) / c.dinero
                || par.simulado != (par.simulacion.patrimonio - c.dinero) / c.dinero
            {
                return Err("diario incoherente".into());
            }
        } else if a.estado != "excluida" {
            return Err("apunte incompleto".into());
        }
        apuntes.push(a);
    }
    Ok(apuntes)
}

// El JSONL es la fuente. Si hay un corte entre los dos reemplazos, se restaura el CSV
// antes de decidir si hay trabajo. No se publican dos filas para la misma noche.
fn publica(raiz: &Path, apuntes: &[Apunte]) -> Resultado<()> {
    let mut filas = BTreeMap::new();
    for p in apuntes.iter().filter_map(|a| a.par.as_ref()) {
        let i = &p.simulacion.identidad;
        let fila = format!(
            "{};{};{};{:.15};{:.15};{};{}\n",
            i.noche, i.estrategia, i.dinero, p.de_verdad, p.simulado, i.aprendido, i.regla
        );
        if filas.insert((&i.noche, &i.estrategia), fila).is_some() {
            return Err("par repetido en el diario".into());
        }
    }
    let mut csv =
        "noche;estrategia;dinero;de_verdad;simulado;aprendido_sha256;regla_sha256\n".to_owned();
    for fila in filas.into_values() {
        csv.push_str(&fila);
    }
    let p = raiz.join("pares.csv");
    if !fs::read(&p).is_ok_and(|b| b == csv.as_bytes()) {
        write_atomic(&p, csv.as_bytes())?;
    }
    Ok(())
}

fn apunta(raiz: &Path, a: Apunte, anteriores: &mut Vec<Apunte>) -> Resultado<()> {
    if a.par.is_none()
        && anteriores
            .last()
            .is_some_and(|u| u.noche == a.noche && u.motivo == a.motivo && u.par.is_none())
    {
        return Ok(());
    }
    if let Some(viejo) = anteriores
        .iter_mut()
        .find(|u| u.noche == a.noche && u.par.is_some() && a.par.is_some())
    {
        viejo.par = a.par;
    } else {
        anteriores.push(a);
    }
    let mut lineas = Vec::new();
    for x in anteriores.iter() {
        serde_json::to_writer(&mut lineas, x)?;
        lineas.push(b'\n');
    }
    write_atomic(&raiz.join("repaso.jsonl"), &lineas)?;
    publica(raiz, anteriores)
}

struct Trabajo<'a> {
    libro: Option<&'a Path>,
    grabacion: &'a Path,
    salidas: &'a Path,
    configuracion: &'a Path,
    carpeta: &'a Path,
    noche: NaiveDate,
}

impl Trabajo<'_> {
    fn ejecuta(
        &self,
        publicos: &mut mercado::Publicos,
        hecho: Option<&Par>,
    ) -> Resultado<Option<Par>> {
        let (inicio, fin) = corrida::ventana(self.noche)?;
        if fin > Utc::now().timestamp_millis() as u64 {
            return Err("la noche todavía no ha terminado".into());
        }
        let o = corrida::Opciones::lee(self.configuracion, self.salidas)?;
        let c = corrida::lectura(self.salidas, &o, inicio, fin)?;
        let dir = self.carpeta.join(self.noche.to_string());
        let ruta = dir.join("simulado.json");
        if let Some(p) = hecho {
            let id = Identidad::nueva(self.noche, &c, &o, &p.mercado.huella);
            p.simulacion.coteja(&id)?;
            if p.lectura != c {
                return Err("cambió la salida de una noche ya publicada".into());
            }
            let s: Simulacion = lee_json(&ruta)?;
            s.coteja(&id)?;
            if s.patrimonio != p.simulacion.patrimonio {
                return Err("cambió el resultado ya publicado".into());
            }
            let Some(libro) = self.libro else {
                return Ok(None);
            };
            if let Some(sesion) = &p.sesion {
                sesion.coteja(libro, self.configuracion)?;
                return Ok(None);
            }
        }
        if self.libro.is_some() {
            let clave = format!("{};noche;", self.noche);
            if sesiones::tabla(self.carpeta)?
                .lines()
                .any(|s| s.starts_with(&clave))
            {
                return Err("fecha ya publicada sin huella de libro, se conserva".into());
            }
        }
        let plan = self
            .libro
            .map(|ruta| sesiones::Plan::lee(ruta, self.configuracion, &o, &c))
            .transpose()?;
        // Nunca se deja que un TG_SIMULA_* de otra prueba cambie el experimento.
        let permitidas = [
            "PARTE", "IDEAL", "REACCION", "AVERIAS", "GOLPE", "TARDA", "OYE", "ORDENES",
        ];
        if permitidas
            .iter()
            .any(|n| env::var_os(format!("TG_SIMULA_{n}")).is_some())
        {
            return Err("opción de simulación heredada".into());
        }
        for nombre in ["MUEVE", "BOLSA_VUELVE"] {
            if env::var(format!("TG_CARTERA_{nombre}")).ok().as_deref() != o.texto(nombre) {
                return Err("entorno distinto del arranque".into());
            }
        }
        fs::create_dir_all(&dir)?;
        let m = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(mercado::prepara(
                self.grabacion,
                self.carpeta,
                &dir,
                publicos,
                &c,
                fin,
            ))?;
        let id = Identidad::nueva(self.noche, &c, &o, &m.huella);
        let operable = if m.filtrados > 0 {
            dir.join("seleccion")
        } else {
            dir.clone()
        };
        let previa = if ruta.try_exists()? {
            let s = lee_json::<Simulacion>(&ruta)?;
            s.coteja(&id)?;
            Some(s)
        } else {
            None
        };
        let guardar = previa.is_none();
        let (s, sesion) = match (previa, plan.as_ref()) {
            (Some(s), None) => (s, None),
            (previa, plan) => o.simula(&operable, &c, &id, previa, plan)?,
        };
        if guardar {
            guarda_json(&ruta, &s)?;
        }
        if let (Some(s), Some(libro)) = (&sesion, self.libro) {
            s.coteja(libro, self.configuracion)?;
        }
        let sigue = corrida::Opciones::lee(self.configuracion, self.salidas)?;
        let escalon = plan.as_ref().map(|p| p.escalon);
        if sigue.opciones != o.opciones
            || corrida::con_escalon(self.salidas, &sigue, inicio, fin, escalon)? != c
        {
            return Err("la salida o la regla cambió durante el repaso".into());
        }
        let mut par = empareja(&id, c, s, m, o.texto("BOLSA_PARADA") == Some("1"))?;
        par.sesion = sesion;
        Ok(Some(par))
    }

    fn repasa(&self, publicos: &mut mercado::Publicos) -> Resultado<()> {
        // Comprobar el antecesor que existe antes de crear el primer directorio.
        let salidas = self.salidas.canonicalize().ok();
        let tomas = self.grabacion.canonicalize().ok();
        let destino = std::path::absolute(self.carpeta)?;
        let base = destino
            .ancestors()
            .find(|p| p.exists())
            .ok_or("carpeta sin raíz")?
            .canonicalize()?;
        if [salidas, tomas]
            .iter()
            .flatten()
            .any(|p| base.starts_with(p))
        {
            return Err("la carpeta de repaso debe estar fuera de las entradas".into());
        }
        fs::create_dir_all(self.carpeta)?;
        let bloqueo = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.carpeta.join("repaso.lock"))?;
        bloqueo.try_lock().map_err(|_| "ya se está repasando")?;
        let mut anteriores = diario(self.carpeta)?;
        publica(self.carpeta, &anteriores)?;
        let noche = self.noche.to_string();
        let hecho = anteriores
            .iter()
            .filter(|a| a.noche == noche)
            .find_map(|a| a.par.as_ref());
        let resultado = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.ejecuta(publicos, hecho)
        }))
        .unwrap_or_else(|_| Err("falló la lectura o el simulador".into()));
        let (par, motivo) = match resultado {
            Ok(None) => return self.publica_sesiones(&anteriores),
            Ok(Some(p)) => (Some(p), None),
            Err(e) => (None, Some(e.to_string())),
        };
        let estado = if par.is_some() {
            "aceptada"
        } else {
            "excluida"
        }
        .to_owned();
        let a = Apunte {
            hora: Utc::now().to_rfc3339(),
            noche,
            estado,
            motivo: motivo.clone(),
            par,
            bytes_descargados: publicos.bytes,
            peticiones: publicos.pedidos,
        };
        apunta(self.carpeta, a, &mut anteriores)?;
        if let Some(m) = motivo {
            return Err(m.into());
        }
        self.publica_sesiones(&anteriores)
    }

    fn publica_sesiones(&self, apuntes: &[Apunte]) -> Resultado<()> {
        if self.libro.is_some() {
            sesiones::publica(self.carpeta, apuntes)?;
        }
        Ok(())
    }
}

fn main() -> Resultado<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let uso = "repasa_noche GRABACION SALIDAS CONFIGURACION CARPETA AAAA-MM-DD [LIBRO.json]";
    let [grabacion, salidas, configuracion, carpeta, fecha, resto @ ..] = args.as_slice() else {
        return Err(uso.into());
    };
    let libro = match resto {
        [] => None,
        [ruta] => Some(Path::new(ruta)),
        _ => return Err(uso.into()),
    };
    let fecha = fecha.to_str().ok_or("fecha no válida")?;
    let noche = NaiveDate::parse_from_str(fecha, "%Y-%m-%d")?;
    if fecha != noche.to_string() {
        return Err("se necesita AAAA-MM-DD".into());
    }
    let trabajo = Trabajo {
        libro,
        grabacion: Path::new(grabacion),
        salidas: Path::new(salidas),
        configuracion: Path::new(configuracion),
        carpeta: Path::new(carpeta),
        noche,
    };
    recursos::limita()?;
    // Antes de construir Tokio. Sólo estas opciones aún se consultan directamente en el motor.
    if let Ok(o) = corrida::Opciones::lee(trabajo.configuracion, trabajo.salidas) {
        for n in ["MUEVE", "BOLSA_VUELVE"] {
            let clave = format!("TG_CARTERA_{n}");
            if let Some(x) = o.texto(n) {
                env::set_var(clave, x);
            } else {
                env::remove_var(clave);
            }
        }
    }
    let mut publicos = mercado::Publicos::nuevos(trabajo.carpeta);
    trabajo.repasa(&mut publicos)
}
