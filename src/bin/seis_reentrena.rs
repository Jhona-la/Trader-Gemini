//! seis_reentrena CARPETA_DE_DATOS PRIMER_DIA_DE_UN_MES SALIDA
//! Las horas son aperturas UTC desde la época Unix, salvo los índices locales de la rejilla.

use chrono::{DateTime, Datelike, Months, NaiveDate, NaiveTime, Utc};
use execution_engine::client::{BINANCE_ARCHIVO_URL, BINANCE_BASE_URL};
use quantum_engine::model_manifest::write_atomic;
use reqwest::{blocking::Client, Url};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use strategy_core::cartera_mas::{DE_LA_APP, NUEVAS};
use strategy_core::cartera_seis::{
    self, Seis, Serie, DEL_MERCADO, DE_FUERA, EDAD, MEDIDAS, MES, PASO, PLAZAS, POR_FUERA, PROPIAS,
    PUESTOS, SALTO, VOLUMEN_DIARIO,
};
use strategy_core::plazas::{se_mira, Plaza, Vela};
use strategy_core::{seis_entrena, seis_red::Redes};

type Result<T> = std::result::Result<T, String>;

macro_rules! exige {
    ($condicion:expr, $($mensaje:tt)+) => {
        if !$condicion {
            return Err(format!($($mensaje)+));
        }
    };
}

const PLAZOS: [usize; 3] = [12, 24, 72];
/// CARPETA_DE_DATOS/plazas/NOMBRE/SIMBOLO.json: filas [cierre en segundos, precio, volumen], una cada cuatro horas,
/// con el precio de lo mismo que se negocia en Binance (1000PEPEUSDT son mil PEPE). Una moneda sin archivo no
/// cotiza allí.
const FUERA: [&str; PLAZAS] = ["upbit", "coinbase"];
/// CARPETA_DE_DATOS/nuevas/SIMBOLO.f32: las medidas que piden otros datos (contado, interés abierto, minutos) o a todas las
/// monedas a la vez, ya calculadas con strategy_core::cartera_mas. Una fila por decisión desde la primera; dentro, las de
/// la app y las nuevas. Una moneda sin archivo no las tiene.
const YA_MEDIDAS: usize = DE_LA_APP + NUEVAS;
const HORA_MS: u64 = 3_600_000;
const MAX_HORAS: usize = 100_000;
const MAX_MONEDAS: usize = 4096;
const MAX_BYTES: u64 = 2_000_000;
const VELAS: &str = "klines";
const PRIMAS: &str = "premiumIndexKlines";
const PAGOS: &str = "fundingRate";

fn direccion(texto: &str) -> Result<Url> {
    Url::parse(texto).map_err(|e| format!("URL no válida {texto}: {e}"))
}

fn hora(dia: NaiveDate) -> usize {
    (dia.and_time(NaiveTime::MIN).and_utc().timestamp() / 3600) as usize
}

fn fecha(h: usize) -> NaiveDate {
    DateTime::<Utc>::from_timestamp(h as i64 * 3600, 0)
        .unwrap_or_default()
        .date_naive()
}

fn mes(dia: NaiveDate) -> NaiveDate {
    dia.with_day(1).unwrap_or(dia)
}

fn primero_de_mes(texto: &str) -> Result<usize> {
    let dia =
        NaiveDate::parse_from_str(texto, "%Y-%m-%d").map_err(|e| format!("fecha {texto}: {e}"))?;
    exige!(
        dia.to_string() == texto && dia.year() >= 2020 && dia.day() == 1,
        "se espera el primer día de un mes en AAAA-MM-DD UTC"
    );
    Ok(hora(dia))
}

#[derive(Clone, Copy)]
struct Calendario {
    inicio: usize,
    corte: usize,
    primera: usize,
    decisiones: usize,
}

impl Calendario {
    fn nuevo(inicio: usize, corte: usize) -> Result<Self> {
        exige!(
            inicio < corte && corte - inicio <= MAX_HORAS,
            "historial fuera del presupuesto"
        );
        // hs arranca en el índice 1440, fe corresponde al inicio de la hora siguiente.
        let primera = (inicio + EDAD + 1).next_multiple_of(PASO);
        let decisiones = corte.saturating_sub(primera) / PASO;
        exige!(decisiones > PLAZOS[2] / PASO + 2, "historial insuficiente");
        Ok(Self {
            inicio,
            corte,
            primera,
            decisiones,
        })
    }

    fn entrada(self, j: usize) -> usize {
        self.primera + PASO * j
    }

    fn admite(self, j: usize, plazo: usize) -> bool {
        j < self.decisiones.saturating_sub(plazo / PASO + 2)
    }

    fn ultima(self) -> usize {
        self.corte - 3 * PASO
    }
}

fn guarda(ruta: &Path, bytes: &[u8]) -> Result<()> {
    write_atomic(ruta, bytes).map_err(|e| format!("publicando {}: {e}", ruta.display()))
}

fn acotado(lector: impl Read, maximo: u64) -> Result<Vec<u8>> {
    let mut datos = Vec::new();
    lector
        .take(maximo + 1)
        .read_to_end(&mut datos)
        .map_err(|e| format!("leyendo hasta {maximo} bytes: {e}"))?;
    exige!(
        datos.len() as u64 <= maximo,
        "respuesta o archivo demasiado grande"
    );
    Ok(datos)
}

fn huella(datos: &[u8]) -> String {
    format!("{:x}", Sha256::digest(datos))
}

fn comprueba(datos: &[u8], suma: &[u8], nombre: &str) -> bool {
    let Ok(texto) = std::str::from_utf8(suma) else {
        return false;
    };
    let mut campos = texto.split_whitespace();
    let Some(sha) = campos.next() else {
        return false;
    };
    sha.len() == 64
        && sha.eq_ignore_ascii_case(&huella(datos))
        && campos
            .next()
            .is_none_or(|s| s.trim_start_matches('*') == nombre)
        && campos.next().is_none()
}

fn local(ruta: &Path, maximo: u64) -> Result<Option<Vec<u8>>> {
    match fs::File::open(ruta) {
        Ok(f)
            if f.metadata()
                .map_err(|e| format!("metadatos {}: {e}", ruta.display()))?
                .len()
                <= maximo =>
        {
            acotado(f, maximo)
                .map(Some)
                .map_err(|e| format!("leyendo {}: {e}", ruta.display()))
        }
        Ok(_) => Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("abriendo {}: {e}", ruta.display())),
    }
}

fn reintenta<T>(mut tarea: impl FnMut() -> Result<T>) -> Result<T> {
    for intento in 0..3 {
        match tarea() {
            Err(e) => {
                eprintln!("Reintento {} de 3 por {e:#}", intento + 1);
                thread::sleep(Duration::from_secs(1 << intento));
            }
            bien => return bien,
        }
    }
    tarea()
}

struct Red {
    carpeta: PathBuf,
    cliente: Client,
    mercado: Url,
    proxima_pago: Mutex<Instant>,
    proxima_vela: Mutex<Instant>,
    recibidos: AtomicU64,
    archivos: AtomicU64,
    complementos: AtomicU64,
}

impl Red {
    fn nueva(carpeta: PathBuf) -> Result<Self> {
        let cliente = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| format!("creando cliente HTTP: {e}"))?;
        Ok(Self {
            carpeta,
            cliente,
            mercado: direccion(BINANCE_BASE_URL)?,
            proxima_pago: Mutex::new(Instant::now()),
            proxima_vela: Mutex::new(Instant::now()),
            recibidos: AtomicU64::new(0),
            archivos: AtomicU64::new(0),
            complementos: AtomicU64::new(0),
        })
    }

    fn pide(&self, url: &Url, limite: u64) -> Result<Vec<u8>> {
        if url.origin() == self.mercado.origin() {
            let (reloj, ms) = if url.path().ends_with(PAGOS) {
                (&self.proxima_pago, 3200) // limit > 200, menos de 100 solicitudes en cinco minutos
            } else {
                (&self.proxima_vela, 250)
            };
            let mut turno = reloj
                .lock()
                .map_err(|_| format!("reloj interrumpido en {url}"))?;
            thread::sleep(turno.saturating_duration_since(Instant::now()));
            *turno = Instant::now() + Duration::from_millis(ms);
        }
        let r = self
            .cliente
            .get(url.clone())
            .send()
            .map_err(|e| format!("GET {url}: {e}"))?;
        if matches!(r.status().as_u16(), 418 | 429) {
            let espera = r
                .headers()
                .get("Retry-After")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(60_u64);
            thread::sleep(Duration::from_secs(espera));
        }
        exige!(r.status().is_success(), "HTTP {} en {url}", r.status());
        let bytes = acotado(r, limite).map_err(|e| format!("respuesta de {url}: {e}"))?;
        self.recibidos
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(bytes)
    }

    // Conserva separados los dos ZIP de igual nombre y los JSON sin CHECKSUM del editor.
    fn cache(&self, clave: &str, url: &Url, oficial: bool) -> Result<Vec<u8>> {
        let ruta = self.carpeta.join(clave);
        let nombre = clave.rsplit('/').next().unwrap_or(clave);
        let sufijo = if oficial {
            ".CHECKSUM"
        } else {
            ".sha256-local"
        };
        let recibo = ruta.with_file_name(format!("{nombre}{sufijo}"));
        let previo = local(&ruta, MAX_BYTES)?;
        let suma = local(&recibo, 1024)?;
        let vale = |(d, s): (&Vec<u8>, &Vec<u8>)| comprueba(d, s, nombre);
        if previo.as_ref().zip(suma.as_ref()).is_some_and(vale) {
            if let Some(d) = previo {
                return Ok(d);
            }
        }
        reintenta(|| {
            let (bytes, suma) = if oficial {
                let suma = self.pide(&direccion(&format!("{url}.CHECKSUM"))?, 1024)?;
                if let Some(d) = &previo {
                    if comprueba(d, &suma, nombre) {
                        guarda(&recibo, &suma)?;
                        return Ok(d.clone());
                    }
                }
                let bytes = self.pide(url, MAX_BYTES)?;
                exige!(
                    comprueba(&bytes, &suma, nombre),
                    "SHA-256 incorrecto de {clave}"
                );
                (bytes, suma)
            } else {
                let bytes = self.pide(url, MAX_BYTES)?;
                let filas: Vec<Value> =
                    serde_json::from_slice(&bytes).map_err(|e| format!("JSON de {url}: {e}"))?;
                exige!(
                    !filas.is_empty() && filas.len() < 1000,
                    "respuesta vacía o truncada de {url}"
                );
                let suma = format!("{}  {nombre}\n", huella(&bytes)).into_bytes();
                self.complementos.fetch_add(1, Ordering::Relaxed);
                (bytes, suma)
            };
            guarda(&ruta, &bytes)?;
            guarda(&recibo, &suma)?;
            self.archivos.fetch_add(1, Ordering::Relaxed);
            Ok(bytes)
        })
        .map_err(|e| format!("obteniendo {clave}: {e}"))
    }
}

// ListObjects v1. Una respuesta 200 puede contener XML incompleto.
// Solo se acepta el subconjunto emitido por el almacén para estas consultas.
struct Pagina {
    truncada: bool,
    siguiente: Option<String>,
    directorios: Vec<String>,
    objetos: Vec<String>,
}

fn elemento<'a>(resto: &mut &'a str) -> Result<(&'a str, &'a str)> {
    let (etiqueta, cola) = resto
        .trim_start()
        .strip_prefix('<')
        .and_then(|s| s.split_once('>'))
        .ok_or("se esperaba una etiqueta XML completa")?;
    let nombre = etiqueta.strip_suffix('/').unwrap_or(etiqueta).trim_end();
    exige!(
        !nombre.is_empty() && nombre.bytes().all(|b| b.is_ascii_alphanumeric()),
        "etiqueta XML inválida"
    );
    if etiqueta.ends_with('/') {
        *resto = cola;
        return Ok((nombre, ""));
    }
    let cierre = format!("</{nombre}>");
    let (contenido, final_) = cola
        .split_once(cierre.as_str())
        .ok_or_else(|| format!("falta {cierre}"))?;
    *resto = final_;
    Ok((nombre, contenido))
}

fn texto_xml(mut texto: &str) -> Result<String> {
    exige!(
        !texto.contains('<') && !texto.contains("]]>"),
        "contenido XML anidado o roto"
    );
    let mut salida = String::new();
    while let Some((antes, cola)) = texto.split_once('&') {
        salida.push_str(antes);
        let (entidad, despues) = cola.split_once(';').ok_or("entidad XML cortada")?;
        salida.push(match entidad {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "apos" => '\'',
            "quot" => '"',
            _ => {
                let (numero, base) = match entidad.strip_prefix("#x") {
                    Some(n) => (n, 16),
                    None => (
                        entidad.strip_prefix('#').ok_or("entidad XML desconocida")?,
                        10,
                    ),
                };
                u32::from_str_radix(numero, base)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or("carácter XML inválido")?
            }
        });
        texto = despues;
    }
    salida.push_str(texto);
    exige!(
        !salida.chars().any(char::is_control),
        "carácter de control en el índice"
    );
    Ok(salida)
}

fn campo_de(mut bloque: &str, campo: &str) -> Result<String> {
    let mut valor = None;
    while !bloque.trim().is_empty() {
        let (nombre, texto) = elemento(&mut bloque)?;
        if nombre == campo {
            exige!(valor.is_none(), "{campo} duplicado");
            valor = Some(texto_xml(texto)?);
        } else if campo == "Key" && nombre == "Owner" {
            let mut dueno = texto;
            while !dueno.trim().is_empty() {
                let (n, v) = elemento(&mut dueno)?;
                exige!(
                    matches!(n, "ID" | "DisplayName"),
                    "campo de propietario inesperado: {n}"
                );
                texto_xml(v)?;
            }
        } else {
            exige!(
                campo == "Key"
                    && matches!(
                        nombre,
                        "LastModified"
                            | "ETag"
                            | "Size"
                            | "StorageClass"
                            | "ChecksumAlgorithm"
                            | "ChecksumType"
                    ),
                "campo inesperado: {nombre}"
            );
            texto_xml(texto)?;
        }
    }
    valor
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("falta {campo}"))
}

fn pagina_s3(
    xml: &str,
    almacen: &str,
    prefijo: &str,
    carpetas: bool,
    marca: &str,
) -> Result<Pagina> {
    let xml = xml.trim_start_matches('\u{feff}').trim();
    let xml = xml
        .strip_prefix(r#"<?xml version="1.0" encoding="UTF-8"?>"#)
        .or_else(|| xml.strip_prefix(r#"<?xml version="1.0"?>"#))
        .unwrap_or(xml)
        .trim_start();
    let mut resto = xml
        .strip_prefix(r#"<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">"#)
        .or_else(|| xml.strip_prefix("<ListBucketResult>"))
        .and_then(|s| s.strip_suffix("</ListBucketResult>"))
        .ok_or("índice sin raíz completa ListBucketResult")?;
    let mut campos = BTreeSet::new();
    let mut truncada = None;
    let mut siguiente = None;
    let mut directorios = Vec::new();
    let mut objetos = Vec::new();
    let mut maximo = 1000;
    while !resto.trim().is_empty() {
        let (nombre, dato) = elemento(&mut resto)?;
        if matches!(nombre, "Contents" | "CommonPrefixes") {
            let es_dir = nombre == "CommonPrefixes";
            exige!(
                !es_dir || carpetas,
                "directorio en un listado sin delimitador"
            );
            let clave = campo_de(dato, if es_dir { "Prefix" } else { "Key" })?;
            exige!(
                clave.starts_with(prefijo) && clave.as_str() > marca,
                "clave ajena o sin avance: {clave}"
            );
            if es_dir {
                let hijo = clave[prefijo.len()..]
                    .strip_suffix('/')
                    .ok_or("directorio sin barra")?;
                exige!(
                    !hijo.is_empty() && !hijo.contains('/'),
                    "subdirectorio inesperado: {clave}"
                );
            }
            let grupo = if es_dir {
                &mut directorios
            } else {
                &mut objetos
            };
            exige!(
                grupo.last().is_none_or(|anterior| anterior < &clave),
                "índice desordenado o duplicado: {clave}"
            );
            grupo.push(clave);
            exige!(directorios.len() + objetos.len() <= 1000, "página excesiva");
            continue;
        }
        exige!(campos.insert(nombre), "campo duplicado: {nombre}");
        let valor = texto_xml(dato)?;
        match nombre {
            "Name" => exige!(valor == almacen, "almacén equivocado: {valor}"),
            "Prefix" => exige!(valor == prefijo, "prefijo equivocado: {valor}"),
            "Marker" => exige!(valor == marca, "el almacén no respetó el marcador"),
            "Delimiter" => exige!(carpetas && valor == "/", "delimitador equivocado"),
            "MaxKeys" => {
                maximo = valor
                    .parse::<usize>()
                    .map_err(|e| format!("MaxKeys {valor}: {e}"))?;
                exige!((1..=1000).contains(&maximo), "MaxKeys fuera de rango");
            }
            "IsTruncated" => {
                truncada = Some(match valor.as_str() {
                    "true" => true,
                    "false" => false,
                    _ => return Err(format!("IsTruncated inválido: {valor}")),
                })
            }
            "NextMarker" => siguiente = Some(valor),
            _ => return Err(format!("campo raíz inesperado: {nombre}")),
        }
    }
    for campo in ["Name", "Prefix", "Marker", "MaxKeys"] {
        exige!(campos.contains(campo), "falta {campo} en la página");
    }
    exige!(
        campos.contains("Delimiter") == carpetas,
        "falta el delimitador solicitado"
    );
    exige!(
        directorios.len() + objetos.len() <= maximo,
        "más entradas que MaxKeys"
    );
    let truncada = truncada.ok_or("falta IsTruncated")?;
    if truncada {
        // Al no pedir delimitador, ListObjects normalmente omite NextMarker.
        // Usar la última Key real, incluso si es un recibo y no un ZIP.
        let ultima = directorios
            .last()
            .into_iter()
            .chain(objetos.last())
            .max()
            .ok_or("página truncada sin elementos")?;
        if !carpetas && siguiente.is_none() {
            siguiente = Some(ultima.clone());
        }
        exige!(
            siguiente.as_ref() == Some(ultima) && ultima.as_str() > marca,
            "NextMarker ausente o incoherente con la última entrada"
        );
    } else {
        exige!(siguiente.is_none(), "NextMarker en página final");
    }
    Ok(Pagina {
        truncada,
        siguiente,
        directorios,
        objetos,
    })
}

fn recorre_indice(
    prefijo: &str,
    carpetas: bool,
    limites: Option<(&str, &str)>,
    mut pide: impl FnMut(&Url) -> Result<Vec<u8>>,
) -> Result<Vec<String>> {
    let archivo = direccion(BINANCE_ARCHIVO_URL)?;
    let almacen = archivo.host_str().ok_or("URL de archivo sin host")?;
    let indice = direccion(&format!(
        "https://s3-ap-northeast-1.amazonaws.com/{almacen}"
    ))?;
    let mut salida = Vec::new();
    let mut marca = limites.map_or("", |(desde, _)| desde).to_owned();
    for _ in 0..1024 {
        let mut url = indice.clone();
        {
            let mut q = url.query_pairs_mut();
            q.append_pair("prefix", prefijo);
            if carpetas {
                q.append_pair("delimiter", "/");
            }
            if limites.is_some() {
                q.append_pair("max-keys", "64");
            }
            if !marca.is_empty() {
                q.append_pair("marker", &marca);
            }
        }
        let bytes = pide(&url)?;
        let xml = std::str::from_utf8(&bytes).map_err(|e| format!("UTF-8 en {url}: {e}"))?;
        let pagina = pagina_s3(xml, almacen, prefijo, carpetas, &marca)
            .map_err(|e| format!("listado {url}: {e}"))?;
        let llego = limites.is_some_and(|(_, hasta)| {
            pagina
                .objetos
                .last()
                .is_some_and(|clave| clave.as_str() >= hasta)
        });
        if carpetas {
            salida.extend(pagina.directorios);
        } else {
            salida.extend(pagina.objetos.into_iter().filter(|k| {
                k.ends_with(".zip") && limites.is_none_or(|(_, fin)| k.as_str() < fin)
            }));
        }
        exige!(salida.len() <= 16_384, "listado excesivo en {prefijo}");
        if !pagina.truncada || llego {
            return Ok(salida);
        }
        marca = pagina.siguiente.ok_or("paginación interrumpida")?;
    }
    Err(format!("demasiadas páginas en {prefijo}"))
}

fn lista(
    red: &Red,
    prefijo: &str,
    carpetas: bool,
    limites: Option<(&str, &str)>,
) -> Result<Vec<String>> {
    recorre_indice(prefijo, carpetas, limites, |url| {
        reintenta(|| red.pide(url, MAX_BYTES))
    })
}

fn csv_unico(datos: &[u8], clave: &str) -> Result<Vec<u8>> {
    let mut zip = zip::ZipArchive::new(Cursor::new(datos))
        .map_err(|e| format!("abriendo ZIP {clave}: {e}"))?;
    exige!(
        zip.len() == 1,
        "se esperaba un único CSV en {clave}, hay {}",
        zip.len()
    );
    let csv = zip
        .by_index(0)
        .map_err(|e| format!("entrada de {clave}: {e}"))?;
    let tamano = csv.size();
    exige!(
        csv.name().ends_with(".csv") && tamano > 0 && tamano <= MAX_BYTES,
        "CSV no válido en {clave}"
    );
    let contenido = acotado(csv, MAX_BYTES).map_err(|e| format!("leyendo ZIP {clave}: {e}"))?;
    exige!(contenido.len() as u64 == tamano, "CSV cortado en {clave}");
    Ok(contenido)
}

fn permitida(s: &str) -> bool {
    s.len() <= 96
        && s.len() > 4
        && s.ends_with("USDT")
        && s.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !matches!(
            s,
            "USDCUSDT" | "BTCDOMUSDT" | "DEFIUSDT" | "FOOTBALLUSDT" | "BLUEBIRDUSDT"
        )
}

#[derive(Deserialize)]
struct Referencia {
    #[serde(rename = "H0")]
    inicio: usize,
    #[serde(rename = "L")]
    orden: Vec<String>,
}

fn censo(red: &Red) -> Result<(usize, Vec<String>)> {
    let mut simbolos = BTreeSet::new();
    for frecuencia in ["monthly", "daily"] {
        let raiz = format!("data/futures/um/{frecuencia}/{VELAS}/");
        for sub in lista(red, &raiz, true, None)? {
            let s = sub
                .strip_prefix(&raiz)
                .and_then(|s| s.strip_suffix('/'))
                .ok_or_else(|| format!("prefijo ajeno: {sub}"))?;
            if permitida(s) {
                simbolos.insert(s.to_owned());
            }
        }
    }
    exige!(
        simbolos.contains("BTCUSDT") && simbolos.len() <= MAX_MONEDAS,
        "revisar el censo USD-M"
    );
    let mut inicio = hora(NaiveDate::from_ymd_opt(2019, 12, 31).unwrap_or_default());
    let mut orden = Vec::new();
    for archivo in ["m.json", "refe.json"] {
        if let Some(datos) = local(&red.carpeta.join(archivo), MAX_BYTES)? {
            let referencia: Referencia =
                serde_json::from_slice(&datos).map_err(|e| format!("referencia {archivo}: {e}"))?;
            inicio = referencia.inicio;
            // La lista antigua fija el orden para el muestreo, nunca veta nuevas altas.
            for s in referencia.orden {
                if simbolos.remove(&s) {
                    orden.push(s);
                }
            }
            eprintln!("H0 y orden inicial tomados de {archivo}");
            break;
        }
    }
    // Aquí también cotizan acciones, materias primas e índices. La cartera no los opera: no enseñan.
    // Vale lo que ya estaba en la referencia y lo que Binance declara perpetuo de una criptomoneda.
    let contratos = red.carpeta.join("contratos.json");
    let cripto = match local(&contratos, 8 * MAX_BYTES)? {
        Some(datos) => criptomonedas(&datos)?,
        None => BTreeSet::new(),
    };
    let dudosos = simbolos.len();
    simbolos.retain(|s| cripto.contains(s));
    eprintln!(
        "{} símbolos sin confirmar como criptomoneda, fuera",
        dudosos - simbolos.len()
    );
    orden.extend(simbolos);
    exige!(
        orden.iter().any(|s| s == "BTCUSDT"),
        "sin lista de referencia ni contratos.json no hay monedas"
    );
    Ok((inicio, orden))
}

/// Los perpetuos de criptomonedas de la respuesta de exchangeInfo.
fn criptomonedas(datos: &[u8]) -> Result<BTreeSet<String>> {
    let info: Value = serde_json::from_slice(datos).map_err(|e| format!("contratos.json: {e}"))?;
    let contratos = info["symbols"]
        .as_array()
        .ok_or("contratos.json no trae símbolos")?;
    Ok(contratos
        .iter()
        .filter(|c| c["contractType"] == "PERPETUAL" && c["underlyingType"] == "COIN")
        .filter_map(|c| c["symbol"].as_str().map(str::to_owned))
        .collect())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Fuente {
    Mensual,
    Diaria,
    Complemento,
}

#[derive(Clone, Copy, Debug)]
struct Parte {
    desde: usize,
    hasta: usize, // exclusivo
    fuente: Fuente,
}

fn prefijo(s: &str, tipo: &str, mensual: bool) -> String {
    let periodo = if mensual { "monthly" } else { "daily" };
    let base = format!("data/futures/um/{periodo}/{tipo}/{s}");
    if tipo == PAGOS {
        format!("{base}/{s}-fundingRate-")
    } else {
        format!("{base}/1h/{s}-1h-")
    }
}

fn disponibles(
    red: &Red,
    s: &str,
    tipo: &str,
    intervalo: Option<(NaiveDate, NaiveDate)>,
) -> Result<BTreeSet<NaiveDate>> {
    let mensual = intervalo.is_none();
    let raiz = prefijo(s, tipo, mensual);
    let bordes = intervalo.map(|(a, b)| {
        let antes = |d: NaiveDate| format!("{raiz}{}-00", d.format("%Y-%m"));
        (antes(a), antes(b))
    });
    let limites = bordes.as_ref().map(|(a, b)| (a.as_str(), b.as_str()));
    let mut fechas = BTreeSet::new();
    for clave in lista(red, &raiz, false, limites)? {
        let texto = clave
            .strip_prefix(&raiz)
            .and_then(|x| x.strip_suffix(".zip"))
            .ok_or_else(|| format!("clave ajena a {raiz}: {clave}"))?;
        let dia = if mensual {
            format!("{texto}-01")
        } else {
            texto.to_owned()
        };
        fechas.insert(
            NaiveDate::parse_from_str(&dia, "%Y-%m-%d")
                .map_err(|e| format!("fecha inesperada en {clave}: {e}"))?,
        );
    }
    Ok(fechas)
}

// Un solo origen por fecha. Un diario de un mes ya cubierto duplicaría la financiación.
fn combina(
    mensuales: &BTreeSet<NaiveDate>,
    diarios: &BTreeSet<NaiveDate>,
    meses: &BTreeSet<NaiveDate>,
    fin: usize,
) -> Vec<Parte> {
    let mut partes = Vec::new();
    for &m in meses {
        if mensuales.contains(&m) {
            partes.push(Parte {
                desde: hora(m),
                hasta: hora(m + Months::new(1)),
                fuente: Fuente::Mensual,
            });
        } else {
            for &d in diarios.range(m..m + Months::new(1)) {
                if hora(d) < fin {
                    partes.push(Parte {
                        desde: hora(d),
                        hasta: hora(d) + 24,
                        fuente: Fuente::Diaria,
                    });
                }
            }
        }
    }
    partes
}

fn plan(
    red: &Red,
    s: &str,
    tipo: &str,
    meses: &BTreeSet<NaiveDate>,
    fin: usize,
) -> Result<Vec<Parte>> {
    let mensuales = disponibles(red, s, tipo, None)?;
    let mut diarios = BTreeSet::new();
    // Saltar de un hueco al siguiente en S3 evita listar todos los días de cada contrato.
    let mut faltan = meses.difference(&mensuales).copied().peekable();
    while let Some(desde) = faltan.next() {
        let mut hasta = desde + Months::new(1);
        while faltan.peek() == Some(&hasta) {
            faltan.next();
            hasta = hasta + Months::new(1);
        }
        diarios.extend(disponibles(red, s, tipo, Some((desde, hasta)))?);
    }
    Ok(combina(&mensuales, &diarios, meses, fin))
}

fn meses_entre(desde: usize, hasta: usize) -> BTreeSet<NaiveDate> {
    let mut primero = mes(fecha(desde));
    let mut meses = BTreeSet::new();
    while hora(primero) < hasta {
        meses.insert(primero);
        primero = primero + Months::new(1);
    }
    meses
}

struct Rejilla {
    inicio: usize,
    cierre: Vec<f64>,
    alto: Vec<f64>,
    bajo: Vec<f64>,
    volumen: Vec<f64>,
    operaciones: Vec<f64>,
    compra: Vec<f64>,
    prima: Vec<f64>,
    pago: Vec<f64>,
    precio: Vec<f32>, // log del precio medio negociado
    ultimo_pago: u64, // milisegundos del último cobro leído
}

impl Rejilla {
    fn nueva(inicio: usize, n: usize) -> Self {
        let vacia = || vec![f64::NAN; n];
        Self {
            inicio,
            cierre: vacia(),
            alto: vacia(),
            bajo: vacia(),
            volumen: vacia(),
            operaciones: vacia(),
            compra: vacia(),
            prima: vacia(),
            pago: vacia(),
            precio: vec![f32::NAN; n],
            ultimo_pago: 0,
        }
    }

    fn serie(&self) -> Serie<'_> {
        Serie {
            cierre: &self.cierre,
            alto: &self.alto,
            bajo: &self.bajo,
            volumen_usdt: &self.volumen,
            operaciones: &self.operaciones,
            compra_usdt: &self.compra,
            prima: &self.prima,
            pago: &self.pago,
            fuera: [&[]; PLAZAS],
            mas: Default::default(),
        }
    }

    fn coloca(&mut self, tipo: &str, parte: Parte, campos: &[&str]) -> Result<()> {
        let pago = tipo == PAGOS;
        exige!(
            campos.len() == if pago { 3 } else { 12 },
            "columnas inesperadas en {tipo}"
        );
        let ms = campos[0]
            .parse::<u64>()
            .map_err(|e| format!("fecha {} en {tipo}: {e}", campos[0]))?;
        let h = usize::try_from(ms / HORA_MS).map_err(|e| format!("hora de {ms}: {e}"))?;
        exige!(
            (parte.desde..parte.hasta).contains(&h),
            "fecha o unidad incorrecta en {tipo}: {ms}"
        );
        exige!(pago || ms % HORA_MS == 0, "vela desalineada en {ms}");
        let Some(i) = h.checked_sub(self.inicio) else {
            return Ok(());
        };
        if i >= self.cierre.len() {
            return Ok(());
        }
        let numero = |k: usize| -> Result<f64> {
            let v = campos[k]
                .parse::<f32>()
                .map_err(|e| format!("{tipo} columna {k} valor {}: {e}", campos[k]))?;
            exige!(v.is_finite(), "valor no finito en {tipo} columna {k}");
            Ok(f64::from(v))
        };
        if pago {
            // El intervalo puede cambiar. Sólo genera un apunte el propio calc_time. Dos cobros en la
            // misma hora se pagan los dos; la misma fila repetida, una vez.
            if self.ultimo_pago != ms {
                let ya = self.pago[i];
                self.pago[i] = numero(2)? + if ya.is_finite() { ya } else { 0.0 };
                self.ultimo_pago = ms;
            }
        } else if tipo == PRIMAS {
            exige!(!self.prima[i].is_finite(), "prima duplicada en {h}");
            self.prima[i] = numero(4)?;
        } else {
            exige!(!self.cierre[i].is_finite(), "vela duplicada en {h}");
            let (alto, bajo, cierre) = (numero(2)?, numero(3)?, numero(4)?);
            if cierre <= 0.0 || bajo <= 0.0 || alto < bajo {
                return Ok(());
            }
            let (v, qv, nt, tb) = (numero(5)?, numero(7)?, numero(8)?, numero(10)?);
            exige!(
                v >= 0.0 && qv >= 0.0 && nt >= 0.0 && tb >= 0.0,
                "volumen o conteo negativo"
            );
            self.cierre[i] = cierre;
            self.alto[i] = alto;
            self.bajo[i] = bajo;
            self.volumen[i] = qv;
            self.operaciones[i] = nt;
            self.compra[i] = tb;
            if v > 0.0 && qv > 0.0 {
                self.precio[i] = (qv as f32 / v as f32).ln();
            }
        }
        Ok(())
    }

    fn csv(&mut self, tipo: &str, parte: Parte, texto: &str) -> Result<()> {
        let cabecera = if tipo == PAGOS {
            "calc_time"
        } else {
            "open_time"
        };
        let mut leidas = 0;
        for (i, linea) in texto.trim_start_matches('\u{feff}').lines().enumerate() {
            if linea.trim().is_empty() {
                continue;
            }
            let campos: Vec<_> = linea
                .split(',')
                .map(|s| s.trim().trim_matches('"'))
                .collect();
            if i == 0 && campos[0].eq_ignore_ascii_case(cabecera) {
                continue;
            }
            self.coloca(tipo, parte, &campos)
                .map_err(|e| format!("línea {}: {e}", i + 1))?;
            leidas += 1;
        }
        exige!(leidas > 0, "CSV sin datos de {tipo}");
        Ok(())
    }

    fn json(&mut self, s: &str, tipo: &str, parte: Parte, datos: &[u8]) -> Result<()> {
        let filas: Vec<Value> =
            serde_json::from_slice(datos).map_err(|e| format!("JSON de {s} para {tipo}: {e}"))?;
        exige!(
            !filas.is_empty() && filas.len() < 1000,
            "complemento vacío o truncado de {s}"
        );
        for fila in filas {
            if tipo == PAGOS {
                exige!(fila["symbol"].as_str() == Some(s), "pago de otro símbolo");
                let ms = fila["fundingTime"]
                    .as_u64()
                    .ok_or_else(|| format!("{s}: falta fundingTime"))?
                    .to_string();
                let tasa = fila["fundingRate"]
                    .as_str()
                    .ok_or_else(|| format!("{s}: falta fundingRate"))?;
                self.coloca(tipo, parte, &[&ms, "", tasa])?;
            } else {
                let columnas = fila
                    .as_array()
                    .ok_or_else(|| format!("se esperaba una vela de {s} para {tipo}"))?;
                let texto: Vec<String> = columnas
                    .iter()
                    .map(|x| match x.as_str() {
                        Some(v) => v.to_owned(),
                        None => x.to_string(),
                    })
                    .collect();
                let campos: Vec<_> = texto.iter().map(String::as_str).collect();
                self.coloca(tipo, parte, &campos)?;
            }
        }
        Ok(())
    }

    fn carga(&mut self, red: &Red, s: &str, tipo: &str, parte: Parte) -> Result<()> {
        if parte.fuente == Fuente::Complemento {
            let mut url = red
                .mercado
                .join(&format!("/fapi/v1/{tipo}"))
                .map_err(|e| format!("dirección de {tipo}: {e}"))?;
            url.query_pairs_mut()
                .append_pair("symbol", s)
                .append_pair("startTime", &(parte.desde as u64 * HORA_MS).to_string())
                .append_pair("endTime", &(parte.hasta as u64 * HORA_MS - 1).to_string())
                .append_pair("limit", "1000");
            if tipo != PAGOS {
                url.query_pairs_mut().append_pair("interval", "1h");
            }
            let clave = format!(
                "complementos/{tipo}/{s}/{}-{}.json",
                parte.desde, parte.hasta
            );
            let datos = red.cache(&clave, &url, false)?;
            return self
                .json(s, tipo, parte, &datos)
                .map_err(|e| format!("{clave}: {e}"));
        }
        let mensual = parte.fuente == Fuente::Mensual;
        let formato = if mensual { "%Y-%m" } else { "%Y-%m-%d" };
        let clave = format!(
            "{}{}.zip",
            prefijo(s, tipo, mensual),
            fecha(parte.desde).format(formato)
        );
        let datos = red.cache(
            &clave,
            &direccion(&format!("{BINANCE_ARCHIVO_URL}/{clave}"))?,
            true,
        )?;
        let bytes = csv_unico(&datos, &clave)?;
        let texto = std::str::from_utf8(&bytes).map_err(|e| format!("CSV {clave}: {e}"))?;
        self.csv(tipo, parte, texto)
            .map_err(|e| format!("{clave}: {e}"))
    }

    fn prolonga_precio(&mut self) {
        let mut ultimo = f32::NAN;
        let mut quedan = 0;
        for p in &mut self.precio {
            if p.is_finite() {
                ultimo = *p;
                quedan = PASO + 2;
            } else if quedan > 0 {
                *p = ultimo;
                quedan -= 1;
            }
        }
    }
}

// El dato del último día y la financiación mensual pueden publicarse después del corte.
// Sólo se completa la cola todavía sin publicar. Un error de descarga nunca activa esta vía.
fn completa_cola(partes: &mut Vec<Parte>, c: Calendario, fin: usize, tipo: &str, reciente: bool) {
    let primero = hora(mes(fecha(c.corte - 1)));
    if !reciente || fin <= primero {
        return;
    }
    let desde = partes.last().map_or(primero, |p| p.hasta.max(primero));
    if desde >= fin {
        return;
    }
    if tipo == VELAS && partes.last().is_none_or(|p| p.hasta + 48 < fin) {
        return; // sin actividad reciente no se consulta un contrato retirado
    }
    partes.push(Parte {
        desde,
        hasta: fin,
        fuente: Fuente::Complemento,
    });
}

fn lee_velas(red: &Red, s: &str, c: Calendario, partes: &[Parte]) -> Result<Rejilla> {
    let mut r = Rejilla::nueva(c.inicio, c.ultima() + 1 - c.inicio);
    for &parte in partes {
        r.carga(red, s, VELAS, parte)?;
    }
    if s == "BTCUSDT" {
        exige!(
            r.cierre.last().is_some_and(|v| v.is_finite()),
            "aún falta la vela testigo del cierre"
        );
    }
    Ok(r)
}

#[derive(Clone, Copy, Debug)]
struct Candidata {
    moneda: usize,
    diario: f32,
    volatilidad: f32,
}

// entra() cuenta la edad leyendo todo el prefijo en cada llamada. Aquí la edad se acumula
// una sola vez y el corte por volumen se hace antes de pedir la desviación de cartera_seis.
fn candidatas(r: &Rejilla, c: Calendario, moneda: usize) -> Vec<(usize, Candidata)> {
    let mut salida = Vec::new();
    let mut cambios = vec![f64::NAN; r.cierre.len()];
    let (mut edad, mut volumen, mut anterior) = (0_usize, 0.0, f32::NAN);
    let contado = |i: usize| {
        if r.volumen[i].is_finite() {
            r.volumen[i]
        } else {
            0.0
        }
    };
    for (t, &precio) in r.cierre.iter().enumerate() {
        let log = (precio as f32).ln();
        let cambio = log - anterior;
        anterior = log;
        if cambio.abs() <= SALTO as f32 {
            cambios[t] = f64::from(cambio);
        }
        volumen += contado(t);
        if t >= MES {
            volumen -= contado(t - MES);
        }
        if !log.is_finite() {
            continue;
        }
        edad += 1;
        let a = r.inicio + t + 1;
        if edad < EDAD || a < c.primera || !a.is_multiple_of(PASO) {
            continue;
        }
        let j = (a - c.primera) / PASO;
        if !c.admite(j, PLAZOS[0]) {
            break;
        }
        let diario = volumen as f32 / 30.0;
        if diario >= VOLUMEN_DIARIO as f32 {
            let mes = &cambios[t + 1 - MES..=t];
            let volatilidad = cartera_seis::desviacion(mes.iter().copied(), MES) as f32;
            if volatilidad.is_finite() {
                salida.push((
                    j,
                    Candidata {
                        moneda,
                        diario,
                        volatilidad,
                    },
                ));
            }
        }
    }
    salida
}

fn ofrece(foto: &mut Vec<Candidata>, nueva: Candidata) {
    let i = foto.partition_point(|x| {
        x.diario > nueva.diario || (x.diario == nueva.diario && x.moneda < nueva.moneda)
    });
    if i < PUESTOS {
        if foto.len() == PUESTOS {
            foto.pop();
        }
        foto.insert(i, nueva);
    }
}

// Las cuatro tareas hacen peticiones síncronas, de una en una. Se reúnen siempre en orden L.
fn por_lotes<T: Send>(
    monedas: &[String],
    tarea: impl Fn(usize, &str) -> Result<T> + Sync,
    mut recibe: impl FnMut(usize, T),
) -> Result<()> {
    let trabajo = &tarea;
    for (lote, grupo) in monedas.chunks(4).enumerate() {
        thread::scope(|ambito| -> Result<()> {
            let mut hilos = Vec::new();
            for (k, s) in grupo.iter().enumerate() {
                let i = lote * 4 + k;
                hilos.push((i, ambito.spawn(move || trabajo(i, s))));
            }
            for (i, hilo) in hilos {
                let valor = hilo
                    .join()
                    .map_err(|_| format!("hilo interrumpido para {}", monedas[i]))?
                    .map_err(|e| format!("procesando {}: {e}", monedas[i]))?;
                recibe(i, valor);
            }
            Ok(())
        })?;
        if lote % 25 == 24 {
            eprintln!("{} de {} monedas", (lote + 1) * 4, monedas.len());
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Etiqueta {
    fin: usize,
    valor: f64,
}

fn verifica_fin(a: usize, hz: usize, fin: usize, corte: usize) -> Result<()> {
    exige!(
        fin < corte,
        "fuga temporal: etiqueta hasta {fin}, corte {corte}"
    );
    exige!(a.checked_add(hz) == Some(fin), "plazo mal alineado");
    exige!(
        corte - fin >= 3 * PASO,
        "etiqueta dentro de la separación de dos decisiones"
    );
    Ok(())
}

// Entrada al VWAP de la hora a, salida al de a+hz. Los pagos son de (a, a+hz].
fn tramo(r: &Rejilla, a: usize, hz: usize, corte: usize) -> Result<Option<Etiqueta>> {
    let fin = a
        .checked_add(hz)
        .ok_or_else(|| format!("fin de etiqueta fuera de rango: {a} + {hz}"))?;
    verifica_fin(a, hz, fin, corte)?;
    let i = a
        .checked_sub(r.inicio)
        .ok_or_else(|| format!("entrada {a} anterior a H0 {}", r.inicio))?;
    let b = fin - r.inicio;
    exige!(b < r.precio.len(), "la rejilla no cubre el plazo");
    let cambio = r.precio[b] - r.precio[i];
    if !cambio.is_finite() {
        return Ok(None);
    }
    let retorno = cambio.clamp(-(SALTO as f32), SALTO as f32).exp_m1();
    let pagado: f64 = r.pago[i + 1..=b]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .sum();
    Ok(Some(Etiqueta {
        fin,
        valor: f64::from(retorno) - pagado,
    }))
}

struct Fila {
    x: [f64; MEDIDAS],
    y: [Option<Etiqueta>; 3],
}

impl Fila {
    fn vacia() -> Self {
        Self {
            x: [0.0; MEDIDAS],
            y: [None; 3],
        }
    }
}

fn mide(r: &Rejilla, c: Calendario, j: usize, v: f32) -> Result<Fila> {
    let mut fila = Fila::vacia();
    let a = c.entrada(j);
    let t = a - r.inicio - 1;
    let medidas = cartera_seis::propias(&r.serie(), t, f64::from(v));
    fila.x[..PROPIAS].copy_from_slice(&medidas);
    for (k, hz) in PLAZOS.into_iter().enumerate() {
        if c.admite(j, hz) {
            fila.y[k] = tramo(r, a, hz, c.corte)?;
        }
    }
    Ok(fila)
}

fn normaliza(foto: &[Candidata], filas: &mut [Fila]) {
    let n = foto.len();
    if n == 0 {
        return;
    }
    let mut v: Vec<_> = foto.iter().map(|x| x.volatilidad).collect();
    v.sort_unstable_by(f32::total_cmp);
    let suelo = 0.25 * (v[(n - 1) / 2] + v[n / 2]);
    // Las diez medias usan valores crudos, antes de sustituirlos por puestos.
    for (j, k) in DEL_MERCADO.into_iter().enumerate() {
        let (mut suma, mut hay) = (0.0, 0);
        for f in filas.iter().filter(|f| f.x[k].is_finite()) {
            suma += f.x[k];
            hay += 1;
        }
        let media = if hay == 0 { 0.0 } else { suma / hay as f64 };
        for f in filas.iter_mut() {
            f.x[PROPIAS + j] = media;
        }
    }
    for k in (0..PROPIAS).chain(PROPIAS + DEL_MERCADO.len()..MEDIDAS) {
        let columna: Vec<_> = filas.iter().map(|f| f.x[k]).collect();
        let (puestos, hay) = cartera_seis::puestos(&columna);
        for (f, p) in filas.iter_mut().zip(puestos) {
            f.x[k] = if p.is_finite() {
                p / hay as f64 - 0.5
            } else {
                0.0
            };
        }
    }
    for (k, hz) in PLAZOS.into_iter().enumerate() {
        let (mut suma, mut hay) = (0.0, 0);
        for (f, candidata) in filas.iter_mut().zip(foto) {
            if let Some(y) = &mut f.y[k] {
                let v = f64::from(candidata.volatilidad.max(suelo));
                y.valor /= v * (hz as f64).sqrt() + 1e-9;
                if y.valor.is_finite() {
                    suma += y.valor;
                    hay += 1;
                } else {
                    f.y[k] = None;
                }
            }
        }
        if hay > 0 {
            let media = suma / hay as f64;
            for y in filas.iter_mut().filter_map(|f| f.y[k].as_mut()) {
                y.valor = (y.valor - media).clamp(-4.0, 4.0);
            }
        }
    }
}

/// Lo ya medido de una moneda, una fila por decisión. Sin archivo, vacío.
fn ya_medido(carpeta: &Path, s: &str, c: Calendario) -> Result<Vec<[f32; YA_MEDIDAS]>> {
    let ruta = carpeta.join(format!("nuevas/{s}.f32"));
    let Some(datos) = local(&ruta, (c.decisiones * YA_MEDIDAS * 4) as u64)? else {
        return Ok(Vec::new());
    };
    let (filas, sobra) = datos.as_chunks::<{ YA_MEDIDAS * 4 }>();
    exige!(
        sobra.is_empty() && filas.len() == c.decisiones,
        "{}: {} filas y {} sueltos, y hacen falta {}",
        ruta.display(),
        filas.len(),
        sobra.len(),
        c.decisiones
    );
    let numeros = |f: &[u8; YA_MEDIDAS * 4]| {
        let f = f.as_chunks::<4>().0;
        std::array::from_fn(|i| f32::from_le_bytes(f[i]))
    };
    Ok(filas.iter().map(numeros).collect())
}

/// Las velas de una moneda en otra plaza, una por decisión. Sin archivo, vacío.
fn velas_de_fuera(carpeta: &Path, plaza: usize, s: &str, c: Calendario) -> Result<Vec<Vela>> {
    let ruta = carpeta.join(format!("plazas/{}/{s}.json", FUERA[plaza]));
    let Some(datos) = local(&ruta, MAX_BYTES)? else {
        return Ok(Vec::new());
    };
    let filas: Vec<[f64; 3]> =
        serde_json::from_slice(&datos).map_err(|e| format!("{}: {e}", ruta.display()))?;
    let mut velas = vec![[f64::NAN; 2]; c.decisiones];
    for [t, precio, volumen] in filas {
        if !se_mira(plaza, t as u64) {
            continue;
        }
        // Sirve para la primera decisión desde que cierra.
        let a = (t / 3600.0).ceil() as usize;
        let j = a.next_multiple_of(PASO).checked_sub(c.primera);
        if let Some(v) = j.and_then(|j| velas.get_mut(j / PASO)) {
            *v = [precio, volumen];
        }
    }
    Ok(velas)
}

/// Lo que valía y se negociaba en Binance en cada decisión. Las últimas horas antes del corte no se leen y nadie
/// aprende de ellas: quedan sin dato.
fn velas_de_aqui(r: &Rejilla, c: Calendario) -> Vec<Vela> {
    (0..c.decisiones)
        .map(|j| c.entrada(j) - r.inicio - 1)
        .map(|t| {
            let Some(dia) = r.volumen.get(t - 23..=t) else {
                return [f64::NAN; 2];
            };
            [r.cierre[t], dia.iter().filter(|v| v.is_finite()).sum()]
        })
        .collect()
}

type Posiciones = Vec<Vec<(usize, usize)>>; // por moneda, pares (decisión, puesto en su foto)

struct Panel {
    fechas: Vec<Vec<Fila>>,
    posiciones: Posiciones,
}

fn auxiliares(
    red: &Red,
    s: &str,
    c: Calendario,
    r: &mut Rejilla,
    posiciones: &[(usize, usize)],
    reciente: bool,
) -> Result<(u64, u64)> {
    let (mut sin_pagos, mut activos) = (0, 0);
    for tipo in [PRIMAS, PAGOS] {
        let mut meses = BTreeSet::new();
        let mut fin = 0;
        for &(j, _) in posiciones {
            let a = c.entrada(j);
            let (desde, hasta) = if tipo == PRIMAS {
                (a - 168, a)
            } else {
                let hz = PLAZOS
                    .into_iter()
                    .rev()
                    .find(|&h| c.admite(j, h))
                    .ok_or_else(|| format!("fecha sin plazo en {j} para {s}"))?;
                (a - 336, a + hz + 1)
            };
            // Cada ventana es más corta que febrero.
            meses.insert(mes(fecha(desde)));
            meses.insert(mes(fecha(hasta - 1)));
            fin = fin.max(hasta);
        }
        let mut partes = plan(red, s, tipo, &meses, fin)?;
        partes.retain(|p| p.hasta > c.inicio);
        completa_cola(&mut partes, c, fin, tipo, reciente);
        for parte in partes {
            r.carga(red, s, tipo, parte)?;
        }
        if tipo == PAGOS {
            for m in meses {
                let i = hora(m).saturating_sub(r.inicio);
                let b = hora(m + Months::new(1)).min(fin) - r.inicio;
                let actividad = r.cierre[i..b]
                    .iter()
                    .filter(|v| v.is_finite())
                    .take(25)
                    .count();
                activos += u64::from(actividad > 24);
                if actividad > 24 && !r.pago[i..b].iter().any(|v| v.is_finite()) {
                    eprintln!("{s} no trae financiación en {m}: ese mes cuenta sin pagos");
                    sin_pagos += 1;
                }
            }
        }
    }
    Ok((sin_pagos, activos))
}

fn arma(red: &Red, monedas: &[String], c: Calendario, reciente: bool) -> Result<Panel> {
    let fin = c.ultima() + 1;
    let meses = meses_entre(c.inicio, fin);
    let mut fotos: Vec<Vec<Candidata>> = (0..c.decisiones)
        .map(|_| Vec::with_capacity(PUESTOS))
        .collect();
    let mut planes = Vec::with_capacity(monedas.len());
    eprintln!("Primera pasada, volumen y universo de cada fecha");
    por_lotes(
        monedas,
        |i, s| {
            let mut partes = plan(red, s, VELAS, &meses, fin)?;
            partes.retain(|p| p.hasta > c.inicio);
            completa_cola(&mut partes, c, fin, VELAS, reciente);
            let r = lee_velas(red, s, c, &partes)?;
            Ok((partes.into_boxed_slice(), candidatas(&r, c, i)))
        },
        |_, (partes, candidatas)| {
            planes.push(partes);
            for (j, candidata) in candidatas {
                ofrece(&mut fotos[j], candidata);
            }
        },
    )?;

    let mut posiciones: Posiciones = vec![Vec::new(); monedas.len()];
    for (j, foto) in fotos.iter_mut().enumerate() {
        foto.sort_unstable_by_key(|q| q.moneda);
        for (p, q) in foto.iter().enumerate() {
            posiciones[q.moneda].push((j, p));
        }
    }
    let mut fechas: Vec<Vec<Fila>> = fotos
        .iter()
        .map(|f| (0..f.len()).map(|_| Fila::vacia()).collect())
        .collect();
    let seleccionadas = posiciones.iter().filter(|p| !p.is_empty()).count();
    let (sin_pagos, activos) = (AtomicU64::new(0), AtomicU64::new(0));
    for plaza in FUERA {
        let ruta = red.carpeta.join("plazas").join(plaza);
        exige!(
            ruta.is_dir(),
            "faltan las velas de {plaza} en {}",
            ruta.display()
        );
    }
    let medidas = fs::read_dir(red.carpeta.join("nuevas")).map_or(0, Iterator::count);
    exige!(medidas >= PUESTOS, "sólo hay {medidas} monedas en nuevas");
    let mut aqui: Vec<Vec<Vela>> = vec![Vec::new(); monedas.len()];
    let mut alli: [Vec<Vec<Vela>>; PLAZAS] = std::array::from_fn(|_| aqui.clone());
    eprintln!("Segunda pasada, medidas y etiquetas de {seleccionadas} monedas seleccionadas");
    por_lotes(
        monedas,
        |i, s| {
            let seleccion = &posiciones[i];
            let mut filas = Vec::with_capacity(seleccion.len());
            let mut velas = (Vec::new(), [const { Vec::new() }; PLAZAS]);
            if !seleccion.is_empty() {
                let mut r = lee_velas(red, s, c, &planes[i])?;
                let (huecos, meses) = auxiliares(red, s, c, &mut r, seleccion, reciente)?;
                sin_pagos.fetch_add(huecos, Ordering::Relaxed);
                activos.fetch_add(meses, Ordering::Relaxed);
                velas.0 = velas_de_aqui(&r, c);
                for (plaza, v) in velas.1.iter_mut().enumerate() {
                    *v = velas_de_fuera(&red.carpeta, plaza, s, c)?;
                }
                r.prolonga_precio();
                let medido = ya_medido(&red.carpeta, s, c)?;
                for &(j, p) in seleccion {
                    let mut fila = mide(&r, c, j, fotos[j][p].volatilidad)?;
                    let x = medido.get(j).unwrap_or(&[f32::NAN; YA_MEDIDAS]);
                    let (app, nuevas) = x.split_at(DE_LA_APP);
                    let donde = (POR_FUERA - DE_LA_APP..POR_FUERA).chain(MEDIDAS - NUEVAS..MEDIDAS);
                    for (k, x) in donde.zip(app.iter().chain(nuevas)) {
                        fila.x[k] = f64::from(*x);
                    }
                    filas.push(fila);
                }
            }
            Ok((filas, velas))
        },
        |i, (filas, velas)| {
            for (&(j, p), fila) in posiciones[i].iter().zip(filas) {
                fechas[j][p] = fila;
            }
            aqui[i] = velas.0;
            for (a, v) in alli.iter_mut().zip(velas.1) {
                a[i] = v;
            }
        },
    )?;
    for (plaza, a) in FUERA.iter().zip(&alli) {
        let hay = (a.iter())
            .filter(|v| v.iter().any(|v| v[0].is_finite()))
            .count();
        eprintln!("{plaza}: velas de {hay} monedas");
        exige!(hay >= PUESTOS / 4, "sólo hay {hay} monedas en {plaza}");
    }
    let aqui: Vec<_> = aqui.iter().map(Vec::as_slice).collect();
    let plazas = alli.each_ref().map(|a| {
        let a: Vec<_> = a.iter().map(Vec::as_slice).collect();
        Plaza::nueva(&a, &aqui)
    });
    for (i, seleccion) in posiciones.iter().enumerate() {
        for &(j, p) in seleccion {
            let x = &mut fechas[j][p].x[POR_FUERA..POR_FUERA + DE_FUERA];
            x.copy_from_slice(&cartera_seis::de_fuera(&plazas, i, j));
        }
    }
    // El archivo de Binance tiene huecos viejos (ICP, TLM, BNX): 42 meses de moneda en octubre de 2026.
    // Más de uno de cada cien es una descarga rota.
    let (sin_pagos, activos) = (sin_pagos.into_inner(), activos.into_inner());
    exige!(
        sin_pagos * 100 <= activos,
        "{sin_pagos} de {activos} meses de moneda sin financiación"
    );
    drop(planes);
    for (foto, filas) in fotos.iter().zip(&mut fechas) {
        normaliza(foto, filas);
    }
    Ok(Panel { fechas, posiciones })
}

// Segunda barrera independiente de la selección y de la existencia del precio de salida.
// Se verifica el panel ENTERO antes de permitir la primera llamada a entrena().
fn valida(panel: &Panel, c: Calendario) -> Result<[usize; 3]> {
    let mut totales = [0; 3];
    let mut ultimas = [0; 3];
    for (j, filas) in panel.fechas.iter().enumerate() {
        for f in filas {
            for (k, hz) in PLAZOS.into_iter().enumerate() {
                if let Some(y) = f.y[k] {
                    verifica_fin(c.entrada(j), hz, y.fin, c.corte)?;
                    exige!(
                        c.admite(j, hz) && y.valor.is_finite(),
                        "etiqueta inválida en {j}"
                    );
                    totales[k] += 1;
                    ultimas[k] = y.fin;
                }
            }
        }
    }
    for (k, hz) in PLAZOS.into_iter().enumerate() {
        exige!(totales[k] != 0, "ninguna fila para {hz} h");
        eprintln!(
            "{hz} h, {} filas, última etiqueta {} horas antes del corte",
            totales[k],
            c.corte - ultimas[k]
        );
    }
    Ok(totales)
}

fn matriz(panel: &Panel, k: usize, n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut x = Vec::with_capacity(n * MEDIDAS);
    let mut y = Vec::with_capacity(n);
    // El índice booleano de X[:,tr][m] recorre monedas y dentro de ellas fechas.
    for posiciones in &panel.posiciones {
        for &(j, p) in posiciones {
            let fila = &panel.fechas[j][p];
            if let Some(etiqueta) = fila.y[k] {
                x.extend(fila.x.iter().map(|&valor| valor as f32));
                y.push(etiqueta.valor as f32);
            }
        }
    }
    exige!(
        y.len() == n,
        "no coinciden las filas seleccionadas y las validadas"
    );
    Ok((x, y))
}

fn huella_f32(valores: &[f32]) -> String {
    let mut sha = Sha256::new();
    for v in valores {
        sha.update(v.to_le_bytes());
    }
    format!("{:x}", sha.finalize())
}

fn verifica_seis2(bytes: &[u8]) -> Result<()> {
    exige!(
        bytes.starts_with(b"SEIS2\0\0\0"),
        "se esperaba SEIS2 con redes en los tres plazos"
    );
    Seis::lee(bytes)
        .map(|_| ())
        .ok_or_else(|| "SEIS2 rechazado por el lector de cartera".to_owned())
}

/// Los mismos modelos en dos archivos: SEIS2 con las redes y SEIS1 sin ellas.
fn ajusta(panel: &Panel, c: Calendario) -> Result<[Vec<u8>; 2]> {
    let totales = valida(panel, c)?;
    let mut modelos = Vec::with_capacity(3);
    for (k, n) in totales.into_iter().enumerate() {
        // Una matriz por vez. El bosque libera sus auxiliares antes de iniciar las redes.
        let (x, y) = matriz(panel, k, n)?;
        let horas = PLAZOS[k];
        eprintln!(
            "Entrenando {horas} h, SHA-256 X {} Y {}",
            huella_f32(&x),
            huella_f32(&y)
        );
        let mut modelo = seis_entrena::entrena(&x, &y, 2)
            .map_err(|e| format!("recta y bosque de {horas} h: {e}"))?;
        modelo.redes =
            Some(Redes::entrena(&x, &y).map_err(|e| format!("redes de {horas} h: {e}"))?);
        modelos.push(modelo);
    }
    let escribe = |m: &[seis_entrena::Modelo]| {
        let mut bin = Vec::new();
        seis_entrena::escribe(&mut bin, [&m[0], &m[1], &m[2]])
            .map_err(|e| format!("escribiendo los modelos: {e}"))?;
        Ok::<_, String>(bin)
    };
    let con = escribe(&modelos)?;
    verifica_seis2(&con)?;
    modelos.iter_mut().for_each(|m| m.redes = None);
    let sin = escribe(&modelos)?;
    exige!(
        Seis::lee(&sin).is_some(),
        "SEIS1 rechazado por el lector de cartera"
    );
    Ok([con, sin])
}

fn main() -> Result<()> {
    let reloj = Instant::now();
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    exige!(
        args.len() == 3,
        "uso: seis_reentrena CARPETA_DE_DATOS PRIMER_DIA_DE_UN_MES SALIDA"
    );
    let corte = primero_de_mes(
        args[1]
            .to_str()
            .ok_or("fecha del corte no válida en UTF-8")?,
    )?;
    let ahora = (Utc::now().timestamp() / 3600) as usize;
    exige!(
        ahora > corte - 3 * PASO,
        "la última vela necesaria todavía no ha cerrado"
    );
    let destino = PathBuf::from(&args[2]);
    exige!(
        destino.extension().is_some_and(|ext| ext == "bin"),
        "la salida tiene que acabar en .bin"
    );
    let reciente = ahora < corte + 14 * 24;
    let red = Red::nueva(PathBuf::from(&args[0]))?;
    let (inicio, monedas) = censo(&red)?;
    let c = Calendario::nuevo(inicio, corte)?;
    eprintln!(
        "H0 {inicio}, corte {corte} UTC, {} símbolos históricos",
        monedas.len()
    );
    let panel = arma(&red, &monedas, c, reciente)?;
    eprintln!(
        "{} archivos nuevos, {} complementos públicos, {} bytes de red, incluidas listas",
        red.archivos.load(Ordering::Relaxed),
        red.complementos.load(Ordering::Relaxed),
        red.recibidos.load(Ordering::Relaxed)
    );
    let destinos = [destino.clone(), destino.with_extension("seis.bin")];
    for (bin, destino) in ajusta(&panel, c)?.iter().zip(destinos) {
        guarda(&destino, bin)?;
        eprintln!(
            "{}  {} bytes  SHA-256 {}  {:.1} s",
            destino.display(),
            bin.len(),
            huella(bin),
            reloj.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn corta() -> Calendario {
        Calendario::nuevo(0, 1680).unwrap()
    }

    fn moneda() -> Rejilla {
        let mut r = Rejilla::nueva(0, corta().ultima() + 1);
        for i in 0..r.cierre.len() {
            r.cierre[i] = 100.0 + (i % 2) as f64;
            r.alto[i] = 102.0;
            r.bajo[i] = 99.0;
            r.volumen[i] = 500_000.0;
            r.operaciones[i] = 150.0;
            r.compra[i] = 300_000.0;
            r.precio[i] = 100_f32.ln();
        }
        r
    }

    fn candidata(moneda: usize, volatilidad: f32) -> Candidata {
        Candidata {
            moneda,
            diario: 12e6,
            volatilidad,
        }
    }

    /// La memoria que promete el informe, con el relleno de las estructuras en 64 bits.
    #[test]
    fn las_filas_caben_en_lo_previsto() {
        assert!(std::mem::size_of::<Fila>() <= 896);
        assert!(std::mem::size_of::<Parte>() <= 24);
        assert!(std::mem::size_of::<Candidata>() <= 16);
        assert_eq!((MEDIDAS, PUESTOS), (seis_entrena::MEDIDAS, 100));
    }

    /// El caso que debe fallar: las dos últimas decisiones miran horas que ya no se leen. Sin dato, no un error.
    #[test]
    fn lo_que_valia_aqui_acaba_donde_acaban_las_horas() {
        let (r, c) = (moneda(), corta());
        let v = velas_de_aqui(&r, c);
        let sin: Vec<_> = (0..c.decisiones).filter(|&j| v[j][0].is_nan()).collect();
        assert_eq!((v.len(), sin), (59, vec![57, 58]));
        assert!(v[..57].iter().all(|x| x[1] == 12e6));
        assert_eq!(v[56][0], r.cierre[c.ultima() - 1]);
    }

    #[test]
    fn doce_horas_a_mano() {
        let mut r = Rejilla::nueva(0, 18);
        r.precio[4] = 100_f32.ln();
        r.precio[16] = 110_f32.ln();
        r.pago[4] = 0.1; // no se cobra en la entrada
        r.pago[8] = 0.002;
        r.pago[16] = -0.001;
        r.pago[17] = 0.1;
        let y = tramo(&r, 4, 12, 40).unwrap().unwrap();
        assert_eq!(y.fin, 16);
        assert!((y.valor - (0.10 - 0.002 + 0.001)).abs() < 1e-6);
        r.precio[16] = 1000_f32.ln();
        let y = tramo(&r, 4, 12, 40).unwrap().unwrap();
        assert!((y.valor - (0.7_f64.exp_m1() - 0.001)).abs() < 1e-6);
    }

    #[test]
    fn universo_de_una_fecha_y_limite_de_cien() {
        let c = corta();
        let mut r = moneda();
        let mut foto = Vec::new();
        for i in (0..=100).rev() {
            let mut q = candidatas(&r, c, i)[0].1;
            q.diario += i as f32 * 100.0;
            ofrece(&mut foto, q);
        }
        assert_eq!(foto.len(), 100);
        assert_eq!((foto[0].moneda, foto[99].moneda), (100, 1));
        r.volumen.fill(400_000.0);
        assert!(candidatas(&r, c, 101).is_empty());
        r.volumen.fill(500_000.0);
        r.cierre[..5].fill(f64::NAN);
        assert_eq!(candidatas(&r, c, 102)[0].0, 1); // 1439 observaciones en j=0
        assert!(permitida("LUNAUSDT") && permitida("币安人生USDT"));
        for s in [
            "BTCDOMUSDT",
            "USDCUSDT",
            "DEFIUSDT",
            "FOOTBALLUSDT",
            "BLUEBIRDUSDT",
            "BTCUSDC",
            "BTCUSDT_261225",
            "../BTCUSDT",
        ] {
            assert!(!permitida(s));
        }
    }

    #[test]
    fn retirada_conserva_la_ultima_salida_alcanzable() {
        let c = corta();
        let a = c.primera;
        let mut r = moneda();
        r.cierre[a + 7..].fill(f64::NAN);
        r.precio[a + 6] = 105_f32.ln();
        r.precio[a + 7..].fill(f32::NAN);
        r.prolonga_precio();
        assert_eq!(candidatas(&r, c, 0).len(), 2);
        assert!((tramo(&r, a, 12, c.corte).unwrap().unwrap().valor - 0.05).abs() < 1e-6);
        assert!(tramo(&r, a, 24, c.corte).unwrap().is_none());
    }

    #[test]
    fn no_se_exige_la_vela_siguiente_y_el_hueco_no_se_comprime() {
        let c = corta();
        let mut r = moneda();
        let a = c.primera;
        r.cierre[a..a + 7].fill(f64::NAN);
        r.precio[a..a + 7].fill(f32::NAN);
        r.prolonga_precio();
        let candidatas = candidatas(&r, c, 0);
        assert_eq!((candidatas[0].0, candidatas[1].0), (0, 2));
        assert!(r.precio[a + 5].is_finite() && r.precio[a + 6].is_nan());
        assert!(r.cierre[a + 5].is_nan());
    }

    fn coste(intervalo: usize) -> f64 {
        let mut r = Rejilla::nueva(0, 26);
        r.precio.fill(0.0);
        let p = Parte {
            desde: 0,
            hasta: 26,
            fuente: Fuente::Diaria,
        };
        let mut csv = String::from("calc_time,funding_interval_hours,last_funding_rate\n");
        for h in (0..=24).step_by(intervalo) {
            csv.push_str(&format!("{},{intervalo},0.001\n", h as u64 * HORA_MS + 5));
        }
        r.csv(PAGOS, p, &csv).unwrap();
        assert!(r.pago[1].is_nan());
        -tramo(&r, 0, 24, 48).unwrap().unwrap().valor
    }

    #[test]
    fn financiacion_cada_cuatro_horas() {
        assert!((coste(4) - 0.006).abs() < 1e-9);
    }

    #[test]
    fn financiacion_cada_ocho_horas() {
        assert!((coste(8) - 0.003).abs() < 1e-9);
    }

    #[test]
    fn rechaza_antes_de_entrenar_si_una_etiqueta_toca_o_cruza_el_corte() {
        let c = corta();
        for j in [c.decisiones - 3, c.decisiones - 2] {
            let mut fila = Fila::vacia();
            fila.y[0] = Some(Etiqueta {
                fin: c.entrada(j) + 12,
                valor: 0.1,
            });
            let mut fechas: Vec<Vec<Fila>> = (0..c.decisiones).map(|_| Vec::new()).collect();
            fechas[j].push(fila);
            let panel = Panel {
                fechas,
                posiciones: vec![vec![(j, 0)]],
            };
            let error = ajusta(&panel, c).unwrap_err();
            assert!(error.to_string().contains("fuga temporal"));
        }
    }

    #[test]
    fn separacion_exacta_en_los_tres_plazos() {
        let c = corta();
        assert_eq!(c.primera, 1444);
        for hz in PLAZOS {
            let j = c.decisiones - hz / PASO - 3;
            assert!(c.admite(j, hz) && !c.admite(j + 1, hz));
            let a = c.entrada(j);
            assert_eq!(a + hz, c.corte - 12);
            assert!(verifica_fin(a, hz, a + hz, c.corte).is_ok());
            assert!(verifica_fin(a + 4, hz, a + hz + 4, c.corte).is_err());
        }
        assert!(primero_de_mes("2026-10-01").is_ok() && primero_de_mes("2027-01-01").is_ok());
        assert!(primero_de_mes("2026-10-02").is_err() && primero_de_mes("2026-11-01").is_ok());
    }

    #[test]
    fn normaliza_solo_etiquetas_finitas_y_ordena_todo_el_universo() {
        let foto = [candidata(0, 0.01), candidata(1, 0.20), candidata(2, 0.30)];
        let mut filas = [Fila::vacia(), Fila::vacia(), Fila::vacia()];
        for (i, f) in filas.iter_mut().enumerate() {
            f.x[0] = [1.0, 1.0, f64::NAN][i];
            f.x[DEL_MERCADO[0]] = [3.0, 6.0, 9.0][i];
        }
        filas[0].y[0] = Some(Etiqueta {
            fin: 16,
            valor: 0.1,
        });
        filas[1].y[0] = Some(Etiqueta {
            fin: 16,
            valor: 0.0,
        });
        filas[0].y[1] = Some(Etiqueta {
            fin: 28,
            valor: 10.0,
        });
        filas[1].y[1] = Some(Etiqueta {
            fin: 28,
            valor: 0.0,
        });
        normaliza(&foto, &mut filas);
        let esperado = 0.1 / (0.1 * 12_f64.sqrt() + 1e-9) / 2.0;
        assert!((filas[0].y[0].unwrap().valor - esperado).abs() < 1e-7);
        assert!((filas[1].y[0].unwrap().valor + esperado).abs() < 1e-7);
        assert!(filas[2].y[0].is_none());
        assert_eq!(filas[0].y[1].unwrap().valor, 4.0);
        assert_eq!(filas[1].y[1].unwrap().valor, -4.0);
        assert_eq!(
            [filas[0].x[0], filas[1].x[0], filas[2].x[0]],
            [0.25, 0.25, 0.0]
        );
        assert!(filas.iter().all(|f| f.x[PROPIAS] == 6.0));
    }

    #[test]
    fn lector_sin_cabecera_con_cabecera_y_unidad_incorrecta() {
        let p = Parte {
            desde: 0,
            hasta: 24,
            fuente: Fuente::Diaria,
        };
        let mut r = Rejilla::nueva(0, 24);
        let datos = "0,7,12,6,9,2,3599999,20,7,1,11,0\n7200000,9,14,7,10,3,10799999,30,6,2,20,0";
        r.csv(VELAS, p, datos).unwrap();
        assert!(r.cierre[1].is_nan());
        assert_eq!(
            (r.cierre[0], r.volumen[0], r.operaciones[0], r.compra[0]),
            (9.0, 20.0, 7.0, 11.0)
        );
        assert_eq!(r.precio[0], 10_f32.ln());
        r.csv(PRIMAS, p, "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\r\n3600000,0,0,0,-0.001,0,7199999,0,720,0,0,0\r\n").unwrap();
        assert!(r.prima[1] < 0.0 && r.prima[0].is_nan());
        assert!(r.csv(PAGOS, p, "3600000000,8,0.0001").is_err());
    }

    #[test]
    fn un_pago_no_se_repite_si_existen_mes_y_dia() {
        let enero = NaiveDate::from_ymd_opt(2026, 1, 1).unwrap();
        let febrero = enero + Months::new(1);
        let meses = BTreeSet::from([enero, febrero]);
        let partes = combina(&BTreeSet::from([enero]), &meses, &meses, hora(febrero) + 24);
        assert_eq!(partes.len(), 2);
        assert_eq!(partes[0].fuente, Fuente::Mensual);
        assert_eq!(partes[1].fuente, Fuente::Diaria);
        assert_eq!(partes[0].hasta, partes[1].desde);
        assert_eq!(
            prefijo("XUSDT", PAGOS, true),
            "data/futures/um/monthly/fundingRate/XUSDT/XUSDT-fundingRate-"
        );
    }

    #[test]
    fn orden_por_moneda_y_despues_fecha() {
        let fila = |v: f64| {
            let mut f = Fila::vacia();
            f.x[0] = v;
            f.y[0] = Some(Etiqueta { fin: 20, valor: v });
            f
        };
        let panel = Panel {
            fechas: vec![vec![fila(1.0), fila(3.0)], vec![fila(2.0), Fila::vacia()]],
            posiciones: vec![vec![(0, 0), (1, 0)], vec![(0, 1), (1, 1)]],
        };
        let (x, y) = matriz(&panel, 0, 3).unwrap();
        assert_eq!(y, [1.0, 2.0, 3.0]);
        assert_eq!([x[0], x[MEDIDAS], x[2 * MEDIDAS]], [1.0, 2.0, 3.0]);
    }

    #[test]
    fn suma_y_nombre_del_zip() {
        let recibo = b"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  x.zip\n";
        assert!(comprueba(b"abc", recibo, "x.zip"));
        assert!(!comprueba(b"abd", recibo, "x.zip"));
        assert!(!comprueba(b"abc", recibo, "y.zip"));
    }

    #[test]
    fn pagina_del_indice_s3() {
        let xml = r#"<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
          <Name>prueba</Name><Prefix>data/</Prefix><Marker/><MaxKeys>2</MaxKeys>
          <Delimiter>/</Delimiter><NextMarker>data/B/</NextMarker>
          <IsTruncated>true</IsTruncated><CommonPrefixes><Prefix>data/A/</Prefix></CommonPrefixes>
          <CommonPrefixes><Prefix>data/B/</Prefix></CommonPrefixes></ListBucketResult>"#;
        let p = pagina_s3(xml, "prueba", "data/", true, "").unwrap();
        assert!(p.truncada && p.objetos.is_empty());
        assert_eq!(p.siguiente.as_deref(), Some("data/B/"));
        assert_eq!(p.directorios[1], "data/B/");
    }

    #[test]
    fn cambiar_el_futuro_no_mueve_las_medidas() {
        let c = corta();
        let mut r = moneda();
        let a = c.primera;
        let antes = mide(&r, c, 0, 0.01).unwrap();
        r.cierre[a..].fill(300.0);
        r.volumen[a..].fill(1.0);
        r.prima[a..].fill(0.03);
        r.pago[a + 4] = 0.02;
        let despues = mide(&r, c, 0, 0.01).unwrap();
        assert_eq!(antes.x.map(f64::to_bits), despues.x.map(f64::to_bits));
        assert_ne!(antes.y[0].unwrap().valor, despues.y[0].unwrap().valor);
    }

    fn panel_de_prueba() -> (Calendario, Panel) {
        let c = corta();
        let r = moneda();
        let mut otra = moneda();
        otra.pago[c.primera + 8] = 0.001;
        let foto = [candidata(0, 0.01), candidata(1, 0.01)];
        let mut fechas = Vec::new();
        for j in 0..2 {
            let mut filas = vec![
                mide(&r, c, j, 0.01).unwrap(),
                mide(&otra, c, j, 0.01).unwrap(),
            ];
            normaliza(&foto, &mut filas);
            fechas.push(filas);
        }
        let panel = Panel {
            fechas,
            posiciones: vec![vec![(0, 0), (1, 0)], vec![(0, 1), (1, 1)]],
        };
        (c, panel)
    }

    #[test]
    fn del_dato_inventado_al_lector_seis1() {
        let (c, panel) = panel_de_prueba();
        let mut modelos = Vec::new();
        for (k, n) in valida(&panel, c).unwrap().into_iter().enumerate() {
            let (x, y) = matriz(&panel, k, n).unwrap();
            modelos.push(seis_entrena::entrena(&x, &y, 2).unwrap());
        }
        let mut datos = Vec::new();
        seis_entrena::escribe(&mut datos, [&modelos[0], &modelos[1], &modelos[2]]).unwrap();
        assert_eq!(&datos[..8], b"SEIS1\0\0\0");
        assert!(Seis::lee(&datos).is_some());
        assert!(verifica_seis2(&datos).is_err());
    }

    #[test]
    fn solo_complementa_la_cola_sin_archivo_y_respeta_el_corte() {
        let corte = primero_de_mes("2027-01-01").unwrap();
        let c = Calendario::nuevo(corte - 3000, corte).unwrap();
        let mut partes = Vec::new();
        completa_cola(&mut partes, c, c.ultima() + 1, PAGOS, false);
        assert!(partes.is_empty());
        completa_cola(&mut partes, c, c.ultima() + 1, PAGOS, true);
        completa_cola(&mut partes, c, c.ultima() + 1, PAGOS, true);
        assert_eq!(partes.len(), 1);
        let p = partes[0];
        assert_eq!(p.hasta - 1, corte - 12);
        let mut r = Rejilla::nueva(c.inicio, p.hasta - c.inicio);
        let json = format!(
            r#"[{{"symbol":"AUSDT","fundingTime":{},"fundingRate":"0.001"}}]"#,
            (p.hasta - 1) as u64 * HORA_MS + 5
        );
        assert!(r.json("BUSDT", PAGOS, p, json.as_bytes()).is_err());
        r.json("AUSDT", PAGOS, p, json.as_bytes()).unwrap();
        assert!((r.pago.last().unwrap() - 0.001).abs() < 1e-9);
        // El dividendo de una acción se cobra un segundo después del pago normal: cuentan los dos.
        let hora = (p.hasta - 2) as u64 * HORA_MS;
        for (ms, tasa) in [
            (hora + 2, "0.0002"),
            (hora + 1001, "-0.0005"),
            (hora + 1001, "-0.0005"),
        ] {
            r.coloca(PAGOS, p, &[&ms.to_string(), "1", tasa]).unwrap();
        }
        assert!((r.pago[r.pago.len() - 2] + 0.0003).abs() < 1e-9);
    }

    #[test]
    fn solo_ensenan_las_criptomonedas() {
        let contrato = |s: &str, tipo: &str, de: &str| {
            format!(r#"{{"symbol":"{s}","contractType":"{tipo}","underlyingType":"{de}"}}"#)
        };
        let lista = [
            contrato("BTCUSDT", "PERPETUAL", "COIN"),
            contrato("AAPLUSDT", "TRADIFI_PERPETUAL", "EQUITY"),
            contrato("BTCDOMUSDT", "PERPETUAL", "INDEX"),
            contrato("BTCUSDT_261225", "CURRENT_QUARTER", "COIN"),
        ];
        let datos = format!(r#"{{"symbols":[{}]}}"#, lista.join(","));
        let bien = criptomonedas(datos.as_bytes()).unwrap();
        assert_eq!(bien.into_iter().collect::<Vec<_>>(), ["BTCUSDT"]);
        assert!(criptomonedas(b"{}").is_err());
    }

    fn ejemplo(marca: &str, resto: &str, truncada: bool) -> String {
        let archivo = direccion(BINANCE_ARCHIVO_URL).unwrap();
        let nombre = archivo.host_str().unwrap();
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
            <ListBucketResult><Name>{nombre}</Name><Prefix>d/</Prefix>
            <Marker>{marca}</Marker><MaxKeys>64</MaxKeys>
            <IsTruncated>{truncada}</IsTruncated>{resto}</ListBucketResult>"#
        )
    }

    fn entrada(clave: &str) -> String {
        format!("<Contents><Key>{clave}</Key><Size>2</Size></Contents>")
    }

    fn simula(xml: &str) -> Result<Vec<String>> {
        recorre_indice("d/", false, None, |_| Ok(xml.as_bytes().to_vec()))
    }

    #[test]
    fn lista_del_almacen_con_dos_paginas() {
        let mut n = 0;
        let valores = recorre_indice("d/", true, None, |url| {
            n += 1;
            let m = url
                .query_pairs()
                .find(|(k, _)| k == "marker")
                .map(|(_, v)| v.into_owned());
            assert_eq!(
                url.query_pairs().filter(|(k, _)| k == "delimiter").count(),
                1
            );
            assert!(url.query_pairs().all(|(k, _)| k != "list-type"));
            let xml = match n {
                1 => {
                    assert_eq!(m, None);
                    ejemplo(
                        "",
                        "<Delimiter>/</Delimiter><NextMarker>d/A+/</NextMarker>\
                        <CommonPrefixes><Prefix>d/A+/</Prefix></CommonPrefixes>",
                        true,
                    )
                }
                2 => {
                    assert_eq!(m.as_deref(), Some("d/A+/"));
                    ejemplo(
                        "d/A+/",
                        "<Delimiter>/</Delimiter>\
                        <CommonPrefixes><Prefix>d/B/</Prefix></CommonPrefixes>",
                        false,
                    )
                }
                _ => panic!("no se debe solicitar una tercera página"),
            };
            Ok(xml.into_bytes())
        })
        .unwrap();
        assert_eq!(n, 2);
        assert_eq!(valores, ["d/A+/", "d/B/"]);
    }

    #[test]
    fn lista_rota_no_confunde_un_prefijo_con_una_clave() {
        let mal = ejemplo("", "<Contents><Prefix>d/A.zip</Prefix></Contents>", false);
        assert!(simula(&mal).is_err());
    }

    #[test]
    fn lista_cortada_a_la_mitad_nunca_se_da_por_completa() {
        let cuerpo = entrada("d/A.zip") + &entrada("d/B.zip");
        let xml = ejemplo("", &cuerpo, false);
        assert_eq!(simula(&xml).unwrap(), ["d/A.zip", "d/B.zip"]);
        // Incluye el corte tras IsTruncated=false y después del primer Contents válido.
        for fin in 0..xml.len() {
            assert!(
                simula(&xml[..fin]).is_err(),
                "corte aceptado en el byte {fin}"
            );
        }
    }

    #[test]
    fn clave_del_recibo_marca_la_pagina_siguiente() {
        let mut n = 0;
        let archivos = recorre_indice("d/", false, Some(("d/00", "d/C")), |url| {
            n += 1;
            let marca = url
                .query_pairs()
                .find(|(k, _)| k == "marker")
                .unwrap()
                .1
                .into_owned();
            let xml = if n == 1 {
                assert_eq!(marca, "d/00");
                ejemplo(
                    &marca,
                    &(entrada("d/A.zip") + &entrada("d/A.zip.CHECKSUM")),
                    true,
                )
            } else {
                assert_eq!(n, 2);
                assert_eq!(marca, "d/A.zip.CHECKSUM");
                ejemplo(&marca, &(entrada("d/B.zip") + &entrada("d/C.zip")), true)
            };
            Ok(xml.into_bytes())
        })
        .unwrap();
        assert_eq!(archivos, ["d/A.zip", "d/B.zip"]);
        assert_eq!(n, 2);
    }

    #[test]
    fn no_admite_xml_sin_estado_final() {
        let xml = ejemplo("", &entrada("d/A.zip"), false);
        assert!(simula(&xml.replace("<IsTruncated>false</IsTruncated>", "")).is_err());
        assert!(simula(&xml.replace(">false<", ">quizá<")).is_err());
    }

    #[test]
    fn rechaza_estado_duplicado_aunque_coincida() {
        assert!(simula(&ejemplo("", "<IsTruncated>false</IsTruncated>", false)).is_err());
    }

    #[test]
    fn pagina_truncada_sin_elementos_es_error() {
        assert!(simula(&ejemplo("", "", true)).is_err());
        assert!(simula(&ejemplo("", "", false)).unwrap().is_empty());
    }

    #[test]
    fn directorio_truncado_necesita_next_marker() {
        let xml = ejemplo(
            "",
            "<Delimiter>/</Delimiter><CommonPrefixes><Prefix>d/A/</Prefix></CommonPrefixes>",
            true,
        );
        assert!(recorre_indice("d/", true, None, |_| Ok(xml.as_bytes().to_vec())).is_err());
    }

    #[test]
    fn marcador_de_otra_vuelta_no_avanza() {
        let xml = ejemplo("", &entrada("d/A.zip"), true);
        let mut peticiones = 0;
        let resultado = recorre_indice("d/", false, None, |_| {
            peticiones += 1;
            Ok(xml.as_bytes().to_vec())
        });
        assert!(resultado.is_err());
        assert_eq!(peticiones, 2);
    }

    #[test]
    fn lista_ajena_no_se_fusiona_con_la_solicitada() {
        let xml = ejemplo("", &entrada("d/A.zip"), false);
        assert!(simula(&xml.replace("<Prefix>d/", "<Prefix>e/")).is_err());
        assert!(simula(&xml.replace("<Name>", "<Name>otro")).is_err());
        assert!(simula(&ejemplo("", &entrada("e/A.zip"), false)).is_err());
    }

    #[test]
    fn no_acepta_marcador_que_salta_claves() {
        let cuerpo = entrada("d/A.zip") + "<NextMarker>d/C.zip</NextMarker>";
        assert!(simula(&ejemplo("", &cuerpo, true)).is_err());
        assert!(simula(&ejemplo("", &cuerpo, false)).is_err());
    }

    #[test]
    fn cada_objeto_tiene_una_unica_clave() {
        let mal = "<Contents><Key>d/A.zip</Key><Key>d/B.zip</Key></Contents>";
        assert!(simula(&ejemplo("", mal, false)).is_err());
        assert!(simula(&ejemplo("", "<Contents><Key/></Contents>", false)).is_err());
    }

    #[test]
    fn entidades_xml_y_unicode_se_decodifican_una_sola_vez() {
        let xml = ejemplo("", &entrada("d/ñ&amp;A&#x2b;B.zip"), false);
        assert_eq!(simula(&xml).unwrap(), ["d/ñ&A+B.zip"]);
        assert_eq!(texto_xml("&amp;lt;").unwrap(), "&lt;");
        assert!(texto_xml("&falsa;").is_err());
        assert!(texto_xml("rot&").is_err());
    }

    #[test]
    fn no_hay_otra_raiz_ni_basura_al_final() {
        let xml = ejemplo("", &entrada("d/B.zip"), false);
        assert!(simula(&format!("{xml}{xml}")).is_err());
        assert!(simula(&format!("{xml}x")).is_err());
    }

    #[test]
    fn comprueba_orden_y_numero_de_claves() {
        let cuerpo = entrada("d/B.zip") + &entrada("d/A.zip");
        assert!(simula(&ejemplo("", &cuerpo, false)).is_err());
        let cuerpo = entrada("d/A.zip") + &entrada("d/B.zip");
        assert!(simula(&ejemplo("", &cuerpo, false).replace(">64<", ">1<")).is_err());
    }

    fn comprimido(nombres: &[&str]) -> Vec<u8> {
        use std::io::Write;
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for nombre in nombres {
            let opciones = zip::write::FileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            z.start_file(*nombre, opciones).unwrap();
            z.write_all(b"a,b\n").unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    #[test]
    fn zip_con_dos_archivos_no_elige_el_primero() {
        let zip = comprimido(&["a.csv", "b.csv"]);
        assert!(csv_unico(&zip, "dos.zip").unwrap_err().contains("hay 2"));
    }

    #[test]
    fn zip_unico_exige_csv_y_lectura_integra() {
        assert_eq!(
            csv_unico(&comprimido(&["a.csv"]), "a.zip").unwrap(),
            b"a,b\n"
        );
        assert!(csv_unico(&comprimido(&["a.txt"]), "a.zip").is_err());
        assert!(csv_unico(b"PK", "cortado.zip").is_err());
    }

    #[test]
    fn limite_de_bytes_inclusivo() {
        assert_eq!(acotado(&b"abc"[..], 3).unwrap(), b"abc");
        assert!(acotado(&b"abcd"[..], 3).is_err());
    }

    #[test]
    fn el_corte_es_el_primer_dia_de_un_mes() {
        assert!(primero_de_mes("2027-01-01").is_ok() && primero_de_mes("2027-02-01").is_ok());
        for fecha in ["2019-10-01", "2027-01-02", "2027-1-1", "x"] {
            assert!(primero_de_mes(fecha).is_err(), "{fecha}");
        }
    }

    #[test]
    fn medidas_constantes_y_empates() {
        assert_eq!(cartera_seis::desviacion([3.0; 24].into_iter(), 24), 0.0);
        let (p, n) = cartera_seis::puestos(&[5.0, 2.0, 5.0, f64::NAN]);
        assert_eq!(n, 3);
        assert_eq!(&p[..3], &[2.5, 1.0, 2.5]);
        assert!(p[3].is_nan());
    }

    #[test]
    fn se_excluyen_los_indices_y_se_admiten_simbolos_unicode() {
        assert!(permitida("龍USDT"));
        for s in ["BTCUSD", "DEFIUSDT", "USDCUSDT", "../BTCUSDT", "BTCDOMUSDT"] {
            assert!(!permitida(s), "{s}");
        }
    }

    #[test]
    fn seis2_de_ida_y_vuelta_con_las_mismas_filas() {
        let (c, panel) = panel_de_prueba();
        let [mut bin, sin] = ajusta(&panel, c).unwrap();
        assert_eq!(&bin[..8], b"SEIS2\0\0\0");
        assert_eq!(&sin[..8], b"SEIS1\0\0\0");
        assert!(Seis::lee(&bin).is_some());
        let mut esperados = Vec::new();
        let mut bytes_redes = Vec::new();
        for (k, n) in valida(&panel, c).unwrap().into_iter().enumerate() {
            let (x, y) = matriz(&panel, k, n).unwrap();
            let mut m = seis_entrena::entrena(&x, &y, 2).unwrap();
            let redes = Redes::entrena(&x, &y).unwrap();
            redes.escribe(&mut bytes_redes);
            m.redes = Some(redes);
            esperados.push(m);
        }
        assert_eq!(bytes_redes.len(), 1_054_764, "tres redes de diez arranques");
        let mut segundo = Vec::new();
        seis_entrena::escribe(&mut segundo, [&esperados[0], &esperados[1], &esperados[2]]).unwrap();
        assert_eq!(bin, segundo);
        assert!(verifica_seis2(&bin[..bin.len() - 1]).is_err());
        bin.push(0);
        assert!(verifica_seis2(&bin).is_err());
    }
}
