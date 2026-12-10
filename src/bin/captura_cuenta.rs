use std::cmp::Ordering;
use std::env::{self, VarError};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio_tungstenite::{connect_async, tungstenite::Message};

use execution_engine::binance_api::sign_payload_to_buffer;
use execution_engine::client::{BinanceClient, BINANCE_TESTNET_URL};
use execution_engine::importe_venue::importe_venue;
use execution_engine::ntp::PERIODO_SINCRONIZACION;
use execution_engine::user_data_stream::HOST_FEED_TESTNET_USDM;
use quantum_engine::arranque_entorno::{mapa_dotenv, PAREJAS_TESTNET};

type Resultado<T> = Result<T, &'static str>;

const TOPE_STREAM: Duration = PERIODO_SINCRONIZACION;

fn validar_testnet(use_testnet: Option<&str>, base: &str) -> Resultado<()> {
    if use_testnet != Some("true") || base != BINANCE_TESTNET_URL {
        return Err("Captura rechazada: se requiere USE_TESTNET=true y la URL base Testnet.");
    }
    Ok(())
}

struct Credenciales {
    llave: String,
    secreto: String,
}

fn leer_credenciales(entorno: &impl Fn(&str) -> Option<String>) -> Resultado<Credenciales> {
    let mut preferida = None;
    for (nombre_llave, nombre_secreto) in PAREJAS_TESTNET {
        match (entorno(nombre_llave), entorno(nombre_secreto)) {
            (None, None) => {}
            (Some(llave), Some(secreto))
                if !llave.trim().is_empty() && !secreto.trim().is_empty() =>
            {
                if preferida.is_none() {
                    preferida = Some(Credenciales { llave, secreto });
                }
            }
            _ => return Err("Hay un par de credenciales Testnet incompleto o vacio."),
        }
    }
    preferida.ok_or("Faltan credenciales Testnet.")
}

fn valor_entorno(
    nombre: &str,
    dotenv: &std::collections::HashMap<String, String>,
) -> Option<String> {
    match env::var(nombre) {
        Ok(valor) => Some(valor),
        Err(VarError::NotPresent) => dotenv.get(nombre).cloned(),
        Err(VarError::NotUnicode(_)) => Some(String::new()),
    }
}

#[derive(Clone, Copy)]
enum Consulta {
    Cuenta,
    Posiciones,
    Ordenes,
    Indice,
}

impl Consulta {
    fn nombre(self) -> &'static str {
        match self {
            Self::Cuenta => "cuenta",
            Self::Posiciones => "posiciones",
            Self::Ordenes => "ordenes",
            Self::Indice => "indice",
        }
    }

    fn ruta(self) -> &'static str {
        match self {
            Self::Cuenta => "/fapi/v2/account",
            Self::Posiciones => "/fapi/v2/positionRisk",
            Self::Ordenes => "/fapi/v1/openOrders",
            Self::Indice => "/fapi/v1/assetIndex",
        }
    }
}

enum Comando {
    Rest(Consulta),
    StreamIndice(Duration),
    Todo,
    Maniobra { simbolo: String, nocional: f64 },
    Reconexion,
}

const CONSULTAS_TODO: &[Consulta] = &[
    Consulta::Cuenta,
    Consulta::Posiciones,
    Consulta::Ordenes,
    Consulta::Indice,
];
const STREAM_INDICE: &str = "!assetIndex@arr";
const NOMBRE_STREAM: &str = "stream-indice";
const USO: &str = "Uso: captura_cuenta <cuenta|posiciones|ordenes|indice|stream-indice SEGUNDOS|todo|maniobra SIMBOLO NOCIONAL_USDT|reconexion> --salida CARPETA";

fn argumentos() -> Resultado<(Comando, PathBuf)> {
    argumentos_de(env::args_os().skip(1))
}

fn argumentos_de(
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Resultado<(Comando, PathBuf)> {
    let comando = match args.next().as_deref().and_then(OsStr::to_str) {
        Some("cuenta") => Comando::Rest(Consulta::Cuenta),
        Some("posiciones") => Comando::Rest(Consulta::Posiciones),
        Some("ordenes") => Comando::Rest(Consulta::Ordenes),
        Some("indice") => Comando::Rest(Consulta::Indice),
        Some("stream-indice") => {
            let segundos = args
                .next()
                .as_deref()
                .and_then(OsStr::to_str)
                .and_then(|s| s.parse::<NonZeroU64>().ok())
                .ok_or("stream-indice requiere una duracion positiva en segundos.")?;
            let duracion = Duration::from_secs(segundos.get());
            if duracion > TOPE_STREAM {
                return Err("La duracion de stream-indice supera el tope.");
            }
            Comando::StreamIndice(duracion)
        }
        Some("todo") => Comando::Todo,
        Some("maniobra") => {
            let simbolo = args
                .next()
                .as_deref()
                .and_then(OsStr::to_str)
                .filter(|s| simbolo_valido(s))
                .ok_or("maniobra requiere un SIMBOLO en mayusculas, por ejemplo XRPUSDT.")?
                .to_owned();
            let nocional = args
                .next()
                .as_deref()
                .and_then(OsStr::to_str)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0 && *v <= TOPE_NOCIONAL_USDT)
                .ok_or("maniobra requiere un NOCIONAL_USDT mayor que 0 y no mayor que 10.")?;
            Comando::Maniobra { simbolo, nocional }
        }
        Some("reconexion") => Comando::Reconexion,
        _ => return Err(USO),
    };
    if args.next().as_deref() != Some(OsStr::new("--salida")) {
        return Err(USO);
    }
    let salida = args.next().filter(|s| !s.is_empty()).ok_or(USO)?;
    if args.next().is_some() {
        return Err(USO);
    }
    Ok((comando, PathBuf::from(salida)))
}

fn nombre_archivo(nombre: &str, hora: DateTime<Utc>) -> String {
    format!("aconf_{nombre}_{}.json", hora.format("%H%M%S"))
}

fn guardar(salida: &Path, nombre: &str, cuerpo: &str) -> Resultado<()> {
    let nombre_json = nombre_archivo(nombre, Utc::now());
    let ruta_json = salida.join(&nombre_json);
    let ruta_sha = ruta_json.with_extension("sha256");
    if ruta_sha
        .try_exists()
        .map_err(|_| "No se pudo comprobar el archivo SHA256.")?
    {
        return Err("Ya existe un SHA256 para ese nombre de captura.");
    }
    let mut archivo = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(ruta_json)
        .map_err(|_| "No se pudo crear el JSON. Compruebe la ruta o si ya existe.")?;
    archivo
        .write_all(cuerpo.as_bytes())
        .map_err(|_| "Escritura del JSON incompleta.")?;
    let mut sha = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(ruta_sha)
        .map_err(|_| "JSON escrito. No se pudo crear su archivo SHA256.")?;
    writeln!(sha, "{:x}", Sha256::digest(cuerpo.as_bytes()))
        .map_err(|_| "JSON escrito. Escritura del archivo SHA256 incompleta.")?;
    writeln!(io::stdout().lock(), "Guardado: {nombre_json} y su SHA256.").map_err(|_| ERROR_CONSOLA)
}

fn filtrar_salida<'a>(texto: &'a str, privados: &[&str]) -> Resultado<&'a str> {
    const RECHAZO: &str = "Captura descartada: contiene datos reservados de la solicitud.";
    let reservado = |cadena: &str| {
        let minusculas = cadena.to_ascii_lowercase();
        [
            "signature",
            "timestamp",
            "apikey",
            "api_key",
            "api-key",
            "secretkey",
            "secret_key",
            "listenkey",
        ]
        .iter()
        .any(|nombre| minusculas.contains(*nombre))
            || privados.iter().any(|valor| cadena.contains(*valor))
    };
    if reservado(texto) {
        return Err(RECHAZO);
    }

    // Revisar cada cadena decodificada, incluso la de una clave JSON repetida.
    // El texto valido sale intacto. La respuesta contaminada se descarta entera.
    let mut inicio = None;
    let mut escape = false;
    for (indice, caracter) in texto.char_indices() {
        match (inicio, escape, caracter) {
            (None, _, '"') => inicio = Some(indice),
            (Some(_), true, _) => escape = false,
            (Some(_), false, '\\') => escape = true,
            (Some(pos), false, '"') => {
                let token = texto.get(pos..=indice).ok_or("Cadena JSON invalida.")?;
                let cadena: String =
                    serde_json::from_str(token).map_err(|_| "Cadena JSON invalida.")?;
                let reservado_codificado = cadena.contains('%')
                    && url::form_urlencoded::parse(cadena.as_bytes())
                        .any(|(clave, valor)| reservado(&clave) || reservado(&valor));
                if reservado(&cadena) || reservado_codificado {
                    return Err(RECHAZO);
                }
                inicio = None;
            }
            _ => {}
        }
    }
    Ok(texto)
}

async fn get_indice(url: &str) -> Resultado<String> {
    // El cliente firmado adjunta la llave en get_payload. Este recurso es publico.
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(PERIODO_SINCRONIZACION)
        .build()
        .map_err(|_| "No se pudo construir el cliente GET publico.")?;
    let respuesta = http
        .get(url)
        .send()
        .await
        .map_err(|_| "Fallo de transporte en GET indice.")?;
    if !respuesta.status().is_success() {
        return Err("GET indice devolvio un estado HTTP sin exito.");
    }
    let cuerpo = respuesta
        .bytes()
        .await
        .map_err(|_| "No se pudo leer el cuerpo de GET indice.")?;
    String::from_utf8(cuerpo.to_vec()).map_err(|_| "Cuerpo de GET indice sin UTF-8 valido.")
}

async fn capturar_rest(
    consulta: Consulta,
    salida: &Path,
    cliente: &BinanceClient,
    credenciales: Option<&Credenciales>,
) -> Resultado<()> {
    let url = format!("{}{}", cliente.get_base_url(), consulta.ruta());
    let (cuerpo, hora) = match consulta {
        Consulta::Indice => {
            let cuerpo = get_indice(&url).await?;
            filtrar_salida(&cuerpo, &[])?;
            (cuerpo, None)
        }
        _ => {
            let credenciales = credenciales.ok_or("Faltan credenciales Testnet.")?;
            let hora = cliente
                .fetch_server_time()
                .await
                .map_err(|_| "No se pudo leer la hora del servidor para firmar.")?;
            let consulta_firmable = format!("timestamp={hora}");
            // Longitud del buffer exigida por sign_payload_to_buffer (binance_api.rs).
            let mut firma = [0; 64];
            sign_payload_to_buffer(&consulta_firmable, &credenciales.secreto, &mut firma);
            let firma = std::str::from_utf8(&firma).map_err(|_| "Firma local invalida.")?;
            let url = format!("{url}?{consulta_firmable}&signature={firma}");
            let (_, cuerpo) = cliente
                .get_payload(&url)
                .await
                .map_err(|_| "Fallo el GET firmado de lectura.")?;
            filtrar_salida(
                &cuerpo,
                &[
                    credenciales.llave.as_str(),
                    credenciales.secreto.as_str(),
                    firma,
                ],
            )?;
            (cuerpo, Some(hora))
        }
    };

    let json = serde_json::from_str(&cuerpo).map_err(|_| "El cuerpo REST no es JSON valido.")?;
    guardar(salida, consulta.nombre(), &cuerpo)?;
    resumir_rest(consulta, &json, &mut io::stdout().lock())?;
    let hora = match hora {
        Some(hora) => Some(hora),
        None => cliente.fetch_server_time().await.ok(),
    };
    imprimir_hora(hora)
}

fn es_frame_indice(json: &Value) -> bool {
    let datos = match json.get("stream") {
        Some(stream) if stream.as_str() == Some(STREAM_INDICE) => json.get("data"),
        Some(_) => None,
        None => Some(json),
    };
    let es_evento =
        |evento: &Value| evento.get("e").and_then(Value::as_str) == Some("assetIndexUpdate");
    match datos {
        Some(Value::Array(eventos)) => !eventos.is_empty() && eventos.iter().all(es_evento),
        Some(evento) => es_evento(evento),
        None => false,
    }
}

async fn capturar_stream(
    salida: &Path,
    ventana: Duration,
    cliente: &BinanceClient,
) -> Resultado<()> {
    let url = format!("wss://{HOST_FEED_TESTNET_USDM}/market/stream?streams={STREAM_INDICE}");
    let (mut ws, _) = tokio::time::timeout(TOPE_STREAM, connect_async(url.as_str()))
        .await
        .map_err(|_| "Vencio el plazo de conexion del stream.")?
        .map_err(|_| "No se pudo conectar el stream indice Testnet.")?;

    let mut frames = Vec::new();
    let vence = tokio::time::Instant::now() + ventana;
    let resultado = tokio::time::timeout_at(vence, async {
        while tokio::time::Instant::now() < vence {
            match ws.next().await {
                Some(Ok(Message::Text(frame))) => {
                    filtrar_salida(&frame, &[])?;
                    let json = serde_json::from_str(&frame)
                        .map_err(|_| "El stream devolvio un frame de texto que no es JSON.")?;
                    if es_frame_indice(&json) {
                        frames.push(frame);
                    }
                }
                Some(Ok(Message::Ping(_))) => {
                    // Tungstenite encola el pong. Se vacia dentro del plazo de captura.
                    ws.flush().await.map_err(|_| "Fallo el pong del stream.")?;
                }
                Some(Ok(Message::Close(_))) | None => {
                    return Err("El stream cerro antes de completar la ventana.");
                }
                Some(Err(_)) => return Err("Fallo la lectura del stream."),
                Some(Ok(_)) => {}
            }
        }
        Ok(())
    })
    .await;
    drop(ws);

    if frames.is_empty() {
        return match resultado {
            Ok(Err(error)) => Err(error),
            Ok(Ok(())) | Err(_) => Err("Vencio la ventana sin frames assetIndexUpdate."),
        };
    }
    let cuerpo = format!("[\n{}\n]\n", frames.join(",\n"));
    guardar(salida, NOMBRE_STREAM, &cuerpo)?;
    writeln!(io::stdout().lock(), "Frames del indice: {}", frames.len())
        .map_err(|_| ERROR_CONSOLA)?;
    imprimir_hora(cliente.fetch_server_time().await.ok())?;
    match resultado {
        Ok(error) => error,
        Err(_) => Ok(()),
    }
}

const ERROR_CONSOLA: &str = "No se pudo escribir en la consola.";
const NO_DISPONIBLE: &str = "N/D";

struct ResumenCuenta<'a> {
    activos: usize,
    disponibles: Vec<&'a str>,
    margen_multiple: Option<bool>,
    saldo_disponible: Option<String>,
    saldo_margen_total: Option<String>,
}

fn nombre_seguro<'a>(valor: &'a Value, campo: &str) -> Resultado<&'a str> {
    valor
        .get(campo)
        .and_then(Value::as_str)
        .filter(|s| {
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
        .ok_or("La respuesta trae un nombre de activo o simbolo invalido.")
}

fn resumen_cuenta(json: &Value) -> Resultado<ResumenCuenta<'_>> {
    let activos = json
        .get("assets")
        .and_then(Value::as_array)
        .ok_or("Falta el arreglo assets en la cuenta.")?;
    let disponibles = activos
        .iter()
        .filter(|activo| activo.get("marginAvailable").and_then(Value::as_bool) == Some(true))
        .map(|activo| nombre_seguro(activo, "asset"))
        .collect::<Resultado<Vec<_>>>()?;
    Ok(ResumenCuenta {
        activos: activos.len(),
        disponibles,
        margen_multiple: json.get("multiAssetsMargin").and_then(Value::as_bool),
        saldo_disponible: importe_venue(json.get("availableBalance"))
            .ok()
            .map(|importe| importe.original),
        saldo_margen_total: importe_venue(json.get("totalMarginBalance"))
            .ok()
            .map(|importe| importe.original),
    })
}

fn imprimir_posiciones(filas: &[Value], consola: &mut impl Write) -> Resultado<()> {
    let mut abiertas = Vec::new();
    for fila in filas {
        let cantidad = importe_venue(fila.get("positionAmt"))
            .map_err(|_| "La respuesta trae una cantidad de posicion invalida.")?;
        let signo = cantidad.valor.signo();
        if signo == Ordering::Equal {
            continue;
        }
        let lado = match fila.get("positionSide").and_then(Value::as_str) {
            Some("LONG") => "LONG",
            Some("SHORT") => "SHORT",
            Some("BOTH") if signo == Ordering::Greater => "LONG",
            Some("BOTH") => "SHORT",
            _ => return Err("La respuesta trae un lado de posicion invalido."),
        };
        abiertas.push((nombre_seguro(fila, "symbol")?, lado, cantidad.original));
    }
    writeln!(consola, "Posiciones abiertas: {}", abiertas.len()).map_err(|_| ERROR_CONSOLA)?;
    for (simbolo, lado, cantidad) in abiertas {
        writeln!(consola, "{simbolo} {lado} {}", cantidad.trim()).map_err(|_| ERROR_CONSOLA)?;
    }
    Ok(())
}

fn resumir_rest(consulta: Consulta, json: &Value, consola: &mut impl Write) -> Resultado<()> {
    match consulta {
        Consulta::Cuenta => {
            let resumen = resumen_cuenta(json)?;
            let margen = match resumen.margen_multiple {
                Some(true) => "true",
                Some(false) => "false",
                None => NO_DISPONIBLE,
            };
            writeln!(
                consola,
                "Activos: {}. Con marginAvailable=true: {} [{}].",
                resumen.activos,
                resumen.disponibles.len(),
                resumen.disponibles.join(", ")
            )
            .map_err(|_| ERROR_CONSOLA)?;
            writeln!(
                consola,
                "multiAssetsMargin={margen} availableBalance={} totalMarginBalance={}",
                resumen
                    .saldo_disponible
                    .as_deref()
                    .map_or(NO_DISPONIBLE, str::trim),
                resumen
                    .saldo_margen_total
                    .as_deref()
                    .map_or(NO_DISPONIBLE, str::trim)
            )
            .map_err(|_| ERROR_CONSOLA)?;
            match json.get("positions").and_then(Value::as_array) {
                Some(filas) => imprimir_posiciones(filas, consola),
                None => writeln!(consola, "Posiciones abiertas: {NO_DISPONIBLE}")
                    .map_err(|_| ERROR_CONSOLA),
            }
        }
        Consulta::Posiciones => imprimir_posiciones(
            json.as_array().ok_or("Falta el arreglo de posiciones.")?,
            consola,
        ),
        Consulta::Ordenes => {
            let ordenes = json.as_array().ok_or("Falta el arreglo de ordenes.")?;
            writeln!(consola, "Ordenes abiertas: {}", ordenes.len()).map_err(|_| ERROR_CONSOLA)
        }
        Consulta::Indice => Ok(()),
    }
}

fn imprimir_hora(hora: Option<u64>) -> Resultado<()> {
    let mut consola = io::stdout().lock();
    match hora {
        Some(hora) => writeln!(consola, "serverTime_ms={hora}"),
        None => writeln!(consola, "serverTime_ms={NO_DISPONIBLE}"),
    }
    .map_err(|_| ERROR_CONSOLA)
}

// ===== Maniobra Testnet (pedido de Jhonatan del 9 dic 21:00; runbook r26 Paso 6 y fila A-CONF-8) =====
// Abre y cierra UNA posicion LONG pequena en Testnet, fuera del motor, y toma la pareja
// cuenta+indice de A-CONF-8 con la posicion abierta. Solo Testnet (validar_testnet en
// ejecutar), una sola vez por carpeta (reclamo atomico antes de cualquier orden), tope de
// nocional y ningun reintento a ciegas (ante respuesta ambigua consulta por clientOrderId).

const TOPE_NOCIONAL_USDT: f64 = 10.0;
const HOLGURA_PRECIO: f64 = 1.02;
const NOMBRE_RECLAMO: &str = "maniobra.reclamo";
const NOMBRE_RECLAMO_RECONEXION: &str = "reconexion.reclamo";
/// Recurso USER_STREAM de Binance (solo en la ruta; nunca se escribe en una salida).
const RUTA_STREAM_USUARIO: &str = "listenKey";
const RECV_WINDOW: &str = "recvWindow=5000";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModoPosicion {
    UnSentido,
    Cobertura,
}

impl ModoPosicion {
    fn nombre(self) -> &'static str {
        match self {
            Self::UnSentido => "one-way",
            Self::Cobertura => "hedge",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pierna {
    Apertura,
    Cierre,
}

#[derive(Debug, PartialEq)]
struct ReglasSimbolo {
    decimales: u32,
    paso: u64,
    minimo: u64,
    maximo: u64,
    nocional_minimo: f64,
}

fn simbolo_valido(simbolo: &str) -> bool {
    !simbolo.is_empty()
        && simbolo.len() <= 20
        && simbolo
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
}

fn nombre_hhmm(prefijo: &str, hora: DateTime<Utc>) -> String {
    format!("{prefijo}_{}.json", hora.format("%H%M"))
}

/// Decimales significativos de un paso como "0.1000" -> 1.
fn decimales_paso(paso: &str) -> Resultado<u32> {
    let fraccion = paso
        .trim()
        .split_once('.')
        .map_or("", |(_, f)| f)
        .trim_end_matches('0');
    if fraccion.len() > 12 {
        return Err("El paso de cantidad tiene demasiados decimales.");
    }
    Ok(fraccion.len() as u32)
}

/// Convierte un decimal de texto a unidades enteras con `decimales`; rechaza precision sobrante.
fn a_unidades(texto: &str, decimales: u32) -> Resultado<u64> {
    let texto = texto.trim();
    let (entera, fraccion) = texto.split_once('.').unwrap_or((texto, ""));
    if entera.is_empty() && fraccion.is_empty()
        || !entera.bytes().all(|b| b.is_ascii_digit())
        || !fraccion.bytes().all(|b| b.is_ascii_digit())
    {
        return Err("Cantidad decimal invalida.");
    }
    let sobrante = fraccion.get(decimales as usize..).unwrap_or("");
    if sobrante.bytes().any(|b| b != b'0') {
        return Err("La cantidad tiene mas precision que el paso.");
    }
    let mut digitos = String::from(if entera.is_empty() { "0" } else { entera });
    let usados = fraccion
        .get(..(decimales as usize).min(fraccion.len()))
        .unwrap_or("");
    digitos.push_str(usados);
    for _ in usados.len()..decimales as usize {
        digitos.push('0');
    }
    digitos
        .parse::<u64>()
        .map_err(|_| "Cantidad fuera de rango.")
}

fn de_unidades(unidades: u64, decimales: u32) -> String {
    if decimales == 0 {
        return unidades.to_string();
    }
    let escala = 10u64.pow(decimales);
    format!(
        "{}.{:0ancho$}",
        unidades / escala,
        unidades % escala,
        ancho = decimales as usize
    )
}

fn reglas_simbolo(info: &Value, simbolo: &str) -> Resultado<ReglasSimbolo> {
    let fila = info
        .get("symbols")
        .and_then(Value::as_array)
        .and_then(|filas| {
            filas
                .iter()
                .find(|f| f.get("symbol").and_then(Value::as_str) == Some(simbolo))
        })
        .ok_or("El simbolo no figura en exchangeInfo de Testnet.")?;
    if fila.get("status").and_then(Value::as_str) != Some("TRADING") {
        return Err("El simbolo no esta en TRADING en Testnet.");
    }
    let filtros = fila
        .get("filters")
        .and_then(Value::as_array)
        .ok_or("El simbolo no trae filtros.")?;
    let filtro = |tipo: &str| {
        filtros
            .iter()
            .find(|f| f.get("filterType").and_then(Value::as_str) == Some(tipo))
    };
    let lote = filtro("MARKET_LOT_SIZE")
        .or_else(|| filtro("LOT_SIZE"))
        .ok_or("El simbolo no trae LOT_SIZE.")?;
    let campo = |valor: &Value, nombre: &str| -> Resultado<String> {
        valor
            .get(nombre)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or("Falta un campo del filtro de cantidad.")
    };
    let paso_txt = campo(lote, "stepSize")?;
    let decimales = decimales_paso(&paso_txt)?;
    let paso = a_unidades(&paso_txt, decimales)?;
    if paso == 0 {
        return Err("El paso de cantidad es cero.");
    }
    let nocional_minimo = filtro("MIN_NOTIONAL")
        .and_then(|f| f.get("notional").or_else(|| f.get("minNotional")))
        .and_then(Value::as_str)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("El simbolo no trae MIN_NOTIONAL.")?;
    Ok(ReglasSimbolo {
        decimales,
        paso,
        minimo: a_unidades(&campo(lote, "minQty")?, decimales)?,
        maximo: a_unidades(&campo(lote, "maxQty")?, decimales)?,
        nocional_minimo,
    })
}

fn precio_ticker(ticker: &Value) -> Resultado<f64> {
    ticker
        .get("price")
        .and_then(Value::as_str)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|p| p.is_finite() && *p > 0.0)
        .ok_or("El precio del simbolo no es valido.")
}

/// Cantidad multiplo del paso, >= minQty, con nocional entre MIN_NOTIONAL y el tope
/// (con holgura por movimiento de precio). Devuelve unidades enteras.
fn cantidad_orden(reglas: &ReglasSimbolo, precio: f64, nocional: f64) -> Resultado<u64> {
    if !(nocional.is_finite() && nocional > 0.0 && nocional <= TOPE_NOCIONAL_USDT) {
        return Err("El nocional pedido debe estar entre 0 y el tope de 10 USDT.");
    }
    if nocional < reglas.nocional_minimo {
        return Err("El nocional pedido es menor que MIN_NOTIONAL del simbolo.");
    }
    let escala = 10f64.powi(reglas.decimales as i32);
    let valor_paso = reglas.paso as f64 / escala * precio;
    // Epsilon contra el error de coma flotante (7 / 0.2 = 34.999...).
    let mut cantidad = ((nocional / valor_paso + 1e-9).floor() as u64).saturating_mul(reglas.paso);
    if cantidad < reglas.minimo {
        cantidad = reglas.minimo.div_ceil(reglas.paso) * reglas.paso;
    }
    let nocional_de = |c: u64| c as f64 / escala * precio;
    if nocional_de(cantidad) < reglas.nocional_minimo {
        cantidad += reglas.paso;
    }
    if cantidad == 0 || cantidad > reglas.maximo {
        return Err("La cantidad calculada queda fuera de los limites del simbolo.");
    }
    if nocional_de(cantidad) < reglas.nocional_minimo
        || nocional_de(cantidad) * HOLGURA_PRECIO > TOPE_NOCIONAL_USDT
    {
        return Err("No hay cantidad que cumpla MIN_NOTIONAL dentro del tope de 10 USDT.");
    }
    Ok(cantidad)
}

fn modo_posicion(cuerpo: &str) -> Resultado<ModoPosicion> {
    let json: Value =
        serde_json::from_str(cuerpo).map_err(|_| "El modo de posicion no es JSON valido.")?;
    match json.get("dualSidePosition").and_then(Value::as_bool) {
        Some(true) => Ok(ModoPosicion::Cobertura),
        Some(false) => Ok(ModoPosicion::UnSentido),
        None => Err("El modo de posicion falta o es invalido: no se envia ninguna orden."),
    }
}

/// Parametros de cada pierna (N1 de junie, 21:55): apertura one-way sin positionSide ni
/// reduceOnly; apertura hedge con positionSide=LONG; cierre one-way con reduceOnly=true;
/// cierre hedge con positionSide=LONG y sin reduceOnly.
fn parametros(
    pierna: Pierna,
    modo: ModoPosicion,
    simbolo: &str,
    cantidad: &str,
    id: &str,
) -> String {
    let lado = match pierna {
        Pierna::Apertura => "BUY",
        Pierna::Cierre => "SELL",
    };
    let extra = match (pierna, modo) {
        (_, ModoPosicion::Cobertura) => "&positionSide=LONG",
        (Pierna::Apertura, ModoPosicion::UnSentido) => "",
        (Pierna::Cierre, ModoPosicion::UnSentido) => "&reduceOnly=true",
    };
    format!(
        "symbol={simbolo}&side={lado}&type=MARKET&quantity={cantidad}{extra}&newClientOrderId={id}&newOrderRespType=RESULT"
    )
}

/// Registro de la solicitud por lista permitida: nunca la URL firmada, la firma, la hora
/// firmada, la llave ni el secreto.
fn registro_solicitud(params: &str) -> Value {
    const PERMITIDOS: &[&str] = &[
        "symbol",
        "side",
        "type",
        "quantity",
        "positionSide",
        "reduceOnly",
        "newClientOrderId",
        "newOrderRespType",
    ];
    let mapa: serde_json::Map<String, Value> = url::form_urlencoded::parse(params.as_bytes())
        .filter(|(clave, _)| PERMITIDOS.contains(&clave.as_ref()))
        .map(|(clave, valor)| (clave.into_owned(), Value::String(valor.into_owned())))
        .collect();
    Value::Object(mapa)
}

/// Cantidad LONG abierta en el simbolo segun positionRisk, en unidades del paso.
fn largo_observado(cuerpo: &str, modo: ModoPosicion, decimales: u32) -> Resultado<(u64, bool)> {
    let filas: Value =
        serde_json::from_str(cuerpo).map_err(|_| "positionRisk no es JSON valido.")?;
    let filas = filas.as_array().ok_or("positionRisk no es un arreglo.")?;
    let mut largo = 0u64;
    let mut otra = false;
    for fila in filas {
        let texto = fila
            .get("positionAmt")
            .and_then(Value::as_str)
            .ok_or("positionRisk sin positionAmt.")?
            .trim();
        let (negativa, absoluto) = match texto.strip_prefix('-') {
            Some(resto) => (true, resto),
            None => (false, texto),
        };
        let cantidad = a_unidades(absoluto, decimales)?;
        if cantidad == 0 {
            continue;
        }
        let lado = fila.get("positionSide").and_then(Value::as_str);
        match (modo, lado, negativa) {
            (ModoPosicion::Cobertura, Some("LONG"), false) => largo += cantidad,
            (ModoPosicion::UnSentido, Some("BOTH"), false) => largo += cantidad,
            _ => otra = true,
        }
    }
    Ok((largo, otra))
}

fn reclamar_salida(salida: &Path, nombre_reclamo: &str) -> Resultado<()> {
    let ocupada = fs::read_dir(salida)
        .map_err(|_| "No se pudo leer la carpeta de salida.")?
        .filter_map(Result::ok)
        .any(|entrada| match entrada.file_name().to_str() {
            Some(nombre) => {
                nombre == NOMBRE_RECLAMO
                    || nombre == NOMBRE_RECLAMO_RECONEXION
                    || nombre.starts_with("aconf")
                    || nombre.starts_with("reconexion")
            }
            None => true,
        });
    if ocupada {
        return Err(
            "La carpeta de salida ya tiene una maniobra o capturas: use una carpeta nueva.",
        );
    }
    let mut reclamo = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(salida.join(nombre_reclamo))
        .map_err(|_| "Otra ejecucion ya reclamo esta carpeta: no se envia ninguna orden.")?;
    writeln!(
        reclamo,
        "pid={} utc={}",
        std::process::id(),
        Utc::now().to_rfc3339()
    )
    .map_err(|_| "No se pudo escribir el reclamo de la carpeta.")?;
    reclamo
        .sync_all()
        .map_err(|_| "No se pudo asegurar el reclamo de la carpeta.")
}

fn escribir_nuevo(ruta: &Path, bytes: &[u8]) -> Resultado<()> {
    let mut archivo = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(ruta)
        .map_err(|_| "No se pudo crear un archivo temporal de la maniobra.")?;
    archivo
        .write_all(bytes)
        .and_then(|()| archivo.sync_all())
        .map_err(|_| "Escritura incompleta de un archivo de la maniobra.")
}

/// Escritura segura: JSON y SHA256 se escriben completos en temporales y luego se
/// renombran; nunca queda un JSON final a medias. El SHA256 usa el mismo sufijo que
/// guardar() (x.json -> x.sha256).
fn escribir_seguro(salida: &Path, nombre_json: &str, cuerpo: &str) -> Resultado<()> {
    let ruta = salida.join(nombre_json);
    let ruta_sha = ruta.with_extension("sha256");
    for destino in [&ruta, &ruta_sha] {
        if destino
            .try_exists()
            .map_err(|_| "No se pudo comprobar un archivo de la maniobra.")?
        {
            return Err("Ya existe un archivo con ese nombre de la maniobra.");
        }
    }
    let temporal = salida.join(format!("{nombre_json}.tmp"));
    let temporal_sha = salida.join(format!("{nombre_json}.sha256.tmp"));
    escribir_nuevo(&temporal, cuerpo.as_bytes())?;
    escribir_nuevo(
        &temporal_sha,
        format!("{:x}\n", Sha256::digest(cuerpo.as_bytes())).as_bytes(),
    )?;
    fs::rename(&temporal, &ruta).map_err(|_| "No se pudo publicar el JSON de la maniobra.")?;
    fs::rename(&temporal_sha, &ruta_sha)
        .map_err(|_| "JSON publicado. No se pudo publicar su SHA256.")?;
    writeln!(io::stdout().lock(), "Guardado: {nombre_json} y su SHA256.").map_err(|_| ERROR_CONSOLA)
}

fn firmar(consulta: &str, secreto: &str) -> Resultado<String> {
    let mut firma = [0; 64];
    sign_payload_to_buffer(consulta, secreto, &mut firma);
    std::str::from_utf8(&firma)
        .map(str::to_owned)
        .map_err(|_| "Firma local invalida.")
}

enum Respuesta {
    Exito(String),
    Rechazo(String),
    Ambigua,
}

/// Peticion firmada propia (GET o POST), fuera del motor. Nunca registra la URL ni el cuerpo
/// firmado. Toda respuesta pasa por filtrar_salida con llave, secreto y firma como privados.
async fn peticion_firmada(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    post: bool,
    ruta: &str,
    params: &str,
) -> Resultado<Respuesta> {
    let hora = cliente
        .fetch_server_time()
        .await
        .map_err(|_| "No se pudo leer la hora del servidor para firmar.")?;
    let consulta = if params.is_empty() {
        format!("{RECV_WINDOW}&timestamp={hora}")
    } else {
        format!("{params}&{RECV_WINDOW}&timestamp={hora}")
    };
    let firma = firmar(&consulta, &credenciales.secreto)?;
    let firmado = format!("{consulta}&signature={firma}");
    let url = format!("{}{ruta}", cliente.get_base_url());
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(PERIODO_SINCRONIZACION)
        .build()
        .map_err(|_| "No se pudo construir el cliente HTTP de la maniobra.")?;
    let peticion = if post {
        http.post(&url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .body(firmado)
    } else {
        http.get(format!("{url}?{firmado}"))
    };
    let envio = peticion
        .header("X-MBX-APIKEY", credenciales.llave.as_str())
        .send()
        .await;
    let respuesta = match envio {
        Ok(respuesta) => respuesta,
        Err(_) => return Ok(Respuesta::Ambigua),
    };
    let estado = respuesta.status();
    let cuerpo = match respuesta.text().await {
        Ok(cuerpo) => cuerpo,
        Err(_) => return Ok(Respuesta::Ambigua),
    };
    filtrar_salida(
        &cuerpo,
        &[
            credenciales.llave.as_str(),
            credenciales.secreto.as_str(),
            firma.as_str(),
        ],
    )?;
    if estado.is_success() {
        return Ok(Respuesta::Exito(cuerpo));
    }
    let codigo = serde_json::from_str::<Value>(&cuerpo)
        .ok()
        .and_then(|json| json.get("code").and_then(Value::as_i64));
    if estado.is_server_error()
        || estado.as_u16() == 408
        || matches!(codigo, Some(-1000 | -1006 | -1007))
    {
        return Ok(Respuesta::Ambigua);
    }
    Ok(Respuesta::Rechazo(cuerpo))
}

async fn lectura_firmada(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    ruta: &str,
    params: &str,
) -> Resultado<String> {
    match peticion_firmada(cliente, credenciales, false, ruta, params).await? {
        Respuesta::Exito(cuerpo) => Ok(cuerpo),
        Respuesta::Rechazo(_) | Respuesta::Ambigua => {
            Err("Fallo una lectura firmada de la maniobra.")
        }
    }
}

/// Resultado firme de una pierna: aceptada (la orden existe) o rechazada (no existe).
enum Envio {
    Aceptada(String),
    Rechazada(String),
}

/// Envia una pierna y, si la respuesta es ambigua, consulta UNA vez por su clientOrderId.
/// Err: sin resolver (nunca se repite la orden).
async fn enviar_pierna(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    simbolo: &str,
    params: &str,
    id: &str,
) -> Resultado<Envio> {
    match peticion_firmada(cliente, credenciales, true, "/fapi/v1/order", params).await? {
        Respuesta::Exito(cuerpo) => Ok(Envio::Aceptada(cuerpo)),
        Respuesta::Rechazo(cuerpo) => {
            let _ = writeln!(io::stderr().lock(), "Orden rechazada por Binance: {cuerpo}");
            Ok(Envio::Rechazada(cuerpo))
        }
        Respuesta::Ambigua => {
            let consulta = format!("symbol={simbolo}&origClientOrderId={id}");
            match peticion_firmada(cliente, credenciales, false, "/fapi/v1/order", &consulta)
                .await?
            {
                Respuesta::Exito(cuerpo) => Ok(Envio::Aceptada(cuerpo)),
                Respuesta::Rechazo(cuerpo) if codigo_binance(&cuerpo) == Some(-2013) => {
                    Ok(Envio::Rechazada(cuerpo))
                }
                _ => Err(
                    "Respuesta AMBIGUA sin resolver: revise la cuenta Testnet antes de repetir.",
                ),
            }
        }
    }
}

fn codigo_binance(cuerpo: &str) -> Option<i64> {
    serde_json::from_str::<Value>(cuerpo)
        .ok()
        .and_then(|json| json.get("code").and_then(Value::as_i64))
}

fn ejecutada(cuerpo: &str, decimales: u32) -> Resultado<u64> {
    let json: Value =
        serde_json::from_str(cuerpo).map_err(|_| "La respuesta de la orden no es JSON valido.")?;
    let texto = json
        .get("executedQty")
        .and_then(Value::as_str)
        .ok_or("La respuesta de la orden no trae executedQty.")?;
    a_unidades(texto, decimales)
}

/// updateTime (ms del servidor) de la respuesta de una orden, si viene.
fn hora_orden(cuerpo: &str) -> Option<u64> {
    serde_json::from_str::<Value>(cuerpo)
        .ok()
        .and_then(|json| json.get("updateTime").and_then(Value::as_u64))
}

/// Respuesta publica (exchangeInfo, precio, indice): tambien pasa por filtrar_salida.
async fn publica(url: &str) -> Resultado<String> {
    let texto = get_indice(url).await?;
    filtrar_salida(&texto, &[])?;
    Ok(texto)
}

/// Pareja A-CONF-8 guardada: horas del servidor y cuerpo de la cuenta para validarla.
struct ParejaAconf8 {
    t_cuenta: u64,
    t_indice: u64,
    cuenta: String,
}

/// Pareja A-CONF-8: cuenta firmada e indice publico contiguos, cada uno con su serverTime_ms
/// DENTRO del JSON guardado.
async fn capturar_pareja(
    salida: &Path,
    cliente: &BinanceClient,
    credenciales: &Credenciales,
) -> Resultado<ParejaAconf8> {
    let hora = Utc::now().format("%H%M%S").to_string();
    let t_cuenta = cliente
        .fetch_server_time()
        .await
        .map_err(|_| "No se pudo leer serverTime para la cuenta.")?;
    let cuenta = lectura_firmada(cliente, credenciales, Consulta::Cuenta.ruta(), "").await?;
    let t_indice = cliente
        .fetch_server_time()
        .await
        .map_err(|_| "No se pudo leer serverTime para el indice.")?;
    let indice = publica(&format!(
        "{}{}",
        cliente.get_base_url(),
        Consulta::Indice.ruta()
    ))
    .await?;
    for (nombre, t, cuerpo) in [
        ("aconf8_cuenta", t_cuenta, &cuenta),
        ("aconf8_indice", t_indice, &indice),
    ] {
        let _: Value =
            serde_json::from_str(cuerpo).map_err(|_| "Captura A-CONF-8 sin JSON valido.")?;
        let envuelto = format!("{{\"serverTime_ms\":{t},\"respuesta\":{cuerpo}}}");
        escribir_seguro(salida, &format!("{nombre}_{hora}.json"), &envuelto)?;
    }
    Ok(ParejaAconf8 {
        t_cuenta,
        t_indice,
        cuenta,
    })
}

/// Fila A-CONF-8 (runbook r26:680): en la cuenta capturada multiAssetsMargin=true y
/// positionAmt != 0 del simbolo; ambas horas dentro de la ventana apertura-cierre.
/// La contiguidad no tiene tolerancia firmada: solo se registra la diferencia en ms.
fn validar_aconf8(
    pareja: &ParejaAconf8,
    simbolo: &str,
    apertura_ms: Option<u64>,
    cierre_ms: Option<u64>,
) -> (Value, Vec<&'static str>) {
    let mut fallos = Vec::new();
    let cuenta: Value = serde_json::from_str(&pareja.cuenta).unwrap_or(Value::Null);
    let multi = cuenta.get("multiAssetsMargin").and_then(Value::as_bool);
    if multi != Some(true) {
        fallos.push("A-CONF-8: la cuenta capturada no muestra multiAssetsMargin=true.");
    }
    let abierta = cuenta
        .get("positions")
        .and_then(Value::as_array)
        .is_some_and(|filas| {
            filas.iter().any(|f| {
                f.get("symbol").and_then(Value::as_str) == Some(simbolo)
                    && f.get("positionAmt")
                        .and_then(Value::as_str)
                        .and_then(|s| s.trim().parse::<f64>().ok())
                        .is_some_and(|v| v != 0.0)
            })
        });
    if !abierta {
        fallos.push("A-CONF-8: la cuenta capturada no muestra positionAmt != 0 en el simbolo.");
    }
    let primera = pareja.t_cuenta.min(pareja.t_indice);
    let ultima = pareja.t_cuenta.max(pareja.t_indice);
    let en_ventana = match (apertura_ms, cierre_ms) {
        (Some(a), Some(c)) => a <= primera && ultima <= c,
        _ => false,
    };
    if !en_ventana {
        fallos.push(
            "A-CONF-8: no se pudo acreditar que ambas lecturas caen entre apertura y cierre.",
        );
    }
    let resumen = serde_json::json!({
        "serverTime_cuenta_ms": pareja.t_cuenta,
        "serverTime_indice_ms": pareja.t_indice,
        "diferencia_ms": ultima - primera,
        "apertura_updateTime_ms": apertura_ms,
        "cierre_updateTime_ms": cierre_ms,
        "multiAssetsMargin": multi,
        "posicion_abierta_en_captura": abierta,
        "en_ventana_apertura_cierre": en_ventana,
    });
    (resumen, fallos)
}

/// LONG y otra posicion del simbolo; ante fallo de lectura, UNA lectura de recuperacion.
async fn largo_actual(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    riesgo: &str,
    modo: ModoPosicion,
    decimales: u32,
    fallos: &mut Vec<&'static str>,
) -> Resultado<(u64, bool)> {
    let leer = || async {
        lectura_firmada(cliente, credenciales, "/fapi/v2/positionRisk", riesgo)
            .await
            .and_then(|cuerpo| largo_observado(&cuerpo, modo, decimales))
    };
    match leer().await {
        Ok(valor) => Ok(valor),
        Err(error) => {
            fallos.push(error);
            leer().await
        }
    }
}

/// Cerrada solo con LONG cero y SIN otra posicion abierta en el simbolo.
fn posicion_cerrada(lectura: &Resultado<(u64, bool)>) -> bool {
    matches!(lectura, Ok((0, false)))
}

/// Cantidad del cierre. Con lo ejecutado y lo observado: el minimo de ambos y de lo pedido.
/// Sin lectura de posicion (tras la recuperacion): lo ejecutado acotado a lo pedido; el cierre
/// es reduce-only (one-way reduceOnly=true; hedge positionSide=LONG) y no puede abrir ni
/// invertir posicion (decision del Consejo 10 dic 00:25 sobre el C2 de junie). Sin ejecucion
/// propia confirmada (executedQty > 0): cero, aunque se observe un LONG, porque podria no ser
/// de la maniobra (N1 de junie sobre la r2, 10 dic 00:35). Nunca una cantidad ciega.
fn cantidad_cierre(hecha: Option<u64>, observada: &Resultado<(u64, bool)>, pedida: u64) -> u64 {
    match (hecha, observada) {
        (Some(h), Ok((largo, _))) => h.min(*largo).min(pedida),
        (Some(h), Err(_)) => h.min(pedida),
        (None, Ok(_)) => 0,
        (None, Err(_)) => 0,
    }
}

fn guardar_registro(
    salida: &Path,
    sello: DateTime<Utc>,
    registro: &Value,
    credenciales: &Credenciales,
) -> Resultado<()> {
    let texto = serde_json::to_string_pretty(registro)
        .map_err(|_| "No se pudo componer el registro de la maniobra.")?;
    filtrar_salida(
        &texto,
        &[credenciales.llave.as_str(), credenciales.secreto.as_str()],
    )?;
    escribir_seguro(
        salida,
        &nombre_hhmm("aconf6_order_multimargin", sello),
        &texto,
    )
}

fn json_o_nulo(cuerpo: Option<&str>) -> Value {
    cuerpo
        .and_then(|c| serde_json::from_str::<Value>(c).ok())
        .unwrap_or(Value::Null)
}

async fn maniobra(
    simbolo: &str,
    nocional: f64,
    salida: &Path,
    cliente: &BinanceClient,
    credenciales: &Credenciales,
) -> Resultado<()> {
    reclamar_salida(salida, NOMBRE_RECLAMO)?;
    let base = cliente.get_base_url().to_owned();
    let info: Value =
        serde_json::from_str(&publica(&format!("{base}/fapi/v1/exchangeInfo")).await?)
            .map_err(|_| "exchangeInfo no es JSON valido.")?;
    let reglas = reglas_simbolo(&info, simbolo)?;
    let ticker: Value = serde_json::from_str(
        &publica(&format!("{base}/fapi/v1/ticker/price?symbol={simbolo}")).await?,
    )
    .map_err(|_| "El precio no es JSON valido.")?;
    let precio = precio_ticker(&ticker)?;
    let cantidad_u = cantidad_orden(&reglas, precio, nocional)?;
    let cantidad = de_unidades(cantidad_u, reglas.decimales);
    let modo = modo_posicion(
        &lectura_firmada(cliente, credenciales, "/fapi/v1/positionSide/dual", "").await?,
    )?;
    let riesgo = format!("symbol={simbolo}");
    let (previa, otra) = largo_observado(
        &lectura_firmada(cliente, credenciales, "/fapi/v2/positionRisk", &riesgo).await?,
        modo,
        reglas.decimales,
    )?;
    if previa != 0 || otra {
        return Err("Ya hay posicion en ese simbolo (quiza del bot): elija otro simbolo.");
    }

    let sello = Utc::now();
    let id_apertura = format!("tg_maniobra_{}_a", sello.format("%H%M%S"));
    let id_cierre = format!("tg_maniobra_{}_c", sello.format("%H%M%S"));
    let params_apertura = parametros(Pierna::Apertura, modo, simbolo, &cantidad, &id_apertura);
    let utc_apertura = Utc::now().to_rfc3339();
    let apertura = enviar_pierna(
        cliente,
        credenciales,
        simbolo,
        &params_apertura,
        &id_apertura,
    )
    .await;
    let base_registro = serde_json::json!({
        "maniobra": "apertura y cierre LONG Testnet (runbook r26 Paso 6; fuera del motor)",
        "pid": std::process::id(),
        "simbolo": simbolo,
        "modo": modo.nombre(),
        "cantidad_pedida": cantidad,
        "precio_referencia": precio,
        "tope_nocional_usdt": TOPE_NOCIONAL_USDT,
        "posicion_previa": de_unidades(previa, reglas.decimales),
    });

    // Desde aqui, si la apertura pudo ejecutarse, el cierre se intenta pase lo que pase.
    let mut fallos: Vec<&'static str> = Vec::new();
    let respuesta_apertura = match apertura {
        Ok(Envio::Aceptada(cuerpo)) => Some(cuerpo),
        Ok(Envio::Rechazada(cuerpo)) => {
            // C6 de junie: el rechazo firme tambien deja registro antes de volver.
            let mut registro = base_registro;
            registro["apertura"] = serde_json::json!({
                "utc": utc_apertura,
                "solicitud": registro_solicitud(&params_apertura),
                "respuesta": json_o_nulo(Some(cuerpo.as_str())),
                "resultado": "RECHAZADA",
            });
            registro["cierre"] = Value::Null;
            registro["posicion_final_cerrada"] = Value::Null;
            registro["fallos"] = serde_json::json!(["Apertura rechazada o inexistente."]);
            guardar_registro(salida, sello, &registro, credenciales)?;
            return Err(
                "Apertura rechazada o inexistente: no hay posicion que cerrar (registro guardado).",
            );
        }
        Err(error) => {
            fallos.push(error);
            None
        }
    };
    let hecha = match respuesta_apertura
        .as_deref()
        .map(|c| ejecutada(c, reglas.decimales))
    {
        Some(Ok(h)) if h > 0 => Some(h),
        Some(Ok(_)) => {
            fallos.push("La apertura no reporto ejecucion (executedQty = 0).");
            None
        }
        Some(Err(error)) => {
            fallos.push(error);
            None
        }
        None => None,
    };
    let pareja = match capturar_pareja(salida, cliente, credenciales).await {
        Ok(pareja) => Some(pareja),
        Err(error) => {
            fallos.push(error);
            None
        }
    };
    let observada = largo_actual(
        cliente,
        credenciales,
        &riesgo,
        modo,
        reglas.decimales,
        &mut fallos,
    )
    .await;
    if let Err(error) = &observada {
        fallos.push(*error);
    }
    let a_cerrar = cantidad_cierre(hecha, &observada, cantidad_u);

    let mut respuesta_cierre = None;
    let mut resultado_cierre = "NO ENVIADO";
    let mut utc_cierre = String::new();
    let params_cierre = parametros(
        Pierna::Cierre,
        modo,
        simbolo,
        &de_unidades(a_cerrar, reglas.decimales),
        &id_cierre,
    );
    let mut cierre_hecho = 0u64;
    if a_cerrar > 0 {
        utc_cierre = Utc::now().to_rfc3339();
        match enviar_pierna(cliente, credenciales, simbolo, &params_cierre, &id_cierre).await {
            Ok(Envio::Aceptada(cuerpo)) => {
                resultado_cierre = "ACEPTADA";
                match ejecutada(&cuerpo, reglas.decimales) {
                    Ok(h) if h > 0 => cierre_hecho = h,
                    Ok(_) => fallos.push("El cierre no reporto ejecucion (executedQty = 0)."),
                    Err(error) => fallos.push(error),
                }
                respuesta_cierre = Some(cuerpo);
            }
            Ok(Envio::Rechazada(cuerpo)) => {
                resultado_cierre = "RECHAZADA";
                fallos.push("Cierre rechazado: la posicion sigue abierta.");
                respuesta_cierre = Some(cuerpo);
            }
            Err(error) => {
                resultado_cierre = "AMBIGUA";
                fallos.push(error);
            }
        }
    } else {
        fallos.push("Sin cantidad de cierre confirmada: no se envio una orden ciega.");
    }
    let final_largo = largo_actual(
        cliente,
        credenciales,
        &riesgo,
        modo,
        reglas.decimales,
        &mut fallos,
    )
    .await;
    let cerrada = posicion_cerrada(&final_largo);
    if matches!(final_largo, Ok((_, true))) {
        fallos.push("Queda otra posicion abierta en el simbolo.");
    }
    let ciclo_completo = hecha.is_some() && cierre_hecho > 0 && cerrada;

    let aconf8 = match &pareja {
        Some(pareja) => {
            let apertura_ms = respuesta_apertura.as_deref().and_then(hora_orden);
            let cierre_ms = respuesta_cierre.as_deref().and_then(hora_orden);
            let (resumen, mut fallos_aconf8) =
                validar_aconf8(pareja, simbolo, apertura_ms, cierre_ms);
            fallos.append(&mut fallos_aconf8);
            resumen
        }
        None => Value::Null,
    };
    let solicitud_cierre = if a_cerrar > 0 {
        registro_solicitud(&params_cierre)
    } else {
        Value::Null
    };
    let mut registro = base_registro;
    registro["apertura"] = serde_json::json!({
        "utc": utc_apertura,
        "solicitud": registro_solicitud(&params_apertura),
        "respuesta": json_o_nulo(respuesta_apertura.as_deref()),
        "resultado": if hecha.is_some() { "EJECUTADA" } else { "SIN EJECUCION CONFIRMADA" },
    });
    registro["cierre"] = serde_json::json!({
        "utc": utc_cierre,
        "solicitud": solicitud_cierre,
        "respuesta": json_o_nulo(respuesta_cierre.as_deref()),
        "resultado": resultado_cierre,
    });
    registro["aconf8"] = aconf8;
    registro["posicion_final_cerrada"] = Value::Bool(cerrada);
    registro["ciclo_completo"] = Value::Bool(ciclo_completo);
    registro["fallos"] = serde_json::json!(fallos);
    guardar_registro(salida, sello, &registro, credenciales)?;
    if !cerrada {
        return Err("ATENCION: la posicion de la maniobra NO quedo cerrada. Cierrela a mano en Testnet y avise al Consejo.");
    }
    if !ciclo_completo {
        return Err(
            "La maniobra no completo apertura y cierre con ejecucion real: ver el registro.",
        );
    }
    if !fallos.is_empty() {
        return Err("Maniobra cerrada con fallos de captura o validacion: ver el campo fallos del registro.");
    }
    Ok(())
}

/// Reconexion controlada del stream privado (autorizacion r18 campo 25; runbook r26:249,
/// 592 y 633): cierra el stream de usuario de la MISMA cuenta Testnet con el metodo DELETE
/// de USER_STREAM (solo cabecera de la llave, sin firma). El bot lo detecta y reconecta solo
/// (user_data_stream.rs de main 24889101, bucle de start()). Una sola peticion, sin reintento.
/// Va DESPUES del cierre de la maniobra (r26:249).
async fn reconexion(
    salida: &Path,
    cliente: &BinanceClient,
    credenciales: &Credenciales,
) -> Resultado<()> {
    reclamar_salida(salida, NOMBRE_RECLAMO_RECONEXION)?;
    let t_antes = cliente
        .fetch_server_time()
        .await
        .map_err(|_| "No se pudo leer serverTime antes de la reconexion.")?;
    let sello = Utc::now();
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(PERIODO_SINCRONIZACION)
        .build()
        .map_err(|_| "No se pudo construir el cliente HTTP de la reconexion.")?;
    let envio = http
        .delete(format!(
            "{}/fapi/v1/{}",
            cliente.get_base_url(),
            RUTA_STREAM_USUARIO
        ))
        .header("X-MBX-APIKEY", credenciales.llave.as_str())
        .send()
        .await;
    let (estado, cuerpo) = match envio {
        Ok(respuesta) => {
            let estado = respuesta.status().as_u16();
            (Some(estado), respuesta.text().await.ok())
        }
        Err(_) => (None, None),
    };
    let privados = [credenciales.llave.as_str(), credenciales.secreto.as_str()];
    if let Some(cuerpo) = &cuerpo {
        filtrar_salida(cuerpo, &privados)?;
    }
    let exito = cuerpo.is_some() && estado.is_some_and(|e| (200..300).contains(&e));
    let registro = serde_json::json!({
        "accion": "cierre del stream privado de usuario de la cuenta Testnet (USER_STREAM, metodo DELETE); el bot debe reconectar solo",
        "pid": std::process::id(),
        "utc_envio": sello.to_rfc3339(),
        "serverTime_ms_antes": t_antes,
        "estado_http": estado,
        "respuesta": json_o_nulo(cuerpo.as_deref()),
        "resultado": if exito { "ENVIADO" } else { "SIN CONFIRMAR" },
    });
    let texto = serde_json::to_string_pretty(&registro)
        .map_err(|_| "No se pudo componer el registro de la reconexion.")?;
    filtrar_salida(&texto, &privados)?;
    escribir_seguro(
        salida,
        &nombre_hhmm("reconexion_stream_privado", sello),
        &texto,
    )?;
    if !exito {
        return Err("El cierre del stream privado no se confirmo: no repetir sin revisar el registro y avisar al Consejo.");
    }
    Ok(())
}

async fn ejecutar() -> Resultado<()> {
    let (comando, salida) = argumentos()?;
    let dotenv = mapa_dotenv();
    let entorno = |nombre: &str| valor_entorno(nombre, &dotenv);
    let use_testnet = entorno("USE_TESTNET");
    validar_testnet(use_testnet.as_deref(), BINANCE_TESTNET_URL)?;

    let credenciales = match comando {
        Comando::Rest(Consulta::Indice) | Comando::StreamIndice(_) => None,
        _ => Some(leer_credenciales(&entorno)?),
    };
    let llave = credenciales
        .as_ref()
        .map_or_else(String::new, |par| par.llave.clone());
    let cliente = BinanceClient::try_with_timeout(llave, true, PERIODO_SINCRONIZACION)
        .map_err(|_| "No se pudo construir el cliente HTTP Testnet.")?;
    validar_testnet(use_testnet.as_deref(), cliente.get_base_url())?;
    fs::create_dir_all(&salida).map_err(|_| "No se pudo crear la carpeta de salida.")?;

    match comando {
        Comando::Rest(consulta) => {
            capturar_rest(consulta, &salida, &cliente, credenciales.as_ref()).await
        }
        Comando::StreamIndice(duracion) => capturar_stream(&salida, duracion, &cliente).await,
        Comando::Todo => {
            let mut hubo_error = false;
            for &consulta in CONSULTAS_TODO {
                if let Err(error) =
                    capturar_rest(consulta, &salida, &cliente, credenciales.as_ref()).await
                {
                    let _ = writeln!(io::stderr().lock(), "{}: {error}", consulta.nombre());
                    hubo_error = true;
                }
            }
            if hubo_error {
                return Err("Al menos una lectura de todo quedo incompleta.");
            }
            Ok(())
        }
        Comando::Maniobra { simbolo, nocional } => {
            let credenciales = credenciales
                .as_ref()
                .ok_or("Faltan credenciales Testnet.")?;
            maniobra(&simbolo, nocional, &salida, &cliente, credenciales).await
        }
        Comando::Reconexion => {
            let credenciales = credenciales
                .as_ref()
                .ok_or("Faltan credenciales Testnet.")?;
            reconexion(&salida, &cliente, credenciales).await
        }
    }
}

fn main() -> ExitCode {
    let resultado = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| "No se pudo iniciar el runtime de captura.")
        .and_then(|runtime| runtime.block_on(ejecutar()));
    match resultado {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr().lock(), "{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use execution_engine::client::BINANCE_BASE_URL;
    use serde_json::json;

    #[test]
    fn guarda_rechaza_url_de_produccion() {
        assert!(validar_testnet(Some("true"), BINANCE_BASE_URL).is_err());
        assert!(validar_testnet(Some("true"), BINANCE_TESTNET_URL).is_ok());
    }

    #[test]
    fn guarda_exige_true_literal() {
        for valor in [None, Some("false"), Some("TRUE"), Some(" true ")] {
            assert!(validar_testnet(valor, BINANCE_TESTNET_URL).is_err());
        }
    }

    #[test]
    fn filtro_suprime_datos_reservados_y_conserva_json_limpio() {
        for texto in [
            "signature=ficticia",
            r#"{"exterior":{"timestamp":123}}"#,
            r#"[{"APIKey":"ficticia"}]"#,
            r#"{"firma":"https://ejemplo.invalid/?%73ignature=ficticia"}"#,
            r#"{"nota":"\u0073ignature=ficticia","nota":"otra"}"#,
        ] {
            assert!(filtrar_salida(texto, &[]).is_err());
        }
        assert!(
            filtrar_salida(r#"{"eco":"credencial_ficticia"}"#, &["credencial_ficticia"]).is_err()
        );
        let limpio = " {\n  \"serverTime\":7, \"assets\":[]\n} ";
        assert_eq!(filtrar_salida(limpio, &[]), Ok(limpio));
    }

    #[test]
    fn stream_solo_cuenta_eventos_de_indice() {
        let evento = json!({"e": "assetIndexUpdate", "E": 7});
        let combinado = json!({"stream": STREAM_INDICE, "data": [evento.clone()]});
        assert!(es_frame_indice(&combinado));
        assert!(es_frame_indice(&evento));
        assert!(!es_frame_indice(&json!({"result": null})));
        assert!(!es_frame_indice(
            &json!({"stream": STREAM_INDICE, "data": []})
        ));
        assert!(!es_frame_indice(&json!({"stream": "otro", "data": evento})));
    }

    #[test]
    fn nombre_de_captura_incluye_hora_utc_y_extension() -> Result<(), chrono::ParseError> {
        let hora = DateTime::parse_from_rfc3339("2026-01-02T03:04:05Z")?.with_timezone(&Utc);
        assert_eq!(nombre_archivo("cuenta", hora), "aconf_cuenta_030405.json");
        Ok(())
    }

    #[test]
    fn resumen_cuenta_cuenta_activos_y_conserva_saldos() -> Resultado<()> {
        let json = json!({
            "multiAssetsMargin": true,
            "availableBalance": "10.0400",
            "totalMarginBalance": "20.0000",
            "assets": [
                {"asset": "ACTIVO_A", "marginAvailable": true},
                {"asset": "ACTIVO_B", "marginAvailable": false},
                {"asset": "ACTIVO_C", "marginAvailable": true},
                {"asset": "ACTIVO_D"}
            ]
        });
        let resumen = resumen_cuenta(&json)?;
        assert_eq!(resumen.activos, 4);
        assert_eq!(resumen.disponibles, ["ACTIVO_A", "ACTIVO_C"]);
        assert_eq!(resumen.margen_multiple, Some(true));
        assert_eq!(resumen.saldo_disponible.as_deref(), Some("10.0400"));
        assert_eq!(resumen.saldo_margen_total.as_deref(), Some("20.0000"));
        Ok(())
    }

    // ===== Pruebas de la maniobra =====

    fn reglas_xrp() -> ReglasSimbolo {
        ReglasSimbolo {
            decimales: 1,
            paso: 1,
            minimo: 1,
            maximo: 10_000_000,
            nocional_minimo: 5.0,
        }
    }

    #[test]
    fn maniobra_argumentos_validos_y_tope() {
        let args = |v: &[&str]| argumentos_de(v.iter().map(|s| std::ffi::OsString::from(*s)));
        let (comando, salida) =
            args(&["maniobra", "XRPUSDT", "7", "--salida", "C:/x"]).expect("valido");
        assert!(
            matches!(comando, Comando::Maniobra { ref simbolo, nocional } if simbolo == "XRPUSDT" && nocional == 7.0)
        );
        assert_eq!(salida, PathBuf::from("C:/x"));
        for malo in [
            vec!["maniobra", "xrpusdt", "7", "--salida", "C:/x"],
            vec!["maniobra", "XRPUSDT", "10.5", "--salida", "C:/x"],
            vec!["maniobra", "XRPUSDT", "0", "--salida", "C:/x"],
            vec!["maniobra", "XRPUSDT", "--salida", "C:/x"],
            vec!["maniobra", "XRPUSDT", "7"],
        ] {
            assert!(args(&malo).is_err());
        }
    }

    #[test]
    fn maniobra_parametros_one_way_hedge() {
        let a1 = parametros(
            Pierna::Apertura,
            ModoPosicion::UnSentido,
            "XRPUSDT",
            "3.0",
            "id_a",
        );
        assert!(
            !a1.contains("positionSide") && !a1.contains("reduceOnly") && a1.contains("side=BUY")
        );
        let c1 = parametros(
            Pierna::Cierre,
            ModoPosicion::UnSentido,
            "XRPUSDT",
            "3.0",
            "id_c",
        );
        assert!(
            c1.contains("reduceOnly=true")
                && !c1.contains("positionSide")
                && c1.contains("side=SELL")
        );
        let a2 = parametros(
            Pierna::Apertura,
            ModoPosicion::Cobertura,
            "XRPUSDT",
            "3.0",
            "id_a",
        );
        assert!(a2.contains("positionSide=LONG") && !a2.contains("reduceOnly"));
        let c2 = parametros(
            Pierna::Cierre,
            ModoPosicion::Cobertura,
            "XRPUSDT",
            "3.0",
            "id_c",
        );
        assert!(
            c2.contains("positionSide=LONG")
                && !c2.contains("reduceOnly")
                && c2.contains("side=SELL")
        );
        assert!(a1.contains("newClientOrderId=id_a") && c1.contains("newClientOrderId=id_c"));
    }

    #[test]
    fn maniobra_modo_ausente_o_invalido_no_opera() {
        assert_eq!(
            modo_posicion(r#"{"dualSidePosition":true}"#),
            Ok(ModoPosicion::Cobertura)
        );
        assert_eq!(
            modo_posicion(r#"{"dualSidePosition":false}"#),
            Ok(ModoPosicion::UnSentido)
        );
        assert!(modo_posicion(r#"{}"#).is_err());
        assert!(modo_posicion(r#"{"dualSidePosition":"true"}"#).is_err());
        assert!(modo_posicion("no json").is_err());
    }

    #[test]
    fn maniobra_cantidad_redondeo_minimos_y_tope() {
        let reglas = reglas_xrp();
        // 7 USDT a 2.0: 3.5 -> 3.5 exacto (paso 0.1).
        assert_eq!(cantidad_orden(&reglas, 2.0, 7.0), Ok(35));
        // Redondea hacia abajo al paso y sube un paso si queda bajo MIN_NOTIONAL.
        assert_eq!(cantidad_orden(&reglas, 3.0, 5.0), Ok(17));
        assert!(cantidad_orden(&reglas, 2.0, 10.5).is_err());
        assert!(cantidad_orden(&reglas, 2.0, 4.0).is_err());
        // Si el paso minimo ya excede el tope con holgura, no se opera.
        let caro = ReglasSimbolo {
            decimales: 0,
            paso: 1,
            minimo: 1,
            maximo: 10,
            nocional_minimo: 5.0,
        };
        assert!(cantidad_orden(&caro, 9.9, 9.9).is_err());
    }

    #[test]
    fn maniobra_decimales_exactos() {
        assert_eq!(decimales_paso("0.1000"), Ok(1));
        assert_eq!(decimales_paso("1"), Ok(0));
        assert_eq!(a_unidades("3.5", 1), Ok(35));
        assert_eq!(a_unidades("3.50", 1), Ok(35));
        assert!(a_unidades("3.55", 1).is_err());
        assert!(a_unidades("-1", 1).is_err());
        assert_eq!(de_unidades(35, 1), "3.5");
        assert_eq!(de_unidades(7, 0), "7");
        assert_eq!(de_unidades(5, 3), "0.005");
    }

    #[test]
    fn maniobra_reglas_desde_exchange_info() {
        let info = json!({"symbols": [{
        "symbol": "XRPUSDT", "status": "TRADING",
        "filters": [
            {"filterType": "LOT_SIZE", "stepSize": "0.1", "minQty": "0.1", "maxQty": "1000000"},
            {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.1", "minQty": "0.1", "maxQty": "200000"},
            {"filterType": "MIN_NOTIONAL", "notional": "5"}
        ]}]});
        assert_eq!(
            reglas_simbolo(&info, "XRPUSDT"),
            Ok(ReglasSimbolo {
                decimales: 1,
                paso: 1,
                minimo: 1,
                maximo: 2_000_000,
                nocional_minimo: 5.0
            })
        );
        assert!(reglas_simbolo(&info, "USDTUSDM").is_err());
    }

    #[test]
    fn maniobra_largo_observado_por_modo() {
        let one_way = r#"[{"symbol":"XRPUSDT","positionAmt":"3.5","positionSide":"BOTH"}]"#;
        assert_eq!(
            largo_observado(one_way, ModoPosicion::UnSentido, 1),
            Ok((35, false))
        );
        let corto = r#"[{"symbol":"XRPUSDT","positionAmt":"-1.0","positionSide":"BOTH"}]"#;
        assert_eq!(
            largo_observado(corto, ModoPosicion::UnSentido, 1),
            Ok((0, true))
        );
        let hedge = r#"[{"positionAmt":"2.0","positionSide":"LONG"},{"positionAmt":"0","positionSide":"SHORT"}]"#;
        assert_eq!(
            largo_observado(hedge, ModoPosicion::Cobertura, 1),
            Ok((20, false))
        );
    }

    #[test]
    fn maniobra_registro_permitido_sin_secretos() {
        let params = "symbol=XRPUSDT&side=BUY&type=MARKET&quantity=3.5&newClientOrderId=id_a&newOrderRespType=RESULT&recvWindow=5000&timestamp=1&signature=abc";
        let registro = registro_solicitud(params).to_string();
        assert!(
            !registro.contains("timestamp")
                && !registro.contains("signature")
                && !registro.contains("recvWindow")
        );
        assert_eq!(
            filtrar_salida(&registro, &["llave_ficticia"]),
            Ok(registro.as_str())
        );
        for contaminado in [
            r#"{"listenKey":"x"}"#,
            r#"{"cabecera":"X-MBX-APIKEY"}"#,
            r#"{"q":"a%3Db%26signature%3Dc"}"#,
            r#"{"eco":"llave_ficticia"}"#,
        ] {
            assert!(filtrar_salida(contaminado, &["llave_ficticia"]).is_err());
        }
    }

    fn carpeta_prueba(nombre: &str) -> PathBuf {
        let ruta = env::temp_dir().join(format!("tg_maniobra_{nombre}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&ruta);
        fs::create_dir_all(&ruta).expect("carpeta de prueba");
        ruta
    }

    #[test]
    fn maniobra_reclamo_unico_antes_de_ordenes() {
        let carpeta = carpeta_prueba("reclamo");
        assert!(reclamar_salida(&carpeta, NOMBRE_RECLAMO).is_ok());
        // Segunda ejecucion (otra hora, mismo proceso o concurrente): aborta.
        assert!(reclamar_salida(&carpeta, NOMBRE_RECLAMO).is_err());
        // La reconexion tampoco reutiliza una carpeta de maniobra.
        assert!(reclamar_salida(&carpeta, NOMBRE_RECLAMO_RECONEXION).is_err());
        let otra = carpeta_prueba("ocupada");
        fs::write(otra.join("aconf_cuenta_010203.json"), "{}").expect("captura previa");
        assert!(reclamar_salida(&otra, NOMBRE_RECLAMO).is_err());
        let tercera = carpeta_prueba("reconexion");
        assert!(reclamar_salida(&tercera, NOMBRE_RECLAMO_RECONEXION).is_ok());
        assert!(reclamar_salida(&tercera, NOMBRE_RECLAMO).is_err());
        let _ = fs::remove_dir_all(&tercera);
        let _ = fs::remove_dir_all(&carpeta);
        let _ = fs::remove_dir_all(&otra);
    }

    #[test]
    fn maniobra_nombres_y_escritura_segura() -> Result<(), chrono::ParseError> {
        let hora = DateTime::parse_from_rfc3339("2026-12-10T23:41:05Z")?.with_timezone(&Utc);
        assert_eq!(
            nombre_hhmm("aconf6_order_multimargin", hora),
            "aconf6_order_multimargin_2341.json"
        );
        let carpeta = carpeta_prueba("escritura");
        assert!(escribir_seguro(&carpeta, "aconf8_cuenta_234105.json", "{}").is_ok());
        assert!(carpeta.join("aconf8_cuenta_234105.json").exists());
        assert!(carpeta.join("aconf8_cuenta_234105.sha256").exists());
        assert!(!carpeta.join("aconf8_cuenta_234105.json.tmp").exists());
        assert!(escribir_seguro(&carpeta, "aconf8_cuenta_234105.json", "{}").is_err());
        let _ = fs::remove_dir_all(&carpeta);
        Ok(())
    }

    #[test]
    fn reconexion_argumentos() {
        let args = |v: &[&str]| argumentos_de(v.iter().map(|s| std::ffi::OsString::from(*s)));
        assert!(matches!(
            args(&["reconexion", "--salida", "x"]),
            Ok((Comando::Reconexion, _))
        ));
        assert!(args(&["reconexion", "extra", "--salida", "x"]).is_err());
        assert!(args(&["reconexion", "--salida"]).is_err());
    }

    #[test]
    fn maniobra_cierre_acotado_y_sin_orden_ciega() {
        let falla: Resultado<(u64, bool)> = Err("lectura");
        assert_eq!(cantidad_cierre(Some(35), &Ok((35, false)), 35), 35);
        assert_eq!(cantidad_cierre(Some(35), &Ok((50, false)), 35), 35);
        assert_eq!(cantidad_cierre(Some(40), &Ok((50, false)), 35), 35);
        assert_eq!(cantidad_cierre(Some(20), &Ok((35, false)), 35), 20);
        assert_eq!(cantidad_cierre(Some(35), &falla, 35), 35);
        // Sin ejecucion propia confirmada no se cierra un LONG observado (podria ser del bot).
        assert_eq!(cantidad_cierre(None, &Ok((30, false)), 35), 0);
        assert_eq!(cantidad_cierre(None, &falla, 35), 0);
        assert!(posicion_cerrada(&Ok((0, false))));
        assert!(!posicion_cerrada(&Ok((0, true))));
        assert!(!posicion_cerrada(&Ok((1, false))));
        assert!(!posicion_cerrada(&falla));
    }

    #[test]
    fn maniobra_valida_aconf8() {
        let buena = ParejaAconf8 {
            t_cuenta: 1_000,
            t_indice: 1_040,
            cuenta: r#"{"multiAssetsMargin":true,"positions":[{"symbol":"XRPUSDT","positionAmt":"3.5"}]}"#.to_owned(),
        };
        let (resumen, fallos) = validar_aconf8(&buena, "XRPUSDT", Some(900), Some(1_200));
        assert!(fallos.is_empty());
        assert_eq!(resumen["diferencia_ms"], 40);
        assert_eq!(resumen["en_ventana_apertura_cierre"], true);
        let (_, fallos) = validar_aconf8(&buena, "XRPUSDT", Some(1_010), Some(1_200));
        assert_eq!(fallos.len(), 1);
        let (_, fallos) = validar_aconf8(&buena, "XRPUSDT", Some(900), None);
        assert_eq!(fallos.len(), 1);
        let mala = ParejaAconf8 {
            t_cuenta: 1_000,
            t_indice: 1_040,
            cuenta: r#"{"multiAssetsMargin":false,"positions":[{"symbol":"XRPUSDT","positionAmt":"0"}]}"#.to_owned(),
        };
        let (_, fallos) = validar_aconf8(&mala, "XRPUSDT", Some(900), Some(1_200));
        assert_eq!(fallos.len(), 2);
        assert_eq!(
            hora_orden(r#"{"updateTime":1234,"executedQty":"3.5"}"#),
            Some(1234)
        );
        assert_eq!(codigo_binance(r#"{"code":-2013,"msg":"x"}"#), Some(-2013));
    }
}
