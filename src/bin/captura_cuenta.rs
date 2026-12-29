use std::cmp::Ordering;
use std::env::{self, VarError};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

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

struct TramoApagon {
    desde: u64,
    hasta: u64,
    simbolos: Vec<String>,
}

#[path = "captura_cuenta/comprueba.rs"]
mod comprueba;

#[path = "captura_cuenta/dia.rs"]
mod dia;

enum Comando {
    Dia {
        desde: u64,
        hasta: u64,
    },
    Comprueba,
    Apagon {
        cuenta: String,
        tramo: Option<TramoApagon>,
    },
    Rest(Consulta),
    StreamIndice(Duration),
    Todo,
    Maniobra {
        simbolo: String,
        nocional: String,
        autorizacion: PathBuf,
    },
    Reconexion {
        autorizacion: PathBuf,
    },
}

const CONSULTAS_TODO: &[Consulta] = &[
    Consulta::Cuenta,
    Consulta::Posiciones,
    Consulta::Ordenes,
    Consulta::Indice,
];
const STREAM_INDICE: &str = "!assetIndex@arr";
const NOMBRE_STREAM: &str = "stream-indice";
const USO: &str = "Uso: captura_cuenta --dia DESDE_MS HASTA_MS CARPETA | captura_cuenta <comprueba|apagon HUELLA|tratos HUELLA DESDE_MS HASTA_MS SIMBOLOS_SEPARADOS_POR_COMA|cuenta|posiciones|ordenes|indice|stream-indice SEGUNDOS|todo|maniobra SIMBOLO NOCIONAL_USDT --autorizacion ARCHIVO|reconexion --autorizacion ARCHIVO> --salida CARPETA";

fn argumentos() -> Resultado<(Comando, PathBuf)> {
    argumentos_de(env::args_os().skip(1))
}

fn argumentos_de(
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Resultado<(Comando, PathBuf)> {
    let comando = match args.next().as_deref().and_then(OsStr::to_str) {
        Some("--dia") => {
            let mut hora = || {
                args.next()
                    .and_then(|s| s.into_string().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or(USO)
            };
            let desde = hora()?;
            let hasta = hora()?;
            let salida = args.next().filter(|s| !s.is_empty()).ok_or(USO)?;
            if desde == 0 || hasta <= desde || hasta - desde > dia::MAXIMO || args.next().is_some()
            {
                return Err(USO);
            }
            return Ok((Comando::Dia { desde, hasta }, salida.into()));
        }
        Some("comprueba") => Comando::Comprueba,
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
        Some(tipo @ ("apagon" | "tratos")) => {
            let mut leer = || args.next().and_then(|s| s.into_string().ok()).ok_or(USO);
            let cuenta = leer()?;
            if cuenta.len() != 64 || !cuenta.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err("Huella de cuenta invalida.");
            }
            let tramo = if tipo == "tratos" {
                let desde: u64 = leer()?.parse().map_err(|_| USO)?;
                let hasta: u64 = leer()?.parse().map_err(|_| USO)?;
                let mut simbolos: Vec<_> = leer()?.split(',').map(str::to_owned).collect();
                simbolos.sort_unstable();
                if desde == 0
                    || hasta < desde
                    || hasta - desde > 600_000
                    || simbolos.len() > 256
                    || simbolos.iter().any(|s| !simbolo_valido(s))
                    || simbolos.windows(2).any(|par| par[0] == par[1])
                {
                    return Err("Tramo o contratos invalidos.");
                }
                Some(TramoApagon {
                    desde,
                    hasta,
                    simbolos,
                })
            } else {
                None
            };
            Comando::Apagon { cuenta, tramo }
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
                .and_then(|s| s.into_string().ok())
                .ok_or("maniobra requiere un NOCIONAL_USDT mayor que 0 y no mayor que 10.")?;
            validar_nocional(&nocional)?;
            Comando::Maniobra {
                simbolo,
                nocional,
                autorizacion: argumento_autorizacion(&mut args)?,
            }
        }
        Some("reconexion") => Comando::Reconexion {
            autorizacion: argumento_autorizacion(&mut args)?,
        },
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

fn argumento_autorizacion(
    args: &mut impl Iterator<Item = std::ffi::OsString>,
) -> Resultado<PathBuf> {
    if args.next().as_deref() != Some(OsStr::new("--autorizacion")) {
        return Err(USO);
    }
    args.next()
        .filter(|ruta| !ruta.is_empty())
        .map(PathBuf::from)
        .ok_or(USO)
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

const TOPE_NOCIONAL_USDT: u64 = 10;
const NOCIONAL_DECIMALES: u32 = 12;
const NOMBRE_RECLAMO: &str = "maniobra.reclamo";
const NOMBRE_RECLAMO_RECONEXION: &str = "reconexion.reclamo";
const HUELLA_AUTORIZACION_ENV: &str = "TG_TESTNET_MANIOBRA_AUTORIZACION_SHA256";
/// Recurso USER_STREAM de Binance (solo en la ruta; nunca se escribe en una salida).
const RUTA_STREAM_USUARIO: &str = "listenKey";
const RECV_WINDOW_MS: u64 = 5_000;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PermisoManiobra {
    entorno: String,
    cuenta_sha256: String,
    simbolo: String,
    nocional_usdt: String,
    inicio_utc: String,
    fin_utc: String,
    autoriza_maniobra_y_reconexion: bool,
    simbolo_aislado_del_bot: bool,
    /// F2: el bot abre y cierra solo. El permiso vale para un corte del canal y para ninguna orden.
    #[serde(default)]
    solo_corte: bool,
}

struct AutorizacionManiobra {
    huella: String,
    permiso: PermisoManiobra,
    fin_utc: DateTime<Utc>,
}

fn validar_autorizacion(
    bytes: &[u8],
    huella_esperada: &str,
    llave: &str,
    ahora: DateTime<Utc>,
) -> Resultado<AutorizacionManiobra> {
    let huella = format!("{:x}", Sha256::digest(bytes));
    if !huella.eq_ignore_ascii_case(huella_esperada) {
        return Err("La huella del permiso no coincide con la autorizada por el integrador.");
    }
    let permiso: PermisoManiobra =
        serde_json::from_slice(bytes).map_err(|_| "El permiso de maniobra no es valido.")?;
    let inicio_utc = permiso
        .inicio_utc
        .parse::<DateTime<Utc>>()
        .map_err(|_| "La hora de inicio del permiso no es valida.")?;
    let fin_utc = permiso
        .fin_utc
        .parse::<DateTime<Utc>>()
        .map_err(|_| "La hora de fin del permiso no es valida.")?;
    if permiso.entorno != "testnet"
        || !permiso.autoriza_maniobra_y_reconexion
        || !permiso.simbolo_aislado_del_bot
        || permiso.cuenta_sha256 != format!("{:x}", Sha256::digest(llave.as_bytes()))
        || !simbolo_valido(&permiso.simbolo)
        || !permiso.simbolo.ends_with("USDT")
        || validar_nocional(&permiso.nocional_usdt).is_err()
        || ahora < inicio_utc
        || ahora >= fin_utc
    {
        return Err("El permiso no cubre esta cuenta, entorno o ventana de maniobra Testnet.");
    }
    Ok(AutorizacionManiobra {
        huella,
        permiso,
        fin_utc,
    })
}

fn exigir_permiso_de_ordenes(permiso: &PermisoManiobra) -> Resultado<()> {
    if permiso.solo_corte {
        return Err("Este permiso solo vale para cortar el canal. No autoriza ordenes.");
    }
    Ok(())
}

fn leer_autorizacion(ruta: &Path, llave: &str) -> Resultado<AutorizacionManiobra> {
    let huella = env::var(HUELLA_AUTORIZACION_ENV)
        .map_err(|_| "El integrador debe fijar la huella del permiso Testnet.")?;
    let bytes = fs::read(ruta).map_err(|_| "No se pudo leer el permiso de maniobra.")?;
    validar_autorizacion(&bytes, &huella, llave, Utc::now())
}

struct EstadoManiobra {
    cuenta: PathBuf,
    autorizacion: PathBuf,
    huella: String,
}

impl EstadoManiobra {
    fn nuevo(raiz: &Path, autorizacion: &AutorizacionManiobra) -> Self {
        let cuenta = raiz.join(&autorizacion.permiso.cuenta_sha256);
        Self {
            autorizacion: cuenta.join(&autorizacion.huella),
            cuenta,
            huella: autorizacion.huella.clone(),
        }
    }

    fn de_sistema(autorizacion: &AutorizacionManiobra) -> Resultado<Self> {
        let local = env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .filter(|ruta| ruta.is_absolute())
            .ok_or("Falta una ruta local absoluta para el estado de Testnet.")?;
        Ok(Self::nuevo(
            &local.join("TraderGemini").join("maniobras-testnet"),
            autorizacion,
        ))
    }

    fn reservar(&self, salida: &Path, apertura: &str, cierre: &str) -> Resultado<()> {
        let salida =
            fs::canonicalize(salida).map_err(|_| "No se pudo fijar la carpeta de salida.")?;
        let salida = salida
            .to_str()
            .ok_or("La carpeta de salida debe representarse en UTF-8.")?;
        fs::create_dir_all(&self.cuenta)
            .map_err(|_| "No se pudo preparar el estado de maniobra.")?;
        let guardia = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.cuenta.join("guardia"))
            .map_err(|_| "No se pudo abrir el cerrojo de cuenta.")?;
        guardia
            .try_lock()
            .map_err(|_| "Otra ejecucion prepara una maniobra para esta cuenta.")?;

        let activa = self.cuenta.join("activa");
        if activa
            .try_exists()
            .map_err(|_| "No se pudo verificar el estado activo de la cuenta.")?
        {
            return Err("La cuenta ya tiene una maniobra activa o pendiente de conciliacion.");
        }
        let intento = self.autorizacion.join("apertura-intentada");
        if intento
            .try_exists()
            .map_err(|_| "No se pudo comprobar el uso previo del permiso.")?
        {
            return Err("El permiso ya se consumio. No se envio la apertura.");
        }
        self.preparar_reserva(salida, apertura, cierre)?;
        escribir_nuevo(&intento, self.huella.as_bytes())?;

        // Publicar el marcador completo en un solo paso. Una vez visible, un
        // reinicio debe tratar la apertura como posible y conservar el reclamo.
        fs::hard_link(intento, activa).map_err(|_| {
            "No se pudo activar el reclamo. No se envio la apertura. Revise el permiso consumido."
        })
    }

    fn preparar_reserva(&self, salida: &str, apertura: &str, cierre: &str) -> Resultado<()> {
        fs::create_dir_all(&self.autorizacion)
            .map_err(|_| "No se pudo preparar la carpeta del permiso.")?;
        let ruta = self.autorizacion.join("reserva.json");
        match fs::read(&ruta) {
            Ok(bytes) => {
                let preparada = serde_json::from_slice::<Value>(&bytes)
                    .ok()
                    .is_some_and(|v| {
                        v["fase"].as_str() == Some("preparada")
                            && v["permiso_sha256"].as_str() == Some(self.huella.as_str())
                    });
                if !preparada {
                    return Err("El permiso tiene una reserva anterior sin estado verificable.");
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return Err("No se pudo leer la reserva del permiso."),
        }

        let reserva = serde_json::json!({
            "fase": "preparada",
            "pid": std::process::id(),
            "utc_preparacion": Utc::now().to_rfc3339(),
            "salida": salida,
            "id_apertura": apertura,
            "id_cierre": cierre,
            "permiso_sha256": self.huella,
        });
        let temporal = self.autorizacion.join("reserva.preparando");
        match fs::remove_file(&temporal) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return Err("No se pudo recuperar la preparacion interrumpida."),
        }
        escribir_nuevo(&temporal, reserva.to_string().as_bytes())?;
        fs::rename(temporal, ruta).map_err(|_| "No se pudo publicar la reserva del permiso.")
    }

    fn liberar(&self) -> Resultado<()> {
        let ruta = self.cuenta.join("activa");
        if fs::read_to_string(&ruta).ok().as_deref() != Some(self.huella.as_str()) {
            return Err("El reclamo activo no corresponde al permiso.");
        }
        fs::remove_file(ruta).map_err(|_| "No se pudo liberar la maniobra activa.")
    }

    /// Sin maniobra no hay cierre que esperar: el permiso se consume entero aqui y vale para un
    /// corte. Repetir en la misma carpeta antes de pedirlo no gasta nada.
    fn reservar_corte(&self, salida: &Path) -> Resultado<()> {
        if self.validar_cierre(salida).is_ok() {
            return Ok(());
        }
        self.reservar(salida, "", "")?;
        self.marcar_cierre()
    }

    fn marcar_cierre(&self) -> Resultado<()> {
        escribir_nuevo(
            &self.autorizacion.join("cierre-confirmado"),
            b"cierre-confirmado",
        )
    }

    fn validar_cierre(&self, salida: &Path) -> Resultado<()> {
        let ruta =
            fs::canonicalize(salida).map_err(|_| "No se pudo fijar la carpeta de salida.")?;
        let salida = ruta
            .to_str()
            .ok_or("La carpeta de salida debe representarse en UTF-8.")?;
        let reserva = fs::read(self.autorizacion.join("reserva.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
        if fs::read_to_string(self.cuenta.join("activa"))
            .ok()
            .as_deref()
            != Some(self.huella.as_str())
            || fs::read(self.autorizacion.join("cierre-confirmado"))
                .ok()
                .as_deref()
                != Some(b"cierre-confirmado".as_slice())
            || reserva.as_ref().and_then(|v| v["salida"].as_str()) != Some(salida)
        {
            return Err("La reconexion requiere el cierre confirmado en la carpeta y permiso de la maniobra.");
        }
        Ok(())
    }

    fn reclamar_reconexion(&self, salida: &Path) -> Resultado<()> {
        let intencion = serde_json::json!({
            "permiso_sha256": self.huella,
            "utc_intencion": Utc::now().to_rfc3339(),
        });
        escribir_nuevo(
            &self.autorizacion.join("reconexion-solicitada"),
            intencion.to_string().as_bytes(),
        )
        .map_err(|_| "La reconexion ya fue solicitada; revise el estado antes de continuar.")?;
        escribir_nuevo(
            &salida.join(NOMBRE_RECLAMO_RECONEXION),
            self.huella.as_bytes(),
        )
    }
}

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
enum Pierna<'a> {
    Apertura { precio_limite: &'a str },
    Cierre,
}

#[derive(Debug, PartialEq, Eq)]
struct FiltroEntero {
    paso: u64,
    minimo: u64,
    maximo: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct ReglasSimbolo {
    decimales: u32,
    lote: FiltroEntero,
    mercado: FiltroEntero,
    precio_decimales: u32,
    precio: FiltroEntero,
    nocional_minimo: u64,
}

impl ReglasSimbolo {
    fn valida_cantidad_mercado(&self, cantidad: u64) -> bool {
        cantidad >= self.mercado.minimo
            && cantidad <= self.mercado.maximo
            && cantidad.is_multiple_of(self.mercado.paso)
    }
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
        return Err("El filtro tiene demasiados decimales.");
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

fn formato_cantidad(unidades: u64, decimales: u32) -> String {
    let texto = de_unidades(unidades, decimales);
    if decimales == 0 {
        return texto;
    }
    texto.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn campos_filtro<'a>(filtro: &'a Value, nombres: [&str; 3]) -> Resultado<[&'a str; 3]> {
    let [paso, minimo, maximo] = nombres.map(|nombre| {
        filtro
            .get(nombre)
            .and_then(Value::as_str)
            .ok_or("Falta un campo del filtro del simbolo.")
    });
    Ok([paso?, minimo?, maximo?])
}

fn precision_filtro(campos: [&str; 3]) -> Resultado<u32> {
    let [paso, minimo, maximo] = campos.map(decimales_paso);
    Ok(paso?.max(minimo?).max(maximo?))
}

fn filtro_entero(campos: [&str; 3], decimales: u32) -> Resultado<FiltroEntero> {
    let [paso, minimo, maximo] = campos.map(|campo| a_unidades(campo, decimales));
    let (paso, minimo, maximo) = (paso?, minimo?, maximo?);
    if paso == 0 || minimo == 0 || maximo < minimo || !minimo.is_multiple_of(paso) {
        return Err("El paso o los limites del filtro del simbolo son invalidos.");
    }
    Ok(FiltroEntero {
        paso,
        minimo,
        maximo,
    })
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
    if fila.get("quoteAsset").and_then(Value::as_str) != Some("USDT") {
        return Err("La moneda cotizada del simbolo debe ser USDT.");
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
    let nombres_lote = ["stepSize", "minQty", "maxQty"];
    let lote = campos_filtro(filtro("LOT_SIZE").ok_or("Falta LOT_SIZE.")?, nombres_lote)?;
    let mercado = campos_filtro(
        filtro("MARKET_LOT_SIZE").ok_or("Falta MARKET_LOT_SIZE.")?,
        nombres_lote,
    )?;
    let precio = campos_filtro(
        filtro("PRICE_FILTER").ok_or("Falta PRICE_FILTER.")?,
        ["tickSize", "minPrice", "maxPrice"],
    )?;
    let decimales = precision_filtro(lote)?.max(precision_filtro(mercado)?);
    let precio_decimales = precision_filtro(precio)?;
    let nocional_minimo = filtro("MIN_NOTIONAL")
        .and_then(|f| f.get("notional").or_else(|| f.get("minNotional")))
        .and_then(Value::as_str)
        .ok_or("El simbolo no trae MIN_NOTIONAL.")?;
    let nocional_minimo = a_unidades(nocional_minimo, NOCIONAL_DECIMALES)?;
    if nocional_minimo == 0 {
        return Err("MIN_NOTIONAL debe ser positivo.");
    }
    Ok(ReglasSimbolo {
        decimales,
        lote: filtro_entero(lote, decimales)?,
        mercado: filtro_entero(mercado, decimales)?,
        precio_decimales,
        precio: filtro_entero(precio, precio_decimales)?,
        nocional_minimo,
    })
}

fn precio_ticker(ticker: &Value) -> Resultado<&str> {
    let precio = ticker
        .get("price")
        .and_then(Value::as_str)
        .ok_or("El precio del simbolo no es valido.")?;
    if a_unidades(precio, decimales_paso(precio)?)? == 0 {
        return Err("El precio del simbolo debe ser positivo.");
    }
    Ok(precio)
}

fn validar_nocional(nocional: &str) -> Resultado<u64> {
    let unidades = a_unidades(nocional, NOCIONAL_DECIMALES)?;
    if unidades == 0 || unidades > TOPE_NOCIONAL_USDT * 10u64.pow(NOCIONAL_DECIMALES) {
        return Err("El nocional pedido debe ser positivo y no mayor que 10 USDT.");
    }
    Ok(unidades)
}

/// Calcula un LIMIT IOC con holgura de precio de hasta 2 %. Redondea siempre hacia abajo.
fn cantidad_orden(
    reglas: &ReglasSimbolo,
    precio: &str,
    nocional: &str,
) -> Resultado<(u64, String)> {
    let nocional = validar_nocional(nocional)?;
    let referencia = a_unidades(precio, reglas.precio_decimales)?;
    let tick = reglas.precio.paso;
    if referencia < reglas.precio.minimo
        || referencia > reglas.precio.maximo
        || !referencia.is_multiple_of(tick)
    {
        return Err("El precio de referencia no cumple PRICE_FILTER.");
    }
    let con_holgura = (u128::from(referencia) * 102 / 100).min(u128::from(reglas.precio.maximo));
    let precio_limite = u64::try_from(con_holgura).map_err(|_| "Precio limite fuera de rango.")?;
    let precio_limite = precio_limite / tick * tick;

    // Cualquier llenado parcial en pasos de LOT_SIZE debe poder cerrarse con MARKET.
    if !reglas.valida_cantidad_mercado(reglas.lote.paso) {
        return Err("Un llenado parcial podria incumplir MARKET_LOT_SIZE.");
    }

    let decimales_producto = reglas.decimales + reglas.precio_decimales;
    let escala_comun = decimales_producto.max(NOCIONAL_DECIMALES);
    let escala_producto = 10u128.pow(escala_comun - decimales_producto);
    let escala_nocional = 10u128.pow(escala_comun - NOCIONAL_DECIMALES);
    let precio_en_escala = u128::from(precio_limite) * escala_producto;
    let presupuesto = u128::from(nocional) * escala_nocional;
    let maximo = reglas.lote.maximo.min(reglas.mercado.maximo);
    let cantidad = (presupuesto / precio_en_escala).min(u128::from(maximo));
    let cantidad = u64::try_from(cantidad).map_err(|_| "Cantidad de apertura fuera de rango.")?;
    let cantidad = cantidad / reglas.lote.paso * reglas.lote.paso;
    let producto = precio_en_escala * u128::from(cantidad);
    if cantidad < reglas.lote.minimo
        || producto < u128::from(reglas.nocional_minimo) * escala_nocional
    {
        return Err("El nocional pedido no alcanza los minimos de la apertura.");
    }
    Ok((
        cantidad,
        formato_cantidad(precio_limite, reglas.precio_decimales),
    ))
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

/// Apertura BUY LIMIT IOC con precio maximo. Cierre SELL MARKET para reducir el largo.
fn parametros(
    pierna: Pierna<'_>,
    modo: ModoPosicion,
    simbolo: &str,
    cantidad: &str,
    id: &str,
) -> String {
    let pos = if modo == ModoPosicion::Cobertura {
        "&positionSide=LONG"
    } else {
        ""
    };
    let orden = match pierna {
        Pierna::Apertura { precio_limite } => {
            format!("side=BUY&type=LIMIT&timeInForce=IOC&price={precio_limite}")
        }
        Pierna::Cierre if modo == ModoPosicion::UnSentido => {
            "side=SELL&type=MARKET&reduceOnly=true".to_owned()
        }
        Pierna::Cierre => "side=SELL&type=MARKET".to_owned(),
    };
    format!(
        "symbol={simbolo}&{orden}&quantity={cantidad}{pos}&newClientOrderId={id}&newOrderRespType=RESULT"
    )
}

/// Registro de la solicitud por lista permitida: nunca la URL firmada, la firma, la hora
/// firmada, la llave ni el secreto.
fn registro_solicitud(params: &str) -> Value {
    const PERMITIDOS: &[&str] = &[
        "symbol",
        "side",
        "type",
        "price",
        "timeInForce",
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
fn largo_observado(
    cuerpo: &str,
    simbolo: &str,
    modo: ModoPosicion,
    decimales: u32,
) -> Resultado<(u64, bool)> {
    let filas: Value =
        serde_json::from_str(cuerpo).map_err(|_| "positionRisk no es JSON valido.")?;
    let filas = filas.as_array().ok_or("positionRisk no es un arreglo.")?;
    posiciones_en_modo(filas.iter(), simbolo, modo, decimales)
}

fn posiciones_en_modo<'a>(
    filas: impl Iterator<Item = &'a Value>,
    simbolo: &str,
    modo: ModoPosicion,
    decimales: u32,
) -> Resultado<(u64, bool)> {
    let mut largo = 0u64;
    let mut otra = false;
    let mut lado_principal = false;
    let mut lado_corto = false;
    for fila in filas {
        if fila.get("symbol").and_then(Value::as_str) != Some(simbolo) {
            return Err("positionRisk corresponde a otro simbolo.");
        }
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
        let lado = fila.get("positionSide").and_then(Value::as_str);
        match (modo, lado) {
            (ModoPosicion::UnSentido, Some("BOTH")) if !lado_principal => {
                lado_principal = true;
                largo = if negativa { 0 } else { cantidad };
                otra = negativa && cantidad > 0;
            }
            (ModoPosicion::Cobertura, Some("LONG"))
                if !lado_principal && (!negativa || cantidad == 0) =>
            {
                lado_principal = true;
                largo = cantidad;
            }
            (ModoPosicion::Cobertura, Some("SHORT"))
                if !lado_corto && (negativa || cantidad == 0) =>
            {
                lado_corto = true;
                otra = cantidad > 0;
            }
            _ => return Err("positionRisk tiene lados incompletos, duplicados o invalidos."),
        }
    }
    if !lado_principal || (modo == ModoPosicion::Cobertura && !lado_corto) {
        return Err("positionRisk no acredita el estado de todos los lados del simbolo.");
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
                    || nombre.starts_with("maniobra_f1_")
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

const APERTURA_VENCIDA: &str = "Vencio la ventana antes de enviar la apertura.";

fn ventana_firmada(hora: u64, fin_apertura: Option<&DateTime<Utc>>) -> Resultado<u64> {
    let Some(fin) = fin_apertura else {
        return Ok(RECV_WINDOW_MS);
    };
    let fin_ms = u64::try_from(fin.timestamp_millis()).map_err(|_| APERTURA_VENCIDA)?;
    // El ultimo milisegundo aceptable debe ser estrictamente anterior al fin del permiso.
    let restante = fin_ms
        .checked_sub(hora)
        .filter(|restante| *restante > 1)
        .ok_or(APERTURA_VENCIDA)?;
    Ok((restante - 1).min(RECV_WINDOW_MS))
}

/// Peticion firmada propia (GET o POST), fuera del motor. Nunca registra la URL ni el cuerpo
/// firmado. Toda respuesta pasa por filtrar_salida con llave, secreto y firma como privados.
async fn peticion_firmada(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    post: bool,
    ruta: &str,
    params: &str,
    fin_apertura: Option<&DateTime<Utc>>,
) -> Resultado<Respuesta> {
    let hora = cliente
        .fetch_server_time()
        .await
        .map_err(|_| "No se pudo leer la hora del servidor para firmar.")?;
    let ventana = ventana_firmada(hora, fin_apertura)?;
    let consulta = if params.is_empty() {
        format!("recvWindow={ventana}&timestamp={hora}")
    } else {
        format!("{params}&recvWindow={ventana}&timestamp={hora}")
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
    let peticion = peticion.header("X-MBX-APIKEY", credenciales.llave.as_str());
    if fin_apertura.is_some_and(|fin| Utc::now() >= *fin) {
        return Err(APERTURA_VENCIDA);
    }
    let envio = peticion.send().await;
    let respuesta = match envio {
        Ok(respuesta) => respuesta,
        Err(_) => return Ok(Respuesta::Ambigua),
    };
    let estado = respuesta.status();
    let cuerpo = match respuesta.text().await {
        Ok(cuerpo) => cuerpo,
        Err(_) => return Ok(Respuesta::Ambigua),
    };
    if let Err(error) = filtrar_salida(
        &cuerpo,
        &[
            credenciales.llave.as_str(),
            credenciales.secreto.as_str(),
            firma.as_str(),
        ],
    ) {
        return if post {
            Ok(Respuesta::Ambigua)
        } else {
            Err(error)
        };
    }
    if estado.is_success() {
        return Ok(Respuesta::Exito(cuerpo));
    }
    let codigo = codigo_binance(&cuerpo);
    if !estado.is_client_error()
        || estado.as_u16() == 408
        || codigo.is_none_or(|codigo| matches!(codigo, -1000 | -1006 | -1007 | -4116))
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
    match peticion_firmada(cliente, credenciales, false, ruta, params, None).await? {
        Respuesta::Exito(cuerpo) => Ok(cuerpo),
        Respuesta::Rechazo(_) | Respuesta::Ambigua => {
            Err("Fallo una lectura firmada de la maniobra.")
        }
    }
}

// Los tres recursos son lecturas distintas. Una respuesta de error nunca equivale a una lista vacía.
async fn lista_apagon(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    ruta: &str,
    parametros: &str,
) -> Resultado<Vec<Value>> {
    let cuerpo = lectura_firmada(cliente, credenciales, ruta, parametros).await?;
    serde_json::from_str(&cuerpo).map_err(|_| "La lectura del apagon no es una lista.")
}

async fn capturar_apagon(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    salida: &Path,
    cuenta: &str,
    tramo: Option<TramoApagon>,
) -> Resultado<()> {
    let huella = format!("{:x}", Sha256::digest(credenciales.llave.as_bytes()));
    if huella != cuenta {
        return Err("La captura no corresponde a la cuenta firmada.");
    }
    let (nombre, datos) = if let Some(tramo) = tramo {
        let mut tratos = Vec::new();
        for simbolo in tramo.simbolos {
            let consulta = format!(
                "symbol={simbolo}&startTime={}&endTime={}&limit=1000",
                tramo.desde, tramo.hasta
            );
            let filas =
                lista_apagon(cliente, credenciales, "/fapi/v1/userTrades", &consulta).await?;
            if filas.len() >= 1000
                || filas
                    .iter()
                    .any(|f| f["symbol"].as_str() != Some(simbolo.as_str()))
            {
                return Err("Tratos truncados o de otro contrato.");
            }
            tratos.extend(filas);
        }
        (
            "tratos",
            serde_json::json!({"cuenta": cuenta, "tratos": tratos}),
        )
    } else {
        let posiciones =
            lista_apagon(cliente, credenciales, Consulta::Posiciones.ruta(), "").await?;
        let hora = cliente
            .fetch_server_time()
            .await
            .map_err(|_| "Sin hora para las posiciones.")?;
        let ordenes = lista_apagon(cliente, credenciales, Consulta::Ordenes.ruta(), "").await?;
        let condicionales =
            lista_apagon(cliente, credenciales, "/fapi/v1/openAlgoOrders", "").await?;
        (
            "apagon",
            serde_json::json!({
                "cuenta": cuenta, "hora": hora, "posiciones": posiciones,
                "ordenes": ordenes, "condicionales": condicionales
            }),
        )
    };
    guardar(salida, nombre, &datos.to_string())
}

/// Evidencia de una orden propia terminal o rechazo firme del envio inicial.
enum Envio {
    Aceptada(String),
    Rechazada(String),
}

struct OrdenEsperada<'a> {
    simbolo: &'a str,
    id: &'a str,
    decimales: u32,
    cantidad_maxima: u64,
    fin_apertura: Option<DateTime<Utc>>,
}

fn respuesta_terminal(cuerpo: &str, esperada: &OrdenEsperada<'_>) -> bool {
    #[derive(serde::Deserialize)]
    struct Orden<'a> {
        symbol: &'a str,
        #[serde(rename = "clientOrderId")]
        client_order_id: &'a str,
        #[serde(rename = "executedQty")]
        executed_qty: &'a str,
        status: &'a str,
    }

    let Ok(orden) = serde_json::from_str::<Orden<'_>>(cuerpo) else {
        return false;
    };
    if orden.symbol != esperada.simbolo || orden.client_order_id != esperada.id {
        return false;
    }
    let Ok(cantidad) = a_unidades(orden.executed_qty, esperada.decimales) else {
        return false;
    };
    if cantidad > esperada.cantidad_maxima {
        return false;
    }
    match orden.status {
        "FILLED" => cantidad > 0,
        "EXPIRED" | "CANCELED" | "EXPIRED_IN_MATCH" => true,
        "REJECTED" => cantidad == 0,
        _ => false,
    }
}

/// Una respuesta sin evidencia terminal requiere una consulta por clientOrderId.
/// Si la consulta tampoco confirma una orden terminal, queda sin resolver.
async fn enviar_pierna(
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    params: &str,
    esperada: OrdenEsperada<'_>,
) -> Resultado<Envio> {
    match peticion_firmada(
        cliente,
        credenciales,
        true,
        "/fapi/v1/order",
        params,
        esperada.fin_apertura.as_ref(),
    )
    .await?
    {
        Respuesta::Exito(cuerpo) if respuesta_terminal(&cuerpo, &esperada) => {
            return Ok(Envio::Aceptada(cuerpo));
        }
        Respuesta::Rechazo(cuerpo) => {
            let _ = writeln!(io::stderr().lock(), "Orden rechazada por Binance: {cuerpo}");
            return Ok(Envio::Rechazada(cuerpo));
        }
        Respuesta::Exito(_) | Respuesta::Ambigua => {}
    }

    let consulta = format!(
        "symbol={}&origClientOrderId={}",
        esperada.simbolo, esperada.id
    );
    match peticion_firmada(
        cliente,
        credenciales,
        false,
        "/fapi/v1/order",
        &consulta,
        None,
    )
    .await
    {
        Ok(Respuesta::Exito(cuerpo)) if respuesta_terminal(&cuerpo, &esperada) => {
            Ok(Envio::Aceptada(cuerpo))
        }
        _ => Err("Respuesta AMBIGUA sin resolver: revise la cuenta Testnet antes de repetir."),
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
    modo: ModoPosicion,
    decimales: u32,
    ejecutada_apertura: Option<u64>,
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
            let del_simbolo = filas
                .iter()
                .filter(|fila| fila.get("symbol").and_then(Value::as_str) == Some(simbolo));
            matches!(
                posiciones_en_modo(del_simbolo, simbolo, modo, decimales),
                Ok((largo, false)) if largo > 0 && Some(largo) == ejecutada_apertura
            )
        });
    if !abierta {
        fallos.push("A-CONF-8: la captura no acredita la cantidad LONG ejecutada en el simbolo.");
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
    simbolo: &str,
    modo: ModoPosicion,
    decimales: u32,
    fallos: &mut Vec<&'static str>,
) -> Resultado<(u64, bool)> {
    let riesgo = format!("symbol={simbolo}");
    let leer = || async {
        lectura_firmada(cliente, credenciales, "/fapi/v2/positionRisk", &riesgo)
            .await
            .and_then(|cuerpo| largo_observado(&cuerpo, simbolo, modo, decimales))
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
    escribir_seguro(salida, &nombre_hhmm("maniobra_f1_orden", sello), &texto)
}

fn json_o_nulo(cuerpo: Option<&str>) -> Value {
    cuerpo
        .and_then(|c| serde_json::from_str::<Value>(c).ok())
        .unwrap_or(Value::Null)
}

async fn maniobra(
    simbolo: &str,
    nocional: &str,
    salida: &Path,
    cliente: &BinanceClient,
    credenciales: &Credenciales,
    autorizacion: &AutorizacionManiobra,
    estado: &EstadoManiobra,
) -> Resultado<()> {
    if simbolo != autorizacion.permiso.simbolo
        || validar_nocional(nocional)? != validar_nocional(&autorizacion.permiso.nocional_usdt)?
    {
        return Err("El simbolo o el nocional no coincide con el permiso.");
    }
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
    let (cantidad_u, precio_limite) = cantidad_orden(&reglas, precio, nocional)?;
    let cantidad = formato_cantidad(cantidad_u, reglas.decimales);
    let modo = modo_posicion(
        &lectura_firmada(cliente, credenciales, "/fapi/v1/positionSide/dual", "").await?,
    )?;
    let riesgo = format!("symbol={simbolo}");
    let (previa, otra) = largo_observado(
        &lectura_firmada(cliente, credenciales, "/fapi/v2/positionRisk", &riesgo).await?,
        simbolo,
        modo,
        reglas.decimales,
    )?;
    if previa != 0 || otra {
        return Err("Ya hay posicion en ese simbolo (quiza del bot): elija otro simbolo.");
    }
    let ordenes = lectura_firmada(cliente, credenciales, "/fapi/v1/openOrders", &riesgo).await?;
    if !serde_json::from_str::<Value>(&ordenes)
        .ok()
        .and_then(|v| v.as_array().map(Vec::is_empty))
        .unwrap_or(false)
    {
        return Err("Hay ordenes activas o una lectura invalida en el simbolo.");
    }

    let sello = Utc::now();
    if sello >= autorizacion.fin_utc {
        return Err("Vencio la ventana antes de enviar la apertura.");
    }
    let corrida = uuid::Uuid::now_v7().simple().to_string();
    let id_apertura = format!("{corrida}-a");
    let id_cierre = format!("{corrida}-c");
    let params_apertura = parametros(
        Pierna::Apertura {
            precio_limite: &precio_limite,
        },
        modo,
        simbolo,
        &cantidad,
        &id_apertura,
    );
    reclamar_salida(salida, NOMBRE_RECLAMO)?;
    estado.reservar(salida, &id_apertura, &id_cierre)?;
    let utc_apertura = Utc::now().to_rfc3339();
    let apertura = enviar_pierna(
        cliente,
        credenciales,
        &params_apertura,
        OrdenEsperada {
            simbolo,
            id: &id_apertura,
            decimales: reglas.decimales,
            cantidad_maxima: cantidad_u,
            fin_apertura: Some(autorizacion.fin_utc),
        },
    )
    .await;
    let base_registro = serde_json::json!({
        "maniobra": "apertura y cierre LONG Testnet (runbook r26 Paso 6; fuera del motor)",
        "pid": std::process::id(),
        "simbolo": simbolo,
        "modo": modo.nombre(),
        "permiso_sha256": autorizacion.huella,
        "cantidad_pedida": cantidad,
        "precio_referencia": precio,
        "precio_limite": precio_limite,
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
            estado.liberar()?;
            return Err(
                "Apertura rechazada o inexistente: no hay posicion que cerrar (registro guardado).",
            );
        }
        Err(APERTURA_VENCIDA) => {
            let mut registro = base_registro;
            registro["apertura"] = serde_json::json!({
                "utc": utc_apertura,
                "solicitud": registro_solicitud(&params_apertura),
                "resultado": "NO ENVIADA",
                "motivo": APERTURA_VENCIDA,
            });
            guardar_registro(salida, sello, &registro, credenciales)?;
            estado.liberar()?;
            return Err(APERTURA_VENCIDA);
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
        Some(Ok(h)) if h > 0 && h <= cantidad_u => Some(h),
        Some(Ok(0)) => {
            let mut registro = base_registro;
            registro["apertura"] = serde_json::json!({
                "utc": utc_apertura,
                "solicitud": registro_solicitud(&params_apertura),
                "respuesta": json_o_nulo(respuesta_apertura.as_deref()),
                "resultado": "SIN EJECUCION",
            });
            registro["cierre"] = Value::Null;
            guardar_registro(salida, sello, &registro, credenciales)?;
            estado.liberar()?;
            return Err("La apertura no reporto ejecucion (executedQty = 0).");
        }
        Some(Ok(_)) => {
            fallos.push("La cantidad ejecutada supera lo pedido; conciliacion pendiente.");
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
        simbolo,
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
        &formato_cantidad(a_cerrar, reglas.decimales),
        &id_cierre,
    );
    let mut cierre_hecho = 0u64;
    if a_cerrar > 0 && reglas.valida_cantidad_mercado(a_cerrar) {
        utc_cierre = Utc::now().to_rfc3339();
        match enviar_pierna(
            cliente,
            credenciales,
            &params_cierre,
            OrdenEsperada {
                simbolo,
                id: &id_cierre,
                decimales: reglas.decimales,
                cantidad_maxima: a_cerrar,
                fin_apertura: None,
            },
        )
        .await
        {
            Ok(Envio::Aceptada(cuerpo)) => {
                resultado_cierre = "ACEPTADA";
                match ejecutada(&cuerpo, reglas.decimales) {
                    Ok(h) if h > 0 && h <= a_cerrar => cierre_hecho = h,
                    Ok(0) => fallos.push("El cierre no reporto ejecucion (executedQty = 0)."),
                    Ok(_) => fallos.push("El cierre reporto una cantidad superior a la enviada."),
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
    } else if a_cerrar > 0 {
        fallos.push("Cantidad de cierre fuera de MARKET_LOT_SIZE: conciliacion pendiente.");
    } else {
        fallos.push("Sin cantidad de cierre confirmada: no se envio una orden ciega.");
    }
    let final_largo = largo_actual(
        cliente,
        credenciales,
        simbolo,
        modo,
        reglas.decimales,
        &mut fallos,
    )
    .await;
    let cerrada = posicion_cerrada(&final_largo);
    if matches!(final_largo, Ok((_, true))) {
        fallos.push("Queda otra posicion abierta en el simbolo.");
    }
    let ciclo_completo = hecha == Some(cierre_hecho) && cierre_hecho > 0 && cerrada;

    let aconf8 = match &pareja {
        Some(pareja) => {
            let apertura_ms = respuesta_apertura.as_deref().and_then(hora_orden);
            let cierre_ms = respuesta_cierre.as_deref().and_then(hora_orden);
            let (resumen, mut fallos_aconf8) = validar_aconf8(
                pareja,
                simbolo,
                apertura_ms,
                cierre_ms,
                modo,
                reglas.decimales,
                hecha,
            );
            fallos.append(&mut fallos_aconf8);
            resumen
        }
        None => Value::Null,
    };
    let solicitud_cierre = if !utc_cierre.is_empty() {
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
    let recibo = guardar_registro(salida, sello, &registro, credenciales);
    if !ciclo_completo {
        if let Err(error) = recibo {
            let _ = writeln!(
                io::stderr().lock(),
                "Fallo adicional del recibo de maniobra: {error}"
            );
        }
        if !cerrada {
            return Err(
                "ATENCION: posible exposicion residual o estado final sin confirmar. Concilie la cuenta Testnet y avise al Consejo.",
            );
        }
        return Err(
            "El simbolo se observo plano, pero el ciclo de ordenes sigue pendiente de conciliacion.",
        );
    }
    recibo?;
    estado.marcar_cierre()?;
    if !fallos.is_empty() {
        return Err(
            "Cierre financiero confirmado. El dictamen de captura sigue pendiente: ver el campo fallos del registro.",
        );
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
    autorizacion: &AutorizacionManiobra,
    estado_maniobra: &EstadoManiobra,
) -> Resultado<()> {
    estado_maniobra.validar_cierre(salida)?;
    let modo = modo_posicion(
        &lectura_firmada(cliente, credenciales, "/fapi/v1/positionSide/dual", "").await?,
    )?;
    let mut fallos = Vec::new();
    let final_posicion = largo_actual(
        cliente,
        credenciales,
        &autorizacion.permiso.simbolo,
        modo,
        12,
        &mut fallos,
    )
    .await;
    if !posicion_cerrada(&final_posicion) {
        return Err("La reconexion requiere verificar que el simbolo sigue sin posiciones.");
    }
    let referencia_servidor = Instant::now();
    let t_antes = cliente
        .fetch_server_time()
        .await
        .map_err(|_| "No se pudo leer serverTime antes de la reconexion.")?;
    let hay_tiempo = |ahora| {
        hora_conservadora(ahora, t_antes, referencia_servidor.elapsed())
            .is_some_and(|referencia| hay_tiempo_para_reconexion(referencia, autorizacion.fin_utc))
    };
    if !hay_tiempo(Utc::now()) {
        return Err("La ventana no deja tiempo para solicitar la reconexion.");
    }
    estado_maniobra.reclamar_reconexion(salida)?;
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(PERIODO_SINCRONIZACION)
        .build()
        .map_err(|_| "No se pudo construir el cliente HTTP de la reconexion.")?;
    let sello = Utc::now();
    if !hay_tiempo(sello) {
        return Err("Ventana insuficiente tras el reclamo de reconexion. No se envio la peticion.");
    }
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
    let cuerpo_filtrado = cuerpo
        .as_deref()
        .and_then(|texto| filtrar_salida(texto, &privados).ok());
    let exito = cierre_stream_confirmado(estado, cuerpo_filtrado);
    let registro = serde_json::json!({
        "accion": "cierre del stream privado de usuario de la cuenta Testnet (USER_STREAM, metodo DELETE); el bot debe reconectar solo",
        "pid": std::process::id(),
        "utc_envio": sello.to_rfc3339(),
        "serverTime_ms_antes": t_antes,
        "estado_http": estado,
        "respuesta": json_o_nulo(cuerpo_filtrado),
        "respuesta_descartada": cuerpo.is_some() && cuerpo_filtrado.is_none(),
        "resultado": if exito { "ENVIADO" } else { "SIN CONFIRMAR" },
    });
    let recibo = serde_json::to_string_pretty(&registro)
        .map_err(|_| "No se pudo componer el registro de la reconexion.")
        .and_then(|texto| {
            filtrar_salida(&texto, &privados)?;
            escribir_seguro(
                salida,
                &nombre_hhmm("reconexion_stream_privado", sello),
                &texto,
            )
        });
    if !exito {
        if recibo.is_err() {
            return Err("El cierre del stream quedo sin confirmar y sin recibo. No repita; preserve el reclamo y concilie.");
        }
        return Err("El cierre del stream privado no se confirmo: no repetir sin revisar el registro y avisar al Consejo.");
    }
    recibo?;
    estado_maniobra.liberar()
}

fn cierre_stream_confirmado(estado: Option<u16>, cuerpo: Option<&str>) -> bool {
    estado == Some(200)
        && cuerpo.is_some_and(|cuerpo| {
            let cuerpo = cuerpo.trim();
            cuerpo.is_empty()
                || serde_json::from_str::<Value>(cuerpo)
                    .ok()
                    .is_some_and(|v| v.as_object().is_some_and(serde_json::Map::is_empty))
        })
}

fn hay_tiempo_para_reconexion(ahora: DateTime<Utc>, fin: DateTime<Utc>) -> bool {
    fin.signed_duration_since(ahora)
        .to_std()
        .is_ok_and(|restante| restante >= PERIODO_SINCRONIZACION)
}

fn hora_conservadora(
    local: DateTime<Utc>,
    servidor_ms: u64,
    transcurrido: Duration,
) -> Option<DateTime<Utc>> {
    let servidor = DateTime::from_timestamp_millis(i64::try_from(servidor_ms).ok()?)?;
    let transcurrido = chrono::Duration::from_std(transcurrido).ok()?;
    Some(local.max(servidor.checked_add_signed(transcurrido)?))
}

// Única política de destino y claves. Una futura lectura real necesitaría aquí
// una rama exclusiva de Comprueba. Hoy no hay excepción ni base configurable.
fn conexion_testnet(
    comando: &Comando,
    entorno: &impl Fn(&str) -> Option<String>,
) -> Resultado<(BinanceClient, Option<Credenciales>)> {
    let use_testnet = entorno("USE_TESTNET");
    validar_testnet(use_testnet.as_deref(), BINANCE_TESTNET_URL)?;

    let credenciales = match comando {
        Comando::Rest(Consulta::Indice) | Comando::StreamIndice(_) => None,
        _ => Some(leer_credenciales(entorno)?),
    };
    let llave = credenciales
        .as_ref()
        .map_or_else(String::new, |par| par.llave.clone());
    let cliente = BinanceClient::try_with_timeout(llave, true, PERIODO_SINCRONIZACION)
        .map_err(|_| "No se pudo construir el cliente HTTP Testnet.")?;
    validar_testnet(use_testnet.as_deref(), cliente.get_base_url())?;
    Ok((cliente, credenciales))
}

async fn ejecutar() -> Resultado<()> {
    let (comando, salida) = argumentos()?;
    let dotenv = mapa_dotenv();
    let entorno = |nombre: &str| valor_entorno(nombre, &dotenv);
    let (cliente, credenciales) = conexion_testnet(&comando, &entorno)?;
    fs::create_dir_all(&salida).map_err(|_| "No se pudo crear la carpeta de salida.")?;

    match comando {
        Comando::Dia { desde, hasta } => {
            let par = credenciales
                .as_ref()
                .ok_or("Faltan credenciales Testnet.")?;
            dia::capturar(&salida, desde, hasta, par).await
        }
        Comando::Comprueba => {
            let par = credenciales.ok_or("Faltan credenciales Testnet.")?;
            comprueba::ejecutar(&salida, &entorno, cliente, par).await
        }
        Comando::Apagon { cuenta, tramo } => {
            let par = credenciales
                .as_ref()
                .ok_or("Faltan credenciales Testnet.")?;
            capturar_apagon(&cliente, par, &salida, &cuenta, tramo).await
        }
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
        Comando::Maniobra {
            simbolo,
            nocional,
            autorizacion,
        } => {
            let credenciales = credenciales
                .as_ref()
                .ok_or("Faltan credenciales Testnet.")?;
            let autorizacion = leer_autorizacion(&autorizacion, &credenciales.llave)?;
            exigir_permiso_de_ordenes(&autorizacion.permiso)?;
            let estado = EstadoManiobra::de_sistema(&autorizacion)?;
            maniobra(
                &simbolo,
                &nocional,
                &salida,
                &cliente,
                credenciales,
                &autorizacion,
                &estado,
            )
            .await
        }
        Comando::Reconexion { autorizacion } => {
            let credenciales = credenciales
                .as_ref()
                .ok_or("Faltan credenciales Testnet.")?;
            let autorizacion = leer_autorizacion(&autorizacion, &credenciales.llave)?;
            let estado = EstadoManiobra::de_sistema(&autorizacion)?;
            if autorizacion.permiso.solo_corte {
                estado.reservar_corte(&salida)?;
            }
            reconexion(&salida, &cliente, credenciales, &autorizacion, &estado).await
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

    const ORDEN_EXPIRADA_LOCAL: &str =
        r#"{"symbol":"XRPUSDT","clientOrderId":"local_a","executedQty":"0.25","status":"EXPIRED"}"#;
    const ORDEN_EXCESIVA_LOCAL: &str =
        r#"{"symbol":"XRPUSDT","clientOrderId":"local_a","executedQty":"1.01","status":"FILLED"}"#;

    async fn orden_local(
        post: Option<(u16, &'static str)>,
        consulta: (u16, &'static str),
    ) -> (Resultado<Envio>, Vec<String>) {
        orden_local_con_ventana(post, consulta, None, 1_000, 1_000).await
    }

    async fn orden_local_con_ventana(
        post: Option<(u16, &'static str)>,
        consulta: (u16, &'static str),
        fin_apertura: Option<DateTime<Utc>>,
        hora_apertura: u64,
        hora_consulta: u64,
    ) -> (Resultado<Envio>, Vec<String>) {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("escuchar en loopback");
        let base = format!(
            "http://{}",
            oyente.local_addr().expect("direccion de prueba")
        );
        let (terminar, mut fin) = tokio::sync::oneshot::channel::<()>();
        let servidor = tokio::spawn(async move {
            let mut ordenes = Vec::new();
            let mut horas = [hora_apertura, hora_consulta].into_iter();
            loop {
                let canal = tokio::select! {
                    _ = &mut fin => return ordenes,
                    conexion = oyente.accept() => conexion.expect("conexion local").0,
                };
                let mut canal = BufReader::new(canal);
                let mut ruta = String::new();
                canal.read_line(&mut ruta).await.expect("ruta HTTP local");
                let mut longitud = 0;
                let mut linea = String::new();
                loop {
                    linea.clear();
                    let n = canal
                        .read_line(&mut linea)
                        .await
                        .expect("cabecera HTTP local");
                    if n == 0 || linea == "\r\n" {
                        break;
                    }
                    if let Some((_, valor)) = linea
                        .split_once(':')
                        .filter(|(nombre, _)| nombre.eq_ignore_ascii_case("content-length"))
                    {
                        longitud = valor.trim().parse().expect("longitud HTTP local");
                    }
                }
                let mut solicitud = vec![0; longitud];
                canal
                    .read_exact(&mut solicitud)
                    .await
                    .expect("cuerpo HTTP local");
                let respuesta_hora;
                let respuesta = if ruta.starts_with("GET /fapi/v1/time ") {
                    let hora = horas.next().unwrap_or(hora_consulta);
                    respuesta_hora = format!("{{\"serverTime\":{hora}}}");
                    Some((200, respuesta_hora.as_str()))
                } else {
                    let respuesta = if ruta.starts_with("POST ") {
                        post
                    } else {
                        Some(consulta)
                    };
                    ruta.push_str(&String::from_utf8_lossy(&solicitud));
                    ordenes.push(ruta);
                    respuesta
                };
                if let Some((estado, cuerpo)) = respuesta {
                    let mensaje = format!(
                        "HTTP/1.1 {estado} Test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cuerpo}",
                        cuerpo.len()
                    );
                    canal
                        .get_mut()
                        .write_all(mensaje.as_bytes())
                        .await
                        .expect("respuesta HTTP local");
                }
            }
        });
        let credenciales = Credenciales {
            llave: "llave-ficticia-local".to_owned(),
            secreto: "secreto-ficticio-local".to_owned(),
        };
        let cliente =
            BinanceClient::new(credenciales.llave.clone(), true).con_base_de_prueba(&base);
        let resultado = enviar_pierna(
            &cliente,
            &credenciales,
            "symbol=XRPUSDT&quantity=1&newClientOrderId=local_a",
            OrdenEsperada {
                simbolo: "XRPUSDT",
                id: "local_a",
                decimales: 2,
                cantidad_maxima: 100,
                fin_apertura,
            },
        )
        .await;
        terminar.send(()).expect("detener servidor local");
        (resultado, servidor.await.expect("servidor local"))
    }

    fn comprobar_consulta_orden(ordenes: &[String]) {
        assert_eq!(ordenes.len(), 2, "un POST y una consulta, sin reenvio");
        assert!(ordenes[0].starts_with("POST /fapi/v1/order "));
        assert!(
            ordenes[1].starts_with("GET /fapi/v1/order?symbol=XRPUSDT&origClientOrderId=local_a&")
        );
    }

    #[tokio::test]
    async fn maniobra_post_terminal_acredita_fill_parcial_sin_consulta() {
        let cuerpo = r#"{"symbol":"XRPUSDT","clientOrderId":"local_a","executedQty":"0.25","status":"CANCELED"}"#;
        let (resultado, ordenes) = orden_local(Some((200, cuerpo)), (500, "{}")).await;
        let Ok(Envio::Aceptada(respuesta)) = resultado else {
            panic!("la orden propia terminal debe reconocerse");
        };
        assert_eq!(ejecutada(&respuesta, 2), Ok(25));
        assert_eq!(ordenes.len(), 1);
        assert!(ordenes[0].starts_with("POST /fapi/v1/order "));
    }

    #[tokio::test]
    async fn maniobra_consulta_una_vez_post_sin_evidencia_terminal() {
        let casos = [
            None,
            Some((503, "{}")),
            Some((200, "cuerpo ilegible")),
            Some((200, r#"{"apiKey":"contaminada"}"#)),
            Some((200, ORDEN_EXCESIVA_LOCAL)),
            Some((
                200,
                r#"{"symbol":"XRPUSDT","clientOrderId":"local_a","status":"FILLED"}"#,
            )),
            Some((
                200,
                r#"{"symbol":"XRPUSDT","clientOrderId":"ajena","executedQty":"0.25","status":"FILLED"}"#,
            )),
            Some((
                200,
                r#"{"symbol":"XRPUSDT","clientOrderId":"ajena","clientOrderId":"local_a","executedQty":"0.25","status":"FILLED"}"#,
            )),
            Some((
                200,
                r#"{"symbol":"ETHUSDT","clientOrderId":"local_a","executedQty":"0.25","status":"FILLED"}"#,
            )),
            Some((
                200,
                r#"{"symbol":"XRPUSDT","clientOrderId":"local_a","executedQty":"0.001","status":"FILLED"}"#,
            )),
            Some((
                200,
                r#"{"symbol":"XRPUSDT","clientOrderId":"local_a","executedQty":"0.25","status":"PARTIALLY_FILLED"}"#,
            )),
        ];
        for post in casos {
            let (resultado, ordenes) = orden_local(post, (200, ORDEN_EXPIRADA_LOCAL)).await;
            comprobar_consulta_orden(&ordenes);
            let Ok(Envio::Aceptada(cuerpo)) = resultado else {
                panic!("la unica consulta debe confirmar el fill parcial: {post:?}");
            };
            assert_eq!(cuerpo, ORDEN_EXPIRADA_LOCAL);
            assert_eq!(ejecutada(&cuerpo, 2), Ok(25));
        }
    }

    #[tokio::test]
    async fn maniobra_get_sin_orden_o_terminal_queda_sin_resolver() {
        let casos = [
            (400, r#"{"code":-2013,"msg":"Order does not exist."}"#),
            (200, ORDEN_EXCESIVA_LOCAL),
            (
                200,
                r#"{"symbol":"XRPUSDT","clientOrderId":"local_a","executedQty":"0.25","status":"PARTIALLY_FILLED"}"#,
            ),
            (
                200,
                r#"{"symbol":"XRPUSDT","clientOrderId":"ajena","executedQty":"0.25","status":"EXPIRED"}"#,
            ),
        ];
        for consulta in casos {
            let (resultado, ordenes) = orden_local(Some((200, "{}")), consulta).await;
            comprobar_consulta_orden(&ordenes);
            assert!(matches!(resultado, Err(error) if error.contains("sin resolver")));
        }
    }

    #[tokio::test]
    async fn maniobra_permiso_vencido_no_envia_post_ni_consulta() {
        let ahora = Utc::now();
        let futuro = ahora + chrono::Duration::minutes(1);
        let pasado = ahora - chrono::Duration::minutes(1);
        for (fin_apertura, hora_servidor) in [
            (futuro, u64::try_from(futuro.timestamp_millis()).unwrap()),
            (
                pasado,
                u64::try_from(pasado.timestamp_millis()).unwrap() - 1_000,
            ),
        ] {
            let (resultado, ordenes) = orden_local_con_ventana(
                Some((200, ORDEN_EXPIRADA_LOCAL)),
                (500, "{}"),
                Some(fin_apertura),
                hora_servidor,
                hora_servidor,
            )
            .await;
            assert!(matches!(resultado, Err(APERTURA_VENCIDA)));
            assert!(
                ordenes.is_empty(),
                "no debe llegar ninguna solicitud de orden"
            );
        }
    }

    #[tokio::test]
    async fn maniobra_acota_recv_window_del_post_y_concilia_despues_del_fin() {
        let fin_apertura = Utc::now() + chrono::Duration::minutes(1);
        let fin_ms = u64::try_from(fin_apertura.timestamp_millis()).unwrap();
        let (resultado, ordenes) = orden_local_con_ventana(
            Some((200, ORDEN_EXCESIVA_LOCAL)),
            (200, ORDEN_EXPIRADA_LOCAL),
            Some(fin_apertura),
            fin_ms - 1_000,
            fin_ms + 1_000,
        )
        .await;
        comprobar_consulta_orden(&ordenes);
        assert!(ordenes[0].contains("&recvWindow=999&timestamp="));
        assert!(ordenes[1].contains("&recvWindow=5000&timestamp="));
        assert!(matches!(resultado, Ok(Envio::Aceptada(cuerpo)) if cuerpo == ORDEN_EXPIRADA_LOCAL));
    }

    #[tokio::test]
    async fn maniobra_rechazo_firme_del_post_no_consulta() {
        let rechazo = r#"{"code":-2022,"msg":"ReduceOnly Order is rejected."}"#;
        let (resultado, ordenes) = orden_local(Some((400, rechazo)), (500, "{}")).await;
        assert!(matches!(resultado, Ok(Envio::Rechazada(cuerpo)) if cuerpo == rechazo));
        assert_eq!(ordenes.len(), 1);
        assert!(ordenes[0].starts_with("POST /fapi/v1/order "));
    }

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

    fn exchange_info_xrp() -> Value {
        json!({"symbols": [{
            "symbol": "XRPUSDT", "status": "TRADING", "quoteAsset": "USDT",
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.1", "minQty": "0.1", "maxQty": "1000000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.1", "minQty": "0.1", "maxQty": "200000"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01", "minPrice": "0.01", "maxPrice": "10"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}
            ]
        }]})
    }

    fn reglas_xrp() -> ReglasSimbolo {
        reglas_simbolo(&exchange_info_xrp(), "XRPUSDT").expect("filtros validos")
    }

    #[test]
    fn apagon_solo_acepta_cuenta_y_tramo_acotado() {
        let cuenta = "a".repeat(64);
        let leer = |p: &[&str]| argumentos_de(p.iter().map(|s| std::ffi::OsString::from(*s)));
        assert!(matches!(
            leer(&["apagon", &cuenta, "--salida", "x"]),
            Ok((Comando::Apagon { tramo: None, .. }, _))
        ));
        let tratos = |desde: &str, hasta: &str, lista: &str| {
            leer(&["tratos", &cuenta, desde, hasta, lista, "--salida", "x"])
        };
        assert!(matches!(
            tratos("1", "120000", "TSLAUSDT,NVDAUSDT"),
            Ok((Comando::Apagon { tramo: Some(_), .. }, _))
        ));
        assert!(leer(&["apagon", "otra", "--salida", "x"]).is_err());
        assert!(tratos("2", "1", "TSLAUSDT").is_err());
        assert!(tratos("1", "9999999", "TSLAUSDT").is_err());
        assert!(tratos("1", "2", "TSLAUSDT&limit=1").is_err());
        assert!(tratos("1", "2", "TSLAUSDT,TSLAUSDT").is_err());
    }

    #[test]
    fn maniobra_argumentos_validos_y_tope() {
        let args = |v: &[&str]| argumentos_de(v.iter().map(|s| std::ffi::OsString::from(*s)));
        let (comando, salida) = args(&[
            "maniobra",
            "XRPUSDT",
            "7",
            "--autorizacion",
            "permiso.json",
            "--salida",
            "C:/x",
        ])
        .expect("valido");
        assert!(
            matches!(comando, Comando::Maniobra { simbolo, nocional, autorizacion }
                if simbolo == "XRPUSDT" && nocional == "7" && autorizacion == Path::new("permiso.json"))
        );
        assert_eq!(salida, PathBuf::from("C:/x"));
        for malo in [
            vec![
                "maniobra",
                "xrpusdt",
                "7",
                "--autorizacion",
                "permiso.json",
                "--salida",
                "C:/x",
            ],
            vec![
                "maniobra",
                "XRPUSDT",
                "10.5",
                "--autorizacion",
                "permiso.json",
                "--salida",
                "C:/x",
            ],
            vec![
                "maniobra",
                "XRPUSDT",
                "0",
                "--autorizacion",
                "permiso.json",
                "--salida",
                "C:/x",
            ],
            vec!["maniobra", "XRPUSDT", "--salida", "C:/x"],
            vec!["maniobra", "XRPUSDT", "7"],
        ] {
            assert!(args(&malo).is_err());
        }
    }

    #[test]
    fn maniobra_parametros_one_way_hedge() {
        for modo in [ModoPosicion::UnSentido, ModoPosicion::Cobertura] {
            let apertura = parametros(
                Pierna::Apertura {
                    precio_limite: "2.04",
                },
                modo,
                "XRPUSDT",
                "3",
                "id_a",
            );
            let apertura = registro_solicitud(&apertura);
            assert_eq!(apertura["type"], "LIMIT");
            assert_eq!(apertura["side"], "BUY");
            assert_eq!(apertura["timeInForce"], "IOC");
            assert_eq!(apertura["price"], "2.04");
            assert_eq!(apertura["quantity"], "3");
            assert_eq!(apertura["newClientOrderId"], "id_a");
            assert!(apertura.get("reduceOnly").is_none());

            let cierre =
                registro_solicitud(&parametros(Pierna::Cierre, modo, "XRPUSDT", "3", "id_c"));
            assert_eq!(cierre["type"], "MARKET");
            assert_eq!(cierre["side"], "SELL");
            assert_eq!(cierre["quantity"], "3");
            assert_eq!(cierre["newClientOrderId"], "id_c");
            assert!(cierre.get("timeInForce").is_none());
            assert!(cierre.get("price").is_none());
            match modo {
                ModoPosicion::UnSentido => {
                    assert!(apertura.get("positionSide").is_none());
                    assert!(cierre.get("positionSide").is_none());
                    assert_eq!(cierre["reduceOnly"], "true");
                }
                ModoPosicion::Cobertura => {
                    assert_eq!(apertura["positionSide"], "LONG");
                    assert_eq!(cierre["positionSide"], "LONG");
                    assert!(cierre.get("reduceOnly").is_none());
                }
            }
        }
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
        assert_eq!(
            cantidad_orden(&reglas, "2.00", "7"),
            Ok((34, "2.04".to_owned()))
        );
        assert_eq!(
            cantidad_orden(&reglas, "2.00", "6.936"),
            Ok((34, "2.04".to_owned()))
        );
        assert_eq!(
            cantidad_orden(&reglas, "2.00", "6.935999999999"),
            Ok((33, "2.04".to_owned()))
        );
        assert_eq!(
            cantidad_orden(&reglas, "2.00", "10"),
            Ok((49, "2.04".to_owned()))
        );
        assert!(cantidad_orden(&reglas, "2.00", "10.000000000001").is_err());
        assert!(cantidad_orden(&reglas, "2.00", "4.00").is_err());
        assert!(cantidad_orden(&reglas, "3.00", "5.00").is_err());
        assert!(cantidad_orden(&reglas, "0", "7").is_err());
        assert!(cantidad_orden(&reglas, "1.111", "7").is_err());
        assert!(cantidad_orden(&reglas, "10.01", "7").is_err());
        assert_eq!(
            cantidad_orden(&reglas, "9.99", "10"),
            Ok((10, "10".to_owned()))
        );

        assert_eq!(validar_nocional("10.000000000000"), Ok(10_000_000_000_000));
        assert!(validar_nocional("9.9999999999999").is_err());
        assert!(validar_nocional("NaN").is_err());
        assert!(validar_nocional("0").is_err());
    }

    #[test]
    fn maniobra_llenado_parcial_respeta_lote_de_mercado() {
        let mut reglas = reglas_xrp();
        assert!(reglas.valida_cantidad_mercado(1));
        reglas.mercado.minimo = 2;
        assert!(cantidad_orden(&reglas, "2", "7").is_err());
        reglas.mercado.paso = 2;
        reglas.mercado.minimo = 1;
        assert!(cantidad_orden(&reglas, "2", "7").is_err());

        reglas.lote.paso = 2;
        reglas.lote.minimo = 2;
        reglas.mercado.minimo = 2;
        reglas.mercado.maximo = 27;
        assert_eq!(
            cantidad_orden(&reglas, "2.00", "10.00"),
            Ok((26, "2.04".to_owned()))
        );
        assert!((2..=26)
            .step_by(2)
            .all(|q| reglas.valida_cantidad_mercado(q)));
        assert!(!reglas.valida_cantidad_mercado(1));
        assert!(!reglas.valida_cantidad_mercado(27));
        assert!(!reglas.valida_cantidad_mercado(28));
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
        let mut info = exchange_info_xrp();
        let reglas = reglas_simbolo(&info, "XRPUSDT").expect("filtros validos");
        assert_eq!(reglas.decimales, 1);
        assert_eq!(reglas.lote.paso, 1);
        assert_eq!(reglas.mercado.maximo, 2_000_000);
        assert_eq!(reglas.precio_decimales, 2);
        assert_eq!(reglas.precio.paso, 1);
        assert_eq!(reglas.nocional_minimo, 5_000_000_000_000);
        assert_eq!(precio_ticker(&json!({"price": "2.010000"})), Ok("2.010000"));
        assert!(precio_ticker(&json!({"price": "Infinity"})).is_err());
        assert!(reglas_simbolo(&info, "USDTUSDM").is_err());

        info["symbols"][0]["filters"][2]["tickSize"] = json!("0");
        assert!(reglas_simbolo(&info, "XRPUSDT").is_err());
        let mut info = exchange_info_xrp();
        info["symbols"][0]["filters"][1]["filterType"] = json!("DESCONOCIDO");
        assert!(reglas_simbolo(&info, "XRPUSDT").is_err());
        let mut info = exchange_info_xrp();
        info["symbols"][0]["quoteAsset"] = json!("USDC");
        assert!(reglas_simbolo(&info, "XRPUSDT").is_err());
    }

    #[test]
    fn maniobra_largo_observado_por_modo() {
        let one_way = r#"[{"symbol":"XRPUSDT","positionAmt":"3.5","positionSide":"BOTH"}]"#;
        assert_eq!(
            largo_observado(one_way, "XRPUSDT", ModoPosicion::UnSentido, 1),
            Ok((35, false))
        );
        let corto = r#"[{"symbol":"XRPUSDT","positionAmt":"-1.0","positionSide":"BOTH"}]"#;
        assert_eq!(
            largo_observado(corto, "XRPUSDT", ModoPosicion::UnSentido, 1),
            Ok((0, true))
        );
        let hedge = r#"[{"symbol":"XRPUSDT","positionAmt":"2.0","positionSide":"LONG"},{"symbol":"XRPUSDT","positionAmt":"0","positionSide":"SHORT"}]"#;
        assert_eq!(
            largo_observado(hedge, "XRPUSDT", ModoPosicion::Cobertura, 1),
            Ok((20, false))
        );
        assert!(largo_observado(hedge, "BTCUSDT", ModoPosicion::Cobertura, 1).is_err());
        assert!(largo_observado("[]", "XRPUSDT", ModoPosicion::UnSentido, 1).is_err());
        assert!(largo_observado(one_way, "XRPUSDT", ModoPosicion::Cobertura, 1).is_err());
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
        let ruta = env::temp_dir().join(format!("tg_maniobra_{nombre}_{}", uuid::Uuid::now_v7()));
        fs::create_dir(&ruta).expect("carpeta de prueba");
        ruta
    }

    #[test]
    fn maniobra_reclamo_unico_antes_de_ordenes() {
        let carpeta = carpeta_prueba("reclamo");
        assert!(reclamar_salida(&carpeta, NOMBRE_RECLAMO).is_ok());
        // Segunda ejecucion (otra hora, mismo proceso o concurrente): aborta.
        assert!(reclamar_salida(&carpeta, NOMBRE_RECLAMO).is_err());
        let otra = carpeta_prueba("ocupada");
        fs::write(otra.join("aconf_cuenta_010203.json"), "{}").expect("captura previa");
        assert!(reclamar_salida(&otra, NOMBRE_RECLAMO).is_err());
        let _ = fs::remove_dir_all(&carpeta);
        let _ = fs::remove_dir_all(&otra);
    }

    #[test]
    fn maniobra_nombres_y_escritura_segura() -> Result<(), chrono::ParseError> {
        let hora = DateTime::parse_from_rfc3339("2026-12-10T23:41:05Z")?.with_timezone(&Utc);
        assert_eq!(
            nombre_hhmm("maniobra_f1_orden", hora),
            "maniobra_f1_orden_2341.json"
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
            args(&[
                "reconexion",
                "--autorizacion",
                "permiso.json",
                "--salida",
                "x"
            ]),
            Ok((Comando::Reconexion { .. }, _))
        ));
        assert!(args(&["reconexion", "extra", "--salida", "x"]).is_err());
        assert!(args(&["reconexion", "--salida"]).is_err());
    }

    fn permiso_prueba() -> (Value, DateTime<Utc>) {
        let ahora = "2026-12-10T23:00:00Z"
            .parse::<DateTime<Utc>>()
            .expect("fecha fija");
        let permiso = json!({
            "entorno": "testnet",
            "cuenta_sha256": format!("{:x}", Sha256::digest(b"llave-de-prueba")),
            "simbolo": "XRPUSDT",
            "nocional_usdt": "6.00",
            "inicio_utc": "2026-12-10T22:00:00Z",
            "fin_utc": "2026-12-11T00:00:00Z",
            "autoriza_maniobra_y_reconexion": true,
            "simbolo_aislado_del_bot": true,
        });
        (permiso, ahora)
    }

    #[test]
    fn maniobra_requiere_permiso_vigente_fijado_y_de_la_cuenta() {
        let (mut permiso, ahora) = permiso_prueba();
        let bytes = permiso.to_string().into_bytes();
        let huella = format!("{:x}", Sha256::digest(&bytes));
        assert!(validar_autorizacion(&bytes, &huella, "llave-de-prueba", ahora).is_ok());
        assert!(validar_autorizacion(&bytes, "otra-huella", "llave-de-prueba", ahora).is_err());
        assert!(validar_autorizacion(&bytes, &huella, "otra-llave", ahora).is_err());
        let vencida = ahora + chrono::Duration::hours(1);
        assert!(validar_autorizacion(&bytes, &huella, "llave-de-prueba", vencida).is_err());
        permiso["autoriza_maniobra_y_reconexion"] = json!(false);
        let bytes = permiso.to_string().into_bytes();
        let huella = format!("{:x}", Sha256::digest(&bytes));
        assert!(validar_autorizacion(&bytes, &huella, "llave-de-prueba", ahora).is_err());
    }

    #[test]
    fn maniobra_reclama_una_vez_por_permiso_y_concilia_antes_de_reconectar() {
        let (permiso, ahora) = permiso_prueba();
        let bytes = permiso.to_string().into_bytes();
        let huella = format!("{:x}", Sha256::digest(&bytes));
        let permiso = validar_autorizacion(&bytes, &huella, "llave-de-prueba", ahora)
            .expect("autorizacion valida");
        let raiz = carpeta_prueba("persistencia");
        let salidas = [raiz.join("a"), raiz.join("b")];
        for salida in &salidas {
            fs::create_dir(salida).expect("salida de prueba");
        }
        let estado = EstadoManiobra::nuevo(&raiz, &permiso);
        let barrera = std::sync::Barrier::new(2);
        let aciertos = std::thread::scope(|scope| {
            let a = scope.spawn(|| {
                barrera.wait();
                estado.reservar(&salidas[0], "id-a", "id-c").is_ok()
            });
            barrera.wait();
            let b = estado.reservar(&salidas[1], "id-b", "id-d").is_ok();
            [a.join().expect("hilo de prueba"), b]
        });
        assert_ne!(aciertos[0], aciertos[1]);
        let ganador = usize::from(aciertos[1]);
        let restaurado = EstadoManiobra::nuevo(&raiz, &permiso);
        assert!(restaurado
            .reservar(&salidas[1 - ganador], "nuevo-a", "nuevo-c")
            .is_err());
        assert!(restaurado.validar_cierre(&salidas[ganador]).is_err());
        assert!(restaurado.marcar_cierre().is_ok());
        assert!(restaurado.validar_cierre(&salidas[1 - ganador]).is_err());
        assert!(restaurado.validar_cierre(&salidas[ganador]).is_ok());
        assert!(restaurado.reclamar_reconexion(&salidas[ganador]).is_ok());
        assert!(restaurado.reclamar_reconexion(&salidas[ganador]).is_err());
        assert!(restaurado.liberar().is_ok());
        assert!(restaurado
            .reservar(&salidas[1 - ganador], "nuevo-a", "nuevo-c")
            .is_err());
        fs::remove_dir_all(&raiz).expect("retirar carpeta de prueba");
    }

    #[test]
    fn el_permiso_de_f2_vale_para_un_corte_y_para_ninguna_orden() {
        let (mut permiso, ahora) = permiso_prueba();
        let leer = |v: &Value| {
            let bytes = v.to_string().into_bytes();
            let huella = format!("{:x}", Sha256::digest(&bytes));
            validar_autorizacion(&bytes, &huella, "llave-de-prueba", ahora)
        };
        let de_f1 = leer(&permiso).expect("permiso de F1");
        assert!(exigir_permiso_de_ordenes(&de_f1.permiso).is_ok());
        permiso["solo_corte"] = json!(true);
        let de_f2 = leer(&permiso).expect("permiso de F2");
        assert!(exigir_permiso_de_ordenes(&de_f2.permiso).is_err());

        let raiz = carpeta_prueba("solo_corte");
        let (a, b) = (raiz.join("a"), raiz.join("b"));
        fs::create_dir(&a).expect("salida a");
        fs::create_dir(&b).expect("salida b");
        let f1 = EstadoManiobra::nuevo(&raiz, &de_f1);
        assert!(
            f1.validar_cierre(&a).is_err(),
            "F1 sigue pidiendo la maniobra"
        );
        let f2 = EstadoManiobra::nuevo(&raiz, &de_f2);
        f2.reservar_corte(&a).expect("primer intento");
        f2.reservar_corte(&a).expect("repetir antes de pedirlo");
        assert!(f2.reservar_corte(&b).is_err(), "otra carpeta");
        assert!(
            f1.reservar(&b, "id-a", "id-c").is_err(),
            "la cuenta esta ocupada"
        );
        f2.validar_cierre(&a).expect("listo para el corte");
        f2.reclamar_reconexion(&a).expect("el corte");
        assert!(f2.reclamar_reconexion(&a).is_err());
        f2.liberar().expect("cuenta libre");
        assert!(f2.reservar_corte(&a).is_err(), "un permiso, un corte");
        fs::remove_dir_all(&raiz).expect("retirar carpeta de prueba");
    }

    #[test]
    fn maniobra_recupera_preparacion_y_conserva_intento_tras_liberar() {
        let (permiso, ahora) = permiso_prueba();
        let bytes = permiso.to_string().into_bytes();
        let huella = format!("{:x}", Sha256::digest(&bytes));
        let permiso = validar_autorizacion(&bytes, &huella, "llave-de-prueba", ahora)
            .expect("autorizacion valida");
        let raiz = carpeta_prueba("preparacion_interrumpida");
        let estado = EstadoManiobra::nuevo(&raiz, &permiso);
        fs::create_dir_all(&estado.autorizacion).expect("directorio de estado");
        fs::write(estado.autorizacion.join("reserva.preparando"), b"{")
            .expect("simular escritura interrumpida");
        estado
            .preparar_reserva("salida anterior", "viejo-a", "viejo-c")
            .expect("retomar preparacion interrumpida");
        assert!(!estado.cuenta.join("activa").exists());
        assert!(!estado.autorizacion.join("apertura-intentada").exists());

        let salida = raiz.join("salida");
        fs::create_dir(&salida).expect("salida de prueba");
        estado
            .reservar(&salida, "nuevo-a", "nuevo-c")
            .expect("publicar intento despues del reinicio");
        let reserva: Value = serde_json::from_slice(
            &fs::read(estado.autorizacion.join("reserva.json")).expect("reserva durable"),
        )
        .expect("reserva JSON");
        assert_eq!(reserva["id_apertura"], "nuevo-a");
        assert_eq!(reserva["id_cierre"], "nuevo-c");
        assert_eq!(
            fs::read(estado.cuenta.join("activa"))
                .expect("reclamo activo")
                .as_slice(),
            huella.as_bytes()
        );
        estado.liberar().expect("liberar cuenta conciliada");
        assert!(!estado.cuenta.join("activa").exists());
        assert_eq!(
            fs::read(estado.autorizacion.join("apertura-intentada"))
                .expect("intento persistente")
                .as_slice(),
            huella.as_bytes()
        );
        assert!(estado.reservar(&salida, "otro-a", "otro-c").is_err());
        fs::remove_dir_all(&raiz).expect("retirar carpeta de prueba");
    }

    #[test]
    fn reconexion_valida_respuesta_sin_datos() {
        assert!(cierre_stream_confirmado(Some(200), Some(" ")));
        assert!(cierre_stream_confirmado(Some(200), Some("{}")));
        assert!(!cierre_stream_confirmado(Some(200), Some("<html>")));
        assert!(!cierre_stream_confirmado(Some(200), Some(r#"{"code":-1}"#)));
        assert!(!cierre_stream_confirmado(Some(200), None));
        assert!(!cierre_stream_confirmado(Some(503), Some("{}")));
        let (_, ahora) = permiso_prueba();
        assert!(!hay_tiempo_para_reconexion(ahora, ahora));
        assert!(hay_tiempo_para_reconexion(
            ahora,
            ahora + chrono::Duration::minutes(1)
        ));
    }

    #[test]
    fn reconexion_rechaza_ventana_segun_hora_servidor() {
        let (_, ahora) = permiso_prueba();
        let fin = ahora + chrono::Duration::minutes(1);
        let servidor_ms = u64::try_from(fin.timestamp_millis()).expect("hora positiva");
        let referencia =
            hora_conservadora(ahora, servidor_ms, Duration::from_millis(1)).expect("hora valida");
        assert!(!hay_tiempo_para_reconexion(referencia, fin));
        let servidor_ms = u64::try_from(ahora.timestamp_millis()).expect("hora positiva");
        let referencia =
            hora_conservadora(ahora, servidor_ms, Duration::from_secs(1)).expect("hora valida");
        assert!(hay_tiempo_para_reconexion(referencia, fin));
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
        let validar = |pareja: &ParejaAconf8, apertura, cierre| {
            validar_aconf8(
                pareja,
                "XRPUSDT",
                apertura,
                cierre,
                ModoPosicion::UnSentido,
                1,
                Some(35),
            )
        };
        let buena = ParejaAconf8 {
            t_cuenta: 1_000,
            t_indice: 1_040,
            cuenta: r#"{"multiAssetsMargin":true,"positions":[{"symbol":"XRPUSDT","positionSide":"BOTH","positionAmt":"3.5"}]}"#.to_owned(),
        };
        let (resumen, fallos) = validar(&buena, Some(900), Some(1_200));
        assert!(fallos.is_empty());
        assert_eq!(resumen["diferencia_ms"], 40);
        assert_eq!(resumen["en_ventana_apertura_cierre"], true);
        let (_, fallos) = validar(&buena, Some(1_010), Some(1_200));
        assert_eq!(fallos.len(), 1);
        let (_, fallos) = validar(&buena, Some(900), None);
        assert_eq!(fallos.len(), 1);
        let mala = ParejaAconf8 {
            t_cuenta: 1_000,
            t_indice: 1_040,
            cuenta: r#"{"multiAssetsMargin":false,"positions":[{"symbol":"XRPUSDT","positionSide":"BOTH","positionAmt":"0"}]}"#.to_owned(),
        };
        let (_, fallos) = validar(&mala, Some(900), Some(1_200));
        assert_eq!(fallos.len(), 2);
        for invalida in ["NaN", "-3.5", "3.6"] {
            let captura = ParejaAconf8 {
                cuenta: buena.cuenta.replace("3.5", invalida),
                ..buena
            };
            let (_, fallos) = validar(&captura, Some(900), Some(1_200));
            assert_eq!(fallos.len(), 1);
        }
        assert_eq!(
            hora_orden(r#"{"updateTime":1234,"executedQty":"3.5"}"#),
            Some(1234)
        );
        assert_eq!(codigo_binance(r#"{"code":-2013,"msg":"x"}"#), Some(-2013));
    }
}
