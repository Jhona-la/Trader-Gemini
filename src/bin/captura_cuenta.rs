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
}

const CONSULTAS_TODO: &[Consulta] = &[
    Consulta::Cuenta,
    Consulta::Posiciones,
    Consulta::Ordenes,
    Consulta::Indice,
];
const STREAM_INDICE: &str = "!assetIndex@arr";
const NOMBRE_STREAM: &str = "stream-indice";
const USO: &str = "Uso: captura_cuenta <cuenta|posiciones|ordenes|indice|stream-indice SEGUNDOS|todo> --salida CARPETA";

fn argumentos() -> Resultado<(Comando, PathBuf)> {
    let mut args = env::args_os().skip(1);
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
}
