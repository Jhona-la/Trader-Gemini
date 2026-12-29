use super::*;
use serde_json::json;
use std::collections::BTreeSet;

const DIA: u64 = 86_400_000;
pub(super) const MAXIMO: u64 = 25 * 3_600_000;
// Reservar la mitad superior para los demás clientes de la IP.
const UMBRAL: u64 = 1200;
// A un punto por segundo, hora y cuarto: con doscientos contratos hacen falta unos 2.300.
const PRESUPUESTO: u64 = 4500;
// Sólo se pregunta: si no contesta, se puede volver a preguntar lo mismo. Testnet deja sin contestar una de cada muchas.
const INTENTOS: usize = 4;
const NO_CONTESTA: [&str; 4] = [
    "Fallo de transporte del dia.",
    "HTTP 408: captura detenida.",
    "HTTP 5xx: captura detenida.",
    "Pagina cortada.",
];
const LIMITE: usize = 1000;
const TRATOS: &str = "/fapi/v1/userTrades";
const ORDENES: &str = "/fapi/v1/allOrders";
const INGRESOS: &str = "/fapi/v1/income";
const TASAS: &str = "/fapi/v1/fundingRate";

struct Lector<'a> {
    http: reqwest::Client,
    base: &'a str,
    par: &'a Credenciales,
    puntos: u64,
    usados: u64,
    pausa: Duration,
    reloj: Option<(u64, Instant)>,
}

impl<'a> Lector<'a> {
    fn nuevo(par: &'a Credenciales) -> Resultado<Self> {
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(PERIODO_SINCRONIZACION)
            .build()
            .map_err(|_| "No se pudo construir el lector del dia.")?;
        Ok(Self {
            http,
            base: BINANCE_TESTNET_URL,
            par,
            puntos: 0,
            usados: 0,
            reloj: None,
            pausa: Duration::from_secs(1),
        })
    }

    async fn pedir(
        &mut self,
        ruta: &str,
        parametros: &str,
        peso: u32,
        privada: bool,
    ) -> Resultado<Value> {
        let mut intento = 1;
        loop {
            match self.una(ruta, parametros, peso, privada).await {
                Err(motivo) if NO_CONTESTA.contains(&motivo) && intento < INTENTOS => {
                    tokio::time::sleep(self.pausa * 10).await;
                    intento += 1;
                }
                r => return r,
            }
        }
    }

    async fn una(
        &mut self,
        ruta: &str,
        parametros: &str,
        peso: u32,
        privada: bool,
    ) -> Resultado<Value> {
        if self.puntos + u64::from(peso) > PRESUPUESTO {
            return Err("Presupuesto del dia agotado, paquete sin publicar.");
        }
        if self.usados + u64::from(peso) > UMBRAL {
            return Err("Reserva de IP alcanzada.");
        }
        self.puntos += u64::from(peso);
        tokio::time::sleep(self.pausa * peso).await;
        let mut url = format!("{}{ruta}", self.base);
        let mut firma = [0; 64];
        let mut privados = vec![self.par.llave.as_str(), self.par.secreto.as_str()];
        if privada {
            let (hora, inicio) = self.reloj.ok_or("Falta sincronizar la hora.")?;
            let instante = u128::from(hora) + inicio.elapsed().as_millis();
            let carga = format!("{parametros}&timestamp={instante}");
            sign_payload_to_buffer(&carga, &self.par.secreto, &mut firma);
            let texto = std::str::from_utf8(&firma).map_err(|_| "Firma invalida.")?;
            privados.push(texto);
            url.push_str(&format!("?{carga}&signature={texto}"));
        } else if !parametros.is_empty() {
            url.push_str(&format!("?{parametros}"));
        }
        let mut solicitud = self.http.get(url);
        if privada {
            solicitud = solicitud.header("X-MBX-APIKEY", self.par.llave.as_str());
        }
        // Si el transporte falla, el servidor aún pudo cobrar la petición.
        self.usados += u64::from(peso);
        let respuesta = solicitud.send().await.map_err(|_| NO_CONTESTA[0])?;
        let estado = respuesta.status().as_u16();
        if matches!(estado, 408 | 500..=599) {
            if let Some(n) = respuesta
                .headers()
                .get("x-mbx-used-weight-1m")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u32>().ok())
            {
                self.usados = self.usados.max(u64::from(n));
            }
            if self.usados >= UMBRAL {
                return Err("Reserva de IP alcanzada.");
            }
        }
        match estado {
            200 => (),
            408 => return Err(NO_CONTESTA[1]),
            429 => return Err("HTTP 429: limite compartido, captura detenida sin reintentar."),
            418 => return Err("HTTP 418: IP bloqueada, captura detenida."),
            500..=599 => return Err(NO_CONTESTA[2]),
            _ => return Err("GET del dia rechazado, paquete sin publicar."),
        }
        self.usados = respuesta
            .headers()
            .get("x-mbx-used-weight-1m")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u32>().ok())
            .map(u64::from)
            .ok_or("Consumo de IP desconocido.")?;
        if self.usados >= UMBRAL {
            return Err("Reserva de IP alcanzada.");
        }
        let mut respuesta = respuesta;
        let mut bytes = Vec::new();
        while let Some(bloque) = respuesta.chunk().await.map_err(|_| NO_CONTESTA[3])? {
            if bytes.len() + bloque.len() > 32 * 1024 * 1024 {
                return Err("Pagina excesiva.");
            }
            bytes.extend_from_slice(&bloque);
        }
        let texto = std::str::from_utf8(&bytes).map_err(|_| "Pagina sin UTF-8.")?;
        filtrar_salida(texto, &privados)?;
        serde_json::from_str(texto).map_err(|_| "Pagina JSON incompleta.")
    }

    async fn serie(
        &mut self,
        ruta: &str,
        clave: &str,
        desde: u64,
        hasta: u64,
        carpeta: &Path,
        indice: &mut Value,
    ) -> Resultado<()> {
        let nombre = format!("{}-{clave}", ruta.rsplit('/').next().ok_or(USO)?);
        let mut ultima_hora = desde;
        let mut previo: Option<u64> = None;
        let mut vistos = BTreeSet::new();
        let mut paginas = Vec::new();
        let fechas = format!("startTime={desde}&endTime={hasta}");
        let mut cursor = fechas.clone();
        loop {
            let (consulta, peso, privada) = match ruta {
                INGRESOS => (
                    format!("incomeType={clave}&{fechas}&page={}", paginas.len() + 1),
                    30,
                    true,
                ),
                TASAS => (format!("symbol={clave}&{fechas}"), 1, false),
                TRATOS | ORDENES => (format!("symbol={clave}&{cursor}"), 5, true),
                _ => return Err(USO),
            };
            let datos = self
                .pedir(ruta, &format!("{consulta}&limit=1000"), peso, privada)
                .await
                .map_err(|motivo| {
                    // Solo nombre ya filtrado, número y motivo estático.
                    let _ = writeln!(
                        io::stderr().lock(),
                        "{nombre}, página {}: {motivo}",
                        paginas.len() + 1
                    );
                    motivo
                })?;
            let filas = datos
                .as_array()
                .filter(|f| f.len() <= LIMITE)
                .ok_or("Pagina invalida.")?;
            let mut fin = filas.len() < LIMITE;
            let mut guardadas = Vec::new();
            for fila in filas {
                let campo = if ruta == TASAS { "fundingTime" } else { "time" };
                let hora = fila[campo].as_u64().ok_or("Fila sin hora.")?;
                if ruta == INGRESOS {
                    if fila["incomeType"] != clave
                        || !vistos.insert(fila["tranId"].as_i64().ok_or("Sin tranId.")?)
                    {
                        return Err("Ingreso ajeno o duplicado.");
                    }
                } else if fila["symbol"] != clave {
                    return Err("Simbolo ajeno a la pagina.");
                }
                if ruta == TRATOS || ruta == ORDENES {
                    let campo = if ruta == TRATOS { "id" } else { "orderId" };
                    let id = fila[campo].as_u64().ok_or("Falta identificador.")?;
                    if previo.is_some_and(|p| id <= p) {
                        return Err("Identificador repetido o desordenado.");
                    }
                    if hora < ultima_hora {
                        return Err("Hora regresiva en serie por identificador.");
                    }
                    ultima_hora = hora;
                    previo = Some(id);
                    if hora > hasta && !paginas.is_empty() {
                        fin = true;
                        continue;
                    }
                }
                if !(desde..=hasta).contains(&hora) {
                    return Err("Hora ajena al tramo.");
                }
                guardadas.push(fila);
            }
            let archivo = format!("{nombre}-{}.json", paginas.len() + 1);
            let bytes = serde_json::to_vec(&guardadas).map_err(|_| "Pagina no serializable.")?;
            escribir_nuevo(&carpeta.join(archivo), &bytes)?;
            paginas.push(
                json!({"filas":guardadas.len(),"sha256":format!("{:x}",Sha256::digest(&bytes))}),
            );
            if fin {
                break;
            }
            match ruta {
                TASAS => return Err("Demasiadas tasas en un dia."),
                INGRESOS => (),
                _ => {
                    let siguiente = previo
                        .and_then(|i| i.checked_add(1))
                        .ok_or("Cursor agotado.")?;
                    let parametro = if ruta == TRATOS { "fromId" } else { "orderId" };
                    cursor = format!("{parametro}={siguiente}");
                }
            }
        }
        indice[nombre.as_str()] = Value::Array(paginas);
        Ok(())
    }
}

fn local(carpeta: &Path, nombre: &str) -> Resultado<Value> {
    let bytes = fs::read(carpeta.join(nombre))
        .map_err(|_| "Falta contexto.json, inicial.json o cierre.json.")?;
    serde_json::from_slice(&bytes).map_err(|_| "Contexto o foto invalida.")
}

pub(super) async fn capturar(
    carpeta: &Path,
    desde: u64,
    hasta: u64,
    par: &Credenciales,
) -> Resultado<()> {
    let mut lector = Lector::nuevo(par)?;
    let resultado = paquete(carpeta, desde, hasta, &mut lector).await;
    eprintln!("Peso reservado para el dia: {} puntos.", lector.puntos);
    resultado
}

async fn paquete(carpeta: &Path, desde: u64, hasta: u64, lector: &mut Lector<'_>) -> Resultado<()> {
    let destino = carpeta.join("paquete");
    if destino.try_exists().map_err(|_| "Destino inaccesible.")? {
        return Err("Ya existe un paquete.");
    }
    let cero = desde / DIA * DIA;
    let fin = cero
        .checked_add(DIA)
        .ok_or(USO)?
        .max(hasta.checked_add(1).ok_or(USO)?);
    if desde == 0 || hasta <= desde || hasta - desde > MAXIMO {
        return Err(USO);
    }
    let mut datos = local(carpeta, "contexto.json")?;
    let cuenta = format!("{:x}", Sha256::digest(lector.par.llave.as_bytes()));
    if datos["cuenta"] != cuenta || datos["empieza"]["hora"] != desde {
        return Err("Cuenta u hora del motor incorrecta.");
    }
    let mut contratos = BTreeSet::new();
    for elemento in datos["catalogo"].as_array().ok_or("Falta catalogo.")? {
        let simbolo = elemento
            .as_str()
            .filter(|s| simbolo_valido(s))
            .ok_or("Simbolo invalido.")?;
        if !contratos.insert(simbolo.to_owned()) {
            return Err("Simbolo repetido.");
        }
    }
    if contratos.is_empty() {
        return Err("Catalogo vacio.");
    }
    for (nombre, hora) in [("inicial", desde), ("cierre", hasta)] {
        let foto = local(carpeta, &format!("{nombre}.json"))?;
        if foto["cuenta"] != cuenta || foto["hora"] != hora || !foto["posiciones"].is_array() {
            return Err("Foto de otra cuenta, incompleta o desfasada.");
        }
        if nombre == "inicial" {
            let mut abiertas = 0usize;
            for campo in ["ordenes", "condicionales"] {
                for orden in foto[campo].as_array().ok_or("Faltan ordenes iniciales.")? {
                    if contratos.contains(nombre_seguro(orden, "symbol")?) {
                        abiertas += 1;
                    }
                }
            }
            datos["empieza"]["abiertas"] = json!(abiertas);
        }
        datos[nombre] = json!({"hora":hora,"positions":foto["posiciones"]});
    }
    filtrar_salida(
        &datos.to_string(),
        &[&lector.par.llave, &lector.par.secreto],
    )?;
    let ahora = lector.pedir("/fapi/v1/time", "", 1, false).await?["serverTime"]
        .as_u64()
        .ok_or("Sin hora.")?;
    if ahora < fin || ahora - desde > 89 * DIA {
        return Err("Dia abierto o fuera de historial.");
    }
    lector.reloj = Some((ahora, Instant::now()));
    let temporal = carpeta.join(format!(".parcial-{}", uuid::Uuid::now_v7()));
    fs::create_dir(&temporal).map_err(|_| "No se pudo reservar el paquete.")?;
    let mut indice = json!({});
    for simbolo in contratos {
        for ruta in [TRATOS, ORDENES] {
            lector
                .serie(ruta, &simbolo, desde + 1, hasta, &temporal, &mut indice)
                .await?;
        }
        lector
            .serie(TASAS, &simbolo, cero, fin - 1, &temporal, &mut indice)
            .await?;
    }
    for tipo in ["FUNDING_FEE", "COMMISSION"] {
        lector
            .serie(INGRESOS, tipo, desde + 1, hasta, &temporal, &mut indice)
            .await?;
    }
    datos["paginas"] = indice;
    datos["completo"] = json!(true);
    let manifiesto = datos.to_string();
    filtrar_salida(&manifiesto, &[&lector.par.llave, &lector.par.secreto])?;
    escribir_nuevo(&temporal.join("corte.json"), manifiesto.as_bytes())?;
    let huella = format!("{:x}", Sha256::digest(manifiesto.as_bytes()));
    escribir_nuevo(&temporal.join("corte.sha256"), huella.as_bytes())?;
    sincronizar_directorio(&temporal)?;
    fs::rename(temporal, destino).map_err(|_| "No se pudo publicar el paquete.")?;
    sincronizar_directorio(carpeta)
}

fn sincronizar_directorio(_ruta: &Path) -> Resultado<()> {
    #[cfg(unix)]
    fs::File::open(_ruta)
        .and_then(|f| f.sync_all())
        .map_err(|_| "No se pudo confirmar la persistencia del directorio.")?;
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    #[test]
    fn opcion_aislada() {
        let leer = |s: &str| argumentos_de(s.split_whitespace().map(std::ffi::OsString::from));
        assert!(matches!(
            leer("--dia 1 2 carpeta"),
            Ok((Comando::Dia { desde: 1, hasta: 2 }, _))
        ));
        for horas in [23, 25] {
            assert!(leer(&format!(
                "--dia 86400000 {} carpeta",
                DIA + horas * 3_600_000u64
            ))
            .is_ok());
        }
        for caso in [
            "--dia 2 1 carpeta",
            "--dia 0 2 carpeta",
            "--dia 1 90000002 carpeta",
            "--dia 1 2 carpeta maniobra",
            "--dia 1 2",
        ] {
            assert!(leer(caso).is_err());
        }
        assert!(validar_testnet(Some("false"), BINANCE_TESTNET_URL).is_err());
        assert!(validar_testnet(Some("true"), "https://otro.invalid").is_err());
    }

    // El servidor solo existe en pruebas. Los identificadores impares dejan huecos.
    async fn ensayo(fallo: u16) -> (Resultado<()>, PathBuf, u64, usize) {
        let carpeta = env::temp_dir().join(format!("dia-{}", uuid::Uuid::now_v7()));
        fs::create_dir(&carpeta).unwrap();
        let par = Credenciales {
            llave: "llave-simulada".into(),
            secreto: "secreto-simulado".into(),
        };
        let cuenta = format!("{:x}", Sha256::digest(par.llave.as_bytes()));
        let desde = DIA + 1000;
        let hasta = DIA + 48_540_000;
        let contexto = json!({"cuenta":cuenta,"inicio":DIA,"catalogo":["XYZUSDT"],
            "empieza":{"dia":"1970-01-02","hora":desde,"base":900,"frenada":false}});
        fs::write(carpeta.join("contexto.json"), contexto.to_string()).unwrap();
        for (nombre, hora) in [("inicial.json", desde), ("cierre.json", hasta)] {
            let foto = json!({"cuenta":cuenta,"hora":hora,"posiciones":[],"ordenes":[],"condicionales":[]});
            fs::write(carpeta.join(nombre), foto.to_string()).unwrap();
        }
        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", oyente.local_addr().unwrap());
        let (terminar, mut fin) = tokio::sync::oneshot::channel::<()>();
        let servidor = tokio::spawn(async move {
            let mut total = 0;
            let mut tratos = 0;
            let mut ordenes = 0;
            let mut comisiones = 0;
            let mut caidas = 0;
            loop {
                let canal = tokio::select! {
                    _ = &mut fin => break,
                    conexion = oyente.accept() => conexion.unwrap().0,
                };
                let mut lector = BufReader::new(canal);
                let mut ruta = String::new();
                lector.read_line(&mut ruta).await.unwrap();
                assert!(ruta.starts_with("GET /fapi/v1/"));
                let mut llave = false;
                loop {
                    let mut linea = String::new();
                    assert_ne!(lector.read_line(&mut linea).await.unwrap(), 0);
                    if linea == "\r\n" {
                        break;
                    }
                    llave |= linea.to_ascii_lowercase().starts_with("x-mbx-apikey:");
                }
                total += 1;
                let publica = ruta.contains("/time") || ruta.contains(TASAS);
                assert_eq!(llave, !publica);
                assert_eq!(ruta.contains("signature="), !publica);
                let mut estado = 200;
                let mut corta = false;
                let cuerpo = if ruta.contains("/time") {
                    json!({"serverTime":2*DIA})
                } else if ruta.contains(TASAS) {
                    Value::Array(
                        [0, 8, 16]
                            .into_iter()
                            .map(|h: u64| {
                                json!({"symbol":"XYZUSDT",
                        "fundingTime":DIA+h*3_600_000,"fundingRate":"0.001"})
                            })
                            .collect(),
                    )
                } else if ruta.contains("incomeType=FUNDING_FEE") {
                    json!([])
                } else {
                    let pagina = if ruta.contains(TRATOS) {
                        tratos += 1;
                        let pagina = tratos;
                        // 999: no contesta una vez, y a la siguiente sí
                        if pagina == 2 && ((1..998).contains(&fallo) || fallo == 1408)
                            || fallo == 999 && pagina == 2 && caidas == 0
                        {
                            corta = fallo == 200;
                            estado = if matches!(fallo, 999 | 1408) {
                                408
                            } else {
                                fallo
                            };
                            (tratos, caidas) = (tratos - 1, caidas + 1);
                        }
                        pagina
                    } else if ruta.contains(ORDENES) {
                        ordenes += 1;
                        ordenes
                    } else {
                        assert!(ruta.contains("incomeType=COMMISSION"));
                        comisiones += 1;
                        assert!(ruta.contains(&format!("page={comisiones}&")));
                        comisiones
                    };
                    assert!(pagina <= 5);
                    let mut inicio = (pagina - 1) * 1000;
                    if !ruta.contains(INGRESOS) {
                        if pagina == 1 {
                            assert!(
                                ruta.contains(&format!("startTime={}&endTime={hasta}&", desde + 1))
                            );
                        } else {
                            let campo = if ruta.contains(TRATOS) {
                                "fromId"
                            } else {
                                "orderId"
                            };
                            assert!(ruta.contains(&format!("{campo}={}&", inicio * 2)));
                            assert!(!ruta.contains("startTime") && !ruta.contains("endTime"));
                        }
                    }
                    // 998: la segunda página repite la primera
                    if fallo == 998 && pagina == 2 {
                        inicio = 0;
                    }
                    Value::Array((inicio..(inicio+1000).min(4000)).map(|i| {
                        let id = 2*i+1;
                        let lado = if i%2==0 {"BUY"} else {"SELL"};
                        let hora = desde+1;
                        if ruta.contains(TRATOS) {
                            json!({"symbol":"XYZUSDT","time":hora,"id":id,"orderId":id,"side":lado,
                                "price":"20","qty":"1","commission":"0.01","commissionAsset":"USDT"})
                        } else if ruta.contains(ORDENES) {
                            json!({"symbol":"XYZUSDT","time":hora,"orderId":id,"side":lado,"executedQty":"1"})
                        } else {
                            json!({"symbol":"XYZUSDT","time":hora,"incomeType":"COMMISSION","asset":"USDT",
                                "tradeId":id.to_string(),"tranId":id,"income":"-0.01"})
                        }
                    }).collect())
                };
                let texto = if fallo == 1001 && ruta.contains(TRATOS) {
                    r#"[{"eco":"llave\u002dsimulada"}]"#.to_owned()
                } else if estado == 200 {
                    cuerpo.to_string()
                } else {
                    "[]".to_owned()
                };
                let longitud = texto.len();
                let usados = if fallo == 1200 || fallo == 1408 && estado == 408 {
                    1201
                } else {
                    total
                };
                let cabecera = format!("HTTP/1.1 {estado} Estado\r\nX-MBX-USED-WEIGHT-1M: {usados}\r\nContent-Length: {longitud}\r\nConnection: close\r\n\r\n");
                let canal = lector.get_mut();
                canal.write_all(cabecera.as_bytes()).await.unwrap();
                let n = if corta { longitud / 2 } else { longitud };
                let _ = canal.write_all(&texto.as_bytes()[..n]).await;
            }
            total
        });
        let mut lector = Lector::nuevo(&par).unwrap();
        lector.base = &base;
        lector.pausa = Duration::ZERO;
        let resultado = paquete(&carpeta, desde, hasta, &mut lector).await;
        let _ = terminar.send(());
        let total = servidor.await.unwrap();
        (resultado, carpeta, lector.puntos, total)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cuatro_mil_en_el_mismo_milisegundo() {
        let (resultado, carpeta, puntos, total) = ensayo(0).await;
        resultado.unwrap();
        assert_eq!((puntos, total), (232, 18));
        let destino = carpeta.join("paquete");
        let corte = local(&destino, "corte.json").unwrap();
        assert_eq!(
            fs::read_to_string(destino.join("corte.sha256")).unwrap(),
            format!(
                "{:x}",
                Sha256::digest(fs::read(destino.join("corte.json")).unwrap())
            )
        );
        assert_eq!(corte["empieza"]["abiertas"], 0);
        for (serie, campo) in [
            ("userTrades-XYZUSDT", "id"),
            ("allOrders-XYZUSDT", "orderId"),
            ("income-COMMISSION", "tranId"),
        ] {
            let mut ids = Vec::new();
            for i in 1..=5 {
                let filas = local(&destino, &format!("{serie}-{i}.json")).unwrap();
                ids.extend(
                    filas
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|f| f[campo].as_u64().unwrap()),
                );
            }
            assert_eq!(ids, (0..4000u64).map(|i| 2 * i + 1).collect::<Vec<_>>());
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn si_no_contesta_nunca_no_se_publica() {
        for (fallo, gastado) in [
            (408, (26, 6)),
            (429, (11, 3)),
            (418, (11, 3)),
            (1408, (11, 3)),
            (200, (26, 6)),
            (500, (26, 6)),
        ] {
            let (resultado, carpeta, puntos, total) = ensayo(fallo).await;
            let motivo = resultado.unwrap_err();
            if fallo == 408 {
                assert!(motivo.contains("408"));
            }
            if fallo == 429 {
                assert!(motivo.contains("429"));
            }
            assert_eq!((puntos, total), gastado);
            assert!(!carpeta.join("paquete").exists());
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn una_pagina_repetida_no_se_publica() {
        let (resultado, carpeta, _, total) = ensayo(998).await;
        assert!(resultado.unwrap_err().contains("repetido"));
        assert_eq!(total, 3);
        assert!(!carpeta.join("paquete").exists());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn un_408_suelto_se_vuelve_a_preguntar() {
        let (resultado, carpeta, puntos, total) = ensayo(999).await;
        resultado.unwrap();
        assert_eq!((puntos, total), (237, 19));
        assert!(carpeta.join("paquete").exists());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reserva_y_eco() {
        for (fallo, peticiones) in [(1200, 1), (1001, 2)] {
            let (resultado, carpeta, _, total) = ensayo(fallo).await;
            let motivo = resultado.unwrap_err();
            assert!(!motivo.contains("simulada"));
            assert_eq!(total, peticiones);
            assert!(!carpeta.join("paquete").exists());
        }
    }
}
