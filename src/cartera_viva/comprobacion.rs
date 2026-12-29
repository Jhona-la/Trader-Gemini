//! Comprobación de estreno. Una sola vista saneada para la persona y el lanzador.
use super::*;
use chrono::{DateTime, Utc};
use execution_engine::{
    colateral_index::{parsear_asset_index_rest, CatalogoColateral},
    execution_evidence::{parse_account_cartera_uso, parse_commission_rates},
};
use serde_json::json;
use strategy_core::{bolsa_abierta, bolsa_cerrada};

#[cfg(test)]
mod pruebas;
mod riesgo;

const HORA: &str = "/fapi/v1/time";
const HORARIO: &str = "/fapi/v1/tradingSchedule";
const ACTIVOS: &str = "/fapi/v1/assetIndex";
const EN_UNO: f64 = 1.12;
/// Con el reloj del PC más lejos que esto de Binance, el programa empezaría y acabaría a otra hora.
const RELOJ_MS: u64 = 2_000;
/// Lo que pesa cada tarifa, con su lectura de la hora, y lo que cabe de lecturas en un minuto antes de la foto.
const TARIFA: usize = 21;
const ANTES_DE_LA_FOTO: usize = 700;
const ND: &str = "N/D";

type DatoLeido<T> = Result<T, &'static str>;
pub type Lectura = Result<(BinanceRateLimits, String), &'static str>;

/// None es pública. Some("") pide toda la cuenta, sin símbolo ni fechas.
pub trait Fuente {
    fn calendario(&self) -> Option<Value> {
        calendario_firmado()
    }
    /// Lo que aguanta siempre, en el lado más cargado, la regla que más crece con 50 dólares: ninguno de
    /// sus 76.978 minutos de 66 días se liquida con el 7,5 por ciento. DICTAMEN_DEL_SALTO, 28 dic 2026.
    fn salto(&self) -> f64 {
        std::env::var_os("TG_CARTERA_SALTO")
            .map_or(0.075, |x| x.to_string_lossy().parse().unwrap_or(f64::NAN))
    }
    fn cesta(&self) -> Value {
        std::env::var_os("TG_CARTERA_CESTA").map_or_else(
            || {
                if std::env::var_os("TG_CARTERA_EMPRESAS").is_some() {
                    Value::Bool(false)
                } else {
                    Value::Null
                }
            },
            |x| {
                serde_json::from_str::<Value>(&x.to_string_lossy())
                    .ok()
                    .filter(Value::is_array)
                    .unwrap_or(Value::Bool(false))
            },
        )
    }
    fn get(&mut self, ruta: &'static str, firma: Option<&str>) -> impl Future<Output = Lectura>;

    fn hora_del_pc(&self) -> i64 {
        Utc::now().timestamp_millis()
    }
}

#[derive(Serialize, Default)]
pub struct Hoja {
    pub lista: bool,
    veredicto: &'static str,
    motivo: String,
    lineas: Vec<String>,
    cuenta: Value,
    monedas: Vec<Value>,
    contratos: Vec<Value>,
    escenarios: Vec<Value>,
}

impl Hoja {
    fn anotar(&mut self, bien: bool, texto: impl AsRef<str>) {
        let grado = if bien { "BIEN" } else { "MAL" };
        self.lineas.push(format!("{grado} {}", texto.as_ref()));
    }

    fn terminar(&mut self) {
        let mut errores = self.lineas.iter().filter_map(|s| s.strip_prefix("MAL "));
        if let Some(primero) = errores.next() {
            self.motivo = primero.to_owned();
            let otros = errores.count();
            if otros > 0 {
                self.motivo
                    .push_str(&format!(" y {otros} comprobaciones más en rojo"));
            }
            self.veredicto = "NO LISTA";
        } else {
            self.lista = true;
            self.veredicto = "LISTA";
            self.motivo =
                "cuenta vacía, uso dedicado declarado y controles de Testnet en verde".into();
        }
    }

    pub fn markdown(&self) -> String {
        let mut md = self.lineas.join("  \n");
        if !self.contratos.is_empty() || !self.monedas.is_empty() {
            let grado = if self.lista { "BIEN" } else { "CUIDADO" };
            md.push_str(&format!(
                "\n\n<details><summary>{grado} Ver cada saldo y contrato</summary>\n\n"
            ));
            for dato in self.monedas.iter().chain(&self.contratos) {
                md.push_str(dato["linea"].as_str().unwrap_or("MAL Falta detalle"));
                md.push_str("  \n");
            }
            md.push_str("\n</details>");
        }
        let grado = if self.lista { "BIEN" } else { "MAL" };
        md.push_str(&format!(
            "\n\n{grado} {} — {}.\n",
            self.veredicto, self.motivo
        ));
        md
    }
}

struct Lector<'a, F> {
    fuente: &'a mut F,
    cupo: Gobernador,
    inicio: Instant,
}

impl<F: Fuente> Lector<'_, F> {
    async fn pedir(&mut self, mut p: Peticion) -> DatoLeido<String> {
        // La conexión sólo la decide captura_cuenta. Tampoco los precios salen de Testnet.
        p.real = false;
        p.prioridad = CallPriority::Lectura;
        if p.firmada {
            p.coste.peso += Peticion::publica(Dato::Hora).coste.peso;
        }
        let reloj = || self.inicio.elapsed().as_millis() as u64;
        let espera = reloj();
        let reserva = loop {
            if let Some(r) = self.cupo.reservar(&p, reloj()) {
                break r;
            }
            if reloj() - espera > 2 * MINUTO_MS {
                return Err("sin cupo para completar la lectura");
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        };
        let leido = self
            .fuente
            .get(p.ruta, p.firmada.then_some(p.consulta.as_str()))
            .await;
        let fin = match &leido {
            Ok((uso, _)) => Desenlace::Respuesta(*uso),
            Err(_) => Desenlace::SinRespuesta,
        };
        self.cupo.puerta.cerrar(reserva, fin, reloj());
        // Un fallo de transporte (incluidos límites) termina la ronda sin insistir.
        leido.map(|(_, s)| s).map_err(|_| p.ruta)
    }

    async fn privada(&mut self, ruta: &'static str, consulta: String) -> DatoLeido<String> {
        let p = Peticion::privada(Metodo::Get, ruta, consulta)
            .map_err(|_| "peso de lectura desconocido")?;
        self.pedir(p).await
    }

    async fn publica(&mut self, ruta: &'static str) -> DatoLeido<Value> {
        let p = match ruta {
            INFO => Peticion::publica(Dato::Catalogo),
            HORA => Peticion::publica(Dato::Hora),
            INDICES => Peticion::publica(Dato::Indices),
            LIBROS => Peticion::publica(Dato::Libros),
            HORARIO => Peticion {
                ruta,
                coste: CosteBinance {
                    peso: 5,
                    ordenes: 0,
                },
                ..Peticion::publica(Dato::Hora)
            },
            ACTIVOS => Peticion {
                ruta,
                coste: coste_de_firma(Metodo::Get, ruta, false).map_err(|_| ruta)?,
                ..Peticion::publica(Dato::Hora)
            },
            _ => return Err("lectura pública desconocida"),
        };
        serde_json::from_str(&self.pedir(p).await?).map_err(|_| ruta)
    }

    async fn toda(&mut self, ruta: &'static str) -> DatoLeido<Value> {
        serde_json::from_str(&self.privada(ruta, String::new()).await?).map_err(|_| ruta)
    }
}

pub async fn comprobar(
    fuente: &mut impl Fuente,
    huella: &str,
    dedicada: bool,
    alta: Option<&str>,
    apartados: &str,
) -> Hoja {
    let mut h = Hoja::default();
    let prefijo = huella
        .get(..6)
        .filter(|s| s.bytes().all(|c| c.is_ascii_hexdigit()));
    h.cuenta = json!({"huella":prefijo,"dedicada":dedicada,"dias":null});
    h.anotar(
        prefijo.is_some(),
        format!("Testnet · huella {} · solo lectura", prefijo.unwrap_or(ND)),
    );
    h.anotar(
        dedicada,
        if dedicada {
            "Uso dedicado declarado, huella completa verificada y sin reparto"
        } else {
            "Uso dedicado sin acreditar. Revise huella y reparto"
        },
    );
    let mut lector = Lector {
        fuente,
        cupo: Gobernador::nuevo(),
        inicio: Instant::now(),
    };
    if let Err(causa) = revisar(&mut lector, &mut h, huella, alta, apartados).await {
        h.anotar(false, format!("Lectura incompleta · {causa}"));
    }
    h.terminar();
    h
}

fn valido(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 32
        && s.bytes()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
}

fn universo(info: &Value) -> DatoLeido<Mapa<&Value>> {
    let mut lista = Mapa::new();
    // El catálogo operativo descarta bajas e inválidos. Aquí deben verse también.
    for v in filas(&info["symbols"]).map_err(|_| "catálogo sin contratos")? {
        if !cerrada::es_suyo(v) {
            continue;
        }
        let s = simbolo(v).map_err(|_| "contrato sin nombre")?;
        if !valido(s) || !s.ends_with("USDT") || lista.insert(s.to_owned(), v).is_some() {
            return Err("contrato de Bolsa inválido o duplicado");
        }
    }
    if lista.is_empty() {
        return Err("ningún contrato de Bolsa en Testnet");
    }
    Ok(lista)
}

fn fecha(t: u64) -> Option<String> {
    Some(
        DateTime::<Utc>::from_timestamp_millis(t.try_into().ok()?)?
            .format("%Y-%m-%d %H:%M")
            .to_string(),
    )
}

fn capital_ensayo(respaldo: f64, patrimonio: f64, sobra: &Resultado<Option<f64>>) -> Option<f64> {
    if matches!(sobra, Ok(None)) && patrimonio < ensayo::DOLARES {
        return None;
    }
    ensayo::capital(respaldo.min(patrimonio), sobra)
}

async fn revisar(
    l: &mut Lector<'_, impl Fuente>,
    h: &mut Hoja,
    huella: &str,
    alta: Option<&str>,
    apartados: &str,
) -> DatoLeido<()> {
    let apartados = lista(apartados).map_err(|_| "contrato apartado mal escrito")?;
    let inicial = l.publica(INFO).await?;
    let mut tarifas = Mapa::new();
    // Las tarifas pesan 20 por símbolo. Pedirlas antes de tomar la foto que caduca al minuto.
    for (s, v) in universo(&inicial)? {
        if v["status"] == "TRADING" && !apartados.contains(&s) {
            let texto = l.privada(COMISION, format!("symbol={s}")).await?;
            if let Ok(par) = parse_commission_rates(&texto, &s) {
                tarifas.insert(s, par);
            }
        }
    }
    let tramos = l.privada(TRAMOS, String::new()).await?;
    let horarios = l.publica(HORARIO).await?;
    // Con muchos contratos, las tarifas llenan el minuto. La foto empieza con el cupo libre, para no partirse.
    if tarifas.len() * TARIFA > ANTES_DE_LA_FOTO {
        tokio::time::sleep(Duration::from_millis(MINUTO_MS)).await;
    }
    let corte = Instant::now();
    let modo = l.toda(MODO).await?;
    let info = l.publica(INFO).await?;
    let mut lista = universo(&info)?;
    if lista.keys().ne(universo(&inicial)?.keys()) {
        return Err("cambió la lista durante la lectura");
    }
    let foto = l.toda(CUENTA).await?;
    let activos = l.publica(ACTIVOS).await?;
    let riesgo = l.toda(POSICIONES).await?;
    let ordenes = l.toda(ABIERTAS).await?;
    let condicionales = l.toda(CONDICIONALES).await?;
    let indices = l.publica(INDICES).await?;
    let libros = l.publica(LIBROS).await?;
    let ahora = l.publica(HORA).await?["serverTime"]
        .as_u64()
        .filter(|t| (1_500_000_000_000..4_133_404_800_000).contains(t))
        .ok_or("hora del servidor inválida")?;
    h.anotar(
        true,
        format!(
            "Corte {} UTC · catálogo de Bolsa de Testnet",
            fecha(ahora).ok_or(HORA)?
        ),
    );
    h.cuenta["hora_ms"] = json!(ahora);
    let desfase = l.fuente.hora_del_pc() - ahora as i64;
    h.cuenta["reloj_del_pc_ms"] = json!(desfase);
    h.anotar(
        desfase.unsigned_abs() <= RELOJ_MS,
        format!(
            "Reloj del PC · {:+.1} s frente a Binance",
            desfase as f64 / 1e3
        ),
    );
    if corte.elapsed() > Duration::from_millis(MINUTO_MS) {
        h.anotar(false, "Lecturas de cuenta separadas por más de un minuto");
    }
    for (clave, nombre, valor) in [
        ("puede_operar", "Permiso para operar", &foto["canTrade"]),
        ("dos_lados", "Modo de dos lados", &modo["dualSidePosition"]),
        ("multiple", "Garantía múltiple", &foto["multiAssetsMargin"]),
    ] {
        let dato = valor.as_bool();
        h.cuenta[clave] = json!(dato);
        h.anotar(
            dato == Some(true),
            format!(
                "{nombre} · {}",
                match dato {
                    Some(true) => "sí",
                    Some(false) => "no",
                    None => ND,
                }
            ),
        );
    }
    for (clave, nombre, datos) in [
        ("ordenes", "Órdenes abiertas", ordenes),
        ("condicionales", "Condicionales abiertas", condicionales),
    ] {
        let n = datos.as_array().map(Vec::len);
        h.cuenta[clave] = json!(n);
        let ejemplo = datos[0]["symbol"]
            .as_str()
            .filter(|s| valido(s) && s.ends_with("USDT"))
            .map(|s| format!(" · {s}"))
            .unwrap_or_default();
        let cifra = n.map_or(ND.into(), |x| x.to_string());
        h.anotar(
            n == Some(0),
            format!("{nombre} en toda la cuenta · {cifra}{ejemplo}"),
        );
    }
    let joven = antiguedad(h, alta, ahora);
    let mut capital = garantia(h, &foto, &activos, ahora);
    let (mut cuenta, sin_cruce) = posiciones(h, &foto, &riesgo);
    if let Some(ruta) = ensayo::ruta() {
        let sobra = ensayo::sobra(&ruta, huella);
        h.anotar(
            sobra.is_ok(),
            format!("Ensayo de {} dólares · {sobra:?}", ensayo::DOLARES),
        );
        // Misma base que cuenta() en el arranque dedicado, antes de retirar la reserva.
        let contratos = contrato::EnUsdc::del_catalogo(&info, true)
            .map_err(|_| "catálogo de ensayo inválido")?;
        let patrimonio = cuenta.patrimonio
            + contratos
                .dinero(&foto)
                .map_err(|_| "saldo USDC de ensayo incompleto")?;
        if matches!(&sobra, Ok(None)) && patrimonio < ensayo::DOLARES {
            h.anotar(false, "El estreno del ensayo necesita al menos 50 dólares");
        }
        capital = capital.and_then(|x| capital_ensayo(x, patrimonio, &sobra));
    }
    h.cuenta["respaldo_usdt"] = json!(capital);
    if !apartados.is_empty() {
        let antes = lista.len();
        lista.retain(|s, _| !apartados.contains(s));
        h.anotar(
            true,
            format!("{} contratos apartados por orden", antes - lista.len()),
        );
    }
    // El estreno mira todas las filas de la cuenta, también las de monedas y las apartadas.
    let mut fuera = sin_cruce.iter().filter(|s| !lista.contains_key(*s));
    if let Some(s) = fuera.next() {
        let s = if valido(s) { s } else { ND };
        h.anotar(
            false,
            format!(
                "{} contratos de fuera de la lista sin margen cruzado · {s}",
                1 + fuera.count()
            ),
        );
    }
    cuenta.tramos =
        Arc::new(mantenimiento::leer(&tramos).map_err(|_| "tramos de mantenimiento inválidos")?);
    // La cartera reparte lo que lee en USDT, aunque la garantía de otras monedas dé para más.
    let reparte = cuenta.patrimonio;
    cuenta.patrimonio = capital.map_or(0.0, |c| c.min(reparte));
    h.cuenta["reparte_usdt"] = json!(cuenta.patrimonio);
    h.anotar(
        cuenta.patrimonio > 0.0,
        format!("La cartera repartirá {:.4} USDT", cuenta.patrimonio),
    );
    let mercado = Mercado::leer(&info, &indices, &libros, &horarios, ahora)?;
    let mut fallos = Vec::new();
    let calendario = l.fuente.calendario().unwrap_or(Value::Null);
    let mut cesta = vec![];
    for (s, v) in lista {
        let mut datos = Value::Null;
        let mut ficha =
            mercado.contrato(&s, v, &cuenta, tarifas.get(&s).copied(), joven, &mut datos);
        if sin_cruce.contains(&s) {
            datos["cruzado"] = json!(false);
            ficha = Err("margen aislado o sin confirmar cruzado");
        }
        if ficha.is_ok() {
            let a = &calendario[s.as_str()];
            if let Err(e) = validar_plaza(a, ahora) {
                ficha = Err(e);
            } else {
                datos["plaza"] = a["plaza"].clone();
                datos["huso"] = a["huso"].clone();
                datos["calendario_hasta"] = a["hasta"].clone();
            }
        }
        match ficha {
            Ok((n, palanca)) => cesta.push((s, n, palanca)),
            Err(causa) => {
                let baja = datos["baja_ms"]
                    .as_u64()
                    .and_then(fecha)
                    .unwrap_or_else(|| ND.into());
                datos["error"] = json!(causa);
                datos["linea"] = json!(format!("MAL {s} · {causa} · baja {baja} UTC"));
                fallos.push(format!("{s} · {causa}"));
            }
        }
        h.contratos.push(datos);
    }
    let total = h.contratos.len();
    if fallos.is_empty() {
        h.anotar(
            true,
            format!("{total} contratos · negociables, cruzados, sin bajas en menos de 14 días"),
        );
        h.anotar(true, "Reglas, sesiones, marcas, tramos, comisiones, financiación, huecos y bandas verificados");
    } else {
        h.anotar(
            false,
            format!(
                "{} de {total} contratos con problemas · {}",
                fallos.len(),
                fallos
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" / ")
            ),
        );
    }
    if capital.is_some() {
        let posiciones = l.fuente.cesta();
        if posiciones.is_null() {
            riesgo::estimar(h, &cuenta, cesta)?;
        }
        riesgo::exigir(h, &cuenta, l.fuente.salto(), posiciones)?;
    } else {
        h.anotar(
            false,
            "Liquidación sin estimar por falta de garantía comprobada",
        );
    }
    Ok(())
}

fn antiguedad(h: &mut Hoja, alta: Option<&str>, ahora: u64) -> bool {
    let Some(texto) = alta else {
        h.lineas
            .push("CUIDADO Antigüedad desconocida · se exige como máximo 20×".into());
        return true;
    };
    let dias = DateTime::parse_from_rfc3339(texto)
        .ok()
        .and_then(|t| u64::try_from(t.timestamp_millis()).ok())
        .and_then(|t| ahora.checked_sub(t))
        .map(|ms| ms / MS_POR_DIA_UTC);
    let Some(d) = dias else {
        h.anotar(false, "Apertura de futuros inválida");
        return true;
    };
    h.cuenta["dias"] = json!(d);
    h.anotar(
        true,
        format!("Antigüedad declarada · {d} días · hasta 20× los primeros 30 días"),
    );
    d < 30
}

// El margen agregado viene en USD. Las aportaciones nativas se descuentan
// por separado en USDT, sin sumar dólares, monedas ni disponibles repetidos.
fn garantia(h: &mut Hoja, foto: &Value, activos: &Value, t: u64) -> Option<f64> {
    let Ok(uso) = parse_account_cartera_uso(&foto.to_string()) else {
        h.anotar(false, "Saldos o permisos de garantía incompletos");
        return None;
    };
    let mut cambios =
        CatalogoColateral::con_ventanas(Duration::ZERO, CatalogoColateral::ventana_frescura_rest());
    let mut vistos = BTreeSet::new();
    for fila in parsear_asset_index_rest(&activos.to_string()).unwrap_or_default() {
        if !vistos.insert(fila.simbolo.clone()) {
            h.anotar(false, "Índice de garantía duplicado");
            return None;
        }
        if t.checked_sub(fila.marca_exchange_ms)
            .is_some_and(|edad| edad <= MINUTO_MS)
        {
            cambios.insertar(fila);
        }
    }
    let mut total = 0.0;
    let mut bien = true;
    let mut resumen = vec![];
    for a in &uso.cuenta.activos {
        let moneda = a.activo.as_str();
        if !valido(moneda) {
            h.anotar(false, "Nombre de moneda inválido");
            return None;
        }
        let elegible = uso.elegibilidad.get(moneda).copied();
        let saldo = a.wallet_balance;
        let aporta = match (saldo, elegible) {
            (Some(x), Some(true)) if x != 0.0 => {
                cambios.valor_usdt(moneda, x).filter(|n| n.is_finite())
            }
            (Some(_), Some(_)) => Some(0.0),
            _ => None,
        };
        let valida = saldo.is_some_and(|x| x >= 0.0)
            && aporta.is_some()
            && (moneda != "USDT" || elegible == Some(true));
        bien &= valida;
        let grado = if valida { "BIEN" } else { "MAL" };
        let permiso = match elegible {
            Some(true) => "admitida",
            Some(false) => "excluida",
            None => ND,
        };
        let cifra = |n: Option<f64>| n.map_or_else(|| ND.to_owned(), |v| v.to_string());
        let texto = format!(
            "{moneda} {} · {permiso} · garantía {} USDT",
            cifra(saldo),
            cifra(aporta)
        );
        if saldo != Some(0.0) || !valida {
            resumen.push(texto.clone());
        }
        h.monedas.push(
            json!({"moneda":moneda,"saldo":saldo,"admitida":elegible,"garantia_usdt":aporta,
            "linea":format!("{grado} {texto}")}),
        );
        if let Some(n) = aporta {
            total += n;
        }
    }
    let resumen = resumen
        .iter()
        .take(3)
        .cloned()
        .collect::<Vec<_>>()
        .join(" / ");
    h.anotar(bien, format!("{} saldos · {resumen}", h.monedas.len()));
    if !bien {
        h.anotar(false, "Revise saldo, elegibilidad e índice de cada moneda");
    }
    let indice = cambios.indice_usdt_fresco();
    let libre = uso.cuenta.available_balance;
    let margen = uso.cuenta.total_margin_balance;
    h.cuenta["disponible_usd"] = json!(libre);
    h.cuenta["margen_usd"] = json!(margen);
    let cuadra = uso.disponible_cuadra()
        && uso.margen_inicial_total == Some(0.0)
        && numero(&foto["totalMaintMargin"]).ok() == Some(0.0);
    h.anotar(
        cuadra,
        if cuadra {
            "Margen inicial y mantenimiento a cero, disponible conciliado"
        } else {
            "Revise margen inicial, mantenimiento y disponible. No cuadran para una cuenta vacía"
        },
    );
    let (Some(i), Some(l), Some(m)) = (indice, libre, margen) else {
        h.anotar(false, "Sin índice USDTUSD, margen o disponible");
        return None;
    };
    let util = total.min(m / i).min(l / i);
    let sirve = bien
        && cuadra
        && util > 0.0
        && util.is_finite()
        && total.is_finite()
        && foto["multiAssetsMargin"] == true;
    h.anotar(
        sirve,
        format!("Margen {m} USD · disponible {l} USD · respaldo prudente {util:.4} USDT"),
    );
    sirve.then_some(util)
}

fn posiciones(h: &mut Hoja, foto: &Value, riesgo: &Value) -> (Cuenta, BTreeSet<String>) {
    let mut sin_cruce = BTreeSet::new();
    // Ambas vistas completas, incluidas monedas ajenas y cantidades diminutas.
    let mut c = match leer_cuenta(&foto.to_string(), &ReservaSeis::default(), false) {
        Ok(c) => c,
        Err(_) => {
            h.anotar(false, "Cuenta incompatible con el lector de la cartera");
            Cuenta::default()
        }
    };
    if c.solo_cierre {
        h.anotar(
            false,
            "La cartera sólo permite cierres con este saldo de USDT",
        );
    }
    if c.margenes(foto, false).is_err() {
        h.anotar(false, "Márgenes incompletos en cuenta");
    }
    let mut comunes = Mapa::new();
    for (clave, origen, datos) in [
        ("posiciones_cuenta", "cuenta", &foto["positions"]),
        ("posiciones_riesgo", "riesgo", riesgo),
    ] {
        let Ok(filas) = filas(datos) else {
            h.anotar(false, format!("Sin posiciones de {origen}"));
            continue;
        };
        let n = parse_active_positions(&datos.to_string())
            .ok()
            .map(|p| p.len());
        h.cuenta[clave] = json!(n);
        h.anotar(
            !filas.is_empty() && n == Some(0),
            format!(
                "Posiciones abiertas según {origen} · {}",
                n.map_or(ND.into(), |n| n.to_string())
            ),
        );
        // La lectura general admite BOTH y la de cartera sólo sigue USDT.
        // Para Bolsa deben coincidir las dos piernas en ambos recursos.
        let palancas = apalancamientos(filas);
        let mut lados = Mapa::<u8>::new();
        for f in filas {
            let Ok(s) = simbolo(f) else {
                continue;
            };
            let mascara = lados.entry(s.into()).or_default();
            let cruzado = if origen == "cuenta" {
                f["isolated"] == false
            } else {
                f["marginType"] == "cross"
            };
            if !cruzado {
                sin_cruce.insert(s.to_owned());
            }
            let igual = palancas
                .get(s)
                .is_some_and(|p| *p > 0 && numero(&f["leverage"]).ok() == Some(f64::from(*p)));
            *mascara |= match f["positionSide"].as_str() {
                Some("LONG") if igual => 1,
                Some("SHORT") if igual => 2,
                _ => 4,
            };
        }
        if origen == "cuenta" {
            comunes = palancas;
        } else {
            comunes.retain(|s, p| palancas.get(s) == Some(&*p));
        }
        comunes.retain(|s, _| lados.get(s) == Some(&3));
    }
    c.palancas = comunes;
    (c, sin_cruce)
}

struct Mercado<'a> {
    t: u64,
    horarios: &'a Value,
    reglas: Mapa<Reglas>,
    libros: Mapa<Cotizacion>,
    marcas: Comun,
    indices: Mapa<&'a Value>,
}

impl<'a> Mercado<'a> {
    fn leer(
        info: &Value,
        indices: &'a Value,
        libros: &Value,
        horarios: &'a Value,
        t: u64,
    ) -> DatoLeido<Self> {
        let mut datos = Mapa::new();
        let mut marcas = Comun::default();
        for f in filas(indices).map_err(|_| "marcas sin lista")? {
            let s = simbolo(f).map_err(|_| "marca sin símbolo")?;
            if datos.insert(s.into(), f).is_some() {
                return Err("marca duplicada");
            }
            if let (Some(hora), Ok(m)) = (f["time"].as_u64(), numero(&f["markPrice"])) {
                marcas.marcas.insert(s.into(), (hora, m));
            }
        }
        Ok(Self {
            t,
            horarios,
            reglas: cerrada::catalogo(info).unwrap_or_default(),
            libros: leer_libros(libros, t).map_err(|_| "libro inválido o duplicado")?,
            marcas,
            indices: datos,
        })
    }

    fn contrato(
        &self,
        s: &str,
        v: &Value,
        c: &Cuenta,
        tarifa: Option<(f64, f64)>,
        joven: bool,
        d: &mut Value,
    ) -> DatoLeido<(f64, f64)> {
        let t = self.t;
        let estado = v["status"].as_str().filter(|s| valido(s)).unwrap_or(ND);
        let entrega = v["deliveryDate"].as_u64();
        let sesion = horario(v, self.horarios, t);
        let marca = self.marcas.marca(s, t);
        let palanca = c.palancas.get(s).copied();
        *d = json!({"simbolo":s,"estado":estado,"baja_ms":entrega,"horario":sesion,
        "baja_antes_14_dias":entrega.map(|x|x<t+14*MS_POR_DIA_UTC),
        "marca":marca,"palanca":palanca,"cruzado":palanca.map(|_|true),
        "esperar":tarifa.map(|p|p.0),"cruzar":tarifa.map(|p|p.1)});
        if estado != "TRADING" {
            return Err("no se negocia");
        }
        let r = self
            .reglas
            .get(s)
            .ok_or("reglas inválidas o lote que deja restos")?;
        let f = r.limite;
        let m = r.mercado;
        let tiene = |k: &str, x: &str| v[k].as_array().is_some_and(|a| a.iter().any(|v| v == x));
        if r.alta > t
            || !tiene("orderTypes", "LIMIT")
            || !tiene("orderTypes", "MARKET")
            || !tiene("timeInForce", "GTX")
        {
            return Err("sin alta, límite, mercado o espera GTX");
        }
        let baja = fecha(r.entrega).ok_or("fecha de baja desconocida")?;
        if r.entrega < t + 14 * MS_POR_DIA_UTC {
            return Err("baja en menos de 14 días");
        }
        let sesion = sesion.ok_or("horario desconocido o ambiguo")?;
        let palanca = palanca.ok_or("palanca ausente o piernas discordantes")?;
        if joven && palanca > 20 {
            return Err("más de 20× sin acreditar 30 días");
        }
        let marca = marca.ok_or("marca ausente o vencida")?;
        let indice = self.indices[s];
        let pago = indice["nextFundingTime"]
            .as_u64()
            .filter(|p| *p > t)
            .ok_or("próxima financiación vencida o ausente")?;
        let cuando = fecha(pago).ok_or("fecha de financiación inválida")?;
        let tasa =
            numero(&indice["lastFundingRate"]).map_err(|_| "tasa de financiación desconocida")?;
        let (esperar, cruzar) = tarifa.ok_or("comisión ausente o de otro contrato")?;
        // Todo lo medido supone que esperar en el libro no cuesta.
        if esperar > 0.0 {
            return Err("esperar en el libro no es gratis");
        }
        let libro = self.libros.get(s).ok_or("sin libro válido")?;
        let hueco = libro.venta / libro.compra - 1.0;
        let (bajo, alto) = r.banda;
        d["hueco"] = json!(hueco);
        d["banda"] = json!([bajo, alto]);
        d["proximo_pago_ms"] = json!(pago);
        d["tasa_indicativa"] = json!(tasa);
        if !libro.creible(marca) {
            return Err("hueco o desvío excesivo respecto a la marca");
        }
        if !(bajo > 0.0 && bajo <= 1.0 && alto >= 1.0)
            || !r.en_banda(Lado::Compra, libro.venta, marca)
            || !r.en_banda(Lado::Venta, libro.compra, marca)
        {
            return Err("banda inválida o no permite cruzar");
        }
        let capital = c.patrimonio;
        if capital <= 0.0 {
            return Err("sin capital comprobado");
        }
        let maximo = EN_UNO * capital;
        let objetivo = cerrada::meta(
            f,
            0.0,
            maximo,
            marca,
            true,
            cerrada::minima(BRUTO_MAXIMO * capital, None),
        );
        // El redondeo del motor tolera exceso. Aquí se comprueba el techo estricto.
        let q = objetivo.min(en_lotes(f, maximo / marca));
        let n = q * marca;
        if q <= 0.0
            || n > maximo + 4.0 * f64::EPSILON * maximo
            || n < 1.02 * f.min_notional
            || f.validate_and_quantize(libro.compra, q, false).is_err()
            || f.validate_and_quantize(libro.venta, q, true).is_err()
            || q < m.min_qty
            || q > m.max_qty
        {
            return Err("mínimo o lote incompatible con 1,12×");
        }
        let ts = c.tramos.get(s).ok_or("sin tramos")?;
        let tramo = mantenimiento::tramo(ts, n).ok_or("tamaño fuera de tramo")?;
        let max = tramo
            .palanca
            .filter(|x| *x > 0)
            .ok_or("tramo sin palanca")?;
        let efectiva = c.palanca(s, n).min(f64::from(max));
        if palanca > max
            || c.techos.get(s).is_none_or(|techo| n > *techo)
            || n > c.cabe(s, 0.8 * capital)
        {
            return Err("palanca o techo insuficiente para el tramo");
        }
        let mm = mantenimiento::margen(ts, n).ok_or("sin mantenimiento")?;
        let (piso, techo, porcentaje, deduccion) = (
            tramo.piso(),
            tramo.techo,
            tramo.tasa * 100.0,
            tramo.deduccion(),
        );
        let linea=format!("BIEN {s} · {estado} · {sesion} · baja {baja} UTC · cruzado {palanca}× · marca {marca} · precio {}–{} paso {} · mínimo {} · límite mín/paso/máx {}/{}/{} · mercado {}/{}/{} · {q} = {n:.4} USDT · tramo {piso}–{techo} hasta {max}× · mantenimiento {porcentaje}% menos {deduccion} = {mm:.4} · esperar {}% y cruzar {}% · próximo pago {cuando} UTC, tasa indicativa {}% · hueco {:.3}% · banda ×{bajo}–{alto}",
            f.min_price,f.max_price,f.tick_size,f.min_notional,f.min_qty,f.step_size,f.max_qty,m.min_qty,m.step_size,m.max_qty,esperar*100.0,cruzar*100.0,tasa*100.0,hueco*100.0);
        d["marca_ms"] = json!(indice["time"].as_u64());
        d["minimo"] = json!(f.min_notional);
        d["precio"] = json!([f.min_price, f.tick_size, f.max_price]);
        d["limite"] = json!([f.min_qty, f.step_size, f.max_qty]);
        d["mercado"] = json!([m.min_qty, m.step_size, m.max_qty]);
        d["cantidad"] = json!(q);
        d["nocional"] = json!(n);
        d["tramo"] = json!({"piso":piso,"techo":techo,"palanca_maxima":max,"tasa":tramo.tasa,
            "deduccion":deduccion,"mantenimiento":mm});
        d["linea"] = json!(linea);
        Ok((n, efectiva))
    }
}

fn horario(v: &Value, horarios: &Value, t: u64) -> Option<String> {
    let mercado = v["underlyingType"].as_str().filter(|s| valido(s))?;
    let sesiones = horarios["marketSchedules"][mercado]["sessions"].as_array()?;
    let mut vigentes = sesiones.iter().filter(|x| {
        x["startTime"].as_u64().is_some_and(|a| a <= t)
            && x["endTime"].as_u64().is_some_and(|b| t < b)
    });
    let tramo = vigentes.next()?;
    if vigentes.next().is_some() {
        return None;
    }
    let sesion = match tramo["type"].as_str()? {
        "PRE_MARKET" => "previa",
        "REGULAR" => "regular",
        "AFTER_MARKET" => "posterior",
        "OVERNIGHT" => "nocturna",
        "NO_TRADING" => "cerrada",
        _ => return None,
    };
    let desde = fecha(tramo["startTime"].as_u64()?)?;
    let hasta = fecha(tramo["endTime"].as_u64()?)?;
    let regla = if bolsa_cerrada::cerrada(t) {
        if cerrada::vuelve_antes(v).is_some_and(|a| !bolsa_cerrada::cerrados_todos(t, a)) {
            "subyacente reabierto"
        } else {
            "cierre"
        }
    } else if bolsa_abierta::negocia(t) {
        "sin entradas"
    } else {
        "entre semana"
    };
    Some(format!(
        "{mercado} {sesion} {desde} a {hasta} UTC · regla {regla}"
    ))
}

pub(super) fn calendario_firmado() -> Option<Value> {
    let (bytes, _) = firmado(
        std::env::var_os("TG_CARTERA_CALENDARIO"),
        std::env::var_os("TG_CARTERA_CALENDARIO_SHA256"),
    )
    .ok()??;
    serde_json::from_slice(&bytes).ok()
}

pub(super) fn validar_plaza(a: &Value, t: u64) -> DatoLeido<()> {
    use chrono::Datelike;
    for campo in ["division_ms", "suspension_ms", "baja_ms"] {
        if a.get(campo)
            .is_some_and(|x| x.as_u64().is_none_or(|u| u < t.saturating_add(RETIRADA_MS)))
        {
            return Err("división, suspensión o baja próxima");
        }
    }
    let plaza = a["plaza"]
        .as_str()
        .ok_or("falta plaza o calendario firmado")?;
    let (huso, horas) = match plaza {
        "XNYS" | "XNAS" => ("America/New_York", -5),
        "XHKG" => ("Asia/Hong_Kong", 8),
        "XKRX" => ("Asia/Seoul", 9),
        "XTKS" => ("Asia/Tokyo", 9),
        _ => return Err("plaza desconocida"),
    };
    if a["huso"] != huso {
        return Err("huso contradictorio");
    }
    let fin = t.saturating_add(10 * MS_POR_DIA_UTC);
    if a["hasta"].as_u64().is_none_or(|u| u < fin) {
        return Err("calendario sin diez días de cobertura");
    }
    let local = |u: u64| -> DatoLeido<chrono::NaiveDate> {
        let ms = i64::try_from(u).map_err(|_| "fecha inválida")?;
        let utc = DateTime::<Utc>::from_timestamp_millis(ms).ok_or("fecha inválida")?;
        let mut desfase = horas;
        if huso == "America/New_York" {
            // Segundo domingo de marzo a las 07 UTC y primero de noviembre a las 06 UTC.
            let domingo = |mes, dia, hora| {
                let d = chrono::NaiveDate::from_ymd_opt(utc.year(), mes, dia)?;
                let faltan = (7 - d.weekday().num_days_from_sunday()) % 7;
                d.checked_add_days(chrono::Days::new(faltan.into()))?
                    .and_hms_opt(hora, 0, 0)
            };
            if utc.naive_utc() >= domingo(3, 8, 7).ok_or("marzo inválido")?
                && utc.naive_utc() < domingo(11, 1, 6).ok_or("noviembre inválido")?
            {
                desfase += 1;
            }
        }
        Ok((utc + chrono::Duration::hours(desfase)).date_naive())
    };
    let mut dia = local(t)?;
    let ultimo = local(fin)?;
    while dia <= ultimo {
        let clave = dia.to_string();
        let estado = a["dias"][clave.as_str()]
            .as_str()
            .ok_or("día sin declarar")?;
        let fin_semana = dia.weekday().num_days_from_monday() >= 5;
        let festivo = (dia.month(), dia.day()) == (1, 1)
            || plaza == "XTKS" && matches!((dia.month(), dia.day()), (12, 31) | (1, 2) | (1, 3))
            || plaza == "XKRX" && clave == "2026-12-31";
        if !(if fin_semana {
            estado == "fin"
        } else if festivo {
            estado == "festivo"
        } else {
            matches!(estado, "sesion" | "festivo" | "parcial")
        }) {
            return Err("sesión contradictoria con festivo o fin de semana");
        }
        dia = dia.succ_opt().ok_or("fecha inválida")?;
    }
    Ok(())
}
