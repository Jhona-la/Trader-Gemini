//! Datos opcionales de Seis. Las claves son aperturas UTC. La fila que se entrega al modelo
//! se corta una sola vez, aunque las colas sigan llenando el historial del próximo reparto.
use super::*;
use strategy_core::cartera_mas::{horas, Hora, Mas, DORMIDAS};

pub(super) const CONTADO: &str = "https://data-api.binance.vision";
pub(super) const MERCADOS: &str = "/api/v3/exchangeInfo";
pub(super) const AL_CONTADO: &str = "/api/v3/klines";
pub(super) const INTERES: &str = "/futures/data/openInterestHist";
const GRANDES: &str = "/futures/data/topLongShortPositionRatio";
const TODOS: &str = "/futures/data/globalLongShortAccountRatio";
pub(super) const ABIERTOS: [&str; 3] = [INTERES, GRANDES, TODOS];
const MINUTO: u64 = 60_000;
const HORAS_CONTADO: u64 = 900;
const HORAS_ABIERTO: u64 = 245;
const HORAS_DENTRO: u64 = 240;
const DIA: Duration = Duration::from_secs(86_400);
const TURNO: Duration = Duration::from_millis(350);

type Horas<const N: usize> = BTreeMap<u64, [f64; N]>;
type Resumen = Mapa<BTreeMap<u64, Hora>>;

#[derive(Default)]
struct DeMas {
    contado: Horas<3>,
    abierto: Horas<4>,
    dentro: BTreeMap<u64, Hora>,
    fallo: [Option<Instant>; 3],
}

#[derive(Default)]
pub(super) struct Fila {
    contado: Vec<[f64; 3]>,
    abierto: Vec<[f64; 4]>,
    dentro: Vec<Hora>,
    dormidas: Vec<[f64; DORMIDAS]>,
}

impl Fila {
    pub(super) fn medidas<'a>(&'a self, volumen: &'a [f64]) -> Mas<'a> {
        Mas {
            volumen,
            contado: &self.contado,
            abierto: &self.abierto,
            dentro: &self.dentro,
            dormidas: &self.dormidas,
        }
    }
}

fn fila<const N: usize>(v: &mut Horas<N>, fin: u64, n: u64) -> Vec<[f64; N]> {
    let primera = fin - n * HORA_MS;
    v.retain(|t, _| (primera..fin).contains(t));
    if v.is_empty() {
        return Vec::new();
    }
    (0..n)
        .map(|i| {
            v.get(&(primera + i * HORA_MS))
                .copied()
                .unwrap_or([f64::NAN; N])
        })
        .collect()
}

impl DeMas {
    fn fila(&mut self, fin: u64) -> Fila {
        Fila {
            contado: fila(&mut self.contado, fin, HORAS_CONTADO),
            abierto: fila(&mut self.abierto, fin, HORAS_ABIERTO),
            dentro: fila(&mut self.dentro, fin, HORAS_DENTRO),
            dormidas: Vec::new(),
        }
    }
}

fn mercados(lista: &Value) -> Resultado<BTreeSet<String>> {
    let mut monedas = BTreeSet::new();
    for dato in filas(&lista["symbols"])? {
        if dato["status"] == "TRADING" && dato["isSpotTradingAllowed"] != false {
            if let Ok(s) = simbolo(dato) {
                monedas.insert(s.to_owned());
            }
        }
    }
    if monedas.is_empty() {
        return Err("catálogo de contado vacío".into());
    }
    Ok(monedas)
}

fn nombre<'a>(s: &'a str, mercados: &BTreeSet<String>) -> Option<&'a str> {
    let corto = ["1000000", "1000", "1M"]
        .into_iter()
        .find_map(|p| s.strip_prefix(p));
    corto
        .filter(|c| mercados.contains(*c))
        .or_else(|| mercados.contains(s).then_some(s))
}

fn publica(ruta: &'static str, consulta: String, n: usize) -> Resultado<Peticion> {
    let coste = if ruta == VELAS {
        CosteBinance {
            peso: peso_velas(n),
            ordenes: 0,
        }
    } else {
        coste_de_firma(Metodo::Get, ruta, ruta != MERCADOS).map_err(|e| e.to_string())?
    };
    Ok(Peticion {
        metodo: Metodo::Get,
        ruta,
        consulta,
        firmada: false,
        coste,
        prioridad: CallPriority::Batch,
    })
}

fn pide_velas(s: &str, desde: u64, fin: u64, paso: u64) -> Resultado<Peticion> {
    let (ruta, intervalo) = if paso == MINUTO {
        (VELAS, "1m")
    } else {
        (AL_CONTADO, "1h")
    };
    let n = ((fin - desde) / paso) as usize;
    let consulta = format!(
        "symbol={}&interval={intervalo}&startTime={desde}&endTime={}&limit={n}",
        codificar(s),
        fin - 1
    );
    publica(ruta, consulta, n)
}

fn pide_abierto(s: &str, ruta: &'static str, fin: u64, inicial: bool) -> Resultado<Peticion> {
    let tramo = if inicial {
        format!("period=1h&limit=500&endTime={fin}")
    } else {
        format!(
            "period=5m&limit=60&startTime={}&endTime={}",
            fin - 5 * HORA_MS,
            fin - 1
        )
    };
    publica(ruta, format!("symbol={}&{tramo}", codificar(s)), 0)
}

/// ¿Hay que pedir la serie entera de la estadística `j`? Lo de cada cinco minutos sólo cubre cinco horas.
fn entera(abierto: &Horas<4>, j: usize, fin: u64) -> bool {
    let hay = abierto.iter().rev().find(|(_, x)| x[j].is_finite());
    hay.is_none_or(|(t, _)| t + 6 * HORA_MS < fin)
}

/// Conserva el orden de la respuesta. Ordenar antes de validar ocultaría repeticiones y retrocesos.
fn en_orden<T>(
    s: &str,
    datos: &Value,
    mut lee: impl FnMut(&Value) -> Option<(u64, T)>,
) -> Resultado<Vec<(u64, T)>> {
    let mut salida = Vec::new();
    let mut malas = 0;
    for x in filas(datos)? {
        match lee(x) {
            Some((t, valor)) if salida.last().is_none_or(|&(antes, _)| t > antes) => {
                salida.push((t, valor))
            }
            _ => malas += 1,
        }
    }
    if malas > 0 {
        eprintln!("{s}: {malas} datos inválidos, repetidos, desordenados o sin cerrar");
    }
    Ok(salida)
}

fn velas(
    s: &str,
    datos: &Value,
    desde: u64,
    fin: u64,
    paso: u64,
) -> Resultado<Vec<(u64, [f64; 3])>> {
    en_orden(s, datos, |x| {
        let t = x[0].as_u64()?;
        if !(desde..fin).contains(&t) || !t.is_multiple_of(paso) || x[6].as_u64()? != t + paso - 1 {
            return None;
        }
        let (p, v, c) = (
            numero(&x[4]).ok()?,
            numero(&x[7]).ok()?,
            numero(&x[10]).ok()?,
        );
        (p > 0.0 && v >= 0.0 && c >= 0.0).then_some((t, [p, v, c]))
    })
}

impl DeMas {
    fn abre(
        &mut self,
        s: &str,
        ruta: &str,
        datos: &Value,
        fin: u64,
        inicial: bool,
    ) -> Resultado<()> {
        let n = if inicial { HORAS_ABIERTO } else { 5 };
        let desde = fin - n * HORA_MS;
        let registros = en_orden(s, datos, |x| {
            let t = x["timestamp"].as_u64()?;
            if simbolo(x).ok()? != s || (if inicial { t > fin } else { t >= fin }) {
                return None;
            }
            let (a, b) = if ruta == INTERES {
                (
                    numero(&x["sumOpenInterest"]).ok()?,
                    numero(&x["sumOpenInterestValue"]).ok()?,
                )
            } else {
                (numero(&x["longShortRatio"]).ok()?, 0.0)
            };
            (a >= 0.0 && b >= 0.0).then_some((t, (a, b)))
        })?;
        let mut hay = false;
        for (t, (a, b)) in registros {
            // La muestra horaria sella el cierre. A cinco minutos se conserva la última
            // marca dentro de la hora, normalmente hh:55, nunca la del corte siguiente.
            let hora = t.saturating_sub(u64::from(inicial)) / HORA_MS * HORA_MS;
            if hora < desde {
                continue;
            }
            let x = self.abierto.entry(hora).or_insert([f64::NAN; 4]);
            hay = true;
            match ruta {
                INTERES => (x[0], x[1]) = (a, b),
                GRANDES => x[2] = a,
                _ => x[3] = a,
            }
        }
        if hay {
            Ok(())
        } else {
            Err("sin muestras en el intervalo".into())
        }
    }
}

/// Hasta 24 horas útiles por petición. Cada página lleva su propia hora anterior, incluso
/// si se interrumpe a mitad de una moneda o se reanuda desde un hueco en disco.
fn faltan(hay: &BTreeMap<u64, Hora>, fin: u64) -> Vec<(u64, u64)> {
    let inicio = fin - HORAS_DENTRO * HORA_MS;
    let mut paginas = Vec::new();
    let mut z = fin;
    while z > inicio {
        if hay.contains_key(&(z - HORA_MS)) {
            z -= HORA_MS;
            continue;
        }
        let mut a = z;
        while a > inicio && z - a < 24 * HORA_MS && !hay.contains_key(&(a - HORA_MS)) {
            a -= HORA_MS;
        }
        paginas.push((a - HORA_MS, z));
        z = a;
    }
    paginas
}

fn suma_minutos(s: &str, datos: &Value, desde: u64, fin: u64) -> Resultado<Vec<(u64, Hora)>> {
    let mut minutos = vec![[f64::NAN; 3]; ((fin - desde) / MINUTO) as usize];
    for (t, vela) in velas(s, datos, desde, fin, MINUTO)? {
        minutos[((t - desde) / MINUTO) as usize] = vela;
    }
    Ok(horas(&minutos)
        .into_iter()
        .enumerate()
        .skip(1)
        // con menos de media hora no sirve (`cartera_mas::dentro`): no se guarda y se vuelve a pedir
        .filter(|(_, h)| h[11] >= 30.0 && h.iter().all(|v| v.is_finite()))
        .map(|(i, h)| (desde + i as u64 * HORA_MS, h))
        .collect())
}

// Las tres consultas de estadística comparten el mismo turno por IP. El contado lleva
// su propia cuota. Sólo las velas de minuto reservan peso en el gobernador del futuro.
pub(super) enum Respuesta {
    Datos(Value),
    Castigo(u16, Option<u64>),
    SinDatos,
}

struct EnVuelo<'a> {
    bolsa: &'a Testnet,
    reserva: Option<Reserva>,
}

impl Drop for EnVuelo<'_> {
    fn drop(&mut self) {
        // También si se cancela la tarea en plena petición.
        if let Some(r) = self.reserva.take() {
            if let Ok(mut g) = self.bolsa.presupuesto(MERCADO) {
                g.puerta
                    .cerrar(r, Desenlace::SinRespuesta, self.bolsa.transcurrido());
            }
        }
    }
}

pub(super) async fn descarga(b: &Testnet, p: Peticion) -> Resultado<Respuesta> {
    let envio = b.preparar(&p)?.timeout(Duration::from_secs(10));
    let mut turno = EnVuelo {
        bolsa: b,
        reserva: None,
    };
    if p.ruta == VELAS {
        while turno.reserva.is_none() {
            turno.reserva = b
                .presupuesto(MERCADO)?
                .reservar_minutos(&p, b.transcurrido());
            if turno.reserva.is_none() {
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        }
    }
    let r = envio
        .send()
        .await
        .map_err(|e| e.without_url().to_string())?;
    let estado = r.status().as_u16();
    let freno = matches!(estado, 403 | 418 | 429);
    if let Some(reserva) = turno.reserva.take() {
        let mut g = b.presupuesto(MERCADO)?;
        let t = b.transcurrido();
        // No extender el castigo de minutos a las velas de las que depende el reparto.
        let fin = if freno {
            Desenlace::LimiteExchange
        } else {
            g.cabeceras(&r, p.ruta, t)
        };
        g.puerta.cerrar(reserva, fin, t);
    }
    if freno {
        let espera = r
            .headers()
            .get("Retry-After")
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.trim().parse().ok());
        return Ok(Respuesta::Castigo(estado, espera));
    }
    if estado != 200 {
        return Err(format!("{} HTTP {estado}", p.ruta));
    }
    r.json()
        .await
        .map(Respuesta::Datos)
        .map_err(|e| e.without_url().to_string())
}

#[derive(Default)]
struct Cola {
    proxima: Option<Instant>,
    pausa: Option<(Instant, Duration)>,
    sin_datos: bool,
    mercados: Option<(Instant, BTreeSet<String>)>,
    leido: bool,
}

impl Cola {
    fn detenida(&self) -> bool {
        self.sin_datos || self.pausa.is_some_and(|(t, d)| t.elapsed() < d)
    }

    async fn pide(&mut self, b: &impl Bolsa, p: Peticion) -> Resultado<Value> {
        if self.detenida() {
            return Err("en descanso".into());
        }
        if let Some(t) = self.proxima {
            tokio::time::sleep_until(t).await;
        }
        let turno = if ABIERTOS.contains(&p.ruta) {
            TURNO
        } else if p.origen() == CONTADO {
            // Menos de 6.000 de peso por minuto, incluido el catálogo diario.
            Duration::from_millis(11 * p.coste.peso as u64)
        } else {
            Duration::ZERO
        };
        self.proxima = Some(Instant::now() + turno);
        self.recibe(b.extra(p).await?)
    }

    fn recibe(&mut self, respuesta: Respuesta) -> Resultado<Value> {
        match respuesta {
            Respuesta::Datos(v) => Ok(v),
            Respuesta::Castigo(estado, pide) => {
                self.pausa = Some((
                    Instant::now(),
                    Duration::from_secs(pide.unwrap_or(0).max(600)),
                ));
                Err(format!("HTTP {estado}"))
            }
            Respuesta::SinDatos => {
                self.sin_datos = true;
                Err("sin esta fuente en la simulación".into())
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fuente {
    Contado,
    Abierto,
    Dentro,
}

#[derive(Default)]
struct Datos {
    monedas: Mutex<Mapa<DeMas>>,
    colas: [tokio::sync::Mutex<Cola>; 3],
    ruta: Option<PathBuf>,
    escritor: Mutex<()>,
}

impl Datos {
    fn monedas(&self) -> std::sync::MutexGuard<'_, Mapa<DeMas>> {
        self.monedas.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn orden(&self, fuente: Fuente, nombres: &[String]) -> Vec<String> {
        let m = self.monedas();
        let mut orden = nombres.to_vec();
        // Estable: a igual fallo, primero la de más dinero.
        orden.sort_by_key(|s| m.get(s).and_then(|d| d.fallo[fuente as usize]));
        orden
    }

    async fn contado(&self, b: &impl Bolsa, cola: &mut Cola, s: &str, fin: u64) -> Resultado<()> {
        let Some((_, lista)) = &cola.mercados else {
            return Ok(());
        };
        let Some(corto) = nombre(s, lista) else {
            self.monedas().entry(s.into()).or_default().contado.clear();
            return Ok(());
        };
        let todo = fin - HORAS_CONTADO * HORA_MS;
        let desde = self
            .monedas()
            .get(s)
            .and_then(|d| d.contado.keys().next_back())
            .map_or(todo, |t| (t + HORA_MS).max(todo));
        if desde < fin {
            let v = cola
                .pide(b, pide_velas(corto, desde, fin, HORA_MS)?)
                .await?;
            let x = velas(s, &v, desde, fin, HORA_MS)?;
            if x.is_empty() {
                return Err("sin velas de contado en el intervalo".into());
            }
            self.monedas()
                .entry(s.into())
                .or_default()
                .contado
                .extend(x);
        }
        Ok(())
    }

    async fn abierto(&self, b: &impl Bolsa, cola: &mut Cola, s: &str, fin: u64) -> Resultado<()> {
        let mut llego = false;
        for (ruta, j) in ABIERTOS.into_iter().zip([0, 2, 3]) {
            if cola.detenida() {
                break;
            }
            let inicial = (self.monedas().get(s)).is_none_or(|d| entera(&d.abierto, j, fin));
            let p = pide_abierto(s, ruta, fin, inicial)?;
            let r = cola.pide(b, p).await.and_then(|v| {
                self.monedas()
                    .entry(s.into())
                    .or_default()
                    .abre(s, ruta, &v, fin, inicial)
            });
            match r {
                Ok(()) => llego = true,
                Err(e) if !cola.sin_datos => eprintln!("{ruta} {s}: {e}"),
                Err(_) => break,
            }
        }
        // Que falte una razón no silencia el interés de las demás monedas.
        if llego {
            Ok(())
        } else {
            Err("sin estadísticas".into())
        }
    }

    async fn dentro(
        self: &Arc<Self>,
        b: &impl Bolsa,
        cola: &mut Cola,
        s: &str,
        fin: u64,
        nuevas: &mut usize,
    ) -> Resultado<()> {
        let paginas = faltan(&self.monedas().entry(s.into()).or_default().dentro, fin);
        for (a, z) in paginas {
            let v = cola.pide(b, pide_velas(s, a, z, MINUTO)?).await?;
            let horas = suma_minutos(s, &v, a, z)?;
            if horas.is_empty() {
                return Err("sin minutos válidos".into());
            }
            self.monedas()
                .entry(s.into())
                .or_default()
                .dentro
                .extend(horas);
            *nuevas += 1;
            if *nuevas == 50 {
                self.guardar().await;
                *nuevas = 0;
            }
        }
        Ok(())
    }

    async fn trae(self: &Arc<Self>, b: &impl Bolsa, fuente: Fuente, nombres: &[String], fin: u64) {
        let mut cola = self.colas[fuente as usize].lock().await;
        if fuente == Fuente::Dentro && !cola.leido {
            self.leer(fin).await;
            cola.leido = true;
        }
        if cola.detenida() {
            return;
        }
        if fuente == Fuente::Contado
            && cola
                .mercados
                .as_ref()
                .is_none_or(|(t, _)| t.elapsed() >= DIA)
        {
            let lista = match publica(MERCADOS, String::new(), 0) {
                Ok(p) => cola.pide(b, p).await.and_then(|v| mercados(&v)),
                Err(e) => Err(e),
            };
            match lista {
                Ok(m) => cola.mercados = Some((Instant::now(), m)),
                Err(e) => {
                    if !cola.sin_datos {
                        eprintln!("catálogo de contado: {e}");
                    }
                    return;
                }
            }
        }
        let mut nuevas = 0;
        let mut fallos = 0;
        for s in self.orden(fuente, nombres) {
            if fallos >= 5 || cola.detenida() || corte(b.ahora()) + HORA_MS != fin {
                break;
            }
            let r = match fuente {
                Fuente::Contado => self.contado(b, &mut cola, &s, fin).await,
                Fuente::Abierto => self.abierto(b, &mut cola, &s, fin).await,
                Fuente::Dentro => self.dentro(b, &mut cola, &s, fin, &mut nuevas).await,
            };
            if cola.sin_datos {
                break;
            }
            let fallo = r.err().map(|e| {
                eprintln!("{fuente:?} {s}: {e}");
                Instant::now()
            });
            fallos = if fallo.is_some() { fallos + 1 } else { 0 };
            self.monedas().entry(s).or_default().fallo[fuente as usize] = fallo;
        }
        if nuevas > 0 {
            self.guardar().await;
        }
    }

    async fn leer(&self, fin: u64) {
        let Some(ruta) = self.ruta.clone() else {
            return;
        };
        match tokio::task::spawn_blocking(move || lee(&ruta)).await {
            Ok(Ok(datos)) => {
                let mut monedas = self.monedas();
                for (s, mut v) in datos {
                    v.retain(|t, h| {
                        (fin - HORAS_DENTRO * HORA_MS..fin).contains(t)
                            && t.is_multiple_of(HORA_MS)
                            && h.iter().all(|x| x.is_finite())
                            && (30.0..=60.0).contains(&h[11])
                    });
                    if !v.is_empty() {
                        monedas.entry(s).or_default().dentro.extend(v);
                    }
                }
            }
            Ok(Err(e)) => eprintln!("no se leyeron los minutos: {e}"),
            Err(e) => eprintln!("se interrumpió la lectura de minutos: {e}"),
        }
    }

    async fn guardar(self: &Arc<Self>) {
        let Some(ruta) = self.ruta.clone() else {
            return;
        };
        let datos = Arc::clone(self);
        let r = tokio::task::spawn_blocking(move || {
            let _turno = datos.escritor.lock().unwrap_or_else(|e| e.into_inner());
            let resumen = datos
                .monedas()
                .iter()
                .filter(|(_, d)| !d.dentro.is_empty())
                .map(|(s, d)| (s.clone(), d.dentro.clone()))
                .collect();
            guarda(&ruta, &resumen)
        })
        .await;
        if !matches!(r, Ok(Ok(()))) {
            eprintln!("no se guardaron los minutos: {r:?}");
        }
    }

    async fn todas(self: &Arc<Self>, b: &impl Bolsa, nombres: &[String], fin: u64) {
        tokio::join!(
            self.trae(b, Fuente::Contado, nombres, fin),
            self.trae(b, Fuente::Abierto, nombres, fin),
            self.trae(b, Fuente::Dentro, nombres, fin),
        );
    }
}

fn lee(ruta: &Path) -> std::io::Result<Resumen> {
    match std::fs::read(ruta) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(std::io::Error::other),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Mapa::new()),
        Err(e) => Err(e),
    }
}

fn guarda(ruta: &Path, datos: &Resumen) -> std::io::Result<()> {
    write_atomic(
        ruta,
        &serde_json::to_vec(datos).map_err(std::io::Error::other)?,
    )
}

/// Vive tanto como la vigilancia. Al terminar o al cambiar de corte se cancelan las
/// peticiones pendientes, sin esperar a la red ni dejar tareas sueltas.
#[derive(Default)]
pub(super) struct Descargas {
    datos: Arc<Datos>,
    tareas: JoinSet<()>,
}

impl Descargas {
    pub(super) fn nuevas(config: Configuracion<'_>) -> Self {
        let mut nombre = config.estado.as_os_str().to_owned();
        nombre.push(".minutos.json");
        let ruta = PathBuf::from(nombre);
        let direccion = std::env::var_os("TG_DIRECCION_SEIS").unwrap_or_default();
        if se_pisan(&ruta, config.alto)
            || (!direccion.is_empty() && se_pisan(&ruta, Path::new(&direccion)))
        {
            eprintln!("la ruta de los minutos se pisa con otra salida, se usarán sólo en memoria");
            return Self::default();
        }
        Self {
            datos: Arc::new(Datos {
                ruta: Some(ruta),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    pub(super) async fn trae<B: Bolsa>(
        &mut self,
        b: &B,
        fondo: Option<Arc<B>>,
        nombres: Vec<String>,
        fin: u64,
    ) {
        self.interrumpe();
        self.datos.monedas().retain(|s, d| {
            if !nombres.contains(s) {
                return false;
            }
            // También se acota lo de las candidatas que el modelo deja fuera.
            d.contado
                .retain(|t, _| (fin - HORAS_CONTADO * HORA_MS..fin).contains(t));
            d.abierto
                .retain(|t, _| (fin - HORAS_ABIERTO * HORA_MS..fin).contains(t));
            d.dentro
                .retain(|t, _| (fin - HORAS_DENTRO * HORA_MS..fin).contains(t));
            true
        });
        if let Some(bolsa) = fondo {
            let datos = Arc::clone(&self.datos);
            self.tareas
                .spawn(async move { datos.todas(&*bolsa, &nombres, fin).await });
            while let Some(r) = self.tareas.join_next().await {
                if let Err(e) = r {
                    if !e.is_cancelled() {
                        eprintln!("se interrumpieron los datos adicionales: {e}");
                    }
                }
            }
        } else {
            // --mirar y pruebas sin una vigilancia a la que devolver las tareas.
            self.datos.todas(b, &nombres, fin).await;
        }
    }

    pub(super) fn interrumpe(&mut self) {
        self.tareas.abort_all();
    }

    pub(super) fn coloca(
        &self,
        nombres: &[String],
        fin: u64,
        cache: &mut Mapa<Historia>,
        mut dormidas: Mapa<Vec<[f64; DORMIDAS]>>,
    ) {
        let mut m = self.datos.monedas();
        for s in nombres {
            if let Some(h) = cache.get_mut(s) {
                let mut f = m.get_mut(s).map(|d| d.fila(fin)).unwrap_or_default();
                f.dormidas = dormidas.remove(s).unwrap_or_default();
                h.fuera.mas = f;
            }
        }
    }
}

pub(super) async fn dormidas(
    nombres: &[String],
    cache: &Mapa<Historia>,
) -> Mapa<Vec<[f64; DORMIDAS]>> {
    // El cálculo lleva memoria desde la primera vela. Se copia sólo la serie base para
    // poder soltar la tarea sin perder la caché si se agota el tiempo.
    let series: Vec<_> = nombres
        .iter()
        .map(|s| {
            let h = &cache[s];
            (
                s.clone(),
                Historia {
                    ultima: h.ultima,
                    columnas: h.columnas.clone(),
                    fuera: Default::default(),
                },
            )
        })
        .collect();
    tokio::task::spawn_blocking(move || {
        let cuando: Vec<_> = (0..18).rev().map(|i| HORAS - 1 - i * PASO).collect();
        series
            .into_iter()
            .map(|(s, h)| (s, signal_engine::dormidas::dormidas(&h.serie(), &cuando)))
            .collect::<Mapa<_>>()
    })
    .await
    .unwrap_or_else(|e| {
        eprintln!("sin dormidas: {e}");
        Mapa::new()
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    const FIN: u64 = 1_797_724_800_000;
    const H: u64 = HORA_MS;
    const S: &str = "BTCUSDT";

    #[test]
    fn la_fila_acaba_en_el_cierre_aunque_lleguen_paginas_sueltas() {
        let mut d = DeMas::default();
        assert!(d.fila(FIN).dentro.is_empty());
        d.contado.extend([
            (FIN - H, [3.0; 3]),
            (FIN - 3 * H, [1.0; 3]),
            (FIN, [9.0; 3]),
            (FIN - 901 * H, [8.0; 3]),
        ]);
        d.abierto.insert(FIN - 2 * H, [4.0; 4]);
        d.dentro.insert(FIN - 240 * H, [5.0; 12]);
        let f = d.fila(FIN);
        let m = f.medidas(&[12.0]);
        assert_eq!(m.volumen, [12.0]);
        assert_eq!(m.contado.len(), 900);
        assert_eq!(m.contado[897], [1.0; 3]);
        assert!(m.contado[898][0].is_nan());
        assert_eq!(m.contado[899], [3.0; 3]);
        assert_eq!(m.abierto[243], [4.0; 4]);
        assert!(m.abierto[244][2].is_nan());
        assert_eq!(m.dentro[0], [5.0; 12]);
        assert!(m.dentro[239][0].is_nan());
        assert_eq!(d.contado.len(), 2);
    }

    // Ejemplo de klines de la documentación de Binance con el periodo y las marcas de la prueba.
    fn vela(t: u64, paso: u64) -> Value {
        json!([
            t,
            "0.01634790",
            "0.80000000",
            "0.01575800",
            "0.01577100",
            "148976.11427815",
            t + paso - 1,
            "2434.19055334",
            308,
            "1756.87402397",
            "28.46694368",
            "0"
        ])
    }

    #[test]
    fn contado_prefiere_el_nombre_corto_y_solo_lee_velas_cerradas_en_orden() {
        let lista = json!({"symbols":[
            {"symbol":"PEPEUSDT","status":"TRADING","isSpotTradingAllowed":true},
            {"symbol":"1000PEPEUSDT","status":"TRADING"},
            {"symbol":"1000OTRAUSDT","status":"TRADING"},
            {"symbol":"VIEJAUSDT","status":"BREAK"}
        ]});
        let m = mercados(&lista).unwrap();
        for s in ["1000000PEPEUSDT", "1000PEPEUSDT", "1MPEPEUSDT"] {
            assert_eq!(nombre(s, &m), Some("PEPEUSDT"));
        }
        assert_eq!(nombre("1000OTRAUSDT", &m), Some("1000OTRAUSDT"));
        assert_eq!(nombre("VIEJAUSDT", &m), None);
        let mut mala = vela(FIN - 2 * H, H);
        mala[10] = json!("NaN");
        let mut repetida = vela(FIN - 3 * H, H);
        repetida[4] = json!("777");
        let v = json!([
            vela(FIN - 3 * H, H),
            repetida,
            vela(FIN - 4 * H, H),
            mala,
            vela(FIN - H, H),
            vela(FIN, H)
        ]);
        let x = velas(S, &v, FIN - 4 * H, FIN, H).unwrap();
        assert_eq!(
            x,
            [
                (FIN - 3 * H, [0.015771, 2434.19055334, 28.46694368]),
                (FIN - H, [0.015771, 2434.19055334, 28.46694368])
            ]
        );
        let p = pide_velas(S, FIN - 900 * H, FIN, H).unwrap();
        assert_eq!(p.origen(), CONTADO);
        assert_eq!(p.coste.peso, 2);
        assert!(p.consulta.ends_with("limit=900"));
    }

    #[test]
    fn abierto_a_la_hora_en_punto_y_despues_el_ultimo_de_cada_hora() {
        let oi = |t| {
            json!({"symbol":S,"sumOpenInterest":"20403.12345678",
            "sumOpenInterestValue":"176196512.12345678","CMCCirculatingSupply":"16500000", "timestamp":t})
        };
        let grandes = |t, x: &str| {
            json!({"symbol":S, "longShortRatio":x,
            "longAccount":"0.5344","shortAccount":"0.4238","timestamp":t})
        };
        let todos = json!({"symbol":S,"longShortRatio":"0.1960","longAccount":"0.6622",
                          "shortAccount":"0.3378","timestamp":FIN});
        let mut d = DeMas::default();
        let p = pide_abierto(S, INTERES, FIN, true).unwrap();
        assert!(p.consulta.contains("period=1h&limit=500"));
        assert_eq!((p.origen(), p.coste.peso), (MERCADO, 0));
        for (ruta, v) in [
            (INTERES, json!([oi(FIN - H), oi(FIN), oi(FIN + H)])),
            (GRANDES, json!([grandes(FIN, "1.4342")])),
            (TODOS, json!([todos])),
        ] {
            d.abre(S, ruta, &v, FIN, true).unwrap();
        }
        assert_eq!(
            d.abierto[&(FIN - H)],
            [20403.12345678, 176196512.12345678, 1.4342, 0.196]
        );
        assert_eq!(d.abierto.len(), 2);
        let p = pide_abierto(S, GRANDES, FIN, false).unwrap();
        assert!(p.consulta.contains("period=5m"));
        assert!(p.consulta.contains(&format!("startTime={}", FIN - 5 * H)));
        assert!(p.consulta.contains(&format!("endTime={}", FIN - 1)));
        let v = json!([
            grandes(FIN - H, "1.1"),
            grandes(FIN - 5 * MINUTO, "1.9"),
            grandes(FIN - 5 * MINUTO, "2"),
            grandes(FIN - 10 * MINUTO, "3"),
            grandes(FIN, "4")
        ]);
        d.abre(S, GRANDES, &v, FIN, false).unwrap();
        assert_eq!(d.abierto[&(FIN - H)][2..], [1.9, 0.196]);
    }

    #[test]
    fn un_hueco_de_mas_de_cinco_horas_vuelve_a_pedir_la_serie_entera() {
        let mut abierto = Horas::<4>::new();
        assert!(entera(&abierto, 0, FIN));
        abierto.insert(FIN - 6 * H, [1.0, 1.0, f64::NAN, 1.0]);
        assert!(!entera(&abierto, 0, FIN), "las cinco que faltan caben");
        assert!(entera(&abierto, 2, FIN), "ésa no llegó nunca");
        assert!(entera(&abierto, 0, FIN + 4 * H), "un corte entero perdido");
    }

    #[test]
    fn minutos_usan_la_hora_previa_y_no_arrastran_la_vela_abierta() {
        let inicio = FIN - 2 * H;
        let mut v: Vec<_> = (0..=120)
            .map(|i| vela(inicio + i * MINUTO, MINUTO))
            .collect();
        v[59][4] = json!("0.014");
        v[120][7] = json!("99999999");
        let horas = suma_minutos(S, &Value::Array(v), inicio, FIN).unwrap();
        assert_eq!(horas.len(), 1);
        let (t, h) = horas[0];
        assert_eq!(t, FIN - H);
        assert!((h[3] - 60.0 * 2434.19055334).abs() < 1e-7);
        assert!((h[4] - (0.015771_f64 / 0.014).ln().powi(2)).abs() < 1e-12);
        assert_eq!(h[11], 60.0);
        let mut g = Gobernador::nuevo();
        let paginas = faltan(&BTreeMap::new(), FIN);
        assert_eq!(paginas.len(), 10);
        assert_eq!(paginas[0], (FIN - 25 * H, FIN));
        assert_eq!(paginas[9].0, FIN - 241 * H);
        for (a, z) in paginas {
            let p = pide_velas(S, a, z, MINUTO).unwrap();
            assert_eq!(
                (p.ruta, p.origen(), p.prioridad, p.coste.peso),
                (VELAS, MERCADO, CallPriority::Batch, 10)
            );
            assert!(p.consulta.contains("interval=1m"));
            assert!(p.consulta.ends_with("limit=1500"));
            let r = g.reservar_minutos(&p, 0).unwrap();
            g.puerta.cerrar(r, Desenlace::SinRespuesta, 0);
        }
        assert_eq!(g.puerta.uso_local(0)[0], 100);
    }

    #[tokio::test]
    async fn del_disco_solo_se_repone_el_hueco_y_lo_nuevo_con_su_hora_anterior() {
        let dir = std::env::temp_dir().join(format!("minutos_seis_{}", std::process::id()));
        let ruta = dir.join("estado.json.minutos.json");
        let nuevo = || {
            Arc::new(Datos {
                ruta: Some(ruta.clone()),
                ..Default::default()
            })
        };
        let antes = nuevo();
        let mut d = DeMas::default();
        for i in 1..=240 {
            let mut h = [i as f64; 12];
            h[11] = 60.0;
            d.dentro.insert(FIN - i * H, h);
        }
        d.dentro.remove(&(FIN - 6 * H));
        antes.monedas().insert(S.into(), d);
        antes.guardar().await;
        let despues = nuevo();
        despues.leer(FIN + 4 * H).await;
        let m = despues.monedas();
        assert_eq!(m[S].dentro[&(FIN - H)][0], 1.0);
        let paginas = faltan(&m[S].dentro, FIN + 4 * H);
        assert_eq!(
            paginas,
            [(FIN - H, FIN + 4 * H), (FIN - 7 * H, FIN - 5 * H)]
        );
        for ((a, z), n) in paginas.into_iter().zip([300, 120]) {
            let p = pide_velas(S, a, z, MINUTO).unwrap();
            assert!(p.consulta.ends_with(&format!("limit={n}")));
            assert_eq!(p.coste.peso, 2);
        }
        assert!(!ruta.with_extension("json.tmp").exists());
        std::fs::remove_file(ruta).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn los_fallos_van_al_final_solo_en_su_cola() {
        let datos = Datos::default();
        let nombres = ["Z", "C", "B", "A"].map(String::from);
        let fallo = |s: &str| {
            datos.monedas().entry(s.into()).or_default().fallo[Fuente::Contado as usize] =
                Some(Instant::now());
        };
        fallo("B");
        tokio::time::advance(Duration::from_secs(1)).await;
        fallo("Z");
        assert_eq!(datos.orden(Fuente::Contado, &nombres), ["C", "A", "B", "Z"]);
        assert_eq!(datos.orden(Fuente::Dentro, &nombres), nombres);
    }

    #[tokio::test(start_paused = true)]
    async fn un_castigo_dura_al_menos_diez_minutos_y_respeta_retry_after() {
        for (estado, pide, segundos) in [
            (403, None, 600),
            (418, Some(30), 600),
            (429, Some(901), 901),
        ] {
            let mut cola = Cola::default();
            let otra = Cola::default();
            assert!(cola.recibe(Respuesta::Castigo(estado, pide)).is_err());
            tokio::time::advance(Duration::from_secs(segundos - 1)).await;
            assert!(cola.detenida() && !otra.detenida());
            tokio::time::advance(Duration::from_secs(1)).await;
            assert!(!cola.detenida());
        }
    }
}
