//! De lunes a viernes: lo que vale cada contrato y lo que vale su acción, minuto a minuto, que es lo que mira
//! [`strategy_core::bolsa_abierta`]. Las velas de un minuto se piden al arrancar y donde haya quedado un hueco; el resto del
//! tiempo, cada vez que se decide se apunta lo que valen todos, que llega en una pregunta por lista. Si se decide varias veces
//! por minuto, los minutos de la última hora se cuentan hacia atrás desde ese momento, y no desde el minuto en punto; los de
//! antes se resumen una vez por minuto, y así decidir otra vez cuesta dos milésimas y no cuarenta.
use super::cerrada::Vivo;
use super::oido::{Cambios, Canal};
use super::*;
use futures_util::future::{join_all, try_join};
use strategy_core::bolsa_abierta::{self as regla, Cerca, Espera, Nota, Viejos, CERCA};
use strategy_core::cartera_junta::Ahora;

/// Velas de un minuto que se piden de una vez. Con una más, Binance cobra el doble.
const DE_UNA: usize = 1_000;
/// Cuántos minutos seguidos pueden faltar sin volver a pedirlos: con el último que se supo basta.
const HUECO: usize = 3;

/// Lo que valían un contrato y su índice, en logaritmos. `NaN` si no se sabe.
#[derive(Default)]
struct Fila {
    /// Al acabar cada minuto, desde las 00:00 UTC de la víspera.
    minutos: [Vec<f64>; 2],
    /// Al acabar cada rato de la última hora. Los del mismo momento de cada minuto van seguidos: son los que se miran juntos.
    ratos: [Vec<f64>; 2],
}

// Sólo existe durante una tanda de simulaciones con el mismo modelo y la misma cinta.
#[cfg(feature = "repaso-noche")]
#[derive(Debug, Default)]
pub(super) struct Tabla {
    filas: BTreeMap<String, Dicen>,
    reserva: usize,
    por_precio: bool,
    pub(super) calculadas: u64,
    pub(super) reutilizadas: u64,
}

#[cfg(feature = "repaso-noche")]
impl Tabla {
    pub(super) fn nueva(por_precio: bool) -> Self {
        Self {
            por_precio,
            ..Self::default()
        }
    }
}

pub(super) struct Minutero {
    #[cfg(feature = "repaso-noche")]
    repaso: Option<(Arc<Mutex<Tabla>>, String)>,
    desde: u64,
    /// Cuántas veces por minuto se decide, y se apunta.
    veces: usize,
    /// Los ratos que habían pasado desde el principio de los tiempos la última vez que se apuntó.
    van: usize,
    filas: Mapa<Fila>,
    /// De los que no han llegado sus minutos. El precio que dé la bolsa para su acción sale entonces de no se sabe dónde: el de
    /// OpenAI, de sus propias operaciones. Lo aprendido no ha visto ninguno así, y no se le pregunta por ellos.
    sin_minutos: BTreeSet<String>,
    /// Lo de hace más de una hora, y en qué minuto se resumió.
    viejos: Option<(u64, Viejos)>,
    /// Cuándo se vio por última vez que un contrato se había movido como si hubiera una noticia.
    noticias: Mapa<u64>,
    cierres: Cierres,
}

impl Default for Minutero {
    fn default() -> Self {
        Self {
            #[cfg(feature = "repaso-noche")]
            repaso: None,
            desde: 0,
            veces: 1,
            van: 0,
            filas: Mapa::new(),
            sin_minutos: BTreeSet::new(),
            viejos: None,
            noticias: Mapa::new(),
            cierres: Cierres::default(),
        }
    }
}

/// Desde qué minuto hay que volver a pedir, si es que falta algo hasta `van`.
fn falta(x: &[f64], van: usize) -> Option<usize> {
    let mut seguidos = 0;
    for i in 0..van {
        let hay = x.get(i).is_some_and(|x| x.is_finite());
        seguidos = if hay { 0 } else { seguidos + 1 };
        if seguidos > HUECO {
            return Some(i + 1 - seguidos);
        }
    }
    None
}

/// Los cierres de las velas de un minuto que falten, con la hora a la que empezó cada una.
async fn trae(
    b: &impl Bolsa,
    simbolo: &str,
    indice: bool,
    desde: u64,
    hay: &[f64],
) -> Resultado<Vec<(u64, f64)>> {
    let mut salida = Vec::new();
    let van = regla::minutos(b.ahora());
    let Some(primero) = falta(hay, van) else {
        return Ok(salida);
    };
    for i in (primero..van).step_by(DE_UNA) {
        let datos = b
            .datos(Dato::Minutos {
                simbolo,
                desde: desde + i as u64 * MINUTO_MS,
                n: DE_UNA.min(van - i),
                indice,
            })
            .await?;
        for fila in filas(&datos)? {
            let t = fila[0].as_u64().ok_or("vela sin hora")?;
            // La de este minuto todavía no ha acabado
            if t + MINUTO_MS <= b.ahora() {
                salida.push((t, numero(&fila[4])?));
            }
        }
    }
    Ok(salida)
}

fn vispera(ahora: u64) -> u64 {
    (ahora / MS_POR_DIA_UTC).saturating_sub(1) * MS_POR_DIA_UTC
}

enum Cierre {
    Pendiente,
    Reintentar(u64),
    Precio(f64),
}

#[derive(Default)]
struct Cierres {
    // Un precio por minuto de cierre y símbolo, compartido entre grupos.
    por_minuto: BTreeMap<u64, Mapa<Cierre>>,
    viajes: JoinSet<(u64, String, Cierre)>,
    segundo: u64,
}

fn ultimo_cierre(datos: &Value, minuto: u64) -> Option<f64> {
    let con_tratos = |f: &Value| {
        let t = f[0].as_u64()?;
        let hace = minuto.checked_sub(t)?;
        (f[8].as_u64()? > 0).then_some(())?;
        (hace <= HORA_MS && hace % MINUTO_MS == 0).then(|| (t, numero(&f[4]).ok()))
    };
    let candidatas = filas(datos).ok()?.iter().filter_map(con_tratos);
    let (_, p) = candidatas.max_by_key(|x| x.0)?;
    let p = p?;
    (p > 0.).then(|| p.ln())
}

async fn trae_cierre(b: Arc<impl Bolsa>, s: String, t: u64) -> (u64, String, Cierre) {
    let consulta = Dato::Minutos {
        simbolo: &s,
        desde: t.saturating_sub(HORA_MS),
        n: 61,
        indice: false,
    };
    let datos = b.datos(consulta).await.ok();
    let cierre = match datos.and_then(|v| ultimo_cierre(&v, t)) {
        Some(p) => Cierre::Precio(p),
        None => Cierre::Reintentar(b.ahora() + MINUTO_MS),
    };
    (t, s, cierre)
}

impl Minutero {
    #[cfg(feature = "repaso-noche")]
    pub(super) fn comparte(&mut self, tabla: &Arc<Mutex<Tabla>>, ahora: u64, nombres: &[&str]) {
        let anterior = self.repaso.take().map(|(_, h)| h);
        let datos =
            serde_json::to_vec(&(anterior, ahora / MINUTO_MS, self.veces, nombres)).unwrap();
        self.repaso = Some((tabla.clone(), crate::model_manifest::sha256_hex(&datos)));
    }

    // El reloj puede saltarse una mirada mientras espera una orden. La hora sola no basta.
    #[cfg(feature = "repaso-noche")]
    fn clave(
        &mut self,
        nombres: &[String],
        mirada: &Mirada,
    ) -> Option<(Arc<Mutex<Tabla>>, String)> {
        let (tabla, historia) = self.repaso.as_mut()?;
        let mut datos = historia.as_bytes().to_vec();
        datos.extend(self.van.to_le_bytes());
        for s in nombres {
            datos.extend((s.len() as u64).to_le_bytes());
            datos.extend(s.as_bytes());
            for mapa in [&mirada.precios, &mirada.indices] {
                datos.extend(mapa.get(s).copied().unwrap_or(f64::NAN).to_le_bytes());
            }
        }
        *historia = crate::model_manifest::sha256_hex(&datos);
        // El diferencial de hoy interviene en esta nota, no en la historia del próximo minuto.
        datos.clear();
        datos.extend(historia.as_bytes());
        for s in nombres {
            datos.extend(
                mirada
                    .libros
                    .get(s)
                    .copied()
                    .map_or(f64::NAN, hueco)
                    .to_le_bytes(),
            );
        }
        Some((tabla.clone(), crate::model_manifest::sha256_hex(&datos)))
    }

    pub(super) fn invalidar(&mut self) {
        self.viejos = None;
        self.cierres.segundo = 0;
    }

    /// Una hora de adelanto, también al arrancar en mitad de la ventana. Nunca se espera en la mesa.
    pub(super) fn pide_cierres(&mut self, b: &Arc<impl Bolsa>, a: &Aperturas) {
        let ahora = b.ahora();
        if self.cierres.segundo == ahora / 1000 {
            return;
        }
        self.recibe_cierres();
        let c = &mut self.cierres;
        c.segundo = ahora / 1000;
        c.por_minuto
            .retain(|t, _| ahora.saturating_sub(*t) < 6 * MS_POR_DIA_UTC);
        for (s, t) in a.antiguas(ahora, ahora + HORA_MS) {
            let x = &a.0[s];
            let otros = x.otros.iter().map(|(s, _)| s);
            let grupo = x.grupo.iter().flat_map(|(g, _)| g);
            let precios = c.por_minuto.entry(t).or_default();
            for s in std::iter::once(s).chain(otros).chain(grupo) {
                match precios.get(s) {
                    None => {}
                    Some(Cierre::Reintentar(u)) if ahora >= *u => {}
                    _ => continue,
                }
                precios.insert(s.clone(), Cierre::Pendiente);
                c.viajes.spawn(trae_cierre(b.clone(), s.clone(), t));
            }
        }
    }

    fn recibe_cierres(&mut self) {
        while let Some(r) = self.cierres.viajes.try_join_next() {
            let Ok((t, s, cierre)) = r else { continue };
            if let Some(m) = self.cierres.por_minuto.get_mut(&t) {
                m.insert(s, cierre);
            }
        }
    }

    /// Cada cuánto se va a decidir. Si cambia, se empieza de nuevo.
    pub(super) fn a_ritmo(&mut self, cada: u64) {
        let veces = (MINUTO_MS / cada) as usize;
        if veces != self.veces {
            *self = Self {
                veces,
                cierres: std::mem::take(&mut self.cierres),
                ..Default::default()
            };
        }
    }

    /// Tira lo de antes de la víspera.
    fn al_dia(&mut self, ahora: u64) {
        let desde = vispera(ahora);
        let sobran = (desde.saturating_sub(self.desde) / MINUTO_MS) as usize;
        for x in self.filas.values_mut().flat_map(|f| &mut f.minutos) {
            x.drain(..sobran.min(x.len()));
        }
        self.desde = desde;
    }

    /// Dónde va un rato entre los de la última hora.
    fn sitio(veces: usize, rato: usize) -> usize {
        rato % veces * CERCA + rato / veces % CERCA
    }

    /// Apunta lo que valen ahora todos: es con lo que acaba el último rato.
    pub(super) fn apunta(&mut self, ahora: u64, precios: &Mapa<f64>, indices: &Mapa<f64>) {
        self.recibe_cierres();
        self.al_dia(ahora);
        let (veces, minuto) = (self.veces, regla::minutos(ahora));
        let van = (ahora / (MINUTO_MS / veces as u64)) as usize;
        let antes = std::mem::replace(&mut self.van, van);
        let saltados = van.saturating_sub(antes + 1).min(veces * CERCA);
        for (s, fila) in &mut self.filas {
            let filas = fila.minutos.iter_mut().zip(&mut fila.ratos);
            for ((minutos, ratos), valen) in filas.zip([precios, indices]) {
                let vale = valen.get(s).map_or(f64::NAN, |p| p.ln());
                minutos.resize(minuto, f64::NAN);
                // El primero que se mira en cada minuto es el del minuto en punto
                if minutos[minuto - 1].is_nan() {
                    minutos[minuto - 1] = vale;
                }
                ratos.resize(veces * CERCA, f64::NAN);
                // Si se pasó alguno, en menos de un minuto vale el último que se miró; si fueron más, no se sabe
                let ultimo = if saltados < veces {
                    ratos[Self::sitio(veces, antes)]
                } else {
                    f64::NAN
                };
                for rato in van - saltados..van {
                    ratos[Self::sitio(veces, rato)] = ultimo;
                }
                ratos[Self::sitio(veces, van)] = vale;
            }
        }
    }

    /// Pide lo que falte de estos contratos. Dos pasadas: la primera puede tardar minutos, y la segunda trae los que han
    /// pasado mientras tanto. Si uno no llega, se queda con lo que hay y se vuelve a pedir a la hora siguiente. `sigue`, si aún
    /// hacen falta.
    pub(super) async fn completa(
        &mut self,
        b: &impl Bolsa,
        nombres: &[&str],
        sigue: impl Fn() -> bool,
    ) -> Resultado<()> {
        self.viejos = None;
        self.filas.retain(|s, _| nombres.contains(&s.as_str()));
        for s in nombres {
            self.filas.entry((*s).into()).or_default();
        }
        for _ in 0..2 {
            for juntos in nombres.chunks(8) {
                if !sigue() {
                    return Err("corte vencido".into());
                }
                self.al_dia(b.ahora());
                let (desde, filas) = (self.desde, &self.filas);
                let piden = juntos.iter().map(|s| {
                    let [precio, indice] = &filas[*s].minutos;
                    try_join(
                        trae(b, s, false, desde, precio),
                        trae(b, s, true, desde, indice),
                    )
                });
                for (s, llega) in juntos.iter().zip(join_all(piden).await) {
                    let (precio, indice) = match llega {
                        Ok(llega) => llega,
                        Err(e) => {
                            println!("BOLSA {s} sin minutos: {e}");
                            self.sin_minutos.insert((*s).into());
                            continue;
                        }
                    };
                    self.sin_minutos.remove(*s);
                    // Si mientras llegaban ha empezado otro día, lo de antes de la víspera ya no cabe
                    self.al_dia(b.ahora());
                    let fila = self.filas.entry((*s).into()).or_default();
                    for (x, nuevos) in fila.minutos.iter_mut().zip([precio, indice]) {
                        for (t, p) in nuevos {
                            let Some(i) = t.checked_sub(self.desde) else {
                                continue;
                            };
                            let i = (i / MINUTO_MS) as usize;
                            if i >= x.len() {
                                x.resize(i + 1, f64::NAN);
                            }
                            x[i] = p.ln();
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// El que ha tenido una noticia la sigue teniendo todo su rato, aunque se viera un solo segundo y no haya quedado en ningún
    /// minuto en punto.
    fn recuerda_lo_dicho(&mut self, nombres: &[String], mut dicen: Dicen, ahora: u64) -> Dicen {
        dicen.notas = self.recuerda(nombres, dicen.notas, ahora);
        dicen
    }

    fn recuerda(&mut self, nombres: &[String], notas: Vec<Nota>, ahora: u64) -> Vec<Nota> {
        let hace = |t: u64| (ahora.saturating_sub(t) / MINUTO_MS) as usize;
        self.noticias.retain(|_, t| hace(*t) < regla::CALLA);
        nombres
            .iter()
            .zip(notas)
            .map(|(s, n)| self.recuerda_una(s, n, ahora))
            .collect()
    }

    fn recuerda_una(&mut self, s: &str, nota: Nota, ahora: u64) -> Nota {
        let hace = |t: u64| (ahora.saturating_sub(t) / MINUTO_MS) as usize;
        match nota {
            Nota::Noticia(_, minutos) => {
                let t = ahora.saturating_sub(minutos as u64 * MINUTO_MS);
                let visto = match self.noticias.get_mut(s) {
                    Some(v) => v,
                    None => self.noticias.entry(s.to_owned()).or_default(),
                };
                *visto = t.max(*visto);
                nota
            }
            Nota::Puntos(x) | Nota::Sitio(x, _) => match self.noticias.get(s) {
                Some(t) if hace(*t) < regla::CALLA => Nota::Noticia(x, hace(*t)),
                _ => nota,
            },
            _ => nota,
        }
    }

    /// Resume lo de hace más de una hora, si ha acabado otro minuto o si hay otro `dia`.
    fn resume(&mut self, dia: &regla::Dia, nombres: &[String], ahora: u64) {
        let minuto = ahora / MINUTO_MS;
        if (self.viejos.as_ref()).is_some_and(|(de, _)| *de == minuto) {
            return;
        }
        let hasta = regla::minutos(ahora) - CERCA;
        let antes = self.viejos.take().map(|(_, v)| v);
        let suyos = |i: usize| {
            let [precio, indice] = &self.filas.get(&nombres[i])?.minutos;
            Some([precio.get(..hasta)?, indice.get(..hasta)?])
        };
        self.viejos = dia.viejos(suyos, antes).map(|v| (minuto, v));
    }

    /// Lo que se ha movido un contrato, en logaritmos, desde el minuto que empieza en `desde` hasta el que acaba en `hasta`.
    fn movido(&self, s: &str, desde: u64, hasta: u64) -> Option<f64> {
        let precio = &self.filas.get(s)?.minutos[0];
        let vale = |t: u64| precio.get((t.checked_sub(self.desde)? / MINUTO_MS) as usize);
        let inicial = if desde < self.desde {
            let Cierre::Precio(p) = self.cierres.por_minuto.get(&desde)?.get(s)? else {
                return None;
            };
            p
        } else {
            vale(desde)?
        };
        let x = vale(hasta.checked_sub(MINUTO_MS)?)? - inicial;
        x.is_finite().then_some(x)
    }

    /// La última hora de un contrato, contada hacia atrás desde el último rato que se apuntó. De cuando no se miraba se sabe lo
    /// del minuto en punto.
    fn cerca(&self, simbolo: &str, hueco: f64) -> Option<Cerca> {
        let fila = self.filas.get(simbolo)?;
        let ultima = |[minutos, ratos]: [&Vec<f64>; 2]| {
            let sitio = Self::sitio(self.veces, self.van);
            let (sus, ahora) = (ratos.get(sitio / CERCA * CERCA..)?, sitio % CERCA);
            Some(std::array::from_fn(|k| {
                // El más viejo, el que va detrás del de ahora
                let rato = sus[(ahora + 1 + k) % CERCA];
                match rato.is_nan() {
                    true => minutos[minutos.len() - CERCA + k],
                    false => rato,
                }
            }))
        };
        let [precio, indice] = [0, 1].map(|j| ultima([&fila.minutos[j], &fila.ratos[j]]));
        let tiene = !self.sin_minutos.contains(simbolo);
        Some(Cerca {
            precio: precio?,
            indice: indice?.map(|x| if tiene { x } else { f64::NAN }),
            hueco,
        })
    }
}

/// Lo que hace falta saber cada vez que se decide, todo de la bolsa real.
#[derive(Clone, Debug, Default)]
pub(super) struct Mirada {
    /// Lo que vale cada contrato, y lo que vale su acción.
    pub(super) precios: Mapa<f64>,
    pub(super) indices: Mapa<f64>,
    /// Lo mejor que dan por él y lo mejor que piden.
    pub(super) libros: Mapa<(f64, f64)>,
}

impl Mirada {
    /// Con la bolsa cerrada bastan los precios: `abierta`, si hace falta lo demás. Si se está escuchando, no se pregunta.
    pub(super) async fn pide(b: &impl Bolsa, abierta: bool) -> Resultado<Self> {
        let canal = b.canal().filter(|_| abierta);
        if let Some(m) = canal.and_then(Canal::mirada) {
            return Ok(m);
        }
        canal.inspect(|c| c.pregunta());
        let mut m = Self::por_red(b, [true, abierta, abierta]).await?;
        canal.inspect(|c| c.rellena(&m));
        if let Some(actual) = canal.and_then(Canal::mirada) {
            m.libros = actual.libros;
        }
        Ok(m)
    }

    /// La del minuto cuando al canal le faltaba lo que se decide y ya se había pedido: lo último que ha oído. Si entretanto se ha
    /// cortado, se pregunta todo: perder el minuto entero es peor.
    pub(super) async fn al_completar(
        b: &impl Bolsa,
        completan: &mut JoinSet<Resultado<()>>,
    ) -> Resultado<Self> {
        let _ = completan.join_next().await;
        match b.canal().and_then(Canal::reciente) {
            Some((m, _)) => Ok(m),
            None => Self::pide(b, true).await,
        }
    }

    pub(super) async fn por_red(b: &impl Bolsa, falta: [bool; 3]) -> Resultado<Self> {
        let solo_si = |dato, pedir| async move {
            match pedir {
                true => b.datos(dato).await,
                false => Ok(Value::Array(Vec::new())),
            }
        };
        let (precios, indices, libros) = tokio::try_join!(
            solo_si(Dato::Precios, falta[0]),
            solo_si(Dato::Indices, falta[1]),
            solo_si(Dato::LibrosReales, falta[2])
        )?;
        let vale = |v: &Value| numero(v).ok().filter(|x| *x > 0.0);
        let m = Self {
            precios: por_nombre(&precios, |v| vale(&v["price"]))?,
            indices: por_nombre(&indices, |v| vale(&v["indexPrice"]))?,
            libros: por_nombre(&libros, |v| {
                Some((vale(&v["bidPrice"])?, vale(&v["askPrice"])?))
            })?,
        };
        Ok(m)
    }

    #[cfg(test)]
    pub(super) fn solo(precios: Value) -> Self {
        let vale = |v: &Value| numero(&v["price"]).ok();
        Self {
            precios: por_nombre(&precios, vale).unwrap_or_default(),
            ..Self::default()
        }
    }
}

fn por_nombre<T>(lista: &Value, vale: impl Fn(&Value) -> Option<T>) -> Resultado<Mapa<T>> {
    Ok((filas(lista)?.iter())
        .filter_map(|v| Some((v["symbol"].as_str()?.to_owned(), vale(v)?)))
        .collect())
}

/// Lo que se espera que haga una acción de Asia cuando abra su bolsa. Mientras duerme, el precio de su contrato lo ponen los
/// clientes de Binance: se pasan por su cuenta, y siguen a medias a lo que hace el fondo de su país en Nueva York. En Hong Kong
/// se pasan con todos a la vez, y eso se deshace al abrir; lo que se queda es lo que hicieron en Nueva York Alibaba y los chips.
/// PREREGISTRO_LO_QUE_SE_ESPERA_AL_ABRIR.md.
#[derive(Debug, Default, Deserialize)]
#[serde(transparent)]
pub struct Aperturas(Mapa<Apertura>);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Apertura {
    /// Lo que pesa lo que se ha movido él desde que cerró su bolsa.
    propio: f64,
    /// Y lo que se han movido otros: cuáles y cuánto pesa cada uno.
    #[serde(default)]
    otros: Vec<(String, f64)>,
    /// Y la media de lo que se han movido todos los de un grupo: cuáles y cuánto pesa.
    grupo: Option<(Vec<String>, f64)>,
    /// Desde cuántos minutos antes de abrir se mira.
    antes: u64,
    /// Lo que tarda en llegar a su sitio después de abrir, en minutos. Hasta entonces se guarda lo que haya y no se abre nada.
    #[serde(default = "Apertura::llega")]
    llega: u64,
    /// Cuándo cerró su bolsa y cuándo vuelve a abrir, en milisegundos.
    sesiones: Vec<(u64, u64)>,
}

impl Apertura {
    fn coincide(&self, abre: u64, desde: u64, hasta: u64) -> bool {
        abre.saturating_sub(self.antes * MINUTO_MS) <= hasta
            && desde < abre.saturating_add(self.llega * MINUTO_MS)
    }

    fn llega() -> u64 {
        15
    }
}

impl Aperturas {
    /// Con menos puntos básicos que éstos no se abre.
    const MINIMO: f64 = 30.0;
    /// Lo que se ha movido cada uno no cuenta más que esto.
    const TOPE: f64 = 0.06;
    /// El último precio de su bolsa se toma cuando ya ha cerrado del todo: el del final del minuto que empieza entonces.
    const CERRADA_MS: u64 = 5 * MINUTO_MS;

    pub(super) fn lee(bytes: &[u8]) -> Option<Self> {
        let a: Self = serde_json::from_slice(bytes).ok()?;
        let peso = |x: f64| x.is_finite() && x.abs() <= 2.0;
        let bien = |(s, a): (&String, &Apertura)| {
            let mut vistos = BTreeSet::from([s]);
            let otros = a
                .otros
                .iter()
                .all(|(o, x)| o.ends_with("USDT") && vistos.insert(o) && peso(*x));
            // El propio contrato sí cuenta en la media de su grupo
            let mut suyos = BTreeSet::new();
            let grupo = (a.grupo.as_ref()).is_none_or(|(g, x)| {
                !g.is_empty()
                    && g.iter().all(|o| o.ends_with("USDT") && suyos.insert(o))
                    && peso(*x)
            });
            let dura = |(cerro, abre): &(u64, u64)| {
                let duerme = abre.saturating_sub(*cerro);
                (6 * HORA_MS..=5 * MS_POR_DIA_UTC).contains(&duerme) && a.antes < duerme / MINUTO_MS
            };
            s.ends_with("USDT")
                && peso(a.propio)
                && otros
                && grupo
                && a.antes > 0
                && a.llega <= 120
                && a.sesiones.iter().all(dura)
        };
        (!a.0.is_empty() && a.0.iter().all(bien)).then_some(a)
    }

    /// Sesiones que se mirarán entre ambos instantes y cuyo primer precio ya no cabe en el minutero.
    pub(super) fn antiguas(&self, desde: u64, hasta: u64) -> impl Iterator<Item = (&String, u64)> {
        let ayer = vispera(desde);
        self.0.iter().flat_map(move |(s, a)| {
            a.sesiones.iter().filter_map(move |&(cerro, abre)| {
                let t = cerro + Self::CERRADA_MS;
                (t < ayer && t >= HORA_MS && a.coincide(abre, desde, hasta)).then_some((s, t))
            })
        })
    }

    /// Tras la última apertura conocida no se supone que el calendario siga vigente.
    pub(super) fn agotado(&self, s: &str, ahora: u64) -> bool {
        self.0.get(s).is_some_and(|a| {
            !a.sesiones
                .iter()
                .any(|&(_, abre)| ahora < abre.saturating_add(a.llega * MINUTO_MS))
        })
    }

    /// Si ahora se le mira porque abre o acaba de abrir su bolsa.
    pub(super) fn abre(&self, s: &str, ahora: u64) -> bool {
        let suya = |a: &Apertura| a.sesiones.iter().any(|s| a.coincide(s.1, ahora, ahora));
        self.0.get(s).is_some_and(suya)
    }

    /// Cuántos contratos, y hasta cuándo se sabe.
    pub(super) fn cuantos(&self) -> (usize, u64) {
        let abren = self.0.values().flat_map(|a| &a.sesiones).map(|s| s.1);
        (self.0.len(), abren.max().unwrap_or_default())
    }

    /// Cambia la nota de los que están a punto de abrir, salvo si hay una noticia o no se sabe. Dice si sólo se guarda lo que
    /// haya, porque ya ha abierto o porque se espera poco.
    pub(super) fn mira(&self, s: &str, ahora: u64, nota: &mut Nota, minutos: &Minutero) -> bool {
        let Some(a) = self.0.get(s) else {
            return false;
        };
        let toca = |(_, abre): &&(u64, u64)| a.coincide(*abre, ahora, ahora);
        let Some((cerro, abre)) = a.sesiones.iter().find(toca) else {
            return false;
        };
        if !matches!(nota, Nota::Puntos(_) | Nota::Sitio(..)) {
            return ahora >= *abre;
        }
        let movido = |s: &str| {
            let x = minutos.movido(s, cerro + Self::CERRADA_MS, ahora.min(*abre))?;
            Some(x.clamp(-Self::TOPE, Self::TOPE))
        };
        // De los que no se sabe no se cuentan, pero hace falta la mitad
        let media = |g: &[String]| {
            let v: Vec<f64> = g.iter().filter_map(|s| movido(s)).collect();
            (2 * v.len() >= g.len()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        };
        let puntos = || {
            let mut x = a.propio * movido(s)?;
            for (otro, peso) in &a.otros {
                x += peso * movido(otro)?;
            }
            if let Some((grupo, peso)) = &a.grupo {
                x += peso * media(grupo)?;
            }
            Some(x * 1e4)
        };
        let puntos = puntos();
        let poco = puntos.is_some_and(|x| x.abs() < Self::MINIMO);
        *nota = match puntos {
            None => Nota::NoSeSabe,
            // Con un cero no se abre, y lo que se lleva se queda aunque la previsión vaya en contra
            Some(_) if poco => Nota::Puntos(0.0),
            Some(x) => Nota::Sitio(x, x.abs()),
        };
        poco || ahora >= *abre
    }

    /// De la previsión de una apertura, lo que se cuenta con que se cumpla en la hora que viene, en puntos básicos. Cuándo abre se
    /// sabe, y cuánto tarda en notarse, no: la mitad.
    pub(super) fn en_una_hora(nota: Nota) -> Espera {
        let sube = match nota {
            Nota::Puntos(x) | Nota::Sitio(x, _) => 0.5 * x,
            _ => f64::NAN,
        };
        Espera {
            sube,
            ..Espera::NADA
        }
    }
}

/// Lo que se sabe de cada uno en un momento, en el orden de `nombres`.
#[derive(Clone, Debug)]
pub(super) struct Dicen {
    pub(super) notas: Vec<Nota>,
    pub(super) espera: Vec<Espera>,
    /// Lo que se está moviendo cada uno de los que cuentan, y todos a la vez.
    pub(super) mueven: Ahora,
}

impl Dicen {
    pub(super) fn nada(n: usize) -> Self {
        Self {
            notas: vec![Nota::NoSeSabe; n],
            espera: vec![Espera::NADA; n],
            mueven: Ahora {
                varia: Vec::new(),
                conjunto: 0.0,
            },
        }
    }
}

pub(super) fn dicen(
    dia: &regla::Dia,
    sabe: &regla::Aprendido,
    nombres: &[String],
    mirada: &Mirada,
    ahora: u64,
    minutero: &mut Minutero,
    cuestan: bool,
) -> Resultado<Dicen> {
    if mirada.indices.is_empty() {
        return Err("no se sabe lo que valen las acciones".into());
    }
    minutero.apunta(ahora, &mirada.precios, &mirada.indices);
    #[cfg(feature = "repaso-noche")]
    let ficha = (minutero.clave(nombres, mirada)).map(|(t, c)| (t, format!("{c} {cuestan}")));
    #[cfg(feature = "repaso-noche")]
    if let Some((tabla, clave)) = &ficha {
        let mut t = tabla.lock().unwrap();
        if let Some(fila) = t.filas.get(clave).cloned() {
            t.reutilizadas += 1;
            if t.por_precio {
                minutero.resume(dia, nombres, ahora);
            }
            return Ok(minutero.recuerda_lo_dicho(nombres, fila, ahora));
        }
    }
    minutero.resume(dia, nombres, ahora);
    let (_, viejos) = minutero.viejos.as_ref().ok_or("faltan minutos")?;
    let cerca = |i: usize| {
        let s = &nombres[i];
        let hueco = mirada.libros.get(s).copied().map_or(f64::NAN, hueco);
        minutero.cerca(s, hueco)
    };
    let (notas, espera) = (dia.notas_y_espera(viejos, cerca, ahora, sabe, cuestan))
        .ok_or("contratos insuficientes")?;
    let dicen = Dicen {
        notas,
        espera,
        mueven: dia.se_mueven(cerca),
    };
    #[cfg(feature = "repaso-noche")]
    if let Some((tabla, clave)) = ficha {
        let mut t = tabla.lock().unwrap();
        t.calculadas += 1;
        let reserva = 512 + 96 * dicen.notas.len();
        if t.reserva + reserva <= 96_000_000 {
            t.filas.insert(clave, dicen.clone());
            t.reserva += reserva;
        }
    }
    Ok(minutero.recuerda_lo_dicho(nombres, dicen, ahora))
}

fn hueco((c, v): (f64, f64)) -> f64 {
    if v > c {
        (v - c) / (v + c) * 1e4
    } else {
        f64::NAN
    }
}

fn admite_entrada(nota: Nota, lado: Lado) -> bool {
    let puntos = match nota {
        Nota::Puntos(x) => x,
        Nota::Sitio(x, vale) if vale > 0. => x,
        _ => return false,
    };
    let signo = if lado == Lado::Compra { 1. } else { -1. };
    puntos.is_finite() && puntos * signo > regla::ENTRA
}

impl Motor {
    pub(super) fn invalidar_entrada(&mut self, id: u64, nota: Nota) -> bool {
        let Some(m) = &mut self.por_nota else {
            return false;
        };
        let Some(v) = self.seguimiento.get_mut(&id) else {
            return false;
        };
        let Some(lado) = v.entrada else { return false };
        if v.quitar || v.emergencia || admite_entrada(nota, lado) {
            return false;
        }
        let Some(s) = self.registro.pendientes.get(&id) else {
            return false;
        };
        v.quitar = true;
        if let Some(c) = m.get_mut(s) {
            c.vetada = true;
        }
        true
    }

    pub(super) fn nueva_nota(&mut self, confirmada: impl Fn(&str) -> bool) {
        if let Some(m) = &mut self.por_nota {
            for (s, c) in m {
                if c.vetada && confirmada(s) {
                    c.vetada = false;
                }
            }
        }
    }
}

/// Cada cuánto se miran, como mucho, todas las entradas que esperan cuando se mueve el mercado.
const REPASO: Duration = Duration::from_millis(250);

#[derive(Default)]
pub(super) struct Despertador {
    /// Se ha movido algo que comparten todos y aún no se han mirado las demás entradas.
    mercado: bool,
    repaso: Option<Instant>,
    ultima: Option<(usize, Nota)>,
    serie: Option<(u64, regla::EnVivo<Arc<DeSemana>>, Cambios)>,
    fallo: Option<u64>,
    lados: Mapa<f64>,
    pub(super) posiciones: Mapa<f64>,
    pub(super) pendiente: bool,
    pub(super) causa: Option<Instant>,
    fue_extra: bool,
    anterior: Option<Instant>,
    hora: Option<u64>,
    despertares: u64,
    tiempos: Vec<u32>,
}

impl Despertador {
    /// El rato en que se está: el minuto o, decidiendo más veces, la parte del minuto. En cada una la última hora se mira con
    /// otros precios.
    fn rato(v: &Vivo, ms: u64) -> u64 {
        ms / v.cada().clamp(1, MINUTO_MS)
    }
    fn vigente(&self, rato: u64) -> bool {
        matches!(&self.serie, Some((t, _, rx)) if *t == rato && !rx.is_closed())
    }
    pub(super) fn prepara(&mut self, c: &Canal, v: &Vivo, m: &Minutero, sabe: &Arc<DeSemana>) {
        let rato = Self::rato(v, v.mirado);
        if self.fallo == Some(rato) || self.vigente(rato) {
            return;
        }
        let anterior = self.serie.take().map(|(_, _, rx)| rx);
        self.pendiente = false;
        let (cerrada::Regla::Abierta(dia, _), Some((foto, rx))) =
            (&v.regla, c.sigue_precios(anterior))
        else {
            return;
        };
        let cerca = |i: usize| {
            let s = &v.nombres[i];
            // Del que aún no tiene precio, índice o libro no se sabe nada, y los demás siguen
            let ultimo = |m: &Mapa<f64>| m.get(s).map_or(f64::NAN, |x| x.ln());
            let mut c = m.cerca(s, foto.libros.get(s).copied().map_or(f64::NAN, hueco))?;
            c.precio[CERCA - 1] = ultimo(&foto.precios);
            c.indice[CERCA - 1] = ultimo(&foto.indices);
            Some(c)
        };
        let nuevo = |(_, viejos): &(u64, Viejos)| {
            regla::EnVivo::nuevo(dia, viejos, cerca, v.mirado, sabe.clone())
        };
        if let Some(vivo) = m.viejos.as_ref().and_then(nuevo) {
            if rx.is_empty() {
                for (k, s) in v.nombres.iter().enumerate() {
                    self.cruza(s, vivo.nota(k));
                }
            }
            self.serie = Some((rato, vivo, rx));
        } else {
            self.fallo = Some(rato);
            let hora = v.mirado / HORA_MS;
            una_vez(format!("BOLSA hora {hora} sin EnVivo, sigue el reloj"));
        }
    }

    fn rearmar(&mut self, s: &str) {
        if let Some(lado) = self.lados.get_mut(s) {
            *lado = 0.;
        }
    }

    pub(super) fn revisar(&mut self, v: &Vivo, motor: &mut Motor, ahora: u64) -> bool {
        let Some((k, nota)) = self.ultima.take() else {
            return false;
        };
        let s = &v.nombres[k];
        // Llegan cientos de precios por segundo. A las demás entradas se las mira como mucho cuatro veces.
        let todas = self.mercado && self.repaso.is_none_or(|t| t.elapsed() >= REPASO);
        if todas {
            (self.mercado, self.repaso) = (false, Some(Instant::now()));
        }
        // Un nuevo cruce durante el segundo de calma se decide al quedar libre.
        if motor
            .por_nota
            .as_ref()
            .and_then(|m| m.get(s))
            .is_some_and(|c| c.vetada)
        {
            self.pendiente |=
                admite_entrada(nota, Lado::Compra) || admite_entrada(nota, Lado::Venta);
        }
        // Mismo estado para todos. No se construye una lista de órdenes ni se
        // recalcula el resto de la cartera. Se despacha sólo al final del repaso.
        let mut retirar = false;
        let mut siguiente = motor.registro.pendientes.keys().next().copied();
        while let Some(id) = siguiente {
            use std::ops::Bound::{Excluded, Unbounded};
            let pendientes = &motor.registro.pendientes;
            siguiente = pendientes
                .range((Excluded(id), Unbounded))
                .next()
                .map(|(&id, _)| id);
            if !motor
                .seguimiento
                .get(&id)
                .is_some_and(|p| p.entrada.is_some() && !p.quitar)
            {
                continue;
            }
            let nombre = &pendientes[&id];
            // A la que entró por lo que se espera al abrir su bolsa no la juzga la nota de siempre, sino el minuto
            if !todas && nombre != s || v.abre_su_bolsa(nombre, ahora) {
                continue;
            }
            let Ok(j) = v.nombres.binary_search(nombre) else {
                continue;
            };
            let actual = if j == k {
                nota
            } else if let Some((_, vivo, _)) = &self.serie {
                vivo.nota(j)
            } else {
                continue;
            };
            if motor.invalidar_entrada(id, actual) {
                self.rearmar(&v.nombres[j]);
                retirar = true;
            }
        }
        retirar
    }

    fn cruza(&mut self, s: &String, nota: Nota) -> bool {
        let (x, sitio) = match nota {
            Nota::Puntos(x) => (x, true),
            Nota::Sitio(x, vale) => (x, vale > 0.0),
            _ => return false,
        };
        let lado = match self.lados.get_mut(s) {
            Some(lado) => lado,
            None => self.lados.entry(s.clone()).or_default(),
        };
        let hay = self.posiciones.get(s).copied().unwrap_or_default();
        let sirve = hay == 0.0 && sitio || x * hay < 0.0;
        if x * *lado >= 4.0 {
            return false;
        }
        let cruza = sirve && x.abs() > 6.0;
        *lado = if cruza { x.signum() } else { 0.0 };
        cruza
    }

    pub(super) async fn precio(&mut self, v: &Vivo, m: &mut Minutero, t: u64) -> Option<()> {
        let (_, vivo, rx) = self.serie.as_mut()?;
        let (llego, s, p, i, libro) = rx.recv().await?;
        if let Ok(k) = v.nombres.binary_search(&s) {
            self.mercado |= vivo.cambia_mercado(k, p.ln(), i.ln(), hueco(libro));
            let nota = m.recuerda_una(&s, vivo.nota(k), t);
            self.ultima = Some((k, nota));
            self.tiempos.push(llego.elapsed().as_micros() as u32);
            let admite = !self.fue_extra || self.libre();
            if self.cruza(&s, nota) && admite && !self.pendiente {
                (self.causa, self.pendiente) = (Some(llego), true);
            }
        }
        Some(())
    }

    pub(super) fn libre(&self) -> bool {
        (self.anterior).is_none_or(|t| t.elapsed().as_millis() >= 1_000)
    }
    pub(super) fn turno(&self, v: &Vivo, ahora: u64) -> bool {
        self.pendiente
            && self.libre()
            && !v.toca(ahora)
            && ahora >= v.mirado + 1_000
            && ahora % v.cada() + 1_000 <= v.cada()
            && self.vigente(Self::rato(v, ahora))
    }
    pub(super) fn decidio(&mut self, extra: bool) {
        (self.anterior, self.fue_extra) = (Some(Instant::now()), extra);
        self.pendiente = false;
        self.despertares += u64::from(extra);
    }

    pub(super) fn hora(&mut self, ahora: u64, activa: bool) {
        let hora = ahora / HORA_MS;
        if let Some(h) = self.hora.filter(|h| *h < hora) {
            let (n, d, t) = (self.tiempos.len(), self.despertares, &mut self.tiempos);
            t.sort_unstable();
            let us = |i: usize| t.get(i).map_or(f64::NAN, |x| f64::from(*x));
            let mediana = (us(n.saturating_sub(1) / 2) + us(n / 2)) / 2.0;
            let peor = us(n.saturating_sub(1));
            println!("BOLSA CADA PRECIO {h} precios={n} despertares={d} mediana_us={mediana} peor_us={peor}");
            (self.hora, self.despertares) = (None, 0);
            t.clear();
        }
        self.hora = self.hora.or(activa.then_some(hora));
        self.serie.take_if(|_| !activa);
    }
}

#[cfg(test)]
pub(super) mod pruebas {
    use super::cerrada::{calcular, Ajustes, Memoria};
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    #[test]
    fn hueco_bloqueado_y_escala_en_puntos() {
        assert!(hueco((100.0, 100.0)).is_nan());
        assert!((hueco((99.0, 101.0)) - 100.0).abs() < 1e-10);
    }

    /// Lunes 14 de septiembre de 2026, 02:00 UTC: las diez de la noche del domingo en Nueva York.
    const T: u64 = 1_789_351_200_000;
    const TODOS: usize = 20;

    #[cfg(feature = "repaso-noche")]
    #[test]
    fn mismo_minuto_no_basta_si_cambia_un_precio_previo_o_el_libro() {
        let tabla = Arc::new(Mutex::new(Tabla::nueva(false)));
        let contrato = nombre(0);
        let nombres = std::slice::from_ref(&contrato);
        let ficha = |primero: f64, venta: f64| {
            let mut m = Minutero::default();
            m.comparte(&tabla, T, &[&contrato]);
            let mut mirada = Mirada::default();
            mirada.precios.insert(contrato.clone(), primero);
            mirada.indices.insert(contrato.clone(), 100.);
            m.apunta(T, &mirada.precios, &mirada.indices);
            m.clave(nombres, &mirada).unwrap();
            mirada.precios.insert(contrato.clone(), 100.);
            mirada.libros.insert(contrato.clone(), (100., venta));
            m.apunta(T + MINUTO_MS, &mirada.precios, &mirada.indices);
            m.clave(nombres, &mirada).unwrap().1
        };
        let a = ficha(99., 101.);
        assert_eq!(a, ficha(99., 101.));
        assert_ne!(a, ficha(98., 101.));
        assert_ne!(a, ficha(99., 102.));
    }

    fn nombre(i: usize) -> String {
        format!("C{i:02}USDT")
    }

    fn info() -> Value {
        let contrato = |i| {
            json!({"symbol": nombre(i), "status": "TRADING", "contractType": "TRADIFI_PERPETUAL",
            "underlyingType": if i == 7 { "COMMODITY" } else { "EQUITY" }, "quoteAsset": "USDT", "marginAsset": "USDT",
            "onboardDate": 0, "deliveryDate": 9_000_000_000_000_u64,
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.01", "minPrice": "0.01", "maxPrice": "1000000"},
                {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "1000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "100"},
                {"filterType": "PERCENT_PRICE", "multiplierUp":"1.10","multiplierDown":"0.90"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]})
        };
        json!({"symbols": (0..TODOS).map(contrato).collect::<Vec<_>>()})
    }

    /// La bolsa real de mentira: cada contrato anda a su aire y su acción va con él, hasta que en `salta` la del tres sube un uno
    /// por ciento y la del cuatro baja otro tanto, y así hasta que saltan `cuantos`, y ellos no se enteran.
    struct Feria {
        ahora: AtomicU64,
        salta: AtomicU64,
        cuantos: usize,
        /// De cuántos minutos fue cada petición, y si era del índice.
        pedidos: Mutex<Vec<(String, usize, bool)>>,
        roto: Option<usize>,
        /// No dice lo que vale nada.
        callada: AtomicBool,
    }

    fn precio(i: usize, t: u64) -> f64 {
        let h = t as f64 / HORA_MS as f64;
        let x = 0.01 * (h * 0.9).sin() + 0.004 * ((h * (1.1 + 0.37 * i as f64)).sin());
        100.0 * (1.0 + i as f64) * x.exp()
    }

    impl Feria {
        fn nueva(ahora: u64) -> Self {
            Self {
                ahora: AtomicU64::new(ahora),
                salta: AtomicU64::new(u64::MAX),
                cuantos: 2,
                pedidos: Mutex::default(),
                roto: None,
                callada: AtomicBool::new(false),
            }
        }

        fn accion(&self, i: usize, t: u64) -> f64 {
            let salta = t >= self.salta.load(Ordering::Relaxed);
            let cuanto = match (3..3 + self.cuantos).contains(&i) && salta {
                true if i % 2 == 1 => 1.01,
                true => 0.99,
                false => 1.0,
            };
            precio(i, t) * cuanto
        }

        fn pasa(&self, minutos: u64) {
            self.ahora.fetch_add(minutos * MINUTO_MS, Ordering::Relaxed);
        }

        fn han_pedido(&self) -> Vec<(String, usize, bool)> {
            std::mem::take(&mut self.pedidos.lock().unwrap())
        }
    }

    impl Bolsa for Feria {
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            tramos_simulados((0..TODOS).map(nombre), 20, 1e9)
        }
        fn ahora(&self) -> u64 {
            self.ahora.load(Ordering::Relaxed)
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            let t = self.ahora();
            let cada = |f: &dyn Fn(usize) -> Value| (0..TODOS).map(f).collect();
            Ok(match dato {
                Dato::CatalogoReal => info(),
                Dato::Libros | Dato::LibrosReales => cada(&|i| {
                    let p = precio(i, t);
                    json!({"symbol": nombre(i), "bidPrice": p * 0.9999, "askPrice": p * 1.0001})
                }),
                Dato::Precios if self.callada.load(Ordering::Relaxed) => json!([]),
                Dato::Precios => {
                    cada(&|i| json!({"symbol": nombre(i), "price": precio(i, t).to_string()}))
                }
                Dato::Indices => cada(
                    &|i| json!({"symbol": nombre(i), "indexPrice": self.accion(i, t).to_string()}),
                ),
                Dato::Velas {
                    simbolo, desde, n, ..
                } => {
                    let i: usize = simbolo[1..3].parse().unwrap();
                    (0..n as u64)
                        .map(|k| desde + k * HORA_MS)
                        .map(|t| json!([t, 0, 0, 0, precio(i, t + HORA_MS), 0, 0, 1e6]))
                        .collect()
                }
                Dato::Minutos {
                    simbolo,
                    desde,
                    n,
                    indice,
                } => {
                    let i: usize = simbolo[1..3].parse().unwrap();
                    (self.pedidos.lock().unwrap()).push((simbolo.into(), n, indice));
                    if self.roto == Some(i) {
                        return Err("roto".into());
                    }
                    let vale = |t| {
                        if indice {
                            self.accion(i, t)
                        } else {
                            precio(i, t)
                        }
                    };
                    // Trae también la del minuto en curso
                    (0..n as u64)
                        .map(|k| desde + k * MINUTO_MS)
                        .filter(|x| *x <= t)
                        .map(|x| json!([x, 0, 0, 0, vale((x + MINUTO_MS).min(t)), 0, 0, 0, 1]))
                        .collect()
                }
                _ => return Err("no se pide".into()),
            })
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            Err("sin cuenta".into())
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            Ok(())
        }
        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            Err("sin órdenes".into())
        }
    }

    /// Lo aprendido más simple: si un contrato se queda más de tres desviaciones por debajo de su acción, sube; si se queda
    /// por encima, baja.
    fn escrito() -> Vec<u8> {
        escrito_con(1.0)
    }

    /// Lo que dicen las hojas, en desviaciones.
    fn escrito_con(vale: f32) -> Vec<u8> {
        let mut b = b"BOLSA2\0\0".to_vec();
        b.extend(28u32.to_le_bytes());
        b.extend(T.to_le_bytes());
        for _ in 0..2 {
            b.extend(0f64.to_le_bytes());
            b.extend(1u32.to_le_bytes());
            b.extend(5u32.to_le_bytes());
            // Mira la medida 19, lo que se separa de su índice en una hora
            let nodos: [(u8, f32, f32, [u16; 2]); 5] = [
                (19, -3.0, 0.0, [1, 2]),
                (255, 0.0, -1.0, [0, 0]),
                (19, 3.0, 0.0, [3, 4]),
                (255, 0.0, 0.0, [0, 0]),
                (255, 0.0, 1.0, [0, 0]),
            ];
            for (medida, corte, valor, hijos) in nodos {
                b.extend([medida, 0, 0, 0]);
                b.extend(corte.to_le_bytes());
                b.extend((vale * valor).to_le_bytes());
                hijos.iter().for_each(|h| b.extend(h.to_le_bytes()));
            }
        }
        b
    }

    pub(in super::super) fn sabe() -> Arc<regla::Aprendido> {
        Arc::new(regla::Aprendido::lee(&escrito()).unwrap())
    }

    /// Lo mismo, y todos los sitios valen algo.
    pub(in super::super) fn sabe_del_sitio() -> Arc<regla::Aprendido> {
        let mut b = escrito();
        b[5] = b'3';
        for _ in 0..2 {
            // Un árbol de una hoja que dice uno
            b.extend(0f64.to_le_bytes());
            b.extend([1u32, 1].map(u32::to_le_bytes).concat());
            b.extend([255, 0, 0, 0]);
            b.extend([0f32, 1.0].map(f32::to_le_bytes).concat());
            b.extend([0; 4]);
        }
        Arc::new(regla::Aprendido::lee(&b).unwrap())
    }

    fn con_semana() -> Ajustes {
        Ajustes {
            semana: Some(sabe()),
            cada: 15_000,
            ..Default::default()
        }
    }

    fn de_sobra() -> Cuenta {
        Cuenta {
            patrimonio: 1e5,
            ..Default::default()
        }
    }

    fn puestos(o: &Objetivo) -> Vec<(&str, f64)> {
        (o.pesos.iter())
            .filter(|(_, p)| p.0 != 0.0)
            .map(|(s, p)| (s.as_str(), p.0))
            .collect()
    }

    struct Ensayo {
        canal: Canal,
        objetivo: Objetivo,
        memoria: Memoria,
        reglas: Mapa<Reglas>,
    }

    impl Ensayo {
        async fn nuevo() -> Self {
            let b = Feria::nueva(T + 300);
            let reglas = cerrada::catalogo(&info()).unwrap();
            let mut memoria = Memoria::default();
            let ajustes = Ajustes {
                veces: 7.0,
                en_uno: Some(0.56),
                ..con_semana()
            };
            let objetivo = calcular(
                &b,
                &reglas,
                T - HORA_MS,
                &ajustes,
                &de_sobra(),
                &mut memoria,
            )
            .await
            .unwrap();
            let canal = Canal::falso(&Mirada::pide(&b, true).await.unwrap());
            Self {
                canal,
                objetivo,
                memoria,
                reglas,
            }
        }

        fn prepara(&self, d: &mut Despertador, sabe: &Arc<DeSemana>) {
            let v = self.objetivo.vivo.as_ref().unwrap();
            d.prepara(&self.canal, v, &self.memoria.minutero, sabe);
        }

        async fn indice(&mut self, d: &mut Despertador, factor: f64) {
            let i = precio(3, T + 300) * factor;
            self.canal
                .inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":i}));
            self.anota(d).await;
        }

        async fn anota(&mut self, d: &mut Despertador) {
            let v = self.objetivo.vivo.as_ref().unwrap();
            tokio::time::timeout(
                Duration::from_millis(1),
                d.precio(v, &mut self.memoria.minutero, v.mirado),
            )
            .await
            .expect("faltó un precio aceptado")
            .expect("serie ausente");
        }

        fn turno(&self, d: &Despertador, ms: u64) -> bool {
            d.turno(self.objetivo.vivo.as_ref().unwrap(), T + ms)
        }

        fn decide(&mut self, ms: u64, cuenta: &Cuenta) {
            let m = self.canal.mirada().unwrap();
            self.objetivo
                .al_minuto(&m, T + ms, cuenta, &self.reglas, &mut self.memoria);
        }
    }

    // 1. Rojo quitando «self.cada_precio &&» de por_precio o el filtro de en_uno.
    #[tokio::test(start_paused = true)]
    async fn solo_se_escucha_si_se_pide_con_semana_y_en_uno() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut c = Configuracion {
            bolsa: true,
            semana: Some(&sabe),
            en_uno: Some(0.56),
            ..Default::default()
        };
        assert!(c.por_precio().is_none());
        c.cada_precio = true;
        for apagada in [
            Configuracion { bolsa: false, ..c },
            Configuracion { en_uno: None, ..c },
            Configuracion { semana: None, ..c },
        ] {
            assert!(apagada.por_precio().is_none());
        }
        let mut d = Despertador::default();
        e.prepara(&mut d, c.por_precio().unwrap());
        e.indice(&mut d, 1.01).await;
        assert!(e.turno(&d, 1_300));
    }

    // 2. Rojo quitando «vivo.cambia(...)» o el filtro del número del trato.
    #[tokio::test(start_paused = true)]
    async fn los_tres_mensajes_cambian_solo_su_serie_y_el_atrasado_no_cuenta() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe);
        let s = nombre(3);
        let p = precio(3, T + 300);
        for mensaje in [
            json!({"e":"aggTrade","s":s,"a":7,"p":p.to_string()}),
            json!({"e":"bookTicker","s":s,"b":p*0.9999,"a":p*1.0001}),
        ] {
            e.canal.inyecta(mensaje);
            e.anota(&mut d).await;
        }
        e.canal
            .inyecta(json!({"e":"aggTrade","s":s,"a":6,"p":p*0.99}));
        e.canal
            .inyecta(json!({"e":"markPriceUpdate","s":s,"i":"NaN"}));
        e.canal
            .inyecta(json!({"e":"bookTicker","s":"OTRO","b":1,"a":2}));
        e.prepara(&mut d, &sabe);
        e.indice(&mut d, 1.01).await;
        assert_eq!(d.tiempos.len(), 3);
        assert!(e.turno(&d, 1_300));
        assert_eq!(e.canal.mirada().unwrap().precios[&s], p);
        e.decide(1_300, &de_sobra());
        assert!(e.objetivo.pesos[&s].0 > 0.0);
        assert_eq!(puestos(&e.objetivo).len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn al_descruzar_se_retira_y_al_volver_despierta() {
        let mut e = Ensayo::nuevo().await;
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe());
        e.indice(&mut d, 1.01).await;
        let c = de_sobra();
        e.decide(1300, &c);
        d.decidio(true);
        let mut motor = motor_de_prueba();
        motor.por_nota = Some(Mapa::new());
        let alta = paso(&mut motor, &e, &c, 1300).remove(0);
        motor.respuesta(
            &alta,
            Ok(Respuesta::Parte {
                llenado: 0.,
                sigue: true,
            }),
            1300,
        );
        e.indice(&mut d, 1.0).await;
        let (k, nota) = d.ultima.unwrap();
        assert_eq!(k, 3);
        assert!(!admite_entrada(nota, Lado::Compra));
        // Si entró porque su bolsa está a punto de abrir, la nota de siempre no la quita
        let ultima = d.ultima;
        let mut abre = |a| e.objetivo.vivo.as_mut().unwrap().ajustes.aperturas = a;
        abre(Some(Arc::new(asia(T - 10 * HORA_MS, T + 10 * MINUTO_MS))));
        assert!(!d.revisar(e.objetivo.vivo.as_ref().unwrap(), &mut motor, T + 1300));
        let mut abre = |a| e.objetivo.vivo.as_mut().unwrap().ajustes.aperturas = a;
        abre(None);
        d.ultima = ultima;
        assert!(d.revisar(e.objetivo.vivo.as_ref().unwrap(), &mut motor, T + 1300));
        let baja = motor.programar(T + 1301, vec![], true).remove(0);
        assert_eq!((baja.metodo, baja.id), (Metodo::Delete, alta.id));
        motor.respuesta(
            &baja,
            Ok(Respuesta::Parte {
                llenado: 0.,
                sigue: false,
            }),
            1302,
        );
        e.indice(&mut d, 1.01).await;
        assert!(admite_entrada(d.ultima.unwrap().1, Lado::Compra));
        d.revisar(e.objetivo.vivo.as_ref().unwrap(), &mut motor, T + 1300);
        assert!(d.pendiente);
        tokio::time::advance(Duration::from_millis(1001)).await;
        assert!(e.turno(&d, 2302));
        e.decide(2302, &c);
        motor.nueva_nota(|_| false);
        assert!(motor.por_nota.as_ref().unwrap()[&nombre(3)].vetada);
        motor.nueva_nota(|s| e.objetivo.pesos.contains_key(s));
        motor.resueltas.clear();
        let r = motor.ronda.as_mut().unwrap();
        r.mueve_con(
            &e.objetivo.pesos,
            e.objetivo.dinero(&c) * motor.tamano,
            e.objetivo.abre(T + 2302),
            e.objetivo.vivo.as_ref(),
        );
        assert_eq!(paso(&mut motor, &e, &c, 2302)[0].metodo, Metodo::Post);
        assert!(!admite_entrada(Nota::Puntos(6.), Lado::Compra));
        assert!(!admite_entrada(Nota::Sitio(-8., 0.), Lado::Venta));
        assert!(admite_entrada(Nota::Sitio(-8., 1.), Lado::Venta));
    }

    #[tokio::test(start_paused = true)]
    async fn un_tercero_hace_revisar_las_dos_entradas_pero_no_la_salida() {
        let mut e = Ensayo::nuevo().await;
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe());
        let mut motor = motor_de_prueba();
        motor.por_nota = Some(Mapa::new());
        for id in [4, 5, 6] {
            let mut orden = Seguimiento::nuevo(T, false, Some((Lado::Compra, 1.)));
            orden.en_vuelo = false;
            orden.paso = Paso::Esperar;
            orden.entrada = (id != 6).then_some(Lado::Compra);
            motor.registro.pendientes.insert(id, nombre(id as usize));
            motor.seguimiento.insert(id, orden);
        }
        let p = precio(3, T + 300);
        e.canal
            .inyecta(json!({"e":"bookTicker","s":nombre(3),"b":p*0.99,"a":p*1.01}));
        e.anota(&mut d).await;
        assert!(!d.revisar(e.objetivo.vivo.as_ref().unwrap(), &mut motor, T + 1300));
        e.canal
            .inyecta(json!({"e":"aggTrade","s":nombre(3),"a":42,"p":p*1.001}));
        e.anota(&mut d).await;
        assert!(d.revisar(e.objetivo.vivo.as_ref().unwrap(), &mut motor, T + 1300));
        let bajas = motor.programar(T + 1200, vec![], true);
        assert_eq!(bajas.iter().map(|p| p.id).collect::<Vec<_>>(), [4, 5]);
        assert!(bajas.iter().all(|p| p.metodo == Metodo::Delete));
        assert!(!motor.seguimiento[&6].quitar);

        // Otro precio enseguida no vuelve a mirarlas, pero queda apuntado para el primero que llegue pasado el rato.
        for id in [4, 5] {
            motor.seguimiento.get_mut(&id).unwrap().quitar = false;
        }
        for (trato, espera, mira) in [(43, 100, false), (44, 149, false), (45, 1, true)] {
            tokio::time::advance(Duration::from_millis(espera)).await;
            e.canal
                .inyecta(json!({"e":"aggTrade","s":nombre(3),"a":trato,"p":p*1.002}));
            e.anota(&mut d).await;
            assert_eq!(
                d.revisar(e.objetivo.vivo.as_ref().unwrap(), &mut motor, T + 1300),
                mira
            );
        }
    }

    // 3. Rojo quitando «*lado = if cruza { x.signum() } else { 0.0 }» de cruza.
    #[tokio::test(start_paused = true)]
    async fn una_vez_por_sentido_con_sitio_solo_para_entrar() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe);
        let s = nombre(3);
        assert!(!d.cruza(&s, Nota::Puntos(6.0)));
        assert!(!d.cruza(&s, Nota::Sitio(7.0, 0.0)));
        assert!(!d.cruza(&s, Nota::Sitio(7.0, -1.0)));
        assert!(d.cruza(&s, Nota::Sitio(7.0, 0.1)));
        assert!(!d.cruza(&s, Nota::Puntos(4.0)));
        assert!(!d.cruza(&s, Nota::Puntos(7.0)));
        assert!(d.cruza(&nombre(4), Nota::Puntos(7.0)));
        assert!(d.cruza(&s, Nota::Puntos(-7.0)));
        assert!(!d.cruza(&s, Nota::Puntos(-3.99)));
        d.posiciones.insert(s.clone(), -1.0);
        assert!(!d.cruza(&s, Nota::Puntos(-7.0)));
        assert!(d.cruza(&s, Nota::Sitio(7.0, -1.0)));
        d.posiciones.insert(s.clone(), 1.0);
        assert!(!d.cruza(&s, Nota::Noticia(-9.0, 0)));
        e.indice(&mut d, 0.99).await;
        assert!(e.turno(&d, 1_300));
    }

    // 4. Rojo quitando «&& ahora % v.cada() + 1_000 <= v.cada()» de turno.
    #[tokio::test(start_paused = true)]
    async fn el_aviso_respeta_el_reloj_y_los_frenos_del_reparto() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe);
        e.indice(&mut d, 1.01).await;
        assert!(!e.turno(&d, 1_299));
        assert!(e.turno(&d, 1_300));
        assert!(e.turno(&d, 59_000));
        assert!(!e.turno(&d, 59_001));
        assert!(!e.turno(&d, 60_000));
        let frenada = Cuenta {
            mantenimiento: 60_000.0,
            ..de_sobra()
        };
        e.decide(1_300, &frenada);
        assert!(puestos(&e.objetivo).is_empty());
        assert!(e.objetivo.toca(T + MINUTO_MS));
    }

    fn motor_de_prueba() -> Motor {
        let mut motor = Motor::nuevo(
            Registro {
                cuenta: "prueba".into(),
                diario: Diario::default(),
                siguiente: 7,
                pendientes: Abiertas::new(),
            },
            T,
        );
        motor.contrastar_cuenta = false;
        motor.tamano = 7.0;
        motor
    }

    fn paso(motor: &mut Motor, e: &Ensayo, c: &Cuenta, ms: u64) -> Vec<Pedido> {
        let libros = e
            .canal
            .mirada()
            .unwrap()
            .libros
            .into_iter()
            .map(|(s, (compra, venta))| {
                (
                    s,
                    Cotizacion {
                        compra,
                        venta,
                        hora_ms: T + ms,
                    },
                )
            })
            .collect();
        motor
            .decidir(Foto {
                ahora: T + ms,
                cuenta: Some(c),
                objetivo: Some(&e.objetivo),
                reglas: &e.reglas,
                libros: &libros,
                referencia: Some((dia_utc(T), c.patrimonio)),
                confiable: true,
            })
            .unwrap()
    }

    // 5. Un aviso no crece el cupo ni retiene una salida: con el de abrir gastado no compra, y lo que se lleva sale igual.
    // Rojo quitando «r.mesa.quedan(…)» de gestionar, o frenando ahí lo que sólo reduce.
    #[tokio::test(start_paused = true)]
    async fn sin_cupo_un_aviso_no_abre_y_la_salida_sale_en_el_momento() {
        for (lleva, factor) in [(0.0, 1.01), (1.0, 0.99)] {
            let mut e = Ensayo::nuevo().await;
            let sabe = sabe();
            let mut d = Despertador::default();
            let s = nombre(3);
            let mut c = de_sobra();
            if lleva != 0.0 {
                c.posiciones.insert(s.clone(), lleva);
            }
            d.posiciones.clone_from(&c.posiciones);
            e.prepara(&mut d, &sabe);
            e.indice(&mut d, factor).await;
            assert!(e.turno(&d, 1_300));
            e.decide(1_300, &c);
            assert_eq!(e.objetivo.pesos[&s].0 > 0.0, lleva == 0.0);
            let mut motor = motor_de_prueba();
            {
                let mut comun = oido::abre(&motor.comun);
                comun.cupo.mira(T, 0, std::iter::empty());
                for _ in 0..20 {
                    comun.cupo.reservar(&s, false).unwrap();
                }
                assert_eq!(comun.cupo.quedan(&s, 33).abrir, 0);
            }
            let salen = paso(&mut motor, &e, &c, 1_300);
            assert_eq!(salen.len(), usize::from(lleva != 0.0));
            assert!(salen.iter().all(Pedido::no_abre));
        }
    }

    // 6. Rojo quitando «*cambios = None» de Oido::recibe, que tiraría los precios que no caben y seguiría.
    #[tokio::test(start_paused = true)]
    async fn si_no_da_tiempo_a_mirarlos_se_sigue_escuchando_y_la_serie_se_rehace() {
        let e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe);
        assert!(d.vigente(T / MINUTO_MS));
        for i in 0..5_000 {
            let i = precio(3, T + 300) * (1.0 + f64::from(i) * 2e-6);
            (e.canal).inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":i}));
        }
        assert!(!d.vigente(T / MINUTO_MS));
        // Ya sabe lo último, que sube un uno por ciento, y avisa la próxima vez que cruce
        e.prepara(&mut d, &sabe);
        let Some((_, vivo, _)) = &d.serie else {
            panic!("sin serie")
        };
        assert!(matches!(vivo.nota(3), Nota::Puntos(x) if x > 6.0));
        assert!(!e.turno(&d, 1_300));
    }

    // Ráfaga. Rojo quitando «&& admite» de precio, que dejaría otro aviso en cola.
    #[tokio::test(start_paused = true)]
    async fn cien_cruces_en_un_segundo_una_decision_y_ninguna_orden_de_mas() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe);
        let c = de_sobra();
        e.indice(&mut d, 1.01).await;
        e.decide(1_300, &c);
        d.decidio(true);
        let mut motor = motor_de_prueba();
        let pedidos = paso(&mut motor, &e, &c, 1_300);
        assert_eq!(pedidos.len(), 1);
        let p = &pedidos[0];
        assert_eq!(p.metodo, Metodo::Post);
        motor.respuesta(
            p,
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: true,
            }),
            1_300,
        );
        // Pasada VIDA_MS, sólo el precio y la cantidad justifican conservarla.
        tokio::time::advance(Duration::from_secs(6)).await;
        let mut decisiones = 0;
        for i in 0..100 {
            let ms = 7_300 + 9 * i;
            e.indice(&mut d, 1.0).await;
            e.indice(&mut d, 1.01).await;
            if e.turno(&d, ms) {
                decisiones += 1;
                e.decide(ms, &c);
                d.decidio(true);
                let r = motor.ronda.as_mut().unwrap();
                r.mueve(&e.objetivo.pesos, c.patrimonio * 7.0, true);
                r.espera_ganar(&e.objetivo.gana);
                assert!(paso(&mut motor, &e, &c, ms).is_empty());
            }
            tokio::time::advance(Duration::from_millis(9)).await;
        }
        assert_eq!(decisiones, 1);
        tokio::time::advance(Duration::from_millis(200)).await;
        assert!(
            !e.turno(&d, 8_400),
            "se encoló otro despertar de la misma ráfaga"
        );
        assert_eq!(motor.registro.pendientes.get(&p.id), Some(&nombre(3)));
        assert_eq!(
            oido::abre(&motor.comun).cupo.quedan(&nombre(3), 33).abrir,
            19
        );
    }

    // 7. Rojo quitando «t.clear()» de hora o empezando a medir al sacar el precio de la cola.
    #[tokio::test(start_paused = true)]
    async fn la_demora_incluye_la_cola_y_el_recuento_cambia_de_hora() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        d.hora(T, true);
        e.prepara(&mut d, &sabe);
        e.canal
            .inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":precio(3,T)*1.01}));
        tokio::time::advance(Duration::from_micros(37)).await;
        e.anota(&mut d).await;
        assert!(e.turno(&d, 1_300));
        d.decidio(true);
        d.hora(T + HORA_MS - 1, true);
        assert_eq!(d.tiempos, [37]);
        assert_eq!(d.despertares, 1);
        d.hora(T + HORA_MS, false);
        assert!(d.tiempos.is_empty() && d.despertares == 0 && d.serie.is_none());
    }

    // 2. Rojo volviendo a «binary_search(&s).ok()?». El siguiente mensaje esperaría al pulso.
    #[tokio::test(start_paused = true)]
    async fn uno_sin_velas_no_duerme_al_que_le_sigue() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        let mut m = e.canal.mirada().unwrap();
        m.precios.insert("SINVELAS".into(), 10.0);
        m.indices.insert("SINVELAS".into(), 10.0);
        m.libros.insert("SINVELAS".into(), (9.0, 11.0));
        e.canal = Canal::falso(&m);
        e.prepara(&mut d, &sabe);
        e.canal
            .inyecta(json!({"e":"aggTrade","s":"SINVELAS","p":11}));
        e.anota(&mut d).await;
        e.indice(&mut d, 1.01).await;
        assert_eq!(d.tiempos.len(), 1);
        assert!(e.turno(&d, 1_300));
    }

    // 2. Rojo quitando «return Some((m, rx))» de sigue_precios o «if rx.is_empty()» de prepara.
    #[tokio::test(start_paused = true)]
    async fn el_cambio_de_minuto_conserva_el_cruce_en_cola() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe);
        e.decide(MINUTO_MS, &de_sobra());
        // Ya se miró la foto del minuto. El índice salta mientras se termina de decidir.
        e.canal
            .inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":precio(3,T+300)*1.01}));
        e.prepara(&mut d, &sabe);
        e.anota(&mut d).await;
        assert!(d.vigente(T / MINUTO_MS + 1));
        assert_eq!(d.tiempos.len(), 1);
        assert!(e.turno(&d, MINUTO_MS + 1_000));
    }

    /// El caso que debe fallar: decidiendo cada quince segundos, mirar los precios nuevos con la última hora del minuto en punto.
    #[tokio::test(start_paused = true)]
    async fn en_cada_parte_del_minuto_la_ultima_hora_es_otra() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        let v = e.objetivo.vivo.as_mut().unwrap();
        v.ajustes.cada_semana = 15_000;
        e.memoria.minutero.a_ritmo(15_000);
        let b = Feria::nueva(T + 300);
        let v = e.objetivo.vivo.as_ref().unwrap();
        let nombres: Vec<&str> = v.nombres.iter().map(String::as_str).collect();
        let llena = e.memoria.minutero.completa(&b, &nombres, || true);
        llena.await.unwrap();
        e.decide(300, &de_sobra());
        e.prepara(&mut d, &sabe);
        assert!(d.vigente(T / 15_000));
        e.prepara(&mut d, &sabe);
        assert!(d.vigente(T / 15_000), "en el mismo rato no se rehace");
        e.decide(15_300, &de_sobra());
        e.prepara(&mut d, &sabe);
        assert!(!d.vigente(T / 15_000) && d.vigente(T / 15_000 + 1));
    }

    // 6. Rojo quitando «self.fallo = Some(rato)». Sin base se decide igual y se reintenta al minuto siguiente.
    #[tokio::test(start_paused = true)]
    async fn sin_en_vivo_sigue_el_reparto_normal() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.memoria.minutero.viejos = None;
        e.prepara(&mut d, &sabe);
        assert!(d.serie.is_none());
        e.canal
            .inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":precio(3,T+300)*1.01}));
        e.decide(1_300, &de_sobra());
        assert!(e.objetivo.pesos[&nombre(3)].0 > 0.0);
        e.prepara(&mut d, &sabe);
        assert!(d.serie.is_none());
        e.decide(MINUTO_MS, &de_sobra());
        e.prepara(&mut d, &sabe);
        assert!(d.vigente(T / MINUTO_MS + 1));
    }

    // 6. Rojo quitando «*abre(&self.cambios) = None» de Oido::abre.
    #[tokio::test(start_paused = true)]
    async fn el_corte_invalida_la_senal_hasta_la_foto_entera() {
        let mut e = Ensayo::nuevo().await;
        let sabe = sabe();
        let mut d = Despertador::default();
        e.prepara(&mut d, &sabe);
        let m = e.canal.mirada().unwrap();
        e.indice(&mut d, 1.01).await;
        assert!(e.turno(&d, 1_300));
        e.canal.corta();
        assert!(!e.turno(&d, 1_300));
        e.canal
            .inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":precio(3,T+300)}));
        e.prepara(&mut d, &sabe);
        assert!(d.serie.is_none());
        // Que falte el índice de uno no deja sin aviso a los demás
        let mut parcial = m.clone();
        parcial.indices.remove(&nombre(5));
        e.canal.rellena(&parcial);
        e.prepara(&mut d, &sabe);
        assert!(!e.turno(&d, 1_300));
        let Some((_, vivo, _)) = &d.serie else {
            panic!("sin serie")
        };
        assert_eq!(vivo.nota(5), Nota::NoSeSabe);
        e.indice(&mut d, 1.0).await;
        e.indice(&mut d, 1.01).await;
        assert!(e.turno(&d, 1_300));
    }

    #[test]
    fn lo_que_falta_se_pide_desde_el_primer_hueco_de_verdad() {
        let n = f64::NAN;
        assert_eq!(falta(&[], 10), Some(0));
        assert_eq!(falta(&[1.0; 10], 10), None);
        assert_eq!(falta(&[1.0; 7], 10), None, "tres minutos se perdonan");
        assert_eq!(falta(&[1.0; 6], 10), Some(6));
        let con_huecos = [1.0, n, n, n, 1.0, n, n, n, n, 1.0];
        assert_eq!(falta(&con_huecos, 10), Some(5));
    }

    #[tokio::test]
    async fn entre_semana_se_compra_el_que_no_se_ha_enterado_de_que_su_accion_sube() {
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (nada, mut memoria) = (de_sobra(), Memoria::default());
        let ajustes = con_semana();
        let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &nada, &mut memoria).await;
        let mut o = o.unwrap();
        assert!(puestos(&o).is_empty() && o.pesos.len() == TODOS && o.vale(b.ahora()));
        // Un día y dos horas de cada uno y de su acción, de mil en mil, y una sola vez
        let pedidos = b.han_pedido();
        assert_eq!(pedidos.len(), TODOS * 2 * 2);
        for (i, indice) in [(0, false), (TODOS - 1, true)] {
            let suyos: Vec<_> = (pedidos.iter())
                .filter(|(s, _, x)| *s == nombre(i) && *x == indice)
                .map(|(_, n, _)| *n)
                .collect();
            assert_eq!(suyos, [1000, 560]);
        }
        // Cada minuto basta con una pregunta para todos
        b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
        b.pasa(1);
        assert!(o.toca(b.ahora()));
        let mirada = Mirada::pide(&b, true).await.unwrap();
        o.al_minuto(&mirada, b.ahora(), &nada, &reglas, &mut memoria);
        assert_eq!(puestos(&o), [("C03USDT", 0.05), ("C04USDT", -0.05)]);
        assert!(b.han_pedido().is_empty() && !o.toca(b.ahora()));
        // Aunque con la bolsa cerrada se decida cada cuarto de minuto, aquí no
        assert!(!o.toca(b.ahora() + 45_000) && o.toca(b.ahora() + MINUTO_MS));
        // Sin el índice no se sabe nada nuevo: se queda como estaba
        let sin = Mirada::pide(&b, false).await.unwrap();
        o.al_minuto(&sin, b.ahora(), &nada, &reglas, &mut memoria);
        assert_eq!(puestos(&o).len(), 2);
        // A la hora siguiente se piden sólo los minutos que no se han mirado
        b.pasa(59);
        let o = calcular(&b, &reglas, T, &ajustes, &nada, &mut memoria).await;
        let o = o.unwrap();
        assert_eq!(puestos(&o).len(), 2);
        let pedidos = b.han_pedido();
        assert_eq!(pedidos.len(), TODOS * 2);
        assert!(pedidos.iter().all(|(_, n, _)| *n == 59), "{pedidos:?}");
    }

    /// El caso que debe fallar: el tres tiene la nota más alta del día, pero ahí no se gana, y se compra igual: porque se llevaba
    /// al empezar la hora y se cerró, o porque su bolsa se mira más tarde. Lo que se lleva sigue, sin completarlo. Los demás se
    /// abren, y el tres sigue contando para saber lo que hacen.
    #[tokio::test]
    async fn entre_semana_no_se_abre_en_los_que_no_pagan() {
        let (tres, cuatro) = (nombre(3), nombre(4));
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let al_abrir = |abre: u64| {
            let v = json!({ &tres: {
                "propio": 2.0, "antes": 120, "sesiones": [[T - 9 * HORA_MS, abre]]
            } });
            Aperturas::lee(v.to_string().as_bytes()).map(Arc::new)
        };
        let con = |lleva: f64| {
            let mut cuenta = de_sobra();
            if lleva != 0.0 {
                cuenta.posiciones.insert(tres.clone(), lleva);
            }
            cuenta
        };
        for (quita, aperturas, llevaba, lleva, se_abre) in [
            (false, None, 0.0, 0.0, true),
            (true, None, 0.0, 0.0, false),
            (true, None, 1.0, 1.0, false),
            (true, None, -1.0, -1.0, false),
            (true, None, 1.0, 0.0, false),
            (true, al_abrir(T + HORA_MS), 0.0, 0.0, true),
            (true, al_abrir(T + 5 * HORA_MS / 2), 0.0, 0.0, false),
            (true, al_abrir(T + 9 * HORA_MS), 0.0, 0.0, false),
        ] {
            let caso = format!("{quita} {aperturas:?} {llevaba} {lleva}");
            let ajustes = Ajustes {
                quita_semana: quita.then(|| tres.clone()).into_iter().collect(),
                aperturas,
                ..con_semana()
            };
            let mut memoria = Memoria::default();
            b.ahora.store(T + 300, Ordering::Relaxed);
            b.salta.store(u64::MAX, Ordering::Relaxed);
            let antes = con(llevaba);
            let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &antes, &mut memoria).await;
            let mut o = o.unwrap();
            b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
            b.pasa(1);
            let mirada = Mirada::pide(&b, true).await.unwrap();
            o.al_minuto(&mirada, b.ahora(), &con(lleva), &reglas, &mut memoria);
            let (peso, precio) = o.pesos[&tres];
            // Lo que va a favor se queda como está, y lo que va en contra sale
            let espera = match se_abre {
                true => 0.05,
                false => lleva.max(0.0) * precio / 1e5,
            };
            assert!((peso.abs() - espera).abs() < 1e-12, "{caso}: {peso}");
            assert!(o.pesos[&cuatro].0 < 0.0, "{caso}");
            let cerrada::Regla::Abierta(dia, _) = &o.vivo.as_ref().unwrap().regla else {
                panic!("la bolsa está abierta");
            };
            assert_eq!(dia.saltos().len(), TODOS, "{caso}");
        }
    }

    #[tokio::test]
    async fn el_veto_empieza_aunque_falte_la_foto_siguiente() {
        let de = T + 30 * MINUTO_MS + 5_000;
        let datos = json!({"C04USDT": [[de, de + HORA_MS]]});
        let ajustes = Ajustes {
            resultados: Resultados::lee(datos.to_string().as_bytes()).map(Arc::new),
            cada_semana: MINUTO_MS,
            ..con_semana()
        };
        let (o, ..) = al_minuto(&ajustes).await;
        assert!(!o.toca(T + 4_999));
        assert!(o.toca(T + 5_000));
    }

    /// El caso que debe fallar: con la nota más alta del día, y su empresa a punto de dar resultados, se compra igual. Cuando
    /// lo que pasa es que abre su bolsa, tampoco se compra, pero lo que ya se lleva se queda.
    #[tokio::test]
    async fn de_una_empresa_que_da_resultados_no_se_lleva_nada() {
        let (tres, cuatro) = (nombre(3), nombre(4));
        let lee = |de: u64, a: u64, abre: bool| {
            let hace_dias = T - 100 * HORA_MS;
            let v = json!({ &tres: [[hace_dias, hace_dias + HORA_MS]], &cuatro: [[de, a, abre]] });
            Resultados::lee(v.to_string().as_bytes())
        };
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (hora, media) = (T + MINUTO_MS + 300, 30 * MINUTO_MS);
        // El tres los dio hace días. Del cuatro se prueba el antes, el borde de media hora, durante y el después
        for ((de, a, fuera), abre) in [
            (hora + media + 1, hora + 2 * media, true),
            (hora + media, hora + 2 * media, false),
            (hora - media, hora + 1, false),
            (hora - media, hora, true),
        ]
        .into_iter()
        .flat_map(|x| [(x, false), (x, true)])
        {
            let ajustes = Ajustes {
                resultados: lee(de, a, abre).map(Arc::new),
                ..con_semana()
            };
            for lleva in [0.0, -1.0] {
                let pesa = fuera || abre && lleva != 0.0;
                let mut cuenta = de_sobra();
                if lleva != 0.0 {
                    cuenta.posiciones.insert(cuatro.clone(), lleva);
                }
                let mut memoria = Memoria::default();
                b.ahora.store(T + 300, Ordering::Relaxed);
                b.salta.store(u64::MAX, Ordering::Relaxed);
                let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &cuenta, &mut memoria).await;
                let mut o = o.unwrap();
                b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
                b.pasa(1);
                let mirada = Mirada::pide(&b, true).await.unwrap();
                o.al_minuto(&mirada, b.ahora(), &cuenta, &reglas, &mut memoria);
                assert!(o.pesos[&tres].0 > 0.0);
                assert_eq!(o.pesos[&cuatro].0 < 0.0, pesa, "{de} {a} {abre} {lleva}");
                assert!(pesa || !o.gana.contains_key(&cuatro));
            }
        }
        // Un calendario del revés, de más de un día o vacío no se admite
        let mal = |a| lee(hora, a, false).is_none();
        assert!(mal(hora) && mal(hora + 25 * HORA_MS));
        assert!(Resultados::lee(b"{}").is_none() && Resultados::lee(b"[]").is_none());
    }

    /// El caso que debe fallar: con su bolsa a punto de abrir manda la nota de siempre, que no sabe nada del resto del mundo.
    #[tokio::test]
    async fn al_abrir_su_bolsa_manda_lo_que_se_espera_y_luego_se_guarda_lo_que_haya() {
        let (cuatro, cinco) = (nombre(4), nombre(5));
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (ahora, cuarto) = (T + MINUTO_MS + 300, 15 * MINUTO_MS);
        let desde = |i, cerro| (precio(i, ahora) / precio(i, cerro + 6 * MINUTO_MS)).ln();
        let mas = |a: &u64, b: &u64| desde(4, *a).abs().total_cmp(&desde(4, *b).abs());
        let cerro = (7..=20).map(|h| T - h * HORA_MS).max_by(mas).unwrap();
        let movido = |i| desde(i, cerro);
        let a_la_vez = Repartidor::lee(br#"{"reglas": [{"aversion": 40}]}"#).map(Arc::new);
        for (propio, repartidor) in [2.0, -2.0]
            .into_iter()
            .flat_map(|x| [(x, None), (x, a_la_vez.clone())])
        {
            let espera = propio * movido(4) + 0.5 * movido(5);
            assert!(espera.abs() > 40e-4, "{espera}");
            let mut siempre = Mapa::new();
            for abre in [
                0,
                ahora + 8 * cuarto + 1,
                ahora + 8 * cuarto,
                ahora,
                ahora + 1 - cuarto,
                ahora - cuarto,
            ] {
                let v = json!({ &cuatro: {
                    "propio": propio, "otros": [[&cinco, 0.5]], "antes": 120, "sesiones": [[cerro, abre]]
                } });
                let sabe = Aperturas::lee(v.to_string().as_bytes());
                assert_eq!(sabe.is_some(), abre > 0);
                let ajustes = Ajustes {
                    veces: 14.0,
                    en_uno: Some(1.12),
                    aperturas: sabe.map(Arc::new),
                    repartidor: repartidor.clone(),
                    ..con_semana()
                };
                for lleva in [0.0, 2.0, -2.0] {
                    let mut cuenta = de_sobra();
                    if lleva != 0.0 {
                        cuenta.posiciones.insert(cuatro.clone(), lleva);
                    }
                    let mut memoria = Memoria::default();
                    b.ahora.store(T + 300, Ordering::Relaxed);
                    let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &cuenta, &mut memoria);
                    let mut o = o.await.unwrap();
                    b.pasa(1);
                    let mirada = Mirada::pide(&b, true).await.unwrap();
                    o.al_minuto(&mirada, b.ahora(), &cuenta, &reglas, &mut memoria);
                    let (pesa, hay) = (o.pesos[&cuatro].0, lleva * precio(4, ahora) / 14e5);
                    let caso = format!("{propio} {abre} {lleva}: {pesa}");
                    let falta = abre.checked_sub(ahora).filter(|x| *x <= 8 * cuarto);
                    let dentro = abre > 0 && ahora < abre + cuarto && abre <= ahora + 8 * cuarto;
                    match lleva {
                        _ if !dentro => {
                            let antes = *siempre.entry(lleva.to_string()).or_insert(pesa);
                            assert!((pesa - antes).abs() < 1e-9, "{caso} {antes}");
                        }
                        0.0 if falta.is_some_and(|x| x > 0) => {
                            assert!(pesa * espera > 0.0, "{caso}")
                        }
                        0.0 => assert_eq!(pesa, 0.0, "{caso}"),
                        _ if lleva * espera < 0.0 => assert_eq!(pesa, 0.0, "{caso}"),
                        _ if falta.is_some_and(|x| x > 0) => {
                            assert!(pesa / hay >= 1.0 - 1e-3, "{caso}")
                        }
                        // Ya abrió: ni se completa ni se vende
                        _ => assert!((pesa / hay - 1.0).abs() < 1e-3, "{caso} {hay}"),
                    }
                }
            }
        }
    }

    /// Lo encontró la lectura del paquete 72: con poca previsión y en contra se vendía lo que se llevaba desde hacía una hora.
    #[tokio::test]
    async fn con_poca_prevision_lo_que_se_lleva_se_queda() {
        let cuatro = nombre(4);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let fin = T + HORA_MS + MINUTO_MS + 300;
        let desde = |cerro| (precio(4, fin) / precio(4, cerro + 6 * MINUTO_MS)).ln();
        let mas = |a: &u64, b: &u64| desde(*a).abs().total_cmp(&desde(*b).abs());
        let cerro = (8..=20).map(|h| T - h * HORA_MS).max_by(mas).unwrap();
        let sesion = [cerro, fin + 30 * MINUTO_MS];
        for (propio, lleva) in [1e-3, -1e-3, 2.0, -2.0]
            .into_iter()
            .flat_map(|x| [(x, 2.0), (x, -2.0)])
        {
            let v = json!({ &cuatro: {"propio": propio, "antes": 120, "sesiones": [sesion]} });
            let ajustes = Ajustes {
                veces: 14.0,
                en_uno: Some(1.12),
                aperturas: Aperturas::lee(v.to_string().as_bytes()).map(Arc::new),
                ..con_semana()
            };
            assert!(ajustes.aperturas.is_some());
            let b = Feria::nueva(T);
            let mut cuenta = de_sobra();
            cuenta.posiciones.insert(cuatro.clone(), lleva);
            let mut memoria = Memoria::default();
            // Se ve al empezar y otra vez cuando ya hace una hora
            for hora in [T, T + HORA_MS] {
                b.ahora.store(hora + 300, Ordering::Relaxed);
                let o = calcular(&b, &reglas, hora - HORA_MS, &ajustes, &cuenta, &mut memoria);
                let mut o = o.await.unwrap();
                b.pasa(1);
                let mirada = Mirada::pide(&b, true).await.unwrap();
                o.al_minuto(&mirada, b.ahora(), &cuenta, &reglas, &mut memoria);
                assert_eq!(o.vivo.as_ref().unwrap().mirado, b.ahora());
                let hay = lleva * precio(4, b.ahora()) / 14e5;
                let (pesa, espera) = (o.pesos[&cuatro].0, propio * desde(cerro) * 1e4);
                let caso = format!("{propio} {lleva} {hora}: {pesa} {hay}");
                if hora == T {
                    continue;
                }
                assert!(espera.abs() < 1.0 || espera.abs() > 40.0, "{espera}");
                match espera.abs() > 40.0 {
                    true if espera * lleva < 0.0 => assert_eq!(pesa, 0.0, "{caso}"),
                    true => assert!(pesa / hay >= 1.0 - 1e-3, "{caso}"),
                    false => assert!((pesa / hay - 1.0).abs() < 1e-3, "{caso}"),
                }
            }
        }
    }

    #[test]
    fn un_archivo_de_aperturas_raro_no_se_admite() {
        let (cerro, hora) = (T, HORA_MS);
        let bien = json!({"propio": -0.2, "antes": 35, "sesiones": [[cerro, cerro + 18 * hora]]});
        let lee = |clave: &str, valor: Value| {
            let mut a = bien.clone();
            a[clave] = valor;
            Aperturas::lee(json!({ "XUSDT": a }).to_string().as_bytes()).is_some()
        };
        let grupo = |g: &[&str], x: f64| ("grupo", json!([g, x]));
        for (clave, valor) in [
            ("propio", json!(0.1)),
            ("otros", json!([["EWYUSDT", 0.5], ["SMHUSDT", 0.4]])),
            ("llega", json!(60)),
            ("sesiones", json!([[cerro, cerro + 120 * hora]])),
            grupo(&["XUSDT", "YUSDT"], -1.25),
        ] {
            assert!(lee(clave, valor.clone()), "{clave} {valor}");
        }
        for (clave, valor) in [
            ("propio", json!(2.1)),
            ("otros", json!([["EWYUSDT", 0.5], ["XUSDT", 0.5]])),
            ("otros", json!([["EWY", 0.5]])),
            ("otro", json!(["EWYUSDT", 0.5])),
            ("otros", json!([["YUSDT", 0.5], ["YUSDT", 0.4]])),
            grupo(&["YUSDT", "YUSDT"], -1.25),
            grupo(&[], 1.0),
            grupo(&["YUSDT", "Z"], 1.0),
            grupo(&["YUSDT"], 2.1),
            ("llega", json!(121)),
            ("antes", json!(0)),
            ("antes", json!(18 * 60)),
            ("antes", json!(u64::MAX)),
            ("sesiones", json!([[cerro, cerro]])),
            ("sesiones", json!([[cerro, cerro + 120 * hora + 1]])),
            ("sobra", json!(1)),
        ] {
            assert!(!lee(clave, valor.clone()), "{clave} {valor}");
        }
        assert!(Aperturas::lee(b"{}").is_none());
    }

    fn asia(cerro: u64, abre: u64) -> Aperturas {
        let a = json!({"C03USDT":{"propio":-0.2049,"antes":35,"sesiones":[[cerro,abre]]}});
        Aperturas::lee(a.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn sin_tratos_se_retrocede_como_mucho_sesenta_minutos() {
        let fila = |t, p, n| json!([t, 0, 0, 0, p, 0, 0, 0, n]);
        let antes = fila(T - HORA_MS, 8, 1);
        let sin = fila(T, 90, 0);
        let ultima = fila(T - MINUTO_MS, 10, 2);
        let tarde = fila(T + MINUTO_MS, 99, 1);
        let precio = |v: Value| ultimo_cierre(&v, T).map(f64::exp);
        assert!((precio(json!([ultima, antes, sin, tarde])).unwrap() - 10.).abs() < 1e-10);
        assert!((precio(json!([antes])).unwrap() - 8.).abs() < 1e-10);
        assert_eq!(
            precio(json!([fila(T - HORA_MS - MINUTO_MS, 7, 1), sin, tarde])),
            None
        );
        assert_eq!(precio(json!([fila(T, 0, 1), fila(T - 1, 12, 1)])), None);
    }

    #[tokio::test]
    async fn lunes_entero_con_el_viernes_y_un_grupo_compartido() {
        let lunes = T - 2 * HORA_MS;
        let (cerro, abre) = (lunes - 65 * HORA_MS, lunes + 90 * MINUTO_MS);
        let b = Arc::new(Feria::nueva(lunes));
        let mut m = Minutero::default();
        let mut lista = json!({});
        let grupo: Vec<_> = (0..28).map(nombre).collect();
        for s in &grupo[..27] {
            lista[s] = json!({"propio":-0.2,"otros":[[nombre(28),0.5]],"grupo":[grupo,-1.0],
                "antes":35,"sesiones":[[cerro,abre]]});
        }
        let a = Aperturas::lee(lista.to_string().as_bytes()).unwrap();
        let precios: Mapa<_> = (0..29)
            .map(|i| {
                m.filas.entry(nombre(i)).or_default();
                let sube: f64 = if i == 28 { 0.02 } else { 0.04 };
                (nombre(i), precio(i, cerro + 6 * MINUTO_MS) * sube.exp())
            })
            .collect();
        for min in 0..1440 {
            m.pide_cierres(&b, &a);
            tokio::task::yield_now().await;
            m.apunta(b.ahora(), &precios, &precios);
            let mut nota = Nota::Puntos(3.);
            let ya = a.mira("C03USDT", b.ahora(), &mut nota, &m);
            assert_eq!(ya, (90..105).contains(&min));
            if (55..105).contains(&min) {
                let Nota::Sitio(x, _) = nota else {
                    panic!("{min} {nota:?}")
                };
                assert!((x + 380.).abs() < 1e-8, "{x}");
            } else {
                assert_eq!(nota, Nota::Puntos(3.));
            }
            b.pasa(1);
        }
        let mut pedidos = b.han_pedido();
        pedidos.sort();
        assert_eq!(
            pedidos,
            (0..29).map(|i| (nombre(i), 61, false)).collect::<Vec<_>>()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn sin_respuesta_espera_un_minuto_y_acierta_a_la_segunda() {
        let cerro = T - 67 * HORA_MS;
        let a = asia(cerro, T + 25 * MINUTO_MS);
        let mut b = Arc::new(Feria {
            roto: Some(3),
            ..Feria::nueva(T)
        });
        let mut m = Minutero::default();
        m.filas.entry(nombre(3)).or_default();
        let p = Mapa::from([(nombre(3), precio(3, cerro + 6 * MINUTO_MS) * 1.04)]);
        for ms in [0, 59_999, 60_000, 120_000] {
            b.ahora.store(T + ms, Ordering::Relaxed);
            m.pide_cierres(&b, &a);
            tokio::time::sleep(Duration::from_millis(1)).await;
            m.apunta(b.ahora(), &p, &p);
            let mut nota = Nota::Puntos(1.);
            a.mira("C03USDT", b.ahora(), &mut nota, &m);
            if ms < MINUTO_MS {
                assert_eq!(nota, Nota::NoSeSabe);
            } else {
                assert!(matches!(nota, Nota::Sitio(x, _) if (x + 80.3632412510734).abs() < 1e-9));
            }
            assert_eq!(
                b.han_pedido().len(),
                usize::from(ms == 0 || ms == MINUTO_MS)
            );
            Arc::get_mut(&mut b).unwrap().roto = None;
        }
    }

    #[tokio::test]
    async fn de_martes_a_viernes_los_mismos_bits_y_ninguna_peticion() {
        for dia in 1..=4 {
            let ahora = T + dia * MS_POR_DIA_UTC;
            let cerro = ahora - 19 * HORA_MS;
            let a = asia(cerro, ahora + 30 * MINUTO_MS);
            let b = Arc::new(Feria::nueva(ahora));
            let mut m = Minutero::default();
            m.filas.entry(nombre(3)).or_default();
            for (t, p) in [(cerro + 6 * MINUTO_MS, 10.), (ahora, 10.4)] {
                m.apunta(t, &Mapa::from([(nombre(3), p)]), &Mapa::new());
            }
            m.pide_cierres(&b, &a);
            tokio::task::yield_now().await;
            assert!(b.han_pedido().is_empty());
            let mut nota = Nota::Puntos(0.);
            a.mira("C03USDT", ahora, &mut nota, &m);
            let Nota::Sitio(x, _) = nota else {
                panic!("{nota:?}")
            };
            let antes = -0.2049 * (10.4_f64.ln() - 10_f64.ln()) * 1e4;
            assert_eq!(x.to_bits(), antes.to_bits());
        }
    }

    /// El 4 de enero a las 00:50 UTC y tantos minutos: en Nueva York es domingo, y a una de Asia se la mira desde las 00:55.
    async fn domingo(ajustes: Ajustes, minutos: u64) -> Objetivo {
        domingo_con(ajustes, minutos, de_sobra()).await
    }

    async fn domingo_con(ajustes: Ajustes, minutos: u64, cuenta: Cuenta) -> Objetivo {
        let lunes = 1_799_020_800_000;
        let cerro = 1_798_700_400_000;
        let b = Arc::new(Feria::nueva(lunes + 50 * MINUTO_MS));
        let a = Arc::new(asia(cerro, lunes + 90 * MINUTO_MS));
        let ajustes = Ajustes {
            aperturas: Some(a.clone()),
            cada_semana: 15_000,
            ..ajustes
        };
        let reglas = cerrada::catalogo(&info()).unwrap();
        let mut m = Memoria::default();
        m.minutero.pide_cierres(&b, &a);
        tokio::time::sleep(Duration::from_millis(1)).await;
        let hora = lunes - HORA_MS;
        let o = calcular(&*b, &reglas, hora, &ajustes, &cuenta, &mut m);
        let mut o = o.await.unwrap();
        let v = o.vivo.as_mut().unwrap();
        assert!(!v.abierta());
        assert_eq!(v.tope_asia("C03USDT"), None);
        v.notas = Some(Mutex::default());
        for _ in 0..minutos {
            b.pasa(1);
            let indice = o.vivo.as_ref().unwrap().con_indice();
            let foto = Mirada::pide(&*b, indice).await.unwrap();
            o.al_minuto(&foto, b.ahora(), &cuenta, &reglas, &mut m);
        }
        o
    }

    /// El caso que debe fallar: con una regla que entre semana suelta en trozos de doce dólares, lo de Asia que el domingo ya no
    /// se quiere se queda dentro, porque ese día la orden más pequeña es de quince. El domingo sale entero.
    #[tokio::test(start_paused = true)]
    async fn lo_de_asia_que_el_domingo_ya_no_se_quiere_sale_entero() {
        let regla = json!({"dolares": 100, "parte": [0.3, 20, 60], "suelta": 0.2});
        let ajustes = Ajustes {
            semana: Some(sabe()),
            ..con_regla(regla)
        };
        let hay = -0.75;
        let cuenta = Cuenta {
            posiciones: Mapa::from([("C03USDT".into(), hay)]),
            ..de_sobra()
        };
        let o = domingo_con(ajustes, 5, cuenta).await;
        let (v, (peso, precio)) = (o.vivo.as_ref().unwrap(), o.pesos["C03USDT"]);
        let minima = v.minima("C03USDT", 1e5);
        let f = cerrada::catalogo(&info()).unwrap()["C03USDT"].limite;
        let va = cerrada::meta(f, hay, peso * 7e5, precio, true, minima);
        assert!(minima == 15.0 && va >= 0.0, "{minima} {peso} {va}");
    }

    #[tokio::test(start_paused = true)]
    async fn ano_nuevo_a_las_0055_aun_es_domingo_en_nueva_york() {
        let ajustes = Ajustes {
            dolares: Some(100.),
            ..con_semana()
        };
        let o = domingo(ajustes, 5).await;
        let v = o.vivo.as_ref().unwrap();
        let nota = v.notas.as_ref().unwrap().lock().unwrap()[3];
        assert_eq!(v.tope_asia("C03USDT"), Some(100.));
        assert_eq!(v.tope_asia("C04USDT"), None);
        // Lo menos que se le manda sale de su tope, y a los demás, del total
        assert!(v.minima("C03USDT", 1e6) == 25. && v.minima("C04USDT", 1e6) > 1_000.);
        assert!(matches!(nota, Nota::Sitio(x, _) if (x - 30.6738555851643).abs() < 1e-8));
        assert!(o.pesos["C03USDT"].0 > 0.);
        // El caso que debe fallar: con la regla de entre semana, entrar un domingo de una vez con todo lo que cabe poco a poco
        let regla =
            json!({"dolares": 32_000, "parte": [0.05, 60, 1_500], "suyo": 0.02, "nota": 100});
        let ajustes = Ajustes {
            semana: Some(sabe()),
            ..con_regla(regla.clone())
        };
        let en_dolares = |o: &Objetivo, s: &str| o.pesos[s].0 * 7. * de_sobra().patrimonio;
        let de_una_vez = domingo(ajustes.clone(), 5).await;
        assert_eq!(
            de_una_vez.vivo.as_ref().unwrap().tope_asia("C03USDT"),
            Some(1_500.)
        );
        let hay = en_dolares(&de_una_vez, "C03USDT");
        assert!(hay > 0. && hay < 1_501., "{hay}");
        // Si con la bolsa cerrada se entra por partes, los demás sí y las de Asia no: traen su tope puesto
        let archivo = json!({"reglas": [regla], "cierres": [{"entra": [0, 60, 60]}]}).to_string();
        let ajustes = Ajustes {
            repartidor: Repartidor::lee(archivo.as_bytes()).map(Arc::new),
            ..ajustes
        };
        let por_partes = domingo(ajustes, 5).await;
        assert!((en_dolares(&por_partes, "C03USDT") - hay).abs() < 1e-6 && hay > 61.);
        let mas = |o: &Objetivo| {
            (o.pesos.keys().filter(|s| *s != "C03USDT"))
                .map(|s| en_dolares(o, s).abs())
                .fold(0., f64::max)
        };
        assert!(mas(&por_partes) < 60.01 && mas(&de_una_vez) > 61.);
    }

    /// A una la decide el reparto de Asia y a la otra el del cierre: el tope de la empresa es uno para las dos.
    #[tokio::test(start_paused = true)]
    async fn una_familia_con_una_de_asia_no_gasta_dos_topes() {
        let con = |familias, minutos| {
            let ajustes = Ajustes {
                veces: 10.,
                en_uno: Some(1.12),
                familias,
                ..con_semana()
            };
            domingo(ajustes, minutos)
        };
        let peso = |o: &Objetivo, s: &str| o.pesos[s].0;
        let sin = con(None, 5).await;
        let asia = peso(&sin, "C03USDT");
        assert!(asia != 0.);
        let mut vistas = 0;
        let otras = sin.pesos.iter().filter(|(s, _)| *s != "C03USDT");
        for (otra, p) in otras.filter(|(_, p)| p.0 != 0.) {
            let f = json!({"familias":[{"nombre":"X","motivo":"la misma empresa",
                "miembros":[["C03USDT",1],[otra,(asia * p.0).signum() as i8]]}]});
            let f = Familias::lee(f.to_string().as_bytes()).unwrap();
            let f = Some(Arc::new(f));
            // Mientras decide sólo el reparto del cierre, el tope es para ella
            if peso(&con(f.clone(), 0).await, otra) == 0. {
                continue;
            }
            let juntas = con(f, 5).await;
            assert!((peso(&juntas, "C03USDT") / asia - 1.).abs() < 1e-3);
            assert_eq!(peso(&juntas, otra), 0., "{otra}");
            vistas += 1;
        }
        assert!(vistas > 0);
    }

    #[test]
    fn sin_un_precio_no_se_sabe_y_con_poco_no_se_abre() {
        let mut m = Minutero::default();
        let (cerro, abre) = (T, T + 18 * HORA_MS);
        let van = regla::minutos(abre);
        m.al_dia(abre);
        let mut fila = |s: &str, sube: f64| {
            let mut x = vec![0.0; van];
            x[van - 1] = sube;
            m.filas.entry(s.into()).or_default().minutos[0] = x;
        };
        fila("XUSDT", 0.02);
        fila("EWYUSDT", 0.09);
        fila("POCOUSDT", 0.01);
        fila("YUSDT", 0.02);
        fila("ZUSDT", 0.02);
        let a = json!({"propio": -0.3, "antes": 35, "sesiones": [[cerro, abre]]});
        let mut con = a.clone();
        con["otros"] = json!([["EWYUSDT", 0.5]]);
        let mut sin = a.clone();
        sin["otros"] = json!([["EWYUSDT", 0.5], ["NADAUSDT", 0.5]]);
        let mut poco = a.clone();
        poco["propio"] = json!(-0.2);
        // La media de los tres que se saben es (200 + 600 + 100) / 3 = 300; con tres sin precio de cinco no hay media
        let de = |g: &[&str], x: f64| {
            json!({"propio": 0.0, "grupo": [g, x], "otros": [["XUSDT", 0.5]], "antes": 60, "llega": 60,
                "sesiones": [[cerro, abre]]})
        };
        let tres = ["XUSDT", "EWYUSDT", "POCOUSDT"];
        let cuatro = de(&[tres.as_slice(), &["NADAUSDT", "NIUSDT"]].concat(), -1.0);
        let pocos = de(&["XUSDT", "EWYUSDT", "NADAUSDT", "NIUSDT", "NUSDT"], -1.0);
        let sabe = json!({"XUSDT": con, "YUSDT": sin, "POCOUSDT": poco, "EWYUSDT": cuatro, "ZUSDT": pocos});
        let sabe = Aperturas::lee(sabe.to_string().as_bytes()).unwrap();
        let mira = |s, ahora, mut nota| (sabe.mira(s, ahora, &mut nota, &m), nota);
        let siempre = Nota::Sitio(9.0, 3.0);
        // −0,3 × 200 más 0,5 × 600: lo que se mueve el otro no cuenta más que un 6 %
        let (ya, nota) = mira("XUSDT", abre, siempre);
        let Nota::Sitio(x, vale) = nota else {
            panic!("{nota:?}")
        };
        assert!(ya && (x - 240.0).abs() < 1e-9 && vale == x);
        assert_eq!(mira("YUSDT", abre, siempre), (true, Nota::NoSeSabe));
        assert_eq!(mira("POCOUSDT", abre, siempre), (true, Nota::Puntos(0.0)));
        // −1 × 300 más 0,5 × 200, hasta una hora después de abrir y con lo que se sabía al abrir
        for ahora in [abre - MINUTO_MS, abre, abre + 59 * MINUTO_MS] {
            let (ya, nota) = mira("EWYUSDT", ahora, siempre);
            let espera = if ahora < abre { 0.0 } else { -200.0 };
            assert!(ya, "con poco, o ya abierta, sólo se guarda lo que haya");
            match nota {
                Nota::Sitio(x, vale) => assert!((x - espera).abs() < 1e-9 && vale == x.abs()),
                _ => assert_eq!(nota, Nota::Puntos(espera)),
            }
        }
        assert_eq!(mira("ZUSDT", abre, siempre), (true, Nota::NoSeSabe));
        for (s, ahora) in [
            ("EWYUSDT", abre + 60 * MINUTO_MS),
            ("XUSDT", abre - 36 * MINUTO_MS),
            ("XUSDT", abre + 15 * MINUTO_MS),
            ("OTROUSDT", abre),
        ] {
            assert_eq!(mira(s, ahora, siempre), (false, siempre));
        }
        // Las noticias y lo que no se puede tocar mandan, pero recién abierta tampoco se abre con ellas
        for nota in [Nota::Noticia(9.0, 3), Nota::NoSeSabe, Nota::Fuera] {
            assert_eq!(mira("XUSDT", abre - 1, nota), (false, nota));
            assert_eq!(mira("XUSDT", abre, nota), (true, nota));
        }
    }

    // Rojo sin la demora de escucha, la de orden o el aviso entre pulsos.
    #[tokio::test(start_paused = true)]
    async fn un_uno_por_ciento_a_las_diez() {
        let diez = T + 8 * HORA_MS;
        let prueba =
            |activa| simula::pruebas_cola::salto(diez, info(), precio, con_semana(), activa);
        let (reloj, _) = prueba(false).await;
        let (aviso, pedidos) = prueba(true).await;
        assert_eq!(aviso[0].2, 3);
        assert!((5910..=5912).contains(&(aviso[0].0 - diez)), "{aviso:?}");
        println!("Demora del bucle en ms = {}", aviso[0].0 - diez - 5910);
        assert_eq!(reloj[0].2, 3);
        assert!(reloj[0].0 >= diez + 60_500);
        assert_eq!((aviso, pedidos), prueba(true).await);
    }

    /// La feria con el reloj de la prueba, para el motor entero. Apunta cuándo se piden los índices, y cuándo sale cada orden, de
    /// cuántos dólares y si espera en el libro.
    struct EnMarcha {
        canal: Option<Canal>,
        feria: Feria,
        empieza: tokio::time::Instant,
        patrimonio: f64,
        /// Cuándo no contestan los libros donde se opera.
        ciego: std::ops::Range<u64>,
        /// Cuándo dice la cuenta que no hay dinero.
        cero: std::ops::Range<u64>,
        red_ms: u64,
        indices: Mutex<Vec<u64>>,
        puestas: Mutex<Vec<(String, u64, f64, bool)>>,
    }

    impl EnMarcha {
        fn nueva(canal: Option<Canal>, feria: Feria, ciego: std::ops::Range<u64>) -> Self {
            let salta = T + 4 * MINUTO_MS;
            feria.salta.fetch_min(salta, Ordering::Relaxed);
            Self {
                canal,
                feria,
                empieza: tokio::time::Instant::now(),
                patrimonio: de_sobra().patrimonio,
                red_ms: 0,
                ciego,
                cero: 0..0,
                indices: Mutex::default(),
                puestas: Mutex::default(),
            }
        }

        /// Ocho minutos de un lunes de madrugada.
        async fn corre(self: &Arc<Self>, ajustes: Ajustes, cada_precio: bool) {
            let quien = (std::process::id(), std::thread::current().id());
            let carpeta = std::env::temp_dir().join(format!("abierta_en_marcha_{quien:?}"));
            std::fs::create_dir_all(&carpeta).unwrap();
            let semana = ajustes.semana.clone();
            let config = Configuracion {
                activa: true,
                bolsa: true,
                cada_precio,
                semana: semana.as_ref(),
                en_uno: ajustes.en_uno,
                estado: &carpeta.join("estado.json"),
                alto: &carpeta.join("ALTO"),
                hasta: Some(T + 8 * MINUTO_MS),
                referencia: Some((dia_utc(T), self.patrimonio)),
                tamano: ajustes.veces,
                ..Default::default()
            };
            let registro = Registro::leer(config.estado, "prueba".into()).unwrap();
            let fin = vigilar(Arc::clone(self), Receta::Bolsa(ajustes), registro, config).await;
            std::fs::remove_dir_all(&carpeta).unwrap();
            fin.unwrap();
        }
    }

    impl Bolsa for EnMarcha {
        fn libros_ahora(&self) -> Option<(Value, bool)> {
            if self.red_ms == 0 || self.canal()?.reciente().is_none() {
                return None;
            }
            let filas = (1..TODOS)
                .map(|i| {
                    let p = precio(i, self.ahora());
                    json!({"symbol":nombre(i),"bidPrice":p*0.9999,"askPrice":p*1.0001})
                })
                .collect();
            Some((Value::Array(filas), true))
        }

        fn canal(&self) -> Option<&Canal> {
            self.canal.as_ref()
        }
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            self.feria.tramos().await
        }
        fn ahora(&self) -> u64 {
            T + 20_000 + self.empieza.elapsed().as_millis() as u64
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            let ahora = self.ahora();
            if self.red_ms > 0
                && matches!(
                    dato,
                    Dato::Precios | Dato::Indices | Dato::LibrosReales | Dato::Libros | Dato::Hora
                )
            {
                tokio::time::sleep(Duration::from_millis(self.red_ms)).await;
            }
            self.feria.ahora.store(ahora, Ordering::Relaxed);
            match dato {
                Dato::Hora => return Ok(Value::Null),
                Dato::Libros if self.ciego.contains(&ahora) => return Err("sin libros".into()),
                Dato::Indices => self.indices.lock().unwrap().push(ahora),
                _ => {}
            }
            self.feria.datos(dato).await
        }
        async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
            cerrada::catalogo(&info())
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            Ok(Cuenta {
                palancas: (0..TODOS).map(|i| (nombre(i), 20)).collect(),
                patrimonio: self.patrimonio,
                solo_cierre: self.cero.contains(&self.ahora()),
                ..de_sobra()
            })
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            Ok(())
        }
        async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
            if p.metodo == Metodo::Post {
                let de = |clave| {
                    let suyo = p.consulta.split('&').find_map(|x| x.strip_prefix(clave));
                    suyo.unwrap().parse::<f64>().unwrap()
                };
                let dolares = de("quantity=") * de("price=");
                let espera = p.consulta.contains("timeInForce=GTX");
                let puesta = (p.simbolo.clone(), self.ahora(), dolares, espera);
                self.puestas.lock().unwrap().push(puesta);
            }
            if self.red_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.red_ms)).await;
            }
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: p.metodo != Metodo::Delete,
            })
        }
    }

    /// Con cada segundo, con cada minuto y sin decir el ritmo la bolsa oye también su cuenta. Las monedas, sólo con cada segundo.
    #[test]
    fn lo_que_oye_cada_motor_segun_el_ritmo() {
        let de_semana = sabe();
        let con = |cada_semana, cada_precio, semana: bool| {
            que_oye(&Configuracion {
                bolsa: true,
                semana: semana.then_some(&de_semana),
                en_uno: Some(1.12),
                cada_semana,
                cada_precio,
                ..Default::default()
            })
        };
        for (cada, oye) in [
            (None, (Some(false), false)),
            (Some(60), (Some(false), false)),
            (Some(1), (Some(false), true)),
            (Some(5), (Some(true), false)),
            (Some(30), (None, false)),
        ] {
            assert_eq!(con(cada, false, true), oye, "{cada:?}");
            assert_eq!(con(cada, false, false), (None, false), "{cada:?}");
        }
        assert_eq!(con(Some(30), true, true), (Some(true), false));
        assert_eq!(con(None, true, true), (Some(false), false));
        // Con un cambio pendiente ya se oye lo que la regla de después puede necesitar, aunque la de ahora no sepa de entre semana
        let cambios = cambios::Cambios::nuevo("no_se_lee.json".into());
        for (cada, cada_precio, oye) in [
            (5, false, Some(true)),
            (30, true, Some(true)),
            (30, false, None),
        ] {
            let c = Configuracion {
                bolsa: true,
                en_uno: Some(1.12),
                cada_semana: Some(cada),
                cada_precio,
                cambia: Some(&cambios),
                ..Default::default()
            };
            assert_eq!(que_oye(&c), (oye, false), "{cada} {cada_precio}");
        }
    }

    /// Los índices son viejos y se piden. El canal sigue; se corta a los 100 ms; o la red no contesta. Los casos que deben fallar:
    /// quedarse sin nada con que decidir ese minuto porque se cortó, volver a preguntarlo todo sin que se haya cortado, y decidir
    /// con el índice de hace dos segundos porque la red falló.
    #[tokio::test(start_paused = true)]
    async fn si_el_canal_se_corta_mientras_se_completa_se_pregunta_todo() {
        for (corta, contesta, indices, veces) in [
            (false, true, TODOS, 1),
            (true, true, TODOS, 2),
            (false, false, 0, 0),
        ] {
            let feria = Feria::nueva(T);
            let foto = Mirada::pide(&feria, true).await.unwrap();
            let mut b = EnMarcha::nueva(Some(Canal::falso(&foto)), feria, 0..0);
            b.red_ms = 230;
            let b = Arc::new(b);
            tokio::time::advance(Duration::from_millis(2001)).await;
            for (s, p) in &foto.precios {
                let trato = json!({"e":"aggTrade","s":s,"p":p});
                b.canal().unwrap().inyecta(trato);
            }
            let mut completan = JoinSet::new();
            let bolsa = Arc::clone(&b);
            completan.spawn(async move {
                if !contesta {
                    return Err("sin red".to_owned());
                }
                let falta = [false, true, false];
                (bolsa.canal().unwrap())
                    .completar(bolsa.as_ref(), falta)
                    .await
            });
            let corte = async {
                tokio::time::sleep(Duration::from_millis(100)).await;
                if corta {
                    b.canal().unwrap().corta();
                }
            };
            let (m, ()) = tokio::join!(Mirada::al_completar(b.as_ref(), &mut completan), corte);
            assert_eq!(m.unwrap().indices.len(), indices, "{corta} {contesta}");
            assert_eq!(b.indices.lock().unwrap().len(), veces, "{corta} {contesta}");
        }
    }

    /// Cuánto después del minuto sale la primera orden de cada uno de los dos que saltan, si uno calla, la red tarda 230 ms y la
    /// cuenta dice un rato que no hay dinero.
    async fn con_un_mudo(mudo: usize, cero: std::ops::Range<u64>) -> [Option<u64>; 2] {
        let feria = Feria::nueva(T);
        let canal = Canal::falso(&Mirada::pide(&feria, true).await.unwrap());
        let mut b = EnMarcha::nueva(Some(canal), feria, 0..0);
        let corte = T + 4 * MINUTO_MS;
        (b.red_ms, b.cero) = (230, corte + cero.start..corte + cero.end);
        let b = Arc::new(b);
        let mensajes = async {
            tokio::time::sleep(Duration::from_millis(corte - b.ahora() - 2500)).await;
            let c = b.canal().unwrap();
            let fuente = Feria::nueva(corte);
            fuente.salta.store(corte, Ordering::Relaxed);
            let datos = Mirada::pide(&fuente, true).await.unwrap();
            c.foto(Some(&datos));
            tokio::time::sleep(Duration::from_millis(2490)).await;
            for i in (0..TODOS).filter(|i| *i != mudo) {
                let s = nombre(i);
                let (compra, venta) = datos.libros[&s];
                c.inyecta(json!({"e":"aggTrade","s":s,"p":datos.precios[&s]}));
                c.inyecta(json!({"e":"markPriceUpdate","s":s,"i":datos.indices[&s]}));
                c.inyecta(json!({"e":"bookTicker","s":s,"b":compra,"a":venta}));
            }
        };
        tokio::join!(b.corre(con_semana(), false), mensajes);
        let puestas = b.puestas.lock().unwrap();
        [3, 4].map(|i| {
            let suya = |p: &&(String, u64, f64, bool)| p.0 == nombre(i) && p.1 >= corte;
            puestas.iter().find(suya).map(|p| p.1 - corte)
        })
    }

    /// El que calla puede ser cualquiera, o el que hay que comprar: ése sale cuando la red trae lo suyo. El caso que debe fallar: que
    /// justo entonces la cuenta diga que no hay dinero, se vuelva a leer, y lo que trajo la red se dé por gastado: el que faltaba
    /// esperaría al minuto siguiente.
    #[tokio::test(start_paused = true)]
    async fn minuto_con_red_de_230_y_un_mudo() {
        let pronto = |t: Option<u64>, hasta| t.is_some_and(|t| t < hasta);
        let salen = con_un_mudo(0, 0..0).await;
        assert!(salen.iter().all(|t| pronto(*t, 150)), "{salen:?}");
        // Tras dudar de la cuenta se descansa tres segundos antes de volver a leerla
        for (cero, tarda) in [(0..0, 1_000), (100..400, 5_000)] {
            let salen = con_un_mudo(3, cero.clone()).await;
            let bien = salen[0].is_some_and(|t| (230..tarda).contains(&t));
            assert!(bien, "{cero:?} {salen:?}");
            assert!(pronto(salen[1], 150), "{cero:?} {salen:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn la_red_repone_el_par_solo_si_el_cero_es_anterior() {
        let feria = Feria::nueva(T);
        let foto = Mirada::pide(&feria, true).await.unwrap();
        let c = Canal::falso(&foto);
        let mut b = EnMarcha::nueva(Some(c), feria, 0..0);
        b.red_ms = 230;
        let canal = b.canal().unwrap();
        let s = nombre(3);
        let vaciar = || canal.inyecta(json!({"e":"bookTicker","s":s,"b":0,"a":777.}));
        vaciar();
        tokio::time::advance(Duration::from_millis(1)).await;
        let llega = async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            vaciar();
        };
        let falta = [false, false, true];
        let (fin, ()) = tokio::join!(canal.completar(&b, falta), llega);
        fin.unwrap();
        assert!(!canal.reciente().unwrap().0.libros.contains_key(&s));
        tokio::time::advance(Duration::from_millis(1)).await;
        canal.completar(&b, falta).await.unwrap();
        assert_eq!(
            canal.reciente().unwrap().0.libros[&s],
            Mirada::pide(&b.feria, true).await.unwrap().libros[&s]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn la_primera_lectura_no_trae_una_compra_ya_retirada() {
        let feria = Feria::nueva(T);
        let foto = Mirada::pide(&feria, true).await.unwrap();
        let s = nombre(3);
        assert!(foto.libros.contains_key(&s));
        let c = Canal::falso(&foto);
        c.corta();
        c.inyecta(json!({"e":"bookTicker","s":s,"b":0,"a":777.}));
        assert!(c.mirada().is_none());
        let b = EnMarcha::nueva(Some(c), feria, 0..0);
        let m = Mirada::pide(&b, true).await.unwrap();
        assert!(!m.libros.contains_key(&s));
        assert_eq!(m.libros.len(), foto.libros.len() - 1);
        assert_eq!(m.precios.len(), foto.precios.len());
    }

    #[tokio::test(start_paused = true)]
    async fn el_respaldo_no_pisa_el_indice_recibido_en_vuelo() {
        let feria = Feria::nueva(T);
        let foto = Mirada::pide(&feria, true).await.unwrap();
        let c = Canal::falso(&foto);
        let mut b = EnMarcha::nueva(Some(c), feria, 0..0);
        b.red_ms = 230;
        let canal = b.canal().unwrap();
        tokio::time::advance(Duration::from_millis(2001)).await;
        for i in 0..TODOS {
            let s = nombre(i);
            canal.inyecta(json!({"e":"aggTrade","s":s,"p":foto.precios[&s]}));
        }
        let (_, falta) = canal.reciente().unwrap();
        assert_eq!(falta, [false, true, false]);
        let llega = async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            canal.inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":777.125}));
        };
        let (fin, ()) = tokio::join!(canal.completar(&b, falta), llega);
        fin.unwrap();
        let (m, falta) = canal.reciente().unwrap();
        assert_eq!(falta, [false; 3]);
        assert_eq!(m.indices[&nombre(3)], 777.125);
        assert_eq!(m.indices.len(), TODOS);
        assert_eq!(b.indices.lock().unwrap().len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn misma_foto_mismas_notas_y_corte_con_respaldo() {
        let (obj, foto, t, mut memoria, _) = al_minuto(&con_semana()).await;
        let v = obj.vivo.unwrap();
        let cerrada::Regla::Abierta(dia, sabe) = &v.regla else {
            panic!()
        };
        let c = Canal::falso(&foto);
        let (otra, falta) = c.reciente().unwrap();
        assert_eq!(falta, [false; 3]);
        let mut calcula = |m| {
            let d = dicen(dia, sabe, &v.nombres, m, t, &mut memoria.minutero, true).unwrap();
            (d.notas, format!("{:?} {:?}", d.espera, d.mueven))
        };
        assert_eq!(calcula(&foto), calcula(&otra));
        c.corta();
        let b = EnMarcha::nueva(Some(c), Feria::nueva(T), 0..0);
        assert!(!Mirada::pide(&b, true).await.unwrap().indices.is_empty());
        assert_eq!(b.indices.lock().unwrap().len(), 1);
    }

    /// El motor entero, ocho minutos de un lunes de madrugada. El caso que debe fallar: que entre semana los precios lleguen sin
    /// el índice, y sólo se decida una vez por hora. Lo vio la revisión del paquete 50. Y el otro: que con cien mil dólares y
    /// cien como mucho en cada uno no salga ninguna orden, por ser pequeñas para esa cuenta. Lo vio el simulador.
    #[tokio::test(start_paused = true)]
    async fn el_motor_mira_el_indice_cada_minuto_y_compra_en_el_que_toca() {
        let con_tope = Ajustes {
            aperturas: Some(Arc::new(asia(T - 67 * HORA_MS, T + 90 * MINUTO_MS))),
            veces: 14.0,
            en_uno: Some(1.12),
            pierde: 0.18,
            dolares: Some(100.0),
            ..con_semana()
        };
        // Rojo si el aviso espera al siguiente pulso o si se quita «!despierta &&» del descanso.
        for (ajustes, por_precio) in [
            (con_semana(), false),
            (con_tope.clone(), false),
            (con_tope, true),
        ] {
            let tope = ajustes.dolares;
            let feria = Feria::nueva(T);
            let canal = if por_precio {
                Some(Canal::falso(&Mirada::pide(&feria, true).await.unwrap()))
            } else {
                None
            };
            let b = Arc::new(EnMarcha::nueva(canal, feria, 0..0));
            let enviar = async {
                let Some(canal) = b.canal() else { return };
                // A 24,662 s, entre el pulso de 24,500 y el de 24,750. Antes, la ruta sigue hablando.
                for i in 1..=6 {
                    tokio::time::sleep(Duration::from_millis(777)).await;
                    let indice = precio(3, T) * if i == 6 { 1.01 } else { 1.0 };
                    canal.inyecta(json!({"e":"markPriceUpdate","s":nombre(3),"i":indice}));
                }
            };
            tokio::join!(b.corre(ajustes, por_precio), enviar);
            let pedidos = b.feria.han_pedido();
            assert_eq!(
                pedidos.iter().filter(|p| p.1 == 61).count(),
                usize::from(tope.is_some())
            );
            let minutos: BTreeSet<_> = (b.indices.lock().unwrap().iter())
                .map(|t| (t - T) / MINUTO_MS)
                .collect();
            assert!((1..8).all(|m| minutos.contains(&m)), "{minutos:?}");
            let puestas = b.puestas.lock().unwrap();
            if por_precio {
                let (s, t, ..) = puestas.first().expect("el cruce no despertó al motor");
                assert_eq!(s, "C03USDT");
                assert!((24_662..24_750).contains(&(t - T)), "{puestas:?}");
                assert!(puestas
                    .iter()
                    .any(|(s, t, ..)| s == "C04USDT" && (240_000..242_000).contains(&(t - T))));
                continue;
            }
            for s in ["C03USDT", "C04USDT"] {
                let (_, t, dolares, _) = puestas.iter().find(|(x, ..)| x == s).expect(s);
                assert!(
                    (4 * MINUTO_MS..4 * MINUTO_MS + 2_000).contains(&(t - T)),
                    "{s} {t}"
                );
                assert!(
                    tope.is_none_or(|x| (0.8 * x..1.05 * x).contains(dolares)),
                    "{s} {dolares}"
                );
            }
            assert!(puestas
                .iter()
                .all(|(s, ..)| s == "C03USDT" || s == "C04USDT"));
        }
    }

    /// El caso que debe fallar: que las órdenes salgan del doble, porque en algún sitio se cuente con la cuenta entera.
    #[tokio::test(start_paused = true)]
    async fn con_media_cuenta_el_motor_pone_lo_mismo_que_con_la_mitad_del_dinero() {
        let mut salen = Vec::new();
        for (patrimonio, pone) in [(1e5, 0.5), (5e4, 1.0)] {
            let r = json!({"pone": [pone, 1], "reglas": [{}]}).to_string();
            let ajustes = Ajustes {
                repartidor: Repartidor::lee(r.as_bytes()).map(Arc::new),
                ..con_semana()
            };
            let mut b = EnMarcha::nueva(None, Feria::nueva(T), 0..0);
            b.patrimonio = patrimonio;
            let b = Arc::new(b);
            b.corre(ajustes, false).await;
            salen.push(std::mem::take(&mut *b.puestas.lock().unwrap()));
        }
        assert!(!salen[0].is_empty() && salen[0] == salen[1], "{salen:?}");
    }

    /// Dos prometen tanto que no esperan. En la primera decisión, con la ronda recién hecha, tampoco. En el minuto cuatro no se
    /// ven los libros hasta un rato después. El caso que debe fallar: que al volver los libros se coja lo que prometía hace medio
    /// minuto, o que la ronda nueva ponga a esperar lo que no espera.
    #[tokio::test(start_paused = true)]
    async fn lo_que_no_se_pudo_coger_a_tiempo_espera_en_el_libro() {
        let cuatro = T + 4 * MINUTO_MS;
        for (salta, sale, ciego, espera) in [
            (T, T + 20_000, 0..0, false),
            (cuatro, cuatro, 0..0, false),
            (cuatro, cuatro + 5_000, cuatro - 500..cuatro + 5_000, false),
            (cuatro, cuatro + 30_000, cuatro - 500..cuatro + 30_000, true),
        ] {
            let ajustes = Ajustes {
                veces: 14.0,
                en_uno: Some(1.12),
                pierde: 0.18,
                semana: Some(sabe_del_sitio()),
                ..con_regla(json!({"dolares": 400, "cruza": [15, 150]}))
            };
            let feria = Feria::nueva(T);
            feria.salta.store(salta, Ordering::Relaxed);
            let b = Arc::new(EnMarcha::nueva(None, feria, ciego));
            b.corre(ajustes, false).await;
            let puestas = b.puestas.lock().unwrap();
            for s in ["C03USDT", "C04USDT"] {
                let p = puestas.iter().find(|p| p.0 == s).expect(s);
                assert!((sale..sale + 4_000).contains(&p.1), "{sale} {p:?}");
                assert_eq!(p.3, espera, "{p:?}");
            }
        }
    }

    /// Lo que se decidió a las 8:59 de Nueva York no sigue comprando a las nueve, aunque no lleguen precios nuevos.
    #[tokio::test]
    async fn a_las_nueve_de_nueva_york_no_se_abre_ni_con_lo_de_antes() {
        let nueve = T + 11 * HORA_MS;
        let b = Feria::nueva(nueve - MINUTO_MS + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (nada, mut memoria) = (de_sobra(), Memoria::default());
        let corte = corte_cada(HORA_MS, b.ahora());
        let o = calcular(&b, &reglas, corte, &con_semana(), &nada, &mut memoria).await;
        let o = o.unwrap();
        assert!(o.abre(nueve - 1) && !o.abre(nueve));
    }

    /// El que se compró espera a venderse más arriba, y a la hora se suelta si ya no promete. El caso que debe fallar: soltar
    /// a la hora el que todavía promete.
    #[tokio::test]
    async fn entre_semana_cada_uno_lleva_lo_suyo_espera_ganar_y_a_la_hora_se_suelta() {
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (nada, mut memoria) = (de_sobra(), Memoria::default());
        let ajustes = Ajustes {
            veces: 7.0,
            en_uno: Some(0.56),
            ..con_semana()
        };
        let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &nada, &mut memoria).await;
        let mut o = o.unwrap();
        b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
        b.pasa(1);
        let mirada = Mirada::pide(&b, true).await.unwrap();
        o.al_minuto(&mirada, b.ahora(), &nada, &reglas, &mut memoria);
        // El mismo que se compraba y el mismo que se vendía, pero con lo suyo, y sin nada que vender todavía
        let p = puestos(&o);
        assert_eq!([p[0].0, p[1].0], ["C03USDT", "C04USDT"]);
        assert!(p[0].1 > 0.0 && p[1].1 < 0.0 && o.gana.is_empty());
        assert!(p
            .iter()
            .all(|(_, x)| x.abs() <= 0.56 / 7.0 + 1e-12 && x.abs() != 0.05));
        // Ya se llevan esos dos, enteros, y uno que no promete nada
        let suyo = |s: &str| o.pesos[s].0 * 7e5 / o.pesos[s].1;
        let lleva = Cuenta {
            posiciones: Mapa::from([
                ("C03USDT".to_string(), suyo("C03USDT")),
                ("C04USDT".to_string(), suyo("C04USDT")),
                ("C07USDT".to_string(), 2e4 / o.pesos["C07USDT"].1),
            ]),
            ..de_sobra()
        };
        let desde = b.ahora();
        for minuto in 1..=62 {
            b.pasa(1);
            let mirada = Mirada::pide(&b, true).await.unwrap();
            let Some(v) = &o.vivo else { panic!() };
            let q = v
                .pesos(&mirada, b.ahora(), &lleva, &reglas, &mut memoria)
                .unwrap();
            let gana = |s: &str| q.gana.get(s).copied().unwrap_or(0.0) * 1e4;
            // El siete no se mueve de su índice: su nota es cero, ni a favor ni en contra, y no se suelta
            assert!(q.pesos["C07USDT"].0 > 0.0 && (gana("C07USDT") - 10.0).abs() < 1e-6);
            if minuto == 1 {
                // Lo que se espera de ellos, dos veces, y diez puntos más
                assert!(
                    gana("C03USDT") > 20.0 && gana("C04USDT") > 20.0,
                    "{:?}",
                    q.gana
                );
                assert!((q.pesos["C03USDT"].0 - o.pesos["C03USDT"].0).abs() < 1e-3);
            }
        }
        assert!(memoria.desde.len() == 3 && memoria.desde.values().all(|(_, t)| *t > desde));
        // Si cambia de lado, vuelve a empezar a contar, y el que ya no está se olvida
        let Some(v) = &o.vivo else { panic!() };
        let gira = Cuenta {
            posiciones: Mapa::from([("C03USDT".to_string(), -2.0)]),
            ..de_sobra()
        };
        let mirada = Mirada::pide(&b, true).await.unwrap();
        v.pesos(&mirada, b.ahora(), &gira, &reglas, &mut memoria)
            .unwrap();
        assert_eq!(
            memoria.desde,
            Mapa::from([("C03USDT".to_string(), (false, b.ahora()))])
        );
    }

    /// De lunes a viernes, con tope de dinero todo sale como si sólo hubiera ése, y la noche en que vuelve la bolsa trabaja entero,
    /// hasta las siete de la mañana de Nueva York, en verano y en invierno.
    /// El caso que debe fallar: que el tope valga siempre, o que no valga nunca.
    #[tokio::test]
    async fn entre_semana_trabaja_como_mucho_lo_que_diga_la_regla() {
        let reglas = cerrada::catalogo(&info()).unwrap();
        // T es el lunes 14 de septiembre a las 02 UTC. El 26 de noviembre fue festivo.
        let siete = T + 9 * HORA_MS;
        let viernes = T + (74 * 24 + 10) * HORA_MS;
        for (t, trabaja) in [
            (T, 40_000.0),
            (T + 24 * HORA_MS, 10_000.0),
            (T + 48 * HORA_MS, 10_000.0),
            (siete - MINUTO_MS, 40_000.0),
            (siete, 10_000.0),
            (viernes - MINUTO_MS, 40_000.0),
            (viernes, 10_000.0),
        ] {
            let mut salen = Vec::new();
            for (patrimonio, regla) in
                [(40_000.0, json!({"trabaja": 10_000})), (trabaja, json!({}))]
            {
                let c = Cuenta {
                    patrimonio,
                    ..de_sobra()
                };
                let (ajustes, mut m) = (con_regla(regla), Memoria::default());
                let b = Feria::nueva(t + 300);
                let o =
                    calcular(&b, &reglas, t - t % HORA_MS - HORA_MS, &ajustes, &c, &mut m).await;
                let o = o.unwrap();
                assert_eq!(o.vivo.as_ref().unwrap().dinero(&c), trabaja, "{t}");
                salen.push(o.pesos);
            }
            assert!(!salen[0].is_empty() && salen[0] == salen[1], "{t}");
        }
    }

    /// El escalón se elige con el dinero entero y no con el que trabaja, y si un minuto no salen los pesos sigue trabajando el de
    /// antes. El caso que debe fallar: que quien trabaja con 10.000 no pase nunca al escalón de los 40.000.
    #[tokio::test]
    async fn el_tope_no_impide_subir_de_escalon() {
        let reglas = cerrada::catalogo(&info()).unwrap();
        let regla = json!({"reglas": [{"trabaja": 10_000}, {"desde": 40_000}]}).to_string();
        let ajustes = Ajustes {
            repartidor: Repartidor::lee(regla.as_bytes()).map(Arc::new),
            ..con_regla(json!({}))
        };
        let con = |patrimonio| Cuenta {
            patrimonio,
            ..de_sobra()
        };
        let t = T + 24 * HORA_MS;
        let (b, mut m) = (Feria::nueva(t + 300), Memoria::default());
        let o = calcular(&b, &reglas, t - HORA_MS, &ajustes, &con(39_000.0), &mut m).await;
        let mut v = o.unwrap().vivo.unwrap();
        assert_eq!(v.trabaja, 10_000.0);
        let mirada = Mirada::pide(&b, true).await.unwrap();
        for (mirada, cuenta, sale) in [
            (&mirada, 45_000.0, true),
            (&Mirada::default(), 20_000.0, false),
        ] {
            let q = v.pesos_de_ahora(mirada, b.ahora(), &con(cuenta), &reglas, &mut m);
            assert_eq!((q.is_ok(), v.trabaja), (sale, f64::INFINITY), "{cuenta}");
        }
    }

    /// Se llenó un trozo y sigue prometiendo como para entrar: se pide lo que falta, y ese minuto no espera a venderse. El caso
    /// que debe fallar: pedir menos de una orden, que Binance no admite, y quedarse sin la salida.
    #[tokio::test]
    async fn el_que_se_lleno_a_medias_se_completa_y_si_no_da_para_una_orden_espera_a_venderse() {
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let mut memoria = Memoria::default();
        let ajustes = Ajustes {
            veces: 7.0,
            en_uno: Some(0.56),
            ..con_semana()
        };
        let o = calcular(
            &b,
            &reglas,
            T - HORA_MS,
            &ajustes,
            &de_sobra(),
            &mut memoria,
        )
        .await;
        let o = o.unwrap();
        b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
        b.pasa(1);
        let mirada = Mirada::pide(&b, true).await.unwrap();
        // Los dólares que se quieren del tres llevando esos, y si espera a venderlos
        let mut quiere = |patrimonio: f64, lleva: f64| {
            let c = Cuenta {
                patrimonio,
                posiciones: Mapa::from([("C03USDT".into(), lleva / mirada.precios["C03USDT"])]),
                ..Default::default()
            };
            let v = o.vivo.as_ref().unwrap();
            let q = v.pesos(&mirada, b.ahora(), &c, &reglas, &mut memoria);
            let q = q.unwrap();
            let espera = q.gana.contains_key("C03USDT");
            (q.pesos["C03USDT"].0 * 7.0 * patrimonio, espera)
        };
        let suyo = quiere(1_000.0, 0.0).0;
        assert!((100.0..=560.0).contains(&suyo), "{suyo}");
        for (parte, queda) in [(0.3, 1.0), (0.7, 1.0), (0.8, 0.8), (1.0, 1.0)] {
            let (hay, espera) = quiere(1_000.0, parte * suyo);
            assert!((hay / suyo - queda).abs() < 1e-9, "{parte} {hay} {suyo}");
            assert_eq!(espera, parte > 0.75, "{parte}");
        }
        // Con una cuenta en la que lo suyo son dieciséis dólares faltan cuatro y medio: no da para una orden de cinco
        let poca = 16.0 / suyo * 1_000.0;
        let (hay, espera) = quiere(poca, 11.5);
        assert!((hay - 11.5).abs() < 1e-9 && espera, "{hay}");
        assert!(!quiere(poca, 8.0).1);
    }

    /// Con seis mil dólares, cada contrato lleva lo que se diga en dólares y no siete mil. El caso que debe fallar: que el tope
    /// se cuente en partes de la cuenta, y crezca con ella.
    #[tokio::test]
    async fn entre_semana_en_un_contrato_no_se_ponen_mas_dolares_de_los_dichos() {
        let reglas = cerrada::catalogo(&info()).unwrap();
        let mayor = async |patrimonio: f64, dolares: Option<f64>| {
            let b = Feria::nueva(T + 300);
            let c = Cuenta {
                patrimonio,
                ..Default::default()
            };
            let ajustes = Ajustes {
                veces: 14.0,
                en_uno: Some(1.12),
                pierde: 0.18,
                dolares,
                ..con_semana()
            };
            let mut memoria = Memoria::default();
            let mut o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &c, &mut memoria)
                .await
                .unwrap();
            b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
            b.pasa(1);
            let mirada = Mirada::pide(&b, true).await.unwrap();
            o.al_minuto(&mirada, b.ahora(), &c, &reglas, &mut memoria);
            let mayor = (o.pesos.values()).fold(0f64, |m, p| m.max(p.0.abs()));
            mayor * 14.0 * patrimonio
        };
        assert!(mayor(6_500.0, None).await > 1_000.0);
        for patrimonio in [500.0, 6_500.0] {
            let hay = mayor(patrimonio, Some(100.0)).await;
            assert!((hay - 100.0).abs() < 1e-6, "{patrimonio} {hay}");
        }
        // Con poco dinero manda lo de siempre
        let poco = mayor(50.0, None).await;
        assert!((10.0..100.0).contains(&poco), "{poco}");
        assert_eq!(mayor(50.0, Some(100.0)).await, poco);
    }

    /// Entre semana con esa regla para cualquier dinero, y con notas de 24 puntos básicos: la del tres, a comprar, y la del
    /// cuatro, a vender. Las demás son cero.
    fn con_regla(manda: Value) -> Ajustes {
        let r = Repartidor::lee(json!({ "reglas": [manda] }).to_string().as_bytes());
        Ajustes {
            veces: 7.0,
            en_uno: Some(0.56),
            repartidor: Some(Arc::new(r.unwrap())),
            semana: regla::Aprendido::lee(&escrito_con(0.2)).map(Arc::new),
            ..con_semana()
        }
    }

    /// Un minuto después de la primera decisión: con qué se decide, qué se ve, a qué hora, y lo que se recuerda.
    async fn al_minuto(ajustes: &Ajustes) -> (Objetivo, Mirada, u64, Memoria, Mapa<Reglas>) {
        si_saltan(2, ajustes).await
    }

    async fn si_saltan(
        cuantos: usize,
        ajustes: &Ajustes,
    ) -> (Objetivo, Mirada, u64, Memoria, Mapa<Reglas>) {
        let (mut b, mut memoria) = (Feria::nueva(T + 300), Memoria::default());
        b.cuantos = cuantos;
        let reglas = cerrada::catalogo(&info()).unwrap();
        let o = calcular(&b, &reglas, T - HORA_MS, ajustes, &de_sobra(), &mut memoria).await;
        b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
        b.pasa(1);
        let mirada = Mirada::pide(&b, true).await.unwrap();
        (o.unwrap(), mirada, b.ahora(), memoria, reglas)
    }

    /// Una cuenta que lleva esos dólares de un contrato.
    fn con_uno(patrimonio: f64, s: &str, dolares: f64, mirada: &Mirada) -> Cuenta {
        let q = Mapa::from([(s.to_owned(), dolares / mirada.precios[s])]);
        Cuenta {
            patrimonio,
            posiciones: q,
            ..Default::default()
        }
    }

    /// Seiscientos dólares comprados, del que hay que comprar y del que hay que vender. El caso que debe fallar: la nota se da
    /// la vuelta y se suelta, o lo que se lleva se pone a la venta sin pedirlo. Pasado el rato sale lo que ya no va a favor, y lo
    /// demás sigue.
    #[tokio::test]
    async fn entre_semana_se_aguanta_lo_que_diga_la_regla() {
        let (tres, cuatro) = (nombre(3), nombre(4));
        let aguanta = |contra, gana| json!({"aguanta": 120, "contra": contra, "gana": gana});
        for (regla, casos) in [
            (json!({}), vec![(&tres, 1, 600.0), (&cuatro, 1, 0.0)]),
            (aguanta(20, 0), vec![(&tres, 1, 600.0), (&cuatro, 1, 0.0)]),
            (
                aguanta(30, 0),
                vec![
                    (&tres, 1, 600.0),
                    (&tres, 300, 600.0),
                    (&cuatro, 1, 600.0),
                    (&cuatro, 118, 600.0),
                    (&cuatro, 119, 0.0),
                ],
            ),
            (
                aguanta(30, 40),
                vec![(&tres, 1, 600.0), (&cuatro, 1, 600.0)],
            ),
        ] {
            let (o, mirada, ahora, mut memoria, reglas) =
                al_minuto(&con_regla(regla.clone())).await;
            for (s, minutos, queda) in casos {
                let c = con_uno(1_000.0, s, 600.0, &mirada);
                memoria.desde = Mapa::from([(s.clone(), (true, ahora - minutos * MINUTO_MS))]);
                let v = o.vivo.as_ref().unwrap();
                let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
                let q = q.unwrap();
                let hay = q.pesos[s].0 * 7_000.0;
                let caso = format!("{regla} {s} {minutos}: {hay} {:?}", q.gana);
                assert!((hay - queda).abs() < 1e-6, "{caso}");
                let gana = q.gana.get(s).map_or(0.0, |x| x * 1e4);
                let pide = match regla["gana"].as_f64() {
                    _ if queda == 0.0 => gana == 0.0,
                    Some(0.0) => gana == 0.0,
                    // El que hay que vender no gana nada con la nota: sólo lo fijo
                    Some(x) if s == &cuatro => (gana - x).abs() < 1e-9,
                    Some(x) => gana > x,
                    None => gana > 10.0,
                };
                assert!(pide, "{caso}");
            }
        }
    }

    /// El caso que debe fallar: con aversión en la regla se sigue repartiendo como antes, o uno que va a dar resultados ocupa el
    /// sitio de otro.
    #[tokio::test]
    async fn entre_semana_se_mira_a_todos_a_la_vez_si_lo_dice_la_regla() {
        let (tres, cuatro) = (nombre(3), nombre(4));
        // De la regla, ni la nota ni los minutos de señal cuentan ya
        let con = |aversion: u32| Ajustes {
            suelta: Some(0.05),
            ..con_regla(json!({"aversion": aversion, "nota": 100, "senal": 240}))
        };
        let (o, mirada, ahora, mut memoria, reglas) = al_minuto(&con(40)).await;
        let mut v = o.vivo.unwrap();
        let nada = Cuenta {
            patrimonio: 1_000.0,
            ..Default::default()
        };
        let mut decide = |v: &Vivo, m: &Mirada, t: u64, c: &Cuenta| {
            let q = v.pesos(m, t, c, &reglas, &mut memoria).unwrap();
            let hay: Mapa<f64> = (q.pesos.iter())
                .map(|(s, p)| (s.clone(), p.0 * 7_000.0))
                .collect();
            (hay, q)
        };
        let (hay, q) = decide(&v, &mirada, ahora, &nada);
        assert!(hay[&tres] > 50.0 && hay[&cuatro] < -50.0, "{hay:?}");
        assert_eq!(hay.values().filter(|x| **x != 0.0).count(), 2);
        assert!(q.gana.is_empty() && q.ya.is_empty() && q.coge.is_empty());
        // Con el doble de aversión, menos de los dos. Con lo de siempre no entra ninguno: la señal acaba de empezar
        v.manda.aversion = Some(80.0);
        let (menos, _) = decide(&v, &mirada, ahora, &nada);
        assert!(menos[&tres] < 0.7 * hay[&tres] && menos[&cuatro] > 0.7 * hay[&cuatro]);
        v.manda.aversion = None;
        let (antes, _) = decide(&v, &mirada, ahora, &nada);
        assert!(antes.values().all(|x| *x == 0.0), "{antes:?}");
        v.manda.aversion = Some(40.0);
        // El que hay que vender y se lleva comprado sale, sin esperar a la hora ni ponerse a la venta con ganancia
        let (sale, q) = decide(
            &v,
            &mirada,
            ahora,
            &con_uno(1_000.0, &cuatro, 300.0, &mirada),
        );
        assert!(sale[&cuatro] == 0.0 && q.gana.is_empty(), "{sale:?}");
        // El cuatro da resultados en un cuarto de hora
        let da = json!({ &cuatro: [[ahora + 15 * MINUTO_MS, ahora + HORA_MS]] });
        v.ajustes.resultados = Resultados::lee(da.to_string().as_bytes()).map(Arc::new);
        let (calla, _) = decide(&v, &mirada, ahora, &nada);
        assert!(calla[&cuatro] == 0.0 && calla[&tres] > 50.0, "{calla:?}");
        v.ajustes.resultados = None;
        // Todo cae un cinco por ciento de golpe con seiscientos dólares comprados: parte sale ya, cruzando
        let cae = |m: &Mapa<f64>| m.iter().map(|(s, x)| (s.clone(), 0.95 * x)).collect();
        let golpe = Mirada {
            precios: cae(&mirada.precios),
            indices: cae(&mirada.indices),
            ..Default::default()
        };
        let lleva = con_uno(1_000.0, &tres, 600.0, &golpe);
        let (queda, q) = decide(&v, &golpe, ahora + MINUTO_MS, &lleva);
        assert!(q.ya.contains(&tres) && queda[&tres] < 300.0, "{queda:?}");
    }

    /// El tres hay que comprarlo. El caso que debe fallar: que con más dinero se siga poniendo lo que dicen las opciones, o que se
    /// ponga entre todos más de lo que dicen.
    #[tokio::test]
    async fn cada_escalon_dice_cuanto_se_pone_y_a_cuanto_se_vende() {
        use strategy_core::bolsa_cerrada::QUITA;
        // Con mil dólares en la cuenta y llevando eso del tres, los que quiere y a cuántos puntos básicos los vende
        let quiere = async |regla: Value, hay: f64| {
            let (o, mirada, ahora, mut memoria, reglas) = al_minuto(&con_regla(regla)).await;
            let s = nombre(3);
            let c = con_uno(1_000.0, &s, hay, &mirada);
            memoria.desde = Mapa::from([(s.clone(), (true, ahora - MINUTO_MS))]);
            let v = o.vivo.as_ref().unwrap();
            let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
            let q = q.unwrap();
            let gana = q.gana.get(&s).map_or(0.0, |x| x * 1e4);
            (q.pesos[&s].0 * 7_000.0, gana)
        };
        let casi = |a: f64, b: f64| (a - b).abs() < 1e-6;
        // Lo que se pone va en lotes enteros, y nunca por encima del tope
        let en_lotes = |a: f64, b: f64| (a - b).abs() <= 0.02 * b;
        // Lo que se puede llevar su peor salto, y lo más que se pone en él. Lo que no se dice, lo de las opciones
        let siempre = quiere(json!({}), 0.0).await.0;
        assert!(siempre > 100.0 && siempre < 560.0, "{siempre}");
        for (regla, pone) in [
            (json!({"pierde": QUITA}), siempre),
            (json!({"pierde": QUITA / 2.0}), siempre / 2.0),
            (json!({"pierde": 0.5}), 560.0),
            (json!({"pierde": 0.5, "en_uno": 0.2}), 200.0),
            (json!({"pierde": 0.5, "en_uno": 1.2, "dolares": 700}), 700.0),
            (json!({"veces": 20}), siempre),
            // Uno solo se inclina: con menos entre todos no le queda sitio
            (json!({"veces": siempre / 300.0 - 0.1}), 0.0),
            (json!({"veces": siempre / 300.0 + 0.1}), siempre),
        ] {
            let hay = quiere(regla.clone(), 0.0).await.0;
            assert!(en_lotes(hay, pone), "{regla}: {hay} {pone}");
        }
        // Le falta un cuarenta por ciento
        for (completa, pone) in [(0.3, 1_000.0), (0.5, 600.0)] {
            let regla = json!({"pierde": 0.5, "en_uno": 1, "completa": completa});
            let hay = quiere(regla, 600.0).await.0;
            assert!(en_lotes(hay, pone), "{completa}: {hay}");
        }
        // Lo fijo, y tantas veces la nota
        let vende = async |veces: Value| {
            quiere(json!({"gana": 30, "por_nota": veces}), siempre)
                .await
                .1
        };
        let nota = (vende(json!(2)).await - 30.0) / 2.0;
        assert!(nota > 6.0 && casi(vende(json!(0)).await, 30.0), "{nota}");
        assert!(casi(vende(json!(5)).await, 30.0 + 5.0 * nota));
        assert!(casi(
            quiere(json!({"gana": 30}), siempre).await.1,
            30.0 + 2.0 * nota
        ));
    }

    #[tokio::test]
    async fn el_lado_reserva_el_resto_en_libro_hasta_la_baja() {
        // Dos órdenes sucesivas de 30 y 21. Sin velas cuentan una a una.
        for (lado, inclina, cabe) in [(1., 0.25, false), (1.1, 0.25, true), (8., 0.1, false)] {
            let ajustes = con_regla(json!({"lado":lado,"inclina":inclina}));
            let (mut o, _, t, _, mut reglas) = al_minuto(&ajustes).await;
            let mut m = motor_de_prueba();
            m.indice = 1;
            let c = Cuenta {
                patrimonio: 50.,
                ..Default::default()
            };
            {
                let mut comun = oido::abre(&m.comun);
                comun.tope = Some(14.);
                comun.fotos = vec![c.clone(); 2];
            }
            o.pesos.clear();
            m.decidir(Foto {
                ahora: t,
                cuenta: Some(&c),
                objetivo: Some(&o),
                reglas: &reglas,
                libros: &Mapa::new(),
                referencia: Some((dia_utc(t), 50.)),
                confiable: true,
            })
            .unwrap();
            let nombres = ["OTRAUSDT", "OTROUSDT"];
            let regla = reglas[&nombre(3)];
            for s in nombres {
                reglas.insert(s.into(), regla);
                o.pesos.insert(s.into(), (0., 100.));
            }
            let mut ronda = Ronda::nueva(&o, &c, &reglas, 7, 7.).unwrap();
            let mut comun = oido::abre(&m.comun);
            let mut pedido = |i: usize, q: f64| {
                let s = nombres[i];
                comun.marcas.insert(s.into(), (t, 100.));
                let mut p = Pedido::seguimiento(s, 7 + i as u64, false);
                p.metodo = Metodo::Post;
                p.consulta = "side=BUY&positionSide=LONG".into();
                p.esperado = Some((Lado::Compra, q));
                p.precio = Some(100.);
                comun.admite(&mut p, t, Some(&mut ronda), i, 100.).unwrap();
                p
            };
            let _primera = pedido(0, 0.30);
            let segunda = pedido(1, 0.21);
            // Quince ya comprados, quince todavía pendientes, no cuarenta y cinco.
            comun.fotos[1].posiciones.insert(nombres[0].into(), 0.15);
            assert_eq!(comun.respalda(&segunda, t), cabe);
            assert!(comun.respalda(&Pedido::cierre(nombres[0], 0.15, 9, None).unwrap(), t));
            comun.reservas.remove(nombres[0]);
            assert_eq!(comun.respalda(&segunda, t), inclina > 0.1);
        }
    }

    /// El caso que debe fallar: que lo vendido haga sitio a lo comprado, o que se suelte lo que ya había. Si todo salta a la vez, lo
    /// que gana se cierra enseguida a su precio y deja de tapar lo demás.
    #[tokio::test]
    async fn hacia_un_mismo_lado_no_se_lleva_mas_de_lo_que_diga_la_regla() {
        // Lo que se quiere del tres, a comprar, y lo que se queda del cinco y del ocho, que ya se llevan, en dólares de los que
        // se mueven como todos
        let quiere = async |lado: Value, cinco: f64, ocho: f64| {
            let regla = json!({"lado": lado, "aguanta": 120});
            let (o, mirada, ahora, mut memoria, reglas) = al_minuto(&con_regla(regla)).await;
            let v = o.vivo.as_ref().unwrap();
            let cerrada::Regla::Abierta(dia, _) = &v.regla else {
                panic!("cerrada");
            };
            let mueven = dia.con_todos();
            let cuanto = |i: usize| mueven[i].abs().max(0.2);
            let mut c = con_uno(1_000.0, &nombre(5), cinco / cuanto(5), &mirada);
            let otro = con_uno(1_000.0, &nombre(8), ocho / cuanto(8), &mirada);
            c.posiciones.extend(otro.posiciones);
            memoria.desde = Mapa::from([
                (nombre(5), (cinco > 0.0, ahora - MINUTO_MS)),
                (nombre(8), (ocho > 0.0, ahora - MINUTO_MS)),
            ]);
            let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
            let q = q.unwrap().pesos;
            [3, 5, 8].map(|i| q[&nombre(i)].0 * 7_000.0 * cuanto(i))
        };
        let mut aprieta = 0;
        for (lado, cinco, ocho) in [
            (1.0, 0.0, 0.0),
            (1.0, 800.0, 0.0),
            (1.5, 1_300.0, 0.0),
            (1.5, 800.0, 0.0),
            (1.0, 1_300.0, 0.0),
            (1.0, -800.0, 0.0),
            (1.0, 800.0, -700.0),
        ] {
            let sin_tope = quiere(Value::Null, cinco, ocho).await;
            let cabe = f64::max(1_000.0 * lado - f64::max(cinco, 0.0), 0.0);
            let q = quiere(json!(lado), cinco, ocho).await;
            // Un lote del tres son cuatro dólares
            let bien = (q[0] - sin_tope[0].min(cabe)).abs() < 8.0 && q[0] < cabe + 1e-6;
            let sigue = (q[1] - cinco).abs().max((q[2] - ocho).abs()) < 1e-6;
            assert!(bien && sigue, "{lado} {cinco} {ocho}: {q:?} {sin_tope:?}");
            aprieta += usize::from(sin_tope[0] > cabe + 100.0);
        }
        assert_eq!(aprieta, 4);
    }

    /// Hay que comprar el tres y el cinco, y se lleva uno que esta hora no tiene velas. El caso que debe fallar: que ése no quite
    /// sitio, porque no está en la lista, o que cada uno mire el tope sin contar al que acaba de entrar.
    #[tokio::test]
    async fn el_tope_de_un_lado_cuenta_tambien_al_que_no_tiene_velas_y_al_que_acaba_de_entrar() {
        // Lo que se compra entre los dos, en dólares de los que se mueven como todos
        let compra = async |lado: Value, lleva: f64, con_precio: bool| {
            let ajustes = Ajustes {
                en_uno: Some(1.0),
                pierde: 0.5,
                ..con_regla(json!({ "lado": lado }))
            };
            let (o, mut mirada, ahora, mut memoria, reglas) = si_saltan(3, &ajustes).await;
            let v = o.vivo.as_ref().unwrap();
            let cerrada::Regla::Abierta(dia, _) = &v.regla else {
                panic!("cerrada");
            };
            let mueven = dia.con_todos();
            let otro = "OTROUSDT".to_string();
            assert!(!v.nombres.contains(&otro));
            let mut c = Cuenta {
                patrimonio: 1_000.0,
                posiciones: Mapa::from([(otro.clone(), lleva / 100.0)]),
                palancas: Mapa::from([(otro.clone(), 5)]),
                ..Default::default()
            };
            if con_precio {
                mirada.precios.insert(otro, 100.0);
            } else {
                c.iniciales.insert(otro, lleva.abs() / 5.0);
            }
            let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
            let q = q.unwrap().pesos;
            let cuanto = |i: usize| q[&nombre(i)].0 * 7_000.0 * mueven[i].abs().max(0.2);
            cuanto(3) + cuanto(5)
        };
        let todo = compra(Value::Null, 0.0, true).await;
        assert!(todo > 1_400.0, "{todo}");
        let caben = todo - 300.0;
        for (lleva, con_precio, queda) in [
            (0.0, true, caben),
            (300.0, true, caben - 300.0),
            (300.0, false, caben - 300.0),
            (-300.0, true, caben),
            (caben, false, 0.0),
        ] {
            let hay = compra(json!(caben / 1_000.0), lleva, con_precio).await;
            // Un lote de cada uno: diez dólares entre los dos
            let bien = hay < queda + 1e-6 && hay > queda - 20.0;
            assert!(bien, "{lleva} {con_precio}: {hay} {queda}");
        }
    }

    /// El tres hay que comprarlo y el cuatro venderlo. El caso que debe fallar: que se entre con una nota que no llega, o en el
    /// primer minuto de una señal.
    #[tokio::test]
    async fn entre_semana_se_espera_a_que_la_senal_dure_y_sea_alta() {
        let quieren = async |regla: Value, minutos: &[u64]| {
            let (o, mirada, ahora, mut memoria, reglas) = al_minuto(&con_regla(regla)).await;
            let v = o.vivo.as_ref().unwrap();
            let c = Cuenta {
                patrimonio: 1_000.0,
                ..Default::default()
            };
            let mut salen = Vec::new();
            for m in minutos {
                // El mismo mercado, visto más tarde: sólo cambia lo que lleva la señal
                let ahora = ahora + m * MINUTO_MS;
                let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
                let q = q.unwrap();
                salen.push([3, 4].map(|i| q.pesos[&nombre(i)].0 * 7_000.0));
            }
            salen
        };
        let siempre = quieren(json!({}), &[0]).await[0];
        assert!(siempre[0] > 100.0 && siempre[1] < -100.0, "{siempre:?}");
        assert_eq!(quieren(json!({"nota": 23}), &[0]).await[0], siempre);
        assert_eq!(quieren(json!({"nota": 25}), &[0]).await[0], [0.0; 2]);
        let hay = quieren(json!({"senal": 8}), &[0, 7, 8]).await;
        let entra: Vec<_> = hay.iter().map(|x| *x == siempre).collect();
        assert_eq!(entra, [false, false, true]);
    }

    /// El caso que debe fallar: que un hueco largo o cambiar de lado no empiecen otra señal, o que una nota que no da para entrar
    /// no cuente como señal.
    #[tokio::test]
    async fn una_senal_lleva_lo_que_lleva_del_mismo_lado_y_sin_huecos_largos() {
        let (o, ..) = al_minuto(&con_regla(json!({"nota": 14, "senal": 8}))).await;
        let (v, mut m) = (o.vivo.as_ref().unwrap(), Mapa::new());
        for (minuto, nota, entra) in [
            (0, 7.0, false),
            (7, 20.0, false),
            (8, 20.0, true),
            (9, 14.0, false),
            (19, 20.0, true),
            (30, 20.0, false),
            (38, 20.0, true),
            (39, -20.0, false),
            (46, -20.0, false),
            (47, -20.0, true),
            // Por debajo de seis no hay señal, pero diez minutos sin ella no la acaban
            (50, -5.0, false),
            (57, -20.0, true),
        ] {
            let hay = v.madura(
                "C03USDT",
                Nota::Puntos(nota),
                T + minuto * MINUTO_MS,
                &mut m,
            );
            assert_eq!(hay, entra, "{minuto} {nota}");
        }
        assert!(!v.madura("C03USDT", Nota::NoSeSabe, T + 58 * MINUTO_MS, &mut m));
        assert!(!v.madura(
            "C04USDT",
            Nota::Sitio(20.0, 1.0),
            T + 58 * MINUTO_MS,
            &mut m
        ));
    }

    #[tokio::test]
    async fn no_se_repone_con_el_capital_anterior_a_la_caducidad() {
        let mut ajustes = con_regla(json!({}));
        let datos = json!({"caduca": T + 5_000, "reglas": [{}]});
        ajustes.repartidor = Repartidor::lee(datos.to_string().as_bytes()).map(Arc::new);
        let (o, ..) = al_minuto(&ajustes).await;
        assert!(o.abre(T + 4_999));
        assert!(!o.abre(T + 5_000));
        assert!(!o.abre(T + 5_001));
    }

    /// El lunes a las 02:00 UTC faltan once horas y media para que abra Nueva York. El caso que debe fallar: que se siga entrando
    /// cuando ya está cerca o acaba de abrir, que con cero minutos la última media hora siga cerrada, o que con la regla de siempre
    /// se entre antes de que cierre.
    #[tokio::test]
    async fn entre_semana_no_se_entra_cuando_nueva_york_esta_cerca() {
        for (regla, minuto, entra) in [
            (json!({"antes": 570}), 118, true),
            (json!({"antes": 570}), 120, false),
            (json!({"antes": 30}), 659, true),
            (json!({"antes": 30}), 660, false),
            (json!({"antes": 30}), 1_079, false),
            (json!({"antes": 30}), 1_080, true),
            (json!({"antes": 0}), 689, true),
            (json!({"antes": 0}), 690, false),
            (json!({"aversion": 25, "tras": 60}), 749, false),
            (json!({"aversion": 25, "tras": 60}), 750, true),
            (json!({"aversion": 25}), 659, true),
            (json!({"aversion": 25}), 809, false),
            (json!({"aversion": 25}), 810, true),
            (json!({"aversion": 25, "tras": 390}), 1_079, false),
        ] {
            let (o, ..) = al_minuto(&con_regla(regla.clone())).await;
            let v = o.vivo.as_ref().unwrap();
            let entra_ya = !v.por_abrir(T + minuto * MINUTO_MS);
            assert_eq!(entra_ya, entra, "{regla} {minuto}");
            let antes = regla["antes"].as_u64().unwrap_or(30);
            let reparto = v.reparto(1_000.0, Some(&v.manda)).unwrap();
            assert_eq!((reparto.antes, reparto.con_ella), (antes.min(30), None));
        }
        // Y con ella abierta, de once a tres, si la regla lo pide
        let (o, ..) = al_minuto(&con_regla(json!({ "con_ella": 20 }))).await;
        let v = o.vivo.as_ref().unwrap();
        for (minuto, entra) in [
            (690, false),
            (779, false),
            (780, true),
            (1_019, true),
            (1_020, false),
        ] {
            assert_eq!(!v.por_abrir(T + minuto * MINUTO_MS), entra, "{minuto}");
        }
        let reparto = v.reparto(1_000.0, Some(&v.manda)).unwrap();
        assert_eq!(reparto.con_ella, Some(20.0));
    }

    /// Con sitio para un contrato y uno que se lleva. El caso que debe fallar: que el que se aguanta sin orden puesta le quite el
    /// sitio al que quiere entrar.
    #[tokio::test]
    async fn entre_semana_lo_que_no_esta_a_la_venta_no_quita_sitio() {
        for (gana, entra) in [(40, false), (0, true)] {
            let ajustes = Ajustes {
                contratos: Some(1),
                ..con_regla(json!({ "gana": gana }))
            };
            let (o, mirada, ahora, mut memoria, reglas) = al_minuto(&ajustes).await;
            let c = con_uno(1_000.0, &nombre(3), 550.0, &mirada);
            let v = o.vivo.as_ref().unwrap();
            let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
            let hay = q.unwrap().pesos[&nombre(4)].0;
            assert_eq!(hay < 0.0, entra, "{gana} {hay}");
        }
    }

    /// Con 400 dólares para cada uno y de 60 en 60. El caso que debe fallar: que se pidan de una vez los 400, que lo que se
    /// suelta no vaya como dice la regla, o que una parte parezca demasiado poco para una orden.
    #[tokio::test]
    async fn entre_semana_se_entra_y_se_suelta_por_partes() {
        let sesenta = json!([0, 60, 60]);
        for (regla, pasos, suelta) in [
            (json!({"dolares": 400}), vec![400.0], vec![0.0]),
            (
                json!({"dolares": 400, "parte": sesenta}),
                vec![60.0, 120.0, 180.0, 240.0, 300.0],
                vec![0.0],
            ),
            (
                json!({"dolares": 400, "parte": [0.05, 60, 1_500], "suelta": 1}),
                vec![327.5],
                vec![0.0],
            ),
            (
                json!({"parte": sesenta, "suelta": 2}),
                vec![60.0, 120.0],
                vec![-180.0, 0.0],
            ),
        ] {
            let ajustes = Ajustes {
                veces: 14.0,
                en_uno: Some(1.12),
                ..con_regla(regla.clone())
            };
            let (o, mirada, ahora, mut memoria, reglas) = al_minuto(&ajustes).await;
            // Lo que se quiere del tres llevando esos dólares, y si hace falta una orden para llegar
            let mut quiere = |lleva: f64| {
                let c = con_uno(6_550.0, "C03USDT", lleva, &mirada);
                let v = o.vivo.as_ref().unwrap();
                let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
                let toca = q.unwrap().pesos["C03USDT"].0 * 14.0 * 6_550.0;
                let orden = cerrada::minima(14.0 * 6_550.0, v.orden(6_550.0));
                let (f, precio) = (reglas["C03USDT"].limite, mirada.precios["C03USDT"]);
                let va = cerrada::meta(f, lleva / precio, toca, precio, true, orden) * precio;
                (toca, (va - lleva).abs() > 1.0)
            };
            for (mut lleva, pasos) in [(0.0, pasos), (-300.0, suelta)] {
                // Llevándolo del revés primero se vacía: hasta entonces no se pide nada del otro lado
                for paso in pasos {
                    let (toca, pide) = quiere(lleva);
                    assert!((toca - paso).abs() < 1.0 && pide, "{regla} {lleva} {toca}");
                    lleva = toca;
                }
            }
        }
    }

    /// El caso que debe fallar: un trozo que no llega a la orden más pequeña, o que es un solo lote, no se manda nunca, y lo que ya
    /// no se quiere se queda dentro.
    #[tokio::test]
    async fn entre_semana_un_trozo_siempre_da_para_una_orden() {
        let ajustes = Ajustes {
            veces: 14.0,
            en_uno: Some(1.12),
            ..con_regla(json!({"parte": [0, 60, 60], "suelta": 0.2}))
        };
        // Cada contrato vale unos 400 dólares: un trozo de 12 son tres lotes de los pequeños, y de los grandes, dos es lo menos
        for (lote, lotes) in [(0.01, 3.0), (0.25, 2.0)] {
            let (o, mirada, ahora, mut memoria, mut reglas) = al_minuto(&ajustes).await;
            let (s, v) = (nombre(3), o.vivo.as_ref().unwrap());
            let precio = mirada.precios[&s];
            let f = Filtro::new(0.01, lote, 5.0);
            reglas.get_mut(&s).unwrap().limite = f;
            // Vendidos, y hay que comprar. Todo, en contratos
            let mut lleva = -3.0;
            let mut veces = 0;
            while lleva < 0.0 {
                let c = con_uno(1_000.0, &s, lleva * precio, &mirada);
                let q = v.pesos(&mirada, ahora, &c, &reglas, &mut memoria);
                let toca = q.unwrap().pesos[&s].0 * 14_000.0;
                let orden = cerrada::minima(14_000.0, v.orden(1_000.0));
                let va = cerrada::meta(f, lleva, toca, precio, true, orden);
                assert!(va > lleva, "{lote}: se queda en {lleva}");
                let van = (va - lleva) / lote;
                assert!(va > -1e-9 || (van - lotes).abs() < 1e-6, "{lote}: {van}");
                (lleva, veces) = (va, veces + 1);
            }
            assert!(veces > 4, "{lote}: {veces}");
        }
    }

    /// El caso que debe fallar: que se coja sin esperar lo que no promete bastante, lo que ya no hace falta o lo que la regla no
    /// pide, o que un minuto sin precios se siga cogiendo lo de antes.
    #[tokio::test]
    async fn entre_semana_lo_que_mas_promete_no_espera() {
        let con = |cruza: Value| Ajustes {
            veces: 14.0,
            en_uno: Some(1.12),
            semana: Some(sabe_del_sitio()),
            ..con_regla(json!({"dolares": 400, "cruza": cruza}))
        };
        for (cruza, cogen) in [
            (json!([15, 150]), true),
            (json!([200, 150]), false),
            (Value::Null, false),
        ] {
            let (mut o, mut mirada, ahora, mut memoria, reglas) = al_minuto(&con(cruza)).await;
            let c = Cuenta {
                patrimonio: 6_550.0,
                ..Default::default()
            };
            o.al_minuto(&mirada, ahora, &c, &reglas, &mut memoria);
            let entran: BTreeSet<_> = (o.pesos.iter())
                .filter(|(_, p)| p.0 != 0.0)
                .map(|(s, _)| s.clone())
                .collect();
            assert!(entran.contains("C03USDT"));
            let coge: BTreeSet<_> = o.coge.keys().cloned().collect();
            assert_eq!(coge, if cogen { entran } else { BTreeSet::new() });
            // Se negocian veinticuatro millones al día
            let bien = |x: &(f64, f64)| x.0 == 300.0 && x.1 >= 0.0;
            assert!(o.coge.values().all(bien), "{:?}", o.coge);
            // El tres ya lleva todo lo suyo
            let lleno = con_uno(6_550.0, "C03USDT", 400.0, &mirada);
            o.al_minuto(&mirada, ahora, &lleno, &reglas, &mut memoria);
            assert!(!o.coge.contains_key("C03USDT") && o.coge.is_empty() != cogen);
            mirada.precios.clear();
            o.al_minuto(&mirada, ahora, &c, &reglas, &mut memoria);
            assert!(o.coge.is_empty() && !o.pesos.is_empty());
        }
    }

    /// El caso que debe fallar: que con seis mil dólares se siga con la regla de los cincuenta, o que si el dinero cambia de
    /// escalón a mitad de la hora no se note hasta la siguiente.
    #[tokio::test]
    async fn entre_semana_manda_la_regla_del_dinero_que_hay() {
        let r = json!({"quita": [nombre(4)], "reglas": [{"dolares": 100}, {"desde": 700, "dolares": 300}]});
        let r = Arc::new(Repartidor::lee(r.to_string().as_bytes()).unwrap());
        let reglas = cerrada::catalogo(&info()).unwrap();
        for (antes, patrimonio, mayor) in [
            (600.0, 600.0, 100.0),
            (600.0, 6_550.0, 300.0),
            (6_550.0, 600.0, 100.0),
        ] {
            let config = Configuracion {
                tamano: 14.0,
                en_uno: Some(1.12),
                pierde_bolsa: Some(0.18),
                semana: Some(&sabe()),
                repartidor: Some(&r),
                ..Default::default()
            };
            let (b, mut memoria) = (Feria::nueva(T + 300), Memoria::default());
            let con = |patrimonio| Cuenta {
                patrimonio,
                ..Default::default()
            };
            let (hora, c) = (con(antes), con(patrimonio));
            let ajustes = ajustes(&config).unwrap();
            let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &hora, &mut memoria).await;
            let mut o = o.unwrap();
            b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
            b.pasa(1);
            let mut mirada = Mirada::pide(&b, true).await.unwrap();
            let orden = |o: &Objetivo| o.vivo.as_ref().unwrap().orden(patrimonio).unwrap();
            // Sin precios se quedan los pesos de antes, y con ellos su regla
            let precios = std::mem::take(&mut mirada.precios);
            let (pesos, era) = (o.pesos.clone(), orden(&o));
            o.al_minuto(&mirada, b.ahora(), &c, &reglas, &mut memoria);
            assert_eq!((&o.pesos, orden(&o)), (&pesos, era));
            mirada.precios = precios;
            o.al_minuto(&mirada, b.ahora(), &c, &reglas, &mut memoria);
            let hay = (o.pesos.values()).fold(0f64, |m, p| m.max(p.0.abs())) * 14.0 * patrimonio;
            assert!((hay - mayor).abs() < 1e-6, "{antes} {patrimonio} {hay}");
            // La orden más pequeña que se admite también es la de la regla de ahora
            assert_eq!(orden(&o), mayor);
            assert_eq!(o.pesos[&nombre(4)].0, 0.0);
        }
        // Si no se puede calcular con 780, con 740 sigue la de los 690: la otra no manda hasta los 770
        let (b, mut memoria) = (Feria::nueva(T + 300), Memoria::default());
        let config = Configuracion {
            tamano: 14.0,
            en_uno: Some(1.12),
            pierde_bolsa: Some(0.18),
            semana: Some(&sabe()),
            repartidor: Some(&r),
            ..Default::default()
        };
        let ajustes = ajustes(&config).unwrap();
        for (patrimonio, callada, orden) in [
            (690.0, false, Some(100.0)),
            (780.0, true, None),
            (740.0, false, Some(100.0)),
            (780.0, false, Some(300.0)),
            (740.0, false, Some(300.0)),
        ] {
            b.callada.store(callada, Ordering::Relaxed);
            let c = Cuenta {
                patrimonio,
                ..Default::default()
            };
            let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &c, &mut memoria).await;
            let o = o.ok().map(|o| o.vivo.unwrap().orden(patrimonio).unwrap());
            assert_eq!(o, orden, "{patrimonio}");
        }
    }

    /// El caso que debe fallar: que las órdenes de cien dólares no cuenten como órdenes en una cuenta grande, y las tengan más
    /// contratos de los que deja Binance. Lo vio la lectura del paquete 58.
    #[tokio::test]
    async fn con_tope_en_dolares_tampoco_tienen_orden_mas_contratos_de_los_dichos() {
        let b = Feria {
            cuantos: 14,
            ..Feria::nueva(T + 300)
        };
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (cuenta, mut memoria) = (de_sobra(), Memoria::default());
        let ajustes = Ajustes {
            veces: 14.0,
            en_uno: Some(1.12),
            pierde: 0.18,
            dolares: Some(100.0),
            contratos: Some(10),
            ..con_semana()
        };
        let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &cuenta, &mut memoria).await;
        let mut o = o.unwrap();
        b.salta.store(T + MINUTO_MS, Ordering::Relaxed);
        b.pasa(1);
        let mirada = Mirada::pide(&b, true).await.unwrap();
        o.al_minuto(&mirada, b.ahora(), &cuenta, &reglas, &mut memoria);
        assert_eq!(puestos(&o).len(), 10);
    }

    #[tokio::test]
    async fn la_noticia_del_segundo_uno_sigue_vetando_en_el_dos() {
        veta_en_el_dos(sabe()).await;
        // Y también al que tiene un sitio que vale
        veta_en_el_dos(sabe_del_sitio()).await;
    }

    async fn veta_en_el_dos(semana: Arc<regla::Aprendido>) {
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let mut memoria = Memoria::default();
        let c = Cuenta {
            patrimonio: 50.0,
            ..Default::default()
        };
        let ajustes = Ajustes {
            veces: 14.0,
            en_uno: Some(1.12),
            pierde: 0.18,
            cada_semana: 1_000,
            semana: Some(semana),
            ..con_semana()
        };
        let mut o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &c, &mut memoria)
            .await
            .unwrap();
        b.salta.store(T + 2_000, Ordering::Relaxed);
        let s = nombre(3);
        for ms in [1_300, 2_300] {
            b.ahora.store(T + ms, Ordering::Relaxed);
            let mut mirada = Mirada::pide(&b, true).await.unwrap();
            if ms == 1_300 {
                // Supera siete desviaciones y vuelve antes del minuto en punto.
                let p = mirada.precios[&s] * 1.10;
                mirada.precios.insert(s.clone(), p);
                mirada.libros.insert(s.clone(), (p * 0.9999, p * 1.0001));
            }
            o.al_minuto(&mirada, b.ahora(), &c, &reglas, &mut memoria);
            assert!(!o.toca(b.ahora()), "el cálculo debe terminar");
            assert_eq!(o.pesos[&s].0, 0.0, "se abrió en el milisegundo {ms}");
        }
        assert!(o.pesos[&nombre(4)].0 < 0.0, "sin noticia sí puede entrar");
    }

    /// Decidiendo cada cuarto de minuto, el último minuto acaba ahora y el de antes, hace sesenta segundos. De cuando no se
    /// miraba se sabe lo del minuto en punto. El caso que debe fallar: dar por bueno lo de hace una hora en un rato saltado.
    #[tokio::test]
    async fn varias_veces_por_minuto_los_minutos_se_cuentan_desde_ahora() {
        let b = Feria::nueva(T + 300);
        let uno = nombre(1);
        let mut m = Minutero::default();
        m.a_ritmo(15_000);
        m.completa(&b, &[uno.as_str()], || true).await.unwrap();
        let mira = |m: &mut Minutero, segundos: u64| {
            let t = T + segundos * 1_000;
            let solo = |x| Mapa::from([(nombre(1), x)]);
            m.apunta(t + 300, &solo(precio(1, t)), &solo(2.0 * precio(1, t)));
        };
        let ve = |m: &Minutero, son: &[(i64, f64)]| {
            let ve = m.cerca(&uno, 3.0).unwrap();
            assert_eq!(ve.hueco, 3.0);
            for ((p, i), (hace, veces)) in ve.precio.iter().zip(&ve.indice).rev().zip(son) {
                let vale = precio(1, T.saturating_add_signed(hace * 1_000)).ln();
                let bien = (p - vale).abs() < 1e-9 && (i - vale - veces.ln()).abs() < 1e-9;
                assert!(bien, "{hace}: {p} {i} {vale}");
            }
        };
        (0..=5).for_each(|cuarto| mira(&mut m, cuarto * 15));
        ve(&m, &[(75, 2.0), (15, 2.0), (-60, 1.0), (-120, 1.0)]);
        // Se salta uno: vale el de antes. Se salta más de un minuto: el que se pidió, y si no lo hay, no se sabe
        mira(&mut m, 105);
        mira(&mut m, 150);
        ve(&m, &[(150, 2.0), (75, 2.0), (30, 2.0), (-60, 1.0)]);
        mira(&mut m, 390);
        let ve = m.cerca(&uno, 3.0).unwrap();
        assert!(ve.precio[59].is_finite() && ve.precio[56..59].iter().all(|x| x.is_nan()));
        // Un minuto justo sin mirar ya es de más: en ese no hubo nadie, y no se pone lo del anterior
        mira(&mut m, 405);
        mira(&mut m, 480);
        let ve = m.cerca(&uno, 3.0).unwrap();
        assert!(ve.precio[59].is_finite() && ve.precio[58].is_nan() && ve.precio[57].is_finite());
        // Lo que se guardó con un ritmo no sirve para otro
        m.a_ritmo(15_000);
        assert!(!m.filas.is_empty());
        m.a_ritmo(MINUTO_MS);
        assert!(m.filas.is_empty());
    }

    /// El caso que debe fallar: que al cabo de una hora mirando se dé por bueno el precio de una acción que no existe.
    #[tokio::test]
    async fn sin_los_minutos_de_su_accion_no_se_sabe_nunca() {
        let mut b = Feria::nueva(T + 300);
        b.roto = Some(1);
        let (uno, dos) = (nombre(1), nombre(2));
        let nombres = [uno.as_str(), dos.as_str()];
        let mut m = Minutero::default();
        m.completa(&b, &nombres, || true).await.unwrap();
        for minuto in 0..=90 {
            let t = T + minuto * MINUTO_MS;
            let de = |i| (nombre(i), precio(i, t));
            let vale = Mapa::from([de(1), de(2)]);
            m.apunta(t + 300, &vale, &vale);
            // Lo que se mueve el contrato sí se sabe, y sirve para mirar a los demás
            let [uno, dos] = [&uno, &dos].map(|s| m.cerca(s, 3.0).unwrap());
            assert!(uno.precio[59].is_finite() && dos.precio[59].is_finite());
            assert!(uno.indice.iter().all(|x| x.is_nan()), "{minuto}");
            assert!(dos.indice[59].is_finite(), "{minuto}");
        }
        // Si era un fallo de un momento, con los minutos vuelve a saberse
        b.roto = None;
        b.pasa(90);
        m.completa(&b, &nombres, || true).await.unwrap();
        assert!(m.cerca(&uno, 3.0).unwrap().indice[59].is_finite());
    }

    #[tokio::test]
    async fn sin_lo_aprendido_entre_semana_no_se_lleva_nada() {
        let b = Feria::nueva(T + 300);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (cuenta, mut memoria) = (de_sobra(), Memoria::default());
        let nada = Ajustes::default();
        let o = calcular(&b, &reglas, T - HORA_MS, &nada, &cuenta, &mut memoria).await;
        let o = o.unwrap();
        assert!(o.pesos.is_empty() && o.vivo.is_none() && o.bolsa && b.han_pedido().is_empty());
    }

    #[tokio::test]
    async fn los_minutos_se_preparan_una_hora_antes_de_que_vuelva_la_bolsa() {
        // El domingo la bolsa vuelve a las 00:00 UTC
        let vuelve = T - 2 * HORA_MS;
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (nada, ajustes) = (de_sobra(), con_semana());
        let mut memoria = Memoria::default();
        let b = Feria::nueva(vuelve - 2 * HORA_MS + 300);
        for (antes, abierta, piden) in [(2, false, 0), (1, false, TODOS * 6), (0, true, TODOS * 2)]
        {
            let empieza = vuelve - antes * HORA_MS;
            b.ahora.store(empieza + 300, Ordering::Relaxed);
            let o = calcular(
                &b,
                &reglas,
                empieza - HORA_MS,
                &ajustes,
                &nada,
                &mut memoria,
            )
            .await;
            let o = o.unwrap();
            assert_eq!(o.vivo.as_ref().unwrap().abierta(), abierta, "{antes}");
            // El oro abre dos horas antes, y entre semana cuenta como los demás
            assert_eq!(o.pesos.contains_key("C07USDT"), antes == 0, "{antes}");
            assert_eq!(b.han_pedido().len(), piden, "{antes}");
        }
    }

    #[tokio::test]
    async fn uno_sin_minutos_no_para_a_los_demas_y_a_medianoche_se_olvida_la_vispera() {
        let mut b = Feria::nueva(T + 300);
        b.roto = Some(9);
        b.salta.store(T - 2 * MINUTO_MS, Ordering::Relaxed);
        let reglas = cerrada::catalogo(&info()).unwrap();
        let (nada, ajustes) = (de_sobra(), con_semana());
        let mut memoria = Memoria::default();
        let o = calcular(&b, &reglas, T - HORA_MS, &ajustes, &nada, &mut memoria).await;
        let o = o.unwrap();
        assert_eq!(puestos(&o), [("C03USDT", 0.05), ("C04USDT", -0.05)]);
        // 22 horas después es martes: quedan el lunes entero y lo de hoy
        let mut m = Minutero::default();
        let nombres = [nombre(1)];
        let suyo = [nombres[0].as_str()];
        m.completa(&b, &suyo, || true).await.unwrap();
        let largo = |m: &Minutero| (m.filas[&nombres[0]].minutos.each_ref()).map(Vec::len);
        assert_eq!(largo(&m), [1560, 1560]);
        b.pasa(22 * 60);
        m.completa(&b, &suyo, || true).await.unwrap();
        assert_eq!(largo(&m), [1440, 1440]);
        let [precio_1, _] = &m.filas[&nombres[0]].minutos;
        let espera = |k: u64| precio(1, T - 2 * HORA_MS + (k + 1) * MINUTO_MS).ln();
        for k in [0, 700, 1439] {
            assert!((precio_1[k as usize] - espera(k)).abs() < 1e-9, "{k}");
        }
        assert!(
            m.completa(&b, &suyo, || false).await.is_err(),
            "corte vencido"
        );
    }
}
