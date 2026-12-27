//! De lunes a viernes: lo que vale cada contrato y lo que vale su acción, minuto a minuto, que es lo que mira
//! [`strategy_core::bolsa_abierta`]. Las velas de un minuto se piden al arrancar y donde haya quedado un hueco; el resto del
//! tiempo, cada vez que se decide se apunta lo que valen todos, que llega en una pregunta por lista. Si se decide varias veces
//! por minuto, los minutos de la última hora se cuentan hacia atrás desde ese momento, y no desde el minuto en punto; los de
//! antes se resumen una vez por minuto, y así decidir otra vez cuesta dos milésimas y no cuarenta.
use super::oido::Canal;
use super::*;
use futures_util::future::{join_all, try_join};
use strategy_core::bolsa_abierta::{self as regla, Cerca, Nota, Viejos, CERCA};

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

pub(super) struct Minutero {
    desde: u64,
    /// Cuántas veces por minuto se decide, y se apunta.
    veces: usize,
    /// Los ratos que habían pasado desde el principio de los tiempos la última vez que se apuntó.
    van: usize,
    filas: Mapa<Fila>,
    /// Lo de hace más de una hora, y en qué minuto se resumió.
    viejos: Option<(u64, Viejos)>,
    /// Cuándo se vio por última vez que un contrato se había movido como si hubiera una noticia.
    noticias: Mapa<u64>,
}

impl Default for Minutero {
    fn default() -> Self {
        Self {
            desde: 0,
            veces: 1,
            van: 0,
            filas: Mapa::new(),
            viejos: None,
            noticias: Mapa::new(),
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

impl Minutero {
    /// Cada cuánto se va a decidir. Si cambia, se empieza de nuevo.
    pub(super) fn a_ritmo(&mut self, cada: u64) {
        let veces = (MINUTO_MS / cada) as usize;
        if veces != self.veces {
            *self = Self {
                veces,
                ..Default::default()
            };
        }
    }

    /// Tira lo de antes de la víspera.
    fn al_dia(&mut self, ahora: u64) {
        let desde = (ahora / MS_POR_DIA_UTC).saturating_sub(1) * MS_POR_DIA_UTC;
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
    fn apunta(&mut self, ahora: u64, precios: &Mapa<f64>, indices: &Mapa<f64>) {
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
                            continue;
                        }
                    };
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
    fn recuerda(&mut self, nombres: &[String], notas: Vec<Nota>, ahora: u64) -> Vec<Nota> {
        let hace = |t: u64| (ahora.saturating_sub(t) / MINUTO_MS) as usize;
        self.noticias.retain(|_, t| hace(*t) < regla::CALLA);
        let una = |(s, nota): (&String, Nota)| match nota {
            Nota::Noticia(_, minutos) => {
                let t = ahora.saturating_sub(minutos as u64 * MINUTO_MS);
                let visto = self.noticias.entry(s.clone()).or_default();
                *visto = t.max(*visto);
                nota
            }
            Nota::Puntos(x) | Nota::Sitio(x, _) => match self.noticias.get(s) {
                Some(t) => Nota::Noticia(x, hace(*t)),
                None => nota,
            },
            _ => nota,
        };
        nombres.iter().zip(notas).map(una).collect()
    }

    /// Resume lo de hace más de una hora, si ha acabado otro minuto o si hay otro `dia`.
    fn resume(&mut self, dia: &regla::Dia, nombres: &[String], ahora: u64) {
        let minuto = ahora / MINUTO_MS;
        if (self.viejos.as_ref()).is_some_and(|(de, _)| *de == minuto) {
            return;
        }
        let hasta = regla::minutos(ahora) - CERCA;
        let suyos = |i: usize| {
            let [precio, indice] = &self.filas.get(&nombres[i])?.minutos;
            Some([precio.get(..hasta)?, indice.get(..hasta)?])
        };
        self.viejos = dia.viejos(suyos).map(|v| (minuto, v));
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
        Some(Cerca {
            precio: precio?,
            indice: indice?,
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
        let solo_si = |dato| async move {
            match abierta {
                true => b.datos(dato).await,
                false => Ok(Value::Array(Vec::new())),
            }
        };
        let (precios, indices, libros) = tokio::try_join!(
            b.datos(Dato::Precios),
            solo_si(Dato::Indices),
            solo_si(Dato::LibrosReales)
        )?;
        let vale = |v: &Value| numero(v).ok().filter(|x| *x > 0.0);
        let m = Self {
            precios: por_nombre(&precios, |v| vale(&v["price"]))?,
            indices: por_nombre(&indices, |v| vale(&v["indexPrice"]))?,
            libros: por_nombre(&libros, |v| {
                Some((vale(&v["bidPrice"])?, vale(&v["askPrice"])?))
            })?,
        };
        canal.inspect(|c| c.rellena(&m));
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

/// La nota de cada uno, en el orden de `nombres`.
pub(super) fn notas(
    dia: &regla::Dia,
    sabe: &regla::Aprendido,
    nombres: &[String],
    mirada: &Mirada,
    ahora: u64,
    minutero: &mut Minutero,
) -> Resultado<Vec<Nota>> {
    if mirada.indices.is_empty() {
        return Err("no se sabe lo que valen las acciones".into());
    }
    minutero.apunta(ahora, &mirada.precios, &mirada.indices);
    minutero.resume(dia, nombres, ahora);
    let (_, viejos) = minutero.viejos.as_ref().ok_or("faltan minutos")?;
    let cerca = |i: usize| {
        let s = &nombres[i];
        let hueco = match mirada.libros.get(s) {
            Some((compra, venta)) if venta > compra => (venta - compra) / (venta + compra) * 1e4,
            _ => f64::NAN,
        };
        minutero.cerca(s, hueco)
    };
    let notas = (dia.notas(viejos, cerca, ahora, sabe)).ok_or("contratos insuficientes")?;
    Ok(minutero.recuerda(nombres, notas, ahora))
}

#[cfg(test)]
mod pruebas {
    use super::cerrada::{calcular, Ajustes, Memoria};
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Lunes 14 de septiembre de 2026, 02:00 UTC: las diez de la noche del domingo en Nueva York.
    const T: u64 = 1_789_351_200_000;
    const TODOS: usize = 20;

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
                        .map(|x| json!([x, 0, 0, 0, vale((x + MINUTO_MS).min(t))]))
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
                b.extend(valor.to_le_bytes());
                hijos.iter().for_each(|h| b.extend(h.to_le_bytes()));
            }
        }
        b
    }

    fn sabe() -> Arc<regla::Aprendido> {
        Arc::new(regla::Aprendido::lee(&escrito()).unwrap())
    }

    /// Lo mismo, y todos los sitios valen algo.
    fn sabe_del_sitio() -> Arc<regla::Aprendido> {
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

    /// La feria con el reloj de la prueba, para el motor entero. Apunta cuándo se piden los índices, y cuándo sale cada orden y
    /// de cuántos dólares.
    struct EnMarcha {
        feria: Feria,
        empieza: tokio::time::Instant,
        indices: Mutex<Vec<u64>>,
        puestas: Mutex<Vec<(String, u64, f64)>>,
    }

    impl Bolsa for EnMarcha {
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            self.feria.tramos().await
        }
        fn ahora(&self) -> u64 {
            T + 20_000 + self.empieza.elapsed().as_millis() as u64
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            self.feria.ahora.store(self.ahora(), Ordering::Relaxed);
            match dato {
                Dato::Hora => return Ok(Value::Null),
                Dato::Indices => self.indices.lock().unwrap().push(self.ahora()),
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
                (self.puestas.lock().unwrap()).push((p.simbolo.clone(), self.ahora(), dolares));
            }
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: p.metodo != Metodo::Delete,
            })
        }
    }

    /// El motor entero, ocho minutos de un lunes de madrugada. El caso que debe fallar: que entre semana los precios lleguen sin
    /// el índice, y sólo se decida una vez por hora. Lo vio la revisión del paquete 50. Y el otro: que con cien mil dólares y
    /// cien como mucho en cada uno no salga ninguna orden, por ser pequeñas para esa cuenta. Lo vio el simulador.
    #[tokio::test(start_paused = true)]
    async fn el_motor_mira_el_indice_cada_minuto_y_compra_en_el_que_toca() {
        let con_tope = Ajustes {
            veces: 14.0,
            en_uno: Some(1.12),
            pierde: 0.18,
            dolares: Some(100.0),
            ..con_semana()
        };
        for ajustes in [con_semana(), con_tope] {
            let (tamano, tope) = (ajustes.veces, ajustes.dolares);
            let b = Arc::new(EnMarcha {
                feria: Feria::nueva(T),
                empieza: tokio::time::Instant::now(),
                indices: Mutex::default(),
                puestas: Mutex::default(),
            });
            b.feria.salta.store(T + 4 * MINUTO_MS, Ordering::Relaxed);
            let carpeta =
                std::env::temp_dir().join(format!("abierta_en_marcha_{}", std::process::id()));
            std::fs::create_dir_all(&carpeta).unwrap();
            let config = Configuracion {
                activa: true,
                estado: &carpeta.join("estado.json"),
                alto: &carpeta.join("ALTO"),
                hasta: Some(T + 8 * MINUTO_MS),
                referencia: Some((dia_utc(T), 1e5)),
                tamano,
                ..Default::default()
            };
            let registro = Registro::leer(config.estado, "prueba".into()).unwrap();
            let fin = vigilar(Arc::clone(&b), Receta::Bolsa(ajustes), registro, config).await;
            std::fs::remove_dir_all(&carpeta).unwrap();
            fin.unwrap();
            let minutos: BTreeSet<_> = (b.indices.lock().unwrap().iter())
                .map(|t| (t - T) / MINUTO_MS)
                .collect();
            assert!((1..8).all(|m| minutos.contains(&m)), "{minutos:?}");
            let puestas = b.puestas.lock().unwrap();
            for s in ["C03USDT", "C04USDT"] {
                let (_, t, dolares) = puestas.iter().find(|(x, ..)| x == s).expect(s);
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
