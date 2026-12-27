//! De lunes a viernes: lo que vale cada contrato y lo que vale su acción, minuto a minuto, que es lo que mira
//! [`strategy_core::bolsa_abierta`]. Las velas de un minuto se piden al arrancar y donde haya quedado un hueco; el resto del
//! tiempo, cada vez que se decide se apunta lo que valen todos, que llega en una pregunta por lista. Si se decide varias veces
//! por minuto, los minutos se cuentan hacia atrás desde ese momento, y no desde el minuto en punto.
use super::*;
use futures_util::future::{join_all, try_join};
use strategy_core::bolsa_abierta::{self as regla, Minutos};

/// Velas de un minuto que se piden de una vez. Con una más, Binance cobra el doble.
const DE_UNA: usize = 1_000;
/// Cuántos minutos seguidos pueden faltar sin volver a pedirlos: con el último que se supo basta.
const HUECO: usize = 3;

/// Lo que valían el contrato y su índice al acabar cada rato, desde las 00:00 UTC de la víspera.
type Fila = [Vec<f64>; 2];

pub(super) struct Minutero {
    desde: u64,
    /// Cuántas veces por minuto se decide, y se apunta.
    veces: usize,
    filas: Mapa<Fila>,
}

impl Default for Minutero {
    fn default() -> Self {
        Self {
            desde: 0,
            veces: 1,
            filas: Mapa::new(),
        }
    }
}

/// Desde qué minuto hay que volver a pedir, si es que falta algo hasta `van`. Se mira lo de los minutos en punto, que es lo
/// que traen las velas.
fn falta(x: &[f64], veces: usize, van: usize) -> Option<usize> {
    let mut seguidos = 0;
    for i in 0..van {
        let hay = (x.get((i + 1) * veces - 1)).is_some_and(|x| x.is_finite());
        seguidos = if hay { 0 } else { seguidos + 1 };
        if seguidos > HUECO {
            return Some(i + 1 - seguidos);
        }
    }
    None
}

/// Lo que valía hace cero, uno, dos… minutos justos, el último al final. Donde no se miró, lo del minuto en punto de antes.
fn cada_minuto(x: &[f64], veces: usize) -> Vec<f64> {
    (x[x.len() % veces..].chunks_exact(veces))
        .map(|rato| {
            let ultimo = rato.iter().rev().find(|x| x.is_finite());
            ultimo.copied().unwrap_or(f64::NAN)
        })
        .collect()
}

/// Los cierres de las velas de un minuto que falten, con la hora a la que empezó cada una.
async fn trae(
    b: &impl Bolsa,
    simbolo: &str,
    indice: bool,
    desde: u64,
    (hay, veces): (&[f64], usize),
) -> Resultado<Vec<(u64, f64)>> {
    let mut salida = Vec::new();
    let van = regla::minutos(b.ahora());
    let Some(primero) = falta(hay, veces, van) else {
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

    /// Cuántos ratos enteros han pasado desde las 00:00 UTC de la víspera.
    fn van(&self, ahora: u64) -> usize {
        ((ahora - self.desde) / (MINUTO_MS / self.veces as u64)) as usize
    }

    /// Tira lo de antes de la víspera.
    fn al_dia(&mut self, ahora: u64) {
        let desde = (ahora / MS_POR_DIA_UTC).saturating_sub(1) * MS_POR_DIA_UTC;
        let sobran = (desde.saturating_sub(self.desde) / MINUTO_MS) as usize * self.veces;
        for x in self.filas.values_mut().flatten() {
            x.drain(..sobran.min(x.len()));
        }
        self.desde = desde;
    }

    /// Apunta lo que valen ahora todos: es con lo que acaba el último rato.
    fn apunta(&mut self, ahora: u64, precios: &Mapa<f64>, indices: &Mapa<f64>) {
        self.al_dia(ahora);
        let van = self.van(ahora);
        for (s, fila) in &mut self.filas {
            for (x, valen) in fila.iter_mut().zip([precios, indices]) {
                x.resize(van, f64::NAN);
                if let Some(p) = valen.get(s) {
                    x[van - 1] = *p;
                }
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
                let (desde, veces, filas) = (self.desde, self.veces, &self.filas);
                let piden = juntos.iter().map(|s| {
                    let [precio, indice] = &filas[*s];
                    try_join(
                        trae(b, s, false, desde, (precio, veces)),
                        trae(b, s, true, desde, (indice, veces)),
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
                    for (x, nuevos) in fila.iter_mut().zip([precio, indice]) {
                        for (t, p) in nuevos {
                            let Some(i) = t.checked_sub(self.desde) else {
                                continue;
                            };
                            let i = (i / MINUTO_MS) as usize * veces + veces - 1;
                            if i >= x.len() {
                                x.resize(i + 1, f64::NAN);
                            }
                            x[i] = p;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Lo de todos, en el orden de `nombres`, con el hueco de ahora entre la compra y la venta. `None` si aún no se ha
    /// apuntado este rato.
    fn todos(&self, nombres: &[String], ahora: u64, huecos: &Mapa<f64>) -> Option<Vec<Minutos>> {
        let van = self.van(ahora);
        let de = |s: &String| {
            let [precio, indice] = self.filas.get(s)?;
            (precio.len() == van && indice.len() == van).then(|| Minutos {
                precio: cada_minuto(precio, self.veces),
                indice: cada_minuto(indice, self.veces),
                hueco: huecos.get(s).copied().unwrap_or(f64::NAN),
            })
        };
        nombres.iter().map(de).collect()
    }
}

/// Lo que se pregunta cada vez que se decide, todo a la bolsa real y de una vez: lo que vale cada contrato, lo que vale su
/// acción y su libro.
pub(super) struct Mirada {
    pub(super) precios: Value,
    indices: Value,
    libros: Value,
}

impl Mirada {
    /// Con la bolsa cerrada bastan los precios: `abierta`, si hace falta lo demás.
    pub(super) async fn pide(b: &impl Bolsa, abierta: bool) -> Resultado<Self> {
        let solo_si = |dato| async move {
            match abierta {
                true => b.datos(dato).await,
                false => Ok(Value::Null),
            }
        };
        let (precios, indices, libros) = tokio::try_join!(
            b.datos(Dato::Precios),
            solo_si(Dato::Indices),
            solo_si(Dato::LibrosReales)
        )?;
        Ok(Self {
            precios,
            indices,
            libros,
        })
    }

    #[cfg(test)]
    pub(super) fn solo(precios: Value) -> Self {
        Self {
            precios,
            indices: Value::Null,
            libros: Value::Null,
        }
    }
}

fn por_nombre(lista: &Value, vale: impl Fn(&Value) -> Option<f64>) -> Resultado<Mapa<f64>> {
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
) -> Resultado<Vec<regla::Nota>> {
    let positivo = |v: &Value| numero(v).ok().filter(|x| *x > 0.0);
    let precios = por_nombre(&mirada.precios, |v| positivo(&v["price"]))?;
    let indices = por_nombre(&mirada.indices, |v| positivo(&v["indexPrice"]))?;
    let huecos = por_nombre(&mirada.libros, |v| {
        let (compra, venta) = (positivo(&v["bidPrice"])?, positivo(&v["askPrice"])?);
        (venta > compra).then(|| (venta - compra) / (venta + compra) * 1e4)
    })?;
    minutero.apunta(ahora, &precios, &indices);
    let minutos = (minutero.todos(nombres, ahora, &huecos)).ok_or("faltan minutos")?;
    (dia.notas(&minutos, ahora, sabe)).ok_or_else(|| "contratos insuficientes".into())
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
    /// por ciento y la del cuatro baja otro tanto, y ellos no se enteran.
    struct Feria {
        ahora: AtomicU64,
        salta: AtomicU64,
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
                pedidos: Mutex::default(),
                roto: None,
            }
        }

        fn accion(&self, i: usize, t: u64) -> f64 {
            let salta = t >= self.salta.load(Ordering::Relaxed);
            let cuanto = match i {
                3 if salta => 1.01,
                4 if salta => 0.99,
                _ => 1.0,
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
    fn sabe() -> Arc<regla::Aprendido> {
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
        assert_eq!(falta(&[], 1, 10), Some(0));
        assert_eq!(falta(&[1.0; 10], 1, 10), None);
        assert_eq!(falta(&[1.0; 7], 1, 10), None, "tres minutos se perdonan");
        assert_eq!(falta(&[1.0; 6], 1, 10), Some(6));
        let con_huecos = [1.0, n, n, n, 1.0, n, n, n, n, 1.0];
        assert_eq!(falta(&con_huecos, 1, 10), Some(5));
        // Decidiendo dos veces por minuto sólo cuentan los minutos en punto
        assert_eq!(falta(&[n, 1.0].repeat(5), 2, 5), None);
        assert_eq!(falta(&[1.0, n].repeat(5), 2, 5), Some(0));
        assert_eq!(falta(&[1.0; 6], 2, 7), Some(3));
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
        // Ya se llevan esos dos, y uno que no promete nada
        let precio = |s: &str| o.pesos[s].1;
        let lleva = Cuenta {
            posiciones: Mapa::from([
                ("C03USDT".to_string(), 2e4 / precio("C03USDT")),
                ("C04USDT".to_string(), -2e4 / precio("C04USDT")),
                ("C07USDT".to_string(), 2e4 / precio("C07USDT")),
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
                assert!((q.pesos["C03USDT"].0 - 2e4 / 7e5).abs() < 1e-3);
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

    /// Decidiendo cada cuarto de minuto, el último minuto acaba ahora y el de antes, hace sesenta segundos. De cuando no se
    /// miraba se sabe lo del minuto en punto.
    #[tokio::test]
    async fn varias_veces_por_minuto_los_minutos_se_cuentan_desde_ahora() {
        let b = Feria::nueva(T + 300);
        let nombres = [nombre(1)];
        let mut m = Minutero::default();
        m.a_ritmo(15_000);
        (m.completa(&b, &[nombres[0].as_str()], || true).await).unwrap();
        for cuarto in 0..=5 {
            let t = T + cuarto * 15_000;
            let solo = |x| Mapa::from([(nombres[0].clone(), x)]);
            m.apunta(t + 300, &solo(precio(1, t)), &solo(2.0 * precio(1, t)));
        }
        let ahora = T + 75_300;
        let ve = m.todos(&nombres, ahora, &Mapa::new()).unwrap().remove(0);
        assert_eq!(
            [ve.precio.len(), ve.indice.len()],
            [regla::minutos(ahora); 2]
        );
        let van = ve.precio.iter().zip(&ve.indice).rev();
        for ((p, i), (t, veces)) in van.zip([(75, 2.0), (15, 2.0), (-60, 1.0)]) {
            let vale = precio(1, T.saturating_add_signed(t * 1_000));
            assert!(
                (p / vale - 1.0).abs() < 1e-9 && (i / vale - veces).abs() < 1e-9,
                "{t}"
            );
        }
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
        let largo = |m: &Minutero| m.filas[&nombres[0]].each_ref().map(Vec::len);
        assert_eq!(largo(&m), [1560, 1560]);
        b.pasa(22 * 60);
        m.completa(&b, &suyo, || true).await.unwrap();
        assert_eq!(largo(&m), [1440, 1440]);
        let [precio_1, _] = &m.filas[&nombres[0]];
        let espera = |k: u64| precio(1, T - 2 * HORA_MS + (k + 1) * MINUTO_MS);
        for k in [0, 700, 1439] {
            assert!((precio_1[k as usize] / espera(k) - 1.0).abs() < 1e-9, "{k}");
        }
        assert!(
            m.completa(&b, &suyo, || false).await.is_err(),
            "corte vencido"
        );
    }
}
