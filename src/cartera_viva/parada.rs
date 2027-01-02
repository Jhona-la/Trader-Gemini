//! La parada y el temporizador no ocupan turnos de Mesa.
//!
//! Cuando el temporizador de Binance vence, quita todo lo del contrato, también la parada: el 29 de diciembre de 2026, a los 135
//! segundos de cortar el programa, las cuatro posiciones seguían y sus cuatro paradas ya no. Por eso sólo se pone mientras no hay
//! parada, y se quita en cuanto Binance confirma una. Ella cierra la posición entera: cubre también lo que aún entre.
use super::*;
use Metodo::{Delete, Get, Post};
const ALGO: &str = "/fapi/v1/algoOrder";
const RELOJ: &str = "/fapi/v1/countdownCancelAll";
/// Ya hay otra parada de la posición entera en ese lado.
const YA_HAY_UNA: i64 = -4130;
/// No se quita el temporizador: no se sabe qué órdenes hay, o queda alguna suya. Mirarlo pesa 40: se repite al minuto.
const QUEDAN: &str = "quedan órdenes";

/// Un no de Binance también es una respuesta, y quien pidió mira el código. Un 5xx no dice qué ha pasado, igual que un -1000:
/// se pregunta antes de repetir, y como ha llegado y pesa, no se insiste tan deprisa como sin conexión.
pub(super) fn contestacion(http: u16, texto: &str) -> Resultado<Value> {
    let texto = if http < 500 {
        texto
    } else {
        r#"{"code":-1000}"#
    };
    serde_json::from_str(texto).map_err(|_| format!("acuse ilegible, HTTP {http}"))
}
type Orden = (Metodo, String, String);
pub(super) type Acuse = (String, String, Metodo, Value);

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Seguro {
    lado: f64,
    desde: u64,
    salto: f64,
    hasta: u64,
    // Precio con signo y última confirmación. Cero obliga a consultar antes de repetir.
    pub(super) vivas: Mapa<(f64, u64)>,
    renovar: u64,
    #[serde(default)]
    plazo_ms: u64,
    // Queda en el diario desde el envío hasta que se conoce su resultado.
    #[serde(default)]
    consultar_reloj: bool,
    #[serde(skip)]
    pedido_reloj: bool,
    #[serde(skip)]
    enviado: Option<Instant>,
    #[serde(skip)]
    pub(super) vence_reloj: Option<Instant>,
    #[serde(skip)]
    consulta_desde: u64,
    #[serde(skip)]
    intento: u64,
    #[serde(skip)]
    proximo: u64,
}
impl Seguro {
    /// ¿Queda algo suyo en la plaza, o por confirmar? Una ficha vacía no obliga a nada.
    pub(super) fn queda(&self) -> bool {
        !self.vivas.is_empty() || self.renovar != 0 || self.consultar_reloj
    }

    /// ¿Hay una parada en el lado de lo que se lleva? Con `t`, sólo vale si Binance la confirmó hace menos de dos minutos.
    fn parada(&self, t: Option<u64>) -> bool {
        let reciente = |u: u64| t.is_none_or(|t| u > 0 && t.saturating_sub(u) < 120_000);
        (self.vivas.values()).any(|&(x, u)| x * self.lado > 0.0 && reciente(u))
    }

    /// ¿Cubre la parada a una orden que abre hacia ese lado? Si no, para mandarla hace falta el temporizador.
    pub(super) fn cubre(&self, lado: Option<Lado>, t: u64) -> bool {
        let suyo = match lado {
            Some(Lado::Compra) => self.lado > 0.0,
            Some(Lado::Venta) => self.lado < 0.0,
            None => false,
        };
        suyo && self.parada(Some(t))
    }
}
fn prefijo(s: &str) -> String {
    format!("tgpb1-{}-", &sha256_hex(s.as_bytes())[..12])
}
pub(super) fn leer(v: &Value) -> Option<(&str, &str, f64)> {
    let (s, id) = (simbolo(v).ok()?, v["clientAlgoId"].as_str()?);
    let n = id.strip_prefix(&prefijo(s))?;
    let p = numero(&v["triggerPrice"]).ok()?;
    let x = match (v["side"].as_str()?, v["positionSide"].as_str()?) {
        ("SELL", "LONG") => p,
        ("BUY", "SHORT") => -p,
        _ => return None,
    };
    let tipo = v["orderType"] == "STOP_MARKET" && v["algoType"] == "CONDITIONAL";
    let cierre = v["workingType"] == "MARK_PRICE" && v["closePosition"] == true;
    (tipo && cierre && p > 0.0 && id.len() <= 36 && n.parse::<u64>().ok()?.to_string() == n)
        .then_some((s, id, x))
}
fn plazos(n: usize) -> (u64, u64) {
    if n < 20 {
        (60_000, 20_000)
    } else {
        (120_000, 45_000)
    }
}

impl Comun {
    pub(super) fn aviso_parada(&mut self, o: &Value) {
        if self.oscuras.is_some() && o["X"] != "NEW" {
            if let Some(id) = o["caid"].as_str().or_else(|| o["clientAlgoId"].as_str()) {
                self.caducadas.insert(id.into());
            }
        }
    }

    pub(super) fn confirmadas_antes(&self) -> BTreeSet<(String, u64)> {
        self.coberturas
            .values()
            .flat_map(|v| v.iter())
            .filter(|(_, dato)| dato.1 > 0)
            .map(|(id, dato)| (id.clone(), dato.1))
            .collect()
    }

    pub(super) fn contrastar_previas(&mut self, lista: &[Value], ids: &BTreeSet<(String, u64)>) {
        if self.oscuras.is_none() {
            return;
        }
        for (s, v) in &self.coberturas {
            for (id, dato) in v {
                if ids.contains(&(id.clone(), dato.1))
                    && !lista.iter().any(|f| {
                        f["algoStatus"] == "NEW"
                            && leer(f).is_some_and(|(k, i, _)| k == s.as_str() && i == id.as_str())
                    })
                {
                    self.caducadas.insert(id.clone());
                }
            }
        }
    }

    fn permite_retirar(&mut self, s: &str, id: &str, a: &mut Seguro, t: u64, q: f64) -> bool {
        if self.oscuras.is_none() {
            return true;
        }
        let anterior = self.coberturas.remove(s);
        let mut luego = a.vivas.clone();
        luego.remove(id);
        self.coberturas.insert(s.into(), luego);
        let observada = self
            .fotos
            .iter()
            .find_map(|f| f.posiciones.get(s))
            .copied()
            .unwrap_or_default();
        // Ninguna reserva se sustituye al retirar una parada.
        if q == 0. && observada == 0.
            || observada == q && self.libre_oscuras("", t).is_some_and(|libre| libre >= 0.)
        {
            self.retirando.remove(s);
            if let Some(v) = a.vivas.get_mut(id) {
                v.1 = 0;
            }
            true
        } else {
            self.coberturas.remove(s);
            if let Some(v) = anterior {
                self.coberturas.insert(s.into(), v);
            }
            self.retirando.insert(s.into());
            false
        }
    }

    fn turno_reloj(&mut self, t: Instant) -> bool {
        Self::anotar_reloj(&mut self.relojes, t)
    }

    pub(super) fn anotar_reloj(ventana: &mut Vec<Instant>, t: Instant) -> bool {
        ventana.retain(|&u| t.saturating_duration_since(u) < Duration::from_secs(60));
        if ventana.len() >= 59 {
            return false;
        }
        ventana.push(t);
        true
    }
}

#[test]
fn reloj_antes_de_seiscientos() {
    for n in [5, 10, 19] {
        assert_eq!(plazos(n), (60_000, 20_000));
    }
    for n in [20, 33] {
        assert_eq!(plazos(n), (120_000, 45_000));
    }
    let mut c = Comun::default();
    let t = Instant::now();
    for _ in 0..59 {
        assert!(c.turno_reloj(t));
    }
    assert!(!c.turno_reloj(t + Duration::from_millis(59_999)));
    assert!(c.turno_reloj(t + Duration::from_secs(60)));
}

impl Seguro {
    pub(super) fn bloqueada(&self, t: u64) -> bool {
        let ausente = self.lado == 0.0 && !self.vivas.is_empty();
        let tarde = self.lado != 0.0 && t.saturating_sub(self.desde) >= 120_000;
        let tarde = tarde && !self.parada(Some(t));
        t < self.hasta || ausente || tarde
    }
    fn siguiente(
        &mut self,
        s: &str,
        t: u64,
        c: &Cuenta,
        reglas: &Mapa<Reglas>,
        inmediata: bool,
    ) -> Option<Orden> {
        (t >= self.intento).then_some(())?;
        let por_id =
            |m, id: &str| Some((m, id.to_owned(), format!("clientAlgoId={}", codificar(id))));
        let revisar = |u| u == 0 || t.saturating_sub(u) >= MINUTO_MS;
        if let Some((id, _)) = self.vivas.iter().find(|(_, v)| revisar(v.1)) {
            return por_id(Get, id);
        }
        if self.lado == 0.0 {
            return por_id(Delete, self.vivas.keys().next()?);
        }
        (inmediata || t.saturating_sub(self.desde) >= 30_000).then_some(())?;
        let (p, f) = (*c.marcas.get(s)?, reglas.get(s)?.limite);
        let d = (self.salto * 0.5).max(0.05);
        let disparo = f.round_price(p * (1.0 - self.lado * d), self.lado < 0.0);
        let banda = 0.7 * d..=1.5 * d;
        let vale = |x: f64| x.abs() == disparo || banda.contains(&(self.lado - x / p));
        let sirve = |x: f64| x * self.lado > 0.0 && vale(x);
        if let Some((buena, _)) = self.vivas.iter().rev().find(|(_, v)| sirve(v.0)) {
            return por_id(Delete, self.vivas.keys().find(|k| *k != buena)?);
        }
        (disparo > 0.0 && (f.min_price..=f.max_price).contains(&disparo)).then_some(())?;
        // Binance sólo admite una parada de la posición entera por lado: la vieja sale antes de poner la nueva.
        if let Some(vieja) = self.vivas.keys().next() {
            return por_id(Delete, vieja);
        }
        let id = format!("{}{t}", prefijo(s));
        let lado = [Lado::Venta, Lado::Compra][usize::from(self.lado < 0.0)];
        let q = format!("symbol={}&side={}&positionSide={}&algoType=CONDITIONAL&type=STOP_MARKET&closePosition=true&workingType=MARK_PRICE&triggerPrice={}&clientAlgoId={id}",
            codificar(s), lado_api(lado), pierna(lado, true), f.format_price(disparo).as_str());
        self.vivas.insert(id.clone(), (self.lado * disparo, 0));
        Some((Post, id, q))
    }
}
fn publicar(comun: &Mutex<Comun>, s: &str, a: &Seguro) {
    let mut c = oido::abre(comun);
    if c.oscuras.is_some() {
        c.coberturas.insert(s.into(), a.vivas.clone());
    }
}

pub(super) fn margen(vence: Option<Instant>) -> bool {
    vence.is_some_and(|v| v > Instant::now() + Duration::from_secs(10))
}

impl Registro {
    pub(super) fn con_reloj(&mut self, s: &str, lado: Option<Lado>, t: u64) -> bool {
        let a = self.diario.seguros.entry(s.into()).or_default();
        if a.cubre(lado, t) || margen(a.vence_reloj) {
            return true;
        }
        a.pedido_reloj = true;
        false
    }
}

impl Motor {
    pub(super) fn consultas_previas(&self, c: &Cuenta, parar: bool) -> Vec<Pedido> {
        if (parar || self.registro.diario.liquidando) && oido::abre(&self.comun).oscuras.is_some() {
            return Vec::new();
        }
        self.por_conciliar(c)
    }

    pub(super) fn plazo_entrega(&mut self, t: u64, leida: bool) -> u64 {
        if oido::abre(&self.comun).oscuras.is_some() {
            self.inicio_relevo.get_or_insert_with(Instant::now);
            return self.entrega.map_or(t, |(desde, _)| desde);
        }
        if !leida
            || self
                .entrega
                .is_some_and(|(_, u)| t < u || t.saturating_sub(u) >= 120_000)
        {
            self.entrega = None;
        }
        self.entrega.map_or(t, |(desde, _)| desde)
    }

    // Sólo reducir. Sin lista normal nunca se firma la entrega.
    pub(super) fn reducir_sin_lista(
        &mut self,
        ahora: u64,
        cuenta: &Cuenta,
        reglas: &Mapa<Reglas>,
        pedidos: &mut Vec<Pedido>,
    ) -> Resultado<()> {
        if self.indice != 1
            || !self
                .inicio_relevo
                .is_some_and(|u| u.elapsed() >= Duration::from_secs(120))
        {
            return Ok(());
        }
        let mut sin = cuenta.clone();
        {
            let comun = oido::abre(&self.comun);
            sin.posiciones.retain(|s, q| !comun.cubierta(s, *q, ahora));
        }
        self.liquidar(ahora, &sin, reglas, pedidos)
    }

    pub(super) async fn entregar<B: Bolsa>(
        &mut self,
        b: &Arc<B>,
        c: &Cuenta,
        reglas: &Mapa<Reglas>,
        desde: u64,
        pedidos: &mut Vec<Pedido>,
    ) -> Resultado<bool> {
        let t = b.ahora();
        self.entrega = Some((desde, t));
        let oscuras = oido::abre(&self.comun).oscuras.is_some();
        let vence = if oscuras {
            self.inicio_relevo
                .get_or_insert_with(Instant::now)
                .elapsed()
                >= Duration::from_secs(120)
        } else {
            t.saturating_sub(desde) >= 120_000
        };
        let libre =
            self.seguimiento.is_empty() && self.resueltas.is_empty() && self.auxiliares.is_empty();
        let seguros = &self.registro.diario.seguros;
        let puesta = |s: &String| seguros.get(s).is_some_and(|a| !a.vivas.is_empty());
        if !vence && (!libre || self.protege && !c.posiciones.keys().all(puesta)) {
            return Ok(false);
        }
        if oscuras && vence && self.indice == 1 {
            let mut sin = c.clone();
            {
                let comun = oido::abre(&self.comun);
                sin.posiciones.retain(|s, q| !comun.cubierta(s, *q, t));
            }
            if !sin.posiciones.is_empty() {
                self.liquidar(t, &sin, reglas, pedidos)?;
                return Ok(false);
            }
        }
        let lectura = b.reservada().await;
        if self.indice == 1 {
            if lectura.is_ok() {
                self.iniciar_paradas(b.as_ref(), true);
            }
            let seguros = &self.registro.diario.seguros;
            let mut sin = c.clone();
            sin.posiciones.retain(|s, q| {
                if oscuras {
                    return lectura.is_err() || !oido::abre(&self.comun).cubierta(s, *q, b.ahora());
                }
                // Sin lista nueva no se da por ausente una parada confirmada antes del corte.
                let vale = |&(x, u): &(f64, u64)| {
                    x * *q > 0.0 && u > 0 && (lectura.is_err() || t.saturating_sub(u) < 120_000)
                };
                !seguros.get(s).is_some_and(|a| a.vivas.values().any(vale))
            });
            if !sin.posiciones.is_empty() {
                if vence && (oscuras || self.resueltas.is_empty()) {
                    self.liquidar(t, &sin, reglas, pedidos)?;
                }
                return Ok(false);
            }
        }
        lectura?;
        if libre {
            self.confirmar(&b.abiertas().await?, t)?;
        }
        if !libre || !self.seguimiento.is_empty() {
            return Ok(false);
        }
        let actual = b.cuenta(true).await?;
        if actual.dobles || actual.posiciones != c.posiciones {
            self.contrastar_cuenta = true;
            return Ok(false);
        }
        // Durante las consultas de abiertas y cuenta pudo caducar la cobertura.
        if oscuras && self.indice == 1 {
            let comun = oido::abre(&self.comun);
            let ahora = b.ahora();
            if actual
                .posiciones
                .iter()
                .any(|(s, q)| !comun.cubierta(s, *q, ahora))
            {
                return Ok(false);
            }
        }
        self.renovar(b, b.ahora(), true);
        let seguros = &self.registro.diario.seguros;
        Ok(self.auxiliares.is_empty()
            && seguros
                .values()
                .all(|a| a.renovar == 0 && !a.consultar_reloj))
    }

    pub(super) fn iniciar_paradas(&mut self, b: &impl Bolsa, bolsa: bool) {
        let lista = b.paradas().filter(|_| bolsa);
        self.protege = lista.is_some();
        let Some(m) = lista else { return };
        let entrega = self.entrega.is_some() || self.registro.diario.recibido;
        let seguros = &mut self.registro.diario.seguros;
        for a in seguros.values_mut() {
            a.vivas.values_mut().for_each(|v| v.1 = 0);
            // Se paró sin saber si el temporizador se renovó: se mira ya, no cuando tocaba el siguiente
            if a.consultar_reloj {
                a.renovar = a.renovar.min(b.ahora());
            }
        }
        let oscuras = oido::abre(&self.comun).oscuras.is_some();
        let viva = |v: &&Value| (!entrega && !oscuras) || v["algoStatus"] == "NEW";
        for (s, id, x) in oido::abre(m).iter().filter(viva).filter_map(leer) {
            let nueva = !seguros.get(s).is_some_and(|a| a.vivas.contains_key(id));
            if nueva {
                let mut comun = oido::abre(&self.comun);
                if comun.empresas.is_some() {
                    comun.revision.detener();
                    continue;
                }
            }
            let a = seguros.entry(s.into()).or_default();
            a.vivas.insert(id.into(), (x, b.ahora()));
            // De una que no estaba en el diario no se sabe si quien la puso dejó un temporizador: se quita, que se la llevaría
            if nueva && a.renovar == 0 {
                a.renovar = b.ahora();
            }
        }
        if oscuras {
            for (s, a) in seguros.iter() {
                publicar(&self.comun, s, a);
            }
        }
    }
    pub(super) fn limpia(&self) -> bool {
        let sin_orden = |a: &Seguro| a.renovar == 0 && a.proximo == 0 && a.vivas.is_empty();
        self.auxiliares.is_empty() && self.registro.diario.seguros.values().all(sin_orden)
    }
    pub(super) fn cuidar<B: Bolsa>(&mut self, b: &Arc<B>, foto: &Foto<'_>) {
        let cuenta = foto.cuenta.filter(|_| self.protege);
        let Some(c) = cuenta else { return };
        let (t, o, reglas) = (foto.ahora, foto.objetivo, foto.reglas);
        let seguros = &mut self.registro.diario.seguros;
        let paradas = seguros.iter().filter(|(_, a)| !a.vivas.is_empty());
        let normal = self.registro.pendientes.values();
        let vivas = normal.chain(paradas.map(|(s, _)| s));
        let inmediata = {
            let mut comun = oido::abre(&self.comun);
            comun.cupo.mira(t, self.indice, vivas);
            comun.tope.is_some()
        };
        for s in c.posiciones.keys() {
            seguros.entry(s.clone()).or_default();
        }
        for (s, a) in seguros {
            let lado = c.posiciones.get(s).map_or(0.0, |q| q.signum());
            if lado == 0.0 && a.lado != 0.0 {
                a.vivas.values_mut().for_each(|v| v.1 = 0);
            }
            if a.lado == 0.0 && lado != 0.0 {
                a.desde = t;
            }
            a.lado = lado;
            publicar(&self.comun, s, a);
            if lado != 0.0 && t >= a.hasta && a.bloqueada(t) {
                una_vez(format!("BOLSA {s} protección sin confirmar, se reintenta"));
            }
            a.salto = o.and_then(|o| o.saltos.get(s)).copied().unwrap_or(a.salto);
            {
                let comun = oido::abre(&self.comun);
                if !comun.caducadas.is_empty() {
                    for (id, v) in &mut a.vivas {
                        if comun.caducadas.contains(id) {
                            v.1 = 0;
                        }
                    }
                }
            }
            let orden = a.siguiente(s, t, c, reglas, inmediata);
            if orden.is_none()
                && t >= a.intento
                && (a.vivas.is_empty() || c.marcas.contains_key(s) && reglas.contains_key(s))
            {
                oido::abre(&self.comun).retirando.remove(s);
            }
            if let Some(orden) = orden {
                if orden.0 == Post {
                    let mut comun = oido::abre(&self.comun);
                    comun.cupo.puesta(s, true);
                    if comun.empresas.is_some() && !comun.revision.ajena {
                        comun
                            .revision
                            .propias
                            .insert(orden.1.clone(), (s.clone(), Instant::now()));
                    }
                    comun.cupo.vivas[self.indice].insert(s.clone());
                }
                if orden.0 == Delete
                    && !oido::abre(&self.comun).permite_retirar(
                        s,
                        &orden.1,
                        a,
                        t,
                        c.posiciones.get(s).copied().unwrap_or_default(),
                    )
                {
                    continue;
                }
                a.consulta_desde = t;
                if orden.0 == Post {
                    publicar(&self.comun, s, a);
                }
                a.intento = u64::MAX;
                self.auxiliares.spawn(enviar(b.clone(), s.clone(), orden));
            }
        }
    }
    pub(super) fn renovar<B: Bolsa>(&mut self, b: &Arc<B>, t: u64, fin: bool) {
        let oscuras = oido::abre(&self.comun).oscuras.is_some();
        if !self.protege && !oscuras {
            return;
        }
        let r = &mut self.registro;
        let apagar = self.espera.is_some() && r.diario.liquidando && r.pendientes.is_empty();
        let seguros = &mut r.diario.seguros;
        for s in r.pendientes.values() {
            seguros.entry(s.clone()).or_default();
        }
        // El temporizador no tiene id de orden. Renovarlo se repite sin más: nunca quita nada. Para quitarlo tras un silencio
        // se mira antes que no queden órdenes, una sola vez por tanda. Sólo un acuse de cero confirma que se quitó.
        use futures_util::FutureExt;
        let bolsa = Arc::clone(b);
        let lista = async move { bolsa.abiertas().await.map(Arc::new) }.shared();
        // Al despedirse no espera turno, sólo a que conteste el que está en camino.
        let salir = fin && self.entrega.is_none();
        let (plazo, intervalo) = {
            let c = oido::abre(&self.comun);
            if c.oscuras.is_some() {
                plazos(
                    c.reservas
                        .keys()
                        .chain(r.pendientes.values())
                        .collect::<BTreeSet<_>>()
                        .len(),
                )
            } else {
                (120_000, 45_000)
            }
        };
        let toca = |a: &Seguro| t >= a.proximo || salir && a.proximo < u64::MAX;
        for (s, a) in seguros.iter_mut().filter(|(_, a)| toca(a)) {
            // Con la parada confirmada, fuera el temporizador: si vence se la lleva. Con una por confirmar, también si ya no
            // espera ninguna orden; si no, se deja como esté.
            let espera = r.pendientes.values().any(|x| x == s);
            let segura = a.parada(Some(t)) || a.parada(None) && !espera;
            let puesto = a.renovar != 0 || a.consultar_reloj;
            let ms = match (fin || apagar, a.renovar) {
                (true, 1..) => 0,
                (true, 0) if fin && !salir && a.consultar_reloj => 0,
                (false, _) if segura && puesto => 0,
                (false, 0) if a.parada(None) => continue,
                (false, u)
                    if (t >= u || oscuras && !margen(a.vence_reloj))
                        && (a.pedido_reloj || espera) =>
                {
                    plazo
                }
                _ => continue,
            };
            {
                let mut c = oido::abre(&self.comun);
                if c.oscuras.is_some() && !c.turno_reloj(Instant::now()) {
                    continue;
                }
            }
            if oscuras {
                a.pedido_reloj = false;
                let inicio = Instant::now();
                a.enviado = Some(inicio);
                // Una renovación más corta puede aplicarse aunque se pierda el acuse.
                a.vence_reloj = if ms == 0 {
                    None
                } else {
                    a.vence_reloj
                        .map(|v| v.min(inicio + Duration::from_millis(ms)))
                };
            }
            a.plazo_ms = ms;
            let consultar = ms == 0 && a.consultar_reloj && (fin || apagar);
            a.consultar_reloj = !salir;
            (a.proximo, a.renovar) = (u64::MAX, if salir { 0 } else { t + intervalo });
            let q = format!("symbol={}&countdownTime={ms}", codificar(s));
            let (b, s, lista) = (b.clone(), s.clone(), lista.clone());
            self.auxiliares.spawn(async move {
                if consultar {
                    let ninguna = |vivas: Arc<Abiertas>| !vivas.values().any(|x| x == &s);
                    if !lista.await.is_ok_and(ninguna) {
                        return (s, String::new(), Post, QUEDAN.into());
                    }
                }
                enviar(b, s, (Post, String::new(), q)).await
            });
        }
    }
    pub(super) fn acuse_parada(&mut self, acuse: Acuse, t: u64) {
        let s = acuse.0.clone();
        self.aplicar_acuse(acuse, t);
        publicar(&self.comun, &s, &self.registro.diario.seguros[&s]);
    }
    fn aplicar_acuse(&mut self, (s, id, m, v): Acuse, t: u64) {
        let a = self.registro.diario.seguros.entry(s.clone()).or_default();
        let no = v["code"].as_i64().filter(|c| *c < 0);
        let misma = v["clientAlgoId"] == id;
        let quitada = m == Delete && misma && numero(&v["code"]) == Ok(200.0);
        if id.is_empty() {
            a.proximo = 0;
            // Un silencio no confirma la retirada.
            let quitar = a.plazo_ms == 0;
            if quitar && v["symbol"] == s && numero(&v["countdownTime"]) == Ok(0.0) {
                a.renovar = 0;
            }
            // El que no se puede quitar al despedirse vence solo en dos minutos, y ya no hay órdenes: no retiene al programa.
            let puesto = v["symbol"] == s
                && a.plazo_ms > 0
                && numero(&v["countdownTime"]) == Ok(a.plazo_ms as f64);
            if let Some(inicio) = a.enviado.take() {
                if puesto && no.is_none() {
                    a.vence_reloj = Some(inicio + Duration::from_millis(a.plazo_ms));
                }
            }
            if puesto || a.renovar == 0 {
                a.consultar_reloj = false;
                return;
            }
            a.consultar_reloj = no.is_none_or(|c| DUDOSOS.contains(&c));
            // Cada uno pesa 10: insistir más tras un no, con todos los contratos a la vez, dejaría sin leer la cuenta. Aún
            // caben dos intentos antes de que venza el anterior. Si lo que falla es la conexión, en cuanto vuelva. Y quitarlo no
            // espera tanto: el que no se quita a tiempo se lleva la parada.
            let espera = match no {
                _ if v == QUEDAN => MINUTO_MS,
                Some(_) if !quitar => 30_000,
                _ => 10_000,
            };
            (a.proximo, a.renovar) = (t + espera, t + espera);
            una_vez(format!("BOLSA {s} sin temporizador, se reintenta: {no:?}"));
        } else if let (Post, Some(codigo)) = (m, no.filter(|c| !DUDOSOS.contains(c))) {
            // No la ha puesto. No gasta el cupo de salir, ese contrato no abre, y se vuelve a pedir al minuto. Si ya hay una
            // que no se conoce, cierra la posición igual, y se espera más. Pero no tanto si hay un temporizador: se la llevaría.
            a.vivas.remove(&id);
            let minutos = match codigo {
                YA_HAY_UNA if a.renovar != 0 => 3,
                YA_HAY_UNA => 10,
                _ => 1,
            };
            a.intento = t + minutos * MINUTO_MS;
            a.hasta = a.hasta.max(a.intento);
            // Si el ciclo acaba de cambiar, puede ser del anterior: mejor contar una de más.
            let mut comun = oido::abre(&self.comun);
            comun.cupo.no_cuenta(&s, t.saturating_sub(5_000));
            if a.vivas.is_empty() && !self.registro.pendientes.values().any(|k| k == &s) {
                comun.cupo.retirar(self.indice, &s);
            }
            una_vez(format!("BOLSA {s} sin parada, Binance dice {codigo}"));
        } else {
            a.intento = 0;
            let acuse = leer(&v).filter(|_| misma && v["symbol"] == s);
            let estado = v["algoStatus"].as_str().unwrap_or_default();
            let terminales = ["CANCELED", "EXPIRED", "REJECTED", "FINISHED", "TRIGGERED"];
            let fin = acuse.is_some() && terminales.contains(&estado);
            if quitada || m == Get && v["code"] == -2013 || fin {
                a.vivas.remove(&id);
                if a.vivas.is_empty() && !self.registro.pendientes.values().any(|k| k == &s) {
                    oido::abre(&self.comun).cupo.retirar(self.indice, &s);
                }
                if let Some(h) = v["triggerTime"].as_u64().filter(|h| fin && *h > 0) {
                    a.hasta = h.saturating_add(HORA_MS);
                    println!("BOLSA PARADA {s} {h}, sin abrir una hora");
                }
                return;
            }
            if let (Some((_, _, x)), "NEW") = (acuse, estado) {
                let comun = oido::abre(&self.comun);
                let hora = if comun.oscuras.is_none() {
                    t
                } else if comun.caducadas.contains(&id) {
                    a.intento = t.saturating_add(10000);
                    0
                } else {
                    a.consulta_desde
                };
                a.vivas.insert(id, (x, hora));
                return;
            }
            a.intento = t + 10_000;
            a.vivas.entry(id).or_default().1 = 0;
            una_vez(format!("BOLSA {s} protección sin confirmar, se reintenta"));
        }
    }
}
async fn enviar<B: Bolsa>(b: Arc<B>, s: String, (m, id, q): Orden) -> Acuse {
    let ruta = if id.is_empty() { RELOJ } else { ALGO };
    let Ok(mut p) = Peticion::privada(m, ruta, q) else {
        return (s, id, m, Value::Null);
    };
    p.prioridad = CallPriority::Alta;
    let v = b.auxiliar(&s, p).await.unwrap_or_default();
    (s, id, m, v)
}

#[test]
fn lista_anterior_a_la_reconfirmacion_del_mismo_id() {
    let mut c = Comun::default();
    c.oscuras = Some(2.);
    c.coberturas
        .insert("A".into(), Mapa::from([("id".into(), (95., 10))]));
    let antes = c.confirmadas_antes();
    c.coberturas.get_mut("A").unwrap().get_mut("id").unwrap().1 = 61_010;
    c.contrastar_previas(&[], &antes);
    assert!(c.cubierta("A", 1., 61_011));
    let despues = c.confirmadas_antes();
    c.contrastar_previas(&[], &despues);
    assert!(!c.cubierta("A", 1., 61_012));
}

#[test]
fn lista_anterior_al_acuse_no_lo_invalida() {
    let mut c = Comun::default();
    c.oscuras = Some(2.);
    c.coberturas
        .insert("A".into(), Mapa::from([("id".into(), (95., 0))]));
    let antes = c.confirmadas_antes();
    c.coberturas.get_mut("A").unwrap().get_mut("id").unwrap().1 = 10;
    c.contrastar_previas(&[], &antes);
    assert!(c.cubierta("A", 1., 11));
    let despues = c.confirmadas_antes();
    c.contrastar_previas(&[], &despues);
    assert!(!c.cubierta("A", 1., 12));
}

#[test]
fn cambio_de_referencia_sin_hueco() {
    let mut c = Comun::default();
    c.oscuras = Some(2.);
    let mut foto = Cuenta {
        patrimonio: 50.,
        ..Cuenta::default()
    };
    foto.posiciones.insert("A".into(), 0.6);
    foto.marcas.insert("A".into(), 100.);
    c.fotos.push(foto.clone());
    c.marcas = Mapa::from([("A".into(), (10, 100.)), ("B".into(), (10, 100.))]);
    c.reservas.insert("B".into(), (0., 1.));
    let mut a = Seguro {
        lado: 1.,
        salto: 0.05,
        vivas: Mapa::from([("vieja".into(), (95., 10))]),
        ..Seguro::default()
    };
    let reglas = Mapa::from([("A".into(), super::pruebas::reglas_prueba())]);
    assert!(a.siguiente("A", 10, &foto, &reglas, true).is_none());
    a.salto = 0.20;
    let (metodo, id, _) = a.siguiente("A", 10, &foto, &reglas, true).unwrap();
    assert!(metodo == Delete);
    let mut parada = true;
    for resto in [100, 40] {
        c.reservas.insert("B".into(), (0., resto as f64 / 100.));
        if c.permite_retirar("A", &id, &mut a, 10, 0.6) {
            parada = false;
        }
        assert!(resto + if parada { 0 } else { 60 } <= 100);
        assert_eq!(parada, resto == 100);
        assert_eq!(c.retirando.contains("A"), parada);
    }
}

#[test]
pub(super) fn caduca_y_no_resucita() {
    for lista in [true, false] {
        let mut c = Comun::default();
        c.tope = Some(14.);
        c.oscuras = Some(2.);
        let mut foto = Cuenta {
            patrimonio: 50.,
            ..Cuenta::default()
        };
        foto.posiciones.insert("A".into(), 0.6);
        c.fotos.push(foto);
        c.marcas.insert("A".into(), (1, 100.));
        let id = format!("{}1", prefijo("A"));
        let mut m = Motor::nuevo(
            Registro {
                cuenta: "prueba".into(),
                diario: Diario::default(),
                siguiente: 7,
                pendientes: Abiertas::new(),
            },
            1,
        );
        let comun = Arc::new(Mutex::new(c));
        m.comun = Arc::clone(&comun);
        let a = Seguro {
            vivas: Mapa::from([(id.clone(), (95., 1))]),
            ..Seguro::default()
        };
        publicar(&comun, "A", &a);
        assert_eq!(oido::abre(&comun).libre_oscuras("B", 1000), Some(100.));
        if lista {
            let anteriores = oido::abre(&comun).confirmadas_antes();
            oido::abre(&comun).contrastar_previas(&[], &anteriores);
        } else {
            oido::abre(&comun).aviso_parada(&serde_json::json!({"caid":id,"X":"EXPIRED"}));
        }
        assert_eq!(oido::abre(&comun).libre_oscuras("B", 1200), Some(40.));
        let tomada = serde_json::json!({"clientAlgoId":id,"symbol":"A","workingType":"MARK_PRICE","closePosition":true,
 "orderType":"STOP_MARKET","algoType":"CONDITIONAL","side":"SELL","positionSide":"LONG","triggerPrice":"95","algoStatus":"NEW"});
        m.registro.diario.seguros.insert(
            "A".into(),
            Seguro {
                consulta_desde: 900,
                ..a
            },
        );
        m.acuse_parada(("A".into(), id, Get, tomada), 1900);
        assert_eq!(oido::abre(&comun).libre_oscuras("B", 1900), Some(40.));
        publicar(
            &comun,
            "A",
            &Seguro {
                vivas: Mapa::from([(format!("{}1", prefijo("A")), (95., 900))]),
                ..Seguro::default()
            },
        );
        assert_eq!(oido::abre(&comun).libre_oscuras("B", 2000), Some(40.));
        assert_eq!(oido::abre(&comun).libre_para("B", 2000), None);
    }
}
