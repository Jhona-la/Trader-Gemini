//! Reloj virtual. La plaza conserva sus órdenes incluso si desaparece el cliente.
use super::*;
use std::collections::{BTreeSet, VecDeque};

const SIMBOLOS: [&str; 2] = [S, "ETHUSDT"];
const TOPE: f64 = 0.12;
const OSCURAS: f64 = 0.08;
const OTRO: &str = "XUSDT";
const PASOS: usize = 200;

#[test]
fn mil_caminos_al_azar() {
    let unica = std::env::var("AZAR_SEMILLA")
        .ok()
        .map(|s| s.parse::<u64>().unwrap());
    let n = if unica.is_some() {
        1
    } else if std::env::var_os("AZAR_LARGO").is_some() {
        100_000
    } else {
        300
    };
    // Controles deterministas antes de variar las semillas.
    super::proteccion::apagar_despues_de_cada_acuse();
    parada::caduca_y_no_resucita();
    super::por_canal::sin_reloj_solo_cierre();
    super::proteccion::altas_con_reloj_en_tres_tandas();
    super::por_canal::alto_no_espera_la_consulta_ajena();
    super::proteccion::relevo_con_lista_caida_y_utc_atras();
    for i in 0..n {
        let semilla = unica.unwrap_or(i + 1);
        let mut historia = Historia::default();
        let resultado = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            camino(semilla, &mut historia);
        }));
        if let Err(e) = resultado {
            let causa = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("pánico");
            panic!(
                "AZAR_SEMILLA={semilla} paso {} · {causa}\n{}",
                historia.paso,
                historia.sucesos.into_iter().collect::<Vec<_>>().join("\n")
            );
        }
    }
}

#[derive(Default)]
struct Historia {
    paso: usize,
    sucesos: VecDeque<String>,
}
impl Historia {
    fn anota(&mut self, texto: String) {
        if self.sucesos.len() == 10 {
            self.sucesos.pop_front();
        }
        self.sucesos.push_back(format!("{} {texto}", self.paso));
    }
}

struct Dados(u64);
impl Dados {
    fn sacar(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (x ^ (x >> 31)) % n
    }
}

// Por mil oportunidades elegibles. Las pérdidas y errores HTTP se excluyen entre sí.
#[derive(Clone, Copy, Default)]
struct Fallos {
    demora: u64,
    hecho: u64,
    omitido: u64,
    parcial: u64,
    carrera: u64,
    doble: u64,
    inverso: u64,
    corte: u64,
    codigos: [u64; 8],
}
const MIXTOS: Fallos = Fallos {
    demora: 150,
    hecho: 75,
    omitido: 55,
    parcial: 430,
    carrera: 450,
    doble: 180,
    inverso: 180,
    corte: 45,
    codigos: [35, 25, 90, 90, 20, 35, 25, 25],
};

impl Fallos {
    fn error(self, d: &mut Dados, p: &Pedido) -> i64 {
        let mut x = d.sacar(1000);
        let alta = matches!(p.metodo, Metodo::Post | Metodo::Put);
        for (codigo, peso, aplica) in [
            (1, self.hecho, true),
            (2, self.omitido, true),
            (-5022, self.codigos[0], alta && p.precio.is_some()),
            (-2019, self.codigos[1], alta && !p.no_abre()),
            (
                -2011,
                self.codigos[2],
                matches!(p.metodo, Metodo::Delete | Metodo::Put),
            ),
            (-2013, self.codigos[3], p.metodo == Metodo::Get),
            (-1021, self.codigos[4], true),
            (-4131, self.codigos[5], alta && p.precio.is_none()),
            (429, self.codigos[6], true),
            (503, self.codigos[7], true),
        ] {
            if aplica {
                if x < peso {
                    return codigo;
                }
                x -= peso;
            }
        }
        0
    }
}

#[derive(Default)]
struct Ventanas {
    diez: VecDeque<u64>,
    minuto: VecDeque<u64>,
}
impl Ventanas {
    fn envio(&mut self, t: u64) {
        for (cola, plazo, maximo) in [
            (&mut self.diez, 10_000, 149),
            (&mut self.minuto, 60_000, 599),
        ] {
            while cola.front().is_some_and(|&a| t - a >= plazo) {
                cola.pop_front();
            }
            cola.push_back(t);
            assert!(cola.len() <= maximo, "R8 más de {maximo} en {plazo} ms");
        }
    }
}

fn rafaga(h: &mut Historia) {
    let mut g = Gobernador::nuevo();
    let mut v = Ventanas::default();
    let p = Pedido::cierre(S, 0.25, 17, Some(reglas_prueba())).unwrap();
    let e = Peticion::privada(Metodo::Post, ORDEN, p.consulta).unwrap();
    for t in [0, 9999, 10000, 19999, 20000, 30000, 40000, 59999, 60000] {
        let mut salen = 0;
        for _ in 0..151 {
            let Some(r) = g.reservar(&e, t) else { break };
            g.puerta.cerrar(r, Desenlace::SinRespuesta, t);
            salen += 1;
            h.anota(format!("ráfaga {t} ms, orden {salen}"));
            v.envio(t);
        }
        if t == 0 {
            assert_eq!(salen, 149);
        }
        if t == 40000 {
            assert_eq!(v.minuto.len(), 599);
        }
    }
}

#[derive(Clone)]
struct Orden {
    simbolo: String,
    lado: Lado,
    cierre: bool,
    total: i64,
    hecho: i64,
    viva: bool,
    precio: f64,
}
impl Orden {
    fn estado(&self) -> &'static str {
        if self.hecho == self.total {
            "FILLED"
        } else if !self.viva {
            "CANCELED"
        } else if self.hecho > 0 {
            "PARTIALLY_FILLED"
        } else {
            "NEW"
        }
    }
    fn aviso(&self, id: u64, t: u64) -> Value {
        json!({"e":"ORDER_TRADE_UPDATE","E":t+1,"T":t,"o":{
            "s":self.simbolo,"c":format!("{PREFIJO}{id}"),"S":lado_api(self.lado),
            "i":id,"q":cantidad(self.total).to_string(),"z":cantidad(self.hecho).to_string(),
            "X":self.estado(),"T":t,"t":t,"m":true,"n":"0"}})
    }
}
fn cantidad(n: i64) -> f64 {
    n as f64 / 1000.
}
fn lotes(q: f64) -> i64 {
    (q * 1000.).round() as i64
}

struct Plaza {
    posiciones: BTreeMap<String, i64>,
    saldo: f64,
    ordenes: BTreeMap<u64, Orden>,
    usados: BTreeSet<u64>,
    ventanas: Ventanas,
    puerta: Gobernador,
    respuestas: Vec<(u64, Pedido, Resultado<Respuesta>)>,
    // Sin paradas en esta plaza. La otra conserva una entrada propia.
    otra: Option<Box<Plaza>>,
    limitada: bool,
    canal: bool,
}
impl Plaza {
    fn nueva() -> Self {
        Self {
            posiciones: BTreeMap::new(),
            saldo: INICIO,
            ordenes: BTreeMap::new(),
            usados: BTreeSet::new(),
            ventanas: Ventanas::default(),
            puerta: Gobernador::nuevo(),
            respuestas: Vec::new(),
            otra: None,
            limitada: false,
            canal: true,
        }
    }
    fn cuenta(&self) -> Cuenta {
        let mut c = cuenta(0., self.saldo);
        for (s, &q) in &self.posiciones {
            if q != 0 {
                c.posiciones.insert(s.clone(), cantidad(q));
            }
        }
        c
    }
    fn abiertas(&self) -> Abiertas {
        self.ordenes
            .iter()
            .filter(|(_, o)| o.viva)
            .map(|(&id, o)| (id, o.simbolo.clone()))
            .collect()
    }
    fn revisar(&self) {
        self.comprobar(None);
    }
    // Proyectar incluso el envío que la plaza acabará rechazando.
    fn comprobar(&self, propuesta: Option<(u64, &Orden)>) {
        let mut riesgo = self.otra.as_ref().map_or(0, |p| {
            p.posiciones.values().map(|q| q.abs()).sum::<i64>()
                + p.ordenes
                    .values()
                    .filter(|o| o.viva && !o.cierre)
                    .map(|o| o.total - o.hecho)
                    .sum::<i64>()
        });
        for s in SIMBOLOS.into_iter().chain([OTRO]) {
            let posicion = self.posiciones.get(s).copied().unwrap_or(0);
            let mut entradas = 0;
            let mut salidas = 0;
            riesgo += posicion.abs();
            let anteriores = self
                .ordenes
                .iter()
                .filter_map(|(&id, o)| (propuesta.is_none_or(|(otro, _)| id != otro)).then_some(o));
            for o in anteriores
                .chain(propuesta.map(|(_, o)| o))
                .filter(|o| o.viva && o.simbolo == s)
            {
                let resto = o.total - o.hecho;
                if o.cierre {
                    assert!(
                        posicion != 0 && (o.lado == Lado::Venta) == (posicion > 0),
                        "R2 lado {s}"
                    );
                    salidas += resto;
                } else {
                    entradas += 1;
                    riesgo += resto;
                }
            }
            assert!(entradas <= 1, "R1 {s} tiene {entradas} entradas");
            assert!(
                salidas <= posicion.abs(),
                "R2 {s} {salidas} contra {posicion}"
            );
        }
        // Una caída externa del saldo puede dejar riesgo heredado por encima
        // del nuevo techo. Sólo el cierre puede reducirlo.
        let capital = if propuesta.is_some_and(|(_, o)| !o.cierre) {
            self.saldo
        } else {
            INICIO
        };
        if self.limitada {
            assert!(
                cantidad(riesgo) * 100. <= capital * OSCURAS + 1e-8,
                "R9 {riesgo} lotes descubiertos"
            );
        }
        assert!(
            cantidad(riesgo) * 100. <= capital * TOPE + 1e-8,
            "R3 {riesgo} lotes"
        );
    }
    fn llenar(&mut self, id: u64, parte: bool, h: &mut Historia) {
        let o = self.ordenes.get_mut(&id).unwrap();
        let resto = o.total - o.hecho;
        let n = if parte { (resto / 2).max(1) } else { resto };
        o.hecho += n;
        o.viva = o.hecho < o.total;
        let q = self.posiciones.entry(o.simbolo.clone()).or_default();
        *q += if o.lado == Lado::Compra { n } else { -n };
        h.anota(format!("llenado {id} +{n} lotes, {} queda {q}", o.simbolo));
        self.revisar();
    }
}
impl Plaza {
    fn ejecutar(
        &mut self,
        p: &Pedido,
        t: u64,
        f: Fallos,
        d: &mut Dados,
        h: &mut Historia,
    ) -> Resultado<Respuesta> {
        let id = p.id;
        let alta = matches!(p.metodo, Metodo::Post | Metodo::Put);
        if alta {
            let campo = |clave: &str| {
                p.consulta
                    .split('&')
                    .find_map(|x| x.strip_prefix(clave))
                    .unwrap()
            };
            let (lado, q) = p.esperado.unwrap();
            let total = campo("quantity=").parse::<f64>().unwrap();
            assert_eq!(campo("side="), lado_api(lado), "lado en cable");
            assert_eq!(campo("symbol="), p.simbolo.as_str());
            assert_eq!(total, q, "cantidad en cable");
            assert!(total > 0. && (total - cantidad(lotes(total))).abs() < 1e-9);
            let anterior = self.ordenes.get(&id).filter(|o| o.viva);
            if p.metodo == Metodo::Post {
                assert_eq!(
                    campo("newClientOrderId="),
                    format!("{PREFIJO}{id}"),
                    "R5 cable"
                );
            }
            if p.metodo == Metodo::Post || anterior.is_some() {
                let hecho = anterior.map_or(0, |o| o.hecho);
                let propuesta = Orden {
                    simbolo: p.simbolo.clone(),
                    lado,
                    cierre: p.no_abre(),
                    total: lotes(total),
                    hecho,
                    viva: lotes(total) > hecho,
                    precio: p.precio.unwrap_or(100.),
                };
                self.comprobar(Some((id, &propuesta)));
            }
            let peticion = Peticion::privada(p.metodo, ORDEN, p.consulta.clone()).unwrap();
            let Some(r) = self.puerta.reservar(&peticion, t - T) else {
                return Ok(Respuesta::SinTurno);
            };
            self.puerta.puerta.cerrar(r, Desenlace::SinRespuesta, t - T);
            self.ventanas.envio(t);
        }
        let error = f.error(d, p);
        h.anota(format!(
            "{} {:?} {} id={id} fallo={error} {:?}",
            t - T,
            p.metodo,
            p.simbolo,
            p.esperado
        ));
        match error {
            2 => return Err("perdida sin efecto".into()),
            429 | 503 => return interpretar(p, error as u16, "{}"),
            x if x < 0 => return interpretar(p, 400, &format!(r#"{{"code":{x}}}"#)),
            _ => {}
        }
        if p.metodo == Metodo::Post {
            let (lado, q) = p.esperado.unwrap();
            self.ordenes.insert(
                id,
                Orden {
                    simbolo: p.simbolo.clone(),
                    lado,
                    cierre: p.no_abre(),
                    total: lotes(q),
                    hecho: 0,
                    viva: true,
                    precio: p.precio.unwrap_or(100.),
                },
            );
            self.revisar();
            if p.precio.is_none() || p.consulta.contains("timeInForce=IOC") {
                self.llenar(id, false, h);
            } else if d.sacar(1000) < f.parcial {
                self.llenar(id, true, h);
            }
        } else if p.metodo == Metodo::Delete || p.metodo == Metodo::Put {
            if self.limitada
                && p.metodo == Metodo::Delete
                && self.ordenes.get(&id).is_some_and(|o| o.viva)
                && d.sacar(1000) < f.carrera / 4
            {
                self.llenar(id, false, h);
                h.anota(format!("llena antes de retirar {id}"));
                return interpretar(p, 400, r#"{"code":-2011}"#);
            }
            let Some(o) = self.ordenes.get_mut(&id).filter(|o| o.viva) else {
                return interpretar(p, 400, r#"{"code":-2011}"#);
            };
            if p.metodo == Metodo::Delete {
                if d.sacar(1000) < f.carrera {
                    self.llenar(id, true, h);
                }
                self.ordenes.get_mut(&id).unwrap().viva = false;
            } else {
                let nuevo = lotes(p.esperado.unwrap().1);
                if nuevo <= o.hecho {
                    o.viva = false;
                } else {
                    o.total = nuevo;
                    o.precio = p.precio.unwrap();
                }
                self.revisar();
            }
        }
        if error == 1 {
            return Err("perdida tras ejecutar".into());
        }
        let Some(o) = self.ordenes.get(&id) else {
            return interpretar(p, 400, r#"{"code":-2013}"#);
        };
        if o.viva && p.cambio.is_some() {
            Ok(Respuesta::EnLibro(
                cantidad(o.hecho),
                (o.precio, cantidad(o.total)),
            ))
        } else {
            Ok(Respuesta::Parte {
                llenado: cantidad(o.hecho),
                sigue: o.viva,
            })
        }
    }

    fn mercado(
        &mut self,
        m: &mut Motor,
        t: u64,
        f: Fallos,
        d: &mut Dados,
        h: &mut Historia,
        sano: bool,
    ) {
        if d.sacar(1000) < f.corte {
            self.canal = false;
            m.preguntar_todo(t - T);
            h.anota("canal cortado".into());
        } else if sano || d.sacar(3) == 0 {
            self.canal = true;
        }
        for id in self.abiertas().into_keys() {
            if !sano && d.sacar(1000) >= 230 {
                continue;
            }
            let anterior = self.ordenes[&id].aviso(id, t - 1);
            self.llenar(id, d.sacar(1000) < f.parcial, h);
            if self.canal {
                let actual = self.ordenes[&id].aviso(id, t);
                let _ = m.aviso(PREFIJO, &actual);
                if d.sacar(1000) < f.doble {
                    h.anota(format!("aviso duplicado {id}"));
                    let _ = m.aviso(PREFIJO, &actual);
                }
                if d.sacar(1000) < f.inverso {
                    h.anota(format!("aviso anterior {id}"));
                    let _ = m.aviso(PREFIJO, &anterior);
                }
            }
        }
    }

    fn entregar(&mut self, m: &mut Motor, t: u64, h: &mut Historia) {
        self.respuestas.sort_by_key(|r| r.0);
        let n = self.respuestas.partition_point(|r| r.0 <= t);
        for (vence, p, r) in self.respuestas.drain(..n) {
            h.anota(format!("{} acuse {} {r:?}", vence - T, p.id));
            if r.as_ref().is_err_and(|e| e.starts_with("orden HTTP 429,")) {
                let _ = self.puerta.cabeceras(
                    429,
                    &reqwest::header::HeaderMap::new(),
                    ORDEN,
                    vence - T,
                );
            }
            m.respuesta(&p, r, vence - T);
        }
    }
    fn coinciden(&self, m: &Motor) {
        assert_eq!(m.registro.pendientes, self.abiertas(), "R6 diario");
        assert_eq!(
            m.seguimiento.keys().copied().collect::<Vec<_>>(),
            self.abiertas().into_keys().collect::<Vec<_>>(),
            "R6 seguimiento"
        );
        let c = self.cuenta();
        let comun = oido::abre(&m.comun);
        assert_eq!(comun.fotos[0].posiciones, c.posiciones, "R6 cuenta");
        assert_eq!(comun.fotos[0].patrimonio, c.patrimonio, "R6 saldo");
        if let Some(r) = &m.ronda {
            for (i, s) in r.nombres.iter().enumerate() {
                assert_eq!(
                    lotes(r.mesa.posicion(i)),
                    self.posiciones.get(s).copied().unwrap_or(0),
                    "R6 mesa {s}"
                );
            }
        }
    }
}

fn configurar(m: &Motor) {
    let mut c = oido::abre(&m.comun);
    c.tope = Some(TOPE);
    c.fotos = vec![Cuenta::default()];
}

fn camino(semilla: u64, h: &mut Historia) {
    if semilla == 2 && std::env::var_os("AZAR_SANO").is_none() {
        testigo(h);
        h.paso = 0;
    }
    let mut d = Dados(semilla);
    let mut b = Plaza::nueva();
    let mut m = motor();
    configurar(&m);
    b.limitada = true;
    let mut otro = motor();
    otro.indice = 1;
    otro.comun = Arc::clone(&m.comun);
    {
        let mut comun = oido::abre(&m.comun);
        comun.oscuras = Some(OSCURAS);
        comun.fotos = vec![cuenta(0., INICIO); 2];
    }
    let mut bolsa = Plaza::nueva();
    bolsa.limitada = true;
    super::por_canal::armar(&mut otro, OTRO);
    let q = 0.1 + cantidad((semilla % 101) as i64);
    let p = super::por_canal::decidir_en(&mut otro, T, &bolsa.cuenta(), &[(OTRO, q)]).remove(0);
    let r = bolsa.ejecutar(&p, T, Fallos::default(), &mut d, h);
    otro.respuesta(&p, r, 0);
    b.otra = Some(Box::new(bolsa));
    let reinicio = 1 + d.sacar(198) as usize;
    let reglas: Mapa<Reglas> = SIMBOLOS
        .into_iter()
        .map(|s| (s.into(), reglas_prueba()))
        .collect();
    let mut meta = objetivo();
    meta.pesos.insert(SIMBOLOS[1].into(), (0.1, 100.));
    let mut t = T;
    let mut alto = false;
    let mut ofrecer = true;
    let mut comparado = false;
    let mut escritos = Vec::new();

    if semilla % 300 == 1 {
        rafaga(h);
    }
    let sano = semilla % 300 == 1 || std::env::var_os("AZAR_SANO").is_some();
    // Veinticuatro pulsos de cinco segundos sin fallos y luego salida forzosa.
    for i in 0..=PASOS + 24 + 420 {
        h.paso = i;
        let recuperando = i >= PASOS;
        let f = if sano || recuperando {
            Fallos::default()
        } else {
            MIXTOS
        };
        if i > 0 {
            t += if i > PASOS { 5000 } else { 50 + d.sacar(1951) };
        }
        if i == reinicio {
            h.anota(format!("reinicio a {} ms", t - T));
            b.respuestas.clear();
            drop(m);
            m = Motor::nuevo(serde_json::from_slice(&escritos).unwrap(), t);
            m.comun = Arc::clone(&otro.comun);
            {
                let mut comun = oido::abre(&m.comun);
                comun.fotos[0] = Cuenta::default();
                for s in SIMBOLOS {
                    comun.reservas.remove(s);
                }
            }
            m.confirmar(&b.abiertas(), t).unwrap();
        }
        b.entregar(&mut m, t, h);
        let anterior = b.cuenta();
        if i == 1 + (semilla % 100) as usize {
            let otra = b.otra.as_mut().unwrap();
            if otra.ordenes[&p.id].viva {
                otra.llenar(p.id, false, h);
                let _ = otro.aviso(PREFIJO, &otra.ordenes[&p.id].aviso(p.id, t));
            }
            assert!(otra.abiertas().is_empty());
            let mut comun = oido::abre(&otro.comun);
            comun.fotos[1] = otra.cuenta();
            assert!(!comun.reservas.contains_key(OTRO));
        }
        b.mercado(&mut m, t, f, &mut d, h, recuperando);
        if m.revisar_abiertas() {
            m.confirmar(&b.abiertas(), t).unwrap();
        }
        // La cuenta se lee después de revisar las órdenes, como en el lazo de verdad
        m.resueltas.clear();
        if i == 160 && !sano {
            match semilla % 4 {
                0 => b.saldo = 940.,
                1 => alto = true,
                2 => m.registro.diario.liquidando = true,
                _ => {}
            }
        }
        alto |= comparado;
        if alto {
            m.impedir_vuelta();
            m.registro.diario.liquidando = true;
        }
        if !recuperando && i % 12 == 0 && i != 0 {
            ofrecer = d.sacar(4) != 0;
            for peso in meta.pesos.values_mut() {
                peso.0 = if d.sacar(2) == 0 { 0.1 } else { -0.1 };
            }
        }
        if recuperando {
            // El último minuto se deja de emitir señal para que no nazca una
            // orden justo en el instante en que se compara la foto.
            ofrecer = i < PASOS + 12;
        }
        meta.ultima = corte(t);
        let atraso =
            !sano && !recuperando && i % 11 == 3 && anterior.posiciones != b.cuenta().posiciones;
        let c = if atraso { anterior } else { b.cuenta() };
        if i >= PASOS + 24 && !comparado && !c.posiciones.is_empty() && !alto {
            // Reconstruir la mesa sin pedir exposición adicional.
            meta.pesos = c
                .posiciones
                .iter()
                .map(|(s, q)| (s.clone(), (*q * 100. / c.patrimonio, 100.)))
                .collect();
            ofrecer = true;
        }
        m.contrastar_cuenta = atraso;
        let vieja = !recuperando && !sano && i % 17 == 4;
        for s in SIMBOLOS {
            super::por_canal::armar(&mut m, s);
        }
        let mut libros = libro(t);
        libros.insert(SIMBOLOS[1].into(), libros[S]);
        {
            let mut comun = oido::abre(&m.comun);
            comun.marcas.insert(OTRO.into(), (t, 100.));
            for s in SIMBOLOS {
                let hora = if vieja && s == S { t - 60001 } else { t };
                comun.marcas.insert(s.into(), (hora, 100.));
            }
        }
        let bloqueada = alto
            || b.saldo < 950.
            || m.registro.diario.frenada
            || (m.registro.diario.liquidando && !m.a_cero(Some(&c)));
        // El lazo de producción sale antes de decidir con ALTO y cuenta vacía.
        let fin = alto && m.a_cero(Some(&c));
        let pedidos = m
            .decidir(Foto {
                ahora: t,
                cuenta: Some(&c),
                objetivo: (ofrecer && !fin).then_some(&meta),
                reglas: &reglas,
                libros: &libros,
                referencia: Some((dia_utc(T), INICIO)),
                confiable: !atraso,
            })
            .unwrap();
        // El único punto de caída está después de persistir y antes de recibir respuestas.
        if i + 1 == reinicio {
            escritos = serde_json::to_vec(&m.registro).unwrap();
        }
        if i == PASOS + 24 && !alto && !m.registro.diario.frenada && !m.registro.diario.liquidando {
            h.anota(format!("120 s sanos, posiciones {:?}", c.posiciones));
        }
        let primera_tanda = pedidos.len();
        for p in pedidos {
            h.anota(format!(
                "decisión {} {:?} {} {:?}",
                p.id, p.metodo, p.simbolo, p.esperado
            ));
            assert!(
                p.no_abre()
                    || !(bloqueada || m.registro.diario.frenada || m.registro.diario.liquidando),
                "R4 entrada {}",
                p.id
            );
            if p.metodo == Metodo::Post {
                assert!(b.usados.insert(p.id), "R5 id {}", p.id);
            }
            let demora = if d.sacar(1000) < f.demora {
                50 + d.sacar(59951)
            } else {
                50
            };
            assert!(
                p.no_abre() || !atraso && !(vieja && p.simbolo == S),
                "R10 foto o marca atrasada"
            );
            let r = b.ejecutar(&p, t, f, &mut d, h);
            b.respuestas.push((t + demora, p, r));
        }
        b.revisar();
        if i == 0 && sano {
            assert!(primera_tanda > 0, "control sano sin órdenes");
        }
        // Tras un 429 un cierre puede esperar su turno y salir en este mismo pulso: se compara en el primero sin nada en camino.
        let quieto = b.respuestas.is_empty() || i == PASOS + 48;
        if i >= PASOS + 24 && !comparado && quieto {
            b.coinciden(&m);
            comparado = true;
        } else if comparado && m.a_cero(Some(&b.cuenta())) && b.abiertas().is_empty() {
            b.coinciden(&m);
            assert!(b.posiciones.values().all(|&q| q == 0), "R7 posición");
            let otra = b.otra.as_mut().unwrap();
            otro.resueltas.clear();
            let mut cierres = Vec::new();
            otro.liquidar(
                t,
                &otra.cuenta(),
                &Mapa::from([(OTRO.into(), reglas_prueba())]),
                &mut cierres,
            )
            .unwrap();
            for cierre in cierres {
                assert!(cierre.no_abre());
                let r = otra.ejecutar(&cierre, t, Fallos::default(), &mut d, h);
                otro.respuesta(&cierre, r, t - T);
            }
            assert!(
                otra.posiciones.values().all(|&q| q == 0),
                "R7 segundo motor"
            );
            return;
        }
    }
    panic!(
        "R7 liquidación incompleta {:?} {:?}",
        b.posiciones,
        b.abiertas()
    );
}

// Testigo reproducible para la carrera que más fácilmente queda oculta por una
// lectura posterior de la cuenta. Mismo orden que en el lazo, sin dormir.
fn testigo(h: &mut Historia) {
    let mut m = motor();
    let mut b = Plaza::nueva();
    let mut d = Dados(2);
    let sano = Fallos::default();
    let p = primero(&mut m);
    assert!(b.usados.insert(p.id));
    let r = b.ejecutar(
        &p,
        T,
        Fallos {
            parcial: 1000,
            ..sano
        },
        &mut d,
        h,
    );
    m.respuesta(&p, r, 50);
    h.paso = 1;
    b.saldo = 940.;
    let quitar = unico(
        paso(&mut m, T + 1000, &b.cuenta(), Some(&objetivo())),
        Metodo::Delete,
    );
    let r = b.ejecutar(
        &quitar,
        T + 1000,
        Fallos {
            carrera: 1000,
            ..sano
        },
        &mut d,
        h,
    );
    m.respuesta(&quitar, r, 1050);
    let cantidad_real = b.posiciones[S];
    assert!(cantidad_real > 0 && b.abiertas().is_empty());
    h.paso = 2;
    let salida = paso(&mut m, T + 2000, &b.cuenta(), Some(&objetivo()));
    for p in salida {
        h.anota(format!("con freno {:?} {}", p.metodo, p.id));
        assert!(p.no_abre(), "R4 freno");
        assert!(b.usados.insert(p.id), "R5 cierre");
        assert_eq!(
            lotes(p.esperado.unwrap().1),
            cantidad_real,
            "R2 cierre tras cruce"
        );
        let r = b.ejecutar(&p, T + 2000, sano, &mut d, h);
        m.respuesta(&p, r, 2050);
    }
    h.paso = 3;
    configurar(&m);
    for k in 1..=24 {
        let t = T + 2000 + 5000 * k;
        m.contrastar_cuenta = false;
        for p in paso(&mut m, t, &b.cuenta(), Some(&objetivo())) {
            assert!(p.no_abre(), "R4 reabrió con freno");
            if p.metodo == Metodo::Post {
                assert!(b.usados.insert(p.id), "R5 reintento");
            }
            let r = b.ejecutar(&p, t, sano, &mut d, h);
            m.respuesta(&p, r, t - T + 50);
        }
    }
    assert_eq!(b.posiciones[S], 0, "R7 quedaron lotes de {cantidad_real}");
    b.coinciden(&m);
}
