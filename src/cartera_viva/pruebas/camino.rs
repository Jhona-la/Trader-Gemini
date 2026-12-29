//! Una conexión sólo queda libre al consumir el cuerpo. El servidor retiene cada
//! respuesta hasta que el ensayo ha visto la petición que le corresponde.
use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};
use tokio::time::{advance, timeout};

struct Llamada {
    conexion: usize,
    linea: String,
    contestar: oneshot::Sender<String>,
}

impl Llamada {
    fn responde(self, cuerpo: Value) {
        self.contestar.send(cuerpo.to_string()).unwrap();
    }
}

type Bandeja = mpsc::UnboundedReceiver<Llamada>;

async fn servidor() -> (Testnet, Bandeja) {
    let escucha = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut b = Testnet::nueva("simulada", "simulado").unwrap();
    b.local = Some(escucha.local_addr().unwrap());
    b.origen_utc.store(T + 6000, Relaxed);
    let info = json!({"symbols":[{"symbol":S}]});
    assert!(b
        .en_usdc
        .set(contrato::EnUsdc::del_catalogo(&info, false).unwrap())
        .is_ok());
    assert!(b.reserva_seis.set(ReservaSeis::default()).is_ok());
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let mut conexion = 0;
        while let Ok((socket, _)) = escucha.accept().await {
            conexion += 1;
            let tx = tx.clone();
            tokio::spawn(async move {
                let mut red = BufReader::new(socket);
                loop {
                    let mut linea = String::new();
                    if !matches!(red.read_line(&mut linea).await, Ok(n) if n>0) {
                        return;
                    }
                    loop {
                        let mut h = String::new();
                        if !matches!(red.read_line(&mut h).await, Ok(n) if n>0) {
                            return;
                        }
                        if h == "\r\n" {
                            break;
                        }
                    }
                    let (contestar, respuesta) = oneshot::channel();
                    if tx
                        .send(Llamada {
                            conexion,
                            linea,
                            contestar,
                        })
                        .is_err()
                    {
                        return;
                    }
                    let Ok(cuerpo) = respuesta.await else { return };
                    let texto = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{cuerpo}",
                        cuerpo.len()
                    );
                    if red.get_mut().write_all(texto.as_bytes()).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    (b, rx)
}

fn parte(id: u64, estado: &str, total: &str, lleno: &str) -> Value {
    json!({"symbol":S,"clientOrderId":format!("{PREFIJO}{id}"),"orderId":12,
        "side":"BUY","origQty":total,"executedQty":lleno,"status":estado})
}

fn camino<'a>(b: &'a Arc<Testnet>, m: &Motor, estado: &'a Path) -> Camino<'a, Testnet> {
    let config = Configuracion {
        estado,
        alto: Path::new("no-hay-alto-en-este-ensayo"),
        ..Default::default()
    };
    Camino {
        b,
        config,
        guardado: m.registro.clone(),
        envios: JoinSet::new(),
        tramo: None,
        libros: libro(b.ahora()),
        lectura: (Instant::now(), b.ahora()),
        precio: None,
        origen: Instant::now(),
    }
}

fn ruta(nombre: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "camino-{}-{nombre}-{:?}.json",
        std::process::id(),
        std::thread::current().id()
    ))
}

// Quitar la línea «if contrastar && !motor.resueltas.is_empty()» de vigilar y la de a_cero: se despide con la foto a cero
// y nunca manda el cierre de las 0,30 que llegaron en medio. La primera lectura ya es un contraste.
#[tokio::test(start_paused = true)]
async fn un_llenado_durante_el_primer_contraste_impide_despedirse() {
    struct Cruce {
        canal: oido::Canal,
        leyendo: tokio::sync::Notify,
        aviso: tokio::sync::Notify,
        veces: Mutex<u32>,
        sale: mpsc::UnboundedSender<(Lado, f64)>,
    }
    impl Bolsa for Cruce {
        fn ahora(&self) -> u64 {
            T
        }
        fn canal(&self) -> Option<&oido::Canal> {
            Some(&self.canal)
        }
        async fn escuchar(self: Arc<Self>, tx: oido::Emisor) {
            self.leyendo.notified().await;
            let lleno = json!({"T":T,"E":T+1,"o":{"s":S,"c":"seis-v1-7","i":17,
                "S":"BUY","q":"0.30","z":"0.30","X":"FILLED"}});
            tx.send(lleno).await.unwrap();
            self.aviso.notify_one();
        }
        async fn cuenta(&self, contrastar: bool) -> Resultado<Cuenta> {
            assert!(contrastar);
            let n = {
                let mut v = self.veces.lock().unwrap();
                *v += 1;
                *v
            };
            if n > 1 {
                return Ok(cuenta(0.30, INICIO));
            }
            self.leyendo.notify_one();
            self.aviso.notified().await;
            Ok(cuenta(0., INICIO))
        }
        async fn datos(&self, _: Dato<'_>) -> Resultado<Value> {
            Ok(json!({}))
        }
        async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
            Ok(contratos())
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            Ok(())
        }
        async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
            assert!(p.no_abre());
            self.sale.send(p.esperado.unwrap()).unwrap();
            std::future::pending().await
        }
    }
    let (sale, mut rx) = mpsc::unbounded_channel();
    let b = Arc::new(Cruce {
        canal: Default::default(),
        leyendo: Default::default(),
        aviso: Default::default(),
        veces: Mutex::new(0),
        sale,
    });
    let mut registro = motor().registro;
    registro.pendientes.insert(7, S.into());
    registro.siguiente = 8;
    let estado = ruta("cruce");
    let config = Configuracion {
        estado: &estado,
        hasta: Some(T),
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    let fin = async {
        let limite = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < limite {
            if let Ok(v) = rx.try_recv() {
                return Some(v);
            }
            advance(Duration::from_millis(50)).await;
            tokio::task::yield_now().await;
        }
        None
    };
    tokio::select! {
        r = vigilar(b, Arc::new(seis_nulo()), registro, config) => panic!("salida prematura: {r:?}"),
        cierre = fin => assert_eq!(cierre, Some((Lado::Venta, 0.30))),
    }
}

// Mientras el reloj está parado, sólo el ensayo adelanta el tiempo, nunca una
// espera de E/S del núcleo. El límite real evita colgar el ensayo si hay una regresión.
async fn sin_adelantar<F: Future>(f: F) -> F::Output {
    let limite = std::time::Instant::now() + Duration::from_secs(2);
    tokio::pin!(f);
    loop {
        tokio::select! {
            biased;
            r = &mut f => return r,
            _ = tokio::task::yield_now() => assert!(std::time::Instant::now() < limite, "falta la respuesta local"),
        }
    }
}

// Si se espera una consulta no sale el cierre. Sin las guardas de vuelo hay más de una por clase.
#[tokio::test(start_paused = true)]
async fn tres_lecturas_colgadas_no_se_duplican_ni_retrasan_la_salida() {
    lecturas_colgadas(false).await;
}

#[tokio::test(start_paused = true)]
async fn relevo_no_espera_los_tramos_ni_liquida() {
    lecturas_colgadas(true).await;
}

async fn lecturas_colgadas(relevo: bool) {
    struct Lenta {
        origen: Instant,
        pulsos: mpsc::UnboundedSender<()>,
        visitas: Mutex<[u32; 4]>,
    }
    impl Bolsa for Lenta {
        fn ahora(&self) -> u64 {
            T + self.origen.elapsed().as_secs() / 16 * PERIODO
        }
        async fn revisar_cupo(&self, _: u64) {
            self.visitas.lock().unwrap()[0] += 1;
            std::future::pending().await
        }
        async fn revisar_marcas(&self) {
            self.visitas.lock().unwrap()[1] += 1;
            std::future::pending().await
        }
        async fn tramos(&self) -> Resultado<Tablas> {
            self.visitas.lock().unwrap()[2] += 1;
            std::future::pending().await
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            self.pulsos.send(()).unwrap();
            Ok(cuenta(0.5, INICIO))
        }
        async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
            assert_eq!(p.esperado, Some((Lado::Venta, 0.5)));
            self.visitas.lock().unwrap()[3] += 1;
            std::future::pending().await
        }
        async fn datos(&self, _: Dato<'_>) -> Resultado<Value> {
            Ok(Value::Null)
        }
        async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
            Ok(contratos())
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            Ok(())
        }
    }
    let (pulsos, mut rx) = mpsc::unbounded_channel();
    let b = Arc::new(Lenta {
        origen: Instant::now(),
        pulsos,
        visitas: Mutex::default(),
    });
    let estado = ruta("colgadas");
    let config = Configuracion {
        estado: &estado,
        hasta: Some(if relevo { T + 2 * PERIODO } else { T }),
        relevo,
        tope: Some(2.),
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    let vigia = vigilar(b.clone(), Arc::new(seis_nulo()), motor().registro, config);
    if relevo {
        let r = timeout(Duration::from_secs(45), vigia)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(r.diario.relevo.unwrap()[S], 0.5);
        assert_eq!(*b.visitas.lock().unwrap(), [1, 1, 1, 0]);
        return;
    }
    let guion = async {
        sin_adelantar(rx.recv()).await.unwrap();
        // El cierre sale sin que pase ni un milisegundo: con algo abierto no se espera a los primeros tramos
        let sale = async {
            while b.visitas.lock().unwrap()[3] == 0 {
                tokio::task::yield_now().await;
            }
        };
        sin_adelantar(sale).await;
        for _ in 0..3 {
            advance(Duration::from_secs(16)).await;
            sin_adelantar(rx.recv()).await.unwrap();
        }
        tokio::task::yield_now().await;
        assert_eq!(*b.visitas.lock().unwrap(), [1, 1, 1, 1]);
    };
    tokio::select! {
        r = vigia => panic!("se fue con una posición: {r:?}"),
        _ = guion => {}
    }
}

// Sin esperarlos, el primer reparto salía como con cinco veces. Sin repetir al minuto, un fallo dejaba una hora sin tramos. Sin
// volver a pedir, los de la hora anterior valían toda la siguiente.
#[tokio::test(start_paused = true)]
async fn los_tramos_que_fallan_o_llegan_tarde_se_vuelven_a_pedir() {
    struct Lenta {
        origen: Instant,
        salta: AtomicU64,
        pulsos: mpsc::UnboundedSender<()>,
        visitas: AtomicU64,
        calculos: AtomicU64,
        suelta: tokio::sync::Notify,
    }
    impl Bolsa for Lenta {
        fn ahora(&self) -> u64 {
            T + self.origen.elapsed().as_millis() as u64 + self.salta.load(Relaxed)
        }
        async fn tramos(&self) -> Resultado<Tablas> {
            let van = self.visitas.fetch_add(1, Relaxed);
            if van < 2 {
                self.suelta.notified().await;
            }
            if van == 0 {
                return Err("503".into());
            }
            tramos_simulados([S.to_owned()], 20, 1e9)
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            self.pulsos.send(()).unwrap();
            Ok(cuenta(0., INICIO))
        }
        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            unreachable!()
        }
        async fn datos(&self, d: Dato<'_>) -> Resultado<Value> {
            // Sin objetivo ni órdenes, los libros sólo los pide el cálculo
            self.calculos
                .fetch_add(u64::from(matches!(d, Dato::Libros)), Relaxed);
            Ok(Value::Null)
        }
        async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
            Ok(contratos())
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            Ok(())
        }
    }
    let (pulsos, mut rx) = mpsc::unbounded_channel();
    let b = Arc::new(Lenta {
        origen: Instant::now(),
        salta: AtomicU64::new(0),
        pulsos,
        visitas: AtomicU64::new(0),
        calculos: AtomicU64::new(0),
        suelta: tokio::sync::Notify::new(),
    });
    let estado = ruta("tramos");
    let config = Configuracion {
        estado: &estado,
        tope: Some(2.),
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    let vigia = vigilar(b.clone(), Arc::new(seis_nulo()), motor().registro, config);
    let guion = async {
        let mut pasan = async |ms: u64, veces: usize| {
            for _ in 0..veces {
                advance(Duration::from_millis(ms)).await;
                // El disco va en otro hilo y no entiende de este reloj
                let fin = std::time::Instant::now() + Duration::from_millis(2);
                while std::time::Instant::now() < fin {
                    tokio::task::yield_now().await;
                }
                while rx.try_recv().is_ok() {}
            }
            (b.visitas.load(Relaxed), b.calculos.load(Relaxed) > 0)
        };
        assert_eq!(pasan(100, 8).await, (1, false));
        assert_eq!(pasan(100, 30).await, (1, true));
        b.suelta.notify_one();
        assert_eq!(pasan(1000, 50).await.0, 1);
        assert_eq!(pasan(1000, 80).await.0, 2);
        // Cambia el periodo con la segunda en camino: llega, y se piden los de ahora
        b.salta.store(PERIODO, Relaxed);
        assert_eq!(pasan(1000, 65).await.0, 2);
        b.suelta.notify_one();
        assert_eq!(pasan(1000, 65).await.0, 3);
        assert_eq!(pasan(1000, 130).await.0, 3);
    };
    tokio::select! {
        r = vigia => panic!("se fue: {r:?}"),
        _ = guion => {}
    }
}

// Al cruzar de ciclo el segundo motor no puede duplicar una consulta que todavía no contestó.
#[tokio::test]
async fn dos_motores_comparten_la_peticion_en_curso() {
    let (b, mut red) = servidor().await;
    let (b, mut otra) = b.en_dos().unwrap();
    otra.local = b.local;
    otra.origen_utc.store(b.ahora(), Relaxed);
    let info = json!({"symbols":[{"symbol":"OTRAUSDT"}]});
    assert!(otra
        .en_usdc
        .set(contrato::EnUsdc::del_catalogo(&info, false).unwrap())
        .is_ok());
    for motor in [&b, &otra] {
        motor
            .de_bolsa
            .set(BTreeSet::from(["OTRAUSDT".into()]))
            .unwrap();
    }
    let t = T + 10_000;
    let guion = async {
        let (uno, dos, _) = tokio::join!(biased; b.tramos(), otra.tramos(), async {
            let p = red.recv().await.unwrap();
            assert!(p.linea.contains(TRAMOS));
            let fila = |s: &str| json!({"symbol":s,"brackets":[{"notionalFloor":0,"notionalCap":100.,
                "initialLeverage":5,"maintMarginRatio":0.01,"cum":0}]});
            p.responde(json!([fila(S), fila("OTRAUSDT")]));
        });
        let (uno, dos) = (uno.unwrap(), dos.unwrap());
        assert_eq!((uno.len(), dos.len()), (1, 1));
        assert!(uno.contains_key(S) && dos.contains_key("OTRAUSDT"));
        tokio::join!(biased; b.revisar_cupo(t), otra.revisar_cupo(t + cupo::CICLO_MS), async {
            let p = red.recv().await.unwrap();
            assert!(p.linea.contains(ESTADO_API));
            p.responde(json!({"indicators":{}}));
        });
        assert!(red.try_recv().is_err());
    };
    timeout(Duration::from_secs(3), guion).await.unwrap();
}

// 1. Quitar la línea que marca RED[2] justo antes de envio.send() deja sin tramo de red.
#[tokio::test(start_paused = true)]
async fn cinco_momentos_separan_red_y_cola_y_se_vacian_una_vez() {
    let (b, mut red) = servidor().await;
    let b = Arc::new(b);
    let mut m = motor();
    let estado = ruta("reloj");
    let mut c = camino(&b, &m, &estado);
    let mut viajes = Vec::new();
    for (i, ms) in [3, 17, 5].into_iter().enumerate() {
        c.precio = (i != 1).then(|| Instant::now() - Duration::from_millis(2));
        c.mandar(&mut m, vec![Pedido::seguimiento(S, 7, true)], b.ahora())
            .await;
        let llamada = sin_adelantar(red.recv()).await.unwrap();
        assert!(llamada.linea.starts_with("DELETE "));
        advance(Duration::from_millis(ms)).await;
        llamada.responde(parte(7, "CANCELED", "0.75", "0"));
        let (_, respuesta, mut marcas) =
            sin_adelantar(c.envios.join_next()).await.unwrap().unwrap();
        assert!(respuesta.is_ok());
        advance(Duration::from_millis(7)).await;
        marcas[4] = Some(Instant::now());
        viajes.push(marcas);
    }
    let linea = resumen(&mut viajes);
    for esperado in [
        "n=3",
        "precio=2000/2000(2)",
        "salida=0/0(3)",
        "red=5000/17000(3)",
        "uso=7000/7000(3)",
        "total=13000/14000(2)",
    ] {
        assert!(linea.contains(esperado), "{linea}");
    }
    assert!(viajes.is_empty() && red.try_recv().is_err());
}

// 2. Volver a 8 en MAX_IDLE_POR_HOST abre 24 conexiones en total.
#[tokio::test]
async fn dos_tandas_de_dieciseis_usan_las_mismas_dieciseis_conexiones() {
    let (b, mut red) = servidor().await;
    let b = Arc::new(b);
    let mut conexiones = BTreeSet::new();
    for _ in 0..2 {
        let mut envios = JoinSet::new();
        for id in 1..=16 {
            let b = b.clone();
            envios.spawn(async move { b.orden(&Pedido::cierre(S, 0.75, id, None).unwrap()).await });
        }
        let mut tanda = Vec::new();
        for _ in 0..16 {
            let llamada = timeout(Duration::from_secs(2), red.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(llamada.linea.starts_with("POST /fapi/v1/order?"));
            conexiones.insert(llamada.conexion);
            tanda.push(llamada);
        }
        // La barrera impide que una sola conexión sirva toda la tanda.
        for llamada in tanda {
            let id = llamada
                .linea
                .split("seis-v1-")
                .nth(1)
                .unwrap()
                .split(['&', ' '])
                .next()
                .unwrap()
                .parse()
                .unwrap();
            let mut fila = parte(id, "FILLED", "0.75", "0.75");
            fila["side"] = json!("SELL");
            llamada.responde(fila);
        }
        while let Some(r) = envios.join_next().await {
            assert!(r.unwrap().is_ok());
        }
        assert_eq!(conexiones.len(), 16);
    }
}

struct Plaza {
    b: Testnet,
    privado: mpsc::UnboundedSender<oido::Emisor>,
    posicion: Mutex<f64>,
    pulsos: mpsc::UnboundedSender<Instant>,
    acuses: mpsc::UnboundedSender<()>,
}

impl Bolsa for Plaza {
    fn canal(&self) -> Option<&oido::Canal> {
        self.b.canal()
    }
    async fn escuchar(self: Arc<Self>, tx: oido::Emisor) {
        self.privado.send(tx).unwrap();
    }
    fn ahora(&self) -> u64 {
        self.b.ahora()
    }
    async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
        Ok(contratos())
    }
    async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
        match dato {
            Dato::Hora => Ok(json!({})),
            Dato::Libros => {
                let venta = if self.b.origen.elapsed().as_secs() < 16 {
                    "100.10"
                } else {
                    "100.25"
                };
                Ok(json!([{"symbol":S,"bidPrice":"100","askPrice":venta}]))
            }
            _ => Err("lectura inesperada".into()),
        }
    }
    async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
        self.pulsos.send(Instant::now()).unwrap();
        Ok(cuenta(*self.posicion.lock().unwrap(), INICIO))
    }
    async fn abiertas(&self) -> Resultado<Abiertas> {
        Ok(Abiertas::new())
    }
    async fn reservada(&self) -> Resultado<()> {
        Ok(())
    }
    async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
        let respuesta = self.b.orden(p).await;
        self.acuses.send(()).unwrap();
        respuesta
    }
}

fn dato<'a>(linea: &'a str, nombre: &str) -> &'a str {
    linea
        .split(['?', '&', ' '])
        .find_map(|s| s.strip_prefix(nombre))
        .unwrap()
}

fn venta(id: u64, estado: &str, total: &str, lleno: &str) -> Value {
    let mut v = parte(id, estado, total, lleno);
    v["side"] = json!("SELL");
    v["type"] = json!("LIMIT");
    v["timeInForce"] = json!("GTX");
    v["positionSide"] = json!("LONG");
    v["price"] = json!("100.10");
    v
}

// 3. Quitar la línea que lanza sólo la reposición,
// «if !lote.is_empty() { camino.mandar(...) }» de esperar.
// El ensayo usa vigilar, la mesa, el gobernador y el adaptador HTTP sin tocar un reloj de pared.
#[tokio::test(start_paused = true)]
async fn cancelada_a_los_cinco_ms_se_repone_antes_de_veinte_una_sola_vez() {
    for canal_primero in [None, Some(false), Some(true)] {
        doble_acuse(canal_primero).await;
    }
}

// Sin olvidar el identificador terminal en aviso o respuesta, no sale exactamente una reposición.
async fn doble_acuse(canal_primero: Option<bool>) {
    let (mut b, mut red) = servidor().await;
    b.canal = canal_primero.map(|_| oido::Canal::default());
    let (privado, mut escucha) = mpsc::unbounded_channel();
    let (pulsos, mut vueltas) = mpsc::unbounded_channel();
    let (acuses, mut termina) = mpsc::unbounded_channel();
    let b = Arc::new(Plaza {
        b,
        pulsos,
        acuses,
        privado,
        posicion: Mutex::new(0.75),
    });
    let estado = ruta(match canal_primero {
        None => "reponer",
        Some(true) => "primero-canal",
        Some(false) => "primero-http",
    });
    let config = Configuracion {
        estado: &estado,
        alto: &estado.with_extension("alto"),
        hasta: Some(T + 2 * MINUTO_MS),
        recoge: 5,
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    let vigia = vigilar(b.clone(), Arc::new(seis_nulo()), motor().registro, config);
    let guion = async {
        sin_adelantar(vueltas.recv()).await.unwrap();
        advance(Duration::from_secs(1)).await;
        sin_adelantar(vueltas.recv()).await.unwrap();
        let alta = sin_adelantar(red.recv()).await.unwrap();
        assert!(alta.linea.starts_with("POST ") && alta.linea.contains("price=100.10"));
        let id = dato(&alta.linea, "newClientOrderId=seis-v1-")
            .parse()
            .unwrap();
        // Se pierde el primer acuse. Así el cambio necesita confirmar con GET y
        // retirar también cuando está habilitado el PUT (no puede mover a ciegas).
        alta.responde(json!({}));
        sin_adelantar(termina.recv()).await.unwrap();
        advance(Duration::from_secs(16)).await;
        sin_adelantar(vueltas.recv()).await.unwrap();
        let consulta = sin_adelantar(red.recv()).await.unwrap();
        assert!(consulta.linea.starts_with("GET "));
        consulta.responde(venta(id, "NEW", "0.75", "0"));
        sin_adelantar(termina.recv()).await.unwrap();
        advance(Duration::from_secs(1)).await;
        let pulso = sin_adelantar(vueltas.recv()).await.unwrap();
        let quitar = sin_adelantar(red.recv()).await.unwrap();
        assert!(quitar.linea.starts_with("DELETE "));
        advance(Duration::from_millis(5)).await;
        assert_eq!(pulso.elapsed(), Duration::from_millis(5));
        let tx = if canal_primero.is_some() {
            Some(sin_adelantar(escucha.recv()).await.unwrap())
        } else {
            None
        };
        let aviso = json!({"e":"ORDER_TRADE_UPDATE", "T":T+24_005, "E":T+24_006,
            "o":{"s":S,"c":format!("{PREFIJO}{id}"),"i":12,"S":"SELL","q":"0.75",
            "z":"0.15","X":"CANCELED","ps":"LONG"}});
        if canal_primero.is_some() {
            *b.posicion.lock().unwrap() = 0.60;
        }
        let acuse = venta(id, "CANCELED", "0.75", "0.15");
        // Se entrega la segunda copia cuando la primera ya llevó el nuevo POST al cable.
        let nueva = if canal_primero == Some(true) {
            tx.unwrap().send(aviso).await.unwrap();
            let nueva = sin_adelantar(red.recv()).await.unwrap();
            quitar.responde(acuse);
            sin_adelantar(termina.recv()).await.unwrap();
            nueva
        } else {
            quitar.responde(acuse);
            sin_adelantar(termina.recv()).await.unwrap();
            let nueva = sin_adelantar(red.recv()).await.unwrap();
            if let Some(tx) = tx {
                tx.send(aviso).await.unwrap();
            }
            nueva
        };
        assert!(pulso.elapsed() < Duration::from_millis(20));
        assert!(
            vueltas.try_recv().is_err(),
            "el acuse repitió la lectura de cuenta"
        );
        assert!(nueva.linea.starts_with("POST ") && nueva.linea.contains("quantity=0.600"));
        assert_eq!(dato(&nueva.linea, "price="), "100.25");
        assert_eq!(
            dato(&nueva.linea, "newClientOrderId=seis-v1-"),
            (id + 1).to_string()
        );
        nueva.responde(venta(id + 1, "NEW", "0.60", "0"));
        sin_adelantar(termina.recv()).await.unwrap();
        advance(Duration::from_secs(1)).await;
        sin_adelantar(vueltas.recv()).await.unwrap();
        advance(Duration::from_secs(1)).await;
        sin_adelantar(vueltas.recv()).await.unwrap();
        assert!(red.try_recv().is_err() && termina.try_recv().is_err());
        let diario = Registro::leer(&estado, "prueba".into()).unwrap();
        assert_eq!(diario.siguiente, id + 2);
        assert_eq!(diario.pendientes, Abiertas::from([(id + 1, S.into())]));
    };
    tokio::select! {
        biased;
        r=vigia=>panic!("vigilar terminó antes del ensayo: {r:?}"),
        _=guion=>{}
    }
}

// Sin caducidad para el cierre LIMIT, una reposición dormida cotiza con más de cinco segundos.
#[test]
fn caduca_el_precio_del_cierre_pero_no_la_salida_a_mercado() {
    let limite = Pedido::de_mesa(
        S,
        Mandato::Poner {
            moneda: 0,
            id: 7,
            lado: Lado::Venta,
            cantidad: 0.5,
            precio: 101.,
            solo_reduce: true,
        },
        Some(reglas_prueba()),
    )
    .unwrap();
    let dato = Some(libro(T)[S]);
    assert!(limite.puede_salir(T + 4000, T + 5000, dato));
    assert!(!limite.puede_salir(T + 4000, T + 5001, dato));
    assert!(Pedido::cierre(S, 0.5, 8, None)
        .unwrap()
        .puede_salir(T, T + 5001, None));
}

// Si un límite viejo inicia la calma de una orden real, el cierre fresco de un ms después no sale.
#[test]
fn una_salida_retenida_localmente_no_empieza_la_calma() {
    let mut m = motor();
    let c = cuenta(0.75, INICIO);
    let o = de_bolsa(Mapa::new());
    let p = paso(&mut m, T, &c, Some(&o)).remove(0);
    assert!(p.no_abre() && p.precio.is_some());
    m.respuesta(&p, Ok(Respuesta::SinTurno), 1);
    assert_eq!(paso(&mut m, T + 1, &c, Some(&o)).len(), 1);
}

// Sin el control justo antes de enviar, una petición ya preparada sale pasada de hora.
#[tokio::test(start_paused = true)]
async fn un_nanosegundo_pasado_el_limite_impide_el_envio_http() {
    let (b, mut red) = servidor().await;
    let p = primero(&mut motor());
    let vence = Instant::now();
    advance(Duration::from_nanos(1)).await;
    tokio::select! {
        r = VENCE_LIBRO.scope(vence, b.orden(&p)) => assert_eq!(r, Ok(Respuesta::SinTurno)),
        _ = red.recv() => panic!("la cotización ya había caducado"),
    }
}

// Sin volver a mirar ALTO tras guardar, o sin el reloj monotónico, el POST llega a la red.
#[tokio::test(start_paused = true)]
async fn el_disco_no_prolonga_el_libro_ni_el_permiso_de_abrir() {
    for alto in [false, true] {
        let (b, mut red) = servidor().await;
        let b = Arc::new(b);
        let estado = ruta(if alto {
            "alto-al-guardar"
        } else {
            "reloj-corregido"
        });
        let mut m = motor();
        let mut c = camino(&b, &m, &estado);
        let alta = primero(&mut m);
        let t = b.ahora();
        if alto {
            c.config.alto = &estado; // aparece justo cuando se escribe el diario
        } else {
            advance(Duration::from_secs(5) + Duration::from_nanos(1)).await;
            b.origen_utc.fetch_sub(5000, Relaxed);
            assert_eq!(b.ahora(), t);
        }
        c.mandar(&mut m, vec![alta], t).await;
        tokio::select! {
            r = c.envios.join_next() => {
                let (p, respuesta, _) = r.unwrap().unwrap();
                assert_eq!(respuesta, Ok(Respuesta::SinTurno));
                m.respuesta(&p, respuesta, 6000);
                assert!(m.registro.pendientes.is_empty());
            }
            _ = red.recv() => panic!("alta fuera de plazo"),
        }
    }
}

// Con la cuenta muda sólo sale lo que cierra: una compra que ya estaba decidida no llega a la red.
#[tokio::test(start_paused = true)]
async fn sin_cuenta_una_compra_no_sale() {
    for sin_cuenta in [true, false] {
        let (b, mut red) = servidor().await;
        let b = Arc::new(b);
        let estado = ruta("cuenta-muda");
        let mut m = motor();
        let mut c = camino(&b, &m, &estado);
        let alta = primero(&mut m);
        c.mandar_lote(&mut m, vec![alta], b.ahora(), sin_cuenta)
            .await;
        tokio::select! {
            r = c.envios.join_next() => {
                assert!(sin_cuenta);
                assert_eq!(r.unwrap().unwrap().1, Ok(Respuesta::SinTurno));
            }
            a = red.recv() => {
                assert!(!sin_cuenta);
                assert!(a.unwrap().linea.starts_with("POST /fapi/v1/order"));
            }
        }
    }
}

// Sin separar notional de las cantidades, se pierde la posición que se quería cerrar.
#[test]
fn sin_marca_en_v3_se_conserva_la_cantidad_de_salida() {
    let mut c = cuenta(-0.5, 50.);
    let datos = json!({"totalMaintMargin":"1","totalInitialMargin":"10","positions":[
        {"symbol":S,"positionAmt":"-0.5","initialMargin":"10"}]});
    c.margenes(&datos, true).unwrap();
    assert!(!c.marcas.contains_key(S));
    let cierre = paso(&mut motor(), T, &c, None);
    assert_eq!(cierre[0].esperado, Some((Lado::Compra, 0.5)));
}

// 4. Quitar «cuenta.techos = techos» pierde el límite del contrato sin posición.
#[tokio::test]
async fn v3_conserva_los_frenos_de_v2_y_admite_una_cuenta_plana() {
    let (mut b, mut red) = servidor().await;
    b.papel = Papel::Bolsa;
    b.de_bolsa.set(BTreeSet::from([S.into()])).unwrap();
    let coste = Peticion::privada(Metodo::Get, BREVE, String::new())
        .unwrap()
        .coste;
    assert_eq!((coste.peso, coste.ordenes), (5, 0));
    let guion = async {
        let fila = json!({"symbol":S,"positionSide":"SHORT","positionAmt":"0","entryPrice":"0",
            "initialMargin":"0","leverage":"3","maxNotional":"47","unrealizedProfit":"0","updateTime":T});
        let mut foto = json!({"assets":[{"asset":"USDT","walletBalance":"100","unrealizedProfit":"0"}],
            "multiAssetsMargin":true,"totalMaintMargin":"0","totalInitialMargin":"0","positions":[fila.clone()]});
        let a = red.recv().await.unwrap();
        assert!(a.linea.starts_with("GET /fapi/v2/account"));
        a.responde(foto.clone());
        let r = red.recv().await.unwrap();
        assert!(r.linea.starts_with("GET /fapi/v2/positionRisk"));
        r.responde(json!([fila]));
        foto.as_object_mut().unwrap().remove("multiAssetsMargin");
        foto["positions"] = json!([{"symbol":S,"positionSide":"SHORT","positionAmt":"-2",
            "notional":"-204","unrealizedProfit":"-4","initialMargin":"8"}]);
        foto["assets"][0]["unrealizedProfit"] = json!("-4");
        foto["totalMaintMargin"] = json!("49");
        foto["totalInitialMargin"] = json!("13");
        for n in 0..3 {
            if n == 1 {
                foto["positions"] = json!([]);
            }
            if n == 2 {
                foto.as_object_mut().unwrap().remove("totalMaintMargin");
            }
            let llamada = red.recv().await.unwrap();
            assert!(llamada.linea.starts_with("GET /fapi/v3/account"));
            llamada.responde(foto.clone());
        }
    };
    let comprobar = async {
        b.cuenta(true).await.unwrap();
        let c = b.cuenta(false).await.unwrap();
        assert_eq!((c.patrimonio, c.ajeno, c.iniciales[S]), (96., 5., 8.));
        assert_eq!((c.marcas[S], c.techos[S], c.palancas[S]), (102., 47., 3));
        assert!(c.frena(0., T));
        let plana = b.cuenta(false).await.unwrap();
        assert!(plana.posiciones.is_empty());
        let vacia = json!({"assets":[{"asset":"USDT","walletBalance":"1","unrealizedProfit":"0"}],
            "positions":[]})
        .to_string();
        assert!(leer_cuenta(&vacia, &ReservaSeis::default(), false).is_err());
        assert!(leer_cuenta(&vacia, &ReservaSeis::default(), true).is_ok());
        assert_eq!((plana.techos[S], plana.palancas[S]), (47., 3));
        assert!(b.cuenta(false).await.is_err());
    };
    timeout(Duration::from_secs(3), async {
        tokio::join!(guion, comprobar);
    })
    .await
    .unwrap();
    assert!(red.try_recv().is_err());
}

// 5. Quitar «cierres.into_iter().for_each(&mut lanzar)» hace vencer la espera.
// El único trabajador de disco se libera sólo después de observar el cierre.
#[test]
fn el_cierre_sale_con_el_disco_ocupado_y_el_alta_exige_diario() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    rt.block_on(comprobar_diario());
}

async fn comprobar_diario() {
    let (b, mut red) = servidor().await;
    let b = Arc::new(b);
    let estado = ruta("mixta");
    let mut m = motor();
    let mut c = camino(&b, &m, &estado);
    let alta = primero(&mut m);
    let cierre = Pedido::cierre("ETHUSDT", 0.5, 8, None).unwrap();
    let (libera, espera) = std::sync::mpsc::channel::<()>();
    let (ocupado, inicio) = oneshot::channel();
    let disco = tokio::task::spawn_blocking(move || {
        let _ = ocupado.send(());
        let _ = espera.recv_timeout(Duration::from_secs(4));
    });
    inicio.await.unwrap();
    let enviar = c.mandar(&mut m, vec![alta, cierre], b.ahora());
    let comprobar = async {
        let venta = timeout(Duration::from_secs(1), red.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(venta.linea.contains("symbol=ETHUSDT") && venta.linea.contains("side=SELL"));
        assert!(!estado.exists() && red.try_recv().is_err());
        venta.responde(json!({"symbol":"ETHUSDT","clientOrderId":"seis-v1-8",
                    "orderId":99,"side":"SELL","origQty":"0.5","executedQty":"0.5","status":"FILLED"}));
        libera.send(()).unwrap();
        let compra = timeout(Duration::from_secs(2), red.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(compra.linea.contains("side=BUY"));
        assert_eq!(
            Registro::leer(&estado, "prueba".into()).unwrap().pendientes[&7],
            S
        );
        compra.responde(parte(7, "NEW", "0.75", "0"));
    };
    tokio::join!(enviar, comprobar);
    disco.await.unwrap();
    while let Some(r) = c.envios.join_next().await {
        assert!(r.unwrap().1.is_ok());
    }
    // Una ruta cuyo padre es un archivo hace fallar la escritura real.
    let imposible = estado.join("diario");
    let mut m = motor();
    let mut c = camino(&b, &m, &imposible);
    let alta = primero(&mut m);
    c.mandar(&mut m, vec![alta], b.ahora()).await;
    assert!(m.registro.diario.liquidando && m.seguimiento.is_empty());
    assert!(c.envios.is_empty() && red.try_recv().is_err());
}

// 6. Quitar «.chain(resueltas.values())» de coincide retira la ronda; quitar la condición de resueltas al
// formar otra la forma con una cuenta de antes del llenado.
#[test]
fn un_llenado_mientras_se_lee_la_cuenta_ni_retira_ni_forma_ronda() {
    let lleno = |m: &mut Motor| {
        let p = primero(m);
        let q = p.esperado.unwrap().1;
        let r = Ok(Respuesta::Parte {
            llenado: q,
            sigue: false,
        });
        m.respuesta(&p, r, 0);
        q
    };
    let vieja = cuenta(0.0, INICIO);
    let mut m = motor();
    let q = lleno(&mut m);
    decide(&mut m, T + 1000, &vieja, Some(&objetivo()));
    assert!(m.ronda.is_some() && !m.contrastar_cuenta);
    // La siguiente lectura ya salió después: si tampoco lo trae, hay que mirarlo todo
    paso(&mut m, T + 2000, &vieja, Some(&objetivo()));
    assert!(m.ronda.is_none() && m.contrastar_cuenta);
    // Sin ronda, la cuenta de antes del llenado no sirve para formar otra
    let mut m = motor();
    assert_eq!(lleno(&mut m), q);
    m.ronda = None;
    decide(&mut m, T + 1000, &vieja, Some(&objetivo()));
    assert!(m.ronda.is_none());
    paso(&mut m, T + 2000, &cuenta(q, INICIO), Some(&objetivo()));
    assert!(m.ronda.is_some_and(|r| r.mesa.posicion(0) == q));
}

// 7. Quitar «abiertas.retain» de confirmar adopta una orden que ya acabó, y retira la ronda.
#[test]
fn una_lista_de_abiertas_vieja_no_resucita_lo_resuelto() {
    let mut m = motor();
    let p = primero(&mut m);
    let nada = Ok(Respuesta::Parte {
        llenado: 0.0,
        sigue: false,
    });
    m.respuesta(&p, nada, 0);
    let vieja = Abiertas::from([(p.id, S.into())]);
    m.confirmar(&vieja, T).unwrap();
    assert!(m.ronda.is_some() && m.registro.pendientes.is_empty());
    m.resueltas.clear();
    m.confirmar(&vieja, T).unwrap();
    assert!(m.ronda.is_none() && m.registro.pendientes == vieja);
}

// 8. Poner «if self.ronda...is_none()» sin las paradas en gestionar deja la cuenta de contratos en cero.
#[test]
fn las_paradas_cuentan_en_el_cupo_aunque_no_haya_ronda() {
    let mut m = motor();
    m.protege = true;
    for i in 0..40 {
        let mut a = parada::Seguro::default();
        a.vivas.insert(format!("p{i}"), (-90.0, T));
        m.registro.diario.seguros.insert(format!("B{i:02}USDT"), a);
    }
    m.gestionar(T, &libro(T), false, None).unwrap();
    assert_eq!(oido::abre(&m.comun).cupo.vivas[0].len(), 40);
}

// 9. Mandar línea a línea necesita una escritura del diario por orden: aquí el disco sólo da una.
#[test]
fn las_que_contestan_juntas_se_reponen_con_una_escritura() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    rt.block_on(async {
        let (b, mut red) = servidor().await;
        let b = Arc::new(b);
        let nombres = ["AUSDT", S, "CUSDT"].map(String::from);
        let reglas: Mapa<Reglas> = nombres
            .iter()
            .map(|s| (s.clone(), reglas_prueba()))
            .collect();
        let mut o = objetivo();
        o.pesos = nombres.iter().map(|s| (s.clone(), (0.1, 100.0))).collect();
        let libros = |t: u64| -> Mapa<Cotizacion> {
            let c = libro(t)[S];
            nombres.iter().map(|s| (s.clone(), c)).collect()
        };
        let mut m = motor();
        let ahora = b.ahora();
        let altas = m
            .decidir(Foto {
                ahora,
                cuenta: Some(&cuenta(0.0, INICIO)),
                objetivo: Some(&o),
                reglas: &reglas,
                libros: &libros(ahora),
                referencia: Some((dia_utc(T), INICIO)),
                confiable: true,
            })
            .unwrap();
        assert_eq!(altas.len(), 3);
        for p in &altas {
            m.respuesta(
                p,
                Ok(Respuesta::Parte {
                    llenado: 0.0,
                    sigue: false,
                }),
                0,
            );
        }
        let estado = ruta("juntas");
        let mut c = camino(&b, &m, &estado);
        let t = ahora + 30_000;
        b.origen_utc.store(t, Relaxed);
        c.libros = libros(b.ahora());
        // El disco escribe una vez y se queda ocupado hasta el final del ensayo
        let lote = c.repuestas(&mut m, vec![0, 1, 2], b.ahora());
        let mandar = c.mandar(&mut m, lote, b.ahora());
        let (libera, espera) = std::sync::mpsc::channel::<()>();
        let mirar = async {
            tokio::task::yield_now().await;
            let ocupa = tokio::task::spawn_blocking(move || {
                let _ = espera.recv_timeout(Duration::from_secs(4));
            });
            let mut salen = BTreeSet::new();
            for _ in 0..3 {
                let llamada = timeout(Duration::from_secs(2), red.recv())
                    .await
                    .unwrap()
                    .unwrap();
                assert!(llamada.linea.starts_with("POST "));
                salen.insert(dato(&llamada.linea, "symbol=").to_owned());
            }
            assert_eq!(salen.len(), 3);
            libera.send(()).unwrap();
            ocupa.await.unwrap();
        };
        tokio::join!(mandar, mirar);
        assert_eq!(
            Registro::leer(&estado, "prueba".into())
                .unwrap()
                .pendientes
                .len(),
            3
        );
    });
}

// Sin mirar `resueltas`, la cuenta leída antes del llenado manda un segundo cierre.
#[test]
fn al_liquidar_no_se_cierra_dos_veces_lo_que_acaba_de_cerrarse() {
    let mut m = motor();
    m.registro.diario.liquidando = true;
    let (c, reglas, mut salida) = (cuenta(0.5, INICIO), contratos(), vec![]);
    m.resueltas.insert(7, S.into());
    m.liquidar(T, &c, &reglas, &mut salida).unwrap();
    assert!(salida.is_empty());
    m.resueltas.clear();
    m.liquidar(T + 1, &c, &reglas, &mut salida).unwrap();
    assert_eq!(salida.len(), 1);
}
