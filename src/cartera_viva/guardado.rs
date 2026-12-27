//! Las velas que ya se bajaron, en un archivo para la corrida siguiente. Cuatro meses de ciento sesenta monedas llenan
//! el cupo de Binance siete u ocho minutos, y dos veces en cada arranque: al mirar y al empezar. Son datos públicos. Lo
//! que no se pueda leer se baja como siempre: por este archivo no se para la cartera ni espera ningún reparto.
use super::*;
use std::io::Read;

/// Con esto empieza el archivo. Sólo se pisa otro que empiece igual.
const MARCA: &str = "VELAS ";
/// Hay que cambiarla si las columnas de [`Historia`] pasan a decir otra cosa: lo de otra versión no se lee.
const VERSION: u32 = 1;
/// Lo que tiene menos sirve tal cual: lo acaba de bajar quien miró antes de arrancar.
const RECIENTE: u64 = HORA_MS;
/// De lo que tiene más se vuelven a pedir los tres últimos días, por si alguna vela llegó a medias. A Binance le cuesta
/// lo mismo que pedir una sola.
const REPASO: usize = 72;
/// Y lo que tiene más de esto no sirve. Una moneda que se retira y vuelve con el mismo nombre tarda sesenta días en ser
/// candidata: así nunca se juntan los precios de las dos.
const CADUCA: u64 = 30 * MS_POR_DIA_UTC;

impl Historia {
    /// Olvida lo último, para volver a pedirlo. Lo de otras plazas se pide entero: un hueco que dejó un fallo no se ve.
    fn repasa(&mut self) {
        self.ultima -= REPASO as u64 * HORA_MS;
        for c in &mut self.columnas {
            c.rotate_right(REPASO);
            c[..REPASO].fill(f64::NAN);
        }
        self.fuera = Default::default();
    }
}

/// La primera línea: de qué versión es y la huella de lo que sigue. El tamaño cambia él solo si a [`Historia`] le ponen
/// o le quitan algo.
fn cabeza(datos: &[u8]) -> String {
    let mide = std::mem::size_of::<Historia>();
    format!("{MARCA}{VERSION} {HORAS} {mide} {}\n", sha256_hex(datos))
}

/// Lo guardado en `ruta` que sirve para decidir con la vela `ultima`.
fn lee(ruta: &Path, ahora: u64, ultima: u64) -> Resultado<Mapa<Historia>> {
    let bytes = std::fs::read(ruta).map_err(|e| e.to_string())?;
    let (empieza, datos) = (bytes.split_at_checked(cabeza(&[]).len())).ok_or("está cortado")?;
    if empieza != cabeza(datos).as_bytes() {
        return Err("está dañado o es de otra versión".into());
    }
    let (cuando, mut monedas): (u64, Mapa<Historia>) =
        bincode::deserialize(datos).map_err(|e| e.to_string())?;
    monedas.retain(|_, h| {
        let hace = ultima.checked_sub(h.ultima); // `None`: es de después
        hace.is_some_and(|x| x <= CADUCA) && h.columnas.iter().all(|c| c.len() == HORAS)
    });
    if ahora.checked_sub(cuando).is_none_or(|x| x >= RECIENTE) {
        monedas.values_mut().for_each(Historia::repasa);
    }
    Ok(monedas)
}

fn escribe(ruta: &Path, datos: &[u8]) -> std::io::Result<()> {
    // Un camino equivocado borraría el diario
    let otra_cosa = std::fs::File::open(ruta).is_ok_and(|f| {
        let mut empieza = String::new();
        let leido = f.take(MARCA.len() as u64).read_to_string(&mut empieza);
        leido.is_err() || empieza != MARCA
    });
    if otra_cosa {
        return Err(std::io::Error::other("en TG_CARTERA_VELAS hay otra cosa"));
    }
    write_atomic(ruta, &[cabeza(datos).as_bytes(), datos].concat())
}

impl Memoria {
    pub(super) fn nueva(archivo: Option<&Path>) -> Self {
        Self {
            archivo: archivo.map(Path::to_path_buf),
            ..Default::default()
        }
    }

    /// Al empezar, lo que dejó la corrida anterior.
    pub(super) async fn recuerda(&mut self, ahora: u64, ultima: u64) {
        let Some(ruta) = self.archivo.clone().filter(|_| self.monedas.is_empty()) else {
            return;
        };
        let leido = tokio::task::spawn_blocking(move || lee(&ruta, ahora, ultima)).await;
        match leido.map_err(|e| e.to_string()).flatten() {
            Ok(monedas) => {
                println!("VELAS {} monedas de la corrida anterior", monedas.len());
                self.monedas = monedas;
            }
            Err(e) => println!("VELAS se bajan todas: {e}"),
        }
    }

    /// Lo que se sabe ahora, para la corrida siguiente. Se escribe aparte: el reparto no espera al disco.
    pub(super) fn guarda(&self, ahora: u64) {
        let Some(ruta) = self.archivo.clone() else {
            return;
        };
        let datos = bincode::serialize(&(ahora, &self.monedas)).map_err(|e| e.to_string());
        tokio::task::spawn_blocking(move || {
            let hecho = datos.and_then(|d| escribe(&ruta, &d).map_err(|e| e.to_string()));
            if let Err(e) = hecho {
                eprintln!("VELAS sin guardar: {e}");
            }
        });
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use strategy_core::cartera_seis::VELAS as DE_FUERA;
    use strategy_core::seis_entrena::{escribe as escribe_modelos, Modelo, Nodo, HOJA, VUELTAS};

    /// 26 de diciembre de 2026 a las 16:05 UTC.
    const T: u64 = 1_798_301_100_000;
    const MONEDAS: [&str; 12] = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"];

    /// Doce monedas inventadas, cada una por su lado. En la misma hora siempre dicen lo mismo.
    #[derive(Default)]
    struct Inventada {
        ahora: AtomicU64,
        /// Cuántas velas se le han pedido.
        velas: AtomicU64,
        /// Y desde cuándo, a otra plaza.
        fuera: Mutex<Vec<u64>>,
    }

    /// De 0 a 1.
    fn azar(s: &str, hora: u64) -> f64 {
        let x = (hora * 31 + u64::from(s.as_bytes()[0])).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (x >> 40) as f64 / f64::from(1 << 24)
    }

    fn precio(s: &str, hora: u64) -> f64 {
        let vuelta = 40.0 + 3.0 * f64::from(s.as_bytes()[0]);
        100.0 + 10.0 * (hora as f64 / vuelta).sin() + azar(s, hora)
    }

    impl Bolsa for Inventada {
        fn ahora(&self) -> u64 {
            self.ahora.load(Relaxed)
        }

        async fn fuera(&self, _: usize, s: &str, de: u64, a: u64) -> Resultado<fuera::Velas> {
            self.fuera.lock().unwrap().push(de);
            let vela = |t: u64| {
                let hora = t / HORA_MS - 1;
                let caro = 1.0 + azar(s, hora + 5) / 1e3;
                (t, [precio(s, hora) * caro, 1.0 + azar(s, hora + 9)])
            };
            Ok((de / PERIODO + 1..=a / PERIODO)
                .map(|k| vela(k * PERIODO))
                .collect())
        }

        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            let ya = corte(self.ahora()) / HORA_MS;
            let cada = |f: &dyn Fn(&str) -> Value| Ok(MONEDAS.iter().map(|s| f(s)).collect());
            match dato {
                Dato::Volumen => cada(&|s| json!({"symbol": s, "quoteVolume": 1e8})),
                Dato::Libros => cada(&|s| {
                    let p = precio(s, ya);
                    json!({"symbol": s, "bidPrice": p, "askPrice": p + 0.01})
                }),
                Dato::Velas {
                    simbolo: s,
                    desde,
                    n,
                    prima,
                } => {
                    self.velas.fetch_add(n as u64, Relaxed);
                    let horas = (0..n as u64).map(|k| desde + k * HORA_MS);
                    Ok(horas
                        .map(|t| {
                            let p = precio(s, t / HORA_MS);
                            if prima {
                                json!([t, 0, 0, 0, p / 1e6])
                            } else {
                                let (alto, bajo, dinero) = (p * 1.01, p * 0.99, p * 1e6);
                                json!([t, p, alto, bajo, p, 0, 0, dinero, 1e4 + p, 0, p * 4e5])
                            }
                        })
                        .collect())
                }
                Dato::Pagos {
                    simbolo: s,
                    desde,
                    hasta,
                } => Ok((desde.div_ceil(PERIODO)..=hasta / PERIODO)
                    .take(PAGOS)
                    .map(|k| json!({"symbol": s, "fundingTime": k * PERIODO, "fundingRate": 1e-4}))
                    .collect()),
                _ => Err("no se esperaba".into()),
            }
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            unreachable!()
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            unreachable!()
        }
        async fn reservada(&self) -> Resultado<()> {
            unreachable!()
        }
        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            unreachable!()
        }
    }

    /// Prefiere las que más han subido: basta para que cada moneda lleve un peso distinto.
    fn seis() -> Seis {
        let hoja = Nodo {
            medida: HOJA,
            corte: 0.0,
            valor: 0.0,
            menor: 0,
            mayor: 0,
        };
        let modelo = Modelo {
            lineal: std::array::from_fn(|i| 1.0 / (i + 1) as f64),
            base: 0.0,
            arboles: vec![vec![hoja]; VUELTAS],
            redes: None,
        };
        let mut bytes = Vec::new();
        escribe_modelos(&mut bytes, [&modelo; 3]).unwrap();
        Seis::lee(&bytes).unwrap()
    }

    struct Carpeta(PathBuf);

    impl Carpeta {
        fn nueva(nombre: &str) -> Self {
            let c = std::env::temp_dir().join(format!("velas_{nombre}_{}", std::process::id()));
            std::fs::create_dir_all(&c).unwrap();
            Self(c)
        }
    }

    impl Drop for Carpeta {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Lo que se decide, las velas que se piden y desde cuándo se pregunta a las otras plazas.
    type Corrida = (Mapa<(f64, f64)>, u64, Vec<u64>);

    /// Un programa que arranca a esa hora, decide una vez y termina.
    fn corrida(ahora: u64, archivo: Option<&Path>) -> Corrida {
        let b = Inventada {
            ahora: ahora.into(),
            ..Default::default()
        };
        let f = Filtro::new(0.01, 0.001, 5.0);
        let regla = Reglas {
            limite: f,
            mercado: f,
            banda: (0.0, f64::INFINITY),
            alta: 0,
            entrega: u64::MAX,
            en_usdc: false,
        };
        let reglas = MONEDAS.iter().map(|s| (s.to_string(), regla)).collect();
        let receta = Receta::Seis(Arc::new(seis()), 0.0);
        let mut motor = tokio::runtime::Builder::new_current_thread();
        let motor = motor.enable_all().max_blocking_threads(1).build();
        let motor = motor.unwrap();
        let o = motor.block_on(async {
            let mut memoria = Memoria::nueva(archivo);
            let cuenta = Cuenta::default();
            let o = receta
                .calcular(&b, &reglas, corte(ahora), &cuenta, &mut memoria)
                .await
                .unwrap();
            // Con un solo hilo de disco, esto acaba después de escribir. Cerrar sin más puede quitar lo que aún no ha empezado
            tokio::task::spawn_blocking(|| ()).await.unwrap();
            o
        });
        assert!(o.pesos.values().any(|(p, _)| *p != 0.0));
        (o.pesos, b.velas.into_inner(), b.fuera.into_inner().unwrap())
    }

    const TODO: u64 = 2 * MONEDAS.len() as u64 * HORAS as u64;

    /// Quien mira antes de arrancar lo baja todo; el que arranca detrás no pide ninguna vela, y el del día siguiente,
    /// sólo las nuevas y tres días. Los tres deciden lo mismo que sin archivo, hasta el último decimal.
    #[test]
    fn con_el_archivo_se_pide_menos_y_se_decide_lo_mismo() {
        let c = Carpeta::nueva("menos");
        let ruta = c.0.join("velas.bin");
        let nuevas = |horas| TODO / HORAS as u64 * (horas + REPASO as u64);
        for (ahora, velas, atras) in [
            (T, TODO, DE_FUERA),
            (T + 5 * MINUTO_MS, 0, 1),
            (T + 20 * HORA_MS, nuevas(20), DE_FUERA),
        ] {
            let (con, sin) = (corrida(ahora, Some(&ruta)), corrida(ahora, None));
            assert_eq!(con.0, sin.0);
            assert_eq!((con.1, sin.1), (velas, TODO));
            let desde = corte(ahora) + HORA_MS - atras as u64 * PERIODO;
            assert_eq!(con.2.iter().min(), Some(&desde));
        }
        assert_eq!(std::fs::read_dir(&c.0).unwrap().count(), 1);
    }

    /// Cambia lo guardado en `ruta` y le pone bien la huella.
    fn retoca(ruta: &Path, cambia: impl Fn(&mut Historia)) {
        let bytes = std::fs::read(ruta).unwrap();
        let datos = &bytes[cabeza(&[]).len()..];
        let (cuando, mut m): (u64, Mapa<Historia>) = bincode::deserialize(datos).unwrap();
        m.values_mut().for_each(cambia);
        escribe(ruta, &bincode::serialize(&(cuando, m)).unwrap()).unwrap();
    }

    /// El caso que debe fallar: unas velas que llegaron a medias, o un hueco que dejó otra plaza al fallar, no se
    /// quedan ahí para siempre. A la media hora se cree lo que hay, y a la hora ya no.
    #[test]
    fn lo_que_llego_a_medias_se_arregla_en_la_corrida_siguiente() {
        let c = Carpeta::nueva("medias");
        let ruta = c.0.join("velas.bin");
        corrida(T, Some(&ruta));
        let bueno = std::fs::read(&ruta).unwrap();
        let a_medias = |h: &mut Historia| {
            for i in [HORAS - 1, HORAS - REPASO] {
                h.columnas[3..6].iter_mut().for_each(|c| c[i] *= 0.5);
            }
        };
        let hueco = |h: &mut Historia| {
            h.fuera[0] = Default::default();
            h.fuera[0].pon(vec![(h.ultima + HORA_MS, [100.0, 1.0])]);
        };
        for estropea in [&a_medias as &dyn Fn(&mut Historia), &hueco] {
            for (pasa, arreglado) in [(RECIENTE / 2, false), (RECIENTE, true)] {
                std::fs::write(&ruta, &bueno).unwrap();
                retoca(&ruta, estropea);
                let (con, sin) = (corrida(T + pasa, Some(&ruta)), corrida(T + pasa, None));
                assert_eq!(con.0 == sin.0, arreglado, "{pasa}");
            }
        }
    }

    /// Los casos que deben fallar: cortado, con un solo bit cambiado, de otra versión o de después. No se usa, se baja
    /// todo como si no hubiera nada y queda uno bueno.
    #[test]
    fn el_que_no_sirve_no_se_usa() {
        let c = Carpeta::nueva("roto");
        let ruta = c.0.join("velas.bin");
        corrida(T, Some(&ruta));
        let (bueno, ultima) = (std::fs::read(&ruta).unwrap(), corte(T));
        let datos = &bueno[cabeza(&[]).len()..];
        let otra = cabeza(datos).replacen('1', "2", 1);
        let otra = [otra.as_bytes(), datos].concat();
        let cortados = [
            0,
            3,
            bueno.len() - datos.len(),
            bueno.len() / 2,
            bueno.len() - 1,
        ];
        let cambiados = (0..bueno.len()).step_by(bueno.len() / 40).map(|i| {
            let mut b = bueno.clone();
            b[i] ^= 1;
            b
        });
        let malos = (cortados.map(|n| bueno[..n].to_vec()).into_iter()).chain([otra]);
        for malo in malos.chain(cambiados) {
            std::fs::write(&ruta, malo).unwrap();
            assert!(lee(&ruta, T, ultima).is_err());
        }
        std::fs::write(&ruta, &bueno[..bueno.len() / 2]).unwrap();
        for antes in [0, PERIODO] {
            let con = corrida(T - antes, Some(&ruta));
            assert_eq!((con.0, con.1), (corrida(T - antes, None).0, TODO));
            assert_eq!(lee(&ruta, T, ultima).unwrap().len(), MONEDAS.len());
        }
    }

    /// Lo de hace treinta días todavía sirve. Lo de hace más, no, ni una moneda a la que le falte algo.
    #[test]
    fn lo_viejo_caduca() {
        let c = Carpeta::nueva("viejo");
        let ruta = c.0.join("velas.bin");
        corrida(T, Some(&ruta));
        let quedan = |ultima| lee(&ruta, T, ultima).unwrap().len();
        let limite = corte(T) + CADUCA;
        assert_eq!([quedan(limite), quedan(limite + PERIODO)], [12, 0]);
        retoca(&ruta, |h| h.columnas[7].truncate(HORAS - 1));
        assert_eq!(quedan(corte(T)), 0);
    }

    /// El caso que debe fallar: una ruta equivocada no borra nada, y la cartera decide igual.
    #[test]
    fn solo_se_pisa_lo_suyo() {
        let c = Carpeta::nueva("suyo");
        let ruta = c.0.join("velas.bin");
        for ajeno in ["{\"diario\":1}", "", "VEL", "VELAS1"] {
            std::fs::write(&ruta, ajeno).unwrap();
            assert!(escribe(&ruta, b"").is_err(), "{ajeno}");
            assert_eq!(std::fs::read_to_string(&ruta).unwrap(), ajeno);
        }
        let sin = corrida(T, None);
        assert!(corrida(T, Some(&ruta)) == sin && corrida(T, Some(&c.0)) == sin);
        std::fs::write(&ruta, "VELAS 0, de otra versión").unwrap();
        assert!(escribe(&ruta, b"").is_ok());
        for (velas, vale) in [
            ("velas.bin", true),
            ("diario.json", false),
            ("diario.json.tmp", false),
            ("ALTO", false),
        ] {
            let config = Configuracion {
                estado: &c.0.join("diario.json"),
                alto: &c.0.join("ALTO"),
                velas: Some(&c.0.join(velas)),
                ..Default::default()
            };
            assert_eq!(config.comprobar().is_ok(), vale, "{velas}");
        }
    }
}
