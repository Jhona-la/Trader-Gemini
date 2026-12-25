//! La cartera de verdad contra el libro que grabó la captura, segundo a segundo: los mismos modelos, la misma mesa y
//! las mismas órdenes que en Testnet, con un Binance que sólo existe aquí. No toca la red.
//!
//! TG_SIMULA=CARPETA TG_SIMULA_MODELOS=modelos.bin cargo test --release --lib cartera_viva::simula -- --ignored --nocapture
//!
//! Con TG_SIMULA_IDEAL=1 todo se llena al momento, a mitad del libro y gratis: lo que falta hasta ahí es lo que cuesta operar.
//!
//! CARPETA la prepara prepara.py: velas.bin [moneda][hora][cierre, alto, bajo, dólares, operaciones, compras, prima, pago],
//! libro/HORA.bin [segundo o minuto][moneda][compra, venta, marca], reglas.json (exchangeInfo), monedas.txt y eje.json.
//! Con mas.json, lo que piden las medidas nuevas ([`DeMas`]); sin él, van vacías.
//!
//! **Lo que se da por bueno, y es lo más duro:** una orden que espera se llena sólo cuando el otro lado del libro llega a
//! su precio, nunca antes, y entonces entera. Una a mercado paga el mejor precio del otro lado. Cada respuesta tarda un
//! segundo. Las horas que la captura no tiene son un corte de internet.
use super::*;
use serde_json::json;

const ESPERA_PB: f64 = 2.0;
const CRUCE_PB: f64 = 5.0;

struct Orden {
    moneda: usize,
    lado: Lado,
    cantidad: f64,
    /// Sin precio, a mercado.
    precio: Option<f64>,
    llenado: f64,
    viva: bool,
}

/// Lo que se ha movido, para la cuenta del final. En dólares.
#[derive(Default, Debug)]
struct Suma {
    esperando: f64,
    cruzando: f64,
    comisiones: f64,
    pagos: f64,
    llenas: u32,
    de_paso: u32,
    rechazadas: u32,
}

struct Estado {
    saldo: f64,
    /// Cantidad con signo y precio medio de entrada.
    posiciones: Vec<(f64, f64)>,
    marcas: Vec<f64>,
    ordenes: BTreeMap<u64, Orden>,
    segundo: u64,
    hora: u64,
    libro: Option<Vec<f32>>,
    suma: Suma,
    /// Como los enseña `userTrades`: segundo, moneda y el resto ya en JSON.
    tratos: Vec<(u64, usize, Value)>,
}

/// De prepara_mas.py: contado.bin [moneda][hora][cierre, dólares, compras], minutos.bin igual por minutos, abierto.bin
/// [moneda][cinco minutos][contratos, en dólares, grandes, todos] y volumen.bin [moneda][hora], con las horas de velas.bin.
struct DeMas {
    /// Primera hora de contado y de abierto, y la de los minutos.
    cero: [u64; 2],
    contado: Vec<f64>,
    abierto: Vec<f64>,
    minutos: Vec<f64>,
    volumen: Vec<f64>,
}

impl DeMas {
    fn abre(carpeta: &Path) -> Option<Self> {
        let eje: Value =
            serde_json::from_slice(&std::fs::read(carpeta.join("mas.json")).ok()?).unwrap();
        let lee = |f: &str| numeros(&std::fs::read(carpeta.join(f)).unwrap(), f64::from_le_bytes);
        Some(Self {
            cero: ["h0", "m0"].map(|k| eje[k].as_u64().unwrap() * HORA_MS),
            contado: lee("contado.bin"),
            abierto: lee("abierto.bin"),
            minutos: lee("minutos.bin"),
            volumen: lee("volumen.bin"),
        })
    }

    /// `ancho` cifras de una moneda en ese momento. `None` fuera de lo grabado o sin dato.
    fn fila(
        x: &[f64],
        ancho: usize,
        i: usize,
        n: usize,
        cero: u64,
        paso: u64,
        t: u64,
    ) -> Option<&[f64]> {
        let k = (t.checked_sub(cero)? / paso) as usize;
        let largo = x.len() / n / ancho;
        let f = &x[(i * largo + k.min(largo - 1)) * ancho..][..ancho];
        (k < largo && f[0].is_finite()).then_some(f)
    }
}

struct Grabada {
    carpeta: PathBuf,
    monedas: Vec<String>,
    reglas: Value,
    ini: u64,
    horas: usize,
    velas: Vec<f64>,
    t0: u64,
    ideal: bool,
    origen: Instant,
    estado: Mutex<Estado>,
    /// Lo que se ha leído de otras plazas: plazas/upbit|coinbase/MONEDA.json, como las del reentrenador.
    plazas: Mutex<BTreeMap<(usize, String), fuera::Velas>>,
    mas: Option<DeMas>,
}

/// Compra, venta y marca de cada moneda en ese segundo. La hora trae tantas fotos como quiera.
fn instante(libro: &Option<Vec<f32>>, segundo: u64, monedas: usize) -> Option<&[f32]> {
    let mut fotos = libro.as_ref()?.chunks_exact(monedas * 3);
    let cual = (segundo % 3600) as usize * fotos.len() / 3600;
    fotos.nth(cual)
}

fn numeros<const N: usize, T>(bytes: &[u8], f: fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().map(|b| f(*b)).collect()
}

impl Grabada {
    fn abre(carpeta: &Path, t0: u64, saldo: f64) -> Self {
        let lee = |f: &str| std::fs::read(carpeta.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
        let texto = String::from_utf8(lee("monedas.txt")).unwrap();
        let monedas: Vec<String> = texto.split_whitespace().map(String::from).collect();
        let eje: Value = serde_json::from_slice(&lee("eje.json")).unwrap();
        let horas = eje["horas"].as_u64().unwrap() as usize;
        let velas = numeros(&lee("velas.bin"), f64::from_le_bytes);
        assert_eq!(velas.len(), monedas.len() * horas * 8);
        Self {
            carpeta: carpeta.into(),
            reglas: serde_json::from_slice(&lee("reglas.json")).unwrap(),
            ini: eje["ini"].as_u64().unwrap(),
            horas,
            velas,
            t0,
            ideal: std::env::var_os("TG_SIMULA_IDEAL").is_some(),
            origen: Instant::now(),
            estado: Mutex::new(Estado {
                saldo,
                posiciones: vec![(0.0, 0.0); monedas.len()],
                marcas: vec![f64::NAN; monedas.len()],
                ordenes: BTreeMap::new(),
                segundo: t0 / 1000,
                hora: 0,
                libro: None,
                suma: Suma::default(),
                tratos: Vec::new(),
            }),
            monedas,
            plazas: Mutex::default(),
            mas: DeMas::abre(carpeta),
        }
    }

    fn vela(&self, moneda: usize, hora: usize) -> &[f64] {
        &self.velas[(moneda * self.horas + hora) * 8..][..8]
    }

    fn indice(&self, s: &str) -> usize {
        self.monedas.iter().position(|m| m == s).unwrap()
    }

    /// Pone el mundo a la hora de ahora: cobra la financiación y llena lo que el mercado haya alcanzado.
    fn al_dia(&self) -> std::sync::MutexGuard<'_, Estado> {
        let ahora = self.ahora() / 1000;
        let mut guarda = self.estado.lock().unwrap();
        let e = &mut *guarda;
        while e.segundo < ahora {
            e.segundo += 1;
            let hora = e.segundo / 3600;
            if hora != e.hora {
                e.hora = hora;
                let ruta = self.carpeta.join(format!("libro/{hora}.bin"));
                e.libro = std::fs::read(ruta)
                    .ok()
                    .map(|b| numeros(&b, f32::from_le_bytes));
                if e.segundo.is_multiple_of(3600) {
                    for (i, (q, _)) in e.posiciones.iter().enumerate() {
                        let tipo = self.vela(i, (hora - self.ini) as usize)[7];
                        if *q != 0.0 && tipo.is_finite() {
                            let pago = -q * e.marcas[i] * tipo;
                            e.saldo += pago;
                            e.suma.pagos += pago;
                        }
                    }
                }
            }
            let Some(foto) = instante(&e.libro, e.segundo, self.monedas.len()) else {
                continue;
            };
            for (i, m) in e.marcas.iter_mut().enumerate() {
                let marca = f64::from(foto[i * 3 + 2]);
                if marca > 0.0 {
                    *m = marca;
                }
            }
            let llegan: Vec<u64> = (e.ordenes.iter())
                .filter(|(_, o)| {
                    let (compra, venta) = (foto[o.moneda * 3], foto[o.moneda * 3 + 1]);
                    let alcanza = |p: f64| match o.lado {
                        Lado::Compra => f64::from(venta) <= p * (1.0 + 1e-7),
                        Lado::Venta => f64::from(compra) >= p * (1.0 - 1e-7),
                    };
                    o.viva && o.precio.is_some_and(alcanza)
                })
                .map(|(id, _)| *id)
                .collect();
            for id in llegan {
                e.llena(id, None, ESPERA_PB);
            }
        }
        guarda
    }
}

impl Estado {
    fn mejor(&self, moneda: usize, monedas: usize) -> Option<(f64, f64)> {
        let foto = instante(&self.libro, self.segundo, monedas)?;
        let (compra, venta) = (f64::from(foto[moneda * 3]), f64::from(foto[moneda * 3 + 1]));
        (compra > 0.0 && venta > 0.0).then_some((compra, venta))
    }

    /// Se ejecuta entera, a su precio si esperaba o a `cruce` si cruza.
    fn llena(&mut self, id: u64, cruce: Option<f64>, pb: f64) {
        let o = self.ordenes.get_mut(&id).unwrap();
        let precio = cruce.or(o.precio).unwrap();
        (o.llenado, o.viva) = (o.cantidad, false);
        let q = if o.lado == Lado::Compra {
            o.cantidad
        } else {
            -o.cantidad
        };
        let importe = o.cantidad * precio;
        println!("LLENA {} {} {q} {precio} {pb}", self.segundo, o.moneda);
        let (tenia, entrada) = self.posiciones[o.moneda];
        // Binance lleva decimales exactos: aquí el resto de sumar se redondea.
        let queda = ((tenia + q) * 1e8).round() / 1e8;
        if tenia * q < 0.0 {
            // lo que cierra gana o pierde contra la entrada; lo que sobra abre al otro lado
            self.saldo += q.abs().min(tenia.abs()) * tenia.signum() * (precio - entrada);
        }
        let media = if tenia * queda <= 0.0 {
            precio
        } else if tenia * q > 0.0 {
            (tenia * entrada + q * precio) / queda
        } else {
            entrada
        };
        self.posiciones[o.moneda] = (queda, media);
        self.saldo -= importe * pb / 1e4;
        self.suma.comisiones += importe * pb / 1e4;
        self.tratos.push((
            self.segundo,
            o.moneda,
            json!({"side": lado_api(o.lado), "maker": cruce.is_none(), "qty": o.cantidad, "price": precio,
                "commission": importe * pb / 1e4, "commissionAsset": "USDT"}),
        ));
        if cruce.is_some() {
            self.suma.cruzando += importe;
            self.suma.de_paso += 1;
        } else {
            self.suma.esperando += importe;
            self.suma.llenas += 1;
        }
    }

    fn patrimonio(&self) -> f64 {
        let abierto = |(&(q, entrada), &marca): (&(f64, f64), &f64)| {
            if q == 0.0 {
                0.0
            } else {
                q * (marca - entrada)
            }
        };
        self.saldo
            + self
                .posiciones
                .iter()
                .zip(&self.marcas)
                .map(abierto)
                .sum::<f64>()
    }
}

fn dato<'a>(consulta: &'a str, clave: &str) -> Option<&'a str> {
    (consulta.split('&')).find_map(|p| {
        p.split_once('=')
            .filter(|(k, _)| *k == clave)
            .map(|(_, v)| v)
    })
}

impl Bolsa for Grabada {
    async fn extra(&self, p: Peticion) -> Resultado<mas::Respuesta> {
        let Some(d) = &self.mas else {
            return Ok(mas::Respuesta::SinDatos);
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        if p.ruta == mas::MERCADOS {
            let largo = d.contado.len() / self.monedas.len();
            let todas: Vec<_> = (self.monedas.iter().zip(d.contado.chunks_exact(largo)))
                .filter(|(_, x)| x.iter().any(|v| v.is_finite()))
                .map(|(s, _)| json!({"symbol": s, "status": "TRADING"}))
                .collect();
            return Ok(mas::Respuesta::Datos(json!({ "symbols": todas })));
        }
        let pide = |k| dato(&p.consulta, k);
        let numero = |k| pide(k).and_then(|x| x.parse::<u64>().ok());
        let simbolo = pide("symbol").unwrap();
        let (i, n) = (self.indice(simbolo), self.monedas.len());
        let fin = numero("endTime").unwrap().min(self.ahora());
        let de = |x, ancho, cero, paso, t| DeMas::fila(x, ancho, i, n, cero, paso, t);
        let datos: Vec<Value> = if let Some(j) = mas::ABIERTOS.iter().position(|r| *r == p.ruta) {
            let paso = if pide("period") == Some("1h") {
                HORA_MS
            } else {
                HORA_MS / 12
            };
            let desde = numero("startTime").unwrap_or(fin.saturating_sub(499 * HORA_MS));
            (desde.div_ceil(paso) * paso..=fin)
                .step_by(paso as usize)
                .filter_map(|t| {
                    let f = de(&d.abierto, 4, d.cero[0], HORA_MS / 12, t)?;
                    Some(match j {
                        0 => json!({"symbol": simbolo, "timestamp": t, "sumOpenInterest": f[0], "sumOpenInterestValue": f[1]}),
                        _ => json!({"symbol": simbolo, "timestamp": t, "longShortRatio": f[j + 1]}),
                    })
                })
                .collect()
        } else {
            let (x, cero, paso) = if p.ruta == mas::AL_CONTADO {
                (&d.contado, d.cero[0], HORA_MS)
            } else {
                (&d.minutos, d.cero[1], HORA_MS / 60)
            };
            (numero("startTime").unwrap()..=fin)
                .step_by(paso as usize)
                .filter(|t| t + paso <= self.ahora())
                .filter_map(|t| {
                    let f = de(x, 3, cero, paso, t)?;
                    Some(json!([t, 0, 0, 0, f[0], 0, t + paso - 1, f[1], 0, 0, f[2]]))
                })
                .collect()
        };
        Ok(mas::Respuesta::Datos(Value::Array(datos)))
    }

    fn ahora(&self) -> u64 {
        self.t0 + self.origen.elapsed().as_millis() as u64
    }

    async fn datos(&self, d: Dato<'_>) -> Resultado<Value> {
        let hora = |t: u64| (t / HORA_MS - self.ini) as usize;
        Ok(match d {
            Dato::Hora => json!({}),
            Dato::Catalogo => self.reglas.clone(),
            Dato::Volumen => {
                // Aquí se nota lo que tarda en bajar tres mil horas de cien monedas.
                tokio::time::sleep(Duration::from_secs(60)).await;
                let h = hora(self.ahora());
                let dia = |i| (h - 24..h).map(|k| self.vela(i, k)[3]).sum::<f64>();
                (self.monedas.iter().enumerate())
                    .map(|(i, s)| json!({"symbol": s, "quoteVolume": dia(i)}))
                    .collect()
            }
            Dato::Libros => {
                let e = self.al_dia();
                (self.monedas.iter().enumerate())
                    .filter_map(|(i, s)| {
                        let (compra, venta) = e.mejor(i, self.monedas.len())?;
                        Some(json!({"symbol": s, "bidPrice": compra, "askPrice": venta}))
                    })
                    .collect()
            }
            Dato::Velas {
                simbolo,
                desde,
                n,
                prima,
            } => {
                let i = self.indice(simbolo);
                (0..n)
                    .map(|k| {
                        let (t, v) = (desde + k as u64 * HORA_MS, self.vela(i, hora(desde) + k));
                        if prima {
                            json!([t, 0, 0, 0, v[6]])
                        } else {
                            json!([
                                t,
                                0,
                                v[1],
                                v[2],
                                v[0],
                                self.mas
                                    .as_ref()
                                    .map(|d| d.volumen[i * self.horas + hora(desde) + k]),
                                t + HORA_MS - 1,
                                v[3],
                                v[4],
                                0,
                                v[5]
                            ])
                        }
                    })
                    .collect()
            }
            Dato::Pagos {
                simbolo,
                desde,
                hasta,
            } => {
                let i = self.indice(simbolo);
                (desde.div_ceil(HORA_MS) * HORA_MS..=hasta)
                    .step_by(HORA_MS as usize)
                    .filter(|t| hora(*t) < self.horas && self.vela(i, hora(*t))[7].is_finite())
                    .take(PAGOS)
                    .map(|t| json!({"symbol": simbolo, "fundingTime": t, "fundingRate": self.vela(i, hora(t))[7]}))
                    .collect()
            }
        })
    }

    async fn fuera(
        &self,
        plaza: usize,
        simbolo: &str,
        desde: u64,
        hasta: u64,
    ) -> Resultado<fuera::Velas> {
        let mut plazas = self.plazas.lock().unwrap();
        let todas = plazas.entry((plaza, simbolo.into())).or_insert_with(|| {
            let ruta = format!("plazas/{}/{simbolo}.json", ["upbit", "coinbase"][plaza]);
            let datos = std::fs::read(self.carpeta.join(ruta)).unwrap_or(b"[]".to_vec());
            let filas: Vec<[f64; 3]> = serde_json::from_slice(&datos).unwrap();
            (filas.iter())
                .filter(|f| strategy_core::plazas::se_mira(plaza, f[0] as u64))
                .map(|[t, p, v]| (*t as u64 * 1000, [*p, *v]))
                .collect()
        });
        let dentro = |t: u64| t > desde && t <= hasta;
        Ok(todas.iter().filter(|(t, _)| dentro(*t)).copied().collect())
    }

    async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
        let e = self.al_dia();
        let abiertas = self
            .monedas
            .iter()
            .zip(&e.posiciones)
            .filter(|(_, p)| p.0 != 0.0);
        Ok(Cuenta {
            patrimonio: e.patrimonio(),
            posiciones: abiertas.map(|(s, p)| (s.clone(), p.0)).collect(),
            dobles: false,
        })
    }

    async fn abiertas(&self) -> Resultado<Abiertas> {
        let e = self.al_dia();
        let vivas = e.ordenes.iter().filter(|(_, o)| o.viva);
        Ok(vivas
            .map(|(id, o)| (*id, self.monedas[o.moneda].clone()))
            .collect())
    }

    async fn reservada(&self) -> Resultado<()> {
        Ok(())
    }

    async fn tratos(&self, simbolo: &str, desde: u64, hasta: u64) -> Resultado<Value> {
        let i = self.indice(simbolo);
        let suyos = |t: &&(u64, usize, Value)| t.1 == i && (desde..=hasta).contains(&(t.0 * 1000));
        let e = self.estado.lock().unwrap();
        Ok(e.tratos.iter().filter(suyos).map(|t| t.2.clone()).collect())
    }

    async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let mut e = self.al_dia();
        if p.metodo != Metodo::Post {
            let Some(o) = e.ordenes.get_mut(&p.id) else {
                return Ok(Respuesta::Ausente);
            };
            if p.metodo == Metodo::Delete {
                if !o.viva {
                    return Err("orden HTTP 400, código Some(-2011)".into());
                }
                o.viva = false;
            }
            return Ok(Respuesta::Parte {
                llenado: o.llenado,
                sigue: o.viva,
            });
        }
        let i = self.indice(&p.simbolo);
        let (compra, venta) = e.mejor(i, self.monedas.len()).ok_or("sin red")?;
        let (lado, cantidad) = p.esperado.ok_or("sin lado")?;
        let precio: Option<f64> = dato(&p.consulta, "price").map(|x| x.parse().unwrap());
        if self.ideal {
            let o = Orden {
                moneda: i,
                lado,
                cantidad,
                precio: None,
                llenado: 0.0,
                viva: true,
            };
            assert!(e.ordenes.insert(p.id, o).is_none(), "número repetido");
            e.llena(p.id, Some((compra + venta) * 0.5), 0.0);
            return Ok(Respuesta::Parte {
                llenado: cantidad,
                sigue: false,
            });
        }
        let pasa = |x: f64| {
            if lado == Lado::Compra {
                x >= venta
            } else {
                x <= compra
            }
        };
        if precio.is_some_and(pasa) {
            e.suma.rechazadas += 1;
            return Ok(Respuesta::Rechazada(-5022));
        }
        let o = Orden {
            moneda: i,
            lado,
            cantidad,
            precio,
            llenado: 0.0,
            viva: true,
        };
        assert!(e.ordenes.insert(p.id, o).is_none(), "número repetido");
        if precio.is_none() {
            e.llena(
                p.id,
                Some(if lado == Lado::Compra { venta } else { compra }),
                CRUCE_PB,
            );
            return Ok(Respuesta::Parte {
                llenado: cantidad,
                sigue: false,
            });
        }
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        })
    }
}

fn del_entorno<T: std::str::FromStr>(clave: &str, si_no: T) -> T {
    std::env::var(clave)
        .ok()
        .map_or(si_no, |x| x.parse().unwrap_or_else(|_| panic!("{clave}")))
}

#[ignore = "necesita el libro grabado, en TG_SIMULA"]
#[tokio::test(start_paused = true)]
async fn la_cartera_entera_contra_el_libro_grabado() {
    let carpeta = PathBuf::from(std::env::var("TG_SIMULA").expect("TG_SIMULA"));
    let modelos =
        std::fs::read(std::env::var("TG_SIMULA_MODELOS").expect("TG_SIMULA_MODELOS")).unwrap();
    let desde: u64 = del_entorno("TG_SIMULA_DESDE", 1_796_436_000_000);
    let hasta: u64 = del_entorno("TG_SIMULA_HASTA", 1_797_742_200_000);
    let dinero = del_entorno("TG_SIMULA_DINERO", 1_656.0);
    let b = Arc::new(Grabada::abre(&carpeta, desde, dinero));
    let trabajo = std::env::temp_dir().join(format!("cartera_simula_{}", std::process::id()));
    std::fs::create_dir_all(&trabajo).unwrap();
    let config = Configuracion {
        activa: true,
        estado: &trabajo.join("estado.json"),
        alto: &trabajo.join("ALTO"),
        hasta: Some(hasta),
        referencia: Some((dia_utc(desde), dinero)),
        tamano: del_entorno("TG_CARTERA_TAMANO", 1.0),
        ..Default::default()
    };
    let registro = Registro::leer(config.estado, "simulada".into()).unwrap();
    let fin = llevar(
        Arc::clone(&b),
        Arc::new(Seis::lee(&modelos).unwrap()),
        registro,
        false,
        config,
    )
    .await;
    // Para leerlo con vigia_cartera junto a esta salida, y comparar lo que apunta con lo que suma este libro
    if let Some(ruta) = std::env::var_os("TG_SIMULA_DETALLE") {
        std::fs::copy(trabajo.join("detalle.jsonl"), ruta).unwrap();
    }
    std::fs::remove_dir_all(&trabajo).unwrap();
    let e = b.al_dia();
    println!(
        "FIN {fin:?} dinero {dinero} -> {:.4} {:?}",
        e.patrimonio(),
        e.suma
    );
    assert!(e.posiciones.iter().all(|p| p.0 == 0.0));
}
