//! Parejas: la misma moneda vendida en el contrato que más financiación cobra y comprada en el otro. Los dos siguen el
//! mismo precio, así que da igual hacia dónde vaya: se cobra la diferencia. Regla, examen y cuentas:
//! PREREGISTRO_GEMELOS.md (25 dic 2026).
use super::*;

/// Días de pagos que se miran.
const DIAS: u64 = 7;
const DIA: u64 = 24 * HORA_MS;
/// Con cuánta diferencia al día se entra, y por debajo de cuánta se sale.
const ENTRA: f64 = 1e-4;
const SALE: f64 = 0.25e-4;
/// Cuántas a la vez. Cada una lleva por lado la décima parte de las veces pedidas.
const PAREJAS: usize = 10;
/// Cada cuánto se entra y se sale.
const CADA: u64 = 8 * HORA_MS;
/// Lo que la cantidad puede apartarse de la pedida antes de rehacerla: retocar las dos patas cuesta.
const HOLGURA: f64 = 0.25;

/// Un contrato y su gemelo. Lo que lleva uno, el otro lo lleva al revés.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Pareja {
    pub(super) moneda: String,
    pub(super) gemelo: String,
    /// Veces el capital en el gemelo, con su signo.
    pub(super) peso: f64,
    pub(super) precio: f64,
}

impl Pareja {
    /// Cuánto se lleva del gemelo: lo que ya hay si se parece a lo pedido, y si no, lo pedido en el paso más grande de
    /// los dos. `None` si alguna de las dos patas no llega con holgura al mínimo de Binance. Con una parada, lo que hay.
    pub(super) fn cantidad(&self, hay: f64, capital: f64, reglas: &Mapa<Reglas>) -> Option<f64> {
        let (Some(a), Some(b)) = (reglas.get(&self.moneda), reglas.get(&self.gemelo)) else {
            return (hay != 0.0).then_some(hay);
        };
        let quiere = self.peso * capital / self.precio;
        if (hay / quiere - 1.0).abs() <= HOLGURA {
            return Some(hay);
        }
        let grande = if a.limite.step_size > b.limite.step_size {
            a
        } else {
            b
        };
        let q = en_lotes(grande.limite, quiere.abs());
        let minimo = a.limite.min_notional.max(b.limite.min_notional);
        (q * self.precio >= 1.5 * minimo).then_some(q * quiere.signum())
    }
}

/// El signo que tiene que llevar cada gemelo. `cobra`, lo que su contrato cobra de más al día a quien está comprado:
/// `NaN` si no se sabe. `hay`, lo que se lleva ya. Si no `toca`, se queda todo como está.
fn elige(cobra: &[f64], hay: &[f64], toca: bool) -> Vec<f64> {
    let sigue = |(c, h): (&f64, &f64)| {
        if *h == 0.0 || toca && -h.signum() * c < SALE {
            0.0
        } else {
            h.signum()
        }
    };
    let mut lleva: Vec<_> = cobra.iter().zip(hay).map(sigue).collect();
    if toca {
        let mut nuevas: Vec<_> = (0..cobra.len())
            .filter(|&i| lleva[i] == 0.0 && cobra[i].abs() >= ENTRA)
            .collect();
        nuevas.sort_by(|&a, &b| cobra[b].abs().total_cmp(&cobra[a].abs()));
        let caben = PAREJAS.saturating_sub(lleva.iter().filter(|x| **x != 0.0).count());
        for i in nuevas.into_iter().take(caben) {
            lleva[i] = -cobra[i].signum();
        }
    }
    lleva
}

/// Los pagos de cada contrato, por su hora.
pub(super) type Pagos = Mapa<BTreeMap<u64, f64>>;

/// Lo que ha cobrado al día un contrato en los últimos siete, o `NaN` si no los tiene o ha dejado de cobrar.
async fn al_dia(b: &impl Bolsa, contrato: &str, fin: u64, memoria: &mut Pagos) -> Resultado<f64> {
    let pagos = memoria.entry(contrato.into()).or_default();
    let primero = fin - (DIAS + 1) * DIA;
    *pagos = pagos.split_off(&primero);
    loop {
        let desde = pagos.last_key_value().map_or(primero, |(t, _)| t + 1);
        if desde >= fin {
            break;
        }
        let datos = b
            .datos(Dato::Pagos {
                simbolo: contrato,
                desde,
                hasta: fin - 1,
            })
            .await?;
        for v in filas(&datos)? {
            let t = v["fundingTime"].as_u64().ok_or("pago sin hora")?;
            if simbolo(v)? != contrato || !(desde..fin).contains(&t) {
                return Err("pago de otro contrato o fuera de hora".into());
            }
            pagos.insert(t, numero(&v["fundingRate"])?);
        }
        if filas(&datos)?.len() < PAGOS {
            break;
        }
    }
    let hace = |d: u64| fin - d * DIA;
    if pagos.range(..hace(DIAS)).next().is_none() || pagos.range(hace(1)..).next().is_none() {
        return Ok(f64::NAN);
    }
    Ok(pagos.range(hace(DIAS)..).map(|(_, x)| x).sum::<f64>() / DIAS as f64)
}

/// Las parejas que tiene que haber desde ahora. `hay`, las posiciones de la cuenta: lo que se lleva en un gemelo es
/// siempre de una pareja, así que no hace falta apuntarlo en ningún sitio.
pub(super) async fn calcular(
    b: &impl Bolsa,
    reglas: &Mapa<Reglas>,
    ultima: u64,
    veces: f64,
    hay: &Mapa<f64>,
    memoria: &mut Pagos,
) -> Resultado<Vec<Pareja>> {
    let fin = ultima + HORA_MS;
    let toca = fin.is_multiple_of(CADA);
    let volumen = b.datos(Dato::Volumen).await?;
    let precios: BTreeMap<_, _> = (filas(&volumen)?.iter())
        .filter_map(|v| Some((v["symbol"].as_str()?, numero(&v["lastPrice"]).ok()?)))
        .collect();
    let libros = leer_libros(&b.datos(Dato::Libros).await?, b.ahora())?;
    let (mut sitio, mut cobra, mut lleva) = (Vec::new(), Vec::new(), Vec::new());
    for (moneda, gemelo, en_usdc) in b.parejas() {
        let base = &moneda[..moneda.len() - 4];
        let Some(&precio) = precios.get(moneda.as_str()).filter(|x| **x > 0.0) else {
            continue;
        };
        let las_dos = [&moneda, &gemelo];
        // A la que se retira se le cierran las dos patas. Pero una parada no se puede cerrar: mientras siga ahí, la otra
        // se queda con ella
        let sirve = |s: &String| match reglas.get(s) {
            Some(r) => r.entrega >= fin + RETIRADA_MS,
            None => hay.contains_key(s),
        };
        if !las_dos.into_iter().all(sirve) {
            continue;
        }
        // Con un libro raro en Testnet no se entra, pero lo que hay se queda: no se podría cerrar más que un lado
        let creible = (las_dos.into_iter())
            .all(|s| reglas.contains_key(s) && libros.get(s).is_some_and(|l| l.creible(precio)));
        let mut diferencia = f64::NAN;
        if toca && creible {
            if ultima_cerrada(b.ahora()) >= ultima + PERIODO {
                return Err("corte vencido".into());
            }
            let mut dia = [0.0; 2];
            for (x, activo) in dia.iter_mut().zip(["USDC", "USDT"]) {
                *x = match al_dia(b, &format!("{base}{activo}"), fin, memoria).await {
                    Ok(x) => x,
                    Err(e) => {
                        println!("PAREJA {base}{activo} sin pagos: {e}");
                        f64::NAN
                    }
                };
            }
            diferencia = (dia[0] - dia[1]) * if en_usdc { 1.0 } else { -1.0 };
        }
        cobra.push(diferencia);
        lleva.push(hay.get(&gemelo).copied().unwrap_or(0.0));
        sitio.push((moneda, gemelo, precio));
    }
    let signos = elige(&cobra, &lleva, toca);
    Ok((sitio.into_iter().zip(signos).zip(cobra))
        .filter(|((_, x), _)| *x != 0.0)
        .map(|(((moneda, gemelo, precio), x), c)| {
            println!("PAREJA {gemelo} {x:+} cobra={:.2} pb al día", c * -x * 1e4);
            Pareja {
                peso: x * veces / PAREJAS as f64,
                moneda,
                gemelo,
                precio,
            }
        })
        .collect())
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    /// 25 de diciembre de 2026, 16:00 UTC.
    const T: u64 = 1_798_214_400_000;

    #[test]
    fn entra_con_uno_sale_con_un_cuarto_y_no_pasa_de_diez() {
        let pb = |v: &[f64]| v.iter().map(|x| x * 1e-4).collect::<Vec<_>>();
        // sin nada en la mano: contra el que más cobra. Con 0,9 no llega y sin dato no se entra
        let nada = [0.0; 5];
        let c = pb(&[3.0, -2.0, 0.9, f64::NAN, 1.0]);
        assert_eq!(elige(&c, &nada, true), [-1.0, 1.0, 0.0, 0.0, -1.0]);
        assert_eq!(elige(&c, &nada, false), [0.0; 5]);
        // con algo en la mano: se queda con 0,3, se va con 0,2 y con el signo cambiado, y si da la vuelta de verdad, gira
        let hay = [-7.0, -7.0, -7.0, -7.0, 7.0];
        let c = pb(&[0.3, 0.2, -0.5, -1.5, 0.1]);
        assert_eq!(elige(&c, &hay, true), [-1.0, 0.0, 0.0, 1.0, 0.0]);
        assert_eq!(elige(&c, &hay, false), [-1.0, -1.0, -1.0, -1.0, 1.0]);
        // sin saber lo que cobra no se suelta lo que hay
        assert_eq!(elige(&[f64::NAN], &[-7.0], true), [-1.0]);
        // caben diez: siguen las que estaban y entran las que más
        let c = pb(&(0..14).map(|i| 1.0 + f64::from(i)).collect::<Vec<_>>());
        let mut hay = [0.0; 14];
        hay[0] = -1.0;
        let l = elige(&c, &hay, true);
        assert_eq!(l.iter().filter(|x| **x != 0.0).count(), PAREJAS);
        assert!(l[0] == -1.0 && l[1..5].iter().all(|x| *x == 0.0));
    }

    fn regla(paso: f64, minimo: f64, en_usdc: bool) -> Reglas {
        let f = Filtro::with_limits(0.01, paso, 0.01, 1e9, paso, 1e6, minimo);
        Reglas {
            limite: f,
            mercado: f,
            alta: 0,
            entrega: u64::MAX,
            en_usdc,
        }
    }

    fn pareja(peso: f64) -> Pareja {
        Pareja {
            moneda: "AUSDT".into(),
            gemelo: "A~USDT".into(),
            peso,
            precio: 10.0,
        }
    }

    #[test]
    fn la_cantidad_vale_para_los_dos_contratos_y_no_se_retoca_por_nada() {
        let r = Mapa::from([
            ("AUSDT".into(), regla(1.0, 5.0, true)),
            ("A~USDT".into(), regla(0.1, 5.0, false)),
        ]);
        let p = pareja(-0.3);
        // 300 dólares a 10 son 30; con 1.234 de capital, 37,02, que en el paso grande son 37
        assert_eq!(p.cantidad(0.0, 1000.0, &r), Some(-30.0));
        assert_eq!(p.cantidad(0.0, 1234.0, &r), Some(-37.0));
        // lo que ya hay vale hasta un cuarto arriba o abajo, y del otro lado nunca
        assert_eq!(p.cantidad(-24.0, 1000.0, &r), Some(-24.0));
        assert_eq!(p.cantidad(-20.0, 1000.0, &r), Some(-30.0));
        assert_eq!(p.cantidad(30.0, 1000.0, &r), Some(-30.0));
        // con 50 dólares y una sola vez el capital no llega al mínimo con holgura; con dos, sí
        assert_eq!(pareja(0.1).cantidad(0.0, 50.0, &r), None);
        assert_eq!(pareja(0.2).cantidad(0.0, 50.0, &r), Some(1.0));
        // con una pata parada, lo que hay
        assert_eq!(p.cantidad(0.0, 1000.0, &Mapa::new()), None);
        assert_eq!(p.cantidad(-24.0, 1000.0, &Mapa::new()), Some(-24.0));
    }

    /// Tres monedas con los dos contratos. En A el de USDC cobra 3 pb al día más, en B cobra 6 menos y en C lo mismo.
    struct Feria(std::sync::atomic::AtomicUsize);

    impl Bolsa for Feria {
        fn ahora(&self) -> u64 {
            T + 5_000
        }

        fn parejas(&self) -> Vec<(String, String, bool)> {
            // de A se opera el de USDT, así que su gemelo es el de USDC. De B y C, al revés
            [("A", true), ("B", false), ("C", false), ("D", false)]
                .map(|(x, usdc)| (format!("{x}USDT"), format!("{x}~USDT"), usdc))
                .into()
        }

        async fn datos(&self, d: Dato<'_>) -> Resultado<Value> {
            Ok(match d {
                Dato::Volumen => (["A", "B", "C", "D"].iter())
                    .map(|x| json!({"symbol": format!("{x}USDT"), "lastPrice": "10"}))
                    .collect(),
                // el libro de D está muy lejos del precio de verdad
                Dato::Libros => (["A", "A~", "B", "B~", "C", "C~", "D", "D~"].iter())
                    .map(|x| {
                        let p = if x.starts_with('D') { 20.0 } else { 10.0 };
                        json!({"symbol": format!("{x}USDT"), "bidPrice": p.to_string(), "askPrice": (p * 1.001).to_string()})
                    })
                    .collect(),
                Dato::Pagos {
                    simbolo,
                    desde,
                    hasta,
                } => {
                    self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let r = match simbolo {
                        "AUSDC" => 2e-4,
                        "BUSDC" => -1e-4,
                        s if s.ends_with("USDT") => 1e-4,
                        _ => 1e-4,
                    };
                    (desde.div_ceil(CADA)..=hasta / CADA)
                        .map(|i| json!({"symbol": simbolo, "fundingTime": i * CADA + 3, "fundingRate": r.to_string()}))
                        .collect()
                }
                _ => return Err("no se pide".into()),
            })
        }

        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            Err("no se pide".into())
        }

        async fn abiertas(&self) -> Resultado<Abiertas> {
            Err("no se pide".into())
        }

        async fn reservada(&self) -> Resultado<()> {
            Err("no se pide".into())
        }

        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            Err("no se pide".into())
        }
    }

    #[tokio::test]
    async fn se_vende_el_contrato_que_mas_cobra() {
        let f = Feria(Default::default());
        let r: Mapa<_> = (f.parejas().into_iter())
            .flat_map(|(a, b, usdc)| [(a, regla(0.1, 5.0, !usdc)), (b, regla(0.1, 5.0, usdc))])
            .collect();
        let mut m = Pagos::new();
        let o = calcular(&f, &r, T - HORA_MS, 3.0, &Mapa::new(), &mut m)
            .await
            .unwrap();
        let ve: Vec<_> = o.iter().map(|p| (p.gemelo.as_str(), p.peso)).collect();
        // A: su gemelo es el de USDC, que cobra más, y se vende. B: su gemelo es el de USDT, que cobra más, y se vende
        assert_eq!(ve, [("A~USDT", -0.3), ("B~USDT", -0.3)]);
        assert_eq!(f.0.load(std::sync::atomic::Ordering::Relaxed), 6);
        // a la siguiente sólo pide lo nuevo, y sin que toque no pide nada y sigue con lo que hay
        let hay = Mapa::from([("C~USDT".into(), 30.0), ("A~USDT".into(), -30.0)]);
        let o = calcular(&f, &r, T + 3 * HORA_MS, 3.0, &hay, &mut m)
            .await
            .unwrap();
        assert_eq!(f.0.load(std::sync::atomic::Ordering::Relaxed), 6);
        let ve: Vec<_> = o.iter().map(|p| (p.gemelo.as_str(), p.peso)).collect();
        assert_eq!(ve, [("A~USDT", -0.3), ("C~USDT", 0.3)]);
        // D está fuera de precio: no se entra, pero si ya se llevaba no se suelta. Y la que se retira se cierra
        let hay = Mapa::from([("D~USDT".into(), 30.0), ("A~USDT".into(), -30.0)]);
        let mut r = r;
        r.get_mut("A~USDT").unwrap().entrega = T + DIA;
        let o = calcular(&f, &r, T - HORA_MS, 3.0, &hay, &mut m)
            .await
            .unwrap();
        let ve: Vec<_> = o.iter().map(|p| (p.gemelo.as_str(), p.peso)).collect();
        assert_eq!(ve, [("B~USDT", -0.3), ("D~USDT", 0.3)]);
        // Una pata de C se para, y C ya no cobra más en ninguno: mientras siga ahí, la otra se queda con ella. Cuando
        // Binance la liquida, se cierra la que queda
        for parada in ["C~USDT", "CUSDT"] {
            let mut r = r.clone();
            r.remove(parada);
            let otra = if parada == "CUSDT" { "C~USDT" } else { "CUSDT" };
            for (hay, sigue) in [(&[parada, otra][..], true), (&[otra], false)] {
                let hay: Mapa<_> = (hay.iter())
                    .map(|s| (s.to_string(), if s.contains('~') { 30.0 } else { -30.0 }))
                    .collect();
                let o = calcular(&f, &r, T - HORA_MS, 3.0, &hay, &mut m).await;
                let esta = o.unwrap().iter().any(|p| p.gemelo == "C~USDT");
                assert_eq!(esta, sigue, "{parada} {hay:?}");
            }
        }
    }

    #[tokio::test]
    async fn un_contrato_recien_nacido_o_muerto_no_cuenta() {
        let f = Feria(Default::default());
        let mut m = Pagos::new();
        assert!((al_dia(&f, "AUSDC", T, &mut m).await.unwrap() - 6e-4).abs() < 1e-12);
        let p = m.get_mut("AUSDC").unwrap();
        *p = p.split_off(&(T - 7 * DIA));
        assert!(al_dia(&f, "AUSDC", T, &mut m).await.unwrap().is_nan());
    }
}
