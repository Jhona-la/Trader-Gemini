use super::*;

impl Motor {
    fn bloqueada(&self, s: &str, t: u64) -> bool {
        self.registro
            .diario
            .seguros
            .get(s)
            .is_some_and(|a| a.bloqueada(t))
    }
}
const A: &str = "TSLAUSDT";
const B: &str = "NVDAUSDT";
const C: &str = "AMDUSDT";
const SEIS: [&str; 6] = [A, B, C, "INTCUSDT", "MSFTUSDT", "GOOGUSDT"];

fn diario_relevo(nombre: &str) -> PathBuf {
    std::fs::create_dir_all(carpeta_propia()).unwrap();
    carpeta_propia().join(format!("{nombre}.json"))
}

#[tokio::test]
async fn relevo_espera_la_retirada_y_deja_la_parada() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    m.registro.pendientes.clear();
    b.plaza.lock().unwrap().esperando.insert(7, A.into());
    let c = b.cuenta(true).await.unwrap();
    let mut pedidos = vec![];
    let reglas = Mapa::from([(A.into(), reglas_prueba())]);
    assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    let quitar = unico(
        m.gestionar(T + 31_000, &Mapa::new(), true, None).unwrap(),
        Metodo::Delete,
    );
    assert_eq!(quitar.id, 7);
    b.plaza.lock().unwrap().esperando.clear();
    m.respuesta(
        &quitar,
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: false,
        }),
        32_000,
    );
    assert!(m.resueltas.contains_key(&7));
    assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    assert!(m.auxiliares.is_empty());
    m.resueltas.clear();
    assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    pulso(&b, &mut m, 33_000, 100.0, false).await;
    assert!(m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    let p = b.plaza.lock().unwrap();
    assert!(p.vencen.is_empty() && pedidos.is_empty());
    assert_eq!(p.vivas().len(), 1);
    assert_eq!(p.posiciones[A], 1.0);
}

#[tokio::test]
async fn relevo_a_los_dos_minutos_solo_cruza_la_descubierta() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    b.plaza.lock().unwrap().posiciones.insert(B.into(), -2.0);
    let c = b.cuenta(true).await.unwrap();
    let reglas = Mapa::from([(A.into(), reglas_prueba()), (B.into(), reglas_prueba())]);
    let mut pedidos = vec![];
    for ms in [119_999, 120_000] {
        assert!(pedidos.is_empty());
        b.plaza.lock().unwrap().avanzar(T + ms);
        assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    }
    let p = unico(pedidos, Metodo::Post);
    assert_eq!(p.simbolo, B);
    assert!(p.no_abre() && p.consulta.contains("type=MARKET"));
    assert_eq!(p.esperado, Some((Lado::Compra, 2.0)));
    assert_eq!(b.plaza.lock().unwrap().vivas()[0]["symbol"], A);
}

#[tokio::test]
async fn relevo_exige_parada_actual_del_mismo_lado() {
    for opuesta in [true, false] {
        let (b, mut m) = iniciar();
        m.indice = 1;
        pulso(&b, &mut m, 0, 100.0, false).await;
        pulso(&b, &mut m, 30_000, 100.0, false).await;
        {
            let mut plaza = b.plaza.lock().unwrap();
            plaza.avanzar(T + 120_000);
            let v = plaza.algos.values_mut().next().unwrap();
            if opuesta {
                v["side"] = "BUY".into();
                v["positionSide"] = "SHORT".into();
            } else {
                v["algoStatus"] = "EXPIRED".into();
            }
        }
        let c = b.cuenta(true).await.unwrap();
        let reglas = Mapa::from([(A.into(), reglas_prueba())]);
        let mut pedidos = vec![];
        assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
        let p = unico(pedidos, Metodo::Post);
        assert!(p.no_abre() && p.simbolo == A);
    }
}

#[tokio::test]
async fn relevo_no_espera_a_otra_orden_para_cerrar_la_descubierta() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    m.confirmar(&Abiertas::from([(6, C.into())]), T + 100_000)
        .unwrap();
    let mut pedidos = m.gestionar(T + 100_001, &Mapa::new(), true, None).unwrap();
    assert_eq!(pedidos.pop().unwrap().metodo, Metodo::Delete);
    b.plaza.lock().unwrap().posiciones.insert(B.into(), 1.0);
    b.plaza.lock().unwrap().avanzar(T + 120_000);
    b.plaza.lock().unwrap().sin_condicionales = true;
    let c = b.cuenta(true).await.unwrap();
    let reglas = Mapa::from([(A.into(), reglas_prueba()), (B.into(), reglas_prueba())]);
    assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    assert_eq!(pedidos.len(), 1);
    assert_eq!(pedidos[0].simbolo, B);
    assert!(pedidos[0].no_abre());
}

#[tokio::test]
async fn relevo_adopta_la_parada_y_la_meta_decide_la_salida() {
    let (b, mut m) = iniciar();
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    let c = b.cuenta(true).await.unwrap();
    let mut r = motor().registro;
    r.diario.relevo = Some(c.posiciones.clone());
    let ruta = diario_relevo("adopta");
    aceptar(b.as_ref(), &mut r, &ruta).await;
    let id = b.plaza.lock().unwrap().vivas()[0]["clientAlgoId"]
        .as_str()
        .unwrap()
        .to_owned();
    let t = T + 31_000;
    for mantener in [true, false] {
        let mut nuevo = Motor::nuevo(r.clone(), t);
        nuevo.indice = 1;
        nuevo.iniciar_paradas(b.as_ref(), true);
        assert!(nuevo.registro.diario.seguros[A].vivas.contains_key(&id));
        pulso(&b, &mut nuevo, 31_000, 100.0, false).await;
        nuevo.contrastar_cuenta = false;
        let pesos = if mantener {
            Mapa::from([(A.into(), (0.1, 100.0))])
        } else {
            Mapa::new()
        };
        let pedidos = nuevo
            .decidir(Foto {
                ahora: t,
                cuenta: Some(&c),
                objetivo: Some(&de_bolsa(pesos)),
                reglas: &Mapa::from([(A.into(), reglas_prueba())]),
                libros: &Mapa::from([(A.into(), libro(t)[S])]),
                referencia: Some((dia_utc(t), INICIO)),
                confiable: true,
            })
            .unwrap();
        if mantener {
            assert!(pedidos.is_empty());
        } else {
            let p = unico(pedidos, Metodo::Post);
            assert!(p.no_abre() && p.consulta.contains("timeInForce=GTX"));
        }
    }
}

#[tokio::test]
async fn relevo_conserva_el_inicio_y_el_freno_aunque_haya_ganancias() {
    let ruta = diario_relevo("freno");
    let mut r = motor().registro;
    r.diario.dia = Some(dia_utc(T));
    r.diario.inicio = Some(700.0);
    r.diario.frenada = true;
    r.diario.relevo = Some(Mapa::from([(S.into(), 0.9)]));
    r.guardar(&ruta).unwrap();
    let b = simulada(0);
    aceptar(b.as_ref(), &mut r, &ruta).await;
    let mut m = Motor::nuevo(r, T);
    m.contrastar_cuenta = false;
    assert!(paso(&mut m, T, &cuenta(0.0, INICIO), Some(&objetivo())).is_empty());
    assert_eq!(m.registro.diario.inicio, Some(700.0));
    assert!(m.registro.diario.frenada);
}

#[tokio::test(start_paused = true)]
async fn relevo_sin_fin_recupera_el_diario_y_concilia_antes_de_abrir() {
    let ruta = diario_relevo("sin_fin");
    let b = simulada(0);
    let config = Configuracion {
        estado: &ruta,
        alto: &ruta.with_extension("alto"),
        hasta: Some(T),
        relevo: true,
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    let tarea = vigilar(b.clone(), Arc::new(seis_nulo()), motor().registro, config);
    let r = tokio::time::timeout(Duration::from_secs(10), tarea)
        .await
        .unwrap()
        .unwrap();
    assert!(b.enviadas.lock().unwrap().is_empty());
    assert_eq!(r.diario.relevo.as_ref().unwrap()[S], 0.9);
    let mut guardado = Registro::leer(&ruta, "prueba".into()).unwrap();
    assert_eq!(guardado, r);
    guardado.pendientes.insert(7, S.into());
    guardado.guardar(&ruta).unwrap();
    let mut r = Registro::leer(&ruta, "prueba".into()).unwrap();
    aceptar(b.as_ref(), &mut r, &ruta).await;
    let mut m = Motor::nuevo(r, T);
    let p = unico(
        paso(&mut m, T + 20_000, &cuenta(0.9, INICIO), Some(&objetivo())),
        Metodo::Get,
    );
    assert_eq!(p.id, 7);
}

#[tokio::test]
async fn relevo_caida_a_media_sesion_con_un_llenado_sin_guardar() {
    let ruta = diario_relevo("media");
    let b = simulada(0);
    let r = motor().registro;
    let config = Configuracion {
        estado: &ruta,
        alto: &ruta.with_extension("alto"),
        relevo: true,
        hasta: Some(T + HORA_MS),
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    let siguiente = vigilar(b.clone(), Arc::new(seis_nulo()), r, config);
    let primera = async {
        loop {
            if let Ok(r) = Registro::leer(&ruta, "prueba".into()) {
                if r.diario.inicio == Some(INICIO) {
                    return r;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let guardado = tokio::select! {
        fin = siguiente => panic!("se despidió antes del corte: {fin:?}"),
        r = tokio::time::timeout(Duration::from_secs(10), primera) => r.unwrap(),
    };
    assert!(guardado.diario.relevo.is_none());
    *b.posicion.lock().unwrap() = 1.4;
    let mut r = guardado;
    let config = Configuracion {
        hasta: Some(T),
        ..config
    };
    aceptar(b.as_ref(), &mut r, &ruta).await;
    let fin = vigilar(b.clone(), Arc::new(seis_nulo()), r, config);
    let r = tokio::time::timeout(Duration::from_secs(10), fin)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(r.diario.relevo.unwrap()[S], 1.4);
    assert!(b.enviadas.lock().unwrap().is_empty());
}

#[tokio::test]
async fn relevo_ultimo_llenado_cambia_la_cantidad_antes_de_fin() {
    let b = simulada(0);
    let c = cuenta(0.9, INICIO);
    let mut m = motor();
    *b.posicion.lock().unwrap() = 0.4;
    let mut pedidos = Vec::new();
    assert!(!m
        .entregar(&b, &c, &contratos(), T, &mut pedidos)
        .await
        .unwrap());
    assert!(pedidos.is_empty() && m.contrastar_cuenta);
    assert!(m.registro.diario.relevo.is_none());
}

#[tokio::test]
async fn relevo_otra_cuenta_no_se_adopta() {
    let ruta = diario_relevo("ajenas");
    let (_, mut m) = iniciar();
    m.registro.diario.relevo = Some(Mapa::from([(A.into(), -1.0), (B.into(), 2.0)]));
    m.registro.guardar(&ruta).unwrap();
    assert!(Registro::leer(&ruta, "otra".into())
        .unwrap_err()
        .contains("otra cuenta"));
}

#[tokio::test]
async fn relevo_reconsulta_el_reloj_sin_acuse_tras_reiniciar() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    b.plaza.lock().unwrap().posiciones.clear();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100., false).await;
    m.registro.pendientes.clear();
    let c = b.cuenta(true).await.unwrap();
    let reglas = Mapa::new();
    let mut pedidos = vec![];
    b.plaza.lock().unwrap().niega = Some(-1000);
    assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    let datos = serde_json::to_vec(&m.registro).unwrap();
    pulso(&b, &mut m, 1_000, 100., false).await;
    let mut m = Motor::nuevo(serde_json::from_slice(&datos).unwrap(), T + 2_000);
    m.indice = 1;
    m.iniciar_paradas(b.as_ref(), true);
    b.plaza.lock().unwrap().niega = None;
    assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    // Entre la lista final y el reintento aparece otra orden. El reloj debe seguir puesto.
    b.plaza.lock().unwrap().esperando.insert(8, A.into());
    pulso(&b, &mut m, 2_000, 100., false).await;
    assert!(b.plaza.lock().unwrap().vencen.contains_key(A));
    b.plaza.lock().unwrap().esperando.clear();
    // Mirar la lista otra vez espera un minuto
    b.plaza.lock().unwrap().avanzar(T + 63_000);
    assert!(!m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    pulso(&b, &mut m, 63_000, 100., false).await;
    assert!(m.entregar(&b, &c, &reglas, T, &mut pedidos).await.unwrap());
    assert!(b.plaza.lock().unwrap().vencen.is_empty());
}

#[tokio::test]
async fn relevo_lee_el_diario_del_73_sin_inventar_una_entrega() {
    let ruta = diario_relevo("anterior");
    std::fs::write(&ruta, r#"{"cuenta":"prueba","diario":{"dia":20000,"inicio":1000.0,"frenada":false,"liquidando":false},"siguiente":8,"pendientes":{"7":"BTCUSDT"}}"#).unwrap();
    let mut r = Registro::leer(&ruta, "prueba".into()).unwrap();
    aceptar(simulada(1).as_ref(), &mut r, &ruta).await;
    assert!(serde_json::to_value(&r.diario)
        .unwrap()
        .get("relevo")
        .is_none());
    assert_eq!(r.diario.inicio, Some(INICIO));
    let mut m = Motor::nuevo(r, T);
    let p = unico(
        paso(&mut m, T + 20_000, &cuenta(0.9, INICIO), Some(&objetivo())),
        Metodo::Get,
    );
    assert_eq!(p.id, 7);
}

#[tokio::test(start_paused = true)]
async fn relevo_el_entrante_cierra_solo_el_contrato_que_quita() {
    let (b, mut m) = iniciar();
    b.plaza.lock().unwrap().posiciones.insert(C.into(), -2.);
    m.registro.diario.relevo = Some(Mapa::from([(A.into(), 1.), (C.into(), -2.)]));
    let ruta = diario_relevo("quita");
    let config = Configuracion {
        estado: &ruta,
        alto: &ruta.with_extension("alto"),
        bolsa: true,
        quita_bolsa: Some("AMDUSDT"),
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    aceptar(b.as_ref(), &mut m.registro, &ruta).await;
    let receta = Receta::Bolsa(ajustes(&config).unwrap());
    let entrante = vigilar(b.clone(), receta, m.registro, config);
    let cierre = async {
        loop {
            let orden = b.plaza.lock().unwrap().cierre.clone();
            if let Some(q) = orden {
                return q;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    };
    let q = tokio::select! {
        r = entrante => panic!("no recibió: {r:?}"),
        r = tokio::time::timeout(Duration::from_secs(5), cierre) => r.unwrap(),
    };
    assert!(q.starts_with("symbol=AMDUSDT&") && q.contains("&side=BUY&"));
    assert!(q.contains("&type=MARKET&") && q.ends_with("&positionSide=SHORT"));
    let p = b.plaza.lock().unwrap();
    assert_eq!(p.posiciones, Mapa::from([(A.into(), 1.)]));
}

async fn aceptar(b: &impl Bolsa, r: &mut Registro, ruta: &Path) {
    let mut config = Configuracion {
        alto: &ruta.with_extension("alto"),
        ..Default::default()
    };
    recibir(&mut [(b, r, ruta)], &mut config).await.unwrap();
    assert_ne!(config.hasta, Some(1));
}

#[tokio::test]
async fn relevo_salta_la_parada_y_ni_al_reiniciar_se_reabre() {
    let (b, mut m) = iniciar();
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    let ruta = diario_relevo("salto");
    m.registro.diario.relevo = Some(Mapa::from([(A.into(), 1.)]));
    m.registro.guardar(&ruta).unwrap();
    assert!(b.plaza.lock().unwrap().caer(A) > 0.);
    aceptar(b.as_ref(), &mut m.registro, &ruta).await;
    let r = Registro::leer(&ruta, "prueba".into()).unwrap();
    assert!(r.diario.sin_abrir.contains(A) && r.diario.relevo.is_none());
}

#[tokio::test]
async fn relevo_parcial_del_mismo_lado_en_ambos_motores() {
    let (b, mut m) = iniciar();
    let ruta = diario_relevo("parcial");
    m.registro.diario.relevo = Some(Mapa::from([(S.into(), -2.)]));
    b.plaza.lock().unwrap().posiciones = Mapa::from([(S.into(), -0.5)]);
    aceptar(b.as_ref(), &mut m.registro, &ruta).await;
    // Tras salir el resto, ni una meta nueva lo vuelve a abrir en esta sesión.
    assert!(pide_abrir(&mut motor(), T, INICIO));
    assert!(!pide_abrir(&mut m, T, INICIO));
    let mut r = motor().registro;
    r.diario.relevo = Some(Mapa::from([(S.into(), 1.)]));
    aceptar(simulada(0).as_ref(), &mut r, &ruta).await;
    assert!(r.diario.sin_abrir.is_empty() && r.diario.relevo.is_none());
}

#[tokio::test]
async fn relevo_corte_tras_el_primer_cotejo() {
    let b = simulada(0);
    let ruta = diario_relevo("corte");
    let mut r = motor().registro;
    r.diario.relevo = Some(Mapa::from([(S.into(), 0.9)]));
    let cambio = json!({"numero":7,"entorno":{"TG_CARTERA_BOLSA_EN_UNO":"0.6"}});
    r.diario.cambio = Some(serde_json::from_value(cambio).unwrap());
    r.guardar(&ruta).unwrap();
    aceptar(b.as_ref(), &mut r, &ruta).await;
    *b.posicion.lock().unwrap() = 2.;
    let mut r = Registro::leer(&ruta, "prueba".into()).unwrap();
    assert!(r.diario.relevo.is_none() && r.diario.recibido);
    // De los archivos del que entregó no queda nada, ni aunque se caiga ahora
    assert_eq!(
        serde_json::to_value(&r.diario.cambio).unwrap(),
        json!({"numero":7,"entorno":{}})
    );
    aceptar(b.as_ref(), &mut r, &ruta).await;
}

/// El caso que debe fallar: Binance no contesta a la primera, el programa se va y lo heredado se queda sin nadie.
#[tokio::test(start_paused = true)]
async fn el_relevo_insiste_si_binance_no_contesta() {
    let (b, mut m) = iniciar();
    let u = diario_relevo("insiste");
    let lleva = Mapa::from([(A.into(), 1.)]);
    m.registro.diario.relevo = Some(lleva.clone());
    {
        let mut plaza = b.plaza.lock().unwrap();
        plaza.posiciones = lleva;
        plaza.sin_condicionales = true;
    }
    let mut config = Configuracion {
        alto: &u.with_extension("alto"),
        ..Default::default()
    };
    let mut motores = [(b.as_ref(), &mut m.registro, u.as_path())];
    // Tras seis veces lo deja como estaba.
    recibir(&mut motores, &mut config).await.unwrap_err();
    let vuelve = async {
        tokio::time::sleep(3 * RESPIRO).await;
        b.plaza.lock().unwrap().sin_condicionales = false;
    };
    let (recibe, ()) = tokio::join!(recibir(&mut motores, &mut config), vuelve);
    recibe.unwrap();
    assert!(m.registro.diario.relevo.is_none() && m.registro.diario.recibido);
}

/// El caso que debe fallar: un motor entrega y el otro no llegó, y el que entra toma del segundo los archivos del que se fue.
#[tokio::test]
async fn relevo_a_medias_no_trae_los_archivos_del_que_se_fue() {
    // Sin caída, y con la escritura de cada motor que no llega al disco.
    for cae in [None, Some(0), Some(1)] {
        let (b, mut m) = iniciar();
        let (otra, mut n) = iniciar();
        let u = diario_relevo(&format!("a_medias_{cae:?}"));
        let v = u.with_extension("bolsa");
        let cambio = |numero: u64| {
            let v = json!({"numero":numero,"entorno":{"TG_CARTERA_BOLSA_EN_UNO":"0.6"}});
            Some(serde_json::from_value(v).unwrap())
        };
        m.registro.diario.cambio = cambio(9);
        n.registro.diario.cambio = cambio(8);
        let lleva = Mapa::from([(A.into(), 1.)]);
        n.registro.diario.relevo = Some(lleva.clone());
        otra.plaza.lock().unwrap().posiciones = lleva;
        let mut config = Configuracion {
            alto: &u.with_extension("alto"),
            ..Default::default()
        };
        if let Some(cual) = cae {
            // Se vuelve con lo que haya en el disco.
            m.registro.guardar(&u).unwrap();
            n.registro.guardar(&v).unwrap();
            let mut rutas = [u.clone(), v.clone()];
            rutas[cual] = rutas[cual].join("no_llega");
            recibir(
                &mut [
                    (b.as_ref(), &mut m.registro, &rutas[0]),
                    (otra.as_ref(), &mut n.registro, &rutas[1]),
                ],
                &mut config,
            )
            .await
            .unwrap_err();
            [m.registro, n.registro] =
                [&u, &v].map(|r| Registro::leer(r, "prueba".into()).unwrap());
        }
        recibir(
            &mut [
                (b.as_ref(), &mut m.registro, &u),
                (otra.as_ref(), &mut n.registro, &v),
            ],
            &mut config,
        )
        .await
        .unwrap();
        assert_ne!(config.hasta, Some(1));
        for (ruta, numero, recibido) in [(&u, 9, false), (&v, 8, true)] {
            let d = Registro::leer(ruta, "prueba".into()).unwrap().diario;
            let cambio = serde_json::to_value(&d.cambio).unwrap();
            assert_eq!(cambio, json!({"numero":numero,"entorno":{}}), "{cae:?}");
            assert_eq!(d.recibido, recibido);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn relevo_un_extrano_un_aumento_o_una_inversion_cierran_los_dos() {
    for (nombre, simbolo, q) in [("extra", C, 3.), ("mas", A, 1.1), ("lado", A, -0.5)] {
        let (b, mut m) = iniciar();
        let (otra, mut n) = iniciar();
        let u = diario_relevo(nombre);
        let v = u.with_extension("bolsa");
        let mut config = Configuracion {
            estado: &u,
            alto: &u.with_extension("alto"),
            bolsa: true,
            hasta: Some(T + HORA_MS),
            relevo: true,
            ..Default::default()
        };
        let monedas = Mapa::from([(S.into(), 1.)]);
        b.plaza.lock().unwrap().posiciones = monedas.clone();
        m.registro.diario.relevo = Some(monedas);
        n.registro.diario.relevo = Some(Mapa::from([(A.into(), 1.), (B.into(), -2.)]));
        otra.plaza.lock().unwrap().posiciones = Mapa::from([(B.into(), -2.), (simbolo.into(), q)]);
        recibir(
            &mut [
                (b.as_ref(), &mut m.registro, &u),
                (otra.as_ref(), &mut n.registro, &v),
            ],
            &mut config,
        )
        .await
        .unwrap();
        assert!(config.alto.exists() && !config.relevo && config.hasta == Some(1));
        for (plaza, r, ruta) in [(&b, m.registro, &u), (&otra, n.registro, &v)] {
            let config = Configuracion {
                estado: ruta,
                ..config
            };
            let receta = if ruta == &u {
                Receta::Seis(Arc::new(seis_nulo()), 0.)
            } else {
                Receta::Bolsa(ajustes(&config).unwrap())
            };
            let fin = llevar(Arc::clone(plaza), receta, r, true, config);
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(300), fin)
                    .await
                    .unwrap(),
                Ok(None)
            );
            assert!(plaza.plaza.lock().unwrap().posiciones.is_empty());
            let r = Registro::leer(ruta, "prueba".into()).unwrap();
            assert!(r.diario.relevo.is_none() && r.pendientes.is_empty());
        }
    }
}

#[tokio::test]
async fn relevo_diez_minutos_sin_cuenta_no_agotan_el_plazo() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    let reglas = b.contratos().await.unwrap();
    let mut pedidos = Vec::new();
    b.plaza.lock().unwrap().posiciones.insert(B.into(), -2.);
    let c = b.cuenta(true).await.unwrap();
    assert!(!m
        .entregar(&b, &c, &reglas, b.ahora(), &mut pedidos)
        .await
        .unwrap());
    b.plaza.lock().unwrap().sin_condicionales = true;
    m.plazo_entrega(b.ahora(), false);
    for ms in [630_000, 749_999, 750_000] {
        b.plaza.lock().unwrap().avanzar(T + ms);
        if ms == 750_000 {
            b.plaza.lock().unwrap().sin_condicionales = false;
        }
        let desde = m.plazo_entrega(b.ahora(), true);
        assert!(!m
            .entregar(&b, &c, &reglas, desde, &mut pedidos)
            .await
            .unwrap());
        assert_eq!(pedidos.len(), usize::from(ms == 750_000));
    }
    assert_eq!(pedidos[0].simbolo, B);
}

#[test]
fn relevo_un_error_de_decision_espera_dos_minutos_antes_de_liquidar() {
    let mira = |rondas: &[(Option<u64>, bool)]| {
        let mut m = motor();
        m.espera = Some(HORA_MS);
        for &(entrega, bien) in rondas {
            let decision = if bien { Ok(vec![]) } else { Err("no".into()) };
            assert!(m.pedidos(decision, entrega).is_empty());
        }
        assert_eq!(m.registro.diario.liquidando, m.registro.diario.frenada);
        m.registro.diario.liquidando
    };
    let (mal, bien) = (|ms| (Some(T + ms), false), (Some(T + 60_000), true));
    assert!(mira(&[(None, false)]));
    assert!(!mira(&[mal(0), mal(119_999)]));
    assert!(mira(&[mal(0), mal(120_000)]));
    assert!(!mira(&[mal(0), bien, mal(120_000)]));
}

#[derive(Default)]
struct Plaza {
    caducar_al_consultar: Option<Arc<Mutex<Comun>>>,
    sin_condicionales: bool,
    cierre: Option<String>,
    ahora: u64,
    posiciones: Mapa<f64>,
    esperando: Abiertas,
    algos: Mapa<Value>,
    consultas: usize,
    vencen: Mapa<u64>,
    peticiones: Vec<(Metodo, String, usize, usize)>,
    sin_red: bool,
    sin_lista: bool,
    perder_acuse: bool,
    /// Con qué código dice que no a todo lo que se ponga.
    niega: Option<i64>,
}

impl Plaza {
    // Los dos mecanismos viven aquí. Ni el reloj de la bolsa ni el cruce conocen al motor.
    fn avanzar(&mut self, t: u64) {
        self.ahora = t;
        let vence = |s: &str| self.vencen.get(s).is_some_and(|fin| *fin <= t);
        self.esperando.retain(|_, s| !vence(s));
        // El temporizador de Binance se lleva también las paradas: visto en Testnet el 29 de diciembre de 2026.
        for v in self.algos.values_mut() {
            if v["algoStatus"] == "NEW" && vence(v["symbol"].as_str().unwrap()) {
                v["algoStatus"] = "CANCELED".into();
            }
        }
        self.vencen.retain(|_, fin| *fin > t);
    }

    fn vivas(&self) -> Vec<Value> {
        self.algos
            .values()
            .filter(|v| v["algoStatus"] == "NEW")
            .cloned()
            .collect()
    }

    fn caer(&mut self, s: &str) -> f64 {
        // Recorrido en centavos. Hay contrapartida a cada precio y no hay comisiones.
        for centavos in (8000..=10000).rev() {
            let precio = f64::from(centavos) / 100.0;
            for v in self.algos.values_mut() {
                if v["symbol"] == s
                    && v["algoStatus"] == "NEW"
                    && v["side"] == "SELL"
                    && precio <= numero(&v["triggerPrice"]).unwrap()
                {
                    v["algoStatus"] = "FINISHED".into();
                    v["triggerTime"] = self.ahora.into();
                    return (100.0 - precio) * self.posiciones.remove(s).unwrap();
                }
            }
        }
        20.0 * self.posiciones[s]
    }

    fn procesar(&mut self, s: &str, p: Peticion) -> Resultado<Value> {
        assert!(p.firmada && !p.real && p.prioridad != CallPriority::Critica);
        let q: Mapa<String> = url::form_urlencoded::parse(p.consulta.as_bytes())
            .into_owned()
            .collect();
        self.peticiones
            .push((p.metodo, p.consulta, p.coste.peso, p.coste.ordenes));
        if self.sin_red {
            return Err("sin red".into());
        }
        if let (Metodo::Post, Some(codigo)) = (p.metodo, self.niega) {
            return Ok(json!({"code":codigo}));
        }
        if p.ruta == "/fapi/v1/countdownCancelAll" {
            assert_eq!(p.metodo, Metodo::Post);
            assert_eq!(q["symbol"], s);
            let ms = q["countdownTime"].parse::<u64>().unwrap();
            if ms == 0 {
                self.vencen.remove(s);
            } else {
                self.vencen.insert(s.into(), self.ahora + ms);
            }
            return Ok(json!({"symbol":s,"countdownTime":ms.to_string()}));
        }
        assert_eq!(p.ruta, "/fapi/v1/algoOrder");
        let id = &q["clientAlgoId"];
        assert!(id.len() <= 36);
        match p.metodo {
            Metodo::Post => {
                assert_eq!(q["symbol"], s);
                assert_eq!(q["algoType"], "CONDITIONAL");
                assert_eq!(q["type"], "STOP_MARKET");
                assert_eq!(q["workingType"], "MARK_PRICE");
                assert_eq!(q["closePosition"], "true");
                assert!(!q.contains_key("quantity") && !q.contains_key("reduceOnly"));
                assert!(!self.algos.contains_key(id));
                let del_mismo_lado = |v: &Value| {
                    v["symbol"] == s
                        && v["algoStatus"] == "NEW"
                        && v["positionSide"] == q["positionSide"]
                };
                if self.algos.values().any(del_mismo_lado) {
                    return Ok(json!({"code":-4130}));
                }
                let v = json!({"symbol":s, "algoId":self.algos.len()+1, "clientAlgoId":id,
                    "orderType":"STOP_MARKET","algoType":"CONDITIONAL","closePosition":true,
                    "workingType":"MARK_PRICE","side":q["side"],"positionSide":q["positionSide"],
                    "triggerPrice":q["triggerPrice"],"algoStatus":"NEW","triggerTime":0});
                self.algos.insert(id.clone(), v.clone());
                if std::mem::take(&mut self.perder_acuse) {
                    return Err("acuse perdido".into());
                }
                Ok(v)
            }
            Metodo::Get => Ok(self
                .algos
                .get(id)
                .cloned()
                .unwrap_or_else(|| json!({"code":-2013}))),
            Metodo::Delete => {
                let v = self.algos.get_mut(id).unwrap();
                assert_eq!(v["symbol"], s);
                if v["algoStatus"] != "NEW" {
                    return Err("ya terminó".into());
                }
                v["algoStatus"] = "CANCELED".into();
                Ok(json!({"clientAlgoId":id, "algoId":v["algoId"], "code":"200","msg":"success"}))
            }
            _ => panic!("método inesperado"),
        }
    }
}

#[derive(Default)]
struct Simulada {
    probar_freno: bool,
    plaza: Mutex<Plaza>,
    heredadas: Mutex<Vec<Value>>,
    historicas: Mutex<usize>,
}

impl Bolsa for Simulada {
    fn ahora(&self) -> u64 {
        self.plaza.lock().unwrap().ahora
    }
    fn paradas(&self) -> Option<&Mutex<Vec<Value>>> {
        Some(&self.heredadas)
    }
    async fn auxiliar(&self, s: &str, p: Peticion) -> Resultado<Value> {
        self.plaza.lock().unwrap().procesar(s, p)
    }
    async fn cuenta(&self, contrastar: bool) -> Resultado<Cuenta> {
        if self.probar_freno {
            if contrastar {
                tokio::time::sleep(Duration::from_millis(80)).await;
                return Ok(cuenta(0.2, 39.));
            }
            let mut c = cuenta(0., 50.);
            c.posiciones = [(A.into(), 1.), (B.into(), -1.)].into();
            c.marcas = [(A.into(), 100.), (B.into(), 100.)].into();
            return Ok(c);
        }
        let posiciones = self.plaza.lock().unwrap().posiciones.clone();
        Ok(Cuenta {
            marcas: posiciones.keys().map(|s| (s.clone(), 100.0)).collect(),
            posiciones,
            patrimonio: INICIO,
            ..Default::default()
        })
    }
    async fn abiertas(&self) -> Resultado<Abiertas> {
        let mut p = self.plaza.lock().unwrap();
        p.consultas += 1;
        if let Some(comun) = p.caducar_al_consultar.take() {
            let orden = p.algos.values_mut().next().unwrap();
            orden["algoStatus"] = "EXPIRED".into();
            let aviso = json!({"caid": orden["clientAlgoId"], "X": "EXPIRED"});
            oido::abre(&comun).aviso_parada(&aviso);
        }
        if p.sin_red || p.sin_lista {
            return Err("consulta sin red".into());
        }
        Ok(p.esperando.clone())
    }
    async fn reservada(&self) -> Resultado<()> {
        if self.plaza.lock().unwrap().sin_condicionales {
            return Err("sin condicionales".into());
        }
        *self.heredadas.lock().unwrap() = self.plaza.lock().unwrap().vivas();
        Ok(())
    }
    async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
        match dato {
            Dato::Hora => Ok(Value::Null),
            Dato::Minutos { .. } => {
                *self.historicas.lock().unwrap() += 1;
                tokio::time::sleep(Duration::from_secs(10)).await;
                Err("tarde".into())
            }
            _ => Err("sin precios".into()),
        }
    }
    async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
        Ok(SEIS
            .into_iter()
            .map(|s| (s.into(), reglas_prueba()))
            .collect())
    }
    async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
        let mut plaza = self.plaza.lock().unwrap();
        assert!(p.no_abre());
        let (lado, q) = p.esperado.unwrap();
        let x = plaza.posiciones.remove(&p.simbolo).unwrap();
        assert_eq!(x, if lado == Lado::Compra { -q } else { q });
        plaza.cierre = Some(p.consulta.clone());
        Ok(Respuesta::Parte {
            llenado: q,
            sigue: false,
        })
    }
}

#[tokio::test]
async fn caducidad_durante_abiertas_impide_firmar_relevo() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    oido::abre(&m.comun).oscuras = Some(2.);
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    let c = b.cuenta(true).await.unwrap();
    assert!(oido::abre(&m.comun).cubierta(A, 1., b.ahora()));
    b.plaza.lock().unwrap().caducar_al_consultar = Some(m.comun.clone());
    let reglas = Mapa::from([(A.into(), reglas_prueba())]);
    let firma = m.entregar(&b, &c, &reglas, T, &mut vec![]).await.unwrap();
    assert!(!oido::abre(&m.comun).cubierta(A, 1., b.ahora()));
    assert!(!firma);
}

fn iniciar() -> (Arc<Simulada>, Motor) {
    let b = Arc::new(Simulada::default());
    {
        let mut p = b.plaza.lock().unwrap();
        p.avanzar(T);
        p.posiciones.insert(A.into(), 1.0);
    }
    let mut m = motor();
    m.iniciar_paradas(b.as_ref(), true);
    (b, m)
}

#[tokio::test(start_paused = true)]
async fn la_parada_rechazada_no_libera_el_contrato() {
    for rechazo in [None, Some(-1111)] {
        let (b, mut m) = iniciar();
        b.plaza.lock().unwrap().niega = rechazo;
        {
            let mut c = oido::abre(&m.comun);
            c.tope = Some(14.);
            c.oscuras = Some(2.);
            let mut foto = Cuenta {
                patrimonio: 50.,
                ..Cuenta::default()
            };
            foto.posiciones.insert(A.into(), 1.);
            c.fotos.push(foto);
            c.marcas.insert(A.into(), (T, 100.));
        }
        pulso(&b, &mut m, 0, 100., false).await;
        let libre = oido::abre(&m.comun).libre_para("X", T);
        assert_eq!(libre, Some(if rechazo.is_some() { 0. } else { 100. }));
    }
}

/// Se va la luz. Lo que esperaba abrir se retira solo; la posición conserva su parada, y también lo que esperaba en su contrato, que
/// esa misma parada cubre. El 29 de diciembre de 2026, a los 135 segundos, se habían ido las cuatro paradas.
#[tokio::test(start_paused = true)]
async fn se_va_la_luz_y_la_parada_sigue_puesta() {
    for oscuras in [None, Some(2.)] {
        let (b, mut m) = iniciar();
        oido::abre(&m.comun).oscuras = oscuras;
        let esperan = Abiertas::from([(7, A.into()), (8, B.into())]);
        b.plaza.lock().unwrap().esperando = esperan.clone();
        m.registro.pendientes = esperan;
        pulso(&b, &mut m, 0, 100., false).await;
        assert_eq!(b.plaza.lock().unwrap().vencen.len(), 2);
        pulso(&b, &mut m, 30_000, 100., false).await;
        pulso(&b, &mut m, 31_000, 100., false).await;
        {
            let mut p = b.plaza.lock().unwrap();
            assert_eq!(p.vencen.keys().collect::<Vec<_>>(), [B]);
            p.avanzar(T + 31_000 + 135_000);
            assert_eq!(p.vivas().len(), 1);
            assert_eq!(p.esperando, Abiertas::from([(7, A.into())]));
        }
        // Lo que se lleva está cubierto hacia su lado, y sólo mientras Binance lo haya confirmado hace poco
        let a = &m.registro.diario.seguros[A];
        let cubre = [Some(Lado::Compra), Some(Lado::Venta), None].map(|l| a.cubre(l, T + 31_000));
        assert_eq!(cubre, [true, false, false]);
        assert!(!a.cubre(Some(Lado::Compra), T + 30_000 + 120_000));
    }
}

/// Mientras la parada está por confirmar no se toca el temporizador: ni se quita el que hay ni se pone uno que se la lleve.
#[tokio::test(start_paused = true)]
async fn con_la_parada_en_duda_el_temporizador_se_queda_como_este() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    let duda = |m: &mut Motor| {
        let a = m.registro.diario.seguros.get_mut(A).unwrap();
        a.vivas.values_mut().for_each(|v| v.1 = 0);
    };
    duda(&mut m);
    m.renovar(&b, T + 45_000, false);
    assert_eq!(m.auxiliares.len(), 1);
    while let Some(fin) = m.auxiliares.join_next().await {
        m.acuse_parada(fin.unwrap(), T + 45_000);
    }
    assert_eq!(b.plaza.lock().unwrap().vencen[A], T + 30_000 + 120_000);
    // Confirmada, fuera. Y en duda otra vez, no se vuelve a poner
    pulso(&b, &mut m, 91_000, 100., false).await;
    pulso(&b, &mut m, 92_000, 100., false).await;
    assert!(b.plaza.lock().unwrap().vencen.is_empty());
    duda(&mut m);
    m.renovar(&b, T + 140_000, false);
    assert!(m.auxiliares.is_empty());
}

/// Sin órdenes que esperen, el temporizador ya no protege de nada y se llevaría la parada: se quita aunque esté por confirmar.
#[tokio::test(start_paused = true)]
async fn lo_lleno_con_la_parada_en_camino_quita_el_temporizador() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100., false).await;
    assert!(b.plaza.lock().unwrap().vencen.contains_key(A));
    m.registro.pendientes.clear();
    b.plaza.lock().unwrap().perder_acuse = true;
    pulso(&b, &mut m, 30_000, 100., false).await;
    let mut p = b.plaza.lock().unwrap();
    assert!(p.vencen.is_empty());
    p.avanzar(T + 200_000);
    assert_eq!(p.vivas().len(), 1);
}

/// Un no al quitarlo se repite a los diez segundos: a los treinta, uno de sesenta ya podría haberse llevado la parada.
#[tokio::test(start_paused = true)]
async fn un_no_al_quitar_el_temporizador_se_repite_antes_de_que_venza() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    b.plaza.lock().unwrap().niega = Some(-1001);
    pulso(&b, &mut m, 31_000, 100., false).await;
    assert!(b.plaza.lock().unwrap().vencen.contains_key(A));
    b.plaza.lock().unwrap().niega = None;
    pulso(&b, &mut m, 40_999, 100., false).await;
    assert!(b.plaza.lock().unwrap().vencen.contains_key(A));
    pulso(&b, &mut m, 41_000, 100., false).await;
    assert!(b.plaza.lock().unwrap().vencen.is_empty());
}

#[tokio::test(start_paused = true)]
async fn reloj_corto_se_renueva_a_veinte() {
    let (b, mut m) = iniciar();
    oido::abre(&m.comun).oscuras = Some(2.);
    m.registro.pendientes.insert(7, A.into());
    for (ms, fin) in [(0, 60_000), (19_999, 60_000), (20_000, 80_000)] {
        b.plaza.lock().unwrap().avanzar(T + ms);
        m.renovar(&b, T + ms, false);
        while let Some(fin) = m.auxiliares.join_next().await {
            m.acuse_parada(fin.unwrap(), T + ms);
        }
        assert_eq!(b.plaza.lock().unwrap().vencen[A], T + fin);
    }
}

async fn pulso(b: &Arc<Simulada>, m: &mut Motor, ms: u64, marca: f64, fin: bool) {
    b.plaza.lock().unwrap().avanzar(T + ms);
    let mut c = b.cuenta(false).await.unwrap();
    c.marcas.insert(A.into(), marca);
    let mut o = de_bolsa(Mapa::new());
    let mut reglas = Mapa::new();
    for s in SEIS {
        o.saltos.insert(s.into(), 0.21);
        reglas.insert(s.into(), reglas_prueba());
    }
    m.cuidar(
        b,
        &Foto {
            ahora: T + ms,
            cuenta: Some(&c),
            objetivo: Some(&o),
            reglas: &reglas,
            libros: &Mapa::new(),
            referencia: None,
            confiable: true,
        },
    );
    m.renovar(b, T + ms, fin);
    while let Some(fin) = m.auxiliares.join_next().await {
        m.acuse_parada(fin.unwrap(), T + ms);
    }
}

#[tokio::test(start_paused = true)]
async fn diez_segundos_de_velas_no_retrasan_la_parada_ni_el_cierre() {
    let (b, mut m) = iniciar();
    pulso(&b, &mut m, 0, 100., false).await;
    b.plaza.lock().unwrap().avanzar(T + 29_000);
    let v = json!({A:{"propio":-0.2,"antes":35,"sesiones":[[T-72*HORA_MS,T+MINUTO_MS]]}});
    let a = Aperturas::lee(v.to_string().as_bytes()).unwrap();
    let mut minutos = abierta::Minutero::default();
    let inicio = Instant::now();
    minutos.pide_cierres(&b, &a);
    tokio::time::sleep(Duration::from_secs(1)).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    minutos.pide_cierres(&b, &a);
    tokio::task::yield_now().await;
    assert_eq!(*b.historicas.lock().unwrap(), 1);
    assert_eq!(b.plaza.lock().unwrap().vivas().len(), 1);
    m.registro.diario.liquidando = true;
    let c = b.cuenta(false).await.unwrap();
    let salen = decide(&mut m, b.ahora(), &c, None);
    assert!(salen.iter().any(|p| p.simbolo == A && p.no_abre()));
    assert!(inicio.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn con_tope_la_primera_posicion_ya_pide_parada() {
    let (b, mut m) = iniciar();
    oido::abre(&m.comun).tope = Some(14.);
    pulso(&b, &mut m, 0, 100., false).await;
    let vivas = b.plaza.lock().unwrap().vivas();
    assert_eq!(vivas.len(), 1);
    assert_eq!(vivas[0]["positionSide"], "LONG");
    assert_eq!(numero(&vivas[0]["triggerPrice"]).unwrap(), 89.5);
    pulso(&b, &mut m, 250, 100., false).await;
    drop(m);
    let mut p = b.plaza.lock().unwrap();
    assert_eq!(p.vivas(), vivas);
    p.avanzar(T + 1_000);
    assert_eq!(p.caer(A), 10.5);
    assert!(!p.posiciones.contains_key(A));
}

#[tokio::test]
async fn espera_treinta_segundos_y_sustituye_solo_fuera_de_banda_o_al_invertir() {
    let (b, mut m) = iniciar();
    let vivas = || b.plaza.lock().unwrap().vivas();
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 29_999, 100.0, false).await;
    assert!(vivas().is_empty());
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    let primera = vivas().pop().unwrap();
    assert_eq!(primera["side"], "SELL");
    assert_eq!(primera["positionSide"], "LONG");
    assert_eq!(numero(&primera["triggerPrice"]).unwrap(), 89.5);
    pulso(&b, &mut m, 31_000, 105.0, false).await;
    assert_eq!(vivas(), std::slice::from_ref(&primera));
    // Sale la vieja y en la vuelta siguiente entra la nueva: Binance no admite dos en el mismo lado
    b.plaza.lock().unwrap().perder_acuse = true;
    pulso(&b, &mut m, 32_000, 110.0, false).await;
    assert!(vivas().is_empty());
    pulso(&b, &mut m, 32_250, 110.0, false).await;
    for t in [33_000, 43_000, 44_000] {
        assert_eq!(vivas().len(), 1);
        pulso(&b, &mut m, t, 110.0, false).await;
    }
    assert_eq!(vivas().len(), 1);
    assert_eq!(numero(&vivas()[0]["triggerPrice"]).unwrap(), 98.45);
    pulso(&b, &mut m, 48_000, 105.0, false).await;
    pulso(&b, &mut m, 49_000, 105.0, false).await;
    assert_eq!(vivas().len(), 1);
    assert_eq!(numero(&vivas()[0]["triggerPrice"]).unwrap(), 93.97);
    b.plaza.lock().unwrap().posiciones.insert(A.into(), -3.0);
    pulso(&b, &mut m, 50_000, 100.0, false).await;
    pulso(&b, &mut m, 51_000, 100.0, false).await;
    let ultima = vivas();
    assert_eq!(ultima.len(), 1);
    assert_eq!(ultima[0]["side"], "BUY");
    assert_eq!(ultima[0]["positionSide"], "SHORT");
    assert_eq!(numero(&ultima[0]["triggerPrice"]).unwrap(), 110.5);
}

#[test]
fn un_no_de_binance_se_lee_y_de_un_fallo_suyo_se_duda() {
    let codigo = |http, texto| super::parada::contestacion(http, texto).map(|v| v["code"].as_i64());
    assert_eq!(codigo(200, r#"{"symbol":"A"}"#), Ok(None));
    assert_eq!(codigo(400, r#"{"code":-4130,"msg":"x"}"#), Ok(Some(-4130)));
    assert_eq!(codigo(400, r#"{"code":-2013,"msg":"x"}"#), Ok(Some(-2013)));
    for texto in [r#"{"code":-1008,"msg":"x"}"#, "<html>", ""] {
        let duda = codigo(503, texto).unwrap().unwrap();
        assert!(DUDOSOS.contains(&duda));
    }
    assert!(codigo(400, "<html>").is_err());
}

/// El caso que debe fallar: Binance no admite ninguna, e insistir se come el peso de todos o el cupo de salir.
#[tokio::test]
async fn si_binance_no_admite_ninguna_se_insiste_poco_y_se_puede_salir() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    b.plaza.lock().unwrap().niega = Some(-2021);
    let antes = oido::abre(&m.comun).cupo.quedan(A, 33);
    // Hasta el final del ciclo del cupo, que dura diez minutos
    for ms in (0..600).map(|s| 1_000 * s) {
        pulso(&b, &mut m, ms, 100.0, false).await;
        assert!(ms < 30_000 || m.bloqueada(A, T + ms));
    }
    assert_eq!(oido::abre(&m.comun).cupo.quedan(A, 33), antes);
    {
        let p = b.plaza.lock().unwrap();
        let cuantas = |que: &str| p.peticiones.iter().filter(|x| x.1.contains(que)).count();
        assert_eq!((cuantas("countdown"), cuantas("STOP_MARKET")), (20, 10));
    }
    // Y al acabar no se queda esperando a que diga que sí
    b.plaza.lock().unwrap().posiciones.clear();
    m.registro.pendientes.clear();
    assert!(!m.limpia());
    for ms in [599_250, 599_500] {
        pulso(&b, &mut m, ms, 100.0, true).await;
    }
    assert!(m.limpia());
}

/// El caso que debe fallar: hay una parada que el programa no conoce, y pedir la suya cada diez segundos se come el cupo de salir.
#[tokio::test]
async fn si_binance_dice_que_ya_hay_una_no_se_insiste_ni_se_gasta_el_cupo() {
    let (b, mut m) = iniciar();
    let ajena = json!({"symbol":A,"clientAlgoId":"de_otro","side":"SELL","positionSide":"LONG",
        "triggerPrice":"80","algoStatus":"NEW"});
    (b.plaza.lock().unwrap().algos).insert("de_otro".into(), ajena);
    let antes = oido::abre(&m.comun).cupo.quedan(A, 33);
    // Hasta el final del ciclo del cupo, que dura diez minutos
    for ms in (0..600).map(|s| 1_000 * s) {
        pulso(&b, &mut m, ms, 100.0, false).await;
        assert!(ms < 30_000 || m.bloqueada(A, T + ms));
    }
    let puestas = |b: &Arc<Simulada>| {
        let p = b.plaza.lock().unwrap();
        (p.peticiones.iter())
            .filter(|(metodo, q, _, _)| *metodo == Metodo::Post && q.contains("STOP_MARKET"))
            .count()
    };
    assert_eq!(puestas(&b), 1);
    assert_eq!(oido::abre(&m.comun).cupo.quedan(A, 33), antes);
    // Al irse la otra, a los diez minutos pone la suya
    b.plaza.lock().unwrap().algos.clear();
    pulso(&b, &mut m, 630_000, 100.0, false).await;
    assert_eq!(puestas(&b), 2);
    assert!(!m.bloqueada(A, T + 630_000));
}

// Quitar «a.renovar = 0» del acuse impediría volver incluso tras la retirada confirmada.
#[tokio::test]
async fn vuelta_espera_la_parada_y_el_acuse_del_temporizador() {
    let (b, mut m) = iniciar();
    m.espera = Some(HORA_MS);
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    {
        let mut p = b.plaza.lock().unwrap();
        assert_eq!((p.vivas().len(), p.vencen.len()), (1, 1));
        p.posiciones.clear();
        p.niega = Some(-1003);
    }
    m.registro.pendientes.clear();
    let plana = cuenta(0.0, 890.0);
    paso(&mut m, T + 31_000, &plana, None);
    for ms in [31_000, 32_000] {
        pulso(&b, &mut m, ms, 100.0, false).await;
        if ms == 32_000 {
            assert!(!oido::abre(&m.comun).cupo.vivas[m.indice].contains(A));
        }
        paso(&mut m, T + ms, &plana, None);
    }
    assert!(!m.limpia());
    {
        let mut p = b.plaza.lock().unwrap();
        assert!(p.vivas().is_empty() && !p.vencen.is_empty());
        p.niega = None;
    }
    pulso(&b, &mut m, 62_000, 100.0, false).await;
    assert!(m.limpia() && b.plaza.lock().unwrap().vencen.is_empty());
    let libre = T + 62_000;
    paso(&mut m, libre, &plana, None);
    assert!(!pide_abrir(&mut m, libre + HORA_MS - 1, 890.0));
    assert!(pide_abrir(&mut m, libre + HORA_MS, 890.0));
}
// Renovar nunca quita nada: si se mirase antes la lista, una que no llega dejaría vencer los dos temporizadores.
#[tokio::test]
async fn un_503_en_dos_relojes_se_repite_sin_esperar_a_la_lista_incluso_tras_reiniciar() {
    let (b, mut m) = iniciar();
    m.registro.pendientes = Abiertas::from([(7, A.into()), (8, B.into())]);
    let error = parada::contestacion(503, "sin respuesta").unwrap();
    b.plaza.lock().unwrap().niega = error["code"].as_i64();
    pulso(&b, &mut m, 0, 100., false).await;
    let bytes = serde_json::to_vec(&m.registro).unwrap();
    let mut m = Motor::nuevo(serde_json::from_slice(&bytes).unwrap(), T + 1);
    m.iniciar_paradas(b.as_ref(), true);
    {
        let mut p = b.plaza.lock().unwrap();
        p.niega = None;
        p.sin_red = true;
        p.posiciones.clear();
    }
    pulso(&b, &mut m, 30_000, 100., false).await;
    {
        let mut p = b.plaza.lock().unwrap();
        assert_eq!((p.consultas, p.vencen.len()), (0, 0));
        p.sin_red = false;
        p.sin_lista = true;
    }
    pulso(&b, &mut m, 40_000, 100., false).await;
    let p = b.plaza.lock().unwrap();
    assert_eq!((p.consultas, p.vencen.len()), (0, 2));
}

// Sin adelantar `renovar` al arrancar, se espera al turno siguiente con el temporizador en duda.
#[tokio::test]
async fn tras_el_corte_se_mira_ya_el_reloj_que_quedo_en_duda() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100., false).await;
    // Se apunta en el diario y se va la luz antes de que salga
    b.plaza.lock().unwrap().avanzar(T + 45_000);
    m.renovar(&b, T + 45_000, false);
    let bytes = serde_json::to_vec(&m.registro).unwrap();
    drop(m);
    b.plaza.lock().unwrap().avanzar(T + 46_000);
    let mut m = Motor::nuevo(serde_json::from_slice(&bytes).unwrap(), T + 46_000);
    m.iniciar_paradas(b.as_ref(), true);
    pulso(&b, &mut m, 46_000, 100., false).await;
    let p = b.plaza.lock().unwrap();
    assert_eq!((p.consultas, p.vencen[A]), (0, T + 166_000));
}

// Sin conservar renovar en el diario, se empezaría a contar con el reloj aún puesto.
#[tokio::test]
async fn la_vuelta_sobrevive_al_reinicio_con_parada_y_reloj_sin_acuse() {
    let (b, mut m) = iniciar();
    m.espera = Some(HORA_MS);
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    m.registro.pendientes.clear();
    b.plaza.lock().unwrap().posiciones.clear();
    let plana = cuenta(0., 890.);
    paso(&mut m, T + 31_000, &plana, None);
    let bytes = serde_json::to_vec(&m.registro).unwrap();
    drop(m);
    b.reservada().await.unwrap();
    let mut m = Motor::nuevo(serde_json::from_slice(&bytes).unwrap(), T + 32_000);
    m.espera = Some(HORA_MS);
    m.iniciar_paradas(b.as_ref(), true);
    m.contrastar_cuenta = false;
    b.plaza.lock().unwrap().niega = Some(-1000);
    for ms in [32_000, 33_000] {
        pulso(&b, &mut m, ms, 100., false).await;
        paso(&mut m, T + ms, &plana, None);
    }
    assert_eq!(m.registro.diario.vuelta, Some(Vuelta::Cerrando));
    assert!(!m.limpia());
    {
        let mut p = b.plaza.lock().unwrap();
        assert!(p.vivas().is_empty() && p.vencen.contains_key(A));
        p.niega = None;
    }
    pulso(&b, &mut m, 62_000, 100., false).await;
    assert_eq!(b.plaza.lock().unwrap().consultas, 1);
    let libre = T + 62_000;
    paso(&mut m, libre, &plana, None);
    assert!(m.limpia() && b.plaza.lock().unwrap().vencen.is_empty());
    assert_eq!(m.registro.diario.vuelta, Some(Vuelta::Desde(libre)));
    assert!(!pide_abrir(&mut m, libre + HORA_MS - 1, 890.));
    assert!(pide_abrir(&mut m, libre + HORA_MS, 890.));
}

// Una lista que aún muestra la orden impide desarmar su temporizador tras perder el acuse.
#[tokio::test]
async fn no_se_apaga_un_reloj_dudoso_con_una_orden_viva() {
    let (b, mut m) = iniciar();
    m.espera = Some(HORA_MS);
    m.registro.pendientes.insert(7, A.into());
    b.plaza.lock().unwrap().posiciones.clear();
    pulso(&b, &mut m, 0, 100., false).await;
    m.registro.pendientes.clear();
    m.registro.diario.liquidando = true;
    b.plaza.lock().unwrap().niega = Some(-1000);
    pulso(&b, &mut m, 1000, 100., false).await;
    {
        let mut p = b.plaza.lock().unwrap();
        p.niega = None;
        p.esperando.insert(8, A.into());
    }
    pulso(&b, &mut m, 31_000, 100., false).await;
    assert!(!m.limpia() && b.plaza.lock().unwrap().vencen.contains_key(A));
    b.plaza.lock().unwrap().esperando.clear();
    // Mirar la lista pesa cuarenta: se repite al minuto, no a los diez segundos
    pulso(&b, &mut m, 90_999, 100., false).await;
    assert_eq!(b.plaza.lock().unwrap().consultas, 1);
    assert!(!m.limpia());
    pulso(&b, &mut m, 91_000, 100., false).await;
    assert_eq!(b.plaza.lock().unwrap().consultas, 2);
    assert!(m.limpia() && b.plaza.lock().unwrap().vencen.is_empty());
}

// Quitar «d.liquidando = self.espera.is_some() ...» impediría soltar el cierre al llegar el acuse.
#[tokio::test]
async fn vuelta_a_medianoche_espera_el_reloj_del_dia_anterior() {
    let (b, mut m) = iniciar();
    let medianoche = (dia_utc(T) + 1) * MS_POR_DIA_UTC;
    m.espera = Some(HORA_MS);
    b.plaza.lock().unwrap().posiciones.clear();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, medianoche - T - 10_000, 100.0, false).await;
    m.registro.pendientes.clear();
    assert!(!pide_abrir(&mut m, medianoche - 1, 890.0));
    assert!(!pide_abrir(&mut m, medianoche, 890.0));
    pulso(&b, &mut m, medianoche - T + 1, 100.0, false).await;
    assert!(pide_abrir(&mut m, medianoche + 2, 890.0));
}

#[tokio::test]
async fn tras_el_corte_adopta_y_al_terminar_no_quedan_paradas_ni_relojes() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    let original = b.plaza.lock().unwrap().vivas();
    assert_eq!(original.len(), 1);
    b.plaza.lock().unwrap().sin_red = true;
    m.cuidar(
        &b,
        &Foto {
            ahora: T + 35_000,
            cuenta: None,
            objetivo: None,
            reglas: &Mapa::new(),
            libros: &Mapa::new(),
            referencia: None,
            confiable: true,
        },
    );
    pulso(&b, &mut m, 45_000, 100.0, false).await;
    drop(m);
    b.plaza.lock().unwrap().sin_red = false;
    b.reservada().await.unwrap();
    let mut m = motor();
    m.iniciar_paradas(b.as_ref(), true);
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 55_000, 100.0, false).await;
    assert_eq!(b.plaza.lock().unwrap().vivas(), original);
    b.plaza.lock().unwrap().posiciones.clear();
    assert!(despedir(b.as_ref()).await.is_err());
    m.registro.pendientes.clear();
    for t in [58_000, 59_000, 60_000] {
        pulso(&b, &mut m, t, 100.0, true).await;
    }
    assert!(m.limpia());
    assert!(despedir(b.as_ref()).await.unwrap().is_none());
    let p = b.plaza.lock().unwrap();
    assert!(p.vivas().is_empty() && p.vencen.is_empty());
    assert!(p
        .peticiones
        .iter()
        .any(|(_, q, _, _)| q.ends_with("countdownTime=0")));
    assert!(!m.bloqueada(A, T + 60_000));
}

#[tokio::test(start_paused = true)]
async fn de_la_marca_al_primer_cierre_con_ochenta_ms_de_red() {
    let b = Simulada {
        probar_freno: true,
        ..Default::default()
    };
    b.plaza.lock().unwrap().avanzar(T);
    for antes in [true, false] {
        let mut m = motor();
        m.freno = Some(0.20);
        m.registro.diario.dia = Some(dia_utc(T));
        m.registro.diario.inicio = Some(50.);
        oido::abre(&m.comun).marcas = [(A.into(), (T, 95.)), (B.into(), (T, 106.))].into();
        let inicio = Instant::now();
        if antes {
            tokio::time::sleep(Duration::from_millis(29_999)).await;
        }
        let (foto, alerta) = cuenta_con_marcas(&b, &m.comun, antes, Some(40.), &mut None).await;
        assert_eq!(alerta, (!antes).then_some(T));
        let pedidos = paso(&mut m, T, &foto.unwrap(), None);
        assert!(pedidos[0].no_abre() && pedidos[0].precio.is_none());
        let ms = inicio.elapsed().as_millis();
        assert_eq!(ms, if antes { 30_079 } else { 80 });
    }
}

#[tokio::test]
async fn al_volver_del_corte_cierra_el_llenado_tardio_y_concilia_las_dos_listas() {
    let (b, mut m) = iniciar();
    {
        let mut p = b.plaza.lock().unwrap();
        p.posiciones.insert(A.into(), 0.25);
        p.esperando = Abiertas::from([(7, B.into()), (8, C.into())]);
        m.registro.pendientes = p.esperando.clone();
        m.registro.siguiente = 9;
    }
    for ms in [0, 30_000, 45_000] {
        pulso(&b, &mut m, ms, 100., false).await;
    }
    let diario = m.registro.clone();
    drop(m);
    {
        let mut p = b.plaza.lock().unwrap();
        p.sin_red = true;
        p.avanzar(T + 50_000);
        assert_eq!(p.esperando.remove(&7).as_deref(), Some(B));
        p.posiciones.insert(B.into(), 0.25);
        // Sin proceso nadie ha puesto la parada del llenado nuevo.
        assert_eq!(p.vivas().len(), 1);
        assert_eq!(p.vivas()[0]["symbol"], A);
        p.avanzar(T + 164_999);
        assert!(p.esperando.contains_key(&8));
        p.avanzar(T + 165_000);
        assert!(p.esperando.is_empty() && p.posiciones.len() == 2);
    }
    assert!(b.abiertas().await.is_err());
    b.plaza.lock().unwrap().sin_red = false;
    b.reservada().await.unwrap();
    let mut m = Motor::nuevo(diario, b.ahora());
    m.iniciar_paradas(b.as_ref(), true);
    m.tamano = 14.;
    let pendientes = m.gestionar(b.ahora(), &Mapa::new(), true, None).unwrap();
    assert_eq!(pendientes.len(), 2);
    for p in pendientes {
        assert_eq!(p.metodo, Metodo::Get);
        m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2013}"#), 10_000);
    }
    assert!(m.revisar_abiertas());
    m.confirmar(&b.abiertas().await.unwrap(), b.ahora())
        .unwrap();
    assert!(m.contrastar_cuenta && m.registro.pendientes.is_empty());
    m.resueltas.clear();
    let mut c = b.cuenta(true).await.unwrap();
    c.patrimonio = 44.99;
    m.contrastar_cuenta = false;
    let reglas = b.contratos().await.unwrap();
    let salir = m
        .decidir(Foto {
            ahora: b.ahora(),
            cuenta: Some(&c),
            objetivo: None,
            reglas: &reglas,
            libros: &Mapa::new(),
            referencia: Some((dia_utc(T), 50.)),
            confiable: true,
        })
        .unwrap();
    assert_eq!(salir.len(), 2);
    for p in salir {
        assert_eq!(p.esperado, Some((Lado::Venta, 0.25)));
        m.respuesta(&p, b.orden(&p).await, 10_100);
    }
    assert!(despedir(b.as_ref()).await.is_err());
    for ms in [176_000, 177_000, 178_000, 179_000] {
        pulso(&b, &mut m, ms, 100., true).await;
    }
    m.resueltas.clear();
    let finalizada = b.cuenta(true).await.unwrap();
    assert!(m.a_cero(Some(&finalizada)) && m.limpia());
    assert!(despedir(b.as_ref()).await.unwrap().is_none());
    let p = b.plaza.lock().unwrap();
    assert!(p.posiciones.is_empty() && p.esperando.is_empty());
    assert!(p.vivas().is_empty() && p.vencen.is_empty());
}

#[tokio::test]
async fn salto_sin_programa_y_seis_ordenes_en_el_servidor() {
    async fn perdida(activa: bool) -> f64 {
        let (b, mut m) = iniciar();
        m.iniciar_paradas(b.as_ref(), activa);
        {
            let mut p = b.plaza.lock().unwrap();
            p.posiciones = [A, B, C].map(|s| (s.to_owned(), 1.0)).into();
            p.esperando = SEIS
                .into_iter()
                .zip(1..)
                .map(|(s, id)| (id, s.into()))
                .collect();
            m.registro.pendientes = p.esperando.clone();
        }
        for ms in [0, 30_000, 44_999, 45_000] {
            pulso(&b, &mut m, ms, 100.0, false).await;
        }
        drop(m);
        let mut p = b.plaza.lock().unwrap();
        assert_eq!((p.posiciones.len(), p.esperando.len()), (3, 6));
        assert_eq!(p.vivas().len(), if activa { 3 } else { 0 });
        assert_eq!(
            p.peticiones.iter().filter(|(_, _, w, _)| *w == 10).count(),
            if activa { 12 } else { 0 }
        );
        p.avanzar(T + 50_000);
        let perdida = p.caer(A);
        p.avanzar(T + 164_999);
        assert_eq!(p.esperando.len(), 6);
        p.avanzar(T + 165_000);
        if activa {
            // Se van las que no tenían parada. Donde la hay siguen las dos cosas: lo que se llene lo cierra ella
            let quedan: Vec<_> = p.esperando.values().map(String::as_str).collect();
            assert_eq!(quedan, [A, B, C]);
            assert!(!p.posiciones.contains_key(A));
            assert_eq!((p.posiciones.len(), p.vivas().len()), (2, 2));
        } else {
            assert!(p.peticiones.is_empty());
            assert_eq!((p.posiciones.len(), p.esperando.len()), (3, 6));
        }
        perdida
    }
    assert_eq!((perdida(true).await, perdida(false).await), (10.5, 20.0));
}

#[tokio::test]
async fn al_saltar_solo_frena_ese_contrato_una_hora_incluso_si_se_reinicia() {
    let (b, mut m) = iniciar();
    for t in [0, 30_000] {
        pulso(&b, &mut m, t, 100.0, false).await;
    }
    let disco = serde_json::to_vec(&m.registro).unwrap();
    drop(m);
    {
        let mut p = b.plaza.lock().unwrap();
        p.avanzar(T + 40_000);
        p.caer(A);
    }
    let mut m = Motor::nuevo(serde_json::from_slice(&disco).unwrap(), T + 41_000);
    m.iniciar_paradas(b.as_ref(), true);
    for t in [41_000, 53_000, 54_000] {
        pulso(&b, &mut m, t, 100.0, false).await;
        assert!(m.bloqueada(A, T + t));
    }
    assert!(!m.bloqueada(B, T + 54_000));
    assert!(m.bloqueada(A, T + 40_000 + HORA_MS - 1));
    assert!(!m.bloqueada(A, T + 40_000 + HORA_MS));
}

#[tokio::test]
async fn dos_minutos_sin_parada_no_impiden_salir_ni_operar_otro_contrato() {
    let (b, mut m) = iniciar();
    b.plaza.lock().unwrap().sin_red = true;
    for ms in [0, 30_000, 119_999] {
        pulso(&b, &mut m, ms, 100.0, false).await;
    }
    assert!(!m.bloqueada(A, T + 119_999));
    pulso(&b, &mut m, 120_000, 100.0, false).await;
    assert!(m.bloqueada(A, T + 120_000));
    assert!(!m.bloqueada(B, T + 120_000));
    let t = T + 130_000;
    let o = de_bolsa([(A.to_owned(), (0.5, 100.0)), (B.to_owned(), (0.5, 100.0))].into());
    let c = b.cuenta(false).await.unwrap();
    let reglas = [A, B].map(|s| (s.to_owned(), reglas_prueba())).into();
    let libros = [A, B]
        .map(|s| {
            (
                s.to_owned(),
                Cotizacion {
                    compra: 100.0,
                    venta: 100.01,
                    hora_ms: t,
                },
            )
        })
        .into();
    let foto = || Foto {
        ahora: t,
        cuenta: Some(&c),
        objetivo: Some(&o),
        reglas: &reglas,
        libros: &libros,
        referencia: Some((dia_utc(T), INICIO)),
        confiable: true,
    };
    // Todavía no ha contestado la protección. Mesa ya puede enviar tanto entradas como salidas.
    m.cuidar(&b, &foto());
    assert!(!m.auxiliares.is_empty());
    let altas = m.decidir(foto()).unwrap();
    assert!(altas.iter().any(|p| p.simbolo == B && !p.no_abre()));
    assert!(!altas.iter().any(|p| p.simbolo == A && !p.no_abre()));
    m.registro.diario.liquidando = true;
    assert!(m
        .decidir(foto())
        .unwrap()
        .iter()
        .any(|p| p.simbolo == A && p.no_abre()));
}

#[tokio::test]
async fn veinticinco_contratos_cuentan_una_vez_y_conservan_el_cupo_de_salida() {
    let (b, mut m) = iniciar();
    let mut reglas = Mapa::new();
    for i in 0..25 {
        let s = format!("B{i}USDT");
        reglas.insert(s.clone(), reglas_prueba());
        m.registro.pendientes.insert(i, s);
    }
    for ms in [0, 30_000, 45_000, 60_000] {
        let ahora = T + ms;
        b.plaza.lock().unwrap().avanzar(ahora);
        let mut c = Cuenta::default();
        for s in reglas.keys() {
            c.posiciones.insert(s.clone(), 1.0);
            c.marcas.insert(s.clone(), 100.0);
        }
        m.cuidar(
            &b,
            &Foto {
                ahora,
                cuenta: Some(&c),
                objetivo: None,
                reglas: &reglas,
                libros: &Mapa::new(),
                referencia: None,
                confiable: true,
            },
        );
        m.renovar(&b, ahora, false);
        while let Some(fin) = m.auxiliares.join_next().await {
            m.acuse_parada(fin.unwrap(), ahora);
        }
    }
    {
        let p = b.plaza.lock().unwrap();
        // Sin historial de la posición heredada, se usa el suelo del 5 %.
        assert_eq!(p.vivas().len(), 25);
        let a_95 = |v: &Value| numero(&v["triggerPrice"]) == Ok(95.0);
        assert!(p.vivas().iter().all(a_95));
        assert_eq!(p.peticiones.iter().map(|x| x.2).sum::<usize>(), 500);
        assert_eq!(p.peticiones.iter().map(|x| x.3).sum::<usize>(), 25);
    }
    m.registro.pendientes.retain(|_, s| s.as_str() == "B0USDT");
    let objetivo = de_bolsa([("B0USDT".into(), (0.1, 100.0))].into());
    let cuenta = Cuenta {
        patrimonio: INICIO,
        ..Default::default()
    };
    let mut r = Ronda::nueva(&objetivo, &cuenta, &reglas, 100, 1.0).unwrap();
    r.contratos = Some(1);
    m.ronda = Some(r);
    m.gestionar(T + 60_000, &Mapa::new(), true, None).unwrap();
    assert_eq!(oido::abre(&m.comun).cupo.quedan("B0USDT", 1).abrir, 87);
    assert_eq!(oido::abre(&m.comun).cupo.quedan("B0USDT", 1).cerrar, 112);

    // Al cambiar de lado sale una y en la vuelta siguiente entra la otra: el contrato nunca cuenta dos veces.
    let mut c = cuenta;
    for s in reglas.keys() {
        c.posiciones
            .insert(s.clone(), if s == "B0USDT" { -1.0 } else { 1.0 });
        c.marcas.insert(s.clone(), 100.0);
    }
    for (ms, vivas, quedan) in [(61_000, 24, 87), (61_250, 25, 86)] {
        let ahora = T + ms;
        m.cuidar(
            &b,
            &Foto {
                ahora,
                cuenta: Some(&c),
                objetivo: None,
                reglas: &reglas,
                libros: &Mapa::new(),
                referencia: None,
                confiable: true,
            },
        );
        while let Some(fin) = m.auxiliares.join_next().await {
            m.acuse_parada(fin.unwrap(), ahora);
        }
        assert_eq!(b.plaza.lock().unwrap().vivas().len(), vivas);
        m.gestionar(ahora, &Mapa::new(), true, None).unwrap();
        assert_eq!(oido::abre(&m.comun).cupo.quedan("B0USDT", 1).abrir, quedan);
    }
}

#[test]
fn la_marca_de_una_posicion_lineal_respeta_el_signo_y_no_inventa_un_precio() {
    let mut c = Cuenta::default();
    c.marca(A, 2.0, &json!("95"), &json!("10"));
    c.marca(B, -3.0, &json!("98"), &json!("-6"));
    c.marca(C, 0.0, &json!("95"), &json!("10"));
    assert_eq!(
        c.marcas,
        Mapa::from([(A.to_owned(), 100.0), (B.to_owned(), 100.0)])
    );
}

#[tokio::test]
async fn ni_el_otro_motor_ni_un_identificador_parecido_se_apropian_de_la_parada() {
    let (b, mut m) = iniciar();
    for t in [0, 30_000] {
        pulso(&b, &mut m, t, 100.0, false).await;
    }
    let v = b.plaza.lock().unwrap().vivas().pop().unwrap();
    assert!(parada::leer(&v).is_some());
    for (campo, valor) in [
        ("clientAlgoId", json!("manual")),
        ("symbol", json!(B)),
        ("closePosition", json!(false)),
        ("orderType", json!("TAKE_PROFIT_MARKET")),
        ("side", json!("BUY")),
    ] {
        let mut ajena = v.clone();
        ajena[campo] = valor;
        assert!(parada::leer(&ajena).is_none());
    }
    let (monedas, mut bolsa) = Testnet::nueva("x", "x").unwrap().en_dos().unwrap();
    assert!(monedas.paradas().is_none());
    bolsa.de_bolsa.set([A.to_owned()].into()).unwrap();
    bolsa
        .en_usdc
        .set(contrato::EnUsdc::del_catalogo(&json!({"symbols":[]}), false).unwrap())
        .ok()
        .unwrap();
    for (habilitada, fila, acepta) in [
        (false, v.clone(), false),
        (true, v, true),
        (true, json!({"symbol":A,"clientAlgoId":"manual"}), false),
    ] {
        bolsa.paradas = habilitada.then(Mutex::default);
        bolsa.respuestas = Some(Mutex::new(
            [
                (Metodo::Get, ABIERTAS, Ok("[]".into())),
                (Metodo::Get, CONDICIONALES, Ok(json!([fila]).to_string())),
            ]
            .into(),
        ));
        assert_eq!(bolsa.sin_ajenas().await.is_ok(), acepta);
    }
}

#[tokio::test]
async fn sin_la_opcion_un_diario_con_reloj_no_hace_ninguna_peticion() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100.0, false).await;
    pulso(&b, &mut m, 30_000, 100.0, false).await;
    let mut m = Motor::nuevo(m.registro, T + 90_000);
    m.iniciar_paradas(b.as_ref(), false);
    b.plaza.lock().unwrap().peticiones.clear();
    pulso(&b, &mut m, 91_000, 120.0, false).await;
    pulso(&b, &mut m, 92_000, 100.0, true).await;
    assert!(b.plaza.lock().unwrap().peticiones.is_empty());
}

#[tokio::test]
async fn al_recuperar_internet_busca_el_id_antes_de_repetir_y_con_parada_quita_el_reloj() {
    let (b, mut m) = iniciar();
    m.registro.pendientes.insert(7, A.into());
    pulso(&b, &mut m, 0, 100.0, false).await;
    b.plaza.lock().unwrap().sin_red = true;
    for t in [30_000, 45_000, 60_000, 120_000] {
        pulso(&b, &mut m, t, 100.0, false).await;
    }
    assert!(m.bloqueada(A, T + 120_000));
    b.plaza.lock().unwrap().sin_red = false;
    for t in [130_000, 131_000, 132_000] {
        pulso(&b, &mut m, t, 100.0, false).await;
    }
    assert!(!m.bloqueada(A, T + 132_000));
    let p = b.plaza.lock().unwrap();
    assert_eq!(p.vivas().len(), 1);
    assert!(!p.vencen.contains_key(A));
    let mut relojes = p
        .peticiones
        .iter()
        .filter(|(_, q, _, _)| q.contains("countdownTime="));
    assert!(relojes.next_back().unwrap().1.ends_with("countdownTime=0"));
    assert_eq!(
        p.peticiones.iter().filter(|(_, _, _, n)| *n == 1).count(),
        2
    );
}

#[tokio::test]
async fn si_binance_cancela_una_parada_sin_cerrar_la_posicion_se_repone() {
    let (b, mut m) = iniciar();
    for t in [0, 30_000] {
        pulso(&b, &mut m, t, 100.0, false).await;
    }
    b.plaza.lock().unwrap().algos.values_mut().next().unwrap()["algoStatus"] = "CANCELED".into();
    pulso(&b, &mut m, 89_999, 100.0, false).await;
    assert_eq!(b.plaza.lock().unwrap().peticiones.len(), 1);
    for t in [90_000, 91_000] {
        pulso(&b, &mut m, t, 100.0, false).await;
    }
    let p = b.plaza.lock().unwrap();
    assert_eq!(p.vivas().len(), 1);
    assert_eq!(p.peticiones[1].0, Metodo::Get);
    assert_eq!(p.peticiones[1].2, 1);
    assert!(!m.bloqueada(A, T + 91_000));
}

#[tokio::test]
async fn un_escalon_grande_no_provoca_reemplazos_al_mismo_precio() {
    let (b, mut m) = iniciar();
    let f = Filtro::new(0.1, 0.001, 5.0);
    let reglas = [(
        A.to_owned(),
        Reglas {
            limite: f,
            ..reglas_prueba()
        },
    )]
    .into();
    let mut c = b.cuenta(false).await.unwrap();
    c.marcas.insert(A.into(), 1.0);
    for ms in [0, 30_000, 31_000, 32_000] {
        let ahora = T + ms;
        b.plaza.lock().unwrap().avanzar(ahora);
        m.cuidar(
            &b,
            &Foto {
                ahora,
                cuenta: Some(&c),
                objetivo: None,
                reglas: &reglas,
                libros: &Mapa::new(),
                referencia: None,
                confiable: true,
            },
        );
        while let Some(r) = m.auxiliares.join_next().await {
            m.acuse_parada(r.unwrap(), ahora);
        }
    }
    let p = b.plaza.lock().unwrap();
    assert_eq!(p.peticiones.len(), 1);
    assert_eq!(numero(&p.vivas()[0]["triggerPrice"]).unwrap(), 0.9);
}

#[tokio::test(start_paused = true)]
async fn cambio_quita_una_posicion_cubierta_sin_liquidar_las_demas() {
    let (b, mut m) = iniciar();
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30_000, 100., false).await;
    assert!(!m.registro.diario.seguros[A].vivas.is_empty());
    b.plaza.lock().unwrap().posiciones.insert(C.into(), -2.);
    b.reservada().await.unwrap();
    let ruta = diario_relevo("en_marcha");
    let archivo = ruta.with_extension("orden");
    let cambios = Cambios::nuevo(archivo.clone());
    let cfg = Configuracion {
        bolsa: true,
        estado: &ruta,
        alto: &ruta.with_extension("alto"),
        cambia: Some(&cambios),
        referencia: Some((dia_utc(T), INICIO)),
        ..Default::default()
    };
    let orden = json!({"numero":1,"desde":T+31_000,"entorno":{"TG_CARTERA_BOLSA_QUITA":A}});
    std::fs::write(archivo, orden.to_string()).unwrap();
    cambios
        .lector(&cfg, Mapa::new(), None)
        .unwrap()
        .revisar(T)
        .unwrap();
    let receta = Receta::Bolsa(ajustes(&cfg).unwrap());
    let lazo = vigilar(b.clone(), receta, m.registro, cfg);
    let comprueba = async {
        tokio::time::sleep(Duration::from_secs(1)).await;
        {
            let mut p = b.plaza.lock().unwrap();
            assert!(p.cierre.is_none() && !p.vivas().is_empty());
            p.avanzar(T + 31_000);
        }
        for _ in 0..80 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let p = b.plaza.lock().unwrap();
            if let Some(ref q) = p.cierre {
                assert!(q.starts_with("symbol=TSLAUSDT&") && q.ends_with("&positionSide=LONG"));
                assert_eq!(p.posiciones, Mapa::from([(C.into(), -2.)]));
                return;
            }
        }
        panic!("no salió la excluida");
    };
    tokio::select! {r=lazo=>panic!("fin prematuro {r:?}"),_=comprueba=>{}}
}

#[tokio::test(start_paused = true)]
pub(super) async fn altas_con_reloj_en_tres_tandas() {
    let (b, mut m) = iniciar();
    oido::abre(&m.comun).oscuras = Some(2.);
    for (ms, n) in [(0, 19), (10000, 19), (20000, 21), (21000, 1)] {
        if ms > 0 {
            tokio::time::advance(Duration::from_millis(if ms == 21000 {
                1000
            } else {
                10000
            }))
            .await;
        }
        b.plaza.lock().unwrap().avanzar(T + ms);
        let nombres: Vec<_> = (0..n).map(|i| format!("R{ms}X{i}")).collect();
        for s in &nombres {
            assert!(!m.registro.con_reloj(s, None, T + ms));
        }
        m.renovar(&b, T + ms, false);
        while let Some(r) = m.auxiliares.join_next().await {
            m.acuse_parada(r.unwrap(), T + ms + 200);
        }
        for s in &nombres {
            assert_eq!(m.registro.con_reloj(s, None, T + ms), ms != 21000);
        }
    }
    assert_eq!(oido::abre(&m.comun).relojes.len(), 59);
    tokio::time::advance(Duration::from_secs(39)).await;
    b.plaza.lock().unwrap().avanzar(T + 60000);
    m.renovar(&b, T + 60000, false);
    while let Some(r) = m.auxiliares.join_next().await {
        m.acuse_parada(r.unwrap(), T + 60200);
    }
    assert!(m.registro.con_reloj("R21000X0", None, T + 60_000));
    assert!(b.plaza.lock().unwrap().vencen.contains_key("R21000X0"));
}

#[tokio::test(start_paused = true)]
async fn lista_normal_caida_no_prorroga_relevo() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    oido::abre(&m.comun).oscuras = Some(2.);
    b.plaza.lock().unwrap().posiciones.insert(A.into(), 0.6);
    let c = b.cuenta(true).await.unwrap();
    let reglas = b.contratos().await.unwrap();
    let mut pedidos = Vec::new();
    m.plazo_entrega(T, true);
    for (avance, cantidad) in [(119, 0), (1, 1), (1, 1)] {
        tokio::time::advance(Duration::from_secs(avance)).await;
        m.reducir_sin_lista(T, &c, &reglas, &mut pedidos).unwrap();
        assert_eq!(pedidos.len(), cantidad);
    }
    assert!(pedidos[0].no_abre());
}

#[tokio::test(start_paused = true)]
pub(super) async fn relevo_con_lista_caida_y_utc_atras() {
    let (b, mut m) = iniciar();
    m.indice = 1;
    oido::abre(&m.comun).oscuras = Some(2.);
    pulso(&b, &mut m, 0, 100., false).await;
    pulso(&b, &mut m, 30000, 100., false).await;
    let c = b.cuenta(true).await.unwrap();
    let reglas = b.contratos().await.unwrap();
    let mut pedidos = Vec::new();
    b.plaza.lock().unwrap().sin_condicionales = true;
    for segundos in [0, 119, 1] {
        tokio::time::advance(Duration::from_secs(segundos)).await;
        b.plaza.lock().unwrap().avanzar(if segundos == 119 {
            T + 35000
        } else {
            T + 30000
        });
        m.plazo_entrega(T - 1, false);
        let desde = m.plazo_entrega(b.ahora(), true);
        assert!(!m
            .entregar(&b, &c, &reglas, desde, &mut pedidos)
            .await
            .unwrap());
        if segundos != 1 {
            assert!(pedidos.is_empty());
        }
    }
    assert_eq!(pedidos.len(), 1);
    assert!(pedidos[0].no_abre());
}

#[tokio::test(start_paused = true)]
pub(super) async fn apagar_despues_de_cada_acuse() {
    let (b, mut m) = iniciar();
    b.plaza.lock().unwrap().posiciones.insert(A.into(), 0.6);
    let mut foto = b.cuenta(true).await.unwrap();
    foto.patrimonio = 50.;
    {
        let mut c = oido::abre(&m.comun);
        c.tope = Some(14.);
        c.oscuras = Some(2.);
        c.fotos.push(foto.clone());
        c.marcas = Mapa::from([(A.into(), (T, 100.)), (B.into(), (T, 100.))]);
    }
    let mut objetivo = de_bolsa(Mapa::new());
    let reglas = Mapa::from([(A.into(), reglas_prueba())]);
    for (paso, salto, resto) in [(0, 0.05, 0), (1, 0.20, 100), (2, 0.20, 40), (3, 0.20, 40)] {
        let t = T + paso;
        let comprobar = || {
            let plaza = b.plaza.lock().unwrap();
            let cubierta = plaza.vivas().iter().any(|v| {
                v["symbol"] == A && v["positionSide"] == "LONG" && v["closePosition"] == true
            });
            let descubierto = if cubierta {
                0.
            } else {
                plaza.posiciones[A].abs() * 100.
            };
            assert!(descubierto + f64::from(resto) <= 100.);
            cubierta
        };
        oido::abre(&m.comun)
            .reservas
            .insert(B.into(), (0., f64::from(resto) / 100.));
        objetivo.saltos.insert(A.into(), salto);
        m.cuidar(
            &b,
            &Foto {
                ahora: t,
                cuenta: Some(&foto),
                objetivo: Some(&objetivo),
                reglas: &reglas,
                libros: &Mapa::new(),
                referencia: None,
                confiable: true,
            },
        );
        while let Some(r) = m.auxiliares.join_next().await {
            comprobar();
            m.acuse_parada(r.unwrap(), t);
            comprobar();
        }
        assert_eq!(comprobar(), paso != 2);
    }
}
