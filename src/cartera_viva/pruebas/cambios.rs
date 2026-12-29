use super::*;

fn ruta() -> PathBuf {
    let d = carpeta_propia();
    std::fs::create_dir_all(&d).unwrap();
    d.join("cambio.json")
}

fn escribir(n: u64, desde: u64, entorno: Value) {
    let v = json!({"numero":n,"desde":desde,"entorno":entorno});
    std::fs::write(ruta(), v.to_string()).unwrap();
}

fn base() -> Configuracion<'static> {
    Configuracion {
        bolsa: true,
        ..Default::default()
    }
}

#[test]
fn a_medias_se_reintenta_y_tres_dias_atras_se_aplica_una_vez() {
    let c = Cambios::nuevo(ruta());
    let mut l = c.lector(&base(), Mapa::new(), None).unwrap();
    std::fs::write(ruta(), br#"{"numero":1,"desde":"#).unwrap();
    assert!(l.revisar(T).is_err());
    l.revisar(T).unwrap(); // Un solo aviso por los mismos bytes truncados.
    assert!(c.tomar(T, 0).is_none());
    escribir(
        1,
        T.saturating_sub(3 * MS_POR_DIA_UTC),
        json!({"TG_CARTERA_BOLSA_QUITA":"AMDUSDT"}),
    );
    l.revisar(T).unwrap();
    let hecho = c.tomar(T, 0).unwrap();
    assert!(hecho.ajustes.quita.contains("AMDUSDT"));
    assert!(c.tomar(T, 1).is_none());
}

/// Cada noche se elige la regla del día siguiente. El caso que debe fallar: que para cambiarla haya que parar, o que entre una con
/// otra huella y se quede sin ninguna.
#[test]
fn la_regla_de_entre_semana_se_cambia_sin_parar() {
    let c = Cambios::nuevo(ruta());
    let inicial = Mapa::from([("TG_CARTERA_BOLSA_EN_UNO".into(), "1.12".into())]);
    let mut l = c.lector(&base(), inicial, None).unwrap();
    let f = ruta().with_extension("regla");
    let regla = |quita: &str| json!({"quita": [quita], "reglas": [{"nota": 14}]}).to_string();
    let pide = |n, huella: String| {
        escribir(
            n,
            T,
            json!({"TG_CARTERA_BOLSA_SEMANA_REGLA": f, "TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256": huella}),
        );
    };
    for (n, quita) in [(1, "AUSDT"), (2, "BUSDT")] {
        std::fs::write(&f, regla(quita)).unwrap();
        pide(n, sha256_hex(regla(quita).as_bytes()));
        l.revisar(T).unwrap();
        let a = &c.tomar(T, n - 1).unwrap().ajustes;
        assert_eq!(a.quita_semana, [quita.to_owned()].into());
        assert!(a.repartidor.is_some());
    }
    pide(3, "0".repeat(64));
    assert!(l.revisar(T).unwrap_err().contains("firmado"));
    assert!(c.tomar(T, 2).is_none());
}

#[test]
fn huella_ajena_y_variable_prohibida_no_reemplazan_al_preparado() {
    let c = Cambios::nuevo(ruta());
    let mut l = c.lector(&base(), Mapa::new(), None).unwrap();
    escribir(2, T + 1, json!({"TG_CARTERA_BOLSA_EN_UNO":"0.5"}));
    l.revisar(T).unwrap();
    let f = ruta().with_extension("datos");
    std::fs::write(&f, br#"{"AMDUSDT":[]}"#).unwrap();
    escribir(
        3,
        T,
        json!({"TG_CARTERA_BOLSA_RESULTADOS":f,"TG_CARTERA_BOLSA_RESULTADOS_SHA256":"0".repeat(64)}),
    );
    assert!(l.revisar(T).unwrap_err().contains("firmado"));
    escribir(4, T, json!({"TG_CARTERA_SEIS":"0"}));
    assert!(l.revisar(T).unwrap_err().contains("TG_CARTERA_SEIS"));
    assert!(c.tomar(T, 0).is_none());
    assert_eq!(c.tomar(T + 1, 0).unwrap().ajustes.en_uno, Some(0.5));
}

#[tokio::test(start_paused = true)]
async fn reinicio_entre_hecho_y_guardar_y_luego_otro_parcial() {
    let c = Cambios::nuevo(ruta());
    escribir(7, T, json!({"TG_CARTERA_BOLSA_EN_UNO":"0.6"}));
    c.lector(&base(), Mapa::new(), None)
        .unwrap()
        .revisar(T)
        .unwrap();
    assert_eq!(c.tomar(T, 0).unwrap().hecho.numero, 7);
    let otra = Cambios::nuevo(ruta());
    let mut r = motor().registro;
    let _tarea = otra.iniciar(&base(), &r, None, || T).unwrap();
    r.diario.cambio = Some(otra.tomar(T + 1, 0).unwrap().hecho.clone());
    let archivo = ruta().with_extension("diario");
    r.guardar(&archivo).unwrap();
    escribir(8, T, json!({"TG_CARTERA_BOLSA_PIERDE":"0.1"}));
    let leido = Registro::leer(&archivo, r.cuenta).unwrap();
    let fin = Cambios::nuevo(ruta());
    fin.lector(&base(), Mapa::new(), leido.diario.cambio.as_ref())
        .unwrap()
        .revisar(T + 2)
        .unwrap();
    let lote = fin.tomar(T + 2, 0).unwrap();
    assert_eq!(
        (lote.hecho.numero, lote.ajustes.en_uno, lote.ajustes.pierde),
        (8, Some(0.6), 0.1)
    );
}

/// El caso que debe fallar: un cambio baja el tope, hay que volver a calcular, y lo que esperaba en el libro se llena mientras
/// tanto. Lo vio el integrador.
#[test]
fn mientras_se_vuelve_a_calcular_no_espera_nada_en_el_libro() {
    let mut m = motor();
    let p = primero(&mut m);
    m.respuesta(&p, acuse(&p, "NEW", 100.0, 0.75, 0.0), 100);
    m.renovando = true;
    let p = paso(&mut m, T + 200, &cuenta(0.0, INICIO), None);
    unico(p, Metodo::Delete);
}

/// El caso que debe fallar: vuelve tras una caída, el archivo que ya había tomado no está, y sigue con lo de antes.
#[test]
fn si_no_puede_volver_a_lo_tomado_no_arranca() {
    let f = ruta().with_extension("resultados");
    let datos = br#"{"AMDUSDT":[]}"#;
    std::fs::write(&f, datos).unwrap();
    escribir(
        3,
        T,
        json!({"TG_CARTERA_BOLSA_RESULTADOS":f,"TG_CARTERA_BOLSA_RESULTADOS_SHA256":sha256_hex(datos)}),
    );
    let c = Cambios::nuevo(ruta());
    c.lector(&base(), Mapa::new(), None)
        .unwrap()
        .revisar(T)
        .unwrap();
    let hecho = c.tomar(T, 0).unwrap().hecho.clone();
    let vuelve = |h| {
        Cambios::nuevo(ruta())
            .lector(&base(), Mapa::new(), Some(h))
            .err()
    };
    assert_eq!(vuelve(&hecho), None);
    std::fs::write(&f, b"otra cosa").unwrap();
    assert!(vuelve(&hecho)
        .unwrap()
        .contains("no se puede volver al cambio 3"));
    std::fs::remove_file(&f).unwrap();
    assert!(vuelve(&hecho).is_some());
}

/// El caso que debe fallar: que el programa que recibe un relevo siga con los archivos del que se fue, o repita su cambio.
#[test]
fn quien_recibe_un_relevo_empieza_con_lo_suyo_y_no_repite_el_cambio() {
    escribir(7, T, json!({"TG_CARTERA_BOLSA_EN_UNO":"0.6"}));
    let cfg = Configuracion {
        hasta: Some(T + 9 * HORA_MS),
        ..base()
    };
    let suyo = Mapa::from([("TG_CARTERA_BOLSA_EN_UNO".into(), "0.9".into())]);
    let c = Cambios::nuevo(ruta());
    let del_otro = Arc::new(super::super::cambios::Hecho::solo_numero(7));
    let mut l = c.lector(&cfg, suyo, Some(&del_otro)).unwrap();
    l.revisar(T).unwrap();
    let lote = c.tomar(T, 0).unwrap();
    assert_eq!((lote.hecho.numero, lote.ajustes.en_uno), (7, Some(0.9)));
    assert_eq!(lote.hasta, cfg.hasta);
    assert!(c.tomar(T, 7).is_none());
    // El siguiente cambio va encima de lo suyo
    escribir(8, T, json!({"TG_CARTERA_BOLSA_PIERDE":"0.1"}));
    l.revisar(T).unwrap();
    let lote = c.tomar(T, 7).unwrap();
    assert_eq!((lote.ajustes.en_uno, lote.ajustes.pierde), (Some(0.9), 0.1));
}

#[tokio::test(start_paused = true)]
async fn el_segundo_sondeo_vuelve_a_pedir_la_hora() {
    let c = Cambios::nuevo(ruta());
    let (avisa, mut veces) = tokio::sync::mpsc::unbounded_channel();
    let _tarea = c
        .iniciar(&base(), &motor().registro, None, move || {
            let _ = avisa.send(());
            T
        })
        .unwrap();
    assert_eq!(veces.try_recv(), Ok(()));
    tokio::task::yield_now().await;
    tokio::time::advance(std::time::Duration::from_secs(5)).await;
    tokio::task::yield_now().await;
    assert_eq!(veces.try_recv(), Ok(()));
}

#[tokio::test(start_paused = true)]
async fn el_sondeo_usa_la_hora_de_la_cartera() {
    let c = Cambios::nuevo(ruta());
    escribir(1, T, json!({"TG_CARTERA_HASTA":(T+60_000).to_string()}));
    let _tarea = c.iniciar(&base(), &motor().registro, None, || T).unwrap();
    assert_eq!(c.tomar(T, 0).unwrap().hasta, Some(T + 60_000));
}

#[test]
fn el_mismo_archivo_se_recupera_al_corregir_la_hora() {
    let c = Cambios::nuevo(ruta());
    let mut l = c.lector(&base(), Mapa::new(), None).unwrap();
    escribir(1, T, json!({"TG_CARTERA_HASTA":(T+60_000).to_string()}));
    assert!(l.revisar(T + 60_000).is_err());
    l.revisar(T).unwrap();
    assert_eq!(c.tomar(T, 0).unwrap().hasta, Some(T + 60_000));
}

#[test]
fn ultima_hora_se_comprueba_tambien_al_aplicar() {
    let c = Cambios::nuevo(ruta());
    let cfg = Configuracion {
        hasta: Some(T + HORA_MS + 1),
        ..base()
    };
    let mut l = c.lector(&cfg, Mapa::new(), None).unwrap();
    for hasta in [T.to_string(), String::new()] {
        escribir(1, T, json!({"TG_CARTERA_HASTA":hasta}));
        assert!(l.revisar(T).is_err());
    }
    escribir(1, T, json!({"TG_CARTERA_HASTA":(T+3*HORA_MS).to_string()}));
    l.revisar(T).unwrap();
    assert!(c.tomar(T + 1, 0).is_none());
}

#[tokio::test(start_paused = true)]
async fn recoge_solo_a_la_hora_nueva() {
    let mut b = simulada(0);
    Arc::get_mut(&mut b).unwrap().espera = Some(true);
    let c = Cambios::nuevo(ruta());
    let cfg = Configuracion {
        estado: &ruta().with_extension("diario"),
        alto: &ruta().with_extension("alto"),
        referencia: Some((dia_utc(T), INICIO)),
        hasta: Some(T + 70 * MINUTO_MS),
        recoge: 10,
        cambia: Some(&c),
        ..Default::default()
    };
    escribir(
        1,
        T + MINUTO_MS,
        json!({"TG_CARTERA_HASTA":(T+90*MINUTO_MS).to_string()}),
    );
    c.lector(&cfg, Mapa::new(), None)
        .unwrap()
        .revisar(T)
        .unwrap();
    let r = vigilar(b.clone(), Arc::new(seis_nulo()), motor().registro, cfg)
        .await
        .unwrap();
    assert_eq!(r.diario.cambio.unwrap().numero, 1);
    let v = b.enviadas.lock().unwrap();
    assert!(
        v.len() == 1 && v[0].starts_with("80 ") && v[0].contains("GTX"),
        "{v:?}"
    );
}

#[tokio::test]
async fn aprendizaje_y_reingreso_sin_esperar_otra_hora() {
    let b = cerrada::pruebas::feria(None);
    let t = b.ahora();
    let reglas = cerrada::catalogo(&cerrada::pruebas::info()).unwrap();
    let cuenta = Cuenta {
        patrimonio: 2e3,
        ..Default::default()
    };
    let mut m = cerrada::Memoria::default();
    let cfg = Configuracion {
        quita_bolsa: Some("C05USDT"),
        ..base()
    };
    let antes = ajustes(&cfg).unwrap();
    let o = cerrada::calcular(&b, &reglas, corte_cada(HORA_MS, t), &antes, &cuenta, &mut m)
        .await
        .unwrap();
    assert!(o.pesos.values().any(|p| p.0 != 0.0));
    let mut r = Ronda::nueva(&o, &cuenta, &reglas, 7, 1.).unwrap();
    assert!(!r.nombres.iter().any(|s| s == "C05USDT"));
    let mut arbol = [0u8; 52];
    arbol[..6].copy_from_slice(b"BOLSA1");
    (arbol[8], arbol[28], arbol[32], arbol[36]) = (12, 1, 1, 255);
    let f = ruta().with_extension("modelo");
    std::fs::write(&f, arbol).unwrap();
    let c = Cambios::nuevo(ruta());
    escribir(
        1,
        t,
        json!({"TG_CARTERA_BOLSA_APRENDIDO":f,
        "TG_CARTERA_BOLSA_APRENDIDO_SHA256":sha256_hex(&arbol),"TG_CARTERA_BOLSA_QUITA":"",
        "TG_CARTERA_BOLSA_SEMANA_QUITA":"C04USDT"}),
    );
    let anterior = Mapa::from([("TG_CARTERA_BOLSA_QUITA".into(), "C05USDT".into())]);
    c.lector(&cfg, anterior, None).unwrap().revisar(t).unwrap();
    let lote = c.tomar(t, 0).unwrap();
    assert!(lote.ajustes.quita.is_empty());
    assert_eq!(lote.ajustes.quita_semana, ["C04USDT".to_owned()].into());
    let libros = leer_libros(&b.datos(Dato::Libros).await.unwrap(), t).unwrap();
    let mirada = abierta::Mirada::pide(&b, false).await.unwrap();
    let nuevo = cerrada::seleccion(o.ultima, &lote.ajustes, &cuenta, &reglas, &m, &libros).unwrap();
    let o = cerrada::repartir(nuevo, o.ultima, &mirada, t, &cuenta, &reglas, &mut m).unwrap();
    assert!(o.pesos.len() > 6 && o.pesos.values().all(|p| p.0 == 0.0));
    r.actualizar(&o, &cuenta, &reglas);
    let lista: Vec<_> = r.nombres.iter().map(String::as_str).collect();
    assert!(oido::canales(2, &lista).contains(&"c05usdt@bookTicker".into()));
    assert!(r.nombres.windows(2).all(|p| p[0] < p[1]));
}
