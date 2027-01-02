use super::*;
use data_pipeline::flate2::{write::GzEncoder, Compression};
use std::io::Write;

fn temporal() -> Resultado<PathBuf> {
    let p = env::temp_dir().join(format!("repaso-noche-{}", uuid::Uuid::now_v7()));
    fs::create_dir_all(&p)?;
    Ok(p)
}

// El oráculo se calculó con ticks_a_simula.v3.py sin modificar. El hash de
// la cola es el del miembro descomprimido, independiente de la fecha del ZIP.
fn oraculo(texto: &str, original: Option<&Path>) -> Resultado<()> {
    let caso: Value = serde_json::from_str(texto)?;
    let dir = temporal()?;
    for (nombre, v) in caso["entrada"].as_object().unwrap() {
        let datos = match original {
            Some(p) => {
                let b = fs::read(p.join(nombre))?;
                assert_eq!(v.as_str().unwrap(), sha256_hex(&b));
                b
            }
            None => hex::decode(v.as_str().unwrap())?,
        };
        fs::write(dir.join(nombre), datos)?;
    }
    let inicio = caso["desde"].as_u64().unwrap();
    let nombres: Vec<String> = serde_json::from_value(caso["monedas"].clone())?;
    let tramos = conversion::inventario(&dir, inicio, inicio + HORA / 2)?;
    let mut cortes = BTreeSet::new();
    let hora = conversion::convierte(&tramos, &nombres, inicio, &mut cortes)?;
    assert_eq!(hora.bien.iter().filter(|&&b| b == 1).count(), 1800);
    hora.guarda(&dir)?;
    let h = inicio / HORA;
    if original.is_none() {
        // Reanudar conserva los tres productos. Un byte roto obliga a rehacer esa hora.
        let firma = conversion::prepara(
            &dir,
            &tramos,
            &nombres,
            h,
            inicio,
            inicio + HORA / 2 - 1,
            &mut cortes,
        )?;
        let ruta = dir.join(format!("indice/{h}.bin"));
        fs::write(&ruta, b"roto")?;
        let rehecha = conversion::prepara(
            &dir,
            &tramos,
            &nombres,
            h,
            inicio,
            inicio + HORA / 2 - 1,
            &mut cortes,
        )?;
        assert_eq!(firma.archivos, rehecha.archivos);
        let destino = dir.join("seleccion");
        conversion::selecciona(&dir, &destino, h, &[false, true], &firma.archivos)?;
        let nuevo = fs::read(destino.join(format!("libro/{h}.bin")))?;
        let todos = fs::read(dir.join(format!("libro/{h}.bin")))?;
        assert_eq!(nuevo.len(), 3600 * 20);
        assert_eq!(&nuevo[..20], &todos[20..40]);
        let mut z = zip::ZipArchive::new(fs::File::open(destino.join(format!("cola/{h}.zip")))?)?;
        let mut b = Vec::new();
        z.by_name("cola.bin")?.read_to_end(&mut b)?;
        assert_eq!(&b[4..8], &1u32.to_le_bytes());
        assert!(b[3608..].chunks_exact(40).all(|f| f[4..6] == [0, 0]));
    }
    for clase in ["libro", "indice", "cola"] {
        let mut b = Vec::new();
        if clase == "cola" {
            let mut z = zip::ZipArchive::new(fs::File::open(dir.join(format!("cola/{h}.zip")))?)?;
            z.by_name("cola.bin")?.read_to_end(&mut b)?;
        } else {
            b = fs::read(dir.join(format!("{clase}/{h}.bin")))?;
        }
        assert_eq!(
            caso["esperado"][clase],
            json!([b.len(), sha256_hex(&b)]),
            "{clase}"
        );
    }
    Ok(())
}

#[test]
fn media_hora_detecta_un_byte_distinto_en_foto_indice_o_cola() -> Resultado<()> {
    oraculo(include_str!("media_hora.json"), None)
}

#[test]
#[ignore = "requiere sólo los tres gzip cerrados de las 04:00 UTC, sin cuenta ni simulación"]
fn media_hora_de_los_273_detecta_perdidas_al_filtrar_el_universo() -> Resultado<()> {
    let ruta = env::var_os("GRABACION_PRUEBA").ok_or("falta GRABACION_PRUEBA")?;
    oraculo(include_str!("media_completa.json"), Some(Path::new(&ruta)))
}

fn comprime(b: &[u8]) -> Resultado<Vec<u8>> {
    let mut g = GzEncoder::new(Vec::new(), Compression::fast());
    g.write_all(b)?;
    Ok(g.finish()?)
}

#[test]
fn detecta_el_trato_del_mismo_instante_y_el_retraso_del_lote_anterior() -> Resultado<()> {
    let d = temporal()?;
    let t = 1_798_430_400_000u64;
    for clase in ["libros", "tratos", "indice"] {
        let p = format!("{t};*;0;0\n");
        let fila = match clase {
            "libros" => "90;2;110;4",
            "tratos" => "104;2;0",
            _ => "103",
        };
        let resto = format!(
            "{t};XUSDT;{fila}\n{};*;1;2001\n{};*;0;0\n",
            t + 1000,
            t + 2000
        );
        let b = [comprime(p.as_bytes())?, comprime(resto.as_bytes())?].concat();
        fs::write(d.join(format!("{clase}_20261228_0400.csv.gz")), b)?;
    }
    let rutas = conversion::inventario(&d, t, t + HORA / 2)?;
    let hora = conversion::convierte(&rutas, &["XUSDT".into()], t, &mut BTreeSet::new())?;
    assert!(hora.libro[0][2].is_nan());
    assert_eq!(hora.libro[1][2], 104.);
    assert_eq!(&hora.bien[..3], &[0, 1, 1]);
    assert_eq!(hora.resumen[0], [0.; 3]);
    hora.guarda(&d)?;
    let mut z = zip::ZipArchive::new(fs::File::open(d.join("cola/499564.zip"))?)?;
    let mut b = Vec::new();
    z.by_name("cola.bin")?.read_to_end(&mut b)?;
    assert_eq!((b[3608 + 6], b[3648 + 6]), (4, 6));
    Ok(())
}

#[test]
fn detecta_un_zip_publico_cambiado_de_fecha() -> Resultado<()> {
    let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    z.start_file("prueba.csv", zip::write::FileOptions::default())?;
    z.write_all(
        b"open_time,open,high,low,close,volume,end,quote,count,buy\n86400000,2,3,1,2,5,0,10,2,4\n",
    )?;
    let b = z.finish()?.into_inner();
    assert_eq!(
        mercado::abre_zip(&b, 1, HORA)?[0].1,
        [2., 3., 1., 10., 2., 4.]
    );
    assert!(mercado::abre_zip(&b, 2, HORA).is_err());
    Ok(())
}

// Veinte series con variación y volumen suficientes para la selección real.
// Sólo se sustituye el transporte público. La conversión, los dos bosques,
// la mesa, la cuenta simulada y la publicación son los del binario.
fn simbolos() -> Vec<String> {
    (0..20).map(|i| format!("X{i:02}USDT")).collect()
}

pub(super) fn dia_inventado(
    s: &str,
    dia: u64,
    serie: &str,
    paso: u64,
) -> Resultado<Vec<(u64, [f64; 6])>> {
    let i = s[1..3].parse::<usize>()?;
    let mut filas = Vec::new();
    for k in 0..DIA / paso {
        let t = dia * DIA + k * paso;
        let fase = (t / paso) as f64 * (0.031 + 0.077 * i as f64);
        let p = 100.
            + i as f64
            + fase.sin() * if paso == HORA { 1.5 } else { 0.1 }
            + if serie == "indexPriceKlines" {
                0.01
            } else {
                0.
            };
        filas.push((t, [p, p + 0.1, p - 0.1, 100_000., 100., 400.]));
    }
    Ok(filas)
}

fn modelo() -> Vec<u8> {
    let mut b = b"BOLSA2\0\0".to_vec();
    b.extend(28u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    for _ in 0..2 {
        b.extend(0f64.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend([255, 0, 0, 0]);
        b.extend([0; 12]);
    }
    b
}

fn reglas() -> Value {
    let contratos:Vec<_>=simbolos().into_iter().map(|s|json!({
        "symbol":s,"quoteAsset":"USDT","marginAsset":"USDT","contractType":"TRADIFI_PERPETUAL",
        "status":"TRADING","onboardDate":1,"deliveryDate":4102444800000u64,
        "filters":[
            {"filterType":"PRICE_FILTER","tickSize":"0.01","minPrice":"0.01","maxPrice":"100000"},
            {"filterType":"LOT_SIZE","stepSize":"0.01","minQty":"0.01","maxQty":"100000"},
            {"filterType":"MARKET_LOT_SIZE","stepSize":"0.01","minQty":"0.01","maxQty":"100000"},
            {"filterType":"MIN_NOTIONAL","notional":"5"},
            {"filterType":"PERCENT_PRICE","multiplierDown":"0.8","multiplierUp":"1.2"}
        ]
    })).collect();
    json!({"symbols":contratos,"rateLimits":[]})
}

fn graba(raiz: &Path, desde: u64, hasta: u64) -> Resultado<()> {
    use std::fmt::Write as _;
    let nombres = simbolos();
    guarda_json(&raiz.join("exchangeInfo.json"), &reglas())?;
    for t in (desde..hasta).step_by((HORA / 2) as usize) {
        let fecha = chrono::DateTime::<Utc>::from_timestamp_millis(t as i64)
            .unwrap()
            .format("%Y%m%d_%H%M")
            .to_string();
        for clase in ["libros", "tratos", "indice"] {
            let mut texto = String::new();
            let fila = |i: usize, ms: u64| {
                let p = 100 + i;
                let v = match clase {
                    "libros" => format!("{p}.00;10;{p}.02;10"),
                    "indice" => format!("{p}.01"),
                    _ => format!("{p}.01;1;0"),
                };
                format!("{ms};{};{v}", nombres[i])
            };
            if clase != "tratos" {
                for i in 0..nombres.len() {
                    writeln!(&mut texto, "{}", fila(i, t - 1))?;
                }
            }
            for segundo in 0..1800 {
                let ms = t + segundo * 1000;
                writeln!(&mut texto, "{ms};*;1;0")?;
                writeln!(
                    &mut texto,
                    "{}",
                    fila(segundo as usize % nombres.len(), ms + 100)
                )?;
            }
            fs::write(
                raiz.join(format!("{clase}_{fecha}.csv.gz")),
                comprime(texto.as_bytes())?,
            )?;
        }
    }
    Ok(())
}

#[derive(PartialEq, Clone, Copy)]
enum Caso {
    Completa,
    GrabacionRota,
    Parado,
    Cambio,
    Invierno,
}

/// Cada cuatro horas, unos milisegundos tarde. El tipo cambia de contrato a contrato.
fn pagan(desde: u64, hasta: u64, tipo: f64) -> Vec<(u64, String, f64)> {
    (desde / HORA + 1..=hasta / HORA)
        .filter(|h| h % 4 == 0)
        .flat_map(|h| (0..).zip(simbolos()).map(move |(i, s)| (h, i, s)))
        .map(|(h, i, s)| (h * HORA + 3, s, tipo * f64::from(i % 3)))
        .collect()
}

fn escenario(raiz: &Path, caso: Caso) -> Resultado<NaiveDate> {
    let mes = if caso == Caso::Invierno { 12 } else { 9 };
    let noche = NaiveDate::from_ymd_opt(2026, mes, 14).unwrap();
    let (desde, hasta) = corrida::ventana(noche)?;
    let modelo = modelo();
    let sha = sha256_hex(&modelo);
    fs::write(raiz.join("semana.bin"), modelo)?;
    let regla = raiz.join("regla.json");
    guarda_json(
        &regla,
        &json!({"reglas":[{"desde":0,"dolares":100},{"desde":1500,"dolares":400}]}),
    )?;
    let huella_regla = huella(&regla)?;
    let config = json!({"bolsa":true,"bolsa_tamano":14,"parejas":0,"entorno":{
        "TG_CARTERA_TAMANO":"1","TG_CARTERA_BOLSA_CADA":"15","TG_CARTERA_BOLSA_SEMANA_CADA":"60",
        "TG_CARTERA_BOLSA_SEMANA":raiz.join("semana.bin"),"TG_CARTERA_BOLSA_SEMANA_SHA256":sha,
        "TG_CARTERA_BOLSA_SEMANA_REGLA":regla,"TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256":huella_regla,
        "TG_CARTERA_BOLSA_EN_UNO":"1.12","TG_CARTERA_BOLSA_PIERDE":"0.18",
        "TG_CARTERA_BOLSA_PARADA":"1","TG_CARTERA_BOLSA_DELANTE":"1","TG_CARTERA_RECOGE":"30"
    }});
    let grabacion = raiz.join("grabacion");
    let salidas = raiz.join("salidas");
    fs::create_dir_all(&salidas)?;
    fs::create_dir_all(&grabacion)?;
    guarda_json(&salidas.join("configuracion.json"), &config)?;
    let mut texto=format!("BOLSA SEMANA hasta=1 sha256={sha}\nBOLSA REPARTIDOR reglas=2 quita=0 sha256={huella_regla}\nBOLSA CADA 15 s\nBOLSA ENTRE SEMANA, CADA 60 s\nBOLSA EN UNO 1.12 PIERDE 0.18: cada contrato, lo suyo\nBOLSA TAMANO 14 veces 1000.00: 0 monedas\n");
    for (i, t) in (desde..hasta).step_by(MINUTO as usize).enumerate() {
        if caso == Caso::Parado && (100..105).contains(&i) {
            continue;
        }
        if caso == Caso::Cambio && i == 100 {
            texto.push_str(&format!(
                "CAMBIO HECHO numero=1 desde={t} entra={t} hasta=None {{}}\n"
            ));
        }
        if i == 1 {
            texto.push_str(
                "BOLSA ENTRE SEMANA, CON 1000 DOLARES Manda { desde: 0.0, dolares: 100.0 }\n",
            );
        }
        let dinero = if i == 0 { 1000 } else { 1010 };
        texto.push_str(&format!(
            "BOLSA CUENTA {t} patrimonio={dinero}.0000 posiciones=0\n"
        ));
    }
    guarda_json(
        &salidas.join(format!("llenados-{desde}.json")),
        &json!({"desde":desde,"hasta":hasta-MINUTO,"inicial":{},"cierre":{},
            "ordenes":[["X07USDT","a",1.,0.],["X07USDT","b",-1.,0.]],
            "ejecuciones":[[desde+1,"X07USDT","a","1",1.,50.,0.],[desde+2,"X07USDT","b","2",-1.,60.,0.]],
            "pagos":pagan(desde, hasta - MINUTO, 0.),"cobros":[],"empieza":[1000.,false,0]}),
    )?;
    fs::write(salidas.join("salida_20260913_190000.txt"), texto)?;
    if matches!(caso, Caso::Completa | Caso::Invierno) {
        graba(&grabacion, desde / DIA * DIA, hasta)?;
    }
    if caso == Caso::GrabacionRota {
        graba(&grabacion, desde, desde + HORA / 2)?;
    }
    Ok(noche)
}

fn repasar(raiz: &Path, noche: NaiveDate) -> Resultado<()> {
    pasada(raiz, noche, None)
}

fn pasada(raiz: &Path, noche: NaiveDate, libro: Option<&Path>) -> Resultado<()> {
    let trabajo = Trabajo {
        libro,
        grabacion: &raiz.join("grabacion"),
        salidas: &raiz.join("salidas"),
        configuracion: &raiz.join("salidas/configuracion.json"),
        carpeta: &raiz.join("repaso"),
        noche,
    };
    let mut p = mercado::Publicos::nuevos(trabajo.carpeta);
    p.inventados = true;
    let fin = trabajo.repasa(&mut p);
    assert_eq!(p.pedidos, 0);
    fin
}

#[test]
fn noche_inventada_detecta_capital_incorrecto_doble_apunte_y_corte_al_publicar() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    repasar(&raiz, noche)?;
    let dir = raiz.join("repaso");
    let csv = fs::read_to_string(dir.join("pares.csv"))?;
    assert_eq!(csv.lines().count(), 2);
    let apuntes = diario(&dir)?;
    let p = apuntes[0].par.as_ref().unwrap();
    assert_eq!(p.lectura.dinero, 1000.);
    assert_eq!(
        p.simulacion.identidad.regla,
        huella(&raiz.join("regla.json"))?
    );
    assert!((p.de_verdad - 0.01).abs() < 1e-12);
    assert_eq!(p.simulado, 0.);
    assert!(p.simulacion.decisiones > 100);
    assert!(p.parada);
    fs::write(dir.join("pares.csv"), "interrumpido")?;
    repasar(&raiz, noche)?;
    assert_eq!(diario(&dir)?.len(), 1);
    assert_eq!(csv, fs::read_to_string(dir.join("pares.csv"))?);
    // Sustituir únicamente la simulación por la de mañana debe fallar aun con CSV.
    let archivo = dir.join(noche.to_string()).join("simulado.json");
    let mut ajena: Simulacion = lee_json(&archivo)?;
    ajena.identidad.desde += DIA;
    ajena.identidad.hasta += DIA;
    guarda_json(&archivo, &ajena)?;
    assert!(repasar(&raiz, noche)
        .unwrap_err()
        .to_string()
        .contains("no son la misma noche"));
    assert_eq!(
        fs::read_to_string(dir.join("pares.csv"))?.lines().count(),
        1
    );
    Ok(())
}

fn excluye(caso: Caso, motivo: &str) -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, caso)?;
    for _ in 0..2 {
        let error = repasar(&raiz, noche).unwrap_err().to_string();
        assert!(error.contains(motivo), "{error}");
    }
    let dir = raiz.join("repaso");
    let a = diario(&dir)?;
    assert_eq!(a.len(), 1);
    assert!(a[0].par.is_none() && a[0].estado == "excluida");
    assert!(a[0].motivo.as_ref().unwrap().contains(motivo));
    assert_eq!(
        fs::read_to_string(dir.join("pares.csv"))?.lines().count(),
        1
    );
    Ok(())
}
#[test]
fn una_media_hora_ausente_no_se_convierte_en_negociacion_cero() -> Resultado<()> {
    excluye(Caso::GrabacionRota, "falta tratos")
}
#[test]
fn dos_extremos_presentes_no_ocultan_una_parada_intermedia() -> Resultado<()> {
    excluye(Caso::Parado, "programa interrumpido")
}
#[test]
fn un_cambio_hecho_no_se_pierde_aunque_los_extremos_coincidan() -> Resultado<()> {
    excluye(Caso::Cambio, "cambió la regla")
}
#[test]
fn una_simulacion_ajena_con_el_mismo_dinero_y_modelo_no_se_empareja() {
    let id = Identidad {
        noche: "2026-09-14".into(),
        estrategia: ESTRATEGIA.into(),
        desde: 1_789_344_000_000,
        hasta: 1_789_392_600_000,
        dinero: "1000".into(),
        inicial: BTreeMap::new(),
        base: "1000".into(),
        aprendido: "a".into(),
        regla: "b".into(),
        opciones: "c".into(),
        origen: "cinta".into(),
        mercado: "d".into(),
        version: VERSION.into(),
    };
    let mut s = Simulacion {
        volumen: BTreeMap::new(),
        identidad: id.clone(),
        patrimonio: 1000.,
        decisiones: 123,
    };
    assert!(s.coteja(&id).is_ok());
    assert!(serde_json::to_value(&id).unwrap().get("inicial").is_none());
    s.identidad.inicial.insert("X".into(), (1., 90., 100.));
    assert!(s.coteja(&id).is_err());
    s.identidad.inicial.clear();
    s.identidad.noche = "2026-09-15".into();
    assert!(s
        .coteja(&id)
        .unwrap_err()
        .to_string()
        .contains("no son la misma noche"));
    s.identidad.noche = id.noche.clone();
    s.identidad.hasta += 1;
    assert!(s.coteja(&id).is_err());
}
#[test]
fn la_ventana_usa_el_calendario_del_motor_en_verano_invierno_y_festivo() -> Resultado<()> {
    let fecha = |m, d| NaiveDate::from_ymd_opt(2026, m, d).unwrap();
    for (mes, dia, hora) in [(9, 14, 13), (12, 14, 14)] {
        let (a, b) = corrida::ventana(fecha(mes, dia))?;
        assert_eq!(b % DIA, hora * HORA + HORA / 2);
        assert_eq!(b - a, 13 * HORA + HORA / 2);
    }
    assert!(corrida::ventana(fecha(12, 25)).is_err());
    Ok(())
}

#[test]
fn gzip_truncado_aunque_tenga_pulsos_no_da_una_hora_valida() -> Resultado<()> {
    let dir = temporal()?;
    let inicio = 1_798_430_400_000;
    let mut b = comprime(format!("{inicio};*;1;0\n").as_bytes())?;
    b.truncate(b.len() - 5);
    for tipo in ["libros", "tratos", "indice"] {
        fs::write(dir.join(format!("{tipo}_20261228_0400.csv.gz")), &b)?;
    }
    let rutas = conversion::inventario(&dir, inicio, inicio + HORA / 2)?;
    assert!(
        conversion::convierte(&rutas, &["XUSDT".into()], inicio, &mut BTreeSet::new()).is_err()
    );
    Ok(())
}

#[test]
fn el_modelo_y_el_tamano_del_arranque_prevalecen_sobre_el_tamano_general() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Parado)?;
    let salidas = raiz.join("salidas");
    let config = salidas.join("configuracion.json");
    let ruta = salidas.join("salida_20260913_190000.txt");
    let texto = fs::read_to_string(&ruta)?;
    let (a, b) = corrida::ventana(noche)?;
    let o = corrida::Opciones::lee(&config, &salidas)?;
    for (origen, cambio) in [("TAMANO 14", "TAMANO 1"), ("sha256=", "sha256=0")] {
        fs::write(&ruta, texto.replace(origen, cambio))?;
        let e = corrida::lectura(&salidas, &o, a, b)
            .unwrap_err()
            .to_string();
        assert!(e.contains("cambió la regla"), "{e}");
    }
    fs::write(raiz.join("semana.bin"), b"otro")?;
    assert!(corrida::Opciones::lee(&config, &salidas).is_err());
    Ok(())
}

#[test]
fn las_estadisticas_y_el_escalon_no_son_un_cambio_de_archivo() -> Resultado<()> {
    let raiz = temporal()?;
    let fecha = escenario(&raiz, Caso::Parado)?;
    let salidas = raiz.join("salidas");
    let ruta = salidas.join("salida_20260913_190000.txt");
    let cfg = salidas.join("configuracion.json");
    let mut config: Value = lee_json(&cfg)?;
    config["entorno"]["TG_CARTERA_BOLSA_CADA_PRECIO"] = json!("1");
    guarda_json(&cfg, &config)?;
    let o = corrida::Opciones::lee(&cfg, &salidas)?;
    let (desde, hasta) = corrida::ventana(fecha)?;
    let disposicion = fs::read_to_string(&ruta)?;
    let cabecera = disposicion.split_once("BOLSA CUENTA").unwrap().0;
    let mut texto =
        format!("{cabecera}BOLSA ENTRE SEMANA, CON 1000 DOLARES Manda {{ desde: 0.0 }}\n");
    for t in (desde..hasta).step_by(MINUTO as usize) {
        if t == desde + HORA {
            texto
                .push_str("BOLSA CADA PRECIO 100 precios=3 despertares=1 mediana_us=2 peor_us=4\n");
        }
        texto.push_str(&format!(
            "BOLSA CUENTA {t} patrimonio=1000.1234 posiciones=0\n"
        ));
    }
    fs::write(&ruta, &texto)?;
    let inicial = corrida::lectura(&salidas, &o, desde, hasta)?;
    let leida: corrida::Lectura = serde_json::from_slice(&serde_json::to_vec(&inicial)?)?;
    assert_eq!(inicial, leida);
    fs::write(
        &ruta,
        texto.replace(
            "BOLSA CADA PRECIO",
            "BOLSA REPARTIDOR sha256=otra\nBOLSA CADA PRECIO",
        ),
    )?;
    let error = corrida::lectura(&salidas, &o, desde, hasta).unwrap_err();
    assert!(error.to_string().contains("cambió la regla"));
    Ok(())
}

fn libro_de_prueba() -> Value {
    let mut libro: Value =
        serde_json::from_str(include_str!("../../../tests/dirige/LIBRO.json")).unwrap();
    libro["quita"] = json!([]);
    libro["noche"].as_array_mut().unwrap().truncate(1);
    for (i, tope) in [50, 120, 300].into_iter().enumerate() {
        libro["noche"][0]["reglas"][i]["texto"] =
            json!({"desde":0,"dolares":tope,"cruza":[15,50],"gana":0});
    }
    libro
}

// Los dos primeros bosques dan señal de compra. Los otros dos dan sitio para cruzar.
// Se paga la comisión de cruce incluso si la cinta no se mueve.
fn con_senal() -> Vec<u8> {
    let mut b = modelo()[..20].to_vec();
    b[5] = b'3';
    for valor in [1f32, 1., 1., 100.] {
        b.extend(0f64.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend([255, 0, 0, 0]);
        b.extend(0f32.to_le_bytes());
        b.extend(valor.to_le_bytes());
        b.extend([0; 4]);
    }
    b
}

fn declara(raiz: &Path, firmada: Value, fuente: &str) -> Resultado<()> {
    let ruta = raiz.join("salidas/configuracion.json");
    let mut config: Value = lee_json(&ruta)?;
    let anuncio = raiz.join("salidas/salida_20260913_190000.txt");
    let mut texto = fs::read_to_string(&anuncio)?;
    guarda_json(&raiz.join("regla.json"), &firmada)?;
    for (clave, archivo) in [("SEMANA", "semana.bin"), ("SEMANA_REGLA", "regla.json")] {
        let campo = format!("TG_CARTERA_BOLSA_{clave}_SHA256");
        let anterior = &mut config["entorno"][&campo];
        let nueva = huella(&raiz.join(archivo))?;
        texto = texto.replace(anterior.as_str().unwrap(), &nueva);
        *anterior = json!(nueva);
    }
    config["origen_de_verdad"] = json!(fuente);
    guarda_json(&ruta, &config)?;
    fs::write(anuncio, texto)?;
    Ok(())
}

#[test]
fn tres_ordenes_reproducen_hasta_el_ultimo_bit_de_cada_una_sola() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    fs::write(raiz.join("semana.bin"), con_senal())?;
    let libro = raiz.join("LIBRO.json");
    let mut l = libro_de_prueba();
    // Mismo tope en la pasada individual, como titular y como suplente.
    for regla in l["noche"][0]["reglas"].as_array_mut().unwrap() {
        regla["texto"]["trabaja"] = json!(700);
    }
    let mut solas = BTreeMap::new();
    let mut juntas = Vec::new();
    for i in 0..3 {
        let r = &l["noche"][0]["reglas"][0];
        declara(&raiz, json!({"reglas":[r["texto"]]}), "cinta")?;
        guarda_json(&libro, &l)?;
        // Un directorio por ensayo. La primera pasada usa el camino tradicional.
        let salida = raiz.join(format!("ensayo-{i}"));
        let mut trabajo = Trabajo {
            grabacion: &raiz.join("grabacion"),
            salidas: &raiz.join("salidas"),
            configuracion: &raiz.join("salidas/configuracion.json"),
            carpeta: &salida,
            noche,
            libro: None,
        };
        let mut publicos = mercado::Publicos::nuevos(&salida);
        publicos.inventados = true;
        trabajo.repasa(&mut publicos)?;
        assert!(!salida.join("SESIONES.csv").exists());
        let a = diario(&salida)?;
        let s = &a[0].par.as_ref().unwrap().simulacion;
        solas.insert(
            r["id"].as_str().unwrap().to_owned(),
            (s.patrimonio.to_bits(), s.decisiones),
        );
        // No reutilizar simulado.json de la pasada individual.
        let grupo = raiz.join(format!("grupo-{i}"));
        trabajo.carpeta = &grupo;
        trabajo.libro = Some(&libro);
        let mut publicos = mercado::Publicos::nuevos(&grupo);
        publicos.inventados = true;
        trabajo.repasa(&mut publicos)?;
        let a = diario(&grupo)?;
        assert_eq!(a.len(), 1);
        let sesion = a[0].par.as_ref().unwrap().sesion.as_ref().unwrap();
        let ids: Vec<_> = sesion.filas.iter().map(|f| f.regla.as_str()).collect();
        let esperados: Vec<_> = l["noche"][0]["reglas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, esperados);
        assert!(sesion.reutilizadas > 0);
        juntas.push(sesion.filas.clone());
        assert_eq!(publicos.pedidos, 0);
        l["noche"][0]["reglas"]
            .as_array_mut()
            .unwrap()
            .rotate_left(1);
    }
    assert_eq!(solas.len(), 3);
    assert!(
        solas
            .values()
            .filter(|(p, _)| *p != 1000f64.to_bits())
            .count()
            >= 2,
        "sin llenados la prueba de independencia no sirve"
    );
    assert!(solas.values().map(|x| x.0).collect::<BTreeSet<_>>().len() >= 2);
    for filas in juntas {
        for f in filas {
            assert_eq!(
                solas[&f.regla],
                (f.patrimonio.to_bits(), f.decisiones),
                "{}",
                f.regla
            );
        }
    }
    Ok(())
}

#[test]
fn la_cinta_llega_a_dirige_y_una_fecha_se_conserva() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let libro = raiz.join("LIBRO.json");
    let mut l = libro_de_prueba();
    let operada = &l["noche"][0]["reglas"][1]["texto"];
    declara(&raiz, json!({"reglas":[operada]}), "cinta")?;
    guarda_json(&libro, &l)?;
    let dir = raiz.join("repaso");
    let tabla = dir.join("SESIONES.csv");
    repasar(&raiz, noche)?;
    let pares = fs::read(dir.join("pares.csv"))?;
    assert!(!tabla.exists());
    pasada(&raiz, noche, Some(&libro))?;
    assert_eq!(pares, fs::read(dir.join("pares.csv"))?);
    let csv = fs::read_to_string(&tabla)?;
    let mut lineas = csv.lines();
    assert_eq!(
        lineas.next(),
        Some("día;tipo;saldo;parte;regla;de_verdad;simulado;origen")
    );
    let filas: Vec<_> = lineas.map(|l| l.split(';').collect::<Vec<_>>()).collect();
    assert_eq!(filas.len(), 3);
    for f in &filas {
        assert_eq!(f.len(), 8);
        assert_eq!(&f[..4], ["2026-09-14", "noche", "1000", "1"]);
        assert_eq!((f[5], f[7]), ("", "cinta"));
        assert_eq!(f[6], "0");
    }
    let diario_json = dir.join("repaso.jsonl");
    let datos: Value = lee_json(&diario_json)?;
    assert_eq!(datos["par"]["sesion"]["origen_de_verdad"], "cinta");
    assert_eq!(datos["par"]["sesion"]["operada"], "larga");
    assert_eq!(datos["par"]["de_verdad"], 0.01);
    let destino = raiz.join("dirigida");
    dirige::ejecutar(&[
        libro.display().to_string(),
        tabla.display().to_string(),
        destino.display().to_string(),
        "1010".into(),
        "1100".into(),
    ])?;
    let decisiones = fs::read_to_string(destino.join("decisiones.jsonl"))?;
    let primera: Value = serde_json::from_str(decisiones.lines().next().unwrap())?;
    assert!(primera["observacion"].is_null());
    assert_eq!(primera["pruebas"].as_array().unwrap().len(), 2);
    assert!(destino.join("regla.json").is_file());
    // Repetición limpia y recuperación de una escritura incompleta.
    pasada(&raiz, noche, Some(&libro))?;
    assert_eq!(csv, fs::read_to_string(&tabla)?);
    fs::write(&tabla, format!("{}\n", dirige::CABECERA))?;
    pasada(&raiz, noche, Some(&libro))?;
    assert_eq!(csv, fs::read_to_string(&tabla)?);
    assert_eq!(diario(&dir)?.len(), 1);
    let cierre = "2026-09-11;cierre;1000;1;festivo;0;0;cuenta\n";
    let csv = csv.replacen('\n', &format!("\n{cierre}"), 1);
    fs::write(&tabla, &csv)?;
    pasada(&raiz, noche, Some(&libro))?;
    assert_eq!(csv, fs::read_to_string(&tabla)?);
    l["caida"] = json!(0.42);
    guarda_json(&libro, &l)?;
    let error = pasada(&raiz, noche, Some(&libro)).unwrap_err();
    assert!(error.to_string().contains("cambió el libro"));
    assert!(!fs::read_to_string(&tabla)?.contains(";noche;"));
    assert_eq!(diario(&dir)?.iter().filter(|a| a.par.is_some()).count(), 1);
    Ok(())
}

#[test]
fn cuenta_parcial_y_escalon_inclusivo_sin_copiar_a_las_suplentes() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let libro = raiz.join("LIBRO.json");
    let l = libro_de_prueba();
    let r = &l["noche"][0]["reglas"][2]["texto"];
    declara(
        &raiz,
        json!({"reglas":[r],"pone":[1,1],"caduca":1}),
        "cuenta",
    )?;
    guarda_json(&libro, &l)?;
    pasada(&raiz, noche, Some(&libro))?;
    let dir = raiz.join("repaso");
    let csv = fs::read_to_string(dir.join("SESIONES.csv"))?;
    for linea in csv.lines().skip(1) {
        let f: Vec<_> = linea.split(';').collect();
        assert_eq!(f[3], "0.5");
        if f[4] == "limitada" {
            assert_eq!(f[5].parse::<f64>()?.to_bits(), 1.02f64.ln().to_bits());
        } else {
            assert_eq!(f[5], "");
        }
        assert_eq!(f[6], "0");
    }
    assert_eq!(csv.lines().count(), 4);
    let a: Value = lee_json(&dir.join("repaso.jsonl"))?;
    assert_eq!(a["par"]["sesion"]["origen_de_verdad"], "cuenta");
    let ejemplo = include_bytes!("../../../tests/dirige/LIBRO.json");
    assert_eq!(dirige::candidatas(ejemplo, 699.99)?.1.len(), 3);
    assert_eq!(dirige::candidatas(ejemplo, 700.)?.1[0].0, "amplia");
    Ok(())
}

#[test]
fn sin_fuente_con_regla_ajena_o_noche_apartada_no_hay_grupo() -> Resultado<()> {
    for (caso, fuente, motivo) in [
        (Caso::Parado, "cinta", "interrumpido"),
        (Caso::Cambio, "cuenta", "cambió la regla"),
        (Caso::GrabacionRota, "cinta", "falta"),
        (Caso::GrabacionRota, "", "origen_de_verdad"),
        (Caso::GrabacionRota, "otra", "origen_de_verdad"),
        (Caso::GrabacionRota, "cuenta", "no figura"),
        (Caso::GrabacionRota, "doble", "dos identificadores"),
    ] {
        let raiz = temporal()?;
        let noche = escenario(&raiz, caso)?;
        let libro = raiz.join("LIBRO.json");
        let mut l = libro_de_prueba();
        if fuente == "doble" {
            l["noche"][0]["reglas"][1]["texto"] = l["noche"][0]["reglas"][0]["texto"].clone();
        }
        guarda_json(&libro, &l)?;
        if !fuente.is_empty() {
            let mut t = l["noche"][0]["reglas"][0]["texto"].clone();
            if motivo == "no figura" {
                t["dolares"] = json!(500);
            }
            declara(
                &raiz,
                json!({"reglas":[t]}),
                if fuente == "doble" { "cinta" } else { fuente },
            )?;
        }
        let e = pasada(&raiz, noche, Some(&libro)).unwrap_err().to_string();
        assert!(e.contains(motivo), "{e}");
        let dir = raiz.join("repaso");
        assert!(!dir.join("SESIONES.csv").exists());
        let a = diario(&dir)?;
        assert!(a[0].par.is_none());
        assert_eq!(a[0].motivo.as_deref(), Some(e.as_str()));
    }
    Ok(())
}

#[test]
fn si_falla_la_ultima_no_sale_media_sesion_y_con_parte_cero_no_hay_real() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::GrabacionRota)?;
    let libro = raiz.join("LIBRO.json");
    let l = libro_de_prueba();
    let t = &l["noche"][0]["reglas"][0]["texto"];
    guarda_json(&libro, &l)?;
    declara(&raiz, json!({"reglas":[t],"pone":[0,1]}), "cuenta")?;
    let ruta = raiz.join("salidas/configuracion.json");
    let o = corrida::Opciones::lee(&ruta, &raiz.join("salidas"))?;
    let (desde, hasta) = corrida::ventana(noche)?;
    let c = corrida::lectura(&raiz.join("salidas"), &o, desde, hasta)?;
    let p = sesiones::Plan::lee(&libro, &ruta, &o, &c)?;
    let s = Simulacion {
        volumen: BTreeMap::new(),
        identidad: Identidad::nueva(noche, &c, &o, "inventado")?,
        patrimonio: 1000.,
        decisiones: 2,
    };
    let mut n = 0;
    let intento = p.compara(&c, &s, |_| {
        n += 1;
        if n == 3 {
            Err("tercera rota".into())
        } else {
            Ok((1000., 2))
        }
    });
    assert!(intento.err().unwrap().to_string().contains("tercera rota"));
    assert_eq!(n, 3);
    assert!(!raiz.join("repaso/SESIONES.csv").exists());
    assert!(p.compara(&c, &s, |_| Ok((0., 2))).is_err());
    let mut lista = p.compara(&c, &s, |_| Ok((1010., 2)))?;
    let datos = serde_json::to_value(&lista)?;
    assert!(datos["de_verdad"].is_null() && datos["operada"].is_null());
    lista.filas.pop();
    assert!(lista.comprueba(&s.identidad).is_err());
    Ok(())
}

#[test]
fn ocho_reglas_con_el_mismo_reloj_preguntan_una_vez_al_modelo() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let libro = raiz.join("LIBRO.json");
    let mut l = libro_de_prueba();
    let reglas = l["noche"][0]["reglas"].as_array_mut().unwrap();
    for i in 3..8 {
        let mut otra = reglas[0].clone();
        otra["id"] = json!(format!("otra{i}"));
        otra["texto"]["dolares"] = json!(310 + i);
        reglas.push(otra);
    }
    declara(&raiz, json!({"reglas":[reglas[0]["texto"]]}), "cinta")?;
    guarda_json(&libro, &l)?;
    pasada(&raiz, noche, Some(&libro))?;
    let a = diario(&raiz.join("repaso"))?;
    let sesion = a[0].par.as_ref().unwrap().sesion.as_ref().unwrap();
    assert_eq!(sesion.filas.len(), 8);
    assert!(sesion.calculadas > 100);
    assert_eq!(sesion.reutilizadas, 7 * sesion.calculadas);
    Ok(())
}

#[test]
fn el_escalon_anunciado_y_el_de_la_cuenta_deben_coincidir() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::GrabacionRota)?;
    let (desde, hasta) = corrida::ventana(noche)?;
    let salidas = raiz.join("salidas");
    let o = corrida::Opciones::lee(&salidas.join("configuracion.json"), &salidas)?;
    assert!(corrida::con_escalon(&salidas, &o, desde, hasta, Some(0.)).is_ok());
    let e = corrida::con_escalon(&salidas, &o, desde, hasta, Some(1500.)).unwrap_err();
    assert!(e.to_string().contains("escalón anunciado"));
    let dir = raiz.join("repaso");
    fs::create_dir(&dir)?;
    let anterior = format!(
        "{}\n{noche};noche;1000;1;ajena;0;0;cuenta\n",
        dirige::CABECERA
    );
    fs::write(dir.join("SESIONES.csv"), &anterior)?;
    let e = pasada(&raiz, noche, Some(&raiz.join("LIBRO.json"))).unwrap_err();
    assert!(e.to_string().contains("se conserva"));
    assert_eq!(fs::read_to_string(dir.join("SESIONES.csv"))?, anterior);
    Ok(())
}

#[test]
fn sin_libro_no_se_puede_rebautizar_la_cinta() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let libro = raiz.join("LIBRO.json");
    let l = libro_de_prueba();
    guarda_json(&libro, &l)?;
    let regla = json!({"reglas":[l["noche"][0]["reglas"][1]["texto"]]});
    declara(&raiz, regla.clone(), "cinta")?;
    repasar(&raiz, noche)?;
    let dir = raiz.join("repaso");
    let pares = fs::read_to_string(dir.join("pares.csv"))?;
    assert!(pares.trim_end().ends_with(";cinta"));
    declara(&raiz, regla, "cuenta")?;
    let error = pasada(&raiz, noche, Some(&libro)).unwrap_err();
    assert!(error.to_string().contains("origen"));
    assert!(!sesiones::tabla(&dir)?.contains(";noche;"));
    Ok(())
}

#[test]
fn origen_hasta_el_director() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let libro = raiz.join("LIBRO.json");
    let l = libro_de_prueba();
    guarda_json(&libro, &l)?;
    declara(
        &raiz,
        json!({"reglas":[l["noche"][0]["reglas"][1]["texto"]]}),
        "cuenta",
    )?;
    pasada(&raiz, noche, Some(&libro))?;
    let tabla = raiz.join("repaso/SESIONES.csv");
    let destino = raiz.join("decision");
    let args = [
        libro.display().to_string(),
        tabla.display().to_string(),
        destino.display().to_string(),
        "1010".into(),
        "1100".into(),
    ];
    dirige::ejecutar(&args)?;
    let diario = fs::read_to_string(destino.join("decisiones.jsonl"))?;
    let fila: Value = serde_json::from_str(diario.lines().next().unwrap())?;
    let o = &fila["observacion"];
    assert_eq!(format!("{:.6}", o["real"].as_f64().unwrap()), "0.009950");
    assert_eq!(o["simulado"], 0.0);
    let original = fs::read_to_string(&tabla)?;
    let incompleta = raiz.join("incompleta.csv");
    fs::write(&incompleta, original.replacen(";cuenta", "", 1))?;
    let mut sin_origen = args.clone();
    sin_origen[1] = incompleta.display().to_string();
    assert!(dirige::ejecutar(&sin_origen)
        .unwrap_err()
        .to_string()
        .contains("incompleta"));
    let falsa = original.replace(";cuenta", ";cinta");
    let copia = raiz.join("falsa.csv");
    fs::write(&copia, falsa)?;
    let mut args = args;
    args[1] = copia.display().to_string();
    assert!(dirige::ejecutar(&args)
        .unwrap_err()
        .to_string()
        .contains("real sin cuenta"));
    Ok(())
}

/// En invierno la bolsa cierra una hora más tarde y la noche empieza a la una UTC. El caso que debe fallar: que la hora de las cero,
/// que nadie ha publicado todavía, se invente plana y sin volumen.
/// La cartera no se apaga: este día empieza con una comprada a 90 que ya vale 107. Los diecisiete dólares son de antes.
#[test]
fn un_dia_que_empieza_con_una_puesta() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let (desde, _) = corrida::ventana(noche)?;
    let salidas = raiz.join("salidas");
    let ruta = salidas.join("salida_20260913_190000.txt");
    let t = fs::read_to_string(&ruta)?;
    fs::write(&ruta, t.replacen("posiciones=0", "posiciones=1", 1))?;
    let ruta = salidas.join(format!("llenados-{desde}.json"));
    let mut x: Value = lee_json(&ruta)?;
    x["inicial"] = json!({"X07USDT": [1., 90., 107.]});
    x["ordenes"] = json!([["X07USDT", "a", -1., 0.]]);
    x["ejecuciones"] = json!([[desde + 1, "X07USDT", "a", "1", -1., 108., 0.]]);
    guarda_json(&ruta, &x)?;
    repasar(&raiz, noche)?;
    let par = diario(&raiz.join("repaso"))?
        .remove(0)
        .par
        .ok_or("sin par")?;
    assert!((par.lectura.final_real - 1001.).abs() < 1e-9);
    // La repetición la hereda: gana o pierde lo que se mueva ese día, y no lo de antes
    let gana = par.simulacion.patrimonio - 1000.;
    assert!(gana != 0. && gana.abs() < 3., "{gana}");
    Ok(())
}

/// La primera foto de la cinta trae el último segundo de la víspera, que ya está publicada: ni es de hoy ni la cambia.
#[test]
fn la_cinta_no_empieza_con_lo_de_ayer() -> Resultado<()> {
    let dir = temporal()?;
    let foto = |s| match s {
        0 => [90., 70., 130.],
        3600 => [90., 80., 120.],
        _ => [100.; 3],
    };
    // La primera hora se cierra con lo que trae la segunda, que es de su último segundo; la de la víspera no se toca
    let velas = mercado::dos_horas(&dir, 0, foto)?;
    assert_eq!(velas, [[90., 120., 80.], [100.; 3]]);
    let velas = mercado::dos_horas(&dir, 1, foto)?;
    assert!(velas[0].iter().all(|x| x.is_nan()));
    assert_eq!(velas[1], [100.; 3]);
    Ok(())
}

/// Un trato a las 04:59:59 sale en la primera foto de las 05:00, y es de la hora de las 04.
#[test]
fn el_ultimo_segundo_cierra_su_hora_y_no_la_siguiente() -> Resultado<()> {
    let dir = temporal()?;
    let velas = mercado::dos_horas(&dir, 0, |segundo| match segundo {
        3600 => [90., 80., 120.],
        s if s > 3600 => [95.; 3],
        _ => [100.; 3],
    })?;
    assert_eq!(velas, [[90., 120., 80.], [95.; 3]]);
    Ok(())
}

#[test]
fn en_invierno_la_hora_de_las_cero_sale_de_la_cinta() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Invierno)?;
    let (desde, _) = corrida::ventana(noche)?;
    assert_eq!(desde % DIA, HORA);
    repasar(&raiz, noche)?;
    let dir = raiz.join("repaso").join(noche.to_string());
    let eje: Value = lee_json(&dir.join("eje.json"))?;
    let k = (desde / HORA - 1 - eje["ini"].as_u64().ok_or("sin eje")?) as usize;
    let velas = fs::read(dir.join("velas.bin"))?;
    let hora: Vec<f64> = (velas[k * 64..][..64].as_chunks::<8>().0.iter())
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    assert!(
        (hora[0] - 100.01).abs() < 1e-4 && hora[3] > 10_000.,
        "{hora:?}"
    );
    // Sin la víspera publicada tampoco se inventa: se vuelve a intentar más tarde
    let mut p = mercado::Publicos::nuevos(&raiz.join("sin"));
    (p.inventados, p.falta) = (true, desde / DIA - 1);
    let sin = Trabajo {
        libro: None,
        grabacion: &raiz.join("grabacion"),
        salidas: &raiz.join("salidas"),
        configuracion: &raiz.join("salidas/configuracion.json"),
        carpeta: &raiz.join("sin"),
        noche,
    };
    let falta = sin.repasa(&mut p).unwrap_err().to_string();
    assert!(falta.contains("la víspera"), "{falta}");
    // Sin la cinta de esa hora no hay noche
    let cinta = raiz.join("grabacion/tratos_20261214_0030.csv.gz");
    fs::rename(&cinta, cinta.with_extension("ausente"))?;
    let otra = raiz.join("otra");
    fs::create_dir(&otra)?;
    for x in ["grabacion", "salidas"] {
        fs::rename(raiz.join(x), otra.join(x))?;
    }
    let falta = repasar(&otra, noche).unwrap_err().to_string();
    assert!(falta.contains("falta tratos"), "{falta}");
    Ok(())
}

/// Lo que se paga por mantener y el freno del día cambian lo que se gana, y si no consta un pago la noche no se repite. El caso que
/// debe fallar: la primera noche, cobrada a cero porque nadie apuntó nada.
#[test]
fn los_pagos_y_el_freno_entran_en_la_repeticion() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    fs::write(raiz.join("semana.bin"), con_senal())?;
    declara(
        &raiz,
        json!({"reglas":[{"desde":0,"dolares":300,"cruza":[15,50],"gana":0}]}),
        "cuenta",
    )?;
    let salidas = raiz.join("salidas");
    let (desde, _) = corrida::ventana(noche)?;
    let llenados = salidas.join(format!("llenados-{desde}.json"));
    let configuracion = salidas.join("configuracion.json");
    let (mut x, mut c): (Value, Value) = (lee_json(&llenados)?, lee_json(&configuracion)?);
    let hasta = x["hasta"].as_u64().ok_or("sin hasta")?;
    let mut corre = |caso: usize,
                     pagos: Option<Vec<_>>,
                     (freno, base, echado): (&str, f64, bool)|
     -> Resultado<f64> {
        match pagos {
            Some(p) => x["pagos"] = json!(p),
            None => drop(x.as_object_mut().and_then(|x| x.remove("pagos"))),
        }
        x["empieza"] = json!([base, echado, 0]);
        c["entorno"]["TG_CARTERA_FRENO"] = json!(freno);
        guarda_json(&llenados, &x)?;
        guarda_json(&configuracion, &c)?;
        let carpeta = raiz.join(format!("pagos-{caso}"));
        let mut p = mercado::Publicos::nuevos(&carpeta);
        p.inventados = true;
        let t = Trabajo {
            libro: None,
            grabacion: &raiz.join("grabacion"),
            salidas: &salidas,
            configuracion: &configuracion,
            carpeta: &carpeta,
            noche,
        };
        t.repasa(&mut p)?;
        let hecho = diario(&carpeta)?.remove(0).par.ok_or("sin par")?;
        Ok(hecho.simulacion.patrimonio)
    };
    let ancho = ("0.5", 1000., false);
    let gratis = corre(0, Some(pagan(desde, hasta, 0.)), ancho)?;
    // Todo son compras: con el tipo a favor se gana, y en contra se va más de un 5 %
    let caros = [0.008, -0.008].map(|t| pagan(desde, hasta, t));
    let [paga, cobra] = [0, 1].map(|i| corre(1 + i, Some(caros[i].clone()), ancho));
    let (paga, cobra) = (paga?, cobra?);
    assert!(paga < 0.95 * gratis && cobra > gratis, "{paga} {cobra}");
    let frenada = corre(3, Some(caros[0].clone()), ("0.05", 1000., false))?;
    assert!(frenada > paga);
    // Si el día había empezado con 1.040, el mismo freno salta antes
    let antes = corre(8, Some(caros[0].clone()), ("0.05", 1040., false))?;
    assert!(antes > frenada, "{antes} {frenada}");
    let falla = |r: Resultado<f64>, dice: &str| {
        let e = r.unwrap_err().to_string();
        assert!(e.contains(dice), "{e}");
    };
    falla(corre(4, None, ancho), "pagos");
    falla(corre(9, Some(vec![]), ("0.5", 1000., true)), "freno");
    let ocho = |t: u64| t / HORA % 24 == 8;
    let mut p = pagan(desde, hasta, 0.);
    p.retain(|(t, s, _)| !(ocho(*t) && s == "X07USDT"));
    falla(corre(5, Some(p), ancho), "X07USDT a las 8 UTC");
    // A media mañana sólo pagan algunos, y los demás no tienen que constar
    let mut p = pagan(desde, hasta, 0.);
    p.retain(|(t, s, _)| ocho(*t) || s != "X07USDT");
    assert_eq!(corre(6, Some(p.clone()), ancho)?, gratis);
    p.push(p[0].clone());
    falla(corre(7, Some(p), ancho), "repetido");
    Ok(())
}

#[test]
fn falta_una_compra_con_patrimonio_igual() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let salidas = raiz.join("salidas");
    let ruta = salidas.join("salida_20260913_190000.txt");
    fs::write(
        &ruta,
        fs::read_to_string(&ruta)?.replace("1010.0000", "1000.0000"),
    )?;
    let (inicio, fin) = corrida::ventana(noche)?;
    let archivo = salidas.join(format!("llenados-{inicio}.json"));
    let mut x: Value = lee_json(&archivo)?;
    x["ordenes"] = json!([["X", "a", 2., 0.], ["X", "b", -2., 0.]]);
    x["ejecuciones"] = json!([
        [inicio + 1, "X", "a", "1", 2., 50., 0.],
        [inicio + 2, "X", "b", "2", -2., 50., 0.]
    ]);
    let o = corrida::Opciones::lee(&salidas.join("configuracion.json"), &salidas)?;
    let leer = || corrida::lectura(&salidas, &o, inicio, fin);
    guarda_json(&archivo, &x)?;
    let c = leer()?;
    assert_eq!(c.dinero, c.final_real);
    assert_eq!(c.volumen["X"], 200.);
    x["ejecuciones"][1][3] = json!("1");
    guarda_json(&archivo, &x)?;
    assert!(leer().unwrap_err().to_string().contains("duplicada"));
    x["empieza"][2] = json!(1);
    guarda_json(&archivo, &x)?;
    assert!(leer().unwrap_err().to_string().contains("ya puestas"));
    x["empieza"][2] = json!(0);
    x["ejecuciones"][1][3] = json!("2");
    x["ordenes"][0][3] = json!(0.1);
    guarda_json(&archivo, &x)?;
    assert!(leer().unwrap_err().to_string().contains("costes"));
    x["ordenes"][0][3] = json!(0.);
    x["ejecuciones"].as_array_mut().unwrap().remove(0);
    guarda_json(&archivo, &x)?;
    assert!(leer()
        .unwrap_err()
        .to_string()
        .contains("orden sin conciliar"));
    Ok(())
}

/// La cuenta es de los dos motores: la noche sólo cuenta lo que ganaron estos contratos, con lo que se cobró por mantenerlos y lo
/// que se lleva al acabar a su marca.
#[test]
fn lo_que_gana_el_otro_motor_no_es_de_la_noche() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let salidas = raiz.join("salidas");
    let ruta = salidas.join("salida_20260913_190000.txt");
    fs::write(
        &ruta,
        fs::read_to_string(&ruta)?.replace("1010.0000", "990.0000"),
    )?;
    let (inicio, fin) = corrida::ventana(noche)?;
    let archivo = salidas.join(format!("llenados-{inicio}.json"));
    let o = corrida::Opciones::lee(&salidas.join("configuracion.json"), &salidas)?;
    let original: Value = lee_json(&archivo)?;
    let lee = |cambia: &dyn Fn(&mut Value)| -> Resultado<f64> {
        let mut x = original.clone();
        cambia(&mut x);
        guarda_json(&archivo, &x)?;
        Ok(corrida::lectura(&salidas, &o, inicio, fin)?.final_real)
    };
    assert_eq!(lee(&|_| ())?, 1010.);
    let dice = |r: Resultado<f64>, que: &str| {
        let e = r.unwrap_err().to_string();
        assert!(e.contains(que), "{e}");
    };
    // El freno mira la cuenta entera: con lo del otro motor pudo saltar de más, o de menos. A catorce veces y sin decir nada se
    // aguanta un 10 %, y el suelo manda si está más alto
    let salida = fs::read_to_string(&ruta)?;
    let configuracion = salidas.join("configuracion.json");
    let config: Value = lee_json(&configuracion)?;
    for (opcion, casos) in [
        (
            None,
            [
                ("900.0100", 60., true),
                ("900.0000", 60., false),
                ("1010.0000", 0.01, true),
            ],
        ),
        (
            Some(("TG_CARTERA_FRENO", "0.05")),
            [
                ("950.0100", 60., true),
                ("950.0000", 60., false),
                ("1010.0000", 0.01, false),
            ],
        ),
        (
            Some(("TG_CARTERA_SUELO", "960")),
            [
                ("960.0100", 60., true),
                ("960.0000", 60., false),
                ("1000.0000", 49., true),
            ],
        ),
    ] {
        let mut c = config.clone();
        if let Some((k, v)) = opcion {
            c["entorno"][k] = json!(v);
        }
        guarda_json(&configuracion, &c)?;
        let o = corrida::Opciones::lee(&configuracion, &salidas)?;
        for (cuenta, venta, vale) in casos {
            fs::write(&ruta, salida.replace("990.0000", cuenta))?;
            let mut x = original.clone();
            x["ejecuciones"][1][5] = json!(venta);
            guarda_json(&archivo, &x)?;
            let r = corrida::lectura(&salidas, &o, inicio, fin).map(|l| l.final_real);
            match vale {
                true => assert_eq!(r?, 950. + venta),
                false => dice(r, "freno del día"),
            }
        }
    }
    guarda_json(&configuracion, &config)?;
    fs::write(&ruta, salida)?;
    // Compra dos a 50, cuesta diez centavos, paga un 1 % a las ocho, vende una a 60 y acaba con otra, que está a 58
    let ocho = inicio / DIA * DIA + 8 * HORA + 3;
    let con = |tipo: f64, cobros: Value, marca: f64| {
        move |x: &mut Value| {
            x["ordenes"] = json!([["OTRO", "a", 2., 0.1], ["OTRO", "b", -1., 0.]]);
            x["ejecuciones"] = json!([
                [inicio + 1, "OTRO", "a", "1", 2., 50., 0.1],
                [ocho + 1, "OTRO", "b", "2", -1., 60., 0.]
            ]);
            x["pagos"]
                .as_array_mut()
                .unwrap()
                .push(json!([ocho, "OTRO", tipo]));
            x["cobros"] = cobros.clone();
            x["cierre"] = json!({"OTRO": [1., marca]});
        }
    };
    let bien = json!([[ocho, "OTRO", -1.]]);
    // Falta decir que acaba con una puesta: la salida dice cero
    dice(lee(&con(0.01, bien.clone(), 58.)), "inventario");
    let t = fs::read_to_string(&ruta)?;
    let i = t.rfind("posiciones=0").unwrap();
    fs::write(&ruta, format!("{}posiciones=1{}", &t[..i], &t[i + 12..]))?;
    let fin_real = lee(&con(0.01, bien.clone(), 58.))?;
    assert!((fin_real - (1000. - 100. - 0.1 - 1. + 60. + 58.)).abs() < 1e-9);
    dice(lee(&con(0.01, bien.clone(), 0.)), "posición final");
    dice(lee(&con(0.01, json!([]), 58.)), "pagó por mantener");
    dice(lee(&con(-0.01, bien.clone(), 58.)), "pagó por mantener");
    dice(lee(&con(0., bien.clone(), 58.)), "pagó por mantener");
    let doble = json!([[ocho, "OTRO", -1.], [ocho, "OTRO", -1.]]);
    dice(lee(&con(0.01, doble, 58.)), "repetido");
    let de_nadie = json!([[ocho, "OTRO", -1.], [ocho, "NADIE", -1.]]);
    dice(lee(&con(0.01, de_nadie, 58.)), "cobro sin pago");
    Ok(())
}

#[test]
fn tres_noches_en_dolares() -> Resultado<()> {
    for (r, s, razon, error) in [
        (300., 400., "0.750000", "-100.000000"),
        (450., 300., "1.500000", "150.000000"),
        (0., 0., "", "0.000000"),
    ] {
        let mut real = BTreeMap::from([("X".to_owned(), r)]);
        let sim = BTreeMap::from([("X".to_owned(), s)]);
        let (total, por) = compara_volumen(&real, &sim)?;
        assert_eq!(
            total.razon.map(|x| format!("{x:.6}")).unwrap_or_default(),
            razon
        );
        assert_eq!(format!("{:.6}", por["X"].error_usd), error);
        real.insert("Y".into(), 50.);
        let (total, por) = compara_volumen(&real, &sim)?;
        assert!(por["Y"].razon.is_none());
        assert_eq!(total.real_usd, r + 50.);
    }
    Ok(())
}

#[test]
fn revalidar_retira_ambas_vistas() -> Resultado<()> {
    for cinta in [true, false] {
        let raiz = temporal()?;
        let noche = escenario(&raiz, Caso::Completa)?;
        let libro = raiz.join("LIBRO.json");
        let l = libro_de_prueba();
        guarda_json(&libro, &l)?;
        declara(
            &raiz,
            json!({"reglas":[l["noche"][0]["reglas"][1]["texto"]]}),
            "cuenta",
        )?;
        let repetir = || pasada(&raiz, noche, Some(&libro));
        repetir()?;
        let quita = |quita: bool| -> Resultado<()> {
            for clase in ["libros", "indice", "tratos"] {
                for minuto in ["00", "30"] {
                    let p = raiz.join(format!("grabacion/{clase}_20260914_04{minuto}.csv.gz"));
                    let fuera = p.with_extension("ausente");
                    let (de, a) = if quita { (p, fuera) } else { (fuera, p) };
                    fs::rename(de, a)?;
                }
            }
            Ok(())
        };
        if cinta {
            quita(true)?;
        } else {
            let desde = corrida::ventana(noche)?.0;
            let p = raiz.join(format!("salidas/llenados-{desde}.json"));
            let mut x: Value = lee_json(&p)?;
            x["ejecuciones"][1][5] = json!(61.);
            guarda_json(&p, &x)?;
        }
        for _ in 0..2 {
            assert!(repetir().is_err());
            for nombre in ["pares.csv", "SESIONES.csv"] {
                assert_eq!(
                    fs::read_to_string(raiz.join("repaso").join(nombre))?
                        .lines()
                        .count(),
                    1
                );
            }
        }
        // Vuelve a estar bien y se estropea por lo mismo: el diario también dice que se retiró
        if cinta {
            let estado = || -> Resultado<String> {
                let a = diario(&raiz.join("repaso"))?;
                let a = a.into_iter().find(|a| a.par.is_some());
                Ok(a.ok_or("sin noche")?.estado)
            };
            assert_eq!(estado()?, "retirada");
            quita(false)?;
            repetir()?;
            assert_eq!(estado()?, "aceptada");
            quita(true)?;
            assert!(repetir().is_err());
            assert_eq!(estado()?, "retirada");
        }
    }
    Ok(())
}

#[test]
fn dirige_regla_y_repaso_al_cruzar_700() -> Resultado<()> {
    for (saldo, primero, ultimo, umbral) in [
        ("699.99", "699.9900", "699.9900", 0.),
        ("700", "700.0000", "700.0000", 700.),
        ("700", "699.9900", "701.0000", 700.),
    ] {
        let raiz = temporal()?;
        let noche = escenario(&raiz, Caso::Completa)?;
        let libro = raiz.join("LIBRO.json");
        let historia = raiz.join("historia.csv");
        fs::write(&libro, include_bytes!("../../../tests/dirige/LIBRO.json"))?;
        fs::write(
            &historia,
            include_bytes!("../../../tests/dirige/SESIONES.csv"),
        )?;
        let destino = raiz.join("publicacion");
        dirige::ejecutar(&[
            libro.display().to_string(),
            historia.display().to_string(),
            destino.display().to_string(),
            saldo.into(),
            "1100".into(),
        ])?;
        let regla: Value = lee_json(&destino.join("regla.json"))?;
        assert_eq!(regla["origen_noche"][0], umbral);
        assert_eq!(regla["reglas"][0]["desde"], 0);
        declara(&raiz, regla.clone(), "cuenta")?;
        let ruta = raiz.join("salidas/salida_20260913_190000.txt");
        let t = fs::read_to_string(&ruta)?
            .replace("patrimonio=1000.0000", &format!("patrimonio={primero}"))
            .replace("patrimonio=1010.0000", &format!("patrimonio={ultimo}"))
            .replace("reglas=2 quita=0", "reglas=1 quita=1");
        let t = if primero != ultimo {
            let mut lineas = String::new();
            let mut pulsos = 0;
            for linea in t.lines() {
                if linea.starts_with("BOLSA CUENTA") {
                    pulsos += 1;
                }
                let valor = if pulsos <= 405 { primero } else { ultimo };
                lineas.push_str(&linea.replace(ultimo, valor));
                lineas.push('\n');
            }
            lineas
        } else {
            t
        };
        fs::write(ruta, t)?;
        let ruta = raiz.join(format!(
            "salidas/llenados-{}.json",
            corrida::ventana(noche)?.0
        ));
        let mut x: Value = lee_json(&ruta)?;
        x["empieza"] = json!([primero.parse::<f64>()?, false, 0]);
        guarda_json(&ruta, &x)?;
        pasada(&raiz, noche, Some(&libro))?;
        let a: Value = lee_json(&raiz.join("repaso/repaso.jsonl"))?;
        assert_eq!(
            a["par"]["sesion"]["filas"][0]["regla"],
            regla["origen_noche"][1]
        );
    }
    Ok(())
}

#[test]
fn sin_sitio_en_cada_reemplazo_y_reintento() -> Resultado<()> {
    for nombre in [
        "repaso.jsonl",
        "pares.csv",
        "SESIONES.csv",
        "confirmado.json",
    ] {
        let raiz = temporal()?;
        let noche = escenario(&raiz, Caso::Completa)?;
        let libro = raiz.join("LIBRO.json");
        let l = libro_de_prueba();
        guarda_json(&libro, &l)?;
        declara(
            &raiz,
            json!({"reglas":[l["noche"][0]["reglas"][1]["texto"]]}),
            "cuenta",
        )?;
        let dir = raiz.join("repaso");
        let bytes = fs::read(&libro)?;
        let leer = || dirige::historia_confirmada(&dir.join("SESIONES.csv"), &bytes);
        disco::FALLO.set(nombre);
        let fallo = pasada(&raiz, noche, Some(&libro));
        disco::FALLO.set("");
        assert!(fallo.unwrap_err().to_string().contains("sin sitio"));
        assert!(leer().is_err());
        pasada(&raiz, noche, Some(&libro))?;
        assert_eq!(leer()?.lines().count(), 4);
        assert_eq!(diario(&dir)?.len(), 1);
        // Con otro libro, lo que ya está probado no vale
        let otro = dirige::historia_confirmada(&dir.join("SESIONES.csv"), b"{}");
        assert!(otro.unwrap_err().to_string().contains("otro libro"));
    }
    Ok(())
}

#[test]
fn todas_las_opciones_estan_clasificadas() {
    let pagina = include_str!("../../../docs/OPCIONES_DE_LA_CARTERA.md");
    let opciones: Vec<_> = (pagina.lines())
        .filter_map(|l| l.strip_prefix("| ")?.split(' ').next())
        .filter(|x| x.starts_with("TG_CARTERA_"))
        .collect();
    assert!(opciones.len() > 40, "{}", opciones.len());
    let falta = |x: &str| {
        let e = corrida::se_repite(x).err().map(|e| e.to_string());
        e.is_some_and(|e| e.contains("sin clasificar"))
    };
    assert_eq!(opciones.into_iter().find(|x| falta(x)), None);
    assert!(falta("TG_CARTERA_INVENTADA"));
}

#[test]
fn inventada_aparta_el_dia_y_la_nombra() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Cambio)?;
    let ruta = raiz.join("salidas/configuracion.json");
    let mut config: Value = lee_json(&ruta)?;
    config["entorno"]["TG_CARTERA_INVENTADA"] = json!(1);
    guarda_json(&ruta, &config)?;
    assert!(repasar(&raiz, noche)
        .unwrap_err()
        .to_string()
        .contains("TG_CARTERA_INVENTADA"));
    let apuntes = diario(&raiz.join("repaso"))?;
    assert_eq!(apuntes[0].estado, "excluida");
    assert!(apuntes[0]
        .motivo
        .as_deref()
        .unwrap()
        .contains("TG_CARTERA_INVENTADA"));
    Ok(())
}

#[test]
fn cincuenta_netos_y_tope_solo_con_constancia() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    let dir = raiz.join("salidas");
    let ruta = dir.join("configuracion.json");
    let mut config: Value = lee_json(&ruta)?;
    for (n, x) in [
        ("ENSAYO", "reserva.json"),
        ("TOPE", "2"),
        ("SUELO", "35"),
        ("FRENO", "0.1"),
        ("VIGIA", "1"),
        ("SEIS", "1"),
    ] {
        config["entorno"][format!("TG_CARTERA_{n}")] = json!(x);
    }
    guarda_json(&ruta, &config)?;
    let o = corrida::Opciones::lee(&ruta, &dir)?;
    let (inicio, fin) = corrida::ventana(noche)?;
    let archivo = dir.join(format!("llenados-{inicio}.json"));
    let mut registro: Value = lee_json(&archivo)?;
    let salida = dir.join("salida_20260913_190000.txt");
    let texto = fs::read_to_string(&salida)?
        .replace("1000.0000", "50.0000")
        .replace("1010.0000", "60.0000");
    fs::write(
        &salida,
        format!("ENSAYO de 50 dólares, aparte 6350.00\n{texto}"),
    )?;
    registro["empieza"] = json!([50, false, 0]);
    let lee = || corrida::lectura(&dir, &o, inicio, fin);
    assert!(lee().unwrap_err().to_string().contains("TOPE"));
    registro["otro_motor"] = json!(true);
    guarda_json(&archivo, &registro)?;
    assert!(lee().unwrap_err().to_string().contains("TOPE"));
    registro["otro_motor"] = json!(false);
    guarda_json(&archivo, &registro)?;
    let c = lee()?;
    assert_eq!((c.dinero, c.base, c.final_real), (50., 50., 60.));
    // Sin el anuncio de la reserva no se sabe con cuánto se operó; y si sobra un dólar, lo puso otro
    let texto = fs::read_to_string(&salida)?;
    for (cambia, por, dice) in [
        ("ENSAYO de 50", "Ensayo de 50", "TG_CARTERA_ENSAYO"),
        ("60.0000", "61.0000", "TG_CARTERA_TOPE"),
    ] {
        fs::write(&salida, texto.replace(cambia, por))?;
        let e = lee().unwrap_err().to_string();
        assert!(e.contains(dice), "{e}");
    }
    fs::write(&salida, texto)?;
    repasar(&raiz, noche)?;
    Ok(())
}

/// El tope entre los dos motores y lo que puede quedar sin parada llegan al motor que se repite: sin otro motor el tope no estorba,
/// y si a oscuras no cabe ni la orden más pequeña, no se abre.
#[test]
fn el_tope_y_lo_que_queda_a_oscuras_mandan_en_el_repaso() -> Resultado<()> {
    let raiz = temporal()?;
    let noche = escenario(&raiz, Caso::Completa)?;
    fs::write(raiz.join("semana.bin"), con_senal())?;
    declara(
        &raiz,
        json!({"reglas":[{"desde":0,"dolares":300,"cruza":[15,50],"gana":0}]}),
        "cuenta",
    )?;
    let salidas = raiz.join("salidas");
    let configuracion = salidas.join("configuracion.json");
    let (desde, hasta) = corrida::ventana(noche)?;
    let llenados = salidas.join(format!("llenados-{desde}.json"));
    let (mut x, original): (Value, Value) = (lee_json(&llenados)?, lee_json(&configuracion)?);
    x["pagos"] = json!(pagan(desde, hasta, 0.));
    x["otro_motor"] = json!(false);
    guarda_json(&llenados, &x)?;
    let opera = |entorno: &[(&str, &str)]| -> Resultado<f64> {
        let mut c = original.clone();
        for (k, v) in entorno {
            c["entorno"][format!("TG_CARTERA_{k}")] = json!(v);
        }
        guarda_json(&configuracion, &c)?;
        let nombre: String = entorno.iter().map(|(k, v)| format!("-{k}{v}")).collect();
        let carpeta = raiz.join(format!("tope{nombre}"));
        let mut p = mercado::Publicos::nuevos(&carpeta);
        p.inventados = true;
        let t = Trabajo {
            libro: None,
            grabacion: &raiz.join("grabacion"),
            salidas: &salidas,
            configuracion: &configuracion,
            carpeta: &carpeta,
            noche,
        };
        t.repasa(&mut p)?;
        let hecho = diario(&carpeta)?.remove(0).par.ok_or("sin par")?;
        Ok(hecho.simulacion.volumen.values().sum())
    };
    let libre = opera(&[])?;
    let con_tope = opera(&[("TOPE", "14")])?;
    let a_oscuras = opera(&[("TOPE", "14"), ("A_OSCURAS", "0.001")])?;
    assert!(
        libre > 0. && con_tope > 0.8 * libre && a_oscuras == 0.,
        "{libre} {con_tope} {a_oscuras}"
    );
    // Lo que se suelta cruzando y los contratos a la vez también llegan: con un valor que el motor no admite, lo dice él
    let suelta = opera(&[("BOLSA_SUELTA", "0.05"), ("BOLSA_JUNTOS", "10")])?;
    assert!(suelta > 0.);
    for (clave, valor, dice) in [
        ("BOLSA_SUELTA", "0.5", "0,02 a 0,2"),
        ("BOLSA_JUNTOS", "1", "10 a 49"),
    ] {
        let e = opera(&[(clave, valor)]).unwrap_err().to_string();
        assert!(e.contains(dice), "{clave}: {e}");
    }
    Ok(())
}
