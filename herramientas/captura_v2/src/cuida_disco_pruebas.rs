//! Pruebas de cuida_disco: con carpetas de verdad y fechas puestas a mano.

use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const MIB: u64 = 1 << 20;

struct Carpeta(PathBuf);

impl Carpeta {
    fn nueva(nombre: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "cuida_disco_{}_{}_{nombre}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    /// Un archivo de ese tamaño, escrito hace `horas`.
    fn pon(&self, ruta: &str, bytes: u64, horas: u64) -> PathBuf {
        let p = self.0.join(ruta);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        let f = File::create(&p).unwrap();
        f.set_len(bytes).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(horas * 3600))
            .unwrap();
        p
    }

    /// Un target de cargo con sus piezas y su programa, todo de hace `horas`.
    fn compila(&self, ruta: &str, horas: u64) -> PathBuf {
        let t = self.0.join(ruta);
        self.pon(&format!("{ruta}/release/deps/a.rlib"), 40 * MIB, horas);
        self.pon(&format!("{ruta}/release/build/b.o"), 20 * MIB, horas);
        self.pon(
            &format!("{ruta}/x86_64-pc-windows-gnu/debug/incremental/c.bin"),
            MIB,
            horas,
        );
        self.pon(&format!("{ruta}/release/programa.exe"), 5 * MIB, horas);
        let tag = t.join("CACHEDIR.TAG");
        fs::write(&tag, [FIRMA_CACHE, b"\n# cargo\n"].concat()).unwrap();
        let f = File::options().write(true).open(&tag).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(horas * 3600))
            .unwrap();
        t
    }
}

impl Drop for Carpeta {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn json_reglas(c: &Carpeta) -> Value {
    let d = |x: &str| c.0.join(x).display().to_string();
    json!({
        "raices": [d("")], "carpeta": d("disco"), "cintas": [d("cintas"), d("datos")], "tope_cintas_gb": 270,
        "reserva_gb": 20, "solo_grabar_gb": 40, "trabajo_gb": 60, "comodo_gb": 100,
        "dias_aviso": 14, "foto_cada_h": 12, "minimo_mb": 1, "barrer": true,
        "barrido": [
            {"que": "compilaciones", "donde": [d("")], "salvo": [d("bueno/target")], "sin_tocar_h": 48},
            {"que": "temporales", "donde": [d("estudios/tmp")], "sin_tocar_h": 24},
        ],
    })
}

fn reglas(c: &Carpeta) -> Reglas {
    let r = Reglas::de(&json_reglas(c)).unwrap();
    fs::create_dir_all(&r.carpeta).unwrap();
    fs::create_dir_all(c.0.join("bueno/target")).unwrap();
    r
}

fn foto_de(minimo: u64, v: &[(&str, u64)]) -> Foto {
    Foto {
        minimo,
        carpetas: v
            .iter()
            .map(|(k, b)| {
                (
                    k.to_string(),
                    Suma {
                        bytes: *b,
                        ..Suma::default()
                    },
                )
            })
            .collect(),
        ..Foto::default()
    }
}

fn rutas(v: &[Crece]) -> Vec<(&str, u64)> {
    v.iter().map(|c| (c.ruta.as_str(), c.bytes / GIB)).collect()
}

#[test]
fn las_reglas_que_no_cuadran_no_arrancan() {
    let c = Carpeta::nueva("reglas");
    let bien = json_reglas(&c);
    assert!(Reglas::de(&bien).is_ok());
    let con = |k: &str, x: Value| {
        let mut v = bien.clone();
        v[k] = x;
        Reglas::de(&v).unwrap_err().to_string()
    };
    assert!(con("trabajo_gb", json!(30)).contains("reserva < solo_grabar"));
    assert!(con("raices", json!([])).contains("raices"));
    assert!(con("reserva_gb", json!("20")).contains("reserva_gb"));
    let regla = |que: &str, donde: &str| json!([{"que": que, "donde": [donde], "sin_tocar_h": 1}]);
    // Enteras también en Windows, donde hace falta la unidad
    let entera = |x: &str| c.0.join(x).display().to_string();
    assert!(
        con("barrido", regla("temporales", &entera("fotos"))).contains("no parece de temporales")
    );
    assert!(con("barrido", regla("todo", &entera("tmp"))).contains("no sé barrer"));
    assert!(
        con("barrido", regla("temporales", "casa/tmp")).contains("casa/tmp no es una ruta entera")
    );
    let mut salvo = regla("compilaciones", &entera("casa"));
    salvo[0]["salvo"] = json!(["debug"]);
    assert!(con("barrido", salvo).contains("debug no es una ruta entera"));
    let une = json!({"donde": ["salidas"], "sin_tocar_d": 14});
    assert!(con("repetidos", une).contains("salidas no es una ruta entera"));
    let une = json!({"donde": [entera("salidas")], "salvo": ["guardar"], "sin_tocar_d": 14});
    assert!(con("repetidos", une).contains("guardar no es una ruta entera"));
    let mut sin_horas = regla("temporales", &entera("tmp"));
    sin_horas[0]["sin_tocar_h"] = Value::Null;
    assert!(con("barrido", sin_horas).contains("sin_tocar_h"));
}

#[test]
fn la_foto_suma_por_carpetas_y_vuelve_igual_del_disco() {
    let c = Carpeta::nueva("foto");
    c.pon("a/b/uno", 3 * MIB, 5);
    c.pon("a/b/dos", 2 * MIB, 1);
    c.pon("a/tres", MIB, 9);
    c.pon("pequeña/x", 10, 1);
    #[cfg(unix)]
    std::os::unix::fs::symlink(c.0.join("a"), c.0.join("enlace")).unwrap();
    let r = reglas(&c);
    let f = foto(&r, false, None).unwrap();
    let de = |x: &str| f.carpetas.get(&clave(&c.0.join(x))).copied();
    let b = de("a/b").unwrap();
    assert_eq!((b.bytes, b.archivos), (5 * MIB, 2));
    assert!(
        ahora_ms() - b.nuevo < 2 * HORA,
        "manda la escritura más reciente"
    );
    assert_eq!(de("a").unwrap().bytes, 6 * MIB);
    assert_eq!(
        de("").unwrap().bytes,
        6 * MIB + 10,
        "el enlace no cuenta dos veces"
    );
    assert_eq!(de("pequeña"), None, "lo pequeño no se guarda");
    let p = f.guarda(&r.carpeta.join("fotos")).unwrap();
    let g = Foto::lee(&p, false).unwrap();
    assert_eq!(
        (g.utc_ms, g.libre, g.minimo, &g.carpetas),
        (f.utc_ms, f.libre, f.minimo, &f.carpetas)
    );
    assert_eq!(hora_de(&p), f.utc_ms);
}

#[test]
fn dice_quien_crece_sin_contar_nada_dos_veces() {
    let antes = foto_de(
        MIB,
        &[
            ("C:", 500 * GIB),
            (r"C:\Datos", 400 * GIB),
            (r"C:\Datos\lote", 390 * GIB),
            (r"C:\Datos\lote\cintas", 100 * GIB),
            (r"C:\Datos\lote\estudios", 10 * GIB),
            (r"C:\Windows", 40 * GIB),
        ],
    );
    let ahora = foto_de(
        MIB,
        &[
            ("C:", 530 * GIB),
            (r"C:\Datos", 433 * GIB),
            (r"C:\Datos\lote", 423 * GIB),
            (r"C:\Datos\lote\cintas", 104 * GIB),
            (r"C:\Datos\lote\estudios", 30 * GIB),
            (r"C:\Datos\lote\estudios\tmp", 7 * GIB),
            (r"C:\Datos\lote\estudios\pred", 12 * GIB),
            (r"C:\Datos\lote\otra", 9 * GIB),
            (r"C:\Windows", 37 * GIB),
        ],
    );
    // 33 GB nuevos: los estudios por dentro, la carpeta nueva y las cintas; nada del padre.
    assert_eq!(
        rutas(&quien_crece(&antes, &ahora)),
        [
            (r"C:\Datos\lote\estudios\pred", 11),
            (r"C:\Datos\lote\otra", 8),
            (r"C:\Datos\lote\estudios\tmp", 6),
            (r"C:\Datos\lote\cintas", 4),
            (r"C:\Datos\lote\estudios", 1),
        ]
    );
    assert!(quien_crece(&ahora, &ahora).is_empty());
}

#[test]
fn lo_que_encoge_no_tapa_a_lo_que_crece() {
    let antes = foto_de(
        MIB,
        &[
            ("P:", 300 * GIB),
            (r"P:\cintas", 230 * GIB),
            (r"P:\cintas\run1", 200 * GIB),
            (r"P:\salidas", 50 * GIB),
            (r"P:\salidas\vieja", 20 * GIB),
        ],
    );
    // Las cintas se quedan en la mitad y se borra una entrega, mientras otras crecen.
    let ahora = foto_de(
        MIB,
        &[
            ("P:", 209 * GIB),
            (r"P:\cintas", 134 * GIB),
            (r"P:\cintas\run1", 101 * GIB),
            (r"P:\salidas", 45 * GIB),
            (r"P:\salidas\nueva", 15 * GIB),
            (r"P:\estudios", 10 * GIB),
        ],
    );
    assert_eq!(
        rutas(&quien_crece(&antes, &ahora)),
        [
            (r"P:\salidas\nueva", 14),
            (r"P:\estudios", 9),
            (r"P:\cintas", 3)
        ]
    );
}

#[test]
fn si_crece_repartido_el_dueño_es_la_carpeta() {
    let mut v = vec![("P:".to_string(), 0), (r"P:\salidas".to_string(), 0)];
    v.extend((0..40).map(|i| (format!(r"P:\salidas\encargo{i}"), GIB / 2)));
    v[0].1 = 20 * GIB;
    v[1].1 = 20 * GIB;
    let v: Vec<_> = v.iter().map(|(k, b)| (k.as_str(), *b)).collect();
    let antes = foto_de(MIB, &[("P:", 0), (r"P:\salidas", 0)]);
    let q = quien_crece(&antes, &foto_de(MIB, &v));
    assert_eq!(rutas(&q), [(r"P:\salidas", 20)]);
    assert_eq!(q[0].nuevas, 40);
}

#[test]
fn compara_con_el_mapa_del_5_de_diciembre() {
    let c = Carpeta::nueva("mapa");
    let p = c.0.join("mapa.json");
    let fila =
        |r: &str, a: u64, l: u64| json!({"ruta": r, "asignados": a, "logicos": l, "archivos": 1});
    let v = json!({"unidad": {"libre": 268 * GIB}, "carpetas_top400": [
        fila("C:\\", 705 * GIB, 793 * GIB), fila("C:\\Datos\\", 494 * GIB, 569 * GIB), fila("C:\\Datos\\peque\\", GIB, GIB)]});
    fs::write(&p, format!("\u{feff}{v}")).unwrap();
    let logico = Foto::lee(&p, false).unwrap();
    assert_eq!(logico.carpetas["C:"].bytes, 793 * GIB);
    assert_eq!((logico.libre, logico.minimo), (268 * GIB, GIB));
    assert_eq!(Foto::lee(&p, true).unwrap().carpetas["C:"].bytes, 705 * GIB);
    // De una carpeta que el mapa no traía sólo se cuenta lo que es seguro nuevo.
    let ahora = foto_de(
        MIB,
        &[
            ("C:", 813 * GIB),
            (r"C:\Datos", 589 * GIB),
            (r"C:\Datos\estudios", 20 * GIB),
        ],
    );
    let q = quien_crece(&logico, &ahora);
    assert_eq!(rutas(&q), [(r"C:\Datos\estudios", 19), (r"C:\Datos", 1)]);
    assert_eq!(
        q[0].nuevas + q[1].nuevas,
        0,
        "el mapa no sabe qué carpetas había"
    );
}

#[test]
fn lo_que_no_esta_en_ninguna_carpeta_tambien_se_dice() {
    let mut antes = foto_de(MIB, &[("C:", 100 * GIB)]);
    let mut ahora = foto_de(MIB, &[("C:", 104 * GIB)]);
    (antes.libre, ahora.libre) = (50 * GIB, 36 * GIB);
    assert_eq!(sin_explicar(&antes, &ahora), 10 * GIB as i64);
}

/// Una lectura cada 10 min durante `horas`, bajando `gb_dia`, con `mas` GB cogidos de paso.
fn historia(horas: u64, gb_dia: f64, mas: impl Fn(u64) -> u64) -> Vec<(u64, u64)> {
    (0..=horas * 6)
        .map(|i| {
            let baja = gb_dia * i as f64 / 144.0 * GIB as f64;
            (
                1_800_000_000_000 + i * HORA / 6,
                300 * GIB - baja as u64 - mas(i) * GIB,
            )
        })
        .collect()
}

#[test]
fn una_compilacion_de_paso_no_engaña_a_la_cuenta() {
    let dia = |h: &[_]| baja_al_dia(h).map(|b| b / GIB as f64);
    let cerca = |x: Option<f64>, y: f64| assert!((x.unwrap() - y).abs() < 0.3, "{x:?} y no {y}");
    cerca(dia(&historia(96, 15.0, |_| 0)), 15.0);
    // Coge 10 GB durante tres horas y los devuelve.
    cerca(
        dia(&historia(96, 6.0, |i| {
            if (300..318).contains(&i) { 10 } else { 0 }
        })),
        6.0,
    );
    // Deja 20 GB hace dos días y ya no los devuelve: eso sí cuenta.
    assert!(dia(&historia(96, 6.0, |i| if i > 290 { 20 } else { 0 })).unwrap() > 12.0);
    // Dos horas no dicen nada.
    assert_eq!(dia(&historia(2, 50.0, |_| 0)), None);
    assert_eq!(baja_al_dia(&[]), None);
    // El reloj se adelantó un día y volvió a su hora: ni se cae ni cuenta lo del futuro.
    let mut h = historia(96, 6.0, |_| 0);
    let n = h.len();
    h[n - 5].0 += 24 * HORA;
    h[n / 2].0 += 90 * HORA;
    cerca(dia(&h), 6.0);
    h.iter_mut().for_each(|x| x.0 = 7);
    assert_eq!(dia(&h), None);
}

#[test]
fn lo_ultimo_que_se_para_es_la_grabacion() {
    let c = Carpeta::nueva("nivel");
    let r = reglas(&c);
    let n = |gb: u64, dias, antes| Nivel::de(gb * GIB, dias, &r, antes);
    use Nivel::*;
    assert_eq!(n(200, None, Bien), Bien);
    assert_eq!(
        n(200, Some(5.0), Bien),
        Avisa,
        "avisa por días aunque sobre sitio"
    );
    assert_eq!(n(99, None, Bien), Avisa);
    assert_eq!(n(59, None, Bien), ParaTrabajo);
    assert_eq!(n(39, None, Bien), SoloGrabar);
    // Vuelve cuando hay 5 GB de más, no antes.
    assert_eq!(n(63, None, ParaTrabajo), ParaTrabajo);
    assert_eq!(n(66, None, ParaTrabajo), Avisa);
    assert_eq!(n(44, None, SoloGrabar), SoloGrabar);
    assert!(r.reserva < r.solo_grabar);
}

#[test]
fn barre_las_piezas_y_deja_los_programas() {
    let c = Carpeta::nueva("barre");
    let r = reglas(&c);
    let t = c.compila("salidas/viejo/target", 72);
    let tmp = c.pon("estudios/tmp/red1_x.f4", 9 * MIB, 30);
    // Los recibos de una cinta no son temporales, aunque estén ahí
    let recibos = ["hora.recode.json", "hora.tgll2.json", "hora.TGLL"]
        .map(|n| c.pon(&format!("estudios/tmp/{n}"), 10, 30));
    let s = lo_que_sobra(&r, ahora_ms());
    assert_eq!(
        s.iter()
            .map(|x| (x.que, x.suma.bytes / MIB))
            .collect::<Vec<_>>(),
        [(Que::Compilaciones, 61), (Que::Temporales, 9)]
    );
    assert_eq!(barre(&r, &s, u64::MAX).unwrap(), 70 * MIB);
    assert!(t.join("release/programa.exe").exists() && t.join("CACHEDIR.TAG").exists());
    assert!(!t.join("release/deps").exists() && !t.join("release/build").exists());
    assert!(!t.join("x86_64-pc-windows-gnu/debug/incremental").exists());
    assert!(!tmp.exists() && c.0.join("estudios/tmp").exists());
    assert!(recibos.iter().all(|r| r.exists()));
    let libro = fs::read_to_string(r.carpeta.join("BARRIDO.jsonl")).unwrap();
    let v: Vec<Value> = libro
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(v.len(), 4);
    assert_eq!(
        (&v[0]["evento"], &v[1]["evento"]),
        (&json!("intencion"), &json!("barrido"))
    );
    assert!(misma(
        v[1]["ruta"].as_str().unwrap(),
        &t.display().to_string()
    ));
    assert!(
        lo_que_sobra(&r, ahora_ms()).is_empty(),
        "no vuelve a proponer lo ya barrido"
    );
}

#[test]
fn hay_cosas_que_no_toca_nunca() {
    let c = Carpeta::nueva("notoca");
    let r = reglas(&c);
    c.compila("salidas/reciente/target", 47);
    c.compila("bueno/target", 900);
    c.compila("repo/.git/target", 900);
    let sin_firma = c.compila("salidas/otra/target", 900);
    fs::write(sin_firma.join("CACHEDIR.TAG"), "cualquier cosa").unwrap();
    // Una sola pieza tocada hace poco basta para no tocar nada de esa carpeta.
    c.compila("salidas/enuso/target", 900);
    c.pon("salidas/enuso/target/release/otro.exe", 10, 1);
    c.pon("estudios/tmp/de_ahora.bin", MIB, 3);
    c.pon("estudios/tmp/foto.JPG", MIB, 900);
    c.pon("estudios/tmp/informe.docx", MIB, 900);
    c.pon("estudios/tmp/hour-1795042800000-0001.tgll2", MIB, 900);
    c.pon("estudios/tmp/hour-1795042800000-0002.jsonl.gz", MIB, 900);
    c.pon("estudios/tmp/.git/objeto", MIB, 900);
    c.pon("estudios/datos/viejo.npy", MIB, 900);
    #[cfg(unix)]
    std::os::unix::fs::symlink(c.0.join("estudios/datos"), c.0.join("estudios/tmp/enlace"))
        .unwrap();
    assert_eq!(lo_que_sobra(&r, ahora_ms()), []);
    let mut r = r;
    let guardar = c.pon("estudios/tmp/guardar.bin", 17, 99);
    assert_eq!(lo_que_sobra(&r, ahora_ms()).len(), 1);
    r.reglas[1].salvo.push(clave(&guardar));
    assert_eq!(lo_que_sobra(&r, ahora_ms()), []);
    // Ni una compilación vieja si dentro hay algo que salvar.
    let vieja = c.compila("salidas/vieja/target", 900);
    assert_eq!(lo_que_sobra(&r, ahora_ms()).len(), 1);
    r.reglas[0].salvo.push(clave(&vieja.join("release/deps")));
    assert_eq!(lo_que_sobra(&r, ahora_ms()), []);
    // Tampoco si la carpeta que se manda barrer es ella misma un enlace.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(c.0.join("estudios/datos"), c.0.join("otra_tmp")).unwrap();
        r.reglas[1].donde = vec![c.0.join("otra_tmp")];
        assert_eq!(lo_que_sobra(&r, ahora_ms()), []);
    }
}

/// El caso que debe fallar: una errata en `salvo`, y se borra lo que había que salvar.
#[test]
fn si_falta_lo_que_habia_que_salvar_o_hay_otro_no_barre() {
    let c = Carpeta::nueva("salvo");
    let mut r = reglas(&c);
    let x = c.pon("estudios/tmp/x", MIB, 99);
    let otro = cerrojo(&r.carpeta).unwrap();
    assert!(otro.is_some() && cerrojo(&r.carpeta).unwrap().is_none());
    assert!(barrer(&r, true).is_err() && x.exists());
    drop(otro);
    let falta = clave(&c.0.join("bueno/targe"));
    r.reglas[0].salvo = vec![falta.clone()];
    let e = barrer(&r, true).unwrap_err().to_string();
    assert!(
        e.contains(&format!("{falta}, que había que salvar")) && x.exists(),
        "{e}"
    );
    r.reglas[0].salvo.clear();
    barrer(&r, true).unwrap();
    assert!(!x.exists());
}

/// El caso que debe fallar: el vigilante une y a la vez se pide a mano. Lo vio el revisor de GitHub.
#[test]
fn con_otro_en_marcha_no_se_une() {
    let c = Carpeta::nueva("unir");
    let mut r = reglas(&c);
    r.repetidos = Some(repetidos::Regla {
        donde: vec![c.0.join("estudios")],
        salvo: Vec::new(),
        sin_tocar_d: 1,
        unir: true,
        cada_d: 7,
    });
    c.pon("estudios/uno/x", MIB, 99);
    let otro = cerrojo(&r.carpeta).unwrap();
    let e = unir(&r, true, None).unwrap_err().to_string();
    assert!(e.contains("hay otro en marcha"), "{e}");
    // Mirar no estorba a nadie.
    unir(&r, false, None).unwrap();
    drop(otro);
    unir(&r, true, None).unwrap();
}

#[test]
fn para_en_cuanto_hay_sitio_y_sin_libro_no_borra() {
    let c = Carpeta::nueva("meta");
    let r = reglas(&c);
    c.pon("estudios/tmp/a", MIB, 99);
    let s = lo_que_sobra(&r, ahora_ms());
    assert_eq!(s.len(), 1);
    assert_eq!(barre(&r, &s, 1).unwrap(), 0, "ya hay más de un byte libre");
    assert!(s[0].ruta.exists());
    // Si alguien lo vuelve a usar entre que se lista y se borra, se queda.
    let otra = c.pon("estudios/tmp/a", MIB, 98);
    assert_eq!(barre(&r, &s, u64::MAX).unwrap(), 0);
    assert!(otra.exists() && !r.carpeta.join("BARRIDO.jsonl").exists());
    let s = lo_que_sobra(&r, ahora_ms());
    fs::create_dir(r.carpeta.join("BARRIDO.jsonl")).unwrap();
    assert!(barre(&r, &s, u64::MAX).is_err());
    assert!(s[0].ruta.exists());
}

#[test]
fn el_recuento_de_fondo_respeta_recibos_y_exclusiones() {
    let c = Carpeta::nueva("recuento");
    let mut r = reglas(&c);
    let vieja = c.compila("salidas/vieja/target", 99);
    r.reglas[0].salvo.push(clave(&vieja.join("release/deps")));
    c.pon("estudios/tmp/hora.ReCoDe.JsOn", 17, 99);
    c.pon("estudios/tmp/hora.TGLL2.tmp", 11, 99);
    c.pon("estudios/tmp/descartable.bin", 23, 99);
    assert_eq!(cuanto_sobra(&r), (1, 23));
}

#[test]
fn cada_pasada_deja_el_estado() {
    let c = Carpeta::nueva("pasada");
    c.pon("cintas/hora", 3 * MIB, 1);
    let mut r = reglas(&c);
    r.topes = vec![(clave(&c.0.join("cintas")), MIB)];
    r.barrer = false;
    r.copia = Some(c.0.join("disco.json"));
    let sobra = c.pon("estudios/tmp/x", MIB, 99);
    let mut v = Vigia::sigue(r.clone(), None);
    let lee = || -> Value {
        serde_json::from_slice(&fs::read(r.carpeta.join("DISCO.json")).unwrap()).unwrap()
    };
    let t = ahora_ms();
    v.pasada(t, (50 * GIB, 900 * GIB)).unwrap();
    // La foto va por su lado, y lo que queda ya está dicho.
    assert_eq!(lee()["nivel"], "para_trabajo");
    assert_eq!(lee()["cintas"], 0);
    while v.mirando.as_ref().is_some_and(|h| !h.is_finished()) {
        thread::sleep(Duration::from_millis(5));
    }
    v.pasada(t, (50 * GIB, 900 * GIB)).unwrap();
    let e = lee();
    assert_eq!(e["nivel"], "para_trabajo");
    assert_eq!(e["cintas"], json!(3 * MIB));
    assert_eq!(e["pasan_de_su_tope"][0]["bytes"], json!(3 * MIB));
    assert_eq!(e["sobra"], json!({"cuantas": 1, "bytes": MIB}));
    assert!(e["frase"].as_str().unwrap().starts_with("Quedan 50,0 GB."));
    assert!(sobra.exists(), "sin permiso para barrer sólo lo cuenta");
    let copia = || fs::read(c.0.join("disco.json")).unwrap();
    assert_eq!(copia(), fs::read(r.carpeta.join("DISCO.json")).unwrap());
    assert_eq!(fotos(&r.carpeta.join("fotos")).len(), 1);
    // Diez minutos después no repite la foto.
    v.pasada(t + HORA / 6, (300 * GIB, 900 * GIB)).unwrap();
    assert_eq!(lee()["nivel"], "bien");
    assert_eq!(fotos(&r.carpeta.join("fotos")).len(), 1);
    assert!(v.mirando.is_none());
    assert_eq!(lee_historia(&r.carpeta.join("LIBRE.jsonl")).len(), 3);
}

#[test]
fn al_abrirse_otra_vez_mide_antes_de_buscar_nada() {
    let c = Carpeta::nueva("sigue");
    let r = reglas(&c);
    let sobra = c.pon("estudios/tmp/x", MIB, 99);
    let t = ahora_ms();
    Foto {
        utc_ms: t,
        ..foto_de(MIB, &[(&clave(&c.0.join("cintas")), 3 * MIB)])
    }
    .guarda(&r.carpeta.join("fotos"))
    .unwrap();
    let estado = r.carpeta.join("DISCO.json");
    fs::write(&estado, r#"{"sobra": {"cuantas": 7, "bytes": 5}}"#).unwrap();
    let mut v = Vigia::sigue(r, None);
    v.pasada(t, (500 * GIB, 900 * GIB)).unwrap();
    let e = lee_json(&estado);
    assert_eq!(e["cintas"], json!(3 * MIB));
    // Dice lo que sobraba la última vez: hasta la siguiente foto no lo cuenta de nuevo.
    assert_eq!(e["sobra"], json!({"cuantas": 7, "bytes": 5}));
    assert!(sobra.exists() && v.mirando.is_none());
}

#[test]
fn avisa_antes_de_que_las_cintas_lleguen_a_su_tope() {
    let c = Carpeta::nueva("tope");
    let r = reglas(&c);
    let d = |x: &str| clave(&c.0.join(x));
    let de = |utc_ms, l2: u64| {
        let (a, b) = (d("cintas"), d("datos"));
        Foto {
            utc_ms,
            ..foto_de(MIB, &[(&a, l2 * GIB), (&b, 30 * GIB)])
        }
    };
    let h = hallazgo(&r, Some(&de(0, 200)), &de(24 * HORA, 204), (0, 0));
    assert_eq!((h.cintas, h.dias_tope), (234 * GIB, Some(9.0)));
    assert!(
        frase(300 * GIB, None, None, &h)
            .contains("Las cintas (234,0 GB) llegan a su tope en 9 días.")
    );
    // Mientras se quedan en la mitad encogen: no hay fecha.
    assert_eq!(
        hallazgo(&r, Some(&de(0, 200)), &de(24 * HORA, 150), (0, 0)).dias_tope,
        None
    );
}

#[test]
fn con_permiso_barre_solo_cuando_hace_falta() {
    let c = Carpeta::nueva("permiso");
    let r = reglas(&c);
    let x = c.pon("estudios/tmp/x", MIB, 99);
    let mut v = Vigia::sigue(r.clone(), None);
    v.pasada(ahora_ms(), (500 * GIB, 900 * GIB)).unwrap();
    assert!(x.exists(), "sobra sitio: no se toca nada");
    // Una copia que no se puede escribir no estorba, y lo que falló queda dicho.
    v.r.copia = Some(c.0.join("no/existe.json"));
    v.aviso = Some("algo".into());
    v.pasada(ahora_ms() + HORA, (500 * GIB, 900 * GIB)).unwrap();
    let t = fs::read_to_string(r.carpeta.join("DISCO.json")).unwrap();
    assert!(t.contains(r#""aviso": "algo""#));
    if let Some(recorrido) = v.mirando.take() {
        recorrido.join().unwrap().unwrap();
    }
}

#[test]
fn dentro_no_confunde_carpetas_que_empiezan_igual() {
    assert!(dentro(r"C:\a\b\c", "c:/A/B") && dentro("/x/y", "/x/y"));
    assert!(!dentro("/x/yy", "/x/y") && !dentro("/x", "/x/y") && !dentro("/ñ", "/nn"));
}
