use super::diagnosticar_datos_locales;
use cache_columnas::{EntradaHora, Manifiesto, NOMBRE_MANIFIESTO};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture(PathBuf);

impl Fixture {
    fn nueva(caso: &str) -> Self {
        let instante = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let ruta = std::env::temp_dir().join(format!(
            "god_engine_datos_{caso}_{}_{}",
            std::process::id(),
            instante.as_nanos()
        ));
        fs::create_dir(&ruta).unwrap();
        Self(ruta)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cache_columnas_publica_extremos_por_par() {
    let fixture = Fixture::nueva("cache");
    let hora = |clave: &str, fuente: &str, simbolo: &str, min, max| EntradaHora {
        clave: clave.into(),
        fuente: fuente.into(),
        simbolo: simbolo.into(),
        hora_ms: 0,
        origen_logica: String::new(),
        origen_fisica: String::new(),
        representacion: "bin".into(),
        sha256_original: String::new(),
        bytes_original: 0,
        sha256_contenedor: None,
        sha256_indice: String::new(),
        construida_ms: 0,
        ultimo_acceso_ms: Some(7),
        bytes: 0,
        rows: 1,
        registro_desde: 0,
        registro_hasta: 1,
        pub_min_ms: min,
        pub_max_ms: max,
    };
    let manifiesto = Manifiesto {
        horas: vec![
            hora("b", "sintetico", "UNO", 90, 110),
            hora("a", "sintetico", "UNO", 10, 20),
            hora("c", "secundario", "UNO", 400, 500),
            hora("d", "sintetico", "DOS", 900, 990),
        ],
        ..Manifiesto::default()
    };
    let ruta = fixture.0.join(NOMBRE_MANIFIESTO);
    let original = serde_json::to_vec(&manifiesto).unwrap();
    fs::write(&ruta, &original).unwrap();

    let lineas = diagnosticar_datos_locales(
        Some(&fixture.0),
        Some("sintetico:UNO, secundario:UNO, invalido, sintetico:AUSENTE"),
        None,
        None,
    );
    assert_eq!(
        lineas.iter().map(String::as_str).collect::<Vec<_>>(),
        vec![
            r#"INFO [CACHE-COLUMNAS] fuente="sintetico" simbolo="UNO" pub_min_ms=10 pub_max_ms=110"#,
            r#"INFO [CACHE-COLUMNAS] fuente="secundario" simbolo="UNO" pub_min_ms=400 pub_max_ms=500"#,
            "WARN [CACHE-COLUMNAS] se esperaba un par fuente:simbolo",
            r#"WARN [CACHE-COLUMNAS] fuente="sintetico" simbolo="AUSENTE" sin rango publicado"#,
            "WARN [TICK-TAPE] falta TG_DIAG_TICK_TAPE",
        ]
    );
    assert_eq!(fs::read(&ruta).unwrap(), original);
    assert_eq!(fs::read_dir(&fixture.0).unwrap().count(), 1);

    fs::write(&ruta, b"{").unwrap();
    let lineas = diagnosticar_datos_locales(Some(&fixture.0), Some("sintetico:UNO"), None, None);
    assert!(lineas[0].ends_with("error al leer el manifiesto"));
    assert_eq!(fs::read(&ruta).unwrap(), b"{".to_vec());
}

#[test]
fn tick_tape_publica_transporte_y_respeta_presupuesto() {
    let fixture = Fixture::nueva("cinta");
    let ruta = fixture.0.join("sintetica.bin");
    let tgb = tick_tape::logica::ruta_tgb(&ruta);
    let mut original = 1_i64.to_le_bytes().to_vec();
    for campo in [10.0_f64, 11.0, 2.0, 3.0] {
        original.extend_from_slice(&campo.to_le_bytes());
    }
    let original = original.repeat(tick_tape::tgb::REGISTRO);
    let contenedor = tick_tape::tgb::empaquetar(&original).unwrap();
    assert!(contenedor.len() < original.len());
    let tope = original.len().to_string();
    let diagnosticar =
        |ruta: &std::path::Path, tope| diagnosticar_datos_locales(None, None, Some(ruta), tope);
    fs::write(&tgb, &contenedor).unwrap();

    let lineas = diagnosticar(&ruta, Some(tope.as_str()));
    assert!(lineas[1].starts_with(&format!(
        "INFO [TICK-TAPE] transporte=Tgb {{ bytes_contenedor: {}, sha256_contenedor: ",
        contenedor.len()
    )));
    assert!(lineas[1].ends_with(&format!("bytes_original={tope}")));
    assert_eq!(fs::read(&tgb).unwrap(), contenedor);
    assert!(!ruta.exists());

    let tope_insuficiente = (original.len() - 1).to_string();
    assert!(diagnosticar(&ruta, Some(tope_insuficiente.as_str()))[1]
        .ends_with("causa_tgb=Some(Presupuesto)"));
    assert!(
        diagnosticar(&fixture.0.join("ausente.bin"), Some(tope.as_str()))[1]
            .contains("tipo=NotFound")
    );
    assert!(diagnosticar(&ruta, None)[1].contains("TG_DIAG_TICK_TAPE_MAX_BYTES"));

    fs::write(&ruta, &original).unwrap();
    assert_eq!(
        diagnosticar(&ruta, Some(tope.as_str()))[1],
        format!("INFO [TICK-TAPE] transporte=Bin bytes_original={tope}")
    );
    assert_eq!(fs::read(&ruta).unwrap(), original);
    assert_eq!(fs::read(&tgb).unwrap(), contenedor);
}

#[test]
fn tick_tape_omite_contenedor_y_original_sobre_el_tope() {
    let fixture = Fixture::nueva("cinta-sobre-el-tope");
    let ruta = fixture.0.join("sintetica.bin");
    let tgb = tick_tape::logica::ruta_tgb(&ruta);
    let original = b"tick";
    let contenedor = tick_tape::tgb::empaquetar(original).unwrap();
    assert!(contenedor.len() > original.len());
    fs::write(&tgb, &contenedor).unwrap();
    let diagnosticar =
        |tope: usize| diagnosticar_datos_locales(None, None, Some(&ruta), Some(&tope.to_string()));
    let aviso =
        "WARN [TICK-TAPE] error al abrir la cinta tipo=InvalidData causa_tgb=Some(Presupuesto)";
    assert_eq!(diagnosticar(original.len())[1], aviso);
    assert!(diagnosticar(contenedor.len())[1].starts_with("INFO [TICK-TAPE] transporte=Tgb"));

    // Si se lee el cuerpo antes del tope original, el decodificador devuelve Sello.
    let mut contenedor = contenedor;
    let inicio_largo = tick_tape::tgb::MAGIA_TGB.len();
    let largo = ((contenedor.len() + 1) as u64).to_le_bytes();
    contenedor[inicio_largo..inicio_largo + largo.len()].copy_from_slice(&largo);
    fs::write(&tgb, &contenedor).unwrap();
    assert_eq!(diagnosticar(contenedor.len())[1], aviso);
}
