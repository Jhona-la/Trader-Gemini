//! DINERO-EXACTO r1 (Anexo F del plan integral 20261128; encargo
//! 20261128-2140-qoder-dineroexacto): contrato del dinero exacto y de las
//! fuentes por fill y de caja que alimentan el certificado de ciclos.
//!
//! La cuadratura que cierra a 0 exacto y detecta 1e-8 YA esta probada a nivel
//! de certificado en tests/demo_ciclos_completos_contract.rs
//! (`demo_ciclos_12_cuadratura_exacta_sin_tolerancia`: saldo 1000 -> 1030
//! cuadra VALIDO; "1030.00000001" => `CuadraturaDescuadrada` y puerta
//! cerrada). Aqui se prueba el dinero que ENTRA a esa maquinaria: textos
//! decimales exactos, suma exacta de 10.000 importes, fuente por fill con
//! identidad, caja exacta de income y saldo de borde exacto.

use execution_engine::execution_evidence::parse_saldo_venue;
use execution_engine::fuente_caja;
use execution_engine::fuente_fills::{self, FillExacto};
use execution_engine::importe_venue::{
    importe_de_texto, importe_venue, CausaImporteNd, DecimalExacto, ImporteVenue,
};
use std::sync::{Mutex, OnceLock};

/// Los depositos de las fuentes son globales: estas pruebas se serializan
/// (mismo patron que TEST_QUEUE_LOCK de trade_accounting).
static CERROJO: OnceLock<Mutex<()>> = OnceLock::new();
fn cerrojo() -> &'static Mutex<()> {
    CERROJO.get_or_init(|| Mutex::new(()))
}

fn imp(t: &str) -> Result<ImporteVenue, CausaImporteNd> {
    importe_de_texto(t)
}

fn fill_prueba(
    simbolo: &str,
    order_id: u64,
    trade_id: u64,
    qty: &str,
    precio: &str,
    comision: &str,
    rp: &str,
) -> FillExacto {
    FillExacto {
        simbolo: simbolo.into(),
        order_id,
        trade_id,
        lado: "BUY".into(),
        pierna: "LONG".into(),
        is_maker: false,
        tiempo_ms: 1_700_000_000_000,
        qty: imp(qty),
        precio: imp(precio),
        comision: imp(comision),
        activo_comision: "USDT".into(),
        rp: imp(rp),
    }
}

/// Textos con muchos decimales (los literales del encargo): el valor es
/// exacto, la cadena original se conserva y el f64 es SOLO presentacion.
#[test]
fn dinero_exacto_01_textos_con_muchos_decimales() {
    let satoshi = importe_de_texto("0.00000001").expect("un satoshi es un decimal plano");
    assert_eq!((satoshi.valor.mantisa(), satoshi.valor.cifras()), (1, 8));
    assert_eq!(satoshi.original, "0.00000001");
    assert_eq!(satoshi.valor.texto(), "0.00000001");
    let grande = importe_de_texto("123456789.12345678").expect("entero y fraccion largos");
    assert_eq!(
        (grande.valor.mantisa(), grande.valor.cifras()),
        (12_345_678_912_345_678, 8)
    );
    assert_eq!(grande.valor.texto(), "123456789.12345678");
    assert_eq!(grande.original, "123456789.12345678");
    assert_eq!(
        grande.valor.como_f64(),
        123456789.12345678,
        "solo presentacion"
    );
    // Un numero JSON con decimales NO tiene texto: N/D, nunca un f64 reconvertido.
    assert_eq!(
        importe_venue(Some(&serde_json::json!(0.0001))),
        Err(CausaImporteNd::NumeroJsonSinTexto)
    );
}

/// Suma de 10.000 importes: exacta, con escalas mezcladas, sin redondeo.
#[test]
fn dinero_exacto_02_suma_de_10_000_importes_exacta() {
    let mut acc = DecimalExacto::CERO;
    for _ in 0..10_000 {
        acc = acc
            .checked_add(importe_de_texto("0.00000001").unwrap().valor)
            .expect("10.000 satoshis caben en i128");
    }
    assert_eq!(acc.texto(), "0.0001", "10.000 x 0.00000001 exacto");
    let mut grandes = DecimalExacto::CERO;
    for _ in 0..10_000 {
        grandes = grandes
            .checked_add(importe_de_texto("123456789.12345678").unwrap().valor)
            .expect("10.000 importes grandes caben en i128");
    }
    // r1b (B1): 10.000 x 123456789.12345678 = 1234567891234.5678. r1 esperaba un valor
    // mil veces mayor (la mantisa con el punto corrido) y la prueba nacia roja.
    assert_eq!(grandes.texto(), "1234567891234.5678");
    // Escalas distintas: se reescala a la mayor y la resta tambien es exacta.
    let mixto = DecimalExacto::CERO
        .checked_add(importe_de_texto("0.1").unwrap().valor)
        .unwrap()
        .checked_add(importe_de_texto("0.00000001").unwrap().valor)
        .unwrap()
        .checked_sub(importe_de_texto("0.00000002").unwrap().valor)
        .unwrap();
    assert_eq!(mixto.texto(), "0.09999999");
    // 0.1 + 0.2: exacto en decimal, no en f64 (por eso el dinero viaja como texto).
    let decimal = importe_de_texto("0.1")
        .unwrap()
        .valor
        .checked_add(importe_de_texto("0.2").unwrap().valor)
        .unwrap();
    assert_eq!(decimal.texto(), "0.3");
    assert_ne!(
        0.1 + 0.2,
        0.3,
        "el f64 no es exacto: no sirve para la cuadratura"
    );
}

/// Una unidad en la octava cifra (1e-8) es un valor DISTINTO: la comparacion
/// exacta la detecta (en el certificado, `CuadraturaDescuadrada`).
#[test]
fn dinero_exacto_03_detecta_1e_8_de_diferencia() {
    let a = importe_de_texto("1030").unwrap().valor;
    let b = importe_de_texto("1030.00000001").unwrap().valor;
    assert_eq!(a.cmp_exacto(&b), Some(std::cmp::Ordering::Less));
    assert_ne!(a.texto(), b.texto());
    let c = importe_de_texto("1030.000").unwrap().valor;
    assert_eq!(
        a.cmp_exacto(&c),
        Some(std::cmp::Ordering::Equal),
        "otro texto, mismo valor"
    );
}

/// Fuente por fill: identidad, importes exactos, replay identico sin duplicar,
/// contradiccion conservada, tradeId 0 sin dedup, fill sin marca contado.
#[test]
fn fuente_fills_01_identidad_replay_y_contradiccion() {
    let _g = cerrojo().lock().unwrap_or_else(|e| e.into_inner());
    fuente_fills::limpiar_para_tests();
    let fill = fill_prueba("BTCUSDT", 99, 7, "0.5", "60050", "0.00000001", "-0.015");
    assert!(
        fuente_fills::registrar(fill.clone()),
        "la primera vez agrega"
    );
    assert!(
        !fuente_fills::registrar(fill.clone()),
        "el replay identico no duplica"
    );
    assert_eq!(fuente_fills::total(), 1);
    let dentro = fuente_fills::ventana(1_699_999_999_000, 1_700_000_001_000);
    assert_eq!(dentro.len(), 1);
    assert_eq!(
        (
            dentro[0].simbolo.as_str(),
            dentro[0].order_id,
            dentro[0].trade_id
        ),
        ("BTCUSDT", 99, 7),
        "identidad del registro"
    );
    assert_eq!(
        dentro[0].rp.as_ref().unwrap().valor.texto(),
        "-0.015",
        "rp con signo, exacto"
    );
    assert_eq!(dentro[0].comision.as_ref().unwrap().original, "0.00000001");
    // Contradiccion: misma identidad, otro importe: se conserva (la juzga el certificado).
    let otra = fill_prueba("BTCUSDT", 99, 7, "0.5", "60050", "0.00000001", "-0.02");
    assert!(
        fuente_fills::registrar(otra),
        "la contradiccion se conserva"
    );
    assert_eq!(fuente_fills::total(), 2);
    assert_eq!(
        fuente_fills::ventana(1_699_999_999_000, 1_700_000_001_000).len(),
        2
    );
    // Fuera de la ventana: no sale.
    assert!(fuente_fills::ventana(0, 1_000).is_empty());
    fuente_fills::limpiar_para_tests();
}

#[test]
fn fuente_fills_02_tradeid_cero_y_sin_marca() {
    let _g = cerrojo().lock().unwrap_or_else(|e| e.into_inner());
    fuente_fills::limpiar_para_tests();
    // tradeId 0: dos fills sin identidad NO colapsan en uno.
    let a = fill_prueba("BTCUSDT", 5, 0, "1", "1", "0", "0");
    let b = fill_prueba("BTCUSDT", 5, 0, "1", "1", "0", "0");
    assert!(fuente_fills::registrar(a));
    assert!(fuente_fills::registrar(b), "sin identidad no se deduplica");
    assert_eq!(fuente_fills::total(), 2);
    // Sin marca T: no se puede ventilar; se cuenta, no se pierde en silencio.
    let sin_marca = FillExacto {
        tiempo_ms: 0,
        ..fill_prueba("ETHUSDT", 6, 8, "1", "2", "0", "0")
    };
    assert!(
        !fuente_fills::registrar(sin_marca),
        "sin T no entra a la ventana"
    );
    assert_eq!(fuente_fills::sin_marca(), 1);
    assert_eq!(fuente_fills::total(), 2);
    fuente_fills::limpiar_para_tests();
}

/// D1 (r1b): el hilo de ordenes solo ENCOLA; registra el hilo de fondo y `ventana`
/// drena antes de leer. El replay encolado dos veces no duplica; un fill sin `T` no
/// entra al canal y se cuenta en el acto; sin nada en vuelo `drenar` vuelve ya.
#[test]
fn fuente_fills_03_encola_y_el_hilo_de_fondo_registra() {
    let _g = cerrojo().lock().unwrap_or_else(|e| e.into_inner());
    fuente_fills::limpiar_para_tests();
    assert!(
        fuente_fills::drenar(fuente_fills::TOPE_DRENE),
        "sin nada en vuelo"
    );
    let fill = fill_prueba("BTCUSDT", 11, 9, "0.5", "60050", "0.00000001", "-0.015");
    assert!(fuente_fills::encolar(fill.clone()), "queda encolado");
    assert!(fuente_fills::encolar(fill), "el replay tambien se encola");
    let dentro = fuente_fills::ventana(1_699_999_999_000, 1_700_000_001_000);
    assert_eq!(
        dentro.len(),
        1,
        "`ventana` drena antes de leer y el replay no duplica"
    );
    assert_eq!(dentro[0].rp.as_ref().unwrap().valor.texto(), "-0.015");
    assert!(
        fuente_fills::drenar(fuente_fills::TOPE_DRENE),
        "todo lo encolado quedo registrado"
    );
    assert_eq!(fuente_fills::descartados(), 0, "nada se descarto");
    let sin_marca = FillExacto {
        tiempo_ms: 0,
        ..fill_prueba("ETHUSDT", 12, 10, "1", "2", "0", "0")
    };
    assert!(!fuente_fills::encolar(sin_marca), "sin T no entra al canal");
    assert_eq!(
        fuente_fills::sin_marca(),
        1,
        "contado en el acto, sin esperar al hilo"
    );
    assert_eq!(fuente_fills::total(), 1);
    fuente_fills::limpiar_para_tests();
}

/// Caja exacta de income desde el body REST: filas nuevas, replay sin
/// duplicar, contradiccion conservada, sin identidad fuera, numero JSON N/D.
#[test]
fn fuente_caja_01_filas_exactas_del_body_rest() {
    let _g = cerrojo().lock().unwrap_or_else(|e| e.into_inner());
    fuente_caja::limpiar_para_tests();
    let body = r#"[{"symbol":"BTCUSDT","incomeType":"REALIZED_PNL","income":"0.12345678","asset":"USDT","time":1700000000000,"tranId":1,"tradeId":"7"},{"symbol":"BTCUSDT","incomeType":"COMMISSION","income":"-0.00000001","asset":"USDT","time":1700000000001,"tranId":2,"tradeId":""}]"#;
    assert_eq!(fuente_caja::registrar_body(body), 2, "dos filas nuevas");
    assert_eq!(
        fuente_caja::registrar_body(body),
        0,
        "el replay identico no agrega"
    );
    let ventana = fuente_caja::ventana(1_700_000_000_000, 1_700_000_000_002);
    assert_eq!(ventana.len(), 2);
    assert_eq!(
        ventana[0].importe.as_ref().unwrap().valor.texto(),
        "0.12345678",
        "ocho cifras decimales exactas"
    );
    assert_eq!(ventana[0].importe.as_ref().unwrap().original, "0.12345678");
    assert_eq!(
        ventana[1].importe.as_ref().unwrap().valor.texto(),
        "-0.00000001"
    );
    // Contradiccion: misma identidad, otro importe.
    let contradictorio = r#"[{"symbol":"BTCUSDT","incomeType":"REALIZED_PNL","income":"0.5","asset":"USDT","time":1700000000000,"tranId":1,"tradeId":"7"}]"#;
    assert_eq!(fuente_caja::registrar_body(contradictorio), 1);
    assert_eq!(fuente_caja::total(), 3, "la contradiccion se conserva");
    // Sin identidad (tranId 0): no entra, como el legado la cuarentena.
    let sin_identidad = r#"[{"symbol":"X","incomeType":"FUNDING_FEE","income":"1","asset":"USDT","time":1700000000009,"tranId":0,"tradeId":""}]"#;
    assert_eq!(fuente_caja::registrar_body(sin_identidad), 0);
    // Importe numerico JSON: causa NumeroJsonSinTexto (CICLOS-3 C6), fail-closed.
    let numerico = r#"[{"symbol":"X","incomeType":"FUNDING_FEE","income":0.5,"asset":"USDT","time":1700000000010,"tranId":3,"tradeId":""}]"#;
    assert_eq!(fuente_caja::registrar_body(numerico), 1);
    let nd = fuente_caja::ventana(1_700_000_000_010, 1_700_000_000_011);
    assert_eq!(nd.len(), 1);
    assert_eq!(nd[0].importe, Err(CausaImporteNd::NumeroJsonSinTexto));
    // Body que no es arreglo: no registra nada.
    assert_eq!(fuente_caja::registrar_body(r#"{"code":-1121}"#), 0);
    fuente_caja::limpiar_para_tests();
}

/// Saldo de borde exacto desde /fapi/v2/account: texto exacto del
/// walletBalance del activo de margen; schema cerrado; importe N/D con causa.
#[test]
fn saldo_01_parse_saldo_venue_exacto_y_fail_closed() {
    let cuenta = r#"{"assets":[{"asset":"BNB","walletBalance":"1.5"},{"asset":"USDT","walletBalance":"105.25432109"}]}"#;
    let importe = parse_saldo_venue(cuenta).expect("schema valido");
    let exacto = importe.expect("walletBalance legible");
    assert_eq!(exacto.valor.texto(), "105.25432109");
    assert_eq!(exacto.original, "105.25432109");
    // Sin assets[] / activo ausente / repetido: fallo cerrado de schema.
    assert!(parse_saldo_venue("{}").is_err());
    assert!(parse_saldo_venue(r#"{"assets":[]}"#).is_err());
    assert!(parse_saldo_venue(r#"{"assets":[{"asset":"BNB","walletBalance":"1"}]}"#).is_err());
    let repetido =
        r#"{"assets":[{"asset":"USDT","walletBalance":"1"},{"asset":"USDT","walletBalance":"2"}]}"#;
    assert!(parse_saldo_venue(repetido).is_err());
    // walletBalance numerico: el texto ya se perdio; N/D con su causa.
    let numerico = parse_saldo_venue(r#"{"assets":[{"asset":"USDT","walletBalance":105.25}]}"#)
        .expect("schema valido");
    assert_eq!(numerico, Err(CausaImporteNd::NumeroJsonSinTexto));
    // Ausente: N/D, nunca un cero inventado.
    let ausente = parse_saldo_venue(r#"{"assets":[{"asset":"USDT"}]}"#).expect("schema valido");
    assert_eq!(ausente, Err(CausaImporteNd::Ausente));
}
