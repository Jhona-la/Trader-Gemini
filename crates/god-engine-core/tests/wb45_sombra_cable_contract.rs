//! WB-4/WB-5 EN SOMBRA — contrato de fuente del cable en el núcleo: el libro de
//! decisiones y el f encogido se CALCULAN y se REGISTRAN, pero ninguna
//! decisión los lee. La orden sigue usando la p calibrada de hoy
//! (`calibrator_by_coin` / `confidence_calibrator`) y el `kelly_fraction` del
//! legado. La conducta (órdenes idénticas byte a byte a C3) la fija la traza
//! del replay de referencia (`backtest-engine/tests/wb45_sombra_identidad_ordenes.rs`).

const NUCLEO: &str = include_str!("../src/lib.rs");
const RIESGO: &str = include_str!("../../risk-engine/src/lib.rs");
const LIBRO: &str = include_str!("../src/libro_decisiones.rs");

/// Líneas de código (sin comentarios de línea), recortadas.
fn lineas(fuente: &str) -> Vec<String> {
    fuente
        .replace("\r\n", "\n")
        .lines()
        .map(|l| l.split("//").next().unwrap_or("").trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn sin_espacios(fuente: &str) -> String {
    lineas(fuente).concat().split_whitespace().collect()
}

/// Clave literal de una línea de la tabla de índices de REG1 con la forma
/// exacta `"sombra_wb5_<nombre>" => Some(<n>),`; `None` para otra forma.
fn indice_wb5(uso: &str) -> Option<&str> {
    let t = uso.trim_start();
    t.strip_prefix("\"sombra_wb5_")?;
    let fin = t.find("\" => Some(")?;
    let cola = t[fin + "\" => Some(".len()..].strip_suffix("),")?;
    if cola.is_empty() || !cola.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(&t[..fin + 1])
}

/// El núcleo sólo ESCRIBE en el libro de decisiones (y lee su diagnóstico
/// para la telemetría dentro del propio módulo).
#[test]
fn wb4_el_nucleo_solo_escribe_en_el_libro() {
    let permitidos = [
        ("pub mod libro_decisiones;", 1),
        (
            "pub libro_decisiones: libro_decisiones::LibroDecisiones,",
            1,
        ),
        (
            "libro_decisiones: libro_decisiones::LibroDecisiones::new(n_coins),",
            1,
        ),
        ("if self.libro_decisiones.observar(", 1),
        ("self.libro_decisiones.avisar(self.trazas_diagnosticas);", 2),
        ("let _ = self.libro_decisiones.registrar_vetada(", 2),
        ("libro_decisiones::Decision::desde_geometria(", 2),
        ("self.libro_decisiones.alimentar_ejecutada(", 1),
        ("libro_decisiones::fuente_vetada(", 1),
    ];
    let usos: Vec<String> = lineas(NUCLEO)
        .into_iter()
        .filter(|l| l.contains("libro_decisiones"))
        .collect();
    for uso in &usos {
        assert!(
            permitidos.iter().any(|(p, _)| uso.starts_with(p)),
            "uso del libro no permitido en el núcleo: `{uso}`"
        );
    }
    for (p, veces) in permitidos {
        assert_eq!(
            usos.iter().filter(|u| u.starts_with(p)).count(),
            veces,
            "`{p}`"
        );
    }
    // Nada del libro llega a la p de la orden: la p calibrada sale de los
    // calibradores vivos, como en C3.
    let nucleo = sin_espacios(NUCLEO);
    assert_eq!(
        nucleo.matches("let_=self.libro_decisiones.registrar_vetada(libro_decisiones::Decision::desde_geometria(").count(),
        2,
        "registrar_vetada debe recibir Decision::desde_geometria directamente"
    );
    assert!(nucleo.contains(
        "self.calibrator_by_coin[coin_id].calibrate_at(raw_confidence_score,event_time_ms)"
    ));
    assert!(nucleo.contains(".calibrate_at(raw_confidence_score,event_time_ms)};calibrated_intent.win_probability=cal_prob;"));
    assert!(
        !nucleo.contains("p_sombra("),
        "el núcleo no consulta la p en sombra"
    );
    assert!(!nucleo.contains(".diagnostico()"), "ni su diagnóstico");
    // El libro no toca los calibradores vivos ni el registro.
    let libro = sin_espacios(LIBRO);
    for prohibido in [
        "calibrator_by_coin",
        "confidence_calibrator",
        "registry",
        "arena",
    ] {
        assert!(
            !libro.contains(prohibido),
            "libro_decisiones.rs usa `{prohibido}`"
        );
    }
}

/// El f encogido se calcula junto al legado y solo se mide. El
/// `kelly_fraction` que se guarda sigue siendo el de `calculate_kelly_fraction`
/// y nadie lee las claves `sombra_wb5_*`.
#[test]
fn wb5_el_f_encogido_solo_se_registra() {
    let nucleo = sin_espacios(NUCLEO);
    let legado = nucleo
        .find("letkelly_f=risk_engine::kelly::calculate_kelly_fraction(new_wr,pf_para_kelly,")
        .expect("el legado sigue calculando kelly_f");
    let guarda = nucleo
        .find("coin.metrics.kelly_fraction.store(kelly_f,Ordering::Relaxed);")
        .expect("y se guarda tal cual");
    let sombra = nucleo
        .find("letsombra_wb5=risk_engine::kelly::kelly_con_encogimiento(")
        .expect("la sombra se calcula en el cierre");
    assert!(
        legado < guarda && guarda < sombra,
        "la sombra va después de guardar el legado"
    );
    assert_eq!(nucleo.matches("kelly_con_encogimiento(").count(), 1);
    assert_eq!(
        nucleo.matches(".kelly_fraction.store(").count(),
        1,
        "un solo escritor de kelly_fraction"
    );
    // Solo se admite una copia de la f para la medida de la siguiente entrada.
    // Las líneas de la tabla de índices de REG1 (`"sombra_wb5_<n>" => Some(<i>),`)
    // sólo asocian cada clave a su posición fija; se admiten exactamente
    // las 5 claves esperadas y ninguna otra forma.
    const INDICES_WB5: [&str; 5] = [
        "\"sombra_wb5_b_lcb\"",
        "\"sombra_wb5_f\"",
        "\"sombra_wb5_n\"",
        "\"sombra_wb5_p_lcb\"",
        "\"sombra_wb5_s\"",
    ];
    let lineas_nucleo = lineas(NUCLEO);
    let mut indices_wb5: Vec<&str> = Vec::new();
    for uso in lineas_nucleo.iter().filter(|l| l.contains("sombra_wb5")) {
        if uso.trim_start().starts_with("//") {
            continue;
        }
        if let Some(nombre) = indice_wb5(uso) {
            indices_wb5.push(nombre);
            continue;
        }
        let permitido = uso
            .starts_with("let sombra_wb5 = risk_engine::kelly::kelly_con_encogimiento(")
            || uso.starts_with("let f_sombra_wb5 = sombra_wb5.f_ajustada * koopman_dampener;")
            || uso == "self.ultima_wb5[coin_id] = Some((sym_gen, n_wb5, f_sombra_wb5));"
            || uso.starts_with("(\"sombra_wb5_")
            || uso.starts_with("sombra_wb5.")
            || uso.starts_with("f_sombra_wb5,");
        assert!(permitido, "uso de la sombra WB-5 no permitido: `{uso}`");
    }
    indices_wb5.sort_unstable();
    assert_eq!(
        indices_wb5.as_slice(),
        INDICES_WB5.as_slice(),
        "la tabla de índices WB-5 debe tener exactamente las 5 claves esperadas"
    );
    for fuente in [NUCLEO, RIESGO] {
        let f = sin_espacios(fuente);
        assert!(
            !f.contains("get_for_coin_strict(coin_id,\"sombra_wb5"),
            "nadie lee sombra_wb5_*"
        );
        assert!(
            !f.contains("get_for_coin_or(coin_id,\"sombra_wb5"),
            "nadie lee sombra_wb5_*"
        );
    }
}

#[test]
fn wb5_una_sola_lectura_al_abrir_y_solo_la_medida_al_cerrar() {
    let nucleo = sin_espacios(NUCLEO);
    let riesgo = sin_espacios(RIESGO);
    let estado = sin_espacios(include_str!("../src/estado_aprendido.rs"));
    assert_eq!(
        nucleo.matches("ultima_wb5").count(),
        4,
        "campo, inicio, escritura y lectura"
    );
    assert!(nucleo.contains("ultima_wb5:vec![None;n_coins],"));
    assert!(nucleo.contains("self.ultima_wb5[coin_id]=Some((sym_gen,n_wb5,f_sombra_wb5));"));
    let apertura = nucleo.find("if!target_pos.open_with_tau_and_fee(").unwrap();
    let toma = nucleo
        .find("self.risk_engine.tomar_medida_validada(coin_id)")
        .unwrap();
    let lectura = nucleo
        .find(concat!(
            "medida:medida.con_kelly_encogido(self.ultima_wb5[coin_id],sym_gen,",
            "coin.metrics.trade_count.load(Ordering::Relaxed),",
            "nominal_size.min(qty*real_entry_price),capital_de_la_decision.unwrap_or(f64::NAN),)"
        ))
        .unwrap();
    assert!(apertura < toma && toma < lectura);
    assert_eq!(estado.matches("ultima_wb5").count(), 2);
    assert_eq!(estado.matches("self.ultima_wb5.fill(None);").count(), 2);
    assert!(nucleo.contains(
        "risk_engine::RiskEngine::registrar_sombra_kelly(&self.arena,&m.medida,realized_ret,)"
    ));
    assert_eq!(
        riesgo.matches(".f_encogida").count(),
        2,
        "asignación y lectura"
    );
    assert_eq!(riesgo.matches("m.f_encogida").count(), 1);
    assert!(riesgo.contains("letencogida=m.f_encogida.map("));
    assert!(riesgo.contains("then_some((f.min(tope),f.min(self.tope_wb5)))"));
    assert_eq!(riesgo.matches("m.f_wb5").count(), 1);
    assert!(riesgo.contains("self.f_wb5=fracciones.map_or(0.0,|(_,wb5)|wb5);"));
    assert!(riesgo.contains("for(clave_logw,clave_ruina,f)inreglas.into_iter().chain(encogida)"));
    assert!(
        !riesgo.contains("sombra_wb5"),
        "sin releer la publicación al cierre"
    );
}

/// LH-04 (la ruta viva del tamaño) y la ruta nueva comparten la cota de
/// Wilson: una sola implementación (`evidence::wilson_lcb`).
#[test]
fn wb5_lh04_usa_la_cota_de_wilson_unica() {
    let riesgo = sin_espacios(RIESGO);
    assert!(riesgo.contains("letp_lcb=crate::evidence::wilson_lcb(lh04_wr,n,z_lcb_lh04);"));
    assert!(
        !riesgo.contains("letcentro="),
        "sin una segunda copia de Wilson en LH-04"
    );
}
