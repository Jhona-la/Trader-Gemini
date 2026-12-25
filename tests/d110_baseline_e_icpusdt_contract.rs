//! D110-ICP: identidad baseline en `ambito_arranque.json` sin
//! `GenomeEnvelope` en `demo-testnet` y exclusion en Testnet de simbolos no
//! listados (`ICPUSDT`) o con ultima vela de warmup abierta hace > 10 minutos.
//!
//! Verifica por anclas de fuente y orden causal sobre `src/bin/god_engine.rs`
//! y `crates/god-engine-core/src/bootloader.rs` (ademas de exigir la
//! presencia de las pruebas unitarias ejecutables dentro de ambos archivos).
//! Protege anclas seleccionadas; la semantica se valida con las pruebas unitarias.

const HOST: &str = include_str!("../src/bin/god_engine.rs");
const BOOTLOADER: &str = include_str!("../crates/god-engine-core/src/bootloader.rs");

fn produccion(src: &str) -> String {
    let norm = src.replace("\r\n", "\n");
    let mut out = Vec::new();
    let mut esperando_bloque_test = false;
    let mut saltando_bloque_test = false;
    let mut llaves: i32 = 0;

    for linea in norm.lines() {
        let trimmed = linea.trim_start();
        if saltando_bloque_test {
            for ch in linea.chars() {
                if ch == '{' {
                    llaves += 1;
                } else if ch == '}' {
                    llaves -= 1;
                }
            }
            if llaves <= 0 {
                saltando_bloque_test = false;
                llaves = 0;
            }
            continue;
        }
        if esperando_bloque_test {
            if trimmed.contains('{') {
                for ch in linea.chars() {
                    if ch == '{' {
                        llaves += 1;
                    } else if ch == '}' {
                        llaves -= 1;
                    }
                }
                esperando_bloque_test = false;
                if llaves > 0 {
                    saltando_bloque_test = true;
                }
                continue;
            }
            if trimmed.ends_with(';') {
                esperando_bloque_test = false;
            }
            continue;
        }
        if trimmed.starts_with("#[cfg(test)]") {
            esperando_bloque_test = true;
            continue;
        }
        if trimmed.starts_with("//") {
            continue;
        }
        out.push(linea);
    }
    out.join("\n")
}

fn tramo<'a>(texto: &'a str, desde: &str, hasta: &str) -> &'a str {
    let ini = texto
        .find(desde)
        .unwrap_or_else(|| panic!("ancla ausente: {desde}"));
    let fin = ini
        + texto[ini..]
            .find(hasta)
            .unwrap_or_else(|| panic!("ancla ausente tras «{desde}»: {hasta}"));
    &texto[ini..fin]
}

#[test]
fn d110_baseline_resuelve_estrategia_sin_envelope_y_mantiene_fail_closed() {
    let norm = HOST.replace("\r\n", "\n");
    let prod = produccion(HOST);

    let fn_est = tramo(&prod, "fn resolver_estrategia_ambito(", "\n}");
    assert!(fn_est.contains("if !es_demo_testnet {\n        return None;"));
    assert!(fn_est.contains("estrategia_genoma.or_else("));
    assert!(fn_est.contains("serde_json::to_vec(genoma_baseline)"));
    assert!(fn_est.contains("\"baseline-{}\""));
    assert!(fn_est.contains("sha256_de_bytes("));

    let fn_val = tramo(&prod, "fn validar_campos_ambito_arranque(", "\n}");
    for brazo in [
        "(false, _, _, _) => Ok(None)",
        "(true, None, _, _) => Err(\"sin_estrategia\")",
        "(true, _, None, _) => Err(\"sin_sha_binario\")",
        "(true, _, _, None) => Err(\"sin_sha_config\")",
    ] {
        assert!(fn_val.contains(brazo), "falta brazo fail-closed: {brazo}");
    }

    let bloque_d110 = tramo(
        &prod,
        "let es_demo_testnet_arranque = contexto_arranque.es_demo_testnet();",
        "escribir_ambito_arranque(",
    );
    for ancla in [
        "generacion_del_genoma.map(|g| g.to_string())",
        "resolver_estrategia_ambito(",
        "sha256_del_ejecutable()",
        "serde_json::to_vec(&config)\n                    .ok()\n                    .map(|b| sha256_de_bytes(&b))",
        "validar_campos_ambito_arranque(",
        "Err(\"sin_estrategia\") =>",
        "Err(\"sin_sha_binario\") =>",
        "Err(_) =>",
        "if estrategia_es_baseline",
        "[D110]",
    ] {
        assert!(
            bloque_d110.contains(ancla),
            "falta ancla en bloque D110: {ancla}"
        );
    }

    let log_base = tramo(
        bloque_d110,
        "if estrategia_es_baseline",
        "let clave_publica",
    );
    assert!(log_base.contains("baseline"));
    for prohibida in [
        "sin GenomeEnvelope",
        "ambito de arranque NO escrito",
        "fail-closed",
    ] {
        assert!(
            !log_base.contains(prohibida),
            "el log positivo baseline no debe disparar alerta ({prohibida})"
        );
    }

    assert!(
        norm.contains("fn d110_baseline_identidad_honesta_y_fail_closed_por_campos()"),
        "faltan pruebas unitarias en god_engine.rs"
    );
}

#[test]
fn testnet_excluye_no_listados_y_velas_viejas_en_bootloader_y_host() {
    let boot_norm = BOOTLOADER.replace("\r\n", "\n");
    let boot_prod = produccion(BOOTLOADER);

    assert!(
        boot_prod.contains("pub const MAX_EDAD_ULTIMA_VELA_WARMUP_MS: u64 = 10 * 60 * 1_000;"),
        "falta constante canonica de 10 minutos"
    );
    assert!(
        boot_prod.contains("\"ICPUSDT\""),
        "ROSTER canonico debe conservar ICPUSDT para mainnet y copulas"
    );
    for ancla in [
        "pub fn warmup_exchange_info_url(usa_testnet: bool) -> String",
        "pub fn parse_warmup_kline_con_apertura(",
        "pub fn ultima_vela_abrio_en_ventana(",
        "pub fn simbolos_trading_de_exchange_info(",
        "pub fn codigo_error_binance(",
        "pub fn evaluar_klines_warmup_json(",
        "pub fn filtrar_roster_operativo_testnet(",
        "ResultadoWarmupSimbolo::ExcluirTestnet",
        "ResultadoWarmupSimbolo::Conservar",
    ] {
        assert!(boot_prod.contains(ancla), "falta en bootloader: {ancla}");
    }

    let eval_fn = tramo(
        &boot_prod,
        "pub fn evaluar_klines_warmup_json(",
        "pub fn filtrar_roster_operativo_testnet(",
    );
    assert!(eval_fn.contains("usa_testnet && !ultima_vela_abrio_en_ventana("));
    assert!(eval_fn.contains("usa_testnet && codigo_error_binance(json) == Some(-1121)"));

    let filtro = tramo(
        &boot_prod,
        "pub fn filtrar_roster_operativo_testnet(",
        "\n}",
    );
    assert!(filtro.contains("if historical_klines.contains_key(sym) {"));
    let ventana = tramo(&boot_prod, "pub fn ultima_vela_abrio_en_ventana(", "\n}");
    let edad = "ahora_ms.saturating_sub(open_ms) <= MAX_EDAD_ULTIMA_VELA_WARMUP_MS";
    assert!(ventana.contains(edad));

    let warmup_fn = tramo(
        &boot_prod,
        "pub async fn execute_phase_3_warmup(",
        "pub async fn execute_phase_4_training(",
    );
    assert!(warmup_fn.contains("warmup_exchange_info_url(usa_testnet)"));
    assert!(warmup_fn.contains("!trading.contains(&symbol.to_ascii_uppercase())"));
    assert!(warmup_fn.contains("[WARMUP][TESTNET]"));
    assert!(warmup_fn.contains("evaluar_klines_warmup_json(usa_testnet, &json, ahora_ms)"));
    assert!(
        !tramo(
            warmup_fn,
            "ResultadoWarmupSimbolo::ExcluirTestnet(",
            "Err(e) =>"
        )
        .contains("map.insert("),
        "simbolo excluido en Testnet no debe insertarse en historical_klines"
    );
    assert!(
        tramo(warmup_fn, "Err(e) =>", "tokio::time::sleep")
            .contains("map.insert(symbol.clone(), Vec::new());"),
        "fallo transitorio HTTP/JSON debe conservar entrada vacia (fail-closed)"
    );

    for test_boot in [
        "fn d110_icp_parse_warmup_kline_con_apertura_extrae_tiempo_y_ohlcv()",
        "fn d110_icp_ultima_vela_abrio_en_ventana_frontera_10_min()",
        "fn d110_icp_exchange_info_filtra_solo_trading_y_rechaza_error()",
        "fn d110_icp_evaluar_klines_testnet_excluye_1121_y_vela_vieja()",
        "fn d110_icp_filtrar_roster_no_baja_klines_de_los_demas()",
    ] {
        assert!(
            boot_norm.contains(test_boot),
            "falta prueba unitaria en bootloader.rs: {test_boot}"
        );
    }

    let host_prod = produccion(HOST);
    assert_eq!(
        host_prod
            .matches("quantum_arena::symbols::update_dynamic_universe(")
            .count(),
        1,
        "DYNAMIC_UNIVERSE debe publicarse una sola vez tras depurar Testnet"
    );
    assert_eq!(
        host_prod
            .matches("data_ingest::rutas_feed::urls_feed(")
            .count(),
        1,
        "URLs del feed deben construirse una sola vez tras depurar Testnet"
    );

    let flujo_main = tramo(
        &host_prod,
        "async fn main()",
        "let unified_handle = std::thread::Builder::new()",
    );
    let pasos = [
        "execute_phase_1_and_2(",
        "SystemDiagnostics::execute_phase_3_warmup(",
        "filtrar_roster_operativo_testnet(",
        "[BOOT][TESTNET]",
        "if symbols.is_empty()",
        "std::process::exit(1);",
        "quantum_arena::symbols::update_dynamic_universe(symbols.clone());",
        "data_ingest::rutas_feed::urls_feed(&initial_ws_host, &symbols)",
        "execute_phase_4_training(",
        "let klines_por_simbolo: u32 =",
        "let roster_symbols = symbols.clone();",
        "let symbols_clone = symbols.clone();",
        "roster: quantum_arena::symbols::get_active_universe(),",
    ];
    let mut prev = 0usize;
    for paso in pasos {
        let rel = flujo_main[prev..]
            .find(paso)
            .unwrap_or_else(|| panic!("falta paso causal en host tras byte {prev}: {paso}"));
        prev += rel + paso.len();
    }
}
