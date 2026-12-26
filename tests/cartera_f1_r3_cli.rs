use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use execution_engine::colateral_index::{CatalogoColateral, OrigenPrecio, PrecioColateral};
use execution_engine::puente_cuenta::{
    FilaPosicionCartera, FilaSaldoActivo, LecturaCartera, PuenteCuenta,
};

#[path = "../src/bin/cartera_f1_control/mod.rs"]
mod productor;
#[allow(clippy::duplicate_mod)]
#[path = "../src/bin/cartera_f1_control/pulso.rs"]
mod productor_r4;

const BASE: &str = "0d1c5e97dbdfc924792f90ab9b398415519b869d";
const ARBOL: &str = match option_env!("CARTERA_F1_ARBOL_FIXTURE") {
    Some(arbol) => arbol,
    None => "073d2b22aff7a069627a94c8a2a225ce3a6807cc", // Identidad sintética de r6.
};
const ARBOL_MULTIPASO_SIN_VERSION: &str = "b1ee639fbf15e301c26c8c57bff1274de79ab438";
const ARBOL_FIN_CORTO: &str = "082de455332c703e33233905a32d9412c3e5e4eb";
const CORRIDA: &str = "00000000000000000000000000000001";
const N: u64 = 100; // diseno_cartera.txt:361
const PERIODO: u64 = Duration::from_secs(60).as_nanos() as u64;
const MAX_REAPERTURA: u64 = execution_engine::resincronizar_cuenta::Pausa::MAXIMA.as_nanos() as u64;
const MANIFIESTO: &str = include_str!("../src/bin/evaluar_cartera_f1/capital_unico.tsv");

fn registro(tipo: &str, resto: &str) -> String {
    format!("[CARTERA] f1 {tipo} corrida={CORRIDA} {resto}\n")
}

fn fin_multipaso(n: u64, eventos: u64) -> String {
    registro(
        "fin",
        &format!(
            "seq={n} ev={eventos} mono={} descartes=0 fotos={n} lotes=0 causa=drenada",
            n * PERIODO
        ),
    )
}

fn corrida(n: u64, recup: u64) -> String {
    let mut s = registro(
        "inicio",
        &format!("formato_fin=multipaso mono=0 base={BASE} arbol={ARBOL}"),
    );
    for (ev, mono, tipo, dato) in [
        (
            1,
            1,
            "pos",
            "era=3 socket=7 sesion=1 simbolo=BTCUSDT lado=BOTH accion=abre",
        ),
        (
            2,
            2,
            "pos",
            "era=3 socket=7 sesion=1 simbolo=BTCUSDT lado=BOTH accion=cierra",
        ),
        (3, 3, "enlace", "id=3 tipo=privado fase=corte v=3.1.8"),
        (4, 4, "enlace", "id=3 tipo=privado fase=reabre v=3.1.9"),
        (
            5,
            4 + recup,
            "enlace",
            "id=3 tipo=privado fase=completa v=3.1.9",
        ),
        (6, PERIODO, "base", "seq=1 era=3 sesion=1 eq=100"),
    ] {
        s.push_str(&registro(tipo, &format!("ev={ev} mono={mono} {dato}")));
    }
    for seq in 1..=n {
        let llave = format!("seq={seq} rev={seq}");
        for (tipo, campos) in [
            (
                "pulso",
                format!("seq={seq} mono={} estado=COMPLETA", seq * PERIODO),
            ),
            ("cuenta", format!("{llave} era=3 socket=9 sesion=1 eq=100")),
            ("par", format!("{llave} ws=100 rest=100 tol=0")),
            ("srv", format!("{llave} rest=100 m=100 tol=3 buf=1")),
            (
                "cierre",
                format!("{llave} origen=6 pasos=0 cobertura=completa"),
            ),
            ("residuo", format!("{llave} tol=0 r=0 pub=0")),
            ("libro", format!("{llave} trading=0 reval=0 flujo=0")),
        ] {
            s.push_str(&registro(tipo, &campos));
        }
    }
    s.push_str(&fin_multipaso(n, 6));
    // El reloj UTC empata en todas las filas. La corrida usa su reloj propio.
    s.lines()
        .map(|linea| format!("[ts=42] {linea}\n"))
        .collect()
}

fn acta() -> String {
    let contratos: String = MANIFIESTO
        .lines()
        .map(|l| format!("contrato {l} PASA\n"))
        .collect();
    format!("arbol {BASE} {ARBOL}\ninduccion {CORRIDA} 3 privado\n{contratos}")
}

struct Archivos(PathBuf);

impl Archivos {
    fn crear() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let ahora = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cartera-f1-r3-{}-{ahora}-{seq}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn evaluar(&self, log: &[u8], acta: &str, arbol: &str) -> Output {
        let ruta_log = self.0.join("captura.log");
        let ruta_acta = self.0.join("acta.tsv");
        fs::write(&ruta_log, log).unwrap();
        fs::write(&ruta_acta, acta).unwrap();
        Command::new(env!("CARGO_BIN_EXE_evaluar_cartera_f1"))
            .arg(ruta_log)
            .arg("--evidencia")
            .arg(ruta_acta)
            .arg("--arbol-probado")
            .arg(arbol)
            .output()
            .unwrap()
    }
}

impl Drop for Archivos {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("captura.log"));
        let _ = fs::remove_file(self.0.join("acta.tsv"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn fila(output: &Output, criterio: &str, estado: &str) {
    let tsv = std::str::from_utf8(&output.stdout).unwrap();
    let prefijo = format!("{criterio}\t{estado}\t");
    assert!(
        tsv.lines().any(|l| l.starts_with(&prefijo)),
        "{prefijo} {tsv}"
    );
}

fn retenido(output: &Output, criterio: &str, estado: &str) {
    assert_eq!(output.status.code(), Some(1));
    fila(output, criterio, estado);
    assert!(String::from_utf8_lossy(&output.stderr).contains("promocion=RETENER_F1"));
}

fn acta_del_escritor(log: &str) -> String {
    let corrida = log
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .find_map(|campo| campo.strip_prefix("corrida="))
        .unwrap();
    let corte = log
        .lines()
        .find(|l| l.contains(" f1 enlace ") && l.contains("tipo=privado fase=corte"))
        .unwrap();
    let id = corte
        .split_whitespace()
        .find_map(|s| s.strip_prefix("id="))
        .unwrap();
    let mut evidencia = format!("arbol {BASE} {ARBOL}\ninduccion {corrida} {id} privado\n");
    for contrato in MANIFIESTO.lines() {
        evidencia.push_str(&format!("contrato {contrato} PASA\n"));
    }
    evidencia
}

/// Medido en Testnet el 23 dic 2026: con la cuenta quieta el stream no manda nada y f0076b14 no
/// leia la cuenta, asi que REST_WS y TOTAL_MARGIN_BALANCE salian N/D en todas las ventanas.
#[tokio::test]
async fn cuenta_quieta_se_compara_con_el_servidor_en_cada_ventana() {
    use productor::CasoQuietaF1::*;
    let archivos = Archivos::crear();
    let cuenta = |log: &str, tipo: &str, dato: &str| {
        let prefijo = format!(" f1 {tipo} ");
        log.lines()
            .filter(|l| l.contains(&prefijo) && l.contains(dato))
            .count() as u64
    };
    for (caso, servidor, paridad) in [
        (Comparada, "PASA", "PASA"),
        (SinLectura, "N/D", "N/D"),
        (EventoPerdido, "PASA", "N/D"),
        (CambioEnVuelo, "N/D", "N/D"),
        (OtraSesion, "N/D", "N/D"),
    ] {
        let log = productor::muestra_quieta_f1(ARBOL, 2 * N, caso).await;
        let salida = archivos.evaluar(log.as_bytes(), &acta_del_escritor(&log), ARBOL);
        fila(&salida, "TOTAL_MARGIN_BALANCE", servidor);
        fila(&salida, "REST_WS", paridad);
        let (srv, par) = (cuenta(&log, "srv", " m="), cuenta(&log, "par", " ws="));
        match caso {
            // La primera ventana cae en el corte del arranque.
            Comparada => assert_eq!((srv, par), (2 * N - 1, 2 * N - 1), "{log}"),
            EventoPerdido => {
                assert_eq!((srv, par), (2 * N - 1, 0), "{log}");
                assert_eq!(cuenta(&log, "par", "causa=revision_distinta"), 2 * N - 1);
            }
            _ => assert_eq!((srv, par), (0, 0), "{log}"),
        }
    }
    // La lectura que instala la base sirve para el servidor, pero no se compara consigo misma.
    let log = productor::muestra_quieta_f1(ARBOL, 1, SoloBase).await;
    assert_eq!(cuenta(&log, "srv", " m="), 1, "{log}");
    assert_eq!(cuenta(&log, "par", "causa=revision_distinta"), 1, "{log}");
}

/// El host lee la cuenta antes de emitir cada pulso, en la misma vuelta del bucle.
#[test]
fn el_host_lee_la_cuenta_antes_de_cada_pulso() {
    let host = include_str!("../src/bin/god_engine.rs");
    let desde = host
        .find("resincronizar_cuenta::comparar_rest_f1(")
        .unwrap();
    let hasta = desde + host[desde..].find("canal.pulso_en(").unwrap();
    assert!(!host[desde..hasta].contains("loop {"));
    let guarda = host[..desde]
        .rfind("if control_pulso_f1.is_some()")
        .unwrap();
    assert_eq!(host[guarda..desde].matches("if ").count(), 2);
}

/// La última consulta de ingresos va con las posiciones ya cerradas y antes de sellar la corrida.
#[test]
fn el_apagado_consulta_los_ingresos_despues_de_aplanar() {
    let host = include_str!("../src/bin/god_engine.rs");
    let lugar = |texto| {
        assert_eq!(host.matches(texto).count(), 1, "{texto}");
        host.find(texto).unwrap()
    };
    let aplanar = lugar("oms_session.aplanar_y_confirmar_apagado(");
    let consulta = lugar("canal.ingresos_al_apagar(");
    assert!(aplanar < consulta && consulta < lugar("canal.finalizar()"));
}

#[tokio::test]
async fn cierre_f1_del_puente_hasta_el_cli() {
    use productor::CasoCierreF1::*;
    let archivos = Archivos::crear();
    for caso in [
        Nominal,
        Duplicado,
        FxTardio,
        SinIngresos,
        ConsultaFallida,
        Relevo,
        Cola,
        SinConsultaFinal,
        ConsultaFinal,
    ] {
        let log = productor::muestra_cierre_f1(ARBOL, N, caso).await;
        let acta = acta_del_escritor(&log);
        let salida = archivos.evaluar(log.as_bytes(), &acta, ARBOL);
        let fin = log.lines().last().unwrap();
        assert!(fin.contains(" f1 fin "), "{fin}");
        assert!(!log.contains(" f1 invalida "), "{log}");
        assert!(
            fin.contains(&format!("fotos={}", N - 1 + u64::from(caso == Relevo))),
            "{fin}"
        );
        match caso {
            Nominal | Duplicado | FxTardio => {
                fila(&salida, "CIERRE_CONTABLE", "PASA");
                assert!(log.lines().any(|l| l.contains(" f1 libro ")
                    && l.contains(&format!("seq={N} "))
                    && l.contains("trading=5.0000000000000000e0 reval=0.0000000000000000e0 flujo=2.0000000000000000e1")));
                let incompleta = if caso == FxTardio { "NO PASA" } else { "PASA" };
                fila(&salida, "INCOMPLETA", incompleta);
                let tsv = std::str::from_utf8(&salida.stdout).unwrap();
                let cifra = if caso == FxTardio {
                    assert!(log.lines().any(|l| l.contains(" f1 pulso ")
                        && l.contains("seq=1 ")
                        && l.contains("causa=otra")));
                    format!("incompletas=1 evaluables={N} excluidas=0 confirmadas=1")
                } else {
                    format!(
                        "incompletas=0 evaluables={} excluidas=1 confirmadas=0",
                        N - 1
                    )
                };
                assert!(tsv.contains(&cifra), "{tsv}");
                fila(&salida, "CONTRATOS_F1", "PASA");
                if caso == Duplicado {
                    assert!(log.contains("causa=observado duplicados=1"));
                    assert!(fin.contains("lotes=2"));
                }
                let corrida = log
                    .lines()
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .find_map(|s| s.strip_prefix("corrida="))
                    .unwrap();
                let huerfana = format!("{acta}induccion {corrida} {} privado\n", u64::MAX);
                let observado = archivos.evaluar(log.as_bytes(), &huerfana, ARBOL);
                fila(&observado, "CONTRATOS_F1", "N/D");
                retenido(
                    &observado,
                    "INCOMPLETA",
                    if caso == FxTardio { "NO PASA" } else { "N/D" },
                );
                if caso == Nominal {
                    let (cuerpo, fin) = log.strip_suffix('\n').unwrap().rsplit_once('\n').unwrap();
                    assert!(cuerpo
                        .lines()
                        .next()
                        .unwrap()
                        .contains(" formato_fin=multipaso "));
                    let (prefijo, conteos) = fin.split_once(" descartes=0 ").unwrap();
                    let prefijo = format!("{cuerpo}\n{prefijo} descartes=0");
                    assert!(log.starts_with(prefijo.as_str()));
                    let (fotos, resto) = conteos
                        .strip_prefix("fotos=")
                        .unwrap()
                        .split_once(' ')
                        .unwrap();
                    let (lotes, causa) = resto
                        .strip_prefix("lotes=")
                        .unwrap()
                        .split_once(' ')
                        .unwrap();
                    let fotos = fotos.parse::<u64>().unwrap();
                    let lotes = lotes.parse::<u64>().unwrap();
                    for captura in [
                        prefijo.clone(),
                        format!("{prefijo}\n"),
                        format!("{prefijo} {conteos}"),
                        format!("{prefijo} lotes={lotes} {causa}\n"),
                        format!("{prefijo} fotos={fotos} {causa}\n"),
                        format!("{prefijo} fotos={fotos} lotes={lotes}\n"),
                        format!("{prefijo} fotos={} lotes={lotes} {causa}\n", fotos + 1),
                        format!("{prefijo} fotos={fotos} lotes={} {causa}\n", lotes + 1),
                    ] {
                        let truncada = archivos.evaluar(captura.as_bytes(), &acta, ARBOL);
                        retenido(&truncada, "CIERRE_CONTABLE", "N/D");
                    }
                    let truncada = archivos.evaluar(cuerpo.as_bytes(), &acta, ARBOL);
                    retenido(&truncada, "CIERRE_CONTABLE", "N/D");
                    let sin_foto = log
                        .lines()
                        .filter(|l| {
                            !(l.contains(" f1 cierre ") && l.contains(&format!(" seq={N} ")))
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let truncada = archivos.evaluar(sin_foto.as_bytes(), &acta, ARBOL);
                    retenido(&truncada, "CIERRE_CONTABLE", "N/D");
                    cotejar_oid_r6(&archivos, &log, &acta);
                }
            }
            ConsultaFinal => {
                fila(&salida, "CIERRE_CONTABLE", "PASA");
                assert!(fin.contains("lotes=2"), "{fin}");
            }
            SinIngresos | ConsultaFallida | Relevo | Cola | SinConsultaFinal => {
                retenido(&salida, "CIERRE_CONTABLE", "N/D");
                match caso {
                    SinIngresos => assert!(
                        log.contains("cobertura=pendiente causa=sin_ingresos")
                            && fin.contains("lotes=0")
                    ),
                    ConsultaFallida => assert!(
                        log.contains("causa=consulta_fallida")
                            && log.contains("cobertura=pendiente causa=sin_ingresos")
                    ),
                    Relevo => {
                        assert!(log.contains("sesion=1 causa=relevo"));
                        assert!(log.contains("sesion=1 causa=observado"));
                        assert!(log.lines().any(|l| l.contains(" f1 cierre ")
                            && l.contains(&format!("seq={} ", N + 1))
                            && l.ends_with("causa=sin_ingresos")));
                    }
                    SinConsultaFinal => assert_eq!(
                        log.matches("cobertura=pendiente causa=tramo_sin_evidencia")
                            .count(),
                        1,
                        "sólo el pulso posterior a la última consulta"
                    ),
                    Cola => assert!(
                        log.contains("drop ")
                            && fin.contains("descartes=1")
                            && log.contains("causa=cola_incompleta")
                    ),
                    _ => unreachable!(),
                }
            }
        }
    }
}

fn quitar(s: &str, tipo: &str, campos: &str) -> String {
    s.replace(&format!("[ts=42] {}", registro(tipo, campos)), "")
}

#[test]
fn cli_seis_pasa_y_aconf_externa() {
    let archivos = Archivos::crear();
    let salida = archivos.evaluar(corrida(N, MAX_REAPERTURA).as_bytes(), &acta(), ARBOL);
    assert_eq!(salida.status.code(), Some(0), "{salida:?}");
    fila(&salida, "CIERRE_CONTABLE", "PASA");
    fila(&salida, "A_CONF", "N/D");
    let tsv = String::from_utf8_lossy(&salida.stdout);
    assert_eq!(tsv.lines().filter(|l| l.contains("\tPASA\t")).count(), 6);
    assert!(String::from_utf8_lossy(&salida.stderr).contains("promocion=PENDIENTE_A_CONF"));
}

/// El último pulso puede salir con el apagado ya pedido, y entonces la cartera no está completa porque el bot ha dejado
/// de leer precios. Pasó en la F1 del 25 de diciembre de 2026, 5,5 segundos después del candado.
#[test]
fn el_pulso_que_sale_apagando_no_cuenta_y_ningun_otro_se_libra() {
    // El apagado se pide en P, el último precio del índice es de un poco antes y el pulso sale en T.
    const P: u64 = 95_000;
    const T: u64 = 100_042;
    const ANTES: &str = "ts=42 fuente=WS era=3 socket=9 marca_idx_ms=42 otros_usdt=7";
    let candado = |ts: u64| format!("[ts={ts}] [LOCK] apagado solicitado.\n");
    let bucle =
        |ts: u64| format!("[ts={ts}] ✅ [UNIFIED CORE] Unified Event Loop safely terminated.\n");
    let archivos = Archivos::crear();
    let n = N + 1;
    // La ventana `mala` está incompleta, y las líneas de la `parada` salen justo antes del pulso `apaga`. `vista` es lo
    // que dice la cartera del bot en el último pulso; en el anterior, los demás activos de la cuenta valían 7.
    let cartera = |vista: &str| {
        format!("[ts=42] DEMO_TEL event=CARTERA_UPDATE {vista} equity_cartera=1 saldo_cartera=N/D wallet_usdt=1 total_upnl=0 pnl_trading_acum=0 reval_colateral_acum=0 flujo_externo_acum=0 estado_cartera=INCOMPLETA marca_ms=1 div_srv_pct=0\n")
    };
    let registro_con = |mala: u64, apaga: Option<u64>, delante: &str, parada: &str, vista: &str| {
        let mut log = delante.to_owned();
        for linea in corrida(n, MAX_REAPERTURA).lines() {
            let es = |tipo: &str, seq: u64| {
                let inicio = format!("[ts=42] [CARTERA] f1 {tipo} corrida={CORRIDA} seq={seq} ");
                linea.starts_with(&inicio)
            };
            if apaga.is_some_and(|seq| es("pulso", seq)) {
                log.push_str(parada);
            }
            if es("pulso", n - 1) {
                log.push_str(&cartera(ANTES));
            }
            if es("pulso", n) && !vista.is_empty() {
                log.push_str(&cartera(vista));
            }
            if ["cierre", "residuo", "libro"].iter().any(|t| es(t, mala)) {
                continue;
            }
            let mut linea = linea.replace(&format!("fotos={n}"), &format!("fotos={}", n - 1));
            if es("pulso", mala) {
                linea = linea.replace("COMPLETA", "INCOMPLETA causa=otra");
            } else if es("par", mala) || es("srv", mala) {
                let llave = format!("rev={mala} ");
                let corte = linea.find(&llave).unwrap() + llave.len();
                linea.replace_range(corte.., "causa=incompleta");
            }
            log.push_str(&linea);
            log.push('\n');
        }
        log.replace("[ts=42]", &format!("[ts={T}]"))
    };
    let parada = candado(P) + &bucle(P);
    let vista =
        |indice: u64| format!("ts={T} fuente=WS era=3 socket=9 marca_idx_ms={indice} otros_usdt=0");
    let buena = vista(P - 200);
    let dictamen = |log: &str| archivos.evaluar(log.as_bytes(), &acta(), ARBOL);
    let retiene = |log: &str, caso: &str| {
        let salida = dictamen(log);
        assert_eq!(salida.status.code(), Some(1), "{caso}: {salida:?}");
        fila(&salida, "INCOMPLETA", "N/D");
    };
    let bueno = registro_con(n, Some(n), "", &parada, &buena);
    let salida = dictamen(&bueno);
    assert_eq!(salida.status.code(), Some(0), "{salida:?}");
    let tsv = String::from_utf8_lossy(&salida.stdout);
    assert!(
        tsv.contains("incompletas=0 evaluables=100 excluidas=1"),
        "{tsv}"
    );
    for (mala, apaga, delante, caso) in [
        (n, None, "", "nadie pidió el apagado"),
        (n, None, &*parada, "el apagado es de antes de la corrida"),
        (n - 1, Some(n), "", "se incompletó antes del candado"),
        (n, Some(n - 1), "", "el apagado duró más de un minuto"),
        (n - 1, Some(n - 1), "", "no es el último pulso"),
    ] {
        retiene(&registro_con(mala, apaga, delante, &parada, &buena), caso);
    }
    // De las cuatro revisiones del 25 de diciembre: el orden de las líneas no basta
    for (parada, caso) in [
        (candado(T + 1) + &bucle(T + 1), "se pidió después del pulso"),
        (
            candado(P) + &candado(T) + &bucle(P),
            "el candado sale dos veces",
        ),
        (
            candado(P) + &candado(P - 1) + &bucle(P),
            "y el reloj va hacia atrás",
        ),
        (candado(P), "no se sabe cuándo dejó de leer precios"),
        (
            candado(P + 1) + &bucle(P),
            "dejó de leerlos antes de pedirlo",
        ),
        // Los cinco segundos los cuenta el bot desde que recibe el precio, y pudo recibir uno hasta ese momento
        (
            candado(T - 5_000) + &bucle(T - 5_000),
            "el índice podía estar vivo para el bot",
        ),
    ] {
        retiene(&registro_con(n, Some(n), "", &parada, &buena), caso);
    }
    for (vista, caso) in [
        (vista(P - 5_001), "el índice ya estaba callado al pedirlo"),
        (vista(T - 5_000), "el índice estaba vivo en el pulso"),
        (
            buena.replace("socket=9", "socket=10"),
            "la cuenta cambió de socket",
        ),
        (buena.replace("era=3", "era=4"), "la cuenta cambió de era"),
        (buena.replace("94800", "N/D"), "no hay precio del índice"),
        (buena.replace("WS", "REST"), "la línea no es la del pulso"),
        (
            buena.replace("ts=100042", "ts=99941"),
            "la línea es de antes",
        ),
        (
            buena.replace("otros_usdt=0", "otros_usdt=7.1"),
            "el bot sí tenía precios",
        ),
        (
            buena.replace("otros_usdt=0", "otros_usdt=N/D"),
            "no hubo observación",
        ),
        (String::new(), "no hay línea de la cartera"),
    ] {
        assert_ne!(vista, buena, "{caso}");
        retiene(&registro_con(n, Some(n), "", &parada, &vista), caso);
    }
    let cuenta = format!("seq={n} rev={n} era=3 socket=");
    for (de, a, caso) in [
        (
            "causa=otra".into(),
            "causa=red".into(),
            "no le faltaba el índice",
        ),
        (
            format!("{cuenta}9"),
            format!("{cuenta}10"),
            "otro socket en el último pulso",
        ),
        (
            "otros_usdt=7 ".into(),
            "otros_usdt=0 ".into(),
            "la cuenta sólo tiene USDT: no le puede faltar un precio",
        ),
    ] {
        assert_eq!(bueno.matches(&*de).count(), 1, "{de}");
        retiene(&bueno.replace(&*de, &a), caso);
    }
    // El bot lee la cuenta por REST en cuanto le falta algo. Desde el pulso anterior hasta el final, no libra a nadie
    let antes_de = |linea: &str, que: &str| {
        assert_eq!(bueno.matches(linea).count(), 1, "{linea}");
        bueno.replace(linea, &format!("{que}{linea}"))
    };
    let anterior = cartera(ANTES).replace("[ts=42]", &format!("[ts={T}]"));
    for que in [
        "🔄 [CARTERA] cartera resincronizada por REST: [CARTERA] 60 s",
        "[CARTERA] resinc sin aplicar (tarde)",
        "🔄 [CAPITAL] puente resincronizado por REST: saldo $1.0000 · equity $1.0000",
        "⚠️ [CAPITAL] resincronización REST sin aplicar (tarde); entradas vetadas",
        "DEMO_TEL event=CARTERA_UPDATE ts=94938 fuente=REST era=3 socket=9 marca_idx_ms=94800 otros_usdt=7",
    ] {
        let que = format!("[ts=94938] {que}\n");
        retiene(&antes_de(&candado(P), &que), &que);
        retiene(&antes_de(&bucle(P), &que), &que);
        retiene(&(bueno.clone() + &que), &que);
        let salida = dictamen(&antes_de(&anterior, &que));
        assert_eq!(salida.status.code(), Some(0), "{que}: {salida:?}");
    }
}

#[test]
fn f1_formato_fin_exige_procedencia() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let acta_candidata = acta();
    let (cuerpo, fin) = log.strip_suffix('\n').unwrap().rsplit_once('\n').unwrap();
    let corto = fin.split_once(" fotos=").unwrap().0;
    let sin_marca = cuerpo.replacen("formato_fin=multipaso ", "", 1);
    let desconocida = cuerpo.replacen("formato_fin=multipaso", "formato_fin=futuro", 1);
    let ambigua = cuerpo.replacen(
        "formato_fin=multipaso",
        "formato_fin=multipaso formato_fin",
        1,
    );
    let padre = sin_marca.replacen(ARBOL, ARBOL_MULTIPASO_SIN_VERSION, 1);
    let acta_padre = acta_candidata.replacen(ARBOL, ARBOL_MULTIPASO_SIN_VERSION, 1);
    let historica = sin_marca.replacen(ARBOL, ARBOL_FIN_CORTO, 1);
    let acta_historica = acta_candidata.replacen(ARBOL, ARBOL_FIN_CORTO, 1);
    let arbol_desconocido = sin_marca.replacen(ARBOL, BASE, 1);
    let acta_desconocida = acta_candidata.replacen(ARBOL, BASE, 1);
    for (inicio, evidencia, probado, estricto, corto_permitido) in [
        (cuerpo, acta_candidata.as_str(), ARBOL, true, false),
        (
            &padre,
            &acta_padre,
            ARBOL_MULTIPASO_SIN_VERSION,
            true,
            false,
        ),
        (&sin_marca, &acta_candidata, ARBOL, false, false),
        (&desconocida, &acta_candidata, ARBOL, false, false),
        (&ambigua, &acta_candidata, ARBOL, false, false),
        (&historica, &acta_historica, ARBOL_FIN_CORTO, false, true),
        (&historica, &acta_candidata, ARBOL_FIN_CORTO, false, false),
        (&historica, &acta_historica, ARBOL, false, false),
        (&arbol_desconocido, &acta_desconocida, BASE, false, false),
    ] {
        for (finalizacion, lf) in [(fin, "\n"), (fin, ""), (corto, "\n"), (corto, "")] {
            let captura = format!("{inicio}\n{finalizacion}{lf}");
            let salida = archivos.evaluar(captura.as_bytes(), evidencia, probado);
            if corto_permitido || (estricto && finalizacion == fin && !lf.is_empty()) {
                fila(&salida, "CIERRE_CONTABLE", "PASA");
            } else {
                retenido(&salida, "CIERRE_CONTABLE", "N/D");
            }
        }
    }
}

#[test]
fn f1_fin_invalido_no_oculta_residuo() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let acta = acta();
    let (cuerpo, fin) = log.strip_suffix('\n').unwrap().rsplit_once('\n').unwrap();
    let corto = fin.split_once(" fotos=").unwrap().0;
    let (hasta_mono, resto_mono) = corto.split_once(" mono=").unwrap();
    let eof_mono = format!("{hasta_mono} mono={}", &resto_mono[..1]);
    let corrupto = fin.replace("descartes=0", "descartes=roto");
    let reloj = fin.replace(&format!("mono={}", N * PERIODO), "mono=1");
    let secuencia = fin.replace(&format!("seq={N} "), "seq=1 ");
    let segundo_fin = format!("{eof_mono}\n{fin}");
    let rojo = cuerpo.replacen(
        "seq=2 rev=2 tol=0 r=0 pub=0",
        "seq=2 rev=2 tol=0 r=1 pub=0",
        1,
    );
    assert_ne!(rojo, cuerpo);
    for (finalizacion, lf, valido) in [
        (fin, "\n", true),
        (corto, "", false),
        (&eof_mono, "", false),
        (&corrupto, "\n", false),
        (&reloj, "\n", false),
        (&secuencia, "\n", false),
        (&segundo_fin, "\n", false),
    ] {
        let nominal = format!("{cuerpo}\n{finalizacion}{lf}");
        let salida = archivos.evaluar(nominal.as_bytes(), &acta, ARBOL);
        if valido {
            fila(&salida, "CIERRE_CONTABLE", "PASA");
        } else {
            retenido(&salida, "CIERRE_CONTABLE", "N/D");
        }
        let divergente = format!("{rojo}\n{finalizacion}{lf}");
        let salida = archivos.evaluar(divergente.as_bytes(), &acta, ARBOL);
        retenido(&salida, "CIERRE_CONTABLE", "NO PASA");
        fila(&salida, "CONTRATOS_F1", "PASA");
    }
}

#[test]
fn f1_acta_identidad_invalida_no_se_recupera() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let evidencia = acta();
    let (cuerpo, fin) = log.strip_suffix('\n').unwrap().rsplit_once('\n').unwrap();
    let corto = fin.split_once(" fotos=").unwrap().0;
    let historico =
        cuerpo
            .replacen("formato_fin=multipaso ", "", 1)
            .replacen(ARBOL, ARBOL_FIN_CORTO, 1);
    let captura_historica = format!("{historico}\n{corto}");
    let acta_historica = evidencia.replacen(ARBOL, ARBOL_FIN_CORTO, 1);

    for (captura, genuina, probado, historica) in [
        (log.as_str(), evidencia.as_str(), ARBOL, false),
        (&captura_historica, &acta_historica, ARBOL_FIN_CORTO, true),
    ] {
        let (cabecera, filas) = genuina.split_once('\n').unwrap();
        let base_ajena = format!("arbol {ARBOL_MULTIPASO_SIN_VERSION} {probado}");
        let arbol_ajeno = format!("arbol {BASE} {BASE}");
        let malformada = format!("arbol {BASE} roto");
        for invalida in [&base_ajena, &arbol_ajeno, &malformada] {
            for acta in [
                format!("{invalida}\n{filas}"),
                format!("{cabecera}\n{filas}{invalida}\n"),
                format!("{invalida}\n{filas}{cabecera}\n"),
            ] {
                let salida = archivos.evaluar(captura.as_bytes(), &acta, probado);
                retenido(&salida, "CIERRE_CONTABLE", "N/D");
                fila(&salida, "CONTRATOS_F1", "N/D");
            }
        }
        for acta in ["", filas] {
            let salida = archivos.evaluar(captura.as_bytes(), acta, probado);
            fila(
                &salida,
                "CIERRE_CONTABLE",
                if historica { "N/D" } else { "PASA" },
            );
            fila(&salida, "CONTRATOS_F1", "N/D");
        }
        let salida = archivos.evaluar(captura.as_bytes(), genuina, probado);
        fila(&salida, "CIERRE_CONTABLE", "PASA");
        fila(&salida, "CONTRATOS_F1", "PASA");
    }
}

#[test]
fn f1_primer_fin_ambiguo_no_presta_denominador() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let evidencia = acta();
    let (cuerpo, fin) = log.strip_suffix('\n').unwrap().rsplit_once('\n').unwrap();
    let corrida_ajena = "00000000000000000000000000000002";
    let ambiguo = format!("{fin} corrida={corrida_ajena}");
    let ajeno = fin.replacen(CORRIDA, corrida_ajena, 1);
    let (antes_mono, despues_mono) = fin.split_once(" mono=").unwrap();
    let mono_invalido = format!(
        "{antes_mono} mono=roto {}",
        despues_mono.split_once(' ').unwrap().1
    );
    let truncado = format!("{antes_mono} mono={}", &despues_mono[..1]);
    let sin_campos = "[ts=42] [CARTERA] f1 fin";
    let residuo = cuerpo.replacen(
        "seq=2 rev=2 tol=0 r=0 pub=0",
        "seq=2 rev=2 tol=0 r=1 pub=0",
        1,
    );
    let pulso = format!("seq=2 mono={} estado=COMPLETA", 2 * PERIODO);
    let tasa = cuerpo.replacen(
        &pulso,
        &pulso.replace("COMPLETA", "INCOMPLETA causa=otra"),
        1,
    );
    assert_ne!(residuo, cuerpo);
    assert_ne!(tasa, cuerpo);

    for (perfil, cierre, confirmadas) in [
        (cuerpo, "N/D", 0),
        (residuo.as_str(), "NO PASA", 0),
        (tasa.as_str(), "N/D", 1),
    ] {
        for primero in [ambiguo.as_str(), &mono_invalido, &truncado, sin_campos] {
            for cola in [String::new(), format!("\n{fin}\n")] {
                let captura = format!("{perfil}\n{primero}{cola}");
                let salida = archivos.evaluar(captura.as_bytes(), &evidencia, ARBOL);
                retenido(&salida, "CIERRE_CONTABLE", cierre);
                fila(&salida, "INCOMPLETA", "N/D");
                let tsv = std::str::from_utf8(&salida.stdout).unwrap();
                assert!(tsv.contains("declaradas=N/D"), "{tsv}");
                assert!(tsv.contains("evaluables=N/D"), "{tsv}");
                assert!(
                    tsv.contains(&format!("confirmadas={confirmadas} ")),
                    "{tsv}"
                );
            }
        }
    }

    // Un fin de otra corrida no ocupa el lugar del primer fin propio.
    let captura = format!("{tasa}\n{ajeno}\n{fin}\n");
    let salida = archivos.evaluar(captura.as_bytes(), &evidencia, ARBOL);
    retenido(&salida, "INCOMPLETA", "NO PASA");
    let tsv = std::str::from_utf8(&salida.stdout).unwrap();
    assert!(tsv.contains(&format!("declaradas={N} ")), "{tsv}");
    assert!(tsv.contains(&format!("evaluables={N} ")), "{tsv}");
}

#[test]
fn cli_retiene_f1_con_cualquier_nd_obligatorio() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let acta = acta();
    let nd_servidor = log
        .replace(
            "seq=1 rev=1 rest=100 m=100 tol=3 buf=1",
            "seq=1 rev=1 causa=sin_cota",
        )
        .replace(
            "seq=2 rev=2 rest=100 m=100 tol=3 buf=1",
            "seq=2 rev=2 causa=sin_cota",
        );
    let acta_parcial = acta
        .lines()
        .take(acta.lines().count() - 1)
        .collect::<Vec<_>>()
        .join("\n");
    for (criterio, log, acta) in [
        (
            "VENTANAS_60S",
            log.clone(),
            acta.replace(&format!("induccion {CORRIDA} 3 privado\n"), ""),
        ),
        (
            "REST_WS",
            quitar(&log, "par", "seq=1 rev=1 ws=100 rest=100 tol=0"),
            acta.clone(),
        ),
        ("TOTAL_MARGIN_BALANCE", nd_servidor, acta.clone()),
        (
            "CIERRE_CONTABLE",
            log.replace(
                "seq=2 rev=2 origen=6 pasos=0 cobertura=completa",
                "seq=2 rev=2 cobertura=pendiente",
            ),
            acta.clone(),
        ),
        (
            "INCOMPLETA",
            log.replace("fase=reabre v=3.1.9", "fase=reabre v=7.1.9"),
            acta.clone(),
        ),
        ("CONTRATOS_F1", log.clone(), acta_parcial),
    ] {
        retenido(
            &archivos.evaluar(log.as_bytes(), &acta, ARBOL),
            criterio,
            "N/D",
        );
    }
}

#[test]
fn cli_retiene_f1_con_cualquier_no_pasa_obligatorio() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let acta = acta();
    for (criterio, log, acta) in [
        ("VENTANAS_60S", corrida(N - 1, MAX_REAPERTURA), acta.clone()),
        (
            "REST_WS",
            log.replacen("ws=100 rest=100 tol=0", "ws=100 rest=101 tol=0", 1),
            acta.clone(),
        ),
        (
            "TOTAL_MARGIN_BALANCE",
            log.replace("m=100 tol=3 buf=1", "m=98 tol=3 buf=1"),
            acta.clone(),
        ),
        (
            "CIERRE_CONTABLE",
            log.replacen("tol=0 r=0 pub=0", "tol=0 r=1 pub=0", 1),
            acta.clone(),
        ),
        ("INCOMPLETA", corrida(N, MAX_REAPERTURA + 1), acta.clone()),
        (
            "CONTRATOS_F1",
            log.clone(),
            acta.replacen(" PASA\n", " NO_PASA\n", 1),
        ),
    ] {
        retenido(
            &archivos.evaluar(log.as_bytes(), &acta, ARBOL),
            criterio,
            "NO PASA",
        );
    }
}

#[test]
fn perder_duplicar_o_danar_divergencia_falla_con_pares_sanos() {
    let archivos = Archivos::crear();
    let normal = corrida(N, MAX_REAPERTURA);
    let mala = "seq=2 rev=2 ws=100 rest=101 tol=0";
    let divergencia = normal.replace("seq=2 rev=2 ws=100 rest=100 tol=0", mala);
    let linea = registro("par", mala);
    let mut danada = divergencia.as_bytes().to_vec();
    let inicio = danada
        .windows(linea.len())
        .position(|x| x == linea.as_bytes())
        .unwrap();
    danada[inicio + 1] = 0xff;
    for (log, estado) in [
        (quitar(&divergencia, "par", mala).into_bytes(), "N/D"),
        (
            divergencia
                .replace(&linea, &format!("{linea}[ts=42] {linea}"))
                .into_bytes(),
            "NO PASA",
        ),
        (danada, "N/D"),
    ] {
        retenido(&archivos.evaluar(&log, &acta(), ARBOL), "REST_WS", estado);
    }
}

#[test]
fn empates_utc_no_unen_corridas_ni_revisiones() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let par = registro("par", "seq=2 rev=2 ws=100 rest=100 tol=0");
    for otra in [
        par.replace(CORRIDA, "00000000000000000000000000000002"),
        par.replace("rev=2", "rev=3"),
        par.replace("ws=100 rest=100", "ws=101 rest=101"),
    ] {
        let datos = log.replace(&par, &otra);
        retenido(
            &archivos.evaluar(datos.as_bytes(), &acta(), ARBOL),
            "REST_WS",
            "N/D",
        );
    }
}

#[test]
fn tramos_recortados_o_eventos_huerfanos_no_acreditan() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let evento = registro("enlace", "ev=3 mono=3 id=3 tipo=privado fase=corte v=3.1.8");
    let sin_corte = log.replace(&format!("[ts=42] {evento}"), "");
    let duplicado = log.replace(&evento, &format!("{evento}[ts=42] {evento}"));
    let sin_fin = log
        .lines()
        .take(log.lines().count() - 1)
        .collect::<Vec<_>>()
        .join("\n");
    let sin_inicio = log.split_once('\n').unwrap().1;
    let reordenado = log.replace("ev=2 mono=2", "ev=2 mono=0");
    for variante in [
        &sin_corte,
        &duplicado,
        &sin_fin,
        &sin_inicio.to_string(),
        &reordenado,
    ] {
        let salida = archivos.evaluar(variante.as_bytes(), &acta(), ARBOL);
        assert_eq!(salida.status.code(), Some(1));
    }
}

#[test]
fn cota_ausente_no_presta_su_buffer_y_sesgo_conserva_signo() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    for margen in ["98", "102"] {
        let log = log
            .replace("m=100 tol=3 buf=1", &format!("m={margen} tol=3 buf=1"))
            .replace(
                &format!("seq=1 rev=1 rest=100 m={margen} tol=3 buf=1"),
                &format!("seq=1 rev=1 rest=100 m={margen} tol=N/D buf=102"),
            );
        let salida = archivos.evaluar(log.as_bytes(), &acta(), ARBOL);
        retenido(&salida, "TOTAL_MARGIN_BALANCE", "N/D");
        assert!(
            String::from_utf8_lossy(&salida.stdout).contains("comparables=99 total=100 sin_cota=1")
        );
    }
}

#[test]
fn acta_rechaza_arbol_distinto_duplicado_y_blob_modificado() {
    let archivos = Archivos::crear();
    let log = corrida(N, MAX_REAPERTURA);
    let acta = acta();
    retenido(
        &archivos.evaluar(log.as_bytes(), &acta, BASE),
        "CONTRATOS_F1",
        "N/D",
    );
    let contrato = acta.lines().last().unwrap();
    let duplicada = format!("{acta}{contrato}\n");
    retenido(
        &archivos.evaluar(log.as_bytes(), &duplicada, ARBOL),
        "CONTRATOS_F1",
        "N/D",
    );
    let mut campos = contrato.split_ascii_whitespace();
    let ruta = campos.nth(1).unwrap();
    let modificado = acta.replace(contrato, &format!("contrato {ruta} {BASE} PASA"));
    retenido(
        &archivos.evaluar(log.as_bytes(), &modificado, ARBOL),
        "CONTRATOS_F1",
        "NO PASA",
    );
}

fn rehacer_srv(mut log: String, datos: impl Fn(u64) -> &'static str) -> String {
    for seq in 1..=N {
        let llave = format!("seq={seq} rev={seq}");
        log = log.replace(
            &registro("srv", &format!("{llave} rest=100 m=100 tol=3 buf=1")),
            &registro("srv", &format!("{llave} {}", datos(seq))),
        );
    }
    log
}

#[test]
fn f1_srv_poblacion_con_una_o_noventa_y_nueve_ventanas_sin_cota() {
    let archivos = Archivos::crear();
    let evaluacion = |datos: fn(u64) -> &'static str| {
        let log = rehacer_srv(corrida(N, MAX_REAPERTURA), datos);
        archivos.evaluar(log.as_bytes(), &acta(), ARBOL)
    };

    let posiblemente_sesgada = evaluacion(|seq| match seq {
        1..=50 => "rest=100 m=99.1 tol=3 buf=1",
        51..=99 => "rest=100 m=97.5 tol=3 buf=1",
        _ => "causa=sin_cota",
    });
    retenido(&posiblemente_sesgada, "TOTAL_MARGIN_BALANCE", "N/D");
    assert!(String::from_utf8_lossy(&posiblemente_sesgada.stdout)
        .contains("dentro=99 comparables=99 total=100 sin_cota=1"));

    let escasa = evaluacion(|seq| {
        if seq == 1 {
            "rest=100 m=98 tol=3 buf=1"
        } else {
            "causa=sin_rest"
        }
    });
    retenido(&escasa, "TOTAL_MARGIN_BALANCE", "N/D");
    assert!(String::from_utf8_lossy(&escasa.stdout)
        .contains("dentro=1 comparables=1 total=100 sin_cota=99"));

    let concluyente_a_favor = evaluacion(|seq| {
        if seq == N {
            "causa=sin_cota"
        } else {
            "rest=100 m=100 tol=3 buf=1"
        }
    });
    assert_eq!(concluyente_a_favor.status.code(), Some(0));
    fila(&concluyente_a_favor, "TOTAL_MARGIN_BALANCE", "PASA");

    let concluyente_en_contra = evaluacion(|seq| match seq {
        1..=2 => "rest=100 m=96 tol=3 buf=1",
        N => "causa=sin_cota",
        _ => "rest=100 m=100 tol=3 buf=1",
    });
    retenido(&concluyente_en_contra, "TOTAL_MARGIN_BALANCE", "NO PASA");
}

#[test]
fn f1_cierre_inicial_exige_residuo_nulo() {
    let archivos = Archivos::crear();
    let inicial_mal = corrida(N, MAX_REAPERTURA).replacen("tol=0 r=0 pub=0", "tol=1 r=1 pub=0", 1);
    retenido(
        &archivos.evaluar(inicial_mal.as_bytes(), &acta(), ARBOL),
        "CIERRE_CONTABLE",
        "NO PASA",
    );
}

#[test]
fn f1_cli_no_excluye_mixta_y_conserva_tardia_con_otro_episodio_abierto() {
    let archivos = Archivos::crear();
    let acta = acta();
    let log = corrida(N, MAX_REAPERTURA);
    let era_nueva = log
        .replace("fase=reabre v=3.1.9", "fase=reabre v=4.2.1")
        .replace("fase=completa v=3.1.9", "fase=completa v=4.2.1");
    assert_eq!(
        archivos
            .evaluar(era_nueva.as_bytes(), &acta, ARBOL)
            .status
            .code(),
        Some(0)
    );

    let ventana = 2 * PERIODO;
    let reabre = ventana + 1;
    let completa = reabre + MAX_REAPERTURA;
    let pureza = era_nueva
        .replace("ev=3 mono=3 ", &format!("ev=3 mono={} ", ventana - 1))
        .replace("ev=4 mono=4 ", &format!("ev=4 mono={reabre} "))
        .replace(
            &format!("ev=5 mono={} ", 4 + MAX_REAPERTURA),
            &format!("ev=5 mono={completa} "),
        )
        .replace(
            &format!("ev=6 mono={PERIODO} "),
            &format!("ev=6 mono={completa} origen_mono={PERIODO} "),
        )
        .replace(
            &format!("seq=2 mono={ventana} estado=COMPLETA"),
            &format!("seq=2 mono={ventana} estado=INCOMPLETA"),
        );
    fila(
        &archivos.evaluar(pureza.as_bytes(), &acta, ARBOL),
        "INCOMPLETA",
        "PASA",
    );
    let mixta = pureza.replace(
        &format!("seq=2 mono={ventana} estado=INCOMPLETA"),
        &format!("seq=2 mono={ventana} estado=INCOMPLETA causa=otra"),
    );
    let salida = archivos.evaluar(mixta.as_bytes(), &acta, ARBOL);
    retenido(&salida, "INCOMPLETA", "NO PASA");
    assert!(String::from_utf8_lossy(&salida.stdout).contains("excluidas=0 confirmadas=1"));

    // Un episodio no inducido y completo basta para confirmar el pulso,
    // incluso cuando otro episodio independiente impide acreditar el conjunto.
    let fin_pura = fin_multipaso(N, 6);
    let mut episodios = String::new();
    for (ev, datos) in [
        (
            7,
            format!(
                "origen_mono={} id=7 tipo=mercado fase=corte v=0.0.1",
                ventana - 1
            ),
        ),
        (
            8,
            format!("origen_mono={reabre} id=7 tipo=mercado fase=reabre v=0.0.2"),
        ),
        (9, "id=7 tipo=mercado fase=completa v=0.0.2".into()),
        (10, "id=10 tipo=privado fase=corte v=4.2.2".into()),
    ] {
        episodios.push_str("[ts=42] ");
        episodios.push_str(&registro(
            "enlace",
            &format!("ev={ev} mono={completa} {datos}"),
        ));
    }
    let tasa = pureza.replace(
        &format!("[ts=42] {fin_pura}"),
        &format!("{episodios}[ts=42] {}", fin_multipaso(N, 10)),
    );
    let salida = archivos.evaluar(tasa.as_bytes(), &acta, ARBOL);
    retenido(&salida, "INCOMPLETA", "NO PASA");
    assert!(String::from_utf8_lossy(&salida.stdout).contains("confirmadas=1 tardia=false"));

    let tardia = corrida(N, MAX_REAPERTURA + 1);
    let fin = fin_multipaso(N, 6);
    let corte = registro(
        "enlace",
        &format!(
            "ev=7 mono={} id=7 tipo=privado fase=corte v=3.1.10",
            PERIODO + 1
        ),
    );
    let incompleta = tardia.replace(&fin, &format!("{corte}[ts=42] {}", fin_multipaso(N, 7)));
    let salida = archivos.evaluar(incompleta.as_bytes(), &acta, ARBOL);
    retenido(&salida, "INCOMPLETA", "NO PASA");
    assert!(String::from_utf8_lossy(&salida.stdout).contains("tardia=true"));
}

fn antes_del_fin(log: &str, linea: &[u8]) -> Vec<u8> {
    let fin = log.rfind("[ts=42] [CARTERA] f1 fin ").unwrap();
    [&log.as_bytes()[..fin], linea, &log.as_bytes()[fin..]].concat()
}

fn corte_privado_en_primer_pulso(n: u64) -> String {
    let corte = Duration::from_secs(55).as_nanos() as u64; // Contraejemplo R4-02 de N1.
    let reabre = PERIODO + 1;
    let completa = corte + MAX_REAPERTURA;
    corrida(n, MAX_REAPERTURA)
        .replace("ev=3 mono=3 ", &format!("ev=3 mono={corte} "))
        .replace("ev=4 mono=4 ", &format!("ev=4 mono={reabre} "))
        .replace(
            &format!("ev=5 mono={} ", 4 + MAX_REAPERTURA),
            &format!("ev=5 mono={completa} "),
        )
        .replace(
            &format!("ev=6 mono={PERIODO} "),
            &format!("ev=6 mono={completa} origen_mono={PERIODO} "),
        )
        .replace(
            &format!("seq=1 mono={PERIODO} estado=COMPLETA"),
            &format!("seq=1 mono={PERIODO} estado=INCOMPLETA"),
        )
}

fn cotizacion(activo: &str, recibido_mono: Instant, index: f64) -> PrecioColateral {
    PrecioColateral {
        simbolo: format!("{activo}USD"),
        activo: activo.into(),
        index,
        bid_buffer: 0.0,
        ask_buffer: 0.0,
        bid_rate: index,
        ask_rate: index,
        marca_exchange_ms: 1,
        recibido_mono,
        origen: OrigenPrecio::Mercado,
    }
}

#[test]
fn f1_cli_conserva_pulso_mixto_sin_episodio_de_mercado() {
    let archivos = Archivos::crear();
    let plantilla = corte_privado_en_primer_pulso(N);
    let pulso = format!("seq=1 mono={PERIODO} estado=INCOMPLETA");
    let sello = Instant::now() + Duration::from_nanos(PERIODO);
    let ventana = CatalogoColateral::ventana_frescura_ws(0.0);
    let borde = sello - ventana;
    let tic = Duration::from_nanos(1);
    let posterior = sello + tic;
    for (nombre, saldo, posicion, usdt, marca_btc, mixta) in [
        ("BTC neto cero ausente", 1.0, true, true, None, true),
        (
            "BTC neto cero caduco",
            1.0,
            true,
            true,
            Some(borde - tic),
            true,
        ),
        (
            "BTC neto cero fresco al límite",
            1.0,
            true,
            true,
            Some(borde),
            false,
        ),
        (
            "BTC neto cero con FX futuro",
            1.0,
            true,
            true,
            Some(posterior),
            true,
        ),
        ("BTC vivo ausente", 1.0, false, true, None, true),
        ("BTC vivo caduco", 1.0, false, true, Some(borde - tic), true),
        ("BTC vivo fresco", 1.0, false, true, Some(borde), false),
        ("BTC inerte", 0.0, false, true, None, false),
        ("USDT sin índice", 0.0, false, false, None, false),
    ] {
        let puente = PuenteCuenta::new();
        let lectura = LecturaCartera {
            activos: [("USDT", 100.0), ("BTC", saldo)]
                .into_iter()
                .map(|(activo, saldo)| {
                    (
                        activo.into(),
                        FilaSaldoActivo {
                            wallet_balance: Some(saldo),
                            marca_ms: Some(1),
                            ..FilaSaldoActivo::default()
                        },
                    )
                })
                .collect(),
            posiciones: Some(if posicion {
                vec![FilaPosicionCartera {
                    clave: ("BTCUSD_PERP".into(), "LONG".into()),
                    margin_asset: Some("BTC".into()),
                    cantidad: Some(1.0),
                    upnl: Some(-1.0),
                    marca_ms: Some(1),
                }]
            } else {
                Vec::new()
            }),
        };
        puente.observar_cartera_rest(&lectura);
        let era = puente.era();
        puente.perdida_socket(era).unwrap();
        let mut catalogo =
            CatalogoColateral::con_ventanas(ventana, CatalogoColateral::ventana_frescura_rest());
        if usdt {
            assert!(catalogo.insertar(cotizacion("USDT", sello, 1.0)));
        }
        if let Some(marca) = marca_btc {
            assert!(catalogo.insertar(cotizacion("BTC", marca, 10.0)));
        }
        let (foto, _) = puente.observacion_cartera_f1_en(&catalogo, sello);
        let foto = foto.expect("saldo y posiciones del fixture");
        assert!(!foto.completa, "{nombre}");
        let btc = foto.activos.iter().find(|a| a.activo == "BTC").unwrap();
        if posicion {
            assert_eq!(btc.equity_nativa, 0.0);
        }
        let clasificado = productor_r4::PulsoF1::clasificar(
            Some(&foto),
            &catalogo,
            sello,
            productor_r4::Enlaces {
                privado_en_corte: true,
                mercado_en_corte: false,
                evidencia_incompleta: false,
            },
        );
        let campos = clasificado.campos(1, PERIODO);
        assert_eq!(campos.contains("causa=otra"), mixta, "{nombre}: {campos}");

        if nombre == "BTC neto cero ausente" {
            assert!(catalogo.insertar(cotizacion("BTC", posterior, 10.0)));
            let (foto_antigua, _) = puente.observacion_cartera_f1_en(&catalogo, sello);
            assert_eq!(foto_antigua.unwrap().activos, foto.activos);
            puente.abrir_socket(era).unwrap();
            puente
                .aceptar_cartera_rest(puente.ticket(), puente.sesion(), &lectura)
                .unwrap();
            let (foto_nueva, _) = puente.observacion_cartera_f1_en(&catalogo, posterior);
            let restaurado = productor_r4::PulsoF1::clasificar(
                foto_nueva.as_ref(),
                &catalogo,
                posterior,
                productor_r4::Enlaces {
                    privado_en_corte: false,
                    mercado_en_corte: false,
                    evidencia_incompleta: false,
                },
            );
            assert!(restaurado
                .campos(2, PERIODO + 1)
                .ends_with("estado=COMPLETA"));
            assert_eq!(clasificado.campos(1, PERIODO), campos);
        }

        let mut catalogo_productor =
            CatalogoColateral::con_ventanas(ventana, CatalogoColateral::ventana_frescura_rest());
        if usdt {
            assert!(catalogo_productor.insertar(cotizacion("USDT", sello, 1.0)));
        }
        if let Some(marca) = marca_btc {
            assert!(catalogo_productor.insertar(cotizacion("BTC", marca, 10.0)));
        }
        let fx_tardio =
            (nombre == "BTC neto cero ausente").then(|| cotizacion("BTC", posterior, 10.0));
        let desde_productor = productor::pulso_desde_puente_fixture(
            &lectura,
            catalogo_productor,
            sello,
            PERIODO,
            fx_tardio,
        );
        assert_eq!(desde_productor, campos, "{nombre}");
        let log = plantilla.replacen(&pulso, &desde_productor, 1);
        let salida = archivos.evaluar(log.as_bytes(), &acta(), ARBOL);
        let cifra = if mixta {
            retenido(&salida, "INCOMPLETA", "NO PASA");
            format!("incompletas=1 evaluables={N} excluidas=0 confirmadas=1")
        } else {
            fila(&salida, "INCOMPLETA", "PASA");
            format!(
                "incompletas=0 evaluables={} excluidas=1 confirmadas=0",
                N - 1
            )
        };
        let tsv = String::from_utf8_lossy(&salida.stdout);
        assert!(tsv.contains(&cifra), "{nombre}: {tsv}");
    }
}

#[test]
fn f1_cli_tasa_minima_con_pulso_inducido_y_otro_episodio_abierto() {
    let archivos = Archivos::crear();
    for (n, esperado) in [(N + 1, "NO PASA"), (N + 2, "N/D")] {
        let mono = 2 * PERIODO;
        let abierta = registro(
            "enlace",
            &format!("ev=7 mono={mono} id=10 tipo=privado fase=corte v=3.1.10"),
        );
        let log = corte_privado_en_primer_pulso(n)
            .replace(
                &format!("seq=2 mono={mono} estado=COMPLETA"),
                &format!("seq=2 mono={mono} estado=INCOMPLETA causa=otra"),
            )
            .replace(
                &format!("seq={n} ev=6 mono="),
                &format!("seq={n} ev=7 mono="),
            );
        let log = antes_del_fin(&log, format!("[ts=42] {abierta}").as_bytes());
        let salida = archivos.evaluar(&log, &acta(), ARBOL);
        retenido(&salida, "INCOMPLETA", esperado);
        assert!(String::from_utf8_lossy(&salida.stdout).contains("excluidas=0 confirmadas=1"));
    }
}

#[test]
fn f1_cli_acta_invalida_conserva_tasa_probada_sin_episodios() {
    let archivos = Archivos::crear();
    let con_episodio = corte_privado_en_primer_pulso(N);
    let limpia = corrida(N, MAX_REAPERTURA);
    let sin_episodios: String = limpia
        .split_inclusive('\n')
        .filter(|l| !l.contains("f1 enlace "))
        .collect();
    let sin_episodios = sin_episodios
        .replace(" ev=6 mono=", " ev=3 mono=")
        .replace(" origen=6 pasos=", " origen=3 pasos=")
        .replace("estado=COMPLETA", "estado=INCOMPLETA");
    let discontinua = antes_del_fin(&sin_episodios, &[0xff, b'\n']);
    for acta_invalida in [
        format!("arbol {BASE} {ARBOL}\ninduccion rota\n"),
        format!("arbol {BASE} {ARBOL}\ninduccion {CORRIDA} 3 privado\ninduccion rota\n"),
    ] {
        let salida = archivos.evaluar(sin_episodios.as_bytes(), &acta_invalida, ARBOL);
        retenido(&salida, "INCOMPLETA", "NO PASA");
        fila(&salida, "VENTANAS_60S", "N/D");
        let cifra = format!("excluidas=0 confirmadas={N}");
        assert!(String::from_utf8_lossy(&salida.stdout).contains(&cifra));

        for log in [discontinua.as_slice(), con_episodio.as_bytes()] {
            let salida = archivos.evaluar(log, &acta_invalida, ARBOL);
            retenido(&salida, "INCOMPLETA", "N/D");
            fila(&salida, "VENTANAS_60S", "N/D");
            assert!(String::from_utf8_lossy(&salida.stdout).contains("excluidas=0 confirmadas=0"));
        }
    }

    let acta_huerfana = format!("{}induccion {CORRIDA} 10 privado\n", acta());
    let salida = archivos.evaluar(con_episodio.as_bytes(), &acta_huerfana, ARBOL);
    retenido(&salida, "INCOMPLETA", "N/D");
    fila(&salida, "CONTRATOS_F1", "N/D");
    fila(&salida, "VENTANAS_60S", "N/D");
    assert!(String::from_utf8_lossy(&salida.stdout).contains("excluidas=0 confirmadas=0"));

    let salida = archivos.evaluar(sin_episodios.as_bytes(), &acta_huerfana, ARBOL);
    retenido(&salida, "INCOMPLETA", "NO PASA");
    fila(&salida, "CONTRATOS_F1", "N/D");

    let con_otra = con_episodio.replacen("estado=INCOMPLETA", "estado=INCOMPLETA causa=otra", 1);
    let salida = archivos.evaluar(con_otra.as_bytes(), &acta_huerfana, ARBOL);
    retenido(&salida, "INCOMPLETA", "NO PASA");
    assert!(String::from_utf8_lossy(&salida.stdout).contains("excluidas=0 confirmadas=1"));
}

#[test]
fn f1_cli_candidato_exacto_duplicado_y_tres_oid_historicos() {
    let archivos = Archivos::crear();
    let log = corte_privado_en_primer_pulso(N);
    let acta = acta();
    let salida = archivos.evaluar(log.as_bytes(), &acta, ARBOL);
    fila(&salida, "CONTRATOS_F1", "PASA");
    fila(&salida, "INCOMPLETA", "PASA");

    let foranea = acta.replacen(
        &format!("arbol {BASE} {ARBOL}"),
        &format!("arbol {BASE} {BASE}"),
        1,
    );
    let duplicada = format!("{acta}{}\n", acta.lines().last().unwrap());
    let faltante = acta
        .lines()
        .take(acta.lines().count() - 1)
        .collect::<Vec<_>>()
        .join("\n");
    let corrida_ajena = acta.replace(CORRIDA, "00000000000000000000000000000002");
    for acta_invalida in [&foranea, &duplicada, &faltante, &corrida_ajena] {
        let salida = archivos.evaluar(log.as_bytes(), acta_invalida, ARBOL);
        retenido(&salida, "CONTRATOS_F1", "N/D");
        fila(&salida, "INCOMPLETA", "N/D");
        fila(&salida, "VENTANAS_60S", "N/D");
        assert!(String::from_utf8_lossy(&salida.stdout).contains("excluidas=0 confirmadas=0"));
    }

    cotejar_oid_r6(&archivos, &log, &acta);
}

fn cotejar_oid_r6(archivos: &Archivos, log: &str, acta: &str) {
    // OID de la evidencia r6, una sustitución por ejecución.
    for (ruta, viejo) in [
        (
            "crates/god-engine-core/tests/capital_v4h_contract.rs",
            "59911d2b85760844853d9bdd369853bed7410bca",
        ),
        (
            "tests/capital_v4j_plano_freno_contract.rs",
            "77915219c2e3d71e0bf745847a10b3dba0cf715d",
        ),
        (
            "tests/demo_tel_lines_contract.rs",
            "778493b53be55f15c5aebbc71cec05bccb696b40",
        ),
    ] {
        // El manifiesto separa ruta y OID con tabulador (r2.rs:204).
        let linea = acta
            .lines()
            .find(|l| l.starts_with(&format!("contrato {ruta}\t")))
            .unwrap();
        let obsoleta = acta.replacen(linea, &format!("contrato {ruta} {viejo} PASA"), 1);
        let salida = archivos.evaluar(log.as_bytes(), &obsoleta, ARBOL);
        retenido(&salida, "CONTRATOS_F1", "NO PASA");
        assert!(String::from_utf8_lossy(&salida.stdout).contains("modificados=1 rojos=0"));

        let log_ajeno = log.replacen(&format!("arbol={ARBOL}"), &format!("arbol={BASE}"), 1);
        let salida = archivos.evaluar(log_ajeno.as_bytes(), &obsoleta, ARBOL);
        retenido(&salida, "CONTRATOS_F1", "N/D");
        fila(&salida, "INCOMPLETA", "N/D");
    }
}

#[test]
fn f1_corrupcion_activa_impide_pasa_y_preserva_fallos_independientes() {
    let archivos = Archivos::crear();
    let sana = corrida(N, MAX_REAPERTURA);
    let invalida = registro("invalida", "causa=longitud");
    let mut utf8 = invalida.as_bytes().to_vec();
    utf8[1] = 0xff;
    let mut larga = invalida.trim_end().as_bytes().to_vec();
    larga.resize(513, b'x');
    larga.push(b'\n');
    for corrupta in [&utf8, &larga] {
        let salida = archivos.evaluar(&antes_del_fin(&sana, corrupta), &acta(), ARBOL);
        retenido(&salida, "VENTANAS_60S", "N/D");
        fila(&salida, "A_CONF", "N/D");
    }

    let mala = corrida(N - 1, MAX_REAPERTURA + 1)
        .replacen("ws=100 rest=100 tol=0", "ws=100 rest=101 tol=0", 1)
        .replace("m=100 tol=3 buf=1", "m=95 tol=3 buf=1")
        .replacen("tol=0 r=0 pub=0", "tol=0 r=1 pub=0", 1)
        .replace(
            &format!("base={BASE} arbol={ARBOL}"),
            &format!("base={BASE} arbol=N/D"),
        );
    let primera = MANIFIESTO.lines().next().unwrap();
    let acta_roja = format!("arbol {BASE} {ARBOL}\ncontrato {primera} NO_PASA\ninduccion rota\n");
    let salida = archivos.evaluar(&antes_del_fin(&mala, &utf8), &acta_roja, ARBOL);
    for criterio in [
        "VENTANAS_60S",
        "REST_WS",
        "TOTAL_MARGIN_BALANCE",
        "CIERRE_CONTABLE",
        "INCOMPLETA",
        "CONTRATOS_F1",
    ] {
        retenido(&salida, criterio, "NO PASA");
    }
    assert!(String::from_utf8_lossy(&salida.stdout).contains("fuera=1"));
    let (ruta, _) = primera.split_once('\t').unwrap();
    let acta_modificada = format!("arbol {BASE} {ARBOL}\ncontrato {ruta} {BASE} PASA\n");
    retenido(
        &archivos.evaluar(&antes_del_fin(&mala, &larga), &acta_modificada, ARBOL),
        "CONTRATOS_F1",
        "NO PASA",
    );
}
