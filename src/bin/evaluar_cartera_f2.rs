// Medidor de F2: dice si una corrida cumple los criterios 1 a 3 del paso a F3.
// Un solo archivo, solo biblioteca estandar. Uso: evaluar_cartera_f2 <log>
// Lee linea a linea (prefijo opcional "[ts=N] "), no guarda el log entero.
// Criterios de diseno_cartera.txt:368-374 (F2 -> F3, criterios 1 a 3 medibles en log).

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::process::ExitCode;

// crates/telemetry-server/src/macros.rs:10 (via evaluar_cartera_f1.rs:16): la linea
// de telemetria queda acotada a 512 bytes; una linea [CARTERA] mas larga esta cortada.
const MAX_LOG_LEN: usize = 512;
const TOPE_LINEA: usize = MAX_LOG_LEN + b"\r\n".len();
const MIN_PULSOS_F2: u64 = 100; // diseno_cartera.txt:361 (>=100 ventanas de 60 s)
                                // qty viaja como texto decimal con 6 decimales ("qty={:.6}"). La tolerancia absorbe
                                // el redondeo de parseo f64 y el de la sexta decimal sin admitir descuadres reales:
                                // dos fills opuestos de igual cantidad dan suma exactamente 0 en IEEE-754.
const TOL_SUMATORIO_QTY: f64 = 1e-9;

const PULSO: &str = "[CARTERA] 60 s";
const OPERATIVA: &str = "[CARTERA] operativa 60 s";
const IMMUNE: &str = "[CARTERA] IMMUNE_TRIGGER";
const MANDO_F2: &str = "mando=FRENO_CARTERA_F2";
const MANDO_F1: &str = "mando=USDT_F1";
const ORDER_SEND: &str = "DEMO_TEL event=ORDER_SEND";
const FILL: &str = "DEMO_TEL event=FILL";
const FUERA_DE_LOG: &str = "se mide fuera de este log";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Resultado {
    Pasa,
    NoPasa,
    Nd,
}

impl Resultado {
    fn texto(self) -> &'static str {
        match self {
            Self::Pasa => "PASA",
            Self::NoPasa => "NO PASA",
            Self::Nd => "N/D",
        }
    }
}

struct Fila {
    criterio: &'static str,
    resultado: Resultado,
    cifra: String,
}

// Campos clave=valor sobre tokens separados por espacio; descarta duplicados.
struct Campos<'a>(&'a str);

impl<'a> Campos<'a> {
    fn valor(&self, clave: &str) -> Option<&'a str> {
        let mut valores = self
            .0
            .split_whitespace()
            .filter_map(|token| token.split_once('='))
            .filter_map(|(k, v)| (k == clave).then_some(v));
        let valor = valores.next()?;
        (valores.next().is_none() && !valor.is_empty()).then_some(valor)
    }

    fn numero(&self, clave: &str) -> Option<f64> {
        self.valor(clave)?
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
    }
}

// Quita el prefijo "[ts=N] " admitido delante de cada linea (evaluar_cartera_f1.rs:290).
fn prefijo_ts(linea: &str) -> (&str, Option<u64>) {
    let linea = linea.trim_start().trim_start_matches('\u{feff}');
    if let Some((ts, texto)) = linea.strip_prefix("[ts=").and_then(|l| l.split_once(']')) {
        return (texto.trim_start(), ts.parse().ok());
    }
    (linea, None)
}

// Una operativa 60 s esta cortada si le falta uno de sus tres valores o el ultimo
// (margen_corto) no tiene 8 decimales. Formato: god_engine.rs:4801.
fn operativa_cortada(texto: &str) -> bool {
    let campos = Campos(texto);
    let falta = ["saldo_operable", "margen_largo", "margen_corto"]
        .iter()
        .any(|k| campos.valor(k).is_none());
    let ultimo_bien = campos
        .valor("margen_corto")
        .and_then(|v| v.split_once('.'))
        .is_some_and(|(_, d)| d.len() == 8);
    falta || !ultimo_bien
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Lado {
    Largo,
    Corto,
}

// Pendiente de cierre de ciclo: ORDER_SEND visto, esperando su FILL de entrada.
struct Pendiente {
    simbolo: String,
    client_order_id: String,
    entrada_vista: bool,
    lado_entrada: Option<String>,
    operativa_ok: bool,
    cerrado: bool,
}

#[derive(Default)]
struct Estado {
    lineas_cartera: u64,
    pulsos_f2: u64,
    pulsos_f1: u64,
    cortadas: u64,
    immune: u64,
    primer_immune_ts: Option<u64>,
    hubo_orden: bool,
    ordenes: u64,
    ciclo_ok: bool,
    // Lado -> ya hubo una operativa 60 s previa con saldo_operable y margen > 0.
    operativa_ok: HashMap<Lado, bool>,
    saldo_simbolo: HashMap<String, f64>,
    pendientes: Vec<Pendiente>,
}

fn signo_fill(side: &str) -> Option<f64> {
    match side {
        "BUY" => Some(1.0),
        "SELL" => Some(-1.0),
        _ => None,
    }
}

impl Estado {
    fn observar(&mut self, linea: &str) {
        let (texto, ts) = prefijo_ts(linea);
        if texto.starts_with("[CARTERA]") {
            self.lineas_cartera += 1;
        }
        if let Some(resto) = texto.strip_prefix(PULSO) {
            if resto.split_whitespace().any(|t| t == MANDO_F2) {
                self.pulsos_f2 += 1;
            } else if resto.split_whitespace().any(|t| t == MANDO_F1) {
                self.pulsos_f1 += 1;
            }
        } else if let Some(resto) = texto.strip_prefix(OPERATIVA) {
            if operativa_cortada(resto) {
                self.cortadas += 1;
            } else {
                let campos = Campos(resto);
                let saldo = campos.numero("saldo_operable").unwrap_or(0.0) > 0.0;
                for (lado, clave) in [(Lado::Largo, "margen_largo"), (Lado::Corto, "margen_corto")]
                {
                    if saldo && campos.numero(clave).unwrap_or(0.0) > 0.0 {
                        *self.operativa_ok.entry(lado).or_insert(false) = true;
                    }
                }
            }
        } else if texto.starts_with(IMMUNE) {
            self.immune += 1;
            if self.primer_immune_ts.is_none() {
                self.primer_immune_ts = ts;
            }
        } else if let Some(resto) = texto.strip_prefix(ORDER_SEND) {
            self.hubo_orden = true;
            self.ordenes += 1;
            let campos = Campos(resto);
            let (Some(simbolo), Some(id), Some(is_long)) = (
                campos.valor("symbol"),
                campos.valor("client_order_id"),
                campos.valor("is_long"),
            ) else {
                return;
            };
            let lado = if is_long == "true" {
                Lado::Largo
            } else {
                Lado::Corto
            };
            self.pendientes.push(Pendiente {
                simbolo: simbolo.to_string(),
                client_order_id: id.to_string(),
                entrada_vista: false,
                lado_entrada: None,
                operativa_ok: *self.operativa_ok.get(&lado).unwrap_or(&false),
                cerrado: false,
            });
        } else if let Some(resto) = texto.strip_prefix(FILL) {
            let campos = Campos(resto);
            let (Some(simbolo), Some(side), Some(qty_txt), Some(signo)) = (
                campos.valor("symbol"),
                campos.valor("side"),
                campos.valor("qty"),
                campos.valor("side").and_then(signo_fill),
            ) else {
                return;
            };
            let Ok(qty) = qty_txt.parse::<f64>() else {
                return;
            };
            if !qty.is_finite() {
                return;
            }
            let delta = signo * qty;
            let saldo = self.saldo_simbolo.entry(simbolo.to_string()).or_insert(0.0);
            *saldo += delta;
            let neto = *saldo;
            if let Some(id) = campos.valor("client_order_id") {
                for p in self.pendientes.iter_mut() {
                    if !p.entrada_vista
                        && !p.cerrado
                        && p.simbolo == simbolo
                        && p.client_order_id == id
                    {
                        p.entrada_vista = true;
                        p.lado_entrada = Some(side.to_string());
                    }
                }
            }
            for p in self.pendientes.iter_mut() {
                if p.cerrado || p.simbolo != simbolo || !p.entrada_vista {
                    continue;
                }
                let lado_contrario = p.lado_entrada.as_deref() != Some(side);
                if lado_contrario && neto.abs() <= TOL_SUMATORIO_QTY && p.operativa_ok {
                    p.cerrado = true;
                    self.ciclo_ok = true;
                }
            }
        }
    }
}

// La logica recibe un lector y devuelve las filas; las pruebas no tocan archivos.
fn evaluar(mut lector: impl BufRead) -> io::Result<Vec<Fila>> {
    let mut estado = Estado::default();
    let mut datos = Vec::with_capacity(TOPE_LINEA);
    loop {
        datos.clear();
        let n = io::Read::take(&mut lector, TOPE_LINEA as u64).read_until(b'\n', &mut datos)?;
        if n == 0 {
            break;
        }
        let truncada = n == TOPE_LINEA && !datos.ends_with(b"\n");
        let texto = if truncada {
            datos.as_slice()
        } else {
            let texto = datos.strip_suffix(b"\n").unwrap_or(&datos);
            texto.strip_suffix(b"\r").unwrap_or(texto)
        };
        match std::str::from_utf8(texto) {
            Ok(linea) if !truncada && texto.len() <= MAX_LOG_LEN => estado.observar(linea),
            // Solo una linea [CARTERA] corrupta o cortada cuenta como cortada; puede llevar [ts=N].
            _ if prefijo_ts(&String::from_utf8_lossy(texto))
                .0
                .starts_with("[CARTERA]") =>
            {
                estado.cortadas += 1
            }
            _ => {}
        }
    }
    Ok(filas(&estado))
}

fn filas(e: &Estado) -> Vec<Fila> {
    let corrida = if e.lineas_cartera == 0 {
        Resultado::Nd
    } else if e.pulsos_f1 > 0 || e.cortadas > 0 || e.pulsos_f2 < MIN_PULSOS_F2 {
        Resultado::NoPasa
    } else {
        Resultado::Pasa
    };
    let freno = if e.pulsos_f2 == 0 {
        Resultado::Nd
    } else if e.immune == 0 {
        Resultado::Pasa
    } else {
        Resultado::NoPasa
    };
    let ciclo = if !e.hubo_orden {
        Resultado::Nd
    } else if e.ciclo_ok {
        Resultado::Pasa
    } else {
        Resultado::NoPasa
    };
    let filas = vec![
        Fila {
            criterio: "CORRIDA_F2",
            resultado: corrida,
            cifra: format!(
                "pulso_f2={} pulso_f1={} cortadas={} lineas_cartera={}",
                e.pulsos_f2, e.pulsos_f1, e.cortadas, e.lineas_cartera
            ),
        },
        Fila {
            criterio: "FRENO",
            resultado: freno,
            cifra: if e.immune == 0 {
                "immune_trigger=0".to_string()
            } else {
                format!(
                    "immune_trigger={} primero_ts={}",
                    e.immune,
                    e.primer_immune_ts
                        .map_or("N/D".to_string(), |t| t.to_string())
                )
            },
        },
        Fila {
            criterio: "CICLO_ORDEN",
            resultado: ciclo,
            cifra: format!(
                "ordenes={} ciclo_cerrado={}",
                e.ordenes,
                if e.ciclo_ok { "si" } else { "no" }
            ),
        },
        Fila {
            criterio: "RECHAZO_3A",
            resultado: Resultado::Nd,
            cifra: FUERA_DE_LOG.to_string(),
        },
        Fila {
            criterio: "MAINNET_LECTURA",
            resultado: Resultado::Nd,
            cifra: FUERA_DE_LOG.to_string(),
        },
    ];
    filas
}

fn codigo_salida(filas: &[Fila]) -> i32 {
    let medidas = ["CORRIDA_F2", "FRENO", "CICLO_ORDEN"];
    let mut pasa = 0u32;
    let mut no_pasa = 0u32;
    let mut nd = 0u32;
    for f in filas {
        match f.resultado {
            Resultado::Pasa => pasa += 1,
            Resultado::NoPasa => no_pasa += 1,
            Resultado::Nd => nd += 1,
        }
    }
    let tres_pasan = medidas.iter().all(|c| {
        filas
            .iter()
            .any(|f| f.criterio == *c && f.resultado == Resultado::Pasa)
    });
    let promocion = if tres_pasan {
        "CANDIDATA_F3"
    } else {
        "RETENER_F2"
    };
    let codigo = if tres_pasan { 0 } else { 1 };
    println!("EVALUADOR F2 PASA={pasa} NO_PASA={no_pasa} N/D={nd} promocion={promocion}");
    codigo
}

fn main() -> ExitCode {
    let Some(ruta) = env::args().nth(1) else {
        eprintln!("uso: evaluar_cartera_f2 <log>");
        return ExitCode::from(2);
    };
    let archivo = match File::open(&ruta) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("no se puede leer {ruta}: {e}");
            return ExitCode::from(2);
        }
    };
    let lector = BufReader::new(archivo);
    let filas = match evaluar(lector) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error leyendo {ruta}: {e}");
            return ExitCode::from(2);
        }
    };
    let mut salida = io::stdout().lock();
    let _ = writeln!(salida, "criterio\tresultado\tcifra");
    for f in &filas {
        let _ = writeln!(
            salida,
            "{}\t{}\t{}",
            f.criterio,
            f.resultado.texto(),
            f.cifra
        );
    }
    drop(salida);
    ExitCode::from(codigo_salida(&filas) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn filas_de(texto: &str) -> Vec<Fila> {
        evaluar(Cursor::new(texto.as_bytes())).expect("lector de prueba")
    }

    fn resultado<'a>(filas: &'a [Fila], criterio: &str) -> &'a Resultado {
        &filas
            .iter()
            .find(|f| f.criterio == criterio)
            .expect("fila ausente")
            .resultado
    }

    fn pulso_f2(ts: u64) -> String {
        format!(
            "[ts={ts}] [CARTERA] 60 s · mando=FRENO_CARTERA_F2 estado=COMPLETA · eq=100 saldo=90 libre=80 usdt=90 otros=5 upnl=5 · trading=1 reval=0 flujo=0 · div_ws_rest=N/D div_srv=0.1"
        )
    }

    const OPERATIVA_OK: &str =
        "[ts=50] [CARTERA] operativa 60 s saldo_operable=100.00000000 margen_largo=50.00000000 margen_corto=50.00000000";

    // Corrida buena: 100 pulsos F2, sin F1, sin cortadas, un ciclo completo.
    #[test]
    fn corrida_buena_tres_pasa() {
        let mut log = String::from(OPERATIVA_OK);
        log.push('\n');
        log.push_str("[ts=60] DEMO_TEL event=ORDER_SEND tipo=INTENTO ts=60 symbol=BTCUSDT is_long=true qty=1.000000 client_order_id=c1 lev=10 route=HEDGE\n");
        log.push_str("[ts=61] DEMO_TEL event=FILL ts=61 symbol=BTCUSDT side=BUY price=100.000000 qty=1.000000 cum_qty=1.000000 client_order_id=c1 trade_id=1 is_maker=false status=Filled\n");
        log.push_str("[ts=62] DEMO_TEL event=FILL ts=62 symbol=BTCUSDT side=SELL price=101.000000 qty=1.000000 cum_qty=1.000000 client_order_id=c2 trade_id=2 is_maker=false status=Filled\n");
        for i in 0..100u64 {
            log.push_str(&pulso_f2(100 + i));
            log.push('\n');
        }
        let filas = filas_de(&log);
        assert_eq!(filas.len(), 5);
        assert_eq!(*resultado(&filas, "CORRIDA_F2"), Resultado::Pasa);
        assert_eq!(*resultado(&filas, "FRENO"), Resultado::Pasa);
        assert_eq!(*resultado(&filas, "CICLO_ORDEN"), Resultado::Pasa);
        assert_eq!(codigo_salida(&filas), 0);
    }

    // Una ventana con mando=USDT_F1 dentro de la corrida F2: NO PASA.
    #[test]
    fn ventana_f1_rompe_corrida() {
        let mut log = String::new();
        for i in 0..100u64 {
            log.push_str(&pulso_f2(i));
            log.push('\n');
        }
        log.push_str("[ts=200] [CARTERA] 60 s · mando=USDT_F1 estado=COMPLETA · eq=1 saldo=1 libre=1 usdt=1 otros=1 upnl=1 · trading=1 reval=0 flujo=0 · div_ws_rest=N/D div_srv=0.1\n");
        let filas = filas_de(&log);
        assert_eq!(*resultado(&filas, "CORRIDA_F2"), Resultado::NoPasa);
        assert_eq!(codigo_salida(&filas), 1);
    }

    // Operativa cortada (falta margen_corto): cuenta como cortada, NO PASA.
    #[test]
    fn operativa_cortada_rompe_corrida() {
        let mut log = String::new();
        for i in 0..100u64 {
            log.push_str(&pulso_f2(i));
            log.push('\n');
        }
        log.push_str("[ts=300] [CARTERA] operativa 60 s saldo_operable=10.00000000 margen_largo=5.00000000\n");
        let filas = filas_de(&log);
        assert_eq!(*resultado(&filas, "CORRIDA_F2"), Resultado::NoPasa);
        assert_eq!(codigo_salida(&filas), 1);
    }

    // IMMUNE_TRIGGER presente: FRENO NO PASA con cifra de conteo y primer ts.
    #[test]
    fn immune_trigger_freno_no_pasa() {
        let mut log = String::new();
        for i in 0..100u64 {
            log.push_str(&pulso_f2(i));
            log.push('\n');
        }
        log.push_str("[ts=777] [CARTERA] IMMUNE_TRIGGER origen=EQUITY_CARTERA pnl_trading=1.00000000 reval_colateral=0.00000000 flujo_externo=0.00000000\n");
        let filas = filas_de(&log);
        assert_eq!(*resultado(&filas, "FRENO"), Resultado::NoPasa);
        let cifra = &filas.iter().find(|f| f.criterio == "FRENO").unwrap().cifra;
        assert!(cifra.contains("immune_trigger=1") && cifra.contains("primero_ts=777"));
        assert_eq!(codigo_salida(&filas), 1);
    }

    // Orden enviada y con fill de entrada, pero sin fill de salida: NO PASA.
    #[test]
    fn orden_sin_cierre_no_pasa() {
        let mut log = String::from(OPERATIVA_OK);
        log.push('\n');
        log.push_str("[ts=60] DEMO_TEL event=ORDER_SEND tipo=INTENTO ts=60 symbol=BTCUSDT is_long=true qty=1.000000 client_order_id=c1 lev=10 route=HEDGE\n");
        log.push_str("[ts=61] DEMO_TEL event=FILL ts=61 symbol=BTCUSDT side=BUY price=100.000000 qty=1.000000 cum_qty=1.000000 client_order_id=c1 trade_id=1 is_maker=false status=Filled\n");
        for i in 0..100u64 {
            log.push_str(&pulso_f2(100 + i));
            log.push('\n');
        }
        let filas = filas_de(&log);
        assert_eq!(*resultado(&filas, "CICLO_ORDEN"), Resultado::NoPasa);
        assert_eq!(codigo_salida(&filas), 1);
    }

    // Sin lineas de cartera: CORRIDA_F2 N/D (no cuenta como aprobada).
    #[test]
    fn sin_cartera_es_nd() {
        let log = "linea suelta\nDEMO_TEL event=ORDER_SEND tipo=INTENTO ts=1 symbol=X is_long=true qty=1 client_order_id=c\n";
        let filas = filas_de(log);
        assert_eq!(*resultado(&filas, "CORRIDA_F2"), Resultado::Nd);
        assert_eq!(*resultado(&filas, "CICLO_ORDEN"), Resultado::NoPasa);
        assert_eq!(*resultado(&filas, "FRENO"), Resultado::Nd);
        assert_eq!(codigo_salida(&filas), 1);
    }

    // Una linea [CARTERA] que llega al tope del escritor esta cortada, con [ts=N] delante o sin el.
    #[test]
    fn linea_al_tope_cuenta_como_cortada() {
        for prefijo in ["", "[ts=1] "] {
            let log = format!("{prefijo}[CARTERA] 60 s {}\n", "x".repeat(600));
            let filas = filas_de(&log);
            assert!(filas[0].cifra.contains("cortadas="), "{}", filas[0].cifra);
            assert!(!filas[0].cifra.contains("cortadas=0"), "{}", filas[0].cifra);
        }
    }

    // Un ciclo de otra orden no cierra la nuestra si nunca se llenó.
    #[test]
    fn el_ciclo_de_otra_orden_no_cuenta() {
        let fill = |lado: &str| {
            format!("DEMO_TEL event=FILL ts=61 symbol=BTCUSDT side={lado} price=1.0 qty=1.000000 cum_qty=1.000000 client_order_id=otra trade_id=1 is_maker=false status=Filled\n")
        };
        let log = format!(
            "{OPERATIVA_OK}\nDEMO_TEL event=ORDER_SEND tipo=INTENTO ts=60 symbol=BTCUSDT is_long=true qty=1.000000 client_order_id=c1 lev=10 route=HEDGE\n{}{}",
            fill("BUY"),
            fill("SELL")
        );
        assert_eq!(
            *resultado(&filas_de(&log), "CICLO_ORDEN"),
            Resultado::NoPasa
        );
    }
}
