// Medidor de F2: dice si una corrida cumple los criterios 1 a 3 del paso a F3.
// Un solo archivo, solo biblioteca estandar. Uso: evaluar_cartera_f2 <log>
// El log es el stdout entero del motor (sin TG_LOG_FILE: con el, los FILL van a otro archivo).
// Lee linea a linea (prefijo opcional "[ts=N] "), no guarda el log entero.
// Criterios de diseno_cartera.txt:368-374 (F2 -> F3, criterios 1 a 3 medibles en log).
// La validez de DEMO_TEL (validar_tel) la da report_demo_run, aparte.

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::process::ExitCode;

// crates/telemetry-server/src/macros.rs:10 (via evaluar_cartera_f1.rs:16): la linea
// de telemetria queda acotada a 512 bytes; una linea [CARTERA] mas larga esta cortada.
const MAX_LOG_LEN: usize = 512;
const TOPE_LINEA: usize = MAX_LOG_LEN + b"\r\n".len();
// Al cortar, el escritor no parte un caracter de 4 bytes: una linea cortada mide de 509 a 512.
const MIN_CORTADA: usize = MAX_LOG_LEN - 3;
// Los pulsos van cada 60 s: mas de dos minutos entre dos es una ventana perdida.
const MAX_HUECO_MS: u64 = 120_000;
const MIN_PULSOS_F2: u64 = 100; // diseno_cartera.txt:361 (>=100 ventanas de 60 s)
                                // qty viaja como texto decimal con 6 decimales ("qty={:.6}"). La tolerancia absorbe
                                // el redondeo de parseo f64 y el de la sexta decimal sin admitir descuadres reales:
                                // dos fills opuestos de igual cantidad dan suma exactamente 0 en IEEE-754.
const TOL_SUMATORIO_QTY: f64 = 1e-9;

const PULSO: &str = "[CARTERA] 60 s";
const OPERATIVA: &str = "[CARTERA] operativa 60 s";
const ARRANQUE: &str = "[CARTERA] arranque modo=";
const IMMUNE: &str = "[CARTERA] IMMUNE_TRIGGER";
const IMMUNE_TEL: &str = "DEMO_TEL event=IMMUNE_TRIGGER"; // todo disparo; el de arriba, solo por capital
const RECONEXION: &str = "[UDS] Reconectado";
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

#[derive(Default)]
struct Abierta {
    qty: f64,
    // La orden se envio con saldo operable y margen de su lado en la ultima operativa.
    con_margen: bool,
}

#[derive(Default)]
struct Estado {
    lineas_cartera: u64,
    arranques: u64,
    pulsos_f2: u64,
    pulsos_f1: u64,
    ultimo_pulso_ms: Option<u64>,
    mayor_hueco_ms: u64,
    cortadas: u64,
    immune_capital: u64,
    immune_tel: u64,
    primer_immune_ts: Option<u64>,
    reconexiones: u64,
    ordenes: u64,
    ciclo_ok: bool,
    // Lado -> la ULTIMA operativa 60 s traia saldo_operable y margen > 0.
    operativa_ok: HashMap<Lado, bool>,
    // client_order_id de cada entrada enviada -> lado y si tenia margen.
    entradas: HashMap<String, (Lado, bool)>,
    abiertas: HashMap<(String, Lado), Abierta>,
}

impl Estado {
    fn observar(&mut self, linea: &str) {
        let (texto, ts) = prefijo_ts(linea);
        if texto.starts_with("[CARTERA]") {
            self.lineas_cartera += 1;
        }
        if texto.starts_with(ARRANQUE) {
            self.arranques += 1;
        } else if let Some(resto) = texto.strip_prefix(PULSO) {
            if resto.split_whitespace().any(|t| t == MANDO_F2) {
                self.pulsos_f2 += 1;
            } else if resto.split_whitespace().any(|t| t == MANDO_F1) {
                self.pulsos_f1 += 1;
            }
            if let (Some(antes), Some(ahora)) = (self.ultimo_pulso_ms, ts) {
                self.mayor_hueco_ms = self.mayor_hueco_ms.max(ahora.abs_diff(antes));
            }
            self.ultimo_pulso_ms = ts.or(self.ultimo_pulso_ms);
        } else if let Some(resto) = texto.strip_prefix(OPERATIVA) {
            if operativa_cortada(resto) {
                self.cortadas += 1;
                return;
            }
            let campos = Campos(resto);
            let mayor_que_0 = |clave| campos.numero(clave).is_some_and(|v| v > 0.0);
            for (lado, clave) in [(Lado::Largo, "margen_largo"), (Lado::Corto, "margen_corto")] {
                self.operativa_ok
                    .insert(lado, mayor_que_0("saldo_operable") && mayor_que_0(clave));
            }
        } else if texto.starts_with(IMMUNE) || texto.starts_with(IMMUNE_TEL) {
            if texto.starts_with(IMMUNE) {
                self.immune_capital += 1;
            } else {
                self.immune_tel += 1;
            }
            self.primer_immune_ts = self.primer_immune_ts.or(ts);
        } else if texto.contains(RECONEXION) {
            self.reconexiones += u64::from(self.pulsos_f2 > 0);
        } else if let Some(resto) = texto.strip_prefix(ORDER_SEND) {
            self.ordenes += 1;
            if self.orden_enviada(&Campos(resto)).is_none() {
                self.cortadas += 1;
            }
        } else if let Some(resto) = texto.strip_prefix(FILL) {
            if self.ejecucion(&Campos(resto)).is_none() {
                self.cortadas += 1;
            }
        }
    }

    fn orden_enviada(&mut self, campos: &Campos) -> Option<()> {
        let lado = match campos.valor("is_long")? {
            "true" => Lado::Largo,
            "false" => Lado::Corto,
            _ => return None,
        };
        let con_margen = self.operativa_ok.get(&lado).copied().unwrap_or(false);
        self.entradas.insert(
            campos.valor("client_order_id")?.to_string(),
            (lado, con_margen),
        );
        Some(())
    }

    // El FILL no dice positionSide y en HEDGE conviven un largo y un corto del mismo simbolo. Si su
    // client_order_id es el de una entrada, abre; si no, SELL cierra el largo y BUY cierra el corto.
    fn ejecucion(&mut self, campos: &Campos) -> Option<()> {
        let simbolo = campos.valor("symbol")?.to_string();
        let qty = campos.numero("qty").filter(|q| *q > 0.0)?;
        let compra = match campos.valor("side")? {
            "BUY" => true,
            "SELL" => false,
            _ => return None,
        };
        if let Some((lado, con_margen)) = campos
            .valor("client_order_id")
            .and_then(|id| self.entradas.get(id))
        {
            let a = self.abiertas.entry((simbolo, *lado)).or_default();
            a.qty += qty;
            a.con_margen |= *con_margen;
            return Some(());
        }
        let lado = if compra { Lado::Corto } else { Lado::Largo };
        // Lo que no abrio esta corrida (una posicion heredada) no cuenta como ciclo.
        if let Some(a) = self.abiertas.get_mut(&(simbolo.clone(), lado)) {
            a.qty -= qty;
            if a.qty <= TOL_SUMATORIO_QTY {
                self.ciclo_ok |= a.con_margen && a.qty >= -TOL_SUMATORIO_QTY;
                self.abiertas.remove(&(simbolo, lado));
            }
        }
        Some(())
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
        let entera = datos.ends_with(b"\n");
        let larga = !entera && n == TOPE_LINEA;
        if larga {
            lector.skip_until(b'\n')?;
        }
        let texto = datos.strip_suffix(b"\n").unwrap_or(&datos);
        let texto = texto.strip_suffix(b"\r").unwrap_or(texto);
        let con_perdida = String::from_utf8_lossy(texto);
        let contenido = prefijo_ts(&con_perdida).0;
        let del_medidor = contenido.starts_with("[CARTERA]") || contenido.starts_with("DEMO_TEL");
        if larga || (del_medidor && texto.len() >= MIN_CORTADA) {
            estado.cortadas += u64::from(del_medidor);
            continue;
        }
        match std::str::from_utf8(texto) {
            Ok(linea) if entera => estado.observar(linea),
            // El archivo acaba a mitad de linea, o una linea danada que podia ser un FILL.
            _ => estado.cortadas += 1,
        }
    }
    Ok(filas(&estado))
}

fn filas(e: &Estado) -> Vec<Fila> {
    let corrida = if e.lineas_cartera == 0 {
        Resultado::Nd
    } else if e.pulsos_f1 > 0
        || e.cortadas > 0
        || e.pulsos_f2 < MIN_PULSOS_F2
        || e.arranques != 1
        || e.mayor_hueco_ms > MAX_HUECO_MS
    {
        Resultado::NoPasa
    } else {
        Resultado::Pasa
    };
    let immune = e.immune_tel.max(e.immune_capital);
    let freno = if e.pulsos_f2 == 0 {
        Resultado::Nd
    } else if immune > 0 {
        Resultado::NoPasa
    } else if e.reconexiones == 0 {
        // El criterio pide 0 disparos CON cortes por medio: sin ninguno no se ha probado.
        Resultado::Nd
    } else {
        Resultado::Pasa
    };
    let ciclo = if e.ordenes == 0 {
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
                "pulso_f2={} pulso_f1={} cortadas={} arranques={} mayor_hueco_ms={}",
                e.pulsos_f2, e.pulsos_f1, e.cortadas, e.arranques, e.mayor_hueco_ms
            ),
        },
        Fila {
            criterio: "FRENO",
            resultado: freno,
            cifra: format!(
                "immune_trigger={immune} primero_ts={} reconexiones={}",
                e.primer_immune_ts
                    .map_or("N/D".to_string(), |t| t.to_string()),
                e.reconexiones
            ),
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

    const ARR: &str = "[ts=40] [CARTERA] arranque modo=multi estado=INCOMPLETA mando=FRENO_CARTERA_F2 activos_act=3 elegibles=3\n";
    const RECON: &str = "🔄 [UDS] Reconectado — reconciliation pendiente\n";

    fn pulsos(n: u64) -> String {
        (1..=n).map(|i| pulso_f2(i * 60_000) + "\n").collect()
    }

    fn envio(id: &str, largo: bool) -> String {
        format!("[ts=60] DEMO_TEL event=ORDER_SEND tipo=INTENTO ts=60 symbol=BTCUSDT is_long={largo} qty=1.000000 client_order_id={id} lev=10 route=Market\n")
    }

    fn fill(lado: &str, qty: &str, id: &str) -> String {
        format!("DEMO_TEL event=FILL ts=61 symbol=BTCUSDT side={lado} price=100.000000 qty={qty} cum_qty={qty} client_order_id={id} trade_id=1 is_maker=false status=Filled\n")
    }

    // Lo que dice de cada criterio un log con una corrida F2 sana y `extra` en medio.
    fn tres(extra: &str) -> [Resultado; 3] {
        let f = filas_de(&format!(
            "{ARR}{OPERATIVA_OK}\n{}{RECON}{extra}",
            pulsos(100)
        ));
        ["CORRIDA_F2", "FRENO", "CICLO_ORDEN"].map(|c| *resultado(&f, c))
    }

    const OPERATIVA_OK: &str =
        "[ts=50] [CARTERA] operativa 60 s saldo_operable=100.00000000 margen_largo=50.00000000 margen_corto=50.00000000";

    // Corrida buena: 100 pulsos F2, sin F1, sin cortadas, un ciclo completo.
    #[test]
    fn corrida_buena_tres_pasa() {
        let mut log = format!("{ARR}{OPERATIVA_OK}\n");
        log.push_str("[ts=60] DEMO_TEL event=ORDER_SEND tipo=INTENTO ts=60 symbol=BTCUSDT is_long=true qty=1.000000 client_order_id=c1 lev=10 route=HEDGE\n");
        log.push_str("[ts=61] DEMO_TEL event=FILL ts=61 symbol=BTCUSDT side=BUY price=100.000000 qty=1.000000 cum_qty=1.000000 client_order_id=c1 trade_id=1 is_maker=false status=Filled\n");
        log.push_str("[ts=62] DEMO_TEL event=FILL ts=62 symbol=BTCUSDT side=SELL price=101.000000 qty=1.000000 cum_qty=1.000000 client_order_id=c2 trade_id=2 is_maker=false status=Filled\n");
        for i in 0..100u64 {
            log.push_str(&pulso_f2(100 + i));
            log.push('\n');
        }
        log.push_str(RECON);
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
        let f1 = "[ts=6060000] [CARTERA] 60 s · mando=USDT_F1 estado=COMPLETA · eq=1\n";
        assert_eq!(tres(f1)[0], Resultado::NoPasa);
    }

    // Operativa cortada (falta margen_corto): cuenta como cortada, NO PASA.
    #[test]
    fn operativa_cortada_rompe_corrida() {
        let cortada = "[ts=300] [CARTERA] operativa 60 s saldo_operable=10.00000000 margen_largo=5.00000000\n";
        assert_eq!(tres(cortada)[0], Resultado::NoPasa);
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
        let abre = envio("c1", true) + &fill("BUY", "1.000000", "c1");
        assert_eq!(tres(&abre)[2], Resultado::NoPasa);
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
        // Tambien si pasa del tope: el resto de esa linea no se lee como otra.
        for prefijo in ["", "[ts=1] "] {
            let larga = format!("{prefijo}[CARTERA] 60 s {}\n", "ñ".repeat(600));
            assert_eq!(tres(&larga)[0], Resultado::NoPasa);
        }
        let ajena = format!("🧬 otra linea {}{ARR}", "x".repeat(498));
        assert_eq!(tres(&ajena)[0], Resultado::Pasa);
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

    #[test]
    fn hedge_abrir_los_dos_lados_no_es_un_ciclo() {
        use Resultado::{NoPasa, Pasa};
        let abre = envio("c1", true) + &fill("BUY", "1.000000", "c1");
        let corto = envio("c2", false) + &fill("SELL", "1.000000", "c2");
        assert_eq!(tres(&format!("{abre}{corto}")), [Pasa, Pasa, NoPasa]);
        // Cerrar despues cualquiera de los dos si lo es.
        for cierre in [fill("SELL", "1.000000", "x"), fill("BUY", "1.000000", "x")] {
            assert_eq!(tres(&format!("{abre}{corto}{cierre}")), [Pasa, Pasa, Pasa]);
        }
        // Un cierre por partes cuenta al llegar a cero; uno mayor que lo abierto, no.
        let media = fill("SELL", "0.500000", "x");
        assert_eq!(tres(&format!("{abre}{media}"))[2], NoPasa);
        assert_eq!(tres(&format!("{abre}{media}{media}"))[2], Pasa);
        assert_eq!(
            tres(&format!("{abre}{}", fill("SELL", "2.000000", "x")))[2],
            NoPasa
        );
        // Cerrar un corto heredado no cierra el largo que sigue abierto.
        assert_eq!(
            tres(&format!("{abre}{}", fill("BUY", "1.000000", "x")))[2],
            NoPasa
        );
        // La posicion heredada de otra corrida tampoco.
        assert_eq!(
            tres(&format!(
                "{}{}",
                envio("c1", true),
                fill("SELL", "1.000000", "x")
            ))[2],
            NoPasa
        );
    }

    #[test]
    fn solo_cuenta_el_margen_de_la_ultima_operativa() {
        let sin = "[ts=55] [CARTERA] operativa 60 s saldo_operable=100.00000000 margen_largo=0.00000000 margen_corto=50.00000000\n";
        let ciclo =
            envio("c1", true) + &fill("BUY", "1.000000", "c1") + &fill("SELL", "1.000000", "x");
        assert_eq!(tres(&ciclo)[2], Resultado::Pasa);
        assert_eq!(tres(&format!("{sin}{ciclo}"))[2], Resultado::NoPasa);
    }

    #[test]
    fn un_log_cortado_pegado_o_con_huecos_no_es_una_corrida() {
        use Resultado::{NoPasa, Pasa};
        assert_eq!(tres("")[0], Pasa);
        let p = |extra: &str| tres(extra)[0];
        assert_eq!(
            p("[ts=6060000] [CARTERA] 60 s · mando=FRENO_CARTERA_F2 estado=COMP"),
            NoPasa
        );
        assert_eq!(p(ARR), NoPasa);
        // Un fallo pasajero de la lectura inicial no es un segundo arranque.
        assert_eq!(
            p("[ts=1] [CARTERA] arranque pendiente: sin respuesta\n"),
            Pasa
        );
        assert_eq!(p(&(pulso_f2(100 * 60_000 + 120_000) + "\n")), Pasa);
        assert_eq!(p(&(pulso_f2(100 * 60_000 + 120_001) + "\n")), NoPasa);
        let ancha = |n: usize| {
            let base = "[ts=6060000] [CARTERA] 60 s · mando=FRENO_CARTERA_F2 relleno=";
            format!("{base}{}\n", "x".repeat(n - base.len()))
        };
        assert_eq!(
            (p(&ancha(508)), p(&ancha(509)), p(&ancha(512))),
            (Pasa, NoPasa, NoPasa)
        );
        let sin_arranque = filas_de(&format!("{OPERATIVA_OK}\n{}", pulsos(100)));
        assert_eq!(*resultado(&sin_arranque, "CORRIDA_F2"), NoPasa);
        // Un FILL danado puede ser el que falta para cuadrar.
        let mut log = format!("{ARR}{}", pulsos(100)).into_bytes();
        log.extend_from_slice(b"DEMO_TEL event=FILL ts=1 symbol=BTC\xff side=BUY\n");
        let f = evaluar(Cursor::new(log)).expect("lector de prueba");
        assert_eq!(*resultado(&f, "CORRIDA_F2"), NoPasa);
        assert_eq!(
            p("DEMO_TEL event=FILL ts=61 symbol=BTCUSDT side=BUY qty=nada\n"),
            NoPasa
        );
        assert_eq!(p("DEMO_TEL event=ORDER_SEND symbol=BTCUSDT\n"), NoPasa);
    }

    #[test]
    fn el_freno_cuenta_todo_disparo_y_exige_una_reconexion() {
        use Resultado::{Nd, NoPasa, Pasa};
        assert_eq!(tres("")[1], Pasa);
        let latencia =
            "[ts=9] DEMO_TEL event=IMMUNE_TRIGGER ts=9 motivo=LATENCIA lat_breach=true\n";
        assert_eq!(tres(latencia)[1], NoPasa);
        let f = filas_de(&format!("{ARR}{RECON}{}", pulsos(100)));
        assert_eq!(
            *resultado(&f, "FRENO"),
            Nd,
            "la reconexion del arranque no cuenta"
        );
    }
}
