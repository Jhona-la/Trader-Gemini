use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::ExitCode;
use std::time::Duration;

#[path = "evaluar_cartera_f1/r2.rs"]
mod r2;

const PERIODO_MS: u64 = Duration::from_secs(60).as_millis() as u64; // god_engine.rs:3922
const MIN_VENTANAS: u64 = 100; // diseno_cartera.txt:361
const MAX_DIVERGENCIAS_REST_WS: u64 = 0; // diseno_cartera.txt:362
const MIN_DENTRO_SRV_PCT: u128 = 99; // diseno_cartera.txt:363
const TOPE_INCOMPLETAS_PCT: u128 = 1; // diseno_cartera.txt:365
const PORCENTAJE: u128 = 100; // conversion de fraccion a porcentaje
const MAX_LOG_LEN: usize = 512; // crates/telemetry-server/src/macros.rs:10
const TOPE_LINEA: usize = MAX_LOG_LEN + b"\r\n".len();
const MEDIA_UNIDAD_FIJA: f64 = 0.5e-8; // god_engine.rs:9684, salida .8
                                       // Diecisiete cifras significativas restituyen todo f64 finito.
const DECIMALES_CONTROL: usize = 16; // cartera_f1_control/mod.rs:306
const DECIMALES_CIENTIFICA: i32 = 6; // god_engine.rs:9682, salida .6e

const PULSO: &str = "[CARTERA] 60 s ";
const EVENTO: &str = "DEMO_TEL event=CARTERA_UPDATE ";
const RESYNC: &str = "[CARTERA] cartera resincronizada por REST: ";
const VALIDAR_EXTERNAMENTE: &str = "Compuerta del integrador";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Estado {
    Completa,
    Incompleta,
}

impl Estado {
    fn leer(valor: &str) -> Option<Self> {
        match valor {
            "COMPLETA" => Some(Self::Completa),
            "INCOMPLETA" => Some(Self::Incompleta),
            _ => None,
        }
    }
}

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

    // None representa un campo ausente o invalido. Some(None) conserva el N/D.
    fn numero(&self, clave: &str) -> Option<Option<f64>> {
        let valor = self.valor(clave)?;
        if valor == "N/D" {
            return Some(None);
        }
        let numero = valor.parse::<f64>().ok()?;
        numero.is_finite().then_some(Some(numero))
    }

    fn positivo_o_cero(&self, clave: &str) -> Option<f64> {
        self.numero(clave).flatten().filter(|n| *n >= 0.0)
    }

    fn entero(&self, clave: &str) -> Option<Option<u64>> {
        let valor = self.valor(clave)?;
        if valor == "N/D" {
            return Some(None);
        }
        valor.parse().ok().map(Some)
    }
}

#[derive(Clone, Copy)]
struct Importe {
    valor: f64,
    media_unidad: f64,
}

fn importe(campos: &Campos<'_>, clave: &str) -> Option<Importe> {
    let valor = campos.numero(clave)??;
    let media_unidad = match campos.valor(clave)?.split_once('e') {
        Some((m, _))
            if m.split_once('.')
                .is_some_and(|(_, decimales)| decimales.len() == DECIMALES_CONTROL) =>
        {
            0.0
        }
        Some(_) if valor == 0.0 => 0.0,
        Some((_, exp)) => {
            let exp = exp.parse::<i32>().ok()?;
            0.5 * 10_f64.powi(exp.saturating_sub(DECIMALES_CIENTIFICA))
        }
        None => MEDIA_UNIDAD_FIJA,
    };
    media_unidad.is_finite().then_some(Importe {
        valor,
        media_unidad,
    })
}

impl Importe {
    fn incertidumbre(self) -> f64 {
        if self.media_unidad == 0.0 {
            0.0
        } else {
            self.media_unidad + f64::EPSILON * self.valor.abs()
        }
    }
}

#[derive(Clone, Copy)]
struct Muestra {
    // Equity menos cada uno de los acumulados de atribucion.
    importes: [Importe; 4],
    pasos: Option<u64>,
    tol_fp: Option<f64>,
}

impl Muestra {
    fn leer(campos: &Campos<'_>) -> Option<Self> {
        Some(Self {
            importes: [
                importe(campos, "eq")?,
                importe(campos, "trading")?,
                importe(campos, "reval")?,
                importe(campos, "flujo")?,
            ],
            pasos: campos.entero("num_pasos").flatten(),
            tol_fp: campos.positivo_o_cero("tol_fp"),
        })
    }

    fn residuo(self, base: Self) -> Option<(f64, f64)> {
        let mut deltas = self
            .importes
            .iter()
            .zip(&base.importes)
            .map(|(a, b)| a.valor - b.valor);
        let delta_equity = deltas.next()?;
        let error = delta_equity - deltas.sum::<f64>();
        let redondeo = self
            .importes
            .iter()
            .chain(&base.importes)
            .map(|i| i.media_unidad + f64::EPSILON * i.valor.abs())
            .sum::<f64>();
        (error.is_finite() && redondeo.is_finite()).then_some((error, redondeo))
    }

    fn cota(self, base: Self) -> Option<f64> {
        let pasos = self.pasos?.checked_sub(base.pasos?)?;
        let cota = self.tol_fp? * pasos as f64;
        cota.is_finite().then_some(cota)
    }
}

struct Ventana {
    ts: Option<u64>,
    estado: Estado,
    cierre: Option<Muestra>,
    rest_ws: Option<bool>,
    servidor: Option<bool>,
}

fn dentro_de_cota(error: f64, cota: f64, incertidumbre: f64) -> Option<bool> {
    if error + incertidumbre <= cota {
        Some(true)
    } else if error - incertidumbre > cota {
        Some(false)
    } else {
        None
    }
}

fn comparar(a: Option<Importe>, b: Option<Importe>, cota: Option<f64>) -> Option<bool> {
    let (a, b) = (a?, b?);
    dentro_de_cota(
        (a.valor - b.valor).abs(),
        cota?,
        a.incertidumbre() + b.incertidumbre(),
    )
}

impl Ventana {
    fn leer(texto: &str, ts: Option<u64>) -> Option<Self> {
        let campos = Campos(texto);
        if campos.valor("mando")? != "USDT_F1" {
            return None;
        }
        let estado = Estado::leer(campos.valor("estado")?)?;
        for clave in [
            "eq",
            "saldo",
            "libre",
            "usdt",
            "otros",
            "upnl",
            "trading",
            "reval",
            "flujo",
            "div_ws_rest",
            "div_srv",
        ] {
            let _ = campos.numero(clave)?;
        }

        // S8 no emite los operandos de comparacion. Se aceptan solo si
        // figuran juntos en el pulso, con la tolerancia en las mismas unidades.
        let rest_ws = comparar(
            importe(&campos, "equity_rest"),
            importe(&campos, "equity_ws"),
            campos.positivo_o_cero("tol_mov"),
        );
        let servidor = comparar(
            importe(&campos, "eq"),
            importe(&campos, "srv_margin"),
            campos.positivo_o_cero("tol_srv"),
        );
        let cierre = if estado == Estado::Completa {
            Muestra::leer(&campos)
        } else {
            None
        };
        Some(Self {
            ts,
            estado,
            cierre,
            rest_ws,
            servidor,
        })
    }
}

#[derive(Clone, Copy)]
enum Fuente {
    Rest,
    Ws,
}

struct Actualizacion {
    ts: u64,
    #[allow(dead_code)]
    era: Option<u64>,
    estado: Estado,
    fuente: Fuente,
}

impl Actualizacion {
    fn leer(texto: &str) -> Option<Self> {
        let campos = Campos(texto);
        let ts = campos.entero("ts")??;
        let estado = Estado::leer(campos.valor("estado_cartera")?)?;
        let fuente = match campos.valor("fuente")? {
            "REST" => Fuente::Rest,
            "WS" => Fuente::Ws,
            _ => return None,
        };
        for clave in [
            "equity_cartera",
            "saldo_cartera",
            "wallet_usdt",
            "otros_usdt",
            "total_upnl",
            "pnl_trading_acum",
            "reval_colateral_acum",
            "flujo_externo_acum",
            "div_srv_pct",
        ] {
            let _ = campos.numero(clave)?;
        }
        for clave in ["era", "socket", "marca_ms", "marca_idx_ms"] {
            let _ = campos.entero(clave)?;
        }
        Some(Self {
            ts,
            estado,
            fuente,
            era: campos.entero("era")?,
        })
    }
}

fn prefijo_ts(linea: &str) -> (&str, Option<u64>) {
    let linea = linea.trim_start().trim_start_matches('\u{feff}');
    if let Some((ts, texto)) = linea.strip_prefix("[ts=").and_then(|l| l.split_once(']')) {
        return (texto.trim_start(), ts.parse().ok());
    }
    (linea, None)
}

#[derive(Default)]
struct Comparaciones {
    dentro: u64,
    fuera: u64,
}

impl Comparaciones {
    fn registrar(&mut self, dentro: bool) {
        if dentro {
            self.dentro += 1;
        } else {
            self.fuera += 1;
        }
    }

    fn total(&self) -> u64 {
        self.dentro + self.fuera
    }
}

#[derive(Default)]
struct Cierre {
    base: Option<Muestra>,
    tramos: u64,
    completas_sin_muestra: u64,
    medidos: Comparaciones,
    mayor_residuo: Option<f64>,
    mayor_redondeo: f64,
    mayor_cota: Option<f64>,
}

impl Cierre {
    fn observar(&mut self, muestra: Muestra) {
        let Some(base) = self.base else {
            self.base = Some(muestra);
            return;
        };
        self.tramos += 1;
        let Some((error, redondeo)) = muestra.residuo(base) else {
            return;
        };
        let error = error.abs();
        self.mayor_residuo = Some(self.mayor_residuo.map_or(error, |prev| prev.max(error)));
        self.mayor_redondeo = self.mayor_redondeo.max(redondeo);
        if let Some(cota) = muestra.cota(base) {
            self.mayor_cota = Some(self.mayor_cota.map_or(cota, |prev| prev.max(cota)));
            // Si la cota cruza el intervalo de redondeo de stdout, queda N/D.
            if error + redondeo <= cota {
                self.medidos.registrar(true);
            } else if error - redondeo > cota {
                self.medidos.registrar(false);
            }
        }
    }
}

#[derive(Default)]
struct Estadisticas {
    ventanas: u64,
    incompletas: u64,
    invalidas: u64,
    sin_ts: u64,
    huecos_minimos: u64,
    saltos: u64,
    tiempos_no_crecientes: u64,
    intervalos_cortos: u64,
    ultimo_ts: Option<(u64, u64)>,
    no_reconocidas: u64,
    resync: u64,
    arranque: u64,
    updates_rest: u64,
    updates_ws: u64,
    updates_invalidos: u64,
    rest_ws: Comparaciones,
    servidor: Comparaciones,
    cierre: Cierre,
    pendiente: Option<Ventana>,
    control: r2::Control,
    evidencia: r2::Evidencia,
    arbol_probado: Option<String>,
}

impl Estadisticas {
    fn cerrar_pulso(&mut self, update: Option<Actualizacion>) {
        let Some(ventana) = self.pendiente.take() else {
            return;
        };
        self.ventanas += 1;
        if ventana.estado == Estado::Incompleta {
            self.incompletas += 1;
        }
        let update =
            update.filter(|ev| matches!(ev.fuente, Fuente::Ws) && ev.estado == ventana.estado);
        let ts = update.map(|ev| ev.ts).or(ventana.ts);
        if let Some(ts) = ts {
            if let Some((anterior, indice)) = self.ultimo_ts {
                if ts <= anterior {
                    self.tiempos_no_crecientes += 1;
                } else {
                    // El pulso usa elapsed() >= 60 s, con deriva del lazo.
                    // Solo son inequivocos los periodos completos sobrantes.
                    let intervalo = ts - anterior;
                    let esperados = self.ventanas - indice;
                    let periodos = intervalo / PERIODO_MS;
                    if periodos < esperados {
                        self.intervalos_cortos += 1;
                    }
                    let huecos = periodos.saturating_sub(esperados);
                    if huecos > 0 {
                        self.saltos += 1;
                        self.huecos_minimos = self.huecos_minimos.saturating_add(huecos);
                    }
                }
            }
            self.ultimo_ts = Some((ts, self.ventanas));
        } else {
            self.sin_ts += 1;
        }
        if let Some(dentro) = ventana.rest_ws {
            self.rest_ws.registrar(dentro);
        }
        if let Some(dentro) = ventana.servidor {
            self.servidor.registrar(dentro);
        }
        if let Some(muestra) = ventana.cierre {
            self.cierre.observar(muestra);
        } else if ventana.estado == Estado::Completa {
            self.cierre.completas_sin_muestra += 1;
        }
    }

    fn observar(&mut self, linea: &str, termina_en_lf: bool) {
        let (texto, ts) = prefijo_ts(linea.trim_end());
        if self.control.observar(texto, ts, termina_en_lf) {
            return;
        }
        if let Some(campos) = texto.strip_prefix(PULSO) {
            self.cerrar_pulso(None);
            self.pendiente = Ventana::leer(campos, ts);
            if self.pendiente.is_none() {
                self.invalidas += 1;
            }
        } else if let Some(campos) = texto.strip_prefix(EVENTO) {
            let update = Actualizacion::leer(campos);
            match update.as_ref().map(|e| e.fuente) {
                Some(Fuente::Rest) => self.updates_rest += 1,
                Some(Fuente::Ws) => {
                    self.updates_ws += 1;
                    self.cerrar_pulso(update);
                }
                None => self.updates_invalidos += 1,
            }
        } else if texto.contains(RESYNC) {
            self.resync += 1;
        } else if texto.starts_with("[CARTERA] arranque modo=") {
            self.cerrar_pulso(None);
            self.arranque += 1;
        } else if !texto.starts_with("[CARTERA] activo=") && !texto.starts_with("[CARTERA] total ")
        {
            self.no_reconocidas += 1;
        }
    }

    fn leer(mut lector: impl BufRead) -> io::Result<Self> {
        let mut datos = Vec::with_capacity(TOPE_LINEA);
        let mut estadisticas = Self::default();
        loop {
            datos.clear();
            let n = lector
                .by_ref()
                .take(TOPE_LINEA as u64)
                .read_until(b'\n', &mut datos)?;
            if n == 0 {
                break;
            }
            let termina_en_lf = datos.ends_with(b"\n");
            let truncada = n == TOPE_LINEA && !termina_en_lf;
            let texto = if truncada {
                datos.as_slice()
            } else {
                let texto = datos.strip_suffix(b"\n").unwrap_or(&datos);
                texto.strip_suffix(b"\r").unwrap_or(texto)
            };
            match std::str::from_utf8(texto) {
                Ok(linea) if !truncada && texto.len() <= MAX_LOG_LEN => {
                    estadisticas.observar(linea, termina_en_lf);
                }
                _ => {
                    estadisticas.no_reconocidas += 1;
                    estadisticas
                        .control
                        .observar_linea_corrupta(texto, truncada, &mut lector)?;
                }
            }
        }
        estadisticas.cerrar_pulso(None);
        Ok(estadisticas)
    }
}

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
    umbral: String,
    fuente: &'static str,
    nota: &'static str,
}

impl Fila {
    fn escribir(&self, salida: &mut impl Write) -> io::Result<()> {
        writeln!(
            salida,
            "{}\t{}\t{}\t{}\t{}\t{}",
            self.criterio,
            self.resultado.texto(),
            self.cifra,
            self.umbral,
            self.fuente,
            self.nota,
        )
    }
}

fn porcentaje(n: u64, total: u64) -> String {
    if total == 0 {
        return "N/D".into();
    }
    format!(
        "{:.6}% ({n}/{total})",
        n as f64 * PORCENTAJE as f64 / total as f64
    )
}

fn opcional(numero: Option<f64>) -> String {
    numero.map_or_else(|| "N/D".into(), |v| format!("{v:.12e}"))
}

impl Estadisticas {
    fn filas(&self) -> [Fila; 7] {
        let estabilidad = if self.ventanas < MIN_VENTANAS
            || self.huecos_minimos > 0
            || self.tiempos_no_crecientes > 0
            || self.invalidas > 0
            || self.arranque > 1
        {
            Resultado::NoPasa
        } else if self.sin_ts > 0 || self.intervalos_cortos > 0 {
            Resultado::Nd
        } else {
            Resultado::Pasa
        };

        let rest_ws = if self.rest_ws.total() == 0 {
            Resultado::Nd
        } else if self.rest_ws.fuera > MAX_DIVERGENCIAS_REST_WS {
            Resultado::NoPasa
        } else {
            Resultado::Pasa
        };

        let sin_dato_srv = self.ventanas - self.servidor.total();
        let meta_srv = u128::from(self.ventanas) * MIN_DENTRO_SRV_PCT;
        let dentro_srv = u128::from(self.servidor.dentro);
        let coherencia = if (dentro_srv + u128::from(sin_dato_srv)) * PORCENTAJE < meta_srv {
            Resultado::NoPasa
        } else {
            Resultado::Nd
        };

        let cierre = if self.cierre.medidos.fuera > 0 {
            Resultado::NoPasa
        } else if self.cierre.tramos > 0
            && self.cierre.medidos.dentro == self.cierre.tramos
            && self.cierre.completas_sin_muestra == 0
        {
            Resultado::Pasa
        } else {
            Resultado::Nd
        };

        let disponibilidad = if self.ventanas == 0 || self.resync > 0 {
            Resultado::Nd
        } else if u128::from(self.incompletas) * PORCENTAJE
            < u128::from(self.ventanas) * TOPE_INCOMPLETAS_PCT
        {
            Resultado::Pasa
        } else {
            Resultado::NoPasa
        };

        let mut filas = [
            Fila {
                criterio: "A_CONF",
                resultado: Resultado::Nd,
                cifra: "N/D".into(),
                umbral: "A-CONF-1 a A-CONF-8 documentados en capturas Testnet 4".into(),
                fuente: "diseno_cartera.txt:360",
                nota: VALIDAR_EXTERNAMENTE,
            },
            Fila {
                criterio: "VENTANAS_60S",
                resultado: estabilidad,
                cifra: format!(
                    "validas={} huecos_min={} saltos={} sin_ts={} invalidas={} ts_no_crecientes={} intervalos_cortos={} arranques={}",
                    self.ventanas,
                    self.huecos_minimos,
                    self.saltos,
                    self.sin_ts,
                    self.invalidas,
                    self.tiempos_no_crecientes,
                    self.intervalos_cortos,
                    self.arranque,
                ),
                umbral: format!(">={MIN_VENTANAS} ventanas continuas y 0 huecos"),
                fuente: "diseno_cartera.txt:361; src/bin/god_engine.rs:3922",
                nota: "La compuerta confirma apertura/cierre y reconexion controlada",
            },
            Fila {
                criterio: "REST_WS",
                resultado: rest_ws,
                cifra: format!(
                    "fuera={} parejas={} ventanas_sin_pareja={}",
                    self.rest_ws.fuera,
                    self.rest_ws.total(),
                    self.ventanas - self.rest_ws.total(),
                ),
                umbral: format!("<={MAX_DIVERGENCIAS_REST_WS} fuera de tol_mov"),
                fuente: "diseno_cartera.txt:362; src/bin/god_engine.rs:9891",
                nota: "S8 emite div_ws_rest=N/D. Se requieren equity_rest, equity_ws y tol_mov en el mismo pulso",
            },
            Fila {
                criterio: "TOTAL_MARGIN_BALANCE",
                resultado: coherencia,
                cifra: format!(
                    "dentro_comparables={} piso_dentro_total={} techo_dentro_total={} ventanas_sin_cota={sin_dato_srv}",
                    porcentaje(self.servidor.dentro, self.servidor.total()),
                    porcentaje(self.servidor.dentro, self.ventanas),
                    porcentaje(self.servidor.dentro + sin_dato_srv, self.ventanas),
                ),
                umbral: format!(">={MIN_DENTRO_SRV_PCT}% con abs(eq - totalMarginBalance) <= tol_srv"),
                fuente: "diseno_cartera.txt:363; src/bin/god_engine.rs:9743",
                nota: "Se requieren srv_margin y tol_srv por ventana. La compuerta verifica sesgo y buffers",
            },
            Fila {
                criterio: "CIERRE_CONTABLE",
                resultado: cierre,
                cifra: format!(
                    "residuo_max_stdout={} cota_redondeo_max={} cota_motor_max={} tramos={} decidibles={} fuera={} completas_sin_muestra={}",
                    opcional(self.cierre.mayor_residuo),
                    opcional(self.cierre.mayor_residuo.map(|_| self.cierre.mayor_redondeo)),
                    opcional(self.cierre.mayor_cota),
                    self.cierre.tramos,
                    self.cierre.medidos.total(),
                    self.cierre.medidos.fuera,
                    self.cierre.completas_sin_muestra,
                ),
                umbral: "abs(delta_equity - delta_trading - delta_reval - delta_flujo) <= tol_fp * delta_num_pasos".into(),
                fuente: "diseno_cartera.txt:364; crates/execution-engine/src/puente_cuenta.rs:2408,2461",
                nota: "Base en la primera ventana completa. S8 requiere que la compuerta coteje cota y pasos internos",
            },
            Fila {
                criterio: "INCOMPLETA",
                resultado: disponibilidad,
                cifra: porcentaje(self.incompletas, self.ventanas),
                umbral: format!("<{TOPE_INCOMPLETAS_PCT}% de ventanas"),
                fuente: "diseno_cartera.txt:365; crates/execution-engine/src/resincronizar_cuenta.rs:168",
                nota: "Tasa bruta. La compuerta verifica exclusiones inducidas y recuperacion <= Pausa::MAXIMA",
            },
            Fila {
                criterio: "CONTRATOS_F1",
                resultado: Resultado::Nd,
                cifra: "N/D".into(),
                umbral: "100% intactos y verdes, 0 archivos CAPITAL-UNICO modificados".into(),
                fuente: "diseno_cartera.txt:366",
                nota: VALIDAR_EXTERNAMENTE,
            },
        ];
        self.control
            .resumir(&self.evidencia, self.arbol_probado.as_deref(), &mut filas);
        filas
    }

    fn informar(&self, mut tsv: impl Write, mut resumen: impl Write) -> io::Result<ExitCode> {
        writeln!(
            tsv,
            "criterio\tresultado\tcifra\tumbral\tfuente_umbral\tnota"
        )?;
        let filas = self.filas();
        let mut pasan = 0;
        let mut fallan = 0;
        let mut nd = 0;
        for fila in &filas {
            fila.escribir(&mut tsv)?;
            match fila.resultado {
                Resultado::Pasa => pasan += 1,
                Resultado::NoPasa => fallan += 1,
                Resultado::Nd => nd += 1,
            }
        }
        let promocion = filas
            .iter()
            .filter(|fila| fila.criterio != "A_CONF")
            .all(|fila| fila.resultado == Resultado::Pasa);
        tsv.flush()?;
        writeln!(
            resumen,
            "EVALUADOR F1 PASA={pasan} NO_PASA={fallan} N/D={nd} ventanas={} no_reconocidas={} resincronizaciones={} updates_rest={} updates_ws={} updates_invalidos={} promocion={}",
            self.ventanas,
            self.no_reconocidas,
            self.resync,
            self.updates_rest,
            self.updates_ws,
            self.updates_invalidos,
            if promocion { "PENDIENTE_A_CONF" } else { "RETENER_F1" },
        )?;
        Ok(if promocion {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    }
}

fn ejecutar(
    mut args: impl Iterator<Item = std::ffi::OsString>,
    tsv: impl Write,
    resumen: impl Write,
) -> io::Result<ExitCode> {
    let uso = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Uso: evaluar_cartera_f1 <stdout-testnet> [--evidencia <ruta>] [--arbol-probado <git-tree>]",
        )
    };
    let ruta = args.next().ok_or_else(uso)?;
    let mut estadisticas = Estadisticas::leer(BufReader::new(File::open(ruta)?))?;
    let mut cargada = false;
    while let Some(opcion) = args.next() {
        let valor = args.next().ok_or_else(uso)?;
        if opcion == "--evidencia" && !cargada {
            estadisticas.evidencia = r2::Evidencia::leer(BufReader::new(File::open(valor)?))?;
            cargada = true;
        } else if opcion == "--arbol-probado" && estadisticas.arbol_probado.is_none() {
            estadisticas.arbol_probado = Some(valor.into_string().map_err(|_| uso())?);
        } else {
            return Err(uso());
        }
    }
    estadisticas.informar(tsv, resumen)
}

fn main() -> ExitCode {
    match ejecutar(
        env::args_os().skip(1),
        io::stdout().lock(),
        io::stderr().lock(),
    ) {
        Ok(codigo) => codigo,
        Err(error) => {
            let _ = writeln!(
                io::stderr().lock(),
                "EVALUADOR F1 error de uso o E/S: {error}"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Moldes de los emisores S8, incluidos separadores y nombres.
    fn pulso(estado: &str, eq: f64, trading: f64) -> String {
        format!(
            "[CARTERA] 60 s \u{b7} mando=USDT_F1 estado={estado} \u{b7} eq={eq} saldo=95 libre=90 usdt=90 otros=5 upnl=5 \u{b7} trading={trading} reval=0 flujo=0 \u{b7} div_ws_rest=N/D div_srv=0.1"
        )
    }

    fn update(ts: u64, estado: &str, fuente: &str, eq: f64, trading: f64) -> String {
        format!(
            "DEMO_TEL event=CARTERA_UPDATE ts={ts} equity_cartera={eq} saldo_cartera=95 wallet_usdt=90 otros_usdt=5 total_upnl=5 pnl_trading_acum={trading} reval_colateral_acum=0 flujo_externo_acum=0 estado_cartera={estado} fuente={fuente} era=3 socket=7 marca_ms=N/D marca_idx_ms=N/D div_srv_pct=0.1"
        )
    }

    fn log(n: u64, n_incompletas: u64, extras: bool, diverge: bool) -> String {
        let mut texto = String::new();
        for i in 0..n {
            let estado = if i < n_incompletas {
                "INCOMPLETA"
            } else {
                "COMPLETA"
            };
            let delta = i as f64;
            let eq = 100.0 + delta;
            let linea = pulso(estado, eq, delta);
            texto.push_str(&linea);
            if extras {
                let ws = if diverge && i == 0 { eq + 1.0 } else { eq };
                texto.push_str(&format!(
                    " equity_rest={eq} equity_ws={ws} tol_mov=0.01 srv_margin={eq} tol_srv=0.01 tol_fp=0.000001 num_pasos={i}"
                ));
            }
            texto.push('\n');
            texto.push_str(&update(
                1_794_494_600_000 + i * PERIODO_MS,
                estado,
                "WS",
                eq,
                delta,
            ));
            texto.push('\n');
        }
        texto
    }

    fn medir(texto: &str) -> io::Result<Estadisticas> {
        Estadisticas::leer(texto.as_bytes())
    }

    fn dictamen(datos: &Estadisticas, criterio: &str) -> Option<Resultado> {
        datos
            .filas()
            .into_iter()
            .find(|f| f.criterio == criterio)
            .map(|f| f.resultado)
    }

    #[test]
    fn s8_conserva_diagnosticos_y_retiene_f1() -> io::Result<()> {
        let datos = medir(&log(MIN_VENTANAS, 0, false, false))?;
        let mut tsv = Vec::new();
        let mut resumen = Vec::new();
        assert_eq!(datos.informar(&mut tsv, &mut resumen)?, ExitCode::FAILURE);
        assert_eq!(dictamen(&datos, "VENTANAS_60S"), Some(Resultado::Nd));
        assert_eq!(dictamen(&datos, "INCOMPLETA"), Some(Resultado::Nd));
        assert_eq!(dictamen(&datos, "REST_WS"), Some(Resultado::Nd));
        assert_eq!(
            dictamen(&datos, "TOTAL_MARGIN_BALANCE"),
            Some(Resultado::Nd)
        );
        assert_eq!(dictamen(&datos, "CIERRE_CONTABLE"), Some(Resultado::Nd));
        assert_eq!(datos.cierre.mayor_residuo, Some(0.0));
        assert!(String::from_utf8_lossy(&resumen).contains("promocion=RETENER_F1"));
        Ok(())
    }

    #[test]
    fn paridad_y_cierre_historicos_son_diagnosticos() -> io::Result<()> {
        let datos = medir(&log(MIN_VENTANAS, 0, true, false))?;
        for criterio in ["REST_WS", "CIERRE_CONTABLE"] {
            assert_eq!(dictamen(&datos, criterio), Some(Resultado::Nd));
        }
        assert_eq!(
            dictamen(&datos, "TOTAL_MARGIN_BALANCE"),
            Some(Resultado::Nd)
        );
        Ok(())
    }

    #[test]
    fn rechaza_divergencia_rest_ws() -> io::Result<()> {
        let datos = medir(&log(MIN_VENTANAS, 0, true, true))?;
        assert_eq!(datos.rest_ws.fuera, 1);
        assert_eq!(dictamen(&datos, "REST_WS"), Some(Resultado::NoPasa));
        assert_eq!(datos.informar(io::sink(), io::sink())?, ExitCode::FAILURE);
        Ok(())
    }

    #[test]
    fn distingue_umbral_servidor_y_rechaza_cierre_fuera_de_cota() -> io::Result<()> {
        let al_limite = log(MIN_VENTANAS, 0, true, false).replacen(
            "srv_margin=100 tol_srv=",
            "srv_margin=110 tol_srv=",
            1,
        );
        let datos = medir(&al_limite)?;
        assert_eq!(datos.servidor.dentro, MIN_VENTANAS - 1);
        assert_eq!(
            dictamen(&datos, "TOTAL_MARGIN_BALANCE"),
            Some(Resultado::Nd)
        );

        let fuera = al_limite
            .replacen("srv_margin=101 tol_srv=", "srv_margin=110 tol_srv=", 1)
            .replacen("trading=1 reval=0", "trading=9 reval=0", 1);
        let datos = medir(&fuera)?;
        assert_eq!(datos.servidor.fuera, 2);
        assert_eq!(datos.cierre.medidos.fuera, 1);
        assert_eq!(
            dictamen(&datos, "TOTAL_MARGIN_BALANCE"),
            Some(Resultado::NoPasa)
        );
        assert_eq!(dictamen(&datos, "CIERRE_CONTABLE"), Some(Resultado::NoPasa));
        Ok(())
    }

    #[test]
    fn rechaza_dos_por_ciento_incompletas() -> io::Result<()> {
        let datos = medir(&log(MIN_VENTANAS, 2, false, false))?;
        assert_eq!(
            porcentaje(datos.incompletas, datos.ventanas),
            "2.000000% (2/100)"
        );
        assert_eq!(dictamen(&datos, "INCOMPLETA"), Some(Resultado::NoPasa));
        Ok(())
    }

    #[test]
    fn rechaza_menos_de_cien_ventanas() -> io::Result<()> {
        let datos = medir(&log(MIN_VENTANAS - 1, 0, false, false))?;
        assert_eq!(dictamen(&datos, "VENTANAS_60S"), Some(Resultado::NoPasa));
        Ok(())
    }

    #[test]
    fn cuenta_hueco_y_no_confunde_resincronizacion_con_pulso() -> io::Result<()> {
        let ventana = pulso("COMPLETA", 100.0, 0.0);
        let salto = PERIODO_MS * 2;
        let texto = format!(
            "[ts={PERIODO_MS}] {ventana}\n\u{1f504} {RESYNC}{ventana}\n[ts={}] {ventana}\n",
            PERIODO_MS + salto
        );
        let datos = medir(&texto)?;
        assert_eq!(datos.ventanas, 2);
        assert_eq!(datos.resync, 1);
        assert_eq!(datos.huecos_minimos, 1);
        assert_eq!(datos.saltos, 1);
        Ok(())
    }

    #[test]
    fn marcas_cortas_no_acreditan_continuidad() -> io::Result<()> {
        let ventana = pulso("COMPLETA", 100.0, 0.0);
        let mut texto = String::new();
        for ts in 1..=MIN_VENTANAS {
            texto.push_str(&format!("[ts={ts}] {ventana}\n"));
        }
        let datos = medir(&texto)?;
        assert_eq!(datos.ventanas, MIN_VENTANAS);
        assert_eq!(datos.intervalos_cortos, MIN_VENTANAS - 1);
        assert_eq!(dictamen(&datos, "VENTANAS_60S"), Some(Resultado::Nd));
        Ok(())
    }

    #[test]
    fn compara_redondeo_historico_sin_invalidar_igualdad_exacta() {
        let redondeado = Campos("a=100.00000001 b=100");
        let a = importe(&redondeado, "a");
        let b = importe(&redondeado, "b");
        assert_eq!(comparar(a, b, Some(1e-8)), None);
        assert_eq!(comparar(a, b, Some(1.0)), Some(true));
        assert_eq!(comparar(a, b, Some(0.0)), None);

        let exacto = Campos("a=1.2500000000000000e0 b=1.0000000000000000e0");
        let a = importe(&exacto, "a");
        let b = importe(&exacto, "b");
        assert_eq!(comparar(a, b, Some(0.25)), Some(true));
        assert_eq!(comparar(a, b, Some(0.24)), Some(false));
    }

    #[test]
    fn linea_larga_y_utf8_invalido_no_son_fatales() -> io::Result<()> {
        let mut datos = vec![b'x'; TOPE_LINEA + 1];
        datos.extend_from_slice(b"\n\xff\npulso ajeno\n");
        datos.extend_from_slice(pulso("COMPLETA", 100.0, 0.0).as_bytes());
        let informe = Estadisticas::leer(datos.as_slice())?;
        assert_eq!(informe.no_reconocidas, 3);
        assert_eq!(informe.ventanas, 1);
        assert_eq!(informe.sin_ts, 1);
        Ok(())
    }
}
