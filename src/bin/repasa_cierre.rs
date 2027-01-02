//! Lo que toca hacer después de cada cierre de la bolsa: repetirlo con las operaciones de verdad, compararlo con lo que ganó el
//! programa, decidir cuánto poner en el siguiente y volver a aprender con él.
//!
//!     repasa_cierre CARPETA CUENTA=CAIDA... [--corrida CARPETA_DEL_PROGRAMA [--de-verdad]]
//!     repasa_cierre --simula CIERRE.tratos CONTRATOS.json APRENDIDO.bin CUENTA VECES [PIERDE | REGLA.json]
//!
//! En CARPETA:
//! - contratos.json, lo que responde Binance de sus contratos, y cierres, un AAAAMMDD.npz por cierre y el AAAAMMDD.tratos del
//!   que toca. Los hace scripts/cierres_bolsa.py en cuanto se publica el último día, junto con AAAAMMDD.pagos si llega entero.
//! - tramos.json, si está, lo que responde Binance en leverageBracket: cuánta palanca deja en cada contrato. Sin él se cuenta con
//!   diez veces en todos.
//! - caminos/AAAAMMDD.txt, lo que da cada manera de llevar ese cierre con lo aprendido antes de él.
//! - caminos_pagos, lo mismo contando la financiación: se usa si están los de todos los cierres.
//! - verdad/AAAAMMDD.txt, lo que dio el programa y lo que da simular lo mismo. Sólo con dinero de verdad, y sin financiación en
//!   ninguno de los dos: el programa no apunta lo que llevaba en el milisegundo de cada pago.
//! - aprendido/AAAAMMDD.bin, para operar en los que vienen después, y cuanto/AAAAMMDD.txt, cuánto poner en ellos.
//! - vigente.json, lo del último, con los nombres con que se le dice al programa (cartera_seis). Con cero veces no hay que
//!   operar la bolsa cerrada. En `cierres`, lo mismo escrito para el archivo de la regla. REPASO.md, el informe.
//!
//! CUENTA=CAIDA: dólares, y lo que se acepta que baje desde lo más alto en un año de cada veinte. Las cuentas son siempre las
//! mismas: se usa lo de la que más se parece a la que se tiene. TG_PYTHON dice qué Python usar y TG_GUIONES dónde están los
//! guiones: si no, `python` y `scripts`.
//!
//! REGLA.json es una de la lista `cierres`, suelta. Si no dice `en_uno` o `pierde`, valen los normales: 0,56 y 0,09.
//!
//! No tiene claves, no manda órdenes y no toca el programa: quien lo lanza decide si usa lo nuevo. Si algo falla, lo que valía
//! sigue valiendo, y la vez siguiente se sigue donde estaba. Lo nuevo no vale si apenas se parece a lo de antes: al cambiar la
//! manera de aprender hay que rehacer también el último.
use chrono::{DateTime, Datelike, Utc};
use quantum_engine::{
    cartera_viva::{
        repaso::{en_uno, Camino, Cierre, Corrida, Manera, Visto, JUNTOS, SUELTA},
        Cierra,
    },
    model_manifest::{sha256_hex, write_atomic},
};
use risk_engine::tamano_cartera::{
    lo_que_se_cumple, mejor_manera, Manera as Probada, BLOQUE, CIERRES_AL_ANO,
};
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    env, fs,
    io::BufReader,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};
use strategy_core::bolsa_cerrada::{Aprendido, QUITA as QUITA_NORMAL};

type Resultado<T> = Result<T, Box<dyn std::error::Error>>;

/// Las maneras de llevarlo entre las que se elige: veces la cuenta entre todos, lo que puede quitar de ella un contrato, la aversión y
/// la garantía. Donde hay aversión se mira a todos a la vez y la palanca sale sola: las veces son lo más que se pone. Y donde hay
/// garantía ni eso: el total lo ponen el riesgo y la parte de la cuenta que ocupa, con la palanca más alta que deja Binance en cada
/// contrato. De la que se elija se pone la parte que se pueda defender: por eso no hacen falta otras más pequeñas.
/// PALANCA_QUE_SALE_SOLA_20261228.md.
const MANERAS: [[f64; 4]; 14] = [
    [7.0, 0.09, 0.0, 0.0],
    [10.0, 0.13, 0.0, 0.0],
    [14.0, 0.18, 0.0, 0.0],
    [14.0, 0.18, 12.0, 0.0],
    [14.0, 0.18, 25.0, 0.0],
    [14.0, 0.18, 50.0, 0.0],
    [14.0, 0.18, 12.0, 0.7],
    [14.0, 0.18, 25.0, 0.7],
    [14.0, 0.18, 50.0, 0.7],
    [14.0, 0.18, 6.0, 0.9],
    [14.0, 0.18, 8.0, 0.9],
    [14.0, 0.18, 12.0, 0.9],
    [14.0, 0.18, 25.0, 0.9],
    [14.0, 0.18, 50.0, 0.9],
];
/// La palanca que pone Binance en cada contrato mientras no se cambie, si la deja.
const PUESTA: u8 = 20;
/// Con menos cierres no se aprende, ni se decide cuánto poner.
const CIERRES: usize = 8;
/// Lo menos que se tiene que parecer lo nuevo a lo de antes. En los catorce cierres con que se probó, de uno a otro se parecían
/// en 0,98 o más: por debajo de esto, algo se ha roto en los datos.
const SE_PARECE: f64 = 0.95;
const HORA_MS: u64 = 3_600_000;

struct Carpeta(PathBuf);

impl Carpeta {
    fn de(&self, que: &str, dia: &str, tipo: &str) -> PathBuf {
        self.0.join(que).join(format!("{dia}.{tipo}"))
    }

    /// Los días que hay de algo, en orden y hasta uno.
    fn dias(&self, que: &str, tipo: &str, hasta: &str) -> Vec<String> {
        let mut dias: Vec<_> = (fs::read_dir(self.0.join(que)).into_iter().flatten())
            .filter_map(|f| f.ok()?.file_name().into_string().ok())
            .filter_map(|f| Some(f.strip_suffix(tipo)?.strip_suffix('.')?.to_owned()))
            .filter(|d| d.len() == 8 && d.bytes().all(|b| b.is_ascii_digit()) && **d <= *hasta)
            .collect();
        dias.sort();
        dias
    }

    /// Lo que dicen los archivos de texto de algo.
    fn textos(&self, que: &str, dias: &[String]) -> Resultado<Vec<String>> {
        dias.iter()
            .map(|d| Ok(fs::read_to_string(self.de(que, d, "txt"))?))
            .collect()
    }
}

/// Lo que se decidió poner después de un cierre. Nada si todavía eran pocos.
fn lo_decidido(c: &Carpeta, dia: &str) -> Resultado<Vec<Manera>> {
    let ruta = c.de("cuanto", dia, "txt");
    let texto = match ruta.exists() {
        true => fs::read_to_string(&ruta)?,
        false => String::new(),
    };
    let una = |l: &str| {
        let x: Vec<_> = l.split_whitespace().collect();
        lee_manera(&x).ok_or_else(|| format!("{} no dice cuánto poner: {l}", ruta.display()).into())
    };
    texto.lines().map(una).collect()
}

/// Los dólares, las veces, lo que puede quitar uno y, si se mira a todos a la vez, la aversión. Y detrás la garantía, si va sin
/// tope.
fn lee_manera(x: &[&str]) -> Option<Manera> {
    let x: Vec<f64> = x.iter().map(|x| x.parse().ok()).collect::<Option<_>>()?;
    match *x {
        [cuenta, veces, quita] => Some([cuenta, veces, quita, 0.0, 0.0]),
        [cuenta, veces, quita, aversion] if aversion > 0.0 => {
            Some([cuenta, veces, quita, aversion, 0.0])
        }
        [cuenta, veces, quita, aversion, garantia]
            if aversion > 0.0 && (0.0..=1.0).contains(&garantia) && garantia > 0.0 =>
        {
            Some([cuenta, veces, quita, aversion, garantia])
        }
        _ => None,
    }
}

fn escribe_manera([cuenta, veces, quita, aversion, garantia]: &Manera) -> String {
    let mut texto = format!("{cuenta} {veces} {quita}");
    if *aversion > 0.0 {
        texto += &format!(" {aversion}");
    }
    if *garantia > 0.0 {
        texto += &format!(" {garantia}");
    }
    texto
}

/// Lo decidido, escrito como la regla con la bolsa cerrada que lee el programa: `cierres`, de menos a más dinero. Entre una cuenta
/// de las que se prueban y la siguiente se cambia a medio camino: con la de 50 y la de 500, en 158. Nada si con alguna no hay que
/// operar, que eso la regla no lo sabe decir, o si alguna cifra no vale.
fn como_regla(pone: &[Manera]) -> Option<Value> {
    let mut pone = pone.to_vec();
    pone.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let una = |i: usize| {
        let [cuenta, veces, quita, aversion, garantia] = pone[i];
        let desde = match i {
            0 => 0.0,
            _ => (pone[i - 1][0] * cuenta).sqrt().round(),
        };
        let mut regla =
            json!({"desde": desde, "veces": veces, "pierde": quita, "en_uno": en_uno(quita)});
        for (nombre, x) in [("aversion", aversion), ("garantia", garantia)] {
            if x > 0.0 {
                regla[nombre] = json!(x);
            }
        }
        Cierra::lee(&regla.to_string()).map(|_| regla)
    };
    (0..pone.len()).map(una).collect()
}

/// Deja dicho lo del último, que es lo que lee quien lanza el programa.
fn da_por_vigente(c: &Carpeta, dia: &str) -> Resultado<()> {
    let ruta = c.de("aprendido", dia, "bin");
    let (sabe, huella) = (lee_aprendido(&ruta)?, sha256_hex(&fs::read(&ruta)?));
    // En texto, para que quien lo pase no cambie el punto por una coma. Van todas juntas: lo que se ha medido es con todas
    let una = |[cuenta, veces, quita, aversion, _]: &Manera| {
        // Mirar a todos a la vez sólo se le puede decir en la regla: con estas variables solas haría otra cosa
        json!({"dolares": cuenta, "TG_CARTERA_BOLSA_TAMANO": veces.to_string(),
            "TG_CARTERA_BOLSA_PIERDE": quita.to_string(),
            "TG_CARTERA_BOLSA_EN_UNO": format!("{:.4}", en_uno(*quita)),
            "TG_CARTERA_BOLSA_SUELTA": SUELTA.to_string(),
            "TG_CARTERA_BOLSA_JUNTOS": JUNTOS.to_string(),
            "solo_con_la_regla": *aversion > 0.0})
    };
    let decidido = lo_decidido(c, dia)?;
    let cuentas: Value = decidido.iter().map(una).collect();
    let mut vigente = json!({"TG_CARTERA_BOLSA_APRENDIDO": ruta, "TG_CARTERA_BOLSA_APRENDIDO_SHA256": huella,
        "hasta_ms": sabe.hasta, "cuentas": cuentas});
    if let Some(regla) = como_regla(&decidido).filter(|_| !decidido.is_empty()) {
        vigente["cierres"] = regla;
    }
    let texto = serde_json::to_vec_pretty(&vigente)?;
    Ok(write_atomic(&c.0.join("vigente.json"), &texto)?)
}

fn lee_aprendido(ruta: &Path) -> Resultado<Arc<Aprendido>> {
    let datos = fs::read(ruta).map_err(|e| format!("{}: {e}", ruta.display()))?;
    let sabe = Aprendido::lee(&datos);
    Ok(Arc::new(sabe.ok_or_else(|| {
        format!("{} no es lo aprendido", ruta.display())
    })?))
}

fn abre(ruta: &Path) -> Resultado<BufReader<fs::File>> {
    let archivo = fs::File::open(ruta).map_err(|e| format!("{}: {e}", ruta.display()))?;
    Ok(BufReader::new(archivo))
}

fn lee_contratos(ruta: &Path) -> Resultado<Value> {
    Ok(serde_json::from_reader(abre(ruta)?).map_err(|e| format!("{}: {e}", ruta.display()))?)
}

/// Un guion de Python, sin ventana. Devuelve lo último que dijo.
fn guion(nombre: &str, argumentos: &[&Path]) -> Resultado<String> {
    let donde = env::var_os("TG_GUIONES").map_or_else(|| "scripts".into(), PathBuf::from);
    let mut orden = Command::new(env::var_os("TG_PYTHON").unwrap_or_else(|| "python".into()));
    orden.arg(donde.join(nombre)).args(argumentos);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut orden, 0x0800_0000);
    let sale = (orden.output()).map_err(|e| format!("no arranca Python para {nombre}: {e}"))?;
    let ultima = |x: &[u8]| -> String {
        let dice = String::from_utf8_lossy(x);
        dice.trim().lines().last().unwrap_or_default().into()
    };
    if sale.status.success() {
        if nombre == "cierres_bolsa.py" && !sale.stderr.is_empty() {
            eprint!("{}", String::from_utf8_lossy(&sale.stderr));
        }
        Ok(ultima(&sale.stdout))
    } else {
        Err(format!("{nombre}: {}", ultima(&sale.stderr)).into())
    }
}

/// Una línea por manera, en el orden en que se probaron.
fn en_lineas(que: &str, maneras: &[Manera], caminos: &[Camino]) -> String {
    (maneras.iter().zip(caminos))
        .map(|(manera, c)| {
            let trozos: Vec<_> = c.trozos.iter().map(|x| format!("{x:.6}")).collect();
            format!("{} {que} {}\n", escribe_manera(manera), trozos.join(" "))
        })
        .collect()
}

/// Las maneras de llevar una cuenta que se prueban.
fn de_cuantas(cuenta: f64) -> Vec<Manera> {
    MANERAS
        .map(|[veces, quita, aversion, garantia]| [cuenta, veces, quita, aversion, garantia])
        .to_vec()
}

/// Lo que da cada manera de llevar un cierre, lo que da si además hay un golpe, y lo que da lo que tocaba hacer.
fn prueba(
    c: &Carpeta,
    dia: &str,
    visto: &Visto,
    tocaba: &[Manera],
    cuentas: &[[f64; 2]],
    con_pagos: bool,
) -> Resultado<()> {
    let sin = c.de("caminos", dia, "txt");
    let con = c.de("caminos_pagos", dia, "txt");
    if sin.is_file() && (!con_pagos || con.is_file()) {
        return Ok(());
    }
    let maneras: Vec<Manera> = cuentas.iter().flat_map(|c| de_cuantas(c[0])).collect();
    let pone = |m: &&Manera| m[1] > 0.0 && cuentas.iter().any(|c| c[0] == m[0]);
    let tocaba: Vec<_> = tocaba.iter().filter(pone).copied().collect();
    let golpe = visto.con_golpe()?;
    for (ruta, paga) in [(&sin, false), (&con, true)] {
        if ruta.is_file() || paga && !con_pagos {
            continue;
        }
        let texto = en_lineas("cierre", &maneras, &visto.caminos_con(&maneras, paga))
            + &en_lineas("decidido", &tocaba, &visto.caminos_con(&tocaba, paga))
            + &en_lineas("golpe", &maneras, &golpe.caminos_con(&maneras, paga));
        write_atomic(ruta, texto.as_bytes())?;
    }
    Ok(())
}

/// Con qué se decide: contando los pagos sólo si están los de todos los cierres. `hay`, si está ese archivo de ese día.
fn serie(dias: &[String], hay: impl Fn(&str, &str) -> bool) -> &'static str {
    match !dias.is_empty()
        && (dias.iter()).all(|d| ["pagos", "caminos_pagos"].iter().all(|que| hay(que, d)))
    {
        true => "caminos_pagos",
        false => "caminos",
    }
}

fn lee_tramos(cierre: &mut Cierre, carpeta: &Path) -> Resultado<()> {
    let ruta = carpeta.join("tramos.json");
    if !ruta.try_exists()? {
        return Ok(());
    }
    let tramos = fs::read_to_string(&ruta)?;
    (cierre.con_tramos(&tramos, PUESTA)).map_err(|e| format!("{}: {e}", ruta.display()).into())
}

fn lee_pagos(cierre: &mut Cierre, tratos: &Path) -> Resultado<bool> {
    let ruta = tratos.with_extension("pagos");
    if !ruta.try_exists()? {
        return Ok(false);
    }
    cierre
        .lee_pagos(abre(&ruta)?)
        .map_err(|e| format!("{}: {e}", ruta.display()))?;
    Ok(true)
}

/// Unos pagos que no valen no detienen el repaso: se dice, se piden otra vez y mientras tanto se decide sin ellos.
fn pagos_si_valen(cierre: &mut Cierre, tratos: &Path) -> Resultado<bool> {
    lee_pagos(cierre, tratos).or_else(|e| {
        eprintln!("{e}. Se piden otra vez.");
        fs::remove_file(tratos.with_extension("pagos"))?;
        Ok(false)
    })
}

fn pagos_elegidos(visto: &Visto, maneras: &[Manera]) -> Value {
    let activas: Vec<_> = maneras.iter().copied().filter(|m| m[1] > 0.0).collect();
    let mut caminos = visto.caminos(&activas).into_iter();
    maneras
        .iter()
        .map(|m| {
            let pago = if m[1] > 0.0 {
                caminos.next().and_then(|c| c.pagos)
            } else {
                Some(0.0)
            };
            json!({"manera": m, "partes_de_la_cuenta": pago})
        })
        .collect()
}

/// Lo que ha dado una manera en cada cierre, y en cada uno si además hay un golpe. `decidido`, lo que dio cuando era lo que
/// tocaba hacer.
#[derive(Default)]
struct Dado {
    cierres: Vec<[f64; BLOQUE]>,
    golpes: Vec<[f64; BLOQUE]>,
    decidido: Vec<[f64; BLOQUE]>,
}

/// Lo que dio cada manera en los cierres de unos cuantos archivos.
fn lee_caminos(textos: &[String]) -> Resultado<Vec<(Manera, Dado)>> {
    let mut dados: Vec<(Manera, Dado)> = Vec::new();
    if textos.iter().any(|t| t.trim().is_empty()) {
        return Err("archivo de caminos vacío".into());
    }
    for linea in textos.iter().flat_map(|t| t.lines()) {
        let campos: Vec<_> = linea.split_whitespace().collect();
        let numeros = |x: &[&str]| (x.iter().map(|x| x.parse())).collect::<Result<Vec<f64>, _>>();
        let mal = || format!("no son tres o cuatro números, un nombre y {BLOQUE} trozos: {linea}");
        let nombre = campos
            .iter()
            .position(|x| x.starts_with(char::is_alphabetic));
        let (con, resto) = campos.split_at(nombre.ok_or_else(mal)?);
        let (que, trozos) = resto.split_first().ok_or_else(mal)?;
        let con = lee_manera(con).ok_or_else(mal)?;
        let trozos = <[f64; BLOQUE]>::try_from(numeros(trozos)?).map_err(|_| mal())?;
        if !con.iter().chain(&trozos).all(|x| x.is_finite()) {
            return Err(mal().into());
        }
        let i = (dados.iter().position(|(c, _)| *c == con)).unwrap_or_else(|| {
            dados.push((con, Dado::default()));
            dados.len() - 1
        });
        let suyo = &mut dados[i].1;
        match *que {
            "cierre" => suyo.cierres.push(trozos),
            "golpe" => suyo.golpes.push(trozos),
            "decidido" => suyo.decidido.push(trozos),
            _ => return Err(mal().into()),
        }
    }
    Ok(dados)
}

/// Cuánto poner con cada cuenta. Si de la mejor manera sólo se puede defender una parte, las veces y lo que puede quitar un
/// contrato en esa parte, y la aversión al revés: la cartera entera sale en esa parte. Si es menos de lo que admite el programa,
/// cero veces.
fn cuanto(dados: &[(Manera, Dado)], cumple: f64, cuentas: &[[f64; 2]]) -> Resultado<Vec<Manera>> {
    let suma = |c: &[f64; BLOQUE]| c.iter().sum::<f64>();
    let de_una = |[cuenta, caida]: &[f64; 2]| -> Resultado<Manera> {
        let mut suyas: Vec<_> = (dados.iter())
            .filter(|(m, d)| m[0] == *cuenta && !d.cierres.is_empty())
            .collect();
        // Cuentan las que están en todos los cierres, y la primera tiene que estar
        let cierres = suyas.iter().map(|(_, d)| d.cierres.len()).max();
        suyas.retain(|(_, d)| Some(d.cierres.len()) == cierres);
        let falta = !suyas.iter().any(|(m, _)| m[1..] == MANERAS[0]);
        let probadas = (suyas.iter())
            .map(|(_, d)| {
                // De los golpes, el peor
                let golpe = (d.golpes.iter()).min_by(|a, b| suma(a).total_cmp(&suma(b)))?;
                (d.cierres.len() == d.golpes.len()).then_some(Probada {
                    cierres: &d.cierres,
                    golpe,
                    al_ano: CIERRES_AL_ANO,
                })
            })
            .collect::<Option<Vec<_>>>()
            .filter(|_| !falta)
            .ok_or_else(|| format!("no están todos los cierres con {cuenta} dólares"))?;
        let (i, g) = mejor_manera(&probadas, cumple, *caida).unwrap_or((0, 0.0));
        let [_, veces, quita, aversion, garantia] = suyas[i].0;
        Ok(match veces * g >= 1.0 && quita * g >= 0.01 {
            true => [*cuenta, veces * g, quita * g, aversion / g, garantia],
            false => [*cuenta, 0.0, quita, 0.0, 0.0],
        })
    };
    cuentas.iter().map(de_una).collect()
}

/// Lo que hizo el programa en un cierre, una de las veces que estuvo en marcha.
struct DeVerdad {
    corrida: Corrida,
    /// Lo que ganó, en partes de la cuenta. Sin la financiación.
    gana: f64,
    /// La huella de lo aprendido que llevaba. Sin nada, iba con la fórmula.
    huella: Option<String>,
}

/// Lo que dijo de sí mismo el programa una vez que estuvo en marcha.
#[derive(Default)]
struct Marcha {
    /// Cuándo, y lo que había en la cuenta.
    cuentas: Vec<(u64, f64)>,
    /// La parte de la cuenta que ponía, y desde cuándo.
    pone: Vec<(u64, f64)>,
    veces: Option<f64>,
    /// Lo más que ponía en un contrato y lo que se podía llevar su peor salto, si cada uno llevaba lo suyo.
    cada_uno: Option<[f64; 2]>,
    suelta: Option<f64>,
    juntos: Option<usize>,
    entre_todos: Option<f64>,
    /// Las reglas que dijo para la bolsa cerrada, y desde cuándo mandó cada una, si las llevaba según el dinero.
    cierra: Vec<(u64, Cierra)>,
    huella: Option<String>,
}

impl Marcha {
    fn lee(texto: &str) -> Self {
        let (mut m, mut pone, mut caduca) = (Self::default(), 1.0, u64::MAX);
        let numero = |x: &str| x.trim_end_matches(':').parse().ok();
        for linea in texto.lines() {
            match *linea.split_whitespace().collect::<Vec<_>>() {
                ["BOLSA", "APRENDIDO", .., sha] => {
                    m.huella = sha.strip_prefix("sha256=").map(str::to_owned);
                }
                ["BOLSA", "EN", "UNO", en_uno, ref sigue @ ..] => {
                    let pierde = match sigue {
                        ["PIERDE", x, ..] => numero(x),
                        // Antes no lo decía. Es lo que lleva si no se le manda otra cosa
                        _ => Some(QUITA_NORMAL),
                    };
                    m.cada_uno = numero(en_uno).zip(pierde).map(<[f64; 2]>::from);
                }
                ["BOLSA", "SUELTA", x, ..] => m.suelta = numero(x),
                ["BOLSA", "JUNTOS", x, ..] => m.juntos = x.trim_end_matches(':').parse().ok(),
                ["BOLSA", "TOPE", x, ..] => m.entre_todos = numero(x),
                ["BOLSA", "CERRADA", ms, "CON", _, "DOLARES", regla] => {
                    match ms.parse().ok().zip(Cierra::lee(regla)) {
                        Some(x) => m.cierra.push(x),
                        None => eprintln!("no se entiende y no se cuenta: {linea}"),
                    }
                }
                ["BOLSA", "PONE", _, x, hasta] => {
                    let x = x.strip_prefix("cerrada=").and_then(|x| x.parse().ok());
                    pone = x.unwrap_or(1.0);
                    let hasta = hasta.strip_prefix("caduca=").and_then(|x| x.parse().ok());
                    caduca = hasta.unwrap_or(u64::MAX);
                }
                ["BOLSA", "CUENTA", ms, hay, ..] => {
                    let hay = hay.strip_prefix("patrimonio=").and_then(|x| x.parse().ok());
                    let hay = ms.parse().ok().zip(hay.filter(|x: &f64| *x > 0.0));
                    m.cuentas.extend(hay);
                    if let Some((ms, _)) = hay {
                        let parte = pone * if ms >= caduca { 0.5 } else { 1.0 };
                        if m.pone.last().is_none_or(|(_, x)| *x != parte) {
                            m.pone.push((ms, parte));
                        }
                    }
                }
                ["BOLSA", "TAMANO", v, "veces", ..] if m.veces.is_none() => {
                    m.veces = v.parse().ok()
                }
                _ => {}
            }
        }
        m
    }
}

/// Lo que hizo el programa en un cierre, cada vez que estuvo en marcha: lo que apunta de cada tramo en `detalle_bolsa.jsonl`, y
/// lo que dice de su cuenta en cada `salida`.
fn lo_que_hizo(carpeta: &Path, cierre: &Cierre) -> Resultado<Vec<DeVerdad>> {
    let numero =
        |v: &Value| (v.as_f64().filter(|x| x.is_finite())).ok_or("un número roto en el detalle");
    // Lo que vale lo que hay, con el precio de antes o el de después de un tramo
    let vale = |posiciones: &Value, precios: &Value, cual: usize| -> Resultado<f64> {
        (posiciones.as_object().into_iter().flatten())
            .map(|(moneda, q)| Ok(numero(q)? * numero(&precios[moneda][cual])?))
            .sum()
    };
    let detalle = carpeta.join("detalle_bolsa.jsonl");
    let detalle =
        fs::read_to_string(&detalle).map_err(|e| format!("{}: {e}", detalle.display()))?;
    // La última línea se está escribiendo, o se cortó la luz
    let tramos = (detalle.lines()).filter_map(|l| serde_json::from_str::<Value>(l).ok());
    let mut marchas = Vec::new();
    for f in fs::read_dir(carpeta)? {
        let f = f?;
        if f.file_name().to_string_lossy().starts_with("salida") {
            marchas.push(Marcha::lee(&String::from_utf8_lossy(&fs::read(f.path())?)));
        }
    }
    let mut hizo: Vec<(usize, DeVerdad)> = Vec::new();
    let mut tenia = Value::Null;
    for v in tramos {
        let hechos = &v["hechos"];
        let (Some(desde), Some(hasta)) = (hechos["inicio_ms"].as_u64(), hechos["fin_ms"].as_u64())
        else {
            return Err("un tramo del detalle no dice cuándo fue".into());
        };
        if (cierre.empieza..cierre.vuelve + HORA_MS).contains(&desde) {
            // De qué vez es: la que habla de su cuenta por primera vez desde entonces
            let habla = |m: &Marcha| {
                m.cuentas
                    .iter()
                    .find(|(ms, _)| ms + 60_000 >= desde)
                    .copied()
            };
            let (de, m, (_, cuenta)) = (marchas.iter().enumerate())
                .filter_map(|(i, m)| Some((i, m, habla(m).filter(|(ms, _)| *ms <= hasta)?)))
                .min_by_key(|(_, _, (ms, _))| *ms)
                .ok_or("el programa no dijo cuánto había en la cuenta")?;
            if hizo.last().is_none_or(|(antes, _)| *antes != de) {
                hizo.push((
                    de,
                    DeVerdad {
                        gana: 0.0,
                        huella: m.huella.clone(),
                        corrida: Corrida {
                            cuenta,
                            veces: m.veces.ok_or("el programa no dijo cuánto ponía")?,
                            cada_uno: m.cada_uno,
                            suelta: m.suelta,
                            juntos: m.juntos,
                            entre_todos: m.entre_todos,
                            cierra: m.cierra.clone(),
                            pone: m.pone.clone(),
                            desde,
                            hasta,
                            contratos: BTreeSet::new(),
                        },
                    },
                ));
            }
            let Some((_, suyo)) = hizo.last_mut() else {
                continue;
            };
            let mut gana = vale(&hechos["posiciones_fin"], &v["precios"], 1)?
                - vale(&tenia, &v["precios"], 0)?;
            for e in hechos["ejecuciones"].as_array().into_iter().flatten() {
                gana -= numero(&e["cantidad"])? * numero(&e["precio"])? + numero(&e["comision"])?;
            }
            suyo.gana += gana / suyo.corrida.cuenta;
            suyo.corrida.hasta = hasta.min(cierre.vuelve);
            let suyos = v["precios"].as_object().into_iter().flatten();
            suyo.corrida.contratos.extend(suyos.map(|(s, _)| s.clone()));
        }
        tenia = hechos["posiciones_fin"].clone();
    }
    Ok(hizo.into_iter().map(|(_, h)| h).collect())
}

/// Del 19 al 20 de diciembre: los días que estuvo cerrada enteros, en Nueva York.
fn del_al(cierre: &Cierre) -> String {
    #[rustfmt::skip]
    const MESES: [&str; 12] = [
        "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre",
        "diciembre",
    ];
    let fecha = |ms: u64| DateTime::<Utc>::from_timestamp_millis(ms as i64).unwrap_or_default();
    // A las ocho de la tarde allí ya es el día siguiente en hora universal
    let (a, z) = (fecha(cierre.empieza), fecha(cierre.vuelve - 6 * HORA_MS));
    let mes = |d: DateTime<Utc>| MESES[d.month0() as usize];
    let acaba = format!("{} de {} de {}", z.day(), mes(z), z.year());
    if a.date_naive() == z.date_naive() {
        acaba
    } else if a.month() == z.month() {
        format!("{} al {acaba}", a.day())
    } else {
        format!("{} de {} al {acaba}", a.day(), mes(a))
    }
}

fn con_coma(x: String) -> String {
    x.replace('.', ",")
}

fn por_ciento(x: f64) -> String {
    con_coma(format!("{:+.1} %", 100.0 * x))
}

fn dolares(x: f64) -> String {
    match x.round() as u64 {
        x if x < 1000 => x.to_string(),
        x => format!("{}.{:03}", x / 1000, x % 1000),
    }
}

fn admite_comparacion(cuenta: bool, mismo: bool) -> Resultado<()> {
    if cuenta && !mismo {
        return Err("falta el modelo de la corrida real".into());
    }
    Ok(())
}

/// Lo que ganó el programa en un cierre y lo que tenía que haber ganado: para leerlo y para apuntarlo. `None` si no estuvo en
/// marcha. `cuenta`, si era con dinero de verdad.
fn compara(
    c: &Carpeta,
    dia: &str,
    cierre: &Cierre,
    visto: Option<&Visto>,
    sabia: &[PathBuf],
    donde: &Path,
    cuenta: bool,
) -> Resultado<Option<(String, Value)>> {
    let hizo = lo_que_hizo(donde, cierre)?;
    let Some(primera) = hizo.first() else {
        return Ok(None);
    };
    let (mut gana, mut debia, mut mismo) = (1.0, 1.0, true);
    for h in &hizo {
        let suyo = (sabia.iter().rev())
            .find(|r| fs::read(r).is_ok_and(|b| Some(sha256_hex(&b)) == h.huella));
        let otro = match (&h.huella, suyo) {
            (None, _) => Some(cierre.mira(None)?),
            (_, Some(r)) if Some(r) != sabia.last() => Some(cierre.mira(Some(&lee_aprendido(r)?))?),
            _ => None,
        };
        // Si no está aquí lo que llevaba, con lo que se sabía
        mismo &= h.huella.is_none() || suyo.is_some();
        let con = (otro.as_ref().or(visto)).ok_or("no se sabe con qué operó")?;
        gana *= 1.0 + h.gana;
        // Lo que ganó no lleva la financiación: lo simulado tampoco
        debia *= 1.0 + con.como_el_programa_con(&h.corrida, false)?.gana;
    }
    let (gana, debia) = (gana - 1.0, debia - 1.0);
    admite_comparacion(cuenta, mismo)?;
    if cuenta {
        let linea = format!("verdad {gana:.6} {debia:.6}\n");
        write_atomic(&c.de("verdad", dia, "txt"), linea.as_bytes())?;
    }
    let dice = format!(
        "\nEl programa, con {} dólares y sin contar la financiación: **{}**. Simulando lo mismo: {}.{}{}\n",
        dolares(primera.corrida.cuenta),
        por_ciento(gana),
        por_ciento(debia),
        match mismo {
            true => "",
            false => " No está aquí lo aprendido que llevaba: se ha simulado con lo último.",
        },
        match cuenta {
            true => "",
            false => " Era dinero de prueba, y no cuenta para decidir.",
        },
    );
    let apunte = json!({"gana": gana, "debia": debia, "dolares": primera.corrida.cuenta, "de_verdad": cuenta,
        "llevaba_lo_mismo": mismo, "veces_en_marcha": hizo.len()});
    Ok(Some((dice, apunte)))
}

/// Repasa un cierre y aprende con él.
fn repasa(
    c: &Carpeta,
    dia: &str,
    cuentas: &[[f64; 2]],
    corrida: Option<(&Path, bool)>,
) -> Resultado<()> {
    let tratos = c.de("cierres", dia, "tratos");
    // Si lo que no se lee es la lista de contratos, lo negociado no tiene la culpa
    let contratos = lee_contratos(&c.0.join("contratos.json"))?;
    let mut cierre = Cierre::lee(abre(&tratos)?, &contratos).inspect_err(|_| {
        // Roto no sirve: la vez siguiente se baja otra vez
        let _ = fs::remove_file(&tratos);
    })?;
    lee_tramos(&mut cierre, &c.0)?;
    let con_pagos = pagos_si_valen(&mut cierre, &tratos)?;
    let mut informe = format!("# Repaso del cierre del {}\n", del_al(&cierre));
    // Lo que se sabía al llegar a él
    let mut dias = c.dias("aprendido", "bin", dia);
    dias.retain(|d| d.as_str() < dia);
    let sabia: Vec<_> = dias.iter().map(|d| c.de("aprendido", d, "bin")).collect();
    let anterior = sabia.last().map(|r| lee_aprendido(r)).transpose()?;
    let visto = (anterior.as_ref().map(|s| cierre.mira(Some(s)))).transpose()?;
    let tocaba = dias
        .last()
        .map(|d| lo_decidido(c, d))
        .transpose()?
        .unwrap_or_default();
    if let Some(visto) = &visto {
        prueba(c, dia, visto, &tocaba, cuentas, con_pagos)?;
    }
    let mut verdad = Value::Null;
    if let Some((donde, cuenta)) = corrida {
        match compara(c, dia, &cierre, visto.as_ref(), &sabia, donde, cuenta) {
            Ok(None) => informe += "\nEl programa no estuvo en marcha en este cierre.\n",
            Ok(Some((dice, apunte))) => (informe, verdad) = (informe + &dice, apunte),
            // Por esto no se deja de aprender, pero que se vea
            Err(e) => {
                informe +=
                    &format!("\n**No se ha podido comparar con lo que hizo el programa: {e}.**\n");
                verdad = json!({"fallo": e.to_string()});
            }
        }
    }
    let dias_caminos = c.dias("caminos", "txt", dia);
    let dias_verdad = c.dias("verdad", "txt", dia);
    let hay = |que: &str, d: &str| match que {
        "pagos" => c.de("cierres", d, "pagos").is_file(),
        _ => c.de(que, d, "txt").is_file(),
    };
    let caminos = serie(&dias_caminos, hay);
    let decide_con_pagos = caminos == "caminos_pagos";
    if !decide_con_pagos && !dias_caminos.is_empty() {
        let aviso = "Falta financiación en algún cierre. Para decidir se usan todos sin pagos.";
        eprintln!("{aviso}");
        informe += &format!("\n{aviso}\n");
    }
    let real = |d: &String| {
        let t = fs::read_to_string(c.de("verdad", d, "txt"))?;
        match *t.split_whitespace().collect::<Vec<_>>() {
            ["verdad", real, simulado] => Ok((real.parse::<f64>()?, simulado.parse::<f64>()?)),
            _ => Err(format!("no es lo que dio un cierre de verdad: {t}").into()),
        }
    };
    let reales = (dias_verdad.iter().map(real)).collect::<Resultado<Vec<_>>>()?;
    let cumple = lo_que_se_cumple(&reales);
    let dados = lee_caminos(&c.textos(caminos, &dias_caminos)?)?;
    let simulados = dias_caminos.len();
    let pone = match simulados < CIERRES {
        true => Vec::new(),
        false => cuanto(&dados, cumple, cuentas)?,
    };
    if pone.is_empty() {
        informe += &format!(
            "\nCon {simulados} cierres simulados no se decide cuánto poner: hacen falta {CIERRES}. Se sigue como estaba.\n"
        );
    } else {
        let hoy = lee_caminos(&[fs::read_to_string(c.de(caminos, dia, "txt"))?])?;
        informe += "\n| Cuenta | Este cierre tenía que dar | En el siguiente se pone | Un contrato quita como mucho |\n";
        informe += "| ---: | ---: | ---: | ---: |\n";
        for [cuenta, veces, quita, aversion, garantia] in &pone {
            let suyo = (hoy.iter()).find(|(m, d)| m[0] == *cuenta && !d.decidido.is_empty());
            let dio = suyo.map(|(_, d)| d.decidido[0].iter().map(|x| 1.0 + x).product::<f64>());
            let como = match (*aversion > 0.0, *garantia > 0.0) {
                (true, true) => format!("las veces que salgan de mirarlos todos, sin tope (aversión {aversion:.0})"),
                (true, false) => format!("hasta {veces:.1} veces, las que salgan de mirarlos todos (aversión {aversion:.0})"),
                _ => format!("{veces:.1} veces"),
            };
            informe += &format!(
                "| {} | {} | {} | {} % |\n",
                dolares(*cuenta),
                dio.map_or("no se sabía cuánto poner".into(), |x| por_ciento(x - 1.0)),
                con_coma(como),
                con_coma(format!("{:.1}", 100.0 * quita)),
            );
        }
        informe += &format!(
            "\nSe cuenta con que se cumple el {:.0} % de lo simulado: hay {} cierres simulados y {} con dinero de verdad.\n",
            100.0 * cumple,
            simulados,
            reales.len(),
        );
    }
    // Aprender otra vez, con éste
    let en_corto = |x: f64, cifras: i32| (x * 10f64.powi(cifras)).round() / 10f64.powi(cifras);
    let en_linea = |[cuenta, veces, quita, aversion, garantia]: &Manera| {
        let (veces, quita, aversion) = (
            en_corto(*veces, 3),
            en_corto(*quita, 5),
            en_corto(*aversion, 1),
        );
        escribe_manera(&[*cuenta, veces, quita, aversion, *garantia]) + "\n"
    };
    let decidido = pone.iter().map(en_linea).collect::<String>();
    write_atomic(&c.de("cuanto", dia, "txt"), decidido.as_bytes())?;
    fs::create_dir_all(c.0.join("aprendido"))?;
    let nuevo = c.de("aprendido", dia, "nuevo");
    guion(
        "aprende_bolsa.py",
        &[&c.0.join("cierres"), Path::new(dia), &nuevo],
    )?;
    let sabe = lee_aprendido(&nuevo)?;
    let se_parece = visto.as_ref().map(|v| v.se_parece(&sabe)).transpose()?;
    let mal = if sabe.hasta < cierre.vuelve {
        "no llega hasta este cierre".to_string()
    } else if se_parece.is_some_and(|x| x.is_nan() || x < SE_PARECE) {
        let x = con_coma(format!("{:.3}", se_parece.unwrap_or_default()));
        format!("a lo de antes se parece en {x}, y es muy poco")
    } else {
        String::new()
    };
    if !mal.is_empty() {
        return Err(
            format!("lo aprendido no es de fiar: {mal}. Sigue valiendo lo de antes").into(),
        );
    }
    let huella = sha256_hex(&fs::read(&nuevo)?);
    let vale = c.de("aprendido", dia, "bin");
    informe += &format!(
        "\nHa aprendido de {} cierres. Archivo: `{}`, huella `{huella}`.\n",
        c.dias("cierres", "npz", dia).len(),
        vale.display()
    );
    write_atomic(&c.0.join("REPASO.md"), informe.as_bytes())?;
    let medido = visto.as_ref().filter(|_| con_pagos);
    let apunte = json!({"cierre": dia, "cumple": cumple, "cuanto": pone, "se_parece": se_parece, "verdad": verdad,
        "con_pagos": medido.is_some(), "decide_con_pagos": decide_con_pagos,
        "pagos": medido.map(|v| pagos_elegidos(v, &pone)),
        "pagos_con_lo_que_tocaba": medido.map(|v| pagos_elegidos(v, &tocaba)),
        "sha256": huella});
    apunta(c, &apunte)?;
    // Desde aquí este cierre ya está repasado
    fs::rename(&nuevo, &vale)?;
    da_por_vigente(c, dia)
}

/// Una línea más en `repaso.jsonl`, y en la pantalla.
fn apunta(c: &Carpeta, que: &Value) -> Resultado<()> {
    println!("{que}");
    let ruta = c.0.join("repaso.jsonl");
    let mut libro = fs::read(&ruta).unwrap_or_default();
    libro.extend(format!("{que}\n").bytes());
    Ok(write_atomic(&ruta, &libro)?)
}

/// Al llegar el archivo atrasado se completa sólo la serie que falta, con el modelo de entonces.
fn completa_caminos(c: &Carpeta, hasta: &str, cuentas: &[[f64; 2]]) -> Resultado<()> {
    for dia in c.dias("cierres", "tratos", hasta) {
        if !c.de("cierres", &dia, "pagos").is_file()
            || !c.de("caminos", &dia, "txt").is_file()
            || c.de("caminos_pagos", &dia, "txt").is_file()
        {
            continue;
        }
        let Some(antes) = c
            .dias("aprendido", "bin", &dia)
            .into_iter()
            .rev()
            .find(|d| d < &dia)
        else {
            continue;
        };
        let tratos = c.de("cierres", &dia, "tratos");
        let mut cierre = Cierre::lee(abre(&tratos)?, &lee_contratos(&c.0.join("contratos.json"))?)?;
        lee_tramos(&mut cierre, &c.0)?;
        let con_pagos = pagos_si_valen(&mut cierre, &tratos)?;
        let sabe = lee_aprendido(&c.de("aprendido", &antes, "bin"))?;
        let visto = cierre.mira(Some(&sabe))?;
        prueba(
            c,
            &dia,
            &visto,
            &lo_decidido(c, &antes)?,
            cuentas,
            con_pagos,
        )?;
    }
    Ok(())
}

/// Un cierre repasado antes de tener sus pagos: hay que pedir otra vez sus tratos. Cada uno, una vez.
fn sin_contar(c: &Carpeta, hasta: &str, vistos: &mut BTreeSet<String>) -> Option<String> {
    (c.dias("caminos", "txt", hasta).into_iter())
        .filter(|d| c.de("cierres", d, "pagos").is_file())
        .filter(|d| !c.de("caminos_pagos", d, "txt").is_file())
        .find(|d| vistos.insert(d.clone()))
}

fn todos(carpeta: &Path, cuentas: &[[f64; 2]], corrida: Option<(&Path, bool)>) -> Resultado<()> {
    let c = Carpeta(std::path::absolute(carpeta)?);
    // Dos a la vez se pisarían. Se suelta solo si el programa se corta
    let cerrojo = c.0.join("repaso.lock");
    let cerrojo = fs::File::create(&cerrojo).map_err(|e| format!("{}: {e}", cerrojo.display()))?;
    if cerrojo.try_lock().is_err() {
        return Err("ya hay otro repaso en marcha".into());
    }
    let (contratos, cierres) = (c.0.join("contratos.json"), c.0.join("cierres"));
    let mut hecho = "0".to_string();
    if let Some(ultimo) = c.dias("aprendido", "bin", "99999999").pop() {
        // Por si la vez anterior se cortó justo antes de decirlo
        da_por_vigente(&c, &ultimo)?;
        hecho = ultimo;
    }
    let mut vistos = BTreeSet::new();
    loop {
        // Conservar los tratos mientras falte calcular la segunda serie, y como mucho los de dos cierres.
        let quedan = c.dias("cierres", "tratos", &hecho);
        for (i, d) in quedan.iter().enumerate() {
            if i + 2 < quedan.len()
                || !c.de("caminos", d, "txt").is_file()
                || c.de("caminos_pagos", d, "txt").is_file()
            {
                fs::remove_file(c.de("cierres", d, "tratos"))?;
            }
        }
        let falta = sin_contar(&c, &hecho, &mut vistos).unwrap_or_default();
        let dia = guion(
            "cierres_bolsa.py",
            &[&contratos, &cierres, Path::new(&hecho), Path::new(&falta)],
        )?;
        completa_caminos(&c, &hecho, cuentas)?;
        if dia.is_empty() {
            // Con los pagos recién bajados puede quedar otro
            if !falta.is_empty() || sin_contar(&c, &hecho, &mut vistos.clone()).is_some() {
                continue;
            }
            println!("nada nuevo que repasar");
            return Ok(());
        }
        if c.dias("cierres", "npz", &dia).len() >= CIERRES {
            if let Err(e) = repasa(&c, &dia, cuentas, corrida) {
                apunta(&c, &json!({"cierre": dia, "fallo": e.to_string()}))?;
                return Err(e);
            }
        }
        hecho = dia;
    }
}

/// El tope de la cuenta entera, si se pide como al programa.
fn lee_tope() -> Resultado<Option<f64>> {
    let Ok(x) = env::var("TG_CARTERA_TOPE") else {
        return Ok(None);
    };
    let x = x.parse().ok().filter(|x| (1.0..=20.0).contains(x));
    Ok(Some(x.ok_or("TG_CARTERA_TOPE va de 1 a 20")?))
}

fn simula(archivos: [&str; 3], cuenta: f64, veces: f64, como: Option<&str>) -> Resultado<()> {
    let [tratos, contratos, aprendido] = archivos.map(Path::new);
    let mut cierre = Cierre::lee(abre(tratos)?, &lee_contratos(contratos)?)?;
    lee_tramos(&mut cierre, contratos.parent().unwrap_or(Path::new("")))?;
    lee_pagos(&mut cierre, tratos)?;
    // Lo que puede quitar un contrato, o el archivo con la regla
    let pierde = como.map(|x| x.parse().unwrap_or(QUITA_NORMAL));
    let regla = como.filter(|x| x.parse::<f64>().is_err());
    let corrida = Corrida {
        cuenta,
        veces,
        cada_uno: pierde.map(|x| [en_uno(x), x]),
        suelta: como.map(|_| SUELTA),
        juntos: como.map(|_| JUNTOS),
        entre_todos: lee_tope()?,
        cierra: match regla {
            Some(ruta) => {
                let regla = Cierra::lee(&fs::read_to_string(ruta)?).ok_or("la regla no vale")?;
                vec![(cierre.empieza, regla)]
            }
            None => Vec::new(),
        },
        pone: Vec::new(),
        desde: cierre.empieza,
        hasta: cierre.vuelve,
        contratos: cierre.nombres().map(str::to_owned).collect(),
    };
    let sabe = lee_aprendido(aprendido)?;
    let c = cierre.mira(Some(&sabe))?.como_el_programa(&corrida)?;
    if let Some(pagos) = c.pagos {
        println!("financiación en partes de la cuenta: {pagos:+.8}");
    }
    let mut suyos: Vec<_> = c.de_cada_uno.iter().collect();
    suyos.sort_by(|a, b| a.1.total_cmp(b.1));
    let dice = |v: &[(&String, &f64)]| -> String {
        v.iter().map(|(s, x)| format!(" {s} {x:+.2}")).collect()
    };
    println!(
        "cierre del {}: {}, {} órdenes llenas\nlos que más quitaron, en dólares:{}\nlos que más dieron:{}",
        del_al(&cierre),
        por_ciento(c.gana),
        c.llenas,
        dice(&suyos[..suyos.len().min(3)]),
        dice(&suyos[suyos.len().saturating_sub(3)..])
    );
    Ok(())
}

fn ejecutar() -> Resultado<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    if let ["--simula", tratos, contratos, aprendido, cuenta, veces, ref como @ ..] = *args {
        return simula(
            [tratos, contratos, aprendido],
            cuenta.parse()?,
            veces.parse()?,
            como.first().copied(),
        );
    }
    let (args, corrida) = match args.as_slice() {
        [a @ .., "--corrida", donde, "--de-verdad"] => (a, Some((Path::new(*donde), true))),
        [a @ .., "--corrida", donde] => (a, Some((Path::new(*donde), false))),
        a => (a, None),
    };
    let una = |x: &&str| -> Resultado<[f64; 2]> {
        let (cuenta, caida) = (x.split_once('=')).ok_or("cada cuenta va como DOLARES=CAIDA")?;
        Ok([cuenta.parse()?, caida.parse()?])
    };
    let [carpeta, cuentas @ ..] = args else {
        return Err("falta la carpeta".into());
    };
    let cuentas = cuentas.iter().map(una).collect::<Resultado<Vec<_>>>()?;
    let bien = |[cuenta, caida]: &[f64; 2]| *cuenta > 0.0 && (0.01..1.0).contains(caida);
    if cuentas.is_empty() || !cuentas.is_sorted_by(|a, b| a[0] < b[0]) || !cuentas.iter().all(bien)
    {
        return Err("las cuentas van de menos a más, y la caída entre 0,01 y 1".into());
    }
    todos(Path::new(carpeta), &cuentas, corrida)
}

fn main() {
    if let Err(e) = ejecutar() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn un_archivo_vacio_no_es_un_cierre() {
        let mut dias = vec![caminos(&[50.0]); 7];
        dias.push(String::new());
        assert!(lee_caminos(&dias).is_err());
    }

    #[test]
    fn el_sustituto_no_calibra_dinero_real() {
        assert!(admite_comparacion(true, false).is_err());
        assert!(admite_comparacion(true, true).is_ok());
        assert!(admite_comparacion(false, false).is_ok());
    }

    #[test]
    fn la_marcha_reduce_en_el_instante_exacto() {
        let m = Marcha::lee("BOLSA PONE abierta=1 cerrada=1 caduca=1000\nBOLSA CUENTA 999 patrimonio=50\nBOLSA CUENTA 1000 patrimonio=50");
        assert_eq!(m.pone, vec![(999, 1.), (1000, 0.5)]);
    }

    const CIERRA: u64 = 1_797_642_000_000;

    /// Un cierre en el que no se negoció nada, del 19 al 20 de diciembre de 2026.
    fn vacio() -> Cierre {
        let mut b = b"TRATOS1\0".to_vec();
        b.extend(CIERRA.to_le_bytes());
        b.extend([48u32, 1].map(u32::to_le_bytes).as_flattened());
        b.extend(b"AAAUSDT");
        b.resize(b.len() + 25 + 2 * 337 * 8 + 2 * 4, 0);
        let regla = |tipo: &str| {
            json!({"filterType": tipo, "tickSize": "0.01", "minPrice": "0.01", "maxPrice": "1000000",
                "stepSize": "0.01", "minQty": "0.01", "maxQty": "1000", "notional": "5",
                "multiplierUp": "1.10", "multiplierDown": "0.90"})
        };
        let filtros = [
            "PRICE_FILTER",
            "LOT_SIZE",
            "MARKET_LOT_SIZE",
            "PERCENT_PRICE",
            "MIN_NOTIONAL",
        ]
        .map(regla);
        let uno = json!({"symbol": "AAAUSDT", "status": "TRADING", "contractType": "TRADIFI_PERPETUAL",
            "underlyingType": "EQUITY", "quoteAsset": "USDT", "marginAsset": "USDT", "onboardDate": 0,
            "deliveryDate": 9_000_000_000_000_u64, "filters": filtros});
        Cierre::lee(&b[..], &json!({"symbols": [uno]})).unwrap()
    }

    /// Lo que dan las que no miran a todos a la vez en treinta cierres con esas cuentas. La que más pone gana más, y se mueve más.
    fn caminos(cuentas: &[f64]) -> String {
        let mut texto = String::new();
        let mut pon = |con: &str, que: &str, trozos: &[f64]| {
            let trozos: Vec<_> = trozos.iter().map(f64::to_string).collect();
            texto += &format!("{con} {que} {}\n", trozos.join(" "));
        };
        for (cuenta, [veces, quita, ..]) in
            (cuentas.iter()).flat_map(|c| MANERAS[..3].iter().map(move |m| (c, m)))
        {
            let con = format!("{cuenta} {veces} {quita}");
            let pone = veces / 14.0 * quita / 0.18;
            for k in 0..30 {
                let total = 0.22 * pone.sqrt() + 0.06 * pone * f64::from(k * 7 % 30 - 15) / 9.0;
                let mut trozos = [(total + 0.06 * pone) / BLOQUE as f64; BLOQUE];
                trozos[9] -= 0.06 * pone;
                pon(&con, "cierre", &trozos);
                trozos[5] -= 0.25 * pone;
                pon(&con, "golpe", &trozos);
            }
        }
        texto
    }

    /// El caso que debe fallar: a un cierre le falta el pago de un contrato y el repaso se para ahí cada semana.
    #[test]
    fn unos_pagos_que_no_valen_se_quitan_y_se_sigue() {
        let tratos = std::env::temp_dir().join(format!("pagos_{}.tratos", std::process::id()));
        let pagos = tratos.with_extension("pagos");
        fs::write(&pagos, r#"{"OTRO":[[0,0.0]]}"#).unwrap();
        let mut cierre = vacio();
        assert!(lee_pagos(&mut cierre, &tratos).is_err() && pagos.exists());
        assert!(!pagos_si_valen(&mut cierre, &tratos).unwrap() && !pagos.exists());
        assert!(!pagos_si_valen(&mut cierre, &tratos).unwrap());
    }

    /// El caso que debe fallar: los cierres repasados antes de contar los pagos dejan al programa sin contarlos nunca más.
    #[test]
    fn el_cierre_repasado_sin_pagos_se_pide_una_vez() {
        let c = Carpeta(std::env::temp_dir().join(format!("sin_contar_{}", std::process::id())));
        let pon = |que: &str, dia: &str, tipo: &str| {
            let ruta = c.de(que, dia, tipo);
            fs::create_dir_all(ruta.parent().unwrap()).unwrap();
            fs::write(ruta, "x").unwrap();
        };
        for dia in ["20261205", "20261212", "20261219"] {
            pon("caminos", dia, "txt");
        }
        let mut vistos = BTreeSet::new();
        let mut pide = || sin_contar(&c, "20261219", &mut vistos);
        // Sin sus pagos, los tratos no sirven de nada.
        assert_eq!(pide(), None);
        for dia in ["20261205", "20261212", "20261219"] {
            pon("cierres", dia, "pagos");
        }
        pon("caminos_pagos", "20261212", "txt");
        assert_eq!(pide().as_deref(), Some("20261205"));
        assert_eq!(pide().as_deref(), Some("20261219"));
        assert_eq!(pide(), None);
        fs::remove_dir_all(&c.0).unwrap();
    }

    #[test]
    fn falta_un_pago_y_se_decide_sin_ninguno() {
        let dias = ["20261212".to_owned(), "20261219".to_owned()];
        let falta = |que: &str, dia: &str| !(que == "caminos_pagos" && dia == "20261212");
        assert_eq!(serie(&dias, falta), "caminos");
        assert_eq!(serie(&dias, |q, _| q != "pagos"), "caminos");
        assert_eq!(serie(&[], |_, _| true), "caminos");
        // Lo de verdad se compara siempre sin pagos: que no los tenga no impide decidir con ellos
        assert_eq!(serie(&dias, |q, _| q != "verdad"), "caminos_pagos");
    }

    /// El caso que debe fallar: que lo que dan los cierres de verdad no cambie nada, o que se decida con caminos a medias.
    #[test]
    fn cuanto_poner_sale_de_los_cierres_y_de_lo_que_se_cumple() {
        let cuentas = [[50.0, 0.63], [6600.0, 0.3]];
        let texto = caminos(&[50.0, 6600.0]);
        let con = |texto: &str, cumple: f64| -> Resultado<Vec<Manera>> {
            cuanto(&lee_caminos(&[texto.to_owned()])?, cumple, &cuentas)
        };
        let salen = con(&texto, 0.5).unwrap();
        assert!(salen.iter().all(|m| m[3] == 0.0));
        assert!(salen[0][0] == 50.0 && salen[1][0] == 6600.0 && salen.iter().all(|m| m[1] > 1.0));
        let pone = |m: &Manera| m[1] * m[2];
        // Se acepta que baje menos, y pone menos
        assert!(pone(&salen[1]) < pone(&salen[0]), "{salen:?}");
        let menos = con(&texto, 0.1).unwrap();
        assert!(
            menos.iter().zip(&salen).all(|(a, b)| pone(a) < pone(b)),
            "{menos:?}"
        );
        assert!(con(&texto, 0.0).unwrap().iter().all(|m| m[1] == 0.0));
        // Falta una línea, sobra una cuenta, falta otra, o no se entiende
        let sin_la_primera = texto.split_once('\n').unwrap().1;
        assert!(con(sin_la_primera, 0.5).is_err() && con(&caminos(&[50.0]), 0.5).is_err());
        assert!(con(&caminos(&[50.0, 500.0, 6600.0]), 0.5).is_ok());
        for mal in [
            "50 7 0.09 cierre 0.1",
            "50 7 0.09",
            "50 7 x cierre 1",
            "50 7 0.09 otra 1",
        ] {
            assert!(con(&format!("{texto}{mal}\n"), 0.5).is_err(), "{mal}");
        }
        let nan = format!("50 7 0.09 cierre {}\n", ["nan"; BLOQUE].join(" "));
        assert!(con(&format!("{texto}{nan}"), 0.5).is_err());
    }

    /// El caso que debe fallar: que lo elegido no se pueda decir en la regla, o que la cuenta en la que no hay que operar vaya con la
    /// de otra.
    #[test]
    fn lo_elegido_se_escribe_como_la_regla_que_lee_el_programa() {
        let pone = [
            [500.0, 14.0, 0.18, 25.0, 0.9],
            [50.0, 14.0, 0.18, 12.0, 0.0],
            [6600.0, 7.0, 0.09, 0.0, 0.0],
        ];
        let espera = json!([
            {"desde": 0.0, "veces": 14.0, "pierde": 0.18, "en_uno": 1.12, "aversion": 12.0},
            {"desde": 158.0, "veces": 14.0, "pierde": 0.18, "en_uno": 1.12, "aversion": 25.0, "garantia": 0.9},
            {"desde": 1817.0, "veces": 7.0, "pierde": 0.09, "en_uno": 0.56},
        ]);
        assert_eq!(como_regla(&pone), Some(espera));
        assert_eq!(como_regla(&[pone[0], [2e3, 0.0, 0.09, 0.0, 0.0]]), None);
    }

    /// El caso que debe fallar: que lo nuevo se compare con lo de siempre teniendo menos cierres, o que se quede en el papel.
    #[test]
    fn mirar_a_todos_a_la_vez_cuenta_cuando_esta_en_todos_los_cierres() {
        let texto = caminos(&[50.0]);
        // Gana el doble que la mejor de las otras y se mueve lo mismo
        let nueva = |cierres: usize, sin_tope: &str| -> String {
            (texto
                .lines()
                .filter_map(|l| l.strip_prefix("50 14 0.18 "))
                .take(2 * cierres))
            .map(|l| {
                let mut va: Vec<String> = l.split(' ').map(String::from).collect();
                va[2] = (va[2].parse::<f64>().unwrap() + 0.22).to_string();
                format!("50 14 0.18 12{sin_tope} {}\n", va.join(" "))
            })
            .collect()
        };
        let con = |texto: String| {
            let salen = cuanto(&lee_caminos(&[texto]).unwrap(), 0.5, &[[50.0, 0.63]]);
            salen.unwrap()[0]
        };
        let antes = con(texto.clone());
        for (sin_tope, marca) in [("", 0.0), (" 0.9", 0.9)] {
            assert_eq!(con(texto.clone() + &nueva(29, sin_tope)), antes);
            let [_, veces, quita, aversion, sin] = con(texto.clone() + &nueva(30, sin_tope));
            assert!(antes[3] == 0.0 && aversion >= 12.0 && sin == marca);
            // Si no se defiende entera, todo en la misma parte
            let g = veces / 14.0;
            assert!((quita / 0.18 - g).abs() < 1e-12 && (12.0 / aversion - g).abs() < 1e-12);
        }
        // Lo que se escribe es lo que se lee
        for m in de_cuantas(500.0) {
            let texto = escribe_manera(&m);
            let campos: Vec<_> = texto.split(' ').collect();
            assert_eq!(lee_manera(&campos), Some(m));
        }
        for mal in [
            "50 7",
            "50 7 0.09 0",
            "50 7 0.09 -1",
            "50 7 0.09 12 3",
            "50 7 0.09 0 0.9",
            "50 7 0.09 12 0",
            "50 7 0.09 12 0.9 1",
            "50 7 0.09 x",
        ] {
            let campos: Vec<_> = mal.split(' ').collect();
            assert_eq!(lee_manera(&campos), None, "{mal}");
        }
    }

    #[test]
    fn lo_que_hizo_el_programa_se_lee_de_lo_que_apunta() {
        let carpeta = env::temp_dir().join(format!("repasa_cierre_{}", std::process::id()));
        fs::create_dir_all(&carpeta).unwrap();
        let minuto = |m: u64| CIERRA - 120 * 60_000 + m * 60_000;
        let tramo = |de: u64, a: u64, ejecuciones: Value, quedan: Value, precios: Value| {
            json!({"corte_ms": minuto(de), "precios": precios, "hechos": {"inicio_ms": minuto(de), "fin_ms": minuto(a),
                "ejecuciones": ejecuciones, "posiciones_fin": quedan}})
            .to_string()
        };
        let orden = |moneda: &str, cantidad: f64, precio: f64, comision: f64| json!({"moneda": moneda, "cantidad": cantidad, "precio": precio, "comision": comision, "espera": true});
        let detalle = [
            // Antes de cerrar la bolsa: sólo cuenta lo que queda
            tramo(
                0,
                60,
                json!([orden("CCC", 1.0, 5.0, 9.0)]),
                json!({"CCC": 1.0}),
                json!({"CCC": [5.0, 9.0]}),
            ),
            tramo(
                130,
                180,
                json!([orden("AAA", 2.0, 100.0, 0.1), orden("CCC", -1.0, 11.0, 0.0)]),
                json!({"AAA": 2.0}),
                json!({"AAA": [100.0, 101.0], "CCC": [10.0, 11.0]}),
            ),
            tramo(
                180,
                240,
                json!([orden("AAA", -2.0, 103.0, 0.0)]),
                json!({}),
                json!({"AAA": [101.0, 103.0]}),
            ),
            // Otra vez en marcha, con otra cosa
            tramo(
                300,
                360,
                json!([orden("BBB", -1.0, 50.0, 0.0)]),
                json!({"BBB": -1.0}),
                json!({"BBB": [50.0, 49.0]}),
            ),
            // Ya ha pasado
            tramo(
                120 + 49 * 60,
                121 + 49 * 60,
                json!([orden("BBB", 9.0, 1.0, 0.0)]),
                json!({}),
                json!({"BBB": [1.0, 1.0]}),
            ),
            "{\"corte_ms\": 17".into(),
        ];
        fs::write(carpeta.join("detalle_bolsa.jsonl"), detalle.join("\n")).unwrap();
        let dice = |m: u64, hay: f64| {
            format!(
                "BOLSA CUENTA {} patrimonio={hay:.4} posiciones=0\n",
                minuto(m)
            )
        };
        let salida = |nombre: &str, texto: String| fs::write(carpeta.join(nombre), texto).unwrap();
        salida(
            "salida_1.txt",
            format!(
                "{}{}BOLSA TAMANO 2 veces 1000.00: 26 monedas\n{}",
                dice(0, 900.0),
                dice(130, 1000.0),
                dice(181, 7.0)
            ),
        );
        salida(
            "salida_2.txt",
            format!(
                "BOLSA APRENDIDO hasta=1 sha256=abc\nBOLSA EN UNO 0.56 PIERDE 0.09: cada contrato, lo suyo\nBOLSA SUELTA 0.05: si todo se mueve\nBOLSA JUNTOS 48: con posición en tantos\nBOLSA PONE abierta=1 cerrada=0.5 caduca={3}\n{}BOLSA SALE YA BBB: de 2 a 1\nBOLSA TAMANO 7 veces 2000.00: 0 monedas\nBOLSA CERRADA {} CON 2000 DOLARES {{\"desde\":0.0,\"veces\":null,\"margen\":0.2}}\nBOLSA CERRADA {} CON 6000 DOLARES {{\"desde\":5000,\"aversion\":12,\"garantia\":0.9}}\nBOLSA CERRADA {2} CON 6000 DOLARES {{\"veces\":0}}\nBOLSA PONE abierta=1 cerrada=0 caduca=no\n{4}",
                // Pone la mitad, y el archivo ha caducado: la mitad de la mitad
                dice(300, 8000.0),
                minuto(300),
                minuto(330),
                minuto(299),
                dice(340, 8000.0)
            ),
        );
        let hizo = lo_que_hizo(&carpeta, &vacio()).unwrap();
        let [uno, otro] = &hizo[..] else {
            panic!("estuvo en marcha dos veces: {}", hizo.len())
        };
        // 1,9 que gana AAA en el primero y 4 en el segundo, y 1 de CCC
        assert!(
            (uno.gana - 6.9 / 1000.0).abs() < 1e-12 && uno.huella.is_none(),
            "{}",
            uno.gana
        );
        let c = &uno.corrida;
        assert_eq!(
            (c.cuenta, c.veces, c.desde, c.hasta),
            (1000.0, 2.0, minuto(130), minuto(240))
        );
        assert!(c.contratos.iter().eq(["AAA", "CCC"]));
        assert!((otro.gana - 1.0 / 8000.0).abs() < 1e-12 && otro.huella.as_deref() == Some("abc"));
        assert_eq!((otro.corrida.cuenta, otro.corrida.veces), (8000.0, 7.0));
        // Lo que ponía, desde que lo dijo
        assert_eq!(c.pone, [(minuto(0), 1.0)]);
        assert_eq!(otro.corrida.pone, [(minuto(300), 0.25), (minuto(340), 0.0)]);
        assert_eq!(
            (c.cada_uno, otro.corrida.cada_uno),
            (None, Some([0.56, 0.09]))
        );
        assert_eq!((c.suelta, otro.corrida.suelta), (None, Some(0.05)));
        assert_eq!((c.juntos, otro.corrida.juntos), (None, Some(48)));
        // Cada regla con la hora en que empezó a mandar. La que no se entiende no cuenta
        let regla = |x: &str| Cierra::lee(x).unwrap();
        let (una, luego) = (
            regla(r#"{"margen":0.2}"#),
            regla(r#"{"desde":5000,"aversion":12,"garantia":0.9}"#),
        );
        assert!(c.cierra.is_empty());
        assert_eq!(
            otro.corrida.cierra,
            [(minuto(300), una), (minuto(330), luego)]
        );
        let antes = Marcha::lee("BOLSA EN UNO 0.3: cada contrato, lo suyo");
        assert_eq!(antes.cada_uno, Some([0.3, 0.09]));
        // Sin lo que dice de su cuenta no se inventa
        fs::remove_file(carpeta.join("salida_2.txt")).unwrap();
        assert!(lo_que_hizo(&carpeta, &vacio()).is_err());
        fs::write(carpeta.join("detalle_bolsa.jsonl"), &detalle[0]).unwrap();
        assert!(lo_que_hizo(&carpeta, &vacio()).unwrap().is_empty());
        fs::remove_dir_all(&carpeta).unwrap();
    }

    #[test]
    fn se_dice_como_se_habla() {
        assert_eq!(del_al(&vacio()), "19 al 20 de diciembre de 2026");
        assert_eq!(
            (por_ciento(0.0426), por_ciento(-0.1)),
            ("+4,3 %".into(), "-10,0 %".into())
        );
        assert_eq!(
            [50.0, 999.6, 6600.0, 20_000.0].map(dolares),
            ["50", "1.000", "6.600", "20.000"]
        );
    }
}
