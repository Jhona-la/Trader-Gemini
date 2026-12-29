//! dirige LIBRO.json SESIONES.csv CARPETA SALDO PICO
//! Reconstruye todo al cierre. No conecta con la cartera ni da órdenes.
use chrono::NaiveDate;
use quantum_engine::cartera_viva::{Cierra, Repartidor};
use risk_engine::director::{repartir, Cuenta, Director, Escala, Par};
use risk_engine::tamano_cartera::CIERRES_AL_ANO;
use risk_engine::ville_e_process::VilleEProcess;
use serde::{Deserialize, Serialize};
use serde_json::{json, value::RawValue, Value};
use std::{env, fs, io::Write, path::Path};

type Resultado<T> = Result<T, Box<dyn std::error::Error>>;
type Fila<'a> = [&'a str; 8];
const TIPOS: [&str; 2] = ["noche", "cierre"];
/// Las que hay al año de cada una: cinco por semana, y un cierre.
const AL_ANO: [usize; 2] = [5 * CIERRES_AL_ANO, CIERRES_AL_ANO];
pub(crate) const CABECERA: &str = "día;tipo;saldo;parte;regla;de_verdad;simulado;origen";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Libro {
    caida: f64,
    quita: Vec<String>,
    noche: Vec<Escalon>,
    cierre: Vec<Escalon>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Escalon {
    desde: f64,
    dispersion: f64,
    reglas: Vec<Regla>,
    #[serde(skip)]
    titular: usize,
    #[serde(skip)]
    apuestas: Vec<VilleEProcess>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Regla {
    id: String,
    texto: Box<RawValue>,
    suerte: f64,
    promesa: Vec<Punto>,
    #[serde(skip)]
    director: Director,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Punto {
    saldo: f64,
    noches: Vec<(f64, f64)>,
}

#[derive(Serialize)]
struct Salida<'a> {
    origen_noche: (f64, String),
    pone: [f64; 2],
    caduca: i64,
    quita: &'a [String],
    reglas: [Value; 1],
    cierres: [Value; 1],
}

fn exige(vale: bool, motivo: &str) -> Resultado<()> {
    vale.then_some(()).ok_or_else(|| motivo.into())
}

fn numero(s: &str) -> Resultado<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("número inválido «{s}»").into())
}

// Las dos columnas de repasa_noche/sesiones.rs toman el logaritmo de una razón positiva y finita.
fn rendimiento(s: &str) -> Resultado<f64> {
    let g = numero(s)?;
    exige(
        (f64::from_bits(1).ln()..=f64::MAX.ln()).contains(&g),
        "logaritmo imposible",
    )?;
    Ok(g)
}

impl Punto {
    fn cifras(&self, suerte: f64) -> (f64, f64) {
        let n = self.noches.len() as f64;
        let media = self.noches.iter().map(|p| p.0).sum::<f64>() / n;
        let suma: f64 = self.noches.iter().map(|p| (p.0 - media).powi(2)).sum();
        (media - media.max(0.0) * suerte, (suma / (n - 1.0)).sqrt())
    }

    fn vale(&self, suerte: f64) -> bool {
        let (m, d) = self.cifras(suerte);
        let sana = |&(g, v): &(f64, f64)| {
            v > -1.0 && v <= 0.0 && g.exp_m1() > -1.0 && g.exp_m1().is_finite()
        };
        let util = self.noches.len() >= 2 && m > 0.0 && d > 0.0 && d.is_finite();
        util && self.noches.iter().all(sana)
    }
}

impl Regla {
    fn vecinos(&self, saldo: f64) -> (&Punto, &Punto, f64) {
        let s = saldo.clamp(50.0, 20_000.0);
        let i = self.promesa.partition_point(|p| p.saldo < s).max(1);
        let (a, b) = (&self.promesa[i - 1], &self.promesa[i]);
        (a, b, (s / a.saldo).ln() / (b.saldo / a.saldo).ln())
    }

    fn cifras(&self, saldo: f64) -> (f64, f64) {
        let (a, b, u) = self.vecinos(saldo);
        let (m, d) = a.cifras(self.suerte);
        let (n, e) = b.cifras(self.suerte);
        (m + u * (n - m), d + u * (e - d))
    }

    fn parte(&self, mut cuenta: Cuenta, al_ano: usize) -> Resultado<f64> {
        let (a, b, _) = self.vecinos(cuenta.saldo);
        let curva = |p: &Punto| {
            Escala::de_noches(p.saldo, &p.noches, self.suerte, cuenta.caida, al_ano)
                .ok_or("no se pudo calcular la curva")
        };
        cuenta.anterior = (cuenta.anterior * (cuenta.saldo / 20_000.0).max(1.0)).min(1.0);
        let f = self.director.entre_escalas(&curva(a)?, &curva(b)?, cuenta);
        Ok(repartir(cuenta, f, 0.0).0)
    }
}

/// ¿Haría caso la cartera a esa regla? Delante va la que no dice nada, si no empieza en cero.
fn admite(texto: &str, desde: f64, noche: bool, quita: &[String]) -> bool {
    let lista = [if desde > 0.0 { "{}," } else { "" }, texto].concat();
    let (reglas, cierres) = match noche {
        true => (lista.as_str(), ""),
        false => ("{}", lista.as_str()),
    };
    let quita = json!(quita);
    Repartidor::admite(
        format!(r#"{{"quita":{quita},"reglas":[{reglas}],"cierres":[{cierres}]}}"#).as_bytes(),
    )
}

fn preparar(lista: &mut [Escalon], noche: bool, quita: &[String]) -> Resultado<()> {
    #[derive(Deserialize)]
    struct Texto {
        desde: f64,
    }
    let suben = lista.windows(2).all(|p| p[0].desde < p[1].desde);
    let cero = lista.first().is_some_and(|e| e.desde == 0.0);
    exige(suben && cero, "escalones inválidos")?;
    let mut nombres = std::collections::BTreeSet::new();
    for e in lista {
        let escala = 3.0 * e.dispersion;
        let valida = !e.reglas.is_empty() && escala > 0.0 && escala.is_finite();
        exige(valida, "lista o dispersión inválida")?;
        for r in &e.reglas {
            let texto = r.texto.get();
            let id = &r.id;
            let bien = admite(texto, e.desde, noche, quita)
                && !id.trim().is_empty()
                && !id.contains([';', '\n', '\r', '|'])
                && nombres.insert(id.clone())
                && texto.starts_with('{')
                && serde_json::from_str::<Texto>(texto)?.desde == e.desde
                && (0.0..1.0).contains(&r.suerte)
                && r.promesa.first().is_some_and(|p| p.saldo == 50.0)
                && r.promesa.last().is_some_and(|p| p.saldo == 20_000.0)
                && r.promesa.windows(2).all(|p| p[0].saldo < p[1].saldo)
                && r.promesa.iter().all(|p| p.vale(r.suerte));
            exige(bien, &format!("regla o promesa inválida «{id}»"))?;
        }
        if noche {
            exige(
                Repartidor::distintas(e.reglas.iter().map(|r| r.texto.get())),
                "dos identificadores para la misma regla nocturna",
            )?;
        } else {
            let mut vistas = Vec::new();
            for r in &e.reglas {
                let regla = Cierra::lee(r.texto.get()).ok_or("cierre inválido")?;
                exige(
                    !vistas.contains(&regla),
                    "dos identificadores para el mismo cierre",
                )?;
                vistas.push(regla);
            }
        }
        e.apuestas = vec![nueva()?; e.reglas.len()];
    }
    Ok(())
}

fn nueva() -> Resultado<VilleEProcess> {
    Ok(VilleEProcess::with_bounds(0.05, 0.25, 0.90)?)
}

impl Escalon {
    fn umbral(&self) -> f64 {
        20.0 * (self.reglas.len() - 1) as f64
    }

    fn elegir(&mut self, simulados: &[f64]) -> Resultado<Vec<Value>> {
        let antes = self.titular;
        let umbral = self.umbral();
        let mut maxima = 0.0;
        let mut pruebas = Vec::new();
        for (j, v) in self.apuestas.iter_mut().enumerate() {
            if j == antes {
                continue;
            }
            let diferencia = simulados[j] - simulados[antes];
            exige(diferencia.is_finite(), "diferencia fuera de rango")?;
            // Un resultado favorable aislado cuenta como mucho 1,2 dispersiones, y uno malo hasta 3. El 5 % de equivocarse es
            // sobre esto recortado y en cada tramo entre dos cambios, no en toda la vida.
            let x = (diferencia / (3.0 * self.dispersion)).clamp(-1.0, 0.4);
            let evidencia = v.update(x);
            pruebas.push(json!({"id":self.reglas[j].id,"simulado":simulados[j],
                "diferencia":diferencia,"senal":x,"apuesta":v.last_lambda,
                "evidencia":evidencia,"noches":v.count}));
            if evidencia >= umbral && evidencia > maxima {
                self.titular = j;
                maxima = evidencia;
            }
        }
        if antes != self.titular {
            self.apuestas.fill(nueva()?);
        }
        Ok(pruebas)
    }

    fn cerrar(&mut self, filas: &[Fila], saldo: f64, parte: f64) -> Resultado<Value> {
        let [dia, tipo, ..] = filas[0];
        let antes = self.titular;
        let mut datos = vec![None; self.reglas.len()];
        let mut operada = None;
        for &[_, _, s, p, id, real, sim, origen] in filas {
            exige(
                matches!(origen, "cuenta" | "cinta") && origen == filas[0][7],
                "origen inválido o mezclado",
            )?;
            exige(
                real.is_empty() || (origen == "cuenta" && parte > 0.),
                "real sin cuenta expuesta",
            )?;
            let misma = numero(s)? == saldo && numero(p)? == parte;
            exige(misma, "saldo o parte distintos en la sesión")?;
            let indice = self.reglas.iter().position(|r| r.id == id);
            let j = indice.ok_or_else(|| format!("LIBRO no admite «{id}» en ese escalón"))?;
            exige(datos[j].is_none(), "fecha y regla repetidas")?;
            datos[j] = Some(rendimiento(sim)?);
            if !real.is_empty() {
                exige(operada.is_none(), "dos reglas operadas")?;
                operada = Some((j, rendimiento(real)?));
            }
        }
        let todas: Option<Vec<_>> = datos.into_iter().collect();
        let sim = todas.ok_or("sesión incompleta")?;
        exige(
            operada.is_some() || parte == 0.0 || filas[0][7] == "cinta",
            "falta lo que dio de verdad",
        )?;
        let mut observacion = Value::Null;
        if let Some((j, real)) = operada {
            let r = &mut self.reglas[j];
            let (media, desvio) = r.cifras(saldo);
            let simulado = sim[j];
            let brecha = simulado - real;
            let x = (brecha - 0.5 * media) / (0.5 * desvio);
            let cifras = [real * simulado, simulado * simulado, brecha / media, x];
            exige(cifras.into_iter().all(f64::is_finite), "dato inválido")?;
            r.director.observar(Par {
                real,
                simulado,
                media,
                desvio,
            });
            exige(r.director.evidencia().is_finite(), "alarma fuera de rango")?;
            observacion = json!({"operada":r.id,"papel":parte == 0.0,"real":real,"simulado":simulado,"media":media,
                "desvio":desvio,"suerte":r.suerte,"confianza":r.director.confianza(),
                "alarma":r.director.evidencia(),"parado":r.director.parado()});
        }
        let pruebas = self.elegir(&sim)?;
        let motivo = match self.reglas.len() {
            1 => "El Consejo solo admite esta regla.",
            _ if antes == self.titular => "Ninguna rival alcanzó el umbral.",
            _ => "La rival alcanzó el umbral y mañana empiezan de nuevo las comparaciones.",
        };
        Ok(
            json!({"clase":"sesion","dia":dia,"tipo":tipo,"desde":self.desde,"saldo":saldo,
            "parte":parte,"anterior":self.reglas[antes].id,"elegida":self.reglas[self.titular].id,
            "simulado":sim[antes],"dispersion":self.dispersion,"umbral":self.umbral(),
            "observacion":observacion,"pruebas":pruebas,"motivo":motivo}),
        )
    }
}

/// El escalón de una sesión es el de la regla publicada la víspera, y desde entonces la cuenta puede haber cruzado la linde: si el
/// que toca por dinero no tiene las reglas de esa sesión, vale el que las tenga todas.
fn escalon(lista: &[Escalon], grupo: &[Fila], dinero: f64) -> usize {
    let suyo = lista.partition_point(|e| e.desde <= dinero) - 1;
    let tiene = |e: &Escalon| grupo.iter().all(|f| e.reglas.iter().any(|r| r.id == f[4]));
    let otro = || lista.iter().position(tiene).unwrap_or(suyo);
    if tiene(&lista[suyo]) {
        suyo
    } else {
        otro()
    }
}

/// Lo que deja a medias una publicación cortada. Tarda menos de un segundo: con una hora ya no es de nadie.
fn abandonado(tmp: &Path) -> bool {
    let hace = fs::metadata(tmp).and_then(|m| m.modified()).ok();
    hace.and_then(|t| t.elapsed().ok())
        .is_some_and(|t| t.as_secs() >= 3_600)
}

fn publicar(dir: &Path, archivos: [(&str, &[u8]); 3]) -> Resultado<()> {
    fs::create_dir_all(dir)?;
    let mut nuevos = Vec::new();
    // El primer temporal reserva la publicación. Se renombra el último.
    let resultado = (|| -> Resultado<()> {
        for (nombre, bytes) in archivos {
            let ruta = dir.join(nombre);
            let tmp = dir.join(format!(".{nombre}.tmp"));
            if abandonado(&tmp) {
                fs::remove_file(&tmp)?;
            }
            let mut f = fs::File::create_new(&tmp)?;
            nuevos.push((tmp, ruta));
            f.write_all(bytes)?;
            f.sync_all()?;
        }
        while let Some((tmp, ruta)) = nuevos.last() {
            fs::rename(tmp, ruta)?;
            nuevos.pop();
        }
        Ok(())
    })();
    for (tmp, _) in nuevos {
        let _ = fs::remove_file(tmp); // Solo temporales creados por esta ejecución.
    }
    resultado
}

fn leer_libro(datos: &[u8]) -> Resultado<Libro> {
    let mut l: Libro = serde_json::from_slice(datos)?;
    exige(l.caida > 0.0 && l.caida < 1.0, "caída inválida")?;
    preparar(&mut l.noche, true, &l.quita)?;
    preparar(&mut l.cierre, false, &l.quita)?;
    Ok(l)
}

#[cfg(feature = "repaso-noche")]
pub(crate) fn candidatas(
    datos: &[u8],
    saldo: f64,
) -> Resultado<(Vec<String>, Vec<(String, String)>, f64)> {
    let l = leer_libro(datos)?;
    let e = l
        .noche
        .into_iter()
        .rev()
        .find(|e| e.desde <= saldo)
        .ok_or("saldo sin escalón")?;
    Ok((
        l.quita,
        e.reglas
            .into_iter()
            .map(|r| (r.id, r.texto.get().to_owned()))
            .collect(),
        e.desde,
    ))
}

fn cotejar_libro(diario: &[u8], huella: &str) -> Resultado<()> {
    for linea in std::str::from_utf8(diario)?.lines() {
        let a: Value = serde_json::from_str(linea)?;
        let sesion = &a["par"]["sesion"];
        if a["estado"] == "aceptada" && !sesion.is_null() {
            exige(
                sesion["libro_sha256"].as_str() == Some(huella),
                "otro libro en el repaso",
            )?;
        }
    }
    Ok(())
}

pub(crate) fn historia_confirmada(ruta: &Path, libro: &[u8]) -> Resultado<String> {
    use quantum_engine::model_manifest::{sha256_file, sha256_hex};
    let dir = ruta.parent().ok_or("sin carpeta de historia")?;
    let bloqueo = dir.join("repaso.lock");
    if !bloqueo.try_exists()?
        && !dir.join("repaso.jsonl").try_exists()?
        && !dir.join("confirmado.json").try_exists()?
    {
        return Ok(fs::read_to_string(ruta)?);
    }
    let archivo = fs::File::open(bloqueo)?;
    archivo.try_lock_shared().map_err(|_| "repaso en curso")?;
    let (diario, pares, sesiones): (String, String, Option<String>) =
        serde_json::from_slice(&fs::read(dir.join("confirmado.json"))?)?;
    let apuntes = fs::read(dir.join("repaso.jsonl"))?;
    let csv = fs::read_to_string(ruta)?;
    exige(
        sesiones == Some(sha256_hex(csv.as_bytes()))
            && diario == sha256_hex(&apuntes)
            && pares == sha256_file(&dir.join("pares.csv"))?.1,
        "repaso sin confirmar",
    )?;
    cotejar_libro(&apuntes, &sha256_hex(libro))?;
    Ok(csv)
}

// Misma apertura que repasa_noche/corrida.rs::ventana, en UTC.
fn noche_terminada(fecha: NaiveDate, ahora: i64) -> bool {
    (13..=15)
        .filter_map(|h| fecha.and_hms_opt(h, 0, 0))
        .map(|t| t.and_utc().timestamp_millis())
        .find(|&t| strategy_core::bolsa_abierta::negocia(t as u64))
        .is_some_and(|t| ahora >= t + 1_800_000)
}

pub(crate) fn ejecutar(args: &[String]) -> Resultado<()> {
    let [libro, historia, dir, s, p] = args else {
        return Err("uso: dirige LIBRO.json SESIONES.csv CARPETA SALDO PICO".into());
    };
    let (saldo, pico) = (numero(s)?, numero(p)?);
    exige(saldo > 0.0 && pico >= saldo, "se exige 0 < saldo ≤ pico")?;
    let leer = |ruta: &str| fs::read_to_string(ruta).map_err(|e| format!("{ruta}: {e}"));
    let datos = leer(libro)?;
    let mut l = leer_libro(datos.as_bytes())?;
    let csv = historia_confirmada(Path::new(historia), datos.as_bytes())?;
    let mut lineas = csv.trim_start_matches('\u{feff}').lines();
    exige(lineas.next() == Some(CABECERA), "cabecera inválida")?;
    let mut filas: Vec<Fila> = Vec::new();
    for (i, l) in lineas.enumerate() {
        let campos: Vec<_> = l.split(';').collect();
        let error = |_| format!("línea {} incompleta", i + 2);
        filas.push(campos.try_into().map_err(error)?);
    }
    let mut diario = String::new();
    let mut cambios = String::new();
    let mut partes = [0.0; 2];
    let mut vistos = [None; 2];
    let mut ultima = None;
    let ahora = chrono::Utc::now();
    let hoy = (ahora - chrono::Duration::hours(5)).date_naive();
    for grupo in filas.chunk_by(|a, b| a[..2] == b[..2]) {
        let [dia, tipo, s, p, ..] = grupo[0];
        let fecha = NaiveDate::parse_from_str(dia, "%Y-%m-%d")?;
        let i = (tipo == "cierre") as usize;
        exige(tipo == TIPOS[i], "tipo inválido")?;
        let orden = ultima <= Some(fecha) && vistos[i] != Some(fecha);
        let exacta = dia.len() == 10 && fecha.to_string() == dia && fecha <= hoy;
        exige(dia >= "1970-01-01", "fecha anterior al origen Unix")?;
        exige(orden && exacta, "fecha repetida o inválida")?;
        if i == 0 && fecha == hoy {
            exige(
                noche_terminada(fecha, ahora.timestamp_millis()),
                "noche sin terminar",
            )?;
        }
        ultima = Some(fecha);
        vistos[i] = ultima;
        let (dinero, parte) = (numero(s)?, numero(p)?);
        let valido = dinero > 0.0 && (0.0..=1.0).contains(&parte);
        exige(valido, "saldo o parte inválidos")?;
        if grupo[0][7] == "cuenta" {
            partes[i] = parte;
        }
        let lista = if i == 0 { &mut l.noche } else { &mut l.cierre };
        let j = escalon(lista, grupo, dinero);
        let sesion = lista[j].cerrar(grupo, dinero, parte);
        let d = sesion.map_err(|e| format!("{dia} {tipo}: {e}"))?;
        if d["anterior"] != d["elegida"] {
            cambios.push_str(&format!(
                "- {dia} · {tipo} desde {} USD, {} reemplaza a {}.\n",
                lista[j].desde, d["elegida"], d["anterior"]
            ));
        }
        diario.push_str(&format!("{d}\n"));
    }
    let fecha = ultima.ok_or("SESIONES sin datos")?;
    let dia = fecha.to_string();
    let vence = fecha + chrono::Days::new(5);
    let hora = vence.and_hms_opt(5, 0, 0).ok_or("fecha fuera de rango")?;
    let caduca = hora.and_utc().timestamp_millis();
    let mut nota = format!("# Decisión del {dia}\n\nCuenta de {saldo} USD, máximo de {pico} USD. Al vencer el {vence} a medianoche en Bogotá ({caduca} ms Unix), la cartera usa la mitad.\n");
    nota.push_str("\nLa bolsa abierta usa noche y la cerrada usa cierre. Para sustituir a la titular, una rival necesita reunir 20 veces el número de suplentes.\n");
    let mut pone = [0.0; 2];
    // Sale sólo la que manda, y desde cero: la cartera mira qué escalón toca con la parte que pone, y no con la cuenta entera,
    // y con dos en el archivo podría operar otra distinta de la que se ha medido.
    let mut origen_noche = None;
    let mut textos = [Value::Null, Value::Null];
    for (i, lista) in [&l.noche, &l.cierre].into_iter().enumerate() {
        let tipo = TIPOS[i];
        let activo = lista.partition_point(|e| e.desde <= saldo) - 1;
        for (j, e) in lista.iter().enumerate() {
            let r = &e.reglas[e.titular];
            let d = &r.director;
            let cuenta = Cuenta {
                saldo,
                pico,
                caida: l.caida,
                anterior: partes[i],
            };
            let f = match j == activo {
                true => r.parte(cuenta, AL_ANO[i])?,
                false => 0.0,
            };
            let motivo = if j != activo {
                "Ese escalón queda en espera."
            } else if d.parado() {
                "La alarma ordena parar."
            } else if f < 0.05 {
                "El límite permitido no alcanza el mínimo para operar."
            } else if d.evidencia() >= 5.0 {
                "La alarma reduce el objetivo a la mitad."
            } else {
                "Se respetan el riesgo permitido y la subida máxima de un tercio."
            };
            if j == activo {
                pone[i] = if f < 0.05 { 0.0 } else { f };
                textos[i] = serde_json::from_str(r.texto.get())?;
                textos[i]["desde"] = json!(0);
                if i == 0 {
                    origen_noche = Some((e.desde, r.id.clone()));
                }
            }
            let (media, desvio) = r.cifras(saldo);
            let otras = (0..e.reglas.len()).filter(|&k| k != e.titular);
            let prueba = otras.map(|k| e.apuestas[k].e_value).fold(0.0, f64::max);
            let d = json!({"clase":"publicacion","dia":dia,"tipo":tipo,"desde":e.desde,
                "saldo":saldo,"pico":pico,"caida":l.caida,"parte":partes[i],"activo":j==activo,
                "elegida":r.id,"suerte":r.suerte,"media":media,"desvio":desvio,
                "confianza":d.confianza(),"alarma":d.evidencia(),"parado":d.parado(),
                "calculada":(j==activo).then_some(f),"pone":(j==activo).then_some(pone[i]),
                "dispersion":e.dispersion,"maxima":prueba,"umbral":e.umbral(),
                "caduca":caduca,"motivo":motivo});
            diario.push_str(&format!("{d}\n"));
            let uso = format!("{:.2} %", 100.0 * pone[i]);
            let uso: &str = if j == activo { &uso } else { "en espera" };
            let comparacion = match e.reglas.len() {
                1 => "Sin suplentes.".to_string(),
                _ => format!("Mejor prueba {prueba:.2} de {} necesarios.", e.umbral()),
            };
            nota.push_str(&format!(
                "\n- {tipo} desde {} USD · {} · {uso}. {motivo} {comparacion}\n",
                e.desde, r.id
            ));
        }
    }
    if cambios.is_empty() {
        cambios.push_str("Ninguna suplente ha desplazado a la titular.\n");
    }
    nota.push_str(&format!("\n## Cambios del historial\n\n{cambios}"));
    let [reglas, cierres] = textos.map(|t| [t]);
    let regla = serde_json::to_vec(&Salida {
        origen_noche: origen_noche.ok_or("sin titular nocturna")?,
        pone,
        caduca,
        quita: &l.quita,
        reglas,
        cierres,
    })?;
    exige(
        Repartidor::admite(&regla),
        "la cartera no admite lo que sale",
    )?;
    publicar(
        Path::new(dir),
        [
            ("regla.json", &regla),
            ("decisiones.jsonl", diario.as_bytes()),
            ("LO_QUE_DECIDE.md", nota.as_bytes()),
        ],
    )
}

fn codigo(args: &[String]) -> u8 {
    if let Err(e) = ejecutar(args) {
        eprintln!("dirige · {e}");
        return 2;
    }
    0
}

fn main() -> std::process::ExitCode {
    codigo(&env::args().skip(1).collect::<Vec<_>>()).into()
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::path::PathBuf;

    const LIBRO: &str = include_str!("../../tests/dirige/LIBRO.json");
    const SESIONES: &str = include_str!("../../tests/dirige/SESIONES.csv");
    const SALIDAS: [&str; 3] = ["regla.json", "decisiones.jsonl", "LO_QUE_DECIDE.md"];
    const TRIO: [f64; 3] = [0.0, 0.15, 0.20];

    #[test]
    fn rechaza_logaritmos_imposibles_en_ambas_columnas() {
        for (real, sim) in [("0", "1000"), ("-1000", "0")] {
            let fila = [[
                "2026-12-14",
                "noche",
                "50",
                "1",
                "breve",
                real,
                sim,
                "cuenta",
            ]];
            assert!(mesa(1).cerrar(&fila, 50., 1.).is_err());
        }
        assert!(rendimiento("-1").is_ok());
        assert!(rendimiento("-40").is_ok());
    }

    #[test]
    fn espera_el_fin_de_la_noche_en_ambos_horarios() {
        for (mes, hora) in [(9, 13), (12, 14)] {
            let dia = NaiveDate::from_ymd_opt(2026, mes, 14).unwrap();
            let fin = dia
                .and_hms_opt(hora, 30, 0)
                .unwrap()
                .and_utc()
                .timestamp_millis();
            assert!(!noche_terminada(dia, fin - 1));
            assert!(noche_terminada(dia, fin));
        }
    }

    #[test]
    fn solo_vincula_sesiones_aceptadas() {
        let diario = br#"{"estado":"aceptada","par":{"sesion":{"libro_sha256":"a"}}}
{"estado":"retirada","par":{"sesion":{"libro_sha256":"b"}}}"#;
        assert!(cotejar_libro(diario, "a").is_ok());
        assert!(cotejar_libro(diario, "b").is_err());
    }

    #[test]
    fn detecta_dos_nombres_para_la_misma_orden() {
        let mut libro: Value = serde_json::from_str(LIBRO).unwrap();
        let reglas = &mut libro["noche"][0]["reglas"];
        let mut copia = reglas[0]["texto"].clone();
        copia["senal"] = json!(0);
        reglas[1]["texto"] = copia;
        assert!(leer_libro(&serde_json::to_vec(&libro).unwrap()).is_err());
    }

    #[test]
    fn detecta_dos_nombres_para_el_mismo_cierre() {
        let mut libro: Value = serde_json::from_str(LIBRO).unwrap();
        let reglas = libro["cierre"][0]["reglas"].as_array_mut().unwrap();
        let mut copia = reglas[0].clone();
        copia["id"] = json!("otro_nombre");
        reglas.push(copia);
        let error = leer_libro(&serde_json::to_vec(&libro).unwrap()).err();
        assert!(error.unwrap().to_string().contains("mismo cierre"));
    }

    fn mesa(n: usize) -> Escalon {
        let mut l: Libro = serde_json::from_str(LIBRO).unwrap();
        l.noche[0].reglas.truncate(n);
        preparar(&mut l.noche, true, &l.quita).unwrap();
        l.noche.remove(0)
    }

    fn cerca(x: f64, esperado: f64) {
        assert!((x - esperado).abs() < 1e-11, "{x} frente a {esperado}");
    }

    // dirige.py --fase oraculos, filas 1 a 6 de la sección oraculo de tablas.csv.
    fn oraculo(
        n: usize,
        serie: &[[f64; 3]],
        rival: usize,
        antes: usize,
        despues: usize,
        esperado: [f64; 3],
    ) {
        let mut e = mesa(n);
        let (ultima, pasadas) = serie.split_last().unwrap();
        for fila in pasadas {
            e.elegir(&fila[..n]).unwrap();
        }
        assert_eq!(e.titular, antes);
        let pruebas = e.elegir(&ultima[..n]).unwrap();
        assert_eq!(e.titular, despues);
        let id = e.reglas[rival].id.as_str();
        let dato = pruebas
            .iter()
            .find(|v| v["id"].as_str() == Some(id))
            .unwrap();
        for (k, valor) in ["evidencia", "senal", "apuesta"].into_iter().zip(esperado) {
            cerca(dato[k].as_f64().unwrap(), valor);
        }
    }

    #[test]
    fn una_perdida_extrema_no_da_riqueza_negativa() {
        oraculo(2, &[[0.5, -0.10, 0.0]], 1, 0, 0, [0.75, -1.0, 0.25]);
    }

    #[test]
    fn la_cuarta_apuesta_no_puede_ver_el_cuarto_resultado() {
        let serie = [0.09, -0.06, -0.015, 0.04].map(|x| [0.0, x, 0.0]);
        oraculo(
            2,
            &serie,
            1,
            0,
            0,
            [1.059546875, 0.1333333333333333, 0.37974683544303817],
        );
    }

    #[test]
    fn once_ventajas_aun_no_alcanzan_veinte() {
        oraculo(2, &[TRIO; 11], 1, 0, 0, [15.577197362653285, 0.4, 0.9]);
    }

    #[test]
    fn la_duodecima_ventaja_si_cambia_la_titular() {
        oraculo(2, &[TRIO; 12], 1, 0, 1, [21.184988413208465, 0.4, 0.9]);
    }

    #[test]
    fn dos_rivales_necesitan_cuarenta_no_veinte() {
        oraculo(3, &[TRIO; 14], 1, 0, 0, [39.18375456907037, 0.4, 0.9]);
    }

    #[test]
    fn el_empate_respeta_el_orden_y_la_otra_no_hereda_riqueza() {
        let mut serie = vec![TRIO; 15];
        serie.push([0.15, 0.0, 0.20]);
        oraculo(3, &serie, 2, 1, 1, [1.1, 0.4, 0.25]);
    }

    #[test]
    fn compara_a_todas_antes_de_cambiar_y_reinicia_incluso_a_la_anterior() {
        let mut e = mesa(3);
        for v in &mut e.apuestas[1..] {
            v.log_wealth = 39.0_f64.ln();
        }
        let pruebas = e.elegir(&[0.0, 0.036, 0.15]).unwrap();
        assert!(pruebas
            .iter()
            .all(|p| p["evidencia"].as_f64().unwrap() >= 40.0));
        assert_eq!(e.titular, 2);
        let limpia = nueva().unwrap();
        assert!(e.apuestas.iter().all(|v| *v == limpia));
    }

    #[test]
    fn la_real_solo_afecta_a_su_director_y_no_a_la_competencia() {
        let mut a = mesa(2);
        let mut b = mesa(2);
        let mut filas = [
            [
                "2026-12-20",
                "noche",
                "200",
                "0.5",
                "breve",
                "0.1",
                "0.1",
                "cuenta",
            ],
            [
                "2026-12-20",
                "noche",
                "200",
                "0.5",
                "larga",
                "",
                "0.2",
                "cuenta",
            ],
        ];
        let bien = a.cerrar(&filas, 200.0, 0.5).unwrap();
        filas[0][5] = "-0.4";
        filas.reverse();
        let mal = b.cerrar(&filas, 200.0, 0.5).unwrap();
        assert_eq!(bien["pruebas"], mal["pruebas"]);
        assert!(a.reglas[0].director.confianza() > b.reglas[0].director.confianza());
        cerca(b.reglas[1].director.confianza(), 0.5);
        filas[1][2] = "201";
        assert!(b.cerrar(&filas, 200.0, 0.5).is_err());
    }

    struct Caso {
        dir: PathBuf,
        args: Vec<String>,
    }

    impl Caso {
        fn nuevo() -> Self {
            let dir = env::temp_dir().join(format!("dirige-{}", uuid::Uuid::now_v7()));
            fs::create_dir(&dir).unwrap();
            let libro = dir.join("LIBRO.json");
            let sesiones = dir.join("SESIONES.csv");
            fs::write(&libro, LIBRO).unwrap();
            fs::write(&sesiones, SESIONES).unwrap();
            for nombre in SALIDAS {
                fs::write(dir.join(nombre), "vigente").unwrap();
            }
            let args = vec![
                libro.display().to_string(),
                sesiones.display().to_string(),
                dir.display().to_string(),
                "690".into(),
                "710".into(),
            ];
            Self { dir, args }
        }

        fn leer(&self) -> [String; 3] {
            SALIDAS.map(|nombre| fs::read_to_string(self.dir.join(nombre)).unwrap())
        }

        fn rechaza(&self, motivo: &str) {
            let antes = self.leer();
            let error = ejecutar(&self.args).unwrap_err().to_string();
            assert!(error.contains(motivo), "{error}");
            assert_eq!(codigo(&self.args), 2);
            assert_eq!(self.leer(), antes);
        }
    }

    impl Drop for Caso {
        fn drop(&mut self) {
            // Únicamente los archivos de esta prueba, en su carpeta recién creada.
            for nombre in
                SALIDAS
                    .into_iter()
                    .chain(["LIBRO.json", "SESIONES.csv", ".regla.json.tmp"])
            {
                let _ = fs::remove_file(self.dir.join(nombre));
            }
            let _ = fs::remove_dir(&self.dir);
        }
    }

    #[test]
    fn sin_libro_no_inventa_reglas() {
        let mut c = Caso::nuevo();
        c.args[0] = c.dir.join("ausente.json").display().to_string();
        c.rechaza("ausente.json");
    }

    #[test]
    fn una_linea_cortada_no_publica_el_prefijo_sano() {
        let c = Caso::nuevo();
        fs::write(&c.args[1], format!("{SESIONES}2026-12-27;noche;")).unwrap();
        c.rechaza("incompleta");
    }

    #[test]
    fn una_fecha_repetida_no_cuenta_dos_veces() {
        let c = Caso::nuevo();
        let ultima = SESIONES.lines().last().unwrap();
        fs::write(&c.args[1], format!("{SESIONES}{ultima}\n")).unwrap();
        c.rechaza("repetidas");
    }

    #[test]
    fn ni_texto_ni_nan_son_saldo() {
        let mut c = Caso::nuevo();
        c.args[3] = "nada".into();
        c.rechaza("número inválido");
        c.args[3] = "690".into();
        fs::write(&c.args[1], SESIONES.replace(";650;", ";NaN;")).unwrap();
        c.rechaza("número inválido");
    }

    #[test]
    fn el_pico_no_se_corrige_en_silencio() {
        let mut c = Caso::nuevo();
        c.args[4] = "689".into();
        c.rechaza("saldo ≤ pico");
    }

    #[test]
    fn un_nombre_no_identifica_dos_escalones() {
        let mut l: Libro = serde_json::from_str(LIBRO).unwrap();
        assert!(
            preparar(&mut l.noche, true, &l.quita).is_ok(),
            "se rechazaron nombres distintos"
        );
        let id = l.noche[0].reglas[0].id.clone();
        l.noche[1].reglas[0].id = id;
        assert!(
            preparar(&mut l.noche, true, &l.quita).is_err(),
            "nombre ambiguo entre escalones"
        );
    }

    #[test]
    fn una_admitida_en_otro_escalon_sigue_estando_prohibida_aqui() {
        let c = Caso::nuevo();
        fs::write(&c.args[1], SESIONES.replacen(";larga;", ";amplia;", 1)).unwrap();
        c.rechaza("LIBRO no admite");
    }

    /// Con 720 dólares se publica «amplia», la noche empieza con 690 y con 690 toca otro escalón. El caso que debe fallar: que
    /// la sesión no valga y nadie renueve la regla, o que se le apunte a la de abajo. Lo vio el integrador.
    #[test]
    fn la_cuenta_que_cruza_la_linde_se_apunta_a_la_regla_que_se_opero() {
        let mut c = Caso::nuevo();
        let cruza = SESIONES.replace(";710;0;amplia;;0.07", ";690;0.25;amplia;0.02;0.07");
        assert_ne!(cruza, SESIONES);
        fs::write(&c.args[1], cruza).unwrap();
        ejecutar(&c.args).unwrap();
        let [_, diario, _] = c.leer();
        let linea: Value = serde_json::from_str(diario.lines().nth(1).unwrap()).unwrap();
        assert_eq!(
            (&linea["desde"], &linea["saldo"]),
            (&json!(700.0), &json!(690.0))
        );
        assert_eq!(linea["observacion"]["operada"], "amplia");
        // Las que sí son del suyo se quedan en él
        let linea: Value = serde_json::from_str(diario.lines().nth(2).unwrap()).unwrap();
        assert_eq!(linea["desde"], json!(0.0));
        // Con 720 manda la de arriba, y sale desde cero
        (c.args[3], c.args[4]) = ("720".into(), "720".into());
        ejecutar(&c.args).unwrap();
        let regla: Value = serde_json::from_str(&c.leer()[0]).unwrap();
        let suya = &regla["reglas"][0];
        assert_eq!((&suya["desde"], &suya["suelta"]), (&json!(0), &json!(2)));
    }

    #[test]
    fn el_grupo_necesita_todas_las_simulaciones_y_una_sola_real() {
        let c = Caso::nuevo();
        let mut lineas: Vec<_> = SESIONES.lines().collect();
        lineas.remove(2);
        fs::write(&c.args[1], lineas.join("\n")).unwrap();
        c.rechaza("sesión incompleta");
        fs::write(&c.args[1], SESIONES.replacen(";larga;;", ";larga;0.1;", 1)).unwrap();
        c.rechaza("dos reglas operadas");
        // Con dinero puesto hay que decir qué dio
        let real = SESIONES.lines().nth(1).unwrap().split(';').nth(5).unwrap();
        fs::write(&c.args[1], SESIONES.replacen(&format!(";{real};"), ";;", 1)).unwrap();
        c.rechaza("falta lo que dio de verdad");
    }

    #[test]
    fn papel_no_reanuda_la_cuenta() {
        let mut e = mesa(1);
        let fila = [[
            "2026-12-21",
            "noche",
            "200",
            "0",
            "breve",
            "0.1",
            "0.1",
            "cinta",
        ]];
        assert!(e.cerrar(&fila, 200., 0.).is_err());
    }

    #[test]
    fn tambien_se_validan_las_suplentes_y_los_limites_del_cierre() {
        let c = Caso::nuevo();
        for (antes, despues) in [
            ("\"nota\":14", "\"nota\":5"),
            ("\"veces\":5.0", "\"veces\":80.0"),
            ("\"desde\":700", "\"desde\":701"),
            ("AUSDT", "ausdt"),
            ("\"saldo\":20000", "\"saldo\":19999"),
        ] {
            assert!(LIBRO.contains(antes));
            fs::write(&c.args[0], LIBRO.replacen(antes, despues, 1)).unwrap();
            c.rechaza("regla o promesa inválida");
        }
    }

    #[test]
    fn lo_que_no_llega_al_cinco_por_ciento_no_se_opera() {
        // Desde ese máximo queda sitio para el 4 % de la cuenta, y desde el otro para el 6 %.
        for (permite, opera) in [(0.04, 0.0), (0.06, 0.06)] {
            let mut c = Caso::nuevo();
            c.args[4] = (2.0 * 690.0 * (1.0 - 0.20 * permite)).to_string();
            ejecutar(&c.args).unwrap();
            let [texto, diario, nota] = c.leer();
            let regla: Value = serde_json::from_str(&texto).unwrap();
            let calculada: Vec<f64> = (diario.lines())
                .map(|l| serde_json::from_str::<Value>(l).unwrap())
                .filter_map(|v| v["calculada"].as_f64())
                .collect();
            assert_eq!(calculada.len(), 2);
            for i in 0..2 {
                cerca(calculada[i], permite);
                cerca(regla["pone"][i].as_f64().unwrap(), opera);
            }
            assert_eq!(nota.contains("no alcanza el mínimo"), opera == 0.0);
        }
    }

    #[test]
    fn una_segunda_publicacion_no_pisa_el_temporal_de_la_primera() {
        let c = Caso::nuevo();
        let tmp = c.dir.join(".regla.json.tmp");
        fs::write(&tmp, "ajeno").unwrap();
        let antes = c.leer();
        assert!(publicar(&c.dir, SALIDAS.map(|nombre| (nombre, &b"nuevo"[..]))).is_err());
        assert_eq!(fs::read_to_string(&tmp).unwrap(), "ajeno");
        assert_eq!(c.leer(), antes);
        // El que dejó una que se cortó hace horas no para a las siguientes
        let hace = std::time::SystemTime::now() - std::time::Duration::from_secs(7_200);
        let f = fs::File::options().write(true).open(&tmp).unwrap();
        f.set_modified(hace).unwrap();
        drop(f);
        publicar(&c.dir, SALIDAS.map(|nombre| (nombre, &b"nuevo"[..]))).unwrap();
        assert!(!tmp.exists() && c.leer().iter().all(|x| x == "nuevo"));
    }

    #[test]
    fn cuatro_sesiones_con_dos_escalones_sin_mezclar_tipos_ni_renovar_al_repetir() {
        let c = Caso::nuevo();
        ejecutar(&c.args).unwrap();
        let primera = c.leer();
        let [texto, diario, nota] = &primera;
        let regla: Value = serde_json::from_str(texto).unwrap();
        // Sólo la que manda con 690 dólares, y desde cero: con la mitad puesta la cartera ve 345 y tiene que hacer la misma
        let suya = json!({"desde": 0, "dolares": 400.0, "aguanta": 120});
        assert_eq!(regla["reglas"], json!([suya]));
        assert_eq!(regla["caduca"], 1798779600000_i64);
        assert_eq!(regla["quita"], json!(["AUSDT"]));
        assert_eq!(regla["cierres"].as_array().unwrap().len(), 1);
        assert_eq!(regla["cierres"][0]["veces"], 5.0);
        // vidas.py con la promesa del ejemplo. Si se mezclan los tipos intercambia los límites.
        cerca(regla["pone"][0].as_f64().unwrap(), 0.5833333333333333);
        cerca(regla["pone"][1].as_f64().unwrap(), 0.5333333333333333);
        let lineas: Vec<Value> = diario
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lineas.len(), 7);
        assert_eq!(lineas[1]["elegida"], "amplia");
        assert!(lineas[1]["observacion"].is_null());
        cerca(lineas[2]["pruebas"][0]["evidencia"].as_f64().unwrap(), 1.21);
        assert_eq!(lineas[3]["elegida"], "festivo");
        assert_eq!(lineas[4]["activo"], true);
        assert!(lineas[5]["pone"].is_null());
        assert!(nota.contains("58.33 %") && nota.contains("53.33 %"));
        assert_eq!(codigo(&c.args), 0);
        assert_eq!(primera, c.leer());
    }
}
