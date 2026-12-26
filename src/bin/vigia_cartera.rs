//! Binario del paquete raíz. Uso: vigia_cartera CARPETA [--cerrar]
//! o vigia_cartera --simular cartera_dias.csv, o --tamano DIAS. Sólo lee archivos locales.
//! Los importes son USDT, y el USDC cuenta como USDT. Un null es un dato desconocido, nunca un cero imputado.
use chrono::{TimeZone, Utc};
use quantum_engine::model_manifest::write_atomic;
use risk_engine::{
    freno_estrategia::ALFA_ESTRATEGIA,
    perdida_diaria::{dia_utc, MS_POR_DIA_UTC as DIA},
    tamano_cartera::multiplicador,
    VilleEProcess,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, BufRead, BufReader, Write},
    path::Path,
};

type Resultado<T> = Result<T, Box<dyn std::error::Error>>;
type Mapa<T> = BTreeMap<String, T>;
type Pesos = Mapa<[f64; 2]>; // peso firmado y cierre real
const HORA: u64 = 3_600_000;
const PASO: u64 = 4 * HORA;
const MARGEN: u64 = 120_000; // CUENTA se imprime una vez por minuto
const RESERVA: f64 = 0.398_019_65 / 518.0; // tramo reserva, neto_esperando
const MITAD: f64 = RESERVA / 2.0;
const TOPE: f64 = 0.05;
const TOLERANCIA: f64 = 0.0002; // dos patrimonios publicados a cuatro decimales

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
struct Cuenta {
    ms: u64,
    patrimonio: f64,
    posiciones: usize,
}

#[derive(Deserialize)]
struct Objetivo {
    vela: u64,
    pesos: Pesos,
}

#[derive(Default, Serialize)]
struct Envios {
    solicitudes: usize,
    vivas_al_responder: usize,
    rechazadas: usize,
    sin_turno: usize,
    inciertas: usize,
    llenado_inicial_neto: Mapa<f64>,
}

#[derive(Default, Serialize)]
struct Lectura {
    archivos: usize,
    repetidas: usize,
    incompletas: usize,
    invalidas: usize,
    finales: usize,
    fuera_sin_corte: BTreeSet<String>,
    objetivos_ambiguos: BTreeSet<u64>,
    cuentas_ambiguas: BTreeSet<u64>,
}

#[derive(Default)]
struct Registro {
    cuentas: BTreeMap<u64, Cuenta>,
    objetivos: BTreeMap<u64, Pesos>,
    envios: BTreeMap<u64, Envios>,
    /// Cuántas veces los pesos publicados se opera desde cada decisión. Sin la línea, una.
    tamanos: BTreeMap<u64, f64>,
    ordenes_vistas: BTreeSet<String>,
    fuera: BTreeMap<u64, BTreeSet<String>>,
    lectura: Lectura,
}

fn numero(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|x| x.is_finite())
}

fn sello(s: &str) -> Option<u64> {
    s.parse::<u64>().ok().filter(|&t| t < 253_402_300_800_000)
}

fn fecha(t: u64) -> String {
    Utc.timestamp_millis_opt(t as i64)
        .unwrap()
        .format("%Y-%m-%d")
        .to_string()
}

fn leer_cuenta(s: &str) -> Option<Cuenta> {
    let mut campos = s.split_whitespace();
    let c = Cuenta {
        ms: sello(campos.next()?)?,
        patrimonio: numero(campos.next()?.strip_prefix("patrimonio=")?)?,
        posiciones: campos.next()?.strip_prefix("posiciones=")?.parse().ok()?,
    };
    campos.next().is_none().then_some(c)
}

fn leer_objetivo(s: &str) -> Option<(u64, Pesos)> {
    let o: Objetivo = serde_json::from_str(s).ok()?;
    // La vela se identifica por su APERTURA, una hora antes de decidir.
    let t = o.vela.checked_add(HORA)?;
    if t >= 253_402_300_800_000
        || t % PASO != 0
        || o.pesos
            .iter()
            .any(|(s, [w, p])| s.is_empty() || !w.is_finite() || *p <= 0.0)
    {
        return None;
    }
    Some((t, o.pesos))
}

impl Registro {
    fn orden(&mut self, s: &str) -> Option<()> {
        let mut campos = s.splitn(5, ' ');
        let t = sello(campos.next()?)?;
        let moneda = campos.next()?.to_owned();
        let signo = match campos.next()? {
            "Compra" => 1.0,
            "Venta" => -1.0,
            _ => return None,
        };
        let cantidad = numero(campos.next()?)?;
        let respuesta = campos.next()?;
        if cantidad <= 0.0 || moneda.is_empty() {
            return None;
        }
        if !self.ordenes_vistas.insert(s.to_owned()) {
            self.lectura.repetidas += 1;
            return Some(());
        }
        let e = self.envios.entry(t / PASO * PASO).or_default();
        if let Some(parte) = respuesta.strip_prefix("Ok(Parte { llenado: ") {
            let (q, sigue) = parte.strip_suffix(" })")?.split_once(", sigue: ")?;
            let q = numero(q).filter(|x| (0.0..=cantidad).contains(x))?;
            let sigue = sigue.parse::<bool>().ok()?;
            e.vivas_al_responder += usize::from(sigue);
            *e.llenado_inicial_neto.entry(moneda).or_default() += signo * q;
        } else if respuesta == "Ok(SinTurno)" {
            e.sin_turno += 1;
        } else if let Some(codigo) = respuesta.strip_prefix("Ok(Rechazada(") {
            codigo.strip_suffix("))")?.parse::<i64>().ok()?;
            e.rechazadas += 1;
        } else if respuesta == "Ok(Ausente)"
            || (respuesta.starts_with("Err(\"") && respuesta.ends_with("\")"))
        {
            e.inciertas += 1;
        } else {
            return None;
        }
        e.solicitudes += 1;
        Some(())
    }

    fn salida(&mut self, mut entrada: impl BufRead) -> io::Result<()> {
        self.lectura.archivos += 1;
        let mut pendientes = BTreeSet::new();
        let mut ultimo = None;
        let mut fin = false;
        let mut bytes = Vec::new();
        loop {
            bytes.clear();
            if entrada.read_until(b'\n', &mut bytes)? == 0 {
                break;
            }
            if bytes.last() != Some(&b'\n') {
                self.lectura.incompletas += 1;
                break; // puede acabar incluso a mitad de un carácter
            }
            let Ok(linea) = std::str::from_utf8(&bytes) else {
                self.lectura.invalidas += 1;
                continue;
            };
            let linea = linea.trim_start_matches('\u{feff}').trim_end();
            let Some((tipo, cuerpo)) = linea.split_once(' ') else {
                continue;
            };
            match tipo {
                "CUENTA" => {
                    if let Some(c) = leer_cuenta(cuerpo) {
                        match self.cuentas.get(&c.ms) {
                            Some(vieja) if *vieja == c => self.lectura.repetidas += 1,
                            Some(_) => {
                                self.lectura.cuentas_ambiguas.insert(c.ms);
                            }
                            None => {
                                self.cuentas.insert(c.ms, c);
                            }
                        }
                    } else {
                        self.lectura.invalidas += 1;
                    }
                }
                "OBJETIVO" => {
                    if let Some((t, pesos)) = leer_objetivo(cuerpo) {
                        match self.objetivos.get(&t) {
                            Some(viejo) if *viejo == pesos => self.lectura.repetidas += 1,
                            Some(_) => {
                                self.lectura.objetivos_ambiguos.insert(t);
                            }
                            None => {
                                self.objetivos.insert(t, pesos);
                            }
                        }
                        self.fuera.entry(t).or_default().append(&mut pendientes);
                        ultimo = Some(t);
                    } else {
                        self.lectura.invalidas += 1;
                    }
                }
                "ORDEN" => {
                    if self.orden(cuerpo).is_none() {
                        self.lectura.invalidas += 1;
                    }
                }
                "TAMANO" => {
                    let x = cuerpo.split(' ').next().and_then(|x| x.parse().ok());
                    match (ultimo, x.filter(|x: &f64| (1.0..=5.0).contains(x))) {
                        (Some(t), Some(x)) => drop(self.tamanos.insert(t, x)),
                        _ => self.lectura.invalidas += 1,
                    }
                }
                "FUERA" if cuerpo.contains(": ") => {
                    // Sólo contexto. Los avisos no llevan hora, peso ni id de cálculo.
                    if let Some(t) = ultimo.filter(|_| cuerpo.ends_with(": ha dejado de cotizar")) {
                        self.fuera.entry(t).or_default().insert(cuerpo.into());
                    } else {
                        pendientes.insert(cuerpo.to_owned());
                    }
                }
                "FIN" if cuerpo == "cuenta a cero" => fin = true,
                "FIN" | "FUERA" => self.lectura.invalidas += 1,
                _ => {} // MODO, CATALOGO y otros diagnósticos
            }
        }
        self.lectura.finales += usize::from(fin);
        self.lectura.fuera_sin_corte.append(&mut pendientes);
        Ok(())
    }

    fn objetivo(&self, t: u64) -> Option<&Pesos> {
        if self.lectura.objetivos_ambiguos.contains(&t) {
            return None;
        }
        self.objetivos.get(&t)
    }

    fn tamano(&self, t: u64) -> f64 {
        self.tamanos
            .range(..=t)
            .next_back()
            .map_or(1.0, |(_, x)| *x)
    }

    // Sólo un cambio de tamaño exige una cuenta intermedia. Cada tramo aporta USDT
    // a tamaño uno y todos comparten el patrimonio inicial del día.
    fn retorno_unitario(&self, t: u64, dia: Ventana) -> Option<(f64, Vec<Cuenta>)> {
        let retorno = dia.retorno()?;
        let mut tamano = self.tamano(t);
        let mut anterior = dia.inicio?;
        let mut neto = 0.0;
        let mut cambios = Vec::new();
        for (&ms, &nuevo) in self.tamanos.range(t + 1..t + DIA) {
            if nuevo != tamano {
                let cuenta = self.ancla(ms)?;
                neto += (cuenta.patrimonio - anterior.patrimonio) / tamano;
                cambios.push(cuenta);
                anterior = cuenta;
                tamano = nuevo;
            }
        }
        if cambios.is_empty() {
            return Some((retorno / tamano, cambios));
        }
        neto += (dia.fin?.patrimonio - anterior.patrimonio) / tamano;
        let r = neto / dia.inicio?.patrimonio;
        r.is_finite().then_some((r, cambios))
    }

    fn ancla(&self, t: u64) -> Option<Cuenta> {
        let (&ms, &c) = self.cuentas.range(t..=t + MARGEN).next()?;
        (!self.lectura.cuentas_ambiguas.contains(&ms)).then_some(c)
    }

    fn ventana(&self, t: u64, duracion: u64) -> Ventana {
        let hasta = t + duracion;
        let a = self.ancla(t);
        let b = self.ancla(hasta);
        let validas = || {
            self.cuentas
                .range(t..hasta)
                .filter(|(ms, _)| !self.lectura.cuentas_ambiguas.contains(*ms))
                .map(|(_, &c)| c)
        };
        Ventana {
            inicio: a.or_else(|| validas().next()),
            fin: b.or_else(|| validas().next_back()),
            completa: a.is_some() && b.is_some(),
        }
    }
}

#[derive(Clone, Copy, Serialize)]
struct Ventana {
    inicio: Option<Cuenta>,
    fin: Option<Cuenta>,
    completa: bool,
}

impl Ventana {
    fn cambio(&self) -> Option<f64> {
        let (a, b) = (self.inicio?, self.fin?);
        (a.ms < b.ms)
            .then_some(b.patrimonio - a.patrimonio)
            .filter(|x| x.is_finite())
    }

    fn neto(&self) -> Option<f64> {
        self.cambio().filter(|_| self.completa)
    }

    fn retorno(&self) -> Option<f64> {
        let inicial = self.inicio?.patrimonio;
        let r = self.neto()? / inicial;
        (inicial > 0.0 && r.is_finite()).then_some(r)
    }
}

// Estos hechos no se imprimen en salida_*.txt. Se admiten como observaciones
// independientes por corte, nunca como cuatro costes ya repartidos a mano.
#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Ejecucion {
    moneda: String,
    cantidad: f64, // compra positiva, venta negativa
    precio: f64,
    comision: f64, // gasto positivo, devolución negativa
    #[serde(default)]
    espera: bool, // la orden descansaba en el libro
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Detalle {
    corte_ms: u64,
    precios: Mapa<[f64; 2]>, // cierres reales inicial y final
    hechos: Option<Hechos>,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Hechos {
    inicio_ms: u64,
    fin_ms: u64,
    // Objetivo sin restricción de catálogo de Testnet. Si falta, no se sabe cuánto cuesta esa restricción.
    #[serde(default)]
    pesos_reales: Option<Mapa<f64>>,
    #[serde(default)]
    sin_contrato: BTreeSet<String>,
    posiciones_fin: Mapa<f64>, // unidades firmadas
    ejecuciones: Vec<Ejecucion>,
}

/// Lo que costó operar. Se compara con los 3,33 pb por lado que pone el examen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
struct Coste {
    negociado: f64,
    esperando: f64,
    comisiones: f64,
    peor_precio: f64,
}

impl Coste {
    fn de(d: &Hechos, marcas: &Pesos) -> Result<Self, &'static str> {
        let mut c = Self::default();
        for e in &d.ejecuciones {
            if e.precio <= 0.0 || e.cantidad == 0.0 {
                return Err("ejecución sin precio o cantidad válidos");
            }
            let p = marcas
                .get(&e.moneda)
                .ok_or("falta precio de decisión para ejecución")?[0];
            let importe = e.cantidad.abs() * e.precio;
            c.negociado += importe;
            c.esperando += if e.espera { importe } else { 0.0 };
            c.peor_precio += e.cantidad * (e.precio - p);
            c.comisiones += e.comision;
        }
        Ok(c)
    }

    fn mas(self, otro: Self) -> Self {
        Self {
            negociado: self.negociado + otro.negociado,
            esperando: self.esperando + otro.esperando,
            comisiones: self.comisiones + otro.comisiones,
            peor_precio: self.peor_precio + otro.peor_precio,
        }
    }
}

impl std::fmt::Display for Coste {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let por = |x: f64| x / self.negociado;
        write!(
            f,
            " negociado={:.2} esperando={:.1}% comision_pb={:+.2} precio_pb={:+.2}",
            self.negociado,
            por(self.esperando) * 100.0,
            por(self.comisiones) * 1e4,
            por(self.peor_precio) * 1e4
        )
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Causas {
    comisiones: f64,
    peor_precio: f64,
    sin_poner: f64,
    sin_testnet: f64,
}

impl Causas {
    fn suma(self) -> f64 {
        self.comisiones + self.peor_precio + self.sin_poner + self.sin_testnet
    }

    fn agregar(&mut self, otra: Self) {
        self.comisiones += otra.comisiones;
        self.peor_precio += otra.peor_precio;
        self.sin_poner += otra.sin_poner;
        self.sin_testnet += otra.sin_testnet;
    }
}

#[derive(Clone, Copy, Default)]
struct Importes {
    publicado: Option<f64>,
    sin_filtro: Option<f64>,
    causas: Option<Causas>,
    coste: Option<Coste>,
    cobertura: Cobertura,
}

#[derive(Clone, Copy, Default, Serialize)]
struct Cobertura {
    cortes_con_base: usize,
    nominal_bruto: f64,
    nominal_valorado: f64,
    aporte_valorado: Option<f64>,
}

#[derive(Serialize)]
struct Balance {
    cobertura: Cobertura,
    objetivo_publicado: Option<f64>,
    objetivo_sin_filtro: Option<f64>,
    objetivo: Option<f64>,
    cuenta: Option<f64>,
    diferencia: Option<f64>,
    causas: Option<Causas>,
    coste: Option<Coste>,
    residuo: Option<f64>,
    sin_atribuir: Option<f64>,
    cuadre: &'static str,
}

fn balance(i: Importes, cuenta: Option<f64>) -> Balance {
    let objetivo = i.sin_filtro.or(i.publicado);
    let diferencia = objetivo.zip(cuenta).map(|(b, a)| b - a);
    let residuo = diferencia.zip(i.causas).map(|(d, c)| d - c.suma());
    let cuadre = match residuo {
        Some(x) if x.abs() <= TOLERANCIA => "CUADRA",
        Some(_) => "DESCUADRE",
        None if diferencia.is_some() => "SIN_ATRIBUIR",
        None => "INCOMPLETO",
    };
    Balance {
        cobertura: i.cobertura,
        objetivo_publicado: i.publicado,
        objetivo_sin_filtro: i.sin_filtro,
        objetivo,
        cuenta,
        diferencia,
        causas: i.causas,
        coste: i.coste,
        residuo,
        sin_atribuir: residuo.or(diferencia),
        cuadre,
    }
}

fn sumar(tramos: &[Importes]) -> Importes {
    let causas = tramos.iter().try_fold(Causas::default(), |mut suma, i| {
        suma.agregar(i.causas?);
        Some(suma)
    });
    Importes {
        cobertura: Cobertura {
            cortes_con_base: tramos.iter().map(|x| x.cobertura.cortes_con_base).sum(),
            nominal_bruto: tramos.iter().map(|x| x.cobertura.nominal_bruto).sum(),
            nominal_valorado: tramos.iter().map(|x| x.cobertura.nominal_valorado).sum(),
            aporte_valorado: tramos
                .iter()
                .filter_map(|x| x.cobertura.aporte_valorado)
                .reduce(|a, b| a + b),
        },
        publicado: tramos.iter().map(|i| i.publicado).sum(),
        sin_filtro: tramos.iter().map(|i| i.sin_filtro).sum(),
        causas,
        coste: tramos.iter().filter_map(|i| i.coste).reduce(Coste::mas),
    }
}

fn desglosar(
    d: &Hechos,
    v: Ventana,
    actual: &Pesos,
    marcas: &Pesos,
) -> Result<(f64, Causas), &'static str> {
    let (a, b) = v.inicio.zip(v.fin).ok_or("faltan cuentas")?;
    if !v.completa || (a.ms, b.ms) != (d.inicio_ms, d.fin_ms) || a.patrimonio <= 0.0 {
        return Err("el detalle no corresponde a las dos lecturas de cuenta");
    }
    if d.posiciones_fin.values().filter(|&&q| q != 0.0).count() != b.posiciones {
        return Err("cantidad de posiciones finales distinta de CUENTA");
    }
    let coste = Coste::de(d, marcas)?;
    let mut c = Causas {
        comisiones: coste.comisiones,
        peor_precio: coste.peor_precio,
        ..Default::default()
    };
    let mut objetivo = 0.0;
    let publicado = |s: &String| actual.get(s).map_or(0.0, |par| par[0]);
    let monedas: BTreeSet<_> = actual
        .keys()
        .chain(d.pesos_reales.iter().flat_map(Mapa::keys))
        .chain(d.posiciones_fin.keys())
        .collect();
    for s in monedas {
        let &[p, fin] = marcas
            .get(s)
            .ok_or("falta precio para valorar una posición")?;
        let peso = (d.pesos_reales.as_ref())
            .map_or_else(|| publicado(s), |m| m.get(s).copied().unwrap_or(0.0));
        let real = a.patrimonio * peso / p;
        let operable = if d.sin_contrato.contains(s) {
            0.0
        } else {
            a.patrimonio * publicado(s) / p
        };
        let puesta = d.posiciones_fin.get(s).copied().unwrap_or(0.0);
        objetivo += real * (fin - p);
        c.sin_testnet += (real - operable) * (fin - p);
        c.sin_poner += (operable - puesta) * (fin - p);
    }
    if !objetivo.is_finite() || !c.suma().is_finite() {
        return Err("desbordamiento en el desglose");
    }
    Ok((objetivo, c))
}

fn valorar(r: &Registro, t: u64, v: Ventana, detalle: Option<&Detalle>) -> (Importes, Value) {
    let mut i = Importes::default();
    let Some(actual) = r.objetivo(t) else {
        return (i, json!({"aviso":"objetivo ausente o ambiguo"}));
    };
    // Se publica a tamaño uno y se opera multiplicado.
    let tamano = r.tamano(t);
    let actual: &Pesos = &(actual.iter())
        .map(|(s, [w, p])| (s.clone(), [w * tamano, *p]))
        .collect();
    let siguiente = r.objetivo(t + PASO);
    let mut marcas = Pesos::new();
    for (s, &[_, p]) in actual {
        if let Some(&[_, fin]) = siguiente.and_then(|o| o.get(s)) {
            marcas.insert(s.clone(), [p, fin]);
        }
    }
    let mut aviso = None;
    if let Some(d) = detalle {
        for (s, &[p, fin]) in &d.precios {
            if p <= 0.0
                || fin <= 0.0
                || actual.get(s).is_some_and(|par| par[1] != p)
                || siguiente
                    .and_then(|o| o.get(s))
                    .is_some_and(|par| par[1] != fin)
            {
                aviso = Some("precio adicional inválido o contradictorio");
                continue;
            }
            marcas.insert(s.clone(), [p, fin]);
        }
        if let Some(hechos) = d.hechos.as_ref().filter(|_| aviso.is_none()) {
            // Lo que costó operar se sabe aunque falte la cuenta de una de las dos puntas
            i.coste = (Coste::de(hechos, &marcas).ok()).filter(|c| c.negociado > 0.0);
            match desglosar(hechos, v, actual, &marcas) {
                Ok((objetivo, c)) => {
                    i.sin_filtro = hechos.pesos_reales.as_ref().map(|_| objetivo);
                    i.causas = Some(c);
                }
                Err(e) => aviso = Some(e),
            }
        }
    }
    let mut retorno = 0.0;
    let mut faltan = Vec::new();
    let mut bruto = 0.0;
    let mut cubierto = 0.0;
    for (s, &[w, p]) in actual {
        bruto += w.abs();
        if let Some(&[_, fin]) = marcas.get(s) {
            retorno += w * (fin / p - 1.0);
            cubierto += w.abs();
        } else if w != 0.0 {
            faltan.push(s);
        }
    }
    let completo = faltan.is_empty() && retorno.is_finite();
    if let Some(a) = r.ancla(t).filter(|a| a.patrimonio > 0.0) {
        let aporte = a.patrimonio * retorno;
        i.cobertura = Cobertura {
            cortes_con_base: 1,
            nominal_bruto: bruto * a.patrimonio,
            nominal_valorado: cubierto * a.patrimonio,
            aporte_valorado: ((cubierto > 0.0 || bruto == 0.0) && aporte.is_finite())
                .then_some(aporte),
        };
        i.publicado = i.cobertura.aporte_valorado.filter(|_| completo);
    }
    (
        i,
        json!({
            "retorno_publicado": completo.then_some(retorno),
            "aporte_con_precio": (cubierto > 0.0 || bruto == 0.0).then_some(retorno),
            "peso_bruto": bruto, "peso_con_precio": cubierto,
            "sin_precio_final": faltan, "aviso_detalle": aviso,
        }),
    )
}

// Una sola secuencia desde el primer día acreditable. Cada cruce se enclava.
// Confirmar no interrumpe la vigilancia de agotamiento.
struct Evidencia {
    contra_mitad: VilleEProcess,
    contra_cero: VilleEProcess,
    agotada: Option<u64>,
    confirmada: Option<u64>,
    recortes: usize,
    media: f64,
}

impl Evidencia {
    fn nueva() -> Self {
        let proceso = || {
            VilleEProcess::with_bounds(ALFA_ESTRATEGIA, 0.50, 0.75)
                .expect("nivel y límites de apuesta válidos")
        };
        Self {
            contra_mitad: proceso(),
            contra_cero: proceso(),
            agotada: None,
            confirmada: None,
            recortes: 0,
            media: 0.0,
        }
    }

    fn observar(&mut self, dia: u64, retorno: f64) {
        if self.agotada.is_some() || !retorno.is_finite() {
            return;
        }
        let r = retorno.clamp(-TOPE, TOPE);
        self.recortes += usize::from(r != retorno);
        self.contra_mitad.update((MITAD - r) / (TOPE + MITAD));
        self.media += (retorno - self.media) / self.contra_mitad.count as f64;
        if self.confirmada.is_none() {
            self.contra_cero.update(r / TOPE);
            if self.contra_cero.is_edge_certified() {
                self.confirmada = Some(dia);
            }
        }
        if self.contra_mitad.is_edge_certified() {
            self.agotada = Some(dia);
        }
    }

    fn estado(&self) -> &'static str {
        if self.agotada.is_some() {
            "AGOTADA"
        } else if self.confirmada.is_some() {
            "CONFIRMADA"
        } else {
            "APRENDIENDO"
        }
    }

    fn resumen(&self) -> Value {
        json!({
            "dias": self.contra_mitad.count, "recortes": self.recortes,
            "media_sin_recorte": (self.contra_mitad.count > 0).then_some(self.media),
            "contra_mitad": self.contra_mitad.e_value, "contra_cero": self.contra_cero.e_value,
            "max_mitad": self.contra_mitad.peak_e_value, "max_cero": self.contra_cero.peak_e_value,
            "confirmada_el": self.confirmada.map(|d| fecha(d * DIA)),
            "agotada_el": self.agotada.map(|d| fecha(d * DIA)),
        })
    }
}

fn importe(x: Option<f64>) -> String {
    x.map_or_else(|| "N/D".into(), |v| format!("{v:+.6}"))
}

fn linea(
    t: u64,
    v: Ventana,
    unitario: Option<f64>,
    b: &Balance,
    e: &Evidencia,
    uso: &str,
    fallos: &[String],
) -> String {
    let alcance = if b.objetivo_sin_filtro.is_some() {
        "sin_filtro"
    } else {
        "publicado"
    };
    let causas = if let Some(c) = b.causas {
        format!(
            "comisiones={:+.6} peor_precio={:+.6} sin_poner={:+.6} sin_testnet={:+.6}",
            c.comisiones, c.peor_precio, c.sin_poner, c.sin_testnet
        )
    } else {
        "comisiones=N/D peor_precio=N/D sin_poner=N/D sin_testnet=N/D".to_owned()
    };
    let aviso = if fallos.is_empty() {
        String::new()
    } else {
        format!(" DESCUADRES_UTC={}", fallos.join(","))
    };
    let c = b.cobertura;
    let parcial = if b.objetivo.is_none() {
        format!(
            " aporte_valorado={} nominal={:.2}/{:.2} cortes_con_base={}/6",
            importe(c.aporte_valorado),
            c.nominal_valorado,
            c.nominal_bruto,
            c.cortes_con_base
        )
    } else {
        String::new()
    };
    let media = importe((e.contra_mitad.count > 0).then_some(e.media * 1e4));
    let frente = importe(unitario.map(|r| (r - RESERVA) * 1e4));
    let coste = b.coste.map(|c| c.to_string()).unwrap_or_default();
    format!(
        "{} UTC {} {} objetivo_{}={}{parcial} cuenta={} observado={} r_pb={} vs_reserva_pb={frente} media_pb={media} brecha={} {} {} sin_atribuir={} E_mitad={:.5} E_cero={:.5}{coste}{}",
        fecha(t), e.estado(), uso, alcance, importe(b.objetivo), importe(b.cuenta),
        importe(v.cambio()), importe(v.retorno().map(|r| r * 1e4)), importe(b.diferencia),
        causas, b.cuadre, importe(b.sin_atribuir), e.contra_mitad.e_value, e.contra_cero.e_value, aviso
    )
}

type Anclas = Vec<(u64, String)>;

fn anotar(anclas: &mut Anclas, c: Cuenta) {
    anclas.push((c.ms, format!("{:.4}", c.patrimonio)));
}

fn evaluar(r: &Registro, detalles: &BTreeMap<u64, Detalle>) -> (Value, Vec<String>, Anclas) {
    let dias: BTreeSet<_> = r
        .cuentas
        .keys()
        .chain(r.objetivos.keys())
        .chain(r.envios.keys())
        .map(|&t| dia_utc(t))
        .collect();
    let primero = r
        .cuentas
        .keys()
        .next()
        .map(|&t| dia_utc(t) + u64::from(t % DIA > MARGEN));
    let mut esperado = primero;
    let mut e = Evidencia::nueva();
    let mut anclas = Vec::new();
    let mut filas = Vec::new();
    let mut lineas = Vec::new();
    for &dia in &dias {
        let t = dia * DIA;
        let v = r.ventana(t, DIA);
        let mut decisiones = Vec::new();
        let mut tramos = Vec::new();
        let mut fallos = Vec::new();
        for k in 0..6 {
            let corte = t + k * PASO;
            let tramo = r.ventana(corte, PASO);
            let (i, precios) = valorar(r, corte, tramo, detalles.get(&corte));
            let b = balance(i, tramo.neto());
            if b.cuadre == "DESCUADRE" {
                fallos.push(format!("{:02}h={}", k * 4, importe(b.residuo)));
            }
            tramos.push(i);
            decisiones.push(json!({
                "corte_ms": corte, "hora_utc": k * 4, "ventana": tramo,
                "cambio_observado": tramo.cambio(), "precios": precios, "usdt": b,
                "envios": r.envios.get(&corte), "fuera_contexto": r.fuera.get(&corte),
            }));
        }
        let b = balance(sumar(&tramos), v.neto());
        let juicio = r.retorno_unitario(t, v);
        let unitario = juicio.as_ref().map(|(r, _)| *r);
        let uso = if e.agotada.is_some() {
            "DETENIDA"
        } else if primero.is_none_or(|inicio| dia < inicio) {
            "INICIO_PARCIAL"
        } else if esperado != Some(dia) {
            "HUECO_PREVIO"
        } else if let Some((neto, cambios)) = juicio {
            if anclas.is_empty() {
                anotar(&mut anclas, v.inicio.unwrap());
            }
            for cuenta in cambios {
                anotar(&mut anclas, cuenta);
            }
            anotar(&mut anclas, v.fin.unwrap());
            e.observar(dia, neto);
            esperado = Some(dia + 1);
            if neto.abs() > TOPE {
                "CONTADO_CON_RECORTE"
            } else {
                "CONTADO"
            }
        } else if dias.last() == Some(&dia) {
            "PARCIAL"
        } else {
            "SIN_ANCLAS_VALIDAS"
        };
        lineas.push(linea(t, v, unitario, &b, &e, uso, &fallos));
        filas.push(json!({
            "dia_utc": fecha(t), "estado": e.estado(), "uso": uso, "ventana": v,
            "cambio_observado": v.cambio(), "retorno": v.retorno(),
            "retorno_unitario": unitario,
            "frente_reserva_pb": unitario.map(|x| (x - RESERVA) * 1e4),
            "frente_mitad_pb": unitario.map(|x| (x - MITAD) * 1e4),
            "usdt": b, "descuadres_por_hora": fallos, "ville": e.resumen(), "decisiones": decisiones,
        }));
    }
    let informe = json!({
        "estado": e.estado(), "ville": e.resumen(), "lectura": r.lectura,
        "parametros": {
            "reserva": RESERVA, "mitad": MITAD, "tope": TOPE, "alfa": ALFA_ESTRATEGIA,
            "umbral": e.contra_mitad.threshold, "margen_ms": MARGEN, "tolerancia_usdt": TOLERANCIA,
        },
        "por_tramos": true, "anclas": anclas, "dias": filas,
    });
    (informe, lineas, anclas)
}

fn leer_carpeta(carpeta: &Path) -> Resultado<Registro> {
    let mut rutas = Vec::new();
    for entrada in fs::read_dir(carpeta)? {
        let entrada = entrada?;
        let nombre = entrada.file_name();
        let nombre = nombre.to_string_lossy();
        if nombre.starts_with("salida_")
            && nombre.ends_with(".txt")
            && entrada.file_type()?.is_file()
        {
            rutas.push(entrada.path());
        }
    }
    rutas.sort();
    let mut r = Registro::default();
    for ruta in rutas {
        r.salida(BufReader::new(fs::File::open(ruta)?))?;
    }
    if r.lectura.archivos == 0 {
        return Err("no hay archivos salida_*.txt".into());
    }
    Ok(r)
}

/// La cartera se paró y se retomó dentro del mismo reparto: dos trozos seguidos son uno.
fn juntar(mut a: Detalle, b: Detalle) -> Option<Detalle> {
    let (x, y) = (a.hechos.as_mut()?, b.hechos?);
    if x.fin_ms > y.inicio_ms {
        return None;
    }
    x.fin_ms = y.fin_ms;
    x.posiciones_fin = y.posiciones_fin;
    x.ejecuciones.extend(y.ejecuciones);
    a.precios.extend(b.precios);
    Some(a)
}

fn leer_detalles(carpeta: &Path) -> Resultado<BTreeMap<u64, Detalle>> {
    let mut detalles = BTreeMap::new();
    let ruta = carpeta.join("detalle.jsonl");
    if ruta.try_exists()? {
        for (n, linea) in BufReader::new(fs::File::open(ruta)?).lines().enumerate() {
            let linea = linea?;
            if linea.trim().is_empty() {
                continue;
            }
            let d: Detalle = serde_json::from_str(&linea)
                .map_err(|e| format!("detalle.jsonl, línea {}: {e}", n + 1))?;
            let corte = d.corte_ms;
            let junto = match detalles.remove(&corte) {
                Some(antes) if antes != d => juntar(antes, d),
                _ => Some(d),
            };
            match junto.filter(|_| corte.is_multiple_of(PASO)) {
                Some(d) => drop(detalles.insert(corte, d)),
                None => {
                    return Err(
                        format!("detalle contradictorio o fuera de rejilla en {corte}").into(),
                    )
                }
            }
        }
    }
    Ok(detalles)
}

#[derive(Deserialize)]
struct Anterior {
    anclas: Anclas,
    #[serde(default)]
    por_tramos: bool,
}

impl Anterior {
    fn coincide(&self, anclas: &Anclas) -> bool {
        if self.por_tramos {
            return anclas.starts_with(&self.anclas);
        }
        // Antes sólo se guardaban las cuentas de medianoche.
        anclas
            .iter()
            .filter(|a| a.0 % DIA <= MARGEN)
            .take(self.anclas.len())
            .eq(self.anclas.iter())
    }
}

fn comprobar_historia(ruta: &Path, anclas: &Anclas) -> Resultado<()> {
    if ruta.try_exists()? {
        let antes: Anterior = serde_json::from_reader(BufReader::new(fs::File::open(ruta)?))?;
        if !antes.coincide(anclas) {
            return Err(
                "cambió o falta una cuenta ya apostada. Se conserva vigia.json, sin emitir ALTO"
                    .into(),
            );
        }
    }
    Ok(())
}

fn alto(carpeta: &Path, estado: &str, cerrar: bool) -> io::Result<()> {
    if cerrar && estado == "AGOTADA" {
        match fs::File::create_new(carpeta.join("ALTO")) {
            Ok(mut f) => writeln!(f, "AGOTADA")?,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn vigilar(carpeta: &Path, cerrar: bool) -> Resultado<()> {
    let r = leer_carpeta(carpeta)?;
    let detalles = leer_detalles(carpeta)?;
    let (informe, lineas, anclas) = evaluar(&r, &detalles);
    let ruta = carpeta.join("vigia.json");
    comprobar_historia(&ruta, &anclas)?;
    write_atomic(&ruta, &serde_json::to_vec_pretty(&informe)?)?;
    alto(carpeta, informe["estado"].as_str().unwrap(), cerrar)?;
    for fila in lineas {
        println!("{fila}");
    }
    Ok(())
}

// Reproducción sin acceso a la carpeta de la cartera. Mismos dos procesos,
// mismos cruces y prioridad que en el informe. Un día sin cruce cuenta como +∞.
#[derive(Deserialize)]
struct Fila {
    tramo: String,
    neto_esperando: f64,
}

fn simular(ruta: &Path) -> Resultado<()> {
    let mut muestra = Vec::new();
    for fila in csv::Reader::from_path(ruta)?.deserialize::<Fila>() {
        let fila = fila?;
        if fila.tramo == "reserva" {
            muestra.push(fila.neto_esperando);
        }
    }
    if muestra.len() != 518
        || muestra.iter().any(|r| !r.is_finite())
        || (muestra.iter().sum::<f64>() - 518.0 * RESERVA).abs() > 1e-12
    {
        return Err("la reserva no coincide con la calibración de la cartera".into());
    }
    const N: u32 = 1000;
    const H: u64 = 7300;
    println!("escenario,bloque_dias,replicas,horizonte_dias,objetivo,mediana_dias,p90_dias,objetivo_365,objetivo_horizonte,errores_primero,errores_horizonte,sin_decision");
    for bloque in [1, 7] {
        for (nombre, restar) in [("reserva", 0.0), ("cero", RESERVA), ("mitad", MITAD)] {
            let cero = nombre == "cero";
            let objetivo = if cero { "AGOTADA" } else { "CONFIRMADA" };
            let mut tiempos = Vec::new();
            let (mut primero, mut errores, mut ninguno) = (0, 0, 0);
            for replica in 1..=N {
                let mut azar = 20_261_224 ^ 2_654_435_761_u32.wrapping_mul(replica);
                let mut j = 0;
                let mut e = Evidencia::nueva();
                for dia in 1..=H {
                    if (dia - 1) % bloque == 0 {
                        azar ^= azar << 13;
                        azar ^= azar >> 17;
                        azar ^= azar << 5;
                        j = ((azar as u64 * muestra.len() as u64) >> 32) as usize;
                    }
                    e.observar(dia, muestra[j] - restar);
                    j = (j + 1) % muestra.len();
                    if e.agotada.is_some() {
                        break;
                    }
                }
                let (bien, mal) = if cero {
                    (e.agotada, e.confirmada)
                } else {
                    (e.confirmada, e.agotada)
                };
                if let Some(t) = bien {
                    tiempos.push(t);
                }
                if let Some(t) = mal {
                    errores += 1;
                    if bien.is_none_or(|b| t < b || (t == b && !cero)) {
                        primero += 1;
                    }
                } else if bien.is_none() {
                    ninguno += 1;
                }
            }
            tiempos.sort_unstable();
            let cuantil = |k: usize| {
                tiempos
                    .get(k - 1)
                    .map_or_else(|| "ND".to_owned(), u64::to_string)
            };
            let anio = tiempos.iter().filter(|&&t| t <= 365).count();
            println!("{nombre},{bloque},{N},{H},{objetivo},{},{},{anio},{},{primero},{errores},{ninguno}",
                cuantil(500), cuantil(900), tiempos.len());
        }
    }
    Ok(())
}

/// Hasta qué tamaño se puede llevar la cartera según lo que ya ha ganado y perdido, con la cuenta prudente de
/// `tamano_cartera`: la mayor caída que se acepta y con qué probabilidad en un año. Un rendimiento por línea, de
/// cada día y a tamaño uno. Cero es que con esos datos no se puede defender ninguno.
fn tamano_que_aguanta(ruta: &Path) -> Resultado<()> {
    let dias: Vec<f64> = fs::read_to_string(ruta)?
        .lines()
        .map(|l| l.trim().parse())
        .collect::<Result<_, _>>()?;
    println!("dias={}", dias.len());
    for caida in [0.3, 0.5] {
        for p in [0.05, 0.1, 0.2] {
            let g = multiplicador(Some(&dias), caida, p, 5.0);
            println!("caida={caida} probabilidad={p} tamano={g:.2}");
        }
    }
    Ok(())
}

fn ejecutar() -> Resultado<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [modo, dias] if modo == "--tamano" => tamano_que_aguanta(Path::new(dias)),
        [modo, csv] if modo == "--simular" => simular(Path::new(csv)),
        [carpeta, opcion] if opcion == "--cerrar" && carpeta != "--simular" => {
            vigilar(Path::new(carpeta), true)
        }
        [carpeta] if carpeta != "--cerrar" && carpeta != "--simular" => {
            vigilar(Path::new(carpeta), false)
        }
        _ => Err(
            "uso: vigia_cartera CARPETA [--cerrar] | --simular cartera_dias.csv | --tamano DIAS"
                .into(),
        ),
    }
}

fn main() {
    if let Err(e) = ejecutar() {
        eprintln!("vigia_cartera: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const T: u64 = 1_704_067_200_000; // 2024-01-01 00:00 UTC

    fn agregar(r: &mut Registro, texto: &str) {
        r.salida(texto.as_bytes()).unwrap();
    }

    fn objetivos() -> Registro {
        let mut r = Registro::default();
        agregar(
            &mut r,
            &format!(
                "CUENTA {T} patrimonio=1000.0000 posiciones=0\n\
             OBJETIVO {{\"vela\":{},\"pesos\":{{\"A\":[0.500000,100],\"B\":[-0.200000,50]}}}}\n\
             CUENTA {} patrimonio=1044.5000 posiciones=2\n\
             OBJETIVO {{\"vela\":{},\"pesos\":{{\"A\":[0.2,110],\"B\":[0.1,45]}}}}\n",
                T - HORA,
                T + PASO,
                T + PASO - HORA
            ),
        );
        r
    }

    fn detalle() -> Detalle {
        serde_json::from_value(json!({
            "corte_ms": T, "precios": {"C":[25,30]},
            "hechos": {
                "inicio_ms": T, "fin_ms": T + PASO,
                "pesos_reales": {"A":0.5,"B":-0.2,"C":0.1},
                "sin_contrato": ["C"], "posiciones_fin": {"A":3,"B":-4},
                "ejecuciones": [
                    {"moneda":"A","cantidad":3,"precio":101,"comision":0.3},
                    {"moneda":"B","cantidad":-4,"precio":49.5,"comision":0.2}
                ]
            }
        }))
        .unwrap()
    }

    fn ejemplo() -> Importes {
        let r = objetivos();
        valorar(&r, T, r.ventana(T, PASO), Some(&detalle())).0
    }

    /// La que escribe la cartera de verdad, comprobada también en cartera_viva/apunte.rs.
    fn escrito() -> Detalle {
        serde_json::from_str(include_str!("../cartera_viva/detalle_ejemplo.jsonl")).unwrap()
    }

    #[test]
    fn con_lo_que_apunta_la_cartera_se_sabe_lo_que_cuesta_operar() {
        let r = objetivos();
        let v = r.ventana(T, PASO);
        let i = valorar(&r, T, v, Some(&escrito())).0;
        let b = balance(i, v.neto());
        exigir_cuadre(&b);
        assert!(
            b.objetivo_sin_filtro.is_none(),
            "no se sabe qué quedó fuera de Testnet"
        );
        let c = b.coste.unwrap();
        assert_eq!((c.negociado, c.esperando), (501.0, 303.0));
        assert_eq!(
            c.to_string(),
            " negociado=501.00 esperando=60.5% comision_pb=+9.98 precio_pb=+99.80"
        );
        // Sin la cuenta de la otra punta no hay desglose, pero lo que costó operar se sigue sabiendo.
        let mut r = r;
        r.cuentas.remove(&(T + PASO));
        let i = valorar(&r, T, r.ventana(T, PASO), Some(&escrito())).0;
        assert!(i.causas.is_none() && i.coste == Some(c));
    }

    #[test]
    fn dos_trozos_seguidos_del_mismo_reparto_son_uno() {
        let trozo = |desde: u64, hasta: u64, cual: usize| {
            let mut d = escrito();
            let h = d.hechos.as_mut().unwrap();
            (h.inicio_ms, h.fin_ms) = (desde, hasta);
            h.ejecuciones = vec![h.ejecuciones.remove(cual)];
            d
        };
        let (a, b) = (T + HORA, T + 2 * HORA);
        assert!(juntar(trozo(T, a, 0), trozo(b, T + PASO, 1)) == Some(escrito()));
        // El caso que debe fallar: dos que se pisan contarían dos veces lo mismo.
        assert!(juntar(trozo(T, b, 0), trozo(a, T + PASO, 1)).is_none());
    }

    fn exigir_cuadre(b: &Balance) {
        assert_eq!(
            b.cuadre, "CUADRA",
            "las cuatro causas no suman la diferencia: {:?}",
            b.residuo
        );
    }

    #[test]
    fn vela_de_las_23_decide_a_medianoche() {
        let r = objetivos();
        assert!(r.objetivo(T).is_some());
        assert!(r.objetivo(T - HORA).is_none());
        assert_eq!(fecha(T), "2024-01-01");
        assert_eq!(fecha(T - 1), "2023-12-31");
    }

    #[test]
    fn larga_corta_y_ausente_cuadran_con_el_patrimonio_independiente() {
        let r = objetivos();
        let b = balance(ejemplo(), r.ventana(T, PASO).neto());
        let c = b.causas.unwrap();
        assert!((b.objetivo_publicado.unwrap() - 70.0).abs() < 1e-10);
        assert_eq!(b.objetivo, Some(90.0));
        assert_eq!(b.diferencia, Some(45.5));
        assert_eq!(
            [c.comisiones, c.peor_precio, c.sin_poner, c.sin_testnet],
            [0.5, 5.0, 20.0, 20.0]
        );
        exigir_cuadre(&b);
    }

    #[test]
    #[should_panic(expected = "las cuatro causas no suman la diferencia")]
    fn cae_si_se_altera_una_comision() {
        let mut i = ejemplo();
        i.causas.as_mut().unwrap().comisiones += 0.25;
        let b = balance(i, Some(44.5));
        assert_eq!(b.residuo, Some(-0.25));
        exigir_cuadre(&b);
    }

    #[test]
    fn desajustes_opuestos_no_se_ocultan_al_sumar() {
        let i = ejemplo();
        let a = balance(i, Some(43.5));
        let b = balance(i, Some(45.5));
        assert_eq!(a.cuadre, "DESCUADRE");
        assert_eq!(b.cuadre, "DESCUADRE");
        assert_eq!(a.residuo, Some(1.0));
        assert_eq!(b.residuo, Some(-1.0));
        exigir_cuadre(&balance(sumar(&[i, i]), Some(89.0)));
    }

    #[test]
    fn sin_ejecuciones_no_se_inventa_la_atribucion() {
        let r = objetivos();
        let v = r.ventana(T, PASO);
        let b = balance(valorar(&r, T, v, None).0, v.neto());
        assert_eq!(b.cuadre, "SIN_ATRIBUIR");
        assert!((b.sin_atribuir.unwrap() - 25.5).abs() < 1e-10);
        assert!(b.causas.is_none() && b.residuo.is_none());
    }

    #[test]
    fn una_salida_de_la_seleccion_no_es_retorno_cero() {
        let mut r = objetivos();
        r.objetivos.get_mut(&(T + PASO)).unwrap().remove("B");
        let v = r.ventana(T, PASO);
        let (i, p) = valorar(&r, T, v, None);
        assert!(i.publicado.is_none());
        assert!((i.cobertura.aporte_valorado.unwrap() - 50.0).abs() < 1e-10);
        assert_eq!(i.cobertura.nominal_valorado, 500.0);
        assert_eq!(p["sin_precio_final"], json!(["B"]));
        let mut d = detalle();
        d.precios.insert("B".into(), [50.0, 45.0]);
        exigir_cuadre(&balance(valorar(&r, T, v, Some(&d)).0, v.neto()));
    }

    #[test]
    fn corte_a_mitad_de_utf8_y_relectura_sin_duplicar() {
        let mut r = Registro::default();
        let linea = format!("\u{feff}CUENTA {T} patrimonio=21.5000 posiciones=1\r\n");
        let mut bytes = linea.as_bytes().to_vec();
        bytes.extend_from_slice(b"FUERA X: \xc3");
        r.salida(bytes.as_slice()).unwrap();
        agregar(&mut r, &linea);
        assert_eq!(r.cuentas.len(), 1);
        assert_eq!(r.lectura.incompletas, 1);
        assert_eq!(r.lectura.repetidas, 1);
        assert_eq!(r.ancla(T).unwrap().patrimonio, 21.5);
    }

    #[test]
    fn se_pueden_completar_solo_los_precios() {
        let mut r = objetivos();
        r.objetivos.remove(&(T + PASO));
        let d: Detalle = serde_json::from_value(json!({
            "corte_ms": T, "precios": {"A":[100,110],"B":[50,45]}
        }))
        .unwrap();
        let v = r.ventana(T, PASO);
        let (i, _) = valorar(&r, T, v, Some(&d));
        assert!((i.publicado.unwrap() - 70.0).abs() < 1e-10);
        assert!(i.sin_filtro.is_none() && i.causas.is_none());
    }

    #[test]
    fn acuses_no_son_ordenes_llenas_ni_ejecuciones_finales() {
        let mut r = Registro::default();
        let s = format!(
            "ORDEN {T} A Venta 3 Ok(Parte {{ llenado: 0.5, sigue: true }})\n\
             ORDEN {T} B Compra 1 Ok(Rechazada(-5022))\n\
             ORDEN {T} C Compra 2 Ok(SinTurno)\n\
             ORDEN {T} D Venta 1 Err(\"sin respuesta\")\n\
             ORDEN {T} E Compra 1 Ok(Ausente)\n\
             ORDEN {T} F Compra 1 Ok(Parte {{ llenado: 1.0, sigue: false }})\n"
        );
        agregar(&mut r, &s);
        agregar(&mut r, &s);
        let e = &r.envios[&T];
        assert_eq!(
            (
                e.solicitudes,
                e.vivas_al_responder,
                e.rechazadas,
                e.sin_turno,
                e.inciertas
            ),
            (6, 1, 1, 1, 2)
        );
        assert_eq!(e.llenado_inicial_neto["A"], -0.5);
        assert_eq!(e.llenado_inicial_neto["F"], 1.0);
        assert_eq!(r.lectura.repetidas, 6);
    }

    #[test]
    fn fuera_y_fin_no_son_preciadas_como_operaciones() {
        let mut r = Registro::default();
        agregar(
            &mut r,
            &format!(
                "FUERA X: en Testnet vale 20 y de verdad 10\nFUERA Z: serie incompleta\n\
             OBJETIVO {{\"vela\":{},\"pesos\":{{}}}}\nFUERA Y: ha dejado de cotizar\n\
             FIN cuenta a cero\nFIN cuenta a cero\n",
                T - HORA
            ),
        );
        assert_eq!(r.fuera[&T].len(), 3);
        assert_eq!(r.lectura.finales, 1);
        assert!(r.cuentas.is_empty());
    }

    #[test]
    fn reinicio_mismo_dia_un_solo_retorno_y_ningun_dia_abierto() {
        let mut r = objetivos();
        let reinicio = format!(
            "CUENTA {} patrimonio=1044.5000 posiciones=2\n\
             CUENTA {} patrimonio=990.0000 posiciones=1\n\
             CUENTA {} patrimonio=1010.0000 posiciones=0\n",
            T + PASO,
            T + 13 * HORA,
            T + DIA + 60_000
        );
        agregar(&mut r, &reinicio);
        agregar(&mut r, &reinicio);
        let (informe, filas, anclas) = evaluar(&r, &BTreeMap::new());
        assert_eq!(filas.len(), 2);
        assert_eq!(anclas.len(), 2);
        assert_eq!(informe["ville"]["dias"], 1);
        assert_eq!(informe["dias"][0]["retorno"], json!(0.01));
        assert_eq!(informe["dias"][1]["uso"], "PARCIAL");
    }

    #[test]
    fn seis_tramos_comparten_las_siete_anclas_del_dia() {
        let mut r = Registro::default();
        for k in 0..=6 {
            let t = T + k * PASO;
            let p = (100 + k) as f64;
            r.objetivos.insert(t, Mapa::from([("A".into(), [1.0, p])]));
            r.cuentas.insert(
                t,
                Cuenta {
                    ms: t,
                    patrimonio: 10.0 * p,
                    posiciones: 1,
                },
            );
        }
        let (informe, _, _) = evaluar(&r, &BTreeMap::new());
        let dia = &informe["dias"][0];
        assert_eq!(dia["decisiones"].as_array().unwrap().len(), 6);
        assert_eq!(dia["usdt"]["cuenta"], json!(60.0));
        assert!(dia["usdt"]["diferencia"].as_f64().unwrap().abs() < 1e-10);
        assert_eq!(informe["ville"]["recortes"], 1);
    }

    #[test]
    fn el_juicio_divide_cada_ganancia_por_el_tamano_vigente() {
        let mut r = Registro::default();
        let mitad = T + DIA / 2;
        for (ms, patrimonio) in [(T, 1000.0), (mitad, 1010.0), (T + DIA, 1070.0)] {
            r.cuentas.insert(
                ms,
                Cuenta {
                    ms,
                    patrimonio,
                    posiciones: 1,
                },
            );
        }
        r.tamanos
            .extend([(T, 1.0), (T + PASO, 1.0), (mitad, 3.0), (T + DIA, 2.0)]);
        let (informe, _, anclas) = evaluar(&r, &BTreeMap::new());
        assert_eq!(anclas.len(), 3);
        let viejo = json!({"anclas": [anclas[0], anclas[2]]});
        let antes: Anterior = serde_json::from_value(viejo).unwrap();
        assert!(antes.coincide(&anclas));
        let nuevo: Anterior = serde_json::from_value(informe.clone()).unwrap();
        assert!(!nuevo.coincide(&antes.anclas));
        assert_eq!(informe["dias"][0]["retorno"], json!(0.07));
        assert_eq!(informe["ville"]["media_sin_recorte"], json!(0.03)); // (10 + 60/3) / 1000
        assert_eq!(informe["ville"]["recortes"], 0);
        r.cuentas.remove(&mitad);
        assert_eq!(evaluar(&r, &BTreeMap::new()).0["ville"]["dias"], 0);
    }

    /// A tamaño tres el dinero se mueve el triple y la estrategia es la misma.
    #[test]
    fn el_tamano_explica_el_dinero_y_no_cambia_el_juicio() {
        let juicio = |tamano: f64| {
            let mut r = Registro::default();
            let (mut dinero, mut precio) = (1000.0, 100.0);
            for k in 0..=6 {
                let t = T + k * PASO;
                let texto = format!(
                    "CUENTA {t} patrimonio={dinero} posiciones=1\nOBJETIVO {{\"vela\":{},\"pesos\":{{\"A\":[1,{precio}]}}}}\nTAMANO {tamano} veces {dinero:.2}: 1 monedas\n",
                    t - HORA,
                );
                agregar(&mut r, &texto);
                dinero *= 1.0 + tamano * 0.005;
                precio *= 1.005;
            }
            assert_eq!(r.lectura.invalidas, 0);
            evaluar(&r, &BTreeMap::new()).0
        };
        let (uno, tres) = (juicio(1.0), juicio(3.0));
        for x in [&uno, &tres] {
            assert_eq!(x["ville"]["dias"], 1);
            assert!(x["dias"][0]["usdt"]["diferencia"].as_f64().unwrap().abs() < 1e-6);
        }
        // Lo que separa un 3,04 % de la tercera parte de un 9,34 % es el interés compuesto dentro del día.
        let e = |x: &Value| x["ville"]["contra_cero"].as_f64().unwrap();
        assert!(
            (e(&uno) - e(&tres)).abs() < 0.01,
            "{} {}",
            e(&uno),
            e(&tres)
        );
    }

    #[test]
    fn no_salta_un_dia_perdido_para_apostar_el_siguiente() {
        let mut r = Registro::default();
        for k in [0, 1, 3, 4] {
            let ms = T + k * DIA;
            r.cuentas.insert(
                ms,
                Cuenta {
                    ms,
                    patrimonio: 1000.0,
                    posiciones: 0,
                },
            );
        }
        let (informe, _, anclas) = evaluar(&r, &BTreeMap::new());
        assert_eq!(anclas.len(), 2);
        assert_eq!(informe["dias"][2]["uso"], "HUECO_PREVIO");
        assert_eq!(informe["ville"]["dias"], 1);
    }

    #[test]
    fn conflictos_no_se_resuelven_escogiendo_el_mejor() {
        let mut r = objetivos();
        agregar(
            &mut r,
            &format!(
                "CUENTA {T} patrimonio=9999.0000 posiciones=0\n\
             OBJETIVO {{\"vela\":{},\"pesos\":{{}}}}\n",
                T - HORA
            ),
        );
        assert!(r.objetivo(T).is_none() && r.ancla(T).is_none());
    }

    #[test]
    fn el_primer_factor_tiene_el_signo_y_la_escala_correctos() {
        let mut e = Evidencia::nueva();
        e.observar(1, 0.01);
        assert!((e.contra_cero.e_value - 1.1).abs() < 1e-12);
        assert!(
            (e.contra_mitad.e_value - (1.0 + 0.5 * (MITAD - 0.01) / (TOPE + MITAD))).abs() < 1e-12
        );
        assert_eq!(e.estado(), "APRENDIENDO");
        assert_eq!(e.contra_mitad.threshold, 20.0);
    }

    #[test]
    fn ambos_cruces_quedan_enclavados_y_agotada_prevalece() {
        let mut e = Evidencia::nueva();
        for d in 1..=20 {
            e.observar(d, TOPE);
        }
        assert_eq!(e.estado(), "CONFIRMADA");
        let cruce = e.confirmada;
        for d in 21..=150 {
            e.observar(d, -TOPE);
        }
        assert_eq!(e.estado(), "AGOTADA");
        assert_eq!(e.confirmada, cruce);
        let n = e.contra_mitad.count;
        e.observar(151, 0.10);
        assert_eq!(e.contra_mitad.count, n);
    }

    #[test]
    fn con_cero_se_rechaza_la_mitad_y_no_se_confirma() {
        let mut e = Evidencia::nueva();
        for d in 1..=1000 {
            e.observar(d, 0.0);
        }
        assert_eq!(e.estado(), "AGOTADA");
        assert_eq!(e.contra_cero.e_value, 1.0);
    }

    #[test]
    fn alto_solo_con_permiso_y_agotamiento_sin_sobrescribir() {
        let dir = env::temp_dir().join(format!("prueba_vigia_{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let ruta = dir.join("ALTO");
        alto(&dir, "AGOTADA", false).unwrap();
        alto(&dir, "CONFIRMADA", true).unwrap();
        alto(&dir, "APRENDIENDO", true).unwrap();
        assert!(!ruta.exists());
        alto(&dir, "AGOTADA", true).unwrap();
        assert!(ruta.is_file());
        fs::write(&ruta, "anterior").unwrap();
        alto(&dir, "AGOTADA", true).unwrap();
        assert_eq!(fs::read_to_string(&ruta).unwrap(), "anterior");
        fs::remove_file(ruta).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn carpeta_repetible_y_un_historial_recortado_no_reinicia_la_prueba() {
        let dir = env::temp_dir().join(format!("historia_vigia_{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let a = dir.join("salida_1.txt");
        let b = dir.join("salida_2.txt");
        let otro = dir.join("mirar_3.txt");
        let informe = dir.join("vigia.json");
        fs::write(
            &a,
            format!("CUENTA {T} patrimonio=1000.0000 posiciones=0\n"),
        )
        .unwrap();
        fs::write(
            &b,
            format!("CUENTA {} patrimonio=970.0000 posiciones=0\n", T + DIA),
        )
        .unwrap();
        fs::write(
            &otro,
            format!("CUENTA {T} patrimonio=9.0000 posiciones=1\n"),
        )
        .unwrap();
        vigilar(&dir, false).unwrap();
        let previo = fs::read(&informe).unwrap();
        let valor: Value = serde_json::from_slice(&previo).unwrap();
        assert_eq!(valor["ville"]["dias"], 1);
        assert_eq!(valor["lectura"]["archivos"], 2);
        vigilar(&dir, false).unwrap();
        assert_eq!(fs::read(&informe).unwrap(), previo);
        fs::remove_file(&a).unwrap();
        assert!(vigilar(&dir, true).is_err());
        assert_eq!(fs::read(&informe).unwrap(), previo);
        assert!(!dir.join("ALTO").exists());
        for archivo in [b, otro, informe] {
            fs::remove_file(archivo).unwrap();
        }
        fs::remove_dir(dir).unwrap();
    }
}
