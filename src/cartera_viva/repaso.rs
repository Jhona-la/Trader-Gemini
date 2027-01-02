//! Un cierre de la bolsa que ya pasó, vuelto a operar con la regla del programa y con todo lo que se negoció de verdad.
//!
//! Dice lo que tenía que haber ganado, y con eso se decide cuánto poner en el siguiente. Se decide cada quince segundos y la
//! orden espera al mejor precio del libro, detrás de todas las que suele haber. Se llena con lo que se negocia a ese precio cuando
//! le llega el turno, y con todo lo que lo pasa de largo. No habla con nadie ni toca ninguna cuenta.
use super::abierta::Mirada;
use super::cerrada::{
    catalogo, meta, vuelve_antes, Ajustes, Memoria, Quieren, Regla, Vivo, VISTOS_MS,
};
use super::*;
use risk_engine::tamano_cartera::BLOQUE;
use std::io::Read;
use strategy_core::{
    bolsa_cerrada::{self as regla, foto, Foto, Vistos, HORAS},
    cartera_junta::Ahora,
};

const CADA_MS: u64 = 15_000;
/// Lo que tarda una orden en llegar al libro.
const TARDA_MS: u64 = 1_000;
/// Al volver la bolsa se sale esperando en el libro durante una hora. Lo que quede entonces se cruza, y eso se paga.
const SALE_MS: u64 = HORA_MS;
const CRUZAR: f64 = 3.6e-4;
/// Lo que suele haber en el mejor precio de un contrato, en dólares: esto, por lo que mueve en una hora elevado a dos tercios. Sale
/// de los libros de 195 contratos, grabados el 27 y el 28 de diciembre de 2026. Es el doble de lo que hay: así las órdenes que se
/// llenan ganan lo que con la cola de verdad o algo menos, y se llenan menos. El 1 de diciembre, que no se usó para sacarlo, igual.
/// PALANCA_QUE_SALE_SOLA_20261228.md.
const COLA: f64 = 0.226;
/// La palanca que deja Binance en casi todos, y la parte de lo puesto que tiene que haber siempre en la cuenta. Es lo que se
/// supone si no se dice otra cosa: [`Cierre::con_tramos`].
const PALANCA: (u8, f64) = (10, 0.05);
/// La parte de la cuenta que se puede llevar en una hora que todo se mueva a la vez: antes de eso, lo que sobra se suelta.
pub const SUELTA: f64 = 0.05;
/// En cuántos contratos como mucho se tiene posición a la vez. Binance se guarda dejar en sólo cerrar a quien tenga posición u orden
/// en cincuenta o más.
pub const JUNTOS: usize = 48;
/// Las velas de una hora que trae cada contrato, hasta que cierra la bolsa.
const DE_ANTES: usize = 337;
const PASOS_POR_HORA: usize = (HORA_MS / CADA_MS) as usize;
/// El golpe que ningún cierre ha traído: en lo que se queda el mercado, y a qué horas empieza y acaba de caer.
const GOLPE: (f64, [usize; 2]) = (0.9, [14, 22]);
/// Lo que le queda por caer tantos minutos antes de acabar, en partes del golpe. Es lo más que cayeron en ese rato 454 caídas de un
/// diez por ciento en un día, de bitcoin y de ether entre 2018 y 2026: dos de cada tres, eso o menos. Con un golpe de cada 348 cierres
/// ([`risk_engine::tamano_cartera`]), uno peor que éste viene menos de una vez en veinte años, que es lo que se acepta. Lo peor llega al
/// final, como en ellas: a la mitad le faltaban menos de cuatro partes de diez. PALANCA_QUE_SALE_SOLA_20261228.md.
const LE_QUEDA: [(f64, f64); 11] = [
    (0.0, 0.0),
    (1.0, 0.27),
    (2.0, 0.31),
    (5.0, 0.37),
    (10.0, 0.43),
    (15.0, 0.47),
    (30.0, 0.55),
    (60.0, 0.66),
    (120.0, 0.76),
    (240.0, 0.86),
    (480.0, 1.0),
];

/// Lo que se negoció de golpe a un precio.
struct Trato {
    /// Desde que cerró la bolsa.
    ms: u64,
    precio: f64,
    dolares: f32,
    /// Vendió el que cruzó: el precio es el mejor de compra.
    vende: bool,
}

struct Contrato {
    nombre: String,
    /// Sin reglas ya no cotiza. Ayuda a saber qué se mueve junto, y no se opera.
    filtro: Option<Filtro>,
    /// Cuántas horas antes que la bolsa vuelve a saberse lo que vale, si es antes.
    vuelve_antes: Option<u64>,
    /// Cierre y dinero de cada hora, hasta que cierra la bolsa.
    velas: [Vec<f64>; 2],
    /// Por cuánto se parten los precios de `tratos`.
    decimales: f64,
    /// Los milisegundos, el precio y los dólares, que son un `f32` con signo menos si vendió el que cruzó.
    tratos: Vec<[u32; 3]>,
}

/// Lo escribe `scripts/cierres_bolsa.py`.
pub struct Cierre {
    /// Cuándo cerró la bolsa y cuándo volvió, en milisegundos.
    pub empieza: u64,
    pub vuelve: u64,
    contratos: Vec<Contrato>,
    pagos: Option<Mapa<Vec<UnPago>>>,
    reglas: Mapa<Reglas>,
    /// Sin dinero todavía, con la palanca de cada contrato.
    cuenta: Cuenta,
}

/// Una manera de llevarlo: los dólares de la cuenta, las veces que se ponen entre todos, la parte de la cuenta que se puede
/// llevar el peor salto de un contrato, y la aversión si se mira a todos a la vez. Entonces las veces son lo más que se pone. Con
/// cero, el reparto de siempre. Lo último, la parte de la cuenta que ocupa la garantía si el total no tiene tope y cada contrato
/// va con la palanca más alta que deja Binance. Con cero, sí lo tiene. Todas sueltan con [`SUELTA`].
pub type Manera = [f64; 5];

/// Lo más que se pone en un contrato, en partes de la cuenta, según lo que se puede llevar su peor salto.
pub fn en_uno(quita: f64) -> f64 {
    0.56 * quita / QUITA
}

/// Cómo se operó un cierre: con cuántos dólares, las veces la cuenta que se ponían, lo más que se ponía en un contrato y lo que
/// se podía llevar su peor salto si cada uno llevaba lo suyo, con cuánto se soltaba, lo que cambiaba la regla del dinero que había y
/// desde cuándo mandó cada una, entre qué momentos y con qué contratos.
pub struct Corrida {
    pub cuenta: f64,
    pub veces: f64,
    pub cada_uno: Option<[f64; 2]>,
    pub suelta: Option<f64>,
    pub juntos: Option<usize>,
    /// Lo más que se ponía entre todos si la regla no lo decía.
    pub entre_todos: Option<f64>,
    pub cierra: Vec<(u64, Cierra)>,
    /// La parte de la cuenta que ponía, y desde cuándo. Con cero no abría nada.
    pub pone: Vec<(u64, f64)>,
    pub desde: u64,
    pub hasta: u64,
    pub contratos: BTreeSet<String>,
}

/// Lo que dio, en partes de la cuenta.
#[derive(Clone, Debug, PartialEq)]
pub struct Camino {
    /// En trozos iguales de tiempo, cada uno sobre lo que había al empezarlo.
    pub trozos: [f64; BLOQUE],
    pub gana: f64,
    /// Financiación neta en partes de la cuenta inicial. Sin datos queda sin medir.
    pub pagos: Option<f64>,
    pub llenas: u32,
    /// Lo que puso y quitó cada contrato, en dólares.
    pub de_cada_uno: Mapa<f64>,
}

/// A los cuántos milisegundos de cerrar la bolsa, qué parte de lo que vale paga el que compró, y a qué precio de marca hizo la
/// cuenta Binance, si lo dice.
type UnPago = (u64, f64, Option<f64>);
/// Lo que mandaba, y desde qué paso.
type Desde<'a, T> = &'a [(usize, T)];

/// Por cuánto multiplica el golpe un precio de ese momento: `cae` es cuánto se mueve éste con todos.
fn golpe(ms: u64, cae: f64) -> f64 {
    let (queda, [_, acaba]) = GOLPE;
    let faltan = (acaba as f64 * HORA_MS as f64 - ms as f64) / 60_000.0;
    let i = LE_QUEDA.partition_point(|x| x.0 < faltan);
    let le_queda = match (i.checked_sub(1), LE_QUEDA.get(i)) {
        (None, _) => 0.0,
        (_, None) => 1.0,
        (Some(j), Some((hasta, mas))) => {
            let (desde, menos) = LE_QUEDA[j];
            menos + (mas - menos) * (faltan - desde) / (hasta - desde)
        }
    };
    (cae * queda.ln() * (1.0 - le_queda)).exp()
}

/// Lee números seguidos de un archivo.
struct Lector<R>(R);

impl<R: Read> Lector<R> {
    fn trae<const N: usize>(&mut self) -> Resultado<[u8; N]> {
        let mut b = [0; N];
        (self.0.read_exact(&mut b)).map_err(|e| format!("el cierre está cortado: {e}"))?;
        Ok(b)
    }
    fn u32(&mut self) -> Resultado<u32> {
        self.trae().map(u32::from_le_bytes)
    }
    fn velas(&mut self) -> Resultado<Vec<f64>> {
        let sin_dato = std::iter::repeat_n(Ok(f64::NAN), HORAS - DE_ANTES);
        let suyas = (0..DE_ANTES).map(|_| self.trae().map(f64::from_le_bytes));
        sin_dato.chain(suyas).collect()
    }
}

impl Contrato {
    fn lee(l: &mut Lector<impl Read>, reglas: &Mapa<Reglas>, antes: &Mapa<u64>) -> Resultado<Self> {
        let nombre = l.trae::<32>()?;
        let nombre = std::str::from_utf8(&nombre).map_err(|e| e.to_string())?;
        let nombre = nombre.trim_end_matches('\0').to_owned();
        let velas = [l.velas()?, l.velas()?];
        let decimales = 10f64.powi(l.u32()? as i32);
        let tratos = (0..l.u32()?)
            .map(|_| Ok([l.u32()?, l.u32()?, l.u32()?]))
            .collect::<Resultado<Vec<[u32; 3]>>>()?;
        let bien =
            |[_, precio, dolares]: &[u32; 3]| *precio > 0 && f32::from_bits(*dolares).is_finite();
        let en_orden = tratos.is_sorted_by_key(|t| t[0]);
        if !(1.0..=1e9).contains(&decimales) || !en_orden || !tratos.iter().all(bien) {
            return Err(format!("{nombre}: operaciones rotas o sin orden"));
        }
        Ok(Self {
            filtro: reglas.get(&nombre).map(|r| r.limite),
            vuelve_antes: antes.get(&nombre).copied(),
            velas,
            decimales,
            tratos,
            nombre,
        })
    }

    /// Lo que se negoció. Si hay un golpe, a lo que se habría negociado: `cae` es cuánto se mueve éste con todos.
    fn tratos(&self, cae: f64) -> impl Iterator<Item = Trato> + '_ {
        self.tratos.iter().map(move |[ms, precio, dolares]| {
            let (ms, dolares) = (u64::from(*ms), f32::from_bits(*dolares));
            Trato {
                ms,
                precio: f64::from(*precio) / self.decimales * golpe(ms, cae),
                dolares: dolares.abs(),
                vende: dolares.is_sign_negative(),
            }
        })
    }

    /// Las velas de antes y las de tantas horas del cierre.
    fn velas(&self, horas: usize, cae: f64) -> [Vec<f64>; 2] {
        let [mut cierre, mut dinero] = self.velas.clone();
        let mut tratos = self.tratos(cae).peekable();
        for h in 1..=horas as u64 {
            let (mut ultimo, mut suma) = (cierre[cierre.len() - 1], 0.0);
            while let Some(t) = tratos.next_if(|t| t.ms < h * HORA_MS) {
                (ultimo, suma) = (t.precio, suma + f64::from(t.dolares));
            }
            cierre.push(ultimo);
            dinero.push(suma);
        }
        [cierre, dinero]
    }

    /// Lo que suele tener delante una orden recién puesta, en dólares, según lo que se movió en la semana de antes.
    fn cola(&self) -> f64 {
        let dinero = &self.velas[1];
        let semana = &dinero[dinero.len() - 168..];
        let suma: f64 = semana.iter().filter(|x| x.is_finite()).sum();
        COLA * (suma / semana.len() as f64).powf(2.0 / 3.0)
    }

    /// Rejilla del catálogo, sin inferirla de operaciones futuras.
    fn escalon(&self) -> f64 {
        self.filtro.map_or(1.0 / self.decimales, |f| f.tick_size)
    }

    /// Lo que se sabía cada quince segundos, y lo que le habría pasado a una orden puesta entonces.
    fn pasos(&self, cae: f64) -> impl Iterator<Item = Paso> + '_ {
        let escalon = self.escalon();
        let mut tratos = self.tratos(cae).peekable();
        let (mut ultimo, mut libro) = (self.velas[0][HORAS - 1], [f64::NAN; 2]);
        // Hasta un momento, el precio y el libro que va dejando cada operación. Las de una orden puesta también le tocan
        let mut hasta = move |ms: u64, puesta: Option<&mut Paso>| {
            let mut puesta = puesta;
            while let Some(t) = tratos.next_if(|t| t.ms < ms) {
                if let Some(p) = &mut puesta {
                    p.pasa_por(&t, escalon);
                }
                ultimo = t.precio;
                let (suyo, otro, hueco) = if t.vende { (0, 1, 1.0) } else { (1, 0, -1.0) };
                libro[suyo] = t.precio;
                // El otro lado, donde estaba si no se cruzan
                let bien = (libro[otro] - t.precio) * hueco > 0.0;
                if !bien {
                    libro[otro] = t.precio + hueco * escalon;
                }
            }
            (ultimo, libro)
        };
        let mut sigue = {
            let (ultimo, ve) = hasta(0, None);
            Paso::nuevo(ultimo, ve, hasta(TARDA_MS, None).1)
        };
        (1..).map(move |k| {
            let (ultimo, ve) = hasta(k * CADA_MS, Some(&mut sigue));
            sigue.visible = [sigue.justo, sigue.mas_alla];
            let (_, hay) = hasta(k * CADA_MS + TARDA_MS, Some(&mut sigue));
            std::mem::replace(&mut sigue, Paso::nuevo(ultimo, ve, hay))
        })
    }
}

/// Un contrato al empezar un paso, y lo que se negocia en él.
#[derive(Clone, Copy)]
struct Paso {
    ultimo: f64,
    /// El mejor precio de compra y el de venta al decidir: a eso se manda la orden. Lo que pase mientras viaja no lo cambia,
    /// pero si al llegar ya cruzaría, Binance la rechaza y no hay orden hasta el paso siguiente: entonces es el que hay al
    /// llegar, que es a lo que se puede cruzar.
    libro: [f64; 2],
    rechaza: [bool; 2],
    /// Dólares negociados mientras espera: los que vinieron a buscar justo ese precio, y los que lo pasaron de largo o llegaron
    /// hasta él desde el otro lado.
    justo: [f64; 2],
    mas_alla: [f64; 2],
    /// Lo mismo, hasta que se decide otra vez. Lo del segundo que tarda la orden se llena, pero se sabe después.
    visible: [[f64; 2]; 2],
}

impl Paso {
    fn nuevo(ultimo: f64, ve: [f64; 2], hay: [f64; 2]) -> Self {
        let rechaza = [ve[0] >= hay[1], ve[1] <= hay[0]];
        Self {
            ultimo,
            libro: [0, 1].map(|l| if rechaza[l] { hay[l] } else { ve[l] }),
            rechaza,
            justo: [0.0; 2],
            mas_alla: [0.0; 2],
            visible: [[0.0; 2]; 2],
        }
    }

    fn pasa_por(&mut self, t: &Trato, escalon: f64) {
        for (lado, signo) in [(0, 1.0), (1, -1.0)] {
            let mas_alla = (self.libro[lado] - t.precio) * signo / escalon;
            // A por el que compra viene el que cruza vendiendo
            let viene = t.vende == (lado == 0);
            if mas_alla > 0.5 || mas_alla > -0.5 && !viene {
                self.mas_alla[lado] += f64::from(t.dolares);
            } else if mas_alla > -0.5 {
                self.justo[lado] += f64::from(t.dolares);
            }
        }
    }
}

/// Una orden que espera en el libro.
#[derive(Clone)]
struct Orden {
    /// 0 compra y 1 vende.
    lado: usize,
    precio: f64,
    /// Lo que falta por llenar.
    falta: f64,
    /// Lo que tiene delante a su precio, en dólares.
    delante: f64,
    /// Lo que ha llegado hasta ella y no daba para un lote, en dólares.
    le_toca: f64,
}

impl Orden {
    /// La que se manda para pasar de lo que se tiene a lo que se quiere, si la dejan salir. Si no cambia de precio ni pide más, sigue
    /// en su sitio. Si no, se pone detrás de toda la `cola`.
    fn pide(
        quiere: f64,
        tiene: f64,
        p: &Paso,
        f: Filtro,
        cola: f64,
        previa: Option<Self>,
    ) -> Option<Self> {
        let falta = quiere - tiene;
        let (lado, medio) = (usize::from(falta < 0.0), 0.5 * f.step_size);
        let (precio, falta) = (p.libro[lado], falta.abs());
        let hay = precio.is_finite() && !p.rechaza[lado];
        let sigue = previa.filter(|o| (o.lado, o.precio) == (lado, precio));
        let suya = (sigue.as_ref()).filter(|o| o.falta > medio && falta < o.falta + medio);
        let (delante, le_toca) = suya.map_or((cola, 0.0), |o| (o.delante, o.le_toca));
        (falta > medio && hay)
            .then_some(Self {
                lado,
                precio,
                falta,
                delante,
                le_toca,
            })
            .filter(|o| o.admisible(f, tiene, sigue.as_ref()))
    }

    fn admisible(&self, f: Filtro, posicion: f64, previa: Option<&Orden>) -> bool {
        // El resto intacto ya estaba en el libro. Cambiar precio o cantidad exige otra validación.
        if previa.is_some_and(|o| {
            o.lado == self.lado
                && o.precio == self.precio
                && (o.falta - self.falta).abs() < 0.5 * f.step_size
        }) {
            return true;
        }
        let reduce = (self.lado == 1) == (posicion > 0.) && self.falta <= posicion.abs();
        self.falta >= f.min_qty && (reduce || self.falta * self.precio >= f.min_notional)
    }

    /// Lo que se le llena en un paso, con su signo.
    fn espera(&mut self, paso: [[f64; 2]; 2], lote: f64) -> f64 {
        let [justo, mas_alla] = paso.map(|x| x[self.lado]);
        let antes = self.delante.min(justo);
        // Si alguien pasó de largo, delante no quedaba nadie
        self.delante = if mas_alla > 0.0 {
            0.0
        } else {
            self.delante - antes
        };
        self.le_toca += justo - antes + mas_alla;
        let cabe = self.le_toca / self.precio;
        let llena = if cabe >= self.falta {
            self.falta
        } else {
            (cabe / lote + 1e-9).floor() * lote
        };
        self.falta -= llena;
        self.le_toca -= llena * self.precio;
        if self.lado == 0 {
            llena
        } else {
            -llena
        }
    }

    /// Lo que se le llena en un paso, en dos: lo que ya se sabe al decidir otra vez y lo del segundo que tarda la orden, que se
    /// sabe después. Al acabar ya no se decide y se sabe todo.
    fn llena(&mut self, p: &Paso, lote: f64, acaba: bool) -> [f64; 2] {
        let sabido = self.clone().espera(p.visible, lote);
        let todo = self.espera([p.justo, p.mas_alla], lote);
        if acaba {
            [todo, 0.0]
        } else {
            [sabido, todo - sabido]
        }
    }
}

/// Lo conocido justo antes del pago, dentro del paso de la orden que aún estaba en el libro.
struct Pago {
    ms: u64,
    i: usize,
    tipo: f64,
    /// El de marca, con el que Binance hace la cuenta. Si no lo dijo, el del último trato.
    precio: f64,
    lote: f64,
    antes: Paso,
}

impl Pago {
    fn paso(ms: u64) -> usize {
        (ms.saturating_sub(TARDA_MS) / CADA_MS) as usize
    }

    fn antes(c: &Contrato, mut p: Paso, cae: f64, escalon: f64, ms: u64) -> Paso {
        let inicio = Self::paso(ms) as u64 * CADA_MS;
        let desde = c.tratos.partition_point(|t| u64::from(t[0]) < inicio);
        p.justo = [0.0; 2];
        p.mas_alla = [0.0; 2];
        for t in c.tratos(cae).skip(desde).take_while(|t| t.ms < ms) {
            p.ultimo = t.precio;
            if t.ms >= inicio + TARDA_MS {
                p.pasa_por(&t, escalon);
            }
        }
        p
    }

    fn toca(&self, ahora: u64, fin: u64) -> bool {
        self.ms < ahora + TARDA_MS
            // La última financiación precede al cruce forzoso.
            && self.ms <= fin
    }

    fn importe(&self, tiene: f64, orden: Option<&Orden>) -> f64 {
        // No consumir dos veces la cola. La orden verdadera se llena con el paso entero.
        let llena = orden.cloned().map_or(0.0, |mut o| {
            o.espera([self.antes.justo, self.antes.mas_alla], self.lote)
        });
        let q = tiene + llena;
        if q.abs() > 0.5 * self.lote {
            -q * self.precio * self.tipo
        } else {
            0.0
        }
    }
}

impl Cierre {
    /// `info`, lo que responde Binance de sus contratos: de ahí salen las reglas de cada uno, como en el programa.
    pub fn lee(de: impl Read, info: &Value) -> Resultado<Self> {
        let mut l = Lector(de);
        if &l.trae::<8>()? != b"TRATOS1\0" {
            return Err("no es un cierre, o es de otra versión".into());
        }
        let reglas = catalogo(info)?;
        let antes = (filas(&info["symbols"])?.iter())
            .filter_map(|v| Some((v["symbol"].as_str()?.to_owned(), vuelve_antes(v)?)))
            .collect();
        let empieza = u64::from_le_bytes(l.trae()?);
        let horas = u64::from(l.u32()?);
        let contratos = (0..l.u32()?)
            .map(|_| Contrato::lee(&mut l, &reglas, &antes))
            .collect::<Resultado<Vec<_>>>()?;
        let vuelve = empieza
            .checked_add(horas * HORA_MS)
            .ok_or("hora fuera de rango")?;
        let entero = horas > 0
            && empieza >= HORA_MS
            && !regla::cerrada(empieza - HORA_MS)
            && !regla::cerrada(vuelve)
            && (0..horas).all(|h| regla::cerrada(empieza + h * HORA_MS));
        if !entero || l.trae::<1>().is_ok() {
            return Err("sobran datos, o no es un cierre de la bolsa entero".into());
        }
        let (palanca, tasa) = PALANCA;
        let tramos = |c: &Contrato| {
            serde_json::json!({"symbol": c.nombre, "brackets": [{"notionalFloor": 0, "notionalCap": 1e12,
                "initialLeverage": palanca, "maintMarginRatio": tasa, "cum": 0}]})
        };
        let tramos: Value = contratos.iter().map(tramos).collect();
        let cuenta = Cuenta {
            tramos: Arc::new(mantenimiento::leer(&tramos.to_string())?),
            palancas: (contratos.iter())
                .map(|c| (c.nombre.clone(), palanca))
                .collect(),
            ..Default::default()
        };
        Ok(Self {
            empieza,
            vuelve,
            contratos,
            pagos: None,
            reglas,
            cuenta,
        })
    }

    /// El archivo compañero de TRATOS1, con los tiempos relativos al cierre.
    pub fn lee_pagos(&mut self, de: impl Read) -> Resultado<()> {
        let pagos: Mapa<Vec<UnPago>> = serde_json::from_reader(de).map_err(|e| e.to_string())?;
        let fin = self.vuelve.saturating_sub(self.empieza) + SALE_MS;
        for nombre in self.nombres() {
            let mal = || format!("{nombre}: financiación incompleta o fuera de orden");
            let filas = pagos
                .get(nombre)
                .filter(|v| !v.is_empty())
                .ok_or_else(mal)?;
            // Un par de pagos a una o cuatro horas sólo puede acortar el plazo.
            let mut maximo = 8 * HORA_MS + 1000;
            let mut previo: Option<u64> = None;
            for &(ms, tipo, marca) in filas {
                if let Some(t) = previo {
                    let paso = ms.abs_diff(t);
                    if paso.abs_diff(HORA_MS) <= 1000 {
                        maximo = HORA_MS + 1000;
                    } else if paso.abs_diff(4 * HORA_MS) <= 1000 {
                        maximo = maximo.min(4 * HORA_MS + 1000);
                    }
                }
                if !tipo.is_finite()
                    || marca.is_some_and(|x| !x.is_finite() || x <= 0.0)
                    || ms > fin
                    || previo.is_some_and(|t| ms <= t)
                    || ms.saturating_sub(previo.unwrap_or(0)) > maximo
                {
                    return Err(mal());
                }
                previo = Some(ms);
            }
            if fin.saturating_sub(previo.unwrap_or(0)) > maximo {
                return Err(mal());
            }
        }
        self.pagos = Some(pagos);
        Ok(())
    }

    /// Lo que deja llevar Binance de cada contrato y lo que pide por ello, como lo dice `leverageBracket`. `puesta`, la palanca
    /// que tiene cada uno en la cuenta, si Binance no la deja más baja.
    pub fn con_tramos(&mut self, tramos: &str, puesta: u8) -> Resultado<()> {
        let suyos = mantenimiento::leer(tramos)?;
        let tramos = Arc::make_mut(&mut self.cuenta.tramos);
        for c in &self.contratos {
            let Some(suyo) = suyos.get(&c.nombre) else {
                continue;
            };
            let mas = suyo.iter().filter_map(|t| t.palanca).max();
            let mas = mas.ok_or_else(|| format!("{}: sin palanca", c.nombre))?;
            (self.cuenta.palancas).insert(c.nombre.clone(), puesta.min(mas));
            tramos.insert(c.nombre.clone(), suyo.clone());
        }
        Ok(())
    }

    pub fn nombres(&self) -> impl Iterator<Item = &str> {
        self.contratos.iter().map(|c| c.nombre.as_str())
    }

    /// Lo que iba diciendo de este cierre lo aprendido. Sin nada, la fórmula.
    pub fn mira(&self, sabe: Option<&Arc<Aprendido>>) -> Resultado<Visto<'_>> {
        let mut visto = self.pasa(sabe, vec![0.0; self.contratos.len()])?;
        let todos = 0..visto.vistos.len();
        visto.dicen = visto.dice(sabe.map(Arc::as_ref), todos.clone(), 1)?;
        visto.mueven = visto.se_mueven(todos);
        Ok(visto)
    }

    /// Lo que se veía en cada paso.
    fn pasa(&self, sabe: Option<&Arc<Aprendido>>, cae: Vec<f64>) -> Resultado<Visto<'_>> {
        let horas = ((self.vuelve - self.empieza) / HORA_MS) as usize;
        let velas: Vec<_> = (self.contratos.iter().zip(&cae))
            .map(|(c, cae)| c.velas(horas, *cae))
            .collect();
        let fotos = self.fotos(&velas, |_| true)?;
        let mueven = fotos[0].con_todos();
        let cuentan: Vec<_> = (0..mueven.len()).filter(|i| !mueven[*i].is_nan()).collect();
        let decide = horas * PASOS_POR_HORA;
        let mut todos: Vec<_> = (cuentan.iter())
            .map(|i| self.contratos[*i].pasos(cae[*i]))
            .collect();
        let pasos: Vec<_> = (0..=decide + (SALE_MS / CADA_MS) as usize)
            .flat_map(|_| {
                todos
                    .iter_mut()
                    .filter_map(Iterator::next)
                    .collect::<Vec<_>>()
            })
            .collect();
        drop(todos);
        let mut pagos = Vec::new();
        if let Some(tipos) = &self.pagos {
            for (j, &i) in cuentan.iter().enumerate() {
                let c = &self.contratos[i];
                let Some(filtro) = c.filtro else { continue };
                let escalon = c.escalon();
                for &(ms, tipo, marca) in &tipos[&c.nombre] {
                    let p = pasos[Pago::paso(ms) * cuentan.len() + j];
                    let antes = Pago::antes(c, p, cae[i], escalon, ms);
                    pagos.push(Pago {
                        ms,
                        i,
                        tipo,
                        precio: marca.map_or(antes.ultimo, |x| x * golpe(ms, cae[i])),
                        lote: filtro.step_size,
                        antes,
                    });
                }
            }
            pagos.sort_by_key(|p| p.ms);
        }
        let vistos = (pasos.chunks(cuentan.len()).take(decide).enumerate())
            .map(|(k, pasos)| {
                let mut precios = vec![f64::NAN; self.contratos.len()];
                (cuentan.iter().zip(pasos)).for_each(|(i, p)| precios[*i] = p.ultimo);
                Vistos {
                    ms: self.empieza + k as u64 * CADA_MS,
                    precios,
                }
            })
            .collect();
        Ok(Visto {
            cierre: self,
            sabe: sabe.cloned(),
            velas,
            fotos,
            cuentan,
            pasos,
            pagos,
            vistos,
            dicen: Vec::new(),
            mueven: Vec::new(),
        })
    }

    /// La foto que saca el programa cada hora. `opera`, los contratos que se pueden operar.
    fn fotos(&self, velas: &[[Vec<f64>; 2]], opera: impl Fn(&str) -> bool) -> Resultado<Vec<Foto>> {
        let una = |h: usize| {
            let ahora = self.empieza + h as u64 * HORA_MS;
            let ha_vuelto = |antes| !regla::cerrados_todos(ahora, antes);
            let series: Vec<_> = (velas.iter().zip(&self.contratos))
                .map(|([cierre, dinero], c)| regla::Serie {
                    cierre: &cierre[h..h + HORAS],
                    dinero: &dinero[h..h + HORAS],
                    se_opera: c.filtro.is_some()
                        && !c.vuelve_antes.is_some_and(ha_vuelto)
                        && opera(&c.nombre),
                })
                .collect();
            foto(&series, ahora - HORA_MS).ok_or("no hay contratos bastantes".to_string())
        };
        (0..velas[0][0].len() - HORAS).map(una).collect()
    }
}

/// Un cierre, y lo que decía de cada contrato lo aprendido cada quince segundos.
pub struct Visto<'a> {
    cierre: &'a Cierre,
    sabe: Option<Arc<Aprendido>>,
    velas: Vec<[Vec<f64>; 2]>,
    /// Una por hora.
    fotos: Vec<Foto>,
    /// Los que cuentan, y en cada paso lo de cada uno de ellos.
    cuentan: Vec<usize>,
    pasos: Vec<Paso>,
    pagos: Vec<Pago>,
    vistos: Vec<Vistos>,
    /// En cada paso con la bolsa cerrada, lo que le queda por devolver a cada uno de los que cuentan.
    dicen: Vec<Vec<f64>>,
    /// Y lo que se estaba moviendo cada uno y todos a la vez.
    mueven: Vec<Ahora>,
}

fn primer_paso(ms: u64, inicio: u64) -> usize {
    ms.saturating_sub(inicio).div_ceil(CADA_MS) as usize
}

impl<'a> Visto<'a> {
    /// Lo que dice `sabe` en unos pasos, uno de cada tantos.
    fn dice(
        &self,
        sabe: Option<&Aprendido>,
        pasos: std::ops::Range<usize>,
        cada: usize,
    ) -> Resultado<Vec<Vec<f64>>> {
        let pasos: Vec<_> = pasos.step_by(cada).collect();
        let dicen = a_la_vez(&pasos, |k| {
            let desde = Self::desde(k);
            match k {
                // Al cerrar todavía no se ha movido nada
                0 => Some(vec![0.0; self.cuentan.len()]),
                _ => self.fotos[k / PASOS_POR_HORA].por_volver(&self.vistos[desde..=k], sabe),
            }
        });
        (dicen.into_iter())
            .map(|d| d.filter(|d| d.len() == self.cuentan.len()))
            .collect::<Option<_>>()
            .ok_or("en este cierre los contratos no son siempre los mismos".into())
    }

    /// El primer paso que el programa tiene todavía en la memoria.
    fn desde(k: usize) -> usize {
        k.saturating_sub((VISTOS_MS / CADA_MS) as usize).max(1)
    }

    fn se_mueven(&self, pasos: std::ops::Range<usize>) -> Vec<Ahora> {
        a_la_vez(&pasos.collect::<Vec<_>>(), |k| {
            let vistos = self.vistos.get(Self::desde(k)..=k).unwrap_or_default();
            self.fotos[k / PASOS_POR_HORA].se_mueve(vistos)
        })
    }

    /// El mismo cierre con el mercado cayendo un diez por ciento, y cada contrato lo que le toque.
    pub fn con_golpe(&self) -> Resultado<Visto<'a>> {
        let mut cae = self.fotos[0].con_todos();
        cae.iter_mut().filter(|x| x.is_nan()).for_each(|x| *x = 1.0);
        let mut visto = self.cierre.pasa(self.sabe.as_ref(), cae)?;
        // Hasta entonces es lo mismo
        let igual = GOLPE.1[0] * PASOS_POR_HORA;
        visto.dicen = self.dicen[..igual].to_vec();
        visto.mueven = self.mueven[..igual].to_vec();
        let cambian = visto.dice(self.sabe.as_deref(), igual..visto.vistos.len(), 1)?;
        visto.dicen.extend(cambian);
        let cambian = visto.se_mueven(igual..visto.vistos.len());
        visto.mueven.extend(cambian);
        Ok(visto)
    }

    /// Lo que da cada manera.
    pub fn caminos(&self, maneras: &[Manera]) -> Vec<Camino> {
        self.caminos_con(maneras, true)
    }

    /// También se conserva la serie sin financiación para los cierres que aún no la tienen.
    pub fn caminos_con(&self, maneras: &[Manera], con_pagos: bool) -> Vec<Camino> {
        a_la_vez(maneras, |[cuenta, veces, quita, aversion, garantia]| {
            let ajustes = Ajustes {
                veces,
                en_uno: Some(en_uno(quita)),
                pierde: quita,
                suelta: Some(SUELTA),
                juntos: Some(JUNTOS),
                ..Default::default()
            };
            let vivos = self.vivos(&self.fotos, &ajustes);
            let regla = [(0, Cierra::de_todos(aversion, garantia))];
            self.opera(vivos, (&regla, &[]), cuenta, 1..self.dicen.len(), con_pagos)
        })
    }

    /// Lo que tenía que haber dado una corrida del programa.
    pub fn como_el_programa(&self, corrida: &Corrida) -> Resultado<Camino> {
        self.como_el_programa_con(corrida, true)
    }

    pub fn como_el_programa_con(&self, corrida: &Corrida, con_pagos: bool) -> Resultado<Camino> {
        let suyos = |s: &str| corrida.contratos.contains(s);
        let fotos = self.cierre.fotos(&self.velas, suyos)?;
        let paso = |ms| primer_paso(ms, self.cierre.empieza);
        let entre = paso(corrida.desde).max(1)..paso(corrida.hasta).min(self.dicen.len());
        let ajustes = Ajustes {
            veces: corrida.veces,
            en_uno: corrida.cada_uno.map(|[en_uno, _]| en_uno),
            pierde: corrida.cada_uno.map_or(QUITA, |[_, pierde]| pierde),
            suelta: corrida.suelta,
            juntos: corrida.juntos,
            entre_todos: corrida.entre_todos,
            ..Default::default()
        };
        let vivos = self.vivos(&fotos, &ajustes);
        let cierra: Vec<_> = (corrida.cierra.iter())
            .map(|(ms, regla)| (paso(*ms), *regla))
            .collect();
        let pone: Vec<_> = (corrida.pone.iter())
            .map(|(ms, x)| (paso(*ms), *x))
            .collect();
        Ok(self.opera(vivos, (&cierra, &pone), corrida.cuenta, entre, con_pagos))
    }

    /// Cuánto se parece a esto lo que dice otro archivo de lo aprendido: la correlación, mirando cada diez minutos.
    pub fn se_parece(&self, otro: &Aprendido) -> Resultado<f64> {
        let cada = 40;
        let dice = self.dice(Some(otro), 0..self.vistos.len(), cada)?;
        let (mut n, mut suma, mut juntos) = (0.0, [0.0; 2], [0.0; 3]);
        for (x, y) in (self.dicen.iter().step_by(cada).flatten()).zip(dice.iter().flatten()) {
            n += 1.0;
            suma = [suma[0] + x, suma[1] + y];
            juntos = [juntos[0] + x * x, juntos[1] + y * y, juntos[2] + x * y];
        }
        let varia = |i: usize| juntos[i] - suma[i] * suma[i] / n;
        Ok((juntos[2] - suma[0] * suma[1] / n) / (varia(0) * varia(1)).sqrt())
    }

    /// Lo que tiene el programa para decidir en cada hora.
    fn vivos(&self, fotos: &[Foto], ajustes: &Ajustes) -> Vec<Vivo> {
        let una = |foto: &Foto| Vivo {
            regla: Regla::Cerrada(foto.clone()),
            ajustes: ajustes.clone(),
            manda: Manda::siempre(None),
            cierra: Cierra::default(),
            nombres: self.cierre.nombres().map(String::from).collect(),
            mirado: 0,
            parte: 1.0,
            trabaja: f64::INFINITY,
            asia: None,
            #[cfg(test)]
            notas: None,
        };
        fotos.iter().map(una).collect()
    }

    /// Lo que decide el programa en un paso si lleva eso.
    fn decide(&self, vivo: &mut Vivo, k: usize, lleva: &Cuenta) -> Resultado<Quieren> {
        if let Regla::Cerrada(foto) = &mut vivo.regla {
            foto.dicho = Some(self.dicen[k].clone());
            if vivo.ajustes.suelta.is_some() {
                foto.ahora = Some(self.mueven[k].clone());
            }
        }
        let nombre = |i: &usize| self.cierre.contratos[*i].nombre.clone();
        let mirada = Mirada {
            precios: (self.cuentan.iter().zip(self.paso(k)))
                .map(|(i, p)| (nombre(i), p.ultimo))
                .collect(),
            ..Default::default()
        };
        let ahora = self.cierre.empieza + k as u64 * CADA_MS;
        let reglas = &self.cierre.reglas;
        vivo.pesos(&mirada, ahora, lleva, reglas, &mut Memoria::default())
    }

    /// El cierre con `cuenta` dólares. En los pasos de `entre` se decide, con la regla que mandaba en ese paso y la parte de la
    /// cuenta que ponía, y después se sale.
    fn opera(
        &self,
        mut vivos: Vec<Vivo>,
        (cierra, pone): (Desde<Cierra>, Desde<f64>),
        cuenta: f64,
        entre: std::ops::Range<usize>,
        con_pagos: bool,
    ) -> Camino {
        let (todos, veces) = (&self.cierre.contratos, vivos[0].ajustes.veces);
        let fin = entre.end + (SALE_MS / CADA_MS) as usize;
        // Los que se operan: su sitio entre los que cuentan, el que tienen en la lista y sus reglas
        let suyos: Vec<_> = (self.cuentan.iter().enumerate())
            .filter_map(|(j, i)| Some((j, *i, todos[*i].filtro?)))
            .collect();
        let colas: Vec<_> = todos.iter().map(Contrato::cola).collect();
        let mut lleva = self.cierre.cuenta.clone();
        let mut precios = vec![f64::NAN; todos.len()];
        let mut tiene: Vec<f64> = vec![0.0; todos.len()];
        let mut quiere = vec![0.0; todos.len()];
        let mut ordenes: Vec<Option<Orden>> = todos.iter().map(|_| None).collect();
        // Lo que dejaron las compras y las ventas de cada uno
        let mut dio = vec![0.0; todos.len()];
        let (mut antes, mut llenas, mut trozos) = (cuenta, 0, [0.0; BLOQUE]);
        let con_pagos = con_pagos && self.cierre.pagos.is_some();
        let lista = if con_pagos {
            self.pagos.as_slice()
        } else {
            &[]
        };
        let mut pendientes = lista.iter().peekable();
        let (mut neto, mut despues) = (0.0, Vec::new());
        let mut en_viaje = Vec::new();
        for k in 1..=fin {
            let mut hay = cuenta;
            let ahora = k as u64 * CADA_MS;
            while let Some(p) = pendientes.next_if(|p| p.toca(ahora, fin as u64 * CADA_MS)) {
                let pago = p.importe(tiene[p.i], ordenes[p.i].as_ref());
                neto += pago;
                if p.ms <= ahora {
                    dio[p.i] += pago;
                } else {
                    // Durante el segundo de viaje sigue la orden anterior. El saldo aún no se sabe.
                    despues.push((p.i, pago));
                }
            }
            for (j, i, filtro) in &suyos {
                if let Some(o) = &mut ordenes[*i] {
                    let p = &self.paso(k - 1)[*j];
                    let [llena, viaja] = o.llena(p, filtro.step_size, k >= entre.end);
                    if viaja != 0.0 {
                        en_viaje.push((*i, viaja, o.precio, filtro.step_size));
                    }
                    let algo = llena != 0.0 || viaja != 0.0;
                    llenas += u32::from(algo && o.falta < 0.5 * filtro.step_size);
                    if llena != 0.0 {
                        let queda = tiene[*i] + llena;
                        dio[*i] -= llena * o.precio;
                        let algo = queda.abs() > 0.5 * filtro.step_size;
                        tiene[*i] = if algo { queda } else { 0.0 };
                        apunta(&mut lleva, &todos[*i].nombre, tiene[*i]);
                    }
                }
                precios[*i] = self.paso(k)[*j].ultimo;
                hay += dio[*i] + tiene[*i] * precios[*i];
            }
            for (i, pago) in despues.drain(..) {
                dio[i] += pago;
            }
            if (k * BLOQUE).is_multiple_of(fin) && k < fin {
                trozos[k * BLOQUE / fin - 1] = hay / antes - 1.0;
                antes = hay;
            }
            if k >= entre.end {
                quiere.fill(0.0);
            } else if k >= entre.start {
                lleva.patrimonio = hay;
                let vivo = &mut vivos[k / PASOS_POR_HORA];
                vivo.cierra = (cierra.iter().rfind(|(desde, _)| *desde <= k))
                    .map_or_else(Cierra::default, |(_, regla)| *regla);
                let parte = pone.iter().rfind(|(desde, _)| *desde <= k);
                vivo.parte = parte.map_or(if pone.is_empty() { 1.0 } else { 0.0 }, |x| x.1);
                if k == entre.start || k.is_multiple_of(PASOS_POR_HORA) {
                    let faltan = vivo.les_falta_palanca(&lleva);
                    lleva.palancas.extend(faltan);
                }
                // Si no salen, se quedan los de antes
                if let Ok(q) = self.decide(vivo, k, &lleva) {
                    let suyo = vivo.dinero(&lleva);
                    let (dinero, abre) = (suyo * veces, vivo.parte > 0.0);
                    for (j, i, filtro) in &suyos {
                        let nombre = &todos[*i].nombre;
                        let toca = q.pesos.get(nombre).map_or(0.0, |p| p.0 * dinero);
                        let orden = vivo.minima(nombre, suyo);
                        quiere[*i] = meta(*filtro, tiene[*i], toca, precios[*i], abre, orden);
                        // Lo que corre prisa se cruza: al que compra, o al que vende
                        let sobra = tiene[*i] - quiere[*i];
                        let precio = self.paso(k)[*j].libro[usize::from(sobra < 0.0)];
                        if q.ya.contains(nombre) && sobra != 0.0 && precio.is_finite() {
                            dio[*i] += sobra * precio - (sobra * precio).abs() * CRUZAR;
                            llenas += 1;
                            tiene[*i] = quiere[*i];
                            apunta(&mut lleva, nombre, tiene[*i]);
                        }
                    }
                }
            }
            for (i, extra, precio, lote) in en_viaje.drain(..) {
                dio[i] -= extra * precio;
                tiene[i] += extra;
                let nombre = &todos[i].nombre;
                if tiene[i].abs() > 0.5 * lote {
                    lleva.posiciones.insert(nombre.clone(), tiene[i]);
                } else {
                    tiene[i] = 0.0;
                    lleva.posiciones.remove(nombre);
                }
            }
            for (j, i, filtro) in &suyos {
                let (p, previa) = (&self.paso(k)[*j], ordenes[*i].take());
                ordenes[*i] = Orden::pide(quiere[*i], tiene[*i], p, *filtro, colas[*i], previa);
            }
        }
        for (j, i, _) in suyos.iter().filter(|(_, i, _)| tiene[*i] != 0.0) {
            // Se cruza: vende a quien compra
            let q = tiene[*i];
            let libro = self.paso(fin)[*j].libro[usize::from(q < 0.0)];
            let precio = Some(libro).filter(|p| p.is_finite()).unwrap_or(precios[*i]);
            dio[*i] += q * precio - (q * precio).abs() * CRUZAR;
        }
        let hay = cuenta + dio.iter().sum::<f64>();
        trozos[BLOQUE - 1] = hay / antes - 1.0;
        Camino {
            trozos,
            gana: hay / cuenta - 1.0,
            pagos: con_pagos.then(|| neto / cuenta),
            llenas,
            de_cada_uno: (todos.iter().zip(dio))
                .filter(|(_, x)| *x != 0.0)
                .map(|(c, x)| (c.nombre.clone(), x))
                .collect(),
        }
    }

    /// Lo de cada uno de los que cuentan en un paso.
    fn paso(&self, k: usize) -> &[Paso] {
        &self.pasos[k * self.cuentan.len()..][..self.cuentan.len()]
    }
}

fn apunta(lleva: &mut Cuenta, nombre: &str, tiene: f64) {
    if tiene == 0.0 {
        lleva.posiciones.remove(nombre);
    } else {
        lleva.posiciones.insert(nombre.to_owned(), tiene);
    }
}

/// Lo mismo con cada uno, repartido entre los procesadores.
fn a_la_vez<A: Copy + Sync, B: Send>(cosas: &[A], haz: impl Fn(A) -> B + Sync) -> Vec<B> {
    let hilos = std::thread::available_parallelism().map_or(1, usize::from);
    let juntas = cosas.len().div_ceil(hilos).max(1);
    std::thread::scope(|s| {
        let haz = &haz;
        let trabajan: Vec<_> = (cosas.chunks(juntas))
            .map(|suyas| s.spawn(move || suyas.iter().map(|x| haz(*x)).collect::<Vec<_>>()))
            .collect();
        (trabajan.into_iter())
            .flat_map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

#[cfg(test)]
mod pruebas {
    use super::super::cerrada::calcular;
    use super::super::cerrada::pruebas::{feria, info, precio, TODOS};
    use super::*;
    use std::sync::atomic::Ordering;

    /// Sábado 19 de diciembre de 2026, 01:00 UTC: acaba de cerrar.
    const CIERRA: u64 = 1_797_642_000_000;

    #[test]
    fn el_viaje_no_inventa_una_apertura_menor_al_minimo() {
        let f = Filtro::new(0.01, 1., 5.);
        let mut o = Orden {
            lado: 0,
            precio: 1.,
            falta: 6.,
            delante: 0.,
            le_toca: 0.,
        };
        let mut p = Paso::nuevo(1., [1., 1.01], [1., 1.01]);
        p.mas_alla[0] = 6.;
        let [vista, extra] = o.llena(&p, 1., false);
        assert_eq!([vista, extra], [0., 6.]);
        // Se quieren 8 y entraron 6 en viaje: las 2 que faltan no llegan al mínimo de 5 y no salen
        let pide = |quiere, tiene, previa: Option<&Orden>| {
            Orden::pide(quiere, tiene, &p, f, 0., previa.cloned()).map(|o| (o.lado, o.falta))
        };
        assert_eq!(pide(8., extra, Some(&o)), None);
        assert_eq!(pide(11., extra, None), Some((0, 5.)));
        // Si ya esperaba en el libro y no cambia, sigue; y para soltar no hay mínimo de dólares
        let resto = Orden {
            falta: 2.,
            ..o.clone()
        };
        assert_eq!(pide(8., extra, Some(&resto)), Some((0, 2.)));
        assert_eq!(pide(0., 2., None), Some((1, 2.)));
        assert_eq!(pide(-1., 2., None), None);
    }

    #[test]
    fn los_cambios_no_se_adelantan() {
        assert_eq!(primer_paso(15_000, 0), 1);
        assert_eq!(primer_paso(15_001, 0), 2);
    }

    #[test]
    fn ni_el_salto_ni_la_cantidad_vienen_del_futuro() {
        let mut c = Contrato {
            nombre: "UNO".into(),
            filtro: None,
            vuelve_antes: None,
            velas: [vec![10.0; HORAS], vec![1e6; HORAS]],
            decimales: 1.0,
            tratos: vec![[1, 10, (-1f32).to_bits()], [30_500, 8, (-100f32).to_bits()]],
        };
        let p = c.pasos(0.0).nth(1).unwrap();
        c.tratos.push([60_000, 9, 1f32.to_bits()]);
        assert_eq!(p.libro, c.pasos(0.0).nth(1).unwrap().libro);
        assert_eq!((p.visible[1][0], p.mas_alla[0]), (0.0, 100.0));
    }

    #[test]
    fn dos_tratos_no_compran_un_lote_por_redondeo() {
        let mut p = Paso::nuevo(10.0, [10.0, 11.0], [10.0, 11.0]);
        for dolares in [50.0_f32, f32::from_bits(50f32.to_bits() - 1)] {
            p.pasa_por(
                &Trato {
                    ms: 1,
                    precio: 9.0,
                    dolares,
                    vende: true,
                },
                1.0,
            );
        }
        let mut o = Orden {
            lado: 0,
            precio: 50.0,
            falta: 2.0,
            delante: 0.0,
            le_toca: 0.0,
        };
        // Falta un pelo para el segundo lote
        assert_eq!(o.espera([p.justo, p.mas_alla], 1.0), 1.0);
    }

    #[test]
    fn lo_del_segundo_de_viaje_se_sabe_despues() {
        let orden = |lado| Orden {
            lado,
            precio: 10.0,
            falta: 5.0,
            delante: 30.0,
            le_toca: 0.0,
        };
        // A 10 dólares y con 30 delante: 50 al mismo precio son dos, y los 30 que lo pasan después, los otros tres
        let mut p = Paso::nuevo(10.0, [10.0; 2], [10.0; 2]);
        (p.visible, p.justo, p.mas_alla) = ([[50.0; 2], [0.0; 2]], [50.0; 2], [30.0; 2]);
        for (lado, acaba, espera) in [
            (0, false, [2.0, 3.0]),
            (1, false, [-2.0, -3.0]),
            (0, true, [5.0, 0.0]),
        ] {
            let mut o = orden(lado);
            assert_eq!((o.llena(&p, 1.0, acaba), o.falta), (espera, 0.0));
        }
    }

    /// Un cierre con los contratos de mentira de `cerrada`. Se negocian un milisegundo antes de cada decisión: uno compra y el
    /// siguiente vende. Antes, dos veces seguidas con el salto de precio más pequeño.
    fn inventa(horas: u64, vale: impl Fn(usize, u64) -> f64) -> Vec<u8> {
        let mut b = b"TRATOS1\0".to_vec();
        b.extend(CIERRA.to_le_bytes());
        b.extend(
            [horas as u32, TODOS as u32]
                .map(u32::to_le_bytes)
                .as_flattened(),
        );
        for i in 0..TODOS {
            let mut nombre = format!("C{i:02}USDT").into_bytes();
            nombre.resize(32, 0);
            b.extend(nombre);
            for h in (0..DE_ANTES as u64).rev() {
                b.extend(vale(i, CIERRA - h * HORA_MS).to_le_bytes());
            }
            b.extend([1e6f64.to_le_bytes(); DE_ANTES].as_flattened());
            let pasos = (horas as u32 + 1) * PASOS_POR_HORA as u32;
            b.extend([5, pasos + 2].map(u32::to_le_bytes).as_flattened());
            let primero = (vale(i, CIERRA) * 1e5).round() as u32;
            for (ms, a_cuanto) in [(1, primero), (2, primero + 1)] {
                b.extend(
                    [ms, a_cuanto, 1f32.to_bits()]
                        .map(u32::to_le_bytes)
                        .as_flattened(),
                );
            }
            for k in 1..=pasos {
                let ms = k * CADA_MS as u32;
                let a_cuanto = (vale(i, CIERRA + u64::from(ms)) * 1e5).round() as u32;
                let dolares = if k % 2 == 0 { 5e4f32 } else { -5e4 };
                let trato = [ms - 1, a_cuanto, dolares.to_bits()];
                b.extend(trato.map(u32::to_le_bytes).as_flattened());
            }
        }
        b
    }

    fn lee(b: &[u8]) -> Resultado<Cierre> {
        Cierre::lee(b, &info())
    }

    /// Un archivo de lo aprendido que dice `signo` por lo que se ha apartado cada uno, a saltos.
    fn aprendido(signo: f32) -> Arc<Aprendido> {
        let mut b = b"BOLSA1\0\0".to_vec();
        b.extend(12u32.to_le_bytes());
        b.extend((CIERRA + 100 * HORA_MS).to_le_bytes());
        b.extend(0f64.to_le_bytes());
        let cortes = [-2.0f32, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 2.0];
        b.extend((cortes.len() as u32).to_le_bytes());
        for corte in cortes {
            b.extend(3u32.to_le_bytes());
            for (medida, valor, hijos) in [
                (11, 0.0, [1, 2]),
                (255, -signo, [0, 0]),
                (255, signo, [0, 0]),
            ] {
                b.extend([medida, 0, 0, 0]);
                b.extend([corte, valor].map(f32::to_le_bytes).as_flattened());
                b.extend(hijos.map(u16::to_le_bytes).as_flattened());
            }
        }
        Arc::new(Aprendido::lee(&b).unwrap())
    }

    /// El caso que debe fallar: que caiga antes de tiempo, a saltos o más de la cuenta.
    #[test]
    fn el_golpe_cae_cada_vez_mas_deprisa() {
        let minuto = |m: f64| (m * 60_000.0) as u64;
        let caido = |m: f64| golpe(minuto(m), 1.0).ln() / 0.9f64.ln();
        let acaba = 22.0 * 60.0;
        for (antes, va) in [
            (1e3, 0.0),
            (480.0, 0.0),
            (90.0, 0.29),
            (10.0, 0.57),
            (0.5, 0.865),
        ] {
            assert!((caido(acaba - antes) - va).abs() < 1e-9, "{antes}");
        }
        assert_eq!([0.0, 1.0, 1e3].map(|m| caido(acaba + m)), [1.0; 3]);
        // A quien se mueve al revés que todos, le sube
        assert!(golpe(minuto(acaba), -0.5) > 1.05);
        let va: Vec<_> = (0..=480).map(|m| caido(840.0 + f64::from(m))).collect();
        assert!(va.is_sorted());
    }

    /// El caso que debe fallar: el golpe llega con la cartera inclinada, y el repaso no suelta lo que el programa sí soltaría.
    #[test]
    fn en_el_golpe_se_suelta_y_las_cuentas_casan() {
        let cierre = lee(&inventa(48, precio)).unwrap();
        let visto = cierre.mira(Some(&aprendido(1.0))).unwrap();
        let golpe = visto.con_golpe().unwrap();
        let ajustes = Ajustes {
            veces: 7.0,
            en_uno: Some(0.56),
            suelta: Some(SUELTA),
            ..Default::default()
        };
        // Comprado de diez, dos veces la cuenta entre todos
        let k = 22 * PASOS_POR_HORA;
        let mut lleva = cierre.cuenta.clone();
        lleva.patrimonio = 5e3;
        for (i, p) in visto.cuentan.iter().zip(visto.paso(k)).take(10) {
            apunta(&mut lleva, &cierre.contratos[*i].nombre, 1e3 / p.ultimo);
        }
        let ya = |v: &Visto| {
            let mut vivos = v.vivos(&v.fotos, &ajustes);
            v.decide(&mut vivos[22], k, &lleva).unwrap().ya.len()
        };
        assert!(ya(&visto) == 0 && ya(&golpe) > 0);
        let corrida = |suelta| Corrida {
            cuenta: 5e3,
            veces: 7.0,
            cada_uno: Some([0.56, 0.09]),
            suelta,
            juntos: None,
            entre_todos: None,
            cierra: Vec::new(),
            pone: Vec::new(),
            desde: CIERRA,
            hasta: CIERRA + 48 * HORA_MS,
            contratos: cierre.nombres().map(String::from).collect(),
        };
        let da = |suelta| golpe.como_el_programa(&corrida(suelta)).unwrap();
        let (sin, con) = (da(None), da(Some(SUELTA)));
        assert_ne!(sin.gana, con.gana);
        for c in [&sin, &con] {
            let suma: f64 = c.de_cada_uno.values().sum();
            assert!((suma / 5e3 - c.gana).abs() < 1e-9, "{c:?}");
        }
    }

    #[test]
    fn la_palanca_de_cada_uno_es_la_que_deja_binance() {
        let mut cierre = lee(&inventa(48, precio)).unwrap();
        let tramos = serde_json::json!([
            {"symbol": "C05USDT", "brackets": [
                {"notionalFloor": 0, "notionalCap": 100, "initialLeverage": 50, "maintMarginRatio": 0.01, "cum": 0},
                {"notionalFloor": 100, "notionalCap": 5000, "initialLeverage": 11, "maintMarginRatio": 0.04, "cum": 3}]},
            {"symbol": "C06USDT", "brackets": [
                {"notionalFloor": 0, "notionalCap": 5000, "initialLeverage": 7, "maintMarginRatio": 0.05, "cum": 0}]},
            {"symbol": "OTRO", "brackets": [
                {"notionalFloor": 0, "notionalCap": 5000, "initialLeverage": 7, "maintMarginRatio": 0.05, "cum": 0}]},
        ]);
        cierre.con_tramos(&tramos.to_string(), 20).unwrap();
        let palanca = |s: &str, n: f64| cierre.cuenta.palanca(s, n);
        assert_eq!([90.0, 900.0].map(|n| palanca("C05USDT", n)), [20.0, 11.0]);
        assert_eq!(palanca("C06USDT", 90.0), 7.0);
        // Del que no se dice nada, lo que se suponía
        assert_eq!(palanca("C07USDT", 90.0), f64::from(PALANCA.0));
        assert!(cierre.con_tramos("[{]", 20).is_err());
    }

    /// El caso que debe fallar: que el repaso mire otros precios, otra hora o más rato que el programa en marcha.
    #[tokio::test]
    async fn decide_lo_mismo_que_el_programa() {
        let cierre = lee(&inventa(48, precio)).unwrap();
        for (sabe, cada_uno, regla) in [
            (None, None, None),
            (Some(aprendido(1.0)), None, None),
            (Some(aprendido(1.0)), Some([0.4, 0.06]), None),
            (Some(aprendido(1.0)), Some([0.4, 0.06]), Some([12.0, 0.0])),
            (Some(aprendido(1.0)), Some([0.4, 0.06]), Some([12.0, 0.9])),
        ] {
            let regla = regla.map(|[aversion, garantia]| Cierra::de_todos(aversion, garantia));
            let visto = cierre.mira(sabe.as_ref()).unwrap();
            // Al tres, que en Testnet vale otra cosa, el programa no lo opera
            let fotos = cierre.fotos(&visto.velas, |s| s != "C03USDT").unwrap();
            let ajustes = Ajustes {
                veces: 7.0,
                en_uno: cada_uno.map(|[en_uno, _]| en_uno),
                pierde: cada_uno.map_or(QUITA, |[_, pierde]| pierde),
                suelta: regla.map(|_| SUELTA),
                ..Default::default()
            };
            let mut vivos = visto.vivos(&fotos, &ajustes);
            for v in &mut vivos {
                v.cierra = regla.unwrap_or_default();
            }
            let archivo = serde_json::json!({"reglas": [{}], "cierres": Vec::from_iter(regla)});
            let repartidor = Repartidor::lee(archivo.to_string().as_bytes()).map(Arc::new);
            let ajustes = Ajustes {
                sabe,
                repartidor,
                ..ajustes
            };
            let (b, reglas) = (feria(None), catalogo(&info()).unwrap());
            let mut memoria = Memoria::default();
            let lleva = Cuenta {
                patrimonio: 5e3,
                posiciones: [("C05USDT", 1.5), ("C07USDT", -2.0)]
                    .map(|(s, q)| (s.to_owned(), q))
                    .into(),
                ..cierre.cuenta.clone()
            };
            let (mut distintos, mut vivo) = (BTreeSet::new(), None);
            for k in 1..6 * PASOS_POR_HORA {
                let ahora = CIERRA + k as u64 * CADA_MS;
                b.ahora.store(ahora, Ordering::Relaxed);
                let suyos = if k == 1 || k % PASOS_POR_HORA == 0 {
                    let ultima = corte_cada(HORA_MS, ahora);
                    let o = calcular(&b, &reglas, ultima, &ajustes, &lleva, &mut memoria)
                        .await
                        .unwrap();
                    vivo = o.vivo;
                    o.pesos
                } else {
                    let mirada = Mirada::pide(&b, false).await.unwrap();
                    let vivo = vivo.as_ref().unwrap();
                    vivo.pesos(&mirada, ahora, &lleva, &reglas, &mut memoria)
                        .unwrap()
                        .pesos
                };
                let hora = &mut vivos[k / PASOS_POR_HORA];
                let nuestros = visto.decide(hora, k, &lleva).unwrap().pesos;
                assert!(suyos.keys().eq(nuestros.keys()) && suyos.len() > 10);
                for ((s, suyo), nuestro) in suyos.iter().zip(nuestros.values()) {
                    // En el archivo los precios llevan cinco decimales
                    let casi = (suyo.0 - nuestro.0).abs() < 1e-6;
                    assert!(
                        casi && (suyo.1 / nuestro.1 - 1.0).abs() < 1e-7,
                        "{s} en el paso {k}: {suyo:?} y {nuestro:?}"
                    );
                    if nuestro.0 != 0.0 {
                        distintos.insert(s.clone());
                    }
                }
            }
            assert!(distintos.len() > 5, "{distintos:?}");
        }
    }

    /// El caso que debe fallar: que en una decisión se cuele algo que pasó después.
    #[test]
    fn no_mira_lo_que_viene() {
        let corte = 10 * PASOS_POR_HORA;
        let luego = |i: usize, t: u64| {
            let salta = if t > CIERRA + corte as u64 * CADA_MS {
                1.0 + 0.001 * i as f64
            } else {
                1.0
            };
            precio(i, t) * salta
        };
        let (uno, otro) = (
            lee(&inventa(48, precio)).unwrap(),
            lee(&inventa(48, luego)).unwrap(),
        );
        let (uno, otro) = (uno.mira(None).unwrap(), otro.mira(None).unwrap());
        assert_eq!(uno.dicen[..=corte], otro.dicen[..=corte]);
        assert!(uno.dicen[corte + 1] != otro.dicen[corte + 1]);
        let ve = |v: &Visto, k: usize| -> Vec<_> {
            (v.paso(k).iter().map(|p| (p.ultimo, p.libro, p.rechaza))).collect()
        };
        // Al cerrar aún no se ha negociado nada, y no hay libro
        assert!((1..=corte).all(|k| ve(&uno, k) == ve(&otro, k)));
    }

    /// El caso que debe fallar: que la orden sepa a cuánto estará el libro cuando llegue. Lo vio el revisor de GitHub.
    #[test]
    fn la_orden_sale_al_precio_que_se_veia_al_decidir() {
        let trato = |ms: u32, precio: u32, dolares: f32| [ms, precio, dolares.to_bits()];
        let c = |viaje: &[[u32; 3]]| Contrato {
            nombre: "UNO".into(),
            filtro: None,
            vuelve_antes: None,
            velas: [vec![100.0; HORAS], vec![1e6; HORAS]],
            decimales: 1.0,
            tratos: [&[trato(1, 100, -1.0), trato(2, 101, 1.0)], viaje].concat(),
        };
        let ve = |viaje: &[[u32; 3]]| -> Vec<_> {
            (c(viaje).pasos(0.0).skip(1).take(2))
                .map(|p| (p.libro, p.rechaza))
                .collect()
        };
        // Sin nada por el camino, lo de siempre
        let vale = [false; 2];
        assert_eq!(ve(&[]), [([100.0, 101.0], vale); 2]);
        // Baja mientras viaja: la compra a 100 ya cruzaría a quien vende a 98, y la venta espera arriba, a 101. Si hay que
        // salir vendiendo, a quien compra: a 97, y no a 100 ni a lo último que se negoció
        let baja = ve(&[trato(15_400, 97, -1.0), trato(15_500, 98, 1.0)]);
        assert_eq!(baja[0], ([97.0, 101.0], [true, false]));
        assert_eq!(baja[1], ([97.0, 98.0], vale));
        // Sube: la compra se queda atrás, a 100, y es la venta la que ya no vale
        let sube = ve(&[trato(15_400, 104, 1.0), trato(15_500, 103, -1.0)]);
        assert_eq!(sube[0], ([100.0, 104.0], [false, true]));
        assert_eq!(sube[1], ([103.0, 104.0], vale));
    }

    /// El caso que debe fallar: que se llene antes de que le llegue el turno, o que haya que pasarla de largo para llenarla.
    #[test]
    fn una_orden_espera_su_turno_en_la_cola() {
        let trato = |ms: u32, precio: u32, dolares: f32| [ms, precio, dolares.to_bits()];
        // De lo que se movió sólo cuenta la última semana: antes de lo que trae el archivo no se sabe nada
        let mut dinero = vec![1e6; HORAS];
        dinero[..HORAS - 168].fill(9e6);
        dinero[..HORAS - DE_ANTES].fill(f64::NAN);
        let c = Contrato {
            nombre: "UNO".into(),
            filtro: None,
            vuelve_antes: None,
            velas: [vec![100.0; HORAS], dinero],
            decimales: 100.0,
            // Lo que se ve al decidir. Antes de que llegue la orden; al mismo precio; uno que compra arriba, que no va con ella; al
            // mismo precio, cuando ya se decide otra vez; dos por debajo; y uno que compra ahí abajo
            tratos: vec![
                trato(14_000, 10_000, -1.0),
                trato(15_500, 10_000, -9e9),
                trato(20_000, 10_000, -2_000.0),
                trato(21_000, 10_001, 5e6),
                trato(30_500, 10_000, -500.0),
                trato(40_000, 9_999, -1_000.0),
                trato(45_500, 9_999, -40.0),
                trato(70_000, 9_999, 300.0),
            ],
        };
        // Un millón a la hora: suele haber unos dos mil doscientos dólares
        assert!((c.cola() - 2_260.0).abs() < 1.0, "{}", c.cola());
        let pasos: Vec<_> = c.pasos(0.0).skip(1).take(4).collect();
        assert_eq!((pasos[0].ultimo, pasos[0].libro), (100.0, [100.0, 100.01]));
        assert_eq!(pasos[0].justo, [2_500.0, 5e6]);
        assert_eq!(pasos[0].mas_alla, [0.0, 0.0]);
        // Las siguientes ya se deciden con otro precio: aquí se mira sólo lo que le pasa a la que está a cien
        let de = |justo, mas_alla| [[justo, 0.0], [mas_alla, 0.0]];
        let f = Filtro::new(0.01, 0.01, 5.0);
        let nueva = |quiere| Orden::pide(quiere, 0.0, &pasos[0], f, 2_260.0, None).unwrap();
        // Primero los de delante, y lo que sobra, en lotes de una centésima
        let mut compra = nueva(10.0);
        assert_eq!(compra.espera(de(2_000.0, 0.0), 0.01), 0.0);
        assert_eq!(compra.delante, 260.0);
        assert!((compra.espera(de(500.5, 0.0), 0.01) - 2.4).abs() < 1e-9);
        assert!((compra.falta - 7.6).abs() < 1e-9 && (compra.le_toca - 0.5).abs() < 1e-9);
        assert!((compra.espera(de(0.5, 0.0), 0.01) - 0.01).abs() < 1e-9);
        // Al que la pasa de largo le salía mejor ella: le toca entera, y la cola ya no está
        let mut compra = nueva(30.0);
        assert!((compra.espera(de(1_000.0, 1_040.0), 0.01) - 10.4).abs() < 1e-9);
        assert_eq!(compra.delante, 0.0);
        assert!((compra.espera(de(5_000.0, 0.0), 0.01) - 19.6).abs() < 1e-9);
        // El que vende no tiene nada que ver con lo que se vende
        let mut venta = nueva(-10.0);
        assert_eq!(venta.espera(de(9e9, 9e9), 0.01), 0.0);
        assert_eq!(
            venta.espera([pasos[0].justo, pasos[0].mas_alla], 0.01),
            -10.0
        );
        // La que está a cien ve pasar de largo a los dos de abajo. Y si alguien compra al precio de la que compra, es que el otro lado
        // ha llegado hasta ella: también le toca
        assert_eq!((pasos[1].libro[0], pasos[2].libro[0]), (100.0, 99.99));
        assert_eq!(
            (pasos[1].justo, pasos[1].mas_alla),
            ([0.0; 2], [1_040.0, 0.0])
        );
        assert_eq!(pasos[3].libro, [99.99, 100.01]);
        assert_eq!(
            (pasos[3].justo, pasos[3].mas_alla),
            ([0.0; 2], [300.0, 0.0])
        );
    }

    /// El caso que debe fallar: que al pedir más, o al volver a pedir, se conserve el sitio.
    #[test]
    fn la_orden_que_pide_mas_vuelve_al_final_de_la_cola() {
        let a_medias = Orden {
            lado: 0,
            precio: 100.0,
            falta: 5.0,
            delante: 40.0,
            le_toca: 0.5,
        };
        let f = Filtro::new(0.01, 0.01, 5.0);
        let pon = |antes: &Orden, lado, precio, falta: f64| {
            let p = Paso::nuevo(precio, [precio, precio + 1.0], [precio, precio + 1.0]);
            let quiere = [falta, -falta][lado];
            let o = Orden::pide(quiere, 0.0, &p, f, 900.0, Some(antes.clone())).unwrap();
            assert_eq!((o.lado, o.falta), (lado, falta));
            (o.delante, o.le_toca)
        };
        assert_eq!(pon(&a_medias, 0, 100.0, 5.0), (40.0, 0.5));
        assert_eq!(pon(&a_medias, 0, 100.0, 3.0), (40.0, 0.5));
        for (lado, precio, falta) in [(0, 100.0, 5.01), (0, 99.0, 5.0), (1, 99.0, 5.0)] {
            assert_eq!(pon(&a_medias, lado, precio, falta), (900.0, 0.0));
        }
        let llena = Orden {
            falta: 0.0,
            ..a_medias
        };
        assert_eq!(pon(&llena, 0, 100.0, 1.0), (900.0, 0.0));
    }

    fn al_final(tratos: &[[u32; 3]]) -> Pago {
        let ms = 49 * HORA_MS;
        let c = Contrato {
            nombre: "UNO".into(),
            filtro: None,
            vuelve_antes: None,
            velas: [vec![100.0; HORAS], vec![1e6; HORAS]],
            decimales: 1.0,
            tratos: [
                &[[1, 101, 1f32.to_bits()], [2, 100, (-1f32).to_bits()]],
                tratos,
            ]
            .concat(),
        };
        let p = c.pasos(0.0).nth(Pago::paso(ms)).unwrap();
        let antes = Pago::antes(&c, p, 0.0, 1.0, ms);
        Pago {
            ms,
            i: 0,
            tipo: 0.0001,
            precio: antes.ultimo,
            lote: 1.0,
            antes,
        }
    }

    #[test]
    fn larga_paga_y_corta_cobra_incluso_al_acabar() {
        let p = al_final(&[]);
        assert!(p.toca(p.ms, p.ms));
        assert!(!p.toca(p.ms, p.ms.saturating_sub(1)));
        assert!((p.importe(14.0, None) + 0.14).abs() < 1e-12);
        assert!((p.importe(-14.0, None) - 0.14).abs() < 1e-12);
    }

    #[test]
    fn un_milisegundo_antes_si_cambia_la_posicion() {
        let fin = (49 * HORA_MS) as u32;
        let venta = Orden {
            lado: 1,
            precio: 101.0,
            falta: 14.0,
            delante: 0.0,
            le_toca: 0.0,
        };
        let cruza = |ms| al_final(&[[ms, 102, 20_000f32.to_bits()]]);
        assert_eq!(
            cruza(fin.saturating_sub(1)).importe(14.0, Some(&venta)),
            0.0
        );
        assert!((cruza(fin).importe(14.0, Some(&venta)) + 0.14).abs() < 1e-12);
        assert_eq!(cruza(fin).importe(0.0, Some(&venta)), 0.0);
        // Aún quedan doce. Se valoran al último precio, 102, y no al de la orden.
        let p = al_final(&[[fin.saturating_sub(1), 102, 202f32.to_bits()]]);
        assert!((p.importe(14.0, Some(&venta)) + 0.1224).abs() < 1e-12);
        assert_eq!(venta.falta, 14.0);
    }

    /// Uno se separa de los demás y vuelve. Con el golpe, hasta que llega es lo mismo.
    #[test]
    fn el_que_se_separa_y_vuelve_da_dinero() {
        let vale = |i: usize, t: u64| {
            let h = (t as f64 - CIERRA as f64) / HORA_MS as f64;
            // De golpe, y en cuatro horas vuelve
            let aparta = match i {
                5 if h > 5.0 => 0.06 * (1.0 - (h - 5.0) / 4.0).max(0.0),
                _ => 0.0,
            };
            // Los demás, casi sólo lo que se mueven todos. Y cada uno va y viene, que si no nadie pasa de largo
            let suyo = 0.01 * (h * 0.9).sin() + 5e-4 * (h * (1.1 + 0.37 * i as f64)).sin();
            let viene = match t / CADA_MS % 10 {
                1 => 1.2e-3,
                k => 3e-4 * (k % 2) as f64,
            };
            100.0 * (1.0 + i as f64) * suyo.exp() * (1.0 - aparta) * (1.0 - viene)
        };
        let cierre = lee(&inventa(48, vale)).unwrap();
        let visto = cierre.mira(None).unwrap();
        let corrida = |contratos: BTreeSet<String>| Corrida {
            cuenta: 5e3,
            veces: 1.0,
            cada_uno: None,
            suelta: None,
            juntos: None,
            entre_todos: None,
            cierra: Vec::new(),
            pone: Vec::new(),
            desde: CIERRA,
            hasta: CIERRA + 48 * HORA_MS,
            contratos,
        };
        let todos: BTreeSet<_> = cierre.nombres().map(String::from).collect();
        let dio = visto.como_el_programa(&corrida(todos.clone())).unwrap();
        let suyo = dio.de_cada_uno["C05USDT"];
        assert!(
            suyo > 0.0 && dio.de_cada_uno.values().all(|x| *x <= suyo),
            "{dio:?}"
        );
        let junto = dio.trozos.iter().fold(1.0, |va, x| va * (1.0 + x)) - 1.0;
        assert!((junto - dio.gana).abs() < 1e-12 && dio.llenas > 10);
        let suma: f64 = dio.de_cada_uno.values().sum();
        assert!((suma / 5e3 - dio.gana).abs() < 1e-12);
        // El que no se opera no pone ni quita
        let sin_el: BTreeSet<_> = todos.iter().filter(|s| *s != "C05USDT").cloned().collect();
        assert!(!visto
            .como_el_programa(&corrida(sin_el))
            .unwrap()
            .de_cada_uno
            .contains_key("C05USDT"));
        // Con la regla de ese dinero, por partes: muchas más órdenes, y otra cosa al acabar
        let regla = Cierra::lee(r#"{"entra":[0,20,20],"sale":[0,20,20]}"#).unwrap();
        let con = |cierra: Vec<(u64, Cierra)>| {
            let corrida = Corrida {
                cierra,
                ..corrida(todos.clone())
            };
            visto.como_el_programa(&corrida).unwrap()
        };
        let partes = con(vec![(CIERRA, regla)]);
        assert!(partes.llenas > 2 * dio.llenas && partes.gana != dio.gana);
        // Cada regla, desde que mandó. El caso que debe fallar: que la última valga para todo el cierre
        let tarde = CIERRA + 30 * HORA_MS + 1;
        let cambia = con(vec![(tarde, regla)]);
        assert!(cambia.trozos[..12] == dio.trozos[..12] && cambia.trozos[12] != dio.trozos[12]);
        let vuelve = con(vec![(CIERRA - HORA_MS, regla), (tarde, Cierra::default())]);
        assert!(
            vuelve.trozos[..12] == partes.trozos[..12] && vuelve.trozos[12] != partes.trozos[12]
        );
        // Con sitio para tres se llena menos, y con sitio para todos es lo mismo
        let en = |n| {
            let corrida = Corrida {
                juntos: Some(n),
                ..corrida(todos.clone())
            };
            visto.como_el_programa(&corrida).unwrap()
        };
        assert!(en(3).llenas < dio.llenas && en(3).llenas >= 3);
        assert_eq!(en(todos.len()), dio);
        // La que llega cuando ya abrió no cambia nada
        assert_eq!(con(vec![(CIERRA + 49 * HORA_MS, regla)]), dio);
        let despues = (CIERRA + 49 * HORA_MS, Cierra::default());
        assert_eq!(con(vec![(CIERRA, regla), despues]), partes);
        // Con la parte de la cuenta que ponía en cada momento. El caso que debe fallar: que se abra algo con cero
        let pone = |cuenta: f64, pone: &[(u64, f64)]| {
            let corrida = Corrida {
                cuenta,
                pone: pone.to_vec(),
                ..corrida(todos.clone())
            };
            visto.como_el_programa(&corrida).unwrap()
        };
        assert_eq!(pone(5e3, &[(CIERRA, 1.0)]), dio);
        for nada in [[(CIERRA, 0.0)], [(tarde, 0.0)]] {
            let nada = pone(5e3, &nada);
            assert_eq!((nada.gana, nada.llenas), (0.0, 0));
        }
        // Justo antes de que se separe el cinco: ya no se compra
        let suelta = pone(5e3, &[(CIERRA, 1.0), (CIERRA + 5 * HORA_MS, 0.0)]);
        assert_eq!(suelta.trozos[..2], dio.trozos[..2]);
        assert!(
            suelta.llenas < dio.llenas,
            "{} {}",
            suelta.llenas,
            dio.llenas
        );
        let cinco = suelta.de_cada_uno.get("C05USDT").copied();
        assert!(cinco.unwrap_or_default() < 0.5 * suyo, "{cinco:?} {suyo}");
        // Con la mitad del doble, los mismos dólares o casi: lo que se gana también se parte
        let media = pone(1e4, &[(CIERRA, 0.5)]).de_cada_uno["C05USDT"];
        assert!((media / suyo - 1.0).abs() < 0.05, "{media} {suyo}");

        let maneras = [
            [5e3, 7.0, 0.09, 0.0, 0.0],
            [5e3, 3.5, 0.0225, 0.0, 0.0],
            [5e3, 14.0, 0.18, 12.0, 0.0],
            [5e3, 14.0, 0.18, 12.0, 0.9],
        ];
        let (sin, con) = (visto.caminos(&maneras), visto.con_golpe().unwrap());
        let golpe = con.caminos(&maneras);
        // Cuarenta y nueve horas en veinte trozos: los cinco primeros acaban antes de las catorce
        for (a, b) in sin.iter().zip(&golpe) {
            assert_eq!(a.trozos[..5], b.trozos[..5]);
            assert_ne!(a.trozos[5..], b.trozos[5..]);
        }
        let cae: Vec<_> = (con.paso(30 * PASOS_POR_HORA).iter())
            .zip(visto.paso(30 * PASOS_POR_HORA))
            .map(|(a, b)| a.ultimo / b.ultimo)
            .collect();
        let media = cae.iter().sum::<f64>() / cae.len() as f64;
        assert!((0.88..0.92).contains(&media), "{cae:?}");
        assert_eq!(
            con.dicen[..14 * PASOS_POR_HORA],
            visto.dicen[..14 * PASOS_POR_HORA]
        );
        assert_ne!(
            con.dicen[21 * PASOS_POR_HORA],
            visto.dicen[21 * PASOS_POR_HORA]
        );
        assert_eq!(dio.pagos, None);
        let mut otro = lee(&inventa(48, vale)).unwrap();
        let mut tipos: Mapa<Vec<UnPago>> = otro
            .nombres()
            .map(|s| {
                (
                    s.to_owned(),
                    (1..=6).map(|h| (h * 8 * HORA_MS, 0.0, None)).collect(),
                )
            })
            .collect();
        let carga = |c: &mut Cierre, t: &Mapa<Vec<UnPago>>| {
            c.lee_pagos(serde_json::to_vec(t).unwrap().as_slice())
        };
        tipos
            .get_mut("C05USDT")
            .unwrap()
            .insert(0, (8 * HORA_MS, 0.01, None));
        assert!(carga(&mut otro, &tipos).is_err());
        // El cinco está comprado cuando se separa. Sólo él paga en esa hora.
        tipos.insert(
            "C05USDT".into(),
            (6..=49)
                .step_by(8)
                .map(|h| (h * HORA_MS, if h == 6 { 0.0001 } else { 0.0 }, None))
                .collect(),
        );
        carga(&mut otro, &tipos).unwrap();
        let v = otro.mira(None).unwrap();
        let base = v.caminos_con(&maneras, false);
        assert_eq!(base, sin);
        for (a, b) in base.iter().zip(&sin) {
            assert_eq!(a.gana.to_bits(), b.gana.to_bits());
            assert_eq!(a.trozos.map(f64::to_bits), b.trozos.map(f64::to_bits));
        }
        let pagado = v.como_el_programa(&corrida(todos.clone())).unwrap();
        assert!(pagado.pagos.unwrap() < 0.0 && pagado.gana != dio.gana);
        let normales = v.caminos(&maneras);
        let golpe = v.con_golpe().unwrap().caminos(&maneras);
        assert!(normales[0].pagos.unwrap() < 0.0);
        assert_eq!(normales[0].pagos, golpe[0].pagos);
        // El caso que debe fallar: con la marca de Binance a la mitad del último trato, se paga como si fuera la misma
        let con_marca = |c: &mut Cierre, tipos: &Mapa<Vec<UnPago>>, marca: f64| {
            let mut tipos = tipos.clone();
            tipos.get_mut("C05USDT").unwrap()[0].2 = Some(marca);
            carga(c, &tipos).map(|()| {
                let v = c.mira(None).unwrap();
                let dio = v.como_el_programa(&corrida(todos.clone())).unwrap();
                dio.pagos.unwrap()
            })
        };
        let entera = con_marca(&mut otro, &tipos, 80.0).unwrap();
        let media = con_marca(&mut otro, &tipos, 40.0).unwrap();
        assert!(
            (entera / media - 2.0).abs() < 1e-9 && entera < 0.0,
            "{entera} {media}"
        );
        assert!(con_marca(&mut otro, &tipos, 0.0).is_err());
    }

    #[test]
    fn se_nota_si_lo_aprendido_dice_otra_cosa() {
        let cierre = lee(&inventa(48, precio)).unwrap();
        let visto = cierre.mira(Some(&aprendido(1.0))).unwrap();
        let se_parece = |signo| visto.se_parece(&aprendido(signo)).unwrap();
        assert!((se_parece(1.0) - 1.0).abs() < 1e-9 && (se_parece(-1.0) + 1.0).abs() < 1e-9);
        // El que no dice nada no se parece a nada
        assert!(se_parece(0.0).is_nan());
    }

    #[test]
    fn pagos_de_ocho_a_cuatro_horas() {
        let mut c = lee(&inventa(48, precio)).unwrap();
        let mut pagos: Mapa<Vec<UnPago>> = c
            .nombres()
            .map(|s| {
                let horas = [8, 16, 20, 24, 28, 32, 36, 40, 44, 48];
                (
                    s.to_owned(),
                    horas
                        .into_iter()
                        .map(|h| (h * HORA_MS, 0.0, None))
                        .collect(),
                )
            })
            .collect();
        let carga = |c: &mut Cierre, p: &Mapa<Vec<UnPago>>| {
            c.lee_pagos(serde_json::to_vec(p).unwrap().as_slice())
        };
        assert!(
            carga(&mut c, &pagos).is_ok(),
            "se perdió el tramo de ocho horas"
        );
        pagos.get_mut("C05USDT").unwrap().remove(4);
        assert!(
            carga(&mut c, &pagos).is_err(),
            "se aceptó un hueco tras el cambio"
        );
    }

    #[test]
    fn pagos_horarios_sin_huecos() {
        let mut c = lee(&inventa(48, precio)).unwrap();
        let mut pagos: Mapa<Vec<UnPago>> = c
            .nombres()
            .map(|s| {
                (
                    s.to_owned(),
                    (1..=49).map(|h| (h * HORA_MS, 0.0, None)).collect(),
                )
            })
            .collect();
        assert!(c
            .lee_pagos(serde_json::to_vec(&pagos).unwrap().as_slice())
            .is_ok());
        pagos
            .get_mut("C05USDT")
            .unwrap()
            .retain(|p| p.0 <= 2 * HORA_MS || p.0 >= 10 * HORA_MS);
        assert!(c
            .lee_pagos(serde_json::to_vec(&pagos).unwrap().as_slice())
            .is_err());
    }

    #[test]
    fn un_cierre_roto_no_se_lee() {
        let b = inventa(48, precio);
        assert!(lee(&b).is_ok());
        for n in [0, 7, 20, 24, 60, 5_000, b.len() / 2, b.len() - 1] {
            assert!(lee(&b[..n]).is_err(), "{n}");
        }
        assert!(lee(&[&b[..], &[0]].concat()).is_err());
        let con = |donde: usize, que: &[u8]| {
            let mut b = b.clone();
            b[donde..donde + que.len()].copy_from_slice(que);
            lee(&b).is_err()
        };
        // Otra versión, otra hora, otras horas, y del primer contrato: muchos decimales, sin orden, sin precio y sin dólares
        let tratos = 24 + 32 + 16 * DE_ANTES;
        assert!(con(7, b"1") && con(8, &(CIERRA + HORA_MS).to_le_bytes()));
        assert!(con(16, &47u32.to_le_bytes()) && con(tratos, &12u32.to_le_bytes()));
        assert!(con(tratos + 8, &99_999u32.to_le_bytes()) && con(tratos + 12, &[0; 4]));
        assert!(con(tratos + 16, &f32::NAN.to_le_bytes()));
        // Con otro catálogo se lee, y no se opera nada
        let mut otro = info();
        for v in otro["symbols"].as_array_mut().unwrap() {
            v["symbol"] = format!("X{}", v["symbol"].as_str().unwrap()).into();
        }
        let cierre = Cierre::lee(&b[..], &otro).unwrap();
        assert!(cierre.contratos.iter().all(|c| c.filtro.is_none()));
        assert!(cierre
            .mira(None)
            .unwrap()
            .caminos(&[[5e3, 7.0, 0.09, 0.0, 0.0]])[0]
            .de_cada_uno
            .is_empty());
    }
}
