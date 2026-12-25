//! Cartera de los seis modelos: cada cuatro horas ordena las cien monedas con más dinero y compra las que
//! deben subir más que las demás y vende las otras, por la misma cantidad.
//!
//! Tres plazos (12, 24 y 72 horas) por dos clases de modelo (lineal y árboles) sobre [`MEDIDAS`] medidas de
//! velas de una hora. Reglas selladas antes de mirar: PREREGISTRO_TODAS.md; examen en datos que no vio:
//! RESULTADO_RESERVA_SEIS.md (Consejo, 24 dic 2026). Los pesos los escribe scripts/seis_exporta.py cada
//! trimestre. Un archivo SEIS2 trae además la tercera clase, las redes de [`crate::seis_red`]: entonces son
//! nueve modelos, todos con el mismo peso (PREREGISTRO_REDES.md).
//!
//! Sin memoria: la forma sale entera de las últimas [`HORAS`] velas cerradas, así que un reinicio no la
//! cambia. Sólo calcula cuánto debe haber de cada moneda; no manda órdenes.

use crate::cartera_mas::{self as mas, Mas};
use crate::plazas::{self, Plaza, Vela};
use crate::seis_red::Redes;

/// Velas de una hora que pide [`Seis::objetivo`]: dos peticiones de 1500 a Binance.
pub const HORAS: usize = 3000;
/// Horas entre decisiones.
pub const PASO: usize = 4;
/// Las que miran otras plazas, ordenadas entre las cien como las propias: Upbit cara, su cambio y su atención, y
/// Coinbase cara y su atención.
pub const DE_FUERA: usize = 5;
/// Las que no salen de una vela de la propia moneda en Binance: las de la app, las de otras plazas y las nuevas.
const AJENAS: usize = mas::DE_LA_APP + DE_FUERA + mas::NUEVAS;
pub const MEDIDAS: usize = PROPIAS + DEL_MERCADO.len() + AJENAS;
/// Dónde empiezan las de otras plazas. Antes van las cinco de la app y detrás, las nuevas.
pub const POR_FUERA: usize = MEDIDAS - mas::NUEVAS - DE_FUERA;
/// Los modelos de antes de la idea 32 miran las propias, las del mercado y las de otras plazas. Se siguen leyendo.
const DE_ANTES: usize = MEDIDAS - AJENAS + DE_FUERA;
/// Parte de las elegidas que tiene que traer dato reciente de lo nuevo para que decida un modelo que lo mira: contado,
/// interés abierto, minutos y dormidas. Al contado no cotizan todas.
const BASTAN: [f64; 4] = [0.4, 0.8, 0.8, 0.8];
/// Upbit y Coinbase.
pub const PLAZAS: usize = 2;
/// Velas de cuatro horas que hacen falta de cada plaza: lo que mira una decisión y las de los tres últimos días.
pub const VELAS: usize = plazas::VELAS + 72 / PASO - 1;
/// Parte del peso medio que un cambio debe superar para mover la posición.
pub const BANDA: f64 = 0.25;
// Lo que sigue también lo usa el reentrenador: las medidas con las que se aprende son éstas mismas.
pub const PROPIAS: usize = 36;
/// Medidas cuya media entre monedas también entra, sin ordenar: ret4, ret24, ret168, ret720, volr, vs24,
/// tk24, pr24, fu3 y volr7.
pub const DEL_MERCADO: [usize; 10] = [18, 16, 15, 20, 32, 34, 29, 9, 3, 33];
pub const EDAD: usize = 1440;
pub const MES: usize = 720;
pub const VOLUMEN_DIARIO: f64 = 10e6;
pub const PUESTOS: usize = 100;
const MINIMO: usize = 10;
const VOLATILIDAD_ANUAL: f64 = 0.10;
const TAMANO_MAXIMO: f64 = 3.0;
const TRAMOS: usize = 180;
pub const SALTO: f64 = 0.7;

/// Una moneda en una rejilla horaria común. La última posición es la última vela cerrada; `NaN` donde no
/// hay dato. `prima` y `pago` van en tanto por uno; `pago` es `NaN` salvo en las horas de cobro.
#[derive(Clone, Copy, Debug)]
pub struct Serie<'a> {
    pub cierre: &'a [f64],
    pub alto: &'a [f64],
    pub bajo: &'a [f64],
    pub volumen_usdt: &'a [f64],
    pub operaciones: &'a [f64],
    pub compra_usdt: &'a [f64],
    pub prima: &'a [f64],
    pub pago: &'a [f64],
    /// Sus velas en otras plazas, una por decisión y la última la de ahora. Vacío donde no cotiza.
    pub fuera: [&'a [Vela]; PLAZAS],
    pub mas: Mas<'a>,
}

impl Serie<'_> {
    fn entera(&self) -> bool {
        [
            self.cierre,
            self.alto,
            self.bajo,
            self.volumen_usdt,
            self.operaciones,
            self.compra_usdt,
            self.prima,
            self.pago,
        ]
        .iter()
        .all(|x| x.len() == HORAS)
            && self.fuera.iter().all(|x| x.is_empty() || x.len() == VELAS)
    }

    /// Lo que valía y se negociaba aquí en cada decisión, para compararlo con las otras plazas.
    fn aqui(&self) -> Vec<Vela> {
        (0..VELAS)
            .rev()
            .map(|atras| HORAS - 1 - atras * PASO)
            .map(|t| {
                [
                    self.precio(t),
                    junta(self.volumen_usdt[t - 23..=t].iter().copied()).0,
                ]
            })
            .collect()
    }

    /// Un cierre que no es un precio cuenta como hueco.
    fn precio(&self, t: usize) -> f64 {
        let c = self.cierre[t];
        if c > 0.0 && c.is_finite() {
            c
        } else {
            f64::NAN
        }
    }

    /// Lo que cambió el precio en `k` horas, en logaritmo.
    fn cambio(&self, t: usize, k: usize) -> f64 {
        (self.precio(t) / self.precio(t - k)).ln()
    }

    fn paso(&self, t: usize) -> f64 {
        let r = self.cambio(t, 1);
        if r.abs() <= SALTO {
            r
        } else {
            f64::NAN
        }
    }
}

/// Suma, cuántos y suma de cuadrados de lo que hay; `NaN` no cuenta.
fn junta(x: impl Iterator<Item = f64>) -> (f64, usize, f64) {
    x.filter(|v| v.is_finite())
        .fold((0.0, 0, 0.0), |(s, n, q), v| (s + v, n + 1, q + v * v))
}

/// Con menos de `min` datos no hay cifra.
fn si(hay: usize, min: usize, x: f64) -> f64 {
    if hay >= min {
        x
    } else {
        f64::NAN
    }
}

fn media(x: impl Iterator<Item = f64>, k: usize) -> f64 {
    let (s, n, _) = junta(x);
    si(n, (k / 2).max(2), s / n as f64)
}

fn suma(x: impl Iterator<Item = f64>, k: usize) -> f64 {
    let (s, n, _) = junta(x);
    si(n, (k / 2).max(1), s)
}

pub fn desviacion(x: impl Iterator<Item = f64> + Clone, k: usize) -> f64 {
    let (s, n, _) = junta(x.clone());
    let m = s / n as f64;
    let q: f64 = x.filter(|v| v.is_finite()).map(|v| (v - m).powi(2)).sum();
    si(n, (k / 2).max(2), (q / (n as f64 - 1.0)).sqrt())
}

/// (volatilidad por hora de 30 días, dinero medio al día) con la vela `t` cerrada, o `None` si la moneda no
/// puede entrar.
fn entra(s: &Serie, t: usize) -> Option<(f64, f64)> {
    let mes = t + 1 - MES..=t;
    let edad = (0..=t).filter(|k| s.precio(*k).is_finite()).count();
    if !s.precio(t).is_finite() || edad < EDAD {
        return None;
    }
    let dinero = junta(s.volumen_usdt[mes.clone()].iter().copied()).0 / 30.0;
    let v = desviacion(mes.map(|k| s.paso(k)), MES);
    (dinero >= VOLUMEN_DIARIO && v.is_finite()).then_some((v, dinero))
}

/// Las medidas de una moneda, en orden alfabético de su nombre en scripts/seis_exporta.py.
pub fn propias(s: &Serie, t: usize, v30: f64) -> [f64; PROPIAS] {
    let u = |k: usize| t + 1 - k..=t;
    let v = v30 + 1e-9;
    let ret = |k: usize| s.cambio(t, k) / (v30 * (k as f64).sqrt() + 1e-9);
    let rev = |k: usize| {
        // media exponencial de los logaritmos, con los pesos repartidos entre lo que hay
        let baja = 1.0 - 2.0 / (k as f64 + 1.0);
        let (mut arriba, mut abajo, mut hay) = (0.0, 0.0, 0);
        for x in (0..=t).map(|k| s.precio(k)) {
            (arriba, abajo) = (arriba * baja, abajo * baja);
            if x.is_finite() {
                (arriba, abajo, hay) = (arriba + x.ln(), abajo + 1.0, hay + 1);
            }
        }
        (s.cierre[t].ln() - si(hay, k / 2, arriba / abajo)) / (v30 * (k as f64).sqrt() + 1e-9)
    };
    let volr = |k: usize| (desviacion(u(k).map(|i| s.paso(i)), k) / v + 1e-6).ln();
    let ln_dinero = |k: usize| {
        let con = |x: &f64| if *x > 0.0 { x.ln() } else { f64::NAN };
        media(s.volumen_usdt[u(k)].iter().map(con), k)
    };
    let flujo = |k: usize| {
        // compras menos ventas, en dólares, entre todo lo negociado
        let neto = u(k).map(|i| {
            if s.volumen_usdt[i] > 0.0 {
                2.0 * s.compra_usdt[i] - s.volumen_usdt[i]
            } else {
                f64::NAN
            }
        });
        suma(neto, k) / (suma(s.volumen_usdt[u(k)].iter().copied(), k) + 1e-9)
    };
    let tamano = |k: usize| {
        let (d, n) = (&s.volumen_usdt[u(k)], &s.operaciones[u(k)]);
        (suma(d.iter().copied(), k) / (suma(n.iter().copied(), k) + 1.0) + 1e-9).ln()
    };
    let prima = |k: usize| media(s.prima[u(k)].iter().copied(), k);
    let pagos = |k: usize| junta(s.pago[u(k)].iter().copied()).0;
    let extremo = |x: &[f64], f: fn(f64, f64) -> f64| {
        let hay = x.iter().filter(|x| x.is_finite()).count();
        si(hay, 84, x.iter().copied().fold(f64::NAN, f))
    };
    let (techo, suelo) = (
        extremo(&s.alto[u(168)], f64::max),
        extremo(&s.bajo[u(168)], f64::min),
    );
    let (liq, tam, pr24, pr168) = (ln_dinero(168), tamano(24), prima(24), prima(168));
    let firmado = u(72).map(|i| s.paso(i)).map(|r| r.signum() * r * r);
    let cuadrado = u(72).map(|i| s.paso(i)).map(|r| r * r);
    let dia: Vec<f64> = u(24).map(|i| s.paso(i)).collect();
    let subidon = si(
        junta(dia.iter().copied()).1,
        12,
        dia.into_iter().fold(f64::NAN, f64::max),
    );
    let ultimo_pago = s.pago[u(10)].iter().rev().find(|x| x.is_finite());
    [
        suma(firmado, 72) / (suma(cuadrado, 72) + 1e-12),
        ultimo_pago.copied().unwrap_or(f64::NAN),
        pagos(336),
        pagos(72) * 1e4,
        liq,
        subidon / v,
        (s.cierre[t] - suelo) / (techo - suelo + 1e-12),
        s.prima[t],
        pr168,
        pr24 * 1e4,
        pr24 - pr168,
        media(u(24).map(|i| (s.alto[i] / s.bajo[i]).ln()), 24) / v,
        ret(1),
        ret(12),
        ret(1440),
        ret(168),
        ret(24),
        ret(336),
        ret(4),
        ret(72),
        ret(720),
        rev(168),
        rev(24),
        rev(6),
        rev(720),
        tam,
        tam - tamano(720),
        flujo(1),
        flujo(168),
        flujo(24),
        flujo(4),
        v.ln(),
        volr(24),
        volr(168),
        ln_dinero(24) - liq,
        ln_dinero(4) - liq,
    ]
}

/// Puesto de cada dato, de 1 en adelante; los iguales comparten la media y `NaN` se queda sin puesto.
/// También cuántos hay.
pub fn puestos(x: &[f64]) -> (Vec<f64>, usize) {
    let mut o: Vec<usize> = (0..x.len()).filter(|i| x[*i].is_finite()).collect();
    o.sort_by(|a, b| x[*a].total_cmp(&x[*b]));
    let mut p = vec![f64::NAN; x.len()];
    for iguales in o.chunk_by(|a, b| x[*a] == x[*b]) {
        let antes = o.partition_point(|i| x[*i] < x[iguales[0]]);
        for i in iguales {
            p[*i] = antes as f64 + (iguales.len() + 1) as f64 / 2.0;
        }
    }
    (p, o.len())
}

/// Todas las monedas en cada una de las otras plazas, en las últimas [`VELAS`] decisiones.
fn plazas(series: &[Serie]) -> [Plaza; PLAZAS] {
    let aqui: Vec<_> = series.iter().map(Serie::aqui).collect();
    let aqui: Vec<_> = aqui.iter().map(Vec::as_slice).collect();
    std::array::from_fn(|p| {
        let alli: Vec<_> = series.iter().map(|s| s.fuera[p]).collect();
        Plaza::nueva(&alli, &aqui)
    })
}

/// Qué moneda en qué plaza tiene velas que no son suyas: no valen lo mismo que en Binance.
pub fn otra_moneda(series: &[Serie]) -> Vec<(usize, usize)> {
    let plazas = plazas(series);
    let hay = |p: usize, i: usize| !series[i].fuera[p].is_empty();
    (0..PLAZAS)
        .flat_map(|p| (0..series.len()).map(move |i| (p, i)))
        .filter(|&(p, i)| hay(p, i) && !plazas[p].es_la_misma(i))
        .collect()
}

/// Las medidas de otras plazas de cada moneda en una decisión.
pub fn de_fuera([corea, eeuu]: &[Plaza; PLAZAS], i: usize, t: usize) -> [f64; DE_FUERA] {
    [
        corea.cara(i, t),
        corea.cambio(i, t),
        corea.atencion(i, t),
        eeuu.cara(i, t),
        eeuu.atencion(i, t),
    ]
}

/// Lo que ven los modelos en una decisión.
struct Foto {
    /// Índice de la moneda, su volatilidad con suelo y sus medidas ya ordenadas entre todas.
    dentro: Vec<(usize, f64, [f64; MEDIDAS])>,
}

/// Las de más dinero en la hora `t`: su índice, su volatilidad y su dinero.
fn elegidas(series: &[Serie], t: usize) -> Vec<(usize, f64, f64)> {
    let mut v: Vec<(usize, f64, f64)> = series
        .iter()
        .enumerate()
        .filter_map(|(i, s)| entra(s, t).map(|(sd, dinero)| (i, sd, dinero)))
        .collect();
    v.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    v.truncate(PUESTOS);
    v
}

/// Qué parte de las elegidas trae contado, interés abierto, minutos y dormidas con los que el modelo pueda contar: el
/// interés abierto le vale hasta seis horas más y de los minutos le bastan tres horas de cuatro.
fn cobertura(series: &[Serie]) -> [f64; 4] {
    let v = elegidas(series, HORAS - 1);
    let llena = |h: &&mas::Hora| h[11] >= 30.0;
    let hay = |f: &dyn Fn(&Mas) -> bool| {
        v.iter().filter(|q| f(&series[q.0].mas)).count() as f64 / v.len().max(1) as f64
    };
    [
        hay(&|m| m.contado.last().is_some_and(|x| x[0].is_finite())),
        hay(&|m| m.abierto.iter().rev().take(7).any(|x| x[0].is_finite())),
        hay(&|m| (m.dentro.iter().rev().take(4)).filter(llena).count() >= 3),
        hay(&|m| (m.dormidas.last()).is_some_and(|x| x.iter().any(|x| x.is_finite()))),
    ]
}

/// `atras`, cuántas decisiones hace.
fn foto(series: &[Serie], plazas: &[Plaza; PLAZAS], atras: usize) -> Foto {
    let t = HORAS - 1 - atras * PASO;
    let v = elegidas(series, t);
    let n = v.len();
    if n < MINIMO {
        return Foto { dentro: vec![] };
    }
    let mut sds: Vec<f64> = v.iter().map(|q| q.1).collect();
    sds.sort_by(f64::total_cmp);
    let suelo = 0.25 * (sds[(n - 1) / 2] + sds[n / 2]);
    let crudas: Vec<_> = v
        .iter()
        .map(|(i, sd, _)| propias(&series[*i], t, *sd))
        .collect();
    let mut dentro: Vec<_> = v
        .iter()
        .map(|(i, sd, _)| (*i, sd.max(suelo), [0.0; MEDIDAS]))
        .collect();
    let quienes: Vec<&Serie> = v.iter().map(|q| &series[q.0]).collect();
    let app = mas::de_la_app(&quienes, t);
    let mes = |s: &&Serie| (t + 1 - MES..=t).map(|k| mas::o_cero(s.paso(k))).collect();
    let residuos = mas::residuos(&quienes.iter().map(mes).collect::<Vec<_>>());
    let ajenas: Vec<Vec<f64>> = (v.iter().zip(&quienes).enumerate())
        .map(|(k, ((i, ..), s))| {
            let dormidas =
                (s.mas.dormidas.iter().rev().nth(atras)).unwrap_or(&[f64::NAN; mas::DORMIDAS]);
            [
                &app[k][..],
                &de_fuera(plazas, *i, VELAS - 1 - atras),
                &mas::contado(s, t),
                &mas::abierto(s, t),
                &residuos[k],
                &mas::dentro(s, t),
                dormidas,
            ]
            .concat()
        })
        .collect();
    // El estudio guardaba éstas, menos las de otras plazas, con la mitad de cifras: dos que sólo se distinguen en la
    // última comparten puesto
    let de_plazas = mas::DE_LA_APP..mas::DE_LA_APP + DE_FUERA;
    let corta = |k: usize, x: f64| match de_plazas.contains(&k) {
        true => x,
        false => f64::from(x as f32),
    };
    let propias = (0..PROPIAS).map(|k| (k, crudas.iter().map(|m| m[k]).collect()));
    let ajenas = (0..AJENAS).map(|k| {
        (
            MEDIDAS - AJENAS + k,
            ajenas.iter().map(|m| corta(k, m[k])).collect(),
        )
    });
    for (k, columna) in propias.chain(ajenas) {
        let columna: Vec<f64> = columna;
        let (p, hay) = puestos(&columna);
        for (d, p) in dentro.iter_mut().zip(p).filter(|(_, p)| p.is_finite()) {
            d.2[k] = p / hay as f64 - 0.5;
        }
    }
    for (j, k) in DEL_MERCADO.into_iter().enumerate() {
        let (s, hay, _) = junta(crudas.iter().map(|m| m[k]));
        let m = if hay > 0 { s / hay as f64 } else { 0.0 };
        dentro.iter_mut().for_each(|d| d.2[PROPIAS + j] = m);
    }
    Foto { dentro }
}

/// Un nodo: si `medida` es [`HOJA`] vale `valor`; si no, a `menor` cuando no pasa de `corte`.
#[derive(Clone, Copy, Debug)]
struct Nodo {
    medida: u8,
    corte: f32,
    valor: f32,
    menor: u16,
    mayor: u16,
}
const HOJA: u8 = u8::MAX;

#[derive(Clone, Debug)]
struct Plazo {
    decisiones: usize,
    lineal: [f64; MEDIDAS + 1],
    base: f64,
    arboles: Vec<Vec<Nodo>>,
    redes: Option<Redes>,
}

impl Plazo {
    /// Lo que dice cada modelo de cada moneda.
    fn notas(&self, dentro: &[(usize, f64, [f64; MEDIDAS])]) -> Vec<Vec<f64>> {
        let una =
            |nota: &dyn Fn(&[f64; MEDIDAS]) -> f64| dentro.iter().map(|d| nota(&d.2)).collect();
        let mut notas = vec![una(&|x| self.recta(x)), una(&|x| self.bosque(x))];
        notas.extend(self.redes.as_ref().map(|r| una(&|x| r.nota(x))));
        notas
    }

    fn recta(&self, x: &[f64; MEDIDAS]) -> f64 {
        x.iter().zip(&self.lineal).map(|(a, b)| a * b).sum::<f64>() + self.lineal[MEDIDAS]
    }

    fn bosque(&self, x: &[f64; MEDIDAS]) -> f64 {
        let hoja = |a: &Vec<Nodo>| {
            let mut n = a[0];
            while n.medida != HOJA {
                // aprendió con números de 32 bits, y muchos cortes caen justo en un dato
                let va = x[usize::from(n.medida)] as f32 <= n.corte;
                n = a[usize::from(if va { n.menor } else { n.mayor })];
            }
            f64::from(n.valor)
        };
        self.base + self.arboles.iter().map(hoja).sum::<f64>()
    }
}

/// Los modelos de un trimestre: seis, o nueve si el archivo trae redes.
#[derive(Clone, Debug)]
pub struct Seis {
    plazos: Vec<Plazo>,
    /// Los que deciden cuando faltan las medidas que miran éstos.
    respaldo: Option<Box<Seis>>,
}

/// Qué medida de las de ahora es la `k` de un archivo de `n`. A los de antes les faltan las cinco de la app, que van
/// delante de las de otras plazas, y todas las que van detrás.
fn sitio(n: usize, k: usize) -> usize {
    match n == DE_ANTES && k >= MEDIDAS - AJENAS {
        true => k + mas::DE_LA_APP,
        false => k,
    }
}

/// Lee números seguidos de un archivo.
struct Lector<'a>(&'a [u8]);
impl Lector<'_> {
    fn trae<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (a, b) = self.0.split_first_chunk::<N>()?;
        self.0 = b;
        Some(*a)
    }
    fn u32(&mut self) -> Option<usize> {
        self.trae().map(|b| u32::from_le_bytes(b) as usize)
    }
    fn f64(&mut self) -> Option<f64> {
        self.trae()
            .map(f64::from_le_bytes)
            .filter(|x| x.is_finite())
    }
    fn f32(&mut self) -> Option<f32> {
        self.trae()
            .map(f32::from_le_bytes)
            .filter(|x| x.is_finite())
    }
    fn u16(&mut self) -> Option<u16> {
        self.trae().map(u16::from_le_bytes)
    }
}

impl Seis {
    /// Lee cartera_seis.bin: unos modelos y, detrás, si hay más, los de respaldo, que son de los de antes y no miran lo
    /// nuevo. `None` si está cortado, si es de otra versión o si un árbol no termina.
    pub fn lee(datos: &[u8]) -> Option<Self> {
        let (mut seis, medidas, resto) = Self::unos(datos)?;
        if !resto.is_empty() {
            let (otros, de_otros, nada) = Self::unos(resto)?;
            if (medidas, de_otros) != (MEDIDAS, DE_ANTES) || !nada.is_empty() {
                return None;
            }
            seis.respaldo = Some(Box::new(otros));
        }
        Some(seis)
    }

    pub fn con_respaldo(&self) -> bool {
        self.respaldo.is_some()
    }

    /// Los primeros modelos del archivo, cuántas medidas conocía y lo que queda detrás. Una medida que el archivo no
    /// conoce no pesa.
    fn unos(datos: &[u8]) -> Option<(Self, usize, &[u8])> {
        let mut l = Lector(datos);
        let con_redes = match &l.trae::<8>()? {
            b"SEIS1\0\0\0" => false,
            b"SEIS2\0\0\0" => true,
            _ => return None,
        };
        let medidas = l.u32()?;
        if ![MEDIDAS, DE_ANTES].contains(&medidas) || l.u32()? != PUESTOS {
            return None;
        }
        let mut plazos = Vec::with_capacity(3);
        for horas in [12, 24, 72] {
            if l.u32()? != horas {
                return None;
            }
            let mut lineal = [0.0; MEDIDAS + 1];
            for k in 0..medidas {
                lineal[sitio(medidas, k)] = l.f64()?;
            }
            lineal[MEDIDAS] = l.f64()?;
            let (base, cuantos) = (l.f64()?, l.u32()?);
            let mut arboles = Vec::new();
            for _ in 0..cuantos {
                let n = l.u32()?;
                let mut a = Vec::new();
                for i in 0..n {
                    let mut nodo = Nodo {
                        medida: l.trae::<4>()?[0],
                        corte: l.f32()?,
                        valor: l.f32()?,
                        menor: l.u16()?,
                        mayor: l.u16()?,
                    };
                    // los hijos van siempre detrás: así ningún recorrido da vueltas
                    let bien = nodo.medida == HOJA
                        || usize::from(nodo.medida) < medidas
                            && [nodo.menor, nodo.mayor]
                                .iter()
                                .all(|h| (i + 1..n).contains(&usize::from(*h)));
                    if !bien {
                        return None;
                    }
                    if nodo.medida != HOJA {
                        nodo.medida = sitio(medidas, nodo.medida.into()) as u8;
                    }
                    a.push(nodo);
                }
                if a.is_empty() {
                    return None;
                }
                arboles.push(a);
            }
            if arboles.is_empty() {
                return None;
            }
            let redes = match con_redes {
                true => Some(Redes::lee(medidas, |k| sitio(medidas, k), || l.f32())?),
                false => None,
            };
            plazos.push(Plazo {
                decisiones: horas / PASO,
                lineal,
                base,
                arboles,
                redes,
            });
        }
        let respaldo = None;
        Some((Self { plazos, respaldo }, medidas, l.0))
    }

    /// Los modelos que tienen que decidir con estos datos, y la parte de las elegidas que trae cada cosa nueva: contado,
    /// interés abierto, minutos y dormidas. Sin respaldo deciden siempre éstos.
    pub fn quien_decide(&self, series: &[Serie]) -> (&Self, [f64; 4]) {
        let hay = cobertura(series);
        let faltan = hay.iter().zip(BASTAN).any(|(hay, basta)| *hay < basta);
        let otros = self.respaldo.as_deref().filter(|_| faltan);
        (otros.unwrap_or(self), hay)
    }

    /// Cuánto de cada moneda respecto a las demás, sin tamaño: la media de los modelos, cada uno con tantas
    /// decisiones pasadas como dura su plazo.
    fn forma(&self, series: &[Serie]) -> Vec<f64> {
        let mut w = vec![0.0; series.len()];
        let hondo = self.plazos.iter().map(|p| p.decisiones).max().unwrap_or(0);
        let plazas = plazas(series);
        for atras in 0..hondo {
            let f = foto(series, &plazas, atras);
            for p in self.plazos.iter().filter(|p| atras < p.decisiones) {
                let modelos = p.notas(&f.dentro);
                let parte = 1.0 / (modelos.len() * self.plazos.len() * p.decisiones) as f64;
                for notas in modelos {
                    for (d, x) in f.dentro.iter().zip(reparte(&notas, &f)) {
                        w[d.0] += parte * x;
                    }
                }
            }
        }
        w
    }

    /// Lo que debe tener la cartera, uno por moneda y en su orden, en múltiplos del capital: positivo es
    /// comprado. `None` si faltan velas o no hay bastantes monedas: entonces no se toca nada.
    pub fn objetivo(&self, series: &[Serie]) -> Option<Vec<f64>> {
        if !series.iter().all(Serie::entera) {
            return None;
        }
        let ahora = HORAS - 1;
        if series.iter().filter(|s| entra(s, ahora).is_some()).count() < MINIMO {
            return None;
        }
        let mut w = self.forma(series);
        // Sin el último precio de una moneda que pesa no se decide: puede ser un hueco de un minuto. Las que
        // Binance retira no deben venir en la lista.
        let ciega = |(s, p): (&Serie, &f64)| *p != 0.0 && !s.precio(ahora).is_finite();
        if series.iter().zip(&w).any(ciega) {
            return None;
        }
        // lo que habrían movido estos mismos pesos en cada tramo de 4 horas del último mes
        let mut movidos = vec![0.0; TRAMOS];
        for (s, p) in series.iter().zip(&w).filter(|(_, p)| **p != 0.0) {
            for (k, m) in movidos.iter_mut().enumerate() {
                let r = s.cambio(HORAS - 1 - k * PASO, PASO);
                if r.abs() <= SALTO {
                    *m += p * r;
                }
            }
        }
        let (s, n, q) = junta(movidos.into_iter());
        let sd = (q / n as f64 - (s / n as f64).powi(2)).max(0.0).sqrt();
        let anual = sd * (365.0 * 24.0 / PASO as f64).sqrt();
        if anual <= 0.0 {
            return None;
        }
        let tamano = (VOLATILIDAD_ANUAL / anual).min(TAMANO_MAXIMO);
        w.iter_mut().for_each(|x| *x *= tamano);
        w.iter().all(|x| x.is_finite()).then_some(w)
    }
}

/// Pesos de un modelo en una decisión: puesto centrado entre volatilidad, suma cero y bruto 1.
fn reparte(notas: &[f64], f: &Foto) -> Vec<f64> {
    let (p, n) = puestos(notas);
    if n < MINIMO {
        return vec![0.0; notas.len()];
    }
    let centro = (n + 1) as f64 / 2.0;
    let mut w: Vec<f64> = p
        .iter()
        .zip(&f.dentro)
        .map(|(p, d)| (p - centro) / (d.1 + 1e-9))
        .collect();
    let media = w.iter().sum::<f64>() / n as f64;
    w.iter_mut().for_each(|x| *x -= media);
    let bruto = w.iter().map(|x| x.abs()).sum::<f64>() + 1e-12;
    w.iter_mut().for_each(|x| *x /= bruto);
    w
}

/// La que ya está dentro sale cuando se queda a tantas veces de lo que se pide a una nueva: entrar y salir cuesta.
const AGUANTE: f64 = 1.6;
/// Lo que una posición tiene que pasar de su mínimo para darla por buena: el precio se mueve hasta que se pone.
const HOLGURA: f64 = 1.05;
/// Si lo que no llega al mínimo es menos que esto de lo pedido, se deja como está.
const SOBRA: f64 = 0.1;

/// Con poco dinero no caben cien monedas: Binance no admite órdenes de menos de 5 dólares. De cada lado quita las
/// que peor llegan a su mínimo y reparte lo suyo entre las demás, hasta que llegan todas las que quedan.
/// `minimos`, en la misma unidad que los pesos. Con 50 dólares a 3 veces el tamaño quedan unas quince:
/// CRECIMIENTO_Y_DINERO.md (Consejo, 25 dic 2026).
pub fn las_que_caben(objetivo: &[f64], actual: &[f64], minimos: &[f64]) -> Vec<f64> {
    let dentro = |i: usize| actual[i] * objetivo[i] > 0.0;
    let bruto = |v: &[usize]| v.iter().map(|&i| objetivo[i].abs()).sum::<f64>();
    let todas: Vec<_> = (0..objetivo.len()).collect();
    let cortas: Vec<_> = (todas.iter().copied())
        .filter(|&i| !dentro(i) && objetivo[i].abs() < minimos[i])
        .collect();
    if bruto(&cortas) <= SOBRA * bruto(&todas) {
        return objetivo.to_vec();
    }
    let mut quedan = vec![0.0; objetivo.len()];
    for lado in [1.0, -1.0] {
        let llega = |i: usize| {
            let aguante = if dentro(i) { AGUANTE } else { 1.0 };
            aguante * objetivo[i].abs() / minimos[i]
        };
        let mut orden: Vec<_> = (todas.iter().copied())
            .filter(|&i| objetivo[i] * lado > 0.0)
            .collect();
        orden.sort_by(|&a, &b| llega(b).total_cmp(&llega(a)));
        // Cuantas más quedan, menos le toca a cada una; la última es siempre la que peor llega.
        let total = bruto(&orden);
        let n = (1..=orden.len())
            .rev()
            .find(|&n| llega(orden[n - 1]) * total / bruto(&orden[..n]) >= HOLGURA)
            .unwrap_or(0);
        for &i in &orden[..n] {
            quedan[i] = objetivo[i] * total / bruto(&orden[..n]);
        }
    }
    quedan
}

/// Posición nueva desde la `actual`: sólo se mueve lo que se aparta más de [`BANDA`] veces el peso medio, y
/// sólo hasta el borde. Una moneda sin objetivo se cierra entera. `None` si las dos listas no casan o traen
/// algo que no es un número.
pub fn con_banda(actual: &[f64], objetivo: &[f64]) -> Option<Vec<f64>> {
    let bien = |x: &[f64]| x.iter().all(|v| v.is_finite());
    if actual.len() != objetivo.len() || !bien(actual) || !bien(objetivo) {
        return None;
    }
    let dentro = objetivo.iter().filter(|x| **x != 0.0).count().max(1);
    let margen = BANDA * objetivo.iter().map(|x| x.abs()).sum::<f64>() / dentro as f64;
    let nuevo: Vec<f64> = actual
        .iter()
        .zip(objetivo)
        .map(|(a, o)| {
            if *o == 0.0 {
                return 0.0;
            }
            let d = o - a;
            a + d.signum() * (d.abs() - margen).max(0.0)
        })
        .collect();
    bien(&nuevo).then_some(nuevo)
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 24;
    type Mercado = Vec<[Vec<f64>; 8]>;

    /// Mercado de mentira con una moneda nueva, un hueco, una sin volumen y un salto imposible.
    fn mercado() -> Mercado {
        let mut x: u64 = 20_261_224;
        let mut azar = || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0
        };
        let mut m: Mercado = (0..N)
            .map(|i| {
                let mut s: [Vec<f64>; 8] = std::array::from_fn(|_| vec![f64::NAN; HORAS]);
                let (mut p, mut b) = (100.0f64, (azar() - 0.5) * 1e-3);
                for t in 0..HORAS {
                    p *= ((azar() - 0.5) * 0.004 * (1 + i % 5) as f64).exp();
                    b = 0.99 * b + (azar() - 0.5) * 2e-4;
                    let v = (1.0 + azar()) * if i == 7 { 1e4 } else { 1e6 };
                    let (n, compra) = (100.0 + 50.0 * azar(), v * (0.4 + 0.2 * azar()));
                    if !(i == 3 && t < HORAS - 1000 || i == 5 && (2700..2710).contains(&t)) {
                        for (s, x) in s.iter_mut().zip([p, p * 1.002, p * 0.997, v, n, compra, b]) {
                            s[t] = x;
                        }
                    }
                    if t % 8 == 0 {
                        s[7][t] = b;
                    }
                }
                s
            })
            .collect();
        m[9][0][2900..].iter_mut().for_each(|p| *p *= 3.0);
        m
    }

    fn series(m: &Mercado) -> Vec<Serie<'_>> {
        m.iter()
            .map(|s| Serie {
                cierre: &s[0],
                alto: &s[1],
                bajo: &s[2],
                volumen_usdt: &s[3],
                operaciones: &s[4],
                compra_usdt: &s[5],
                prima: &s[6],
                pago: &s[7],
                fuera: [&[]; PLAZAS],
                mas: Mas::default(),
            })
            .collect()
    }

    /// Un archivo de modelos: la recta mira la medida `k` con el signo dado y el árbol, si pasa de cero.
    fn archivo(k: u8, signo: f64) -> Vec<u8> {
        archivo_de(k, signo, signo, None)
    }

    /// Lo mismo con un signo para cada modelo. La red, si la hay, repite la medida tal cual.
    fn archivo_de(k: u8, signo: f64, del_arbol: f64, de_la_red: Option<f32>) -> Vec<u8> {
        archivo_con(MEDIDAS, k, signo, del_arbol, de_la_red)
    }

    /// `n`, las medidas que conocía el que lo escribió. Con red, las de ahora.
    fn archivo_con(n: usize, k: u8, signo: f64, del_arbol: f64, de_la_red: Option<f32>) -> Vec<u8> {
        let mut b = b"SEIS1\0\0\0".to_vec();
        b[4] = if de_la_red.is_some() { b'2' } else { b'1' };
        let u = |b: &mut Vec<u8>, x: u32| b.extend(x.to_le_bytes());
        u(&mut b, n as u32);
        u(&mut b, PUESTOS as u32);
        for horas in [12, 24, 72] {
            u(&mut b, horas);
            for i in 0..=n {
                let x = if i == usize::from(k) { signo } else { 0.0 };
                b.extend(x.to_le_bytes());
            }
            b.extend(0.5f64.to_le_bytes());
            u(&mut b, 1);
            u(&mut b, 3);
            for (medida, valor, menor, mayor) in [
                (k, 0.0, 1u16, 2u16),
                (HOJA, -del_arbol, 0, 0),
                (HOJA, del_arbol, 0, 0),
            ] {
                b.extend([medida, 0, 0, 0]);
                b.extend(0.0f32.to_le_bytes());
                b.extend((valor as f32).to_le_bytes());
                b.extend(menor.to_le_bytes());
                b.extend(mayor.to_le_bytes());
            }
            if let Some(signo) = de_la_red {
                crate::seis_red::que_repite(k.into(), signo).escribe(&mut b);
            }
        }
        b
    }

    #[test]
    fn la_red_vota_como_los_demas() {
        let m = mercado();
        let s = series(&m);
        // la forma, sin el tamaño: con un modelo mudo el tope puede apretar distinto
        let forma = |b: Vec<u8>| Seis::lee(&b).unwrap().forma(&s);
        let cerca = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9);
        // entre nueve toca a dos tercios de lo que toca entre seis
        let entre_nueve = |w: &[f64]| w.iter().map(|x| x * 2.0 / 3.0).collect::<Vec<_>>();
        // Sola, da lo mismo que la recta que mira esa medida: sólo cuenta el orden.
        let recta = forma(archivo_de(16, 1.0, 0.0, None));
        let red = forma(archivo_de(16, 0.0, 0.0, Some(1.0)));
        assert!(recta.iter().any(|x| x.abs() > 1e-3) && cerca(&entre_nueve(&recta), &red));
        // Contra la recta y con el mismo peso, se anulan y queda el árbol.
        let arbol = forma(archivo_de(16, 0.0, 1.0, None));
        let contra = forma(archivo_de(16, 1.0, 1.0, Some(-1.0)));
        assert!(cerca(&entre_nueve(&arbol), &contra));
        assert!(!cerca(&arbol, &recta));
        let b = archivo_de(16, 1.0, 1.0, Some(1.0));
        assert!(Seis::lee(&b[..b.len() - 1]).is_none(), "red cortada");
    }

    #[test]
    fn compra_lo_que_dice_el_modelo_y_queda_neutral() {
        let m = mercado();
        let s = series(&m);
        // medida 16: lo que subió en un día
        let sigue = Seis::lee(&archivo(16, 1.0)).unwrap().objetivo(&s).unwrap();
        let contra = Seis::lee(&archivo(16, -1.0)).unwrap().objetivo(&s).unwrap();
        assert!(sigue.iter().sum::<f64>().abs() < 1e-9, "no es neutral");
        assert_eq!(
            (sigue[3], sigue[7]),
            (0.0, 0.0),
            "la nueva y la que no se negocia"
        );
        assert!(sigue[5] != 0.0, "diez horas sin datos no la echan");
        for (a, b) in sigue.iter().zip(&contra) {
            assert!((a + b).abs() < 1e-9, "al revés debe dar lo contrario");
        }
        // el tamaño deja la cartera en el 10 % al año con el último mes
        let movidos: Vec<f64> = (0..TRAMOS)
            .map(|k| {
                let t = HORAS - 1 - k * PASO;
                let r = |s: &Serie| Some(s.cambio(t, PASO)).filter(|r| r.abs() <= SALTO);
                s.iter()
                    .zip(&sigue)
                    .map(|(s, w)| w * r(s).unwrap_or(0.0))
                    .sum()
            })
            .collect();
        let media = movidos.iter().sum::<f64>() / TRAMOS as f64;
        let sd = (movidos.iter().map(|x| (x - media).powi(2)).sum::<f64>() / TRAMOS as f64).sqrt();
        let anual = sd * (365.0f64 * 6.0).sqrt();
        assert!(
            (anual - VOLATILIDAD_ANUAL).abs() < 1e-9
                || sigue.iter().map(|x| x.abs()).sum::<f64>() > 1.0,
            "{anual}"
        );
    }

    /// Un modelo que sólo mira la atención en Corea vende la que allí se negocia más de lo suyo normal y compra
    /// la que menos. Sin velas de fuera no hay nada que ordenar.
    /// Lo que valen en Corea. La 4 negocia otra cosa los tres últimos días. La 6 no cotiza allí.
    fn corea(m: &Mercado, veces: f64) -> Vec<Vec<Vela>> {
        let una = |i: usize, k: usize| {
            let t = HORAS - (VELAS - k) * PASO + PASO - 1;
            let v = if i == 4 && k + 18 >= VELAS {
                veces
            } else {
                1.0
            };
            [m[i][0][t] * 1300.0, m[i][3][t] * v]
        };
        let de = |i| if i == 6 { 0 } else { VELAS };
        (0..m.len())
            .map(|i| (0..de(i)).map(|k| una(i, k)).collect())
            .collect()
    }

    #[test]
    fn los_modelos_de_antes_se_leen_igual() {
        let m = mercado();
        let c = corea(&m, 20.0);
        let mut s = series(&m);
        s.iter_mut().zip(&c).for_each(|(s, c)| s.fuera[0] = c);
        // De las suyas, la 16 es la de siempre y la 48, la tercera de otras plazas.
        for (antes, ahora) in [(16, 16), (48, POR_FUERA + 2)] {
            let b = archivo_con(DE_ANTES, antes, 1.0, -1.0, None);
            let w = Seis::lee(&b).unwrap().objetivo(&s).unwrap();
            assert!(w.iter().any(|x| x.abs() > 1e-3));
            let nuevo = archivo_de(ahora as u8, 1.0, -1.0, None);
            assert_eq!(w, Seis::lee(&nuevo).unwrap().objetivo(&s).unwrap());
        }
        let b = archivo_con(DE_ANTES, DE_ANTES as u8, 1.0, 1.0, None);
        assert!(Seis::lee(&b).is_none(), "una medida que no conocía");
        let b = archivo_con(DE_ANTES + 1, 16, 1.0, 1.0, None);
        assert!(Seis::lee(&b).is_none(), "un número de medidas que no es");
    }

    #[test]
    fn sin_lo_nuevo_deciden_los_de_respaldo() {
        let m = mercado();
        let mut s = series(&m);
        let (uno, otro) = (archivo(20, 1.0), archivo_con(DE_ANTES, 16, 1.0, 1.0, None));
        let solo = Seis::lee(&uno).unwrap();
        assert!(std::ptr::eq(solo.quien_decide(&s).0, &solo), "sin respaldo");
        let los_dos = Seis::lee(&[&uno[..], &otro].concat()).unwrap();
        let (deciden, hay) = los_dos.quien_decide(&s);
        assert_eq!(hay, [0.0; 4]);
        let respaldo = Seis::lee(&otro).unwrap().objetivo(&s);
        assert_eq!(deciden.objetivo(&s), respaldo);
        assert_ne!(los_dos.objetivo(&s), respaldo);
        // Con todo, los primeros. Si a tres de cada diez les falta el contado, también: no cotizan todas.
        let hora = [60.0; 12];
        let horas = [hora; 4];
        let dormidas = [[0.5; mas::DORMIDAS]];
        for (i, s) in s.iter_mut().enumerate() {
            s.mas.contado = if i % 10 < 3 { &[] } else { &[[1.0; 3]] };
            (s.mas.abierto, s.mas.dentro) = (&[[1.0; 4]], &horas);
            s.mas.dormidas = &dormidas;
        }
        assert!(std::ptr::eq(los_dos.quien_decide(&s).0, &los_dos));
        // Una cola lenta: el interés abierto es de la decisión anterior y falta la última hora de minutos.
        let hueco = [f64::NAN; 12];
        let tarde = [hora, hora, hora, hueco];
        let nada = [f64::NAN; 4];
        let abierto = [[1.0; 4], nada, nada, nada, nada];
        for s in &mut s {
            (s.mas.abierto, s.mas.dentro) = (&abierto, &tarde);
        }
        assert!(std::ptr::eq(los_dos.quien_decide(&s).0, &los_dos));
        // Dos horas flojas en una moneda de cada cuatro, y ya no.
        let floja = [29.0; 12];
        let poco = [hora, hora, floja, floja];
        for s in s.iter_mut().step_by(4) {
            s.mas.dentro = &poco;
        }
        assert!(!std::ptr::eq(los_dos.quien_decide(&s).0, &los_dos));
        for (malo, porque) in [
            ([&uno[..], &otro, &otro].concat(), "sobra un tercero"),
            ([&uno[..], &uno].concat(), "un respaldo que mira lo nuevo"),
            ([&otro[..], &uno].concat(), "al revés"),
        ] {
            assert!(Seis::lee(&malo).is_none(), "{porque}");
        }
    }

    #[test]
    fn mira_otras_plazas() {
        let m = mercado();
        let seis = Seis::lee(&archivo((POR_FUERA + 2) as u8, -1.0)).unwrap();
        let mut s = series(&m);
        assert!(seis.objetivo(&s).is_none());
        for (veces, signo) in [(20.0, -1.0), (0.05, 1.0)] {
            let c = corea(&m, veces);
            s.iter_mut().zip(&c).for_each(|(s, c)| s.fuera[0] = c);
            assert!(seis.objetivo(&s).unwrap()[4] * signo > 0.0, "{veces}");
            s[4].fuera[0] = &c[4][1..];
            assert!(seis.objetivo(&s).is_none(), "le falta una vela");
            s = series(&m);
        }
    }

    #[test]
    fn un_archivo_roto_no_se_usa() {
        let b = archivo(16, 1.0);
        assert!(Seis::lee(&b).is_some());
        assert!(Seis::lee(&b[..b.len() - 1]).is_none(), "cortado");
        assert!(Seis::lee(&[&b[..], &[0]].concat()).is_none(), "sobra algo");
        let mut otra = b.clone();
        otra[4] = b'2';
        assert!(Seis::lee(&otra).is_none(), "otra versión");
        // el primer árbol empieza tras la cabecera, el plazo, la recta, la base y dos cuentas
        let nodo = 16 + 4 + 8 * (MEDIDAS + 1) + 8 + 4 + 4;
        let mut vueltas = b.clone();
        vueltas[nodo + 12] = 0;
        assert!(Seis::lee(&vueltas).is_none(), "un hijo que vuelve al padre");
        let mut fuera = b.clone();
        fuera[nodo] = MEDIDAS as u8;
        assert!(Seis::lee(&fuera).is_none(), "una medida que no existe");
        let mut plazo = b.clone();
        plazo[16..20].copy_from_slice(&4u32.to_le_bytes());
        assert!(Seis::lee(&plazo).is_none(), "un plazo que no es");
        let mut nan = b;
        nan[20..28].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(Seis::lee(&nan).is_none(), "un peso que no es un número");
    }

    #[test]
    fn sin_datos_no_hay_cartera() {
        let m = mercado();
        let seis = Seis::lee(&archivo(16, 1.0)).unwrap();
        let mut s = series(&m);
        assert!(seis.objetivo(&s[..9]).is_none(), "pocas monedas");
        assert!(seis.objetivo(&[]).is_none());
        s[2].pago = &m[2][7][1..];
        assert!(seis.objetivo(&s).is_none(), "una serie corta");
        // sin el último precio de una que aún pesa por las decisiones viejas no se decide
        for ultimo in [f64::NAN, 0.0, -1.0] {
            let mut m = mercado();
            assert!(seis.objetivo(&series(&m)).unwrap()[0] != 0.0);
            m[0][0][HORAS - 1] = ultimo;
            assert!(seis.objetivo(&series(&m)).is_none(), "{ultimo}");
        }
        let plano = vec![1.0; HORAS];
        let quieta = [Serie {
            cierre: &plano,
            alto: &plano,
            bajo: &plano,
            volumen_usdt: &plano,
            operaciones: &plano,
            compra_usdt: &plano,
            prima: &plano,
            pago: &plano,
            fuera: [&[]; PLAZAS],
            mas: Mas::default(),
        }; 12];
        assert!(seis.objetivo(&quieta).is_none());
    }

    #[test]
    fn los_iguales_comparten_puesto() {
        let (p, n) = puestos(&[3.0, 1.0, f64::NAN, 3.0, 2.0]);
        assert_eq!(n, 4);
        assert!(p[2].is_nan());
        assert_eq!([p[0], p[1], p[3], p[4]], [3.5, 1.0, 3.5, 2.0]);
    }

    #[test]
    fn con_poco_dinero_quita_las_que_no_llegan_a_su_minimo() {
        let objetivo = [0.4, 0.3, 0.2, 0.1, 0.0, -0.5, -0.3, -0.2];
        let nada = [0.0; 8];
        // La única que no llega es un 5 % de lo pedido: se deja como está.
        assert_eq!(las_que_caben(&objetivo, &nada, &[0.15; 8]), objetivo);
        assert_eq!(
            las_que_caben(&objetivo, &nada, &[2.0; 8]),
            nada,
            "no cabe ninguna"
        );
        // Dos por lado. La tercera de cada lado, que ya estaba dentro, gana a la segunda; una del otro lado no cuenta.
        let actual = [0.0, -0.3, 0.2, 0.0, 0.5, 0.0, 0.0, -0.2];
        let cuartos = |a: f64, b: f64| (a / (a + b), b / (a + b));
        for (tenia, (a, b), (c, d), segunda) in [
            (nada, cuartos(0.4, 0.3), cuartos(0.5, 0.3), true),
            (actual, cuartos(0.4, 0.2), cuartos(0.5, 0.2), false),
        ] {
            let bien = if segunda {
                [a, b, 0.0, 0.0, 0.0, -c, -d, 0.0]
            } else {
                [a, 0.0, b, 0.0, 0.0, -c, 0.0, -d]
            };
            let w = las_que_caben(&objetivo, &tenia, &[0.35; 8]);
            assert!(
                w.iter().zip(bien).all(|(a, b)| (a - b).abs() < 1e-12),
                "{w:?}"
            );
        }
        // Una con un mínimo grande sale ella y no arrastra a las demás.
        let mut minimos = [0.05; 8];
        minimos[0] = 5.0;
        let w = las_que_caben(&objetivo, &nada, &minimos);
        assert!(w[0] == 0.0 && w[1] > 0.49 && w[5] == -0.5, "{w:?}");
    }

    #[test]
    fn la_banda_mueve_poco_y_cierra_del_todo() {
        // bruto 0,4 entre cuatro monedas: el margen es 0,025
        let objetivo = [0.1, -0.1, 0.1, -0.1, 0.0];
        let w = con_banda(&[0.0, -0.09, 0.2, 0.1, 0.3], &objetivo).unwrap();
        for (a, b) in w.iter().zip([0.075, -0.09, 0.125, -0.075, 0.0]) {
            assert!((a - b).abs() < 1e-12, "{w:?}");
        }
        assert_eq!(
            con_banda(&w, &objetivo),
            Some(w.clone()),
            "repetirla no mueve nada"
        );
        assert!(con_banda(&w[1..], &objetivo).is_none(), "falta una moneda");
        assert!(con_banda(&[f64::NAN], &[0.1]).is_none());
    }
}
