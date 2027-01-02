//! Los contratos de bolsa mientras la bolsa está cerrada.
//!
//! De viernes a las 20:00 a domingo a las 20:00 de Nueva York, y en sus fiestas, no hay ningún precio de fuera que
//! sujete a TSLAUSDT: el índice sale del propio libro del contrato. Lo que uno se aparta entonces de los demás se
//! devuelve en unas horas. Aquí se compra lo que se ha quedado atrás y se vende lo que se ha pasado, y se suelta al
//! volver la bolsa, que es cuando el precio de verdad corrige lo que era ruido. Reglas y pruebas:
//! PREREGISTRO_BOLSA_CERRADA.md, PREREGISTRO_BOLSA_CERRADA_AL_MINUTO.md, PREREGISTRO_EL_FILTRO_DE_WIENER.md,
//! PREREGISTRO_AGUANTAR_HASTA_QUE_ABRE.md, PREREGISTRO_TAMBIEN_LOS_PEQUENOS.md,
//! PREREGISTRO_LOS_CINCUENTA_MAS_APARTADOS.md, PREREGISTRO_TOPE_DE_INCLINACION.md, PREREGISTRO_LAS_QUE_ABREN_ANTES.md,
//! PREREGISTRO_APRENDER_CON_SITIOS.md, PREREGISTRO_TOPE_DURO_DE_INCLINACION.md y
//! PREREGISTRO_INCLINADA_SEGUN_LO_QUE_SE_MUEVE_CADA_UNO.md (Consejo, 25 y 26 dic 2026).
//!
//! Lo que se aparta cada uno es lo que no explican todos los demás a la vez, según cómo se movían juntos antes del
//! cierre: es el filtro de Wiener, (C + 1)⁻¹ por lo que se ha movido cada uno. Así dos veces NVDA y NVDA se miran entre
//! sí, y no sólo con el conjunto.
//!
//! Se llevan los más apartados, tantos como caben, todos con el mismo dinero. Para entrar hay que ganarle el sitio a otro
//! por una décima de desviación, y para perderlo, también: la orden que se llena suele ser la mala, y cambiar por poco
//! cuesta más de lo que da.
//!
//! Dos pasos. [`foto`] mira, al acabar cada hora, qué contratos cuentan y qué se mueve junto. [`Foto::pesos`] le suma los
//! precios vistos desde entonces, y se puede llamar cada minuto sin pedir una vela más. En los 22 cierres desde agosto,
//! operación a operación y con 50 dólares a ocho veces, 12 % por cierre. Con el reparto de antes, 7 %.
//!
//! Con lo [`Aprendido`] de los cierres pasados, en lugar de lo que se ha apartado cada uno se usa lo que unos árboles
//! esperan que vuelva. En los mismos cierres, aprendiendo siempre de los anteriores, 15 %.
//!
//! Sin más memoria que esos precios: tras un reinicio sale de las últimas [`HORAS`] velas y pierde un 3 % de lo que gana.

use crate::bosque::{Bosque, Lector};
use crate::cartera_junta::{self, Ahora, Limites, Movimiento};
use crate::plazas::fecha;

pub(crate) const MINUTO_MS: u64 = 60_000;
const HORA_MS: u64 = 60 * MINUTO_MS;
pub(crate) const DIA_MS: u64 = 24 * HORA_MS;
/// Horas de antes del cierre con las que se mira qué se mueve junto.
pub(crate) const ANTES: usize = 336;
/// Horas hacia atrás que cuentan en la señal.
const ATRAS: usize = 48;
/// Velas de una hora que pide [`foto`]: las de antes y las de un cierre de cuatro días.
pub const HORAS: usize = ANTES + 1 + 96;
/// Lo que tiene que mover un contrato al día, en la semana anterior al cierre. Donde menos se opera hay más ruido:
/// pidiendo dos millones se gana un 22 % menos.
const DINERO: f64 = 5e5;
const SEMANA: usize = 168;
/// De las horas de antes, cuántas tienen que traer dato.
const CON_DATO: usize = 120;
const CONTRATOS: usize = 15;
/// Lo que se movió hace `u` minutos pesa (1 + u / 5) elevado a −0,3. Lo reciente vuelve antes, y lo viejo no se olvida.
const CODO: f64 = 5.0;
const CAIDA: f64 = 0.3;
/// Las otras memorias que miran los árboles: a los tantos minutos, lo que se movió pesa la mitad.
const MITADES: [f64; 5] = [5.0, 15.0, 60.0, 240.0, 480.0];
/// Las medidas de los árboles.
const MEDIDAS: usize = 12;
/// Lo que tiene que estar más apartado uno de fuera que el último de dentro, en desviaciones, y lo que tiene que estar
/// menos uno de dentro para salir.
const CAMBIO: f64 = 0.1;
/// Lo que hay puesto de más a un lado, en partes del total, para que ese lado no abra más. Cuando todo sube a la vez se
/// llenan las ventas y las compras no: sin esto llegó a ir inclinada un 59 %, y con esto un 39 %, ganando lo mismo.
const INCLINADA: f64 = 0.25;
/// Lo que puede llegar a ir inclinada si de golpe se llenan todas las órdenes de un lado: las entradas que menos convencen
/// esperan. Se cuenta en dólares y también según lo que se mueve cada uno cuando se mueven todos. Sin esto, con lo aprendido
/// llegó al 65 % en dólares y al 95 % de la otra manera, y con la fórmula al 38 y al 98. Con esto, al 37 y al 38, y al 34 y al
/// 43, ganando lo mismo.
///
/// Con catorce veces son 4,2 veces la cuenta. Lo peor que se mueven todos juntos en diez minutos, una vez de cada 348 cierres,
/// es un 3,8 % (de 29 cierres, contando lo que no se sabe con tan pocos), y así quita un 16 %: lo mismo que el peor salto de uno
/// solo. Quitar este tope da entre 0,3 y 1,5 puntos más por cierre, y en una caída del 10 % en dos horas pierde el doble.
pub const DE_GOLPE: f64 = 0.30;
/// Lo que tiene que faltar o sobrar de un contrato, del total que se lleva, para mandar una orden: la cuarta parte de lo
/// que se pone en cada uno a ocho veces el capital.
pub const ORDEN: f64 = 0.005;
/// Ruido que se supone en cada uno además del que se ve, en desviaciones al cuadrado. Con muchos contratos y pocas
/// horas, lo que parece moverse junto es en parte casualidad.
const SUELO: f64 = 1.0;
/// Un cambio mayor en una hora es un dato roto.
pub(crate) const SALTO: f64 = 0.5;
/// El peor salto que se le supone a un contrato en un cierre: ocho por ciento y seis veces lo que se mueve en una hora, y la
/// mitad más. De 4.273 casos en 40 cierres, en dos horas uno pasó de lo primero y ninguno de lo segundo.
const PEOR_SALTO: [f64; 2] = [0.12, 9.0];
/// La parte de la cuenta que se puede llevar un salto así en un solo contrato, si no se pide otra.
pub const QUITA: f64 = 0.09;
/// De lo que se negocia de un contrato en un día, la parte que se lleva como mucho.
pub const DE_SU_DINERO: f64 = 0.002;
/// Lo que se mueve en una hora un contrato corriente.
const CORRIENTE: f64 = 0.006;
/// Lo que vuelve en una hora cada desviación apartada, en desviaciones: de 915.000 casos en catorce cierres.
const VUELVE: f64 = 0.367;
/// Lo que se va a mover uno en la hora que viene, al cuadrado y en desviaciones de siempre: algo, la mitad de lo que se está
/// moviendo, y tanto por cada desviación apartada, que esto ya es sólo suyo.
const SE_MOVERA: [f64; 3] = [0.02, 0.5, 1.6];
/// Lo que cuesta cambiar de contrato, en desviaciones: algo, y más cuanto más se mueve, que la orden que espera se llena
/// cuando el precio va mal.
const CAMBIAR: [f64; 2] = [0.02, 0.08];
/// La parte de la cuenta que ocupa el margen de lo que se quiere llevar, si no se dice otra. El programa no pasa de una décima
/// más, ni de 0,95: es el sitio para cambiar unos por otros.
pub const GARANTIA: f64 = 0.7;
/// Las veces con las que la cartera va entera cuando nadie le pone tope: con la mitad, la mitad de todo.
const ENTERA: f64 = 14.0;

/// Un contrato en una rejilla horaria común. La última posición es la última vela cerrada; `NaN` donde no hay dato.
#[derive(Clone, Copy, Debug)]
pub struct Serie<'a> {
    pub cierre: &'a [f64],
    pub dinero: &'a [f64],
    /// Si se puede operar. Los que no, ayudan igual a saber qué se mueve junto.
    pub se_opera: bool,
}

/// Nueva York va cinco horas por detrás de la hora universal, y cuatro en verano, de marzo a noviembre. Los dos cambios caen
/// de madrugada en domingo, con la bolsa cerrada.
fn verano(ms: u64) -> bool {
    let dia = ms / DIA_MS;
    let (_, mes, d) = fecha(dia);
    let domingo = d as i64 - ((dia + 4) % 7) as i64; // qué día del mes fue el último domingo
    match mes {
        3 => domingo >= 8,
        11 => domingo < 1,
        _ => (4..11).contains(&mes),
    }
}

/// El día de bolsa empieza a las 20:00 de la víspera.
fn dia_de_bolsa(ms: u64) -> u64 {
    (ms - if verano(ms) { 0 } else { HORA_MS }) / DIA_MS
}

/// El minuto del día en Nueva York.
pub(crate) fn en_nueva_york(ms: u64) -> u64 {
    (ms - if verano(ms) { 4 } else { 5 } * HORA_MS) % DIA_MS / MINUTO_MS
}

/// Mes y día del domingo de Pascua (algoritmo gregoriano anónimo).
fn pascua(ano: u64) -> (u64, u64) {
    let (a, b, c) = (ano % 19, ano / 100, ano % 100);
    let h = (19 * a + b - b / 4 - (b - (b + 8) / 25 + 1) / 3 + 15) % 30;
    let l = (32 + 2 * (b % 4) + 2 * (c / 4) - h - c % 4) % 7;
    let x = h + l + 114 - 7 * ((a + 11 * h + 22 * l) / 451);
    (x / 31, x % 31 + 1)
}

/// Fiestas de la bolsa de Nueva York, o sólo las que lo son `de_todos` los mercados. Las de fecha fija se guardan el
/// viernes si caen en sábado, menos Año Nuevo, y el lunes si caen en domingo.
fn fiesta(dia: u64, de_todos: bool) -> bool {
    let (ano, mes, d) = fecha(dia);
    let semana = (dia + 3) % 7; // lunes es 0
    let fija = |f| {
        let (_, m1, d1) = fecha(dia + 1);
        let (_, m0, d0) = fecha(dia - 1);
        (mes, d) == f || semana == 0 && (m0, d0) == f || semana == 4 && (m1, d1) == f && f != (1, 1)
    };
    let (_, m2, d2) = fecha(dia + 2);
    let siempre = fija((1, 1)) || fija((12, 25)) || semana == 4 && (m2, d2) == pascua(ano);
    let de_la_bolsa = fija((6, 19))
        || fija((7, 4))
        || semana == 3 && mes == 11 && (22..=28).contains(&d)
        || semana == 0
            && match mes {
                1 | 2 => (15..=21).contains(&d),
                5 => d >= 25,
                9 => d <= 7,
                _ => false,
            };
    siempre || de_la_bolsa && !de_todos
}

/// ¿Cierra Nueva York ese día a la una? El viernes de Acción de Gracias, y las vísperas de Navidad y del 4 de julio, si se trabaja.
pub(crate) fn media_sesion(ms: u64) -> bool {
    let dia = dia_de_bolsa(ms);
    let (_, mes, d) = fecha(dia);
    let gracias = mes == 11 && (dia + 3) % 7 == 4 && (23..=29).contains(&d);
    !cerrada(ms) && (gracias || matches!((mes, d), (7, 3) | (12, 24)))
}

/// ¿Está cerrada la bolsa de Nueva York a esa hora?
pub fn cerrada(ms: u64) -> bool {
    let dia = dia_de_bolsa(ms);
    (dia + 3) % 7 >= 5 || fiesta(dia, false)
}

/// ¿Está cerrado a esa hora también el mercado de futuros o el de divisas, que vuelven unas horas `antes` que la bolsa y
/// abren en casi todas sus fiestas? Mientras lo está, tampoco nadie sabe cuánto valen el oro o el petróleo.
pub fn cerrados_todos(ms: u64, antes: u64) -> bool {
    let dia = dia_de_bolsa(ms + antes * HORA_MS);
    (dia + 3) % 7 >= 5 || fiesta(dia, true)
}

/// Velas de una hora que lleva cerrada la bolsa, contando la que empieza en `vela_ms`: 0 si está abierta.
fn cierre(vela_ms: u64) -> usize {
    (0..HORAS as u64)
        .take_while(|k| cerrada(vela_ms - k * HORA_MS))
        .count()
}

/// Cambio de cada hora, el último al final. Sin dato, o con un salto imposible, `NaN`.
pub(crate) fn cambios(cierre: &[f64]) -> Vec<f64> {
    (cierre.windows(2))
        .map(|w| (w[1] / w[0]).ln())
        .map(|r| if r.abs() <= SALTO { r } else { f64::NAN })
        .collect()
}

/// Un contrato que cuenta: cuál es, cuánto se mueve en una hora y sus cambios de antes del cierre, en desviaciones.
pub(crate) struct Dentro {
    i: usize,
    desvio: f64,
    mueve: f64,
    antes: Vec<f64>,
}

impl Dentro {
    pub(crate) fn mira(i: usize, cambios: &[f64], dinero: &[f64]) -> Option<Self> {
        let con_dato = cambios.iter().filter(|r| r.is_finite()).count();
        let r: Vec<_> = (cambios.iter())
            .map(|r| if r.is_finite() { *r } else { 0.0 })
            .collect();
        let media = r.iter().sum::<f64>() / ANTES as f64;
        let desvio = (r.iter().map(|x| (x - media).powi(2)).sum::<f64>() / ANTES as f64).sqrt();
        let semana = dinero[dinero.len() - SEMANA..].iter();
        let mueve = semana.filter(|x| x.is_finite()).sum::<f64>() / 7.0;
        let sirve = cambios.last().is_some_and(|r| r.is_finite())
            && con_dato >= CON_DATO
            && desvio > 2e-4
            && mueve >= DINERO;
        sirve.then(|| Self {
            i,
            desvio,
            mueve,
            antes: r.iter().map(|x| (x - media) / desvio).collect(),
        })
    }
}

/// La inversa de una matriz simétrica definida positiva de `n` por `n`, por filas. No hace falta cambiar filas de sitio.
fn inversa(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for k in 0..n {
        let pivote = std::mem::replace(&mut a[k * n + k], 1.0);
        a[k * n..][..n].iter_mut().for_each(|x| *x /= pivote);
        let fila = a[k * n..][..n].to_vec();
        for i in (0..n).filter(|i| *i != k) {
            let veces = std::mem::replace(&mut a[i * n + k], 0.0);
            (a[i * n..][..n].iter_mut().zip(&fila)).for_each(|(x, f)| *x -= veces * f);
        }
    }
    a
}

/// Un contrato que cuenta.
#[derive(Clone)]
pub(crate) struct Contado {
    pub(crate) i: usize,
    /// Lo que se mueve en una hora.
    pub(crate) desvio: f64,
    /// Lo que se mueve cuando la media de todos se mueve uno.
    pub(crate) con_todos: f64,
    /// Dólares al día.
    pub(crate) mueve: f64,
    pub(crate) se_opera: bool,
}

/// Los que cuentan, y lo que lleva lo que se ha movido cada uno a lo que se ha apartado de los demás, por filas. `suelo`, el
/// ruido que se supone en cada uno además del que se ve. `None` si no hay bastantes.
pub(crate) fn reparto(
    dentro: &[Dentro],
    series: &[Serie],
    suelo: f64,
) -> Option<(Vec<Contado>, Vec<f64>)> {
    let n = dentro.len();
    if n < CONTRATOS {
        return None;
    }
    let producto = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut juntos: Vec<f64> = (dentro.iter())
        .flat_map(|a| (dentro.iter()).map(|b| producto(&a.antes, &b.antes) / ANTES as f64))
        .collect();
    let con_todos: Vec<_> = (dentro.iter().zip(juntos.chunks_exact(n)))
        .map(|(d, fila)| {
            let suma: f64 = fila.iter().zip(dentro).map(|(x, d)| x * d.desvio).sum();
            d.desvio * suma
        })
        .collect();
    let media = con_todos.iter().sum::<f64>() / n as f64;
    if media <= 0.0 {
        return None;
    }
    juntos.iter_mut().step_by(n + 1).for_each(|x| *x += suelo);
    let contados = (dentro.iter().zip(con_todos))
        .map(|(d, con_todos)| Contado {
            i: d.i,
            desvio: d.desvio,
            con_todos: con_todos / media,
            mueve: d.mueve,
            se_opera: series[d.i].se_opera,
        })
        .collect();
    Some((contados, inversa(juntos, n)))
}

/// Cuánto se mueven a la vez, de −1 a 1 y por filas.
pub(crate) fn juntos(dentro: &[Dentro]) -> Vec<f32> {
    let junto = |a: &Dentro, b: &Dentro| {
        let suma: f64 = a.antes.iter().zip(&b.antes).map(|(a, b)| a * b).sum();
        (suma / ANTES as f64) as f32
    };
    (dentro.iter())
        .flat_map(|a| dentro.iter().map(move |b| junto(a, b)))
        .collect()
}

/// De cada uno, los que se mueven con él aparte de lo que hacen todos, con lo que pesa cada uno: el cuadrado de cuánto van a la vez,
/// si pasa de `desde`. Lo que pesan suma uno.
pub(crate) fn parecidos(
    dentro: &[Dentro],
    contratos: &[Contado],
    desde: f64,
) -> Vec<Vec<(usize, f64)>> {
    let n = dentro.len() as f64;
    let todos: Vec<f64> = (0..ANTES)
        .map(|t| dentro.iter().map(|d| d.antes[t] * d.desvio).sum::<f64>() / n)
        .collect();
    let aparte: Vec<Vec<f64>> = (dentro.iter().zip(contratos))
        .map(|(d, c)| {
            let va = |(z, m): (&f64, &f64)| z - c.con_todos * m / d.desvio;
            let r: Vec<_> = d.antes.iter().zip(&todos).map(va).collect();
            let largo = r.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            r.into_iter().map(|x| x / largo).collect()
        })
        .collect();
    (aparte.iter().enumerate())
        .map(|(i, a)| {
            let junto = |b: &Vec<f64>| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let mut suyos: Vec<_> = (aparte.iter().enumerate())
                .filter(|(k, _)| *k != i)
                .map(|(k, b)| (k, junto(b)))
                .filter(|(_, x)| *x > desde)
                .map(|(k, x)| (k, x * x))
                .collect();
            let suma: f64 = suyos.iter().map(|(_, x)| x).sum();
            suyos.iter_mut().for_each(|(_, x)| *x /= suma);
            suyos
        })
        .collect()
}

/// Lo que cuenta un dólar de cada uno para saber a qué lado va la cartera: uno, y también lo que se mueve.
pub(crate) fn cuentas(series: usize, contratos: &[Contado]) -> [Vec<f64>; 2] {
    let mut mueve = vec![1.0; series];
    contratos.iter().for_each(|c| mueve[c.i] = c.con_todos);
    [vec![1.0; series], mueve]
}

/// Si de golpe se llenaran todas las órdenes de un lado, la cartera no puede quedar más inclinada que [`DE_GOLPE`]: de los que
/// `entran`, del que más convence al que menos, los últimos esperan.
pub(crate) fn con_tope(salida: &mut [f64], entran: &[usize], lleva: &[f64], contratos: &[Contado]) {
    for (cuenta, lado) in
        (cuentas(salida.len(), contratos).iter()).flat_map(|c| [(c, 1.0), (c, -1.0)])
    {
        // Al que ya está de ese lado sólo se le pone orden si le falta bastante: el que se llenó a medias sigue en el
        // libro. Los que salen o se dan la vuelta también inclinan, y el que ya no se opera, porque abrió antes, sale
        let mueve = |i: usize| {
            let meta = if salida[i].is_nan() { 0.0 } else { salida[i] };
            let falta = meta - lleva[i];
            match meta * lleva[i] > 0.0 && falta.abs() < ORDEN {
                true => 0.0,
                false => (falta * cuenta[i] * lado).max(0.0),
            }
        };
        let ordenes: f64 = (0..salida.len()).map(mueve).sum();
        let va: f64 = lleva.iter().zip(cuenta).map(|(l, x)| l * x).sum();
        let mut inclinaria = va * lado + ordenes;
        for i in entran.iter().rev() {
            let suma = salida[*i] * cuenta[*i] * lado;
            if suma > 0.0 && salida[*i] * lleva[*i] <= 0.0 && inclinaria > DE_GOLPE + 1e-9 {
                salida[*i] = 0.0;
                inclinaria -= suma;
            }
        }
    }
}

/// Un cierre de la bolsa tal como está al acabar una vela.
#[derive(Clone)]
pub struct Foto {
    series: usize,
    contratos: Vec<Contado>,
    /// El precio de cada uno al empezar y al acabar cada hora de las que cuentan.
    cierres: Vec<Vec<f64>>,
    /// Lleva lo que se ha movido cada uno a lo que se ha apartado de los demás. Por filas.
    filtro: Vec<f64>,
    /// Cuándo empieza la primera de las horas que cuentan.
    empieza: u64,
    /// Cuándo cerró la bolsa y cuándo vuelve.
    cerro: u64,
    vuelve: u64,
    /// Lo que da [`Foto::por_volver`], si ya está calculado: quien prueba muchas maneras de repartir con lo mismo no lo
    /// repite.
    pub dicho: Option<Vec<f64>>,
    /// Lo mismo, con lo que se está moviendo cada uno.
    pub ahora: Option<Ahora>,
    /// Cuánto se movían a la vez antes del cierre, de −1 a 1, por filas.
    juntos: Vec<f32>,
}

/// Lo que se decide en un momento, en partes del total y en el orden de las series.
#[derive(Clone, Debug)]
pub struct Decision {
    /// Lo que debe haber de cada uno. `NaN` en los que no se operan.
    pub pesos: Vec<f64>,
    /// Los que entran o suben, de lo que más convence a lo que menos.
    pub orden: Vec<usize>,
    /// Lo que hay que soltar ya, cruzando el libro, con el signo de lo que se lleva. Casi siempre, nada.
    pub ya: Vec<f64>,
}

/// Con qué se reparte cuando cada contrato lleva lo suyo, y no todos lo mismo.
#[derive(Clone, Debug)]
pub struct Reparto {
    /// Dólares de la cuenta.
    pub cuenta: f64,
    /// Lo que se pone entre todos, en veces la cuenta: el total del que son parte los pesos.
    pub veces: f64,
    /// Lo que tiene que estar más apartado uno para entrar, y menos uno de dentro para salir, en desviaciones.
    pub margen: f64,
    /// La certeza que hay que pasar para llevar algo, cero o más. Con cero, el total se llena casi siempre.
    pub exige: f64,
    /// Lo más que se pone en un contrato, en partes de la cuenta, por poco que se mueva. Es lo que quitaría uno que se
    /// doblara: una compra de la empresa, anunciada en fin de semana, no sale en lo que se ha movido antes.
    pub en_uno: f64,
    /// La parte de la cuenta que se puede llevar el peor salto de uno. Lo normal, [`QUITA`].
    pub quita: f64,
    /// De lo que se negocia de un contrato en un día, la parte que se lleva como mucho. Lo normal, [`DE_SU_DINERO`].
    pub suyo: f64,
    /// Con la bolsa abierta, los puntos básicos en contra con que se suelta lo que se lleva, y los que se piden, además de tantas
    /// veces la nota, para venderlo con ganancia. Con cero no se pone a la venta.
    pub contra: f64,
    pub gana: f64,
    pub por_nota: f64,
    /// Con la bolsa abierta, lo que tiene que faltarle a uno para completarlo, en partes de su tope.
    pub a_medias: f64,
    /// Con la bolsa abierta, los minutos antes de que abra Nueva York en que ya no entra ninguno. Lo normal, 30.
    pub antes: u64,
    /// Con Nueva York abierta y lejos de la campana, los puntos básicos que tiene que prometer uno para entrar. Lo normal, nada: no
    /// entra ninguno.
    pub con_ella: Option<f64>,
    /// Lo más que se inclina hacia un lado, en partes del total. Lo normal, [`DE_GOLPE`].
    pub inclina: f64,
    /// La parte de la cuenta que se puede llevar en una hora que todo se mueva a la vez. Con ello, la cartera se inclina menos
    /// cuanto más se mueve el conjunto, y lo que sobra se suelta. Sin ello, no más que `inclina`.
    pub suelta: Option<f64>,
    /// Con ello se mira a todos a la vez y la palanca sale sola: [`cartera_junta`]. Es lo que pesa el riesgo contra la
    /// ganancia.
    pub aversion: Option<f64>,
    /// Con `aversion`, el total no se queda en `veces`: llega hasta donde den el riesgo y el margen que pide Binance por cada
    /// contrato. Entonces `veces` sólo dice qué parte de esa cartera se lleva, y con catorce va entera.
    pub sin_tope: bool,
    /// Aun con `sin_tope`, lo más que se lleva entre todos si el programa tiene uno, en veces la cuenta. Quien reparte tiene que
    /// saberlo: si no, pide más de lo que se le va a dejar y se queda con lo que llegue primero.
    pub entre_todos: Option<f64>,
    /// La parte de la cuenta que ocupa el margen de lo que se quiere llevar. Lo normal, [`GARANTIA`].
    pub garantia: f64,
    /// Con la bolsa abierta y `aversion`, cuánto se cree de lo aprendido sobre lo que cuesta cambiar, de cero a uno. Con cero, lo
    /// de siempre: algo fijo y algo de lo que se mueve cada uno.
    pub coste: f64,
    /// Con la bolsa abierta y `aversion`, cuánto se cree de lo que siguen la acción y los contratos parecidos: [`Espera::sigue`]. De
    /// cero a uno.
    ///
    /// [`Espera::sigue`]: crate::bolsa_abierta::Espera::sigue
    pub sigue: f64,
    /// Los dólares que deja llevar Binance de cada uno por cada uno de margen. Sólo hacen falta con `aversion`.
    pub palancas: Vec<f64>,
    /// Grupos con los índices de esta foto.
    pub familias: Vec<Vec<Miembro>>,
}

/// El lote y el mínimo de una orden, en partes del total. El signo es −1 para los inversos.
#[derive(Clone, Copy, Debug)]
pub struct Miembro {
    pub i: usize,
    pub signo: f64,
    pub lote: f64,
    pub minimo: f64,
}

#[derive(Default)]
pub(crate) struct Cupos {
    por_serie: Vec<Option<(Miembro, usize, f64)>>,
    libres: Vec<[f64; 2]>,
}

impl Cupos {
    fn lado(&self, i: usize, peso: f64) -> Option<(Miembro, usize, f64, usize)> {
        let &(m, grupo, tope) = self.por_serie.get(i)?.as_ref()?;
        let peso = peso * m.signo;
        Some((m, grupo, tope, usize::from(peso < 0.0)))
    }

    pub(crate) fn limita(&self, i: usize, pide: f64, hay: f64) -> f64 {
        let Some((m, grupo, tope, lado)) = self.lado(i, pide) else {
            return pide;
        };
        // Al completar, la mesa descarta menos de lote y medio.
        let mut cabe = pide.abs().min(self.libres[grupo][lado].max(0.0) * tope);
        if m.lote > 0.0 {
            cabe = cabe.min((cabe / m.lote + 1e-9).floor() * m.lote);
        }
        if cabe < m.minimo || (pide * hay > 0.0 && cabe < 1.5 * m.lote) {
            return 0.0;
        }
        pide.signum() * cabe
    }

    // Una orden pendiente nunca libera cupo en el otro sentido.
    pub(crate) fn reserva(&mut self, i: usize, peso: f64) {
        if let Some((_, grupo, tope, lado)) = self.lado(i, peso) {
            self.libres[grupo][lado] -= peso.abs() / tope;
        }
    }
}

impl Contado {
    pub(crate) fn salto(&self) -> f64 {
        PEOR_SALTO[0] + PEOR_SALTO[1] * self.desvio
    }
}

impl Reparto {
    pub(crate) fn cupos(&self, contratos: &[Contado], lleva: &[f64]) -> Cupos {
        match self.familias.is_empty() {
            true => Cupos::default(),
            false => self.cupos_con(&self.topes(lleva.len(), contratos), lleva),
        }
    }

    fn cupos_con(&self, topes: &[f64], lleva: &[f64]) -> Cupos {
        let mut cupos = Cupos::default();
        cupos.por_serie.resize(lleva.len(), None);
        for (grupo, miembros) in self.familias.iter().enumerate() {
            let mut neto = 0.0;
            for &m in miembros {
                let i = m.i;
                let Some(&tope) = topes.get(i).filter(|t| t.is_finite() && **t > 0.0) else {
                    if lleva.get(i) != Some(&0.0) {
                        neto = f64::NAN;
                    }
                    continue;
                };
                neto += m.signo * lleva[i] / tope;
                cupos.por_serie[i] = Some((m, grupo, tope));
            }
            cupos.libres.push(if neto.is_finite() {
                [1.0 - neto, 1.0 + neto]
            } else {
                [0.0; 2]
            });
        }
        cupos
    }

    /// Dos repartos hechos sobre lo mismo, ya juntos: lo de cada familia vuelve a caber en su cupo, que cada uno gastó
    /// entero. `topes`, lo que puede llevar cada contrato, y `espera`, si lo que se lleva de él espera en el libro a
    /// venderse. Lo que sale o puede salir cuenta, y lo que entra se recorta en ese `orden`.
    pub fn en_familia(
        &self,
        topes: &[f64],
        lleva: &[f64],
        espera: &[bool],
        pesos: &mut [f64],
        orden: &[usize],
    ) {
        let queda = |hay: f64, p: f64| match p * hay > 0.0 {
            true => hay.signum() * p.abs().min(hay.abs()),
            false => 0.0,
        };
        let mut cupos = self.cupos_con(topes, lleva);
        for (i, p) in pesos.iter().enumerate().filter(|(_, p)| p.is_finite()) {
            let fin = if espera[i] { 0.0 } else { queda(lleva[i], *p) };
            cupos.reserva(i, fin - lleva[i]);
        }
        for &i in orden {
            let hay = queda(lleva[i], pesos[i]);
            let entra = pesos[i] - hay;
            if entra.is_finite() && entra != 0.0 {
                let cabe = cupos.limita(i, entra, lleva[i]);
                cupos.reserva(i, cabe);
                pesos[i] = hay + cabe;
            }
        }
    }

    /// La parte del total que puede llevar un contrato: la que en su peor salto quita `quita` de la cuenta, sin pasar de lo
    /// que se puede comprar y vender de él.
    /// Los dólares que se pueden llevar del contrato `i` por cada uno de margen. Que el total no pase de las veces que se piden
    /// es como si Binance no dejara más que eso.
    pub(crate) fn palanca(&self, i: usize) -> f64 {
        let caben = self.veces / self.garantia;
        let deja = |p: &f64| match self.sin_tope {
            true => {
                let mas = self.entre_todos.unwrap_or(f64::INFINITY);
                (p * self.veces / ENTERA).min(mas / self.garantia)
            }
            false => p.min(caben),
        };
        self.palancas.get(i).map_or(caben, deja).max(1.0)
    }

    pub(crate) fn tope(&self, c: &Contado) -> f64 {
        (self.quita / c.salto())
            .min(self.suyo * c.mueve / self.cuenta)
            .min(self.en_uno)
            / self.veces
    }

    /// Lo que puede llevar cada uno, en partes del total y en el orden de las series. `NaN` en los que no cuentan o no se operan.
    pub(crate) fn topes(&self, series: usize, contratos: &[Contado]) -> Vec<f64> {
        let mut topes = vec![f64::NAN; series];
        for c in contratos.iter().filter(|c| c.se_opera) {
            topes[c.i] = self.tope(c);
        }
        topes
    }
}

/// Lo que valía cada uno en un momento, en el orden de las series. `NaN` si no se sabe.
pub struct Vistos {
    pub ms: u64,
    pub precios: Vec<f64>,
}

/// La foto al acabar la vela que empezó en `vela_ms`, para la hora que viene. `None` si en esa hora la bolsa está
/// abierta o si no hay contratos bastantes.
pub fn foto(series: &[Serie], vela_ms: u64) -> Option<Foto> {
    let van = cierre(vela_ms + HORA_MS).checked_sub(1)?;
    let empieza = HORAS.checked_sub(van + ANTES + 1)?;
    if (series.iter()).any(|s| s.cierre.len() != HORAS || s.dinero.len() != HORAS) {
        return None;
    }
    let cambios: Vec<_> = series
        .iter()
        .map(|s| cambios(&s.cierre[empieza..]))
        .collect();
    let dentro: Vec<_> = (series.iter().zip(&cambios).enumerate())
        .filter_map(|(i, (s, r))| Dentro::mira(i, &r[..ANTES], &s.dinero[..HORAS - van]))
        .collect();
    let (contratos, filtro) = reparto(&dentro, series, SUELO)?;
    let cuentan = van.min(ATRAS);
    let cierres = (contratos.iter())
        .map(|c| series[c.i].cierre[HORAS - 1 - cuentan..].to_vec())
        .collect();
    Some(Foto {
        series: series.len(),
        contratos,
        cierres,
        filtro,
        empieza: vela_ms + HORA_MS - cuentan as u64 * HORA_MS,
        cerro: vela_ms + HORA_MS - van as u64 * HORA_MS,
        vuelve: (2..)
            .map(|h| vela_ms + h * HORA_MS)
            .find(|ms| !cerrada(*ms))?,
        dicho: None,
        ahora: None,
        juntos: juntos(&dentro),
    })
}

/// Cuánto pesa lo que se movió hace un rato.
#[derive(Clone, Copy)]
enum Memoria {
    /// (1 + u / [`CODO`]) elevado a −[`CAIDA`].
    Ley,
    /// La mitad cada tantos minutos.
    Mitad(f64),
}

impl Memoria {
    /// Lo que suma el peso de los últimos `u` minutos.
    fn acumula(self, u: f64) -> f64 {
        match self {
            Self::Ley => CODO / (1.0 - CAIDA) * (1.0 + u / CODO).powf(1.0 - CAIDA),
            Self::Mitad(cada) => {
                let queda = 0.5f64.powf(1.0 / cada);
                (1.0 - queda.powf(u)) / (1.0 - queda)
            }
        }
    }

    /// Lo que se apartaría de media, con esos pesos, quien se moviera una desviación por minuto durante mucho rato: con
    /// la ley, [`ATRAS`] horas.
    fn entero(self) -> f64 {
        match self {
            Self::Ley => {
                let (u, x) = ((ATRAS * 60) as f64, 1.0 - 2.0 * CAIDA);
                (CODO / x * ((1.0 + u / CODO).powf(x) - 1.0)).sqrt()
            }
            Self::Mitad(cada) => (1.0 - 0.25f64.powf(1.0 / cada)).sqrt().recip(),
        }
    }
}

/// Lo aprendido de los cierres pasados: cuánto vuelve cada susto, según lo que se sabe en ese minuto.
#[derive(Clone, Debug)]
pub struct Aprendido {
    /// Hasta cuándo ha mirado, en milisegundos.
    pub hasta: u64,
    bosque: Bosque,
}

impl Aprendido {
    /// Lee lo que escribe scripts/aprende_bolsa.py. `None` si está cortado, si es de otra versión o si un árbol no termina.
    pub fn lee(datos: &[u8]) -> Option<Self> {
        let mut l = Lector(datos);
        if &l.trae::<8>()? != b"BOLSA1\0\0" || l.u32()? != MEDIDAS {
            return None;
        }
        let hasta = u64::from_le_bytes(l.trae()?);
        let bosque = Bosque::lee(&mut l, MEDIDAS)?;
        l.0.is_empty().then_some(Self { hasta, bosque })
    }
}

/// Lo que se mueve cada uno cuando la media de todos se mueve uno, por su sitio en la foto. `NaN` en los que no cuentan.
pub(crate) fn con_todos(series: usize, contratos: &[Contado]) -> Vec<f64> {
    let mut mueve = vec![f64::NAN; series];
    (contratos.iter()).for_each(|c| mueve[c.i] = c.con_todos);
    mueve
}

impl Foto {
    pub fn saltos(&self) -> Vec<(usize, f64)> {
        self.contratos.iter().map(|c| (c.i, c.salto())).collect()
    }

    /// Lo que se ha movido cada uno en el cierre, en desviaciones, con cada memoria. Cada tramo pesa según lo que hace que
    /// pasó: horas enteras hasta donde empiezan los precios vistos, y después de uno a otro.
    fn movido(&self, vistos: &[Vistos], memorias: &[Memoria]) -> Option<Vec<Vec<f64>>> {
        let vistos = &vistos[vistos.partition_point(|v| v.ms <= self.empieza)..];
        let (primero, ahora) = (vistos.first()?.ms, vistos.last()?.ms);
        let hace = |ms: u64| (ahora - ms) as f64 / MINUTO_MS as f64;
        let velas = (self.cierres[0].len())
            .min((primero - 1 - self.empieza) as usize / HORA_MS as usize + 1);
        let tiempos: Vec<_> = (0..velas as u64)
            .map(|h| self.empieza + h * HORA_MS)
            .chain(vistos.iter().map(|v| v.ms))
            .map(hace)
            .collect();
        // Lo que ha cambiado en cada tramo. Sin dato, o con un salto imposible, es como si no se hubiera movido
        let cambia = |(c, cierres): (&Contado, &Vec<f64>)| -> Vec<f64> {
            let mut antes = cierres[0];
            let precios = cierres[1..velas].iter().copied();
            (precios.chain(vistos.iter().map(|v| v.precios[c.i])))
                .map(|p| {
                    let cambio = (p / antes).ln();
                    let vale = cambio.abs() <= SALTO;
                    if vale || antes.is_nan() {
                        antes = p;
                    }
                    if vale {
                        cambio
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let cambios: Vec<_> = (self.contratos.iter().zip(&self.cierres))
            .map(cambia)
            .collect();
        let con = |m: &Memoria| -> Vec<f64> {
            let pesan: Vec<_> = (tiempos.windows(2))
                .map(|t| (m.acumula(t[0]) - m.acumula(t[1])) / (t[0] - t[1]))
                .collect();
            let suma = |c: &Vec<f64>| c.iter().zip(&pesan).map(|(c, p)| c * p).sum::<f64>();
            (cambios.iter().zip(&self.contratos))
                .map(|(cambios, c)| suma(cambios) / (c.desvio / 60f64.sqrt() * m.entero()))
                .collect()
        };
        Some(memorias.iter().map(con).collect())
    }

    /// Lo que se ha apartado cada uno de lo que dicen los demás, en desviaciones: arriba, se ha pasado.
    fn apartado(&self, movido: &[f64]) -> Vec<f64> {
        let filas = self.filtro.chunks_exact(self.contratos.len());
        let suma = |fila: &[f64]| fila.iter().zip(movido).map(|(f, m)| f * m).sum();
        filas.map(suma).collect()
    }

    /// Lo que miran los árboles de cada uno.
    fn medidas(&self, vistos: &[Vistos]) -> Option<Vec<[f64; MEDIDAS]>> {
        let mut memorias = MITADES.map(Memoria::Mitad).to_vec();
        memorias.push(Memoria::Ley);
        let movido = self.movido(vistos, &memorias)?;
        let ruido: Vec<_> = movido.iter().map(|m| self.apartado(m)).collect();
        // Aprendieron con el primer minuto acabado a cero
        let ahora = vistos.last()?.ms - MINUTO_MS;
        let horas = |de: u64, a: u64| (a as f64 - de as f64) / HORA_MS as f64;
        let (van, faltan) = (horas(self.cerro, ahora), horas(ahora, self.vuelve));
        let de_uno = |(k, c): (usize, &Contado)| {
            [
                ruido[0][k],
                ruido[1][k],
                ruido[2][k],
                ruido[3][k],
                ruido[4][k],
                movido[2][k],
                movido[4][k],
                c.desvio.log10(),
                c.mueve.log10(),
                van,
                faltan,
                ruido[5][k],
            ]
        };
        Some(self.contratos.iter().enumerate().map(de_uno).collect())
    }

    /// Lo que cada uno de los que cuentan tiene por devolver, en la escala del ruido: arriba, va a bajar. Con la fórmula, lo
    /// que se ha apartado.
    pub fn por_volver(&self, vistos: &[Vistos], sabe: Option<&Aprendido>) -> Option<Vec<f64>> {
        if self.dicho.is_some() {
            return self.dicho.clone();
        }
        Some(match sabe {
            Some(sabe) => sabe.bosque.notas(&self.medidas(vistos)?),
            None => self.apartado(&self.movido(vistos, &[Memoria::Ley])?[0]),
        })
    }

    /// Parte del capital que debe haber ahora en cada contrato, con su signo. `vistos`, los precios que se han ido
    /// mirando en el cierre, del más viejo al de ahora. `lleva`, lo que hay de cada uno, en partes del total y con su signo.
    /// `llega`, si lo que le toca da para su orden más pequeña: el que no, no ocupa el sitio de otro. `tope`, la parte del
    /// total de cada uno: se llevan tantos como caben. `sabe`, lo aprendido, si se usa. `NaN` en los que no se operan. Cero
    /// también en el que tiene que esperar su turno para entrar.
    /// `None` si se opera en menos de seis.
    pub fn pesos(
        &self,
        vistos: &[Vistos],
        lleva: &[f64],
        llega: &[bool],
        tope: f64,
        sabe: Option<&Aprendido>,
    ) -> Option<Vec<f64>> {
        self.pesos_en_orden(vistos, lleva, llega, tope, sabe)
            .map(|p| p.0)
    }

    /// Los pesos y los índices por prioridad para aplicar el margen de la cuenta.
    pub fn pesos_en_orden(
        &self,
        vistos: &[Vistos],
        lleva: &[f64],
        llega: &[bool],
        tope: f64,
        sabe: Option<&Aprendido>,
    ) -> Option<(Vec<f64>, Vec<usize>)> {
        let casan = |n: usize| n == self.series;
        if !casan(lleva.len())
            || !casan(llega.len())
            || !vistos.iter().all(|v| casan(v.precios.len()))
        {
            return None;
        }
        let apartado = self.por_volver(vistos, sabe)?;
        let cuentas = cuentas(self.series, &self.contratos);
        let inclinadas = (cuentas.each_ref())
            .map(|cuenta| lleva.iter().zip(cuenta).map(|(l, x)| l * x).sum::<f64>());
        let mut opciones: Vec<_> = (self.contratos.iter().zip(apartado))
            .filter(|(c, _)| c.se_opera)
            .map(|(c, aparte)| {
                // Se compra lo que se ha quedado por debajo de lo que dicen los demás, y se vende lo que se ha pasado
                let quiere = -aparte.signum();
                let cargado = lleva[c.i] * quiere <= 0.0
                    && (cuentas.iter().zip(&inclinadas))
                        .any(|(x, va)| va * quiere * x[c.i].signum() >= INCLINADA);
                let entrar = match llega[c.i] && !cargado {
                    true => (aparte.abs() - CAMBIO, quiere),
                    false => (f64::NEG_INFINITY, 0.0),
                };
                let lado = lleva[c.i].signum();
                let seguir = (CAMBIO - aparte * lado, lado);
                let sigue = lleva[c.i] != 0.0 && seguir.0 >= entrar.0;
                (c.i, if sigue { seguir } else { entrar })
            })
            .collect();
        if opciones.len() < 6 {
            return None;
        }
        opciones.sort_by(|(_, a), (_, b)| b.0.total_cmp(&a.0));
        let caben = (1.0 / tope + 1e-9) as usize;
        let mut salida = vec![f64::NAN; self.series];
        for (puesto, (i, (puntos, lado))) in opciones.iter().enumerate() {
            let entra = puesto < caben && *puntos > 0.0;
            salida[*i] = if entra { lado * tope } else { 0.0 };
        }
        let orden: Vec<_> = opciones.iter().map(|(i, _)| *i).collect();
        con_tope(&mut salida, &orden, lleva, &self.contratos);
        Some((salida, orden))
    }

    /// Lo que puede llevar cada contrato, en partes del total. `NaN` en los que no cuentan o no se operan.
    pub fn topes(&self, reparto: &Reparto) -> Vec<f64> {
        reparto.topes(self.series, &self.contratos)
    }

    /// Lo que se mueve cada contrato cuando la media de todos se mueve uno. `NaN` en los que no cuentan.
    pub fn con_todos(&self) -> Vec<f64> {
        con_todos(self.series, &self.contratos)
    }

    /// Como [`Foto::pesos`], pero cada contrato lleva lo suyo: hasta su tope el que más se espera que gane, después el
    /// siguiente, y así hasta llenar el total. Lo que se espera que gane un dólar es lo que se ha apartado, en desviaciones,
    /// por la raíz de lo que se mueve. Lo que ya se lleva cuenta con el margen a favor, y lo que se añade, con el margen en
    /// contra. `llega`, si su tope da para su orden más pequeña. Los topes, en [`Foto::topes`].
    /// Devuelve también los índices de los aumentos por orden de certeza.
    pub fn pesos_por_riesgo(
        &self,
        vistos: &[Vistos],
        lleva: &[f64],
        llega: &[bool],
        reparto: &Reparto,
        sabe: Option<&Aprendido>,
    ) -> Option<(Vec<f64>, Vec<usize>)> {
        let d = self.decide(vistos, lleva, llega, reparto, sabe)?;
        Some((d.pesos, d.orden))
    }

    /// Lo de [`Foto::pesos_por_riesgo`], y lo que hay que soltar ya si se pide con `suelta`. Con `aversion`, en lugar de ir llenando el
    /// total con el que más convence se mira a todos a la vez.
    pub fn decide(
        &self,
        vistos: &[Vistos],
        lleva: &[f64],
        llega: &[bool],
        reparto: &Reparto,
        sabe: Option<&Aprendido>,
    ) -> Option<Decision> {
        let casan = |n: usize| n == self.series;
        if !casan(lleva.len())
            || !casan(llega.len())
            || !vistos.iter().all(|v| casan(v.precios.len()))
            || self.contratos.iter().filter(|c| c.se_opera).count() < 6
        {
            return None;
        }
        let apartado = self.por_volver(vistos, sabe)?;
        let hace_falta = reparto.suelta.is_some() || reparto.aversion.is_some();
        let ahora = hace_falta.then(|| self.se_mueve(vistos));
        // Moviéndose todo, la mitad de lo que se puede llevar: la otra mitad es para lo que tarde en salir
        let conjunto = ahora.as_ref().map_or(0.0, |a| a.conjunto);
        let inclinada = (reparto.suelta.filter(|_| conjunto > 0.0)).map_or(reparto.inclina, |f| {
            (reparto.inclina).min(0.5 * f / conjunto / reparto.veces)
        });
        let junta = ahora.as_ref().filter(|_| reparto.aversion.is_some());
        let como_estan = |a: &Ahora| self.como_estan(&apartado, &a.varia, lleva, llega, reparto);
        let (pesos, orden) = match junta {
            None => self.llena(&apartado, lleva, llega, reparto, inclinada),
            Some(a) => self.junta(&como_estan(a), lleva, reparto, inclinada)?,
        };
        let mut ya = vec![0.0; self.series];
        if let (Some(quita), Some(a)) = (reparto.suelta, &ahora) {
            let sale = cartera_junta::suelta(&como_estan(a), a.conjunto, quita);
            for (c, sale) in self.contratos.iter().zip(sale) {
                ya[c.i] = sale / reparto.veces;
            }
        }
        Some(Decision { pesos, orden, ya })
    }

    /// Lo que se está moviendo cada uno de los que cuentan, y todos a la vez.
    pub fn se_mueve(&self, vistos: &[Vistos]) -> Ahora {
        if let Some(ahora) = &self.ahora {
            return ahora.clone();
        }
        let mut m = self.movimiento();
        for v in vistos {
            m.apunta(v.ms, self.contratos.iter().map(|c| v.precios[c.i]));
        }
        m.ahora()
    }

    /// Para ir enseñándole los precios de los que cuentan, en el orden de [`Foto::cuentan`].
    pub fn movimiento(&self) -> Movimiento {
        Movimiento::nuevo(self.contratos.iter().map(|c| c.desvio).collect())
    }

    /// El sitio en las series de los que cuentan.
    pub fn cuentan(&self) -> impl Iterator<Item = usize> + '_ {
        self.contratos.iter().map(|c| c.i)
    }

    /// Los que cuentan, como los quiere [`cartera_junta`]: en veces la cuenta, y no en partes del total.
    fn como_estan(
        &self,
        apartado: &[f64],
        varia: &[f64],
        lleva: &[f64],
        llega: &[bool],
        reparto: &Reparto,
    ) -> Vec<cartera_junta::Contrato> {
        let [siempre, moviendose, apartada] = SE_MOVERA;
        let [fijo, segun] = CAMBIAR;
        (self.contratos.iter().zip(apartado).zip(varia))
            .map(|((c, aparte), varia)| cartera_junta::Contrato {
                gana: -aparte * VUELVE * c.desvio,
                mueve: c.desvio * (siempre + moviendose * varia).sqrt(),
                suyo: c.desvio * apartada.sqrt() * aparte.abs(),
                cuesta: [c.desvio * (fijo + segun * varia.sqrt()); 2],
                con_todos: c.con_todos,
                // El que no da para su orden más pequeña no entra, y si ya está dentro, sigue
                tope: match llega[c.i] {
                    true => reparto.tope(c),
                    false => reparto.tope(c).min(lleva[c.i].abs()),
                } * reparto.veces,
                palanca: reparto.palanca(c.i),
                lleva: lleva[c.i] * reparto.veces,
                sale: !c.se_opera,
            })
            .collect()
    }

    /// Todos a la vez. `inclinada`, en partes del total.
    fn junta(
        &self,
        contratos: &[cartera_junta::Contrato],
        lleva: &[f64],
        reparto: &Reparto,
        inclinada: f64,
    ) -> Option<(Vec<f64>, Vec<usize>)> {
        let limites = Limites {
            aversion: reparto.aversion?,
            margen: reparto.garantia,
            inclinada: inclinada * reparto.veces,
        };
        let cartera = cartera_junta::reparte(contratos, &self.juntos, &limites)?;
        let mut salida = vec![f64::NAN; self.series];
        let mut suben = Vec::new();
        let todos = self.contratos.iter().zip(&cartera.pesos);
        for ((c, peso), mejora) in todos.zip(&cartera.mejora).filter(|((c, _), _)| c.se_opera) {
            let peso = peso / reparto.veces;
            salida[c.i] = peso;
            if peso != lleva[c.i] && (peso - lleva[c.i]) * lleva[c.i] >= 0.0 {
                suben.push((c.i, *mejora));
            }
        }
        suben.sort_by(|a, b| b.1.total_cmp(&a.1));
        let orden: Vec<_> = suben.into_iter().map(|(i, _)| i).collect();
        if !reparto.familias.is_empty() {
            let nadie = vec![false; self.series];
            reparto.en_familia(&self.topes(reparto), lleva, &nadie, &mut salida, &orden);
        }
        Some((salida, orden))
    }

    #[cfg(test)]
    fn reparte(
        &self,
        apartado: &[f64],
        lleva: &[f64],
        llega: &[bool],
        reparto: &Reparto,
    ) -> (Vec<f64>, Vec<usize>) {
        self.llena(apartado, lleva, llega, reparto, reparto.inclina)
    }

    /// El reparto de [`Foto::pesos_por_riesgo`], con lo que se ha apartado cada contrato ya calculado. `inclinada`, lo que puede
    /// llegar a ir a un lado si de golpe se llenan todas sus órdenes, en partes del total.
    fn llena(
        &self,
        apartado: &[f64],
        lleva: &[f64],
        llega: &[bool],
        reparto: &Reparto,
        inclinada: f64,
    ) -> (Vec<f64>, Vec<usize>) {
        let mut mueve = vec![1.0; self.series];
        (self.contratos.iter()).for_each(|c| mueve[c.i] = c.con_todos);
        let cuentas = [vec![1.0; self.series], mueve];
        let inclinadas = (cuentas.each_ref())
            .map(|cuenta| lleva.iter().zip(cuenta).map(|(l, x)| l * x).sum::<f64>());
        let mut salida = vec![f64::NAN; self.series];
        // Dos tramos por contrato, con su certeza, su contrato, lo que ponen y si es nuevo: lo que ya lleva y lo que le cabe
        let mut tramos = Vec::with_capacity(2 * self.contratos.len());
        for (c, aparte) in (self.contratos.iter().zip(apartado)).filter(|(c, _)| c.se_opera) {
            salida[c.i] = 0.0;
            let (hay, quiere) = (lleva[c.i], -aparte.signum());
            let vale = (c.desvio / CORRIENTE).sqrt();
            if hay != 0.0 {
                let sigue = (reparto.margen - aparte * hay.signum()) * vale;
                tramos.push((sigue, c.i, hay, false));
            }
            let cargado = hay * quiere <= 0.0
                && (cuentas.iter().zip(&inclinadas)).any(|(x, va)| {
                    va * quiere * x[c.i].signum() >= INCLINADA * (inclinada / reparto.inclina)
                });
            let cabe = reparto.tope(c) - (hay * quiere).max(0.0);
            if llega[c.i] && !cargado && cabe > 0.0 {
                let entra = (aparte.abs() - reparto.margen) * vale;
                tramos.push((entra, c.i, quiere * cabe, true));
            }
        }
        tramos.retain(|(certeza, ..)| *certeza > reparto.exige);
        tramos.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut cupos = reparto.cupos(&self.contratos, lleva);
        if !reparto.familias.is_empty() {
            // Reservar también las posibles salidas, incluso al dar la vuelta.
            // Al recortar entradas sólo puede quedar más sitio para lo que ya se lleva.
            let mut sigue = vec![0.0; self.series];
            let mut resto = 1.0;
            for &(_, i, pone, nuevo) in &tramos {
                let parte = pone.abs().min(resto);
                if !nuevo {
                    sigue[i] = pone.signum() * parte;
                }
                resto -= parte;
            }
            for (i, p) in sigue.iter().enumerate() {
                cupos.reserva(i, p - lleva[i]);
            }
        }
        let mut queda: f64 = 1.0;
        for (_, i, pone, nuevo) in &tramos {
            let mut parte = pone.abs().min(queda);
            if *nuevo && !reparto.familias.is_empty() {
                parte = cupos.limita(*i, pone.signum() * parte, lleva[*i]).abs();
                cupos.reserva(*i, pone.signum() * parte);
            }
            salida[*i] += pone.signum() * parte;
            queda -= parte;
        }
        let topes = cuentas.iter().zip(&inclinadas);
        for ((cuenta, va), lado) in topes.flat_map(|t| [(t, 1.0), (t, -1.0)]) {
            // Lo mismo que en `pesos`: por menos de una orden no se cuenta, y el que ya no se opera sale
            let mueve = |i: usize| {
                let meta = if salida[i].is_nan() { 0.0 } else { salida[i] };
                let falta = meta - lleva[i];
                match meta * lleva[i] > 0.0 && falta.abs() < ORDEN {
                    true => 0.0,
                    false => (falta * cuenta[i] * lado).max(0.0),
                }
            };
            let mut inclinaria = va * lado + (0..self.series).map(mueve).sum::<f64>();
            for (_, i, ..) in tramos.iter().rev().filter(|t| t.3) {
                // Lo que se añade es lo que espera: el que ya estaba de ese lado se queda como estaba
                let estaba = if salida[*i] * lleva[*i] > 0.0 {
                    lleva[*i]
                } else {
                    0.0
                };
                let suma = (salida[*i] - estaba) * cuenta[*i] * lado;
                let se_pide = estaba == 0.0 || (salida[*i] - estaba).abs() >= ORDEN;
                if suma > 0.0 && se_pide && inclinaria > inclinada + 1e-9 {
                    salida[*i] = estaba;
                    inclinaria -= suma;
                }
            }
        }
        let orden = tramos.iter().filter(|t| t.3).map(|t| t.1).collect();
        (salida, orden)
    }
}

#[cfg(test)]
pub(crate) mod pruebas {
    use super::*;
    use crate::bosque::HOJA;

    fn dia(ano: u64, mes: u64, d: u64) -> u64 {
        (18_000..40_000)
            .find(|x| fecha(*x) == (ano, mes, d))
            .unwrap()
    }

    fn hora(ano: u64, mes: u64, d: u64, h: u64) -> u64 {
        dia(ano, mes, d) * DIA_MS + h * HORA_MS
    }

    #[test]
    fn las_fiestas_de_dos_anos() {
        let hay: Vec<_> = (dia(2026, 1, 1)..=dia(2027, 12, 31))
            .filter(|d| (d + 3) % 7 < 5 && fiesta(*d, false))
            .map(fecha)
            .collect();
        let son = [
            [
                (1, 1),
                (1, 19),
                (2, 16),
                (4, 3),
                (5, 25),
                (6, 19),
                (7, 3),
                (9, 7),
                (11, 26),
                (12, 25),
            ],
            // El 1 de enero de 2028 es sábado y no se guarda el viernes
            [
                (1, 1),
                (1, 18),
                (2, 15),
                (3, 26),
                (5, 31),
                (6, 18),
                (7, 5),
                (9, 6),
                (11, 25),
                (12, 24),
            ],
        ];
        let son: Vec<_> = (son.iter().zip(2026..))
            .flat_map(|(f, a)| f.iter().map(move |(m, d)| (a, *m, *d)))
            .collect();
        assert_eq!(hay, son);
    }

    /// Las que publica la bolsa: en 2027 el 3 de julio es sábado y el 24 de diciembre se guarda la Navidad.
    #[test]
    fn las_medias_sesiones_de_tres_anos() {
        let hay: Vec<_> = (dia(2026, 1, 1)..=dia(2028, 12, 31))
            .filter(|d| media_sesion(d * DIA_MS + 15 * HORA_MS))
            .map(fecha)
            .collect();
        let son = [
            (2026, 11, 27),
            (2026, 12, 24),
            (2027, 11, 26),
            (2028, 7, 3),
            (2028, 11, 24),
        ];
        assert_eq!(hay, son);
    }

    #[test]
    fn de_viernes_a_domingo_en_invierno_y_en_verano() {
        for (primera, horas) in [
            (hora(2026, 12, 19, 1), 48),
            (hora(2026, 7, 18, 0), 48),
            // Navidad en viernes, y el lunes del trabajo
            (hora(2026, 12, 25, 1), 72),
            (hora(2026, 9, 5, 0), 72),
            // Los dos cambios de hora
            (hora(2026, 10, 31, 0), 49),
            (hora(2027, 3, 13, 1), 47),
            // Una fiesta suelta
            (hora(2026, 11, 26, 1), 24),
        ] {
            assert_eq!((cierre(primera - HORA_MS), cierre(primera)), (0, 1));
            let ultima = primera + (horas as u64 - 1) * HORA_MS;
            assert_eq!((cierre(ultima), cierre(ultima + HORA_MS)), (horas, 0));
        }
    }

    const CONTRATOS_PRUEBA: usize = 24;

    /// Los mismos precios inventados que scripts/bolsa_cerrada_ref.py.
    pub(crate) fn inventa() -> Vec<Vec<f64>> {
        let mut x: u64 = 25_122_026;
        let mut azar = || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0 - 0.5
        };
        let mut precio: Vec<_> = (0..CONTRATOS_PRUEBA)
            .map(|i| 100.0 + 10.0 * i as f64)
            .collect();
        let mut cierres = vec![Vec::new(); CONTRATOS_PRUEBA];
        for _ in 0..HORAS {
            let comun = 0.01 * azar();
            for (i, p) in precio.iter_mut().enumerate() {
                let suyo = 0.004 * (1.0 + (i % 3) as f64) * azar();
                *p *= (comun * (1.0 + i as f64 / CONTRATOS_PRUEBA as f64) + suyo).exp();
                cierres[i].push(*p);
            }
        }
        cierres
    }

    fn retrata(
        cierres: &[Vec<f64>],
        vela_ms: u64,
        se_opera: impl Fn(usize) -> bool,
    ) -> Option<Foto> {
        let dinero = vec![1e6; HORAS];
        let series: Vec<_> = (cierres.iter().enumerate())
            .map(|(i, c)| Serie {
                cierre: c,
                dinero: &dinero,
                se_opera: se_opera(i),
            })
            .collect();
        foto(&series, vela_ms)
    }

    fn ultimos(cierres: &[Vec<f64>]) -> Vec<f64> {
        cierres.iter().map(|c| c[HORAS - 1]).collect()
    }

    /// La vela que acaba justo cuando empieza el cierre de Navidad, que dura 72.
    fn vispera() -> u64 {
        hora(2026, 12, 25, 0)
    }

    /// Lo que valían `minutos` después de acabar esa vela, o antes si es negativo.
    fn vistos(vela: u64, minutos: i64, precios: &[f64]) -> Vistos {
        Vistos {
            ms: (vela + HORA_MS).strict_add_signed(minutos * MINUTO_MS as i64),
            precios: precios.to_vec(),
        }
    }

    const NADA: [f64; CONTRATOS_PRUEBA] = [0.0; CONTRATOS_PRUEBA];
    const TODOS: [bool; CONTRATOS_PRUEBA] = [true; CONTRATOS_PRUEBA];

    #[test]
    fn lo_mismo_que_la_referencia() {
        let cierres = inventa();
        let antes = |h: usize| -> Vec<f64> { cierres.iter().map(|c| c[HORAS - 1 - h]).collect() };
        let primero: Vec<_> = (antes(0).iter().enumerate())
            .map(|(i, p)| match i {
                i if i.is_multiple_of(2) => p * 1.01,
                i if i.is_multiple_of(5) => p * 0.995,
                _ => *p,
            })
            .collect();
        let ahora: Vec<_> = (primero.iter().enumerate())
            .map(|(i, p)| if i < 3 { p * 0.998 } else { *p })
            .collect();
        // Lo mismo a cada lado, y luego sólo el cuarto comprado con casi un tercio: no se compra nada más
        let pareja = [0.0, 0.125, -0.125, 0.06, 0.0, -0.06].repeat(4);
        let mut cargada = NADA.to_vec();
        cargada[3] = 0.3;
        for (van, precios, son, mira, lados) in [
            // Nada más cerrar ya se opera, sólo con lo de esos minutos
            (
                0,
                vec![(1, &primero), (7, &ahora)],
                [0.702168322, -0.467096151, 0.272797802, -0.438959344],
                [
                    -1.977380255,
                    -2.102364506,
                    -1.320704259,
                    -0.699099993,
                    -0.499057940,
                    -1.224875623,
                    -0.462463411,
                    -2.349713007,
                    7.380211242,
                    0.1,
                    71.9,
                    -0.601660602,
                ],
                [
                    [
                        0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
                    ],
                    [
                        -1, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    ],
                ],
            ),
            // Con precios vistos desde antes de la última vela, esa hora ya no hace falta
            (
                30,
                vec![
                    (-90, &antes(1)),
                    (-10, &antes(0)),
                    (4, &primero),
                    (5, &ahora),
                ],
                [0.467353946, -0.699057362, 0.395878302, -0.413979128],
                [
                    -1.859552623,
                    -2.227150803,
                    -1.663695417,
                    -0.438396287,
                    -0.101367523,
                    -1.191445306,
                    0.139132181,
                    -2.343302025,
                    7.380211242,
                    30.066666667,
                    41.933333333,
                    -0.296034425,
                ],
                [
                    [
                        0, 1, 0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 0, 0, -1, 1, 0, 0, 0, 1, -1, 0, 0, 0,
                    ],
                    [
                        0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    ],
                ],
            ),
            // Y en la última hora se sigue decidiendo igual
            (
                71,
                vec![(59, &ahora)],
                [0.369074173, -0.778730461, 0.569708117, -0.334764289],
                [
                    -0.607456085,
                    -1.025137111,
                    -1.311731085,
                    -0.459214866,
                    -0.099949230,
                    -0.995715457,
                    0.116522602,
                    -2.345489996,
                    7.380211242,
                    71.966666667,
                    0.033333333,
                    0.041556176,
                ],
                [
                    [
                        0, 1, -1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0,
                    ],
                    [
                        0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    ],
                ],
            ),
        ] {
            let vela = vispera() + van * HORA_MS;
            let f = retrata(&cierres, vela, |_| true).unwrap();
            let v: Vec<_> = (precios.iter()).map(|(m, p)| vistos(vela, *m, p)).collect();
            for (a, x) in f.por_volver(&v, None).unwrap().iter().zip(son) {
                assert!((a - x).abs() < 1e-8, "{van}: {a} {x}");
            }
            // Lo que miran los árboles, en el sexto
            for (x, y) in f.medidas(&v).unwrap()[5].iter().zip(mira) {
                assert!((x - y).abs() < 1e-8, "{van}: {x} {y}");
            }
            for (lleva, lados) in [&pareja, &cargada].into_iter().zip(lados) {
                let w = f.pesos(&v, lleva, &TODOS, 0.125, None).unwrap();
                assert_eq!(w, lados.map(|l| 0.125 * f64::from(l)), "{van}");
            }
        }
    }

    #[test]
    fn abierta_no_hay_foto_y_sin_datos_tampoco() {
        let c = inventa();
        assert!(retrata(&c, vispera() - HORA_MS, |_| true).is_none());
        assert!(retrata(&c, vispera() + 71 * HORA_MS, |_| true).is_some());
        assert!(retrata(&c, vispera() + 72 * HORA_MS, |_| true).is_none());
        // En un cierre se necesitan quince con datos
        let mut rotas = inventa();
        for c in &mut rotas[..10] {
            c[..400].fill(f64::NAN);
        }
        let vela = vispera() + HORA_MS;
        assert!(retrata(&rotas, vela, |_| true).is_none());
        // Con nueve menos, las que no traen datos no cuentan
        rotas[9] = inventa()[9].clone();
        let f = retrata(&rotas, vela, |_| true).unwrap();
        let pesos = |p: &[f64]| f.pesos(&[vistos(vela, 5, p)], &NADA, &TODOS, 0.05, None);
        let bien = ultimos(&rotas);
        let w = pesos(&bien).unwrap();
        assert!(w[..9].iter().all(|w| w.is_nan()) && w[9..].iter().all(|w| w.is_finite()));
        // Un precio que no llega es como si no se hubiera movido, y uno imposible, también
        let mut precios = bien.clone();
        precios[12] = f64::NAN;
        precios[13] *= 3.0;
        assert_eq!(pesos(&precios).unwrap()[9..], w[9..]);
        // Y si después vuelve, no se le cuenta dos veces
        let varios = [(5, &precios), (6, &bien)].map(|(m, p)| vistos(vela, m, p));
        let (a, b) = (
            f.por_volver(&varios, None).unwrap(),
            f.por_volver(&varios[1..], None).unwrap(),
        );
        assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3));
        // Sin precios de este cierre no se decide, ni con listas que no casan
        assert_eq!(f.pesos(&[], &NADA, &TODOS, 0.05, None), None);
        assert_eq!(
            f.pesos(&[vistos(vela, -180, &bien)], &NADA, &TODOS, 0.05, None),
            None
        );
        assert_eq!(pesos(&bien[1..]), None);
        assert_eq!(f.pesos(&varios, &NADA[1..], &TODOS, 0.05, None), None);
        assert_eq!(f.pesos(&varios, &NADA, &TODOS[1..], 0.05, None), None);
    }

    #[test]
    fn se_vende_el_que_se_ha_pasado_y_lo_comun_no_cuenta() {
        let (c, vela) = (inventa(), vispera() + 6 * HORA_MS);
        let f = retrata(&c, vela, |_| true).unwrap();
        let ver = |p: &[f64]| [vistos(vela, 1, &ultimos(&c)), vistos(vela, 5, p)];
        let aparte = |p: &[f64]| f.por_volver(&ver(p), None).unwrap();
        let antes = aparte(&ultimos(&c));
        let i = (0..CONTRATOS_PRUEBA)
            .min_by(|a, b| antes[*a].total_cmp(&antes[*b]))
            .unwrap();
        let mut precios = ultimos(&c);
        let lado = |p: &[f64]| f.pesos(&ver(p), &NADA, &TODOS, 0.05, None).unwrap()[i];
        assert_eq!(lado(&precios), 0.05);
        precios[i] *= 1.05;
        assert_eq!(lado(&precios), -0.05);
        // Todos a la vez, y más los que más se mueven con los demás: cambia poco. Lo mismo sólo en la mitad, mucho
        let cambia = |hasta: usize| -> f64 {
            let mut precios = ultimos(&c);
            for (i, p) in precios
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| i % 2 < hasta)
            {
                *p *= (0.01 * (1.0 + i as f64 / CONTRATOS_PRUEBA as f64)).exp();
            }
            (aparte(&precios).iter().zip(&antes))
                .map(|(a, b)| (a - b).abs())
                .sum()
        };
        assert!(cambia(2) < 0.25 * cambia(1), "{} {}", cambia(2), cambia(1));
    }

    /// Al dar la hora, la foto nueva con los mismos precios dice lo mismo que la vieja: no hay salto.
    #[test]
    fn al_cambiar_de_hora_no_salta() {
        let c = inventa();
        let vela = vispera() + 20 * HORA_MS;
        let corta: Vec<Vec<f64>> = (c.iter())
            .map(|c| [&[c[0]], &c[..HORAS - 1]].concat())
            .collect();
        let antes = retrata(&corta, vela - HORA_MS, |_| true).unwrap();
        let despues = retrata(&c, vela, |_| true).unwrap();
        // Los precios vistos en la última hora siguen valiendo en la siguiente
        let v: Vec<_> = [(-59, 1), (-30, 0), (-1, 0)]
            .map(|(m, h)| {
                let precios: Vec<_> = c.iter().map(|c| c[HORAS - 1 - h]).collect();
                vistos(vela, m, &precios)
            })
            .into();
        let (a, b) = (antes.por_volver(&v, None), despues.por_volver(&v, None));
        let salta: f64 = (a.unwrap().iter().zip(b.unwrap()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(salta < 0.05, "{salta}");
    }

    /// El caso que debe fallar: un precio visto en la hora en punto, o el primero del cierre, que divida por cero o cuente
    /// dos veces, y uno que falta y vuelve.
    #[test]
    fn en_punto_y_al_volver_se_cuenta_una_vez() {
        let c = inventa();
        let f = retrata(&c, vispera(), |_| true).unwrap();
        let justo = [vistos(vispera(), 0, &ultimos(&c))];
        assert_eq!(f.pesos(&justo, &NADA, &TODOS, 0.05, None), None);
        let vela = vispera() + 6 * HORA_MS;
        let f = retrata(&c, vela, |_| true).unwrap();
        let mut sube = ultimos(&c);
        sube[0] *= 1.01;
        let aparte = |v: &[(i64, &[f64])]| {
            let v: Vec<_> = v.iter().map(|(m, p)| vistos(vela, *m, p)).collect();
            f.por_volver(&v, None).unwrap()
        };
        let cerca = |a: Vec<f64>, b: Vec<f64>| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12);
        // En punto, lo que ya decía la vela, y un minuto después, lo mismo que sin haberlo visto
        let antes: Vec<_> = c.iter().map(|c| c[HORAS - 2]).collect();
        assert!(cerca(
            aparte(&[(0, &ultimos(&c)), (5, &sube)]),
            aparte(&[(-60, &antes), (0, &ultimos(&c)), (5, &sube)])
        ));
        let mut falta = ultimos(&c);
        falta[0] = f64::NAN;
        assert!(cerca(
            aparte(&[(5, &falta), (6, &sube)]),
            aparte(&[(5, &ultimos(&c)), (6, &sube)])
        ));
    }

    /// Lo mismo, hecho hace diez horas o hace cinco minutos. Y con un reinicio en medio apenas se nota.
    #[test]
    fn lo_reciente_pesa_mas() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let mueve = |desde: usize| {
            let mut c = c.clone();
            c[0][HORAS - desde..].iter_mut().for_each(|p| *p *= 1.01);
            c
        };
        let aparte = |c: &[Vec<f64>], v: &[(i64, f64)]| {
            let v: Vec<_> = (v.iter())
                .map(|(m, x)| {
                    let mut p = ultimos(c);
                    p[0] *= x;
                    vistos(vela, *m, &p)
                })
                .collect();
            retrata(c, vela, |_| true)
                .unwrap()
                .por_volver(&v, None)
                .unwrap()[0]
        };
        let nada = aparte(&c, &[(1, 1.0), (30, 1.0)]);
        let hace_poco = aparte(&c, &[(1, 1.0), (25, 1.0), (30, 1.01)]) - nada;
        let hace_mucho = aparte(&mueve(10), &[(1, 1.0), (30, 1.0)]) - nada;
        assert!(
            hace_mucho > 0.0 && hace_poco > 2.0 * hace_mucho,
            "{hace_poco} {hace_mucho}"
        );
        let sin_ver = aparte(&c, &[(30, 1.01)]) - nada;
        assert!(sin_ver > hace_mucho && sin_ver < hace_poco, "{sin_ver}");
    }

    /// El caso que debe fallar: dos que se cruzan por nada y se cambia de uno a otro cada minuto.
    #[test]
    fn para_entrar_hay_que_ganarle_el_sitio_a_otro() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let f = retrata(&c, vela, |_| true).unwrap();
        let v = [vistos(vela, 5, &ultimos(&c))];
        let aparte = f.por_volver(&v, None).unwrap();
        let mut orden: Vec<_> = (0..CONTRATOS_PRUEBA).collect();
        orden.sort_by(|a, b| aparte[*b].abs().total_cmp(&aparte[*a].abs()));
        let con = |son: &[usize]| {
            let mut lleva = NADA;
            (son.iter()).for_each(|i| lleva[*i] = -0.125 * aparte[*i].signum());
            lleva
        };
        let dentro = |lleva: &[f64], llega: &[bool]| -> Vec<usize> {
            let w = f.pesos(&v, lleva, llega, 0.125, None).unwrap();
            assert!(w.iter().all(|w| [0.0, 0.125].contains(&w.abs())));
            (orden.iter().copied()).filter(|i| w[*i] != 0.0).collect()
        };
        // Con siete dentro entra el octavo
        assert_eq!(dentro(&con(&orden[..7]), &TODOS), orden[..8]);
        // El noveno, si ya está dentro, se queda aunque el octavo le gane por poco. Si está del otro lado, no
        let (octavo, noveno) = (orden[7], orden[8]);
        let gana = aparte[octavo].abs() - aparte[noveno].abs();
        assert!(gana > 0.0 && gana < 2.0 * CAMBIO, "{gana}");
        let mut lleva = con(&orden[..7]);
        lleva[noveno] = -0.125 * aparte[noveno].signum();
        assert_eq!(dentro(&lleva, &TODOS), [&orden[..7], &[noveno]].concat());
        lleva[noveno] *= -1.0;
        assert_eq!(dentro(&lleva, &TODOS), orden[..8]);
        // Uno que no llega a su orden más pequeña no ocupa sitio: entra el noveno. Si ya está dentro, sigue
        let mut llega = TODOS;
        llega[orden[0]] = false;
        assert_eq!(dentro(&con(&orden[1..8]), &llega), orden[1..9]);
        assert_eq!(dentro(&con(&orden[..8]), &llega), orden[..8]);
        // Con sitio para todos entran los que pasan de una décima, y de los de dentro se queda alguno que no llega
        let todos = |lleva: &[f64]| f.pesos(&v, lleva, &TODOS, 0.01, None).unwrap();
        let w = todos(&NADA);
        assert!((0..CONTRATOS_PRUEBA).all(|i| (w[i] != 0.0) == (aparte[i].abs() > CAMBIO)));
        let ultimo = orden[CONTRATOS_PRUEBA - 1];
        assert!(aparte[ultimo].abs() < CAMBIO);
        let mut lleva = NADA;
        lleva[ultimo] = 0.01;
        assert_eq!(todos(&lleva)[ultimo], 0.01);
    }

    /// Un árbol con un corte en la última medida, que es el ruido: `menos` si no pasa de cero, `mas` si pasa.
    fn un_arbol(menos: f32, mas: f32) -> Vec<u8> {
        let mut b = b"BOLSA1\0\0".to_vec();
        b.extend((MEDIDAS as u32).to_le_bytes());
        b.extend(vispera().to_le_bytes());
        b.extend(0f64.to_le_bytes());
        for n in [1u32, 3] {
            b.extend(n.to_le_bytes());
        }
        let corta = (MEDIDAS as u8 - 1, 0.0, [1u16, 2]);
        for (medida, valor, hijos) in [corta, (HOJA, menos, [0; 2]), (HOJA, mas, [0; 2])] {
            b.extend([medida, 0, 0, 0]);
            b.extend(0f32.to_le_bytes());
            b.extend(f32::to_le_bytes(valor));
            hijos.iter().for_each(|h| b.extend(h.to_le_bytes()));
        }
        b
    }

    /// El caso que debe fallar: un archivo a medias, o de otra versión, que se use como si nada.
    #[test]
    fn lo_aprendido_ocupa_el_sitio_de_la_formula() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let f = retrata(&c, vela, |_| true).unwrap();
        let v = [vistos(vela, 5, &ultimos(&c))];
        let ruido = f.por_volver(&v, None).unwrap();
        let con = |menos, mas| {
            let sabe = Aprendido::lee(&un_arbol(menos, mas)).unwrap();
            f.pesos(&v, &NADA, &TODOS, 0.01, Some(&sabe)).unwrap()
        };
        // Si cree que el ruido vuelve, vende lo que ha subido. Si cree que sigue, lo compra. Si casi no espera nada, nada
        for (menos, mas, lado) in [(-1.0, 1.0, -0.01), (1.0, -1.0, 0.01), (-0.05, 0.05, 0.0)] {
            let quiere: Vec<_> = ruido.iter().map(|x| lado * x.signum()).collect();
            assert_eq!(con(menos, mas), quiere);
        }
        let bien = un_arbol(-1.0, 1.0);
        assert_eq!(Aprendido::lee(&bien).unwrap().hasta, vispera());
        let cambia = |i: usize, x: u8| {
            let mut mal = bien.clone();
            mal[i] = x;
            mal
        };
        let (corto, largo) = (bien[..bien.len() - 1].to_vec(), [&bien[..], &[0]].concat());
        // La versión, cuántas medidas, y el primer nodo: una medida que no hay, y un hijo que es él mismo
        for mal in [
            corto,
            largo,
            cambia(5, b'2'),
            cambia(8, 13),
            cambia(36, 12),
            cambia(48, 0),
        ] {
            assert!(Aprendido::lee(&mal).is_none());
        }
    }

    /// El caso que debe fallar: todo sube a la vez, se llenan las ventas y no las compras, y se sigue vendiendo.
    #[test]
    fn un_lado_no_se_llena_de_golpe() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let mut f = retrata(&c, vela, |_| true).unwrap();
        (f.contratos.iter_mut()).for_each(|c| c.con_todos = 1.0);
        let v = [vistos(vela, 5, &ultimos(&c))];
        let sabe = Aprendido::lee(&un_arbol(-1.0, 1.0)).unwrap();
        let nota = f.por_volver(&v, Some(&sabe)).unwrap();
        for lado in [1.0, -1.0] {
            let suyos: Vec<_> = (0..CONTRATOS_PRUEBA)
                .filter(|i| nota[*i] * lado < 0.0)
                .collect();
            assert!(suyos.len() > 7);
            let pesos = |lleva: &[f64]| f.pesos(&v, lleva, &TODOS, 0.05, Some(&sabe)).unwrap();
            let de = |w: &[f64], lado: f64| w.iter().filter(|w| **w * lado > 0.0).count();
            // Lo que lleva, y cuántos se piden de ese lado. Seis llenándose a la vez son el 30 %. Con tres dentro, tres
            // más. Cuatro del otro que se dan la vuelta mueven el doble: dos más. Con cinco dentro no abre nadie
            // Seis a medias siguen pidiendo lo que les falta, y no cabe ninguno nuevo
            let casos = [
                (0, 0.05 * lado, 6),
                (3, 0.05 * lado, 6),
                (4, -0.05 * lado, 6),
                (5, 0.05 * lado, 5),
                (6, 0.01 * lado, 6),
            ];
            for (hay, suyo, pide) in casos {
                let mut lleva = NADA;
                suyos[..hay].iter().for_each(|i| lleva[*i] = suyo);
                let w = pesos(&lleva);
                assert_eq!(de(&w, lado), pide, "{hay} {suyo}");
                assert!(suyos[..hay].iter().all(|i| w[*i] * lado > 0.0));
                // El otro abre como siempre, o más si éste va cargado
                assert!(suyo * lado < 0.0 || de(&w, -lado) >= 6, "{hay} {suyo}");
            }
            // Uno del otro lado que ya no se opera, porque abrió antes, se cierra: con tres de éste sólo caben otros tres
            let mut g = retrata(&c, vela, |i| i != suyos[0]).unwrap();
            (g.contratos.iter_mut()).for_each(|c| c.con_todos = 1.0);
            let mut lleva = NADA;
            (suyos[1..4].iter()).for_each(|i| lleva[*i] = 0.05 * lado);
            lleva[suyos[0]] = -0.05 * lado;
            let w = (g.pesos(&v, &lleva, &TODOS, 0.05, Some(&sabe))).unwrap();
            assert!(w[suyos[0]].is_nan());
            assert_eq!(de(&w, lado), 6);
            // El que está del otro lado se da la vuelta con cuatro de éste. Con siete se cierra y no la da
            for (hay, queda) in [(4, 0.05 * lado), (7, 0.0)] {
                let mut lleva = NADA;
                (suyos[1..=hay].iter()).for_each(|i| lleva[*i] = 0.05 * lado);
                lleva[suyos[0]] = -0.05 * lado;
                assert_eq!(pesos(&lleva)[suyos[0]], queda);
            }
            // Por lo que se ha movido el precio no se manda orden, y no cuenta: faltando 0,004 en cuatro cabe otro. Faltando
            // 0,006 sí se manda, y ya no cabe
            for (falta, pide) in [(0.004, 6), (0.006, 5)] {
                let mut lleva = NADA;
                (suyos[1..5].iter()).for_each(|i| lleva[*i] = (0.05 - falta) * lado);
                lleva[suyos[0]] = 0.053 * lado;
                assert_eq!(de(&pesos(&lleva), lado), pide, "{falta}");
            }
        }
    }

    const PRUEBA: Reparto = Reparto {
        cuenta: 50.0,
        veces: 7.0,
        margen: 0.15,
        exige: 0.0,
        en_uno: 0.56,
        quita: QUITA,
        suyo: DE_SU_DINERO,
        contra: 6.0,
        gana: 10.0,
        por_nota: 2.0,
        a_medias: 0.25,
        con_ella: None,
        antes: 30,
        inclina: DE_GOLPE,
        familias: Vec::new(),
        suelta: None,
        aversion: None,
        sin_tope: false,
        entre_todos: None,
        garantia: GARANTIA,
        coste: 0.0,
        sigue: 0.0,
        palancas: Vec::new(),
    };

    /// Una foto con los que se mueven como un contrato corriente y con dinero de sobra.
    fn corrientes() -> Foto {
        let mut f = retrata(&inventa(), vispera() + 20 * HORA_MS, |_| true).unwrap();
        for c in &mut f.contratos {
            (c.con_todos, c.mueve, c.desvio) = (1.0, 1e9, CORRIENTE);
        }
        f
    }

    /// Lo que dan esos valores a esos contratos, y cero a los demás.
    fn en(cuales: &[(usize, f64)]) -> [f64; CONTRATOS_PRUEBA] {
        let mut todos = NADA;
        cuales.iter().for_each(|(i, x)| todos[*i] = *x);
        todos
    }

    #[test]
    fn tencent_y_completar_comparten_los_seis_dolares() {
        let f = corrientes();
        let mut r = Reparto {
            veces: 10.0,
            en_uno: 1.12,
            quita: 0.2,
            suyo: DE_SU_DINERO,
            contra: 6.0,
            gana: 10.0,
            inclina: DE_GOLPE,
            ..PRUEBA
        };
        let hay = en(&[(0, 0.10)]);
        let pide = |r: &Reparto, notas: &[(usize, f64)]| {
            let (p, _) = f.reparte(&en(notas), &hay, &TODOS, r);
            [(p[0] - hay[0]) * 500.0, p[1] * 500.0]
        };
        let primero = &[(0, -3.0), (1, -4.0)];
        let tope = 1.12_f64 / 10.0;
        let antes = [(tope - 0.10) * 500.0, tope * 500.0];
        assert_eq!(pide(&r, primero).map(f64::to_bits), antes.map(f64::to_bits));
        let hk = Miembro {
            i: 0,
            signo: 1.0,
            lote: 0.0,
            minimo: 0.0102,
        };
        r.familias.push(vec![hk, Miembro { i: 1, ..hk }]);
        let [hk, alias] = pide(&r, primero);
        assert!(hk == 0.0 && (alias - 6.0).abs() < 1e-10);
        let [hk, alias] = pide(&r, &[(0, -4.0), (1, -3.0)]);
        assert!((hk - 6.0).abs() < 1e-10 && alias == 0.0);
    }

    /// Cada reparto le dio a su miembro el cupo entero de la familia, y juntos llevarían el doble.
    #[test]
    fn dos_repartos_juntos_no_gastan_dos_veces_el_cupo() {
        let m = |i, signo| Miembro {
            i,
            signo,
            lote: 0.01,
            minimo: 0.015,
        };
        let r = Reparto {
            familias: vec![vec![m(0, 1.0), m(1, 1.0), m(2, -1.0)]],
            ..PRUEBA
        };
        let topes = [0.2, 0.1, 0.1, 0.1];
        let reparte = |lleva: [f64; 4], espera: [bool; 4], mut pesos: [f64; 4], orden: &[usize]| {
            r.en_familia(&topes, &lleva, &espera, &mut pesos, orden);
            pesos.map(|p| (p * 1e6).round() / 1e6)
        };
        let junta = |lleva, pesos, orden: &[usize]| reparte(lleva, [false; 4], pesos, orden);
        let nada = [0.0; 4];
        // Manda el orden, y el que no es de la familia ni se entera
        let quieren = [0.2, 0.1, 0.0, 0.1];
        assert_eq!(junta(nada, quieren, &[0, 1, 3]), [0.2, 0.0, 0.0, 0.1]);
        assert_eq!(junta(nada, quieren, &[1, 0, 3]), [0.0, 0.1, 0.0, 0.1]);
        // Con media familia llena cabe la mitad, y lo que ya se lleva se queda
        let media = [0.0, 0.05, 0.0, 0.0];
        let quiere = [0.2, 0.05, 0.0, 0.0];
        assert_eq!(junta(media, quiere, &[0]), [0.1, 0.05, 0.0, 0.0]);
        // El inverso compensa mientras se quede, y si sale a la vez no deja sitio
        let inverso = [0.1, 0.05, 0.05, 0.0];
        let sigue = [0.2, 0.05, 0.05, 0.0];
        assert_eq!(junta(inverso, sigue, &[0]), sigue);
        assert_eq!(junta(inverso, quiere, &[0]), [0.1, 0.05, 0.0, 0.0]);
        let en_el_libro = [false, false, true, false];
        assert_eq!(reparte(inverso, en_el_libro, sigue, &[0]), inverso);
        // Al otro lado no suman: los dos caben enteros
        let contrarios = [0.2, -0.1, 0.0, 0.0];
        assert_eq!(junta(nada, contrarios, &[0, 1]), contrarios);
        // Con los dos ya dentro no sale nadie, y sin precio no se inventa nada
        assert_eq!(junta([0.2, 0.1, 0.0, 0.0], quieren, &[0, 1, 3]), quieren);
        let vacio = junta(nada, [f64::NAN, 0.1, 0.0, 0.0], &[0, 1]);
        assert!(vacio[0].is_nan() && vacio[1] == 0.1);
    }

    #[test]
    fn cada_uno_hasta_lo_que_quita_su_peor_salto() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let mut f = retrata(&c, vela, |i| i != 9).unwrap();
        // Lo que se mueve en una hora, dólares al día, y lo más que lleva una cuenta de 6.600, en partes de la cuenta
        let casos = [
            (0.006, 1e9, 0.09 / 0.174),
            (0.02, 1e9, 0.09 / 0.3),
            // El que casi no se mueve, y uno del que se negocia poco
            (0.001, 1e9, 0.56),
            (0.02, 6.6e5, 0.2),
        ];
        for (c, (desvio, mueve, _)) in f.contratos.iter_mut().zip(casos) {
            (c.desvio, c.mueve) = (desvio, mueve);
        }
        let saltos = f.saltos();
        for ((i, salto), esperado) in saltos.iter().zip([0.174, 0.30, 0.129, 0.30]) {
            assert!(*i < f.series && (salto - esperado).abs() < 1e-12);
        }
        let topes = f.topes(&Reparto {
            cuenta: 6600.0,
            ..PRUEBA
        });
        for (tope, (.., son)) in topes.iter().zip(casos) {
            assert!((tope * 7.0 - son).abs() < 1e-12, "{tope} {son}");
        }
        assert!(topes[9].is_nan() && topes[10].is_finite());
        // A una cuenta pequeña lo poco que se negocie no la frena
        assert!((f.topes(&PRUEBA)[3] * 7.0 - 0.3).abs() < 1e-12);
        // Pidiendo menos en uno, ninguno pasa de ahí, y el que ya llevaba menos sigue igual
        let menos = f.topes(&Reparto {
            cuenta: 6600.0,
            en_uno: 0.28,
            ..PRUEBA
        });
        let son = [0.28, 0.28, 0.28, 0.2];
        assert!((menos.iter().zip(son)).all(|(a, b)| (a * 7.0 - b).abs() < 1e-12));
        // Arriesgando el doble en su peor salto, el doble, menos el que ya paraba lo que se negocia
        let doble = f.topes(&Reparto {
            cuenta: 6600.0,
            en_uno: 1.12,
            quita: 2.0 * QUITA,
            suyo: DE_SU_DINERO,
            contra: 6.0,
            gana: 10.0,
            inclina: DE_GOLPE,
            ..PRUEBA
        });
        assert!((doble[2] * 7.0 - 1.12).abs() < 1e-12 && (doble[3] * 7.0 - 0.2).abs() < 1e-12);
    }

    /// El caso que debe fallar: que los menos seguros se queden con el sitio de los que más, o que el total se pase.
    #[test]
    fn el_mas_seguro_llena_primero_lo_suyo() {
        let mut f = corrientes();
        let r = Reparto {
            veces: 4.0,
            ..PRUEBA
        };
        let tope = f.topes(&r)[0];
        // Cinco por lado, y dos nuevos más seguros que todos. Sobra algo menos de medio de los de dentro
        let dentro: Vec<(_, f64)> = (0..10)
            .map(|i| (i, if i % 2 == 0 { 0.08 } else { -0.08 }))
            .collect();
        let mut nota: Vec<_> = (dentro.iter())
            .map(|(i, hay)| (*i, -hay.signum() * (1.0 + *i as f64 / 100.0)))
            .collect();
        nota.extend([(20, 3.0), (21, -3.0)]);
        let (w, _) = f.reparte(&en(&nota), &en(&dentro), &TODOS, &r);
        assert_eq!([w[20], w[21]], [-tope, tope]);
        assert_eq!(w[1..10], en(&dentro)[1..10]);
        assert!(
            (w[0] - (1.0 - 2.0 * tope - 9.0 * 0.08)).abs() < 1e-12,
            "{}",
            w[0]
        );
        assert!((w.iter().map(|w| w.abs()).sum::<f64>() - 1.0).abs() < 1e-12);
        // Con la misma nota va antes el que más se mueve, aunque le quepa menos
        f.contratos[6].desvio = 4.0 * CORRIENTE;
        let nota = [(4, -1.0), (5, -1.0), (6, -1.0)];
        let (w, _) = f.reparte(&en(&nota), &NADA, &TODOS, &r);
        let suyo = f.topes(&r)[6];
        assert!(suyo < 0.6 * tope);
        // Tres compras de golpe inclinarían más de la cuenta: cede la última
        assert_eq!([w[4], w[5], w[6]], [tope, 0.0, suyo]);
        // El que con su tope no llega a una orden no ocupa sitio, y el que casi no se ha apartado no entra
        let mut llega = TODOS;
        llega[6] = false;
        let (w, _) = f.reparte(&en(&nota), &NADA, &llega, &r);
        assert_eq!([w[4], w[5], w[6]], [tope, tope, 0.0]);
        assert_eq!(f.reparte(&en(&[(4, 0.14)]), &NADA, &TODOS, &r).0, NADA);
        // Con cinco que se operan no hay reparto, ni con listas que no casan
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let v = [vistos(vela, 5, &ultimos(&c))];
        let hay = |cuantos: usize, lleva: &[f64]| {
            let f = retrata(&c, vela, |i| i < cuantos).unwrap();
            f.pesos_por_riesgo(&v, lleva, &TODOS, &r, None).is_some()
        };
        assert!(hay(6, &NADA) && !hay(5, &NADA) && !hay(6, &NADA[1..]));
    }

    /// El caso que debe fallar: dos que se cruzan por nada y se cambia de uno a otro cada quince segundos.
    #[test]
    fn el_de_dentro_sigue_mientras_no_le_ganen_por_el_margen() {
        let f = corrientes();
        // Caben cuatro
        let r = Reparto {
            veces: 4.0 * QUITA / (PEOR_SALTO[0] + PEOR_SALTO[1] * CORRIENTE),
            ..PRUEBA
        };
        let lleva = en(&[(0, 0.25), (1, -0.25), (2, 0.25), (3, -0.25)]);
        let reparte = |de_dos: f64, de_fuera: f64, r: &Reparto| {
            let nota = en(&[(0, -3.0), (1, 3.0), (2, de_dos), (3, 1.2), (4, de_fuera)]);
            f.reparte(&nota, &lleva, &TODOS, r).0
        };
        let cerca = |w: Vec<f64>, son: [f64; 5]| {
            assert!(
                w.iter().zip(son).all(|(a, b)| (a - b).abs() < 1e-9),
                "{w:?} {son:?}"
            );
        };
        // El de fuera gana por un cuarto de desviación y no basta. Por 0,35 sí, y entra
        cerca(reparte(-1.0, -1.25, &r), [0.25, -0.25, 0.25, -0.25, 0.0]);
        cerca(reparte(-1.0, -1.35, &r), [0.25, -0.25, 0.0, -0.25, 0.25]);
        // Con la nota algo en contra, el de dentro sigue. Si pasa del margen, sale: dar la vuelta a tanto de golpe inclinaría
        cerca(reparte(0.1, 0.0, &r), [0.25, -0.25, 0.25, -0.25, 0.0]);
        cerca(reparte(0.4, 0.0, &r), [0.25, -0.25, 0.0, -0.25, 0.0]);
        // El que lleva poco se la da
        let poco = f.topes(&PRUEBA)[2];
        let (w, _) = f.reparte(&en(&[(2, 0.4)]), &en(&[(2, poco)]), &TODOS, &PRUEBA);
        assert_eq!(w, en(&[(2, -poco)]));
        // Pidiendo certeza sale también el de dentro que no la tiene
        let exige = Reparto { exige: 1.0, ..r };
        cerca(reparte(-0.9, 0.0, &exige), [0.25, -0.25, 0.25, -0.25, 0.0]);
        cerca(reparte(-0.8, -1.1, &exige), [0.25, -0.25, 0.0, -0.25, 0.0]);
    }

    /// El caso que debe fallar: todo baja a la vez y se compra todo, también lo que le falta al que ya se tiene.
    #[test]
    fn repartiendo_por_riesgo_tampoco_se_inclina() {
        let mut f = corrientes();
        let tope = f.topes(&PRUEBA)[0];
        for lado in [1.0, -1.0] {
            let nota = [-lado; CONTRATOS_PRUEBA];
            let suma = |w: &[f64]| w.iter().map(|w| w * lado).sum::<f64>();
            let caben = (DE_GOLPE / tope).floor();
            let (w, _) = f.reparte(&nota, &NADA, &TODOS, &PRUEBA);
            assert!((suma(&w) - caben * tope).abs() < 1e-9 && caben == 4.0);
            // Con dos a medias, lo que les falta también cuenta: caben ellos y uno más, y no se vende nada
            let lleva = en(&[(0, 0.6 * tope * lado), (1, 0.6 * tope * lado)]);
            let (w, _) = f.reparte(&nota, &lleva, &TODOS, &PRUEBA);
            assert!((0..2).all(|i| w[i] * lado >= 0.6 * tope));
            assert!(suma(&w) > suma(&lleva) + tope && suma(&w) <= DE_GOLPE + 1e-9);
            // Cinco que ya van justos: a los que menos convencen no se les añade, y tampoco se les quita
            let lleva = en(&[0, 1, 2, 3, 4].map(|i| (i, 0.75 * tope * lado)));
            let (w, _) = f.reparte(&nota, &lleva, &TODOS, &PRUEBA);
            assert!((0..5).all(|i| w[i] * lado >= 0.75 * tope));
            assert_eq!([w[0], w[4]], [tope * lado, lleva[4]]);
            assert!(suma(&w) <= DE_GOLPE + 1e-9);
            // Ya cargado, no abre nadie
            let lleva = en(&[0, 1, 2, 3].map(|i| (i, tope * lado)));
            assert!(suma(&lleva) >= INCLINADA);
            assert_eq!(f.reparte(&nota, &lleva, &TODOS, &PRUEBA).0, lleva);
            // Ni uno que por poco dinero que lleve no llegaría al tope de golpe
            f.contratos[9].desvio = 4.0 * CORRIENTE;
            let lleva = en(&[0, 1, 2, 3].map(|i| (i, 0.255 / 4.0 * lado)));
            assert!(0.255 + f.topes(&PRUEBA)[9] < DE_GOLPE);
            let mut nota = nota;
            nota[..4].fill(-0.1 * lado);
            assert_eq!(f.reparte(&nota, &lleva, &TODOS, &PRUEBA).0, lleva);
            f.contratos[9].desvio = CORRIENTE;
            // Si se mueven el triple, cuentan por tres
            (f.contratos.iter_mut()).for_each(|c| c.con_todos = 3.0);
            let (w, _) = f.reparte(&[-lado; CONTRATOS_PRUEBA], &NADA, &TODOS, &PRUEBA);
            assert!((suma(&w) - tope).abs() < 1e-9);
            (f.contratos.iter_mut()).for_each(|c| c.con_todos = 1.0);
            // Si se deja inclinar más, caben dos más
            let mas = Reparto {
                inclina: DE_GOLPE + 2.0 * tope,
                ..PRUEBA
            };
            let (w, _) = f.reparte(&[-lado; CONTRATOS_PRUEBA], &NADA, &TODOS, &mas);
            assert!((suma(&w) - (caben + 2.0) * tope).abs() < 1e-9);
        }
    }

    /// Diez dólares del que se mueve el triple inclinan como treinta. El caso que debe fallar: contando sólo dólares.
    #[test]
    fn pesa_mas_el_que_mas_se_mueve() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let mut f = retrata(&c, vela, |_| true).unwrap();
        // De scripts/bolsa_cerrada_ref.py
        let suyo = [0.654204616, 0.690460160, 0.821315461, 0.753015934];
        for (c, x) in f.contratos.iter().zip(suyo) {
            assert!((c.con_todos - x).abs() < 1e-9, "{} {x}", c.con_todos);
        }
        let v = [vistos(vela, 5, &ultimos(&c))];
        let sabe = Aprendido::lee(&un_arbol(-1.0, 1.0)).unwrap();
        let nota = f.por_volver(&v, Some(&sabe)).unwrap();
        for lado in [1.0, -1.0] {
            let suyo = |i: usize| nota[i] * lado < 0.0;
            let pide = |f: &Foto, lleva: &[f64]| {
                let w = f.pesos(&v, lleva, &TODOS, 0.05, Some(&sabe)).unwrap();
                [lado, -lado].map(|l| w.iter().filter(|w| **w * l > 0.0).count())
            };
            // Los de un lado se mueven el triple: dos llenándose a la vez ya son el 30 %, y con dos dentro no abre nadie más
            (f.contratos.iter_mut()).for_each(|c| c.con_todos = if suyo(c.i) { 3.0 } else { 1.0 });
            assert_eq!(pide(&f, &NADA), [2, 6]);
            let mut lleva = NADA;
            let dentro: Vec<_> = (0..CONTRATOS_PRUEBA).filter(|i| suyo(*i)).take(2).collect();
            dentro.iter().for_each(|i| lleva[*i] = 0.05 * lado);
            assert_eq!(pide(&f, &lleva)[0], 2);
            // Se mueven al revés que los demás: comprarlos inclina lo mismo que vender a los otros
            (f.contratos.iter_mut()).for_each(|c| c.con_todos = if suyo(c.i) { -1.0 } else { 1.0 });
            assert_eq!(pide(&f, &NADA).iter().sum::<usize>(), 6);
            // Con cinco de los otros dentro ya va cargada, y no abre nadie de ningún lado
            let mut lleva = NADA;
            let otros = (0..CONTRATOS_PRUEBA).filter(|i| !suyo(*i)).take(5);
            otros.for_each(|i| lleva[i] = -0.05 * lado);
            assert_eq!(pide(&f, &lleva), [0, 5]);
        }
    }

    /// Los futuros vuelven dos horas antes que la bolsa y las divisas tres, en invierno y en verano. De las fiestas de la
    /// bolsa sólo cierran en tres.
    #[test]
    fn el_oro_y_las_divisas_abren_antes() {
        let abre =
            |ano, mes, d, h| [0, 2, 3].map(|antes| cerrados_todos(hora(ano, mes, d, h), antes));
        for (cuando, son) in [
            ((2026, 12, 27, 21), [true, true, true]),
            ((2026, 12, 27, 22), [true, true, false]),
            ((2026, 12, 27, 23), [true, false, false]),
            ((2026, 12, 28, 1), [false, false, false]),
            ((2026, 7, 12, 20), [true, true, true]),
            ((2026, 7, 12, 21), [true, true, false]),
            ((2026, 7, 12, 22), [true, false, false]),
            // Navidad en viernes, Viernes Santo, el Día del Trabajo y Acción de Gracias
            ((2026, 12, 25, 15), [true, true, true]),
            ((2026, 4, 3, 15), [true, true, true]),
            ((2026, 9, 7, 15), [false, false, false]),
            ((2026, 11, 26, 15), [false, false, false]),
        ] {
            let (ano, mes, d, h) = cuando;
            assert_eq!(abre(ano, mes, d, h), son, "{cuando:?}");
        }
        assert!(cerrada(hora(2026, 9, 7, 15)) && cerrada(hora(2026, 11, 26, 15)));
    }

    #[test]
    fn la_inversa_por_la_matriz_es_uno() {
        let (n, c) = (CONTRATOS_PRUEBA, inventa());
        let r: Vec<_> = c.iter().map(|c| cambios(c)).collect();
        let mut a: Vec<f64> = (0..n * n)
            .map(|k| {
                (r[k / n].iter().zip(&r[k % n]))
                    .map(|(a, b)| a * b * 1e4)
                    .sum()
            })
            .collect();
        a.iter_mut().step_by(n + 1).for_each(|x| *x += SUELO);
        let b = inversa(a.clone(), n);
        for k in 0..n * n {
            let x: f64 = (0..n).map(|j| a[k / n * n + j] * b[j * n + k % n]).sum();
            assert!((x - f64::from(k / n == k % n)).abs() < 1e-9, "{k}: {x}");
        }
    }

    /// Dos contratos que son casi el mismo: si uno sube y el otro no, se vende uno y se compra el otro, aunque los
    /// demás no digan nada. Quitando sólo los movimientos más grandes, eso no se veía.
    #[test]
    fn el_que_se_separa_de_su_gemelo_se_nota() {
        let mut c = inventa();
        c[1] = c[0].iter().map(|x| 2.0 * x).collect();
        let vela = vispera() + 6 * HORA_MS;
        let f = retrata(&c, vela, |_| true).unwrap();
        let aparte = |x: f64| {
            let mut precios = ultimos(&c);
            precios[0] *= x;
            let v = [vistos(vela, 1, &ultimos(&c)), vistos(vela, 5, &precios)];
            f.por_volver(&v, None).unwrap()
        };
        let (antes, a) = (aparte(1.0), aparte(1.01));
        let d: Vec<_> = a.iter().zip(antes).map(|(a, b)| a - b).collect();
        assert!(d[0] > 1.0 && d[1] < -0.25, "{d:?}");
        // Los demás apenas cambian
        assert!(d[2..].iter().all(|d| d.abs() < 0.1), "{d:?}");
    }

    /// Tres horas de precios cada quince segundos, con el conjunto moviéndose eso por hora en línea recta.
    fn horas(vela: u64, por_hora: f64) -> Vec<Vistos> {
        (0..720)
            .map(|k| Vistos {
                ms: vela + HORA_MS + 15_000 * (k + 1),
                precios: (0..CONTRATOS_PRUEBA)
                    .map(|i| 10.0 * (1.0 + i as f64) * (por_hora * k as f64 / 240.0).exp())
                    .collect(),
            })
            .collect()
    }

    #[test]
    fn en_calma_no_se_suelta_ni_cambia_nada() {
        let (mut f, v) = (corrientes(), horas(vispera() + 20 * HORA_MS, 0.0));
        f.dicho = Some(
            (0..CONTRATOS_PRUEBA)
                .map(|i| (i as f64 - 11.5) / 6.0)
                .collect(),
        );
        let con = Reparto {
            suelta: Some(0.05),
            ..PRUEBA
        };
        for lleva in [NADA, en(&[(3, 0.2), (5, 0.1), (20, -0.1)])] {
            let sin = f
                .pesos_por_riesgo(&v, &lleva, &TODOS, &PRUEBA, None)
                .unwrap();
            let d = f.decide(&v, &lleva, &TODOS, &con, None).unwrap();
            assert_eq!((d.pesos, d.orden), sin);
            assert_eq!(d.ya, NADA);
        }
    }

    #[test]
    fn cuando_todo_cae_se_compra_menos_y_se_suelta_lo_que_sobra() {
        let vela = vispera() + 20 * HORA_MS;
        let mut f = corrientes();
        // Todos quieren comprar, del que más al que menos
        f.dicho = Some(
            (0..CONTRATOS_PRUEBA)
                .map(|i| i as f64 / 24.0 - 1.5)
                .collect(),
        );
        let compra = |r: &Reparto, por_hora: f64, lleva: &[f64]| {
            let d = f.decide(&horas(vela, por_hora), lleva, &TODOS, r, None);
            let d = d.unwrap();
            let entra = |(p, l): (&f64, &f64)| (p - l).max(0.0);
            let suma: f64 = d.pesos.iter().zip(lleva).map(entra).sum();
            (suma, d.ya)
        };
        for aversion in [None, Some(12.0)] {
            let r = Reparto {
                suelta: Some(0.05),
                aversion,
                en_uno: 1.12,
                quita: 0.18,
                ..PRUEBA
            };
            let (calma, nada) = compra(&r, 0.0, &NADA);
            assert!((calma - DE_GOLPE).abs() < 0.05, "{aversion:?} {calma}");
            assert_eq!(nada, NADA);
            // Cayendo un 5 % por hora, media vez la cuenta puede quitar un dos y medio: la mitad. Quien va llenando
            // pone contratos enteros, y ninguno cabe
            let (cayendo, _) = compra(&r, -0.05, &NADA);
            let cabe = aversion.map_or(0.0, |_| 0.5);
            assert!(
                (cayendo * r.veces - cabe).abs() < 0.05,
                "{aversion:?} {cayendo}"
            );
            // Y si ya se llevan dos veces la cuenta de más, se suelta vez y media, del que menos se espera que suba al que más
            let lleva = en(&[(1, 1.0 / 7.0), (10, 0.5 / 7.0), (20, 0.5 / 7.0)]);
            let (nada, ya) = compra(&r, -0.05, &lleva);
            assert!(nada < ORDEN, "{aversion:?} {nada}");
            let total: f64 = ya.iter().sum::<f64>() * r.veces;
            assert!((total - 1.5).abs() < 0.02, "{aversion:?} {total}");
            assert!((ya[20] - lleva[20]).abs() < 1e-12 && ya[1] < 0.6 * lleva[1]);
            // Sin pedirlo, ni se mira
            let sin = Reparto { suelta: None, ..r };
            let (igual, nada) = compra(&sin, -0.05, &NADA);
            assert!(igual > 0.2 && nada == NADA, "{aversion:?} {igual}");
        }
    }

    #[test]
    fn todos_a_la_vez_y_sin_pasarse_de_nada() {
        let vela = vispera() + 20 * HORA_MS;
        let mut f = retrata(&inventa(), vela, |i| i != 7).unwrap();
        f.contratos.iter_mut().for_each(|c| c.mueve = 1e9);
        // Tantos que se quedaron atrás como que se pasaron
        let nota =
            |i: usize| (1.0 + i as f64 / 24.0) * if i.is_multiple_of(2) { -0.3 } else { 0.3 };
        f.dicho = Some((0..CONTRATOS_PRUEBA).map(nota).collect());
        let v = horas(vela, 0.0);
        let r = Reparto {
            veces: 14.0,
            en_uno: 1.12,
            quita: 0.18,
            aversion: Some(12.0),
            palancas: vec![20.0; CONTRATOS_PRUEBA],
            ..PRUEBA
        };
        let mut lleva = NADA;
        for _ in 0..60 {
            let d = f.decide(&v, &lleva, &TODOS, &r, None).unwrap();
            assert!(d.pesos[7].is_nan() && !d.orden.contains(&7) && d.ya == NADA);
            for i in (0..CONTRATOS_PRUEBA).filter(|i| *i != 7) {
                assert!(
                    d.pesos[i] * nota(i) <= 0.0,
                    "{i}: al revés de lo que se espera"
                );
                assert!(d.pesos[i].abs() <= f.topes(&r)[i] + 1e-12);
                // Los que suben están todos en el orden
                let sube = d.pesos[i] != lleva[i] && (d.pesos[i] - lleva[i]) * lleva[i] >= 0.0;
                assert_eq!(sube, d.orden.contains(&i), "{i}");
                lleva[i] = d.pesos[i];
            }
        }
        // Acaba con casi todo el total puesto, y casi lo mismo a cada lado
        let bruto: f64 = lleva.iter().map(|x| x.abs()).sum();
        let neto: f64 = lleva.iter().sum();
        assert!(
            bruto > 0.9 && bruto <= 1.0 + 1e-9 && neto.abs() < 0.1,
            "{bruto} {neto}"
        );
        // Con la mitad de palanca cabe la mitad. Con más palanca de la que se pide, no cabe más de lo que se pide
        for (palanca, cabe) in [(10.0, 0.5), (50.0, 1.0)] {
            let r = Reparto {
                palancas: vec![palanca; CONTRATOS_PRUEBA],
                ..r.clone()
            };
            let d = f.decide(&v, &lleva, &TODOS, &r, None).unwrap();
            let bruto: f64 = (d.pesos.iter())
                .filter(|p| p.is_finite())
                .map(|x| x.abs())
                .sum();
            assert!(
                bruto <= cabe + 1e-9 && bruto > 0.9 * cabe,
                "{palanca}: {bruto}"
            );
        }
        // Sin tope lo que manda es el margen: con contratos de cincuenta cabe más de lo que se pide, y con la mitad de veces,
        // la mitad de lo mismo. Lo de cada uno no cambia
        let lo_que_cabe = |veces: f64, palanca: f64, garantia: f64, entre_todos| {
            let r = Reparto {
                sin_tope: true,
                garantia,
                entre_todos,
                veces,
                en_uno: 1.12 * veces / 14.0,
                quita: 0.18 * veces / 14.0,
                aversion: Some(12.0 * 14.0 / veces),
                palancas: vec![palanca; CONTRATOS_PRUEBA],
                ..r.clone()
            };
            let mut lleva = NADA;
            for _ in 0..60 {
                let d = f.decide(&v, &lleva, &TODOS, &r, None).unwrap();
                for i in (0..CONTRATOS_PRUEBA).filter(|i| *i != 7) {
                    assert!(d.pesos[i].abs() <= f.topes(&r)[i] + 1e-12);
                    lleva[i] = d.pesos[i];
                }
            }
            lleva.iter().map(|x| x.abs()).sum::<f64>() * veces
        };
        let justo = lo_que_cabe(14.0, 20.0, 0.7, None);
        let holgado = lo_que_cabe(14.0, 50.0, 0.7, None);
        assert!(justo > 13.0 && justo <= 14.0 + 1e-9, "{justo}");
        assert!(holgado > 1.3 * justo && holgado <= 35.0 + 1e-9, "{holgado}");
        let mitad = lo_que_cabe(7.0, 20.0, 0.7, None);
        assert!((mitad / justo - 0.5).abs() < 0.03, "{mitad} de {justo}");
        let mas = lo_que_cabe(14.0, 20.0, 0.9, None);
        assert!((mas / justo - 9.0 / 7.0).abs() < 0.04, "{mas} de {justo}");
        // Si la cuenta entera tiene un tope, lo sabe aquí y no al mandar las órdenes
        let sabe = lo_que_cabe(14.0, 20.0, 0.9, Some(10.0));
        assert!(sabe > 9.0 && sabe <= 10.0 + 1e-9, "{sabe}");
        // El que no da para una orden no entra, y si está dentro, se puede quedar
        let mut llega = TODOS;
        (llega[2], llega[4]) = (false, false);
        let d = f.decide(&v, &en(&[(4, 0.02)]), &llega, &r, None).unwrap();
        assert!(d.pesos[2] == 0.0 && d.pesos[4] == 0.02, "{:?}", d.pesos);
    }

    #[test]
    fn mirarlo_poco_a_poco_o_de_golpe_da_lo_mismo() {
        let vela = vispera() + 20 * HORA_MS;
        let f = corrientes();
        let mut v = horas(vela, 0.01);
        for (k, uno) in v.iter_mut().enumerate() {
            uno.precios[3] *= 1.0 + 0.004 * f64::from(u8::from(k / 30 % 2 == 0));
        }
        let mut m = f.movimiento();
        (v.iter()).for_each(|v| m.apunta(v.ms, f.cuentan().map(|i| v.precios[i])));
        let de_golpe = f.se_mueve(&v);
        assert_eq!(de_golpe, m.ahora());
        assert!(
            de_golpe.varia[3] > 4.0 * de_golpe.varia[4],
            "{:?}",
            de_golpe.varia
        );
        assert!(
            (de_golpe.conjunto - 0.01).abs() < 1e-3,
            "{}",
            de_golpe.conjunto
        );
        // Y ya calculado no se vuelve a mirar
        let mut otra = f.clone();
        otra.ahora = Some(m.ahora());
        assert_eq!(otra.se_mueve(&[]), de_golpe);
    }

    #[test]
    fn solo_pesa_lo_que_se_opera() {
        let (c, vela) = (inventa(), vispera() + 20 * HORA_MS);
        let v = [vistos(vela, 5, &ultimos(&c))];
        let f = retrata(&c, vela, |i| i % 3 == 0).unwrap();
        let w = f.pesos(&v, &NADA, &TODOS, 0.05, None).unwrap();
        assert!((w.iter().enumerate()).all(|(i, w)| w.is_nan() == (i % 3 != 0)));
        // Con pocos que operar no se fuerza
        let f = retrata(&c, vela, |i| i < 5).unwrap();
        assert_eq!(f.pesos(&v, &NADA, &TODOS, 0.05, None), None);
        // Al cerrar, sin que se haya movido ninguno, no se quiere nada
        let f = retrata(&c, vispera(), |_| true).unwrap();
        let v = [vistos(vispera(), 5, &ultimos(&c))];
        assert_eq!(f.pesos(&v, &NADA, &TODOS, 0.05, None), Some(NADA.to_vec()));
    }
}
