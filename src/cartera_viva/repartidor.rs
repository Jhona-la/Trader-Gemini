//! Qué regla manda según el dinero que haya. Con la bolsa abierta y poco dinero pagan muchas órdenes pequeñas que salen pronto.
//! Con mucho pagan pocas, las que más prometen, y aguantadas casi toda la noche. Con ella cerrada, y mucho dinero, hay que entrar y
//! salir por partes. Las cifras y los contratos que no pagan se eligen cada noche con las noches pasadas, y llegan en un archivo
//! firmado. PREREGISTRO_EL_REPARTIDOR.md y PREREGISTRO_LOS_CIERRES_POR_PARTES.md.
use super::*;
use strategy_core::{
    bolsa_abierta,
    bolsa_cerrada::{self as regla, Reparto},
};

/// Una parte de la cuenta, y en dólares ni menos que lo segundo ni más que lo tercero.
type Parte = [f64; 3];

fn de_la_cuenta([de, menos, mas]: Parte, cuenta: f64) -> f64 {
    (de * cuenta).clamp(menos, mas)
}

/// Lo que no se dice, vale.
fn entre(x: Option<f64>, menos: f64, mas: f64) -> bool {
    x.is_none_or(|x| (menos..=mas).contains(&x))
}

fn vale_parte([de, menos, mas]: Parte) -> bool {
    (0.0..=1.0).contains(&de) && 10.0 <= menos && menos <= mas && mas.is_finite()
}

/// Un trozo de ese dinero, o de lo menos que da para una orden: diez dólares, y dos lotes, que por uno solo no se toca lo que se
/// lleva. Más pequeño no se mandaría nunca y lo que ya no se quiere se quedaría dentro.
fn da(trozo: f64, lote: f64) -> f64 {
    trozo.max(10.0).max(2.0 * lote)
}

/// De lo que se lleva, `hay`, y a lo que hay que llegar, a cuánto se llega en esta decisión si se suelta un `trozo` cada vez. Todo,
/// en partes del total. El último trozo se lleva lo que quede si no da para otro.
fn a_trozos(peso: f64, hay: f64, trozo: Option<f64>) -> f64 {
    let sobra = hay.abs() - (peso * hay.signum()).max(0.0);
    match trozo.filter(|x| *x > 0.0 && peso.is_finite()) {
        Some(x) if sobra > x && hay.abs() > 1.6 * x => hay - hay.signum() * x,
        _ => peso,
    }
}

/// Lo que cobra Binance por no esperar, en puntos básicos. Prometer menos que eso no paga ni la comisión.
const LO_QUE_COBRA: f64 = 4.0;
/// Con aversión se mira a todos a la vez, y si además se dice cuánta garantía, sin más tope al total.
fn mira_a_todos(r: &mut Reparto, aversion: Option<f64>, garantia: Option<f64>) {
    if aversion.is_some() {
        (r.aversion, r.sin_tope) = (aversion, garantia.is_some());
        r.garantia = garantia.unwrap_or(regla::GARANTIA);
    }
}

/// Lo que manda desde cierto dinero. Lo que no se dice va como siempre.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Manda {
    /// Desde cuánto dinero en la cuenta, en dólares.
    desde: f64,
    /// El dinero que trabaja como mucho, en dólares. Lo que pase de ahí espera: de lunes a viernes no cabe, y ponerlo sólo hace las
    /// caídas más grandes. La noche en que vuelve la bolsa sí cabe, y trabaja todo.
    pub(super) trabaja: Option<f64>,
    /// Lo que se pone entre todos, en veces la cuenta. Más que lo de siempre, nunca.
    veces: Option<f64>,
    /// Lo más que se pone en un contrato, en partes de la cuenta, y lo que se puede llevar de ella su peor salto.
    pub(super) en_uno: Option<f64>,
    pub(super) pierde: Option<f64>,
    /// Lo más que se pone en un contrato, en dólares: una orden más grande sólo se llena cuando el precio se va en contra.
    pub(super) dolares: f64,
    /// De lo que se negocia de un contrato en un día, la parte que se lleva como mucho.
    pub(super) suyo: f64,
    /// Lo más que se añade a un contrato en cada decisión: esta parte de la cuenta, y en dólares ni menos que lo segundo ni más
    /// que lo tercero. Una orden grande sólo se llena entera cuando quien la llena sabe algo.
    parte: Option<Parte>,
    /// Cuántas de esas partes se sueltan en cada decisión de lo que ya no se quiere. Con cero, se suelta entero.
    suelta: f64,
    /// Los puntos básicos que hacen falta para entrar o completar, y los minutos que tiene que llevar dando señal del mismo
    /// lado: las que acaban de empezar casi no ganan.
    pub(super) nota: f64,
    pub(super) senal: u64,
    /// Los minutos antes de que abra Nueva York en que ya no se entra: lo que se compra entonces se lleva la apertura encima.
    pub(super) antes: u64,
    /// Los minutos desde que abre en que tampoco se entra. Si no se dice, hasta que cierre. Mirando a todos a la vez, dos horas: en
    /// ese rato la nota no acierta (0,02, contra 0,13 el resto del día), y después sí. PALANCA_QUE_SALE_SOLA_20261228.md.
    tras: Option<u64>,
    /// Los minutos que se aguanta lo que se lleva, si la nota no va más de estos puntos básicos en contra.
    pub(super) aguanta: u64,
    pub(super) contra: f64,
    /// Lo que tiene que faltarle a uno para completarlo, en partes de su tope.
    pub(super) completa: f64,
    /// Lo que se lleva espera en el libro a venderse a estos puntos básicos, más tantas veces lo que diga la nota. Con cero, no se
    /// pone a la venta.
    pub(super) gana: f64,
    pub(super) por_nota: f64,
    /// Lo más que se inclina hacia un lado lo que se lleva, en partes de lo que se pone entre todos. Se mira con todo lo que le
    /// falta a cada contrato, y no con la parte de esta decisión: por partes entran más del mismo lado, y en las 36 noches de
    /// octubre a diciembre eso ganaba menos con más dinero y las noches malas eran peores.
    pub(super) inclina: f64,
    /// Lo más que se lleva hacia un mismo lado, en veces la cuenta y contando lo que se mueve cada uno cuando se mueven todos. Si
    /// todo salta a la vez, lo del otro lado se vende enseguida a su precio y ya no tapa: lo que salva la cuenta es esto.
    pub(super) lado: Option<f64>,
    /// La entrada que promete más que estos puntos básicos, una vez llena y descontado lo que cuesta de más no esperar, coge en cada
    /// decisión lo que haya del otro lado del libro, hasta estos dólares y hasta el precio en que deja de prometerlos.
    /// [`strategy_core::bolsa_abierta::Dia::coge`].
    pub(super) cruza: Option<[f64; 2]>,
    /// Con Nueva York abierta no entra ninguno. Con esto, de once a tres de allí entra el que promete más de estos puntos básicos.
    pub(super) con_ella: Option<f64>,
    /// Con ella, cuánto llevar de cada contrato sale de mirarlos todos a la vez, y la palanca, de sumarlos: es lo que pesa el
    /// riesgo contra la ganancia. [`strategy_core::bolsa_abierta::Dia::decide`]. Entonces de lo de arriba no cuentan ni las partes,
    /// ni la nota, ni los minutos, ni la venta con ganancia puesta. PALANCA_QUE_SALE_SOLA_20261228.md.
    pub(super) aversion: Option<f64>,
    /// Y con ésta, el total no tiene más tope que el riesgo y la garantía que pide Binance, que ocupa esta parte de la cuenta.
    pub(super) garantia: Option<f64>,
    /// Con `aversion`, cuánto se cree de lo aprendido sobre lo que cuesta de verdad comprar o vender cada uno ahora, de cero a uno.
    /// Con cero, lo de siempre: algo fijo y algo de lo que se mueve.
    pub(super) coste: f64,
    /// Con `aversion`, cuánto se cree de lo que siguen la acción y los contratos parecidos, de cero a uno. Con cero, nada.
    pub(super) sigue: f64,
}

impl Default for Manda {
    fn default() -> Self {
        Self {
            desde: 0.0,
            trabaja: None,
            veces: None,
            en_uno: None,
            pierde: None,
            dolares: f64::INFINITY,
            suyo: regla::DE_SU_DINERO,
            parte: None,
            suelta: 0.0,
            nota: bolsa_abierta::ENTRA,
            senal: 0,
            antes: 30,
            tras: None,
            aguanta: bolsa_abierta::AGUANTA_MS / MINUTO_MS,
            contra: bolsa_abierta::ENTRA,
            completa: bolsa_abierta::A_MEDIAS,
            gana: bolsa_abierta::GANA[1],
            por_nota: bolsa_abierta::GANA[0],
            inclina: regla::DE_GOLPE,
            lado: None,
            cruza: None,
            con_ella: None,
            aversion: None,
            garantia: None,
            coste: 0.0,
            sigue: 0.0,
        }
    }
}

impl Manda {
    /// Lo de siempre, con este tope en dólares si lo hay.
    pub(super) fn siempre(dolares: Option<f64>) -> Self {
        Self {
            dolares: dolares.unwrap_or(f64::INFINITY),
            ..Default::default()
        }
    }

    fn vale(&self) -> bool {
        (0.0..f64::INFINITY).contains(&self.desde)
            && entre(self.trabaja, self.desde.max(50.0), 1e9)
            && entre(self.veces, 1.0, 20.0)
            && entre(self.en_uno, 0.05, 2.0)
            && entre(self.pierde, 0.01, 0.5)
            && self.dolares >= 10.0
            && (0.0005..=0.05).contains(&self.suyo)
            && self.parte.is_none_or(vale_parte)
            && (self.suelta == 0.0 || self.parte.is_some() && (0.2..=20.0).contains(&self.suelta))
            && (bolsa_abierta::ENTRA..=100.0).contains(&self.nota)
            && self.senal <= 240
            && (0..=570).contains(&self.antes)
            && (self.tras).is_none_or(|x| self.aversion.is_some() && x <= bolsa_abierta::ABIERTA)
            && (15..=600).contains(&self.aguanta)
            && (bolsa_abierta::ENTRA..=100.0).contains(&self.contra)
            && (0.02..=0.9).contains(&self.completa)
            && (self.gana == 0.0 || (5.0..=1_000.0).contains(&self.gana))
            && (0.0..=10.0).contains(&self.por_nota)
            && (0.05..=0.5).contains(&self.inclina)
            && self.lado.is_none_or(|x| (1.0..=14.0).contains(&x))
            && (self.cruza).is_none_or(|[puntos, dolares]| {
                (LO_QUE_COBRA..=200.0).contains(&puntos) && (10.0..=1_000.0).contains(&dolares)
            })
            && self.con_ella.is_none_or(|x| (5.0..=200.0).contains(&x))
            && (self.aversion).is_none_or(|x| {
                let sola = self.parte.is_none() && self.cruza.is_none() && self.con_ella.is_none();
                (5.0..=1_000.0).contains(&x) && sola
            })
            && (self.garantia).is_none_or(|x| self.aversion.is_some() && (0.5..=0.9).contains(&x))
            && (0.0..=1.0).contains(&self.coste)
            && (0.0..=1.0).contains(&self.sigue)
            && (self.coste == 0.0 && self.sigue == 0.0 || self.aversion.is_some())
    }

    pub(super) fn mira_a_todos(&self, r: &mut Reparto) {
        mira_a_todos(r, self.aversion, self.garantia);
        r.coste = self.coste;
        r.sigue = self.sigue;
    }

    pub(super) fn tras(&self) -> u64 {
        let siempre = match self.aversion {
            Some(_) => 120,
            None => bolsa_abierta::ABIERTA,
        };
        self.tras.unwrap_or(siempre)
    }

    /// Lo que se pone entre todos, en veces la cuenta, si lo de siempre son `veces`.
    pub(super) fn veces(&self, veces: f64) -> f64 {
        self.veces.map_or(veces, |x| x.min(veces))
    }

    /// Lo más que se pone en un contrato, en dólares, si hay tope.
    pub(super) fn tope(&self) -> Option<f64> {
        Some(self.dolares).filter(|x| x.is_finite())
    }

    /// Lo más que se añade a un contrato de una vez con esta cuenta, en dólares, si se entra por partes.
    pub(super) fn partes(&self, cuenta: f64) -> Option<f64> {
        self.parte.map(|x| de_la_cuenta(x, cuenta))
    }

    /// Lo más que se pone en un contrato si se entra de una vez, en dólares.
    pub(super) fn una_vez(&self, cuenta: f64) -> Option<f64> {
        (self.tope().into_iter().chain(self.partes(cuenta))).reduce(f64::min)
    }

    /// Lo que se suelta de una vez, en dólares, si lo que ya no se quiere se suelta por partes.
    fn trozo(&self, cuenta: f64) -> Option<f64> {
        let trozo = self.partes(cuenta).map(|x| x * self.suelta);
        trozo.filter(|x| *x > 0.0)
    }

    /// Como [`Cierra::orden`].
    pub(super) fn orden(&self, cuenta: f64) -> Option<f64> {
        let trozo = self.trozo(cuenta).map(|x| 2.0 * x);
        (self.una_vez(cuenta).into_iter().chain(trozo)).reduce(f64::min)
    }

    /// `lote`, lo que vale uno de ese contrato, en dólares.
    pub(super) fn a_trozos(&self, peso: f64, hay: f64, cuenta: f64, total: f64, lote: f64) -> f64 {
        a_trozos(peso, hay, self.trozo(cuenta).map(|x| da(x, lote) / total))
    }
}

/// Lo que cambia con la bolsa cerrada desde cierto dinero. Lo que no se dice va como digan las opciones.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cierra {
    /// Desde cuánto dinero en la cuenta, en dólares.
    desde: f64,
    /// Lo que se pone entre todos, en veces la cuenta. Más que lo de siempre, nunca.
    veces: Option<f64>,
    /// Cuánto más apartado que uno de dentro tiene que estar uno de fuera para quitarle el sitio, en desviaciones.
    margen: Option<f64>,
    /// Lo más que se pone en un contrato, en partes de la cuenta, y lo que se puede llevar de ella su peor salto.
    en_uno: Option<f64>,
    pierde: Option<f64>,
    /// De lo que se negocia de un contrato en un día, la parte que se lleva como mucho.
    suyo: Option<f64>,
    /// Lo más que se inclina hacia un lado lo que se lleva, en partes de lo que se pone entre todos.
    inclina: Option<f64>,
    /// Máximo por sentido del riesgo, en veces el capital de cierre.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) lado: Option<f64>,
    /// Lo más que se añade a un contrato en cada decisión, y lo más que se suelta de lo que ya no se quiere. Sin decirlo, todo de
    /// una vez: con mucho dinero, eso sólo se llena entero cuando quien lo llena sabe algo.
    entra: Option<Parte>,
    sale: Option<Parte>,
    /// Con ella, cuánto llevar de cada contrato sale de mirarlos todos a la vez: es lo que pesa el riesgo contra la ganancia.
    /// Entonces `margen` no cuenta. PALANCA_QUE_SALE_SOLA_20261228.md.
    aversion: Option<f64>,
    /// Y con ésta, el total no tiene más tope que el riesgo y la garantía que pide Binance, que ocupa esta parte de la cuenta.
    pub(super) garantia: Option<f64>,
}

impl Cierra {
    /// Mirar a todos a la vez con esa aversión, y sin más tope que esa garantía. Con ceros, lo de siempre.
    pub(super) fn de_todos(aversion: f64, garantia: f64) -> Self {
        let si = |x: f64| Some(x).filter(|x| *x > 0.0);
        Self {
            aversion: si(aversion),
            garantia: si(garantia),
            ..Self::default()
        }
    }

    /// La que se escribe suelta, como la dice el programa al operar.
    pub fn lee(texto: &str) -> Option<Self> {
        serde_json::from_str(texto).ok().filter(Self::vale)
    }

    fn vale(&self) -> bool {
        (0.0..f64::INFINITY).contains(&self.desde)
            && entre(self.veces, 1.0, 20.0)
            && entre(self.margen, 0.05, 1.0)
            && entre(self.en_uno, 0.05, 1.2)
            && entre(self.pierde, 0.01, 0.2)
            && entre(self.suyo, 0.0005, 0.05)
            && entre(self.inclina, 0.05, 0.6)
            && entre(self.lado, 1.0, 14.0)
            && self.entra.is_none_or(vale_parte)
            && self.sale.is_none_or(vale_parte)
            && entre(self.aversion, 5.0, 1_000.0)
            && entre(self.garantia, 0.5, 0.9)
            && (self.aversion.is_some() || self.garantia.is_none())
    }

    pub(super) fn cambia(&self, r: &mut Reparto) {
        mira_a_todos(r, self.aversion, self.garantia);
        r.margen = self.margen.unwrap_or(r.margen);
        r.en_uno = self.en_uno.unwrap_or(r.en_uno);
        r.quita = self.pierde.unwrap_or(r.quita);
        r.suyo = self.suyo.unwrap_or(r.suyo);
        r.inclina = self.inclina.unwrap_or(r.inclina);
    }

    /// Lo que se pone entre todos, en veces la cuenta, si lo de siempre son `veces`.
    pub(super) fn veces(&self, veces: f64) -> f64 {
        self.veces.map_or(veces, |x| x.min(veces))
    }

    /// Lo más que se añade a un contrato de una vez con esta cuenta, en dólares, si se entra por partes.
    pub(super) fn partes(&self, cuenta: f64) -> Option<f64> {
        self.entra.map(|x| de_la_cuenta(x, cuenta))
    }

    /// De qué dinero es una orden corriente, si se va por partes: su cuarta parte es lo menos que se manda, y un trozo de los que
    /// se sueltan tiene que dar para una orden.
    pub(super) fn orden(&self, cuenta: f64) -> Option<f64> {
        let trozo = self.sale.map(|x| 2.0 * de_la_cuenta(x, cuenta));
        self.partes(cuenta)
            .into_iter()
            .chain(trozo)
            .reduce(f64::min)
    }

    pub(super) fn a_trozos(&self, peso: f64, hay: f64, cuenta: f64, total: f64, lote: f64) -> f64 {
        let trozo = self.sale.map(|x| da(de_la_cuenta(x, cuenta), lote) / total);
        a_trozos(peso, hay, trozo)
    }
}

/// Las reglas por orden de dinero, con la bolsa abierta y cerrada, y los contratos en los que no se abre con ella abierta porque
/// ahí no pagan.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Repartidor {
    #[serde(default)]
    #[allow(dead_code)]
    origen_noche: Option<(f64, String)>,
    #[serde(default)]
    pub(super) quita: BTreeSet<String>,
    /// Con qué parte de la cuenta se trabaja con la bolsa abierta, y con cuál con ella cerrada: con la otra, como si no estuviera.
    /// Con cero no se abre nada, y lo que haya se va soltando como siempre.
    #[serde(default = "entera")]
    pone: [f64; 2],
    /// Hasta qué momento se fía uno del archivo entero, en milisegundos: después se pone la mitad. Quien lo escriba cada noche lo
    /// alarga cada noche, y si deja de hacerlo la cartera no se queda para siempre con lo último que dijo.
    caduca: Option<u64>,
    /// Desde cuántos dólares en la cuenta abren los modelos de monedas. Con menos, los mínimos de cada contrato no dejan repartir
    /// entre cien y saldrían unas pocas, que no es lo que se ha medido: sólo sueltan lo que lleven.
    #[serde(default)]
    pub(super) monedas: f64,
    reglas: Vec<Manda>,
    #[cfg(feature = "repaso-noche")]
    #[serde(skip)]
    pub(super) notas: Option<Arc<Mutex<abierta::Tabla>>>,
    #[serde(default)]
    cierres: Vec<Cierra>,
}

fn entera() -> [f64; 2] {
    [1.0; 2]
}

/// Cuál manda con esa cuenta si cada una vale desde ese dinero. La que ya mandaba sigue hasta que el dinero se aparta un diez por
/// ciento de su escalón, para no cambiar de regla en cada vaivén.
fn toca(desde: &[f64], cuenta: f64, antes: Option<usize>) -> usize {
    let sigue = |i: &usize| {
        let techo = desde.get(i + 1).map_or(f64::INFINITY, |x| 1.1 * x);
        desde.get(*i).is_some_and(|x| 0.9 * x <= cuenta) && cuenta < techo
    };
    let nueva = || desde.iter().rposition(|x| *x <= cuenta).unwrap_or(0);
    antes.filter(sigue).unwrap_or_else(nueva)
}

impl Repartidor {
    /// Compara igual que ensayos, también cuando se omiten valores por defecto.
    pub fn distintas<'a>(textos: impl Iterator<Item = &'a str>) -> bool {
        let mut vistas = Vec::new();
        for texto in textos {
            let Ok(m) = serde_json::from_str::<Manda>(texto) else {
                return false;
            };
            if vistas.contains(&m) {
                return false;
            }
            vistas.push(m);
        }
        true
    }

    /// ¿La cartera haría caso a este archivo? Quien lo escribe lo pregunta antes.
    pub fn admite(bytes: &[u8]) -> bool {
        Self::lee(bytes).is_some()
    }

    pub(super) fn lee(bytes: &[u8]) -> Option<Self> {
        let mut r: Self = serde_json::from_slice(bytes).ok()?;
        let todos = r.reglas.iter_mut().filter(|m| m.aversion.is_some());
        todos.for_each(|m| m.gana = 0.0);
        let suben = |v: Vec<f64>| v[0] == 0.0 && v.windows(2).all(|p| p[0] < p[1]);
        let bien = !r.reglas.is_empty()
            && suben(r.reglas.iter().map(|x| x.desde).collect())
            && (r.cierres.is_empty() || suben(r.cierres.iter().map(|x| x.desde).collect()))
            && r.reglas.iter().all(Manda::vale)
            && r.cierres.iter().all(Cierra::vale)
            && r.pone
                .iter()
                .all(|x| *x == 0.0 || (0.005..=1.0).contains(x))
            && (0.0..=1e9).contains(&r.monedas)
            && r.quita.iter().all(|s| contrato_usdt(s));
        bien.then_some(r)
    }

    /// La parte de la cuenta que se pone en ese momento.
    pub(super) fn pone(&self, abierta: bool, ahora: u64) -> f64 {
        let vale = if self.caduca.is_some_and(|x| ahora >= x) {
            0.5
        } else {
            1.0
        };
        vale * self.pone[usize::from(!abierta)]
    }

    /// Cuál manda con la bolsa abierta y esa cuenta, y su sitio en la lista.
    pub(super) fn manda(&self, cuenta: f64, antes: Option<usize>) -> (usize, Manda) {
        let desde: Vec<_> = self.reglas.iter().map(|x| x.desde).collect();
        let i = toca(&desde, cuenta, antes);
        (i, self.reglas[i])
    }

    /// ¿Con algún dinero se mira a todos a la vez con la bolsa cerrada?
    pub(super) fn a_la_vez(&self) -> bool {
        self.cierres.iter().any(|x| x.aversion.is_some())
    }

    /// ¿Con algún dinero se mira lo que cuesta de verdad cada orden?
    pub(super) fn mira_lo_que_cuesta(&self) -> bool {
        self.reglas.iter().any(|x| x.coste > 0.0)
    }

    /// Y cuál con la bolsa cerrada, si el archivo dice algo.
    pub(super) fn cierra(&self, cuenta: f64, antes: Option<usize>) -> Option<(usize, Cierra)> {
        let desde: Vec<_> = self.cierres.iter().map(|x| x.desde).collect();
        let i = toca(&desde, cuenta, antes);
        Some((i, *self.cierres.get(i)?))
    }
}

#[cfg(feature = "repaso-noche")]
impl Repartidor {
    /// Una tabla nueva por noche. Cada alternativa queda fija y trabaja con el saldo entero.
    pub fn ensayos(
        &mut self,
        saldo: f64,
        intervalo: (u64, u64),
        quita: &[String],
        textos: &[&str],
        por_precio: bool,
    ) -> Resultado<(f64, usize, Vec<Arc<Self>>)> {
        let parte = self.pone(true, intervalo.0);
        if parte != self.pone(true, intervalo.1) {
            return Err("cambió la parte al caducar el repartidor".into());
        }
        if self.quita != quita.iter().cloned().collect::<BTreeSet<_>>() {
            return Err("las exclusiones de la regla operada no coinciden con el libro".into());
        }
        let capital = if parte > 0.0 { saldo * parte } else { saldo };
        let activa = self.manda(capital, None).1;
        self.notas = Some(Arc::new(Mutex::new(abierta::Tabla::nueva(por_precio))));
        let mut operada = None;
        let mut reglas = Vec::new();
        for (i, texto) in textos.iter().enumerate() {
            let mut m: Manda = serde_json::from_str(texto).map_err(|e| e.to_string())?;
            if !m.vale() {
                return Err("regla nocturna inválida".into());
            }
            if self.origen_noche.is_some() {
                m.desde = 0.;
            }
            if m == activa && operada.replace(i).is_some() {
                return Err("dos identificadores para la regla operada".into());
            }
            m.desde = 0.0;
            reglas.push(Arc::new(Self {
                quita: self.quita.clone(),
                pone: entera(),
                monedas: self.monedas,
                caduca: None,
                origen_noche: None,
                reglas: vec![m],
                cierres: vec![],
                notas: self.notas.clone(),
            }));
        }
        let i = operada.ok_or("la regla operada no figura en el escalón del libro")?;
        Ok((parte, i, reglas))
    }

    pub fn origen_noche(&self) -> Option<(f64, String)> {
        self.origen_noche.clone()
    }

    pub fn es_unica(&self) -> bool {
        self.reglas.len() == 1
    }

    pub fn recuento_notas(&self) -> (u64, u64) {
        self.notas.as_ref().map_or((0, 0), |tabla| {
            let t = tabla.lock().unwrap();
            (t.calculadas, t.reutilizadas)
        })
    }
}

/// La regla de entre semana, si se pide. Sin archivo ni huella, `None`: como siempre.
pub fn repartidor(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
) -> Resultado<Option<Arc<Repartidor>>> {
    let Some((bytes, huella)) = firmado(ruta, firmada)? else {
        return Ok(None);
    };
    let r = Repartidor::lee(&bytes).ok_or("la regla de entre semana está dañada")?;
    let (n, cierres, quita) = (r.reglas.len(), r.cierres.len(), r.quita.len());
    println!("BOLSA REPARTIDOR reglas={n} cierres={cierres} quita={quita} sha256={huella}");
    let ([abierta, cerrada], caduca) = (r.pone, r.caduca.map_or("no".into(), |x| x.to_string()));
    println!("BOLSA PONE abierta={abierta} cerrada={cerrada} caduca={caduca}");
    if r.monedas > 0.0 {
        println!("MONEDAS desde={} dólares", r.monedas);
    }
    Ok(Some(Arc::new(r)))
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    #[test]
    fn se_liquida_el_resto_en_el_limite_del_trozo() {
        assert_eq!(a_trozos(0.0, 160.0, Some(100.0)), 0.0);
    }

    #[test]
    fn conserva_el_escalon_en_el_noventa_por_ciento() {
        assert_eq!(toca(&[0.0, 700.0], 630.0, Some(1)), 1);
    }

    fn lee(v: Value) -> Option<Repartidor> {
        Repartidor::lee(v.to_string().as_bytes())
    }

    // Cae si se comparte el escalón, se exige lado o se relaja cualquiera de los dos rangos.
    #[test]
    fn lado_es_independiente_en_cada_escalon() {
        for x in [0, 1, 14, 20] {
            let bien = x == 1 || x == 14;
            assert_eq!(lee(json!({"reglas":[{"lado":x}]})).is_some(), bien);
            assert_eq!(
                lee(json!({"reglas":[{}],"cierres":[{"lado":x}]})).is_some(),
                bien
            );
        }
        let r = lee(json!({"reglas":[{},{"desde":40000,"lado":4}],
                           "cierres":[{},{"desde":40000,"lado":3}]}))
        .unwrap();
        for (capital, dia, noche) in [(6415., None, None), (40000., Some(4.), Some(3.))] {
            assert_eq!(r.manda(capital, None).1.lado, dia);
            assert_eq!(r.cierra(capital, None).unwrap().1.lado, noche);
        }
    }

    /// El caso que debe fallar: un archivo con una cifra que no vale, un nombre mal escrito o sin regla para el poco dinero
    /// arranca como si nada.
    #[test]
    fn la_regla_se_escribe_entera_y_con_cifras_que_valgan() {
        let siempre = lee(json!({"reglas": [{}]})).unwrap();
        assert_eq!(siempre.manda(50.0, None), (0, Manda::siempre(None)));
        assert!(
            siempre.quita.is_empty()
                && [true, false]
                    .iter()
                    .all(|x| siempre.pone(*x, u64::MAX) == 1.0)
        );
        let pone = |v: Value| {
            lee(json!({"pone": v, "reglas": [{}]})).map(|r| [r.pone(true, 0), r.pone(false, 0)])
        };
        assert_eq!(pone(json!([0.5, 0])), Some([0.5, 0.0]));
        assert_eq!(pone(json!([0.005, 1])), Some([0.005, 1.0]));
        for mal in [
            json!([1.1, 1]),
            json!([1, 0.004]),
            json!([-0.1, 1]),
            json!([1]),
            json!(1),
        ] {
            assert_eq!(pone(mal.clone()), None, "{mal}");
        }
        let monedas = |v: Value| lee(json!({"monedas": v, "reglas": [{}]})).map(|r| r.monedas);
        assert_eq!(lee(json!({"reglas": [{}]})).unwrap().monedas, 0.0);
        assert_eq!(monedas(json!(1000)), Some(1000.0));
        for mal in [json!(-1), json!(1.1e9), json!("mil"), json!(null)] {
            assert_eq!(monedas(mal.clone()), None, "{mal}");
        }
        // Pasada su hora se pone la mitad de lo que decía, con la bolsa abierta y con ella cerrada
        let r = lee(json!({"pone": [1, 0.5], "caduca": 1_000, "reglas": [{}]})).unwrap();
        let en = |ahora| [r.pone(true, ahora), r.pone(false, ahora)];
        assert_eq!((en(999), en(1_000)), ([1.0, 0.5], [0.5, 0.25]));
        assert!(lee(json!({"caduca": "nunca", "reglas": [{}]})).is_none());
        let r = lee(json!({"quita": ["AUSDT"], "reglas": [
            {"dolares": 400, "parte": [0.05, 60, 1500], "aguanta": 120, "gana": 40},
            {"desde": 700, "dolares": 32000, "suyo": 0.01, "parte": [0.05, 60, 1500], "suelta": 2, "nota": 14, "senal": 8,
             "antes": 150, "aguanta": 480, "contra": 30, "gana": 0}]}));
        let r = r.unwrap();
        assert_eq!(r.quita, BTreeSet::from(["AUSDT".to_owned()]));
        let (i, m) = r.manda(6_550.0, None);
        assert_eq!((i, m.partes(6_550.0)), (1, Some(327.5)));
        assert_eq!(r.manda(50.0, None).1.partes(50.0), Some(60.0));
        assert_eq!(m.partes(1e6), Some(1_500.0));
        assert_eq!(m.una_vez(1e6), Some(1_500.0));
        assert_eq!(r.manda(50.0, None).1.una_vez(50.0), Some(60.0));
        assert_eq!(Manda::siempre(Some(40.0)).una_vez(50.0), Some(40.0));
        assert_eq!(Manda::siempre(None).una_vez(50.0), None);
        for (campo, valen, no_valen) in [
            ("trabaja", vec![json!(50)], vec![json!(49), json!(2e9)]),
            ("dolares", vec![json!(10)], vec![json!(9), json!("10")]),
            ("suyo", vec![json!(0.02)], vec![json!(0.0), json!(0.06)]),
            (
                "parte",
                vec![json!([0, 10, 10])],
                vec![
                    json!([0, 9, 10]),
                    json!([0.1, 20, 10]),
                    json!([2, 10, 20]),
                    json!(60),
                ],
            ),
            // Sin partes no se sabe de cuánto es un trozo
            ("suelta", vec![json!(0)], vec![json!(2)]),
            ("nota", vec![json!(100)], vec![json!(5), json!(101)]),
            ("senal", vec![json!(240)], vec![json!(241), json!(-1)]),
            (
                "antes",
                vec![json!(0), json!(570)],
                vec![json!(-1), json!(571)],
            ),
            (
                "aguanta",
                vec![json!(15), json!(600)],
                vec![json!(14), json!(601)],
            ),
            ("contra", vec![json!(30)], vec![json!(5), json!(101)]),
            (
                "gana",
                vec![json!(0), json!(5), json!(1000)],
                vec![json!(4), json!(1001)],
            ),
            (
                "por_nota",
                vec![json!(0), json!(10)],
                vec![json!(-1), json!(11)],
            ),
            ("completa", vec![json!(0.02)], vec![json!(0.0), json!(1)]),
            (
                "veces",
                vec![json!(1), json!(20)],
                vec![json!(0.9), json!(21)],
            ),
            (
                "en_uno",
                vec![json!(0.05), json!(2)],
                vec![json!(0.04), json!(2.1)],
            ),
            (
                "pierde",
                vec![json!(0.01), json!(0.5)],
                vec![json!(0.0), json!(0.6)],
            ),
            ("inclina", vec![json!(0.15)], vec![json!(0.0), json!(0.6)]),
            (
                "con_ella",
                vec![json!(5), json!(200)],
                vec![json!(4), json!(201), json!(true)],
            ),
            (
                "lado",
                vec![json!(1), json!(14)],
                vec![json!(0.9), json!(15)],
            ),
            (
                "cruza",
                vec![json!([4, 10]), json!([200, 1000])],
                vec![
                    json!([3.9, 150]),
                    json!([45, 9]),
                    json!([45, 1001]),
                    json!(45),
                ],
            ),
            (
                "aversion",
                vec![json!(5), json!(40), json!(1000)],
                vec![json!(4), json!(1001), json!([40])],
            ),
            ("desde", vec![], vec![json!(1), json!(-1)]),
            ("otra", vec![], vec![json!(1)]),
        ] {
            for (x, vale) in
                (valen.iter().map(|x| (x, true))).chain(no_valen.iter().map(|x| (x, false)))
            {
                let r = lee(json!({"reglas": [{campo: x}]}));
                assert_eq!(r.is_some(), vale, "{campo} {x}");
            }
        }
        for (suelta, vale) in [(0.1, false), (0.2, true), (20.0, true), (21.0, false)] {
            let r = lee(json!({"reglas": [{"parte": [0.1, 20, 60], "suelta": suelta}]}));
            assert_eq!(r.is_some(), vale, "{suelta}");
        }
        // Un escalón no trabaja con menos dinero del que hace falta para llegar a él
        for (trabaja, vale) in [(699, false), (700, true)] {
            let r = json!({"reglas": [{}, {"desde": 700, "trabaja": trabaja}]});
            assert_eq!(lee(r).is_some(), vale, "{trabaja}");
        }
        // Lo que sólo sirve si se mira a todos a la vez
        for (regla, vale) in [
            (json!({"aversion": 25, "tras": 0}), true),
            (json!({"aversion": 25, "tras": 390}), true),
            (json!({"aversion": 25, "tras": 391}), false),
            (json!({"tras": 60}), false),
            (json!({"aversion": 25, "coste": 0.5}), true),
            (json!({"aversion": 25, "coste": 1.1}), false),
            (json!({"coste": 0.5}), false),
            (json!({"coste": 0}), true),
            (json!({"aversion": 25, "sigue": 1}), true),
            (json!({"aversion": 25, "sigue": 1.1}), false),
            (json!({"sigue": 1}), false),
            (json!({"sigue": 0}), true),
            (json!({"aversion": 25, "garantia": 0.9}), true),
            (json!({"aversion": 25, "garantia": 0.95}), false),
            (json!({"garantia": 0.9}), false),
            (json!({"aversion": 25, "parte": [0.05, 60, 400]}), false),
            (json!({"aversion": 25, "cruza": [30, 100]}), false),
            (json!({"aversion": 25, "con_ella": 30}), false),
        ] {
            let r = lee(json!({ "reglas": [regla] }));
            assert_eq!(r.is_some(), vale, "{regla}");
        }
        assert!(lee(json!({"reglas": []})).is_none());
        assert!(lee(json!({"reglas": [{}, {"desde": 700}, {"desde": 700}]})).is_none());
        assert!(lee(json!({"quita": ["ausdt"], "reglas": [{}]})).is_none());
        assert!(repartidor(None, Some("sola".into())).is_err());
    }

    /// El caso que debe fallar: con la cuenta en el escalón, cada vaivén cambia de regla y lo que se aguantaba se suelta.
    #[test]
    fn la_que_manda_sigue_mientras_el_dinero_ronda_su_escalon() {
        let r = lee(json!({"reglas": [{}, {"desde": 700}, {"desde": 10_000}]})).unwrap();
        for (cuenta, antes, manda) in [
            (699.0, None, 0),
            (700.0, None, 1),
            (769.0, Some(0), 0),
            (771.0, Some(0), 1),
            (631.0, Some(1), 1),
            (629.0, Some(1), 0),
            (50_000.0, Some(0), 2),
            (50.0, Some(2), 0),
            // De un archivo con más reglas que éste
            (800.0, Some(7), 1),
        ] {
            assert_eq!(r.manda(cuenta, antes).0, manda, "{cuenta} {antes:?}");
        }
    }

    /// El caso que debe fallar: un archivo con una cifra de los cierres que no vale arranca como si nada, o con el dinero en el
    /// escalón cada vaivén cambia de regla.
    #[test]
    fn la_regla_de_los_cierres_se_escribe_igual_de_bien() {
        let con = |cierres: Value| lee(json!({"reglas": [{}], "cierres": cierres}));
        let r = con(
            json!([{"margen": 0.1}, {"desde": 5_000, "veces": 7, "margen": 0.25, "en_uno": 0.84, "pierde": 0.135,
            "suyo": 0.005, "inclina": 0.45, "entra": [0.06, 60, 6_000], "sale": [0.03, 60, 3_000]}]),
        );
        let r = r.unwrap();
        assert_eq!(con(json!([])).unwrap().cierra(50.0, None), None);
        for (cuenta, antes, manda) in [
            (50.0, None, 0),
            (5_000.0, None, 1),
            (5_400.0, Some(0), 0),
            (5_600.0, Some(0), 1),
            (4_600.0, Some(1), 1),
            (4_400.0, Some(1), 0),
        ] {
            assert_eq!(r.cierra(cuenta, antes).unwrap().0, manda, "{cuenta}");
        }
        let (_, c) = r.cierra(20_000.0, None).unwrap();
        assert_eq!(
            (c.partes(20_000.0), c.partes(1e6)),
            (Some(1_200.0), Some(6_000.0))
        );
        assert_eq!((c.veces(14.0), c.veces(5.0)), (7.0, 5.0));
        // Un trozo de los que se sueltan da para dos órdenes: aquí manda lo que se añade, y sin decirlo, el trozo
        assert_eq!(c.orden(20_000.0), Some(1_200.0));
        let suelta = Cierra { entra: None, ..c };
        assert_eq!(
            (suelta.orden(20_000.0), suelta.partes(20_000.0)),
            (Some(1_200.0), None)
        );
        assert_eq!(
            Cierra {
                sale: None,
                ..suelta
            }
            .orden(20_000.0),
            None
        );
        assert!(
            (c.a_trozos(0.0, -0.2, 20_000.0, 140_000.0, 1.0) + 0.2 - 600.0 / 140_000.0).abs()
                < 1e-12
        );
        // Lo que dice el programa al operar se vuelve a leer igual
        assert_eq!(Cierra::lee(&json!(c).to_string()), Some(c));
        for mal in [
            json!([{"desde": 700}]),
            json!([{}, {"desde": 700}, {"desde": 700}]),
            json!([{"desde": -1}]),
            json!([{"parte": [0.05, 60, 400]}]),
            json!([{"veces": 0.5}]),
            json!([{"veces": 21}]),
            json!([{"margen": 0}]),
            json!([{"en_uno": 1.3}]),
            json!([{"pierde": 0.3}]),
            json!([{"suyo": 0.1}]),
            json!([{"inclina": 0.7}]),
            json!([{"entra": [0.05, 5, 60]}]),
            json!([{"sale": [2, 60, 400]}]),
            json!([{"aversion": 4}]),
            json!([{"aversion": 1_001}]),
            json!([{"aversion": 25, "garantia": 0.95}]),
            json!([{"garantia": 0.9}]),
            json!({}),
        ] {
            assert!(con(mal.clone()).is_none(), "{mal}");
        }
        assert_eq!(Cierra::lee(r#"{"margen":3}"#), None);
    }

    /// Con una cuenta de mil, trozos de 120. El caso que debe fallar: soltar de golpe, o dejar un resto que no da para otra orden.
    #[test]
    fn lo_que_ya_no_se_quiere_se_suelta_en_trozos() {
        let m = Manda {
            parte: Some([0.05, 60.0, 1_500.0]),
            suelta: 2.0,
            ..Default::default()
        };
        for (peso, hay, queda) in [
            (0.0, 0.6, 0.48),
            (0.0, -0.6, -0.48),
            (0.0, 0.19, 0.0),
            (0.5, 0.6, 0.5),
            (0.3, 0.6, 0.48),
            // Del otro lado primero se vacía
            (-0.4, 0.6, 0.48),
            (0.8, 0.6, 0.8),
            (0.4, 0.0, 0.4),
        ] {
            let va = m.a_trozos(peso, hay, 1_000.0, 1_000.0, 1.0);
            assert!((va - queda).abs() < 1e-12, "{peso} {hay}: {va}");
        }
        // Con lotes de cien dólares, dos. Con los de trescientos no da para dos veces, y sale entero
        for (lote, queda) in [(f64::NAN, 0.48), (100.0, 0.4), (300.0, 0.0)] {
            let va = m.a_trozos(0.0, 0.6, 1_000.0, 1_000.0, lote);
            assert!((va - queda).abs() < 1e-12, "{lote}: {va}");
        }
        assert!(m.a_trozos(f64::NAN, 0.6, 1_000.0, 1_000.0, 1.0).is_nan());
        let entero = Manda { suelta: 0.0, ..m };
        assert_eq!(entero.a_trozos(0.0, 0.6, 1_000.0, 1_000.0, 1.0), 0.0);
    }
}
