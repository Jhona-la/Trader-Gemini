//! La cartera de verdad contra el libro que grabó la captura, segundo a segundo: los mismos modelos, la misma mesa y
//! las mismas órdenes que en Testnet, con un Binance que sólo existe aquí. No toca la red.
//!
//! TG_SIMULA=CARPETA TG_SIMULA_MODELOS=modelos.bin cargo test --release --lib cartera_viva::simula -- --ignored --nocapture
//!
//! Con TG_SIMULA_IDEAL=1 todo se llena al momento, a mitad del libro y gratis: lo que falta hasta ahí es lo que cuesta operar.
//!
//! Con TG_SIMULA_BOLSA=1 opera los contratos de bolsa que traiga la CARPETA, con la bolsa cerrada, y no pide modelos.
//! Entiende TG_CARTERA_BOLSA_APRENDIDO, su huella, TG_CARTERA_BOLSA_CADA, TG_CARTERA_BOLSA_EN_UNO y TG_CARTERA_RECOGE, como
//! el programa.
//!
//! Con TG_SIMULA_PAREJAS=N las N primeras monedas tienen además su otro contrato, con el mismo libro, y el de USDC cobra
//! 4 puntos básicos más al día. TG_CARTERA_PAREJAS dice cuántas veces el capital se lleva en ellas.
//!
//! Con la bolsa abierta hace falta además minutos.bin [moneda][minuto][precio, índice], de f32, lo que valían el contrato y su
//! acción al acabar cada minuto. `minutos` en eje.json dice cuándo empieza, dos días antes como poco. Lo aprendido va en
//! TG_CARTERA_BOLSA_SEMANA. Si además hay indice/HORA.bin [segundo][moneda], el índice de cada momento sale de ahí; si no, es
//! el del último minuto acabado, y decidiendo varias veces por minuto llega viejo.
//!
//! Con TG_SIMULA_GOLPE=MS,PARTE, desde ese milisegundo todo vale esa parte de lo que valía. Con 0.9, un desplome del 10 %.
//!
//! CARPETA la prepara prepara.py: velas.bin [moneda][hora][cierre, alto, bajo, dólares, operaciones, compras, prima, pago],
//! libro/HORA.bin [segundo o minuto][moneda][compra, venta, marca], reglas.json (exchangeInfo), monedas.txt y eje.json.
//! Si el libro sale de las operaciones y no de la captura, trae dos columnas más, el precio más bajo y el más alto de ese
//! rato, y `columnas` en eje.json lo dice: ahí una orden se llena sólo si se ha operado más allá de su precio, y no cuenta
//! lo del segundo en que llegó. Con siete trae también lo vendido y lo comprado cruzando en ese segundo, en unidades: con
//! TG_SIMULA_PARTE=0.3 una orden sólo se lleva esa parte, y lo que falte espera. Sirve para saber cuánto dinero cabe.
//! Si además hay tratos/HORA.bin, filas de f32 [segundo, moneda, precio, cantidad, negativa si cruzó quien vendía] en ese
//! orden, la parte es de lo que pasó de largo de su precio, y no de todo lo de ese segundo.
//!
//! Con cola/HORA.zip de ticks_a_simula.py se reproducen el libro y los tratos al ms. Un hueco impide
//! ejecutar. TG_SIMULA_PARTE mantiene el reparto de las siete columnas.
//!
//! Sin cola, una orden que espera se llena sólo cuando el otro lado del libro llega a
//! su precio, nunca antes, y entonces entera. Una a mercado paga el mejor precio del otro lado. Cada respuesta tarda un
//! segundo, o los milisegundos de TG_SIMULA_TARDA. Las horas que la captura no tiene son un corte de internet.
use super::*;
use serde_json::json;

/// Lo que se paga por esperar y por cruzar, en puntos básicos.
const EN_USDT: [f64; 2] = [2.0, 5.0];
/// En un contrato en USDC no es 0 y 4: allí se mueve menos, y que lleguen a la orden cuesta 0,76 más que en el libro
/// grabado, que es el del contrato en USDT. Medido con velas de un minuto: PREREGISTRO_CONTRATOS_USDC.md.
const EN_USDC: [f64; 2] = [0.76, 4.76];
/// Desde el 31 de marzo de 2026 y hasta nuevo aviso, pagando con BNB.
const DE_BOLSA: [f64; 2] = [0.0, 3.6];

struct Orden {
    moneda: usize,
    lado: Lado,
    cantidad: f64,
    /// Sin precio, a mercado.
    precio: Option<f64>,
    llenado: f64,
    viva: bool,
    /// El segundo en que llegó o volvió al final de la cola.
    desde: u64,
    /// De quien mejoró su precio al verla. Se lleva lo primero de cada trato que llegue hasta ella.
    ajeno: u64,
}

impl Orden {
    fn gasta_ajeno(&mut self, q: u64) -> u64 {
        let comen = self.ajeno.min(q);
        self.ajeno -= comen;
        comen
    }
}

/// Lo que se ha movido, para la cuenta del final. En dólares.
#[derive(Default, Debug)]
struct Suma {
    #[cfg(feature = "repaso-noche")]
    volumen: std::collections::BTreeMap<usize, f64>,
    esperando: f64,
    cruzando: f64,
    comisiones: f64,
    pagos: f64,
    llenas: u32,
    de_paso: u32,
    rechazadas: u32,
}

/// De dónde salió la orden, a cuánto se mira, el contrato, lo llenado con su signo, el precio y lo que cobró Binance.
type Plazo = (usize, usize, usize, f64, f64, f64);
// Una vida por turno. Al mover empieza otra con el resto, aunque conserve el id.
#[derive(Default)]
struct Diario {
    pedidos: BTreeMap<(u64, u64), String>,
    vivas: BTreeMap<u64, usize>,
    citas: BTreeMap<u64, Vec<(usize, usize)>>,
    // Datos del alta, cantidad de este turno, libro, compra y desenlace.
    filas: Vec<(String, f64, usize, bool, Vida)>,
}
#[derive(Default)]
struct Vida {
    llenado: u64,
    tramos: Vec<String>,
    fin: String,
    precios: [f64; 6],
}
#[derive(Default)]
struct Medidas {
    diario: Option<Box<Diario>>,
    mensajes: u64,
    despertares: u64,
    #[cfg(feature = "repaso-noche")]
    silencio: u64,
    #[cfg(test)]
    peso: usize,
    #[cfg(test)]
    enviadas: u64,
    #[cfg(test)]
    disparadas: u64,
    proxima_marca: u64,
    #[cfg(test)]
    cierres: Vec<(u64, String, String, f64)>,
    #[cfg(test)]
    retiradas: u64,
    relojes: BTreeMap<usize, u64>,
    ultima: u64,
    por_aviso: bool,
    decisiones: [u64; 2],
    ordenes: [u64; 2],
    llenados: [u64; 2],
    extra: BTreeSet<u64>,
    plazos: BTreeMap<u64, Vec<Plazo>>,
    cambio: [[(f64, f64); 3]; 2],
    averias: [u64; 4],
}

/// Lo que le puede pasar a una llamada con TG_SIMULA_AVERIAS.
#[derive(Clone, Copy, Debug)]
enum Averia {
    NoLlega,
    SinCupo,
    /// Llega y se atiende, pero la respuesta se pierde.
    Callada,
    Tarde,
}

impl Medidas {
    fn cita(&mut self, t: u64, j: usize, k: usize) {
        self.plazos.entry(t).or_default();
        let d = self.diario.as_mut().unwrap();
        d.citas.entry(t).or_default().push((j, k));
    }
    fn termina(&mut self, id: u64, ms: u64, fin: &str) {
        let Some(d) = &mut self.diario else { return };
        let Some(j) = d.vivas.remove(&id) else { return };
        d.filas[j].4.fin = format!("{fin},{ms}");
        for (k, n) in [0, 1, 5, 15].into_iter().enumerate() {
            self.cita(ms + n * MINUTO_MS, j, k);
        }
    }
    fn valora(&mut self, c: &Cola, hasta: u64) {
        while matches!(self.plazos.first_key_value(), Some((&t, _)) if t <= hasta) {
            let (t, lista) = self.plazos.pop_first().unwrap();
            if let Some(d) = &mut self.diario {
                for (j, k) in d.citas.remove(&t).unwrap_or_default() {
                    let (_, _, i, compra, v) = &mut d.filas[j];
                    let [b, qb, a, qa] = c.puntas[*i].unwrap_or_default();
                    if c.vale(t / 1000) && a > b && b > 0. {
                        v.precios[k] = (a + b) / 2.;
                        if k == 4 {
                            (v.precios[4], v.precios[5]) = if *compra { (a, qa) } else { (b, qb) };
                        }
                    }
                }
            }
            for (origen, k, i, q, p, pb) in lista {
                let Some([b, _, a, _]) = c.puntas[i % c.puntas.len()] else {
                    continue;
                };
                if c.vale(t / 1000) && b > 0. && a > b {
                    let (neto, total) = &mut self.cambio[origen][k];
                    *neto += q * ((b + a) * 0.5 - p) * 1e4 - q.abs() * p * pb;
                    *total += q.abs() * p;
                }
            }
        }
    }
    #[cfg(test)]
    fn resumen(&self) {
        let pb = self.cambio.map(|g| g.map(|(x, y)| x / y));
        let (mensajes, despertares) = (self.mensajes, self.despertares);
        let (decisiones, ordenes, llenados) = (self.decisiones, self.ordenes, self.llenados);
        println!("mensajes={mensajes} despertares={despertares} [reloj,despertar] decisiones={decisiones:?} ordenes={ordenes:?} llenados={llenados:?} pb_1_5_15={pb:.3?}");
    }
}
struct Estado {
    medidas: Medidas,
    /// De cada moneda, [`EN_USDT`] o [`EN_USDC`] según el contrato que traiga el catálogo.
    pb: Vec<[f64; 2]>,
    saldo: f64,
    /// Cantidad con signo y precio medio de entrada.
    posiciones: Vec<(f64, f64)>,
    marcas: Vec<f64>,
    /// Si no, la marca es el último trato.
    marca: Option<Marca>,
    ordenes: BTreeMap<u64, Orden>,
    /// Las que pueden seguir vivas. En una noche se ponen veinte mil, y en cada segundo sólo importan éstas.
    vivas: BTreeSet<u64>,
    segundo: u64,
    ms: u64,
    cola: Option<Cola>,
    hora: u64,
    libro: Option<Vec<f32>>,
    /// El índice de cada segundo de esa hora, si se grabó.
    indice: Option<Vec<f32>>,
    /// A qué precios se negoció en cada segundo, si se sabe.
    pasan: Option<Vec<f32>>,
    suma: Suma,
    /// Lo que se ha cogido ya del mejor precio de cada lado de un contrato de la cola, mientras no cambie: lo grabado sigue
    /// enseñándolo. El de comprar es el lado del que vende.
    cogido: BTreeMap<(usize, bool), f64>,
    /// Como los enseña `userTrades`: milisegundo, moneda y el resto ya en JSON.
    tratos: Vec<(u64, usize, Value)>,
}

// Cola de cada contrato, en orden de precio y, a igual precio, de llegada.
struct Turno {
    id: u64,
    ms: u64,
    prioridad: f64,
    delante: Option<u64>,
    lote: u64,
}

type Traza = (Vec<(u64, u64, usize, Lado, f64, f64)>, Vec<String>);
struct Cola {
    traza: Option<Traza>,
    datos: Vec<u8>,
    cursor: usize,
    puntas: Vec<Option<[f64; 4]>>,
    turnos: Vec<Vec<Turno>>,
}

// Misma precisión que Estado::llena, sin redondear hacia abajo un 0,3 / 0,1.
fn unidades(q: f64) -> u64 {
    (q * 1e8).round() as u64
}

impl Cola {
    const INICIO: usize = 8 + 3600;

    fn nueva(n: usize) -> Self {
        Self {
            traza: None,
            datos: vec![],
            cursor: Self::INICIO,
            puntas: vec![None; n],
            turnos: (0..n).map(|_| Vec::new()).collect(),
        }
    }

    fn carga(&mut self, ruta: &Path, hay_libro: bool) {
        use std::io::Read;
        self.cursor = Self::INICIO;
        self.datos.clear();
        if !hay_libro || !ruta.try_exists().unwrap() {
            self.puntas.fill(None);
            return;
        }
        // Cada hora empieza repitiendo el libro de la anterior: si no se olvida cuál era, lo repetido no pasa por nuevo
        let mut zip = zip::ZipArchive::new(std::fs::File::open(ruta).unwrap()).unwrap();
        let mut f = zip.by_name("cola.bin").unwrap();
        #[cfg(feature = "repaso-noche")]
        self.datos.reserve_exact(f.size() as usize + 1);
        f.read_to_end(&mut self.datos).unwrap();
        let d = &self.datos;
        assert!(d.len() >= Self::INICIO && (d.len() - Self::INICIO).is_multiple_of(40));
        assert_eq!(&d[..4], b"COL1");
        assert_eq!(
            u32::from_le_bytes(d[4..8].try_into().unwrap()) as usize,
            self.puntas.len()
        );
    }

    fn vale(&self, segundo: u64) -> bool {
        self.datos.get(8 + (segundo % 3600) as usize) == Some(&1)
    }

    fn apunta(&mut self, i: usize, id: u64, ms: u64, o: &Orden, lote: f64) {
        let [b, qb, a, qa] = self.puntas[i].unwrap();
        let (mejor, q, signo) = if o.lado == Lado::Compra {
            (b, qb, -1.0)
        } else {
            (a, qa, 1.0)
        };
        let precio = o.precio.unwrap();
        if let Some((v, _)) = &mut self.traza {
            v.push((ms, id, i, o.lado, o.cantidad, precio));
        }
        let delante = if precio == mejor {
            Some(unidades(q))
        } else {
            (signo * (precio - mejor) < 0.0).then_some(0)
        };
        let turno = Turno {
            id,
            ms,
            prioridad: signo * precio,
            delante,
            lote: unidades(lote),
        };
        assert!(turno.lote > 0);
        let fila = &mut self.turnos[i];
        fila.retain(|t| t.id != id);
        fila.push(turno);
        fila.sort_by(|a, b| a.prioridad.total_cmp(&b.prioridad));
    }

    fn trato(&mut self, e: &mut Estado, i: usize, vende: bool, p: f64, q: f64) {
        let mut queda = unidades(q);
        let mut consumido = 0;
        self.turnos[i].retain_mut(|t| {
            let o = e.ordenes.get_mut(&t.id).unwrap();
            if !o.viva || e.ms <= t.ms {
                return o.viva;
            }
            let compra = o.lado == Lado::Compra;
            let precio = o.precio.unwrap();
            // Quien vende se lleva las compras, y quien compra, las ventas
            if compra != vende || precio != p && (precio > p) != compra {
                return true;
            }
            queda -= o.gasta_ajeno(queda);
            if precio == p {
                let Some(delante) = &mut t.delante else {
                    return true;
                };
                // Las órdenes al mismo precio ven parte de la misma cola externa.
                let comen = delante.saturating_sub(consumido).min(queda);
                consumido += comen;
                *delante = delante.saturating_sub(consumido);
                queda -= comen;
            }
            let toma = queda.min(unidades(o.cantidad - o.llenado)) / t.lote * t.lote;
            if toma > 0 {
                queda -= toma;
                let pb = e.pb[o.moneda][0];
                e.llena(t.id, toma as f64 / 1e8, None, pb);
            }
            e.ordenes[&t.id].viva
        });
    }

    /// Lo nuevo de una punta que alcanza el precio de una orden nuestra se habría cruzado con ella, aunque lo grabado no lo
    /// enseñe: allí nuestra orden no estaba.
    fn toca(&mut self, e: &mut Estado, i: usize, antes: Option<[f64; 4]>) {
        let [b, qb, a, qa] = self.puntas[i].unwrap();
        let [b0, qb0, a0, qa0] = antes.unwrap_or([0.0, 0.0, f64::INFINITY, 0.0]);
        let nuevo = |mejora: bool, igual: bool, q: f64, q0: f64| {
            let habia = if igual { unidades(q0) } else { 0 };
            u64::from(mejora || igual) * unidades(q).saturating_sub(habia)
        };
        let mut hay = [
            nuevo(b > b0, b == b0, qb, qb0),
            nuevo(a < a0, a == a0, qa, qa0),
        ];
        self.turnos[i].retain(|t| {
            let o = e.ordenes.get_mut(&t.id).unwrap();
            let (compra, precio) = (o.lado == Lado::Compra, o.precio.unwrap());
            let hay = &mut hay[usize::from(compra)];
            let toca = if compra {
                a > 0.0 && a <= precio
            } else {
                b >= precio
            };
            if !o.viva || !toca {
                return o.viva;
            }
            *hay -= o.gasta_ajeno(*hay);
            let toma = (*hay).min(unidades(o.cantidad - o.llenado)) / t.lote * t.lote;
            if toma > 0 {
                *hay -= toma;
                let pb = e.pb[o.moneda][0];
                e.llena(t.id, toma as f64 / 1e8, None, pb);
            }
            e.ordenes[&t.id].viva
        });
    }
}

fn paso_de(reglas: &Value, s: &str, tipo: &str, clave: &str) -> f64 {
    let suya = filas(&reglas["symbols"])
        .unwrap()
        .iter()
        .find(|v| v["symbol"] == s)
        .unwrap();
    let filtros = filas(&suya["filters"]).unwrap();
    let f = filtros.iter().find(|f| f["filterType"] == tipo).unwrap();
    numero(&f[clave]).unwrap()
}

/// Lo que cobra de más cada pago del contrato en USDC, con tres pagos al día.
const COBRA_MAS: f64 = 4e-4 / 3.0;

struct Grabada {
    compartido: Arc<Mutex<Comun>>,
    #[cfg(test)]
    tablas: Option<String>,
    paradas: Option<Mutex<Vec<Value>>>,
    canal: Option<oido::Canal>,
    carpeta: PathBuf,
    monedas: Vec<String>,
    /// Cuántas trae el libro. Las demás son segundos contratos de algunas, cada una con la suya en `de`.
    propias: usize,
    de: Vec<usize>,
    /// Las que tienen dos contratos: la moneda, su gemelo y si éste es el de USDC.
    parejas: Vec<(String, String, bool)>,
    columnas: usize,
    /// De lo que se negocia contra una orden, la parte que se lleva. Sin decirlo, se llena entera.
    parte: Option<f64>,
    tarda: Duration,
    golpe: Option<(u64, f64)>,
    reglas: Value,
    ini: u64,
    horas: usize,
    velas: Vec<f64>,
    /// Desde cuándo, y lo que valían cada contrato y su acción al acabar cada minuto.
    minutos: (u64, Vec<f32>),
    t0: u64,
    ideal: bool,
    bolsa: bool,
    /// Con TG_SIMULA_REACCION=PARTE,DÓLARES, a esa parte de las órdenes que mejoran el libro se le pone otro delante con
    /// esos dólares. Lo grabado no reacciona a nosotros, y los demás sí: el 27 de diciembre, a una de cada tres.
    reaccion: Option<(f64, f64)>,
    /// Con TG_SIMULA_AVERIAS=SEMILLA,PARTE, esa parte de las llamadas sale mal, y cada cuatro horas Binance se calla de dos a
    /// cinco minutos. Las órdenes que ya esperan se siguen llenando. Véase [`Grabada::averia`].
    averias: Option<(u64, f64)>,
    origen: Instant,
    estado: Mutex<Estado>,
    /// Lo que se ha leído de otras plazas: plazas/upbit|coinbase/MONEDA.json, como las del reentrenador.
    plazas: Mutex<BTreeMap<(usize, String), fuera::Velas>>,
}

/// Lo de cada moneda en ese segundo, una detrás de otra. La hora trae tantas fotos como quiera.
/// La marca de Binance es la de en medio de tres: el último trato, lo que vale la acción, y eso más lo que se separa el libro, de
/// media en medio minuto. Las paradas y el dinero de la cuenta miran la marca, y un trato suelto no la mueve.
struct Marca {
    ultimos: Vec<f64>,
    separa: Vec<f64>,
}

impl Marca {
    fn nueva(n: usize) -> Self {
        Self {
            ultimos: vec![f64::NAN; n],
            separa: vec![f64::NAN; n],
        }
    }

    fn una(&mut self, i: usize, [compra, venta, ultimo]: [f64; 3], indice: f64) -> f64 {
        self.ultimos[i] = ultimo;
        if indice.is_nan() || indice <= 0.0 {
            return ultimo;
        }
        // Treinta segundos iguales tienen catorce y medio de edad media; esto, los mismos. Un libro sin un lado no cuenta
        let media = &mut self.separa[i];
        if compra > 0.0 && venta > compra {
            let hueco = (compra + venta) / 2.0 - indice;
            *media = match media.is_finite() {
                true => *media + (hueco - *media) / 15.5,
                false => hueco,
            };
        }
        if media.is_nan() {
            return ultimo;
        }
        let mut tres = [ultimo, indice, indice + *media];
        tres.sort_by(f64::total_cmp);
        tres[1]
    }
}

fn instante(libro: &Option<Vec<f32>>, segundo: u64, ancho: usize) -> Option<&[f32]> {
    let mut fotos = libro.as_ref()?.chunks_exact(ancho);
    let cual = (segundo % 3600) as usize * fotos.len() / 3600;
    fotos.nth(cual)
}

/// El libro va en f32, y leído tal cual cae la mitad de las veces por debajo de su escalón: la orden saldría un escalón
/// más lejos. Se lee con los decimales que tenía.
fn decimal(x: f32) -> f64 {
    x.to_string().parse().unwrap_or(f64::NAN)
}

#[test]
fn el_libro_cae_en_su_escalon() {
    for (x, y) in [(100.07f32, 100.07), (0.1234, 0.1234), (99_999.9, 99_999.9)] {
        assert_eq!(decimal(x), y);
    }
    assert!(decimal(f32::NAN).is_nan());
}

fn numeros<const N: usize, T>(bytes: &[u8], f: fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().map(|b| f(*b)).collect()
}

impl Grabada {
    /// Se dispone de la marca de cada segundo, no de la secuencia privada del servidor.
    /// El disparo cruza con la profundidad y la comisión del mismo libro que las demás órdenes.
    #[cfg(not(test))]
    fn protege(&self, e: &mut Estado) {
        let Some(lista) = &self.paradas else { return };
        let ahora = e.segundo * 1000;
        e.medidas.relojes.retain(|i, vence| {
            if *vence > ahora {
                return true;
            }
            for id in &e.vivas {
                if let Some(o) = e.ordenes.get_mut(id).filter(|o| o.moneda == *i) {
                    o.viva = false;
                }
            }
            false
        });
        for v in lista
            .lock()
            .unwrap()
            .iter_mut()
            .filter(|v| v["algoStatus"] == "NEW")
        {
            let Some((s, _, precio)) = parada::leer(v) else {
                continue;
            };
            let i = self.indice(s);
            let q = e.posiciones[i].0;
            if q * precio <= 0. {
                v["algoStatus"] = json!("EXPIRED");
                continue;
            }
            if (e.marcas[i] - precio.abs()) * q > 0. || !e.marcas[i].is_finite() {
                continue;
            }
            let Some((compra, venta)) = e.mejor(i, self) else {
                continue;
            };
            let [_, qb, _, qa] = e.cola.as_ref().unwrap().puntas[i].unwrap();
            let (lado, p, cantidad) = if q > 0. {
                (Lado::Venta, compra, qb)
            } else {
                (Lado::Compra, venta, qa)
            };
            let paso = paso_de(&self.reglas, s, "PRICE_FILTER", "tickSize");
            // Los identificadores de la mesa proceden de la hora. Éste dura sólo este cruce.
            let id = u64::MAX;
            let o = Orden {
                moneda: i,
                lado,
                cantidad: q.abs(),
                precio: None,
                llenado: 0.,
                viva: true,
                desde: e.segundo,
                ajeno: 0,
            };
            assert!(e.ordenes.insert(id, o).is_none());
            e.cruza(id, p, cantidad, paso, e.pb[i][1]);
            e.ordenes.remove(&id);
            v["algoStatus"] = json!("TRIGGERED");
            v["triggerTime"] = json!(ahora);
        }
    }

    #[cfg(test)]
    fn protege(&self, e: &mut Estado) {
        let Some(lista) = &self.paradas else { return };
        let ahora = e.segundo * 1000;
        e.vence_reloj(ahora, Some(lista), &self.monedas);
        for v in lista
            .lock()
            .unwrap()
            .iter_mut()
            .filter(|v| v["algoStatus"] == "NEW")
        {
            let Some((s, _, precio)) = parada::leer(v) else {
                continue;
            };
            let i = self.indice(s);
            let q = e.posiciones[i].0;
            if q * precio <= 0. {
                v["algoStatus"] = json!("EXPIRED");
                continue;
            }
            if (e.marcas[i] - precio.abs()) * q > 0. || !e.marcas[i].is_finite() {
                continue;
            }
            let Some((compra, venta)) = e.mejor(i, self) else {
                continue;
            };
            let (qb, qa) = match &e.cola {
                Some(c) => {
                    let Some([_, qb, _, qa]) = c.puntas[self.de[i]] else {
                        continue;
                    };
                    (qb, qa)
                }
                None => (q.abs(), q.abs()),
            };
            let (lado, p, cantidad) = if q > 0. {
                (Lado::Venta, compra, qb)
            } else {
                (Lado::Compra, venta, qa)
            };
            let paso = paso_de(&self.reglas, s, "PRICE_FILTER", "tickSize");
            // Los identificadores de la mesa proceden de la hora. Éste dura sólo este cruce.
            let id = u64::MAX;
            let o = Orden {
                moneda: i,
                lado,
                cantidad: q.abs(),
                precio: None,
                llenado: 0.,
                viva: true,
                desde: e.segundo,
                ajeno: 0,
            };
            assert!(e.ordenes.insert(id, o).is_none());
            let diario = e.medidas.diario.take();
            e.cruza(id, p, cantidad, paso, e.pb[i][1]);
            e.medidas.diario = diario;
            e.ordenes.remove(&id);
            e.medidas.disparadas += 1;
            let orden = v["clientAlgoId"].as_str().unwrap_or_default();
            e.medidas
                .cierres
                .push((ahora, s.to_owned(), orden.to_owned(), q));
            v["algoStatus"] = json!("TRIGGERED");
            v["triggerTime"] = json!(ahora);
        }
    }

    fn activa(&mut self, activa: bool) {
        if activa && self.estado.get_mut().unwrap().cola.is_some() {
            let c = self.canal.insert(oido::Canal::default());
            (c.grabado, c.solo_senal) = (true, true);
        }
    }
    /// Los índices de todos, que Binance manda a la vez.
    fn reparte(&self, c: &oido::Canal, xs: &[f32], ms: u64) {
        for (nombre, &x) in self.monedas.iter().zip(xs).filter(|(_, x)| **x > 0.0) {
            c.inyecta(json!({"e":"markPriceUpdate","s":nombre,"i":decimal(x),"E":ms}));
            self.estado.lock().unwrap().medidas.mensajes += 1;
        }
    }
    async fn reproduce<T>(&self, tarea: impl Future<Output = T>) -> T {
        self.reproduce_con(tarea, |hora| {
            use std::io::Read;
            let ruta = self.carpeta.join(format!("indice/{hora}.bin"));
            let mut datos = vec![0; self.propias * 4];
            std::fs::File::open(ruta)
                .ok()?
                .read_exact(&mut datos)
                .ok()?;
            Some(numeros(&datos, f32::from_le_bytes))
        })
        .await
    }

    async fn reproduce_con<T>(
        &self,
        tarea: impl Future<Output = T>,
        primera: impl Fn(u64) -> Option<Vec<f32>>,
    ) -> T {
        let Some(c) = self.canal() else {
            return tarea.await;
        };
        let oye = del_entorno("TG_SIMULA_OYE", 110u64);
        let al = |ms| tokio::time::sleep_until(self.origen + Duration::from_millis(ms));
        tokio::select! {
            biased;
            _ = async {
                let mut adelantada = None;
                for hora in self.t0 / HORA_MS..u64::MAX / HORA_MS {
                    let inicio = hora * HORA_MS;
                    if inicio + oye > self.ahora() { al(inicio + oye - self.t0).await; }
                    let (datos, libro, indice) = {
                        let e = self.al_dia();
                        (e.cola.as_ref().unwrap().datos.clone(), e.libro.clone(), e.indice.clone())
                    };
                    // Cursor de lectura independiente del que ejecuta las órdenes.
                    let (filas, _) = datos.get(Cola::INICIO..).unwrap_or_default().as_chunks::<40>();
                    let mut filas = filas.iter().peekable();
                    let exacto = filas.clone().any(|f| f[6] == 3);
                    for s in 0..3600 {
                        let t = inicio + s * 1000;
                        let bien = datos.get(s as usize + 8) == Some(&1) && t + 1000 > self.t0;
                        if t + oye > self.ahora() { al(t + oye - self.t0).await; }
                        let xs = instante(&indice, s, self.propias).unwrap_or_default();
                        if !bien {
                            c.foto(None);
                        } else if !c.conectado() {
                            let foto = instante(&libro, s, self.propias * self.columnas).unwrap_or_default();
                            let mut m = abierta::Mirada::default();
                            for ((nombre, f), &x) in self.monedas.iter().zip(foto.chunks_exact(self.columnas)).zip(xs) {
                                if f[0] > 0. && f[1] > f[0] && f[2] > 0. && x > 0. {
                                    m.libros.insert(nombre.clone(), (decimal(f[0]), decimal(f[1])));
                                    m.precios.insert(nombre.clone(), decimal(f[2]));
                                    m.indices.insert(nombre.clone(), decimal(x));
                                }
                            }
                            c.foto((m.libros.len() == self.propias).then_some(&m));
                        }
                        let conectado = c.conectado();
                        if conectado && (!exacto || s == 0) && adelantada != Some(t) {
                            self.reparte(c, xs, t);
                        }
                        while let Some(f) = filas.peek() {
                            let ms = inicio + u32::from_le_bytes(f[..4].try_into().unwrap()) as u64;
                            if ms >= t + 1000 { break; }
                            let f = filas.next().unwrap();
                            if !bien || f[6] > 3 || f[7] != 0 || !conectado { continue; }
                            if ms + oye > self.ahora() { al(ms + oye - self.t0).await; }
                            if f[6] == 3 {
                                // La foto de 59:59 está al principio del archivo siguiente.
                                // Sólo abrirlo cuando ya se ha alcanzado el ms del aviso.
                                if s < 3599 {
                                    self.reparte(c, instante(&indice, s + 1, self.propias).unwrap_or_default(), ms);
                                } else if let Some(xs) = primera(hora + 1) {
                                    self.reparte(c, &xs, ms);
                                    adelantada = Some(t + 1000);
                                }
                                continue;
                            }
                            let s = &self.monedas[u16::from_le_bytes([f[4], f[5]]) as usize];
                            let factor = self.golpe.filter(|g| ms >= g.0).map_or(1., |g| g.1);
                            let precio = |j: usize| f64::from_le_bytes(f[j..j + 8].try_into().unwrap()) * factor;
                            c.inyecta(match f[6] {
                                2 => json!({"e":"bookTicker","s":s,"b":precio(8),"a":precio(24)}),
                                _ => json!({"e":"aggTrade","s":s,"p":precio(8)}),
                            });
                            self.estado.lock().unwrap().medidas.mensajes += 1;
                        }
                    }
                }
            } => unreachable!(),
            fin = async { al(oye).await; tarea.await } => fin,
        }
    }
    fn abre(carpeta: &Path, t0: u64, saldo: f64, bolsa: bool, con_gemelo: usize) -> Self {
        let lee = |f: &str| std::fs::read(carpeta.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
        let texto = String::from_utf8(lee("monedas.txt")).unwrap();
        let mut monedas: Vec<String> = texto.split_whitespace().map(String::from).collect();
        let eje: Value = serde_json::from_slice(&lee("eje.json")).unwrap();
        let horas = eje["horas"].as_u64().unwrap() as usize;
        let velas = numeros(&lee("velas.bin"), f64::from_le_bytes);
        assert_eq!(velas.len(), monedas.len() * horas * 8);
        let mut reglas: Value = serde_json::from_slice(&lee("reglas.json")).unwrap();
        let (propias, mut de) = (monedas.len(), (0..monedas.len()).collect::<Vec<_>>());
        let mut parejas = Vec::new();
        for i in 0..con_gemelo {
            let s = monedas[i].clone();
            let gemelo = format!("{}~USDT", s.strip_suffix("USDT").unwrap());
            let lista = reglas["symbols"].as_array_mut().unwrap();
            let mut v = lista.iter().find(|v| v["symbol"] == *s).unwrap().clone();
            let en_usdc = v["marginAsset"] != "USDC";
            v["symbol"] = gemelo.as_str().into();
            v["marginAsset"] = if en_usdc { "USDC" } else { "USDT" }.into();
            v["quoteAsset"] = v["marginAsset"].clone();
            lista.push(v);
            monedas.push(gemelo.clone());
            de.push(i);
            parejas.push((s, gemelo, en_usdc));
        }
        let usdc = |s: &String| {
            let suya = |v: &&Value| v["symbol"] == **s && v["marginAsset"] == "USDC";
            filas(&reglas["symbols"]).unwrap().iter().any(|v| suya(&v))
        };
        let pb = (monedas.iter())
            .map(|s| match (bolsa, usdc(s)) {
                (true, _) => DE_BOLSA,
                (_, true) => EN_USDC,
                _ => EN_USDT,
            })
            .collect();
        let columnas = eje["columnas"].as_u64().unwrap_or(3) as usize;
        let parte = std::env::var("TG_SIMULA_PARTE").ok().map(|x| {
            assert!(columnas == 7, "el libro no trae lo que se negocia");
            x.parse().unwrap()
        });
        let con_cola = parte.is_none() && carpeta.join("cola").is_dir();
        Self {
            canal: None,
            carpeta: carpeta.into(),
            parte,
            reglas,
            ini: eje["ini"].as_u64().unwrap(),
            horas,
            velas,
            minutos: match std::fs::read(carpeta.join("minutos.bin")) {
                Ok(b) => (
                    eje["minutos"].as_u64().unwrap(),
                    numeros(&b, f32::from_le_bytes),
                ),
                Err(_) => (0, Vec::new()),
            },
            t0,
            ideal: std::env::var_os("TG_SIMULA_IDEAL").is_some(),
            bolsa,
            reaccion: std::env::var("TG_SIMULA_REACCION").ok().map(|x| {
                let (parte, dolares) = x.split_once(',').unwrap();
                (parte.parse().unwrap(), dolares.parse().unwrap())
            }),
            averias: std::env::var("TG_SIMULA_AVERIAS").ok().map(|x| {
                let (semilla, parte) = x.split_once(',').unwrap();
                (semilla.parse().unwrap(), parte.parse().unwrap())
            }),
            origen: Instant::now(),
            estado: Mutex::new(Estado {
                medidas: Medidas::default(),
                pb,
                saldo,
                posiciones: vec![(0.0, 0.0); monedas.len()],
                marcas: vec![f64::NAN; monedas.len()],
                marca: None,
                ordenes: BTreeMap::new(),
                vivas: BTreeSet::new(),
                segundo: t0 / 1000,
                ms: t0 / 1000 * 1000,
                cola: con_cola.then(|| Cola::nueva(propias)),
                hora: if con_cola { u64::MAX } else { 0 },
                libro: None,
                indice: None,
                pasan: None,
                suma: Suma::default(),
                cogido: BTreeMap::new(),
                tratos: Vec::new(),
            }),
            monedas,
            propias,
            de,
            parejas,
            columnas,
            tarda: Duration::from_millis(del_entorno("TG_SIMULA_TARDA", 1_000)),
            golpe: std::env::var("TG_SIMULA_GOLPE").ok().map(|x| {
                let (ms, parte) = x.split_once(',').unwrap();
                (ms.parse().unwrap(), parte.parse().unwrap())
            }),
            compartido: Arc::default(),
            #[cfg(test)]
            tablas: None,
            paradas: None,
            plazas: Mutex::default(),
        }
    }

    /// Lo que cobra de más un contrato por ser el de USDC de una pareja.
    fn cobra_mas(&self, s: &str) -> f64 {
        let suyo = |(m, g, usdc): &&(String, String, bool)| s == if *usdc { g } else { m };
        self.parejas.iter().find(suyo).map_or(0.0, |_| COBRA_MAS)
    }

    /// Lo que le pasa a esta llamada: no llega, no hay cupo para ella, llega y nadie contesta, o contesta tarde. Depende sólo
    /// de la semilla y de cuál es, así que un día con averías se puede repetir.
    fn averia(&self, cual: u64) -> Option<Averia> {
        let (semilla, parte) = self.averias?;
        // splitmix64, entre 0 y 1
        let azar = |que: u64| {
            let mut x = (semilla ^ que).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let (t, cada) = (self.ahora(), 4 * HORA_MS);
        let calla = t / cada * cada + (azar(t / cada) * (cada - 5 * MINUTO_MS) as f64) as u64;
        let dura = 2 * MINUTO_MS + (azar(!(t / cada)) * 3.0 * MINUTO_MS as f64) as u64;
        let x = azar(cual.rotate_left(17));
        let mal = if (calla..calla + dura).contains(&t) {
            Averia::NoLlega
        } else if x < parte {
            [
                Averia::NoLlega,
                Averia::SinCupo,
                Averia::Callada,
                Averia::Tarde,
            ][(x / parte * 4.0) as usize]
        } else {
            return None;
        };
        self.estado.lock().unwrap().medidas.averias[mal as usize] += 1;
        Some(mal)
    }

    /// Una lectura que falla. A quien pregunta le da igual por qué.
    fn contesta(&self, cual: u64) -> Resultado<()> {
        self.averia(self.ahora() ^ cual)
            .map_or(Ok(()), |a| Err(format!("avería puesta: {a:?}")))
    }

    fn vela(&self, moneda: usize, hora: usize) -> &[f64] {
        &self.velas[(self.de[moneda] * self.horas + hora) * 8..][..8]
    }

    fn indice(&self, s: &str) -> usize {
        self.monedas.iter().position(|m| m == s).unwrap()
    }

    /// Lo que valía al acabar el minuto que empieza en `t`: el contrato o, si se pide, su acción.
    fn minuto(&self, moneda: usize, t: u64, accion: bool) -> Option<f64> {
        let (desde, vale) = &self.minutos;
        let ancho = vale.len() / self.propias / 2;
        let k = (t.checked_sub(*desde)? / MINUTO_MS) as usize;
        let x =
            (k < ancho).then(|| vale[(self.de[moneda] * ancho + k) * 2 + usize::from(accion)])?;
        x.is_finite().then(|| decimal(x))
    }

    /// Pone el mundo a la hora de ahora: cobra la financiación y llena lo que el mercado haya alcanzado.
    fn al_dia(&self) -> std::sync::MutexGuard<'_, Estado> {
        self.al_dia_en(self.ahora())
    }

    fn al_dia_en(&self, ms: u64) -> std::sync::MutexGuard<'_, Estado> {
        let ahora = ms / 1000;
        let mut guarda = self.estado.lock().unwrap();
        let e = &mut *guarda;
        let mut primera = e.hora == u64::MAX;
        while primera || e.segundo < ahora {
            if !primera {
                e.avanza((e.segundo + 1) * 1000 - 1, self);
                e.segundo += 1;
            }
            primera = false;
            e.ms = e.segundo * 1000;
            #[cfg(test)]
            e.vence_reloj(e.ms, self.paradas.as_ref(), &self.monedas);
            let hora = e.segundo / 3600;
            if hora != e.hora {
                e.hora = hora;
                let ruta = self.carpeta.join(format!("libro/{hora}.bin"));
                let lee = |ruta| Some(numeros(&std::fs::read(ruta).ok()?, f32::from_le_bytes));
                e.libro = lee(ruta);
                if let Some(c) = &mut e.cola {
                    c.carga(
                        &self.carpeta.join(format!("cola/{hora}.zip")),
                        e.libro.is_some(),
                    );
                }
                e.indice = lee(self.carpeta.join(format!("indice/{hora}.bin")));
                e.pasan = lee(self.carpeta.join(format!("tratos/{hora}.bin")));
                if let Some((ms, parte)) = self.golpe {
                    let desde = ms.saturating_sub(hora * HORA_MS);
                    e.golpea(desde, parte as f32, self.propias, self.columnas);
                }
                if e.segundo.is_multiple_of(3600) {
                    for (i, (q, _)) in e.posiciones.iter().enumerate() {
                        let tipo = self.vela(i, (hora - self.ini) as usize)[7];
                        if *q != 0.0 && tipo.is_finite() {
                            let tipo = tipo + self.cobra_mas(&self.monedas[i]);
                            let pago = -q * e.marcas[i] * tipo;
                            e.saldo += pago;
                            e.suma.pagos += pago;
                        }
                    }
                }
            }
            let n = self.columnas;
            let Some(foto) = instante(&e.libro, e.segundo, self.propias * n) else {
                continue;
            };
            let indice = (e.marca.as_ref()).and(instante(&e.indice, e.segundo, self.propias));
            for (i, m) in e.marcas.iter_mut().enumerate() {
                let de = self.de[i];
                let [compra, venta, ultimo] = [0, 1, 2].map(|k| f64::from(foto[de * n + k]));
                if ultimo > 0.0 {
                    let indice = indice.map_or(f64::NAN, |x| f64::from(x[de]));
                    *m = match &mut e.marca {
                        Some(marca) => marca.una(i, [compra, venta, ultimo], indice),
                        None => ultimo,
                    };
                }
            }
            #[cfg(not(test))]
            if e.cola.is_some() {
                self.protege(e);
            }
            #[cfg(test)]
            if self.paradas.is_some() {
                self.protege(e);
            }
            if e.cola.is_some() {
                continue;
            }
            let Some(foto) = instante(&e.libro, e.segundo, self.propias * n) else {
                continue;
            };
            let suyos = e.pasan.as_ref().map(|t| {
                let (t, u) = (t.as_chunks::<4>().0, (e.segundo % 3600) as f32);
                &t[t.partition_point(|x| x[0] < u)..t.partition_point(|x| x[0] <= u)]
            });
            let ordenes = &mut e.ordenes;
            e.vivas.retain(|id| ordenes[id].viva);
            let llegan: Vec<(u64, f64)> = (e.vivas.iter())
                .filter_map(|id| {
                    let o = ordenes.get_mut(id)?;
                    let v = |k: usize| f64::from(foto[self.de[o.moneda] * n + k]);
                    let alcanza = |p: f64| match (o.lado, n) {
                        (Lado::Compra, 3) => v(1) <= p * (1.0 + 1e-7),
                        (Lado::Venta, 3) => v(0) >= p * (1.0 - 1e-7),
                        (Lado::Compra, _) => v(3) < p * (1.0 - 1e-7),
                        (Lado::Venta, _) => v(4) > p * (1.0 + 1e-7),
                    };
                    // Lo operado en el segundo en que llegó pudo ser antes de que llegara
                    let estaba = n == 3 || e.segundo > o.desde + 1;
                    if !estaba || !o.precio.is_some_and(alcanza) {
                        return None;
                    }
                    let k = if o.lado == Lado::Compra { 5 } else { 6 };
                    let cuanto = self.parte.map_or(f64::INFINITY, |parte| {
                        let lote = paso_de(
                            &self.reglas,
                            &self.monedas[o.moneda],
                            "LOT_SIZE",
                            "stepSize",
                        );
                        let i = self.de[o.moneda];
                        let pasa = |x: &&[f32; 4]| {
                            let (precio, suyo) = (f64::from(x[2]), o.precio.unwrap());
                            x[1] as usize == i
                                && match o.lado {
                                    Lado::Compra => x[3] < 0.0 && precio < suyo * (1.0 - 1e-7),
                                    Lado::Venta => x[3] > 0.0 && precio > suyo * (1.0 + 1e-7),
                                }
                        };
                        let hay = suyos.map_or(f64::from(foto[i * n + k]), |t| {
                            t.iter().filter(pasa).map(|x| f64::from(x[3].abs())).sum()
                        });
                        let suyo = hay * parte;
                        let suyo = suyo - o.gasta_ajeno(unidades(suyo.max(0.0))) as f64 / 1e8;
                        ((suyo / lote).floor() * lote).max(0.0)
                    });
                    Some((*id, cuanto))
                })
                .collect();
            for (id, cuanto) in llegan.into_iter().filter(|l| l.1 > 0.0) {
                let [espera, _] = e.pb[e.ordenes[&id].moneda];
                e.llena(id, cuanto, None, espera);
            }
        }
        e.avanza(ms, self);
        guarda
    }
}

// countdownCancelAll quita también las paradas: visto en Testnet el 29 de diciembre de 2026, con el ensayo del apagón.
#[cfg(test)]
const CANCELA_CONDICIONALES: bool = true;

impl Estado {
    #[cfg(test)]
    fn vence_reloj(&mut self, ahora: u64, lista: Option<&Mutex<Vec<Value>>>, monedas: &[String]) {
        while let Some((&i, _)) = self
            .medidas
            .relojes
            .iter()
            .find(|(_, vence)| **vence <= ahora)
        {
            self.medidas.relojes.remove(&i);
            for id in &self.vivas {
                if let Some(o) = self.ordenes.get_mut(id).filter(|o| o.viva && o.moneda == i) {
                    o.viva = false;
                    self.medidas.termina(*id, ahora, "temporizador");
                    self.medidas.retiradas += 1;
                }
            }
            if let Some(lista) = lista.filter(|_| CANCELA_CONDICIONALES) {
                for v in oido::abre(lista)
                    .iter_mut()
                    .filter(|v| v["symbol"] == monedas[i] && v["algoStatus"] == "NEW")
                {
                    v["algoStatus"] = json!("CANCELED");
                }
            }
        }
    }

    /// Desde ese ms de la hora, los precios del libro y los de los tratos valen esa parte. Las cantidades, lo mismo.
    fn golpea(&mut self, desde: u64, parte: f32, monedas: usize, columnas: usize) {
        if let Some(libro) = &mut self.libro {
            let paso = HORA_MS / (libro.len() / (monedas * columnas)) as u64;
            for (k, suyo) in libro.chunks_exact_mut(columnas).enumerate() {
                if (k / monedas) as u64 * paso >= desde {
                    suyo.iter_mut().take(5).for_each(|p| *p *= parte);
                }
            }
        }
        let tratos = self.pasan.iter_mut().flat_map(|t| t.as_chunks_mut::<4>().0);
        for x in tratos.filter(|x| x[0] as u64 * 1000 >= desde) {
            x[2] *= parte;
        }
    }

    #[cfg(test)]
    fn escribe_ordenes(&mut self, mut f: impl std::io::Write) {
        let m = &mut self.medidas;
        while let Some(&id) = m.diario.as_ref().unwrap().vivas.keys().next() {
            m.termina(id, self.ms, "viva");
        }
        m.valora(self.cola.as_ref().unwrap(), self.ms);
        writeln!(f, "decision_ms,medio_decision,nota,sitio,origen,llegada_ms,id,contrato,lado,accion,tipo,precio,escalones,delante_usd,hueco,medio_llegada,paso,espera_pb,cruce_pb,cantidad,llenado,tramos,fin,fin_ms,medio_fin,medio_1m,medio_5m,medio_15m,contra_60,visible_60").unwrap();
        for (inicio, cantidad, _, _, v) in &m.diario.as_ref().unwrap().filas {
            let [c, uno, cinco, quince, contra, visible] = v.precios;
            let (q, tramos) = (v.llenado as f64 / 1e8, v.tramos.join("|"));
            let fin = &v.fin;
            writeln!(f, "{inicio},{cantidad},{q},{tramos},{fin},{c},{uno},{cinco},{quince},{contra},{visible}").unwrap();
        }
        f.flush().unwrap();
    }
    // Despacha cada fila una vez, incluso si se pregunta o cancela dentro del segundo.
    fn avanza(&mut self, hasta: u64, b: &Grabada) {
        let golpe = b.golpe;
        #[cfg(test)]
        if self.cola.is_none() {
            self.vence_reloj(hasta, b.paradas.as_ref(), &b.monedas);
        }
        let Some(mut c) = self.cola.take() else {
            self.medidas.plazos.clear();
            return;
        };
        while let Some(f) = c.datos.get(c.cursor..c.cursor + 40) {
            let ms = self.hora * HORA_MS + u32::from_le_bytes(f[..4].try_into().unwrap()) as u64;
            if ms > hasta {
                break;
            }
            #[cfg(test)]
            self.vence_reloj(ms, b.paradas.as_ref(), &b.monedas);
            c.cursor += 40;
            let clase = u16::from_le_bytes([f[6], f[7]]);
            let vale = clase <= 2 && c.vale(ms / 1000);
            // En un hueco no se llena nada, pero el libro que llega, aunque sea tarde, es el que habrá cuando acabe
            if !vale && ![2, 6].contains(&clase) {
                continue;
            }
            let i = u16::from_le_bytes([f[4], f[5]]) as usize;
            let valor = |k: usize| f64::from_le_bytes(f[k..k + 8].try_into().unwrap());
            let factor = golpe.filter(|g| ms >= g.0).map_or(1.0, |g| g.1);
            let (p, q) = (valor(8) * factor, valor(16));
            if clase & 2 != 0 {
                self.medidas.valora(&c, ms.saturating_sub(1));
                self.ms = ms;
                let ahora = [p, q, valor(24) * factor, valor(32)];
                let antes = c.puntas[i].replace(ahora);
                for (k, vende) in [(0, true), (2, false)] {
                    if antes.is_none_or(|a| a[k] != ahora[k]) {
                        self.cogido.remove(&(i, vende));
                    }
                }
                if vale {
                    c.toca(self, i, antes);
                }
            } else {
                self.ms = ms;
                c.trato(self, i, clase == 1, p, q);
            }
        }
        #[cfg(test)]
        self.vence_reloj(hasta, b.paradas.as_ref(), &b.monedas);
        self.medidas.valora(&c, hasta);
        self.cola = Some(c);
        self.ms = hasta;
    }

    fn cruza(&mut self, id: u64, contra: f64, visible: f64, paso: f64, pb: f64) {
        let o = &self.ordenes[&id];
        let paso = if o.lado == Lado::Compra { paso } else { -paso };
        let mut resto = unidades(o.cantidad);
        let bloque = unidades(visible);
        assert!(bloque > 0);
        let mut nivel = 0;
        while resto > 0 {
            let parte = resto.min(bloque);
            let precio = contra + paso * nivel as f64;
            self.llena(id, parte as f64 / 1e8, Some(precio), pb);
            resto -= parte;
            nivel += 1;
        }
    }

    fn mejor(&self, moneda: usize, b: &Grabada) -> Option<(f64, f64)> {
        if let Some(c) = &self.cola {
            let [compra, qb, venta, qa] = c.puntas[b.de[moneda]]?;
            return (c.vale(self.segundo)
                && compra > 0.0
                && compra < venta
                && unidades(qb) > 0
                && unidades(qa) > 0)
                .then_some((compra, venta));
        }
        let foto = instante(&self.libro, self.segundo, b.propias * b.columnas)?;
        let suyo = &foto[b.de[moneda] * b.columnas..];
        let (compra, venta) = (decimal(suyo[0]), decimal(suyo[1]));
        (compra > 0.0 && venta > 0.0).then_some((compra, venta))
    }

    /// Se ejecuta hasta `cuanto`, a su precio si esperaba o a `cruce` si cruza.
    fn llena(&mut self, id: u64, cuanto: f64, cruce: Option<f64>, pb: f64) {
        let o = self.ordenes.get_mut(&id).unwrap();
        let precio = cruce.or(o.precio).unwrap();
        let resto = o.cantidad - o.llenado;
        // Un resto que no llega a un lote es de sumar decimales
        let toda = cuanto >= resto * (1.0 - 1e-9);
        let hecho = if toda { resto } else { cuanto };
        (o.llenado, o.viva) = if toda {
            (o.cantidad, false)
        } else {
            (((o.llenado + hecho) * 1e8).round() / 1e8, true)
        };
        let q = if o.lado == Lado::Compra {
            hecho
        } else {
            -hecho
        };
        let importe = hecho * precio;
        #[cfg(feature = "repaso-noche")]
        {
            *self.suma.volumen.entry(o.moneda).or_default() += importe;
        }
        let m = &mut self.medidas;
        if let Some(d) = &mut m.diario {
            let v = &mut d.filas[d.vivas[&id]].4;
            v.llenado += unidades(hecho);
            v.tramos.push(format!("{}:{hecho}:{precio}", self.ms));
            if toda {
                let fin = if cruce.is_some() { "cruzada" } else { "llena" };
                m.termina(id, self.ms, fin);
            }
        }
        let origen = usize::from(m.extra.contains(&id));
        m.llenados[origen] += 1;
        for (k, n) in [1, 5, 15].into_iter().enumerate() {
            let vence = self.ms + n * MINUTO_MS;
            let marca = (origen, k, o.moneda, q, precio, pb);
            m.plazos.entry(vence).or_default().push(marca);
        }
        println!("LLENA {} {} {q} {precio} {pb}", self.segundo, o.moneda);
        let (tenia, entrada) = self.posiciones[o.moneda];
        // Binance lleva decimales exactos: aquí el resto de sumar se redondea.
        let queda = ((tenia + q) * 1e8).round() / 1e8;
        if tenia * q < 0.0 {
            // lo que cierra gana o pierde contra la entrada; lo que sobra abre al otro lado
            self.saldo += q.abs().min(tenia.abs()) * tenia.signum() * (precio - entrada);
        }
        let media = if tenia * queda <= 0.0 {
            precio
        } else if tenia * q > 0.0 {
            (tenia * entrada + q * precio) / queda
        } else {
            entrada
        };
        self.posiciones[o.moneda] = (queda, media);
        self.saldo -= importe * pb / 1e4;
        self.suma.comisiones += importe * pb / 1e4;
        #[cfg(any(test, not(feature = "repaso-noche")))]
        self.tratos.push((
            self.ms,
            o.moneda,
            json!({"side": lado_api(o.lado), "maker": cruce.is_none(), "qty": hecho, "price": precio,
                "commission": importe * pb / 1e4, "commissionAsset": "USDT"}),
        ));
        if cruce.is_some() {
            self.suma.cruzando += importe;
            self.suma.de_paso += 1;
        } else {
            self.suma.esperando += importe;
            self.suma.llenas += 1;
        }
    }

    #[cfg(any(test, feature = "repaso-noche"))]
    fn hereda(
        &mut self,
        monedas: &[String],
        dinero: f64,
        inicial: &std::collections::BTreeMap<String, (f64, f64, f64)>,
    ) -> Resultado<()> {
        for (s, &(q, entrada, marca)) in inicial {
            let i = monedas
                .iter()
                .position(|x| x == s)
                .ok_or("posición inicial sin contrato")?;
            self.posiciones[i] = (q, entrada);
            self.marcas[i] = marca;
        }
        // dinero ya incluye la plusvalía latente.
        self.saldo = 0.;
        self.saldo = dinero - self.patrimonio();
        if !self.saldo.is_finite() || (self.patrimonio() - dinero).abs() > 1e-8 {
            return Err("patrimonio inicial incoherente".into());
        }
        Ok(())
    }

    fn patrimonio(&self) -> f64 {
        let abierto = |(&(q, entrada), &marca): (&(f64, f64), &f64)| {
            if q == 0.0 {
                0.0
            } else {
                q * (marca - entrada)
            }
        };
        self.saldo
            + self
                .posiciones
                .iter()
                .zip(&self.marcas)
                .map(abierto)
                .sum::<f64>()
    }
}

fn dato<'a>(consulta: &'a str, clave: &str) -> Option<&'a str> {
    (consulta.split('&')).find_map(|p| {
        p.split_once('=')
            .filter(|(k, _)| *k == clave)
            .map(|(_, v)| v)
    })
}

impl Grabada {
    /// La orden, cuando llega a Binance.
    async fn atiende(&self, p: &Pedido) -> Resultado<Respuesta> {
        tokio::time::sleep(self.tarda).await;
        let mut guarda = self.al_dia();
        let e = &mut *guarda;
        if let Some((_, pedidos)) = e.cola.as_mut().and_then(|c| c.traza.as_mut()) {
            pedidos.push(format!("{} {p:?}", e.ms));
        }
        if matches!(p.metodo, Metodo::Get | Metodo::Delete) {
            let Some(o) = e.ordenes.get_mut(&p.id) else {
                return Ok(Respuesta::Ausente);
            };
            if p.metodo == Metodo::Delete {
                if !o.viva {
                    return Err("orden HTTP 400, código Some(-2011)".into());
                }
                e.medidas.termina(p.id, e.ms, "quitada");
                o.viva = false;
                if let Some(c) = &mut e.cola {
                    c.turnos[self.de[o.moneda]].retain(|t| t.id != p.id);
                }
            }
            if p.cambio.is_some() && o.viva {
                let precio = o.precio.ok_or("sin precio")?;
                return Ok(Respuesta::EnLibro(o.llenado, (precio, o.cantidad)));
            }
            return Ok(Respuesta::Parte {
                llenado: o.llenado,
                sigue: o.viva,
            });
        }
        let i = self.indice(&p.simbolo);
        let (compra, venta) = e.mejor(i, self).ok_or("sin red")?;
        let (lado, cantidad) = p.esperado.ok_or("sin lado")?;
        let precio: Option<f64> = dato(&p.consulta, "price").map(|x| x.parse().unwrap());
        if self.ideal && p.metodo == Metodo::Post {
            let o = Orden {
                moneda: i,
                lado,
                cantidad,
                precio: None,
                llenado: 0.0,
                viva: true,
                desde: e.segundo,
                ajeno: 0,
            };
            e.medidas.ordenes[usize::from(e.medidas.extra.contains(&p.id))] += 1;
            assert!(e.ordenes.insert(p.id, o).is_none(), "número repetido");
            e.vivas.insert(p.id);
            e.llena(p.id, cantidad, Some((compra + venta) * 0.5), 0.0);
            return Ok(Respuesta::Parte {
                llenado: cantidad,
                sigue: false,
            });
        }
        let pasa = |x: f64| {
            if lado == Lado::Compra {
                x >= venta
            } else {
                x <= compra
            }
        };
        let cruza = precio.is_some_and(pasa);
        // La misma orden tiene siempre la misma suerte
        let suerte = (p.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / (1u64 << 24) as f64;
        let mejora = |x: f64| [x > compra, x < venta][usize::from(lado == Lado::Venta)];
        let ajeno = (precio.filter(|x| mejora(*x)).zip(self.reaccion))
            .filter(|(_, (parte, _))| suerte < *parte)
            .map_or(0, |(x, (_, dolares))| unidades(dolares / x));
        let alta = |m: &mut Medidas, cantidad: f64| {
            let Some(d) = &mut m.diario else { return };
            let (ms, id, s) = (e.ms, p.id, &p.simbolo);
            let [espera, cruce] = e.pb[i];
            let (i, compra) = (self.de[i], lado == Lado::Compra);
            let [b, qb, a, qa] = e.cola.as_ref().unwrap().puntas[i].unwrap();
            let paso = paso_de(&self.reglas, s, "PRICE_FILTER", "tickSize");
            let (punta, q) = if compra { (b, qb) } else { (a, qa) };
            let tipo = precio.map_or("mercado", |_| "limite");
            let px = precio.unwrap_or(if compra { a } else { b });
            let nivel = ((px - punta) / paso).round() as i64 * if compra { 1 } else { -1 };
            let delante = [f64::NAN, q * px, 0.][(nivel.signum() + 1) as usize];
            let accion = if p.no_abre() { "cierra" } else { "abre" };
            let (hueco, medio) = (((a - b) / paso).round(), (a + b) * 0.5);
            let datos = d.pedidos.remove(&(id, p.envio)).unwrap();
            let inicio = format!("{datos},{ms},{id},{s},{lado:?},{accion},{tipo},{px},{nivel},{delante},{hueco},{medio},{paso},{espera},{cruce}");
            let j = d.filas.len();
            d.vivas.insert(id, j);
            let mut v = Vida::default();
            v.precios.fill(f64::NAN);
            d.filas.push((inicio, cantidad, i, compra, v));
            m.cita(ms + MINUTO_MS, j, 4);
        };
        let lote = || paso_de(&self.reglas, &p.simbolo, "LOT_SIZE", "stepSize");
        if p.metodo == Metodo::Put {
            let Some(o) = e
                .ordenes
                .get_mut(&p.id)
                .filter(|o| o.viva && o.moneda == i && o.lado == lado)
            else {
                return Ok(Respuesta::Rechazada(-2011));
            };
            let nuevo = precio.ok_or("sin precio")?;
            if cruza || cantidad <= o.llenado {
                let fin = if cruza { "cruzada" } else { "quitada" };
                e.medidas.termina(p.id, e.ms, fin);
                o.viva = false;
                e.suma.rechazadas += 1;
                if let Some(c) = &mut e.cola {
                    c.turnos[self.de[i]].retain(|t| t.id != p.id);
                }
                return if cruza {
                    Ok(Respuesta::Rechazada(CRUZARIA))
                } else {
                    Err("sin resto al mover".into())
                };
            }
            if o.precio == precio && o.cantidad == cantidad {
                return Ok(Respuesta::Rechazada(-5027));
            }
            // Cualquier cambio va al final de la cola, también pedir menos: lo dice Binance en Modify Order
            (o.precio, o.cantidad) = (precio, cantidad);
            e.medidas.termina(p.id, e.ms, "movida");
            alta(&mut e.medidas, cantidad - o.llenado);
            (o.desde, o.ajeno) = (e.segundo, ajeno);
            if let Some(c) = &mut e.cola {
                c.apunta(self.de[i], p.id, e.ms, o, lote());
            }
            return Ok(Respuesta::EnLibro(o.llenado, (nuevo, cantidad)));
        }
        alta(&mut e.medidas, cantidad);
        // La que coge lo que hay: al mejor precio, si sigue ahí, y sólo lo que se ve. Lo demás no espera
        if dato(&p.consulta, "timeInForce") == Some(api::TIME_IN_FORCE_IOC) {
            let vende = lado == Lado::Venta;
            let contra = if vende { compra } else { venta };
            let suyo = (self.de[i], vende);
            let antes = e.cogido.get(&suyo).copied().unwrap_or(0.0);
            let visible = match e.cola.as_ref().and_then(|c| c.puntas[self.de[i]]) {
                Some([_, qb, _, qa]) if cruza => [qa, qb][usize::from(vende)] - antes,
                None if cruza => cantidad,
                _ => 0.0,
            };
            let paso = lote();
            let coge = ((cantidad.min(visible) / paso + 1e-6).floor() * paso).max(0.0);
            e.cogido.insert(suyo, antes + coge);
            e.medidas.ordenes[usize::from(e.medidas.extra.contains(&p.id))] += 1;
            let o = Orden {
                moneda: i,
                lado,
                cantidad,
                precio: None,
                llenado: 0.0,
                viva: true,
                desde: e.segundo,
                ajeno: 0,
            };
            assert!(e.ordenes.insert(p.id, o).is_none(), "número repetido");
            if coge > 0.0 {
                let [_, pb] = e.pb[i];
                e.llena(p.id, coge, Some(contra), pb);
            }
            let o = e.ordenes.get_mut(&p.id).unwrap();
            if o.viva {
                o.viva = false;
                e.medidas.termina(p.id, e.ms, "vencida");
            }
            return Ok(Respuesta::Parte {
                llenado: e.ordenes[&p.id].llenado,
                sigue: false,
            });
        }
        if cruza {
            e.medidas.termina(p.id, e.ms, "cruzada");
            e.suma.rechazadas += 1;
            return Ok(Respuesta::Rechazada(-5022));
        }
        let o = Orden {
            moneda: i,
            lado,
            cantidad,
            precio,
            llenado: 0.0,
            viva: true,
            desde: e.segundo,
            ajeno,
        };
        if let Some(c) = e.cola.as_mut().filter(|_| precio.is_some()) {
            c.apunta(self.de[i], p.id, e.ms, &o, lote());
        }
        e.medidas.ordenes[usize::from(e.medidas.extra.contains(&p.id))] += 1;
        assert!(e.ordenes.insert(p.id, o).is_none(), "número repetido");
        e.vivas.insert(p.id);
        if precio.is_none() {
            let [_, cruza] = e.pb[i];
            let contra = if lado == Lado::Compra { venta } else { compra };
            if let Some(c) = &e.cola {
                let [_, qb, _, qa] = c.puntas[self.de[i]].unwrap();
                let visible = if lado == Lado::Compra { qa } else { qb };
                let paso = paso_de(&self.reglas, &p.simbolo, "PRICE_FILTER", "tickSize");
                e.cruza(p.id, contra, visible, paso, cruza);
            } else {
                e.llena(p.id, cantidad, Some(contra), cruza);
            }
            return Ok(Respuesta::Parte {
                llenado: cantidad,
                sigue: false,
            });
        }
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        })
    }
}

#[cfg(test)]
struct FotoDia {
    datos: Value,
    peso: usize,
}

#[cfg(test)]
impl FotoDia {
    fn leer(carpeta: &Path) -> Resultado<Self> {
        let ruta = carpeta.join("hoja.json");
        let bytes = std::fs::read(&ruta).map_err(|e| format!("{}: {e}", ruta.display()))?;
        let datos: Value = serde_json::from_slice(&bytes).map_err(|e| format!("hoja.json: {e}"))?;
        let foto = Self { datos, peso: 0 };
        for clave in [
            INFO,
            COMISION,
            TRAMOS,
            MODO,
            CUENTA,
            POSICIONES,
            ABIERTAS,
            CONDICIONALES,
            INDICES,
            LIBROS,
            "/fapi/v1/time",
            "/fapi/v1/assetIndex",
            "/fapi/v1/tradingSchedule",
            "calendario",
            "alta",
        ] {
            foto.campo(clave)?;
        }
        Ok(foto)
    }

    fn campo(&self, clave: &str) -> Resultado<&Value> {
        self.datos
            .get(clave)
            .filter(|v| !v.is_null())
            .ok_or_else(|| format!("hoja.json: falta {clave}"))
    }

    fn tarifa(&self, s: &str) -> Resultado<[f64; 2]> {
        let v = self
            .campo(COMISION)?
            .get(s)
            .ok_or_else(|| format!("hoja.json: falta {COMISION} de {s}"))?;
        let (a, b) =
            execution_engine::execution_evidence::parse_commission_rates(&v.to_string(), s)?;
        Ok([a * 1e4, b * 1e4])
    }

    async fn comprobar(&mut self) -> Resultado<()> {
        let alta = self
            .campo("alta")?
            .as_str()
            .ok_or("hoja.json: alta inválida")?
            .to_owned();
        let hoja = comprobacion::comprobar(self, "aabbcc", true, Some(&alta), "").await;
        if !hoja.lista {
            return Err(format!("hoja.json: {}", hoja.markdown()));
        }
        Ok(())
    }
}

#[cfg(test)]
impl comprobacion::Fuente for FotoDia {
    fn calendario(&self) -> Option<Value> {
        self.datos.get("calendario").cloned()
    }
    fn hora_del_pc(&self) -> i64 {
        self.datos["/fapi/v1/time"]["serverTime"]
            .as_i64()
            .unwrap_or_default()
    }
    fn cesta(&self) -> Value {
        self.datos["cesta"].clone()
    }
    fn salto(&self) -> f64 {
        self.datos["salto"].as_f64().unwrap_or(0.075)
    }
    async fn get(&mut self, ruta: &'static str, firma: Option<&str>) -> comprobacion::Lectura {
        self.peso += match ruta {
            INFO => Peticion::publica(Dato::Catalogo).coste.peso,
            INDICES => Peticion::publica(Dato::Indices).coste.peso,
            LIBROS => Peticion::publica(Dato::Libros).coste.peso,
            "/fapi/v1/time" => Peticion::publica(Dato::Hora).coste.peso,
            "/fapi/v1/tradingSchedule" => 5,
            _ => {
                coste_de_firma(Metodo::Get, ruta, false)
                    .map_err(|_| ruta)?
                    .peso
            }
        } as usize;
        let mut v = self.datos.get(ruta).ok_or(ruta)?;
        if ruta == COMISION {
            let s = firma.and_then(|q| q.strip_prefix("symbol=")).ok_or(ruta)?;
            v = v.get(s).ok_or(ruta)?;
        }
        Ok((BinanceRateLimits::default(), v.to_string()))
    }
}

#[cfg(test)]
impl Grabada {
    async fn preparar(
        &mut self,
        nombres: BTreeSet<String>,
        tope: f64,
        oscuras: f64,
    ) -> Resultado<()> {
        if !self.bolsa
            || nombres.is_empty()
            || !(1.0..=14.0).contains(&tope)
            || !(0.0 < oscuras && oscuras <= tope)
            || !self.parejas.is_empty()
            || self.ideal
        {
            return Err("perfil entero: requiere Bolsa sin parejas ni ideal, EMPRESAS, TOPE 1..14 y A_OSCURAS positivo hasta TOPE".into());
        }
        let mut foto = FotoDia::leer(&self.carpeta)?;
        if foto.datos["/fapi/v1/time"]["serverTime"]
            .as_u64()
            .is_none_or(|t| t > self.t0 || self.t0 - t > MINUTO_MS)
        {
            return Err("hoja.json: hora futura o anterior al minuto de inicio".into());
        }
        let tarifas = self
            .monedas
            .iter()
            .map(|s| foto.tarifa(s))
            .collect::<Resultado<Vec<_>>>()?;
        let tablas = mantenimiento::leer(&foto.datos[TRAMOS].to_string())?;
        for s in &nombres {
            if !self.monedas.contains(s)
                || !tablas.contains_key(s)
                || foto.datos["calendario"][s.as_str()].is_null()
            {
                return Err(format!("faltan contrato, tramos o calendario de {s}"));
            }
        }
        foto.comprobar().await?;
        if foto.datos[INFO] != self.reglas {
            return Err("el catálogo de hoja.json difiere de reglas.json".into());
        }
        let mut c = oido::abre(&self.compartido);
        c.medir_simulacion = true;
        c.empresas = Some(nombres.into_iter().map(|s| (s, false)).collect());
        c.revision.calendario = Some(foto.datos["calendario"].clone());
        c.confirmar_empresas(&self.reglas)?;
        if c.empresas
            .as_ref()
            .is_none_or(|lista| lista.values().any(|v| !v))
        {
            return Err("empresa sin confirmar, revise unidad y calendario".into());
        }
        c.tope = Some(tope);
        c.oscuras = Some(oscuras);
        c.costes = Some(Costes::default());
        c.revision.proxima = Some(Instant::now());
        let mut e = oido::abre(&self.estado);
        c.fotos = vec![
            Cuenta {
                patrimonio: e.saldo,
                ..Default::default()
            },
            Cuenta::default(),
        ];
        e.pb = tarifas;
        e.hora = u64::MAX;
        e.medidas.peso += foto.peso;
        self.tablas = Some(foto.datos[TRAMOS].to_string());
        self.paradas = Some(Mutex::default());
        Ok(())
    }
}

#[cfg(feature = "repaso-noche")]
fn escucha_en_repaso(c: &Configuracion<'_>, cada: u64) -> bool {
    c.por_precio().is_some() || cada < 15_000 || (c.cambia.is_some() && c.cada_precio)
}

#[cfg(all(test, feature = "repaso-noche"))]
#[test]
fn escucha_antes_de_activar_en_uno() {
    let cambios = Cambios::nuevo(Default::default());
    let mut c = Configuracion {
        bolsa: true,
        cada_precio: true,
        cada_semana: Some(30),
        cambia: Some(&cambios),
        ..Default::default()
    };
    assert!(c.por_precio().is_none());
    assert!(escucha_en_repaso(&c, 30_000));
    c.cada_precio = false;
    assert!(!escucha_en_repaso(&c, 30_000));
}

impl Grabada {
    async fn revisar_cupo(&self, ahora: u64) {
        #[cfg(test)]
        if self.tablas.is_some() {
            return self.revisar_entero(ahora).await;
        }
        if oido::abre(&self.compartido).tope.is_none() {
            return;
        }
        let mut e = self.al_dia();
        if ahora >= e.medidas.proxima_marca {
            e.medidas.proxima_marca = ahora.saturating_add(15_000);
            let mut c = oido::abre(&self.compartido);
            c.marcas = self
                .monedas
                .iter()
                .cloned()
                .zip(e.marcas.iter().map(|&p| (ahora, p)))
                .collect();
            c.revision.precios_diarios = c.marcas.clone();
        }
    }
}

#[cfg(test)]
impl Grabada {
    async fn revisar_entero(&self, ahora: u64) {
        let Some(lista) = &self.paradas else { return };
        if self.tablas.is_none() {
            return;
        }
        let mut e = self.al_dia();
        let mut guarda = oido::abre(&self.compartido);
        let c = &mut *guarda;
        let inicio = Instant::now();
        if let (Some(costes), Some(empresas)) = (&mut c.costes, &c.empresas) {
            if let Some(s) = costes.elegir(empresas) {
                let i = self.indice(&s);
                let [espera, cruce] = e.pb[i];
                if espera <= 0. && cruce.is_finite() && cruce >= 0. {
                    costes.tarifas.insert(s, (inicio, cruce / 1e4));
                } else {
                    costes.tarifas.remove(&s);
                }
                e.medidas.peso += 20;
            }
        }
        // En la cuenta compartida el otro motor lee las marcas cada quince segundos.
        if ahora >= e.medidas.proxima_marca {
            e.medidas.proxima_marca = ahora.saturating_add(15_000);
            e.medidas.peso += Peticion::publica(Dato::Indices).coste.peso;
            c.marcas.clear();
            let hora = e.segundo / 3600;
            let foto = instante(&e.libro, e.segundo, self.propias * self.columnas);
            for (i, s) in self.monedas.iter().enumerate() {
                if let Some(f) = foto {
                    let p = match e.marca {
                        Some(_) => e.marcas[i],
                        None => f64::from(f[self.de[i] * self.columnas + 2]),
                    };
                    if p.is_finite() && p > 0. {
                        c.marcas.insert(s.clone(), (ahora, p));
                    }
                }
                if let Some(costes) = &mut c.costes {
                    if hora > self.ini {
                        // La vela anterior ya terminó. La siguiente aún no se puede leer.
                        let pago = self.vela(i, (hora - self.ini - 1) as usize)[7];
                        if pago.is_finite() {
                            costes.pagos.insert(s.clone(), ((hora + 1) * HORA_MS, pago));
                        }
                    }
                }
            }
            c.revision.precios_diarios = c.marcas.clone();
        }
        if c.revision.ajena || c.revision.proxima.is_some_and(|t| inicio < t) {
            return;
        }
        c.revision.proxima = Some(inicio + Duration::from_secs(30));
        e.medidas.peso += 80;
        let lista = oido::abre(lista);
        let previas = c.confirmadas_antes();
        c.contrastar_previas(&lista, &previas);
        let r = &mut c.revision;
        for id in &e.vivas {
            let o = &e.ordenes[id];
            if !o.viva {
                continue;
            }
            let clave = format!("{}{id}", oido::PREFIJO_BOLSA);
            if !r.misma_orden(&clave, &json!(id))
                || !r
                    .propias
                    .get(&clave)
                    .is_some_and(|(s, _)| s == &self.monedas[o.moneda])
            {
                r.detener();
                return;
            }
        }
        for v in lista.iter().filter(|v| v["algoStatus"] == "NEW") {
            if !parada::leer(v)
                .is_some_and(|(s, id, _)| r.propias.get(id).is_some_and(|(k, _)| k == s))
            {
                r.detener();
                return;
            }
        }
        r.ultima = Some(inicio);
    }
}

impl Bolsa for Grabada {
    async fn revisar_cupo(&self, ahora: u64) {
        Grabada::revisar_cupo(self, ahora).await;
    }

    fn comun(&self) -> Arc<Mutex<Comun>> {
        Arc::clone(&self.compartido)
    }

    #[cfg(feature = "repaso-noche")]
    const SOLO_MEMORIA: bool = !cfg!(test);

    fn paradas(&self) -> Option<&Mutex<Vec<Value>>> {
        self.paradas.as_ref()
    }

    #[cfg(not(test))]
    async fn auxiliar(&self, s: &str, p: Peticion) -> Resultado<Value> {
        tokio::time::sleep(self.tarda).await;
        let mut e = self.al_dia();
        let campo = |n| dato(&p.consulta, n).ok_or("orden de protección incompleta");
        if let Some(ms) = dato(&p.consulta, "countdownTime") {
            let ms = ms.parse::<u64>().map_err(|_| "temporizador inválido")?;
            let i = self.indice(s);
            if ms == 0 {
                e.medidas.relojes.remove(&i);
            } else {
                e.medidas.relojes.insert(i, self.ahora() + ms);
            }
            return Ok(json!({"symbol":s,"countdownTime":ms}));
        }
        let id = campo("clientAlgoId")?;
        let mut lista = self
            .paradas
            .as_ref()
            .ok_or("sin protección")?
            .lock()
            .unwrap();
        if p.metodo == Metodo::Post {
            let v = json!({"symbol":s,"clientAlgoId":id,"side":campo("side")?,"positionSide":campo("positionSide")?,
                "orderType":"STOP_MARKET","algoType":"CONDITIONAL","workingType":"MARK_PRICE",
                "closePosition":true,"triggerPrice":campo("triggerPrice")?,"algoStatus":"NEW"});
            parada::leer(&v).ok_or("parada inválida")?;
            lista.push(v.clone());
            return Ok(v);
        }
        let Some(i) = lista.iter().position(|v| v["clientAlgoId"] == id) else {
            return Ok(json!({"code":-2013}));
        };
        if p.metodo == Metodo::Delete {
            lista.swap_remove(i);
            return Ok(json!({"clientAlgoId":id,"code":200}));
        }
        Ok(if lista[i]["algoStatus"] == "NEW" {
            lista[i].clone()
        } else {
            lista.swap_remove(i)
        })
    }

    #[cfg(test)]
    async fn auxiliar(&self, s: &str, p: Peticion) -> Resultado<Value> {
        tokio::time::sleep(self.tarda).await;
        let mut e = self.al_dia();
        e.medidas.peso += p.coste.peso;
        e.medidas.enviadas += p.coste.ordenes as u64;
        let campo = |n| dato(&p.consulta, n).ok_or("orden de protección incompleta");
        if let Some(ms) = dato(&p.consulta, "countdownTime") {
            let ms = ms.parse::<u64>().map_err(|_| "temporizador inválido")?;
            let i = self.indice(s);
            if ms == 0 {
                e.medidas.relojes.remove(&i);
            } else {
                e.medidas.relojes.insert(i, self.ahora() + ms);
            }
            return Ok(json!({"symbol":s,"countdownTime":ms}));
        }
        if p.ruta == CONDICIONALES && p.metodo == Metodo::Get {
            let lista = oido::abre(self.paradas.as_ref().ok_or("sin protección")?);
            return Ok(lista
                .iter()
                .filter(|v| v["algoStatus"] == "NEW" && (s.is_empty() || v["symbol"] == s))
                .cloned()
                .collect());
        }
        let id = campo("clientAlgoId")?;
        let mut lista = self
            .paradas
            .as_ref()
            .ok_or("sin protección")?
            .lock()
            .unwrap();
        if p.metodo == Metodo::Post {
            let v = json!({"symbol":s,"clientAlgoId":id,"side":campo("side")?,"positionSide":campo("positionSide")?,
                "orderType":"STOP_MARKET","algoType":"CONDITIONAL","workingType":"MARK_PRICE",
                "closePosition":true,"triggerPrice":campo("triggerPrice")?,"algoStatus":"NEW"});
            if campo("closePosition")? != "true"
                || campo("workingType")? != "MARK_PRICE"
                || campo("type")? != "STOP_MARKET"
                || campo("algoType")? != "CONDITIONAL"
            {
                return Err("parada incompatible".into());
            }
            let (_, _, disparo) = parada::leer(&v).ok_or("parada inválida")?;
            let i = self.indice(s);
            let marca = e.marcas[i];
            if !marca.is_finite() || marca <= 0. {
                return Err(format!("sin marca de {s}"));
            }
            if (marca - disparo.abs()) * disparo <= 0. {
                return Ok(json!({"code":-2021}));
            }
            if lista
                .iter()
                .any(|a| a["symbol"] == s && a["side"] == v["side"] && a["algoStatus"] == "NEW")
            {
                return Ok(json!({"code":-4130}));
            }
            lista.push(v.clone());
            return Ok(v);
        }
        let Some(i) = lista
            .iter()
            .position(|v| v["symbol"] == s && v["clientAlgoId"] == id)
        else {
            return Ok(json!({"code":-2013}));
        };
        if p.metodo == Metodo::Delete {
            if lista[i]["algoStatus"] != "NEW" {
                return Ok(json!({"code":-2011}));
            }
            lista[i]["algoStatus"] = json!("CANCELED");
            return Ok(json!({"clientAlgoId":id,"code":200}));
        }
        Ok(if lista[i]["algoStatus"] == "NEW" {
            lista[i].clone()
        } else {
            lista.swap_remove(i)
        })
    }

    fn canal(&self) -> Option<&oido::Canal> {
        self.canal.as_ref()
    }
    fn frenada(&self) {
        let ahora = self.ahora();
        let mut e = oido::abre(&self.estado);
        let m = &mut e.medidas;
        #[cfg(feature = "repaso-noche")]
        {
            m.silencio = m.silencio.max(ahora.saturating_sub(m.ultima.max(self.t0)));
        }
        m.ultima = ahora;
    }
    fn mide(&self, despierta: bool, extra: bool, o: Option<&Objetivo>, pedidos: &[Pedido]) {
        let mut guarda = self.estado.lock().unwrap();
        if guarda.medidas.diario.is_some() && guarda.ms < self.ahora() {
            drop(guarda);
            guarda = self.al_dia();
        }
        let e = &mut *guarda;
        let m = &mut e.medidas;
        m.despertares += u64::from(despierta);
        let vivo = o.and_then(|o| o.vivo.as_ref());
        if let Some(v) = vivo.filter(|v| v.mirado > m.ultima) {
            #[cfg(feature = "repaso-noche")]
            {
                let anterior = m.ultima.max(self.t0);
                m.silencio = m.silencio.max(v.mirado.saturating_sub(anterior));
            }
            (m.ultima, m.por_aviso) = (v.mirado, extra);
            m.decisiones[usize::from(extra)] += 1;
        }
        if m.por_aviso {
            let nuevas = pedidos.iter().filter(|p| p.metodo == Metodo::Post);
            m.extra.extend(nuevas.map(|p| p.id));
        }
        #[cfg(test)]
        if let Some(d) = &mut m.diario {
            use strategy_core::bolsa_abierta::Nota::*;
            let origen = if m.por_aviso { "aviso" } else { "reloj" };
            for p in pedidos.iter().filter(|p| p.esperado.is_some()) {
                let s = &p.simbolo;
                let nota = vivo.and_then(|v| {
                    let i = v.nombres.binary_search(s).ok()?;
                    v.notas.as_ref()?.lock().unwrap().get(i).copied()
                });
                let (x, y) = match nota {
                    Some(Sitio(x, y)) => (x, y),
                    Some(Puntos(x) | Noticia(x, _)) => (x, f64::NAN),
                    _ => (f64::NAN, f64::NAN),
                };
                let c = e.cola.as_ref().unwrap();
                let medio = match c.puntas[self.de[self.indice(s)]] {
                    Some([b, _, a, _]) if c.vale(e.segundo) && a > b && b > 0. => (b + a) / 2.,
                    _ => f64::NAN,
                };
                let datos = format!("{},{medio},{x},{y},{origen}", e.ms);
                d.pedidos.insert((p.id, p.envio), datos);
            }
        }
    }
    async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
        #[cfg(test)]
        {
            oido::abre(&self.estado).medidas.peso += 1;
        }
        #[cfg(test)]
        if let Some(datos) = &self.tablas {
            return mantenimiento::leer(datos);
        }
        tramos_simulados(self.monedas.iter().cloned(), 20, 1e9)
    }

    fn ahora(&self) -> u64 {
        self.t0 + self.origen.elapsed().as_millis() as u64
    }

    async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
        #[cfg(test)]
        {
            oido::abre(&self.estado).medidas.peso += Peticion::publica(Dato::Catalogo).coste.peso;
        }
        #[cfg(test)]
        if self.tablas.is_some() {
            return contratos_de(&self.reglas, |_| true, cerrada::es_suyo, true);
        }
        if self.bolsa {
            cerrada::catalogo(&self.reglas)
        } else {
            catalogo(&self.reglas)
        }
    }

    async fn datos(&self, d: Dato<'_>) -> Resultado<Value> {
        #[cfg(test)]
        {
            oido::abre(&self.estado).medidas.peso += Peticion::publica(d).coste.peso;
        }
        let hora = |t: u64| (t / HORA_MS - self.ini) as usize;
        Ok(match d {
            Dato::Hora => json!({}),
            Dato::Catalogo | Dato::CatalogoReal => self.reglas.clone(),
            Dato::Volumen => {
                // Aquí se nota lo que tarda en bajar tres mil horas de cien monedas.
                tokio::time::sleep(Duration::from_secs(60)).await;
                let h = hora(self.ahora());
                let dia = |i| (h - 24..h).map(|k| self.vela(i, k)[3]).sum::<f64>();
                (self.monedas[..self.propias].iter().enumerate())
                    .map(|(i, s)| json!({"symbol": s, "quoteVolume": dia(i), "lastPrice": self.vela(i, h - 1)[0]}))
                    .collect()
            }
            Dato::Precios | Dato::Indices | Dato::Libros | Dato::LibrosReales
                if self.canal.is_some() =>
            {
                let m = self.canal().unwrap().grabada().ok_or("sin foto")?;
                (m.precios.iter()).map(|(s,p)| {
                    let (b,a)=m.libros[s];
                    json!({"symbol":s,"price":p,"indexPrice":m.indices[s],"bidPrice":b,"askPrice":a})
                }).collect()
            }
            Dato::Precios => {
                let e = self.al_dia();
                let ultimos = e.marca.as_ref().map_or(&e.marcas, |m| &m.ultimos);
                (self.monedas.iter().zip(ultimos))
                    .filter(|(_, p)| p.is_finite())
                    .map(|(s, p)| json!({"symbol": s, "price": p}))
                    .collect()
            }
            Dato::Indices => {
                let e = self.al_dia();
                let ahora = instante(&e.indice, e.segundo, self.propias);
                let acabado = self.ahora() / MINUTO_MS * MINUTO_MS - MINUTO_MS;
                (self.monedas.iter().enumerate())
                    .filter_map(|(i, s)| {
                        let visto = ahora.map(|x| x[self.de[i]]).filter(|x| x.is_finite());
                        let vale = match visto {
                            Some(x) => decimal(x),
                            None => self.minuto(i, acabado, true)?,
                        };
                        Some(json!({"symbol": s, "indexPrice": vale.to_string()}))
                    })
                    .collect()
            }
            Dato::Minutos {
                simbolo,
                desde,
                n,
                indice,
            } => {
                let i = self
                    .monedas
                    .iter()
                    .position(|s| s == simbolo)
                    .ok_or("sin minutos")?;
                (0..n as u64)
                    .map(|k| desde + k * MINUTO_MS)
                    .filter(|t| t + MINUTO_MS <= self.ahora())
                    // minutos.bin no guarda recuentos. Un precio grabado indica presencia y NaN deja hueco.
                    .filter_map(|t| {
                        Some(json!([t, 0, 0, 0, self.minuto(i, t, indice)?, 0, 0, 0, 1]))
                    })
                    .collect()
            }
            Dato::Libros | Dato::LibrosReales => {
                let e = self.al_dia();
                (self.monedas.iter().enumerate())
                    .filter_map(|(i, s)| {
                        let (compra, venta) = e.mejor(i, self)?;
                        Some(json!({"symbol": s, "bidPrice": compra, "askPrice": venta}))
                    })
                    .collect()
            }
            Dato::Velas {
                simbolo,
                desde,
                n,
                prima,
            } => {
                let i = self.indice(simbolo);
                (0..n)
                    .filter(|k| self.vela(i, hora(desde) + k)[0].is_finite())
                    .map(|k| {
                        let (t, v) = (desde + k as u64 * HORA_MS, self.vela(i, hora(desde) + k));
                        let golpe = self.golpe.filter(|(ms, _)| t + HORA_MS > *ms);
                        let v = &[&[v[0] * golpe.map_or(1.0, |g| g.1)], &v[1..]].concat();
                        if prima {
                            json!([t, 0, 0, 0, v[6]])
                        } else {
                            json!([
                                t,
                                0,
                                v[1],
                                v[2],
                                v[0],
                                0,
                                t + HORA_MS - 1,
                                v[3],
                                v[4],
                                0,
                                v[5]
                            ])
                        }
                    })
                    .collect()
            }
            Dato::Pagos {
                simbolo,
                desde,
                hasta,
            } => {
                // Se piden por su nombre de verdad: el de USDC es el que cobra de más
                let base = simbolo.strip_suffix("USDC");
                let i = base.map_or_else(
                    || self.indice(simbolo),
                    |b| self.indice(&format!("{b}USDT")),
                );
                let mas = base.map_or(0.0, |_| COBRA_MAS);
                (desde.div_ceil(HORA_MS) * HORA_MS..=hasta)
                    .step_by(HORA_MS as usize)
                    .filter(|t| hora(*t) < self.horas && self.vela(i, hora(*t))[7].is_finite())
                    .take(PAGOS)
                    .map(|t| json!({"symbol": simbolo, "fundingTime": t, "fundingRate": self.vela(i, hora(t))[7] + mas}))
                    .collect()
            }
        })
    }

    fn parejas(&self) -> Vec<(String, String, bool)> {
        self.parejas.clone()
    }

    async fn fuera(
        &self,
        plaza: usize,
        simbolo: &str,
        desde: u64,
        hasta: u64,
    ) -> Resultado<fuera::Velas> {
        let mut plazas = self.plazas.lock().unwrap();
        let todas = plazas.entry((plaza, simbolo.into())).or_insert_with(|| {
            let ruta = format!("plazas/{}/{simbolo}.json", ["upbit", "coinbase"][plaza]);
            let datos = std::fs::read(self.carpeta.join(ruta)).unwrap_or(b"[]".to_vec());
            let filas: Vec<[f64; 3]> = serde_json::from_slice(&datos).unwrap();
            (filas.iter())
                .filter(|f| strategy_core::plazas::se_mira(plaza, f[0] as u64))
                .map(|[t, p, v]| (*t as u64 * 1000, [*p, *v]))
                .collect()
        });
        let dentro = |t: u64| t > desde && t <= hasta;
        Ok(todas.iter().filter(|(t, _)| dentro(*t)).copied().collect())
    }

    async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
        #[cfg(test)]
        {
            oido::abre(&self.estado).medidas.peso += 5;
        }
        self.contesta(1 << 60)?;
        let e = self.al_dia();
        let abiertas = self
            .monedas
            .iter()
            .zip(&e.posiciones)
            .filter(|(_, p)| p.0 != 0.0);

        let mut patrimonio = e.patrimonio();
        // La cuenta de verdad va con la marca aunque los precios lleguen por el canal
        if let (Some(c), None) = (self.canal(), &e.marca) {
            let m = c.grabada().unwrap_or_default();
            patrimonio = e.saldo;
            for (s, &(q, p)) in abiertas.clone() {
                patrimonio += q * (m.precios.get(s).ok_or("sin foto")? - p);
            }
        }
        // Sin posiciones ni reservas del otro motor. Ambos ven el mismo patrimonio neto.
        if let Some(otra) = oido::abre(&self.compartido).fotos.first_mut() {
            otra.patrimonio = patrimonio;
        }
        Ok(Cuenta {
            patrimonio,
            #[cfg(feature = "repaso-noche")]
            marcas: self
                .monedas
                .iter()
                .cloned()
                .zip(e.marcas.iter().copied())
                .collect(),
            posiciones: abiertas.map(|(s, p)| (s.clone(), p.0)).collect(),
            palancas: self.monedas.iter().map(|s| (s.clone(), 20)).collect(),
            ..Default::default()
        })
    }

    async fn abiertas(&self) -> Resultado<Abiertas> {
        #[cfg(test)]
        {
            oido::abre(&self.estado).medidas.peso += 40;
        }
        self.contesta(2 << 60)?;
        let e = self.al_dia();
        let vivas = (e.vivas.iter().map(|id| (id, &e.ordenes[id]))).filter(|(_, o)| o.viva);
        Ok(vivas
            .map(|(id, o)| (*id, self.monedas[o.moneda].clone()))
            .collect())
    }

    async fn reservada(&self) -> Resultado<()> {
        Ok(())
    }

    async fn tratos(&self, simbolo: &str, desde: u64, hasta: u64) -> Resultado<Value> {
        let i = self.indice(simbolo);
        let suyos = |t: &&(u64, usize, Value)| t.1 == i && (desde..=hasta).contains(&t.0);
        let mut e = self.estado.lock().unwrap();
        if e.cola.is_some() {
            drop(e);
            e = self.al_dia();
        }
        #[cfg(test)]
        {
            e.medidas.peso += 5;
        }
        Ok(e.tratos.iter().filter(suyos).map(|t| t.2.clone()).collect())
    }

    async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
        #[cfg(test)]
        if let Ok(coste) = coste_de_firma(p.metodo, ORDEN, true) {
            let mut e = oido::abre(&self.estado);
            e.medidas.peso += coste.peso;
            e.medidas.enviadas += coste.ordenes as u64;
        }
        let mal = self.averia(p.id ^ (p.envio << 40) ^ ((p.metodo as u64) << 62));
        match mal {
            Some(Averia::NoLlega) => {
                tokio::time::sleep(Duration::from_secs(2)).await;
                return Err("sin red".into());
            }
            Some(Averia::SinCupo) => return Ok(Respuesta::SinTurno),
            _ => {}
        }
        let r = self.atiende(p).await;
        match mal {
            Some(Averia::Callada) => {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Err("tiempo agotado".into())
            }
            Some(_) => {
                tokio::time::sleep(Duration::from_secs(8)).await;
                r
            }
            None => r,
        }
    }
}

fn del_entorno<T: std::str::FromStr>(clave: &str, si_no: T) -> T {
    std::env::var(clave)
        .ok()
        .map_or(si_no, |x| x.parse().unwrap_or_else(|_| panic!("{clave}")))
}

/// Mide en el mismo instante que la cuenta. El fin de la observación no es una orden de liquidar.
/// Se ejecuta bajo un reloj de Tokio detenido, sólo con datos locales.
#[cfg(feature = "repaso-noche")]
pub async fn repasa_bolsa(
    carpeta: &Path,
    desde: u64,
    hasta: u64,
    dinero: f64,
    inicial: &std::collections::BTreeMap<String, (f64, f64, f64)>,
    paradas: bool,
    oscuras: Option<f64>,
    mut config: Configuracion<'_>,
) -> Resultado<(u64, u64, f64, u64, std::collections::BTreeMap<String, f64>)> {
    config.limites()?;
    if desde < 440 * HORA_MS
        || !config.bolsa
        || config.semana.is_none()
        || desde >= hasta
        || !dinero.is_finite()
        || dinero <= 0.0
    {
        return Err("intervalo, dinero o modelo de semana inválido".into());
    }
    let eje: Value = serde_json::from_slice(
        &std::fs::read(carpeta.join("eje.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if eje["desde"] != desde || eje["hasta"] != hasta || eje["ini"] != desde / HORA_MS - 440 {
        return Err("no son la misma noche: el eje no coincide con la cuenta".into());
    }
    let receta = ajustes(&config)?;
    config.tamano = receta.veces;
    config.referencia.get_or_insert((dia_utc(desde), dinero));
    let mut grabada = Grabada::abre(carpeta, desde, dinero, true, 0);
    if config.tope.is_some() {
        let mut comun = oido::abre(&grabada.compartido);
        comun.tope = config.tope;
        comun.oscuras = oscuras;
        comun.fotos = vec![Cuenta::default(); 2];
    }
    grabada.tarda = Duration::from_millis(500);
    grabada.paradas = paradas.then(Mutex::default);
    oido::abre(&grabada.estado).marca = Some(Marca::nueva(grabada.monedas.len()));
    grabada.activa(escucha_en_repaso(&config, receta.cada_semana));
    grabada.contratos().await?;
    if !inicial.is_empty() {
        // Consumir la cinta hasta la foto sin volver a cobrar la hora de apertura.
        let mut e = grabada.al_dia_en(desde);
        e.hereda(&grabada.monedas, dinero, inicial)?;
    }
    let b = Arc::new(grabada);
    let registro = Registro::leer(config.estado, "simulada".into())?;
    let tarea = llevar(
        Arc::clone(&b),
        Receta::Bolsa(receta),
        registro,
        false,
        config,
    );
    let corte = b.origen + Duration::from_millis(hasta - desde);
    tokio::select! {
        biased;
        _ = tokio::time::sleep_until(corte) => {}
        fin = b.reproduce(tarea) => {
            fin?;
            return Err("la simulación terminó antes del corte".into());
        }
    }
    if config.cambia.is_some_and(|c| !c.completo()) {
        return Err("TG_CARTERA_CAMBIA: no se aplicaron todas las versiones".into());
    }
    let e = b.al_dia_en(hasta);
    let fin = e.patrimonio();
    let m = &e.medidas;
    if !fin.is_finite()
        || m.ultima == 0
        || hasta.saturating_sub(m.ultima) > 15 * MINUTO_MS
        || m.silencio > 15 * MINUTO_MS
        || e.ms != hasta
    {
        return Err("simulación sin decisiones continuas o sin valoración al corte".into());
    }
    let volumen = e
        .suma
        .volumen
        .iter()
        .map(|(&i, &v)| (b.monedas[i].clone(), v))
        .collect();
    Ok((b.t0, e.ms, fin, m.decisiones.iter().sum(), volumen))
}

#[cfg(test)]
#[ignore = "necesita el libro grabado, en TG_SIMULA"]
#[tokio::test(start_paused = true)]
async fn la_cartera_entera_contra_el_libro_grabado() {
    let carpeta = PathBuf::from(std::env::var("TG_SIMULA").expect("TG_SIMULA"));
    let bolsa = std::env::var_os("TG_SIMULA_BOLSA").is_some();
    let lee = |clave: &str| std::env::var_os(clave);
    let sabe = aprendido(
        lee("TG_CARTERA_BOLSA_APRENDIDO"),
        lee("TG_CARTERA_BOLSA_APRENDIDO_SHA256"),
    );
    let sabe = sabe.unwrap();
    let semana = de_semana(
        lee("TG_CARTERA_BOLSA_SEMANA"),
        lee("TG_CARTERA_BOLSA_SEMANA_SHA256"),
    );
    let semana = semana.unwrap();
    let receta = if bolsa {
        let manda = repartidor(
            lee("TG_CARTERA_BOLSA_SEMANA_REGLA"),
            lee("TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256"),
        );
        let manda = manda.unwrap();
        let numero = |k: &str| std::env::var(k).ok().map(|x| x.parse().unwrap());
        let en_uno = numero("TG_CARTERA_BOLSA_EN_UNO");
        Receta::Bolsa(cerrada::Ajustes {
            veces: del_entorno("TG_CARTERA_TAMANO", 1.0),
            sabe: sabe.clone(),
            semana: semana.clone(),
            cada: ritmo(Some(del_entorno("TG_CARTERA_BOLSA_CADA", 60))).unwrap(),
            cada_semana: ritmo(Some(del_entorno("TG_CARTERA_BOLSA_SEMANA_CADA", 60))).unwrap(),
            en_uno,
            familias: familias(
                lee("TG_CARTERA_BOLSA_FAMILIAS"),
                lee("TG_CARTERA_BOLSA_FAMILIAS_SHA256"),
                en_uno,
            )
            .unwrap(),
            pierde: del_entorno("TG_CARTERA_BOLSA_PIERDE", 0.09),
            suelta: numero("TG_CARTERA_BOLSA_SUELTA"),
            dolares: std::env::var("TG_CARTERA_BOLSA_SEMANA_DOLARES")
                .ok()
                .map(|x| x.parse().unwrap()),
            delante: del_entorno("TG_CARTERA_BOLSA_DELANTE", 0) == 1,
            contratos: std::env::var("TG_CARTERA_BOLSA_CONTRATOS")
                .ok()
                .map(|x| x.parse().unwrap()),
            entre_todos: numero("TG_CARTERA_TOPE"),
            juntos: std::env::var("TG_CARTERA_BOLSA_JUNTOS")
                .ok()
                .map(|x| x.parse().unwrap()),
            quita: lista(&std::env::var("TG_CARTERA_BOLSA_QUITA").unwrap_or_default()).unwrap(),
            quita_semana: match &manda {
                Some(r) => r.quita.clone(),
                None => {
                    lista(&del_entorno("TG_CARTERA_BOLSA_SEMANA_QUITA", String::new())).unwrap()
                }
            },
            repartidor: manda,
            resultados: resultados(
                lee("TG_CARTERA_BOLSA_RESULTADOS"),
                lee("TG_CARTERA_BOLSA_RESULTADOS_SHA256"),
            )
            .unwrap(),
            aperturas: aperturas(
                lee("TG_CARTERA_BOLSA_APERTURAS"),
                lee("TG_CARTERA_BOLSA_APERTURAS_SHA256"),
            )
            .unwrap(),
        })
    } else {
        let modelos = std::env::var("TG_SIMULA_MODELOS").expect("TG_SIMULA_MODELOS");
        let seis = Arc::new(Seis::lee(&std::fs::read(modelos).unwrap()).unwrap());
        Receta::Seis(seis, del_entorno("TG_CARTERA_PAREJAS", 0.0))
    };
    let desde: u64 = del_entorno("TG_SIMULA_DESDE", 1_796_436_000_000);
    let hasta: u64 = del_entorno("TG_SIMULA_HASTA", 1_797_742_200_000);
    let dinero = del_entorno("TG_SIMULA_DINERO", 1_656.0);
    let con_gemelo = del_entorno("TG_SIMULA_PAREJAS", 0);
    let mut b = Grabada::abre(&carpeta, desde, dinero, bolsa, con_gemelo);
    let entero = std::env::var("TG_SIMULA_ENTERO").as_deref() == Ok("1");
    if !entero && std::env::var_os("TG_SIMULA_COMPARA").is_some() {
        let foto = FotoDia::leer(&carpeta).unwrap();
        let tarifas = b
            .monedas
            .iter()
            .map(|s| foto.tarifa(s))
            .collect::<Resultado<Vec<_>>>()
            .unwrap();
        let e = b.estado.get_mut().unwrap();
        e.pb = tarifas;
        e.hora = u64::MAX;
    }
    let mut tope = None;
    if entero {
        let numero = |nombre| std::env::var(nombre).unwrap().parse::<f64>().unwrap();
        let limite = numero("TG_CARTERA_TOPE");
        assert_eq!(std::env::var("TG_CARTERA_BOLSA_PARADA").as_deref(), Ok("1"));
        let nombres = lista(&std::env::var("TG_CARTERA_EMPRESAS").unwrap()).unwrap();
        b.preparar(nombres, limite, numero("TG_CARTERA_A_OSCURAS"))
            .await
            .unwrap();
        b.origen = Instant::now();
        tope = Some(limite);
    }
    let archivo = lee("TG_SIMULA_ORDENES").map(|ruta| {
        let e = b.estado.get_mut().unwrap();
        assert!(e.cola.is_some() && !b.ideal, "se necesita cola");
        e.medidas.diario = Some(Box::default());
        std::io::BufWriter::new(std::fs::File::create_new(ruta).unwrap())
    });
    let trabajo = std::env::temp_dir().join(format!("cartera_simula_{}", std::process::id()));
    std::fs::create_dir_all(&trabajo).unwrap();
    let config = Configuracion {
        activa: true,
        bolsa,
        cada_precio: std::env::var("TG_CARTERA_BOLSA_CADA_PRECIO").as_deref() == Ok("1"),
        semana: semana.as_ref(),
        en_uno: match &receta {
            Receta::Bolsa(a) => a.en_uno,
            _ => None,
        },
        tope,
        estado: &trabajo.join("estado.json"),
        alto: &trabajo.join("ALTO"),
        hasta: Some(hasta),
        referencia: Some((dia_utc(desde), dinero)),
        tamano: del_entorno("TG_CARTERA_TAMANO", 1.0),
        recoge: del_entorno("TG_CARTERA_RECOGE", 0),
        ..Default::default()
    };
    let registro = Registro::leer(config.estado, "simulada".into()).unwrap();
    b.activa(config.por_precio().is_some());
    let b = Arc::new(b);
    let tarea = llevar(Arc::clone(&b), receta, registro, false, config);
    let fin = b.reproduce(tarea).await;
    // Para leerlo con vigia_cartera junto a esta salida, y comparar lo que apunta con lo que suma este libro
    if let Some(ruta) = std::env::var_os("TG_SIMULA_DETALLE") {
        let suyo = if bolsa {
            "detalle_bolsa.jsonl"
        } else {
            "detalle.jsonl"
        };
        std::fs::copy(trabajo.join(suyo), ruta).unwrap();
    }
    std::fs::remove_dir_all(&trabajo).unwrap();
    let mut e = b.al_dia();
    if let Some(f) = archivo {
        e.escribe_ordenes(f);
    }
    println!(
        "FIN {fin:?} dinero {dinero} -> {:.4} {:?}",
        e.patrimonio(),
        e.suma
    );
    e.medidas.resumen();
    if std::env::var_os("TG_SIMULA_COMPARA").is_some() {
        assert!(
            fin.is_ok() && e.ms >= hasta,
            "repetición incompleta {fin:?}"
        );
        let m = &e.medidas;
        let c = oido::abre(&b.compartido);
        let vetos = c.vetos_simulados;
        let activo = b.paradas().is_some()
            && c.medir_simulacion
            && c.tope.is_some()
            && c.oscuras.is_some()
            && c.empresas.is_some()
            && c.costes.is_some();
        assert_eq!(activo, entero, "perfil incorrecto");
        println!(
            "BALANCE {}",
            json!({"activo":activo,"ganancia":e.patrimonio()-dinero,"ordenes":m.enviadas,
            "peso_min":m.peso as f64 * 60000. / (hasta-desde) as f64,
            "vetos":vetos,"parada":m.disparadas,"cierres":m.cierres,"retiradas":m.retiradas})
        );
    }
    if b.averias.is_some() {
        let [no_llega, sin_cupo, callada, tarde] = e.medidas.averias;
        println!("AVERIAS no_llega={no_llega} sin_cupo={sin_cupo} callada={callada} tarde={tarde}");
    }
    assert!(e.posiciones.iter().all(|p| p.0 == 0.0));
}

#[cfg(test)]
pub(super) mod pruebas_cola {
    use super::*;
    use Lado::{Compra, Venta};

    type Fila = (u32, u16, [f64; 4]);
    const LIBRO: Fila = (0, 2, [100.0, 100.0, 103.0, 4.0]);

    fn venta(ms: u32, precio: f64, cantidad: f64) -> Fila {
        (ms, 1, [precio, cantidad, 0.0, 0.0])
    }

    #[test]
    fn el_corto_heredado_ya_esta_valorado() {
        let b = bolsa(&[]);
        let mut e = b.estado.lock().unwrap();
        let inicial = std::collections::BTreeMap::from([("X".into(), (-2., 110., 100.))]);
        e.hereda(&b.monedas, 1000., &inicial).unwrap();
        assert_eq!(e.saldo, 980.);
        assert_eq!(e.patrimonio(), 1000.);
        e.marcas[0] = 105.;
        assert_eq!(e.patrimonio(), 990.);
        assert!(e.hereda(&[], 1000., &inicial).is_err());
    }

    fn bolsa(filas: &[Fila]) -> Grabada {
        let mut cola = Cola::nueva(1);
        cola.datos.extend_from_slice(b"COL1\x01\0\0\0");
        cola.datos.extend([1; 3600]);
        for (ms, clase, valores) in filas {
            cola.datos.extend(ms.to_le_bytes());
            cola.datos.extend(0u16.to_le_bytes());
            cola.datos.extend(clase.to_le_bytes());
            for v in valores {
                cola.datos.extend(v.to_le_bytes());
            }
        }
        Grabada {
            canal: None,
            carpeta: PathBuf::new(),
            monedas: vec!["X".into()],
            propias: 1,
            de: vec![0],
            parejas: vec![],
            columnas: 5,
            parte: None,
            tarda: Duration::from_millis(10),
            golpe: None,
            reglas: json!({"symbols":[{"symbol":"X","filters":[
                {"filterType":"LOT_SIZE","stepSize":"0.1"},
                {"filterType":"PRICE_FILTER","tickSize":"0.5"}
            ]}]}),
            ini: 0,
            horas: 1,
            velas: vec![0.0; 8],
            minutos: (0, vec![]),
            t0: 0,
            ideal: false,
            bolsa: true,
            reaccion: None,
            averias: None,
            origen: Instant::now(),
            #[cfg(test)]
            compartido: Arc::default(),
            #[cfg(test)]
            tablas: None,
            paradas: None,
            plazas: Mutex::default(),
            estado: Mutex::new(Estado {
                medidas: Medidas::default(),
                pb: vec![DE_BOLSA],
                saldo: 50.0,
                posiciones: vec![(0.0, 0.0)],
                marcas: vec![100.0],
                marca: None,
                ordenes: BTreeMap::new(),
                vivas: BTreeSet::new(),
                segundo: 0,
                hora: 0,
                ms: 0,
                cola: Some(cola),
                // Extremos que llenarían las órdenes si entrara el modo antiguo.
                libro: Some(vec![100.0, 103.0, 100.0, 90.0, 110.0]),
                indice: None,
                pasan: None,
                suma: Suma::default(),
                cogido: BTreeMap::new(),
                tratos: vec![],
            }),
        }
    }

    #[cfg(feature = "repaso-noche")]
    #[tokio::test(start_paused = true)]
    async fn dos_reglas_reciben_la_misma_venta_y_solo_una_se_para() {
        let cinta = [LIBRO, venta(120, 100., 102.)];
        let mut a = bolsa(&cinta);
        let b = bolsa(&cinta);
        let id = format!("tgpb1-{}-1", &sha256_hex(b"X")[..12]);
        a.paradas = Some(Mutex::new(vec![json!({
            "symbol":"X","clientAlgoId":id,"triggerPrice":"95","side":"SELL","positionSide":"LONG",
            "orderType":"STOP_MARKET","algoType":"CONDITIONAL","closePosition":true,
            "workingType":"MARK_PRICE","algoStatus":"NEW"
        })]));
        for mesa in [&a, &b] {
            mesa.orden(&pide(1, Compra, 100., 5.)).await.unwrap();
        }
        hasta(&a, 120).await;
        let mut una = a.al_dia();
        let otra = b.al_dia();
        // Hay cien delante. Cada una recibe las dos restantes con idéntico identificador.
        for e in [&*una, &*otra] {
            assert_eq!(e.ordenes[&1].llenado, 2.);
            assert_eq!(e.tratos.len(), 1);
            assert_eq!(e.posiciones[0], (2., 100.));
        }
        una.marcas[0] = 95.;
        a.protege(&mut una);
        assert_eq!(una.posiciones[0].0, 0.);
        assert!(una.saldo < otra.saldo);
        assert_eq!(otra.saldo, 50.);
        assert!(otra.ordenes[&1].viva);
        assert_eq!(otra.posiciones[0].0, 2.);
        assert_eq!(otra.tratos.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn la_marca_de_manana_no_cierra_hoy() {
        let mut b = bolsa(&[]);
        b.t0 = 86_399_000;
        b.ini = 23;
        b.horas = 2;
        b.velas = vec![0.; 16];
        b.paradas = Some(Mutex::default());
        b.carpeta = std::env::temp_dir().join(format!(
            "madrugada_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(b.carpeta.join("libro")).unwrap();
        let manana = [89_f32, 91., 90., 88., 92.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        std::fs::write(b.carpeta.join("libro/24.bin"), manana.repeat(3600)).unwrap();
        {
            let e = b.estado.get_mut().unwrap();
            e.cola = None;
            e.hora = 23;
            e.segundo = 86_399;
            e.posiciones[0] = (1., 100.);
        }
        b.auxiliar("X", condicional(95)).await.unwrap();
        assert_eq!(b.al_dia_en(86_399_999).posiciones[0].0, 1.);
        let e = b.al_dia_en(86_400_000);
        assert_eq!(e.posiciones[0].0, 0.);
        assert_eq!(e.tratos[0].0, 86_400_000);
        assert_eq!(e.suma.cruzando, 89.);
    }

    #[tokio::test(start_paused = true)]
    async fn lista_y_quita_solo_las_vivas() {
        let mut b = bolsa(&[LIBRO]);
        b.paradas = Some(Mutex::default());
        b.al_dia_en(0).posiciones[0] = (1., 100.);
        b.auxiliar("X", condicional(95)).await.unwrap();
        let listar = || {
            let mut p = Peticion::publica(Dato::Hora);
            p.ruta = CONDICIONALES;
            p
        };
        assert_eq!(
            b.auxiliar("X", listar())
                .await
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let mut baja = condicional(95);
        baja.metodo = Metodo::Delete;
        assert_eq!(b.auxiliar("X", baja).await.unwrap()["code"], 200);
        assert_eq!(b.auxiliar("X", listar()).await.unwrap(), json!([]));
    }

    #[tokio::test(start_paused = true)]
    async fn vence_antes_del_trato() {
        let mut b = bolsa(&[LIBRO, venta(123, 89., 5.)]);
        b.paradas = Some(Mutex::default());
        b.orden(&pide(7, Compra, 90., 1.)).await.unwrap();
        let mut p = Peticion::publica(Dato::Hora);
        p.ruta = "/fapi/v1/countdownCancelAll";
        p.metodo = Metodo::Post;
        p.consulta = "symbol=X&countdownTime=103".into();
        b.auxiliar("X", p).await.unwrap();
        assert!(b.al_dia_en(122).ordenes[&7].viva);
        let e = b.al_dia_en(123);
        assert!(!e.ordenes[&7].viva);
        assert_eq!(e.ordenes[&7].llenado, 0.);
        assert_eq!(e.medidas.retiradas, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn dos_minutos_con_la_misma_marca() {
        dos_minutos(false).await;
        dos_minutos(true).await;
    }

    #[tokio::test(start_paused = true)]
    #[ignore = "compara.sh --sintetico"]
    async fn pasada_de_dos_minutos() {
        dos_minutos(std::env::var("TG_SIMULA_ENTERO").as_deref() == Ok("1")).await;
    }

    async fn dos_minutos(entero: bool) {
        let mut b = bolsa(&[
            (0, 2, [99., 10., 100., 10.]),
            (1500, 2, [98., 10., 99., 10.]),
            (3000, 2, [104., 10., 105., 10.]),
        ]);
        b.paradas = entero.then(Mutex::default);
        {
            let e = b.estado.get_mut().unwrap();
            let mut fotos = [99., 100., 100., 99., 100.].repeat(3600);
            fotos[12] = 98.;
            e.libro = Some(fotos);
            e.pb[0] = [0., 4.];
        }
        b.orden(&pide(1, Compra, 0., 1.)).await.unwrap();
        b.orden(&pide(2, Compra, 80., 1.)).await.unwrap();
        if entero {
            let alta = condicional(99);
            let p = Peticion::privada(Metodo::Post, alta.ruta, alta.consulta).unwrap();
            assert_eq!(b.auxiliar("X", p).await.unwrap()["algoStatus"], "NEW");
            let reloj = Peticion::privada(
                Metodo::Post,
                "/fapi/v1/countdownCancelAll",
                // Después de que salte la parada: si vence antes, se la lleva
                "symbol=X&countdownTime=2500".into(),
            )
            .unwrap();
            b.auxiliar("X", reloj).await.unwrap();
        }
        tokio::time::advance(Duration::from_secs(4)).await;
        if !entero {
            let mut baja = pide(2, Compra, 80., 1.);
            baja.metodo = Metodo::Delete;
            b.orden(&baja).await.unwrap();
            b.orden(&pide(3, Venta, 0., 1.)).await.unwrap();
        }
        let e = b.al_dia_en(120_000);
        assert_eq!(e.posiciones[0].0, 0.);
        assert!(!e.ordenes[&2].viva);
        let m = &e.medidas;
        assert_eq!(m.retiradas, u64::from(entero));
        assert_eq!(m.disparadas, u64::from(entero));
        assert_eq!(m.cierres.len(), usize::from(entero));
        assert_eq!(m.enviadas, 3);
        assert_eq!(m.peso, if entero { 10 } else { 1 });
        assert!((e.saldo - 50. - if entero { -2.0792 } else { 3.9184 }).abs() < 1e-9);
        println!(
            "BALANCE {}",
            json!({"activo":b.paradas.is_some(),"ganancia":e.saldo-50.,"ordenes":m.enviadas,
            "peso_min":m.peso as f64/2.,"vetos":[0,0,0,0,0,0],"parada":m.disparadas,"cierres":m.cierres,"retiradas":m.retiradas})
        );
    }

    fn condicional(precio: u64) -> Peticion {
        let mut p = Peticion::publica(Dato::Hora);
        p.metodo = Metodo::Post;
        p.ruta = "/fapi/v1/algoOrder";
        let huella = sha256_hex(b"X");
        p.consulta = format!(
            "symbol=X&side=SELL&positionSide=LONG&algoType=CONDITIONAL&type=STOP_MARKET&\
             closePosition=true&workingType=MARK_PRICE&triggerPrice={precio}&clientAlgoId=tgpb1-{}-1",
            &huella[..12]
        );
        p
    }

    #[tokio::test(start_paused = true)]
    async fn pasada_y_sin_posicion() {
        let mut b = bolsa(&[LIBRO]);
        b.paradas = Some(Mutex::default());
        assert_eq!(
            b.auxiliar("X", condicional(100)).await.unwrap()["code"],
            -2021
        );
        assert_eq!(
            b.auxiliar("X", condicional(95)).await.unwrap()["algoStatus"],
            "NEW"
        );
        b.protege(&mut b.al_dia());
        assert_eq!(
            b.paradas().unwrap().lock().unwrap()[0]["algoStatus"],
            "EXPIRED"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn la_madrugada_no_se_adelanta() {
        let mut b = bolsa(&[LIBRO, (2000, 2, [80., 2., 82., 2.])]);
        b.paradas = Some(Mutex::default());
        {
            let mut e = b.al_dia_en(0);
            e.posiciones[0] = (1., 100.);
            let mut fotos = [100., 103., 100., 90., 110.].repeat(3600);
            fotos[7] = 98.;
            fotos[12] = 94.;
            e.libro = Some(fotos);
        }
        b.auxiliar("X", condicional(95)).await.unwrap();
        assert_eq!(b.al_dia_en(1999).posiciones[0].0, 1.);
        let e = b.al_dia_en(2000);
        assert_eq!(e.posiciones[0].0, 0.);
        assert_eq!(e.suma.cruzando, 100.);
        assert!((e.suma.comisiones - 100. * DE_BOLSA[1] / 1e4).abs() < 1e-10);
    }

    #[tokio::test(start_paused = true)]
    async fn la_parada_solo_cierra_al_cruzar_y_el_reloj_cancela_sin_llenar() {
        let mut b = bolsa(&[LIBRO]);
        let id = format!("tgpb1-{}-1", &sha256_hex(b"X")[..12]);
        b.paradas = Some(Mutex::new(vec![json!({
            "symbol":"X","clientAlgoId":id,"triggerPrice":"95","side":"SELL","positionSide":"LONG",
            "orderType":"STOP_MARKET","algoType":"CONDITIONAL","closePosition":true,
            "workingType":"MARK_PRICE","algoStatus":"NEW"
        })]));
        let mut e = b.al_dia_en(0);
        e.posiciones[0] = (1., 100.);
        e.ordenes.insert(
            1,
            Orden {
                moneda: 0,
                lado: Compra,
                cantidad: 1.,
                precio: Some(90.),
                llenado: 0.,
                viva: true,
                desde: 0,
                ajeno: 0,
            },
        );
        e.vivas.insert(1);
        e.medidas.relojes.insert(0, 2_000);
        b.protege(&mut e);
        assert!(e.ordenes[&1].viva);
        assert_eq!(e.posiciones[0].0, 1.);
        e.segundo = 1;
        e.marcas[0] = 95.;
        b.protege(&mut e);
        assert!(e.ordenes[&1].viva);
        assert_eq!(e.posiciones[0].0, 0.);
        e.segundo = 2;
        b.protege(&mut e);
        assert!(!e.ordenes[&1].viva);
        assert_eq!(e.ordenes[&1].llenado, 0.);
        assert_eq!(
            b.paradas.as_ref().unwrap().lock().unwrap()[0]["algoStatus"],
            "TRIGGERED"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn unitree_el_cuatro_de_enero_y_tras_reiniciar_en_plena_espera() {
        use strategy_core::bolsa_abierta::Nota;
        let cerro = 1_798_700_400_000;
        let lunes = 1_799_020_800_000;
        let mut b = bolsa(&[]);
        b.monedas[0] = "UNITREEUSDT".into();
        b.t0 = lunes + 50 * MINUTO_MS;
        b.minutos = (cerro + 5 * MINUTO_MS, vec![10., 99.]);
        let b = Arc::new(b);
        let v = json!({"UNITREEUSDT":{"propio":-0.2049,"antes":35,
            "sesiones":[[cerro,lunes+90*MINUTO_MS]]}});
        let a = Aperturas::lee(v.to_string().as_bytes()).unwrap();
        let s = "UNITREEUSDT";
        for _ in 0..2 {
            let mut m = abierta::Minutero::default();
            m.pide_cierres(&b, &a);
            tokio::time::sleep(Duration::from_secs(300)).await;
            m.completa(b.as_ref(), &[s], || true).await.unwrap();
            let p = Mapa::from([(s.into(), 10.4)]);
            m.apunta(b.ahora(), &p, &p);
            let mut nota = Nota::Puntos(0.);
            a.mira(s, b.ahora(), &mut nota, &m);
            assert!(matches!(nota, Nota::Sitio(x, _) if (x + 80.3632412510734).abs() < 1e-9));
        }
    }

    fn pide(id: u64, lado: Lado, precio: f64, cantidad: f64) -> Pedido {
        Pedido {
            metodo: Metodo::Post,
            simbolo: "X".into(),
            precio: Some(precio),
            vence: u64::MAX,
            id,
            consulta: if precio == 0.0 {
                String::new()
            } else {
                format!("price={precio}")
            },
            esperado: Some((lado, cantidad)),
            envio: 0,
            cambio: None,
        }
    }

    async fn hasta(b: &Grabada, ms: u64) {
        tokio::time::advance(Duration::from_millis(ms - b.ahora())).await;
    }

    pub(in crate::cartera_viva) async fn salto(
        t: u64,
        reglas: Value,
        precio: fn(usize, u64) -> f64,
        mut ajustes: cerrada::Ajustes,
        activa: bool,
    ) -> Traza {
        let n = 20;
        let p = precio(3, t);

        let mut b = bolsa(&[
            (2000, 3, [p; 4]),
            (4000, 3, [p; 4]),
            (5300, 3, [p * 1.01; 4]),
        ]);
        b.reglas = reglas;
        b.t0 = t;
        b.tarda = Duration::from_millis(500);
        b.propias = n;
        b.de = (0..n).collect();
        b.monedas = (0..n).map(|i| format!("C{i:02}USDT")).collect();
        b.horas = strategy_core::bolsa_cerrada::HORAS;
        b.ini = t / HORA_MS - b.horas as u64;
        b.velas.clear();
        b.minutos.0 = t - 2 * MS_POR_DIA_UTC;
        let e = b.estado.get_mut().unwrap();
        e.segundo = t / 1000;
        e.hora = t / HORA_MS;
        e.saldo = 1e5;
        e.pb.resize(n, DE_BOLSA);
        e.posiciones.resize(n, (0., 0.));
        e.marcas = (0..n).map(|i| precio(i, t)).collect();
        let c = e.cola.as_mut().unwrap();
        c.traza = Some(Traza::default());
        c.datos[4] = n as u8;
        for f in c.datos[Cola::INICIO..].as_chunks_mut::<40>().0 {
            f[4] = 3;
        }
        c.turnos.resize_with(n, Vec::new);
        c.puntas.clear();
        let mut foto = vec![];
        let mut indices = vec![];
        for (i, &x) in e.marcas.iter().enumerate() {
            let (compra, venta) = (x * 0.9999, x * 1.0001);
            c.puntas.push(Some([compra, 5., venta, 5.]));
            foto.extend([compra as f32, venta as f32, x as f32, 0., 0.]);
            indices.push(x as f32);
            for h in b.ini..t / HORA_MS {
                let cierre = precio(i, (h + 1) * HORA_MS);
                b.velas.extend([cierre, 0., 0., 1e6, 0., 0., 0., 0.]);
            }
            for k in (0..2880).rev() {
                let cierre = precio(i, t - k * MINUTO_MS);
                b.minutos.1.extend([cierre as f32; 2]);
            }
        }
        let mut xs = indices.repeat(3600);
        for x in xs[6 * n..].chunks_exact_mut(n) {
            x[3] *= 1.01;
        }
        e.indice = Some(xs);
        e.libro = Some(foto);
        ajustes.veces = 14.;
        ajustes.en_uno = Some(1.12);
        ajustes.dolares = Some(100.);
        let semana = ajustes.semana.clone();
        let dir = std::env::temp_dir().join(format!("simula_salto_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let config = Configuracion {
            activa: true,
            bolsa: true,
            cada_precio: activa,
            semana: semana.as_ref(),
            en_uno: ajustes.en_uno,
            estado: &dir.join("estado.json"),
            alto: &dir.join("ALTO"),
            hasta: Some(t + 65_000),
            referencia: Some((dia_utc(t), 1e5)),
            tamano: ajustes.veces,
            ..Default::default()
        };
        let r = Registro::leer(config.estado, "prueba".into()).unwrap();
        b.activa(config.por_precio().is_some());
        let b = Arc::new(b);
        let lazo = vigilar(b.clone(), Receta::Bolsa(ajustes), r, config);
        b.reproduce(lazo).await.unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        let mut e = b.al_dia();
        e.cola.as_mut().unwrap().traza.take().unwrap()
    }
    fn dos(activa: bool) -> Grabada {
        let mut b = bolsa(&[LIBRO, venta(300, 99., 2.), (301, 2, [98., 1., 101., 2.])]);
        b.monedas.push("Y".into());
        b.propias = 2;
        b.de.push(1);
        let e = b.estado.get_mut().unwrap();
        e.libro = Some([100., 103., 100., 0., 0.].repeat(2));
        e.pb.push(DE_BOLSA);
        e.marcas.push(100.);
        e.posiciones.push((0., 0.));
        e.indice = Some([100., 200.].repeat(3600));
        e.indice.as_mut().unwrap()[2] = 101.;
        let c = e.cola.as_mut().unwrap();
        c.datos[4] = 2;
        c.puntas.push(None);
        c.turnos.push(vec![]);
        b.activa(activa);
        b
    }

    // Al mover vuelve al final de la cola. Contar por id pierde una de las seis vidas.
    #[tokio::test(start_paused = true)]
    async fn seis_vidas() {
        use strategy_core::bolsa_abierta::Nota::{Puntos, Sitio};
        let mut b = dos(false);
        b.tarda = Duration::from_millis(5);
        let (mut v, ..) = cerrada::pruebas::escenario(0.35);
        v.nombres = b.monedas.clone();
        v.notas = Some(Mutex::new(vec![Puntos(8.), Sitio(-9., -2.)]));
        let mut objetivo = Objetivo {
            vivo: Some(v),
            ..Objetivo::default()
        };
        let mut y = b.reglas["symbols"][0].clone();
        y["symbol"] = json!("Y");
        b.reglas["symbols"].as_array_mut().unwrap().push(y);
        let mas = bolsa(&[
            venta(400, 99., 1.),
            (60300, 2, [101., 2., 104., 4.]),
            (300350, 2, [104., 2., 107., 4.]),
            (900400, 2, [106., 2., 109., 4.]),
        ]);
        {
            let e = b.estado.get_mut().unwrap();
            e.medidas.diario = Some(Box::default());
            let c = e.cola.as_mut().unwrap();
            c.puntas[1] = Some([200., 5., 203., 4.]);
            let mas = mas.estado.into_inner().unwrap().cola.unwrap();
            c.datos.extend_from_slice(&mas.datos[Cola::INICIO..]);
        }
        let mut cambia = pide(3, Venta, 202., 3.);
        cambia.metodo = Metodo::Put;
        let mut quita = pide(3, Venta, 202., 3.);
        quita.metodo = Metodo::Delete;
        let mut cierra = pide(4, Venta, 0., 3.);
        cierra.consulta = "side=SELL&positionSide=LONG".into();
        for (t, mut p) in [
            (0, pide(1, Compra, 101., 1.)),
            (50, pide(2, Compra, 100., 2.)),
            (100, pide(3, Venta, 203., 3.)),
            (150, cambia),
            (200, quita),
            (500, cierra),
            (550, pide(5, Compra, 97., 1.)),
        ] {
            hasta(&b, t).await;
            if p.id == 3 {
                p.simbolo = "Y".into();
            }
            drop(b.al_dia());
            objetivo.vivo.as_mut().unwrap().mirado = t;
            b.mide(t == 50, t == 50, Some(&objetivo), std::slice::from_ref(&p));
            // Ya se pidió. Despertamos diez ms después sin depender del redondeo del temporizador.
            let (r, _) = tokio::join!(biased; b.orden(&p), hasta(&b, t + 10));
            r.unwrap();
        }
        hasta(&b, 3_599_999).await;
        let mut salida = Vec::new();
        b.al_dia().escribe_ordenes(&mut salida);
        assert_eq!(String::from_utf8(salida).unwrap().lines().skip(1).collect::<Vec<_>>(), [
            "0,101.5,8,NaN,reloj,10,1,X,Compra,abre,limite,101,2,0,6,101.5,0.5,0,3.6,1,1,300:1:101,llena,300,101.5,102.5,102.5,105.5,101,2",
            "50,101.5,8,NaN,aviso,60,2,X,Compra,abre,limite,100,0,10000,6,101.5,0.5,0,3.6,2,2,300:1:100|400:1:100,llena,400,99.5,102.5,105.5,107.5,101,2",
            "100,201.5,-9,-2,reloj,110,3,Y,Venta,abre,limite,203,0,812,6,201.5,0.5,0,3.6,3,0,,movida,160,201.5,201.5,201.5,201.5,200,5",
            "150,201.5,-9,-2,reloj,160,3,Y,Venta,abre,limite,202,2,0,6,201.5,0.5,0,3.6,3,0,,quitada,210,201.5,201.5,201.5,201.5,200,5",
            "500,99.5,8,NaN,reloj,510,4,X,Venta,cierra,mercado,98,6,0,6,99.5,0.5,0,3.6,3,3,510:1:98|510:1:97.5|510:1:97,cruzada,510,99.5,102.5,105.5,107.5,101,2",
            "550,99.5,8,NaN,reloj,560,5,X,Compra,abre,limite,97,-2,NaN,6,99.5,0.5,0,3.6,1,0,,viva,3599999,107.5,NaN,NaN,NaN,104,4",
        ]);
    }

    // Falla al quitar la inyección de markPriceUpdate del índice por segundo.
    #[tokio::test(start_paused = true)]
    async fn recibe_las_tres_clases() {
        let b = dos(true);
        b.reproduce(async {
            let (m, mut rx) = b.canal().unwrap().sigue_precios(None).unwrap();
            assert_eq!(m.precios.len(), 2);
            assert_eq!(rx.recv().await.unwrap().2, 99.);
            assert_eq!(rx.recv().await.unwrap().4, (98., 101.));
            assert_eq!(rx.recv().await.unwrap().3, 101.);
            let (_, s, _, i, _) = rx.recv().await.unwrap();
            assert_eq!((s.as_str(), i), ("Y", 200.));
        })
        .await;
    }
    // El marcador de clase 3 entrega los dos índices juntos, nunca al abrir el segundo.
    #[tokio::test(start_paused = true)]
    async fn los_indices_esperan_su_milisegundo_y_no_son_tratos() {
        let mut b = dos(true);
        let cola = b.estado.get_mut().unwrap().cola.as_mut().unwrap();
        cola.datos.extend(720u32.to_le_bytes());
        cola.datos.extend([0, 0, 3, 0]);
        cola.datos.extend([0; 32]);
        b.reproduce(async {
            let c = b.canal().unwrap();
            let (_, mut rx) = c.sigue_precios(None).unwrap();
            assert_eq!(rx.recv().await.unwrap().2, 99.);
            assert_eq!(rx.recv().await.unwrap().4, (98., 101.));
            hasta(&b, 829).await;
            assert_eq!(c.mirada().unwrap().indices["X"], 100.);
            assert!(rx.is_empty());
            let a = rx.recv().await.unwrap();
            let otro = rx.recv().await.unwrap();
            assert_eq!((a.3, otro.3), (101., 200.));
            assert_eq!(a.0, otro.0);
            assert!((830..=831).contains(&b.ahora()));
            assert_eq!(b.al_dia().mejor(0, &b), Some((98., 101.)));
        })
        .await;
    }

    // Se oye un trato a 99 con la marca en 100: la cuenta de Binance sigue a la marca.
    #[tokio::test(start_paused = true)]
    async fn la_cuenta_va_con_la_marca_aunque_se_oigan_los_tratos() {
        for (hay, gana) in [(true, 0.0), (false, -2.0)] {
            let mut b = dos(true);
            let e = b.estado.get_mut().unwrap();
            e.marca = hay.then(|| Marca::nueva(2));
            e.posiciones[0] = (2.0, 100.0);
            let saldo = e.saldo;
            b.reproduce(async {
                let (_, mut rx) = b.canal().unwrap().sigue_precios(None).unwrap();
                assert_eq!(rx.recv().await.unwrap().2, 99.);
                hasta(&b, 500).await;
                let c = b.cuenta(false).await.unwrap();
                assert_eq!(c.patrimonio - saldo, gana);
            })
            .await;
        }
    }

    // Sin leer la primera foto de la hora siguiente, el último aviso llega 280 ms tarde.
    #[tokio::test(start_paused = true)]
    async fn ultimo_indice_llega_antes_del_cambio_de_hora() {
        let mut b = dos(true);
        b.t0 = HORA_MS - 1000;
        let e = b.estado.get_mut().unwrap();
        e.segundo = 3599;
        e.ms = b.t0;
        let cola = e.cola.as_mut().unwrap();
        cola.datos.extend(3_599_720u32.to_le_bytes());
        cola.datos.extend([0, 0, 3, 0]);
        cola.datos.extend([0; 32]);
        b.reproduce_con(
            async {
                let (m, mut rx) = b.canal().unwrap().sigue_precios(None).unwrap();
                assert_eq!(m.indices["X"], 100.);
                let a = rx.recv().await.unwrap();
                let otro = rx.recv().await.unwrap();
                assert_eq!((a.3, otro.3), (102., 202.));
                assert!((3_599_830..=3_599_831).contains(&b.ahora()));
            },
            |hora| {
                assert_eq!(hora, 1);
                Some(vec![102., 202.])
            },
        )
        .await;
    }

    // Falla al quitar la espera al(ms + oye - self.t0).
    #[tokio::test(start_paused = true)]
    async fn oye_despues() {
        let b = dos(true);
        b.reproduce(async {
            let (_, mut rx) = b.canal().unwrap().sigue_precios(None).unwrap();
            tokio::time::sleep(Duration::from_millis(280)).await;
            assert_eq!(b.al_dia().mejor(0, &b), Some((98., 101.)));
            let libro = b.datos(Dato::Libros).await.unwrap();
            assert_eq!(libro[0]["bidPrice"].as_f64(), Some(100.));
            assert!(rx.is_empty());
            rx.recv().await.unwrap();
            assert!((410..=411).contains(&b.ahora()));
        })
        .await;
    }
    // Falla al quitar c.foto(None) al detectar el corte.
    #[tokio::test(start_paused = true)]
    async fn corte_y_foto_parcial() {
        let mut b = dos(true);
        let e = b.estado.get_mut().unwrap();
        e.cola.as_mut().unwrap().datos[9] = 0;
        e.indice.as_mut().unwrap()[5] = f32::NAN;
        b.reproduce(async {
            let c = b.canal().unwrap();
            let (_, rx) = c.sigue_precios(None).unwrap();
            tokio::time::sleep(Duration::from_millis(2100)).await;
            assert!(rx.is_closed() && c.mirada().is_none());
            tokio::time::sleep(Duration::from_millis(1000)).await;
            assert!(c.sigue_precios(None).is_some());
        })
        .await;
    }
    // Falla al quitar «activa &&» de Grabada::activa.
    #[tokio::test(start_paused = true)]
    async fn sin_opcion() {
        let b = dos(false);
        assert!(b.canal().is_none());
        let p = pide(1, Compra, 100., 1.);
        b.reproduce(b.orden(&p)).await.unwrap();
        assert!((10..=11).contains(&b.ahora()));
        hasta(&b, 300).await;
        assert_eq!(b.al_dia().ordenes[&1].llenado, 1.);
        hasta(&b, 900_300).await;
        assert_eq!(b.al_dia().medidas.cambio[0], [(-5000., 100.); 3]);
    }

    #[tokio::test(start_paused = true)]
    async fn manda_el_libro_al_llegar_y_solo_cuentan_tratos_posteriores() {
        let b = bolsa(&[
            LIBRO,
            (8, 2, [99.0, 500.0, 103.0, 4.0]),
            venta(10, 98.0, 9.0),
            (15, 2, [100.0, 90.0, 103.0, 4.0]),
            (16, 0, [100.0, 9.0, 0.0, 0.0]),
            venta(20, 100.0, 0.39),
        ]);
        b.orden(&pide(1, Compra, 100.0, 2.0)).await.unwrap();
        hasta(&b, 19).await;
        assert!(b.al_dia().tratos.is_empty());
        hasta(&b, 20).await;
        assert_eq!(b.al_dia().posiciones[0], (0.3, 100.0));
        assert_eq!(b.al_dia().tratos.len(), 1);
    }

    /// El caso que debe fallar: volver de un hueco con el libro de antes, aunque el nuevo llegara en su último segundo.
    #[tokio::test(start_paused = true)]
    async fn el_libro_que_llega_en_un_hueco_es_el_que_hay_al_volver() {
        for clase in [2, 6] {
            let mut b = bolsa(&[
                LIBRO,
                (1_400, 1, [90.0, 9.0, 0.0, 0.0]),
                (1_500, clase, [90.0, 5.0, 91.0, 7.0]),
            ]);
            let cola = b.estado.get_mut().unwrap().cola.as_mut().unwrap();
            cola.datos[9] = 0;
            b.orden(&pide(1, Compra, 100.0, 2.0)).await.unwrap();
            hasta(&b, 1_600).await;
            assert_eq!(b.al_dia().mejor(0, &b), None, "en el hueco no hay libro");
            hasta(&b, 2_100).await;
            let e = b.al_dia();
            assert_eq!(e.mejor(0, &b), Some((90.0, 91.0)));
            assert_eq!(e.ordenes[&1].llenado, 0.0);
        }
    }

    /// El caso que debe fallar: que al cambiar de hora se vuelva a comprar lo que ya se había comprado.
    #[tokio::test(start_paused = true)]
    async fn lo_que_se_repite_al_empezar_la_hora_no_llena_otra_vez() {
        use std::io::Write;
        let mut b = bolsa(&[LIBRO, (50, 2, [98.0, 9.0, 99.0, 2.0])]);
        b.carpeta = std::env::temp_dir().join(format!("tg_hora_{}", std::process::id()));
        for d in ["cola", "libro"] {
            std::fs::create_dir_all(b.carpeta.join(d)).unwrap();
        }
        let siguiente = bolsa(&[
            (0, 2, [98.0, 9.0, 99.0, 2.0]),
            (500, 2, [98.0, 9.0, 99.0, 3.0]),
        ]);
        let datos = siguiente.estado.into_inner().unwrap().cola.unwrap().datos;
        let f = std::fs::File::create(b.carpeta.join("cola/1.zip")).unwrap();
        let mut z = zip::ZipWriter::new(f);
        z.start_file("cola.bin", zip::write::FileOptions::default())
            .unwrap();
        z.write_all(&datos).unwrap();
        z.finish().unwrap();
        std::fs::write(b.carpeta.join("libro/1.bin"), vec![0; 3600 * 20]).unwrap();
        b.velas = vec![0.0; 16];
        b.horas = 2;
        b.orden(&pide(1, Compra, 100.0, 5.0)).await.unwrap();
        hasta(&b, 60).await;
        assert_eq!(b.al_dia().ordenes[&1].llenado, 2.0);
        hasta(&b, HORA_MS + 400).await;
        let lleno = b.al_dia().ordenes[&1].llenado;
        hasta(&b, HORA_MS + 600).await;
        let luego = b.al_dia().ordenes[&1].llenado;
        std::fs::remove_dir_all(&b.carpeta).unwrap();
        assert_eq!((lleno, luego), (2.0, 3.0));
    }

    #[tokio::test(start_paused = true)]
    async fn lejos_solo_llena_lo_que_pasa_de_largo() {
        let b = bolsa(&[LIBRO, venta(20, 99.0, 80.0), venta(30, 98.0, 1.5)]);
        b.orden(&pide(1, Compra, 99.0, 9.0)).await.unwrap();
        hasta(&b, 30).await;
        assert_eq!(b.al_dia().posiciones[0], (1.5, 99.0));
    }

    #[tokio::test(start_paused = true)]
    async fn cien_delante_dos_de_sesenta() {
        let b = bolsa(&[LIBRO, venta(20, 100.0, 60.0), venta(1020, 100.0, 60.0)]);
        b.orden(&pide(1, Compra, 100.0, 50.0)).await.unwrap();
        hasta(&b, 20).await;
        assert_eq!(b.al_dia().ordenes[&1].llenado, 0.0);
        hasta(&b, 1020).await;
        let e = b.al_dia();
        assert_eq!(e.ordenes[&1].llenado, 20.0);
        assert!(e.ordenes[&1].viva);
        assert_eq!(e.tratos.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn cualquier_cambio_va_al_final() {
        let b = bolsa(&[
            LIBRO,
            venta(20, 100.0, 90.0),
            venta(50, 100.0, 11.0),
            venta(80, 100.0, 10.0),
            (90, 2, [101.0, 5.0, 103.0, 4.0]),
            venta(120, 101.0, 6.0),
        ]);
        b.orden(&pide(1, Compra, 100.0, 50.0)).await.unwrap();
        let mut p = pide(1, Compra, 100.0, 40.0);
        p.metodo = Metodo::Put;
        hasta(&b, 20).await;
        b.orden(&p).await.unwrap();
        hasta(&b, 50).await;
        assert_eq!(b.al_dia().ordenes[&1].llenado, 0.0);
        p.esperado = Some((Compra, 60.0));
        b.orden(&p).await.unwrap();
        hasta(&b, 90).await;
        assert_eq!(b.al_dia().ordenes[&1].llenado, 0.0);
        p.consulta = "price=101".into();
        b.orden(&p).await.unwrap();
        hasta(&b, 120).await;
        assert_eq!(b.al_dia().ordenes[&1].llenado, 1.0);
    }

    /// Sin «toca», quien baja a vender hasta nuestra compra no nos llena; con el filtro de antes, nos llenaba quien compraba.
    #[tokio::test(start_paused = true)]
    async fn quien_viene_a_esperar_a_nuestro_precio_se_cruza_con_la_nuestra() {
        let b = bolsa(&[
            LIBRO,
            (30, 0, [99.5, 5.0, 0.0, 0.0]),
            (50, 2, [100.0, 9.0, 101.0, 2.0]),
            (60, 0, [101.0, 2.0, 0.0, 0.0]),
            (70, 2, [100.0, 9.0, 101.0, 1.0]),
            (80, 2, [100.0, 9.0, 101.0, 1.5]),
            (90, 2, [100.0, 9.0, 102.0, 7.0]),
            (95, 2, [100.0, 9.0, 100.5, 7.0]),
        ]);
        b.orden(&pide(1, Compra, 101.0, 5.0)).await.unwrap();
        for (ms, lleno) in [
            (30, 0.0),
            (50, 2.0),
            (70, 2.0),
            (80, 2.5),
            (90, 2.5),
            (95, 5.0),
        ] {
            hasta(&b, ms).await;
            assert_eq!(b.al_dia().ordenes[&1].llenado, lleno, "{ms}");
        }
        assert_eq!(b.al_dia().posiciones[0], (5.0, 101.0));
    }

    // Quitar «queda -= o.gasta_ajeno(queda)» llena la nuestra con la primera venta.
    #[tokio::test(start_paused = true)]
    async fn quien_se_pone_delante_se_lleva_lo_primero() {
        for (precio, parte, llenos) in [
            (101.0, 1.0, [0.0, 2.0]),
            (101.0, 0.0, [3.0, 5.0]),
            (100.0, 1.0, [0.0, 0.0]),
        ] {
            let mut b = bolsa(&[LIBRO, venta(50, 100.0, 3.0), venta(80, 100.0, 3.0)]);
            b.reaccion = Some((parte, 404.0)); // cuatro unidades a 101
            b.orden(&pide(1, Compra, precio, 5.0)).await.unwrap();
            for (ms, lleno) in [50, 80].into_iter().zip(llenos) {
                hasta(&b, ms).await;
                assert_eq!(b.al_dia().ordenes[&1].llenado, lleno, "{precio} {parte}");
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn mejor_precio_primero_y_un_solo_volumen() {
        let b = bolsa(&[LIBRO, venta(50, 99.0, 3.0)]);
        b.orden(&pide(1, Compra, 101.0, 3.0)).await.unwrap();
        b.orden(&pide(2, Compra, 102.0, 2.0)).await.unwrap();
        hasta(&b, 50).await;
        let e = b.al_dia();
        assert_eq!((e.ordenes[&1].llenado, e.ordenes[&2].llenado), (1.0, 2.0));
        assert_eq!(e.posiciones[0].0, 3.0);
    }

    #[tokio::test(start_paused = true)]
    async fn misma_venta_una_sola_cola_y_orden_de_llegada() {
        let b = bolsa(&[LIBRO, (50, 0, [103.0, 7.0, 0.0, 0.0])]);
        b.orden(&pide(9, Venta, 103.0, 2.0)).await.unwrap();
        b.orden(&pide(2, Venta, 103.0, 4.0)).await.unwrap();
        hasta(&b, 50).await;
        let e = b.al_dia();
        assert_eq!((e.ordenes[&9].llenado, e.ordenes[&2].llenado), (2.0, 1.0));
        assert_eq!(e.posiciones[0].0, -3.0);
    }

    #[tokio::test(start_paused = true)]
    async fn cruzar_paga_cada_nivel_y_su_comision() {
        let b = bolsa(&[LIBRO]);
        b.orden(&pide(1, Compra, 0.0, 9.0)).await.unwrap();
        let e = b.al_dia();
        let importe = 4.0 * 103.0 + 4.0 * 103.5 + 104.0;
        assert_eq!(e.posiciones[0], (9.0, importe / 9.0));
        assert_eq!(e.suma.cruzando, importe);
        assert_eq!(e.tratos.len(), 3);
        assert!((e.saldo - (50.0 - importe * 3.6 / 1e4)).abs() < 1e-10);
    }

    /// El libro tiene cuatro a 103, y luego otros cuatro a 104. El caso que debe fallar: que la que coge lo que hay se lleve más
    /// de lo que se ve, lo mismo dos veces o a otro precio, o que lo que no cogió se quede esperando.
    #[tokio::test(start_paused = true)]
    async fn la_que_coge_lo_que_hay_no_espera_ni_se_lleva_lo_mismo_dos_veces() {
        let sube = (100, 2, [100.0, 100.0, 104.0, 4.0]);
        let b = bolsa(&[LIBRO, sube, (200, 2, [100.0, 150.0, 103.0, 4.0])]);
        let coge = |id, lado, precio, cantidad| {
            let mut p = pide(id, lado, precio, cantidad);
            p.consulta.push_str("&timeInForce=IOC");
            p
        };
        let parte = |llenado| Respuesta::Parte {
            llenado,
            sigue: false,
        };
        for (p, llenado) in [
            (coge(1, Compra, 103.0, 3.0), 3.0),
            (coge(2, Compra, 103.0, 3.0), 1.0),
            (coge(3, Compra, 103.0, 3.0), 0.0),
            // Quien pide un precio que ya no hay no coge nada
            (coge(4, Compra, 102.9, 3.0), 0.0),
            (coge(5, Venta, 100.0, 2.0), 2.0),
        ] {
            assert_eq!(b.orden(&p).await.unwrap(), parte(llenado), "{p:?}");
        }
        // El de vender se fue y ha vuelto, así que está entero. El de comprar sigue siendo el mismo, aunque ahora haya más
        hasta(&b, 200).await;
        for (p, llenado) in [
            (coge(6, Compra, 103.0, 5.0), 4.0),
            (coge(7, Venta, 100.0, 200.0), 148.0),
        ] {
            assert_eq!(b.orden(&p).await.unwrap(), parte(llenado), "{p:?}");
        }
        {
            let e = b.al_dia();
            assert!(e.vivas.is_empty() && e.ordenes.values().all(|o| !o.viva));
            assert_eq!(e.posiciones[0].0, 4.0 - 2.0 + 4.0 - 148.0);
            let importe = 8.0 * 103.0 + 150.0 * 100.0;
            assert_eq!((e.suma.cruzando, e.suma.esperando), (importe, 0.0));
        }
        // De los días sin cantidades en el libro se supone que hay para todo, pero sólo al precio que hay
        let mut b = bolsa(&[]);
        b.columnas = 3;
        let e = b.estado.get_mut().unwrap();
        (e.cola, e.libro) = (None, Some(vec![100.0, 103.0, 100.0]));
        for (p, llenado) in [
            (coge(1, Compra, 102.9, 3.0), 0.0),
            (coge(2, Compra, 103.0, 3.0), 3.0),
        ] {
            assert_eq!(b.orden(&p).await.unwrap(), parte(llenado), "{p:?}");
        }
        assert_eq!(b.al_dia().posiciones[0], (3.0, 103.0));
    }

    #[tokio::test(start_paused = true)]
    async fn corte_no_ejecuta_ni_gasta_cola_ni_admite_mercado() {
        let b = bolsa(&[
            LIBRO,
            venta(1200, 100.0, 180.0),
            (2000, 2, LIBRO.2),
            venta(2001, 100.0, 90.0),
            venta(2002, 100.0, 11.0),
        ]);
        b.estado.lock().unwrap().cola.as_mut().unwrap().datos[8 + 1] = 0;
        b.orden(&pide(1, Compra, 100.0, 10.0)).await.unwrap();
        hasta(&b, 1200).await;
        assert!(b.orden(&pide(2, Compra, 0.0, 1.0)).await.is_err());
        hasta(&b, 2001).await;
        assert!(b.al_dia().tratos.is_empty());
        hasta(&b, 2002).await;
        assert_eq!(b.al_dia().ordenes[&1].llenado, 1.0);
    }

    #[tokio::test(start_paused = true)]
    async fn cancelar_ve_el_parcial_anterior_y_descarta_el_posterior() {
        let b = bolsa(&[LIBRO, venta(15, 100.0, 101.0), venta(30, 100.0, 5.0)]);
        b.orden(&pide(1, Compra, 100.0, 10.0)).await.unwrap();
        let r = b.orden(&Pedido::seguimiento("X", 1, true)).await.unwrap();
        assert_eq!(
            r,
            Respuesta::Parte {
                llenado: 1.0,
                sigue: false
            }
        );
        hasta(&b, 40).await;
        assert_eq!(b.tratos("X", 15, 15).await.unwrap()[0]["qty"], 1.0);
        assert_eq!(b.al_dia().posiciones[0].0, 1.0);
    }

    #[tokio::test(start_paused = true)]
    async fn venta_a_mercado_baja_por_la_compra() {
        let b = bolsa(&[(0, 2, [100.0, 2.0, 103.0, 4.0])]);
        b.orden(&pide(1, Venta, 0.0, 5.0)).await.unwrap();
        let e = b.al_dia();
        assert_eq!(e.suma.cruzando, 2.0 * 100.0 + 2.0 * 99.5 + 99.0);
        assert_eq!(e.posiciones[0].0, -5.0);
    }

    #[tokio::test(start_paused = true)]
    async fn sin_cola_tres_cinco_siete_y_parte() {
        // De las 2,125 que se vendieron en ese segundo, por debajo de 100 sólo 0,6. Las de antes, las de otro y las compras no
        // cuentan
        let tratos = [
            [1.0, 0.0, 99.0, -9.0],
            [2.0, 0.0, 99.0, -0.4],
            [2.0, 0.0, 99.5, -0.2],
            [2.0, 0.0, 99.5, 9.0],
            [2.0, 0.0, 100.0, -1.525],
            [2.0, 1.0, 99.0, -9.0],
            [3.0, 0.0, 99.0, -9.0],
        ];
        for (n, parte, tratos, vale, llenado) in [
            (3, None, None, 1.0, 4.0),
            (5, None, None, 1.0, 4.0),
            (7, None, None, 1.0, 4.0),
            (7, Some(0.5), None, 1.0, 1.0),
            (7, Some(0.5), Some(tratos), 1.0, 0.3),
            // Si todo pasa a valer la mitad, a mitad de precio se llena lo mismo
            (7, Some(0.5), None, 0.5, 1.0),
            (7, Some(0.5), Some(tratos), 0.5, 0.3),
        ] {
            let mut b = bolsa(&[]);
            b.columnas = n;
            b.parte = parte;
            if parte.is_none() {
                b.reglas = json!({"symbols":[{"symbol":"X","filters":[]}]});
            }
            {
                let e = b.estado.get_mut().unwrap();
                e.cola = None;
                e.pasan = tratos.map(|t| t.as_flattened().to_vec());
                e.libro = Some([100.0, 103.0, 100.0, 99.0, 104.0, 2.125, 0.0][..n].to_vec());
                e.golpea(0, vale, 1, n);
            }
            let precio = 100.0 * f64::from(vale);
            b.orden(&pide(1, Compra, precio, 4.0)).await.unwrap();
            b.estado.lock().unwrap().libro.as_mut().unwrap()[1] = precio as f32;
            hasta(&b, 2000).await;
            let e = b.al_dia();
            assert_eq!(e.ordenes[&1].llenado, llenado);
            assert_eq!(e.tratos[0].0, if n == 3 { 1000 } else { 2000 });
        }
    }
}

#[cfg(test)]
mod pruebas_movimiento {
    use super::*;

    /// Hay 0,35 compradas. Se opera a 100, entre el precio antiguo (99) y el nuevo (100,25).
    fn con_parcial() -> Grabada {
        let orden = Orden {
            moneda: 0,
            lado: Lado::Compra,
            cantidad: 0.75,
            precio: Some(99.0),
            llenado: 0.35,
            viva: true,
            desde: 0,
            ajeno: 0,
        };
        Grabada {
            canal: None,
            carpeta: PathBuf::new(),
            monedas: vec!["BTCUSDT".into()],
            propias: 1,
            de: vec![0],
            parejas: vec![],
            columnas: 5,
            parte: None,
            tarda: Duration::from_millis(1),
            golpe: None,
            reglas: Value::Null,
            ini: 0,
            horas: 1,
            velas: vec![],
            minutos: (0, vec![]),
            t0: 10_000,
            ideal: false,
            bolsa: false,
            reaccion: None,
            averias: None,
            origen: Instant::now(),
            estado: Mutex::new(Estado {
                medidas: Medidas::default(),
                pb: vec![EN_USDT],
                saldo: 1000.0,
                posiciones: vec![(0.35, 99.0)],
                marcas: vec![100.0],
                marca: None,
                ordenes: BTreeMap::from([(7, orden)]),
                vivas: BTreeSet::from([7]),
                segundo: 10,
                ms: 10_000,
                cola: None,
                hora: 0,
                libro: Some(vec![100.0, 101.0, 100.0, 100.0, 101.0]),
                indice: None,
                pasan: None,
                suma: Suma::default(),
                cogido: BTreeMap::new(),
                tratos: vec![],
            }),
            #[cfg(test)]
            compartido: Arc::default(),
            #[cfg(test)]
            tablas: None,
            paradas: None,
            plazas: Mutex::default(),
        }
    }

    fn mover(cantidad: f64, precio: f64) -> Pedido {
        let f = Filtro::new(0.01, 0.001, 5.0);
        let reglas = Reglas {
            limite: f,
            mercado: f,
            banda: (0.0, f64::INFINITY),
            alta: 0,
            entrega: u64::MAX,
            en_usdc: false,
        };
        let m = Mandato::Mover {
            moneda: 0,
            id: 7,
            lado: Lado::Compra,
            cantidad,
            precio,
            solo_reduce: false,
        };
        Pedido::de_mesa("BTCUSDT", m, Some(reglas)).unwrap()
    }

    /// El caso que debe fallar: un trato suelto a 90, con el libro y la acción en 100, que cerraría una parada puesta en 95.
    #[tokio::test(start_paused = true)]
    async fn un_trato_suelto_no_mueve_la_marca() {
        for (indice, hay, marca) in [
            (100.0, true, 100.0),
            (f32::NAN, true, 90.0),
            (100.0, false, 90.0),
        ] {
            let b = con_parcial();
            {
                let mut e = b.estado.lock().unwrap();
                e.marca = hay.then(|| Marca::nueva(1));
                e.libro = Some(vec![99.0, 101.0, 90.0, 90.0, 101.0]);
                e.indice = Some(vec![indice]);
            }
            assert_eq!(b.al_dia_en(11_000).marcas, [marca]);
            let precios = b.datos(Dato::Precios).await.unwrap();
            assert_eq!(precios[0]["price"], 90.0);
        }
        // Si el libro se va con el trato, la marca lo sigue poco a poco; si va también la acción, en el acto
        let mut m = Marca::nueva(1);
        assert_eq!(m.una(0, [99.0, 101.0, 100.0], 100.0), 100.0);
        let poco = m.una(0, [89.0, 91.0, 90.0], 100.0);
        assert!((99.0..100.0).contains(&poco), "{poco}");
        for _ in 0..200 {
            m.una(0, [89.0, 91.0, 90.0], 100.0);
        }
        assert!((m.una(0, [89.0, 91.0, 90.0], 100.0) - 90.0).abs() < 0.01);
        assert_eq!(Marca::nueva(1).una(0, [89.0, 91.0, 90.0], 90.0), 90.0);
        // Un segundo sin un lado del libro no cuenta: un trato suelto sigue sin mover la marca
        for libro in [
            [0.0, 101.0, 100.0],
            [99.0, 0.0, 100.0],
            [f64::NAN, 101.0, 100.0],
        ] {
            let mut m = Marca::nueva(1);
            assert_eq!(m.una(0, libro, 100.0), 100.0);
            assert_eq!(m.una(0, [99.0, 101.0, 100.0], 100.0), 100.0);
            m.una(0, libro, 100.0);
            assert_eq!(m.una(0, [99.0, 101.0, 90.0], 100.0), 100.0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn la_movida_pierde_el_turno_y_solo_se_ejecuta_el_resto() {
        let b = con_parcial();
        b.orden(&mover(0.65, 100.25)).await.unwrap();
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(b.abiertas().await.unwrap().len(), 1, "perdió su turno");
        tokio::time::advance(Duration::from_secs(1)).await;
        assert!(b.abiertas().await.unwrap().is_empty());
        let e = b.estado.lock().unwrap();
        assert_eq!(e.ordenes.len(), 1);
        assert_eq!(e.ordenes[&7].llenado, 0.65);
        assert_eq!(e.posiciones[0].0, 0.65);
        assert!((e.suma.esperando - 0.30 * 100.25).abs() < 1e-9);
        assert!((e.tratos[0].2["qty"].as_f64().unwrap() - 0.30).abs() < 1e-9);
    }

    #[tokio::test(start_paused = true)]
    async fn al_mover_cruzar_o_no_dejar_resto_cancela_pero_repetir_no() {
        for (total, precio, viva) in [
            (0.65, 101.0, false),
            (0.35, 100.25, false),
            (0.30, 100.25, false),
            (0.75, 99.0, true),
        ] {
            let b = con_parcial();
            let _ = b.orden(&mover(total, precio)).await;
            let e = b.estado.lock().unwrap();
            let o = &e.ordenes[&7];
            assert_eq!((o.viva, o.llenado, o.desde), (viva, 0.35, 0));
            assert_eq!(e.posiciones[0].0, 0.35);
        }
    }
}
