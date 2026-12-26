//! Fotos @depth5 de un solo símbolo. Los índices 0 y 1 son compra y venta pasivas.
//! El host reserva las tres colas al arrancar. Nunca se amplían durante la sesión.
use execution_engine::{AdversarialClearance, RedTeamPreTradeGate};
use std::collections::VecDeque;

pub type Niveles = [[(f64, f64); 5]; 2];
const MINUTO: u64 = 60_000;
const VIGENCIA: u64 = 1_000;
const MUESTRAS: usize = 640;
const PENDIENTES: usize = 16;
const OPERACIONES: usize = 256;

#[derive(Clone, Copy)]
struct Foto {
    corte: u64,
    niveles: Niveles,
}

struct Operacion {
    id: u64,
    ms: u64,
    precio: f64,
    cantidad: f64,
    lado: usize,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Flujo {
    baja: f64,
    retirada: f64,
}

struct Muestra {
    ms: u64,
    profundidad: [f64; 2],
    flujo: [Option<Flujo>; 2],
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Lectura {
    ms: u64,
    medio: f64,
    hueco: f64,
    profundidad: [f64; 2],
    mediana: [f64; 2],
    concentracion: [f64; 2],
    flujo: [Option<Flujo>; 2],
}

pub struct Libro {
    historia: VecDeque<Muestra>,
    pendientes: VecDeque<Foto>,
    cinta: VecDeque<Operacion>,
    inicio: u64,
    ultimo: u64,
    lectura: Option<Lectura>,
    simbolo: [u8; 32],
}

impl Libro {
    pub fn nuevo() -> Self {
        Self {
            historia: VecDeque::with_capacity(MUESTRAS),
            pendientes: VecDeque::with_capacity(PENDIENTES),
            cinta: VecDeque::with_capacity(OPERACIONES),
            inicio: 0,
            ultimo: 0,
            lectura: None,
            simbolo: [0; 32],
        }
    }

    pub fn reiniciar(&mut self) {
        self.historia.clear();
        self.pendientes.clear();
        self.cinta.clear();
        self.lectura = None;
        self.ultimo = 0;
    }

    /// La rotación del universo puede reutilizar una ranura.
    pub fn vincular(&mut self, simbolo: &str) -> bool {
        if simbolo.is_empty() || simbolo.len() > 32 || !simbolo.is_ascii() {
            self.reiniciar();
            return false;
        }
        let mut clave = [0; 32];
        clave[..simbolo.len()].copy_from_slice(simbolo.as_bytes());
        if self.simbolo != clave {
            self.reiniciar();
            self.simbolo = clave;
        }
        true
    }

    /// E ordena la ventana del libro. T delimita ejecuciones y pu enlaza fotos.
    pub fn observar(&mut self, ms: u64, corte: u64, u: u64, pu: Option<u64>, niveles: Niveles) {
        let Some((profundidad, concentracion)) = medir(&niveles) else {
            self.reiniciar();
            return;
        };
        if ms == 0 || u == 0 {
            self.reiniciar();
            return;
        }
        if self.historia.back().is_some_and(|anterior| {
            ms <= anterior.ms
                || ms - anterior.ms > VIGENCIA
                || u <= self.ultimo
                || pu.is_some_and(|id| id != self.ultimo)
        }) {
            self.reiniciar();
        }
        while self.historia.front().is_some_and(|m| ms - m.ms >= MINUTO) {
            self.historia.pop_front();
        }
        // No convertir una ráfaga en una mediana de los últimos N eventos.
        if self.historia.len() == MUESTRAS {
            self.reiniciar();
        }
        if self.historia.is_empty() {
            self.inicio = ms;
        }
        self.historia.push_back(Muestra {
            ms,
            profundidad,
            flujo: [None; 2],
        });
        if pu != Some(self.ultimo)
            || corte == 0
            || corte > ms
            || self.pendientes.len() == PENDIENTES
            || self.pendientes.back().is_some_and(|f| f.corte >= corte)
        {
            self.pendientes.clear();
        }
        self.ultimo = u;
        if corte != 0 && corte <= ms {
            self.pendientes.push_back(Foto { corte, niveles });
        }

        let bid = niveles[0][0].0;
        let ask = niveles[1][0].0;
        self.lectura = (ms - self.inicio >= MINUTO).then(|| Lectura {
            ms,
            medio: bid + (ask - bid) * 0.5,
            hueco: ask - bid,
            profundidad,
            mediana: [0, 1].map(|lado| self.mediana(lado)),
            concentracion,
            flujo: [None; 2],
        });
        self.conciliar();
    }

    fn mediana(&self, lado: usize) -> f64 {
        let mut valores = [0.0; MUESTRAS];
        for (v, m) in valores.iter_mut().zip(&self.historia) {
            *v = m.profundidad[lado];
        }
        let n = self.historia.len();
        let (izq, centro, _) = valores[..n].select_nth_unstable_by(n / 2, f64::total_cmp);
        if n % 2 == 1 {
            return *centro;
        }
        let inferior = izq.iter().copied().fold(0.0, f64::max);
        inferior + (*centro - inferior) * 0.5
    }

    /// t y T del trade, con el lado que estaba en el libro (m = comprador pasivo).
    pub fn registrar_operacion(
        &mut self,
        id: u64,
        ms: u64,
        precio: f64,
        cantidad: f64,
        comprador_pasivo: bool,
    ) {
        let valida = id > 0
            && ms > 0
            && precio.is_finite()
            && precio > 0.0
            && cantidad.is_finite()
            && cantidad > 0.0;
        if !valida
            || self.cinta.len() == OPERACIONES
            || self
                .cinta
                .back()
                .is_some_and(|op| op.id.checked_add(1) != Some(id) || op.ms > ms)
        {
            self.cinta.clear();
            self.pendientes.clear();
            if let Some(l) = &mut self.lectura {
                l.flujo = [None; 2];
            }
            if !valida {
                return;
            }
        }
        self.cinta.push_back(Operacion {
            id,
            ms,
            precio,
            cantidad,
            lado: usize::from(!comprador_pasivo),
        });
        self.conciliar();
    }

    fn conciliar(&mut self) {
        // t consecutivos, un testigo anterior y otro posterior. El silencio no prueba nada.
        let mut cambio = false;
        while self.pendientes.len() >= 2 {
            let inicio = &self.pendientes[0];
            let fin = &self.pendientes[1];
            if !self.cinta.back().is_some_and(|op| op.ms > fin.corte) {
                break;
            }
            if self.cinta[0].ms < inicio.corte {
                // Las pendientes son un sufijo de la historia (máximo 16 fotos a ≤ 1 s).
                let indice = self.historia.len() - self.pendientes.len() + 1;
                self.historia[indice].flujo =
                    [0, 1].map(|lado| bajas(inicio, fin, &self.cinta, lado));
            }
            while self.cinta.get(1).is_some_and(|op| op.ms < fin.corte) {
                self.cinta.pop_front();
            }
            self.pendientes.pop_front();
            cambio = true;
        }
        if cambio
            && self.pendientes.len() == 1
            && let Some(l) = &mut self.lectura
        {
            l.flujo = [0, 1].map(|lado| {
                let mut suma = Flujo::default();
                for m in &self.historia {
                    let f = m.flujo[lado]?;
                    suma.baja += f.baja;
                    suma.retirada += f.retirada;
                }
                (suma.baja.is_finite() && suma.retirada.is_finite()).then_some(suma)
            });
        }
    }

    /// Copia de tamaño fijo. No ordena, no recorre colas, no consulta el entorno.
    pub fn leer(&self, ahora: u64) -> Option<Lectura> {
        let mut lectura = self
            .lectura
            .filter(|l| ahora >= l.ms && ahora - l.ms <= VIGENCIA)?;
        if self.cinta.back().is_some_and(|op| op.ms > ahora) {
            lectura.flujo = [None; 2];
        }
        Some(lectura)
    }
}

fn medir(niveles: &Niveles) -> Option<([f64; 2], [f64; 2])> {
    if niveles[0][0].0 >= niveles[1][0].0 {
        return None;
    }
    let mut volumen = [0.0; 2];
    let mut concentracion = [0.0; 2];
    for (lado, fila) in niveles.iter().enumerate() {
        let mut cola = 0.0;
        for (i, &(p, q)) in fila.iter().enumerate() {
            if !p.is_finite() || p <= 0.0 || !q.is_finite() || q <= 0.0 {
                return None;
            }
            if i > 0 {
                let anterior = fila[i - 1].0;
                if (lado == 0 && p >= anterior) || (lado == 1 && p <= anterior) {
                    return None;
                }
                cola += q;
            }
            volumen[lado] += p * q;
        }
        concentracion[lado] = fila[0].1 / cola;
        if volumen[lado] <= 0.0 || !concentracion[lado].is_finite() || concentracion[lado] <= 0.0 {
            return None;
        }
    }
    (volumen[0] + volumen[1])
        .is_finite()
        .then_some((volumen, concentracion))
}

fn bajas(inicio: &Foto, fin: &Foto, cinta: &VecDeque<Operacion>, lado: usize) -> Option<Flujo> {
    let actual = &fin.niveles[lado];
    let mut flujo = Flujo::default();
    for &(precio, antes) in &inicio.niveles[lado] {
        // Fuera del quinto puesto no sabemos si sigue allí.
        if (lado == 0 && precio < actual[4].0) || (lado == 1 && precio > actual[4].0) {
            return None;
        }
        let ahora = actual.iter().find(|n| n.0 == precio).map_or(0.0, |n| n.1);
        let baja = antes - ahora;
        if baja <= 0.0 {
            continue;
        }
        let mut ejecutado = 0.0;
        for op in cinta {
            if op.ms > fin.corte {
                break;
            }
            if op.ms < inicio.corte || op.lado != lado || op.precio != precio {
                continue;
            }
            if op.ms == inicio.corte || op.ms == fin.corte {
                return None;
            }
            ejecutado += op.cantidad;
        }
        if !ejecutado.is_finite() {
            return None;
        }
        flujo.baja += baja;
        // No convertir el redondeo de cantidades decimales en una cancelación.
        let resto = baja - ejecutado;
        if resto > antes * f64::EPSILON * (OPERACIONES as f64 + 2.0) {
            flujo.retirada += resto;
        }
    }
    Some(flujo)
}

// El compuesto y todos los vetos son monótonos en la fracción retirada.
// Si se desconoce, solo hay dictamen cuando ambos extremos concuerdan.
#[derive(Clone, Copy, Debug)]
struct Dictamen {
    minimo: f64,
    maximo: f64,
    veto: Option<bool>,
    fantasma: Option<f64>,
}

impl Lectura {
    fn evaluar(
        &self,
        puerta: &RedTeamPreTradeGate,
        compra: bool,
        atr: f64,
        vacio: f64,
        deformacion: f64,
    ) -> Option<Dictamen> {
        let lado = usize::from(!compra);
        let [bid, ask] = self.profundidad;
        let fraccion = self.flujo[lado]
            .filter(|f| f.baja > 0.0)
            .map(|f| f.retirada / f.baja);
        let calcular = |tasa| {
            let (puntos, resultado) = puerta.evaluar_con_puntuacion(
                compra,
                self.hueco / self.medio,
                atr,
                (bid - ask) / (bid + ask),
                self.profundidad[lado],
                self.mediana[lado],
                tasa,
                self.concentracion[lado],
                vacio,
                deformacion,
            );
            Some((puntos?, resultado.is_err()))
        };
        let ((piso, veta), (techo, veta_max)) = match fraccion {
            Some(tasa) => {
                let conocido = calcular(tasa)?;
                (conocido, conocido)
            }
            None => (calcular(0.0)?, calcular(1.0)?),
        };
        Some(Dictamen {
            minimo: piso.compound_risk,
            maximo: techo.compound_risk,
            veto: (veta == veta_max).then_some(veta),
            fantasma: fraccion.map(|_| piso.spoof_risk),
        })
    }
}

#[derive(Clone, Copy)]
struct Linea {
    compra: bool,
    cantidad: f64,
    ranura: usize,
    generacion: Option<u64>,
    hoy: Option<AdversarialClearance>,
    veto_hoy: bool,
    nueva: Option<Dictamen>,
}

/// Un evento puede producir dos candidatos. Solo el host formatea las líneas, al volver del núcleo.
pub struct Comparacion {
    activa: bool,
    lectura: Option<Lectura>,
    lineas: [Option<Linea>; 2],
}

impl Comparacion {
    pub fn entrada(&self) -> (bool, Option<Lectura>) {
        (self.activa, self.lectura)
    }
    pub fn nueva(activa: bool, lectura: Option<Lectura>) -> Self {
        Self {
            activa,
            lectura,
            lineas: [None; 2],
        }
    }

    /// Devuelve solo el veto añadido. Sin lectura o sin consenso de las cotas, se abstiene.
    #[allow(clippy::too_many_arguments)]
    pub fn decidir(
        &mut self,
        puerta: &RedTeamPreTradeGate,
        indice: usize,
        compra: bool,
        cantidad: f64,
        ranura: usize,
        hoy: Option<AdversarialClearance>,
        veto_hoy: bool,
        atr: f64,
        vacio: f64,
        deformacion: f64,
    ) -> bool {
        let nueva = self
            .lectura
            .and_then(|l| l.evaluar(puerta, compra, atr, vacio, deformacion));
        let Some(linea) = self.lineas.get_mut(indice) else {
            return false;
        };
        *linea = Some(Linea {
            compra,
            cantidad,
            ranura,
            generacion: None,
            hoy,
            veto_hoy,
            nueva,
        });
        self.activa && nueva.and_then(|d| d.veto) == Some(true)
    }

    pub(crate) fn reservada(&mut self, indice: usize, generacion: u64) {
        if let Some(linea) = &mut self.lineas[indice] {
            linea.generacion = Some(generacion);
        }
    }

    pub fn registrar(self, simbolo: &str, ms: u64) {
        self.registrar_con(simbolo, ms, telemetry_server::macros::linea_de_telemetria);
    }

    fn registrar_con(
        self,
        simbolo: &str,
        ms: u64,
        mut emitir: impl FnMut(std::fmt::Arguments<'_>),
    ) {
        for fila in self.lineas.into_iter().flatten() {
            let nueva = fila.nueva;
            let lado = usize::from(!fila.compra);
            let exacta = nueva.filter(|d| d.fantasma.is_some());
            let cotas = nueva.filter(|d| d.fantasma.is_none());
            let marca = match nueva.and_then(|d| d.veto) {
                Some(true) => "1",
                Some(false) => "0",
                None => "ND",
            };
            emitir(format_args!(
                concat!(
                    "PUERTA_LIBRO ts={} symbol={} lado={} slot={} gen={} modo={} qty={:e}",
                    " libro_ms={} mid={} hueco={} hoy={} veto_hoy={} nueva={} marca={}",
                    " min={} max={} retirada={} fantasma_hoy={} fantasma_nueva={}"
                ),
                ms,
                simbolo,
                if fila.compra { "compra" } else { "venta" },
                fila.ranura,
                Dato(fila.generacion),
                if self.activa { "activa" } else { "sombra" },
                fila.cantidad,
                Dato(self.lectura.map(|l| l.ms)),
                Dato(self.lectura.map(|l| l.medio)),
                Dato(self.lectura.map(|l| l.hueco)),
                Dato(fila.hoy.map(|p| p.compound_risk)),
                u8::from(fila.veto_hoy),
                Dato(exacta.map(|d| d.minimo)),
                marca,
                Dato(cotas.map(|d| d.minimo)),
                Dato(cotas.map(|d| d.maximo)),
                Dato(self.lectura.and_then(|l| l.flujo[lado]).map(|f| f.retirada)),
                Dato(fila.hoy.map(|p| p.spoof_risk)),
                Dato(nueva.and_then(|d| d.fantasma)),
            ));
        }
    }
}

struct Dato<T>(Option<T>);

impl<T: std::fmt::Debug> std::fmt::Display for Dato<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.as_ref() {
            Some(valor) => std::fmt::Debug::fmt(valor, f),
            None => f.write_str("ND"),
        }
    }
}

#[cfg(test)]
mod pruebas;
