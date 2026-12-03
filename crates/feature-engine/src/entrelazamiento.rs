//! Entrelazamiento temporal neto (GLM 155 — titularidad §56): el observable
//! de mercado construido SOBRE el núcleo MPS del 151. La cadena cuántica de
//! L sitios es una ventana deslizante de retornos binarizados (↑/↓) del
//! mismo activo; el «estado» ψ sobre las 2^L configuraciones es la raíz de
//! la distribución empírica de ventanas (ψ = √p̂), y la entropía de
//! entrelazamiento de von Neumann del corte medio (S, `mps::
//! entrelazamiento_corte`) mide la dependencia NO lineal entre la primera y
//! la segunda mitad de la ventana — lo que un producto de marginales no
//! puede representar.
//!
//! El valor NETO exige restar el ruido de muestreo: `entrelazamiento_neto`
//! permuta los retornos (Fisher–Yates determinista, semilla fija — rompe el
//! orden temporal preservando la marginal EXACTA) y mide S sobre la
//! permutación. ΔS = S − S_nulo es el entrelazamiento temporal genuino,
//! neto del sesgo finito-muestral: para una serie iid ΔS ≈ 0 sin importar
//! la asimetría de la marginal (los bits iid dan estado producto, S = 0
//! exacto en ambos lados salvo ruido que se cancela al restar).
//!
//! Dos binarizaciones documentadas, ambas reportadas (ninguna es «la»
//! correcta): signo del retorno (física de precio ↑/↓) y mediana adaptativa
//! (auto-calibrada al bloque, simétrica por construcción).
//!
//! # Ausencia honesta (CL-15)
//! Retornos no finitos se excluyen ANTES de ventanear (la serie se
//! comprime; se reportan los descartes). Serie constante en modo mediana ⇒
//! `MedianaDegenerada` (jamás un umbral inventado). Sin ventanas ⇒ error.

use crate::mps::{self, MPS_MAX_L};

/// Modo de binarización del retorno: ↑ (bit 1) o ↓ (bit 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModoBinarizacion {
    /// bit = 1 ⇔ retorno > 0 (física de precio; el 0.0 exacto cuenta como ↓).
    Signo,
    /// bit = 1 ⇔ retorno > mediana del bloque (adaptativo, simétrico).
    Mediana,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EntrelazamientoError {
    /// L fuera de rango (1..=MPS_MAX_L): 2^L debe ser estimable.
    LongitudInvalida { l: usize },
    /// Menos de L+1 retornos finitos: ni una ventana.
    RetornosInsuficientes { recibidos: usize, necesarios: usize },
    /// Serie constante en modo mediana: umbral degenerado, ausencia honesta.
    MedianaDegenerada,
    /// El núcleo MPS declara degeneración (norma/entrada) — se propaga.
    NucleoDegenerado,
    /// Cero ventanas válidas tras los filtros.
    SinVentanas,
    /// Grid/parámetros de la curva de fases degenerados (GLM 156).
    CurvaDegenerada,
    /// ΔS fuera de la curva S(g): si s > s_max el mercado es SUPERCRÍTICO
    /// en entrelazamiento y NO se inventa rama (ausencia honesta CL-15).
    FueraDeCurva { s: f64, s_min: f64, s_max: f64 },
    /// Índice Tsallis q inválido (debe ser > 0 y finito; q=1 es el límite
    /// von Neumann y se acepta como camino exacto). GLM 158.
    QInvalido { q: f64 },
}

/// Resultado de una medición de entrelazamiento temporal neto.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MedidaEntrelazamiento {
    /// S del estado empírico (corte medio de la ventana de L sitios).
    pub s: f64,
    /// S del estado permutado (nulo de orden temporal, misma marginal).
    pub s_nulo: f64,
    /// ΔS = S − S_nulo: entrelazamiento temporal genuino, neto del ruido.
    pub delta: f64,
    /// Ventanas válidas que entraron a p̂.
    pub ventanas: usize,
    /// Retornos descartados por no finitos.
    pub descartados: usize,
}

/// Filtra los retornos no finitos y devuelve la serie limpia.
fn filtrar_finitos(rets: &[f64]) -> (Vec<f64>, usize) {
    let mut limpios = Vec::with_capacity(rets.len());
    let mut descartados = 0usize;
    for &r in rets {
        if r.is_finite() {
            limpios.push(r);
        } else {
            descartados += 1;
        }
    }
    (limpios, descartados)
}

/// Mediana de una serie NO vacía (promedio de los dos centrales si par).
/// `select_nth_unstable_by` es O(n) frente al sort O(n log n) y devuelve el
/// MISMO estadístico de orden en la posición mid (y mid−1 en n par). Con
/// datos finitos el comparador es total salvo empates de ±0.0, que
/// comparan Equal y dan el mismo bit de comparación `r > m` aguas abajo;
/// `m` solo se usa como umbral interno (`_umbral` se descarta).
fn mediana(vals: &[f64]) -> f64 {
    let mut v = vals.to_vec();
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let n = v.len();
    let mid = n / 2;
    v.select_nth_unstable_by(mid, cmp);
    if n % 2 == 1 {
        v[mid]
    } else {
        // El estadístico mid−1 es el máximo del prefijo ya particionado:
        // una segunda selección sobre v[..mid] lo sitúa en mid−1.
        v[..mid].select_nth_unstable_by(mid - 1, cmp);
        0.5 * (v[mid - 1] + v[mid])
    }
}

/// Umbral de binarización de una serie YA filtrada de finitos: `Signo` ⇒
/// 0.0 (la comparación `r > 0.0` original, literal); `Mediana` ⇒ la
/// mediana — o `MedianaDegenerada` si la serie es constante (ausencia
/// honesta: la mediana no separa nada). El bit de cada retorno es
/// `r > umbral`, el MISMO predicado que aplicaba `binarizar` elemento a
/// elemento, así la secuencia de bits es idéntica sin materializar el
/// Vec<bool>.
fn umbral_binarizacion(
    limpios: &[f64],
    modo: ModoBinarizacion,
) -> Result<f64, EntrelazamientoError> {
    match modo {
        ModoBinarizacion::Signo => Ok(0.0),
        ModoBinarizacion::Mediana => {
            let m = mediana(limpios);
            // Serie constante ⇒ todos los bits iguales por >: sin información
            // y el umbral es arbitrario — ausencia honesta.
            if limpios.iter().all(|&r| r == limpios[0]) {
                return Err(EntrelazamientoError::MedianaDegenerada);
            }
            Ok(m)
        }
    }
}

/// Núcleo de `estado_empirico` sobre una serie YA filtrada de finitos.
/// Recorre las ventanas con índice deslizante O(1): el bit del retorno más
/// antiguo es el más significativo de `idx`; al avanzar una ventana se
/// desplaza a la izquierda enmascarado a `l` bits y entra como LSB el bit
/// del retorno más reciente. La secuencia de `idx` —y por tanto las
/// cuentas y ψ— es IDÉNTICA a la del bucle `for b in &bits[i..i+l]`:
/// mismas ventanas, mismos bits y mismo orden de acumulación. `cuentas`
/// vive en pila ([u64; 2^MPS_MAX_L], cota de `l` ya verificada por las
/// envolturas): sin Vec por disparo. Devuelve (ψ, ventanas).
fn estado_empirico_limpios(
    limpios: &[f64],
    l: usize,
    modo: ModoBinarizacion,
) -> Result<(Vec<f64>, usize), EntrelazamientoError> {
    if limpios.len() < l {
        return Err(EntrelazamientoError::RetornosInsuficientes {
            recibidos: limpios.len(),
            necesarios: l,
        });
    }
    let umbral = umbral_binarizacion(limpios, modo)?;
    let dim = 1usize << l;
    let n_ventanas = limpios.len() + 1 - l;
    let mut cuentas = [0u64; 1 << MPS_MAX_L];
    let mut idx = 0usize;
    for &r in &limpios[..l] {
        idx = (idx << 1) | ((r > umbral) as usize);
    }
    cuentas[idx] += 1;
    for i in 1..n_ventanas {
        idx = ((idx << 1) & (dim - 1)) | ((limpios[i + l - 1] > umbral) as usize);
        cuentas[idx] += 1;
    }
    let total = n_ventanas as f64;
    let mut psi = vec![0.0f64; dim];
    for (c, k) in cuentas[..dim].iter().zip(psi.iter_mut()) {
        if *c > 0 {
            *k = (*c as f64 / total).sqrt();
        }
    }
    Ok((psi, n_ventanas))
}

/// Estado empírico ψ = √p̂ sobre las 2^L configuraciones de ventanas
/// deslizantes (stride 1) de la serie binarizada. El bit del retorno más
/// antiguo de la ventana es el sitio MÁS significativo (convenio del 151:
/// sitio 0 = bit alto), así el corte medio separa primera y segunda mitad
/// temporales. Devuelve (ψ, ventanas, retornos descartados por no finitos).
pub fn estado_empirico(
    rets: &[f64],
    l: usize,
    modo: ModoBinarizacion,
) -> Result<(Vec<f64>, usize, usize), EntrelazamientoError> {
    if l == 0 || l > MPS_MAX_L {
        return Err(EntrelazamientoError::LongitudInvalida { l });
    }
    let (limpios, descartados) = filtrar_finitos(rets);
    let (psi, n_ventanas) = estado_empirico_limpios(&limpios, l, modo)?;
    Ok((psi, n_ventanas, descartados))
}

/// Fisher–Yates determinista (xorshift64*, semilla fija): rompe el orden
/// temporal preservando la marginal EXACTA — el nulo contra el que se resta.
fn permutacion_determinista(rets: &mut [f64]) {
    let mut semilla: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rng = move || {
        semilla ^= semilla >> 12;
        semilla ^= semilla << 25;
        semilla ^= semilla >> 27;
        semilla.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    for i in (1..rets.len()).rev() {
        let j = (rng() % (i as u64 + 1)) as usize;
        rets.swap(i, j);
    }
}

/// Entrelazamiento temporal neto de una serie de retornos: S del estado
/// empírico, S del nulo permutado y ΔS = S − S_nulo. El corte es el medio
/// de la ventana (primera vs segunda mitad temporal). Ausencia honesta en
/// cada degeneración; jamás valores inventados.
pub fn entrelazamiento_neto(
    rets: &[f64],
    l: usize,
    modo: ModoBinarizacion,
) -> Result<MedidaEntrelazamiento, EntrelazamientoError> {
    if l == 0 || l > MPS_MAX_L {
        return Err(EntrelazamientoError::LongitudInvalida { l });
    }
    // UNA sola filtrada: la serie limpia alimenta el estado empírico y, ya
    // permutada, el nulo — mismo contenido que la doble filtrada original
    // (determinista), un Vec menos por disparo.
    let (limpios, descartados) = filtrar_finitos(rets);
    let (psi, ventanas) = estado_empirico_limpios(&limpios, l, modo)?;
    if ventanas == 0 {
        return Err(EntrelazamientoError::SinVentanas);
    }
    let corte = l / 2;
    let s = mps::entrelazamiento_corte(&psi, l, corte)
        .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
    // Nulo: misma marginal, orden destruido — determinista y reproducible.
    let mut perm = limpios;
    permutacion_determinista(&mut perm);
    let (psi_nulo, _) = estado_empirico_limpios(&perm, l, modo)?;
    let s_nulo = mps::entrelazamiento_corte(&psi_nulo, l, corte)
        .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
    Ok(MedidaEntrelazamiento {
        s,
        s_nulo,
        delta: s - s_nulo,
        ventanas,
        descartados,
    })
}

// ══════════════════════════════════════════════════════════════════════
// GLM 156 — MAPA DE FASES S↔g DEL ISING: calibración física del ΔS del
// 155. El ground state de H = −Σσᶻσᶻ − g·Σσˣ (J=1; g = h/J) recorre el
// estado GATO coherente (g→0: S→ln2 — en cadena FINITA el suelo es la
// superposición simétrica, no el producto; esto lo enseñó el propio
// contrato del 156) → crítico (g≈1: S≈0.42 en L=8) → paramagnético
// (g→∞: producto en x, S→0). La curva es DECRECIENTE: ΔS ALTO = régimen
// ordenado/coherente (tendencia), ΔS BAJO = paramagnético (ruido
// microestructural). La inversión reporta TODOS los cruces (libre de
// supuestos de forma) y la distancia log a criticidad g_c=1 (teórico,
// no el máximo empírico). El funcional es IDÉNTICO al del mercado (S del
// corte medio de ψ sobre 2^L vía `Mps::estado_denso`) — comparación limpia.
// ══════════════════════════════════════════════════════════════════════

/// Un punto (g, S) de la curva de fases del ground state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PuntoCurva {
    pub g: f64,
    pub s: f64,
}

/// Curva S(g) del ground state del Ising transverso (L sitios, DMRG del
/// 154). Puntos ordenados por g ascendente; `s_max`/`g_max` anclan el
/// valor más alto medido (en cadena finita, el extremo ordenado).
#[derive(Debug, Clone, PartialEq)]
pub struct CurvaFases {
    pub puntos: Vec<PuntoCurva>,
    pub s_max: f64,
    pub g_max: f64,
}

/// Inversión de un ΔS medido sobre la curva: TODOS los cruces g con S(g)=s
/// (interpolación lineal por segmento; sin supuestos de monotonía — ante
/// wiggle numérico el consumidor ve todos los candidatos) y la distancia
/// logarítmica a criticidad de cada cruce (ancla teórica g_c = 1).
#[derive(Debug, Clone, PartialEq)]
pub struct InversionFase {
    /// Cruces en g ascendente; vacío sería curva degenerada (no ocurre con
    /// construir válido y s dentro de rango).
    pub cruces: Vec<f64>,
    /// |log g − log g_c| de cada cruce (mismo orden que `cruces`); el
    /// titular físico es su mínimo.
    pub distancias_log: Vec<f64>,
}

impl CurvaFases {
    /// Construye S(g) en grid LOG-uniforme (densidad simétrica alrededor de
    /// g≈1, donde la curva es casi simétrica): dmrg_ising(l, 1.0, g_k) →
    /// estado_denso → entrelazamiento_corte(corte medio). Determinista de
    /// punta a punta (init fijo, Jacobi propio, sin azar).
    pub fn construir(
        l: usize,
        bond_max: usize,
        sweeps: usize,
        g_min: f64,
        g_max: f64,
        n: usize,
    ) -> Result<Self, EntrelazamientoError> {
        if !(2..=MPS_MAX_L).contains(&l) {
            return Err(EntrelazamientoError::LongitudInvalida { l });
        }
        if !(g_min.is_finite() && g_max.is_finite()) || g_min <= 0.0 || g_max <= g_min || n < 4 {
            return Err(EntrelazamientoError::CurvaDegenerada);
        }
        let corte = l / 2;
        let mut puntos = Vec::with_capacity(n);
        for k in 0..n {
            let g = g_min * (g_max / g_min).powf(k as f64 / (n - 1) as f64);
            let r = mps::dmrg_ising(l, 1.0, g, bond_max, sweeps)
                .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
            let estado = r
                .mps
                .estado_denso()
                .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
            let s = mps::entrelazamiento_corte(&estado, l, corte)
                .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
            if !s.is_finite() {
                return Err(EntrelazamientoError::CurvaDegenerada);
            }
            puntos.push(PuntoCurva { g, s });
        }
        let (s_max, g_max) = puntos
            .iter()
            .fold(None::<(f64, f64)>, |acc, p| match acc {
                None => Some((p.s, p.g)),
                Some(m) if p.s > m.0 => Some((p.s, p.g)),
                Some(m) => Some(m),
            })
            .ok_or(EntrelazamientoError::CurvaDegenerada)?;
        Ok(CurvaFases {
            puntos,
            s_max,
            g_max,
        })
    }

    /// Invierte un ΔS medido: TODOS los cruces g con S(g)=s por
    /// interpolación lineal por segmento — sin supuestos de monotonía
    /// (ante wiggle numérico el consumidor ve todos los candidatos). s
    /// fuera de (S_bordes, s_max] ⇒ `FueraDeCurva` con los límites reales
    /// (si el mercado supera S_max es más coherente que el GATO del Ising
    /// L y NO se inventa cruce — CL-15). Distancias a g_c=1 teórico.
    pub fn invertir(&self, s_obj: f64) -> Result<InversionFase, EntrelazamientoError> {
        let s_edge_min = self
            .puntos
            .iter()
            .map(|p| p.s)
            .fold(f64::INFINITY, f64::min);
        if !s_obj.is_finite() || s_obj <= s_edge_min || s_obj > self.s_max {
            return Err(EntrelazamientoError::FueraDeCurva {
                s: s_obj,
                s_min: s_edge_min,
                s_max: self.s_max,
            });
        }
        let mut cruces: Vec<f64> = Vec::new();
        for w in self.puntos.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            // El segmento [a,b] cruza s_obj si lo rodea (cualquier orden).
            if (a.s <= s_obj && s_obj < b.s) || (b.s <= s_obj && s_obj < a.s) {
                let t = (s_obj - a.s) / (b.s - a.s);
                cruces.push(a.g + t * (b.g - a.g));
            }
        }
        // s_obj == s_max exacto: el cruce es el punto ancla.
        if cruces.is_empty() {
            if s_obj == self.s_max {
                cruces.push(self.g_max);
            } else {
                return Err(EntrelazamientoError::FueraDeCurva {
                    s: s_obj,
                    s_min: s_edge_min,
                    s_max: self.s_max,
                });
            }
        }
        let distancias_log = cruces.iter().map(|g| g.ln().abs()).collect();
        Ok(InversionFase {
            cruces,
            distancias_log,
        })
    }
}

// ══════════════════════════════════════════════════════════════════════
// GLM 157 — ENTRELAZAMIENTO STREAMING: el primitivo vivo que consume el
// Átomo 3.3 de AGY (acoplamiento de entrelazamiento_neto al Universo
// Continuo Espectral). Un bucle en vivo no puede reconstruir ψ=√p̂ desde
// cero por tick: `EntrelazamientoStreaming` mantiene el buffer de
// retornos ACOTADO (ring sin realocación, push O(1)) y `medir()` delega
// en el MISMO `entrelazamiento_neto` sobre el contenido actual — paridad
// bit con el batch POR CONSTRUCCIÓN (misma binarización, misma
// permutación determinista con semilla fija). Complejidad: push O(1),
// medir O(W·L + 2^L) ≈ 1.6 MFlops con W=200k/L=8 (µs) — llamado a la
// cadencia de muestreo (p. ej. %64 como Koopman), no por tick.
// ══════════════════════════════════════════════════════════════════════

/// Medidor vivo de entrelazamiento temporal neto sobre una ventana acotada
/// de los últimos `capacidad` retornos (los no finitos se excluyen con
/// recuento, como el batch — CL-15, nunca contaminan el buffer).
#[derive(Debug)]
pub struct EntrelazamientoStreaming {
    l: usize,
    modo: ModoBinarizacion,
    /// Ring de retornos finitos: `buffer[pos..pos+n]` en orden temporal.
    buffer: Vec<f64>,
    cabeza: usize,
    n: usize,
    /// Retornos no finitos vistos desde la última medición (recuento honesto).
    descartados_desde_medida: usize,
    descartados_totales: usize,
    /// Tramo temporal reutilizable entre mediciones: `medir_q` lo rellena
    /// desde el ring y lo pasa al pipeline — la capacidad se amortiza tras
    /// la primera medición (un Vec menos por disparo, contenido idéntico).
    scratch: Vec<f64>,
}

impl Default for EntrelazamientoStreaming {
    fn default() -> Self {
        Self {
            l: 8,
            modo: ModoBinarizacion::Signo,
            buffer: vec![0.0; 256],
            cabeza: 0,
            n: 0,
            descartados_desde_medida: 0,
            descartados_totales: 0,
            scratch: Vec::new(),
        }
    }
}

impl EntrelazamientoStreaming {
    /// Crea el medidor. `capacidad` = retornos finitos retenidos (la medida
    /// cubre sus últimas `capacidad − L + 1` ventanas). Errores tempranos en
    /// L inválido o capacidad < L (nunca podría formar una ventana).
    pub fn new(
        l: usize,
        modo: ModoBinarizacion,
        capacidad: usize,
    ) -> Result<Self, EntrelazamientoError> {
        if l == 0 || l > MPS_MAX_L {
            return Err(EntrelazamientoError::LongitudInvalida { l });
        }
        if capacidad < l {
            return Err(EntrelazamientoError::RetornosInsuficientes {
                recibidos: capacidad,
                necesarios: l,
            });
        }
        Ok(Self {
            l,
            modo,
            buffer: vec![0.0; capacidad],
            cabeza: 0,
            n: 0,
            descartados_desde_medida: 0,
            descartados_totales: 0,
            scratch: Vec::with_capacity(capacidad),
        })
    }

    /// Capacidad del ring (retornos finitos retenidos).
    pub fn capacidad(&self) -> usize {
        self.buffer.len()
    }

    /// Retornos finitos activos en el buffer ahora.
    pub fn activos(&self) -> usize {
        self.n
    }

    /// Retornos no finitos excluidos desde el arranque.
    pub fn descartados_totales(&self) -> usize {
        self.descartados_totales
    }

    /// Ingresa un retorno: O(1), sin realocación. No finito ⇒ excluido con
    /// recuento (no entra al ring; semántica idéntica al filtro del batch).
    pub fn push(&mut self, ret: f64) {
        if !ret.is_finite() {
            self.descartados_desde_medida += 1;
            self.descartados_totales += 1;
            return;
        }
        let cap = self.buffer.len();
        if self.n < cap {
            self.buffer[(self.cabeza + self.n) % cap] = ret;
            self.n += 1;
        } else {
            // Ring lleno: el retorno más viejo expira (medida estacionaria
            // del ÚLTIMO tramo).
            self.buffer[self.cabeza] = ret;
            self.cabeza = (self.cabeza + 1) % cap;
        }
    }

    /// Rellena `scratch` con el contenido actual en orden temporal (los
    /// últimos `n` retornos) — mismo contenido que el antiguo `contenido`,
    /// sin asignar un Vec nuevo por medición.
    fn volcar_contenido(&mut self) {
        let cap = self.buffer.len();
        let n = self.n;
        let cabeza = self.cabeza;
        let buffer = &self.buffer;
        let scratch = &mut self.scratch;
        scratch.clear();
        scratch.extend((0..n).map(|i| buffer[(cabeza + i) % cap]));
    }

    /// Mide el entrelazamiento temporal neto del tramo actual (von Neumann,
    /// q=1): azúcar de `medir_q(1.0)` — paridad bit con el batch por
    /// construcción. `descartados` = no finitos desde la MEDICIÓN anterior.
    pub fn medir(&mut self) -> Result<MedidaEntrelazamiento, EntrelazamientoError> {
        self.medir_q(1.0)
    }

    /// Mide con el knob Tsallis del 158 (GLM 159): delega en
    /// `entrelazamiento_neto_q` sobre el contenido actual del ring — paridad
    /// bit con el batch-q por construcción (misma binarización, misma
    /// permutación determinista, mismo espectro de Schmidt). q=1 EXACTO =
    /// `medir()` (mismo camino); q∈(1.2, 1.5) amplifica el contraste
    /// transversal medido en el 158 (16×→24×) para los consumidores vivos
    /// del engine (Átomo 4.1 de AGY: una llamada cambia el contraste).
    /// Guardas: `QInvalido` para q≤0/NaN/Inf; recuento por tramo idéntico.
    pub fn medir_q(&mut self, q: f64) -> Result<MedidaEntrelazamiento, EntrelazamientoError> {
        self.volcar_contenido();
        let desc = self.descartados_desde_medida;
        self.descartados_desde_medida = 0;
        let m = entrelazamiento_neto_q(&self.scratch, self.l, self.modo, q)?;
        Ok(MedidaEntrelazamiento {
            descartados: desc,
            ..m
        })
    }
}

// ══════════════════════════════════════════════════════════════════════
// GLM 158 — ENTRELAZAMIENTO DE TSALLIS S_q: la generalización no-extensiva
// (mandato §10) del observable. S_q(ρ) = (1 − Σ p_i^q)/(q−1) sobre el
// MISMO espectro de Schmidt (una diagonalización, entropías intercambiables
// — `mps::espectro_schmidt`). q>1 acentúa la coherencia CONCENTRADA (cola
// del espectro dominada por pocos Schmidt grandes), q<1 acentúa el espectro
// plano; q→1 recupera von Neumann (límite analítico, y q=1 exacto toma el
// camino de `entrelazamiento_corte`). Ancla GHZ: Schmidt (½,½) ⇒ S_q =
// ln_q(2) = (2^{1−q} − 1)/(1−q).
// ══════════════════════════════════════════════════════════════════════

/// Entropía de entrelazamiento de Tsallis S_q del corte (familia no
/// extensiva). q=1.0 ⇒ von Neumann EXACTO (mismo camino que
/// `entrelazamiento_corte`, sin tolerancia). Guardas: q > 0 finito.
pub fn entrelazamiento_tsallis(
    estado: &[f64],
    l: usize,
    corte: usize,
    q: f64,
) -> Result<f64, EntrelazamientoError> {
    if !q.is_finite() || q <= 0.0 {
        return Err(EntrelazamientoError::QInvalido { q });
    }
    if (q - 1.0).abs() < 1e-12 {
        // q=1: el límite ES von Neumann — camino exacto, jamás aproximado.
        return mps::entrelazamiento_corte(estado, l, corte)
            .map_err(|_| EntrelazamientoError::NucleoDegenerado);
    }
    let espectro = mps::espectro_schmidt(estado, l, corte)
        .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
    let mut suma_q = 0.0f64;
    for p in espectro {
        if p > 1e-15 {
            suma_q += p.powf(q);
        }
    }
    let s_q = (1.0 - suma_q) / (q - 1.0);
    if !s_q.is_finite() {
        return Err(EntrelazamientoError::NucleoDegenerado);
    }
    Ok(s_q)
}

/// Entrelazamiento temporal neto con entropía de Tsallis: el pipeline
/// completo del `entrelazamiento_neto` (estado empírico + nulo por
/// permutación determinista) bajo S_q — ΔS_q. q=1 ⇒ idéntico a
/// `entrelazamiento_neto` (por construcción: mismo camino exacto).
pub fn entrelazamiento_neto_q(
    rets: &[f64],
    l: usize,
    modo: ModoBinarizacion,
    q: f64,
) -> Result<MedidaEntrelazamiento, EntrelazamientoError> {
    if !q.is_finite() || q <= 0.0 {
        return Err(EntrelazamientoError::QInvalido { q });
    }
    if (q - 1.0).abs() < 1e-12 {
        return entrelazamiento_neto(rets, l, modo);
    }
    if l == 0 || l > MPS_MAX_L {
        return Err(EntrelazamientoError::LongitudInvalida { l });
    }
    // UNA sola filtrada (misma justificación que `entrelazamiento_neto`).
    let (limpios, descartados) = filtrar_finitos(rets);
    let (psi, ventanas) = estado_empirico_limpios(&limpios, l, modo)?;
    if ventanas == 0 {
        return Err(EntrelazamientoError::SinVentanas);
    }
    let corte = l / 2;
    let s = entrelazamiento_tsallis(&psi, l, corte, q)?;
    // Nulo: misma marginal, orden destruido — determinista y reproducible
    // (misma semilla que el pipeline q=1).
    let mut perm = limpios;
    permutacion_determinista(&mut perm);
    let (psi_nulo, _) = estado_empirico_limpios(&perm, l, modo)?;
    let s_nulo = entrelazamiento_tsallis(&psi_nulo, l, corte, q)?;
    Ok(MedidaEntrelazamiento {
        s,
        s_nulo,
        delta: s - s_nulo,
        ventanas,
        descartados,
    })
}

#[cfg(test)]
mod features2_pruebas {
    //! FEATURES2 — paridad bit a bit del pipeline de entrelazamiento:
    //! mediana por select_nth_unstable, umbral sin Vec<bool>, ventanas
    //! deslizantes O(1), cuentas en pila, una sola filtrada y scratch del
    //! ring. Copias LITERALES `*_antiguo` + LCG determinista, >=3000 pasos.
    //! `neto_antiguo` usa `mps::entrelazamiento_corte` vigente: la paridad
    //! de ESE eslabón la prueban los tests `features2_*` de mps.rs.
    use super::*;
    use crate::mps;
    use crate::mps::MPS_MAX_L;

    /// Copia literal de la mediana ANTERIOR (sort_by completo).
    fn mediana_antiguo(vals: &[f64]) -> f64 {
        let mut v = vals.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    }

    /// Copia literal de `binarizar` ANTERIOR.
    fn binarizar_antiguo(
        rets: &[f64],
        modo: ModoBinarizacion,
    ) -> Result<(Vec<bool>, f64), EntrelazamientoError> {
        match modo {
            ModoBinarizacion::Signo => Ok((rets.iter().map(|&r| r > 0.0).collect(), 0.0)),
            ModoBinarizacion::Mediana => {
                let m = mediana_antiguo(rets);
                if rets.iter().all(|&r| r == rets[0]) {
                    return Err(EntrelazamientoError::MedianaDegenerada);
                }
                Ok((rets.iter().map(|&r| r > m).collect(), m))
            }
        }
    }

    /// Copia literal de `estado_empirico` ANTERIOR (bucle O(n·L)).
    fn estado_empirico_antiguo(
        rets: &[f64],
        l: usize,
        modo: ModoBinarizacion,
    ) -> Result<(Vec<f64>, usize, usize), EntrelazamientoError> {
        if l == 0 || l > MPS_MAX_L {
            return Err(EntrelazamientoError::LongitudInvalida { l });
        }
        let (limpios, descartados) = filtrar_finitos(rets);
        if limpios.len() < l {
            return Err(EntrelazamientoError::RetornosInsuficientes {
                recibidos: limpios.len(),
                necesarios: l,
            });
        }
        let (bits, _umbral) = binarizar_antiguo(&limpios, modo)?;
        let dim = 1usize << l;
        let mut cuentas = vec![0u64; dim];
        let n_ventanas = bits.len() + 1 - l;
        for i in 0..n_ventanas {
            let mut idx = 0usize;
            for b in &bits[i..i + l] {
                idx = (idx << 1) | (*b as usize);
            }
            cuentas[idx] += 1;
        }
        let total = n_ventanas as f64;
        let mut psi = vec![0.0f64; dim];
        for (c, k) in cuentas.iter().zip(psi.iter_mut()) {
            if *c > 0 {
                *k = (*c as f64 / total).sqrt();
            }
        }
        Ok((psi, n_ventanas, descartados))
    }

    /// Réplica del `entrelazamiento_neto` ANTERIOR (doble filtrada +
    /// estado_empirico_antiguo + el `entrelazamiento_corte` vigente, cuya
    /// paridad bit está probada en mps.rs).
    fn entrelazamiento_neto_antiguo(
        rets: &[f64],
        l: usize,
        modo: ModoBinarizacion,
    ) -> Result<MedidaEntrelazamiento, EntrelazamientoError> {
        let (psi, ventanas, descartados) = estado_empirico_antiguo(rets, l, modo)?;
        if ventanas == 0 {
            return Err(EntrelazamientoError::SinVentanas);
        }
        let corte = l / 2;
        let s = mps::entrelazamiento_corte(&psi, l, corte)
            .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
        let (limpios, _) = filtrar_finitos(rets);
        let mut perm = limpios;
        permutacion_determinista(&mut perm);
        let (psi_nulo, _, _) = estado_empirico_antiguo(&perm, l, modo)?;
        let s_nulo = mps::entrelazamiento_corte(&psi_nulo, l, corte)
            .map_err(|_| EntrelazamientoError::NucleoDegenerado)?;
        Ok(MedidaEntrelazamiento {
            s,
            s_nulo,
            delta: s - s_nulo,
            ventanas,
            descartados,
        })
    }

    /// LCG determinista (xorshift64*) -> f64 en [0,1).
    fn lcg(estado: &mut u64) -> f64 {
        *estado ^= *estado >> 12;
        *estado ^= *estado << 25;
        *estado ^= *estado >> 27;
        (((*estado).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn bits_psi(
        v: &Result<(Vec<f64>, usize, usize), EntrelazamientoError>,
    ) -> Option<(Vec<u64>, usize, usize)> {
        v.as_ref()
            .ok()
            .map(|(psi, n, d)| (psi.iter().map(|x| x.to_bits()).collect(), *n, *d))
    }

    fn bits_medida(
        v: &Result<MedidaEntrelazamiento, EntrelazamientoError>,
    ) -> Option<(u64, u64, u64, usize, usize)> {
        v.as_ref().ok().map(|m| {
            (
                m.s.to_bits(),
                m.s_nulo.to_bits(),
                m.delta.to_bits(),
                m.ventanas,
                m.descartados,
            )
        })
    }

    /// Serie LCG de `pasos` retornos con impurezas: NaN/Inf ocasionales,
    /// valores repetidos (empates), tramos constantes (ceros relativos) y
    /// ventanas no llenas al principio.
    fn serie_lcg(pasos: usize, semilla: &mut u64) -> Vec<f64> {
        let mut v = Vec::with_capacity(pasos);
        for i in 0..pasos {
            let u = lcg(semilla);
            let r = match i % 97 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => -f64::INFINITY,
                3..=5 => 0.0,
                _ => (u - 0.5) * (if i.is_multiple_of(11) { 1e-9 } else { 0.02 }),
            };
            v.push(r);
        }
        // Meseta central de valores repetidos (empates en la mediana;
        // MedianaDegenerada requiere toda la serie limpia constante).
        let c = pasos / 2;
        for r in v[c..(c + 8).min(pasos)].iter_mut() {
            *r = 0.25;
        }
        v
    }

    #[test]
    fn features2_estado_empirico_paridad_3000() {
        let mut semilla = 0x1234_5678_9ABC_DEF0u64;
        for paso in 0..3000usize {
            // Longitudes variadas: ventana sin llenar (l..l+20), medias y
            // largas (hasta 300).
            let len = match paso % 4 {
                0 => 8 + (paso % 13),
                1 => 30 + (paso % 40),
                2 => 120,
                _ => 256,
            };
            let rets = serie_lcg(len, &mut semilla);
            for modo in [ModoBinarizacion::Signo, ModoBinarizacion::Mediana] {
                for l in [4usize, 6, 8] {
                    let a = estado_empirico_antiguo(&rets, l, modo);
                    let b = estado_empirico(&rets, l, modo);
                    assert_eq!(
                        bits_psi(&a),
                        bits_psi(&b),
                        "paso {paso} len {len} l {l} modo {modo:?}: estado difiere"
                    );
                    if let (Err(e1), Err(e2)) = (a, b) {
                        assert_eq!(std::mem::discriminant(&e1), std::mem::discriminant(&e2));
                    }
                }
            }
        }
    }

    #[test]
    fn features2_entrelazamiento_neto_paridad_3000() {
        let mut semilla = 0x0F1E_2D3C_4B5A_6978u64;
        for paso in 0..3000usize {
            let len = 40 + (paso % 120);
            let rets = serie_lcg(len, &mut semilla);
            for modo in [ModoBinarizacion::Signo, ModoBinarizacion::Mediana] {
                let a = entrelazamiento_neto_antiguo(&rets, 8, modo);
                let b = entrelazamiento_neto(&rets, 8, modo);
                assert_eq!(
                    bits_medida(&a),
                    bits_medida(&b),
                    "paso {paso} len {len} modo {modo:?}: medida difiere"
                );
                if let (Err(e1), Err(e2)) = (a, b) {
                    assert_eq!(std::mem::discriminant(&e1), std::mem::discriminant(&e2));
                }
            }
        }
        // Casos limite: serie constante (MedianaDegenerada), mezcla -0.0/+0.0
        // en mediana y l invalido en ambas envolturas.
        let constante = vec![0.25f64; 32];
        assert_eq!(
            bits_medida(&entrelazamiento_neto_antiguo(
                &constante,
                8,
                ModoBinarizacion::Mediana
            )),
            bits_medida(&entrelazamiento_neto(
                &constante,
                8,
                ModoBinarizacion::Mediana
            ))
        );
        assert_eq!(
            entrelazamiento_neto(&constante, 8, ModoBinarizacion::Mediana),
            Err(EntrelazamientoError::MedianaDegenerada)
        );
        let ceros_mix = [
            -0.2, -0.0, 0.0, -0.0, 0.0, 0.2, -0.1, 0.1, -0.0, 0.0, 0.3, -0.3,
        ];
        for l in [4usize, 8] {
            assert_eq!(
                bits_psi(&estado_empirico_antiguo(
                    &ceros_mix,
                    l,
                    ModoBinarizacion::Mediana
                )),
                bits_psi(&estado_empirico(&ceros_mix, l, ModoBinarizacion::Mediana))
            );
            assert_eq!(
                bits_medida(&entrelazamiento_neto_antiguo(
                    &ceros_mix,
                    l,
                    ModoBinarizacion::Mediana
                )),
                bits_medida(&entrelazamiento_neto(
                    &ceros_mix,
                    l,
                    ModoBinarizacion::Mediana
                ))
            );
        }
        let rets = serie_lcg(64, &mut semilla);
        assert!(entrelazamiento_neto(&rets, 0, ModoBinarizacion::Signo).is_err());
        assert!(entrelazamiento_neto(&rets, 13, ModoBinarizacion::Signo).is_err());
    }

    #[test]
    fn features2_streaming_paridad_lote() {
        // El ring con scratch debe dar la MISMA medida que el batch sobre
        // el mismo contenido: espejo manual de los últimos `capacidad`
        // retornos finitos empujados.
        let mut semilla = 0xAAAA_BBBB_CCCC_DDDDu64;
        let cap = 64usize;
        let mut st = EntrelazamientoStreaming::new(6, ModoBinarizacion::Mediana, cap).unwrap();
        let mut espejo: Vec<f64> = Vec::new();
        for paso in 0..3000usize {
            let u = lcg(&mut semilla);
            let r = match paso % 89 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                _ => {
                    if paso.is_multiple_of(7) {
                        0.5 // empates
                    } else {
                        (u - 0.5) * 0.01
                    }
                }
            };
            st.push(r);
            if r.is_finite() {
                espejo.push(r);
                if espejo.len() > cap {
                    espejo.remove(0);
                }
            }
            if paso.is_multiple_of(13) {
                let m_st = st.medir();
                let m_batch = entrelazamiento_neto(&espejo, 6, ModoBinarizacion::Mediana);
                // `descartados` difiere por diseño (el ring cuenta desde la
                // última medición; el batch cuenta en la ventana): se
                // comparan s, s_nulo, delta y ventanas.
                let clave = |m: &Result<MedidaEntrelazamiento, EntrelazamientoError>| {
                    m.as_ref().ok().map(|x| {
                        (
                            x.s.to_bits(),
                            x.s_nulo.to_bits(),
                            x.delta.to_bits(),
                            x.ventanas,
                        )
                    })
                };
                assert_eq!(
                    clave(&m_st),
                    clave(&m_batch),
                    "paso {paso}: streaming != lote"
                );
            }
        }
    }
}
