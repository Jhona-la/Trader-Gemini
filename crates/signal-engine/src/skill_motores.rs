//! #626 (Ola 47, Qoder) — HABILIDAD PREQUENTIAL POR MOTOR×ESCALA.
//!
//! ## Por qué
//!
//! #623 compone los 11 motores espectrales con pesos IGUALES y #624 puso
//! ese consenso al timón: un motor sistemáticamente equivocado a su escala
//! dominante vota lo mismo que uno sistemáticamente acertado. Es la clase
//! exacta de defecto que D-752 cerró para las ramas del host (cota de
//! Wilson de su propio historial) — ausente en la vía espectral.
//!
//! ## Contrato
//!
//! - Cada maduración de bloque de la escala k puntúa el voto que cada
//!   motor emitió AL ARMARSE ese bloque (snapshot tomado en la maduración
//!   anterior) contra el retorno realizado: IC prequential
//!   E[v·r]/√(E[v²]·E[r²]) con olvido 1/64 y madurez 30 — la MISMA
//!   maquinaria de #594, elevada de escala→motor×escala.
//! - Peso del motor m a la escala k: `PISO + (1−PISO)·ic` si el IC es
//!   maduro Y significativo (umbral #599: 2/√(n−3)); piso de exploración
//!   en el resto. IC negativo ⇒ piso (se castiga, no se vota al revés).
//! - CAUSALIDAD: el voto puntado es el de ARMADO, jamás el del cierre —
//!   un voto cercano al cierre conocería mecánicamente el retorno del
//!   bloque (look-ahead que inflaría el IC).
//! - Arranque en frío: todos al piso ⇒ composición matemáticamente
//!   equivalente a los pesos iguales de #623 (misma decisión, salvo
//!   redondeo FP) — la ponderación SÓLO entra con evidencia madura.

use crate::voto_espectral::{VotoEspectral, ESCALAS_VOTO};
use quantum_arena::evalues::EProceso;
use quantum_arena::temporal_spectrum::MUESTRAS_SKILL_MADURAS;

/// Los 15 motores con `voto_espectral()` de la composición del consenso
/// (11 originales de #623 + trend-runner y RenyiTsallis, AGY P29 +
/// Navier-Stokes Manifold y Feynman Propagator, Ola Ω146).
pub const MOTORES: usize = 15;
/// #663 (G1-1) & Ω146: tamaño de la FAMILIA de e-procesos consultada por la
/// composición del consenso (15 motores × 32 escalas = 480) — alimenta el
/// umbral Bonferroni M/α del gate de Ville.
pub const NUM_PARES_MOTOR_ESCALA: usize = MOTORES * 32;
pub const PISO_EXPLORACION: f64 = 0.15;
const OLVIDO: f64 = 1.0 / 64.0;
const EPS_VOTO: f64 = 1e-9;

pub const MOTOR_SOMBRA: usize = 0;
pub const MOTOR_SOLITON: usize = 1;
pub const MOTOR_SHOCK: usize = 2;
pub const MOTOR_RESONANCIA: usize = 3;
pub const MOTOR_COAXIAL: usize = 4;
pub const MOTOR_HAWKES: usize = 5;
pub const MOTOR_NASH: usize = 6;
pub const MOTOR_FLOW: usize = 7;
pub const MOTOR_PERCEPTRON: usize = 8;
pub const MOTOR_CONFORMAL: usize = 9;
pub const MOTOR_CONFLUENCIA: usize = 10;
pub const MOTOR_TREND_RUNNER: usize = 11;
pub const MOTOR_ENTROPIA: usize = 12;
pub const MOTOR_NAVIER_STOKES: usize = 13;
pub const MOTOR_FEYNMAN: usize = 14;

pub const NOMBRES_MOTORES: [&str; MOTORES] = [
    "sombra",
    "soliton",
    "shock",
    "resonancia",
    "coaxial",
    "hawkes",
    "nash",
    "flow",
    "perceptron",
    "conformal",
    "confluencia",
    "trend_runner",
    "entropia",
    "navier_stokes",
    "feynman",
];

/// Acumuladores EWMA del IC (forma exacta de #594).
#[derive(Clone, Copy)]
struct AcumIc {
    ws: f64,
    wr: f64,
    wsr: f64,
    n: u64,
    /// #661 — E-PROCESO de Ville sobre el signo de voto·retorno: la
    /// significancia anytime-valid que sustituye al umbral fijo. El IC
    /// sigue midiendo la MAGNITUD (para el tamaño del peso); el
    /// e-proceso decide SI hay habilidad (inmune al optional stopping
    /// de la composición por evento). #663 (G1-1) & Ω146: la multiplicidad de
    /// los 15×32=480 pares motor×escala se corrige con el umbral de
    /// familia M/α=9600 en `ic_significativo`.
    e_proceso: EProceso,
}

impl AcumIc {
    fn nuevo() -> Self {
        Self {
            ws: 0.0,
            wr: 0.0,
            wsr: 0.0,
            n: 0,
            e_proceso: EProceso::new(),
        }
    }

    fn observar(&mut self, v: f64, r: f64) {
        // Abstención (v≈0) o dato no finito: sin información de habilidad.
        if !v.is_finite() || !r.is_finite() || v.abs() < EPS_VOTO {
            return;
        }
        let (ws, wr, wsr) = (v * v, r * r, v * r);
        self.ws += (ws - self.ws) * OLVIDO;
        self.wr += (wr - self.wr) * OLVIDO;
        self.wsr += (wsr - self.wsr) * OLVIDO;
        self.n = self.n.saturating_add(1);
        // #661: la misma observación alimenta el e-proceso.
        self.e_proceso.observar(v, r);
    }

    /// IC maduro y SIGNIFICATIVO (umbral #599 contra el sesgo de
    /// selección de ruido). `None` ⇒ el llamador usa el piso.
    /// Ola 48/H5: el umbral se calcula con el N EFECTIVO del EWMA (128),
    /// no con n crudo — en sesiones largas n→∞ haría el umbral →0 y
    /// admitiría ruido como habilidad.
    fn ic_significativo(&self) -> Option<f64> {
        if self.n < MUESTRAS_SKILL_MADURAS {
            return None;
        }
        // #661 — Ville REPLAZA el umbral fijo de Fisher: el e-proceso es
        // anytime-valid (cualquier número de consultas). #663 (G1-1) & Ω146:
        // la composición consulta 15 motores × 32 escalas = 480
        // e-procesos — umbral de FAMILIA M/α = 9600 (Bonferroni), no
        // el 20 por proceso: en ruido el máximo de 480 procesos con
        // umbral 20 cruza casi seguro.
        if !self.e_proceso.significativo_familia(NUM_PARES_MOTOR_ESCALA) {
            return None;
        }
        let den = self.ws * self.wr;
        if !den.is_finite() || den <= 0.0 {
            return None;
        }
        let ic = self.wsr / den.sqrt();
        if ic.is_finite() && ic > 0.0 {
            Some(ic)
        } else {
            None
        }
    }
}

/// Habilidad prequential de los MOTORES votantes por escala, por moneda.
#[derive(Clone)]
pub struct SkillMotores {
    acum: [[AcumIc; ESCALAS_VOTO]; MOTORES],
    /// Voto de cada motor a cada escala AL ARMARSE el bloque en curso.
    voto_armado: [[f64; ESCALAS_VOTO]; MOTORES],
    /// ts del último bloque procesado por escala (dedup: el accesor del
    /// espectro devuelve SIEMPRE el último maduro, no un evento).
    ts_procesado: [u64; ESCALAS_VOTO],
    /// Ola 48/H6 — ts del último RE-ARME por escala: el score ocurre al
    /// cierre (camino general), el re-arme con votos frescos en el
    /// siguiente depth. Dedup independiente del de score.
    ts_rearmado: [u64; ESCALAS_VOTO],
    /// #659 (F1-C4) — snapshot del ÚLTIMO depth por escala: es el voto
    /// CAUSAL para armar el bloque que nazca después — el voto del re-arme
    /// diferido (t_d) contenía información de la propia ventana del bloque
    /// nuevo e inflaba el IC.
    voto_ultimo_depth: [[f64; ESCALAS_VOTO]; MOTORES],
    /// F1-124: Matriz de pesos [motor][escala] precomputada y cacheada.
    /// Se actualiza únicamente cuando un bloque madura (`observar_maduracion*`),
    /// eliminando 480 evaluaciones de IC (con mul, sqrt, div) por evento depth.
    cached_pesos: [[f64; ESCALAS_VOTO]; MOTORES],
    /// F1-124: Diagnóstico de banda precomputado (pares > piso, peso máximo).
    cached_diagnostico: (usize, f64),
}

impl Default for SkillMotores {
    fn default() -> Self {
        Self::new()
    }
}

impl SkillMotores {
    pub fn new() -> Self {
        Self {
            acum: [[AcumIc::nuevo(); ESCALAS_VOTO]; MOTORES],
            voto_armado: [[0.0; ESCALAS_VOTO]; MOTORES],
            ts_procesado: [0; ESCALAS_VOTO],
            ts_rearmado: [0; ESCALAS_VOTO],
            voto_ultimo_depth: [[0.0; ESCALAS_VOTO]; MOTORES],
            cached_pesos: [[PISO_EXPLORACION; ESCALAS_VOTO]; MOTORES],
            cached_diagnostico: (0, PISO_EXPLORACION),
        }
    }

    #[inline]
    fn actualizar_cache_escala(&mut self, escala: usize) {
        if escala >= ESCALAS_VOTO {
            return;
        }
        for m in 0..MOTORES {
            self.cached_pesos[m][escala] = self.peso(m, escala);
        }
        let mut sobresalientes = 0usize;
        let mut pmax = PISO_EXPLORACION;
        for fila in &self.acum {
            for a in fila {
                if let Some(ic) = a.ic_significativo() {
                    sobresalientes += 1;
                    let p = PISO_EXPLORACION + (1.0 - PISO_EXPLORACION) * ic.clamp(0.0, 1.0);
                    pmax = pmax.max(p);
                }
            }
        }
        self.cached_diagnostico = (sobresalientes, pmax);
    }

    /// Maduró el bloque de `escala` (cerró en `ts` con retorno `r`):
    /// puntúa los votos de ARMADO de cada motor y re-snapshot con los
    /// votos actuales (el voto del bloque NUEVO que acaba de armarse).
    /// Dedup por ts: la misma maduración observada dos veces no puntúa.
    #[inline]
    pub fn observar_maduracion(
        &mut self,
        escala: usize,
        ts: u64,
        r: f64,
        votos_actuales: &[VotoEspectral],
    ) {
        if escala >= ESCALAS_VOTO || ts <= self.ts_procesado[escala] {
            return;
        }
        self.ts_procesado[escala] = ts;
        for m in 0..MOTORES {
            self.acum[m][escala].observar(self.voto_armado[m][escala], r);
            if let Some(v) = votos_actuales.get(m) {
                self.voto_armado[m][escala] = v.en_escala(escala);
            }
        }
        self.actualizar_cache_escala(escala);
        // #659: el re-arme INLINE de este camino es causal (votos al ts
        // exacto del nacimiento) — marca el dedup para que el re-arme
        // diferido del siguiente depth NO lo pise con un snapshot viejo.
        self.ts_rearmado[escala] = ts;
    }

    /// Ola 48/H6 — puntúa la maduración SIN re-armar: para el camino de
    /// trades, donde no se computan votos frescos (el re-arme ocurre en
    /// el siguiente depth). Así el bloque que cierra entre depths se
    /// puntúa a tiempo contra el voto con el que NACIÓ, en vez de
    /// esperar al siguiente evento de libro.
    #[inline]
    pub fn observar_maduracion_sin_rearmar(&mut self, escala: usize, ts: u64, r: f64) {
        if escala >= ESCALAS_VOTO || ts <= self.ts_procesado[escala] {
            return;
        }
        self.ts_procesado[escala] = ts;
        for m in 0..MOTORES {
            self.acum[m][escala].observar(self.voto_armado[m][escala], r);
        }
        self.actualizar_cache_escala(escala);
    }

    /// Ola 48/H6 — RE-ARME (camino depth): si un bloque cerró desde el
    /// último re-arme, el snapshot de armado pasa a ser el voto con el que
    /// NACE el bloque nuevo. #659 (F1-C4): ese voto es el snapshot del
    /// ÚLTIMO DEPTH ANTERIOR al cierre (causal) — antes se usaba el voto
    /// del propio depth del re-arme (t_d), que arrastra información de la
    /// ventana del bloque nuevo e infla el IC. El snapshot se actualiza
    /// SIEMPRE al final: es el candidato para el próximo nacimiento.
    #[inline]
    pub fn re_amar_con_votos(&mut self, escala: usize, votos_actuales: &[VotoEspectral]) {
        if escala >= ESCALAS_VOTO {
            return;
        }
        if self.ts_procesado[escala] > self.ts_rearmado[escala] {
            self.ts_rearmado[escala] = self.ts_procesado[escala];
            for m in 0..MOTORES {
                self.voto_armado[m][escala] = self.voto_ultimo_depth[m][escala];
            }
        }
        for m in 0..MOTORES {
            if let Some(v) = votos_actuales.get(m) {
                self.voto_ultimo_depth[m][escala] = v.en_escala(escala);
            }
        }
    }

    /// Peso del motor `m` a la escala `k`: piso + evidencia significativa.
    #[inline]
    pub fn peso(&self, m: usize, k: usize) -> f64 {
        match self.acum.get(m).and_then(|fila| fila.get(k)) {
            Some(a) => match a.ic_significativo() {
                Some(ic) => PISO_EXPLORACION + (1.0 - PISO_EXPLORACION) * ic.clamp(0.0, 1.0),
                None => PISO_EXPLORACION,
            },
            None => PISO_EXPLORACION,
        }
    }

    /// Matriz completa de pesos [motor][escala] para la composición.
    /// F1-124: Retorno O(1) de matriz cacheada, eliminando 480 evaluaciones
    /// de IC (con mul, sqrt, div) por evento depth.
    #[inline]
    pub fn pesos(&self) -> [[f64; ESCALAS_VOTO]; MOTORES] {
        self.cached_pesos
    }

    /// DEPTH2/P1 — consenso con gate de observabilidad de banda leyendo
    /// `cached_pesos` por referencia: sin la copia de la matriz de 3840 B
    /// de `pesos()` ni la pasada de gate separada que la mutaba. Devuelve
    /// `(consenso, excluidas_rapidas, excluidas_lentas)`; bit a bit
    /// equivalente a `pesos()` + `aplicar_gate_observabilidad_banda` +
    /// `VotoEspectral::consenso_por_escala`.
    #[inline]
    pub fn consenso_gateado(
        &self,
        votos: &[VotoEspectral],
        resolucion_efectiva_ms: f64,
        tau_max_observable_ms: f64,
    ) -> (VotoEspectral, usize, usize) {
        VotoEspectral::consenso_por_escala_gateado(
            votos,
            &self.cached_pesos,
            resolucion_efectiva_ms,
            tau_max_observable_ms,
        )
    }

    /// Diagnóstico de banda: (pares motor×escala por encima del piso,
    /// peso máximo observado). Telemetría de adopción para el forense.
    /// F1-124: Retorno O(1) de tupla cacheada sin recorrer 480 pares en cada tick.
    #[inline]
    pub fn diagnostico_banda(&self) -> (usize, f64) {
        self.cached_diagnostico
    }
}

/// Ola 48/H3 — TTL del veredicto espectral: sin depth fresco por más de
/// UN período de la escala dominante (mínimo 30 s), el dominante caduca y
/// cae a 0 — el último valor no-cero no puede pisar el veredicto escalar
/// indefinidamente si el stream de depth cae.
#[inline]
pub fn ttl_consenso_ms(tau_dominante_ms: f64) -> u64 {
    if tau_dominante_ms.is_finite() && tau_dominante_ms > 0.0 {
        tau_dominante_ms
            .min(quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS)
            .max(quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS) as u64
    } else {
        quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS as u64
    }
}

/// Ola 48/H1 — GATE DE OBSERVABILIDAD (D-742/CL-32) sobre la matriz de
/// pesos: las escalas con τ por DEBAJO de la resolución efectiva (su
/// masa es copia del último evento, no información) votan con peso 0 en
/// TODOS los motores. La composición resultante vale 0 en esas escalas
/// (Σw=0) y `dominante()` las salta — el consenso deja de poder ser
/// ruido de un tick a una τ sin físico. Devuelve las escalas excluidas.
#[inline]
pub fn aplicar_gate_observabilidad(
    pesos: &mut [[f64; ESCALAS_VOTO]; MOTORES],
    resolucion_efectiva_ms: f64,
) -> usize {
    if !resolucion_efectiva_ms.is_finite() || resolucion_efectiva_ms <= 0.0 {
        return 0;
    }
    let mut excluidas = 0usize;
    for k in 0..ESCALAS_VOTO {
        if (quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k] as f64)
            < resolucion_efectiva_ms
        {
            excluidas += 1;
            for fila in pesos.iter_mut() {
                fila[k] = 0.0;
            }
        }
    }
    excluidas
}

/// F1-018 (Ola Ω150): Gate de observabilidad bilateral simétrico `[resolucion_efectiva_ms, tau_max_observable_ms]`.
/// Excluye tanto las escalas sub-resolución (`τ_k < resolucion_efectiva_ms`) como las escalas
/// ultra-lentas no observadas o fuera de la banda operativa (`τ_k > tau_max_observable_ms`),
/// devolviendo `(excluidas_rapidas, excluidas_lentas)`.
#[inline]
pub fn aplicar_gate_observabilidad_banda(
    pesos: &mut [[f64; ESCALAS_VOTO]; MOTORES],
    resolucion_efectiva_ms: f64,
    tau_max_observable_ms: f64,
) -> (usize, usize) {
    let excluidas_rapidas = aplicar_gate_observabilidad(pesos, resolucion_efectiva_ms);
    if !tau_max_observable_ms.is_finite() || tau_max_observable_ms <= 0.0 {
        return (excluidas_rapidas, 0);
    }
    let mut excluidas_lentas = 0usize;
    for k in 0..ESCALAS_VOTO {
        if (quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k] as f64)
            > tau_max_observable_ms
        {
            excluidas_lentas += 1;
            for fila in pesos.iter_mut() {
                fila[k] = 0.0;
            }
        }
    }
    (excluidas_rapidas, excluidas_lentas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voto_espectral::VotoEspectral;

    fn votos_constantes(v: f64) -> Vec<VotoEspectral> {
        (0..MOTORES).map(|_| VotoEspectral::desde_escalar(v)).collect()
    }

    fn madurar(sm: &mut SkillMotores, escala: usize, ts: u64, r: f64, v: f64) {
        sm.observar_maduracion(escala, ts, r, &votos_constantes(v));
    }

    /// En frío (sin maduraciones) todos los pesos al piso y la composición
    /// por escala es matemáticamente la de pesos iguales (#623).
    #[test]
    fn qo_626_frio_equivalente_a_pesos_iguales() {
        let sm = SkillMotores::new();
        let w = sm.pesos();
        assert_eq!(w[0][0], PISO_EXPLORACION);
        assert_eq!(w[10][31], PISO_EXPLORACION);
        assert_eq!(w[14][31], PISO_EXPLORACION);

        let votos = votos_constantes(0.6);
        let a = VotoEspectral::consenso(&votos, &[1.0; MOTORES]);
        let b = VotoEspectral::consenso_por_escala(&votos, &w);
        for k in 0..ESCALAS_VOTO {
            assert!(
                (a.en_escala(k) - b.en_escala(k)).abs() < 1e-12,
                "escala {k}: {} vs {}",
                a.en_escala(k),
                b.en_escala(k)
            );
        }
    }

    /// CAUSALIDAD: el voto puntado es el de ARMADO. Un motor que votó +1 al
    /// armarse y −1 al cierre puntúa POSITIVO contra un retorno positivo.
    #[test]
    fn qo_626_puntua_el_voto_de_armado_no_el_de_cierre() {
        let mut sm = SkillMotores::new();
        // Bloque 1 arma con voto +1 (la maduración inicial snapshot-ea).
        madurar(&mut sm, 19, 1_000, 0.0, 1.0);
        // El voto CAMBIA a −1 durante el bloque; el bloque cierra +r.
        madurar(&mut sm, 19, 2_000, 0.05, -1.0);
        // Con votos constantes por maduración, el IC refleja v_armado·r:
        // el +1 armado del bloque 2 fue puntuado con r=+0.05.
        let w = sm.pesos();
        // Aún inmaduro (n=2): piso.
        assert_eq!(w[0][19], PISO_EXPLORACION);
        // Maduramos bloques alineados: armado +1, retorno +0.05 constante.
        // #663 (G1-1) & Ω146: el gate de Ville ahora es de FAMILIA M/α=9600
        // (480 pares) — 1.1^97 ≈ 10334 cruza; el bucle acumula n=100.
        for i in 3..=100u64 {
            madurar(&mut sm, 19, i * 1_000, 0.05, 1.0);
        }
        let w = sm.pesos();
        assert!(
            w[0][19] > PISO_EXPLORACION + 1e-6,
            "evidencia alineada debe subir el peso: {}",
            w[0][19]
        );
    }

    /// Anti-alineado: votos de armado contrarios al retorno ⇒ piso
    /// (castigo, nunca voto invertido).
    #[test]
    fn qo_626_antialineado_se_queda_en_el_piso() {
        let mut sm = SkillMotores::new();
        madurar(&mut sm, 5, 1_000, 0.0, -1.0);
        for i in 2..40u64 {
            madurar(&mut sm, 5, i * 1_000, 0.05, -1.0);
        }
        assert_eq!(sm.peso(0, 5), PISO_EXPLORACION);
        assert_eq!(sm.diagnostico_banda(), (0, PISO_EXPLORACION));
    }

    /// Dedup por ts: la misma maduración observada dos veces puntúa UNA.
    #[test]
    fn qo_626_dedup_por_ts() {
        let mut sm = SkillMotores::new();
        madurar(&mut sm, 7, 1_000, 0.0, 1.0);
        for _ in 0..5 {
            // Mismo ts: no re-puntúa ni re-snapshot-ea.
            madurar(&mut sm, 7, 2_000, 0.05, 0.9);
        }
        madurar(&mut sm, 7, 3_000, 0.05, 1.0);
        // La 1ª maduración puntúa abstención (armado 0 ⇒ no cuenta); la
        // 2ª puntúa el armado +1; las 4 repeticiones dedupeadas; la 3ª
        // puntúa el armado 0.9. n = 2, no 7.
        let n = sm.acum[0][7].n;
        assert_eq!(n, 2, "dedup por ts falló: n={n}");
    }

    /// Significancia #599: maduro pero BAJO el umbral sigue en piso; la
    /// abstención (v≈0) no infla n.
    #[test]
    fn qo_626_abstencion_no_cuenta_muestra() {
        let mut sm = SkillMotores::new();
        // Voto ~0 al armarse: sin información, n no crece.
        madurar(&mut sm, 3, 1_000, 0.0, 0.0);
        for i in 2..40u64 {
            madurar(&mut sm, 3, i * 1_000, 0.05, 0.0);
        }
        assert_eq!(sm.acum[0][3].n, 0);
        assert_eq!(sm.peso(0, 3), PISO_EXPLORACION);
    }

    /// Ola 48/H5 — sesiones largas: el umbral se ancla al N EFECTIVO del
    /// EWMA (≈128), no al conteo crudo. Una señal con IC≈0.05 (ruido
    /// leve sobre retornos ±) NO gana peso aunque n sea enorme — con el
    /// umbral viejo (2/√n → 0) la habría admitido como habilidad.
    #[test]
    fn qo_648_umbral_anclado_al_n_efectivo() {
        let mut sm = SkillMotores::new();
        // v=+1 constante; retornos alternantes +0.02/−0.018:
        // E[r]=0.001, E[r²]≈3.62e-4 ⇒ IC≈0.0526 — bajo el umbral
        // efectivo 2/√125≈0.179, SOBRE el umbral con n crudo (n=5000 ⇒
        // 0.028).
        madurar(&mut sm, 9, 1_000, 0.0, 1.0);
        for i in 2..5000u64 {
            let r = if i % 2 == 0 { 0.02 } else { -0.018 };
            madurar(&mut sm, 9, i * 1_000, r, 1.0);
        }
        assert!(sm.acum[0][9].n > 4000, "n={}", sm.acum[0][9].n);
        assert_eq!(
            sm.peso(0, 9),
            PISO_EXPLORACION,
            "IC≈0.05 debe quedar en piso con umbral efectivo"
        );
        // Control: la MISMA maquinaria sí premia evidencia fuerte.
        let mut fuerte = SkillMotores::new();
        madurar(&mut fuerte, 9, 1_000, 0.0, 1.0);
        for i in 2..200u64 {
            madurar(&mut fuerte, 9, i * 1_000, 0.05, 1.0);
        }
        assert!(fuerte.peso(0, 9) > PISO_EXPLORACION + 1e-6);
    }

    /// Ola 48/H6 — el score sin re-armar puntúa el voto de ARMADO y NO
    /// toca el snapshot: un trade-event intermedio no corrompe el armado.
    #[test]
    fn qo_648_score_sin_rearmar_y_rearme() {
        let mut sm = SkillMotores::new();
        madurar(&mut sm, 4, 1_000, 0.0, 0.7); // arma con 0.7
        // depth d1: el snapshot del último depth pasa a +0.9.
        sm.re_amar_con_votos(4, &votos_constantes(0.9));
        // El bloque cierra en un TRADE: score sin re-armar (arma sigue 0.7).
        sm.observar_maduracion_sin_rearmar(4, 2_000, 0.05);
        assert_eq!(sm.acum[0][4].n, 1);
        // depth d2 con voto −0.3 DESPUÉS del nacimiento del bloque nuevo:
        // #659 (F1-C4) — el re-arme usa el snapshot PREVIO (+0.9), no el
        // voto fresco de t_d (contenía información de la ventana del
        // bloque nuevo — look-ahead que inflaba el IC).
        sm.re_amar_con_votos(4, &votos_constantes(-0.3));
        assert_eq!(sm.acum[0][4].n, 1, "el re-arme no debe puntuar");
        assert_eq!(sm.voto_armado[0][4], 0.9, "arma con el último depth ANTERIOR al nacimiento");
        assert_eq!(sm.voto_ultimo_depth[0][4], -0.3, "el snapshot ya prepara el próximo armado");
        // El siguiente cierre puntúa el ARMADO +0.9 contra su retorno.
        sm.observar_maduracion_sin_rearmar(4, 3_000, -0.05);
        assert_eq!(sm.acum[0][4].n, 2);
        // El cierre en 3_000 dejó maduración pendiente: este depth re-arma
        // el bloque nacido en 3_000 con el snapshot previo (−0.3) y deja
        // el snapshot listo para el próximo (0.4).
        sm.re_amar_con_votos(4, &votos_constantes(0.4));
        assert_eq!(sm.voto_armado[0][4], -0.3, "arma con el último depth previo al nacimiento");
        assert_eq!(sm.voto_ultimo_depth[0][4], 0.4);
        // Sin maduración nueva: no-op de armado.
        sm.re_amar_con_votos(4, &votos_constantes(0.5));
        assert_eq!(sm.voto_armado[0][4], -0.3, "sin maduración nueva el armado no cambia");
    }

    /// Ola 48/H3 — TTL: piso 30 s, escala dominante cuando es mayor.
    #[test]
    fn qo_648_ttl_consenso() {
        assert_eq!(ttl_consenso_ms(0.0), 30_000);
        assert_eq!(ttl_consenso_ms(f64::NAN), 30_000);
        assert_eq!(ttl_consenso_ms(5_000.0), 30_000);
        assert_eq!(ttl_consenso_ms(600_000.0), 600_000);
        assert_eq!(ttl_consenso_ms(43_200_000.0), 43_200_000);
    }

    /// Ola 48/H1 — gate de observabilidad: escalas bajo la resolución
    /// efectiva quedan a peso 0 (la composición vale 0 ahí y el
    /// dominante las salta); las observables conservan su peso.
    #[test]
    fn qo_648_gate_observabilidad() {
        let sm = SkillMotores::new();
        let mut w = sm.pesos();
        // Resolución 30 s: excluye toda escala con τ_k < 30 s (la malla
        // es 4^k ms desde 1 ms), conserva las observables.
        let excluidas = aplicar_gate_observabilidad(&mut w, 30_000.0);
        assert!(excluidas > 0 && excluidas < ESCALAS_VOTO);
        for fila in &w {
            for k in 0..excluidas {
                assert_eq!(fila[k], 0.0, "escala {k} debe quedar a 0");
            }
            assert!(fila[excluidas] > 0.0, "la primera observable conserva peso");
        }
        // La composición con la columna a 0 vota 0 en esa escala.
        let votos = votos_constantes(0.9);
        let c = VotoEspectral::consenso_por_escala(&votos, &w);
        assert_eq!(c.en_escala(0), 0.0);
        assert!((c.en_escala(excluidas) - 0.9).abs() < 1e-12);
        // Resolución inválida ⇒ sin cambios.
        let mut w2 = sm.pesos();
        assert_eq!(aplicar_gate_observabilidad(&mut w2, f64::NAN), 0);
        assert_eq!(w2[0][0], PISO_EXPLORACION);
    }

    #[test]
    fn f1_018_gate_observabilidad_banda_simetrica() {
        let sm = SkillMotores::new();
        let mut w = sm.pesos();
        let (excl_rapidas, excl_lentas) = aplicar_gate_observabilidad_banda(
            &mut w,
            quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS,
            quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS,
        );
        assert_eq!(excl_rapidas, 18, "k=0..17 tienen τ_k < 30 s");
        assert_eq!(excl_lentas, 9, "k=23..31 tienen τ_k > 12 h");
        for fila in &w {
            for k in 0..18 {
                assert_eq!(fila[k], 0.0);
            }
            for k in 18..=22 {
                assert!(fila[k] > 0.0, "escala operativa {k} conserva su peso");
            }
            for k in 23..ESCALAS_VOTO {
                assert_eq!(fila[k], 0.0, "escala ultra-lenta {k} queda a 0");
            }
        }
    }

    /// DEPTH2/P1 — la ruta nueva reproduce BIT A BIT la ruta vieja:
    /// copia literal de `pesos()` por valor + `aplicar_gate_observabilidad_banda`
    /// y `VotoEspectral::consenso_por_escala` frente a
    /// `VotoEspectral::consenso_por_escala_gateado` (matriz arbitraria) y a
    /// `SkillMotores::consenso_gateado` (matriz cacheada real). 32 escalas
    /// por `to_bits` (NaN y -0.0 incluidos) y ambos contadores, sobre
    /// al menos 2000 casos de un LCG fijo que cubren NaN, -0.0, +-inf en votos y
    /// pesos, pesos 0.0 y negativos, banda vacía, banda completa y
    /// resolucion/tau exactamente en los bordes de la malla.
    #[test]
    fn depth2_consenso_bit_a_bit_contra_antiguo() {
        fn lcg_next(state: &mut u64) -> u64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *state >> 11
        }

        fn f64_lcg(state: &mut u64) -> f64 {
            let x = lcg_next(state);
            match x % 8 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::NAN,
                3 => f64::INFINITY,
                4 => f64::NEG_INFINITY,
                5 => ((x >> 8) as f64 / 9007199254740992.0) * 2.0 - 1.0,
                6 => ((x >> 8) as f64 / 9007199254740992.0) * 2.0e6 - 1.0e6,
                _ => (x >> 8) as f64 / 9007199254740992.0,
            }
        }

        fn borde_o_caso(state: &mut u64) -> f64 {
            match lcg_next(state) % 6 {
                0 => f64::NAN,
                1 => 0.0,
                2 => -1.0,
                3 => f64::INFINITY,
                // Exactamente una tau de la malla: el gate usa < y >
                // estrictos, así que el borde NO excluye.
                4 => {
                    quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS
                        [(lcg_next(state) % 32) as usize]
                }
                _ => f64_lcg(state) * 200_000.0,
            }
        }

        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut desajustes = 0usize;
        let mut desacuerdos_sm = 0usize;
        let sm = SkillMotores::new();

        for _ in 0..2_000u64 {
            let res = borde_o_caso(&mut state);
            let tau = borde_o_caso(&mut state);

            let mut votos = [VotoEspectral::default(); MOTORES];
            let mut pesos = [[0.0f64; ESCALAS_VOTO]; MOTORES];
            for (m, fila_p) in pesos.iter_mut().enumerate() {
                for slot in fila_p.iter_mut() {
                    *slot = f64_lcg(&mut state);
                }
                let mut arr = [0.0f64; ESCALAS_VOTO];
                for slot in arr.iter_mut() {
                    *slot = f64_lcg(&mut state);
                }
                votos[m] = VotoEspectral::desde_crudo_test(arr);
            }

            // Ruta VIEJA literal: copia de la matriz + gate mutante +
            // consenso por escala.
            let mut w_viejo = pesos;
            let (ei_v, es_v) = aplicar_gate_observabilidad_banda(&mut w_viejo, res, tau);
            let viejo = VotoEspectral::consenso_por_escala(&votos, &w_viejo);
            let (nuevo, ei_n, es_n) =
                VotoEspectral::consenso_por_escala_gateado(&votos, &pesos, res, tau);

            if ei_v != ei_n || es_v != es_n {
                desajustes += 1;
            }
            for k in 0..ESCALAS_VOTO {
                if viejo.en_escala(k).to_bits() != nuevo.en_escala(k).to_bits() {
                    desajustes += 1;
                }
            }

            // Ruta vieja con la matriz cacheada real de SkillMotores.
            let mut w_sm = sm.pesos();
            let (ei_s, es_s) = aplicar_gate_observabilidad_banda(&mut w_sm, res, tau);
            let viejo_sm = VotoEspectral::consenso_por_escala(&votos, &w_sm);
            let (nuevo_sm, ri_s, rs_s) = sm.consenso_gateado(&votos, res, tau);

            if ei_s != ri_s || es_s != rs_s {
                desacuerdos_sm += 1;
            }
            for k in 0..ESCALAS_VOTO {
                if viejo_sm.en_escala(k).to_bits() != nuevo_sm.en_escala(k).to_bits() {
                    desacuerdos_sm += 1;
                }
            }
        }

        assert_eq!(desajustes, 0, "matriz arbitraria diverge de la ruta vieja");
        assert_eq!(
            desacuerdos_sm, 0,
            "consenso_gateado diverge de pesos()+gate+consenso_por_escala"
        );
    }
}
