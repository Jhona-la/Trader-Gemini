//! #591 — PROYECCIÓN ESPECTRAL TEMPORAL.
//!
//! El espectro temporal de 32 escalas vive en el núcleo; hasta esta ola el
//! motor de señales jamás lo leía (cero claves espectrales en el registro):
//! los motores votaban sobre micro-features del tick sin ninguna lectura del
//! estado espectral del mercado. El núcleo publica ahora tres proyecciones
//! sobre la masa canónica (`pesos_espectrales`, que integra la observación
//! D-742 y la resolución CL-32):
//!
//!  · `espectral_senal_proyectada` ∈ [-1,1] — consenso de momentum ponderado
//!    por energía: Σ w_k·s_k / Σ w_k.
//!  · `espectral_concentracion` ∈ [0,1] — 1 − razón de participación:
//!    1 = un modo domina (señal limpia), 0 = masa difusa (ruido blanco).
//!  · `espectral_masa_resuelta` ∈ [0,1] — fracción del peso bruto que
//!    sobrevivió a observación+resolución.
//!
//! El voto del motor es `señal · concentración`, con ABSTENCIÓN (0.0) cuando
//! la masa resuelta no alcanza para opinar: un espectro sin observar no
//! proyecta conocimiento (D-742). La concentración amortigua el voto en
//! espectros difusos — la dirección proyectada de un ruido blanco no es
//! información, es su media.

use omniscient_registry::OmniscientRegistry;
use std::sync::Arc;
use strategy_core::QuantumStrategy;

/// Masa resuelta mínima canónica por debajo de la cual la proyección se abstiene.
pub const DEFAULT_MASA_MINIMA_PARA_OPINAR: f64 = 0.20;
/// Masa resuelta a partir de la cual la proyección opina con 100% de fuerza.
pub const DEFAULT_MASA_PLENA_PARA_OPINAR: f64 = 0.35;

/// Parámetros de modulación continua para la proyección espectral temporal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProyeccionEspectralParams {
    /// Masa resuelta mínima por debajo de la cual el peso de la proyección es exactamente 0.0.
    pub masa_minima: f64,
    /// Masa resuelta plena a partir de la cual la proyección opina con 100% de fuerza.
    pub masa_plena: f64,
}

impl Default for ProyeccionEspectralParams {
    fn default() -> Self {
        Self {
            masa_minima: DEFAULT_MASA_MINIMA_PARA_OPINAR,
            masa_plena: DEFAULT_MASA_PLENA_PARA_OPINAR,
        }
    }
}

impl ProyeccionEspectralParams {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.masa_minima.is_finite() || !self.masa_plena.is_finite() {
            return Err("ProyeccionEspectralParams: valores no finitos");
        }
        if self.masa_minima < 0.0 || self.masa_minima >= self.masa_plena || self.masa_plena > 1.0 {
            return Err("ProyeccionEspectralParams: cotas inválidas (0.0 <= masa_minima < masa_plena <= 1.0)");
        }
        Ok(())
    }

    /// Factor de peso de modulación continua C^1 en [0, 1] según la masa observada.
    #[inline]
    pub fn compute_weight(&self, masa: f64) -> f64 {
        if !masa.is_finite() || masa <= self.masa_minima {
            return 0.0;
        }
        if masa >= self.masa_plena {
            return 1.0;
        }
        let t = ((masa - self.masa_minima) / (self.masa_plena - self.masa_minima)).clamp(0.0, 1.0);
        // Polinomio cúbico Hermite C^1 (smoothstep): 3t^2 - 2t^3
        t * t * (3.0 - 2.0 * t)
    }
}

#[derive(Clone)]
pub struct ProyeccionEspectralEngine {
    registry: Option<Arc<OmniscientRegistry>>,
    params: ProyeccionEspectralParams,
}

impl Default for ProyeccionEspectralEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ProyeccionEspectralEngine {
    pub fn new() -> Self {
        Self {
            registry: None,
            params: ProyeccionEspectralParams::default(),
        }
    }

    pub fn with_params(params: ProyeccionEspectralParams) -> Self {
        let safe_params = if params.validate().is_ok() {
            params
        } else {
            ProyeccionEspectralParams::default()
        };
        Self {
            registry: None,
            params: safe_params,
        }
    }

    pub fn update_params(&mut self, params: ProyeccionEspectralParams) {
        if params.validate().is_ok() {
            self.params = params;
        }
    }

    pub fn params(&self) -> &ProyeccionEspectralParams {
        &self.params
    }

    #[cfg(test)]
    fn lee(&self, coin_id: usize, symbol: &str, clave: &str) -> Option<f64> {
        let r = self.registry.as_ref()?;
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        r.get_scoped_parameter(sym_opt, Some(coin_id), clave, "ProyeccionEspectralEngine")
            .map(|p| p.get_value())
    }

    /// TENSOR3: mismo contrato que `lee` (Option<f64> crudo, Some(NaN)
    /// conservado, mismo orden de ambitos) pero sin clonar el Arc en caliente.
    /// La copia `evaluate_for_coin_antiguo` de las pruebas sigue usando `lee`.
    fn lee_raw(&self, coin_id: usize, symbol: &str, clave: &str) -> Option<f64> {
        let r = self.registry.as_ref()?;
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        r.get_scoped_parameter_value(sym_opt, Some(coin_id), clave, false)
    }
}

impl QuantumStrategy for ProyeccionEspectralEngine {
    fn name(&self) -> &str {
        "ProyeccionEspectralEngine"
    }

    fn init(&mut self, registry: Arc<OmniscientRegistry>) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }

    /// Sin contexto de moneda no hay lectura honesta: las proyecciones son
    /// per-moneda y una lectura global mezclaría símbolos.
    fn evaluate(&self) -> f64 {
        0.0
    }

    /// F1-123 (Fable / Ola Ω153): Operabilidad explícita per-moneda.
    /// Un espectro sin masa o con masa inferior a masa_minima no proyecta conocimiento
    /// físico observable. Si falta la clave o el peso modulador es 0.0, el motor no es
    /// operable y devuelve false, impidiendo que una abstención estructural entre a n_fuentes
    /// y diluya artificialmente el promedio del ensamble (paridad con Ola Ω145).
    fn is_operable_for_coin(&self, coin_id: usize, symbol: &str) -> bool {
        let Some(masa) = self.lee_raw(coin_id, symbol, "espectral_masa_resuelta") else {
            return false;
        };
        // F1-124: Uso directo de self.params (erradicadas sondas inertes de masa_minima/plena sin escritor)
        self.params.compute_weight(masa) > 0.0
    }

    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
        self.evaluate_operable_for_coin(coin_id, symbol).0
    }

    // TENSOR2 (Propuesta 1): una sola pasada reutiliza `espectral_masa_resuelta`
    // y su peso modulador entre voto y operabilidad (mismo tick, sin
    // escrituras al registro entre medias).
    fn evaluate_operable_for_coin(&self, coin_id: usize, symbol: &str) -> (f64, bool) {
        let Some(masa) = self.lee_raw(coin_id, symbol, "espectral_masa_resuelta") else {
            return (0.0, false);
        };

        // F1-124: Uso directo de self.params (erradicadas sondas inertes de masa_minima/plena sin escritor)
        let weight = self.params.compute_weight(masa);
        if weight <= 0.0 {
            return (0.0, false);
        }

        let (Some(senal), Some(conc)) = (
            self.lee_raw(coin_id, symbol, "espectral_senal_proyectada"),
            self.lee_raw(coin_id, symbol, "espectral_concentracion"),
        ) else {
            return (0.0, true);
        };
        if !senal.is_finite() || !conc.is_finite() {
            return (0.0, true);
        }
        (
            (senal * conc.clamp(0.0, 1.0) * weight).clamp(-1.0, 1.0),
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn motor(registry: Arc<OmniscientRegistry>) -> ProyeccionEspectralEngine {
        let mut e = ProyeccionEspectralEngine::new();
        assert!(e.init(registry).is_ok());
        e
    }

    #[test]
    fn proyecta_con_concentracion_y_abstiene_en_masa_baja() {
        let r = Arc::new(OmniscientRegistry::new());
        r.set("espectral_senal_proyectada", 0.6);
        r.set("espectral_concentracion", 0.8);
        r.set("espectral_masa_resuelta", 0.9);
        let e = motor(r);
        let v = e.evaluate_for_coin(0, "BTCUSDT");
        assert!((v - 0.48).abs() < 1e-9, "0.6·0.8 = 0.48, obtuve {v}");
    }

    #[test]
    fn espectro_sin_resolver_no_opina() {
        let r = Arc::new(OmniscientRegistry::new());
        r.set("espectral_senal_proyectada", 0.9);
        r.set("espectral_concentracion", 0.9);
        r.set("espectral_masa_resuelta", 0.10);
        let e = motor(r);
        assert_eq!(
            e.evaluate_for_coin(0, "BTCUSDT"),
            0.0,
            "masa 0.10 < 0.25: la proyección de escalas sin observar no es conocimiento"
        );
    }

    #[test]
    fn sin_telemetria_espectral_abstiene() {
        let e = motor(Arc::new(OmniscientRegistry::new()));
        assert_eq!(e.evaluate_for_coin(0, "BTCUSDT"), 0.0);
        assert!(
            !e.is_operable_for_coin(0, "BTCUSDT"),
            "sin datos no debe ser operable"
        );
    }

    #[test]
    fn operabilidad_espectral_segun_masa_resuelta() {
        let r = Arc::new(OmniscientRegistry::new());
        let e = motor(r.clone());
        assert!(
            !e.is_operable_for_coin(0, "BTCUSDT"),
            "frío sin masa => inoperable"
        );

        r.set("espectral_masa_resuelta", 0.15);
        assert!(
            !e.is_operable_for_coin(0, "BTCUSDT"),
            "masa 0.15 <= 0.25 => inoperable"
        );

        r.set("espectral_masa_resuelta", 0.50);
        assert!(
            e.is_operable_for_coin(0, "BTCUSDT"),
            "masa 0.50 > 0.25 => operable"
        );
    }

    #[test]
    fn senal_vendedora_amortiguada_por_difusion() {
        let r = Arc::new(OmniscientRegistry::new());
        r.set("espectral_senal_proyectada", -0.5);
        r.set("espectral_concentracion", 0.4);
        r.set("espectral_masa_resuelta", 1.0);
        let e = motor(r);
        let v = e.evaluate_for_coin(0, "BTCUSDT");
        assert!((v + 0.20).abs() < 1e-9, "-0.5·0.4 = -0.20, obtuve {v}");
        assert!(e.is_operable_for_coin(0, "BTCUSDT"));
    }
}

#[cfg(test)]
mod tensor2_tests {
    use super::*;

    // TENSOR2: version anterior (BASE) de evaluate_for_coin,
    // copiada verbatim salvo `self` -> `engine`.
    fn evaluate_for_coin_antiguo(
        engine: &ProyeccionEspectralEngine,
        coin_id: usize,
        symbol: &str,
    ) -> f64 {
        let Some(masa) = engine.lee(coin_id, symbol, "espectral_masa_resuelta") else {
            return 0.0;
        };

        // F1-124: Uso directo de self.params (erradicadas sondas inertes de masa_minima/plena sin escritor)
        let weight = engine.params.compute_weight(masa);
        if weight <= 0.0 {
            return 0.0;
        }

        let (Some(senal), Some(conc)) = (
            engine.lee(coin_id, symbol, "espectral_senal_proyectada"),
            engine.lee(coin_id, symbol, "espectral_concentracion"),
        ) else {
            return 0.0;
        };
        if !senal.is_finite() || !conc.is_finite() {
            return 0.0;
        }
        (senal * conc.clamp(0.0, 1.0) * weight).clamp(-1.0, 1.0)
    }

    fn pool() -> Vec<f64> {
        vec![
            0.0,
            -0.0,
            1e-12,
            -1e-12,
            1e-9,
            -1e-9,
            1e-6,
            -1e-6,
            0.19,
            0.2,
            0.21,
            0.275,
            0.34,
            0.35,
            0.36,
            0.5,
            -0.5,
            0.8,
            1.0,
            -1.0,
            1.5,
            -1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]
    }

    fn escribir_en_ambito(
        reg: &OmniscientRegistry,
        sym: &str,
        cid: usize,
        clave: &str,
        val: f64,
        modo: u64,
    ) {
        if sym.is_empty() {
            match modo % 3 {
                0 => reg.set_for_coin(cid, clave, val),
                1 => reg.set(clave, val),
                _ => {}
            }
        } else {
            match modo % 4 {
                0 => reg.set_scoped(sym, clave, val),
                1 => reg.set_for_coin(cid, clave, val),
                2 => reg.set(clave, val),
                _ => {}
            }
        }
    }

    #[test]
    fn t2_proyeccion_voto_y_operable_bit_a_bit_2322_casos() {
        let mut state: u64 = 0xA5A5_1234_9E37_79B9;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let vals = pool();
        let sym = "TENSOR2ESPUSDT";
        let cid = 5usize;

        for caso in 0..2200usize {
            let reg = Arc::new(OmniscientRegistry::new());
            let m0 = next();
            let m1 = next();
            let m2 = next();
            escribir_en_ambito(
                &reg,
                sym,
                cid,
                "espectral_masa_resuelta",
                vals[(next() as usize) % vals.len()],
                m0,
            );
            escribir_en_ambito(
                &reg,
                sym,
                cid,
                "espectral_senal_proyectada",
                vals[(next() as usize) % vals.len()],
                m1,
            );
            escribir_en_ambito(
                &reg,
                sym,
                cid,
                "espectral_concentracion",
                vals[(next() as usize) % vals.len()],
                m2,
            );
            let mut engine = if caso % 5 == 0 {
                ProyeccionEspectralEngine::with_params(ProyeccionEspectralParams {
                    masa_minima: 0.1,
                    masa_plena: 0.8,
                })
            } else {
                ProyeccionEspectralEngine::new()
            };
            assert!(engine.init(reg).is_ok());

            let (voto, operable) = engine.evaluate_operable_for_coin(cid, sym);
            let voto_viejo = evaluate_for_coin_antiguo(&engine, cid, sym);
            let operable_esperado = voto_viejo.is_finite()
                && (voto_viejo.abs() > 1e-9 || engine.is_operable_for_coin(cid, sym));
            assert_eq!(
                voto.to_bits(),
                voto_viejo.to_bits(),
                "caso {caso}: voto={voto} viejo={voto_viejo}"
            );
            assert_eq!(
                engine.evaluate_for_coin(cid, sym).to_bits(),
                voto_viejo.to_bits(),
                "caso {caso}: evaluate_for_coin"
            );
            assert_eq!(
                operable, operable_esperado,
                "caso {caso}: operable={operable} esperado={operable_esperado}"
            );
        }

        // Simbolo vacio (ambito c{cid} y global)
        for i in 0..120usize {
            let reg = Arc::new(OmniscientRegistry::new());
            let c_test = if i % 2 == 0 { 0 } else { 3 };
            let m0 = next();
            let m1 = next();
            let m2 = next();
            escribir_en_ambito(
                &reg,
                "",
                c_test,
                "espectral_masa_resuelta",
                vals[(next() as usize) % vals.len()],
                m0,
            );
            escribir_en_ambito(
                &reg,
                "",
                c_test,
                "espectral_senal_proyectada",
                vals[(next() as usize) % vals.len()],
                m1,
            );
            escribir_en_ambito(
                &reg,
                "",
                c_test,
                "espectral_concentracion",
                vals[(next() as usize) % vals.len()],
                m2,
            );
            let mut engine = ProyeccionEspectralEngine::new();
            assert!(engine.init(reg).is_ok());
            let (v, o) = engine.evaluate_operable_for_coin(c_test, "");
            let vv = evaluate_for_coin_antiguo(&engine, c_test, "");
            assert_eq!(v.to_bits(), vv.to_bits(), "sin sym caso {i}");
            assert_eq!(
                engine.evaluate_for_coin(c_test, "").to_bits(),
                vv.to_bits(),
                "sin sym evaluate_for_coin {i}"
            );
            assert_eq!(
                o,
                vv.is_finite() && (vv.abs() > 1e-9 || engine.is_operable_for_coin(c_test, "")),
                "sin sym op {i}"
            );
        }

        // Registro ausente
        let engine_sin_reg = ProyeccionEspectralEngine::new();
        for (cid_t, sym_t) in [(0usize, ""), (5usize, "TENSOR2ESPUSDT")] {
            let (v, o) = engine_sin_reg.evaluate_operable_for_coin(cid_t, sym_t);
            assert_eq!(
                v.to_bits(),
                evaluate_for_coin_antiguo(&engine_sin_reg, cid_t, sym_t).to_bits()
            );
            assert!(!o);
        }
    }
}

#[cfg(test)]
mod tensor3_bit_a_bit {
    use super::*;

    /// TENSOR3: copia literal de la funcion de evaluacion tal como era en
    /// 33fad8e8e (padre de 1fc4abc1), solo para contraste to_bits.
    fn evaluate_for_coin_antiguo(
        engine: &ProyeccionEspectralEngine,
        coin_id: usize,
        symbol: &str,
    ) -> f64 {
        evaluate_operable_for_coin_antiguo(engine, coin_id, symbol).0
    }
    fn evaluate_operable_for_coin_antiguo(
        engine: &ProyeccionEspectralEngine,
        coin_id: usize,
        symbol: &str,
    ) -> (f64, bool) {
        let Some(masa) = engine.lee(coin_id, symbol, "espectral_masa_resuelta") else {
            return (0.0, false);
        };

        // F1-124: Uso directo de engine.params (erradicadas sondas inertes de masa_minima/plena sin escritor)
        let weight = engine.params.compute_weight(masa);
        if weight <= 0.0 {
            return (0.0, false);
        }

        let (Some(senal), Some(conc)) = (
            engine.lee(coin_id, symbol, "espectral_senal_proyectada"),
            engine.lee(coin_id, symbol, "espectral_concentracion"),
        ) else {
            return (0.0, true);
        };
        if !senal.is_finite() || !conc.is_finite() {
            return (0.0, true);
        }
        (
            (senal * conc.clamp(0.0, 1.0) * weight).clamp(-1.0, 1.0),
            true,
        )
    }
    fn is_operable_for_coin_antiguo(
        engine: &ProyeccionEspectralEngine,
        coin_id: usize,
        symbol: &str,
    ) -> bool {
        let Some(masa) = engine.lee(coin_id, symbol, "espectral_masa_resuelta") else {
            return false;
        };
        engine.params.compute_weight(masa) > 0.0
    }
    #[test]
    fn tensor3_secuencia_bit_a_bit() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = ProyeccionEspectralEngine::new();
        engine.init(registry.clone()).unwrap();

        // LCG (Numerical Recipes) para Ambitos y valores, incl. -0.0 y NaN.
        let mut estado: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut prox = move || {
            estado = estado
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            estado >> 11
        };
        let valor = |x: u64| -> f64 {
            match x % 32 {
                0 => -0.0,
                1 => f64::NAN,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                4 => 0.0,
                _ => ((x % 2001) as f64 - 1000.0) / 97.0,
            }
        };
        let valor_grande = |x: u64| -> f64 { (x % 4_000_003) as f64 - 2_000_000.0 };

        const MONEDAS: &[(usize, &str)] = &[
            (0usize, ""),
            (3usize, ""),
            (3usize, "BTCUSDT"),
            (7usize, "BTCUSDT"),
            (7usize, "ETHUSDT"),
            (11usize, "SOLUSDT"),
            (5usize, ""),
            (3usize, "ETHUSDT"),
        ];
        const CASOS: usize = 4096;

        let paso = |engine: &ProyeccionEspectralEngine| {
            for &(cid, sym) in MONEDAS {
                let (v_nuevo, op_nuevo) = engine.evaluate_operable_for_coin(cid, sym);
                let (v_viejo, op_viejo) = evaluate_operable_for_coin_antiguo(engine, cid, sym);
                assert_eq!(
                    v_nuevo.to_bits(),
                    v_viejo.to_bits(),
                    "eval_op v cid={cid} sym={sym:?}"
                );
                assert_eq!(op_nuevo, op_viejo, "eval_op op cid={cid} sym={sym:?}");
                assert_eq!(
                    engine.evaluate_for_coin(cid, sym).to_bits(),
                    evaluate_for_coin_antiguo(engine, cid, sym).to_bits(),
                    "eval cid={cid} sym={sym:?}"
                );
                assert_eq!(
                    engine.is_operable_for_coin(cid, sym),
                    is_operable_for_coin_antiguo(engine, cid, sym),
                    "is_op cid={cid} sym={sym:?}"
                );
            }
        };

        // Arranque en frio, registro vacio.
        paso(&engine);

        // masa solo scoped: el resto de ambitos ejercita la salida (0.0,false). modo 0 permite escritura global; modo 1 no.
        // ambito 0: global (solo modo 0), 1: scoped BTCUSDT, 2: coin 3.
        const CLAVES: &[(&str, u8)] = &[
            ("espectral_masa_resuelta", 1),
            ("espectral_senal_proyectada", 0),
            ("espectral_concentracion", 0),
        ];

        for i in 0..CASOS {
            let x = prox();
            let v = if i % 11 == 0 {
                valor_grande(prox())
            } else {
                valor(x)
            };
            let (clave, modo) = CLAVES[i % CLAVES.len()];
            let ambito = (i / CLAVES.len()) % 3;
            match (modo, ambito) {
                (2, _) => registry.set(clave, v),
                (0, 0) => registry.set(clave, v),
                (_, 1) => registry.set_scoped("BTCUSDT", clave, v),
                (_, 2) => registry.set_for_coin(3usize, clave, v),
                _ => {}
            }
            paso(&engine);
        }
    }
}
