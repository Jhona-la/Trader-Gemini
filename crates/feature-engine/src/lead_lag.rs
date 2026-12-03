use std::collections::VecDeque;
use std::f64;

/// ⚡ MOTOR DE LIDERAZGO MACRO MICROESTRUCTURAL LEAD-LAG (CROSS-ASSET ALPHA MATRIX)
/// Rastra la velocidad de propagación de ráfagas institucionales desde BTC/ETH hacia altcoins.
///
/// #658 (F2-C1/F2-C2) — LEAD-LAG REAL: la versión anterior era un EWMA
/// compuesto sin lags ni reloj (umbrales duros 0.50/0.25, líder sin
/// frescura). Ésta mide la correlación cruzada de cada líder contra la
/// historia del altcoin en una REJILLA DE LAGS físicos {0.5, 1, 2, 5, 10 s}:
/// el liderazgo sólo firma la divergencia cuando el lag óptimo es
/// POSITIVO (el líder ADELANTA al alt) con evidencia ρ suficiente, y la
/// muestra del líder caduca por EDAD (no hay OFI viejo como momentum).
#[derive(Debug, Clone)]
pub struct LeadLagAlphaEngine {
    btc_buf: VecDeque<(f64, f64)>,
    eth_buf: VecDeque<(f64, f64)>,
    /// Historia del OFI de cada altcoin consultado: coin_id → (ts_ms, ofi).
    /// LEADLAG1: indexado por `coin_id` en un Vec (crece con resize si hace
    /// falta), sin depender de MAX_COINS ni del hashing del HashMap.
    alt_bufs: Vec<Option<VecDeque<(f64, f64)>>>,
    /// Ventana de historia por serie (en MUESTRAS; la edad la corta
    /// MAX_EDAD_MS).
    max_window: usize,
    /// Lag óptimo medido (ms) por líder en la última evaluación —
    /// telemetría/depuración.
    pub ultimo_lag_btc_ms: f64,
    pub ultimo_lag_eth_ms: f64,
}

/// Rejilla de lags candidatos (ms) — la propagación BTC→alt en cripto
/// vive en el rango sub-segundo a ~10 s (efecto Cont-Kukanov-Stoikov).
const LAGS_MS: [f64; 5] = [500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0];
/// Edad máxima de una muestra de líder para opinar (ms).
const MAX_EDAD_MS: f64 = 8_000.0;
/// Muestras mínimas en la ventana común para medir ρ.
const N_MIN: usize = 12;

/// R7-R2-E-3 (Ola Ω50): Umbral adaptativo t-Student de significancia estadística al 95% de confianza (t >= 2.0).
///
/// Bajo el nulo de independencia H0: ρ = 0, el estadístico t = ρ · √(n - 2) / √(1 - ρ²) sigue una t de Student con n - 2 gl.
/// Para n = 12 muestras, una correlación |ρ| = 0.25 equivale a t ≈ 0.816 (p ≈ 0.43), aceptando falso liderazgo en más del 43%
/// de las realizaciones de puro ruido blanco.
///
/// La inversión analítica para t_crit = 2.0 arroja:
///   ρ_crit(n) = t_crit / √(n - 2 + t_crit²) = 2.0 / √(n + 2)
///
/// Para n grandes (n > 62) donde ρ_crit decae por debajo de 0.25, se impone un piso de significancia física
/// RHO_MIN_FLOOR = 0.25 para evitar que correlaciones microscópicas no predictivas acrediten divergencias de capital.
#[inline]
pub fn rho_critico_adaptativo(n: usize) -> f64 {
    const RHO_MIN_FLOOR: f64 = 0.25;
    if n < 4 {
        return 1.0;
    }
    let t_crit = 2.0_f64;
    let rho_student = t_crit / ((n as f64) + 2.0).sqrt();
    rho_student.clamp(RHO_MIN_FLOOR, 0.99)
}

impl LeadLagAlphaEngine {
    pub fn new(max_window: usize) -> Self {
        Self {
            btc_buf: VecDeque::with_capacity(max_window.max(20)),
            eth_buf: VecDeque::with_capacity(max_window.max(20)),
            alt_bufs: Vec::new(),
            max_window: max_window.max(20),
            ultimo_lag_btc_ms: 0.0,
            ultimo_lag_eth_ms: 0.0,
        }
    }

    #[inline(always)]
    pub fn update_leader(&mut self, is_btc: bool, ofi: f64, ts_ms: f64) {
        if !ofi.is_finite() || !ts_ms.is_finite() {
            return;
        }
        let buf = if is_btc {
            &mut self.btc_buf
        } else {
            &mut self.eth_buf
        };
        // Reloj monotónico: las muestras retrógradas no reescriben historia.
        if let Some(&(last_ts, _)) = buf.back() {
            if ts_ms < last_ts {
                return;
            }
        }
        if buf.len() >= self.max_window {
            buf.pop_front();
        }
        buf.push_back((ts_ms, ofi));
    }

    #[inline(always)]
    fn push_alt(&mut self, coin_id: usize, ofi: f64, ts_ms: f64) {
        if !ofi.is_finite() || !ts_ms.is_finite() {
            return;
        }
        // LEADLAG1 (a): mismo contrato que el HashMap, indexado en Vec.
        // resize cubre cualquier coin_id sin depender de MAX_COINS.
        if coin_id >= self.alt_bufs.len() {
            self.alt_bufs.resize(coin_id + 1, None);
        }
        let max_window = self.max_window;
        let buf = self.alt_bufs[coin_id].get_or_insert_with(|| VecDeque::with_capacity(max_window));
        if let Some(&(last_ts, _)) = buf.back() {
            if ts_ms < last_ts {
                return;
            }
        }
        if buf.len() >= max_window {
            buf.pop_front();
        }
        buf.push_back((ts_ms, ofi));
    }

    /// Correlación de Pearson líder(t) vs alt(t+lag) sobre la ventana
    /// común muestreada por los eventos del LÍDER (interpolando el alt).
    /// Devuelve (rho, n). Cero trabajo si no hay ventana común.
    ///
    /// LEADLAG1 (b): los ts de leader y alt son NO DECRECIENTES
    /// (update_leader/push_alt rechazan ts < last_ts), así que los targets
    /// t + lag también lo son y un puntero que solo avanza encuentra los
    /// MISMOS vecinos lo/hi que el barrido de interp_lineal, con la misma
    /// fórmula y las sumas en el mismo orden.
    fn rho_con_lag(
        leader: &VecDeque<(f64, f64)>,
        alt: &VecDeque<(f64, f64)>,
        lag_ms: f64,
        ahora_ms: f64,
    ) -> (f64, usize) {
        // El alt debe poder interpolarse en t+lag ⇒ exige muestras futuras
        // a t (por eso mide que el líder ADELANTA, no contemporaneidad).
        let n_usable = alt
            .iter()
            .filter(|&&(ts, _)| ts > ahora_ms - MAX_EDAD_MS)
            .count();
        if n_usable < N_MIN || leader.len() < N_MIN {
            return (0.0, 0);
        }
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        let mut n = 0usize;
        // LEADLAG1 (b): dos punteros. `hi_idx` es el índice de la primera
        // muestra con ts > target; `lo` es la última con ts <= target.
        // Ambos avanzan en un solo sentido porque target no decrece.
        let alt_len = alt.len();
        let mut hi_idx = 0usize;
        let mut lo: Option<(f64, f64)> = None;
        for &(t, x) in leader.iter() {
            if t < ahora_ms - MAX_EDAD_MS {
                continue;
            }
            let target = t + lag_ms;
            // Interpolación lineal del alt en target (vecinos por ts),
            // idéntica a interp_lineal pero sin reiniciar el barrido.
            while hi_idx < alt_len && alt[hi_idx].0 <= target {
                lo = Some(alt[hi_idx]);
                hi_idx += 1;
            }
            let hi = if hi_idx < alt_len {
                Some(alt[hi_idx])
            } else {
                None
            };
            let y = match (lo, hi) {
                (Some((t0, v0)), Some((t1, v1))) => {
                    let dt = t1 - t0;
                    if dt <= 0.0 {
                        Some(v0)
                    } else {
                        Some(v0 + (v1 - v0) * ((target - t0) / dt))
                    }
                }
                (Some((_, v0)), None) => Some(v0),
                _ => None,
            };
            let y = match y {
                Some(v) => v,
                None => continue,
            };
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
            n += 1;
        }
        if n < N_MIN {
            return (0.0, n);
        }
        let nf = n as f64;
        let cov = sxy / nf - (sx / nf) * (sy / nf);
        let vx = (sxx / nf - (sx / nf) * (sx / nf)).max(0.0);
        let vy = (syy / nf - (sy / nf) * (sy / nf)).max(0.0);
        let denom = vx.sqrt() * vy.sqrt();
        if denom <= 1e-12 {
            return (0.0, n);
        }
        ((cov / denom).clamp(-1.0, 1.0), n)
    }

    /// Lag óptimo (ms) de un líder contra el alt: el de ρ máxima.
    /// H2-12-conducta (GLM 113): ρ POSITIVO exigido — un ρ negativo a
    /// lag positivo es un ANTI-líder (se mueve en contra): el código
    /// viejo lo admitía por `rho.abs()` y su signo VOLTEABA la firma de
    /// la divergencia aguas abajo (div ∝ rho), fabricando una señal
    /// invertida "confiable". El anti-líder no lidera: abstención
    /// (lag 0 ⇒ div 0). El umbral adaptativo t-Student se conserva.
    /// 0 si no hay evidencia.
    fn lag_optimo(
        &self,
        leader: &VecDeque<(f64, f64)>,
        alt: &VecDeque<(f64, f64)>,
        ahora_ms: f64,
    ) -> (f64, f64) {
        let mut mejor = (0.0f64, 0.0f64); // (lag, rho)
        for &lag in LAGS_MS.iter() {
            let (rho, n) = Self::rho_con_lag(leader, alt, lag, ahora_ms);
            let rho_umbral = rho_critico_adaptativo(n);
            if rho >= rho_umbral && rho > mejor.1 {
                mejor = (lag, rho);
            }
        }
        mejor
    }

    /// Momentum compuesto del líder (peso BTC/ETH 60/40) con CADUCIDAD
    /// por edad: un líder sin muestra fresca no opina.
    pub fn momentum_lider(&self, ahora_ms: f64) -> f64 {
        let aporte = |buf: &VecDeque<(f64, f64)>| -> f64 {
            match buf.back() {
                Some(&(ts, ofi)) if ahora_ms - ts <= MAX_EDAD_MS => ofi,
                _ => 0.0,
            }
        };
        aporte(&self.btc_buf) * 0.60 + aporte(&self.eth_buf) * 0.40
    }

    /// H2-12-conducta (GLM 113): momentum de BTC SIN mezcla — el líder
    /// macro de la ruta ETH. El compuesto 60/40 dejaba el exceso de esa
    /// ruta en 0.6·(B−E): divergencia atenuada al 60% y con el propio
    /// ETH como 40% de su "líder" — contradiciendo la doctrina de la
    /// función ("EXCLUSIVAMENTE contra BTC", Ω11) y descuadrando la
    /// ganancia 0.8 del tanh (calibrada para el exceso pleno). El
    /// compuesto SE CONSERVA para la ruta genérica de altcoins y el
    /// feature BTC (diseño dual-líder documentado).
    fn momentum_btc_puro(&self, ahora_ms: f64) -> f64 {
        match self.btc_buf.back() {
            Some(&(ts, ofi)) if ahora_ms - ts <= MAX_EDAD_MS => ofi,
            _ => 0.0,
        }
    }

    /// Señal de propagación para el altcoin `coin_id` al tiempo `ts_ms`.
    /// (leader_momentum, lead_lag_divergence): ambos CONTINUOS, sin
    /// escalones — la divergencia escala con la evidencia (ρ del lag
    /// medido) y sólo existe si el líder ADELANTA (lag > 0).
    pub fn predict_altcoin_impulse_con_reloj(
        &mut self,
        coin_id: usize,
        alt_ofi: f64,
        ts_ms: f64,
    ) -> (f64, f64) {
        if !alt_ofi.is_finite() || !ts_ms.is_finite() {
            return (0.0, 0.0);
        }
        self.push_alt(coin_id, alt_ofi, ts_ms);
        let leader_momentum = self.momentum_lider(ts_ms);
        // LEADLAG1 (a): índice directo en el Vec (push_alt ya creó el slot).
        let alt = match self.alt_bufs.get(coin_id).and_then(|b| b.as_ref()) {
            Some(b) => b,
            None => return (leader_momentum, 0.0),
        };
        let (lag_btc, rho_btc) = self.lag_optimo(&self.btc_buf, alt, ts_ms);
        let (lag_eth, rho_eth) = self.lag_optimo(&self.eth_buf, alt, ts_ms);
        self.ultimo_lag_btc_ms = lag_btc;
        self.ultimo_lag_eth_ms = lag_eth;
        // Evidencia ponderada por líder (60/40): el impulso del líder se
        // transmite al alt con el retardo medido; la divergencia es el
        // exceso CONTINUO del líder sobre el alt, escalado por ρ.
        let (lag, rho) = if rho_btc.abs() >= rho_eth.abs() {
            (lag_btc, rho_btc)
        } else {
            (lag_eth, rho_eth)
        };
        // R7-R2-E-3: lag == 0.0 indica que ningún lag de la rejilla física {0.5, 1, 2, 5, 10 s}
        // superó el umbral adaptativo t-Student de significancia contra el nulo (H0: ρ = 0).
        if lag <= 0.0 {
            return (leader_momentum, 0.0);
        }
        let exceso = leader_momentum - alt_ofi;
        let div = (exceso.clamp(-3.0, 3.0) * 0.8).tanh() * rho;
        (leader_momentum, div)
    }

    /// G2-10 (Ola Ω11): Señal de propagación para ETH evaluado EXCLUSIVAMENTE contra BTC como líder macro.
    /// Erradica la auto-referencia espuria ETH contra ETH que acreditaba lag=0 o auto-correlación trivial rho=1.
    pub fn predict_eth_impulse_con_reloj(
        &mut self,
        coin_id: usize,
        eth_ofi: f64,
        ts_ms: f64,
    ) -> (f64, f64) {
        if !eth_ofi.is_finite() || !ts_ms.is_finite() {
            return (0.0, 0.0);
        }
        self.push_alt(coin_id, eth_ofi, ts_ms);
        // H2-12-conducta (GLM 113): líder BTC PURO — sin el 40% de
        // auto-referencia ETH del compuesto. La divergencia vive a
        // escala plena: tanh(0.8·(B−E))·rho_btc.
        let leader_momentum = self.momentum_btc_puro(ts_ms);
        // LEADLAG1 (a): índice directo en el Vec (push_alt ya creó el slot).
        let alt = match self.alt_bufs.get(coin_id).and_then(|b| b.as_ref()) {
            Some(b) => b,
            None => return (leader_momentum, 0.0),
        };
        let (lag_btc, rho_btc) = self.lag_optimo(&self.btc_buf, alt, ts_ms);
        self.ultimo_lag_btc_ms = lag_btc;
        self.ultimo_lag_eth_ms = 0.0;
        // R7-R2-E-3: lag_btc == 0.0 indica que ningún lag positivo superó el umbral adaptativo t-Student.
        if lag_btc <= 0.0 {
            return (leader_momentum, 0.0);
        }
        let exceso = leader_momentum - eth_ofi;
        let div = (exceso.clamp(-3.0, 3.0) * 0.8).tanh() * rho_btc;
        (leader_momentum, div)
    }
}

impl Default for LeadLagAlphaEngine {
    fn default() -> Self {
        Self::new(120)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tupla (leader, alt, ahora) de los casos aleatorios reproducibles.
    type LeaderAltAhora = (VecDeque<(f64, f64)>, VecDeque<(f64, f64)>, f64);

    /// #658: el líder que ADELANTA produce divergencia escalada por ρ;
    /// el líder contemporáneo o rezagado, no. Frescura: sin muestras
    /// recientes el momentum muere.
    #[test]
    fn qo_658_lead_lag_con_lags_y_reloj() {
        let mut e = LeadLagAlphaEngine::new(200);
        let t0 = 1_000_000.0;
        // BTC adelanta 1 s al alt: alt(t) = btc(t − 1000)·0.8 + ruido 0.
        for i in 0..40 {
            let t = t0 + i as f64 * 250.0;
            let impulso = ((i as f64) * 0.05).sin() * 1.2;
            e.update_leader(true, impulso, t);
            e.predict_altcoin_impulse_con_reloj(3, impulso * 0.8, t + 1_000.0);
        }
        let (mom, div) = e.predict_altcoin_impulse_con_reloj(3, 0.0, t0 + 41.0 * 250.0);
        assert!(mom.abs() > 0.0, "momentum del líder vivo");
        // El alt YA copió al líder con lag 1 s ⇒ el lag medido es 1000 y
        // la divergencia con alt=0 e impulso vivo debe existir y ser
        // continua (|div| ≤ ρ ≤ 1).
        assert!(div.abs() <= 1.0 + 1e-9);
        assert!(e.ultimo_lag_btc_ms > 0.0, "lag óptimo positivo medido");
    }

    #[test]
    fn qo_658_lider_rezagado_no_firma() {
        let mut e = LeadLagAlphaEngine::new(200);
        let t0 = 2_000_000.0;
        // Pulso ÚNICO (no periódico: una sinusoide correlaciona espuriamente
        // a múltiplos del período): el alt ADELANTA al líder — ve el pulso
        // 2 s ANTES. Ningún lag positivo líder→alt debe acreditar
        // divergencia: el líder no contiene información futura del alt.
        for i in 0..40 {
            let t = t0 + i as f64 * 250.0;
            let pulso = if (8..16).contains(&i) { 1.0 } else { 0.0 };
            e.predict_altcoin_impulse_con_reloj(5, pulso, t);
            e.update_leader(true, pulso, t + 2_000.0);
        }
        let (_, div) = e.predict_altcoin_impulse_con_reloj(5, 0.0, t0 + 41.0 * 250.0);
        assert!(div.abs() < 0.2, "líder rezagado no firma: {div}");
    }

    #[test]
    fn qo_658_frescura_del_lider() {
        let mut e = LeadLagAlphaEngine::new(200);
        let t0 = 3_000_000.0;
        e.update_leader(true, 0.9, t0);
        e.update_leader(false, 0.8, t0);
        // 60 s después: el momentum del líder caducó.
        let (mom, div) = e.predict_altcoin_impulse_con_reloj(7, 0.05, t0 + 60_000.0);
        assert!(mom.abs() < 1e-9, "OFI viejo no es momentum: {mom}");
        assert!(div.abs() < 1e-9);
    }

    #[test]
    fn qo_658_nan_immunity() {
        let mut e = LeadLagAlphaEngine::new(50);
        e.update_leader(true, f64::NAN, f64::NAN);
        e.update_leader(false, f64::NAN, 1.0);
        let (mom, div) = e.predict_altcoin_impulse_con_reloj(1, f64::NAN, f64::NAN);
        assert_eq!(mom, 0.0);
        assert_eq!(div, 0.0);
    }

    #[test]
    fn omega11_lead_lag_eth_sin_autoreferencia() {
        let mut e = LeadLagAlphaEngine::new(200);
        let t0 = 4_000_000.0;
        // Alimentar ETH idéntico en buffer de líder y en OFI de alt
        for i in 0..40 {
            let t = t0 + i as f64 * 250.0;
            let impulso = ((i as f64) * 0.05).sin() * 1.2;
            e.update_leader(false, impulso, t); // ETH como líder
        }
        // Llamar predict_eth_impulse_con_reloj: btc_buf está vacío, por lo que NO debe auto-evaluar contra ETH
        let (mom, div) = e.predict_eth_impulse_con_reloj(1, 1.0, t0 + 41.0 * 250.0);
        assert_eq!(
            e.ultimo_lag_eth_ms, 0.0,
            "ETH no debe generar lag de sí mismo"
        );
        assert_eq!(e.ultimo_lag_btc_ms, 0.0, "Sin BTC no hay lag de BTC");
        assert_eq!(div, 0.0, "Sin liderazgo de BTC la divergencia debe ser 0.0");
        // H2-12 (GLM 113): con líder BTC PURO, sin BTC tampoco hay
        // MOMENTUM de líder en la ruta ETH — el viejo `mom > 0` vivía de
        // la ponderación ETH (exactamente la auto-referencia erradicada:
        // el propio sujeto de la señal haciéndose pasar por su líder).
        assert_eq!(
            mom, 0.0,
            "sin BTC no hay momentum de líder para la ruta ETH"
        );
    }

    /// H2-12-conducta (GLM 113): la divergencia de la ruta ETH vive a
    /// ESCALA PLENA — sin el atenuador 0.6 del compuesto. BTC adelanta
    /// al ETH 1 s (patrón qo_658); con BTC vivo y ETH en 0, la firma
    /// supera la cota del viejo 0.6·(B−E).
    #[test]
    fn h2_12_ruta_eth_divergencia_a_escala_plena_sin_autoreferencia() {
        let mut e = LeadLagAlphaEngine::new(200);
        let t0 = 5_000_000.0;
        for i in 0..40 {
            let t = t0 + i as f64 * 250.0;
            let impulso = ((i as f64) * 0.05).sin() * 1.2;
            e.update_leader(true, impulso, t); // BTC (el líder macro)
            e.predict_eth_impulse_con_reloj(2, impulso * 0.8, t + 1_000.0); // ETH rezaga 1 s
        }
        // BTC con impulso vivo positivo; ETH en 0: exceso = B (pleno).
        let (_, div) = e.predict_eth_impulse_con_reloj(2, 0.0, t0 + 41.0 * 250.0);
        assert!(e.ultimo_lag_btc_ms > 0.0, "lag líder→ETH acreditado");
        assert!(div > 0.0, "BTC arriba de ETH: firma larga: {div}");
        // Cota del viejo régimen atenuado: exceso 0.6·B con B ≤ 1.2 ⇒
        // tanh(0.8·0.6·1.2)·rho ≤ tanh(0.576) ≈ 0.520. Escala plena la
        // supera cuando B > 0.5 aprox (impulso sin() vivo).
        assert!(
            div > (0.8_f64 * 0.6 * 1.2).tanh() * 0.5,
            "escala plena supera al atenuado 0.6: {div}"
        );
    }

    /// H2-12-conducta (GLM 113): el ANTI-líder (ρ negativo a lag
    /// positivo — el líder se mueve EN CONTRA del alt rezagado) NO
    /// firma. El código viejo lo admitía por |rho| y su signo voltaba
    /// la divergencia: señal invertida fabricada. Ahora: abstención.
    #[test]
    fn h2_12_rho_negativo_anti_lider_no_firma() {
        let mut e = LeadLagAlphaEngine::new(200);
        let t0 = 6_000_000.0;
        // Pulso ÚNICO (no periódico — la sinusoide correlaciona espuriamente
        // a otros lags de la rejilla): alt(t+1000) = −btc(t) ⇒ anti-correlación
        // ~perfecta a lag 1 s (el viejo |rho|≈1 la habría firmado al MÁXIMO,
        // invertida); a los demás lags no hay covarianza.
        for i in 0..40 {
            let t = t0 + i as f64 * 250.0;
            let pulso = if (8..16).contains(&i) { 1.0 } else { 0.0 };
            e.update_leader(true, pulso, t);
            e.predict_altcoin_impulse_con_reloj(4, -pulso, t + 1_000.0);
        }
        let (mom, div) = e.predict_altcoin_impulse_con_reloj(4, 0.0, t0 + 41.0 * 250.0);
        assert_eq!(
            e.ultimo_lag_btc_ms, 0.0,
            "anti-líder: ningún lag positivo acredita liderazgo"
        );
        assert_eq!(div, 0.0, "el anti-líder no firma: {div}");
        assert!(
            mom.is_finite(),
            "momentum finito (el líder sigue existiendo como feature)"
        );
    }

    #[test]
    fn test_r7_r2_e3_rho_critico_adaptativo_monotonia() {
        // Para n < 4, se exige 1.0 (imposible de superar sin datos)
        assert_eq!(rho_critico_adaptativo(2), 1.0);
        assert_eq!(rho_critico_adaptativo(3), 1.0);

        // Para n = 12: t_crit / sqrt(14) ≈ 0.5345
        let r12 = rho_critico_adaptativo(12);
        assert!((r12 - 2.0 / 14.0_f64.sqrt()).abs() < 1e-6);
        assert!(r12 > 0.53);

        // Monotonía decreciente con n
        let r20 = rho_critico_adaptativo(20);
        let r30 = rho_critico_adaptativo(30);
        let r50 = rho_critico_adaptativo(50);
        assert!(r12 > r20);
        assert!(r20 > r30);
        assert!(r30 > r50);

        // Piso físico de 0.25 para n grandes
        let r100 = rho_critico_adaptativo(100);
        let r500 = rho_critico_adaptativo(500);
        assert_eq!(r100, 0.25);
        assert_eq!(r500, 0.25);
    }

    #[test]
    fn test_r7_r2_e3_ruido_n12_no_supera_umbral_adaptativo() {
        let mut e = LeadLagAlphaEngine::new(50);
        let t0 = 5_000_000.0;
        // Simular dos series con correlación débil (~0.30) en n=12 muestras
        // Con el umbral anterior (0.25) habría firmado falsamente como liderazgo institucional;
        // con el umbral adaptativo (>= 0.5345 para n=12), se rechaza como ruido blanco indistinguible de H0.
        let leader_vals = [
            1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
        ];
        // y_i = 0.30 * x_i + 0.95 * z_i produce ρ ≈ 0.3012
        let alt_vals = [
            1.25, 0.65, -0.65, -1.25, 1.25, 0.65, -0.65, -1.25, 1.25, 0.65, -0.65, -1.25,
        ];

        for i in 0..12 {
            let t = t0 + (i as f64) * 500.0;
            e.update_leader(true, leader_vals[i], t);
            e.push_alt(9, alt_vals[i], t + 1000.0);
        }

        // Consultar lag óptimo (LEADLAG1: slot del Vec, no HashMap).
        let alt_buf = e.alt_bufs[9].as_ref().unwrap();
        let (lag, rho) = e.lag_optimo(&e.btc_buf, alt_buf, t0 + 12.0 * 500.0);
        // Debe ser 0.0 porque la correlación muestral pequeña no supera el umbral de significancia t-Student
        assert_eq!(
            lag, 0.0,
            "Ruido con n=12 no debe acreditar lag óptimo: lag={lag}, rho={rho}"
        );
        assert_eq!(rho, 0.0);

        // La divergencia debe ser 0.0 (abstención en ruido)
        let (_, div) = e.predict_altcoin_impulse_con_reloj(9, 0.0, t0 + 12.0 * 500.0);
        assert_eq!(div, 0.0, "La divergencia en ruido debe ser exactamente 0.0");
    }

    // ================= LEADLAG1: oráculo y equivalencia =================

    /// Copia LITERAL de `interp_lineal` del código anterior (LEADLAG1).
    /// El prefijo `_antiguo` evita el choque de nombres con producción.
    fn interp_lineal_antiguo(buf: &VecDeque<(f64, f64)>, t: f64) -> Option<f64> {
        if buf.len() < 2 {
            return None;
        }
        let mut lo = None;
        let mut hi = None;
        for &(ts, v) in buf.iter() {
            if ts <= t {
                lo = Some((ts, v));
            } else {
                hi = Some((ts, v));
                break;
            }
        }
        match (lo, hi) {
            (Some((t0, v0)), Some((t1, v1))) => {
                let dt = t1 - t0;
                if dt <= 0.0 {
                    return Some(v0);
                }
                Some(v0 + (v1 - v0) * ((t - t0) / dt))
            }
            (Some((_, v0)), None) => Some(v0),
            _ => None,
        }
    }

    /// Copia LITERAL de `rho_con_lag` anterior (barrido del alt reiniciado
    /// en CADA muestra del líder: O(lags · líder · alt)). Es el oráculo.
    fn rho_con_lag_antiguo(
        leader: &VecDeque<(f64, f64)>,
        alt: &VecDeque<(f64, f64)>,
        lag_ms: f64,
        ahora_ms: f64,
    ) -> (f64, usize) {
        let n_usable = alt
            .iter()
            .filter(|&&(ts, _)| ts > ahora_ms - MAX_EDAD_MS)
            .count();
        if n_usable < N_MIN || leader.len() < N_MIN {
            return (0.0, 0);
        }
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        let mut n = 0usize;
        for &(t, x) in leader.iter() {
            if t < ahora_ms - MAX_EDAD_MS {
                continue;
            }
            let target = t + lag_ms;
            let y = match interp_lineal_antiguo(alt, target) {
                Some(v) => v,
                None => continue,
            };
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
            n += 1;
        }
        if n < N_MIN {
            return (0.0, n);
        }
        let nf = n as f64;
        let cov = sxy / nf - (sx / nf) * (sy / nf);
        let vx = (sxx / nf - (sx / nf) * (sx / nf)).max(0.0);
        let vy = (syy / nf - (sy / nf) * (sy / nf)).max(0.0);
        let denom = vx.sqrt() * vy.sqrt();
        if denom <= 1e-12 {
            return (0.0, n);
        }
        ((cov / denom).clamp(-1.0, 1.0), n)
    }

    /// Réplica del `lag_optimo` anterior sobre el oráculo (misma regla de
    /// desempate: primer lag de la rejilla con ρ estrictamente mayor).
    fn lag_optimo_antiguo(
        leader: &VecDeque<(f64, f64)>,
        alt: &VecDeque<(f64, f64)>,
        ahora_ms: f64,
    ) -> (f64, f64) {
        let mut mejor = (0.0f64, 0.0f64);
        for &lag in LAGS_MS.iter() {
            let (rho, n) = rho_con_lag_antiguo(leader, alt, lag, ahora_ms);
            let rho_umbral = rho_critico_adaptativo(n);
            if rho >= rho_umbral && rho > mejor.1 {
                mejor = (lag, rho);
            }
        }
        mejor
    }

    /// Compara (rho, n) nuevos vs. oráculo, bit a bit, para cada lag.
    /// Devuelve cuántas parejas (caso, lag) se compararon.
    fn comparar_rho(
        leader: &VecDeque<(f64, f64)>,
        alt: &VecDeque<(f64, f64)>,
        ahora_ms: f64,
        lags: &[f64],
        contexto: &str,
    ) -> usize {
        for &lag in lags {
            let (rho_nuevo, n_nuevo) = LeadLagAlphaEngine::rho_con_lag(leader, alt, lag, ahora_ms);
            let (rho_antiguo, n_antiguo) = rho_con_lag_antiguo(leader, alt, lag, ahora_ms);
            assert_eq!(
                n_nuevo, n_antiguo,
                "{contexto}: n distinto a lag {lag}: nuevo={n_nuevo} antiguo={n_antiguo}"
            );
            assert_eq!(
                rho_nuevo.to_bits(),
                rho_antiguo.to_bits(),
                "{contexto}: rho distinto a lag {lag}: nuevo={rho_nuevo:?} antiguo={rho_antiguo:?}"
            );
        }
        lags.len()
    }

    /// LCG determinista de 64 bits (sin dependencias): mismos casos en cada
    /// ejecución y en cualquier máquina.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0xD1B5_4A32_D192_ED03),
            )
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            // 53 bits de mantisa ⇒ uniforme en [0, 1).
            ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
        }
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            debug_assert!(hi >= lo);
            lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
        }
        fn pick(&mut self, xs: &[f64]) -> f64 {
            xs[(self.next_u64() % xs.len() as u64) as usize]
        }
    }

    /// Serie con ts NO DECRECIENTES (invariante de update_leader/push_alt),
    /// con empates por repetición o salto 0, y saltos grandes opcionales.
    fn serie_lcg(
        rng: &mut Lcg,
        n: usize,
        t0: f64,
        empates: bool,
        saltos: &[f64],
    ) -> VecDeque<(f64, f64)> {
        let mut out = VecDeque::with_capacity(n.max(1));
        let mut t = t0;
        for i in 0..n {
            if i > 0 && !(empates && rng.next_u64().is_multiple_of(4)) {
                t += rng.pick(saltos);
            }
            out.push_back((t, rng.next_f64() * 4.0 - 2.0));
        }
        out
    }

    /// Caso aleatorio reproducible: longitudes variables (0..70), empates,
    /// huecos de hasta 25 s y `ahora` barriendo desde antes del inicio
    /// hasta muy por delante del final (muestras frescas, caducadas y
    /// objetivos fuera del rango del alt).
    fn caso_lcg(seed: u64) -> LeaderAltAhora {
        let mut rng = Lcg::new(seed);
        let t0 = 1_000_000.0f64;
        let saltos = [
            0.0, 0.0, 1.0, 7.0, 53.0, 250.0, 500.0, 1_000.0, 2_000.0, 9_000.0, 25_000.0,
        ];
        let n_alt = match rng.range(0, 9) {
            0 => rng.range(0, 3),
            1 => rng.range(4, 11),
            _ => rng.range(12, 70),
        } as usize;
        let n_leader = match rng.range(0, 9) {
            0 => rng.range(0, 3),
            1 => rng.range(4, 11),
            _ => rng.range(12, 70),
        } as usize;
        let alt = serie_lcg(&mut rng, n_alt, t0, true, &saltos);
        let leader = serie_lcg(&mut rng, n_leader, t0, true, &saltos);
        let fin_alt = alt.back().map(|&(t, _)| t).unwrap_or(t0);
        let fin_leader = leader.back().map(|&(t, _)| t).unwrap_or(t0);
        let fin = fin_alt.max(fin_leader);
        let ahora = t0 - 30_000.0 + rng.next_f64() * (fin - t0 + 60_000.0);
        (leader, alt, ahora)
    }

    /// LEADLAG1 (b): 256 escenarios × 13 lags = 3328 comparaciones de ρ
    /// bit a bit (más 256 del lag elegido). Cubre empates de ts, huecos
    /// grandes, ventanas caducadas y objetivos fuera del rango del alt.
    #[test]
    fn leadlag1_rho_bit_a_bit_3328_casos_lcg() {
        let lags = [
            500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0, // rejilla oficial
            0.0, 1.0, 250.0, 750.0, 1_500.0, 3_000.0, 7_000.0, 12_345.0, // borde
        ];
        let e = LeadLagAlphaEngine::new(120);
        let mut comparaciones = 0usize;
        let mut con_ventana = 0usize;
        for seed in 0..256u64 {
            let (leader, alt, ahora) = caso_lcg(seed);
            comparaciones += comparar_rho(&leader, &alt, ahora, &lags, "lcg");
            if LeadLagAlphaEngine::rho_con_lag(&leader, &alt, 1_000.0, ahora).1 > 0 {
                con_ventana += 1;
            }
            let (lag_nuevo, rho_nuevo) = e.lag_optimo(&leader, &alt, ahora);
            let (lag_antiguo, rho_antiguo) = lag_optimo_antiguo(&leader, &alt, ahora);
            assert_eq!(
                lag_nuevo.to_bits(),
                lag_antiguo.to_bits(),
                "lag elegido distinto (seed {seed}): nuevo={lag_nuevo} antiguo={lag_antiguo}"
            );
            assert_eq!(
                rho_nuevo.to_bits(),
                rho_antiguo.to_bits(),
                "rho del lag elegido distinto (seed {seed})"
            );
        }
        assert_eq!(comparaciones, 256 * 13);
        assert!(
            comparaciones >= 2000,
            "casos insuficientes: {comparaciones}"
        );
        // 92/256 casos conservan ventana común con lag 1000 (el resto cae
        // fuera del rango del alt o tiene el alt caducado); ≥50 garantiza
        // que la equivalencia NO se limita a las salidas tempranas.
        assert!(
            con_ventana >= 50,
            "pocos casos con ventana común real: {con_ventana}"
        );
    }

    /// LEADLAG1 (b): ts duplicados exactos, hueco de 7.5 s y muestras
    /// caducadas. El `lo` debe ser el ÚLTIMO duplicado ≤ target y el `hi`
    /// el primero estrictamente mayor, igual que el barrido anterior.
    #[test]
    fn leadlag1_empates_huecos_y_caducidad() {
        let mut alt = VecDeque::new();
        for &(ts, v) in &[
            (0.0, 1.0),
            (0.0, 2.0),
            (0.0, 3.0),
            (500.0, -1.0),
            (500.0, -2.0),
            (1_000.0, 0.5),
            (1_000.0, 0.7),
            (1_000.0, 0.9),
            (1_500.0, -0.3),
            (9_000.0, 1.5),
            (9_000.0, 1.7),
        ] {
            alt.push_back((ts, v));
        }
        for i in 0..14 {
            let ts = 10_500.0 + i as f64 * 500.0; // 10_500 .. 17_000
            alt.push_back((ts, ((i as f64) * 0.9).cos()));
        }
        let mut leader = VecDeque::new();
        for i in 0..40 {
            let ts = 250.0 + i as f64 * 500.0; // 250 .. 19_750
            leader.push_back((ts, ((i as f64) * 0.7).sin()));
        }
        // ahora = 17_500: caducan leader < 9_500 y alt ≤ 9_500; la ventana
        // común conserva 14 muestras del alt. Varios targets t+10_000 caen
        // más allá del último alt (se usa el último valor conocido).
        let ahora = 17_500.0;
        let lags = [
            0.0, 250.0, 500.0, 1_000.0, 2_000.0, 5_000.0, 7_000.0, 10_000.0, 12_345.0,
        ];
        comparar_rho(&leader, &alt, ahora, &lags, "empates/huecos/caducidad");
        // Target exacto sobre duplicados: lo = (1_000, 0.9), hi = (1_500, -0.3)
        // ⇒ (target - t0) = 0 y el valor es exactamente 0.9.
        let y = interp_lineal_antiguo(&alt, 1_000.0).unwrap();
        assert_eq!(y.to_bits(), 0.9f64.to_bits());
    }

    /// LEADLAG1 (b): alt vacío, de 1..11 muestras o íntegramente caducado.
    /// Todos deben devolver (0.0, 0), como el prechequeo anterior.
    #[test]
    fn leadlag1_alt_corto_vacio_o_caducado() {
        let mut leader = VecDeque::new();
        for i in 0..30 {
            leader.push_back((1_000.0 + i as f64 * 100.0, i as f64 - 15.0));
        }
        let lags = [0.0, 500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0];
        for n_alt in 0..12usize {
            let mut alt = VecDeque::new();
            for i in 0..n_alt {
                alt.push_back((2_000.0 + i as f64 * 100.0, (i as f64).sin()));
            }
            comparar_rho(&leader, &alt, 2_500.0, &lags, "alt corto");
            let (rho, n) = LeadLagAlphaEngine::rho_con_lag(&leader, &alt, 1_000.0, 2_500.0);
            assert_eq!((rho.to_bits(), n), (0.0f64.to_bits(), 0));
        }
        let mut alt_viejo = VecDeque::new();
        for i in 0..12 {
            alt_viejo.push_back((1_000.0 + i as f64, i as f64));
        }
        comparar_rho(&leader, &alt_viejo, 60_000.0, &lags, "alt caducado");
        let (rho, n) = LeadLagAlphaEngine::rho_con_lag(&leader, &alt_viejo, 1_000.0, 60_000.0);
        assert_eq!((rho.to_bits(), n), (0.0f64.to_bits(), 0));
    }

    /// LEADLAG1 (a): el slot del Vec se crea bajo demanda para coin_id
    /// alto (45), conserva la capacidad de `max_window`, aplica el reloj
    /// monotónico y la ventana, y no toca los demás slots.
    #[test]
    fn leadlag1_vec_por_coin_id_45_sin_hashmap() {
        let mut e = LeadLagAlphaEngine::new(20);
        assert!(e.alt_bufs.is_empty());
        e.push_alt(45, 1.25, 1_000.0);
        assert_eq!(e.alt_bufs.len(), 46);
        assert!(e.alt_bufs[..45].iter().all(|s| s.is_none()));
        let cap = {
            let b45 = e.alt_bufs[45].as_ref().unwrap();
            assert_eq!(b45.len(), 1);
            assert_eq!(b45[0], (1_000.0, 1.25));
            assert!(b45.capacity() >= 20);
            b45.capacity()
        };
        e.push_alt(45, -0.5, 1_000.0); // empate de ts: aceptado
        e.push_alt(45, 9.9, 999.0); // retrógrado: rechazado
        let b45 = e.alt_bufs[45].as_ref().unwrap();
        assert_eq!(b45.len(), 2);
        assert_eq!(b45.capacity(), cap);
        assert_eq!(b45.back().unwrap().1, -0.5);
        // Ventana: max_window = 20 ⇒ expulsa el frente más viejo.
        for i in 0..25 {
            e.push_alt(45, i as f64, 1_000.0 + i as f64);
        }
        let b45 = e.alt_bufs[45].as_ref().unwrap();
        assert_eq!(b45.len(), 20);
        assert_eq!(b45.front().unwrap().0, 1_005.0); // quedan 1_005..1_024
                                                     // Otro coin_id no toca el slot 45 ni alarga el Vec de más.
        e.push_alt(7, 0.1, 2_000.0);
        assert_eq!(e.alt_bufs.len(), 46);
        assert_eq!(e.alt_bufs[7].as_ref().unwrap().len(), 1);
        // La ruta pública usa el slot correcto sin entrar en pánico.
        let (_mom, div) = e.predict_altcoin_impulse_con_reloj(45, 0.0, 2_100.0);
        assert!(div.is_finite());
    }

    /// LEADLAG1 (b): premisa mecanizada — ambos relojes rechazan
    /// retrocesos y aceptan empates. Si esto cambia, los dos punteros
    /// dejan de ser equivalentes y este test debe fallar.
    #[test]
    fn leadlag1_reloj_monotonico_es_la_premisa_de_los_dos_punteros() {
        let mut e = LeadLagAlphaEngine::new(50);
        e.update_leader(true, 1.0, 10_000.0);
        e.update_leader(true, 2.0, 9_999.0); // rechazado
        assert_eq!(e.btc_buf.len(), 1);
        assert_eq!(e.btc_buf[0], (10_000.0, 1.0));
        e.update_leader(true, 3.0, 10_000.0); // empate: aceptado
        assert_eq!(e.btc_buf.len(), 2);
        e.push_alt(11, 0.5, 20_000.0);
        e.push_alt(11, 0.6, 19_999.0); // rechazado
        let alt = e.alt_bufs[11].as_ref().unwrap();
        assert_eq!(alt.len(), 1);
        assert_eq!(alt[0], (20_000.0, 0.5));
    }
}
