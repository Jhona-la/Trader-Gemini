use quantum_arena::GlobalArena;
use std::sync::atomic::Ordering;

/// FASE 8: Portfolio Orchestrator (Capa 3)
/// Responsable de analizar la exposición cruzada (correlación direccional) en todo el portafolio
/// y bloquear posiciones (Flash Crash Protection) si el riesgo se vuelve asimétrico o sistémico.
pub struct PortfolioOrchestrator<'a> {
    arena: &'a GlobalArena,
}

struct CapacidadCartera {
    propia: Option<quantum_arena::dimensionable::ClaveReserva>,
    disponible: f64,
    corte_margen_ms: u64,
    sesion: u64,
}

impl<'a> PortfolioOrchestrator<'a> {
    pub fn new(arena: &'a GlobalArena) -> Self {
        Self { arena }
    }

    /// F1-083: Límite de exposición continuo C1 sobre el régimen adverso (D-641 / P2).
    ///
    /// Para p_sys in [0.0, 0.80]:
    ///   E(P) = cushion - 0.25 * max(p_coin, p_sys) (contracción lineal canónica,
    ///   preserva exactamente las cotas contractuales auditadas: coin_flux=1.0 -> C-0.25,
    ///   p_sys=0.40 -> C-0.10, p_sys=0.60 -> C-0.15, p_sys=0.80 -> C-0.20).
    ///
    /// Para p_sys in (0.80, 0.90):
    ///   Hermite cúbico C1 suave en p_sys: conecta el valor y_0 = cushion - 0.25 * max(p_coin, 0.80)
    ///   con derivada dE/d(p_sys) = -0.25 hasta aterrizar suavemente en (0.90, 0.0) con derivada 0.0.
    ///   Erradica por completo el acantilado discontinuo de ~76% de capital (F1-083) y
    ///   previene órdenes suicidas de ~$9.85 USD sobre cuentas micro de $13 USD a p=0.899.
    ///
    /// Para p_sys >= 0.90:
    ///   E(P) = 0.0 (extinción natural y suave del margen direccional ante riesgo macro extremo).
    #[inline(always)]
    pub fn continuous_exposure_limit(cushion: f64, p_coin: f64, p_sys: f64) -> f64 {
        if !cushion.is_finite() || cushion <= 0.0 {
            return 0.0;
        }
        let coin = if p_coin.is_finite() {
            p_coin.clamp(0.0, 1.0)
        } else {
            return 0.0;
        };
        let sys = if p_sys.is_finite() {
            p_sys.max(0.0)
        } else {
            return 0.0;
        };

        if sys <= 0.80 {
            let adverse = coin.max(sys);
            (cushion - 0.25 * adverse).max(0.0)
        } else if sys < 0.90 {
            let u = (sys - 0.80) / 0.10;
            let y0 = (cushion - 0.25 * coin.max(0.80)).max(0.0);
            let s0 = -0.025; // dE/du = (dE/dp_sys) * 0.10 = -0.25 * 0.10
            let u2 = u * u;
            let u3 = u2 * u;
            let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            let h10 = u3 - 2.0 * u2 + u;
            (h00 * y0 + h10 * s0).max(0.0)
        } else {
            0.0
        }
    }

    /// Calcula el margen máximo admisible que la cartera puede alojar para una nueva posición,
    /// respetando tanto el límite de exposición bruta como el direccional y las presiones sistémicas.
    #[inline]
    pub fn available_margin_headroom(
        &self,
        intent_is_long: bool,
        min_notional_simbolo: f64,
    ) -> f64 {
        if self.arena.cartera_uso.load(Ordering::Acquire) {
            return self.margen_cartera_publicado_para_orden(
                intent_is_long,
                min_notional_simbolo,
                None,
            );
        }
        self.calcular_margen(intent_is_long, min_notional_simbolo, None)
    }

    pub fn margen_cartera_publicado_para_orden(
        &self,
        intent_is_long: bool,
        min_notional_simbolo: f64,
        propia: Option<quantum_arena::dimensionable::ClaveReserva>,
    ) -> f64 {
        let Some(margen) = self.arena.margen_cartera_publicado() else {
            return 0.0;
        };
        self.margen_cartera_para_orden(
            intent_is_long,
            min_notional_simbolo,
            propia,
            margen.disponible,
            margen.corte_ms,
            margen.sesion,
        )
    }

    pub fn margen_cartera_para_orden(
        &self,
        intent_is_long: bool,
        min_notional_simbolo: f64,
        propia: Option<quantum_arena::dimensionable::ClaveReserva>,
        disponible: f64,
        corte_margen_ms: u64,
        sesion: u64,
    ) -> f64 {
        if self.arena.capital_incompleto.load(Ordering::Acquire)
            || !disponible.is_finite()
            || disponible <= 0.0
            || corte_margen_ms == 0
        {
            return 0.0;
        }
        self.calcular_margen(
            intent_is_long,
            min_notional_simbolo,
            Some(CapacidadCartera {
                propia,
                disponible,
                corte_margen_ms,
                sesion,
            }),
        )
    }

    fn calcular_margen(
        &self,
        intent_is_long: bool,
        min_notional_simbolo: f64,
        cartera: Option<CapacidadCartera>,
    ) -> f64 {
        let capital = self.arena.unified_capital.load(Ordering::Relaxed);
        if !capital.is_finite() || capital <= 0.0 {
            return 0.0;
        }
        let p_crash = self.arena.regime_p_crash.load(Ordering::Relaxed);
        let p_bull = self.arena.regime_p_bull.load(Ordering::Relaxed);
        let p_chaos = self.arena.regime_p_chaos.load(Ordering::Relaxed);
        if !p_crash.is_finite() || !p_bull.is_finite() || !p_chaos.is_finite() {
            return 0.0;
        }
        let mut directional_max = 0.0f64;
        for coin in self.arena.coins.iter() {
            let tide = coin.spectral_coherence.load(Ordering::Relaxed);
            let flux = coin.spectral_crash_flux.load(Ordering::Relaxed);
            if !tide.is_finite() || !flux.is_finite() {
                return 0.0;
            }
            if (intent_is_long && tide < 0.0) || (!intent_is_long && tide > 0.0) {
                directional_max = directional_max.max(flux);
            }
        }
        let directional_adverse = if intent_is_long { p_crash } else { p_bull };
        let systemic_pressure = directional_adverse.max(0.50 * p_chaos.clamp(0.0, 1.0));

        let escasez = crate::capital_regime::micro_weight(
            capital,
            crate::capital_regime::effective_min_notional(min_notional_simbolo),
        );
        let cushion = crate::capital_regime::margin_cushion(
            self.arena.config.margin_cushion_pct.load(Ordering::Relaxed),
            escasez,
        );
        // F1-083: manifold continuo C1 sin acantilado ni piso muerto .max(0.05)
        let exposure_limit =
            Self::continuous_exposure_limit(cushion, directional_max, systemic_pressure);

        let max_capital = capital * exposure_limit;

        let mut total_long_margin = 0.0;
        let mut total_short_margin = 0.0;
        let mut no_reflejado = 0.0;
        for (coin_id, coin) in self.arena.coins.iter().enumerate() {
            for (slot, pos) in coin.positions.slots().into_iter().enumerate() {
                if pos.is_open() {
                    if cartera.as_ref().and_then(|c| c.propia).is_some_and(|r| {
                        r.coin_id == coin_id
                            && r.slot == slot
                            && r.generation == pos.generation.load(Ordering::Acquire)
                    }) {
                        continue;
                    }
                    let margin = pos.margin_used.load(Ordering::Relaxed);
                    if !margin.is_finite() || margin < 0.0 {
                        return 0.0;
                    }
                    if cartera.as_ref().is_some_and(|c| {
                        if !pos.exchange_confirmed.load(Ordering::Acquire) {
                            return true;
                        }
                        let fill_ms = pos.marca_fill_entrada_ms.load(Ordering::Acquire);
                        fill_ms == 0
                            || fill_ms >= c.corte_margen_ms
                            || pos.sesion_fill_entrada.load(Ordering::Acquire) != c.sesion
                    }) {
                        no_reflejado += margin;
                    }
                    if pos.is_long.load(Ordering::Relaxed) {
                        total_long_margin += margin;
                    } else {
                        total_short_margin += margin;
                    }
                }
            }
        }

        let gross_headroom = (max_capital - (total_long_margin + total_short_margin)).max(0.0);
        let dir_headroom = if intent_is_long {
            (max_capital - total_long_margin).max(0.0)
        } else {
            (max_capital - total_short_margin).max(0.0)
        };
        let disponible_local = gross_headroom.min(dir_headroom);
        if let Some(cartera) = cartera {
            disponible_local.min((cartera.disponible - no_reflejado).max(0.0))
        } else {
            disponible_local
        }
    }

    /// D148: guarda común de `allow_trade` hasta el cálculo del headroom.
    /// Devuelve `false` exactamente en los mismos casos que la primera
    /// mitad de `allow_trade` (margen, capital, drawdown y vetos de
    /// régimen); no calcula exposición.
    #[inline(always)]
    fn admision_previa(
        &self,
        intent_is_long: bool,
        required_margin: f64,
        regime: crate::regime::MarketRegime,
    ) -> bool {
        if !required_margin.is_finite() || required_margin <= 0.0 {
            return false;
        }
        // Unknown financial state is not zero exposure. Preserve the existing
        // collateral policy only inside its declared finite domain.
        let capital = self.arena.unified_capital.load(Ordering::Relaxed);
        let drawdown_budget = self
            .arena
            .config
            .global_max_drawdown
            .load(Ordering::Relaxed);
        if !capital.is_finite()
            || capital <= 0.0
            || !drawdown_budget.is_finite()
            || !(0.0..=1.0).contains(&drawdown_budget)
        {
            return false;
        }
        // Regime Orchestration (Fase 13: Kill-Switch macro)
        let p_crash = self.arena.regime_p_crash.load(Ordering::Relaxed);
        let p_bull = self.arena.regime_p_bull.load(Ordering::Relaxed);
        let p_chaos = self.arena.regime_p_chaos.load(Ordering::Relaxed);
        if !p_crash.is_finite() || !p_bull.is_finite() || !p_chaos.is_finite() {
            return false;
        }

        let systemic_crash_veto = p_crash >= 0.90;
        // F1-119: En producción viva, el símplex continuo (p_crash >= 0.90) gobierna el veto duro.
        // fallback_discrete_veto actúa como red de seguridad para fixtures de prueba y arranque en frío
        // donde p_crash aún no ha sido inicializado por el pipeline continuo (p_crash <= 0.0).
        let fallback_discrete_veto = p_crash <= 0.0 && regime == crate::regime::MarketRegime::Crash;
        if (systemic_crash_veto || fallback_discrete_veto) && intent_is_long {
            return false; // Bloqueo absoluto de compras en caída libre sistémica.
        }

        let systemic_squeeze_veto = p_bull >= 0.90;
        if systemic_squeeze_veto && !intent_is_long {
            return false; // Bloqueo absoluto de ventas en euforia sistémica.
        }
        true
    }

    /// D148: idéntico a `allow_trade` pero reutiliza un `headroom` ya
    /// calculado por el llamador con los MISMOS argumentos
    /// (`intent_is_long`, `min_notional_simbolo`). Evita recomputar
    /// `available_margin_headroom` cuando el evaluador ya lo midió en la
    /// misma evaluación. Si el headroom recibido es el que devolvería la
    /// función en ese instante, el veredicto es bit a bit el mismo.
    #[inline(always)]
    pub fn allow_trade_with_headroom(
        &self,
        intent_is_long: bool,
        required_margin: f64,
        regime: crate::regime::MarketRegime,
        min_notional_simbolo: f64,
        headroom: f64,
    ) -> bool {
        if !self.admision_previa(intent_is_long, required_margin, regime) {
            return false;
        }
        let _ = min_notional_simbolo;
        if !headroom.is_finite() || headroom <= 0.0 {
            return false;
        }
        required_margin <= headroom + 1e-9
    }

    /// Evalúa si el portafolio permite la apertura de una nueva posición direccional
    #[inline(always)]
    pub fn allow_trade(
        &self,
        intent_is_long: bool,
        required_margin: f64,
        regime: crate::regime::MarketRegime,
        // D-750 — NOCIONAL MÍNIMO DEL SÍMBOLO QUE SE PRETENDE ABRIR.
        //
        // La escasez de capital que estrecha el colchón de margen se medía
        // contra `arena.config.min_notional`, literal 5,0 que nadie escribe
        // nunca. El mínimo real lo publica el exchange por símbolo y el
        // evaluador ya lo tiene resuelto cuando llega aquí: se lo pasa, en vez
        // de que esta capa vuelva a leer el número congelado.
        min_notional_simbolo: f64,
    ) -> bool {
        if !self.admision_previa(intent_is_long, required_margin, regime) {
            return false;
        }
        let headroom = self.available_margin_headroom(intent_is_long, min_notional_simbolo);
        if !headroom.is_finite() || headroom <= 0.0 {
            return false;
        }
        required_margin <= headroom + 1e-9
    }
}
