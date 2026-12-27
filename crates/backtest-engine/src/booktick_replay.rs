//! REPLAY DE BOOK-TICKS REALES (REHAB-2b / X-006) — el motor honesto del GA.
//!
//! QUÉ: reproduce el núcleo de `audit_forensic_backtest` como función de
//!      biblioteca para que la EVOLUCIÓN promocione genomas evaluados contra
//!      microestructura REAL y el MISMO camino de entrada que producción.
//! POR QUÉ (hallazgo X-006): el GA seleccionaba contra micro-ticks
//!      sintéticos (puente browniano al cierre conocido, OFI fabricado,
//!      omni congelado, timestamps uniformes, maker flag inventado) — el
//!      "edge" evolucionado era ajuste a artefactos de la síntesis.
//! FIDELIDAD con el forense y con producción:
//!      - cada tick de disco (ts, bid, ask, bq, aq) → DOS eventos del core
//!        (depth + trade con maker heurístico price<=bid) — idéntico al
//!        forense; el core es el MISMO GodEngineCore::process_event de live.
//!      - slippage penalizado por ATR real (no fijo).
//!      - omni: 6 series FRED históricas reales por fecha (step-function) —
//!        las mismas de producción (F4.1); sin red ⇒ omni neutro documentado.
//!      - fees: los del genoma/arena (ya piso-realistas post-F3.4).
//!      - panel (LC-F0-20): comisiones, PnL bruto, WR antes de comisiones y
//!        turnover salen del recibo de cada cierre del núcleo
//!        (`take_local_close_accounting`), no de una tarifa supuesta.
//!      - sin relojes falsos: event_time = ts REAL del tick de disco.
//!      - B3.19 SIZING: cada entrada pasa por la MISMA envolvente Kelly
//!        bayesiana del host (D-442 stop real + D-116 bootstrap/autoridad +
//!        D-382 leverage-adapt/margin-guard) — ver `live_envelope_gate`.
//!
//! SEMÁNTICA DE SL (auditoría B3.19, tarea 2): el exit del core se evalúa
//! en CADA `process_event` (depth y trade — dos veces por tick en modo
//! doble): `pnl_pct <= -sl` corta y el fill se ACOTA a `sl_price`
//! (`mid.min(sl)` para long) ANTES de la física; `calculate_exit` después
//! empeora el fill taker (slippage + latencia), igual que un bracket
//! stop-market real resbala en el exchange. Los ZOMBIE tampoco exceden el
//! SL en bruto (mismo cap). Única diferencia estructural con el vivo: en
//! huecos SIN ticks el replay no puede cortar (no hay dato) mientras el
//! bracket del exchange sí dispararía — inherente al replay por datos, no
//! un hueco de código (no se "corrige": sería inventar precios).

use god_engine_core::GodEngineCore;
use quantum_arena::GlobalArena;
use quantum_arena::genome::SuperGenotype;
use risk_engine::kelly_envelope::RiskEnvelope;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use god_engine_core::entry_reservation::{EntryReservation, ReservationError};

struct VisibleIoc<'a> {
    tick: &'a ReplayTick,
    remaining_bid: f64,
    remaining_ask: f64,
}

impl<'a> VisibleIoc<'a> {
    fn new(tick: &'a ReplayTick) -> Self {
        Self {
            tick,
            remaining_bid: tick.bid_qty,
            remaining_ask: tick.ask_qty,
        }
    }

    fn settle(
        &mut self,
        arena: &GlobalArena,
        reservation: &EntryReservation,
        is_long: bool,
        limit: f64,
        requested: f64,
    ) -> Result<f64, ReservationError> {
        let (quote, remaining) = if is_long {
            (self.tick.ask, &mut self.remaining_ask)
        } else {
            (self.tick.bid, &mut self.remaining_bid)
        };
        let crosses = if is_long { limit >= quote } else { limit <= quote };
        let step = quantum_arena::symbol_registry::try_spec(reservation.coin_id)
            .map(|spec| spec.step_size);
        let filled = if limit.is_finite()
            && limit > 0.0
            && quote.is_finite()
            && quote > 0.0
            && crosses
            && requested.is_finite()
            && requested > 0.0
            && remaining.is_finite()
            && *remaining > 0.0
        {
            if requested <= *remaining {
                requested
            } else if let Some(step) = step.filter(|value| value.is_finite() && *value > 0.0) {
                floor_visible_quantity(*remaining, step)
            } else {
                0.0
            }
        } else {
            0.0
        };
        if filled == 0.0 {
            reservation.cancel(arena)?;
        } else {
            reservation.confirmar_llenado(arena, Some(filled))?;
            *remaining -= filled;
        }
        Ok(filled)
    }
}

// Only reduce a proposed order when the book limits it. If binary rounding
// pushes the product above the displayed size, back off by one lot.
fn floor_visible_quantity(visible: f64, step: f64) -> f64 {
    let lots = (visible / step).floor();
    let rounded = lots * step;
    if !rounded.is_finite() || rounded <= 0.0 {
        0.0
    } else if rounded <= visible {
        rounded
    } else {
        (lots - 1.0) * step
    }
}

#[cfg(test)]
mod visible_ioc_contract {
    use super::*;
    use quantum_arena::position::PositionHorizon;

    fn dos_compras(limites: [f64; 2]) -> [f64; 2] {
        let _entorno = crate::entorno_replay::nativo();
        let arena = GlobalArena::build_in_own_stack(1_000.0);
        let tick = ReplayTick {
            ts_ms: 1_700_000_000_000,
            bid: 99.0,
            ask: 100.0,
            bid_qty: 4.0,
            ask_qty: 3.0,
        };
        let mut libro = VisibleIoc::new(&tick);
        std::array::from_fn(|slot| {
            let posicion = arena.coins[0].positions.get_slot(slot);
            assert!(posicion.open_with_fee(
                true,
                100.0,
                2.0,
                16.0,
                tick.ts_ms,
                110.0,
                90.0,
                PositionHorizon::Continuous,
                0.6,
                0.6,
                0.125,
            ));
            arena.used_margin.fetch_add(16.0, Ordering::Relaxed);
            arena.unified_capital.fetch_sub(0.125, Ordering::Relaxed);
            let reserva = EntryReservation {
                coin_id: 0,
                slot,
                generation: posicion.generation.load(Ordering::Acquire),
                symbol: quantum_arena::symbol_registry::try_symbol(0).unwrap(),
            };
            let llenado = libro
                .settle(&arena, &reserva, true, limites[slot], 2.0)
                .unwrap();
            assert_eq!(posicion.is_open(), llenado > 0.0);
            if llenado > 0.0 {
                assert_eq!(posicion.quantity.load(Ordering::Acquire), llenado);
            }
            llenado
        })
    }

    #[test]
    fn dos_compras_de_dos_comparten_tres_unidades() {
        assert_eq!(dos_compras([100.0, 100.0]), [2.0, 1.0]);
    }

    #[test]
    fn sin_cruce_no_hay_llenado_ni_consumo() {
        assert_eq!(dos_compras([99.0, 100.0]), [0.0, 2.0]);
    }

    #[test]
    fn operaciones_y_cantidades_ausentes_no_son_libro() {
        let fila = ReplayTick {
            ts_ms: 1,
            bid: 99.0,
            ask: 100.0,
            bid_qty: 0.25,
            ask_qty: 1.25,
        };
        let genoma = SuperGenotype::new_baseline(0.0002, 0.0005);
        let mut cfg = ReplayConfig {
            trade_only: true,
            ..Default::default()
        };
        for cantidad in [1.25, 0.0, f64::NAN, f64::INFINITY, -1.0] {
            let ticks = [
                fila,
                ReplayTick {
                    ask_qty: cantidad,
                    ..fila
                },
            ];
            assert!(matches!(
                run_booktick_replay_with_visible_ioc(&ticks, &genoma, None, &cfg),
                Err(ReplayIocError::TradeOnly)
            ));
            cfg.trade_only = false;
        }
    }

    #[test]
    fn la_referencia_rentable_nunca_sustituye_al_visible() {
        let referencia = ReplayStats {
            net_pnl: 10.0,
            final_capital: 110.0,
            ..Default::default()
        };
        let perdida = ReplayStats {
            net_pnl: -2.0,
            final_capital: 98.0,
            ..Default::default()
        };
        let visible =
            mostrar_comparacion("IS", referencia, Ok((perdida, Default::default()))).unwrap();
        assert_eq!(visible.net_pnl, -2.0);
        assert!(!visible.aprueba());
        for error in [
            ReplayIocError::TradeOnly,
            ReplayIocError::MissingReservation,
        ] {
            assert!(mostrar_comparacion("OOS", referencia, Err(error)).is_none());
        }
    }

    #[test]
    fn visible_liquidity_below_one_lot_cannot_fill() {
        assert_eq!(floor_visible_quantity(0.0004, 0.001), 0.0);
        assert_eq!(floor_visible_quantity(0.2504, 0.001), 0.25);
    }

    #[test]
    fn partial_fill_settles_the_reservation_and_cancels_the_remainder() -> Result<(), String> {
        let _entorno = crate::entorno_replay::nativo();
        let symbol = quantum_arena::symbol_registry::try_symbol(0)
            .ok_or("registered replay symbol missing")?;
        let arena = GlobalArena::build_in_own_stack(1_000.0);
        let tick = ReplayTick {
            ts_ms: 1_700_000_000_000,
            bid: 99.0,
            ask: 100.0,
            bid_qty: 1.0,
            ask_qty: 0.25,
        };
        let mut book = VisibleIoc::new(&tick);

        for slot in 0..2 {
            let position = arena.coins[0].positions.get_slot(slot);
            assert!(position.open_with_fee(
                true, 100.0, 1.0, 16.0, tick.ts_ms, 110.0, 90.0,
                PositionHorizon::Continuous, 0.6, 0.6, 0.125,
            ));
            arena.used_margin.fetch_add(16.0, Ordering::Relaxed);
            arena.unified_capital.fetch_sub(0.125, Ordering::Relaxed);
            let reservation = EntryReservation {
                coin_id: 0,
                slot,
                generation: position.generation.load(Ordering::Acquire),
                symbol: symbol.clone(),
            };
            let executed = book
                .settle(&arena, &reservation, true, 100.0, 1.0)
                .map_err(|err| format!("could not settle IOC: {err:?}"))?;

            if slot == 0 {
                assert_eq!(executed, 0.25, "visible ask fills only a quarter");
                assert!(position.is_open());
                assert_eq!(position.quantity.load(Ordering::Acquire), 0.25);
                assert_eq!(position.entry_fee.load(Ordering::Acquire), 0.03125);
            } else {
                assert_eq!(executed, 0.0, "another event cannot refill the same ask");
                assert!(!position.is_open(), "zero execution cancels the reservation");
            }
            assert_eq!(arena.used_margin.load(Ordering::Acquire), 4.0);
            assert_eq!(arena.unified_capital.load(Ordering::Acquire), 999.96875);
        }
        Ok(())
    }
}

/// Tick de libro en disco (repr exacto de *_ticks.bin de parquet_to_bin).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplayTick {
    pub ts_ms: u64,
    pub bid: f64,
    pub ask: f64,
    pub bid_qty: f64,
    pub ask_qty: f64,
}

/// Historia macro FRED: series (día-desde-epoch, valor) por índice de slot.
pub struct OmniHistory {
    series: [Vec<(i64, f64)>; 6],
}

impl OmniHistory {
    /// Descarga las 6 series FRED (histórico COMPLETO). B3.16 — FALLBACK A
    /// ARCHIVO: con FRED bloqueado (fingerprint TLS de esta red), el replay
    /// corría con omni NEUTRO mientras los modelos entrenaron con macro
    /// REAL — los splits 44-47 evaluaban en 0. Si la red falla, se leen
    /// data/macro/{SP500,NASDAQ,VIX,DXY}.csv (macro_history_sync, Yahoo
    /// v8: mismos cierres). DGS10/OIL quedan neutros (sin fuente local).
    pub fn fetch() -> Option<OmniHistory> {
        let ids = [
            "SP500",
            "NASDAQCOM",
            "VIXCLS",
            "DGS10",
            "DTWEXBGS",
            "DCOILWTICO",
        ];
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .ok()?;
        let mut series: [Vec<(i64, f64)>; 6] = Default::default();
        let mut net_ok = true;
        for (i, id) in ids.iter().enumerate() {
            let url = format!("https://fred.stlouisfed.org/graph/fredgraph.csv?id={}", id);
            match client.get(&url).send().and_then(|r| r.text()) {
                Ok(csv) => {
                    let mut parsed: Vec<(i64, f64)> = csv
                        .lines()
                        .skip(1)
                        .filter_map(|l| {
                            let mut p = l.split(',');
                            let d = p.next()?.trim();
                            let v = p.next()?.trim().parse::<f64>().ok()?;
                            // fecha → días desde epoch ( YYYY-MM-DD )
                            let mut it = d.split('-');
                            let y: i64 = it.next()?.parse().ok()?;
                            let m: i64 = it.next()?.parse().ok()?;
                            let dd: i64 = it.next()?.parse().ok()?;
                            // días civiles → epoch (Hinnant, sin deps)
                            let yy = if m <= 2 { y - 1 } else { y };
                            let era = if yy >= 0 { yy } else { yy - 399 } / 400;
                            let yoe = yy - era * 400;
                            let mp = (m + 9) % 12;
                            let doy = (153 * mp + 2) / 5 + dd - 1;
                            let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
                            let days = era * 146_097 + doe - 719_468;
                            Some((days, v))
                        })
                        .collect();
                    parsed.sort_by_key(|(d, _)| *d);
                    series[i] = parsed;
                }
                Err(_) => {
                    net_ok = false;
                    continue;
                }
            }
        }
        if !net_ok {
            // Fallback local: (slot FRED, tag de archivo en data/macro).
            let local: [(usize, &str); 4] = [(0, "SP500"), (1, "NASDAQ"), (2, "VIX"), (4, "DXY")];
            for (slot, tag) in local {
                if series[slot].is_empty() {
                    if let Ok(content) = std::fs::read_to_string(format!("data/macro/{tag}.csv")) {
                        let parsed: Vec<(i64, f64)> = content
                            .lines()
                            .skip(1)
                            .filter_map(|l| {
                                let mut p = l.split(',');
                                let ms: i64 = p.next()?.trim().parse().ok()?;
                                let v: f64 = p.next()?.trim().parse().ok()?;
                                Some((ms / 86_400_000, v))
                            })
                            .collect();
                        if !parsed.is_empty() {
                            series[slot] = parsed;
                        }
                    }
                }
            }
            let filled = series.iter().filter(|s| !s.is_empty()).count();
            println!(
                "   📎 FRED sin red — omni desde data/macro (Yahoo): {filled}/6 series reales, resto neutro"
            );
        }
        Some(OmniHistory { series })
    }

    fn value_at(&self, slot: usize, day: i64) -> f64 {
        let s = &self.series[slot];
        match s.binary_search_by_key(&day, |&(d, _)| d) {
            Ok(i) => s[i].1,
            // No observation was available yet. Preserve the legacy neutral
            // missing-data sentinel, never backfill from a future date.
            Err(0) => 0.0,
            Err(i) => s[i - 1].1,
        }
    }

    fn day_of(ts_ms: u64) -> i64 {
        (ts_ms / 86_400_000) as i64
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ReplayConfig {
    pub initial_capital: f64,
    /// Prefix length in tape rows: observations update features once, but no
    /// entries are allowed until this exact boundary (independent of tape length).
    /// This is not a claim that all slow-scale estimators are already ready.
    pub warmup_ticks: usize,
    /// MODO TRADE-ONLY: no enviar eventos depth con bid/ask sintético (las
    /// features de microestructura del motor se diseñaron para bookTicker
    /// REAL; con bid/ask derivado de trades producen OBI/OFI plano/artificial
    /// que contamina las señales). En trade-only, SOLO se envía el evento de
    /// trade (is_trade=true) — las features de precio/volumen/ATR/Hurst/
    /// espectral funcionan correctamente sin el libro.
    pub trade_only: bool,
    /// XLVI·H (DIV-1, auditoría bt↔vivo): fracción de ATR con la que el
    /// harness ENSANCHA el libro antes de alimentar el core
    /// (`sim_bid = bid − frac·ATR`, `sim_ask = ask + frac·ATR`). El host
    /// vivo alimenta precios CRUDOS — este desplazamiento es un sesgo
    /// bt-only que contamina las features de libro y DUPLICA el slippage
    /// que la física del core ya cobra en los fills.
    ///
    /// - `0.10` (default): comportamiento histórico — la aptitud que la
    ///   evolución ha medido hasta aquí. NO cambiar el default sin
    ///   re-baseline del oráculo T-1.
    /// - `0.0`: paridad de features con el vivo (libro crudo — `bid − 0.0`
    ///   es bit-idéntico); el slippage de fills queda SÓLO en la física
    ///   del core (`calculate_market_entry`). Usar en A/B para cuantificar
    ///   el doble-conteo (ver docs/AUDITORIA_BT_VIVO_2026-09-28.md).
    pub shift_atr_frac: f64,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            initial_capital: 13.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: 0.10,
        }
    }
}

/// SOL-R4-01 (Sol, medición 2026-10-15 — fix GLM 124): causa de fin del
/// replay. Antes el corte por ruina y el agotamiento de cinta eran
/// INDISTINGUIBLES y el panel anualizaba la cinta COMPLETA pese al break
/// (fixture 5-de-10 días de Sol: anualización ×2.000000 exacta,
/// turnover/día +100%).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReplayCloseReason {
    /// Guard degenerado (cinta corta tras warmup): NO corrió replay —
    /// centinela «sin replay» (final_capital=0.0 no es capital medido),
    /// distinto de ruina.
    NoReplay,
    /// Agotamiento de la cinta — camino completo ejecutado.
    #[default]
    TapeEnd,
    /// Break por ruina: unified_capital <= 0 a mitad de cinta.
    Ruin,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ReplayStats {
    pub trades: u64,
    pub wins_net: u64,
    /// LC-F0-20: cierres con bruto (neto + comisiones del recibo) > 0. Sólo
    /// cuenta los cierres con recibo; ver `closes_without_receipt`.
    pub wins_gross: u64,
    pub net_pnl: f64,
    /// LC-F0-20: neto + comisiones cobradas, sobre los cierres con recibo.
    pub gross_pnl: f64,
    /// LC-F0-20: comisiones que COBRÓ el núcleo (entrada + salida, según el
    /// recibo de cada cierre), no una estimación; el nombre es histórico.
    pub fees_est: f64,
    /// LC-F0-20: cierres sin recibo del núcleo. No entran en `fees_est`,
    /// `gross_pnl`, `wins_gross` ni en el turnover (nunca se les supone una
    /// tarifa); con este contador > 0, `gross_pnl − fees_est` difiere de
    /// `net_pnl` exactamente en el neto de esos cierres.
    pub closes_without_receipt: u64,
    pub final_capital: f64,
    pub max_dd: f64,
    /// Sharpe por trade (media/σ de PnL neto).
    pub sharpe: f64,
    /// true si el omni fue neutro (sin red al cargar FRED).
    pub omni_neutral: bool,
    /// B3.19 — entradas VETADAS por la envolvente D-442/margin-guards
    /// (rollback inmediato, paridad con los aborts del host en vivo).
    pub envelope_vetoes: u64,
    /// SOL-R5-02 (GLM 123): posiciones abiertas al cierre de la cinta
    /// (conteo por moneda) — el MTM del capital final las valúa; este
    /// campo lo hace auditable.
    pub open_positions_end: usize,
    /// SOL-R5-02 (GLM 123): PnL no realizado (neto de fricción de
    /// salida estimada) añadido al capital final por el MTM.
    pub mtm_unrealized_pnl: f64,
    /// SOL-R4-01 (GLM 124): ticks de la cinta EJECUTADOS de verdad (el
    /// break por ruina corta el loop antes del final). El primer tick
    /// procesado siempre es ticks[0] — derivable, no se duplica.
    pub executed_ticks: u64,
    /// SOL-R4-01 (GLM 124): ts del ÚLTIMO tick procesado. El panel
    /// anualiza `executed_last_ts − ticks[0].ts_ms`, no la cinta.
    pub executed_last_ts: u64,
    /// SOL-R4-01 (GLM 124): por qué terminó el replay (ruina vs cinta
    /// vs guard degenerado — antes indistinguibles).
    pub close_reason: ReplayCloseReason,
    /// XLVIII·A — panel ex-post de la meta re-encuadrada (CAGR, Sharpe/
    /// Sortino anualizados, Calmar, MaxDD, CVaR95, turnover, WR, PF).
    pub metrics: crate::metrics::ExPostMetrics,
    /// D147 (EN SOMBRA) — entradas abiertas por motivo de EV ex ante
    /// (`ev_ex_ante` de la orden validada: >0 positivo, <=0 no positivo,
    /// None sin_ev). Espejo de los contadores del núcleo.
    pub ev_positivo: u64,
    pub ev_no_positivo: u64,
    pub ev_sin_ev: u64,
    /// D147 (EN SOMBRA) — cierres y PnL neto acumulado por cohorte EV:
    /// `pos` = EV > 0, `neg` = EV <= 0, `sin` = sin_ev. Permite sumar el
    /// resultado neto de las operaciones con EV <= 0 frente a EV > 0.
    pub ev_cierres_pos: u64,
    pub ev_cierres_neg: u64,
    pub ev_cierres_sin: u64,
    pub ev_neto_pos: f64,
    pub ev_neto_neg: f64,
    pub ev_neto_sin: f64,
}

impl ReplayStats {
    pub fn aprueba(&self) -> bool {
        self.close_reason == ReplayCloseReason::TapeEnd
            && self.final_capital.is_finite()
            && self.final_capital > 0.0
            && self.net_pnl.is_finite()
            && self.net_pnl > 0.0
    }

    pub fn wr_net(&self) -> f64 {
        if self.trades > 0 {
            self.wins_net as f64 / self.trades as f64
        } else {
            0.0
        }
    }
    /// LC-F0-20: WR antes de comisiones sobre los cierres con recibo (los
    /// únicos con bruto conocido).
    pub fn wr_gross(&self) -> f64 {
        let con_recibo = self.trades.saturating_sub(self.closes_without_receipt);
        if con_recibo > 0 {
            self.wins_gross as f64 / con_recibo as f64
        } else {
            0.0
        }
    }
    pub fn roi_net(&self, capital: f64) -> f64 {
        if capital > 0.0 {
            self.net_pnl / capital
        } else {
            0.0
        }
    }
}

/// LC-F0-20: recibo local de un cierre del núcleo (contabilidad de la
/// propuesta de cierre, no liquidación del exchange).
pub(crate) type ReciboDeCierre = god_engine_core::close_accounting::LocalCloseAccounting;

/// LC-F0-20: el recibo que el núcleo emitió con un cierre, si es de ESE cierre.
///
/// El núcleo deja el recibo en la misma llamada que devuelve el cierre y lo
/// borra al empezar la siguiente (`process_tick_dual`): el llamador lo toma
/// justo después de cada `process_event`. Se acepta sólo si es de ese evento
/// (mismo reloj) y de esa cantidad cerrada (mismos bits), con importes finitos
/// y precios positivos. Las comisiones pueden ser negativas (rebate). Un cierre
/// sin recibo válido devuelve `None`: el panel lo cuenta aparte y nunca lo
/// rellena con una tarifa supuesta.
pub(crate) fn recibo_del_cierre(
    recibo: Option<ReciboDeCierre>,
    event_time_ms: u64,
    qty_cerrada: f64,
) -> Option<ReciboDeCierre> {
    recibo.filter(|r| {
        r.event_time_ms == event_time_ms
            && r.quantity.to_bits() == qty_cerrada.to_bits()
            && r.total_fees().is_finite()
            && r.entry_price.is_finite()
            && r.entry_price > 0.0
            && r.exit_price.is_finite()
            && r.exit_price > 0.0
    })
}

/// LC-F0-20: acumulado del panel (comisiones, bruto, WR antes de comisiones y
/// turnover) según los recibos del núcleo. Una sola fuente para el replay de
/// libro y el camino nativo; el neto y la caja siguen siendo los del núcleo.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PanelDeRecibos {
    /// Σ (comisión de entrada + comisión de salida) cobradas.
    pub(crate) fees: f64,
    /// Σ (neto + comisiones) de los cierres con recibo.
    pub(crate) gross: f64,
    pub(crate) wins_gross: u64,
    /// Nocional operado: qty·entrada + qty·salida de cada cierre.
    pub(crate) turnover_notional: f64,
    pub(crate) sin_recibo: u64,
}

impl PanelDeRecibos {
    pub(crate) fn registrar(&mut self, pnl_net: f64, recibo: Option<ReciboDeCierre>) {
        match recibo {
            Some(r) => {
                let comisiones = r.total_fees();
                let bruto = pnl_net + comisiones;
                self.fees += comisiones;
                self.gross += bruto;
                if bruto > 0.0 {
                    self.wins_gross += 1;
                }
                self.turnover_notional += r.quantity * r.entry_price + r.quantity * r.exit_price;
            }
            None => self.sin_recibo += 1,
        }
    }
}

/// LC-F0-20: un cierre del núcleo junto al recibo que emitió en la misma llamada.
type CierreConRecibo = ((bool, f64, f64), Option<ReciboDeCierre>);

/// SOL-R5-02 (Sol, medición 2026-10-15 — fix GLM 123): mark-to-market
/// del capital final del replay. Antes el final era SÓLO CAJA — las
/// posiciones abiertas al cierre de la cinta no se valuaban y el
/// evolver seleccionaba con ese número: el sistema de evolución
/// aprendía a preferir genomas que dejan riesgo abierto (fitness real
/// −0,73% donde el reporte decía +3069,92%). Cada posición abierta se
/// valúa al último mid admitido de su moneda descontando la fricción
/// estimada de salida (taker + slippage floor), sin cota probada.
/// Sin posiciones abiertas ⇒ bit-idéntico (paridad del caso cerrado).
fn aplicar_mtm_final(arena: &GlobalArena, ultimo_mid: &[f64; 4], stats: &mut ReplayStats) {
    let taker = arena.config.live_taker_fee.load(Ordering::Relaxed);
    let slip = arena
        .config
        .base_slippage_floor
        .load(Ordering::Relaxed)
        .max(0.0);
    let friccion_salida = (taker + slip).max(0.0);
    let mut mtm = 0.0f64;
    for (cid, coin) in arena.coins.iter().enumerate() {
        let mid = if cid < ultimo_mid.len() {
            ultimo_mid[cid]
        } else {
            0.0
        };
        if mid <= 0.0 {
            continue;
        }
        for slot in coin.positions.slots() {
            if !slot.is_open() {
                continue;
            }
            if let Some(snap) = slot.snapshot() {
                let dir = if snap.is_long { 1.0 } else { -1.0 };
                let pnl_bruto = (mid - snap.entry_price) * snap.quantity * dir;
                // Fricción de salida estimada sobre el nocional actual.
                let nocional = snap.quantity * mid;
                let pnl_neto = pnl_bruto - nocional * friccion_salida;
                mtm += pnl_neto;
            }
        }
    }
    if mtm.abs() > 1e-12 && stats.final_capital.is_finite() {
        stats.final_capital += mtm;
    }
    stats.mtm_unrealized_pnl = mtm;
    stats.open_positions_end = arena
        .coins
        .iter()
        .map(|c| c.positions.slots().iter().filter(|s| s.is_open()).count())
        .sum();
}

/// Evalúa un genoma contra ticks REALES con el core de producción.
/// Un solo símbolo (coin 0) — el GA por-símbolo evoluciona contra SU data.
pub fn run_booktick_replay(
    ticks: &[ReplayTick],
    genome: &SuperGenotype,
    omni: Option<&OmniHistory>,
    cfg: &ReplayConfig,
) -> ReplayStats {
    run_booktick_replay_observed(ticks, genome, omni, cfg, |_, _| {})
}

/// LXXXII (ADR-0010, L2 fase 1): variante PÚBLICA con observer del estado
/// del core antes de cada evento — vehículo del export de votos de
/// investigación. El camino por defecto (`run_booktick_replay`) queda
/// bit-idéntico (observer vacío monomorfizado); esto NO cambia conducta
/// del pipeline, sólo expone la inspección que los tests ya usaban.
pub fn run_booktick_replay_with_observer(
    ticks: &[ReplayTick],
    genome: &SuperGenotype,
    omni: Option<&OmniHistory>,
    cfg: &ReplayConfig,
    before_event: impl FnMut(usize, &GodEngineCore),
) -> ReplayStats {
    run_booktick_replay_observed(ticks, genome, omni, cfg, before_event)
}

/// Counts locally settled entries in the explicit visible-book IOC replay.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReplayIocStats {
    pub filled: u64,
    pub partial_with_canceled_remainder: u64,
    pub canceled_without_fill: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayIocError {
    TradeOnly,
    MissingSymbol,
    MissingReservation,
    Settlement(ReservationError),
}

/// Run Booktick with IOC entry settlement against one snapshot of visible liquidity.
/// The core still prices entries and exits. The proposed entry price is the IOC
/// limit. Available quantity is shared by depth and trade from the same row.
/// Partial size is rounded down to the symbol step. The replay does not model
/// venue queue priority, route latency, or the exchange fill price.
/// The caller must supply book observations and register the symbol in slot zero.
pub fn run_booktick_replay_with_visible_ioc(
    ticks: &[ReplayTick],
    genome: &SuperGenotype,
    omni: Option<&OmniHistory>,
    cfg: &ReplayConfig,
) -> Result<(ReplayStats, ReplayIocStats), ReplayIocError> {
    if cfg.trade_only
        || ticks.is_empty()
        || ticks
            .iter()
            .any(|t| !(t.bid_qty > 0.0 && t.ask_qty > 0.0 && (t.bid_qty + t.ask_qty).is_finite()))
    {
        return Err(ReplayIocError::TradeOnly);
    }
    if quantum_arena::symbol_registry::try_symbol(0).is_none() {
        return Err(ReplayIocError::MissingSymbol);
    }
    let mut ioc = ReplayIocStats::default();
    let stats = run_booktick_replay_inner(ticks, genome, omni, cfg, |_, _| {}, Some(&mut ioc))?;
    Ok((stats, ioc))
}

/// La referencia sólo se imprime. El llamador recibe exclusivamente la medición con IOC visible.
pub fn medir_ventana(
    etiqueta: &str,
    ticks: &[ReplayTick],
    genoma: &SuperGenotype,
    omni: Option<&OmniHistory>,
    cfg: &ReplayConfig,
    libro: bool,
) -> Option<ReplayStats> {
    let referencia = run_booktick_replay(ticks, genoma, omni, cfg);
    let visible = if libro {
        run_booktick_replay_with_visible_ioc(ticks, genoma, omni, cfg)
    } else {
        Err(ReplayIocError::TradeOnly)
    };
    mostrar_comparacion(etiqueta, referencia, visible)
}

fn mostrar_comparacion(
    etiqueta: &str,
    referencia: ReplayStats,
    visible: Result<(ReplayStats, ReplayIocStats), ReplayIocError>,
) -> Option<ReplayStats> {
    let resumen = |s: &ReplayStats| {
        if s.close_reason == ReplayCloseReason::NoReplay {
            return "SIN REPLAY".to_string();
        }
        format!(
            "neto {:+.4}, capital {:.2}, {} cierres",
            s.net_pnl, s.final_capital, s.trades
        )
    };
    let detalle = match &visible {
        Ok((s, _)) if s.close_reason == ReplayCloseReason::NoReplay => resumen(s),
        Ok((s, ioc)) => format!(
            "{} ({} completas, {} parciales, {} canceladas)",
            resumen(s),
            ioc.filled,
            ioc.partial_with_canceled_remainder,
            ioc.canceled_without_fill
        ),
        Err(ReplayIocError::TradeOnly) => "SIN LIBRO · NO APRUEBA".to_string(),
        Err(error) => format!("error {error:?}"),
    };
    println!(
        "{etiqueta} | Referencia {} | IOC visible {detalle}",
        resumen(&referencia)
    );
    let (stats, _) = visible.ok()?;
    (stats.close_reason != ReplayCloseReason::NoReplay).then_some(stats)
}

// Same execution path in tests and production; the empty production observer
// is monomorphized away. Inspect state BEFORE each event to test non-anticipation.
fn run_booktick_replay_observed(
    ticks: &[ReplayTick],
    genome: &SuperGenotype,
    omni: Option<&OmniHistory>,
    cfg: &ReplayConfig,
    before_event: impl FnMut(usize, &GodEngineCore),
) -> ReplayStats {
    match run_booktick_replay_inner(ticks, genome, omni, cfg, before_event, None) {
        Ok(stats) => stats,
        Err(_) => ReplayStats { close_reason: ReplayCloseReason::NoReplay, ..Default::default() },
    }
}

fn run_booktick_replay_inner(
    ticks: &[ReplayTick],
    genome: &SuperGenotype,
    omni: Option<&OmniHistory>,
    cfg: &ReplayConfig,
    mut before_event: impl FnMut(usize, &GodEngineCore),
    mut ioc: Option<&mut ReplayIocStats>,
) -> Result<ReplayStats, ReplayIocError> {
    let mut stats = ReplayStats::default();
    if ticks.len().saturating_sub(cfg.warmup_ticks) <= 10
        || !cfg.initial_capital.is_finite()
        || cfg.initial_capital <= 0.0
    {
        // SOL-R4-01: centinela «sin replay» — distinto de ruina y de
        // cinta agotada (el consumidor puede distinguir el cero del
        // final_capital como instrumento, no como resultado económico).
        stats.close_reason = ReplayCloseReason::NoReplay;
        return Ok(stats);
    }

    let arena = GlobalArena::build_in_own_stack(cfg.initial_capital);
    genome.apply_to_arena(&arena);
    let mut core = GodEngineCore::new(arena.clone());

    // CX / MX-19: no preloading from this tape before replaying index zero.
    // StatefulEngine already updates Hurst and its time-based observations
    // as events arrive. A second process_kline path would count them twice.
    // Insufficient elapsed history must stay unready, not borrow the future.

    // LECCIÓN DE CARRERA (golden X-test): las funciones de biblioteca NO
    // mutan estado global (symbol_registry) — los tests corren en paralelo
    // en el mismo proceso y el golden mide determinismo. El LLAMADOR registra
    // specs si las necesita (los bins lo hacen; sin registro, try_spec=None
    // y el core usa sus floors internos — replay válido igualmente).

    // LC-F0-20: sin tarifa supuesta. El panel lee lo que cobró el núcleo en
    // cada cierre (entrada taker; salida maker en TP con trade-through y taker
    // en el resto); antes estimaba qty·mid·(max(maker, 2 pb) + max(taker, 4 pb)).

    let omni_state = data_pipeline::omni_multiplexer::OmniState::new();
    let mut last_day = i64::MIN;
    let mut last_macro_poll_ms: u64 = 0;
    // CX-06: (ATR, previous mid) exists only after a price row is admitted.
    // A rejected first row must not seed fills with NaN/Inf or a false gap.
    let mut atr_state: Option<(f64, f64)> = None;
    const ATR_ALPHA: f64 = 0.02;

    // B3.19 — envolvente del host replicada (D-442/D-116/D-382): misma
    // maquinaria que god_engine mantiene vivo entre eventos.
    let mut risk_envelope = RiskEnvelope::new();

    let mut pnl_list: Vec<f64> = Vec::new();
    // XLVIII·A + LC-F0-20: comisiones, bruto y nocional operado (entrada +
    // salida, para el turnover) de los recibos del núcleo.
    let mut panel = PanelDeRecibos::default();
    let mut peak = cfg.initial_capital;
    let warmup = cfg.warmup_ticks;
    // B15-12: la marca terminal sólo puede proceder del prefijo admitido.
    let mut ultimo_mid_admitido = [0.0f64; 4];

    // SOL-R4-01 (Sol, medición 2026-10-15 — fix GLM 124): cuánta cinta
    // se EJECUTÓ y por qué terminó. Solo cuentan ticks ACEPTADOS por la
    // aduana (los invalidados con `continue` no se procesaron).
    let mut executed_ticks: u64 = 0;
    let mut executed_last_ts: u64 = 0;
    let mut close_reason = ReplayCloseReason::TapeEnd;

    // CX / XLIX-A integration: there is no preloaded prefix to skip here.
    // Observe each accepted row once; only entries wait for the declared W.
    // A max(W, 600) skip would discard history and impose an undeclared floor.

    for (i, t) in ticks.iter().enumerate() {
        before_event(i, &core);
        // The legacy process_event latency_panic argument only disables
        // entries; it does not stop feature updates or defensive exits.
        // Reuse that admission gate here, never toggle the global kill-switch.
        let suppress_entries = i < warmup;
        let mid = t.mid();
        if !mid.is_finite() || mid <= 0.0 || t.bid <= 0.0 || t.ask <= 0.0 || t.bid > t.ask {
            continue; // aduana F2.1 (misma regla que producción)
        }
        // SOL-R4-01: este tick se ejecutó de verdad (pasó la aduana) —
        // acumulador, no índice: los inválidos intermedios no cuentan.
        executed_ticks += 1;
        executed_last_ts = t.ts_ms;
        let mut book = ioc.as_ref().map(|_| VisibleIoc::new(t));

        // F3.4-04 (Línea C / Ola Ω93) + F1-001 (Fable / Ola Ω151):
        // En modo trade_only (sin libro real) no alimentar muros con la
        // codificación del agresor de aggTrades; mantener muros en 0.0
        // para que muro_en_contra sea coherentemente inerte (sin libro ⇒ sin muro).
        if !cfg.trade_only {
            core.arena.update_l2_depth(0, t.bid_qty, t.ask_qty);
        } else {
            core.arena.update_l2_depth(0, 0.0, 0.0);
        }

        // ATR real del stream (TR = rango efectivo del tick).
        // FIX AUDIT: la fórmula anterior `max(spread, mid - running_atr)` era
        // un NIVEL DE PRECIO ($63K), no un rango → running_atr divergía a
        // mid/2 ≈ $31,500 → slippage del 5% por lado. TR correcto: el spread
        // o el cambio absoluto del precio vs el tick anterior.
        // Keep the historical seed and first EMA update for valid-first tapes.
        // Admission above is essential: sanitizing a poisoned ATR afterwards
        // would hide the invalid input and invent a different price history.
        let (previous_atr, prev_mid) = atr_state.unwrap_or_else(|| (0.001 * mid, mid));
        let tr = (t.ask - t.bid).max((mid - prev_mid).abs());
        let running_atr = ATR_ALPHA * tr + (1.0 - ATR_ALPHA) * previous_atr;
        atr_state = Some((running_atr, mid));
        // Slippage institucional: castigo de fills según ATR vivo.
        // XLVI·H (DIV-1): configurable — 0.10 histórico, 0.0 = paridad de
        // features con el vivo (el slippage queda sólo en la física del
        // core). Negativo se sanean a 0 (nunca estrecha el libro).
        let slip = running_atr * cfg.shift_atr_frac.max(0.0);
        let sim_bid = t.bid - slip;
        let sim_ask = t.ask + slip;
        // F1-019 (Ola Ω152): En modo trade_only (aggTrades) la cantidad real del trade
        // es |bq - aq| (D-747, binance_vision_sync codifica maker con base_depth).
        // En bookTicker real (con libro) la liquidez visible del nivel es bq + aq.
        let trade_qty = if cfg.trade_only {
            (t.bid_qty - t.ask_qty).abs()
        } else {
            t.bid_qty + t.ask_qty
        };
        let vol = trade_qty;
        let obi = if !cfg.trade_only && vol > 0.0 {
            (t.bid_qty - t.ask_qty) / vol
        } else {
            0.0
        };

        // omni REAL por día; sin red ⇒ neutro. B3.16 — corte t-1: el MISMO
        // día NO (su cierre no existe intradía — lookahead contra el
        // contrato del trainer y del poller vivo).
        if let Some(hist) = omni {
            let day = OmniHistory::day_of(t.ts_ms);
            let prev_day = day - 1; // day zero has no previous observation
            if day != last_day {
                last_day = day;
                omni_state
                    .sp500
                    .store(hist.value_at(0, prev_day).to_bits(), Ordering::Relaxed);
                omni_state
                    .nasdaq
                    .store(hist.value_at(1, prev_day).to_bits(), Ordering::Relaxed);
                omni_state
                    .vix
                    .store(hist.value_at(2, prev_day).to_bits(), Ordering::Relaxed);
                omni_state
                    .us10y
                    .store(hist.value_at(3, prev_day).to_bits(), Ordering::Relaxed);
                omni_state
                    .dxy
                    .store(hist.value_at(4, prev_day).to_bits(), Ordering::Relaxed);
                omni_state
                    .oil_wti
                    .store(hist.value_at(5, prev_day).to_bits(), Ordering::Relaxed);
            }
            // R6-A6 / OLA Ω42: PARIDAD MACRO BT↔VIVO
            // En producción (god_engine.rs:3231-3232), run_macro_rest_poller refresca
            // macro_last_success_ms cada 60s si la red responde. En replay, si la historia
            // provee datos macro reales, simulamos la cadencia de 60s del poller.
            if t.ts_ms >= last_macro_poll_ms.saturating_add(60_000) || last_macro_poll_ms == 0 {
                let has_valid_macro = hist.value_at(0, prev_day) > 0.0
                    || hist.value_at(1, prev_day) > 0.0
                    || hist.value_at(2, prev_day) > 0.0;
                if has_valid_macro {
                    omni_state.macro_last_success_ms.store(t.ts_ms, Ordering::Relaxed);
                    last_macro_poll_ms = t.ts_ms;
                }
            }
        }
        let omni_features = omni_state.get_features();
        let macro_staleness_ms = omni_state.macro_staleness_ms(t.ts_ms);
        arena.registry.set("macro_staleness_ms", macro_staleness_ms as f64);

        // D-705/D-708 (DÉCIMA OLA · auditoría integral): la frontera de vela es
        // por MINUTO, como en el forense, en el calentamiento (`interval=1m`) y
        // ahora en el vivo (`@kline_1m`). Aquí se aproximaba por frontera de DÍA:
        // el ensamble se calibraba una vez cada 24 h de datos y las EMAs de kline
        // —que gobiernan el escudo macro— avanzaban un paso por día. La aptitud
        // que este replay produce decidía promociones de genoma sobre un motor
        // cuyo reloj de calibración iba 1440 veces más lento que el de decisión.
        let is_minute_kline = i > 0 && (ticks[i - 1].ts_ms / 60_000) != (t.ts_ms / 60_000);

        let accepted_ticks_before = core.feature_engines[0].tick_count;
        // LC-F0-20: cada cierre viaja con el recibo de SU llamada al núcleo
        // (la siguiente llamada lo borra); una fila de libro puede cerrar dos.
        let (c1, c2): (Option<CierreConRecibo>, Option<CierreConRecibo>);
        if cfg.trade_only {
            // MODO TRADE-ONLY (para datos de trades/aggTrades sin libro real):
            // UN solo evento de trade — el precio/volumen del trade alimenta
            // las features de precio (ATR, momentum, Hurst, espectral) sin
            // contaminar OBI/OFI con bid/ask sintético.
            // F1-007 (Ola Ω152): Pasar bid_qty=0.0 y ask_qty=0.0 para que
            // `god-engine-core` detecte `book_absent = true` de forma honesta,
            // habilitando las ramas de respaldo F7 (ML recentrado, espectro directo,
            // persistencia, reversión) que antes quedaban silenciadas.
            let gen_before: [u64; 3] = if let Some(coin) = arena.coins.get(0) {
                std::array::from_fn(|i| coin.positions.get_slot(i).generation.load(Ordering::Acquire))
            } else {
                [0; 3]
            };
            let (o2, closed) = core.process_event(
                0,
                true,          // is_trade
                is_minute_kline,
                false,         // is_depth
                mid,           // precio del trade
                trade_qty,     // volumen honesto (F1-019: |bq - aq|)
                mid * 0.9999,  // bid ~ precio (sin libro real)
                mid * 1.0001,  // ask ~ precio
                0.0,           // bid_qty = 0.0 (F1-007: libro ausente real)
                0.0,           // ask_qty = 0.0 (F1-007: libro ausente real)
                0.0,           // OBI neutro
                0.0,           // micro_div neutro
                t.ts_ms,
                suppress_entries,
                &omni_features,
                // D-717 (DÉCIMA OLA · auditoría integral): el lado agresor viaja
                // en el dato con el convenio de `binance_vision_sync` —maker ⇒
                // (bid = base, ask = qty + base), es decir `bid_qty < ask_qty`—.
                // Aquí se pasaba la NEGACIÓN de ese convenio: cada compra
                // agresiva se contabilizaba como venta, `rolling_cvd` salía con
                // el signo opuesto al flujo real y las ramas de price-action
                // abrían LARGOS cuando el mercado vendía. Sobre ese motor se
                // calcula la aptitud de cada genoma que este binario PROMUEVE.
                t.bid_qty < t.ask_qty,
            );
            let recibo = core.take_local_close_accounting(0);
            settle_replay_entry(
                &mut core,
                &mut risk_envelope,
                o2,
                gen_before,
                t,
                &mut stats.envelope_vetoes,
                book.as_mut().zip(ioc.as_deref_mut()),
            )?;
            c1 = None;
            c2 = closed.map(|c| (c, recibo_del_cierre(recibo, t.ts_ms, c.2)));
        } else {
            // Doble evento — patrón del forense (depth + trade).
            let gen_before1: [u64; 3] = if let Some(coin) = arena.coins.get(0) {
                std::array::from_fn(|i| coin.positions.get_slot(i).generation.load(Ordering::Acquire))
            } else {
                [0; 3]
            };
            let (o1, closed1) = core.process_event(
                0,
                false,
                is_minute_kline,
                true,
                mid,
                vol,
                sim_bid,
                sim_ask,
                t.bid_qty,
                t.ask_qty,
                obi,
                0.0,
                t.ts_ms,
                suppress_entries,
                &omni_features,
                false,
            );
            let recibo1 = core.take_local_close_accounting(0);
            settle_replay_entry(
                &mut core,
                &mut risk_envelope,
                o1,
                gen_before1,
                t,
                &mut stats.envelope_vetoes,
                book.as_mut().zip(ioc.as_deref_mut()),
            )?;
            let maker_flag = t.bid_qty < t.ask_qty;
            let gen_before2: [u64; 3] = if let Some(coin) = arena.coins.get(0) {
                std::array::from_fn(|i| coin.positions.get_slot(i).generation.load(Ordering::Acquire))
            } else {
                [0; 3]
            };
            let (o2, closed2) = core.process_event(
                0,
                true,
                false,
                false,
                mid,
                vol,
                sim_bid,
                sim_ask,
                t.bid_qty,
                t.ask_qty,
                obi,
                0.0,
                t.ts_ms,
                suppress_entries,
                &omni_features,
                maker_flag,
            );
            let recibo2 = core.take_local_close_accounting(0);
            settle_replay_entry(
                &mut core,
                &mut risk_envelope,
                o2,
                gen_before2,
                t,
                &mut stats.envelope_vetoes,
                book.as_mut().zip(ioc.as_deref_mut()),
            )?;
            c1 = closed1.map(|c| (c, recibo_del_cierre(recibo1, t.ts_ms, c.2)));
            c2 = closed2.map(|c| (c, recibo_del_cierre(recibo2, t.ts_ms, c.2)));
        }

        // El progreso de features acredita admisión, aunque no haya orden.
        // Un timestamp igual es válido; conservar el mid crudo de la fila.
        if core.feature_engines[0].tick_count > accepted_ticks_before
            && core.feature_engines[0].current_ts == t.ts_ms
        {
            ultimo_mid_admitido[0] = mid;
        }

        // F5.1 (paridad host) & F1-101 (Ω160): alimentar el posterior del edge con CADA
        // F1-081 (paridad host): alimentar el posterior del edge con cada
        // cierre — pasando el trade neto individual para erradicar la doble EMA.
        // Las entradas vetadas nunca llegan aquí (rollback ⇒ sin cierre, B3.14).
        for ((_, pnl_net, _), _) in [c1, c2].into_iter().flatten() {
            risk_envelope.record_net_pnl(pnl_net);
        }

        if i >= warmup {
            for ((_, pnl_net, _), recibo) in [c1, c2].into_iter().flatten() {
                stats.trades += 1;
                stats.net_pnl += pnl_net; // el core ya cobra fees físicos
                if pnl_net > 0.0 {
                    stats.wins_net += 1;
                }
                pnl_list.push(pnl_net);
                // LC-F0-20: comisiones, bruto y nocional por lado (entrada y
                // salida a sus precios reales, presión de capacity) del recibo.
                panel.registrar(pnl_net, recibo);
            }
        }

        let cap = arena.unified_capital.load(Ordering::Relaxed);
        if cap > peak {
            peak = cap;
        }
        let dd = if peak > 0.0 { (peak - cap) / peak } else { 0.0 };
        if dd > stats.max_dd {
            stats.max_dd = dd;
        }
        if cap <= 0.0 {
            // SOL-R4-01: la ruina CORTA la cinta — el span ejecutado
            // termina en este tick, no al final de la cinta.
            close_reason = ReplayCloseReason::Ruin;
            break;
        }
    }

    stats.executed_ticks = executed_ticks;
    stats.executed_last_ts = executed_last_ts;
    stats.close_reason = close_reason;
    stats.fees_est = panel.fees;
    stats.gross_pnl = panel.gross;
    stats.wins_gross = panel.wins_gross;
    stats.closes_without_receipt = panel.sin_recibo;
    stats.final_capital = arena.unified_capital.load(Ordering::Relaxed);
    // SOL-R5-02 (Sol, medición 2026-10-15 — fix GLM 123): la caja sola
    // no es el capital final — ver `aplicar_mtm_final`.
    // SOL-R5-02-B (Sol, fix GLM 126) + B15-12 (Codex), fusionados por la
    // Línea G: el mid de valuación es el del último tick que el motor de
    // features ADMITIÓ (no el último que pasó la aduana: una fila con reloj
    // regresivo pasa la aduana pero el núcleo la rechaza). Ningún dato
    // posterior a un corte por ruina entra en el fitness. Monoactiva (coin 0).
    aplicar_mtm_final(&arena, &ultimo_mid_admitido, &mut stats);
    if !pnl_list.is_empty() {
        let mean = stats.net_pnl / pnl_list.len() as f64;
        let var = pnl_list
            .iter()
            .map(|p| (p - mean) * (p - mean))
            .sum::<f64>()
            / pnl_list.len().max(1) as f64;
        let sd = var.sqrt();
        stats.sharpe = if sd > 1e-12 { mean / sd } else { 0.0 };
    }
    // XLVIII·A — panel ex-post de la meta re-encuadrada (doctrina
    // 2026-09-29: crecimiento geométrico sujeto a restricciones, medido).
    // SOL-R4-01 (GLM 124): anualiza el span EJECUTADO — la ruina corta la
    // cinta y el día 5 de 10 no puede anualizarse como 10 días (×2.000000
    // exacto, turnover/día +100% pre-fix). Sin ruina, executed_last_ts ==
    // ticks.last().ts_ms ⇒ bit-paridad con el régimen anterior.
    stats.metrics = crate::metrics::ex_post_metrics(
        &pnl_list,
        panel.turnover_notional,
        cfg.initial_capital,
        stats.final_capital,
        stats.max_dd,
        executed_last_ts.saturating_sub(ticks[0].ts_ms),
    );
    stats.omni_neutral = omni.is_none();
    // D147 (EN SOMBRA): contadores de entrada y netos por cohorte EV ex ante.
    stats.ev_positivo = core.d147_ev_positivo;
    stats.ev_no_positivo = core.d147_ev_no_positivo;
    stats.ev_sin_ev = core.d147_ev_sin_ev;
    stats.ev_cierres_pos = core.d147_ev_cierres_pos;
    stats.ev_cierres_neg = core.d147_ev_cierres_neg;
    stats.ev_cierres_sin = core.d147_ev_cierres_sin;
    stats.ev_neto_pos = core.d147_ev_neto_pos;
    stats.ev_neto_neg = core.d147_ev_neto_neg;
    stats.ev_neto_sin = core.d147_ev_neto_sin;
    Ok(stats)
}

fn settle_replay_entry(
    core: &mut GodEngineCore,
    envelope: &mut RiskEnvelope,
    order: Option<(bool, f64, f64, f64, f64)>,
    generations: [u64; 3],
    tick: &ReplayTick,
    vetoes: &mut u64,
    ioc: Option<(&mut VisibleIoc<'_>, &mut ReplayIocStats)>,
) -> Result<(), ReplayIocError> {
    let Some((is_long, limit, requested, _, _)) = order else {
        return Ok(());
    };
    let slot_idx = core.arena.coins.get(0).and_then(|coin| {
        (0..3).find(|&i| {
            let position = coin.positions.get_slot(i);
            position.is_open() && position.generation.load(Ordering::Acquire) != generations[i]
        })
    });
    let Some(slot_idx) = slot_idx else {
        return if ioc.is_some() {
            Err(ReplayIocError::MissingReservation)
        } else {
            Ok(())
        };
    };
    let atr_now = core.feature_engines[0].get_atr_pct();
    if !live_envelope_gate_for_slot(&core.arena, envelope, 0, slot_idx, tick.mid(), atr_now, vetoes) {
        core.feature_engines[0].last_exit_fastband_ms = tick.ts_ms;
        return Ok(());
    }
    if let Some((book, counters)) = ioc {
        let reservation = core
            .entry_reservation(0)
            .filter(|r| {
                r.slot == slot_idx
                    && r.generation
                        == core.arena.coins[0]
                            .positions
                            .get_slot(slot_idx)
                            .generation
                            .load(Ordering::Acquire)
            })
            .ok_or(ReplayIocError::MissingReservation)?;
        let filled = book
            .settle(&core.arena, &reservation, is_long, limit, requested)
            .map_err(ReplayIocError::Settlement)?;
        if filled == 0.0 {
            counters.canceled_without_fill += 1;
        } else if filled < requested {
            counters.partial_with_canceled_remainder += 1;
        } else {
            counters.filled += 1;
        }
    }
    Ok(())
}

impl ReplayTick {
    #[inline]
    pub fn mid(&self) -> f64 {
        (self.bid + self.ask) * 0.5
    }
}

/// B3.19 — PARIDAD DE SIZING LIVE↔REPLAY (D-442 / D-116 / D-382).
///
/// HALLAZGO: el host en vivo (`god_engine.rs`, bloque ENVOLVENTE) recalcula
/// el leverage de CADA entrada que el core abre: envolvente Kelly bayesiana
/// sobre la distancia real del SL → `exec_leverage`, con bootstrap
/// exploratorio (leverage 1 mientras posterior.n() < 30) y abort
/// (`rollback_positions`) cuando la envolvente dice NO o el margin-guard
/// (-2019) no sostiene el notional. El replay NO hacía nada de esto: cada
/// orden del core vivía con SU leverage (hasta 50×) → el replay sobrestima
/// notional/nº de trades en stops anchos y capital chico.
///
/// Esta función replica FIELMENTE la cadena del host, en el mismo orden:
///   1. `stop_pct` = distancia entry→SL real (piso 15 bps), fallback
///      `scalp_sl_base.max(ATR×1.5).max(0.0015)` — idéntico al vivo.
///   2. `cap_now` = capital − Σ margins de posiciones ABIERTAS (la posición
///      recién abierta por el core YA reservó su margen: mismo instante que
///      el vivo, que decide después de `process_event`).
///   3. `(env_lev, operable)` = `max_leverage(cap_now, stop_pct, 5, z, k)`
///      con z/k del régimen micro (D-641).
///   4. D-116: n<30 ⇒ bootstrap leverage 1; operable ⇒
///      `min(core_leverage, env_cap)`; no-operable ⇒ VETO.
///   5. D-382 / CL-41 (`risk_engine::envio`): LEVERAGE-ADAPT (sube a
///      ceil(notional/(0.8·free)) si el requerido > 85% del margen libre,
///      nunca por encima del apalancamiento validado) + MARGIN-GUARD (abort
///      si el requerido final > 95% del margen libre). El margen libre no
///      descuenta la reserva de esta misma orden.
///   6. Veto = rollback EXACTO del vivo: `close_with_fee`, liberar
///      `used_margin`, reembolsar `entry_fee` (la entrada nunca existió ⇒
///      sin PnL, sin fee neto — B3.14: papel que no contamina).
///
/// El notional enviado "al exchange" es el qty del core en AMBOS mundos (el
/// vivo nunca encoge qty); la paridad consiste en que las entradas que el
/// vivo abortaría NO existan en el replay. Retorna false si la entrada fue
/// vetada (rollback aplicado).
/// F1-020 (Ola Ω153): Envolvente autoritativa disparada por orden nueva sobre una ranura específica.
/// Evalúa el apalancamiento Kelly / riesgo y, si no es operable o falla el margen de envío,
/// ejecuta rollback EXACTO sobre ESA ranura (rollback_local_slot), preservando las demás
/// posiciones abiertas en las otras ranuras espectrales del símbolo.
#[allow(clippy::too_many_arguments)]
pub fn live_envelope_gate_for_slot(
    arena: &Arc<GlobalArena>,
    envelope: &mut RiskEnvelope,
    coin_id: usize,
    slot_idx: usize,
    mid: f64,
    atr_pct: f64,
    veto_counter: &mut u64,
) -> bool {
    let coin = match arena.coins.get(coin_id) {
        Some(c) => c,
        None => return true,
    };
    let pos = match coin.positions.slots().get(slot_idx) {
        Some(p) if p.is_open() => *p,
        _ => return true,
    };

    // F5.1/BUG-598: margen libre real = equity − margen retenido en vivas.
    let total_margin_used: f64 = arena
        .coins
        .iter()
        .map(|c| c.positions.total_margin_used())
        .sum();
    let cap_now = (arena.unified_capital.load(Ordering::Relaxed) - total_margin_used).max(0.0);

    let entry_price = pos.entry_price.load(Ordering::Relaxed);
    let qty = pos.quantity.load(Ordering::Relaxed);
    let core_sl = pos.sl_price.load(Ordering::Relaxed);
    let pos_margin = pos.margin_used.load(Ordering::Relaxed);

    // D-442: stop real de la orden; fallback = scalp_sl_base ⊔ ATR×1.5, piso 15 bps.
    let stop_pct = if core_sl > 0.0 && entry_price > 0.0 {
        ((entry_price - core_sl).abs() / entry_price).max(0.0015)
    } else {
        arena
            .config
            .scalp_sl_base
            .load(Ordering::Relaxed)
            .max(atr_pct * 1.5)
            .max(0.0015)
    };

    // D-641: z/k continuos por régimen de capital (mismo mínimo que el vivo).
    let env_min_notional = risk_engine::capital_regime::min_notional_del_simbolo(coin_id);
    let env_w = risk_engine::capital_regime::micro_weight(cap_now, env_min_notional);
    let env_z = risk_engine::capital_regime::lerp(1.64, 0.85, env_w);
    let env_k = risk_engine::capital_regime::log_lerp(50.0, 10.0, env_w);
    let (env_lev, operable) = envelope.max_leverage(cap_now, stop_pct, env_min_notional, env_z, env_k);

    // D-116 / F1-061 (Ola Ω170): Unificación de autoridad de dimensionamiento (paridad 1:1 con el vivo).
    // La cantidad (notional / qty) y margen son autoritativos del RiskEngine del core.
    // La envolvente bayesiana (LCB + shrinkage + guard de ruina) actúa como supervisor
    // de admisibilidad (operable) y techo de apalancamiento (env_cap = env_lev * vol_brake).
    let envelope_n = envelope.posterior.n();
    let notional_ord = qty.abs() * entry_price;
    let validado = risk_engine::envio::apalancamiento_validado(notional_ord, pos_margin);
    let exec_leverage: u32 = if envelope_n < 30.0 {
        validado.unwrap_or(5).clamp(1, 10)
    } else if operable {
        let vol_fc = arena
            .registry
            .get_for_coin_or(coin_id, "vol_forecast_pct", 0.0);
        let vol_base = arena
            .registry
            .get_for_coin_or(coin_id, "vol_forecast_base", 0.0);
        let vol_brake = vol_brake_factor(vol_fc, vol_base);
        let env_cap = ((env_lev.floor() * vol_brake) as u32).clamp(1, risk_engine::envio::TOPE_ENVIO);
        validado.unwrap_or(1).min(env_cap).max(1)
    } else {
        0
    };

    let notional_volume = qty.abs() * mid;
    let free_margin = risk_engine::envio::margen_libre_sin_la_propia(
        arena.unified_capital.load(Ordering::Relaxed),
        arena.used_margin.load(Ordering::Relaxed),
        pos_margin,
    );
    match risk_engine::envio::apalancamiento_de_envio(
        exec_leverage,
        validado,
        notional_volume,
        free_margin,
    ) {
        Ok(apalancamiento) => {
            let generacion = pos.generation.load(Ordering::Acquire);
            let _ = pos.reajustar_margen_generation(
                generacion,
                risk_engine::envio::margen_de_envio(notional_volume, apalancamiento),
                &arena.used_margin,
            );
            true
        }
        Err(_) => {
            *veto_counter += 1;
            rollback_local_slot(arena, coin_id, slot_idx);
            false
        }
    }
}

/// Compatibilidad histórica: evalúa la primera posición abierta encontrada.
#[allow(clippy::too_many_arguments)]
pub fn live_envelope_gate(
    arena: &Arc<GlobalArena>,
    envelope: &mut RiskEnvelope,
    coin_id: usize,
    mid: f64,
    atr_pct: f64,
    prev_open: bool,
    veto_counter: &mut u64,
) -> bool {
    if prev_open {
        return true;
    }
    let coin = match arena.coins.get(coin_id) {
        Some(c) => c,
        None => return true,
    };
    if let Some((idx, _)) = coin.positions.slots().into_iter().enumerate().find(|(_, p)| p.is_open()) {
        live_envelope_gate_for_slot(arena, envelope, coin_id, idx, mid, atr_pct, veto_counter)
    } else {
        true
    }
}

/// P-1b — VOL-BRAKE: réplica EXACTA de god_engine.rs:3846-3858 (el host vivo).
/// Cuando la σ pronosticada por {SYM}_VOL supera ×1.25 la base del régimen de
/// entrenamiento, encoge el presupuesto de riesgo UNILATERALMENTE (piso ×0.4,
/// nunca amplifica). Sin modelo (vol_fc o vol_base ≈ 0) ⇒ 1.0 = paridad trivial.
/// Ambos lados DEBEN usar esta misma curva; si el vivo cambia, cambiar aquí.
fn vol_brake_factor(vol_fc: f64, vol_base: f64) -> f64 {
    if vol_base > 1e-9 && vol_fc > 1e-9 {
        let ratio = vol_fc / vol_base;
        if ratio > 1.25 {
            return ((1.25 / ratio).max(0.4)).min(1.0);
        }
    }
    1.0
}

/// F1-020 (Ola Ω153): Rollback acotado a una sola ranura espectral.
/// Cierra SOLO la posición indicada por slot_idx, devuelve su margen al pool y reembolsa
/// su entry_fee sin cerrar las demás ranuras concurrentes del símbolo.
pub fn rollback_local_slot(arena: &Arc<GlobalArena>, coin_id: usize, slot_idx: usize) {
    if let Some(coin) = arena.coins.get(coin_id) {
        if let Some(pos) = coin.positions.slots().get(slot_idx) {
            if pos.is_open() {
                let (_, _, _, margin_used, entry_fee) = pos.close_with_fee();
                if margin_used > 0.0 {
                    arena
                        .used_margin
                        .fetch_sub(margin_used, Ordering::Relaxed);
                }
                if entry_fee > 0.0 {
                    arena
                        .unified_capital
                        .fetch_add(entry_fee, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Rollback de todas las posiciones del símbolo (cierre de emergencia).
pub fn rollback_local_position(arena: &Arc<GlobalArena>, coin_id: usize) {
    if let Some(coin) = arena.coins.get(coin_id) {
        for idx in 0..coin.positions.slots().len() {
            rollback_local_slot(arena, coin_id, idx);
        }
    }
}

#[cfg(test)]
#[path = "booktick_causality_contract.rs"]
mod causality_contract;

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_ticks(n: usize) -> Vec<ReplayTick> {
        // Caminata determinista suave + spread — SIN falsa directionalidad.
        let mut seed: u64 = 7;
        let mut p = 60_000.0f64;
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = ((seed >> 33) as f64 / u32::MAX as f64) - 0.5;
                p *= 1.0 + noise * 0.0004;
                ReplayTick {
                    ts_ms: 1_700_000_000_000 + i as u64 * 100,
                    bid: p - 0.5,
                    ask: p + 0.5,
                    bid_qty: 1.0 + noise.abs(),
                    ask_qty: 1.0 + (1.0 - noise.abs()),
                }
            })
            .collect()
    }

    #[test]
    fn la_ventana_exige_origen_de_libro_aunque_haya_cantidades() {
        let _entorno = crate::entorno_replay::nativo();
        let ticks = synth_ticks(12);
        let genoma = SuperGenotype::new_baseline(0.0002, 0.0005);
        let cfg = ReplayConfig {
            warmup_ticks: 0,
            ..Default::default()
        };
        assert!(medir_ventana("IS", &ticks, &genoma, None, &cfg, false).is_none());
        let visible = medir_ventana("IS", &ticks, &genoma, None, &cfg, true).unwrap();
        assert_eq!(visible.executed_ticks, 12);
        let operaciones = ReplayConfig {
            trade_only: true,
            ..cfg
        };
        assert!(medir_ventana("OOS", &ticks, &genoma, None, &operaciones, true).is_none());
    }

    #[test]
    fn replay_sano_es_determinista_y_no_explota() {
        let _entorno = crate::entorno_replay::nativo();
        let ticks = synth_ticks(20_000);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let cfg = ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: 0.10,
        };
        let a = run_booktick_replay(&ticks, &genome, None, &cfg);
        let b = run_booktick_replay(&ticks, &genome, None, &cfg);
        // Determinismo bit a bit del motor (mismo input, mismo core).
        assert_eq!(a.trades, b.trades);
        assert!((a.net_pnl - b.net_pnl).abs() < 1e-12);
        // Sanity: capital no NaN/inf y DD acotado en ruido suave.
        assert!(a.final_capital.is_finite());
        assert!(a.max_dd < 1.0);
    }

    /// TEST DE WIRING genoma→arena→signal: verifica que los parámetros
    /// del genoma SÍ llegan al arena config (donde el signal generation
    /// los lee). La sensibilidad COMPLETA solo es observable con datos
    /// reales donde el forest produce predicciones direccionales ≠0.5.
    #[test]
    fn wiring_genoma_llega_al_signal_generation() {
        let arena = GlobalArena::build_in_own_stack(1000.0);

        // Genoma A: umbral amplio
        let mut g_a = SuperGenotype::new_baseline(0.0002, 0.0005);
        g_a.ml_threshold_long = 0.52;
        g_a.ml_threshold_short = 0.48;
        g_a.apply_to_arena(&arena);
        let stored_long_a = arena.config.ml_threshold_long.load(Ordering::Relaxed);
        let stored_short_a = arena.config.ml_threshold_short.load(Ordering::Relaxed);

        // Genoma B: umbral estricto
        let mut g_b = SuperGenotype::new_baseline(0.0002, 0.0005);
        g_b.ml_threshold_long = 0.70;
        g_b.ml_threshold_short = 0.30;
        g_b.apply_to_arena(&arena);
        let stored_long_b = arena.config.ml_threshold_long.load(Ordering::Relaxed);
        let stored_short_b = arena.config.ml_threshold_short.load(Ordering::Relaxed);

        // WIRING: los valores DEL GENOMA deben estar EN EL AREA
        assert!((stored_long_a - 0.52).abs() < 1e-6, "genome A ml_long {} != 0.52", stored_long_a);
        assert!((stored_short_a - 0.48).abs() < 1e-6, "genome A ml_short {} != 0.48", stored_short_a);
        assert!((stored_long_b - 0.70).abs() < 1e-6, "genome B ml_long {} != 0.70", stored_long_b);
        assert!((stored_short_b - 0.30).abs() < 1e-6, "genome B ml_short {} != 0.30", stored_short_b);
        // Y deben ser DIFERENTES entre sí
        assert!(stored_long_a != stored_long_b, "wiring roto: A y B almacenan el mismo valor");
    }

    // ── B3.19: PARIDAD DE SIZING (envolvente D-442/D-116/D-382) ──────────

    fn open_test_position(arena: &Arc<GlobalArena>, entry: f64, qty: f64, margin: f64, fee: f64) {
        use quantum_arena::position::PositionHorizon;
        arena.coins[0].positions.slot_2.open_with_fee(
            true,
            entry,
            qty,
            margin,
            1_700_000_000_000,
            entry * 1.01, // tp
            entry * 0.99, // sl (stop_pct = 1%)
            PositionHorizon::Continuous,
            0.6,
            0.5,
            fee,
        );
        arena.used_margin.fetch_add(margin, Ordering::Relaxed);
        arena.unified_capital.fetch_add(-fee, Ordering::Relaxed);
    }

    #[test]
    fn envelope_bootstrap_mantiene_entrada_que_sostiene_margen() {
        // n=0 < 30 ⇒ bootstrap exploratorio leverage 1 (D-116): una entrada
        // cuyo notional cabe en el margen libre NO se veta.
        // D-714: pila suficiente para construir el arena.
        let arena = GlobalArena::build_in_own_stack(1000.0);
        let mut env = RiskEnvelope::new();
        let mut vetoes = 0u64;
        open_test_position(&arena, 100.0, 1.0, 10.0, 0.05);
        let kept = live_envelope_gate(&arena, &mut env, 0, 100.0, 0.001, false, &mut vetoes);
        assert!(kept, "bootstrap no veta entrada sostenible");
        assert_eq!(vetoes, 0);
        assert!(arena.coins[0].positions.slot_2.is_open());
        // CL-41b + F4-H2 (Ω6-Ω7): la reserva retiene el margen del exchange.
        // El riesgo validó 10× (margen 10 de nocional 100) y el arranque AHORA
        // envía al apalancamiento VALIDADO (notional/margin = 10×, paridad con
        // god_engine.rs): el exchange retiene 10 — igual a la reserva, sin
        // margen fantasma. Antes enviaba a 1× y retenía 100.
        let margen_ranura = arena.coins[0].positions.slot_2.margin_used.load(Ordering::Relaxed);
        assert!((margen_ranura - 10.0).abs() < 1e-9, "F4-H2: retiene el validado (10×); leído {margen_ranura}");
        assert!((arena.used_margin.load(Ordering::Relaxed) - 10.0).abs() < 1e-9);
        assert!((arena.unified_capital.load(Ordering::Relaxed) - 999.95).abs() < 1e-9);
    }

    #[test]
    fn envelope_autoritativa_veta_cuando_no_hay_edge() {
        // n≥30 y LCB sin edge ⇒ operable=false ⇒ exec=0 ⇒ VETO con rollback
        // exacto del host: posición cerrada, margen devuelto, fee reembolsado.
        // D-714: pila suficiente para construir el arena.
        let arena = GlobalArena::build_in_own_stack(1000.0);
        let mut env = RiskEnvelope::new();
        for i in 0..500 {
            env.record_trade(i % 2 == 0, 10.0, -10.0); // 50% WR 1:1 = sin edge
        }
        assert!(env.posterior.n() >= 30.0);
        let mut vetoes = 0u64;
        open_test_position(&arena, 100.0, 1.0, 10.0, 0.05);
        let kept = live_envelope_gate(&arena, &mut env, 0, 100.0, 0.001, false, &mut vetoes);
        assert!(!kept, "la envolvente autoritativa debía vetar");
        assert_eq!(vetoes, 1);
        assert!(!arena.coins[0].positions.slot_2.is_open());
        assert!((arena.used_margin.load(Ordering::Relaxed) - 0.0).abs() < 1e-9);
        // Reembolso del entry_fee: capital vuelve a 1000 exacto.
        assert!((arena.unified_capital.load(Ordering::Relaxed) - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn margin_guard_veta_notional_imposible_en_capital_micro() {
        // Capital 13, margen 12, leverage del core 50 (notional 600): ni a
        // 20× (tope de envío) el margen requerido (30) cabe en el 95 % del
        // margen libre (12,99, sin descontar la reserva propia — CL-41) ⇒
        // abort (paridad con el MARGIN-GUARD -2019 del vivo).
        let arena = GlobalArena::build_in_own_stack(13.0);
        let mut env = RiskEnvelope::new();
        let mut vetoes = 0u64;
        open_test_position(&arena, 100.0, 6.0, 12.0, 0.01); // notional 600
        let kept = live_envelope_gate(&arena, &mut env, 0, 100.0, 0.001, false, &mut vetoes);
        assert!(!kept, "margin-guard debía abortar (600/20 > 0.95·12,99)");
        assert_eq!(vetoes, 1);
        assert!(!arena.coins[0].positions.slot_2.is_open());
        assert!((arena.unified_capital.load(Ordering::Relaxed) - 13.0).abs() < 1e-9);
    }

    #[test]
    fn cl41_la_reserva_propia_no_veta_una_entrada_que_cabe() {
        // Capital 13 y sólo esta orden: el núcleo reservó 7 de margen a 20×
        // (nocional 140). El exchange tiene los 13 libres y la orden cabe a
        // 14×. El margen libre se medía restando la propia reserva (13 − 7):
        // ni a 20× cabía en el 95 % de 6 y se vetaba.
        let arena = GlobalArena::build_in_own_stack(13.0);
        let mut env = RiskEnvelope::new();
        let mut vetoes = 0u64;
        open_test_position(&arena, 100.0, 1.4, 7.0, 0.0);
        let kept = live_envelope_gate(&arena, &mut env, 0, 100.0, 0.001, false, &mut vetoes);
        assert!(kept, "la orden validada cabe en el margen del exchange; vetada por su propia reserva");
        assert_eq!(vetoes, 0);
    }

    #[test]
    fn cl41b_la_reserva_retiene_el_margen_del_exchange() {
        // Capital 13. A: nocional 13 validado a 5× (reserva 2,6); arranque
        // 1× ⇒ se envía a 2× y el exchange retiene 6,5. B: nocional 13
        // validado a 2× (reserva 6,5). El exchange tiene 13 − 6,5 = 6,5
        // libres y B necesita 6,5 > 95 % ⇒ veto. Con la reserva de A en 2,6
        // el margen libre parecía 10,4 y B pasaba a 2× (-2019 en el
        // exchange).
        use quantum_arena::position::PositionHorizon;
        let arena = GlobalArena::build_in_own_stack(13.0);
        let mut env = RiskEnvelope::new();
        let mut vetoes = 0u64;
        let abrir = |coin: usize, margen: f64| {
            arena.coins[coin].positions.slot_2.open_with_fee(
                true, 100.0, 0.13, margen, 1_700_000_000_000, 101.0, 99.0,
                PositionHorizon::Continuous, 0.6, 0.5, 0.0,
            );
            arena.used_margin.fetch_add(margen, Ordering::Relaxed);
        };
        // F4-H2 (Ω6-Ω7): el arranque envía al apalancamiento VALIDADO
        // (notional/margin) — A (reserva 2,6 de nocional 13) se envía a 5× y
        // el exchange retiene 2,6 (antes el arranque 1× retenía 6,5).
        abrir(0, 2.6);
        assert!(live_envelope_gate(&arena, &mut env, 0, 100.0, 0.001, false, &mut vetoes));
        let margen_a = arena.coins[0].positions.slot_2.margin_used.load(Ordering::Relaxed);
        assert!((margen_a - 2.6).abs() < 1e-9, "F4-H2: A retiene su reserva validada (5×); leído {margen_a}");
        assert!((arena.used_margin.load(Ordering::Relaxed) - 2.6).abs() < 1e-9);

        // Invariante CL-41b preservado (recalibrado a F4-H2): B con reserva
        // 10,5 se enviaría a 1× (round(13/10,5)=1) reteniendo 13 > 95% del
        // margen libre (13 − 2,6 = 10,4 ⇒ 9,88) ⇒ VETO — el margen libre se
        // mide contra lo RETENIDO, no contra la reserva.
        abrir(1, 10.5);
        assert!(
            !live_envelope_gate(&arena, &mut env, 1, 100.0, 0.001, false, &mut vetoes),
            "B no cabe en el margen que el exchange tiene libre"
        );
        assert_eq!(vetoes, 1);
        assert!((arena.used_margin.load(Ordering::Relaxed) - 2.6).abs() < 1e-9);
    }

    #[test]
    fn envelope_gate_ignora_posicion_ya_evaluada() {
        // prev_open=true: la posición ya pasó por su dictamen — no se
        // re-evalúa (idempotencia por apertura, no por tick).
        // D-714: pila suficiente para construir el arena.
        let arena = GlobalArena::build_in_own_stack(1000.0);
        let mut env = RiskEnvelope::new();
        for i in 0..500 {
            env.record_trade(i % 2 == 0, 10.0, -10.0); // no-operable
        }
        let mut vetoes = 0u64;
        open_test_position(&arena, 100.0, 1.0, 10.0, 0.05);
        let kept = live_envelope_gate(&arena, &mut env, 0, 100.0, 0.001, true, &mut vetoes);
        assert!(kept && vetoes == 0);
        assert!(arena.coins[0].positions.slot_2.is_open());
    }

    #[test]
    fn stop_pct_usa_distancia_real_del_sl() {
        // D-442: con SL al 4% y entry 100, el stop_pct debe ser 0.04 — un SL
        // amplio REDUCE el leverage de la envolvente (f/stop), no lo ignora.
        // Lo verificamos a través de max_leverage directamente (misma fórmula).
        let mut env = RiskEnvelope::new();
        for i in 0..200 {
            env.record_trade(i % 3 != 0, 12.0, -10.0); // 67% WR
        }
        let (lev_narrow, ok_n) = env.max_leverage(5_000.0, 0.01, 5.0, 1.64, 50.0);
        let (lev_wide, ok_w) = env.max_leverage(5_000.0, 0.04, 5.0, 1.64, 50.0);
        assert!(ok_n && ok_w);
        assert!(
            lev_wide < lev_narrow,
            "stop ancho debe reducir leverage: {} !< {}",
            lev_wide,
            lev_narrow
        );
    }

    #[test]
    fn vol_brake_factor_replica_curva_del_vivo() {
        // M8-C01 — paridad BT↔vivo: esta curva DEBE coincidir con
        // god_engine.rs:3846-3858. Si un lado deriva, este test falla.
        // Sin modelo {SYM}_VOL ⇒ 1.0 (paridad trivial: símbolos sin VOL).
        assert_eq!(vol_brake_factor(0.0, 0.0), 1.0);
        assert_eq!(vol_brake_factor(0.0, 2.0), 1.0);
        assert_eq!(vol_brake_factor(2.0, 0.0), 1.0);
        // ratio ≤ 1.25 ⇒ sin freno (nunca amplifica).
        assert_eq!(vol_brake_factor(1.0, 1.0), 1.0);
        assert_eq!(vol_brake_factor(1.25, 1.0), 1.0);
        assert_eq!(vol_brake_factor(0.5, 1.0), 1.0);
        // ratio = 2.5 ⇒ 1.25/2.5 = 0.5.
        assert!((vol_brake_factor(2.5, 1.0) - 0.5).abs() < 1e-12);
        // piso ×0.4: ratio = 10 ⇒ 1.25/10 = 0.125 → clamp 0.4.
        assert!((vol_brake_factor(10.0, 1.0) - 0.4).abs() < 1e-12);
        assert!((vol_brake_factor(1000.0, 1.0) - 0.4).abs() < 1e-12);
    }

    #[test]
    fn replay_con_envolvente_sigue_determinista() {
        // XLIV-12: el replay no registra specs (lo hace el llamador). Sin
        // fijarlo aquí, la 1.ª corrida podía ver el registro vacío (0 trades,
        // rechazo «spec») y la 2.ª el spec que otro test acababa de registrar
        // en paralelo (1 trade): «left: 0, right: 1» sin no-determinismo real.
        let _entorno = crate::entorno_replay::nativo();
        let ticks = synth_ticks(20_000);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let cfg = ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: 0.10,
        };
        let a = run_booktick_replay(&ticks, &genome, None, &cfg);
        let b = run_booktick_replay(&ticks, &genome, None, &cfg);
        assert_eq!(a.trades, b.trades);
        assert_eq!(a.envelope_vetoes, b.envelope_vetoes);
        assert!((a.net_pnl - b.net_pnl).abs() < 1e-12);
        assert!(a.final_capital.is_finite() && a.final_capital > 0.0);
        assert!(a.max_dd < 1.0);
    }

    // ── B3.16: bordes de OmniHistory (parse, step-function, corte t-1) ────

    fn hist_with(series: Vec<(i64, f64)>) -> OmniHistory {
        let mut s: [Vec<(i64, f64)>; 6] = Default::default();
        s[0] = series;
        OmniHistory { series: s }
    }

    #[test]
    fn value_at_primer_dia_exacto_y_hueco() {
        // Serie con hueco de fin de semana: vie 100, lun 103.
        let h = hist_with(vec![(100, 1.0), (103, 2.0)]);
        // Antes del primer dato no hay historia: nunca adelantar el viernes.
        assert_eq!(h.value_at(0, 50), 0.0);
        assert_eq!(h.value_at(0, 99), 0.0);
        // Golpe exacto.
        assert_eq!(h.value_at(0, 100), 1.0);
        // Hueco sábado(101)/domingo(102) → último conocido (viernes).
        assert_eq!(h.value_at(0, 101), 1.0);
        assert_eq!(h.value_at(0, 102), 1.0);
        // Lunes y después.
        assert_eq!(h.value_at(0, 103), 2.0);
        assert_eq!(h.value_at(0, 9999), 2.0);
    }

    #[test]
    fn corte_t1_no_usa_el_cierre_del_mismo_dia() {
        // El replay consulta day-1: para un lunes (103) pide el domingo (102)
        // → debe recibir el VIERNES (100), jamás el propio lunes (103).
        let h = hist_with(vec![(100, 1.0), (103, 2.0)]);
        let monday = 103i64;
        let prev_day = monday - 1;
        assert_eq!(prev_day, 102);
        assert_eq!(h.value_at(0, prev_day), 1.0, "t-1 debe ver el viernes");
        // Día 0: pedir -1 es válido en i64 y no anticipa el cierre de día 0.
        let h = hist_with(vec![(0, 10.0)]);
        assert_eq!(h.value_at(0, -1), 0.0);
    }

    #[test]
    fn day_of_es_piso_utc_sin_desborde() {
        assert_eq!(OmniHistory::day_of(0), 0);
        assert_eq!(OmniHistory::day_of(86_399_999), 0);
        assert_eq!(OmniHistory::day_of(86_400_000), 1);
        assert_eq!(OmniHistory::day_of(1_700_000_000_000), 19_675);
    }

    #[test]
    fn serie_vacia_es_neutra_sin_pánico() {
        let h = hist_with(vec![]);
        assert_eq!(h.value_at(0, 19_675), 0.0);
    }

    // ── XLVI·H (DIV-1): desplazamiento del harness explícito y A/B ──────

    /// El default reproduce el comportamiento histórico: el campo es 0.10 y
    /// el harness lo usa (los golden/determinismo existentes, que corren con
    /// el 0.10 literal, son la prueba bit a bit — si el default derivara,
    /// este test lo expone ANTES de tocar una corrida de aptitud).
    #[test]
    fn xlvih_default_es_el_historico_y_determinista() {
        assert_eq!(ReplayConfig::default().shift_atr_frac, 0.10);
        let _entorno = crate::entorno_replay::nativo();
        let ticks = synth_ticks(20_000);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let cfg = ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: 0.10,
        };
        let a = run_booktick_replay(&ticks, &genome, None, &cfg);
        let b = run_booktick_replay(&ticks, &genome, None, &cfg);
        assert_eq!(a.trades, b.trades);
        assert_eq!(a.net_pnl.to_bits(), b.net_pnl.to_bits());
    }

    /// Paridad de features con el vivo: shift 0.0 alimenta el libro CRUDO
    /// (`bid − 0.0` es bit-idéntico), el slippage queda sólo en la física
    /// del core. Ambos modos deterministas; negativo se sanea (nunca
    /// estrecha el libro).
    #[test]
    fn xlvih_shift_cero_paridad_y_negativo_saneado() {
        let _entorno = crate::entorno_replay::nativo();
        let ticks = synth_ticks(20_000);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let base = |frac: f64| ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: frac,
        };
        // Determinismo en el modo paridad.
        let a1 = run_booktick_replay(&ticks, &genome, None, &base(0.0));
        let a2 = run_booktick_replay(&ticks, &genome, None, &base(0.0));
        assert_eq!(a1.trades, a2.trades);
        assert_eq!(a1.net_pnl.to_bits(), a2.net_pnl.to_bits());
        // Negativo = 0 (sanidad: nunca estrecha).
        let neg = run_booktick_replay(&ticks, &genome, None, &base(-5.0));
        assert_eq!(neg.trades, a1.trades);
        assert_eq!(neg.net_pnl.to_bits(), a1.net_pnl.to_bits());
        // Sano en el modo paridad: capital finito positivo y DD acotado.
        assert!(a1.final_capital.is_finite() && a1.final_capital > 0.0);
        assert!(a1.max_dd < 1.0);
    }

    /// R6-A6 (Ola Ω42): Paridad BT↔vivo en publicación de macro_staleness_ms en registry.
    /// Sin omni (omni_neutral), debe reportar u64::MAX (fail-safe amortiguado al 40%).
    /// Con omni válido, debe reportar frescura <= 60_000 ms.
    #[test]
    fn r6_a6_macro_staleness_parity_with_registry() {
        let _entorno = crate::entorno_replay::nativo();
        let ticks = synth_ticks(200);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let cfg = ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 50,
            trade_only: false,
            shift_atr_frac: 0.0,
        };

        // Caso 1: Sin historia macro (omni = None)
        let mut staleness_seen_neutral = 0.0;
        let _ = run_booktick_replay_observed(&ticks, &genome, None, &cfg, |_idx, core| {
            staleness_seen_neutral = core.arena.registry.get_value_or("macro_staleness_ms", 0.0);
        });
        assert_eq!(
            staleness_seen_neutral,
            u64::MAX as f64,
            "Sin macro en replay debe publicar u64::MAX como el host en vivo"
        );

        // Caso 2: Con historia macro válida
        let hist = hist_with(vec![(100, 4500.0)]);
        let mut staleness_seen_valid = u64::MAX as f64;
        let _ = run_booktick_replay_observed(&ticks, &genome, Some(&hist), &cfg, |_idx, core| {
            staleness_seen_valid = core.arena.registry.get_value_or("macro_staleness_ms", u64::MAX as f64);
        });
        assert!(
            staleness_seen_valid <= 60_000.0,
            "Con macro válido en replay debe publicar staleness <= 60s (fresco), visto: {}",
            staleness_seen_valid
        );
    }
}

// ── SOL-R5-02 (GLM 123): mark-to-market del capital final ─────────────
#[cfg(test)]
mod sol_r5_02_tests {
    use super::*;

    /// Copia local del helper de `mod tests` (privado ahí): caminata
    /// determinista suave + spread, SIN direccionalidad falsa.
    fn synth_ticks(n: usize) -> Vec<ReplayTick> {
        let mut seed: u64 = 7;
        let mut p = 60_000.0f64;
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = ((seed >> 33) as f64 / u32::MAX as f64) - 0.5;
                p *= 1.0 + noise * 0.0004;
                ReplayTick {
                    ts_ms: 1_700_000_000_000 + i as u64 * 100,
                    bid: p - 0.5,
                    ask: p + 0.5,
                    bid_qty: 1.0 + noise.abs(),
                    ask_qty: 1.0 + (1.0 - noise.abs()),
                }
            })
            .collect()
    }

    fn cfg() -> ReplayConfig {
        ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: 0.10,
        }
    }

    /// (1) INTEGRACIÓN: la cinta sintética con el forest baseline no
    /// dispara entradas (predicciones 0.5 — el motor real necesita ML
    /// entrenado), así que materializa el caso cerrado. La caja se lee
    /// después del replay mediante el Arc retenido: capital = caja + MTM.
    /// Sin posiciones, la paridad de caja es bit-exacta; con riesgo abierto,
    /// el MTM neto puede ser exactamente cero y conservar el mismo capital.
    #[test]
    fn sol_r5_02_caso_cerrado_o_abierto_pero_nunca_ciego() {
        let _entorno = crate::entorno_replay::nativo(); // sin spec: 0 trades, rechazo «spec»
        let ticks = synth_ticks(8_000);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let mut arena_final: Option<Arc<GlobalArena>> = None;
        let stats = run_booktick_replay_with_observer(&ticks, &genome, None, &cfg(), |_, core| {
            arena_final = Some(Arc::clone(&core.arena));
        });
        let arena_final = arena_final.expect("la cinta no vacia debe visitar el observador");
        let caja_final = arena_final.unified_capital.load(Ordering::Relaxed);
        let posiciones_reales = arena_final
            .coins
            .iter()
            .map(|coin| coin.positions.slots().iter().filter(|slot| slot.is_open()).count())
            .sum::<usize>();
        assert_eq!(stats.open_positions_end, posiciones_reales);
        assert!(
            (stats.final_capital - (caja_final + stats.mtm_unrealized_pnl)).abs() < 1e-9,
            "capital {} == caja {} + MTM {}",
            stats.final_capital,
            caja_final,
            stats.mtm_unrealized_pnl
        );
        if stats.open_positions_end == 0 {
            assert_eq!(stats.final_capital.to_bits(), caja_final.to_bits());
            assert_eq!(stats.mtm_unrealized_pnl, 0.0);
        }
    }

    #[test]
    fn mtm_open_position_can_equal_cash_when_net_mark_is_exactly_zero() {
        let arena = GlobalArena::build_in_own_stack(1024.0);
        // Binary-exact values: gross 128 - 127.875 = 0.125;
        // estimated exit cost 128 * (1/2048 + 1/2048) = 0.125.
        arena.config.live_taker_fee.store(1.0 / 2048.0, Ordering::Relaxed);
        arena.config.base_slippage_floor.store(1.0 / 2048.0, Ordering::Relaxed);
        arena.coins[0].positions.slot_0.open(
            true, 127.875, 1.0, 128.0, 1_700_000_000_000, 256.0, 64.0,
        );
        let snap = arena.coins[0].positions.slot_0.snapshot().expect("open risk is mandatory");
        assert!(snap.is_long);
        assert_eq!(snap.entry_price, 127.875);
        assert_eq!(snap.quantity, 1.0);
        let cash = arena.unified_capital.load(Ordering::Relaxed);
        assert_eq!(cash.to_bits(), 1024.0f64.to_bits());
        let mut stats = ReplayStats { final_capital: cash, ..Default::default() };
        aplicar_mtm_final(&arena, &[128.0, 0.0, 0.0, 0.0], &mut stats);
        assert_eq!(stats.open_positions_end, 1);
        assert!(arena.coins[0].positions.slot_0.is_open());
        assert_eq!(stats.mtm_unrealized_pnl.to_bits(), 0.0f64.to_bits());
        assert_eq!(stats.final_capital.to_bits(), cash.to_bits());
        assert_eq!(arena.unified_capital.load(Ordering::Relaxed).to_bits(), cash.to_bits());
    }

    /// (2) UNITARIO del bloque MTM con posición INYECTADA por la API
    /// pública del PositionManager (el contrato es «dado riesgo abierto
    /// al cierre, se valúa», no «el ML sintético dispara»): ganador
    /// sube neto de fricción, perdedor baja, la fricción NO es gratis,
    /// y sin posiciones la paridad es bit-exacta.
    #[test]
    fn sol_r5_02_mtm_unitario_ganador_perdedor_y_paridad() {
        let arena = GlobalArena::build_in_own_stack(1000.0);

        // (a) Paridad: sin posiciones el MTM es un no-op bit-exacto.
        let mut stats = ReplayStats {
            final_capital: 1000.0,
            ..Default::default()
        };
        aplicar_mtm_final(&arena, &[0.0; 4], &mut stats);
        assert_eq!(stats.final_capital.to_bits(), 1000.0f64.to_bits());
        assert_eq!(stats.open_positions_end, 0);
        assert_eq!(stats.mtm_unrealized_pnl, 0.0);

        let taker = arena.config.live_taker_fee.load(Ordering::Relaxed);
        let slip = arena
            .config
            .base_slippage_floor
            .load(Ordering::Relaxed)
            .max(0.0);
        let fric = (taker + slip).max(0.0);

        // (b) Long GANADOR: entry 60_000, mid final 66_000, qty 0.01.
        // open_positions_end == 1 también es el assert de que abrió.
        arena.coins[0].positions.slot_0.open(
            true,
            60_000.0,
            0.01,
            100.0,
            1_700_000_000_000,
            66_000.0,
            54_000.0,
        );
        let mut stats = ReplayStats {
            final_capital: 1000.0,
            ..Default::default()
        };
        aplicar_mtm_final(&arena, &[66_000.0, 0.0, 0.0, 0.0], &mut stats);
        assert_eq!(stats.open_positions_end, 1);
        let bruto = (66_000.0 - 60_000.0) * 0.01; // 60.0
        let esperado = bruto - 66_000.0 * 0.01 * fric;
        assert!(
            (stats.mtm_unrealized_pnl - esperado).abs() < 1e-9,
            "mtm {} == esperado {} (fric={})",
            stats.mtm_unrealized_pnl,
            esperado,
            fric
        );
        assert!((stats.final_capital - (1000.0 + esperado)).abs() < 1e-9);
        assert!(stats.final_capital > 1000.0, "ganador neto de fricción");
        assert!(esperado < bruto, "la fricción NO es gratis: {} < {}", esperado, bruto);

        // (c) Short PERDEDOR en el mismo mid (entry 60_000, subió a
        // 66_000): se refleja hacia abajo — final < caja.
        arena.coins[0].positions.slot_1.open(
            false,
            60_000.0,
            0.01,
            100.0,
            1_700_000_000_001,
            54_000.0,
            66_000.0,
        );
        let mut stats = ReplayStats {
            final_capital: 1000.0,
            ..Default::default()
        };
        aplicar_mtm_final(&arena, &[66_000.0, 0.0, 0.0, 0.0], &mut stats);
        assert_eq!(stats.open_positions_end, 2);
        let short_neto = -bruto - 66_000.0 * 0.01 * fric;
        let total = esperado + short_neto;
        assert!(
            (stats.mtm_unrealized_pnl - total).abs() < 1e-9,
            "mtm agregado {} == long {} + short {}",
            stats.mtm_unrealized_pnl,
            esperado,
            short_neto
        );
        assert!(stats.final_capital < 1000.0, "el perdedor se refleja: {} < 1000", stats.final_capital);
    }
}

// ── SOL-R4-01 (GLM 124): span EJECUTADO del panel y causa de fin ─────
#[cfg(test)]
mod sol_r4_01_tests {
    use super::*;

    fn synth_ticks(n: usize) -> Vec<ReplayTick> {
        let mut seed: u64 = 7;
        let mut p = 60_000.0f64;
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = ((seed >> 33) as f64 / u32::MAX as f64) - 0.5;
                p *= 1.0 + noise * 0.0004;
                ReplayTick {
                    ts_ms: 1_700_000_000_000 + i as u64 * 100,
                    bid: p - 0.5,
                    ask: p + 0.5,
                    bid_qty: 1.0 + noise.abs(),
                    ask_qty: 1.0 + (1.0 - noise.abs()),
                }
            })
            .collect()
    }

    fn cfg() -> ReplayConfig {
        ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: 0.10,
        }
    }

    /// (1) Sin ruina: el camino completo se ejecuta — span ejecutado ==
    /// cinta (bit-paridad del panel con el régimen pre-fix: la cinta se
    /// recorre entera y TapeEnd es la causa).
    #[test]
    fn sol_r4_01_sin_ruina_span_ejecutado_es_la_cinta_entera() {
        let _entorno = crate::entorno_replay::nativo();
        let ticks = synth_ticks(8_000);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let stats = run_booktick_replay(&ticks, &genome, None, &cfg());
        assert_eq!(stats.close_reason, ReplayCloseReason::TapeEnd);
        assert_eq!(stats.executed_ticks, ticks.len() as u64);
        assert_eq!(stats.executed_last_ts, ticks.last().unwrap().ts_ms);
        let span_ms = ticks.last().unwrap().ts_ms - ticks[0].ts_ms;
        let span_dias_esperado = span_ms as f64 / 86_400_000.0;
        assert!(
            (stats.metrics.span_days - span_dias_esperado).abs() < 1e-12,
            "sin ruina el panel anualiza la cinta: {} == {}",
            stats.metrics.span_days,
            span_dias_esperado
        );
    }

    /// (2) CONTRATO CENTRAL (fixture 5-de-10 de Sol, inyectado): ruina a
    /// MITAD de cinta ⇒ el span ejecutado termina EN el tick de ruina, la
    /// causa es distinguible y el panel anualiza sobre lo EJECUTADO (pre-
    /// fix anualizaba la cinta completa: ×2.000000 exacto, turnover/día
    /// +100%). La ruina se inyecta por la API pública del observer
    /// (unified_capital.store(0.0) — el loop corta en su check de cap).
    #[test]
    fn sol_r4_01_ruina_a_mitad_anualiza_solo_lo_ejecutado() {
        let _entorno = crate::entorno_replay::nativo();
        // 8001 ticks = 8000 intervalos: la ruina en el tick 4000 deja
        // 4000 intervalos ejecutados — la cinta es EXACTAMENTE el doble
        // (paridad del fixture 5-de-10 de Sol).
        let ticks = synth_ticks(8_001);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        const RUINA_EN: usize = 4_000;
        let stats = run_booktick_replay_with_observer(
            &ticks,
            &genome,
            None,
            &cfg(),
            |i, core| {
                if i == RUINA_EN {
                    core.arena
                        .unified_capital
                        .store(0.0, std::sync::atomic::Ordering::Relaxed);
                }
            },
        );
        assert_eq!(stats.close_reason, ReplayCloseReason::Ruin, "causa distinguible");
        assert_eq!(stats.executed_last_ts, ticks[RUINA_EN].ts_ms);
        assert_eq!(stats.executed_ticks, (RUINA_EN + 1) as u64);
        // El panel anualiza lo EJECUTADO: mitad de cinta exacta.
        let span_ejecutado_ms = ticks[RUINA_EN].ts_ms - ticks[0].ts_ms;
        let span_dias = span_ejecutado_ms as f64 / 86_400_000.0;
        assert!(
            (stats.metrics.span_days - span_dias).abs() < 1e-12,
            "span_days {} == ejecutado {} (NO la cinta completa)",
            stats.metrics.span_days,
            span_dias
        );
        // La relación estructural del testigo de Sol: el span de cinta es
        // EXACTAMENTE el doble del ejecutado (fixture 5-de-10) — anualizar
        // la cinta duplicaría todo lo por-día.
        let span_cinta_ms = ticks.last().unwrap().ts_ms - ticks[0].ts_ms;
        assert_eq!(span_cinta_ms, 2 * span_ejecutado_ms);
    }

    /// (3) Guard degenerado: NO corrió replay — causa NoReplay, cero
    /// ejecutado. Extiende la caracterización del centinela de Sol
    /// (final_capital=0.0): ahora además es distinguible POR CAMPO.
    #[test]
    fn sol_r4_01_guard_degenerado_dice_noreplay() {
        let ticks = synth_ticks(205); // 205 − warmup 200 = 5 ≤ 10
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let stats = run_booktick_replay(&ticks, &genome, None, &cfg());
        assert_eq!(stats.close_reason, ReplayCloseReason::NoReplay);
        assert_eq!(stats.executed_ticks, 0);
        assert_eq!(stats.executed_last_ts, 0);
        assert_eq!(stats.final_capital, 0.0, "centinela sin replay");
    }

    /// (4) Aduana: los ticks invalidados (bid<=0) NO cuentan como
    /// ejecutados — executed_last_ts es el ts del último tick VÁLIDO.
    #[test]
    fn sol_r4_01_aduana_rechazados_no_cuentan_como_ejecutados() {
        let _entorno = crate::entorno_replay::nativo();
        let mut ticks = synth_ticks(8_000);
        // Invalidar el tramo final: los últimos 100 ticks violan la aduana.
        for t in ticks.iter_mut().rev().take(100) {
            t.bid = 0.0;
        }
        let ultimo_valido_ts = ticks[ticks.len() - 101].ts_ms;
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let stats = run_booktick_replay(&ticks, &genome, None, &cfg());
        assert_eq!(stats.close_reason, ReplayCloseReason::TapeEnd);
        assert_eq!(
            stats.executed_ticks,
            (ticks.len() - 100) as u64,
            "solo los aceptados por la aduana cuentan"
        );
        assert_eq!(stats.executed_last_ts, ultimo_valido_ts);
    }
}

// ── SOL-R5-02-B (GLM 126): el MTM post-ruina no mira el futuro ───────
#[cfg(test)]
mod sol_r5_02b_tests {
    use super::*;

    /// Cinta DETERMINISTA: plana ~60_000 hasta `ruptura` (incluido) y
    /// rampa hasta ~120_000 después — el futuro halado que el MTM NO
    /// debe usar si la simulación cortó en `ruptura`.
    fn cinta_con_futuro_halado(n: usize, ruptura: usize) -> Vec<ReplayTick> {
        (0..n)
            .map(|i| {
                let p = if i <= ruptura {
                    60_000.0
                } else {
                    60_000.0 * (1.0 + (i - ruptura) as f64 / (n - ruptura) as f64)
                };
                ReplayTick {
                    ts_ms: 1_700_000_000_000 + i as u64 * 100,
                    bid: p - 0.5,
                    ask: p + 0.5,
                    bid_qty: 1.0,
                    ask_qty: 1.0,
                }
            })
            .collect()
    }

    fn cfg() -> ReplayConfig {
        ReplayConfig {
            initial_capital: 1000.0,
            warmup_ticks: 200,
            trade_only: false,
            shift_atr_frac: 0.10,
        }
    }

    /// CONTRATO CENTRAL (residual de Sol, SOL_CONT2 §5): posición long
    /// abierta antes del corte, ruina inyectada en `ruptura`, y la cinta
    /// DUPLICA el precio después. El MTM debe valuar al mid del tick de
    /// ruina (60_000) — el futuro halado (~120_000) jamás entra al
    /// fitness. Pre-fix (GLM 123): re-escaneo de la cinta completa ⇒
    /// look-ahead contable.
    #[test]
    fn sol_r5_02b_mtm_post_ruina_no_mira_el_futuro() {
        let _entorno = crate::entorno_replay::nativo();
        const RUPTURA: usize = 4_000;
        // La posición abre UN tick antes del corte: vive lo mínimo en el
        // motor (sin paths defensivos espurios) y entry == mid del corte.
        const ABRE_EN: usize = RUPTURA - 1;
        let ticks = cinta_con_futuro_halado(8_001, RUPTURA);
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let stats = run_booktick_replay_with_observer(
            &ticks,
            &genome,
            None,
            &cfg(),
            |i, core| {
                if i == ABRE_EN {
                    core.arena.coins[0].positions.slot_0.open(
                        true,
                        60_000.0,
                        0.01,
                        10.0,
                        1_700_000_000_000 + i as u64 * 100,
                        66_000.0,
                        54_000.0,
                    );
                }
                if i == RUPTURA {
                    core.arena
                        .unified_capital
                        .store(0.0, std::sync::atomic::Ordering::Relaxed);
                }
            },
        );
        assert_eq!(stats.close_reason, ReplayCloseReason::Ruin);
        assert!(stats.open_positions_end >= 1, "la posición sigue abierta al corte");
        // Mid del tick de ruina: 60_000 (cinta plana hasta el corte).
        // Mid del final de cinta: ~120_000. El MTM correcto usa el primero:
        // bruto = 0 (entró y cortó al mismo precio), neto = −fricción.
        // El PRE-fix (re-escaneo de cinta completa) daría ~+600 — la
        // aserción < 50 lo detecta con margen 10x.
        assert!(
            stats.mtm_unrealized_pnl <= 0.0 && stats.mtm_unrealized_pnl > -10.0,
            "mtm {} valúa al mid del CORTE (~60k con fricción), no al futuro (~120k daría +600)",
            stats.mtm_unrealized_pnl
        );
        assert!(
            stats.mtm_unrealized_pnl < 50.0,
            "look-ahead detectado: mtm {} refleja precios post-break",
            stats.mtm_unrealized_pnl
        );
    }

    /// Paridad del caso TapeEnd con tramo final INVÁLIDO: el mid de
    /// valuación es el del último tick ACEPTADO (la aduana y el tracking
    /// comparten criterio — bit-paridad con el re-escaneo del 123, que
    /// también saltaba inválidos).
    #[test]
    fn sol_r5_02b_paridad_con_tramo_final_invalido() {
        let _entorno = crate::entorno_replay::nativo();
        let mut ticks = cinta_con_futuro_halado(8_001, 20_000); // toda plana 60_000
        for t in ticks.iter_mut().rev().take(100) {
            t.bid = 0.0; // aduana F2.1: inválidos
        }
        let ultimo_valido_mid = ticks[ticks.len() - 101].mid();
        let genome = SuperGenotype::new_baseline(0.0002, 0.0005);
        let stats = run_booktick_replay_with_observer(&ticks, &genome, None, &cfg(), |i, core| {
            if i == 7_000 {
                core.arena.coins[0].positions.slot_0.open(
                    true,
                    60_000.0,
                    0.01,
                    10.0,
                    1_700_000_000_000 + i as u64 * 100,
                    66_000.0,
                    54_000.0,
                );
            }
        });
        assert_eq!(stats.close_reason, ReplayCloseReason::TapeEnd);
        assert!(stats.open_positions_end >= 1);
        // Valuado al mid del último VÁLIDO (~60_000), no a 0 ni a un
        // inválido: pnl bruto ≈ 0, neto = −fricción pequeña.
        assert!(
            stats.mtm_unrealized_pnl > -10.0 && stats.mtm_unrealized_pnl <= 0.0,
            "paridad: mtm {} con último mid válido {}",
            stats.mtm_unrealized_pnl,
            ultimo_valido_mid
        );
    }
}

#[cfg(test)]
mod tests_lc_f0_20 {
    use super::*;

    fn recibo(event_time_ms: u64, quantity: f64) -> ReciboDeCierre {
        ReciboDeCierre {
            event_time_ms,
            quantity,
            entry_price: 100.0,
            exit_price: 99.0,
            gross_pnl: -quantity,
            entry_fee: quantity * 100.0 * 0.0005,
            exit_fee: quantity * 99.0 * 0.0005,
        }
    }

    /// El recibo sólo vale para el cierre de su llamada: mismo reloj de
    /// evento y misma cantidad cerrada (bits), importes finitos.
    #[test]
    fn recibo_del_cierre_exige_que_sea_de_ese_cierre() {
        let r = recibo(7_000, 0.5);
        assert_eq!(recibo_del_cierre(Some(r), 7_000, 0.5), Some(r));
        assert_eq!(recibo_del_cierre(None, 7_000, 0.5), None);
        assert_eq!(recibo_del_cierre(Some(r), 7_001, 0.5), None, "otro evento");
        assert_eq!(
            recibo_del_cierre(Some(r), 7_000, 0.25),
            None,
            "otra cantidad"
        );
        let mut nan = r;
        nan.exit_fee = f64::NAN;
        assert_eq!(
            recibo_del_cierre(Some(nan), 7_000, 0.5),
            None,
            "comisión no finita"
        );
        let mut sin_salida = r;
        sin_salida.exit_price = 0.0;
        assert_eq!(
            recibo_del_cierre(Some(sin_salida), 7_000, 0.5),
            None,
            "precio de salida"
        );
        // Un rebate (comisión negativa) es un importe cobrado válido.
        let mut rebate = r;
        rebate.exit_fee = -0.01;
        assert_eq!(recibo_del_cierre(Some(rebate), 7_000, 0.5), Some(rebate));
    }

    /// Un cierre sin recibo se cuenta aparte y no recibe ninguna tarifa:
    /// comisiones, bruto, WR bruto y turnover sólo suman los cierres con recibo.
    #[test]
    fn panel_cuenta_aparte_el_cierre_sin_recibo() {
        let r = recibo(7_000, 1.0);
        let neto = (r.gross_pnl - r.exit_fee) - r.entry_fee;
        let mut panel = PanelDeRecibos::default();
        panel.registrar(neto, Some(r));
        panel.registrar(0.75, None);
        assert_eq!(panel.sin_recibo, 1);
        assert_eq!(panel.fees.to_bits(), r.total_fees().to_bits());
        assert_eq!(panel.gross.to_bits(), (neto + r.total_fees()).to_bits());
        assert_eq!(panel.wins_gross, 0, "el bruto del SL es negativo");
        assert_eq!(
            panel.turnover_notional.to_bits(),
            (100.0f64 + 99.0).to_bits()
        );
        let stats = ReplayStats {
            trades: 2,
            wins_gross: panel.wins_gross,
            closes_without_receipt: panel.sin_recibo,
            ..ReplayStats::default()
        };
        assert_eq!(
            stats.wr_gross(),
            0.0,
            "WR bruto sobre el único cierre con recibo"
        );
    }
}
