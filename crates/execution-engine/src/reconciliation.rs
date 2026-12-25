//! RECONCILIACIÓN (F1.7) — verdad del exchange vs estado local.
//!
//! QUÉ: GET /fapi/v2/positionRisk (firmado) y diff contra OrderRegistry.
//! POR QUÉ: directiva de arranque — "saber si hay posiciones abiertas ANTES de
//!      operar" + contención de drift (ordenes huérfanas, fills perdidos,
//!      OCO que quedó a medias, posiciones manuales desde la app de Binance).
//! CUÁNDO: al arranque (obligatorio, F7.1 lo gatea) y periódicamente.

use crate::order_registry::OrderRegistry;
use serde::Deserialize;

/// Entrada de /fapi/v2/positionRisk.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct PositionRiskEntry {
    #[serde(default)]
    pub symbol: String,
    // Sin valor por defecto: una cantidad ausente no es una posición cerrada.
    #[serde(
        rename = "positionAmt",
        deserialize_with = "crate::order_types::string_or_f64"
    )]
    pub position_amt: f64,
    #[serde(
        rename = "entryPrice",
        deserialize_with = "crate::order_types::string_or_f64",
        default
    )]
    pub entry_price: f64,
    #[serde(
        rename = "unRealizedProfit",
        deserialize_with = "crate::order_types::string_or_f64",
        default
    )]
    pub unrealized_pnl: f64,
    #[serde(
        rename = "liquidationPrice",
        deserialize_with = "crate::order_types::string_or_f64",
        default
    )]
    pub liquidation_price: f64,
    #[serde(
        rename = "markPrice",
        deserialize_with = "crate::order_types::string_or_f64",
        default
    )]
    pub precio_marca: f64,
    #[serde(deserialize_with = "crate::order_types::string_or_f64", default)]
    pub leverage: f64,
    #[serde(rename = "positionSide", default)]
    pub position_side: String,
    #[serde(rename = "updateTime", default)]
    pub update_time: u64,
}

/// Sólo el vigilante usa V3. El dato opcional nunca condiciona la protección.
#[derive(Default)]
pub(crate) struct ColaAdl(std::collections::HashMap<(String, bool), u64>);

impl ColaAdl {
    pub(crate) fn leer(
        &mut self,
        texto: &str,
        mut avisar: impl FnMut(&PositionRiskEntry, u64),
    ) -> Result<Vec<PositionRiskEntry>, String> {
        #[derive(Deserialize)]
        struct Fila {
            #[serde(flatten)]
            posicion: PositionRiskEntry,
            #[serde(default)]
            adl: serde_json::Value,
        }
        let filas: Vec<Fila> =
            serde_json::from_str(texto).map_err(|e| format!("POSITION_RISK_V3: {e}"))?;
        // Las mismas exigencias que la lectura V2: una fila rota no prueba que se haya cerrado.
        let mut vistas = std::collections::HashMap::new();
        for (i, fila) in filas.iter().enumerate() {
            let p = &fila.posicion;
            if !crate::execution_evidence::registrar_pierna(
                &mut vistas,
                &p.symbol,
                &p.position_side,
                p.position_amt,
            ) {
                return Err(format!("POSITION_RISK_V3: pierna inválida en fila {i}"));
            }
        }
        let mut abiertas = std::collections::HashMap::new();
        for fila in &filas {
            let p = &fila.posicion;
            if !p.is_open() {
                continue;
            }
            let clave = (p.symbol.clone(), p.is_long());
            let anterior = self.0.get(&clave).copied();
            let actual = fila.adl.as_u64().filter(|q| *q <= 4);
            if let Some(q) = actual.filter(|q| *q >= 3 && anterior.is_some_and(|a| a < *q)) {
                avisar(p, q);
            }
            if let Some(q) = actual.or(anterior) {
                abiertas.insert(clave, q);
            }
        }
        self.0 = abiertas;
        Ok(filas.into_iter().map(|f| f.posicion).collect())
    }
}

/// Apalancamiento canónico del régimen micro ($13 USD / N <= 3 operaciones).
/// Con nocional mínimo de ~$5.10 USDT, 5.0x apalancamiento requiere exactamente
/// $1.02 de margen (7.85% de la cuenta), permitiendo hasta 2 posiciones concurrentes ($2.04)
/// y manteniendo >= $10.96 (84.31%) de margen libre.
pub const CANONICAL_MICRO_LEVERAGE: f64 = 5.0;

impl PositionRiskEntry {
    pub fn is_open(&self) -> bool {
        self.position_amt.is_finite() && self.position_amt != 0.0
    }

    pub fn is_long(&self) -> bool {
        let side = self.position_side.trim();
        if side.eq_ignore_ascii_case("LONG") {
            true
        } else if side.eq_ignore_ascii_case("SHORT") {
            false
        } else {
            self.position_amt > 0.0
        }
    }

    /// CL-210 (N50): `otra` es una lectura de la MISMA pierna: mismo símbolo y
    /// mismo `positionSide` (LONG, SHORT o BOTH; sin distinguir mayúsculas ni
    /// espacios). No mira el signo: en one-way la fila BOTH sigue siendo la
    /// de la posición aunque su cantidad haya cambiado de signo entre dos
    /// lecturas, y en hedge el modo no puede cambiar con piernas abiertas.
    pub fn misma_pierna(&self, otra: &PositionRiskEntry) -> bool {
        self.symbol == otra.symbol
            && self
                .position_side
                .trim()
                .eq_ignore_ascii_case(otra.position_side.trim())
    }
}

/// Una pierna abierta siempre exige margen positivo y una palanca entera observada.
pub fn margen_de_posicion(cantidad: f64, precio: f64, palanca: f64) -> Option<f64> {
    if !palanca.is_finite() || palanca < 1.0 || palanca.fract() != 0.0 {
        return None;
    }
    let margen = cantidad.abs() * precio / palanca;
    (margen.is_finite() && margen > 0.0).then_some(margen)
}

/// CL-12 — cantidad abierta del LADO pedido de un símbolo. En modo hedge
/// `positionRisk` trae DOS registros por símbolo (LONG y SHORT); buscar sólo
/// por símbolo podía devolver el del lado contrario: el protocolo de
/// emergencia del host cerraba con la cantidad del otro lado (-2022 y
/// escalada) o dimensionaba el bracket con ella (protección parcial).
pub fn cantidad_abierta_del_lado(
    posiciones: &[PositionRiskEntry],
    symbol: &str,
    is_long: bool,
) -> Option<f64> {
    posiciones
        .iter()
        .find(|p| p.symbol == symbol && p.is_open() && p.is_long() == is_long)
        .map(|p| p.position_amt.abs())
}

/// El OMS y la purga descuentan cada remanente una sola vez por símbolo y lado.
pub fn objetivo_respaldado(
    posiciones: &[PositionRiskEntry],
    orden: &crate::order_types::OrderAck,
    largo: bool,
    usadas: &mut std::collections::HashMap<(String, bool), f64>,
) -> bool {
    let Some(p) = posiciones.iter().find(|p| {
        p.symbol == orden.symbol
            && p.is_open()
            && p.position_side == orden.lado_posicion
            && (p.position_amt > 0.0) == largo
    }) else {
        return false;
    };
    let usada = usadas.entry((orden.symbol.clone(), largo)).or_default();
    // Binance da ocho decimales: 100000,001 − 100000 no es 0,0010000000038, y 0,006 + 0,003 no es más que 0,009.
    let total = *usada + (orden.remaining_qty() * 1e8).round() / 1e8;
    if total > p.position_amt.abs() * (1.0 + 1e-9) {
        return false;
    }
    *usada = total;
    true
}

/// CL-16 — adopción de una posición remota al arrancar en una ranura LIBRE.
///
/// En modo hedge `positionRisk` trae una fila por pierna y las dos piernas de
/// un símbolo pueden estar abiertas a la vez (`find_resonant_slot` sólo
/// bloquea la misma dirección). La adopción escribía siempre en la ranura
/// `position`: la segunda pierna pisaba a la primera (reapertura sin cierre)
/// y el margen de la primera quedaba reservado en `used_margin` sin ninguna
/// ranura que lo liberase. Además el margen se reservaba ANTES de saber si la
/// apertura se aceptaba (D-729 rechaza precio o cantidad no válidos).
///
/// Devuelve la ranura abierta, o `None` si no hay ranura libre o la apertura
/// se rechaza: en ese caso el llamador NO debe reservar margen. Se prefiere la
/// ranura `position` (la de siempre) y después las otras.
pub fn adoptar_en_ranura_libre(
    posiciones: &quantum_arena::position::PositionManager,
    is_long: bool,
    precio: f64,
    cantidad: f64,
    margen: f64,
    ahora_ms: u64,
) -> Option<usize> {
    let libre = [2usize, 0, 1]
        .into_iter()
        .find(|&i| !posiciones.get_slot(i).is_open())?;
    posiciones
        .get_slot(libre)
        .open_with_horizon(
            is_long,
            precio,
            cantidad,
            margen,
            ahora_ms,
            0.0,
            0.0,
            quantum_arena::position::PositionHorizon::Continuous,
        )
        .then_some(libre)
}

#[derive(Debug, Default)]
pub struct ReconciliationReport {
    /// Posiciones abiertas en el exchange (la verdad a adoptar).
    pub open_positions: Vec<PositionRiskEntry>,
    /// Órdenes activas en el registro local SIN posición remota asociada
    /// (sospecha de fill perdido o cancel no confirmado).
    pub suspicious_active_orders: Vec<String>,
    /// D-417: Órdenes abiertas en el exchange (GET /fapi/v1/openOrders) que no están en el registro local
    /// (órdenes resting huérfanas en Binance tras reinicio o desconexión).
    pub orphan_remote_orders: Vec<crate::order_types::OrderAck>,
    /// Resumen humano para telemetría/decisiones.
    pub summary: String,
}

/// D-417: Reconciliación omnisciente completa incluyendo posiciones y órdenes resting abiertas en Binance.
pub fn reconcile_with_orders(
    remote: &[PositionRiskEntry],
    remote_orders: &[crate::order_types::OrderAck],
    registry: &OrderRegistry,
) -> ReconciliationReport {
    let mut report = ReconciliationReport::default();
    report.open_positions = remote.iter().filter(|p| p.is_open()).cloned().collect();

    let remote_map: std::collections::HashMap<(&str, &str), &PositionRiskEntry> = remote
        .iter()
        .map(|p| ((p.symbol.as_str(), p.position_side.as_str()), p))
        .collect();

    // Auditar TODAS las órdenes locales activas contra la realidad del exchange
    for o in registry.active_orders() {
        let sym = o.symbol.as_str();
        let side_key = if o.position_side.is_empty() {
            "BOTH"
        } else {
            o.position_side.as_str()
        };
        let matching_p = remote_map
            .get(&(sym, side_key))
            .copied()
            .or_else(|| remote_map.get(&(sym, "BOTH")).copied())
            .or_else(|| remote_map.get(&(sym, "")).copied())
            .or_else(|| remote.iter().find(|p| p.symbol == sym));

        if let Some(p) = matching_p {
            if !p.is_open() {
                // Orden local activa pero posición remota plana (0.0): orden huérfana
                report.suspicious_active_orders.push(format!(
                    "{} orden {} activa (restante {}) con posición remota plana (0.0)",
                    sym,
                    o.client_order_id,
                    o.remaining_qty()
                ));
            }
        } else {
            // Símbolo no presente en el exchange report
            report.suspicious_active_orders.push(format!(
                "{} orden {} activa sin entrada remota",
                sym, o.client_order_id
            ));
        }
    }

    // D-417: Detectar órdenes resting en Binance no reconocidas en el registro local
    let local_active_ids: std::collections::HashSet<String> = registry
        .active_orders()
        .into_iter()
        .map(|o| o.client_order_id)
        .collect();

    for ro in remote_orders {
        if !local_active_ids.contains(&ro.client_order_id) {
            report.orphan_remote_orders.push(ro.clone());
        }
    }

    report.summary = format!(
        "reconciliación: {} posiciones abiertas en exchange, {} órdenes locales sospechosas, {} órdenes remotas huérfanas [{}]",
        report.open_positions.len(),
        report.suspicious_active_orders.len(),
        report.orphan_remote_orders.len(),
        report
            .open_positions
            .iter()
            .map(|p| format!("{} {}", p.symbol, p.position_amt))
            .collect::<Vec<_>>()
            .join(", ")
    );
    report
}

/// Diff puro (testeable sin red): posición remota como fuente de verdad.
pub fn reconcile(remote: &[PositionRiskEntry], registry: &OrderRegistry) -> ReconciliationReport {
    reconcile_with_orders(remote, &[], registry)
}

impl ReconciliationReport {
    /// Legacy explicit-scenario wrapper. Its historical positive-rate/VIP0
    /// fallback remains for existing callers; it is not live symbol evidence.
    /// The host must use `apply_to_registry_with_rates` instead.
    pub fn apply_to_registry(&self, registry: &OrderRegistry, taker_fee_rate: f64) -> usize {
        let fee = if taker_fee_rate.is_finite() && taker_fee_rate > 0.0 {
            taker_fee_rate
        } else {
            0.0005
        };
        self.apply_to_registry_with_rates(registry, |_| Some(fee))
    }

    /// Adopt with a current rate for each symbol, preserving signed rebates and
    /// zero. Missing/nonfinite rates or unrepresentable estimates skip adoption.
    ///
    /// `ADOPTED_ESTIMATE`, order_id=0 and trade_id=0 identify a scenario estimate,
    /// not an observed historical fill/fee. A later native reconciliation is not
    /// by itself proof that this imputation has been replaced correctly.
    pub fn apply_to_registry_with_rates(
        &self,
        registry: &OrderRegistry,
        taker_rate_for: impl Fn(&str) -> Option<f64>,
    ) -> usize {
        let mut adopted = 0;
        for pos in &self.open_positions {
            let Some(fee) = taker_rate_for(&pos.symbol).filter(|rate| rate.is_finite()) else {
                continue;
            };
            let qty = pos.position_amt.abs();
            let notional = qty * pos.entry_price;
            let imputed_commission = notional * fee;
            if !qty.is_finite()
                || qty <= 0.0
                || !pos.entry_price.is_finite()
                || pos.entry_price <= 0.0
                || !notional.is_finite()
                || notional <= 0.0
                || !imputed_commission.is_finite()
            {
                continue;
            }
            let side = if pos.is_long() { "BUY" } else { "SELL" };
            let client_id = format!("adopted_{}_{}", pos.symbol, pos.update_time);
            let ack = crate::order_types::OrderAck {
                client_order_id: client_id,
                symbol: pos.symbol.clone(),
                side: side.to_string(),
                order_type: "ADOPTED_ESTIMATE".to_string(),
                orig_qty: pos.position_amt.abs(),
                executed_qty: pos.position_amt.abs(),
                avg_price: pos.entry_price,
                price: pos.entry_price,
                cum_quote: notional,
                status: "FILLED".to_string(),
                order_id: 0,
                update_time: pos.update_time,
                fills: vec![crate::order_types::Fill {
                    price: pos.entry_price,
                    qty,
                    commission: imputed_commission,
                    commission_asset: "USDT".to_string(),
                    trade_id: 0,
                }],
                ..Default::default()
            };
            if registry.adopt_estimated_ack(&ack, imputed_commission, pos.update_time) {
                adopted += 1;
            }
        }
        adopted
    }

    /// Átomo 2.6 (Ola Ω217): purga de órdenes locales sospechosas (órdenes que quedaron
    /// registradas como activas pero cuya posición remota está plana en el exchange).
    pub fn purge_suspicious_active_orders(&self, registry: &OrderRegistry, now_ms: u64) -> usize {
        let mut purged = 0;
        let remote_map: std::collections::HashMap<&str, &PositionRiskEntry> = self
            .open_positions
            .iter()
            .map(|p| (p.symbol.as_str(), p))
            .collect();

        for o in registry.active_orders() {
            let is_remote_open = remote_map
                .get(o.symbol.as_str())
                .map(|p| p.is_open())
                .unwrap_or(false);
            if !is_remote_open {
                // Posición remota plana: la orden local activa es un fantasma.
                let ack = crate::order_types::OrderAck {
                    order_id: o.order_id,
                    symbol: o.symbol.clone(),
                    status: "CANCELED".to_string(),
                    client_order_id: o.client_order_id.clone(),
                    orig_qty: o.orig_qty,
                    executed_qty: o.executed_qty,
                    cum_quote: o.cum_quote,
                    avg_price: o.avg_price,
                    price: o.avg_price,
                    side: o.side.clone(),
                    order_type: o.order_type.clone(),
                    update_time: now_ms,
                    fills: Vec::new(),
                    ..Default::default()
                };
                registry.apply_ack(&ack, now_ms);
                purged += 1;
            }
        }
        purged
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReconciliationIssueKind {
    MissingRemoteEvidence,
    InvalidRemoteEvidence,
    MultipleRemoteLegs,
    MultipleLocalAllocations,
    DirectionMismatch,
    InvalidUniverse,
    UnmappedInstrument,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconciliationIssue {
    pub symbol: String,
    pub kind: ReconciliationIssueKind,
}

#[derive(Debug, Default)]
pub struct ArenaReconciliationReport {
    pub adjustments: usize,
    /// No adjustment was authorized for these instruments. This does NOT mean
    /// that remote risk is represented or that new exposure may be admitted.
    pub unresolved: Vec<ReconciliationIssue>,
    /// CAPITAL-UNICO V4H (INV-G): ranuras locales que esta pasada cerro porque el exchange ya
    /// estaba plano (cierre que el exchange aplico sin evento local que las cerrara antes).
    pub cierres_externos: usize,
    /// V4H (INV-G): monedas con fila remota y sin posicion abierta en el exchange.
    pub monedas_planas: Vec<usize>,
}

// Retain side identity while checking whether the legacy allocation
// mutation can represent this observation. Never sum a hedge into a flat.
fn remote_positions_by_side<'a>(
    rows: &[&'a PositionRiskEntry],
) -> Result<
    (
        std::collections::BTreeMap<Option<bool>, &'a PositionRiskEntry>,
        std::collections::HashSet<Option<bool>>,
    ),
    ReconciliationIssueKind,
> {
    use ReconciliationIssueKind::*;
    let mut sides = std::collections::HashSet::new();
    let mut active = std::collections::BTreeMap::new();
    let mut observed = std::collections::HashSet::new();
    for row in rows {
        let side = row.position_side.trim().to_ascii_uppercase();
        // Empty side remains a legacy one-way alias for internal DTOs. Presence
        // validation at the endpoint boundary is still required (FMT-179).
        let side = if side.is_empty() { "BOTH" } else { &side };
        if !matches!(side, "BOTH" | "LONG" | "SHORT")
            || !row.position_amt.is_finite()
            || (side == "LONG" && row.position_amt < 0.0)
            || (side == "SHORT" && row.position_amt > 0.0)
        {
            return Err(InvalidRemoteEvidence);
        }
        if !sides.insert(side.to_string()) {
            return Err(MultipleRemoteLegs);
        }
        let key = match side {
            "LONG" => Some(true),
            "SHORT" => Some(false),
            _ => None,
        };
        observed.insert(key);
        if row.position_amt != 0.0 {
            if margen_de_posicion(row.position_amt, row.entry_price, row.leverage).is_none() {
                return Err(InvalidRemoteEvidence);
            }
            if active.insert(key, *row).is_some() {
                return Err(MultipleRemoteLegs);
            }
        }
    }
    if sides.contains("BOTH") && sides.len() > 1 {
        return Err(InvalidRemoteEvidence);
    }
    Ok((active, observed))
}

/// Compatibility wrapper: emits unresolved evidence, returns adjustment count.
/// Containment only, not a complete per-leg ledger or global admission gate.
pub fn reconcile_arena(
    remote: &[PositionRiskEntry],
    arena: &quantum_arena::GlobalArena,
    now_ms: u64,
) -> usize {
    let report = reconcile_arena_checked(remote, arena, now_ms);
    for issue in &report.unresolved {
        eprintln!("[RECONCILIATION_UNRESOLVED] {} {:?}: estado local preservado; exposición remota no certificada", issue.symbol, issue.kind);
    }
    report.adjustments
}

/// Only unambiguous, representable observations may mutate the legacy arena.
/// An absent row is UNKNOWN, not FLAT. Multiple legs/allocations and reversals
/// require a coherent position/ledger transition, not an arbitrary projection.
pub fn reconcile_arena_checked(
    remote: &[PositionRiskEntry],
    arena: &quantum_arena::GlobalArena,
    now_ms: u64,
) -> ArenaReconciliationReport {
    use ReconciliationIssueKind::*;
    let mut report = ArenaReconciliationReport::default();
    let mut adjustments = 0;
    // One name snapshot per pass; this does not repair persistent arena IDs.
    let universe = quantum_arena::symbols::get_active_universe_ref();
    let names: std::collections::HashSet<_> = universe.iter().map(|s| s.to_uppercase()).collect();
    if universe.len() > arena.coins.len() || names.len() != universe.len() {
        report.unresolved.push(ReconciliationIssue {
            symbol: String::new(),
            kind: InvalidUniverse,
        });
        return report;
    }
    let mut remote_map: std::collections::BTreeMap<String, Vec<&PositionRiskEntry>> =
        std::collections::BTreeMap::new();
    for p in remote {
        remote_map
            .entry(p.symbol.to_uppercase())
            .or_default()
            .push(p);
    }
    for (symbol, rows) in &remote_map {
        if !names.contains(symbol) && rows.iter().any(|p| p.position_amt != 0.0) {
            report.unresolved.push(ReconciliationIssue {
                symbol: symbol.clone(),
                kind: UnmappedInstrument,
            });
        }
    }
    for (coin_idx, symbol) in universe.iter().enumerate() {
        let sym = symbol.to_uppercase();
        let Some(rows) = remote_map.get(&sym) else {
            // GLM-208 (A3 2026-11-06): positionRisk NO garantiza fila para
            // símbolos nunca operados por la cuenta. Un símbolo del universo
            // dinámico sin fila y SIN posición local abierta está plano en
            // ambos lados: la ausencia no certifica nada porque no hay
            // afirmación local que certificar. Exigir la fila igualmente
            // dejaba el OMS en Blocked eterno en cuentas limpias (corrida A3:
            // unresolved:1 con 0 posiciones y 0 órdenes, >100 ciclos, 0
            // órdenes enviadas). Con posición local ABIERTA la fila ausente
            // sigue siendo issue: exposición local sin evidencia remota
            // (fail-closed intacto; la reserva no confirmada la cubre además
            // OMS_UNCONFIRMED_LOCAL_RESERVATION en el snapshot conjunto).
            let hay_local_abierta = arena.coins[coin_idx]
                .positions
                .slots()
                .iter()
                .any(|p| p.is_open());
            if hay_local_abierta {
                report.unresolved.push(ReconciliationIssue {
                    symbol: sym,
                    kind: MissingRemoteEvidence,
                });
            }
            continue;
        };
        let (remote_positions, observed_sides) = match remote_positions_by_side(rows) {
            Ok(p) => p,
            Err(kind) => {
                report
                    .unresolved
                    .push(ReconciliationIssue { symbol: sym, kind });
                continue;
            }
        };
        if remote_positions.is_empty() {
            report.monedas_planas.push(coin_idx);
        }
        let one_way = observed_sides.contains(&None);
        let coin = &arena.coins[coin_idx];
        for remote_side in [Some(true), Some(false), None] {
            if one_way {
                if remote_side.is_some() {
                    continue;
                }
            } else {
                let Some(side) = remote_side else {
                    continue;
                };
                let required_by_local = coin.positions.slots().into_iter().any(|position| {
                    position.is_open()
                        && position.is_long.load(std::sync::atomic::Ordering::Relaxed) == side
                });
                if !observed_sides.contains(&remote_side) && !required_by_local {
                    continue;
                }
            }
            if !observed_sides.contains(&remote_side) {
                report.unresolved.push(ReconciliationIssue {
                    symbol: sym.clone(),
                    kind: MissingRemoteEvidence,
                });
                continue;
            }
            let remote_position = remote_positions.get(&remote_side).copied();
            let remote_net_qty = remote_position.map(|p| p.position_amt).unwrap_or(0.0);
            let remote_price = remote_position.map(|p| p.entry_price).unwrap_or(0.0);
            let remote_leverage = remote_position.map(|p| p.leverage).unwrap_or(0.0);
            // #595 — la posición del exchange trae su ÚLTIMA MODIFICACIÓN
            // (updateTime): es la cota inferior honesta de la edad de la
            // adopción. Pasar `now` fabricaba edad 0 para una posición con
            // horas de vida — el trailing, los gates de edad y la evidencia de
            // aprendizaje la trataban como recién nacida. 0 (desconocido) o
            // futuro (reloj del exchange adelantado) → cae a now.
            let remote_update_time = remote_position
                .map(|p| p.update_time)
                .filter(|t| *t > 0 && *t <= now_ms)
                .unwrap_or(now_ms);
            let local_open: Vec<_> = coin
                .positions
                .slots()
                .into_iter()
                .filter(|p| {
                    p.is_open()
                        && remote_side.is_none_or(|side| {
                            p.is_long.load(std::sync::atomic::Ordering::Relaxed) == side
                        })
                })
                .collect();
            if remote_side.is_none()
                && remote_net_qty != 0.0
                && local_open.iter().any(|p| {
                    p.is_long.load(std::sync::atomic::Ordering::Relaxed) != (remote_net_qty > 0.0)
                })
            {
                report.unresolved.push(ReconciliationIssue {
                    symbol: sym.clone(),
                    kind: DirectionMismatch,
                });
                continue;
            }
            let cont_open = !local_open.is_empty();

            let arena_net_qty: f64 = local_open
                .iter()
                .map(|p| {
                    let q = p.quantity.load(std::sync::atomic::Ordering::Relaxed);
                    if p.is_long.load(std::sync::atomic::Ordering::Relaxed) {
                        q
                    } else {
                        -q
                    }
                })
                .sum();

            if remote_net_qty == 0.0 {
                // Exchange está plano pero la Arena cree que tiene posiciones abiertas: phantom cleanup
                if cont_open {
                    for slot in local_open {
                        report.cierres_externos += 1;
                        let exit_price = remote_price;
                        let (was_long, entry_p, qty, m, entry_fee_paid) = slot.close_with_fee();
                        if m > 0.0 {
                            arena
                                .used_margin
                                .fetch_sub(m, std::sync::atomic::Ordering::Relaxed);
                        }

                        // With the current flat projection remote_price is zero, so this
                        // historical accounting branch does not prove an observed close fee.
                        if qty > 0.0 && exit_price > 0.0 && entry_p > 0.0 {
                            let gross_pnl = crate::trade_accounting::gross_pnl(
                                was_long, entry_p, exit_price, qty,
                            );
                            let live_taker = arena
                                .config
                                .live_taker_fee
                                .load(std::sync::atomic::Ordering::Relaxed)
                                .max(0.0004);
                            let close_fee = (qty * exit_price) * live_taker;
                            let net_realized_pnl = gross_pnl - close_fee;
                            let net_trade_pnl = net_realized_pnl - entry_fee_paid;

                            // D-447: coin.metrics es la fuente unificada para el espectro continuo.
                            // U-1: los espejos swing/scalp (triple contabilización) extirpados.
                            coin.metrics
                                .pnl_realized
                                .fetch_add(net_trade_pnl, std::sync::atomic::Ordering::Relaxed);
                            // CAPITAL-UNICO V4G (INV-A): con el dimensionable derivado
                            // el PnL llega con el saldo del exchange (esto corre bajo la
                            // puerta del libro: solo se lee la bandera, sin candado).
                            if !arena
                                .config
                                .dimensionable_derivado
                                .load(std::sync::atomic::Ordering::Acquire)
                            {
                                arena
                                    .unified_capital
                                    .fetch_add(net_realized_pnl, std::sync::atomic::Ordering::Relaxed);
                            }

                            let is_win = net_trade_pnl > 0.0;
                            let n = coin
                                .metrics
                                .trade_count
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                as f64
                                + 1.0;

                            let old_wr = coin
                                .metrics
                                .win_rate
                                .load(std::sync::atomic::Ordering::Relaxed);
                            let new_wr = old_wr + (((if is_win { 1.0 } else { 0.0 }) - old_wr) / n);
                            coin.metrics
                                .win_rate
                                .store(new_wr, std::sync::atomic::Ordering::Relaxed);

                            if is_win {
                                coin.metrics
                                    .gross_wins
                                    .fetch_add(net_trade_pnl, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                coin.metrics.gross_losses.fetch_add(
                                    net_trade_pnl.abs(),
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                            }
                        }
                    }
                    adjustments += 1;
                }

                // D-633 (DÉCIMA OLA): aquí se purgaban los slots `scalp` y `swing`
                // liberando margen sin contabilizar PnL. Ningún camino del sistema
                // abre ya esos slots (sólo el horizonte continuo opera), así que la
                // purga era inalcanzable y ocultaba que no existe contabilidad para
                // ellos. Se retira; si un slot volviera a abrirse, su cierre debe
                // pasar por la contabilidad de arriba, no por una liberación muda.
            } else {
                // Exchange tiene posición abierta
                if !cont_open {
                    // Posición huérfana en exchange: adoptar en Horizonte Continuo
                    let is_long = remote_net_qty > 0.0;
                    let abs_qty = remote_net_qty.abs();
                    let price = if remote_price > 0.0 {
                        remote_price
                    } else {
                        coin.current_price
                            .load(std::sync::atomic::Ordering::Relaxed)
                    };
                    let notional = abs_qty * price;
                    // S-06 / R5-H1: usar el LEVERAGE REAL de la posición reportada por el
                    // exchange. Si no es válido, recurrir al apalancamiento canónico micro (5.0x).
                    let lev = remote_leverage;
                    let lev = if lev.is_finite() && lev >= 1.0 {
                        lev
                    } else {
                        CANONICAL_MICRO_LEVERAGE
                    };
                    let margin = notional / lev;
                    // This is an estimate using the currently available symbol rate,
                    // not the historical fee of the original fill. Missing evidence
                    // cannot become a zero fee or a rate borrowed from another symbol.
                    let Some((_, taker_rate)) = arena.config.fee_rates_for(coin_idx) else {
                        report.unresolved.push(ReconciliationIssue {
                            symbol: sym.clone(),
                            kind: MissingRemoteEvidence,
                        });
                        continue;
                    };
                    let adopted_entry_fee = notional * taker_rate;
                    if !adopted_entry_fee.is_finite() {
                        report.unresolved.push(ReconciliationIssue {
                            symbol: sym.clone(),
                            kind: InvalidRemoteEvidence,
                        });
                        continue;
                    }
                    // FIX R7-0 (CRÍTICO): el fee iba en el slot TP de
                    // open_with_horizon — instalaba un TP en ~$0.04 y el fee
                    // jamás llegaba al modelo. open_with_fee es la firma correcta.
                    // D-729 (unión): además, si la entrada no es válida (precio o
                    // cantidad), la posición NO se abre y tampoco se reserva margen.
                    // #595: el reloj de la adopción es el del EXCHANGE (updateTime,
                    // cota inferior de la edad), no el arranque del proceso.
                    let Some(target_slot) = [2usize, 0, 1]
                        .into_iter()
                        .map(|index| coin.positions.get_slot(index))
                        .find(|p| !p.is_open())
                    else {
                        report.unresolved.push(ReconciliationIssue {
                            symbol: sym.clone(),
                            kind: MultipleLocalAllocations,
                        });
                        continue;
                    };
                    let adoptada = target_slot.open_with_fee(
                        is_long,
                        price,
                        abs_qty,
                        margin,
                        remote_update_time,
                        0.0,
                        0.0,
                        quantum_arena::position::PositionHorizon::Continuous,
                        0.0,
                        0.0,
                        adopted_entry_fee,
                    );
                    if !adoptada {
                        println!(
                        "🚨 [RECONCILIACIÓN] {}: posición remota con precio {} y cantidad {} no adoptable — se audita contra el exchange en vez de inventarla",
                        sym, price, abs_qty
                    );
                        continue;
                    }
                    // B3.14 (auditoría): la posición adoptada EXISTE en el
                    // exchange — sin este flag sus cierres NO contabilizan
                    // (sub-cuenta silenciosa en Kelly tras toda adopción del
                    // ciclo de 60s: remanentes de maker-chase parcial, fills
                    // tras rollback, posiciones abiertas fuera del motor).
                    target_slot
                        .exchange_confirmed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    arena
                        .used_margin
                        .fetch_add(margin, std::sync::atomic::Ordering::Relaxed);
                    adjustments += 1;
                } else if arena_net_qty != remote_net_qty
                    // Arranque sin palanca: al llegar la fila válida puede no variar la cantidad.
                    || local_open.iter().any(|p| {
                        p.exchange_confirmed.load(std::sync::atomic::Ordering::Relaxed)
                            && p.margin_used.load(std::sync::atomic::Ordering::Relaxed) == 0.0
                    })
                {
                    // positionRisk aggregates same-side entries without slot/generation identity.
                    // A delta over multiple local allocations has no safe per-slot owner.
                    if local_open.len() != 1 {
                        report.unresolved.push(ReconciliationIssue {
                            symbol: sym.clone(),
                            kind: MultipleLocalAllocations,
                        });
                        continue;
                    }
                    let target_slot = local_open[0];
                    let target_abs = remote_net_qty.abs();
                    target_slot
                        .exchange_confirmed
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    let price = target_slot
                        .entry_price
                        .load(std::sync::atomic::Ordering::Relaxed);
                    let safe_price = if price > 0.0 {
                        price
                    } else {
                        coin.current_price
                            .load(std::sync::atomic::Ordering::Relaxed)
                    };
                    let old_margin = target_slot
                        .margin_used
                        .load(std::sync::atomic::Ordering::Relaxed);
                    // F4-H1 / R5-H1: Sanitizar lev_deriva contra división por cero o NaN.
                    // Si remote_leverage no es válido (<= 0 o no finito), deducir del apalancamiento previo
                    // o usar CANONICAL_MICRO_LEVERAGE (5.0) como piso seguro micro.
                    let lev_deriva = if remote_leverage.is_finite() && remote_leverage >= 1.0 {
                        remote_leverage
                    } else {
                        let old_qty = target_slot
                            .quantity
                            .load(std::sync::atomic::Ordering::Relaxed)
                            .abs();
                        if old_margin > 0.0 && old_qty > 0.0 && safe_price > 0.0 {
                            let implied = (old_qty * safe_price) / old_margin;
                            if implied.is_finite() && implied >= 1.0 {
                                implied
                            } else {
                                CANONICAL_MICRO_LEVERAGE
                            }
                        } else {
                            CANONICAL_MICRO_LEVERAGE
                        }
                    };
                    let computed_margin = if old_margin == 0.0 {
                        // La fila nueva acredita precio y palanca juntos.
                        target_abs * remote_price / remote_leverage
                    } else if safe_price > 0.0 {
                        (target_abs * safe_price) / lev_deriva
                    } else {
                        old_margin
                    };
                    let new_margin = if computed_margin.is_finite() && computed_margin >= 0.0 {
                        computed_margin
                    } else {
                        old_margin
                    };
                    let margin_diff = new_margin - old_margin;

                    // La comisión de entrada es la de las unidades que siguen abiertas. Si no se baja con la
                    // cantidad, el próximo cierre paga otra vez la de los trozos que ya se cerraron.
                    let antes = target_slot
                        .quantity
                        .load(std::sync::atomic::Ordering::Relaxed)
                        .abs();
                    if antes > 0.0 {
                        let comision = target_slot
                            .entry_fee
                            .load(std::sync::atomic::Ordering::Relaxed);
                        target_slot.entry_fee.store(
                            comision * (target_abs / antes),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    target_slot
                        .quantity
                        .store(target_abs, std::sync::atomic::Ordering::Relaxed);
                    target_slot
                        .margin_used
                        .store(new_margin, std::sync::atomic::Ordering::Relaxed);
                    arena
                        .used_margin
                        .fetch_add(margin_diff, std::sync::atomic::Ordering::Relaxed);
                    adjustments += 1;
                }
            }
        }
    }

    report.adjustments = adjustments;
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    static UNIVERSE_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn universe_guard() -> std::sync::MutexGuard<'static, ()> {
        UNIVERSE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn entry(symbol: &str, amt: f64) -> PositionRiskEntry {
        PositionRiskEntry {
            symbol: symbol.into(),
            position_amt: amt,
            entry_price: 60000.0,
            update_time: 1700000000000,
            ..Default::default()
        }
    }

    #[test]
    fn arranque_margen_exige_precio_y_palanca_del_simbolo() {
        assert_eq!(margen_de_posicion(0.5, 100.0, 20.0), Some(2.5));
        for dato in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(margen_de_posicion(0.5, dato, 5.0), None);
            assert_eq!(margen_de_posicion(0.5, 100.0, dato), None);
        }
        assert_eq!(margen_de_posicion(0.5, 100.0, 1.5), None);
        assert_eq!(margen_de_posicion(2.0, f64::MAX, 10.0), None);
    }

    #[test]
    fn arranque_sin_palanca_adopta_y_completa_el_margen_una_sola_vez() {
        use std::sync::atomic::Ordering::Relaxed;
        let _universo = universe_guard();
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into()]);
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let mut fila = entry("BTCUSDT", -1e-9);
        let cantidad = fila.position_amt.abs();
        let margen = margen_de_posicion(cantidad, fila.entry_price, fila.leverage);
        let posiciones = &arena.coins[0].positions;
        assert!(margen.is_none());
        let indice = adoptar_en_ranura_libre(
            posiciones,
            fila.is_long(),
            fila.entry_price,
            cantidad,
            margen.unwrap_or_default(),
            1000,
        )
        .unwrap();
        let pos = posiciones.get_slot(indice);
        pos.exchange_confirmed.store(true, Relaxed);
        let conciliar =
            |f: &PositionRiskEntry| reconcile_arena_checked(std::slice::from_ref(f), &arena, 2000);
        assert!(!conciliar(&fila).unresolved.is_empty());
        assert!(pos.is_open() && !pos.is_long.load(Relaxed));
        assert_eq!(arena.used_margin.load(Relaxed), 0.0);
        fila.leverage = 10.0;
        assert_eq!(conciliar(&fila).adjustments, 1);
        assert_eq!(conciliar(&fila).adjustments, 0);
        assert_eq!(
            pos.margin_used.load(Relaxed),
            cantidad * fila.entry_price / 10.0
        );
        assert_eq!(
            arena.used_margin.load(Relaxed),
            pos.margin_used.load(Relaxed)
        );
    }

    #[test]
    fn f28_duplicate_remote_side_preserves_multiple_legs_error() {
        let row = PositionRiskEntry {
            position_side: "LONG".into(),
            leverage: 20.0,
            ..entry("BTCUSDT", 1.0)
        };
        let rows = [&row, &row];
        assert!(matches!(
            remote_positions_by_side(&rows),
            Err(ReconciliationIssueKind::MultipleRemoteLegs)
        ));
    }

    #[test]
    fn diff_detects_open_positions_and_suspicious_orders() {
        let registry = OrderRegistry::new();
        registry.register_intent("live1", "BTCUSDT", "BUY", "LONG", "LIMIT", 2.0, 1000);
        registry.register_intent("live2", "ETHUSDT", "BUY", "LONG", "LIMIT", 1.0, 1000);

        // BTCUSDT tiene posición abierta (0.5), ETHUSDT está FLAT (0.0)
        let remote = vec![entry("BTCUSDT", 0.5), entry("ETHUSDT", 0.0)];
        let report = reconcile(&remote, &registry);
        assert_eq!(
            report.open_positions.len(),
            1,
            "ETH flat no cuenta en open_positions"
        );
        assert_eq!(
            report.suspicious_active_orders.len(),
            1,
            "Solo la orden de ETH con posición plana es sospechosa"
        );
        assert!(report
            .suspicious_active_orders
            .iter()
            .any(|s| s.contains("ETHUSDT") && s.contains("plana")));
        assert!(report.summary.contains("BTCUSDT"));

        let adopted = report.apply_to_registry(&registry, 0.0005);
        assert_eq!(adopted, 1);

        // D-632: la posición adoptada lleva su comisión de entrada imputada.
        let adoptada = registry
            .get("adopted_BTCUSDT_1700000000000")
            .expect("la posición BTCUSDT debe quedar registrada");
        let esperada = 0.5 * 60000.0 * 0.0005;
        assert!(
            (adoptada.total_commission - esperada).abs() < 1e-9,
            "comisión imputada {} en lugar de {}",
            adoptada.total_commission,
            esperada
        );

        // Reconciliar de nuevo el mismo estado no duplica la comisión.
        report.apply_to_registry(&registry, 0.0005);
        let otra_vez = registry.get("adopted_BTCUSDT_1700000000000").unwrap();
        assert!((otra_vez.total_commission - esperada).abs() < 1e-9);
    }

    #[test]
    fn test_position_risk_json_parse() {
        let body = r#"[{"symbol":"BTCUSDT","positionAmt":"0.5","entryPrice":"60000.0","unRealizedProfit":"100.0","liquidationPrice":"50000.0","leverage":"20","positionSide":"LONG","updateTime":1700000000000}]"#;
        let entries: Vec<PositionRiskEntry> =
            serde_json::from_str(body).expect("parse positionRisk");
        assert_eq!(entries.len(), 1);
        assert!(entries[0].is_open() && entries[0].is_long());
        assert!((entries[0].leverage - 20.0).abs() < 1e-12);
    }

    #[test]
    fn test_position_risk_short_and_nan_defense() {
        let short_entry = PositionRiskEntry {
            symbol: "SOLUSDT".to_string(),
            position_amt: -5.0,
            entry_price: 150.0,
            unrealized_pnl: 10.0,
            liquidation_price: 250.0,
            precio_marca: 148.0,
            leverage: 10.0,
            position_side: "SHORT".to_string(),
            update_time: 1700000000000,
        };

        assert!(short_entry.is_open());
        assert!(!short_entry.is_long());

        let nan_entry = PositionRiskEntry {
            symbol: "NAN_COIN".to_string(),
            position_amt: f64::NAN,
            ..Default::default()
        };
        assert!(!nan_entry.is_open());
    }

    #[test]
    fn test_reconcile_arena_phantom_and_adoption() {
        use quantum_arena::symbol_registry::SymbolSpec;

        let _universe = universe_guard();
        let specs = vec![
            SymbolSpec {
                symbol: "BTCUSDT".into(),
                step_size: 0.001,
                tick_size: 0.1,
                min_qty: 0.001,
                min_notional: 5.0,
                max_leverage: 50,
                maker_fee: 0.0002,
                taker_fee: 0.0004,
                is_shadow: false,
            },
            SymbolSpec {
                symbol: "ETHUSDT".into(),
                step_size: 0.01,
                tick_size: 0.01,
                min_qty: 0.01,
                min_notional: 5.0,
                max_leverage: 50,
                maker_fee: 0.0002,
                taker_fee: 0.0004,
                is_shadow: false,
            },
        ];
        quantum_arena::symbol_registry::update_registry(specs);
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into(), "ETHUSDT".into()]);

        // D-703 (DÉCIMA OLA · auditoría integral): este test desbordaba la pila y
        // hacía abortar TODA la suite del crate (STATUS_STACK_OVERFLOW), de modo
        // que los demás tests no llegaban a ejecutarse. Es el patrón de D-684: el
        // arena materializa en línea los anillos de ticks de sus monedas y no cabe
        // en la pila por defecto de un hilo de test; producción y el forense ya lo
        // construyen en un hilo de 32 MiB. Aquí, lo mismo.
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);

        // Simulate phantom position on BTC (arena has it open, but Binance is flat)
        arena.coins[0].positions.slot_2.open_with_horizon(
            true,
            60000.0,
            0.01,
            12.0,
            1000,
            61000.0,
            59000.0,
            quantum_arena::position::PositionHorizon::Continuous,
        );
        arena
            .used_margin
            .store(12.0, std::sync::atomic::Ordering::Relaxed);

        // Remote has BTC flat (0.0), ETH open with 0.5 LONG
        let remote = vec![
            entry("BTCUSDT", 0.0),
            PositionRiskEntry {
                symbol: "ETHUSDT".into(),
                position_amt: 0.5,
                entry_price: 3000.0,
                leverage: 10.0,
                update_time: 2000,
                ..Default::default()
            },
        ];

        let adjs = reconcile_arena(&remote, &arena, 2000);
        assert!(
            adjs >= 2,
            "Must adjust phantom BTC position and adopt orphan ETH position"
        );

        // BTC phantom position must be closed and margin reclaimed
        assert!(!arena.coins[0].positions.slot_2.is_open());

        // ETH position must be adopted in Continuous position
        assert!(arena.coins[1].positions.slot_2.is_open());
        assert_eq!(
            arena.coins[1]
                .positions
                .slot_2
                .quantity
                .load(std::sync::atomic::Ordering::Relaxed),
            0.5
        );
        // B3.14 (auditoría): toda posición adoptada del exchange nace
        // confirmada — sus cierres contabilizan en Kelly.
        assert!(
            arena.coins[1]
                .positions
                .slot_2
                .exchange_confirmed
                .load(std::sync::atomic::Ordering::Relaxed),
            "la adopción de reconcile_arena debe marcar exchange_confirmed"
        );
        // Y el fantasma cerrado consume su confirmación (slot limpio).
        assert!(!arena.coins[0]
            .positions
            .slot_2
            .exchange_confirmed
            .load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn f4_h1_drift_reconciliation_zero_or_nan_leverage_immunity() {
        let _universe = universe_guard();
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into()]);
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        arena.coins[0]
            .current_price
            .store(60_000.0, std::sync::atomic::Ordering::Relaxed);
        arena.coins[0].positions.slot_2.open_with_horizon(
            true,
            60_000.0,
            0.001,
            6.0,
            1000,
            61_000.0,
            59_000.0,
            quantum_arena::position::PositionHorizon::Continuous,
        );
        arena
            .used_margin
            .store(6.0, std::sync::atomic::Ordering::Relaxed);

        // Remote reports quantity drift with leverage = 5.0
        let remote = vec![PositionRiskEntry {
            symbol: "BTCUSDT".into(),
            position_amt: 0.002, // drifted from 0.001
            entry_price: 60_000.0,
            leverage: 5.0,
            update_time: 2000,
            ..Default::default()
        }];

        let adjs = reconcile_arena(&remote, &arena, 2000);
        assert_eq!(adjs, 1);

        // Verify used_margin is strictly finite and matches (0.002 * 60000.0) / 5.0 = 24.0
        let used = arena.used_margin.load(std::sync::atomic::Ordering::Relaxed);
        assert!(used.is_finite(), "used_margin must be finite, got {}", used);
        assert_eq!(used, 24.0, "used_margin must be 24.0, got {}", used);

        let slot_margin = arena.coins[0]
            .positions
            .slot_2
            .margin_used
            .load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            slot_margin.is_finite(),
            "slot margin must be finite, got {}",
            slot_margin
        );
        assert_eq!(
            slot_margin, 24.0,
            "slot margin must be 24.0, got {}",
            slot_margin
        );
    }

    #[test]
    fn reconciliation_leverage_canonical_micro_leverage() {
        assert_eq!(CANONICAL_MICRO_LEVERAGE, 5.0);
        let _universe = universe_guard();
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into()]);
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        arena.coins[0]
            .current_price
            .store(50_000.0, std::sync::atomic::Ordering::Relaxed);

        // Remote reports position with canonical micro leverage 5.0
        let remote = vec![PositionRiskEntry {
            symbol: "BTCUSDT".into(),
            position_amt: 0.001,
            entry_price: 50_000.0,
            leverage: CANONICAL_MICRO_LEVERAGE,
            update_time: 2000,
            ..Default::default()
        }];

        let report = reconcile_arena_checked(&remote, &arena, 2000);
        assert!(report.adjustments >= 1);

        // Notional = 0.001 * 50_000 = 50.0.
        // Margin = 50.0 / 5.0 = 10.0.
        let slot_margin = arena.coins[0]
            .positions
            .slot_2
            .margin_used
            .load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            slot_margin, 10.0,
            "slot margin must be 10.0, got {}",
            slot_margin
        );
    }
}

#[cfg(test)]
mod pruebas_adl {
    use super::*;

    #[test]
    fn margen_adl_por_pierna_solo_subidas_a_tres_o_cuatro() {
        let mut cola = ColaAdl::default();
        let mut avisos = Vec::new();
        for (largo, corto) in [(2, 1), (3, 1), (3, 4), (4, 3), (3, 2), (4, 3)] {
            let texto = format!(
                r#"[
                {{"symbol":"X","positionSide":"LONG","positionAmt":"1","adl":{largo}}},
                {{"symbol":"X","positionSide":"SHORT","positionAmt":"-1","adl":{corto}}}
            ]"#
            );
            cola.leer(&texto, |p, q| avisos.push((p.is_long(), q)))
                .unwrap();
        }
        assert_eq!(
            avisos,
            [(true, 3), (false, 4), (true, 4), (true, 4), (false, 3)]
        );
    }

    #[test]
    fn margen_adl_ilegible_no_pierde_la_posicion_y_el_cierre_borra_la_base() {
        let mut cola = ColaAdl::default();
        for valor in ["2", "null", "9", "\"?\"", "3", "3"] {
            let texto = format!(
                r#"[{{"symbol":"X","positionSide":"BOTH","positionAmt":"1","adl":{valor}}}]"#
            );
            let filas = cola
                .leer(&texto, |_, _| panic!("alerta sin subida"))
                .unwrap();
            assert!(filas[0].is_open());
            if valor == "2" {
                cola.leer("[]", |_, _| unreachable!()).unwrap();
            }
        }
    }

    #[test]
    fn margen_v3_sin_cantidad_no_es_un_cierre_ni_borra_el_ultimo_cuantil() {
        let mut cola = ColaAdl::default();
        let fila = r#"[{"symbol":"X","positionSide":"LONG","positionAmt":"1","adl":2}]"#;
        cola.leer(fila, |_, _| unreachable!()).unwrap();
        let rota = r#"[{"symbol":"X","positionSide":"LONG","adl":4}]"#;
        assert!(cola.leer(rota, |_, _| unreachable!()).is_err());
        let mut avisos = Vec::new();
        cola.leer(&fila.replace(":2", ":4"), |_, q| avisos.push(q))
            .unwrap();
        assert_eq!(avisos, [4]);
    }
}
