//! TGCBOT02 + validez + bloques TGB con longitud LE (cabecera, lotes, lote vacío) + total u64.
use audit_engine::drift_auditor::PasoControl;
use bincode::Options;
use dark_alpha_engine::DarkAlphaEngine;
use god_engine_core::{
    entes_consejo as entes,
    estado_aprendido::EstadoAprendido,
    liquidation_feed::LiquidationState,
    ml_inference::{NanoForest, GLOBAL_FORESTS},
    puerta_libro::{Comparacion, Lectura},
    reality_physics::EngineMode,
    GodEngineCore, MultiEventEmissions,
};
use quantum_arena::{
    feed_health,
    mantenimiento::Tablas,
    position::{PositionHorizon, PositionSnapshot},
    state::{MargenCarteraPublicado, MAX_COINS},
    symbol_registry::{self, SymbolSpec},
    GlobalArena, SuperGenotype, TickEvent,
};
use risk_engine::RiesgoForense;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    sync::{
        atomic::Ordering::{Acquire, Relaxed},
        Arc,
    },
    thread,
};
use tick_tape::tgb::{empaquetar, restituir_tgb, Presupuesto};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const MAGIA: &[u8; 8] = b"TGCBOT02";
const BLOQUE: u64 = 128 << 20;
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct EventoControl {
    pub bot: PasoControl,
    pub mercado: TickEvent,
    pub generacion_simbolos: u64,
    pub edad_macro_ms: f64,
    pub latencia_ws_ms: u64,
    pub financiacion: f64,
    pub origen_financiacion_ms: u64,
    pub precio: f64,
    pub cantidad: f64,
    pub desequilibrio: f64,
    pub divergencia_micro: f64,
    #[serde(serialize_with = "escribir_rasgos", deserialize_with = "leer_rasgos")]
    pub rasgos: [f64; 54],
    pub operacion: bool,
    pub vela_cerrada: bool,
    pub profundidad: bool,
    pub turno_entrada: god_engine_core::TurnoEntrada,
    pub comprador_pasivo: bool,
    /// Si la meta espera en el libro: entonces no la cierra el motor, ni el que decide, ni el del control, ni el que repite.
    pub paciente: bool,
}
fn escribir_rasgos<S: serde::Serializer>(x: &[f64; 54], s: S) -> Result<S::Ok, S::Error> {
    x[..].serialize(s)
}
fn leer_rasgos<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[f64; 54], D::Error> {
    Vec::<f64>::deserialize(d)?
        .try_into()
        .map_err(|_| serde::de::Error::custom("faltan rasgos"))
}
impl EventoControl {
    pub fn preparar(&self, a: &GlobalArena, [maker, taker, piso, latencia]: [f64; 4]) {
        a.config.live_maker_fee.store(maker, Relaxed);
        a.config.live_taker_fee.store(taker, Relaxed);
        a.config.base_slippage_floor.store(piso, Relaxed);
        a.config.latency_penalty_ms.store(latencia, Relaxed);
        a.last_ws_latency_ms.store(self.latencia_ws_ms, Relaxed);
        let c = &a.coins[self.mercado.coin_id];
        c.funding_rate_next.store(self.financiacion, Relaxed);
        c.funding_rate_ts_ms.store(
            self.origen_financiacion_ms,
            std::sync::atomic::Ordering::Release,
        );
        a.registry.set("macro_staleness_ms", self.edad_macro_ms);
    }
    pub fn procesar(&self, m: &mut GodEngineCore) -> MultiEventEmissions {
        let t = self.mercado;
        m.objetivo_paciente = self.paciente;
        m.process_event_multi(
            t.coin_id,
            self.operacion,
            self.vela_cerrada,
            self.profundidad,
            self.precio,
            self.cantidad,
            t.bid_price,
            t.ask_price,
            t.bid_qty,
            t.ask_qty,
            self.desequilibrio,
            self.divergencia_micro,
            t.timestamp,
            self.turno_entrada,
            &self.rasgos,
            self.comprador_pasivo,
        )
    }
}
#[derive(Serialize, Deserialize)]
struct Cabecera {
    genoma: SuperGenotype,
    capital: f64,
    monedas: Vec<String>,
    specs: Vec<SymbolSpec>,
    velas: Vec<Vec<[f64; 5]>>,
    huella: String,
    aprendido: EstadoAprendido,
    del_host: bool,
    solo_voces: bool,
    riesgo: RiesgoForense,
}
impl Cabecera {
    fn nueva(
        m: &GodEngineCore,
        g: &SuperGenotype,
        capital: f64,
        monedas: &[String],
        velas: &[Vec<[f64; 5]>],
    ) -> Self {
        Self {
            genoma: g.clone(),
            capital,
            monedas: monedas
                .iter()
                .take(velas.len())
                .map(|s| s.to_ascii_uppercase())
                .collect(),
            specs: (0..velas.len())
                .filter_map(symbol_registry::try_spec)
                .collect(),
            velas: velas.to_vec(),
            huella: String::new(),
            aprendido: m.estado_aprendido(),
            del_host: false,
            solo_voces: m.tensor_orchestrator.solo_voces(),
            riesgo: RiesgoForense::del_motor(&m.risk_engine),
        }
    }
    fn montar(&mut self) -> R<GodEngineCore> {
        let n = self.monedas.len();
        if !(1..=MAX_COINS).contains(&n)
            || self.velas.len() != n
            || self.monedas.iter().any(String::is_empty)
            || self.huella.len() != 64
            || !self.huella.bytes().all(|b| b.is_ascii_hexdigit())
            || !self.capital.is_finite()
            || self.capital <= 0.0
        {
            return Err("cabecera inválida".into());
        }
        symbol_registry::update_registry(std::mem::take(&mut self.specs));
        quantum_arena::symbols::update_dynamic_universe(self.monedas.clone());
        let a = Arc::new(GlobalArena::from_genome(self.capital, &self.genoma));
        self.genoma.apply_to_arena(&a);
        let mut m = self.riesgo.construir(|| GodEngineCore::new(a));
        if self.del_host {
            m.exigir_confirmacion_en_cinta();
        }
        m.trazas_diagnosticas = false;
        m.swing_nn = None;
        m.reality.mode = EngineMode::HyperRealistic;
        m.restaurar_estado_aprendido(&self.aprendido);
        m.tensor_orchestrator.fijar_solo_voces(self.solo_voces);
        for (fe, serie) in m.feature_engines.iter_mut().zip(&self.velas) {
            for &[o, h, l, c, v] in serie {
                if c > 0.0 {
                    fe.process_kline(o, h, l, c, v);
                }
            }
        }
        Ok(m)
    }
}
// Un solo inventario, simétrico al leer y al reponer. Solo átomos que el host puede escribir.
macro_rules! atomos {
    ($nombre:ident, $tipo:ty, $($campo:ident: $t:ty),+) => {
        #[derive(Serialize, Deserialize)]
        struct $nombre { $($campo: $t),+ }
        impl $nombre {
            fn tomar(a: &$tipo) -> Self { Self { $($campo: a.$campo.load(Acquire)),+ } }
            fn aplicar(&self, a: &$tipo) { $(a.$campo.store(self.$campo, Relaxed);)+ }
        }
    }
}
atomos!(Cuenta, GlobalArena, used_margin:f64, capital_exchange:f64, pico_capital:f64,
    resultado_en_stops:f64, pico_en_stops:f64, pico_ilegible:bool, pico_pendiente:bool,
    ambito_del_plano:u64, capital_incompleto:bool, cartera_uso:bool, kill_switch_active:bool);
atomos!(Config, quantum_arena::QuantumConfig, base_capital:f64, dimensionable_derivado:bool,
    entry_publication_paused:bool, ml_threshold_long:f64, ml_threshold_short:f64);
atomos!(Mercado, quantum_arena::state::CoinArena, spot_bid:f64, spot_ask:f64, spot_ts_ms:u64,
    l2_bid_wall:f64, l2_ask_wall:f64, open_interest_norm:f64, sigma_prevista_ts_ms:u64);
atomos!(Metricas, quantum_arena::state::ScalpState, trade_count:usize, win_rate:f64, pnl_realized:f64,
    gross_wins:f64, gross_losses:f64);
const CLAVES: [&str; 8] = [
    "forest6_prob",
    "forest6_ts_ms",
    "internal_discrepancy",
    "sombra_friccion_real_menos_modelada_bp",
    "sombra_friccion_ee_bp",
    "sombra_friccion_mitad_a_bp",
    "sombra_friccion_mitad_b_bp",
    "sombra_friccion_n",
];
type Abierta = (usize, usize, PositionSnapshot, bool, u64, u64);
type Bosques = Arc<HashMap<String, Arc<NanoForest>>>;
#[derive(Serialize, Deserialize)]
struct Externo {
    cuenta: Cuenta,
    config: Config,
    mercado: Mercado,
    abiertas: Vec<Abierta>,
    metricas: Metricas,
    sigma: [f64; 3],
    consejo: [f64; 3],
    registro: [Option<f64>; 8],
    puerta: Option<(bool, Option<Lectura>)>,
    liquidacion: Option<LiquidationState>,
    veto: bool,
    parado: bool,
    reinicio: bool,
    margen: Option<MargenCarteraPublicado>,
    tramos: Option<Option<Arc<Tablas>>>,
    bosques: Option<Bosques>,
    red: Option<DarkAlphaEngine>,
    genoma: Option<(Box<SuperGenotype>, bool)>,
    riesgo: Option<RiesgoForense>,
}
impl Externo {
    fn tomar(m: &GodEngineCore, i: usize, s: &str) -> Self {
        let (a, c) = (&m.arena, &m.arena.coins[i]);
        let abiertas = a
            .coins
            .iter()
            .enumerate()
            .flat_map(|(j, moneda)| {
                moneda
                    .positions
                    .slots()
                    .into_iter()
                    .enumerate()
                    .filter_map(move |(k, p)| {
                        Some((
                            j,
                            k,
                            p.snapshot()?,
                            p.exchange_confirmed.load(Acquire),
                            p.marca_fill_entrada_ms.load(Acquire),
                            p.sesion_fill_entrada.load(Acquire),
                        ))
                    })
            })
            .collect();
        let reg = &a.registry;
        let mut config = Config::tomar(&a.config);
        if config.dimensionable_derivado {
            config.entry_publication_paused |= a.capital_incompleto.load(Acquire)
                || a.config
                    .entry_publication_gate
                    .try_lock()
                    .is_ok_and(|l| l.vetado() || l.saldo().is_none());
        }
        Self {
            cuenta: Cuenta::tomar(a),
            config,
            mercado: Mercado::tomar(c),
            sigma: std::array::from_fn(|j| c.sigma_prevista[j].load(Acquire)),
            abiertas,
            metricas: Metricas::tomar(&c.metrics),
            consejo: [
                entes::leer(reg, i, s, entes::BALLENA),
                entes::leer(reg, i, s, entes::SPOOF),
                reg.get_scoped_value_or(s, "taker_ratio", 1.0),
            ],
            registro: CLAVES.map(|k| reg.get_for_coin_strict(i, k)),
            puerta: m.puerta_libro.as_ref().map(Comparacion::entrada),
            liquidacion: m.liquidacion_para_cinta(i),
            veto: m.drift_entry_veto(),
            parado: feed_health::is_stalled(),
            margen: a.margen_para_cinta(),
            reinicio: false,
            tramos: None,
            bosques: None,
            red: None,
            genoma: None,
            riesgo: None,
        }
    }
    fn reponer(self, m: &mut GodEngineCore, e: &EventoControl, s: &str, al_dia: bool) -> R<()> {
        let i = e.mercado.coin_id;
        if self.reinicio {
            m.reset_engines();
        }
        // La foto es anterior a la llamada. El genoma recargado dentro de ella manda.
        self.config.aplicar(&m.arena.config);
        if let Some((g, sincronizar)) = self.genoma {
            g.apply_to_arena(&m.arena);
            if sincronizar {
                m.sync_navier_stokes_and_microstructure_params();
                m.sync_council_params_from_arena();
            }
        }
        if let Some(riesgo) = self.riesgo {
            riesgo.aplicar(&mut m.risk_engine);
        }
        if let Some(b) = self.bosques {
            NanoForest::replace_global_map(b);
        }
        if let Some(mut red) = self.red {
            red.validate()?;
            red.init_buffers();
            m.swing_nn = Some(red);
        }
        m.set_drift_entry_veto(self.veto);
        if self.parado {
            feed_health::stall()
        } else {
            feed_health::clear()
        }
        m.puerta_libro = self.puerta.map(|(activa, l)| Comparacion::nueva(activa, l));
        m.reponer_liquidacion(i, self.liquidacion);
        let (a, c) = (&m.arena, &m.arena.coins[i]);
        if let Some(tablas) = self.tramos {
            a.tramos_mantenimiento.store(tablas);
        }
        if self.cuenta.cartera_uso {
            a.publicar_margen_cartera(self.margen);
        }
        self.cuenta.aplicar(a);
        self.mercado.aplicar(c);
        a.unified_capital.store(e.bot.capital, Relaxed);
        a.config
            .observed_fees_required
            .store(e.bot.costes.is_none(), Relaxed);
        e.preparar(
            a,
            e.bot.costes.unwrap_or([
                0.0,
                0.0,
                a.config.base_slippage_floor.load(Relaxed),
                a.config.latency_penalty_ms.load(Relaxed),
            ]),
        );
        for (x, v) in c.sigma_prevista.iter().zip(self.sigma) {
            x.store(v, Relaxed);
        }
        let reg = &a.registry;
        for (k, v) in [
            (entes::BALLENA, self.consejo[0]),
            (entes::SPOOF, self.consejo[1]),
        ] {
            entes::publicar(reg, i, s, k, v);
        }
        reg.set_scoped(s, "taker_ratio", self.consejo[2]);
        for (k, v) in CLAVES.into_iter().zip(self.registro) {
            if let Some(x) = v {
                reg.set_for_coin(i, k, x);
            }
        }
        if !al_dia {
            return Ok(());
        } // Tras una diferencia, el forense conserva sus propias posiciones.
        self.metricas.aplicar(&c.metrics);
        for (j, moneda) in a.coins.iter().enumerate() {
            for (k, p) in moneda.positions.slots().into_iter().enumerate() {
                let Some((_, _, x, confirmada, marca, sesion)) =
                    self.abiertas.iter().find(|f| f.0 == j && f.1 == k)
                else {
                    if p.is_open() {
                        p.close();
                    }
                    continue;
                };
                if p.is_open() && p.generation.load(Acquire) != x.generation {
                    p.close();
                }
                if !p.is_open() {
                    if !p.open_with_tau_and_fee(
                        x.is_long,
                        x.entry_price,
                        x.quantity,
                        x.margin_used,
                        x.entry_time_ms,
                        x.tp_price,
                        x.sl_price,
                        PositionHorizon::Continuous,
                        x.ml_prediction,
                        x.confidence,
                        x.entry_fee,
                        x.entry_tau_ms,
                    ) {
                        return Err("adopción inválida".into());
                    }
                    p.generation.store(x.generation, Relaxed);
                }
                p.quantity.store(x.quantity, Relaxed);
                p.margin_used.store(x.margin_used, Relaxed);
                p.precio_contable.store(x.precio_contable, Relaxed);
                p.entry_fee.store(x.entry_fee, Relaxed);
                p.exchange_confirmed.store(*confirmada, Relaxed);
                p.marca_fill_entrada_ms.store(*marca, Relaxed);
                p.sesion_fill_entrada.store(*sesion, Relaxed);
            }
        }
        Ok(())
    }
}
type Orden = (bool, f64, f64, f64, f64);
#[derive(Serialize, Deserialize)]
struct Salida {
    entradas: Vec<(usize, Orden)>,
    cierre: Option<(bool, f64, f64, f64)>, // lado, precio efectivo, cantidad, neto
}
impl Salida {
    fn de(m: &GodEngineCore, i: usize, em: &MultiEventEmissions) -> Self {
        Self {
            entradas: em
                .entries
                .iter()
                .map(|x| (x.reservation.coin_id, x.order))
                .collect(),
            cierre: em
                .closed_order
                .map(|(l, n, q)| (l, m.precio_cierre_para_cinta(i).unwrap_or(f64::NAN), q, n)),
        }
    }
}
#[derive(Serialize, Deserialize)]
struct Registro {
    n: u64,
    previa: (usize, u64),
    e: EventoControl,
    externo: Externo,
    salida: Salida,
}
#[derive(Default)]
struct Captura {
    n: u64,
    previa: (usize, u64),
    simbolos: u64,
    epoca: u64,
    bosques: u64,
    riesgo: Option<RiesgoForense>,
    tramos: Option<Arc<Tablas>>,
    reinicio: bool,
}
impl Captura {
    fn nueva(m: &GodEngineCore) -> Self {
        Self {
            simbolos: symbol_registry::generacion(),
            epoca: m.arena.config.genome_epoch.load(Acquire),
            riesgo: Some(RiesgoForense::del_motor(&m.risk_engine)),
            ..Self::default()
        }
    }
    fn observar(
        &mut self,
        m: &mut GodEngineCore,
        i: usize,
        f: impl FnOnce(&mut GodEngineCore) -> Par,
    ) -> (MultiEventEmissions, EventoControl, Registro) {
        let mut x = Externo::tomar(m, i, &symbol_registry::try_symbol(i).unwrap_or_default());
        x.reinicio = std::mem::take(&mut self.reinicio);
        let gen = NanoForest::global_generation();
        if self.n == 0 || gen != self.bosques {
            x.bosques = Some(GLOBAL_FORESTS.load_full());
            self.bosques = gen;
        }
        let tablas = m.arena.tramos_mantenimiento.load_full();
        if tablas.as_ref().map(Arc::as_ptr) != self.tramos.as_ref().map(Arc::as_ptr) {
            self.tramos = tablas.clone();
            x.tramos = Some(tablas);
        }
        if self.n == 0 {
            x.red = m.swing_nn.clone();
        }
        let red = m.swing_nn.as_ref().map(|nn| nn.layer1.weights.as_ptr());
        let generacion = m.applied_generation.load(Acquire);
        let (em, e) = f(m);
        // La consulta de esta orden puede haber recargado la calibración.
        if self
            .riesgo
            .as_ref()
            .is_none_or(|r| !r.vigente(&m.risk_engine))
        {
            self.riesgo = Some(RiesgoForense::del_motor(&m.risk_engine));
            x.riesgo = self.riesgo.clone();
        }
        if red != m.swing_nn.as_ref().map(|nn| nn.layer1.weights.as_ptr()) {
            x.red = m.swing_nn.clone();
        }
        let epoca = m.arena.config.genome_epoch.load(Acquire);
        if epoca != self.epoca {
            x.genoma = Some((
                Box::new(SuperGenotype::current_from_arena(&m.arena)),
                generacion != m.applied_generation.load(Acquire),
            ));
            self.epoca = epoca;
        }
        self.n += 1;
        let previa = std::mem::replace(&mut self.previa, (i, e.mercado.timestamp));
        let salida = Salida::de(m, i, &em);
        (
            em,
            e,
            Registro {
                n: self.n,
                previa,
                e,
                externo: x,
                salida,
            },
        )
    }
}
fn bloque(x: &impl Serialize) -> R<Vec<u8>> {
    let datos = bincode::serialize(x)?;
    if datos.len() as u64 > BLOQUE {
        return Err("bloque demasiado grande".into());
    }
    let z = empaquetar(&datos)?;
    Ok([&(z.len() as u64).to_le_bytes()[..], &z].concat())
}
fn leer_bloque<T: DeserializeOwned>(r: &mut impl Read) -> R<T> {
    let n: u64 = bincode::deserialize_from(&mut *r)?;
    if n > BLOQUE + (1 << 20) {
        return Err("longitud excesiva".into());
    }
    let mut z = vec![0; n as usize];
    r.read_exact(&mut z)?;
    let b = restituir_tgb(&z, Presupuesto::hasta(BLOQUE))?;
    Ok(bincode::options()
        .with_fixint_encoding()
        .with_limit(BLOQUE)
        .reject_trailing_bytes()
        .deserialize(b.as_bytes())?)
}
fn escribir<W: Write + Seek>(
    w: &mut W,
    h: &Cabecera,
    filas: impl IntoIterator<Item = Option<Registro>>,
    mut limite: u64,
    sync: fn(&mut W) -> io::Result<()>,
) -> R<()> {
    let mut poner = |b: &[u8]| -> R<()> {
        limite = limite.checked_sub(b.len() as u64).ok_or("tope de cinta")?;
        Ok(w.write_all(b)?)
    };
    poner(MAGIA)?;
    poner(&[0])?;
    poner(&bloque(h)?)?;
    let mut lote = Vec::with_capacity(256);
    let mut n = 0u64;
    for fila in filas {
        if let Some(f) = fila {
            lote.push(f);
            n += 1;
            if lote.len() == 256 {
                poner(&bloque(&lote)?)?;
                lote.clear();
            }
            continue;
        }
        if !lote.is_empty() {
            poner(&bloque(&lote)?)?;
            lote.clear();
        }
        poner(&bloque(&lote)?)?;
        poner(&n.to_le_bytes())?;
        sync(w)?;
        w.seek(SeekFrom::Start(8))?;
        w.write_all(&[1])?;
        if let Err(e) = sync(w) {
            let _ = w.seek(SeekFrom::Start(8)).and_then(|_| w.write_all(&[0]));
            return Err(e.into());
        }
        return Ok(());
    }
    Err("cola saturada o captura interrumpida".into())
}
type Par = (MultiEventEmissions, EventoControl);
pub struct Grabador {
    tx: Option<crossbeam_channel::Sender<Option<Registro>>>,
    hilo: thread::JoinHandle<()>,
    captura: Captura,
}
impl Grabador {
    pub fn abrir(
        perfil: crate::arranque_entorno::Perfil,
        m: &GodEngineCore,
        g: &SuperGenotype,
        capital: f64,
        monedas: &[String],
        velas: &[Vec<[f64; 5]>],
        huella: fn() -> Option<String>,
    ) -> Option<Self> {
        let ruta = std::env::var_os("TG_CINTA_BOT").filter(|s| !s.is_empty())?;
        if !perfil.papel() {
            eprintln!("TG_CINTA_BOT sólo con un perfil de papel");
            return None;
        }
        let (tx, rx) = crossbeam_channel::bounded(2048);
        let captura = Captura::nueva(m);
        let mut h = Cabecera::nueva(m, g, capital, monedas, velas);
        h.del_host = true;
        let hilo = thread::Builder::new()
            .name("cinta-bot".into())
            .spawn(move || {
                let grabar = || -> R<()> {
                    let mut w = File::create_new(ruta)?;
                    let mb = std::env::var("TG_CINTA_BOT_MAX_MB")
                        .unwrap_or_else(|_| "4096".into())
                        .parse::<u64>()?;
                    h.huella = huella().ok_or("sin huella del ejecutable")?;
                    escribir(
                        &mut w,
                        &h,
                        rx,
                        mb.checked_mul(1 << 20).ok_or("tope inválido")?,
                        |f| f.sync_all(),
                    )
                };
                if let Err(e) = grabar() {
                    eprintln!("[CINTA] incompleta: {e}");
                }
            })
            .map_err(|e| eprintln!("[CINTA] incompleta: {e}"))
            .ok()?;
        Some(Self {
            tx: Some(tx),
            hilo,
            captura,
        })
    }
    pub fn reiniciar(&mut self) {
        self.captura.reinicio = true;
    }
    pub fn llamar(
        &mut self,
        m: &mut GodEngineCore,
        i: usize,
        f: impl FnOnce(&mut GodEngineCore) -> Par,
    ) -> Par {
        let Some(tx) = &self.tx else { return f(m) };
        let (em, e, r) = self.captura.observar(m, i, f);
        if e.generacion_simbolos != self.captura.simbolos
            || symbol_registry::generacion() != self.captura.simbolos
            || NanoForest::global_generation() != self.captura.bosques
            || self.captura.epoca & 1 != 0
            || self.captura.epoca != m.arena.config.genome_epoch.load(Acquire)
            || tx.try_send(Some(r)).is_err()
        {
            self.tx = None;
        }
        (em, e)
    }
    pub fn cerrar(self) {
        let Some(tx) = self.tx else { return };
        // Si el disco no da abasto, el apagado no se queda esperándolo: la cinta queda sin sellar.
        let plazo = std::time::Instant::now() + std::time::Duration::from_secs(60);
        if tx.send_deadline(None, plazo).is_ok() {
            while !self.hilo.is_finished() && std::time::Instant::now() < plazo {
                thread::sleep(std::time::Duration::from_millis(50));
            }
        }
    }
}
#[derive(Debug, Serialize)]
struct Diferencia {
    llamada: u64,
    moneda: String,
    hora_ms: u64,
}
#[derive(Debug, Default, Serialize)]
pub struct Informe {
    llamadas: u64,
    entradas_bot: usize,
    entradas_iguales: usize,
    cierres_bot: usize,
    cierres_iguales: usize,
    neto_bot: f64,
    neto_backtest: f64,
    primera: Option<Diferencia>,
    huella: String,
}
fn cerca(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-9 * x.abs().max(y.abs())
}
impl Informe {
    pub fn coincide(&self) -> bool {
        self.primera.is_none()
    }
    fn comparar(&mut self, moneda: &str, hora_ms: u64, a: &Salida, b: &Salida) {
        self.llamadas += 1;
        self.entradas_bot += a.entradas.len();
        // Hasta dos candidatos. Probar ambos emparejamientos sin reutilizar una orden.
        let iguales = |i: usize, j: usize| match (a.entradas.get(i), b.entradas.get(j)) {
            (Some((u, (l, p, q, meta, stop))), Some((v, (r, x, y, otra, otro)))) => {
                // Con la meta y el stop dimensiona el bot y pone la salida: si cambian, no ha decidido lo mismo.
                let mismo = |a: &f64, b: &f64| a.to_bits() == b.to_bits() || cerca(*a, *b);
                usize::from(
                    u == v
                        && l == r
                        && cerca(*p, *x)
                        && cerca(*q, *y)
                        && mismo(meta, otra)
                        && mismo(stop, otro),
                )
            }
            _ => 0,
        };
        let n = (iguales(0, 0) + iguales(1, 1)).max(iguales(0, 1) + iguales(1, 0));
        self.entradas_iguales += n;
        self.cierres_bot += usize::from(a.cierre.is_some());
        self.neto_bot += a.cierre.map_or(0.0, |x| x.3);
        self.neto_backtest += b.cierre.map_or(0.0, |x| x.3);
        let cierre = match (a.cierre, b.cierre) {
            (Some((l, p, q, z)), Some((r, x, y, w))) if l == r && cerca(p, x) && cerca(q, y) => {
                self.cierres_iguales += 1;
                z == w && z.is_finite()
            }
            (None, None) => true,
            _ => false,
        };
        if self.coincide() && (!cierre || n != a.entradas.len() || n != b.entradas.len()) {
            self.primera = Some(Diferencia {
                llamada: self.llamadas,
                moneda: moneda.to_owned(),
                hora_ms,
            });
        }
    }
}
pub fn repetir(mut r: impl Read) -> R<Informe> {
    let mut prefijo = [0; 9];
    r.read_exact(&mut prefijo)?;
    if &prefijo[..8] == b"TGCBOT01" {
        return Err("TGCBOT01 carece de voces y calibración para verificar la paridad".into());
    }
    if &prefijo[..8] != MAGIA {
        return Err("versión de cinta desconocida".into());
    }
    if prefijo[8] != 1 {
        return Err("cinta incompleta".into());
    }
    let mut h: Cabecera = leer_bloque(&mut r)?;
    let mut m = h.montar()?;
    let mut resumen = Informe {
        huella: h.huella,
        ..Informe::default()
    };
    loop {
        let lote: Vec<Registro> = leer_bloque(&mut r)?;
        if lote.is_empty() {
            break;
        }
        for f in lote {
            let esperado = resumen.llamadas + 1;
            if f.n != esperado {
                let s = h
                    .monedas
                    .get(f.previa.0)
                    .ok_or("índice de moneda inválido")?;
                return Err(format!(
                    "secuencia rota en llamada {esperado}, referencia {s} {} ms",
                    f.previa.1
                )
                .into());
            }
            let i = f.e.mercado.coin_id;
            let s = h.monedas.get(i).ok_or("moneda fuera de la cabecera")?;
            f.externo.reponer(&mut m, &f.e, s, resumen.coincide())?;
            let em = f.e.procesar(&mut m);
            resumen.comparar(s, f.e.mercado.timestamp, &f.salida, &Salida::de(&m, i, &em));
        }
    }
    let total: u64 = bincode::deserialize_from(&mut r)?;
    if total == 0 || total != resumen.llamadas || r.read(&mut [0])? != 0 {
        return Err("cinta vacía, incompleta o con sobrantes".into());
    }
    Ok(resumen)
}

#[cfg(test)]
mod tests {
    use super::*;
    use god_engine_core::ml_inference::NanoForestData;
    use god_engine_core::TurnoEntrada;
    use quantum_arena::symbol_registry::get_official_binance_spec;
    use std::{
        io::Cursor,
        sync::{Mutex, OnceLock},
    };

    // El registro de símbolos y el de modelos son globales. No compartir una
    // ejecución con otro caso que los esté cambiando.
    static EXCLUSIVO: Mutex<()> = Mutex::new(());
    const T0: u64 = 1_700_000_000_000;
    const N: u64 = 6_144;

    fn con_pila(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                let _g = EXCLUSIVO.lock().unwrap_or_else(|p| p.into_inner());
                let previo = quantum_arena::symbols::get_active_universe();
                let modelos = GLOBAL_FORESTS.load_full();
                let parado = feed_health::is_stalled();
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
                quantum_arena::symbols::update_dynamic_universe(previo);
                NanoForest::replace_global_map(modelos);
                if parado {
                    feed_health::stall()
                } else {
                    feed_health::clear()
                }
                if let Err(e) = r {
                    std::panic::resume_unwind(e)
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn codificar(h: &Cabecera, filas: Vec<Registro>) -> Vec<u8> {
        let mut disco = Cursor::new(Vec::new());
        let mensajes = filas.into_iter().map(Some).chain([None]);
        escribir(&mut disco, h, mensajes, 64 << 20, |_| Ok(())).unwrap();
        disco.into_inner()
    }

    // Testigo independiente del lector. Un árbol constante por símbolo permite
    // pasar la puerta de roster. El núcleo sigue decidiendo cuándo y cuánto.
    fn muestra() -> &'static [u8] {
        static DATOS: OnceLock<Vec<u8>> = OnceLock::new();
        DATOS.get_or_init(|| {
            let simbolos = vec!["ETHUSDT".to_string(), "BTCUSDT".to_string()];
            symbol_registry::update_registry(
                simbolos
                    .iter()
                    .map(|s| get_official_binance_spec(s))
                    .collect(),
            );
            quantum_arena::symbols::update_dynamic_universe(simbolos.clone());
            feed_health::clear();
            NanoForest::replace_global_map(Arc::default());
            for s in &simbolos {
                let arbol = NanoForestData {
                    children_left: vec![1, -1, -1],
                    children_right: vec![2, -1, -1],
                    feature: vec![0, -1, -1],
                    threshold: vec![0.0; 3],
                    value: vec![0.0, 4.0, 4.0],
                    tree_offsets: vec![0, 3],
                    init_score: 0.0,
                };
                NanoForest::store_global(
                    &format!("{s}_MOTOR"),
                    NanoForest::from_data(arbol).unwrap(),
                );
            }
            let gen = SuperGenotype::new_baseline(0.0002, 0.0005);
            let gen = SuperGenotype::from_vector(&gen.to_vector());
            let capital = 10_000.0;
            let arena = Arc::new(GlobalArena::from_genome(capital, &gen));
            gen.apply_to_arena(&arena);
            let mut bot = GodEngineCore::new_auxiliar(arena.clone());
            bot.reality.mode = EngineMode::HyperRealistic;
            let mut velas = vec![Vec::new(), Vec::new()];
            for (i, serie) in velas.iter_mut().enumerate() {
                arena.coins[i].metrics.trade_count.store(100, Relaxed);
                for j in 0..500 {
                    let p = 100.0 + 10.0 * i as f64 + (j % 6) as f64 * 0.03;
                    serie.push([p, p + 0.4, p - 0.4, p, 100.0]);
                    bot.feature_engines[i].process_kline(p, p + 0.4, p - 0.4, p, 100.0);
                }
            }
            let mut h = Cabecera::nueva(&bot, &gen, capital, &simbolos, &velas);
            h.huella = "0".repeat(64);
            let mut captura = Captura::nueva(&bot);
            let mut filas = Vec::new();
            let (mut entradas, mut cierres, mut neto) = (0, 0, 0.0_f64);
            for k in 0..N {
                let i = (k % 2) as usize;
                let j = k / 2;
                let t = T0 + 500 * k;
                let p = 100.0 + 10.0 * i as f64 + (j % 96) as f64 * 0.09;
                let libro = j % 4 == 0;
                let (b, a) = (p - 0.01, p + 0.01);
                let (bq, aq) = match j % 384 {
                    0..=191 => (180.0, 20.0),
                    192..=287 if !libro => (0.0, 0.0), // tramo solo con operaciones, sin libro válido
                    _ => (52.0, 48.0),
                };
                let tasa = if i == 0 { 0.0004 } else { 0.0005 };
                arena.config.live_maker_fee.store(0.0002, Relaxed);
                arena.config.live_taker_fee.store(tasa, Relaxed);
                arena.coins[i].funding_rate_next.store(0.0, Relaxed);
                arena.registry.set("macro_staleness_ms", 0.0);
                if libro {
                    arena.update_l2_depth(i, bq, aq);
                }
                let mut x = [0.0; 54];
                x[24] = 19.0;
                x[53] = j as f64;
                let (em, _, fila) = captura.observar(&mut bot, i, |m| {
                    let capital = arena.unified_capital.load(Relaxed);
                    let em = m.process_event_multi(
                        i,
                        !libro,
                        j % 60 == 59,
                        libro,
                        p,
                        2.0,
                        b,
                        a,
                        bq,
                        aq,
                        0.4,
                        0.001,
                        t,
                        k < 128,
                        &x,
                        false,
                    );
                    let ev = EventoControl {
                        bot: PasoControl {
                            evento: k + 1,
                            capital,
                            cierre_neto: em.closed_order.map(|c| c.1),
                            plana: arena.coins.iter().all(|c| !c.positions.is_any_open()),
                            completo: true,
                            costes: Some([
                                0.0002,
                                tasa,
                                arena.config.base_slippage_floor.load(Relaxed),
                                arena.config.latency_penalty_ms.load(Relaxed),
                            ]),
                        },
                        mercado: TickEvent {
                            coin_id: i,
                            timestamp: t,
                            bid_price: b,
                            ask_price: a,
                            bid_qty: bq,
                            ask_qty: aq,
                        },
                        generacion_simbolos: symbol_registry::generacion(),
                        edad_macro_ms: 0.0,
                        latencia_ws_ms: 0,
                        financiacion: 0.0,
                        origen_financiacion_ms: 0,
                        precio: p,
                        cantidad: 2.0,
                        desequilibrio: 0.4,
                        divergencia_micro: 0.001,
                        rasgos: x,
                        operacion: !libro,
                        profundidad: libro,
                        vela_cerrada: j % 60 == 59,
                        turno_entrada: (k < 128).into(),
                        comprador_pasivo: false,
                        paciente: false,
                    };
                    (em, ev)
                });
                entradas += em.entries.len();
                if let Some((_, pnl, _)) = em.closed_order {
                    cierres += 1;
                    neto += pnl;
                }
                filas.push(fila);
            }
            assert!(neto.is_finite());
            let bytes = codificar(&h, filas);
            let r = repetir(&bytes[..]).unwrap();
            assert_eq!((r.entradas_bot, r.cierres_bot), (entradas, cierres));
            assert_eq!(r.neto_bot.to_bits(), neto.to_bits());
            bytes
        })
    }

    #[test]
    fn la_cabecera_recupera_las_voces_y_la_calibracion_en_ambos_modos() {
        con_pila(|| {
            let mut h: Cabecera = leer_bloque(&mut &muestra()[9..]).unwrap();
            let mut m = h.montar().unwrap();
            for modo in [true, false] {
                m.tensor_orchestrator.fijar_solo_voces(modo);
                m.risk_engine.fijar_p_final_calibrado(!modo);
                let esperado =
                    bincode::serialize(&RiesgoForense::del_motor(&m.risk_engine)).unwrap();
                let mut grabada = Cabecera::nueva(&m, &h.genoma, h.capital, &h.monedas, &h.velas);
                grabada.huella = h.huella.clone();
                let bytes = bloque(&grabada).unwrap();
                let mut leida: Cabecera = leer_bloque(&mut bytes.as_slice()).unwrap();
                let repetido = leida.montar().unwrap();
                assert_eq!(repetido.tensor_orchestrator.solo_voces(), modo);
                let riesgo = RiesgoForense::del_motor(&repetido.risk_engine);
                assert_eq!(bincode::serialize(&riesgo).unwrap(), esperado);
            }
        });
    }

    #[test]
    fn una_cinta_antigua_no_certifica_con_los_ajustes_del_pc() {
        let error = repetir(&b"TGCBOT01\x01"[..]).err().unwrap();
        assert!(error.to_string().contains("TGCBOT01"));
    }

    #[test]
    fn la_recarga_prevalece_sobre_los_umbrales_previos() {
        con_pila(|| {
            let mut origen = &muestra()[9..];
            let mut h: Cabecera = leer_bloque(&mut origen).unwrap();
            let mut m = h.montar().unwrap();
            let e = leer_bloque::<Vec<Registro>>(&mut origen).unwrap()[0].e;
            let i = e.mercado.coin_id;
            m.risk_engine.fijar_p_final_calibrado(false);
            let mut captura = Captura::nueva(&m);
            for (antes, despues) in [(0.80, 0.60), (0.60, 0.80)] {
                m.arena.config.ml_threshold_long.store(antes, Relaxed);
                m.arena
                    .config
                    .ml_threshold_short
                    .store(1.0 - antes, Relaxed);
                h.genoma.ml_threshold_long = despues;
                h.genoma.ml_threshold_short = 1.0 - despues;
                let (_, _, fila) = captura.observar(&mut m, i, |m| {
                    h.genoma.apply_to_arena(&m.arena);
                    m.risk_engine.fijar_p_final_calibrado(despues == 0.60);
                    (MultiEventEmissions::default(), e)
                });
                let bytes = bincode::serialize(&fila).unwrap();
                let fila: Registro = bincode::deserialize(&bytes).unwrap();
                assert!(fila.externo.riesgo.is_some());
                let esperado = RiesgoForense::del_motor(&m.risk_engine);
                m.risk_engine.fijar_p_final_calibrado(despues != 0.60);
                m.arena.config.ml_threshold_long.store(antes, Relaxed);
                fila.externo
                    .reponer(&mut m, &e, &h.monedas[i], true)
                    .unwrap();
                let largo = m.arena.config.ml_threshold_long.load(Relaxed);
                assert_eq!(largo, despues);
                assert_eq!(
                    m.arena.config.ml_threshold_short.load(Relaxed),
                    1.0 - despues
                );
                // Con modelo de base 0,50, acuerdo nulo y Hurst 0,60.
                let ventaja = (largo - 0.50).clamp(0.02, 0.25);
                assert_eq!(0.70 - 0.50 >= ventaja, despues == 0.60);
                assert!(esperado.vigente(&m.risk_engine));
            }
        });
    }

    #[test]
    fn dos_monedas_dos_nucleos_sin_acierto_vacio() {
        con_pila(|| {
            let bytes = muestra();
            NanoForest::replace_global_map(Arc::default());
            let r = repetir(bytes).unwrap();
            assert_eq!(r.llamadas, N);
            assert!(r.entradas_bot > 0 && r.cierres_bot > 0);
            assert_eq!(r.entradas_iguales, r.entradas_bot);
            assert_eq!(r.cierres_iguales, r.cierres_bot);
            assert_eq!(r.neto_bot.to_bits(), r.neto_backtest.to_bits());
            assert!(r.primera.is_none(), "{r:?}");
        });
    }

    fn decodificar() -> (Cabecera, Vec<Registro>) {
        let mut flujo = &muestra()[9..];
        let h = leer_bloque(&mut flujo).unwrap();
        let mut filas = Vec::new();
        loop {
            let lote: Vec<Registro> = leer_bloque(&mut flujo).unwrap();
            if lote.is_empty() {
                break;
            }
            filas.extend(lote);
        }
        assert_eq!(filas.len(), N as usize);
        (h, filas)
    }

    #[test]
    fn un_trato_en_cola_repite_decisiones_y_ordenes_bit_a_bit() {
        // Si se aplaza también el último, desaparecen las órdenes de la cinta de referencia.
        con_pila(|| {
            let (mut h, filas) = decodificar();
            let mut motor = h.montar().unwrap();
            let (tx, rx) = crossbeam_channel::bounded(1);
            let estado = data_ingest::cola_ws::EstadoCola::new();
            let mut receptor = crate::parsers::Rafagas::nueva(rx, &estado);
            let mut aperturas = 0;
            let mut cierres = 0;
            for f in filas {
                let mut e = f.e;
                let i = e.mercado.coin_id;
                let s = &h.monedas[i];
                if e.operacion {
                    let t = e.mercado.timestamp;
                    let datos = format!(
                        r#"{{"e":"trade","E":{t},"T":{t},"s":"{s}","p":"{}","q":"{}","m":{}}}"#,
                        e.precio, e.cantidad, e.comprador_pasivo
                    );
                    tx.try_send(data_ingest::cola_ws::MensajeWs::recibido_ahora(
                        datos.into_bytes(),
                    ))
                    .unwrap();
                    let mut m = receptor.recv().unwrap();
                    let texto = std::str::from_utf8_mut(&mut m.datos).unwrap();
                    let (_, _, p, q, pasivo, simbolo, _) =
                        crate::parsers::parse_binance_trade_con_id(texto).unwrap();
                    let panico = e.turno_entrada == TurnoEntrada::PANICO;
                    let turno = receptor.turno(Some(simbolo), panico, m.recibido);
                    assert_eq!(turno, e.turno_entrada, "llamada {}", f.n);
                    e.turno_entrada = turno;
                    e.precio = p;
                    e.cantidad = q;
                    e.comprador_pasivo = pasivo;
                }
                f.externo.reponer(&mut motor, &e, s, true).unwrap();
                let em = e.procesar(&mut motor);
                aperturas += em.entries.len();
                cierres += usize::from(em.closed_order.is_some());
                assert_eq!(
                    bincode::serialize(&Salida::de(&motor, i, &em)).unwrap(),
                    bincode::serialize(&f.salida).unwrap(),
                    "llamada {} de {s}",
                    f.n
                );
            }
            assert!(aperturas > 0 && cierres > 0);
        });
    }

    /// El caso que debe fallar: con la meta esperando en el libro, al repetir la cierra el motor, y las cuentas no cuadran.
    #[test]
    fn cada_fila_dice_si_la_meta_espera_en_el_libro() {
        con_pila(|| {
            let (mut h, filas) = decodificar();
            let mut m = h.montar().unwrap();
            for paciente in [true, false] {
                let e = EventoControl {
                    paciente,
                    ..filas[0].e
                };
                let e: EventoControl =
                    bincode::deserialize(&bincode::serialize(&e).unwrap()).unwrap();
                m.objetivo_paciente = !paciente;
                e.procesar(&mut m);
                assert_eq!(m.objetivo_paciente, paciente);
            }
        });
    }

    #[test]
    fn una_entrada_de_la_muestra_no_se_reserva_en_un_trato_intermedio() {
        // Si en X-012 se ignora el bloqueo, vuelve a aparecer la orden de referencia.
        con_pila(|| {
            let (mut h, filas) = decodificar();
            let mut motor = h.montar().unwrap();
            for f in filas {
                let mut e = f.e;
                let i = e.mercado.coin_id;
                f.externo
                    .reponer(&mut motor, &e, &h.monedas[i], true)
                    .unwrap();
                if e.operacion && !f.salida.entradas.is_empty() {
                    assert_eq!(e.turno_entrada, TurnoEntrada::EVALUAR);
                    let antes = motor.diag_embudo.bloqueos;
                    e.turno_entrada = TurnoEntrada::INTERMEDIO;
                    let em = e.procesar(&mut motor);
                    assert!(em.entries.is_empty());
                    assert_eq!(motor.diag_embudo.bloqueos, antes);
                    return;
                }
                e.procesar(&mut motor);
            }
            panic!("la muestra debe contener una entrada decidida con un trato");
        });
    }

    #[test]
    fn la_cinta_lee_los_dos_valores_anteriores_y_distingue_el_intermedio() {
        for (anterior, turno) in [(false, TurnoEntrada::EVALUAR), (true, TurnoEntrada::PANICO)] {
            let bytes = bincode::serialize(&anterior).unwrap();
            assert_eq!(bincode::deserialize::<TurnoEntrada>(&bytes).unwrap(), turno);
            assert_eq!(bincode::serialize(&turno).unwrap(), bytes);
        }
        let bytes = bincode::serialize(&TurnoEntrada::INTERMEDIO).unwrap();
        assert_eq!(
            bincode::deserialize::<TurnoEntrada>(&bytes).unwrap(),
            TurnoEntrada::INTERMEDIO
        );
        assert!(bincode::deserialize::<TurnoEntrada>(&[3]).is_err());
    }

    #[test]
    fn con_secuencia_valida_localiza_precisamente_la_orden_que_cambia() {
        con_pila(|| {
            let (h, mut filas) = decodificar();
            let f = filas
                .iter_mut()
                .find(|f| !f.salida.entradas.is_empty())
                .expect("sin entradas");
            f.salida.entradas[0].1 .1 *= 1.01;
            let esperado = (
                f.n,
                h.monedas[f.e.mercado.coin_id].clone(),
                f.e.mercado.timestamp,
            );
            let bytes = codificar(&h, filas);
            let r = repetir(&bytes[..]).unwrap();
            assert!(!r.coincide());
            assert!(r.entradas_bot > r.entradas_iguales);
            let d = r.primera.unwrap();
            assert_eq!((d.llamada, d.moneda, d.hora_ms), esperado);
        });
    }

    // Se vuelve a sellar el bloque y se ajusta el pie. Ni zstd ni la longitud
    // del archivo descubren la omisión. La segunda llamada era BTC, aún en veto.
    #[test]
    fn quitar_una_llamada_anterior_a_la_primera_entrada_da_su_coordenada() {
        con_pila(|| {
            let (h, mut filas) = decodificar();
            assert!(filas
                .iter()
                .position(|f| !f.salida.entradas.is_empty())
                .is_some_and(|n| n > 1));
            filas.remove(1);
            let adulterada = codificar(&h, filas);
            let err = repetir(&adulterada[..]).unwrap_err().to_string();
            assert!(
                err.contains("llamada 2")
                    && err.contains("BTCUSDT")
                    && err.contains("1700000000500"),
                "{err}"
            );
        });
    }

    #[test]
    fn corta_incluso_si_solo_falta_el_ultimo_byte() {
        con_pila(|| {
            let b = muestra();
            assert!(repetir(&b[..b.len() - 1]).is_err());
            assert!(repetir(&b[..b.len() / 2]).is_err());
        });
    }

    #[test]
    fn rechaza_otra_version() {
        let mut b = b"TGCBOT99\x01".to_vec();
        b.extend_from_slice(&[0; 16]);
        assert!(repetir(&b[..]).unwrap_err().to_string().contains("versión"));
    }

    #[test]
    fn una_cinta_incompleta_no_certifica_ni_un_prefijo_valido() {
        con_pila(|| {
            let mut b = muestra().to_vec();
            b[8] = 0;
            assert!(repetir(&b[..])
                .unwrap_err()
                .to_string()
                .contains("incompleta"));
        });
    }

    #[test]
    fn sin_fin_de_cola_o_sin_espacio_no_sella() {
        con_pila(|| {
            let mut origen = &muestra()[9..];
            let h: Cabecera = leer_bloque(&mut origen).unwrap();
            for max in [32_u64, 64 << 20] {
                let mut destino = Cursor::new(Vec::new());
                let filas: Vec<Registro> = leer_bloque(&mut &origen[..]).unwrap();
                assert!(
                    escribir(&mut destino, &h, filas.into_iter().map(Some), max, |_| Ok(
                        ()
                    ))
                    .is_err()
                );
                assert!(destino.get_ref().len() as u64 <= max);
                assert_eq!(destino.get_ref()[8], 0);
            }
        });
    }

    #[test]
    fn cola_llena_no_impide_decidir_ni_envia_el_fin() {
        con_pila(|| {
            let mut origen = &muestra()[9..];
            let mut h: Cabecera = leer_bloque(&mut origen).unwrap();
            let mut m = h.montar().unwrap();
            let mut e = leer_bloque::<Vec<Registro>>(&mut origen).unwrap()[0].e;
            e.generacion_simbolos = symbol_registry::generacion();
            let (tx, rx) = crossbeam_channel::bounded(1);
            let mut g = Grabador {
                captura: Captura::nueva(&m),
                tx: Some(tx),
                hilo: thread::spawn(|| ()),
            };
            let mut veces = 0;
            for _ in 0..3 {
                let _ = g.llamar(&mut m, e.mercado.coin_id, |m| {
                    veces += 1;
                    (e.procesar(m), e)
                });
            }
            assert_eq!(veces, 3);
            assert!(g.tx.is_none());
            g.cerrar();
            assert_eq!(
                rx.try_iter()
                    .map(|fila| fila.unwrap().n)
                    .collect::<Vec<_>>(),
                vec![1]
            );
        });
    }

    #[test]
    fn tamano_de_referencia_sin_posiciones_ni_modelos_en_la_fila() {
        con_pila(|| {
            let mut origen = &muestra()[9..];
            let _: Cabecera = leer_bloque(&mut origen).unwrap();
            let mut f = leer_bloque::<Vec<Registro>>(&mut origen).unwrap().remove(0);
            f.externo.registro = [None; 8];
            f.externo.puerta = Some((false, None));
            f.externo.tramos = None;
            f.externo.bosques = None;
            f.externo.red = None;
            f.externo.genoma = None;
            assert!(f.externo.abiertas.is_empty() && f.salida.entradas.is_empty());
            assert_eq!(bincode::serialize(&f.e).unwrap().len(), 618);
            assert_eq!(bincode::serialize(&f).unwrap().len(), 903);
        });
    }

    #[test]
    fn un_fallo_de_sincronizacion_no_valida_el_archivo() {
        con_pila(|| {
            let mut origen = &muestra()[9..];
            let h: Cabecera = leer_bloque(&mut origen).unwrap();
            let fila = leer_bloque::<Vec<Registro>>(&mut origen)
                .unwrap()
                .into_iter()
                .next()
                .unwrap();
            let mut destino = Cursor::new(Vec::new());
            let error = escribir(&mut destino, &h, [Some(fila), None], 64 << 20, |w| {
                if w.get_ref()[8] == 1 {
                    Err(io::Error::other("disco"))
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
            assert_eq!(error.to_string(), "disco");
            assert_eq!(destino.get_ref()[8], 0);
        });
    }

    #[test]
    fn tolerancia_relativa_sin_piso_y_sin_reutilizar_una_orden() {
        let o = (0, (true, 1e-8, 0.125, 0.20, 0.05));
        let mut casi = o;
        casi.1 .1 *= 1.0 + 0.99e-9;
        let a = Salida {
            entradas: vec![o, o],
            cierre: Some((true, 1e-8, 0.125, -3.0)),
        };
        let mut b = Salida {
            entradas: vec![casi],
            cierre: a.cierre,
        };
        let mut r = Informe::default();
        r.comparar("ETHUSDT", T0, &a, &b);
        assert_eq!((r.entradas_iguales, r.cierres_iguales), (1, 1));
        b.entradas[0].1 .1 = 1e-8 * (1.0 + 1.01e-9);
        b.cierre = Some((true, 1.1e-8, 0.125, -3.0));
        r.comparar("BTCUSDT", T0 + 1, &a, &b);
        assert_eq!((r.entradas_iguales, r.cierres_iguales), (1, 1));
        let primera = r.primera.unwrap();
        assert_eq!(
            (primera.llamada, primera.moneda.as_str(), primera.hora_ms),
            (1, "ETHUSDT", T0)
        );
    }

    /// El caso que se colaba: mismo lado, precio y cantidad, con otro stop u otra meta.
    #[test]
    fn otro_stop_u_otra_meta_tambien_se_detectan() {
        let con = |meta: f64, stop: f64| Salida {
            entradas: vec![(1, (true, 10.0, 2.0, meta, stop))],
            cierre: None,
        };
        let distinta = |a: &Salida, b: &Salida| {
            let mut r = Informe::default();
            r.comparar("BTCUSDT", T0, a, b);
            r.primera.is_some()
        };
        let a = con(12.0, 9.0);
        assert!(distinta(&a, &con(12.0, 9.1)) && distinta(&a, &con(12.1, 9.0)));
        assert!(!distinta(&a, &con(12.0, 9.0)));
        // Dos a la vez, en otro orden: es lo mismo, salvo que cambie el stop de una
        let dos = |a: f64, b: f64| Salida {
            entradas: [a, b].map(|x| (1, (true, 10.0, 2.0, 12.0, x))).to_vec(),
            cierre: None,
        };
        assert!(!distinta(&dos(9.0, 9.1), &dos(9.1, 9.0)));
        assert!(distinta(&dos(9.0, 9.1), &dos(9.1, 9.2)));
        // Sin meta en los dos es lo mismo; sin meta en uno, no
        let sin = con(f64::INFINITY, 9.0);
        assert!(!distinta(&sin, &con(f64::INFINITY, 9.0)) && distinta(&sin, &a));
    }

    #[test]
    fn exceso_del_simulador_y_neto_distinto_tambien_se_detectan() {
        let a = Salida {
            entradas: vec![],
            cierre: Some((false, 10.0, 2.0, 1.0)),
        };
        for b in [
            Salida {
                entradas: vec![(1, (true, 10.0, 2.0, 12.0, 9.0))],
                cierre: a.cierre,
            },
            Salida {
                entradas: vec![],
                cierre: Some((false, 10.0, 2.0, -1.0)),
            },
            Salida {
                entradas: vec![],
                cierre: Some((true, 10.0, 2.0, 1.0)),
            },
        ] {
            let mut r = Informe::default();
            r.comparar("BTCUSDT", T0, &a, &b);
            assert!(r.primera.is_some());
        }
    }
}
