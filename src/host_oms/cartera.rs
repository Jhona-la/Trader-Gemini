//! CARTERA-4b: politica de arranque y plano patrimonial V5 del host.

use super::{OmsSession, PasoDelFreno, PicoDelInmune};
use execution_engine::{
    colateral_index::CatalogoColateral,
    puente_cuenta::{CapitalCartera, ObservacionCartera, PuenteCuenta},
};
use quantum_arena::GlobalArena;
use risk_engine::drawdown::{self, CargaPico, FlujosExternos, FxPorActivo, RutasPico, UnidadPico};
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
    sync::{atomic::Ordering, Arc, Mutex, Weak},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaseCartera {
    F1,
    F2,
}

impl FaseCartera {
    /// Fase efectiva y la linea que la anuncia. F2 manda sobre dinero: solo en Testnet hasta que
    /// exista el pre-vuelo de F3 (diseño de cartera, F.3). Lo que no se admite baja a F1.
    pub fn de_arranque(valor: Option<&OsStr>, testnet: bool) -> (Self, Option<&'static str>) {
        match valor.map(OsStr::to_str) {
            None | Some(Some("F1")) => (Self::F1, None),
            Some(Some("F2")) if testnet => (Self::F2, Some("[CARTERA] fase=F2")),
            Some(Some("F2")) => (
                Self::F1,
                Some("[CARTERA] fase=F1 motivo=CARTERA_FASE_F2_SOLO_TESTNET"),
            ),
            Some(_) => (
                Self::F1,
                Some("[CARTERA] fase=F1 motivo=CARTERA_FASE_INVALIDA"),
            ),
        }
    }

    pub fn rutas_pico(self, espacio: &str, ruta: impl Fn(&str) -> PathBuf) -> RutasPico {
        match self {
            Self::F1 => RutasPico::del_espacio(espacio, ruta),
            Self::F2 => RutasPico::del_espacio_con_unidad(espacio, UnidadPico::CarteraV5, ruta),
        }
    }

    pub fn archivo_diario(self, cuenta: u64) -> String {
        match self {
            Self::F1 => format!("perdida_diaria_{cuenta:016x}.txt"),
            Self::F2 => format!("perdida_diaria_{cuenta:016x}_cartera.txt"),
        }
    }
}

#[derive(Clone, Copy)]
pub struct DesgloseFreno {
    pub pnl_trading: f64,
    pub reval_colateral: f64,
    pub flujo_externo: f64,
}

pub struct PasoCartera {
    pub freno: PasoDelFreno,
    pub completa: bool,
    pub pico_acreditado: bool,
    pub respaldo_rest: bool,
    pub pico_creado: bool,
    pub desglose: Option<DesgloseFreno>,
}

pub struct FrenoCartera {
    puente: Weak<PuenteCuenta>,
    catalogo: Arc<Mutex<CatalogoColateral>>,
}

impl FrenoCartera {
    pub fn nuevo(puente: &Arc<PuenteCuenta>, catalogo: Arc<Mutex<CatalogoColateral>>) -> Self {
        puente.vincular_catalogo_cartera_v5(&catalogo);
        puente.activar_cartera_v5();
        Self {
            puente: Arc::downgrade(puente),
            catalogo,
        }
    }

    pub fn incompleta(&self) -> bool {
        let Some(puente) = self.puente.upgrade() else {
            return true;
        };
        let Ok(catalogo) = self.catalogo.try_lock() else {
            return true;
        };
        puente
            .observacion_cartera_para_telemetria(&catalogo)
            .and_then(|(o, _)| o)
            .is_none_or(|o| !o.completa)
    }

    pub fn fundir_catalogo_rest(&self, recibido: &CatalogoColateral) {
        if let Ok(mut catalogo) = self.catalogo.lock() {
            for fila in recibido.filas() {
                catalogo.insertar(fila.clone());
            }
        }
    }

    pub fn aplicar_indice_de_mercado(&self, bytes: &[u8], recibido: Instant) {
        if let Some(puente) = self.puente.upgrade() {
            puente.observar_indice_cartera_stream(&self.catalogo, bytes, recibido);
        } else {
            CatalogoColateral::aplicar_frame_ws(&self.catalogo, bytes, recibido);
        }
    }

    /// La frontera de entrada comprueba la cartera y los frenos con evidencia actual.
    /// Debe ejecutarse antes de tomar el candado de sesion del OMS.
    pub(super) fn equity_para_entrada(&self, arena: &GlobalArena) -> Result<f64, String> {
        self.con_equity_para_entrada(arena, Ok)
    }

    pub(super) fn con_equity_para_entrada<R>(
        &self,
        arena: &GlobalArena,
        f: impl FnOnce(f64) -> Result<R, String>,
    ) -> Result<R, String> {
        let puente = self
            .puente
            .upgrade()
            .ok_or("CARTERA_INCOMPLETA: puente retirado")?;
        let catalogo = self
            .catalogo
            .try_lock()
            .map_err(|_| "CARTERA_INCOMPLETA: catalogo no disponible")?;
        puente.con_cartera_del_freno(&catalogo, |obs, maximo, _| {
            let equity = obs
                .filter(|o| o.completa)
                .and_then(|o| o.equity)
                .filter(|e| e.is_finite())
                .ok_or("CARTERA_INCOMPLETA")?;
            let guardado = arena.pico_capital.load(Ordering::Acquire);
            let pico = maximo.map_or(guardado, |maximo| guardado.max(maximo));
            if arena.pico_pendiente.load(Ordering::Acquire)
                || arena.pico_ilegible.load(Ordering::Acquire)
                || !pico.is_finite()
                || pico <= 0.0
                || equity <= 0.0
                || drawdown::freno_duro(arena, pico, equity).echado()
            {
                return Err("CARTERA_FRENO_PATRIMONIAL".into());
            }
            f(equity)
        })
    }

    /// Reutiliza las consultas de cuenta e indice. Las dos esperas quedan
    /// fuera del puente y del catalogo compartido.
    pub async fn refrescar_uso_cartera(
        &self,
        oms: &OmsSession,
        plazo: std::time::Duration,
    ) -> Result<Option<f64>, String> {
        let puente = self.puente.upgrade().ok_or("CARTERA_PUENTE_RETIRADO")?;
        let token = oms.snapshot_token();
        let executor = token.executor();
        let ticket = puente.ticket_uso_cartera(|| executor.get_synced_timestamp());
        use execution_engine::executor::ErrorCuentaUso;
        let cuenta = match tokio::time::timeout(plazo, executor.fetch_account_uso_cartera()).await {
            Ok(Ok(cuenta)) => cuenta,
            Ok(Err(ErrorCuentaUso::Cuerpo(motivo))) => {
                puente.rechazar_respuesta_uso_cartera(&ticket, token.generation());
                return Err(motivo);
            }
            Ok(Err(ErrorCuentaUso::SinCuerpo(motivo))) => return Err(motivo),
            Err(_) => return Err("CARTERA_REST_CUENTA_SIN_RESPUESTA".into()),
        };
        let recepcion_ms = executor.get_synced_timestamp();
        // A-CONF-8: un cuerpo que cuadra es una sola instantánea, y su corte es la hora
        // de la petición. Si no cuadra, sólo sirve de respaldo defensivo.
        let corte = cuenta.disponible_cuadra().then(|| ticket.solicitud_ms());
        let respuesta = puente.registrar_respuesta_uso_cartera(
            ticket,
            token.generation(),
            &cuenta,
            recepcion_ms,
            corte,
        );
        // El catálogo sirve también a la valoración defensiva con margen vetado.
        if let Ok(Ok(filas)) = tokio::time::timeout(plazo, executor.obtener_asset_index()).await {
            let mut catalogo = self.catalogo.lock().unwrap_or_else(|p| p.into_inner());
            for fila in filas {
                catalogo.insertar(fila);
            }
        }
        puente.aceptar_uso_cartera(respuesta?)?;
        Ok(cuenta.cuenta.total_margin_balance)
    }

    /// Libro, margen operativo y espejo pertenecen a la misma publicacion F2.
    pub fn publicar_uso_cartera(
        &self,
        oms: &OmsSession,
        arena: &GlobalArena,
        espejo: &std::sync::atomic::AtomicU64,
    ) -> bool {
        use quantum_arena::state::MargenCarteraPublicado;

        let Some(puente) = self.puente.upgrade() else {
            arena.publicar_margen_cartera(None);
            return false;
        };
        let catalogo = self.catalogo.lock().unwrap_or_else(|p| p.into_inner());
        let (publicado, pedir_evidencia) =
            puente.con_capital_cartera(&catalogo, |era, sesion, valor| {
                arena.publicar_margen_cartera(None);
                let Some(capital) = valor else {
                    return (false, None);
                };
                let token = oms.snapshot_token();
                if token.generation() != sesion {
                    return (false, None);
                }
                let mut pedir = None;
                let mut suelto = false;
                let _ = oms.publish_current_balance(&token, capital.saldo_bruto, |saldo| {
                    let mut libro = arena
                        .config
                        .entry_publication_gate
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    if libro.espera_evidencia() {
                        libro.veto_del_puente();
                        pedir = Some(era);
                        return;
                    }
                    libro.cartera_aceptada(arena, era, sesion, saldo, capital.marca_saldo);
                    let operable = libro.dimensionable().unwrap_or(0.0);
                    arena.config.base_capital.store(operable, Ordering::Relaxed);
                    espejo.store(operable.to_bits(), Ordering::Relaxed);
                    if operable > 0.0 && !libro.vetado() && capital.corte_margen_ms > 0 {
                        if let Some(disponible) = capital.disponible.filter(|v| v.is_finite()) {
                            arena.publicar_margen_cartera(Some(MargenCarteraPublicado {
                                disponible,
                                corte_ms: capital.corte_margen_ms,
                                sesion: capital.sesion,
                            }));
                            suelto = true;
                        }
                    }
                });
                (suelto, pedir)
            });
        drop(catalogo);
        if let Some(era) = pedir_evidencia {
            let _ = puente.evidencia_perdida(era);
        }
        publicado
    }

    /// Conserva el orden catalogo -> puente -> OMS -> libro hasta el compromiso.
    pub(super) fn con_uso_para_entrada<R>(
        &self,
        arena: &GlobalArena,
        efectuar: impl FnOnce(CapitalCartera) -> Result<R, String>,
    ) -> Result<R, String> {
        let puente = self.puente.upgrade().ok_or("CARTERA_INCOMPLETA")?;
        let catalogo = self.catalogo.try_lock().map_err(|_| "CARTERA_INCOMPLETA")?;
        puente.con_capital_cartera(&catalogo, |_, _, valor| {
            let capital = valor
                .filter(|c| c.saldo_bruto > 0.0)
                .ok_or("CARTERA_INCOMPLETA")?;
            let pico = arena.pico_capital.load(Ordering::Acquire);
            if arena.pico_pendiente.load(Ordering::Acquire)
                || arena.pico_ilegible.load(Ordering::Acquire)
                || !pico.is_finite()
                || pico <= 0.0
                || capital.equity <= 0.0
                || drawdown::freno_duro(arena, pico, capital.equity).echado()
            {
                return Err("CARTERA_FRENO_PATRIMONIAL".into());
            }
            efectuar(capital)
        })
    }

    /// Reutiliza el FX bid/ask del catalogo para el flujo si ambas muestras
    /// ya existian en su instante y corresponden a su ventana de frescura.
    pub fn fx_del_flujo(&self, activo: &str, importe: f64, marca_ms: u64) -> FxPorActivo {
        let mut fx = FxPorActivo::new();
        let activo = activo.to_ascii_uppercase();
        if activo == "USDT" || !importe.is_finite() || importe == 0.0 {
            return fx;
        }
        let catalogo = self.catalogo.lock().unwrap_or_else(|p| p.into_inner());
        let max_edad = CatalogoColateral::ventana_frescura_rest().as_millis();
        let cubre = |simbolo: &str| {
            catalogo.fila_activo(simbolo).is_some_and(|fila| {
                marca_ms
                    .checked_sub(fila.marca_exchange_ms)
                    .is_some_and(|edad| u128::from(edad) <= max_edad)
            })
        };
        if !cubre(&activo) || !cubre("USDT") {
            return fx;
        }
        let signo = self
            .puente
            .upgrade()
            .and_then(|p| p.signo_para_flujo(&activo, marca_ms));
        let Some(signo) = signo else {
            return fx;
        };
        if let Some(factor) = catalogo.valor_usdt(&activo, signo).map(|v| v / signo) {
            fx.insert(activo, factor);
        }
        fx
    }

    pub fn paso(
        &self,
        puente: &PuenteCuenta,
        arena: &GlobalArena,
        buzon: &Mutex<Option<RutasPico>>,
        flujos: &Mutex<FlujosExternos>,
        estado: &mut PicoDelInmune,
        aplicar_arranque: impl FnOnce(&GlobalArena, &RutasPico, bool) -> (bool, bool),
    ) -> PasoCartera {
        let datos = {
            let catalogo = self.catalogo.lock().unwrap_or_else(|p| p.into_inner());
            puente.con_cartera_del_freno(&catalogo, |obs, maximo, margen_rest| {
                let plano = drawdown::EscrituraDelPlano::abrir(arena);
                adoptar_rutas_v5(arena, buzon, flujos, estado, aplicar_arranque);
                medir_cartera(arena, estado, &plano, obs, maximo, margen_rest)
            })
        };
        persistir_paso(estado, datos)
    }

    /// El cierre ya recibio el productor. Si un escritor retiene la foto,
    /// el recibo acredita el fallo local sin esperar ni modificar el pico.
    pub fn paso_final(
        &self,
        puente: &PuenteCuenta,
        arena: &GlobalArena,
        buzon: &Mutex<Option<RutasPico>>,
        flujos: &Mutex<FlujosExternos>,
        estado: &mut PicoDelInmune,
    ) -> Result<PasoCartera, &'static str> {
        let datos = {
            let catalogo = self
                .catalogo
                .try_lock()
                .map_err(|_| "CARTERA_CIERRE_CATALOGO_OCUPADO")?;
            puente
                .intentar_con_cartera_del_freno(&catalogo, |obs, maximo, margen_rest| {
                    let plano = drawdown::EscrituraDelPlano::intentar_abrir(arena)
                        .ok_or("CARTERA_CIERRE_PLANO_OCUPADO")?;
                    let mut pendientes = buzon
                        .try_lock()
                        .map_err(|_| "CARTERA_CIERRE_BUZON_OCUPADO")?;
                    if pendientes.is_some() {
                        let mut registros = flujos
                            .try_lock()
                            .map_err(|_| "CARTERA_CIERRE_FLUJOS_OCUPADOS")?;
                        if let Some(rutas) = pendientes.take() {
                            restaurar_rutas_v5(
                                arena,
                                rutas,
                                &mut registros,
                                estado,
                                |arena, rutas, _| {
                                    let (carga, _, marca) = aplicar_pico_cartera(arena, rutas);
                                    (matches!(carga, CargaPico::Ilegible(_)), marca)
                                },
                            );
                        }
                    }
                    Ok::<_, &'static str>(medir_cartera(
                        arena,
                        estado,
                        &plano,
                        obs,
                        maximo,
                        margen_rest,
                    ))
                })
                .ok_or("CARTERA_CIERRE_PUENTE_NO_DISPONIBLE")??
        };
        Ok(persistir_paso(estado, datos))
    }

    /// Reintenta solo la toma de la foto y con el remanente del retiro KILL2.
    pub fn paso_final_con_plazo(
        &self,
        puente: &PuenteCuenta,
        arena: &GlobalArena,
        buzon: &Mutex<Option<RutasPico>>,
        flujos: &Mutex<FlujosExternos>,
        estado: &mut PicoDelInmune,
        plazo: Duration,
    ) -> Result<PasoCartera, &'static str> {
        // Sondeo local de candados propuesto por la revision N1 (I3).
        const SONDEO_CIERRE: Duration = Duration::from_millis(5);
        let inicio = Instant::now();
        loop {
            match self.paso_final(puente, arena, buzon, flujos, estado) {
                Ok(paso) => return Ok(paso),
                Err(error) => {
                    let restante = plazo.saturating_sub(inicio.elapsed());
                    if restante.is_zero() {
                        return Err(error);
                    }
                    std::thread::sleep(SONDEO_CIERRE.min(restante));
                    if inicio.elapsed() >= plazo {
                        return Err(error);
                    }
                }
            }
        }
    }
}

type MedidaCartera = (PasoDelFreno, bool, bool, bool, Option<DesgloseFreno>);

fn medir_cartera(
    arena: &GlobalArena,
    estado: &PicoDelInmune,
    plano: &drawdown::EscrituraDelPlano<'_>,
    obs: Option<ObservacionCartera>,
    maximo: Option<f64>,
    margen_rest: Option<f64>,
) -> MedidaCartera {
    let completa = obs.as_ref().is_some_and(|o| o.completa);
    let (equity, respaldo_rest) = equity_defensiva(obs.as_ref(), margen_rest);
    let cap = if arena.pico_pendiente.load(Ordering::Acquire) {
        f64::NAN
    } else {
        equity.unwrap_or(f64::NAN)
    };
    arena.capital_exchange.store(cap, Ordering::Release);
    let maximo = maximo.filter(|pico| {
        pico.is_finite()
            && *pico >= 0.0
            && !estado.pico_ilegible
            && !arena.pico_pendiente.load(Ordering::Acquire)
    });
    let pico = match maximo {
        Some(maximo) => drawdown::registrar_pico(&arena.pico_capital, maximo),
        None => arena.pico_capital.load(Ordering::Acquire),
    };
    // Una foto parcial conserva el maximo completo de la era. No acredita
    // un valor mayor que el del puente o el que ya estaba respaldado en disco.
    let pico_acreditado =
        maximo.is_some_and(|maximo| pico <= maximo || pico <= estado.pico_guardado);
    let revision = plano.revision_al_cerrar();
    let freno = PasoDelFreno {
        cap,
        pico,
        ruta_del_pico: estado.ruta_pico.clone(),
        ambito: drawdown::ambito_del_plano(arena),
        revision,
        error_de_marca: None,
    };
    let desglose = obs.map(|o| DesgloseFreno {
        pnl_trading: o.pnl_trading_acum,
        reval_colateral: o.reval_colateral_acum,
        flujo_externo: o.flujo_externo_acum,
    });
    (freno, completa, pico_acreditado, respaldo_rest, desglose)
}

fn persistir_paso(
    estado: &mut PicoDelInmune,
    (mut freno, completa, pico_acreditado, respaldo_rest, desglose): MedidaCartera,
) -> PasoCartera {
    let mut pico_creado = false;
    if pico_acreditado && freno.pico.is_finite() && freno.pico > 0.0 {
        pico_creado = estado.pico_guardado <= 0.0 || estado.marca_pendiente;
        freno.error_de_marca = estado
            .persistir_pico_con_unidad(freno.pico, UnidadPico::CarteraV5)
            .err();
        pico_creado &= freno.error_de_marca.is_none();
    }
    PasoCartera {
        freno,
        completa,
        pico_acreditado,
        respaldo_rest,
        pico_creado,
        desglose,
    }
}

/// Adopta las rutas V5 bajo el mismo candado del relevo y del plano.
pub fn adoptar_cartera_del_relevo(
    puente: &PuenteCuenta,
    arena: &GlobalArena,
    buzon: &Mutex<Option<RutasPico>>,
    flujos: &Mutex<FlujosExternos>,
    estado: &mut PicoDelInmune,
    aplicar_arranque: impl FnOnce(&GlobalArena, &RutasPico, bool) -> (bool, bool),
) {
    puente.con_equity_del_freno(|_| {
        let _plano = drawdown::EscrituraDelPlano::abrir(arena);
        adoptar_rutas_v5(arena, buzon, flujos, estado, aplicar_arranque);
    });
}

fn adoptar_rutas_v5(
    arena: &GlobalArena,
    buzon: &Mutex<Option<RutasPico>>,
    flujos: &Mutex<FlujosExternos>,
    estado: &mut PicoDelInmune,
    aplicar_arranque: impl FnOnce(&GlobalArena, &RutasPico, bool) -> (bool, bool),
) {
    let rutas = buzon.lock().unwrap_or_else(|p| p.into_inner()).take();
    if let Some(rutas) = rutas {
        let mut registros = flujos.lock().unwrap_or_else(|p| p.into_inner());
        restaurar_rutas_v5(arena, rutas, &mut registros, estado, aplicar_arranque);
    }
}

fn restaurar_rutas_v5(
    arena: &GlobalArena,
    rutas: RutasPico,
    flujos: &mut FlujosExternos,
    estado: &mut PicoDelInmune,
    aplicar_arranque: impl FnOnce(&GlobalArena, &RutasPico, bool) -> (bool, bool),
) {
    arena.capital_exchange.store(f64::NAN, Ordering::Release);
    *flujos = FlujosExternos::default();
    (estado.pico_ilegible, estado.marca_pendiente) = aplicar_arranque(arena, &rutas, true);
    estado.ruta_pico = rutas.pico;
    estado.ruta_marca = rutas.marca;
    estado.pico_guardado = arena.pico_capital.load(Ordering::Acquire);
}

/// Con cartera incompleta, 2c conserva el valor anterior de los activos sin FX
/// y aplica las perdidas observables sin superar la ultima cartera completa.
/// El respaldo REST acreditado solo puede reducir una estimacion existente.
fn equity_defensiva(
    obs: Option<&ObservacionCartera>,
    margen_rest: Option<f64>,
) -> (Option<f64>, bool) {
    if let Some(obs) = obs.filter(|o| o.completa) {
        return (obs.equity.filter(|e| e.is_finite()), false);
    }
    let conservadora = obs
        .filter(|o| o.techo.is_some())
        .and_then(|o| o.equity)
        .filter(|e| e.is_finite());
    match (conservadora, margen_rest) {
        (Some(c), Some(r)) if r < c => (Some(r), true),
        (c, _) => (c, false),
    }
}

/// Arranque V5. El pico y su marca son propios de la unidad y los stops se conservan.
pub fn aplicar_pico_cartera(
    arena: &GlobalArena,
    rutas: &RutasPico,
) -> (CargaPico, Vec<String>, bool) {
    let arranque = drawdown::decidir_arranque_pico_con_unidad(rutas, UnidadPico::CarteraV5);
    arena.pico_capital.store(0.0, Ordering::Release);
    let ilegible = matches!(&arranque.carga, CargaPico::Ilegible(_));
    arena.pico_ilegible.store(ilegible, Ordering::Release);
    if let CargaPico::Leido(pico) = &arranque.carga {
        drawdown::registrar_pico(&arena.pico_capital, *pico);
    }
    let marca_pendiente =
        !ilegible && !drawdown::marca_vigente_con_unidad(&rutas.marca, UnidadPico::CarteraV5);
    drawdown::pico_restaurado(arena);
    (arranque.carga, arranque.avisos, marca_pendiente)
}

pub fn confirmar_pico_cartera(
    estado: &mut PicoDelInmune,
    paso: &PasoCartera,
) -> Result<bool, String> {
    let pico = paso.freno.pico;
    if estado.pico_ilegible {
        return Err(format!("PICO_ILEGIBLE: {}", estado.ruta_pico.display()));
    }
    if !pico.is_finite() || pico <= 0.0 {
        return Ok(false);
    }
    if paso.pico_acreditado {
        estado.persistir_pico_con_unidad(pico, UnidadPico::CarteraV5)?;
    }
    verificar_pico_cartera(&estado.ruta_pico, &estado.ruta_marca, pico)?;
    Ok(true)
}

fn verificar_pico_cartera(ruta: &Path, marca: &Path, pico: f64) -> Result<(), String> {
    let leido = std::fs::read_to_string(ruta).map_err(|e| format!("{}: {e}", ruta.display()))?;
    if leido.trim().parse::<f64>().ok() != Some(pico)
        || !drawdown::marca_vigente_con_unidad(marca, UnidadPico::CarteraV5)
    {
        return Err("PICO_O_MARCA_SIN_ACREDITAR".into());
    }
    Ok(())
}
