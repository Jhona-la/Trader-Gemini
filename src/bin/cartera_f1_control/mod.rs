//! El control F1 consume las revisiones publicadas por las rutas existentes.
//! La cola de evidencia no interviene en el envio ni en el veto.

mod atribucion;
mod pulso;

use pulso::{Enlaces, PulsoF1};

use execution_engine::colateral_index::{CatalogoColateral, OrigenPrecio};
use execution_engine::income_evidence::IngresosAgotados;
use execution_engine::puente_cuenta::{
    tolerancia_fp_cartera, CambioCarteraF1, DatoCarteraF1, LibroCarteraF1, ObservacionCartera,
    PuenteCuenta, RevisionCarteraF1, Ticket,
};
use execution_engine::resincronizar_cuenta::Pausa;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, watch};

const BASE: &str = "0d1c5e97dbdfc924792f90ab9b398415519b869d";
// diseno_cartera.txt:267. Incluye prefijo [ts=<u64 con separadores>] y CRLF.
const LIMITE_LINEA: usize = 260;
const PREFIJO_MAX: usize = "[ts=18_446_744_073_709_551_615] ".len();
const CRLF: usize = "\r\n".len();

enum Mensaje {
    Inicio(Instant),
    Pulso {
        seq: u64,
        sello: Instant,
        foto: Option<ObservacionCartera>,
        catalogo: CatalogoColateral,
        privado_en_corte: bool,
        evidencia_incompleta: bool,
    },
    Cuenta(CambioCarteraF1),
    Mercado(bool, Instant),
    Ingreso {
        ticket: Ticket,
        sello: Instant,
        resultado: Ingreso,
    },
}

enum Ingreso {
    Respuesta(IngresosAgotados),
    Fallo,
    Relevo,
}

#[derive(Default)]
struct Entrada {
    sellada: bool,
    secuencia: u64,
    descartes: u64,
    ultimo_pulso: Option<Instant>,
}

#[derive(Clone, Copy)]
struct FinCola {
    sello: Instant,
    secuencia: u64,
    descartes: u64,
}

pub(super) struct Canal {
    tx: mpsc::Sender<Mensaje>,
    entrada: Mutex<Entrada>,
    fin: watch::Sender<Option<FinCola>>,
    finalizada: watch::Receiver<Option<bool>>,
}

impl Canal {
    fn intentar(&self, preparar: impl FnOnce() -> Mensaje) -> bool {
        self.encolar(false, |_| preparar())
    }

    fn encolar(&self, pulso: bool, preparar: impl FnOnce(u64) -> Mensaje) -> bool {
        let mut entrada = self.entrada.lock().unwrap_or_else(|e| e.into_inner());
        if entrada.sellada {
            return false;
        }
        if pulso {
            entrada.secuencia += 1;
            entrada.ultimo_pulso = Some(Instant::now());
        }
        let Ok(permiso) = self.tx.try_reserve() else {
            entrada.descartes += 1;
            return false;
        };
        // La reserva pertenece al corte incluso si se sella antes del envio.
        let secuencia = entrada.secuencia;
        drop(entrada);
        permiso.send(preparar(secuencia));
        true
    }

    pub(super) fn ingresos(
        &self,
        puente: &PuenteCuenta,
        ticket: Ticket,
        sello: Instant,
        datos: Option<IngresosAgotados>,
    ) {
        // El host toma el ticket del mismo ejecutor antes de la consulta.
        // El callback encola bajo el mismo mutex que publica el cambio de era.
        if puente
            .con_era_vigente(ticket.era(), |_| {
                let resultado = datos.map_or(Ingreso::Fallo, Ingreso::Respuesta);
                self.intentar(|| Mensaje::Ingreso {
                    ticket,
                    sello,
                    resultado,
                });
            })
            .is_none()
        {
            self.intentar(|| Mensaje::Ingreso {
                ticket,
                sello,
                resultado: Ingreso::Relevo,
            });
        }
    }

    /// La consulta normal es cada 5 min. Lo operado después de la última, incluidos los cierres
    /// del apagado, dejaría sin cobertura los pulsos siguientes: se consulta una vez más.
    pub(super) async fn ingresos_al_apagar<F>(
        &self,
        puente: &PuenteCuenta,
        sesion: u64,
        consultar: impl Fn() -> F,
    ) where
        F: Future<Output = Result<IngresosAgotados, String>>,
    {
        let ticket = puente.ticket_de_era(puente.era());
        if let Some(ticket) = ticket.filter(|t| t.sesion() == sesion) {
            let mut datos = None;
            for intento in 0..3 {
                tokio::time::sleep(Pausa::REPOSO * intento).await;
                datos = tokio::time::timeout(Pausa::PRIMER_FALLO, consultar())
                    .await
                    .ok()
                    .and_then(Result::ok);
                if datos.is_some() {
                    break;
                }
            }
            self.ingresos(puente, ticket, Instant::now(), datos);
        }
        self.esperar_pulso().await;
    }

    /// El evaluador rechaza una corrida que acaba un periodo o más después de su último pulso. El
    /// host pulsa cada periodo y pico, y antes lee la cuenta: si ya toca un pulso, se espera.
    async fn esperar_pulso(&self) {
        let toca = || {
            let entrada = self.entrada.lock().unwrap_or_else(|e| e.into_inner());
            entrada
                .ultimo_pulso
                .is_some_and(|t| t.elapsed() + 2 * Pausa::REPOSO >= PERIODO_PULSO)
        };
        let espera = async {
            while toca() {
                tokio::time::sleep(Pausa::REPOSO / 10).await;
            }
        };
        let _ = tokio::time::timeout(PERIODO_PULSO / 2, espera).await;
    }

    pub(super) fn abrir_corrida(&self, inicio: Instant) {
        self.intentar(|| Mensaje::Inicio(inicio));
    }

    /// El productor llama desde el corte catalogo -> puente, despues de tomar la foto.
    pub(super) fn pulso_en(
        &self,
        sello: Instant,
        foto: Option<&ObservacionCartera>,
        catalogo: &CatalogoColateral,
        privado_en_corte: bool,
        evidencia_incompleta: bool,
    ) {
        self.encolar(true, |seq| Mensaje::Pulso {
            seq,
            sello,
            foto: foto.cloned(),
            catalogo: catalogo.clone(),
            privado_en_corte,
            evidencia_incompleta,
        });
    }

    pub(super) fn mercado(&self, abierto: bool, catalogo: &std::sync::Mutex<CatalogoColateral>) {
        // Serializa con la foto del host. Solo se toma al abrir o perder el socket.
        let _catalogo = catalogo.lock().unwrap_or_else(|e| e.into_inner());
        let sello = Instant::now();
        self.intentar(|| Mensaje::Mercado(abierto, sello));
    }

    fn sellar(&self, reloj: impl FnOnce() -> Instant) {
        let mut entrada = self.entrada.lock().unwrap_or_else(|e| e.into_inner());
        if !entrada.sellada {
            entrada.sellada = true;
            let _ = self.fin.send(Some(FinCola {
                sello: reloj(),
                secuencia: entrada.secuencia,
                descartes: entrada.descartes,
            }));
        }
    }

    pub(super) async fn finalizar(&self) -> bool {
        self.sellar(Instant::now);
        let mut finalizada = self.finalizada.clone();
        let confirmada = matches!(
            tokio::time::timeout(Pausa::REPOSO, finalizada.wait_for(Option::is_some)).await,
            Ok(Ok(resultado)) if *resultado == Some(true)
        );
        confirmada
    }
}

#[allow(clippy::type_complexity)]
fn canal(
    capacidad: usize,
) -> (
    Arc<Canal>,
    mpsc::Receiver<Mensaje>,
    watch::Receiver<Option<FinCola>>,
    watch::Sender<Option<bool>>,
) {
    let (tx, rx) = mpsc::channel(capacidad);
    let (fin, detener) = watch::channel(None);
    let (confirmar, finalizada) = watch::channel(None);
    let canal = Arc::new(Canal {
        tx,
        entrada: Mutex::default(),
        fin,
        finalizada,
    });
    (canal, rx, detener, confirmar)
}

fn vincular(puente: &PuenteCuenta, canal: &Arc<Canal>) -> bool {
    let publicador = Arc::clone(canal);
    puente.vincular_sombra_f1(move |cambio| {
        publicador.intentar(|| Mensaje::Cuenta(cambio));
    })
}

pub(super) fn iniciar(puente: &PuenteCuenta) -> Option<Arc<Canal>> {
    let (canal, rx, detener, confirmar) = canal(data_ingest::cola_ws::CAPACIDAD_COLA_WS);
    if !vincular(puente, &canal) {
        return None;
    }
    tokio::spawn(async move {
        let arbol = std::env::var("CARTERA_F1_ARBOL").ok();
        let estado = EstadoSombra::nuevo(
            |linea| telemetry_server::telemetry_log!("{}", linea),
            arbol.as_deref(),
        );
        let cerrado = escribir(estado, rx, detener).await;
        let _ = confirmar.send(Some(cerrado));
    });
    Some(canal)
}

async fn escribir(
    mut estado: EstadoSombra<impl FnMut(String)>,
    mut rx: mpsc::Receiver<Mensaje>,
    mut detener: watch::Receiver<Option<FinCola>>,
) -> bool {
    loop {
        tokio::select! {
            biased;
            cambio = detener.changed() => {
                if cambio.is_err() {
                    return false;
                }
                let fin = *detener.borrow_and_update();
                if let Some(fin) = fin {
                    rx.close();
                    while let Some(m) = rx.recv().await {
                        estado.procesar(m);
                    }
                    return estado.fin(fin);
                }
            }
            m = rx.recv() => {
                let Some(m) = m else { return false };
                estado.procesar(m);
            }
        }
    }
}

#[derive(Default)]
struct Enlace {
    activo: bool,
    generacion: u64,
    episodio: Option<u64>,
    reabierto: Option<Instant>,
}

struct EstadoSombra<S> {
    emitir: S,
    corrida: u128,
    arbol: String,
    inicio: Option<Instant>,
    secuencia: u64,
    evento: u64,
    mono_emision: u64,
    cuenta: LibroCarteraF1,
    privado: Enlace,
    mercado: Enlace,
    abierta: std::collections::BTreeSet<(String, String)>,
    cuantil: f64,
    origenes: std::collections::BTreeMap<(u64, u64), u64>,
    primera_foto_ausente: std::collections::BTreeMap<(u64, u64), u64>,
    fotos: Vec<atribucion::Foto>,
    ingresos: atribucion::Ingresos,
    lotes: u64,
}

impl<S: FnMut(String)> EstadoSombra<S> {
    fn nuevo(emitir: S, arbol: Option<&str>) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        Self {
            emitir,
            corrida: (nanos << u32::BITS) | u128::from(std::process::id()),
            arbol: arbol
                .filter(|s| {
                    s.len() == BASE.len()
                        && s.bytes()
                            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                })
                .unwrap_or("N/D")
                .to_owned(),
            inicio: None,
            secuencia: 0,
            evento: 0,
            mono_emision: 0,
            cuenta: LibroCarteraF1::default(),
            privado: Enlace::default(),
            mercado: Enlace::default(),
            abierta: Default::default(),
            cuantil: cuantil_bilateral(risk_engine::drawdown::ALFA_FALSACION),
            origenes: Default::default(),
            primera_foto_ausente: Default::default(),
            fotos: Vec::new(),
            ingresos: Default::default(),
            lotes: 0,
        }
    }

    fn linea(&mut self, tipo: &str, datos: String) {
        let corrida = self.corrida;
        let linea = format!("[CARTERA] f1 {tipo} corrida={corrida:032x} {datos}");
        if linea.len() + PREFIJO_MAX + CRLF < LIMITE_LINEA {
            (self.emitir)(linea);
        } else {
            (self.emitir)(format!(
                "[CARTERA] f1 invalida corrida={corrida:032x} causa=longitud"
            ));
        }
    }

    fn mono(&self, ahora: Instant) -> Option<u64> {
        u64::try_from(ahora.checked_duration_since(self.inicio?)?.as_nanos()).ok()
    }

    fn evento(&mut self, tipo: &str, ahora: Instant, datos: String) -> Option<u64> {
        let origen = self.mono(ahora)?;
        self.mono_emision = self.mono_emision.max(origen);
        let mono = self.mono_emision;
        self.evento += 1;
        let ev = self.evento;
        let desfase = if origen < mono {
            format!(" origen_mono={origen}")
        } else {
            String::new()
        };
        self.linea(tipo, format!("ev={ev} mono={mono}{desfase} {datos}"));
        Some(ev)
    }

    fn procesar(&mut self, m: Mensaje) {
        match m {
            Mensaje::Inicio(t) => {
                self.inicio = Some(t);
                let arbol = &self.arbol;
                self.linea(
                    "inicio",
                    format!("formato_fin=multipaso mono=0 base={BASE} arbol={arbol}"),
                );
            }
            Mensaje::Pulso {
                seq,
                sello,
                foto,
                catalogo,
                privado_en_corte,
                evidencia_incompleta,
            } => {
                self.pulso(
                    seq,
                    sello,
                    foto.as_ref(),
                    &catalogo,
                    privado_en_corte,
                    evidencia_incompleta,
                );
            }
            Mensaje::Cuenta(cambio) => self.cambio(cambio),
            Mensaje::Mercado(abierto, t) => self.marcar_enlace("mercado", abierto, t),
            Mensaje::Ingreso {
                ticket,
                sello,
                resultado,
            } => self.ingreso(ticket, sello, resultado),
        }
    }

    fn ingreso(&mut self, ticket: Ticket, sello: Instant, resultado: Ingreso) {
        if self.mono(sello).is_none() {
            return;
        }
        let (era, sesion) = (ticket.era(), ticket.sesion());
        let rango = match &resultado {
            Ingreso::Respuesta(datos) => datos.intervalo_observado(),
            Ingreso::Fallo | Ingreso::Relevo => None,
        };
        let rango = rango.map_or_else(
            || "N/D".into(),
            |(desde, hasta, _)| format!("{desde}.{hasta}"),
        );
        let (causa, repetidos) = match resultado {
            Ingreso::Respuesta(datos) => self.ingresos.observar(era, sesion, datos),
            Ingreso::Fallo => ("consulta_fallida", 0),
            Ingreso::Relevo => ("relevo", 0),
        };
        self.lotes += 1;
        self.evento(
            "ingreso",
            sello,
            format!("era={era} sesion={sesion} causa={causa} duplicados={repetidos} rango={rango}"),
        );
    }

    fn cambio(&mut self, cambio: CambioCarteraF1) {
        let rev = cambio.revision;
        let restaurada = matches!(&cambio.dato, DatoCarteraF1::Restaura { completa: true, .. });
        let modo = match &cambio.dato {
            DatoCarteraF1::Reabre => Some(true),
            DatoCarteraF1::Corte | DatoCarteraF1::SinSocket | DatoCarteraF1::NuevaEra => {
                Some(false)
            }
            _ => None,
        };
        let posiciones = match &cambio.dato {
            DatoCarteraF1::Stream(e)
                if self.privado.episodio.is_none() && self.inicio.is_some() =>
            {
                e.posiciones
                    .iter()
                    .filter_map(|p| {
                        Some((
                            p.clave.clone(),
                            self.cuenta.posicion(&p.clave).unwrap_or(0.0),
                            p.cantidad?,
                        ))
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        if !self.cuenta.aplicar(cambio) {
            self.linea("invalida", format!("causa=orden_cuenta rev={}", rev.orden));
            return;
        }
        if let Some(abre) = modo {
            self.abierta.clear();
            self.marcar_enlace("privado", abre, rev.mono);
        }
        for (clave, antes, _) in posiciones {
            let despues = self.cuenta.posicion(&clave).unwrap_or(0.0);
            let invierte = antes != 0.0
                && despues != 0.0
                && antes.is_sign_positive() != despues.is_sign_positive();
            if (despues == 0.0 || invierte) && self.abierta.remove(&clave) {
                self.posicion(rev, &clave, "cierra");
            }
            if despues != 0.0 && (antes == 0.0 || invierte) && self.abierta.insert(clave.clone()) {
                self.posicion(rev, &clave, "abre");
            }
        }
        if restaurada {
            self.completar_enlace("privado", rev.mono);
        }
    }

    fn posicion(&mut self, r: RevisionCarteraF1, clave: &(String, String), accion: &str) {
        if !clave
            .0
            .bytes()
            .chain(clave.1.bytes())
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            self.linea("invalida", "causa=posicion_ilegible".into());
            return;
        }
        self.evento(
            "pos",
            r.mono,
            format!(
                "era={} socket={} sesion={} simbolo={} lado={} accion={accion}",
                r.era, r.socket, r.sesion, clave.0, clave.1,
            ),
        );
    }

    fn enlace(&mut self, tipo: &str) -> &mut Enlace {
        if tipo == "privado" {
            &mut self.privado
        } else {
            &mut self.mercado
        }
    }

    fn marcar_enlace(&mut self, tipo: &str, abierto: bool, t: Instant) {
        let enlace = self.enlace(tipo);
        let estaba = enlace.activo;
        let episodio = enlace.episodio;
        enlace.activo = abierto;
        if abierto {
            enlace.generacion += 1;
            if let Some(id) = episodio {
                self.enlace(tipo).reabierto = Some(t);
                self.fase_enlace(tipo, id, "reabre", t);
            }
        } else if estaba && episodio.is_none() {
            let id = self.fase_enlace(tipo, self.evento + 1, "corte", t);
            self.enlace(tipo).episodio = id;
        } else if estaba && episodio.is_some() {
            self.linea("invalida", format!("causa=corte_superpuesto tipo={tipo}"));
        }
    }

    fn fase_enlace(&mut self, tipo: &str, id: u64, fase: &str, t: Instant) -> Option<u64> {
        let (era, sesion, socket) = if tipo == "privado" {
            let r = self.cuenta.revision()?;
            (r.era, r.sesion, r.socket)
        } else {
            (0, 0, self.mercado.generacion)
        };
        self.evento(
            "enlace",
            t,
            format!("id={id} tipo={tipo} fase={fase} v={era}.{sesion}.{socket}"),
        )
    }

    fn completar_enlace(&mut self, tipo: &str, sello: Instant) {
        let enlace = self.enlace(tipo);
        let Some((id, _)) = enlace.episodio.zip(enlace.reabierto) else {
            return;
        };
        enlace.episodio = None;
        enlace.reabierto = None;
        self.fase_enlace(tipo, id, "completa", sello);
    }

    fn drops(&mut self, hasta: u64) {
        for seq in (self.secuencia + 1)..=hasta {
            self.linea("drop", format!("seq={seq} causa=cola_llena"));
        }
        self.secuencia = self.secuencia.max(hasta);
    }

    fn pulso(
        &mut self,
        seq: u64,
        sello: Instant,
        foto: Option<&ObservacionCartera>,
        catalogo: &CatalogoColateral,
        privado_en_corte: bool,
        evidencia_incompleta: bool,
    ) {
        let Some(mono) = self.mono(sello) else { return };
        self.drops(seq.saturating_sub(1));
        self.secuencia = seq;
        if let Some(reapertura) = self.mercado.reabierto {
            let fx_ws = |activo| {
                catalogo.fila_activo(activo).is_some_and(|f| {
                    f.origen == OrigenPrecio::Mercado
                        && f.recibido_mono >= reapertura
                        && catalogo.es_fresca_en(f, sello)
                })
            };
            // Ante un cero ambiguo se pide la fila WS. La valoración r4 decide el pulso.
            if foto.is_some_and(|obs| {
                obs.completa
                    && obs.activos.iter().all(|a| {
                        (a.activo == "USDT" && a.equity_nativa >= 0.0)
                            || (fx_ws(&a.activo) && fx_ws("USDT"))
                    })
            }) {
                self.completar_enlace("mercado", sello);
            }
        }
        let enlaces = Enlaces {
            privado_en_corte: privado_en_corte || self.privado.episodio.is_some(),
            mercado_en_corte: self.mercado.episodio.is_some(),
            evidencia_incompleta: evidencia_incompleta || self.cuenta.evidencia_incompleta(),
        };
        let clasificado = PulsoF1::clasificar(foto, catalogo, sello, enlaces);
        self.linea("pulso", clasificado.campos(seq, mono));
        let Some(revision) = self.cuenta.revision() else {
            return;
        };
        let RevisionCarteraF1 {
            era,
            socket,
            sesion,
            orden: rev,
            ..
        } = revision;
        let llave = format!("seq={seq} rev={rev}");
        let eq = foto.and_then(|o| o.equity);
        self.linea(
            "cuenta",
            format!(
                "{llave} era={era} socket={socket} sesion={sesion} eq={}",
                numero(eq)
            ),
        );
        if let Some(obs) = foto.filter(|_| clasificado.completa()) {
            self.foto_cierre(seq, revision, sello, obs, catalogo);
        }
        let (medidas, causa) =
            self.conciliar(foto.filter(|_| clasificado.completa()), catalogo, sello);
        if let Some((eq_rest, margen, par, srv)) = medidas {
            match par {
                Ok(par) => self.linea(
                    "par",
                    format!(
                        "{llave} ws={} rest={} tol={}",
                        numero(eq),
                        numero(eq_rest),
                        numero(Some(par.tol_mov))
                    ),
                ),
                Err(causa) => self.linea("par", format!("{llave} causa={causa}")),
            }
            self.linea(
                "srv",
                format!(
                    "{llave} rest={} m={} tol={} buf={}",
                    numero(eq_rest),
                    numero(margen),
                    numero(srv.tol_srv),
                    numero(srv.buf_srv)
                ),
            );
        } else {
            self.linea("par", format!("{llave} causa={causa}"));
            self.linea("srv", format!("{llave} causa={causa}"));
        }
    }

    fn foto_cierre(
        &mut self,
        seq: u64,
        revision: RevisionCarteraF1,
        sello: Instant,
        obs: &ObservacionCartera,
        catalogo: &CatalogoColateral,
    ) {
        let (era, sesion) = (revision.era, revision.sesion);
        let clave = (era, sesion);
        let origen = self
            .origenes
            .get(&clave)
            .copied()
            .unwrap_or(self.evento + 1);
        let Some(foto) = atribucion::Foto::tomar(seq, revision, origen, obs, catalogo, sello)
        else {
            let rev = revision.orden;
            self.primera_foto_ausente.entry(clave).or_insert(seq);
            self.linea(
                "cierre",
                format!("seq={seq} rev={rev} cobertura=pendiente causa=sin_foto"),
            );
            return;
        };
        if origen > self.evento {
            let eq = numero(obs.equity);
            if self
                .evento(
                    "base",
                    sello,
                    format!("seq={seq} era={era} sesion={sesion} eq={eq}"),
                )
                .is_none()
            {
                return;
            }
            self.origenes.insert(clave, origen);
        }
        self.fotos.push(foto);
    }

    #[allow(clippy::type_complexity)]
    fn conciliar(
        &mut self,
        ws: Option<&ObservacionCartera>,
        catalogo: &CatalogoColateral,
        pulso: Instant,
    ) -> (
        Option<(
            Option<f64>,
            Option<f64>,
            Result<Paridad, &'static str>,
            Servidor,
        )>,
        &'static str,
    ) {
        let Some(ws) = ws else {
            return (None, "incompleta");
        };
        let Some(recibida) = self.cuenta.recibida_rest() else {
            return (None, "sin_rest");
        };
        if !pulso
            .checked_duration_since(recibida)
            .is_some_and(|d| d < PERIODO_PULSO)
        {
            return (None, "fuera_ventana");
        }
        let Some((rest, recibida, margen)) = self.cuenta.rest_valorada(catalogo, pulso) else {
            return (None, "sin_cota");
        };
        // El servidor se compara siempre que haya lectura; la paridad, solo sobre la misma revision.
        let par = if self.cuenta.stream_coincide() {
            calcular_paridad(ws, &rest, catalogo, catalogo, pulso, pulso).ok_or("sin_cota")
        } else {
            Err("revision_distinta")
        };
        let srv = calcular_servidor(&rest, margen, catalogo, recibida, pulso, self.cuantil);
        (Some((rest.equity, margen, par, srv)), "")
    }

    fn fin(&mut self, fin: FinCola) -> bool {
        let Some(mono) = self.mono(fin.sello) else {
            return false;
        };
        let FinCola {
            secuencia: seq,
            descartes,
            ..
        } = fin;
        self.drops(seq);
        let fotos = std::mem::take(&mut self.fotos);
        let total_fotos = fotos.len();
        let ingresos = std::mem::take(&mut self.ingresos);
        let fotos_ausentes = std::mem::take(&mut self.primera_foto_ausente);
        atribucion::cerrar(self, fotos, ingresos, fotos_ausentes, descartes != 0);
        let (ev, lotes) = (self.evento, self.lotes);
        let causa = if descartes > 0 { "cola" } else { "drenada" };
        self.linea("fin", format!(
            "seq={seq} ev={ev} mono={mono} descartes={descartes} fotos={total_fotos} lotes={lotes} causa={causa}"
        ));
        true
    }
}

pub(super) const PERIODO_PULSO: Duration = Duration::from_secs(60);

fn requiere_indice(a: &execution_engine::puente_cuenta::ActivoCarteraObs) -> bool {
    (a.activo != "USDT" || a.equity_nativa < 0.0) && a.equity_nativa != 0.0
}

fn numero(v: Option<f64>) -> String {
    v.filter(|n| n.is_finite())
        .map_or_else(|| "N/D".into(), |n| format!("{n:.16e}"))
}

struct Paridad {
    tol_mov: f64,
}

#[derive(Default)]
struct Servidor {
    tol_srv: Option<f64>,
    buf_srv: Option<f64>,
}

fn distancia(a: Instant, b: Instant) -> Duration {
    a.saturating_duration_since(b)
        .max(b.saturating_duration_since(a))
}

fn fila_vigente<'a>(
    cat: &'a CatalogoColateral,
    activo: &str,
    ahora: Instant,
) -> Option<&'a execution_engine::colateral_index::PrecioColateral> {
    cat.fila_activo(activo)
        .filter(|f| cat.es_fresca_en(f, ahora))
}

fn calcular_paridad(
    ws: &ObservacionCartera,
    rest: &ObservacionCartera,
    catalogo_ws: &CatalogoColateral,
    catalogo_rest: &CatalogoColateral,
    instante_ws: Instant,
    instante_rest: Instant,
) -> Option<Paridad> {
    let eq_ws = ws.equity?;
    let eq_rest = rest.equity?;
    let movimiento = ws.activos.iter().try_fold(0.0, |suma, activo| {
        let n = activo.equity_nativa;
        if n == 0.0 {
            return Some(suma);
        }
        let p_ws = catalogo_ws.precio_efectivo_control(&activo.activo, n, instante_ws)?;
        let p_rest = catalogo_rest.precio_efectivo_control(&activo.activo, n, instante_rest)?;
        Some(suma + n.abs() * (p_ws - p_rest).abs())
    })?;
    let tol_mov = movimiento + tolerancia_fp_cartera(eq_rest, eq_ws);
    let diferencia = eq_ws - eq_rest;
    (tol_mov.is_finite() && diferencia.is_finite()).then_some(Paridad { tol_mov })
}

/// La vigencia de los precios se mide en el pulso; la tolerancia, con el tiempo entre la lectura
/// del servidor y el precio usado.
fn calcular_servidor(
    obs: &ObservacionCartera,
    margen: Option<f64>,
    cat: &CatalogoColateral,
    recibida: Instant,
    pulso: Instant,
    cuantil: f64,
) -> Servidor {
    let mut servidor = Servidor::default();
    let terminos = || {
        let mut separacion = CatalogoColateral::CADENCIA_INDICE;
        let mut buffers = 0.0;
        let mut volatilidad = Some(0.0);
        for a in &obs.activos {
            let valor = a.valor_usdt?.abs();
            if valor == 0.0 {
                continue;
            }
            let fila = fila_vigente(cat, &a.activo, pulso)?;
            buffers += valor * (fila.ask_buffer + fila.bid_buffer);
            separacion = separacion.max(distancia(recibida, fila.recibido_mono));
            if requiere_indice(a) {
                separacion = separacion.max(distancia(
                    recibida,
                    fila_vigente(cat, "USDT", pulso)?.recibido_mono,
                ));
                volatilidad = volatilidad
                    .zip(cat.sigma_indice_ws(fila, pulso))
                    .map(|(suma, sigma)| suma + valor * sigma);
            }
        }
        Some((buffers, volatilidad, separacion))
    };
    if let Some((buffers, volatilidad, separacion)) = terminos() {
        servidor.buf_srv = Some(buffers);
        if let (Some(eq), Some(margen), Some(volatilidad)) = (obs.equity, margen, volatilidad) {
            servidor.tol_srv = Some(
                buffers
                    + cuantil * volatilidad * separacion.as_secs_f64().sqrt()
                    + tolerancia_fp_cartera(eq.abs(), margen.abs()),
            );
        }
    }
    servidor
}

/// erfc(z/sqrt(2)) = alfa. Chebyshev da una cota superior 1/sqrt(alfa).
fn cuantil_bilateral(alfa: f64) -> f64 {
    let (mut bajo, mut alto) = (0.0, alfa.sqrt().recip());
    loop {
        let medio = f64::midpoint(bajo, alto);
        if medio == bajo || medio == alto {
            return alto;
        }
        if libm::erfc(medio / std::f64::consts::SQRT_2) > alfa {
            bajo = medio;
        } else {
            alto = medio;
        }
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(super) fn pulso_desde_puente_fixture(
    lectura: &execution_engine::puente_cuenta::LecturaCartera,
    mut catalogo: CatalogoColateral,
    sello: Instant,
    mono: u64,
    fx_tardio: Option<execution_engine::colateral_index::PrecioColateral>,
) -> String {
    let puente = PuenteCuenta::new();
    let (canal, mut rx, _fin, _confirmar) = canal(data_ingest::cola_ws::CAPACIDAD_COLA_WS);
    assert!(vincular(&puente, &canal));
    canal.abrir_corrida(sello - Duration::from_nanos(mono));
    let era = puente.era();
    puente.abrir_socket(era).unwrap();
    puente.observar_cartera_rest(lectura);
    puente.perdida_socket(era).unwrap();
    puente.observacion_cartera_f1_en_y_emitir(
        &catalogo,
        || sello,
        |sello, foto, corte, incompleta| {
            canal.pulso_en(sello, foto, &catalogo, corte, incompleta);
        },
    );
    if let Some(fila) = fx_tardio {
        assert!(catalogo.insertar(fila));
    }
    let mut lineas = Vec::new();
    {
        let mut sombra = EstadoSombra::nuevo(|linea| lineas.push(linea), None);
        while let Ok(mensaje) = rx.try_recv() {
            sombra.procesar(mensaje);
        }
        assert!(sombra.privado.episodio.is_some());
        assert!(sombra.mercado.episodio.is_none());
    }
    lineas
        .iter()
        .find_map(|linea| {
            linea
                .strip_prefix("[CARTERA] f1 pulso corrida=")?
                .split_once(' ')
                .map(|(_, campos)| campos.to_owned())
        })
        .expect("pulso emitido por el escritor F1")
}

#[cfg(test)]
#[allow(unused_imports)]
// Consumido por el test de integracion que incluye este modulo por #[path].
pub(super) use prueba_cierre::{
    muestra as muestra_cierre_f1, muestra_quieta as muestra_quieta_f1, Caso as CasoCierreF1,
    Quieta as CasoQuietaF1,
};

#[cfg(test)]
#[allow(dead_code)]
mod prueba_cierre {
    use super::*;
    use execution_engine::colateral_index::PrecioColateral;
    use execution_engine::execution_evidence::{ActivoCartera, CuentaCartera, PosicionCartera};
    use execution_engine::income_evidence::{IncomeCoverage, IncomeWindow};
    use execution_engine::order_types::IncomeEntry;
    use execution_engine::puente_cuenta::{
        EventoCartera, FilaPosicionCartera, LecturaCartera, LecturaCuenta,
    };
    use execution_engine::resincronizar_cuenta::{
        comparar_rest_f1, rescatar_cartera_f1, resincronizar_una_vez_f1, CuentaAdmitidaF1,
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(in super::super) enum Caso {
        Nominal,
        Duplicado,
        FxTardio,
        SinIngresos,
        ConsultaFallida,
        Relevo,
        Cola,
        /// La última consulta normal es anterior al último cambio de saldo.
        SinConsultaFinal,
        /// Lo mismo, con la consulta del apagado. La primera respuesta falla.
        ConsultaFinal,
    }

    /// Cuenta con varios activos y sin eventos del stream, como la de Testnet en reposo.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(in super::super) enum Quieta {
        /// El host lee la cuenta antes de cada pulso.
        Comparada,
        /// El host sólo lee al reabrir el socket, como hacía f0076b14.
        SinLectura,
        /// El servidor tiene un saldo que el stream no anunció.
        EventoPerdido,
        /// Llega un evento mientras el GET está en vuelo.
        CambioEnVuelo,
        /// El ejecutor pertenece a otra sesión.
        OtraSesion,
        /// Un pulso justo después de reabrir, con la misma lectura que instaló la base.
        SoloBase,
    }

    const SALDO: f64 = 100.0;
    const TRANSFERENCIA: f64 = 20.0;
    const TRADING: f64 = 5.0;
    const MARCA_INICIAL: u64 = 10;

    fn cuenta(saldo: f64, marca: u64, btc: bool) -> CuentaCartera {
        let activo = |nombre: &str, wallet, upnl| ActivoCartera {
            activo: nombre.into(),
            wallet_balance: Some(wallet),
            unrealized_profit: Some(upnl),
            margin_balance: Some(wallet + upnl),
            available_balance: None,
            margin_available: None,
            update_time: Some(marca),
        };
        let mut activos = vec![activo("USDT", saldo, 0.0)];
        let mut posiciones = Vec::new();
        if btc {
            activos.push(activo("BTC", 1.0, -1.0));
            posiciones.push(PosicionCartera {
                simbolo: "BTCUSD_PERP".into(),
                position_side: Some("LONG".into()),
                position_amt: Some(1.0),
                unrealized_profit: Some(-1.0),
                margin_asset: Some("BTC".into()),
                update_time: Some(marca),
            });
        }
        CuentaCartera {
            activos,
            posiciones: Some(posiciones),
            available_balance: Some(saldo),
            total_margin_balance: Some(saldo),
            margen_holgado: false,
            total_wallet_balance: Some(saldo),
            multi_assets_margin: Some(btc),
        }
    }

    async fn rest(
        puente: &PuenteCuenta,
        cuenta: CuentaCartera,
        recibido: Instant,
    ) -> CuentaAdmitidaF1 {
        let saldo = &cuenta.activos[0];
        let lectura = LecturaCuenta {
            saldo: saldo.wallet_balance.unwrap(),
            tiempo_saldo_ms: saldo.update_time,
            posiciones: Some(Default::default()),
            rechazo_arranque: None,
            upnl_del_activo: saldo.unrealized_profit,
        };
        let (_, evidencia) = resincronizar_una_vez_f1(
            puente,
            puente.sesion(),
            async { Ok((lectura, Some(cuenta), recibido)) },
            Pausa::PRIMER_FALLO,
            |_| {},
        )
        .await
        .unwrap();
        evidencia.expect("cuerpo y ticket F1 admitidos")
    }

    fn fx(catalogo: &Mutex<CatalogoColateral>, activo: &str, marca: u64, recibido: Instant) {
        let index = if activo == "USDT" { 1.0 } else { 10.0 };
        // Valores del fixture para hacer decidible el sesgo del servidor.
        let buffer = 0.01;
        assert!(catalogo.lock().unwrap().insertar(PrecioColateral {
            simbolo: format!("{activo}USD"),
            activo: activo.into(),
            index,
            bid_buffer: buffer,
            ask_buffer: buffer,
            bid_rate: index * (1.0 - buffer),
            ask_rate: index * (1.0 + buffer),
            marca_exchange_ms: marca,
            recibido_mono: recibido,
            origen: OrigenPrecio::Mercado,
        }));
    }

    fn pulso(
        puente: &PuenteCuenta,
        canal: &Canal,
        catalogo: &Mutex<CatalogoColateral>,
        sello: Instant,
    ) {
        let cat = catalogo.lock().unwrap();
        puente.observacion_cartera_f1_en_y_emitir(
            &cat,
            || sello,
            |sello, foto, corte, incompleta| {
                canal.pulso_en(sello, foto, &cat, corte, incompleta);
            },
        );
    }

    fn lote(n: u64) -> IngresosAgotados {
        IncomeWindow {
            start_ms: MARCA_INICIAL,
            end_ms: MARCA_INICIAL + n,
            pages_read: 1,
            coverage: IncomeCoverage::PageExhausted,
            entries: vec![IncomeEntry {
                asset: "USDT".into(),
                income_type: "TRANSFER".into(),
                income: TRANSFERENCIA,
                time: MARCA_INICIAL + 3,
                tran_id: 8,
                ..Default::default()
            }],
            quarantined: Vec::new(),
            exact_duplicates_dropped: 0,
            transport_error: None,
        }
        .into_ingresos_agotados()
        .unwrap()
    }

    async fn reabrir(
        puente: &PuenteCuenta,
        catalogo: &Mutex<CatalogoColateral>,
        cuenta: CuentaCartera,
    ) {
        puente.abrir_socket(puente.era()).unwrap();
        let recibida = Instant::now();
        let admitida = rest(puente, cuenta, recibida).await;
        rescatar_cartera_f1(
            puente,
            &admitida,
            catalogo,
            async { panic!("el catalogo del fixture cubre la restauracion") },
            Pausa::PRIMER_FALLO,
            || true,
            |_| {},
        )
        .await
        .unwrap();
    }

    async fn muestra_pulso(
        puente: &PuenteCuenta,
        canal: &Canal,
        catalogo: &Mutex<CatalogoColateral>,
        cuenta: CuentaCartera,
        sello: Instant,
    ) {
        let lectura = LecturaCartera::from(&cuenta);
        let marca = cuenta.activos[0].update_time.unwrap();
        for activo in &cuenta.activos {
            fx(catalogo, &activo.activo, marca, sello);
        }
        puente
            .observar_cartera_stream(
                puente.era(),
                puente.socket(),
                &EventoCartera {
                    tiempo_ms: Some(marca),
                    activos: lectura.activos,
                    posiciones: lectura.posiciones.unwrap(),
                },
            )
            .unwrap();
        rest(puente, cuenta, sello).await;
        pulso(puente, canal, catalogo, sello);
    }

    pub(in super::super) async fn muestra(arbol: &str, n: u64, caso: Caso) -> String {
        let (canal, rx, detener, _confirmar) = canal(data_ingest::cola_ws::CAPACIDAD_COLA_WS);
        let puente = PuenteCuenta::con_sesion(1);
        puente.anunciar_cuenta(1);
        assert!(vincular(&puente, &canal));
        let ventana = CatalogoColateral::ventana_frescura_ws(0.0);
        let catalogo = Mutex::new(CatalogoColateral::con_ventanas(
            ventana,
            CatalogoColateral::ventana_frescura_rest(),
        ));
        catalogo.lock().unwrap().habilitar_control_f1();
        let tic = Duration::from_nanos(1);
        let mixto = caso == Caso::FxTardio;
        let reloj = Instant::now();
        canal.abrir_corrida(reloj - PERIODO_PULSO);
        let era = puente.era();
        let socket = puente.abrir_socket(era).unwrap();
        let inicial = cuenta(SALDO, MARCA_INICIAL, mixto);
        puente.observar_cartera_rest(&LecturaCartera::from(&inicial));
        for (marca, cantidad) in [(1, 1.0), (2, 0.0)] {
            puente
                .observar_cartera_stream(
                    era,
                    socket,
                    &EventoCartera {
                        tiempo_ms: Some(marca),
                        activos: Vec::new(),
                        posiciones: vec![FilaPosicionCartera {
                            clave: ("SOLUSDT".into(), "BOTH".into()),
                            cantidad: Some(cantidad),
                            upnl: Some(0.0),
                            margin_asset: Some("USDT".into()),
                            marca_ms: Some(marca),
                        }],
                    },
                )
                .unwrap();
        }
        puente.perdida_socket(era).unwrap();
        let mut sello = Instant::now();
        fx(&catalogo, "USDT", MARCA_INICIAL, sello);
        pulso(&puente, &canal, &catalogo, sello);
        if mixto {
            fx(&catalogo, "BTC", MARCA_INICIAL, sello + tic);
        }
        reabrir(&puente, &catalogo, inicial).await;
        let testigo = puente.ticket();
        for seq in 2..=n {
            sello += PERIODO_PULSO;
            let saldo = SALDO
                + if seq >= 3 { TRANSFERENCIA } else { 0.0 }
                + if seq >= 4 { TRADING } else { 0.0 };
            muestra_pulso(
                &puente,
                &canal,
                &catalogo,
                cuenta(saldo, MARCA_INICIAL + seq, mixto),
                sello,
            )
            .await;
        }
        match caso {
            Caso::SinIngresos => {}
            Caso::ConsultaFallida => canal.ingresos(&puente, testigo, sello + tic, None),
            Caso::SinConsultaFinal | Caso::ConsultaFinal => {
                canal.ingresos(&puente, testigo, sello + tic, Some(lote(n - 1)));
            }
            _ => canal.ingresos(&puente, testigo, sello + tic, Some(lote(n))),
        }
        if caso == Caso::ConsultaFinal {
            let intentos = std::cell::Cell::new(0);
            let consultar = || {
                let intento = intentos.replace(intentos.get() + 1);
                let datos = if intento == 0 {
                    Err("corte de red".into())
                } else {
                    Ok(lote(n))
                };
                std::future::ready(datos)
            };
            canal.ingresos_al_apagar(&puente, 2, consultar).await;
            assert_eq!(intentos.get(), 0, "otra sesión no consulta");
            // Ya toca otro pulso: no devuelve el control hasta que llega.
            let hace =
                |t| canal.entrada.lock().unwrap().ultimo_pulso = Instant::now().checked_sub(t);
            hace(PERIODO_PULSO);
            let llego = std::cell::Cell::new(false);
            let apagado = async {
                canal.ingresos_al_apagar(&puente, 1, consultar).await;
                assert!(llego.get(), "la corrida se sellaría sin su último pulso");
            };
            let pulso_tardio = async {
                tokio::time::sleep(2 * Pausa::REPOSO).await;
                llego.set(true);
                hace(Duration::ZERO);
            };
            tokio::join!(apagado, pulso_tardio);
            assert_eq!(intentos.get(), 2);
        }
        if caso == Caso::Duplicado {
            canal.ingresos(&puente, testigo, sello + tic, Some(lote(n)));
        }
        if caso == Caso::Relevo {
            puente.anunciar_cuenta(2);
            puente.nueva_era_de_sesion(2);
            canal.ingresos(&puente, testigo, sello + 2 * tic, Some(lote(n)));
            reabrir(&puente, &catalogo, cuenta(SALDO, MARCA_INICIAL, false)).await;
            sello += PERIODO_PULSO;
            // El precio de USDT ya llevaba una marca mas alta de la era anterior.
            muestra_pulso(
                &puente,
                &canal,
                &catalogo,
                cuenta(SALDO, MARCA_INICIAL + n + 1, false),
                sello,
            )
            .await;
        }
        if caso == Caso::Cola {
            while canal.tx.capacity() > 0 {
                assert!(canal.intentar(|| Mensaje::Mercado(false, sello + tic)));
            }
            sello += PERIODO_PULSO;
            pulso(&puente, &canal, &catalogo, sello);
        }
        canal.sellar(|| sello + 3 * tic);
        assert!(!canal.intentar(|| panic!("el corte ya esta fijado")));
        let mut lineas = Vec::new();
        let estado = EstadoSombra::nuevo(|linea| lineas.push(linea), Some(arbol));
        assert!(escribir(estado, rx, detener).await);
        lineas.join("\n") + "\n"
    }

    pub(in super::super) async fn muestra_quieta(arbol: &str, n: u64, caso: Quieta) -> String {
        let (canal, rx, detener, _confirmar) = canal(data_ingest::cola_ws::CAPACIDAD_COLA_WS);
        let puente = PuenteCuenta::con_sesion(1);
        puente.anunciar_cuenta(1);
        assert!(vincular(&puente, &canal));
        let catalogo = Mutex::new(CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(0.0),
            CatalogoColateral::ventana_frescura_rest(),
        ));
        catalogo.lock().unwrap().habilitar_control_f1();
        let mut quieta = cuenta(SALDO, MARCA_INICIAL, true);
        quieta.posiciones = Some(Vec::new());
        quieta.activos[1].unrealized_profit = Some(0.0);
        // 100 USDT y 1 BTC a 10 con descuento del 1 %, como valora el servidor.
        quieta.total_margin_balance = Some(SALDO + 9.9);
        // Binance lista también activos que nunca tuvieron saldo, con updateTime=0.
        quieta.activos.push(ActivoCartera {
            activo: "FDUSD".into(),
            wallet_balance: Some(0.0),
            unrealized_profit: Some(0.0),
            margin_balance: Some(0.0),
            available_balance: None,
            margin_available: None,
            update_time: None,
        });
        let mut sello = Instant::now();
        canal.abrir_corrida(sello - PERIODO_PULSO);
        for activo in ["USDT", "BTC"] {
            fx(&catalogo, activo, MARCA_INICIAL, sello);
        }
        // El arranque real corta el primer socket y abre el definitivo.
        puente.abrir_socket(puente.era()).unwrap();
        puente.perdida_socket(puente.era()).unwrap();
        pulso(&puente, &canal, &catalogo, sello);
        reabrir(&puente, &catalogo, quieta.clone()).await;
        if caso == Quieta::SoloBase {
            pulso(&puente, &canal, &catalogo, Instant::now());
        }
        for seq in 2..=n {
            sello += PERIODO_PULSO;
            for activo in ["USDT", "BTC"] {
                fx(&catalogo, activo, MARCA_INICIAL + 2 * seq, sello);
            }
            let mut leida = quieta.clone();
            if caso == Quieta::EventoPerdido {
                leida.activos[0].wallet_balance = Some(SALDO + TRADING);
                leida.total_margin_balance = Some(SALDO + TRADING + 9.9);
            }
            if caso != Quieta::SinLectura {
                let sesion = if caso == Quieta::OtraSesion { 2 } else { 1 };
                let lectura = async {
                    if caso == Quieta::CambioEnVuelo {
                        let marca = Some(MARCA_INICIAL + seq);
                        let mut activos = LecturaCartera::from(&quieta).activos;
                        activos.retain(|(activo, _)| activo == "USDT");
                        activos[0].1.marca_ms = marca;
                        let evento = EventoCartera {
                            tiempo_ms: marca,
                            activos,
                            posiciones: Vec::new(),
                        };
                        puente
                            .observar_cartera_stream(puente.era(), puente.socket(), &evento)
                            .unwrap();
                    }
                    Ok((leida, sello))
                };
                let llega = matches!(caso, Quieta::Comparada | Quieta::EventoPerdido);
                assert_eq!(
                    comparar_rest_f1(&puente, sesion, lectura, Pausa::PRIMER_FALLO).await,
                    llega
                );
            }
            // Entre la lectura y el pulso entra un precio nuevo: el índice llega cada segundo.
            let tic = Duration::from_millis(1);
            for activo in ["USDT", "BTC"] {
                fx(&catalogo, activo, MARCA_INICIAL + 2 * seq + 1, sello + tic);
            }
            pulso(&puente, &canal, &catalogo, sello + 2 * tic);
        }
        canal.sellar(|| sello + Duration::from_millis(3));
        let mut lineas = Vec::new();
        let estado = EstadoSombra::nuevo(|linea| lineas.push(linea), Some(arbol));
        assert!(escribir(estado, rx, detener).await);
        lineas.join("\n") + "\n"
    }
}
