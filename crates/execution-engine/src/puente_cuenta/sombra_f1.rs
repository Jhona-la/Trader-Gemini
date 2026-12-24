use super::*;
use ::execution_engine::colateral_index::CatalogoColateral;

#[derive(Clone, Copy)]
pub struct RevisionCarteraF1 {
    pub orden: u64,
    pub era: u64,
    pub socket: u64,
    pub sesion: u64,
    pub mono: Instant,
}

impl RevisionCarteraF1 {
    pub fn mismo_enlace(self, otra: Self) -> bool {
        (self.era, self.socket, self.sesion) == (otra.era, otra.socket, otra.sesion)
    }
}

pub enum DatoCarteraF1 {
    NuevaEra,
    Corte,
    Reabre,
    SinSocket,
    Ilegible,
    Stream(EventoCartera),
    Semilla(LecturaCartera),
    RestOperativa {
        lectura: LecturaCartera,
        recibida: Instant,
        margen: Option<f64>,
    },
    Restaura {
        lectura: LecturaCartera,
        completa: bool,
    },
}

pub struct CambioCarteraF1 {
    pub revision: RevisionCarteraF1,
    pub dato: DatoCarteraF1,
}

impl PuenteCuenta {
    /// El publicador debe ser no bloqueante y no llamar de vuelta al puente.
    pub fn vincular_sombra_f1(
        &self,
        publicar: impl Fn(CambioCarteraF1) + Send + Sync + 'static,
    ) -> bool {
        let _e = self.estado();
        self.sombra_f1.set(Box::new(publicar)).is_ok()
    }

    /// El callback se invoca bajo el mutex. Solo puede intentar encolar, sin
    /// esperar al consumidor ni reentrar en el puente.
    pub(super) fn publicar_sombra_f1(&self, e: &mut Estado, dato: impl FnOnce() -> DatoCarteraF1) {
        if let Some(publicar) = self.sombra_f1.get() {
            e.orden_sombra_f1 += 1;
            let revision = RevisionCarteraF1 {
                orden: e.orden_sombra_f1,
                era: e.era,
                socket: e.socket,
                sesion: e.sesion,
                mono: Instant::now(),
            };
            publicar(CambioCarteraF1 {
                revision,
                dato: dato(),
            });
        }
    }

    /// Conserva la identidad con la que se solicito la REST operativa.
    pub(crate) fn incorporar_rest_operativa_f1(
        &self,
        ticket: Ticket,
        cuenta: &::execution_engine::execution_evidence::CuentaCartera,
        recibida: Instant,
    ) -> bool {
        if self.sombra_f1.get().is_none() {
            return false;
        }
        let mut e = self.estado();
        if self.vigente(&e, ticket.era).is_err()
            || e.sesion != ticket.sesion
            || e.socket != ticket.socket
            || e.socket_cerrado
            || Self::ticket_bajo(&e) != ticket
        {
            return false;
        }
        self.publicar_sombra_f1(&mut e, || DatoCarteraF1::RestOperativa {
            lectura: LecturaCartera::from(cuenta),
            recibida,
            margen: cuenta.total_margin_balance,
        });
        true
    }
}

struct Rest {
    estado: Estado,
    revision: RevisionCarteraF1,
    recibida: Instant,
    margen: Option<f64>,
}

/// Estado exclusivo del consumidor. Las valoraciones y recorridos de mapas
/// no adquieren el mutex que publica saldo, posiciones y veto operativos.
#[derive(Default)]
pub struct LibroCarteraF1 {
    modelo: PuenteCuenta,
    ws: Estado,
    rest: Option<Rest>,
    revision: Option<RevisionCarteraF1>,
    /// Instante en que se instalo la base REST sobre la que corren los eventos del stream.
    base: Option<Instant>,
    ilegible: bool,
}

impl LibroCarteraF1 {
    pub fn aplicar(&mut self, cambio: CambioCarteraF1) -> bool {
        let rev = cambio.revision;
        if rev.orden != self.revision.map_or(1, |anterior| anterior.orden + 1) {
            return false;
        }
        if self
            .revision
            .is_none_or(|anterior| anterior.era != rev.era || anterior.sesion != rev.sesion)
        {
            self.ws = Estado {
                cartera_corte: true,
                ..Estado::default()
            };
            self.rest = None;
            self.base = None;
            self.ilegible = false;
        }
        self.revision = Some(rev);
        self.ws.era = rev.era;
        self.ws.socket = rev.socket;
        self.ws.sesion = rev.sesion;
        if matches!(&cambio.dato, DatoCarteraF1::Ilegible) {
            self.ilegible = true;
        }
        match cambio.dato {
            DatoCarteraF1::NuevaEra
            | DatoCarteraF1::Corte
            | DatoCarteraF1::Reabre
            | DatoCarteraF1::SinSocket
            | DatoCarteraF1::Ilegible => {
                self.ws.cartera_corte = true;
                self.base = None;
                self.rest = None;
            }
            DatoCarteraF1::Stream(evento) => {
                self.modelo
                    .cartera_aplicar_stream(&mut self.ws, &evento, false);
            }
            DatoCarteraF1::Semilla(lectura) => {
                PuenteCuenta::cartera_aplicar_rest(&mut self.ws, &lectura)
            }
            DatoCarteraF1::Restaura { lectura, .. } => {
                self.ilegible = false;
                PuenteCuenta::cartera_aplicar_rest(&mut self.ws, &lectura);
                self.ws.cartera_corte = false;
                self.base = Some(rev.mono);
            }
            DatoCarteraF1::RestOperativa {
                lectura,
                recibida,
                margen,
            } => {
                let mut estado = Estado {
                    era: rev.era,
                    sesion: rev.sesion,
                    socket: rev.socket,
                    ..Estado::default()
                };
                PuenteCuenta::cartera_aplicar_rest(&mut estado, &lectura);
                self.rest = Some(Rest {
                    estado,
                    revision: rev,
                    recibida,
                    margen,
                });
            }
        }
        true
    }

    pub fn revision(&self) -> Option<RevisionCarteraF1> {
        self.revision
    }

    pub fn posicion(&self, clave: &ClavePosicion) -> Option<f64> {
        self.ws
            .posiciones_cartera
            .get(clave)
            .and_then(|p| p.cantidad)
    }

    pub fn evidencia_incompleta(&self) -> bool {
        self.ilegible || self.ws.cartera_evidencia_incompleta
    }

    pub fn recibida_rest(&self) -> Option<Instant> {
        self.rest
            .as_ref()
            .filter(|r| r.margen.is_some())
            .map(|r| r.recibida)
    }

    /// La ultima lectura REST valorada con los precios del pulso, y el total del servidor. Se usa
    /// el pulso y no la recepcion porque el catalogo guarda una fila por simbolo: un precio que
    /// llega entre medias dejaria la lectura sin valorar. No depende del stream.
    pub fn rest_valorada(
        &mut self,
        catalogo: &CatalogoColateral,
        pulso: Instant,
    ) -> Option<(ObservacionCartera, Instant, Option<f64>)> {
        let rest = self.rest.as_mut()?;
        if !self.revision?.mismo_enlace(rest.revision) {
            return None;
        }
        let obs =
            self.modelo
                .observacion_cartera_bajo_en(&mut rest.estado, catalogo, Some(pulso))?;
        obs.completa.then_some((obs, rest.recibida, rest.margen))
    }

    /// El estado del stream y la ultima REST describen la misma revision de la cuenta. La lectura
    /// debe ser posterior a la base: comparar la base consigo misma no probaria nada. Un activo
    /// sin eventos vale lo que valia en la base, y la lectura nueva lo comprueba.
    pub fn stream_coincide(&self) -> bool {
        !self.ilegible
            && !self.ws.cartera_evidencia_incompleta
            && !self.ws.cartera_corte
            && self.rest.as_ref().is_some_and(|rest| {
                self.base.is_some_and(|base| rest.recibida > base)
                    && misma_revision(&self.ws, &rest.estado)
            })
    }
}

fn misma_revision(ws: &Estado, rest: &Estado) -> bool {
    let saldos_coinciden = ws.saldos_activo.len() == rest.saldos_activo.len()
        && ws.saldos_activo.iter().all(|(activo, saldo)| {
            rest.saldos_activo.get(activo).is_some_and(|r| {
                // Binance da updateTime=0, sin marca, a un activo que nunca tuvo saldo.
                saldo.wallet_balance == r.wallet_balance
                    && (saldo.wallet_balance == Some(0.0)
                        || saldo.wallet_balance.is_some()
                            && saldo.marca_ms.is_some()
                            && saldo.marca_ms == r.marca_ms)
            })
        });
    saldos_coinciden
        && ws.posiciones_cartera.len() == rest.posiciones_cartera.len()
        && ws.posiciones_cartera.iter().all(|(clave, p)| {
            rest.posiciones_cartera.get(clave).is_some_and(|r| {
                p.marca_ms.is_some()
                    && p.marca_ms == r.marca_ms
                    && p.cantidad == r.cantidad
                    && p.margin_asset == r.margin_asset
                    && p.upnl == r.upnl
            })
        })
}
