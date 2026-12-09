use super::*;
use ::execution_engine::colateral_index::CatalogoColateral;
use std::collections::BTreeSet;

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
    ) {
        if self.sombra_f1.get().is_none() {
            return;
        }
        let mut e = self.estado();
        if self.vigente(&e, ticket.era).is_err()
            || e.sesion != ticket.sesion
            || e.socket != ticket.socket
            || e.socket_cerrado
            || Self::ticket_bajo(&e) != ticket
        {
            return;
        }
        self.publicar_sombra_f1(&mut e, || DatoCarteraF1::RestOperativa {
            lectura: LecturaCartera::from(cuenta),
            recibida,
            margen: cuenta.total_margin_balance,
        });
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
    ws_activos: BTreeSet<String>,
    ws_posiciones: BTreeSet<ClavePosicion>,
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
            self.ws_activos.clear();
            self.ws_posiciones.clear();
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
                self.ws_activos.clear();
                self.ws_posiciones.clear();
                self.rest = None;
            }
            DatoCarteraF1::Stream(evento) => {
                self.modelo
                    .cartera_aplicar_stream(&mut self.ws, &evento, false);
                for (activo, saldo) in evento.activos {
                    let marca = saldo.marca_ms.or(evento.tiempo_ms);
                    if marca.is_some()
                        && saldo.wallet_balance.is_some()
                        && self.ws.saldos_activo.get(&activo).is_some_and(|a| {
                            a.marca_ms == marca && a.wallet_balance == saldo.wallet_balance
                        })
                    {
                        self.ws_activos.insert(activo);
                    }
                }
                for p in evento.posiciones {
                    if p.cantidad == Some(0.0) {
                        self.ws_posiciones.remove(&p.clave);
                    } else if p.cantidad.is_some_and(f64::is_finite)
                        && p.upnl.is_some_and(f64::is_finite)
                        && self
                            .ws
                            .posiciones_cartera
                            .get(&p.clave)
                            .is_some_and(|fila| {
                                fila.marca_ms.is_some()
                                    && fila.cantidad == p.cantidad
                                    && fila.upnl == p.upnl
                            })
                    {
                        self.ws_posiciones.insert(p.clave);
                    }
                }
            }
            DatoCarteraF1::Semilla(lectura) => {
                PuenteCuenta::cartera_aplicar_rest(&mut self.ws, &lectura)
            }
            DatoCarteraF1::Restaura { lectura, .. } => {
                self.ilegible = false;
                PuenteCuenta::cartera_aplicar_rest(&mut self.ws, &lectura);
                self.ws.cartera_corte = false;
                self.ws_activos.clear();
                self.ws_posiciones.clear();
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

    pub fn rest_reconciliado(
        &mut self,
        catalogo: &CatalogoColateral,
    ) -> Option<(ObservacionCartera, Instant, Option<f64>)> {
        let rest = self.rest.as_mut()?;
        let revision = self.revision?;
        if !revision.mismo_enlace(rest.revision)
            || self.ws_activos.is_empty()
            || self.ilegible
            || self.ws.cartera_evidencia_incompleta
            || self.ws.cartera_corte
            || !self
                .ws
                .saldos_activo
                .iter()
                .all(|(n, saldo)| saldo.wallet_balance == Some(0.0) || self.ws_activos.contains(n))
            || !self
                .ws
                .posiciones_cartera
                .keys()
                .all(|p| self.ws_posiciones.contains(p))
            || !misma_revision(&self.ws, &rest.estado)
        {
            return None;
        }
        let recibida = rest.recibida;
        let obs =
            self.modelo
                .observacion_cartera_bajo_en(&mut rest.estado, catalogo, Some(recibida))?;
        obs.completa.then_some((obs, rest.recibida, rest.margen))
    }
}

fn misma_revision(ws: &Estado, rest: &Estado) -> bool {
    let saldos_coinciden = ws.saldos_activo.len() == rest.saldos_activo.len()
        && ws.saldos_activo.iter().all(|(activo, saldo)| {
            rest.saldos_activo.get(activo).is_some_and(|r| {
                saldo.marca_ms.is_some()
                    && saldo.marca_ms == r.marca_ms
                    && saldo.wallet_balance.is_some()
                    && saldo.wallet_balance == r.wallet_balance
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
