//! Clasifica una observación F1 en el momento en que se toma.

use execution_engine::colateral_index::CatalogoColateral;
use execution_engine::puente_cuenta::ObservacionCartera;
use std::time::Instant;

pub(super) struct Enlaces {
    pub(super) privado_en_corte: bool,
    pub(super) mercado_en_corte: bool,
    pub(super) evidencia_incompleta: bool,
}

pub(super) struct PulsoF1 {
    completa: bool,
    otra: bool,
}

impl PulsoF1 {
    pub(super) fn clasificar(
        observacion: Option<&ObservacionCartera>,
        catalogo: &CatalogoColateral,
        sello: Instant,
        enlaces: Enlaces,
    ) -> Self {
        let falta_indice = observacion.is_some_and(|obs| {
            obs.activos.iter().any(|activo| {
                activo.valor_usdt.is_none()
                    && (activo.equity_nativa != 0.0
                        || (activo.activo != "USDT"
                            && catalogo
                                .valor_usdt_en(&activo.activo, activo.equity_nativa, sello)
                                .is_none()))
            })
        });
        let observacion_completa = observacion.is_some_and(|obs| obs.completa);
        let hay_corte = enlaces.privado_en_corte || enlaces.mercado_en_corte;
        let otra = observacion.is_none()
            || enlaces.evidencia_incompleta
            || (falta_indice && !enlaces.mercado_en_corte)
            || (!observacion_completa && !hay_corte);
        Self {
            completa: observacion_completa && !hay_corte && !otra,
            otra,
        }
    }

    pub(super) fn completa(&self) -> bool {
        self.completa
    }

    pub(super) fn campos(&self, seq: u64, mono: u64) -> String {
        let estado = if self.completa {
            "COMPLETA"
        } else {
            "INCOMPLETA"
        };
        let causa = if self.otra { " causa=otra" } else { "" };
        format!("seq={seq} mono={mono} estado={estado}{causa}")
    }
}
