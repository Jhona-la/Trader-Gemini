//! CORR-A1 (N1 CODEX2 sobre DEMO-R `9397f4d74`, hallazgo A1; contrato del espia
//! `relevo_ab_20261120/contrato_espia_a1.md`): PLAN DE TRANSPORTES DEL PERFIL.
//!
//! Enumera, por familia, el destino efectivo (o la desactivacion con su motivo) de CADA
//! transporte que el host inicia para un perfil sellado. Cada fila sale de la MISMA funcion o
//! constante que usa el transporte al conectar (no de una tabla paralela):
//!
//! | familia | fuente del destino (la que usa el transporte) |
//! | --- | --- |
//! | feed USDⓈ-M `/public` y `/market` | `data_ingest::rutas_feed::urls_feed(ctx.host_feed(), ..)` (host y reconexion) |
//! | REST privado (ordenes, saldo, reconciliacion, listenKey, reloj NTP) | `ContextoSellado::base_rest` = `BinanceClient::get_base_url` del venue |
//! | WS privado (user data stream) | `ContextoSellado::base_ws_privado` |
//! | calentamiento | `god_engine_core::bootloader::warmup_klines_url` |
//! | clasificador y rotacion | `data_pipeline::dynamic_ranker::base_universo` |
//! | open interest del host | `ContextoSellado::base_rest` (`BINANCE_TESTNET_URL` / `BINANCE_BASE_URL`) |
//! | pollers omni (PAXG, funding, OI global) | `data_pipeline::omni_multiplexer::base_binance_publica` |
//! | terceros sin cuenta (macro Yahoo, sentimiento) | `omni_multiplexer::URL_MACRO_YAHOO`, `URL_SENTIMIENTO_FNG` |
//! | Spot REST y WS | `data_pipeline::spot_feed::decision_spot` (desactivado en Testnet) |
//!
//! El host consume la decision Spot de este mismo modulo ([`decision_spot_del_perfil`]); los
//! demas transportes reciben el venue sellado del contexto. Limite: es la enumeracion de las
//! decisiones que el host toma al iniciar cada familia, no un espia de sockets.

use crate::arranque_entorno::ContextoSellado;
use data_pipeline::spot_feed::DecisionSpot;

/// Familia de transporte del host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Familia {
    FeedPublico,
    FeedMercado,
    RestPrivado,
    RelojNtp,
    WsPrivado,
    Calentamiento,
    Clasificador,
    OpenInterest,
    OmniBinance,
    TerceroMacro,
    TerceroSentimiento,
    SpotRest,
    SpotWs,
}

impl Familia {
    /// Todas las familias que inicia el host (la prueba exige una fila por cada una).
    pub const TODAS: [Familia; 13] = [
        Familia::FeedPublico,
        Familia::FeedMercado,
        Familia::RestPrivado,
        Familia::RelojNtp,
        Familia::WsPrivado,
        Familia::Calentamiento,
        Familia::Clasificador,
        Familia::OpenInterest,
        Familia::OmniBinance,
        Familia::TerceroMacro,
        Familia::TerceroSentimiento,
        Familia::SpotRest,
        Familia::SpotWs,
    ];

    /// Un tercero no es un venue de trading ni tiene cuenta: no tiene version Testnet.
    pub fn es_tercero(self) -> bool {
        matches!(self, Familia::TerceroMacro | Familia::TerceroSentimiento)
    }
}

/// Lo que el host decide para una familia.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Se inicia contra esta URL (base o URL completa del primer intento).
    Iniciar { url: String },
    /// No se inicia; el motivo va al recibo.
    Desactivado { motivo: &'static str },
}

/// Una fila del plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transporte {
    pub familia: Familia,
    pub decision: Decision,
}

/// La decision Spot del perfil sellado: la que el host pasa a `start_spot_feed_sync`.
pub fn decision_spot_del_perfil(ctx: &ContextoSellado) -> DecisionSpot {
    data_pipeline::spot_feed::decision_spot(ctx.testnet())
}

/// El plan de transportes del perfil para estos simbolos (los del roster del arranque).
pub fn plan(ctx: &ContextoSellado, simbolos: &[String]) -> Vec<Transporte> {
    let iniciar = |familia, url: String| Transporte {
        familia,
        decision: Decision::Iniciar { url },
    };
    let mut filas = Vec::with_capacity(Familia::TODAS.len());
    match data_ingest::rutas_feed::urls_feed(ctx.host_feed(), simbolos) {
        Ok(u) => {
            filas.push(iniciar(Familia::FeedPublico, u.publica));
            filas.push(iniciar(Familia::FeedMercado, u.mercado));
        }
        Err(_) => {
            for f in [Familia::FeedPublico, Familia::FeedMercado] {
                filas.push(Transporte {
                    familia: f,
                    decision: Decision::Desactivado {
                        motivo: "FEED_SIN_URL: el host sale",
                    },
                });
            }
        }
    }
    let rest = ctx.base_rest();
    let privado = |familia, base: &str| {
        if ctx.papel() {
            Transporte {
                familia,
                decision: Decision::Desactivado {
                    motivo: "PAPEL_LOCAL",
                },
            }
        } else {
            iniciar(familia, base.to_string())
        }
    };
    filas.push(privado(Familia::RestPrivado, rest));
    filas.push(iniciar(Familia::RelojNtp, format!("{rest}/fapi/v1/time")));
    filas.push(privado(Familia::WsPrivado, ctx.base_ws_privado()));
    let primero = simbolos
        .first()
        .map(String::as_str)
        .unwrap_or("BTCUSDT")
        .to_uppercase();
    filas.push(iniciar(
        Familia::Calentamiento,
        god_engine_core::bootloader::warmup_klines_url(ctx.testnet(), &primero, 1000),
    ));
    filas.push(iniciar(
        Familia::Clasificador,
        data_pipeline::dynamic_ranker::base_universo(ctx.testnet()).to_string(),
    ));
    filas.push(iniciar(Familia::OpenInterest, rest.to_string()));
    filas.push(iniciar(
        Familia::OmniBinance,
        data_pipeline::omni_multiplexer::base_binance_publica(ctx.testnet()).to_string(),
    ));
    filas.push(iniciar(
        Familia::TerceroMacro,
        data_pipeline::omni_multiplexer::URL_MACRO_YAHOO.to_string(),
    ));
    filas.push(iniciar(
        Familia::TerceroSentimiento,
        data_pipeline::omni_multiplexer::URL_SENTIMIENTO_FNG.to_string(),
    ));
    match decision_spot_del_perfil(ctx) {
        DecisionSpot::Activo { rest: r, ws } => {
            // Los pares de spot que consulta `start_spot_feed_sync` (CL-123).
            let pares: Vec<String> = simbolos
                .iter()
                .map(|s| data_pipeline::spot_feed::par_spot(s).0)
                .collect();
            filas.push(iniciar(
                Familia::SpotRest,
                data_pipeline::spot_feed::url_rest_agrupada(&r, &pares),
            ));
            filas.push(iniciar(
                Familia::SpotWs,
                data_pipeline::spot_feed::url_ws_combinada(&ws, &pares),
            ));
        }
        DecisionSpot::Desactivado { motivo } => {
            filas.push(Transporte {
                familia: Familia::SpotRest,
                decision: Decision::Desactivado { motivo },
            });
            filas.push(Transporte {
                familia: Familia::SpotWs,
                decision: Decision::Desactivado { motivo },
            });
        }
    }
    filas
}
