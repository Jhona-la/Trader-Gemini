//! CAPITAL-UNICO V3 (dictamen de Codex QRA, P1.2 y P1.3) — resincronización
//! REST del puente de la cuenta FUERA del lazo del sistema inmune.
//!
//! En 1757709c4 el inmune esperaba `/fapi/v2/account` dentro de su ciclo:
//! un GET lento retrasaba la evaluación del capital y de la latencia, y con
//! ella los cierres. Ahora el host corre esta pasada en su propia tarea; el
//! inmune sólo lee el puente (un mutex, sin E/S).
//!
//! Una pasada: ticket de la era vigente → GET con tope de tiempo → lectura al
//! puente (frescura por componente) → `publicar` bajo el mutex del puente si
//! la era sigue vigente. Un fallo (GET, tope, rechazo) no cambia el puente:
//! sigue vetando entradas y el host reintenta con [`Pausa`].

use crate::colateral_index::{CatalogoColateral, PrecioColateral};
use crate::execution_evidence::CuentaCartera;
use crate::puente_cuenta::{
    LecturaCartera, LecturaCuenta, MargenRestV5, Observacion, PuenteCuenta, Ticket,
};
use std::future::Future;
use std::time::{Duration, Instant};

/// Una pasada de resincronización. `Err` con el motivo; el puente sólo cambia
/// si la lectura se acepta.
///
/// V4E (P1-c, INV-6): `sesion` es la generación del `SessionToken` del OMS del
/// que sale el ejecutor que hace el GET (`lectura`). El puente rechaza la
/// lectura si no es la sesión de la era vigente, aunque el ticket se haya
/// tomado después de un cambio de era. El saldo dimensionable y el veto los
/// publica el publicador del puente; `publicar` sólo recibe la observación.
pub async fn resincronizar_una_vez<F>(
    puente: &PuenteCuenta,
    sesion: u64,
    lectura: F,
    tope: Duration,
    publicar: impl FnOnce(&Observacion),
) -> Result<Observacion, String>
where
    F: Future<Output = Result<LecturaCuenta, String>>,
{
    let ticket = puente.ticket();
    let l = match tokio::time::timeout(tope, lectura).await {
        Ok(Ok(l)) => l,
        Ok(Err(e)) => return Err(format!("GET fallido: {e}")),
        Err(_) => return Err(format!("GET sin respuesta en {} ms", tope.as_millis())),
    };
    // El cero explícito de 3a también entra: es el plano de seguridad.
    // V4B: el motivo sale con la fuente y la marca del saldo (REST no trae E).
    let obs = puente.observar_rest_de_sesion(ticket, sesion, &l).map_err(|e| {
        let t = l.tiempo_saldo_ms.map_or_else(|| "N/D".to_string(), |t| t.to_string());
        format!("fuente=rest T={t} E=N/D motivo={}: {e}", e.motivo())
    })?;
    // Se publica lo VIGENTE bajo el mutex (un evento pudo llegar en medio).
    puente
        .con_era_vigente(ticket.era(), |vigente| publicar(&vigente.unwrap_or(obs)))
        .ok_or_else(|| "la era cambió durante la lectura".to_string())?;
    Ok(obs)
}

/// CARTERA-2b (F1 sombra): resincronización ACOPLADA de la cartera tras un
/// corte del stream privado ([`PuenteCuenta::perdida_socket`] /
/// [`PuenteCuenta::abrir_socket`]). Orden fijo: primero `GET
/// /fapi/v2/account` (la lectura de hoy, parseada completa con
/// [`crate::execution_evidence::parse_account_cartera`]) y DESPUÉS, sólo si
/// el catálogo no trae precio fresco de algún activo con saldo (el WS
/// `!assetIndex@arr` no lo cubre), `GET /fapi/v1/assetIndex` una sola vez
/// por llamada. La futura de índice no consultada no gasta peso IP (peso 10
/// sin símbolo, `binance_gateway.rs` tabla de pesos; la cuenta la hace el
/// cupo `Tramo::Lectura` del ejecutor, no hay contador aparte aquí).
///
/// REGLAS DURAS: la aceptación USDT de hoy no cambia ni espera al
/// assetIndex (esta función sólo repara la sombra); un fallo o un 429 del
/// assetIndex devuelve `Err` y la cartera sigue INCOMPLETA; el ticket se
/// toma al entrar y debe ser POSTERIOR al socket nuevo (uno previo se
/// rechaza con `OtroSocket` dentro de
/// [`PuenteCuenta::aceptar_cartera_rest`]). Sólo con ticket válido y precio
/// fresco de todos los activos con saldo la cartera vuelve a COMPLETA.
pub async fn resincronizar_cartera_una_vez<F, G>(
    puente: &PuenteCuenta,
    sesion: u64,
    lectura_cuenta: F,
    lectura_index: Option<G>,
    catalogo: &mut CatalogoColateral,
    tope: Duration,
) -> Result<(), String>
where
    F: Future<Output = Result<CuentaCartera, String>>,
    G: Future<Output = Result<Vec<PrecioColateral>, String>>,
{
    resincronizar_cartera(
        puente,
        sesion,
        lectura_cuenta,
        lectura_index,
        catalogo,
        tope,
        false,
    )
    .await
}

/// El puente valida el ticket original al guardar y al consumir el respaldo V5.
pub async fn resincronizar_cartera_v5<F, G>(
    puente: &PuenteCuenta,
    sesion: u64,
    lectura_cuenta: F,
    lectura_index: Option<G>,
    catalogo: &mut CatalogoColateral,
    tope: Duration,
) -> Result<(), String>
where
    F: Future<Output = Result<CuentaCartera, String>>,
    G: Future<Output = Result<Vec<PrecioColateral>, String>>,
{
    resincronizar_cartera(
        puente,
        sesion,
        lectura_cuenta,
        lectura_index,
        catalogo,
        tope,
        true,
    )
    .await
}

async fn resincronizar_cartera<F, G>(
    puente: &PuenteCuenta,
    sesion: u64,
    lectura_cuenta: F,
    lectura_index: Option<G>,
    catalogo: &mut CatalogoColateral,
    tope: Duration,
    v5: bool,
) -> Result<(), String>
where
    F: Future<Output = Result<CuentaCartera, String>>,
    G: Future<Output = Result<Vec<PrecioColateral>, String>>,
{
    let (ticket, orden) = if v5 {
        let (ticket, orden) = puente.iniciar_rest_cartera_v5();
        (ticket, Some(orden))
    } else {
        (puente.ticket(), None)
    };
    let cuenta = match tokio::time::timeout(tope, lectura_cuenta).await {
        Ok(Ok(c)) => c,
        Ok(Err(e)) => return Err(format!("GET account fallido: {e}")),
        Err(_) => {
            return Err(format!(
                "GET account sin respuesta en {} ms",
                tope.as_millis()
            ))
        }
    };
    // La respuesta de cuenta se ordena antes de esperar el indice. Puede
    // revocar el respaldo aunque el indice no responda o se complete despues.
    if let Some(orden) = orden {
        if !puente.guardar_margen_rest_v5(orden, evidencia_margen_v5(ticket, sesion, &cuenta)) {
            return Err("lectura cartera rechazada: respuesta REST fuera de orden o sesion".into());
        }
    }
    let lectura = LecturaCartera::from(&cuenta);
    // Activos que necesitan precio fresco: los que tienen saldo (wb != 0;
    // wb ausente se trata como con saldo, por conservador) y los que son
    // margen de una posición abierta.
    let mut necesarios: Vec<String> = Vec::new();
    for (activo, fila) in &lectura.activos {
        let con_saldo = !matches!(fila.wallet_balance, Some(w) if w == 0.0);
        let margen_posicion = lectura.posiciones.as_ref().is_some_and(|ps| {
            ps.iter().any(|p| {
                p.cantidad != Some(0.0)
                    && (p.margin_asset.as_deref() == Some(activo.as_str())
                        || (p.margin_asset.is_none()
                            && crate::puente_cuenta::margen_en_activo(&p.clave.0, None, activo)))
            })
        });
        if (con_saldo || margen_posicion) && !necesarios.contains(activo) {
            necesarios.push(activo.clone());
        }
    }
    let wb_de = |activo: &str| -> f64 {
        lectura
            .activos
            .iter()
            .find(|(a, _)| a == activo)
            .and_then(|(_, f)| f.wallet_balance)
            .unwrap_or(1.0)
    };
    let falta_precio = |cat: &CatalogoColateral| -> bool {
        necesarios.iter().any(|activo| {
            let signo = if wb_de(activo) < 0.0 { -1.0 } else { 1.0 };
            cat.valor_usdt(activo, signo).is_none()
        })
    };
    if falta_precio(catalogo) {
        let Some(fut) = lectura_index else {
            return Err("assetIndex necesario y no provisto".into());
        };
        let filas = match tokio::time::timeout(tope, fut).await {
            Ok(Ok(f)) => f,
            Ok(Err(e)) => return Err(format!("GET assetIndex fallido: {e}")),
            Err(_) => {
                return Err(format!(
                    "GET assetIndex sin respuesta en {} ms",
                    tope.as_millis()
                ));
            }
        };
        for fila in filas {
            catalogo.insertar(fila);
        }
    }
    // Sólo con precio fresco de todos los necesarios la cartera puede
    // volver a COMPLETA; si falta, se deja INCOMPLETA (nunca un 0).
    if falta_precio(catalogo) {
        return Err("assetIndex no cubrió todos los activos con saldo".into());
    }
    let aceptada = match orden {
        Some(orden) => puente.aceptar_cartera_rest_con_orden(ticket, sesion, &lectura, Some(orden)),
        None => puente.aceptar_cartera_rest(ticket, sesion, &lectura),
    };
    aceptada.map_err(|e| format!("lectura cartera rechazada: {e}"))
}

fn evidencia_margen_v5(ticket: Ticket, sesion: u64, cuenta: &CuentaCartera) -> MargenRestV5 {
    let marca_ms = cuenta
        .activos
        .iter()
        .filter_map(|a| a.update_time)
        .chain(
            cuenta
                .posiciones
                .iter()
                .flatten()
                .filter_map(|p| p.update_time),
        )
        .max()
        .unwrap_or_default();
    MargenRestV5 {
        ticket,
        sesion,
        total_usd: (marca_ms > 0)
            .then(|| total_multiactivo_usd(cuenta))
            .flatten(),
        marca_ms,
        recibido: Instant::now(),
    }
}

fn total_multiactivo_usd(cuenta: &CuentaCartera) -> Option<f64> {
    // Se normaliza el total agregado en USD con USDTUSD al consumirlo.
    let total_usd = cuenta.total_margin_balance.filter(|v| v.is_finite())?;
    let posiciones = cuenta.posiciones.as_ref()?;
    let mut activos = std::collections::HashSet::new();
    if cuenta.multi_assets_margin != Some(true)
        || cuenta.activos.is_empty()
        || cuenta.activos.iter().any(|a| {
            a.activo.is_empty()
                || !activos.insert(a.activo.to_ascii_uppercase())
                || !a.wallet_balance.is_some_and(f64::is_finite)
        })
        || posiciones.iter().any(|p| {
            p.simbolo.is_empty()
                || !p.position_amt.is_some_and(f64::is_finite)
                || (p.position_amt != Some(0.0) && !p.unrealized_profit.is_some_and(f64::is_finite))
        })
    {
        return None;
    }
    Some(total_usd)
}

/// Espera entre pasadas: 1 s en reposo; tras un fallo 5 s, doblando hasta 30 s.
#[derive(Debug, Clone)]
pub struct Pausa {
    actual: Duration,
}

impl Pausa {
    pub const REPOSO: Duration = Duration::from_secs(1);
    pub const PRIMER_FALLO: Duration = Duration::from_secs(5);
    pub const MAXIMA: Duration = Duration::from_secs(30);

    pub fn nueva() -> Self {
        Self { actual: Self::REPOSO }
    }

    pub fn actual(&self) -> Duration {
        self.actual
    }

    pub fn exito(&mut self) {
        self.actual = Self::REPOSO;
    }

    pub fn fallo(&mut self) {
        self.actual = if self.actual < Self::PRIMER_FALLO {
            Self::PRIMER_FALLO
        } else {
            (self.actual * 2).min(Self::MAXIMA)
        };
    }
}

#[cfg(test)]
mod cartera2b_tests {
    use super::*;
    use crate::colateral_index::OrigenPrecio;
    use crate::execution_evidence::parse_account_cartera;
    use crate::puente_cuenta::Rechazo;
    use std::time::Instant;

    fn precio_ws(simbolo: &str, activo: &str, index: f64, marca: u64) -> PrecioColateral {
        PrecioColateral {
            simbolo: simbolo.to_string(),
            activo: activo.to_string(),
            index,
            bid_buffer: 0.0,
            ask_buffer: 0.0,
            bid_rate: index,
            ask_rate: index,
            marca_exchange_ms: marca,
            recibido_mono: Instant::now(),
            origen: OrigenPrecio::Mercado,
        }
    }

    fn catalogo_con_pares() -> CatalogoColateral {
        let mut c =
            CatalogoColateral::con_ventanas(Duration::from_secs(60), Duration::from_secs(30));
        c.insertar(precio_ws("BTCUSD", "BTC", 50_000.0, 1));
        c.insertar(precio_ws("USDTUSD", "USDT", 1.0, 1));
        c
    }

    fn cuenta_json(usdt: &str, btc: &str) -> String {
        format!(
            r#"{{"assets":[{{"asset":"USDT","walletBalance":"{usdt}","marginAvailable":"{usdt}","updateTime":1700000000100}},{{"asset":"BTC","walletBalance":"{btc}","updateTime":1700000000100}}],"positions":[],"multiAssetsMargin":true}}"#
        )
    }

    /// Subcaso 3a de (G): pérdida del socket privado + socket nuevo -> la
    /// cartera queda INCOMPLETA con su techo; un ticket previo al socket
    /// nuevo se rechaza (OtroSocket); la lectura acoplada aceptada repara
    /// un B[] perdido durante el corte y vuelve COMPLETA; con el assetIndex
    /// fallando sigue INCOMPLETA y el capital USDT es bit a bit el mismo.
    #[test]
    fn cartera4b_r3_margen_toma_la_marca_de_posicion_y_valida_sus_unidades() {
        let puente = PuenteCuenta::new();
        let ticket = puente.ticket();
        let mut cuenta = parse_account_cartera(
            r#"{"assets":[{"asset":"USDT","walletBalance":"100","updateTime":10}],"positions":[{"symbol":"BTCUSDT","positionAmt":"1","unrealizedProfit":"2","updateTime":11}],"totalMarginBalance":"102","multiAssetsMargin":true}"#,
        ).expect("cuenta multiactivo del fixture");
        let muestra = |cuenta: &CuentaCartera| evidencia_margen_v5(ticket, ticket.sesion(), cuenta);
        assert_eq!(muestra(&cuenta).marca_ms, 11);
        assert_eq!(muestra(&cuenta).total_usd, Some(102.0));

        let mut duplicada = cuenta.activos[0].clone();
        duplicada.activo.make_ascii_lowercase();
        cuenta.activos.push(duplicada);
        assert_eq!(muestra(&cuenta).total_usd, None);
        let _ = cuenta.activos.pop();

        let posiciones = cuenta.posiciones.as_mut().unwrap();
        posiciones[0].position_amt = Some(f64::NAN);
        assert_eq!(muestra(&cuenta).total_usd, None);
        let posiciones = cuenta.posiciones.as_mut().unwrap();
        posiciones[0].position_amt = Some(1.0);
        posiciones[0].unrealized_profit = Some(f64::INFINITY);
        assert_eq!(muestra(&cuenta).total_usd, None);

        cuenta.posiciones = None;
        cuenta.activos[0].update_time = None;
        let sin_marca = muestra(&cuenta);
        assert_eq!(sin_marca.marca_ms, 0);
        assert_eq!(sin_marca.total_usd, None);
    }

    #[tokio::test]
    async fn cartera_reconexion_privada_y_asset_index_contract() {
        let p = PuenteCuenta::new();
        let era = p.ticket().era();
        let sesion = p.ticket().sesion();
        let cat = catalogo_con_pares();
        let mut cat_idx =
            CatalogoColateral::con_ventanas(Duration::from_secs(60), Duration::from_secs(30));

        // Cartera inicial completa y equity USDT de referencia.
        let c0 = parse_account_cartera(&cuenta_json("1000", "0.5")).expect("cuenta");
        p.observar_cartera_rest(&LecturaCartera::from(&c0));
        let o0 = p.observacion_cartera(&cat).expect("obs");
        assert!(o0.completa);
        let techo = o0.equity.expect("equity");
        let ops = crate::execution_evidence::parse_account_lectura(
            r#"{"assets":[{"asset":"USDT","walletBalance":"1000","updateTime":1700000000000}],"positions":[],"totalWalletBalance":"1000","multiAssetsMargin":false}"#,
        )
        .expect("lectura ops")
        .1;
        let e_usdt = p.observar_rest(p.ticket(), &ops).expect("rest ops").equity;

        // Pérdida y socket nuevo: la cartera pasa a INCOMPLETA con techo.
        p.perdida_socket(era).expect("perdida");
        let t_viejo = p.ticket(); // tomado durante el corte, previo al socket nuevo
        p.abrir_socket(era).expect("abrir");
        let obs = p.observacion_cartera(&cat).expect("obs");
        assert!(
            !obs.completa,
            "tras el corte la cartera no puede estar completa"
        );
        assert_eq!(obs.techo, Some(techo));
        assert!(p.cartera_necesita_resincronizar());

        // Un ticket previo al socket nuevo se rechaza.
        let c1 = parse_account_cartera(&cuenta_json("900", "0.5")).expect("cuenta");
        let l1 = LecturaCartera::from(&c1);
        assert!(matches!(
            p.aceptar_cartera_rest(t_viejo, sesion, &l1),
            Err(Rechazo::OtroSocket { .. })
        ));

        // assetIndex fallando (429): la cartera sigue INCOMPLETA aunque el
        // catálogo WS tenga precios frescos.
        let r = resincronizar_cartera_una_vez(
            &p,
            sesion,
            std::future::ready(Ok(c1.clone())),
            Some(std::future::ready(Err("429 too many requests".to_string()))),
            &mut cat_idx,
            Duration::from_secs(5),
        )
        .await;
        assert!(r.is_err(), "assetIndex fallando debe dar Err: {r:?}");
        assert!(!p.observacion_cartera(&cat).expect("obs").completa);
        assert!(p.cartera_necesita_resincronizar());

        // Lectura acoplada aceptada con precios REST frescos: repara el
        // B[] perdido durante el corte (USDT 1000 -> 900) y vuelve COMPLETA.
        let filas = vec![
            precio_ws("BTCUSD", "BTC", 50_000.0, 2),
            precio_ws("USDTUSD", "USDT", 1.0, 2),
        ];
        let r = resincronizar_cartera_una_vez(
            &p,
            sesion,
            std::future::ready(Ok(c1.clone())),
            Some(std::future::ready(Ok(filas))),
            &mut cat_idx,
            Duration::from_secs(5),
        )
        .await;
        assert!(r.is_ok(), "resinc acoplada: {r:?}");
        let obs = p.observacion_cartera(&cat_idx).expect("obs");
        assert!(
            obs.completa,
            "la lectura acoplada debe devolverla a COMPLETA"
        );
        let usdt = obs
            .activos
            .iter()
            .find(|a| a.activo == "USDT")
            .expect("USDT");
        assert!(
            (usdt.saldo - 900.0).abs() <= 1e-9,
            "B[] perdido no reparado: {}",
            usdt.saldo
        );
        assert!(!p.cartera_necesita_resincronizar());

        // El capital USDT publicado es bit a bit el mismo que sin cartera.
        let e_usdt_despues = p.observacion().map(|o| o.equity);
        assert_eq!(e_usdt_despues.map(|e| e.to_bits()), Some(e_usdt.to_bits()));
    }

    #[tokio::test]
    async fn kill2_cartera_sombra_lenta_no_demora_resinc_usdt() {
        let puente = PuenteCuenta::new();
        let era = puente.era();
        let sesion = puente.ticket().sesion();
        assert!(puente.perdida_socket(era).is_ok());
        assert!(puente.abrir_socket(era).is_ok());
        let cuerpo = cuenta_json("900", "0.5");
        let cartera = parse_account_cartera(&cuerpo).expect("fixture cartera");
        let operativa = crate::execution_evidence::parse_account_lectura(
            r#"{"assets":[{"asset":"USDT","walletBalance":"900","updateTime":1700000000100}],"positions":[],"totalWalletBalance":"900","multiAssetsMargin":false}"#,
        ).expect("fixture USDT").1;
        let (inicio_tx, inicio_rx) = tokio::sync::oneshot::channel();
        let (fin_tx, fin_rx) = tokio::sync::oneshot::channel();
        let mut catalogo = CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(0.0),
            Pausa::MAXIMA,
        );
        let sombra = resincronizar_cartera_una_vez(
            &puente,
            sesion,
            std::future::ready(Ok(cartera)),
            Some(async {
                let _ = inicio_tx.send(());
                let _ = fin_rx.await;
                Err("indice sin respuesta".to_string())
            }),
            &mut catalogo,
            Pausa::PRIMER_FALLO,
        );
        let operativo = async {
            assert!(inicio_rx.await.is_ok());
            let obs = resincronizar_una_vez(
                &puente,
                sesion,
                std::future::ready(Ok(operativa)),
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .expect("USDT aceptado mientras el indice sigue pendiente");
            assert_eq!(obs.saldo, 900.0);
            assert!(!puente.necesita_resincronizar());
            assert!(puente.cartera_necesita_resincronizar());
            let _ = fin_tx.send(());
        };
        let (resultado, ()) = tokio::join!(sombra, operativo);
        assert!(resultado.is_err());
        let mut pausa_sombra = Pausa::nueva();
        let pausa_usdt = Pausa::nueva();
        pausa_sombra.fallo();
        assert_eq!(pausa_sombra.actual(), Pausa::PRIMER_FALLO);
        assert_eq!(pausa_usdt.actual(), Pausa::REPOSO);
    }

    /// Con precios frescos ya en el catálogo (WS !assetIndex@arr), la
    /// lectura acoplada NO pide el assetIndex REST (futura None).
    #[tokio::test]
    async fn cartera_resinc_no_pide_index_si_ws_fresco() {
        let p = PuenteCuenta::new();
        let era = p.ticket().era();
        let sesion = p.ticket().sesion();
        let mut cat = catalogo_con_pares();
        let c0 = parse_account_cartera(&cuenta_json("1000", "0.5")).expect("cuenta");
        p.observar_cartera_rest(&LecturaCartera::from(&c0));
        assert!(p.observacion_cartera(&cat).expect("obs").completa);
        p.perdida_socket(era).expect("perdida");
        p.abrir_socket(era).expect("abrir");
        let c1 = parse_account_cartera(&cuenta_json("900", "0.5")).expect("cuenta");
        // lectura_index = None: si hiciera falta, daría Err. Con precios
        // frescos del WS no hace falta.
        let r = resincronizar_cartera_una_vez(
            &p,
            sesion,
            std::future::ready(Ok(c1)),
            None::<std::future::Ready<Result<Vec<PrecioColateral>, String>>>,
            &mut cat,
            Duration::from_secs(5),
        )
        .await;
        assert!(r.is_ok(), "sin necesidad de index debe aceptar: {r:?}");
        assert!(p.observacion_cartera(&cat).expect("obs").completa);
    }
}
