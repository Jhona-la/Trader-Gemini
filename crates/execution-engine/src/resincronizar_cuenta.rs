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
    LecturaCartera, LecturaCuenta, MargenRestV5, Observacion, ObservacionCartera, PuenteCuenta,
    Ticket,
};
use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::sync::{Mutex, MutexGuard};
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

/// La evidencia lleva el sello de la aceptación del mismo GET operativo.
pub struct CuentaAdmitidaF1 {
    sello: Ticket,
    cuenta: CuentaCartera,
    recibido: Instant,
}

impl CuentaAdmitidaF1 {
    pub fn sello(&self) -> Ticket {
        self.sello
    }
}

pub async fn resincronizar_una_vez_f1<F>(
    puente: &PuenteCuenta,
    sesion: u64,
    lectura: F,
    tope: Duration,
    publicar: impl FnOnce(&Observacion),
) -> Result<(Observacion, Option<CuentaAdmitidaF1>), String>
where
    F: Future<Output = Result<(LecturaCuenta, Option<CuentaCartera>, Instant), String>>,
{
    resincronizar_una_vez_f1_con_ticket(puente, puente.ticket(), sesion, lectura, tope, publicar)
        .await
}

/// Ejecuta el plan F1 con el ticket fijado al decidir que hacía falta el GET.
pub async fn resincronizar_una_vez_f1_con_ticket<F>(
    puente: &PuenteCuenta,
    ticket: Ticket,
    sesion: u64,
    lectura: F,
    tope: Duration,
    publicar: impl FnOnce(&Observacion),
) -> Result<(Observacion, Option<CuentaAdmitidaF1>), String>
where
    F: Future<Output = Result<(LecturaCuenta, Option<CuentaCartera>, Instant), String>>,
{
    let fallo = |error| {
        puente.interrumpir_recuperacion_margen(ticket.era());
        error
    };
    let (l, cuenta, recibido) = match tokio::time::timeout(tope, lectura).await {
        Ok(Ok(l)) => l,
        Ok(Err(e)) => return Err(fallo(format!("GET fallido: {e}"))),
        Err(_) => {
            return Err(fallo(format!(
                "GET sin respuesta en {} ms",
                tope.as_millis()
            )))
        }
    };
    // El cero explícito de 3a también entra: es el plano de seguridad.
    // V4B: el motivo sale con la fuente y la marca del saldo (REST no trae E).
    let cuerpo_f1_completo = cuenta
        .as_ref()
        .is_some_and(|cuenta| exposicion_f1(&LecturaCartera::from(cuenta)).is_some());
    // Conserva las anclas literales de capital_v4d/v4e/v4f.
    #[rustfmt::skip]
    let (obs, sello) = puente.observar_rest_de_sesion_con_ticket(
        ticket, sesion, &l, cuerpo_f1_completo,
        cuenta.as_ref().is_some_and(|c| c.margen_holgado),
    ).map_err(|e| {
        let t = l.tiempo_saldo_ms.map_or_else(|| "N/D".to_string(), |t| t.to_string());
        fallo(format!("fuente=rest T={t} E=N/D motivo={}: {e}", e.motivo()))
    })?;
    // Se publica lo VIGENTE bajo el mutex (un evento pudo llegar en medio).
    puente
        .con_era_vigente(ticket.era(), |vigente| publicar(&vigente.unwrap_or(obs)))
        .ok_or_else(|| "la era cambió durante la lectura".to_string())?;
    let evidencia = sello.zip(cuenta).map(|(sello, cuenta)| CuentaAdmitidaF1 {
        sello,
        cuenta,
        recibido,
    });
    if let Some(evidencia) = evidencia.as_ref() {
        puente.incorporar_rest_operativa_f1(evidencia.sello, &evidencia.cuenta, evidencia.recibido);
    }
    Ok((obs, evidencia))
}

/// Lectura REST sólo para comparar en F1. Llega a la sombra y no toca saldo, veto ni pausas.
/// `false` si no llegó: GET fallido, otra sesión, o la cuenta cambió durante el GET y el ticket
/// ya no coincide.
pub async fn comparar_rest_f1<F>(
    puente: &PuenteCuenta,
    sesion: u64,
    lectura: F,
    tope: Duration,
) -> bool
where
    F: Future<Output = Result<(CuentaCartera, Instant), String>>,
{
    let ticket = puente.ticket();
    // Una resincronización pendiente va primero: su lectura no espera a esta.
    if ticket.sesion() != sesion || puente.plan_rest_f1(sesion, None).is_some() {
        return false;
    }
    match tokio::time::timeout(tope, lectura).await {
        Ok(Ok((cuenta, recibida))) => {
            puente.incorporar_rest_operativa_f1(ticket, &cuenta, recibida)
        }
        _ => false,
    }
}

pub struct RestauracionF1 {
    pub observacion: Option<ObservacionCartera>,
    pub ticket: Ticket,
    pub marca_indice_ms: Option<u64>,
    pub margen: Option<f64>,
}

/// Valida B y P antes de pedir FX. Los ceros con posición conservan la
/// dependencia de índice aunque la suma nativa sea cero.
fn exposicion_f1(lectura: &LecturaCartera) -> Option<BTreeMap<&str, (f64, bool)>> {
    let mut exposicion = BTreeMap::new();
    for (activo, fila) in &lectura.activos {
        let wallet = fila.wallet_balance.filter(|w| w.is_finite())?;
        if activo.is_empty()
            || exposicion
                .insert(activo.as_str(), (wallet, wallet != 0.0))
                .is_some()
        {
            return None;
        }
    }
    if exposicion.is_empty() {
        return None;
    }
    let mut vistas = HashSet::new();
    for fila in lectura.posiciones.as_ref()? {
        if fila.clave.0.is_empty() || !vistas.insert(&fila.clave) {
            return None;
        }
        if fila.cantidad.filter(|v| v.is_finite())? == 0.0 {
            continue;
        }
        let upnl = fila.upnl.filter(|v| v.is_finite())?;
        let mut margenes = exposicion.iter_mut().filter(|(activo, _)| {
            crate::puente_cuenta::margen_en_activo(
                &fila.clave.0,
                fila.margin_asset.as_deref(),
                activo,
            )
        });
        let (_, (saldo, necesita_fx)) = margenes.next()?;
        if margenes.next().is_some() {
            return None;
        }
        *saldo += upnl;
        if !saldo.is_finite() {
            return None;
        }
        *necesita_fx = true;
    }
    Some(exposicion)
}

fn cubre_f1(
    exposicion: &BTreeMap<&str, (f64, bool)>,
    catalogo: &CatalogoColateral,
    ahora: Instant,
) -> bool {
    exposicion
        .iter()
        .try_fold(0.0, |suma, (activo, (nativo, necesario))| {
            if !*necesario {
                return Some(suma);
            }
            let valor = catalogo.valor_usdt_en(activo, *nativo, ahora)?;
            let total = suma + valor;
            total.is_finite().then_some(total)
        })
        .is_some()
}

/// Consume un candidato admitido. La única futura de red aquí es el índice.
pub async fn rescatar_cartera_f1<G>(
    puente: &PuenteCuenta,
    evidencia: &CuentaAdmitidaF1,
    catalogo: &Mutex<CatalogoColateral>,
    lectura_index: G,
    tope: Duration,
    sigue_host: impl Fn() -> bool,
    publicar_margen: impl FnOnce(Option<f64>),
) -> Result<RestauracionF1, String>
where
    G: Future<Output = Result<Vec<PrecioColateral>, String>>,
{
    let lectura = LecturaCartera::from(&evidencia.cuenta);
    let exposicion = exposicion_f1(&lectura).ok_or("evidencia B/P incompleta")?;
    let vigente_en = |ahora: Instant| {
        sigue_host()
            && ahora
                .checked_duration_since(evidencia.recibido)
                .is_some_and(|edad| edad <= Pausa::MAXIMA)
    };
    if !vigente_en(Instant::now()) || !puente.admite_candidato_rest_f1(evidencia.sello, &lectura) {
        return Err("sello F1 superado antes del índice".into());
    }
    // Los locks se toman en orden catálogo -> puente. El relevo y la
    // revisión se comprueban en el mismo paso que escribe B/P e índice.
    let confirmar = |mut actual: MutexGuard<'_, CatalogoColateral>,
                     filas: Option<Vec<PrecioColateral>>,
                     ahora: Instant| {
        let con_rest = filas.map(|filas| {
            let mut candidato = actual.clone();
            for fila in filas {
                if fila.origen == crate::colateral_index::OrigenPrecio::Rest {
                    candidato.insertar(fila);
                }
            }
            candidato
        });
        if !cubre_f1(&exposicion, con_rest.as_ref().unwrap_or(&actual), ahora) {
            return Err("índice incompleto para el cuerpo admitido".into());
        }
        let margen = evidencia.cuenta.total_margin_balance;
        let (observacion, ticket) = puente
            .aceptar_candidato_rest_f1(
                evidencia.sello,
                &lectura,
                &mut actual,
                con_rest,
                ahora,
                || vigente_en(Instant::now()),
            )
            .ok_or("sello F1 superado al comprometer el rescate")?;
        publicar_margen(margen);
        let marca_indice_ms = actual.filas().map(|f| f.marca_exchange_ms).max();
        Ok(RestauracionF1 {
            observacion,
            ticket,
            marca_indice_ms,
            margen,
        })
    };
    {
        let actual = catalogo.lock().unwrap_or_else(|e| e.into_inner());
        let ahora = Instant::now();
        if cubre_f1(&exposicion, &actual, ahora) {
            return confirmar(actual, None, ahora);
        }
    }
    let filas = tokio::time::timeout(tope, lectura_index)
        .await
        .map_err(|_| "assetIndex sin respuesta dentro del tope")??;
    let actual = catalogo.lock().unwrap_or_else(|e| e.into_inner());
    confirmar(actual, Some(filas), Instant::now())
}

/// El arranque reutiliza el cuerpo admitido y evita índice si ya cubre B/P.
pub fn arranque_f1_requiere_indice(cuenta: &CuentaCartera, catalogo: &CatalogoColateral) -> bool {
    exposicion_f1(&LecturaCartera::from(cuenta))
        .is_some_and(|exposicion| !cubre_f1(&exposicion, catalogo, Instant::now()))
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
    let (marca_ms, total_usd) = crate::execution_evidence::datos_margen_rest_v5(cuenta);
    MargenRestV5 {
        ticket,
        sesion,
        total_usd,
        marca_ms,
        recibido: Instant::now(),
    }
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

#[cfg(test)]
mod r_rest_f1_tests {
    use super::*;
    use crate::colateral_index::OrigenPrecio;
    use crate::execution_evidence::{parse_account_cartera, parse_account_lectura};
    use std::cell::Cell;

    fn cuenta(saldo: &str, marca: u64) -> String {
        format!(
            r#"{{"assets":[{{"asset":"USDT","walletBalance":"{saldo}","updateTime":{marca}}},{{"asset":"BTC","walletBalance":"0","updateTime":{marca}}}],"positions":[{{"symbol":"BNBBTC","marginAsset":"BTC","positionAmt":"1","unrealizedProfit":"0","updateTime":{marca}}}],"totalMarginBalance":"{saldo}","multiAssetsMargin":true}}"#
        )
    }

    fn respuesta(texto: &str) -> (LecturaCuenta, Option<CuentaCartera>, Instant) {
        (
            parse_account_lectura(texto).expect("operativa").1,
            Some(parse_account_cartera(texto).expect("cartera")),
            Instant::now(),
        )
    }

    const SANA: &str = r#"{"assets":[{"asset":"USDT","walletBalance":"50","updateTime":100}],
        "positions":[],"totalMarginBalance":"50","totalMaintMargin":"0","availableBalance":"50"}"#;

    async fn foto(p: &PuenteCuenta, ticket: Ticket, texto: &str) {
        resincronizar_una_vez_f1_con_ticket(
            p,
            ticket,
            p.sesion(),
            async { Ok(respuesta(texto)) },
            Duration::from_secs(1),
            |_| {},
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn margen_repetido_no_reinicia_y_dos_fotos_sueltas_son_necesarias() {
        let p = PuenteCuenta::new();
        let socket = p.abrir_socket(p.era()).unwrap();
        foto(&p, p.ticket(), SANA).await;
        assert!(!p.veta_entradas());
        let previa = p.ticket();
        assert!(p.aviso_margen(p.era(), socket, Some(101)));
        foto(&p, previa, SANA).await;
        foto(&p, p.ticket(), SANA).await;
        let sello = p.ticket();
        assert!(!p.aviso_margen(p.era(), socket, Some(101)));
        assert_eq!(sello, p.ticket());
        assert!(p.veta_entradas() && p.plan_rest_f1(0, None).is_some());
        foto(&p, p.ticket(), SANA).await;
        assert!(!p.veta_entradas() && !p.necesita_resincronizar());
    }

    #[tokio::test]
    async fn margen_estrecho_desconocido_o_aviso_nuevo_rompen_la_racha() {
        let p = PuenteCuenta::new();
        let socket = p.abrir_socket(p.era()).unwrap();
        assert!(p.aviso_margen(p.era(), socket, Some(101)));
        for mala in [
            SANA.replace(":\"0\"", ":\"26\""),
            SANA.replace("totalMaintMargin", "otro"),
            SANA.replace("availableBalance\":\"50", "availableBalance\":\"9"),
        ] {
            foto(&p, p.ticket(), SANA).await;
            assert!(p.veta_entradas());
            foto(&p, p.ticket(), &mala).await;
        }
        foto(&p, p.ticket(), SANA).await;
        assert!(p.aviso_margen(p.era(), socket, Some(102)));
        foto(&p, p.ticket(), SANA).await;
        assert!(p.veta_entradas());
        foto(&p, p.ticket(), SANA).await;
        assert!(!p.veta_entradas());
    }

    #[tokio::test]
    async fn margen_una_desconexion_o_fallo_no_completa_dos_fotos() {
        let p = PuenteCuenta::new();
        let viejo = p.abrir_socket(p.era()).unwrap();
        assert!(p.aviso_margen(p.era(), viejo, None));
        foto(&p, p.ticket(), SANA).await;
        reconectar(&p);
        assert!(!p.aviso_margen(p.era(), viejo, Some(103)));
        foto(&p, p.ticket(), SANA).await;
        assert!(p.veta_entradas());
        let fallo = resincronizar_una_vez_f1(
            &p,
            p.sesion(),
            async { Err("sin foto".into()) },
            Duration::from_secs(1),
            |_| {},
        )
        .await;
        assert!(fallo.is_err());
        foto(&p, p.ticket(), SANA).await;
        assert!(p.veta_entradas());
        foto(&p, p.ticket(), SANA).await;
        assert!(!p.veta_entradas());
    }

    #[test]
    fn margen_rearme_en_el_limite_y_sin_certificar_aisladas() {
        let mut c: serde_json::Value = serde_json::from_str(SANA).unwrap();
        c["totalMaintMargin"] = 25.into();
        c["availableBalance"] = 10.into();
        c["positions"] = serde_json::json!([{"symbol":"XUSDT","positionAmt":"1","isolated":false}]);
        assert!(
            parse_account_cartera(&c.to_string())
                .unwrap()
                .margen_holgado
        );
        c["positions"][0]["isolated"] = true.into();
        assert!(
            !parse_account_cartera(&c.to_string())
                .unwrap()
                .margen_holgado
        );
    }

    fn reconectar(puente: &PuenteCuenta) {
        let era = puente.era();
        puente.perdida_socket(era).expect("corte");
        puente.abrir_socket(era).expect("socket vigente");
    }

    fn filas(origen: OrigenPrecio, desde: Instant) -> Vec<PrecioColateral> {
        [("BTCUSD", "BTC", 10.0), ("USDTUSD", "USDT", 1.0)]
            .into_iter()
            .map(|(simbolo, activo, index)| PrecioColateral {
                simbolo: simbolo.into(),
                activo: activo.into(),
                index,
                bid_buffer: 0.0,
                ask_buffer: 0.0,
                bid_rate: index,
                ask_rate: index,
                marca_exchange_ms: 1,
                recibido_mono: desde,
                origen,
            })
            .collect()
    }

    async fn restaurar_h2(puente: &PuenteCuenta, texto: &str) -> Result<RestauracionF1, String> {
        reconectar(puente);
        let (_, evidencia) = resincronizar_una_vez_f1(
            puente,
            puente.ticket().sesion(),
            async { Ok(respuesta(texto)) },
            Pausa::PRIMER_FALLO,
            |_| {},
        )
        .await
        .expect("GET operativo admitido");
        let Some(evidencia) = evidencia else {
            assert!(puente.cartera_necesita_resincronizar());
            return Err("foto sin sello F1".into());
        };

        let ventana = CatalogoColateral::ventana_frescura_rest();
        let mut catalogo = CatalogoColateral::con_ventanas(ventana, ventana);
        for fila in filas(OrigenPrecio::Mercado, Instant::now()) {
            assert!(catalogo.insertar(fila));
        }
        let publicado = Cell::new(None);
        let resultado = rescatar_cartera_f1(
            puente,
            &evidencia,
            &Mutex::new(catalogo),
            async { panic!("el catálogo WS cubre el fixture; no se pide índice") },
            Pausa::PRIMER_FALLO,
            || true,
            |margen| publicado.set(margen),
        )
        .await;
        assert_eq!(puente.cartera_necesita_resincronizar(), resultado.is_err());
        assert_eq!(publicado.get(), resultado.is_ok().then_some(90.0));
        resultado
    }

    #[tokio::test]
    async fn r_rest_f1_h2a_posicion_ws_conserva_la_marca_real() {
        for (marca, cantidad, admite) in [(20, "2", true), (9, "1", false)] {
            let puente = PuenteCuenta::new();
            let mut previa =
                LecturaCartera::from(&parse_account_cartera(&cuenta("90", 10)).unwrap());
            let mut posiciones = previa.posiciones.replace(Vec::new()).unwrap();
            posiciones[0].marca_ms = None;
            puente.observar_cartera_rest(&previa);
            let vigente = puente.ticket();
            puente
                .observar_cartera_stream(
                    vigente.era(),
                    vigente.socket(),
                    &crate::puente_cuenta::EventoCartera {
                        tiempo_ms: Some(10),
                        activos: Vec::new(),
                        posiciones,
                    },
                )
                .unwrap();

            let cuerpo = cuenta("90", marca).replace(
                r#""positionAmt":"1""#,
                &format!(r#""positionAmt":"{cantidad}""#),
            );
            // El wallet lleva otra marca para que solo discrimine la fila de posición.
            let mut cuerpo: serde_json::Value = serde_json::from_str(&cuerpo).unwrap();
            cuerpo["assets"][0]["updateTime"] = 20.into();
            cuerpo["assets"][1]["updateTime"] = 20.into();
            let resultado = restaurar_h2(&puente, &cuerpo.to_string()).await;
            assert_eq!(resultado.is_ok(), admite, "marca de REST {marca}");
        }
    }

    /// F1 del 24 dic 2026, 19:10: con VETUSDT abierta, tras el corte la cartera no volvió a estar completa
    /// hasta que se cerró. El stream dice `"ma":"USDT"` y `/fapi/v2/account` no trae ese campo: es la misma
    /// posición, con la misma marca y la misma cantidad.
    #[tokio::test]
    async fn r_rest_f1_h2d_posicion_abierta_sin_margin_asset_en_rest() {
        let cuerpo = r#"{"assets":[{"asset":"USDT","walletBalance":"90","updateTime":1798157409370},{"asset":"BTC","walletBalance":"0","updateTime":0}],"positions":[{"symbol":"VETUSDT","positionSide":"SHORT","positionAmt":"-1106","unrealizedProfit":"0.01880200","updateTime":1798156808250},{"symbol":"VETUSDT","positionSide":"LONG","positionAmt":"0","unrealizedProfit":"0","updateTime":0}],"totalMarginBalance":"90","multiAssetsMargin":true}"#;
        for (ma, cantidad, admite) in [
            (Some("USDT"), "-1106", true),
            (None, "-1106", true),
            (Some("BTC"), "-1106", false),
            (Some("USDT"), "-1107", false),
        ] {
            let puente = PuenteCuenta::new();
            let mut previa = LecturaCartera::from(&parse_account_cartera(cuerpo).unwrap());
            let mut posiciones = previa.posiciones.replace(Vec::new()).unwrap();
            posiciones.truncate(1);
            posiciones[0].margin_asset = ma.map(str::to_string);
            puente.observar_cartera_rest(&previa);
            let vigente = puente.ticket();
            puente
                .observar_cartera_stream(
                    vigente.era(),
                    vigente.socket(),
                    &crate::puente_cuenta::EventoCartera {
                        tiempo_ms: Some(1798156808250),
                        activos: Vec::new(),
                        posiciones,
                    },
                )
                .unwrap();
            let rest = cuerpo.replace("-1106", cantidad);
            let resultado = restaurar_h2(&puente, &rest).await;
            assert_eq!(resultado.is_ok(), admite, "ma={ma:?} cantidad={cantidad}");
            if let Ok(foto) = resultado {
                assert!(foto.observacion.is_some_and(|o| o.completa));
            }
        }
    }

    #[tokio::test]
    async fn r_rest_f1_h2b_activo_en_cero_admite_su_primera_marca() {
        let puente = PuenteCuenta::new();
        let mut previa: serde_json::Value = serde_json::from_str(&cuenta("90", 10)).unwrap();
        previa["assets"][1]["updateTime"] = 0.into();
        let previa = parse_account_cartera(&previa.to_string()).unwrap();
        assert_eq!(previa.activos[1].update_time, None);
        puente.observar_cartera_rest(&LecturaCartera::from(&previa));
        let nueva = cuenta("90", 20).replace(r#""walletBalance":"0""#, r#""walletBalance":"0.5""#);
        let foto = restaurar_h2(&puente, &nueva)
            .await
            .unwrap()
            .observacion
            .unwrap();
        assert!(foto.completa);
        assert_eq!(
            foto.activos
                .iter()
                .find(|a| a.activo == "BTC")
                .unwrap()
                .saldo,
            0.5
        );
    }

    #[tokio::test]
    async fn r_rest_f1_h2c_empate_solo_admite_upnl_y_veta_foto_parcial() {
        for (caso, marca, cantidad, activo, wallet, parcial, admite) in [
            ("solo upnl", 10, "1", "BTC", "0", false, true),
            ("cantidad", 10, "2", "BTC", "0", false, false),
            ("colateral", 10, "1", "USDT", "0", false, false),
            ("wallet", 10, "1", "BTC", "0.5", false, false),
            (
                "sin marca y cambia cantidad",
                0,
                "2",
                "BTC",
                "0",
                false,
                false,
            ),
            (
                "regresiva con cantidad igual",
                9,
                "1",
                "BTC",
                "0",
                false,
                false,
            ),
            ("sin P[]", 10, "1", "BTC", "0", true, false),
        ] {
            let puente = PuenteCuenta::new();
            let previa = parse_account_cartera(&cuenta("90", 10)).unwrap();
            puente.observar_cartera_rest(&LecturaCartera::from(&previa));
            let mut cuerpo: serde_json::Value = serde_json::from_str(&cuenta("90", 10)).unwrap();
            cuerpo["assets"][1]["walletBalance"] = wallet.into();
            let posicion = &mut cuerpo["positions"][0];
            posicion["positionAmt"] = cantidad.into();
            posicion["marginAsset"] = activo.into();
            posicion["unrealizedProfit"] = "-2.5".into();
            posicion["updateTime"] = marca.into();
            if parcial {
                cuerpo.as_object_mut().unwrap().remove("positions");
            }
            let resultado = restaurar_h2(&puente, &cuerpo.to_string()).await;
            assert_eq!(resultado.is_ok(), admite, "{caso}");
            if let Ok(foto) = resultado {
                let foto = foto.observacion.unwrap();
                assert!(foto.completa);
                assert_eq!(
                    foto.activos
                        .iter()
                        .find(|a| a.activo == "BTC")
                        .unwrap()
                        .upnl,
                    -2.5
                );
            }
        }
    }

    #[tokio::test]
    async fn r_rest_f1_h2_sin_marca_no_borra_el_orden_ya_acreditado() {
        let puente = PuenteCuenta::new();
        let previa = parse_account_cartera(&cuenta("90", 10)).unwrap();
        puente.observar_cartera_rest(&LecturaCartera::from(&previa));

        let mut cuerpo: serde_json::Value = serde_json::from_str(&cuenta("90", 10)).unwrap();
        cuerpo["assets"][1]["updateTime"] = 0.into();
        cuerpo["positions"][0]["updateTime"] = 0.into();
        cuerpo["positions"][0]["unrealizedProfit"] = "-2.5".into();
        assert!(restaurar_h2(&puente, &cuerpo.to_string()).await.is_ok());

        cuerpo["assets"][1]["updateTime"] = 9.into();
        cuerpo["assets"][1]["walletBalance"] = "0.5".into();
        assert!(restaurar_h2(&puente, &cuerpo.to_string()).await.is_err());
        cuerpo["assets"][1]["updateTime"] = 10.into();
        cuerpo["assets"][1]["walletBalance"] = "0".into();
        cuerpo["positions"][0]["updateTime"] = 9.into();
        cuerpo["positions"][0]["positionAmt"] = "2".into();
        assert!(restaurar_h2(&puente, &cuerpo.to_string()).await.is_err());
    }

    #[test]
    fn r_rest_f1_frescura_inclusiva_y_no_retrospectiva() {
        let ahora = Instant::now();
        let ventana = CatalogoColateral::ventana_frescura_rest();
        let tick_fixture = Duration::from_nanos(1);
        let mut cat = CatalogoColateral::con_ventanas(ventana, ventana);
        for fila in filas(OrigenPrecio::Rest, ahora) {
            assert!(cat.insertar(fila));
        }
        assert_eq!(cat.valor_usdt_en("BTC", 1.0, ahora - tick_fixture), None);
        assert_eq!(cat.valor_usdt_en("BTC", 1.0, ahora), Some(10.0));
        assert_eq!(cat.valor_usdt_en("BTC", 1.0, ahora + ventana), Some(10.0));
        assert_eq!(
            cat.valor_usdt_en("BTC", 1.0, ahora + ventana + tick_fixture),
            None
        );
    }

    #[tokio::test]
    async fn r_rest_f1_cubre_btc_neto_cero_sin_reescribir_pulso() {
        for (ws, parcial, relevo, indice_esperado, escribe) in [
            (false, false, false, 1, true),
            (true, false, false, 0, true),
            (false, true, false, 1, false),
            (false, false, true, 1, false),
        ] {
            let puente = PuenteCuenta::new();
            let anterior = parse_account_cartera(&cuenta("100", 10)).unwrap();
            puente.observar_cartera_rest(&LecturaCartera::from(&anterior));
            reconectar(&puente);
            let catalogo = Mutex::new(CatalogoColateral::con_ventanas(
                CatalogoColateral::ventana_frescura_ws(0.0),
                CatalogoColateral::ventana_frescura_rest(),
            ));
            let pulso_en = Instant::now()
                .checked_sub(Duration::from_millis(1))
                .unwrap();
            if ws {
                for fila in filas(OrigenPrecio::Mercado, pulso_en) {
                    assert!(catalogo.lock().unwrap().insertar(fila));
                }
            }
            let (pulso, _) = puente.observacion_cartera_f1_en(&catalogo.lock().unwrap(), pulso_en);
            let pulso = pulso.expect("pulso del corte");
            let btc = |o: &ObservacionCartera| {
                o.activos
                    .iter()
                    .find(|a| a.activo == "BTC")
                    .unwrap()
                    .valor_usdt
            };
            assert!(!pulso.completa);
            assert_eq!(btc(&pulso), ws.then_some(0.0));

            let cuenta_get = Cell::new(0);
            let indice_get = Cell::new(0);
            let margen_publicado = Cell::new(None);
            let (_, candidato) = resincronizar_una_vez_f1(
                &puente,
                puente.ticket().sesion(),
                async {
                    cuenta_get.set(cuenta_get.get() + 1);
                    Ok(respuesta(&cuenta("90", 20)))
                },
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .expect("cuenta operativa admitida");
            let candidato = candidato.expect("sello F1");
            let rc = rescatar_cartera_f1(
                &puente,
                &candidato,
                &catalogo,
                async {
                    indice_get.set(indice_get.get() + 1);
                    if relevo {
                        puente.relevar_sesion(|| ((), Some(candidato.sello.sesion() + 1)));
                    }
                    let mut fx = filas(OrigenPrecio::Rest, Instant::now());
                    if parcial {
                        fx.pop(); // falte USDTUSD, aunque BTCUSD esté fresco
                    }
                    Ok(fx)
                },
                Pausa::PRIMER_FALLO,
                || true,
                |margen| margen_publicado.set(margen),
            )
            .await;

            assert_eq!(cuenta_get.get(), 1);
            assert_eq!(indice_get.get(), indice_esperado);
            assert_eq!(rc.is_ok(), escribe);
            assert_eq!(margen_publicado.get(), escribe.then_some(90.0));
            assert_eq!(btc(&pulso), ws.then_some(0.0), "pulso ya materializado");
            if let Ok(foto) = rc {
                assert!(foto.observacion.as_ref().is_some_and(|o| o.completa));
                assert_eq!(btc(foto.observacion.as_ref().unwrap()), Some(0.0));
                assert!(!puente.cartera_necesita_resincronizar());
                if !ws {
                    let cat = catalogo.lock().unwrap();
                    assert_eq!(cat.valor_usdt_en("BTC", 1.0, pulso_en), None);
                }
                let duplicado = rescatar_cartera_f1(
                    &puente,
                    &candidato,
                    &catalogo,
                    async { panic!("el duplicado no consulta índice") },
                    Pausa::PRIMER_FALLO,
                    || true,
                    |_| panic!("doble restauración"),
                )
                .await;
                assert!(duplicado.is_err());
            } else {
                assert_eq!(catalogo.lock().unwrap().valor_usdt("BTC", 1.0), None);
            }
        }
    }

    #[tokio::test]
    async fn r_rest_f1_respuesta_intercalada_rechaza_ticket_viejo() {
        let puente = PuenteCuenta::new();
        reconectar(&puente);
        let (inicio_tx, inicio_rx) = tokio::sync::oneshot::channel();
        let (fin_tx, fin_rx) = tokio::sync::oneshot::channel();
        let vieja = resincronizar_una_vez_f1(
            &puente,
            puente.ticket().sesion(),
            async {
                let propia = respuesta(&cuenta("100", 10));
                inicio_tx.send(()).unwrap();
                fin_rx.await.unwrap();
                Ok(propia)
            },
            Pausa::PRIMER_FALLO,
            |_| panic!("la respuesta de otro socket no publica"),
        );
        let vigente = async {
            inicio_rx.await.unwrap();
            reconectar(&puente);
            let (obs, nueva) = resincronizar_una_vez_f1(
                &puente,
                puente.ticket().sesion(),
                async { Ok(respuesta(&cuenta("90", 20))) },
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .expect("cuenta del socket vigente");
            assert_eq!(obs.saldo, 90.0);
            fin_tx.send(()).unwrap();
            nueva.expect("evidencia de la cuenta vigente")
        };
        let (obsoleta, nueva) = tokio::join!(vieja, vigente);
        assert!(obsoleta.is_err());
        assert_eq!(nueva.cuenta.total_margin_balance, Some(90.0));
        let cat = Mutex::new(CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(0.0),
            CatalogoColateral::ventana_frescura_rest(),
        ));
        let foto = rescatar_cartera_f1(
            &puente,
            &nueva,
            &cat,
            async { Ok(filas(OrigenPrecio::Rest, Instant::now())) },
            Pausa::PRIMER_FALLO,
            || true,
            |_| {},
        )
        .await
        .expect("solo restaura la nueva");
        assert_eq!(foto.margen, Some(90.0));
    }

    #[tokio::test]
    async fn r_rest_f1_no_sella_segunda_respuesta_de_la_misma_generacion() {
        let puente = PuenteCuenta::new();
        reconectar(&puente);
        let (inicio_tx, inicio_rx) = tokio::sync::oneshot::channel();
        let (fin_tx, fin_rx) = tokio::sync::oneshot::channel();
        let retrasada = resincronizar_una_vez_f1(
            &puente,
            puente.ticket().sesion(),
            async {
                let cuerpo = cuenta("90", 20).replace(
                    r#""totalMarginBalance":"90""#,
                    r#""totalMarginBalance":"200""#,
                );
                inicio_tx.send(()).unwrap();
                fin_rx.await.unwrap();
                Ok(respuesta(&cuerpo))
            },
            Pausa::PRIMER_FALLO,
            |_| {},
        );
        let admitida_primero = async {
            inicio_rx.await.unwrap();
            let (_, candidata) = resincronizar_una_vez_f1(
                &puente,
                puente.ticket().sesion(),
                async { Ok(respuesta(&cuenta("90", 20))) },
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .expect("primera aceptación");
            fin_tx.send(()).unwrap();
            assert_eq!(
                candidata
                    .expect("sello vigente")
                    .cuenta
                    .total_margin_balance,
                Some(90.0)
            );
        };
        let (resultado, ()) = tokio::join!(retrasada, admitida_primero);
        let (_, candidata) = resultado.expect("el plano USDT admite un saldo idéntico");
        assert!(
            candidata.is_none(),
            "un GET anterior no obtiene un sello F1 nuevo"
        );
    }

    fn abrir_relevo_h3(puente: &PuenteCuenta, sesion: u64) -> u64 {
        let (_, era) = puente.relevar_sesion(|| ((), Some(sesion)));
        let era = era.expect("era publicada");
        puente.abrir_socket(era).expect("socket de la era");
        era
    }

    #[tokio::test]
    async fn r_rest_f1_hlog1_hlog2_solo_la_segunda_foto_sella_y_siembra() {
        use std::sync::Arc;

        for caso in [
            "P omitida",
            "P inválida USDT",
            "P inválida BTC",
            "B inválida",
            "socket cerrado",
        ] {
            let puente = PuenteCuenta::new();
            let efectos = Arc::new(Mutex::new((None, None, Vec::new())));
            let espejo = Arc::clone(&efectos);
            puente.vincular_publicador(move |p| {
                if let (false, Some((saldo, _))) = (p.veta, p.vigente) {
                    let mut estado = espejo.lock().unwrap();
                    let base_anterior = estado.0;
                    estado.1 = Some(saldo);
                    estado.2.push(("publicador", base_anterior, saldo));
                    return true;
                }
                false
            });
            let siembra = Arc::clone(&efectos);
            let sesion = puente.sesion() + 1;
            puente.vincular_relevo_f1(move |ticket, obs, rechazo| {
                assert_eq!(ticket.sesion(), sesion);
                assert!(!rechazo);
                let mut estado = siembra.lock().unwrap();
                estado.0 = Some(obs.saldo);
                estado.1 = Some(obs.saldo);
                estado.2.push(("siembra", Some(obs.saldo), obs.saldo));
                true
            });
            let (_, era) = puente.relevar_sesion(|| ((), Some(sesion)));
            let era = era.unwrap();
            if caso != "socket cerrado" {
                puente.abrir_socket(era).unwrap();
            }
            let mut primera: serde_json::Value = serde_json::from_str(&cuenta("90", 20)).unwrap();
            match caso {
                "P omitida" => {
                    primera.as_object_mut().unwrap().remove("positions");
                }
                "P inválida USDT" => {
                    primera["positions"][0]["symbol"] = "BTCUSDT".into();
                    primera["positions"][0]["positionAmt"] = serde_json::Value::Null;
                }
                "P inválida BTC" => {
                    primera["positions"][0]["positionAmt"] = serde_json::Value::Null
                }
                "B inválida" => primera["assets"][1]["walletBalance"] = serde_json::Value::Null,
                "socket cerrado" => {}
                _ => unreachable!(),
            }
            let (tx, rx) = tokio::sync::watch::channel(None);
            let (ticket, falta_cartera) = puente.plan_rest_f1(sesion, None).unwrap();
            assert!(falta_cartera);
            let (obs, evidencia) = resincronizar_una_vez_f1_con_ticket(
                &puente,
                ticket,
                sesion,
                async { Ok(respuesta(&primera.to_string())) },
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .unwrap();
            if let Some(evidencia) = evidencia {
                tx.send(Some(evidencia))
                    .unwrap_or_else(|_| panic!("canal F1 sin receptor"));
            }
            assert_eq!(obs.saldo, 90.0, "{caso}");
            assert_eq!(puente.equity_del_freno(), Some(90.0), "{caso}");
            assert!(puente.veta_entradas(), "{caso}");
            assert!(!rx.has_changed().unwrap(), "{caso}");
            assert_eq!(*efectos.lock().unwrap(), (None, None, Vec::new()), "{caso}");
            if caso == "socket cerrado" {
                puente.abrir_socket(era).unwrap();
            }
            let (ticket, _) = puente.plan_rest_f1(sesion, None).unwrap();
            let (_, evidencia) = resincronizar_una_vez_f1_con_ticket(
                &puente,
                ticket,
                sesion,
                async { Ok(respuesta(&cuenta("150", 30))) },
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .unwrap();
            tx.send(evidencia)
                .unwrap_or_else(|_| panic!("canal F1 sin receptor"));
            assert!(rx.has_changed().unwrap());
            assert_eq!(
                rx.borrow().as_ref().unwrap().cuenta.total_margin_balance,
                Some(150.0)
            );
            assert_eq!(
                *efectos.lock().unwrap(),
                (
                    Some(150.0),
                    Some(150.0),
                    vec![("publicador", None, 150.0), ("siembra", Some(150.0), 150.0)]
                ),
                "{caso}: QRA conserva el orden freno/publicador antes de siembra (H-LOG-4)"
            );
            let (ticket, _) = puente.plan_rest_f1(sesion, None).unwrap();
            resincronizar_una_vez_f1_con_ticket(
                &puente,
                ticket,
                sesion,
                async { Ok(respuesta(&cuenta("150", 30))) },
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .unwrap();
            let estado = efectos.lock().unwrap();
            assert_eq!(
                estado
                    .2
                    .iter()
                    .filter(|(paso, _, _)| *paso == "siembra")
                    .count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn r_rest_f1_hlog5_documenta_el_efecto_de_omitir_una_posicion_no_usdt() {
        let puente = PuenteCuenta::new();
        let mut previa = LecturaCartera::from(&parse_account_cartera(&cuenta("90", 10)).unwrap());
        let mut posiciones = previa.posiciones.replace(Vec::new()).unwrap();
        posiciones[0].upnl = Some(2.0);
        puente.observar_cartera_rest(&previa);
        let vigente = puente.ticket();
        puente
            .observar_cartera_stream(
                vigente.era(),
                vigente.socket(),
                &crate::puente_cuenta::EventoCartera {
                    tiempo_ms: Some(10),
                    activos: Vec::new(),
                    posiciones,
                },
            )
            .unwrap();
        let ventana = CatalogoColateral::ventana_frescura_rest();
        let mut catalogo = CatalogoColateral::con_ventanas(ventana, ventana);
        for fila in filas(OrigenPrecio::Mercado, Instant::now()) {
            assert!(catalogo.insertar(fila));
        }
        let (antes, _) = puente.observacion_cartera_f1_en(&catalogo, Instant::now());
        assert_eq!(
            antes
                .unwrap()
                .activos
                .iter()
                .find(|a| a.activo == "BTC")
                .unwrap()
                .upnl,
            2.0
        );
        let mut nueva: serde_json::Value = serde_json::from_str(&cuenta("90", 20)).unwrap();
        nueva["positions"] = serde_json::json!([]);
        let foto = restaurar_h2(&puente, &nueva.to_string())
            .await
            .unwrap()
            .observacion
            .unwrap();
        assert!(foto.completa);
        // Caracteriza H-LOG-5: la ausencia en un array válido elimina la posición previa.
        assert!(foto
            .activos
            .iter()
            .all(|a| a.activo != "BTC" || a.upnl == 0.0));
    }

    #[tokio::test]
    async fn r_rest_f1_h3_mismo_cuerpo_en_los_tres_intercalados() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        for orden in ["TRC", "RCT", "RTC"] {
            for ws_fresco in [false, true] {
                let puente = PuenteCuenta::new();
                let siembras = Arc::new(Mutex::new(Vec::new()));
                let registro = Arc::clone(&siembras);
                let sesion = puente.sesion() + 1;
                puente.vincular_relevo_f1(move |ticket, obs, rechazo| {
                    assert_eq!(ticket.sesion(), sesion);
                    assert!(!rechazo);
                    registro.lock().unwrap().push(obs.saldo);
                    true
                });
                // El relevo atómico abre la era antes de estos tres órdenes.
                // T es el turno de TRANSITION que antes lanzaba otra cuenta.
                abrir_relevo_h3(&puente, sesion);
                let cuentas = Cell::new(0);
                let indices = Cell::new(0);
                let sellos = Cell::new(0);
                let restauraciones = Cell::new(0);
                let usdt = Cell::new(None);
                let (tx, mut rx) = tokio::sync::watch::channel(None::<Arc<CuentaAdmitidaF1>>);
                let ventana = CatalogoColateral::ventana_frescura_rest();
                let catalogo = Mutex::new(CatalogoColateral::con_ventanas(ventana, ventana));
                if ws_fresco {
                    for fila in filas(OrigenPrecio::Mercado, Instant::now()) {
                        assert!(catalogo.lock().unwrap().insertar(fila));
                    }
                }
                for turno in orden.chars() {
                    match turno {
                        'T' => assert_eq!(puente.sesion(), sesion),
                        'R' => {
                            let (ticket, falta_cartera) =
                                puente.plan_rest_f1(sesion, None).unwrap();
                            assert!(falta_cartera);
                            let (obs, evidencia) = resincronizar_una_vez_f1_con_ticket(
                                &puente,
                                ticket,
                                sesion,
                                async {
                                    cuentas.set(cuentas.get() + 1);
                                    Ok(respuesta(&cuenta("90", 20)))
                                },
                                Pausa::PRIMER_FALLO,
                                |obs| usdt.set(Some(obs.saldo)),
                            )
                            .await
                            .unwrap();
                            assert_eq!(usdt.get(), Some(obs.saldo));
                            let evidencia =
                                Arc::new(evidencia.expect("sello y cuerpo del mismo GET"));
                            assert!(tx.send(Some(evidencia)).is_ok());
                            sellos.set(sellos.get() + 1);
                        }
                        'C' => {
                            let evidencia = (*rx.borrow_and_update()).clone().unwrap();
                            let descartados = AtomicUsize::new(0);
                            std::thread::scope(|scope| {
                                for _ in 0..2 {
                                    scope.spawn(|| {
                                        assert!(puente
                                            .plan_rest_f1(sesion, Some(evidencia.sello()))
                                            .is_none());
                                        descartados.fetch_add(1, Ordering::Relaxed);
                                    });
                                }
                            });
                            assert_eq!(descartados.load(Ordering::Relaxed), 2);
                            assert_eq!(
                                usdt.get(),
                                Some(90.0),
                                "USDT ya publicado antes del índice"
                            );
                            let foto = rescatar_cartera_f1(
                                &puente,
                                &evidencia,
                                &catalogo,
                                async {
                                    indices.set(indices.get() + 1);
                                    Ok(filas(OrigenPrecio::Rest, Instant::now()))
                                },
                                Pausa::PRIMER_FALLO,
                                || true,
                                |margen| {
                                    assert_eq!(margen, Some(90.0));
                                    restauraciones.set(restauraciones.get() + 1);
                                },
                            )
                            .await
                            .unwrap();
                            assert_eq!(foto.margen, evidencia.cuenta.total_margin_balance);
                            assert!(rescatar_cartera_f1(
                                &puente,
                                &evidencia,
                                &catalogo,
                                async { panic!("el sello consumido no consulta índice") },
                                Pausa::PRIMER_FALLO,
                                || true,
                                |_| panic!("doble restauración"),
                            )
                            .await
                            .is_err());
                        }
                        _ => unreachable!(),
                    }
                }
                assert_eq!(
                    (
                        cuentas.get(),
                        indices.get(),
                        sellos.get(),
                        restauraciones.get()
                    ),
                    (1, u8::from(!ws_fresco), 1, 1),
                    "{orden}"
                );
                assert_eq!(*siembras.lock().unwrap(), [90.0]);
                assert!(
                    puente.plan_rest_f1(sesion, None).is_none(),
                    "sin necesidad no hay GET"
                );
            }
        }
    }

    #[tokio::test]
    async fn r_rest_f1_h3_relevo_doble_y_respuesta_tardia() {
        use std::sync::Arc;

        let puente = PuenteCuenta::new();
        let efectos = Arc::new(Mutex::new(Vec::new()));
        let registro = Arc::clone(&efectos);
        puente.vincular_relevo_f1(move |ticket, obs, rechazo| {
            registro
                .lock()
                .unwrap()
                .push((ticket.sesion(), obs.saldo, rechazo));
            true
        });
        let vieja_sesion = puente.sesion() + 1;
        abrir_relevo_h3(&puente, vieja_sesion);
        let (ticket, _) = puente.plan_rest_f1(vieja_sesion, None).unwrap();
        let (inicio_tx, inicio_rx) = tokio::sync::oneshot::channel();
        let (fin_tx, fin_rx) = tokio::sync::oneshot::channel();
        let vieja = resincronizar_una_vez_f1_con_ticket(
            &puente,
            ticket,
            vieja_sesion,
            async {
                inicio_tx.send(()).unwrap();
                fin_rx.await.unwrap();
                Ok(respuesta(&cuenta("200", 10)))
            },
            Pausa::PRIMER_FALLO,
            |_| panic!("la otra era no publica"),
        );
        let nueva_sesion = vieja_sesion + 1;
        let relevo = async {
            inicio_rx.await.unwrap();
            abrir_relevo_h3(&puente, nueva_sesion);
            assert!(puente.plan_rest_f1(vieja_sesion, None).is_none());
            fin_tx.send(()).unwrap();
        };
        let (retrasada, ()) = tokio::join!(vieja, relevo);
        assert!(retrasada.is_err());
        assert!(efectos.lock().unwrap().is_empty());
        assert!(puente.observacion().is_none());
        let (ticket, _) = puente.plan_rest_f1(nueva_sesion, None).unwrap();
        let (_, evidencia) = resincronizar_una_vez_f1_con_ticket(
            &puente,
            ticket,
            nueva_sesion,
            async { Ok(respuesta(&cuenta("90", 20))) },
            Pausa::PRIMER_FALLO,
            |_| {},
        )
        .await
        .unwrap();
        let evidencia = evidencia.unwrap();
        let ultima_sesion = nueva_sesion + 1;
        abrir_relevo_h3(&puente, ultima_sesion);
        let catalogo = Mutex::new(CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(0.0),
            CatalogoColateral::ventana_frescura_rest(),
        ));
        assert!(rescatar_cartera_f1(
            &puente,
            &evidencia,
            &catalogo,
            async { panic!("la otra era no pide índice") },
            Pausa::PRIMER_FALLO,
            || true,
            |_| panic!("la otra era no restaura"),
        )
        .await
        .is_err());
        assert_eq!(*efectos.lock().unwrap(), [(nueva_sesion, 90.0, false)]);
    }

    #[tokio::test]
    async fn r_rest_f1_h3_el_cero_3a_se_resuelve_sin_siembra() {
        use std::sync::Arc;

        for rechazo in [false, true] {
            let puente = PuenteCuenta::new();
            let efectos = Arc::new(Mutex::new(Vec::new()));
            let registro = Arc::clone(&efectos);
            puente.vincular_relevo_f1(move |_, obs, rechazo| {
                registro.lock().unwrap().push((obs.saldo, rechazo));
                true
            });
            let sesion = puente.sesion() + 1;
            abrir_relevo_h3(&puente, sesion);
            let mut texto: serde_json::Value = serde_json::from_str(&cuenta("0", 20)).unwrap();
            texto["positions"] = serde_json::json!([]);
            if !rechazo {
                texto["multiAssetsMargin"] = false.into();
            }
            let (lectura, cuerpo, recibido) = respuesta(&texto.to_string());
            assert_eq!(lectura.rechazo_arranque.is_some(), rechazo);
            let (ticket, _) = puente.plan_rest_f1(sesion, None).unwrap();
            let (obs, evidencia) = resincronizar_una_vez_f1_con_ticket(
                &puente,
                ticket,
                sesion,
                async { Ok((lectura, cuerpo, recibido)) },
                Pausa::PRIMER_FALLO,
                |_| {},
            )
            .await
            .unwrap();
            assert!(evidencia.is_some(), "P[] vacía es evidencia completa");
            assert_eq!(obs.saldo, 0.0);
            assert_eq!(puente.veta_entradas(), rechazo);
            let _ = puente.plan_rest_f1(sesion, None);
            assert_eq!(*efectos.lock().unwrap(), [(0.0, rechazo)]);
        }
    }

    #[tokio::test]
    async fn comparar_f1_no_lee_con_una_resincronizacion_pendiente() {
        let puente = PuenteCuenta::con_sesion(1);
        assert!(puente.plan_rest_f1(1, None).is_some());
        let leida = std::cell::Cell::new(false);
        let lectura = async {
            leida.set(true);
            Err("no debia leer".to_string())
        };
        assert!(!comparar_rest_f1(&puente, 1, lectura, Pausa::PRIMER_FALLO).await);
        assert!(!leida.get(), "la lectura para comparar espera su turno");
    }
}
