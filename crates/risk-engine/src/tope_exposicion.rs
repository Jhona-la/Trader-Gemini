//! ARRANQUE-FRIO, arreglo 2 (r2, 2026-12-06) - TOPE EXPLICITO DE
//! EXPOSICION Y ACOTACION EN HOST: la suma de los nocionales abiertos mas la
//! orden nueva nunca supera `L * capital`, ni la cantidad enviada al host supera
//! la reserva del nucleo ni el techo de la envolvente para la sonda.
//!
//! # Configuracion
//!
//! `TG_APALANCAMIENTO_MAX_TAMANO`:
//! * sin definir => `Apagado`: comportamiento bit a bit identico a M en todo el flujo;
//! * numero finito y > 0 => `Activo(L)`: nocional total <= L * capital;
//! * cualquier otra cosa (vacio, texto, 0, negativo, NaN, inf, no Unicode) =>
//!   `Invalido`: falla cerrado, no entra ninguna orden nueva.
//!
//! Se lee al construir `RiskEngine` (`RiskEngine::new`).

/// Nombre de la variable de entorno.
pub const VARIABLE: &str = "TG_APALANCAMIENTO_MAX_TAMANO";

/// Tolerancia relativa para reconocer un multiplo entero del paso (paridad `executor.rs`).
const STEP_SNAP_REL_TOL: f64 = 1e-9;

/// Tolerancia relativa minima por representacion ULP entre `k * step` y `k / inv`.
const MIN_ULP_REL_TOL: f64 = 1e-12;

/// Estado del tope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TopeExposicion {
    /// Variable sin definir: no hay tope (bit a bit igual a M).
    Apagado,
    /// Nocional total <= L * capital.
    Activo(f64),
    /// Valor no utilizable: se rechaza toda orden nueva.
    Invalido,
}

impl TopeExposicion {
    /// Interpreta el valor crudo de texto (`None` = sin definir).
    pub fn desde_valor(valor: Option<&str>) -> Self {
        match valor {
            None => TopeExposicion::Apagado,
            Some(v) => match v.trim().parse::<f64>() {
                Ok(l) if l.is_finite() && l > 0.0 => TopeExposicion::Activo(l),
                _ => TopeExposicion::Invalido,
            },
        }
    }

    /// Interpreta un valor del sistema operativo (`None` = sin definir; no Unicode = `Invalido`).
    pub fn desde_valor_os(valor: Option<&std::ffi::OsStr>) -> Self {
        match valor {
            None => TopeExposicion::Apagado,
            Some(os) => match os.to_str() {
                Some(s) => Self::desde_valor(Some(s)),
                None => TopeExposicion::Invalido,
            },
        }
    }

    /// Lee `TG_APALANCAMIENTO_MAX_TAMANO` del entorno. Un valor no Unicode falla cerrado.
    pub fn desde_entorno() -> Self {
        Self::desde_valor_os(std::env::var_os(VARIABLE).as_deref())
    }
}

/// Que hacer con el nocional pedido frente a la cota.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecisionTope {
    /// La orden cabe (o el tope esta apagado): no se toca.
    SinCambio,
    /// La orden se recorta a este nocional (USD), que es >= el minimo.
    Recortar(f64),
    /// No cabe ni la orden minima, o el tope es invalido: se rechaza.
    Vetar,
}

/// Decision del limite definitivo de cantidad en el host.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecisionCantidad {
    /// La cantidad reservada cumple todas las cotas o `tope == Apagado`.
    SinCambio,
    /// Recorta la cantidad enviada a un multiplo ejecutable <= reserva, cota y sonda.
    Recortar(f64),
    /// Excede una cota sin lote ejecutable viable, o entradas invalidas: veto y rollback.
    Vetar,
}

/// Entradas completas para acotar la cantidad real en el host (`god_engine.rs`).
#[derive(Debug, Clone, Copy)]
pub struct RestriccionEnvio {
    pub tope: TopeExposicion,
    pub capital: f64,
    pub nocional_abierto: f64,
    pub qty_reservada: f64,
    pub precio_riesgo: f64,
    pub precio_entrada: f64,
    pub techo_envolvente: Option<f64>,
    pub step_size: f64,
    pub min_qty: f64,
    pub min_notional: f64,
}

#[inline]
fn exact_inverse(step: f64) -> f64 {
    let inv = 1.0 / step;
    let r = inv.round();
    if r >= 1.0 && (inv - r).abs() <= 1e-6 * r {
        r
    } else {
        inv
    }
}

/// Mayor cantidad multiplo de `step_size` que no supera `qty_deseada` ni
/// `techo_usd / precio_techo` (`q * precio_techo <= techo_usd`), nunca sube.
/// Devuelve `0.0` si las entradas no son utilizables o no cabe ni un paso.
pub fn cantidad_compatible_con_techo(
    qty_deseada: f64,
    techo_usd: f64,
    precio_techo: f64,
    step_size: f64,
) -> f64 {
    if !(qty_deseada.is_finite()
        && qty_deseada > 0.0
        && techo_usd.is_finite()
        && techo_usd > 0.0
        && precio_techo.is_finite()
        && precio_techo > 0.0
        && step_size.is_finite()
        && step_size > 0.0)
    {
        return 0.0;
    }
    let inv = exact_inverse(step_size);
    if !inv.is_finite() || inv <= 0.0 {
        return 0.0;
    }
    let qty_limite = techo_usd / precio_techo;
    let qty_cap = qty_deseada.min(qty_limite);
    if !qty_cap.is_finite() || qty_cap <= 0.0 {
        return 0.0;
    }
    let scaled = qty_cap * inv;
    if !scaled.is_finite() || scaled <= 0.0 {
        return 0.0;
    }
    let r = scaled.round();
    let mut pasos = if (scaled - r).abs() <= STEP_SNAP_REL_TOL * r.abs().max(1.0)
        && r >= 1.0
        && (r / inv) <= qty_deseada * (1.0 + MIN_ULP_REL_TOL)
        && (r / inv) * precio_techo <= techo_usd
    {
        r
    } else {
        scaled.floor()
    };
    while pasos >= 1.0 {
        let q = pasos / inv;
        if q.is_finite() && q > 0.0 && q <= qty_deseada && q * precio_techo <= techo_usd {
            return q;
        }
        pasos -= 1.0;
    }
    0.0
}

#[inline]
fn nocional_disponible(tope: TopeExposicion, nocional_abierto: f64, capital: f64) -> Option<f64> {
    let l = match tope {
        TopeExposicion::Apagado | TopeExposicion::Invalido => return None,
        TopeExposicion::Activo(l) => l,
    };
    if !(l.is_finite()
        && l > 0.0
        && nocional_abierto.is_finite()
        && nocional_abierto >= 0.0
        && capital.is_finite()
        && capital > 0.0)
    {
        return None;
    }
    let disponible = l * capital - nocional_abierto;
    if disponible.is_finite() {
        Some(disponible)
    } else {
        None
    }
}

/// Decide la orden nueva frente al tope (magnitudes puras en USD).
pub fn decidir(
    tope: TopeExposicion,
    nocional_pedido: f64,
    nocional_abierto: f64,
    capital: f64,
    nocional_minimo: f64,
) -> DecisionTope {
    if matches!(tope, TopeExposicion::Apagado) {
        return DecisionTope::SinCambio;
    }
    if !(nocional_pedido.is_finite()
        && nocional_pedido >= 0.0
        && nocional_minimo.is_finite()
        && nocional_minimo >= 0.0)
    {
        return DecisionTope::Vetar;
    }
    let Some(disponible) = nocional_disponible(tope, nocional_abierto, capital) else {
        return DecisionTope::Vetar;
    };
    if nocional_pedido <= disponible {
        return DecisionTope::SinCambio;
    }
    // Recortada bajo la orden minima: veto, nunca se sube al minimo.
    if disponible < nocional_minimo || disponible <= 0.0 {
        return DecisionTope::Vetar;
    }
    DecisionTope::Recortar(disponible)
}

/// Decide en el nucleo (`RiskEngine`) aplicando tambien el filtro de lote (`stepSize`,
/// `minQty`) sobre el mismo precio usado para medir la exposicion. Si `tope == Apagado`
/// no realiza calculo alguno (`SinCambio`).
#[allow(clippy::too_many_arguments)]
pub fn decidir_con_lote(
    tope: TopeExposicion,
    nocional_pedido: f64,
    nocional_abierto: f64,
    capital: f64,
    precio: f64,
    step_size: f64,
    min_qty: f64,
    nocional_minimo: f64,
) -> DecisionTope {
    if matches!(tope, TopeExposicion::Apagado) {
        return DecisionTope::SinCambio;
    }
    if !(precio.is_finite()
        && precio > 0.0
        && step_size.is_finite()
        && step_size > 0.0
        && min_qty.is_finite()
        && min_qty >= 0.0)
    {
        return DecisionTope::Vetar;
    }
    match decidir(
        tope,
        nocional_pedido,
        nocional_abierto,
        capital,
        nocional_minimo,
    ) {
        DecisionTope::SinCambio => DecisionTope::SinCambio,
        DecisionTope::Vetar => DecisionTope::Vetar,
        DecisionTope::Recortar(disponible) => {
            let q =
                cantidad_compatible_con_techo(disponible / precio, disponible, precio, step_size);
            let nocional_lote = q * precio;
            if q <= 0.0
                || q < min_qty * (1.0 - MIN_ULP_REL_TOL)
                || !nocional_lote.is_finite()
                || nocional_lote < nocional_minimo * (1.0 - MIN_ULP_REL_TOL)
            {
                DecisionTope::Vetar
            } else {
                DecisionTope::Recortar(nocional_lote)
            }
        }
    }
}

/// Acota la cantidad real enviada al host por `min(reserva, cota, techo de envolvente)`
/// respetando `step_size`, `min_qty` y `min_notional` tanto al precio de riesgo como al
/// precio de entrada. Cuando `tope == Apagado`, devuelve `SinCambio` para paridad M.
pub fn acotar_cantidad_envio(r: RestriccionEnvio) -> DecisionCantidad {
    acotar_cantidad_envio_con(r, |r, techo_usd| {
        cantidad_compatible_con_techo(
            r.qty_reservada,
            techo_usd,
            r.precio_riesgo.max(r.precio_entrada),
            r.step_size,
        )
    })
}

/// Guarda final con la precision de cantidad del filtro que usa el IOC.
pub fn acotar_cantidad_envio_decimal(
    r: RestriccionEnvio,
    decimales: Option<u8>,
) -> DecisionCantidad {
    acotar_cantidad_envio_con(r, |r, techo_usd| {
        decimales
            .and_then(|decimales| cantidad_decimal_compatible(r, techo_usd, decimales))
            .unwrap_or(0.0)
    })
}

// Se comparan los decimales de ida y vuelta de las cotas f64 con el texto del IOC.
fn componentes_decimales(valor: f64) -> Option<(u128, i32)> {
    let texto = format!("{valor:e}");
    let (mantisa, exponente) = texto.split_once('e')?;
    let exponente = exponente.parse::<i32>().ok()?;
    let (entero, fraccion) = mantisa.split_once('.').unwrap_or((mantisa, ""));
    let cifras = entero
        .bytes()
        .chain(fraccion.bytes())
        .fold(0_u128, |total, digito| {
            total * 10 + u128::from(digito - b'0')
        });
    Some((cifras, exponente - fraccion.len() as i32))
}

/// Proyecta limite / precio a unidades de texto antes de redondear a un lote.
fn unidades_decimales(limite: f64, precio: f64, decimales: u8, arriba: bool) -> Option<u128> {
    let (mut numerador, exp_limite) = componentes_decimales(limite)?;
    let (mut denominador, exp_precio) = componentes_decimales(precio)?;
    let exponente = exp_limite - exp_precio + i32::from(decimales);
    if exponente >= 0 {
        let Some(producto) = 10_u128
            .checked_pow(exponente as u32)
            .and_then(|factor| numerador.checked_mul(factor))
        else {
            // Aun dividido por la mantisa, supera las unidades exactas del IOC.
            return Some(u128::MAX);
        };
        numerador = producto;
    } else {
        let Some(producto) = 10_u128
            .checked_pow(exponente.unsigned_abs())
            .and_then(|factor| denominador.checked_mul(factor))
        else {
            // El cociente positivo es menor que una unidad.
            return Some(u128::from(arriba));
        };
        denominador = producto;
    }
    Some(if arriba {
        numerador.div_ceil(denominador)
    } else {
        numerador / denominador
    })
}

fn cantidad_decimal_compatible(r: RestriccionEnvio, techo_usd: f64, decimales: u8) -> Option<f64> {
    // El formateador IOC solo admite unidades enteras exactamente representables.
    let max_unidades = (1_u64 << f64::MANTISSA_DIGITS) - 1;
    let escala = 10_u64.checked_pow(u32::from(decimales))? as f64;
    let paso = (r.step_size * escala).round();
    if !(paso >= 1.0 && paso <= max_unidades as f64 && paso / escala == r.step_size) {
        return None;
    }
    let paso = paso as u64;
    let precio_max = r.precio_riesgo.max(r.precio_entrada);
    let precio_min = r.precio_riesgo.min(r.precio_entrada);
    let maximo = unidades_decimales(r.qty_reservada, 1.0, decimales, false)?
        .min(unidades_decimales(techo_usd, precio_max, decimales, false)?)
        .min(u128::from(max_unidades)) as u64;
    let minimo_cantidad = if r.min_qty > 0.0 {
        unidades_decimales(r.min_qty, 1.0, decimales, true)?
    } else {
        0
    };
    let minimo = minimo_cantidad.max(unidades_decimales(
        r.min_notional,
        precio_min,
        decimales,
        true,
    )?);

    let inv = exact_inverse(r.step_size);
    let mut unidades = maximo / paso * paso;
    while unidades > 0 && u128::from(unidades) >= minimo {
        let q = unidades as f64 / escala;
        if q <= r.qty_reservada && q * precio_max <= techo_usd {
            // Verifica la misma secuencia snap_floor -> format_decimal del IOC.
            let escalado = q * inv;
            let redondeado = escalado.round();
            let lotes =
                if (escalado - redondeado).abs() <= STEP_SNAP_REL_TOL * redondeado.abs().max(1.0) {
                    redondeado
                } else {
                    escalado.floor()
                };
            let unidades_ioc = (lotes / inv * escala).round();
            if unidades_ioc == unidades as f64 {
                return Some(q);
            }
            // Un inverso ajustado puede apartarse de la grilla por muchos lotes.
            if inv != r.step_size.recip() {
                return None;
            }
        }
        unidades -= paso;
    }
    None
}

fn acotar_cantidad_envio_con(
    r: RestriccionEnvio,
    acotar: impl FnOnce(RestriccionEnvio, f64) -> f64,
) -> DecisionCantidad {
    if matches!(r.tope, TopeExposicion::Apagado) {
        return DecisionCantidad::SinCambio;
    }
    if !(r.qty_reservada.is_finite()
        && r.qty_reservada > 0.0
        && r.precio_riesgo.is_finite()
        && r.precio_riesgo > 0.0
        && r.precio_entrada.is_finite()
        && r.precio_entrada > 0.0
        && r.step_size.is_finite()
        && r.step_size > 0.0
        && r.min_qty.is_finite()
        && r.min_qty >= 0.0
        && r.min_notional.is_finite()
        && r.min_notional > 0.0)
    {
        return DecisionCantidad::Vetar;
    }
    let Some(disponible) = nocional_disponible(r.tope, r.nocional_abierto, r.capital) else {
        return DecisionCantidad::Vetar;
    };
    if disponible <= 0.0 {
        return DecisionCantidad::Vetar;
    }
    let techo_usd = match r.techo_envolvente {
        Some(t) if t.is_finite() && t > 0.0 => disponible.min(t),
        Some(_) => return DecisionCantidad::Vetar,
        None => disponible,
    };
    let cumple_minimo = |q: f64| -> bool {
        q.is_finite()
            && q > 0.0
            && q >= r.min_qty * (1.0 - MIN_ULP_REL_TOL)
            && q * r.precio_entrada >= r.min_notional
            && q * r.precio_riesgo >= r.min_notional
    };
    let q_acotada = acotar(r, techo_usd);
    if q_acotada <= 0.0
        || q_acotada > r.qty_reservada
        || !cumple_minimo(q_acotada)
        || q_acotada * r.precio_entrada > techo_usd
        || q_acotada * r.precio_riesgo > techo_usd
    {
        DecisionCantidad::Vetar
    } else if q_acotada == r.qty_reservada {
        DecisionCantidad::SinCambio
    } else {
        DecisionCantidad::Recortar(q_acotada)
    }
}

fn nocional_abierto_con_exclusion(
    arena: &quantum_arena::GlobalArena,
    excluir: Option<(usize, usize)>,
) -> f64 {
    use std::sync::atomic::Ordering::Relaxed;
    let mut total = 0.0;
    for (c_idx, coin) in arena.coins.iter().enumerate() {
        let precio_actual = coin.current_price.load(Relaxed);
        for (s_idx, p) in coin.positions.slots().iter().enumerate() {
            if excluir == Some((c_idx, s_idx)) || !p.is_open() {
                continue;
            }
            let qty = p.quantity.load(Relaxed).abs();
            let precio = if precio_actual.is_finite() && precio_actual > 0.0 {
                precio_actual
            } else {
                p.entry_price.load(Relaxed)
            };
            let n = qty * precio;
            if n.is_finite() && n > 0.0 {
                total += n;
            } else if !n.is_finite() {
                return f64::INFINITY; // posicion corrupta: fallar cerrado
            }
        }
    }
    total
}

/// Suma de los nocionales abiertos de la cartera, a precio actual de cada moneda
/// (o el de entrada si no hay precio actual valido).
pub fn nocional_abierto(arena: &quantum_arena::GlobalArena) -> f64 {
    nocional_abierto_con_exclusion(arena, None)
}

/// Como [`nocional_abierto`], excluyendo una ranura concreta (`(coin_id, slot)`),
/// usada por el host despues de que el nucleo haya abierto la reserva en curso.
pub fn nocional_abierto_sin_ranura(
    arena: &quantum_arena::GlobalArena,
    coin_id: usize,
    slot: usize,
) -> f64 {
    nocional_abierto_con_exclusion(arena, Some((coin_id, slot)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_variable_se_interpreta_y_falla_cerrado() {
        assert_eq!(TopeExposicion::desde_valor(None), TopeExposicion::Apagado);
        assert_eq!(
            TopeExposicion::desde_valor_os(None),
            TopeExposicion::Apagado
        );
        assert_eq!(
            TopeExposicion::desde_valor(Some("3")),
            TopeExposicion::Activo(3.0)
        );
        assert_eq!(
            TopeExposicion::desde_valor(Some(" 1.5 ")),
            TopeExposicion::Activo(1.5)
        );
        for malo in [
            "", " ", "0", "-1", "-0.5", "abc", "1_0", "NaN", "inf", "-inf", "1e400",
        ] {
            assert_eq!(
                TopeExposicion::desde_valor(Some(malo)),
                TopeExposicion::Invalido,
                "{malo:?} debe fallar cerrado"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let no_utf8 = std::ffi::OsStr::from_bytes(&[0xff, 0xfe]);
            assert_eq!(
                TopeExposicion::desde_valor_os(Some(no_utf8)),
                TopeExposicion::Invalido
            );
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            let sustituto_aislado = std::ffi::OsString::from_wide(&[0xD800]);
            assert_eq!(
                TopeExposicion::desde_valor_os(Some(sustituto_aislado.as_os_str())),
                TopeExposicion::Invalido
            );
        }
    }

    #[test]
    fn apagado_no_toca_nada_e_invalido_veta_todo() {
        assert_eq!(
            decidir(TopeExposicion::Apagado, 1e9, 1e9, 50.0, 5.1),
            DecisionTope::SinCambio
        );
        assert_eq!(
            decidir(TopeExposicion::Invalido, 1.0, 0.0, 50.0, 0.5),
            DecisionTope::Vetar
        );
        assert_eq!(
            acotar_cantidad_envio(RestriccionEnvio {
                tope: TopeExposicion::Apagado,
                capital: 50.0,
                nocional_abierto: 49.0,
                qty_reservada: 0.20,
                precio_riesgo: 100.0,
                precio_entrada: 100.0,
                techo_envolvente: Some(5.0),
                step_size: 0.001,
                min_qty: 0.001,
                min_notional: 5.0,
            }),
            DecisionCantidad::SinCambio
        );
        assert_eq!(
            acotar_cantidad_envio(RestriccionEnvio {
                tope: TopeExposicion::Invalido,
                capital: 50.0,
                nocional_abierto: 0.0,
                qty_reservada: 0.05,
                precio_riesgo: 100.0,
                precio_entrada: 100.0,
                techo_envolvente: Some(5.0),
                step_size: 0.001,
                min_qty: 0.001,
                min_notional: 5.0,
            }),
            DecisionCantidad::Vetar
        );
    }

    #[test]
    fn recorta_hasta_l_por_c_y_veta_bajo_el_minimo() {
        let t = TopeExposicion::Activo(1.0);
        // Cabe.
        assert_eq!(decidir(t, 30.0, 10.0, 50.0, 5.1), DecisionTope::SinCambio);
        // No cabe: se recorta a lo disponible.
        assert_eq!(
            decidir(t, 166.0, 0.0, 50.0, 5.1),
            DecisionTope::Recortar(50.0)
        );
        assert_eq!(
            decidir(t, 166.0, 30.0, 50.0, 5.1),
            DecisionTope::Recortar(20.0)
        );
        // Disponible exactamente en el minimo: recorta al minimo.
        assert_eq!(
            decidir(t, 10.0, 44.9, 50.0, 5.1),
            DecisionTope::Recortar(50.0 - 44.9)
        );
        // Lo disponible queda bajo la orden minima: veto, no se sube.
        assert_eq!(decidir(t, 10.0, 46.0, 50.0, 5.1), DecisionTope::Vetar);
        // Cartera llena: veto.
        assert_eq!(decidir(t, 5.1, 50.0, 50.0, 5.1), DecisionTope::Vetar);
        // Entradas corruptas con tope activo: veto.
        assert_eq!(decidir(t, f64::NAN, 0.0, 50.0, 5.1), DecisionTope::Vetar);
        assert_eq!(
            decidir(t, 10.0, f64::INFINITY, 50.0, 5.1),
            DecisionTope::Vetar
        );
        assert_eq!(decidir(t, 10.0, 0.0, 0.0, 5.1), DecisionTope::Vetar);
    }

    #[test]
    fn acotar_cantidad_envio_acota_reserva_cota_y_sonda_y_veta_bajo_minimo() {
        // Sonda con techo de envolvente 5 USD cuando el nucleo reservo 20 USD (0.20 a 100 USD).
        let rec = acotar_cantidad_envio(RestriccionEnvio {
            tope: TopeExposicion::Activo(1.0),
            capital: 50.0,
            nocional_abierto: 0.0,
            qty_reservada: 0.20,
            precio_riesgo: 100.0,
            precio_entrada: 100.0,
            techo_envolvente: Some(5.0),
            step_size: 0.001,
            min_qty: 0.001,
            min_notional: 5.0,
        });
        assert_eq!(rec, DecisionCantidad::Recortar(0.05));

        // Precio de marcado 102 y entrada 99.8, lote 0.01, cota 5.1: q_max<=5.1/102 da 0.04 (0.04*99.8<5) => veto.
        let veto_lote = acotar_cantidad_envio(RestriccionEnvio {
            tope: TopeExposicion::Activo(5.1 / 50.0),
            capital: 50.0,
            nocional_abierto: 0.0,
            qty_reservada: 0.06,
            precio_riesgo: 102.0,
            precio_entrada: 99.8,
            techo_envolvente: None,
            step_size: 0.01,
            min_qty: 0.01,
            min_notional: 5.0,
        });
        assert_eq!(veto_lote, DecisionCantidad::Vetar);

        // Risk=100, entrada=100.2, min_qty=0.051, step=0.001, cota=5.1 => 0.050 < min_qty => veto.
        let veto_min_qty = acotar_cantidad_envio(RestriccionEnvio {
            tope: TopeExposicion::Activo(5.1 / 50.0),
            capital: 50.0,
            nocional_abierto: 0.0,
            qty_reservada: 0.051,
            precio_riesgo: 100.0,
            precio_entrada: 100.2,
            techo_envolvente: None,
            step_size: 0.001,
            min_qty: 0.051,
            min_notional: 5.0,
        });
        assert_eq!(veto_min_qty, DecisionCantidad::Vetar);
    }

    #[test]
    fn acotar_cantidad_decimal_recorta_el_ioc_y_veta_bajo_el_minimo() {
        let reserva = f64::from_bits(0.27_f64.to_bits() - 1);
        let techo = reserva * 100.0;
        let restriccion = RestriccionEnvio {
            tope: TopeExposicion::Activo(techo),
            capital: 1.0,
            nocional_abierto: 0.0,
            qty_reservada: reserva,
            precio_riesgo: 100.0,
            precio_entrada: 100.0,
            techo_envolvente: Some(techo),
            step_size: 0.03,
            min_qty: 0.03,
            min_notional: 5.0,
        };
        assert_eq!(
            acotar_cantidad_envio_decimal(restriccion, Some(2)),
            DecisionCantidad::Recortar(0.24),
        );
        assert_eq!(
            acotar_cantidad_envio_decimal(
                RestriccionEnvio {
                    min_notional: 25.0,
                    ..restriccion
                },
                Some(2),
            ),
            DecisionCantidad::Vetar,
        );
    }

    #[test]
    fn acotar_cantidad_revalida_despues_del_redondeo_ioc() {
        let snap_reserva_cota = acotar_cantidad_envio(RestriccionEnvio {
            tope: TopeExposicion::Activo(1.0),
            capital: 50.0,
            nocional_abierto: 44.9,
            qty_reservada: 0.05099999999,
            precio_riesgo: 100.0,
            precio_entrada: 100.00000001960782,
            techo_envolvente: None,
            step_size: 0.001,
            min_qty: 0.001,
            min_notional: 5.0,
        });
        assert_eq!(snap_reserva_cota, DecisionCantidad::Recortar(0.05));

        let reserva_un_ulp_bajo_el_lote = acotar_cantidad_envio(RestriccionEnvio {
            tope: TopeExposicion::Activo(1.0),
            capital: 50.0,
            nocional_abierto: 0.0,
            qty_reservada: f64::from_bits(0.051_f64.to_bits() - 1),
            precio_riesgo: 100.0,
            precio_entrada: 100.0,
            techo_envolvente: None,
            step_size: 0.001,
            min_qty: 0.001,
            min_notional: 5.0,
        });
        assert_eq!(
            reserva_un_ulp_bajo_el_lote,
            DecisionCantidad::Recortar(0.05)
        );

        let bajo_minimo = acotar_cantidad_envio(RestriccionEnvio {
            tope: TopeExposicion::Activo(5.25 / 50.0),
            capital: 50.0,
            nocional_abierto: 0.0,
            qty_reservada: 0.051,
            precio_riesgo: 100.0,
            precio_entrada: 100.0,
            techo_envolvente: None,
            step_size: 0.02,
            min_qty: 0.02,
            min_notional: 5.0,
        });
        assert_eq!(bajo_minimo, DecisionCantidad::Vetar);

        let lote_positivo = acotar_cantidad_envio(RestriccionEnvio {
            tope: TopeExposicion::Activo(6.25 / 50.0),
            capital: 50.0,
            nocional_abierto: 0.0,
            qty_reservada: 0.061,
            precio_riesgo: 100.0,
            precio_entrada: 100.0,
            techo_envolvente: None,
            step_size: 0.02,
            min_qty: 0.02,
            min_notional: 5.0,
        });
        assert_eq!(lote_positivo, DecisionCantidad::Recortar(0.06));
    }
}
