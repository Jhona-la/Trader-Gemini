//! Reparto fijo durante la vida de los dos procesos. Las cuentas de margen
//! y la conciliación conservan la vista completa del exchange.
use std::collections::BTreeSet;
use std::sync::OnceLock;

#[derive(PartialEq)]
struct Reparto {
    bot: BTreeSet<String>,
    parte: f64,
}

static PLAN: OnceLock<Option<Reparto>> = OnceLock::new();

fn valido(s: &str) -> bool {
    s.len() > 4 && s.ends_with("USDT") && s.bytes().all(|c| c.is_ascii_alphanumeric())
}

fn leer(lista: Option<&str>, parte: Option<&str>) -> Result<Option<Reparto>, String> {
    let (lista, parte) = match (lista, parte) {
        (None, None) => return Ok(None),
        (Some(l), Some(p)) => (l, p),
        _ => return Err("TG_MONEDAS_BOT y TG_PARTE_CAPITAL deben venir juntas".into()),
    };
    let parte = parte
        .trim()
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|p| *p > 0.0 && *p < 1.0)
        .ok_or("TG_PARTE_CAPITAL debe estar entre 0 y 1, sin incluirlos")?;
    let mut bot = BTreeSet::new();
    for nombre in lista.split(',') {
        let s = nombre.trim().to_ascii_uppercase();
        if !valido(&s) || !bot.insert(s) {
            return Err(
                "TG_MONEDAS_BOT debe contener contratos USDT distintos, separados por comas".into(),
            );
        }
    }
    Ok(Some(Reparto { bot, parte }))
}

/// Se llama al arrancar cada binario, antes de las consultas privadas.
/// Un error de configuración no permite iniciar el proceso en modo exclusivo.
pub fn inicializar() -> Result<(), String> {
    let variable = |nombre: &str| {
        std::env::var_os(nombre)
            .map(|v| v.into_string().map_err(|_| format!("{nombre} no es texto")))
            .transpose()
    };
    let plan = leer(
        variable("TG_MONEDAS_BOT")?.as_deref(),
        variable("TG_PARTE_CAPITAL")?.as_deref(),
    )?;
    match PLAN.set(plan) {
        Ok(()) => Ok(()),
        Err(otra) if PLAN.get() == Some(&otra) => Ok(()),
        Err(_) => Err("El reparto ya estaba fijado".into()),
    }
}

#[cfg(test)]
std::thread_local! {
    static PRUEBA: std::cell::RefCell<Option<Reparto>> = const { std::cell::RefCell::new(None) };
}

fn consultar<T>(f: impl FnOnce(Option<&Reparto>) -> T) -> T {
    #[cfg(test)]
    if PRUEBA.with(|p| p.borrow().is_some()) {
        return PRUEBA.with(|p| f(p.borrow().as_ref()));
    }
    f(PLAN.get().and_then(Option::as_ref))
}

pub fn activo() -> bool {
    consultar(|r| r.is_some())
}

pub fn fraccion_bot() -> Option<f64> {
    consultar(|r| r.map(|r| r.parte))
}

pub fn parte_cartera(total: f64) -> f64 {
    fraccion_bot().map_or(total, |p| total * (1.0 - p))
}

pub fn del_bot(s: &str) -> bool {
    consultar(|r| {
        r.is_none_or(|r| {
            r.bot.contains(s)
                || (s.bytes().any(|c| c.is_ascii_lowercase())
                    && r.bot.iter().any(|m| m.eq_ignore_ascii_case(s)))
        })
    })
}

/// Candidato, además se exige su presencia en el catálogo apto de cartera.
pub fn de_cartera(s: &str) -> bool {
    consultar(|r| {
        r.is_none_or(|r| {
            let s = s.to_ascii_uppercase();
            valido(&s) && !r.bot.contains(&s)
        })
    })
}

#[cfg(test)]
pub(crate) fn con_lista_prueba<T>(lista: &[&str], f: impl FnOnce() -> T) -> T {
    struct Restaurar(Option<Reparto>);
    impl Drop for Restaurar {
        fn drop(&mut self) {
            PRUEBA.with(|p| p.replace(self.0.take()));
        }
    }
    let plan = leer(Some(&lista.join(",")), Some("0.5")).unwrap();
    let _antes = Restaurar(PRUEBA.with(|p| p.replace(plan)));
    f()
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn sin_variables_se_conserva_el_modo_exclusivo() {
        assert!(leer(None, None).unwrap().is_none());
        assert!(!activo());
        assert!(del_bot("X") && de_cartera("X"));
        assert_eq!(parte_cartera(1650.0), 1650.0);
    }

    #[test]
    fn configuracion_incompleta_aborta() {
        assert!(leer(Some("BTCUSDT"), None).is_err());
        assert!(leer(None, Some("0,5")).is_err());
    }

    #[test]
    fn lista_vacia_o_ambigua_aborta() {
        for s in [
            "",
            "USDT",
            "BTCUSDT,",
            "BTCUSDT,btcusdt",
            "BTC-USDT",
            "BTCUSDC",
        ] {
            assert!(leer(Some(s), Some("0.5")).is_err());
        }
    }

    #[test]
    fn fracciones_que_no_dejan_dinero_a_ambos_abortan() {
        for p in ["", "-1", "NaN", "inf", "0", "1", "1,5", "0,5,1"] {
            assert!(leer(Some("BTCUSDT"), Some(p)).is_err());
        }
    }

    #[test]
    fn comparte_lista_sin_distinguir_mayusculas() {
        con_lista_prueba(&["btcUSDT", " ETHUSDT "], || {
            assert!(del_bot("btcusdt") && del_bot("ETHUSDT"));
            assert!(!de_cartera("BTCUSDT") && !de_cartera("ethusdt"));
            assert!(de_cartera("SOLUSDT") && !del_bot("SOLUSDT"));
        });
    }

    #[test]
    fn ningun_dueno_para_una_fila_sin_simbolo() {
        con_lista_prueba(&["BTCUSDT"], || {
            for s in ["", "EUR", "BTCUSDT "] {
                assert!(!de_cartera(s) && !del_bot(s));
            }
        });
    }

    #[test]
    fn coma_decimal_y_factor_complementario() {
        let r = leer(Some("BTCUSDT"), Some("0,25")).unwrap().unwrap();
        assert_eq!(r.parte, 0.25);
        assert_eq!(1650.0 * (1.0 - r.parte), 1237.5);
    }

    #[test]
    fn ambas_partes_siguen_el_saldo() {
        con_lista_prueba(&["BTCUSDT"], || {
            for (saldo, parte) in [(1650.0, 825.0), (1550.0, 775.0), (1750.0, 875.0)] {
                assert_eq!(parte_cartera(saldo), parte);
                assert_eq!(saldo * fraccion_bot().unwrap(), parte);
            }
        });
    }

    #[test]
    fn las_55_ajenas_no_son_del_bot() {
        con_lista_prueba(&["BTCUSDT"], || {
            let ajenas: Vec<_> = (0..55).map(|i| format!("MONEDA{i}USDT")).collect();
            assert_eq!(ajenas.iter().filter(|s| del_bot(s)).count(), 0);
            assert_eq!(ajenas.iter().filter(|s| de_cartera(s)).count(), 55);
        });
    }
}
