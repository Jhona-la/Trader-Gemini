//! Con la bolsa abierta, qué regla manda según el dinero que haya. Con poco pagan muchas órdenes pequeñas que salen pronto. Con
//! mucho pagan pocas, las que más prometen, y aguantadas casi toda la noche. Las cifras y los contratos que no pagan se eligen
//! cada noche con las noches pasadas, y llegan en un archivo firmado. PREREGISTRO_EL_REPARTIDOR.md.
use super::*;
use strategy_core::bolsa_abierta;

/// Lo que manda desde cierto dinero. Lo que no se dice va como siempre.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Manda {
    /// Desde cuánto dinero en la cuenta, en dólares.
    desde: f64,
    /// Lo más que se pone en un contrato, en dólares: una orden más grande sólo se llena cuando el precio se va en contra.
    pub(super) dolares: f64,
    /// De lo que se negocia de un contrato en un día, la parte que se lleva como mucho.
    pub(super) suyo: f64,
    /// Lo más que se añade a un contrato en cada decisión: esta parte de la cuenta, y en dólares ni menos que lo segundo ni más
    /// que lo tercero. Una orden grande sólo se llena entera cuando quien la llena sabe algo.
    parte: Option<[f64; 3]>,
    /// Cuántas de esas partes se sueltan en cada decisión de lo que ya no se quiere. Con cero, se suelta entero.
    suelta: f64,
    /// Los puntos básicos que hacen falta para entrar o completar, y los minutos que tiene que llevar dando señal del mismo
    /// lado: las que acaban de empezar casi no ganan.
    pub(super) nota: f64,
    pub(super) senal: u64,
    /// Los minutos antes de que abra Nueva York en que ya no se entra: lo que se compra entonces se lleva la apertura encima.
    pub(super) antes: u64,
    /// Los minutos que se aguanta lo que se lleva, si la nota no va más de estos puntos básicos en contra.
    pub(super) aguanta: u64,
    pub(super) contra: f64,
    /// Lo que se lleva espera en el libro a venderse a estos puntos básicos, más dos veces lo que diga la nota. Con cero, no se
    /// pone a la venta.
    pub(super) gana: f64,
    /// Lo más que se inclina hacia un lado lo que se lleva, en partes de lo que se pone entre todos. Se mira con todo lo que le
    /// falta a cada contrato, y no con la parte de esta decisión: por partes entran más del mismo lado, y en las 36 noches de
    /// octubre a diciembre eso ganaba menos con más dinero y las noches malas eran peores.
    pub(super) inclina: f64,
    /// La entrada que promete estos puntos básicos o más, una vez llena, no espera en el libro: coge en cada decisión lo que haya
    /// al mejor precio del otro lado, hasta estos dólares. [`strategy_core::bolsa_abierta::Dia::coge`].
    pub(super) cruza: Option<[f64; 2]>,
}

impl Default for Manda {
    fn default() -> Self {
        Self {
            desde: 0.0,
            dolares: f64::INFINITY,
            suyo: strategy_core::bolsa_cerrada::DE_SU_DINERO,
            parte: None,
            suelta: 0.0,
            nota: bolsa_abierta::ENTRA,
            senal: 0,
            antes: 30,
            aguanta: bolsa_abierta::AGUANTA_MS / MINUTO_MS,
            contra: bolsa_abierta::ENTRA,
            gana: bolsa_abierta::GANA[1],
            inclina: strategy_core::bolsa_cerrada::DE_GOLPE,
            cruza: None,
        }
    }
}

impl Manda {
    /// Lo de siempre, con este tope en dólares si lo hay.
    pub(super) fn siempre(dolares: Option<f64>) -> Self {
        Self {
            dolares: dolares.unwrap_or(f64::INFINITY),
            ..Default::default()
        }
    }

    fn vale(&self) -> bool {
        let parte = |[de, menos, mas]: [f64; 3]| {
            (0.0..=1.0).contains(&de) && 10.0 <= menos && menos <= mas && mas.is_finite()
        };
        (0.0..f64::INFINITY).contains(&self.desde)
            && self.dolares >= 10.0
            && (0.0005..=0.05).contains(&self.suyo)
            && self.parte.is_none_or(parte)
            && (self.suelta == 0.0 || self.parte.is_some() && (1.0..=20.0).contains(&self.suelta))
            && (bolsa_abierta::ENTRA..=100.0).contains(&self.nota)
            && self.senal <= 240
            && (30..=570).contains(&self.antes)
            && (15..=600).contains(&self.aguanta)
            && (bolsa_abierta::ENTRA..=100.0).contains(&self.contra)
            && (self.gana == 0.0 || (5.0..=200.0).contains(&self.gana))
            && (0.05..=0.5).contains(&self.inclina)
            && (self.cruza).is_none_or(|[puntos, dolares]| {
                (15.0..=200.0).contains(&puntos) && (10.0..=1_000.0).contains(&dolares)
            })
    }

    /// Lo más que se pone en un contrato, en dólares, si hay tope.
    pub(super) fn tope(&self) -> Option<f64> {
        Some(self.dolares).filter(|x| x.is_finite())
    }

    /// Lo más que se añade a un contrato de una vez con esta cuenta, en dólares, si se entra por partes.
    pub(super) fn partes(&self, cuenta: f64) -> Option<f64> {
        (self.parte).map(|[de, menos, mas]| (de * cuenta).clamp(menos, mas))
    }

    /// Lo más que se pone en un contrato si se entra de una vez, en dólares.
    pub(super) fn una_vez(&self, cuenta: f64) -> Option<f64> {
        (self.tope().into_iter().chain(self.partes(cuenta))).reduce(f64::min)
    }

    /// De lo que se lleva, `hay`, y a lo que hay que llegar, a cuánto se llega en esta decisión. Todo, en partes del total. El
    /// último trozo se lleva lo que quede si no da para otro.
    pub(super) fn a_trozos(&self, peso: f64, hay: f64, cuenta: f64, total: f64) -> f64 {
        let trozo = self.partes(cuenta).map(|x| x * self.suelta / total);
        let sobra = hay.abs() - (peso * hay.signum()).max(0.0);
        match trozo.filter(|x| *x > 0.0 && peso.is_finite()) {
            Some(x) if sobra > x && hay.abs() > 1.6 * x => hay - hay.signum() * x,
            _ => peso,
        }
    }
}

/// Las reglas por orden de dinero, y los contratos en los que no se abre con la bolsa abierta porque ahí no pagan.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Repartidor {
    #[serde(default)]
    pub(super) quita: BTreeSet<String>,
    reglas: Vec<Manda>,
}

impl Repartidor {
    pub(super) fn lee(bytes: &[u8]) -> Option<Self> {
        let r: Self = serde_json::from_slice(bytes).ok()?;
        let suben = r.reglas.windows(2).all(|p| p[0].desde < p[1].desde);
        let bien = r.reglas.first()?.desde == 0.0
            && suben
            && r.reglas.iter().all(Manda::vale)
            && r.quita.iter().all(|s| contrato_usdt(s));
        bien.then_some(r)
    }

    /// Cuál manda con esa cuenta, y su sitio en la lista. La que ya mandaba sigue hasta que el dinero se aparta un diez por
    /// ciento de su escalón, para no cambiar de regla en cada vaivén.
    pub(super) fn manda(&self, cuenta: f64, antes: Option<usize>) -> (usize, Manda) {
        let r = &self.reglas;
        let sigue = |i: &usize| {
            let techo = r.get(i + 1).map_or(f64::INFINITY, |x| 1.1 * x.desde);
            r.get(*i).is_some_and(|x| 0.9 * x.desde <= cuenta) && cuenta < techo
        };
        let toca = || r.iter().rposition(|x| x.desde <= cuenta).unwrap_or(0);
        let i = antes.filter(sigue).unwrap_or_else(toca);
        (i, r[i])
    }
}

/// La regla de entre semana, si se pide. Sin archivo ni huella, `None`: como siempre.
pub fn repartidor(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
) -> Resultado<Option<Arc<Repartidor>>> {
    let Some((bytes, huella)) = firmado(ruta, firmada)? else {
        return Ok(None);
    };
    let r = Repartidor::lee(&bytes).ok_or("la regla de entre semana está dañada")?;
    let (n, quita) = (r.reglas.len(), r.quita.len());
    println!("BOLSA REPARTIDOR reglas={n} quita={quita} sha256={huella}");
    Ok(Some(Arc::new(r)))
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    fn lee(v: Value) -> Option<Repartidor> {
        Repartidor::lee(v.to_string().as_bytes())
    }

    /// El caso que debe fallar: un archivo con una cifra que no vale, un nombre mal escrito o sin regla para el poco dinero
    /// arranca como si nada.
    #[test]
    fn la_regla_se_escribe_entera_y_con_cifras_que_valgan() {
        let siempre = lee(json!({"reglas": [{}]})).unwrap();
        assert_eq!(siempre.manda(50.0, None), (0, Manda::siempre(None)));
        assert!(siempre.quita.is_empty());
        let r = lee(json!({"quita": ["AUSDT"], "reglas": [
            {"dolares": 400, "parte": [0.05, 60, 1500], "aguanta": 120, "gana": 40},
            {"desde": 700, "dolares": 32000, "suyo": 0.01, "parte": [0.05, 60, 1500], "suelta": 2, "nota": 14, "senal": 8,
             "antes": 150, "aguanta": 480, "contra": 30, "gana": 0}]}));
        let r = r.unwrap();
        assert_eq!(r.quita, BTreeSet::from(["AUSDT".to_owned()]));
        let (i, m) = r.manda(6_550.0, None);
        assert_eq!((i, m.partes(6_550.0)), (1, Some(327.5)));
        assert_eq!(r.manda(50.0, None).1.partes(50.0), Some(60.0));
        assert_eq!(m.partes(1e6), Some(1_500.0));
        assert_eq!(m.una_vez(1e6), Some(1_500.0));
        assert_eq!(r.manda(50.0, None).1.una_vez(50.0), Some(60.0));
        assert_eq!(Manda::siempre(Some(40.0)).una_vez(50.0), Some(40.0));
        assert_eq!(Manda::siempre(None).una_vez(50.0), None);
        for (campo, valen, no_valen) in [
            ("dolares", vec![json!(10)], vec![json!(9), json!("10")]),
            ("suyo", vec![json!(0.02)], vec![json!(0.0), json!(0.06)]),
            (
                "parte",
                vec![json!([0, 10, 10])],
                vec![
                    json!([0, 9, 10]),
                    json!([0.1, 20, 10]),
                    json!([2, 10, 20]),
                    json!(60),
                ],
            ),
            // Sin partes no se sabe de cuánto es un trozo
            ("suelta", vec![json!(0)], vec![json!(2)]),
            ("nota", vec![json!(100)], vec![json!(5), json!(101)]),
            ("senal", vec![json!(240)], vec![json!(241), json!(-1)]),
            ("antes", vec![json!(570)], vec![json!(29), json!(571)]),
            (
                "aguanta",
                vec![json!(15), json!(600)],
                vec![json!(14), json!(601)],
            ),
            ("contra", vec![json!(30)], vec![json!(5), json!(101)]),
            ("gana", vec![json!(0), json!(5)], vec![json!(4), json!(201)]),
            ("inclina", vec![json!(0.15)], vec![json!(0.0), json!(0.6)]),
            (
                "cruza",
                vec![json!([15, 10]), json!([200, 1000])],
                vec![
                    json!([14, 150]),
                    json!([45, 9]),
                    json!([45, 1001]),
                    json!(45),
                ],
            ),
            ("desde", vec![], vec![json!(1), json!(-1)]),
            ("otra", vec![], vec![json!(1)]),
        ] {
            for (x, vale) in
                (valen.iter().map(|x| (x, true))).chain(no_valen.iter().map(|x| (x, false)))
            {
                let r = lee(json!({"reglas": [{campo: x}]}));
                assert_eq!(r.is_some(), vale, "{campo} {x}");
            }
        }
        assert!(lee(json!({"reglas": []})).is_none());
        assert!(lee(json!({"reglas": [{}, {"desde": 700}, {"desde": 700}]})).is_none());
        assert!(lee(json!({"quita": ["ausdt"], "reglas": [{}]})).is_none());
        assert!(repartidor(None, Some("sola".into())).is_err());
    }

    /// El caso que debe fallar: con la cuenta en el escalón, cada vaivén cambia de regla y lo que se aguantaba se suelta.
    #[test]
    fn la_que_manda_sigue_mientras_el_dinero_ronda_su_escalon() {
        let r = lee(json!({"reglas": [{}, {"desde": 700}, {"desde": 10_000}]})).unwrap();
        for (cuenta, antes, manda) in [
            (699.0, None, 0),
            (700.0, None, 1),
            (769.0, Some(0), 0),
            (771.0, Some(0), 1),
            (631.0, Some(1), 1),
            (629.0, Some(1), 0),
            (50_000.0, Some(0), 2),
            (50.0, Some(2), 0),
            // De un archivo con más reglas que éste
            (800.0, Some(7), 1),
        ] {
            assert_eq!(r.manda(cuenta, antes).0, manda, "{cuenta} {antes:?}");
        }
    }

    /// Con una cuenta de mil, trozos de 120. El caso que debe fallar: soltar de golpe, o dejar un resto que no da para otra orden.
    #[test]
    fn lo_que_ya_no_se_quiere_se_suelta_en_trozos() {
        let m = Manda {
            parte: Some([0.05, 60.0, 1_500.0]),
            suelta: 2.0,
            ..Default::default()
        };
        for (peso, hay, queda) in [
            (0.0, 0.6, 0.48),
            (0.0, -0.6, -0.48),
            (0.0, 0.19, 0.0),
            (0.5, 0.6, 0.5),
            (0.3, 0.6, 0.48),
            // Del otro lado primero se vacía
            (-0.4, 0.6, 0.48),
            (0.8, 0.6, 0.8),
            (0.4, 0.0, 0.4),
        ] {
            let va = m.a_trozos(peso, hay, 1_000.0, 1_000.0);
            assert!((va - queda).abs() < 1e-12, "{peso} {hay}: {va}");
        }
        assert!(m.a_trozos(f64::NAN, 0.6, 1_000.0, 1_000.0).is_nan());
        let entero = Manda { suelta: 0.0, ..m };
        assert_eq!(entero.a_trozos(0.0, 0.6, 1_000.0, 1_000.0), 0.0);
    }
}
