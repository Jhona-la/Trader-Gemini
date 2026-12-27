//! Tramos USD-M de la cuenta. Una tabla completa por publicación.
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct Tramo {
    #[serde(rename = "notionalFloor")]
    piso: f64,
    #[serde(rename = "notionalCap")]
    pub techo: f64,
    #[serde(rename = "initialLeverage", skip_serializing_if = "Option::is_none")]
    pub palanca: Option<u8>,
    #[serde(rename = "maintMarginRatio")]
    pub tasa: f64,
    #[serde(rename = "cum")]
    deduccion: f64,
}

impl Tramo {
    /// Valores ya ajustados por el coeficiente de la cuenta.
    pub fn piso(&self) -> f64 {
        self.piso
    }

    pub fn deduccion(&self) -> f64 {
        self.deduccion
    }
}

#[derive(Deserialize)]
struct Contrato {
    #[serde(rename = "symbol")]
    simbolo: String,
    #[serde(rename = "notionalCoef")]
    coeficiente: Option<f64>,
    #[serde(rename = "brackets")]
    tramos: Vec<Tramo>,
}

pub type Tablas = HashMap<String, Vec<Tramo>>;

pub fn leer(texto: &str) -> Result<Tablas, String> {
    let filas: Vec<Contrato> = serde_json::from_str(texto).map_err(|e| e.to_string())?;
    let mut tablas = Tablas::new();
    for mut c in filas {
        let factor = c.coeficiente.unwrap_or(1.0);
        if c.simbolo.is_empty() || c.tramos.is_empty() || !(factor.is_finite() && factor > 0.0) {
            return Err("contrato o coeficiente inválido".into());
        }
        // Binance no aclara si los límites ya vienen escalados. Usar la curva más exigente.
        let escala = factor.min(1.0);
        let (mut piso, mut tasa, mut importe) = (0.0_f64, 0.0_f64, 0.0_f64);
        for t in &mut c.tramos {
            t.piso *= escala;
            t.techo *= escala;
            t.deduccion *= escala;
            if (piso == 0.0 && t.deduccion != 0.0)
                || t.piso != piso
                || t.techo <= piso
                || t.tasa <= 0.0
                || t.tasa < tasa
                || t.tasa > 1.0
                || t.deduccion < 0.0
                || (t.piso * t.tasa - t.deduccion - importe).abs() > 1e-8 * importe.max(1.0)
            {
                return Err(format!("tramos inválidos en {}", c.simbolo));
            }
            piso = t.techo;
            tasa = t.tasa;
            importe = piso * tasa - t.deduccion;
        }
        if tablas
            .insert(c.simbolo.to_ascii_uppercase(), c.tramos)
            .is_some()
        {
            return Err("contrato repetido".into());
        }
    }
    if tablas.is_empty() {
        return Err("tabla vacía".into());
    }
    Ok(tablas)
}

/// En la frontera se elige la mayor tasa. El importe es continuo.
pub fn tramo(tramos: &[Tramo], nocional: f64) -> Option<&Tramo> {
    let t = tramos.iter().rev().find(|t| t.piso <= nocional)?;
    (nocional <= t.techo).then_some(t)
}

pub fn margen(tramos: &[Tramo], nocional: f64) -> Option<f64> {
    let t = tramo(tramos, nocional)?;
    Some(nocional * t.tasa - t.deduccion)
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const DATOS: &str = r#"[{"symbol":"ETHUSDT","brackets":[
        {"notionalFloor":0,"notionalCap":1000,"maintMarginRatio":0.01,"cum":0},
        {"notionalFloor":1000,"notionalCap":5000,"maintMarginRatio":0.08,"cum":70}
    ]}]"#;

    #[test]
    fn margen_dentro_de_cada_tramo() {
        let tabla = leer(DATOS).unwrap();
        let t = &tabla["ETHUSDT"];
        assert_eq!(margen(t, 500.0), Some(5.0));
        assert_eq!(margen(t, 1500.0), Some(50.0));
    }

    #[test]
    fn margen_continuo_en_el_salto_sin_recortar_al_cinco_por_ciento() {
        let tabla = leer(DATOS).unwrap();
        let t = &tabla["ETHUSDT"];
        assert_eq!(margen(&t[..1], 1000.0), Some(10.0));
        assert_eq!(margen(t, 1000.0), Some(10.0));
        assert_eq!(tramo(t, 1000.0).unwrap().tasa, 0.08);
    }

    #[test]
    fn margen_fuera_de_tabla_no_extrapola() {
        let tabla = leer(DATOS).unwrap();
        for n in [-1.0, 5000.01, f64::INFINITY, f64::NAN] {
            assert_eq!(margen(&tabla["ETHUSDT"], n), None);
        }
    }

    #[test]
    fn margen_rechaza_huecos_y_deducciones_incoherentes() {
        for malo in [
            DATOS.replacen("1000,", "1001,", 1),
            DATOS.replace(":70", ":71"),
            DATOS.replace("0.08", "-0.08"),
            "[]".into(),
        ] {
            assert!(leer(&malo).is_err());
        }
    }

    #[test]
    fn margen_coeficiente_no_relaja_la_tasa_ni_rompe_la_frontera() {
        for (factor, salto) in [(0.5, 500.0), (1.5, 1000.0)] {
            let datos = DATOS.replace(
                "\"symbol\"",
                &format!("\"notionalCoef\":{factor},\"symbol\""),
            );
            let tabla = leer(&datos).unwrap();
            let t = &tabla["ETHUSDT"];
            assert_eq!(tramo(t, salto).unwrap().tasa, 0.08);
            assert_eq!(margen(t, salto), Some(salto * 0.01));
        }
    }
}
