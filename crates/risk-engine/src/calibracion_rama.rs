//! D150 (EN SOMBRA) — CALIBRACION POR RAMA CONTRA PNL NETO.
//!
//! Parametros por rama (`g_r` isotona o Platt elegida fuera de muestra,
//! `n_r`, `k`, `p_base_r`) leidos de un JSON que SOLO escribe
//! `scripts/calibracion_diario.py` (modo `--calibrar`). El motor nunca
//! ajusta ni inventa estos numeros.
//!
//! `p_final(rama, p_cruda)` devuelve
//! `(n_r · g_r(p_cruda) + k · p_base_r) / (n_r + k)` cuando la rama esta
//! en el archivo; `None` cuando falta el archivo, esta corrupto, la rama
//! no esta o algun parametro no es valido. Con `None` el llamador conserva
//! el comportamiento anterior (sombra).
//!
//! Recarga sin parar el bot: el stat del archivo (y la lectura si cambio
//! la firma mtime+len) ocurre como mucho una vez cada
//! [`RECARGA_CADA_LLAMADAS`] llamadas a `p_final`, nunca una por evento.
//! No hay asignaciones en el camino caliente: la busqueda es binaria
//! sobre un `Vec` ordenado y la isotona es una particion.
//!
//! Uso del flag: con `usar_p_final_calibrado` apagado (defecto) la
//! compuerta EV ignora `p_final` y la decision es bit a bit la de antes;
//! encendido, una rama presente en el JSON sustituye a `p_ganar`. El flag
//! se enciende por entorno (`TG_P_FINAL_CALIBRADO`) solo cuando una rama
//! pase las metricas fuera de muestra del script.

use serde::Deserialize;
use std::path::PathBuf;
use std::time::SystemTime;

/// Nombre del archivo de parametros dentro de `config_dir/` (el nucleo lo
/// busca tambien un nivel arriba, como `copulas_manifest.json`).
pub const ARCHIVO_POR_DEFECTO: &str = "calibracion_ramas.json";

/// Cada cuantas llamadas a `p_final` se hace como mucho UN stat del
/// archivo. 4096 ordenes entre chequeos: a ~1 orden/s de trafico real es
/// una lectura de metadata cada ~1 h como maximo, y solo relee el archivo
/// si cambio la firma (mtime, len).
pub const RECARGA_CADA_LLAMADAS: u64 = 4096;

/// Variable de entorno que fija la ruta del JSON (pruebas y despliegues
/// que no usan `config_dir/`). Si esta definida, es la UNICA ruta.
const ENV_RUTA_JSON: &str = "TG_CALIBRACION_RAMAS_JSON";

/// g_r: la calibracion del script. Isotona llega como funcion escalonada
/// `(limite_superior_del_bloque, valor)` con limites crecientes; `g(p)` es
/// el valor del primer bloque cuyo limite es >= p (el ultimo si p supera
/// todos). Platt es `sigmoid(a·logit(p) + b)`, mismo convenio que
/// `god-engine-core/src/calibration.rs`.
#[derive(Debug, Clone, serde::Serialize, Deserialize)]
pub enum Calibrador {
    Isotona { puntos: Vec<(f64, f64)> },
    Platt { a: f64, b: f64 },
}

impl Calibrador {
    fn aplicar(&self, p: f64) -> f64 {
        match self {
            Calibrador::Isotona { puntos } => {
                if puntos.is_empty() {
                    return p;
                }
                let i = puntos.partition_point(|(limite, _)| *limite < p);
                puntos[i.min(puntos.len() - 1)].1
            }
            Calibrador::Platt { a, b } => {
                let pc = p.clamp(1e-6, 1.0 - 1e-6);
                let logit = (pc / (1.0 - pc)).ln();
                1.0 / (1.0 + (-(a * logit + b)).exp())
            }
        }
    }
}

/// Parametros de una rama tal como los escribe el script.
#[derive(Debug, Clone, serde::Serialize, Deserialize)]
pub struct ParametrosRama {
    /// Operaciones validas de la rama en la ventana de ajuste+validacion.
    pub n_r: f64,
    /// Fuerza de la contraccion hacia `p_base_r` (la estima el script por
    /// validacion temporal con cordura beta-binomial; nunca a mano).
    pub k: f64,
    /// Tasa base de la rama (prior empirico del script).
    pub p_base: f64,
    pub calibrador: Calibrador,
}

#[derive(Deserialize)]
struct JsonRama {
    n_r: f64,
    k: f64,
    p_base_r: f64,
    metodo: String,
    #[serde(default)]
    puntos: Option<Vec<(f64, f64)>>,
    #[serde(default)]
    a: Option<f64>,
    #[serde(default)]
    b: Option<f64>,
}

impl ParametrosRama {
    /// `None` si algun campo no es utilizable: la rama queda en sombra.
    fn desde_json(j: JsonRama) -> Option<Self> {
        if !(j.n_r.is_finite() && j.n_r >= 0.0)
            || !(j.k.is_finite() && j.k > 0.0)
            || !(j.p_base_r.is_finite() && (0.0..=1.0).contains(&j.p_base_r))
        {
            return None;
        }
        let calibrador = match j.metodo.as_str() {
            "isotona" => {
                let mut puntos = j.puntos?;
                puntos.retain(|(limite, valor)| {
                    limite.is_finite() && valor.is_finite() && (0.0..=1.0).contains(valor)
                });
                puntos.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
                if puntos.is_empty() {
                    return None;
                }
                Calibrador::Isotona { puntos }
            }
            "platt" => {
                let (a, b) = (j.a?, j.b?);
                if !(a.is_finite() && b.is_finite()) {
                    return None;
                }
                Calibrador::Platt { a, b }
            }
            _ => return None,
        };
        Some(Self {
            n_r: j.n_r,
            k: j.k,
            p_base: j.p_base_r,
            calibrador,
        })
    }
}

/// Firma del archivo ya cargado: (mtime, len). Solo se compara; el stat
/// ocurre una vez por [`RECARGA_CADA_LLAMADAS`] llamadas, nunca por evento.
#[derive(Clone, Debug, PartialEq)]
struct FirmaArchivo {
    modificacion: Option<SystemTime>,
    largo: u64,
}

/// Cache de parametros por rama con recarga por cadencia.
///
/// `ramas` queda ordenada por etiqueta para busqueda binaria sin
/// asignacion. Un archivo ausente, corrupto o con la rama ausente deja la
/// entrada correspondiente en `None` (comportamiento identico al de antes
/// del parche).
#[derive(Clone, serde::Serialize, Deserialize)]
pub struct CalibracionRamas {
    #[serde(skip)]
    rutas: Vec<PathBuf>,
    ramas: Vec<(u8, ParametrosRama)>,
    #[serde(skip)]
    firma: Option<FirmaArchivo>,
    #[serde(skip)]
    llamadas: u64,
    #[serde(skip)]
    recarga_cada: u64,
}

impl CalibracionRamas {
    /// Rutas de produccion: `TG_CALIBRACION_RAMAS_JSON` si esta definida;
    /// si no, `config_dir/calibracion_ramas.json` y un nivel arriba (mismo
    /// patron que `copulas_store`). Carga una vez al construir (arranque,
    /// no por evento) y despues solo por cadencia.
    pub fn desde_config_dir() -> Self {
        let rutas = match std::env::var(ENV_RUTA_JSON) {
            Ok(ruta) if !ruta.trim().is_empty() => vec![PathBuf::from(ruta.trim())],
            _ => vec![
                PathBuf::from("config_dir").join(ARCHIVO_POR_DEFECTO),
                PathBuf::from("..")
                    .join("config_dir")
                    .join(ARCHIVO_POR_DEFECTO),
            ],
        };
        Self::con_rutas(rutas, RECARGA_CADA_LLAMADAS)
    }

    pub(crate) fn misma_firma(&self, otra: &Self) -> bool {
        self.firma == otra.firma
    }

    /// Conserva los parametros cargados y elimina la recarga desde disco.
    pub(crate) fn congelada(mut self) -> Self {
        self.rutas.clear();
        self
    }

    /// Constructor con rutas y cadencia explicitas (pruebas y arnes).
    /// `recarga_cada` se acota a >= 1 para no dividir por cero.
    pub fn con_rutas(rutas: Vec<PathBuf>, recarga_cada: u64) -> Self {
        let mut s = Self {
            rutas,
            ramas: Vec::new(),
            firma: None,
            llamadas: 0,
            recarga_cada: recarga_cada.max(1),
        };
        s.recargar_si_cambio();
        s
    }

    /// Numero de ramas con parametros cargados (diagnostico/tests).
    pub fn ramas_cargadas(&self) -> usize {
        self.ramas.len()
    }

    /// p_final para la compuerta EV: `g_r` por rama + contraccion
    /// `(n_r·p_cal + k·p_base)/(n_r+k)`. `None` = sin calibracion (la
    /// decision queda como antes del parche). `rama == u8::MAX` (sin
    /// etiqueta valida) nunca se calibra.
    pub fn p_final(&mut self, rama: u8, p_cruda: f64) -> Option<f64> {
        if rama == u8::MAX {
            return None;
        }
        if !self.rutas.is_empty() {
            self.llamadas += 1;
            if self.llamadas.is_multiple_of(self.recarga_cada) {
                self.recargar_si_cambio();
            }
        }
        if !(p_cruda.is_finite() && p_cruda > 0.0 && p_cruda < 1.0) {
            return None;
        }
        let par = self
            .ramas
            .binary_search_by_key(&rama, |(r, _)| *r)
            .ok()
            .map(|i| &self.ramas[i].1)?;
        let p_cal = par.calibrador.aplicar(p_cruda);
        if !(p_cal.is_finite() && (0.0..=1.0).contains(&p_cal)) {
            return None;
        }
        let denominador = par.n_r + par.k;
        if !(denominador.is_finite() && denominador > 0.0) {
            return None;
        }
        let p = (par.n_r * p_cal + par.k * par.p_base) / denominador;
        (p.is_finite() && (0.0..=1.0).contains(&p)).then_some(p)
    }

    /// Parametros de una rama cargada (diagnostico/tests). `None` = la
    /// rama no esta en el archivo o el archivo no cargo.
    pub fn parametros(&self, rama: u8) -> Option<&ParametrosRama> {
        self.ramas
            .binary_search_by_key(&rama, |(r, _)| *r)
            .ok()
            .map(|i| &self.ramas[i].1)
    }

    /// Fuerza la misma comprobacion de cadencia (arranque ya la hizo).
    pub fn recargar(&mut self) {
        self.recargar_si_cambio();
    }

    /// Stat de los candidatos (fuera de `p_final`, una vez por cadencia):
    /// si el primero existente cambio de firma se relee y reparsea; si
    /// ninguno existe se vacian los parametros. Un JSON corrupto o con la
    /// rama ausente equivale a "sin calibracion" (fail-closed a sombra).
    fn recargar_si_cambio(&mut self) {
        if self.rutas.is_empty() {
            return;
        }
        let mut encontrado = None;
        for ruta in &self.rutas {
            if let Ok(meta) = std::fs::metadata(ruta) {
                if meta.is_file() {
                    encontrado = Some((ruta.clone(), meta));
                    break;
                }
            }
        }
        let Some((ruta, meta)) = encontrado else {
            if self.firma.is_some() || !self.ramas.is_empty() {
                self.ramas.clear();
                self.firma = None;
            }
            return;
        };
        let firma = FirmaArchivo {
            modificacion: meta.modified().ok(),
            largo: meta.len(),
        };
        if self.firma.as_ref() == Some(&firma) {
            return;
        }
        let ramas = std::fs::read_to_string(ruta)
            .ok()
            .and_then(|texto| Self::parsear(&texto).ok())
            .unwrap_or_default();
        self.ramas = ramas;
        self.firma = Some(firma);
    }

    /// Parseo del JSON del script. Raiz invalida => `Err` (archivo
    /// corrupto: el caller vacia). Rama invalida o con parametros
    /// inutilizables => se salta SOLO esa rama. `ramas` ausente o no
    /// objeto => lista vacia (equivale a archivo sin calibraciones).
    fn parsear(texto: &str) -> Result<Vec<(u8, ParametrosRama)>, serde_json::Error> {
        let raiz: serde_json::Value = serde_json::from_str(texto)?;
        let mut ramas = Vec::new();
        if let Some(mapa) = raiz.get("ramas").and_then(|v| v.as_object()) {
            for (clave, valor) in mapa {
                let Ok(etiqueta) = clave.parse::<u8>() else {
                    continue;
                };
                let Ok(json_rama) = serde_json::from_value::<JsonRama>(valor.clone()) else {
                    continue;
                };
                if let Some(par) = ParametrosRama::desde_json(json_rama) {
                    ramas.push((etiqueta, par));
                }
            }
        }
        ramas.sort_by_key(|(r, _)| *r);
        Ok(ramas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn ruta_temporal(nombre: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "d150_calibracion_rama_{}_{}_{}",
            std::process::id(),
            n,
            nombre
        ))
    }

    fn escribir(ruta: &Path, contenido: &str) {
        std::fs::write(ruta, contenido).expect("escribir JSON de prueba");
    }

    const JSON_UNA_RAMA: &str = r#"{
        "version": 1,
        "generado_utc": "2026-11-29T00:00:00Z",
        "ramas": {
            "7": {"n_r": 100.0, "k": 100.0, "p_base_r": 0.2,
                  "metodo": "isotona",
                  "puntos": [[0.5, 0.6], [1.0, 0.8]]}
        },
        "sombra": {"3": {"n_r": 12.0, "motivo": "n_r insuficiente"}}
    }"#;

    #[test]
    fn la_cinta_guarda_los_parametros_y_no_las_rutas() {
        use crate::{RiesgoForense, RiskEngine};
        let mut calibracion = CalibracionRamas::con_rutas(Vec::new(), 1);
        calibracion.ramas = CalibracionRamas::parsear(JSON_UNA_RAMA).unwrap();
        calibracion.ramas[0].1.p_base = 0.4;
        let grabada = RiesgoForense {
            calibracion,
            usar_p_final_calibrado: true,
        };
        let mut motor = grabada.construir(|| RiskEngine::new(1000.0));
        motor.calibracion_ramas.rutas.push("solo-local".into());
        let captura = RiesgoForense::del_motor(&motor);
        assert!(captura.vigente(&motor));
        let bytes = serde_json::to_vec(&captura).unwrap();
        let leida: RiesgoForense = serde_json::from_slice(&bytes).unwrap();
        motor.calibracion_ramas.rutas.clear();
        motor.calibracion_ramas.firma = Some(FirmaArchivo {
            modificacion: None,
            largo: 1,
        });
        assert!(!captura.vigente(&motor));
        motor.calibracion_ramas.ramas[0].1.p_base = 0.8;
        assert_eq!(motor.calibracion_ramas.p_final(7, 0.70), Some(0.80));
        leida.aplicar(&mut motor);
        assert!(motor.calibracion_ramas.rutas.is_empty());
        assert_eq!(motor.calibracion_ramas.p_final(7, 0.70), Some(0.60));
    }

    #[test]
    fn sin_archivo_devuelve_none() {
        let ruta = ruta_temporal("ausente.json");
        let _ = std::fs::remove_file(&ruta);
        let mut cal = CalibracionRamas::con_rutas(vec![ruta], 1);
        assert_eq!(cal.ramas_cargadas(), 0);
        assert_eq!(cal.p_final(7, 0.5), None);
        assert_eq!(cal.p_final(0, 0.9), None);
    }

    #[test]
    fn json_con_una_rama_solo_calibra_esa() {
        let ruta = ruta_temporal("una_rama.json");
        escribir(&ruta, JSON_UNA_RAMA);
        let mut cal = CalibracionRamas::con_rutas(vec![ruta.clone()], 1);
        // Rama 7: g isotona. p=0.4 <= 0.5 -> primer bloque? puntos[0].0=0.5
        // es limite; partition_point cuenta limites < p: ninguno (0.5 no <
        // 0.4? 0.5 > 0.4) -> i=0 -> valor 0.6. Contraccion: (100*0.6 +
        // 100*0.2)/200 = 0.4.
        let p = cal.p_final(7, 0.4).expect("rama 7 calibrada");
        assert!((p - 0.4).abs() < 1e-12, "p={p}");
        // p=0.9: limites < 0.9 -> solo 0.5 -> i=1 -> valor 0.8.
        // p_final = (100*0.8 + 100*0.2)/200 = 0.5.
        let p = cal.p_final(7, 0.9).expect("rama 7 calibrada");
        assert!((p - 0.5).abs() < 1e-12, "p={p}");
        // Otras ramas y sin etiqueta: None.
        assert_eq!(cal.p_final(8, 0.5), None);
        assert_eq!(cal.p_final(3, 0.5), None, "rama en sombra no calibra");
        assert_eq!(cal.p_final(u8::MAX, 0.5), None);
        let _ = std::fs::remove_file(ruta);
    }

    #[test]
    fn json_corrupto_devuelve_none_sin_panico() {
        let ruta = ruta_temporal("corrupto.json");
        escribir(&ruta, "{ esto no es json ]]]");
        let mut cal = CalibracionRamas::con_rutas(vec![ruta.clone()], 1);
        assert_eq!(cal.ramas_cargadas(), 0);
        for _ in 0..5 {
            assert_eq!(cal.p_final(7, 0.5), None);
        }
        let _ = std::fs::remove_file(ruta);
    }

    #[test]
    fn rama_con_parametros_invalidos_se_salta_sola() {
        let ruta = ruta_temporal("invalida.json");
        escribir(
            &ruta,
            r#"{"ramas": {
                "7": {"n_r": -1.0, "k": 1.0, "p_base_r": 0.5,
                      "metodo": "isotona", "puntos": [[0.5, 0.6]]},
                "8": {"n_r": 10.0, "k": 0.0, "p_base_r": 0.5,
                      "metodo": "platt", "a": 0.0, "b": 0.0},
                "9": {"n_r": 10.0, "k": 5.0, "p_base_r": 0.5,
                      "metodo": "desconocido"},
                "10": {"n_r": 10.0, "k": 5.0, "p_base_r": 0.5,
                       "metodo": "platt", "a": 0.0, "b": 0.0}
            }}"#,
        );
        let mut cal = CalibracionRamas::con_rutas(vec![ruta.clone()], 1);
        assert_eq!(cal.ramas_cargadas(), 1, "solo la rama 10 es valida");
        assert!(cal.parametros(10).is_some());
        assert_eq!(cal.p_final(7, 0.5), None);
        assert_eq!(cal.p_final(8, 0.5), None);
        assert_eq!(cal.p_final(9, 0.5), None);
        let _ = std::fs::remove_file(ruta);
    }

    #[test]
    fn platt_identidad_devuelve_media() {
        let ruta = ruta_temporal("platt.json");
        escribir(
            &ruta,
            r#"{"ramas": {"20": {"n_r": 50.0, "k": 50.0, "p_base_r": 0.3,
                "metodo": "platt", "a": 0.0, "b": 0.0}}}"#,
        );
        let mut cal = CalibracionRamas::con_rutas(vec![ruta.clone()], 1);
        // a=b=0 -> g(p) = sigmoid(0) = 0.5; contraccion (50*0.5+50*0.3)/100
        // = 0.4 para cualquier p.
        for p in [0.1, 0.5, 0.9] {
            let pf = cal.p_final(20, p).expect("rama 20");
            assert!((pf - 0.4).abs() < 1e-12, "p={p} pf={pf}");
        }
        let _ = std::fs::remove_file(ruta);
    }

    #[test]
    fn recarga_por_cadencia_ve_archivo_nuevo() {
        let ruta = ruta_temporal("recarga.json");
        escribir(&ruta, JSON_UNA_RAMA);
        // Cadencia 2: la carga inicial ya trae la rama 7.
        let mut cal = CalibracionRamas::con_rutas(vec![ruta.clone()], 2);
        assert!(cal.parametros(7).is_some());
        let mut congelada = cal.clone().congelada();
        // Reescribir con otra rama y esperar a la siguiente cadencia.
        escribir(
            &ruta,
            r#"{"ramas": {"11": {"n_r": 10.0, "k": 10.0, "p_base_r": 0.5,
                "metodo": "platt", "a": 0.0, "b": 0.0}}}"#,
        );
        // Llamada 1: 1 % 2 != 0 -> aun ve la firma vieja (rama 7).
        assert!(cal.p_final(7, 0.4).is_some());
        // Llamada 2: 2 % 2 == 0 -> stat + recarga -> rama 11.
        assert!(cal.p_final(11, 0.4).is_some());
        assert_eq!(cal.p_final(7, 0.4), None);
        congelada.recargar();
        assert!(congelada.p_final(7, 0.4).is_some());
        assert_eq!(congelada.p_final(11, 0.4), None);
        let _ = std::fs::remove_file(ruta);
    }

    #[test]
    fn p_cruda_invalida_devuelve_none() {
        let ruta = ruta_temporal("pc.sql");
        escribir(&ruta, JSON_UNA_RAMA);
        let mut cal = CalibracionRamas::con_rutas(vec![ruta.clone()], 1);
        for p in [f64::NAN, 0.0, 1.0, -0.5, f64::INFINITY] {
            assert_eq!(cal.p_final(7, p), None, "p={p}");
        }
        let _ = std::fs::remove_file(ruta);
    }
}
