//! DINERO-EXACTO r1 (Anexo F del plan integral 20261128; encargo
//! 20261128-2140-qoder-dineroexacto): caja exacta del venue desde las
//! respuestas REST de /fapi/v1/income.
//!
//! QUE: `fetch_income_page` registra, junto al parseo legado (que queda
//! IDENTICO), las filas `FilaIncomeExacta` del MISMO body: el importe como
//! texto decimal exacto con signo, con la cadena original y su identidad
//! (activo, simbolo, tipo, tranId, tiempo, tradeId).
//! POR QUE: el productor del certificado de ciclos recibia `IncomeEntry` con
//! `income: f64` (`order_types::string_or_f64`) y publicaba
//! `NumeroJsonSinTexto` en bloque: el texto exacto del venue se perdia en el
//! parseo REST aunque el body lo traia, y la cuadratura exacta quedaba N/D.
//! FAIL-CLOSED: una fila con importe numerico JSON (serde_json ya lo paso por
//! f64: el texto se perdio) o ilegible se registra con su causa N/D
//! (CICLOS-3 C6), nunca un cero ni un f64 reconvertido. Las filas sin
//! identidad (tranId 0, activo/tipo/tiempo ausentes) NO entran, igual que el
//! legado las cuarentena (V4M). Un replay identico no duplica; una
//! contradiccion (misma identidad, otro importe) SE CONSERVA: la juzga el
//! certificado (`DuplicadoContradictorio`). Si el deposito se llena se cuenta
//! en `descartados` (D-710).

use crate::importe_venue::FilaIncomeExacta;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

/// Filas maximas del deposito: diagnostico acotado. El certificado NO depende
/// del tope para cerrarse: sin cobertura acreditada el recibo sigue N/D.
pub const TOPE_FILAS: usize = 100_000;

/// Identidad visible de una fila de income (la misma del legado
/// `income_evidence::IncomeIdentity`, sin el filtro f64 del importe).
type Identidad = (String, String, String, u64, u64, String);

fn identidad(f: &FilaIncomeExacta) -> Identidad {
    (
        f.asset.clone(),
        f.symbol.clone(),
        f.income_type.clone(),
        f.tran_id,
        f.time,
        f.trade_id.clone(),
    )
}

struct Estado {
    filas: Vec<FilaIncomeExacta>,
    /// Primera fila vista por identidad: un replay identico no agrega fila.
    vistas: HashMap<Identidad, FilaIncomeExacta>,
}

static ESTADO: LazyLock<Mutex<Estado>> = LazyLock::new(|| {
    Mutex::new(Estado {
        filas: Vec::new(),
        vistas: HashMap::new(),
    })
});
static DESCARTADOS: AtomicU64 = AtomicU64::new(0);

fn con_identidad(f: &FilaIncomeExacta) -> bool {
    !f.asset.trim().is_empty() && !f.income_type.trim().is_empty() && f.tran_id != 0 && f.time != 0
}

/// Registra las filas de un body de /fapi/v1/income (arreglo de filas).
/// Devuelve cuantas filas NUEVAS agrego. Solo se llama con un body ya aceptado
/// por el parseo legado; un body que no sea arreglo no registra nada
/// (fail-closed).
pub fn registrar_body(body: &str) -> u32 {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(body) else {
        return 0;
    };
    let Some(filas) = v.as_array() else {
        return 0;
    };
    let mut nuevas = 0;
    for fila in filas {
        let f = FilaIncomeExacta::desde_valor(fila);
        if !con_identidad(&f) {
            continue;
        }
        if registrar(f) {
            nuevas += 1;
        }
    }
    nuevas
}

fn registrar(f: FilaIncomeExacta) -> bool {
    let mut g = ESTADO.lock().unwrap_or_else(|p| p.into_inner());
    if g.filas.len() >= TOPE_FILAS {
        DESCARTADOS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let id = identidad(&f);
    match g.vistas.get(&id) {
        Some(previa) if *previa == f => return false,
        _ => {}
    }
    g.vistas.insert(id, f.clone());
    g.filas.push(f);
    true
}

/// Filas con `time` en [desde, hasta) (lectura no destructiva: el host la lee
/// al cerrar la ventana del certificado).
pub fn ventana(desde_ms: u64, hasta_ms: u64) -> Vec<FilaIncomeExacta> {
    let g = ESTADO.lock().unwrap_or_else(|p| p.into_inner());
    g.filas
        .iter()
        .filter(|f| f.time >= desde_ms && f.time < hasta_ms)
        .cloned()
        .collect()
}

/// Filas registradas desde el arranque.
pub fn total() -> u64 {
    ESTADO.lock().unwrap_or_else(|p| p.into_inner()).filas.len() as u64
}

/// Filas descartadas por tope del deposito desde el arranque. r1b (M2): las publica
/// el host en su telemetria, una linea por minuto si cambian.
pub fn descartados() -> u64 {
    DESCARTADOS.load(Ordering::Relaxed)
}

/// Solo pruebas: vacia el deposito global.
#[doc(hidden)]
pub fn limpiar_para_tests() {
    let mut g = ESTADO.lock().unwrap_or_else(|p| p.into_inner());
    g.filas.clear();
    g.vistas.clear();
    DESCARTADOS.store(0, Ordering::Relaxed);
}
