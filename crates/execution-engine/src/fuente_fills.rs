//! DINERO-EXACTO r1 (Anexo F del plan integral 20261128; encargo
//! 20261128-2140-qoder-dineroexacto): fuente por fill con IDENTIDAD para el
//! certificado de ciclos completos.
//!
//! QUE: cada ORDER_TRADE_UPDATE con `x == TRADE` produce un `FillExacto` con
//! identidad (simbolo, orderId, tradeId) y sus importes como TEXTO DECIMAL
//! EXACTO del venue (qty `l`, precio `L`, comision `n` con su activo, `rp`),
//! sin pasar por f64. El registro lo hace `on_order_trade_update` DONDE HOY SE
//! PARSEA el evento (`user_data_stream.rs`): un solo parseo por evento, los
//! importes exactos salen del mismo `Value` del que hoy sale el f64.
//! POR QUE: el certificado de 30 ciclos cuadra por igualdad exacta (CICLOS-2,
//! decision C3) y su productor no tenia fuente por fill (`fills: Vec::new()`):
//! sin fila por fill no hay netos por ciclo ni cuadratura posible con el saldo.
//! FAIL-CLOSED: un importe ilegible viaja como `Err(CausaImporteNd)` con su
//! causa, nunca un cero ni un f64 reconvertido. Un replay identico (WS/REST)
//! no duplica; una contradiccion (misma identidad, otro importe) SE CONSERVA:
//! la juzga el certificado (`DuplicadoContradictorio`). Un `tradeId` 0 no
//! deduplica: dos fills sin identidad no colapsan en uno. Un fill sin `T` no
//! se puede ventilar: se cuenta en `sin_marca` y NO se inventa cobertura. Si
//! el deposito se llena se cuenta en `descartados` (D-710), igual que
//! `trade_accounting`.
//!
//! r1b (D1): el hilo de ordenes YA NO registra. `on_order_trade_update` solo
//! llama a [`encolar`], que hace `try_send` a un canal acotado (patron de los
//! escritores de fondo): nunca espera y no toma ningun cerrojo. El cerrojo del
//! deposito lo toman el hilo de registro y los lectores, nunca el de ordenes.
//! [`ventana`] drena antes de leer; el host drena en el apagado.

use crate::importe_venue::{CausaImporteNd, ImporteVenue};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{LazyLock, Mutex};

/// Filas maximas del deposito: diagnostico acotado. El certificado NO depende
/// del tope para cerrarse: sin cobertura acreditada el recibo sigue N/D.
pub const TOPE_FILAS: usize = 200_000;

/// D1 (r1b): capacidad del canal hacia el hilo de registro. Un fill que no cabe
/// se descarta contado (`descartados`): el hilo de ordenes nunca espera.
pub const CAPACIDAD_CANAL: usize = 4_096;

/// D1 (r1b): espera maxima de [`drenar`]. Nunca cuelga al llamador.
pub const TOPE_DRENE: std::time::Duration = std::time::Duration::from_secs(5);

/// Un fill del venue con identidad e importes exactos.
#[derive(Debug, Clone, PartialEq)]
pub struct FillExacto {
    pub simbolo: String,
    pub order_id: u64,
    pub trade_id: u64,
    /// `S` del evento, tal como llego (BUY/SELL).
    pub lado: String,
    /// `ps` del evento, tal como llego (BOTH/LONG/SHORT).
    pub pierna: String,
    /// `m` del evento.
    pub is_maker: bool,
    /// `T` del fill; 0 si no trae marca.
    pub tiempo_ms: u64,
    /// `l`: cantidad DE ESE fill (no la acumulada `z`), exacta.
    pub qty: Result<ImporteVenue, CausaImporteNd>,
    /// `L`: precio de ESE fill, exacto.
    pub precio: Result<ImporteVenue, CausaImporteNd>,
    /// `n`: comision del fill, exacta.
    pub comision: Result<ImporteVenue, CausaImporteNd>,
    /// `N`: activo de la comision (vacio si no vino).
    pub activo_comision: String,
    /// `rp`: PnL realizado del fill, exacto.
    pub rp: Result<ImporteVenue, CausaImporteNd>,
}

struct Estado {
    filas: Vec<FillExacto>,
    /// Primera fila vista por identidad: un replay identico no agrega fila.
    vistas: HashMap<(String, u64, u64), FillExacto>,
}

static ESTADO: LazyLock<Mutex<Estado>> = LazyLock::new(|| {
    Mutex::new(Estado {
        filas: Vec::new(),
        vistas: HashMap::new(),
    })
});
static DESCARTADOS: AtomicU64 = AtomicU64::new(0);
static SIN_MARCA: AtomicU64 = AtomicU64::new(0);
/// D1 (r1b): fills en vuelo (encolados y aun no resueltos por el hilo de registro).
static EN_VUELO: AtomicU64 = AtomicU64::new(0);
/// D1 (r1b): el hilo de registro nacio y no ha muerto.
static HILO_VIVO: AtomicBool = AtomicBool::new(false);

/// D1 (r1b): canal acotado hacia el hilo de registro.
static CANAL: LazyLock<SyncSender<FillExacto>> = LazyLock::new(|| {
    let (tx, rx) = std::sync::mpsc::sync_channel::<FillExacto>(CAPACIDAD_CANAL);
    // Hilo demonio por diseño: vive mientras el motor (mismo criterio que los
    // escritores de fondo). Si no nace, `rx` muere con la clausura, el canal queda
    // desconectado y cada fill se cuenta como descartado: el hilo de ordenes no
    // se bloquea ni se inventa fila.
    //
    // `HILO_VIVO` se marca AQUI, antes de que ningun productor pueda encolar: un
    // lector que vea algo en vuelo no encuentra un "hilo muerto" por una carrera del
    // arranque. Lo apaga el propio hilo cuando su canal se cierra.
    match std::thread::Builder::new()
        .name("fuente-fills".to_string())
        .spawn(move || hilo_de_registro(rx))
    {
        Ok(_) => HILO_VIVO.store(true, Ordering::SeqCst),
        Err(e) => eprintln!(
            "⚠️ [D110] no se pudo lanzar el hilo fuente-fills ({e}): los fills exactos se descartan contados"
        ),
    }
    tx
});

/// D1 (r1b): bucle del hilo de fondo. Aqui, y solo aqui fuera de las pruebas, se
/// toma el cerrojo del deposito al registrar. Lo comparte con los lectores
/// (`ventana`, `total`), nunca con el hilo de ordenes.
fn hilo_de_registro(rx: Receiver<FillExacto>) {
    while let Ok(fill) = rx.recv() {
        registrar(fill);
        EN_VUELO.fetch_sub(1, Ordering::SeqCst);
    }
    HILO_VIVO.store(false, Ordering::SeqCst);
}

/// D1 (r1b): UNICO paso del hilo de ordenes por fill TRADE. `try_send` a un canal
/// acotado: nunca bloquea y no toma ningun cerrojo. `true` si quedo encolado;
/// `false` si no llevaba marca `T`, si el canal estaba lleno o si esta
/// desconectado (estos dos se cuentan en `descartados`: el certificado ve el
/// fill AUSENTE y da N/D, nunca una fila inventada).
pub fn encolar(fill: FillExacto) -> bool {
    if fill.tiempo_ms == 0 {
        SIN_MARCA.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    // Antes del `try_send`: un lector que vea 0 en vuelo sabe que no hay nada pendiente.
    EN_VUELO.fetch_add(1, Ordering::SeqCst);
    match CANAL.try_send(fill) {
        Ok(()) => true,
        Err(_) => {
            DESCARTADOS.fetch_add(1, Ordering::Relaxed);
            EN_VUELO.fetch_sub(1, Ordering::SeqCst);
            false
        }
    }
}

/// D1 (r1b): espera a que el hilo de registro resuelva todo lo encolado antes de
/// esta llamada. `false` si el hilo no vive o `tope` se agoto: lo pendiente NO
/// se da por registrado. Lo llaman [`ventana`] antes de leer y el host al apagarse.
pub fn drenar(tope: std::time::Duration) -> bool {
    let inicio = std::time::Instant::now();
    while EN_VUELO.load(Ordering::SeqCst) > 0 {
        if !HILO_VIVO.load(Ordering::SeqCst) || inicio.elapsed() >= tope {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_micros(250));
    }
    true
}

/// Registra un fill TRADE en el deposito (toma el cerrojo). Lo llama el hilo de
/// registro por cada fill encolado, y las pruebas en sincronico. `true` si agrego
/// fila nueva; `false` si fue un replay identico, un fill sin marca `T` o un
/// descarte por tope. La guarda de la marca esta aqui (puerta del deposito) y
/// tambien en [`encolar`] (antes del canal): un fill sin `T` nunca llega por el
/// canal, asi que no se cuenta dos veces.
pub fn registrar(fill: FillExacto) -> bool {
    if fill.tiempo_ms == 0 {
        SIN_MARCA.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let mut g = ESTADO.lock().unwrap_or_else(|p| p.into_inner());
    if g.filas.len() >= TOPE_FILAS {
        DESCARTADOS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    if fill.trade_id != 0 {
        let id = (fill.simbolo.clone(), fill.order_id, fill.trade_id);
        match g.vistas.get(&id) {
            Some(previa) if *previa == fill => return false,
            _ => {}
        }
        g.vistas.insert(id, fill.clone());
    }
    g.filas.push(fill);
    true
}

/// Filas con marca `T` en [desde, hasta) (lectura no destructiva: el host la
/// lee al cerrar la ventana del certificado). D1 (r1b): drena antes de leer, asi
/// la ventana trae todo fill encolado antes de la llamada.
pub fn ventana(desde_ms: u64, hasta_ms: u64) -> Vec<FillExacto> {
    if !drenar(TOPE_DRENE) {
        eprintln!(
            "⚠️ [D110] fuente por fill: {} en vuelo al leer la ventana (lectura incompleta)",
            EN_VUELO.load(Ordering::SeqCst)
        );
    }
    let g = ESTADO.lock().unwrap_or_else(|p| p.into_inner());
    g.filas
        .iter()
        .filter(|f| f.tiempo_ms >= desde_ms && f.tiempo_ms < hasta_ms)
        .cloned()
        .collect()
}

/// Filas registradas desde el arranque.
pub fn total() -> u64 {
    ESTADO.lock().unwrap_or_else(|p| p.into_inner()).filas.len() as u64
}

/// Fills descartados desde el arranque: por tope del deposito, por canal lleno
/// o por canal desconectado (M2: los publica el host, una linea por minuto si cambian).
pub fn descartados() -> u64 {
    DESCARTADOS.load(Ordering::Relaxed)
}

/// Fills TRADE sin marca `T` (no ventilables) vistos desde el arranque (M2:
/// los publica el host, una linea por minuto si cambian).
pub fn sin_marca() -> u64 {
    SIN_MARCA.load(Ordering::Relaxed)
}

/// Solo pruebas: vacia el deposito global. D1 (r1b): drena antes, para que un
/// fill encolado por la prueba anterior no caiga dentro de la siguiente.
#[doc(hidden)]
pub fn limpiar_para_tests() {
    let _ = drenar(TOPE_DRENE);
    let mut g = ESTADO.lock().unwrap_or_else(|p| p.into_inner());
    g.filas.clear();
    g.vistas.clear();
    DESCARTADOS.store(0, Ordering::Relaxed);
    SIN_MARCA.store(0, Ordering::Relaxed);
}
