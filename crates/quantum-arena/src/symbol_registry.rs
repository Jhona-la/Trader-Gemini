use arc_swap::ArcSwap;
use lazy_static::lazy_static;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct SymbolSpec {
    pub symbol: String,
    pub step_size: f64,
    pub tick_size: f64,
    pub min_qty: f64,
    pub min_notional: f64,
    pub max_leverage: u32,
    pub maker_fee: f64,
    pub taker_fee: f64,
    pub is_shadow: bool,
}

lazy_static! {
    static ref DYNAMIC_REGISTRY: ArcSwap<Vec<SymbolSpec>> =
        ArcSwap::from_pointee(get_default_specs());
}

/// Cuándo deja de cotizar cada contrato, en Binance real y en Testnet. Lo publica
/// quien ya descarga exchangeInfo. Una respuesta vieja no pisa a una nueva, y un
/// contrato que falta en una lista posterior conserva su fecha.
type Entregas = std::collections::HashMap<String, (std::time::Instant, Option<u64>)>;

lazy_static! {
    static ref ENTREGAS: [ArcSwap<Entregas>; 2] =
        std::array::from_fn(|_| ArcSwap::from_pointee(Entregas::new()));
}

/// Con menos de esto no se abre. Las salidas de siempre cierran mucho antes de tres días.
pub const SIN_ABRIR_ANTES_DE_RETIRADA_MS: u64 = 3 * 86_400_000;

pub fn publicar_entregas<'a>(
    testnet: bool,
    inicio: std::time::Instant,
    filas: impl IntoIterator<Item = (&'a str, Option<u64>)>,
) {
    let filas: Vec<_> = filas.into_iter().filter(|(s, _)| !s.is_empty()).collect();
    ENTREGAS[usize::from(testnet)].rcu(|anterior| {
        let mut nuevo = (**anterior).clone();
        for &(simbolo, fecha) in &filas {
            let simbolo = simbolo.to_ascii_uppercase();
            if nuevo.get(&simbolo).is_none_or(|previa| inicio >= previa.0) {
                nuevo.insert(simbolo, (inicio, fecha));
            }
        }
        Arc::new(nuevo)
    });
}

/// ¿Le quedan menos de tres días? Sin fecha conocida, no.
pub fn se_retira(testnet: bool, simbolo: &str, ahora_ms: u64) -> bool {
    ENTREGAS[usize::from(testnet)]
        .load()
        .get(&simbolo.to_ascii_uppercase())
        .and_then(|e| e.1)
        .is_some_and(|t| t.saturating_sub(ahora_ms) < SIN_ABRIR_ANTES_DE_RETIRADA_MS)
}

#[cfg(test)]
mod pruebas_retirada {
    use super::{publicar_entregas, se_retira};
    use std::time::{Duration, Instant};

    #[test]
    fn tres_dias_exactos_vencida_sin_fecha_y_perpetuo() {
        let (s, t) = ("FRONTERARETUSDT", Instant::now());
        publicar_entregas(true, t, [(s, Some(1_800_000_000_000))]);
        assert!(!se_retira(true, s, 1_799_740_800_000));
        assert!(se_retira(true, s, 1_799_740_800_001));
        assert!(se_retira(true, s, 1_800_000_000_001), "ya retirada");
        assert!(!se_retira(true, "NOVISTAUSDT", 1));
        publicar_entregas(true, t, [(s, Some(4_133_404_800_000))]);
        assert!(!se_retira(true, s, 1_800_000_000_001), "perpetuo");
    }

    #[test]
    fn mercados_separados_y_una_respuesta_vieja_no_borra() {
        let (s, t) = ("PRUEBARETIROUSDT", Instant::now());
        publicar_entregas(true, t + Duration::from_secs(1), [(s, Some(10))]);
        publicar_entregas(true, t, [(s, Some(u64::MAX))]);
        publicar_entregas(true, t + Duration::from_secs(2), [("OTROUSDT", None)]);
        assert!(se_retira(true, "pruebaretirousdt", 5));
        assert!(!se_retira(false, s, 5));
        publicar_entregas(true, t + Duration::from_secs(3), [(s, None)]);
        assert!(!se_retira(true, s, 5));
    }
}

/// CL-89 (atr-3): generación del registro de specs y del universo. Sube cada
/// vez que se publica uno de los dos, después de publicarlo. Quien guarda un
/// valor derivado de ellos (el tick de un slot) lo recalcula sólo cuando
/// cambia: si lee la generación vieja y el registro nuevo, recalcula en la
/// siguiente consulta.
static GENERACION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// CL-89: generación vigente del registro y del universo (nunca 0).
#[inline(always)]
pub fn generacion() -> u64 {
    GENERACION.load(std::sync::atomic::Ordering::Acquire)
}

/// CL-89: marca una publicación del registro o del universo.
pub(crate) fn nueva_generacion() {
    GENERACION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// CL-89/M2: caché de `try_spec` por `coin_id`. La generación y los specs
/// viajan en el MISMO `Arc`: un lector que observa la generación vigente
/// observa obligatoriamente los specs de esa generación, porque ambos se
/// publican con un único `store` atómico y el objeto publicado es inmutable.
/// (El r1 publicaba la generación en un `AtomicU64` ANTES que el `Arc` de
/// specs: un lector podía ver la generación nueva con los specs viejos y
/// devolverlos sin revalidar hasta el siguiente cambio.)
struct TrySpecCache {
    /// Generación bajo la que se construyó `specs` (0 = entrada vacía
    /// inicial; `generacion()` nunca devuelve 0).
    generacion: u64,
    /// Un `Option` por slot `coin_id`, en el mismo orden que resuelve
    /// `try_spec`: el universo si no está vacío, si no el registro.
    specs: Vec<Option<SymbolSpec>>,
}

lazy_static! {
    static ref TRY_SPEC_CACHE: ArcSwap<TrySpecCache> = ArcSwap::from_pointee(TrySpecCache {
        generacion: 0,
        specs: Vec::new(),
    });
}

pub fn update_registry(new_specs: Vec<SymbolSpec>) {
    let current = DYNAMIC_REGISTRY.load();
    if current.is_empty() {
        DYNAMIC_REGISTRY.store(Arc::new(new_specs));
        nueva_generacion();
        return;
    }

    // FIX #905: Preservar estabilidad de coin_id para que símbolos existentes mantengan su índice
    let mut updated = (**current).clone();
    for spec in new_specs {
        if let Some(pos) = updated
            .iter()
            .position(|s| s.symbol.eq_ignore_ascii_case(&spec.symbol))
        {
            updated[pos] = spec;
        } else {
            updated.push(spec);
        }
    }
    DYNAMIC_REGISTRY.store(Arc::new(updated));
    nueva_generacion();
}

// D-725 (DÉCIMA OLA · auditoría integral): UN SOLO ESPACIO DE ÍNDICE.
//
// Coexistían dos: el UNIVERSO (`symbols::DYNAMIC_UNIVERSE`, cuya posición usa
// el productor de datos para escribir en `arena.coins[i]`) y el REGISTRO de
// specs, que mantiene su propio orden —preserva posiciones y añade al final—.
// `get_coin_id` prefería el registro, así que en cuanto el ranker publicaba un
// universo reordenado los dos dejaban de coincidir: un fill de BNB se
// contabilizaba contra la posición de SOL, con su precio de entrada y su PnL,
// y el re-bracketeo recolocaba el TP/SL de una moneda sobre el precio de otra.
//
// Ahora el índice es SIEMPRE la posición en el universo; el registro es un mapa
// por símbolo, no un espacio de índices. Con el universo vacío (arranque, o
// binarios que sólo registran specs, como el forense) se conserva el orden del
// registro, que entonces es el único espacio existente.
#[inline(always)]
pub fn try_spec(coin_id: usize) -> Option<SymbolSpec> {
    // La generación y los specs viajan en el mismo Arc: si la generación
    // cacheada es la vigente, los specs son los de ESA generación (un
    // solo store los publica juntos; no existe la ventana
    // generación-nueva/specs-viejos del r1). La ruta caliente no toma
    // locks ni recorre el registro; devuelve un clon del spec igual que
    // la ruta sin caché (SymbolSpec es pequeño y el clon es el mismo
    // coste que tenía `try_spec` antes, que también clonaba).
    let cache = TRY_SPEC_CACHE.load();
    if cache.generacion == generacion() {
        return cache.specs.get(coin_id).cloned().flatten();
    }
    // Reconstruir: mismo spec que el find original (el primero si hay
    // nombres repetidos, comparando sin distinción de mayúsculas).
    // `gen` se lee ANTES de cargar registro y universo: si la generación
    // sube durante la reconstrucción, la entrada queda marcada con la
    // generación vieja y la siguiente consulta la reconstruye — nunca se
    // sirven specs etiquetados con una generación más nueva que la de
    // sus datos.
    let gen = generacion();
    let registry = DYNAMIC_REGISTRY.load();
    let universe = crate::symbols::get_active_universe_ref();
    let specs: Vec<Option<SymbolSpec>> = if universe.is_empty() {
        registry.iter().map(|s| Some(s.clone())).collect()
    } else {
        universe
            .iter()
            .map(|symbol| {
                registry
                    .iter()
                    .find(|s| s.symbol.eq_ignore_ascii_case(symbol))
                    .cloned()
            })
            .collect()
    };
    let result = specs.get(coin_id).cloned().flatten();
    TRY_SPEC_CACHE.store(Arc::new(TrySpecCache {
        generacion: gen,
        specs,
    }));
    result
}

/// CL-69: el tick del slot `coin_id`, con la misma resolución que `try_spec`
/// pero sin clonar el spec (sin asignaciones: se lee en cada evento).
#[inline(always)]
pub fn tick_size_de(coin_id: usize) -> Option<f64> {
    let registry = DYNAMIC_REGISTRY.load();
    let universe = crate::symbols::get_active_universe_ref();
    if universe.is_empty() {
        return registry.get(coin_id).map(|s| s.tick_size);
    }
    let symbol = universe.get(coin_id)?;
    registry
        .iter()
        .find(|s| s.symbol.eq_ignore_ascii_case(symbol))
        .map(|s| s.tick_size)
}

#[inline(always)]
pub fn try_symbol(coin_id: usize) -> Option<String> {
    let universe = crate::symbols::get_active_universe_ref();
    if !universe.is_empty() {
        return universe.get(coin_id).cloned();
    }
    let registry = DYNAMIC_REGISTRY.load();
    registry.get(coin_id).map(|s| s.symbol.clone())
}

/// P5 (Camino Caliente): Acceso cero-copia al símbolo del slot `coin_id` sin alojar `String` en el heap.
#[inline(always)]
pub fn with_symbol<F, R>(coin_id: usize, f: F) -> Option<R>
where
    F: FnOnce(&str) -> R,
{
    let universe = crate::symbols::get_active_universe_ref();
    if !universe.is_empty() {
        return universe.get(coin_id).map(|s| f(s.as_str()));
    }
    let registry = DYNAMIC_REGISTRY.load();
    registry.get(coin_id).map(|s| f(s.symbol.as_str()))
}

/// CL-62 (LC-F1-03): ¿el slot `coin_id` es `simbolo`? Mismo espacio de
/// índices que `try_symbol` (el universo; el registro sólo con el universo
/// vacío), sin copiar el nombre: lo consulta el camino caliente.
#[inline]
pub fn slot_es_simbolo(coin_id: usize, simbolo: &str) -> bool {
    let en_universo = crate::symbols::with_active_universe(|u| {
        (!u.is_empty()).then(|| u.get(coin_id).is_some_and(|s| s.eq_ignore_ascii_case(simbolo)))
    });
    en_universo.unwrap_or_else(|| {
        DYNAMIC_REGISTRY
            .load()
            .get(coin_id)
            .is_some_and(|s| s.symbol.eq_ignore_ascii_case(simbolo))
    })
}

#[inline(always)]
pub fn try_index(symbol: &str) -> Option<usize> {
    let universe = crate::symbols::get_active_universe_ref();
    let sym_upper = symbol.to_uppercase();
    if !universe.is_empty() {
        return universe.iter().position(|s| s.to_uppercase() == sym_upper);
    }
    let registry = DYNAMIC_REGISTRY.load();
    registry
        .iter()
        .position(|s| s.symbol.to_uppercase() == sym_upper)
}

pub fn get_official_binance_spec(symbol: &str) -> SymbolSpec {
    let sym_upper = symbol.to_uppercase();
    let (step_size, tick_size, min_qty) = match sym_upper.as_str() {
        "BTCUSDT" => (0.001, 0.1, 0.001),
        "ETHUSDT" => (0.01, 0.01, 0.01),
        "SOLUSDT" => (0.1, 0.01, 0.1),
        "BNBUSDT" => (0.01, 0.01, 0.01),
        "DOGEUSDT" => (1.0, 0.00001, 1.0),
        "XRPUSDT" => (0.1, 0.0001, 0.1),
        "ADAUSDT" => (1.0, 0.0001, 1.0),
        "AVAXUSDT" => (0.01, 0.001, 0.01),
        "LINKUSDT" => (0.01, 0.001, 0.01),
        "SUIUSDT" => (0.1, 0.0001, 0.1),
        "NEARUSDT" => (0.1, 0.001, 0.1),
        "APTUSDT" => (0.1, 0.001, 0.1),
        "ARBUSDT" => (0.1, 0.0001, 0.1),
        "OPUSDT" => (0.1, 0.0001, 0.1),
        "MATICUSDT" | "POLUSDT" => (1.0, 0.0001, 1.0),
        "DOTUSDT" => (0.1, 0.001, 0.1),
        _ => (0.01, 0.001, 0.01),
    };
    SymbolSpec {
        symbol: sym_upper,
        step_size,
        tick_size,
        min_qty,
        min_notional: 5.0, // Binance USDⓈ-M Futures Official Min Notional
        max_leverage: 20,
        maker_fee: 0.0002, // 0.02%
        taker_fee: 0.0005, // 0.05%
        is_shadow: false,
    }
}

fn get_default_specs() -> Vec<SymbolSpec> {
    Vec::new()
}
