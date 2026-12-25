use arc_swap::ArcSwap;
use crossbeam_skiplist::SkipMap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParameterKind {
    Fixed,
    Adaptive,
}

#[derive(Serialize, Deserialize)]
pub struct RegistrySnapshot {
    pub parameters: Vec<ParameterSnapshot>,
}

#[derive(Serialize, Deserialize)]
pub struct ParameterSnapshot {
    pub name: String,
    pub kind: ParameterKind,
    pub value_bits: u64,
    pub owner: String,
    pub timestamp: i64,
}

pub struct Parameter {
    pub id: Uuid,
    pub name: String,
    pub kind: ParameterKind,
    pub value: AtomicU64,
    pub owner: String,

    pub timestamp: AtomicI64,
}

impl Parameter {
    pub fn new(name: &str, kind: ParameterKind, initial_value: f64, owner: &str) -> Self {
        Self::new_with_ts(
            name,
            kind,
            initial_value,
            owner,
            chrono::Utc::now().timestamp_millis(),
        )
    }

    pub fn new_with_ts(
        name: &str,
        kind: ParameterKind,
        initial_value: f64,
        owner: &str,
        timestamp: i64,
    ) -> Self {
        Self {
            id: Uuid::now_v7(),
            name: name.to_string(),
            kind,
            value: AtomicU64::new(initial_value.to_bits()),
            owner: owner.to_string(),
            timestamp: AtomicI64::new(timestamp),
        }
    }

    pub fn get_value(&self) -> f64 {
        f64::from_bits(self.value.load(Ordering::Relaxed))
    }

    pub fn set_value(&self, val: f64) {
        self.set_value_with_ts(val, chrono::Utc::now().timestamp_millis());
    }

    pub fn set_value_with_ts(&self, val: f64, ts: i64) {
        self.value.store(val.to_bits(), Ordering::Relaxed);
        self.timestamp.store(ts, Ordering::Relaxed);
    }

    pub fn get_timestamp(&self) -> i64 {
        self.timestamp.load(Ordering::Relaxed)
    }
}

/// D148 — entrada de la caché caliente del registro: el `Arc<Parameter>`
/// resuelto para `name`, o `None` confirmado en la generación `gen`.
/// Los `Parameter` nunca se reemplazan ni se borran una vez insertados
/// (toda escritura muta el valor atómico in situ), así que una entrada
/// positiva sigue siendo la entrada viva del `SkipMap` para siempre.
struct HotEntry {
    param: Option<Arc<Parameter>>,
    /// Atómica para renovar una ausencia caducada sin clonar la caché.
    gen: AtomicU64,
}

impl Clone for HotEntry {
    fn clone(&self) -> Self {
        Self {
            param: self.param.clone(),
            gen: AtomicU64::new(self.gen.load(Ordering::Relaxed)),
        }
    }
}

/// P2a.1: multiplicador impar de 64 bits estilo FxHash para dispersar la cache
/// privada `hot` sin dependencias externas ni `unsafe`.
const HOT_HASH_K: u64 = 0x517cc1b727220a95;

/// P2a.1: hasher rapido sin estado aleatorio para la cache privada `hot` de
/// `OmniscientRegistry` (nunca iterada, ni usada en `Debug` ni serializacion).
#[derive(Clone, Default)]
struct HotHasher {
    hash: u64,
}

impl HotHasher {
    #[inline(always)]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(HOT_HASH_K);
    }
}

impl Hasher for HotHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let h = self.hash ^ (self.hash >> 32);
        h.wrapping_mul(HOT_HASH_K)
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.add_word(u64::from_le_bytes(*chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for &b in rem {
                tail = (tail << 8) | u64::from(b);
            }
            tail |= (rem.len() as u64) << 56;
            self.add_word(tail);
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.add_word(u64::from(i));
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.add_word(u64::from(i));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.add_word(u64::from(i));
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

/// P2a.1: constructor del hasher `HotHasher` para la cache `hot`.
#[derive(Clone, Copy, Default, Debug)]
struct HotBuildHasher;

impl BuildHasher for HotBuildHasher {
    type Hasher = HotHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        HotHasher { hash: 0 }
    }
}

/// D148 — resultado de una consulta a la caché caliente.
enum HotLookup {
    /// Parámetro presente: Arc idéntico al del mapa.
    Param(Arc<Parameter>),
    /// Ausencia confirmada en la generación actual de inserciones.
    Absent,
    /// Sin entrada o entrada negativa invalidada por una inserción nueva.
    Unknown,
}

pub struct OmniscientRegistry {
    // Usamos SkipMap para concurrencia lock-free verdadera
    map: SkipMap<String, Arc<Parameter>>,
    /// Reloj de eventos activo (ms) para desacoplar el camino caliente de llamadas a chrono::Utc::now() (P1)
    active_event_time_ms: AtomicI64,
    /// D148: generación de claves nuevas insertadas. Avanza en cada
    /// `map.insert` y declara obsoletas las ausencias cacheadas (las
    /// presencias no caducan: el `Arc<Parameter>` es estable de por vida).
    insert_gen: AtomicU64,
    /// D148: caché caliente nombre→Parameter como espejo de sólo lectura
    /// del `SkipMap`. Leer el `Arc` cacheado equivale a buscar en el mapa:
    /// el valor se lee del mismo `AtomicU64`, bit a bit.
    hot: ArcSwap<HashMap<Box<str>, HotEntry, HotBuildHasher>>,
    /// REG1: generacion estructural del mapa; sube en cada alta de clave.
    /// Los ParameterHandle la comparan para detectar un Parameter sustituido.
    generation: AtomicU64,
}

/// REG1: Resolucion unica de una clave a su `Parameter`.
///
/// Escribir por el handle tiene EXACTAMENTE los mismos efectos observables
/// que `set(name, val)`: mismo valor, misma marca de tiempo y el mismo
/// `Parameter` que verian `get_*` y `take_snapshot`.
/// Si la clave fue sustituida (la generacion subio), el handle queda
/// obsoleto y `write_handle` devuelve false para forzar re-resolucion.
#[derive(Clone)]
pub struct ParameterHandle {
    param: Arc<Parameter>,
    generation: u64,
}

impl ParameterHandle {
    /// REG3: generacion estructural con la que se resolvio este handle.
    #[inline(always)]
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

impl std::fmt::Debug for OmniscientRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OmniscientRegistry")
            .field("parameters_count", &self.map.len())
            .finish()
    }
}

#[inline(always)]
pub fn format_scoped_key<F, R>(prefix: &str, separator: &str, suffix: &str, f: F) -> R
where
    F: FnOnce(&str) -> R,
{
    let mut buf = [0u8; 96];
    let p_bytes = prefix.as_bytes();
    let s_bytes = separator.as_bytes();
    let su_bytes = suffix.as_bytes();
    let total = p_bytes.len() + s_bytes.len() + su_bytes.len();
    if total <= buf.len() {
        buf[..p_bytes.len()].copy_from_slice(p_bytes);
        buf[p_bytes.len()..p_bytes.len() + s_bytes.len()].copy_from_slice(s_bytes);
        buf[p_bytes.len() + s_bytes.len()..total].copy_from_slice(su_bytes);
        if let Ok(s) = std::str::from_utf8(&buf[..total]) {
            return f(s);
        }
    }
    f(&format!("{}{}{}", prefix, separator, suffix))
}

#[inline(always)]
pub fn format_coin_key<F, R>(coin_id: usize, name: &str, f: F) -> R
where
    F: FnOnce(&str) -> R,
{
    let mut buf = [0u8; 64];
    buf[0] = b'c';
    let mut cid = coin_id;
    let mut num_buf = [0u8; 20];
    let mut num_len = 0;
    if cid == 0 {
        num_buf[0] = b'0';
        num_len = 1;
    } else {
        while cid > 0 {
            num_buf[num_len] = b'0' + (cid % 10) as u8;
            cid /= 10;
            num_len += 1;
        }
        num_buf[..num_len].reverse();
    }
    let total = 1 + num_len + 1 + name.len();
    if total <= buf.len() {
        buf[1..1 + num_len].copy_from_slice(&num_buf[..num_len]);
        buf[1 + num_len] = b':';
        buf[2 + num_len..total].copy_from_slice(name.as_bytes());
        if let Ok(s) = std::str::from_utf8(&buf[..total]) {
            return f(s);
        }
    }
    f(&format!("c{}:{}", coin_id, name))
}

impl OmniscientRegistry {
    pub fn new() -> Self {
        Self {
            map: SkipMap::new(),
            active_event_time_ms: AtomicI64::new(0),
            insert_gen: AtomicU64::new(0),
            hot: ArcSwap::from_pointee(HashMap::with_hasher(HotBuildHasher)),
            generation: AtomicU64::new(0),
        }
    }

    /// D148: consulta la caché caliente sin tocar el SkipMap.
    #[inline(always)]
    fn hot_lookup(&self, name: &str) -> HotLookup {
        let hot = self.hot.load();
        match hot.get(name) {
            Some(e) => match &e.param {
                Some(p) => HotLookup::Param(p.clone()),
                None if e.gen.load(Ordering::Relaxed)
                    == self.insert_gen.load(Ordering::Relaxed) =>
                {
                    HotLookup::Absent
                }
                None => HotLookup::Unknown,
            },
            None => HotLookup::Unknown,
        }
    }

    /// D148: registra en la caché caliente el resultado de una búsqueda en
    /// el SkipMap. `gen` es la generación leída ANTES de la búsqueda: una
    /// ausencia sólo es válida si ninguna inserción la ha superado.
    fn hot_store(&self, name: &str, param: Option<Arc<Parameter>>, gen: u64) {
        let hot = self.hot.load_full();
        if param.is_none() {
            // Cada alta caduca todas las ausencias: volver a confirmar una no
            // justifica copiar el mapa entero.
            if let Some(e) = hot.get(name).filter(|e| e.param.is_none()) {
                e.gen.fetch_max(gen, Ordering::Relaxed);
                return;
            }
        }
        let mut map = (*hot).clone();
        let gen = AtomicU64::new(gen);
        map.insert(name.into(), HotEntry { param, gen });
        self.hot.store(Arc::new(map));
    }

    /// D148: inserción de una clave nueva: publica el parámetro en el mapa,
    /// avanza la generación (invalida ausencias cacheadas) y calienta la
    /// entrada positiva. El `fetch_add` va DESPUÉS de `map.insert`: una
    /// ausencia cacheada con la generación vigente garantiza que el mapa
    /// tampoco la contiene.
    fn insert_param(&self, name: &str, kind: ParameterKind, val: f64, owner: &str, ts: i64) {
        let arc = Arc::new(Parameter::new_with_ts(name, kind, val, owner, ts));
        // REG1 r2 + D148: get_or_insert_with garantiza que el Arc de una
        // clave nunca se sustituye en carrera; si otro escritor gano la
        // primera insercion se escribe sobre el Parameter compartido, igual
        // que un set posterior.
        let entry = self
            .map
            .get_or_insert_with(name.to_string(), || arc.clone());
        let stored = entry.value().clone();
        self.insert_gen.fetch_add(1, Ordering::Relaxed);
        self.hot_store(
            name,
            Some(stored.clone()),
            self.insert_gen.load(Ordering::Relaxed),
        );
        if Arc::ptr_eq(&stored, &arc) {
            // El alta se publica con AcqRel DESPUES de insertar (Release):
            // los resolve_handle con Acquire la observan ordenadamente.
            self.generation.fetch_add(1, Ordering::AcqRel);
        } else {
            stored.set_value_with_ts(val, ts);
        }
    }

    /// F1-115: Comprueba si el registro está vacío sin locks ni clones.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// F1-115: Retorna el número de parámetros registrados.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// P1: Actualiza el reloj de eventos en el registro (1 atomic write por evento, 0.3 ns).
    #[inline(always)]
    pub fn update_event_time(&self, event_time_ms: i64) {
        self.active_event_time_ms
            .store(event_time_ms, Ordering::Relaxed);
    }

    /// P1: Obtiene el reloj de eventos activo registrado.
    #[inline(always)]
    pub fn get_event_time(&self) -> i64 {
        self.active_event_time_ms.load(Ordering::Relaxed)
    }

    /// P1: Obtiene el timestamp actual para escrituras sin syscall en el camino caliente.
    #[inline(always)]
    pub fn current_timestamp_ms(&self) -> i64 {
        let ts = self.active_event_time_ms.load(Ordering::Relaxed);
        if ts > 0 {
            ts
        } else {
            chrono::Utc::now().timestamp_millis()
        }
    }

    pub fn register(&self, param: Parameter) -> Result<(), String> {
        let name = param.name.clone();
        // REG1 r2 + D148: el Arc de una clave nunca se sustituye; dos altas
        // concurrentes comparten el mismo Parameter via get_or_insert_with.
        // insert_gen (D148) invalida las ausencias cacheadas y generation
        // (REG1) invalida los ParameterHandle.
        let arc = Arc::new(param);
        let entry = self.map.get_or_insert_with(name.clone(), || arc.clone());
        if Arc::ptr_eq(entry.value(), &arc) {
            self.insert_gen.fetch_add(1, Ordering::Relaxed);
            self.generation.fetch_add(1, Ordering::AcqRel);
            Ok(())
        } else {
            Err(format!("Parameter {} already exists!", name))
        }
    }

    pub fn set(&self, name: &str, val: f64) {
        let ts = self.current_timestamp_ms();
        match self.hot_lookup(name) {
            HotLookup::Param(p) => {
                p.set_value_with_ts(val, ts);
                return;
            }
            HotLookup::Absent => {
                self.insert_param(name, ParameterKind::Adaptive, val, "system", ts);
                return;
            }
            HotLookup::Unknown => {}
        }
        let gen = self.insert_gen.load(Ordering::Relaxed);
        if let Some(entry) = self.map.get(name) {
            entry.value().set_value_with_ts(val, ts);
            self.hot_store(name, Some(entry.value().clone()), gen);
        } else {
            self.insert_param(name, ParameterKind::Adaptive, val, "system", ts);
        }
    }

    pub fn register_or_update(&self, name: &str, kind: ParameterKind, val: f64, owner: &str) {
        let ts = self.current_timestamp_ms();
        self.register_or_update_with_ts(name, kind, val, owner, ts);
    }

    pub fn register_or_update_with_ts(
        &self,
        name: &str,
        kind: ParameterKind,
        val: f64,
        owner: &str,
        ts: i64,
    ) {
        match self.hot_lookup(name) {
            HotLookup::Param(p) => {
                p.set_value_with_ts(val, ts);
                return;
            }
            HotLookup::Absent => {
                self.insert_param(name, kind, val, owner, ts);
                return;
            }
            HotLookup::Unknown => {}
        }
        let gen = self.insert_gen.load(Ordering::Relaxed);
        if let Some(entry) = self.map.get(name) {
            entry.value().set_value_with_ts(val, ts);
            self.hot_store(name, Some(entry.value().clone()), gen);
        } else {
            self.insert_param(name, kind, val, owner, ts);
        }
    }

    /// REG1 r2: Generacion estructural actual del registro (Acquire: se
    /// empareja con el fetch_add AcqRel de cada alta de clave).
    #[inline(always)]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// REG1: Resuelve `name` a su `Parameter` actual con UNA sola busqueda.
    /// Devuelve None si la clave no existe (igual que `get` devolviendo None).
    #[inline]
    pub fn resolve_handle(&self, name: &str) -> Option<ParameterHandle> {
        // REG1 r2: Acquire de la generacion ANTES de map.get. Si un alta
        // ocurre entre ambas lecturas, el handle queda marcado con la
        // generacion vieja y write_handle lo rechaza (re-resolucion segura).
        let gen = self.generation.load(Ordering::Acquire);
        let entry = self.map.get(name)?;
        Some(ParameterHandle {
            param: entry.value().clone(),
            generation: gen,
        })
    }

    /// REG1: Escribe `val` con los MISMOS efectos que `set(name, val)` pero
    /// sin buscar la clave: valor, marca de tiempo y Parameter identicos.
    /// Devuelve false si la generacion cambio desde que se resolvio el handle.
    #[inline(always)]
    pub fn write_handle(&self, handle: &ParameterHandle, val: f64) -> bool {
        if handle.generation != self.generation.load(Ordering::Acquire) {
            return false;
        }
        handle
            .param
            .set_value_with_ts(val, self.current_timestamp_ms());
        true
    }

    /// REG1: `set` con el handle cacheado en `slot`: resuelve la clave solo
    /// cuando el slot esta vacio o la generacion cambio; despues escribe sin
    /// buscar. Efectos observables identicos a `set` en todos los casos.
    #[inline]
    pub fn set_cached(&self, name: &str, slot: &mut Option<ParameterHandle>, val: f64) {
        if let Some(h) = slot.as_ref() {
            if self.write_handle(h, val) {
                return;
            }
        }
        self.set(name, val);
        *slot = self.resolve_handle(name);
    }

    /// REG1 r2: `set_for_coin` con handle cacheado en un slot fijo del
    /// arreglo del llamador (sin HashMap); la clave compuesta
    /// "c{coin_id}:{name}" solo se construye en el camino frio.
    /// Efectos identicos a `set_for_coin` en todos los casos.
    #[inline]
    pub fn set_for_coin_cached(
        &self,
        coin_id: usize,
        name: &str,
        slot: &mut Option<ParameterHandle>,
        val: f64,
    ) {
        if let Some(h) = slot.as_ref() {
            if self.write_handle(h, val) {
                return;
            }
        }
        format_coin_key(coin_id, name, |key| {
            self.set(key, val);
            *slot = self.resolve_handle(key);
        });
    }

    /// REG1 r2: `set_scoped` con handle cacheado en un slot fijo; la clave
    /// compuesta "{symbol}_{name}" solo se construye en el camino frio.
    /// Efectos identicos a `set_scoped` en todos los casos.
    #[inline]
    pub fn set_scoped_cached(
        &self,
        symbol: &str,
        name: &str,
        slot: &mut Option<ParameterHandle>,
        val: f64,
    ) {
        if let Some(h) = slot.as_ref() {
            if self.write_handle(h, val) {
                return;
            }
        }
        format_scoped_key(symbol, "_", name, |key| {
            self.set(key, val);
            *slot = self.resolve_handle(key);
        });
    }

    pub fn get(&self, name: &str, _consumer_name: &str) -> Option<Arc<Parameter>> {
        match self.hot_lookup(name) {
            HotLookup::Param(p) => return Some(p),
            HotLookup::Absent => return None,
            HotLookup::Unknown => {}
        }
        let gen = self.insert_gen.load(Ordering::Relaxed);
        let found = self.map.get(name).map(|entry| entry.value().clone());
        self.hot_store(name, found.clone(), gen);
        found
    }

    /// Lectura directa y rápida del valor numérico sin clonar Arc ni mutar sets de consumidores (Hot-Path HFT)
    /// TENSORG1 (P1.1): delega en `get_value_raw`; la respuesta y el estado de `hot`
    /// son idénticos bit a bit en todos los casos (hit, ausencia y fallo).
    #[inline(always)]
    pub fn get_value_fast(&self, name: &str) -> Option<f64> {
        self.get_value_raw(name)
    }

    /// TENSOR3: lectura cruda del valor (conserva Some(NaN)/Some(Inf)) que en
    /// el camino caliente lee el AtomicU64 del Parameter en sitio, sin
    /// clonar ni soltar el Arc. Misma respuesta que get_value_fast.
    #[inline(always)]
    pub fn get_value_raw(&self, name: &str) -> Option<f64> {
        enum Hit {
            Val(f64),
            Absent,
            Miss,
        }
        let hit = {
            let hot = self.hot.load();
            match hot.get(name) {
                Some(e) => match &e.param {
                    Some(p) => Hit::Val(p.get_value()),
                    None if e.gen.load(Ordering::Relaxed)
                        == self.insert_gen.load(Ordering::Relaxed) =>
                    {
                        Hit::Absent
                    }
                    None => Hit::Miss,
                },
                None => Hit::Miss,
            }
        };
        match hit {
            Hit::Val(v) => return Some(v),
            Hit::Absent => return None,
            Hit::Miss => {}
        }
        let gen = self.insert_gen.load(Ordering::Relaxed);
        let found = self.map.get(name).map(|entry| entry.value().clone());
        self.hot_store(name, found.clone(), gen);
        found.map(|p| p.get_value())
    }

    /// TENSOR3: valor crudo escopado (simbolo + coin_id) con el mismo orden de
    /// ambitos y la misma semantica "primera clave existente gana, Some(NaN)
    /// conservado" que get_scoped_parameter[_strict](...).map(|p| p.get_value()),
    /// pero sin clonar el Arc en caliente. Con strict=true no hay fallback global.
    #[inline(always)]
    pub fn get_scoped_parameter_value(
        &self,
        symbol: Option<&str>,
        coin_id: Option<usize>,
        name: &str,
        strict: bool,
    ) -> Option<f64> {
        if let Some(sym) = symbol {
            if !sym.is_empty() {
                let v = format_scoped_key(sym, "_", name, |k| self.get_value_raw(k));
                if v.is_some() {
                    return v;
                }
            }
        }
        if let Some(cid) = coin_id {
            let v = format_coin_key(cid, name, |k| self.get_value_raw(k));
            if v.is_some() {
                return v;
            }
        }
        if strict {
            None
        } else {
            self.get_value_raw(name)
        }
    }

    /// Lectura directa con fallback por defecto ante ausencia o valor no finito / desconocido (Hot-Path HFT)
    #[inline(always)]
    pub fn get_value_or(&self, name: &str, default: f64) -> f64 {
        match self.get_value_fast(name) {
            Some(v) if v.is_finite() => v,
            _ => default,
        }
    }

    /// D-07: Namespacing por activo: registra o actualiza un parámetro prefijado por símbolo con zero heap-allocation.
    #[inline(always)]
    pub fn set_scoped(&self, symbol: &str, name: &str, val: f64) {
        format_scoped_key(symbol, "_", name, |scoped_name| {
            self.set(scoped_name, val);
        });
    }

    /// D-07: Lectura con resolución de ámbito: busca `{symbol}_{name}` y si no existe busca `{name}` sin heap-allocation.
    #[inline(always)]
    pub fn get_scoped(
        &self,
        symbol: &str,
        name: &str,
        consumer_name: &str,
    ) -> Option<Arc<Parameter>> {
        format_scoped_key(symbol, "_", name, |scoped_name| {
            self.get(scoped_name, consumer_name)
                .or_else(|| self.get(name, consumer_name))
        })
    }

    /// D-07: Lectura rápida O(1) con resolución de ámbito y fallback por defecto (Zero Heap Allocation Hot-Path).
    #[inline(always)]
    pub fn get_scoped_value_or(&self, symbol: &str, name: &str, default: f64) -> f64 {
        format_scoped_key(symbol, "_", name, |scoped_name| {
            if let Some(v) = self.get_value_fast(scoped_name) {
                if v.is_finite() {
                    return v;
                }
            }
            if let Some(v) = self.get_value_fast(name) {
                if v.is_finite() {
                    return v;
                }
            }
            default
        })
    }

    /// D-07: Lectura estricta escopada por símbolo SIN fallback al parámetro global (Aislamiento Multi-Activo).
    #[inline(always)]
    pub fn get_scoped_strict(&self, symbol: &str, name: &str) -> Option<f64> {
        format_scoped_key(symbol, "_", name, |scoped_name| {
            self.get_value_fast(scoped_name)
        })
    }

    /// D38: Namespacing por índice numérico de activo con stack buffer (Zero Heap Allocation Hot-Path).
    #[inline(always)]
    pub fn set_for_coin(&self, coin_id: usize, name: &str, val: f64) {
        format_coin_key(coin_id, name, |key| {
            self.set(key, val);
        });
    }

    /// D38: Lectura por índice numérico de activo con fallback al parámetro global sin heap allocation.
    #[inline(always)]
    pub fn get_for_coin_or(&self, coin_id: usize, name: &str, default: f64) -> f64 {
        format_coin_key(coin_id, name, |key| {
            if let Some(v) = self.get_value_fast(key) {
                if v.is_finite() {
                    return v;
                }
            }
            if let Some(v) = self.get_value_fast(name) {
                if v.is_finite() {
                    return v;
                }
            }
            default
        })
    }

    /// D38: Lectura estricta por coin_id SIN fallback al parámetro global (Aislamiento Multi-Activo Estricto).
    #[inline(always)]
    pub fn get_for_coin_strict(&self, coin_id: usize, name: &str) -> Option<f64> {
        format_coin_key(coin_id, name, |key| self.get_value_fast(key))
    }

    /// D38: Lectura estricta por coin_id con default SIN fallback al parámetro global (Aislamiento Multi-Activo Estricto).
    #[inline(always)]
    pub fn get_for_coin_strict_or(&self, coin_id: usize, name: &str, default: f64) -> f64 {
        self.get_for_coin_strict(coin_id, name)
            .filter(|v| v.is_finite())
            .unwrap_or(default)
    }

    /// D-219: Lectura polimórfica escopada por activo (símbolo + coin_id) con fallback transparente al global (Zero Heap Alloc).
    #[inline(always)]
    pub fn get_scoped_parameter(
        &self,
        symbol: Option<&str>,
        coin_id: Option<usize>,
        name: &str,
        consumer_name: &str,
    ) -> Option<Arc<Parameter>> {
        if let Some(sym) = symbol {
            if !sym.is_empty() {
                let p = format_scoped_key(sym, "_", name, |scoped_name| {
                    self.get(scoped_name, consumer_name)
                });
                if p.is_some() {
                    return p;
                }
            }
        }
        if let Some(cid) = coin_id {
            let p = format_coin_key(cid, name, |scoped_cid| self.get(scoped_cid, consumer_name));
            if p.is_some() {
                return p;
            }
        }
        self.get(name, consumer_name)
    }

    /// D-219: Lectura rápida O(1) de valor numérico escopado por activo (símbolo + coin_id) con stack buffer.
    #[inline(always)]
    pub fn get_scoped_val_or(
        &self,
        symbol: Option<&str>,
        coin_id: Option<usize>,
        name: &str,
        default: f64,
    ) -> f64 {
        if let Some(sym) = symbol {
            if !sym.is_empty() {
                let val = format_scoped_key(sym, "_", name, |scoped_name| {
                    self.get_value_fast(scoped_name)
                });
                if let Some(v) = val {
                    if v.is_finite() {
                        return v;
                    }
                }
            }
        }
        if let Some(cid) = coin_id {
            let val = format_coin_key(cid, name, |scoped_cid| self.get_value_fast(scoped_cid));
            if let Some(v) = val {
                if v.is_finite() {
                    return v;
                }
            }
        }
        if let Some(v) = self.get_value_fast(name) {
            if v.is_finite() {
                return v;
            }
        }
        default
    }

    /// LC-F1-06 / D-219: Lectura polimórfica escopada por activo (símbolo + coin_id)
    /// SIN fallback al parámetro global (Aislamiento Multi-Activo Estricto, Zero Heap Alloc).
    #[inline(always)]
    pub fn get_scoped_parameter_strict(
        &self,
        symbol: Option<&str>,
        coin_id: Option<usize>,
        name: &str,
        consumer_name: &str,
    ) -> Option<Arc<Parameter>> {
        if let Some(sym) = symbol {
            if !sym.is_empty() {
                let p = format_scoped_key(sym, "_", name, |scoped_name| {
                    self.get(scoped_name, consumer_name)
                });
                if p.is_some() {
                    return p;
                }
            }
        }
        if let Some(cid) = coin_id {
            let p = format_coin_key(cid, name, |scoped_cid| self.get(scoped_cid, consumer_name));
            if p.is_some() {
                return p;
            }
        }
        None
    }

    /// LC-F1-06 / D-219: Lectura rápida O(1) de valor numérico escopado por activo (símbolo + coin_id)
    /// SIN fallback al parámetro global (Aislamiento Multi-Activo Estricto, Zero Heap Alloc).
    #[inline(always)]
    pub fn get_scoped_val_strict_or(
        &self,
        symbol: Option<&str>,
        coin_id: Option<usize>,
        name: &str,
        default: f64,
    ) -> f64 {
        if let Some(sym) = symbol {
            if !sym.is_empty() {
                let val = format_scoped_key(sym, "_", name, |scoped_name| {
                    self.get_value_fast(scoped_name)
                });
                if let Some(v) = val {
                    if v.is_finite() {
                        return v;
                    }
                }
            }
        }
        if let Some(cid) = coin_id {
            let val = format_coin_key(cid, name, |scoped_cid| self.get_value_fast(scoped_cid));
            if let Some(v) = val {
                if v.is_finite() {
                    return v;
                }
            }
        }
        default
    }

    /// LC-F1-06 / D-219 / P5: Lectura rápida O(1) opcional de valor numérico escopado por activo (símbolo + coin_id)
    /// SIN fallback al parámetro global (Aislamiento Multi-Activo Estricto, Zero Heap Alloc).
    #[inline(always)]
    pub fn get_scoped_val_strict(
        &self,
        symbol: Option<&str>,
        coin_id: Option<usize>,
        name: &str,
    ) -> Option<f64> {
        let v = self.get_scoped_val_strict_or(symbol, coin_id, name, f64::NAN);
        if v.is_finite() {
            Some(v)
        } else {
            None
        }
    }

    pub fn detect_collisions(&self) -> Vec<String> {
        // Since we prevent duplicates on register, collisions in a strict map sense are avoided.
        // However, if strategies attempt to register the same name, the `register` returns Err.
        Vec::new()
    }

    pub fn scan_all(&self) -> Vec<Arc<Parameter>> {
        let mut all = Vec::with_capacity(self.map.len());
        for entry in self.map.iter() {
            all.push(entry.value().clone());
        }
        all
    }

    pub fn take_snapshot(&self) -> RegistrySnapshot {
        let mut parameters = Vec::with_capacity(self.map.len());
        for entry in self.map.iter() {
            let p = entry.value();
            parameters.push(ParameterSnapshot {
                name: p.name.clone(),
                kind: p.kind,
                value_bits: p.value.load(Ordering::Relaxed),
                owner: p.owner.clone(),
                timestamp: p.timestamp.load(Ordering::Relaxed),
            });
        }
        RegistrySnapshot { parameters }
    }

    pub fn restore_from_snapshot(&self, snapshot: &RegistrySnapshot) -> usize {
        let mut restored = 0;
        for p in &snapshot.parameters {
            let val = f64::from_bits(p.value_bits);
            self.register_or_update_with_ts(&p.name, p.kind, val, &p.owner, p.timestamp);
            restored += 1;
        }
        restored
    }

    /// Reconcilia valores de estado atómico con datos confirmados por REST API (Punto #275)
    pub fn reconcile_with_remote(&self, remote_values: &[(String, f64)], owner: &str) -> usize {
        let mut reconciled = 0;
        for (name, val) in remote_values {
            if val.is_finite() {
                self.register_or_update(name, ParameterKind::Adaptive, *val, owner);
                reconciled += 1;
            }
        }
        reconciled
    }

    pub fn persist_to_disk(&self, path: &str) -> std::io::Result<()> {
        let snapshot = self.take_snapshot();
        let bytes = bincode::serialize(&snapshot).map_err(std::io::Error::other)?;

        let path_str = path.to_string();

        // FASE 2 FIX: Desacoplar I/O bloqueante (Zero-Copy lock-in prevention)
        // El sync_all() y rename bloquean el disco duro, paralizando el ciclo de decisión.
        // Se delega la persistencia física a un hilo esclavo huérfano.
        std::thread::spawn(move || {
            let tmp_path = format!("{}.tmp", path_str);
            if let Ok(mut file) = File::create(&tmp_path) {
                let _ = file.write_all(&bytes);
                let _ = file.sync_all();
            }
            if std::path::Path::new(&path_str).exists() {
                let _ = std::fs::remove_file(&path_str);
            }
            let _ = std::fs::rename(&tmp_path, &path_str);
        });

        Ok(())
    }
}

/// REG2: estado cacheado de la resolucion de UN nivel de lectura.
///
/// A diferencia del handle de escritura (REG1), aqui tambien se cachea la
/// AUSENCIA: `Absent(g)` dice "la clave no existia en la generacion g" y solo
/// se revalida cuando `generation()` cambia (las claves nunca se borran y el
/// Arc de una clave presente nunca se sustituye, ver REG1 r2). En `Present`
/// se guarda el `Parameter` canonico; el VALOR nunca se cachea: cada lectura
/// lo lee fresco de `value` con el mismo Ordering Relaxed que `get_value_fast`.
#[derive(Clone)]
pub enum ReadLevel {
    /// Sin resolver todavia.
    Empty,
    /// Clave presente: el Parameter es canonico y no se sustituye nunca.
    Present(ParameterHandle),
    /// Clave ausente en la generacion indicada; revalidar solo si cambio.
    Absent(u64),
}

impl OmniscientRegistry {
    /// REG2: lectura cacheada de UN nivel de clave literal.
    /// Devuelve el valor actual (leido fresco del Parameter) si la clave
    /// existe; None si estaba ausente en la generacion cacheada y la
    /// generacion de inserciones no ha cambiado. Equivale a
    /// `get_value_fast(name)` pero sin busqueda SkipMap en estado estable.
    #[inline]
    pub fn read_level(&self, name: &str, slot: &mut ReadLevel) -> Option<f64> {
        // Una ausencia cacheada solo es valida mientras la generacion no se mueva.
        let stale_absent = matches!(&*slot, ReadLevel::Absent(g) if *g != self.generation());
        if stale_absent {
            *slot = ReadLevel::Empty;
        }
        match slot {
            ReadLevel::Present(h) => Some(h.param.get_value()),
            ReadLevel::Absent(_) => None,
            ReadLevel::Empty => {
                // Resolve con la misma disciplina que resolve_handle: generacion
                // Acquire ANTES de map.get.
                let gen = self.generation();
                if let Some(entry) = self.map.get(name) {
                    let param = entry.value().clone();
                    let v = param.get_value();
                    *slot = ReadLevel::Present(ParameterHandle {
                        param,
                        generation: gen,
                    });
                    Some(v)
                } else {
                    *slot = ReadLevel::Absent(gen);
                    None
                }
            }
        }
    }

    /// P2a.2: consulta `slot` sin formatear clave compuesta ni tocar `SkipMap`.
    /// Devuelve `Some(Some(v))` para `Present` (lectura atomica viva del `AtomicU64`),
    /// `Some(None)` para `Absent(g)` vigente (`g == self.generation()`), o `None` si
    /// `slot` esta `Empty` o su ausencia quedo obsoleta y requiere `format_*` + `read_level`.
    #[inline(always)]
    fn try_read_level_fast(&self, slot: &ReadLevel) -> Option<Option<f64>> {
        match slot {
            ReadLevel::Present(h) => Some(Some(h.param.get_value())),
            ReadLevel::Absent(g) if *g == self.generation() => Some(None),
            _ => None,
        }
    }

    /// REG2: `get_value_or` con slot cacheado; mismo contrato (Some finito o
    /// default; un valor no finito NO se cachea como ausente: se relee siempre).
    #[inline]
    pub fn get_value_or_cached(&self, name: &str, default: f64, slot: &mut ReadLevel) -> f64 {
        match self.read_level(name, slot) {
            Some(v) if v.is_finite() => v,
            _ => default,
        }
    }

    /// REG2: `get_for_coin_or` con slots cacheados por nivel (moneda -> global).
    /// La cadena de caida es identica a la version por nombre: cada nivel lee
    /// su valor fresco y un valor no finito cae al siguiente igual que hoy.
    #[inline]
    pub fn get_for_coin_or_cached(
        &self,
        coin_id: usize,
        name: &str,
        default: f64,
        coin_slot: &mut ReadLevel,
        global_slot: &mut ReadLevel,
    ) -> f64 {
        let coin_v = match self.try_read_level_fast(coin_slot) {
            Some(cached) => cached,
            None => format_coin_key(coin_id, name, |key| self.read_level(key, coin_slot)),
        };
        if let Some(v) = coin_v {
            if v.is_finite() {
                return v;
            }
        }
        if let Some(v) = self.read_level(name, global_slot) {
            if v.is_finite() {
                return v;
            }
        }
        default
    }

    /// REG2: `get_for_coin_strict_or` con slot cacheado del ambito moneda
    /// (sin fallback global, igual que la version por nombre).
    #[inline]
    pub fn get_for_coin_strict_or_cached(
        &self,
        coin_id: usize,
        name: &str,
        default: f64,
        coin_slot: &mut ReadLevel,
    ) -> f64 {
        let v = match self.try_read_level_fast(coin_slot) {
            Some(cached) => cached,
            None => format_coin_key(coin_id, name, |key| self.read_level(key, coin_slot)),
        };
        match v {
            Some(x) if x.is_finite() => x,
            _ => default,
        }
    }

    /// REG2: `get_scoped_value_or` con slots cacheados (simbolo -> global).
    /// NO hay guarda de simbolo vacio: igual que la version por nombre, la
    /// clave "{sym}_{name}" se busca siempre (con sym vacio es "_{name}").
    #[inline]
    pub fn get_scoped_value_or_cached(
        &self,
        symbol: &str,
        name: &str,
        default: f64,
        sym_slot: &mut ReadLevel,
        global_slot: &mut ReadLevel,
    ) -> f64 {
        let sym_v = match self.try_read_level_fast(sym_slot) {
            Some(cached) => cached,
            None => format_scoped_key(symbol, "_", name, |key| self.read_level(key, sym_slot)),
        };
        if let Some(v) = sym_v {
            if v.is_finite() {
                return v;
            }
        }
        if let Some(v) = self.read_level(name, global_slot) {
            if v.is_finite() {
                return v;
            }
        }
        default
    }
}

impl Default for OmniscientRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_register_and_get() {
        let registry = OmniscientRegistry::new();
        let param = Parameter::new("test_param", ParameterKind::Fixed, 42.0, "test_owner");
        assert!(registry.register(param).is_ok());

        let retrieved = registry.get("test_param", "test_consumer").unwrap();
        assert_eq!(retrieved.get_value(), 42.0);
        // assert!(retrieved.consumers.contains("test_consumer"));
    }

    #[test]
    fn test_reconciliation_and_snapshot_restore() {
        let registry = OmniscientRegistry::new();
        registry.register_or_update(
            "active_margin",
            ParameterKind::Adaptive,
            13.0,
            "risk_engine",
        );
        registry.register_or_update("leverage", ParameterKind::Fixed, 5.0, "risk_engine");

        let snap = registry.take_snapshot();
        assert_eq!(snap.parameters.len(), 2);

        let new_registry = OmniscientRegistry::new();
        let restored_count = new_registry.restore_from_snapshot(&snap);
        assert_eq!(restored_count, 2);
        assert_eq!(new_registry.get_value_or("active_margin", 0.0), 13.0);
        assert_eq!(new_registry.get_value_or("leverage", 0.0), 5.0);

        let updates = vec![
            ("active_margin".to_string(), 15.5),
            ("corrupt_val".to_string(), f64::NAN),
        ];
        let rec = new_registry.reconcile_with_remote(&updates, "binance_rest");
        assert_eq!(rec, 1);
        assert_eq!(new_registry.get_value_or("active_margin", 0.0), 15.5);
    }

    #[test]
    fn test_omniscient_registry_nan_and_fast_value_access() {
        let registry = OmniscientRegistry::new();
        registry.set("nan_param", f64::NAN);

        // Desconocido ≠ 0: NaN se preserva intacto en get_value_fast
        let fast_val = registry.get_value_fast("nan_param");
        assert!(fast_val.is_some());
        assert!(fast_val.unwrap().is_nan());

        // get_value_or devuelve el default ante desconocido (NaN), nunca inventa 0.0
        assert_eq!(registry.get_value_or("nan_param", 10.0), 10.0);

        assert_eq!(registry.get_value_fast("non_existent"), None);
        assert_eq!(registry.get_value_or("non_existent", 99.0), 99.0);
    }

    #[test]
    fn test_omniscient_registry_file_dump_and_reload() {
        let registry = OmniscientRegistry::new();
        registry.set("quantum_leverage", 10.0);
        registry.set("max_drawdown_limit", 0.15);

        let temp_dir = std::env::temp_dir();
        let snap_path = temp_dir.join("omni_snap_test.bin");
        let _ = std::fs::remove_file(&snap_path);
        registry
            .persist_to_disk(snap_path.to_str().unwrap())
            .expect("persist snapshot");

        // persist_to_disk delega la escritura física a un hilo esclavo
        // (I/O desacoplado): sondear con timeout en vez de asumir escritura
        // síncrona — el assert inmediato era una carrera.
        let mut existed = false;
        for _ in 0..200 {
            if snap_path.exists() {
                existed = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            existed,
            "el snapshot debe materializarse en disco tras el persist (2s max)"
        );
        // Lo escrito se puede leer y devuelve los mismos valores
        let leido: RegistrySnapshot =
            bincode::deserialize(&std::fs::read(&snap_path).unwrap()).unwrap();
        let otro = OmniscientRegistry::new();
        assert_eq!(otro.restore_from_snapshot(&leido), 2);
        assert_eq!(otro.get_value_fast("quantum_leverage"), Some(10.0));
        assert_eq!(otro.get_value_fast("max_drawdown_limit"), Some(0.15));
        let _ = std::fs::remove_file(snap_path);
    }

    #[test]
    fn test_omniscient_registry_scan_all_and_duplicate_rejection() {
        let registry = OmniscientRegistry::new();
        let p1 = Parameter::new("alpha", ParameterKind::Adaptive, 1.23, "ml_engine");
        let p2 = Parameter::new("alpha", ParameterKind::Adaptive, 4.56, "strategy_engine");

        assert!(registry.register(p1).is_ok());
        // Duplicate key rejection
        assert!(registry.register(p2).is_err());

        let all = registry.scan_all();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].name, "alpha");
        assert_eq!(all[0].get_value(), 1.23);
    }

    #[test]
    fn test_omniscient_registry_zero_alloc_scoped_and_coin_lookups() {
        let registry = OmniscientRegistry::new();
        // 1. Probar fallback al global
        assert_eq!(registry.get_for_coin_or(0, "global_param", 10.5), 10.5);
        registry.set("global_param", 99.0);
        assert_eq!(registry.get_for_coin_or(0, "global_param", 10.5), 99.0);

        // 2. Probar override específico por coin_id
        registry.set_for_coin(0, "global_param", 123.45);
        assert_eq!(registry.get_for_coin_or(0, "global_param", 10.5), 123.45);
        assert_eq!(registry.get_for_coin_or(1, "global_param", 10.5), 99.0);

        // 3. Probar scoped por símbolo
        registry.set_scoped("BTCUSDT", "spread", 0.0001);
        assert_eq!(
            registry.get_scoped_value_or("BTCUSDT", "spread", 0.0),
            0.0001
        );
        assert_eq!(
            registry.get_scoped_value_or("ETHUSDT", "spread", 0.0005),
            0.0005
        );

        // 4. Probar resolución polimórfica (símbolo + coin_id)
        assert_eq!(
            registry.get_scoped_val_or(Some("BTCUSDT"), Some(0), "spread", 0.0),
            0.0001
        );
        assert_eq!(
            registry.get_scoped_val_or(None, Some(0), "global_param", 0.0),
            123.45
        );
        assert_eq!(
            registry.get_scoped_val_or(None, None, "global_param", 0.0),
            99.0
        );
    }

    #[test]
    fn test_omniscient_registry_timestamp_freshness() {
        let registry = OmniscientRegistry::new();
        let t0 = chrono::Utc::now().timestamp_millis();
        registry.set("dynamic_metric", 1.0);
        let p = registry.get("dynamic_metric", "test").unwrap();
        assert!(p.get_timestamp() >= t0);

        std::thread::sleep(std::time::Duration::from_millis(5));
        let t_before_update = p.get_timestamp();
        registry.set("dynamic_metric", 2.0);
        assert!(p.get_timestamp() >= t_before_update);
        assert_eq!(p.get_value(), 2.0);
    }

    #[test]
    fn test_omniscient_registry_strict_coin_isolation() {
        let registry = OmniscientRegistry::new();
        // Moneda 0 escribe su spread específico
        registry.set_for_coin(0, "local_spread", 0.00012);

        // Moneda 0 debe leerlo
        assert_eq!(
            registry.get_for_coin_strict(0, "local_spread"),
            Some(0.00012)
        );
        assert_eq!(
            registry.get_for_coin_strict_or(0, "local_spread", 0.0),
            0.00012
        );

        // Moneda 1 NUNCA debe ver el valor de Moneda 0 (Aislamiento absoluto)
        assert_eq!(registry.get_for_coin_strict(1, "local_spread"), None);
        assert_eq!(
            registry.get_for_coin_strict_or(1, "local_spread", 0.0005),
            0.0005
        );
        // Incluso en get_for_coin_or tradicional, si no hay parámetro global "local_spread", Moneda 1 recibe default
        assert_eq!(registry.get_for_coin_or(1, "local_spread", 0.0005), 0.0005);
    }

    #[test]
    fn test_d148_hot_cache_lectura_tras_escritura() {
        let registry = OmniscientRegistry::new();
        // Ausencia confirmada -> la inserción posterior debe ser visible.
        assert_eq!(registry.get_value_fast("d148_clave"), None);
        assert!(registry.get("d148_clave", "t").is_none());
        registry.set("d148_clave", 42.5);
        assert_eq!(registry.get_value_fast("d148_clave"), Some(42.5));
        assert_eq!(registry.get_value_or("d148_clave", -1.0), 42.5);
        // Escritura sobre entrada positiva ya cacheada: el Arc es el mismo,
        // el valor atómico cambia y la lectura lo ve.
        registry.set("d148_clave", 43.5);
        assert_eq!(registry.get_value_fast("d148_clave"), Some(43.5));
        // register_or_update con clave nueva y existente.
        registry.register_or_update("d148_otra", ParameterKind::Adaptive, 1.5, "test");
        assert_eq!(registry.get_value_fast("d148_otra"), Some(1.5));
        registry.register_or_update("d148_otra", ParameterKind::Adaptive, 2.5, "test");
        assert_eq!(registry.get_value_fast("d148_otra"), Some(2.5));
        // Los wrappers scoped/coin pasan por la misma caché.
        assert_eq!(registry.get_for_coin_or(0, "d148_scoped", -1.0), -1.0);
        registry.set_for_coin(0, "d148_scoped", 9.75);
        assert_eq!(registry.get_for_coin_or(0, "d148_scoped", -1.0), 9.75);
        assert_eq!(registry.get_for_coin_or(1, "d148_scoped", -1.0), -1.0);
    }

    #[test]
    fn test_d148_hot_cache_ausencia_invalidada_por_register() {
        let registry = OmniscientRegistry::new();
        assert_eq!(registry.get_value_fast("d148_reg"), None);
        let p = Parameter::new("d148_reg", ParameterKind::Adaptive, 3.25, "test");
        assert!(registry.register(p).is_ok());
        assert_eq!(registry.get_value_fast("d148_reg"), Some(3.25));
        // Un register duplicado sigue fallando y no corrompe la caché.
        let p2 = Parameter::new("d148_reg", ParameterKind::Adaptive, 9.0, "test");
        assert!(registry.register(p2).is_err());
        assert_eq!(registry.get_value_fast("d148_reg"), Some(3.25));
    }

    // REG1: el camino handle debe dejar el registro identico al camino set.
    #[test]
    fn test_reg1_set_cached_equivale_a_set() {
        let r_set = OmniscientRegistry::new();
        let r_hdl = OmniscientRegistry::new();
        r_set.update_event_time(1_700_000_000_000);
        r_hdl.update_event_time(1_700_000_000_000);

        let mut slot_a = None;
        let mut slot_beta = None;
        let mut slot_gamma = None;

        for i in 0..40usize {
            let v = i as f64 * 0.5 - 3.0;
            match i % 4 {
                0 => {
                    r_set.set("k_alpha", v);
                    r_hdl.set_cached("k_alpha", &mut slot_a, v);
                }
                1 => {
                    r_set.set_for_coin(2, "k_beta", v);
                    r_hdl.set_for_coin_cached(2, "k_beta", &mut slot_beta, v);
                }
                2 => {
                    r_set.set_scoped("BTCUSDT", "k_gamma", v);
                    r_hdl.set_scoped_cached("BTCUSDT", "k_gamma", &mut slot_gamma, v);
                }
                _ => {
                    r_set.set("k_alpha", v + 1.0);
                    r_hdl.set_cached("k_alpha", &mut slot_a, v + 1.0);
                }
            }
        }

        let mut a = r_set.take_snapshot().parameters;
        let mut b = r_hdl.take_snapshot().parameters;
        a.sort_by(|x, y| x.name.cmp(&y.name));
        b.sort_by(|x, y| x.name.cmp(&y.name));
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.name, y.name);
            assert_eq!(x.kind, y.kind);
            assert_eq!(x.value_bits, y.value_bits);
            assert_eq!(x.owner, y.owner);
            assert_eq!(x.timestamp, y.timestamp);
        }
        assert!(slot_a.is_some());
        assert!(slot_beta.is_some());
        assert!(slot_gamma.is_some());
        // Lecturas por nombre tras escribir por handle en los tres ambitos.
        assert_eq!(r_hdl.get_value_fast("k_alpha"), Some(17.5));
        assert_eq!(r_set.get_value_fast("k_alpha"), Some(17.5));
        assert_eq!(r_hdl.get_for_coin_strict(2, "k_beta"), Some(15.5));
        assert_eq!(r_set.get_for_coin_strict(2, "k_beta"), Some(15.5));
        assert_eq!(
            r_hdl.get_for_coin_or(2, "k_beta", -999.0),
            r_set.get_for_coin_or(2, "k_beta", -999.0)
        );
        assert_eq!(r_hdl.get_scoped_strict("BTCUSDT", "k_gamma"), Some(16.0));
        assert_eq!(r_set.get_scoped_strict("BTCUSDT", "k_gamma"), Some(16.0));
        assert_eq!(
            r_hdl.get_scoped_value_or("BTCUSDT", "k_gamma", -999.0),
            r_set.get_scoped_value_or("BTCUSDT", "k_gamma", -999.0)
        );
        assert_eq!(
            r_hdl.get_scoped_val_or(Some("BTCUSDT"), Some(2), "k_gamma", -999.0),
            r_set.get_scoped_val_or(Some("BTCUSDT"), Some(2), "k_gamma", -999.0)
        );
    }

    // REG1: un alta de clave nueva sube la generacion e invalida los handles.
    #[test]
    fn test_reg1_invalidation_por_generacion() {
        let r = OmniscientRegistry::new();
        r.update_event_time(42);
        r.set("k1", 1.0);
        let g0 = r.generation();

        let mut slot = None;
        r.set_cached("k1", &mut slot, 2.0);
        assert_eq!(r.get_value_fast("k1"), Some(2.0));

        // Alta de otra clave: la generacion sube y el handle viejo se rechaza.
        r.set("k2", 5.0);
        assert!(r.generation() > g0);
        let viejo = slot.clone().unwrap();
        assert!(!r.write_handle(&viejo, 9.0));
        assert_eq!(r.get_value_fast("k1"), Some(2.0));

        // set_cached re-resuelve y escribe; la siguiente escritura ya es directa.
        r.set_cached("k1", &mut slot, 9.0);
        assert_eq!(r.get_value_fast("k1"), Some(9.0));
        r.set_cached("k1", &mut slot, 10.0);
        assert_eq!(r.get_value_fast("k1"), Some(10.0));
        assert!(r.write_handle(slot.as_ref().unwrap(), 11.0));
        assert_eq!(r.get_value_fast("k1"), Some(11.0));
    }

    // REG1 r2 (cambio BLOQUEANTE 3): carrera real de primera insercion con
    // hilos y Barrier; el Arc de cada clave nunca se sustituye y la escritura
    // final por handle es visible en get_value_fast / get_for_coin_strict /
    // get_scoped_strict y take_snapshot.
    #[test]
    fn test_reg1_concurrent_first_insert_sin_arc_huerfano() {
        let r = std::sync::Arc::new(OmniscientRegistry::new());
        r.update_event_time(1_700_000_000_000);
        let n_hilos = 6usize;
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(n_hilos));
        let mut handles = Vec::new();
        for t in 0..n_hilos {
            let r = r.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                let mut sg = None;
                let mut sc = None;
                let mut ss = None;
                barrier.wait();
                for i in 0..50usize {
                    let v = i as f64 + t as f64;
                    match (t + i) % 3 {
                        0 => {
                            r.set("race_k", v);
                            r.set_for_coin(7, "race_kc", v);
                            r.set_scoped("RACEUSDT", "race_ks", v);
                        }
                        1 => {
                            r.set_cached("race_k", &mut sg, v);
                            r.set_for_coin_cached(7, "race_kc", &mut sc, v);
                            r.set_scoped_cached("RACEUSDT", "race_ks", &mut ss, v);
                        }
                        _ => {
                            r.register_or_update_with_ts(
                                "race_k",
                                ParameterKind::Adaptive,
                                v,
                                "race",
                                1,
                            );
                            r.set_for_coin(7, "race_kc", v);
                            r.set_scoped("RACEUSDT", "race_ks", v);
                        }
                    }
                }
                (sg, sc, ss)
            }));
        }
        let mut thread_slots = Vec::with_capacity(n_hilos);
        for h in handles {
            thread_slots.push(h.join().unwrap());
        }

        let canon_g = r.get("race_k", "test").expect("race_k presente");
        let canon_c = r.get("c7:race_kc", "test").expect("c7:race_kc presente");
        let canon_s = r
            .get("RACEUSDT_race_ks", "test")
            .expect("RACEUSDT_race_ks presente");
        for (idx, (mut sg, mut sc, mut ss)) in thread_slots.into_iter().enumerate() {
            let hg = sg.as_ref().expect("sg resuelto en hilo");
            let hc = sc.as_ref().expect("sc resuelto en hilo");
            let hs = ss.as_ref().expect("ss resuelto en hilo");
            assert!(
                std::sync::Arc::ptr_eq(&hg.param, &canon_g),
                "Arc huerfano en hilo {idx} para race_k"
            );
            assert!(
                std::sync::Arc::ptr_eq(&hc.param, &canon_c),
                "Arc huerfano en hilo {idx} para c7:race_kc"
            );
            assert!(
                std::sync::Arc::ptr_eq(&hs.param, &canon_s),
                "Arc huerfano en hilo {idx} para RACEUSDT_race_ks"
            );
            let mark = 1000.0 + idx as f64;
            r.set_cached("race_k", &mut sg, mark);
            assert_eq!(r.get_value_fast("race_k"), Some(mark));
            r.set_for_coin_cached(7, "race_kc", &mut sc, mark + 0.25);
            assert_eq!(r.get_for_coin_strict(7, "race_kc"), Some(mark + 0.25));
            r.set_scoped_cached("RACEUSDT", "race_ks", &mut ss, mark + 0.5);
            assert_eq!(r.get_scoped_strict("RACEUSDT", "race_ks"), Some(mark + 0.5));
        }

        // El handle resuelto escribe en el mismo Parameter visible por get_*.
        let h = r.resolve_handle("race_k").unwrap();
        assert!(r.write_handle(&h, 200.0));
        assert_eq!(r.get_value_fast("race_k"), Some(200.0));
        let snap = r.take_snapshot();
        assert!(snap.parameters.iter().any(|p| p.name == "race_k"));
    }

    // REG2 (punto 5): secuencia mezclada de escrituras, altas nuevas, valores
    // no finitos y cambio de simbolo; cada lectura cacheada devuelve to_bits
    // identico a la lectura por nombre en los cuatro metodos cacheados.
    #[test]
    fn test_reg2_lecturas_cacheadas_to_bits_identico() {
        let r = OmniscientRegistry::new();
        r.update_event_time(1_700_000_000_000);

        // Slots: global, moneda, simbolo por clave de prueba.
        let mut g_k = ReadLevel::Empty;
        let mut c_k = ReadLevel::Empty;
        let mut s_k = ReadLevel::Empty;
        let mut c_otro = ReadLevel::Empty;
        let mut g_nan = ReadLevel::Empty;
        let c_nan = ReadLevel::Empty;
        let mut s_ausente = ReadLevel::Empty;

        // 1) Ausente total: cached == por nombre (ambos None/default).
        assert_eq!(
            r.read_level("k_reg2", &mut g_k).map(f64::to_bits),
            r.get_value_fast("k_reg2").map(f64::to_bits)
        );
        assert_eq!(
            r.get_for_coin_or_cached(3, "k_reg2", -1.0, &mut c_k, &mut g_k),
            r.get_for_coin_or(3, "k_reg2", -1.0)
        );
        assert_eq!(
            r.get_scoped_value_or_cached("AAA", "k_reg2", -2.0, &mut s_k, &mut g_k),
            r.get_scoped_value_or("AAA", "k_reg2", -2.0)
        );

        // 2) Escrituras mezcladas: global, moneda, simbolo y no finitos.
        r.set("k_reg2", 1.5);
        r.set_for_coin(3, "k_reg2", 2.5);
        r.set_scoped("AAA", "k_reg2", 3.5);
        r.set("k_nan", f64::NAN);
        r.set_for_coin(3, "k_nan", f64::INFINITY);
        for i in 0..30usize {
            let v = (i as f64) * 0.25 - 2.0;
            match i % 3 {
                0 => {
                    r.set("k_reg2", v);
                    r.set_for_coin(3, "k_reg2", v + 0.5);
                }
                1 => {
                    r.set_scoped("AAA", "k_reg2", v + 1.0);
                    r.set("k_reg2", f64::NAN);
                }
                _ => {
                    r.set("k_reg2", v + 2.0);
                    r.set_for_coin(4, "k_otra", v);
                }
            }
        }
        // Estado final: global k_reg2 = NaN (cae a moneda? no: orden es
        // moneda->global; moneda finita gana), moneda = 9.25? verificar por nombre.
        for _ in 0..5 {
            assert_eq!(
                r.get_for_coin_or_cached(3, "k_reg2", -9.0, &mut c_k, &mut g_k)
                    .to_bits(),
                r.get_for_coin_or(3, "k_reg2", -9.0).to_bits(),
                "for_coin_or debe ser identico"
            );
            assert_eq!(
                r.get_for_coin_strict_or_cached(3, "k_reg2", -9.0, &mut c_k)
                    .to_bits(),
                r.get_for_coin_strict_or(3, "k_reg2", -9.0).to_bits(),
                "for_coin_strict_or debe ser identico"
            );
            assert_eq!(
                r.get_scoped_value_or_cached("AAA", "k_reg2", -9.0, &mut s_k, &mut g_k)
                    .to_bits(),
                r.get_scoped_value_or("AAA", "k_reg2", -9.0).to_bits(),
                "scoped_value_or debe ser identico"
            );
            assert_eq!(
                r.get_value_or_cached("k_nan", -7.0, &mut g_nan),
                r.get_value_or("k_nan", -7.0),
                "value_or con NaN debe dar default"
            );
        }

        // 3) Alta nueva de la clave ausente cacheada: la generacion sube y la
        //    revalidacion encuentra la clave (mismo resultado que por nombre).
        r.set_for_coin(9, "k_tardia", 42.0);
        assert_eq!(
            r.get_for_coin_or_cached(9, "k_tardia", -1.0, &mut c_otro, &mut g_k)
                .to_bits(),
            r.get_for_coin_or(9, "k_tardia", -1.0).to_bits()
        );
        assert_eq!(
            r.get_for_coin_or_cached(9, "k_tardia", -1.0, &mut c_otro, &mut g_k)
                .to_bits(),
            42.0f64.to_bits()
        );

        // 4) Cambio de simbolo: "BBB" nunca escribio "BBB_k_reg2"; la cadena
        //    scoped debe caer a global igual que por nombre.
        assert_eq!(
            r.get_scoped_value_or_cached("BBB", "k_reg2", -9.0, &mut s_ausente, &mut g_k)
                .to_bits(),
            r.get_scoped_value_or("BBB", "k_reg2", -9.0).to_bits()
        );
        r.set_scoped("BBB", "k_reg2", 8.0);
        assert_eq!(
            r.get_scoped_value_or_cached("BBB", "k_reg2", -9.0, &mut s_ausente, &mut g_k)
                .to_bits(),
            r.get_scoped_value_or("BBB", "k_reg2", -9.0).to_bits()
        );
        assert_eq!(
            r.get_scoped_value_or_cached("BBB", "k_reg2", -9.0, &mut s_ausente, &mut g_k),
            8.0
        );

        // 5) ReadLevel::Present lee el valor fresco tras cada set (no el cacheado).
        r.set_for_coin(3, "k_reg2", 123.0);
        assert_eq!(
            r.get_for_coin_strict_or_cached(3, "k_reg2", -9.0, &mut c_k),
            123.0
        );
        let _ = c_nan;
    }

    /// Volver a confirmar una ausencia no copia la caché; el alta posterior de esa
    /// misma clave sí se ve, también por el camino que lee sin clonar.
    #[test]
    fn una_ausencia_caducada_se_renueva_sin_copiar_la_cache() {
        let r = OmniscientRegistry::new();
        assert_eq!(r.get_value_raw("falta"), None);
        for i in 0..50 {
            r.set(&format!("alta_{i}"), 1.0);
            let antes = r.hot.load_full();
            assert!(matches!(r.hot_lookup("falta"), HotLookup::Unknown));
            assert_eq!(r.get_value_raw("falta"), None);
            assert!(r.get("falta", "prueba").is_none());
            assert!(Arc::ptr_eq(&antes, &r.hot.load_full()), "alta {i}");
            assert!(matches!(r.hot_lookup("falta"), HotLookup::Absent));
        }
        r.set("falta", 7.0);
        assert_eq!(r.get_value_raw("falta"), Some(7.0));
    }

    /// TENSORG1 (P1.1): copia literal del `get_value_fast` anterior a la
    /// delegacion en `get_value_raw`.
    fn get_value_fast_antiguo(reg: &OmniscientRegistry, name: &str) -> Option<f64> {
        match reg.hot_lookup(name) {
            HotLookup::Param(p) => return Some(p.get_value()),
            HotLookup::Absent => return None,
            HotLookup::Unknown => {}
        }
        let gen = reg.insert_gen.load(Ordering::Relaxed);
        let found = reg.map.get(name).map(|entry| entry.value().clone());
        reg.hot_store(name, found.clone(), gen);
        found.map(|p| p.get_value())
    }

    fn assert_opt_bits_iguales(a: Option<f64>, b: Option<f64>, ctx: &str) {
        match (a, b) {
            (None, None) => {}
            (Some(x), Some(y)) => assert_eq!(x.to_bits(), y.to_bits(), "{ctx}: {x:e} vs {y:e}"),
            _ => panic!("{ctx}: Option discrepa"),
        }
    }

    #[test]
    fn tensorg1_get_value_fast_bit_a_bit() {
        let r_viejo = OmniscientRegistry::new();
        let r_nuevo = OmniscientRegistry::new();
        // LCG fijo (PCG/LCG numerico estatico): estado -> bits -> f64.
        let mut state: u64 = 0x853c49e6748fea9b;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        let especiales = [
            f64::NAN,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            1.5,
            -2.25,
        ];
        let mut fallos_hot_nuevo = 0usize;
        let mut fallos_presentes_nuevo = 0usize;
        let mut hits_hot_nuevo = 0usize;
        let mut ausentes_hot_nuevo = 0usize;
        // >= 2000 estados en registros gemelos independientes para ejercitar
        // hot hit, hot miss (register sin calentar hot y ausente nuevo/viejo)
        // y hot_store tambien en la funcion nueva.
        for i in 0..2200u64 {
            let v = if i % 5 == 0 {
                especiales[(next() as usize) % especiales.len()]
            } else {
                f64::from_bits(next())
            };
            match i % 5 {
                0 => {
                    let k = format!("k{i}");
                    r_viejo.set(&k, v);
                    r_nuevo.set(&k, v);
                }
                1 => {
                    let k = format!("k{i}");
                    r_viejo.set_scoped("AAA", &k, v);
                    r_nuevo.set_scoped("AAA", &k, v);
                }
                2 => {
                    let k = format!("k{i}");
                    let cid = (i % 7) as usize;
                    r_viejo.set_for_coin(cid, &k, v);
                    r_nuevo.set_for_coin(cid, &k, v);
                }
                3 => {
                    let k = format!("reg{i}");
                    assert!(r_viejo
                        .register(Parameter::new_with_ts(
                            &k,
                            ParameterKind::Adaptive,
                            v,
                            "t",
                            0
                        ))
                        .is_ok());
                    assert!(r_nuevo
                        .register(Parameter::new_with_ts(
                            &k,
                            ParameterKind::Adaptive,
                            v,
                            "t",
                            0
                        ))
                        .is_ok());
                }
                _ => {
                    let k = format!("k{}", i - 4);
                    r_viejo.set(&k, v);
                    r_nuevo.set(&k, v);
                }
            }
            let claves = [
                format!("k{i}"),
                format!("AAA_k{i}"),
                format!("c{}:k{i}", i % 7),
                format!("reg{i}"),
                format!("ausente{i}"),
                format!("ausente{}", i.saturating_sub(1)),
            ];
            for clave in &claves {
                let era_desconocida = match r_nuevo.hot_lookup(clave) {
                    HotLookup::Unknown => {
                        fallos_hot_nuevo += 1;
                        true
                    }
                    HotLookup::Param(_) => {
                        hits_hot_nuevo += 1;
                        false
                    }
                    HotLookup::Absent => {
                        ausentes_hot_nuevo += 1;
                        false
                    }
                };
                let viejo_1 = get_value_fast_antiguo(&r_viejo, clave);
                let nuevo_1 = r_nuevo.get_value_fast(clave);
                assert_opt_bits_iguales(viejo_1, nuevo_1, &format!("iter {i} frio {clave}"));
                if era_desconocida
                    && nuevo_1.is_some()
                    && matches!(r_nuevo.hot_lookup(clave), HotLookup::Param(_))
                {
                    fallos_presentes_nuevo += 1;
                }
                let viejo_2 = get_value_fast_antiguo(&r_viejo, clave);
                let nuevo_2 = r_nuevo.get_value_fast(clave);
                assert_opt_bits_iguales(viejo_2, nuevo_2, &format!("iter {i} caliente {clave}"));
            }
        }
        assert!(
            fallos_hot_nuevo > 0 && fallos_presentes_nuevo > 0,
            "debe ejercitar Hit::Miss con clave en mapa en get_value_raw"
        );
        assert!(
            hits_hot_nuevo > 0,
            "debe ejercitar Hit::Val en get_value_raw"
        );
        assert!(
            ausentes_hot_nuevo > 0,
            "debe ejercitar Hit::Absent en get_value_raw"
        );
    }

    /// TENSOR-P2a: copia literal de `get_for_coin_or_cached` anterior a P2a.2.
    fn get_for_coin_or_cached_antiguo_p2a(
        reg: &OmniscientRegistry,
        coin_id: usize,
        name: &str,
        default: f64,
        coin_slot: &mut ReadLevel,
        global_slot: &mut ReadLevel,
    ) -> f64 {
        let coin_v = format_coin_key(coin_id, name, |key| reg.read_level(key, &mut *coin_slot));
        if let Some(v) = coin_v {
            if v.is_finite() {
                return v;
            }
        }
        if let Some(v) = reg.read_level(name, &mut *global_slot) {
            if v.is_finite() {
                return v;
            }
        }
        default
    }

    /// TENSOR-P2a: copia literal de `get_for_coin_strict_or_cached` anterior a P2a.2.
    fn get_for_coin_strict_or_cached_antiguo_p2a(
        reg: &OmniscientRegistry,
        coin_id: usize,
        name: &str,
        default: f64,
        coin_slot: &mut ReadLevel,
    ) -> f64 {
        let v = format_coin_key(coin_id, name, |key| reg.read_level(key, &mut *coin_slot));
        match v {
            Some(x) if x.is_finite() => x,
            _ => default,
        }
    }

    /// TENSOR-P2a: copia literal de `get_scoped_value_or_cached` anterior a P2a.2.
    fn get_scoped_value_or_cached_antiguo_p2a(
        reg: &OmniscientRegistry,
        symbol: &str,
        name: &str,
        default: f64,
        sym_slot: &mut ReadLevel,
        global_slot: &mut ReadLevel,
    ) -> f64 {
        let sym_v = format_scoped_key(symbol, "_", name, |key| reg.read_level(key, &mut *sym_slot));
        if let Some(v) = sym_v {
            if v.is_finite() {
                return v;
            }
        }
        if let Some(v) = reg.read_level(name, &mut *global_slot) {
            if v.is_finite() {
                return v;
            }
        }
        default
    }

    fn assert_read_level_eq(a: &ReadLevel, b: &ReadLevel, ctx: &str) {
        match (a, b) {
            (ReadLevel::Empty, ReadLevel::Empty) => {}
            (ReadLevel::Absent(ga), ReadLevel::Absent(gb)) => {
                assert_eq!(ga, gb, "{ctx}: Absent gen {ga} vs {gb}");
            }
            (ReadLevel::Present(ha), ReadLevel::Present(hb)) => {
                assert_eq!(
                    ha.generation, hb.generation,
                    "{ctx}: Present gen {} vs {}",
                    ha.generation, hb.generation
                );
                assert_eq!(
                    ha.param.name, hb.param.name,
                    "{ctx}: Present name {} vs {}",
                    ha.param.name, hb.param.name
                );
                assert_eq!(
                    ha.param.get_value().to_bits(),
                    hb.param.get_value().to_bits(),
                    "{ctx}: Present value bits"
                );
            }
            _ => panic!("{ctx}: variante ReadLevel discrepa"),
        }
    }

    fn clasificar_lectura_p2a(
        slot: &ReadLevel,
        gen_actual: u64,
        present: &mut usize,
        absent: &mut usize,
        fallos: &mut usize,
    ) {
        match slot {
            ReadLevel::Present(_) => *present += 1,
            ReadLevel::Absent(g) if *g == gen_actual => *absent += 1,
            _ => *fallos += 1,
        }
    }

    #[test]
    fn tensorp2a_lecturas_cached_bit_a_bit() {
        const N_COINS: usize = 3;
        const KEYS: [&str; 16] = [
            "k0",
            "k1",
            "k2",
            "k3",
            "k4",
            "k5",
            "k6",
            "k7",
            "k8",
            "k9",
            "k10",
            "k11",
            "k12",
            "k13",
            "k14",
            "clave_larga_para_superar_el_buffer_de_noventa_y_seis_bytes_en_format_scoped_key_y_coin_key_0123456789",
        ];
        const SYMS: [&str; 3] = ["BTCUSDT", "ETHUSDT", ""];
        const DEFAULTS: [f64; 5] = [0.0, -0.0, f64::NAN, f64::INFINITY, -7.25];
        const ESPECIALES: [f64; 7] = [
            f64::NAN,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            1.5,
            -2.25,
        ];

        let r_viejo = OmniscientRegistry::new();
        let r_nuevo = OmniscientRegistry::new();
        r_viejo.update_event_time(1_700_000_000_000);
        r_nuevo.update_event_time(1_700_000_000_000);

        let mut c_slots_v = vec![vec![ReadLevel::Empty; KEYS.len()]; N_COINS];
        let mut c_slots_n = vec![vec![ReadLevel::Empty; KEYS.len()]; N_COINS];
        let mut s_slots_v = vec![vec![ReadLevel::Empty; KEYS.len()]; SYMS.len()];
        let mut s_slots_n = vec![vec![ReadLevel::Empty; KEYS.len()]; SYMS.len()];
        let mut g_slots_v = vec![ReadLevel::Empty; KEYS.len()];
        let mut g_slots_n = vec![ReadLevel::Empty; KEYS.len()];

        let mut state: u64 = 0x5851f42d4c957f2d;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };

        let mut present_hits = 0usize;
        let mut absent_hits = 0usize;
        let mut fallos = 0usize;
        let mut ops = 0usize;
        let mut gen_anterior = r_nuevo.generation();
        let mut subidas_gen = 0usize;

        for step in 0..3600u64 {
            match step {
                800 => {
                    r_viejo.set(KEYS[10], -0.0);
                    r_nuevo.set(KEYS[10], -0.0);
                    ops += 1;
                }
                1400 => {
                    r_viejo.set_for_coin(1, KEYS[11], 77.5);
                    r_nuevo.set_for_coin(1, KEYS[11], 77.5);
                    ops += 1;
                }
                2000 => {
                    r_viejo.set_scoped(SYMS[0], KEYS[12], f64::NAN);
                    r_nuevo.set_scoped(SYMS[0], KEYS[12], f64::NAN);
                    ops += 1;
                }
                2600 => {
                    r_viejo.set_scoped(SYMS[0], KEYS[12], 88.25);
                    r_nuevo.set_scoped(SYMS[0], KEYS[12], 88.25);
                    ops += 1;
                }
                2900 => {
                    r_viejo.set_for_coin(0, KEYS[15], -0.0);
                    r_nuevo.set_for_coin(0, KEYS[15], -0.0);
                    ops += 1;
                }
                _ => {}
            }

            let op = next() % 10;
            let val = if next() % 4 == 0 {
                ESPECIALES[(next() as usize) % ESPECIALES.len()]
            } else {
                let unit = (next() as f64) / ((1u64 << 53) as f64);
                unit * 200.0 - 100.0
            };

            match op {
                0 => {
                    let k = KEYS[(next() as usize) % 10];
                    r_viejo.set(k, val);
                    r_nuevo.set(k, val);
                }
                1 => {
                    let cid = (next() as usize) % N_COINS;
                    let k = KEYS[(next() as usize) % 10];
                    r_viejo.set_for_coin(cid, k, val);
                    r_nuevo.set_for_coin(cid, k, val);
                }
                2 => {
                    let sym = SYMS[(next() as usize) % SYMS.len()];
                    let k = KEYS[(next() as usize) % 10];
                    r_viejo.set_scoped(sym, k, val);
                    r_nuevo.set_scoped(sym, k, val);
                }
                3 => {
                    let reg_name = format!("reg_p2a_{step}");
                    assert!(r_viejo
                        .register(Parameter::new_with_ts(
                            &reg_name,
                            ParameterKind::Adaptive,
                            val,
                            "p2a",
                            step as i64,
                        ))
                        .is_ok());
                    assert!(r_nuevo
                        .register(Parameter::new_with_ts(
                            &reg_name,
                            ParameterKind::Adaptive,
                            val,
                            "p2a",
                            step as i64,
                        ))
                        .is_ok());
                }
                4..=5 => {
                    let cid = (next() as usize) % N_COINS;
                    let k_idx = (next() as usize) % KEYS.len();
                    let k = KEYS[k_idx];
                    let default = DEFAULTS[(next() as usize) % DEFAULTS.len()];
                    clasificar_lectura_p2a(
                        &c_slots_n[cid][k_idx],
                        r_nuevo.generation(),
                        &mut present_hits,
                        &mut absent_hits,
                        &mut fallos,
                    );
                    let viejo = get_for_coin_or_cached_antiguo_p2a(
                        &r_viejo,
                        cid,
                        k,
                        default,
                        &mut c_slots_v[cid][k_idx],
                        &mut g_slots_v[k_idx],
                    );
                    let nuevo = r_nuevo.get_for_coin_or_cached(
                        cid,
                        k,
                        default,
                        &mut c_slots_n[cid][k_idx],
                        &mut g_slots_n[k_idx],
                    );
                    assert_eq!(
                        viejo.to_bits(),
                        nuevo.to_bits(),
                        "step {step} coin_or {cid} {k}"
                    );
                    assert_eq!(
                        nuevo.to_bits(),
                        r_nuevo.get_for_coin_or(cid, k, default).to_bits(),
                        "step {step} coin_or parity {cid} {k}"
                    );
                    assert_read_level_eq(
                        &c_slots_v[cid][k_idx],
                        &c_slots_n[cid][k_idx],
                        &format!("step {step} coin_slot {cid} {k}"),
                    );
                    assert_read_level_eq(
                        &g_slots_v[k_idx],
                        &g_slots_n[k_idx],
                        &format!("step {step} global_slot {k}"),
                    );
                }
                6..=7 => {
                    let cid = (next() as usize) % N_COINS;
                    let k_idx = (next() as usize) % KEYS.len();
                    let k = KEYS[k_idx];
                    let default = DEFAULTS[(next() as usize) % DEFAULTS.len()];
                    clasificar_lectura_p2a(
                        &c_slots_n[cid][k_idx],
                        r_nuevo.generation(),
                        &mut present_hits,
                        &mut absent_hits,
                        &mut fallos,
                    );
                    let viejo = get_for_coin_strict_or_cached_antiguo_p2a(
                        &r_viejo,
                        cid,
                        k,
                        default,
                        &mut c_slots_v[cid][k_idx],
                    );
                    let nuevo = r_nuevo.get_for_coin_strict_or_cached(
                        cid,
                        k,
                        default,
                        &mut c_slots_n[cid][k_idx],
                    );
                    assert_eq!(
                        viejo.to_bits(),
                        nuevo.to_bits(),
                        "step {step} coin_strict_or {cid} {k}"
                    );
                    assert_eq!(
                        nuevo.to_bits(),
                        r_nuevo.get_for_coin_strict_or(cid, k, default).to_bits(),
                        "step {step} coin_strict_or parity {cid} {k}"
                    );
                    assert_read_level_eq(
                        &c_slots_v[cid][k_idx],
                        &c_slots_n[cid][k_idx],
                        &format!("step {step} strict coin_slot {cid} {k}"),
                    );
                }
                _ => {
                    let sym_idx = (next() as usize) % SYMS.len();
                    let k_idx = (next() as usize) % KEYS.len();
                    let sym = SYMS[sym_idx];
                    let k = KEYS[k_idx];
                    let default = DEFAULTS[(next() as usize) % DEFAULTS.len()];
                    clasificar_lectura_p2a(
                        &s_slots_n[sym_idx][k_idx],
                        r_nuevo.generation(),
                        &mut present_hits,
                        &mut absent_hits,
                        &mut fallos,
                    );
                    let viejo = get_scoped_value_or_cached_antiguo_p2a(
                        &r_viejo,
                        sym,
                        k,
                        default,
                        &mut s_slots_v[sym_idx][k_idx],
                        &mut g_slots_v[k_idx],
                    );
                    let nuevo = r_nuevo.get_scoped_value_or_cached(
                        sym,
                        k,
                        default,
                        &mut s_slots_n[sym_idx][k_idx],
                        &mut g_slots_n[k_idx],
                    );
                    assert_eq!(
                        viejo.to_bits(),
                        nuevo.to_bits(),
                        "step {step} scoped_or {sym} {k}"
                    );
                    assert_eq!(
                        nuevo.to_bits(),
                        r_nuevo.get_scoped_value_or(sym, k, default).to_bits(),
                        "step {step} scoped_or parity {sym} {k}"
                    );
                    assert_read_level_eq(
                        &s_slots_v[sym_idx][k_idx],
                        &s_slots_n[sym_idx][k_idx],
                        &format!("step {step} sym_slot {sym} {k}"),
                    );
                    assert_read_level_eq(
                        &g_slots_v[k_idx],
                        &g_slots_n[k_idx],
                        &format!("step {step} scoped global_slot {k}"),
                    );
                }
            }
            ops += 1;
            let gen_act = r_nuevo.generation();
            assert_eq!(
                r_viejo.generation(),
                gen_act,
                "generacion debe coincidir entre registros gemelos en step {step}"
            );
            if gen_act > gen_anterior {
                subidas_gen += 1;
                gen_anterior = gen_act;
            }
        }

        assert!(
            ops >= 3000,
            "se requieren >= 3000 operaciones, fueron {ops}"
        );
        assert!(subidas_gen > 0, "debe ejercitar subidas de generacion");
        assert!(present_hits > 0, "debe ejercitar lecturas Present");
        assert!(absent_hits > 0, "debe ejercitar lecturas Absent");
        assert!(fallos > 0, "debe ejercitar lecturas con fallo");
    }

    #[test]
    fn tensorp2a_hot_hasher_equivalencia_10k() {
        let mut std_map: HashMap<Box<str>, HotEntry> = HashMap::new();
        let mut fast_map: HashMap<Box<str>, HotEntry, HotBuildHasher> =
            HashMap::with_hasher(HotBuildHasher);

        let mut keys: Vec<String> = Vec::with_capacity(12_050);
        for extra in [
            "",
            "a",
            "\0",
            "\0\0",
            "a\0",
            "1234567",
            "12345678",
            "123456789",
            "0123456789abcdef",
            "0123456789abcdefg",
            "senal_alpha_beta_utf8_clave",
            "clave_larga_mas_de_noventa_y_seis_bytes_para_hasher_hot_sin_truncamiento_y_con_varios_bloques_de_ocho_bytes_0123456789",
        ] {
            keys.push(extra.to_string());
        }
        for i in 0..12_000usize {
            let k = match i % 3 {
                0 => format!("c{}:metric_{i}", i % 19),
                1 => format!("SYM{}_metric_{i}", i % 11),
                _ => format!("global_metric_{i}"),
            };
            keys.push(k);
        }

        let especiales = [f64::NAN, -0.0, f64::INFINITY, f64::NEG_INFINITY, 0.0, 3.25];
        for (idx, k) in keys.iter().enumerate() {
            let val = especiales[idx % especiales.len()];
            let p = if idx % 7 == 0 {
                None
            } else {
                Some(Arc::new(Parameter::new_with_ts(
                    k,
                    ParameterKind::Adaptive,
                    val,
                    "p2a_hash",
                    idx as i64,
                )))
            };
            let gen = (idx as u64) / 3;
            std_map.insert(
                k.as_str().into(),
                HotEntry {
                    param: p.clone(),
                    gen: gen.into(),
                },
            );
            fast_map.insert(
                k.as_str().into(),
                HotEntry {
                    param: p,
                    gen: gen.into(),
                },
            );
        }

        assert_eq!(std_map.len(), fast_map.len());
        assert!(fast_map.len() >= 10_000);

        for (idx, k) in keys.iter().enumerate().step_by(9) {
            let gen = 100_000 + idx as u64;
            let p = Some(Arc::new(Parameter::new_with_ts(
                k,
                ParameterKind::Fixed,
                -(idx as f64) - 0.5,
                "p2a_hash_upd",
                gen as i64,
            )));
            std_map.insert(
                k.as_str().into(),
                HotEntry {
                    param: p.clone(),
                    gen: gen.into(),
                },
            );
            fast_map.insert(
                k.as_str().into(),
                HotEntry {
                    param: p,
                    gen: gen.into(),
                },
            );
        }

        for k in &keys {
            let a = std_map.get(k.as_str());
            let b = fast_map.get(k.as_str());
            match (a, b) {
                (Some(ea), Some(eb)) => {
                    assert_eq!(
                        ea.gen.load(Ordering::Relaxed),
                        eb.gen.load(Ordering::Relaxed),
                        "gen discrepa para {k}"
                    );
                    match (&ea.param, &eb.param) {
                        (None, None) => {}
                        (Some(pa), Some(pb)) => {
                            assert_eq!(
                                pa.get_value().to_bits(),
                                pb.get_value().to_bits(),
                                "valor discrepa para {k}"
                            );
                        }
                        _ => panic!("Some vs None en HotEntry para {k}"),
                    }
                }
                _ => panic!("clave faltante para {k}"),
            }
        }

        for i in 0..2_000usize {
            let ausente = format!("no_existe_p2a_{i}");
            assert!(!std_map.contains_key(ausente.as_str()));
            assert!(!fast_map.contains_key(ausente.as_str()));
        }

        let bh1 = HotBuildHasher;
        let bh2 = HotBuildHasher;
        assert_eq!(bh1.hash_one(""), bh2.hash_one(""));

        assert_ne!(bh1.hash_one(""), bh1.hash_one("\0"));
        assert_ne!(bh1.hash_one("\0"), bh1.hash_one("\0\0"));
        assert_ne!(bh1.hash_one("a"), bh1.hash_one("a\0"));

        let reg = OmniscientRegistry::new();
        for i in 0..256usize {
            let k = format!("hot_reg_{i}");
            let v = if i % 4 == 0 { -0.0 } else { i as f64 * 0.125 };
            reg.set(&k, v);
            assert_eq!(reg.get_value_raw(&k).map(f64::to_bits), Some(v.to_bits()));
            assert_eq!(reg.get_value_fast(&k).map(f64::to_bits), Some(v.to_bits()));
        }
    }
}
