//! M2/CL-89 r2 — caché de `try_spec` por `coin_id`. La generación y los
//! specs se publican juntos en un solo `Arc` (sin la ventana
//! generación-nueva/specs-viejos del r1). Estas pruebas cubren:
//! invalidación por cambio de universo, invalidación por cambio de
//! registro, estrés de publicación/lectura concurrente y la equivalencia
//! del spec reutilizado en la apertura de orden (los mismos
//! `min_notional`, `step_size` y `min_qty` que daría un reescaneo).

use quantum_arena::{symbol_registry, symbols};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

// El registro y el universo son estado global del proceso: los tests de
// este binario se serializan entre sí (mismo patrón que
// identidad_simbolo_contract.rs) y cada uno fija su propio estado.
static M: Mutex<()> = Mutex::new(());

fn spec(symbol: &str, min_notional: f64) -> symbol_registry::SymbolSpec {
    symbol_registry::SymbolSpec {
        symbol: symbol.to_string(),
        step_size: 0.001,
        tick_size: 0.0001,
        min_qty: 0.01,
        min_notional,
        max_leverage: 20,
        maker_fee: 0.0002,
        taker_fee: 0.0005,
        is_shadow: false,
    }
}

#[test]
fn m2_cache_invalida_al_cambiar_el_universo() {
    let _g = M.lock().unwrap_or_else(|e| e.into_inner());
    symbol_registry::update_registry(vec![spec("M2ALPHAUSDT", 11.0), spec("M2BETAUSDT", 22.0)]);
    symbols::update_dynamic_universe(vec!["M2ALPHAUSDT".to_string()]);
    let primero = symbol_registry::try_spec(0).expect("slot 0 sin spec");
    assert_eq!(primero.symbol, "M2ALPHAUSDT");
    assert_eq!(primero.min_notional, 11.0);

    // Mismo registro, universo distinto (en minúsculas: el publicador lo
    // canoniza): la caché debe reconstruirse o seguiría sirviendo ALPHA.
    symbols::update_dynamic_universe(vec!["m2betausdt".to_string()]);
    let segundo = symbol_registry::try_spec(0).expect("slot 0 sin spec tras cambio de universo");
    assert_eq!(segundo.symbol, "M2BETAUSDT");
    assert_eq!(segundo.min_notional, 22.0);

    // Y al volver al primer universo vuelve el primer spec.
    symbols::update_dynamic_universe(vec!["M2ALPHAUSDT".to_string()]);
    let tercero = symbol_registry::try_spec(0).expect("slot 0 sin spec al volver");
    assert_eq!(tercero.symbol, "M2ALPHAUSDT");
    assert_eq!(tercero.min_notional, 11.0);
}

#[test]
fn m2_cache_invalida_al_cambiar_el_registro() {
    let _g = M.lock().unwrap_or_else(|e| e.into_inner());
    symbols::update_dynamic_universe(vec!["M2GAMUSDT".to_string()]);
    symbol_registry::update_registry(vec![spec("M2GAMUSDT", 33.0)]);
    assert_eq!(
        symbol_registry::try_spec(0)
            .expect("slot 0 sin spec")
            .min_notional,
        33.0
    );
    symbol_registry::update_registry(vec![spec("M2GAMUSDT", 44.0)]);
    assert_eq!(
        symbol_registry::try_spec(0)
            .expect("slot 0 sin spec")
            .min_notional,
        44.0,
        "un cambio de registro debe invalidar la caché"
    );
}

#[test]
fn m2_cache_carrera_publicacion_y_lectura() {
    let _g = M.lock().unwrap_or_else(|e| e.into_inner());
    symbols::update_dynamic_universe(vec!["M2RACEUSDT".to_string(), "M2OTROUSDT".to_string()]);
    symbol_registry::update_registry(vec![spec("M2RACEUSDT", 1.5), spec("M2OTROUSDT", 9.5)]);

    let stop = Arc::new(AtomicBool::new(false));
    let vistos = Arc::new(Mutex::new(Vec::<f64>::new()));

    // Publicador: alterna dos specs del mismo símbolo; cada
    // update_registry sube la generación. Sin sleeps: la carrera la marca
    // la frecuencia de publicación.
    let stop_pub = stop.clone();
    let publisher = thread::spawn(move || {
        let mut toggle = false;
        while !stop_pub.load(AtomicOrdering::Relaxed) {
            let mn = if toggle { 2.5 } else { 1.5 };
            toggle = !toggle;
            symbol_registry::update_registry(vec![spec("M2RACEUSDT", mn)]);
            thread::yield_now();
        }
    });

    let mut readers = Vec::new();
    for _ in 0..3 {
        let stop_r = stop.clone();
        let vistos_r = vistos.clone();
        readers.push(thread::spawn(move || {
            while !stop_r.load(AtomicOrdering::Relaxed) {
                if let Some(s) = symbol_registry::try_spec(0) {
                    vistos_r
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(s.min_notional);
                }
            }
        }));
    }

    // Estrés corto y acotado en el tiempo.
    thread::sleep(Duration::from_millis(300));
    stop.store(true, AtomicOrdering::Relaxed);
    publisher.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }

    {
        let lecturas = vistos.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!lecturas.is_empty(), "los lectores no vieron ningún spec");
        for mn in lecturas.iter() {
            assert!(
                *mn == 1.5 || *mn == 2.5,
                "spec fuera de los publicados durante el estrés: {mn}"
            );
        }
    }

    // Al estabilizarse la última publicación, la caché converge al spec
    // final y se mantiene: el fallo del r1 podía dejar sirviendo el spec
    // viejo de forma permanente tras observar la generación nueva.
    symbol_registry::update_registry(vec![spec("M2RACEUSDT", 7.5)]);
    for _ in 0..1000 {
        let s = symbol_registry::try_spec(0).expect("slot 0 sin spec");
        assert_eq!(s.symbol, "M2RACEUSDT");
        assert_eq!(s.min_notional, 7.5);
    }
}

#[test]
fn m2_apertura_reusa_el_mismo_spec_que_el_reescaneo() {
    let _g = M.lock().unwrap_or_else(|e| e.into_inner());
    symbols::update_dynamic_universe(vec!["M2OPENUSDT".to_string()]);
    symbol_registry::update_registry(vec![spec("M2OPENUSDT", 5.0)]);

    // La apertura de orden (lib.rs) lee try_spec una vez y usa el mismo
    // spec para min_notional (effective_min_notional) y para
    // cantidad_de_la_orden (step_size, min_qty). Mientras la generación
    // no cambie dentro de la apertura —el caso normal— el spec
    // reutilizado es idéntico al del segundo try_spec: mismas decisiones.
    let spec_evento = symbol_registry::try_spec(0).expect("slot 0 sin spec");
    let spec_reescaneo = symbol_registry::try_spec(0).expect("slot 0 sin spec");
    assert_eq!(spec_evento.symbol, spec_reescaneo.symbol);
    assert_eq!(spec_evento.min_notional, spec_reescaneo.min_notional);
    assert_eq!(spec_evento.step_size, spec_reescaneo.step_size);
    assert_eq!(spec_evento.min_qty, spec_reescaneo.min_qty);
    assert_eq!(spec_evento.min_notional, 5.0);
}
