//! CORR-B1 (N1 CODEX2 sobre DEMO-R `9397f4d74`, hallazgo B1): un fallo al persistir el latch
//! diario no se descarta. Fallo de persistencia = estado NO acreditado: se registra, se reintenta
//! y las aperturas quedan retenidas hasta acreditar; tras un reinicio, una instantanea anterior no
//! prueba que el dia siga habilitado.
//!
//! Fallos REALES del sistema de archivos en una carpeta temporal (sin inyeccion):
//! - escritura: el temporal `<ruta>.tmp` es una carpeta (la escritura falla);
//! - renombrado (Windows): el destino abierto sin compartir borrado (el renombrado falla).
//!
//! `GuardaDiariaHost` real con reloj inyectado. Sin red.

use quantum_arena::GlobalArena;
use quantum_engine::host_oms::{
    GuardaDiariaHost, CAUSA_PERSISTENCIA_NO_ACREDITADA, CAUSA_REINICIO_SIN_ACREDITAR,
};
use risk_engine::perdida_diaria::{Transicion, CODIGO_DAY_LOSS_LOCKED, MS_POR_DIA_UTC};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const GMDD_GEN5: f64 = 0.50;
static SERIE: Mutex<()> = Mutex::new(());
static RELOJ: AtomicU64 = AtomicU64::new(0);

fn reloj() -> u64 {
    RELOJ.load(Ordering::SeqCst)
}

fn carpeta(nombre: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "tg_corr_b1_{nombre}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&d).expect("carpeta");
    d
}

/// Guarda con el dia abierto y ACREDITADO en el corte (E0 = P0 = 100, frio, gen 5).
fn dia_abierto(cuenta: u64, ruta: &std::path::Path, corte: u64) -> GuardaDiariaHost {
    RELOJ.store(corte - 1_000, Ordering::SeqCst);
    let g = GuardaDiariaHost::recuperar(cuenta, ruta.to_path_buf(), reloj);
    g.publicar_evidencia(vec![(0.0, 0.0)]);
    let _ = g.observar(100.0, 100.0, GMDD_GEN5);
    RELOJ.store(corte + 1_000, Ordering::SeqCst);
    let (t, p) = g.observar(100.0, 100.0, GMDD_GEN5);
    assert!(matches!(t, Transicion::DiaAbierto(_)), "{t:?}");
    assert!(p.is_ok() && g.acreditado(), "dia abierto y escrito");
    g
}

fn arena_con(equity: f64) -> Arc<GlobalArena> {
    let a = GlobalArena::build_in_own_stack(100.0);
    a.capital_exchange.store(equity, Ordering::SeqCst);
    a
}

fn suelo(g: &GuardaDiariaHost) -> f64 {
    let e = g.estado().expect("dia");
    e.e0 - e.b_d
}

#[test]
fn corr_b1_1_fallo_de_escritura_con_el_limite_cruzado_rebote_y_reinicio_sigue_bloqueado() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("escritura");
    let ruta = dir.join("perdida_diaria_51.txt");
    let corte = 20_800 * MS_POR_DIA_UTC;
    let g = dia_abierto(51, &ruta, corte);
    // La escritura del temporal falla desde ahora (es una carpeta).
    std::fs::create_dir_all(ruta.with_extension("tmp")).expect("obstaculo");
    let piso = suelo(&g);
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    // Cruce del limite en el lazo del inmune: latch en memoria, escritura fallida y registrada.
    let (t, p) = g.observar(piso, 100.0, GMDD_GEN5);
    assert_eq!(t, Transicion::Bloqueado);
    let e = p.expect_err("la escritura falla");
    assert!(e.contains(CAUSA_PERSISTENCIA_NO_ACREDITADA), "{e}");
    assert!(
        !g.acreditado() && g.error_de_persistencia().is_some(),
        "no acreditado y registrado"
    );
    // Rebote: sigue enclavado; el reintento vuelve a fallar.
    let e2 = g
        .permite_apertura(&arena_con(1_000.0))
        .expect_err("enclavado");
    assert!(e2.contains(CODIGO_DAY_LOSS_LOCKED), "{e2}");
    assert!(
        g.persistir_pendiente().is_err(),
        "reintento con el disco aun roto"
    );
    // Reinicio el mismo dia (la instantanea en disco es la de antes del latch): sigue bloqueado.
    RELOJ.store(corte + 3 * 3_600_000, Ordering::SeqCst);
    let reinicio = GuardaDiariaHost::recuperar(51, ruta.clone(), reloj);
    assert_eq!(
        reinicio.estado().map(|e| e.bloqueado),
        Some(false),
        "precondicion: el disco tiene el dia sin latch"
    );
    let e3 = reinicio
        .permite_apertura(&arena_con(1_000.0))
        .expect_err("una instantanea anterior no habilita el dia");
    assert!(e3.contains(CAUSA_REINICIO_SIN_ACREDITAR), "{e3}");
    // El reintento acredita cuando el disco vuelve, y entonces el reinicio recupera el latch.
    std::fs::remove_dir_all(ruta.with_extension("tmp")).expect("quitar obstaculo");
    assert!(
        g.persistir_pendiente().is_ok() && g.acreditado(),
        "el reintento acredita"
    );
    let otro = GuardaDiariaHost::recuperar(51, ruta.clone(), reloj);
    assert_eq!(otro.estado().map(|e| e.bloqueado), Some(true));
    assert!(otro
        .permite_apertura(&arena_con(1_000.0))
        .expect_err("latch")
        .contains(CODIGO_DAY_LOSS_LOCKED));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn corr_b1_2_fallo_de_renombrado_con_el_limite_cruzado_rebote_y_reinicio_sigue_enclavado() {
    use std::os::windows::fs::OpenOptionsExt;
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("renombrado");
    let ruta = dir.join("perdida_diaria_52.txt");
    let corte = 20_801 * MS_POR_DIA_UTC;
    let g = dia_abierto(52, &ruta, corte);
    let piso = suelo(&g);
    // El destino abierto sin compartir lectura, escritura ni borrado: el renombrado falla.
    let candado = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&ruta)
        .expect("candado");
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    // Cruce en la frontera de una apertura (sin E/S) y reintento del lazo: falla el renombrado.
    let e = g.permite_apertura(&arena_con(piso)).expect_err("cruce");
    assert!(e.contains(CODIGO_DAY_LOSS_LOCKED), "{e}");
    let (_, p) = g.observar(1_000.0, 1_000.0, GMDD_GEN5);
    assert!(p
        .expect_err("renombrado fallido")
        .contains(CAUSA_PERSISTENCIA_NO_ACREDITADA));
    assert!(
        ruta.with_extension("tmp").exists(),
        "precondicion: el estado nuevo quedo en el temporal"
    );
    drop(candado);
    // Rebote y reinicio el mismo dia: el latch del temporal manda.
    RELOJ.store(corte + 3 * 3_600_000, Ordering::SeqCst);
    let reinicio = GuardaDiariaHost::recuperar(52, ruta.clone(), reloj);
    assert_eq!(
        reinicio.estado().map(|e| e.bloqueado),
        Some(true),
        "el latch no se pierde por un renombrado"
    );
    let e2 = reinicio
        .permite_apertura(&arena_con(1_000.0))
        .expect_err("enclavado");
    assert!(e2.contains(CODIGO_DAY_LOSS_LOCKED), "{e2}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corr_b1_3_un_dia_abierto_sin_escribir_retiene_las_aperturas_hasta_acreditar() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("apertura");
    let ruta = dir.join("perdida_diaria_53.txt");
    let corte = 20_802 * MS_POR_DIA_UTC;
    std::fs::create_dir_all(ruta.with_extension("tmp")).expect("obstaculo");
    RELOJ.store(corte - 1_000, Ordering::SeqCst);
    let g = GuardaDiariaHost::recuperar(53, ruta.clone(), reloj);
    g.publicar_evidencia(vec![(0.0, 0.0)]);
    let _ = g.observar(100.0, 100.0, GMDD_GEN5);
    RELOJ.store(corte + 1_000, Ordering::SeqCst);
    let (t, p) = g.observar(100.0, 100.0, GMDD_GEN5);
    assert!(
        matches!(t, Transicion::DiaAbierto(_)) && p.is_err(),
        "{t:?}"
    );
    let e = g
        .permite_apertura(&arena_con(100.0))
        .expect_err("sin acreditar: retenida");
    assert!(e.contains(CAUSA_PERSISTENCIA_NO_ACREDITADA), "{e}");
    // Control: acreditado, la misma apertura pasa.
    std::fs::remove_dir_all(ruta.with_extension("tmp")).expect("quitar obstaculo");
    assert!(g.persistir_pendiente().is_ok());
    assert!(
        g.permite_apertura(&arena_con(100.0)).is_ok(),
        "acreditado: permitida"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corr_b1_4_solo_un_cierre_limpio_acreditado_habilita_el_dia_tras_reiniciar() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("cierre");
    let ruta = dir.join("perdida_diaria_54.txt");
    let corte = 20_803 * MS_POR_DIA_UTC;
    let g = dia_abierto(54, &ruta, corte);
    // Caida sin cierre ordenado: el reinicio retiene el dia.
    RELOJ.store(corte + 3_600_000, Ordering::SeqCst);
    let caida = GuardaDiariaHost::recuperar(54, ruta.clone(), reloj);
    let e = caida
        .permite_apertura(&arena_con(100.0))
        .expect_err("caida");
    assert!(e.contains(CAUSA_REINICIO_SIN_ACREDITAR), "{e}");
    // Control: con cierre limpio acreditado, el reinicio del mismo dia habilita y acredita.
    g.cerrar_limpio(std::time::Duration::from_secs(30))
        .expect("cierre limpio");
    let limpio = GuardaDiariaHost::recuperar(54, ruta.clone(), reloj);
    assert!(limpio.persistir_pendiente().is_ok());
    assert!(
        limpio.permite_apertura(&arena_con(100.0)).is_ok(),
        "cierre limpio: habilitado"
    );
    // El cierre se consume: un segundo reinicio sin cierre vuelve a retener.
    let segundo = GuardaDiariaHost::recuperar(54, ruta.clone(), reloj);
    assert!(segundo
        .permite_apertura(&arena_con(100.0))
        .expect_err("cierre consumido")
        .contains(CAUSA_REINICIO_SIN_ACREDITAR));
    let _ = std::fs::remove_dir_all(&dir);
}
