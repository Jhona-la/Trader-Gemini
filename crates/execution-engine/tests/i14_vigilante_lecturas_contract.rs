//! Contratos de estado del vigilante con evidencia por símbolo y lado.
use execution_engine::vigilante::{BaseDeRechazos, Cierre, Lecturas, ReintentoLectura};
use std::collections::HashSet;

/// La escalada B3.5b de dos huecos de stop con el acumulado real de
/// `protection_health`. Con la base borrada al quedar cubierto (antes de
/// I-14), el segundo hueco empezaba con un paso de racha por los dos
/// rechazos del primero; ahora empieza en cero. Los rechazos del otro lado
/// no cuentan, y un rechazo que llega entre la última mirada y el cierre
/// tampoco cuenta para la reentrada.
#[test]
fn i14_n42_dos_huecos_de_stop_con_el_acumulado_real() {
    use quantum_arena::protection_health::{note_rejection, rejections_of};
    const S: &str = "I14N42USDT";
    let mut base = BaseDeRechazos::new();
    let mut racha = 0u32;
    // La auditoría del vigilante sobre un hueco de stop del largo: siembra
    // antes de colocar, y paso de racha sólo con rechazos nuevos.
    let mirar = |base: &mut BaseDeRechazos| base.sembrar(S, true, rejections_of(S, true));
    let auditar_hueco = |base: &mut BaseDeRechazos, racha: &mut u32| {
        let ahora = rejections_of(S, true);
        let prev = base.tomar(S, true, ahora);
        if ahora > prev {
            *racha += 1;
        }
    };
    // Primer hueco: dos rechazos reales del exchange en dos auditorías.
    mirar(&mut base);
    assert!(note_rejection(
        S,
        true,
        "-2021: Order would immediately trigger."
    ));
    auditar_hueco(&mut base, &mut racha);
    mirar(&mut base);
    assert!(note_rejection(
        S,
        true,
        "-2021: Order would immediately trigger."
    ));
    auditar_hueco(&mut base, &mut racha);
    assert_eq!(racha, 2);
    // El corto del mismo símbolo, cubierto, acumula rechazos de su TP: no
    // son de la racha del largo.
    assert!(note_rejection(S, false, "-4164: Notional too small"));
    mirar(&mut base);
    auditar_hueco(&mut base, &mut racha);
    assert_eq!(racha, 2, "los rechazos del corto no cuentan para el largo");
    // La pierna entra: cubierta. La racha vuelve a cero y la base se fija.
    racha = 0;
    base.fijar(S, true, rejections_of(S, true));
    // Segundo hueco, sin rechazos nuevos (un 5xx no cuenta como rechazo).
    mirar(&mut base);
    assert!(!note_rejection(S, true, "HTTP 503 Service Unavailable"));
    auditar_hueco(&mut base, &mut racha);
    assert_eq!(
        racha, 0,
        "los rechazos del primer hueco no cuentan en el segundo"
    );
    // Un rechazo llega tras la última mirada, la posición cierra, y la
    // auditoría que la ve cerrada fija la base: la reentrada no lo cuenta.
    assert!(note_rejection(
        S,
        true,
        "-2021: Order would immediately trigger."
    ));
    let abiertas: HashSet<(String, bool)> = HashSet::new();
    base.fijar_los_cerrados(&abiertas, rejections_of);
    mirar(&mut base);
    auditar_hueco(&mut base, &mut racha);
    assert_eq!(racha, 0, "el rechazo de antes del cierre no cuenta");
    // El rechazo de la reentrada sí cuenta.
    assert!(note_rejection(
        S,
        true,
        "-2021: Order would immediately trigger."
    ));
    auditar_hueco(&mut base, &mut racha);
    assert_eq!(racha, 1, "el rechazo de la reentrada sí cuenta");
}

/// La cadencia que el vigilante aplica, de punta a punta: una lectura que
/// falla tres veces, un freno 429/418 que se relee en el ciclo siguiente y
/// esa relectura, que completa.
#[test]
fn i14_relectura_tras_fallos_y_frenos() {
    let mut r = ReintentoLectura::new();
    let fallo = || {
        let mut l = Lecturas::new();
        l.error(
            "openAlgoOrders",
            "OPEN_ALGO_PARSE: expected value at line 1",
        );
        l
    };
    let freno = || {
        let mut l = Lecturas::new();
        l.error(
            "positionRisk",
            "RATE_BRAKE: freno temporal activo hasta 1700000000000 (ahora 1)",
        );
        l
    };
    let mut auditados = Vec::new();
    let lecturas_de = |ciclo: u32| match ciclo {
        1 | 2 | 4 => fallo(),
        8 => freno(),
        _ => Lecturas::new(),
    };
    let mut cierre = None;
    // La bandera sigue sucia: una auditoría incompleta no la limpia.
    for ciclo in 1..=30u32 {
        let nominal = ciclo % 12 == 0;
        if !nominal && !r.toca(ciclo, 0, true) {
            continue;
        }
        auditados.push(ciclo);
        let c = r.cerrar(ciclo, 0, &lecturas_de(ciclo));
        if c.completa() {
            cierre = Some(c);
            break;
        }
    }
    // 1 falla (espera 1), 2 falla (espera 2), 4 falla (espera 4), 8 frenada
    // (espera 1, sin doblar) y el 9 completa.
    assert_eq!(auditados, vec![1, 2, 4, 8, 9]);
    assert_eq!(
        cierre,
        Some(Cierre::Completa {
            incompletas_previas: 3,
            frenadas_previas: 1
        })
    );
}

/// Con el contador real de `protection_health`: la marca que hace la propia
/// auditoría (una purga pendiente nueva, `mark_dirty`, que cuenta un evento
/// terminal) no adelanta su relectura; un evento ajeno sí, llegue durante
/// la auditoría o después. Ninguna otra prueba de este binario toca la
/// bandera.
#[test]
fn i14_las_marcas_de_la_propia_auditoria_no_adelantan_la_relectura() {
    use quantum_arena::protection_health::{is_dirty, mark_dirty, terminal_events_seen};
    let mut r = ReintentoLectura::new();
    let mut fallo = Lecturas::new();
    fallo.error("openAlgoOrders", "OPEN_ALGO_PARSE: expected value");
    // Ciclo 1: la auditoría falla y anota una purga pendiente nueva.
    let inicio = terminal_events_seen();
    mark_dirty();
    let c = r.cerrar(1, inicio + 1, &fallo);
    assert!(matches!(
        c,
        Cierre::Fallida {
            espera_ciclos: 1,
            ..
        }
    ));
    assert!(!r.toca(1, terminal_events_seen(), is_dirty()));
    // Ciclo 2: toca (espera de un ciclo). Vuelve a fallar y a anotar.
    assert!(r.toca(2, terminal_events_seen(), is_dirty()));
    let inicio = terminal_events_seen();
    mark_dirty();
    r.cerrar(2, inicio + 1, &fallo);
    // Espera de dos ciclos: el ciclo 3 no audita aunque la bandera esté sucia
    // y el contador haya subido durante la auditoría del 2.
    assert!(is_dirty());
    assert!(
        !r.toca(3, terminal_events_seen(), is_dirty()),
        "su propia marca no adelanta la relectura"
    );
    assert!(r.toca(4, terminal_events_seen(), is_dirty()));
    // Ciclo 4: un ALGO_UPDATE ajeno llega durante la auditoría, que no
    // marca nada: la relectura se adelanta al ciclo siguiente aunque la
    // espera sea de cuatro.
    let inicio = terminal_events_seen();
    mark_dirty();
    assert!(matches!(
        r.cerrar(4, inicio, &fallo),
        Cierre::Fallida {
            espera_ciclos: 4,
            ..
        }
    ));
    assert!(
        r.toca(5, terminal_events_seen(), is_dirty()),
        "el evento ajeno llegado durante la auditoría la adelanta"
    );
    // Y uno que llega después del cierre, también.
    let fin = terminal_events_seen();
    r.cerrar(5, fin, &fallo);
    assert!(!r.toca(6, terminal_events_seen(), is_dirty()));
    mark_dirty();
    assert!(r.toca(6, terminal_events_seen(), is_dirty()));
}
