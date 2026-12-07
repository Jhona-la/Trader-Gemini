//! CL-17 — la re-protección del host envía las piernas con gap aunque su
//! nocional quede bajo el mínimo, y el watchdog sólo escala (cierre de
//! emergencia a mercado) cuando falta cobertura de STOP.

fn host_compacto() -> String {
    include_str!("../../../src/bin/god_engine.rs")
        .split_whitespace()
        .collect()
}

/// Un TP ausente con el SL completo no deja la posición desnuda: no puede
/// disparar el cierre de emergencia de TODA la posición.
#[test]
fn cl17_solo_el_gap_de_stop_escala() {
    let host = host_compacto();
    assert!(!host.contains("ifg_tp>0.0||g_sl>0.0{"));
    assert!(host.contains("ifg_sl>0.0{naked_total+=1;"));
    let escalado = host.find("letstreak=naked_streak").expect("streak del watchdog");
    let rama = host[..escalado].rfind("ifg_sl>0.0{").expect("rama del SL");
    assert!(host[rama..escalado].contains("ifrejections_now<=rejections_prev{"));
}
