//! I-10: calendario de reintento del aplanado inmune tras fallos y frenos.
use execution_engine::aplanado_inmune::{
    tras_aplanado, ReintentoAplanado, TrasAplanado, PERIODO_CICLO_INMUNE_MS, TECHO_ESPERA_MS,
};

#[test]
fn i10_decision_publica_reintenta_lo_frenado_cada_ciclo_y_lo_fallido_con_espera_doble() {
    let freno = "RATE_BRAKE: freno temporal activo hasta 2 (ahora 1)";
    let incompleto = "FLATTEN_INCOMPLETE: 1 posiciones no pudieron cerrarse: [\"ETHUSDT\"]";
    assert_eq!(
        tras_aplanado::<(usize, usize)>(&Ok((0, 1))),
        TrasAplanado::Cumplido
    );
    assert_eq!(
        tras_aplanado::<(usize, usize)>(&Err(freno.into())),
        TrasAplanado::Frenado
    );
    assert_eq!(
        tras_aplanado::<(usize, usize)>(&Err(incompleto.into())),
        TrasAplanado::Fallido
    );

    let mut r = ReintentoAplanado::nuevo();
    r.registrar::<(usize, usize)>(&Err(incompleto.into()), 0);
    assert_eq!(r.proximo_ms(), Some(PERIODO_CICLO_INMUNE_MS));
    r.registrar::<(usize, usize)>(&Err(freno.into()), 7_000);
    assert_eq!(r.proximo_ms(), Some(7_000 + PERIODO_CICLO_INMUNE_MS));
    // Al compilar: el techo de la espera queda por encima del ciclo del inmune.
    const _: () = assert!(TECHO_ESPERA_MS > PERIODO_CICLO_INMUNE_MS);
}
