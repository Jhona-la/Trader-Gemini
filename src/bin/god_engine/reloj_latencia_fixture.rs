use execution_engine::ntp::{EstadoReloj, VENTANA_RTT_MIN_POR_DEFECTO};
use std::time::Instant;

pub(super) fn reloj_con_ventana_min(epoch: i64, base: Instant) -> EstadoReloj {
    let mut reloj = EstadoReloj::new();
    reloj.fijar_ancla(epoch, base);
    reloj.activar_ventana_rtt_min(VENTANA_RTT_MIN_POR_DEFECTO);
    reloj
}
