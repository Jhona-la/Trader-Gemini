use super::*;
use execution_engine::RedTeamPreTradeGate;

const INICIO: u64 = 1_700_000_000_000;

fn niveles(compra: f64, venta: f64) -> Niveles {
    // Nocionales exactos por nivel, sin confundir precio con cantidad.
    let lado = |primero: f64, paso: f64, usd: f64| {
        std::array::from_fn(|i| {
            let p = primero + paso * i as f64;
            (p, usd / p)
        })
    };
    [lado(100.0, -1.0, compra), lado(100.01, 1.0, venta)]
}

fn foto(libro: &mut Libro, i: u64, niveles: Niveles) {
    let ms = INICIO + 500 * i;
    libro.observar(ms, ms - 1, i + 1, Some(i), niveles);
}

fn caliente() -> Libro {
    let mut libro = Libro::nuevo();
    for i in 0..120 {
        foto(&mut libro, i, niveles(100.0, 100.0));
    }
    libro
}

fn comparar(compra: f64, venta: f64) -> [Dictamen; 2] {
    let mut libro = Libro::nuevo();
    let antes = niveles(200.0, 200.0);
    let ahora = niveles(compra, venta);
    libro.registrar_operacion(1, INICIO - 5, 100.0, 1.0, true);
    for i in 0..120 {
        foto(&mut libro, i, antes);
        libro.registrar_operacion(i + 2, INICIO + 500 * i, 100.0, 1.0, true);
    }
    // Toda la diferencia la explican operaciones. La tasa medida es exactamente cero.
    let fin = INICIO + MINUTO;
    let mut id = 122;
    for lado in 0..2 {
        for i in 0..5 {
            let (precio, cantidad) = antes[lado][i];
            libro.registrar_operacion(id, fin - 50, precio, cantidad - ahora[lado][i].1, lado == 0);
            id += 1;
        }
    }
    foto(&mut libro, 120, ahora);
    libro.registrar_operacion(id, fin, 100.0, 1.0, true);
    let lectura = libro.leer(fin).unwrap();
    let puerta = RedTeamPreTradeGate::default();
    [true, false].map(|lado| {
        let d = lectura.evaluar(&puerta, lado, 0.001, 0.0, 0.0).unwrap();
        assert_eq!(d.fantasma, Some(0.0));
        assert_eq!(d.minimo, d.maximo);
        d
    })
}

#[test]
fn cien_a_uno_distingue_lados_aun_con_flujo_neutro() {
    let puerta = RedTeamPreTradeGate::default();
    let [compras, ventas] = niveles(100.0, 1.0);
    let (bid, qb) = compras[0];
    let (ask, qa) = ventas[0];
    let hueco = (ask - bid) / ((ask + bid) * 0.5);
    // Exactamente el cableado antiguo para ese libro y OFI = 0.
    let vieja = |lado| {
        puerta
            .evaluate_order_topological(
                lado,
                hueco,
                0.001,
                0.0,
                bid * qb,
                (bid * qb + ask * qa).max(100.0),
                0.15,
                1.2,
                0.0,
                0.0,
            )
            .unwrap()
            .compound_risk
    };
    assert_eq!(vieja(true).to_bits(), vieja(false).to_bits());
    let [compra, venta] = comparar(100.0, 1.0);
    assert!(compra.minimo < venta.minimo);
    assert_eq!(compra.veto, Some(false));
    assert_eq!(venta.veto, Some(true));
}

#[test]
fn invertir_los_nocionales_invierte_el_resultado() {
    let [c, v] = comparar(100.0, 1.0);
    let [v_invertida, c_invertida] = comparar(1.0, 100.0);
    for (a, b) in [(c, c_invertida), (v, v_invertida)] {
        assert_eq!(a.veto, b.veto);
        assert!((a.minimo - b.minimo).abs() < 1e-12);
    }
}

#[test]
fn suma_cinco_niveles_y_concentra_solo_el_primero() {
    let mut libro = caliente();
    let datos = niveles(40.0, 90.0);
    foto(&mut libro, 120, datos);
    let l = libro.leer(INICIO + MINUTO).unwrap();
    assert_eq!(l.profundidad, [200.0, 450.0]);
    for (concentracion, lado) in l.concentracion.iter().zip(&datos) {
        let cola: f64 = lado[1..].iter().map(|x| x.1).sum();
        assert_eq!(*concentracion, lado[0].1 / cola);
    }
}

#[test]
fn mediana_por_lado_par_impar_y_borde_izquierdo_abierto() {
    let mut libro = Libro::nuevo();
    for i in 0..=120 {
        let a = if i <= 60 { 10.0 } else { 30.0 };
        foto(&mut libro, i, niveles(a, 100.0 - a));
    }
    // E0 caducó: 60 y 60, media de los dos centrales.
    assert_eq!(libro.leer(INICIO + MINUTO).unwrap().mediana, [100.0, 400.0]);
    let ms = INICIO + MINUTO + 200;
    libro.observar(ms, ms - 1, 122, Some(121), niveles(30.0, 70.0));
    assert_eq!(libro.leer(ms).unwrap().mediana, [150.0, 350.0]);
}

fn rechaza(datos: Niveles) {
    let mut libro = caliente();
    foto(&mut libro, 120, niveles(100.0, 100.0));
    assert!(libro.leer(INICIO + MINUTO).is_some());
    foto(&mut libro, 121, datos);
    assert!(libro.leer(INICIO + MINUTO + 500).is_none());
}

#[test]
fn vacio_no_hereda_el_dictamen_previo() {
    rechaza([[(0.0, 0.0); 5]; 2]);
}

#[test]
fn nan_en_la_cola_retira_la_lectura() {
    let mut datos = niveles(100.0, 100.0);
    datos[1][4].1 = f64::NAN;
    rechaza(datos);
}

#[test]
fn precio_repetido_no_se_suma_dos_veces() {
    let mut datos = niveles(100.0, 100.0);
    datos[0][3] = datos[0][2];
    rechaza(datos);
}

#[test]
fn cruzado_infinito_o_cero_se_abstienen() {
    let mut datos = niveles(100.0, 100.0);
    datos[0][0].0 = datos[1][0].0;
    rechaza(datos);
    datos[0][0].0 = f64::INFINITY;
    rechaza(datos);
    datos[0][0] = (100.0, 0.0);
    rechaza(datos);
}

#[test]
fn no_usa_futuro_ni_fotos_caducadas_ni_minutos_incompletos() {
    let mut libro = caliente();
    let fin = INICIO + MINUTO;
    assert!(libro.leer(fin).is_none());
    foto(&mut libro, 120, niveles(10.0, 10.0));
    assert!(libro.leer(fin - 1).is_none());
    assert!(libro.leer(fin + VIGENCIA + 1).is_none());
    assert!(libro.leer(fin).is_some());
}

#[test]
fn salto_de_pu_o_reinicio_cortan_el_minuto() {
    let mut libro = caliente();
    let fin = INICIO + MINUTO;
    libro.observar(fin, fin - 1, 125, Some(123), niveles(1.0, 100.0));
    assert!(libro.leer(fin).is_none());
    let mut libro = caliente();
    foto(&mut libro, 120, niveles(1.0, 100.0));
    libro.reiniciar();
    assert!(libro.leer(fin).is_none());
}

fn con_cinta() -> (Libro, Niveles) {
    let mut libro = Libro::nuevo();
    let mut datos = niveles(10.0, 10.0);
    datos[0][0].1 = 10.0;
    datos[1][0].1 = 10.0;
    libro.registrar_operacion(1, INICIO - 5, 100.01, 1.0, false);
    for i in 0..120 {
        foto(&mut libro, i, datos);
        libro.registrar_operacion(i + 2, INICIO + 500 * i, 100.01, 1.0, false);
    }
    datos[0][0].1 = 4.0;
    (libro, datos)
}

#[test]
fn diez_a_cuatro_con_dos_ejecutadas_deja_cuatro_retiradas() {
    let (mut libro, datos) = con_cinta();
    let fin = INICIO + MINUTO;
    libro.registrar_operacion(122, fin - 200, 100.0, 2.0, true);
    foto(&mut libro, 120, datos);
    // Sin un testigo posterior aún podría llegar otra ejecución.
    assert_eq!(libro.leer(fin).unwrap().flujo, [None; 2]);
    libro.registrar_operacion(123, fin, 100.01, 1.0, false);
    let l = libro.leer(fin).unwrap();
    assert_eq!(
        l.flujo[0],
        Some(Flujo {
            baja: 6.0,
            retirada: 4.0
        })
    );
    assert_eq!(l.flujo[1], Some(Flujo::default()));
    let d = l
        .evaluar(&RedTeamPreTradeGate::default(), true, 0.001, 0.0, 0.0)
        .unwrap();
    let r = l.concentracion[0];
    assert!((d.fantasma.unwrap() - (4.0 / 6.0) * (r / (r + 2.0)) * 1.45).abs() < 1e-14);
    assert_eq!(d.minimo, d.maximo);
}

#[test]
fn ejecuciones_parciales_del_mismo_precio_agotan_la_baja() {
    let (mut libro, datos) = con_cinta();
    let fin = INICIO + MINUTO;
    foto(&mut libro, 120, datos);
    libro.registrar_operacion(122, fin - 200, 100.0, 2.0, true);
    libro.registrar_operacion(123, fin - 100, 100.0, 4.0, true);
    libro.registrar_operacion(124, fin, 100.01, 1.0, false);
    let f = libro.leer(fin).unwrap().flujo[0].unwrap();
    assert_eq!(
        f,
        Flujo {
            baja: 6.0,
            retirada: 0.0
        }
    );
}

#[test]
fn sin_operacion_en_el_intervalo_y_con_testigos_hay_retirada() {
    let (mut libro, datos) = con_cinta();
    let fin = INICIO + MINUTO;
    foto(&mut libro, 120, datos);
    libro.registrar_operacion(122, fin, 100.01, 1.0, false);
    let l = libro.leer(fin).unwrap();
    assert_eq!(l.flujo[0].unwrap().retirada, 6.0);
    let d = l
        .evaluar(&RedTeamPreTradeGate::default(), true, 0.001, 0.0, 0.0)
        .unwrap();
    assert!(d.fantasma.unwrap() >= 0.85);
    assert_eq!(d.veto, Some(true));
}

#[test]
fn precio_y_lado_pasivo_identifican_la_ejecucion() {
    let (mut libro, mut datos) = con_cinta();
    let fin = INICIO + MINUTO;
    datos[1][0].1 = 4.0;
    libro.registrar_operacion(122, fin - 200, 100.01, 2.0, false);
    libro.registrar_operacion(123, fin - 120, 99.0, 2.0, true);
    libro.registrar_operacion(124, fin - 100, 100.0, 2.0, false);
    libro.registrar_operacion(125, fin, 100.01, 1.0, false);
    foto(&mut libro, 120, datos);
    let flujo = libro.leer(fin).unwrap().flujo;
    assert_eq!(flujo[0].unwrap().retirada, 6.0);
    // Faltan 6: dos se ejecutan aquí y otra un milisegundo después de la foto anterior (con_cinta).
    assert_eq!(flujo[1].unwrap().retirada, 3.0);
}

#[test]
fn hueco_en_operaciones_o_falta_de_pu_no_equivale_a_cero() {
    let fin = INICIO + MINUTO;
    for con_pu in [false, true] {
        let (mut libro, datos) = con_cinta();
        libro.observar(fin, fin - 1, 121, con_pu.then_some(120), datos);
        libro.registrar_operacion(if con_pu { 123 } else { 122 }, fin, 100.0, 10.0, true);
        assert_eq!(libro.leer(fin).unwrap().flujo, [None; 2]);
    }
}

#[test]
fn mismo_milisegundo_es_ambiguo_solo_para_el_lado_afectado() {
    let (mut libro, datos) = con_cinta();
    let fin = INICIO + MINUTO;
    libro.registrar_operacion(122, fin - 1, 100.0, 2.0, true);
    foto(&mut libro, 120, datos);
    libro.registrar_operacion(123, fin, 100.01, 1.0, false);
    assert_eq!(
        libro.leer(fin).unwrap().flujo,
        [None, Some(Flujo::default())]
    );
}

#[test]
fn nivel_que_sale_del_top_cinco_no_cuenta_como_retirada() {
    let (mut libro, mut datos) = con_cinta();
    let fin = INICIO + MINUTO;
    datos[0][0].1 = 10.0;
    datos[0].rotate_right(1);
    datos[0][0] = (100.005, 1.0);
    foto(&mut libro, 120, datos);
    libro.registrar_operacion(122, fin, 100.01, 1.0, false);
    assert_eq!(libro.leer(fin).unwrap().flujo[0], None);
}

#[test]
fn una_desaparicion_visible_caduca_al_minuto() {
    let (mut libro, mut datos) = con_cinta();
    let fin = INICIO + MINUTO;
    datos[0].rotate_left(1);
    datos[0][4] = (95.0, 1.0);
    for i in 120..=240 {
        foto(&mut libro, i, datos);
        let ms = INICIO + i * 500;
        libro.registrar_operacion(i + 2, ms, 100.01, 1.0, false);
        let f = libro.leer(ms).unwrap().flujo[0].unwrap();
        assert_eq!(f.retirada, if ms < fin + MINUTO { 10.0 } else { 0.0 });
    }
}

#[test]
fn rotar_simbolo_o_desbordar_no_reutiliza_la_ventana() {
    let mut libro = caliente();
    foto(&mut libro, 120, niveles(100.0, 100.0));
    assert!(libro.vincular("ETHUSDT"));
    assert!(libro.leer(INICIO + MINUTO).is_none());
    let mut libro = Libro::nuevo();
    for i in 0..=MUESTRAS as u64 {
        libro.observar(
            INICIO + i,
            INICIO + i - 1,
            i + 1,
            Some(i),
            niveles(1.0, 1.0),
        );
    }
    assert_eq!(libro.historia.len(), 1);
    assert!(libro.leer(INICIO + MUESTRAS as u64).is_none());
}

#[test]
fn sombra_no_veta_y_activa_solo_frena_el_lado_marcado() {
    let mut libro = caliente();
    foto(&mut libro, 120, niveles(1.0, 100.0));
    let lectura = libro.leer(INICIO + MINUTO);
    let puerta = RedTeamPreTradeGate::default();
    for activa in [false, true] {
        let mut c = Comparacion::nueva(activa, lectura);
        for (i, compra) in [true, false].into_iter().enumerate() {
            let frena = c.decidir(&puerta, i, compra, 1.0, i, None, false, 0.001, 0.0, 0.0);
            assert_eq!(frena, activa && compra);
            assert_eq!(c.lineas[i].unwrap().nueva.unwrap().veto, Some(compra));
        }
    }
}

#[test]
fn sin_lectura_o_con_cotas_discordantes_se_abstiene() {
    let mut libro = caliente();
    let mut datos = niveles(100.0, 100.0);
    for lado in &mut datos {
        lado[0].1 = 100.0;
    }
    foto(&mut libro, 120, datos);
    let l = libro.leer(INICIO + MINUTO).unwrap();
    let puerta = RedTeamPreTradeGate::default();
    for lectura in [None, Some(l)] {
        let mut c = Comparacion::nueva(true, lectura);
        assert!(!c.decidir(&puerta, 0, true, 1.0, 0, None, false, 0.001, 0.0, 0.0));
        assert_eq!(c.lineas[0].unwrap().nueva.and_then(|d| d.veto), None);
    }
}

#[test]
fn memoria_reservada_por_moneda_es_acotada() {
    use std::mem::size_of;
    let libro = Libro::nuevo();
    let bytes = size_of::<Libro>()
        + libro.historia.capacity() * size_of::<Muestra>()
        + libro.pendientes.capacity() * size_of::<Foto>()
        + libro.cinta.capacity() * size_of::<Operacion>();
    eprintln!(
        "Libro y colas por símbolo: {bytes} B, comparación por evento: {} B",
        size_of::<Comparacion>()
    );
    assert!(bytes <= 60 * 1024);
}

#[test]
fn la_linea_enlaza_la_reserva_y_conserva_ambas_puntuaciones() {
    use std::fmt::Write;
    let (mut libro, datos) = con_cinta();
    let fin = INICIO + MINUTO;
    foto(&mut libro, 120, datos);
    libro.registrar_operacion(122, fin, 100.01, 1.0, false);
    let puerta = RedTeamPreTradeGate::default();
    let (puntos, veredicto) =
        puerta.evaluar_con_puntuacion(true, 0.0001, 0.001, 0.0, 400.0, 1400.1, 0.15, 1.2, 0.0, 0.0);
    let mut c = Comparacion::nueva(false, libro.leer(fin));
    assert!(!c.decidir(
        &puerta,
        0,
        true,
        2.0,
        1,
        puntos,
        veredicto.is_err(),
        0.001,
        0.0,
        0.0
    ));
    c.reservada(0, 42);
    let mut linea = telemetry_server::macros::FixedLogBuffer::new();
    c.registrar_con("ETHUSDT", fin, |args| linea.write_fmt(args).unwrap());
    assert!(!linea.cerrado);
    let texto = linea.as_str();
    assert!(
        texto.contains("ts=1700000060000 symbol=ETHUSDT lado=compra slot=1 gen=42 modo=sombra")
    );
    assert!(texto.contains("nueva=1.0 marca=1"));
    assert!(texto.contains("retirada=6.0"));
    assert!(texto.contains(&format!("hoy={:?}", puntos.unwrap().compound_risk)));
}

#[test]
fn no_se_usa_una_operacion_posterior_a_la_decision() {
    let (mut libro, datos) = con_cinta();
    let fin = INICIO + MINUTO;
    foto(&mut libro, 120, datos);
    libro.registrar_operacion(122, fin + 150, 100.01, 1.0, false);
    assert_eq!(libro.leer(fin).unwrap().flujo, [None; 2]);
    assert_eq!(
        libro.leer(fin + 150).unwrap().flujo[0].unwrap().retirada,
        6.0
    );
}
