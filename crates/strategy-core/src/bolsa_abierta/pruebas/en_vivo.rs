use super::*;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn azar(estado: &mut u64) -> usize {
    *estado = estado
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*estado >> 32) as usize
}

// Dos plazos, 31 hojas por árbol y ocho pasos hasta la más honda.
fn aprendido(cuantos: u32) -> Aprendido {
    let bosques = [0, 1].map(|plazo| {
        let mut b = 0f64.to_le_bytes().to_vec();
        b.extend(cuantos.to_le_bytes());
        for a in 0..cuantos as usize {
            b.extend(61u32.to_le_bytes());
            for j in 0..61u16 {
                let k = a + 11 * j as usize + plazo;
                let medida = if j < 30 { (k % MEDIDAS) as u8 } else { HOJA };
                let hijos = match j {
                    0..=2 => [j + 1, 60 - j],
                    3..=29 => [2 * j - 2, 2 * j - 1],
                    _ => [0, 0],
                };
                b.extend([medida, 0, 0, 0]);
                b.extend(((k % 9) as f32 * 0.25 - 1.0).to_le_bytes());
                b.extend(((k % 17) as f32 * 0.001 - 0.008).to_le_bytes());
                b.extend(hijos.into_iter().flat_map(u16::to_le_bytes));
            }
        }
        Bosque::lee(&mut Lector(&b), MEDIDAS).unwrap()
    });
    Aprendido {
        hasta: T,
        bosques,
        sitio: None,
    }
}

fn misma(real: Nota, prevista: Nota, paso: usize, i: usize) {
    let coincide = match (real, prevista) {
        (Nota::Puntos(x), Nota::Puntos(y)) => (x - y).abs() < 1e-9,
        (Nota::Noticia(x, a), Nota::Noticia(y, b)) => a == b && (x - y).abs() < 1e-9,
        _ => real == prevista,
    };
    assert!(
        coincide,
        "paso {paso}, serie {i}, {real:?} frente a {prevista:?}"
    );
}

/// En Windows el compilador hace por su cuenta algunas potencias, y la misma medida puede salir con el último decimal distinto.
fn mismas(reales: Visto, previstas: Visto, donde: &str) {
    let casi = |x: &f64, y: &f64| (x - y).abs() <= 1e-9 * y.abs().max(1.0);
    let coinciden = match (&reales, &previstas) {
        (Ok((x, a)), Ok((y, b))) => a == b && x.iter().zip(y).all(|(x, y)| casi(x, y)),
        _ => reales == previstas,
    };
    assert!(coinciden, "{donde}: {reales:?} frente a {previstas:?}");
}

#[test]
fn diez_mil_cambios_sin_deriva() {
    // Rojo sin `m[0] = z;` en cambia.
    let cierres = crate::bolsa_cerrada::pruebas::inventa();
    let dinero = [1e6; HORAS];
    let series: Vec<_> = cierres
        .iter()
        .map(|cierre| Serie {
            cierre,
            dinero: &dinero,
            se_opera: true,
        })
        .collect();
    let d = dia(&series).unwrap();
    let (v, mut cerca) = parte(&d, &inventa()).unwrap();
    let ahora = T - 60 * MINUTO_MS;
    let sabe = aprendido(28);
    let mut vivo = EnVivo::nuevo(&d, &v, |i| cerca.get(i).cloned(), ahora, &sabe).unwrap();
    let mut estado = 26_122_027;
    for paso in 0..=10_000 {
        if paso > 0 {
            let i = azar(&mut estado) % cerca.len();
            let m = &mut cerca[i];
            let mut ruido = || azar(&mut estado) as f64 / 4_294_967_296.0 - 0.5;
            m.precio[CERCA - 1] = m.precio[CERCA - 2] + 0.08 * ruido();
            m.indice[CERCA - 1] = m.indice[CERCA - 2] + 0.01 * ruido();
            m.hueco = 2.5 + 4.0 * ruido();
            vivo.cambia(i, m.precio[CERCA - 1], m.indice[CERCA - 1], m.hueco);
        }
        let notas = d
            .notas(&v, |i| cerca.get(i).cloned(), ahora, &sabe)
            .unwrap();
        for (i, nota) in notas.into_iter().enumerate() {
            misma(vivo.nota(i), nota, paso, i);
        }
        // Un corte puede no delatar una medida mal hecha.
        if paso % 1000 == 0 {
            let medidas = d.medidas(&v, |i| cerca.get(i).cloned(), ahora).unwrap();
            for (c, x) in d.contratos.iter().zip(medidas) {
                mismas(vivo.medidas(c.i), x, &format!("paso {paso}, serie {}", c.i));
            }
        }
    }
}

// Cambia la serie i y pregunta por la j. Las diferencias son logarítmicas y el hueco, absoluto.
fn ida_y_vuelta(
    d: &Dia,
    m: &[Minutos],
    sabe: &Aprendido,
    i: usize,
    j: usize,
    [p, a, h]: [f64; 3],
) -> [Nota; 3] {
    let (v, mut cerca) = parte(d, m).unwrap();
    let mut vivo = EnVivo::nuevo(d, &v, |k| cerca.get(k).cloned(), T, sabe).unwrap();
    let ultimo = CERCA - 1;
    let original = (
        cerca[i].precio[ultimo],
        cerca[i].indice[ultimo],
        cerca[i].hueco,
    );
    let nuevo = (original.0 + p, original.1 + a, h);
    [None, Some(nuevo), Some(original)].map(|cambio| {
        if let Some((precio, indice, hueco)) = cambio {
            cerca[i].precio[ultimo] = precio;
            cerca[i].indice[ultimo] = indice;
            cerca[i].hueco = hueco;
            vivo.cambia(i, precio, indice, hueco);
        }
        let medidas = d.medidas(&v, |k| cerca.get(k).cloned(), T).unwrap();
        for (c, x) in d.contratos.iter().zip(medidas) {
            mismas(
                vivo.medidas(c.i),
                x,
                &format!("serie {}, cambio {cambio:?}", c.i),
            );
        }
        let notas = d.notas(&v, |k| cerca.get(k).cloned(), T, sabe).unwrap();
        for (k, nota) in notas.into_iter().enumerate() {
            misma(vivo.nota(k), nota, 0, k);
        }
        vivo.nota(j)
    })
}

#[test]
fn sin_precio_anterior_y_sin_el_ultimo_precio() {
    // Rojo sin `continue;` en la guarda de v.precio en nuevo.
    let mut m = quietos(minutos(T));
    m[0].precio[..minutos(T) - CERCA].fill(f64::NAN);
    let sabe = Aprendido::lee(&escrito()).unwrap();
    let sin = ida_y_vuelta(&sueltos(), &m, &sabe, 0, 0, [0.01, 0.0, 2.0]);
    assert_eq!(sin, [Nota::NoSeSabe; 3]);
    let [antes, ahora, vuelta] = ida_y_vuelta(&sueltos(), &m, &sabe, 1, 1, [f64::NAN, 0.0, 2.0]);
    assert!(matches!(ahora, Nota::Puntos(_)));
    assert_ne!(antes, ahora);
    assert_eq!(antes, vuelta);
}

#[test]
fn sin_indice_no_se_sabe() {
    // Rojo sin `return Err(Nota::NoSeSabe);` en la comprobación de finitud de medidas.
    let [antes, ahora, vuelta] = ida_y_vuelta(
        &sueltos(),
        &quietos(minutos(T)),
        &aprendido(1),
        0,
        0,
        [0.0, f64::NAN, 2.0],
    );
    assert!(matches!(antes, Nota::Puntos(_)));
    assert_eq!(ahora, Nota::NoSeSabe);
    assert_eq!(antes, vuelta);

    // El vecino deja de ver la separación del cero, aunque conserva sus movimientos.
    let mut d = sueltos();
    d.filtro[N] = -1.0;
    let mut m = quietos(minutos(T));
    m[0].precio[minutos(T) - 1] *= 1.01;
    m[2].indice[minutos(T) - 2] = f64::NAN;
    let [antes, ahora, vuelta] =
        ida_y_vuelta(&d, &m, &solo_mira(27, 1.0), 0, 1, [0.0, f64::NAN, 2.0]);
    assert!(matches!(antes, Nota::Puntos(x) if x > 0.0));
    assert!(matches!(ahora, Nota::Puntos(x) if x < 0.0));
    assert_eq!(antes, vuelta);
}

#[test]
fn salto_de_unidad_en_el_ultimo_minuto() {
    // Rojo sin `salto = Some(0);` en cambia.
    let mut m = quietos(minutos(T));
    for cambio in [[1.0, 0.0, 2.0], [0.0, 1.0, 2.0]] {
        let [antes, ahora, vuelta] = ida_y_vuelta(&sueltos(), &m, &aprendido(1), 0, 0, cambio);
        assert!(matches!(antes, Nota::Puntos(_)));
        assert_eq!(ahora, Nota::NoSeSabe);
        assert_eq!(antes, vuelta);
    }
    m[0].precio[minutos(T) - 1 - REVUELTO..]
        .iter_mut()
        .for_each(|p| *p *= 10.0);
    let notas = ida_y_vuelta(&sueltos(), &m, &aprendido(1), 0, 0, [1.0, 0.0, 2.0]);
    assert_eq!(notas, [Nota::Fuera, Nota::NoSeSabe, Nota::Fuera]);
}

/// El caso que debe fallar: que una división de acciones confirmada cuente para los demás al mirar precio a precio, y no al
/// mirar cada minuto. Lo vio el revisor de GitHub.
#[test]
fn una_division_de_acciones_tampoco_cuenta_precio_a_precio() {
    let van = minutos(T);
    for (hace, veces) in [(30, 1.5), (30, 1.4), (400, 1.6), (12, 1.0 / 1.5)] {
        let mut m = quietos(van);
        let uno = &mut m[0];
        for x in [&mut uno.precio, &mut uno.indice] {
            x[van - hace..].iter_mut().for_each(|x| *x *= veces);
        }
        let mut d = sueltos();
        d.filtro[N] = -1.0;
        for j in [0, 1] {
            let notas = ida_y_vuelta(&d, &m, &aprendido(28), 0, j, [0.01, 0.01, 2.0]);
            assert_eq!(notas[0], notas[2]);
            // Del que se divide no se sabe nada, y los demás siguen
            let sabe = notas.iter().any(|n| matches!(n, Nota::Puntos(_)));
            assert_eq!(sabe, j == 1, "{hace} {veces} {notas:?}");
        }
    }
}

#[test]
fn noticia_justo_ahora() {
    // Rojo sin `noticia = Some(0);` en cambia.
    let mut m = quietos(minutos(T));
    let [antes, ahora, vuelta] =
        ida_y_vuelta(&sueltos(), &m, &aprendido(1), 0, 0, [0.08, 0.0, 2.0]);
    assert!(matches!(antes, Nota::Puntos(_)));
    assert!(matches!(ahora, Nota::Noticia(_, 0)));
    assert_eq!(antes, vuelta);
    m[0].precio[minutos(T) - 2] *= 1.09;
    let notas = ida_y_vuelta(&sueltos(), &m, &aprendido(1), 0, 0, [0.08, 0.0, 2.0]);
    assert!(matches!(
        notas,
        [
            Nota::Noticia(_, 1),
            Nota::Noticia(_, 0),
            Nota::Noticia(_, 1)
        ]
    ));
}

#[test]
fn hueco_nan_se_recupera() {
    // Rojo sin `x[11] = hueco;` en cambia.
    let [antes, ahora, vuelta] = ida_y_vuelta(
        &sueltos(),
        &quietos(minutos(T)),
        &aprendido(1),
        0,
        0,
        [0.0, 0.0, f64::NAN],
    );
    assert!(matches!(antes, Nota::Puntos(_)));
    assert_eq!(ahora, Nota::NoSeSabe);
    assert_eq!(antes, vuelta);
}

fn solo_mira(medida: u8, corte: f32) -> Aprendido {
    let mut b = arbol(medida, -1.0, 1.0);
    // Base, número de árboles, número de nodos y medida preceden al corte de la raíz.
    b[20..24].copy_from_slice(&corte.to_le_bytes());
    let bosque = Bosque::lee(&mut Lector(&b), MEDIDAS).unwrap();
    Aprendido {
        hasta: T,
        bosques: [bosque.clone(), bosque],
        sitio: None,
    }
}

#[test]
fn el_precio_del_cero_cambia_la_nota_del_uno_solo_por_el_filtro() {
    // Rojo al quitar `fila[k] = Aporte(...);` en cambia o limitarla a la fila k.
    let mut d = sueltos();
    d.filtro[N] = -1.0; // Fila 1, columna 0. En sentido contrario pesa cero.
    let mut m = quietos(minutos(T));
    m[1] = m[0].clone();
    let (v, mut cerca) = parte(&d, &m).unwrap();
    let sabe = solo_mira(8, 0.0);
    let mut vivo = EnVivo::nuevo(&d, &v, |i| cerca.get(i).cloned(), T, &sabe).unwrap();
    // Los dos movimientos iguales se cancelan justo en el corte.
    let antes = vivo.nota(1);
    assert!(matches!(antes, Nota::Puntos(x) if x < 0.0));
    let precio = cerca[0].precio[CERCA - 1];
    let indice = cerca[0].indice[CERCA - 1];
    cerca[0].precio[CERCA - 1] = precio + 0.01;
    assert!(!vivo.cambia_mercado(0, precio, indice, cerca[0].hueco + 0.1));
    assert!(vivo.cambia_mercado(0, precio + 0.01, indice, cerca[0].hueco));
    assert!(!vivo.cambia_mercado(0, precio + 0.01, indice, cerca[0].hueco));
    let esperada = d.notas(&v, |i| cerca.get(i).cloned(), T, &sabe).unwrap()[1];
    assert!(matches!(esperada, Nota::Puntos(x) if x > 0.0));
    assert_eq!(
        vivo.nota(1),
        esperada,
        "el uno sigue viendo el precio anterior del cero"
    );
    vivo.cambia(0, precio, indice, cerca[0].hueco);
    assert_eq!(vivo.nota(1), antes);
}

#[test]
fn tambien_cambia_la_media_de_los_ultimos_cinco() {
    // Rojo sin la línea `self.ultimos[k] = ...;` en cambia.
    let [antes, ahora, vuelta] = ida_y_vuelta(
        &sueltos(),
        &quietos(minutos(T)),
        &solo_mira(16, 0.04),
        0,
        1,
        [0.01, 0.0, 2.0],
    );
    assert!(matches!(antes, Nota::Puntos(x) if x < 0.0));
    assert!(matches!(ahora, Nota::Puntos(x) if x > 0.0));
    assert_eq!(antes, vuelta);
}

#[test]
fn se_pregunta_por_serie_y_se_valida_el_minuto() {
    // Rojo sin `return None;` en la comprobación de largo de nuevo.
    let mut d = sueltos();
    d.series += 1;
    d.contratos[0].i = N;
    let mut m = quietos(minutos(T));
    m.push(m[0].clone());
    let sabe = Aprendido::lee(&escrito()).unwrap();
    let notas = ida_y_vuelta(&d, &m, &sabe, 0, 0, [0.02, 0.0, 2.0]);
    assert_eq!(notas, [Nota::NoSeSabe; 3]);
    let notas = ida_y_vuelta(&d, &m, &sabe, N, N, [-0.02, 0.0, 2.0]);
    assert_ne!(notas[0], notas[1]);
    let (v, cerca) = parte(&d, &m).unwrap();
    let trae = |i: usize| cerca.get(i).cloned();
    assert!(EnVivo::nuevo(&d, &v, trae, T + MINUTO_MS, &sabe).is_none());
    assert!(EnVivo::nuevo(&d, &v, |_| None, T, &sabe).is_none());
}

fn tiempos(nombre: &str, muestras: &mut [Duration]) {
    let (grupos, _) = muestras.as_chunks::<100>();
    let mut peores: Vec<_> = (grupos.iter())
        .map(|grupo| *grupo.iter().max().unwrap())
        .collect();
    peores.sort_unstable();
    muestras.sort_unstable();
    let n = muestras.len();
    let mediana = |x: &[Duration]| (x[x.len() / 2 - 1] + x[x.len() / 2]) / 2;
    println!(
        "{nombre} ({n}) mediana {:?}, p99 {:?}, mediana del peor de cada cien {:?}, máximo {:?}",
        mediana(muestras),
        muestras[n * 99 / 100 - 1],
        mediana(&peores),
        muestras[n - 1]
    );
}

#[test]
#[ignore = "banco de tiempo en modo optimizado, sin red ni archivos"]
fn banco_en_vivo() {
    const NOMBRES: usize = 270;
    let d = Dia {
        series: NOMBRES,
        contratos: (0..NOMBRES).map(|i| contado(i, 1.0)).collect(),
        filtro: (0..NOMBRES * NOMBRES)
            .map(|k| {
                if k % (NOMBRES + 1) == 0 {
                    1.0
                } else {
                    -0.001 * (k % 7 + 1) as f64
                }
            })
            .collect(),
        larga: larga(),
        juntos: solos(NOMBRES),
        parecidos: vec![Vec::new(); NOMBRES],
    };
    let m: Vec<_> = inventa()
        .into_iter()
        .enumerate()
        .filter(|(i, _)| *i != 7)
        .map(|(_, m)| m)
        .cycle()
        .take(NOMBRES)
        .collect();
    let (v, cerca) = parte(&d, &m).unwrap();
    let sabe = aprendido(250);
    let mut vivo =
        EnVivo::nuevo(&d, &v, |i| cerca.get(i).cloned(), T - 60 * MINUTO_MS, &sabe).unwrap();
    const VECES: usize = 10_000;
    let mut cambios = Vec::with_capacity(VECES);
    let mut notas = Vec::with_capacity(VECES);
    let mut juntos = Vec::with_capacity(VECES);
    let mut estado = 26_122_027;
    for paso in 0..VECES + 1000 {
        let i = azar(&mut estado) % NOMBRES;
        let p = cerca[i].precio[CERCA - 2] + (azar(&mut estado) % 1000) as f64 * 1e-5 - 0.005;
        let indice = cerca[i].indice[CERCA - 1];
        let inicio = Instant::now();
        vivo.cambia(i, p, indice, 2.5);
        black_box(&vivo);
        let medio = Instant::now();
        let nota = black_box(vivo.nota(i));
        let fin = Instant::now();
        assert!(matches!(nota, Nota::Puntos(_) | Nota::Noticia(..)));
        if paso >= 1000 {
            cambios.push(medio - inicio);
            notas.push(fin - medio);
            juntos.push(fin - inicio);
        }
    }
    tiempos("cambia", &mut cambios);
    tiempos("nota", &mut notas);
    tiempos("cambia + nota", &mut juntos);
    let debajo = juntos
        .iter()
        .filter(|&&t| t < Duration::from_micros(20))
        .count();
    println!("cambia + nota en menos de 20 µs en {debajo} de {VECES} cambios");
}
