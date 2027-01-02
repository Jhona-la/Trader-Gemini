use super::*;
use crate::bolsa_cerrada::Decision;
use crate::cartera_junta::Ahora;

fn juntos() -> Reparto {
    Reparto {
        aversion: Some(40.0),
        ..REPARTO
    }
}

/// Lo de siempre: ni más ni menos movimiento.
fn quieta() -> Ahora {
    Ahora {
        varia: vec![1.0; N],
        conjunto: 0.0,
    }
}

/// Que suban eso en una hora, sin saber lo que cuesta cada uno.
fn suben<const K: usize>(horas: &[f64; K]) -> [Espera; K] {
    horas.map(|sube| Espera {
        sube,
        ..Espera::NADA
    })
}

/// Con estas horas, y todas las notas del mismo lado que ellas.
fn decide(d: &Dia, horas: &[f64; N], ahora: &Ahora, lleva: &[f64; N], r: &Reparto) -> Decision {
    let notas = puntos(&horas.map(|x| 2.0 * x));
    con_notas(d, &notas, horas, ahora, lleva, true, r)
}

fn con_notas(
    d: &Dia,
    notas: &[Nota],
    horas: &[f64; N],
    ahora: &Ahora,
    lleva: &[f64; N],
    llega: bool,
    r: &Reparto,
) -> Decision {
    let vista = Vista {
        notas,
        espera: &suben(horas),
        ahora,
    };
    d.decide(&vista, lleva, &[llega; N], r).unwrap()
}

fn con<const K: usize>(cuales: [(usize, f64); K]) -> [f64; N] {
    let mut x = [0.0; N];
    cuales.iter().for_each(|(i, v)| x[*i] = *v);
    x
}

/// Se mueven un 1 % por hora y cambiarlos cuesta doce puntos: cuarenta más pagan, y once no.
#[test]
fn se_entra_en_lo_que_paga_lo_que_cuesta_y_cada_uno_hasta_lo_suyo() {
    let d = sueltos();
    let p = decide(
        &d,
        &con([(0, 52.0), (1, -52.0), (2, 11.0)]),
        &quieta(),
        &[0.0; N],
        &juntos(),
    );
    assert!(
        (p.pesos[0] - SUYO).abs() < 1e-9 && (p.pesos[1] + SUYO).abs() < 1e-9,
        "{p:?}"
    );
    assert_eq!(p.pesos[2..], [0.0; N - 2]);
    assert_eq!(puestos(&p.ya), Vec::<usize>::new());
    // Primero el que más mejora la cartera
    let p = decide(
        &d,
        &con([(4, 30.0), (7, -40.0)]),
        &quieta(),
        &[0.0; N],
        &juntos(),
    );
    assert_eq!(p.orden, [7, 4]);
}

/// El caso que debe fallar: llevar lo mismo de uno que se ha puesto a moverse como loco.
#[test]
fn del_que_se_esta_moviendo_mas_se_lleva_menos() {
    let d = sueltos();
    let horas = con([(0, 40.0), (1, -40.0)]);
    let mut ahora = quieta();
    ahora.varia[1] = 6.0;
    let p = decide(&d, &horas, &ahora, &[0.0; N], &juntos()).pesos;
    assert!(p[0] > 0.0 && p[1] < 0.0 && p[1].abs() < 0.4 * p[0], "{p:?}");
}

/// El caso que debe fallar: contar dos que van juntos como si uno tapara al otro.
#[test]
fn dos_que_van_juntos_cuentan_casi_como_uno() {
    let holgado = Reparto {
        quita: 9.0,
        suyo: 9.0,
        en_uno: 4.0,
        inclina: 1.0,
        ..juntos()
    };
    let horas = con([(0, 112.0), (1, 112.0)]);
    let suma = |d: &Dia| {
        decide(d, &horas, &quieta(), &[0.0; N], &holgado).pesos[..2]
            .iter()
            .sum::<f64>()
    };
    let mut d = sueltos();
    let aparte = suma(&d);
    (d.juntos[1], d.juntos[N]) = (0.95, 0.95);
    let juntos = suma(&d);
    assert!(
        aparte > 0.0 && (0.45..0.6).contains(&(juntos / aparte)),
        "{juntos} {aparte}"
    );
}

#[test]
fn todos_a_un_lado_no_inclinan_mas_de_lo_dicho() {
    let d = sueltos();
    for inclina in [0.15, 0.3] {
        let r = Reparto {
            inclina,
            ..juntos()
        };
        let p = decide(&d, &[80.0; N], &quieta(), &[0.0; N], &r).pesos;
        let suma: f64 = p.iter().sum();
        assert!(
            suma > inclina - SUYO && suma <= inclina + 1e-9,
            "{inclina} {suma}"
        );
    }
}

/// El que se lleva y ahora va al revés sale, y no se da la vuelta en la misma decisión. Lo que no se sabe se queda como está, y
/// lo que cambió de unidad sale. Lo que acaba de tener una noticia ni sube ni se da la vuelta, aunque su nota lo diga.
#[test]
fn lo_que_se_lleva_sale_si_va_en_contra_y_se_queda_si_no_se_sabe() {
    let d = sueltos();
    let lleva = con([
        (0, SUYO),
        (1, -SUYO),
        (2, SUYO),
        (3, SUYO),
        (4, SUYO),
        (5, SUYO),
    ]);
    let mut horas = con([(0, -60.0), (1, 60.0), (5, f64::NAN)]);
    let mut notas = puntos(&horas.map(|x| 2.0 * x));
    notas[2] = Nota::NoSeSabe;
    notas[3] = Nota::Noticia(-90.0, 5);
    horas[3] = -45.0;
    notas[4] = Nota::Fuera;
    notas[5] = Nota::Puntos(9.0);
    let p = con_notas(&d, &notas, &horas, &quieta(), &lleva, true, &juntos()).pesos;
    assert_eq!([p[0], p[1], p[2], p[4]], [0.0, 0.0, SUYO, 0.0]);
    // La sexta tiene nota y no hora: tampoco se sabe
    for (i, x) in [(3, p[3]), (5, p[5])] {
        assert!(x > 0.0 && x <= SUYO, "{i} {x}");
    }
}

/// El caso que debe fallar: abrir a una hora en que no se entra, o no dejar salir hasta que pase. Los más grandes sí entran.
#[test]
fn a_la_hora_en_que_no_se_entra_se_puede_salir() {
    let mut d = sueltos();
    let horas = con([(0, 60.0), (1, -60.0), (2, 60.0)]);
    let notas = puntos(&horas.map(|x| 2.0 * x));
    let lleva = con([(1, 0.5 * SUYO), (2, 0.5 * SUYO)]);
    let p = con_notas(&d, &notas, &horas, &quieta(), &lleva, false, &juntos());
    assert_eq!(p.pesos[..3], [0.0, 0.0, 0.5 * SUYO]);
    assert!(p.orden.is_empty(), "{p:?}");
    d.contratos[0].mueve = GRANDE;
    let p = decide(&d, &horas, &quieta(), &lleva, &juntos());
    assert!((p.pesos[0] - SUYO).abs() < 1e-9, "{p:?}");
}

/// Por menos de la décima parte de lo suyo no se cambia nada: cada orden que se llena cuesta.
#[test]
fn por_poco_no_se_cambia_nada() {
    let d = sueltos();
    let horas = con([(0, 52.0), (1, 52.0), (2, -52.0)]);
    let lleva = con([(0, 0.95 * SUYO), (1, 0.8 * SUYO), (2, -0.95 * SUYO)]);
    let p = decide(&d, &horas, &quieta(), &lleva, &juntos());
    assert_eq!([p.pesos[0], p.pesos[2]], [0.95 * SUYO, -0.95 * SUYO]);
    assert!((p.pesos[1] - SUYO).abs() < 1e-9, "{p:?}");
    assert_eq!(p.orden, [1]);
}

/// El caso que debe fallar: con todo cayendo, lo comprado espera en el libro a que alguien lo quiera.
#[test]
fn si_todo_se_mueve_a_la_vez_se_inclina_menos_y_lo_que_sobra_sale_ya() {
    let d = sueltos();
    let lleva: [f64; N] = std::array::from_fn(|i| if i < 5 { SUYO } else { 0.0 });
    let mut cae = quieta();
    cae.conjunto = 0.05;
    let suelta = Reparto {
        suelta: Some(0.05),
        ..juntos()
    };
    let sin = decide(&d, &[30.0; N], &cae, &lleva, &juntos());
    assert_eq!(puestos(&sin.ya), Vec::<usize>::new());
    // Con un 5 % por hora, medio vez la cuenta: es lo que quita la mitad de ese 5 %
    let p = decide(&d, &[30.0; N], &cae, &lleva, &suelta);
    let sale: f64 = p.ya.iter().sum();
    let habia: f64 = lleva.iter().sum();
    assert!(
        (7.0 * (habia - sale) - 0.5).abs() < 1e-9,
        "{sale} de {habia}"
    );
    // Y vacía, no se llena hasta donde siempre
    let p = decide(&d, &[80.0; N], &cae, &[0.0; N], &suelta).pesos;
    assert!(p.iter().sum::<f64>() * 7.0 <= 0.5 + 1e-9, "{p:?}");
}

#[test]
fn sin_aversion_o_con_medidas_que_no_casan_no_se_decide() {
    let d = sueltos();
    let (notas, ahora) = (puntos(&[0.0; N]), quieta());
    let mira = |espera: &[Espera], ahora: &Ahora, r: &Reparto| {
        let vista = Vista {
            notas: &notas,
            espera,
            ahora,
        };
        d.decide(&vista, &[0.0; N], &[true; N], r).is_some()
    };
    assert!(mira(&suben(&[0.0; N]), &ahora, &juntos()));
    assert!(!mira(&suben(&[0.0; N]), &ahora, &REPARTO));
    assert!(!mira(&suben(&[0.0; N - 1]), &ahora, &juntos()));
    let corta = Ahora {
        varia: vec![1.0; N - 1],
        conjunto: 0.0,
    };
    assert!(!mira(&suben(&[0.0; N]), &corta, &juntos()));
}

/// Quieto pesa menos de uno, con lo de siempre pesa uno, y del que no se vio se supone lo de siempre. Un dato roto no cuenta más
/// que un salto.
#[test]
fn lo_que_se_mueve_cada_uno_sale_de_su_ultima_hora() {
    let d = sueltos();
    let normal = 0.01 * (PASO_DE_CINCO / 60.0_f64).sqrt();
    let cerca = |i: usize| {
        let precio = |k: usize| match i {
            0 => 0.0,
            // Va y viene: en cada cinco minutos se mueve lo de siempre, o el doble
            1 | 2 => i as f64 * normal * f64::from((k / 5).is_multiple_of(2)),
            3 => f64::NAN,
            4 => f64::from(k >= 30) * 9.0,
            _ => 0.0,
        };
        (i != 5).then(|| Cerca {
            precio: std::array::from_fn(precio),
            indice: [0.0; CERCA],
            hueco: 1.0,
        })
    };
    let Ahora { varia, conjunto } = d.se_mueven(cerca);
    assert!((0.2..0.4).contains(&varia[0]), "{varia:?}");
    assert!(
        (varia[1] - 1.0).abs() < 1e-9 && (varia[2] - 3.1).abs() < 0.2,
        "{varia:?}"
    );
    assert_eq!([varia[3], varia[5]], [1.0; 2]);
    assert!(varia[4] < 8.0, "{varia:?}");
    assert!(conjunto > 0.0);
    // Todos caen un 2 % en un cuarto de hora: en una hora serían el doble
    let caen = |_| {
        Some(Cerca {
            precio: std::array::from_fn(|k| -0.02 * (k.saturating_sub(CERCA - 16) as f64 / 15.0)),
            indice: [0.0; CERCA],
            hueco: 1.0,
        })
    };
    assert!((d.se_mueven(caen).conjunto - 0.04).abs() < 1e-9);
}
const PASO_DE_CINCO: f64 = 5.0;

/// El caso que debe fallar: sumar los dos plazos como si los dos se cumplieran enteros en una hora.
#[test]
fn lo_que_se_espera_en_una_hora_sale_de_los_dos_plazos() {
    let sabe = Aprendido::lee(&escrito()).unwrap();
    let mut m = quietos(1560);
    m[3].indice[1559] *= 1.01;
    let d = sueltos();
    let (viejos, cerca) = parte(&d, &m).unwrap();
    let cerca = |i: usize| cerca.get(i).cloned();
    let (notas, suben) = d.notas_y_espera(&viejos, cerca, T, &sabe, true).unwrap();
    assert_eq!(Some(notas), d.notas(&viejos, cerca, T, &sabe));
    let espera = 100.0 / 60f64.sqrt() * (0.7 * 0.1 * 15f64.sqrt() + 0.4 * 0.2 * 60f64.sqrt());
    let sube = suben[3].sube;
    assert!((sube - espera).abs() < 1e-5, "{sube} {espera}");
    // Este archivo no aprendió lo que cuesta
    assert!(suben[3].cuesta.iter().all(|x| x.is_nan()) && !sabe.sabe_lo_que_cuesta());
}

/// Lo que han hecho en una hora los que se le parecen y su acción en dos, aparte de lo que han hecho todos. El caso que debe fallar:
/// que cuente lo que hizo el parecido antes de esa hora, o lo que se ha movido él.
#[test]
fn sigue_lo_de_los_parecidos_y_lo_de_su_accion() {
    let sabe = Aprendido::lee(&escrito()).unwrap();
    let mut d = sueltos();
    d.parecidos[3] = vec![(4, 0.75), (5, 0.25)];
    let sigue = |mueve: &dyn Fn(&mut Vec<Minutos>)| {
        let mut m = quietos(1560);
        mueve(&mut m);
        let (viejos, cerca) = parte(&d, &m).unwrap();
        let cerca = |i: usize| cerca.get(i).cloned();
        let (_, suben) = d.notas_y_espera(&viejos, cerca, T, &sabe, false).unwrap();
        suben[3].sigue
    };
    let sube = |x: &mut [f64]| x.iter_mut().for_each(|x| *x *= 1.01);
    let uno = 100.0 / 60f64.sqrt();
    // Un 1 % es lo que se mueve cada uno en una hora, y a cada uno se le quita lo que han hecho de media los veinte
    let aparte = 1.01f64.ln() / 0.01;
    let media = aparte / N as f64;
    for (que, da) in [
        (sigue(&|m| sube(&mut m[4].precio[1530..])), 0.116 * (0.75 * aparte - media)),
        (sigue(&|m| sube(&mut m[4].precio[1400..])), 0.0),
        (sigue(&|m| sube(&mut m[3].precio[1530..])), -0.116 * media),
        (sigue(&|m| sube(&mut m[3].indice[1450..])), 0.034 * (aparte - media) / 2f64.sqrt()),
        (sigue(&|m| sube(&mut m[3].indice[1400..])), 0.0),
    ] {
        assert!((que - uno * da).abs() < 1e-9, "{que} {}", uno * da);
    }
}

/// Si la regla no lo pide, lo que sigue no cuenta. Si lo pide, se suma a lo que se espera.
#[test]
fn lo_que_sigue_cuenta_lo_que_diga_la_regla() {
    let d = sueltos();
    let notas = puntos(&con([(0, 60.0), (1, -60.0)]));
    let lleva = |sigue: f64, sube: f64, de_mas: f64| {
        let mut espera = suben(&con([(0, sube), (1, -sube)]));
        (espera[0].sigue, espera[1].sigue) = (de_mas, -de_mas);
        let vista = Vista {
            notas: &notas,
            espera: &espera,
            ahora: &quieta(),
        };
        let r = Reparto {
            quita: 9.0,
            suyo: 9.0,
            en_uno: 4.0,
            inclina: 1.0,
            sigue,
            ..juntos()
        };
        d.decide(&vista, &[0.0; N], &[true; N], &r).unwrap().pesos[0]
    };
    assert_eq!(lleva(0.0, 30.0, 10.0), lleva(0.0, 30.0, 0.0));
    assert_eq!(lleva(1.0, 30.0, 10.0), lleva(0.0, 40.0, 0.0));
    assert!(lleva(1.0, 30.0, 10.0) > lleva(0.5, 30.0, 10.0));
}

/// Dos que van juntos aparte de los demás se parecen; los que sólo van con todos, no.
#[test]
fn se_parecen_los_que_van_juntos_aparte_de_los_demas() {
    use crate::bolsa_cerrada::{cambios, parecidos, reparto, Dentro, Serie, ANTES, HORAS};
    let azar = |k: usize, t: usize| ((k * 7919 + t * 104_729 + k * t * 31) % 1009) as f64 / 1009.0 - 0.5;
    let cierres: Vec<Vec<f64>> = (0..N)
        .map(|k| {
            let mut va = 100.0;
            (0..HORAS)
                .map(|t| {
                    // Todos van con lo mismo; el 1 va además con el 0
                    let suyo = azar(100 + if k == 1 { 0 } else { k }, t);
                    va *= (0.01 * (azar(1, t) + suyo + 0.3 * azar(200 + k, t))).exp();
                    va
                })
                .collect()
        })
        .collect();
    let dinero = vec![1e6; HORAS];
    let series: Vec<_> = (cierres.iter())
        .map(|cierre| Serie { cierre, dinero: &dinero, se_opera: true })
        .collect();
    let dentro: Vec<_> = (cierres.iter().enumerate())
        .map(|(i, c)| Dentro::mira(i, &cambios(&c[HORAS - ANTES - 1..]), &dinero).unwrap())
        .collect();
    let (contratos, _) = reparto(&dentro, &series, 0.1).unwrap();
    let p = parecidos(&dentro, &contratos, 0.25);
    assert_eq!(p[0], [(1, 1.0)]);
    assert_eq!(p[1], [(0, 1.0)]);
    assert!(p[2..].iter().all(Vec::is_empty), "{p:?}");
}

/// La orden que se llena no gana lo que dice la nota: se llena cuando el precio viene hacia ella. El caso que debe fallar: mirar
/// al que vende con las medidas del que compra.
#[test]
fn lo_que_cuesta_es_lo_que_la_nota_promete_y_la_orden_no_cumple() {
    // A favor de la medida 19 la orden que se llena gana 0,03 y en contra pierde 0,3; la nota promete 0,1
    let sabe = Aprendido::lee(&con_sitio(arbol(19, -0.3, 0.03), arbol(28, 0.0, 0.0))).unwrap();
    assert!(sabe.sabe_lo_que_cuesta());
    let mut m = quietos(1560);
    m[3].indice[1559] *= 1.01;
    m[4].precio[1559] *= 1.01;
    let d = sueltos();
    let (viejos, cerca) = parte(&d, &m).unwrap();
    let mira = |cuestan| {
        let cerca = |i: usize| cerca.get(i).cloned();
        d.notas_y_espera(&viejos, cerca, T, &sabe, cuestan)
            .unwrap()
            .1
    };
    let uno = 100.0 / 60f64.sqrt() * 15f64.sqrt();
    let (caro, barato) = ((0.1 - 0.03) * uno, (-0.1 + 0.3) * uno);
    let hay = mira(true);
    for (i, espera) in [(3, [caro, barato]), (4, [barato, caro])] {
        for (x, espera) in hay[i].cuesta.iter().zip(espera) {
            assert!((x - espera).abs() < 1e-5, "{i} {x} {espera}");
        }
    }
    assert!(mira(false)[3].cuesta.iter().all(|x| x.is_nan()));
}

/// Con doce puntos de coste no se entra por treinta; sabiendo que ahí comprar cuesta tres, sí. Y creyéndolo a medias, menos.
#[test]
fn de_lo_aprendido_se_cree_lo_que_diga_la_regla() {
    let d = sueltos();
    let holgado = |coste| Reparto {
        quita: 9.0,
        suyo: 9.0,
        en_uno: 4.0,
        inclina: 1.0,
        coste,
        ..juntos()
    };
    let notas = puntos(&con([(0, 60.0), (1, -60.0)]));
    let lleva = |coste, cuesta: [f64; 2]| {
        let mut espera = suben(&con([(0, 30.0), (1, -30.0)]));
        espera[0].cuesta = cuesta;
        let vista = Vista {
            notas: &notas,
            espera: &espera,
            ahora: &quieta(),
        };
        let p = d.decide(&vista, &[0.0; N], &[true; N], &holgado(coste));
        p.unwrap().pesos[0]
    };
    let siempre = lleva(0.0, [1.0, 50.0]);
    assert!(siempre > 0.0);
    // Se lleva lo que promete menos lo que cuesta: 30 − 12, y sabiéndolo, 30 − 3
    for (coste, veces) in [(0.0, 1.0), (0.5, 22.5 / 18.0), (1.0, 27.0 / 18.0)] {
        let p = lleva(coste, [1.0, 50.0]);
        assert!((p / siempre - veces).abs() < 0.01, "{coste} {p} {siempre}");
        // Del que no se sabe, lo de siempre
        assert_eq!(lleva(coste, [f64::NAN; 2]), siempre);
    }
    // Una orden que cobra por llenarse no cuenta como dinero gratis
    let gratis = lleva(1.0, [-90.0, 50.0]);
    assert!((gratis / siempre - 29.5 / 18.0).abs() < 0.01, "{gratis}");
    // Y donde de verdad cuesta más, se entra menos
    assert_eq!(lleva(1.0, [40.0, 1.0]), 0.0);
}
