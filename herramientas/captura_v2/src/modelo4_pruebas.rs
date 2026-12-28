use super::super::{decode, encode_bloques, reconstruir_linea};
use super::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Dado propio: el formato congelado no puede depender de la biblioteca de nadie.
struct Dado(u64);

impl Dado {
    fn tira(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn hasta(&mut self, n: u64) -> i64 {
        ((self.tira() >> 8) % n) as i64
    }

    fn una_de(&mut self, n: u64) -> bool {
        self.hasta(n) == 0
    }

    /// De cualquier tamaño y signo.
    fn raro(&mut self) -> i64 {
        let menos = self.hasta(64) as u32;
        self.tira() as i64 >> menos
    }
}

const TIPOS: [&str; 4] = ["bookTicker", "depth@100ms", "aggTrade", "markPrice@1s"];

#[derive(Default)]
struct Moneda {
    libro: [BTreeMap<i64, i64>; 2],
    precio: i64,
    u: i64,
    e: i64,
    a: i64,
}

/// Un mercado de mentira escrito como lo escribe la grabadora. Una línea de cada `locura` lleva algo
/// que la grabadora nunca haría.
fn mercado(semilla: u64, lineas: usize, locura: u64) -> Vec<u8> {
    let mut d = Dado(semilla.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut monedas: [Moneda; 3] = Default::default();
    let (mut mono, mut u, mut seq) = (5_000_000_000_000, 7_000_000_000, [0; 4]);
    let mut texto = Vec::new();
    for ing in 0..lineas as i64 {
        let cual = d.hasta(3) as usize;
        let tipo = [0, 0, 0, 0, 0, 0, 1, 1, 2, 3][d.hasta(10) as usize];
        mono += d.hasta(4) * d.hasta(20_000) * 100;
        u += d.hasta(300);
        let utc = (mono + 1_797_000_000_123_456_789) / 1_000_000;
        let shard = (cual + tipo) % 4;
        seq[shard] += 1;
        let m = &mut monedas[cual];
        m.precio = m.precio.max(10_000) + d.hasta(3) - 1;
        let (e, precio) = (utc - 4 - d.hasta(4), m.precio);
        let mut datos = match tipo {
            0 => Datos::BookTicker {
                u,
                b: precio,
                bq: 1 + d.hasta(900),
                a: precio + 1 + d.hasta(2),
                aq: 1 + d.hasta(900),
                t: e - d.hasta(3),
                e,
                db: 2,
                dbq: 3,
                da: 2,
                daq: 3,
            },
            1 => {
                let mut niveles = [Vec::new(), Vec::new()];
                for (l, trae) in niveles.iter_mut().enumerate() {
                    let mut cambia = BTreeMap::new();
                    for _ in 0..d.hasta(25) {
                        let hondo = d.hasta(6) * d.hasta(40);
                        let p = if l == 0 {
                            precio - hondo
                        } else {
                            precio + 1 + hondo
                        };
                        let q = d.hasta(4) * (1 + d.hasta(30));
                        let habia = m.libro[l].insert(p, q);
                        cambia.insert(p, if d.una_de(9) { habia.unwrap_or(q) } else { q });
                    }
                    trae.extend(cambia.iter().map(|(&p, &q)| Nivel { p, q, dp: 2, dq: 3 }));
                }
                let pu = std::mem::replace(&mut m.u, u);
                Datos::Depth {
                    e: m.e.max(e - 100) + 100,
                    t: e - d.hasta(3),
                    uu: pu + 1 + d.hasta(9),
                    u,
                    pu,
                    niveles,
                }
            }
            2 => {
                m.a += 1;
                let q = 1 + d.hasta(5000);
                Datos::Agg {
                    e,
                    a: m.a,
                    p: precio + d.hasta(2),
                    q,
                    nq: if d.una_de(20) { q / 2 } else { q },
                    f: m.a * 3,
                    l: m.a * 3 + d.hasta(3),
                    t: e - d.hasta(3),
                    m: d.una_de(2),
                    dp: 2,
                    dq: 3,
                    dnq: 3,
                }
            }
            _ => Datos::Mark {
                e,
                t: 1_797_000_000_000,
                v: [
                    precio,
                    precio + d.hasta(3),
                    precio + 1,
                    precio,
                    d.hasta(9) - 4,
                ],
                d: [2, 2, 2, 2, 8],
            },
        };
        m.e = e;
        let mut l = LineaTipada {
            stream: String::new(),
            simbolo: String::new(),
            ruta: String::new(),
            conn: shard as i64 * 10,
            generacion: (tipo == 1).then_some(1),
            ing,
            mono,
            utc,
            seq: seq[shard],
            shard: shard as i64,
            datos: Datos::Mark {
                e: 0,
                t: 0,
                v: [0; 5],
                d: [0; 5],
            },
        };
        std::mem::swap(&mut l.datos, &mut datos);
        let loca = locura > 0 && d.una_de(locura);
        if loca {
            enloquece(&mut l, &mut d);
        }
        let simbolo = ["AAAUSDT", "BBBUSDT", "CCCUSDT"][cual];
        let canal = CanalTabla::nuevo(
            format!("{}@{}", simbolo.to_lowercase(), TIPOS[tipo]),
            simbolo.to_string(),
            "public".to_string(),
        );
        texto.extend(reconstruir_linea(&canal, &l));
        if loca && d.una_de(9) {
            texto.push(b' ');
        }
        texto.push(b'\n');
    }
    texto
}

/// Cambia una o varias cosas por algo que la grabadora no escribiría.
fn enloquece(l: &mut LineaTipada, d: &mut Dado) {
    for _ in 0..1 + d.hasta(3) {
        match d.hasta(8) {
            0 => l.conn = d.raro(),
            1 => l.shard = d.raro(),
            2 => l.generacion = (!d.una_de(3)).then(|| d.raro()),
            3 => l.ing = d.raro(),
            4 => l.mono = d.raro() / 1000 * 100,
            5 => l.utc = d.raro(),
            6 => l.seq = d.raro(),
            _ => match &mut l.datos {
                Datos::BookTicker {
                    u,
                    b,
                    bq,
                    a,
                    aq,
                    t,
                    e,
                    db,
                    daq,
                    ..
                } => {
                    *[u, b, bq, a, aq, t, e][d.hasta(7) as usize] = d.raro();
                    *[db, daq][d.hasta(2) as usize] = d.hasta(24) as u8;
                }
                Datos::Depth {
                    e,
                    t,
                    uu,
                    u,
                    pu,
                    niveles,
                } => match d.hasta(3) {
                    0 => *[e, t, uu, u, pu][d.hasta(5) as usize] = d.raro(),
                    // Sin orden, repetidos, o lejísimos.
                    1 => niveles[d.hasta(2) as usize].reverse(),
                    _ => {
                        let n = Nivel {
                            p: d.raro(),
                            q: d.raro(),
                            dp: 7,
                            dq: 0,
                        };
                        niveles[d.hasta(2) as usize].push(n);
                    }
                },
                Datos::Agg {
                    e,
                    a,
                    p,
                    q,
                    nq,
                    f,
                    l,
                    t,
                    m,
                    dq,
                    ..
                } => {
                    *[e, a, p, q, nq, f, l, t][d.hasta(8) as usize] = d.raro();
                    (*m, *dq) = (!*m, d.hasta(200) as u8);
                }
                Datos::Mark {
                    e,
                    t,
                    v,
                    d: decimales,
                } => {
                    (*e, *t) = (d.raro(), d.raro());
                    v[d.hasta(5) as usize] = d.raro();
                    decimales[d.hasta(5) as usize] = d.hasta(20) as u8;
                }
            },
        }
    }
}

/// Lo escribe con el modelo 4, exige que vuelva idéntico y devuelve el archivo y las del respaldo.
fn vuelve(texto: &[u8], por_bloque: u64) -> (Vec<u8>, u64) {
    let (mut archivo, mut vuelta) = (Vec::new(), Vec::new());
    let ida = encode_bloques(texto, &mut archivo, por_bloque, 4).unwrap();
    let r = decode(&archivo[..], &mut vuelta).unwrap();
    assert!(
        vuelta == texto,
        "vuelve distinto con {por_bloque} por bloque"
    );
    assert_eq!(ida, r);
    (archivo, r.fallback_lines)
}

#[test]
fn lo_que_escribe_la_grabadora_vuelve_y_no_usa_el_respaldo() {
    let texto = mercado(1, 4000, 0);
    let (archivo, respaldo) = vuelve(&texto, 1500);
    assert_eq!(respaldo, 0);
    assert!(archivo.len() * 20 < texto.len(), "{} bytes", archivo.len());
}

#[test]
fn lo_que_la_grabadora_no_escribiria_tambien_vuelve() {
    for semilla in 0..40 {
        let mut texto = mercado(semilla, 150, 1 + semilla % 6);
        if semilla % 3 == 0 {
            texto.pop();
        }
        vuelve(&texto, [1, 7, 64, 1000][semilla as usize % 4]);
    }
}

/// Si esta huella cambia, las cintas ya escritas dejan de leerse. No se corrige el número: se deja
/// este modelo como está y se escribe otro con la versión siguiente.
#[test]
fn el_formato_esta_congelado() {
    let (archivo, _) = vuelve(&mercado(7, 3000, 40), 1024);
    let huella = Sha256::digest(&archivo);
    let huella: String = huella.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        huella,
        "1afc62c046cea301479878e41afb99dc7b2c6d4b00deb35d93491c92875b542b"
    );
}

/// El flujo de un bloque, sin su contenedor.
fn flujo() -> (Vec<u8>, Vec<CanalTabla>, usize) {
    let texto = mercado(3, 400, 25);
    let (mut e, mut tabla) = (Escritor::nuevo(512), Vec::<CanalTabla>::new());
    let mut n = 0;
    for l in texto.split(|b| *b == b'\n').filter_map(super::super::tipar) {
        let ch = tabla.iter().position(|c| c.nombre == l.stream);
        let ch = ch.unwrap_or_else(|| {
            tabla.push(CanalTabla::nuevo(
                l.stream.clone(),
                l.simbolo.clone(),
                l.ruta.clone(),
            ));
            tabla.len() - 1
        });
        if !e.tipada(ch as u32, &tabla, &l, true).unwrap() {
            e.respaldo();
        }
        n += 1;
    }
    (e.fin(), tabla, n)
}

fn lee(flujo: &[u8], tabla: &[CanalTabla], n: usize) -> io::Result<()> {
    let mut l = Lector::nuevo(flujo, tabla);
    for _ in 0..n {
        if let Some((ch, l, _)) = l.linea(tabla)? {
            reconstruir_linea(&tabla[ch], &l);
        }
    }
    Ok(())
}

/// Un archivo roto da un error o líneas sin sentido (que la huella del bloque delata), nunca un
/// pánico: quien llama es un programa que trabaja solo. En esta compilación los desbordes lo son.
#[test]
fn un_flujo_roto_no_entra_en_panico() {
    let (bueno, tabla, n) = flujo();
    lee(&bueno, &tabla, n).unwrap();
    let mut d = Dado(99);
    let mut errores = 0;
    for _ in 0..300 {
        let mut malo = bueno.clone();
        for _ in 0..1 + d.hasta(3) {
            let i = d.hasta(malo.len() as u64) as usize;
            malo[i] ^= 1 + d.hasta(255) as u8;
        }
        errores += usize::from(lee(&malo, &tabla, n).is_err());
    }
    assert!(errores > 100, "sólo {errores} errores");
    assert!(lee(&bueno[..bueno.len() / 2], &tabla, n).is_err());
    assert!(lee(&[], &tabla, n).is_err());
}

#[test]
fn los_numeros_vuelven() {
    let mut d = Dado(5);
    let mut v = vec![0, 1, -1, i64::MAX, i64::MIN];
    v.extend((0..63).flat_map(|b| [1 << b, (1 << b) - 1, -(1 << b)]));
    v.extend((0..3000).map(|_| d.raro()));
    // Escribe si `c` es quien escribe, y si no lee: en los dos casos devuelve lo que hay.
    fn pasa<C: Cod>(c: &mut C, v: &[i64]) -> Vec<(i64, u64, u8)> {
        let mut entero = Entero::<2, 6>::nuevo(12, 3, 4);
        let mut numero = Numero::<1, 4>::nuevo(12, 2, 9, 1000);
        let mut byte = Byte::<2, 5>::nuevo(10);
        let (mut votos, mut antes) = (Votos::nuevos(), 0);
        let mut r = Vec::new();
        for (i, &x) in v.iter().enumerate() {
            let a = entero.cod(c, x, &[1, antes], i % 3);
            votos.vacia().pon(antes, 5000);
            let b = numero.cod(c, x as u64, &[antes >> 50], i % 2, &mut votos);
            let z = byte.cod(c, x as u8, &[1, antes & 7]);
            antes = b;
            r.push((a, b, z));
        }
        r
    }
    let mut e = Escribe::nuevo();
    let escrito = pasa(&mut e, &v);
    let flujo = e.fin();
    let leido = pasa(&mut Lee::nuevo(&flujo), &vec![0; v.len()]);
    assert_eq!(escrito, leido);
    assert!(
        v.iter()
            .zip(&leido)
            .all(|(x, l)| (*x, *x as u64, *x as u8) == *l)
    );
}
