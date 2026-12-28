//! Modelo 4 de las cintas TGLL0002. El contenedor es el de siempre; cambia lo que hay dentro del
//! flujo aritmético de cada bloque, que ocupa alrededor de una quinta parte menos que con el 3.
//!
//! Gana porque sabe cómo escribe la grabadora:
//!
//! - `seq` va por shard, no por conexión: casi nunca hay que escribirlo.
//! - Las puntas (bookTicker) esperan 75 ms antes de escribirse y lo demás no: son dos relojes, y
//!   cada línea se mide contra el suyo.
//! - Entre el reloj de llegada y la hora hay un desfase fijo. Vive en un intervalo que cada línea
//!   estrecha, así que la hora sale sola.
//! - El libro de cada símbolo llega cada 100 ms de la bolsa, y su E se predice con el anterior.
//! - `u` es un solo contador para todos los símbolos: el de una línea cae entre los ya vistos justo
//!   antes y justo después de su hora.
//! - De una punta cambia el precio o la cantidad de un lado: si no fue el primero, fue el otro. Y el
//!   libro que ya está escrito va por delante de ella.
//! - Qué niveles cambian se pregunta uno a uno desde la punta, con la historia de cada nivel.
//! - Los tamaños se repiten: los últimos cambios del símbolo votan por el siguiente.
//!
//! [`Modelo::linea`] escribe o lee según el [`Cod`] que reciba. De la fila sólo puede usar lo que
//! ya ha pasado por él.

#[path = "mezcla.rs"]
mod mezcla;

use super::{CanalTabla, Datos, LineaTipada, MONO_PASO, Nivel, corrupto, tipo_de_stream};
use mezcla::{Byte, CLASES, Cod, Entero, Escribe, Lee, Numero, Si, Votos, bl, clase as cl, junta};
use std::{collections::HashMap, io};

const PUNTA: u8 = 1;
const LIBRO: u8 = 2;
const TRATO: u8 = 3;
const MARCA: u8 = 4;

/// Lo que esperan las puntas antes de escribirse (`TICKER_WAIT`), en pasos de 100 ns.
const ESPERA: i64 = 750_000;
const PASOS_MS: i64 = 10_000;
const NS_MS: i64 = 1_000_000;
/// Cada cuánto manda la bolsa el libro de un símbolo.
const LIBRO_MS: i64 = 100;
/// Hasta qué nivel se pregunta uno a uno; más lejos se va a saltos.
const CERCA: usize = 1500;
/// Más niveles que éstos en un lado sólo salen de un archivo roto.
const NIVELES_MAX: usize = 1 << 16;
/// Los tamaños que votan: los últimos cambios del símbolo.
const ULTIMOS: usize = 48;

// ---------- La fila ----------

/// Una línea sin su texto. Los precios de un lado van con signo menos en las compras, para que
/// alejarse de la punta sea siempre crecer.
#[derive(Default)]
struct Fila {
    ch: u8,
    lf: bool,
    conn: i64,
    shard: i64,
    /// 0 es null y g + 1 es g.
    generacion: i64,
    ingest: i64,
    /// Llegada, en pasos de 100 ns.
    llega: i64,
    utc: i64,
    seq: i64,
    e: i64,
    t: i64,
    u: i64,
    primera_u: i64,
    u_antes: i64,
    precio: [i64; 2],
    cantidad: [i64; 2],
    /// Compras y ventas, de la punta hacia fuera: distancia y cantidad.
    niveles: [Vec<(i64, i64)>; 2],
    /// a, f, l, p, q, nq.
    trato: [i64; 6],
    vende: bool,
    /// p, ap, P, i, r.
    marca: [i64; 5],
    /// Los decimales de cada número, en el orden de la línea.
    decimales: Vec<u8>,
}

/// Con esto ninguna resta desborda. Lo que no cabe va al respaldo.
fn cabe(v: i64) -> bool {
    v.unsigned_abs() < 1 << 60
}

impl Fila {
    /// Pasa una línea a fila. `false` si este modelo no la puede devolver igual.
    fn de(&mut self, ch: u32, l: &LineaTipada, lf: bool) -> bool {
        let Ok(ch) = u8::try_from(ch) else {
            return false;
        };
        self.ch = ch;
        self.lf = lf;
        self.conn = l.conn;
        self.shard = l.shard;
        self.generacion = l.generacion.map_or(0, |g| g.saturating_add(1));
        self.ingest = l.ing;
        self.llega = l.mono / MONO_PASO;
        self.utc = l.utc;
        self.seq = l.seq;
        self.decimales.clear();
        let sobre = [
            l.conn,
            l.shard,
            self.generacion,
            l.ing,
            l.mono,
            l.utc,
            l.seq,
        ];
        let bien = match &l.datos {
            &Datos::BookTicker {
                u,
                b,
                bq,
                a,
                aq,
                t,
                e,
                db,
                dbq,
                da,
                daq,
            } => {
                (self.e, self.t, self.u) = (e, t, u);
                self.precio = [-b, a];
                self.cantidad = [bq, aq];
                self.decimales.extend([db, dbq, da, daq]);
                [e, t, u, b, bq, a, aq].into_iter().all(cabe)
            }
            Datos::Depth {
                e,
                t,
                uu,
                u,
                pu,
                niveles,
            } => {
                (self.e, self.t, self.u) = (*e, *t, *u);
                (self.primera_u, self.u_antes) = (*uu, *pu);
                let mut bien = [*e, *t, *u, *uu, *pu].into_iter().all(cabe);
                for (lado, de) in niveles.iter().enumerate() {
                    let v = &mut self.niveles[lado];
                    v.clear();
                    v.extend(de.iter().map(|n| (if lado == 0 { -n.p } else { n.p }, n.q)));
                    self.decimales.extend(de.iter().flat_map(|n| [n.dp, n.dq]));
                    // La bolsa los manda de menor a mayor precio y sin repetir.
                    if lado == 0 {
                        v.reverse();
                    }
                    bien &= v.len() <= NIVELES_MAX
                        && v.iter().all(|&(d, q)| cabe(d) && cabe(q) && q >= 0)
                        && v.windows(2).all(|x| x[0].0 < x[1].0);
                }
                bien
            }
            &Datos::Agg {
                e,
                a,
                p,
                q,
                nq,
                f,
                l,
                t,
                m,
                dp,
                dq,
                dnq,
            } => {
                (self.e, self.t, self.vende) = (e, t, m);
                self.trato = [a, f, l, p, q, nq];
                self.decimales.extend([dp, dq, dnq]);
                cabe(e) && cabe(t) && self.trato.into_iter().all(cabe)
            }
            Datos::Mark { e, t, v, d } => {
                (self.e, self.t, self.marca) = (*e, *t, *v);
                self.decimales.extend(d);
                cabe(*e) && cabe(*t) && v.iter().all(|&x| cabe(x))
            }
        };
        bien && sobre.into_iter().all(cabe)
    }

    /// La línea, con los nombres de su canal.
    fn a_linea(&self, tipo: u8, canal: &CanalTabla) -> io::Result<LineaTipada> {
        let mut d = self.decimales.iter().copied();
        let mut dec = || d.next().unwrap_or(0);
        let datos = match tipo {
            PUNTA => Datos::BookTicker {
                u: self.u,
                b: self.precio[0].wrapping_neg(),
                bq: self.cantidad[0],
                a: self.precio[1],
                aq: self.cantidad[1],
                t: self.t,
                e: self.e,
                db: dec(),
                dbq: dec(),
                da: dec(),
                daq: dec(),
            },
            LIBRO => {
                let mut lado = |l: usize| {
                    let de = |&(d, q): &(i64, i64)| Nivel {
                        p: if l == 0 { d.wrapping_neg() } else { d },
                        q,
                        dp: dec(),
                        dq: dec(),
                    };
                    if l == 0 {
                        self.niveles[0].iter().rev().map(de).collect()
                    } else {
                        self.niveles[1].iter().map(de).collect::<Vec<_>>()
                    }
                };
                Datos::Depth {
                    e: self.e,
                    t: self.t,
                    uu: self.primera_u,
                    u: self.u,
                    pu: self.u_antes,
                    niveles: [lado(0), lado(1)],
                }
            }
            TRATO => {
                let [a, f, l, p, q, nq] = self.trato;
                Datos::Agg {
                    e: self.e,
                    a,
                    p,
                    q,
                    nq,
                    f,
                    l,
                    t: self.t,
                    m: self.vende,
                    dp: dec(),
                    dq: dec(),
                    dnq: dec(),
                }
            }
            _ => Datos::Mark {
                e: self.e,
                t: self.t,
                v: self.marca,
                d: [dec(), dec(), dec(), dec(), dec()],
            },
        };
        let mono = self.llega.checked_mul(MONO_PASO);
        Ok(LineaTipada {
            stream: canal.nombre.clone(),
            simbolo: canal.simbolo.clone(),
            ruta: canal.ruta.clone(),
            conn: self.conn,
            generacion: (self.generacion > 0).then(|| self.generacion - 1),
            ing: self.ingest,
            mono: mono.ok_or_else(|| corrupto("reloj de llegada fuera de rango"))?,
            utc: self.utc,
            seq: self.seq,
            shard: self.shard,
            datos,
        })
    }
}

// ---------- Lo que se sabe de cada canal y de cada símbolo ----------

#[derive(Default)]
struct Canal {
    tipo: u8,
    simbolo: usize,
    visto: bool,
    conn: i64,
    shard: i64,
    generacion: i64,
    llega: i64,
    e: i64,
    /// Lo que tardó su última E en llegar, en ms.
    tarda: i64,
    /// Su último E - T.
    et: i64,
    t: i64,
    u: i64,
    decimales: [u8; 5],
    /// Tratos: último a, último l, operaciones que juntó, su cantidad y si vendía.
    a: i64,
    l: i64,
    juntas: i64,
    cantidad: i64,
    vende: bool,
    marca: [i64; 5],
}

/// Un nivel del libro.
#[derive(Clone, Copy, Default)]
struct Fijo {
    d: i64,
    q: i64,
    /// La cantidad que tenía antes de la de ahora.
    antes: i64,
    /// En qué mensaje cambió por última vez.
    visto: u32,
    /// Un bit por mensaje, con el uno en los que lo cambiaron.
    historia: u32,
    /// Un bit por cambio, con el uno en los que volvió a la cantidad de antes.
    vueltas: u32,
}

/// Un lado del libro. La punta está al final de `v`: es lo que más se mueve.
#[derive(Default)]
struct Lado {
    v: Vec<Fijo>,
    mensajes: u32,
    /// Cuántos niveles trajo el último mensaje, el anterior, y cuántos eran nuevos.
    trajo: i64,
    trajo_antes: i64,
    nuevos: i64,
    ultimo_cambio: i64,
}

impl Lado {
    /// Posición del nivel a esa distancia, si está, o dónde iría.
    fn busca(&self, d: i64) -> Result<usize, usize> {
        let p = self.v.partition_point(|n| n.d > d);
        if self.v.get(p).is_some_and(|n| n.d == d) {
            Ok(p)
        } else {
            Err(p)
        }
    }
}

struct Simbolo {
    lados: [Lado; 2],
    /// La última punta escrita, si hay.
    hay_punta: bool,
    precio: [i64; 2],
    cantidad: [i64; 2],
    cambio: [i64; 2],
    /// u y E del último libro escrito.
    libro_u: i64,
    libro_e: i64,
    trato: [i64; 2],
    /// Los últimos cambios de tamaño, en círculo.
    ultimos: [u64; ULTIMOS],
    toca: usize,
}

impl Simbolo {
    fn nuevo() -> Self {
        Simbolo {
            lados: Default::default(),
            hay_punta: false,
            precio: [0; 2],
            cantidad: [0; 2],
            cambio: [0; 2],
            libro_u: 0,
            libro_e: 0,
            trato: [0; 2],
            ultimos: [0; ULTIMOS],
            toca: 0,
        }
    }

    fn apunta(&mut self, lado: usize, cambio: i64) {
        if cambio != 0 {
            self.ultimos[self.toca] = cambio.unsigned_abs();
            self.toca = (self.toca + 1) % ULTIMOS;
            self.lados[lado].ultimo_cambio = cambio;
        }
    }

    /// Votan los últimos cambios, y el último pesa más.
    fn votan<'v>(&self, v: &'v mut Votos) -> &'v mut Votos {
        v.vacia();
        for j in 0..ULTIMOS {
            let x = self.ultimos[(self.toca + ULTIMOS - 1 - j) % ULTIMOS];
            if x == 0 {
                break;
            }
            v.pon(x, 131_072 / (2 * j as i32 + 3));
        }
        v
    }
}

/// Los `u` vistos en cada milisegundo de la bolsa: el menor y el mayor.
struct Contador {
    v: Vec<(i64, i64, i64)>,
}

const MS_GUARDADOS: i64 = 4096;

/// Lo que se sabe de `u` antes de leerlo.
struct Entre {
    /// El mayor visto antes de esa hora, y hace cuántos ms.
    antes: i64,
    hace: i64,
    /// Lo que cabe entre él (o `minimo`) y el menor visto después; 0 si no se sabe.
    hueco: i64,
    faltan: i64,
    /// Lo visto en ese mismo milisegundo.
    ahora: Option<(i64, i64)>,
    desde: i64,
    /// Por dónde iría si avanzara a ritmo fijo, contado desde `desde`.
    iria: i64,
}

impl Contador {
    fn nuevo() -> Self {
        Contador {
            v: vec![(-1, 0, 0); MS_GUARDADOS as usize],
        }
    }

    fn en(&self, t: i64) -> Option<(i64, i64)> {
        let (ms, menor, mayor) = self.v[t.rem_euclid(MS_GUARDADOS) as usize];
        (ms == t).then_some((menor, mayor))
    }

    fn pon(&mut self, t: i64, u: i64) {
        let (a, b) = self.en(t).unwrap_or((u, u));
        self.v[t.rem_euclid(MS_GUARDADOS) as usize] = (t, a.min(u), b.max(u));
    }

    fn entre(&self, t: i64, minimo: i64) -> Entre {
        let (hace, antes) = (1..400)
            .find_map(|k| Some((k, self.en(t.wrapping_sub(k))?.1)))
            .unwrap_or((400, 0));
        let (faltan, luego) = (1..150)
            .find_map(|k| Some((k, self.en(t.wrapping_add(k))?.0)))
            .unwrap_or((150, 0));
        let desde = antes.max(minimo);
        let hueco = if luego > desde {
            luego.wrapping_sub(desde)
        } else {
            0
        };
        // Sin nada después, unos 60 por ms.
        let iria = if hueco > 0 {
            (i128::from(hueco) * i128::from(hace) / i128::from(hace + faltan)) as i64
        } else {
            hace * 60
        };
        Entre {
            antes,
            hace,
            hueco,
            faltan,
            ahora: self.en(t),
            desde,
            iria,
        }
    }
}

// ---------- Columnas ----------

/// Canal, conexión, relojes: lo que lleva toda línea.
struct Sobre {
    tipada: Si<2, 5>,
    normal: Si<2, 5>,
    canal: Byte<9, 19>,
    conn: Si<5, 11>,
    otra_conn: Byte<3, 7>,
    llega_punta: Entero<7, 16>,
    llega_otra: Entero<7, 16>,
    utc: Entero<2, 6>,
    e: Entero<6, 14>,
    et: Entero<5, 12>,
    // De la línea anterior, y de la última de cada reloj: 0 las puntas y 1 lo demás.
    anteriores: [u64; 3],
    era_normal: bool,
    ingest: i64,
    reloj: usize,
    ultimo: [u64; 2],
    penultimo_otra: u64,
    /// Qué punta se escribió antes de la última de cada canal.
    tras: [u64; 256],
    seguidas: u64,
    hora: [i64; 2],
    paso: [i64; 2],
    paso_antes: i64,
    /// Por shard.
    seq: [i64; 64],
    ultima_conn: [i64; 64],
    conocidas: Vec<i64>,
    /// Entre qué dos valores está el desfase de los relojes, en ns.
    desfase: Option<(i64, i64)>,
    lineas: u64,
    /// El libro que toca, y en qué ms del reloj de llegada.
    toca: u64,
    toca_ms: i64,
    /// Último E de una punta y último E - T de cada tipo.
    e_punta: i64,
    ets: [i64; 5],
}

struct Puntas {
    u: Entero<8, 18>,
    precio: Si<6, 13>,
    salto: Entero<4, 10>,
    del_libro: Si<6, 13>,
    igual: Si<6, 13>,
    sube: Si<6, 13>,
    cambio: Numero<5, 12>,
    nueva: Numero<5, 12>,
}

struct Libros {
    sigue: Si<2, 5>,
    primera: Entero<5, 12>,
    u: Entero<6, 14>,
    trae: Numero<5, 12>,
    trae_nuevos: Numero<5, 12>,
    hay_nuevo: Si<6, 13>,
    donde: Numero<4, 10>,
    cambia: Si<8, 17>,
    lejos_esta: Si<3, 7>,
    lejos_salto: Numero<4, 10>,
    lejos_precio: Entero<3, 8>,
    cero: Si<7, 15>,
    vuelve: Si<6, 13>,
    igual: Si<6, 13>,
    sube: Si<5, 11>,
    cambio: Numero<5, 12>,
    nueva: Numero<5, 12>,
    /// Los niveles de la línea en curso: distancia, cantidad y, si ya estaba, su posición.
    trae_ahora: Vec<(i64, i64, Option<usize>)>,
}

struct Tratos {
    ids: Entero<3, 8>,
    precio: Entero<4, 10>,
    vende: Si<2, 5>,
    cantidad: Numero<4, 10>,
    toda: Si<1, 3>,
}

struct Marcas {
    igual: Si<3, 7>,
    valor: Entero<3, 8>,
}

pub(super) struct Modelo {
    canales: Vec<Canal>,
    simbolos: Vec<Simbolo>,
    por_nombre: HashMap<String, usize>,
    contador: Contador,
    votos: Votos,
    /// Lo que casi nunca hace falta escribir.
    raro: Entero<1, 4>,
    sobre: Sobre,
    puntas: Puntas,
    libros: Libros,
    tratos: Tratos,
    marcas: Marcas,
}

/// Un archivo que no cuadra.
type Roto = &'static str;

/// Un valor corto y con signo, como contexto.
fn corto(v: i64, hasta: i64) -> u64 {
    v.clamp(-hasta, hasta) as u64
}

impl Modelo {
    /// `menos`: a cuántas veces la mitad se quedan las tablas.
    fn nuevo(menos: u8) -> Self {
        let bits = |b: u32| b.saturating_sub(u32::from(menos)).max(8);
        Modelo {
            canales: Vec::new(),
            simbolos: Vec::new(),
            por_nombre: HashMap::new(),
            contador: Contador::nuevo(),
            votos: Votos::nuevos(),
            raro: Entero::nuevo(bits(11), 1, 64),
            sobre: Sobre {
                tipada: Si::nuevo(2, 1, 250),
                normal: Si::nuevo(2, 1, 250),
                canal: Byte::nuevo(bits(17)),
                conn: Si::nuevo(bits(13), 2, 250),
                otra_conn: Byte::nuevo(bits(11)),
                llega_punta: Entero::nuevo(bits(17), 4, 7),
                llega_otra: Entero::nuevo(bits(16), 20, 7),
                utc: Entero::nuevo(bits(9), 1, 3),
                e: Entero::nuevo(bits(15), 5, 6),
                et: Entero::nuevo(bits(15), 5, 8),
                anteriores: [0; 3],
                era_normal: false,
                ingest: 0,
                reloj: 0,
                ultimo: [0; 2],
                penultimo_otra: 0,
                tras: [0; 256],
                seguidas: 0,
                hora: [0; 2],
                paso: [0; 2],
                paso_antes: 0,
                seq: [0; 64],
                ultima_conn: [0; 64],
                conocidas: Vec::new(),
                desfase: None,
                lineas: 0,
                toca: 0,
                toca_ms: 0,
                e_punta: 0,
                ets: [0; 5],
            },
            puntas: Puntas {
                u: Entero::nuevo(bits(18), 16, 6),
                precio: Si::nuevo(bits(15), 4, 1000),
                salto: Entero::nuevo(bits(13), 2, 6),
                del_libro: Si::nuevo(bits(15), 4, 1000),
                igual: Si::nuevo(bits(15), 8, 1000),
                sube: Si::nuevo(bits(15), 2, 1000),
                cambio: Numero::nuevo(bits(19), CLASES, 64, 1023),
                nueva: Numero::nuevo(bits(16), CLASES, 64, 1023),
            },
            libros: Libros {
                sigue: Si::nuevo(2, 1, 1000),
                primera: Entero::nuevo(bits(16), 1, 6),
                u: Entero::nuevo(bits(16), 1, 6),
                trae: Numero::nuevo(bits(15), 2, 8, 1000),
                trae_nuevos: Numero::nuevo(bits(15), 2, 8, 1000),
                hay_nuevo: Si::nuevo(bits(15), 16, 250),
                donde: Numero::nuevo(bits(15), 2, 8, 1000),
                cambia: Si::nuevo(bits(15), 32, 1000),
                lejos_esta: Si::nuevo(bits(11), 1, 250),
                lejos_salto: Numero::nuevo(bits(15), 1, 6, 1000),
                lejos_precio: Entero::nuevo(bits(15), 1, 6),
                cero: Si::nuevo(bits(15), 8, 1000),
                vuelve: Si::nuevo(bits(15), 2, 1000),
                igual: Si::nuevo(bits(15), 8, 1000),
                sube: Si::nuevo(bits(15), 4, 1000),
                cambio: Numero::nuevo(bits(19), CLASES, 64, 1023),
                nueva: Numero::nuevo(bits(17), CLASES, 64, 1023),
                trae_ahora: Vec::new(),
            },
            tratos: Tratos {
                ids: Entero::nuevo(bits(13), 3, 6),
                precio: Entero::nuevo(bits(13), 1, 6),
                vende: Si::nuevo(bits(9), 1, 250),
                cantidad: Numero::nuevo(bits(16), CLASES, 64, 1000),
                toda: Si::nuevo(1, 1, 250),
            },
            marcas: Marcas {
                igual: Si::nuevo(bits(11), 6, 250),
                valor: Entero::nuevo(bits(15), 6, 5),
            },
        }
    }

    /// Los canales se dan de alta en el orden de la tabla del bloque.
    fn alta(&mut self, c: &CanalTabla) {
        let n = self.simbolos.len();
        let simbolo = *self.por_nombre.entry(c.simbolo.clone()).or_insert(n);
        if simbolo == n {
            self.simbolos.push(Simbolo::nuevo());
        }
        self.canales.push(Canal {
            tipo: tipo_de_stream(&c.nombre).unwrap_or(0) as u8,
            simbolo,
            ..Default::default()
        });
    }

    fn tipada<C: Cod>(&mut self, c: &mut C, y: bool) -> bool {
        let ctx = [0, self.sobre.reloj as u64];
        self.sobre.tipada.cod(c, y, &ctx, (0, 0))
    }

    fn raro<C: Cod>(&mut self, c: &mut C, v: i64, antes: i64, que: u64) -> i64 {
        antes.wrapping_add(self.raro.cod(c, v.wrapping_sub(antes), &[que], 0))
    }

    /// Una línea tipada entera.
    fn linea<C: Cod>(&mut self, c: &mut C, f: &mut Fila) -> Result<(), Roto> {
        self.canal(c, f)?;
        let i = f.ch as usize;
        let normal = self.normal(c, f, i);
        self.conexion(c, f, i);
        let (paso, misma) = self.llegada(c, f, i);
        self.hora(c, f);
        let tipo = self.canales[i].tipo;
        if tipo != MARCA {
            self.bolsa(c, f, i, paso, misma);
        }
        match tipo {
            PUNTA => self.punta(c, f, i, paso, misma),
            LIBRO => self.libro(c, f, i)?,
            TRATO => self.trato(c, f, i),
            MARCA => self.marca(c, f, i),
            _ => return Err("canal de un tipo desconocido"),
        }
        self.decimales(c, f, i, normal);
        self.cierra(f, i);
        Ok(())
    }

    fn canal<C: Cod>(&mut self, c: &mut C, f: &mut Fila) -> Result<(), Roto> {
        let s = &mut self.sobre;
        s.lineas += 1;
        let [a, b, z] = s.anteriores;
        let ([punta, otra], reloj) = (s.ultimo, s.reloj as u64);
        // Cuánto lleva de retraso el libro que toca.
        let tarde = corto((s.hora[1] / PASOS_MS).wrapping_sub(s.toca_ms), 20);
        let ctx = [
            a,
            junta(a, b),
            junta(junta(a, b), z),
            junta(punta, otra),
            junta(junta(s.toca, tarde), reloj),
            junta(junta(s.toca, a), tarde.wrapping_add(20) / 2),
            junta(junta(a, s.seguidas.min(20)), bl(s.paso[0])),
            junta(junta(otra, s.penultimo_otra), reloj),
            junta(junta(punta, s.tras[punta as usize & 255]), reloj),
        ];
        f.ch = s.canal.cod(c, f.ch, &ctx);
        if usize::from(f.ch) >= self.canales.len() {
            return Err("canal que no está en la tabla");
        }
        Ok(())
    }

    /// Lo que casi nunca cambia, en una sola pregunta.
    fn normal<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize) -> bool {
        let casilla = |shard: i64| shard as usize & 63;
        let k = &self.canales[i];
        let (visto, shard, generacion) = (k.visto, k.shard, k.generacion);
        let ingest = self.sobre.ingest.wrapping_add(1);
        let seq = self.sobre.seq[casilla(shard)].wrapping_add(1);
        let normal = visto
            && f.lf
            && f.shard == shard
            && f.generacion == generacion
            && f.ingest == ingest
            && f.seq == seq
            && self.esperados(f, i).eq(f.decimales.iter().copied());
        let ctx = [u64::from(self.sobre.era_normal), u64::from(visto)];
        let normal = self.sobre.normal.cod(c, normal, &ctx, (0, 0));
        self.sobre.era_normal = normal;
        if normal {
            (f.lf, f.shard, f.generacion) = (true, shard, generacion);
            (f.ingest, f.seq) = (ingest, seq);
        } else {
            f.lf = self.raro(c, i64::from(f.lf), 1, 0) != 0;
            f.shard = self.raro(c, f.shard, shard, 1);
            f.generacion = self.raro(c, f.generacion, generacion, 2);
            f.ingest = self.raro(c, f.ingest, ingest, 3);
            let seq = self.sobre.seq[casilla(f.shard)].wrapping_add(1);
            f.seq = self.raro(c, f.seq, seq, 4);
        }
        self.sobre.ingest = f.ingest;
        self.sobre.seq[casilla(f.shard)] = f.seq;
        normal
    }

    /// Los decimales que tendría la línea si fueran los de siempre en su canal.
    fn esperados(&self, f: &Fila, i: usize) -> impl Iterator<Item = u8> + use<> {
        let k = &self.canales[i];
        let (d, compras) = (k.decimales, 2 * f.niveles[0].len());
        let (cuantos, libro) = match k.tipo {
            PUNTA => (4, false),
            LIBRO => (compras + 2 * f.niveles[1].len(), true),
            TRATO => (3, false),
            _ => (5, false),
        };
        (0..cuantos).map(move |j| match libro {
            false => d[j],
            true => d[j % 2 + 2 * usize::from(j >= compras)],
        })
    }

    /// Van al final: hasta entonces no se sabe cuántos niveles trae un libro.
    fn decimales<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize, normal: bool) {
        let compras = 2 * f.niveles[0].len();
        let esperados = self.esperados(f, i);
        if normal {
            f.decimales.clear();
            f.decimales.extend(esperados);
            return;
        }
        let esperados: Vec<u8> = esperados.collect();
        let iguales = self.raro(c, i64::from(f.decimales == esperados), 0, 5) != 0;
        f.decimales.resize(esperados.len(), 0);
        if iguales {
            f.decimales = esperados;
            return;
        }
        for j in 0..esperados.len() {
            let libro = self.canales[i].tipo == LIBRO;
            let k = if libro {
                j % 2 + 2 * usize::from(j >= compras)
            } else {
                j
            };
            let antes = i64::from(self.canales[i].decimales[k]);
            f.decimales[j] = self.raro(c, i64::from(f.decimales[j]), antes, 6 + k as u64) as u8;
            self.canales[i].decimales[k] = f.decimales[j];
        }
    }

    /// La conexión del canal, la última del shard o cualquier otra.
    fn conexion<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize) {
        let s = &mut self.sobre;
        let k = &self.canales[i];
        let ultima = &mut s.ultima_conn[f.shard as usize & 63];
        let (ch, tipo) = (i as u64, u64::from(k.tipo));
        let coinciden = u64::from(k.conn == *ultima);
        let ctx = [
            ch,
            junta(tipo, coinciden),
            junta(k.conn as u64, coinciden),
            junta(ch, u64::from(s.anteriores[0] == ch) + 2 * coinciden),
            junta(*ultima as u64, tipo),
        ];
        if s.conn.cod(c, f.conn == k.conn, &ctx, (0, 0)) {
            f.conn = k.conn;
        } else if coinciden == 0 && s.conn.cod(c, f.conn == *ultima, &[1000; 5], (1, 0)) {
            f.conn = *ultima;
        } else {
            let cual = s.conocidas.iter().position(|x| *x == f.conn);
            let cual = cual.map_or(u8::MAX, |x| x as u8);
            let ctx = [ch, junta(ch, k.conn as u64), 7];
            let cual = s.otra_conn.cod(c, cual, &ctx);
            f.conn = match s.conocidas.get(usize::from(cual)) {
                Some(&x) => x,
                None => {
                    let x = self.raro.cod(c, f.conn, &[20], 0);
                    // La 255 queda para decir que es otra.
                    if s.conocidas.len() < 255 {
                        s.conocidas.push(x);
                    }
                    x
                }
            };
        }
        *ultima = f.conn;
    }

    /// Llegada, contra el reloj de su clase. Devuelve lo que avanzó y si repite canal.
    fn llegada<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize) -> (i64, bool) {
        let s = &mut self.sobre;
        let k = &self.canales[i];
        let (ch, tipo) = (i as u64, u64::from(k.tipo));
        let r = usize::from(k.tipo != PUNTA);
        let [punta, otra] = s.hora;
        let (hora, paso) = (s.hora[r], s.paso[r]);
        let misma = s.ultimo[r] == ch;
        let kk = u64::from(misma) * 2 + u64::from(s.reloj == r);
        let v = f.llega.wrapping_sub(hora);
        let v = if r == 0 {
            // Cuánto les falta a las puntas para alcanzar a lo demás.
            let atras = cl(otra.wrapping_sub(ESPERA).wrapping_sub(punta));
            let suya = cl(punta.wrapping_sub(k.llega));
            let ctx = [
                junta(cl(paso), kk),
                junta(ch, kk),
                junta(atras, kk),
                junta(s.seguidas.min(30), kk),
                junta(suya, kk),
                junta(junta(cl(paso), cl(s.paso_antes)), kk),
                junta(junta(atras, suya), kk),
            ];
            s.llega_punta.cod(c, v, &ctx, kk as usize)
        } else {
            let kk = tipo * 4 + kk;
            let falta = if k.tipo == LIBRO {
                let e = k.e.wrapping_add(LIBRO_MS).wrapping_add(k.tarda);
                cl(e.wrapping_mul(PASOS_MS).wrapping_sub(otra))
            } else {
                0
            };
            let ctx = [
                junta(cl(paso), kk),
                ch,
                junta(falta, kk),
                junta(falta, cl(paso)),
                junta(s.ultimo[1], ch),
                junta(cl(punta.wrapping_add(ESPERA).wrapping_sub(otra)), kk),
                junta(falta, ch),
            ];
            s.llega_otra.cod(c, v, &ctx, kk as usize)
        };
        f.llega = hora.wrapping_add(v);
        if r == 0 {
            s.seguidas = if misma { s.seguidas + 1 } else { 0 };
            s.paso_antes = paso;
        }
        (s.hora[r], s.paso[r]) = (f.llega, v);
        (v, misma)
    }

    /// La hora del PC. `utc` es el entero de (llegada + desfase) / 1 ms, y cada línea dice entre
    /// qué dos valores está el desfase.
    fn hora<C: Cod>(&mut self, c: &mut C, f: &mut Fila) {
        let s = &mut self.sobre;
        let mono = f.llega.wrapping_mul(MONO_PASO);
        let (a, b) = s.desfase.unwrap_or((0, NS_MS - 1));
        let ancho = b.wrapping_sub(a);
        let x = mono.wrapping_add(a.wrapping_add(ancho / 2));
        let (ms, resto) = (x.div_euclid(NS_MS), x.rem_euclid(NS_MS));
        let duda = (resto.min(NS_MS - resto) / 200).min(40) as u64;
        let ctx = [duda * 2 + u64::from(resto > NS_MS / 2), bl(ancho)];
        let v = s.utc.cod(c, f.utc.wrapping_sub(ms), &ctx, 0);
        f.utc = ms.wrapping_add(v);
        let desde = f.utc.wrapping_mul(NS_MS).wrapping_sub(mono);
        let hasta = desde.wrapping_add(NS_MS - 1);
        let (mut a, mut b) = match s.desfase {
            Some((a, b)) if a.max(desde) <= b.min(hasta) => (a.max(desde), b.min(hasta)),
            // El reloj del PC se ha corrido un poco: se sigue desde el borde que ha pasado.
            Some((_, b)) if v.abs() == 1 && desde > b => (desde, desde.wrapping_add(1000)),
            Some(_) if v.abs() == 1 => (hasta.wrapping_sub(1000), hasta),
            _ => (desde, hasta),
        };
        // Windows ajusta el reloj poco a poco: el intervalo se afloja.
        if s.lineas.is_multiple_of(256) {
            (a, b) = (a.wrapping_sub(20), b.wrapping_add(20));
        }
        s.desfase = Some((a, b));
    }

    /// E y T, las horas de la bolsa.
    fn bolsa<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize, paso: i64, misma: bool) {
        let s = &mut self.sobre;
        let k = &self.canales[i];
        let (ch, tipo, clase) = (i as u64, u64::from(k.tipo), usize::from(k.tipo));
        let dentro = f.llega.wrapping_mul(MONO_PASO).rem_euclid(NS_MS) as u64 / 50_000;
        let ya = f.utc.wrapping_sub(k.tarda);
        let ctx = if k.tipo == PUNTA {
            let m = u64::from(misma);
            [
                tipo,
                junta(ch, 1),
                junta(corto(ya.wrapping_sub(s.e_punta), 20), 3 + m),
                junta(m, 9 + bl(paso)),
                junta(dentro, 5 + m),
                junta(
                    corto(ya.wrapping_sub(k.e), 20),
                    70 + u64::from(k.e == s.e_punta),
                ),
            ]
        } else {
            let falta = corto(ya.wrapping_sub(k.e.wrapping_add(LIBRO_MS)), 20);
            [
                tipo,
                junta(ch, 1),
                junta(falta, 30 + tipo),
                junta(dentro, 35 + tipo),
                junta(junta(ch, falta), 6),
                junta(bl(paso), 80 + tipo),
            ]
        };
        f.e = ya.wrapping_add(s.e.cod(c, f.e.wrapping_sub(ya), &ctx, clase));
        let antes = s.ets[clase] as u64;
        let ctx = if k.tipo == PUNTA {
            let salto = f.e.wrapping_sub(s.e_punta);
            [
                tipo,
                junta(antes, 3 + u64::from(salto == 0)),
                junta(ch, 5),
                junta(antes, (52 + salto.clamp(-2, 6)) as u64),
                junta(k.et as u64, 9),
            ]
        } else {
            [
                tipo,
                junta(ch, 5),
                junta(antes, 60 + tipo),
                junta(junta(k.et as u64, ch), 1),
                junta(k.et as u64, 20 + tipo),
            ]
        };
        let et = s.et.cod(c, f.e.wrapping_sub(f.t), &ctx, clase);
        f.t = f.e.wrapping_sub(et);
        s.ets[clase] = et;
        if k.tipo == PUNTA {
            s.e_punta = f.e;
        }
    }

    fn cierra(&mut self, f: &Fila, i: usize) {
        let k = &mut self.canales[i];
        k.visto = true;
        (k.conn, k.shard, k.generacion) = (f.conn, f.shard, f.generacion);
        k.llega = f.llega;
        if k.tipo != MARCA {
            k.tarda = f.utc.wrapping_sub(f.e);
            k.et = f.e.wrapping_sub(f.t);
        }
        (k.e, k.t) = (f.e, f.t);
        let (tipo, ch) = (k.tipo, i as u64);
        if tipo == PUNTA || tipo == LIBRO {
            k.u = f.u;
            self.contador.pon(f.t, f.u);
        }
        let s = &mut self.sobre;
        if tipo == LIBRO {
            // El siguiente es el que antes cumple sus 100 ms, sin contar los parados hace un minuto.
            let parado = f.utc.wrapping_sub(60_000);
            let libros = self.canales.iter().enumerate();
            let siguiente = libros
                .filter(|(_, k)| k.tipo == LIBRO && k.visto)
                .map(|(j, k)| (k.e.wrapping_add(LIBRO_MS).wrapping_add(k.tarda), j))
                .filter(|&(ms, _)| ms > parado)
                .min();
            if let Some((ms, j)) = siguiente {
                let ahora = f.llega.wrapping_mul(MONO_PASO) / NS_MS;
                s.toca = j as u64;
                s.toca_ms = ms.wrapping_sub(f.utc.wrapping_sub(ahora));
            }
        }
        s.anteriores = [ch, s.anteriores[0], s.anteriores[1]];
        s.reloj = usize::from(tipo != PUNTA);
        if tipo == PUNTA {
            s.tras[i & 255] = s.ultimo[0];
        } else {
            s.penultimo_otra = s.ultimo[1];
        }
        s.ultimo[s.reloj] = ch;
    }

    // ---------- Puntas ----------

    fn punta<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize, paso: i64, misma: bool) {
        let k = &self.canales[i];
        let (ch, s) = (i as u64, k.simbolo);
        let su = s as u64;
        let z = &mut self.simbolos[s];
        let p = &mut self.puntas;

        // u: entre lo visto antes y después de esta hora.
        let g = self.contador.entre(f.t, k.u);
        let desde = if g.ahora.is_some() && k.t == f.t {
            k.u
        } else {
            g.desde
        };
        let dt = f.t.wrapping_sub(k.t).clamp(-1, 40) as u64;
        let m = u64::from(misma);
        let ahora = g.ahora.map_or(0, |(a, b)| {
            junta(bl(a.wrapping_sub(desde)), bl(b.wrapping_sub(desde)))
        });
        let hueco = cl(g.hueco);
        let ctx = [
            hueco,
            junta(cl(g.iria), g.hace.min(20) as u64),
            junta(dt, 2),
            junta(ch, 11 + dt.min(8)),
            junta(ahora, dt.min(4)),
            junta(hueco, 100 + (g.hace.min(8) * 16 + g.faltan.min(8)) as u64),
            junta(bl(paso), junta(dt.min(6), m)),
            junta(hueco, junta(bl(paso), 7 + m)),
        ];
        let clase = ((m * 8 + dt.min(7)) & 15) as usize;
        let v = p.u.cod(c, f.u.wrapping_sub(desde), &ctx, clase);
        f.u = desde.wrapping_add(v);

        // Precios. El libro escrito va por delante: si su punta ya no es ésta, lo más seguro es que
        // el precio se mueva hacia allí.
        let pasa_del_libro = cl(f.u.wrapping_sub(z.libro_u));
        let mut cambio = [false; 2];
        let vista = |z: &Simbolo, l: usize| {
            let d = z.lados[l].v.last().map_or(z.precio[l], |n| n.d);
            d.wrapping_sub(z.precio[l])
        };
        for l in 0..2 {
            let (x, otro) = (vista(z, l), vista(z, 1 - l));
            let kk = l as u64 * 4 + u64::from(cambio[0]) * 2 + u64::from(f.u > z.libro_u);
            let movida = if l == 1 {
                f.precio[0].wrapping_sub(z.precio[0])
            } else {
                0
            };
            let (xc, oc, mc) = (corto(x, 6), corto(otro, 6), corto(movida, 6));
            let ctx = [
                junta(su, kk),
                junta(xc, kk),
                junta(junta(xc, oc), kk),
                junta(junta(su, xc), kk),
                junta(junta(pasa_del_libro, x.signum() as u64), kk),
                junta(junta(mc, xc), kk),
            ];
            let igual = f.precio[l] == z.precio[l];
            let clase = l * 2 + usize::from(x != 0);
            if p.precio.cod(c, igual, &ctx, (clase, s)) {
                f.precio[l] = z.precio[l];
                continue;
            }
            let v = f.precio[l].wrapping_sub(z.precio[l]);
            // El cero ya está dicho.
            let v = if v > 0 { v - 1 } else { v };
            let ctx = [
                junta(su, l as u64),
                junta(cl(x), l as u64),
                junta(cl(x), su),
                junta(cl(movida), cl(x)),
            ];
            let v = p.salto.cod(c, v, &ctx, l);
            let v = if v >= 0 { v.wrapping_add(1) } else { v };
            f.precio[l] = z.precio[l].wrapping_add(v);
            cambio[l] = true;
        }

        let de_libro = cl(z.libro_e.wrapping_sub(f.e));
        let mut nuevos = [0; 2];
        for l in 0..2 {
            let (la, viejo, ultimo) = (l as u64, z.cantidad[l], z.cambio[l]);
            let d = f.precio[l];
            let mismo_precio = !cambio[l] && z.hay_punta;
            let lado = &z.lados[l];
            let fijo = lado.busca(d).ok().map(|i| lado.v[i]);
            let edad = fijo.map_or(9, |n| u64::from(lado.mensajes.wrapping_sub(n.visto).min(8)));
            let otro = u64::from(cambio[1 - l]);
            let bv = bl(viejo);

            // La misma cantidad que tiene ese precio en el libro.
            if let Some(n) = fijo.filter(|n| !(mismo_precio && n.q == viejo)) {
                let kk = u64::from(mismo_precio) + 2 * la;
                let ctx = [
                    junta(su, kk),
                    junta(junta(pasa_del_libro, edad), kk),
                    junta(junta(de_libro, edad), kk),
                    junta(junta(otro, edad), kk),
                    junta(junta(bl(n.q.wrapping_sub(viejo)), edad), kk),
                    junta(junta(su, pasa_del_libro), kk),
                ];
                let y = f.cantidad[l] == n.q;
                if p.del_libro.cod(c, y, &ctx, (kk as usize, s)) {
                    f.cantidad[l] = n.q;
                    if mismo_precio {
                        nuevos[l] = n.q.wrapping_sub(viejo);
                    }
                    cambio[l] = true;
                    continue;
                }
            }
            if !mismo_precio {
                let de_ahi = fijo.map_or(-1, |n| n.q);
                let ctx = [
                    su,
                    junta(junta(su, la), d as u64),
                    junta(su, bv),
                    junta(su, bl(de_ahi)),
                    bv,
                ];
                let votos = z.votan(&mut self.votos);
                if de_ahi > 0 {
                    votos.pon(de_ahi as u64, 60_000);
                }
                let v = f.cantidad[l] as u64;
                f.cantidad[l] = p.nueva.cod(c, v, &ctx, s % CLASES, votos) as i64;
                cambio[l] = true;
                continue;
            }
            let kk = la * 2 + u64::from(fijo.is_some_and(|n| n.q == viejo));
            let del_otro = z.cambio[1 - l];
            let ctx = [
                junta(junta(su, otro), kk),
                junta(junta(otro, bl(ultimo)), kk),
                junta(junta(pasa_del_libro, otro), kk),
                junta(junta(su, bv), junta(otro, kk)),
                junta(junta(edad, otro), junta(de_libro, kk)),
                junta(junta(bl(del_otro), bl(ultimo)), junta(otro, kk)),
            ];
            let clase = (kk * 2 + otro) as usize;
            if p.igual.cod(c, f.cantidad[l] == viejo, &ctx, (clase, s)) {
                f.cantidad[l] = viejo;
                continue;
            }
            let hacia = fijo.map_or(0, |n| 2 + u64::from(n.q > viejo));
            let ctx = [
                junta(junta(su, bv), la),
                junta(junta(bv, bl(ultimo)), u64::from(ultimo > 0)),
                junta(su, la),
                junta(hacia, edad),
                junta(junta(su, d as u64), la),
                junta(junta(otro, bl(del_otro)), u64::from(del_otro > 0)),
            ];
            let sube = p.sube.cod(c, f.cantidad[l] > viejo, &ctx, (l, s));
            let kk = junta(su, la * 2 + u64::from(sube));
            let ctx = [
                su,
                junta(kk, d as u64),
                junta(junta(su, bv), u64::from(sube)),
                junta(bv, bl(ultimo)),
                kk,
            ];
            let v = f.cantidad[l].wrapping_sub(viejo).unsigned_abs();
            let votos = z.votan(&mut self.votos);
            let v = p.cambio.cod(c, v, &ctx, s % CLASES, votos) as i64;
            nuevos[l] = if sube { v } else { v.wrapping_neg() };
            f.cantidad[l] = viejo.wrapping_add(nuevos[l]);
            z.apunta(l, nuevos[l]);
            cambio[l] = true;
        }
        for (l, nuevo) in nuevos.into_iter().enumerate() {
            if f.precio[l] != z.precio[l] {
                z.cambio[l] = 0;
            } else if nuevo != 0 {
                z.cambio[l] = nuevo;
            }
        }
        (z.precio, z.cantidad, z.hay_punta) = (f.precio, f.cantidad, true);
    }

    // ---------- Libro ----------

    fn libro<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize) -> Result<(), Roto> {
        let k = &self.canales[i];
        let (ch, s) = (i as u64, k.simbolo);
        let (u, dt) = (k.u, f.t.wrapping_sub(k.t));
        let ctx = [0, u64::from(k.visto)];
        if self.libros.sigue.cod(c, f.u_antes == u, &ctx, (0, 0)) {
            f.u_antes = u;
        } else {
            f.u_antes = self.raro(c, f.u_antes, u, 21);
        }
        let b = &mut self.libros;
        let desde = f.u_antes.wrapping_add(1);
        let ctx = [
            1,
            junta(ch, 2),
            junta(bl(dt), 3),
            junta(ch, 40 + bl(dt)),
            junta(dt.clamp(0, 127) as u64, 5),
        ];
        let v = b.primera.cod(c, f.primera_u.wrapping_sub(desde), &ctx, 0);
        f.primera_u = desde.wrapping_add(v);
        let g = self.contador.entre(f.t, f.primera_u);
        let hueco = cl(g.hueco);
        let ctx = [
            hueco,
            junta(cl(g.iria), g.hace.min(20) as u64),
            junta(ch, 5),
            junta(hueco, 100 + (g.hace.min(8) * 16 + g.faltan.min(8)) as u64),
            g.ahora.map_or(0, |(a, b)| {
                junta(cl(a.wrapping_sub(g.desde)), cl(b.wrapping_sub(g.desde)))
            }),
            junta(bl(f.primera_u.wrapping_sub(g.antes)), hueco),
        ];
        let v = b.u.cod(c, f.u.wrapping_sub(g.desde), &ctx, 0);
        f.u = g.desde.wrapping_add(v);
        for l in 0..2 {
            self.lado(c, &mut f.niveles[l], s, l)?;
        }
        let z = &mut self.simbolos[s];
        (z.libro_u, z.libro_e) = (f.u, f.e);
        Ok(())
    }

    fn lado<C: Cod>(
        &mut self,
        c: &mut C,
        niveles: &mut Vec<(i64, i64)>,
        s: usize,
        l: usize,
    ) -> Result<(), Roto> {
        let mut trae = std::mem::take(&mut self.libros.trae_ahora);
        let mut lado = std::mem::take(&mut self.simbolos[s].lados[l]);
        let r = self
            .que_niveles(c, niveles, &mut trae, &mut lado, s, l)
            .and_then(|()| self.que_cantidades(c, &mut trae, &mut lado, s, l));
        // Los nuevos y los que se vacían cambian de sitio a los demás: al final.
        for &(d, q, estaba) in &trae {
            match (lado.busca(d), q) {
                (Ok(p), 0) => {
                    lado.v.remove(p);
                }
                (Err(p), 1..) if estaba.is_none() => lado.v.insert(
                    p,
                    Fijo {
                        d,
                        q,
                        visto: lado.mensajes,
                        historia: 1,
                        ..Default::default()
                    },
                ),
                _ => {}
            }
        }
        niveles.clear();
        niveles.extend(trae.iter().map(|&(d, q, _)| (d, q)));
        self.simbolos[s].lados[l] = lado;
        self.libros.trae_ahora = trae;
        r
    }

    /// Qué niveles trae el mensaje, de la punta hacia fuera.
    fn que_niveles<C: Cod>(
        &mut self,
        c: &mut C,
        niveles: &[(i64, i64)],
        trae: &mut Vec<(i64, i64, Option<usize>)>,
        lado: &mut Lado,
        s: usize,
        l: usize,
    ) -> Result<(), Roto> {
        let (su, la) = (s as u64, l as u64);
        let z = &self.simbolos[s];
        let (punta, hay_punta) = (z.precio[l], z.hay_punta);
        let del_otro = z.lados[1 - l].trajo;
        let b = &mut self.libros;
        trae.clear();
        trae.extend(niveles.iter().map(|&(d, q)| (d, q, lado.busca(d).ok())));
        lado.mensajes = lado.mensajes.wrapping_add(1);
        let largo = lado.v.len();

        let (t, ta) = (bl(lado.trajo), bl(lado.trajo_antes));
        let ctx = [
            junta(su, la),
            junta(junta(la, t), bl(del_otro)),
            junta(junta(su, t), la),
            junta(t, ta),
            junta(cl(del_otro), la),
        ];
        let n = b
            .trae
            .cod(c, trae.len() as u64, &ctx, l, self.votos.vacia());
        if n > NIVELES_MAX as u64 {
            return Err("demasiados niveles");
        }
        let n = n as usize;
        let mut nuevos = 0;
        if n > 0 {
            let hay = trae.iter().filter(|x| x.2.is_none()).count();
            let nc = cl(n as i64);
            let ctx = [
                junta(nc, la),
                junta(junta(su, la), bl(n as i64)),
                junta(cl(lado.nuevos), bl(n as i64)),
                junta(su, bl(lado.nuevos)),
                junta(u64::from(largo == 0), nc),
            ];
            nuevos = b
                .trae_nuevos
                .cod(c, hay as u64, &ctx, l, self.votos.vacia()) as usize;
        }
        if nuevos > n || n - nuevos > largo {
            return Err("niveles que no cuadran");
        }
        lado.trajo_antes = lado.trajo;
        (lado.trajo, lado.nuevos) = (n as i64, nuevos as i64);
        trae.resize(n, (0, 0, None));

        // Uno a uno desde la punta: ¿hay alguno nuevo antes de éste? ¿cambia éste? Quedan por decir
        // n - k, que son `estan` y `nuevos`.
        let mut estan = n - nuevos;
        let (mut k, mut i) = (0, 0);
        let mut previo: Option<i64> = None;
        let (mut ant, mut ant2, mut quietos) = (0, 0, 0u64);
        while k < n && i < largo.min(CERCA) {
            let j = largo - 1 - i;
            let fijo = lado.v[j];
            let ii = i as u64;
            while nuevos > 0 {
                let sitio = previo.map(|p| fijo.d.wrapping_sub(p).wrapping_sub(1));
                if sitio == Some(0) {
                    break;
                }
                let sc = sitio.map_or(63, bl);
                let fuera = u64::from(fijo.d > punta);
                let nc = bl(nuevos as i64);
                let ctx = [
                    junta(sc, ii.min(31)),
                    junta(junta(su, sc), ii.min(15) * 2 + la),
                    junta(junta(sc, ant), junta(nc, ii.min(7))),
                    junta(junta(su, sc), ant),
                    junta(junta(fuera, sc), nc),
                    junta(quietos.min(20), sc),
                ];
                let clase = ii.min(7) as usize + 8 * ant as usize;
                if !b.hay_nuevo.cod(c, trae[k].0 < fijo.d, &ctx, (clase, s)) {
                    break;
                }
                // Por delante de la punta se cuenta desde ella; si no, desde el anterior.
                let v = match previo {
                    None => fijo.d.wrapping_sub(trae[k].0),
                    Some(p) => trae[k].0.wrapping_sub(p),
                };
                let primero = u64::from(previo.is_none());
                let ctx = [
                    junta(primero, sc),
                    junta(junta(su, sc), primero),
                    junta(su, la),
                    junta(nc, sc),
                ];
                let v = v.wrapping_sub(1) as u64;
                let v = b
                    .donde
                    .cod(c, v, &ctx, primero as usize, self.votos.vacia());
                let v = (v as i64).wrapping_add(1);
                let d = match previo {
                    None => fijo.d.wrapping_sub(v),
                    Some(p) => p.wrapping_add(v),
                };
                if d >= fijo.d || previo.is_some_and(|p| d <= p) {
                    return Err("nivel fuera de sitio");
                }
                trae[k].0 = d;
                trae[k].2 = None;
                previo = Some(d);
                k += 1;
                nuevos -= 1;
                ant = 1;
            }
            if estan > 0 {
                let edad = lado.mensajes.wrapping_sub(fijo.visto);
                let historia = if edad >= 32 { 0 } else { fijo.historia << edad };
                let historia = u64::from(historia);
                let rango = if ii < 12 { ii } else { 12 + bl(i as i64) };
                let edad = if edad < 6 {
                    u64::from(edad)
                } else {
                    4 + bl(i64::from(edad))
                };
                let quedan = bl(estan as i64);
                let fuera = match hay_punta {
                    true => u64::from(fijo.d < punta) + 2 * u64::from(fijo.d == punta),
                    false => 0,
                };
                let ctx = [
                    (historia & 0xfff) * 16 + edad.min(15),
                    junta(junta(historia & 0xff, su), la),
                    junta(junta(edad, rango), ant * 4 + fuera),
                    junta(junta(su, rango), junta(la, edad)),
                    junta(quedan * 4 + ant * 2 + ant2, rango),
                    junta(junta(bl(fijo.q), su), edad),
                    junta(junta(fuera, rango), historia & 7),
                    junta(
                        (historia & 0x3f) * 4 + ant * 2 + ant2,
                        quedan * 32 + rango.min(31),
                    ),
                ];
                let clase = edad.min(15) as usize + 16 * ant as usize;
                let y = b.cambia.cod(c, trae[k].0 == fijo.d, &ctx, (clase, s));
                (ant2, ant) = (ant, u64::from(y));
                quietos = if y { 0 } else { quietos + 1 };
                if y {
                    trae[k].0 = fijo.d;
                    trae[k].2 = Some(j);
                    k += 1;
                    estan -= 1;
                }
            }
            previo = Some(fijo.d);
            i += 1;
        }

        // Lo lejano, a saltos.
        let mut salto = 0;
        while k < n {
            let esta = if nuevos == 0 {
                true
            } else if estan == 0 {
                false
            } else {
                let ctx = [la, junta(su, la), junta(su, salto)];
                b.lejos_esta.cod(c, trae[k].2.is_some(), &ctx, (0, 0))
            };
            if esta {
                let v = trae[k].2.map_or(0, |p| (largo - 1 - p).wrapping_sub(i));
                let ctx = [
                    la,
                    junta(su, la),
                    junta(salto, 0),
                    junta(su, bl((n - k) as i64)),
                ];
                let v = b.lejos_salto.cod(c, v as u64, &ctx, 0, self.votos.vacia());
                if v >= (largo - i) as u64 {
                    return Err("salto fuera del libro");
                }
                i += v as usize;
                let j = largo - 1 - i;
                trae[k].0 = lado.v[j].d;
                trae[k].2 = Some(j);
                salto = bl(v as i64);
                i += 1;
                estan -= 1;
            } else {
                let desde = previo.map_or(if hay_punta { punta } else { 0 }, |p| p.wrapping_add(1));
                let ctx = [la, junta(su, la), junta(salto, u64::from(previo.is_none()))];
                let v = trae[k].0.wrapping_sub(desde);
                let d = desde.wrapping_add(b.lejos_precio.cod(c, v, &ctx, 0));
                if previo.is_some_and(|p| d <= p) {
                    return Err("precio que retrocede");
                }
                while i < largo && lado.v[largo - 1 - i].d < d {
                    i += 1;
                }
                if i < largo && lado.v[largo - 1 - i].d == d {
                    return Err("nivel que ya estaba");
                }
                trae[k].0 = d;
                trae[k].2 = None;
                nuevos -= 1;
            }
            previo = Some(trae[k].0);
            k += 1;
        }
        Ok(())
    }

    /// Cómo queda cada uno, en el mismo orden. Los que ya estaban se cambian en su sitio.
    fn que_cantidades<C: Cod>(
        &mut self,
        c: &mut C,
        trae: &mut [(i64, i64, Option<usize>)],
        lado: &mut Lado,
        s: usize,
        l: usize,
    ) -> Result<(), Roto> {
        let (su, la) = (s as u64, l as u64);
        let z = &mut self.simbolos[s];
        let b = &mut self.libros;
        let punta = z.precio[l];
        let cima = lado.v.last().map_or(punta, |n| n.d);
        let mut ultima = 0;
        z.lados[l].ultimo_cambio = lado.ultimo_cambio;
        for (k, (d, q, estaba)) in trae.iter_mut().enumerate() {
            let d = *d;
            let lejos = d.wrapping_sub(cima).unsigned_abs().min(1 << 20) as i64;
            let lejos = if lejos < 4 {
                lejos as u64
            } else {
                2 + bl(lejos)
            };
            let fuera = match z.hay_punta {
                true => u64::from(d < punta) + 2 * u64::from(d == punta),
                false => 3,
            };
            let fijo = estaba.map(|p| lado.v[p]);
            let n = fijo.unwrap_or_default();
            let esta = u64::from(fijo.is_some());
            let edad = lado.mensajes.wrapping_sub(n.visto);
            let ec = if esta == 1 { bl(i64::from(edad)) } else { 40 };
            let (bq, h) = (bl(n.q), u64::from(n.historia & 15));

            let ctx = [
                junta(esta, fuera),
                junta(junta(su, lejos), esta * 4 + fuera),
                junta(junta(fuera, lejos), ec),
                junta(junta(bq, su), fuera),
                junta(junta(h, ec), fuera),
                junta(junta(bq, ec), lejos.min(8)),
                junta(
                    junta(su, la),
                    junta(k.min(3) as u64, lejos.min(3) * 2 + esta),
                ),
            ];
            if b.cero
                .cod(c, *q == 0, &ctx, ((fuera * 2 + esta) as usize, s))
            {
                *q = 0;
                // De uno que no estaba no se sabe cuánto se va.
                z.apunta(l, n.q.wrapping_neg());
                continue;
            }
            if fijo.is_none() {
                let p = lado.v.partition_point(|x| x.d > d);
                let vecina = lado.v.get(p).map_or(ultima, |x| x.q);
                let ctx = [
                    su,
                    junta(junta(su, la), d as u64),
                    junta(su, bl(vecina)),
                    junta(bl(vecina), bl(ultima)),
                    junta(junta(su, la), lejos.min(9)),
                ];
                let votos = z.votan(&mut self.votos);
                *q = b.nueva.cod(c, *q as u64, &ctx, s % CLASES, votos) as i64;
                if *q <= 0 {
                    return Err("nivel nuevo sin cantidad");
                }
                z.apunta(l, *q);
                ultima = *q;
                continue;
            }

            // ¿Vuelve a la cantidad de antes? ¿Se queda en la que tenía?
            let vueltas = u64::from(n.vueltas);
            let vuelta = bl(n.antes.wrapping_sub(n.q));
            let mut vuelve = false;
            let mut vueltas_nuevas = n.vueltas;
            if n.antes != n.q && n.antes > 0 {
                let ctx = [
                    junta(su, la),
                    junta(junta(su, la), junta(lejos, bq)),
                    junta(vueltas & 7, ec),
                    junta(vueltas & 255, su),
                    junta(junta(vuelta, su), bq),
                    junta(junta(h, ec), lejos.min(6)),
                ];
                let clase = (vueltas & 1) as usize;
                vuelve = b.vuelve.cod(c, *q == n.antes, &ctx, (clase, s));
                vueltas_nuevas = n.vueltas << 1 | u32::from(vuelve);
            }
            let cambio = if vuelve {
                n.antes.wrapping_sub(n.q)
            } else {
                let vueltas = u64::from(vueltas_nuevas);
                let ctx = [
                    junta(junta(su, la), lejos),
                    junta(vueltas & 15, ec),
                    junta(junta(h, ec), fuera),
                    junta(junta(su, bq), lejos.min(6)),
                    junta(junta(su, fuera), ec),
                    junta(junta(vuelta, bq), vueltas & 1),
                ];
                if b.igual.cod(c, *q == n.q, &ctx, (fuera as usize * 2, s)) {
                    0
                } else {
                    let ultimo = z.lados[l].ultimo_cambio;
                    let ctx = [
                        junta(junta(su, bq), la),
                        junta(junta(bq, bl(ultimo)), u64::from(ultimo > 0)),
                        junta(junta(su, la), lejos),
                        junta(junta(su, la), d as u64),
                        junta(junta(h, ec), lejos.min(4)),
                    ];
                    let sube = b.sube.cod(c, *q > n.q, &ctx, (fuera as usize, s));
                    let kk = junta(su, la * 2 + u64::from(sube));
                    let ctx = [
                        su,
                        junta(kk, d as u64),
                        junta(junta(su, bq), u64::from(sube)),
                        junta(junta(bq, lejos.min(7)), bl(ultimo).min(31)),
                        junta(kk, lejos.min(7)),
                    ];
                    let v = q.wrapping_sub(n.q).unsigned_abs();
                    let votos = z.votan(&mut self.votos);
                    let v = b.cambio.cod(c, v, &ctx, s % CLASES, votos) as i64;
                    if sube { v } else { v.wrapping_neg() }
                }
            };
            z.apunta(l, cambio);
            *q = n.q.wrapping_add(cambio);
            if *q == 0 {
                return Err("un cambio que deja el nivel vacío");
            }
            ultima = *q;
            if let Some(p) = *estaba {
                lado.v[p] = Fijo {
                    d,
                    q: *q,
                    antes: n.q,
                    visto: lado.mensajes,
                    historia: if edad >= 32 {
                        1
                    } else {
                        n.historia << edad | 1
                    },
                    vueltas: vueltas_nuevas,
                };
            }
        }
        lado.ultimo_cambio = z.lados[l].ultimo_cambio;
        Ok(())
    }

    // ---------- Tratos y marcas ----------

    fn trato<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize) {
        let k = &mut self.canales[i];
        let (ch, s) = (i as u64, k.simbolo);
        let su = s as u64;
        let z = &mut self.simbolos[s];
        let b = &mut self.tratos;
        let [a, primera, ultima, precio, cantidad, nq] = &mut f.trato;
        let mut tras = |v: &mut i64, antes: i64, ctx: [u64; 3], clase: usize| {
            *v = antes.wrapping_add(b.ids.cod(c, v.wrapping_sub(antes), &ctx, clase));
        };
        tras(a, k.a.wrapping_add(1), [1, 2, 3], 0);
        tras(primera, k.l.wrapping_add(1), [4, 5, 6], 1);
        let juntas = k.juntas as u64;
        tras(ultima, *primera, [7, junta(ch, 7), junta(juntas, 8)], 2);
        let juntas = ultima.wrapping_sub(*primera);

        let ctx = [u64::from(k.vende), junta(ch, u64::from(k.vende))];
        f.vende = b.vende.cod(c, f.vende, &ctx, (0, 0));
        // Quien vende cruza con las compras.
        let l = usize::from(!f.vende);
        let la = l as u64;
        let cima = z.lados[l].v.last().map_or(z.precio[l], |n| n.d);
        let d = if l == 0 {
            precio.wrapping_neg()
        } else {
            *precio
        };
        let desde_punta = cl(z.precio[l].wrapping_sub(cima));
        let desde_trato = cl(z.trato[l].wrapping_sub(cima));
        let ctx = [
            junta(su, la),
            junta(desde_punta, la),
            junta(desde_trato, la),
            junta(junta(desde_punta, desde_trato), su),
        ];
        let d = cima.wrapping_add(b.precio.cod(c, d.wrapping_sub(cima), &ctx, 0));
        *precio = if l == 0 { d.wrapping_neg() } else { d };

        let jc = bl(juntas);
        let ctx = [su, junta(su, jc), jc, junta(su, bl(k.cantidad))];
        let votos = z.votan(&mut self.votos);
        let v = *cantidad as u64;
        *cantidad = b.cantidad.cod(c, v, &ctx, s % CLASES, votos) as i64;
        if b.toda.cod(c, nq == cantidad, &[0], (0, 0)) {
            *nq = *cantidad;
        } else {
            let v = cantidad.wrapping_sub(*nq) as u64;
            let ctx = [900, 901, 902, junta(su, 903)];
            let v = b.cantidad.cod(c, v, &ctx, s % CLASES, self.votos.vacia());
            *nq = cantidad.wrapping_sub(v as i64);
        }
        (k.a, k.l, k.juntas) = (*a, *ultima, juntas.min(20));
        (k.cantidad, k.vende) = (*cantidad, f.vende);
        z.trato[l] = d;
    }

    fn marca<C: Cod>(&mut self, c: &mut C, f: &mut Fila, i: usize) {
        let ch = i as u64;
        let k = &self.canales[i];
        let (antes, t, desde) = (k.marca, k.t, k.e.wrapping_add(1000));
        let visto = k.visto;
        let b = &mut self.marcas;
        let ctx = [1, 2, junta(ch, 1)];
        f.e = desde.wrapping_add(b.valor.cod(c, f.e.wrapping_sub(desde), &ctx, 0));
        if b.igual.cod(c, f.t == t, &[0, 1, 2], (0, 0)) {
            f.t = t;
        } else {
            f.t = self.raro(c, f.t, f.e, 22);
        }
        let b = &mut self.marcas;
        let v = &mut f.marca;
        for j in 0..5 {
            // ap, P e i se mueven con p.
            let movido = v[0].wrapping_sub(antes[0]);
            let desde = match j {
                0 | 4 => antes[j],
                _ if visto => antes[j].wrapping_add(movido),
                _ => v[0],
            };
            let jj = 10 * j as u64;
            let g = if j == 0 { 0 } else { cl(movido) };
            let ctx = [jj, junta(ch, jj), junta(g, jj)];
            if b.igual.cod(c, v[j] == desde, &ctx, (j + 1, 0)) {
                v[j] = desde;
            } else {
                let ctx = [jj + 3, junta(ch, jj + 4), junta(g, jj + 5)];
                v[j] = desde.wrapping_add(b.valor.cod(c, v[j].wrapping_sub(desde), &ctx, j + 1));
            }
        }
        self.canales[i].marca = *v;
    }
}

// ---------- Un bloque ----------

/// Escribe el flujo de un bloque, línea a línea.
pub(super) struct Escritor {
    modelo: Modelo,
    cod: Escribe,
    fila: Fila,
}

impl Escritor {
    /// Las tablas son para un bloque de esas líneas. El que lee las hace del mismo tamaño.
    pub(super) fn nuevo(lineas: u64) -> Self {
        let menos = 20u32.saturating_sub(lineas.max(1).ilog2()) as u8;
        let mut cod = Escribe::nuevo();
        cod.crudo(u64::from(menos), 8);
        Escritor {
            modelo: Modelo::nuevo(menos),
            cod,
            fila: Fila::default(),
        }
    }

    /// Escribe la línea, o dice que no cabe y entonces no ha escrito nada: es del respaldo.
    pub(super) fn tipada(
        &mut self,
        ch: u32,
        tabla: &[CanalTabla],
        l: &LineaTipada,
        lf: bool,
    ) -> io::Result<bool> {
        for c in &tabla[self.modelo.canales.len()..] {
            self.modelo.alta(c);
        }
        if !self.fila.de(ch, l, lf) {
            return Ok(false);
        }
        self.modelo.tipada(&mut self.cod, true);
        self.modelo
            .linea(&mut self.cod, &mut self.fila)
            .map_err(corrupto)?;
        Ok(true)
    }

    pub(super) fn respaldo(&mut self) {
        self.modelo.tipada(&mut self.cod, false);
    }

    pub(super) fn fin(self) -> Vec<u8> {
        self.cod.fin()
    }
}

/// Lee el flujo de un bloque.
pub(super) struct Lector<'a> {
    modelo: Modelo,
    cod: Lee<'a>,
    fila: Fila,
}

impl<'a> Lector<'a> {
    pub(super) fn nuevo(flujo: &'a [u8], tabla: &[CanalTabla]) -> Self {
        let mut cod = Lee::nuevo(flujo);
        let mut modelo = Modelo::nuevo(cod.crudo(0, 8) as u8);
        tabla.iter().for_each(|c| modelo.alta(c));
        Lector {
            modelo,
            cod,
            fila: Fila::default(),
        }
    }

    /// La siguiente línea con su canal y si acaba en LF; `None` si está en el respaldo.
    pub(super) fn linea(
        &mut self,
        tabla: &[CanalTabla],
    ) -> io::Result<Option<(usize, LineaTipada, bool)>> {
        let tipada = self.modelo.tipada(&mut self.cod, false);
        if tipada {
            self.modelo
                .linea(&mut self.cod, &mut self.fila)
                .map_err(corrupto)?;
        }
        if self.cod.se_paso() {
            return Err(corrupto("el flujo aritmético se acaba antes de tiempo"));
        }
        if !tipada {
            return Ok(None);
        }
        let ch = usize::from(self.fila.ch);
        let tipo = self.modelo.canales[ch].tipo;
        let l = self.fila.a_linea(tipo, &tabla[ch])?;
        Ok(Some((ch, l, self.fila.lf)))
    }
}

#[cfg(test)]
#[path = "modelo4_pruebas.rs"]
mod pruebas;
