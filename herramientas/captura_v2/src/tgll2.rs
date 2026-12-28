//! Codec TGLL0002 r2: codificador y decodificador con el modelo r3 del
//! laboratorio (mezcla de contextos estilo lpaq, todo entero) sobre los
//! eventos tipados del JSONL de captura. Referencias exactas:
//! laboratorio_r3/model.rs (columnas, contextos y orden) y
//! laboratorio_r3/cm_entero.rs (motor), medidos en TGLL2_MEDICION_r3.md
//! (2,16x y 2,12x sobre las horas 0019 y 0062).
//!
//! Cada linea del JSONL es o TIPADA (bookTicker, depth, aggTrade o
//! markPrice: se reconstruye el texto desde los enteros y se compara byte a
//! byte con el original ANTES de elegirla; si no coincide, respaldo) o
//! RESPALDO (la linea tal cual, junta a las demas de su bloque y comprimida
//! con zstd 19 en la seccion de respaldo del bloque). Un bloque admite hasta
//! MAX_CANALES canales: la linea cuyo canal nuevo no cabe va a respaldo.
//!
//! Formato del archivo (enteros little endian):
//!   magic "TGLL0002", byte de version del modelo = 3 o 4;
//!   bloques de hasta LINEAS_POR_BLOQUE lineas; cada bloque:
//!     n_lineas u64, primer_utc i64, ultimo_utc i64, len_arit u64, len_fb u64,
//!     n_canales u32 y por canal (orden de primera linea tipada en el bloque):
//!       nuevo u8 (primera aparicion del stream en el archivo), nombre,
//!       simbolo y ruta como u32 de longitud + bytes;
//!     flujo del codificador aritmetico (len_arit bytes);
//!     seccion de respaldo zstd 19 (len_fb bytes; 0 = sin respaldo);
//!   cola: magic "TGLL2END", n_bloques u32, lineas totales u64, bytes totales
//!   u64, SHA256 del JSONL original (32 bytes) y tabla de bloques (offset u64,
//!   primer_utc i64, ultimo_utc i64 y SHA256 del JSONL original de ese bloque,
//!   32 bytes, por bloque). decode comprueba el SHA de cada bloque contra su
//!   entrada de la tabla y el error nombra el bloque que falla.
//!
//! El modelo 4 (modelo4.rs) solo cambia lo que va dentro del flujo aritmetico:
//! ocupa alrededor de una quinta parte menos y cuesta el doble. Este archivo
//! lee los dos; lo que sigue y casi todo el codigo de aqui es del 3.
//!
//! Los modelos aritmeticos, el estado (libros de depth, puntas de
//! bookTicker, conexiones, decimales) y la tabla de canales se REINICIAN en
//! cada bloque: cualquier bloque se decodifica solo. Sin unsafe y sin
//! unwrap/expect sobre datos: todo dato invalido o corrupto es
//! Err(io::Error), nunca panico.

// rc.rs vive junto a este archivo en src/. Con #[path] el modulo compila
// aunque el integrador no declare `mod rc;` en la raiz del crate; si lo
// declara, existen rc y tgll2::rc en paralelo y ambos compilan igual.
#[path = "libro.rs"]
mod libro;
#[path = "modelo4.rs"]
mod modelo4;
#[path = "rc.rs"]
mod rc;

use libro::Libro;
use rc::{RcDec, RcEnc};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::sync::{Condvar, Mutex};
use std::thread;

// ---------- Constantes con nombre y motivo ----------

/// Magic de cabecera: la version del formato va en el propio magic.
pub(super) const MAGIC: &[u8; 8] = b"TGLL0002";
/// Version del modelo: 3 (mezcla de contextos del laboratorio r3). La escribe
/// encode; decode acepta esta y MODELO_4, y rechaza cualquier otra.
pub const MODELO_3: u8 = 3;
/// El modelo de modelo4.rs: el mismo contenedor y otro flujo aritmetico.
pub const MODELO_4: u8 = 4;
/// Magic de la cola: marca el fin de los bloques en la lectura secuencial.
/// Como n_lineas de un bloque nunca pasa de 2^20, sus 8 bytes nunca pueden
/// confundirse con este magic (que como u64 little endian es ~4,9e18).
const MAGIC_COLA: &[u8; 8] = b"TGLL2END";
/// Maximo de lineas por bloque: 2^20 = 1 048 576, el que pide el encargo.
const LINEAS_POR_BLOQUE: u64 = 1 << 20;
/// Maximo de canales por bloque: el canal se codifica como arbol binario
/// completo de 8 bits (Sym), asi que su indice vive en [0, 256). La linea
/// cuyo canal nuevo no cabe va a respaldo.
const MAX_CANALES: usize = 256;
/// Nivel de zstd de la seccion de respaldo: 19, como en el laboratorio.
const NIVEL_ZSTD: i32 = 19;
/// Divisor exacto de recv_mono_ns: todos los valores medidos son multiplos
/// de 100 ns; la linea que no lo es no es tipable y va a respaldo.
const MONO_PASO: i64 = 100;
/// Nanosegundos por milisegundo, para predecir recv_utc_ms desde mono.
const NS_POR_MS: i64 = 1_000_000;
/// Margen del reajuste de off en utc_r: 500 000 ns, como en el laboratorio.
const MEDIO_MS_NS: i64 = 500_000;
/// Seq presunto de una conexion sin lineas previas: -10, como en el
/// laboratorio (asi el primer seq real 1 se codifica como seq_d = 11).
const SEQ_NUEVA: i64 = -10;
/// Valor inicial de prev_conn: -1, como en el laboratorio.
const CONN_INICIAL: i64 = -1;
/// Distancia maxima a la cima para el contexto de cantidad de depth: 15,
/// como en el laboratorio (dctx queda en 1..=5).
const DIST_MAX: u64 = 15;
/// Tope del contexto de nivel en d_ex, d_rg y d_pg: el laboratorio usa
/// min(i, 3), es decir, los niveles 4 en adelante comparten contexto.
const NIVEL_CTX: usize = 3;
/// Tope del contexto de nivel en d_rg (cuarto contexto): el laboratorio usa
/// min(i, 15) sobre el indice de nivel dentro del lado.
const NIVEL_CTX_RG: usize = 15;
/// Tope de una seccion por bloque al leer: 1 GiB. Una seccion legitima no
/// llega (un bloque de 2^20 lineas ocupa del orden de 550 MB crudo); un
/// valor mayor solo puede venir de un archivo corrupto, y la reserva falla
/// con Err en lugar de abortar.
const TOPE_SECCION: u64 = 1 << 30;
/// Tope de las cadenas de la tabla de canales al leer: nombres de stream,
/// simbolos y rutas reales caben con mucho holgura en 1 MiB.
const TOPE_CADENA: usize = 1 << 20;
/// Bytes de lineas que se juntan antes de entregarlas: sacar la huella y
/// escribir de linea en linea cuesta mas que hacerlo de una vez.
const ENTREGA: usize = 1 << 14;

// ---------- Motor de mezcla entero (puerto de cm_entero.rs) ----------

/// Limite de cuenta de los contadores Ct: 60, el LF por defecto del
/// laboratorio (model.rs: m.c(..., lf, ...) con LF = 60).
const LIMITE_CT: u32 = 60;
/// Tasa de aprendizaje del mezclador: 12, el LR por defecto de cm_entero.rs.
const LR_MEZCLA: i32 = 12;
/// Bits altos de mantisa que van por el arbol: 3, el mb de model.rs
/// (self.c(name, cards, &lims, 3, mixsel)).
const MBITS: u32 = 3;
/// Selector de pesos de las columnas de enteros: 64, el mixsel de model.rs.
const MIXSEL_ENT: usize = 64;
/// Nodos del arbol de una Col: 66 de longitud unaria (0..=64) y 8 por
/// longitud para los bits altos de mantisa (indice 66 + n*8 + nodo), como
/// NODES = 66 + 66*8 de cm_entero.rs.
const NODES: usize = 66 + 66 * 8;
/// Contextos de la columna que mas mezcla.
const CONTEXTOS: usize = 5;
/// Multiplicador hash del tercer contexto del canal (Knuth), como model.rs.
const HASH_CANALES: u64 = 2654435761;

/// squash y stretch enteros de lpaq1 (deterministas en cualquier maquina):
/// squash_i(d) = 4096/(1+e^(-d/256)) sobre la tabla SQ_T de 33 valores.
/// Copiada literal de cm_entero.rs.
const SQ_T: [i32; 33] = [
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348,
    3607, 3785, 3901, 3975, 4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094,
];

/// Interpolacion lineal de la tabla SQ_T, identica a cm_entero.rs.
#[inline]
const fn squash_i(d: i32) -> i32 {
    if d > 2047 {
        return 4095;
    }
    if d < -2047 {
        return 0;
    }
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQ_T[i] * (128 - w) + SQ_T[i + 1] * w + 64) >> 7
}

/// Tabla de stretch por inversion de squash, construida igual que tabs() de
/// cm_entero.rs pero en tiempo de compilacion: ST[p] = el d cuyo squash da p.
const ST: [i16; 4096] = {
    let mut st = [0i16; 4096];
    let mut pi = 0usize;
    let mut x = -2047i32;
    while x <= 2047 {
        let v = squash_i(x) as usize;
        let mut i = pi;
        while i <= v {
            st[i] = x as i16;
            i += 1;
        }
        pi = v + 1;
        x += 1;
    }
    let mut i = pi;
    while i < 4096 {
        st[i] = 2047;
        i += 1;
    }
    st
};

/// Tasa de actualizacion de los contadores: DT[n] = 131072 / (2n + 3), es
/// decir 1/(n + 1,5) en dieciseisavos, como init_dt() de cm_entero.rs.
const DT: [i32; 256] = {
    let mut dt = [0i32; 256];
    let mut i = 0usize;
    while i < 256 {
        dt[i] = 131072 / (2 * i as i32 + 3);
        i += 1;
    }
    dt
};

/// Contador de tasa adaptativa: arriba, la probabilidad de 1 en 16 bits con
/// el bit alto cambiado; abajo, la cuenta de observaciones. Asi uno recien
/// nacido (p = 32768, cuenta 0) es cero.
type Ct = u32;

/// La probabilidad de un contador.
#[inline(always)]
fn prob(ct: Ct) -> i32 {
    (ct >> 16 ^ 0x8000) as i32
}

/// Actualizacion identica a upd() de cm_entero.rs: paso DT[n] de la distancia
/// al objetivo, p recortada a [32, 65503] y n con tope LIMITE_CT. El producto
/// cabe en 32 bits: con n = 0 la distancia es la mitad, y con mas, DT ya no
/// pasa de 26214.
#[inline(always)]
fn visto(ct: Ct, y: bool) -> Ct {
    let (p, n) = (prob(ct), ct & 0xFF);
    let t = if y { 65535 } else { 0 };
    let np = p + (((t - p) * DT[n as usize]) >> 16);
    (np.clamp(32, 65503) as u32 ^ 0x8000) << 16 | (n + 1).min(LIMITE_CT)
}

/// Pesos del mezclador en un nodo: uno por contexto, y detras el del sesgo.
type Pesos = [i32; CONTEXTOS + 1];

/// Las filas de contadores de un contexto. Cada una nace la primera vez que
/// se usa: de las que caben, una hora de mercado toca una de cada nueve.
struct Tabla<const N: usize> {
    /// Donde esta la fila de cada valor del contexto, contando desde uno.
    donde: Vec<u32>,
    filas: Vec<[Ct; N]>,
}

impl<const N: usize> Tabla<N> {
    fn nueva(cuantas: usize) -> Self {
        Tabla {
            donde: vec![0; cuantas],
            filas: Vec::new(),
        }
    }

    /// La fila de `c`; un valor de mas usa la ultima.
    #[inline(always)]
    fn fila(&mut self, c: usize) -> &mut [Ct; N] {
        let ultima = self.donde.len() - 1;
        let donde = &mut self.donde[c.min(ultima)];
        if *donde == 0 {
            *donde = Self::otra(&mut self.filas);
        }
        &mut self.filas[*donde as usize - 1]
    }

    #[cold]
    fn otra(filas: &mut Vec<[Ct; N]>) -> u32 {
        // Crece de cuarto en cuarto: al doble sobraria la mitad.
        if filas.len() == filas.capacity() {
            filas.reserve_exact((filas.len() / 4).max(16));
        }
        filas.push([0; N]);
        filas.len() as u32
    }
}

/// Columna entera con K entradas de contexto mezcladas, puerto de Col de
/// cm_entero.rs. Cada tabla tiene filas de N contadores; hay unos pesos del
/// mezclador por selector y nodo (el del sesgo empieza en 0).
struct Col<const N: usize> {
    tab: Vec<Tabla<N>>,
    w: Vec<[Pesos; N]>,
}

/// Lo que hace falta para un valor: la fila de cada contexto y los pesos de
/// su selector.
struct Filas<'a, const N: usize, const K: usize> {
    ct: [&'a mut [Ct; N]; K],
    w: &'a mut [Pesos; N],
}

impl<const N: usize, const K: usize> Filas<'_, N, K> {
    /// Un bit en el nodo `node`. `cod` lo codifica, o lo descodifica, con su
    /// probabilidad, y devuelve cual es: codificador y descodificador hacen
    /// la misma cuenta porque es esta. Espejo de Col::bit de cm_entero.rs:
    /// con K = 1 va directo al contador (p12 = p >> 4 recortada a [1, 4095],
    /// sin mezclador); con K > 1 estira las probabilidades de las K entradas,
    /// anade el sesgo 256, mezcla con punto = suma(x*w) >> 16, p =
    /// squash(punto), codifica con la p recortada, y actualiza los pesos con
    /// err = (bit << 12) - p y tasa LR_MEZCLA sobre >> 14 antes de actualizar
    /// los contadores. El err usa la p SIN recortar y la codificacion la
    /// recortada, exactamente como cm_entero.rs.
    #[inline(always)]
    fn bit<E>(&mut self, node: usize, cod: impl FnOnce(u32) -> Result<bool, E>) -> Result<bool, E> {
        // Los nodos salen de `put_u` y `get_u`, nunca de la cinta: con esta
        // comprobacion sobran las de cada tabla.
        assert!(node < N);
        if K == 1 {
            let ct = &mut self.ct[0][node];
            let y = cod(((prob(*ct) as u32) >> 4).clamp(1, 4095))?;
            *ct = visto(*ct, y);
            return Ok(y);
        }
        let w = &mut self.w[node];
        let mut cts = [0; K];
        let mut xs = [0i32; K];
        let mut dot = 256 * i64::from(w[K]);
        for i in 0..K {
            cts[i] = self.ct[i][node];
            xs[i] = i32::from(ST[(prob(cts[i]) >> 4) as usize]);
            dot += i64::from(xs[i]) * i64::from(w[i]);
        }
        let p0 = squash_i((dot >> 16) as i32);
        let y = cod(p0.clamp(1, 4095) as u32)?;
        // |x| <= 2047 y |err| <= 4095: el producto cabe en 32 bits.
        let err = ((i32::from(y) << 12) - p0) * LR_MEZCLA;
        for i in 0..K {
            w[i] += (xs[i] * err) >> 14;
        }
        w[K] += (256 * err) >> 14;
        for i in 0..K {
            self.ct[i][node] = visto(cts[i], y);
        }
        Ok(y)
    }

    #[inline(always)]
    fn enc(&mut self, rc: &mut RcEnc, node: usize, y: bool) {
        let Ok(_) = self.bit(node, |p| {
            rc.bit_p(p, y);
            Ok::<_, std::convert::Infallible>(y)
        });
    }

    #[inline(always)]
    fn dec(&mut self, rc: &mut RcDec, node: usize) -> io::Result<bool> {
        self.bit(node, |p| rc.bit_p(p))
    }
}

impl<const K: usize> Filas<'_, NODES, K> {
    /// Codifica v sin signo: unario adaptativo por los nodos 0..=n, los
    /// min(n-1, MBITS) bits altos de mantisa por el arbol 66 + n*8 + nodo y
    /// el resto de la mantisa en bits directos. Espejo de put_u de
    /// cm_entero.rs (alli el resto se contaba a 1 bit; aqui lo lleva
    /// RcEnc::direct).
    fn put_u(&mut self, rc: &mut RcEnc, v: u64) {
        let n = (64 - v.leading_zeros()) as usize;
        for i in 0..n {
            self.enc(rc, i, true);
        }
        self.enc(rc, n, false);
        if n >= 2 {
            let nb = n as u32 - 1;
            let hi = nb.min(MBITS);
            let mut node = 1usize;
            for kk in 0..hi {
                let b = (v >> (nb - 1 - kk)) & 1 == 1;
                self.enc(rc, 66 + n * 8 + node, b);
                node = node * 2 + b as usize;
            }
            let restantes = nb - hi;
            if restantes > 0 {
                rc.direct(v & ((1u64 << restantes) - 1), restantes);
            }
        }
    }

    /// Espejo de put_u. Un unario de mas de 64 unos (solo posible en un
    /// flujo corrupto) es error InvalidData, nunca un acceso fuera de
    /// rango: los nodos unarios llegan a 65.
    fn get_u(&mut self, rc: &mut RcDec) -> io::Result<u64> {
        let mut n: usize = 0;
        while self.dec(rc, n)? {
            n += 1;
            if n >= 65 {
                return Err(corrupto("unario mayor que 64"));
            }
        }
        if n < 2 {
            return Ok(n as u64);
        }
        let nb = n as u32 - 1;
        let hi = nb.min(MBITS);
        let mut alto: u64 = 1;
        let mut node = 1usize;
        for _ in 0..hi {
            let b = self.dec(rc, 66 + n * 8 + node)?;
            alto = (alto << 1) | u64::from(b);
            node = 2 * node + b as usize;
        }
        let restantes = nb - hi;
        let bajo = if restantes > 0 {
            rc.direct(restantes)?
        } else {
            0
        };
        Ok((alto << restantes) | bajo)
    }
}

/// Llama con las filas de los contextos `$ctx`, con K resuelto al compilar.
macro_rules! con_filas {
    ($col:expr, $ctx:expr, $ms:expr, |$f:ident| $hace:expr) => {
        match $col.tab.len() {
            1 => {
                let mut $f = $col.filas::<1>($ctx, $ms);
                $hace
            }
            2 => {
                let mut $f = $col.filas::<2>($ctx, $ms);
                $hace
            }
            3 => {
                let mut $f = $col.filas::<3>($ctx, $ms);
                $hace
            }
            4 => {
                let mut $f = $col.filas::<4>($ctx, $ms);
                $hace
            }
            CONTEXTOS => {
                let mut $f = $col.filas::<CONTEXTOS>($ctx, $ms);
                $hace
            }
            _ => unreachable!("ninguna columna tiene mas contextos"),
        }
    };
}

impl<const N: usize> Col<N> {
    /// Constructor espejo de Col::new de cm_entero.rs (lims fijas a 60).
    fn nueva(cards: &[usize], mixsel: usize) -> Self {
        let k = cards.len();
        let mut w = [(65536 / k as i32).max(16384); CONTEXTOS + 1];
        w[k] = 0;
        Col {
            tab: cards.iter().map(|&c| Tabla::nueva(c)).collect(),
            w: vec![[w; N]; mixsel],
        }
    }

    #[inline(always)]
    fn filas<const K: usize>(&mut self, ctx: &[usize], ms: usize) -> Filas<'_, N, K> {
        let ultimo = self.w.len() - 1;
        let mut cada = self.tab.iter_mut().zip(ctx);
        Filas {
            ct: std::array::from_fn(|_| {
                let (tabla, &c) = cada.next().expect("un contexto por tabla");
                tabla.fila(c)
            }),
            w: &mut self.w[ms.min(ultimo)],
        }
    }
}

impl Col<NODES> {
    fn put_u(&mut self, rc: &mut RcEnc, ctx: &[usize], ms: usize, v: u64) {
        con_filas!(self, ctx, ms, |f| f.put_u(rc, v))
    }

    fn get_u(&mut self, rc: &mut RcDec, ctx: &[usize], ms: usize) -> io::Result<u64> {
        con_filas!(self, ctx, ms, |f| f.get_u(rc))
    }

    /// Codifica v con signo mediante zigzag: ((v << 1) ^ (v >> 63)), que
    /// mapea 0 a 0, -1 a 1, 1 a 2, -2 a 3 y asi de forma continua. Igual
    /// que put_s de cm_entero.rs.
    fn put_s(&mut self, rc: &mut RcEnc, ctx: &[usize], ms: usize, v: i64) {
        let z = ((v as u64) << 1) ^ ((v >> 63) as u64);
        self.put_u(rc, ctx, ms, z);
    }

    /// Espejo de put_s (zigzag inverso).
    fn get_s(&mut self, rc: &mut RcDec, ctx: &[usize], ms: usize) -> io::Result<i64> {
        let z = self.get_u(rc, ctx, ms)?;
        let signo = -((z & 1) as i64);
        Ok(((z >> 1) as i64) ^ signo)
    }
}

/// Las banderas solo usan un nodo.
impl Col<1> {
    /// Codifica una bandera: bit en el nodo 0 con selector 0 (mixsel 1),
    /// como flag() de cm_entero.rs llamado desde fn f de model.rs.
    fn flag_enc(&mut self, rc: &mut RcEnc, ctx: &[usize], y: bool) {
        con_filas!(self, ctx, 0, |f| f.enc(rc, 0, y))
    }

    /// Espejo de flag_enc.
    fn flag_dec(&mut self, rc: &mut RcDec, ctx: &[usize]) -> io::Result<bool> {
        con_filas!(self, ctx, 0, |f| f.dec(rc, 0))
    }
}

/// Simbolo categorico: arbol binario completo de 8 bits con tres contextos,
/// todo adaptativo, puerto de Sym de cm_entero.rs. Es una columna con un
/// nodo por cada uno del arbol. Para el canal: contextos prev_ch,
/// prev_ch*256+prev_ch2 y el hash de orden 3 de model.rs.
type Sym = Col<256>;

impl Sym {
    /// Codifica v recorriendo el arbol del bit mas alto al mas bajo,
    /// espejo de Sym::put de cm_entero.rs.
    fn put(&mut self, rc: &mut RcEnc, ctx: &[usize; 3], v: u32) {
        let mut f = self.filas::<3>(ctx, 0);
        let mut node = 1usize;
        for i in (0..8).rev() {
            let y = (v >> i) & 1 == 1;
            f.enc(rc, node, y);
            node = node * 2 + y as usize;
        }
    }

    /// Espejo de put.
    fn get(&mut self, rc: &mut RcDec, ctx: &[usize; 3]) -> io::Result<u32> {
        let mut f = self.filas::<3>(ctx, 0);
        let mut node = 1usize;
        for _ in 0..8 {
            node = node * 2 + f.dec(rc, node)? as usize;
        }
        Ok(node as u32 - 256)
    }
}

// ---------- Columnas por nombre, con las cardinalidades de model.rs ----------

/// Las columnas, con sus cardinalidades EXACTAS, una por contexto, copiadas de
/// model.rs (el laboratorio las pasa en cada llamada; aqui viven en un solo
/// sitio para que codificador y decodificador no puedan discrepar).
const COLUMNAS: [(&str, &[usize]); 64] = [
    // sobre
    ("tipada", &[1]),
    ("lf", &[1]),
    ("ingest+1", &[1]),
    ("ingest_d", &[1]),
    ("conn=", &[8]),
    ("conn_v", &[1]),
    ("shard=", &[8]),
    ("shard_v", &[1]),
    ("gen=", &[8]),
    ("gen_v", &[1]),
    ("seq+1", &[1]),
    ("seq_d", &[1]),
    ("mono_d", &[16, 16 * 64, 256, 16 * 8 * 16, 16 * 64]),
    ("utc_r", &[1]),
    ("dec=", &[1]),
    ("dec_v", &[1]),
    // bookTicker
    ("bt_T", &[1, 256]),
    ("bt_ET", &[1]),
    ("bt_u", &[1, 256, 64, 64]),
    ("bt_b", &[1, 256]),
    ("bt_spr", &[2, 512]),
    ("bt_Bbk", &[2, 512]),
    ("bt_Abk", &[2, 512]),
    ("bt_B_same", &[64, 64 * 64, 256]),
    ("bt_A_same", &[64, 64 * 64, 256]),
    ("bt_B_new", &[64, 256]),
    ("bt_A_new", &[64, 256]),
    // depth
    ("d_pu=", &[1]),
    ("d_pu_v", &[1]),
    ("d_T", &[1, 256]),
    ("d_ET", &[1]),
    ("d_U", &[1, 256, 64]),
    ("d_u", &[1, 256, 64 * 64, 64]),
    ("d_n", &[2, 512, 2 * 64]),
    ("d_ex", &[8, 256 * 8]),
    ("d_pg", &[8, 256 * 8]),
    ("d_r0", &[2, 512]),
    ("d_p0", &[2]),
    ("d_rg", &[8, 256 * 8, 8 * 64, 2 * 16 * 16]),
    ("d_q0", &[16, 256 * 16]),
    ("d_qbt=", &[2]),
    ("d_qn0", &[2]),
    ("d_qd_bt", &[128]),
    ("d_rev", &[2, 512, 16 * 64]),
    ("d_qd", &[16 * 64, 256 * 64, 64 * 64]),
    ("d_qn", &[16 * 64, 256 * 64, 64 * 64]),
    // aggTrade
    ("at_a", &[1]),
    ("at_f", &[1]),
    ("at_lf", &[1]),
    ("at_m", &[2]),
    ("at_p", &[1]),
    ("at_q", &[1]),
    ("at_nq=", &[1]),
    ("at_nq", &[1]),
    ("at_ET", &[1]),
    ("at_T", &[1]),
    // markPrice
    ("mp_E", &[1]),
    ("mp_p", &[1]),
    ("mp_ap", &[1]),
    ("mp_P", &[1]),
    ("mp_i", &[1]),
    ("mp_r", &[1]),
    ("mp_T=", &[1]),
    ("mp_Tv", &[1]),
];

/// Que columna es la que se llama asi. Se resuelve al compilar, con [`c!`]:
/// un nombre mal escrito no compila.
const fn columna(nombre: &str) -> usize {
    let n = nombre.as_bytes();
    let mut i = 0;
    while i < COLUMNAS.len() {
        let c = COLUMNAS[i].0.as_bytes();
        let mut k = 0;
        while k < n.len() && k < c.len() && n[k] == c[k] {
            k += 1;
        }
        if k == n.len() && k == c.len() {
            return i;
        }
        i += 1;
    }
    panic!("no hay una columna con ese nombre")
}

macro_rules! c {
    ($nombre:literal) => {
        const { columna($nombre) }
    };
}

/// Familia de columnas, espejo del M de model.rs: cada columna se crea en la
/// primera llamada (como entry() de model.rs) y el canal es el Sym de 3
/// contextos. Codificador y decodificador mantienen cada uno su copia y
/// avanzan en el mismo orden.
struct Modelos {
    banderas: [Option<Box<Col<1>>>; COLUMNAS.len()],
    enteras: [Option<Box<Col<NODES>>>; COLUMNAS.len()],
    canal: Sym,
}

impl Modelos {
    fn nueva() -> Self {
        Modelos {
            banderas: [const { None }; COLUMNAS.len()],
            enteras: [const { None }; COLUMNAS.len()],
            canal: Sym::nueva(&[256, 256 * 256, 1 << 16], 1),
        }
    }

    /// Columna de bandera: solo usa el nodo 0.
    #[inline(always)]
    fn col_f(&mut self, cual: usize) -> &mut Col<1> {
        self.banderas[cual].get_or_insert_with(|| Box::new(Col::nueva(COLUMNAS[cual].1, 1)))
    }

    /// Columna de enteros. De los 64 selectores de pesos de model.rs, solo
    /// mono_d cambia el suyo; las demas usan siempre el mismo y les basta uno.
    #[inline(always)]
    fn col_e(&mut self, cual: usize) -> &mut Col<NODES> {
        self.enteras[cual].get_or_insert_with(|| {
            let mixsel = if cual == c!("mono_d") { MIXSEL_ENT } else { 1 };
            Box::new(Col::nueva(COLUMNAS[cual].1, mixsel))
        })
    }

    /// Codifica una bandera (Ms::f de model.rs: nodo 0, selector 0).
    fn f(&mut self, cual: usize, ctx: &[usize], rc: &mut RcEnc, y: bool) {
        self.col_f(cual).flag_enc(rc, ctx, y);
    }

    /// Decodifica una bandera (espejo de f).
    fn f_d(&mut self, cual: usize, ctx: &[usize], rc: &mut RcDec) -> io::Result<bool> {
        self.col_f(cual).flag_dec(rc, ctx)
    }

    /// Codifica un entero con signo (Ms::s de model.rs).
    fn s(&mut self, cual: usize, ctx: &[usize], ms: usize, rc: &mut RcEnc, v: i64) {
        self.col_e(cual).put_s(rc, ctx, ms, v);
    }

    /// Decodifica un entero con signo (espejo de s).
    fn s_d(&mut self, cual: usize, ctx: &[usize], ms: usize, rc: &mut RcDec) -> io::Result<i64> {
        self.col_e(cual).get_s(rc, ctx, ms)
    }

    /// Codifica un entero sin signo (Ms::u de model.rs).
    fn u(&mut self, cual: usize, ctx: &[usize], ms: usize, rc: &mut RcEnc, v: u64) {
        self.col_e(cual).put_u(rc, ctx, ms, v);
    }

    /// Decodifica un entero sin signo (espejo de u).
    fn u_d(&mut self, cual: usize, ctx: &[usize], ms: usize, rc: &mut RcDec) -> io::Result<u64> {
        self.col_e(cual).get_u(rc, ctx, ms)
    }

    /// Codifica el canal con el Sym de 8 bits y los 3 contextos de model.rs.
    fn canal_enc(&mut self, rc: &mut RcEnc, ctx: &[usize; 3], ch: u32) {
        self.canal.put(rc, ctx, ch);
    }

    /// Decodifica el canal (espejo de canal_enc).
    fn canal_dec(&mut self, rc: &mut RcDec, ctx: &[usize; 3]) -> io::Result<u32> {
        self.canal.get(rc, ctx)
    }
}

// ---------- Utilidades numericas y de texto ----------

/// Longitud en bits de |v| (0 para v = 0): el laboratorio la usa como
/// contexto de magnitud (bl(old), bl(s.bq), bl(prev_dm)). Devuelve usize
/// como en model.rs.
fn bl(v: i64) -> usize {
    (64 - v.unsigned_abs().leading_zeros()) as usize
}

/// Parsea un decimal JSON exacto a (valor en ticks, decimales). Copiada del
/// laboratorio: rechaza "+1", ".5", "01", "-0", "1e3" y los desbordes de
/// i64; el valor devuelto reescribe byte a byte el original (ver Poner).
fn dec(s: &str) -> Option<(i64, u8)> {
    let neg = s.starts_with('-');
    let t = if neg { &s[1..] } else { s };
    let (ip, fp) = match t.find('.') {
        Some(i) => (&t[..i], &t[i + 1..]),
        None => (t, ""),
    };
    if ip.is_empty() || (ip.len() > 1 && ip.starts_with('0')) {
        return None;
    }
    if !ip.bytes().all(|c| c.is_ascii_digit()) || !fp.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut v: i64 = 0;
    for c in ip.bytes().chain(fp.bytes()) {
        v = v.checked_mul(10)?.checked_add((c - b'0') as i64)?;
    }
    if neg {
        if v == 0 {
            return None;
        }
        v = -v;
    }
    Some((v, fp.len() as u8))
}

/// Escapa una cadena como lo hace serde_json compacto: " y \ con barra,
/// controles con \b \t \n \f \r o \u00xx (hex minuscula), el resto tal cual
/// (los caracteres no ASCII se copian intactos porque la entrada es UTF-8
/// valido). Con esto la reconstruccion coincide con la serializacion del
/// capturador.
fn escapar_json(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{0c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let b = c as u32;
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 15) as usize] as char);
            }
            c => out.push(c),
        }
    }
}

/// Escribe una cadena JSON entre comillas y escapada.
fn cad_json(s: &str, out: &mut String) {
    out.push('"');
    escapar_json(s, out);
    out.push('"');
}

/// Hex decimal minuscula (para el SHA256 del informe).
fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 15) as usize] as char);
    }
    s
}

/// Cuerpo de la linea sin su LF final (si lo tiene).
fn sin_lf(linea: &[u8]) -> &[u8] {
    if linea.ends_with(b"\n") {
        &linea[..linea.len() - 1]
    } else {
        linea
    }
}

// ---------- Lectura y escritura binarias con posicion ----------

/// Lee exactamente buf.len() bytes y avanza el contador de posicion.
fn leer_exacto<R: Read>(rd: &mut R, buf: &mut [u8], pos: &mut u64) -> io::Result<()> {
    rd.read_exact(buf)?;
    *pos += buf.len() as u64;
    Ok(())
}

/// Lee un entero little endian y avanza la posicion.
fn leer_u64<R: Read>(rd: &mut R, pos: &mut u64) -> io::Result<u64> {
    let mut b = [0u8; 8];
    leer_exacto(rd, &mut b, pos)?;
    Ok(u64::from_le_bytes(b))
}

fn leer_i64<R: Read>(rd: &mut R, pos: &mut u64) -> io::Result<i64> {
    Ok(leer_u64(rd, pos)? as i64)
}

fn leer_u32<R: Read>(rd: &mut R, pos: &mut u64) -> io::Result<u32> {
    let mut b = [0u8; 4];
    leer_exacto(rd, &mut b, pos)?;
    Ok(u32::from_le_bytes(b))
}

/// Lee una cadena (longitud u32 + bytes). Reserva con try_reserve_exact para
/// que una longitud corrupta y enorme sea Err y no un aborto de asignacion.
fn leer_cadena<R: Read>(rd: &mut R, pos: &mut u64) -> io::Result<String> {
    let mut b = [0u8; 4];
    leer_exacto(rd, &mut b, pos)?;
    let n = u32::from_le_bytes(b) as usize;
    if n > TOPE_CADENA {
        return Err(corrupto("cadena de la tabla demasiado grande"));
    }
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "cadena demasiado grande"))?;
    v.resize(n, 0);
    leer_exacto(rd, &mut v, pos)?;
    String::from_utf8(v)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "cadena no es utf8"))
}

/// Escribe una cadena con longitud u32 y bytes.
fn escribir_cadena(s: &str, out: &mut Vec<u8>) -> io::Result<()> {
    if s.len() > u32::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "cadena demasiado larga para la tabla",
        ));
    }
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Error de dato invalido o corrupto con su motivo.
fn corrupto(msj: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msj)
}

// ---------- Estado por bloque, espejo de las variables de model.rs ----------

/// La cuenta con la que buscan los diccionarios del estado, que se consultan
/// varias veces por linea: una multiplicacion por cada ocho bytes. La de la
/// biblioteca protege de quien elige las claves para que choquen; estas salen
/// de una cinta propia, y su huella ya dice si alguien la toco.
#[derive(Clone, Default)]
struct Cuenta(u64);

impl Cuenta {
    #[inline(always)]
    fn junta(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl std::hash::Hasher for Cuenta {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes.chunks(8) {
            let mut x = [0; 8];
            x[..b.len()].copy_from_slice(b);
            self.junta(u64::from_le_bytes(x));
        }
    }
    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.junta(u64::from(x));
    }
    #[inline]
    fn write_i64(&mut self, x: i64) {
        self.junta(x as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        // Lo mejor mezclado esta arriba, y el diccionario mira tambien abajo.
        self.0 ^ (self.0 >> 32)
    }
}

type Mapa<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Cuenta>>;

/// Apunta el valor de un simbolo sin copiar su nombre si ya estaba.
fn apunta<V>(mapa: &mut Mapa<String, V>, simbolo: &str, v: V) {
    match mapa.get_mut(simbolo) {
        Some(x) => *x = v,
        None => {
            mapa.insert(simbolo.to_string(), v);
        }
    }
}

/// Los decimales de cada campo de un canal.
#[derive(Default)]
struct Decimales([Option<u8>; 15]);

impl Decimales {
    fn de(&mut self, campo: &str) -> &mut Option<u8> {
        const CAMPOS: [&str; 15] = [
            "b", "B", "a", "A", "dp0", "dq0", "dp1", "dq1", "p", "q", "nq", "ap", "P", "i", "r",
        ];
        let i = CAMPOS.iter().position(|c| *c == campo);
        &mut self.0[i.expect("campo con decimales")]
    }
}

/// Estado por canal (espejo del Ch de model.rs). Cada canal de depth es un
/// simbolo, asi que el libro por canal equivale al libro por simbolo. El
/// campo t (la ultima T del canal) alimenta el contexto bl(t - s.t) de bt_u
/// y dtl de d_U/d_u; dbq y daq son los deltas de cantidad anteriores que
/// usan bt_B_same y bt_A_same.
#[derive(Default)]
struct CanalEstado {
    conn: i64,
    shard: i64,
    generacion: Option<i64>,
    u: i64,
    b: i64,
    spr: i64,
    bq: i64,
    aq: i64,
    dbq: i64,
    daq: i64,
    t: i64,
    lat: i64,
    e: i64,
    /// Decimales por (canal, campo), como pide el encargo: bt usa b, B, a, A;
    /// depth usa dp0, dq0, dp1, dq1; aggTrade usa p, q, nq; markPrice usa
    /// p, ap, P, i, r.
    dec: Decimales,
    bids: Libro,
    asks: Libro,
    /// Ultimo delta de cantidad de depth por lado (contexto de d_qd).
    dq: [i64; 2],
    agg: i64,
    l: i64,
    mp: [i64; 6],
}

/// Estado global del bloque (espejo de las variables sueltas del main de
/// model.rs). Reiniciado en cada bloque junto con los modelos. prev_mono,
/// conn_mono, conn_umono y gmax_mono van en unidades de 100 ns (m100), las
/// mismas del laboratorio (model.rs: c.mono * 100 = ns).
#[derive(Default)]
struct Estado {
    canales: Vec<CanalEstado>,
    prev_ch: u32,
    prev_ch2: u32,
    prev_ch3: u32,
    prev_ing: i64,
    prev_mono: i64,
    prev_dm: i64,
    prev_conn: i64,
    /// Tipo de la linea anterior (para el cuarto contexto de mono_d).
    prev_tid: u32,
    /// bl(niveles de la depth anterior) recortado a 15 (idem).
    prev_sz: usize,
    /// Desfase mono -> utc aprendido por utc_r.
    off: i64,
    /// Maximo u global (contador de Binance compartido por bt y depth) y el
    /// m100 en que se actualizo por ultima vez (contexto de d_u).
    gmax_u: i64,
    gmax_mono: i64,
    /// Ultimo seq por conexion.
    conn_seq: Mapa<i64, i64>,
    /// Ultimo u por conexion y su m100 (contexto de bt_u: cu y cum).
    conn_u: Mapa<i64, i64>,
    conn_umono: Mapa<i64, i64>,
    /// Ultimo m100 de cada conexion (cmono, quinto contexto de mono_d).
    conn_mono: Mapa<i64, i64>,
    /// Mejor punta por simbolo segun bookTicker: (b, B, a, A).
    bt_top: Mapa<String, (i64, i64, i64, i64)>,
    /// Canal de depth por simbolo (para bt_Bbk y bt_Abk).
    sym_dch: Mapa<String, u32>,
}

impl Estado {
    fn nuevo() -> Self {
        Estado {
            prev_conn: CONN_INICIAL,
            ..Default::default()
        }
    }
}

// ---------- Linea tipada ----------

/// Un nivel de depth tal como viene en la linea.
struct Nivel {
    p: i64,
    q: i64,
    dp: u8,
    dq: u8,
}

/// Carga util tipada con los decimales de cada campo. Los campos constantes
/// o deducibles (e, st, ps, s, stream) no se guardan: la reconstruccion los
/// saca de la plantilla y de la tabla de canales.
enum Datos {
    BookTicker {
        u: i64,
        b: i64,
        bq: i64,
        a: i64,
        aq: i64,
        t: i64,
        e: i64,
        db: u8,
        dbq: u8,
        da: u8,
        daq: u8,
    },
    Depth {
        e: i64,
        t: i64,
        uu: i64,
        u: i64,
        pu: i64,
        niveles: [Vec<Nivel>; 2],
    },
    Agg {
        e: i64,
        a: i64,
        p: i64,
        q: i64,
        nq: i64,
        f: i64,
        l: i64,
        t: i64,
        m: bool,
        dp: u8,
        dq: u8,
        dnq: u8,
    },
    Mark {
        e: i64,
        t: i64,
        /// p, ap, P, i, r en ticks.
        v: [i64; 5],
        d: [u8; 5],
    },
}

/// Linea tipada completa. stream, simbolo y ruta son los del sobre y solo
/// los usa el codificador para resolver el canal; la reconstruccion usa
/// siempre los de la tabla de canales (que en un canal nuevo salen de esta
/// misma linea). El campo se llama generacion porque "gen" es palabra
/// reservada en edition 2024 (arreglo A2 del consejo).
struct LineaTipada {
    stream: String,
    simbolo: String,
    ruta: String,
    conn: i64,
    generacion: Option<i64>,
    ing: i64,
    mono: i64,
    utc: i64,
    seq: i64,
    shard: i64,
    datos: Datos,
}

/// Tipo de stream por la segunda componente del nombre, como el laboratorio.
fn tipo_de_stream(stream: &str) -> Option<u32> {
    match stream.split('@').nth(1)? {
        "bookTicker" => Some(1),
        "depth" => Some(2),
        "aggTrade" => Some(3),
        "markPrice" => Some(4),
        _ => None,
    }
}

/// Parsea y valida una linea como tipada (sin LF). No toca ningun estado.
/// Devuelve None si la linea no encaja en las plantillas. La pertenencia y
/// el orden exactos de las claves del sobre y de la carga no se comprueban
/// aqui: la reconstruccion canonica se compara byte a byte contra el
/// original y cualquier diferencia manda la linea a respaldo (el
/// laboratorio comprobaba la secuencia de claves porque comparaba sobre el
/// payload suelto; aqui la comparacion es sobre la linea entera).
fn tipar(body: &[u8]) -> Option<LineaTipada> {
    let j: Value = serde_json::from_slice(body).ok()?;
    let o = j.as_object()?;
    if o.len() != 12 {
        return None;
    }
    let stream = o.get("stream")?.as_str()?;
    let simbolo = o.get("symbol")?.as_str()?;
    let conn = o.get("connection")?.as_i64()?;
    // depth_generation: null o entero no negativo. El mapa del laboratorio
    // (0 = null, g + 1 si esta) no representa negativos, asi que van a
    // respaldo en lugar de arriesgar una ida y vuelta rota.
    let generacion = match o.get("depth_generation")? {
        Value::Null => None,
        v => match v.as_i64() {
            Some(g) if g >= 0 => Some(g),
            _ => return None,
        },
    };
    let ing = o.get("ingest_seq")?.as_i64()?;
    if o.get("kind")?.as_str()? != "frame" {
        return None;
    }
    let payload = o.get("payload")?.as_str()?;
    let mono = o.get("recv_mono_ns")?.as_i64()?;
    let utc = o.get("recv_utc_ms")?.as_i64()?;
    let ruta = o.get("route")?.as_str()?;
    let seq = o.get("seq")?.as_i64()?;
    let shard = o.get("shard")?.as_i64()?;
    if mono % MONO_PASO != 0 {
        return None;
    }
    let tid = tipo_de_stream(stream)?;
    let p: Value = serde_json::from_str(payload).ok()?;
    if p.get("stream")?.as_str()? != stream {
        return None;
    }
    let d = p.get("data")?.as_object()?;
    let datos = match tid {
        1 => {
            let u = d.get("u")?.as_i64()?;
            let (b, db) = dec(d.get("b")?.as_str()?)?;
            let (bq, dbq) = dec(d.get("B")?.as_str()?)?;
            let (a, da) = dec(d.get("a")?.as_str()?)?;
            let (aq, daq) = dec(d.get("A")?.as_str()?)?;
            let t = d.get("T")?.as_i64()?;
            let e = d.get("E")?.as_i64()?;
            Datos::BookTicker {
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
            }
        }
        2 => {
            let e = d.get("E")?.as_i64()?;
            let t = d.get("T")?.as_i64()?;
            let uu = d.get("U")?.as_i64()?;
            let u = d.get("u")?.as_i64()?;
            let pu = d.get("pu")?.as_i64()?;
            let mut niveles: [Vec<Nivel>; 2] = [Vec::new(), Vec::new()];
            for (si, k) in ["b", "a"].iter().enumerate() {
                let mut previo: Option<i64> = None;
                for x in d.get(*k)?.as_array()? {
                    let arr = x.as_array()?;
                    if arr.len() != 2 {
                        return None;
                    }
                    let (pp, dp) = dec(arr[0].as_str()?)?;
                    let (qq, dq) = dec(arr[1].as_str()?)?;
                    // d_rg cuenta claves entre el nivel previo y este: exige
                    // niveles estrictamente ascendentes por lado, que es como
                    // llega la cinta medida. El que no lo sea va a respaldo.
                    if let Some(q) = previo {
                        if pp <= q {
                            return None;
                        }
                    }
                    previo = Some(pp);
                    niveles[si].push(Nivel {
                        p: pp,
                        q: qq,
                        dp,
                        dq,
                    });
                }
            }
            Datos::Depth {
                e,
                t,
                uu,
                u,
                pu,
                niveles,
            }
        }
        3 => {
            let e = d.get("E")?.as_i64()?;
            let a = d.get("a")?.as_i64()?;
            let (p, dp) = dec(d.get("p")?.as_str()?)?;
            let (q, dq) = dec(d.get("q")?.as_str()?)?;
            let (nq, dnq) = dec(d.get("nq")?.as_str()?)?;
            let f = d.get("f")?.as_i64()?;
            let l = d.get("l")?.as_i64()?;
            let t = d.get("T")?.as_i64()?;
            let m = d.get("m")?.as_bool()?;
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
                dp,
                dq,
                dnq,
            }
        }
        _ => {
            let e = d.get("E")?.as_i64()?;
            let t = d.get("T")?.as_i64()?;
            let mut v = [0i64; 5];
            let mut dd = [0u8; 5];
            for (k, nm) in ["p", "ap", "P", "i", "r"].iter().enumerate() {
                let (x, dx) = dec(d.get(*nm)?.as_str()?)?;
                v[k] = x;
                dd[k] = dx;
            }
            Datos::Mark { e, t, v, d: dd }
        }
    };
    Some(LineaTipada {
        stream: stream.to_string(),
        simbolo: simbolo.to_string(),
        ruta: ruta.to_string(),
        conn,
        generacion,
        ing,
        mono,
        utc,
        seq,
        shard,
        datos,
    })
}

/// Una linea leida por la plantilla con la que escribe el capturador, que es
/// como vienen casi todas: diez veces mas deprisa que entender el JSON dos
/// veces. Solo da por buena la que [`reconstruir_linea`] volveria a escribir
/// igual, con los mismos valores que [`tipar`]; ante cualquier diferencia,
/// `None`, y decide `tipar`.
fn por_plantilla(body: &[u8]) -> Option<LineaTipada> {
    let mut c = Cursor(body);
    c.pasa("{\"connection\":")?;
    let conn = c.entero()?;
    c.pasa(",\"depth_generation\":")?;
    let generacion = match c.pasa("null") {
        Some(()) => None,
        None => Some(c.entero().filter(|g| *g >= 0)?),
    };
    c.pasa(",\"ingest_seq\":")?;
    let ing = c.entero()?;
    c.pasa(r#","kind":"frame","payload":"{\"stream\":\""#)?;
    let stream = c.nombre()?;
    c.pasa(r#"\",\"data\":{\"e\":\""#)?;
    let (en_carga, datos) = match tipo_de_stream(stream)? {
        1 => {
            c.pasa(r#"bookTicker\",\"u\":"#)?;
            let u = c.entero()?;
            let s = c.dos_simbolos()?;
            c.pasa(r#",\"b\":\""#)?;
            let (b, db) = c.decimal()?;
            c.pasa(r#"\",\"B\":\""#)?;
            let (bq, dbq) = c.decimal()?;
            c.pasa(r#"\",\"a\":\""#)?;
            let (a, da) = c.decimal()?;
            c.pasa(r#"\",\"A\":\""#)?;
            let (aq, daq) = c.decimal()?;
            c.pasa(r#"\",\"T\":"#)?;
            let t = c.entero()?;
            c.pasa(r#",\"E\":"#)?;
            let e = c.entero()?;
            let datos = Datos::BookTicker {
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
            };
            (s, datos)
        }
        2 => {
            c.pasa(r#"depthUpdate\",\"E\":"#)?;
            let e = c.entero()?;
            c.pasa(r#",\"T\":"#)?;
            let t = c.entero()?;
            let s = c.dos_simbolos()?;
            c.pasa(r#",\"U\":"#)?;
            let uu = c.entero()?;
            c.pasa(r#",\"u\":"#)?;
            let u = c.entero()?;
            c.pasa(r#",\"pu\":"#)?;
            let pu = c.entero()?;
            let mut lado = |clave| {
                c.pasa(clave)?;
                let mut niveles: Vec<Nivel> = Vec::new();
                while c.pasa("]").is_none() {
                    if !niveles.is_empty() {
                        c.pasa(",")?;
                    }
                    c.pasa(r#"[\""#)?;
                    let (p, dp) = c.decimal()?;
                    c.pasa(r#"\",\""#)?;
                    let (q, dq) = c.decimal()?;
                    c.pasa(r#"\"]"#)?;
                    if niveles.last().is_some_and(|n| p <= n.p) {
                        return None;
                    }
                    niveles.push(Nivel { p, q, dp, dq });
                }
                Some(niveles)
            };
            let niveles = [lado(r#",\"b\":["#)?, lado(r#",\"a\":["#)?];
            let datos = Datos::Depth {
                e,
                t,
                uu,
                u,
                pu,
                niveles,
            };
            (s, datos)
        }
        // Las demas son una de cada cien.
        _ => return None,
    };
    // El simbolo de la carga tiene que ser el del sobre, que viene al final.
    c.pasa(r#",\"st\":1}}","recv_mono_ns":"#)?;
    let mono = c.entero().filter(|m| m % MONO_PASO == 0)?;
    c.pasa(",\"recv_utc_ms\":")?;
    let utc = c.entero()?;
    c.pasa(",\"route\":\"")?;
    let ruta = c.nombre()?;
    c.pasa("\",\"seq\":")?;
    let seq = c.entero()?;
    c.pasa(",\"shard\":")?;
    let shard = c.entero()?;
    c.pasa(",\"stream\":\"")?;
    if c.nombre()? != stream {
        return None;
    }
    c.pasa("\",\"symbol\":\"")?;
    let simbolo = c.nombre()?;
    c.pasa("\"}")?;
    (c.0.is_empty() && simbolo == en_carga).then(|| LineaTipada {
        stream: stream.to_string(),
        simbolo: simbolo.to_string(),
        ruta: ruta.to_string(),
        conn,
        generacion,
        ing,
        mono,
        utc,
        seq,
        shard,
        datos,
    })
}

/// Lo que queda por leer de una linea.
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    /// Pasa por encima de `texto` si es lo que viene.
    #[inline(always)]
    fn pasa(&mut self, texto: &str) -> Option<()> {
        self.0 = self.0.strip_prefix(texto.as_bytes())?;
        Some(())
    }

    /// Las cifras que vienen, sumadas a `v`, y cuantas son.
    #[inline(always)]
    fn cifras(&mut self, mut v: i64) -> Option<(i64, usize)> {
        let mut n = 0;
        while let Some(b @ b'0'..=b'9') = self.0.get(n) {
            v = v.checked_mul(10)?.checked_add(i64::from(b - b'0'))?;
            n += 1;
        }
        self.0 = &self.0[n..];
        Some((v, n))
    }

    /// Un entero escrito como lo escribe el capturador: sin ceros delante y
    /// sin -0.
    #[inline]
    fn entero(&mut self) -> Option<i64> {
        let negativo = self.pasa("-").is_some();
        let cero = self.0.first() == Some(&b'0');
        let (v, n) = self.cifras(0)?;
        let vale = if cero { n == 1 && !negativo } else { n > 0 };
        vale.then_some(if negativo { -v } else { v })
    }

    /// Un decimal y con cuantas cifras detras del punto: como `dec`.
    #[inline]
    fn decimal(&mut self) -> Option<(i64, u8)> {
        let negativo = self.pasa("-").is_some();
        let cero = self.0.first() == Some(&b'0');
        let (v, n) = self.cifras(0)?;
        if n == 0 || cero && n > 1 {
            return None;
        }
        let (v, d) = match self.pasa(".") {
            Some(()) => self.cifras(v).filter(|x| (1..=30).contains(&x.1))?,
            None => (v, 0),
        };
        if negativo && v == 0 {
            return None;
        }
        Some((if negativo { -v } else { v }, d as u8))
    }

    /// El simbolo, que en la carga viene dos veces.
    fn dos_simbolos(&mut self) -> Option<&'a str> {
        self.pasa(r#",\"s\":\""#)?;
        let s = self.nombre()?;
        self.pasa(r#"\",\"ps\":\""#)?;
        let ps = self.nombre()?;
        self.pasa(r#"\""#)?;
        (s == ps).then_some(s)
    }

    /// Un nombre sin nada que escapar, hasta sus comillas o la barra que las
    /// lleva delante dentro de la carga.
    #[inline]
    fn nombre(&mut self) -> Option<&'a str> {
        let resto = self.0;
        let n = resto.iter().position(|b| matches!(b, b'"' | b'\\'))?;
        let nombre = &resto[..n];
        if !nombre.iter().all(|b| matches!(b, 0x20..=0x7E)) {
            return None;
        }
        self.0 = &resto[n..];
        std::str::from_utf8(nombre).ok()
    }
}

// ---------- Reconstruccion de la linea ----------

/// Reconstruye el texto exacto de la linea (sin LF) desde la entrada de la
/// tabla de canales y los valores tipados. Plantillas identicas a las del
/// laboratorio: envoltorio alfabetico de 12 claves y carga util en el orden
/// de campos de Binance.
fn reconstruir_linea(can: &CanalTabla, l: &LineaTipada) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    escribir_linea(can, l, &mut out);
    out
}

/// Como reconstruir_linea, al final de `out`. La carga util va dentro del
/// sobre como una cadena, asi que sus comillas se escriben ya con su barra.
fn escribir_linea(can: &CanalTabla, l: &LineaTipada, out: &mut Vec<u8>) {
    macro_rules! pon {
        ($($x:expr),+) => {{ $( $x.poner(out); )+ }};
    }
    let (simbolo, en_carga) = (&can.textos.simbolo[..], &can.textos.simbolo_en_carga[..]);
    // sobre alfabetico de 12 claves, como el laboratorio
    pon!("{\"connection\":", l.conn, ",\"depth_generation\":");
    match l.generacion {
        Some(g) => pon!(g),
        None => pon!("null"),
    }
    pon!(",\"ingest_seq\":", l.ing);
    pon!(",\"kind\":\"frame\",\"payload\":\"");
    pon!(
        r#"{\"stream\":"#,
        can.textos.nombre_en_carga[..],
        r#",\"data\":"#
    );
    match &l.datos {
        Datos::BookTicker {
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
            pon!(r#"{\"e\":\"bookTicker\",\"u\":"#, *u);
            pon!(r#",\"s\":"#, en_carga, r#",\"ps\":"#, en_carga);
            pon!(r#",\"b\":\""#, (*b, *db), r#"\",\"B\":\""#, (*bq, *dbq));
            pon!(r#"\",\"a\":\""#, (*a, *da), r#"\",\"A\":\""#, (*aq, *daq));
            pon!(r#"\",\"T\":"#, *t, r#",\"E\":"#, *e);
        }
        Datos::Depth {
            e,
            t,
            uu,
            u,
            pu,
            niveles,
        } => {
            pon!(r#"{\"e\":\"depthUpdate\",\"E\":"#, *e, r#",\"T\":"#, *t);
            pon!(r#",\"s\":"#, en_carga, r#",\"ps\":"#, en_carga);
            pon!(r#",\"U\":"#, *uu, r#",\"u\":"#, *u, r#",\"pu\":"#, *pu);
            for (lado, lv) in [r#",\"b\":["#, r#",\"a\":["#].iter().zip(niveles) {
                pon!(lado);
                for (i, nv) in lv.iter().enumerate() {
                    pon!(if i > 0 { r#",[\""# } else { r#"[\""# });
                    pon!((nv.p, nv.dp), r#"\",\""#, (nv.q, nv.dq), r#"\"]"#);
                }
                pon!("]");
            }
        }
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
            dp,
            dq,
            dnq,
        } => {
            pon!(r#"{\"e\":\"aggTrade\",\"E\":"#, *e, r#",\"a\":"#, *a);
            pon!(r#",\"s\":"#, en_carga);
            pon!(r#",\"p\":\""#, (*p, *dp), r#"\",\"q\":\""#, (*q, *dq));
            pon!(r#"\",\"nq\":\""#, (*nq, *dnq), r#"\",\"f\":"#, *f);
            pon!(r#",\"l\":"#, *l, r#",\"T\":"#, *t, r#",\"m\":"#);
            pon!(if *m { "true" } else { "false" });
        }
        Datos::Mark { e, t, v, d } => {
            pon!(r#"{\"e\":\"markPriceUpdate\",\"E\":"#, *e);
            pon!(r#",\"s\":"#, en_carga);
            for ((nm, x), dx) in ["p", "ap", "P", "i", "r"].iter().zip(v).zip(d) {
                pon!(r#",\""#, nm, r#"\":\""#, (*x, *dx), r#"\""#);
            }
            pon!(r#",\"T\":"#, *t);
        }
    }
    pon!(r#",\"st\":1}}"#);
    pon!("\",\"recv_mono_ns\":", l.mono, ",\"recv_utc_ms\":", l.utc);
    pon!(",\"route\":", can.textos.ruta[..], ",\"seq\":", l.seq);
    pon!(
        ",\"shard\":",
        l.shard,
        ",\"stream\":",
        can.textos.nombre[..]
    );
    pon!(",\"symbol\":", simbolo, "}");
}

/// Lo que sabe escribirse al final de una linea.
trait Poner {
    fn poner(&self, out: &mut Vec<u8>);
}

impl Poner for str {
    #[inline(always)]
    fn poner(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self.as_bytes());
    }
}

impl Poner for i64 {
    #[inline]
    fn poner(&self, out: &mut Vec<u8>) {
        (*self, 0).poner(out);
    }
}

/// Un valor con sus decimales: la inversa exacta de dec.
impl Poner for (i64, u8) {
    fn poner(&self, out: &mut Vec<u8>) {
        let d = usize::from(self.1);
        // Un i64 tiene 19 cifras como mucho; con mas decimales, ceros delante.
        let mut b = [0u8; 280];
        let mut i = b.len();
        let mut v = self.0.unsigned_abs();
        let mut cifras = 0;
        while v > 0 || cifras <= d {
            if cifras == d && d > 0 {
                i -= 1;
                b[i] = b'.';
            }
            i -= 1;
            b[i] = b'0' + (v % 10) as u8;
            v /= 10;
            cifras += 1;
        }
        if self.0 < 0 {
            i -= 1;
            b[i] = b'-';
        }
        out.extend_from_slice(&b[i..]);
    }
}

// ---------- Decimales por (canal, campo) ----------

/// Nombres de los campos con decimales de cada tipo.
fn campo_precio(si: u32) -> &'static str {
    if si == 0 { "dp0" } else { "dp1" }
}

fn campo_cantidad(si: u32) -> &'static str {
    if si == 0 { "dq0" } else { "dq1" }
}

/// Codifica el decimal de un campo: bandera dec= (columna de model.rs para
/// bookTicker, una sola cardinalidad 1) y, si cambia, el valor con dec_v
/// (columna propia del codec: el laboratorio solo media coste y no lo
/// codificaba; el decodificador lo necesita para reescribir el numero).
fn dec_campo(dec: &mut Decimales, campo: &str, dv: u8, m: &mut Modelos, rc: &mut RcEnc) {
    let dec = dec.de(campo);
    let igual = *dec == Some(dv);
    m.f(c!("dec="), &[0], rc, igual);
    if !igual {
        m.u(c!("dec_v"), &[0], 1, rc, dv as u64);
        *dec = Some(dv);
    }
}

/// Espejo de dec_campo para el decodificador. Una bandera de igual sin
/// valor previo en el mapa solo puede venir de un flujo corrupto.
fn dec_campo_d(
    dec: &mut Decimales,
    campo: &str,
    m: &mut Modelos,
    rc: &mut RcDec,
) -> io::Result<u8> {
    let dec = dec.de(campo);
    if m.f_d(c!("dec="), &[0], rc)? {
        dec.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "dec= igual sin valor previo (flujo corrupto)",
            )
        })
    } else {
        let v = m.u_d(c!("dec_v"), &[0], 1, rc)?;
        if v > u8::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "decimal fuera de rango (flujo corrupto)",
            ));
        }
        let dv = v as u8;
        *dec = Some(dv);
        Ok(dv)
    }
}

// ---------- Codificador ----------

/// Entrada de la tabla de canales de un bloque: el stream, el simbolo del
/// sobre y la ruta. El simbolo y la ruta salen de la primera linea tipada
/// del canal en el bloque; las lineas posteriores cuyo simbolo o ruta
/// difieran no reconstruyen byte a byte y caen a respaldo. La bandera de
/// canal nuevo (primera aparicion del stream en el archivo) va en la
/// cabecera del bloque, junto a estos tres campos; el decodificador la
/// verifica contra su propio registro de streams vistos.
struct CanalTabla {
    /// Nombre del stream, p. ej. "btcusdt@bookTicker".
    nombre: String,
    /// Symbol del sobre, p. ej. "BTCUSDT".
    simbolo: String,
    /// Route del sobre, p. ej. "ws".
    ruta: String,
    textos: Textos,
}

/// Los de un canal tal como van en la linea: entre comillas y escapados, y
/// otra vez para los que van dentro de la carga util.
struct Textos {
    nombre: String,
    simbolo: String,
    ruta: String,
    nombre_en_carga: String,
    simbolo_en_carga: String,
}

impl CanalTabla {
    fn nuevo(nombre: String, simbolo: String, ruta: String) -> Self {
        let cadena = |x: &str| {
            let mut s = String::new();
            cad_json(x, &mut s);
            s
        };
        let en_carga = |x: &str| {
            let mut s = String::new();
            escapar_json(&cadena(x), &mut s);
            s
        };
        let textos = Textos {
            nombre: cadena(&nombre),
            simbolo: cadena(&simbolo),
            ruta: cadena(&ruta),
            nombre_en_carga: en_carga(&nombre),
            simbolo_en_carga: en_carga(&simbolo),
        };
        CanalTabla {
            nombre,
            simbolo,
            ruta,
            textos,
        }
    }
}

/// recv_utc_ms de una linea de respaldo, si se puede sacar. Solo alimenta el
/// indice de tiempos del bloque.
fn utc_de_linea(body: &[u8]) -> Option<i64> {
    let j: Value = serde_json::from_slice(body).ok()?;
    j.get("recv_utc_ms")?.as_i64()
}

/// Modelos, codificador de rango y estado compartido del modelo 3.
struct Flujo3 {
    modelos: Modelos,
    rc: RcEnc,
    est: Estado,
}

/// Quien escribe el flujo aritmetico de un bloque.
enum Flujo {
    Tres(Box<Flujo3>),
    Cuatro(Box<modelo4::Escritor>),
}

impl Flujo {
    fn nuevo(modelo: u8, lineas_por_bloque: u64) -> Self {
        if modelo == MODELO_4 {
            return Flujo::Cuatro(Box::new(modelo4::Escritor::nuevo(lineas_por_bloque)));
        }
        Flujo::Tres(Box::new(Flujo3 {
            modelos: Modelos::nueva(),
            rc: RcEnc::new(),
            est: Estado::nuevo(),
        }))
    }

    /// false si el modelo no sabe representarla: entonces no escribe nada y
    /// la linea es del respaldo.
    fn tipada(
        &mut self,
        ch: u32,
        tabla: &[CanalTabla],
        lt: &LineaTipada,
        tiene_lf: bool,
    ) -> io::Result<bool> {
        match self {
            Flujo::Tres(m) => {
                m.emitir_tipada(ch, lt, tiene_lf);
                Ok(true)
            }
            Flujo::Cuatro(m) => m.tipada(ch, tabla, lt, tiene_lf),
        }
    }

    /// Avisa de que la linea esta en el respaldo.
    fn respaldo(&mut self) {
        match self {
            Flujo::Tres(m) => m.modelos.f(c!("tipada"), &[0], &mut m.rc, false),
            Flujo::Cuatro(m) => m.respaldo(),
        }
    }

    fn fin(self) -> Vec<u8> {
        match self {
            Flujo::Tres(m) => m.rc.finish(),
            Flujo::Cuatro(m) => m.fin(),
        }
    }
}

/// Estado de codificacion de un bloque abierto: flujo aritmetico, respaldo
/// acumulado y tabla de canales. Todo se crea vacio al abrir el bloque y se
/// tira al cerrarlo. El SHA256 del bloque se acumula linea a linea sobre los
/// bytes originales (LF incluido) y va a la tabla de bloques de la cola.
struct BloqueEnc {
    flujo: Flujo,
    fb: Vec<u8>,
    n_fb: u64,
    n_lineas: u64,
    tabla: Vec<CanalTabla>,
    por_nombre: Mapa<String, u32>,
    primer_utc: Option<i64>,
    ultimo_utc: i64,
    sha: Sha256,
    /// Donde se vuelve a escribir cada linea para compararla.
    texto: Vec<u8>,
}

impl BloqueEnc {
    fn nuevo(modelo: u8, lineas_por_bloque: u64) -> Self {
        BloqueEnc {
            flujo: Flujo::nuevo(modelo, lineas_por_bloque),
            fb: Vec::new(),
            n_fb: 0,
            n_lineas: 0,
            tabla: Vec::new(),
            por_nombre: Mapa::default(),
            primer_utc: None,
            ultimo_utc: 0,
            sha: Sha256::new(),
            texto: Vec::new(),
        }
    }

    /// Procesa una linea (con su LF si lo tiene). Decide tipada o respaldo
    /// SIN tocar estado: primero tipa y reconstruye, compara byte a byte y
    /// solo entonces emite columnas y actualiza estado. Un canal nuevo que
    /// no cabe (el bloque ya llego a MAX_CANALES) va a respaldo, y tambien la
    /// que el modelo 4 no sabe representar.
    fn procesar(&mut self, linea: &[u8]) -> io::Result<()> {
        self.n_lineas += 1;
        self.sha.update(linea);
        let body = sin_lf(linea);
        let tiene_lf = linea.ends_with(b"\n");
        if let Some(lt) = por_plantilla(body).or_else(|| tipar(body)) {
            let resuelto = match self.por_nombre.get(&lt.stream) {
                Some(&ch) => {
                    let entrada = &self.tabla[ch as usize];
                    self.texto.clear();
                    escribir_linea(entrada, &lt, &mut self.texto);
                    (ch, self.texto == body)
                }
                None => {
                    if self.tabla.len() >= MAX_CANALES {
                        // El canal se codifica con 8 bits: sin hueco no hay
                        // id representable, asi que la linea va a respaldo.
                        (0, false)
                    } else {
                        // Canal nuevo: el candidato nace de esta misma linea y
                        // solo se crea si la reconstruccion coincide.
                        let candidato = CanalTabla::nuevo(
                            lt.stream.clone(),
                            lt.simbolo.clone(),
                            lt.ruta.clone(),
                        );
                        if reconstruir_linea(&candidato, &lt) == body {
                            let ch = self.tabla.len() as u32;
                            self.tabla.push(candidato);
                            self.por_nombre.insert(lt.stream.clone(), ch);
                            (ch, true)
                        } else {
                            (0, false)
                        }
                    }
                }
            };
            if resuelto.1 && self.flujo.tipada(resuelto.0, &self.tabla, &lt, tiene_lf)? {
                self.anotar_utc(Some(lt.utc));
                return Ok(());
            }
        }
        // Respaldo: la linea tal cual (LF incluido) a la seccion zstd.
        self.flujo.respaldo();
        self.fb.extend_from_slice(linea);
        self.n_fb += 1;
        self.anotar_utc(utc_de_linea(body));
        Ok(())
    }

    fn anotar_utc(&mut self, utc: Option<i64>) {
        if let Some(u) = utc {
            if self.primer_utc.is_none() {
                self.primer_utc = Some(u);
            }
            self.ultimo_utc = u;
        }
    }
}

impl Flujo3 {
    /// Emite las columnas de una linea tipada y actualiza el estado, en el
    /// MISMO orden en que las lee decodificar_tipada. El orden del
    /// envoltorio es el de model.rs (canal, ingest, conn/shard/gen, seq,
    /// mono, utc); el de cada carga es el de model.rs con los cambios de la
    /// seccion "Fugas corregidas" de TGLL2_MEDICION_r3.md: en bookTicker T y
    /// E-T antes que u, y en depth pu, luego T y E-T, luego U y u.
    fn emitir_tipada(&mut self, ch: u32, lt: &LineaTipada, tiene_lf: bool) {
        // tipar ya valido el tipo del stream; 0 seria inalcanzable.
        let tid = tipo_de_stream(&lt.stream).unwrap_or(0) as usize;
        let m = &mut self.modelos;
        let rc = &mut self.rc;
        let est = &mut self.est;
        if ch as usize == est.canales.len() {
            est.canales.push(CanalEstado::default());
        }
        m.f(c!("tipada"), &[0], rc, true);
        // canal: arbol binario de 8 bits con los 3 contextos de model.rs.
        let ctx_canal = [
            est.prev_ch as usize,
            est.prev_ch as usize * 256 + est.prev_ch2 as usize,
            (((est.prev_ch as u64) * 256 + est.prev_ch2 as u64) * 256 + est.prev_ch3 as u64)
                .wrapping_mul(HASH_CANALES) as usize
                % 65536,
        ];
        m.canal_enc(rc, &ctx_canal, ch);
        est.prev_ch3 = est.prev_ch2;
        est.prev_ch2 = est.prev_ch;
        est.prev_ch = ch;
        m.f(c!("lf"), &[0], rc, tiene_lf);
        let paso = lt.ing == est.prev_ing.wrapping_add(1);
        m.f(c!("ingest+1"), &[0], rc, paso);
        if !paso {
            m.s(
                c!("ingest_d"),
                &[0],
                1,
                rc,
                lt.ing.wrapping_sub(est.prev_ing),
            );
        }
        est.prev_ing = lt.ing;
        {
            let s = &mut est.canales[ch as usize];
            let igual = lt.conn == s.conn;
            m.f(c!("conn="), &[tid], rc, igual);
            if !igual {
                m.u(c!("conn_v"), &[0], 1, rc, lt.conn as u64);
            }
            s.conn = lt.conn;
            let igual = lt.shard == s.shard;
            m.f(c!("shard="), &[tid], rc, igual);
            if !igual {
                m.u(c!("shard_v"), &[0], 1, rc, lt.shard as u64);
            }
            s.shard = lt.shard;
            let igual = lt.generacion == s.generacion;
            m.f(c!("gen="), &[tid], rc, igual);
            if !igual {
                m.u(
                    c!("gen_v"),
                    &[0],
                    1,
                    rc,
                    match lt.generacion {
                        Some(g) => (g as u64) + 1,
                        None => 0,
                    },
                );
            }
            s.generacion = lt.generacion;
        }
        let ps = est.conn_seq.get(&lt.conn).copied().unwrap_or(SEQ_NUEVA);
        let paso = lt.seq == ps.wrapping_add(1);
        m.f(c!("seq+1"), &[0], rc, paso);
        if !paso {
            m.s(c!("seq_d"), &[0], 1, rc, lt.seq.wrapping_sub(ps));
        }
        est.conn_seq.insert(lt.conn, lt.seq);
        // mono_d con los 5 contextos de model.rs: k0, delta anterior, canal,
        // tipo y tamano de la linea anterior, y recencia de la conexion.
        let m100 = lt.mono / MONO_PASO;
        let samec = (lt.conn == est.prev_conn) as usize;
        est.prev_conn = lt.conn;
        let cmono = est
            .conn_mono
            .get(&lt.conn)
            .copied()
            .unwrap_or(est.prev_mono);
        est.conn_mono.insert(lt.conn, m100);
        let k0 = samec * 8 + tid;
        let dmono = m100.wrapping_sub(est.prev_mono);
        let ctx_mono = [
            k0,
            k0 * 64 + bl(est.prev_dm),
            ch as usize,
            (k0 * 8 + est.prev_tid as usize) * 16 + est.prev_sz,
            k0 * 64 + bl(est.prev_mono.wrapping_sub(cmono)),
        ];
        m.s(c!("mono_d"), &ctx_mono, k0, rc, dmono);
        est.prev_dm = dmono;
        est.prev_mono = m100;
        let pred = lt.mono.wrapping_add(est.off).div_euclid(NS_POR_MS);
        m.s(c!("utc_r"), &[0], 1, rc, lt.utc.wrapping_sub(pred));
        if lt.utc != pred {
            est.off = lt
                .utc
                .wrapping_mul(NS_POR_MS)
                .wrapping_sub(lt.mono)
                .wrapping_add(MEDIO_MS_NS);
        }
        let utc = lt.utc;
        match &lt.datos {
            Datos::BookTicker {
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
            } => emitir_bt(
                m,
                rc,
                est,
                ch,
                &lt.simbolo,
                utc,
                m100,
                *u,
                *b,
                *bq,
                *a,
                *aq,
                *t,
                *e,
                *db,
                *dbq,
                *da,
                *daq,
            ),
            Datos::Depth {
                e,
                t,
                uu,
                u,
                pu,
                niveles,
            } => emitir_depth(
                m,
                rc,
                est,
                ch,
                &lt.simbolo,
                utc,
                m100,
                *e,
                *t,
                *uu,
                *u,
                *pu,
                niveles,
            ),
            Datos::Agg {
                e,
                a,
                p,
                q,
                nq,
                f,
                l,
                t,
                m: mm,
                dp,
                dq,
                dnq,
            } => emitir_agg(
                m,
                rc,
                est,
                ch,
                &lt.simbolo,
                utc,
                *e,
                *a,
                *p,
                *q,
                *nq,
                *f,
                *l,
                *t,
                *mm,
                *dp,
                *dq,
                *dnq,
            ),
            Datos::Mark { e, t, v, d } => emitir_mark(m, rc, est, ch, *e, *t, v, d),
        }
        // Fin de linea: tipo y tamano para el mono_d de la SIGUIENTE linea
        // (model.rs los fija tras codificar la actual).
        est.prev_tid = tid as u32;
        est.prev_sz = match &lt.datos {
            Datos::Depth { niveles, .. } => {
                bl((niveles[0].len() + niveles[1].len()) as i64).min(15)
            }
            _ => 0,
        };
    }
}

/// Columnas de bookTicker, en el orden obligatorio de la seccion "Fugas
/// corregidas" de TGLL2_MEDICION_r3.md: decimales (posicion de model.rs), T
/// y E-T, despues u (su contexto usa T), precio de compra y diferencial,
/// banderas del libro y cantidades.
#[allow(clippy::too_many_arguments)]
fn emitir_bt(
    m: &mut Modelos,
    rc: &mut RcEnc,
    est: &mut Estado,
    ch: u32,
    simbolo: &str,
    utc: i64,
    m100: i64,
    u: i64,
    b: i64,
    bq: i64,
    a: i64,
    aq: i64,
    t: i64,
    e: i64,
    db: u8,
    dbq: u8,
    da: u8,
    daq: u8,
) {
    // Lecturas del estado ANTES de tomar prestado el canal: bkb y bka miran
    // el libro de depth de OTRO canal por sym_dch (el borrow por campos no
    // permite dos indices del mismo Vec a la vez), y las demas alimentan los
    // contextos.
    let (s_conn, s_t, s_lat, s_b, s_spr, s_bq, s_aq, s_dbq, s_daq) = {
        let s = &est.canales[ch as usize];
        (s.conn, s.t, s.lat, s.b, s.spr, s.bq, s.aq, s.dbq, s.daq)
    };
    let bkb = est
        .sym_dch
        .get(simbolo)
        .and_then(|&dc| est.canales[dc as usize].bids.cantidad(b));
    let bka = est
        .sym_dch
        .get(simbolo)
        .and_then(|&dc| est.canales[dc as usize].asks.cantidad(a));
    let cu = est.conn_u.get(&s_conn).copied().unwrap_or(est.gmax_u);
    let cum = est.conn_umono.get(&s_conn).copied().unwrap_or(m100);
    // decimales primero, como model.rs.
    {
        let s = &mut est.canales[ch as usize];
        dec_campo(&mut s.dec, "b", db, m, rc);
        dec_campo(&mut s.dec, "B", dbq, m, rc);
        dec_campo(&mut s.dec, "a", da, m, rc);
        dec_campo(&mut s.dec, "A", daq, m, rc);
    }
    // T y E-T antes que u.
    m.s(
        c!("bt_T"),
        &[0, ch as usize],
        1,
        rc,
        t.wrapping_sub(utc.wrapping_sub(s_lat)),
    );
    m.s(c!("bt_ET"), &[0], 1, rc, e.wrapping_sub(t));
    // u: contexto con la T de esta linea y la recencia de la conexion.
    m.s(
        c!("bt_u"),
        &[
            0,
            ch as usize,
            bl(t.wrapping_sub(s_t)),
            bl(m100.wrapping_sub(cum)),
        ],
        1,
        rc,
        u.wrapping_sub(cu),
    );
    est.conn_u.insert(s_conn, u);
    est.conn_umono.insert(s_conn, m100);
    if u > est.gmax_u {
        est.gmax_u = u;
        est.gmax_mono = m100;
    }
    // precio de compra y diferencial.
    let dbp = b.wrapping_sub(s_b);
    m.s(c!("bt_b"), &[0, ch as usize], 1, rc, dbp);
    let spr = a.wrapping_sub(b);
    let dbp0 = (dbp == 0) as usize;
    m.s(
        c!("bt_spr"),
        &[dbp0, ch as usize * 2 + dbp0],
        1,
        rc,
        spr.wrapping_sub(s_spr),
    );
    // banderas del libro: la cantidad de bookTicker coincide con la del
    // libro de depth del mismo simbolo (columnas nuevas del r3).
    let mut hitb = false;
    if let Some(q0) = bkb {
        if !(dbp == 0 && q0 == s_bq) {
            hitb = bq == q0;
            m.f(c!("bt_Bbk"), &[dbp0, ch as usize * 2 + dbp0], rc, hitb);
        }
    }
    let samea = a == s_b.wrapping_add(s_spr);
    let samea_u = samea as usize;
    let mut hita = false;
    if let Some(q0) = bka {
        if !(samea && q0 == s_aq) {
            hita = aq == q0;
            m.f(
                c!("bt_Abk"),
                &[samea_u, ch as usize * 2 + samea_u],
                rc,
                hita,
            );
        }
    }
    // cantidades.
    let d_b;
    let d_a;
    if hitb {
        d_b = 0;
    } else if dbp == 0 {
        let d = bq.wrapping_sub(s_bq);
        m.s(
            c!("bt_B_same"),
            &[bl(s_bq), bl(s_bq) * 64 + bl(s_dbq), ch as usize],
            1,
            rc,
            d,
        );
        d_b = d;
    } else {
        m.u(c!("bt_B_new"), &[bl(s_bq), ch as usize], 1, rc, bq as u64);
        d_b = 0;
    }
    if hita {
        d_a = 0;
    } else if samea {
        let d = aq.wrapping_sub(s_aq);
        m.s(
            c!("bt_A_same"),
            &[bl(s_aq), bl(s_aq) * 64 + bl(s_daq), ch as usize],
            1,
            rc,
            d,
        );
        d_a = d;
    } else {
        m.u(c!("bt_A_new"), &[bl(s_aq), ch as usize], 1, rc, aq as u64);
        d_a = 0;
    }
    // writeback del estado del canal, como model.rs linea 65 y 66.
    {
        let s = &mut est.canales[ch as usize];
        s.u = u;
        s.b = b;
        s.spr = spr;
        s.bq = bq;
        s.aq = aq;
        s.dbq = d_b;
        s.daq = d_a;
        s.t = t;
        s.lat = utc.wrapping_sub(t);
    }
    apunta(&mut est.bt_top, simbolo, (b, bq, a, aq));
}

/// Columnas de depth: pu, T y E-T, U y u (orden obligatorio), y por lado los
/// niveles con existe, posicion y cantidad, como model.rs.
#[allow(clippy::too_many_arguments)]
fn emitir_depth(
    m: &mut Modelos,
    rc: &mut RcEnc,
    est: &mut Estado,
    ch: u32,
    simbolo: &str,
    utc: i64,
    m100: i64,
    e: i64,
    t: i64,
    uu: i64,
    u: i64,
    pu: i64,
    niveles: &[Vec<Nivel>; 2],
) {
    // El canal de depth del simbolo queda registrado antes de todo, como
    // model.rs linea 69.
    apunta(&mut est.sym_dch, simbolo, ch);
    let (s_u, s_t, s_lat) = {
        let s = &est.canales[ch as usize];
        (s.u, s.t, s.lat)
    };
    let igual = pu == s_u;
    m.f(c!("d_pu="), &[0], rc, igual);
    if !igual {
        m.s(c!("d_pu_v"), &[0], 1, rc, pu.wrapping_sub(s_u));
    }
    // T y E-T antes que U y u (orden obligatorio).
    m.s(
        c!("d_T"),
        &[0, ch as usize],
        1,
        rc,
        t.wrapping_sub(utc.wrapping_sub(s_lat)),
    );
    m.s(c!("d_ET"), &[0], 1, rc, e.wrapping_sub(t));
    let dtl = bl(t.wrapping_sub(s_t));
    m.s(
        c!("d_U"),
        &[0, ch as usize, dtl],
        1,
        rc,
        uu.wrapping_sub(pu.wrapping_add(1)),
    );
    m.s(
        c!("d_u"),
        &[
            0,
            ch as usize,
            dtl * 64 + bl(uu.wrapping_sub(est.gmax_u)),
            bl(m100.wrapping_sub(est.gmax_mono)),
        ],
        1,
        rc,
        u.wrapping_sub(est.gmax_u),
    );
    if u > est.gmax_u {
        est.gmax_u = u;
        est.gmax_mono = m100;
    }
    {
        let s = &mut est.canales[ch as usize];
        s.u = u;
        s.t = t;
        s.lat = utc.wrapping_sub(t);
    }
    let btop = est.bt_top.get(simbolo).copied();
    for si in 0..2u32 {
        let s = &mut est.canales[ch as usize];
        let pn = s.mp[4 + si as usize];
        m.u(
            c!("d_n"),
            &[
                si as usize,
                ch as usize * 2 + si as usize,
                si as usize * 64 + bl(pn),
            ],
            1,
            rc,
            niveles[si as usize].len() as u64,
        );
        s.mp[4 + si as usize] = niveles[si as usize].len() as i64;
        let libro = if si == 0 { &mut s.bids } else { &mut s.asks };
        // top fijo del lado antes de aplicar los niveles de esta linea, como
        // el laboratorio: los rangos caminan por el libro vivo, pero dctx
        // mira esta cima congelada.
        let top = if si == 0 {
            libro.ultimo().unwrap_or(0)
        } else {
            libro.primero().unwrap_or(0)
        };
        let mut previo: Option<i64> = None;
        let mut prg = 0usize;
        let mut lastq = 0i64;
        for (i, nv) in niveles[si as usize].iter().enumerate() {
            let pp = nv.p;
            let qq = nv.q;
            let existe = libro.cantidad(pp).is_some();
            let k8 = si as usize * 4 + i.min(NIVEL_CTX);
            m.f(c!("d_ex"), &[k8, ch as usize * 8 + k8], rc, existe);
            match previo {
                None => {
                    if existe {
                        let r = libro.entre(top, pp);
                        m.s(
                            c!("d_r0"),
                            &[si as usize, ch as usize * 2 + si as usize],
                            1,
                            rc,
                            r,
                        );
                    } else {
                        m.s(c!("d_p0"), &[si as usize], 1, rc, pp.wrapping_sub(top));
                    }
                }
                Some(q) => {
                    if existe {
                        let rr = libro.saltos(q, pp);
                        m.u(
                            c!("d_rg"),
                            &[
                                k8,
                                ch as usize * 8 + k8,
                                k8 * 64 + prg,
                                (si as usize * 16 + bl(niveles[si as usize].len() as i64).min(15))
                                    * 16
                                    + i.min(NIVEL_CTX_RG),
                            ],
                            1,
                            rc,
                            rr,
                        );
                        prg = bl(rr as i64);
                    } else {
                        m.u(
                            c!("d_pg"),
                            &[k8, ch as usize * 8 + k8],
                            1,
                            rc,
                            pp.wrapping_sub(q) as u64,
                        );
                    }
                }
            }
            previo = Some(pp);
            dec_campo(&mut s.dec, campo_precio(si), nv.dp, m, rc);
            // dctx literal de model.rs: dist en u32, asi que dctx cae en
            // [33, 37] y varios contextos se recortan al card - 1; se porta
            // tal cual porque model.rs es la referencia exacta del r3.
            let dist = (pp.wrapping_sub(top).unsigned_abs() as u64).min(DIST_MAX) as u32;
            let dctx = (64 - (dist + 1).leading_zeros()) as usize;
            let viejo = libro.cantidad(pp);
            let btq = btop.and_then(|(bb, bbq, aa, aaq)| {
                if si == 0 && bb == pp {
                    Some(bbq)
                } else if si == 1 && aa == pp {
                    Some(aaq)
                } else {
                    None
                }
            });
            match viejo {
                Some(old) => {
                    m.f(
                        c!("d_q0"),
                        &[
                            si as usize * 8 + dctx,
                            ch as usize * 16 + si as usize * 8 + dctx,
                        ],
                        rc,
                        qq == 0,
                    );
                    if qq != 0 {
                        match btq {
                            Some(bq0) => {
                                m.f(c!("d_qbt="), &[si as usize], rc, qq == bq0);
                                if qq != bq0 {
                                    m.s(
                                        c!("d_qd_bt"),
                                        &[si as usize * 64 + bl(old)],
                                        1,
                                        rc,
                                        qq.wrapping_sub(bq0),
                                    );
                                }
                            }
                            None => {
                                // Reversion: la cantidad que tenia el precio
                                // antes del cambio actual.
                                let p2 = libro.antes(pp);
                                let cx = (si as usize * 8 + dctx) * 64 + bl(old);
                                let isrev = p2 == Some(qq);
                                if p2.is_some() {
                                    m.f(
                                        c!("d_rev"),
                                        &[si as usize, ch as usize * 2 + si as usize, cx],
                                        rc,
                                        isrev,
                                    );
                                }
                                if !isrev {
                                    let d = qq.wrapping_sub(old);
                                    m.s(
                                        c!("d_qd"),
                                        &[
                                            cx,
                                            ch as usize * 64 + bl(old),
                                            bl(old) * 64 + bl(s.dq[si as usize]),
                                        ],
                                        1,
                                        rc,
                                        d,
                                    );
                                    s.dq[si as usize] = d;
                                }
                            }
                        }
                    }
                }
                None => {
                    m.f(c!("d_qn0"), &[si as usize], rc, qq == 0);
                    if qq != 0 {
                        // La ultima cantidad ya codificada del lado y la del
                        // vecino del libro (fuga corregida del r2).
                        let nb = if si == 0 {
                            libro.debajo(pp)
                        } else {
                            libro.encima(pp)
                        }
                        .unwrap_or(lastq);
                        m.u(
                            c!("d_qn"),
                            &[
                                (si as usize * 8 + dctx) * 64 + bl(lastq),
                                ch as usize * 64 + bl(nb),
                                bl(nb) * 64 + bl(lastq),
                            ],
                            1,
                            rc,
                            qq as u64,
                        );
                    }
                }
            }
            dec_campo(&mut s.dec, campo_cantidad(si), nv.dq, m, rc);
            if qq != 0 {
                lastq = qq;
            }
            libro.pon(pp, qq);
        }
    }
}

/// Columnas de aggTrade. Los decimales de p y q van antes de at_nq= porque
/// esa bandera compara los decimales de nq con los de q.
#[allow(clippy::too_many_arguments)]
fn emitir_agg(
    m: &mut Modelos,
    rc: &mut RcEnc,
    est: &mut Estado,
    ch: u32,
    simbolo: &str,
    utc: i64,
    e: i64,
    a: i64,
    p: i64,
    q: i64,
    nq: i64,
    f: i64,
    l: i64,
    t: i64,
    mm: bool,
    dp: u8,
    dq: u8,
    dnq: u8,
) {
    let s = &mut est.canales[ch as usize];
    m.s(
        c!("at_a"),
        &[0],
        1,
        rc,
        a.wrapping_sub(s.agg).wrapping_sub(1),
    );
    s.agg = a;
    m.s(c!("at_f"), &[0], 1, rc, f.wrapping_sub(s.l).wrapping_sub(1));
    m.u(c!("at_lf"), &[0], 1, rc, l.wrapping_sub(f) as u64);
    s.l = l;
    m.f(c!("at_m"), &[s.mp[0] as usize], rc, mm);
    s.mp[0] = mm as i64;
    let refp = match est.bt_top.get(simbolo) {
        Some(&(bb, _, aa, _)) => {
            if mm {
                bb
            } else {
                aa
            }
        }
        None => s.mp[1],
    };
    m.s(c!("at_p"), &[0], 1, rc, p.wrapping_sub(refp));
    s.mp[1] = p;
    m.u(c!("at_q"), &[0], 1, rc, q as u64);
    dec_campo(&mut s.dec, "p", dp, m, rc);
    dec_campo(&mut s.dec, "q", dq, m, rc);
    let igual = nq == q && dnq == dq;
    m.f(c!("at_nq="), &[0], rc, igual);
    if !igual {
        m.u(c!("at_nq"), &[0], 1, rc, nq as u64);
    }
    dec_campo(&mut s.dec, "nq", dnq, m, rc);
    m.s(c!("at_ET"), &[0], 1, rc, e.wrapping_sub(t));
    m.s(
        c!("at_T"),
        &[0],
        1,
        rc,
        t.wrapping_sub(utc.wrapping_sub(s.lat)),
    );
    s.lat = utc.wrapping_sub(t);
}

/// Columnas de markPrice.
fn emitir_mark(
    m: &mut Modelos,
    rc: &mut RcEnc,
    est: &mut Estado,
    ch: u32,
    e: i64,
    t: i64,
    v: &[i64; 5],
    d: &[u8; 5],
) {
    let s = &mut est.canales[ch as usize];
    m.s(
        c!("mp_E"),
        &[0],
        1,
        rc,
        e.wrapping_sub(s.e).wrapping_sub(1000),
    );
    s.e = e;
    m.s(c!("mp_p"), &[0], 1, rc, v[0].wrapping_sub(s.mp[1]));
    m.s(c!("mp_ap"), &[0], 1, rc, v[1].wrapping_sub(v[0]));
    m.s(c!("mp_P"), &[0], 1, rc, v[2].wrapping_sub(v[0]));
    m.s(c!("mp_i"), &[0], 1, rc, v[3].wrapping_sub(v[0]));
    m.s(c!("mp_r"), &[0], 1, rc, v[4].wrapping_sub(s.mp[2]));
    s.mp[1] = v[0];
    s.mp[2] = v[4];
    let igual = t == s.mp[3];
    m.f(c!("mp_T="), &[0], rc, igual);
    if !igual {
        m.s(c!("mp_Tv"), &[0], 1, rc, t.wrapping_sub(e));
    }
    s.mp[3] = t;
    for (nm, dv) in ["p", "ap", "P", "i", "r"].iter().zip(d.iter()) {
        dec_campo(&mut s.dec, nm, *dv, m, rc);
    }
}

/// Cierra el bloque: termina el flujo aritmetico, comprime el respaldo con
/// zstd 19, escribe cabecera con la tabla de canales y ambas secciones, y
/// devuelve (primer_utc, ultimo_utc, SHA256 del JSONL original del bloque).
/// pos avanza con lo escrito.
fn cerrar_bloque<W: Write>(
    bloque: BloqueEnc,
    sal: &mut W,
    vistos: &mut HashSet<String>,
    pos: &mut u64,
) -> io::Result<(i64, i64, [u8; 32])> {
    let BloqueEnc {
        flujo,
        fb,
        n_lineas,
        tabla,
        primer_utc,
        ultimo_utc,
        sha,
        ..
    } = bloque;
    let arit = flujo.fin();
    let fbz = if fb.is_empty() {
        Vec::new()
    } else {
        zstd::bulk::compress(&fb, NIVEL_ZSTD)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("zstd: {}", e)))?
    };
    let primer = primer_utc.unwrap_or(0);
    let mut cab = Vec::with_capacity(64 + tabla.len() * 64);
    cab.extend_from_slice(&n_lineas.to_le_bytes());
    cab.extend_from_slice(&primer.to_le_bytes());
    cab.extend_from_slice(&ultimo_utc.to_le_bytes());
    cab.extend_from_slice(&(arit.len() as u64).to_le_bytes());
    cab.extend_from_slice(&(fbz.len() as u64).to_le_bytes());
    cab.extend_from_slice(&(tabla.len() as u32).to_le_bytes());
    for e in &tabla {
        // insert devuelve true la primera vez: esa es la bandera canal nuevo.
        let nuevo = vistos.insert(e.nombre.clone());
        cab.push(nuevo as u8);
        escribir_cadena(&e.nombre, &mut cab)?;
        escribir_cadena(&e.simbolo, &mut cab)?;
        escribir_cadena(&e.ruta, &mut cab)?;
    }
    sal.write_all(&cab)?;
    sal.write_all(&arit)?;
    sal.write_all(&fbz)?;
    *pos += (cab.len() + arit.len() + fbz.len()) as u64;
    Ok((primer, ultimo_utc, sha.finalize().into()))
}

/// Codifica un JSONL de captura al formato TGLL0002 modelo 3.
pub fn encode(input: impl BufRead, output: impl Write) -> io::Result<Report> {
    encode_con(MODELO_3, input, output)
}

/// Lo mismo con el modelo que se pida. El 4 ocupa alrededor de una quinta parte
/// menos y cuesta el doble; un programa compilado antes de tenerlo responde
/// "version del modelo 3 esperada".
pub fn encode_con(modelo: u8, input: impl BufRead, output: impl Write) -> io::Result<Report> {
    encode_bloques(input, output, LINEAS_POR_BLOQUE, modelo)
}

/// Con que modelo esta escrito un archivo TGLL0002.
pub fn modelo_de(mut input: impl Read) -> io::Result<u8> {
    leer_modelo(&mut input, &mut 0)
}

#[cfg(test)]
pub(super) fn encode_two_blocks_for_return_bank(raw: &[u8], first_rows: usize) -> (Vec<u8>, usize) {
    use std::mem::size_of;

    let mut packed = Vec::new();
    let report = encode_bloques(raw, &mut packed, first_rows as u64, MODELO_3).unwrap();
    assert_eq!(report.lines as usize, first_rows + 1);
    // A table entry stores the block offset, two UTC stamps and its SHA-256.
    let entry_size = size_of::<u64>() + size_of::<[i64; 2]>() + size_of::<[u8; 32]>();
    let mut last_entry = &packed[packed.len() - entry_size..];
    let mut position = 0;
    let second_block = usize::try_from(leer_u64(&mut last_entry, &mut position).unwrap()).unwrap();
    assert!(second_block > MAGIC.len() + 1 && second_block + 1 < packed.len());
    (packed, second_block)
}

/// encode con el tamano de bloque elegido (las pruebas usan bloques
/// pequenos); el publico usa LINEAS_POR_BLOQUE.
fn encode_bloques(
    mut input: impl BufRead,
    mut output: impl Write,
    lineas_por_bloque: u64,
    modelo: u8,
) -> io::Result<Report> {
    let lineas_por_bloque = lineas_por_bloque.max(1);
    let mut sal = BufWriter::new(&mut output);
    let mut sha = Sha256::new();
    let mut total_lineas = 0u64;
    let mut total_bytes = 0u64;
    let mut n_fb_total = 0u64;
    let mut vistos: HashSet<String> = HashSet::new();
    // (offset, primer_utc, ultimo_utc, SHA256 del JSONL original del bloque)
    let mut tabla_bloques: Vec<(u64, i64, i64, [u8; 32])> = Vec::new();
    let mut pos = 0u64;
    sal.write_all(MAGIC)?;
    sal.write_all(&[modelo])?;
    pos += MAGIC.len() as u64 + 1;
    let mut bloque = BloqueEnc::nuevo(modelo, lineas_por_bloque);
    let mut linea: Vec<u8> = Vec::new();
    loop {
        linea.clear();
        if input.read_until(b'\n', &mut linea)? == 0 {
            break;
        }
        sha.update(&linea);
        total_lineas += 1;
        total_bytes += linea.len() as u64;
        bloque.procesar(&linea)?;
        if bloque.n_lineas >= lineas_por_bloque {
            let off = pos;
            n_fb_total += bloque.n_fb;
            let (p, u, huella) = cerrar_bloque(bloque, &mut sal, &mut vistos, &mut pos)?;
            tabla_bloques.push((off, p, u, huella));
            bloque = BloqueEnc::nuevo(modelo, lineas_por_bloque);
        }
    }
    if bloque.n_lineas > 0 {
        let off = pos;
        n_fb_total += bloque.n_fb;
        let (p, u, huella) = cerrar_bloque(bloque, &mut sal, &mut vistos, &mut pos)?;
        tabla_bloques.push((off, p, u, huella));
    }
    // cola: magic, n_bloques, totales, SHA256 y tabla de bloques con el
    // SHA256 del JSONL original de cada bloque.
    sal.write_all(MAGIC_COLA)?;
    sal.write_all(&(tabla_bloques.len() as u32).to_le_bytes())?;
    sal.write_all(&total_lineas.to_le_bytes())?;
    sal.write_all(&total_bytes.to_le_bytes())?;
    let huella = sha.finalize();
    sal.write_all(&huella)?;
    for (off, p, u, hb) in &tabla_bloques {
        sal.write_all(&off.to_le_bytes())?;
        sal.write_all(&p.to_le_bytes())?;
        sal.write_all(&u.to_le_bytes())?;
        sal.write_all(hb)?;
    }
    sal.flush()?;
    Ok(Report {
        lines: total_lineas,
        raw_bytes: total_bytes,
        raw_sha256: hex(&huella),
        fallback_lines: n_fb_total,
    })
}

// ---------- Informe ----------

/// Resultado de una corrida de encode o decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// Lineas del JSONL procesadas.
    pub lines: u64,
    /// Bytes crudos del JSONL, LF incluidos.
    pub raw_bytes: u64,
    /// SHA256 del JSONL original en hex decimal minuscula.
    pub raw_sha256: String,
    /// Lineas que fueron a la seccion de respaldo.
    pub fallback_lines: u64,
}

// ---------- Decodificador ----------

/// Estado de decodificacion de un bloque: los modelos avanzan igual que los
/// del codificador, el estado se reconstruye linea a linea y el respaldo se
/// descomprime entero al empezar el bloque.
struct BloqueDec<'a> {
    modelos: Modelos,
    rc: RcDec<'a>,
    est: Estado,
    fb: Vec<u8>,
    fb_pos: usize,
    tabla: Vec<CanalTabla>,
    siguiente_nuevo: u32,
    n_fb: u64,
}

/// La linea del respaldo que empieza en pos, que avanza hasta la siguiente.
fn siguiente_del_respaldo<'a>(fb: &'a [u8], pos: &mut usize) -> io::Result<&'a [u8]> {
    let resto = fb.get(*pos..).unwrap_or_default();
    if resto.is_empty() {
        return Err(corrupto("respaldo agotado"));
    }
    let fin = resto.iter().position(|&b| b == b'\n');
    let l = &resto[..fin.map_or(resto.len(), |i| i + 1)];
    *pos += l.len();
    Ok(l)
}

impl<'a> BloqueDec<'a> {
    /// Pone en `out` la siguiente linea del bloque: del flujo aritmetico
    /// (tipada) o del respaldo, en orden.
    fn linea(&mut self, out: &mut Vec<u8>) -> io::Result<()> {
        if self.modelos.f_d(c!("tipada"), &[0], &mut self.rc)? {
            self.decodificar_tipada(out)
        } else {
            self.n_fb += 1;
            self.linea_respaldo(out)
        }
    }

    /// Una linea del respaldo: bytes hasta el LF; la ultima puede no
    /// traerlo. El respaldo agotado con la bandera de respaldo puesta es
    /// archivo corrupto.
    fn linea_respaldo(&mut self, out: &mut Vec<u8>) -> io::Result<()> {
        out.extend_from_slice(siguiente_del_respaldo(&self.fb, &mut self.fb_pos)?);
        Ok(())
    }

    /// Lee las columnas de una linea tipada, actualiza el estado y pone en
    /// `out` el texto exacto de la linea (con su LF si lo tenia). El orden de
    /// lectura es el mismo que el de emitir_tipada: canal, lf, ingest,
    /// conn/shard/generacion, seq, mono, utc y la carga con el orden
    /// obligatorio de TGLL2_MEDICION_r3.md.
    fn decodificar_tipada(&mut self, out: &mut Vec<u8>) -> io::Result<()> {
        // canal: arbol de 8 bits con los 3 contextos de model.rs.
        let ctx_canal = [
            self.est.prev_ch as usize,
            self.est.prev_ch as usize * 256 + self.est.prev_ch2 as usize,
            (((self.est.prev_ch as u64) * 256 + self.est.prev_ch2 as u64) * 256
                + self.est.prev_ch3 as u64)
                .wrapping_mul(HASH_CANALES) as usize
                % 65536,
        ];
        let ch = self.modelos.canal_dec(&mut self.rc, &ctx_canal)?;
        self.est.prev_ch3 = self.est.prev_ch2;
        self.est.prev_ch2 = self.est.prev_ch;
        self.est.prev_ch = ch;
        if ch >= self.tabla.len() as u32 {
            return Err(corrupto("canal inexistente en la tabla"));
        }
        // Los ids van en orden de primera aparicion: ch solo puede repetir
        // un canal visto o ser exactamente el siguiente nuevo.
        if ch > self.siguiente_nuevo {
            return Err(corrupto("salto de canal nuevo"));
        }
        if ch == self.siguiente_nuevo {
            self.siguiente_nuevo += 1;
        }
        let tid = tipo_de_stream(&self.tabla[ch as usize].nombre)
            .ok_or_else(|| corrupto("stream de la tabla sin tipo conocido"))?
            as usize;
        let tiene_lf = self.modelos.f_d(c!("lf"), &[0], &mut self.rc)?;

        let m = &mut self.modelos;
        let rc = &mut self.rc;
        let est = &mut self.est;
        let sim = self.tabla[ch as usize].simbolo.as_str();
        let ing = if m.f_d(c!("ingest+1"), &[0], rc)? {
            est.prev_ing.wrapping_add(1)
        } else {
            est.prev_ing
                .wrapping_add(m.s_d(c!("ingest_d"), &[0], 1, rc)?)
        };
        est.prev_ing = ing;
        let conn;
        let shard;
        let generacion;
        {
            let s = &mut est.canales[ch as usize];
            conn = if m.f_d(c!("conn="), &[tid], rc)? {
                s.conn
            } else {
                m.u_d(c!("conn_v"), &[0], 1, rc)? as i64
            };
            s.conn = conn;
            shard = if m.f_d(c!("shard="), &[tid], rc)? {
                s.shard
            } else {
                m.u_d(c!("shard_v"), &[0], 1, rc)? as i64
            };
            s.shard = shard;
            generacion = if m.f_d(c!("gen="), &[tid], rc)? {
                s.generacion
            } else {
                let v = m.u_d(c!("gen_v"), &[0], 1, rc)?;
                if v == 0 { None } else { Some((v - 1) as i64) }
            };
            s.generacion = generacion;
        }
        let ps = est.conn_seq.get(&conn).copied().unwrap_or(SEQ_NUEVA);
        let seq = if m.f_d(c!("seq+1"), &[0], rc)? {
            ps.wrapping_add(1)
        } else {
            ps.wrapping_add(m.s_d(c!("seq_d"), &[0], 1, rc)?)
        };
        est.conn_seq.insert(conn, seq);
        let m100;
        {
            let samec = (conn == est.prev_conn) as usize;
            est.prev_conn = conn;
            let cmono = est.conn_mono.get(&conn).copied().unwrap_or(est.prev_mono);
            let k0 = samec * 8 + tid;
            let ctx_mono = [
                k0,
                k0 * 64 + bl(est.prev_dm),
                ch as usize,
                (k0 * 8 + est.prev_tid as usize) * 16 + est.prev_sz,
                k0 * 64 + bl(est.prev_mono.wrapping_sub(cmono)),
            ];
            let dmono = m.s_d(c!("mono_d"), &ctx_mono, k0, rc)?;
            est.prev_dm = dmono;
            m100 = est.prev_mono.wrapping_add(dmono);
            est.prev_mono = m100;
            est.conn_mono.insert(conn, m100);
        }
        let mono = m100.wrapping_mul(MONO_PASO);
        let pred = mono.wrapping_add(est.off).div_euclid(NS_POR_MS);
        let utc = pred.wrapping_add(m.s_d(c!("utc_r"), &[0], 1, rc)?);
        if utc != pred {
            est.off = utc
                .wrapping_mul(NS_POR_MS)
                .wrapping_sub(mono)
                .wrapping_add(MEDIO_MS_NS);
        }
        let datos = match tid {
            1 => decodificar_bt(m, rc, est, ch, sim, utc, m100)?,
            2 => decodificar_depth(m, rc, est, ch, sim, utc, m100)?,
            3 => decodificar_agg(m, rc, est, ch, sim, utc)?,
            _ => decodificar_mark(m, rc, est, ch)?,
        };
        est.prev_tid = tid as u32;
        est.prev_sz = match &datos {
            Datos::Depth { niveles, .. } => {
                bl((niveles[0].len() + niveles[1].len()) as i64).min(15)
            }
            _ => 0,
        };
        // stream, simbolo y ruta vacios: la reconstruccion solo usa los de
        // la tabla de canales.
        let lt = LineaTipada {
            stream: String::new(),
            simbolo: String::new(),
            ruta: String::new(),
            conn,
            generacion,
            ing,
            mono,
            utc,
            seq,
            shard,
            datos,
        };
        escribir_linea(&self.tabla[ch as usize], &lt, out);
        if tiene_lf {
            out.push(b'\n');
        }
        Ok(())
    }
}

/// Espejo de emitir_bt: decimales, T y E-T, u, precio y diferencial,
/// banderas del libro y cantidades.
fn decodificar_bt(
    m: &mut Modelos,
    rc: &mut RcDec,
    est: &mut Estado,
    ch: u32,
    simbolo: &str,
    utc: i64,
    m100: i64,
) -> io::Result<Datos> {
    let (s_conn, s_t, s_lat, s_b, s_spr, s_bq, s_aq, s_dbq, s_daq) = {
        let s = &est.canales[ch as usize];
        (s.conn, s.t, s.lat, s.b, s.spr, s.bq, s.aq, s.dbq, s.daq)
    };
    let cu = est.conn_u.get(&s_conn).copied().unwrap_or(est.gmax_u);
    let cum = est.conn_umono.get(&s_conn).copied().unwrap_or(m100);
    let db;
    let dbq;
    let da;
    let daq;
    {
        let s = &mut est.canales[ch as usize];
        db = dec_campo_d(&mut s.dec, "b", m, rc)?;
        dbq = dec_campo_d(&mut s.dec, "B", m, rc)?;
        da = dec_campo_d(&mut s.dec, "a", m, rc)?;
        daq = dec_campo_d(&mut s.dec, "A", m, rc)?;
    }
    // T y E-T antes que u.
    let t = utc
        .wrapping_sub(s_lat)
        .wrapping_add(m.s_d(c!("bt_T"), &[0, ch as usize], 1, rc)?);
    let e = t.wrapping_add(m.s_d(c!("bt_ET"), &[0], 1, rc)?);
    let u = cu.wrapping_add(m.s_d(
        c!("bt_u"),
        &[
            0,
            ch as usize,
            bl(t.wrapping_sub(s_t)),
            bl(m100.wrapping_sub(cum)),
        ],
        1,
        rc,
    )?);
    est.conn_u.insert(s_conn, u);
    est.conn_umono.insert(s_conn, m100);
    if u > est.gmax_u {
        est.gmax_u = u;
        est.gmax_mono = m100;
    }
    // precio de compra y diferencial.
    let dbp = m.s_d(c!("bt_b"), &[0, ch as usize], 1, rc)?;
    let b = s_b.wrapping_add(dbp);
    let dbp0 = (dbp == 0) as usize;
    let spr = s_spr.wrapping_add(m.s_d(c!("bt_spr"), &[dbp0, ch as usize * 2 + dbp0], 1, rc)?);
    let a = b.wrapping_add(spr);
    // banderas del libro: el libro de depth del mismo simbolo, con los b y a
    // recien decodificados.
    let bkb = est
        .sym_dch
        .get(simbolo)
        .and_then(|&dc| est.canales[dc as usize].bids.cantidad(b));
    let bka = est
        .sym_dch
        .get(simbolo)
        .and_then(|&dc| est.canales[dc as usize].asks.cantidad(a));
    let mut hitb = false;
    if let Some(q0) = bkb {
        if !(dbp == 0 && q0 == s_bq) {
            hitb = m.f_d(c!("bt_Bbk"), &[dbp0, ch as usize * 2 + dbp0], rc)?;
        }
    }
    let samea = a == s_b.wrapping_add(s_spr);
    let samea_u = samea as usize;
    let mut hita = false;
    if let Some(q0) = bka {
        if !(samea && q0 == s_aq) {
            hita = m.f_d(c!("bt_Abk"), &[samea_u, ch as usize * 2 + samea_u], rc)?;
        }
    }
    // cantidades.
    let bq;
    let d_b;
    if hitb {
        bq = bkb.unwrap_or(0);
        d_b = 0;
    } else if dbp == 0 {
        let d = m.s_d(
            c!("bt_B_same"),
            &[bl(s_bq), bl(s_bq) * 64 + bl(s_dbq), ch as usize],
            1,
            rc,
        )?;
        bq = s_bq.wrapping_add(d);
        d_b = d;
    } else {
        bq = m.u_d(c!("bt_B_new"), &[bl(s_bq), ch as usize], 1, rc)? as i64;
        d_b = 0;
    }
    let aq;
    let d_a;
    if hita {
        aq = bka.unwrap_or(0);
        d_a = 0;
    } else if samea {
        let d = m.s_d(
            c!("bt_A_same"),
            &[bl(s_aq), bl(s_aq) * 64 + bl(s_daq), ch as usize],
            1,
            rc,
        )?;
        aq = s_aq.wrapping_add(d);
        d_a = d;
    } else {
        aq = m.u_d(c!("bt_A_new"), &[bl(s_aq), ch as usize], 1, rc)? as i64;
        d_a = 0;
    }
    {
        let s = &mut est.canales[ch as usize];
        s.u = u;
        s.b = b;
        s.spr = spr;
        s.bq = bq;
        s.aq = aq;
        s.dbq = d_b;
        s.daq = d_a;
        s.t = t;
        s.lat = utc.wrapping_sub(t);
    }
    apunta(&mut est.bt_top, simbolo, (b, bq, a, aq));
    Ok(Datos::BookTicker {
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
    })
}

/// Espejo de emitir_depth: pu, T y E-T, U y u y los niveles por lado.
fn decodificar_depth(
    m: &mut Modelos,
    rc: &mut RcDec,
    est: &mut Estado,
    ch: u32,
    simbolo: &str,
    utc: i64,
    m100: i64,
) -> io::Result<Datos> {
    apunta(&mut est.sym_dch, simbolo, ch);
    let (s_u, s_t, s_lat) = {
        let s = &est.canales[ch as usize];
        (s.u, s.t, s.lat)
    };
    let pu = if m.f_d(c!("d_pu="), &[0], rc)? {
        s_u
    } else {
        s_u.wrapping_add(m.s_d(c!("d_pu_v"), &[0], 1, rc)?)
    };
    // T y E-T antes que U y u (orden obligatorio).
    let t = utc
        .wrapping_sub(s_lat)
        .wrapping_add(m.s_d(c!("d_T"), &[0, ch as usize], 1, rc)?);
    let e = t.wrapping_add(m.s_d(c!("d_ET"), &[0], 1, rc)?);
    let dtl = bl(t.wrapping_sub(s_t));
    let uu = pu
        .wrapping_add(1)
        .wrapping_add(m.s_d(c!("d_U"), &[0, ch as usize, dtl], 1, rc)?);
    let u = est.gmax_u.wrapping_add(m.s_d(
        c!("d_u"),
        &[
            0,
            ch as usize,
            dtl * 64 + bl(uu.wrapping_sub(est.gmax_u)),
            bl(m100.wrapping_sub(est.gmax_mono)),
        ],
        1,
        rc,
    )?);
    if u > est.gmax_u {
        est.gmax_u = u;
        est.gmax_mono = m100;
    }
    {
        let s = &mut est.canales[ch as usize];
        s.u = u;
        s.t = t;
        s.lat = utc.wrapping_sub(t);
    }
    let btop = est.bt_top.get(simbolo).copied();
    let mut niveles: [Vec<Nivel>; 2] = [Vec::new(), Vec::new()];
    for si in 0..2u32 {
        let s = &mut est.canales[ch as usize];
        let pn = s.mp[4 + si as usize];
        let n = m.u_d(
            c!("d_n"),
            &[
                si as usize,
                ch as usize * 2 + si as usize,
                si as usize * 64 + bl(pn),
            ],
            1,
            rc,
        )? as usize;
        s.mp[4 + si as usize] = n as i64;
        let libro = if si == 0 { &mut s.bids } else { &mut s.asks };
        let top = if si == 0 {
            libro.ultimo().unwrap_or(0)
        } else {
            libro.primero().unwrap_or(0)
        };
        let mut previo: Option<i64> = None;
        let mut prg = 0usize;
        let mut lastq = 0i64;
        for i in 0..n {
            let k8 = si as usize * 4 + i.min(NIVEL_CTX);
            let existe = m.f_d(c!("d_ex"), &[k8, ch as usize * 8 + k8], rc)?;
            let pp = match previo {
                None => {
                    if existe {
                        let r = m.s_d(
                            c!("d_r0"),
                            &[si as usize, ch as usize * 2 + si as usize],
                            1,
                            rc,
                        )?;
                        libro
                            .desde(top, r)
                            .ok_or_else(|| corrupto("d_r0 apunta fuera del libro"))?
                    } else {
                        top.wrapping_add(m.s_d(c!("d_p0"), &[si as usize], 1, rc)?)
                    }
                }
                Some(q) => {
                    if existe {
                        let rr = m.u_d(
                            c!("d_rg"),
                            &[
                                k8,
                                ch as usize * 8 + k8,
                                k8 * 64 + prg,
                                (si as usize * 16 + bl(n as i64).min(15)) * 16
                                    + i.min(NIVEL_CTX_RG),
                            ],
                            1,
                            rc,
                        )?;
                        prg = bl(rr as i64);
                        libro
                            .despues(q, rr)
                            .ok_or_else(|| corrupto("d_rg apunta fuera del libro"))?
                    } else {
                        q.wrapping_add(m.u_d(c!("d_pg"), &[k8, ch as usize * 8 + k8], 1, rc)? as i64)
                    }
                }
            };
            previo = Some(pp);
            let dp = dec_campo_d(&mut s.dec, campo_precio(si), m, rc)?;
            // dctx literal de model.rs (dist en u32; ver el comentario del
            // codificador).
            let dist = (pp.wrapping_sub(top).unsigned_abs() as u64).min(DIST_MAX) as u32;
            let dctx = (64 - (dist + 1).leading_zeros()) as usize;
            let viejo = libro.cantidad(pp);
            let btq = btop.and_then(|(bb, bbq, aa, aaq)| {
                if si == 0 && bb == pp {
                    Some(bbq)
                } else if si == 1 && aa == pp {
                    Some(aaq)
                } else {
                    None
                }
            });
            let qq = match viejo {
                Some(old) => {
                    if m.f_d(
                        c!("d_q0"),
                        &[
                            si as usize * 8 + dctx,
                            ch as usize * 16 + si as usize * 8 + dctx,
                        ],
                        rc,
                    )? {
                        0
                    } else {
                        match btq {
                            Some(bq0) => {
                                if m.f_d(c!("d_qbt="), &[si as usize], rc)? {
                                    bq0
                                } else {
                                    bq0.wrapping_add(m.s_d(
                                        c!("d_qd_bt"),
                                        &[si as usize * 64 + bl(old)],
                                        1,
                                        rc,
                                    )?)
                                }
                            }
                            None => {
                                let p2 = libro.antes(pp);
                                let cx = (si as usize * 8 + dctx) * 64 + bl(old);
                                let isrev = if p2.is_some() {
                                    m.f_d(
                                        c!("d_rev"),
                                        &[si as usize, ch as usize * 2 + si as usize, cx],
                                        rc,
                                    )?
                                } else {
                                    false
                                };
                                if isrev {
                                    p2.unwrap_or(old)
                                } else {
                                    let d = m.s_d(
                                        c!("d_qd"),
                                        &[
                                            cx,
                                            ch as usize * 64 + bl(old),
                                            bl(old) * 64 + bl(s.dq[si as usize]),
                                        ],
                                        1,
                                        rc,
                                    )?;
                                    s.dq[si as usize] = d;
                                    old.wrapping_add(d)
                                }
                            }
                        }
                    }
                }
                None => {
                    if m.f_d(c!("d_qn0"), &[si as usize], rc)? {
                        0
                    } else {
                        let nb = if si == 0 {
                            libro.debajo(pp)
                        } else {
                            libro.encima(pp)
                        }
                        .unwrap_or(lastq);
                        m.u_d(
                            c!("d_qn"),
                            &[
                                (si as usize * 8 + dctx) * 64 + bl(lastq),
                                ch as usize * 64 + bl(nb),
                                bl(nb) * 64 + bl(lastq),
                            ],
                            1,
                            rc,
                        )? as i64
                    }
                }
            };
            let dq = dec_campo_d(&mut s.dec, campo_cantidad(si), m, rc)?;
            if qq != 0 {
                lastq = qq;
            }
            libro.pon(pp, qq);
            niveles[si as usize].push(Nivel {
                p: pp,
                q: qq,
                dp,
                dq,
            });
        }
    }
    Ok(Datos::Depth {
        e,
        t,
        uu,
        u,
        pu,
        niveles,
    })
}

/// Espejo de emitir_agg.
#[allow(clippy::too_many_arguments)]
fn decodificar_agg(
    m: &mut Modelos,
    rc: &mut RcDec,
    est: &mut Estado,
    ch: u32,
    simbolo: &str,
    utc: i64,
) -> io::Result<Datos> {
    let s = &mut est.canales[ch as usize];
    let a = s
        .agg
        .wrapping_add(1)
        .wrapping_add(m.s_d(c!("at_a"), &[0], 1, rc)?);
    s.agg = a;
    let f =
        s.l.wrapping_add(1)
            .wrapping_add(m.s_d(c!("at_f"), &[0], 1, rc)?);
    let l = f.wrapping_add(m.u_d(c!("at_lf"), &[0], 1, rc)? as i64);
    s.l = l;
    let mm = m.f_d(c!("at_m"), &[s.mp[0] as usize], rc)?;
    s.mp[0] = mm as i64;
    let refp = match est.bt_top.get(simbolo) {
        Some(&(bb, _, aa, _)) => {
            if mm {
                bb
            } else {
                aa
            }
        }
        None => s.mp[1],
    };
    let p = refp.wrapping_add(m.s_d(c!("at_p"), &[0], 1, rc)?);
    s.mp[1] = p;
    let q = m.u_d(c!("at_q"), &[0], 1, rc)? as i64;
    let dp = dec_campo_d(&mut s.dec, "p", m, rc)?;
    let dq = dec_campo_d(&mut s.dec, "q", m, rc)?;
    // Espejo exacto de emitir_agg: la bandera, nq solo si difiere y SIEMPRE
    // los decimales de nq (el codificador los codifica en los dos casos).
    let igual = m.f_d(c!("at_nq="), &[0], rc)?;
    let nq = if igual {
        q
    } else {
        m.u_d(c!("at_nq"), &[0], 1, rc)? as i64
    };
    let dnq = dec_campo_d(&mut s.dec, "nq", m, rc)?;
    let det = m.s_d(c!("at_ET"), &[0], 1, rc)?;
    let t = utc
        .wrapping_sub(s.lat)
        .wrapping_add(m.s_d(c!("at_T"), &[0], 1, rc)?);
    let e = t.wrapping_add(det);
    s.lat = utc.wrapping_sub(t);
    Ok(Datos::Agg {
        e,
        a,
        p,
        q,
        nq,
        f,
        l,
        t,
        m: mm,
        dp,
        dq,
        dnq,
    })
}

/// Espejo de emitir_mark.
fn decodificar_mark(
    m: &mut Modelos,
    rc: &mut RcDec,
    est: &mut Estado,
    ch: u32,
) -> io::Result<Datos> {
    let s = &mut est.canales[ch as usize];
    let e =
        s.e.wrapping_add(1000)
            .wrapping_add(m.s_d(c!("mp_E"), &[0], 1, rc)?);
    s.e = e;
    let mut v = [0i64; 5];
    v[0] = s.mp[1].wrapping_add(m.s_d(c!("mp_p"), &[0], 1, rc)?);
    v[1] = v[0].wrapping_add(m.s_d(c!("mp_ap"), &[0], 1, rc)?);
    v[2] = v[0].wrapping_add(m.s_d(c!("mp_P"), &[0], 1, rc)?);
    v[3] = v[0].wrapping_add(m.s_d(c!("mp_i"), &[0], 1, rc)?);
    v[4] = s.mp[2].wrapping_add(m.s_d(c!("mp_r"), &[0], 1, rc)?);
    s.mp[1] = v[0];
    s.mp[2] = v[4];
    let t = if m.f_d(c!("mp_T="), &[0], rc)? {
        s.mp[3]
    } else {
        e.wrapping_add(m.s_d(c!("mp_Tv"), &[0], 1, rc)?)
    };
    s.mp[3] = t;
    let mut d = [0u8; 5];
    for (k, nm) in ["p", "ap", "P", "i", "r"].iter().enumerate() {
        d[k] = dec_campo_d(&mut s.dec, nm, m, rc)?;
    }
    Ok(Datos::Mark { e, t, v, d })
}

/// Lo que la cola guarda de cada bloque.
struct EntradaBloque {
    /// Desplazamiento del bloque desde el inicio del archivo (su n_lineas).
    offset: u64,
    /// UTC (ms) de la primera linea del bloque.
    primer_utc: i64,
    /// UTC (ms) de la ultima linea del bloque.
    ultimo_utc: i64,
    /// SHA256 del JSONL original del bloque.
    sha256: [u8; 32],
}

/// Un bloque ya decodificado y comprobado contra la cola, listo para escribir.
struct BloqueJsonl {
    /// JSONL del bloque: bytes exactos, en orden.
    jsonl: Vec<u8>,
    /// Lineas del bloque.
    lineas: u64,
    /// Lineas que salieron de la seccion de respaldo.
    n_fb: u64,
}

/// Cabecera de un bloque leida y validada: todo lo que va antes de sus dos
/// secciones.
struct CabeceraBloque {
    n_lineas: u64,
    primer_utc: i64,
    ultimo_utc: i64,
    len_arit: u64,
    len_fb: u64,
    tabla: Vec<CanalTabla>,
}

/// Error de un bloque con su indice delante, para que el mensaje diga cual
/// fallo. Conserva el tipo (kind) del error original.
fn error_de_bloque(indice: usize, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("bloque {indice}: {e}"))
}

/// u64 a usize sin truncar: un desplazamiento que no cabe en la plataforma es
/// error, no panico ni vuelta a cero.
fn a_usize(v: u64) -> io::Result<usize> {
    usize::try_from(v).map_err(|_| corrupto("archivo demasiado grande para esta plataforma"))
}

/// Lee la cabecera de un bloque cuyo n_lineas ya se leyo, con las validaciones
/// de siempre y en el mismo orden. vistos son los streams ya declarados por
/// los bloques anteriores: la bandera canal nuevo se comprueba contra el y
/// cada canal se inserta al validar.
fn leer_cabecera_bloque<R: Read>(
    rd: &mut R,
    pos: &mut u64,
    n_lineas: u64,
    vistos: &mut HashSet<String>,
) -> io::Result<CabeceraBloque> {
    if n_lineas > TOPE_SECCION {
        return Err(corrupto("n_lineas de bloque absurdo"));
    }
    let primer_utc = leer_i64(rd, pos)?;
    let ultimo_utc = leer_i64(rd, pos)?;
    let len_arit = leer_u64(rd, pos)?;
    let len_fb = leer_u64(rd, pos)?;
    if len_arit > TOPE_SECCION || len_fb > TOPE_SECCION {
        return Err(corrupto("seccion demasiado grande"));
    }
    let n_canales = leer_u32(rd, pos)? as u64;
    // Cada canal necesita al menos una linea tipada en el bloque, y el
    // indice del canal vive en 8 bits.
    if n_canales > n_lineas {
        return Err(corrupto("mas canales que lineas en el bloque"));
    }
    if n_canales > MAX_CANALES as u64 {
        return Err(corrupto("mas canales que ids de 8 bits"));
    }
    let mut tabla: Vec<CanalTabla> = Vec::new();
    for _ in 0..n_canales {
        let mut nb = [0u8; 1];
        leer_exacto(rd, &mut nb, pos)?;
        let nombre = leer_cadena(rd, pos)?;
        let simbolo = leer_cadena(rd, pos)?;
        let ruta = leer_cadena(rd, pos)?;
        // La bandera canal nuevo debe coincidir con el registro de
        // streams ya vistos del archivo.
        let esperado = !vistos.contains(&nombre);
        if (nb[0] != 0) != esperado {
            return Err(corrupto("bandera canal nuevo inconsistente"));
        }
        vistos.insert(nombre.clone());
        tabla.push(CanalTabla::nuevo(nombre, simbolo, ruta));
    }
    Ok(CabeceraBloque {
        n_lineas,
        primer_utc,
        ultimo_utc,
        len_arit,
        len_fb,
        tabla,
    })
}

/// Lee las dos secciones de un bloque (cabecera ya validada) y decodifica sus
/// lineas en orden, entregando cada una a emitir en cuanto sale. Devuelve
/// cuantas lineas salieron del respaldo.
fn decodificar_bloque_en<R: Read>(
    rd: &mut R,
    pos: &mut u64,
    modelo: u8,
    cab: CabeceraBloque,
    mut emitir: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<u64> {
    let CabeceraBloque {
        n_lineas,
        len_arit,
        len_fb,
        tabla,
        ..
    } = cab;
    let mut arit: Vec<u8> = Vec::new();
    if len_arit > 0 {
        arit.try_reserve_exact(len_arit as usize)
            .map_err(|_| corrupto("reserva del flujo aritmetico"))?;
        arit.resize(len_arit as usize, 0);
        leer_exacto(rd, &mut arit, pos)?;
    }
    let mut fb: Vec<u8> = Vec::new();
    if len_fb > 0 {
        let mut datos: Vec<u8> = Vec::new();
        datos
            .try_reserve_exact(len_fb as usize)
            .map_err(|_| corrupto("reserva del respaldo"))?;
        datos.resize(len_fb as usize, 0);
        leer_exacto(rd, &mut datos, pos)?;
        let mut dz = zstd::stream::read::Decoder::new(io::Cursor::new(&datos[..]))
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("zstd: {}", e)))?;
        dz.read_to_end(&mut fb)?;
    }
    let mut texto = Vec::with_capacity(ENTREGA + 4096);
    if modelo == MODELO_4 {
        let mut lector = modelo4::Lector::nuevo(&arit, &tabla);
        let (mut fb_pos, mut n_fb) = (0, 0);
        for _ in 0..n_lineas {
            match lector.linea(&tabla)? {
                Some((ch, l, lf)) => {
                    escribir_linea(&tabla[ch], &l, &mut texto);
                    if lf {
                        texto.push(b'\n');
                    }
                }
                None => {
                    n_fb += 1;
                    texto.extend_from_slice(siguiente_del_respaldo(&fb, &mut fb_pos)?);
                }
            }
            if texto.len() >= ENTREGA {
                emitir(&texto)?;
                texto.clear();
            }
        }
        emitir(&texto)?;
        return Ok(n_fb);
    }
    let n_tabla = tabla.len();
    let mut bd = BloqueDec {
        modelos: Modelos::nueva(),
        rc: RcDec::new(&arit)?,
        est: Estado::nuevo(),
        fb,
        fb_pos: 0,
        tabla,
        siguiente_nuevo: 0,
        n_fb: 0,
    };
    // Estado de todos los canales del bloque desde el principio: los ids
    // se usan en cualquier orden.
    bd.est.canales = (0..n_tabla).map(|_| CanalEstado::default()).collect();
    for _ in 0..n_lineas {
        bd.linea(&mut texto)?;
        if texto.len() >= ENTREGA {
            emitir(&texto)?;
            texto.clear();
        }
    }
    emitir(&texto)?;
    Ok(bd.n_fb)
}

/// Decodifica UN bloque desde su rango de bytes (desde su n_lineas hasta el
/// final de su respaldo) y comprueba el resultado contra su entrada de la
/// tabla de la cola. vistos son los streams ya declarados por los bloques
/// anteriores; solo se consulta esa foto, no se modifica. Cualquier error
/// nombra el bloque con su indice.
fn decode_bloque(
    indice: usize,
    modelo: u8,
    datos_del_bloque: &[u8],
    entrada: &EntradaBloque,
    vistos: &HashSet<String>,
) -> io::Result<BloqueJsonl> {
    decodificar_un_bloque(modelo, datos_del_bloque, entrada, vistos)
        .map_err(|e| error_de_bloque(indice, e))
}

/// Cuerpo de decode_bloque, sin el indice en los errores.
fn decodificar_un_bloque(
    modelo: u8,
    datos_del_bloque: &[u8],
    entrada: &EntradaBloque,
    vistos: &HashSet<String>,
) -> io::Result<BloqueJsonl> {
    let mut rd = io::Cursor::new(datos_del_bloque);
    let mut pos = 0u64;
    let mut vistos = vistos.clone();
    let n_lineas = leer_u64(&mut rd, &mut pos)?;
    let cab = leer_cabecera_bloque(&mut rd, &mut pos, n_lineas, &mut vistos)?;
    let mut jsonl: Vec<u8> = Vec::new();
    let n_fb = decodificar_bloque_en(&mut rd, &mut pos, modelo, cab, |texto| {
        jsonl.extend_from_slice(texto);
        Ok(())
    })?;
    if pos != datos_del_bloque.len() as u64 {
        return Err(corrupto("bytes de sobra al final del bloque"));
    }
    let sha256: [u8; 32] = Sha256::digest(&jsonl).into();
    if sha256[..] != entrada.sha256[..] {
        return Err(corrupto("SHA256 del bloque no coincide"));
    }
    Ok(BloqueJsonl {
        jsonl,
        lineas: n_lineas,
        n_fb,
    })
}

/// La cabecera del archivo: el magic y con que modelo esta escrito.
fn leer_modelo<R: Read>(rd: &mut R, pos: &mut u64) -> io::Result<u8> {
    let mut magic = [0u8; 8];
    leer_exacto(rd, &mut magic, pos)?;
    if &magic != MAGIC {
        return Err(corrupto("cabecera TGLL0002 esperada"));
    }
    let mut vb = [0u8; 1];
    leer_exacto(rd, &mut vb, pos)?;
    match vb[0] {
        m @ (MODELO_3 | MODELO_4) => Ok(m),
        _ => Err(corrupto("version del modelo 3 o 4 esperada")),
    }
}

/// Decodifica un archivo TGLL0002 modelo 3 o 4 y escribe el JSONL original.
/// Verifica version, numero de bloques, tabla de bloques (offset, utc y
/// SHA256 por bloque, con el numero del bloque que falle), lineas, bytes y
/// SHA256 contra la cola: cualquier diferencia es error.
pub fn decode(input: impl Read, output: impl Write) -> io::Result<Report> {
    decode_buffered(io::BufReader::new(input), output)
}

// The caller can lend its buffer and inspect any unread bytes afterwards.
pub(super) fn decode_buffered(mut rd: impl BufRead, mut output: impl Write) -> io::Result<Report> {
    let mut sal = BufWriter::new(&mut output);
    let mut pos = 0u64;
    let modelo = leer_modelo(&mut rd, &mut pos)?;
    let mut sha = Sha256::new();
    let mut lineas = 0u64;
    let mut bytes = 0u64;
    let mut n_fb = 0u64;
    let mut bloques_leidos: u32 = 0;
    // (offset, primer_utc, ultimo_utc, SHA256 del JSONL decodificado)
    let mut tabla_leida: Vec<(u64, i64, i64, [u8; 32])> = Vec::new();
    // Streams ya declarados por bloques anteriores (para la bandera canal
    // nuevo), espejo del registro del codificador.
    let mut vistos_streams: HashSet<String> = HashSet::new();
    loop {
        // Asomar 8 bytes: magic de la cola o el n_lineas del proximo bloque.
        let mut peek = [0u8; 8];
        leer_exacto(&mut rd, &mut peek, &mut pos)?;
        if &peek == MAGIC_COLA {
            break;
        }
        let n_lineas_bloque = u64::from_le_bytes(peek);
        let offset_bloque = pos - 8;
        let cab = leer_cabecera_bloque(&mut rd, &mut pos, n_lineas_bloque, &mut vistos_streams)?;
        let (primer_utc, ultimo_utc) = (cab.primer_utc, cab.ultimo_utc);
        let mut sha_bloque = Sha256::new();
        let n_fb_bloque = decodificar_bloque_en(&mut rd, &mut pos, modelo, cab, |texto| {
            sal.write_all(texto)?;
            sha.update(texto);
            sha_bloque.update(texto);
            bytes += texto.len() as u64;
            Ok(())
        })?;
        lineas += n_lineas_bloque;
        n_fb += n_fb_bloque;
        bloques_leidos += 1;
        tabla_leida.push((
            offset_bloque,
            primer_utc,
            ultimo_utc,
            sha_bloque.finalize().into(),
        ));
    }
    // Cola: n_bloques, totales, SHA256 y tabla de bloques, todo verificado.
    let n_bloques = leer_u32(&mut rd, &mut pos)?;
    let t_lineas = leer_u64(&mut rd, &mut pos)?;
    let t_bytes = leer_u64(&mut rd, &mut pos)?;
    let mut sha_arch = [0u8; 32];
    leer_exacto(&mut rd, &mut sha_arch, &mut pos)?;
    if n_bloques != bloques_leidos {
        return Err(corrupto("numero de bloques de la cola no coincide"));
    }
    for i in 0..n_bloques as usize {
        let off = leer_u64(&mut rd, &mut pos)?;
        let p = leer_i64(&mut rd, &mut pos)?;
        let u = leer_i64(&mut rd, &mut pos)?;
        let mut hb = [0u8; 32];
        leer_exacto(&mut rd, &mut hb, &mut pos)?;
        match tabla_leida.get(i) {
            Some(&(o, pp, uu, ref huella)) if o == off && pp == p && uu == u => {
                // SHA256 del JSONL original de este bloque, bloque a bloque.
                if huella[..] != hb[..] {
                    return Err(corrupto(&format!("SHA256 del bloque {} no coincide", i)));
                }
            }
            _ => return Err(corrupto("tabla de bloques no coincide con lo leido")),
        }
    }
    if t_lineas != lineas || t_bytes != bytes {
        return Err(corrupto("lineas o bytes totales no coinciden"));
    }
    let huella = sha.finalize();
    if huella[..] != sha_arch[..] {
        return Err(corrupto("SHA256 del JSONL no coincide"));
    }
    sal.flush()?;
    Ok(Report {
        lines: lineas,
        raw_bytes: bytes,
        raw_sha256: hex(&huella),
        fallback_lines: n_fb,
    })
}

// ---------- Decodificador paralelo por bloques ----------

/// Mensaje cuando el estado compartido queda envenenado por un panico ajeno.
const MSJ_VENENO: &str = "estado compartido envenenado por un panico";

/// Salta n bytes leyendolos por un buffer fijo: si el archivo se acaba antes,
/// el error es el mismo que el de leer_exacto.
fn saltar<R: Read>(rd: &mut R, pos: &mut u64, mut n: u64) -> io::Result<()> {
    let mut pozo = [0u8; 1 << 16];
    while n > 0 {
        let k = n.min(pozo.len() as u64) as usize;
        leer_exacto(rd, &mut pozo[..k], pos)?;
        n -= k as u64;
    }
    Ok(())
}

/// Lo que un hilo necesita para decodificar su bloque.
struct TareaBloque {
    /// Rango de bytes del bloque en el archivo: [inicio, fin), desde su
    /// n_lineas hasta el final de su respaldo.
    inicio: usize,
    fin: usize,
    entrada: EntradaBloque,
    /// Streams ya declarados por los bloques anteriores.
    vistos: HashSet<String>,
}

/// Resultado de recorrer el archivo sin decodificar: una tarea por bloque y
/// los totales de la cola.
struct Plan {
    modelo: u8,
    bloques: Vec<TareaBloque>,
    lineas: u64,
    bytes: u64,
    sha256: [u8; 32],
}

/// Recorrido secuencial del archivo en memoria: cabecera, cabecera de cada
/// bloque (con las validaciones de decode) y cola, saltando las secciones.
/// Deja cada bloque con su rango de bytes, su entrada de la tabla y los
/// streams que lo preceden. Los errores de un bloque lo nombran.
fn recorrer(datos: &[u8]) -> io::Result<Plan> {
    let mut rd = io::Cursor::new(datos);
    let mut pos = 0u64;
    let modelo = leer_modelo(&mut rd, &mut pos)?;
    let mut vistos: HashSet<String> = HashSet::new();
    let mut bloques: Vec<TareaBloque> = Vec::new();
    loop {
        // Asomar 8 bytes: magic de la cola o el n_lineas del proximo bloque.
        let mut peek = [0u8; 8];
        leer_exacto(&mut rd, &mut peek, &mut pos)?;
        if &peek == MAGIC_COLA {
            break;
        }
        let indice = bloques.len();
        let offset_bloque = pos - 8;
        // Foto de los streams anteriores: cada bloque se valida contra los
        // que lo preceden, sin depender de otros hilos.
        let foto = vistos.clone();
        let cab = leer_cabecera_bloque(&mut rd, &mut pos, u64::from_le_bytes(peek), &mut vistos)
            .map_err(|e| error_de_bloque(indice, e))?;
        // Cada seccion ya paso el tope TOPE_SECCION: la suma no desborda.
        saltar(&mut rd, &mut pos, cab.len_arit + cab.len_fb)
            .map_err(|e| error_de_bloque(indice, e))?;
        bloques.push(TareaBloque {
            inicio: a_usize(offset_bloque)?,
            fin: a_usize(pos)?,
            entrada: EntradaBloque {
                offset: offset_bloque,
                primer_utc: cab.primer_utc,
                ultimo_utc: cab.ultimo_utc,
                sha256: [0u8; 32],
            },
            vistos: foto,
        });
    }
    // Cola: n_bloques, totales, SHA256 y tabla de bloques, con las mismas
    // comprobaciones que decode.
    let n_bloques = leer_u32(&mut rd, &mut pos)?;
    let lineas = leer_u64(&mut rd, &mut pos)?;
    let bytes = leer_u64(&mut rd, &mut pos)?;
    let mut sha_arch = [0u8; 32];
    leer_exacto(&mut rd, &mut sha_arch, &mut pos)?;
    if n_bloques as usize != bloques.len() {
        return Err(corrupto("numero de bloques de la cola no coincide"));
    }
    for (i, t) in bloques.iter_mut().enumerate() {
        let off = leer_u64(&mut rd, &mut pos)?;
        let p = leer_i64(&mut rd, &mut pos)?;
        let u = leer_i64(&mut rd, &mut pos)?;
        let mut hb = [0u8; 32];
        leer_exacto(&mut rd, &mut hb, &mut pos)?;
        if t.entrada.offset != off || t.entrada.primer_utc != p || t.entrada.ultimo_utc != u {
            return Err(error_de_bloque(
                i,
                corrupto("tabla de bloques no coincide con lo leido"),
            ));
        }
        t.entrada.sha256 = hb;
    }
    Ok(Plan {
        modelo,
        bloques,
        lineas,
        bytes,
        sha256: sha_arch,
    })
}

/// Estado que comparten los hilos que decodifican y el que escribe.
struct Compartido {
    /// Resultado por bloque: None mientras se decodifica, Some(Ok) listo
    /// para escribir y Some(Err) bloque que fallo.
    resultados: Vec<Option<Result<BloqueJsonl, io::Error>>>,
    /// Bloques ya escritos: el siguiente a escribir es escrito_hasta.
    escrito_hasta: usize,
    /// Bytes de JSONL decodificado listos y aun no escritos.
    en_uso: usize,
    /// Indice del primer bloque que fallo: los posteriores no se arrancan.
    primer_fallo: Option<usize>,
    /// True cuando el escritor termino con error: nadie publica ni espera mas.
    detenido: bool,
}

/// Canal de entrega entre los hilos que decodifican y el hilo que escribe.
struct Canal {
    estado: Mutex<Compartido>,
    aviso: Condvar,
}

impl Canal {
    fn nuevo(n_bloques: usize) -> Self {
        Canal {
            estado: Mutex::new(Compartido {
                resultados: (0..n_bloques).map(|_| None).collect(),
                escrito_hasta: 0,
                en_uso: 0,
                primer_fallo: None,
                detenido: false,
            }),
            aviso: Condvar::new(),
        }
    }

    /// True si ya no hay que trabajar en el bloque indice: fallo el o uno
    /// anterior, o el escritor se detuvo.
    fn parado(e: &Compartido, indice: usize) -> bool {
        e.detenido || e.primer_fallo.map_or(false, |f| f <= indice)
    }

    /// Espera de un hilo decodificador antes de arrancar el bloque indice.
    /// Devuelve false si ya no hay que trabajarlo (fallo el o uno anterior,
    /// o el escritor se detuvo). Mientras el tope este lleno no se arranca
    /// ninguno que no sea el siguiente a escribir: no tiene sentido
    /// decodificar mas si lo decodificado no va a caber, y ese bloque si
    /// arranca porque de el depende que la cola se vacie.
    fn esperar_plaza(&self, indice: usize, max_bytes_en_vuelo: usize) -> io::Result<bool> {
        let mut e = self.estado.lock().map_err(|_| corrupto(MSJ_VENENO))?;
        loop {
            if Self::parado(&e, indice) {
                return Ok(false);
            }
            if indice == e.escrito_hasta || e.en_uso < max_bytes_en_vuelo {
                return Ok(true);
            }
            e = self.aviso.wait(e).map_err(|_| corrupto(MSJ_VENENO))?;
        }
    }

    /// Publica el resultado del bloque indice. Un bloque correcto ocupa su
    /// plaza en max_bytes_en_vuelo hasta que se escribe; si no hay plaza su
    /// hilo espera, salvo que sea el siguiente a escribir: ese entra siempre,
    /// porque con la cola llena de bloques posteriores nadie la vaciaria y
    /// la espera no terminaria nunca. Un bloque que fallo detiene a los
    /// posteriores. Si la decodificacion ya se detuvo, el bloque se descarta.
    fn entregar(
        &self,
        indice: usize,
        resultado: io::Result<BloqueJsonl>,
        max_bytes_en_vuelo: usize,
    ) -> io::Result<()> {
        let mut e = self.estado.lock().map_err(|_| corrupto(MSJ_VENENO))?;
        match resultado {
            Ok(bloque) => {
                let bytes = bloque.jsonl.len();
                loop {
                    if Self::parado(&e, indice) {
                        return Ok(());
                    }
                    if indice == e.escrito_hasta
                        || e.en_uso.saturating_add(bytes) <= max_bytes_en_vuelo
                    {
                        e.en_uso += bytes;
                        e.resultados[indice] = Some(Ok(bloque));
                        self.aviso.notify_all();
                        return Ok(());
                    }
                    e = self.aviso.wait(e).map_err(|_| corrupto(MSJ_VENENO))?;
                }
            }
            Err(err) => {
                if e.primer_fallo.map_or(true, |f| indice < f) {
                    e.primer_fallo = Some(indice);
                }
                e.resultados[indice] = Some(Err(err));
                self.aviso.notify_all();
                Ok(())
            }
        }
    }

    /// Espera el resultado del bloque indice y lo saca del canal. Devuelve
    /// None si ya no va a llegar: el escritor se detuvo o fallo uno anterior.
    fn recibir(&self, indice: usize) -> io::Result<Option<Result<BloqueJsonl, io::Error>>> {
        let mut e = self.estado.lock().map_err(|_| corrupto(MSJ_VENENO))?;
        loop {
            if e.resultados[indice].is_some() {
                return Ok(e.resultados[indice].take());
            }
            if Self::parado(&e, indice) {
                return Ok(None);
            }
            e = self.aviso.wait(e).map_err(|_| corrupto(MSJ_VENENO))?;
        }
    }

    /// Marca como escrito el bloque escrito_hasta y libera sus bytes.
    fn escrito(&self, bytes: usize) -> io::Result<()> {
        let mut e = self.estado.lock().map_err(|_| corrupto(MSJ_VENENO))?;
        e.escrito_hasta += 1;
        e.en_uso = e.en_uso.saturating_sub(bytes);
        self.aviso.notify_all();
        Ok(())
    }

    /// Detiene todo: el escritor salio con error y nadie debe seguir
    /// publicando ni esperando.
    fn detener(&self) {
        if let Ok(mut e) = self.estado.lock() {
            e.detenido = true;
        }
        self.aviso.notify_all();
    }
}

/// Decodifica un archivo TGLL0002 modelo 3 que ya esta en memoria y escribe
/// el JSONL original, con hasta `hilos` bloques decodificandose a la vez.
/// hilos = 0 cuenta como 1. Con cualquier numero de hilos da exactamente lo
/// mismo que decode: mismos bytes y mismo informe.
///
/// 1. Recorre el archivo sin decodificar (cabeceras y cola, con las
///    validaciones de decode) y reparte los bloques: el hilo k decodifica
///    los bloques k, k + hilos, k + 2*hilos...
/// 2. Cada hilo decodifica sus bloques con decode_bloque, que comprueba el
///    SHA256 de cada uno contra la cola.
/// 3. El hilo llamador escribe el bloque 0, luego el 1... en cuanto cada uno
///    esta listo, y nunca uno antes que los anteriores.
///
/// Tope de memoria: un bloque decodificado ocupa su plaza en
/// max_bytes_en_vuelo desde que esta listo hasta que se escribe; si no hay
/// plaza su hilo espera, y ningun hilo arranca un bloque nuevo mientras el
/// tope este lleno. La unica excepcion en ambos casos es el bloque siguiente
/// a escribir, que entra y arranca siempre (si esperase con la cola llena de
/// bloques posteriores, nadie la vaciaria). Como el tamano de un bloque solo
/// se sabe al terminarlo, la cuenta empieza ahi: cada hilo puede tener uno
/// terminado fuera de la cuenta, y el JSONL decodificado en memoria es como
/// maximo max_bytes_en_vuelo mas el bloque que cada hilo tenga en manos.
///
/// Si un bloque falla, los anteriores se escriben completos y se devuelve el
/// error del de indice menor, que lo nombra; los demas hilos terminan sin
/// arrancar bloques nuevos. Los totales y el SHA256 se comprueban contra la
/// cola como en decode.
pub fn decode_paralelo(
    datos: &[u8],
    hilos: usize,
    max_bytes_en_vuelo: usize,
    mut output: impl Write,
) -> io::Result<Report> {
    let hilos = hilos.max(1);
    let plan = recorrer(datos)?;
    let n = plan.bloques.len();
    let canal = Canal::nuevo(n);
    let mut sal = BufWriter::new(&mut output);
    let mut sha = Sha256::new();
    let mut lineas = 0u64;
    let mut bytes = 0u64;
    let mut n_fb = 0u64;
    // Error del escritor (bloque que fallo, salida o estado compartido): se
    // devuelve cuando los hilos hayan terminado.
    let mut fallo: Option<io::Error> = None;
    if n > 0 {
        let activos = hilos.min(n);
        thread::scope(|ambito| {
            for k in 0..activos {
                let (modelo, tareas) = (plan.modelo, &plan.bloques);
                let canal = &canal;
                ambito.spawn(move || {
                    for (i, t) in tareas.iter().enumerate().skip(k).step_by(activos) {
                        // unwrap_or no entra en panico: Err solo llega si el
                        // estado compartido se enveneno, y entonces se para.
                        if !canal.esperar_plaza(i, max_bytes_en_vuelo).unwrap_or(false) {
                            break;
                        }
                        let resultado = decode_bloque(
                            i,
                            modelo,
                            &datos[t.inicio..t.fin],
                            &t.entrada,
                            &t.vistos,
                        );
                        if canal.entregar(i, resultado, max_bytes_en_vuelo).is_err() {
                            break;
                        }
                    }
                });
            }
            // Escritor: el hilo llamador, asi `output` no cambia de hilo.
            let mut escritor = || -> io::Result<()> {
                for i in 0..n {
                    let Some(resultado) = canal.recibir(i)? else {
                        break;
                    };
                    let bloque = resultado?;
                    sal.write_all(&bloque.jsonl)?;
                    sha.update(&bloque.jsonl);
                    lineas += bloque.lineas;
                    bytes += bloque.jsonl.len() as u64;
                    n_fb += bloque.n_fb;
                    canal.escrito(bloque.jsonl.len())?;
                }
                Ok(())
            };
            if let Err(e) = escritor() {
                fallo = Some(e);
                canal.detener();
            }
        });
    }
    if let Some(e) = fallo {
        return Err(e);
    }
    // Totales y SHA256 contra la cola, como en decode.
    if plan.lineas != lineas || plan.bytes != bytes {
        return Err(corrupto("lineas o bytes totales no coinciden"));
    }
    let huella = sha.finalize();
    if huella[..] != plan.sha256[..] {
        return Err(corrupto("SHA256 del JSONL no coincide"));
    }
    sal.flush()?;
    Ok(Report {
        lines: lineas,
        raw_bytes: bytes,
        raw_sha256: hex(&huella),
        fallback_lines: n_fb,
    })
}

// ---------- Pruebas ----------

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::io::Cursor;

    /// Id y vuelta exacta: codifica jsonl, decodifica y compara los bytes,
    /// con el tamano de bloque que pida la prueba. Lo hace con los dos modelos,
    /// que tienen que dar el mismo informe, y devuelve lo del 3.
    fn ida_y_vuelta(jsonl: &str, tamano_bloque: u64) -> (Vec<u8>, Report, Report) {
        let hecho = MODELOS.map(|modelo| {
            let mut comp = Vec::new();
            let re =
                encode_bloques(jsonl.as_bytes(), &mut comp, tamano_bloque, modelo).expect("encode");
            let mut sal = Vec::new();
            let rd = decode(Cursor::new(&comp[..]), &mut sal).expect("decode");
            assert_eq!(sal, jsonl.as_bytes(), "difiere con el modelo {modelo}");
            (comp, re, rd)
        });
        let [tres, cuatro] = hecho;
        assert_eq!((&tres.1, &tres.2), (&cuatro.1, &cuatro.2));
        tres
    }

    const MODELOS: [u8; 2] = [MODELO_3, MODELO_4];

    fn comprime(jsonl: &str, tamano_bloque: u64, modelo: u8) -> Vec<u8> {
        let mut comp = Vec::new();
        encode_bloques(jsonl.as_bytes(), &mut comp, tamano_bloque, modelo).expect("encode");
        comp
    }

    /// Sobre alfabetico de 12 claves, como el capturador. El campo de
    /// generacion se llama generacion porque "gen" es palabra reservada en
    /// edition 2024 (arreglo A2 del consejo).
    fn sobre(
        conn: i64,
        generacion: Option<i64>,
        ing: i64,
        mono: i64,
        utc: i64,
        ruta: &str,
        seq: i64,
        shard: i64,
        stream: &str,
        simbolo: &str,
        payload: &str,
    ) -> String {
        let generacion_txt = match generacion {
            Some(g) => g.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"connection\":{},\"depth_generation\":{},\"ingest_seq\":{},\"kind\":\"frame\",\"payload\":{},\"recv_mono_ns\":{},\"recv_utc_ms\":{},\"route\":\"{}\",\"seq\":{},\"shard\":{},\"stream\":\"{}\",\"symbol\":\"{}\"}}",
            conn,
            generacion_txt,
            ing,
            serde_json::to_string(payload).expect("serializar payload"),
            mono,
            utc,
            ruta,
            seq,
            shard,
            stream,
            simbolo
        )
    }

    /// Carga util de bookTicker en el orden de campos de Binance.
    fn bt(
        stream: &str,
        u: i64,
        s: &str,
        b: &str,
        bq: &str,
        a: &str,
        aq: &str,
        t: i64,
        e: i64,
    ) -> String {
        format!(
            "{{\"stream\":\"{}\",\"data\":{{\"e\":\"bookTicker\",\"u\":{},\"s\":\"{}\",\"ps\":\"{}\",\"b\":\"{}\",\"B\":\"{}\",\"a\":\"{}\",\"A\":\"{}\",\"T\":{},\"E\":{},\"st\":1}}}}",
            stream, u, s, s, b, bq, a, aq, t, e
        )
    }

    /// Carga util de depth con niveles por lado.
    fn depth(
        stream: &str,
        e: i64,
        t: i64,
        s: &str,
        uu: i64,
        u: i64,
        pu: i64,
        bids: &[(&str, &str)],
        asks: &[(&str, &str)],
    ) -> String {
        let mut p = format!(
            "{{\"stream\":\"{}\",\"data\":{{\"e\":\"depthUpdate\",\"E\":{},\"T\":{},\"s\":\"{}\",\"ps\":\"{}\",\"U\":{},\"u\":{},\"pu\":{},",
            stream, e, t, s, s, uu, u, pu
        );
        for (k, lv) in [("b", bids), ("a", asks)] {
            p.push_str(&format!("\"{}\":[", k));
            for (i, (pr, q)) in lv.iter().enumerate() {
                if i > 0 {
                    p.push(',');
                }
                p.push_str(&format!("[\"{}\",\"{}\"]", pr, q));
            }
            p.push_str("],");
        }
        p.push_str("\"st\":1}}");
        p
    }

    /// Carga util de aggTrade.
    fn agg(
        stream: &str,
        e: i64,
        a: i64,
        s: &str,
        p: &str,
        q: &str,
        nq: &str,
        f: i64,
        l: i64,
        t: i64,
        m: bool,
    ) -> String {
        format!(
            "{{\"stream\":\"{}\",\"data\":{{\"e\":\"aggTrade\",\"E\":{},\"a\":{},\"s\":\"{}\",\"p\":\"{}\",\"q\":\"{}\",\"nq\":\"{}\",\"f\":{},\"l\":{},\"T\":{},\"m\":{},\"st\":1}}}}",
            stream, e, a, s, p, q, nq, f, l, t, m
        )
    }

    /// Carga util de markPrice.
    fn mark(
        stream: &str,
        e: i64,
        s: &str,
        p: &str,
        ap: &str,
        big: &str,
        i: &str,
        r: &str,
        t: i64,
    ) -> String {
        format!(
            "{{\"stream\":\"{}\",\"data\":{{\"e\":\"markPriceUpdate\",\"E\":{},\"s\":\"{}\",\"p\":\"{}\",\"ap\":\"{}\",\"P\":\"{}\",\"i\":\"{}\",\"r\":\"{}\",\"T\":{},\"st\":1}}}}",
            stream, e, s, p, ap, big, i, r, t
        )
    }

    /// Las 9 lineas sinteticas de los cuatro tipos, con el estado evolucionando:
    /// dos bookTicker (la segunda repite precio de compra para bt_B_same y
    /// mantiene el ask en bid + spread para bt_A_same), tres depth (la primera
    /// crea 5 niveles y 2 asks, la segunda crea un nivel nuevo, actualiza uno
    /// existente, borra otro y actualiza la punta con d_qd_bt, la tercera
    /// revierte la cantidad para la bandera d_rev), dos aggTrade (nq igual
    /// y distinto, agresor comprador y vendedor) y dos markPrice (funding
    /// positivo y negativo).
    fn lineas_basicas() -> Vec<String> {
        let st = "btcusdt@bookTicker";
        let sd = "btcusdt@depth@100ms";
        let sa = "btcusdt@aggTrade";
        let sm = "btcusdt@markPrice@1s";
        let sy = "BTCUSDT";
        vec![
            sobre(
                1,
                Some(5),
                1,
                100_000_000,
                1_000_000,
                "ws",
                1,
                0,
                st,
                sy,
                &bt(
                    st, 100, sy, "60000.10", "2.500", "60000.20", "3.000", 999_000, 1_000_000,
                ),
            ),
            sobre(
                1,
                Some(5),
                2,
                100_100_000,
                1_000_100,
                "ws",
                2,
                0,
                st,
                sy,
                &bt(
                    st, 110, sy, "60000.10", "2.600", "60000.20", "3.100", 1_000_000, 1_000_100,
                ),
            ),
            sobre(
                2,
                None,
                3,
                100_200_000,
                1_000_200,
                "ws",
                1,
                0,
                sd,
                sy,
                &depth(
                    sd,
                    1_000_200,
                    1_000_100,
                    sy,
                    1,
                    120,
                    0,
                    &[
                        ("59999.70", "0"),
                        ("59999.80", "2.000"),
                        ("59999.90", "1.000"),
                        ("60000.00", "7.000"),
                        ("60000.10", "5.000"),
                    ],
                    &[("60000.20", "3.000"), ("60000.30", "4.000")],
                ),
            ),
            sobre(
                2,
                None,
                4,
                100_300_000,
                1_000_300,
                "ws",
                2,
                0,
                sd,
                sy,
                &depth(
                    sd,
                    1_000_300,
                    1_000_200,
                    sy,
                    2,
                    130,
                    120,
                    &[
                        ("59999.95", "1.500"),
                        ("60000.00", "8.000"),
                        ("60000.10", "2.500"),
                    ],
                    &[("60000.20", "0"), ("60000.40", "9.000")],
                ),
            ),
            sobre(
                2,
                None,
                5,
                100_400_000,
                1_000_400,
                "ws",
                3,
                0,
                sd,
                sy,
                &depth(
                    sd,
                    1_000_400,
                    1_000_300,
                    sy,
                    3,
                    140,
                    130,
                    &[("60000.00", "7.000")],
                    &[("60000.30", "4.500")],
                ),
            ),
            sobre(
                3,
                None,
                7,
                100_500_000,
                1_000_500,
                "ws",
                1,
                0,
                sa,
                sy,
                &agg(
                    sa, 1_000_500, 1000, sy, "60000.15", "1.000", "1.000", 900, 999, 1_000_400,
                    false,
                ),
            ),
            sobre(
                3,
                None,
                8,
                100_600_000,
                1_000_600,
                "ws",
                2,
                1,
                sa,
                sy,
                &agg(
                    sa, 1_000_600, 1001, sy, "60000.10", "1.500", "2.000", 1000, 1005, 1_000_500,
                    true,
                ),
            ),
            sobre(
                4,
                None,
                9,
                100_700_000,
                1_000_700,
                "ws",
                1,
                0,
                sm,
                sy,
                &mark(
                    sm,
                    1_000_700,
                    sy,
                    "60000.50",
                    "60000.60",
                    "5.0",
                    "0.0100",
                    "0.00010000",
                    1_000_700,
                ),
            ),
            sobre(
                4,
                None,
                10,
                100_800_000,
                1_000_800,
                "ws",
                2,
                0,
                sm,
                sy,
                &mark(
                    sm,
                    1_001_700,
                    sy,
                    "60000.40",
                    "60000.50",
                    "5.0",
                    "0.0100",
                    "-0.00010000",
                    1_001_700,
                ),
            ),
        ]
    }

    /// n_bloques de la cola del archivo comprimido.
    fn bloques_del_archivo(comp: &[u8]) -> u32 {
        let pos = comp
            .windows(8)
            .rposition(|w| w == MAGIC_COLA.as_slice())
            .expect("magic de cola");
        let mut b = [0u8; 4];
        b.copy_from_slice(&comp[pos + 8..pos + 12]);
        u32::from_le_bytes(b)
    }

    #[test]
    fn ida_y_vuelta_cuatro_tipos() {
        let base = lineas_basicas();
        let mut jsonl = String::new();
        for l in &base {
            jsonl.push_str(l);
            jsonl.push('\n');
        }
        let (_, re, rd) = ida_y_vuelta(&jsonl, 1 << 20);
        assert_eq!(re.lines, base.len() as u64);
        assert_eq!(
            rd.fallback_lines, 0,
            "las lineas sinteticas deben ser tipadas"
        );
        assert_eq!(re, rd);
        let mut h = Sha256::new();
        h.update(jsonl.as_bytes());
        assert_eq!(rd.raw_sha256, hex(&h.finalize()));
    }

    #[test]
    fn funding_negativo_en_mark_price() {
        let sm = "btcusdt@markPrice@1s";
        let sy = "BTCUSDT";
        let l1 = sobre(
            1,
            None,
            1,
            100_000_000,
            1_000_000,
            "ws",
            1,
            0,
            sm,
            sy,
            &mark(
                sm,
                1_000_000,
                sy,
                "60000.50",
                "60000.60",
                "5.0",
                "0.0100",
                "0.00010000",
                1_000_000,
            ),
        );
        let l2 = sobre(
            1,
            None,
            2,
            100_200_000,
            1_000_200,
            "ws",
            2,
            0,
            sm,
            sy,
            &mark(
                sm,
                1_001_000,
                sy,
                "60000.40",
                "60000.50",
                "5.0",
                "0.0100",
                "-0.00010000",
                1_001_000,
            ),
        );
        let jsonl = format!("{}\n{}\n", l1, l2);
        let (_, re, rd) = ida_y_vuelta(&jsonl, 1 << 20);
        assert_eq!(rd.fallback_lines, 0, "el funding negativo debe ser tipado");
        assert_eq!(re, rd);
    }

    #[test]
    fn depth_con_listas_vacias() {
        let sd = "btcusdt@depth@100ms";
        let sy = "BTCUSDT";
        let l1 = sobre(
            1,
            None,
            1,
            100_000_000,
            1_000_000,
            "ws",
            1,
            0,
            sd,
            sy,
            &depth(sd, 1_000_000, 999_000, sy, 1, 5, 0, &[], &[]),
        );
        let jsonl = format!("{}\n", l1);
        let (_, re, rd) = ida_y_vuelta(&jsonl, 1 << 20);
        assert_eq!(rd.fallback_lines, 0);
        assert_eq!(re.lines, 1);
        assert_eq!(re, rd);
    }

    #[test]
    fn canal_nuevo_a_mitad() {
        let s1 = "btcusdt@bookTicker";
        let s2 = "ethusdt@bookTicker";
        let y1 = "BTCUSDT";
        let y2 = "ETHUSDT";
        let mut jsonl = String::new();
        jsonl.push_str(&sobre(
            1,
            Some(1),
            1,
            100_000_000,
            1_000_000,
            "ws",
            1,
            0,
            s1,
            y1,
            &bt(
                s1, 100, y1, "60000.10", "2.500", "60000.20", "3.000", 999_000, 1_000_000,
            ),
        ));
        jsonl.push('\n');
        jsonl.push_str(&sobre(
            2,
            None,
            2,
            100_100_000,
            1_000_100,
            "ws",
            1,
            0,
            s2,
            y2,
            &bt(
                s2, 500, y2, "3000.55", "10.000", "3000.60", "11.000", 1_000_050, 1_000_100,
            ),
        ));
        jsonl.push('\n');
        jsonl.push_str(&sobre(
            2,
            None,
            3,
            100_200_000,
            1_000_200,
            "ws",
            2,
            0,
            s2,
            y2,
            &bt(
                s2, 510, y2, "3000.55", "10.500", "3000.60", "11.500", 1_000_150, 1_000_200,
            ),
        ));
        jsonl.push('\n');
        jsonl.push_str(&sobre(
            1,
            Some(1),
            4,
            100_300_000,
            1_000_300,
            "ws",
            2,
            0,
            s1,
            y1,
            &bt(
                s1, 110, y1, "60000.10", "2.600", "60000.20", "3.100", 1_000_250, 1_000_300,
            ),
        ));
        jsonl.push('\n');
        let (_, re, rd) = ida_y_vuelta(&jsonl, 1 << 20);
        assert_eq!(rd.fallback_lines, 0);
        assert_eq!(re.lines, 4);
        assert_eq!(re, rd);
    }

    #[test]
    fn lineas_malas_a_respaldo() {
        let s1 = "btcusdt@bookTicker";
        let y1 = "BTCUSDT";
        let buena = sobre(
            1,
            Some(1),
            1,
            100_000_000,
            1_000_000,
            "ws",
            1,
            0,
            s1,
            y1,
            &bt(
                s1, 100, y1, "60000.10", "2.500", "60000.20", "3.000", 999_000, 1_000_000,
            ),
        );
        // bt con el orden de campos cambiado: parsea, pero la reconstruccion
        // canonica no coincide y cae a respaldo.
        let desordenada = sobre(
            1,
            Some(1),
            2,
            100_100_000,
            1_000_100,
            "ws",
            2,
            0,
            s1,
            y1,
            "{\"stream\":\"btcusdt@bookTicker\",\"data\":{\"e\":\"bookTicker\",\"s\":\"BTCUSDT\",\"u\":110,\"ps\":\"BTCUSDT\",\"b\":\"60000.10\",\"B\":\"2.600\",\"a\":\"60000.20\",\"A\":\"3.100\",\"T\":1000000,\"E\":1000100,\"st\":1}}",
        );
        // misma plantilla pero route distinta a la del canal.
        let otra_ruta = sobre(
            1,
            Some(1),
            3,
            100_200_000,
            1_000_200,
            "rest",
            3,
            0,
            s1,
            y1,
            &bt(
                s1, 120, y1, "60000.10", "2.700", "60000.20", "3.200", 1_000_150, 1_000_200,
            ),
        );
        let mut jsonl = String::new();
        jsonl.push_str(&buena);
        jsonl.push('\n');
        jsonl.push_str("no soy json\n");
        jsonl.push('\n');
        jsonl.push_str("{\"foo\":1}\n");
        jsonl.push_str(&desordenada);
        jsonl.push('\n');
        jsonl.push_str(&otra_ruta);
        jsonl.push('\n');
        let (_, re, rd) = ida_y_vuelta(&jsonl, 1 << 20);
        assert_eq!(re.lines, 6);
        // Arreglo A3 del consejo: son 5 lineas de respaldo (basura, vacia,
        // JSON sin sobre, desordenada y otra ruta), no 4.
        assert_eq!(
            rd.fallback_lines, 5,
            "basura, vacia, JSON sin sobre, desordenada y otra ruta van a respaldo"
        );
        assert_eq!(re, rd);
    }

    #[test]
    fn ultima_linea_sin_lf() {
        let base = lineas_basicas();
        // tipada sin LF final
        let mut jsonl = String::new();
        jsonl.push_str(&base[0]);
        jsonl.push('\n');
        jsonl.push_str(&base[1]);
        let (_, re, rd) = ida_y_vuelta(&jsonl, 1 << 20);
        assert_eq!(re.lines, 2);
        assert_eq!(rd.fallback_lines, 0);
        // respaldo sin LF final
        let mut jsonl2 = String::from("{\"x\":1}\n");
        jsonl2.push_str("basura sin json");
        let (_, re2, rd2) = ida_y_vuelta(&jsonl2, 1 << 20);
        assert_eq!(re2.lines, 2);
        assert_eq!(rd2.fallback_lines, 2);
    }

    #[test]
    fn dos_bloques_y_reinicio_de_estado() {
        let base = lineas_basicas();
        let mut jsonl = String::new();
        for l in &base {
            jsonl.push_str(l);
            jsonl.push('\n');
        }
        let (comp, re, rd) = ida_y_vuelta(&jsonl, 3);
        assert_eq!(re.lines, base.len() as u64);
        assert_eq!(
            re.fallback_lines, 0,
            "con bloques pequenos nada debe caer a respaldo"
        );
        assert_eq!(re, rd);
        assert_eq!(
            bloques_del_archivo(&comp),
            3,
            "9 lineas con bloques de 3 dan 3 bloques"
        );
        // El bloque 2 empieza con el estado vacio: la depth de la linea 4
        // codifica sus niveles como nuevos y aun asi reconstruye exacto.
    }

    #[test]
    fn byte_alterado_detectado() {
        for modelo in MODELOS {
            let base = lineas_basicas();
            let mut jsonl = String::new();
            for _ in 0..3 {
                for l in &base {
                    jsonl.push_str(l);
                    jsonl.push('\n');
                }
            }
            let comp = comprime(&jsonl, 64, modelo);
            // Control: el archivo intacto decodifica.
            let mut sal = Vec::new();
            assert!(decode(Cursor::new(&comp[..]), &mut sal).is_ok());
            // Un byte del medio: cae dentro del flujo aritmetico del bloque.
            // Arreglo A3 del consejo: variable local para el indice (E0502).
            let mut malo = comp.clone();
            let mitad = malo.len() / 2;
            malo[mitad] ^= 0xFF;
            let mut sal = Vec::new();
            assert!(
                decode(Cursor::new(&malo[..]), &mut sal).is_err(),
                "el byte del medio no se detecto"
            );
            // El ultimo byte: el SHA256 del ultimo bloque de la tabla de la cola.
            let mut malo = comp.clone();
            let n = malo.len();
            malo[n - 1] ^= 0xFF;
            let mut sal = Vec::new();
            assert!(
                decode(Cursor::new(&malo[..]), &mut sal).is_err(),
                "el byte final no se detecto"
            );
            // Un byte del magic de cabecera.
            let mut malo = comp.clone();
            malo[3] ^= 0xFF;
            let mut sal = Vec::new();
            assert!(
                decode(Cursor::new(&malo[..]), &mut sal).is_err(),
                "el byte del magic no se detecto"
            );
            // Un byte de la version del modelo: rechazo de version.
            let mut malo = comp.clone();
            malo[8] ^= 0xFF;
            let mut sal = Vec::new();
            assert!(
                decode(Cursor::new(&malo[..]), &mut sal).is_err(),
                "la version alterada no se detecto"
            );
        }
    }

    #[test]
    fn entrada_vacia() {
        for modelo in MODELOS {
            let mut comp = Vec::new();
            let re = encode_bloques(Cursor::new(b""), &mut comp, 64, modelo).expect("encode vacio");
            let mut sal = Vec::new();
            let rd = decode(Cursor::new(&comp[..]), &mut sal).expect("decode vacio");
            assert!(sal.is_empty());
            assert_eq!(re, rd);
            let h = Sha256::new();
            assert_eq!(rd.raw_sha256, hex(&h.finalize()));
        }
    }

    #[test]
    fn decimales_de_cualquier_largo() {
        let largo = format!("-0.{}1", "0".repeat(90));
        for s in ["0", "-1", "12.340", "9223372036854775807", &largo] {
            let (v, d) = dec(s).expect(s);
            assert_eq!(de_antes::fmt_dec(v, d), s);
            let mut otra = Vec::new();
            (v, d).poner(&mut otra);
            assert_eq!(otra, s.as_bytes());
        }
    }

    /// Valores exactos de squash_i copiados de cm_entero.rs (la interpolacion
    /// de la tabla SQ_T): p12 se recorta a [1, 4095] antes de codificar, asi
    /// que 4095 es el maximo que puede llegar al codificador.
    #[test]
    fn squash_i_valores_de_cm_entero() {
        assert_eq!(squash_i(0), 2047);
        assert_eq!(squash_i(256), 2994);
        assert_eq!(squash_i(-256), 1101);
        assert_eq!(squash_i(2047), 4094);
        assert_eq!(squash_i(-2047), 1);
        assert_eq!(squash_i(2048), 4095);
    }

    /// PARTE C: el SHA256 por bloque de la tabla de la cola detecta que
    /// bloque fallo, con su numero en el error. Se altera el SHA GUARDADO del
    /// bloque 1 (el segundo de tres), asi el contenido decodifica intacto y
    /// el fallo solo puede venir de la comprobacion por bloque.
    #[test]
    fn sha_por_bloque_alterado_detecta_el_bloque() {
        for modelo in MODELOS {
            let base = lineas_basicas();
            let mut jsonl = String::new();
            for l in &base {
                jsonl.push_str(l);
                jsonl.push('\n');
            }
            let comp = comprime(&jsonl, 3, modelo);
            assert_eq!(bloques_del_archivo(&comp), 3);
            // Cola: magic(8) + n_bloques(4) + lineas(8) + bytes(8) + SHA total(32)
            // y por bloque offset(8) + primer(8) + ultimo(8) + SHA(32).
            let pos_cola = comp
                .windows(8)
                .rposition(|w| w == MAGIC_COLA.as_slice())
                .expect("magic de cola");
            let entrada_b1 = pos_cola + 8 + 4 + 8 + 8 + 32 + (8 + 8 + 8 + 32);
            let mut malo = comp.clone();
            let i = entrada_b1 + 24 + 5; // un byte del SHA del bloque 1
            malo[i] ^= 0xFF;
            let mut sal = Vec::new();
            let err =
                decode(Cursor::new(&malo[..]), &mut sal).expect_err("el SHA alterado debe fallar");
            assert!(
                err.to_string().contains("bloque 1"),
                "el error debe nombrar el bloque: {}",
                err
            );
            // Control: el archivo intacto decodifica.
            let mut sal2 = Vec::new();
            assert!(decode(Cursor::new(&comp[..]), &mut sal2).is_ok());
        }
    }

    // ---------- Pruebas del decodificador paralelo ----------

    /// 45 lineas (las 9 basicas x 5) comprimidas en bloques de 3: 15 bloques.
    /// El formato en disco es el de siempre; solo cambia el tamano de bloque
    /// de la prueba (encode_bloques), igual que en las demas.
    fn quince_bloques(modelo: u8) -> (Vec<u8>, String) {
        let base = lineas_basicas();
        let mut jsonl = String::new();
        for _ in 0..5 {
            for l in &base {
                jsonl.push_str(l);
                jsonl.push('\n');
            }
        }
        let comp = comprime(&jsonl, 3, modelo);
        assert_eq!(
            bloques_del_archivo(&comp),
            15,
            "45 lineas con bloques de 3 dan 15 bloques"
        );
        (comp, jsonl)
    }

    /// decode_paralelo con hilos hilos y un tope de memoria debe dar los
    /// mismos bytes y el mismo informe que decode.
    fn paralelo_igual_a_decode(comp: &[u8], jsonl: &str, hilos: usize, max_bytes_en_vuelo: usize) {
        let mut salida_serie = Vec::new();
        let informe_serie = decode(Cursor::new(comp), &mut salida_serie).expect("decode");
        assert_eq!(salida_serie, jsonl.as_bytes());
        let mut salida = Vec::new();
        let informe =
            decode_paralelo(comp, hilos, max_bytes_en_vuelo, &mut salida).unwrap_or_else(|e| {
                panic!("decode_paralelo con {hilos} hilos y tope {max_bytes_en_vuelo}: {e}")
            });
        assert_eq!(
            salida, salida_serie,
            "los bytes difieren con {hilos} hilos y tope {max_bytes_en_vuelo}"
        );
        assert_eq!(
            informe, informe_serie,
            "el informe difiere con {hilos} hilos y tope {max_bytes_en_vuelo}"
        );
    }

    /// Rango [inicio, fin) de las dos secciones del bloque que empieza en p
    /// (su n_lineas): el flujo aritmetico va primero y el respaldo al final.
    fn secciones_del_bloque(comp: &[u8], p: usize) -> (usize, usize) {
        let u32_en = |q: usize| u32::from_le_bytes(comp[q..q + 4].try_into().expect("4 bytes"));
        let u64_en = |q: usize| u64::from_le_bytes(comp[q..q + 8].try_into().expect("8 bytes"));
        let mut q = p + 8 + 8 + 8;
        let len_arit = u64_en(q);
        q += 8;
        let len_fb = u64_en(q);
        q += 8;
        let n_canales = u32_en(q);
        q += 4;
        for _ in 0..n_canales {
            q += 1; // bandera canal nuevo
            for _ in 0..3 {
                let n = u32_en(q);
                q += 4 + n as usize;
            }
        }
        (q, q + len_arit as usize + len_fb as usize)
    }

    /// Rango [inicio, fin) de las secciones del bloque indice (desde 0).
    fn secciones_del_bloque_n(comp: &[u8], indice: usize) -> (usize, usize) {
        let mut p = MAGIC.len() + 1;
        for _ in 0..indice {
            p = secciones_del_bloque(comp, p).1;
        }
        secciones_del_bloque(comp, p)
    }

    /// Offset en el archivo del magic de la cola.
    fn pos_de_cola(comp: &[u8]) -> usize {
        comp.windows(8)
            .rposition(|w| w == MAGIC_COLA.as_slice())
            .expect("magic de cola")
    }

    /// Offset en el archivo de la entrada de la tabla de la cola que
    /// corresponde al bloque indice (desde 0).
    fn entrada_de_tabla(comp: &[u8], indice: usize) -> usize {
        // Cola: magic(8) + n_bloques(4) + lineas(8) + bytes(8) + SHA total(32)
        // y por bloque offset(8) + primer(8) + ultimo(8) + SHA(32).
        pos_de_cola(comp) + 8 + 4 + 8 + 8 + 32 + indice * (8 + 8 + 8 + 32)
    }

    #[test]
    fn decode_paralelo_igual_a_decode_con_1_2_y_4_hilos() {
        for modelo in MODELOS {
            let (comp, jsonl) = quince_bloques(modelo);
            for hilos in [1usize, 2, 4] {
                paralelo_igual_a_decode(&comp, &jsonl, hilos, 1 << 20);
            }
            // 0 cuenta como 1; mas hilos que bloques no cambia nada; 3, 5, 15 y
            // 16 ejercitan otros repartos (un hilo por bloque, y de sobra).
            for hilos in [0usize, 3, 5, 15, 16, 64] {
                paralelo_igual_a_decode(&comp, &jsonl, hilos, 1 << 20);
            }
        }
    }

    #[test]
    fn decode_paralelo_tope_de_memoria_pequeno_no_cambia_el_resultado() {
        for modelo in MODELOS {
            let (comp, jsonl) = quince_bloques(modelo);
            // Topes mas pequenos que un bloque, 0 inclusive: cada bloque espera
            // a ser el siguiente en escribirse.
            for hilos in [1usize, 2, 4, 8] {
                for tope in [0usize, 1, 100] {
                    paralelo_igual_a_decode(&comp, &jsonl, hilos, tope);
                }
            }
            // Tope de un bloque y medio: unos bloques esperan su plaza y otros no.
            paralelo_igual_a_decode(&comp, &jsonl, 4, jsonl.len() / 10);
        }
    }

    /// Un byte del flujo aritmetico del bloque 5 alterado: el recorrido de
    /// cabeceras pasa (solo toca las secciones) y el fallo es del bloque.
    #[test]
    fn decode_paralelo_bloque_corrupto_nombra_el_bloque() {
        for modelo in MODELOS {
            let (comp, jsonl) = quince_bloques(modelo);
            let mut malo = comp.clone();
            let (inicio, fin) = secciones_del_bloque_n(&malo, 5);
            malo[inicio + (fin - inicio) / 2] ^= 0xFF;
            for hilos in [1usize, 2, 4] {
                let mut salida = Vec::new();
                let err = decode_paralelo(&malo, hilos, 1 << 20, &mut salida)
                    .expect_err("el bloque corrupto debe fallar");
                assert!(
                    err.to_string().contains("bloque 5"),
                    "el error debe nombrar el bloque: {err}"
                );
                // Los 5 bloques anteriores (15 lineas) se escribieron enteros y
                // nada del bloque corrupto.
                let esperado: String = jsonl.lines().take(15).map(|l| format!("{l}\n")).collect();
                assert_eq!(
                    salida,
                    esperado.as_bytes(),
                    "lo escrito antes del bloque corrupto cambia con {hilos} hilos"
                );
            }
            // Control: el archivo intacto decodifica.
            paralelo_igual_a_decode(&comp, &jsonl, 4, 1 << 20);
        }
    }

    /// El SHA GUARDADO del bloque 1 alterado en la cola: el contenido
    /// decodifica intacto y el fallo solo puede venir de la comprobacion del
    /// SHA256 de cada bloque contra la tabla.
    #[test]
    fn decode_paralelo_sha_de_bloque_alterado_nombra_el_bloque() {
        for modelo in MODELOS {
            let (comp, jsonl) = quince_bloques(modelo);
            let mut malo = comp.clone();
            let i = entrada_de_tabla(&malo, 1) + 24 + 5;
            malo[i] ^= 0xFF;
            for hilos in [1usize, 2, 4] {
                let mut salida = Vec::new();
                let err = decode_paralelo(&malo, hilos, 1 << 20, &mut salida)
                    .expect_err("el SHA alterado debe fallar");
                assert!(
                    err.to_string().contains("bloque 1"),
                    "el error debe nombrar el bloque: {err}"
                );
                // Solo el bloque 0 (3 lineas) llega a escribirse.
                let esperado: String = jsonl.lines().take(3).map(|l| format!("{l}\n")).collect();
                assert_eq!(salida, esperado.as_bytes());
            }
        }
    }

    #[test]
    fn decode_paralelo_entrada_vacia_y_archivos_invalidos() {
        for modelo in MODELOS {
            // Vacio: nada escrito y el mismo informe que decode, con cualquier tope.
            let mut vacio = Vec::new();
            encode_bloques(Cursor::new(b""), &mut vacio, 64, modelo).expect("encode vacio");
            let mut salida_serie = Vec::new();
            let informe_serie =
                decode(Cursor::new(&vacio[..]), &mut salida_serie).expect("decode vacio");
            assert_eq!(informe_serie.lines, 0);
            for hilos in [1usize, 4] {
                let mut salida = Vec::new();
                let informe =
                    decode_paralelo(&vacio, hilos, 0, &mut salida).expect("decode_paralelo vacio");
                assert!(salida.is_empty());
                assert_eq!(informe, informe_serie);
            }
            // Invalidos: menos que la cabecera, magic y version equivocados,
            // archivo cortado en la cabecera del bloque 0, cola con otro numero
            // de bloques y desplazamiento alterado del bloque 2. Error, sin panico.
            let (bueno, _) = quince_bloques(modelo);
            let mut casos: Vec<Vec<u8>> = vec![b"TGLL".to_vec(), bueno[..30].to_vec()];
            let mut m = bueno.clone();
            m[3] ^= 0xFF;
            casos.push(m);
            let mut m = bueno.clone();
            m[8] ^= 0xFF;
            casos.push(m);
            let mut m = bueno.clone();
            let i = pos_de_cola(&m) + 8;
            m[i] ^= 0x01;
            casos.push(m);
            let mut m = bueno.clone();
            let i = entrada_de_tabla(&m, 2);
            m[i] ^= 0x01;
            casos.push(m);
            for caso in &casos {
                for hilos in [1usize, 4] {
                    let mut salida = Vec::new();
                    assert!(
                        decode_paralelo(caso, hilos, 1 << 20, &mut salida).is_err(),
                        "el archivo invalido no se rechazo con {hilos} hilos"
                    );
                }
            }
            // El desplazamiento alterado del bloque 2 lo nombra.
            let mut m = bueno.clone();
            let i = entrada_de_tabla(&m, 2);
            m[i] ^= 0x01;
            let err = decode_paralelo(&m, 4, 1 << 20, &mut io::sink())
                .expect_err("el desplazamiento alterado debe fallar");
            assert!(
                err.to_string().contains("bloque 2"),
                "el error debe nombrar el bloque: {err}"
            );
        }
    }

    /// Como se escribia cada linea antes de hacerlo de una vez: primero la
    /// carga, y luego la carga entera escapada letra a letra.
    mod de_antes {
        use super::super::{CanalTabla, Datos, LineaTipada, cad_json};

        /// Inversa exacta de dec para reescribir el numero decimal.
        pub fn fmt_dec(v: i64, d: u8) -> String {
            let d = usize::from(d);
            let mut s = format!("{:0w$}", v.unsigned_abs(), w = d + 1);
            if d > 0 {
                s.insert(s.len() - d, '.');
            }
            if v < 0 {
                s.insert(0, '-');
            }
            s
        }

        pub fn reconstruir_linea(can: &CanalTabla, l: &LineaTipada) -> Vec<u8> {
            // carga util
            let mut p = String::with_capacity(160);
            p.push_str("{\"stream\":");
            cad_json(&can.nombre, &mut p);
            p.push_str(",\"data\":");
            match &l.datos {
                Datos::BookTicker {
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
                    p.push_str("{\"e\":\"bookTicker\",\"u\":");
                    p.push_str(&u.to_string());
                    p.push_str(",\"s\":");
                    cad_json(&can.simbolo, &mut p);
                    p.push_str(",\"ps\":");
                    cad_json(&can.simbolo, &mut p);
                    p.push_str(",\"b\":");
                    cad_json(&fmt_dec(*b, *db), &mut p);
                    p.push_str(",\"B\":");
                    cad_json(&fmt_dec(*bq, *dbq), &mut p);
                    p.push_str(",\"a\":");
                    cad_json(&fmt_dec(*a, *da), &mut p);
                    p.push_str(",\"A\":");
                    cad_json(&fmt_dec(*aq, *daq), &mut p);
                    p.push_str(",\"T\":");
                    p.push_str(&t.to_string());
                    p.push_str(",\"E\":");
                    p.push_str(&e.to_string());
                    p.push_str(",\"st\":1}");
                }
                Datos::Depth {
                    e,
                    t,
                    uu,
                    u,
                    pu,
                    niveles,
                } => {
                    p.push_str("{\"e\":\"depthUpdate\",\"E\":");
                    p.push_str(&e.to_string());
                    p.push_str(",\"T\":");
                    p.push_str(&t.to_string());
                    p.push_str(",\"s\":");
                    cad_json(&can.simbolo, &mut p);
                    p.push_str(",\"ps\":");
                    cad_json(&can.simbolo, &mut p);
                    p.push_str(",\"U\":");
                    p.push_str(&uu.to_string());
                    p.push_str(",\"u\":");
                    p.push_str(&u.to_string());
                    p.push_str(",\"pu\":");
                    p.push_str(&pu.to_string());
                    for (k, lv) in ["b", "a"].iter().zip(niveles.iter()) {
                        p.push_str(",\"");
                        p.push_str(k);
                        p.push_str("\":[");
                        for (i, nv) in lv.iter().enumerate() {
                            if i > 0 {
                                p.push(',');
                            }
                            p.push('[');
                            cad_json(&fmt_dec(nv.p, nv.dp), &mut p);
                            p.push(',');
                            cad_json(&fmt_dec(nv.q, nv.dq), &mut p);
                            p.push(']');
                        }
                        p.push(']');
                    }
                    p.push_str(",\"st\":1}");
                }
                Datos::Agg {
                    e,
                    a,
                    p: pp,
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
                    p.push_str("{\"e\":\"aggTrade\",\"E\":");
                    p.push_str(&e.to_string());
                    p.push_str(",\"a\":");
                    p.push_str(&a.to_string());
                    p.push_str(",\"s\":");
                    cad_json(&can.simbolo, &mut p);
                    p.push_str(",\"p\":");
                    cad_json(&fmt_dec(*pp, *dp), &mut p);
                    p.push_str(",\"q\":");
                    cad_json(&fmt_dec(*q, *dq), &mut p);
                    p.push_str(",\"nq\":");
                    cad_json(&fmt_dec(*nq, *dnq), &mut p);
                    p.push_str(",\"f\":");
                    p.push_str(&f.to_string());
                    p.push_str(",\"l\":");
                    p.push_str(&l.to_string());
                    p.push_str(",\"T\":");
                    p.push_str(&t.to_string());
                    p.push_str(",\"m\":");
                    p.push_str(if *m { "true" } else { "false" });
                    p.push_str(",\"st\":1}");
                }
                Datos::Mark { e, t, v, d } => {
                    p.push_str("{\"e\":\"markPriceUpdate\",\"E\":");
                    p.push_str(&e.to_string());
                    p.push_str(",\"s\":");
                    cad_json(&can.simbolo, &mut p);
                    for ((nm, x), dx) in ["p", "ap", "P", "i", "r"]
                        .iter()
                        .zip(v.iter())
                        .zip(d.iter())
                    {
                        p.push_str(",\"");
                        p.push_str(nm);
                        p.push_str("\":");
                        cad_json(&fmt_dec(*x, *dx), &mut p);
                    }
                    p.push_str(",\"T\":");
                    p.push_str(&t.to_string());
                    p.push_str(",\"st\":1}");
                }
            }
            p.push('}');
            // envoltorio alfabetico de 12 claves, como el laboratorio
            let mut s = String::with_capacity(p.len() + 192);
            s.push_str("{\"connection\":");
            s.push_str(&l.conn.to_string());
            s.push_str(",\"depth_generation\":");
            s.push_str(&match l.generacion {
                Some(g) => g.to_string(),
                None => "null".to_string(),
            });
            s.push_str(",\"ingest_seq\":");
            s.push_str(&l.ing.to_string());
            s.push_str(",\"kind\":\"frame\",\"payload\":");
            cad_json(&p, &mut s);
            s.push_str(",\"recv_mono_ns\":");
            s.push_str(&l.mono.to_string());
            s.push_str(",\"recv_utc_ms\":");
            s.push_str(&l.utc.to_string());
            s.push_str(",\"route\":");
            cad_json(&can.ruta, &mut s);
            s.push_str(",\"seq\":");
            s.push_str(&l.seq.to_string());
            s.push_str(",\"shard\":");
            s.push_str(&l.shard.to_string());
            s.push_str(",\"stream\":");
            cad_json(&can.nombre, &mut s);
            s.push_str(",\"symbol\":");
            cad_json(&can.simbolo, &mut s);
            s.push('}');
            s.into_bytes()
        }
    }

    /// Una linea cualquiera de cada tipo, con numeros de todos los tamanos.
    fn linea_al_azar(tipo: usize, azar: &mut impl FnMut() -> u64) -> LineaTipada {
        let mut n = || (azar() >> (azar() % 63 + 1)) as i64 * [1, -1][azar() as usize % 2];
        let mut nivel = |p| Nivel {
            p,
            q: n(),
            dp: (n() & 15) as u8,
            dq: (n() & 7) as u8,
        };
        let datos = match tipo {
            0 => {
                let (b, a) = (nivel(5), nivel(-70));
                Datos::BookTicker {
                    u: b.q,
                    b: a.q,
                    bq: n(),
                    a: n(),
                    aq: n(),
                    t: n(),
                    e: n(),
                    db: b.dp,
                    dbq: b.dq,
                    da: a.dp,
                    daq: a.dq,
                }
            }
            1 => Datos::Depth {
                niveles: [vec![], vec![nivel(-3), nivel(0), nivel(1 << 40)]],
                e: n(),
                t: n(),
                uu: n(),
                u: n(),
                pu: n(),
            },
            2 => {
                let x = nivel(8);
                Datos::Agg {
                    e: n(),
                    a: n(),
                    p: x.p,
                    q: x.q,
                    nq: n(),
                    f: n(),
                    l: n(),
                    t: n(),
                    m: n() > 0,
                    dp: x.dp,
                    dq: x.dq,
                    dnq: 0,
                }
            }
            _ => Datos::Mark {
                e: n(),
                t: n(),
                v: [n(), n(), 0, -1, i64::MIN],
                d: [0, 1, 2, 30, 255],
            },
        };
        LineaTipada {
            stream: String::new(),
            simbolo: String::new(),
            ruta: String::new(),
            conn: n(),
            generacion: Some(n()).filter(|g| *g >= 0),
            ing: n(),
            mono: n() / 1000 * 100,
            utc: n(),
            seq: n(),
            shard: n(),
            datos,
        }
    }

    const TIPOS: [&str; 4] = ["bookTicker", "depth", "aggTrade", "markPrice"];

    #[test]
    fn escribe_cada_linea_como_antes() {
        let mut x = 7u64;
        let mut azar = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x ^ (x >> 29)
        };
        for i in 0..4000 {
            let raro = ["btcusdt", "a\"b", "c\\d\n", "\u{1}ñ@é"][i / 4 % 4];
            let canal = CanalTabla::nuevo(
                format!("{raro}@{}", TIPOS[i % 4]),
                raro.to_uppercase(),
                raro.to_string(),
            );
            let l = linea_al_azar(i % 4, &mut azar);
            let antes = String::from_utf8(de_antes::reconstruir_linea(&canal, &l)).unwrap();
            let ahora = String::from_utf8(reconstruir_linea(&canal, &l)).unwrap();
            assert_eq!(ahora, antes);
        }
    }

    /// Lo que la plantilla da por bueno es lo mismo que entiende el JSON y
    /// se vuelve a escribir igual, tambien con una letra cambiada.
    #[test]
    fn la_plantilla_dice_lo_mismo_que_el_json() {
        let mut x = 11u64;
        let mut azar = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x ^ (x >> 29)
        };
        let (mut enteras, mut tocadas) = (0, 0);
        for i in 0..6000 {
            let tipo = i % 2;
            let simbolo = "BTCUSDT".to_string();
            let canal = CanalTabla::nuevo(
                format!("btcusdt@{}", TIPOS[tipo]),
                simbolo,
                "public".to_string(),
            );
            let mut texto = reconstruir_linea(&canal, &linea_al_azar(tipo, &mut azar));
            let mira = |texto: &[u8]| {
                let l = por_plantilla(texto)?;
                let del_json = tipar(texto).expect("el JSON tambien la entiende");
                for l in [l, del_json] {
                    let suyo =
                        CanalTabla::nuevo(l.stream.clone(), l.simbolo.clone(), l.ruta.clone());
                    assert_eq!(reconstruir_linea(&suyo, &l), texto);
                }
                Some(())
            };
            enteras += usize::from(mira(&texto).is_some());
            let donde = azar() as usize % texto.len();
            let letras = b"0123456789-.,:\"\\ab]";
            texto[donde] = letras[azar() as usize % letras.len()];
            tocadas += usize::from(mira(&texto).is_some());
        }
        assert!(enteras > 5000 && tocadas > 500, "{enteras} {tocadas}");
    }
}
