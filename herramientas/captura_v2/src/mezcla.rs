//! Motor del modelo 4 de las cintas: mezcla de contextos y codificador aritmético, todo con enteros,
//! así que da los mismos bits en cualquier máquina. Sin unsafe.
//!
//! Lo que lo hace corto: la misma función del modelo escribe y lee. Recibe un [`Cod`]; el que
//! escribe devuelve el bit que se le da y el que lee devuelve el que hay en el archivo. Un contexto
//! que usara algo aún no leído daría una vuelta distinta, y eso lo ven las pruebas.

use std::sync::OnceLock;

/// Escribe o lee decisiones. `p` es la probabilidad, de 65 536, de que el bit sea uno.
pub trait Cod {
    fn bit(&mut self, p: u32, y: bool) -> bool;

    /// Los `n` bits bajos de `v`, sin modelo.
    fn crudo(&mut self, v: u64, n: u32) -> u64 {
        let mut r = 0;
        for i in (0..n).rev() {
            r = r << 1 | u64::from(self.bit(1 << 15, v >> i & 1 == 1));
        }
        r
    }
}

/// Parte el intervalo [a, b] según `p`. Con a < b el corte cae siempre dentro.
#[inline(always)]
fn corte(a: u64, b: u64, p: u32) -> u64 {
    let r = b - a;
    a + (r >> 16) * u64::from(p) + (((r & 0xffff) * u64::from(p)) >> 16)
}

/// El que escribe.
pub struct Escribe {
    a: u64,
    b: u64,
    sale: Vec<u8>,
}

impl Escribe {
    pub fn nuevo() -> Self {
        Escribe {
            a: 0,
            b: u64::MAX,
            sale: Vec::new(),
        }
    }

    pub fn fin(mut self) -> Vec<u8> {
        self.sale.extend_from_slice(&self.b.to_be_bytes());
        self.sale
    }
}

impl Cod for Escribe {
    #[inline]
    fn bit(&mut self, p: u32, y: bool) -> bool {
        let m = corte(self.a, self.b, p);
        if y {
            self.b = m;
        } else {
            self.a = m + 1;
        }
        while (self.a ^ self.b) >> 32 == 0 {
            self.sale
                .extend_from_slice(&((self.b >> 32) as u32).to_be_bytes());
            self.a <<= 32;
            self.b = self.b << 32 | 0xffff_ffff;
        }
        y
    }
}

/// El que lee. Pasado el final lee ceros: quien llama mira [`Lee::se_paso`].
pub struct Lee<'a> {
    a: u64,
    b: u64,
    x: u64,
    datos: &'a [u8],
    pos: usize,
}

impl<'a> Lee<'a> {
    pub fn nuevo(datos: &'a [u8]) -> Self {
        let mut l = Lee {
            a: 0,
            b: u64::MAX,
            x: 0,
            datos,
            pos: 0,
        };
        l.x = l.cuatro() << 32;
        l.x |= l.cuatro();
        l
    }

    #[inline]
    fn cuatro(&mut self) -> u64 {
        let mut v = 0;
        for i in self.pos..self.pos + 4 {
            v = v << 8 | self.datos.get(i).copied().map_or(0, u64::from);
        }
        self.pos += 4;
        v
    }

    /// Ha leído más de lo que [`Escribe::fin`] dejó: el flujo está cortado.
    pub fn se_paso(&self) -> bool {
        self.pos > self.datos.len() + 4
    }
}

impl Cod for Lee<'_> {
    #[inline]
    fn bit(&mut self, p: u32, _: bool) -> bool {
        let m = corte(self.a, self.b, p);
        let y = self.x <= m;
        if y {
            self.b = m;
        } else {
            self.a = m + 1;
        }
        while (self.a ^ self.b) >> 32 == 0 {
            self.a <<= 32;
            self.b = self.b << 32 | 0xffff_ffff;
            self.x = self.x << 32 | self.cuatro();
        }
        y
    }
}

// ---------- Resúmenes de un número ----------

/// Longitud en bits de |v|.
#[inline(always)]
pub fn bl(v: i64) -> u64 {
    u64::from(64 - v.unsigned_abs().leading_zeros())
}

/// Signo, longitud y los dos bits que siguen al primero: un número en pocas clases.
#[inline]
pub fn clase(v: i64) -> u64 {
    let (a, b) = (v.unsigned_abs(), bl(v));
    let m = if b > 3 { a >> (b - 3) & 3 } else { a & 3 };
    u64::from(v < 0) * 1024 + b * 4 + m
}

/// Junta dos cosas en un contexto.
#[inline(always)]
pub fn junta(a: u64, b: u64) -> u64 {
    let x = (a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x ^ x >> 32
}

// ---------- Tablas ----------

struct Tablas {
    /// Logit de una probabilidad de 12 bits, en 1/256.
    logit: [i16; 4096],
    /// Al revés: de un logit (con 2048 sumado) a una probabilidad de 16 bits.
    prob: [u16; 4096],
    /// Cuánto se mueve una casilla según las veces que se ha visto.
    paso: [i32; 1024],
}

fn tablas() -> &'static Tablas {
    static T: OnceLock<Tablas> = OnceLock::new();
    T.get_or_init(|| {
        const UNO: u128 = 1 << 48;
        let mut t = Tablas {
            logit: [0; 4096],
            prob: [0; 4096],
            paso: [0; 1024],
        };
        // e^(1/256) por su serie, y sus potencias.
        let (mut e, mut termino) = (0, UNO);
        for k in 1..12 {
            e += termino;
            termino = termino / 256 / k;
        }
        let mut x = UNO;
        let mut potencias = vec![UNO];
        for _ in 0..2048 {
            x = (x * e) >> 48;
            potencias.push(x);
        }
        for (i, p) in t.prob.iter_mut().enumerate() {
            let q = potencias[i.abs_diff(2048)];
            let arriba = if i >= 2048 { q } else { UNO };
            *p = ((arriba << 16) / (q + UNO)).clamp(24, 65_512) as u16;
        }
        let mut j = 0;
        for (i, l) in t.logit.iter_mut().enumerate() {
            while j < 4095 && usize::from(t.prob[j]) < i * 16 + 8 {
                j += 1;
            }
            *l = (j as i16 - 2048).clamp(-2047, 2047);
        }
        for (n, d) in t.paso.iter_mut().enumerate() {
            *d = 65_536 / (n as i32 * 2 + 3) * 2;
        }
        t
    })
}

// ---------- Casillas ----------

/// Una casilla: probabilidad en los 22 bits altos y veces vista en los 10 bajos. Ésta no sabe nada.
const NUEVA: u32 = 1 << 31;
/// 8·√n: una casilla vista más veces pesa más.
const RAIZ: [i32; 32] = [
    0, 8, 11, 14, 16, 18, 20, 21, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 38,
    39, 40, 41, 42, 42, 43, 44, 45,
];

#[inline(always)]
fn mueve(s: &mut u32, y: bool, tope: u32, t: &Tablas) {
    let (n, p) = (*s & 1023, (*s >> 10) as i32);
    let meta = if y { (1 << 22) - 1 } else { 0 };
    let d = (i64::from(meta - p) * i64::from(t.paso[n as usize])) >> 16;
    *s = ((p + d as i32) as u32) << 10 | if n < tope { n + 1 } else { n };
}

/// Lo que una casilla aporta a la mezcla: su logit y su distancia al medio, pesada por su cuenta.
#[inline(always)]
fn aporta(x: &mut [i32], j: usize, s: u32, t: &Tablas) {
    let p = (s >> 20) as usize;
    x[2 * j] = i32::from(t.logit[p]);
    x[2 * j + 1] = ((p as i32 - 2048) * RAIZ[(s & 1023).min(31) as usize]) >> 7;
}

/// 64 bytes, lo que el procesador trae de una vez: una huella y los 15 nodos de cuatro bits seguidos.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Linea([u32; 16]);

/// Casillas de contextos de cualquier tamaño, por su resumen. Con la tabla llena se pierde lo menos
/// visto de cada pareja.
struct Memoria {
    v: Vec<Linea>,
}

impl Memoria {
    fn nueva(bits: u32) -> Self {
        Memoria {
            v: vec![Linea([0; 16]); 1 << bits],
        }
    }

    /// La línea de ese contexto, y si acaba de nacer.
    #[inline]
    fn linea(&mut self, h: u64) -> (usize, bool) {
        let huella = (h >> 32) as u32 | 1;
        let i = h as usize & (self.v.len() - 1);
        let j = i ^ 1;
        if self.v[i].0[0] == huella {
            return (i, false);
        }
        if self.v[j].0[0] == huella {
            return (j, false);
        }
        let menos = self.v[i].0[1] & 1023 <= self.v[j].0[1] & 1023;
        let k = if menos { i } else { j };
        self.v[k].0 = [NUEVA; 16];
        self.v[k].0[0] = huella;
        (k, true)
    }
}

// ---------- Mezcla ----------

/// Juegos de pesos (1,0 = 65 536): suma ponderada de logits que aprende de cada fallo.
struct Pesos<const N: usize> {
    w: Vec<[i32; N]>,
    paso: i32,
}

impl<const N: usize> Pesos<N> {
    fn nuevos(juegos: usize, inicial: i32, paso: i32) -> Self {
        let mut w = [inicial; N];
        w[N - 1] = 0;
        Pesos {
            w: vec![w; juegos],
            paso,
        }
    }

    #[inline(always)]
    fn suma(&self, x: &[i32; N], juego: usize) -> i32 {
        let w = &self.w[juego];
        let mut d = 0i64;
        for i in 0..N {
            d += i64::from(w[i]) * i64::from(x[i]);
        }
        ((d >> 16) as i32).clamp(-2047, 2047)
    }

    #[inline(always)]
    fn aprende(&mut self, x: &[i32; N], juego: usize, fallo: i32) {
        let e = i64::from(fallo * self.paso);
        let w = &mut self.w[juego];
        for i in 0..N {
            w[i] += ((i64::from(x[i]) * e + (1 << 17)) >> 18) as i32;
        }
    }
}

/// Dos juegos de pesos, cada uno elegido por lo suyo, y la media de los dos.
struct Mezcla<const N: usize> {
    t: &'static Tablas,
    uno: Pesos<N>,
    otro: Pesos<N>,
}

impl<const N: usize> Mezcla<N> {
    fn nueva(juegos: (usize, usize), inicial: i32, paso: i32) -> Self {
        Mezcla {
            t: tablas(),
            uno: Pesos::nuevos(juegos.0, inicial, paso),
            otro: Pesos::nuevos(juegos.1, inicial, paso),
        }
    }

    #[inline(always)]
    fn decide<C: Cod>(&mut self, c: &mut C, x: &[i32; N], (a, b): (usize, usize), y: bool) -> bool {
        let (sa, sb) = (self.uno.suma(x, a), self.otro.suma(x, b));
        let t = self.t;
        let de = |s: i32| i32::from(t.prob[(s + 2048) as usize]);
        let y = c.bit(de((sa + sb) / 2) as u32, y);
        let meta = i32::from(y) << 16;
        self.uno.aprende(x, a, (meta - de(sa)) >> 4);
        self.otro.aprende(x, b, (meta - de(sb)) >> 4);
        y
    }
}

const PASO_NUM: i32 = 60;
const PASO_SI: i32 = 160;

// ---------- Decisiones de sí o no ----------

/// Sí o no con H contextos (N = 2H + 1). Cada contexto tiene su propia columna de casillas.
pub struct Si<const H: usize, const N: usize> {
    v: Vec<[u32; H]>,
    mezcla: Mezcla<N>,
    tope: u32,
}

/// Clases del segundo juego de pesos: caben los símbolos, que es lo que suele elegirlo.
pub const CLASES: usize = 64;

impl<const H: usize, const N: usize> Si<H, N> {
    /// `clases`: cuántos valores puede tener la primera clase de `cod`.
    pub fn nuevo(bits: u32, clases: usize, tope: u32) -> Self {
        let w = 60_000 / H as i32;
        Si {
            v: vec![[NUEVA; H]; 1 << bits],
            mezcla: Mezcla::nueva((clases, CLASES), w, PASO_SI),
            tope,
        }
    }

    #[inline]
    pub fn cod<C: Cod>(
        &mut self,
        c: &mut C,
        y: bool,
        contextos: &[u64; H],
        clases: (usize, usize),
    ) -> bool {
        let (t, m) = (self.mezcla.t, self.v.len() - 1);
        let mut x = [0; N];
        for (j, &h) in contextos.iter().enumerate() {
            aporta(&mut x, j, self.v[h as usize & m][j], t);
        }
        x[N - 1] = 256;
        let y = self.mezcla.decide(c, &x, (clases.0, clases.1 % CLASES), y);
        for (j, &h) in contextos.iter().enumerate() {
            mueve(&mut self.v[h as usize & m][j], y, self.tope, t);
        }
        y
    }
}

// ---------- Números ----------

/// Valores vistos hace poco que podrían repetirse, con su peso. Votan mientras cuadran con lo ya
/// escrito del número.
pub struct Votos {
    v: Vec<Voto>,
}

#[derive(Clone, Copy)]
struct Voto {
    v: u64,
    largo: usize,
    peso: i32,
}

impl Votos {
    pub fn nuevos() -> Self {
        Votos { v: Vec::new() }
    }

    pub fn vacia(&mut self) -> &mut Self {
        self.v.clear();
        self
    }

    #[inline]
    pub fn pon(&mut self, v: u64, peso: i32) {
        self.v.push(Voto {
            v,
            largo: (64 - v.leading_zeros()) as usize,
            peso,
        });
    }

    /// Lo que dicen los que cuadran con `si`: cero si nadie opina.
    #[inline(always)]
    fn dicen(&self, t: &Tablas, dice: impl Fn(&Voto) -> Option<bool>) -> i32 {
        let (mut no, mut si) = (0, 0);
        for z in &self.v {
            match dice(z) {
                Some(true) => si += z.peso,
                Some(false) => no += z.peso,
                None => {}
            }
        }
        reparto(no, si, t)
    }
}

#[inline(always)]
fn reparto(no: i32, si: i32, t: &Tablas) -> i32 {
    if no + si == 0 {
        return 0;
    }
    let (no, si) = (i64::from(no), i64::from(si));
    i32::from(t.logit[((si + 1300) * 4095 / (no + si + 2600)) as usize])
}

/// Números de 64 bits con H contextos (N = 2H + 2). Va primero la longitud entre dos, en cuatro
/// bits; luego si es impar y los tres bits que siguen al primero; luego de cuatro en cuatro.
pub struct Numero<const H: usize, const N: usize> {
    memoria: Memoria,
    mezcla: Mezcla<N>,
    /// Bits detrás del primero que se modelan; los demás van crudos.
    hondo: usize,
    tope: u32,
}

/// Desde esta longitud entre dos el número va crudo.
const ENORME: usize = 15;

impl<const H: usize, const N: usize> Numero<H, N> {
    pub fn nuevo(bits: u32, clases: usize, hondo: usize, tope: u32) -> Self {
        let w = 55_000 / H as i32;
        Numero {
            memoria: Memoria::nueva(bits),
            mezcla: Mezcla::nueva((1024, clases * 32), w, PASO_NUM),
            hondo,
            tope,
        }
    }

    #[inline(always)]
    fn paso<C: Cod>(
        &mut self,
        c: &mut C,
        lineas: &[usize; H],
        nodo: usize,
        voto: i32,
        juegos: (usize, usize),
        y: bool,
    ) -> bool {
        let mut x = [0; N];
        for (j, &l) in lineas.iter().enumerate() {
            aporta(&mut x, j, self.memoria.v[l].0[nodo], self.mezcla.t);
        }
        x[N - 2] = voto;
        x[N - 1] = 256;
        let y = self.mezcla.decide(c, &x, juegos, y);
        self.apunta(lineas, nodo, y);
        y
    }

    #[inline(always)]
    fn apunta(&mut self, lineas: &[usize; H], nodo: usize, y: bool) {
        for &l in lineas {
            mueve(&mut self.memoria.v[l].0[nodo], y, self.tope, self.mezcla.t);
        }
    }

    /// Las líneas de los H contextos en ese punto del número, y si ninguna existía.
    #[inline(always)]
    fn busca(&mut self, contextos: &[u64; H], punto: u64) -> ([usize; H], bool) {
        let (mut l, mut nuevas) = ([0; H], true);
        for (l, &h) in l.iter_mut().zip(contextos) {
            let (i, nueva) = self.memoria.linea(junta(h, punto));
            *l = i;
            nuevas &= nueva;
        }
        (l, nuevas)
    }

    /// `clase` elige pesos; `votos` se gasta.
    pub fn cod<C: Cod>(
        &mut self,
        c: &mut C,
        v: u64,
        contextos: &[u64; H],
        clase: usize,
        votos: &mut Votos,
    ) -> u64 {
        let t = self.mezcla.t;
        let largo = (64 - v.leading_zeros()) as usize;
        let hay = usize::from(!votos.v.is_empty());

        let (lineas, _) = self.busca(contextos, 0);
        let mut pesos = [0; 16];
        for z in &votos.v {
            pesos[(z.largo / 2).min(ENORME)] += z.peso;
        }
        let meta = (largo / 2).min(ENORME);
        let (mut nodo, mut mitad, mut ancho) = (1, 0, 16);
        for z in 0..4 {
            ancho /= 2;
            let voto = if hay == 1 {
                let no = pesos[mitad..mitad + ancho].iter().sum();
                let si = pesos[mitad + ancho..mitad + 2 * ancho].iter().sum();
                reparto(no, si, t)
            } else {
                0
            };
            let juegos = (nodo + 512 * hay, clase * 32 + z + 16 * hay);
            let y = self.paso(c, &lineas, nodo, voto, juegos, meta >> (3 - z) & 1 == 1);
            if y {
                mitad += ancho;
            }
            nodo = nodo * 2 + usize::from(y);
        }
        if mitad == ENORME {
            let n = c.crudo(largo as u64, 7).clamp(1, 64) as u32 - 1;
            return 1 << n | c.crudo(v & ((1 << n) - 1), n);
        }

        let (mut lineas, _) = self.busca(contextos, 100 + mitad as u64);
        let voto = votos.dicen(t, |z| (z.largo / 2 == mitad).then_some(z.largo & 1 == 1));
        let juegos = (16 + mitad + 512 * hay, clase * 32 + 4 + 16 * hay);
        let impar = self.paso(c, &lineas, 1, voto, juegos, largo & 1 == 1);
        let largo = mitad * 2 + usize::from(impar);
        if largo < 2 {
            return largo as u64;
        }
        votos.v.retain(|z| z.largo == largo);

        let mut nodo = 2 + usize::from(impar);
        let (mut caben, mut quedan, mut hechos, mut hasta) = (3, largo - 1, 0, 1);
        while quedan > 0 {
            if caben == 0 {
                let resto = v & ((1 << quedan) - 1);
                if hechos >= self.hondo {
                    return hasta << quedan | c.crudo(resto, quedan as u32);
                }
                let punto = |hasta: u64| (largo as u64) << 48 ^ 1 << 47 ^ hasta;
                let nuevas;
                (lineas, nuevas) = self.busca(contextos, punto(hasta));
                if nuevas && votos.v.is_empty() {
                    // Nadie ha visto nada parecido: es ruido, pero se apunta por si vuelve.
                    let v = hasta << quedan | c.crudo(resto, quedan as u32);
                    loop {
                        let mut nodo = 1;
                        for _ in 0..quedan.min(4) {
                            quedan -= 1;
                            let y = v >> quedan & 1 == 1;
                            self.apunta(&lineas, nodo, y);
                            nodo = nodo * 2 + usize::from(y);
                        }
                        if quedan == 0 {
                            return v;
                        }
                        (lineas, _) = self.busca(contextos, punto(v >> quedan));
                    }
                }
                (nodo, caben) = (1, 4);
            }
            quedan -= 1;
            let hay = usize::from(!votos.v.is_empty());
            let voto = votos.dicen(t, |z| Some(z.v >> quedan & 1 == 1));
            let juegos = (
                64 + hechos.min(11) * 32 + largo + 512 * hay,
                clase * 32 + 5 + hechos.min(10) + 16 * hay,
            );
            let y = self.paso(c, &lineas, nodo, voto, juegos, v >> quedan & 1 == 1);
            votos.v.retain(|z| (z.v >> quedan & 1 == 1) == y);
            nodo = nodo * 2 + usize::from(y);
            hasta = hasta << 1 | u64::from(y);
            caben -= 1;
            hechos += 1;
        }
        hasta
    }
}

/// Números con signo: primero si es negativo y después el tamaño, sabiéndolo.
pub struct Entero<const H: usize, const N: usize> {
    signo: Si<H, N>,
    tamaño: Numero<H, N>,
    votos: Votos,
}

impl<const H: usize, const N: usize> Entero<H, N> {
    pub fn nuevo(bits: u32, clases: usize, hondo: usize) -> Self {
        Entero {
            signo: Si::nuevo(bits.min(16), clases, 250),
            tamaño: Numero::nuevo(bits, clases, hondo, 1000),
            votos: Votos::nuevos(),
        }
    }

    #[inline]
    pub fn cod<C: Cod>(&mut self, c: &mut C, v: i64, contextos: &[u64; H], clase: usize) -> i64 {
        let h = contextos.map(|x| junta(x, 77));
        let menos = self.signo.cod(c, v < 0, &h, (clase, 0));
        let h = contextos.map(|x| junta(x, 5 + u64::from(menos)));
        // -1 es el cero de los negativos.
        let v = if menos { !v } else { v } as u64;
        let r = self.tamaño.cod(c, v, &h, clase, self.votos.vacia()) as i64;
        if menos { !r } else { r }
    }
}

// ---------- Un canal entre 256 ----------

/// Ocho bits con H contextos (N = 2H + 1).
pub struct Byte<const H: usize, const N: usize> {
    memoria: Memoria,
    mezcla: Mezcla<N>,
}

impl<const H: usize, const N: usize> Byte<H, N> {
    pub fn nuevo(bits: u32) -> Self {
        let w = 60_000 / H as i32;
        Byte {
            memoria: Memoria::nueva(bits),
            mezcla: Mezcla::nueva((256, 32), w, PASO_NUM),
        }
    }

    pub fn cod<C: Cod>(&mut self, c: &mut C, v: u8, contextos: &[u64; H]) -> u8 {
        let t = self.mezcla.t;
        let mut r = 1usize;
        let mut lineas = [0; H];
        for z in 0..8 {
            if z % 4 == 0 {
                for (l, &h) in lineas.iter_mut().zip(contextos) {
                    *l = self.memoria.linea(junta(h, r as u64)).0;
                }
            }
            // El nodo dentro de sus cuatro bits.
            let k = z % 4;
            let nodo = 1 << k | r & ((1 << k) - 1);
            let mut x = [0; N];
            for (j, &l) in lineas.iter().enumerate() {
                aporta(&mut x, j, self.memoria.v[l].0[nodo], t);
            }
            x[N - 1] = 256;
            let juegos = (r, nodo + z / 4 * 16);
            let y = self.mezcla.decide(c, &x, juegos, v >> (7 - z) & 1 == 1);
            for &l in &lineas {
                mueve(&mut self.memoria.v[l].0[nodo], y, 1000, t);
            }
            r = r * 2 + usize::from(y);
        }
        r as u8
    }
}
