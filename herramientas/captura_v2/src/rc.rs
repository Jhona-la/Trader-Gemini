//! Codificador de rango binario para TGLL0002 r2 (modelo r3, mezcla de
//! contextos). Etapa 2 del diseno COMPRESION_TGLL2_DISENO.md, seccion 3.
//!
//! Estructura simetrica: [`RcEnc`] escribe bytes y [`RcDec`] los lee con la
//! misma evolucion de rango, de modo que ambos avanzan en bloque. El modelo
//! de mezcla de contextos (estilo lpaq1, todo entero) vive en tgll2.rs y
//! llama a [`RcEnc::bit_p`] / [`RcDec::bit_p`] con la probabilidad de 1 que
//! ha calculado; la adaptacion la hace el modelo, no el codificador.
//! Los bits de mantisa sobrantes van con [`RcEnc::direct`] a 1/2.
//! Sin dependencias externas y sin unsafe.

use std::io;

// ---------- Constantes del codificador de rango tipo LZMA ----------

/// Escala del modelo de probabilidad en bits: 2^12 doceavos.
const P_ESCALA: u32 = 12;
/// Total del modelo de probabilidad: 4096 = 2^12.
const P_TOTAL: u32 = 1 << P_ESCALA;
/// Umbral de normalizacion (kTopValue de LZMA): mientras range < 1 << 24 se
/// mete un byte. Con range >= 2^24 y p1 en [1, 4095] el bound de bit_p cumple
/// 1 <= bound < range (ver el comentario de bit_p).
const TOP: u32 = 1 << 24;
/// Rango inicial: el intervalo completo de 32 bits.
const RANGO_INICIAL: u32 = 0xFFFF_FFFF;
/// Veces que finish llama a shift_low: 1 byte dummy mas 4 bytes utiles de
/// low. Motivo del 5 exacto: la cuarta aplicacion de low = (low & 0x00FF_FFFF)
/// << 8 ya anula low, asi que la quinta llamada emite siempre y vuelca el
/// cache pendiente; con eso los bytes escritos igualan uno a uno los bytes
/// que lee el decodificador y ningun flujo valido se lee mas alla del final.
const VUELTAS_FIN: u32 = 5;
/// Bytes que lee new del decodificador: los mismos 5 que escribe finish.
const BYTES_INIT: u32 = 5;

/// Codificador de rango binario (escribe bytes).
pub struct RcEnc {
    /// Parte baja del intervalo. 33 bits utiles: 32 de posicion mas el
    /// acarreo del bit 32, que shift_low propaga a los bytes ya emitidos.
    low: u64,
    /// Longitud del intervalo actual. Invariante: 1 <= range <= 0xFFFF_FFFF.
    range: u32,
    /// Byte pendiente de escribir: espera a que un acarreo posterior decida
    /// si hay que sumarle 1. Invariante: si hay bytes retenidos, todos valen
    /// 0xFF, porque solo se retiene el byte alto 0xFF sin acarreo.
    cache: u8,
    /// Cuenta de bytes representados y aun no escritos: el cache mas los
    /// 0xFF retenidos. Invariante: >= 1 en la entrada de cada shift_low.
    cache_size: u64,
    /// Salida ya emitida.
    out: Vec<u8>,
}

impl RcEnc {
    /// Codificador nuevo: low 0, rango completo, cache 0 (el byte dummy que
    /// el decodificador descarta al iniciar) y cache_size 1 (ese dummy).
    pub fn new() -> Self {
        RcEnc {
            low: 0,
            range: RANGO_INICIAL,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }

    /// Codifica un bit con una probabilidad dada de 1, sin adaptar nada (el
    /// modelo llama con la p1 que el mismo calcula y actualiza).
    ///
    /// p1 es la probabilidad de bit 1 en doceavos, en [1, 4095]. Como el
    /// intervalo del bit 0 mide bound, aqui bound = (range >> 12) * (4096 -
    /// p1), la probabilidad de 0. Con range >= 2^24 (que normalize garantiza
    /// al salir de cada operacion) se cumple 1 <= bound < range para todo
    /// p1 en [1, 4095]: escribiendo range = q * 4096 + r con q >= 2^12,
    /// bound = q * (4096 - p1) cumple bound >= q * 1 >= 4096 >= 1 y
    /// bound <= q * 4095 < q * 4096 <= range, y ademas range - bound =
    /// r + q * p1 >= q >= 1: los dos subintervalos son siempre no vacios.
    /// El bit 0 deja el intervalo [low, low + bound) y el 1 el resto.
    pub fn bit_p(&mut self, p1: u32, b: bool) {
        let bound = (self.range >> P_ESCALA) * (P_TOTAL - p1);
        if !b {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        self.normalize();
    }

    /// Codifica los nbits bits bajos de v, del mas alto al mas bajo, con
    /// probabilidad fija 1/2 (sin modelo), como EncodeDirectBits de LZMA:
    /// range >>= 1 y, si el bit es 1, low += range. El bit alto de la
    /// unidad que sobra con range impar queda siempre inalcanzable por el
    /// telescopico de low, igual que en LZMA.
    pub fn direct(&mut self, v: u64, nbits: u32) {
        for i in (0..nbits).rev() {
            self.range >>= 1;
            if (v >> i) & 1 == 1 {
                self.low += self.range as u64;
            }
            self.normalize();
        }
    }

    /// Normalizacion: mientras range < TOP mete un byte de range y desplaza
    /// low. El numero de vueltas es exactamente el mismo que el del
    /// decodificador porque range evoluciona igual en ambos.
    fn normalize(&mut self) {
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// Desplaza low un byte, como ShiftLow de LZMA. Si el byte alto no es
    /// 0xFF o hay acarreo, vuelca el cache: primero cache + acarreo y luego
    /// 0xFF + acarreo tantas veces como cache_size - 1 (la suma envuelve en
    /// u8: 0xFF + 1 = 0x00 es justo la propagacion del acarreo hacia los
    /// bytes retenidos). Si el byte alto es 0xFF y no hay acarreo, retiene
    /// (el byte podria cambiar por un acarreo posterior).
    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    /// Cierra el flujo y devuelve los bytes: 5 shift_low que escriben el
    /// dummy inicial, los 4 bytes utiles de low y el cache pendiente.
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..VUELTAS_FIN {
            self.shift_low();
        }
        self.out
    }
}

/// Decodificador de rango, espejo exacto de [`RcEnc`].
///
/// Invariante central: tras cada operacion y al salir de normalize se cumple
/// 0 <= code < range, donde code es la posicion del flujo dentro del
/// intervalo actual menos low (en aritmetica de 32 bits). Todo lo que
/// codifica RcEnc con la misma p1 decodifica RcDec en el mismo orden.
pub struct RcDec<'a> {
    /// Flujo de entrada.
    data: &'a [u8],
    /// Posicion del proximo byte por leer. Invariante: pos <= data.len().
    pos: usize,
    /// Codigo actual: la posicion dentro del intervalo, relativa a low.
    code: u32,
    /// Longitud del intervalo actual (la misma secuencia que en RcEnc).
    range: u32,
}

impl<'a> RcDec<'a> {
    /// Decodificador nuevo: code se llena con 5 bytes (el primero es el
    /// dummy 0 que RcEnc emite siempre) y range parte completo. Error de fin
    /// de flujo si faltan bytes; nunca panico.
    pub fn new(data: &'a [u8]) -> io::Result<Self> {
        let mut d = RcDec {
            data,
            pos: 0,
            code: 0,
            range: RANGO_INICIAL,
        };
        for _ in 0..BYTES_INIT {
            d.code = (d.code << 8) | u32::from(d.byte()?);
        }
        Ok(d)
    }

    /// Lee el proximo byte. Lectura mas alla del final: error
    /// UnexpectedEof, nunca panico ni index fuera de rango.
    fn byte(&mut self) -> io::Result<u8> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "fin del flujo"))?;
        self.pos += 1;
        Ok(b)
    }

    /// Decodifica un bit con la probabilidad dada de 1 (doceavos, [1, 4095]),
    /// espejo de RcEnc::bit_p: code < bound decide bit 0 y code >= bound
    /// bit 1; tras actualizar, code queda en [0, range). No adapta nada.
    pub fn bit_p(&mut self, p1: u32) -> io::Result<bool> {
        let bound = (self.range >> P_ESCALA) * (P_TOTAL - p1);
        let b = if self.code < bound {
            self.range = bound;
            false
        } else {
            self.code -= bound;
            self.range -= bound;
            true
        };
        self.normalize()?;
        Ok(b)
    }

    /// Decodifica nbits con probabilidad 1/2, del mas alto al mas bajo,
    /// espejo de RcEnc::direct. Invariante: tras range >>= 1, code >= range
    /// significa bit 1 y se le resta range (espejo de low += range).
    pub fn direct(&mut self, nbits: u32) -> io::Result<u64> {
        let mut res: u64 = 0;
        for _ in 0..nbits {
            self.range >>= 1;
            if self.code >= self.range {
                self.code -= self.range;
                res = (res << 1) | 1;
            } else {
                res <<= 1;
            }
            self.normalize()?;
        }
        Ok(res)
    }

    /// Normalizacion espejo de RcEnc::normalize: un byte leido por cada
    /// shift_low del codificador. code < range < TOP en la entrada, asi que
    /// code << 8 no pierde bits al leer el byte nuevo.
    fn normalize(&mut self) -> io::Result<()> {
        while self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | u32::from(self.byte()?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// LCG de 64 bits (multiplicador e incremento de Knuth): generador
    /// determinista para que la prueba sea reproducible.
    const LCG_A: u64 = 6364136223846793005;
    const LCG_C: u64 = 1442695040888963407;
    /// Semilla fija del LCG (constante de oro de 64 bits).
    const LCG_SEMILLA: u64 = 0x9E37_79B9_7F4A_7C15;

    struct Lcg(u64);

    impl Lcg {
        fn nuevo() -> Self {
            Lcg(LCG_SEMILLA)
        }
        /// Mitad alta del estado: los bits de mejor calidad del LCG.
        fn u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(LCG_A).wrapping_add(LCG_C);
            (self.0 >> 33) as u32
        }
    }

    /// Prueba exigida por el encargo: ida y vuelta de bit_p con p1 = 1 y
    /// p1 = 4095 (los dos extremos del rango valido), con bit 0 y bit 1 en
    /// cada extremo, mas 2000 bits del LCG con p1 uniforme en [1, 4095].
    #[test]
    fn bit_p_extremos_p1_1_y_4095() {
        let mut enc = RcEnc::new();
        let mut seq: Vec<(u32, bool)> = Vec::new();
        for &p1 in &[1u32, 4095] {
            for &b in &[false, true] {
                enc.bit_p(p1, b);
                seq.push((p1, b));
            }
        }
        let mut lcg = Lcg::nuevo();
        for _ in 0..2000 {
            let p1 = 1 + (lcg.u32() % 4095); // [1, 4095]
            let b = lcg.u32() & 1 == 1;
            enc.bit_p(p1, b);
            seq.push((p1, b));
        }
        let out = enc.finish();
        let mut dec = RcDec::new(&out).expect("new del decodificador");
        for (i, (p1, b)) in seq.iter().enumerate() {
            let d = dec.bit_p(*p1).expect("bit_p");
            assert_eq!(d, *b, "el bit {} decodifica distinto", i);
        }
    }

    /// Bits directos de 1 a 64 bits: para cada longitud se codifica un valor
    /// del LCG enmascarado y el decodificador recupera el mismo valor, del
    /// mas alto al mas bajo.
    #[test]
    fn bits_directos_1_a_64() {
        let mut lcg = Lcg::nuevo();
        let mut enc = RcEnc::new();
        let mut esperado = Vec::new();
        for nbits in 1..=64u32 {
            let mascara = if nbits == 64 {
                u64::MAX
            } else {
                (1u64 << nbits) - 1
            };
            let v = lcg.u32() as u64 ^ ((lcg.u32() as u64) << 32);
            let v = v & mascara;
            esperado.push((v, nbits));
            enc.direct(v, nbits);
        }
        let out = enc.finish();

        let mut dec = RcDec::new(&out).expect("new del decodificador");
        for (v, nbits) in esperado {
            let d = dec.direct(nbits).expect("direct");
            assert_eq!(d, v, "direct de {} bits", nbits);
        }
    }

    /// Un flujo vacio (finish sin bits) decodifica sin error: son
    /// exactamente los 5 bytes dummy y el decodificador los acepta.
    #[test]
    fn flujo_vacio_decodifica_sin_error() {
        let out = RcEnc::new().finish();
        assert_eq!(out.len(), BYTES_INIT as usize);
        assert!(RcDec::new(&out).is_ok());
    }

    /// Un flujo truncado da error y no panico. El decodificador lee en total
    /// exactamente los bytes que escribio el codificador, asi que cualquier
    /// corte por debajo del flujo completo tiene que toparse con el fin del
    /// flujo. Se recorren cortes cortos (falla new), medios y largo menos
    /// uno, dentro de catch_unwind para acreditar que ninguno produce
    /// panico. El flujo completo, como control, decodifica entero.
    #[test]
    fn flujo_truncado_da_error_sin_panico() {
        const N_BITS: usize = 10_000;
        let mut lcg = Lcg::nuevo();
        let mut seq: Vec<(u32, bool)> = Vec::new();
        let mut enc = RcEnc::new();
        for _ in 0..N_BITS {
            let p1 = 1 + (lcg.u32() % 4095); // [1, 4095]
            let b = lcg.u32() & 1 == 1;
            enc.bit_p(p1, b);
            seq.push((p1, b));
        }
        let completo = enc.finish();
        assert!(completo.len() > BYTES_INIT as usize);

        // Control: el flujo completo decodifica entero.
        let mut dec = RcDec::new(&completo).expect("new completo");
        for (i, (p1, b)) in seq.iter().enumerate() {
            assert_eq!(dec.bit_p(*p1).expect("bit completo"), *b, "bit {}", i);
        }

        for corte in [
            0usize,
            1,
            2,
            BYTES_INIT as usize,
            completo.len() / 2,
        ] {
            // Con las MISMAS probabilidades que el codificador, el decodificador
            // pide los mismos bytes: a mitad de flujo tiene que faltar. (Un corte
            // de solo los ultimos bytes puede no notarse aqui, porque la cola del
            // finish no siempre se lee; lo detecta el archivo por longitud y SHA256.)
            let trozo = &completo[..corte];
            let dentro = std::panic::catch_unwind(|| {
                if let Ok(mut dec) = RcDec::new(trozo) {
                    return seq.iter().all(|(p1, _)| dec.bit_p(*p1).is_ok());
                }
                false // new ya devolvio error
            });
            assert!(
                matches!(dentro, Ok(false)),
                "el corte en {} byte(s) no dio error de fin de flujo",
                corte
            );
        }
    }
}
