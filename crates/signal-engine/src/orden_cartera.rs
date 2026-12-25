//! Cómo se cumple una orden de la cartera: una hora para comprar o vender al mejor precio propio, puesta sólo
//! mientras el oscilador acompaña. Reglas y pruebas: PREREGISTRO_MINUTO.md (24 dic 2026) y
//! PREREGISTRO_ESPERA_EN_LA_MARCA.md (25 dic 2026).
//!
//! Lógica pura: dice qué hacer y no manda nada. En las marcas de cuatro horas, que es cuando decide la cartera, cuesta
//! 2,4 puntos básicos por lado (velas de un minuto, 38 monedas, enero a noviembre de 2026); con media hora, 2,7; pegada
//! sin mirar el oscilador, 3,5. Una de cada cien no se cumple a tiempo y acaba cruzando caro: el ahorro es de media, no
//! de cada orden. A cualquier otra hora el oscilador no ahorra nada.

use crate::quantum_oscillator::QuantumOscillatorEngine;

/// Tiempo para cumplir la orden esperando. Después se cruza lo que falte.
pub const VENTANA_MS: u64 = 3_600_000;
/// Nota en contra que todavía se admite al empezar. Baja en línea recta hasta 0.
pub const LISTON: f64 = 0.1;
/// Una cotización más vieja que esto no sirve para decidir.
pub const COTIZACION_VIEJA_MS: u64 = 5_000;
const MINUTO_MS: u64 = 60_000;
/// Minutos de la media, y cuántos hacen falta cerrados para fiarse de ella.
const MEDIA: u32 = 21;

/// Distancia del precio a su media de 21 minutos, en unidades del recorrido de un minuto. Se alimenta
/// con el precio medio, una vez por segundo.
#[derive(Clone, Debug, Default)]
pub struct Distancia {
    minuto: u64,
    alto: f64,
    bajo: f64,
    cierre: f64,
    media: f64,
    rango: f64,
    cerrados: u32,
}

impl Distancia {
    pub fn observa(&mut self, ahora_ms: u64, medio: f64) {
        if !(medio.is_finite() && medio > 0.0) {
            return;
        }
        let minuto = ahora_ms / MINUTO_MS;
        if self.cierre == 0.0 || minuto > self.minuto {
            if self.cierre > 0.0 {
                self.cierra();
            }
            (self.minuto, self.alto, self.bajo) = (minuto, medio, medio);
        }
        self.alto = self.alto.max(medio);
        self.bajo = self.bajo.min(medio);
        self.cierre = medio;
    }

    fn cierra(&mut self) {
        let rango = (self.alto - self.bajo).max(self.cierre * 1e-3) / self.cierre;
        if self.cerrados == 0 {
            (self.media, self.rango) = (self.cierre, rango);
        } else {
            self.media += 2.0 / f64::from(MEDIA + 1) * (self.cierre - self.media);
            self.rango = 0.85 * self.rango + 0.15 * rango;
        }
        self.cerrados = self.cerrados.saturating_add(1);
    }

    /// Nota del oscilador, entre −1 y 1: positiva si el precio está por debajo de su media. `NaN` hasta
    /// tener 21 minutos cerrados.
    pub fn nota(&self, medio: f64) -> f64 {
        if self.cerrados < MEDIA || !(medio.is_finite() && medio > 0.0) {
            return f64::NAN;
        }
        let x = ((medio - self.media) / (medio * self.rango.max(5e-4))).clamp(-3.0, 3.0);
        let fuerza = QuantumOscillatorEngine::compute_quantum_restoring_force(x, 1.0, 0.1);
        (fuerza * (-0.5 * x * x).exp()).clamp(-1.0, 1.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lado {
    Compra,
    Venta,
}

/// Mejor compra y mejor venta, con su hora.
#[derive(Clone, Copy, Debug)]
pub struct Cotizacion {
    pub compra: f64,
    pub venta: f64,
    pub hora_ms: u64,
}

/// Dónde debería estar la orden ahora mismo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quiere {
    /// Esperando a este precio.
    Precio(f64),
    /// Fuera del libro, y seguir mirando.
    Fuera,
    /// Se acabó el tiempo: cruzar el mercado con lo que falte.
    Cruzar,
    /// Se acabó el tiempo sin una cotización que sirva: retirarla y no cruzar nada.
    Soltar,
}

/// Decide un instante. Con `nota` en `NaN` la orden va pegada al mejor precio, que es lo que hace sin
/// oscilador y cuesta un punto básico más.
pub fn quiere(lado: Lado, lleva_ms: u64, ahora_ms: u64, libro: Cotizacion, nota: f64) -> Quiere {
    let sirve = libro.compra.is_finite()
        && libro.venta.is_finite()
        && libro.compra > 0.0
        && libro.venta > libro.compra
        && ahora_ms.saturating_sub(libro.hora_ms) <= COTIZACION_VIEJA_MS;
    match (lleva_ms >= VENTANA_MS, sirve) {
        (true, true) => return Quiere::Cruzar,
        (true, false) => return Quiere::Soltar,
        (false, false) => return Quiere::Fuera,
        (false, true) => {}
    }
    let (mio, a_favor) = match lado {
        Lado::Compra => (libro.compra, nota),
        Lado::Venta => (libro.venta, -nota),
    };
    let admite = -LISTON * (1.0 - lleva_ms as f64 / VENTANA_MS as f64);
    if nota.is_nan() || a_favor > admite {
        Quiere::Precio(mio)
    } else {
        Quiere::Fuera
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 7200;

    /// Libro de mentira, un punto por segundo, idéntico al de scripts/orden_cartera_ref.py.
    fn libro() -> Vec<Cotizacion> {
        let mut x: u64 = 24_122_026;
        let mut azar = || {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) as f64 / 2_147_483_648.0
        };
        let mut p = 100.0f64;
        (0..N)
            .map(|t| {
                p *= ((azar() - 0.5) * 4e-4 - 2e-3 * (p / 100.0).ln()).exp();
                Cotizacion {
                    compra: p * (1.0 - 1e-4 * azar()),
                    venta: p * (1.0 + 1e-4 * azar()),
                    hora_ms: t as u64 * 1000,
                }
            })
            .collect()
    }

    fn medio(c: &Cotizacion) -> f64 {
        (c.compra + c.venta) / 2.0
    }

    /// Notas de cada segundo con lo sabido hasta ese segundo.
    fn notas(l: &[Cotizacion]) -> Vec<f64> {
        let mut d = Distancia::default();
        l.iter()
            .map(|c| {
                d.observa(c.hora_ms, medio(c));
                d.nota(medio(c))
            })
            .collect()
    }

    #[test]
    fn igual_que_la_referencia_en_python() {
        let l = libro();
        let n = notas(&l);
        assert!(n[21 * 60 - 1].is_nan() && n[21 * 60].is_finite());
        let esperado = [
            (Lado::Compra, 600, 2, 100.04073671964113),
            (Lado::Compra, 1500, 776, 100.4206537954411),
            (Lado::Compra, 3000, 8, 100.2858516190225),
            (Lado::Compra, 5000, 14, 99.78195240835804),
            (Lado::Venta, 600, 3, 100.03780418287738),
            (Lado::Venta, 1500, 5, 100.35953509734286),
            (Lado::Venta, 3000, 6, 100.29149379546475),
            (Lado::Venta, 5000, 530, 99.76205910082392),
        ];
        for (lado, t0, segundos, precio) in esperado {
            let mut puesta: Option<f64> = None;
            let fin = (1..=VENTANA_MS as usize / 1000).find_map(|w| {
                let c = l[t0 + w];
                let llena = |p: f64| match lado {
                    Lado::Compra => c.venta <= p,
                    Lado::Venta => c.compra >= p,
                };
                if let Some(p) = puesta.filter(|p| llena(*p)) {
                    return Some((w, p));
                }
                match quiere(lado, w as u64 * 1000, c.hora_ms, c, n[t0 + w]) {
                    Quiere::Precio(p) => puesta = Some(p),
                    Quiere::Fuera => puesta = None,
                    Quiere::Cruzar if lado == Lado::Compra => return Some((w, c.venta)),
                    Quiere::Cruzar => return Some((w, c.compra)),
                    Quiere::Soltar => unreachable!(),
                }
                None
            });
            let (w, p) = fin.expect("siempre termina");
            assert_eq!(w, segundos, "{lado:?} desde {t0}");
            assert!((p - precio).abs() < 1e-9, "{lado:?} desde {t0}: {p}");
        }
    }

    const C: Cotizacion = Cotizacion {
        compra: 99.0,
        venta: 101.0,
        hora_ms: 0,
    };

    /// Si se cambia el signo, compraría cuando el precio está caro: esta prueba cae.
    #[test]
    fn compra_barato_y_vende_caro() {
        let q = |lado, lleva, nota| quiere(lado, lleva, 0, C, nota);
        assert_eq!(q(Lado::Compra, 0, 0.5), Quiere::Precio(99.0));
        assert_eq!(q(Lado::Venta, 0, 0.5), Quiere::Fuera);
        assert_eq!(q(Lado::Compra, 0, -0.5), Quiere::Fuera);
        assert_eq!(q(Lado::Venta, 0, -0.5), Quiere::Precio(101.0));
        // el listón deja pasar 0,08 en contra al principio y no al final
        assert_eq!(q(Lado::Compra, 1000, -0.08), Quiere::Precio(99.0));
        assert_eq!(q(Lado::Compra, VENTANA_MS - 1000, -0.08), Quiere::Fuera);
        assert_eq!(q(Lado::Compra, 0, f64::NAN), Quiere::Precio(99.0), "pegada");
    }

    /// Una cotización parada o imposible nunca acaba cruzando el mercado.
    #[test]
    fn sin_cotizacion_no_cruza() {
        let q = |lleva, ahora, libro| quiere(Lado::Compra, lleva, ahora, libro, 1.0);
        assert_eq!(q(VENTANA_MS, 0, C), Quiere::Cruzar);
        assert_eq!(q(0, 5001, C), Quiere::Fuera, "vieja");
        assert_eq!(q(VENTANA_MS, 5001, C), Quiere::Soltar);
        let cruzado = Cotizacion {
            compra: 101.0,
            venta: 99.0,
            hora_ms: 0,
        };
        let vacio = Cotizacion {
            compra: f64::NAN,
            ..C
        };
        for malo in [cruzado, vacio] {
            assert_eq!(q(0, 0, malo), Quiere::Fuera);
            assert_eq!(q(VENTANA_MS, 0, malo), Quiere::Soltar);
        }
    }

    #[test]
    fn un_precio_malo_no_ensucia_la_media() {
        let l = libro();
        let (mut d, mut e) = (Distancia::default(), Distancia::default());
        for c in &l[..3000] {
            d.observa(c.hora_ms, medio(c));
            e.observa(c.hora_ms, medio(c));
            e.observa(c.hora_ms, f64::NAN);
            e.observa(c.hora_ms, 0.0);
        }
        assert_eq!(d.nota(100.0), e.nota(100.0));
        assert!(d.nota(f64::NAN).is_nan());
    }
}
