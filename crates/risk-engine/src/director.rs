//! Tamaño para la próxima sesión. Todo dato es pasado y de una sola estrategia.
//!
//! Los pares son logaritmos a tamaño unitario, también cuando se sigue en papel.
//! La simulación de la misma sesión se conoce al cierre, jamás al decidirla.
//! Los tramos de una Manera siguen la convención aditiva de tamano_cartera.

use crate::capital_regime::lerp;
use crate::drawdown::ALFA_FALSACION;
use crate::tamano_cartera::{lo_que_se_cumple, mejor_manera, Manera, BLOQUE};
use crate::ville_e_process::VilleEProcess;

const VENTANA: usize = 24;
const SESIONES: f64 = 312.0;
const CAPACIDAD: f64 = 20_000.0;
const AVISO: f64 = 5.0;
const PARO: f64 = 20.0;
const PASO: f64 = 1.0 / 3.0;
const NUDOS: usize = 32;
const GOLPE: f64 = 0.20;

#[derive(Clone, Copy, Debug)]
pub struct Par {
    pub real: f64,
    pub simulado: f64,
    /// Media de la oportunidad antes de abrirla, ya descontada la selección.
    pub media: f64,
    pub desvio: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Cuenta {
    pub saldo: f64,
    pub pico: f64,
    pub caida: f64,
    /// Fracción realmente elegida para la sesión previa. Cero al arrancar.
    pub anterior: f64,
}

#[derive(Clone, Debug)]
pub struct Director {
    ville: VilleEProcess,
    pares: [(f64, f64); VENTANA],
    fracciones: [(f64, f64); VENTANA],
    activo: f64,
    evidencia: f64,
    parado: bool,
    roto: bool,
}

impl Default for Director {
    fn default() -> Self {
        let ville = VilleEProcess::with_bounds(ALFA_FALSACION, 0.6, 0.9);
        Self {
            // Con unos límites que no valen nace roto, y así no abre nada
            roto: ville.is_err(),
            ville: ville.unwrap_or_default(),
            pares: [(0.0, 0.0); VENTANA],
            fracciones: [(0.0, 1.0); VENTANA],
            activo: 0.0,
            evidencia: 1.0,
            parado: false,
        }
    }
}

impl Director {
    /// Llamar una vez al cerrar, incluso sin exposición. Un dato roto invalida
    /// el estado hasta reconstruirlo con el historial íntegro.
    pub fn observar(&mut self, par: Par) {
        let Par {
            real,
            simulado,
            media,
            desvio,
        } = par;
        let diferencia = simulado - real;
        let fraccion = 1.0 - diferencia / media;
        let brecha = (diferencia - 0.5 * media) / (0.5 * desvio);
        if self.roto
            || media <= 0.0
            || desvio <= 0.0
            || ![
                real,
                simulado,
                media,
                desvio,
                fraccion,
                brecha,
                real * simulado,
                simulado * simulado,
            ]
            .iter()
            .all(|x| x.is_finite())
        {
            self.roto = true;
            return;
        }
        let i = self.ville.count % VENTANA;
        self.pares[i] = (real, simulado);
        self.fracciones[i] = (fraccion, 1.0);
        let x = brecha.clamp(-1.0, 1.0);
        self.ville.update(x);
        let t = self.ville.count as f64;
        // La mitad arranca al principio. El resto financia comienzos futuros.
        // La reserva más el capital activo empieza en uno, sin reinicios gratis.
        let reserva = 0.5 * SESIONES / (SESIONES + t);
        let previa = if self.ville.count == 1 {
            1.0
        } else {
            0.5 * SESIONES / (SESIONES + t - 1.0)
        };
        self.activo = (self.activo + (previa - reserva)) * (1.0 + self.ville.last_lambda * x);
        self.evidencia = self.activo + reserva;
        self.roto = !self.evidencia.is_finite();
        self.parado = self.evidencia >= PARO || (self.parado && self.evidencia >= AVISO);
    }

    pub fn evidencia(&self) -> f64 {
        self.evidencia
    }

    pub fn parado(&self) -> bool {
        self.roto || self.parado
    }

    /// La pendiente sola también premia el ruido común si desaparece la media.
    pub fn confianza(&self) -> f64 {
        if self.roto {
            return 0.0;
        }
        let n = self.ville.count.min(VENTANA);
        let pendiente = lo_que_se_cumple(&self.pares[..n]);
        pendiente.min(lo_que_se_cumple(&self.fracciones[..n]))
    }

    /// Ruta directa, sin interpolación, para una serie completa de veinte tramos.
    pub fn parte(&self, prometido: &Manera<'_>, cuenta: Cuenta) -> f64 {
        if self.parado() || !cuenta.valida() || !valida(prometido) {
            return 0.0;
        }
        let objetivo = tamano(prometido, self.confianza(), cuenta.caida);
        self.limitar(objetivo, cuenta, perdida(prometido))
    }

    fn limitar(&self, objetivo: f64, cuenta: Cuenta, golpe: f64) -> f64 {
        if self.parado() || !cuenta.valida() || !unidad(objetivo) || !unidad(golpe) || golpe <= 0.0
        {
            return 0.0;
        }
        let colchon = (cuenta.saldo - (1.0 - cuenta.caida) * cuenta.pico).max(0.0);
        let limite = colchon / cuenta.saldo.min(CAPACIDAD) / golpe;
        let factor = if self.evidencia >= AVISO { 0.5 } else { 1.0 };
        (factor * objetivo).min(cuenta.anterior + PASO).min(limite)
    }
}

fn unidad(x: f64) -> bool {
    (0.0..=1.0).contains(&x)
}

impl Cuenta {
    fn valida(self) -> bool {
        self.saldo > 0.0
            && self.saldo <= self.pico
            && self.pico.is_finite()
            && self.caida > 0.0
            && self.caida < 1.0
            && unidad(self.anterior)
    }
}

fn valida(m: &Manera<'_>) -> bool {
    m.al_ano > 0
        && m.cierres.len() > 1
        && m.cierres
            .iter()
            .chain(std::iter::once(m.golpe))
            .flatten()
            .all(|r| r.is_finite() && *r > -1.0)
}

fn perdida(m: &Manera<'_>) -> f64 {
    // Cota aditiva sin compensar las pérdidas con recuperaciones intermedias.
    -m.golpe.iter().map(|&r| r.min(0.0)).sum::<f64>()
}

fn tamano(m: &Manera<'_>, confianza: f64, caida: f64) -> f64 {
    mejor_manera(std::slice::from_ref(m), confianza, caida).map_or(0.0, |(_, g)| g)
}

/// Curva de una sola cuenta y un solo tipo de sesión. Se prepara fuera de la
/// ruta de órdenes. El golpe de un tramo es un supuesto de este examen.
#[derive(Clone, Debug)]
pub struct Escala {
    capital: f64,
    caida: f64,
    partes: [f64; NUDOS + 1],
}

impl Escala {
    /// Cada fila trae log(final/inicial) y mínimo simple, ambos en unidades.
    /// Si hay veinte tramos reales, usar directamente Director::parte. `al_ano`, las sesiones de ese tipo que hay en un año.
    pub fn de_noches(
        capital: f64,
        noches: &[(f64, f64)],
        suerte: f64,
        caida: f64,
        al_ano: usize,
    ) -> Option<Self> {
        if !(50.0..=CAPACIDAD).contains(&capital)
            || al_ano == 0
            || !unidad(suerte)
            || !(caida > 0.0 && caida < 1.0)
            || noches.len() < 2
            || noches
                .iter()
                .any(|&(g, v)| !g.is_finite() || !(v > -1.0 && v <= 0.0))
        {
            return None;
        }
        let media = noches.iter().map(|p| p.0).sum::<f64>() / noches.len() as f64;
        if !media.is_finite() {
            return None;
        }
        let ajuste = media.max(0.0) * suerte;
        let mitad = BLOQUE / 2;
        let mut cierres = Vec::with_capacity(noches.len());
        for &(g, v) in noches {
            let r = (g - ajuste).exp_m1();
            let valle = ((1.0 + v) * (-ajuste).exp() - 1.0).min(r).min(0.0);
            if !r.is_finite() || valle <= -1.0 {
                return None;
            }
            let mut bloque = [(r - valle) / mitad as f64; BLOQUE];
            bloque[..mitad].fill(valle / mitad as f64);
            cierres.push(bloque);
        }
        let mut golpe = [0.0; BLOQUE];
        golpe[7] = -GOLPE;
        let manera = Manera {
            cierres: &cierres,
            golpe: &golpe,
            al_ano,
        };
        let partes = std::array::from_fn(|j| tamano(&manera, j as f64 / NUDOS as f64, caida));
        Some(Self {
            capital,
            caida,
            partes,
        })
    }
}

impl Director {
    /// Aproximación para las vidas. Se redondea la confianza hacia abajo.
    /// Solo se interpola entre saldos. Ambas escalas deben ser vecinas.
    pub fn entre_escalas(&self, a: &Escala, b: &Escala, cuenta: Cuenta) -> f64 {
        if !cuenta.valida()
            || self.parado()
            || a.caida != cuenta.caida
            || b.caida != cuenta.caida
            || a.capital.total_cmp(&b.capital).is_ge()
        {
            return 0.0;
        }
        let saldo = cuenta.saldo.clamp(50.0, CAPACIDAD);
        if !(a.capital..=b.capital).contains(&saldo) {
            return 0.0;
        }
        let u = (saldo / a.capital).ln() / (b.capital / a.capital).ln();
        let j = (self.confianza() * NUDOS as f64) as usize;
        let objetivo = lerp(a.partes[j], b.partes[j], u);
        self.limitar(objetivo, cuenta, GOLPE)
    }
}

/// Pesos del saldo total. Los límites individuales ya incluyen los frenos y
/// la subida permitida. Preferencia nocturna comprobada solo en esta pareja.
pub fn repartir(cuenta: Cuenta, noches: f64, monedas: f64) -> (f64, f64) {
    if !cuenta.valida() || !unidad(noches) || !unidad(monedas) {
        return (0.0, 0.0);
    }
    let colchon = (cuenta.saldo - (1.0 - cuenta.caida) * cuenta.pico).max(0.0);
    let margen = (colchon / cuenta.saldo / GOLPE).min(1.0);
    let n = (noches * (CAPACIDAD / cuenta.saldo).min(1.0)).min(margen);
    (n, monedas.min(margen - n))
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::tamano_cartera::CIERRES_AL_ANO;

    fn cuenta(saldo: f64, pico: f64, anterior: f64) -> Cuenta {
        Cuenta {
            saldo,
            pico,
            anterior,
            caida: 0.5,
        }
    }

    fn par(real: f64) -> Par {
        Par {
            real,
            simulado: 0.1,
            media: 0.1,
            desvio: 0.05,
        }
    }

    fn tramos(media: f64, varia: f64, baja: f64) -> Vec<[f64; BLOQUE]> {
        (0..31)
            .map(|k| {
                let r = media + varia * ((k * 7 % 31) as f64 - 15.0) / 9.0;
                let mut b = [(r + baja) / BLOQUE as f64; BLOQUE];
                b[9] -= baja;
                b
            })
            .collect()
    }

    #[test]
    fn seis_calculos_de_python_con_los_mismos_tramos() {
        // vidas.py, oraculos. Incluye pérdidas, saturación y límites interiores.
        for (m, v, b, g, c, d, esperado) in [
            (0.20, 0.04, 0.02, 0.20, 0.50, 0.60, 1.0),
            (-0.05, 0.04, 0.02, 0.10, 0.50, 0.60, 0.0),
            (0.20, 0.04, 0.03, 0.50, 0.50, 0.30, 0.41410594863449773),
            (0.20, 0.04, 0.03, 0.50, 0.50, 0.70, 0.9730510898326141),
            (0.12, 0.02, 0.01, 0.10, 0.00, 0.60, 0.0),
            (0.08, 0.06, 0.03, 0.35, 0.65, 0.25, 0.48429841501638293),
        ] {
            let cierres = tramos(m, v, b);
            let mut golpe = [0.0; BLOQUE];
            golpe[7] = -g;
            let manera = Manera {
                cierres: &cierres,
                golpe: &golpe,
                al_ano: CIERRES_AL_ANO,
            };
            let mut director = Director::default();
            if c != 0.5 {
                for _ in 0..4 {
                    director.observar(par(if c == 0.0 { -0.05 } else { 0.08 }));
                }
            }
            assert!((director.confianza() - c).abs() < 1e-12);
            let mut hoy = cuenta(100.0, 100.0, 1.0);
            hoy.caida = d;
            let parte = director.parte(&manera, hoy);
            assert!(
                (parte - esperado).abs() < 0.001,
                "{parte} frente a {esperado}"
            );
        }
    }

    #[test]
    fn seis_decisiones_de_python_con_memoria_y_colchon() {
        let cierres = tramos(0.2, 0.04, 0.02);
        let mut golpe = [0.0; BLOQUE];
        golpe[7] = -0.2;
        let manera = Manera {
            cierres: &cierres,
            golpe: &golpe,
            al_ano: CIERRES_AL_ANO,
        };
        for (r, n, anterior, saldo, pico, esperado) in [
            (0.1, 0, 0.0, 100.0, 100.0, 0.3333333333333333),
            (0.1, 8, 1.0, 100.0, 100.0, 1.0),
            (0.0, 8, 1.0, 100.0, 100.0, 0.0),
            (0.1, 4, 0.1, 100.0, 100.0, 0.43333333333333335),
            (0.1, 4, 1.0, 102.0, 200.0, 0.0980392156862745),
            (0.1, 4, 1.0, 100.0, 200.0, 0.0),
        ] {
            let mut director = Director::default();
            for _ in 0..n {
                director.observar(par(r));
            }
            let parte = director.parte(&manera, cuenta(saldo, pico, anterior));
            assert!(
                (parte - esperado).abs() < 0.001,
                "{parte} frente a {esperado}"
            );
        }
    }

    #[test]
    fn las_mismas_medias_con_pares_cambiados_merecen_menos_confianza() {
        let mut bien = Director::default();
        let mut mal = Director::default();
        for r in [0.2, -0.1, 0.2, -0.1] {
            bien.observar(Par {
                simulado: r,
                ..par(r)
            });
            mal.observar(Par {
                simulado: 0.1 - r,
                ..par(r)
            });
        }
        assert!(mal.confianza() < bien.confianza());
        assert_eq!(mal.confianza(), 0.0);
    }

    #[test]
    fn moverse_igual_sin_ganar_lo_prometido_no_da_confianza() {
        // Cada noche lo real va pegado a lo simulado, y siempre por debajo en toda la ganancia prometida.
        let mut d = Director::default();
        for simulado in [0.3, -0.1, 0.3, -0.1, 0.3, -0.1] {
            d.observar(Par {
                real: simulado - 0.1,
                simulado,
                ..par(0.0)
            });
        }
        assert!(lo_que_se_cumple(&d.pares[..6]) > 0.6);
        assert!((d.confianza() - 0.2).abs() < 1e-12);
    }

    #[test]
    fn aviso_paro_y_vuelta_solo_con_nuevas_observaciones() {
        let mut d = Director::default();
        let hoy = cuenta(100.0, 100.0, 1.0);
        for _ in 0..5 {
            d.observar(par(0.0));
        }
        assert!((AVISO..PARO).contains(&d.evidencia()));
        assert_eq!(d.limitar(1.0, hoy, GOLPE), 0.5);
        for _ in 0..3 {
            d.observar(par(0.0));
        }
        assert!(d.parado());
        assert_eq!(d.limitar(1.0, hoy, GOLPE), 0.0);
        for _ in 0..10 {
            d.observar(par(0.1));
        }
        assert!(!d.parado() && d.evidencia() < AVISO);
        assert_eq!(d.limitar(1.0, cuenta(100.0, 100.0, 0.0), GOLPE), PASO);
    }

    #[test]
    fn mezcla_logaritmica_y_margen_unico() {
        let d = Director::default();
        let a = Escala {
            capital: 50.0,
            caida: 0.5,
            partes: [0.2; NUDOS + 1],
        };
        let b = Escala {
            capital: 200.0,
            caida: 0.5,
            partes: [0.8; NUDOS + 1],
        };
        let hoy = cuenta(100.0, 100.0, 1.0);
        assert!((d.entre_escalas(&a, &b, hoy) - 0.5).abs() < 1e-12);
        assert_eq!(d.entre_escalas(&b, &a, hoy), 0.0);
        assert_eq!(
            repartir(cuenta(100_000.0, 100_000.0, 1.0), 1.0, 1.0),
            (0.2, 0.8)
        );
        assert_eq!(repartir(hoy, 1.0, 1.0), (1.0, 0.0));
        assert_eq!(repartir(cuenta(50.0, 100.0, 1.0), 1.0, 1.0), (0.0, 0.0));
    }

    #[test]
    fn dos_tramos_del_mismo_golpe_consumen_el_mismo_colchon() {
        let cierres = tramos(0.2, 0.04, 0.02);
        let mut golpe = [0.0; BLOQUE];
        golpe[3] = -0.1;
        golpe[15] = -0.1;
        let m = Manera {
            cierres: &cierres,
            golpe: &golpe,
            al_ano: CIERRES_AL_ANO,
        };
        let d = Director::default();
        assert_eq!(perdida(&m), 0.2);
        let f = d.limitar(1.0, cuenta(102.0, 200.0, 1.0), perdida(&m));
        assert!((f - 0.0980392156862745).abs() < 1e-12);
    }

    #[test]
    fn invalido_cierra_incluso_fuera_de_la_ventana() {
        let hoy = cuenta(100.0, 100.0, 1.0);
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for dato in [
                par(x),
                Par {
                    simulado: x,
                    ..par(0.0)
                },
                Par {
                    media: x,
                    ..par(0.0)
                },
                Par {
                    desvio: x,
                    ..par(0.0)
                },
            ] {
                let mut d = Director::default();
                d.observar(dato);
                for _ in 0..30 {
                    d.observar(par(0.1));
                }
                assert_eq!(d.confianza(), 0.0);
                assert!(d.parado());
            }
            let d = Director::default();
            for rota in [
                Cuenta { saldo: x, ..hoy },
                Cuenta { pico: x, ..hoy },
                Cuenta { caida: x, ..hoy },
                Cuenta { anterior: x, ..hoy },
            ] {
                assert_eq!(d.limitar(1.0, rota, GOLPE), 0.0);
            }
            let mut cierres = [[0.01; BLOQUE]; 2];
            let mut golpe = [0.0; BLOQUE];
            golpe[7] = -0.20;
            cierres[0][3] = x;
            assert_eq!(
                d.parte(
                    &Manera {
                        cierres: &cierres,
                        golpe: &golpe,
                        al_ano: CIERRES_AL_ANO,
                    },
                    hoy
                ),
                0.0
            );
            cierres[0][3] = 0.01;
            golpe[1] = x;
            assert_eq!(
                d.parte(
                    &Manera {
                        cierres: &cierres,
                        golpe: &golpe,
                        al_ano: CIERRES_AL_ANO,
                    },
                    hoy
                ),
                0.0
            );
            assert_eq!(repartir(hoy, x, 1.0), (0.0, 0.0));
            assert_eq!(repartir(hoy, 1.0, x), (0.0, 0.0));
            assert!(Escala::de_noches(50.0, &[(x, 0.0), (0.1, 0.0)], 0.05, 0.5, 260).is_none());
        }
    }
}
