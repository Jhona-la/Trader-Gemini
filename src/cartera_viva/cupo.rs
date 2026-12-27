//! Las órdenes que deja poner Binance en los contratos en dólares (reglas cuantitativas, versión del 31 de agosto de 2026).
//! Se cuentan por contrato y en ciclos fijos de diez minutos. Quien llega a 10.000 / 1,2^(N − 1), con N contratos con
//! órdenes vivas, y tiene casi todas por debajo de 50 dólares o casi todo lo pedido sin llenar, no puede abrir en ese contrato
//! durante cinco minutos, y con diez contratos a la vez, en ninguno durante dos horas. Cerrar siempre puede. Con 25 contratos
//! son 126 órdenes en cada uno; con 40, ocho; con 50, una. Regla y examen: PREREGISTRO_LAS_ORDENES_QUE_DEJA_PONER_BINANCE.md
//! (26 dic 2026).

use super::*;
use signal_engine::mesa_cartera::Quedan;

pub(super) const CICLO_MS: u64 = 600_000;
/// La parte del umbral que se gasta en abrir, y la que se gasta en cerrar.
const ABRE: f64 = 0.7;
const CIERRA: f64 = 0.9;

/// En cuántos contratos se tienen órdenes en un ciclo con la bolsa abierta, según cada cuánto se decide: cuanto más a menudo,
/// más veces se mueve cada orden, y menos caben.
pub(super) fn contratos(cada_ms: u64) -> usize {
    match cada_ms {
        ..2_000 => 20,
        ..10_000 => 25,
        ..60_000 => 30,
        _ => 36,
    }
}
/// Con la bolsa cerrada casi ninguna orden se mueve: nueve de cada diez contratos ponen cuatro o menos en un ciclo.
pub(super) const CERRADA: usize = 35;

/// Los contratos que en este ciclo tienen, han tenido o van a tener una orden.
#[derive(Default)]
pub(super) struct Plazas {
    ciclo: u64,
    tienen: BTreeSet<String>,
    ultimos: BTreeSet<String>,
}

impl Plazas {
    /// Otra decisión. Al cambiar de ciclo siguen contando los de la anterior: sus órdenes están puestas.
    pub(super) fn mira(&mut self, ahora: u64) {
        let ultimos = std::mem::take(&mut self.ultimos);
        if ahora / CICLO_MS != self.ciclo {
            (self.ciclo, self.tienen) = (ahora / CICLO_MS, ultimos);
        }
    }

    /// Éste tiene orden pase lo que pase: lo que sale, y lo que espera en el libro a venderse.
    pub(super) fn ocupa(&mut self, simbolo: &str) {
        self.tienen.insert(simbolo.into());
        self.ultimos.insert(simbolo.into());
    }

    /// ¿Puede pedir algo este contrato, si caben tantos?
    pub(super) fn hay_sitio(&self, simbolo: &str, caben: usize) -> bool {
        self.tienen.len() < caben || self.tienen.contains(simbolo)
    }
}

/// Las puestas en este ciclo.
#[derive(Debug, Default)]
pub(super) struct Cupo {
    ciclo: u64,
    puestas: Mapa<u32>,
    /// Los contratos que en este ciclo han tenido una orden viva.
    con_orden: BTreeSet<String>,
}

impl Cupo {
    /// Empieza el ciclo si toca. `vivas`, los contratos que ahora tienen una orden.
    pub(super) fn mira<'a>(&mut self, ahora: u64, vivas: impl Iterator<Item = &'a String>) {
        let ciclo = ahora / CICLO_MS;
        if ciclo != self.ciclo {
            *self = Self {
                ciclo,
                ..Self::default()
            };
        }
        self.con_orden.extend(vivas.cloned());
    }

    pub(super) fn puesta(&mut self, simbolo: &str) {
        *self.puestas.entry(simbolo.into()).or_default() += 1;
        self.con_orden.insert(simbolo.into());
    }

    /// La que no salió o Binance rechazó no cuenta.
    pub(super) fn no_cuenta(&mut self, simbolo: &str) {
        if let Some(n) = self.puestas.get_mut(simbolo) {
            *n = n.saturating_sub(1);
        }
    }

    /// Las que quedan en un contrato, si se piensa tener órdenes en `contratos`. Para cerrar, una siempre.
    pub(super) fn quedan(&self, simbolo: &str, contratos: usize) -> Quedan {
        let uno_mas = usize::from(!self.con_orden.contains(simbolo));
        let n = contratos.max(self.con_orden.len() + uno_mas).max(1);
        let umbral = 1e4 / 1.2f64.powi(n as i32 - 1);
        let van = self.puestas.get(simbolo).copied().unwrap_or(0);
        Quedan {
            abrir: ((ABRE * umbral) as u32).saturating_sub(van),
            cerrar: ((CIERRA * umbral) as u32).max(1).saturating_sub(van),
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_umbral_de_binance_no_se_alcanza_nunca() {
        let umbral = |n: usize| 1e4 / 1.2f64.powi(n as i32 - 1);
        let quedan = |n| Cupo::default().quedan("A", n);
        assert_eq!(
            quedan(20),
            Quedan {
                abrir: 219,
                cerrar: 281
            }
        );
        assert_eq!(
            quedan(25),
            Quedan {
                abrir: 88,
                cerrar: 113
            }
        );
        assert_eq!(
            quedan(40),
            Quedan {
                abrir: 5,
                cerrar: 7
            }
        );
        assert_eq!(
            quedan(60),
            Quedan {
                abrir: 0,
                cerrar: 1
            }
        );
        for n in 1..=45 {
            assert!(f64::from(quedan(n).cerrar) < umbral(n), "{n}");
        }
        let nombres: Vec<String> = (0..60).map(|i| format!("C{i}")).collect();
        let mut c = Cupo::default();
        c.mira(CICLO_MS, nombres[..10].iter());
        for _ in 0..3 {
            c.puesta("C0");
        }
        c.no_cuenta("C0");
        // Los que se piensa tener mandan mientras no haya más
        assert_eq!(
            c.quedan("C0", 25),
            Quedan {
                abrir: 86,
                cerrar: 111
            }
        );
        assert_eq!(
            c.quedan("C1", 25),
            Quedan {
                abrir: 88,
                cerrar: 113
            }
        );
        c.mira(CICLO_MS + 1, nombres[..40].iter());
        assert_eq!(
            c.quedan("C0", 25),
            Quedan {
                abrir: 3,
                cerrar: 5
            }
        );
        // El que entraría de más también cuenta
        assert_eq!(
            c.quedan("C50", 25),
            Quedan {
                abrir: 4,
                cerrar: 6
            }
        );
        // Otro ciclo empieza de cero, con las que siguen vivas
        c.mira(2 * CICLO_MS, nombres[..2].iter());
        assert_eq!(
            c.quedan("C0", 25),
            Quedan {
                abrir: 88,
                cerrar: 113
            }
        );
        assert_eq!(c.con_orden.len(), 2);
    }

    #[test]
    fn el_que_tiene_sitio_lo_conserva_hasta_que_acaba_el_ciclo() {
        let mut p = Plazas::default();
        p.mira(CICLO_MS);
        p.ocupa("A");
        assert!(p.hay_sitio("B", 2));
        p.ocupa("B");
        assert!(p.hay_sitio("A", 2) && !p.hay_sitio("C", 2));
        // En la decisión siguiente sólo pide uno, pero los dos han tenido orden
        p.mira(CICLO_MS + 60_000);
        p.ocupa("B");
        assert!(p.hay_sitio("A", 2) && !p.hay_sitio("C", 2));
        // En otro ciclo sólo cuenta el que la tiene puesta
        p.mira(2 * CICLO_MS);
        assert!(p.hay_sitio("C", 2) && !p.hay_sitio("C", 1));
        p.mira(2 * CICLO_MS + 60_000);
        p.mira(3 * CICLO_MS);
        assert!(p.hay_sitio("C", 1));
    }

    #[test]
    fn cuanto_mas_a_menudo_se_decide_menos_contratos() {
        let n = [1_000, 5_000, 15_000, 60_000].map(contratos);
        assert_eq!(n, [20, 25, 30, 36]);
        // Moviendo cada orden siempre que se puede, el cupo de abrir alcanza para casi todo el ciclo
        for (cada, n) in [(5_250, 20), (10_000, 25), (20_000, 30), (60_000, 36)] {
            assert!(u64::from(Cupo::default().quedan("A", n).abrir) + 1 >= CICLO_MS / cada);
        }
    }
}
