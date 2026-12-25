//! Lado pasivo de la orden: bids para una compra, asks para una venta.
//! Sólo se comparan libros consecutivos cubiertos por la cinta de operaciones.
use crate::{AdversarialClearance, RedTeamPreTradeGate};
use quantum_arena::RingQuantile;
use std::collections::VecDeque;

type Niveles = [(f64, f64); 5];
const VIGENCIA_MS: i64 = 1_000;

#[derive(Debug, Clone, Copy)]
pub struct Lectura {
    pub instante_ms: i64,
    pub medio: f64,
    pub spread_pb: f64,
    pub riesgos: [Option<AdversarialClearance>; 2],
}

impl Lectura {
    /// Sólo los dos componentes del libro, sin veto ni dirección.
    pub fn nota(&self, compra: bool) -> Option<f64> {
        let c = self.riesgos[usize::from(!compra)]?;
        Some(1.0 - (1.0 - c.sweep_risk) * (1.0 - c.spoof_risk))
    }
}

struct Libro {
    id: i64,
    ms: i64,
    niveles: [Niveles; 2],
    profundidad: [f64; 2],
}

struct Operacion {
    id: i64,
    ms: i64,
    precio: f64,
    cantidad: f64,
    comprador_pasivo: bool,
}

#[derive(Default)]
pub struct Observador {
    anterior: Option<Libro>,
    actual: Option<Libro>,
    medianas: [RingQuantile<31>; 2],
    operaciones: VecDeque<Operacion>,
    retiradas: Option<(u64, [Option<f64>; 2])>,
}

impl Observador {
    pub fn operacion(
        &mut self,
        id: Option<i64>,
        ms: i64,
        precio: f64,
        cantidad: f64,
        comprador_pasivo: bool,
    ) {
        let id = id.unwrap_or(0);
        if id <= 0
            || ms <= 0
            || !(precio.is_finite() && precio > 0.0 && cantidad.is_finite() && cantidad > 0.0)
        {
            self.operaciones.clear();
            self.retiradas = None;
            return;
        }
        if self
            .operaciones
            .back()
            .is_some_and(|o| o.id.checked_add(1) != Some(id) || ms < o.ms)
        {
            self.operaciones.clear();
            self.retiradas = None;
        }
        // Si se pierde el extremo izquierdo, la ventana queda sin cobertura.
        if self.operaciones.len() == 256 {
            self.operaciones.pop_front();
        }
        self.operaciones.push_back(Operacion {
            id,
            ms,
            precio,
            cantidad,
            comprador_pasivo,
        });
    }

    pub fn libro(&mut self, id: i64, enlace: Option<(i64, i64)>, niveles: [Niveles; 2]) {
        let (previo, ms) = enlace.unwrap_or_default();
        let profundidad = niveles.map(|lado| lado.iter().map(|(p, q)| p * q).sum::<f64>());
        if id <= 0
            || ms <= 0
            || niveles[0][0].0 >= niveles[1][0].0
            || niveles[0].windows(2).any(|w| w[0].0 <= w[1].0)
            || niveles[1].windows(2).any(|w| w[0].0 >= w[1].0)
            || niveles
                .iter()
                .flatten()
                .any(|&(p, q)| !(p > 0.0 && q > 0.0))
            || !(profundidad[0] + profundidad[1]).is_finite()
            || !profundidad.iter().all(|d| *d > 0.0)
        {
            *self = Self::default();
            return;
        }
        if self
            .actual
            .as_ref()
            .is_some_and(|a| previo != a.id || id <= a.id || ms <= a.ms || ms - a.ms > VIGENCIA_MS)
        {
            *self = Self::default();
        }
        self.anterior = self.actual.replace(Libro {
            id,
            ms,
            niveles,
            profundidad,
        });
        self.retiradas = None;
        if let Some(a) = &self.anterior {
            for (mediana, d) in self.medianas.iter_mut().zip(a.profundidad) {
                mediana.update(d);
            }
        }
    }

    pub fn medir(
        &mut self,
        ahora: u64,
        puerta: &RedTeamPreTradeGate,
        volatilidad: f64,
        vacio: f64,
        deformacion: f64,
    ) -> Option<Lectura> {
        let b = self.actual.as_ref()?;
        if ahora.checked_sub(b.ms as u64)? > VIGENCIA_MS as u64 {
            return None;
        }
        let bid = b.niveles[0][0].0;
        let ask = b.niveles[1][0].0;
        let medio = (bid + ask) * 0.5;
        if !medio.is_finite() || medio <= 0.0 {
            return None;
        }
        let spread = (ask - bid) / medio;
        let mut lectura = Lectura {
            instante_ms: b.ms,
            medio,
            spread_pb: spread * 1e4,
            riesgos: [None; 2],
        };
        let Some(a) = &self.anterior else {
            return Some(lectura);
        };
        let cinta = &self.operaciones;
        if self.retiradas.is_none()
            && cinta.front().is_some_and(|o| o.ms < a.ms)
            && cinta
                .back()
                .is_some_and(|o| o.ms > b.ms && o.ms as u64 <= ahora)
        {
            self.retiradas = Some((ahora, [0, 1].map(|i| retirada(a, b, cinta, i))));
        }
        if let Some((_, ratios)) = self.retiradas.filter(|(fin, _)| *fin <= ahora) {
            let [db, da] = b.profundidad;
            let obi = (db - da) / (db + da);
            lectura.riesgos = [0, 1].map(|i| {
                // La concentración es la del muro ANTES de su posible retirada.
                let (p, q) = a.niveles[i][0];
                let resto = a.niveles[i][1..].iter().map(|(p, q)| p * q).sum::<f64>();
                puerta
                    .evaluar_con_puntuacion(
                        i == 0,
                        spread,
                        volatilidad,
                        obi,
                        b.profundidad[i],
                        self.medianas[i].value(),
                        ratios[i]?,
                        p * q / resto,
                        vacio,
                        deformacion,
                    )
                    .0
            });
        }
        Some(lectura)
    }
}

fn retirada(a: &Libro, b: &Libro, cinta: &VecDeque<Operacion>, i: usize) -> Option<f64> {
    let (p, q) = a.niveles[i][0];
    let lado = &b.niveles[i];
    // El precio pudo salir de los cinco visibles sin que nadie cancelara.
    if (i == 0 && p < lado[4].0) || (i == 1 && p > lado[4].0) {
        return None;
    }
    let queda = lado.iter().find(|n| n.0 == p).map_or(0.0, |n| n.1);
    let baja = (q - queda).max(0.0);
    let mut consumo = 0.0;
    for o in cinta
        .iter()
        .filter(|o| o.precio == p && o.comprador_pasivo == (i == 0))
    {
        if o.ms == a.ms || o.ms == b.ms {
            return None;
        }
        if a.ms < o.ms && o.ms < b.ms {
            consumo += o.cantidad;
        }
    }
    if consumo == 0.0 {
        Some(baja / q)
    } else {
        // Con reposición o consumo parcial no atribuimos el residuo.
        ((baja - consumo).abs() <= q * 1e-12).then_some(0.0)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn niveles(bid: f64, ask: f64) -> [Niveles; 2] {
        [
            std::array::from_fn(|i| (100.0 - i as f64, if i == 0 { bid } else { 1.0 })),
            std::array::from_fn(|i| (101.0 + i as f64, if i == 0 { ask } else { 1.0 })),
        ]
    }

    fn base() -> Observador {
        let mut o = Observador::default();
        o.operacion(Some(10), 90, 100.0, 1.0, true);
        o.libro(42, Some((41, 100)), niveles(40.0, 40.0));
        o
    }

    fn medir(o: &mut Observador, id: i64) -> Lectura {
        o.operacion(Some(id), 210, 101.0, 1.0, false);
        o.medir(210, &RedTeamPreTradeGate::default(), 0.001, 0.0, 0.0)
            .unwrap()
    }

    #[test]
    fn libros_opuestos_invierten_el_lado_de_mayor_riesgo() {
        for (bid, ask) in [(1.0, 40.0), (40.0, 1.0)] {
            let mut o = base();
            o.libro(55, Some((42, 200)), niveles(bid, ask));
            let l = medir(&mut o, 11);
            let compra = l.nota(true).unwrap();
            let venta = l.nota(false).unwrap();
            assert_ne!(compra, venta);
            assert_eq!(compra > venta, bid < ask);
            let [b, a] = l.riesgos.map(Option::unwrap);
            assert_eq!(b.spoof_risk > a.spoof_risk, bid < ask);
            assert_eq!(b.spoof_risk.min(a.spoof_risk), 0.0);
        }
    }

    #[test]
    fn invertir_un_libro_estable_cambia_la_nota_de_compra_sin_inventar_retiradas() {
        let [debil, fuerte] = [(1.0, 40.0), (40.0, 1.0)].map(|(bid, ask)| {
            let mut o = Observador::default();
            o.operacion(Some(10), 90, 100.0, 1.0, true);
            o.libro(42, Some((41, 100)), niveles(bid, ask));
            o.libro(55, Some((42, 200)), niveles(bid, ask));
            let l = medir(&mut o, 11);
            assert_eq!(l.riesgos[0].unwrap().spoof_risk, 0.0);
            l.nota(true).unwrap()
        });
        assert!(debil > fuerte);
    }

    #[test]
    fn una_ejecucion_no_es_una_retirada() {
        let mut o = base();
        o.operacion(Some(11), 150, 100.0, 30.0, true);
        o.libro(55, Some((42, 200)), niveles(10.0, 10.0));
        let [b, a] = medir(&mut o, 12).riesgos.map(Option::unwrap);
        assert_eq!(b.spoof_risk, 0.0);
        assert!(a.spoof_risk > 0.0);
    }

    #[test]
    fn consumo_mixto_o_en_el_borde_queda_sin_dato() {
        for (t, cantidad) in [(150, 5.0), (100, 30.0), (200, 30.0)] {
            let mut o = base();
            o.libro(55, Some((42, 200)), niveles(10.0, 40.0));
            o.operacion(Some(11), t, 100.0, cantidad, true);
            let l = medir(&mut o, 12);
            assert!(l.nota(true).is_none());
            assert!(l.nota(false).is_some());
        }
    }

    #[test]
    fn espera_operacion_posterior_y_descarta_huecos_y_datos_caducados() {
        let mut o = base();
        o.libro(55, Some((42, 200)), niveles(10.0, 40.0));
        let puerta = RedTeamPreTradeGate::default();
        assert!(o
            .medir(200, &puerta, 0.001, 0.0, 0.0)
            .unwrap()
            .nota(true)
            .is_none());
        assert!(medir(&mut o, 12).nota(true).is_none());
        assert!(o.medir(1_201, &puerta, 0.001, 0.0, 0.0).is_none());
        let mut o = base();
        o.libro(55, Some((43, 200)), niveles(10.0, 40.0));
        assert!(medir(&mut o, 11).nota(true).is_none());
    }

    #[test]
    fn no_anticipa_la_confirmacion_ni_arrastra_el_ultimo_dato() {
        let mut o = base();
        o.libro(55, Some((42, 200)), niveles(10.0, 40.0));
        assert!(medir(&mut o, 11).nota(true).is_some());
        let puerta = RedTeamPreTradeGate::default();
        assert!(o
            .medir(205, &puerta, 0.001, 0.0, 0.0)
            .unwrap()
            .nota(true)
            .is_none());
        o.libro(56, None, niveles(1.0, 40.0));
        assert!(o.medir(220, &puerta, 0.001, 0.0, 0.0).is_none());
    }

    #[test]
    fn la_mediana_es_previa_por_lado_y_resiste_un_pico() {
        let mut o = base();
        o.libro(43, Some((42, 120)), niveles(40.0, 2.0));
        o.libro(44, Some((43, 140)), niveles(4000.0, 2.0));
        o.libro(45, Some((44, 200)), niveles(2.0, 2.0));
        let [b, a] = medir(&mut o, 11).riesgos.map(Option::unwrap);
        assert!(b.sweep_risk > a.sweep_risk);
        assert_eq!(o.medianas[0].value(), 4390.0);
        assert_eq!(o.medianas[1].value(), 616.0);
    }

    #[test]
    fn un_precio_fuera_de_los_cinco_visibles_no_prueba_retirada() {
        let mut o = base();
        let mut libro = niveles(1.0, 1.0);
        libro[0] = std::array::from_fn(|i| (100.9 - i as f64 * 0.1, 1.0));
        o.libro(55, Some((42, 200)), libro);
        assert!(medir(&mut o, 11).nota(true).is_none());
    }

    #[test]
    fn cambiar_de_nivel_no_es_retirar() {
        let mut o = base();
        let mut libro = niveles(1.0, 40.0);
        libro[0][1] = (100.0, 40.0);
        libro[0][0] = (100.5, 1.0);
        o.libro(55, Some((42, 200)), libro);
        assert_eq!(medir(&mut o, 11).riesgos[0].unwrap().spoof_risk, 0.0);
    }
}
