use super::*;

impl Comun {
    pub(super) fn valor(&self, s: &str) -> f64 {
        self.oscuras
            .and_then(|_| self.valores.get(s))
            .copied()
            .unwrap_or_default()
            .abs()
    }

    pub(super) fn cubierta(&self, s: &str, q: f64, t: u64) -> bool {
        self.coberturas.get(s).is_some_and(|v| {
            v.iter().any(|(id, &(x, u))| {
                !self.caducadas.contains(id) && x * q > 0. && u > 0 && u <= t && t - u < 120_000
            })
        })
    }

    pub(super) fn libre_oscuras(&self, s: &str, t: u64) -> Option<f64> {
        let mut libre = self.capital()? * self.oscuras?;
        if !libre.is_finite() {
            return None;
        }
        for (k, q) in self.fotos.iter().flat_map(|c| &c.posiciones) {
            if !self.reservas.contains_key(k) && !self.cubierta(k, *q, t) {
                libre -= q.abs() * self.marca(k, t)?;
            }
        }
        // PUT sustituye el total, incluido el parcial. Sólo se descuenta
        // la parte ya observada con protección, nunca el resto por llenar.
        for (k, &(base, total)) in &self.reservas {
            let q = self
                .fotos
                .iter()
                .find_map(|f| f.posiciones.get(k))
                .copied()
                .unwrap_or(0.);
            if q.abs() > base + total + 1e-8 {
                return None;
            }
            let cubierto = if self.cubierta(k, q, t) {
                q.abs().min(base + total)
            } else {
                0.
            };
            let nominal = base + if k == s { 0. } else { total };
            libre -= (nominal - cubierto) * self.marca(k, t)?;
        }
        Some(libre)
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn dos_motores() -> Comun {
        let mut c = Comun::default();
        c.tope = Some(14.);
        c.oscuras = Some(2.);
        c.fotos = vec![Cuenta::default(), Cuenta::default()];
        for f in &mut c.fotos {
            f.patrimonio = 50.;
        }
        c.marcas.insert("A".into(), (10, 10.));
        c.marcas.insert("B".into(), (10, 20.));
        c.fotos[1].posiciones.insert("B".into(), -3.);
        c.reservas.insert("A".into(), (0., 4.));
        c
    }

    #[test]
    fn cien_entre_dos_y_salida_libre() {
        let c = dos_motores();
        assert_eq!(c.libre_para("C", 10), Some(0.));
        assert_eq!(c.libre_para("A", 10), Some(40.));
        assert!(c.respalda(&Pedido::seguimiento("A", 1, true), 10));
    }

    #[test]
    fn solo_el_acuse_correcto_libera() {
        let mut c = dos_motores();
        for (x, u, libre) in [(-19., 0, 0.), (19., 10, 0.), (-19., 10, 60.)] {
            c.coberturas
                .insert("B".into(), Mapa::from([("id".into(), (x, u))]));
            assert_eq!(c.libre_para("C", 10), Some(libre));
        }
        c.coberturas.clear();
        assert_eq!(c.libre_para("C", 10), Some(0.));
    }

    #[test]
    fn parcial_cubierto_y_opcion_ausente() {
        let mut c = dos_motores();
        c.reservas.insert("B".into(), (1., 4.));
        c.coberturas
            .insert("B".into(), Mapa::from([("id".into(), (-19., 10))]));
        assert_eq!(c.libre_para("C", 10), Some(20.));
        c.oscuras = None;
        assert_eq!(c.libre_para("C", 10), Some(560.));
    }

    #[test]
    fn parcial_reservado_no_libera_hasta_confirmar() {
        let mut c = dos_motores();
        c.reservas.insert("B".into(), (0., 4.));
        for (hora, esperado) in [(0, -20.), (10, 40.), (0, -20.)] {
            c.coberturas
                .insert("B".into(), Mapa::from([("id".into(), (-19., hora))]));
            assert_eq!(c.libre_para("C", 10), Some(esperado));
        }
    }

    #[test]
    fn mayor_peso_absoluto_primero() {
        let mut c = dos_motores();
        c.valores = Mapa::from([("A".into(), 0.1), ("B".into(), -0.4)]);
        assert!(c.valor("B") > c.valor("A"));
    }
}
