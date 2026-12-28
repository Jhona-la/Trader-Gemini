//! Cada cuánto suele escribir un programa. Lo normal de cada uno se aprende
//! mirándolo, en vez de inventarle un límite.

use super::{HORA, MINUTO};
use serde_json::{Value, json};

/// Silencios vistos, por tamaño: el cubo `i` cuenta los de menos de 2^i minutos.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ritmo {
    cubos: [u32; 16],
    primero: u64,
    ultimo: u64,
}

/// Con menos que esto todavía no se sabe qué es normal.
const BASTAN: (u32, u64) = (100, 24 * HORA);

impl Ritmo {
    /// `cambio` es la última vez que escribió.
    pub fn anota(&mut self, cambio: u64) {
        if cambio <= self.ultimo {
            return;
        }
        if self.ultimo == 0 {
            self.primero = cambio;
        } else {
            let minutos = (cambio - self.ultimo) / MINUTO;
            let i = (u64::BITS - minutos.leading_zeros()) as usize;
            self.cubos[i.min(15)] += 1;
        }
        self.ultimo = cambio;
    }

    /// El silencio que en 99 de cada 100 veces no se pasa, y tres veces ese, que
    /// ya es raro. `None` mientras no se haya visto bastante.
    pub fn raro(&self) -> Option<(u64, u64)> {
        let todos: u32 = self.cubos.iter().sum();
        if todos < BASTAN.0 || self.ultimo - self.primero < BASTAN.1 {
            return None;
        }
        let mut van = 0;
        let i = self.cubos.iter().position(|n| {
            van += n;
            u64::from(van) * 100 >= u64::from(todos) * 99
        })?;
        let normal = (MINUTO << i).max(5 * MINUTO);
        Some((normal, 3 * normal))
    }

    pub fn json(&self) -> Value {
        json!({"cubos": self.cubos, "primero": self.primero, "ultimo": self.ultimo})
    }

    pub fn de(v: &Value) -> Self {
        let mut r = Ritmo {
            primero: v["primero"].as_u64().unwrap_or(0),
            ultimo: v["ultimo"].as_u64().unwrap_or(0),
            ..Ritmo::default()
        };
        for (c, n) in r
            .cubos
            .iter_mut()
            .zip(v["cubos"].as_array().into_iter().flatten())
        {
            *c = n.as_u64().unwrap_or(0) as u32;
        }
        r
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn aprende_lo_que_es_normal_y_lo_que_es_raro() {
        let mut r = Ritmo::default();
        let mut t = 1_798_400_000_000;
        // Escribe cada tres minutos y de vez en cuando descansa media hora.
        for i in 0..440 {
            assert_eq!(r.raro(), None, "vuelta {i}");
            t += if i % 200 == 199 { 30 } else { 3 } * MINUTO;
            r.anota(t);
            r.anota(t);
        }
        for _ in 0..200 {
            t += 3 * MINUTO;
            r.anota(t);
        }
        // El descanso largo pasa menos de una vez de cada cien.
        assert_eq!(r.raro(), Some((5 * MINUTO, 15 * MINUTO)));
        assert_eq!(Ritmo::de(&r.json()), r);
        // Si descansa a menudo, eso también es normal.
        for _ in 0..20 {
            t += 50 * MINUTO;
            r.anota(t);
        }
        assert_eq!(r.raro(), Some((64 * MINUTO, 192 * MINUTO)));
    }

    #[test]
    fn un_estado_roto_empieza_de_cero() {
        assert_eq!(Ritmo::de(&Value::Null), Ritmo::default());
        assert_eq!(Ritmo::de(&json!({"cubos": "x"})), Ritmo::default());
    }
}
