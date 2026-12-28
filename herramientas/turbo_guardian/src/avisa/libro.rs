//! Qué se avisa y cuándo. Una vez por problema, otra si empeora, de vez en
//! cuando si sigue igual y una más cuando se arregla: un aviso que suena por
//! nada acaba en silencio.

use super::senales::{Prisa, Senal};
use super::{HORA, MINUTO};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

/// Tiene que faltar este rato para darlo por arreglado.
const CALMA: u64 = 2 * MINUTO;
/// Si vuelve antes de esto, es el mismo problema.
const RECAE: u64 = 15 * MINUTO;

#[derive(Debug, Clone, PartialEq)]
struct Abierta {
    senal: Senal,
    desde: u64,
    /// La última vez que se dijo, con qué prisa y cuántas veces van; 0 si ya
    /// se dijo que se arregló.
    dicha: Option<(u64, Prisa, u32)>,
    /// Desde cuándo no se ve.
    falta: Option<u64>,
}

/// Lo que se manda.
#[derive(Debug, Clone, PartialEq)]
pub struct Mensaje {
    pub hora: u64,
    /// `Nada` es que ya se arregló.
    pub prisa: Prisa,
    pub titulo: String,
    pub texto: String,
}

#[derive(Debug, Default, PartialEq)]
pub struct Libro(BTreeMap<String, Abierta>);

/// Cada cuánto se repite si sigue igual: primero pronto y luego cada vez menos.
fn repite(prisa: Prisa, veces: u32) -> u64 {
    let n = veces.saturating_sub(1).min(4);
    match prisa {
        Prisa::Ya => (10 * MINUTO) << n,
        Prisa::Pronto => (3 * HORA) << n.min(2),
        _ => 24 * HORA,
    }
}

impl Libro {
    /// Pasa lo que se ve ahora y devuelve lo que hay que decir. `duerme`: es de
    /// noche y lo que puede esperar, espera.
    pub fn anota(&mut self, ahora: u64, duerme: bool, senales: Vec<Senal>) -> Vec<Mensaje> {
        let mut dice = Vec::new();
        for a in self.0.values_mut() {
            a.falta = a.falta.or(Some(ahora));
        }
        for s in senales {
            let a = self.0.entry(s.id.clone()).or_insert_with(|| Abierta {
                senal: s.clone(),
                desde: ahora,
                dicha: None,
                falta: None,
            });
            // Se fue y volvió enseguida: sigue siendo el de antes.
            a.falta = None;
            a.senal = s;
            let s = &a.senal;
            if ahora.saturating_sub(a.desde) < s.aguanta || (duerme && s.prisa <= Prisa::Ojo) {
                continue;
            }
            let veces = match a.dicha {
                Some((cuando, prisa, veces))
                    if s.prisa <= prisa && ahora.saturating_sub(cuando) < repite(prisa, veces) =>
                {
                    continue;
                }
                Some((_, prisa, veces)) if s.prisa <= prisa => veces + 1,
                _ => 1,
            };
            a.dicha = Some((ahora, s.prisa, veces));
            dice.push(Mensaje {
                hora: ahora,
                prisa: s.prisa,
                titulo: s.titulo.clone(),
                texto: s.texto.clone(),
            });
        }
        // Primero lo que más corre.
        dice.sort_by_key(|s| std::cmp::Reverse(s.prisa));
        self.0.retain(|_, a| {
            let falta = a.falta.map_or(0, |f| ahora.saturating_sub(f));
            let Some((cuando, prisa, veces)) = a.dicha else {
                // No se llegó a decir: no hay nada que desdecir.
                return a.falta.is_none();
            };
            if falta >= CALMA && veces > 0 {
                if !a.senal.vuelve.is_empty() && !(duerme && prisa <= Prisa::Ojo) {
                    dice.push(Mensaje {
                        hora: ahora,
                        prisa: Prisa::Nada,
                        titulo: a.senal.vuelve.clone(),
                        texto: String::new(),
                    });
                }
                // Se guarda un rato por si recae: ni el problema ni el arreglo
                // se dicen otra vez.
                a.dicha = Some((cuando, prisa, 0));
            }
            falta < CALMA + RECAE
        });
        dice
    }

    /// Si eso ya se dijo.
    pub fn dicha(&self, id: &str) -> bool {
        self.0.get(id).is_some_and(|a| a.dicha.is_some())
    }

    /// Lo que sigue mal, lo más urgente primero, y desde cuándo.
    pub fn abiertas(&self) -> Vec<(&Senal, u64)> {
        let mut v: Vec<_> = self
            .0
            .values()
            .filter(|a| a.falta.is_none())
            .map(|a| (&a.senal, a.desde))
            .collect();
        v.sort_by(|a, b| b.0.prisa.cmp(&a.0.prisa).then(a.1.cmp(&b.1)));
        v
    }

    /// Para que cerrarse y abrirse no lo repita todo.
    pub fn json(&self) -> Value {
        let uno = |a: &Abierta| {
            json!({
                "titulo": a.senal.titulo, "texto": a.senal.texto, "vuelve": a.senal.vuelve,
                "aguanta": a.senal.aguanta, "prisa": a.senal.prisa as u8, "desde": a.desde,
                "falta": a.falta, "dicha": a.dicha.map(|(t, p, n)| (t, p as u8, n)),
            })
        };
        Value::Object(
            self.0
                .iter()
                .map(|(k, a)| (k.clone(), uno(a)))
                .collect::<Map<_, _>>(),
        )
    }

    pub fn de(v: &Value) -> Self {
        let texto = |v: &Value| v.as_str().unwrap_or_default().to_owned();
        let prisa = |v: &Value| Prisa::de(v.as_u64().unwrap_or(0));
        let una = |(id, v): (&String, &Value)| {
            let senal = Senal {
                id: id.clone(),
                prisa: prisa(&v["prisa"]),
                titulo: texto(&v["titulo"]),
                texto: texto(&v["texto"]),
                aguanta: v["aguanta"].as_u64()?,
                vuelve: texto(&v["vuelve"]),
            };
            let d = &v["dicha"];
            let dicha = d[0]
                .as_u64()
                .map(|t| (t, prisa(&d[1]), d[2].as_u64().unwrap_or(1) as u32));
            let abierta = Abierta {
                senal,
                desde: v["desde"].as_u64()?,
                dicha,
                falta: v["falta"].as_u64(),
            };
            Some((id.clone(), abierta))
        };
        Libro(
            v.as_object()
                .into_iter()
                .flatten()
                .filter_map(una)
                .collect(),
        )
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const T: u64 = 1_798_400_000_000;

    fn s(id: &str, prisa: Prisa) -> Senal {
        Senal {
            id: id.into(),
            prisa,
            titulo: format!("{id} {prisa:?}"),
            texto: String::new(),
            aguanta: MINUTO,
            vuelve: format!("{id} volvió"),
        }
    }

    /// Una vuelta cada diez segundos con lo mismo; devuelve en qué segundo dijo qué.
    fn corre(l: &mut Libro, t: &mut u64, segundos: u64, ve: &[Senal]) -> Vec<(u64, String)> {
        let empieza = *t;
        let mut dijo = Vec::new();
        while *t < empieza + segundos * 1000 {
            for m in l.anota(*t, false, ve.to_vec()) {
                dijo.push(((*t - empieza) / 1000, m.titulo));
            }
            *t += 10_000;
        }
        dijo
    }

    fn dice(v: &[(u64, &str)]) -> Vec<(u64, String)> {
        v.iter().map(|(t, x)| (*t, (*x).to_string())).collect()
    }

    #[test]
    fn avisa_una_vez_repite_poco_y_dice_cuando_se_arregla() {
        let (mut l, mut t) = (Libro::default(), T);
        let ya = [s("red", Prisa::Ya)];
        // A los 60 s; y si sigue, a los 10, 30, 70 y 150 minutos de la primera.
        let v = corre(&mut l, &mut t, 9_700, &ya);
        let horas: Vec<u64> = v.iter().map(|x| x.0).collect();
        assert_eq!(horas, [60, 660, 1_860, 4_260, 9_060]);
        assert_eq!(
            corre(&mut l, &mut t, 1_200, &[]),
            dice(&[(120, "red volvió")])
        );
        assert!(l.0.is_empty());
    }

    #[test]
    fn lo_que_no_dura_no_se_dice() {
        let (mut l, mut t) = (Libro::default(), T);
        assert_eq!(corre(&mut l, &mut t, 60, &[s("luz", Prisa::Ojo)]), []);
        assert_eq!(corre(&mut l, &mut t, 600, &[]), []);
        assert!(l.0.is_empty());
    }

    #[test]
    fn si_empeora_se_dice_al_momento_y_si_mejora_no() {
        let (mut l, mut t) = (Libro::default(), T);
        corre(&mut l, &mut t, 120, &[s("luz", Prisa::Ojo)]);
        let v = corre(&mut l, &mut t, 60, &[s("luz", Prisa::Ya)]);
        assert_eq!(v, dice(&[(0, "luz Ya")]));
        assert_eq!(corre(&mut l, &mut t, 300, &[s("luz", Prisa::Pronto)]), []);
    }

    #[test]
    fn lo_que_va_y_viene_no_suena_cada_vez() {
        let (mut l, mut t) = (Libro::default(), T);
        let ve = [s("red", Prisa::Pronto)];
        let mut dijo = 0;
        for _ in 0..12 {
            dijo += corre(&mut l, &mut t, 180, &ve).len();
            dijo += corre(&mut l, &mut t, 300, &[]).len();
        }
        assert_eq!(dijo, 2, "el primer aviso y el primer «volvió»");
        // Una hora después ya es otro problema.
        corre(&mut l, &mut t, 3_600, &[]);
        assert_eq!(corre(&mut l, &mut t, 120, &ve).len(), 1);
    }

    #[test]
    fn de_noche_solo_suena_lo_que_corre_prisa() {
        let mut l = Libro::default();
        let ve = vec![s("a", Prisa::Ojo), s("b", Prisa::Pronto), s("c", Prisa::Ya)];
        l.anota(T, true, ve.clone());
        let v = l.anota(T + MINUTO, true, ve.clone());
        assert_eq!(
            v.iter().map(|m| m.prisa).collect::<Vec<_>>(),
            [Prisa::Ya, Prisa::Pronto]
        );
        // Por la mañana sale lo que esperaba.
        let v = l.anota(T + 9 * MINUTO, false, ve);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].titulo, "a Ojo");
    }

    #[test]
    fn cerrarse_y_abrirse_no_repite_nada() {
        let (mut l, mut t) = (Libro::default(), T);
        let ve = [s("red", Prisa::Pronto), s("luz", Prisa::Ojo)];
        assert_eq!(corre(&mut l, &mut t, 120, &ve).len(), 2);
        let mut otro = Libro::de(&serde_json::from_str(&l.json().to_string()).unwrap());
        assert_eq!(otro, l);
        assert_eq!(corre(&mut otro, &mut t, 1_200, &ve), []);
        assert_eq!(otro.abiertas()[0].0.id, "red");
        assert_eq!(Libro::de(&Value::Null), Libro::default());
        assert_eq!(
            Libro::de(&json!({"x": 3, "y": {"desde": 1}})),
            Libro::default()
        );
    }
}
