//! Los que nacen y mueren entre dos vueltas del guardián, que son de cinco
//! segundos. Un programa que abre una consola a cada rato para preguntar algo
//! no sale en ninguna lista y, sumando, puede gastar más de un núcleo. Cada
//! diez minutos se mira la lista cinco veces por segundo durante medio minuto.

use crate::guion;
use crate::lista::Fila;
use std::collections::HashMap;

/// Procesos que abre alguien una y otra vez.
#[derive(Debug, Clone, PartialEq)]
pub struct Nace {
    pub nombre: String,
    pub guion: String,
    pub de: String,
    pub por_minuto: f64,
    /// Lo que gastaron, en tantos por ciento de toda la máquina. Es por lo
    /// bajo: de lo último que hizo cada uno no queda rastro.
    pub cpu: f64,
}

struct Visto {
    nombre: String,
    padre: u32,
    guion: Option<String>,
    cpu: u64,
    nuevo: bool,
}

#[derive(Default)]
struct Cuna {
    vistos: HashMap<(u32, u64), Visto>,
    empezada: bool,
}

impl Cuna {
    /// La primera lista sólo dice quién estaba ya.
    fn mira(&mut self, filas: &[Fila], mut que_corre: impl FnMut(&Fila) -> Option<String>) {
        for fila in filas {
            let nuevo = self.empezada;
            let visto = self
                .vistos
                .entry((fila.pid, fila.creado))
                .or_insert_with(|| Visto {
                    nombre: fila.nombre.clone(),
                    padre: fila.padre,
                    guion: (nuevo && guion::es_interprete(&fila.nombre))
                        .then(|| que_corre(fila))
                        .flatten(),
                    cpu: 0,
                    nuevo,
                });
            visto.cpu = fila.cpu;
        }
        self.empezada = true;
    }

    /// El primer antepasado que no es otra consola, viva todavía o no.
    fn dueno(&self, por_pid: &HashMap<u32, Vec<u64>>, quien: (u32, u64)) -> &str {
        let mut nodo = quien;
        for _ in 0..32 {
            let padre = self.vistos[&nodo].padre;
            let Some(&creado) = por_pid
                .get(&padre)
                .and_then(|c| c.iter().filter(|&&c| c <= nodo.1).max())
            else {
                break;
            };
            if (padre, creado) == nodo {
                break;
            }
            nodo = (padre, creado);
            let nombre = &self.vistos[&nodo].nombre;
            if !guion::es_interprete(nombre) && nombre != "conhost" {
                return nombre;
            }
        }
        ""
    }

    fn nacen(&self, segundos: f64, nucleos: usize) -> Vec<Nace> {
        let mut por_pid: HashMap<u32, Vec<u64>> = HashMap::new();
        for &(pid, creado) in self.vistos.keys() {
            por_pid.entry(pid).or_default().push(creado);
        }
        let mut suman: HashMap<(&str, &str, &str), (u32, u64)> = HashMap::new();
        for (&quien, visto) in self.vistos.iter().filter(|(_, v)| v.nuevo) {
            let de = guion::detras(&visto.nombre, self.dueno(&por_pid, quien));
            let guion = visto.guion.as_deref().unwrap_or_default();
            let suma = suman.entry((&visto.nombre, guion, de)).or_default();
            suma.0 += 1;
            suma.1 += visto.cpu;
        }
        let mut nacen: Vec<Nace> = suman
            .into_iter()
            .map(|((nombre, guion, de), (veces, cpu))| Nace {
                nombre: nombre.into(),
                guion: guion.into(),
                de: de.into(),
                por_minuto: f64::from(veces) * 60.0 / segundos,
                cpu: cpu as f64 / 1e7 / segundos / nucleos as f64 * 100.0,
            })
            .collect();
        nacen.sort_by(|a, b| {
            b.cpu
                .total_cmp(&a.cpu)
                .then(b.por_minuto.total_cmp(&a.por_minuto))
                .then_with(|| a.nombre.cmp(&b.nombre))
        });
        nacen.truncate(12);
        nacen
    }
}

#[cfg(windows)]
pub use en_windows::Vigia;

#[cfg(windows)]
mod en_windows {
    use super::{Cuna, Nace};
    use crate::windows::{Lister, Target, card};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::{Duration, Instant};
    use std::{io, thread};

    const PRIMERA: Duration = Duration::from_secs(45);
    const CADA: Duration = Duration::from_secs(570);
    const TANDA: Duration = Duration::from_secs(30);
    const PASO: Duration = Duration::from_millis(200);

    /// Va en su hilo; el guardián recoge lo último cuando pasa.
    pub struct Vigia(Arc<Mutex<Option<Vec<Nace>>>>);

    impl Vigia {
        pub fn enciende() -> io::Result<Self> {
            let lista = Arc::new(Mutex::new(None));
            let suya = Arc::clone(&lista);
            thread::Builder::new().name("nacen".into()).spawn(move || {
                let mut espera = PRIMERA;
                loop {
                    thread::sleep(espera);
                    espera = CADA;
                    // Si una lista falla, ya saldrá la siguiente.
                    if let Ok(nacen) = una_tanda() {
                        *suya.lock().unwrap_or_else(PoisonError::into_inner) = Some(nacen);
                    }
                }
            })?;
            Ok(Self(lista))
        }

        pub fn recoge(&self) -> Option<Vec<Nace>> {
            self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
        }
    }

    fn una_tanda() -> io::Result<Vec<Nace>> {
        let mut lista = Lister::default();
        let mut cuna = Cuna::default();
        cuna.mira(&lista.list()?, |_| None);
        let empieza = Instant::now();
        while empieza.elapsed() < TANDA {
            thread::sleep(PASO);
            cuna.mira(&lista.list()?, |fila| {
                let quien = Target {
                    pid: fila.pid,
                    created: fila.creado,
                };
                card(quien, &fila.nombre).script
            });
        }
        let nucleos = thread::available_parallelism()?.get();
        Ok(cuna.nacen(empieza.elapsed().as_secs_f64(), nucleos))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn fila(pid: u32, padre: u32, nombre: &str, creado: u64, cpu: u64) -> Fila {
        Fila {
            pid,
            padre,
            nombre: nombre.into(),
            creado,
            cpu,
            ..Fila::default()
        }
    }

    #[test]
    fn cuenta_a_los_que_nacen_y_mueren_y_dice_quien_los_abre() {
        let mut cuna = Cuna::default();
        let siempre = [
            fila(1, 0, "explorer", 1, 900),
            fila(2, 1, "qoder", 2, 900),
            fila(3, 1, "powershell", 3, 900),
        ];
        let guion = |f: &Fila| (f.nombre == "powershell").then(|| "(orden)".to_string());
        cuna.mira(&siempre, guion);
        // Cuatro consolas de Qoder, una tras otra y con el mismo PID, cada una
        // con su `git`, que muere antes que ella.
        for i in 0..4 {
            let nace = 100 + i * 10;
            let consola = |cpu| fila(50, 2, "powershell", nace, cpu);
            let mut filas = siempre.to_vec();
            filas.extend([consola(1_000_000), fila(51, 50, "git", nace + 1, 500_000)]);
            cuna.mira(&filas, guion);
            filas.truncate(3);
            filas.push(consola(3_000_000));
            cuna.mira(&filas, guion);
        }
        // Y uno suelto cuyo padre ya no está.
        cuna.mira(&[fila(70, 69, "notepad", 200, 0)], guion);
        let nacen = cuna.nacen(30.0, 4);
        let dice = |i: usize| {
            let n = &nacen[i];
            (n.nombre.as_str(), n.guion.as_str(), n.de.as_str())
        };
        assert_eq!(nacen.len(), 3);
        assert_eq!(dice(0), ("powershell", "(orden)", "qoder"));
        assert_eq!(nacen[0].por_minuto, 8.0);
        // 1,2 s de procesador en 30 s y cuatro núcleos.
        assert!((nacen[0].cpu - 1.0).abs() < 1e-9, "{}", nacen[0].cpu);
        assert_eq!(dice(1), ("git", "", "qoder"));
        assert_eq!(dice(2), ("notepad", "", ""));
    }

    #[test]
    fn los_que_ya_estaban_no_cuentan() {
        let mut cuna = Cuna::default();
        let filas = [fila(1, 0, "python", 1, 5)];
        for _ in 0..3 {
            cuna.mira(&filas, |_| None);
        }
        assert!(cuna.nacen(30.0, 4).is_empty());
    }
}
