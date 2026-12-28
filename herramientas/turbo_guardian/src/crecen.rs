//! Quién tiene la memoria y quién crece sin parar. El 6 de diciembre un
//! programa se comió 2,8 GB cada hora, toda la noche, y no quedó registrado
//! cuál. Aquí se le sigue la pista a cada uno por separado.

use crate::lista::Fila;
use std::collections::{HashMap, VecDeque};

const MB: u64 = 1 << 20;
/// Los que tienen menos no se siguen: entre todos no desbordan nada.
const SE_SIGUE: u64 = 64 * MB;

/// Un proceso, no un PID: Windows reparte los PID otra vez.
pub type Quien = (u32, u64);

#[derive(Default)]
struct Historia {
    nombre: String,
    /// (minuto, MB): uno por minuto la última hora y uno cada diez, un día.
    cerca: VecDeque<(u64, u32)>,
    lejos: VecDeque<(u64, u32)>,
}

impl Historia {
    fn anota(&mut self, minuto: u64, mb: u32) {
        let guarda = |cola: &mut VecDeque<(u64, u32)>, cada: u64, dura: u64| {
            if cola.back().is_none_or(|&(m, _)| minuto >= m + cada) {
                cola.push_back((minuto, mb));
            }
            while cola.front().is_some_and(|&(m, _)| m + dura < minuto) {
                cola.pop_front();
            }
        };
        guarda(&mut self.cerca, 1, 61);
        guarda(&mut self.lejos, 10, 1_450);
    }

    /// Cuánto tenía hace `minutos`, o lo primero que se le vio si nació
    /// después, y en qué minuto fue.
    fn antes(&self, ahora: u64, minutos: u64) -> Option<(u64, u32)> {
        let desde = ahora.saturating_sub(minutos);
        let cola = if minutos <= 60 {
            &self.cerca
        } else {
            &self.lejos
        };
        cola.iter().find(|&&(m, _)| m >= desde).copied()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Crece {
    pub quien: Quien,
    pub nombre: String,
    pub de_mb: u32,
    pub a_mb: u32,
    pub minutos: u64,
}

impl Crece {
    pub fn gb_por_hora(&self) -> f64 {
        f64::from(self.a_mb - self.de_mb) / 1024.0 * 60.0 / self.minutos.max(1) as f64
    }
}

/// Lo que tiene que haber crecido un proceso en cada ventana, en MB, para que
/// valga la pena decirlo.
const VENTANAS: [(u64, u32); 3] = [(60, 1_536), (360, 2_048), (1_440, 3_072)];

#[derive(Default)]
pub struct Vigia {
    procesos: HashMap<Quien, Historia>,
}

impl Vigia {
    /// Una vez por minuto, con la lista entera.
    pub fn anota(&mut self, minuto: u64, filas: &[Fila]) {
        let mut vivos = HashMap::with_capacity(filas.len());
        for fila in filas.iter().filter(|f| f.privado >= SE_SIGUE) {
            let quien = (fila.pid, fila.creado);
            let mut historia = self.procesos.remove(&quien).unwrap_or_default();
            if historia.nombre.is_empty() {
                historia.nombre.clone_from(&fila.nombre);
            }
            historia.anota(minuto, (fila.privado / MB) as u32);
            vivos.insert(quien, historia);
        }
        self.procesos = vivos;
    }

    /// Los que crecen y siguen creciendo, de más a menos GB por hora. El que
    /// subió de golpe y se quedó quieto no está: no va a desbordar nada.
    pub fn crecen(&self, ahora: u64) -> Vec<Crece> {
        let mut crecen: Vec<Crece> = self
            .procesos
            .iter()
            .filter_map(|(&quien, historia)| {
                let &(_, mb) = historia.cerca.back()?;
                let (_, hace_diez) = historia.antes(ahora, 10)?;
                VENTANAS.iter().find_map(|&(minutos, minimo)| {
                    let (desde, antes) = historia.antes(ahora, minutos)?;
                    let sube = mb.checked_sub(antes).filter(|&s| s >= minimo)?;
                    let crece = Crece {
                        quien,
                        nombre: historia.nombre.clone(),
                        de_mb: antes,
                        a_mb: mb,
                        minutos: ahora - desde,
                    };
                    // En los últimos diez minutos, al menos un tercio del ritmo.
                    let sigue = mb.saturating_sub(hace_diez);
                    let toca = u64::from(sube) * 10 / crece.minutos.max(10) / 3;
                    (u64::from(sigue) > toca.max(16)).then_some(crece)
                })
            })
            .collect();
        crecen.sort_by(|a, b| b.gb_por_hora().total_cmp(&a.gb_por_hora()));
        crecen
    }
}

/// Lo que suma un programa entre todos sus procesos.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Grupo {
    pub nombre: String,
    pub procesos: usize,
    pub privado: u64,
    pub en_ram: u64,
}

/// Los programas de más a menos memoria comprometida, y lo que suman todos.
pub fn por_programa(filas: &[Fila]) -> (Vec<Grupo>, u64) {
    let mut grupos: HashMap<&str, Grupo> = HashMap::new();
    let mut total = 0;
    for fila in filas {
        let grupo = grupos.entry(&fila.nombre).or_default();
        grupo.procesos += 1;
        grupo.privado += fila.privado;
        grupo.en_ram += fila.en_ram;
        total += fila.privado;
    }
    let mut grupos: Vec<Grupo> = grupos
        .into_iter()
        .map(|(nombre, grupo)| Grupo {
            nombre: nombre.into(),
            ..grupo
        })
        .collect();
    grupos.sort_unstable_by(|a, b| (b.privado, &a.nombre).cmp(&(a.privado, &b.nombre)));
    (grupos, total)
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn fila(pid: u32, creado: u64, nombre: &str, mb: u64) -> Fila {
        Fila {
            pid,
            creado,
            nombre: nombre.into(),
            privado: mb * MB,
            ..Fila::default()
        }
    }

    /// Lo que se diría en cada minuto si el proceso midiera `mb(minuto)`.
    fn corre(minutos: u64, mb: impl Fn(u64) -> u64) -> Vec<Vec<Crece>> {
        let mut vigia = Vigia::default();
        (0..minutos)
            .map(|m| {
                vigia.anota(
                    m,
                    &[fila(7, 1, "sospechoso", mb(m)), fila(8, 1, "quieto", 900)],
                );
                vigia.crecen(m)
            })
            .collect()
    }

    #[test]
    fn la_fuga_de_la_noche_del_5_se_nombra_en_la_primera_hora() {
        let dichos = corre(180, |m| 300 + m * 48);
        let primero = dichos.iter().position(|d| !d.is_empty()).unwrap();
        assert!(primero <= 40, "tardó {primero} minutos");
        assert!(dichos[primero..].iter().all(|d| d.len() == 1));
        let ultimo = &dichos[179][0];
        assert_eq!(
            (ultimo.nombre.as_str(), ultimo.quien),
            ("sospechoso", (7, 1))
        );
        assert!((ultimo.gb_por_hora() - 2.8).abs() < 0.1, "{ultimo:?}");
    }

    #[test]
    fn el_que_sube_de_golpe_y_se_queda_deja_de_salir() {
        let dichos = corre(120, |m| if m < 30 { 300 } else { 6_000 });
        assert_eq!(dichos[31][0].a_mb, 6_000);
        assert!(dichos[45..].iter().all(Vec::is_empty));
    }

    #[test]
    fn una_fuga_lenta_se_nombra_en_el_dia() {
        // 0,4 GB por hora: en una hora no se nota, en ocho sí.
        let dichos = corre(1_440, |m| 200 + m * 7);
        assert!(dichos[200].is_empty());
        assert_eq!(dichos[1_439].len(), 1);
    }

    #[test]
    fn otro_proceso_con_el_mismo_pid_empieza_de_cero() {
        let mut vigia = Vigia::default();
        for m in 0..30 {
            vigia.anota(m, &[fila(7, 1, "a", 300)]);
        }
        for m in 30..40 {
            vigia.anota(m, &[fila(7, 2, "b", 5_000)]);
        }
        assert!(vigia.crecen(39).is_empty());
        assert_eq!(vigia.procesos.len(), 1);
    }

    #[test]
    fn los_programas_se_suman_y_se_ordenan() {
        let filas = [
            fila(1, 1, "msedge", 100),
            fila(2, 1, "python", 150),
            fila(3, 1, "msedge", 100),
        ];
        let (grupos, total) = por_programa(&filas);
        assert_eq!(total, 350 * MB);
        assert_eq!(
            (grupos[0].nombre.as_str(), grupos[0].procesos),
            ("msedge", 2)
        );
        assert_eq!(grupos[1].privado, 150 * MB);
    }
}
