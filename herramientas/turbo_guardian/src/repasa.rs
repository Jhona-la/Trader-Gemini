//! Vuelve a pasar lo ya grabado por las mismas cuentas que usa el guardián en
//! vivo, para ver qué habría dicho y cuándo. Lee los `memoria_*.csv` del
//! guardián y los `procesos_*.csv` de `vigia_memoria`.

use crate::crecen::Vigia;
use crate::lista::Fila;
use crate::memoria::{Escalon, GB, Nivel, Ritmo};
use std::collections::{BTreeMap, VecDeque};
use std::{fs, io};

/// Minutos desde 1970 de `2026-12-27T18:41:03`, sin zona: sólo importan las
/// diferencias.
fn minuto(fecha: &str) -> Option<u64> {
    let n = |a: usize, b: usize| fecha.get(a..b)?.parse::<i64>().ok();
    let (y, m, d) = (n(0, 4)?, n(5, 7)?, n(8, 10)?);
    // Días desde 1970 en el calendario gregoriano.
    let y = if m <= 2 { y - 1 } else { y };
    let (era, anio) = (y.div_euclid(400), y.rem_euclid(400));
    let dia = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let dias = era * 146_097 + anio * 365 + anio / 4 - anio / 100 + dia - 719_468;
    u64::try_from(dias * 1_440 + n(11, 13)? * 60 + n(14, 16)?).ok()
}

fn gb(texto: &str) -> Option<u64> {
    texto.parse::<f64>().ok().map(|v| (v * GB as f64) as u64)
}

#[derive(Default)]
struct Momento {
    fecha: String,
    limite: Option<u64>,
    libre: Option<u64>,
    ram: Option<u64>,
    filas: Vec<Fila>,
}

pub fn repasa(args: &[String]) -> io::Result<()> {
    let falta = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "--repasa limite techo archivos",
        )
    };
    let mut limite = args.first().and_then(|a| gb(a)).ok_or_else(falta)?;
    let techo = args.get(1).and_then(|a| gb(a)).ok_or_else(falta)?;
    let mut momentos: BTreeMap<u64, Momento> = BTreeMap::new();
    for ruta in &args[2..] {
        for linea in String::from_utf8_lossy(&fs::read(ruta)?).lines() {
            let c: Vec<&str> = linea.split(',').collect();
            let Some(m) = c.first().and_then(|f| minuto(f)) else {
                continue;
            };
            let momento = momentos.entry(m).or_default();
            momento.fecha = c[0].into();
            if c.len() == 10 {
                momento.ram = gb(c[1]);
                momento.libre = gb(c[2]);
            } else if c.len() >= 13 && c[4] != "suma" {
                momento.limite = gb(c[1]);
                momento.libre = momento.libre.or(gb(c[2]));
                momento.filas.push(Fila {
                    pid: c[7].parse().unwrap_or(0),
                    creado: c[8]
                        .bytes()
                        .fold(7, |h: u64, b| h.wrapping_mul(31).wrapping_add(u64::from(b))),
                    nombre: c[6].into(),
                    privado: (c[9].parse::<f64>().unwrap_or(0.0) * (1u64 << 20) as f64) as u64,
                    ..Fila::default()
                });
            }
        }
    }
    let (mut ritmo, mut vigia, mut nivel) = (Ritmo::default(), Vigia::default(), Nivel::Bien);
    let mut escalon = Escalon::default();
    let mut ram_ultimas: VecDeque<u64> = VecDeque::new();
    let mut minutos = [0u32; 4];
    let mut dichos: BTreeMap<String, String> = BTreeMap::new();
    for (&m, momento) in &momentos {
        limite = momento.limite.unwrap_or(limite);
        if !momento.filas.is_empty() {
            vigia.anota(m, &momento.filas);
            let ahora: BTreeMap<String, String> = vigia
                .crecen(m)
                .iter()
                .map(|c| {
                    (
                        format!("{} {}", c.nombre, c.quien.0),
                        format!(
                            "{:.1} -> {:.1} GB en {} min",
                            f64::from(c.de_mb) / 1024.0,
                            f64::from(c.a_mb) / 1024.0,
                            c.minutos
                        ),
                    )
                })
                .collect();
            for (quien, cuanto) in &ahora {
                if !dichos.contains_key(quien) {
                    println!("{} crece {quien}: {cuanto}", momento.fecha);
                }
            }
            dichos = ahora;
        }
        let Some(libre) = momento.libre else { continue };
        let usado = limite.saturating_sub(libre);
        ritmo.anota(m, usado);
        if let Some(ram) = momento.ram {
            ram_ultimas.push_back(ram);
            if ram_ultimas.len() > 3 {
                ram_ultimas.pop_front();
            }
        }
        let mut ram: Vec<u64> = ram_ultimas.iter().copied().collect();
        ram.sort_unstable();
        let ram = ram.get(ram.len() / 2).copied().unwrap_or(u64::MAX);
        let hueco = techo.max(limite).saturating_sub(usado);
        let horas = ritmo.horas(hueco);
        let nuevo = escalon.mira(m, hueco, horas, ram);
        minutos[nuevo as usize] += 1;
        if nuevo != nivel {
            println!(
                "{} {} -> {}: usado {:.1}, hueco {:.1}, ram {:.1}, horas {}",
                momento.fecha,
                nivel.texto(),
                nuevo.texto(),
                usado as f64 / GB as f64,
                hueco as f64 / GB as f64,
                ram.min(99 * GB) as f64 / GB as f64,
                horas.map_or("-".into(), |h| format!("{h:.1}"))
            );
            nivel = nuevo;
        }
    }
    println!("minutos en bien, atento, alto y critico: {minutos:?}");
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn los_minutos_cuadran_con_el_calendario() {
        assert_eq!(minuto("1970-01-01T00:00:00"), Some(0));
        assert_eq!(minuto("2026-12-27T18:41:03"), Some(1_798_396_860 / 60));
        assert_eq!(minuto("2024-03-01T00:00"), Some(1_709_251_200 / 60));
        assert_eq!(minuto("fecha"), None);
    }
}
