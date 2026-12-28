//! Qué se hace antes de que falte memoria, y a quién se cierra si de verdad se
//! acaba.

use crate::crecen::Crece;
use crate::lista::Fila;
use crate::memoria::GB;
use crate::policy::{Process, Role, agent_group, below_exempt, in_use, role};
use std::collections::HashMap;
use std::time::Duration;

/// Con menos de esto por pedir, el siguiente programa que pida tendrá que
/// esperar a que Windows agrande el archivo de paginación, y mientras tanto a
/// cualquiera le puede fallar. Microsoft lo reconoce:
/// <https://learn.microsoft.com/troubleshoot/windows-client/performance/slow-page-file-growth-memory-allocation-errors>
const JUSTO: u64 = 3 * GB / 2;
/// Lo que se le pide de golpe para que lo agrande antes de que haga falta.
pub const EMPUJON: u64 = 3 * GB;

/// Si toca pedirle a Windows que agrande ya. `hueco_ya` es lo que queda hasta
/// el límite de ahora; `hueco`, hasta el techo. `hace` es cuánto va desde el
/// último empujón y si salió bien.
pub fn toca_empujar(hueco_ya: u64, hueco: u64, hace: Option<(Duration, bool)>) -> bool {
    let descanso = |bien| Duration::from_secs(if bien { 60 } else { 900 });
    hueco_ya < JUSTO
        && hueco.saturating_sub(hueco_ya) > 2 * EMPUJON
        && hace.is_none_or(|(hace, bien)| hace >= descanso(bien))
}

/// Sólo se pide memoria con los mismos dos permisos que exige el cierre.
pub fn empujar<T>(
    activo: bool,
    cerrar_desbocados: bool,
    pedir: impl FnOnce(usize) -> T,
) -> Option<T> {
    (activo && cerrar_desbocados).then(|| pedir(EMPUJON as usize))
}

/// Con menos de esto hasta el techo ya no hay tiempo de que alguien mire: en
/// cinco minutos lo comprometido llegó a subir casi 9 GB.
pub const SE_ACABA: u64 = 9 * GB;

/// También se comprueba con el proceso ya abierto, justo antes del cierre.
pub fn cierre_vigente(pid: u32, delante: Option<u32>, edad: Duration) -> bool {
    edad <= Duration::from_secs(10) && delante.is_some_and(|foco| foco != 0 && foco != pid)
}

/// A quién se cierra cuando la memoria se acaba de verdad: al que más rápido
/// crece, si pasa de 3 GB y es la ventana o el ayudante de un agente o un
/// programa de fondo. Nunca lo que graba, decide o calcula, ni lo que se está
/// usando, ni lo que no se sabe qué es: de eso sólo se avisa.
pub fn a_cerrar(
    hueco: u64,
    crecen: &[Crece],
    procesos: &[Process],
    delante: Option<u32>,
    filas: &[Fila],
    edad: Duration,
) -> Option<Crece> {
    if hueco >= SE_ACABA {
        return None;
    }
    let por_pid: HashMap<_, _> = procesos.iter().map(|p| (p.pid, p)).collect();
    let foco = por_pid.get(&delante?).filter(|p| p.local)?;
    let activo = agent_group(foco, &por_pid);
    crecen.iter().find_map(|c| {
        let proceso = *por_pid.get(&c.quien.0)?;
        let grupo = agent_group(proceso, &por_pid);
        if !cierre_vigente(c.quien.0, delante, edad)
            || !proceso.local
            || proceso.created != c.quien.1
            || (grupo.is_some() && grupo == activo)
            || in_use(proceso, foco, &por_pid)
            // Ni los intocables ni lo que cuelga de ellos
            || below_exempt(proceso, &por_pid)
            || !matches!(role(proceso, grupo), Role::Agent | Role::Background)
        {
            return None;
        }
        // El historial da el orden. Sólo la fila actual de esta identidad da el tamaño.
        let fila = filas.iter().find(|f| (f.pid, f.creado) == c.quien)?;
        let a_mb = u32::try_from(fila.privado >> 20).ok()?;
        (a_mb >= 3 * 1024 && a_mb > c.de_mb).then(|| Crece { a_mb, ..c.clone() })
    })
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::policy::tests::process as proceso;

    #[test]
    fn se_empuja_justo_antes_de_que_falte_y_sin_insistir() {
        let (poco, techo) = (GB, 40 * GB);
        assert!(toca_empujar(poco, techo, None));
        assert!(!toca_empujar(2 * GB, techo, None), "todavía hay sitio");
        assert!(!toca_empujar(poco, poco + 6 * GB, None), "ya casi no crece");
        let hace = |s, bien| Some((Duration::from_secs(s), bien));
        assert!(!toca_empujar(poco, techo, hace(59, true)));
        assert!(toca_empujar(poco, techo, hace(60, true)));
        assert!(!toca_empujar(poco, techo, hace(600, false)));
        assert!(toca_empujar(poco, techo, hace(900, false)));
    }

    #[test]
    fn sin_permiso_de_cierre_no_pide_tres_gib() {
        assert!(toca_empujar(GB, 40 * GB, None));
        for (activo, permiso) in [(true, false), (false, true), (false, false)] {
            let pedido = empujar(activo, permiso, |bytes| bytes);
            assert!(pedido.is_none(), "se pidieron 3 GiB sin permiso de cierre");
        }
        assert_eq!(empujar(true, true, |bytes| bytes), Some(3usize << 30));
    }

    fn crece(pid: u32, a_mb: u32) -> Crece {
        Crece {
            quien: (pid, u64::from(pid)),
            nombre: format!("p{pid}"),
            de_mb: 100,
            a_mb,
            minutos: 60,
        }
    }

    fn fila(pid: u32, mb: u32) -> Fila {
        Fila {
            pid,
            creado: u64::from(pid),
            privado: u64::from(mb) << 20,
            ..Fila::default()
        }
    }

    fn candidato(edad: Duration, delante: Option<u32>, filas: &[Fila]) -> Option<Crece> {
        a_cerrar(
            8 * GB,
            &[crece(5, 3300)],
            &[
                proceso(4, 0, "codex"),
                proceso(5, 4, "node"),
                proceso(8, 0, "codex"),
            ],
            delante,
            filas,
            edad,
        )
    }

    #[test]
    fn solo_se_puede_cerrar_el_ayudante_de_otro_grupo() {
        let filas = [fila(5, 3300)];
        let elige = |pid| candidato(Duration::ZERO, Some(pid), &filas).map(|c| c.quien.0);
        assert_eq!(elige(4), None, "el 5 ayuda a la ventana 4");
        assert_eq!(elige(8), Some(5), "el 8 es otro grupo");
        assert_eq!(elige(99), None, "la ventana no figura en la muestra");
    }

    #[test]
    fn lo_que_cuelga_de_un_intocable_no_se_cierra() {
        let filas = [fila(5, 5_000)];
        for (padre, se_cierra) in [("explorer", true), ("claude", false), ("god_engine", false)] {
            let procesos = [
                proceso(4, 0, padre),
                proceso(5, 4, "codex"),
                proceso(10, 0, "explorer"),
            ];
            let crecen = [crece(5, 5_000)];
            let c = a_cerrar(8 * GB, &crecen, &procesos, Some(10), &filas, Duration::ZERO);
            assert_eq!(c.is_some(), se_cierra, "{padre}");
        }
    }

    /// El caso que debe fallar: se cierra el codex en el que se está
    /// escribiendo, porque la ventana es de la terminal y no suya.
    #[test]
    fn lo_que_se_usa_desde_una_terminal_o_un_editor_no_se_cierra() {
        let filas = [fila(12, 5_000)];
        let elige = |delante, procesos: &[Process]| {
            let crecen = [crece(12, 5_000)];
            a_cerrar(8 * GB, &crecen, procesos, Some(delante), &filas, Duration::ZERO).is_some()
        };
        for ventana in ["windowsterminal", "code", "pwsh"] {
            let cuelga = [
                proceso(10, 3, ventana),
                proceso(11, 10, "pwsh"),
                proceso(12, 11, "codex"),
            ];
            assert!(!elige(10, &cuelga), "{ventana}");
        }
        // Abierta desde el Explorador, la consola no cuelga de la terminal que la enseña
        let suelta = |padre| {
            [
                proceso(3, 0, "explorer"),
                proceso(4, 3, "pwsh"),
                proceso(10, 3, "windowsterminal"),
                proceso(12, padre, "codex"),
            ]
        };
        assert!(!elige(10, &suelta(4)));
        assert!(elige(10, &suelta(3)), "tiene su propia ventana");
        // Con el escritorio delante no se está usando ninguna
        assert!(elige(3, &suelta(4)) && elige(3, &suelta(3)));
    }

    #[test]
    fn una_muestra_de_mas_de_diez_segundos_no_cierra_nada() {
        let limite = Duration::from_secs(10);
        let filas = [fila(5, 3072)];
        assert_eq!(candidato(limite, Some(8), &filas).unwrap().a_mb, 3072);
        assert!(
            candidato(limite + Duration::from_nanos(1), Some(8), &filas).is_none(),
            "se autorizó el cierre con una muestra de más de 10 segundos"
        );
    }

    #[test]
    fn sin_ventana_conocida_no_cierra_nada() {
        let filas = [fila(5, 3300)];
        for foco in [None, Some(0), Some(5)] {
            assert!(
                candidato(Duration::ZERO, foco, &filas).is_none(),
                "se autorizó el cierre sin descartar la ventana activa"
            );
        }
        assert!(candidato(Duration::ZERO, Some(8), &filas).is_some());
    }

    #[test]
    fn un_pico_anterior_no_sustituye_a_la_medida_actual() {
        let elige = |filas: &[Fila]| candidato(Duration::ZERO, Some(8), filas);
        assert!(
            elige(&[fila(5, 900)]).is_none(),
            "se usó el pico de 3300 MiB"
        );
        assert!(elige(&[]).is_none());
        assert!(
            elige(&[Fila {
                creado: 2,
                ..fila(5, 3300)
            }])
            .is_none()
        );
    }

    #[test]
    fn solo_se_cierra_lo_que_no_hace_falta_y_solo_al_final() {
        let procesos = [
            proceso(1, 0, "captura_v2"),
            proceso(2, 0, "god_engine"),
            proceso(3, 0, "rustc"),
            proceso(4, 0, "explorer"),
            proceso(5, 0, "codex"),
            proceso(6, 0, "recompresor"),
            proceso(7, 0, "codex"),
            proceso(10, 0, "explorer"),
        ];
        let todos: Vec<Crece> = (1..=8).map(|pid| crece(pid, 5_000)).collect();
        let elige = |hueco, crecen: &[Crece], delante| {
            let filas: Vec<_> = crecen.iter().map(|c| fila(c.quien.0, c.a_mb)).collect();
            a_cerrar(hueco, crecen, &procesos, delante, &filas, Duration::ZERO).map(|c| c.quien.0)
        };
        assert_eq!(elige(9 * GB, &todos, Some(10)), None, "queda sitio");
        assert_eq!(elige(8 * GB, &todos, Some(10)), Some(5));
        assert_eq!(elige(8 * GB, &todos, Some(5)), Some(6), "está delante");
        assert_eq!(elige(0, &todos[..4], Some(10)), None);
        assert_eq!(
            elige(0, &[crece(9, 5_000)], Some(10)),
            None,
            "no se sabe qué es"
        );
        assert_eq!(
            elige(0, &[crece(7, 3_071)], Some(10)),
            None,
            "no es el que llena"
        );
    }
}
