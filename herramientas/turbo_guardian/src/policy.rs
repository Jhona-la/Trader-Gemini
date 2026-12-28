//! Quién va primero. Cada proceso tiene un papel, y del papel salen su
//! prioridad de CPU, si puede ir en modo ahorro y qué pasa con su memoria y su
//! disco cuando faltan. Aquí no se toca nada: sólo se decide.

use crate::guion::es_interprete;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Priority {
    Idle,
    BelowNormal,
    Normal,
    AboveNormal,
    High,
}

/// Con qué velocidad lo corre Windows. `System` es que decide él, y entonces a
/// un proceso sin ventana o de prioridad baja lo puede frenar. `Full` y `Eco`
/// se piden a propósito; `Eco` es la frecuencia más baja, siempre.
/// <https://learn.microsoft.com/windows/win32/procthread/quality-of-service>
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Qos {
    System,
    Full,
    Eco,
}

/// Qué páginas se sacrifican primero cuando falta RAM
/// (`MEMORY_PRIORITY_INFORMATION`: 2 y 5).
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum MemoryPriority {
    Low,
    Normal,
}

/// Turno en el disco (`IO_PRIORITY_HINT`: 0, 1 y 2). Los hijos lo heredan.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum IoPriority {
    VeryLow,
    Low,
    Normal,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Launcher {
    Other,
    CaptureSupervisor,
    BackupRecorder,
    Dispatcher,
    MemoryGuardian,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum Role {
    /// Graba lo que no vuelve: el mercado y la cuenta.
    Records,
    /// Decide operaciones.
    Decides,
    /// Calcula, entrena o compila, lo lance quien lo lance.
    Computes,
    /// La ventana de un agente y lo que la sostiene. Su trabajo de verdad
    /// está en la nube o en los procesos que lanza.
    Agent,
    /// Puede esperar: compresores y visores de disco.
    Background,
    /// Lo demás: el escritorio, los navegadores, Windows.
    Rest,
}

impl Role {
    pub const ALL: [Role; 6] = [
        Role::Records,
        Role::Decides,
        Role::Computes,
        Role::Agent,
        Role::Background,
        Role::Rest,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Role::Records => "graba",
            Role::Decides => "decide",
            Role::Computes => "calcula",
            Role::Agent => "agentes",
            Role::Background => "fondo",
            Role::Rest => "resto",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Process {
    pub pid: u32,
    pub parent: u32,
    pub name: String,
    pub created: u64,
    pub launcher: Launcher,
    /// De esta sesión de Windows. A los demás no se les toca.
    pub local: bool,
    /// Su ejecutable está dentro de las carpetas del proyecto.
    pub ours: bool,
    /// Núcleos que usó desde la vuelta anterior.
    pub cores: f32,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct Decision {
    pub pid: u32,
    pub role: Role,
    pub priority: Option<Priority>,
    pub qos: Option<Qos>,
    pub memory: Option<MemoryPriority>,
    pub io: Option<IoPriority>,
}

const RECORDS: &[&str] = &[
    "captura_v2",
    "m2_market_capture",
    "graba_bolsa",
    "captura_cuenta",
];
const AGENTS: &[&str] = &[
    "kilo",
    "junie",
    "cline",
    "opencode-cli",
    "opencode",
    "agy",
    "codex",
    "zcode",
    "qoder",
    "antigravity",
    "freebuff",
    "trae",
    "language_server",
    "antigravity-manager",
    "workbuddyai-app",
    "chatgpt",
    "devin",
    "kimi code",
    "copilot",
    "codely",
];
const BACKGROUND: &[&str] = &[
    "recompresor",
    "cuida_disco",
    "compactador_frio",
    "wiztree64",
    "wiztree",
    "windirstat",
    "cinta_codec",
    "tgl4",
    "rehacer",
    "tgb",
];
const VIBE: &[&str] = &["vibe", "vibe-app-server", "vibe-acp"];
/// A estos no se les toca, ni a lo que cuelga de ellos.
const EXEMPT: &[&str] = &["claude", "god_engine", "hermes", "turbo_guardian"];
/// Las ventanas en las que corre una consola.
const CONSOLES: &[&str] = &["windowsterminal", "openconsole", "conhost"];

/// Desde cuánta CPU se dice que un proceso está trabajando: un cuarto de
/// núcleo. Por debajo da igual a qué velocidad vaya.
const WORKING: f32 = 0.25;

pub fn is_compiler(name: &str) -> bool {
    matches!(
        name,
        "cargo" | "cargo-nextest" | "rustc" | "rust-lld" | "lld-link" | "link"
    )
}

/// The legacy guardian rounds available GiB to two decimal places before
/// calculating how many extra jobserver tokens to retain.
pub fn tokens_target(free_gib: f64, abundant_gib: f64, min_gib: f64, capacity: u32) -> u32 {
    let free = (free_gib * 100.0).round_ties_even() / 100.0;
    if free >= abundant_gib {
        0
    } else if free <= min_gib {
        capacity
    } else {
        (f64::from(capacity) * (abundant_gib - free) / (abundant_gib - min_gib)).ceil() as u32
    }
}

fn listed(list: &[&str], process: &Process) -> bool {
    list.contains(&process.name.as_str())
}

fn records(process: &Process) -> bool {
    listed(RECORDS, process) || process.launcher == Launcher::CaptureSupervisor
}

fn decides(process: &Process) -> bool {
    process.name.starts_with("cartera_") && process.ours
}

fn is_named_agent(process: &Process) -> bool {
    listed(AGENTS, process) || process.name.starts_with("qodercli")
}

fn exempt(process: &Process) -> bool {
    process.launcher == Launcher::MemoryGuardian || listed(EXEMPT, process)
}

/// Los que tienen sitio propio y no son parte del grupo de quien los lanzó.
fn has_own_place(process: &Process) -> bool {
    records(process)
        || decides(process)
        || listed(BACKGROUND, process)
        || listed(VIBE, process)
        || matches!(
            process.launcher,
            Launcher::BackupRecorder | Launcher::Dispatcher
        )
}

type ByPid<'a> = HashMap<u32, &'a Process>;

fn parent_of<'a>(process: &Process, by_pid: &ByPid<'a>) -> Option<&'a Process> {
    let parent = *by_pid.get(&process.parent)?;
    // Un padre más joven es otro proceso que heredó el PID.
    (parent.local && parent.pid != process.pid && parent.created <= process.created)
        .then_some(parent)
}

pub(crate) fn below_exempt(process: &Process, by_pid: &ByPid) -> bool {
    let mut node = process;
    for _ in 0..by_pid.len() {
        if exempt(node) {
            return true;
        }
        let Some(parent) = parent_of(node, by_pid) else {
            break;
        };
        node = parent;
    }
    false
}

fn console(process: &Process) -> bool {
    listed(CONSOLES, process) || es_interprete(&process.name)
}

/// Si puede ser lo que se está usando: cuelga de la ventana de delante, o esa
/// ventana es una consola y él vive en alguna, que no se sabe cuál es. Del
/// Explorador cuelga todo lo que se abre con un doble clic: ése no cuenta.
pub(crate) fn in_use(process: &Process, front: &Process, by_pid: &ByPid) -> bool {
    let mut node = process;
    for _ in 0..by_pid.len() {
        if node.pid == front.pid && front.name != "explorer" || console(front) && console(node) {
            return true;
        }
        let Some(parent) = parent_of(node, by_pid) else {
            break;
        };
        node = parent;
    }
    false
}

/// Quién está detrás de cada uno de estos procesos: el primer antepasado que no
/// es otra consola ni otro intérprete. Vacío si ya no existe.
pub fn owners<'a>(procs: &'a [Process], of: &[usize]) -> Vec<&'a str> {
    let by_pid: ByPid = procs.iter().map(|p| (p.pid, p)).collect();
    of.iter()
        .map(|&i| {
            let mut node = &procs[i];
            for _ in 0..procs.len() {
                // Aquí también cuentan los de otra sesión: las tareas
                // programadas cuelgan de un `svchost` de Windows.
                let Some(parent) = by_pid
                    .get(&node.parent)
                    .filter(|p| p.pid != node.pid && p.created <= node.created)
                else {
                    break;
                };
                if !es_interprete(&parent.name) && parent.name != "conhost" {
                    return parent.name.as_str();
                }
                node = parent;
            }
            ""
        })
        .collect()
}

/// The dispatcher itself is not a foreground agent. Each of its children is
/// the root of a separate group. A named agent outside that tree groups with
/// its own descendants.
pub(crate) fn agent_group(process: &Process, by_pid: &ByPid) -> Option<u32> {
    if !process.local || exempt(process) || has_own_place(process) {
        return None;
    }
    let mut node = process;
    let mut named_root = is_named_agent(node).then_some(node.pid);
    for _ in 0..by_pid.len() {
        let Some(parent) = parent_of(node, by_pid) else {
            break;
        };
        if exempt(parent) {
            break;
        }
        if parent.launcher == Launcher::Dispatcher {
            return Some(node.pid);
        }
        if has_own_place(parent) {
            break;
        }
        if is_named_agent(parent) {
            named_root = Some(parent.pid);
        }
        node = parent;
    }
    named_root
}

/// El papel de cada proceso, también el de los que no se tocan: con esto se
/// reparte la CPU gastada.
pub fn roles(procs: &[Process]) -> HashMap<u32, Role> {
    let by_pid: ByPid = procs.iter().map(|p| (p.pid, p)).collect();
    procs
        .iter()
        .map(|p| (p.pid, role(p, agent_group(p, &by_pid))))
        .collect()
}

pub(crate) fn role(process: &Process, group: Option<u32>) -> Role {
    if records(process) || process.launcher == Launcher::BackupRecorder {
        Role::Records
    } else if decides(process) || process.name == "god_engine" {
        Role::Decides
    } else if listed(BACKGROUND, process) {
        Role::Background
    } else if is_named_agent(process) {
        Role::Agent
    } else if is_compiler(&process.name) || process.ours {
        Role::Computes
    } else if group.is_none() {
        Role::Rest
    } else if process.cores >= WORKING {
        Role::Computes
    } else {
        Role::Agent
    }
}

/// Lo que se le pide a cada proceso. `foreground` es el de la ventana que se
/// está usando; `None` si no se sabe, y entonces a nadie se le pone el ahorro.
pub fn decisions(procs: &[Process], foreground: Option<u32>) -> Vec<Decision> {
    let by_pid: ByPid = procs.iter().map(|p| (p.pid, p)).collect();
    let focus = foreground.and_then(|pid| by_pid.get(&pid)).copied();
    let focus_group = focus.and_then(|p| agent_group(p, &by_pid));
    procs
        .iter()
        .filter(|p| p.local)
        .filter_map(|p| {
            let group = agent_group(p, &by_pid);
            let role = role(p, group);
            // Lo que graba y lo que decide va primero cuelgue de quien cuelgue.
            if !matches!(role, Role::Records | Role::Decides) && below_exempt(p, &by_pid)
                || exempt(p)
            {
                return None;
            }
            let in_front =
                focus.is_some_and(|f| f.pid == p.pid) || (group.is_some() && group == focus_group);
            let decision = target(p, role, group, focus.map(|_| in_front));
            (decision.priority.is_some()
                || decision.qos.is_some()
                || decision.memory.is_some()
                || decision.io.is_some())
            .then_some(decision)
        })
        .collect()
}

fn target(p: &Process, role: Role, group: Option<u32>, in_front: Option<bool>) -> Decision {
    let mut d = Decision {
        pid: p.pid,
        role,
        priority: None,
        qos: None,
        memory: None,
        io: None,
    };
    match role {
        Role::Records | Role::Decides => {
            // La grabación no se repite; una decisión sí puede esperar a que
            // ella escriba, y a nadie más.
            d.priority = Some(if records(p) {
                Priority::High
            } else {
                Priority::AboveNormal
            });
            d.qos = Some(Qos::Full);
            d.memory = Some(MemoryPriority::Normal);
            d.io = Some(IoPriority::Normal);
        }
        Role::Computes => {
            // Detrás de lo que se está usando, pero a toda velocidad y sin que
            // le quiten la memoria. Con poca CPU no hay nada que acelerar.
            d.priority = group.map(|_| Priority::BelowNormal);
            if p.cores >= WORKING {
                d.qos = Some(Qos::Full);
                d.memory = Some(MemoryPriority::Normal);
                d.io = Some(IoPriority::Normal);
            }
        }
        Role::Agent => {
            d.priority = Some(Priority::BelowNormal);
            // El ahorro es para las ventanas; lo que lanzan puede ponerse a
            // calcular en cualquier momento.
            if is_named_agent(p)
                && let Some(in_front) = in_front
            {
                (d.qos, d.memory, d.io) = if in_front {
                    (
                        Some(Qos::Full),
                        Some(MemoryPriority::Normal),
                        Some(IoPriority::Normal),
                    )
                } else {
                    (
                        Some(Qos::Eco),
                        Some(MemoryPriority::Low),
                        Some(IoPriority::Low),
                    )
                };
            }
        }
        Role::Background if in_front == Some(true) => {
            d.priority = Some(Priority::Normal);
            d.qos = Some(Qos::Full);
            d.io = Some(IoPriority::Normal);
        }
        Role::Background => {
            d.priority = Some(Priority::Idle);
            d.qos = Some(Qos::Eco);
            d.memory = Some(MemoryPriority::Low);
            d.io = Some(IoPriority::VeryLow);
        }
        Role::Rest => {
            if listed(VIBE, p) || p.launcher == Launcher::Dispatcher {
                d.priority = Some(Priority::Normal);
            }
        }
    }
    d
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn process(pid: u32, parent: u32, name: &str) -> Process {
        Process {
            pid,
            parent,
            name: name.into(),
            created: u64::from(pid),
            launcher: Launcher::Other,
            local: true,
            ours: false,
            cores: 0.0,
        }
    }

    fn working(pid: u32, parent: u32, name: &str) -> Process {
        Process {
            cores: 1.0,
            ..process(pid, parent, name)
        }
    }

    fn script(pid: u32, parent: u32, launcher: Launcher) -> Process {
        Process {
            launcher,
            ..process(pid, parent, "powershell")
        }
    }

    fn decision(result: &[Decision], pid: u32) -> Decision {
        *result.iter().find(|d| d.pid == pid).unwrap()
    }

    fn touched(result: &[Decision], pid: u32) -> bool {
        result.iter().any(|d| d.pid == pid)
    }

    const FIRST: (Option<Qos>, Option<MemoryPriority>, Option<IoPriority>) = (
        Some(Qos::Full),
        Some(MemoryPriority::Normal),
        Some(IoPriority::Normal),
    );

    fn rest_of(d: Decision) -> (Option<Qos>, Option<MemoryPriority>, Option<IoPriority>) {
        (d.qos, d.memory, d.io)
    }

    #[test]
    fn claude_hermes_and_the_engine_are_exempt_with_what_hangs_from_them() {
        let procs = [
            process(1, 0, "codex"),
            process(2, 1, "hermes"),
            working(3, 2, "python"),
            process(4, 0, "claude"),
            working(5, 4, "rustc"),
            process(6, 0, "god_engine"),
            process(7, 0, "explorer"),
        ];
        let result = decisions(&procs, Some(7));
        assert_eq!(result.len(), 1);
        assert!(touched(&result, 1));
        // Pero se sabe en qué se va la CPU.
        let roles = roles(&procs);
        assert_eq!(roles[&5], Role::Computes);
        assert_eq!(roles[&6], Role::Decides);
        assert_eq!(roles[&7], Role::Rest);
    }

    #[test]
    fn recording_goes_first_whoever_launched_it() {
        // Si un agente la relanza hereda su prioridad y su disco lento: hay
        // que devolverle lo suyo. Y da igual qué ventana esté delante.
        for foreground in [Some(9), Some(2), None] {
            let procs = [
                process(1, 0, "codex"),
                process(2, 1, "captura_v2"),
                script(3, 0, Launcher::CaptureSupervisor),
                process(4, 3, "graba_bolsa"),
                process(5, 0, "claude"),
                process(6, 5, "captura_cuenta"),
                process(9, 0, "explorer"),
            ];
            let result = decisions(&procs, foreground);
            for pid in [2, 3, 4, 6] {
                let d = decision(&result, pid);
                assert_eq!(d.priority, Some(Priority::High), "pid {pid}");
                assert_eq!(rest_of(d), FIRST, "pid {pid}");
            }
        }
    }

    #[test]
    fn the_portfolio_decides_right_behind_the_recording_and_never_in_eco() {
        let mut portfolio = process(2, 1, "cartera_seis");
        portfolio.ours = true;
        let mut stranger = process(3, 0, "cartera_digital");
        stranger.ours = false;
        let procs = [process(1, 0, "codex"), portfolio, stranger];
        let result = decisions(&procs, Some(1));
        let d = decision(&result, 2);
        assert_eq!(d.priority, Some(Priority::AboveNormal));
        assert_eq!(rest_of(d), FIRST);
        assert!(!touched(&result, 3), "sólo la del proyecto");
    }

    #[test]
    fn what_an_agent_launches_to_compute_is_never_slowed_down() {
        // La v1 ponía en ahorro los python y los rustc de cualquier agente que
        // no estuviera delante: justo los cálculos y las compilaciones.
        let procs = [
            process(1, 0, "codex"),
            process(2, 1, "pwsh"),
            working(3, 2, "python"),
            working(4, 2, "rustc"),
            process(5, 2, "conhost"),
            process(6, 0, "explorer"),
        ];
        let result = decisions(&procs, Some(6));
        for pid in [3, 4] {
            let d = decision(&result, pid);
            assert_eq!(d.role, Role::Computes);
            assert_eq!(d.priority, Some(Priority::BelowNormal));
            assert_eq!(rest_of(d), FIRST);
        }
        for pid in [2, 5] {
            let d = decision(&result, pid);
            assert_eq!(d.priority, Some(Priority::BelowNormal));
            assert_eq!(rest_of(d), (None, None, None), "pid {pid}");
        }
        assert_eq!(decision(&result, 1).qos, Some(Qos::Eco));
    }

    #[test]
    fn our_programs_outside_an_agent_keep_the_priority_they_were_given() {
        let mut lot = working(1, 0, "motor_lote");
        lot.ours = true;
        let mut idle = process(2, 0, "tablero_vivo");
        idle.ours = true;
        let result = decisions(&[lot, idle, working(3, 0, "cargo")], None);
        for pid in [1, 3] {
            assert_eq!(decision(&result, pid).priority, None);
            assert_eq!(rest_of(decision(&result, pid)), FIRST);
        }
        assert!(!touched(&result, 2), "parado no hay nada que acelerar");
    }

    #[test]
    fn an_agent_window_saves_energy_only_while_nobody_looks_at_it() {
        let procs = [
            script(1, 0, Launcher::Dispatcher),
            process(2, 1, "cmd"),
            process(3, 2, "codex"),
            process(4, 3, "node"),
            process(6, 1, "qodercli-helper"),
            process(8, 0, "explorer"),
        ];
        let eco = (
            Some(Qos::Eco),
            Some(MemoryPriority::Low),
            Some(IoPriority::Low),
        );
        // La ventana es de un hijo: cuenta todo su grupo.
        let focused = decisions(&procs, Some(4));
        assert_eq!(rest_of(decision(&focused, 3)), FIRST);
        assert_eq!(rest_of(decision(&focused, 6)), eco);
        let other = decisions(&procs, Some(6));
        assert_eq!(rest_of(decision(&other, 3)), eco);
        assert_eq!(rest_of(decision(&other, 6)), FIRST);
        let desktop = decisions(&procs, Some(8));
        assert_eq!(rest_of(decision(&desktop, 3)), eco);
        assert_eq!(rest_of(decision(&desktop, 6)), eco);
        assert_eq!(decision(&desktop, 1).priority, Some(Priority::Normal));
        // Sin saber cuál está delante no se arriesga.
        for unknown in [None, Some(9_000)] {
            let result = decisions(&procs, unknown);
            assert!(result.iter().all(|d| d.qos != Some(Qos::Eco)));
        }
    }

    #[test]
    fn the_owner_is_whoever_is_behind_the_consoles() {
        let mut host = process(2, 1, "svchost");
        host.local = false;
        let procs = [
            process(1, 0, "services"),
            host,
            process(3, 2, "wscript"),
            process(4, 3, "cmd"),
            process(5, 4, "powershell"),
            process(10, 0, "claude"),
            process(11, 10, "bash"),
            process(12, 11, "python"),
            // Su padre ya no existe, o el PID es ahora de otro más joven.
            process(20, 19, "python"),
            Process {
                created: 5,
                ..process(21, 12, "python")
            },
        ];
        let all: Vec<usize> = (0..procs.len()).collect();
        assert_eq!(
            owners(&procs, &all),
            [
                "", "services", "svchost", "svchost", "svchost", "", "claude", "claude", "", ""
            ]
        );
    }

    #[test]
    fn compressors_and_disk_viewers_wait_unless_they_are_in_front() {
        let mut sup = script(1, 0, Launcher::CaptureSupervisor);
        sup.created = 1;
        let procs = [
            sup,
            process(2, 1, "recompresor"),
            working(3, 1, "cuida_disco"),
            process(4, 0, "wiztree64"),
            // Es del proyecto y trabaja sin parar, pero puede esperar.
            Process {
                ours: true,
                ..working(5, 0, "compactador_frio")
            },
        ];
        let result = decisions(&procs, Some(4));
        for pid in [2, 3, 5] {
            let d = decision(&result, pid);
            assert_eq!(
                (d.role, d.priority),
                (Role::Background, Some(Priority::Idle))
            );
            assert_eq!(d.qos, Some(Qos::Eco));
            assert_eq!(d.io, Some(IoPriority::VeryLow));
        }
        assert_eq!(decision(&result, 4).priority, Some(Priority::Normal));
        assert_eq!(decision(&result, 4).qos, Some(Qos::Full));
    }

    #[test]
    fn a_reused_parent_pid_or_another_session_is_not_the_family() {
        let mut agent = process(4, 0, "opencode");
        agent.created = 10;
        let older = process(3, 4, "node");
        let mut foreign = process(12, 4, "kilo");
        foreign.local = false;
        let detached = process(14, 0, "python");
        let child = process(15, 4, "node");
        let result = decisions(&[agent, older, foreign, detached, child], Some(4));
        assert!(![3, 12, 14].iter().any(|&pid| touched(&result, pid)));
        assert!(touched(&result, 15));
    }

    #[test]
    fn the_legacy_guardian_and_its_descendants_are_left_unmodified() {
        let procs = [
            process(1, 0, "codex"),
            script(2, 1, Launcher::MemoryGuardian),
            working(3, 2, "cmd"),
        ];
        let result = decisions(&procs, Some(1));
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].pid, 1);
    }

    #[test]
    fn token_curve_matches_guardian_and_uses_reported_ram() {
        for (available, held) in [
            (8.0, 0),
            (6.0, 0),
            (5.996, 0),
            (5.994, 1),
            (4.0, 4),
            (2.5, 6),
            (2.0, 6),
        ] {
            assert_eq!(
                tokens_target(available, 6.0, 2.5, 6),
                held,
                "at {available}"
            );
        }
        assert_eq!(tokens_target(4.0, 8.0, 4.0, 2), 2);
        assert_eq!(tokens_target(7.0, 8.0, 4.0, 2), 1);
    }

    #[test]
    fn compiler_inventory_includes_cargo_rustc_and_linkers() {
        for compiler in [
            "cargo",
            "cargo-nextest",
            "rustc",
            "rust-lld",
            "lld-link",
            "link",
        ] {
            assert!(is_compiler(compiler));
        }
        assert!(!is_compiler("python"));
    }
}
