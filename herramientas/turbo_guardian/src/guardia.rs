//! La vuelta del guardián: cada cinco segundos mira toda la máquina, pone a
//! cada proceso en su sitio y apunta lo que pasa.

use crate::config::{Config, Rutas};
use crate::crecen::{Crece, Quien, Vigia, por_programa};
use crate::desborde;
use crate::guion;
use crate::informe::{COLUMNAS, Gasta, Guion, Informe, Uso, coma, gb};
use crate::lista::Fila;
use crate::memoria::{Escalon, GB, Nivel, Ritmo};
use crate::nacen::{self, Nace};
use crate::policy::{self, Decision, Launcher, Priority, Process, Qos, Role};
use crate::pool::Pool;
use crate::sonda::{self, Medido, Sonda};
use crate::telemetry::{Compilation, Events, GIB, Peaks, csv, fecha, json_text, replace_json};
use crate::windows::{self, Lister, Machine, Settings, Target};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{fmt, fs, io, thread};
use windows_sys::Win32::System::Registry::HKEY_CURRENT_USER;

const LEGACY_COLUMNS: &str = "fecha,ram_libre_gib,compromiso_libre_gib,cargo,rustc,rustc_total_gib,rustc_mayor_gib,enlazadores,fichas_retenidas,fichas_max";
/// Mientras exista este archivo en su carpeta, el guardián no corre.
const PARAR: &str = "PARAR_GUARDIAN.txt";
/// Vueltas seguidas con error antes de salir para que lo vuelvan a abrir.
const FALLOS_SEGUIDOS: u32 = 24;
/// Cada cuánto se vuelve a mirar si un proceso sigue como se le puso.
const REPASO: Duration = Duration::from_secs(60);

pub struct Opciones {
    pub activo: bool,
    pub duracion: Option<Duration>,
    pub salida: Option<PathBuf>,
}

/// Lo que se supo de un proceso al verlo por primera vez.
#[derive(Clone)]
struct Ficha {
    launcher: Launcher,
    ours: bool,
    guion: Option<Rc<str>>,
}

/// Con qué nombre se cuenta lo que gasta un proceso.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Firma {
    nombre: String,
    guion: Option<Rc<str>>,
    de: String,
}

/// Lo último que se le pidió a un proceso.
struct Puesto {
    quiere: Decision,
    mirado: Instant,
    /// Lo que respondió Windows si algo no se pudo.
    fallo: String,
    /// No se deja: es de otro usuario o va como administrador.
    no_se_deja: bool,
}

/// Procesador por programa y papel, en centenas de nanosegundos.
type Gastado = HashMap<(Firma, Role), u64>;

/// Lo que se va sumando para la línea de cada minuto.
#[derive(Default)]
struct Minuto {
    papeles: [u64; 6],
    programas: Gastado,
    ocupado: u64,
    total: u64,
    del_disco: [u32; 6],
}

struct Guardia {
    config: Config,
    activo: bool,
    salida: PathBuf,
    vista: PathBuf,
    nuestras: Vec<String>,
    sesion: u32,
    inicio: Instant,
    eventos: Events,
    lister: Lister,
    fichas: HashMap<Target, Ficha>,
    /// CPU y páginas traídas del disco, por proceso, en la vuelta anterior.
    antes: HashMap<Target, (u64, u32)>,
    cpu_antes: (u64, u64),
    vuelta_antes: Instant,
    puestos: HashMap<Target, Puesto>,
    no_se_dejan: HashSet<String>,
    // Fichas de compilación, igual que en la v1.
    pool: Option<Pool>,
    objetivo: u32,
    parado_desde: Option<Instant>,
    recuperado: bool,
    agentes_usan_pool: bool,
    picos: Peaks,
    picos_escritos: Instant,
    // Memoria.
    ram_ultimas: VecDeque<u64>,
    ritmo: Ritmo,
    horas: Option<f64>,
    vigia: Vigia,
    crecen: Vec<Crece>,
    // Inicio de la vuelta que midió el crecimiento, antes de consultar Windows.
    crecen_de: Instant,
    escalon: Escalon,
    nivel: Nivel,
    empuje: Arc<Empuje>,
    cerrado: Option<Instant>,
    aviso_cerrar: Option<Instant>,
    // Lo de cada minuto.
    minuto: u64,
    va: Minuto,
    /// `None` hasta que acaba el primer minuto entero.
    uso: Option<Uso>,
    gastan: Vec<Gasta>,
    /// Lo mismo desde la última vez que se apuntó, y el total de la máquina.
    diez: (Gastado, u64),
    guiones: Vec<Guion>,
    cuna: Option<nacen::Vigia>,
    nacen: Vec<Nace>,
    del_disco: (u32, u32),
    paginas_antes: Option<((u32, u32), Instant)>,
    paginas: Option<(f64, f64)>,
    sonda: Option<Sonda>,
    medido: Medido,
    hecho: VecDeque<String>,
    vista_escrita: Option<Instant>,
}

pub fn corre(opciones: Opciones) -> io::Result<()> {
    let rutas = Rutas::leer()?;
    let pc = rutas.control;
    let config = Config::read(&pc.join("guardian_config.json"))?;
    let activo = opciones.activo;
    let salida = opciones.salida.unwrap_or_else(|| {
        if activo {
            pc.join("guardian")
        } else {
            pc.join("guardian").join("sombra")
        }
    });
    // En sombra no se pisa lo que enseña el tablero.
    let vista = if activo { rutas.vista } else { salida.clone() };
    fs::create_dir_all(&salida)?;
    let nuestras = [rutas.proyecto, pc]
        .iter()
        .map(|c| {
            let ruta = c.to_string_lossy().replace('/', "\\").to_lowercase();
            format!("{}\\", ruta.trim_end_matches('\\'))
        })
        .collect();
    let pool = activo
        .then(|| Pool::new(&config.pool, config.capacity))
        .transpose()?;
    let mut eventos = Events::new(&salida)?;
    let modo = if activo { "activo" } else { "sombra" };
    eventos.log(format_args!(
        "inicio v3 modo={modo} pid={} pool={} fichas={} intervalo_s={} cerrar_desbocados={}",
        std::process::id(),
        config.pool,
        config.capacity,
        config.interval.as_secs(),
        config.close_runaways,
    ))?;
    if activo {
        for (que, hecho) in [
            ("prioridad alta", windows::go_first()),
            ("RAM propia", windows::hold_ram()),
        ] {
            if let Err(error) = hecho {
                eventos.log(format_args!("sigo sin {que}: {error}"))?;
            }
        }
    }
    windows::keep_reserve();
    let sonda = match sonda::enciende() {
        Ok(sonda) => Some(sonda),
        Err(error) => {
            eventos.log(format_args!("sin medir esperas: {error}"))?;
            None
        }
    };
    let ahora = Instant::now();
    let picos = Peaks::read(&salida.join("resumen.json"));
    let agentes_usan_pool = agents_use_pool(&config.pool);
    let intervalo = config.interval;
    let cerrar_desbocados = config.close_runaways;
    let mut guardia = Guardia {
        config,
        activo,
        vista,
        nuestras,
        sesion: windows::own_session()?,
        inicio: ahora,
        eventos,
        lister: Lister::default(),
        fichas: HashMap::new(),
        antes: HashMap::new(),
        cpu_antes: windows::cpu_times()?,
        vuelta_antes: ahora,
        puestos: HashMap::new(),
        no_se_dejan: HashSet::new(),
        pool,
        objetivo: 0,
        parado_desde: None,
        recuperado: false,
        agentes_usan_pool,
        picos,
        picos_escritos: ahora,
        ram_ultimas: VecDeque::new(),
        ritmo: Ritmo::default(),
        horas: None,
        vigia: Vigia::default(),
        crecen: Vec::new(),
        crecen_de: ahora,
        escalon: Escalon::default(),
        nivel: Nivel::Bien,
        empuje: Empuje::enciende(activo, cerrar_desbocados)?,
        cerrado: None,
        aviso_cerrar: None,
        minuto: 0,
        va: Minuto::default(),
        uso: None,
        gastan: Vec::new(),
        diez: Default::default(),
        guiones: Vec::new(),
        cuna: nacen::Vigia::enciende().ok(),
        nacen: Vec::new(),
        del_disco: (0, 0),
        paginas_antes: None,
        paginas: None,
        sonda,
        medido: Medido::default(),
        hecho: VecDeque::new(),
        vista_escrita: None,
        salida,
    };
    let hasta = opciones.duracion.map(|d| ahora + d);
    let mut fallos = 0;
    let motivo = loop {
        let empieza = Instant::now();
        if hasta.is_some_and(|fin| empieza >= fin) {
            break "se acabó el tiempo pedido";
        }
        if guardia.salida.join(PARAR).exists() {
            break "existe PARAR_GUARDIAN.txt";
        }
        match guardia.vuelta() {
            Ok(()) => fallos = 0,
            Err(error) => {
                fallos += 1;
                // Con la memoria en las últimas cualquier llamada puede
                // fallar, y es cuando más falta hace seguir.
                let _ = guardia.eventos.log(format_args!("vuelta fallida: {error}"));
                if fallos >= FALLOS_SEGUIDOS || error.kind() == io::ErrorKind::AlreadyExists {
                    return Err(error);
                }
            }
        }
        let sigue = empieza + intervalo;
        let sigue = hasta.map_or(sigue, |fin| fin.min(sigue));
        if let Some(pool) = &mut guardia.pool {
            pool.wait_until(guardia.objetivo, sigue)?;
        }
        thread::sleep(sigue.saturating_duration_since(Instant::now()));
    };
    guardia.despedida(motivo)
}

fn agents_use_pool(pool: &str) -> bool {
    windows::registry_text(HKEY_CURRENT_USER, "Environment", "CARGO_MAKEFLAGS")
        .is_some_and(|flags| flags.to_lowercase().contains(&pool.to_lowercase()))
}

fn rounded_gib(bytes: u64) -> f64 {
    (bytes as f64 / GIB * 100.0).round_ties_even() / 100.0
}

fn blanco(fila: &Fila) -> Target {
    Target {
        pid: fila.pid,
        created: fila.creado,
    }
}

impl Guardia {
    fn vuelta(&mut self) -> io::Result<()> {
        let ahora = Instant::now();
        let maquina = windows::machine()?;
        let filas = self.lister.list()?;
        let procesos = self.procesos(&filas, ahora)?;
        if self.activo
            && procesos
                .iter()
                .any(|p| p.launcher == Launcher::MemoryGuardian)
        {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "hay un guardián PowerShell: le dejo el sitio",
            ));
        }
        let delante = windows::foreground_pid();
        let decisiones = policy::decisions(&procesos, delante);
        let creados: HashMap<u32, &Process> = procesos.iter().map(|p| (p.pid, p)).collect();
        for d in decisiones {
            if let Some(p) = creados.get(&d.pid) {
                self.aplica(p, d, ahora)?;
            }
        }
        let vivos = &self.antes;
        self.puestos.retain(|t, _| vivos.contains_key(t));

        self.memoria(&maquina, &filas, &procesos, delante, ahora)?;
        self.registro_de_siempre(&maquina, &filas, ahora)?;
        self.tablero(&maquina, &filas, ahora)
    }

    /// Pone papel a cada fila y reparte la CPU gastada desde la otra vuelta.
    fn procesos(&mut self, filas: &[Fila], ahora: Instant) -> io::Result<Vec<Process>> {
        let segundos = (ahora - self.vuelta_antes).as_secs_f64().max(0.001);
        let primera = self.antes.is_empty();
        let mut vistos = HashMap::with_capacity(filas.len());
        let mut gastado = Vec::with_capacity(filas.len());
        let mut procesos = Vec::with_capacity(filas.len());
        for fila in filas {
            let quien = blanco(fila);
            let local = fila.sesion == self.sesion && fila.pid != 0;
            let ficha = if local {
                let nuestras = &self.nuestras;
                &*self.fichas.entry(quien).or_insert_with(|| {
                    let card = windows::card(quien, &fila.nombre);
                    Ficha {
                        launcher: card.launcher.unwrap_or(Launcher::Other),
                        ours: card.path.is_some_and(|p| {
                            let p = p.to_string_lossy().to_lowercase();
                            nuestras.iter().any(|n| p.starts_with(n))
                        }),
                        guion: card.script.map(Rc::from),
                    }
                })
            } else {
                &Ficha {
                    launcher: Launcher::Other,
                    ours: false,
                    guion: None,
                }
            };
            // Lo que gastó antes de que se le viera por primera vez cuenta si
            // nació entre dos vueltas; en la primera no se sabe de cuándo es.
            let (cpu, disco) = match self.antes.get(&quien) {
                Some(&(cpu, disco)) => (cpu, disco),
                None if primera => (fila.cpu, fila.del_disco),
                None => (0, 0),
            };
            let cpu = fila.cpu.saturating_sub(cpu);
            gastado.push((cpu, fila.del_disco.saturating_sub(disco)));
            vistos.insert(quien, (fila.cpu, fila.del_disco));
            procesos.push(Process {
                pid: fila.pid,
                parent: fila.padre,
                name: fila.nombre.clone(),
                created: fila.creado,
                launcher: ficha.launcher,
                local,
                ours: ficha.ours,
                cores: (cpu as f64 / 1e7 / segundos) as f32,
            });
        }
        let papeles = policy::roles(&procesos);
        for (p, &(cpu, disco)) in procesos.iter().zip(&gastado) {
            // El proceso 0 es el tiempo ocioso.
            if p.pid != 0
                && let Some(i) = papeles
                    .get(&p.pid)
                    .and_then(|papel| Role::ALL.iter().position(|r| r == papel))
            {
                self.va.papeles[i] += cpu;
                self.va.del_disco[i] += disco;
            }
        }
        let trabajan: Vec<usize> = (0..procesos.len())
            .filter(|&i| procesos[i].pid != 0 && gastado[i].0 > 0)
            .collect();
        for (i, firma) in self.firmas(&procesos, &trabajan) {
            let papel = papeles.get(&procesos[i].pid).copied().unwrap_or(Role::Rest);
            *self.va.programas.entry((firma, papel)).or_default() += gastado[i].0;
        }
        let (ocupado, total) = windows::cpu_times()?;
        self.va.ocupado += ocupado.saturating_sub(self.cpu_antes.0);
        self.va.total += total.saturating_sub(self.cpu_antes.1);
        self.cpu_antes = (ocupado, total);
        self.vuelta_antes = ahora;
        self.fichas.retain(|t, _| vistos.contains_key(t));
        self.antes = vistos;
        Ok(procesos)
    }

    /// El nombre, el guion y quién está detrás de los procesos `de` la lista.
    fn firmas(&self, procesos: &[Process], de: &[usize]) -> Vec<(usize, Firma)> {
        de.iter()
            .zip(policy::owners(procesos, de))
            .map(|(&i, dueno)| {
                let p = &procesos[i];
                let quien = Target {
                    pid: p.pid,
                    created: p.created,
                };
                let firma = Firma {
                    nombre: p.name.clone(),
                    guion: self.fichas.get(&quien).and_then(|f| f.guion.clone()),
                    de: guion::detras(&p.name, dueno).into(),
                };
                (i, firma)
            })
            .collect()
    }

    /// Compara cómo está un proceso con cómo tiene que estar y cambia lo que
    /// falte. Lo que graba y lo que decide se mira en cada vuelta; el resto,
    /// cuando cambia lo que se le pide y una vez por minuto.
    fn aplica(&mut self, p: &Process, d: Decision, ahora: Instant) -> io::Result<()> {
        let quien = Target {
            pid: p.pid,
            created: p.created,
        };
        let mut fallaba = String::new();
        let importa = matches!(d.role, Role::Records | Role::Decides);
        let antes = self.puestos.remove(&quien);
        if let Some(puesto) = antes {
            let seguido = importa && puesto.fallo.is_empty();
            let igual = puesto.quiere == d && ahora - puesto.mirado < REPASO;
            if puesto.no_se_deja || (igual && !seguido) {
                self.puestos.insert(quien, puesto);
                return Ok(());
            }
            fallaba = puesto.fallo;
        }
        let mut fallo = String::new();
        let mut no_se_deja = false;
        // Si ya no existe no hay nada que poner.
        if let Ok(esta) = windows::settings(quien) {
            let d = respeta(d, &esta);
            let priority = d.priority.filter(|v| esta.priority != Some(*v));
            // Un ayudante que ya va a ratos no se sube a la prioridad de su agente.
            let priority = priority.filter(|v| {
                !(*v == Priority::BelowNormal && esta.priority == Some(Priority::Idle))
            });
            let qos = d.qos.filter(|v| esta.qos != Some(*v));
            let memory = d
                .memory
                .filter(|v| esta.memory != Some(windows::memory_code(*v)));
            let io = d.io.filter(|v| esta.io != Some(windows::io_code(*v)));
            if priority.is_some() || qos.is_some() || memory.is_some() || io.is_some() {
                if self.activo {
                    let pasos = [
                        ("cpu", priority.map(|v| windows::set_priority(quien, v))),
                        ("velocidad", qos.map(|v| windows::set_qos(quien, v))),
                        (
                            "memoria",
                            memory.map(|v| windows::set_memory_priority(quien, v)),
                        ),
                        ("disco", io.map(|v| windows::set_io(quien, v))),
                    ];
                    for (que, hecho) in pasos {
                        if let Some(Err(error)) = hecho {
                            no_se_deja |= error.kind() == io::ErrorKind::PermissionDenied;
                            fallo += &format!(" [{que}: {error}]");
                        }
                    }
                }
                // Lo que no se puede se dice una vez; los que no se dejan son
                // siempre los mismos programas.
                let nuevo = if no_se_deja {
                    self.no_se_dejan.insert(p.name.clone())
                } else {
                    fallo.is_empty() || fallo != fallaba
                };
                if nuevo {
                    self.eventos.log(format_args!(
                        "{} pid={} {} papel={}{}{}{}{}{fallo}",
                        if self.activo { "puesto" } else { "pondría" },
                        p.pid,
                        p.name,
                        d.role.name(),
                        cambio("cpu", esta.priority, priority),
                        cambio("velocidad", esta.qos, qos),
                        cambio("memoria", esta.memory, memory),
                        cambio("disco", esta.io, io),
                    ))?;
                }
            }
        }
        self.puestos.insert(
            quien,
            Puesto {
                quiere: d,
                mirado: ahora,
                fallo,
                no_se_deja,
            },
        );
        Ok(())
    }

    fn memoria(
        &mut self,
        maquina: &Machine,
        filas: &[Fila],
        procesos: &[Process],
        delante: Option<u32>,
        ahora: Instant,
    ) -> io::Result<()> {
        let m = maquina.memory;
        self.empuje.techo.store(m.techo(), Ordering::Relaxed);
        for dicho in self.empuje.dichos() {
            self.apunta(&dicho)?;
        }
        self.ram_ultimas.push_back(m.ram_libre);
        if self.ram_ultimas.len() > 24 {
            self.ram_ultimas.pop_front();
        }
        let mut ram: Vec<u64> = self.ram_ultimas.iter().copied().collect();
        ram.sort_unstable();
        // Con menos de un minuto mirado, un bajón al abrir algo no es un nivel.
        let ram_libre = if ram.len() < 12 {
            u64::MAX
        } else {
            ram[ram.len() / 2]
        };

        let minuto = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() / 60);
        if minuto != self.minuto {
            self.ritmo.anota(minuto, m.usado);
            self.vigia.anota(minuto, filas);
            self.crecen = self.vigia.crecen(minuto);
            self.crecen_de = ahora;
            self.horas = self.ritmo.horas(m.hueco());
        }
        let nivel = self.escalon.mira(minuto, m.hueco(), self.horas, ram_libre);
        if nivel != self.nivel {
            self.eventos.log(format_args!(
                "nivel {} -> {}: usado={:.1} queda_ya={:.1} queda={:.1} ram_libre={:.2} horas={:?} crecen={:?}",
                self.nivel.texto(),
                nivel.texto(),
                m.usado as f64 / GIB,
                m.hueco_ya() as f64 / GIB,
                m.hueco() as f64 / GIB,
                m.ram_libre as f64 / GIB,
                self.horas,
                self.crecen.first(),
            ))?;
            self.nivel = nivel;
            self.vista_escrita = None;
        }
        self.cierra_al_desbocado(m.hueco(), filas, procesos, delante, ahora)?;
        if minuto != self.minuto {
            self.cierra_el_minuto(maquina, filas, procesos, minuto)?;
        }
        Ok(())
    }

    fn cierra_al_desbocado(
        &mut self,
        hueco: u64,
        filas: &[Fila],
        procesos: &[Process],
        delante: Option<u32>,
        ahora: Instant,
    ) -> io::Result<()> {
        if hueco >= desborde::SE_ACABA
            || self.cerrado.is_some_and(|c| ahora - c < REPASO)
            || self.aviso_cerrar.is_some_and(|c| ahora - c < 10 * REPASO)
        {
            return Ok(());
        }
        let papeles = policy::roles(procesos);
        let papel = |(pid, creado): Quien| {
            procesos
                .iter()
                .find(|p| p.pid == pid && p.created == creado && p.local)
                .and_then(|p| papeles.get(&p.pid).copied())
        };
        let Some(c) = desborde::a_cerrar(
            hueco,
            &self.crecen,
            papel,
            delante,
            filas,
            self.crecen_de.elapsed(),
        ) else {
            return Ok(());
        };
        let quien = Target {
            pid: c.quien.0,
            created: c.quien.1,
        };
        let que = format!(
            "{} (pid {}, {} GB, {} más por hora)",
            c.nombre,
            quien.pid,
            coma(f64::from(c.a_mb) / 1024.0, 1),
            coma(c.gb_por_hora(), 1)
        );
        if !(self.activo && self.config.close_runaways) {
            self.aviso_cerrar = Some(ahora);
            return self.apunta(&format!("cerraría {que}, pero no tengo permiso"));
        }
        self.cerrado = Some(ahora);
        match windows::cerrar(quien, self.crecen_de) {
            Ok(()) => self.apunta(&format!("cerré {que}: la memoria se acababa")),
            Err(error) => self.apunta(&format!("no pude cerrar {que}: {error}")),
        }
    }

    /// Lo que se deja escrito al acabar cada minuto.
    fn cierra_el_minuto(
        &mut self,
        maquina: &Machine,
        filas: &[Fila],
        procesos: &[Process],
        minuto: u64,
    ) -> io::Result<()> {
        // El primero está a medias: sólo sirve para empezar a contar.
        let primero = self.minuto == 0;
        self.minuto = minuto;
        let va = std::mem::take(&mut self.va);
        if !primero {
            let tanto = |parte: u64| parte as f64 * 100.0 / va.total.max(1) as f64;
            self.uso = Some(Uso {
                total: tanto(va.ocupado),
                papeles: va.papeles.map(tanto),
            });
            self.gastan = los_que_mas_gastan(&va.programas, va.total);
            for (suyo, cpu) in va.programas {
                *self.diez.0.entry(suyo).or_default() += cpu;
            }
            self.diez.1 += va.total;
            self.del_disco = (va.del_disco[0], va.del_disco[1]);
        }
        let ahora = Instant::now();
        self.paginas = match (self.paginas_antes, maquina.paged) {
            (Some(((leidas, escritas), cuando)), Some((l, e))) => {
                let segundos = (ahora - cuando).as_secs_f64().max(1.0);
                Some((
                    f64::from(l.wrapping_sub(leidas)) / segundos,
                    f64::from(e.wrapping_sub(escritas)) / segundos,
                ))
            }
            _ => None,
        };
        self.paginas_antes = maquina.paged.map(|p| (p, ahora));
        if let Some(sonda) = &self.sonda {
            self.medido = sonda.recoge();
        }
        windows::keep_reserve();
        if primero {
            return Ok(());
        }
        self.guiones = self.los_guiones(filas, procesos);
        let (fecha, dia) = fecha();
        if let Some(nacen) = self.cuna.as_ref().and_then(nacen::Vigia::recoge) {
            for n in &nacen {
                csv(
                    &self.salida.join(format!("nacen_{dia}.csv")),
                    "fecha,programa,guion,de,por_minuto,cpu",
                    format_args!(
                        "{fecha},{},{},{},{:.0},{:.2}",
                        n.nombre.replace(',', " "),
                        n.guion,
                        n.de.replace(',', " "),
                        n.por_minuto,
                        n.cpu
                    ),
                )?;
            }
            self.nacen = nacen;
        }
        let (programas, privado) = por_programa(filas);
        let linea = self
            .informe(maquina, &programas, privado, &fecha, &[])
            .linea();
        csv(
            &self.salida.join(format!("recursos_{dia}.csv")),
            COLUMNAS,
            format_args!("{linea}"),
        )?;
        if minuto.is_multiple_of(10) {
            for g in programas.iter().take(15) {
                csv(
                    &self.salida.join(format!("quien_{dia}.csv")),
                    "fecha,programa,procesos,tiene_gib,en_ram_gib",
                    format_args!(
                        "{fecha},{},{},{:.2},{:.2}",
                        g.nombre.replace(',', " "),
                        g.procesos,
                        g.privado as f64 / GIB,
                        g.en_ram as f64 / GIB
                    ),
                )?;
            }
            for g in &self.guiones {
                csv(
                    &self.salida.join(format!("guiones_{dia}.csv")),
                    "fecha,programa,guion,de,procesos,tiene_gib,en_ram_gib",
                    format_args!(
                        "{fecha},{},{},{},{},{:.2},{:.2}",
                        g.nombre,
                        g.guion,
                        g.de,
                        g.procesos,
                        g.privado as f64 / GIB,
                        g.en_ram as f64 / GIB
                    ),
                )?;
            }
            // Lo de los diez minutos, no sólo lo del último.
            let (gastado, total) = std::mem::take(&mut self.diez);
            for g in los_que_mas_gastan(&gastado, total) {
                csv(
                    &self.salida.join(format!("procesador_{dia}.csv")),
                    "fecha,programa,guion,de,papel,cpu",
                    format_args!(
                        "{fecha},{},{},{},{},{:.1}",
                        g.nombre.replace(',', " "),
                        g.guion,
                        g.de.replace(',', " "),
                        g.papel.name(),
                        g.cpu
                    ),
                )?;
            }
        }
        Ok(())
    }

    /// Las consolas y los intérpretes con más memoria, por el guion que corren.
    fn los_guiones(&self, filas: &[Fila], procesos: &[Process]) -> Vec<Guion> {
        let cuales: Vec<usize> = (0..procesos.len())
            .filter(|&i| guion::es_interprete(&procesos[i].name))
            .collect();
        let mut suman: HashMap<Firma, Guion> = HashMap::new();
        // `procesos` sale de `filas`, en el mismo orden.
        for (i, firma) in self.firmas(procesos, &cuales) {
            let suma = suman.entry(firma).or_default();
            suma.procesos += 1;
            suma.privado += filas[i].privado;
            suma.en_ram += filas[i].en_ram;
        }
        let mut guiones: Vec<Guion> = suman
            .into_iter()
            .map(|(firma, suma)| Guion {
                nombre: firma.nombre,
                guion: firma.guion.as_deref().unwrap_or_default().into(),
                de: firma.de,
                ..suma
            })
            .collect();
        guiones.sort_by_key(|g| std::cmp::Reverse(g.privado));
        guiones.truncate(10);
        guiones
    }

    fn informe<'a>(
        &'a self,
        maquina: &Machine,
        programas: &'a [crate::crecen::Grupo],
        privado: u64,
        fecha: &'a str,
        hecho: &'a [String],
    ) -> Informe<'a> {
        Informe {
            fecha,
            utc_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis()),
            modo: if self.activo { "activo" } else { "sombra" },
            nivel: self.nivel,
            medida: maquina.memory,
            horas: self.horas,
            nucleo: (maquina.kernel_paged, maquina.kernel_fixed),
            uso: self.uso,
            sonda: &self.medido,
            paginas: self.paginas,
            esperan_al_disco: self.del_disco,
            programas,
            privado,
            gastan: &self.gastan,
            guiones: &self.guiones,
            nacen: &self.nacen,
            crecen: &self.crecen,
            hecho,
        }
    }

    /// `vista\memoria.json`, cuatro veces por minuto y al cambiar de nivel.
    fn tablero(&mut self, maquina: &Machine, filas: &[Fila], ahora: Instant) -> io::Result<()> {
        if self
            .vista_escrita
            .is_some_and(|v| ahora - v < Duration::from_secs(14))
        {
            return Ok(());
        }
        let (programas, privado) = por_programa(filas);
        let hecho: Vec<String> = self.hecho.iter().cloned().collect();
        let json = self
            .informe(maquina, &programas, privado, &fecha().0, &hecho)
            .json();
        self.vista_escrita = Some(ahora);
        // Si la carpeta del tablero no está, el guardián sigue a lo suyo.
        if self.vista.is_dir() {
            replace_json(&self.vista.join("memoria.json"), &json)?;
        }
        Ok(())
    }

    /// Lo mismo que escribía la v1, con sus columnas y sus archivos: hay
    /// tableros que lo leen.
    fn registro_de_siempre(
        &mut self,
        maquina: &Machine,
        filas: &[Fila],
        ahora: Instant,
    ) -> io::Result<()> {
        let libre = rounded_gib(maquina.memory.ram_libre);
        let compromiso = rounded_gib(maquina.free_commit);
        self.objetivo = policy::tokens_target(
            libre,
            self.config.abundant,
            self.config.minimum,
            self.config.capacity,
        );
        let compila = Compilation::observe(filas);
        if filas.iter().any(|f| policy::is_compiler(&f.nombre)) {
            self.parado_desde = None;
            self.recuperado = false;
        } else {
            let desde = *self.parado_desde.get_or_insert(ahora);
            if ahora - desde >= self.config.idle && !self.recuperado {
                self.recuperado = true;
                if let Some(pool) = &mut self.pool {
                    let nadie = || {
                        let filas = Lister::default().list()?;
                        Ok(!filas.iter().any(|f| policy::is_compiler(&f.nombre)))
                    };
                    let devueltas = pool.recover_idle(nadie)?;
                    if devueltas > 0 {
                        self.eventos
                            .log(format_args!("fichas perdidas y devueltas: {devueltas}"))?;
                    }
                }
            }
        }
        if let Some(pool) = &mut self.pool {
            pool.adjust(self.objetivo)?;
        }
        let retenidas = self.pool.as_ref().map(Pool::held);
        let (fecha, dia) = fecha();
        csv(
            &self.salida.join(format!("memoria_{dia}.csv")),
            LEGACY_COLUMNS,
            format_args!(
                "{fecha},{libre:.2},{compromiso:.2},{},{},{:.2},{:.2},{},{},{}",
                compila.cargo,
                compila.rustc,
                compila.rustc_sum,
                compila.rustc_max,
                compila.linkers,
                retenidas.map_or_else(String::new, |v| v.to_string()),
                self.config.capacity
            ),
        )?;
        let segundos = self.config.interval.as_secs_f64();
        self.picos
            .update(libre, &compila, libre <= self.config.minimum, segundos);
        if ahora - self.picos_escritos >= REPASO {
            self.picos_escritos = ahora;
            self.agentes_usan_pool = agents_use_pool(&self.config.pool);
            self.picos.write(&self.salida.join("resumen.json"))?;
        }
        replace_json(
            &self.salida.join("estado.json"),
            &format!(
                "{{\"fecha\":{},\"pool\":{},\"agentes_usan_pool\":{},\"fichas_max\":{},\"fichas_retenidas\":{},\"fichas_objetivo\":{},\"ram_libre_gib\":{libre:.2},\"compromiso_libre_gib\":{compromiso:.2},\"cargo\":{},\"rustc\":{},\"rustc_total_gib\":{:.2},\"enlazadores\":{},\"modo\":\"{}\",\"ram_total_gib\":{:.2},\"version\":3,\"pid\":{},\"nivel\":\"{}\"}}\n",
                json_text(&fecha),
                json_text(&self.config.pool),
                self.agentes_usan_pool,
                self.config.capacity,
                retenidas.map_or("null".into(), |v| v.to_string()),
                self.objetivo,
                compila.cargo,
                compila.rustc,
                compila.rustc_sum,
                compila.linkers,
                if self.activo { "activo" } else { "sombra" },
                maquina.memory.ram as f64 / GIB,
                std::process::id(),
                self.nivel.texto(),
            ),
        )
    }

    /// Algo que hizo el guardián y que se enseña en el tablero.
    fn apunta(&mut self, que: &str) -> io::Result<()> {
        let hora = fecha().0;
        self.hecho.push_front(format!("{} {que}", &hora[11..16]));
        self.hecho.truncate(8);
        self.vista_escrita = None;
        self.eventos.log(format_args!("{que}"))
    }

    fn despedida(mut self, motivo: &str) -> io::Result<()> {
        self.picos.write(&self.salida.join("resumen.json"))?;
        let gasto = windows::metrics()?;
        let segundos = self.inicio.elapsed().as_secs_f64();
        let cpu = gasto.cpu_100ns as f64 / 1e7;
        replace_json(
            &self.salida.join("consumo.json"),
            &format!(
                "{{\"modo\":\"{}\",\"pid\":{},\"segundos\":{segundos:.1},\"cpu_segundos\":{cpu:.3},\"working_set_bytes\":{},\"working_set_pico_bytes\":{},\"privados_bytes\":{},\"final\":{}}}\n",
                if self.activo { "activo" } else { "sombra" },
                std::process::id(),
                gasto.working_set,
                gasto.peak_working_set,
                gasto.private_bytes,
                json_text(&fecha().0)
            ),
        )?;
        self.eventos.log(format_args!(
            "fin: {motivo}; {segundos:.0} s, {cpu:.2} s de CPU"
        ))
    }
}

/// Los programas que más procesador gastaron, sumando sus procesos.
fn los_que_mas_gastan(programas: &Gastado, total: u64) -> Vec<Gasta> {
    let mut gastan: Vec<Gasta> = programas
        .iter()
        .map(|((firma, papel), &cpu)| Gasta {
            nombre: firma.nombre.clone(),
            guion: firma.guion.as_deref().unwrap_or_default().into(),
            de: firma.de.clone(),
            papel: *papel,
            cpu: cpu as f64 * 100.0 / total.max(1) as f64,
        })
        .collect();
    gastan.sort_by(|a, b| {
        b.cpu
            .total_cmp(&a.cpu)
            .then_with(|| a.nombre.cmp(&b.nombre))
    });
    gastan.truncate(10);
    gastan
}

/// Al que pidió él mismo ir de fondo no se le sube ni la memoria ni el disco,
/// trabaje lo que trabaje. Lo que graba y lo que decide va primero igual.
fn respeta(d: Decision, esta: &Settings) -> Decision {
    if matches!(d.role, Role::Records | Role::Decides) || !esta.in_background_mode() {
        return d;
    }
    Decision {
        qos: d.qos.filter(|&q| q == Qos::Eco),
        memory: None,
        io: None,
        ..d
    }
}

/// ` cpu=Normal>High`, o nada si no cambia.
fn cambio(que: &str, estaba: impl fmt::Debug, queda: Option<impl fmt::Debug>) -> String {
    queda.map_or_else(String::new, |v| {
        let estaba = format!("{estaba:?}");
        let estaba = estaba
            .strip_prefix("Some(")
            .and_then(|t| t.strip_suffix(')'))
            .unwrap_or("?");
        format!(" {que}={estaba}>{v:?}")
    })
}

/// Hace que Windows agrande el archivo de paginación antes de que haga falta.
/// Va aparte y mira cuatro veces por segundo: un programa puede pedir varios
/// GB entre dos vueltas del guardián.
struct Empuje {
    techo: AtomicU64,
    dichos: Mutex<Vec<String>>,
}

impl Empuje {
    fn enciende(activo: bool, cerrar_desbocados: bool) -> io::Result<Arc<Self>> {
        let empuje = Arc::new(Self {
            techo: AtomicU64::new(0),
            dichos: Mutex::new(Vec::new()),
        });
        let suyo = Arc::clone(&empuje);
        thread::Builder::new()
            .name("empuje".into())
            .spawn(move || suyo.vigila(activo, cerrar_desbocados))?;
        Ok(empuje)
    }

    fn vigila(&self, activo: bool, cerrar_desbocados: bool) {
        let mut ultimo: Option<(Instant, bool)> = None;
        loop {
            thread::sleep(Duration::from_millis(250));
            let Ok((limite, hueco_ya)) = windows::commit() else {
                continue;
            };
            let techo = self.techo.load(Ordering::Relaxed);
            let hueco = techo.saturating_sub(limite) + hueco_ya;
            let hace = ultimo.map(|(cuando, bien)| (cuando.elapsed(), bien));
            if !desborde::toca_empujar(hueco_ya, hueco, hace) {
                continue;
            }
            let empieza = Instant::now();
            let quedan = coma(gb(hueco_ya), 1);
            let Some(salio) =
                desborde::empujar(activo, cerrar_desbocados, windows::commit_and_release)
            else {
                ultimo = Some((empieza, false));
                self.di(format!(
                    "pediría a Windows que agrande ya: quedan {quedan} GB"
                ));
                continue;
            };
            let tardo = empieza.elapsed().as_millis();
            let nuevo = windows::commit().map_or(limite, |(l, _)| l);
            // A veces Windows dice que no y lo agranda igual, un poco tarde.
            let agrando = nuevo > limite + GB / 2;
            ultimo = Some((Instant::now(), salio.is_ok() || agrando));
            let tope = coma(gb(limite), 1);
            self.di(match salio {
                _ if agrando => format!(
                    "quedaban {quedan} GB por pedir y Windows agrandó el límite de {tope} a {} GB en {tardo} ms",
                    coma(gb(nuevo), 1)
                ),
                Ok(()) => format!(
                    "quedaban {quedan} GB por pedir y había sitio sin agrandar el límite de {tope} GB"
                ),
                Err(error) => format!(
                    "quedan {quedan} GB por pedir y Windows no agranda el límite de {tope} GB: {error}"
                ),
            });
        }
    }

    fn di(&self, que: String) {
        self.dichos
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(que);
    }

    fn dichos(&self) -> Vec<String> {
        std::mem::take(&mut self.dichos.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{IoPriority, MemoryPriority};

    fn pide(role: Role, qos: Qos) -> Decision {
        Decision {
            pid: 7,
            role,
            priority: Some(Priority::BelowNormal),
            qos: Some(qos),
            memory: Some(MemoryPriority::Normal),
            io: Some(IoPriority::Normal),
        }
    }

    fn esta(memory: u32, io: u32) -> Settings {
        Settings {
            priority: Some(Priority::BelowNormal),
            qos: Some(Qos::System),
            memory: Some(memory),
            io: Some(io),
        }
    }

    #[test]
    fn quien_pide_ir_de_fondo_se_queda_ahi() {
        // El 27 de diciembre se le subió el disco al compactador de archivos
        // fríos, que se pone de fondo él solo.
        let d = respeta(pide(Role::Computes, Qos::Full), &esta(1, 0));
        assert_eq!((d.qos, d.memory, d.io), (None, None, None));
        assert_eq!(d.priority, Some(Priority::BelowNormal));
        // El ahorro sí se le puede poner.
        let d = respeta(pide(Role::Background, Qos::Eco), &esta(1, 0));
        assert_eq!((d.qos, d.memory, d.io), (Some(Qos::Eco), None, None));
    }

    #[test]
    fn a_los_demas_se_les_pone_lo_que_toca() {
        // Lo que heredó de la ventana de su agente no lo pidió él.
        let d = pide(Role::Computes, Qos::Full);
        assert_eq!(respeta(d, &esta(2, 1)), d);
        assert_eq!(respeta(d, &esta(2, 0)), d);
        // La grabación va primero aunque la abran de fondo.
        for role in [Role::Records, Role::Decides] {
            let d = pide(role, Qos::Full);
            assert_eq!(respeta(d, &esta(1, 0)), d);
        }
    }

    #[test]
    fn los_que_mas_gastan_van_de_mas_a_menos() {
        let firma = |nombre: &str, guion: Option<&str>| Firma {
            nombre: nombre.into(),
            guion: guion.map(Rc::from),
            de: String::new(),
        };
        let mut programas = HashMap::new();
        programas.insert((firma("msedge", None), Role::Rest), 300);
        programas.insert((firma("python", Some("a.py")), Role::Computes), 500);
        programas.insert((firma("python", Some("b.py")), Role::Computes), 20);
        for i in 0..12 {
            programas.insert((firma(&format!("svchost{i:02}"), None), Role::Rest), 1);
        }
        let gastan = los_que_mas_gastan(&programas, 1_000);
        assert_eq!(gastan.len(), 10);
        let dice = |i: usize| {
            let g: &Gasta = &gastan[i];
            (g.nombre.as_str(), g.guion.as_str(), g.papel, g.cpu)
        };
        assert_eq!(dice(0), ("python", "a.py", Role::Computes, 50.0));
        assert_eq!(dice(1), ("msedge", "", Role::Rest, 30.0));
        assert_eq!(dice(2), ("python", "b.py", Role::Computes, 2.0));
        assert_eq!(dice(3), ("svchost00", "", Role::Rest, 0.1));
        assert!(los_que_mas_gastan(&HashMap::new(), 0).is_empty());
    }
}
