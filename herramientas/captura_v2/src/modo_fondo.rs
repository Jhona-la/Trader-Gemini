//! Modo fondo común: baja prioridad ECO, afinidad y pausa por bandera.
//!
//! El módulo solo actúa cuando el programa lo invoca. No cambia el
//! comportamiento del proceso mientras no se llame a `aplicar`.

use std::ffi::OsStr;
use std::path::PathBuf;

/// Prioridad del proceso cuando el modo fondo está activo.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Prioridad {
    Idle,
    BajoNormal,
}

/// Afinidad solicitada para el proceso.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Afinidad {
    Ninguna,
    UltimoNucleoFisico,
    Mascara(u64),
}

/// Configuración del modo fondo obtenida de los argumentos del programa.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModoFondo {
    pub prioridad: Prioridad,
    pub afinidad: Afinidad,
    pub eco_qos: bool,
    pub bandera_pausa: Option<PathBuf>,
}

/// Resultado de intentar aplicar el modo fondo al proceso actual.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Informe {
    pub pasos: Vec<String>,
    pub errores: Vec<String>,
}

impl Informe {
    fn nuevo() -> Self {
        Self {
            pasos: Vec::new(),
            errores: Vec::new(),
        }
    }
}

/// Analiza los argumentos del programa sin tocar el entorno.
///
/// Las opciones admitidas son `--fondo-prioridad idle|bajo`,
/// `--fondo-afinidad ninguna|ultimo|0xMASCARA`, `--fondo-eco` y
/// `--fondo-pausa <ruta>`. Ante un valor no reconocido se devuelve `None`.
pub fn desde_args<I, S>(args: I) -> Option<ModoFondo>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let argumentos: Vec<String> = args
        .into_iter()
        .map(|a| a.as_ref().to_string_lossy().into_owned())
        .collect();

    let mut prioridad = None;
    let mut afinidad = None;
    let mut eco_qos = false;
    let mut bandera_pausa = None;

    let mut i = 0;
    while i < argumentos.len() {
        let arg = argumentos[i].as_str();
        match arg {
            "--fondo-prioridad" => {
                let valor = argumentos.get(i + 1)?.as_str();
                prioridad = Some(match valor {
                    "idle" => Prioridad::Idle,
                    "bajo" => Prioridad::BajoNormal,
                    _ => return None,
                });
                i += 2;
            }
            "--fondo-afinidad" => {
                let valor = argumentos.get(i + 1)?.as_str();
                afinidad = Some(match valor {
                    "ninguna" => Afinidad::Ninguna,
                    "ultimo" => Afinidad::UltimoNucleoFisico,
                    _ => Afinidad::Mascara(mascara_desde_texto(valor)?),
                });
                i += 2;
            }
            "--fondo-eco" => {
                eco_qos = true;
                i += 1;
            }
            "--fondo-pausa" => {
                let valor = argumentos.get(i + 1)?;
                if valor.is_empty() || valor.starts_with("--") {
                    return None;
                }
                bandera_pausa = Some(PathBuf::from(valor));
                i += 2;
            }
            _ => i += 1,
        }
    }

    Some(ModoFondo {
        prioridad: prioridad?,
        afinidad: afinidad?,
        eco_qos,
        bandera_pausa,
    })
}

/// RAM que el sistema puede dar ahora mismo sin quitarsela a nadie, en bytes.
/// `None` si no se sabe: entonces nadie espera por ella.
#[cfg(windows)]
pub fn ram_libre() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut estado = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // unsafe: Windows escribe en `estado`, que mide lo que dice dwLength.
    (unsafe { GlobalMemoryStatusEx(&mut estado) } != 0).then_some(estado.ullAvailPhys)
}

#[cfg(not(windows))]
pub fn ram_libre() -> Option<u64> {
    let texto = std::fs::read_to_string("/proc/meminfo").ok()?;
    let linea = texto
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let kb: u64 = linea.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kb << 10)
}

fn mascara_desde_texto(texto: &str) -> Option<u64> {
    let resto = texto.strip_prefix("0x")?;
    if resto.is_empty() {
        return None;
    }
    let valor = u64::from_str_radix(resto, 16).ok()?;
    if valor == 0 {
        return None;
    }
    Some(valor)
}

#[cfg(not(windows))]
fn no_aplicado(informe: &mut Informe, que: &str) {
    informe
        .errores
        .push(format!("{que}: no aplicado: no es Windows"));
}

#[cfg(not(windows))]
impl ModoFondo {
    /// No hace nada en sistemas que no son Windows.
    pub fn aplicar(&self) -> Informe {
        let mut informe = Informe::nuevo();
        no_aplicado(&mut informe, "prioridad");
        no_aplicado(&mut informe, "afinidad");
        no_aplicado(&mut informe, "eco_qos");
        informe
    }

    /// Espera mientras exista la bandera de pausa; sin bandera vuelve de inmediato.
    pub fn esperar_si_pausa(&self) {
        while self
            .bandera_pausa
            .as_ref()
            .is_some_and(|ruta| ruta.exists())
        {
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    }
}

#[cfg(windows)]
mod win {
    use super::{Afinidad, Informe, ModoFondo, Prioridad};
    use std::mem;
    use std::path::Path;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetPriorityClass, SetProcessAffinityMask, SetProcessInformation,
        SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN, THREAD_PRIORITY_LOWEST,
    };
    use windows_sys::core::BOOL;

    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    const ERROR_SUCCESS: u32 = 0;
    const ERROR_THREAD_MODE_ALREADY_BACKGROUND: u32 = 400;

    fn error_texto(contexto: &str, codigo: u32) -> String {
        format!("{contexto}: no aplicado: GetLastError={codigo}")
    }

    fn aplicar_prioridad(prioridad: Prioridad, informe: &mut Informe) {
        let (clase, nombre) = match prioridad {
            Prioridad::Idle => (
                windows_sys::Win32::System::Threading::IDLE_PRIORITY_CLASS,
                "Idle",
            ),
            Prioridad::BajoNormal => (
                windows_sys::Win32::System::Threading::BELOW_NORMAL_PRIORITY_CLASS,
                "BajoNormal",
            ),
        };
        // SAFETY: identificador del proceso actual; la llamada no toca memoria externa.
        let bien = unsafe { SetPriorityClass(GetCurrentProcess(), clase) };
        if bien == 0 {
            informe
                .errores
                // SAFETY: GetLastError no toca memoria externa; devuelve el ultimo error del hilo.
                .push(error_texto("prioridad", unsafe { GetLastError() }));
        } else {
            informe.pasos.push(format!("prioridad={nombre}"));
        }

        // SAFETY: identificador del hilo actual; la llamada no toca memoria externa.
        let bien = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
        if bien == 0 {
            informe
                .errores
                // SAFETY: GetLastError no toca memoria externa; devuelve el ultimo error del hilo.
                .push(error_texto("prioridad hilo", unsafe { GetLastError() }));
        } else {
            informe
                .pasos
                .push("prioridad hilo=THREAD_PRIORITY_LOWEST".into());
        }
    }

    fn aplicar_afinidad(afinidad: &Afinidad, informe: &mut Informe) {
        let mascara = match afinidad {
            Afinidad::Ninguna => return,
            Afinidad::UltimoNucleoFisico => match mascara_ultimo_nucleo_fisico() {
                Some(mascara) => mascara,
                None => {
                    informe
                        .errores
                        .push("afinidad: no aplicado: no se pudo consultar la topología".into());
                    return;
                }
            },
            Afinidad::Mascara(mascara) => *mascara,
        };

        let mascara_usize = match usize::try_from(mascara) {
            Ok(mascara) => mascara,
            Err(_) => {
                informe
                    .errores
                    .push("afinidad: no aplicado: la máscara no cabe en usize".into());
                return;
            }
        };
        // SAFETY: identificador del proceso actual; la mascara es un valor por copia.
        let bien = unsafe { SetProcessAffinityMask(GetCurrentProcess(), mascara_usize) };
        if bien == 0 {
            informe
                .errores
                // SAFETY: GetLastError no toca memoria externa; devuelve el ultimo error del hilo.
                .push(error_texto("afinidad", unsafe { GetLastError() }));
        } else {
            informe.pasos.push(format!("afinidad=0x{mascara:X}"));
        }
    }

    fn aplicar_eco(informe: &mut Informe) {
        let mut estado = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        };
        // SAFETY: puntero válido a una estructura inicializada y longitud correcta.
        let resultado: BOOL = unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                &mut estado as *mut _ as *mut std::ffi::c_void,
                mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
            )
        };
        if resultado == 0 {
            informe
                .errores
                // SAFETY: GetLastError no toca memoria externa; devuelve el ultimo error del hilo.
                .push(error_texto("eco_qos", unsafe { GetLastError() }));
        } else {
            informe.pasos.push("eco_qos=EXECUTION_SPEED".into());
        }
    }

    fn habilitar_modo_background(informe: &mut Informe) {
        // SAFETY: identificador del hilo actual; la llamada solo marca el hilo.
        let bien = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) };
        if bien == 0 {
            // SAFETY: GetLastError no toca memoria externa; devuelve el ultimo error del hilo.
            let codigo = unsafe { GetLastError() };
            // ERROR_THREAD_MODE_ALREADY_BACKGROUND (400) es esperable si ya estaba activo.
            if codigo != ERROR_THREAD_MODE_ALREADY_BACKGROUND {
                informe.errores.push(error_texto("modo background", codigo));
            }
        } else {
            informe.pasos.push("modo background=activo".into());
        }
    }

    /// Consulta la topología y devuelve la máscara del último núcleo físico.
    pub fn mascara_ultimo_nucleo_fisico() -> Option<u64> {
        let mut bytes = 0u32;
        // SAFETY: buffer nulo y longitud cero para consultar el tamaño requerido.
        unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                std::ptr::null_mut(),
                &mut bytes,
            );
        }
        if bytes == 0 {
            return None;
        }
        // SAFETY: GetLastError no toca memoria externa; devuelve el ultimo error del hilo.
        if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
            return None;
        }

        let tamano = bytes as usize;
        let capacidad = tamano.div_ceil(8);
        let mut buffer: Vec<u64> = vec![0u64; capacidad];
        // SAFETY: buffer recien reservado con el tamano consultado; el puntero es valido y la longitud correcta.
        let bien = unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                buffer.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                &mut bytes,
            )
        };
        if bien == 0 {
            return None;
        }

        let mut desplazamiento = 0usize;
        let mut ultima: Option<u64> = None;
        while desplazamiento + mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= tamano {
            // buffer es Vec<u64>, alineado a 8 bytes; desplazamiento dentro de tamano comprobado por el while.
            // SAFETY: buffer alineado a 8 bytes y desplazamiento dentro de tamano; &* es valido.
            let entrada = unsafe {
                &*(buffer.as_ptr() as *const u8)
                    .add(desplazamiento)
                    .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()
            };
            if desplazamiento + entrada.Size as usize > tamano || entrada.Size as usize == 0 {
                return None;
            }
            if entrada.Relationship == RelationProcessorCore {
                // SAFETY: RelationProcessorCore garantiza la unión Processor activa.
                let grupo = unsafe { &entrada.Anonymous.Processor };
                let mut mascara = 0u64;
                for i in 0..grupo.GroupCount as usize {
                    // SAFETY: GroupMask es un arreglo de longitud variable con GroupCount
                    // elementos dentro de la entrada (Size ya comprobado); se lee el campo Mask.
                    // SAFETY: i < GroupCount por el bucle; se lee el campo Mask del i-esimo elemento.
                    let afinidad = unsafe { &*grupo.GroupMask.as_ptr().add(i) };
                    // SetProcessAffinityMask solo alcanza un grupo: un nucleo fuera del grupo 0
                    // daria una mascara relativa a otro grupo.
                    if afinidad.Group != 0 {
                        return None;
                    }
                    mascara |= afinidad.Mask as u64;
                }
                if mascara != 0 {
                    ultima = Some(mascara);
                }
            }
            desplazamiento += entrada.Size as usize;
        }
        ultima
    }

    impl ModoFondo {
        /// Aplica la configuración al proceso actual; nunca propaga un pánico.
        pub fn aplicar(&self) -> Informe {
            let mut informe = Informe::nuevo();
            aplicar_prioridad(self.prioridad, &mut informe);
            aplicar_afinidad(&self.afinidad, &mut informe);
            if self.eco_qos {
                aplicar_eco(&mut informe);
                habilitar_modo_background(&mut informe);
            }
            informe
        }

        /// Espera mientras exista la bandera de pausa; sin bandera vuelve de inmediato.
        pub fn esperar_si_pausa(&self) {
            esperar_mientras_exista(self.bandera_pausa.as_deref());
        }
    }

    fn esperar_mientras_exista(ruta: Option<&Path>) {
        while ruta.is_some_and(|r| r.exists()) {
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    }

    #[allow(dead_code)]
    fn codigo_exito() -> u32 {
        ERROR_SUCCESS
    }
}

#[cfg(windows)]
pub use win::mascara_ultimo_nucleo_fisico;

#[cfg(not(windows))]
/// No-op fuera de Windows: siempre devuelve `None`.
pub fn mascara_ultimo_nucleo_fisico() -> Option<u64> {
    None
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn la_ram_libre_se_sabe_y_es_de_este_mundo() {
        let libre = ram_libre().expect("aqui se sabe");
        assert!((1 << 20..1 << 44).contains(&libre), "{libre}");
    }

    #[test]
    fn parsea_los_cuatro_argumentos() {
        let modo = desde_args([
            "--fondo-prioridad",
            "idle",
            "--fondo-afinidad",
            "ultimo",
            "--fondo-eco",
            "--fondo-pausa",
            "C:/temp/pausa.flag",
        ])
        .expect("argumentos válidos");
        assert_eq!(modo.prioridad, Prioridad::Idle);
        assert_eq!(modo.afinidad, Afinidad::UltimoNucleoFisico);
        assert!(modo.eco_qos);
        assert_eq!(
            modo.bandera_pausa,
            Some(PathBuf::from("C:/temp/pausa.flag"))
        );
    }

    #[test]
    fn rechaza_valores_invalidos() {
        assert!(
            desde_args([
                "--fondo-prioridad",
                "alta",
                "--fondo-afinidad",
                "ultimo",
                "--fondo-eco"
            ])
            .is_none()
        );
        assert!(
            desde_args([
                "--fondo-prioridad",
                "idle",
                "--fondo-afinidad",
                "0xZZ",
                "--fondo-eco"
            ])
            .is_none()
        );
        assert!(
            desde_args([
                "--fondo-prioridad",
                "idle",
                "--fondo-afinidad",
                "ultimo",
                "--fondo-pausa",
                "--fondo-eco"
            ])
            .is_none()
        );
        assert!(desde_args(["--fondo-prioridad", "idle"]).is_none());
    }

    #[test]
    fn sin_bandera_no_espera_ni_una_vuelta() {
        let modo = ModoFondo {
            prioridad: Prioridad::Idle,
            afinidad: Afinidad::Ninguna,
            eco_qos: false,
            bandera_pausa: Some(PathBuf::from("ruta/que/no/existe.flag")),
        };
        let inicio = Instant::now();
        modo.esperar_si_pausa();
        assert!(
            inicio.elapsed() < Duration::from_millis(500),
            " tardó {:?}",
            inicio.elapsed()
        );
    }

    #[test]
    fn con_bandera_no_vuelve_hasta_que_otro_la_borra() {
        let nombre = format!("modo_fondo_prueba_pausa_{}.flag", std::process::id());
        let ruta = std::env::temp_dir().join(nombre);
        std::fs::write(&ruta, b"1").expect("crear bandera");
        // Antes de que exista quien la borra: si el equipo se para un rato, los 600 ms ya cuentan
        let inicio = Instant::now();
        let borrador = ruta.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(600));
            let _ = std::fs::remove_file(borrador);
        });
        let modo = ModoFondo {
            prioridad: Prioridad::Idle,
            afinidad: Afinidad::Ninguna,
            eco_qos: false,
            bandera_pausa: Some(ruta.clone()),
        };
        modo.esperar_si_pausa();
        let transcurrido = inicio.elapsed();
        // Cuánto tarda de más depende de lo cargado que esté el equipo
        assert!(
            !ruta.exists() && transcurrido >= Duration::from_millis(500),
            " volvió demasiado pronto: {transcurrido:?}"
        );
    }

    #[test]
    fn mascara_cabe_en_los_hilos_del_equipo() {
        let Some(mascara) = mascara_ultimo_nucleo_fisico() else {
            return;
        };
        let unos = mascara.count_ones();
        assert!(
            unos == 1 || unos == 2,
            " la máscara debe tener uno o dos bits; tiene {unos}"
        );
        let hilos = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        assert!(
            (unos as usize) <= hilos,
            " la máscara no cabe en los {hilos} hilos del equipo"
        );
    }

    #[test]
    fn aplicar_no_panica() {
        let modo = ModoFondo {
            prioridad: Prioridad::BajoNormal,
            afinidad: Afinidad::Mascara(1),
            eco_qos: true,
            bandera_pausa: None,
        };
        let _ = modo.aplicar();
    }
}
