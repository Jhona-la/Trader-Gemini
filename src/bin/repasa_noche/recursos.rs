//! Un solo ejecutor de Tokio. El límite del SO incluye las asignaciones del motor.
use super::Resultado;

#[cfg(windows)]
pub(super) fn limita() -> Resultado<()> {
    use std::ffi::c_void;
    type Asa = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct Limites {
        tiempo_proceso: i64,
        tiempo_grupo: i64,
        banderas: u32,
        minimo: usize,
        maximo: usize,
        procesos: u32,
        afinidad: usize,
        prioridad: u32,
        clase: u32,
        operaciones: [u64; 6],
        memoria_proceso: usize,
        memoria_grupo: usize,
        pico_proceso: usize,
        pico_grupo: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Asa;
        fn SetPriorityClass(proceso: Asa, clase: u32) -> i32;
        fn CreateJobObjectW(seguridad: *const c_void, nombre: *const u16) -> Asa;
        fn SetInformationJobObject(
            grupo: Asa,
            clase: u32,
            datos: *const Limites,
            largo: u32,
        ) -> i32;
        fn AssignProcessToJobObject(grupo: Asa, proceso: Asa) -> i32;
        fn CloseHandle(asa: Asa) -> i32;
    }
    // JOBOBJECT_EXTENDED_LIMIT_INFORMATION. Sólo el proceso actual, sin tocar el padre.
    let limites = Limites {
        banderas: 0x100,
        memoria_proceso: 1_400_000_000,
        ..Default::default()
    };
    // SAFETY: identificadores de este proceso, estructura C viva hasta que la API la copia.
    unsafe {
        let proceso = GetCurrentProcess();
        if SetPriorityClass(proceso, 0x40) == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let grupo = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if grupo.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        let bien =
            SetInformationJobObject(grupo, 9, &limites, std::mem::size_of::<Limites>() as u32) != 0
                && AssignProcessToJobObject(grupo, proceso) != 0;
        let error = std::io::Error::last_os_error();
        // El proceso sigue asociado hasta salir. No se ha pedido matar al cerrar.
        CloseHandle(grupo);
        if !bien {
            return Err(error.into());
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(super) fn limita() -> Resultado<()> {
    extern "C" {
        fn setpriority(cual: i32, id: u32, prioridad: i32) -> i32;
        fn setrlimit(recurso: i32, limite: *const [usize; 2]) -> i32;
    }
    let bytes = [1_400_000_000usize; 2];
    // SAFETY: PRIO_PROCESS y RLIMIT_AS del proceso actual, dos rlim_t consecutivos.
    unsafe {
        if setpriority(0, 0, 19) != 0 || setrlimit(9, &bytes) != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    Ok(())
}
#[cfg(not(any(windows, target_os = "linux")))]
pub(super) fn limita() -> Resultado<()> {
    Err("sistema sin límite de memoria configurado".into())
}
