use crate::guion;
use crate::lista::{self, Fila};
use crate::memoria::{Medida, maximo_a_mano, maximo_automatico};
use crate::policy::{IoPriority, Launcher, MemoryPriority, Priority, Qos};
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::c_void;
use std::io;
use std::mem::{size_of, zeroed};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::time::Instant;
use windows_sys::Win32::Foundation::{
    CloseHandle, FILETIME, GetLastError, HANDLE, LUID, LocalFree, UNICODE_STRING,
};
use windows_sys::Win32::Security::{
    AdjustTokenPrivileges, EqualSid, GetTokenInformation, LUID_AND_ATTRIBUTES,
    LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED, TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES,
    TOKEN_QUERY, TOKEN_USER, TokenUser,
};
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, QUOTA_LIMITS_HARDWS_MIN_ENABLE,
    SetProcessWorkingSetSizeEx, VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RRF_RT_REG_SZ, RegGetValueW,
};
use windows_sys::Win32::System::RemoteDesktop::ProcessIdToSessionId;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    ABOVE_NORMAL_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS, CreateMutexW, GetCurrentProcess,
    GetCurrentProcessId, GetPriorityClass, GetProcessInformation, GetProcessTimes, GetSystemTimes,
    HIGH_PRIORITY_CLASS, IDLE_PRIORITY_CLASS, MEMORY_PRIORITY_INFORMATION, MEMORY_PRIORITY_LOW,
    MEMORY_PRIORITY_NORMAL, NORMAL_PRIORITY_CLASS, OpenProcess, OpenProcessToken,
    PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
    PROCESS_POWER_THROTTLING_STATE, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SET_INFORMATION,
    PROCESS_TERMINATE, ProcessMemoryPriority, ProcessPowerThrottling, QueryFullProcessImageNameW,
    SetPriorityClass, SetProcessInformation, TerminateProcess,
};
use windows_sys::Win32::UI::Shell::CommandLineToArgvW;
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

/// Un proceso concreto. El PID solo no basta: Windows los vuelve a repartir.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Target {
    pub pid: u32,
    pub created: u64,
}

// Native classes used by the former I/O policy and to read one PowerShell argv.
const SYSTEM_PERFORMANCE_INFORMATION: i32 = 2;
const SYSTEM_PROCESS_INFORMATION: i32 = 5;
const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004_u32 as i32;
const PROCESS_IO_PRIORITY: i32 = 33;
const PROCESS_COMMAND_LINE_INFORMATION: i32 = 60;
const MAX_COMMAND_LINE_RESULT: usize = 128 * 1024;

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQuerySystemInformation(
        class: i32,
        value: *mut c_void,
        value_len: u32,
        return_len: *mut u32,
    ) -> i32;

    fn NtQueryInformationProcess(
        process: HANDLE,
        class: i32,
        value: *mut c_void,
        value_len: u32,
        return_len: *mut u32,
    ) -> i32;

    fn NtSetInformationProcess(
        process: HANDLE,
        class: i32,
        value: *const c_void,
        value_len: u32,
    ) -> i32;
}

struct Handle(HANDLE);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.0) };
    }
}

fn open_process(pid: u32, rights: u32) -> io::Result<Handle> {
    let handle = unsafe { OpenProcess(rights, 0, pid) };
    if handle.is_null() {
        Err(io::Error::last_os_error())
    } else {
        Ok(Handle(handle))
    }
}

fn session_of(pid: u32) -> io::Result<u32> {
    let mut session = 0;
    if unsafe { ProcessIdToSessionId(pid, &mut session) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(session)
    }
}

pub fn foreground_pid() -> Option<u32> {
    let window = unsafe { GetForegroundWindow() };
    if window.is_null() {
        return None;
    }
    let mut pid = 0;
    if unsafe { GetWindowThreadProcessId(window, &mut pid) } == 0 || pid == 0 {
        None
    } else {
        Some(pid)
    }
}

fn ticks(time: FILETIME) -> u64 {
    (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)
}

fn process_times(handle: HANDLE) -> io::Result<(u64, u64)> {
    let (mut creation, mut exit, mut kernel, mut user): (FILETIME, FILETIME, FILETIME, FILETIME) =
        unsafe { zeroed() };
    if unsafe { GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok((ticks(creation), ticks(kernel) + ticks(user)))
    }
}

fn memory_counters(handle: HANDLE) -> io::Result<PROCESS_MEMORY_COUNTERS_EX> {
    let mut counters: PROCESS_MEMORY_COUNTERS_EX = unsafe { zeroed() };
    counters.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let buffer =
        (&mut counters as *mut PROCESS_MEMORY_COUNTERS_EX).cast::<PROCESS_MEMORY_COUNTERS>();
    if unsafe { K32GetProcessMemoryInfo(handle, buffer, counters.cb) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(counters)
    }
}

fn priority_code(priority: Priority) -> u32 {
    match priority {
        Priority::Idle => IDLE_PRIORITY_CLASS,
        Priority::BelowNormal => BELOW_NORMAL_PRIORITY_CLASS,
        Priority::Normal => NORMAL_PRIORITY_CLASS,
        Priority::AboveNormal => ABOVE_NORMAL_PRIORITY_CLASS,
        Priority::High => HIGH_PRIORITY_CLASS,
    }
}

/// MEMORY_PRIORITY_LOW = 2 y MEMORY_PRIORITY_NORMAL = 5, constantes de
/// winbase.h reexportadas por windows-sys (documentación de
/// MEMORY_PRIORITY_INFORMATION, Microsoft Learn).
pub fn memory_code(priority: MemoryPriority) -> u32 {
    match priority {
        MemoryPriority::Low => MEMORY_PRIORITY_LOW,
        MemoryPriority::Normal => MEMORY_PRIORITY_NORMAL,
    }
}

/// IO_PRIORITY_HINT de wdm.h: VeryLow=0, Low=1, Normal=2. La clase 33 de
/// NtSetInformationProcess es la misma que usaba el guion 184.
pub fn io_code(priority: IoPriority) -> u32 {
    match priority {
        IoPriority::VeryLow => 0,
        IoPriority::Low => 1,
        IoPriority::Normal => 2,
    }
}

fn read_priority(handle: HANDLE) -> Option<Priority> {
    match unsafe { GetPriorityClass(handle) } {
        IDLE_PRIORITY_CLASS => Some(Priority::Idle),
        BELOW_NORMAL_PRIORITY_CLASS => Some(Priority::BelowNormal),
        NORMAL_PRIORITY_CLASS => Some(Priority::Normal),
        ABOVE_NORMAL_PRIORITY_CLASS => Some(Priority::AboveNormal),
        HIGH_PRIORITY_CLASS => Some(Priority::High),
        _ => None,
    }
}

fn read_qos(handle: HANDLE) -> Option<Qos> {
    let mut state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: 0,
        StateMask: 0,
    };
    let ok = unsafe {
        GetProcessInformation(
            handle,
            ProcessPowerThrottling,
            (&mut state as *mut PROCESS_POWER_THROTTLING_STATE).cast(),
            size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        )
    };
    let speed = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    (ok != 0).then_some(match (state.ControlMask & speed, state.StateMask & speed) {
        (0, _) => Qos::System,
        (_, 0) => Qos::Full,
        _ => Qos::Eco,
    })
}

fn read_memory_priority(handle: HANDLE) -> Option<u32> {
    let mut info = MEMORY_PRIORITY_INFORMATION { MemoryPriority: 0 };
    let ok = unsafe {
        GetProcessInformation(
            handle,
            ProcessMemoryPriority,
            (&mut info as *mut MEMORY_PRIORITY_INFORMATION).cast(),
            size_of::<MEMORY_PRIORITY_INFORMATION>() as u32,
        )
    };
    (ok != 0).then_some(info.MemoryPriority)
}

fn read_io_priority(handle: HANDLE) -> Option<u32> {
    let mut value = 0u32;
    let status = unsafe {
        NtQueryInformationProcess(
            handle,
            PROCESS_IO_PRIORITY,
            (&mut value as *mut u32).cast(),
            size_of::<u32>() as u32,
            null_mut(),
        )
    };
    (status >= 0).then_some(value)
}

fn command_line(handle: HANDLE) -> Option<Vec<u16>> {
    let mut bytes = 0;
    unsafe {
        NtQueryInformationProcess(
            handle,
            PROCESS_COMMAND_LINE_INFORMATION,
            null_mut(),
            0,
            &mut bytes,
        );
    }
    let len = bytes as usize;
    if !(size_of::<UNICODE_STRING>()..=MAX_COMMAND_LINE_RESULT).contains(&len) {
        return None;
    }
    // The result begins with an aligned UNICODE_STRING whose Buffer points into storage.
    let mut storage = vec![0usize; len.div_ceil(size_of::<usize>())];
    let data = storage.as_mut_ptr().cast::<u8>();
    let status = unsafe {
        NtQueryInformationProcess(
            handle,
            PROCESS_COMMAND_LINE_INFORMATION,
            data.cast(),
            bytes,
            &mut bytes,
        )
    };
    if status < 0 || bytes as usize > len || (bytes as usize) < size_of::<UNICODE_STRING>() {
        return None;
    }
    let result = unsafe { &*data.cast::<UNICODE_STRING>() };
    let start = (result.Buffer as usize).checked_sub(data as usize)?;
    let text_bytes = usize::from(result.Length);
    let end = start.checked_add(text_bytes)?;
    if start < size_of::<UNICODE_STRING>() || end > len || text_bytes % 2 != 0 {
        return None;
    }
    let raw = unsafe { std::slice::from_raw_parts(data.add(start), text_bytes) };
    let mut wide = raw
        .as_chunks()
        .0
        .iter()
        .map(|&w| u16::from_le_bytes(w))
        .collect::<Vec<_>>();
    wide.push(0);
    Some(wide)
}

struct LocalArgs(*mut *mut u16);

impl Drop for LocalArgs {
    fn drop(&mut self) {
        unsafe { LocalFree(self.0.cast()) };
    }
}

fn wide_argument(pointer: *const u16) -> String {
    let mut len = 0;
    unsafe {
        while *pointer.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(pointer, len))
    }
}

fn script_launcher(arguments: &[String]) -> Launcher {
    let mut i = 1;
    while i < arguments.len() {
        match arguments[i].to_ascii_lowercase().as_str() {
            "-file" | "-f" => {
                let basename = arguments
                    .get(i + 1)
                    .and_then(|arg| Path::new(arg).file_name())
                    .and_then(|name| name.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                return match basename.as_str() {
                    "captura_l2_supervisor.ps1" | "supervisor_v2.ps1" => {
                        Launcher::CaptureSupervisor
                    }
                    "grabar_mercado.ps1" => Launcher::BackupRecorder,
                    "52_despachador.ps1" => Launcher::Dispatcher,
                    "guardian_memoria.ps1" => Launcher::MemoryGuardian,
                    _ => Launcher::Other,
                };
            }
            "-noprofile" | "-noninteractive" | "-nologo" | "-noexit" | "-sta" | "-mta" => i += 1,
            "-windowstyle" | "-executionpolicy" | "-inputformat" | "-outputformat" | "-version"
            | "-configurationname" => i += 2,
            _ => break,
        }
    }
    Launcher::Other
}

fn arguments(handle: HANDLE) -> Option<Vec<String>> {
    let command = command_line(handle)?;
    let mut argc = 0;
    let argv = unsafe { CommandLineToArgvW(command.as_ptr(), &mut argc) };
    if argv.is_null() {
        return None;
    }
    let owned = LocalArgs(argv);
    let pointers = unsafe { std::slice::from_raw_parts(owned.0, argc.max(0) as usize) };
    Some(pointers.iter().map(|&p| wide_argument(p)).collect())
}

/// La lista de todos los procesos, con un búfer que se reutiliza.
#[derive(Default)]
pub struct Lister(Vec<u64>);

impl Lister {
    pub fn list(&mut self) -> io::Result<Vec<Fila>> {
        // Entre preguntar el tamaño y pedirla pueden nacer procesos: sobra un
        // poco, y si aun así no cabe se repite.
        for _ in 0..8 {
            let room = (self.0.len() * 8) as u32;
            let mut needed = 0;
            let status = unsafe {
                NtQuerySystemInformation(
                    SYSTEM_PROCESS_INFORMATION,
                    self.0.as_mut_ptr().cast(),
                    room,
                    &mut needed,
                )
            };
            if status == STATUS_INFO_LENGTH_MISMATCH {
                let wanted = (needed as usize).max(room as usize) / 8 * 5 / 4 + 8_192;
                self.0 = vec![0; wanted];
                continue;
            }
            if status < 0 {
                return Err(io::Error::other(format!(
                    "lista de procesos: NTSTATUS {:08X}",
                    status as u32
                )));
            }
            let start = self.0.as_ptr().cast::<u8>();
            let used = (needed as usize).min(self.0.len() * 8);
            let bytes = unsafe { std::slice::from_raw_parts(start, used) };
            return lista::leer(bytes, start as usize)
                .ok_or_else(|| io::Error::other("la lista de procesos no se entiende"));
        }
        Err(io::Error::other("la lista de procesos no para de crecer"))
    }
}

/// Lo que no cambia en la vida de un proceso y cuesta abrirlo para saberlo.
#[derive(Debug, Clone, Default)]
pub struct Card {
    pub launcher: Option<Launcher>,
    pub path: Option<PathBuf>,
    /// Qué guion corre, si es una consola o un intérprete.
    pub script: Option<String>,
}

pub fn card(target: Target, name: &str) -> Card {
    let Ok(handle) = open_process(target.pid, PROCESS_QUERY_LIMITED_INFORMATION) else {
        return Card::default();
    };
    if process_times(handle.0).map(|t| t.0).ok() != Some(target.created) {
        return Card::default();
    }
    let mut path = vec![0u16; 32_768];
    let mut len = path.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(handle.0, 0, path.as_mut_ptr(), &mut len) };
    let arguments = if guion::es_interprete(name) {
        arguments(handle.0).unwrap_or_default()
    } else {
        Vec::new()
    };
    Card {
        launcher: Some(if matches!(name, "powershell" | "pwsh") {
            script_launcher(&arguments)
        } else {
            Launcher::Other
        }),
        path: (ok != 0).then(|| String::from_utf16_lossy(&path[..len as usize]).into()),
        script: guion::de_la_orden(&arguments),
    }
}

/// Cómo está puesto un proceso ahora mismo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    pub priority: Option<Priority>,
    pub qos: Option<Qos>,
    pub memory: Option<u32>,
    pub io: Option<u32>,
}

impl Settings {
    /// Pidió él mismo ir de fondo (`PROCESS_MODE_BACKGROUND_BEGIN`): Windows le
    /// pone la memoria en 1 y el disco en 0. El guardián nunca baja tanto la
    /// memoria, así que no se confunde con lo que puso él.
    pub fn in_background_mode(&self) -> bool {
        self.memory == Some(1) && self.io == Some(0)
    }
}

pub fn settings(target: Target) -> io::Result<Settings> {
    let handle = open_process(target.pid, PROCESS_QUERY_LIMITED_INFORMATION)?;
    same_process(&handle, target)?;
    Ok(Settings {
        priority: read_priority(handle.0),
        qos: read_qos(handle.0),
        memory: read_memory_priority(handle.0),
        io: read_io_priority(handle.0),
    })
}

pub fn own_target() -> io::Result<Target> {
    Ok(Target {
        pid: unsafe { GetCurrentProcessId() },
        created: process_times(unsafe { GetCurrentProcess() })?.0,
    })
}

pub fn own_session() -> io::Result<u32> {
    session_of(unsafe { GetCurrentProcessId() })
}

fn same_process(handle: &Handle, target: Target) -> io::Result<()> {
    if process_times(handle.0)?.0 == target.created {
        Ok(())
    } else {
        Err(io::Error::other(
            "el PID cambió de identidad desde la observación",
        ))
    }
}

// ---------- La memoria de toda la máquina ----------

pub fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}

fn registry(root: HKEY, key: &str, value: &str, kind: u32) -> Option<Vec<u16>> {
    let mut text = [0u16; 2048];
    let mut bytes = size_of::<[u16; 2048]>() as u32;
    let status = unsafe {
        RegGetValueW(
            root,
            wide(key).as_ptr(),
            wide(value).as_ptr(),
            kind,
            null_mut(),
            text.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    (status == 0).then(|| text[..(bytes as usize / 2).min(text.len())].to_vec())
}

pub fn registry_text(root: HKEY, key: &str, value: &str) -> Option<String> {
    registry(root, key, value, RRF_RT_REG_SZ).map(|text| String::from_utf16_lossy(&text))
}

/// Cómo tiene Windows puesto el archivo de paginación.
fn paging_files() -> Vec<String> {
    registry(
        HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management",
        "PagingFiles",
        RRF_RT_REG_MULTI_SZ,
    )
    .map(|text| {
        text.split(|&c| c == 0)
            .filter(|line| !line.is_empty())
            .map(String::from_utf16_lossy)
            .collect()
    })
    .unwrap_or_default()
}

/// Total y libre del disco del sistema.
fn disk() -> io::Result<(u64, u64)> {
    let (mut total, mut free) = (0u64, 0u64);
    let ok =
        unsafe { GetDiskFreeSpaceExW(wide("C:\\").as_ptr(), &mut free, &mut total, null_mut()) };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok((total, free))
    }
}

fn memory_status() -> io::Result<MEMORYSTATUSEX> {
    let mut status: MEMORYSTATUSEX = unsafe { zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(status)
    }
}

/// El límite de lo comprometido y lo que queda hasta él. Es la pregunta más
/// barata que se le puede hacer a Windows: se le hace cuatro veces por segundo.
pub fn commit() -> io::Result<(u64, u64)> {
    memory_status().map(|m| (m.ullTotalPageFile, m.ullAvailPageFile))
}

fn performance() -> io::Result<PERFORMANCE_INFORMATION> {
    let mut info: PERFORMANCE_INFORMATION = unsafe { zeroed() };
    info.cb = size_of::<PERFORMANCE_INFORMATION>() as u32;
    if unsafe { K32GetPerformanceInfo(&mut info, info.cb) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(info)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Machine {
    pub memory: Medida,
    /// Lo que le queda por pedir a este proceso, la columna de siempre.
    pub free_commit: u64,
    /// Memoria del propio Windows: la que puede ir a disco y la que no.
    pub kernel_paged: u64,
    pub kernel_fixed: u64,
    /// Páginas traídas del disco y llevadas a él desde el arranque.
    pub paged: Option<(u32, u32)>,
}

pub fn machine() -> io::Result<Machine> {
    let status = memory_status()?;
    let info = performance()?;
    let page = info.PageSize as u64;
    let ram = status.ullTotalPhys;
    let limit = info.CommitLimit as u64 * page;
    let (disk_total, disk_free) = disk()?;
    let paging = limit.saturating_sub(ram);
    Ok(Machine {
        memory: Medida {
            ram,
            ram_libre: status.ullAvailPhys,
            usado: info.CommitTotal as u64 * page,
            limite: limit,
            paginacion: paging,
            paginacion_max: maximo_a_mano(&paging_files())
                .unwrap_or_else(|| maximo_automatico(ram, disk_total)),
            disco_libre: disk_free,
        },
        free_commit: status.ullAvailPageFile,
        kernel_paged: info.KernelPaged as u64 * page,
        kernel_fixed: info.KernelNonpaged as u64 * page,
        paged: paged(&info),
    })
}

/// Cuánto ha paginado Windows. La estructura no está documentada: si el límite
/// que trae no es el que da la función documentada, no se lee nada de ella.
fn paged(info: &PERFORMANCE_INFORMATION) -> Option<(u32, u32)> {
    let mut raw = [0u32; 256];
    let status = unsafe {
        NtQuerySystemInformation(
            SYSTEM_PERFORMANCE_INFORMATION,
            raw.as_mut_ptr().cast(),
            size_of::<[u32; 256]>() as u32,
            null_mut(),
        )
    };
    let limit = u64::from(raw[13]);
    (status >= 0 && limit.abs_diff(info.CommitLimit as u64) < 1 << 16).then_some((raw[20], raw[24]))
}

/// Pide `bytes` y los suelta. No se escribe en ellos, así que no gastan RAM:
/// sólo obligan a Windows a agrandar el archivo de paginación, y la espera se
/// la come este programa y no el que graba.
pub fn commit_and_release(bytes: usize) -> io::Result<()> {
    unsafe {
        let block = VirtualAlloc(null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if block.is_null() {
            return Err(io::Error::last_os_error());
        }
        if VirtualFree(block, 0, MEM_RELEASE) == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Tiempo de CPU de toda la máquina: ocupado y total, en 100 ns.
pub fn cpu_times() -> io::Result<(u64, u64)> {
    let (mut idle, mut kernel, mut user): (FILETIME, FILETIME, FILETIME) = unsafe { zeroed() };
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // El tiempo del núcleo ya incluye el ocioso.
    let total = ticks(kernel) + ticks(user);
    Ok((total.saturating_sub(ticks(idle)), total))
}

/// 32 MB que el guardián pide al empezar y no usa.
static RESERVE: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
const RESERVE_BYTES: usize = 32 << 20;

/// Los vuelve a pedir si los gastó.
pub fn keep_reserve() {
    if RESERVE.load(Ordering::Acquire).is_null() {
        let block = unsafe {
            VirtualAlloc(
                null(),
                RESERVE_BYTES,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        let spare = RESERVE
            .compare_exchange(null_mut(), block, Ordering::AcqRel, Ordering::Acquire)
            .is_err();
        if spare && !block.is_null() {
            unsafe { VirtualFree(block, 0, MEM_RELEASE) };
        }
    }
}

fn spend_reserve() -> bool {
    let block = RESERVE.swap(null_mut(), Ordering::AcqRel);
    !block.is_null() && unsafe { VirtualFree(block, 0, MEM_RELEASE) } != 0
}

/// El montón de siempre, con esa reserva detrás. Rust aborta si le niegan
/// memoria, y eso pasaría justo cuando se acaba: cuando el guardián hace falta.
pub struct WithReserve;

unsafe impl GlobalAlloc for WithReserve {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let block = unsafe { System.alloc(layout) };
        if block.is_null() && spend_reserve() {
            return unsafe { System.alloc(layout) };
        }
        block
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let block = unsafe { System.alloc_zeroed(layout) };
        if block.is_null() && spend_reserve() {
            return unsafe { System.alloc_zeroed(layout) };
        }
        block
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(block, layout, size) };
        if moved.is_null() && spend_reserve() {
            return unsafe { System.realloc(block, layout, size) };
        }
        moved
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        unsafe { System.dealloc(block, layout) }
    }
}

/// El guardián tiene que poder actuar cuando todo lo demás está ahogado: el 6
/// de diciembre pasaba hasta doce minutos sin correr.
pub fn go_first() -> io::Result<()> {
    if unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// 16 MB de RAM que Windows no le puede quitar. Hace falta un permiso que
/// tiene cualquier usuario, pero que hay que encender.
pub fn hold_ram() -> io::Result<()> {
    const MB: usize = 1 << 20;
    unsafe {
        let own = GetCurrentProcess();
        let mut token = null_mut();
        if OpenProcessToken(own, TOKEN_ADJUST_PRIVILEGES, &mut token) == 0 {
            return Err(io::Error::last_os_error());
        }
        let token = Handle(token);
        let mut luid: LUID = zeroed();
        let name = wide("SeIncreaseWorkingSetPrivilege");
        if LookupPrivilegeValueW(null(), name.as_ptr(), &mut luid) == 0 {
            return Err(io::Error::last_os_error());
        }
        let wanted = TOKEN_PRIVILEGES {
            PrivilegeCount: 1,
            Privileges: [LUID_AND_ATTRIBUTES {
                Luid: luid,
                Attributes: SE_PRIVILEGE_ENABLED,
            }],
        };
        // Devuelve que sí aunque no lo dé: lo dice el último error.
        AdjustTokenPrivileges(token.0, 0, &wanted, 0, null_mut(), null_mut());
        let given = GetLastError();
        if given != 0 {
            return Err(io::Error::from_raw_os_error(given as i32));
        }
        if SetProcessWorkingSetSizeEx(own, 16 * MB, 256 * MB, QUOTA_LIMITS_HARDWS_MIN_ENABLE) == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

fn user_buffer(process: HANDLE) -> io::Result<Vec<usize>> {
    let mut token = null_mut();
    if unsafe { OpenProcessToken(process, TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let token = Handle(token);
    let mut needed = 0;
    unsafe { GetTokenInformation(token.0, TokenUser, null_mut(), 0, &mut needed) };
    if (needed as usize) < size_of::<TOKEN_USER>() {
        return Err(io::Error::last_os_error());
    }
    let mut storage = vec![0usize; (needed as usize).div_ceil(size_of::<usize>())];
    if unsafe {
        GetTokenInformation(
            token.0,
            TokenUser,
            storage.as_mut_ptr().cast(),
            needed,
            &mut needed,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(storage)
}

fn action_handle(target: Target, rights: u32) -> io::Result<Handle> {
    let handle = open_process(target.pid, PROCESS_QUERY_LIMITED_INFORMATION | rights)?;
    same_process(&handle, target)?;
    if session_of(target.pid)? != own_session()? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "proceso de otra sesión",
        ));
    }
    let own = user_buffer(unsafe { GetCurrentProcess() })?;
    let theirs = user_buffer(handle.0)?;
    let own_sid = unsafe { (*own.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    let their_sid = unsafe { (*theirs.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    if unsafe { EqualSid(own_sid, their_sid) } == 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "proceso de otro usuario",
        ));
    }
    Ok(handle)
}

/// Tras verificar la identidad, se comprueban de nuevo la edad y la ventana.
pub fn cerrar(objetivo: Target, muestra: Instant, delante: Option<u32>) -> io::Result<()> {
    // Si cambió la ventana, hay que comprobar su grupo en otra vuelta.
    cerrar_con_foco(objetivo, muestra, || {
        foreground_pid().filter(|&pid| Some(pid) == delante)
    })
}

fn cerrar_con_foco(
    objetivo: Target,
    muestra: Instant,
    foco: impl FnOnce() -> Option<u32>,
) -> io::Result<()> {
    let handle = action_handle(objetivo, PROCESS_TERMINATE)?;
    if !crate::desborde::cierre_vigente(objetivo.pid, foco(), muestra.elapsed()) {
        return Err(io::Error::other(
            "muestra antigua o ventana activa sin descartar",
        ));
    }
    if unsafe { TerminateProcess(handle.0, 1) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub fn set_priority(target: Target, priority: Priority) -> io::Result<()> {
    let handle = action_handle(target, PROCESS_SET_INFORMATION)?;
    if unsafe { SetPriorityClass(handle.0, priority_code(priority)) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn eco_action_handle<H>(
    target: Target,
    on: bool,
    mut foreground: impl FnMut() -> Option<u32>,
    open: impl FnOnce(Target) -> io::Result<H>,
) -> io::Result<H> {
    if on && foreground() == Some(target.pid) {
        return Err(io::Error::other("el proceso pasó a primer plano"));
    }
    let handle = open(target)?;
    if on && foreground() == Some(target.pid) {
        return Err(io::Error::other("el proceso pasó a primer plano"));
    }
    Ok(handle)
}

pub fn set_qos(target: Target, qos: Qos) -> io::Result<()> {
    let handle = eco_action_handle(target, qos == Qos::Eco, foreground_pid, |t| {
        action_handle(t, PROCESS_SET_INFORMATION)
    })?;
    let speed = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    let (control, state) = match qos {
        Qos::System => (0, 0),
        Qos::Full => (speed, 0),
        Qos::Eco => (speed, speed),
    };
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: control,
        StateMask: state,
    };
    let ok = unsafe {
        SetProcessInformation(
            handle.0,
            ProcessPowerThrottling,
            (&state as *const PROCESS_POWER_THROTTLING_STATE).cast(),
            size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub fn set_memory_priority(target: Target, priority: MemoryPriority) -> io::Result<()> {
    let handle = action_handle(target, PROCESS_SET_INFORMATION)?;
    let mut info = MEMORY_PRIORITY_INFORMATION {
        MemoryPriority: memory_code(priority),
    };
    let ok = unsafe {
        SetProcessInformation(
            handle.0,
            ProcessMemoryPriority,
            (&mut info as *mut MEMORY_PRIORITY_INFORMATION).cast(),
            size_of::<MEMORY_PRIORITY_INFORMATION>() as u32,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub fn set_io(target: Target, priority: IoPriority) -> io::Result<()> {
    let handle = action_handle(target, PROCESS_SET_INFORMATION)?;
    // El 184 sólo bajaba a "muy baja" la E/S de procesos Idle: conserva esa
    // puerta para no degradar más de lo que la política CPU ya decidió.
    if priority == IoPriority::VeryLow && !matches!(read_priority(handle.0), Some(Priority::Idle)) {
        return Err(io::Error::other("la prioridad CPU dejó de ser Idle"));
    }
    let value = io_code(priority);
    let status = unsafe {
        NtSetInformationProcess(
            handle.0,
            PROCESS_IO_PRIORITY,
            (&value as *const u32).cast(),
            size_of::<u32>() as u32,
        )
    };
    if status < 0 {
        Err(io::Error::other(format!(
            "NtSetInformationProcess(I/O): NTSTATUS {:08X}",
            status as u32
        )))
    } else {
        Ok(())
    }
}

pub struct Metrics {
    pub working_set: u64,
    pub peak_working_set: u64,
    pub private_bytes: u64,
    pub cpu_100ns: u64,
}

pub fn metrics() -> io::Result<Metrics> {
    let handle = unsafe { GetCurrentProcess() };
    let memory = memory_counters(handle)?;
    Ok(Metrics {
        working_set: memory.WorkingSetSize as u64,
        peak_working_set: memory.PeakWorkingSetSize as u64,
        private_bytes: memory.PrivateUsage as u64,
        cpu_100ns: process_times(handle)?.1,
    })
}

/// Mientras viva, no hay otro con ese nombre en esta sesión.
pub struct OnlyOne(#[expect(dead_code, reason = "se suelta al salir")] Handle);

/// `None` si ya hay uno.
pub fn only_one(name: &str) -> io::Result<Option<OnlyOne>> {
    const ALREADY_EXISTS: u32 = 183;
    let name = wide(&format!("Local\\tg_trader_gemini_{name}"));
    let handle = unsafe { CreateMutexW(null(), 0, name.as_ptr()) };
    let error = unsafe { GetLastError() };
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    let handle = Handle(handle);
    Ok((error != ALREADY_EXISTS).then_some(OnlyOne(handle)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::process::{Child, Command, Stdio};

    const OTHER: Target = Target { pid: 1, created: 1 };

    #[test]
    fn eco_rejects_foreground_before_opening_the_action_handle() {
        let error = eco_action_handle::<()>(
            OTHER,
            true,
            || Some(OTHER.pid),
            |_| panic!("must not open an action handle for the foreground process"),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "el proceso pasó a primer plano");
    }

    #[test]
    fn eco_rechecks_foreground_under_the_handle_and_drops_it_on_focus_change() {
        struct ObservedHandle<'a>(&'a RefCell<Vec<&'static str>>);
        impl Drop for ObservedHandle<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().push("drop");
            }
        }
        let events = RefCell::new(Vec::new());
        let mut focus = [None, Some(OTHER.pid)].into_iter();
        let error = eco_action_handle(
            OTHER,
            true,
            || {
                events.borrow_mut().push("foreground");
                focus.next().unwrap()
            },
            |_| {
                events.borrow_mut().push("open");
                Ok(ObservedHandle(&events))
            },
        )
        .err()
        .expect("focus change accepted");
        assert_eq!(error.to_string(), "el proceso pasó a primer plano");
        assert_eq!(
            *events.borrow(),
            ["foreground", "open", "foreground", "drop"]
        );
    }

    #[test]
    fn eco_allows_a_process_that_stays_in_the_background() {
        let checks = Cell::new(0);
        let opened = Cell::new(false);
        eco_action_handle(
            OTHER,
            true,
            || {
                checks.set(checks.get() + 1);
                Some(OTHER.pid + 1)
            },
            |_| {
                opened.set(true);
                Ok(())
            },
        )
        .unwrap();
        assert!(opened.get());
        assert_eq!(checks.get(), 2);
    }

    #[test]
    fn eco_can_be_cleared_without_rejecting_the_foreground_process() {
        eco_action_handle(
            OTHER,
            false,
            || panic!("clearing EcoQoS must not be blocked by foreground checks"),
            |_| Ok(()),
        )
        .unwrap();
    }

    #[test]
    fn eco_propagates_action_handle_validation_errors_without_a_second_focus_check() {
        let checks = Cell::new(0);
        let error = eco_action_handle::<()>(
            OTHER,
            true,
            || {
                checks.set(checks.get() + 1);
                None
            },
            |_| {
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "identity rejected",
                ))
            },
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(checks.get(), 1);
    }

    fn classify(args: &[&str]) -> Launcher {
        script_launcher(
            &args
                .iter()
                .map(|arg| String::from(*arg))
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn reconoce_wrappers_por_file() {
        assert!(matches!(
            classify(&[
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                r"C:\Muestra\Supervisor_V2.ps1"
            ]),
            Launcher::CaptureSupervisor
        ));
        assert!(matches!(
            classify(&["pwsh.exe", "-file", r"C:\Muestra\52_despachador.ps1"]),
            Launcher::Dispatcher
        ));
        assert!(matches!(
            classify(&[
                "powershell.exe",
                "-File",
                r"C:\Muestra\guardian_memoria.ps1"
            ]),
            Launcher::MemoryGuardian
        ));
    }

    #[test]
    fn no_clasifica_argumentos_de_comando_o_scripts_ajenos() {
        assert!(matches!(
            classify(&[
                "powershell.exe",
                "-Command",
                "any",
                "-File",
                r"C:\Muestra\supervisor_v2.ps1"
            ]),
            Launcher::Other
        ));
        assert!(matches!(
            classify(&[
                "powershell.exe",
                "-File",
                r"C:\Muestra\no_supervisor_v2.ps1"
            ]),
            Launcher::Other
        ));
    }

    /// Un proceso de verdad que sólo espera: la propia prueba, dormida.
    struct Sleeper(Child);

    impl Sleeper {
        fn new() -> Self {
            let me = std::env::current_exe().unwrap();
            let child = Command::new(me)
                .args([
                    "windows::tests::duerme_para_otra_prueba",
                    "--ignored",
                    "--exact",
                ])
                .args(["--test-threads=1"])
                .env("TG_DUERME", "1")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("la prueba se puede lanzar a sí misma");
            std::thread::sleep(std::time::Duration::from_millis(300));
            Self(child)
        }

        fn target(&self) -> Target {
            let handle = open_process(self.0.id(), PROCESS_QUERY_LIMITED_INFORMATION).unwrap();
            Target {
                pid: self.0.id(),
                created: process_times(handle.0).unwrap().0,
            }
        }
    }

    impl Drop for Sleeper {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    #[ignore = "es el proceso que usan las demás"]
    fn duerme_para_otra_prueba() {
        if std::env::var_os("TG_DUERME").is_some() {
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    }

    #[test]
    fn a_real_process_takes_every_setting_and_gives_it_back() {
        let sleeper = Sleeper::new();
        let target = sleeper.target();
        // Windows Server 2022, el de GitHub, deja poner el modo de bajo consumo y no dice cuál tiene un proceso.
        let says_qos = settings(target).unwrap().qos.is_some();
        let put = |priority, qos, memory, io| {
            set_priority(target, priority).unwrap();
            // Wine no sabe de estas tres: allí basta con que no rompan nada.
            let rest = [
                set_qos(target, qos),
                set_memory_priority(target, memory),
                set_io(target, io),
            ];
            assert!(on_wine() || rest.iter().all(Result::is_ok), "{rest:?}");
            let seen = settings(target).unwrap();
            assert_eq!(seen.priority, Some(priority));
            if !on_wine() {
                assert_eq!(seen.qos, says_qos.then_some(qos));
                assert_eq!(seen.memory, Some(memory_code(memory)));
                assert_eq!(seen.io, Some(io_code(io)));
            }
        };
        put(
            Priority::Idle,
            Qos::Eco,
            MemoryPriority::Low,
            IoPriority::VeryLow,
        );
        put(
            Priority::BelowNormal,
            Qos::Eco,
            MemoryPriority::Low,
            IoPriority::Low,
        );
        assert!(
            set_io(target, IoPriority::VeryLow).is_err(),
            "sólo a quien ya va en Idle"
        );
        put(
            Priority::AboveNormal,
            Qos::Full,
            MemoryPriority::Normal,
            IoPriority::Normal,
        );
    }

    #[test]
    fn a_pid_that_changed_hands_is_never_touched() {
        let sleeper = Sleeper::new();
        let mut target = sleeper.target();
        target.created += 1;
        assert!(settings(target).is_err());
        assert!(set_priority(target, Priority::Idle).is_err());
        assert!(cerrar_con_foco(target, Instant::now(), || Some(std::process::id())).is_err());
        target.created -= 1;
        assert!(settings(target).is_ok());
    }

    #[test]
    fn only_the_chosen_process_is_closed() {
        let (mut one, mut other) = (Sleeper::new(), Sleeper::new());
        let elegido = one.target();
        assert!(cerrar_con_foco(elegido, Instant::now(), || None).is_err());
        assert!(cerrar_con_foco(elegido, Instant::now(), || Some(elegido.pid)).is_err());
        assert!(one.0.try_wait().unwrap().is_none());
        cerrar_con_foco(elegido, Instant::now(), || Some(std::process::id())).unwrap();
        assert_eq!(one.0.wait().unwrap().code(), Some(1));
        assert!(other.0.try_wait().unwrap().is_none());
    }

    #[test]
    fn the_list_has_this_process_as_it_is() {
        let sleeper = Sleeper::new();
        let target = sleeper.target();
        let mut lister = Lister::default();
        for _ in 0..3 {
            let rows = lister.list().unwrap();
            let row = rows
                .iter()
                .find(|f| f.pid == target.pid)
                .expect("el recién nacido está");
            assert_eq!(row.creado, target.created);
            assert_eq!(row.padre, std::process::id());
            assert_eq!(row.sesion, own_session().unwrap());
            assert!(row.privado > 0 && row.en_ram > 0, "{row:?}");
            assert!(rows.iter().any(|f| f.pid == std::process::id()));
        }
        let me = card(target, "loquesea");
        assert_eq!(me.launcher, Some(Launcher::Other));
        assert_eq!(
            me.path.unwrap().file_name(),
            std::env::current_exe().unwrap().file_name()
        );
    }

    #[test]
    fn a_console_says_which_script_it_runs() {
        let folder = std::env::temp_dir().join("guardian guion");
        std::fs::create_dir_all(&folder).unwrap();
        let script = folder.join("espera un poco.cmd");
        std::fs::write(&script, "@ping -n 6 127.0.0.1 >nul\r\n").unwrap();
        let mut child = std::process::Command::new("cmd")
            .arg("/c")
            .arg(&script)
            .arg("clave=abc")
            .spawn()
            .unwrap();
        let created = {
            let handle = open_process(child.id(), PROCESS_QUERY_LIMITED_INFORMATION).unwrap();
            process_times(handle.0).unwrap().0
        };
        let target = Target {
            pid: child.id(),
            created,
        };
        let seen = card(target, "cmd").script;
        let another = card(target, "notepad").script;
        child.kill().unwrap();
        child.wait().unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        // Wine no enseña la orden de otro proceso.
        if !on_wine() || seen.is_some() {
            assert_eq!(seen.as_deref(), Some("guardian guion/espera un poco.cmd"));
        }
        assert_eq!(another, None);
    }

    #[test]
    fn the_whole_machine_adds_up() {
        let m = machine().unwrap().memory;
        assert!(m.ram_libre < m.ram && m.ram > GB_IN_BYTES);
        assert!(m.usado <= m.limite && m.limite >= m.ram);
        assert!(m.paginacion_max > 0 && m.disco_libre > 0);
        assert!(m.techo() >= m.limite);
        let (limit, left) = commit().unwrap();
        assert!(left <= limit && limit.abs_diff(m.limite) < GB_IN_BYTES);
        let (busy, total) = cpu_times().unwrap();
        assert!(busy <= total && total > 0);
    }

    const GB_IN_BYTES: u64 = 1 << 30;

    #[test]
    fn asking_for_memory_and_letting_go_leaves_nothing_behind() {
        let before = metrics().unwrap().private_bytes;
        commit_and_release(256 << 20).unwrap();
        let after = metrics().unwrap().private_bytes;
        assert!(after < before + (64 << 20), "{before} {after}");
        // Más de lo que cabe en cualquier sitio: dice que no y sigue.
        assert!(commit_and_release(1 << 46).is_err());
    }

    #[test]
    fn the_spare_memory_is_spent_once_and_taken_again() {
        keep_reserve();
        assert!(spend_reserve());
        assert!(!spend_reserve(), "ya no quedaba");
        keep_reserve();
        keep_reserve();
        assert!(spend_reserve());
    }

    /// Lo dice quien lanza las pruebas en Linux.
    fn on_wine() -> bool {
        std::env::var_os("TG_WINE").is_some()
    }
}
