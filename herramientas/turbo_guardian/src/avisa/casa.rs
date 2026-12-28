//! Lo que se le pregunta a Windows sobre el portátil. Nada de esto pide
//! permisos de administrador; lo que no se deje leer queda en `None`.

use super::senales::{Luz, Ssd};
use crate::windows::wide;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::mem::{size_of, zeroed};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::ptr::{null, null_mut};
use std::{io, slice};
use windows_sys::Win32::NetworkManagement::IpHelper::{
    GetExtendedTcpTable, MIB_TCPROW_OWNER_PID, TCP_TABLE_OWNER_PID_LISTENER,
};
use windows_sys::Win32::Networking::WinHttp::{
    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_FLAG_SECURE,
    WINHTTP_OPTION_REDIRECT_POLICY, WINHTTP_OPTION_REDIRECT_POLICY_NEVER,
    WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect,
    WinHttpOpen, WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
    WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts,
};
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW,
    PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
};
use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
use windows_sys::Win32::System::Registry::{
    HKEY_LOCAL_MACHINE, KEY_READ, REG_VALUE_TYPE, RRF_RT_ANY, RegCloseKey, RegGetValueW,
    RegOpenKeyExW,
};
use windows_sys::Win32::System::SystemInformation::GetTickCount64;

pub fn luz() -> Option<Luz> {
    let mut e: SYSTEM_POWER_STATUS = unsafe { zeroed() };
    if unsafe { GetSystemPowerStatus(&mut e) } == 0 || e.ACLineStatus > 1 {
        return None;
    }
    Some(Luz {
        enchufado: e.ACLineStatus == 1,
        bateria: (e.BatteryLifePercent <= 100).then_some(e.BatteryLifePercent),
        queda: (e.BatteryLifeTime != u32::MAX).then(|| u64::from(e.BatteryLifeTime) * 1000),
        baja: 0,
    })
}

/// Bytes libres en C:.
pub fn libre() -> Option<u64> {
    let mut libre = 0;
    let ok =
        unsafe { GetDiskFreeSpaceExW(wide("C:\\").as_ptr(), &mut libre, null_mut(), null_mut()) };
    (ok != 0).then_some(libre)
}

/// Los termómetros que se dejan leer: los que publica la placa por Windows y,
/// en un ASUS, el del procesador que usa su propio programa.
pub struct Termometro {
    consulta: PDH_HQUERY,
    contador: PDH_HCOUNTER,
    asus: Option<File>,
}

impl Termometro {
    pub fn enciende() -> Self {
        let mut t = Termometro {
            consulta: null_mut(),
            contador: null_mut(),
            asus: OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(3)
                .open(r"\\.\ATKACPI")
                .ok(),
        };
        let que = wide(r"\Thermal Zone Information(*)\High Precision Temperature");
        unsafe {
            if PdhOpenQueryW(null(), 0, &mut t.consulta) == 0 {
                PdhAddEnglishCounterW(t.consulta, que.as_ptr(), 0, &mut t.contador);
            }
        }
        t
    }

    pub fn grados(&self) -> Vec<(String, f64)> {
        let mut v = self.zonas();
        v.extend(
            self.asus
                .as_ref()
                .and_then(asus)
                .map(|g| ("asus".into(), g)),
        );
        v.retain(|(_, g)| (5.0..130.0).contains(g));
        v
    }

    fn zonas(&self) -> Vec<(String, f64)> {
        // Con u64 por debajo queda alineado.
        let mut v = [0u64; 512];
        let (mut bytes, mut cuantos) = (size_of_val(&v) as u32, 0);
        let sale: *mut PDH_FMT_COUNTERVALUE_ITEM_W = v.as_mut_ptr().cast();
        unsafe {
            if PdhCollectQueryData(self.consulta) != 0
                || PdhGetFormattedCounterArrayW(
                    self.contador,
                    PDH_FMT_DOUBLE,
                    &mut bytes,
                    &mut cuantos,
                    sale,
                ) != 0
            {
                return Vec::new();
            }
            slice::from_raw_parts(sale, cuantos as usize)
                .iter()
                .filter(|z| z.FmtValue.CStatus <= 1)
                .map(|z| {
                    let largo = (0..).take_while(|&i| *z.szName.add(i) != 0).count();
                    let nombre = String::from_utf16_lossy(slice::from_raw_parts(z.szName, largo));
                    // Viene en décimas de kelvin.
                    (nombre, z.FmtValue.Anonymous.doubleValue / 10.0 - 273.15)
                })
                .collect()
        }
    }
}

/// Le pregunta a la placa de ASUS los grados del procesador, igual que G-Helper:
/// sólo lee.
fn asus(placa: &File) -> Option<f64> {
    const PREGUNTA: u32 = 0x0022_240C;
    // «DSTS», ocho bytes detrás, y qué se quiere saber: el calor del procesador.
    let pide: [u32; 4] = [0x5354_5344, 8, 0x0012_0094, 0];
    let mut sale = [0u32; 4];
    let mut bytes = 0;
    let ok = unsafe {
        DeviceIoControl(
            placa.as_raw_handle(),
            PREGUNTA,
            pide.as_ptr().cast(),
            size_of_val(&pide) as u32,
            sale.as_mut_ptr().cast(),
            size_of_val(&sale) as u32,
            &mut bytes,
            null_mut(),
        )
    };
    // Si la placa conoce la pregunta, enciende el bit 16 encima del valor.
    let grados = sale[0].checked_sub(1 << 16)?;
    (ok != 0).then(|| f64::from(grados))
}

fn valor(clave: &str, nombre: &str) -> Option<Vec<u8>> {
    let mut dato = [0u8; 64];
    let mut bytes = dato.len() as u32;
    let mut tipo: REG_VALUE_TYPE = 0;
    let hecho = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            wide(clave).as_ptr(),
            wide(nombre).as_ptr(),
            RRF_RT_ANY,
            &mut tipo,
            dato.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    (hecho == 0).then(|| dato[..bytes as usize].to_vec())
}

fn hay_clave(clave: &str) -> bool {
    let mut abierta = null_mut();
    let hecho = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            wide(clave).as_ptr(),
            0,
            KEY_READ,
            &mut abierta,
        )
    };
    if hecho == 0 {
        unsafe { RegCloseKey(abierta) };
    }
    hecho == 0
}

/// Windows tiene algo a medias y espera un reinicio.
pub fn quiere_reiniciar() -> bool {
    const DE: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion";
    hay_clave(&format!(r"{DE}\WindowsUpdate\Auto Update\RebootRequired"))
        || hay_clave(&format!(r"{DE}\Component Based Servicing\RebootPending"))
}

/// De qué hora a qué hora Windows no reinicia solo.
pub fn horas_activas() -> Option<(u32, u32)> {
    let hora = |nombre| {
        let v = valor(r"SOFTWARE\Microsoft\WindowsUpdate\UX\Settings", nombre)?;
        let h = u32::from_le_bytes(v.get(..4)?.try_into().ok()?);
        (h < 24).then_some(h)
    };
    Some((hora("ActiveHoursStart")?, hora("ActiveHoursEnd")?))
}

/// Cuánto lleva encendido, en milisegundos.
pub fn encendido() -> u64 {
    unsafe { GetTickCount64() }
}

/// La última vez que Windows se despidió bien, en milisegundos UTC.
pub fn se_despidio() -> Option<u64> {
    let v = valor(r"SYSTEM\CurrentControlSet\Control\Windows", "ShutdownTime")?;
    let ticks = u64::from_le_bytes(v.get(..8)?.try_into().ok()?);
    (ticks / 10_000).checked_sub(11_644_473_600_000)
}

/// La salud que cuenta el propio SSD (la página 2 de NVMe).
pub fn ssd() -> Option<Ssd> {
    const PREGUNTA: u32 = 0x002D_1400; // IOCTL_STORAGE_QUERY_PROPERTY
    const SALUD: usize = 512;
    // Propiedad 50 del dispositivo; NVMe, una página de registro, la 2; y dónde
    // empieza y cuánto ocupa la respuesta.
    let pide: [u32; 12] = [50, 0, 3, 2, 2, 0, 40, SALUD as u32, 0, 0, 0, 0];
    let mut v = [0u8; 48 + SALUD];
    for (b, x) in v.as_chunks_mut::<4>().0.iter_mut().zip(pide) {
        *b = x.to_le_bytes();
    }
    let disco = OpenOptions::new()
        .access_mode(0)
        .share_mode(3)
        .open(r"\\.\PhysicalDrive0")
        .ok()?;
    let dentro = v;
    let mut bytes = 0;
    let ok = unsafe {
        DeviceIoControl(
            disco.as_raw_handle(),
            PREGUNTA,
            dentro.as_ptr().cast(),
            dentro.len() as u32,
            v.as_mut_ptr().cast(),
            v.len() as u32,
            &mut bytes,
            null_mut(),
        )
    };
    if ok == 0 || (bytes as usize) < v.len() {
        return None;
    }
    salud(&v[48..])
}

fn salud(p: &[u8]) -> Option<Ssd> {
    // Son cifras de 16 bytes; con ocho sobra.
    let cifra = |i: usize| u64::from_le_bytes(p[i..i + 8].try_into().unwrap_or_default());
    let grados = f64::from(u16::from_le_bytes([p[1], p[2]])) - 273.0;
    // Una página en blanco no es un disco sano.
    (grados > 0.0 && cifra(128) > 0).then(|| Ssd {
        alarma: p[0],
        grados,
        repuesto: p[3],
        repuesto_minimo: p[4],
        gastado: p[5],
        escrito_tb: cifra(48) as f64 * 512_000.0 / 1e12,
        horas: cifra(128),
        apagones: cifra(144),
        errores: cifra(160),
    })
}

/// Los puertos en los que escucha alguno de esos procesos.
pub fn escuchan(quienes: &[u32]) -> Vec<u16> {
    let mut v = vec![0u32; 4096];
    let mut bytes = (v.len() * 4) as u32;
    let hecho = unsafe {
        GetExtendedTcpTable(
            v.as_mut_ptr().cast(),
            &mut bytes,
            0,
            2, // AF_INET
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        )
    };
    if hecho != 0 {
        return Vec::new();
    }
    let filas: *const MIB_TCPROW_OWNER_PID = v[1..].as_ptr().cast();
    let caben = (v.len() - 1) * 4 / size_of::<MIB_TCPROW_OWNER_PID>();
    let filas = unsafe { slice::from_raw_parts(filas, (v[0] as usize).min(caben)) };
    let mut puertos: Vec<u16> = filas
        .iter()
        .filter(|f| quienes.contains(&f.dwOwningPid))
        .map(|f| u16::from_be(f.dwLocalPort as u16))
        .collect();
    puertos.sort_unstable();
    puertos.dedup();
    puertos
}

struct Red(*mut c_void);

impl Red {
    fn de(h: *mut c_void) -> io::Result<Self> {
        if h.is_null() {
            Err(io::Error::last_os_error())
        } else {
            Ok(Red(h))
        }
    }
}

impl Drop for Red {
    fn drop(&mut self) {
        unsafe { WinHttpCloseHandle(self.0) };
    }
}

fn bien(ok: i32) -> io::Result<()> {
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Pide una dirección. Con `cuerpo` la manda como JSON; sin él, la lee.
/// Devuelve el código y el principio de la respuesta.
pub fn pide(url: &str, cuerpo: Option<&str>, espera_ms: i32) -> io::Result<(u16, String)> {
    let mal = || io::Error::new(io::ErrorKind::InvalidInput, "dirección que no entiendo");
    let (segura, resto) = match url.split_once("://") {
        Some(("https", r)) => (true, r),
        Some(("http", r)) => (false, r),
        _ => return Err(mal()),
    };
    let (sitio, ruta) = resto.split_at(resto.find('/').unwrap_or(resto.len()));
    let (nombre, puerto) = match sitio.split_once(':') {
        Some((n, p)) => (n, p.parse().map_err(|_| mal())?),
        None => (sitio, if segura { 443 } else { 80 }),
    };
    // Los servidores de prueba y los puertos locales nunca pasan por un proxy.
    let local = nombre == "127.0.0.1";
    #[cfg(test)]
    if !local {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "las pruebas sólo admiten el bucle local",
        ));
    }
    let ruta = if ruta.is_empty() { "/" } else { ruta };
    let datos = cuerpo.unwrap_or_default().as_bytes();
    unsafe {
        let sesion = Red::de(WinHttpOpen(
            wide("avisa/1").as_ptr(),
            if local {
                WINHTTP_ACCESS_TYPE_NO_PROXY
            } else {
                WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
            },
            null(),
            null(),
            0,
        ))?;
        bien(WinHttpSetTimeouts(
            sesion.0, espera_ms, espera_ms, espera_ms, espera_ms,
        ))?;
        let con = Red::de(WinHttpConnect(sesion.0, wide(nombre).as_ptr(), puerto, 0))?;
        let verbo = wide(if cuerpo.is_some() { "POST" } else { "GET" });
        let peticion = Red::de(WinHttpOpenRequest(
            con.0,
            verbo.as_ptr(),
            wide(ruta).as_ptr(),
            null(),
            null(),
            null(),
            if segura { WINHTTP_FLAG_SECURE } else { 0 },
        ))?;
        // La respuesta local es suficiente aunque la página redirija a otro sitio.
        let nunca = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        bien(WinHttpSetOption(
            peticion.0,
            WINHTTP_OPTION_REDIRECT_POLICY,
            (&raw const nunca).cast(),
            4,
        ))?;
        let cabeza = wide("Content-Type: application/json; charset=utf-8");
        let (cabeza, largo) = match cuerpo {
            Some(_) => (cabeza.as_ptr(), cabeza.len() as u32 - 1),
            None => (null(), 0),
        };
        bien(WinHttpSendRequest(
            peticion.0,
            cabeza,
            largo,
            datos.as_ptr().cast(),
            datos.len() as u32,
            datos.len() as u32,
            0,
        ))?;
        bien(WinHttpReceiveResponse(peticion.0, null_mut()))?;
        let (mut codigo, mut bytes) = (0u32, 4u32);
        bien(WinHttpQueryHeaders(
            peticion.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            null(),
            (&raw mut codigo).cast(),
            &mut bytes,
            null_mut(),
        ))?;
        let mut leido = vec![0u8; 64 << 10];
        let mut van = 0;
        while van < leido.len() {
            let mut n = 0;
            let queda = &mut leido[van..];
            if WinHttpReadData(
                peticion.0,
                queda.as_mut_ptr().cast(),
                queda.len() as u32,
                &mut n,
            ) == 0
                || n == 0
            {
                break;
            }
            van += n as usize;
        }
        Ok((
            codigo as u16,
            String::from_utf8_lossy(&leido[..van]).into_owned(),
        ))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    /// Un servidor que contesta una vez y devuelve lo que le pidieron.
    fn contesta(con: &'static str) -> (u16, thread::JoinHandle<String>) {
        let oido = TcpListener::bind("127.0.0.1:0").unwrap();
        let puerto = oido.local_addr().unwrap().port();
        let hilo = thread::spawn(move || {
            let (mut c, _) = oido.accept().unwrap();
            let mut todo = Vec::new();
            let mut v = [0; 4096];
            loop {
                let n = c.read(&mut v).unwrap();
                todo.extend(&v[..n]);
                let t = String::from_utf8_lossy(&todo).to_string();
                let largo = t
                    .lines()
                    .find_map(|l| l.strip_prefix("Content-Length: ")?.trim().parse().ok())
                    .unwrap_or(0);
                if t.split_once("\r\n\r\n").is_some_and(|x| x.1.len() >= largo) {
                    c.write_all(con.as_bytes()).unwrap();
                    return t;
                }
            }
        });
        (puerto, hilo)
    }

    #[test]
    fn manda_y_lee_por_la_red() {
        let (puerto, hilo) = contesta(
            "HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"id\":\"ñ\"}",
        );
        let url = format!("http://127.0.0.1:{puerto}/a/b?c=1");
        let (codigo, texto) =
            pide(&url, Some("{\"message\":\"Queda el 12 %, ñ\"}"), 5_000).unwrap();
        assert_eq!((codigo, texto.as_str()), (200, "{\"id\":\"ñ\"}"));
        let pedido = hilo.join().unwrap();
        assert!(pedido.starts_with("POST /a/b?c=1 HTTP/1.1"), "{pedido}");
        assert!(pedido.ends_with("{\"message\":\"Queda el 12 %, ñ\"}"));
        assert!(pedido.contains("application/json"));
        // Una página que protesta también está viva.
        let (puerto, hilo) =
            contesta("HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let (codigo, _) = pide(&format!("http://127.0.0.1:{puerto}"), None, 5_000).unwrap();
        assert_eq!(codigo, 400);
        assert!(hilo.join().unwrap().starts_with("GET / HTTP/1.1"));
        assert!(pide("ftp://x", None, 1_000).is_err());
        let error = pide("https://prueba.invalid/", None, 1_000).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert!(pide("http://127.0.0.1:1/", None, 2_000).is_err());
    }

    #[test]
    fn encuentra_su_propio_puerto() {
        let oido = TcpListener::bind("127.0.0.1:0").unwrap();
        let puerto = oido.local_addr().unwrap().port();
        // wine no dice de quién es cada puerto: pone un cero.
        assert!(escuchan(&[std::process::id(), 0]).contains(&puerto));
        assert!(escuchan(&[]).is_empty());
    }

    #[test]
    fn lo_que_no_hay_no_rompe_nada() {
        luz();
        assert!(libre().unwrap() > 0);
        assert!(encendido() > 0);
        for (cual, g) in Termometro::enciende().grados() {
            assert!((5.0..130.0).contains(&g), "{cual} {g}");
        }
        quiere_reiniciar();
        horas_activas();
        se_despidio();
        ssd();
    }

    #[test]
    fn lee_la_pagina_de_salud() {
        let mut p = [0u8; 512];
        assert_eq!(salud(&p), None);
        p[1..3].copy_from_slice(&318u16.to_le_bytes());
        (p[3], p[4], p[5]) = (100, 10, 7);
        p[48..56].copy_from_slice(&80_000_000u64.to_le_bytes());
        p[128..136].copy_from_slice(&9_000u64.to_le_bytes());
        p[144..152].copy_from_slice(&123u64.to_le_bytes());
        let s = salud(&p).unwrap();
        assert_eq!(
            (s.grados, s.gastado, s.repuesto, s.repuesto_minimo),
            (45.0, 7, 100, 10)
        );
        assert_eq!((s.horas, s.apagones, s.errores), (9_000, 123, 0));
        assert!((s.escrito_tb - 40.96).abs() < 0.01);
    }
}
