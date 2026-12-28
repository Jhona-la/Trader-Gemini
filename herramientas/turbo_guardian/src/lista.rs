//! La lista de procesos que da Windows de una sola vez
//! (NtQuerySystemInformation, SystemProcessInformation), sin abrir ninguno.
//! Trae también la memoria de los que no se dejan abrir: los de otro usuario
//! y los del sistema. Aquí sólo se leen los bytes; quien llama a Windows es
//! `windows.rs`.

/// Un proceso en el momento de la lista. Tiempos en unidades de 100 ns.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Fila {
    pub pid: u32,
    pub padre: u32,
    pub sesion: u32,
    /// En minúsculas y sin `.exe`.
    pub nombre: String,
    pub creado: u64,
    pub cpu: u64,
    /// Memoria comprometida que sólo es suya.
    pub privado: u64,
    pub en_ram: u64,
    /// Páginas que tuvo que traer del disco desde que nació.
    pub del_disco: u32,
}

/// Lo que ocupa cada proceso antes de su lista de hilos, en 64 bits.
const CABECERA: usize = 256;

/// Lee la lista. `base` es la dirección que tenía el búfer cuando Windows lo
/// llenó: los nombres vienen como punteros a dentro de él. `None` si algo no
/// cuadra: mejor no saber que actuar sobre un proceso equivocado.
pub fn leer(datos: &[u8], base: usize) -> Option<Vec<Fila>> {
    let mut filas = Vec::new();
    let mut inicio = 0usize;
    loop {
        let fila = datos.get(inicio..inicio.checked_add(CABECERA)?)?;
        let u32_en = |i: usize| u32::from_le_bytes(fila[i..i + 4].try_into().unwrap());
        let u64_en = |i: usize| u64::from_le_bytes(fila[i..i + 8].try_into().unwrap());
        let nombre = nombre(
            datos,
            base,
            u16::from_le_bytes([fila[56], fila[57]]),
            u64_en(64),
        )?;
        filas.push(Fila {
            pid: u64_en(80) as u32,
            padre: u64_en(88) as u32,
            sesion: u32_en(100),
            nombre,
            creado: u64_en(32),
            cpu: u64_en(40) + u64_en(48),
            privado: match u64_en(200) {
                0 => u64_en(184),
                privado => privado,
            },
            en_ram: u64_en(144),
            del_disco: u32_en(16),
        });
        match u32_en(0) as usize {
            0 => return Some(filas),
            salto if salto < CABECERA => return None,
            salto => inicio = inicio.checked_add(salto)?,
        }
    }
}

fn nombre(datos: &[u8], base: usize, bytes: u16, puntero: u64) -> Option<String> {
    if bytes == 0 {
        return Some(String::new());
    }
    let desde = usize::try_from(puntero).ok()?.checked_sub(base)?;
    let texto = datos.get(desde..desde.checked_add(usize::from(bytes))?)?;
    let letras: Vec<u16> = texto
        .as_chunks()
        .0
        .iter()
        .map(|&par| u16::from_le_bytes(par))
        .collect();
    Some(sin_exe(&String::from_utf16_lossy(&letras)))
}

/// El nombre como lo usa todo el guardián: en minúsculas y sin `.exe`.
pub fn sin_exe(nombre: &str) -> String {
    let mut nombre = nombre.to_ascii_lowercase();
    if nombre.ends_with(".exe") {
        nombre.truncate(nombre.len() - 4);
    }
    nombre
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const BASE: usize = 0x7000_0000;

    /// Una entrada como las de Windows: cabecera, dos hilos de relleno y el
    /// nombre detrás.
    fn entrada(desde: usize, fila: &Fila, archivo: &str, ultima: bool) -> Vec<u8> {
        let letras: Vec<u8> = archivo.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let nombre = CABECERA + 160;
        let largo = (nombre + letras.len()).next_multiple_of(8);
        let mut b = vec![0u8; largo];
        let mut pon = |i: usize, v: &[u8]| b[i..i + v.len()].copy_from_slice(v);
        pon(0, &(if ultima { 0 } else { largo as u32 }).to_le_bytes());
        pon(4, &2u32.to_le_bytes());
        pon(16, &fila.del_disco.to_le_bytes());
        pon(32, &fila.creado.to_le_bytes());
        pon(40, &(fila.cpu / 2).to_le_bytes());
        pon(48, &(fila.cpu - fila.cpu / 2).to_le_bytes());
        pon(56, &(letras.len() as u16).to_le_bytes());
        pon(64, &((BASE + desde + nombre) as u64).to_le_bytes());
        pon(80, &u64::from(fila.pid).to_le_bytes());
        pon(88, &u64::from(fila.padre).to_le_bytes());
        pon(100, &fila.sesion.to_le_bytes());
        pon(144, &fila.en_ram.to_le_bytes());
        pon(200, &fila.privado.to_le_bytes());
        pon(nombre, &letras);
        b
    }

    fn dos() -> (Vec<Fila>, Vec<u8>) {
        let filas = vec![
            Fila {
                pid: 0,
                nombre: String::new(),
                cpu: 7,
                ..Fila::default()
            },
            Fila {
                pid: 18380,
                padre: 45488,
                sesion: 1,
                nombre: "captura_v2".into(),
                creado: 134_000_000_000_000_001,
                cpu: 1_000_001,
                privado: 700 << 20,
                en_ram: 400 << 20,
                del_disco: 12,
            },
        ];
        let mut datos = entrada(0, &filas[0], "", false);
        datos.extend(entrada(datos.len(), &filas[1], "Captura_V2.EXE", true));
        (filas, datos)
    }

    #[test]
    fn lee_lo_que_escribe_windows() {
        let (filas, datos) = dos();
        assert_eq!(leer(&datos, BASE), Some(filas));
    }

    #[test]
    fn una_lista_cortada_o_con_un_puntero_ajeno_no_se_lee() {
        let (_, datos) = dos();
        for corte in [0, 100, datos.len() - 40] {
            assert_eq!(leer(&datos[..corte], BASE), None, "cortada en {corte}");
        }
        // El nombre apuntaría antes del búfer.
        assert_eq!(leer(&datos, BASE + datos.len()), None);
        // Un salto que cae dentro de la misma entrada.
        let mut mala = datos;
        mala[0..4].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(leer(&mala, BASE), None);
    }

    #[test]
    fn si_windows_no_da_las_paginas_privadas_se_usa_el_otro_contador() {
        let (_, mut datos) = dos();
        let segunda = datos.len() - (CABECERA + 160 + 28usize).next_multiple_of(8);
        datos[segunda + 184..segunda + 192].copy_from_slice(&99u64.to_le_bytes());
        datos[segunda + 200..segunda + 208].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(leer(&datos, BASE).unwrap()[1].privado, 99);
    }
}
