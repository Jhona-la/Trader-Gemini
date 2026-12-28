//! Cuánto espera por el procesador lo que tiene que ir primero. Cuatro veces
//! por segundo, con la misma prioridad que la grabación, se duerme un momento,
//! mira cuánto tarde lo despertaron y cronometra una cuenta que siempre es la
//! misma. Lo primero dice si las decisiones esperan; lo segundo, a qué
//! velocidad está calculando la máquina.

use std::sync::{Arc, Mutex};

/// Tiempos en microsegundos por tramos: exactos hasta 16 y después ocho por
/// cada doblez, así que un tramo nunca se pasa del valor en más de una octava
/// parte.
#[derive(Clone)]
pub struct Tiempos {
    tramos: [u32; TRAMOS],
    cuantos: u32,
    pub peor: u32,
}

const TRAMOS: usize = 16 + 28 * 8;

impl Default for Tiempos {
    fn default() -> Self {
        Self {
            tramos: [0; TRAMOS],
            cuantos: 0,
            peor: 0,
        }
    }
}

fn tramo(us: u32) -> usize {
    if us < 16 {
        return us as usize;
    }
    let doblez = us.ilog2();
    let octavo = (us >> (doblez - 3)) & 7;
    16 + (doblez as usize - 4) * 8 + octavo as usize
}

/// El mayor valor que cae en el tramo.
fn hasta(tramo: usize) -> u32 {
    if tramo < 16 {
        return tramo as u32;
    }
    let (doblez, octavo) = ((tramo - 16) / 8 + 4, (tramo - 16) % 8);
    (((octavo as u64 + 9) << (doblez - 3)) - 1) as u32
}

impl Tiempos {
    pub fn anota(&mut self, us: u32) {
        self.tramos[tramo(us)] += 1;
        self.cuantos += 1;
        self.peor = self.peor.max(us);
    }

    /// El tiempo que no pasan `por_mil` de cada mil; `None` si no hay ninguno.
    pub fn cuantil(&self, por_mil: u32) -> Option<u32> {
        let toca = (u64::from(self.cuantos) * u64::from(por_mil)).div_ceil(1_000);
        let mut van = 0;
        (0..TRAMOS)
            .find(|&t| {
                van += u64::from(self.tramos[t]);
                van > 0 && van >= toca
            })
            .map(|t| hasta(t).min(self.peor))
    }
}

#[derive(Clone, Default)]
pub struct Medido {
    pub espera: Tiempos,
    pub cuenta: Tiempos,
}

/// Lo medido desde la última vez que se recogió.
#[derive(Clone, Default)]
pub struct Sonda(Arc<Mutex<Medido>>);

impl Sonda {
    pub fn recoge(&self) -> Medido {
        std::mem::take(&mut self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn anota(&self, espera_us: u32, cuenta_us: u32) {
        let mut medido = self.0.lock().unwrap_or_else(|e| e.into_inner());
        medido.espera.anota(espera_us);
        medido.cuenta.anota(cuenta_us);
    }
}

/// La cuenta de siempre: 30.000 pasos encadenados, unos 40 millonésimas de
/// segundo a toda velocidad. Cada paso necesita el anterior, así que tarda lo
/// que diga la frecuencia del procesador y nada más.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn cuenta_fija(semilla: u64) -> u64 {
    (0..30_000).fold(semilla | 1, |x, _| {
        let x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^ (x >> 29)
    })
}

#[cfg(windows)]
pub fn enciende() -> std::io::Result<Sonda> {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    const CADA: Duration = Duration::from_millis(250);
    let sonda = Sonda::default();
    let suya = sonda.clone();
    let reloj = reloj::Reloj::nuevo()?;
    std::thread::Builder::new()
        .name("sonda".into())
        .spawn(move || {
            let us = |d: Duration| u32::try_from(d.as_micros()).unwrap_or(u32::MAX);
            let mut semilla = 1;
            loop {
                let antes = Instant::now();
                if reloj.espera(CADA).is_err() {
                    return;
                }
                let despierto = Instant::now();
                semilla = black_box(cuenta_fija(black_box(semilla)));
                suya.anota(
                    us((despierto - antes).saturating_sub(CADA)),
                    us(despierto.elapsed()),
                );
            }
        })?;
    Ok(sonda)
}

/// Cuánto tarda la cuenta de siempre a toda velocidad y en modo ahorro, en
/// microsegundos: lo que cuesta en este PC poner a ahorrar a quien calcula.
#[cfg(windows)]
pub fn mide_ahorro() -> std::io::Result<(f64, f64)> {
    use crate::policy::Qos;
    use crate::windows;
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let yo = windows::own_target()?;
    let mut tardan = [Vec::new(), Vec::new()];
    let mut semilla = 1;
    // Alternando, para que otro programa que entre a mitad pese en los dos.
    for vuelta in 0..6 {
        let ahorro = vuelta % 2;
        windows::set_qos(yo, [Qos::Full, Qos::Eco][ahorro])?;
        let empieza = Instant::now();
        while empieza.elapsed() < Duration::from_millis(1_500) {
            let antes = Instant::now();
            semilla = black_box(cuenta_fija(black_box(semilla)));
            // El procesador tarda un poco en cambiar de velocidad.
            if empieza.elapsed() > Duration::from_millis(500) {
                tardan[ahorro].push(antes.elapsed().as_secs_f64() * 1e6);
            }
        }
    }
    windows::set_qos(yo, Qos::Full)?;
    let [mut normal, mut ahorro] = tardan;
    let mediana = |v: &mut Vec<f64>| {
        v.sort_unstable_by(f64::total_cmp);
        v[v.len() / 2]
    };
    Ok((mediana(&mut normal), mediana(&mut ahorro)))
}

#[cfg(windows)]
mod reloj {
    use std::io;
    use std::ptr::null;
    use std::time::Duration;
    use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE, SetWaitableTimer,
        TIMER_ALL_ACCESS, WaitForSingleObject,
    };

    /// Un despertador de medio milisegundo. El de `sleep` va a 15,6 y taparía
    /// justo lo que se quiere medir. Vive lo que el programa: no se cierra.
    pub struct Reloj(HANDLE);

    // El HANDLE sólo lo usa el hilo de la sonda.
    unsafe impl Send for Reloj {}

    impl Reloj {
        pub fn nuevo() -> io::Result<Self> {
            for detalle in [CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, 0] {
                let reloj =
                    unsafe { CreateWaitableTimerExW(null(), null(), detalle, TIMER_ALL_ACCESS) };
                if !reloj.is_null() {
                    return Ok(Self(reloj));
                }
            }
            Err(io::Error::last_os_error())
        }

        pub fn espera(&self, cuanto: Duration) -> io::Result<()> {
            // Negativo: desde ahora, en 100 ns.
            let en = -((cuanto.as_nanos() / 100) as i64);
            unsafe {
                if SetWaitableTimer(self.0, &en, 0, None, null(), 0) == 0
                    || WaitForSingleObject(self.0, INFINITE) != WAIT_OBJECT_0
                {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn los_tramos_van_seguidos_y_no_se_pasan_de_un_octavo() {
        let mut anterior = None;
        for us in (0..5_000).chain([65_535, 1 << 20, 30_000_000, u32::MAX - 1, u32::MAX]) {
            let t = tramo(us);
            assert!(t < TRAMOS && Some(t) >= anterior, "{us}");
            anterior = Some(t);
            let tope = hasta(t);
            assert!(
                tope >= us && u64::from(tope) * 8 <= u64::from(us) * 9 + 8,
                "{us} {tope}"
            );
        }
    }

    #[test]
    fn los_cuantiles_salen_de_lo_anotado() {
        let mut t = Tiempos::default();
        assert_eq!(t.cuantil(500), None);
        for us in 1..=1_000 {
            t.anota(us);
        }
        t.anota(80_000);
        let mitad = t.cuantil(500).unwrap();
        assert!((501..=575).contains(&mitad), "{mitad}");
        let casi_todos = t.cuantil(990).unwrap();
        assert!((991..=1_100).contains(&casi_todos), "{casi_todos}");
        assert_eq!(t.cuantil(1_000), Some(80_000));
    }

    #[test]
    fn recoger_deja_la_sonda_a_cero() {
        let sonda = Sonda::default();
        sonda.anota(5, 40);
        assert_eq!(sonda.recoge().espera.cuantil(500), Some(5));
        assert_eq!(sonda.recoge().espera.cuantil(500), None);
    }

    #[test]
    fn la_cuenta_siempre_da_lo_mismo() {
        assert_eq!(cuenta_fija(1), cuenta_fija(1));
        assert_ne!(cuenta_fija(1), cuenta_fija(3));
    }
}
