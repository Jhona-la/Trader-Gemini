//! Cuánta memoria queda de verdad y para cuánto alcanza.
//!
//! Lo que se desborda no es la RAM sino lo comprometido: RAM más archivo de
//! paginación. Cuando se acaba, a cualquier programa le puede fallar pedir
//! memoria y Windows se congela, como el 6 de diciembre de 2026. El archivo lo
//! agranda Windows solo, hasta tres veces la RAM y sin pasar de un octavo del
//! disco, así que hay dos huecos: el de ahora mismo y el que queda hasta ese
//! techo.
//! <https://learn.microsoft.com/troubleshoot/windows-client/performance/introduction-to-the-page-file>

use std::collections::VecDeque;

pub const GB: u64 = 1 << 30;

/// De lo libre en el disco, lo que no se cuenta para agrandar la memoria: es
/// de la grabación.
const DISCO_DE_LA_GRABACION: u64 = 40 * GB;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Medida {
    pub ram: u64,
    pub ram_libre: u64,
    pub usado: u64,
    pub limite: u64,
    /// Lo que mide hoy el archivo de paginación y hasta dónde puede crecer.
    pub paginacion: u64,
    pub paginacion_max: u64,
    pub disco_libre: u64,
}

impl Medida {
    pub fn techo(&self) -> u64 {
        let crece = self.paginacion_max.saturating_sub(self.paginacion);
        let cabe = self.disco_libre.saturating_sub(DISCO_DE_LA_GRABACION);
        self.limite + crece.min(cabe)
    }

    /// Lo que se puede pedir sin que Windows tenga que agrandar nada.
    pub fn hueco_ya(&self) -> u64 {
        self.limite.saturating_sub(self.usado)
    }

    pub fn hueco(&self) -> u64 {
        self.techo().saturating_sub(self.usado)
    }
}

/// Hasta dónde crece un archivo de paginación que administra Windows.
pub fn maximo_automatico(ram: u64, disco: u64) -> u64 {
    (3 * ram).max(4 * GB).min(disco / 8)
}

/// Lo que dice el registro de Windows (`PagingFiles`) sobre el tamaño del
/// archivo: `None` si lo administra él; si no, el máximo puesto a mano. Cada
/// línea es `C:\pagefile.sys <inicial> <máximo>`, en MB, y sin números o con
/// ceros manda Windows.
pub fn maximo_a_mano(lineas: &[String]) -> Option<u64> {
    let mut suma = 0;
    for linea in lineas.iter().filter(|l| !l.trim().is_empty()) {
        let mut campos = linea.rsplit(char::is_whitespace);
        let maximo = campos.next().and_then(|c| c.parse::<u64>().ok());
        let inicial = campos.next().and_then(|c| c.parse::<u64>().ok());
        match (inicial, maximo) {
            (Some(_), Some(mb)) if mb > 0 => suma += mb << 20,
            _ => return None,
        }
    }
    (suma > 0).then_some(suma)
}

/// Un punto por minuto de lo comprometido, el último día.
#[derive(Default)]
pub struct Ritmo {
    puntos: VecDeque<(u64, f64)>,
}

/// Con cuántos puntos se mide cada ventana: bastan y las parejas no pesan.
const PUNTOS: usize = 48;

impl Ritmo {
    pub fn anota(&mut self, minuto: u64, usado: u64) {
        if self.puntos.back().is_some_and(|&(m, _)| m >= minuto) {
            return;
        }
        self.puntos.push_back((minuto, usado as f64 / GB as f64));
        while self
            .puntos
            .front()
            .is_some_and(|&(m, _)| m + 1_450 < minuto)
        {
            self.puntos.pop_front();
        }
    }

    /// GB por hora en las últimas `horas`: la mediana de la pendiente entre
    /// todas las parejas, que un salto suelto no mueve. `None` si no hay datos
    /// de casi toda la ventana o si no sube con rumbo.
    pub fn por_hora(&self, horas: u64) -> Option<f64> {
        let &(ahora, _) = self.puntos.back()?;
        let desde = ahora.saturating_sub(horas * 60);
        let ventana: Vec<_> = self.puntos.iter().filter(|p| p.0 >= desde).collect();
        if ventana.len() < 20 || (ahora - ventana[0].0) * 10 < horas * 60 * 9 {
            return None;
        }
        let paso = ventana.len().div_ceil(PUNTOS);
        let puntos: Vec<_> = ventana.into_iter().rev().step_by(paso).collect();
        let mut pendientes = Vec::with_capacity(puntos.len() * puntos.len() / 2);
        for (i, b) in puntos.iter().enumerate() {
            for a in &puntos[i + 1..] {
                pendientes.push((b.1 - a.1) * 60.0 / (b.0 - a.0) as f64);
            }
        }
        pendientes.sort_unstable_by(f64::total_cmp);
        // Tres de cada cuatro parejas subiendo, y en una sola hora nueve de cada
        // diez: lo demás es ir y venir.
        let bajan = pendientes.len() / if horas == 1 { 10 } else { 4 };
        let rumbo = pendientes[bajan] > 0.0;
        let mediana = pendientes[pendientes.len() / 2];
        (rumbo && mediana > 0.05).then_some(mediana)
    }

    /// Horas hasta el techo al ritmo de la última hora, de las últimas seis y
    /// del último día: la que antes llegue.
    pub fn horas(&self, hueco: u64) -> Option<f64> {
        [1, 6, 24]
            .into_iter()
            .filter_map(|h| self.por_hora(h))
            .map(|ritmo| hueco as f64 / GB as f64 / ritmo)
            .min_by(f64::total_cmp)
    }
}

/// Con menos sitio que este hasta el techo ya hay que estar atento.
pub const POCO_SITIO: u64 = 24 * GB;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Nivel {
    #[default]
    Bien,
    Atento,
    Alto,
    Critico,
}

impl Nivel {
    pub fn texto(self) -> &'static str {
        match self {
            Nivel::Bien => "bien",
            Nivel::Atento => "atento",
            Nivel::Alto => "alto",
            Nivel::Critico => "critico",
        }
    }

    /// Los cortes salen de los 47 días medidos hasta el 27 de diciembre de
    /// 2026. En cinco minutos lo comprometido sube a veces 9 GB: con menos de
    /// eso hasta el techo ya no hay tiempo de mirar. `ram_libre` es la mediana
    /// de los últimos dos minutos.
    pub fn de(hueco: u64, horas: Option<f64>, ram_libre: u64) -> Self {
        let horas = horas.unwrap_or(f64::INFINITY);
        let corte = |sitio: u64, menos_de: f64, ram_mb: u64| {
            hueco < sitio || horas < menos_de || ram_libre < ram_mb << 20
        };
        if hueco < 9 * GB || ram_libre < 200 << 20 {
            Nivel::Critico
        } else if corte(16 * GB, 8.0, 500) {
            Nivel::Alto
        } else if corte(POCO_SITIO, 36.0, 900) {
            Nivel::Atento
        } else {
            Nivel::Bien
        }
    }
}

/// El nivel que se enseña, sin que suba y baje a cada rato. Lo que ya falta se
/// dice al momento; lo que sólo se ve venir por el ritmo, a los cinco minutos
/// de verlo; y para bajar tiene que llevar diez minutos mejor.
#[derive(Default)]
pub struct Escalon {
    nivel: Nivel,
    viene_desde: Option<u64>,
    mejor_desde: Option<u64>,
}

impl Escalon {
    pub fn mira(&mut self, minuto: u64, hueco: u64, horas: Option<f64>, ram_libre: u64) -> Nivel {
        let ya = Nivel::de(hueco, None, ram_libre);
        let viene = Nivel::de(hueco, horas, ram_libre);
        if viene == ya {
            self.viene_desde = None;
        }
        let pronto = viene > ya && minuto < *self.viene_desde.get_or_insert(minuto) + 5;
        let toca = if pronto { ya } else { viene };
        if toca < self.nivel && minuto < *self.mejor_desde.get_or_insert(minuto) + 10 {
            return self.nivel;
        }
        self.mejor_desde = None;
        self.nivel = toca;
        toca
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const RAM: u64 = 25_108_381_696;
    const DISCO: u64 = 998_155_218_944;

    fn hoy() -> Medida {
        Medida {
            ram: RAM,
            ram_libre: 3 * GB,
            usado: 50 * GB,
            limite: RAM + 31 * GB,
            paginacion: 31 * GB,
            paginacion_max: maximo_automatico(RAM, DISCO),
            disco_libre: 186 * GB,
        }
    }

    #[test]
    fn el_techo_cuenta_lo_que_windows_todavia_puede_agrandar() {
        let m = hoy();
        assert_eq!(m.paginacion_max, 3 * RAM);
        assert_eq!(m.techo(), 4 * RAM);
        assert_eq!(m.hueco_ya(), RAM - 19 * GB);
        assert_eq!(m.hueco(), 4 * RAM - 50 * GB);
        // Sin sitio en el disco no hay más que lo que ya se tiene.
        let lleno = Medida {
            disco_libre: 39 * GB,
            ..m
        };
        assert_eq!(lleno.techo(), lleno.limite);
        // Y con poco, sólo hasta donde empieza lo de la grabación.
        let justo = Medida {
            disco_libre: 45 * GB,
            ..m
        };
        assert_eq!(justo.techo(), justo.limite + 5 * GB);
    }

    #[test]
    fn el_registro_dice_quien_manda_en_la_paginacion() {
        let linea = |t: &str| vec![t.to_string()];
        assert_eq!(maximo_a_mano(&linea(r"?:\pagefile.sys")), None);
        assert_eq!(maximo_a_mano(&linea(r"C:\pagefile.sys 0 0")), None);
        assert_eq!(
            maximo_a_mano(&linea(r"C:\pagefile.sys 8192 65536")),
            Some(64 * GB)
        );
        assert_eq!(maximo_a_mano(&[]), None);
    }

    /// Sube `por_hora` GB cada hora con un serrucho de medio GB encima.
    fn subiendo(por_hora: f64, minutos: u64) -> Ritmo {
        let mut r = Ritmo::default();
        for m in 0..minutos {
            let serrucho = if m % 7 < 3 { 0.5 } else { 0.0 };
            let gb = 40.0 + por_hora * m as f64 / 60.0 + serrucho;
            r.anota(m, (gb * GB as f64) as u64);
        }
        r
    }

    #[test]
    fn la_fuga_del_6_de_diciembre_se_ve_en_la_primera_hora() {
        let r = subiendo(2.8, 61);
        let ritmo = r.por_hora(1).unwrap();
        assert!((ritmo - 2.8).abs() < 0.3, "{ritmo}");
        assert_eq!(r.por_hora(6), None, "todavía no hay seis horas");
        let horas = r.horas(47 * GB).unwrap();
        assert!((15.0..19.0).contains(&horas), "{horas}");
        assert_eq!(Nivel::de(47 * GB, Some(horas), 2 * GB), Nivel::Atento);
    }

    #[test]
    fn ir_y_venir_no_es_crecer() {
        assert_eq!(subiendo(0.0, 24 * 60).horas(GB), None);
        // Un salto que se queda no es un ritmo: no va a más.
        let mut r = Ritmo::default();
        for m in 0..400 {
            r.anota(m, if m < 390 { 40 * GB } else { 52 * GB });
        }
        assert_eq!(r.horas(20 * GB), None);
    }

    #[test]
    fn un_minuto_repetido_o_atrasado_no_cuenta_dos_veces() {
        let mut r = Ritmo::default();
        r.anota(5, GB);
        r.anota(5, 9 * GB);
        r.anota(4, 9 * GB);
        assert_eq!(r.puntos.len(), 1);
        r.anota(5_000, GB);
        assert_eq!(r.puntos.len(), 1, "lo de hace más de un día se olvida");
    }

    #[test]
    fn el_nivel_no_sube_y_baja_a_cada_rato() {
        let mut e = Escalon::default();
        let (sitio, ram) = (43 * GB, 3 * GB);
        // Un ritmo que aparece y desaparece cada minuto no llega a verse.
        for m in 0..60 {
            let horas = (m % 2 == 0).then_some(20.0);
            assert_eq!(e.mira(m, sitio, horas, ram), Nivel::Bien, "minuto {m}");
        }
        // El que se mantiene, a los cinco minutos.
        assert_eq!(e.mira(60, sitio, Some(20.0), ram), Nivel::Bien);
        assert_eq!(e.mira(64, sitio, Some(20.0), ram), Nivel::Bien);
        assert_eq!(e.mira(65, sitio, Some(20.0), ram), Nivel::Atento);
        // Y se queda hasta llevar diez minutos sin él.
        assert_eq!(e.mira(66, sitio, None, ram), Nivel::Atento);
        assert_eq!(e.mira(75, sitio, None, ram), Nivel::Atento);
        assert_eq!(e.mira(76, sitio, None, ram), Nivel::Bien);
        // Lo que ya falta no espera.
        assert_eq!(e.mira(77, 8 * GB, None, ram), Nivel::Critico);
        assert_eq!(e.mira(78, sitio, None, ram), Nivel::Critico);
        assert_eq!(e.mira(88, sitio, None, ram), Nivel::Bien);
    }

    #[test]
    fn los_niveles_van_del_hueco_al_ritmo_y_a_la_ram() {
        for (hueco, horas, ram_mb, nivel) in [
            (43, None, 3_000, Nivel::Bien),
            (23, None, 3_000, Nivel::Atento),
            (43, Some(30.0), 3_000, Nivel::Atento),
            (43, None, 800, Nivel::Atento),
            (15, None, 3_000, Nivel::Alto),
            (43, Some(7.0), 3_000, Nivel::Alto),
            (43, None, 400, Nivel::Alto),
            (8, None, 3_000, Nivel::Critico),
            (43, None, 100, Nivel::Critico),
        ] {
            let sale = Nivel::de(hueco * GB, horas, ram_mb << 20);
            assert_eq!(sale, nivel, "{hueco} GB, {horas:?} h, {ram_mb} MB");
        }
    }
}
