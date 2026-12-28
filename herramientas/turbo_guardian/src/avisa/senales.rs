//! Qué va mal, a partir de lo que se ha mirado. Aquí no se pregunta nada a
//! Windows: entra una foto y salen señales, para poder probarlo todo.

use super::{HORA, MINUTO, tiempo};
use crate::informe::coma;
use std::collections::BTreeMap;

/// Lo que corre prisa.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Prisa {
    /// Ya no pasa nada.
    #[default]
    Nada,
    /// Conviene saberlo.
    Ojo,
    /// Hay que mirarlo hoy.
    Pronto,
    /// Hay que mirarlo ya.
    Ya,
}

impl Prisa {
    pub fn de(n: u64) -> Self {
        [Prisa::Nada, Prisa::Ojo, Prisa::Pronto, Prisa::Ya][n.min(3) as usize]
    }
}

/// Algo que va mal ahora mismo.
#[derive(Debug, Clone, PartialEq)]
pub struct Senal {
    /// Siempre el mismo para lo mismo: con él se sabe si ya se avisó.
    pub id: String,
    pub prisa: Prisa,
    pub titulo: String,
    pub texto: String,
    /// Cuánto tiene que durar antes de avisar.
    pub aguanta: u64,
    /// Lo que se dice cuando se arregla; vacío si no hace falta decirlo.
    pub vuelve: String,
}

impl Senal {
    fn nueva(id: impl Into<String>, prisa: Prisa, titulo: &str, texto: String) -> Self {
        Senal {
            id: id.into(),
            prisa,
            titulo: titulo.into(),
            texto,
            aguanta: 0,
            vuelve: String::new(),
        }
    }

    fn aguanta(self, aguanta: u64) -> Self {
        Senal { aguanta, ..self }
    }

    fn vuelve(self, vuelve: impl Into<String>) -> Self {
        Senal {
            vuelve: vuelve.into(),
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Luz {
    pub enchufado: bool,
    /// Por ciento de batería.
    pub bateria: Option<u8>,
    /// Lo que queda de batería, si se sabe.
    pub queda: Option<u64>,
    /// Está enchufado, pero en la última media hora la batería ha bajado esto.
    pub baja: u8,
}

/// Lo que escribe el guardián en `vista\memoria.json`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Memoria {
    pub nivel: String,
    pub frase: String,
    pub horas: Option<f64>,
    /// Quién no para de crecer y cuántos GB suma por hora.
    pub crece: Option<(String, f64)>,
    /// Lo que como mucho espera la grabación por el procesador, 99 de cada 100
    /// veces, y quién gasta más y cuánto, en tanto por ciento.
    pub espera_ms: f64,
    pub gasta: Option<(String, f64)>,
}

/// Lo que escribe `cuida_disco` en `vista\disco.json`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Disco {
    pub frase: String,
    pub dias: Option<f64>,
}

/// La salud del SSD, como la cuenta él mismo.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Ssd {
    pub alarma: u8,
    pub grados: f64,
    /// Vida gastada, en tanto por ciento.
    pub gastado: u8,
    pub repuesto: u8,
    pub repuesto_minimo: u8,
    pub escrito_tb: f64,
    pub apagones: u64,
    pub errores: u64,
    pub horas: u64,
}

/// Un rato en el que el portátil no estuvo o estuvo a ciegas. Sólo se sabe
/// cuando ya pasó.
#[derive(Debug, Clone, PartialEq)]
pub struct Hueco {
    pub desde: u64,
    pub hasta: u64,
    pub como: Como,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Como {
    /// Sin que Windows se despidiera: se fue la corriente o se colgó.
    DeGolpe,
    Reinicio,
    Dormido,
    SinRed,
    /// El portátil siguió, pero esto estuvo cerrado.
    SinVigilar,
}

/// Una parte de un proyecto que tiene que estar viva.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pieza {
    pub proyecto: String,
    pub que: String,
    pub prisa: Prisa,
    pub vive: Vive,
    /// Cuánto puede faltar antes de avisar.
    pub aguanta: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub enum Vive {
    #[default]
    NoSeSabe,
    Si(String),
    /// No está, y desde cuándo.
    Falta(u64),
    /// Está abierto pero no contesta.
    Mudo(u64),
    /// Hace demasiado que no escribe: cuánto y cuánto es lo normal.
    Callado(u64, u64),
    /// Opera, dejó de escribir hace esto sin haber terminado, y le quedaron
    /// tantas posiciones abiertas.
    Caida(u64, u32),
}

/// Todo lo que se sabe en una vuelta.
#[derive(Debug, Clone, Default)]
pub struct Foto {
    pub ahora: u64,
    pub luz: Option<Luz>,
    /// Grados del procesador y desde cuándo pasan de `CALIENTE`.
    pub calor: Option<(f64, Option<u64>)>,
    /// Windows quiere reiniciar, y sus horas activas.
    pub reinicio: bool,
    pub horas_activas: Option<(u32, u32)>,
    /// Los que aún no se han contado.
    pub huecos: Vec<Hueco>,
    pub memoria: Option<Memoria>,
    pub disco: Option<Disco>,
    pub libre: u64,
    /// Lo que se ha llenado el disco en la última hora, en bytes.
    pub llena_hora: u64,
    pub ssd: Option<Ssd>,
    /// Desde cuándo no crece la grabación.
    pub grabacion: Option<u64>,
    pub piezas: Vec<Pieza>,
}

const GB: f64 = 1_073_741_824.0;
/// Grados del procesador a partir de los que preocupa y a partir de los que se
/// puede apagar solo. El Ryzen 7 5700U aguanta 105, y con todo abierto este
/// portátil trabaja cerca de 90.
pub const CALIENTE: f64 = 95.0;
const ARDE: f64 = 100.0;
/// Con menos disco que esto el portátil deja de funcionar bien.
const SIN_DISCO: f64 = 20.0;
/// Milésimas de espera a partir de las que la grabación puede perder algo. Lo
/// peor visto en un minuto malo con todo abierto fueron 1,6.
const LENTO: f64 = 15.0;

pub fn mira(f: &Foto) -> Vec<Senal> {
    let mut s = Vec::new();
    s.extend(f.luz.as_ref().and_then(luz));
    s.extend(
        f.calor
            .and_then(|(grados, desde)| calor(f.ahora, grados, desde?)),
    );
    s.extend(f.memoria.as_ref().and_then(memoria));
    s.extend(f.memoria.as_ref().and_then(frenada));
    s.extend(disco(f));
    s.extend(f.ssd.as_ref().and_then(ssd));
    s.extend(f.grabacion.map(|desde| grabacion(f.ahora, desde)));
    s.extend(f.huecos.iter().map(Hueco::senal));
    if f.reinicio {
        s.push(reinicio(f.horas_activas));
    }
    s.extend(f.piezas.iter().filter_map(|p| pieza(f.ahora, p)));
    s
}

fn luz(l: &Luz) -> Option<Senal> {
    if l.enchufado {
        return flojo(l);
    }
    let carga = l.bateria.map(|b| format!("Queda el {b} %"));
    let queda = l.queda.map(|q| format!("unos {}", tiempo(q)));
    let cuanto = match (carga, queda) {
        (Some(c), Some(q)) => format!("{c}, {q}"),
        (Some(c), None) => c,
        (None, Some(q)) => format!("Quedan {q}"),
        (None, None) => "No sé cuánta batería queda".into(),
    };
    let menos = |min: u64, por: u8| {
        l.queda.is_some_and(|q| q < min * MINUTO) || l.bateria.is_some_and(|b| b <= por)
    };
    let (prisa, titulo, sigue) = if menos(20, 15) {
        (
            Prisa::Ya,
            "La batería se acaba",
            "Conéctalo ya: si se apaga, se paran la grabación y la cartera.",
        )
    } else if menos(45, 35) {
        (
            Prisa::Pronto,
            "Queda poca batería",
            "Conéctalo antes de que se apague.",
        )
    } else {
        (
            Prisa::Ojo,
            "El portátil está sin corriente",
            "Conéctalo cuando puedas.",
        )
    };
    Some(
        Senal::nueva("luz", prisa, titulo, format!("{cuanto}. {sigue}"))
            .aguanta(MINUTO)
            .vuelve("Volvió la corriente."),
    )
}

/// El cargador no da lo que el portátil gasta, o el cable no hace buen contacto.
fn flojo(l: &Luz) -> Option<Senal> {
    let carga = l.bateria.filter(|&b| l.baja >= 3 && b < 60)?;
    let prisa = if carga <= 20 {
        Prisa::Ya
    } else {
        Prisa::Pronto
    };
    Some(
        Senal::nueva(
            "cargador",
            prisa,
            "El cargador no alcanza",
            format!(
                "Está enchufado, pero la batería va en el {carga} % y bajó {} puntos en media hora. Revisa el cable y que sea el cargador del portátil.",
                l.baja
            ),
        )
        .vuelve("El cargador ya alcanza."),
    )
}

fn calor(ahora: u64, grados: f64, desde: u64) -> Option<Senal> {
    let lleva = ahora.saturating_sub(desde);
    let (prisa, aguanta) = if grados >= ARDE {
        (Prisa::Ya, MINUTO)
    } else {
        (Prisa::Pronto, 10 * MINUTO)
    };
    Some(
        Senal::nueva(
            "calor",
            prisa,
            "El portátil está muy caliente",
            format!(
                "Lleva {} a {} °C. Levántalo de la mesa y destapa las rejillas: si sube más, se apaga solo.",
                tiempo(lleva),
                coma(grados, 0)
            ),
        )
        .aguanta(aguanta)
        .vuelve(format!("El portátil ya bajó de {} °C.", coma(CALIENTE, 0))),
    )
}

fn memoria(m: &Memoria) -> Option<Senal> {
    let horas = m.horas.unwrap_or(f64::INFINITY);
    let prisa = match m.nivel.as_str() {
        "critico" => Prisa::Ya,
        _ if horas < 1.0 => Prisa::Ya,
        "alto" => Prisa::Pronto,
        _ if horas < 6.0 => Prisa::Pronto,
        // «Atento» es para el tablero: pasa varias veces al día y se arregla solo.
        _ => return None,
    };
    let quien = m.crece.as_ref().map_or_else(String::new, |(n, gb)| {
        format!(" Lo que más crece es {n}: {} GB por hora.", coma(*gb, 1))
    });
    Some(
        Senal::nueva(
            "memoria",
            prisa,
            "La memoria se está llenando",
            format!("{}{quien}", m.frase),
        )
        .aguanta(MINUTO)
        .vuelve("La memoria volvió a estar bien."),
    )
}

/// El procesador no da abasto ni para lo primero de todo.
fn frenada(m: &Memoria) -> Option<Senal> {
    if m.espera_ms < LENTO {
        return None;
    }
    let quien = m.gasta.as_ref().map_or_else(String::new, |(n, por)| {
        format!(" Lo que más gasta es {n}: {} %.", coma(*por, 0))
    });
    Some(
        Senal::nueva(
            "frenada",
            Prisa::Pronto,
            "El procesador no da abasto",
            format!(
                "La grabación y las decisiones esperan hasta {} milésimas; lo normal es menos de 2.{quien}",
                coma(m.espera_ms, 0)
            ),
        )
        .aguanta(10 * MINUTO)
        .vuelve("El procesador vuelve a dar abasto."),
    )
}

fn disco(f: &Foto) -> Option<Senal> {
    let libre = f.libre as f64 / GB;
    let quedan = format!("Quedan {} GB.", coma(libre, 0));
    // Si algo lo está llenando ahora mismo, los días de `cuida_disco` no sirven.
    let ritmo = f.llena_hora as f64 / GB;
    if ritmo >= 5.0 && libre / ritmo < 8.0 {
        let texto = format!(
            "{quedan} En la última hora se llenaron {} GB: a este paso dura {} horas.",
            coma(ritmo, 0),
            coma(libre / ritmo, 0)
        );
        return Some(
            Senal::nueva("disco", Prisa::Ya, "Algo está llenando el disco", texto)
                .vuelve("El disco dejó de llenarse."),
        );
    }
    let dias = f
        .disco
        .as_ref()
        .and_then(|d| d.dias)
        .unwrap_or(f64::INFINITY);
    let prisa = if libre < SIN_DISCO || dias < 1.0 {
        Prisa::Ya
    } else if dias < 3.0 {
        Prisa::Pronto
    } else if dias < 10.0 {
        Prisa::Ojo
    } else {
        return None;
    };
    let frase = f.disco.as_ref().map_or(quedan, |d| d.frase.clone());
    Some(
        Senal::nueva("disco", prisa, "Queda poco disco", frase)
            .aguanta(10 * MINUTO)
            .vuelve("Ya hay sitio en el disco."),
    )
}

fn ssd(d: &Ssd) -> Option<Senal> {
    let (prisa, que) = if d.alarma & !2 != 0 || d.repuesto < d.repuesto_minimo {
        (Prisa::Ya, "avisa de que está fallando".to_string())
    } else if d.gastado >= 90 {
        (
            Prisa::Pronto,
            format!("ha gastado el {} % de su vida", d.gastado),
        )
    } else {
        return None;
    };
    Some(Senal::nueva(
        "ssd",
        prisa,
        "El disco puede romperse",
        format!("El SSD {que}. Saca una copia de lo que no puedas perder."),
    ))
}

fn grabacion(ahora: u64, desde: u64) -> Senal {
    Senal::nueva(
        "grabacion",
        Prisa::Ya,
        "La grabación del mercado se paró",
        format!(
            "Lleva {} sin crecer. Lo que pase mientras tanto no se recupera.",
            tiempo(ahora.saturating_sub(desde))
        ),
    )
    .aguanta(3 * MINUTO)
    .vuelve("La grabación volvió a crecer.")
}

/// Si duró más que esto ya sonó «El portátil no contesta»: hay que decir que
/// volvió, también de noche.
pub const SE_NOTO: u64 = 13 * MINUTO;

impl Hueco {
    pub fn id(&self) -> String {
        format!("hueco:{}", self.desde)
    }

    fn senal(&self) -> Senal {
        let dura = self.hasta.saturating_sub(self.desde);
        let estuvo = tiempo(dura);
        let revisa = "Revisa que la grabación y la cartera hayan vuelto.";
        let (titulo, texto) = match self.como {
            Como::DeGolpe => (
                "El portátil se apagó de golpe",
                format!("Estuvo {estuvo} apagado. {revisa}"),
            ),
            Como::Reinicio => (
                "El portátil se reinició",
                format!("Estuvo {estuvo} apagado. {revisa}"),
            ),
            Como::Dormido => (
                "El portátil se durmió",
                format!("Estuvo {estuvo} dormido, sin grabar ni operar."),
            ),
            Como::SinRed => (
                "Volvió internet",
                format!(
                    "El portátil estuvo {estuvo} sin conexión: en ese rato no pudo grabar ni operar."
                ),
            ),
            Como::SinVigilar => (
                "Vuelvo a vigilar el portátil",
                format!("Estuve {estuvo} sin mirarlo; siguió encendido."),
            ),
        };
        let prisa = if dura >= SE_NOTO || matches!(self.como, Como::DeGolpe | Como::Dormido) {
            Prisa::Pronto
        } else {
            Prisa::Ojo
        };
        Senal::nueva(self.id(), prisa, titulo, texto)
    }
}

fn reinicio(activas: Option<(u32, u32)>) -> Senal {
    let cuando = activas.map_or_else(String::new, |(de, a)| {
        format!(" Entre las {a} y las {de} puede hacerlo solo.")
    });
    Senal::nueva(
        "reinicio",
        Prisa::Ojo,
        "Windows quiere reiniciar",
        format!(
            "Tiene una actualización a medias.{cuando} Mejor reinícialo tú cuando la cartera esté a cero."
        ),
    )
    .aguanta(10 * MINUTO)
}

fn pieza(ahora: u64, p: &Pieza) -> Option<Senal> {
    let (titulo, texto) = match &p.vive {
        Vive::NoSeSabe | Vive::Si(_) => return None,
        Vive::Falta(desde) => (
            format!("{}: se cerró {}", p.proyecto, p.que),
            format!(
                "No lo veo desde hace {}.",
                tiempo(ahora.saturating_sub(*desde))
            ),
        ),
        Vive::Mudo(desde) => (
            format!("{}: no contesta {}", p.proyecto, p.que),
            format!(
                "Está abierto, pero lleva {} sin responder.",
                tiempo(ahora.saturating_sub(*desde))
            ),
        ),
        Vive::Callado(hace, normal) => (
            format!("{}: no avanza {}", p.proyecto, p.que),
            format!(
                "Lleva {} sin escribir nada. Lo normal es que no pase de {}.",
                tiempo(*hace),
                tiempo(*normal)
            ),
        ),
        Vive::Caida(hace, abiertas) => {
            let quedan = match abiertas {
                0 => ". No tenía nada abierto.".into(),
                1 => " y dejó 1 posición abierta sin nadie que la cuide. Míralo ya.".into(),
                n => format!(" y dejó {n} posiciones abiertas sin nadie que las cuide. Míralo ya."),
            };
            (
                format!("{}: se paró {}", p.proyecto, p.que),
                format!("Lleva {} sin dar señales{quedan}", tiempo(*hace)),
            )
        }
    };
    let prisa = match p.vive {
        Vive::Caida(_, 0) => p.prisa.min(Prisa::Pronto),
        _ => p.prisa,
    };
    Some(
        Senal::nueva(format!("{}:{}", p.proyecto, p.que), prisa, &titulo, texto)
            .aguanta(p.aguanta)
            .vuelve(format!("{}: volvió {}.", p.proyecto, p.que)),
    )
}

/// Cómo va la batería, por lo que de verdad ha cambiado. Windows tarda unos
/// minutos en saber cuánto dura y al principio exagera.
#[derive(Debug, Default)]
pub struct Bateria {
    enchufado: bool,
    escalones: Vec<(u64, u8)>,
}

impl Bateria {
    /// Completa `luz` con lo que se ha ido midiendo.
    pub fn anota(&mut self, ahora: u64, luz: Luz) -> Luz {
        let Some(b) = luz.bateria else {
            return luz;
        };
        if luz.enchufado != self.enchufado {
            self.enchufado = luz.enchufado;
            self.escalones.clear();
        }
        let e = &mut self.escalones;
        if e.last().is_none_or(|&(_, antes)| antes != b) {
            e.push((ahora, b));
        }
        // La última media hora: lo que gasta depende de lo que esté abierto.
        let viejo = ahora.saturating_sub(HORA / 2);
        while e.len() > 3 && e[1].0 < viejo {
            e.remove(0);
        }
        if luz.enchufado {
            let reciente = e.iter().filter(|x| x.0 >= viejo);
            let alta = reciente.map(|x| x.1).max().unwrap_or(b);
            return Luz {
                queda: None,
                baja: alta.saturating_sub(b),
                ..luz
            };
        }
        Luz {
            queda: self.queda(b).or(luz.queda),
            ..luz
        }
    }

    fn queda(&self, bateria: u8) -> Option<u64> {
        // El primer escalón empezó antes de mirar: se cuenta desde el segundo.
        let (&(t0, b0), &(t1, b1)) = (self.escalones.get(1)?, self.escalones.last()?);
        let bajo = u64::from(b0.checked_sub(b1).filter(|&x| x >= 2)?);
        Some((t1 - t0) / bajo * u64::from(bateria))
    }
}

/// Los termómetros que hay. Algunas placas publican uno de adorno, que da
/// siempre lo mismo: sólo cuentan los que cambian.
#[derive(Debug, Default)]
pub struct Termometros(BTreeMap<String, (f64, Option<u64>)>);

impl Termometros {
    /// Los grados del más caliente que mide de verdad.
    pub fn anota(&mut self, ahora: u64, lecturas: Vec<(String, f64)>) -> Option<f64> {
        for (cual, grados) in lecturas {
            let t = self.0.entry(cual).or_insert((grados, None));
            if t.0 != grados {
                *t = (grados, Some(ahora));
            }
        }
        let vivo = |t: &&(f64, Option<u64>)| t.1.is_some_and(|c| ahora.saturating_sub(c) < HORA);
        self.0.values().filter(vivo).map(|t| t.0).reduce(f64::max)
    }

    /// Para el registro: cuáles hay y qué marcan.
    pub fn cuales(&self) -> String {
        let uno = |(cual, t): (&String, &(f64, Option<u64>))| {
            let quieto = if t.1.is_some() { "" } else { " quieto" };
            format!("{cual}={:.1}{quieto}", t.0)
        };
        self.0.iter().map(uno).collect::<Vec<_>>().join(", ")
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    const T: u64 = 1_798_400_000_000;

    fn bien() -> Foto {
        Foto {
            ahora: T,
            luz: Some(Luz {
                enchufado: true,
                bateria: Some(100),
                ..Luz::default()
            }),
            libre: 193 << 30,
            ..Foto::default()
        }
    }

    fn una(f: &Foto) -> Senal {
        let mut s = mira(f);
        assert_eq!(s.len(), 1, "{s:?}");
        s.remove(0)
    }

    #[test]
    fn si_todo_va_bien_no_dice_nada() {
        assert_eq!(mira(&bien()), []);
        let mut f = bien();
        f.memoria = Some(Memoria {
            nivel: "atento".into(),
            ..Memoria::default()
        });
        f.disco = Some(Disco {
            dias: Some(40.0),
            ..Disco::default()
        });
        f.ssd = Some(Ssd {
            gastado: 12,
            repuesto: 100,
            repuesto_minimo: 10,
            ..Ssd::default()
        });
        f.piezas = vec![Pieza::default()];
        assert_eq!(mira(&f), []);
    }

    #[test]
    fn la_bateria_corre_mas_prisa_cuanto_menos_queda() {
        let con = |bateria, queda: Option<u64>| {
            let mut f = bien();
            f.luz = Some(Luz {
                enchufado: false,
                bateria: Some(bateria),
                queda: queda.map(|m| m * MINUTO),
                baja: 0,
            });
            una(&f)
        };
        let s = con(92, Some(130));
        assert_eq!(s.prisa, Prisa::Ojo);
        assert_eq!(
            s.texto,
            "Queda el 92 %, unos 2 h 10 min. Conéctalo cuando puedas."
        );
        assert_eq!(con(60, Some(40)).prisa, Prisa::Pronto);
        assert_eq!(con(30, None).prisa, Prisa::Pronto);
        assert_eq!(con(30, Some(12)).prisa, Prisa::Ya);
        assert_eq!(con(14, None).prisa, Prisa::Ya);
    }

    #[test]
    fn la_memoria_avisa_horas_antes() {
        let mut f = bien();
        f.memoria = Some(Memoria {
            nivel: "atento".into(),
            frase: "A este paso se llena en 4 horas.".into(),
            horas: Some(4.0),
            crece: Some(("python aplicador.py".into(), 2.84)),
            ..Memoria::default()
        });
        let s = una(&f);
        assert_eq!((s.prisa, s.id.as_str()), (Prisa::Pronto, "memoria"));
        assert!(
            s.texto
                .ends_with("Lo que más crece es python aplicador.py: 2,8 GB por hora.")
        );
        for (nivel, horas, prisa) in [
            ("bien", Some(0.5), Prisa::Ya),
            ("critico", None, Prisa::Ya),
            ("alto", None, Prisa::Pronto),
        ] {
            f.memoria = Some(Memoria {
                nivel: nivel.into(),
                horas,
                ..Memoria::default()
            });
            assert_eq!(una(&f).prisa, prisa, "{nivel}");
        }
    }

    #[test]
    fn el_disco_mira_los_dias_y_lo_que_pasa_ahora() {
        let mut f = bien();
        f.disco = Some(Disco {
            frase: "Quedan 60 GB: a este ritmo, 5 días.".into(),
            dias: Some(5.0),
        });
        let s = una(&f);
        assert_eq!(
            (s.prisa, s.texto.as_str()),
            (Prisa::Ojo, "Quedan 60 GB: a este ritmo, 5 días.")
        );
        // Algo escribe 40 GB en una hora: no se espera a la foto diaria.
        f.disco = None;
        f.llena_hora = 40 << 30;
        let s = una(&f);
        assert_eq!((s.prisa, s.aguanta), (Prisa::Ya, 0));
        assert!(s.texto.contains("dura 5 horas"), "{}", s.texto);
        f.llena_hora = 0;
        f.libre = 12 << 30;
        assert_eq!(una(&f).prisa, Prisa::Ya);
    }

    #[test]
    fn un_apagon_no_es_un_reinicio() {
        let con = |minutos: u64, como| {
            let mut f = bien();
            f.huecos = vec![Hueco {
                desde: T - (minutos + 5) * MINUTO,
                hasta: T - 5 * MINUTO,
                como,
            }];
            una(&f)
        };
        let s = con(8, Como::DeGolpe);
        assert_eq!(
            (s.prisa, s.titulo.as_str()),
            (Prisa::Pronto, "El portátil se apagó de golpe")
        );
        assert!(s.texto.starts_with("Estuvo 8 minutos apagado."));
        // Un reinicio corto puede esperar a mañana; uno largo ya hizo sonar el latido.
        assert_eq!(con(4, Como::Reinicio).prisa, Prisa::Ojo);
        assert_eq!(con(40, Como::Reinicio).prisa, Prisa::Pronto);
        assert_eq!(
            con(15, Como::Dormido).texto,
            "Estuvo 15 minutos dormido, sin grabar ni operar."
        );
        assert_eq!(con(6, Como::SinRed).titulo, "Volvió internet");
        assert_eq!(con(180, Como::SinVigilar).prisa, Prisa::Pronto);
    }

    #[test]
    fn cada_pieza_dice_que_le_pasa() {
        let con = |vive| {
            let mut f = bien();
            f.piezas = vec![Pieza {
                proyecto: "Ejemplo".into(),
                que: "la página".into(),
                prisa: Prisa::Pronto,
                vive,
                aguanta: 5 * MINUTO,
            }];
            f
        };
        assert_eq!(mira(&con(Vive::Si("puerto 8123".into()))), []);
        let s = una(&con(Vive::Mudo(T - 6 * MINUTO)));
        assert_eq!(s.titulo, "Ejemplo: no contesta la página");
        assert_eq!(s.texto, "Está abierto, pero lleva 6 minutos sin responder.");
        assert_eq!((s.prisa, s.aguanta), (Prisa::Pronto, 5 * MINUTO));
        let s = una(&con(Vive::Callado(5 * HORA, HORA)));
        assert_eq!(
            s.texto,
            "Lleva 5 h sin escribir nada. Lo normal es que no pase de 60 minutos."
        );
        assert_eq!(
            una(&con(Vive::Falta(T - HORA))).id,
            s.id,
            "es lo mismo, dicho de otra forma"
        );
        let mut f = con(Vive::Caida(6 * MINUTO, 14));
        f.piezas[0].prisa = Prisa::Ya;
        let s = una(&f);
        assert_eq!(
            (s.prisa, s.titulo.as_str()),
            (Prisa::Ya, "Ejemplo: se paró la página")
        );
        assert_eq!(
            s.texto,
            "Lleva 6 minutos sin dar señales y dejó 14 posiciones abiertas sin nadie que las cuide. Míralo ya."
        );
        f.piezas[0].vive = Vive::Caida(6 * MINUTO, 0);
        let s = una(&f);
        assert_eq!(s.prisa, Prisa::Pronto);
        assert!(s.texto.ends_with("señales. No tenía nada abierto."));
    }

    #[test]
    fn el_termometro_de_adorno_no_cuenta() {
        let mut t = Termometros::default();
        let mut mira = |min: u64, asus: f64| {
            let lee = vec![("adorno".into(), 89.1), ("asus".into(), asus)];
            t.anota(T + min * MINUTO, lee)
        };
        assert_eq!(mira(0, 71.0), None, "todavía no se sabe cuál mide");
        assert_eq!(mira(1, 71.0), None);
        assert_eq!(mira(2, 74.0), Some(74.0));
        assert_eq!(mira(30, 74.0), Some(74.0));
        // Una hora clavado en lo mismo: se estropeó.
        assert_eq!(mira(63, 74.0), None);
        assert_eq!(mira(64, 68.0), Some(68.0));
        assert_eq!(t.cuales(), "adorno=89.1 quieto, asus=68.0");
    }

    #[test]
    fn el_ssd_solo_avisa_si_va_a_morir() {
        let mut f = bien();
        // El bit 1 es la temperatura: de eso ya se habla aparte.
        for (alarma, gastado, prisa) in [
            (1, 5, Some(Prisa::Ya)),
            (0, 93, Some(Prisa::Pronto)),
            (2, 5, None),
        ] {
            f.ssd = Some(Ssd {
                alarma,
                gastado,
                repuesto: 100,
                repuesto_minimo: 10,
                ..Ssd::default()
            });
            assert_eq!(
                mira(&f).first().map(|s| s.prisa),
                prisa,
                "{alarma} {gastado}"
            );
        }
    }

    #[test]
    fn la_descarga_se_mide_y_no_se_adivina() {
        let mut d = Bateria::default();
        let mut mira = |t, enchufado, b| {
            let luz = Luz {
                enchufado,
                bateria: Some(b),
                ..Luz::default()
            };
            d.anota(t, luz).queda
        };
        assert_eq!(mira(T, true, 100), None);
        // Se desconecta a mitad del 100 y después baja un punto cada tres minutos.
        assert_eq!(mira(T, false, 100), None);
        let mut queda = None;
        for i in 1..=30u64 {
            queda = mira(T + MINUTO + i * MINUTO, false, 100 - i.div_ceil(3) as u8);
        }
        assert_eq!(queda, Some(3 * 90 * MINUTO));
        // Si ahora gasta el triple, a la media hora ya lo sabe.
        let t = T + 31 * MINUTO;
        for i in 1..=35u64 {
            queda = mira(t + i * MINUTO, false, 90 - i as u8);
        }
        assert_eq!(queda, Some(55 * MINUTO));
        assert_eq!(mira(t + HORA, true, 55), None);
        assert_eq!(mira(t + HORA, false, 55), None);
    }

    #[test]
    fn enchufado_y_bajando_tambien_se_avisa() {
        let mut d = Bateria::default();
        let mut f = bien();
        let mut mira_con = |t: u64, b: u8| {
            f.luz = Some(d.anota(
                t,
                Luz {
                    enchufado: true,
                    bateria: Some(b),
                    ..Luz::default()
                },
            ));
            mira(&f)
        };
        // Sube, y quedarse quieta en el tope que pone G-Helper no es bajar.
        for i in 0..60u64 {
            assert_eq!(mira_con(T + i * MINUTO, 20 + i as u8 / 2), []);
        }
        // Baja un punto cada cinco minutos.
        let t = T + HORA;
        let mut visto = None;
        for i in 0..40u64 {
            let s = mira_con(t + i * MINUTO, 49 - (i / 5) as u8);
            if let (None, Some(s)) = (&visto, s.first()) {
                visto = Some((i, s.id.clone(), s.prisa));
            }
        }
        assert_eq!(visto, Some((15, "cargador".into(), Prisa::Pronto)));
    }

    #[test]
    fn el_procesador_solo_avisa_si_frena_lo_primero() {
        let mut f = bien();
        let con = |espera_ms| {
            Some(Memoria {
                nivel: "bien".into(),
                espera_ms,
                gasta: Some(("tuanjie".into(), 41.3)),
                ..Memoria::default()
            })
        };
        f.memoria = con(1.6);
        assert_eq!(mira(&f), []);
        f.memoria = con(42.0);
        let s = una(&f);
        assert_eq!((s.id.as_str(), s.aguanta), ("frenada", 10 * MINUTO));
        assert!(s.texto.ends_with("Lo que más gasta es tuanjie: 41 %."));
    }
}
