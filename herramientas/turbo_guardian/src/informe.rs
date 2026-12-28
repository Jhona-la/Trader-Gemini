//! Lo que el guardián cuenta: una frase que se entiende, el archivo del
//! tablero y una línea por minuto para poder mirar atrás.

use crate::crecen::{Crece, Grupo};
use crate::memoria::{Medida, Nivel, POCO_SITIO};
use crate::nacen::Nace;
use crate::policy::Role;
use crate::sonda::{Medido, Tiempos};
use crate::telemetry::json_text;
use std::fmt::Write;

/// En qué se fue el procesador, en tantos por ciento de toda la máquina.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Uso {
    pub total: f64,
    pub papeles: [f64; 6],
}

impl Uso {
    pub fn de(self, papel: Role) -> f64 {
        let i = Role::ALL.iter().position(|&r| r == papel).unwrap_or(5);
        self.papeles[i]
    }
}

/// Lo que gastó un programa en el último minuto, en tantos por ciento de toda
/// la máquina. Un mismo programa puede salir con dos papeles.
#[derive(Debug, Clone, PartialEq)]
pub struct Gasta {
    pub nombre: String,
    /// Qué guion corre, si es una consola o un intérprete, y quién lo abrió.
    pub guion: String,
    pub de: String,
    pub papel: Role,
    pub cpu: f64,
}

/// La memoria de los procesos que corren un mismo guion.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Guion {
    pub nombre: String,
    pub guion: String,
    pub de: String,
    pub procesos: usize,
    pub privado: u64,
    pub en_ram: u64,
}

/// Las columnas de `recursos_AAAAMMDD.csv`, una línea por minuto.
pub const COLUMNAS: &str = "fecha,nivel,ram_libre_gib,usado_gib,limite_gib,techo_gib,horas,cpu,graba,decide,calcula,agentes,fondo,resto,espera_medio_us,espera_casi_todos_us,espera_peor_us,cuenta_medio_us,cuenta_casi_todos_us,del_disco_s,al_disco_s,graba_del_disco,decide_del_disco";

pub struct Informe<'a> {
    pub fecha: &'a str,
    pub utc_ms: u128,
    pub modo: &'a str,
    pub nivel: Nivel,
    pub medida: Medida,
    pub horas: Option<f64>,
    /// Memoria del propio Windows: la que puede ir a disco y la que no.
    pub nucleo: (u64, u64),
    pub uso: Option<Uso>,
    pub sonda: &'a Medido,
    /// Páginas por segundo traídas del disco y llevadas a él.
    pub paginas: Option<(f64, f64)>,
    /// Páginas que en el último minuto tuvieron que traer del disco los que
    /// graban y los que deciden: con la RAM bien repartida, casi ninguna.
    pub esperan_al_disco: (u32, u32),
    pub programas: &'a [Grupo],
    pub privado: u64,
    pub gastan: &'a [Gasta],
    pub guiones: &'a [Guion],
    pub nacen: &'a [Nace],
    pub crecen: &'a [Crece],
    pub hecho: &'a [String],
}

pub fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Con coma, como se escribe aquí.
pub fn coma(valor: f64, decimales: usize) -> String {
    format!("{valor:.decimales$}").replace('.', ",")
}

fn cuanto_falta(horas: f64) -> String {
    match horas {
        h if h < 1.5 => format!("{} minutos", (h * 60.0).round().max(1.0)),
        h if h < 48.0 => format!("{} horas", h.round()),
        h => format!("{} días", (h / 24.0).round()),
    }
}

/// Qué pasa, en una o dos frases.
pub fn frase(
    nivel: Nivel,
    medida: &Medida,
    horas: Option<f64>,
    crecen: &[Crece],
    programas: &[Grupo],
) -> String {
    let queda = coma(gb(medida.hueco()), 0);
    let falta_ram = medida.ram_libre < 1 << 30;
    if nivel == Nivel::Bien {
        let mut bien = format!("La memoria está bien: caben {queda} GB más.");
        if let Some(c) = crecen.first() {
            let _ = write!(
                bien,
                " {} va creciendo: {} GB, {} más por hora.",
                c.nombre,
                coma(f64::from(c.a_mb) / 1024.0, 1),
                coma(c.gb_por_hora(), 1)
            );
        }
        return bien;
    }
    let mut dicho = String::new();
    if let Some(c) = crecen.first() {
        let _ = write!(
            dicho,
            "{} no para de crecer: va en {} GB y suma {} por hora. ",
            c.nombre,
            coma(f64::from(c.a_mb) / 1024.0, 1),
            coma(c.gb_por_hora(), 1)
        );
    }
    if falta_ram {
        let _ = write!(
            dicho,
            "Falta RAM: quedan {} GB. Los que más tienen: {}. ",
            coma(gb(medida.ram_libre), 1),
            los_que_mas(programas, |g| g.en_ram)
        );
    }
    match horas {
        Some(h) if h < 36.0 => {
            let _ = write!(
                dicho,
                "A este paso la memoria se llena en {}.",
                cuanto_falta(h)
            );
        }
        _ if falta_ram => {}
        _ if medida.hueco() < POCO_SITIO => {
            let _ = write!(
                dicho,
                "Sólo caben {queda} GB más. Los que más tienen: {}.",
                los_que_mas(programas, |g| g.privado)
            );
        }
        // El aviso dura diez minutos más que la falta.
        _ => {
            let _ = write!(
                dicho,
                "Hace unos minutos faltó memoria; ahora hay {} GB de RAM libres. Los que más ocupan: {}.",
                coma(gb(medida.ram_libre), 1),
                los_que_mas(programas, |g| g.en_ram)
            );
        }
    }
    dicho.trim_end().into()
}

fn los_que_mas(programas: &[Grupo], de: impl Fn(&Grupo) -> u64) -> String {
    let mut orden: Vec<_> = programas.iter().filter(|g| !g.nombre.is_empty()).collect();
    orden.sort_by_key(|g| std::cmp::Reverse(de(g)));
    let primeros: Vec<String> = orden
        .iter()
        .take(3)
        .map(|g| format!("{} {}", g.nombre, coma(gb(de(g)), 1)))
        .collect();
    primeros.join(", ")
}

fn numero(valor: Option<f64>, decimales: usize) -> String {
    valor.map_or("null".into(), |v| format!("{v:.decimales$}"))
}

fn tiempos(t: &Tiempos) -> String {
    let c = |por_mil| t.cuantil(por_mil).map_or("null".into(), |v| v.to_string());
    format!(
        "{{\"medio\":{},\"casi_todos\":{},\"peor\":{}}}",
        c(500),
        c(990),
        t.peor
    )
}

impl Informe<'_> {
    /// Para el tablero. En bytes, y los tiempos en millonésimas de segundo.
    pub fn json(&self) -> String {
        let m = &self.medida;
        let lista = |filas: Vec<String>| format!("[{}]", filas.join(","));
        let cpu = self.uso.map_or("null".into(), |uso| {
            let mut cpu = format!("{{\"total\":{:.1}", uso.total);
            for r in Role::ALL {
                let _ = write!(cpu, ",\"{}\":{:.1}", r.name(), uso.de(r));
            }
            cpu + "}"
        });
        let programas = self
            .programas
            .iter()
            .take(15)
            .map(|g| {
                format!(
                    "{{\"nombre\":{},\"procesos\":{},\"tiene\":{},\"en_ram\":{}}}",
                    json_text(&g.nombre),
                    g.procesos,
                    g.privado,
                    g.en_ram
                )
            })
            .collect();
        let gastan = self
            .gastan
            .iter()
            .map(|g| {
                format!(
                    "{{\"nombre\":{},\"guion\":{},\"de\":{},\"papel\":{},\"cpu\":{:.1}}}",
                    json_text(&g.nombre),
                    json_text(&g.guion),
                    json_text(&g.de),
                    json_text(g.papel.name()),
                    g.cpu
                )
            })
            .collect();
        let guiones = self
            .guiones
            .iter()
            .map(|g| {
                format!(
                    "{{\"nombre\":{},\"guion\":{},\"de\":{},\"procesos\":{},\"tiene\":{},\"en_ram\":{}}}",
                    json_text(&g.nombre),
                    json_text(&g.guion),
                    json_text(&g.de),
                    g.procesos,
                    g.privado,
                    g.en_ram
                )
            })
            .collect();
        let nacen = self
            .nacen
            .iter()
            .map(|n| {
                format!(
                    "{{\"nombre\":{},\"guion\":{},\"de\":{},\"por_minuto\":{:.0},\"cpu\":{:.2}}}",
                    json_text(&n.nombre),
                    json_text(&n.guion),
                    json_text(&n.de),
                    n.por_minuto,
                    n.cpu
                )
            })
            .collect();
        let crecen = self
            .crecen
            .iter()
            .take(5)
            .map(|c| {
                format!(
                    "{{\"nombre\":{},\"pid\":{},\"de_mb\":{},\"a_mb\":{},\"minutos\":{},\"gb_hora\":{:.2}}}",
                    json_text(&c.nombre),
                    c.quien.0,
                    c.de_mb,
                    c.a_mb,
                    c.minutos,
                    c.gb_por_hora()
                )
            })
            .collect();
        let frase = frase(self.nivel, m, self.horas, self.crecen, self.programas);
        format!(
            "{{\"version\":3,\"fecha\":{},\"utc_ms\":{},\"modo\":{},\"nivel\":{},\"frase\":{},\
             \"ram\":{{\"total\":{},\"libre\":{}}},\
             \"memoria\":{{\"usado\":{},\"limite\":{},\"techo\":{},\"horas\":{},\"programas\":{},\"windows_a_disco\":{},\"windows_fija\":{}}},\
             \"cpu\":{cpu},\
             \"espera_us\":{},\"cuenta_us\":{},\
             \"paginas_s\":{{\"del_disco\":{},\"al_disco\":{}}},\"del_disco_min\":{{\"graba\":{},\"decide\":{}}},\
             \"quien\":{},\"gastan\":{},\"guiones\":{},\"nacen\":{},\"crecen\":{},\"hecho\":{}}}\n",
            json_text(self.fecha),
            self.utc_ms,
            json_text(self.modo),
            json_text(self.nivel.texto()),
            json_text(&frase),
            m.ram,
            m.ram_libre,
            m.usado,
            m.limite,
            m.techo(),
            numero(self.horas, 1),
            self.privado,
            self.nucleo.0,
            self.nucleo.1,
            tiempos(&self.sonda.espera),
            tiempos(&self.sonda.cuenta),
            numero(self.paginas.map(|p| p.0), 0),
            numero(self.paginas.map(|p| p.1), 0),
            self.esperan_al_disco.0,
            self.esperan_al_disco.1,
            lista(programas),
            lista(gastan),
            lista(guiones),
            lista(nacen),
            lista(crecen),
            lista(self.hecho.iter().map(|h| json_text(h)).collect()),
        )
    }

    /// Lo de este minuto, en el orden de `COLUMNAS`.
    pub fn linea(&self) -> String {
        let m = &self.medida;
        let vacio = |valor: Option<String>| valor.unwrap_or_default();
        let c = |t: &Tiempos, por_mil| vacio(t.cuantil(por_mil).map(|v| v.to_string()));
        let mut linea = format!(
            "{},{},{:.2},{:.2},{:.2},{:.2},{},{}",
            self.fecha,
            self.nivel.texto(),
            gb(m.ram_libre),
            gb(m.usado),
            gb(m.limite),
            gb(m.techo()),
            vacio(self.horas.map(|h| format!("{h:.1}"))),
            vacio(self.uso.map(|u| format!("{:.1}", u.total))),
        );
        for papel in Role::ALL {
            let _ = write!(
                linea,
                ",{}",
                vacio(self.uso.map(|u| format!("{:.1}", u.de(papel))))
            );
        }
        let _ = write!(
            linea,
            ",{},{},{},{},{},{},{},{},{}",
            c(&self.sonda.espera, 500),
            c(&self.sonda.espera, 990),
            self.sonda.espera.peor,
            c(&self.sonda.cuenta, 500),
            c(&self.sonda.cuenta, 990),
            vacio(self.paginas.map(|p| format!("{:.0}", p.0))),
            vacio(self.paginas.map(|p| format!("{:.0}", p.1))),
            self.esperan_al_disco.0,
            self.esperan_al_disco.1,
        );
        linea
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use crate::memoria::GB;

    fn medida(usado: u64, ram_libre_mb: u64) -> Medida {
        Medida {
            ram: 23 * GB,
            ram_libre: ram_libre_mb << 20,
            usado: usado * GB,
            limite: 54 * GB,
            paginacion: 31 * GB,
            paginacion_max: 70 * GB,
            disco_libre: 186 * GB,
        }
    }

    fn grupos() -> Vec<Grupo> {
        let grupo = |nombre: &str, privado, en_ram| Grupo {
            nombre: nombre.into(),
            procesos: 3,
            privado: privado * GB / 10,
            en_ram: en_ram * GB / 10,
        };
        vec![
            grupo("msedge", 49, 12),
            grupo("python", 47, 5),
            grupo("claude", 31, 20),
            grupo("", 90, 90),
        ]
    }

    fn sospechoso() -> Crece {
        Crece {
            quien: (4_242, 1),
            nombre: "language_server".into(),
            de_mb: 400,
            a_mb: 6_300,
            minutos: 126,
        }
    }

    #[test]
    fn la_frase_dice_que_pasa_y_quien() {
        let g = grupos();
        assert_eq!(
            frase(Nivel::Bien, &medida(50, 3_000), None, &[], &g),
            "La memoria está bien: caben 43 GB más."
        );
        assert_eq!(
            frase(
                Nivel::Atento,
                &medida(60, 3_000),
                Some(12.0),
                &[sospechoso()],
                &g
            ),
            "language_server no para de crecer: va en 6,2 GB y suma 2,7 por hora. \
             A este paso la memoria se llena en 12 horas."
        );
        assert_eq!(
            frase(Nivel::Alto, &medida(50, 400), None, &[], &g),
            "Falta RAM: quedan 0,4 GB. Los que más tienen: claude 2,0, msedge 1,2, python 0,5."
        );
        assert_eq!(
            frase(Nivel::Alto, &medida(80, 3_000), None, &[], &g),
            "Sólo caben 13 GB más. Los que más tienen: msedge 4,9, python 4,7, claude 3,1."
        );
        assert_eq!(
            frase(Nivel::Atento, &medida(50, 3_328), None, &[], &g),
            "Hace unos minutos faltó memoria; ahora hay 3,2 GB de RAM libres. \
             Los que más ocupan: claude 2,0, msedge 1,2, python 0,5."
        );
        assert_eq!(cuanto_falta(0.7), "42 minutos");
        assert_eq!(cuanto_falta(80.0), "3 días");
    }

    #[test]
    fn el_json_y_la_linea_se_pueden_leer() {
        let mut sonda = Medido::default();
        sonda.espera.anota(12);
        sonda.cuenta.anota(41);
        let g = grupos();
        let informe = Informe {
            fecha: "2026-12-27T19:30:00",
            utc_ms: 1_798_417_800_000,
            modo: "activo",
            nivel: Nivel::Atento,
            medida: medida(60, 3_000),
            horas: Some(12.25),
            nucleo: (GB, GB / 2),
            uso: Some(Uso {
                total: 43.21,
                papeles: [1.0, 0.5, 30.0, 6.0, 2.0, 3.7],
            }),
            sonda: &sonda,
            paginas: Some((120.4, 3.0)),
            esperan_al_disco: (2, 0),
            programas: &g,
            privado: 12 * GB,
            nacen: &[Nace {
                nombre: "powershell".into(),
                guion: "(orden)".into(),
                de: "qoder".into(),
                por_minuto: 24.0,
                cpu: 3.217,
            }],
            gastan: &[Gasta {
                nombre: "python".into(),
                guion: "estudios/mide.py".into(),
                de: "claude".into(),
                papel: Role::Computes,
                cpu: 12.34,
            }],
            guiones: &[Guion {
                nombre: "python".into(),
                guion: "estudios/mide.py".into(),
                procesos: 2,
                privado: GB,
                en_ram: 7,
                ..Guion::default()
            }],
            crecen: &[sospechoso()],
            hecho: &["una \"cosa\"".into()],
        };
        let json = informe.json();
        // Las llaves y corchetes casan y las comillas de dentro van escapadas.
        let mut abiertos = Vec::new();
        let (mut texto, mut escape) = (false, false);
        for c in json.trim_end().chars() {
            match c {
                _ if escape => escape = false,
                '\\' if texto => escape = true,
                '"' => texto = !texto,
                '{' | '[' if !texto => abiertos.push(c),
                '}' if !texto => assert_eq!(abiertos.pop(), Some('{')),
                ']' if !texto => assert_eq!(abiertos.pop(), Some('[')),
                _ => {}
            }
        }
        assert!(abiertos.is_empty() && !texto);
        for trozo in [
            "\"nivel\":\"atento\"",
            "\"cpu\":{\"total\":43.2,\"graba\":1.0,\"decide\":0.5,\"calcula\":30.0",
            "\"espera_us\":{\"medio\":12,\"casi_todos\":12,\"peor\":12}",
            "\"gb_hora\":2.74",
            "\"gastan\":[{\"nombre\":\"python\",\"guion\":\"estudios/mide.py\",\"de\":\"claude\",\"papel\":\"calcula\",\"cpu\":12.3}]",
            "\"guiones\":[{\"nombre\":\"python\",\"guion\":\"estudios/mide.py\",\"de\":\"\",\"procesos\":2,\"tiene\":1073741824,\"en_ram\":7}]",
            "\"nacen\":[{\"nombre\":\"powershell\",\"guion\":\"(orden)\",\"de\":\"qoder\",\"por_minuto\":24,\"cpu\":3.22}]",
            "una \\\"cosa\\\"",
        ] {
            assert!(json.contains(trozo), "{trozo} en {json}");
        }
        let linea = informe.linea();
        assert_eq!(
            linea.split(',').count(),
            COLUMNAS.split(',').count(),
            "{linea}"
        );
        assert!(linea.starts_with("2026-12-27T19:30:00,atento,2.93,60.00,54.00,93.00,12.2"));
    }
}
