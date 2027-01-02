//! Las órdenes que deja poner Binance en los contratos en dólares (reglas cuantitativas, versión del 31 de agosto de 2026).
//! Se cuentan por contrato y en ciclos fijos de diez minutos. Quien llega a 10.000 / 1,2^(N − 1), con N contratos con
//! órdenes vivas, y tiene casi todas por debajo de 50 dólares o casi todo lo pedido sin llenar, no puede abrir en ese contrato
//! durante cinco minutos, y con diez contratos a la vez, en ninguno durante dos horas. Cerrar siempre puede. Con 25 contratos
//! son 126 órdenes en cada uno; con 40, ocho; con 50, una. La que se llena o se quita deja de contar para N: son los que tienen
//! orden a la vez. Regla y examen: PREREGISTRO_LAS_ORDENES_QUE_DEJA_PONER_BINANCE.md (26 dic 2026).
//!
//! Binance cuenta las de toda la cuenta. Con `TG_CARTERA_TOPE`, para la cuenta de verdad, los dos motores las cuentan juntas. Sin
//! ella cada uno las suyas, como en Testnet, que no aplica esta regla.

use super::*;
use signal_engine::mesa_cartera::Quedan;

pub(super) const CICLO_MS: u64 = 600_000;

/// Los dos motores comparten la consulta y las prohibiciones, que pueden durar varios ciclos.
#[derive(Default)]
pub(super) struct Estado {
    pub(super) acta: lineas::Acta,
    #[cfg(test)]
    pub(super) medir_simulacion: bool,
    #[cfg(test)]
    pub(super) vetos_simulados: [u64; 6],
    pub(super) lados: Option<LimiteLados>,
    /// Los dólares desde los que abren los modelos de monedas, según el archivo de la regla.
    pub(super) monedas: f64,
    /// Un motor vio la cuenta por debajo del suelo: vale para los dos.
    pub(super) agotada: bool,
    pub(super) sentidos: Mapa<f64>,
    ciclo: Option<u64>,
    pedido: u64,
    fallo: bool,
    hasta: Mapa<u64>,
    avisado: bool,
    pub(super) cupo: Cupo,
    pub(super) desfasadas: BTreeSet<String>,
    pub(super) fotos: Vec<Cuenta>,
    pub(super) tope: Option<f64>,
    pub(super) relojes: Vec<Instant>,
    pub(super) despachos: Vec<Instant>,
    pub(super) oscuras: Option<f64>,
    pub(super) retirando: BTreeSet<String>,
    pub(super) caducadas: BTreeSet<String>,
    pub(super) coberturas: Mapa<Mapa<(f64, u64)>>,
    pub(super) valores: Mapa<f64>,
    // Lista del operador y confirmación de cada acción en el último catálogo de ejecución.
    pub(super) empresas: Option<Mapa<bool>>,
    pub(super) revision: RevisionOrdenes,
    pub(super) reservas: Mapa<(f64, f64)>, // posición inicial absoluta y total, incluido lo llenado
    pub(super) marcas: Mapa<(u64, f64)>,
    // Las dos mesas pueden cruzar un corte mientras sigue en curso la petición anterior.
    pub(super) consulta_cupo: Arc<tokio::sync::Mutex<()>>,
    pub(super) lectura_tramos: std::sync::Weak<tokio::sync::OnceCell<Resultado<String>>>,
    pub(super) saltos: Mapa<f64>,
    pub(super) hora: u64,
    pub(super) costes: Option<Costes>,
    pub(super) aperturas: Option<Arc<Aperturas>>,
}

pub(super) fn sobre_la_mitad(f: &Value) -> bool {
    matches!((numero(&f["value"]), numero(&f["triggerValue"])),
        (Ok(x), Ok(tope)) if tope > 0.0 && x > tope / 2.0)
}

impl Estado {
    /// Una vez por ciclo, y otra al minuto si no contestó.
    pub(super) fn toca(&mut self, ahora: u64) -> bool {
        let ciclo = ahora / CICLO_MS;
        let repite = self.fallo && ahora >= self.pedido + MINUTO_MS;
        if ahora % CICLO_MS < 10_000 || !repite && self.ciclo.is_some_and(|c| c >= ciclo) {
            return false;
        }
        (self.ciclo, self.pedido, self.fallo) = (Some(ciclo), ahora, false);
        self.hasta.retain(|_, fin| *fin > ahora);
        true
    }
    pub(super) fn recibir(&mut self, texto: Resultado<String>) {
        let json = |s: &String| serde_json::from_str::<Value>(s).ok();
        let datos = texto.as_ref().ok().and_then(json).unwrap_or_default();
        let Some(lista) = datos["indicators"].as_object() else {
            self.fallo = true;
            if !std::mem::replace(&mut self.avisado, true) {
                let e = texto.err().unwrap_or_else(|| "sin indicadores".into());
                eprintln!("BOLSA apiTradingStatus: {e}");
            }
            return;
        };
        for (s, v) in lista {
            let Ok(filas) = filas(v) else { continue };
            let vetos = filas.iter().filter(|f| f["isLocked"] == true);
            let fin = vetos.filter_map(|f| f["plannedRecoverTime"].as_u64()).max();
            if let Some(t) = fin {
                let hasta = self.hasta.entry(s.clone()).or_default();
                *hasta = (*hasta).max(t);
            }
            if fin.is_some() || filas.iter().any(sobre_la_mitad) {
                println!("BOLSA apiTradingStatus {s} {v}");
            }
        }
    }
    pub(super) fn bloqueada(&self, s: &str, ahora: u64) -> bool {
        let fin = |k: &str| self.hasta.get(k).copied().unwrap_or_default();
        ahora < fin("ACCOUNT").max(fin(s))
    }
}

/// La parte del umbral que se gasta en abrir, y la que se gasta en cerrar.
const ABRE: f64 = 0.7;
const CIERRA: f64 = 0.9;

/// En cuántos contratos se tienen órdenes a la vez con la bolsa abierta, según cada cuánto se decide: cuanto más a menudo, más
/// veces se mueve cada orden, y menos caben. Con 50 dólares nunca han hecho falta más de 22.
pub(super) fn contratos(cada_ms: u64) -> usize {
    match cada_ms {
        0..2_000 => 20,
        2_000..10_000 => 25,
        10_000..60_000 => 28,
        _ => 33,
    }
}
/// Con la bolsa cerrada casi ninguna orden se mueve: nueve de cada diez contratos ponen cuatro o menos en un ciclo.
pub(super) const CERRADA: usize = 35;

/// Las puestas en este ciclo.
#[derive(Debug, Default)]
pub(super) struct Cupo {
    ciclo: u64,
    puestas: Mapa<u32>,
    ultima_alta: u32,
    /// Los contratos que ahora tienen una orden viva en cada motor, todos juntos, y los que más han tenido una a la vez.
    pub(super) vivas: [BTreeSet<String>; 2],
    con_orden: BTreeSet<String>,
    a_la_vez: usize,
}

impl Cupo {
    /// Empieza el ciclo si toca. `vivas`, los contratos que ahora tienen una orden.
    pub(super) fn mira<'a>(&mut self, t: u64, i: usize, v: impl Iterator<Item = &'a String>) {
        let ciclo = t / CICLO_MS;
        if ciclo > self.ciclo {
            if let Some((s, n)) = self.puestas.iter().max_by_key(|(_, n)| **n) {
                let juntos = self.a_la_vez;
                println!("BOLSA CUPO {juntos} contratos a la vez, y {n} órdenes en {s}");
            }
            *self = Self {
                ciclo,
                vivas: std::mem::take(&mut self.vivas),
                ..Self::default()
            };
        }
        self.vivas[i] = v.cloned().collect();
        self.con_orden = self.vivas.iter().flatten().cloned().collect();
        self.a_la_vez = self.a_la_vez.max(self.con_orden.len());
    }

    pub(super) fn retirar(&mut self, i: usize, s: &str) {
        self.vivas[i].remove(s);
        if self.vivas.iter().all(|ordenes| !ordenes.contains(s)) {
            self.con_orden.remove(s);
        }
    }

    /// Un sitio para esta orden. Quien abre deja otro para salir. Cerrar se puede siempre: Binance lo admite aunque se haya
    /// llegado al umbral, y sólo se apunta.
    pub(super) fn reservar(&mut self, s: &str, cierre: bool) -> Option<()> {
        let q = self.quedan(s, 1);
        (cierre || q.abrir > 0 && q.cerrar > 1).then(|| self.puesta(s, cierre))
    }

    pub(super) fn puesta(&mut self, s: &str, cierre: bool) {
        let n = self.puestas.entry(s.into()).or_default();
        *n += 1;
        self.ultima_alta = self.ultima_alta.max(if cierre { 0 } else { *n });
        self.con_orden.insert(s.into());
    }

    /// La que no salió o Binance rechazó no cuenta.
    pub(super) fn no_cuenta(&mut self, simbolo: &str, turno: u64) {
        let mismo = turno / CICLO_MS == self.ciclo;
        if let Some(n) = self.puestas.get_mut(simbolo).filter(|_| mismo) {
            *n = n.saturating_sub(1);
        }
    }

    /// Al crecer N también tienen que seguir cabiendo las órdenes anteriores.
    pub(super) fn quedan(&self, simbolo: &str, contratos: usize) -> Quedan {
        let uno_mas = usize::from(!self.con_orden.contains(simbolo));
        let n = contratos.max(self.con_orden.len() + uno_mas).max(1);
        let umbral = 1e4 / 1.2f64.powi(n as i32 - 1);
        let (a, c) = ((ABRE * umbral) as u32, (CIERRA * umbral) as u32);
        let excede = self.ultima_alta > a || self.puestas.values().any(|&n| n > c);
        let van = self.puestas.get(simbolo).copied().unwrap_or(0);
        let van = if uno_mas > 0 && excede { u32::MAX } else { van };
        Quedan {
            abrir: a.saturating_sub(van),
            cerrar: c.saturating_sub(van),
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    // Sin `fallo`, un error al empezar el ciclo deja diez minutos sin saber si Binance ha parado algo.
    #[test]
    fn si_no_contesta_se_vuelve_a_mirar_al_minuto() {
        let mut e = Estado::default();
        let t = CICLO_MS + 10_000;
        assert!(e.toca(t));
        e.recibir(Err("503".into()));
        assert!(!e.toca(t + MINUTO_MS - 1) && e.toca(t + MINUTO_MS));
        e.recibir(Ok(r#"{"indicators":{}}"#.into()));
        assert!(!e.toca(2 * CICLO_MS - 1) && e.toca(2 * CICLO_MS + 10_000));
    }

    // Hasta la última retirada cuenta una sola vez, incluso entre dos pulsos.
    #[test]
    fn el_ultimo_que_se_despide_libera_el_contrato() {
        let mut c = Cupo::default();
        let s = String::from("A");
        for i in 0..2 {
            c.mira(CICLO_MS, i, std::iter::once(&s));
        }
        c.retirar(0, &s);
        assert!(c.con_orden.contains(&s));
        c.retirar(1, &s);
        assert!(c.con_orden.is_empty());
    }

    #[test]
    fn el_umbral_de_binance_no_se_alcanza_nunca() {
        let umbral = |n: usize| 1e4 / 1.2f64.powi(n as i32 - 1);
        let quedan = |n| Cupo::default().quedan("A", n);
        assert_eq!(
            quedan(20),
            Quedan {
                abrir: 219,
                cerrar: 281
            }
        );
        assert_eq!(
            quedan(25),
            Quedan {
                abrir: 88,
                cerrar: 113
            }
        );
        assert_eq!(
            quedan(40),
            Quedan {
                abrir: 5,
                cerrar: 7
            }
        );
        assert_eq!(
            quedan(60),
            Quedan {
                abrir: 0,
                cerrar: 0
            }
        );
        for n in 1..=45 {
            assert!(f64::from(quedan(n).cerrar) < umbral(n), "{n}");
        }
        let nombres: Vec<String> = (0..60).map(|i| format!("C{i}")).collect();
        let mut c = Cupo::default();
        c.mira(CICLO_MS, 0, nombres[..10].iter());
        for _ in 0..3 {
            c.reservar("C0", false).unwrap();
        }
        c.no_cuenta("C0", CICLO_MS);
        // Los que se piensa tener mandan mientras no haya más
        assert_eq!(
            c.quedan("C0", 25),
            Quedan {
                abrir: 86,
                cerrar: 111
            }
        );
        assert_eq!(
            c.quedan("C1", 25),
            Quedan {
                abrir: 88,
                cerrar: 113
            }
        );
        c.mira(CICLO_MS + 1, 0, nombres[..40].iter());
        assert_eq!(
            c.quedan("C0", 25),
            Quedan {
                abrir: 3,
                cerrar: 5
            }
        );
        // El que entraría de más también cuenta
        assert_eq!(
            c.quedan("C50", 25),
            Quedan {
                abrir: 4,
                cerrar: 6
            }
        );
        // Otro ciclo empieza de cero
        c.mira(2 * CICLO_MS, 0, nombres[..2].iter());
        assert_eq!(
            c.quedan("C0", 25),
            Quedan {
                abrir: 88,
                cerrar: 113
            }
        );
        assert_eq!(c.con_orden.len(), 2);
    }

    #[test]
    fn cuanto_mas_a_menudo_se_decide_menos_contratos() {
        let n = [1_000, 5_000, 15_000, 60_000].map(contratos);
        assert_eq!(n, [20, 25, 28, 33]);
        // Moviendo cada orden siempre que se puede, el cupo de abrir alcanza para casi todo el ciclo
        for (cada, n) in [(5_250, 20), (7_000, 25), (15_000, 28), (30_000, 33)] {
            assert!(u64::from(Cupo::default().quedan("A", n).abrir) + 1 >= CICLO_MS / cada);
        }
        // Y una salida que caduca al ponerse y se repone en cada decisión, que sale sin cupo, no llega al umbral de Binance
        for cada in [5_000, 10_000, 15_000, 30_000, 60_000] {
            let umbral = 1e4 / 1.2f64.powi(contratos(cada) as i32 - 1);
            assert!(((CICLO_MS / cada) as f64) < umbral, "{cada}");
        }
    }
}
