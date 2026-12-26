//! La mesa que lleva las órdenes de la cartera: una viva por moneda como mucho, y ninguna nueva hasta
//! saber cómo acabó la anterior. Decide qué mandar; no habla con Binance.
//!
//! Quien la usa le pasa el libro cada segundo ([`Mesa::segundo`]) y todo lo que Binance cuente de una
//! orden, venga por donde venga ([`Mesa::parte`], [`Mesa::no_existe`]). Una respuesta perdida se
//! resuelve preguntando, nunca repitiendo la orden.

use crate::orden_cartera::{quiere, Cotizacion, Lado, Quiere, VENTANA_MS};

/// Cada cuánto se puede mover una orden. Con 1, 2, 5 o 10 segundos el coste medido es el mismo.
pub const REFRESCO_MS: u64 = 5_000;
/// Cuándo se pregunta por una orden que debería haber contestado, y por una que sólo espera.
const PREGUNTA_MS: u64 = 5_000;
const REPASO_MS: u64 = 30_000;
/// «Esa orden no existe» sólo se cree cuando ya no puede llegar: el doble del `recvWindow` de 5 s.
pub const NO_LLEGA_MS: u64 = 10_000;

/// Reglas de Binance para una moneda.
#[derive(Clone, Copy, Debug)]
pub struct Regla {
    pub paso: f64,
    pub minimo_usdt: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mandato {
    /// Orden que sólo espera (GTX).
    Poner {
        moneda: usize,
        id: u64,
        lado: Lado,
        cantidad: f64,
        precio: f64,
        solo_reduce: bool,
    },
    Quitar {
        moneda: usize,
        id: u64,
    },
    /// Orden a mercado.
    Cruzar {
        moneda: usize,
        id: u64,
        lado: Lado,
        cantidad: f64,
        solo_reduce: bool,
    },
    Preguntar {
        moneda: usize,
        id: u64,
    },
}

#[derive(Clone, Copy, Debug)]
struct Viva {
    id: u64,
    lado: Lado,
    cantidad: f64,
    /// `None` si cruza el mercado.
    precio: Option<f64>,
    llenado: f64,
    enviada_ms: u64,
    /// Última vez que se mandó o se preguntó algo de ella.
    hablado_ms: u64,
    quitando: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Linea {
    posicion: f64,
    meta: f64,
    empezo_ms: Option<u64>,
    enviada_ms: Option<u64>,
    viva: Option<Viva>,
}

#[derive(Clone, Debug)]
pub struct Mesa {
    reglas: Vec<Regla>,
    lineas: Vec<Linea>,
    siguiente: u64,
    refresco_ms: u64,
    ventana_ms: u64,
}

impl Mesa {
    /// `posiciones` son las que dice Binance al arrancar, sin órdenes vivas. `primer_id` tiene que ser
    /// mayor que cualquiera usado antes.
    pub fn nueva(reglas: Vec<Regla>, posiciones: &[f64], primer_id: u64) -> Option<Self> {
        let bien = reglas.len() == posiciones.len()
            && posiciones.iter().all(|p| p.is_finite())
            && reglas.iter().all(|r| r.paso > 0.0 && r.minimo_usdt >= 0.0);
        let linea = |p: &f64| Linea {
            posicion: *p,
            meta: *p,
            ..Linea::default()
        };
        bien.then(|| Self {
            lineas: posiciones.iter().map(linea).collect(),
            reglas,
            siguiente: primer_id,
            refresco_ms: REFRESCO_MS,
            ventana_ms: VENTANA_MS,
        })
    }

    /// Otra calma: cada cuánto se puede mover una orden, y cuánto se espera antes de cruzar.
    pub fn con_calma(mut self, refresco_ms: u64, ventana_ms: u64) -> Self {
        (self.refresco_ms, self.ventana_ms) = (refresco_ms, ventana_ms);
        self
    }

    pub fn posicion(&self, moneda: usize) -> f64 {
        self.lineas[moneda].posicion
    }

    /// Ninguna orden viva en ninguna moneda.
    pub fn quieta(&self) -> bool {
        self.lineas.iter().all(|l| l.viva.is_none())
    }

    /// Posición que se quiere, en unidades de la moneda; negativa es vendida. Empieza otra hora, y la orden que haya se
    /// puede mover ya: sin esto, cada minuto saldría un poco más tarde que el anterior.
    pub fn quiero(&mut self, moneda: usize, meta: f64) {
        if meta.is_finite() {
            let l = &mut self.lineas[moneda];
            (l.meta, l.empezo_ms, l.enviada_ms) = (meta, None, None);
        }
    }

    /// Lo que Binance dice de una orden: cuánto lleva lleno en total y si sigue viva. Los avisos
    /// repetidos, atrasados o de otra orden no cambian nada.
    pub fn parte(&mut self, moneda: usize, id: u64, llenado: f64, sigue: bool) {
        let l = &mut self.lineas[moneda];
        let Some(v) = l.viva.as_mut().filter(|v| v.id == id) else {
            return;
        };
        if llenado > v.llenado {
            l.posicion += signo(v.lado) * (llenado - v.llenado);
            v.llenado = llenado;
        }
        if !sigue {
            l.viva = None;
        }
    }

    /// Binance no conoce la orden. Recién mandada puede estar en camino, así que se espera.
    pub fn no_existe(&mut self, moneda: usize, id: u64, ahora_ms: u64) {
        let l = &mut self.lineas[moneda];
        if l.viva
            .is_some_and(|v| v.id == id && ahora_ms.saturating_sub(v.enviada_ms) >= NO_LLEGA_MS)
        {
            l.viva = None;
        }
    }

    /// Una vez por segundo. `libros` y `notas`, uno por moneda. Con `freno` se retira todo y no se manda
    /// nada nuevo.
    pub fn segundo(
        &mut self,
        ahora_ms: u64,
        libros: &[Cotizacion],
        notas: &[f64],
        freno: bool,
    ) -> Vec<Mandato> {
        let mut salida = Vec::new();
        let ya_llevaba = VENTANA_MS.saturating_sub(self.ventana_ms);
        for (moneda, l) in self.lineas.iter_mut().enumerate() {
            let (Some(&libro), Some(&nota)) = (libros.get(moneda), notas.get(moneda)) else {
                continue;
            };
            let falta = l.falta(self.reglas[moneda], libro);
            if freno || (falta.is_none() && l.viva.is_none()) {
                l.empezo_ms = None;
            }
            let resta = l.meta - l.posicion;
            // una orden viva se deja acabar aunque su resto ya no llegue al mínimo
            let lado = l.viva.map(|v| v.lado).or(falta.map(|f| f.0));
            let quiere = match lado {
                Some(lado) if !freno => {
                    let empezo = *l.empezo_ms.get_or_insert(ahora_ms);
                    let lleva = ahora_ms.saturating_sub(empezo) + ya_llevaba;
                    let q = quiere(lado, lleva, ahora_ms, libro, nota);
                    if q == Quiere::Soltar {
                        l.empezo_ms = None;
                    }
                    q
                }
                _ => Quiere::Fuera,
            };
            if let Some(v) = l.viva.as_mut() {
                let callada = ahora_ms.saturating_sub(v.hablado_ms);
                let cabe = v.cantidad - v.llenado
                    <= signo(v.lado) * resta + self.reglas[moneda].paso * 1e-3;
                let en_su_sitio =
                    v.precio.is_none() || quiere == v.precio.map_or(Quiere::Fuera, Quiere::Precio);
                let puede_mover =
                    (l.enviada_ms).is_none_or(|t| ahora_ms.saturating_sub(t) >= self.refresco_ms);
                if v.quitando || v.precio.is_none() {
                    // contestará o hay que preguntar; si al preguntar sigue viva, se retira otra vez
                    if callada >= PREGUNTA_MS {
                        v.hablado_ms = ahora_ms;
                        salida.push(Mandato::Preguntar { moneda, id: v.id });
                        if v.quitando {
                            salida.push(Mandato::Quitar { moneda, id: v.id });
                        }
                    }
                } else if freno || !cabe || (!en_su_sitio && puede_mover) {
                    (v.quitando, v.hablado_ms) = (true, ahora_ms);
                    salida.push(Mandato::Quitar { moneda, id: v.id });
                } else {
                    l.enviada_ms.get_or_insert(ahora_ms); // se queda donde está: su calma empieza ahora
                    if callada >= REPASO_MS {
                        v.hablado_ms = ahora_ms;
                        salida.push(Mandato::Preguntar { moneda, id: v.id });
                    }
                }
                continue;
            }
            let espera = l
                .enviada_ms
                .is_some_and(|t| ahora_ms.saturating_sub(t) < self.refresco_ms);
            let (Some((lado, cantidad, solo_reduce)), false) = (falta, espera) else {
                continue;
            };
            let id = self.siguiente;
            let precio = match quiere {
                Quiere::Precio(precio) => {
                    salida.push(Mandato::Poner {
                        moneda,
                        id,
                        lado,
                        cantidad,
                        precio,
                        solo_reduce,
                    });
                    Some(precio)
                }
                Quiere::Cruzar => {
                    salida.push(Mandato::Cruzar {
                        moneda,
                        id,
                        lado,
                        cantidad,
                        solo_reduce,
                    });
                    None
                }
                Quiere::Fuera | Quiere::Soltar => continue,
            };
            self.siguiente += 1;
            l.enviada_ms = Some(ahora_ms);
            l.viva = Some(Viva {
                id,
                lado,
                cantidad,
                precio,
                llenado: 0.0,
                enviada_ms: ahora_ms,
                hablado_ms: ahora_ms,
                quitando: false,
            });
        }
        salida
    }
}

fn signo(lado: Lado) -> f64 {
    match lado {
        Lado::Compra => 1.0,
        Lado::Venta => -1.0,
    }
}

impl Linea {
    /// Lado, cantidad y si sólo reduce. Primero se cierra lo que sobra y después se abre lo contrario:
    /// cerrar del todo no tiene mínimo y así nunca se queda una posición atrapada. `None` si no falta
    /// nada que Binance acepte.
    fn falta(&self, regla: Regla, libro: Cotizacion) -> Option<(Lado, f64, bool)> {
        let resta = self.meta - self.posicion;
        let lado = if resta > 0.0 {
            Lado::Compra
        } else {
            Lado::Venta
        };
        // menos de medio paso es redondeo, no una posición
        let hay = self.posicion.abs() > regla.paso * 0.5;
        let solo_reduce = hay && self.posicion * resta < 0.0;
        let cierra = solo_reduce && resta.abs() >= self.posicion.abs() * (1.0 - 1e-9);
        let tope = if cierra {
            self.posicion.abs()
        } else {
            resta.abs()
        };
        let cantidad = (tope / regla.paso + 1e-6).floor() * regla.paso;
        let basta = cierra || cantidad * libro.compra >= regla.minimo_usdt;
        (cantidad > 0.0 && basta).then_some((lado, cantidad, solo_reduce))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct Azar(u64);
    impl Azar {
        fn uno(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as f64 / 2_147_483_648.0
        }
        fn si(&mut self, p: f64) -> bool {
            self.uno() < p
        }
    }

    struct Puesta {
        moneda: usize,
        lado: Lado,
        cantidad: f64,
        llenado: f64,
        precio: f64,
        viva: bool,
    }

    /// Un Binance que pierde peticiones y respuestas, entrega tarde, llena a trozos y rechaza. Comprueba,
    /// con SU cuenta y no con la de la mesa, que nunca hay dos órdenes vivas en una moneda ni una orden
    /// que se pase de lo que falta.
    #[derive(Default)]
    struct Bolsa {
        posicion: Vec<f64>,
        ordenes: HashMap<u64, Puesta>,
        camino: Vec<(u64, Mandato)>,
        mandadas: usize,
    }

    impl Bolsa {
        #[allow(clippy::too_many_arguments)]
        fn llega(
            &mut self,
            m: Mandato,
            metas: &[f64],
            libros: &[Cotizacion],
            fallos: f64,
            az: &mut Azar,
            mesa: &mut Mesa,
            ahora: u64,
        ) {
            let responde = !az.si(fallos);
            match m {
                Mandato::Poner {
                    moneda,
                    id,
                    lado,
                    cantidad,
                    solo_reduce,
                    ..
                }
                | Mandato::Cruzar {
                    moneda,
                    id,
                    lado,
                    cantidad,
                    solo_reduce,
                } => {
                    let resta = signo(lado) * (metas[moneda] - self.posicion[moneda]);
                    assert!(cantidad <= resta + 1e-6, "se pasa: {m:?}, faltaba {resta}");
                    assert!(!self.ordenes.contains_key(&id), "identificador repetido");
                    assert!(
                        !self.ordenes.values().any(|o| o.viva && o.moneda == moneda),
                        "dos órdenes vivas: {m:?}"
                    );
                    if solo_reduce {
                        assert!(self.posicion[moneda] * signo(lado) < 0.0);
                    }
                    self.mandadas += 1;
                    let c = libros[moneda];
                    let precio = match m {
                        Mandato::Poner { precio, .. } => precio,
                        _ => f64::NAN,
                    };
                    let cruza = match lado {
                        Lado::Compra => precio >= c.venta,
                        Lado::Venta => precio <= c.compra,
                    };
                    let mercado = precio.is_nan();
                    let llenado = if mercado { cantidad } else { 0.0 };
                    self.posicion[moneda] += signo(lado) * llenado;
                    let viva = !mercado && !cruza && !az.si(fallos / 4.0);
                    self.ordenes.insert(
                        id,
                        Puesta {
                            moneda,
                            lado,
                            cantidad,
                            llenado,
                            precio,
                            viva,
                        },
                    );
                    if responde {
                        mesa.parte(moneda, id, llenado, viva);
                    }
                }
                Mandato::Quitar { moneda, id } => {
                    if let Some(o) = self.ordenes.get_mut(&id) {
                        o.viva = false;
                        if responde {
                            mesa.parte(moneda, id, o.llenado, false);
                        }
                    } else if responde {
                        mesa.no_existe(moneda, id, ahora);
                    }
                }
                Mandato::Preguntar { moneda, id } if responde => match self.ordenes.get(&id) {
                    Some(o) => mesa.parte(moneda, id, o.llenado, o.viva),
                    None => mesa.no_existe(moneda, id, ahora),
                },
                Mandato::Preguntar { .. } => {}
            }
        }

        fn llena(&mut self, libros: &[Cotizacion], fallos: f64, az: &mut Azar, mesa: &mut Mesa) {
            for (id, o) in self.ordenes.iter_mut().filter(|(_, o)| o.viva) {
                let c = libros[o.moneda];
                let toca = match o.lado {
                    Lado::Compra => c.venta <= o.precio,
                    Lado::Venta => c.compra >= o.precio,
                };
                if !toca && !az.si(0.02) {
                    continue;
                }
                let trozo = (o.cantidad * az.uno() * 1000.0).ceil() / 1000.0;
                let nuevo = if toca {
                    o.cantidad
                } else {
                    (o.llenado + trozo).min(o.cantidad)
                };
                self.posicion[o.moneda] += signo(o.lado) * (nuevo - o.llenado);
                o.llenado = nuevo;
                o.viva = nuevo < o.cantidad;
                if !az.si(fallos) {
                    mesa.parte(o.moneda, *id, o.llenado, o.viva);
                }
                if az.si(fallos) {
                    mesa.parte(o.moneda, *id, o.llenado * 0.5, true); // aviso viejo que llega tarde
                }
            }
        }
    }

    const N: usize = 5;
    const REGLA: Regla = Regla {
        paso: 0.001,
        minimo_usdt: 5.0,
    };

    /// Tres horas de mercado con cambios de meta y frenos. Devuelve la bolsa y las metas finales.
    fn corrida(semilla: u64, fallos: f64) -> (Bolsa, Vec<f64>, Mesa) {
        let mut az = Azar(semilla);
        let mut bolsa = Bolsa {
            posicion: vec![0.0; N],
            ..Bolsa::default()
        };
        let mut mesa = Mesa::nueva(vec![REGLA; N], &[0.0; N], 1).unwrap();
        let (mut p, mut metas) = ([100.0f64; N], vec![0.0; N]);
        let mut freno_hasta = 0;
        for s in 0..14_400u64 {
            let ahora = s * 1000;
            let libros: Vec<Cotizacion> = p
                .iter_mut()
                .map(|p| {
                    *p *= ((az.uno() - 0.5) * 6e-4).exp();
                    Cotizacion {
                        compra: *p * 0.9999,
                        venta: *p * 1.0001,
                        hora_ms: ahora,
                    }
                })
                .collect();
            if s < 10_800 {
                if s % 1200 == 0 {
                    for (i, m) in metas.iter_mut().enumerate() {
                        *m = if az.si(0.2) {
                            0.0
                        } else {
                            ((az.uno() - 0.5) * 4.0 * 1000.0).round() / 1000.0
                        };
                        mesa.quiero(i, *m);
                    }
                }
                if az.si(0.0005) {
                    freno_hasta = s + 60;
                }
            }
            let notas: Vec<f64> = (0..N).map(|_| az.uno() - 0.5).collect();
            for m in mesa.segundo(ahora, &libros, &notas, s < freno_hasta) {
                if !az.si(fallos) {
                    let tarda = if az.si(fallos) {
                        (az.uno() * 4.0) as u64
                    } else {
                        0
                    };
                    bolsa.camino.push((s + tarda, m));
                }
            }
            for (cuando, m) in std::mem::take(&mut bolsa.camino) {
                if cuando <= s {
                    bolsa.llega(m, &metas, &libros, fallos, &mut az, &mut mesa, ahora);
                } else {
                    bolsa.camino.push((cuando, m));
                }
            }
            bolsa.llena(&libros, fallos, &mut az, &mut mesa);
        }
        (bolsa, metas, mesa)
    }

    #[test]
    fn nunca_repite_ni_se_pasa_y_siempre_llega() {
        for semilla in 1..=60 {
            for fallos in [0.0, 0.1, 0.4] {
                let (bolsa, metas, mesa) = corrida(semilla, fallos);
                assert!(
                    mesa.quieta(),
                    "semilla {semilla}, fallos {fallos}: queda una orden viva"
                );
                for (i, meta) in metas.iter().enumerate() {
                    let real = bolsa.posicion[i];
                    assert!(
                        (real - mesa.posicion(i)).abs() < 1e-6,
                        "semilla {semilla}: la mesa cree otra posición"
                    );
                    assert!(
                        (real - meta).abs() * 100.0 < 8.0,
                        "semilla {semilla}, fallos {fallos}: {real} y quería {meta}"
                    );
                }
                assert!(bolsa.mandadas > N, "no ha hecho nada");
            }
        }
    }

    fn libro(ahora: u64) -> [Cotizacion; 1] {
        [Cotizacion {
            compra: 99.0,
            venta: 101.0,
            hora_ms: ahora,
        }]
    }

    fn una(posicion: f64) -> Mesa {
        Mesa::nueva(vec![REGLA], &[posicion], 7).unwrap()
    }

    #[test]
    fn respuesta_perdida_se_pregunta_y_no_se_repite() {
        let mut m = una(0.0);
        m.quiero(0, 1.0);
        let primero = m.segundo(0, &libro(0), &[1.0], false);
        assert!(matches!(primero[..], [Mandato::Poner { id: 7, .. }]));
        let mut vistos = Vec::new();
        for s in 1..40u64 {
            vistos.extend(m.segundo(s * 1000, &libro(s * 1000), &[1.0], false));
            m.no_existe(0, 7, s * 1000 / 5); // demasiado pronto: puede estar en camino
        }
        assert_eq!(vistos, [Mandato::Preguntar { moneda: 0, id: 7 }]);
        m.no_existe(0, 7, NO_LLEGA_MS);
        assert!(matches!(
            m.segundo(40_000, &libro(40_000), &[1.0], false)[..],
            [Mandato::Poner { id: 8, .. }]
        ));
    }

    #[test]
    fn el_freno_retira_y_no_pone() {
        let mut m = una(0.0);
        m.quiero(0, 1.0);
        m.segundo(0, &libro(0), &[1.0], false);
        assert_eq!(
            m.segundo(1000, &libro(1000), &[1.0], true),
            [Mandato::Quitar { moneda: 0, id: 7 }]
        );
        m.parte(0, 7, 0.4, false);
        assert_eq!(m.posicion(0), 0.4);
        for s in 2..4000u64 {
            assert!(m
                .segundo(s * 1000, &libro(s * 1000), &[1.0], true)
                .is_empty());
        }
    }

    /// Si la meta baja con la orden puesta, se retira sin esperar al refresco.
    #[test]
    fn cambiar_la_meta_retira_lo_que_sobra() {
        for (meta, mandato) in [(0.3, true), (-1.0, true), (1.0, false), (2.0, false)] {
            let mut m = una(0.0);
            m.quiero(0, 1.0);
            m.segundo(0, &libro(0), &[1.0], false);
            m.quiero(0, meta);
            let v = m.segundo(1000, &libro(1000), &[1.0], false);
            let quita = [Mandato::Quitar { moneda: 0, id: 7 }];
            assert_eq!(v, if mandato { &quita[..] } else { &[] }, "meta {meta}");
        }
    }

    /// Cerrar no tiene mínimo; abrir, sí. De comprado a vendido se pasa por cero.
    #[test]
    fn cierra_antes_de_abrir_lo_contrario() {
        let mut m = una(0.02);
        m.quiero(0, -1.0);
        let v = m.segundo(0, &libro(0), &[-1.0], false);
        assert!(
            matches!(v[..], [Mandato::Poner { id: 7, cantidad, solo_reduce: true, .. }] if (cantidad - 0.02).abs() < 1e-9),
            "dos dólares, pero cierra: {v:?}"
        );
        m.parte(0, 7, 0.02, false);
        let v = m.segundo(5000, &libro(5000), &[-1.0], false);
        assert!(
            matches!(v[..], [Mandato::Poner { id: 8, lado: Lado::Venta, cantidad, solo_reduce: false, .. }] if (cantidad - 1.0).abs() < 1e-9),
            "{v:?}"
        );
        let mut m = una(0.0);
        m.quiero(0, 0.04);
        assert!(
            m.segundo(0, &libro(0), &[1.0], false).is_empty(),
            "no llega al mínimo"
        );
        assert!(Mesa::nueva(vec![REGLA], &[f64::NAN], 1).is_none());
    }
}
