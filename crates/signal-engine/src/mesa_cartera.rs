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
/// Con cupo de órdenes, la que ha vivido menos que esto no se cambia por otra: a quien quita casi todo antes de cinco
/// segundos Binance no le deja abrir.
const VIDA_MS: u64 = 5_250;
/// Lo que vale la orden de coger lo que haya. Da para quitar antes la que espera.
const COGE_MS: u64 = 10_000;
/// «Esa orden no existe» sólo se cree cuando ya no puede llegar: el doble del `recvWindow` de 5 s.
pub const NO_LLEGA_MS: u64 = 10_000;

/// Reglas de Binance para una moneda.
#[derive(Clone, Copy, Debug)]
pub struct Regla {
    pub paso: f64,
    pub minimo_usdt: f64,
    /// El escalón del precio, si las órdenes se ponen uno por delante del mejor cuando hay sitio. Cero, si van con él.
    pub escalon: f64,
}

/// Las órdenes que Binance deja poner todavía en un contrato antes de que acabe su ciclo de diez minutos: para abrir y para
/// cerrar. Cerrar lo deja siempre: sin cupo, una salida deja de perseguir al precio, pero se pone, y al acabar su tiempo cruza.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quedan {
    pub abrir: u32,
    pub cerrar: u32,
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
    /// Cambia la misma GTX. La cantidad es el total, incluido lo que ya se llenó.
    Mover {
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
    /// Coge lo que haya al mejor precio del otro lado, y lo que no haya no espera (IOC).
    Coger {
        moneda: usize,
        id: u64,
        lado: Lado,
        cantidad: f64,
        precio: f64,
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
    solo_reduce: bool,
    confirmada: bool,
    /// Total, referencia de ganancia y hora del cambio aún sin confirmar.
    moviendo: Option<(f64, Option<f64>, u64)>,
    cantidad: f64,
    /// `None` si no espera en el libro: la que cruza el mercado y la que coge lo que hay.
    precio: Option<f64>,
    llenado: f64,
    enviada_ms: u64,
    /// Última vez que se mandó o se preguntó algo de ella.
    hablado_ms: u64,
    quitando: bool,
    /// Si no es para llegar a la meta sino para vender con ganancia lo que ya se lleva, a qué precio se quería.
    ganando: Option<f64>,
    /// Si es la que coge lo que hay, lo que se le había dicho: si no llega a salir, se vuelve a pedir igual.
    cogiendo: Option<Golpe>,
}

/// Lo que no espera en el libro: hasta estos dólares, y pagando como mucho esto por encima de lo que costaría esperando, en tanto
/// por uno. Con el instante en que se miró por primera vez y el último precio que ha merecido la pena desde entonces.
#[derive(Clone, Copy, Debug)]
struct Golpe {
    dolares: f64,
    mas: f64,
    desde: Option<u64>,
    tope: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Linea {
    posicion: f64,
    meta: f64,
    empezo_ms: Option<u64>,
    enviada_ms: Option<u64>,
    viva: Option<Viva>,
    /// Lo que se lleva se suelta si el precio se va así de lejos del medio, a favor y en tanto por uno.
    aparte: Option<f64>,
    /// Ese precio, desde que se vio el libro.
    gana_en: Option<f64>,
    /// Lo que sobra sale ya, cruzando.
    prisa: bool,
    /// De lo que falta por abrir, lo que no espera en el libro.
    coge: Option<Golpe>,
}

/// Un precio que se ha movido menos que esto no merece mover la orden que espera la ganancia.
const CASI: f64 = 2e-4;

#[derive(Clone, Debug)]
pub struct Mesa {
    reglas: Vec<Regla>,
    lineas: Vec<Linea>,
    siguiente: u64,
    refresco_ms: u64,
    ventana_ms: u64,
    quedan: Vec<Quedan>,
    mueve: bool,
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
            quedan: Vec::new(),
            mueve: false,
        })
    }

    /// Una nueva línea de bolsa, sin renumerar órdenes ni perder sus llenados.
    pub fn insertar(&mut self, i: usize, regla: Regla, posicion: f64) {
        self.reglas.insert(i, regla);
        self.lineas.insert(
            i,
            Linea {
                posicion,
                meta: posicion,
                ..Default::default()
            },
        );
        self.quedan.clear();
    }

    /// Otra calma: cada cuánto se puede mover una orden, y cuánto se espera antes de cruzar.
    pub fn con_calma(mut self, refresco_ms: u64, ventana_ms: u64) -> Self {
        (self.refresco_ms, self.ventana_ms) = (refresco_ms, ventana_ms);
        self
    }

    pub fn habilitar_movimientos(&mut self) {
        self.mueve = true;
    }

    /// Precio y total que confirma el cambio o la consulta. None si ni siquiera se programó.
    pub fn resultado_movimiento(&mut self, moneda: usize, id: u64, orden: Option<(f64, f64)>) {
        let l = &mut self.lineas[moneda];
        let Some(v) = l.viva.as_mut().filter(|v| v.id == id) else {
            return;
        };
        if orden.is_none() && v.moviendo.is_some() {
            l.enviada_ms = None;
        }
        if let (Some((_, ganando, hora)), Some((precio, total))) = (v.moviendo.take(), orden) {
            if v.precio != Some(precio) || v.cantidad != total {
                v.ganando = ganando;
                v.enviada_ms = hora;
            }
            (v.precio, v.cantidad) = (Some(precio), total);
        }
    }

    /// Lo que deja poner Binance en cada moneda, antes de cada [`Mesa::segundo`]. Sin cupo, la orden que hay se queda donde
    /// está mientras valga, y no se pone otra que abra. Si nunca se dice, no hay tope.
    pub fn quedan(&mut self, quedan: Vec<Quedan>) {
        self.quedan = quedan;
    }

    pub fn posicion(&self, moneda: usize) -> f64 {
        self.lineas[moneda].posicion
    }

    /// Conserva las salidas aunque el margen impida abrir con una meta anterior.
    pub fn solo_reducir(&mut self) {
        (0..self.lineas.len()).for_each(|i| self.no_abre(i));
    }

    /// Lo mismo en una sola, si ya no se sabe lo que vale.
    pub fn no_abre(&mut self, moneda: usize) {
        let l = &mut self.lineas[moneda];
        l.meta = l.meta.clamp(l.posicion.min(0.0), l.posicion.max(0.0));
    }

    /// Conservar la antigüedad del cierre si ya se estaba saliendo.
    pub fn retirar_contrato(&mut self, moneda: usize) {
        if self.lineas[moneda].meta != 0.0 {
            self.quiero(moneda, 0.);
        }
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
            (l.aparte, l.gana_en, l.prisa, l.coge) = (None, None, false, None);
            if let Some(v) = &mut l.viva {
                v.cogiendo = None;
            }
        }
    }

    /// Lo que sobra para llegar a lo último que se quiso sale ya, cruzando el libro. Entrar, no: eso espera como siempre. Vale
    /// hasta el siguiente [`Mesa::quiero`]. Devuelve en cuánto se va a quedar.
    pub fn ya(&mut self, moneda: usize) -> f64 {
        let l = &mut self.lineas[moneda];
        l.prisa = true;
        l.meta
    }

    /// Lo que falta por abrir promete tanto que no espera: antes que nada se coge lo que haya del otro lado, una vez, hasta estos
    /// dólares y sin pagar más que esto, en tanto por uno, por encima de lo que costaría esperando. Lo demás espera en el libro
    /// como siempre, y si el otro lado está más lejos, todo. Va después de [`Mesa::quiero`], y si en [`COGE_MS`] no se ha podido,
    /// ya no se sabe si lo sigue prometiendo y espera todo.
    pub fn coge(&mut self, moneda: usize, dolares: f64, mas: f64) {
        let vale = dolares.is_finite() && dolares > 0.0 && (0.0..1.0).contains(&mas);
        self.lineas[moneda].coge = vale.then_some(Golpe {
            dolares,
            mas,
            desde: None,
            tope: None,
        });
    }

    /// Lo que se lleva se queda como está, y espera en el libro a venderse entero con esta ganancia desde el precio medio de
    /// ahora, en tanto por uno. Vale hasta el siguiente [`Mesa::quiero`]. La meta es lo que haya en cada momento, aunque la
    /// cuenta lo supiera antes que la mesa: ni se vuelve a comprar lo que se acaba de vender, ni se vende lo que se acaba de
    /// comprar.
    pub fn gana(&mut self, moneda: usize, aparte: f64) {
        if aparte.is_finite() && aparte > 0.0 {
            let l = &mut self.lineas[moneda];
            (l.meta, l.aparte) = (l.posicion, Some(aparte));
        }
    }

    /// Lo que Binance dice de una orden: cuánto lleva lleno en total y si sigue viva. Los avisos
    /// repetidos, atrasados o de otra orden no cambian nada.
    pub fn parte(&mut self, moneda: usize, id: u64, llenado: f64, sigue: bool) {
        let l = &mut self.lineas[moneda];
        let Some(v) = l.viva.as_mut().filter(|v| v.id == id) else {
            return;
        };
        v.confirmada = sigue;
        if llenado > v.llenado {
            // Si entretanto se decidió otra cosa, la meta es la nueva
            let bastaba = l.aparte.is_some() || v.ganando.is_some() && l.meta == l.posicion;
            l.posicion += signo(v.lado) * (llenado - v.llenado);
            v.llenado = llenado;
            if bastaba {
                l.meta = l.posicion;
            }
        }
        if !sigue {
            l.viva = None;
        }
    }

    /// La orden que se acaba de pedir sale con menos, que es lo que cabe en la cuenta.
    pub fn ajustar_alta(&mut self, moneda: usize, cantidad: f64) {
        if let Some(v) = &mut self.lineas[moneda].viva {
            let cambio = v.moviendo.as_mut().map(|m| &mut m.0);
            *cambio.unwrap_or(&mut v.cantidad) = cantidad;
        }
    }

    /// No hubo sitio para mandarla: ni existe, ni empieza ninguna calma. Se vuelve a intentar al segundo siguiente.
    pub fn no_salio(&mut self, moneda: usize, id: u64) {
        let l = &mut self.lineas[moneda];
        if l.viva.is_some_and(|v| v.id == id && v.moviendo.is_some()) {
            return self.resultado_movimiento(moneda, id, None);
        }
        if let Some(v) = l.viva.filter(|v| v.id == id) {
            (l.viva, l.enviada_ms) = (None, None);
            l.coge = l.coge.or(v.cogiendo);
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
        self.tramitar(ahora_ms, freno, |i| Some((*libros.get(i)?, *notas.get(i)?)))
    }

    /// Sólo avanzan las líneas a las que se entrega un precio.
    pub fn tramitar<F>(&mut self, ahora_ms: u64, freno: bool, precio: F) -> Vec<Mandato>
    where
        F: Fn(usize) -> Option<(Cotizacion, f64)>,
    {
        let mut salida = Vec::new();
        let ya_llevaba = VENTANA_MS.saturating_sub(self.ventana_ms);
        for (moneda, l) in self.lineas.iter_mut().enumerate() {
            let Some((libro, nota)) = precio(moneda) else {
                continue;
            };
            let regla = self.reglas[moneda];
            let real = libro;
            let libro = l.por_delante(regla, libro);
            let falta = l.falta(regla, libro);
            let hacia_la_meta = l.viva.filter(|v| v.ganando.is_none());
            if freno || (falta.is_none() && hacia_la_meta.is_none()) {
                l.empezo_ms = None;
            }
            let gana = match falta {
                None if !freno => l.ganancia(regla, libro, ahora_ms),
                _ => None,
            };
            if gana.is_some() {
                // Lo que falte no llega a una orden: con lo que hay basta, y si se vende no se vuelve a comprar
                l.meta = l.posicion;
            }
            let cupo = self.quedan.get(moneda).copied();
            let cierra = gana.is_some() || falta.is_some_and(|f| f.2);
            let queda = cupo.is_none_or(|q| if cierra { q.cerrar > 0 } else { q.abrir > 0 });
            let resta = l.meta - l.posicion;
            l.coge = (l.coge)
                .map(|g| Golpe {
                    desde: g.desde.or(Some(ahora_ms)),
                    // También mientras no llega al mínimo de la plaza: si llega porque ha subido, esa subida no se paga
                    tope: hasta_donde(g, resta, libro),
                    ..g
                })
                .filter(|g| (g.desde).is_some_and(|t| ahora_ms.saturating_sub(t) < COGE_MS));
            // Sin libro o con menos de una orden, todo espera. Y con la última del cupo también: si la gastara la que coge, lo que
            // no hubiera se quedaría sin orden hasta el ciclo siguiente
            let caben = cupo.is_none_or(|q| q.abrir > 1);
            let coge = (l.coge.zip(falta)).filter(|_| !freno && caben);
            let coge = coge.and_then(|(g, falta)| de_golpe(g, falta, regla, real));
            // una orden viva se deja acabar aunque su resto ya no llegue al mínimo
            let lado = hacia_la_meta.map(|v| v.lado).or(falta.map(|f| f.0));
            let quiere = match lado {
                Some(lado) if !freno => {
                    let empezo = *l.empezo_ms.get_or_insert(ahora_ms);
                    let lleva = match l.prisa && cierra {
                        true => VENTANA_MS,
                        false => ahora_ms.saturating_sub(empezo) + ya_llevaba,
                    };
                    let q = quiere(lado, lleva, ahora_ms, libro, nota);
                    if q == Quiere::Soltar {
                        l.empezo_ms = None;
                    }
                    q
                }
                _ => Quiere::Fuera,
            };
            let (orden, accion) = gana.map_or((falta, quiere), |(lado, q, p)| {
                (Some((lado, q, true)), Quiere::Precio(p))
            });
            if let Some(v) = l.viva.as_mut() {
                let callada = ahora_ms.saturating_sub(v.hablado_ms);
                let total = v.moviendo.map_or(v.cantidad, |m| m.0);
                let (cabe, en_su_sitio) = match v.ganando {
                    // La que espera la ganancia se queda mientras se quiera al mismo precio, aunque el libro se haya ido más allá
                    // o ahora no se vea
                    Some(p) => (
                        true,
                        falta.is_none() && l.aparte.is_some() && l.gana_en.is_none_or(|x| x == p),
                    ),
                    None => (
                        total - v.llenado <= signo(v.lado) * resta + regla.paso * 1e-3,
                        v.precio.is_none()
                            || quiere == v.precio.map_or(Quiere::Fuera, Quiere::Precio),
                    ),
                };
                // Quitarla porque ya no se quiere no gasta cupo. Cambiarla de sitio, sí
                let vivida = (cupo.is_none() && !self.mueve)
                    || ahora_ms.saturating_sub(v.enviada_ms) >= VIDA_MS;
                let sobra = matches!(quiere, Quiere::Fuera | Quiere::Soltar) && gana.is_none()
                    // La que esperaba su ganancia, si ya se quiere otra cosa
                    || v.ganando.is_some() && l.aparte.is_none();
                // Hay una orden por contrato: la que espera deja su sitio a la que coge, y luego vuelve
                let estorba = coge.is_some() && v.precio.is_some() && vivida;
                let queda = queda || cierra && quiere == Quiere::Cruzar;
                let puede_mover = (l.enviada_ms)
                    .is_none_or(|t| ahora_ms.saturating_sub(t) >= self.refresco_ms)
                    && (sobra || queda && vivida);
                let cambia = self.mueve
                    && puede_mover
                    && v.confirmada
                    && !v.quitando
                    && v.precio.is_some()
                    && v.moviendo.is_none()
                    && !estorba
                    && v.ganando.is_some() == gana.is_some();
                if let (true, Some((lado, resto, solo_reduce)), Quiere::Precio(precio)) =
                    (cambia, orden, accion)
                {
                    // Ambos sumandos son de la misma foto. Un llenado en viaje reduce el resto en Binance.
                    let cantidad = v.llenado + resto;
                    if lado == v.lado
                        && solo_reduce == v.solo_reduce
                        && (!en_su_sitio || (cantidad - v.cantidad).abs() > regla.paso * 1e-3)
                    {
                        v.moviendo = Some((cantidad, gana.and(l.gana_en), ahora_ms));
                        v.hablado_ms = ahora_ms;
                        l.enviada_ms = Some(ahora_ms);
                        salida.push(Mandato::Mover {
                            moneda,
                            id: v.id,
                            lado,
                            cantidad,
                            precio,
                            solo_reduce,
                        });
                        continue;
                    }
                }
                let espera_cambio =
                    v.moviendo.is_some() && !freno && cabe && matches!(accion, Quiere::Precio(_));
                if v.quitando || v.precio.is_none() || espera_cambio {
                    // contestará o hay que preguntar; si al preguntar sigue viva, se retira otra vez
                    if callada >= PREGUNTA_MS {
                        v.hablado_ms = ahora_ms;
                        salida.push(Mandato::Preguntar { moneda, id: v.id });
                        if v.quitando {
                            salida.push(Mandato::Quitar { moneda, id: v.id });
                        }
                    }
                } else if freno || !cabe || estorba || (!en_su_sitio && puede_mover) {
                    (v.quitando, v.hablado_ms) = (true, ahora_ms);
                    salida.push(Mandato::Quitar { moneda, id: v.id });
                } else {
                    if en_su_sitio || vivida {
                        l.enviada_ms.get_or_insert(ahora_ms); // se queda donde está: su calma empieza ahora
                    }
                    if callada >= REPASO_MS {
                        v.hablado_ms = ahora_ms;
                        salida.push(Mandato::Preguntar { moneda, id: v.id });
                    }
                }
                continue;
            }
            if let Some((lado, cantidad, precio)) = coge {
                let id = self.siguiente;
                self.siguiente += 1;
                salida.push(Mandato::Coger {
                    moneda,
                    id,
                    lado,
                    cantidad,
                    precio,
                });
                // Una vez, y lo que no coja se pone a esperar en cuanto conteste
                l.enviada_ms = None;
                l.viva = Some(Viva {
                    cogiendo: l.coge.take(),
                    ..Viva::nueva(id, lado, cantidad, ahora_ms)
                });
                continue;
            }
            let espera = l
                .enviada_ms
                .is_some_and(|t| ahora_ms.saturating_sub(t) < self.refresco_ms);
            let puede = !espera && (queda || cierra);
            let (Some((lado, cantidad, solo_reduce)), true) = (orden, puede) else {
                continue;
            };
            let id = self.siguiente;
            let precio = match accion {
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
                solo_reduce,
                precio,
                ganando: gana.and(l.gana_en),
                ..Viva::nueva(id, lado, cantidad, ahora_ms)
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

/// El último precio que merece la pena: lo que costaría esperando ahora y lo que promete de más, y nunca más de lo que ya se
/// había visto desde que se decidió. Así, si el mercado salta antes de que la orden salga, el salto no se paga.
fn hasta_donde(golpe: Golpe, resta: f64, suyo: Cotizacion) -> Option<f64> {
    let (s, espera) = match resta {
        r if r > 0.0 => (1.0, suyo.compra),
        r if r < 0.0 => (-1.0, suyo.venta),
        _ => return golpe.tope,
    };
    let ahora = Some(espera * (1.0 + s * golpe.mas)).filter(|x| *x > 0.0);
    match (golpe.tope, ahora) {
        (Some(antes), Some(ahora)) => Some(s * (s * antes).min(s * ahora)),
        (antes, ahora) => ahora.or(antes),
    }
}

/// De lo que `falta` por abrir, lo que cuesta hasta esos dólares al otro lado del libro: lado, cantidad y el último precio que
/// merece la pena. Así se lleva también lo que haya detrás del mejor, y nunca paga más de lo que promete de sobra. Sin saber el
/// escalón, sólo el mejor. `None` si no da para una orden o si el otro lado está demasiado lejos.
fn de_golpe(
    golpe: Golpe,
    (lado, cantidad, solo_reduce): (Lado, f64, bool),
    regla: Regla,
    libro: Cotizacion,
) -> Option<(Lado, f64, f64)> {
    let contra = match lado {
        Lado::Compra => libro.venta,
        Lado::Venta => libro.compra,
    };
    let s = signo(lado);
    let sobra = s * (golpe.tope? - contra);
    let detras = if regla.escalon > 0.0 {
        (sobra / regla.escalon + 1e-6).floor() * regla.escalon
    } else {
        0.0
    };
    let precio = contra + s * detras;
    // Al vender, el mejor paga más que el último: con el último se vendería más de lo pedido
    let cantidad = (golpe.dolares / precio.max(contra)).min(cantidad);
    let cantidad = (cantidad / regla.paso + 1e-6).floor() * regla.paso;
    let basta = cantidad > 0.0 && cantidad * precio.min(contra) >= regla.minimo_usdt;
    let vale = !solo_reduce && contra > 0.0 && precio > 0.0 && sobra >= -1e-9 * contra;
    (vale && basta).then_some((lado, cantidad, precio))
}

impl Viva {
    /// Recién mandada, sin saber nada de ella, y que no espera en el libro.
    fn nueva(id: u64, lado: Lado, cantidad: f64, ahora_ms: u64) -> Self {
        Self {
            id,
            lado,
            solo_reduce: false,
            confirmada: false,
            moviendo: None,
            cantidad,
            precio: None,
            llenado: 0.0,
            enviada_ms: ahora_ms,
            hablado_ms: ahora_ms,
            quitando: false,
            ganando: None,
            cogiendo: None,
        }
    }
}

impl Linea {
    /// El libro como si el mejor precio de cada lado fuera un escalón mejor, si entre los dos caben tres o más. Así la orden
    /// es la primera, y se llena también con lo que se negocia al precio de antes sin que el mercado se mueva. Si el mejor
    /// ya es el suyo, se queda en él: no se persigue a sí misma. Regla y examen: PREREGISTRO_UN_ESCALON_POR_DELANTE.md
    /// (26 dic 2026).
    fn por_delante(&self, regla: Regla, libro: Cotizacion) -> Cotizacion {
        let escalon = regla.escalon;
        // Sin libro no hay hueco que medir, y tampoco es mayor
        let cabe =
            escalon > 0.0 && libro.compra > 0.0 && libro.venta - libro.compra > 2.5 * escalon;
        if !cabe {
            return libro;
        }
        let suyo = self.viva.and_then(|v| v.precio);
        let mejor = |p: f64, uno: f64| match suyo {
            Some(x) if (x - p).abs() < 0.5 * escalon => x,
            _ => p + uno,
        };
        Cotizacion {
            compra: mejor(libro.compra, escalon),
            venta: mejor(libro.venta, -escalon),
            ..libro
        }
    }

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

    /// Lado, cantidad y precio para vender con ganancia todo lo que se lleva. `None` si no se pidió, si no hay nada o si hace
    /// falta el libro y no sirve. Nunca cruza: si el mercado ya ha pasado de ese precio, va al mejor de su lado.
    fn ganancia(
        &mut self,
        regla: Regla,
        libro: Cotizacion,
        ahora_ms: u64,
    ) -> Option<(Lado, f64, f64)> {
        let aparte = self.aparte?;
        let lado = if self.posicion > 0.0 {
            Lado::Venta
        } else {
            Lado::Compra
        };
        let cantidad = (self.posicion.abs() / regla.paso + 1e-6).floor() * regla.paso;
        if cantidad <= 0.0 {
            // El precio se fija cuando haya algo que vender: antes ni se sabe de qué lado será
            return None;
        }
        // Sin nota, la orden va pegada al mejor precio: aquí sólo se le pregunta cuál es, y si el libro sirve
        let Quiere::Precio(mejor) = quiere(lado, 0, ahora_ms, libro, f64::NAN) else {
            return None;
        };
        let querido = *self.gana_en.get_or_insert_with(|| {
            let precio = (libro.compra + libro.venta) * 0.5 * (1.0 - signo(lado) * aparte);
            let puesta = self.viva.and_then(|v| v.ganando);
            // La que ya está puesta casi ahí conserva su turno
            puesta
                .filter(|p| (precio / p - 1.0).abs() < CASI)
                .unwrap_or(precio)
        });
        let precio = match lado {
            Lado::Venta => querido.max(mejor),
            Lado::Compra => querido.min(mejor),
        };
        Some((lado, cantidad, precio))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn con_el_margen_justo_se_retira_lo_que_abre_y_lo_que_cierra_sigue() {
        let regla = Regla {
            paso: 0.01,
            minimo_usdt: 5.0,
            escalon: 0.0,
        };
        let mut mesa = Mesa::nueva(vec![regla], &[0.1], 1).unwrap();
        let libro = Cotizacion {
            compra: 100.0,
            venta: 100.01,
            hora_ms: 10_000,
        };
        mesa.quiero(0, 0.4);
        assert!(matches!(
            mesa.segundo(10_000, &[libro], &[f64::NAN], false)[0],
            Mandato::Poner { id: 1, .. }
        ));
        mesa.parte(0, 1, 0.1, true);
        mesa.solo_reducir();
        assert!(matches!(
            mesa.segundo(10_001, &[libro], &[f64::NAN], false)
                .as_slice(),
            [Mandato::Quitar { id: 1, .. }]
        ));
        mesa.parte(0, 1, 0.1, false);
        mesa.quiero(0, 0.0);
        assert!(matches!(
            mesa.segundo(10_002, &[libro], &[f64::NAN], false)[0],
            Mandato::Poner {
                solo_reduce: true,
                ..
            }
        ));
    }

    #[test]
    fn sin_cupo_la_orden_se_queda_donde_esta_y_no_se_pone_otra() {
        let regla = Regla {
            paso: 0.01,
            minimo_usdt: 5.0,
            escalon: 0.0,
        };
        let mesa = |hay: f64| {
            let m = Mesa::nueva(vec![regla], &[hay], 1).unwrap();
            m.con_calma(60_000, 3_300_000)
        };
        // Quiere `meta`, con ese cupo, el libro ahí y esos segundos
        let ve = |m: &mut Mesa, meta, abrir, cerrar, compra: f64, ms: u64| {
            m.quiero(0, meta);
            m.quedan(vec![Quedan { abrir, cerrar }]);
            let libro = Cotizacion {
                compra,
                venta: compra + 0.01,
                hora_ms: ms,
            };
            m.segundo(ms, &[libro], &[f64::NAN], false)
        };
        let mut m = mesa(0.0);
        assert_eq!(ve(&mut m, 0.4, 0, 9, 100.0, 60_000), []);
        assert!(matches!(
            ve(&mut m, 0.4, 1, 0, 100.0, 60_000)[..],
            [Mandato::Poner { id: 1, .. }]
        ));
        m.parte(0, 1, 0.0, true);
        // El precio se ha ido. Antes de cinco segundos no se cambia, y sin cupo tampoco después
        assert_eq!(ve(&mut m, 0.4, 9, 9, 101.0, 64_000), []);
        assert_eq!(ve(&mut m, 0.4, 0, 9, 101.0, 65_250), []);
        assert_eq!(
            ve(&mut m, 0.4, 1, 0, 101.0, 65_250),
            [Mandato::Quitar { moneda: 0, id: 1 }]
        );
        // Lo que ya no se quiere se quita siempre
        let mut m = mesa(0.0);
        ve(&mut m, 0.4, 1, 0, 100.0, 60_000);
        m.parte(0, 1, 0.0, true);
        assert_eq!(
            ve(&mut m, 0.0, 0, 0, 100.0, 61_000),
            [Mandato::Quitar { moneda: 0, id: 1 }]
        );
        // Cerrar tiene su propio cupo, y sin él se pone igual: Binance lo deja siempre
        let sale = |v: &[Mandato]| {
            matches!(
                v,
                [Mandato::Poner {
                    solo_reduce: true,
                    ..
                }]
            )
        };
        let mut m = mesa(0.4);
        assert!(sale(&ve(&mut m, 0.0, 0, 0, 100.0, 60_000)));
        m.parte(0, 1, 0.0, true);
        // Lo que no hace es perseguir al precio, y con cupo sí
        assert_eq!(ve(&mut m, 0.0, 9, 0, 99.0, 66_000), []);
        let quita = [Mandato::Quitar { moneda: 0, id: 1 }];
        assert_eq!(ve(&mut m, 0.0, 0, 1, 99.0, 66_000), quita);
        // La que caduca al ponerse se vuelve a poner
        m.parte(0, 1, 0.0, false);
        assert!(sale(&ve(&mut m, 0.0, 0, 0, 99.0, 67_000)));
        // Y al acabar su tiempo cruza, con cupo o sin él; la que abre, no
        for (hay, meta) in [(0.4, 0.0), (0.0, 0.4)] {
            let mut m = mesa(hay);
            ve(&mut m, meta, 1, 1, 100.0, 60_000);
            m.parte(0, 1, 0.0, true);
            m.quedan(vec![Quedan {
                abrir: 0,
                cerrar: 0,
            }]);
            let libro = |ms| Cotizacion {
                compra: 100.0,
                venta: 100.01,
                hora_ms: ms,
            };
            let mut tarde = |ms| m.segundo(ms, &[libro(ms)], &[f64::NAN], false);
            let fin = 60_000 + 3_300_000;
            let cierra = hay > 0.0;
            assert_eq!(tarde(fin).contains(&quita[0]), cierra);
            m.parte(0, 1, 0.0, !cierra);
            let v = m.segundo(fin + 1_000, &[libro(fin + 1_000)], &[f64::NAN], false);
            assert_eq!(matches!(v[..], [Mandato::Cruzar { .. }]), cierra, "{v:?}");
        }
        // Vender con ganancia también es cerrar: no gasta lo de abrir ni lo necesita
        let mut m = mesa(0.4);
        m.gana(0, 0.01);
        m.quedan(vec![Quedan {
            abrir: 0,
            cerrar: 1,
        }]);
        let libro = Cotizacion {
            compra: 100.0,
            venta: 100.01,
            hora_ms: 60_000,
        };
        assert!(sale(&m.segundo(60_000, &[libro], &[f64::NAN], false)));
    }

    /// Una que se queda por joven se mueve en cuanto cumple, sin esperar al minuto siguiente.
    #[test]
    fn la_que_era_muy_joven_se_mueve_en_cuanto_puede() {
        let regla = Regla {
            paso: 0.01,
            minimo_usdt: 5.0,
            escalon: 0.0,
        };
        let mut m = Mesa::nueva(vec![regla], &[0.0], 1).unwrap();
        m = m.con_calma(60_000, 3_300_000);
        m.quedan(vec![Quedan {
            abrir: 99,
            cerrar: 99,
        }]);
        let mut mueve = Vec::new();
        for s in 0..12 {
            let ms = 60_000 + s * 1_000;
            if s % 5 == 0 {
                m.quiero(0, 0.4);
            }
            let libro = Cotizacion {
                compra: 100.0 + s as f64,
                venta: 100.01 + s as f64,
                hora_ms: ms,
            };
            for x in m.segundo(ms, &[libro], &[f64::NAN], false) {
                match x {
                    Mandato::Poner { id, .. } => m.parte(0, id, 0.0, true),
                    Mandato::Quitar { id, .. } => {
                        mueve.push(s);
                        m.parte(0, id, 0.0, false)
                    }
                    _ => panic!("{x:?}"),
                }
            }
        }
        assert_eq!(mueve, [6]);
    }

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
        /// Las que en esta ronda esperan además a vender con ganancia lo que llevan, y cuántas veces se ha puesto una así.
        ganan: Vec<bool>,
        ganancias: usize,
        /// Las que cogieron algo sin esperar.
        cogidas: usize,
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
            // La que coge lo que hay es como la que espera, pero se lleva un trozo al llegar y no se queda
            let coge = matches!(m, Mandato::Coger { .. });
            let m = match m {
                Mandato::Coger {
                    moneda,
                    id,
                    lado,
                    cantidad,
                    precio,
                } => Mandato::Poner {
                    moneda,
                    id,
                    lado,
                    cantidad,
                    precio,
                    solo_reduce: false,
                },
                m => m,
            };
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
                    let gana = self.ganan[moneda] && solo_reduce && cantidad > resta + 1e-6;
                    self.ganancias += usize::from(gana);
                    // La que espera la ganancia vende lo que hay, y nunca más
                    let cabe = if gana {
                        self.posicion[moneda].abs()
                    } else {
                        resta
                    };
                    assert!(cantidad <= cabe + 1e-6, "se pasa: {m:?}, cabía {cabe}");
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
                    let llenado = match coge && cruza {
                        true => (cantidad * az.uno() * 1000.0).ceil() / 1000.0,
                        false if mercado => cantidad,
                        false => 0.0,
                    };
                    self.cogidas += usize::from(coge && llenado > 0.0);
                    self.posicion[moneda] += signo(lado) * llenado;
                    let viva = !mercado && !coge && !cruza && !az.si(fallos / 4.0);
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
                Mandato::Mover { .. } => panic!("sin habilitarlo no se mueve ninguna orden"),
                Mandato::Coger { .. } => unreachable!(),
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
        escalon: 0.0,
    };

    /// Tres horas de mercado con cambios de meta y frenos. Devuelve la bolsa y las metas finales.
    fn corrida(semilla: u64, fallos: f64) -> (Bolsa, Vec<f64>, Mesa) {
        let mut az = Azar(semilla);
        let mut bolsa = Bolsa {
            posicion: vec![0.0; N],
            ganan: vec![false; N],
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
                        // En la última ronda ninguna espera ganar: así se sabe cómo tiene que acabar
                        bolsa.ganan[i] = s < 9_600 && az.si(0.5);
                        *m = if bolsa.ganan[i] {
                            mesa.posicion(i)
                        } else if az.si(0.2) {
                            0.0
                        } else {
                            ((az.uno() - 0.5) * 4.0 * 1000.0).round() / 1000.0
                        };
                        mesa.quiero(i, *m);
                        if bolsa.ganan[i] {
                            mesa.gana(i, az.uno() * 2e-3);
                        } else if az.si(0.5) {
                            mesa.coge(i, az.uno() * 150.0, 0.05);
                        }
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
        let mut cogidas = 0;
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
                assert!(bolsa.ganancias > 0, "ninguna esperó a ganar");
                cogidas += bolsa.cogidas;
            }
        }
        assert!(cogidas > 500, "casi ninguna cogió lo que había: {cogidas}");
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
    fn solo_se_mueve_una_espera_confirmada_del_mismo_lado_y_sentido() {
        let mut m = una(0.0);
        m.quiero(0, 1.0);
        m.segundo(0, &libro(0), &[1.0], false);
        let mut otro = libro(6_000);
        otro[0].compra = 100.0;
        let intenta = |m: &mut Mesa| m.segundo(6_000, &otro, &[1.0], false);
        let quita = [Mandato::Quitar { moneda: 0, id: 7 }];
        let mut sin = m.clone();
        sin.parte(0, 7, 0.0, true);
        assert_eq!(intenta(&mut sin), quita);
        m.habilitar_movimientos();
        assert!(!intenta(&mut m.clone())
            .iter()
            .any(|p| matches!(p, Mandato::Mover { .. })));
        m.parte(0, 7, 0.25, true);
        let mut vuelta = m.clone();
        vuelta.quiero(0, -1.0);
        assert_eq!(intenta(&mut vuelta), quita);
        let mut sin_cupo = m.clone();
        sin_cupo.quedan(vec![Quedan {
            abrir: 0,
            cerrar: 1,
        }]);
        assert!(intenta(&mut sin_cupo).is_empty());
        let mut vence = m.clone();
        assert_eq!(
            vence.segundo(VENTANA_MS, &libro(VENTANA_MS), &[1.0], false),
            quita
        );
        assert!(matches!(
            intenta(&mut m)[..],
            [Mandato::Mover {
                id: 7,
                lado: Lado::Compra,
                precio: 100.0,
                cantidad: 1.0,
                solo_reduce: false,
                ..
            }]
        ));
        assert!(m.segundo(6_001, &otro, &[1.0], false).is_empty());
        assert_eq!(m.segundo(6_002, &otro, &[1.0], true), quita);
    }

    #[test]
    fn un_cierre_se_mueve_solo_hasta_cero_aunque_se_quiera_abrir_al_otro_lado() {
        let mut m = una(-1.0);
        m.habilitar_movimientos();
        m.quiero(0, 1.0);
        m.segundo(0, &libro(0), &[1.0], false);
        m.parte(0, 7, 0.25, true);
        let mut otro = libro(6_000);
        otro[0].compra = 100.0;
        assert!(matches!(
            m.segundo(6_000, &otro, &[1.0], false)[..],
            [Mandato::Mover {
                id: 7,
                lado: Lado::Compra,
                cantidad: 1.0,
                solo_reduce: true,
                ..
            }]
        ));
        m.parte(0, 7, 1.0, false);
        assert!(matches!(
            m.segundo(12_000, &libro(12_000), &[1.0], false)[..],
            [Mandato::Poner {
                id: 8,
                lado: Lado::Compra,
                solo_reduce: false,
                ..
            }]
        ));
    }

    #[test]
    fn con_cupo_el_cambio_tambien_tiene_vida_minima() {
        let mut m = una(0.0);
        m.habilitar_movimientos();
        m.quedan(vec![Quedan {
            abrir: 3,
            cerrar: 3,
        }]);
        m.quiero(0, 1.0);
        m.segundo(0, &libro(0), &[1.0], false);
        m.parte(0, 7, 0.0, true);
        let mut otro = libro(6_000);
        otro[0].compra = 100.0;
        assert!(matches!(
            m.segundo(6_000, &otro, &[1.0], false)[..],
            [Mandato::Mover { .. }]
        ));
        m.resultado_movimiento(0, 7, Some((100.0, 1.0)));
        m.quiero(0, 1.0);
        assert!(m.segundo(11_000, &libro(11_000), &[1.0], false).is_empty());
        assert!(matches!(
            m.segundo(12_000, &libro(12_000), &[1.0], false)[..],
            [Mandato::Mover { id: 7, .. }]
        ));
    }

    #[test]
    fn cambia_solo_la_cantidad_y_un_cambio_sin_respuesta_se_consulta() {
        let mut m = una(0.0);
        m.habilitar_movimientos();
        m.quiero(0, 1.0);
        m.segundo(0, &libro(0), &[1.0], false);
        m.parte(0, 7, 0.25, true);
        m.quiero(0, 0.75);
        assert!(matches!(
            m.segundo(6_000, &libro(6_000), &[1.0], false)[..],
            [Mandato::Mover {
                id: 7,
                precio: 99.0,
                cantidad: 0.75,
                ..
            }]
        ));
        assert!(m.segundo(7_000, &libro(7_000), &[1.0], false).is_empty());
        assert_eq!(
            m.segundo(11_000, &libro(11_000), &[1.0], false),
            [Mandato::Preguntar { moneda: 0, id: 7 }]
        );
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

    /// El caso que debe fallar: todo cae, lo que se lleva de más espera en el libro a que se lo compren, y no se lo compran.
    #[test]
    fn con_prisa_lo_que_sobra_sale_cruzando_y_lo_que_entra_espera() {
        let sale = |v: &[Mandato], cual: u64, cuanto: f64| {
            assert!(
                matches!(v, [Mandato::Cruzar { id, lado: Lado::Venta, cantidad, solo_reduce: true, .. }]
                    if *id == cual && (cantidad - cuanto).abs() < 1e-9),
                "{v:?}"
            );
        };
        let mut m = una(2.0);
        m.quiero(0, 1.5);
        assert_eq!(m.ya(0), 1.5);
        sale(&m.segundo(0, &libro(0), &[f64::NAN], false), 7, 0.5);
        m.parte(0, 7, 0.5, false);
        assert!(m.segundo(5000, &libro(5000), &[f64::NAN], false).is_empty());
        // La que ya esperaba se retira, y lo que falta cruza
        m.quiero(0, 1.0);
        let v = m.segundo(10_000, &libro(10_000), &[f64::NAN], false);
        assert!(matches!(v[..], [Mandato::Poner { id: 8, .. }]), "{v:?}");
        m.parte(0, 8, 0.1, true);
        m.quiero(0, 0.8);
        m.ya(0);
        let v = m.segundo(25_000, &libro(25_000), &[f64::NAN], false);
        assert_eq!(v, [Mandato::Quitar { moneda: 0, id: 8 }]);
        m.parte(0, 8, 0.1, false);
        sale(
            &m.segundo(26_000, &libro(26_000), &[f64::NAN], false),
            9,
            0.6,
        );
        m.parte(0, 9, 0.6, false);
        // Lo siguiente que se quiera, con calma otra vez. Y entrar nunca tiene prisa
        for (t, meta, prisa) in [(40_000, 0.3, false), (60_000, 2.0, true)] {
            m.quiero(0, meta);
            if prisa {
                m.ya(0);
            }
            let v = m.segundo(t, &libro(t), &[f64::NAN], false);
            let [Mandato::Poner { id, .. }] = v[..] else {
                panic!("{meta}: {v:?}")
            };
            m.parte(0, id, 0.0, false);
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

    /// Con un medio de 100: comprado, espera arriba; vendido, abajo. El caso que debe fallar: al venderse, volver a comprar.
    #[test]
    fn lo_que_se_lleva_espera_a_venderse_con_ganancia() {
        for lado in [1.0, -1.0] {
            let mut m = una(2.0 * lado);
            m.quiero(0, 2.0 * lado);
            assert!(m.segundo(0, &libro(0), &[f64::NAN], false).is_empty());
            m.gana(0, 0.03);
            let v = m.segundo(1000, &libro(1000), &[f64::NAN], false);
            let [Mandato::Poner {
                id: 7,
                lado: l,
                cantidad,
                precio,
                solo_reduce: true,
                ..
            }] = v[..]
            else {
                panic!("{v:?}")
            };
            assert_eq!((signo(l), cantidad), (-lado, 2.0));
            assert!((precio - (100.0 + 3.0 * lado)).abs() < 1e-9, "{precio}");
            // Se queda donde está aunque el libro se mueva, se vaya más allá o no se vea
            for (s, corre) in [(2, 0.0), (3, 1.5), (4, 9.0), (5, f64::NAN), (6, -9.0)] {
                let mut l = libro(s * 1000);
                (l[0].compra, l[0].venta) = (l[0].compra + corre, l[0].venta + corre);
                assert!(m.segundo(s * 1000, &l, &[f64::NAN], false).is_empty());
            }
            // Se vende la mitad y sigue esperando con el resto. Se vende todo y no se vuelve a comprar
            m.parte(0, 7, 0.5, true);
            assert!(m.segundo(7000, &libro(7000), &[f64::NAN], false).is_empty());
            m.parte(0, 7, 2.0, false);
            assert_eq!(m.posicion(0), 0.0);
            for s in 8..100 {
                let v = m.segundo(s * 1000, &libro(s * 1000), &[f64::NAN], false);
                assert!(v.is_empty(), "{v:?}");
            }
        }
    }

    #[test]
    fn la_ganancia_se_mueve_con_la_decision_y_no_estorba_a_la_salida() {
        let mut m = una(2.0);
        m.quiero(0, 2.0);
        m.gana(0, 0.03);
        m.segundo(0, &libro(0), &[f64::NAN], false);
        // Otra decisión, casi el mismo precio: conserva su turno. Bastante más lejos: se mueve
        for (s, aparte, quita) in [(20, 0.0301, false), (40, 0.035, true)] {
            m.quiero(0, 2.0);
            m.gana(0, aparte);
            let v = m.segundo(s * 1000, &libro(s * 1000), &[f64::NAN], false);
            assert_eq!(!v.is_empty(), quita, "{aparte}: {v:?}");
        }
        m.parte(0, 7, 0.0, false);
        let v = m.segundo(121_000, &libro(121_000), &[f64::NAN], false);
        let [Mandato::Poner { precio, .. }] = v[..] else {
            panic!("{v:?}")
        };
        assert!((precio - 103.5).abs() < 1e-9);
        // Ahora se quiere salir: se retira, y en cuanto se sabe se vende al mejor precio
        m.quiero(0, 0.0);
        let v = m.segundo(180_000, &libro(180_000), &[f64::NAN], false);
        assert_eq!(v, [Mandato::Quitar { moneda: 0, id: 8 }]);
        m.parte(0, 8, 0.0, false);
        let v = m.segundo(181_000, &libro(181_000), &[f64::NAN], false);
        assert!(
            matches!(v[..], [Mandato::Poner { id: 9, precio, solo_reduce: true, .. }] if precio == 101.0),
            "{v:?}"
        );
        // Si se llenó justo al retirarla, no queda nada por hacer
        let mut m = una(2.0);
        m.quiero(0, 2.0);
        m.gana(0, 0.03);
        m.segundo(0, &libro(0), &[f64::NAN], false);
        m.quiero(0, 0.0);
        m.segundo(1000, &libro(1000), &[f64::NAN], false);
        m.parte(0, 7, 2.0, false);
        let v = m.segundo(2000, &libro(2000), &[f64::NAN], false);
        assert!(m.posicion(0) == 0.0 && v.is_empty(), "{v:?}");
    }

    /// El caso que debe fallar: sin cupo, querer salir y quedarse con la orden que esperaba ganar. Lo vio el revisor de GitHub.
    #[test]
    fn sin_cupo_la_que_esperaba_ganar_tambien_se_quita_para_salir() {
        for mueve in [false, true] {
            let mut m = una(2.0);
            if mueve {
                m.habilitar_movimientos();
            }
            m.quiero(0, 2.0);
            m.gana(0, 0.03);
            assert_eq!(m.segundo(0, &libro(0), &[f64::NAN], false).len(), 1);
            m.parte(0, 7, 0.0, true);
            m.quedan(vec![Quedan {
                abrir: 0,
                cerrar: 0,
            }]);
            m.quiero(0, 0.0);
            let v = m.segundo(60_000, &libro(60_000), &[f64::NAN], false);
            assert_eq!(v, [Mandato::Quitar { moneda: 0, id: 7 }]);
            m.parte(0, 7, 0.0, false);
            let v = m.segundo(121_000, &libro(121_000), &[f64::NAN], false);
            assert!(
                matches!(v[..], [Mandato::Poner { precio, solo_reduce: true, .. }] if precio == 101.0),
                "{v:?}"
            );
        }
    }

    /// La cuenta cuenta las cosas antes que la orden. El caso que debe fallar: comprar otra vez lo que ella ya da por vendido,
    /// o vender lo que acaba de comprar.
    #[test]
    fn lo_que_se_queda_como_esta_no_se_recompra_ni_se_devuelve() {
        // Se vendió la mitad y la cuenta ya lo sabe; la mesa, no. Después se vende el resto
        let mut m = una(1.0);
        m.quiero(0, 1.0);
        m.gana(0, 0.03);
        assert_eq!(m.segundo(0, &libro(0), &[f64::NAN], false).len(), 1);
        m.quiero(0, 0.5);
        m.gana(0, 0.03);
        let v = m.segundo(30_000, &libro(30_000), &[f64::NAN], false);
        assert_eq!(v, [Mandato::Preguntar { moneda: 0, id: 7 }]);
        m.parte(0, 7, 1.0, false);
        for s in 31..200 {
            let v = m.segundo(s * 1000, &libro(s * 1000), &[f64::NAN], false);
            assert!(v.is_empty() && m.posicion(0) == 0.0, "{v:?}");
        }
        // Entró a medias y la cuenta ya lo sabe: se retira lo que falta, y lo que entró espera a ganar
        let mut m = una(0.0);
        m.quiero(0, 1.0);
        assert_eq!(m.segundo(0, &libro(0), &[f64::NAN], false).len(), 1);
        m.quiero(0, 0.4);
        m.gana(0, 0.03);
        let v = m.segundo(60_000, &libro(60_000), &[f64::NAN], false);
        assert_eq!(v, [Mandato::Quitar { moneda: 0, id: 7 }]);
        m.parte(0, 7, 0.4, false);
        let v = m.segundo(121_000, &libro(121_000), &[f64::NAN], false);
        assert!(
            matches!(v[..], [Mandato::Poner { lado: Lado::Venta, cantidad, precio, .. }]
                if (cantidad - 0.4).abs() < 1e-9 && (precio - 103.0).abs() < 1e-9),
            "{v:?}"
        );
    }

    /// El libro va de 99 a 101, el escalón es de medio dólar y la nuestra esperaría en 99,5: no esperar cuesta uno y medio. El caso
    /// que debe fallar: pagar más de lo que la entrada promete de sobra porque el libro se ha abierto, o quedarse en la primera
    /// línea si lo de detrás todavía merece la pena.
    #[test]
    fn la_que_coge_sube_hasta_donde_merece_la_pena_y_no_mas() {
        let regla = Regla {
            escalon: 0.5,
            ..REGLA
        };
        for (lado, espera, contra) in [(Lado::Compra, 99.5, 101.0), (Lado::Venta, 100.5, 99.0)] {
            for (mas, detras) in [(1.4, None), (1.5, Some(0.0)), (2.7, Some(1.0))] {
                let mut m = Mesa::nueva(vec![regla], &[0.0], 7).unwrap();
                m.quiero(0, 5.0 * signo(lado));
                m.coge(0, 250.0, mas / espera);
                let v = m.segundo(0, &libro(0), &[f64::NAN], false);
                let bien = match (detras, &v[..]) {
                    (
                        Some(x),
                        [Mandato::Coger {
                            precio, cantidad, ..
                        }],
                    ) => {
                        let dolares = cantidad * precio.max(contra);
                        (precio - contra - x * signo(lado)).abs() < 1e-9
                            && (249.0..=250.0).contains(&dolares)
                    }
                    (None, [Mandato::Poner { precio, .. }]) => *precio == espera,
                    _ => false,
                };
                assert!(bien, "{mas} {v:?}");
            }
        }
        // El mínimo de la plaza se mide con el precio de la orden: 0,051 a 99 llega, y a 98 no
        let mut m = Mesa::nueva(vec![regla], &[0.0], 7).unwrap();
        m.quiero(0, -5.0);
        m.coge(0, 5.06, 2.7 / 100.5);
        let v = m.segundo(0, &libro(0), &[f64::NAN], false);
        assert!(matches!(v[..], [Mandato::Poner { .. }]), "{v:?}");
    }

    #[test]
    fn el_salto_con_meta_nueva_o_llenado_anterior() {
        for parcial in [false, true] {
            let mut m = una(0.0);
            if parcial {
                m.quiero(0, 1.0);
                let orden = m.segundo(0, &libro(0), &[1.0], false);
                assert!(matches!(orden[..], [Mandato::Poner { id: 7, .. }]));
            }
            m.quiero(0, 0.05);
            m.coge(0, 250.0, 2.7 / 99.0);
            let _ = m.segundo(1000, &libro(1000), &[f64::NAN], false);
            if parcial {
                // La compra vieja se llena en parte al retirarla. Quedan 0,049.
                m.parte(0, 7, 0.001, false);
                assert_eq!(m.posicion(0), 0.001);
            } else {
                m.quiero(0, 0.06);
            }
            let mut l = libro(2000);
            l[0].compra = 103.0;
            l[0].venta = 105.0;
            let v = m.segundo(2000, &l, &[f64::NAN], false);
            assert!(!v.iter().any(|x| matches!(x, Mandato::Coger { .. })));
        }
    }

    /// Se decide con el libro en 99 y 101 y la orden no llega a salir. Medio dólar después todavía compensa, y el último precio es
    /// el de antes. Los casos que deben fallar: que el mercado salte dos dólares y se pague el salto además de lo que prometía, y
    /// que baje uno, vuelva, y se pague otra vez lo de antes.
    #[test]
    fn lo_que_salta_antes_de_salir_no_se_paga() {
        let regla = Regla {
            escalon: 0.5,
            ..REGLA
        };
        // Lo que se mueve el libro cada segundo, y lo que se paga por encima del medio de antes
        let salta = [(0.0, Some(2.0)), (0.5, Some(2.0)), (2.0, None)];
        let vuelve = [(0.0, Some(2.0)), (-1.0, Some(1.0)), (0.0, Some(1.0))];
        for (lado, espera) in [(Lado::Compra, 99.5), (Lado::Venta, 100.5)] {
            for pasos in [salta, vuelve] {
                let mut m = Mesa::nueva(vec![regla], &[0.0], 7).unwrap();
                m.quiero(0, 5.0 * signo(lado));
                m.coge(0, 250.0, 2.7 / espera);
                for (k, (x, paga)) in pasos.into_iter().enumerate() {
                    let mut l = libro(1000 * k as u64);
                    l[0].compra += x * signo(lado);
                    l[0].venta += x * signo(lado);
                    let v = m.segundo(1000 * k as u64, &l, &[f64::NAN], false);
                    let hasta = match v[..] {
                        [Mandato::Coger { id, precio, .. }] => {
                            m.no_salio(0, id);
                            Some((precio - 100.0) * signo(lado))
                        }
                        _ => None,
                    };
                    assert_eq!(hasta, paga, "{x} {v:?}");
                }
            }
        }
        // A 99,5 lo que falta no llega al mínimo de 5 dólares, y a 101,5 sí: lo que ha subido entre medias tampoco se paga
        let mut m = Mesa::nueva(vec![regla], &[0.0], 7).unwrap();
        m.quiero(0, 0.05);
        m.coge(0, 250.0, 2.7 / 99.5);
        for (k, x) in [0.0, 2.0].into_iter().enumerate() {
            let mut l = libro(1000 * k as u64);
            l[0].compra += x;
            l[0].venta += x;
            let v = m.segundo(1000 * k as u64, &l, &[f64::NAN], false);
            assert!(!matches!(v[..], [Mandato::Coger { .. }]), "{x} {v:?}");
        }
    }

    /// El libro va de 99 a 101. El caso que debe fallar: que lo que más promete espere en el libro como los demás, que coja más de
    /// lo pedido o dos veces en la misma decisión, que lo que no había se quede sin orden, que así se venda lo que se lleva, o que
    /// si no cabe se quede esperando.
    #[test]
    fn lo_que_promete_coge_primero_lo_que_hay_y_lo_demas_espera() {
        for (meta, lado, contra, suyo) in [
            (5.0, Lado::Compra, 101.0, 99.0),
            (-5.0, Lado::Venta, 99.0, 101.0),
        ] {
            for mueve in [false, true] {
                let mut m = una(0.0);
                if mueve {
                    m.habilitar_movimientos();
                }
                let pasa = |m: &mut Mesa, s: u64| {
                    m.segundo(s * 1000, &libro(s * 1000), &[f64::NAN], false)
                };
                let decide = |m: &mut Mesa| {
                    m.quiero(0, meta);
                    m.coge(0, 2.0 * contra, 0.03);
                };
                let coge = |id| Mandato::Coger {
                    moneda: 0,
                    id,
                    lado,
                    cantidad: 2.0,
                    precio: contra,
                };
                let espera = |v: &[Mandato], numero, resto: f64| {
                    assert!(
                        matches!(v, [Mandato::Poner { id, lado: l, cantidad, precio, solo_reduce: false, .. }]
                            if *id == numero && *l == lado && *precio == suyo && (cantidad - resto).abs() < 1e-9),
                        "{v:?}"
                    );
                };
                // Los dólares dan para dos, y sólo había uno y medio. Lo demás espera desde el segundo siguiente
                decide(&mut m);
                assert_eq!(pasa(&mut m, 0), [coge(7)]);
                assert!(pasa(&mut m, 1).is_empty());
                m.parte(0, 7, 1.5, false);
                espera(&pasa(&mut m, 2), 8, 3.5);
                m.parte(0, 8, 0.0, true);
                (3..29).for_each(|s| assert!(pasa(&mut m, s).is_empty(), "{s}"));
                // En la decisión siguiente, la que espera deja el sitio a la que coge, y vuelve aunque no haya cogido nada
                decide(&mut m);
                assert_eq!(pasa(&mut m, 60), [Mandato::Quitar { moneda: 0, id: 8 }]);
                m.parte(0, 8, 0.0, false);
                assert_eq!(pasa(&mut m, 61), [coge(9)]);
                m.parte(0, 9, 0.0, false);
                espera(&pasa(&mut m, 62), 10, 3.5);
                m.parte(0, 10, 0.0, true);
                // Si ya no promete, sólo espera
                m.quiero(0, meta);
                assert!(pasa(&mut m, 120)
                    .iter()
                    .all(|v| matches!(v, Mandato::Preguntar { .. })));
            }
        }
        // Si no hubo sitio para mandarla se vuelve a pedir igual, salvo que ya sea tarde o se quiera otra cosa
        for (tarda, otra, vuelve) in [
            (250, false, true),
            (9_999, false, true),
            (10_000, false, false),
            (250, true, false),
        ] {
            let mut m = una(0.0);
            m.quiero(0, 5.0);
            m.coge(0, 204.0, 0.03);
            let pasa = |m: &mut Mesa, ms| m.segundo(ms, &libro(ms), &[f64::NAN], false);
            assert!(matches!(pasa(&mut m, 0)[..], [Mandato::Coger { .. }]));
            if otra {
                m.quiero(0, 5.0);
            }
            m.no_salio(0, 7);
            let v = pasa(&mut m, tarda);
            assert_eq!(
                matches!(v[..], [Mandato::Coger { id: 8, .. }]),
                vuelve,
                "{v:?}"
            );
            assert!(
                vuelve || matches!(v[..], [Mandato::Poner { id: 8, .. }]),
                "{v:?}"
            );
        }
        // Lo que se lleva y sobra no se coge: se vende esperando. Sin cupo, con el freno, sin libro o con menos de una orden, tampoco
        let quieta = |lleva, meta, dolares, cupo: Option<u32>, freno, roto| {
            let mut m = una(lleva);
            m.quedan(
                cupo.map(|n| Quedan {
                    abrir: n,
                    cerrar: n,
                })
                .into_iter()
                .collect(),
            );
            m.quiero(0, meta);
            m.coge(0, dolares, 0.03);
            let mut l = libro(0);
            if roto {
                (l[0].compra, l[0].venta) = (f64::NAN, f64::NAN);
            }
            let v = m.segundo(0, &l, &[f64::NAN], freno);
            !v.iter().any(|v| matches!(v, Mandato::Coger { .. }))
        };
        assert!(!quieta(0.0, 5.0, 204.0, None, false, false));
        assert!(!quieta(1.0, 5.0, 204.0, Some(2), false, false));
        assert!(quieta(5.0, 1.0, 204.0, None, false, false));
        assert!(quieta(0.0, 5.0, 204.0, Some(1), false, false));
        assert!(quieta(0.0, 5.0, 204.0, None, true, false));
        assert!(quieta(0.0, 5.0, 204.0, None, false, true));
        assert!(quieta(0.0, 5.0, 0.0, None, false, false));
        assert!(quieta(0.0, 5.0, 0.5, None, false, false));
        assert!(quieta(0.0, 5.0, f64::NAN, None, false, false));
        // Con la última del cupo, la que espera ni se quita
        let mut m = una(0.0);
        let mut pasa = |s: u64, coge| {
            m.quiero(0, 5.0);
            m.coge(0, coge, 0.03);
            m.quedan(vec![Quedan {
                abrir: 1,
                cerrar: 1,
            }]);
            m.segundo(s * 1000, &libro(s * 1000), &[f64::NAN], false)
        };
        assert!(matches!(pasa(0, 0.0)[..], [Mandato::Poner { id: 7, .. }]));
        assert!(pasa(20, 204.0).is_empty());
    }

    /// El libro de estas pruebas va de 99 a 101. El caso que debe fallar: perseguirse a sí misma escalón a escalón.
    #[test]
    fn con_sitio_se_pone_un_escalon_por_delante_y_alli_se_queda() {
        let con = |escalon| {
            let regla = Regla { escalon, ..REGLA };
            Mesa::nueva(vec![regla], &[0.0], 7).unwrap()
        };
        let precio = |m: &mut Mesa, s: u64, compra: f64, venta: f64| {
            let hora_ms = s * 1000;
            let libro = Cotizacion {
                compra,
                venta,
                hora_ms,
            };
            let v = m.segundo(hora_ms, &[libro], &[f64::NAN], false);
            match v[..] {
                [] | [Mandato::Preguntar { .. }] => None,
                [Mandato::Poner { precio, .. }] => Some(precio),
                [Mandato::Quitar { .. }] => Some(0.0),
                _ => panic!("{v:?}"),
            }
        };
        // Con dos escalones de hueco, o sin pedirlo, con el mejor. Con cuatro, uno por delante
        for (escalon, lado, es) in [
            (0.0, 1.0, 99.0),
            (1.0, 1.0, 99.0),
            (0.5, 1.0, 99.5),
            (0.5, -1.0, 100.5),
        ] {
            let mut m = con(escalon);
            m.quiero(0, lado);
            assert_eq!(precio(&mut m, 0, 99.0, 101.0), Some(es), "{escalon} {lado}");
        }
        let mut m = con(0.5);
        m.quiero(0, 1.0);
        assert_eq!(precio(&mut m, 0, 99.0, 101.0), Some(99.5));
        // En el libro grabado no sale la suya, y en el de verdad sí, aunque con la última cifra cambiada
        assert_eq!(precio(&mut m, 60, 99.0, 101.0), None);
        for s in [120, 180, 240] {
            assert_eq!(precio(&mut m, s, 99.5 + 1e-13, 101.5), None);
        }
        // Otro se pone delante: se retira, y vuelve un escalón mejor que él. Si ya no hay sitio, con él
        assert_eq!(precio(&mut m, 300, 100.0, 102.0), Some(0.0));
        m.parte(0, 7, 0.0, false);
        assert_eq!(precio(&mut m, 400, 100.0, 102.0), Some(100.5));
        assert_eq!(precio(&mut m, 460, 101.0, 102.0), Some(0.0));
        m.parte(0, 8, 0.0, false);
        assert_eq!(precio(&mut m, 520, 101.0, 102.0), Some(101.0));
    }

    #[test]
    fn con_un_resto_pequeno_basta_lo_que_hay() {
        let mut m = una(2.0);
        m.quiero(0, 2.04);
        m.gana(0, 0.03);
        assert_eq!(m.segundo(0, &libro(0), &[f64::NAN], false).len(), 1);
        m.parte(0, 7, 2.0, false);
        let v = m.segundo(60_000, &libro(60_000), &[f64::NAN], false);
        assert!(v.is_empty(), "{v:?}");
        // Con el freno se retira, y si el precio pedido ya se ha pasado va al mejor de su lado
        let mut m = una(2.0);
        m.quiero(0, 2.0);
        m.gana(0, 0.001);
        let v = m.segundo(0, &libro(0), &[f64::NAN], false);
        assert!(matches!(v[..], [Mandato::Poner { precio, .. }] if precio == 101.0));
        let v = m.segundo(1000, &libro(1000), &[f64::NAN], true);
        assert_eq!(v, [Mandato::Quitar { moneda: 0, id: 7 }]);
    }
}
