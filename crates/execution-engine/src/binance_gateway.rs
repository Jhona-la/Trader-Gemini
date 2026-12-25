//! PUERTA-REST (P1): la puerta REST única hacia Binance USDⓈ-M Futures.
//!
//! Pedido del coordinador 20261116-0347 (especificación
//! `vibe_cli_pedido_puerta_rest_unica_v3.md`, revisada APTA por KILO-CLI).
//! Objetivo del operador: usar la API con cuidado para que Binance nunca
//! bloquee la IP. Este módulo centraliza el presupuesto por IP de las tres
//! ventanas de `exchangeInfo.rateLimits` (peso 1 min, órdenes 10 s y 1 min).
//!
//! Pasos: P1 tipos y contabilidad (sin tráfico), P2 tabla de pesos por firma
//! desde `docs/BINANCE_API_MAP.md` §1, P3 límites desde
//! `exchangeInfo.rateLimits` con respaldo LG-12, P4 transporte
//! (`BinanceGateway`) con el `FrenoExchange` heredado y la cinta. El ejecutor
//! usa el lector de P3 y `contadores_de`. La migración del transporte sigue
//! pendiente (P6-P10, lista de `no_reqwest_a_binance_fuera_de_la_puerta`).
//!
//! P1:
//!
//! - `CallPriority`: tramo de cuota de una petición. Regla de ruina del
//!   pedido: las órdenes de cierre y de protección nunca quedan detrás de
//!   lecturas ni de lotes; si el presupuesto no alcanza, se frenan primero
//!   `Batch` y `Lectura`.
//! - `VentanaUso`: uso de un contador. El uso efectivo es
//!   `max(estimación local, cabecera + en vuelo + perdido)`: la parte de
//!   cabeceras ES el `ContadorExchange` del ejecutor (heredado, no duplicado,
//!   el de `OrderExecutor::observar_limites`), la parte local suma el coste de
//!   lo que la puerta admitió dentro de la ventana, y el libro en vuelo y lo
//!   perdido sin respuesta son los del ejecutor (CL-179, CL-201).
//! - `LimitesExchange`: los tres límites con su ventana; el respaldo son las
//!   constantes LG-12 de `binance_api.rs` (sin copiarlas).
//! - `GatewayCallRecord`: una fila de la cinta de auditoría.
//!
//! Sin números puestos a mano: cada constante cita su fuente.

use crate::binance_api::{
    CosteBinance, LIMITE_ORDENES_10S, LIMITE_ORDENES_1M, LIMITE_PESO_1M, VENTANA_ORDENES_10S_MS,
    VENTANA_ORDENES_1M_MS, VENTANA_PESO_MS,
};
use crate::client::BinanceRateLimits;
use crate::executor::ContadorExchange;
use std::collections::VecDeque;

/// Fracción del límite por encima de la cual frenan las peticiones que no
/// son críticas. Fuente: `executor.rs`, `const HEADROOM: f64 = 0.8;` del tramo
/// `Lectura` (F1.8, N5 CL-179) y `docs/BINANCE_API_MAP.md` §1 nota N5 (CL-187:
/// las lecturas «frenan con el uso por encima del 80 % del límite»). La prueba
/// `gateway_fraccion_lectura_es_la_del_ejecutor` exige que sea el mismo literal
/// que el del ejecutor: si uno cambia, la prueba falla.
pub const FRACCION_FRENO_LECTURA: f64 = 0.8;

/// Índices de los tres contadores, en el orden de `exchangeInfo.rateLimits`
/// que usa el ejecutor (`UsoExchange`): peso 1 min, órdenes 10 s, órdenes 1 min.
pub const CONTADOR_PESO_1M: usize = 0;
pub const CONTADOR_ORDENES_10S: usize = 1;
pub const CONTADOR_ORDENES_1M: usize = 2;
/// Nombres de los contadores para los mensajes y la cinta.
pub const NOMBRES_CONTADORES: [&str; 3] = ["PESO_1M", "ORDENES_10S", "ORDENES_1M"];

/// Tramo de cuota de una petición que pasa por la puerta.
///
/// Orden de admisión (la regla de ruina): para cualquier estado del uso, lo
/// que admite `Batch` lo admite `Lectura`, lo que admite `Lectura` lo admite
/// `Alta` y lo que admite `Alta` lo admite `Critica`. Ninguna prioridad pasa
/// nunca del límite del exchange en un contador en el que gasta.
///
/// - `Critica`: cierres, protección y lo que los sostiene (piernas TP/SL,
///   cancelaciones, positionRisk de reconciliación, consulta de una orden
///   ambigua). Pasa mientras `uso + coste ≤ L` en cada contador en el que gasta
///   y `uso ≤ L` en los demás: la regla del exchange, sin literal (la del tramo
///   `Critica` del ejecutor, CL-179/CL-181). Su coste queda reservado en la
///   estimación local al admitirla.
/// - `Alta`: entradas (órdenes que abren). Frena por encima de
///   `FRACCION_FRENO_LECTURA·L`, como las entradas del ejecutor (CL-179:
///   «entradas y lecturas frenan con el uso por encima del 80 %»).
/// - `Lectura`: lecturas de cuenta y de mercado. Frena por encima de
///   `FRACCION_FRENO_LECTURA·L` (CL-187).
/// - `Batch`: lotes y sondeos masivos. Frena con el mismo umbral que
///   `Lectura`: el repo no tiene una fuente para un umbral menor y el pedido
///   prohíbe inventarlo. Queda anotado en el recibo como decisión pendiente.
///
/// La franja `(0,8·L, L]` es la reserva del tramo crítico: allí sólo pasan
/// `Critica`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum CallPriority {
    Critica,
    Alta,
    Lectura,
    Batch,
}

impl CallPriority {
    /// Las cuatro, de la que más pasa a la que menos.
    pub const TODAS: [CallPriority; 4] = [
        CallPriority::Critica,
        CallPriority::Alta,
        CallPriority::Lectura,
        CallPriority::Batch,
    ];
}

/// De dónde salió un límite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum OrigenLimite {
    /// `GET /fapi/v1/exchangeInfo` → `rateLimits` (P3).
    ExchangeInfo,
    /// Constantes LG-12 / N5 de `binance_api.rs` (respaldo).
    RespaldoLg12,
}

/// Un límite y la ventana en la que vale su contador.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LimiteVentana {
    pub limite: usize,
    pub ventana_ms: u64,
    pub origen: OrigenLimite,
}

/// Los tres límites de `exchangeInfo.rateLimits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LimitesExchange {
    pub peso_1m: LimiteVentana,
    pub ordenes_10s: LimiteVentana,
    pub ordenes_1m: LimiteVentana,
}

impl LimitesExchange {
    /// Respaldo: las constantes LG-12 (`binance_api.rs`, `LIMITE_PESO_1M`,
    /// `LIMITE_ORDENES_10S`, `LIMITE_ORDENES_1M`) con sus ventanas N5
    /// (`VENTANA_PESO_MS`, `VENTANA_ORDENES_10S_MS`, `VENTANA_ORDENES_1M_MS`).
    pub const fn respaldo_lg12() -> Self {
        Self {
            peso_1m: LimiteVentana {
                limite: LIMITE_PESO_1M,
                ventana_ms: VENTANA_PESO_MS,
                origen: OrigenLimite::RespaldoLg12,
            },
            ordenes_10s: LimiteVentana {
                limite: LIMITE_ORDENES_10S,
                ventana_ms: VENTANA_ORDENES_10S_MS,
                origen: OrigenLimite::RespaldoLg12,
            },
            ordenes_1m: LimiteVentana {
                limite: LIMITE_ORDENES_1M,
                ventana_ms: VENTANA_ORDENES_1M_MS,
                origen: OrigenLimite::RespaldoLg12,
            },
        }
    }

    /// Los tres, en el orden de los contadores.
    pub fn como_arreglo(&self) -> [LimiteVentana; 3] {
        [self.peso_1m, self.ordenes_10s, self.ordenes_1m]
    }
}

// ------------------------------------------------------------------ P3 ---

/// El resultado de leer `exchangeInfo.rateLimits`: los tres límites (cada uno
/// con su origen) y las entradas que no se usaron, con el motivo.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LecturaRateLimits {
    pub limites: LimitesExchange,
    pub ignorados: Vec<String>,
}

/// La duración en ms de un `interval` × `intervalNum` de `rateLimits`. Sólo
/// SECOND y MINUTE: son los de los tres contadores (binance_api.rs, N5);
/// cualquier otro se ignora. Los segundos de cada unidad son su definición,
/// no un parámetro.
fn ventana_de_intervalo(intervalo: &str, numero: u64) -> Option<u64> {
    let unidad = match intervalo {
        "SECOND" => std::time::Duration::from_secs(1),
        "MINUTE" => std::time::Duration::from_secs(60),
        _ => return None,
    };
    u64::try_from(unidad.as_millis())
        .ok()
        .and_then(|ms| ms.checked_mul(numero))
}

impl LimitesExchange {
    /// Lee `rateLimits` del cuerpo de `GET /fapi/v1/exchangeInfo`.
    ///
    /// - Cada contador toma la entrada cuyo tipo y ventana son los suyos
    ///   (`REQUEST_WEIGHT` con `VENTANA_PESO_MS`, `ORDERS` con
    ///   `VENTANA_ORDENES_10S_MS` y con `VENTANA_ORDENES_1M_MS`): las
    ///   cabeceras `X-MBX-USED-WEIGHT-1M` / `X-MBX-ORDER-COUNT-10S/1M` valen
    ///   en esas ventanas.
    /// - El límite es el que declara el exchange (cambia por cuenta/VIP,
    ///   `docs/BINANCE_API_MAP.md` cabecera), mayor o menor que LG-12.
    /// - Un contador sin entrada válida cae a su constante LG-12 (respaldo por
    ///   contador). Dos entradas para el mismo contador: la menor (lo
    ///   conservador).
    /// - Entradas de otro tipo (RAW_REQUESTS), otra ventana, límite 0 o mal
    ///   formadas no se usan y quedan en `ignorados`.
    ///
    /// Error si el cuerpo no es JSON o no trae `rateLimits` como lista.
    pub fn desde_exchange_info(cuerpo: &str) -> Result<LecturaRateLimits, String> {
        let valor: serde_json::Value = serde_json::from_str(cuerpo)
            .map_err(|e| format!("exchangeInfo no es JSON: {e}"))?;
        Self::desde_json(&valor)
    }

    /// El ejecutor ya ha leído el JSON para extraer los filtros de símbolos.
    pub(crate) fn desde_json(valor: &serde_json::Value) -> Result<LecturaRateLimits, String> {
        let entradas = valor
            .get("rateLimits")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "exchangeInfo sin rateLimits".to_string())?;
        let mut limites = LimitesExchange::respaldo_lg12();
        let mut ignorados = Vec::new();
        for (i, e) in entradas.iter().enumerate() {
            let tipo = e.get("rateLimitType").and_then(|v| v.as_str());
            let intervalo = e.get("interval").and_then(|v| v.as_str());
            let numero = e.get("intervalNum").and_then(|v| v.as_u64());
            let limite = e
                .get("limit")
                .and_then(|v| v.as_u64())
                .and_then(|l| usize::try_from(l).ok());
            let (Some(tipo), Some(intervalo), Some(numero), Some(limite)) =
                (tipo, intervalo, numero, limite)
            else {
                ignorados.push(format!("rateLimits[{i}]: mal formada"));
                continue;
            };
            let Some(ventana_ms) = ventana_de_intervalo(intervalo, numero) else {
                ignorados.push(format!("rateLimits[{i}]: {tipo} {numero} {intervalo}: ventana sin contador"));
                continue;
            };
            if limite == 0 {
                ignorados.push(format!("rateLimits[{i}]: {tipo} limite 0"));
                continue;
            }
            let hueco = match (tipo, ventana_ms) {
                ("REQUEST_WEIGHT", v) if v == VENTANA_PESO_MS => &mut limites.peso_1m,
                ("ORDERS", v) if v == VENTANA_ORDENES_10S_MS => &mut limites.ordenes_10s,
                ("ORDERS", v) if v == VENTANA_ORDENES_1M_MS => &mut limites.ordenes_1m,
                _ => {
                    ignorados.push(format!(
                        "rateLimits[{i}]: {tipo} {numero} {intervalo}: sin contador"
                    ));
                    continue;
                }
            };
            if hueco.origen == OrigenLimite::ExchangeInfo && hueco.limite <= limite {
                ignorados.push(format!("rateLimits[{i}]: {tipo} repetida, queda la menor"));
                continue;
            }
            *hueco = LimiteVentana {
                limite,
                ventana_ms,
                origen: OrigenLimite::ExchangeInfo,
            };
        }
        Ok(LecturaRateLimits { limites, ignorados })
    }

    /// Como `desde_exchange_info`, pero sin cuerpo o con un cuerpo ilegible
    /// devuelve el respaldo LG-12 entero (con el motivo en `ignorados`).
    pub fn desde_exchange_info_o_respaldo(cuerpo: Option<&str>) -> LecturaRateLimits {
        match cuerpo.map(LimitesExchange::desde_exchange_info) {
            Some(Ok(l)) => l,
            Some(Err(e)) => LecturaRateLimits {
                limites: LimitesExchange::respaldo_lg12(),
                ignorados: vec![e],
            },
            None => LecturaRateLimits {
                limites: LimitesExchange::respaldo_lg12(),
                ignorados: vec!["sin exchangeInfo".to_string()],
            },
        }
    }
}

/// Lo que una petición suma a cada contador (peso, órdenes 10 s, órdenes
/// 1 min): `CosteBinance` reparte `ordenes` en los dos contadores ORDERS.
#[inline]
pub fn contadores_de(coste: CosteBinance) -> [usize; 3] {
    [coste.peso, coste.ordenes, coste.ordenes]
}

/// Uso de UN contador vigente en la puerta.
///
/// - `cabecera`: las muestras `X-MBX-USED-WEIGHT-1M` / `X-MBX-ORDER-COUNT-*`
///   con el `ContadorExchange` del ejecutor (máximo de las vigentes, CL-177 y
///   CL-180).
/// - `local`: el coste de cada petición que la puerta admitió, con su sello;
///   cuenta mientras su edad es menor que la ventana. Se anota al admitir
///   (antes de enviar), así que cubre también las peticiones en vuelo y las
///   que salieron sin respuesta (lo conservador, como `SinRespuesta`, CL-201).
///
/// El uso efectivo es
/// `max(local, cabecera + en vuelo + perdido + sin reconciliar)`:
///
/// - la cabecera corrige la deriva de la estimación local y trae el consumo
///   de otros procesos con la misma IP (`max`, como `observar_limites`);
/// - `en_vuelo`: el coste de las peticiones admitidas cuya respuesta no llegó
///   todavía; ninguna cabecera lo dice aún, así que se suma a la cabecera
///   (el libro en vuelo del ejecutor, CL-179/CL-181: N peticiones
///   concurrentes no caben en el hueco de una);
/// - `perdido`: el coste de las que salieron sin respuesta, hasta que caduca
///   la ventana (`SinRespuesta` del ejecutor, CL-201);
/// - `sin_reconciliar` (C1, dictamen R1): el coste de las que respondieron
///   SIN la cabecera de este contador (o con un 429/418, cuya cabecera no
///   entra). El exchange sí lo contó, pero ninguna cabecera lo dice: se queda
///   sobre la última cabecera conocida hasta que una cabecera posterior lo
///   cubra o hasta que caduque su ventana. Una cabecera lo cubre sólo si
///   viene de una petición admitida DESPUÉS de que esa respuesta llegara
///   (por número de secuencia del presupuesto, no por reloj): el servidor ya
///   la había procesado. Así no se cuenta dos veces ni desaparece;
/// - la estimación local cubre lo que la puerta envió en la ventana aunque
///   ninguna respuesta haya traído cabecera.
///
/// Las colas están acotadas por la admisión: ninguna petición entra si
/// dejaría el contador por encima de su límite, y sólo se guardan costes
/// mayores que cero.
#[derive(Clone, Debug)]
pub struct VentanaUso {
    limite: LimiteVentana,
    cabecera: ContadorExchange,
    local: VecDeque<(u64, usize)>,
    en_vuelo: usize,
    perdido: VecDeque<(u64, usize)>,
    /// (sello de la respuesta, coste, secuencia del cierre).
    sin_reconciliar: VecDeque<(u64, usize, u64)>,
}

/// Un sello futuro (reloj que retrocede) alargaría la vida de su coste más
/// allá de la ventana: se acota a ahora (conserva el coste). Las caducadas
/// son un prefijo (sellos no decrecientes) y salen.
fn podar_cola(cola: &mut VecDeque<(u64, usize)>, ahora_ms: u64, ventana_ms: u64) {
    for (sello, _) in cola.iter_mut().rev() {
        if *sello <= ahora_ms {
            break;
        }
        *sello = ahora_ms;
    }
    while cola
        .front()
        .is_some_and(|(sello, _)| ahora_ms.saturating_sub(*sello) >= ventana_ms)
    {
        cola.pop_front();
    }
}

fn suma_cola(cola: &VecDeque<(u64, usize)>) -> usize {
    cola.iter()
        .fold(0usize, |suma, (_, coste)| suma.saturating_add(*coste))
}

/// `podar_cola` para la cola sin reconciliar: mismo sello acotado a ahora y
/// misma caducidad por ventana (sus sellos tampoco decrecen).
fn podar_sin_reconciliar(cola: &mut VecDeque<(u64, usize, u64)>, ahora_ms: u64, ventana_ms: u64) {
    for (sello, _, _) in cola.iter_mut().rev() {
        if *sello <= ahora_ms {
            break;
        }
        *sello = ahora_ms;
    }
    while cola
        .front()
        .is_some_and(|(sello, _, _)| ahora_ms.saturating_sub(*sello) >= ventana_ms)
    {
        cola.pop_front();
    }
}

impl VentanaUso {
    pub fn nueva(limite: LimiteVentana) -> Self {
        Self {
            limite,
            cabecera: ContadorExchange::default(),
            local: VecDeque::new(),
            en_vuelo: 0,
            perdido: VecDeque::new(),
            sin_reconciliar: VecDeque::new(),
        }
    }

    pub fn limite(&self) -> LimiteVentana {
        self.limite
    }

    /// Una petición admitida: su coste entra en la estimación local y en el
    /// libro en vuelo.
    pub fn reservar(&mut self, coste: usize, ahora_ms: u64) {
        if coste == 0 {
            return;
        }
        podar_cola(&mut self.local, ahora_ms, self.limite.ventana_ms);
        self.local.push_back((ahora_ms, coste));
        self.en_vuelo = self.en_vuelo.saturating_add(coste);
    }

    /// Su respuesta llegó (o fue un 429/418): sale del libro en vuelo. Si
    /// salió sin respuesta (`sin_respuesta`), su coste queda como perdido
    /// hasta que caduca la ventana.
    pub fn liberar(&mut self, coste: usize, sin_respuesta: bool, ahora_ms: u64) {
        if coste == 0 {
            return;
        }
        self.en_vuelo = self.en_vuelo.saturating_sub(coste);
        if sin_respuesta {
            podar_cola(&mut self.perdido, ahora_ms, self.limite.ventana_ms);
            self.perdido.push_back((ahora_ms, coste));
        }
    }

    /// C1: su respuesta llegó sin la cabecera de este contador (o fue un
    /// 429/418): sale del libro en vuelo y queda sin reconciliar sobre la
    /// cabecera, con la secuencia de su cierre, hasta que una cabecera
    /// posterior la cubra (`cubrir`) o caduque su ventana.
    pub fn liberar_sin_cabecera(&mut self, coste: usize, ahora_ms: u64, secuencia_cierre: u64) {
        if coste == 0 {
            return;
        }
        self.en_vuelo = self.en_vuelo.saturating_sub(coste);
        podar_sin_reconciliar(&mut self.sin_reconciliar, ahora_ms, self.limite.ventana_ms);
        self.sin_reconciliar
            .push_back((ahora_ms, coste, secuencia_cierre));
    }

    /// C1: una cabecera de este contador que trajo la respuesta de una
    /// petición admitida con secuencia `secuencia_admision` cubre los cierres
    /// sin cabecera anteriores a esa admisión (el servidor ya los había
    /// procesado): salen de la cola, la cabecera ya los cuenta.
    pub fn cubrir(&mut self, secuencia_admision: u64) {
        self.sin_reconciliar
            .retain(|(_, _, cierre)| *cierre >= secuencia_admision);
    }

    /// El coste sin reconciliar vigente.
    pub fn sin_reconciliar(&mut self, ahora_ms: u64) -> usize {
        podar_sin_reconciliar(&mut self.sin_reconciliar, ahora_ms, self.limite.ventana_ms);
        self.sin_reconciliar
            .iter()
            .fold(0usize, |suma, (_, coste, _)| suma.saturating_add(*coste))
    }

    /// Registra una cabecera de uso de una respuesta. No cubre nada sin
    /// reconciliar: sin la secuencia de su petición no se sabe qué contaba
    /// (lo conservador). La cubre `PresupuestoPuerta::cerrar`.
    pub fn observar_cabecera(&mut self, uso: usize, ahora_ms: u64) {
        self.cabecera.observar(uso, ahora_ms, self.limite.ventana_ms);
    }

    /// La estimación local vigente.
    pub fn uso_local(&mut self, ahora_ms: u64) -> usize {
        podar_cola(&mut self.local, ahora_ms, self.limite.ventana_ms);
        suma_cola(&self.local)
    }

    /// La mayor cabecera vigente.
    pub fn uso_cabecera(&self, ahora_ms: u64) -> usize {
        self.cabecera.vigente(ahora_ms, self.limite.ventana_ms)
    }

    /// El coste admitido que aún no tiene respuesta.
    pub fn en_vuelo(&self) -> usize {
        self.en_vuelo
    }

    /// `max(local, cabecera + en vuelo + perdido + sin reconciliar)`.
    pub fn uso_efectivo(&mut self, ahora_ms: u64) -> usize {
        let local = self.uso_local(ahora_ms);
        podar_cola(&mut self.perdido, ahora_ms, self.limite.ventana_ms);
        let sin_reconciliar = self.sin_reconciliar(ahora_ms);
        let medido = self
            .uso_cabecera(ahora_ms)
            .saturating_add(self.en_vuelo)
            .saturating_add(suma_cola(&self.perdido))
            .saturating_add(sin_reconciliar);
        local.max(medido)
    }
}

/// Una petición admitida: su coste está en el libro en vuelo hasta que se
/// cierra con `PresupuestoPuerta::cerrar`.
#[must_use = "una reserva sin cerrar deja su coste en vuelo para siempre"]
#[derive(Debug, PartialEq, Eq)]
pub struct Reserva {
    pub coste: CosteBinance,
    pub uso_antes: [usize; 3],
    /// C1: secuencia de la admisión en el presupuesto.
    pub secuencia: u64,
}

/// Cómo terminó una petición admitida.
#[derive(Clone, Copy, Debug)]
pub enum Desenlace {
    /// Hubo respuesta (2xx o error que no es 429/418): su cabecera manda en
    /// cada contador que la trae; en los que no la trae, su coste queda sin
    /// reconciliar (C1).
    Respuesta(BinanceRateLimits),
    /// 429/418: su cabecera nunca se registra, manda su Retry-After (CL-196);
    /// su coste queda sin reconciliar en cada contador (C1: pudo contar).
    LimiteExchange,
    /// Salió y no hubo respuesta: su coste queda perdido en la ventana.
    SinRespuesta,
    /// No llegó a salir (falló al conectar o al construirse): sale del libro
    /// en vuelo; su coste local sigue contando hasta que caduca (de más, del
    /// lado seguro).
    NoSalio,
}

// ------------------------------------------------------------------ P2 ---

/// Método HTTP de una firma.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum Metodo {
    Get,
    Post,
    Put,
    Delete,
}

impl Metodo {
    pub const fn como_str(self) -> &'static str {
        match self {
            Metodo::Get => "GET",
            Metodo::Post => "POST",
            Metodo::Put => "PUT",
            Metodo::Delete => "DELETE",
        }
    }

    pub fn de_str(s: &str) -> Option<Metodo> {
        match s.trim() {
            "GET" => Some(Metodo::Get),
            "POST" => Some(Metodo::Post),
            "PUT" => Some(Metodo::Put),
            "DELETE" => Some(Metodo::Delete),
            _ => None,
        }
    }
}

/// Si el peso de la firma depende de que la petición lleve `symbol`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum Alcance {
    /// Un solo peso, con o sin símbolo.
    Unico,
    /// Peso de la petición con `symbol`.
    ConSimbolo,
    /// Peso de la petición sin `symbol` (todos los símbolos).
    SinSimbolo,
}

/// El peso de una firma según el mapa.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PesoFirma {
    /// Marcado ✔ en `docs/BINANCE_API_MAP.md` §1 (comprobado el 2026-11-01
    /// contra la documentación oficial, N22/CL-218).
    Verificado(CosteBinance),
    /// En el mapa pero sin ✔: N/D. La puerta lo rechaza (falla cerrado).
    NoVerificado,
}

/// Una fila de la tabla de pesos: una firma (método + ruta + alcance).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilaPeso {
    pub metodo: Metodo,
    pub ruta: &'static str,
    pub alcance: Alcance,
    pub peso: PesoFirma,
}

const fn fila(metodo: Metodo, ruta: &'static str, alcance: Alcance, peso: PesoFirma) -> FilaPeso {
    FilaPeso {
        metodo,
        ruta,
        alcance,
        peso,
    }
}

const fn verificado(peso: usize, ordenes: usize) -> PesoFirma {
    PesoFirma::Verificado(CosteBinance { peso, ordenes })
}

/// La tabla de pesos por firma: TODAS las filas de `docs/BINANCE_API_MAP.md`
/// §1 «Endpoints EN USO», ni una más. La prueba
/// `gateway_tabla_pesos_paridad_con_mapa` la compara fila a fila con el mapa:
/// si el mapa cambia, la prueba falla hasta que la tabla lo siga. Los costes
/// del ejecutor (`COSTE_*` de binance_api.rs) se usan donde existen, así que
/// la misma prueba ata también esos costes al mapa. Las líneas citadas son las
/// del mapa en el commit de P2.
///
/// Lo que no está en §1 (income, openInterest, premiumIndex, fundingRate,
/// ticker, ...) no tiene fila y falla cerrado como firma
/// desconocida; nunca se supone peso 1.
pub const TABLA_PESOS: &[FilaPeso] = {
    use crate::binance_api::{
        COSTE_ALGO_ABIERTAS_SIMBOLO, COSTE_CANCELACION, COSTE_CONSULTA_ORDEN, COSTE_ORDEN,
        COSTE_PIERNA_ALGO, COSTE_POSITION_RISK,
    };
    use Alcance::{ConSimbolo, SinSimbolo, Unico};
    use Metodo::{Delete, Get, Post, Put};
    use PesoFirma::{NoVerificado, Verificado};
    &[
        // :13 «0 ✔ (y 1 en cada contador de órdenes, 10 s y 1 min)»
        fila(Post, "/fapi/v1/order", Unico, Verificado(COSTE_ORDEN)),
        // :14 «1 ✔»
        fila(Get, "/fapi/v1/order", Unico, Verificado(COSTE_CONSULTA_ORDEN)),
        // :15 «1 ✔»
        fila(Delete, "/fapi/v1/order", Unico, Verificado(COSTE_CANCELACION)),
        // :16 «5» sin ✔
        fila(Post, "/fapi/v1/batchOrders", Unico, NoVerificado),
        // :17 POST/PUT «1» sin ✔
        fila(Post, "/fapi/v1/listenKey", Unico, NoVerificado),
        fila(Put, "/fapi/v1/listenKey", Unico, NoVerificado),
        // :18 «5 ✔»
        fila(Get, "/fapi/v2/balance", Unico, verificado(5, 0)),
        // :19 «5 ✔»
        fila(Get, "/fapi/v2/positionRisk", Unico, Verificado(COSTE_POSITION_RISK)),
        // :37 «5 ✔»
        fila(
            Get,
            "/fapi/v3/positionRisk",
            Unico,
            Verificado(COSTE_POSITION_RISK),
        ),
        // :20 «5 ✔»
        fila(Get, "/fapi/v2/account", Unico, verificado(5, 0)),
        // :21 «20 ✔ (antes figuraba 1)»
        fila(Get, "/fapi/v1/commissionRate", Unico, verificado(20, 0)),
        // GET firmado, con o sin símbolo.
        fila(Get, "/fapi/v1/leverageBracket", Unico, verificado(1, 0)),
        // :23 «1» sin ✔
        fila(Get, "/fapi/v1/exchangeInfo", Unico, NoVerificado),
        // :24 «1 ✔»
        fila(Post, "/fapi/v1/leverage", Unico, verificado(1, 0)),
        // :25 «1» sin ✔
        fila(Post, "/fapi/v1/marginType", Unico, NoVerificado),
        // :26 «1» sin ✔
        fila(Get, "/fapi/v1/time", Unico, NoVerificado),
        // :27 «1-10» sin ✔
        fila(Get, "/fapi/v1/klines", Unico, NoVerificado),
        // :28 «20» sin ✔
        fila(Get, "/fapi/v1/aggTrades", Unico, NoVerificado),
        // :29 «0 ✔ (y 1 en cada contador de órdenes; ...)»
        fila(Post, "/fapi/v1/algoOrder", Unico, Verificado(COSTE_PIERNA_ALGO)),
        // :30 «1 ✔»
        fila(Delete, "/fapi/v1/algoOrder", Unico, Verificado(COSTE_CANCELACION)),
        // :31 «1 ✔»
        fila(Delete, "/fapi/v1/algoOpenOrders", Unico, Verificado(COSTE_CANCELACION)),
        // :32 «1 con símbolo / 40 sin él ✔»
        fila(
            Get,
            "/fapi/v1/openAlgoOrders",
            ConSimbolo,
            Verificado(COSTE_ALGO_ABIERTAS_SIMBOLO),
        ),
        fila(Get, "/fapi/v1/openAlgoOrders", SinSimbolo, verificado(40, 0)),
        // :33 «1 ✔»
        fila(Delete, "/fapi/v1/allOpenOrders", Unico, Verificado(COSTE_CANCELACION)),
        // :34 «1 con símbolo / 40 sin él ✔»
        fila(Get, "/fapi/v1/openOrders", ConSimbolo, verificado(1, 0)),
        fila(Get, "/fapi/v1/openOrders", SinSimbolo, verificado(40, 0)),
        // :35 «GET 30 ✔ / POST 1 ✔»
        fila(Get, "/fapi/v1/positionSide/dual", Unico, verificado(30, 0)),
        fila(Post, "/fapi/v1/positionSide/dual", Unico, verificado(1, 0)),
        // :36 «1 con símbolo / 10 sin él ✔ (doc oficial USD-M Market Data,
        // consultada 2026-12-02)». CARTERA-1: índice de colateral
        // Multi-Assets Mode; la llamada de CARTERA-1 va sin `symbol`
        // (catálogo completo), así que consume el peso sin símbolo.
        fila(Get, "/fapi/v1/assetIndex", ConSimbolo, verificado(1, 0)),
        fila(Get, "/fapi/v1/assetIndex", SinSimbolo, verificado(10, 0)),
        // «5 ✔ (doc oficial USD-M Trade, consultada 2026-12-25)». Siempre con símbolo.
        fila(Get, "/fapi/v1/userTrades", Unico, verificado(5, 0)),
        // Cartera. El contado tiene cuota propia y las estadísticas comparten el límite por IP.
        fila(Get, "/api/v3/exchangeInfo", Unico, verificado(20, 0)),
        fila(Get, "/api/v3/klines", Unico, verificado(2, 0)),
        fila(
            Get,
            "/futures/data/openInterestHist",
            Unico,
            verificado(0, 0),
        ),
        fila(
            Get,
            "/futures/data/topLongShortPositionRatio",
            Unico,
            verificado(0, 0),
        ),
        fila(
            Get,
            "/futures/data/globalLongShortAccountRatio",
            Unico,
            verificado(0, 0),
        ),
    ]
};

/// La fila de la tabla para una petición, si existe.
pub fn fila_de(metodo: Metodo, ruta: &str, con_simbolo: bool) -> Option<&'static FilaPeso> {
    TABLA_PESOS.iter().find(|f| {
        f.metodo == metodo
            && f.ruta == ruta
            && match f.alcance {
                Alcance::Unico => true,
                Alcance::ConSimbolo => con_simbolo,
                Alcance::SinSimbolo => !con_simbolo,
            }
    })
}

/// El coste de una petición según la tabla, o el rechazo (falla cerrado):
/// firma fuera del mapa o con peso N/D.
pub fn coste_de_firma(
    metodo: Metodo,
    ruta: &str,
    con_simbolo: bool,
) -> Result<CosteBinance, RechazoPuerta> {
    let firma = format!(
        "{} {}{}",
        metodo.como_str(),
        ruta,
        if con_simbolo { " (con symbol)" } else { "" }
    );
    match fila_de(metodo, ruta, con_simbolo) {
        None => Err(RechazoPuerta::FirmaDesconocida(firma)),
        Some(FilaPeso {
            peso: PesoFirma::NoVerificado,
            ..
        }) => Err(RechazoPuerta::PesoNoVerificado(firma)),
        Some(FilaPeso {
            peso: PesoFirma::Verificado(coste),
            ..
        }) => Ok(*coste),
    }
}

/// C2 (dictamen R2): si la consulta que sale lleva `symbol`, leído de los
/// parámetros efectivos, sin tocar sus bytes (la firma HMAC va sobre ellos).
///
/// - `Ok(false)`: ningún parámetro `symbol` (todos los símbolos);
/// - `Ok(true)`: exactamente un `symbol` con valor no vacío;
/// - `Err`: ambiguo, falla cerrado: `symbol` repetido o vacío, una clave que
///   sólo difiere de `symbol` en mayúsculas, o una clave con `%` (codificada:
///   el servidor podría leerla como `symbol`).
pub fn simbolo_en_consulta(consulta: &str) -> Result<bool, String> {
    let mut simbolos = 0usize;
    for par in consulta.split('&').filter(|p| !p.is_empty()) {
        let (clave, valor) = par.split_once('=').unwrap_or((par, ""));
        if clave.contains('%') {
            return Err(format!("clave codificada en la consulta: {clave}"));
        }
        if clave == "symbol" {
            if valor.is_empty() {
                return Err("symbol vacio".to_string());
            }
            simbolos = simbolos.saturating_add(1);
        } else if clave.eq_ignore_ascii_case("symbol") {
            return Err(format!("clave ambigua: {clave}"));
        }
    }
    match simbolos {
        0 => Ok(false),
        1 => Ok(true),
        n => Err(format!("symbol repetido {n} veces")),
    }
}

/// F1 (dictamen de cierre, R2-F): la URL que el transporte enviará, el mismo
/// objeto `reqwest::Url` que se pasa a `request`. Falla cerrado si su
/// interpretación cambia la consulta firmada: un fragmento (`#`: el cliente
/// HTTP corta la consulta ahí y lo de detrás no sale) o cualquier
/// normalización que la recodifique o le quite bytes (espacios, comillas,
/// `<`/`>` y no ASCII se codifican; tabuladores, saltos de línea y espacios
/// de los extremos se quitan). Así la consulta efectiva es, byte a byte, la
/// que dio quien llama, y sobre ella se lee el alcance. Los textos de error
/// nunca llevan la consulta ni la firma (CL-202).
pub fn url_de_transporte(base: &str, ruta: &str, consulta: &str) -> Result<reqwest::Url, String> {
    let mut texto = String::with_capacity(base.len() + ruta.len() + consulta.len() + 1);
    texto.push_str(base);
    texto.push_str(ruta);
    if !consulta.is_empty() {
        texto.push('?');
        texto.push_str(consulta);
    }
    let url = reqwest::Url::parse(&texto).map_err(|e| format!("URL no interpretable: {e}"))?;
    if url.fragment().is_some() {
        return Err("la URL lleva un fragmento (#): la consulta que saldria no es la firmada".to_string());
    }
    let esperada = if consulta.is_empty() { None } else { Some(consulta) };
    if url.query() != esperada {
        return Err("la URL cambiaria la consulta firmada (bytes recodificados o quitados)".to_string());
    }
    Ok(url)
}

/// Por qué la puerta no dejó salir una petición, o por qué falló.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RechazoPuerta {
    /// C2: el alcance del peso (con o sin `symbol`) declarado contradice la
    /// consulta que saldría, o la consulta es ambigua: falla cerrado antes de
    /// enviar.
    Alcance(String),
    /// La firma (método + ruta + alcance) no está en la tabla de pesos (P2):
    /// falla cerrado, nunca se supone peso 1.
    FirmaDesconocida(String),
    /// La firma está en el mapa pero su peso no está verificado (N/D): falla
    /// cerrado.
    PesoNoVerificado(String),
    /// El freno 429/418 heredado (`FrenoExchange`) está activo.
    Frenado(String),
    /// La prioridad no cabe en el presupuesto de algún contador.
    Presupuesto(String),
    /// La respuesta fue un 429 o un 418: el freno quedó armado con su
    /// Retry-After.
    LimiteExchange(String),
    /// Error de transporte (sin respuesta).
    Red(String),
}

impl std::fmt::Display for RechazoPuerta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RechazoPuerta::Alcance(t) => write!(f, "PUERTA_ALCANCE: {t}"),
            RechazoPuerta::FirmaDesconocida(t) => write!(f, "PUERTA_FIRMA_DESCONOCIDA: {t}"),
            RechazoPuerta::PesoNoVerificado(t) => write!(f, "PUERTA_PESO_NO_VERIFICADO: {t}"),
            RechazoPuerta::Frenado(t) => write!(f, "PUERTA_FRENADA: {t}"),
            RechazoPuerta::Presupuesto(t) => write!(f, "PUERTA_PRESUPUESTO: {t}"),
            RechazoPuerta::LimiteExchange(t) => write!(f, "PUERTA_LIMITE_EXCHANGE: {t}"),
            RechazoPuerta::Red(t) => write!(f, "PUERTA_RED: {t}"),
        }
    }
}

/// El presupuesto por IP de la puerta: una `VentanaUso` por contador.
#[derive(Clone, Debug)]
pub struct PresupuestoPuerta {
    limites: LimitesExchange,
    ventanas: [VentanaUso; 3],
    /// C1: contador de sucesos (admisiones y cierres) para saber qué cierres
    /// sin cabecera son anteriores a la admisión de una petición.
    secuencia: u64,
}

impl PresupuestoPuerta {
    pub fn nuevo(limites: LimitesExchange) -> Self {
        let [peso, o10, o1m] = limites.como_arreglo();
        Self {
            limites,
            ventanas: [
                VentanaUso::nueva(peso),
                VentanaUso::nueva(o10),
                VentanaUso::nueva(o1m),
            ],
            secuencia: 0,
        }
    }

    fn siguiente_secuencia(&mut self) -> u64 {
        let s = self.secuencia;
        self.secuencia = self.secuencia.saturating_add(1);
        s
    }

    /// C1: el coste sin reconciliar vigente de los tres contadores.
    pub fn sin_reconciliar(&mut self, ahora_ms: u64) -> [usize; 3] {
        let mut uso = [0usize; 3];
        for (k, v) in self.ventanas.iter_mut().enumerate() {
            uso[k] = v.sin_reconciliar(ahora_ms);
        }
        uso
    }

    pub fn limites(&self) -> LimitesExchange {
        self.limites
    }

    /// El uso efectivo `max(local, cabecera)` de los tres contadores.
    pub fn uso_efectivo(&mut self, ahora_ms: u64) -> [usize; 3] {
        let mut uso = [0usize; 3];
        for (k, v) in self.ventanas.iter_mut().enumerate() {
            uso[k] = v.uso_efectivo(ahora_ms);
        }
        uso
    }

    /// La estimación local de los tres contadores.
    pub fn uso_local(&mut self, ahora_ms: u64) -> [usize; 3] {
        let mut uso = [0usize; 3];
        for (k, v) in self.ventanas.iter_mut().enumerate() {
            uso[k] = v.uso_local(ahora_ms);
        }
        uso
    }

    /// Registra las cabeceras de una respuesta: sólo los contadores cuya
    /// cabecera llegó, cada uno con su sello (como `observar_limites`). No
    /// cubre coste sin reconciliar (sin la petición de origen no se sabe qué
    /// contaba la cabecera); eso lo hace `cerrar`.
    pub fn observar(&mut self, limites: &BinanceRateLimits, ahora_ms: u64) {
        let muestras = [limites.weight_1m, limites.orders_10s, limites.orders_1m];
        for (k, m) in muestras.into_iter().enumerate() {
            if let Some(uso) = m {
                self.ventanas[k].observar_cabecera(uso, ahora_ms);
            }
        }
    }

    /// Decide sin anotar nada.
    pub fn cabe(
        &mut self,
        prioridad: CallPriority,
        coste: CosteBinance,
        ahora_ms: u64,
    ) -> Result<[usize; 3], RechazoPuerta> {
        let uso = self.uso_efectivo(ahora_ms);
        let gasto = contadores_de(coste);
        for k in 0..3 {
            let limite = self.ventanas[k].limite().limite;
            // Regla del exchange para todas las prioridades: nada sale si
            // dejaría un contador en el que gasta por encima de su límite, ni
            // con un contador ya por encima de su límite.
            let tope = if gasto[k] > 0 {
                uso[k].saturating_add(gasto[k]) > limite
            } else {
                uso[k] > limite
            };
            if tope {
                return Err(RechazoPuerta::Presupuesto(format!(
                    "{:?} {}: uso {} + coste {} > limite {}",
                    prioridad, NOMBRES_CONTADORES[k], uso[k], gasto[k], limite
                )));
            }
            if prioridad != CallPriority::Critica
                && uso[k] as f64 > limite as f64 * FRACCION_FRENO_LECTURA
            {
                return Err(RechazoPuerta::Presupuesto(format!(
                    "{:?} {}: uso {} > {} del limite {}",
                    prioridad, NOMBRES_CONTADORES[k], uso[k], FRACCION_FRENO_LECTURA, limite
                )));
            }
        }
        Ok(uso)
    }

    /// Admite la petición y reserva su coste (estimación local y libro en
    /// vuelo), o la rechaza sin tocar nada.
    pub fn admitir(
        &mut self,
        prioridad: CallPriority,
        coste: CosteBinance,
        ahora_ms: u64,
    ) -> Result<Reserva, RechazoPuerta> {
        let uso_antes = self.cabe(prioridad, coste, ahora_ms)?;
        let gasto = contadores_de(coste);
        for (k, v) in self.ventanas.iter_mut().enumerate() {
            v.reservar(gasto[k], ahora_ms);
        }
        let secuencia = self.siguiente_secuencia();
        Ok(Reserva {
            coste,
            uso_antes,
            secuencia,
        })
    }

    /// Cierra una reserva: con respuesta registra antes su cabecera (CL-182:
    /// la cabecera entra antes de que el coste salga del libro en vuelo).
    ///
    /// C1 (dictamen R1), por contador:
    /// - respuesta CON la cabecera del contador: la cabecera entra, cubre lo
    ///   sin reconciliar cerrado antes de la admisión de esta petición y el
    ///   coste sale del libro en vuelo (la cabecera ya lo cuenta);
    /// - respuesta SIN esa cabecera, o un 429/418: el coste pasa del libro en
    ///   vuelo a sin reconciliar (sobre la última cabecera conocida);
    /// - sin respuesta: perdido hasta que caduca la ventana (CL-201);
    /// - no salió: sale del libro en vuelo (lo local sigue contando).
    pub fn cerrar(&mut self, reserva: Reserva, desenlace: Desenlace, ahora_ms: u64) {
        let cierre = self.siguiente_secuencia();
        let gasto = contadores_de(reserva.coste);
        let muestras: [Option<usize>; 3] = match desenlace {
            Desenlace::Respuesta(l) => [l.weight_1m, l.orders_10s, l.orders_1m],
            _ => [None; 3],
        };
        for (k, v) in self.ventanas.iter_mut().enumerate() {
            match desenlace {
                Desenlace::Respuesta(_) => match muestras[k] {
                    Some(uso) => {
                        v.observar_cabecera(uso, ahora_ms);
                        v.cubrir(reserva.secuencia);
                        v.liberar(gasto[k], false, ahora_ms);
                    }
                    None => v.liberar_sin_cabecera(gasto[k], ahora_ms, cierre),
                },
                Desenlace::LimiteExchange => v.liberar_sin_cabecera(gasto[k], ahora_ms, cierre),
                Desenlace::SinRespuesta => v.liberar(gasto[k], true, ahora_ms),
                Desenlace::NoSalio => v.liberar(gasto[k], false, ahora_ms),
            }
        }
    }

    /// El coste en vuelo de los tres contadores.
    pub fn en_vuelo(&self) -> [usize; 3] {
        [
            self.ventanas[0].en_vuelo(),
            self.ventanas[1].en_vuelo(),
            self.ventanas[2].en_vuelo(),
        ]
    }
}

/// Cómo terminó una petición en la puerta.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ResultadoLlamada {
    /// No salió: firma desconocida o peso no verificado.
    RechazadaFirma,
    /// No salió: freno 429/418 activo.
    RechazadaFreno,
    /// No salió: no cabía en el presupuesto de su prioridad.
    RechazadaPresupuesto,
    /// Salió y respondió con este estado HTTP (ni 429 ni 418).
    Respondida { estado: u16 },
    /// Salió y respondió 429 o 418: el freno quedó armado.
    LimiteExchange { estado: u16 },
    /// Salió (o pudo salir) y no hubo respuesta.
    ErrorRed,
    /// C3: quien llama destruyó el futuro después de la admisión (antes de
    /// la respuesta o durante el cuerpo). La reserva se cerró como
    /// `SinRespuesta`: su coste queda hasta que vence su ventana.
    Cancelada,
}

/// Una fila de la cinta de auditoría de la puerta: una por pedido, haya
/// salido o no. Nunca lleva la consulta ni la firma HMAC (CL-202: los errores
/// no llevan la URL firmada), sólo la firma de peso (método y ruta).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct GatewayCallRecord {
    /// Reloj de la puerta (ms) al decidir.
    pub sello_ms: u64,
    pub metodo: String,
    pub ruta: String,
    pub con_simbolo: bool,
    pub prioridad: CallPriority,
    /// Coste de la tabla de pesos (`None` si la firma no tiene peso
    /// verificado).
    pub coste_peso: Option<usize>,
    pub coste_ordenes: Option<usize>,
    pub resultado: ResultadoLlamada,
    /// Detalle del rechazo o del error; vacío si respondió.
    pub detalle: String,
    /// Cabeceras de uso de la respuesta (si llegaron).
    pub cabecera_peso_1m: Option<usize>,
    pub cabecera_ordenes_10s: Option<usize>,
    pub cabecera_ordenes_1m: Option<usize>,
    /// Uso efectivo `max(local, cabecera)` tras el pedido.
    pub uso_efectivo: [usize; 3],
}

// ------------------------------------------------------------------ P4 ---

/// Dónde se escribe la cinta de auditoría: una fila por pedido.
pub trait CintaAuditoria: Send + Sync {
    fn registrar(&self, fila: &GatewayCallRecord);
}

/// Cinta en memoria (pruebas y diagnóstico). Crece con cada pedido: para un
/// proceso largo, `CintaJsonl`.
#[derive(Debug, Default)]
pub struct CintaMemoria {
    filas: std::sync::Mutex<Vec<GatewayCallRecord>>,
}

impl CintaMemoria {
    pub fn nueva() -> Self {
        Self::default()
    }

    /// Copia de las filas registradas, en orden.
    pub fn filas(&self) -> Vec<GatewayCallRecord> {
        self.filas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl CintaAuditoria for CintaMemoria {
    fn registrar(&self, fila: &GatewayCallRecord) {
        self.filas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(fila.clone());
    }
}

/// Cinta en un archivo JSONL (una fila JSON por línea, en modo añadir). Si
/// una escritura falla, la puerta sigue (la cinta no frena una salida) y
/// `fallos()` lo cuenta.
#[derive(Debug)]
pub struct CintaJsonl {
    archivo: std::sync::Mutex<std::fs::File>,
    fallos: std::sync::atomic::AtomicU64,
}

impl CintaJsonl {
    pub fn abrir(ruta: &std::path::Path) -> std::io::Result<Self> {
        let archivo = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(ruta)?;
        Ok(Self {
            archivo: std::sync::Mutex::new(archivo),
            fallos: std::sync::atomic::AtomicU64::new(0),
        })
    }

    pub fn fallos(&self) -> u64 {
        self.fallos.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl CintaAuditoria for CintaJsonl {
    fn registrar(&self, fila: &GatewayCallRecord) {
        use std::io::Write;
        let escrito = serde_json::to_string(fila).map_err(std::io::Error::other).and_then(|mut l| {
            l.push('\n');
            self.archivo
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .write_all(l.as_bytes())
        });
        if escrito.is_err() {
            self.fallos
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Un pedido a la puerta. `consulta` va tal cual detrás de `?` (la firma HMAC
/// la pone quien llama, P9); nunca entra en la cinta ni en los errores.
///
/// C2: el alcance del peso (con o sin `symbol`) sale de `consulta`
/// (`simbolo_en_consulta`), no de una declaración aparte. `con_simbolo` es
/// una declaración opcional de quien llama: si la hay y contradice la
/// consulta, la puerta rechaza el pedido antes de enviarlo.
#[derive(Clone, Debug)]
pub struct Pedido {
    pub metodo: Metodo,
    pub ruta: String,
    pub consulta: String,
    pub con_simbolo: Option<bool>,
    pub prioridad: CallPriority,
    pub cabeceras: Vec<(String, String)>,
}

impl Pedido {
    pub fn nuevo(metodo: Metodo, ruta: impl Into<String>, prioridad: CallPriority) -> Self {
        Self {
            metodo,
            ruta: ruta.into(),
            consulta: String::new(),
            con_simbolo: None,
            prioridad,
            cabeceras: Vec::new(),
        }
    }

    pub fn consulta(mut self, consulta: impl Into<String>) -> Self {
        self.consulta = consulta.into();
        self
    }

    /// Declara el alcance esperado; la puerta lo contrasta con la consulta.
    pub fn con_simbolo(mut self, con_simbolo: bool) -> Self {
        self.con_simbolo = Some(con_simbolo);
        self
    }

    /// C2: el alcance efectivo, de la consulta; `Err` si es ambigua o
    /// contradice la declaración.
    pub fn alcance_efectivo(&self) -> Result<bool, RechazoPuerta> {
        self.alcance_de_consulta(&self.consulta)
    }

    /// F1: el alcance de una consulta efectiva (la del objeto URL que sale),
    /// contrastado con la declaración.
    fn alcance_de_consulta(&self, consulta: &str) -> Result<bool, RechazoPuerta> {
        let efectivo = simbolo_en_consulta(consulta).map_err(RechazoPuerta::Alcance)?;
        match self.con_simbolo {
            Some(declarado) if declarado != efectivo => Err(RechazoPuerta::Alcance(format!(
                "declarado {} y la consulta {}",
                if declarado { "con symbol" } else { "sin symbol" },
                if efectivo { "lleva symbol" } else { "no lleva symbol" }
            ))),
            _ => Ok(efectivo),
        }
    }

    pub fn cabecera(mut self, nombre: impl Into<String>, valor: impl Into<String>) -> Self {
        self.cabeceras.push((nombre.into(), valor.into()));
        self
    }
}

/// La respuesta de un pedido que salió y no fue 429/418 (puede ser un 4xx o
/// un 5xx: lo decide quien llama).
#[derive(Clone, Debug)]
pub struct RespuestaPuerta {
    pub estado: u16,
    pub cuerpo: String,
    pub limites: BinanceRateLimits,
}

/// La puerta REST única: una instancia por red (mainnet o testnet), con su
/// presupuesto por IP, el freno 429/418 heredado (`FrenoExchange`, client.rs)
/// y su cinta. Sin reintentos: cada pedido sale como mucho una vez.
///
/// Orden de cada pedido:
/// 1. firma → coste de la tabla (P2); fuera del mapa o N/D, falla cerrado;
/// 2. freno 429/418 (`FrenoExchange::comprobar`): mientras dura no sale nada,
///    tampoco una crítica (es el exchange quien frena la IP; enviar alarga el
///    baneo). Se rearma solo al vencer su Retry-After;
/// 3. presupuesto de su prioridad (P1); admitido, su coste queda reservado;
/// 4. envío; con respuesta, su cabecera entra antes de soltar la reserva
///    (CL-182), salvo en un 429/418, que arma el freno con su Retry-After
///    (`FrenoExchange::registrar`) y cuya cabecera no se registra (CL-196);
/// 5. una fila en la cinta, haya salido o no.
pub struct BinanceGateway {
    base: String,
    http: reqwest::Client,
    freno: std::sync::Arc<crate::client::FrenoExchange>,
    presupuesto: std::sync::Mutex<PresupuestoPuerta>,
    cinta: std::sync::Arc<dyn CintaAuditoria>,
}

impl BinanceGateway {
    /// Una puerta contra `base` (en producción `client::BINANCE_BASE_URL` o
    /// `client::BINANCE_TESTNET_URL`; en las pruebas un servidor local). El
    /// cliente HTTP (plazos, pool) lo pone quien la crea. El freno es nuevo,
    /// con el reloj del sistema (`current_synced_timestamp_ms` sin arena).
    pub fn nueva(
        base: impl Into<String>,
        limites: LimitesExchange,
        http: reqwest::Client,
        cinta: std::sync::Arc<dyn CintaAuditoria>,
    ) -> Self {
        Self {
            base: base.into(),
            http,
            freno: std::sync::Arc::new(crate::client::FrenoExchange::new(std::sync::Arc::new(
                arc_swap::ArcSwapOption::empty(),
            ))),
            presupuesto: std::sync::Mutex::new(PresupuestoPuerta::nuevo(limites)),
            cinta,
        }
    }

    /// Una puerta para la red del ejecutor: mainnet o testnet.
    pub fn para_red(
        is_testnet: bool,
        limites: LimitesExchange,
        http: reqwest::Client,
        cinta: std::sync::Arc<dyn CintaAuditoria>,
    ) -> Self {
        let base = if is_testnet {
            crate::client::BINANCE_TESTNET_URL
        } else {
            crate::client::BINANCE_BASE_URL
        };
        Self::nueva(base, limites, http, cinta)
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// El reloj del freno (ms).
    pub fn ahora_ms(&self) -> u64 {
        self.freno.ahora_ms()
    }

    fn presupuesto(&self) -> std::sync::MutexGuard<'_, PresupuestoPuerta> {
        self.presupuesto
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// El uso efectivo de los tres contadores ahora.
    pub fn uso_efectivo(&self) -> [usize; 3] {
        let ahora = self.ahora_ms();
        self.presupuesto().uso_efectivo(ahora)
    }

    /// El coste en vuelo de los tres contadores.
    pub fn en_vuelo(&self) -> [usize; 3] {
        self.presupuesto().en_vuelo()
    }

    pub fn limites(&self) -> LimitesExchange {
        self.presupuesto().limites()
    }

    /// El freno 429/418 ahora: `Err` con su motivo si está activo.
    pub fn freno_activo(&self) -> Result<(), String> {
        self.freno.comprobar_en(&self.base, self.ahora_ms())
    }

    #[allow(clippy::too_many_arguments)]
    fn anotar(
        &self,
        pedido: &Pedido,
        con_simbolo: bool,
        coste: Option<CosteBinance>,
        resultado: ResultadoLlamada,
        detalle: String,
        limites: Option<BinanceRateLimits>,
    ) {
        let sello_ms = self.ahora_ms();
        let uso_efectivo = self.presupuesto().uso_efectivo(sello_ms);
        let cab = limites.unwrap_or_default();
        self.cinta.registrar(&GatewayCallRecord {
            sello_ms,
            metodo: pedido.metodo.como_str().to_string(),
            ruta: pedido.ruta.clone(),
            con_simbolo,
            prioridad: pedido.prioridad,
            coste_peso: coste.map(|c| c.peso),
            coste_ordenes: coste.map(|c| c.ordenes),
            resultado,
            detalle,
            cabecera_peso_1m: cab.weight_1m,
            cabecera_ordenes_10s: cab.orders_10s,
            cabecera_ordenes_1m: cab.orders_1m,
            uso_efectivo,
        });
    }

    /// Envía un pedido por la puerta (ver el orden en el tipo). Sin
    /// reintentos.
    ///
    /// C3 (dictamen R3): desde la admisión, la reserva y su fila de cinta
    /// viven en un `EnvioAbierto`. Si quien llama destruye el futuro (lo
    /// cancela antes de la respuesta o mientras se lee el cuerpo), su `Drop`
    /// cierra la reserva como `SinRespuesta` (pudo salir: su coste queda
    /// perdido hasta que vence su ventana, nunca en vuelo para siempre) y
    /// deja la fila `Cancelada`. Una fila por pedido admitido, siempre.
    pub async fn enviar(&self, pedido: Pedido) -> Result<RespuestaPuerta, RechazoPuerta> {
        // 0. F1: la URL que saldrá, antes de leer el alcance y de reservar.
        // Si su interpretación cambia la consulta firmada, falla cerrado.
        let url = match url_de_transporte(&self.base, &pedido.ruta, &pedido.consulta) {
            Ok(u) => u,
            Err(t) => {
                let r = RechazoPuerta::Alcance(t);
                let declarado = pedido.con_simbolo.unwrap_or(false);
                self.anotar(&pedido, declarado, None, ResultadoLlamada::RechazadaFirma, r.to_string(), None);
                return Err(r);
            }
        };
        // 1. Firma: alcance de la consulta efectiva del transporte (C2, F1)
        // y coste de la tabla.
        let con_simbolo = match pedido.alcance_de_consulta(url.query().unwrap_or("")) {
            Ok(b) => b,
            Err(r) => {
                let declarado = pedido.con_simbolo.unwrap_or(false);
                self.anotar(&pedido, declarado, None, ResultadoLlamada::RechazadaFirma, r.to_string(), None);
                return Err(r);
            }
        };
        let coste = match coste_de_firma(pedido.metodo, &pedido.ruta, con_simbolo) {
            Ok(c) => c,
            Err(r) => {
                self.anotar(&pedido, con_simbolo, None, ResultadoLlamada::RechazadaFirma, r.to_string(), None);
                return Err(r);
            }
        };
        // 2. Freno 429/418 heredado.
        let ahora = self.ahora_ms();
        if let Err(t) = self.freno.comprobar_en(&self.base, ahora) {
            let r = RechazoPuerta::Frenado(t);
            self.anotar(&pedido, con_simbolo, Some(coste), ResultadoLlamada::RechazadaFreno, r.to_string(), None);
            return Err(r);
        }
        // 3. Presupuesto de su prioridad.
        let admitida = self.presupuesto().admitir(pedido.prioridad, coste, ahora);
        let reserva = match admitida {
            Ok(r) => r,
            Err(r) => {
                self.anotar(
                    &pedido,
                    con_simbolo,
                    Some(coste),
                    ResultadoLlamada::RechazadaPresupuesto,
                    r.to_string(),
                    None,
                );
                return Err(r);
            }
        };
        // Desde aquí, cancelar el futuro cierra la reserva y anota (C3).
        let mut envio = EnvioAbierto {
            puerta: self,
            pedido: &pedido,
            con_simbolo,
            coste,
            reserva: Some(reserva),
            limites: None,
            anotado: false,
        };
        // 4. Envío: el mismo objeto URL del que salió el alcance (C2, F1), con
        // los bytes de la consulta sin recodificar.
        let metodo = match pedido.metodo {
            Metodo::Get => reqwest::Method::GET,
            Metodo::Post => reqwest::Method::POST,
            Metodo::Put => reqwest::Method::PUT,
            Metodo::Delete => reqwest::Method::DELETE,
        };
        let mut peticion = self.http.request(metodo, url);
        for (nombre, valor) in &pedido.cabeceras {
            peticion = peticion.header(nombre.as_str(), valor.as_str());
        }
        let respuesta = match peticion.send().await {
            Ok(r) => r,
            Err(e) => {
                let salio = crate::client::salio(&e);
                let texto = e.without_url().to_string();
                envio.cerrar(if salio {
                    Desenlace::SinRespuesta
                } else {
                    Desenlace::NoSalio
                });
                let r = RechazoPuerta::Red(texto);
                envio.anotar(ResultadoLlamada::ErrorRed, r.to_string());
                return Err(r);
            }
        };
        let estado = respuesta.status().as_u16();
        let limites = crate::client::extract_limits(respuesta.headers());
        envio.limites = Some(limites);
        if let Some(texto) = crate::client::clasificar_en(&self.base, estado, respuesta.headers()) {
            // 429/418: arma el freno con su Retry-After; su cabecera no entra.
            let texto = self.freno.registrar_en(&self.base, &texto);
            envio.cerrar(Desenlace::LimiteExchange);
            let r = RechazoPuerta::LimiteExchange(texto);
            envio.anotar(ResultadoLlamada::LimiteExchange { estado }, r.to_string());
            return Err(r);
        }
        // CL-182: la cabecera entra antes de soltar la reserva.
        envio.cerrar(Desenlace::Respuesta(limites));
        self.freno.exito(self.ahora_ms());
        let cuerpo = match respuesta.text().await {
            Ok(c) => c,
            Err(e) => {
                let r = RechazoPuerta::Red(format!(
                    "cuerpo ilegible (estado {estado}): {}",
                    e.without_url()
                ));
                envio.anotar(ResultadoLlamada::ErrorRed, r.to_string());
                return Err(r);
            }
        };
        envio.anotar(ResultadoLlamada::Respondida { estado }, String::new());
        Ok(RespuestaPuerta {
            estado,
            cuerpo,
            limites,
        })
    }
}

/// C3: un pedido admitido que todavía puede tener la reserva abierta o la
/// fila de cinta sin escribir. Si el futuro de `enviar` se destruye antes de
/// cerrarlos, `Drop` lo hace: la reserva como `SinRespuesta` (lo prudente:
/// pudo salir) y la fila como `Cancelada`.
struct EnvioAbierto<'a> {
    puerta: &'a BinanceGateway,
    pedido: &'a Pedido,
    con_simbolo: bool,
    coste: CosteBinance,
    reserva: Option<Reserva>,
    limites: Option<BinanceRateLimits>,
    anotado: bool,
}

impl EnvioAbierto<'_> {
    fn cerrar(&mut self, desenlace: Desenlace) {
        if let Some(reserva) = self.reserva.take() {
            let ahora = self.puerta.ahora_ms();
            self.puerta.presupuesto().cerrar(reserva, desenlace, ahora);
        }
    }

    fn anotar(&mut self, resultado: ResultadoLlamada, detalle: String) {
        if self.anotado {
            return;
        }
        self.anotado = true;
        self.puerta.anotar(
            self.pedido,
            self.con_simbolo,
            Some(self.coste),
            resultado,
            detalle,
            self.limites,
        );
    }
}

impl Drop for EnvioAbierto<'_> {
    fn drop(&mut self) {
        let fase = if self.reserva.is_some() {
            "antes de la respuesta"
        } else {
            "durante el cuerpo"
        };
        self.cerrar(Desenlace::SinRespuesta);
        self.anotar(
            ResultadoLlamada::Cancelada,
            format!("PUERTA_CANCELADA: futuro destruido {fase}"),
        );
    }
}
