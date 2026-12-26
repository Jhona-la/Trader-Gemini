use super::*;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const BASE: &str = "0d1c5e97dbdfc924792f90ab9b398415519b869d";
// Primer escritor multipaso, anterior al campo formato_fin en inicio.
const ARBOL_MULTIPASO_SIN_VERSION: &str = "b1ee639fbf15e301c26c8c57bff1274de79ab438";
// Escritor historico cuyo contrato emitia el fin sin conteos ni causa.
const ARBOL_FIN_CORTO: &str = "082de455332c703e33233905a32d9412c3e5e4eb";
const PERIODO_NS: u64 = Duration::from_millis(PERIODO_MS).as_nanos() as u64;
const MANIFIESTO: &str = include_str!("capital_unico.tsv");
const PREFIJO: &str = "[CARTERA] f1 ";
/// El bot lo escribe una vez, al ver el candado de parada. Desde ahí ya no lee precios: sólo cierra lo que tenga.
const APAGADO: &str = "[LOCK] apagado solicitado.";
/// Y esto, al acabar el bucle que lee los precios: después no puede entrar ninguno.
const FIN_DEL_BUCLE: &str = "✅ [UNIFIED CORE] Unified Event Loop safely terminated.";
/// Con el índice más viejo que esto el bot ya no da la cartera por completa (`ventana_frescura_ws`). Lo cuenta desde que
/// recibe el precio, con su reloj.
const INDICE_VIEJO_MS: u64 = 5_000;
/// Lo que puede tardar en salir el pulso después de su línea de la cartera. En la F1 del 25 de diciembre, 0 o 1.
const MISMO_SELLO_MS: u64 = 100;
const TIPOS: &[&str] = &[
    "pulso", "cuenta", "par", "srv", "cierre", "residuo", "libro", "drop",
];
const CLAVES_EVENTO: &[&str] = &["base", "pos", "enlace", "ingreso"];

type Registros = BTreeMap<(String, u64), String>;

/// De una línea de la cartera que viene del stream: su hora, la del último precio del índice, la era y el socket, y lo
/// que valían en USDT los demás activos de la cuenta.
#[derive(Clone, Copy)]
struct Vista {
    ts: u64,
    indice: u64,
    era: u64,
    socket: u64,
    otros: f64,
}

/// El bot acaba de leer la cuenta por REST, o lo ha intentado. Lo hace en cuanto le falta algo de ella, y los precios
/// del índice que trae le valen treinta segundos, no cinco.
fn es_rescate(texto: &str) -> bool {
    ["[CAPITAL]", "[CARTERA]"].iter().any(|m| texto.contains(m))
        && ["REST", "resinc"].iter().any(|m| texto.contains(m))
}

#[derive(Default)]
pub(super) struct Control {
    corrida: Option<String>,
    arbol: Option<String>,
    marca_fin: MarcaFin,
    fin_observado: bool,
    fin: Option<Fin>,
    ventanas: Registros,
    eventos: BTreeMap<u64, (String, String)>,
    danado: bool,
    ventanas_duplicadas: BTreeSet<(String, u64)>,
    eventos_duplicados: BTreeSet<u64>,
    fuera: u64,
    /// El último pulso visto cuando se pidió el apagado, y a qué hora se pidió.
    apagado: Option<(u64, u64)>,
    /// Cuándo acabó el bucle que lee los precios.
    fin_bucle: Option<u64>,
    /// La hora del primer pulso de después y lo que decía su línea de la cartera.
    apagando: Option<(u64, Vista)>,
    /// La última línea de la cartera.
    vista: Option<Vista>,
    /// Lo que valían los demás activos en la última de antes del apagado.
    otros_antes: f64,
    /// Si desde el último pulso de antes del apagado se ha leído la cuenta por REST.
    rescate: bool,
}

#[derive(Default)]
enum MarcaFin {
    #[default]
    Ausente,
    Multipaso,
    Invalida,
}

#[derive(Clone, Copy)]
struct Fin {
    ventanas: u64,
    eventos: u64,
    mono: u64,
    conteos: Option<(u64, u64)>,
    termina_en_lf: bool,
}

impl Fin {
    fn leer(c: &Campos<'_>, termina_en_lf: bool) -> Option<Self> {
        if entero(c, "descartes") != Some(0)
            || c.0.split_whitespace().any(|campo| {
                matches!(
                    campo,
                    "seq" | "ev" | "mono" | "descartes" | "fotos" | "lotes" | "causa"
                )
            })
        {
            return None;
        }
        let tiene_conteos =
            c.0.split_whitespace()
                .any(|campo| matches!(campo.split('=').next(), Some("fotos" | "lotes" | "causa")));
        let conteos = if tiene_conteos {
            if c.valor("causa") != Some("drenada") {
                return None;
            }
            Some((entero(c, "fotos")?, entero(c, "lotes")?))
        } else {
            None
        };
        Some(Self {
            ventanas: entero(c, "seq")?,
            eventos: entero(c, "ev")?,
            mono: entero(c, "mono")?,
            conteos,
            termina_en_lf,
        })
    }
}

#[derive(Default)]
pub(super) struct Evidencia {
    identidad: Option<(String, String)>,
    contratos: BTreeMap<String, Vec<(String, String)>>,
    identidad_invalida: bool,
    inducidas: BTreeSet<(String, u64, String)>,
    invalida: bool,
}

fn entero(c: &Campos<'_>, k: &str) -> Option<u64> {
    c.entero(k).flatten()
}

fn numero(c: &Campos<'_>, k: &str) -> Option<f64> {
    c.numero(k).flatten()
}

// mono ordena emisiones; origen_mono conserva el tiempo del hecho o la muestra.
fn mono_origen(c: &Campos<'_>) -> Option<u64> {
    let mono = entero(c, "mono")?;
    if c.0
        .split_whitespace()
        .any(|token| token.starts_with("origen_mono="))
    {
        entero(c, "origen_mono").filter(|t| *t < mono)
    } else {
        Some(mono)
    }
}

fn sha(s: &str) -> bool {
    s.len() == BASE.len()
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn identidad(c: &Campos<'_>) -> Option<(u64, u64, u64, u64)> {
    Some((
        entero(c, "era")?,
        entero(c, "socket")?,
        entero(c, "sesion")?,
        entero(c, "rev")?,
    ))
}

impl Evidencia {
    pub(super) fn leer(lector: impl BufRead) -> io::Result<Self> {
        let mut evidencia = Self::default();
        for linea in lector.split(b'\n') {
            let linea = linea?;
            let Ok(linea) = std::str::from_utf8(&linea) else {
                evidencia.identidad_invalida |= linea
                    .split(|b| b.is_ascii_whitespace())
                    .find(|campo| !campo.is_empty())
                    == Some(&b"arbol"[..]);
                evidencia.invalida = true;
                continue;
            };
            let mut campos = linea.split_ascii_whitespace();
            match campos.next() {
                None => continue,
                Some("arbol") => match (campos.next(), campos.next(), campos.next()) {
                    (Some(BASE), Some(arbol), None) if sha(arbol) => {
                        if let Some((_, previo)) = &evidencia.identidad {
                            evidencia.identidad_invalida |= previo != arbol;
                        } else {
                            evidencia.identidad = Some((BASE.into(), arbol.into()));
                            continue;
                        }
                    }
                    _ => evidencia.identidad_invalida = true,
                },
                Some("contrato") => {
                    if let (Some(ruta), Some(blob), Some(estado), None) =
                        (campos.next(), campos.next(), campos.next(), campos.next())
                    {
                        if sha(blob) && matches!(estado, "PASA" | "NO_PASA") {
                            let filas = evidencia.contratos.entry(ruta.into()).or_default();
                            evidencia.invalida |= !filas.is_empty();
                            filas.push((blob.into(), estado.into()));
                            continue;
                        }
                    }
                }
                Some("induccion") => {
                    if let (Some(corrida), Some(id), Some(tipo), None) =
                        (campos.next(), campos.next(), campos.next(), campos.next())
                    {
                        if let Ok(id) = id.parse() {
                            if matches!(tipo, "mercado" | "privado")
                                && evidencia
                                    .inducidas
                                    .insert((corrida.into(), id, tipo.into()))
                            {
                                continue;
                            }
                        }
                    }
                }
                _ => {}
            }
            evidencia.invalida = true;
        }
        Ok(evidencia)
    }

    fn identifica(&self, probado: Option<&str>) -> bool {
        !self.identidad_invalida
            && self
                .identidad
                .as_ref()
                .is_some_and(|(_, arbol)| Some(arbol.as_str()) == probado)
    }

    fn contratos(&self, arbol: Option<&str>, probado: Option<&str>) -> (Resultado, String) {
        let total = MANIFIESTO.lines().count();
        let nd = (
            Resultado::Nd,
            format!("recibidos={} esperados={total}", self.contratos.len()),
        );
        if !self.identifica(probado) || arbol.is_some_and(|arbol| Some(arbol) != probado) {
            return nd;
        }
        let mut cambios = 0;
        let mut rojos = 0;
        let mut faltan = 0;
        for (ruta, esperado) in MANIFIESTO.lines().filter_map(|l| l.split_once('\t')) {
            match self.contratos.get(ruta) {
                Some(filas) => {
                    cambios += usize::from(filas.iter().any(|(blob, _)| blob != esperado));
                    rojos += usize::from(filas.iter().any(|(_, estado)| estado != "PASA"));
                }
                None => faltan += 1,
            }
        }
        let resultado = if cambios != 0 || rojos != 0 {
            Resultado::NoPasa
        } else if arbol != probado || self.invalida || faltan != 0 || self.contratos.len() != total
        {
            Resultado::Nd
        } else {
            Resultado::Pasa
        };
        (
            resultado,
            format!("esperados={total} faltan={faltan} modificados={cambios} rojos={rojos}"),
        )
    }
}

const CLAVE_CORRIDA: &[u8] = b"corrida=";
const LARGO_CORRIDA: usize = (u128::BITS / 4) as usize;

fn corrida_legible(valor: &str) -> bool {
    valor.len() == LARGO_CORRIDA && u128::from_str_radix(valor, 16).is_ok()
}

struct IdentidadFin<'a> {
    activa: &'a str,
    token: [u8; CLAVE_CORRIDA.len() + LARGO_CORRIDA],
    largo: usize,
    utf8: [u8; 4],
    largo_utf8: usize,
    ajena: Option<bool>,
}

impl<'a> IdentidadFin<'a> {
    fn del_prefijo(activa: &'a str, bytes: &[u8]) -> Option<(Self, bool)> {
        let visible = match std::str::from_utf8(bytes) {
            Ok(texto) => texto,
            Err(error) => std::str::from_utf8(&bytes[..error.valid_up_to()]).ok()?,
        };
        let (texto, _) = prefijo_ts(visible);
        let registro = texto.strip_prefix(PREFIJO)?;
        let datos = if let Some(datos) = registro.strip_prefix("fin ") {
            // Recuperar tambien los bytes posteriores al primer error UTF-8.
            &bytes[visible.len() - datos.len()..]
        } else if registro == "fin" && visible.len() == bytes.len() {
            &b""[..]
        } else {
            return None;
        };
        let mut identidad = Self {
            activa,
            token: [0; CLAVE_CORRIDA.len() + LARGO_CORRIDA],
            largo: 0,
            utf8: [0; 4],
            largo_utf8: 0,
            ajena: None,
        };
        identidad.leer(datos);
        Some((identidad, registro == "fin"))
    }

    fn terminar_token(&mut self) {
        let token = &self.token[..self.largo.min(self.token.len())];
        if let Some(valor) = token.strip_prefix(CLAVE_CORRIDA) {
            self.ajena = Some(
                self.ajena.is_none()
                    && self.largo == self.token.len()
                    && std::str::from_utf8(valor)
                        .is_ok_and(|s| corrida_legible(s) && s != self.activa),
            );
        }
        self.largo = 0;
    }

    fn guardar_token(&mut self, bytes: &[u8]) {
        let inicio = self.largo.min(self.token.len());
        let n = bytes.len().min(self.token.len() - inicio);
        self.token[inicio..inicio + n].copy_from_slice(&bytes[..n]);
        // Un byte adicional invalida el token sin almacenarlo.
        self.largo = (self.largo + bytes.len()).min(self.token.len() + 1);
    }

    fn guardar_utf8_invalido(&mut self) {
        let bytes = self.utf8;
        self.guardar_token(&bytes[..self.largo_utf8]);
        self.largo_utf8 = 0;
    }

    fn leer(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            if self.ajena == Some(false) {
                break;
            }
            // Un inicio de caracter termina cualquier secuencia incompleta.
            if self.largo_utf8 != 0 && byte & 0xc0 != 0x80 {
                self.guardar_utf8_invalido();
            }
            if byte.is_ascii() {
                if char::from(byte).is_whitespace() {
                    self.terminar_token();
                } else {
                    self.guardar_token(&[byte]);
                }
                continue;
            }

            self.utf8[self.largo_utf8] = byte;
            self.largo_utf8 += 1;
            let bytes = self.utf8;
            match std::str::from_utf8(&bytes[..self.largo_utf8]) {
                Ok(texto) => {
                    // Campos::valor tambien admite separadores Unicode.
                    if texto.chars().all(char::is_whitespace) {
                        self.terminar_token();
                    } else {
                        self.guardar_token(texto.as_bytes());
                    }
                    self.largo_utf8 = 0;
                }
                Err(error) if error.error_len().is_some() => self.guardar_utf8_invalido(),
                Err(_) => {}
            }
        }
    }

    fn leer_resto(&mut self, lector: &mut impl BufRead) -> io::Result<()> {
        loop {
            let bloque = match lector.fill_buf() {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                resultado => resultado?,
            };
            if bloque.is_empty() {
                return Ok(());
            }
            if let Some(lf) = bloque.iter().position(|&b| b == b'\n') {
                self.leer(&bloque[..lf]);
                lector.consume(lf + 1);
                return Ok(());
            }
            self.leer(bloque);
            let consumidos = bloque.len();
            lector.consume(consumidos);
        }
    }

    fn es_ajena(mut self) -> bool {
        self.guardar_utf8_invalido();
        self.terminar_token();
        self.ajena == Some(true)
    }
}

impl Control {
    pub(super) fn observar_linea_corrupta(
        &mut self,
        bytes: &[u8],
        truncada: bool,
        lector: &mut impl BufRead,
    ) -> io::Result<()> {
        let mut fin = self
            .corrida
            .as_deref()
            .filter(|_| !self.fin_observado)
            .and_then(|activa| IdentidadFin::del_prefijo(activa, bytes));
        if truncada {
            // Si el bloque termina justo en "fin", el separador puede estar en la cola.
            if let Some((_, true)) = &fin {
                let siguiente = loop {
                    match lector.fill_buf() {
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        resultado => break resultado?.first().copied(),
                    }
                };
                if siguiente != Some(b' ') {
                    fin = None;
                }
            }
            if let Some((fin, _)) = &mut fin {
                fin.leer_resto(lector)?;
            } else {
                lector.skip_until(b'\n')?;
            }
        }
        if self.corrida.is_some() && !self.fin_observado {
            self.danado = true;
            // Sellar sin Fin: los bytes de una linea corrupta no aportan total.
            self.fin_observado = fin.is_some_and(|(fin, _)| !fin.es_ajena());
        }
        Ok(())
    }

    pub(super) fn observar(&mut self, texto: &str, ts: Option<u64>, termina_en_lf: bool) -> bool {
        let Some(registro) = texto.strip_prefix(PREFIJO) else {
            if let Some(datos) = texto.strip_prefix("DEMO_TEL event=CARTERA_UPDATE ") {
                let c = Campos(datos);
                let del_stream = c.valor("fuente") == Some("WS");
                self.rescate |= !del_stream;
                self.vista = (|| {
                    Some(Vista {
                        ts: entero(&c, "ts")?,
                        indice: entero(&c, "marca_idx_ms")?,
                        era: entero(&c, "era")?,
                        socket: entero(&c, "socket")?,
                        otros: numero(&c, "otros_usdt")?,
                    })
                })()
                .filter(|_| del_stream);
            } else if texto == FIN_DEL_BUCLE && self.corrida.is_some() {
                self.fin_bucle = self.fin_bucle.or(ts);
            } else if texto == APAGADO && self.corrida.is_some() {
                let pulsos = self.ventanas.keys().filter(|(tipo, _)| tipo == "pulso");
                let ultimo = pulsos.map(|(_, seq)| *seq).max().unwrap_or(0);
                // Sin hora no se sabe qué pasó antes y qué después, y el bot lo escribe una sola vez. Así no libra a nadie
                let pedido = ts.filter(|_| self.apagado.is_none());
                self.apagado = Some((ultimo, pedido.unwrap_or(u64::MAX)));
                self.otros_antes = self.vista.take().map_or(0.0, |v| v.otros);
            } else {
                self.rescate |= es_rescate(texto);
            }
            return false;
        };
        let (tipo, datos) = registro.split_once(' ').unwrap_or((registro, ""));
        let c = Campos(datos);
        let Some(corrida) = c.valor("corrida").filter(|s| corrida_legible(s)) else {
            self.fin_observado |= tipo == "fin" && self.corrida.is_some();
            self.danado = true;
            return true;
        };
        if tipo == "inicio" {
            if self.corrida.is_some()
                || entero(&c, "mono") != Some(0)
                || c.valor("base") != Some(BASE)
            {
                self.danado = true;
            } else {
                self.corrida = Some(corrida.into());
                self.arbol = c.valor("arbol").filter(|s| sha(s)).map(str::to_owned);
                let mut marcas = datos
                    .split_whitespace()
                    .filter(|campo| campo.split('=').next() == Some("formato_fin"));
                self.marca_fin = match (marcas.next(), marcas.next()) {
                    (None, None) => MarcaFin::Ausente,
                    (Some("formato_fin=multipaso"), None) => MarcaFin::Multipaso,
                    _ => MarcaFin::Invalida,
                };
            }
            return true;
        }
        if self.corrida.as_deref() != Some(corrida) || self.fin_observado {
            self.danado = true;
            return true;
        }
        if tipo == "fin" {
            self.fin_observado = true;
            self.fin = Fin::leer(&c, termina_en_lf);
        } else if TIPOS.contains(&tipo) {
            // Una retransmision nunca puede borrar una divergencia ya vista.
            if tipo == "par" && paridad(&c).is_some_and(|(_, _, dentro)| !dentro) {
                self.fuera += 1;
            }
            if let Some(seq) = entero(&c, "seq").filter(|n| *n > 0) {
                let clave = (tipo.into(), seq);
                if let std::collections::btree_map::Entry::Vacant(lugar) =
                    self.ventanas.entry(clave.clone())
                {
                    lugar.insert(datos.into());
                    if tipo == "pulso" && self.apagado.is_none() {
                        self.rescate = false;
                    } else if tipo == "pulso" && self.apagando.is_none() {
                        self.apagando = ts.zip(self.vista);
                    }
                } else {
                    self.ventanas_duplicadas.insert(clave);
                }
            } else {
                self.danado = true;
            }
        } else if CLAVES_EVENTO.contains(&tipo) {
            if let Some(id) = entero(&c, "ev").filter(|n| *n > 0) {
                if let std::collections::btree_map::Entry::Vacant(lugar) = self.eventos.entry(id) {
                    lugar.insert((tipo.into(), datos.into()));
                } else {
                    self.eventos_duplicados.insert(id);
                }
            } else {
                self.danado = true;
            }
        } else {
            self.danado = true;
        }
        true
    }

    /// El último pulso, si es el único que salió con el apagado ya pedido y le faltaba sólo el índice: vivo al pedirlo y
    /// caducado al salir el pulso, porque hacía más de cinco segundos que nadie leía precios. Lo dice el propio bot, que
    /// deja sin valor todo lo que no es USDT y antes sí lo tenía. No le faltaba nada más, porque lo habría pedido por
    /// REST. Y la cuenta, en el mismo socket antes y después. Que la cartera no esté completa entonces no dice nada de
    /// la corrida. Cualquier otra cosa es un fallo que hay que mirar.
    fn sale_apagando(&self, seq: u64) -> bool {
        let (Some(fin), Some((ultimo, pedido)), Some(bucle), Some((pulso, vista))) =
            (self.fin, self.apagado, self.fin_bucle, self.apagando)
        else {
            return false;
        };
        let caducado = |ahora: u64| vista.indice.saturating_add(INDICE_VIEJO_MS) < ahora;
        let misma_cuenta = |c: Campos<'_>| {
            entero(&c, "era") == Some(vista.era) && entero(&c, "socket") == Some(vista.socket)
        };
        fin.ventanas == seq
            && ultimo + 1 == seq
            && pedido <= bucle
            && bucle.saturating_add(INDICE_VIEJO_MS) < pulso
            && !caducado(pedido)
            && caducado(pulso)
            && (vista.ts..=vista.ts + MISMO_SELLO_MS).contains(&pulso)
            && self.otros_antes > 0.0
            && vista.otros == 0.0
            && !self.rescate
            && [ultimo, seq]
                .into_iter()
                .all(|n| self.ventana("cuenta", n).is_some_and(misma_cuenta))
    }

    fn ventana(&self, tipo: &str, seq: u64) -> Option<Campos<'_>> {
        let clave = (tipo.into(), seq);
        if self.ventanas_duplicadas.contains(&clave) {
            return None;
        }
        self.ventanas.get(&clave).map(|s| Campos(s))
    }

    fn exige_fin_multipaso(&self, evidencia: &Evidencia, probado: Option<&str>) -> Option<bool> {
        let arbol = self.arbol.as_deref();
        match self.marca_fin {
            MarcaFin::Multipaso => Some(true),
            MarcaFin::Ausente if arbol == Some(ARBOL_MULTIPASO_SIN_VERSION) => Some(true),
            MarcaFin::Ausente
                if arbol == Some(ARBOL_FIN_CORTO)
                    && arbol == probado
                    && evidencia.identifica(probado) =>
            {
                Some(false)
            }
            _ => None,
        }
    }

    fn fin_valido(&self, multipaso: bool) -> Option<Fin> {
        let fin = self.fin?;
        if (multipaso && (!fin.termina_en_lf || fin.conteos.is_none()))
            || self.ventanas.keys().any(|(_, seq)| *seq > fin.ventanas)
            || self.eventos.len() as u64 != fin.eventos
            || self
                .eventos
                .values()
                .any(|(_, datos)| entero(&Campos(datos), "mono").is_none_or(|mono| mono > fin.mono))
        {
            return None;
        }
        if let Some((fotos, lotes)) = fin.conteos {
            let cierres = self
                .ventanas
                .iter()
                .filter(|((tipo, _), datos)| {
                    tipo == "cierre" && Campos(datos).valor("causa") != Some("sin_foto")
                })
                .count() as u64;
            let ingresos = self
                .eventos
                .values()
                .filter(|(tipo, _)| tipo == "ingreso")
                .count() as u64;
            if fotos != cierres || lotes != ingresos {
                return None;
            }
        }
        let ultimo = if fin.ventanas == 0 {
            0
        } else {
            let datos = self.ventanas.get(&("pulso".into(), fin.ventanas))?;
            entero(&Campos(datos), "mono")?
        };
        if fin.mono.checked_sub(ultimo)? >= PERIODO_NS
            || self.ventanas.iter().any(|((tipo, _), datos)| {
                tipo == "pulso"
                    && entero(&Campos(datos), "mono").is_some_and(|mono| mono > fin.mono)
            })
        {
            return None;
        }
        Some(fin)
    }

    fn continuidad(&self, fin: Fin) -> Option<(u64, u64)> {
        if self.danado
            || !self.ventanas_duplicadas.is_empty()
            || !self.eventos_duplicados.is_empty()
            || fin.ventanas == 0
        {
            return None;
        }
        let mut ultimo = 0;
        let mut vistos = 0;
        for ((tipo, seq), datos) in &self.ventanas {
            if tipo != "pulso" {
                continue;
            }
            let mono = entero(&Campos(datos), "mono")?;
            let intervalo = mono.checked_sub(ultimo)?;
            if *seq != vistos + 1 || !(PERIODO_NS..2 * PERIODO_NS).contains(&intervalo) {
                return None;
            }
            ultimo = mono;
            vistos = *seq;
        }
        if vistos != fin.ventanas {
            return None;
        }
        let mut mono_anterior = 0;
        for (i, (id, (_, datos))) in (1..).zip(&self.eventos) {
            let c = Campos(datos);
            let mono = entero(&c, "mono")?;
            mono_origen(&c)?;
            if i != *id || mono < mono_anterior {
                return None;
            }
            mono_anterior = mono;
        }
        Some((fin.ventanas, fin.mono))
    }

    pub(super) fn resumir(&self, evidencia: &Evidencia, probado: Option<&str>, filas: &mut [Fila]) {
        for fila in filas.iter_mut().filter(|f| f.criterio != "A_CONF") {
            if fila.resultado == Resultado::Pasa {
                fila.resultado = Resultado::Nd;
            }
        }
        let mut filas = filas.iter_mut().filter(|fila| fila.criterio != "A_CONF");
        let (Some(ventanas), Some(par), Some(srv), Some(cierre), Some(incompleta), Some(contratos)) = (
            filas.next(),
            filas.next(),
            filas.next(),
            filas.next(),
            filas.next(),
            filas.next(),
        ) else {
            return;
        };
        (contratos.resultado, contratos.cifra) =
            evidencia.contratos(self.arbol.as_deref(), probado);
        contratos.nota =
            "Acta por ruta y blob del manifiesto, vinculada al arbol declarado en CLI y corrida";
        if self.corrida.is_none() {
            return;
        }
        ventanas.resultado = Resultado::Nd;
        par.resultado = if self.fuera == 0 {
            Resultado::Nd
        } else {
            Resultado::NoPasa
        };
        srv.resultado = Resultado::Nd;
        cierre.resultado = Resultado::Nd;
        incompleta.resultado = Resultado::Nd;
        ventanas.nota = "Inicio, fin, secuencias, reloj monotono y maniobras de la corrida";
        par.nota = "Divergencia prevalece sobre perdidas y duplicados";
        srv.nota = "Tasa y sesgo sobre ventanas, con cotas conservadoras si faltan triples";
        cierre.nota =
            "Origen de la misma corrida y generacion, con cobertura de flujos hasta el corte";
        incompleta.nota =
            "Solo se excluyen cortes inducidos acreditados dentro de su intervalo y el pulso que sale apagando";
        let fin = self
            .exige_fin_multipaso(evidencia, probado)
            .and_then(|multipaso| self.fin_valido(multipaso));
        let arbol = self.arbol.as_deref();
        let identidad_compatible = !evidencia.identidad_invalida
            && probado.is_none_or(|esperado| arbol == Some(esperado))
            && evidencia
                .identidad
                .as_ref()
                .is_none_or(|(_, declarado)| arbol == Some(declarado.as_str()));
        let continuidad = fin
            .filter(|_| identidad_compatible)
            .and_then(|fin| self.continuidad(fin));
        let total = fin.map(|fin| fin.ventanas);
        let acta_util = contratos.resultado == Resultado::Pasa;
        let (enlaces, enlaces_log_inconsistentes, inducciones_desajustadas) =
            self.enlaces(evidencia, acta_util);
        if inducciones_desajustadas && contratos.resultado == Resultado::Pasa {
            contratos.resultado = Resultado::Nd;
        }
        let induccion_util = acta_util && !inducciones_desajustadas;
        let enlaces_inconsistentes = enlaces_log_inconsistentes || inducciones_desajustadas;
        let inducida = !enlaces_inconsistentes && enlaces.iter().any(|e| e.inducida);
        let ciclo = continuidad.is_some_and(|(_, fin)| self.ciclo_posicion(fin));
        let continuas = continuidad.map(|(n, _)| n);
        ventanas.cifra = format!(
            "declaradas={} continuas={} ciclo={ciclo} induccion={inducida}",
            total.map_or_else(|| "N/D".into(), |n| n.to_string()),
            continuas.map_or_else(|| "N/D".into(), |n| n.to_string()),
        );
        ventanas.resultado = if total.is_some_and(|n| n < MIN_VENTANAS) {
            Resultado::NoPasa
        } else if ciclo && inducida {
            Resultado::Pasa
        } else {
            Resultado::Nd
        };

        let mut parejas = 0;
        let mut vistas_pulso = 0;
        let mut ausentes_par = 0;
        let mut muestras = Vec::new();
        let mut serv_sin_registro = false;
        let (origenes, origen_inconsistente) = self.origenes();
        let mut completas = 0;
        let mut imprecisas = 0;
        let mut mal_cierre = false;
        let mut ultimo_cierre = BTreeMap::new();
        let mut brutas = 0;
        let mut excluidas = 0;
        let mut incompletas_confirmadas = 0;
        let mut sin_episodio = false;
        for (tipo, seq) in self.ventanas.keys() {
            // Las filas anteriores al fin aportan evidencia independiente de sus limites.
            if tipo != "pulso" {
                continue;
            }
            let seq = *seq;
            let Some(pulso) = self.ventana("pulso", seq) else {
                continue;
            };
            let Some(mono) = entero(&pulso, "mono").filter(|m| *m > 0) else {
                continue;
            };
            vistas_pulso += 1;
            let estado = pulso.valor("estado").and_then(Estado::leer);
            let vinculada = self.ventana("cuenta", seq);
            let descartada = self.ventanas.contains_key(&("drop".into(), seq));
            if descartada || estado.is_none() {
                ausentes_par += 1;
                imprecisas += 1;
                sin_episodio = true;
                continue;
            }
            let mut eq_rest_par = None;
            match self.ventana("par", seq) {
                Some(p) if vinculo(vinculada.as_ref(), &p) => {
                    if let Some((ws, rest, _)) = paridad(&p) {
                        if vinculada.as_ref().and_then(|c| numero(c, "eq")) == Some(ws)
                            && estado == Some(Estado::Completa)
                        {
                            parejas += 1;
                            eq_rest_par = Some(rest);
                        } else {
                            ausentes_par += 1;
                        }
                    } else if !causa_nd(&p) {
                        ausentes_par += 1;
                    }
                }
                _ => ausentes_par += 1,
            }
            match self
                .ventana("srv", seq)
                .filter(|s| vinculo(vinculada.as_ref(), s))
            {
                Some(s) => match servidor(&s) {
                    Some((eq, delta, buffer, dentro))
                        if eq_rest_par.is_none_or(|par| par == eq) =>
                    {
                        muestras.push((delta, buffer, dentro));
                    }
                    Some(_) => {
                        ausentes_par += 1;
                        serv_sin_registro = true;
                    }
                    None if causa_nd(&s)
                        || (numero(&s, "rest").is_some() && s.valor("tol") == Some("N/D")) => {}
                    None => serv_sin_registro = true,
                },
                None => serv_sin_registro = true,
            }
            if estado == Some(Estado::Completa) {
                completas += 1;
                match self.cierre(seq, mono, vinculada.as_ref(), &origenes, &mut ultimo_cierre) {
                    Some(dentro) => mal_cierre |= !dentro,
                    None => imprecisas += 1,
                }
            } else {
                brutas += 1;
                let otra = pulso.valor("causa") == Some("otra");
                let con_corte = || {
                    enlaces
                        .iter()
                        .any(|e| e.inicio <= mono && mono < e.completo)
                };
                if otra && self.sale_apagando(seq) && !con_corte() {
                    excluidas += 1;
                } else if otra {
                    incompletas_confirmadas += 1;
                    sin_episodio = true;
                } else {
                    let mut activos = enlaces
                        .iter()
                        .filter(|e| e.inicio <= mono && mono < e.completo)
                        .peekable();
                    let hay_episodio = activos.peek().is_some();
                    if !hay_episodio && !enlaces_log_inconsistentes {
                        sin_episodio = true;
                        incompletas_confirmadas += u64::from(continuidad.is_some());
                    } else if induccion_util && activos.any(|e| !e.inducida) {
                        incompletas_confirmadas += 1;
                    } else if hay_episodio && !enlaces_inconsistentes && induccion_util {
                        excluidas += 1;
                    }
                }
            }
        }
        par.cifra = format!(
            "comparables={parejas} fuera={} pendientes={}",
            self.fuera,
            ausentes_par + total.map_or(0, |n| n.saturating_sub(vistas_pulso)),
        );
        if self.fuera == 0 && parejas > 0 && ausentes_par == 0 {
            par.resultado = Resultado::Pasa;
        }
        if let Some(total) = total {
            (srv.resultado, srv.cifra) = evaluar_servidor(total, muestras);
        } else {
            srv.cifra = format!("comparables={} total=N/D sin_cota=N/D", muestras.len());
        }
        cierre.cifra = format!("completas={completas} sin_cobertura_o_inconsistentes={imprecisas}");
        cierre.resultado = if mal_cierre {
            Resultado::NoPasa
        } else if completas > 0 && imprecisas == 0 && !origen_inconsistente {
            Resultado::Pasa
        } else {
            Resultado::Nd
        };
        let base = total.map(|n| n - excluidas);
        let incompletas = brutas - excluidas;
        let tardia = enlaces.iter().any(|e| {
            Duration::from_nanos(e.completo - e.reabierto)
                > execution_engine::resincronizar_cuenta::Pausa::MAXIMA
        });
        // La menor tasa posible se obtiene excluyendo toda INCOMPLETA no confirmada.
        let min_evaluables = total.map(|n| n - (brutas - incompletas_confirmadas));
        let tasa_mala = min_evaluables.is_some_and(|n| {
            n > 0
                && u128::from(incompletas_confirmadas) * PORCENTAJE
                    >= u128::from(n) * TOPE_INCOMPLETAS_PCT
        });
        let evaluables = base.map_or_else(|| "N/D".into(), |n| n.to_string());
        incompleta.cifra = format!(
            "incompletas={incompletas} evaluables={evaluables} excluidas={excluidas} confirmadas={incompletas_confirmadas} tardia={tardia}"
        );
        incompleta.resultado = if tardia || tasa_mala {
            Resultado::NoPasa
        } else if sin_episodio
            || enlaces_inconsistentes
            || !induccion_util
            || enlaces.is_empty()
            || base == Some(0)
        {
            Resultado::Nd
        } else {
            Resultado::Pasa
        };
        if serv_sin_registro && srv.resultado == Resultado::Pasa {
            srv.resultado = Resultado::Nd;
        }
        if continuidad.is_none() {
            for fila in [par, srv, cierre, incompleta] {
                if fila.resultado == Resultado::Pasa {
                    fila.resultado = Resultado::Nd;
                }
            }
        }
    }

    fn ciclo_posicion(&self, fin: u64) -> bool {
        let mut abiertos = BTreeSet::new();
        let mut ciclo = false;
        for (_, datos) in self.eventos.values().filter(|(tipo, _)| tipo == "pos") {
            let c = Campos(datos);
            let (Some(mono), Some(era), Some(socket), Some(sesion), Some(simbolo), Some(lado)) = (
                mono_origen(&c),
                entero(&c, "era"),
                entero(&c, "socket"),
                entero(&c, "sesion"),
                c.valor("simbolo"),
                c.valor("lado"),
            ) else {
                return false;
            };
            if mono == 0 || mono >= fin {
                return false;
            }
            let clave = (era, socket, sesion, simbolo, lado);
            match c.valor("accion") {
                Some("abre") if abiertos.insert(clave) => {}
                Some("cierra") if abiertos.remove(&clave) => ciclo = true,
                _ => return false,
            };
        }
        ciclo
    }

    fn enlaces(&self, evidencia: &Evidencia, acta_util: bool) -> (Vec<Episodio>, bool, bool) {
        let Some(corrida) = self.corrida.as_ref() else {
            return (Vec::new(), true, false);
        };
        let mut fases = BTreeMap::<u64, (String, [Option<MarcaEnlace>; 3])>::new();
        let mut ids_invalidos = BTreeSet::new();
        let mut inconsistente = false;
        for (ev, (_, datos)) in self.eventos.iter().filter(|(_, (t, _))| t == "enlace") {
            let c = Campos(datos);
            let Some(id) = entero(&c, "id") else {
                inconsistente = true;
                continue;
            };
            let Some((tipo, fase, sello)) = fase_enlace(&c) else {
                ids_invalidos.insert(id);
                continue;
            };
            let (inicial, sellos) = fases.entry(id).or_insert_with(|| (tipo.into(), [None; 3]));
            if self.eventos_duplicados.contains(ev)
                || inicial.as_str() != tipo
                || sellos[fase].replace(sello).is_some()
            {
                ids_invalidos.insert(id);
            }
        }
        inconsistente |= !ids_invalidos.is_empty();
        let mut episodios = Vec::new();
        for (id, (tipo, sellos)) in fases {
            if ids_invalidos.contains(&id) {
                continue;
            }
            let [Some((inicio, a)), Some((reabierto, b)), Some((completo, c))] = sellos else {
                inconsistente = true;
                continue;
            };
            let avance_valido = if tipo == "privado" {
                b.0 >= a.0 && b.1 >= a.1 && b > a
            } else {
                (a.0, a.1) == (b.0, b.1) && b.2 >= a.2
            };
            if inicio == 0 || reabierto < inicio || completo < reabierto || b != c || !avance_valido
            {
                inconsistente = true;
                continue;
            }
            episodios.push(Episodio {
                inicio,
                reabierto,
                completo,
                inducida: acta_util && evidencia.inducidas.contains(&(corrida.clone(), id, tipo)),
            });
        }
        let inducidas = evidencia.inducidas.len();
        let inducciones_desajustadas = episodios.iter().filter(|e| e.inducida).count() != inducidas;
        (episodios, inconsistente, inducciones_desajustadas)
    }

    fn origenes(&self) -> (BTreeMap<(u64, u64), u64>, bool) {
        let mut origenes = BTreeMap::new();
        let mut vistas = BTreeSet::new();
        let mut inconsistente = false;
        for (ev, (_, datos)) in self.eventos.iter().filter(|(_, (tipo, _))| tipo == "base") {
            let c = Campos(datos);
            let Some(clave) = entero(&c, "era").zip(entero(&c, "sesion")) else {
                inconsistente = true;
                continue;
            };
            if !vistas.insert(clave) || self.eventos_duplicados.contains(ev) {
                origenes.remove(&clave);
                inconsistente = true;
                continue;
            }
            let valida = (|| {
                let seq = entero(&c, "seq")?;
                let pulso = self.ventana("pulso", seq)?;
                let cuenta = self.ventana("cuenta", seq)?;
                Some(
                    entero(&pulso, "mono")? == mono_origen(&c)?
                        && pulso.valor("estado") == Some("COMPLETA")
                        && (entero(&cuenta, "era")?, entero(&cuenta, "sesion")?) == clave
                        && numero(&cuenta, "eq")? == numero(&c, "eq")?,
                )
            })();
            if valida == Some(true) {
                origenes.insert(clave, *ev);
            } else {
                inconsistente = true;
            }
        }
        (origenes, inconsistente)
    }

    fn cierre(
        &self,
        seq: u64,
        mono: u64,
        cuenta: Option<&Campos<'_>>,
        origenes: &BTreeMap<(u64, u64), u64>,
        pasos_previos: &mut BTreeMap<u64, u64>,
    ) -> Option<bool> {
        let fila = self.ventana("cierre", seq)?;
        if !vinculo(cuenta, &fila) || fila.valor("cobertura") != Some("completa") {
            return None;
        }
        let origen = entero(&fila, "origen")?;
        let c = cuenta?;
        let clave = (entero(c, "era")?, entero(c, "sesion")?);
        if origenes.get(&clave) != Some(&origen) {
            return None;
        }
        let (tipo, datos) = self.eventos.get(&origen)?;
        let base = Campos(datos);
        if tipo != "base"
            || mono_origen(&base)? > mono
            || entero(&base, "era") != cuenta.and_then(|c| entero(c, "era"))
            || entero(&base, "sesion") != cuenta.and_then(|c| entero(c, "sesion"))
        {
            return None;
        }
        let pasos = entero(&fila, "pasos")?;
        let prev = pasos_previos.entry(origen).or_default();
        if pasos < *prev || pasos > seq.checked_sub(entero(&base, "seq")?)? {
            return None;
        }
        *prev = pasos;
        let r = self.ventana("residuo", seq)?;
        if !vinculo(cuenta, &r) {
            return None;
        }
        let cota = r.positivo_o_cero("tol")?;
        let residuo = numero(&r, "r")?;
        let publicado = numero(&r, "pub")?;
        let eq0 = numero(&base, "eq")?;
        let eq = cuenta.and_then(|c| numero(c, "eq"))?;
        let contable = self.ventana("libro", seq)?;
        if !vinculo(cuenta, &contable) {
            return None;
        }
        let t = numero(&contable, "trading")?;
        let v = numero(&contable, "reval")?;
        let f = numero(&contable, "flujo")?;
        let recalculado = eq - eq0 - (t + v + f);
        if !cota.is_finite() || !recalculado.is_finite() {
            return None;
        }
        Some(
            (pasos != 0 || (cota == 0.0 && t == 0.0 && v == 0.0 && f == 0.0))
                && residuo.abs() <= cota
                && publicado == recalculado
                && publicado.abs() <= cota,
        )
    }
}

type MarcaEnlace = (u64, (u64, u64, u64));

fn fase_enlace<'a>(c: &Campos<'a>) -> Option<(&'a str, usize, MarcaEnlace)> {
    let tipo = c
        .valor("tipo")
        .filter(|s| matches!(*s, "privado" | "mercado"))?;
    let fase = match c.valor("fase")? {
        "corte" => 0,
        "reabre" => 1,
        "completa" => 2,
        _ => return None,
    };
    let mut v = c.valor("v")?.split('.');
    let version = (
        v.next()?.parse().ok()?,
        v.next()?.parse().ok()?,
        v.next()?.parse().ok()?,
    );
    (v.next().is_none()).then_some((tipo, fase, (mono_origen(c)?, version)))
}

struct Episodio {
    inicio: u64,
    reabierto: u64,
    completo: u64,
    inducida: bool,
}

fn vinculo(cuenta: Option<&Campos<'_>>, hermana: &Campos<'_>) -> bool {
    cuenta
        .and_then(identidad)
        .is_some_and(|(_, _, _, rev)| entero(hermana, "rev") == Some(rev))
}

fn causa_nd(c: &Campos<'_>) -> bool {
    ["ws", "rest", "tol", "m", "buf"]
        .iter()
        .all(|k| c.valor(k).is_none())
        && matches!(
            c.valor("causa"),
            Some(
                "sin_rest"
                    | "revision_distinta"
                    | "fuera_ventana"
                    | "sin_indice"
                    | "incompleta"
                    | "sin_cota"
            )
        )
}

fn paridad(c: &Campos<'_>) -> Option<(f64, f64, bool)> {
    let ws = numero(c, "ws")?;
    let rest = numero(c, "rest")?;
    let dif = ws - rest;
    let tol = c.positivo_o_cero("tol")?;
    dif.is_finite().then_some((ws, rest, dif.abs() <= tol))
}

fn servidor(c: &Campos<'_>) -> Option<(f64, f64, f64, bool)> {
    let eq = numero(c, "rest")?;
    let dif = eq - numero(c, "m")?;
    let buf = c.positivo_o_cero("buf")?;
    let tol = c.positivo_o_cero("tol")?;
    dif.is_finite().then_some((eq, dif, buf, dif.abs() <= tol))
}

fn evaluar_servidor(total: u64, datos: Vec<(f64, f64, bool)>) -> (Resultado, String) {
    let comparables = datos.len() as u64;
    let dentro = datos.iter().filter(|(_, _, dentro)| *dentro).count() as u64;
    let sin_cota = total - comparables;
    let meta = u128::from(total) * MIN_DENTRO_SRV_PCT;
    let piso = u128::from(dentro) * PORCENTAJE;
    let techo = u128::from(dentro + sin_cota) * PORCENTAJE;
    let mut deltas: Vec<_> = datos.iter().map(|(delta, _, _)| *delta).collect();
    deltas.sort_by(f64::total_cmp);
    let mediana = mediana_desplazada(&deltas, comparables, 0);
    let buffer = promedio_buffer(&datos, comparables);
    let buffer_min = promedio_buffer(&datos, total);
    // Insertar todos los faltantes antes o despues de las muestras conocidas
    // extrema los dos cuantiles centrales. Un indice exterior no tiene cota.
    let max_abs_mediana = mediana_desplazada(&deltas, total, sin_cota)
        .zip(mediana_desplazada(&deltas, total, 0))
        .map(|(min, max)| min.abs().max(max.abs()));
    let sesgo_pasa = max_abs_mediana.zip(buffer_min).is_some_and(|(m, b)| m < b);
    let sesgo_falla = sin_cota == 0 && mediana.zip(buffer).is_some_and(|(m, b)| m.abs() >= b);
    let resultado = if techo < meta || sesgo_falla {
        Resultado::NoPasa
    } else if piso >= meta && sesgo_pasa {
        Resultado::Pasa
    } else {
        Resultado::Nd
    };
    (
        resultado,
        format!(
            "dentro={dentro} comparables={comparables} total={total} sin_cota={sin_cota} mediana={} buffer={} cota_abs_mediana={} buffer_min={}",
            opcional(mediana), opcional(buffer), opcional(max_abs_mediana), opcional(buffer_min)
        ),
    )
}

fn mediana_desplazada(deltas: &[f64], total: u64, antes: u64) -> Option<f64> {
    let inferior = (total.checked_sub(1)? / 2).checked_sub(antes)?;
    let superior = (total / 2).checked_sub(antes)?;
    let a = *deltas.get(usize::try_from(inferior).ok()?)?;
    let b = *deltas.get(usize::try_from(superior).ok()?)?;
    Some(f64::midpoint(a, b))
}

fn promedio_buffer(datos: &[(f64, f64, bool)], denominador: u64) -> Option<f64> {
    if denominador == 0 {
        return None;
    }
    let media = datos
        .iter()
        .map(|(_, buf, _)| buf / denominador as f64)
        .sum::<f64>();
    media.is_finite().then_some(media)
}
