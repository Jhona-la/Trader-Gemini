// Ajusta un plazo de la cartera de seis con las filas ya seleccionadas.
// Llamar a `entrena` por separado para 12, 24 y 72 h y pasar los tres resultados a `escribe`.

use crate::seis_red::Redes;
use std::io::{self, Write};
use std::ops::Range;
use std::thread;

pub const MEDIDAS: usize = crate::cartera_seis::MEDIDAS;
pub const HOJA: u8 = 255;
const PLAZOS: [u32; 3] = [12, 24, 72];
pub const VUELTAS: usize = 300;
const PASO: f64 = 0.03;
const MINIMO: usize = 500;
const PROFUNDIDAD: usize = 5;
const HOJAS: usize = 31;
const CAJAS: usize = 255;
const MUESTRA: usize = 200_000;
// En 1.9 cambiaron a la vez el muestreo y el método de percentiles.
const ANTERIOR_A_1_9: bool = false;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nodo {
    pub medida: u8,
    pub corte: f32,
    pub valor: f32,
    pub menor: u16,
    pub mayor: u16,
}

#[derive(Debug, PartialEq)]
pub struct Modelo {
    /// Un coeficiente por medida, en el orden de x y al final la constante.
    pub lineal: [f64; MEDIDAS + 1],
    pub base: f64,
    /// Raíz en el índice cero. Las hojas ya llevan el factor 0,03.
    pub arboles: Vec<Vec<Nodo>>,
    /// Se entrenan aparte, con [`Redes::entrena`] y las mismas filas.
    pub redes: Option<Redes>,
}

/// Una fila por etiqueta finita, sin fechas ni cabecera. No modifica ni retiene las entradas.
pub fn entrena(x: &[f32], y: &[f32], hilos: usize) -> Result<Modelo, &'static str> {
    let n = y.len();
    if n == 0 || n > u32::MAX as usize || n.checked_mul(MEDIDAS) != Some(x.len()) {
        return Err("se necesitan entre 1 y u32::MAX filas de medidas y una etiqueta por fila");
    }
    if hilos == 0 {
        return Err("se necesita al menos un hilo");
    }
    if !y.iter().all(|v| v.is_finite()) {
        return Err("etiqueta no finita");
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err("medida no finita");
    }

    let base = suma_pares(y) / n as f64;
    let lineal = recta(x, y, base)?;
    let arboles = bosque(x, y, base, hilos.min(MEDIDAS))?;
    Ok(Modelo {
        lineal,
        base,
        arboles,
        redes: None,
    })
}

// Reducción por parejas, con ocho acumuladores en los bloques pequeños, como NumPy.
fn suma_pares<T: Copy>(datos: &[T]) -> f64
where
    f64: From<T>,
{
    let n = datos.len();
    if n > 128 {
        let (a, b) = datos.split_at(n / 2 / 8 * 8);
        return suma_pares(a) + suma_pares(b);
    }
    let mut s = [0.0_f64; 8];
    let (bloques, resto) = datos.as_chunks::<8>();
    for bloque in bloques {
        for (suma, &dato) in s.iter_mut().zip(bloque) {
            *suma += f64::from(dato);
        }
    }
    let mut total = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for &dato in resto {
        total += f64::from(dato);
    }
    total
}

fn recta(x: &[f32], y: &[f32], media_y: f64) -> Result<[f64; MEDIDAS + 1], &'static str> {
    let n = y.len() as f64;
    let mut medias = [0.0_f64; MEDIDAS];
    for fila in x.as_chunks::<MEDIDAS>().0 {
        for (m, &v) in medias.iter_mut().zip(fila) {
            *m += f64::from(v);
        }
    }
    for m in &mut medias {
        *m /= n;
    }

    // Sólo el triángulo inferior de Xc'Xc. Se centra una fila cada vez.
    let mut a = [[0.0_f64; MEDIDAS]; MEDIDAS];
    let mut b = [0.0_f64; MEDIDAS + 1];
    let mut z = [0.0_f64; MEDIDAS];
    for (fila, &etiqueta) in x.as_chunks::<MEDIDAS>().0.iter().zip(y) {
        let t = f64::from(etiqueta) - media_y;
        for j in 0..MEDIDAS {
            let v = f64::from(fila[j]) - medias[j];
            z[j] = v;
            b[j] += v * t;
            for (celda, &u) in a[j][..=j].iter_mut().zip(&z[..=j]) {
                *celda += v * u;
            }
        }
    }

    // Cholesky en el sitio y sustitución hacia delante para L w = Xc'yc.
    for i in 0..MEDIDAS {
        a[i][i] += 0.05 * n;
        for j in 0..=i {
            let mut v = a[i][j];
            for (p, q) in a[i][..j].iter().zip(&a[j][..j]) {
                v -= p * q;
            }
            if i == j {
                if !v.is_finite() || v <= 0.0 {
                    return Err("pivote inválido en Cholesky");
                }
                a[i][i] = v.sqrt();
            } else {
                a[i][j] = v / a[j][j];
            }
        }
        let mut v = b[i];
        for j in 0..i {
            v -= a[i][j] * b[j];
        }
        b[i] = v / a[i][i];
    }
    for i in (0..MEDIDAS).rev() {
        let mut v = b[i];
        for j in i + 1..MEDIDAS {
            v -= a[j][i] * b[j];
        }
        b[i] = v / a[i][i];
    }
    b[MEDIDAS] = media_y - medias.iter().zip(&b).map(|(m, p)| m * p).sum::<f64>();
    if !b.iter().all(|v| v.is_finite()) {
        return Err("recta no finita");
    }
    Ok(b)
}

// MT19937 de RandomState, sólo para sortear las filas de los percentiles.
struct Azar {
    estado: [u32; 624],
    siguiente: usize,
}

impl Azar {
    fn nuevo(semilla: u32) -> Self {
        let mut estado = [0; 624];
        estado[0] = semilla;
        for i in 1..624 {
            let a = estado[i - 1];
            estado[i] = (a ^ (a >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(i as u32);
        }
        Self {
            estado,
            siguiente: 624,
        }
    }

    fn entero(&mut self) -> u32 {
        if self.siguiente == 624 {
            for i in 0..624 {
                let par =
                    (self.estado[i] & 0x8000_0000) | (self.estado[(i + 1) % 624] & 0x7fff_ffff);
                let ajuste = if par & 1 == 0 { 0 } else { 0x9908_b0df };
                self.estado[i] = self.estado[(i + 397) % 624] ^ (par >> 1) ^ ajuste;
            }
            self.siguiente = 0;
        }
        let mut v = self.estado[self.siguiente];
        self.siguiente += 1;
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c_5680;
        v ^= (v << 15) & 0xefc6_0000;
        v ^ (v >> 18)
    }

    fn hasta(&mut self, maximo: u32) -> u32 {
        if maximo == 0 {
            return 0;
        }
        let mascara = u32::MAX >> maximo.leading_zeros();
        loop {
            let v = self.entero() & mascara;
            if v <= maximo {
                return v;
            }
        }
    }
}

fn muestra(n: u32) -> Vec<u32> {
    if n as usize <= MUESTRA {
        return (0..n).collect();
    }
    // El estimador obtiene la semilla del discretizador antes de construirlo.
    let semilla = Azar::nuevo(7).hasta(u32::MAX - 1);
    let mut azar = Azar::nuevo(semilla);
    if ANTERIOR_A_1_9 {
        let mut indices: Vec<_> = (0..n).collect();
        for i in (1..n).rev() {
            indices.swap(i as usize, azar.hasta(i) as usize);
        }
        indices.truncate(MUESTRA);
        indices
    } else {
        (0..MUESTRA).map(|_| azar.hasta(n - 1)).collect()
    }
}

// Equivale a nextafter hacia -infinito sólo si la conversión redondeó hacia arriba.
fn corte32(t: f64) -> f32 {
    let z = t as f32;
    if f64::from(z) <= t {
        z
    } else if z == 0.0 {
        f32::from_bits(0x8000_0001)
    } else if z > 0.0 {
        f32::from_bits(z.to_bits() - 1)
    } else {
        f32::from_bits(z.to_bits() + 1)
    }
}

fn cortes(x: &[f32], j: usize, muestra: &[u32]) -> Vec<f32> {
    // Se ordenan índices, nunca se reúne una columna de x en otro vector de reales.
    let dato = |i: u32| x[i as usize * MEDIDAS + j];
    let mut orden = muestra.to_vec();
    orden.sort_unstable_by(|&a, &b| dato(a).total_cmp(&dato(b)));
    let en = |k: usize| f64::from(dato(orden[k]));
    let mut distintos = Vec::with_capacity(CAJAS + 1);
    for &i in &orden {
        let v = f64::from(dato(i));
        if distintos.last() != Some(&v) {
            distintos.push(v);
            if distintos.len() > CAJAS {
                break;
            }
        }
    }
    if distintos.len() <= CAJAS {
        return distintos
            .windows(2)
            .map(|p| corte32((p[0] + p[1]) * 0.5))
            .collect();
    }

    let m = orden.len() as f64;
    let mut limites = Vec::with_capacity(CAJAS - 1);
    for k in 1..CAJAS {
        // Mismo orden de operaciones que linspace(0, 100, 256) y percentile.
        let q = (k as f64 * (100.0 / CAJAS as f64)) / 100.0;
        let t = if ANTERIOR_A_1_9 {
            let r = (m - 1.0) * q;
            (en(r.floor() as usize) + en(r.ceil() as usize)) * 0.5
        } else {
            let r = m * q;
            let i = r.floor() as usize;
            if r == i as f64 {
                (en(i - 1) + en(i)) * 0.5
            } else {
                en(i)
            }
        };
        if ANTERIOR_A_1_9 || limites.last() != Some(&t) {
            limites.push(t);
        }
    }
    limites.into_iter().map(corte32).collect()
}

fn por_medida<T: Send>(salida: &mut [T], hilos: usize, f: impl Fn(usize, &mut T) + Sync) {
    let trabaja = |desde: usize, bloque: &mut [T]| {
        for (j, elemento) in bloque.iter_mut().enumerate() {
            f(desde + j, elemento);
        }
    };
    if hilos == 1 {
        trabaja(0, salida);
        return;
    }
    let ancho = salida.len().div_ceil(hilos);
    let (primero, resto) = salida.split_at_mut(ancho);
    thread::scope(|ambito| {
        for (k, bloque) in resto.chunks_mut(ancho).enumerate() {
            let trabajo = &trabaja;
            ambito.spawn(move || trabajo((k + 1) * ancho, bloque));
        }
        trabaja(0, primero);
    });
}

#[derive(Default)]
struct Columna {
    cortes: Vec<f32>,
    cajas: Vec<u8>,
}

fn discretiza(x: &[f32], n: usize, hilos: usize) -> Vec<Columna> {
    let indices = muestra(n as u32);
    let mut columnas: Vec<_> = (0..MEDIDAS).map(|_| Columna::default()).collect();
    por_medida(&mut columnas, hilos, |j, columna| {
        let limites = cortes(x, j, &indices);
        // Para una entrada f32, v <= corte32(t) equivale exactamente a f64(v) <= t.
        columna.cajas = x
            .as_chunks::<MEDIDAS>()
            .0
            .iter()
            .map(|fila| limites.partition_point(|&c| c < fila[j]) as u8)
            .collect();
        columna.cortes = limites;
    });
    columnas
}

#[derive(Clone, Copy, Default)]
struct Fila {
    indice: u32,
    gradiente: f32,
}

// La última posición, reservada para ausentes en sklearn, siempre queda en cero.
#[derive(Clone)]
struct Histograma {
    cuenta: [u32; CAJAS + 1],
    suma: [f64; CAJAS + 1],
}

impl Histograma {
    #[inline]
    fn agrega(&mut self, caja: u8, gradiente: f32) {
        let k = usize::from(caja);
        self.cuenta[k] += 1;
        self.suma[k] += f64::from(gradiente);
    }

    fn resta(&mut self, otro: &Self) {
        for k in 0..CAJAS {
            self.cuenta[k] -= otro.cuenta[k];
            self.suma[k] -= otro.suma[k];
        }
    }
}

fn histogramas(columnas: &[Columna], filas: &[Fila], hilos: usize) -> Vec<Histograma> {
    let vacio = Histograma {
        cuenta: [0; CAJAS + 1],
        suma: [0.0; CAJAS + 1],
    };
    let mut salida = vec![vacio; MEDIDAS];
    // En nodos pequeños crear hilos cuesta más que contar directamente.
    let hilos = if filas.len() < 4096 { 1 } else { hilos };
    por_medida(&mut salida, hilos, |j, h| {
        let columna = &columnas[j];
        if j != 0 && columna.cortes.is_empty() {
            return;
        }
        if filas.len() == columna.cajas.len() {
            // La raíz arranca siempre en orden original.
            for (&caja, fila) in columna.cajas.iter().zip(filas) {
                h.agrega(caja, fila.gradiente);
            }
        } else {
            for fila in filas {
                h.agrega(columna.cajas[fila.indice as usize], fila.gradiente);
            }
        }
    });
    salida
}

fn valor(g: f64, n: usize) -> f64 {
    -g / (n as f64 + 10.0 + 1e-15)
}

struct Rama {
    filas: Range<usize>,
    nivel: usize,
    gradiente: f64,
    valor: f64,
    // Medida, caja y posición del hijo izquierdo. El derecho viene justo detrás.
    hijos: Option<(usize, u8, usize)>,
}

impl Rama {
    fn nueva(filas: Range<usize>, nivel: usize, gradiente: f64) -> Self {
        let valor = if nivel == 0 {
            0.0
        } else {
            valor(gradiente, filas.len())
        };
        Self {
            filas,
            nivel,
            gradiente,
            valor,
            hijos: None,
        }
    }

    fn divisible(&self) -> bool {
        self.nivel < PROFUNDIDAD && self.filas.len() >= 2 * MINIMO
    }
}

#[derive(Default)]
struct Corte {
    ganancia: f64,
    medida: usize,
    caja: u8,
    cuantos: usize,
    gradiente: f64,
}

fn mejor_corte(rama: &Rama, columnas: &[Columna], hist: &[Histograma]) -> Option<Corte> {
    let n = rama.filas.len();
    let perdida = rama.gradiente * rama.valor;
    let mut mejor = Corte::default();
    for (j, (columna, h)) in columnas.iter().zip(hist).enumerate() {
        let (mut ni, mut gi) = (0_usize, 0.0);
        for k in 0..columna.cortes.len() {
            ni += h.cuenta[k] as usize;
            gi += h.suma[k];
            let nd = n - ni;
            if ni < MINIMO {
                continue;
            }
            if nd < MINIMO {
                break;
            }
            let gd = rama.gradiente - gi;
            let ganancia = perdida - gi * valor(gi, ni) - gd * valor(gd, nd);
            // Estricto y en orden de medida y caja. Un empate conserva el primero.
            if ganancia > mejor.ganancia {
                mejor = Corte {
                    ganancia,
                    medida: j,
                    caja: k as u8,
                    cuantos: ni,
                    gradiente: gi,
                };
            }
        }
    }
    (mejor.ganancia > 0.0).then_some(mejor)
}

struct Pendiente {
    rama: usize,
    corte: Corte,
    hist: Vec<Histograma>,
}

// Mismas comparaciones que heapq con prioridad por ganancia, incluidos los empates.
fn sube(cola: &mut [Pendiente], mut i: usize) {
    while i > 0 {
        let padre = (i - 1) / 2;
        if cola[i].corte.ganancia <= cola[padre].corte.ganancia {
            break;
        }
        cola.swap(i, padre);
        i = padre;
    }
}

fn ofrece(
    cola: &mut Vec<Pendiente>,
    ramas: &[Rama],
    i: usize,
    columnas: &[Columna],
    hist: Vec<Histograma>,
) {
    if ramas[i].divisible() {
        if let Some(corte) = mejor_corte(&ramas[i], columnas, &hist) {
            let posicion = cola.len();
            cola.push(Pendiente {
                rama: i,
                corte,
                hist,
            });
            sube(cola, posicion);
        }
    }
}

fn extrae(cola: &mut Vec<Pendiente>) -> Pendiente {
    let primero = cola.swap_remove(0);
    let mut i = 0;
    while 2 * i + 1 < cola.len() {
        let mut hijo = 2 * i + 1;
        if hijo + 1 < cola.len() && cola[hijo + 1].corte.ganancia >= cola[hijo].corte.ganancia {
            hijo += 1;
        }
        cola.swap(i, hijo);
        i = hijo;
    }
    sube(cola, i);
    primero
}

// Partición estable. A la izquierda se escribe detrás del cursor de lectura.
fn separa(filas: &mut [Fila], auxiliar: &mut [Fila], cajas: &[u8], corte: &Corte) {
    let (mut ni, mut nd) = (0, 0);
    for i in 0..filas.len() {
        let fila = filas[i];
        if cajas[fila.indice as usize] <= corte.caja {
            filas[ni] = fila;
            ni += 1;
        } else {
            auxiliar[nd] = fila;
            nd += 1;
        }
    }
    debug_assert_eq!(ni, corte.cuantos);
    filas[ni..].copy_from_slice(&auxiliar[..nd]);
}

fn crece(
    columnas: &[Columna],
    filas: &mut [Fila],
    auxiliar: &mut [Fila],
    hilos: usize,
) -> Vec<Rama> {
    let mut ramas = Vec::with_capacity(2 * HOJAS - 1);
    let mut cola = Vec::new();
    let raiz = histogramas(columnas, filas, hilos);
    ramas.push(Rama::nueva(0..filas.len(), 0, suma_pares(&raiz[0].suma)));
    ofrece(&mut cola, &ramas, 0, columnas, raiz);

    while !cola.is_empty() {
        let Pendiente {
            rama,
            corte,
            mut hist,
        } = extrae(&mut cola);
        let tramo = ramas[rama].filas.clone();
        let medio = tramo.start + corte.cuantos;
        let nivel = ramas[rama].nivel + 1;
        let gd = ramas[rama].gradiente - corte.gradiente;
        separa(
            &mut filas[tramo.clone()],
            auxiliar,
            &columnas[corte.medida].cajas,
            &corte,
        );

        let izq = ramas.len();
        let der = izq + 1;
        ramas[rama].hijos = Some((corte.medida, corte.caja, izq));
        ramas.push(Rama::nueva(tramo.start..medio, nivel, corte.gradiente));
        ramas.push(Rama::nueva(medio..tramo.end, nivel, gd));
        if ramas.len() == 2 * HOJAS - 1 {
            break;
        }
        if !ramas[izq].divisible() && !ramas[der].divisible() {
            continue;
        }

        // Con igual tamaño se cuenta el derecho. El padre se reutiliza para el grande.
        let cuenta_izq = ramas[izq].filas.len() < ramas[der].filas.len();
        let chico = if cuenta_izq { izq } else { der };
        let pequeno = histogramas(columnas, &filas[ramas[chico].filas.clone()], hilos);
        for (padre, hijo) in hist.iter_mut().zip(&pequeno) {
            padre.resta(hijo);
        }
        let (hi, hd) = if cuenta_izq {
            (pequeno, hist)
        } else {
            (hist, pequeno)
        };
        ofrece(&mut cola, &ramas, izq, columnas, hi);
        ofrece(&mut cola, &ramas, der, columnas, hd);
    }
    ramas
}

// El predictor de sklearn numera en preorden, aunque aprende por ganancia.
fn termina(
    i: usize,
    ramas: &[Rama],
    columnas: &[Columna],
    filas: &[Fila],
    prediccion: &mut [f64],
    salida: &mut Vec<Nodo>,
) -> Result<u16, &'static str> {
    let rama = &ramas[i];
    let posicion = salida.len();
    let v = if rama.hijos.is_none() {
        PASO * rama.valor
    } else {
        rama.valor
    };
    let valor = v as f32;
    if !valor.is_finite() {
        return Err("valor de nodo fuera de f32");
    }
    salida.push(Nodo {
        medida: HOJA,
        corte: 0.0,
        valor,
        menor: 0,
        mayor: 0,
    });
    if let Some((j, caja, izq)) = rama.hijos {
        let menor = termina(izq, ramas, columnas, filas, prediccion, salida)?;
        let mayor = termina(izq + 1, ramas, columnas, filas, prediccion, salida)?;
        let corte = columnas[j].cortes[usize::from(caja)];
        salida[posicion] = Nodo {
            medida: j as u8,
            corte,
            valor,
            menor,
            mayor,
        };
    } else {
        // Para el siguiente árbol se usa el incremento original, antes de redondear a f32.
        for fila in &filas[rama.filas.clone()] {
            prediccion[fila.indice as usize] += v;
        }
    }
    Ok(posicion as u16)
}

fn bosque(x: &[f32], y: &[f32], base: f64, hilos: usize) -> Result<Vec<Vec<Nodo>>, &'static str> {
    let n = y.len();
    let columnas = discretiza(x, n, hilos);
    let mut prediccion = vec![base; n];
    let mut filas = vec![Fila::default(); n];
    let mut auxiliar = vec![Fila::default(); n];
    let mut arboles = Vec::with_capacity(VUELTAS);
    for _ in 0..VUELTAS {
        for (i, fila) in filas.iter_mut().enumerate() {
            let gradiente = (prediccion[i] - f64::from(y[i])) as f32;
            if !gradiente.is_finite() {
                return Err("gradiente fuera de f32");
            }
            *fila = Fila {
                indice: i as u32,
                gradiente,
            };
        }
        let ramas = crece(&columnas, &mut filas, &mut auxiliar, hilos);
        let mut arbol = Vec::with_capacity(ramas.len());
        termina(0, &ramas, &columnas, &filas, &mut prediccion, &mut arbol)?;
        arboles.push(arbol);
    }
    Ok(arboles)
}

/// Escribe el archivo completo, SEIS1 o SEIS2 si hay redes, en un archivo abierto o en un búfer, en orden
/// 12, 24 y 72 h.
/// Valida y arma todos los bytes antes de la primera escritura al destino.
pub fn escribe(mut destino: impl Write, plazos: [&Modelo; 3]) -> io::Result<()> {
    let invalido = || io::Error::new(io::ErrorKind::InvalidInput, "modelo incompatible con SEIS");
    let mut datos = Vec::new();
    // con redes en los tres plazos es SEIS2; en unos sí y en otros no, un error
    datos.extend_from_slice(match plazos.map(|m| m.redes.is_some()) {
        [true, true, true] => b"SEIS2\0\0\0",
        [false, false, false] => b"SEIS1\0\0\0",
        _ => return Err(invalido()),
    });
    datos.extend_from_slice(&(MEDIDAS as u32).to_le_bytes());
    datos.extend_from_slice(&100_u32.to_le_bytes());
    for (&horas, modelo) in PLAZOS.iter().zip(plazos) {
        if modelo.arboles.len() != VUELTAS
            || !modelo.base.is_finite()
            || !modelo.lineal.iter().all(|v| v.is_finite())
        {
            return Err(invalido());
        }
        datos.extend_from_slice(&horas.to_le_bytes());
        for v in &modelo.lineal {
            datos.extend_from_slice(&v.to_le_bytes());
        }
        datos.extend_from_slice(&modelo.base.to_le_bytes());
        datos.extend_from_slice(&(VUELTAS as u32).to_le_bytes());
        for arbol in &modelo.arboles {
            let n = arbol.len();
            if n == 0 || n > 2 * HOJAS - 1 {
                return Err(invalido());
            }
            datos.extend_from_slice(&(n as u32).to_le_bytes());
            for (i, nodo) in arbol.iter().enumerate() {
                let hijo = |h: u16| (i + 1..n).contains(&usize::from(h));
                let valido = nodo.medida == HOJA
                    || (usize::from(nodo.medida) < MEDIDAS && hijo(nodo.menor) && hijo(nodo.mayor));
                if !valido || !nodo.corte.is_finite() || !nodo.valor.is_finite() {
                    return Err(invalido());
                }
                datos.extend_from_slice(&[nodo.medida, 0, 0, 0]);
                datos.extend_from_slice(&nodo.corte.to_le_bytes());
                datos.extend_from_slice(&nodo.valor.to_le_bytes());
                datos.extend_from_slice(&nodo.menor.to_le_bytes());
                datos.extend_from_slice(&nodo.mayor.to_le_bytes());
            }
        }
        if let Some(redes) = &modelo.redes {
            redes.escribe(&mut datos);
        }
    }
    destino.write_all(&datos)
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::io::Read;

    #[test]
    fn recta_de_tres_medidas_a_mano() {
        // Medias (1,2,3) y 10. Xc'Xc = 4I, Xc'yc = (8,-12,16), alfa = 1/5.
        let mut x = [0.0_f32; 4 * MEDIDAS];
        let tres = [[2., 3., 4.], [2., 1., 2.], [0., 3., 2.], [0., 1., 4.]];
        for (fila, valores) in x.as_chunks_mut::<MEDIDAS>().0.iter_mut().zip(tres) {
            fila[..3].copy_from_slice(&valores);
        }
        let y = [13., 11., 1., 15.];
        let modelo = entrena(&x, &y, 1).unwrap();
        let b = modelo.lineal;
        for (j, numerador) in [(0, 40.), (1, -60.), (2, 80.), (MEDIDAS, 50.)] {
            assert!((b[j] - numerador / 21.0).abs() < 1e-12);
        }
        assert!(b[3..MEDIDAS].iter().all(|&v| v == 0.0));
        assert_eq!(modelo.base, 10.0);
    }

    fn escalon(izquierda: usize, derecha: usize) -> Modelo {
        let n = izquierda + derecha;
        let mut x = vec![0.0; n * MEDIDAS];
        let mut y = vec![-1.0; n];
        for i in izquierda..n {
            x[i * MEDIDAS + 17] = 2.0;
            y[i] = 1.0;
        }
        entrena(&x, &y, 1).unwrap()
    }

    #[test]
    fn corte_evidente_y_dos_hojas_de_500() {
        let m = escalon(500, 500);
        assert_eq!(m.base, 0.0);
        assert_eq!(m.arboles.len(), 300);
        let a = &m.arboles[0];
        assert_eq!(a.len(), 3);
        assert_eq!(
            a[0],
            Nodo {
                medida: 17,
                corte: 1.0,
                valor: 0.0,
                menor: 1,
                mayor: 2
            }
        );
        assert_eq!((a[1].medida, a[2].medida), (255, 255));
        let incremento = (0.03_f64 * (500.0 / 510.0)) as f32;
        assert_eq!((a[1].valor, a[2].valor), (-incremento, incremento));
        assert!(a[2].valor > m.arboles[1][2].valor);
    }

    #[test]
    fn no_permite_499_a_ningun_lado() {
        for n in [499, 501] {
            let m = escalon(n, 1000 - n);
            assert!(m
                .arboles
                .iter()
                .all(|a| { a.len() == 1 && a[0].medida == HOJA && a[0].valor == 0.0 }));
        }
    }

    #[test]
    fn uno_cuatro_y_ocho_hilos_dan_los_mismos_bytes() {
        let n = 4096;
        let mut x = vec![0.0; n * MEDIDAS];
        let mut y = Vec::with_capacity(n);
        for (i, fila) in x.as_chunks_mut::<MEDIDAS>().0.iter_mut().enumerate() {
            let grupo = ((5 * i) % 8) as f32;
            fila[3] = grupo;
            fila[44] = grupo; // Empate entre dos bloques de trabajo.
            fila[26] = (i % 37) as f32;
            y.push(grupo - 3.5 + (i % 13) as f32 * 0.001);
        }
        let uno = entrena(&x, &y, 1).unwrap();
        assert_eq!(uno.arboles[0][0].medida, 3);
        assert!(uno.arboles[0].len() > 3);
        let mut referencia = Vec::new();
        escribe(&mut referencia, [&uno; 3]).unwrap();
        for hilos in [4, 8] {
            let paralelo = entrena(&x, &y, hilos).unwrap();
            let mut bytes = Vec::new();
            escribe(&mut bytes, [&paralelo; 3]).unwrap();
            assert!(referencia == bytes, "cambió algún bit con {} hilos", hilos);
        }
    }

    #[test]
    fn treinta_y_una_hojas_y_cinco_niveles() {
        // Cinco bits independientes. Hay 32 grupos de 500 y todos los cortes aportan.
        let n = 32 * 500;
        let mut x = vec![0.0; n * MEDIDAS];
        let mut filas = Vec::with_capacity(n);
        for (i, fila) in x.as_chunks_mut::<MEDIDAS>().0.iter_mut().enumerate() {
            let mut gradiente = 0.0;
            for (j, v) in fila[..5].iter_mut().enumerate() {
                *v = ((i >> j) & 1) as f32;
                gradiente += 2.0 * *v - 1.0;
            }
            filas.push(Fila {
                indice: i as u32,
                gradiente,
            });
        }
        let columnas = discretiza(&x, n, 1);
        let mut auxiliar = vec![Fila::default(); n];
        let ramas = crece(&columnas, &mut filas, &mut auxiliar, 8);
        assert_eq!(ramas.len(), 61);
        assert_eq!(ramas.iter().filter(|r| r.hijos.is_none()).count(), 31);
        assert_eq!(ramas.iter().map(|r| r.nivel).max(), Some(5));
        assert!(ramas.iter().all(|r| r.filas.len() >= 500));
        let mut prediccion = vec![0.0; n];
        let mut arbol = Vec::new();
        termina(0, &ramas, &columnas, &filas, &mut prediccion, &mut arbol).unwrap();
        assert_eq!(arbol[0].medida, 0);
        assert_eq!(arbol[0].menor, 1);
        assert!(arbol[0].mayor > 2);
        for (i, fila) in x.as_chunks::<MEDIDAS>().0.iter().enumerate() {
            let mut nodo = arbol[0];
            while nodo.medida != HOJA {
                let va = fila[usize::from(nodo.medida)] <= nodo.corte;
                nodo = arbol[usize::from(if va { nodo.menor } else { nodo.mayor })];
            }
            assert_eq!(nodo.valor, prediccion[i] as f32);
        }
    }

    // Lector de prueba independiente. Usa las anchuras y el orden de Seis::lee.
    fn trae<const N: usize>(entrada: &mut &[u8]) -> [u8; N] {
        let mut bytes = [0; N];
        entrada.read_exact(&mut bytes).unwrap();
        bytes
    }

    fn lee_plazo(entrada: &mut &[u8], horas: u32) -> Modelo {
        assert_eq!(u32::from_le_bytes(trae(entrada)), horas);
        let lineal: [f64; MEDIDAS + 1] = std::array::from_fn(|_| f64::from_le_bytes(trae(entrada)));
        let base = f64::from_le_bytes(trae(entrada));
        let cuantos = u32::from_le_bytes(trae(entrada));
        assert_eq!(cuantos, 300);
        let mut arboles = Vec::new();
        for _ in 0..cuantos {
            let n = u32::from_le_bytes(trae(entrada)) as usize;
            assert!((1..=61).contains(&n));
            let mut arbol = Vec::new();
            for i in 0..n {
                let [medida, a, b, c] = trae::<4>(entrada);
                assert_eq!([a, b, c], [0; 3]);
                let corte = f32::from_le_bytes(trae(entrada));
                let valor = f32::from_le_bytes(trae(entrada));
                let menor = u16::from_le_bytes(trae(entrada));
                let mayor = u16::from_le_bytes(trae(entrada));
                assert!(corte.is_finite() && valor.is_finite());
                if medida != 255 {
                    assert!(usize::from(medida) < MEDIDAS);
                    for hijo in [menor, mayor] {
                        assert!((i + 1..n).contains(&usize::from(hijo)));
                    }
                }
                arbol.push(Nodo {
                    medida,
                    corte,
                    valor,
                    menor,
                    mayor,
                });
            }
            arboles.push(arbol);
        }
        Modelo {
            lineal,
            base,
            arboles,
            redes: None,
        }
    }

    #[test]
    fn ida_y_vuelta_de_los_tres_plazos() {
        let a = escalon(500, 500);
        let b = escalon(500, 700);
        let c = escalon(800, 500);
        let mut bytes = Vec::new();
        escribe(&mut bytes, [&a, &b, &c]).unwrap();
        let mut entrada = bytes.as_slice();
        assert_eq!(trae::<8>(&mut entrada), *b"SEIS1\0\0\0");
        assert_eq!(u32::from_le_bytes(trae(&mut entrada)), MEDIDAS as u32);
        assert_eq!(u32::from_le_bytes(trae(&mut entrada)), 100);
        assert_eq!(lee_plazo(&mut entrada, 12), a);
        assert_eq!(lee_plazo(&mut entrada, 24), b);
        assert_eq!(lee_plazo(&mut entrada, 72), c);
        assert!(entrada.is_empty());
    }

    #[test]
    fn con_redes_en_los_tres_plazos_o_en_ninguno() {
        let redes = Redes::lee(MEDIDAS, |k| k, || Some(1.0));
        let sin = escalon(500, 500);
        let con = Modelo {
            redes: redes.clone(),
            ..escalon(500, 500)
        };
        let (mut a, mut b) = (Vec::new(), Vec::new());
        escribe(&mut a, [&sin; 3]).unwrap();
        escribe(&mut b, [&con; 3]).unwrap();
        assert_eq!(b[..8], *b"SEIS2\0\0\0");
        let mut una = Vec::new();
        redes.unwrap().escribe(&mut una);
        assert_eq!(b.len(), a.len() + 3 * una.len());
        assert!(b.ends_with(&una));
        assert!(escribe(&mut Vec::new(), [&con, &sin, &con]).is_err());
    }

    #[test]
    fn una_etiqueta_nan_impide_entrenar() {
        let x = vec![0.0; 1000 * MEDIDAS];
        let mut y = vec![0.0; 1000];
        y[999] = f32::NAN;
        assert_eq!(entrena(&x, &y, 4).unwrap_err(), "etiqueta no finita");
    }

    #[test]
    fn redondea_el_corte_hacia_abajo_incluso_en_negativos() {
        let uno = 1.0_f32.to_bits();
        let a = f32::from_bits(uno + 1);
        let b = f32::from_bits(uno + 2);
        assert_eq!(corte32((f64::from(a) + f64::from(b)) / 2.0), a);
        assert_eq!(corte32((-f64::from(a) - 1.0) / 2.0), -a);
        assert_eq!(corte32(f64::from(b)), b);
        let minimo = f32::from_bits(1);
        assert_eq!(corte32(-f64::from(minimo) / 2.0), -minimo);
    }

    #[test]
    fn percentiles_y_semilla_del_discretizador() {
        assert_eq!(Azar::nuevo(5489).entero(), 3_499_211_612);
        assert_eq!(Azar::nuevo(7).hasta(u32::MAX - 1), 327_741_615);
        let mut x = vec![0.0; 300 * MEDIDAS];
        for (i, fila) in x.as_chunks_mut::<MEDIDAS>().0.iter_mut().enumerate() {
            fila[0] = i as f32;
        }
        let t = cortes(&x, 0, &muestra(300));
        assert_eq!(t.len(), 254);
        assert_eq!(t[0], if ANTERIOR_A_1_9 { 1.5 } else { 1.0 });
        assert_eq!(t[253], if ANTERIOR_A_1_9 { 297.5 } else { 298.0 });
    }

    #[test]
    fn solo_se_muestrea_al_superar_doscientas_mil_filas() {
        assert!(muestra(200_000).into_iter().eq(0_u32..200_000));
        let mut indices = muestra(200_001);
        assert_eq!(indices.len(), 200_000);
        assert!(indices.iter().all(|&i| i < 200_001));
        indices.sort_unstable();
        let hay_repetidos = indices.windows(2).any(|p| p[0] == p[1]);
        assert_eq!(hay_repetidos, !ANTERIOR_A_1_9);
    }

    #[test]
    fn no_emite_un_archivo_con_un_hijo_que_retrocede() {
        let mut m = escalon(500, 500);
        m.arboles[0][0].menor = 0;
        let mut bytes = Vec::new();
        assert!(escribe(&mut bytes, [&m; 3]).is_err());
        assert!(bytes.is_empty());
    }
}
