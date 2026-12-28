use super::*;

const ULTIMO: usize = CERCA - 1;

/// Lo de una serie hasta el penúltimo minuto. El precio se arrastra, el índice no.
struct Parcial {
    puesto: usize,
    columna: Vec<f64>,
    desvio: f64,
    log_dinero: f64,
    precio: f64,
    finito: f64,
    indice: f64,
    sumas: [f64; MITADES.len()],
    larga: [f64; ULTIMO],
    fondo: f64,
    medias: [Media; DEL_INDICE.len()],
    del_indice: [f64; 3],
    recorrido: [f64; 2],
    agitado: f64,
    ultimos: f64,
    salto: Option<usize>,
    fraccion: Fraccion,
    noticia: Option<usize>,
    hora: f64,
    sale: f64,
    tope: f64,
    // Medidas propias del último precio, antes de aplicar la fila del filtro.
    vistas: Visto,
}

// Cada aporte cabe en una línea de caché de 64 bytes sin compartirla con el vecino.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Aporte([f64; JUNTAS]);

/// Notas de un minuto fijo, en el orden de las series de [`Dia::notas`].
pub struct EnVivo<S> {
    sabe: S,
    series: Vec<Option<Parcial>>,
    aportes: Vec<Aporte>,
    ultimos: Vec<f64>,
    hora: f64,
    peso_actual: f64,
    normas: [f64; MITADES.len()],
}

impl<S: std::ops::Deref<Target = Aprendido>> EnVivo<S> {
    /// Se rehace al cambiar el minuto o cualquiera de los 59 datos anteriores.
    pub fn nuevo(
        dia: &Dia,
        viejos: &Viejos,
        cerca: impl Fn(usize) -> Option<Cerca>,
        ahora_ms: u64,
        sabe: S,
    ) -> Option<Self> {
        let n = dia.contratos.len();
        if viejos.largo + CERCA != minutos(ahora_ms) || viejos.suyos.len() != n {
            return None;
        }
        let mut vivo = Self {
            sabe,
            series: (0..dia.series).map(|_| None).collect(),
            aportes: vec![Aporte([0.0; JUNTAS]); n * n],
            ultimos: vec![0.0; n],
            peso_actual: dia.larga[0],
            normas: MITADES.map(|mitad| {
                let q = queda(mitad);
                (1.0 - q * q).sqrt()
            }),
            hora: en_nueva_york(ahora_ms) as f64 / 60.0,
        };
        for (k, (c, v)) in dia.contratos.iter().zip(&viejos.suyos).enumerate() {
            let m = cerca(c.i)?;
            if !v.precio.is_finite() {
                continue;
            }
            let desvio = c.desvio / 60f64.sqrt();
            let [mut p, mut a] = [[0.0; ULTIMO]; 2];
            let anteriores = &m.precio[..ULTIMO];
            // cambia arrastra sólo los NaN. La separación arrastra cualquier precio no finito.
            let precio = anteriores.iter().copied().rfind(|x| !x.is_nan());
            let salta = cambia(v.precio, anteriores, true, &mut p);
            let salta_indice = cambia(v.indice, &m.indice[..ULTIMO], false, &mut a);
            let reciente = [salta, salta_indice].into_iter().flatten().min();
            let salto = reciente.map(|h| h + 1).or(v.salto.map(|h| h + CERCA));

            // La misma ventana y el mismo orden de restas que en noticia.
            let tope = NOTICIA * desvio * (CERCA as f64).sqrt();
            let cuanto = |x: f64| if x.is_nan() { 0.0 } else { x };
            let mut hora: f64 = v.hora.iter().copied().map(cuanto).sum();
            let mut noticia = v.noticia.map(|h| h + CERCA);
            for (j, (entra, sale)) in p.iter().zip(&v.hora).enumerate().take(ULTIMO) {
                hora += cuanto(*entra) - cuanto(*sale);
                if hora.abs() > tope {
                    noticia = Some(ULTIMO - j);
                }
            }

            let z = p.map(|x| en_su_medida(x, desvio));
            let mut finito = v.precio;
            let separa: [f64; ULTIMO] = std::array::from_fn(|j| {
                if m.precio[j].is_finite() {
                    finito = m.precio[j];
                }
                finito - m.indice[j]
            });
            let mide =
                |x: &[f64]| -> f64 { x.iter().filter(|x| x.is_finite()).map(|x| x.abs()).sum() };
            vivo.series[c.i] = Some(Parcial {
                puesto: k,
                columna: dia.filtro.chunks_exact(n).map(|fila| fila[k]).collect(),
                desvio,
                log_dinero: c.mueve.log10(),
                precio: precio.unwrap_or(v.precio),
                finito,
                indice: m.indice[ULTIMO - 1],
                sumas: std::array::from_fn(|j| {
                    let q = queda(MITADES[j]);
                    suma(v.movido[j], &z, q) * q
                }),
                larga: std::array::from_fn(|j| z[ULTIMO - 1 - j] * dia.larga[j + 1]),
                fondo: v.larga,
                medias: std::array::from_fn(|j| v.separa[j].con(&separa, DEL_INDICE[j])),
                del_indice: [1, 5, 15]
                    .map(|n| a[CERCA - n..].iter().filter(|x| x.is_finite()).sum()),
                recorrido: [mide(&p), mide(&a)],
                agitado: mide(&z),
                ultimos: mide(&z[CERCA - 5..]),
                salto,
                fraccion: v.fraccion.con(anteriores, &m.indice[..ULTIMO]),
                noticia,
                hora,
                sale: cuanto(v.hora[ULTIMO]),
                tope,
                vistas: Err(Nota::NoSeSabe),
            });
            vivo.cambia(c.i, m.precio[ULTIMO], m.indice[ULTIMO], m.hueco);
        }
        Some(vivo)
    }

    /// Sustituye el último dato de la serie i. Precio e índice en logaritmos, hueco en puntos básicos.
    pub fn cambia(&mut self, i: usize, precio: f64, indice: f64, hueco: f64) {
        self.cambia_mercado(i, precio, indice, hueco);
    }

    /// Informa si puede haber cambiado alguna medida de otra serie.
    /// Un cambio de hueco por sí solo no se propaga.
    pub fn cambia_mercado(&mut self, i: usize, precio: f64, indice: f64, hueco: f64) -> bool {
        let Some(Some(f)) = self.series.get_mut(i) else {
            return false;
        };
        let [mut p, mut a] = [[0.0]; 2];
        let salta = cambia(f.precio, &[precio], true, &mut p);
        let salta_indice = cambia(f.indice, &[indice], false, &mut a);
        let (p, a) = (p[0], a[0]);
        let dividida = f.fraccion.con(&[precio], &[indice]).hace;
        let mut salto = f.salto.into_iter().chain(dividida).min();
        if salta.is_some() || salta_indice.is_some() {
            salto = Some(0);
        }
        let mut noticia = f.noticia;
        let entra = if p.is_nan() { 0.0 } else { p };
        if (f.hora + (entra - f.sale)).abs() > f.tope {
            noticia = Some(0);
        }
        let z = en_su_medida(p, f.desvio);
        let mut m = [0.0; JUNTAS];
        m[0] = z;
        for (j, norma) in self.normas.iter().enumerate() {
            m[j + 1] = (f.sumas[j] + z) * norma;
        }
        // En Suyo::mira el término nuevo se suma primero, incluso si casi se anula con otro.
        m[6] = f.larga.iter().fold(z * self.peso_actual, |va, x| va + x) + f.fondo;
        let hoy = if precio.is_finite() { precio } else { f.finito } - indice;
        let corta = |x: f64| (x / f.desvio).clamp(-COLA_INDICE, COLA_INDICE);
        let mut x = [0.0; MEDIDAS];
        for (j, mitad) in DEL_INDICE.into_iter().enumerate() {
            x[18 + j] = -corta(hoy - f.medias[j].con(&[hoy], mitad).vale(mitad));
        }
        if salto.is_none() && x[19].is_finite() {
            m[JUNTAS - 1] = -x[19];
        }
        let k = f.puesto;
        let anterior = self.ultimos[k];
        self.ultimos[k] = (f.ultimos + z.abs()) / 5.0;
        // Lo que se mueve una acción al dividirse no es de los demás
        if dividida.is_some() {
            (m, self.ultimos[k]) = ([0.0; JUNTAS], 0.0);
        }
        // Se sustituye el producto, sin sumar diferencias a un total que arrastraría redondeos.
        let n = self.ultimos.len();
        let mut cambia_todo = anterior != self.ultimos[k];
        for (fila, peso) in self.aportes.chunks_exact_mut(n).zip(&f.columna) {
            let nuevo = Aporte(m.map(|valor| peso * valor));
            cambia_todo |= fila[k].0 != nuevo.0;
            fila[k] = nuevo;
        }
        x[6] = -m[1];
        x[7] = -m[3];
        x[9] = -m[0];
        x[10] = -m[1];
        x[11] = hueco;
        x[13] = f.log_dinero;
        x[14] = f.desvio * 1e4;
        x[12] = x[11] / x[14];
        x[15] = (f.agitado + z.abs()) / 60.0;
        x[17] = self.hora;
        x[21] = -(hoy * 1e4).clamp(-200.0, 200.0);
        for (j, plazo) in [1.0f64, 5.0, 15.0].into_iter().enumerate() {
            x[22 + j] = corta((f.del_indice[j] + a) / plazo.sqrt());
        }
        x[25] = -corta(p - a);
        x[26] = ((f.recorrido[1] + a.abs()) / (f.recorrido[0] + p.abs() + 1e-9)).clamp(0.0, 3.0);
        f.vistas = match salto {
            Some(hace) if hace >= REVUELTO => Err(Nota::Fuera),
            Some(_) => Err(Nota::NoSeSabe),
            None => Ok((x, noticia.filter(|h| *h < CALLA))),
        };
        cambia_todo
    }

    pub(super) fn medidas(&self, i: usize) -> Visto {
        let Some(Some(f)) = self.series.get(i) else {
            return Err(Nota::NoSeSabe);
        };
        let (mut x, noticia) = f.vistas?;
        let n = self.ultimos.len();
        let inicio = f.puesto * n;
        // Misma suma de izquierda a derecha que en Dia::apartados, aun justo en un corte.
        let mut r = [0.0f64; JUNTAS];
        for Aporte(fila) in &self.aportes[inicio..inicio + n] {
            r.iter_mut().zip(fila).for_each(|(s, x)| *s += x);
        }
        for j in 0..6 {
            x[j] = -r[j + 1];
        }
        x[8] = -r[0];
        x[9] += r[0];
        x[10] += r[1];
        x[16] = self.ultimos.iter().sum::<f64>() / n as f64;
        x[27] = -r[JUNTAS - 1];
        if !x.iter().all(|x| x.is_finite()) {
            return Err(Nota::NoSeSabe);
        }
        Ok((x, noticia))
    }

    /// Sólo baja los dos bosques de la serie que se pregunta.
    pub fn nota(&self, i: usize) -> Nota {
        match self.medidas(i) {
            Ok((x, noticia)) => self.sabe.nota(&x, x[14], noticia),
            Err(nota) => nota,
        }
    }
}
