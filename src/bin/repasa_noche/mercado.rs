//! Historial público anterior a la mañana, catálogo ya capturado y la parte
//! de las velas y los minutos que sólo conoce el grabador.
use super::conversion::{self, Tramo};
use super::*;
use std::{io::Cursor, time::Duration};

const ANTES: usize = 440;
const TOPE_ZIP: usize = 2 * 1024 * 1024;

pub(super) struct Publicos {
    cliente: Option<reqwest::Client>,
    cache: PathBuf,
    pub(super) bytes: u64,
    pub(super) pedidos: usize,
    #[cfg(test)]
    pub(super) inventados: bool,
    /// Primer día que aún no se ha publicado.
    #[cfg(test)]
    pub(super) falta: u64,
}

impl Publicos {
    pub(super) fn nuevos(carpeta: &Path) -> Self {
        Self {
            cache: carpeta.join("cache"),
            cliente: None,
            bytes: 0,
            pedidos: 0,
            #[cfg(test)]
            inventados: false,
            #[cfg(test)]
            falta: u64::MAX,
        }
    }

    fn cliente(&mut self) -> Resultado<&reqwest::Client> {
        let cliente = match self.cliente.take() {
            Some(c) => c,
            None => vision::cliente_diario()?,
        };
        Ok(self.cliente.insert(cliente))
    }

    async fn baja(&mut self, camino: &str) -> Resultado<Option<Vec<u8>>> {
        self.pedidos += 1;
        let mut r = vision::zip_diario(self.cliente()?, camino).await?;
        if r.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if r.status() != reqwest::StatusCode::OK {
            return Err(format!("archivo público: HTTP {}", r.status()).into());
        }
        let mut b = Vec::new();
        while let Some(trozo) = r.chunk().await? {
            if b.len() + trozo.len() > TOPE_ZIP {
                return Err("ZIP público excesivo".into());
            }
            b.extend_from_slice(&trozo);
            self.bytes += trozo.len() as u64;
        }
        Ok(Some(b))
    }

    async fn dia(
        &mut self,
        s: &str,
        dia: u64,
        serie: &str,
        paso: u64,
    ) -> Resultado<Vec<(u64, [f64; 6])>> {
        if !s.ends_with("USDT")
            || s.len() > 48
            || !s
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            return Err("contrato inválido en el catálogo".into());
        }
        #[cfg(test)]
        if self.inventados && dia >= self.falta {
            return Ok(Vec::new());
        }
        #[cfg(test)]
        if self.inventados {
            return pruebas::dia_inventado(s, dia, serie, paso);
        }
        let fecha = fecha_utc(dia * DIA)?;
        let intervalo = if paso == HORA { "1h" } else { "1m" };
        let camino = format!("{serie}/{s}/{intervalo}/{s}-{intervalo}-{fecha}.zip");
        let ruta = self.cache.join(&camino);
        let sello = ruta.with_extension("sha256");
        if ruta.is_file() && sello.is_file() && fs::metadata(&ruta)?.len() <= TOPE_ZIP as u64 {
            let b = fs::read(&ruta)?;
            if fs::read_to_string(&sello)? == sha256_hex(&b) {
                return abre_zip(&b, dia, paso);
            }
        }
        let mut intentos = 0;
        let b = loop {
            match self.baja(&camino).await {
                Ok(Some(b)) => break b,
                Ok(None) => return Ok(vec![]),
                Err(e)
                    if intentos < 2
                        && e.downcast_ref::<reqwest::Error>()
                            .is_some_and(|e| e.is_timeout() || e.is_connect() || e.is_body()) =>
                {
                    intentos += 1;
                    tokio::time::sleep(Duration::from_secs(intentos * 2)).await;
                }
                Err(e) => return Err(e),
            }
        };
        let filas = abre_zip(&b, dia, paso)?;
        disco::escribe(&ruta, &b)?;
        disco::escribe(&sello, sha256_hex(&b).as_bytes())?;
        Ok(filas)
    }
}

pub(super) fn abre_zip(b: &[u8], dia: u64, paso: u64) -> Resultado<Vec<(u64, [f64; 6])>> {
    let mut z = zip::ZipArchive::new(Cursor::new(b))?;
    if z.len() != 1 {
        return Err("se esperaba un CSV".into());
    }
    let mut f = z.by_index(0)?;
    if f.size() > 4 * 1024 * 1024 || !f.name().ends_with(".csv") {
        return Err("CSV de mercado inválido".into());
    }
    let mut texto = String::new();
    f.by_ref()
        .take(4 * 1024 * 1024 + 1)
        .read_to_string(&mut texto)?;
    if texto.len() > 4 * 1024 * 1024 {
        return Err("CSV público excesivo".into());
    }
    let mut filas = Vec::new();
    for (i, l) in texto.lines().enumerate() {
        let l = l.trim_start_matches('\u{feff}');
        if i == 0
            && (l.starts_with("open_time,")
                || l.starts_with("Open time,")
                || l.starts_with("openTime,"))
        {
            continue;
        }
        let p: Vec<_> = l.split(',').collect();
        if p.len() < if paso == HORA { 10 } else { 5 } {
            return Err("vela pública truncada".into());
        }
        let t: u64 = p[0].parse()?;
        if t / DIA != dia || t % paso != 0 || filas.last().is_some_and(|&(u, _)| t <= u) {
            return Err("vela repetida, desordenada o de otra fecha".into());
        }
        let mut v = [0f64; 6];
        for (x, j) in v
            .iter_mut()
            .zip([4, 2, 3, 7, 8, 9])
            .take(if paso == HORA { 6 } else { 3 })
        {
            *x = p[j].parse()?;
            if !x.is_finite() || *x < 0. {
                return Err("vela no finita".into());
            }
        }
        if v[2] <= 0. || v[0] < v[2] || v[0] > v[1] {
            return Err("vela incoherente".into());
        }
        filas.push((t, v));
    }
    if filas.is_empty() {
        return Err("ZIP sin velas".into());
    }
    Ok(filas)
}

fn catalogo(raiz: &Path, carpeta: &Path, inicio: u64) -> Resultado<Value> {
    let mut rutas = vec![
        raiz.join("exchangeInfo.json"),
        carpeta.join("exchangeInfo.json"),
    ];
    if let Some(padre) = raiz.parent() {
        for i in 0..=7 {
            let fecha = fecha_utc(inicio - i * DIA)?;
            rutas.push(
                padre
                    .join(fecha.format("%Y%m%d").to_string())
                    .join("exchangeInfo.json"),
            );
        }
    }
    let ruta = rutas
        .into_iter()
        .find(|p| p.is_file())
        .ok_or("falta exchangeInfo.json local, no se consulta la bolsa")?;
    lee_json(&ruta)
}

struct Series {
    h0: u64,
    /// La primera hora que sale de la cinta: las cero UTC.
    grabada: u64,
    horas: usize,
    t0: u64,
    minutos: usize,
    nombres: Vec<String>,
    velas: Vec<[f64; 8]>,
    precios: Vec<[f32; 2]>,
    reglas: Value,
    presentes: Vec<usize>,
    ultima_publica: Option<u64>,
}

impl Series {
    async fn antes(
        publicos: &mut Publicos,
        info: &Value,
        grabados: &BTreeSet<String>,
        primera: u64,
        ultima: u64,
    ) -> Resultado<Self> {
        let h0 = primera - ANTES as u64;
        let horas = (ultima - primera + 1) as usize + ANTES + 3;
        let t0 = (primera / 24 - 2) * DIA;
        let minutos = ((ultima / 24 + 1) * 1440 - t0 / MINUTO) as usize;
        let mut series = Self {
            h0,
            grabada: primera / 24 * 24,
            horas,
            t0,
            minutos,
            nombres: vec![],
            velas: vec![],
            precios: vec![],
            reglas: json!({"symbols":[],"rateLimits":info.get("rateLimits").cloned().unwrap_or_else(||json!([]))}),
            presentes: vec![],
            ultima_publica: None,
        };
        let mut catalogo = BTreeMap::new();
        for r in info["symbols"].as_array().ok_or("catálogo sin contratos")? {
            if r["contractType"] == "TRADIFI_PERPETUAL" && r["quoteAsset"] == "USDT" {
                let s = r["symbol"].as_str().ok_or("contrato sin nombre")?;
                if catalogo.insert(s, r).is_some() {
                    return Err("contrato duplicado en catálogo".into());
                }
            }
        }
        for s in grabados {
            let mut regla: Value = (*catalogo
                .get(s.as_str())
                .ok_or_else(|| format!("{s} no está en el catálogo local"))?)
            .clone();
            let mut velas = vec![[f64::NAN; 8]; horas];
            // El día UTC de la mañana está en curso. Nunca se pide su futuro.
            for d in h0 / 24..ultima / 24 {
                for (t, v) in publicos.dia(s, d, "klines", HORA).await? {
                    let h = t / HORA;
                    if h < h0 || h > ultima {
                        continue;
                    }
                    let vela = &mut velas[(h - h0) as usize];
                    vela[..6].copy_from_slice(&v);
                    vela[6] = 0.;
                    series.ultima_publica = Some(series.ultima_publica.unwrap_or(0).max(h));
                }
            }
            if velas[..ANTES].iter().filter(|v| v[0].is_finite()).count() < 24 {
                continue;
            }
            let mut precios = vec![[f32::NAN; 2]; minutos];
            for d in t0 / DIA..ultima / 24 {
                for (j, tipo) in ["klines", "indexPriceKlines"].into_iter().enumerate() {
                    for (t, v) in publicos.dia(s, d, tipo, MINUTO).await? {
                        precios[((t - t0) / MINUTO) as usize][j] = v[0] as f32;
                    }
                }
            }
            regla["status"] = json!("TRADING");
            let todas = series.reglas["symbols"].as_array_mut();
            todas.ok_or("reglas sin contratos")?.push(regla);
            series.nombres.push(s.clone());
            series.velas.extend(velas);
            series.precios.extend(precios);
            series.presentes.push(0);
        }
        if series.nombres.len() < 15 {
            return Err("historial público insuficiente para el motor".into());
        }
        let ultima_publica = series.ultima_publica.ok_or("no hay velas públicas")?;
        if ultima_publica + 1 < series.grabada {
            return Err("aún no se publicó la víspera".into());
        }
        Ok(series)
    }

    fn completa(&mut self, carpeta: &Path, h: u64, resumen: &[[u64; 3]]) -> Resultado<()> {
        let n = self.nombres.len();
        let libro = fs::read(carpeta.join(format!("libro/{h}.bin")))?;
        let indice = fs::read(carpeta.join(format!("indice/{h}.bin")))?;
        if libro.len() != 3600 * n * 20 || indice.len() != 3600 * n * 4 {
            return Err("foto truncada".into());
        }
        let f = |b: &[u8], i: usize| {
            f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
        };
        let minuto = ((h * HORA - self.t0) / MINUTO) as usize;
        for (i, u) in resumen.iter().enumerate() {
            let u = u.map(f64::from_bits);
            let nueva = self.ultima_publica.is_some_and(|u| h > u);
            let vela = i * self.horas + (h - self.h0) as usize;
            let (mut cierre, mut alto, mut bajo) = (f32::NAN, f32::NAN, f32::NAN);
            for segundo in 0..3600 {
                let j = segundo * n + i;
                let marca = f(&libro, j * 5 + 2);
                if f(&libro, j * 5).is_finite() {
                    self.presentes[i] += 1;
                }
                let (min, max) = (f(&libro, j * 5 + 3), f(&libro, j * 5 + 4));
                if segundo == 0 {
                    // Trae lo del último segundo de la hora anterior, que se acaba de cerrar sin él. La publicada ya está entera
                    let de_cinta =
                        h > self.grabada && self.ultima_publica.is_some_and(|u| h - 1 > u);
                    if de_cinta && marca.is_finite() {
                        let v = &mut self.velas[vela - 1];
                        v[0] = marca as f64;
                        v[1] = v[1].max(if max.is_finite() { max } else { marca } as f64);
                        v[2] = v[2].min(if min.is_finite() { min } else { marca } as f64);
                    }
                } else {
                    if marca.is_finite() {
                        cierre = marca;
                    }
                    bajo = bajo.min(if min.is_finite() { min } else { marca });
                    alto = alto.max(if max.is_finite() { max } else { marca });
                }
                // La foto de 00:00 del archivo siguiente cierra 59:59 del anterior.
                if segundo % 60 == 0 && (segundo != 0 || h > self.grabada) {
                    let k = i * self.minutos + minuto + segundo / 60 - 1;
                    for (x, p) in self.precios[k].iter_mut().zip([marca, f(&indice, j)]) {
                        if !x.is_finite() {
                            *x = p;
                        }
                    }
                }
            }
            if nueva {
                self.velas[vela] = [
                    cierre as f64,
                    alto as f64,
                    bajo as f64,
                    u[0],
                    u[1],
                    u[2],
                    0.,
                    f64::NAN,
                ];
            }
        }
        Ok(())
    }

    /// Lo que se paga por mantener. A las 00, las 08 y las 16 UTC pagan todos, los de cada ocho horas y los de cada cuatro: si falta
    /// alguno de ésos, la noche no se repite.
    fn paga(&mut self, c: &corrida::Lectura) -> Resultado<()> {
        for (i, s) in self.nombres.iter().enumerate() {
            let suyas = &mut self.velas[i * self.horas..][..self.horas];
            for (t, _, tipo) in c.pagos.iter().filter(|p| p.1 == *s) {
                suyas[(t / HORA - self.h0) as usize][7] = *tipo;
            }
            let falta = |h: &u64| h % 8 == 0 && !suyas[(h - self.h0) as usize][7].is_finite();
            if let Some(h) = (c.desde / HORA + 1..=c.hasta / HORA).find(falta) {
                return Err(format!("no consta lo que pagó {s} a las {} UTC", h % 24).into());
            }
        }
        Ok(())
    }

    fn retiene(&mut self, validos: &[bool]) {
        fn filtra<T>(datos: &mut Vec<T>, ancho: usize, validos: &[bool]) {
            let mut k = 0;
            datos.retain(|_| {
                let se_queda = validos[k / ancho];
                k += 1;
                se_queda
            });
        }
        filtra(&mut self.velas, self.horas, validos);
        filtra(&mut self.precios, self.minutos, validos);
        filtra(&mut self.nombres, 1, validos);
        if let Some(reglas) = self.reglas["symbols"].as_array_mut() {
            filtra(reglas, 1, validos);
        }
    }
    fn guarda(
        &self,
        dir: &Path,
        desde: u64,
        hasta: u64,
        huellas: &[Vec<String>],
    ) -> Resultado<String> {
        let a = ((desde - self.t0) / MINUTO) as usize;
        let b = ((hasta - self.t0) / MINUTO) as usize;
        let completos = self
            .precios
            .chunks_exact(self.minutos)
            .filter(|m| {
                let x = &m[a - 1440..b];
                x.iter().filter(|p| p[0] > 0. && p[1] > 0.).count() * 10 >= 9 * x.len()
            })
            .count();
        if completos < 15 || completos * 10 < self.nombres.len() * 9 {
            return Err("minutos o índices insuficientes".into());
        }
        let velas: Vec<u8> = self
            .velas
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let minutos: Vec<u8> = self
            .precios
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let nombres = self.nombres.join(" ");
        let reglas = serde_json::to_vec(&self.reglas)?;
        let archivos = [
            ("monedas.txt", nombres.as_bytes()),
            ("reglas.json", &reglas[..]),
            ("velas.bin", &velas[..]),
            ("minutos.bin", &minutos[..]),
        ];
        let mut hashes = Vec::new();
        for (nombre, bytes) in archivos {
            disco::escribe(&dir.join(nombre), bytes)?;
            hashes.push(sha256_hex(bytes));
        }
        let identidad = firma(&(
            VERSION, desde, hasta, self.h0, self.horas, self.t0, hashes, huellas,
        ))?;
        guarda_json(
            &dir.join("eje.json"),
            &json!({"ini":self.h0,"horas":self.horas,"columnas":5,
            "minutos":self.t0,"desde":desde,"hasta":hasta,"huella":identidad}),
        )?;
        Ok(identidad)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub(super) struct Mercado {
    pub(super) huella: String,
    pub(super) bloqueados: usize,
    contratos: usize,
    horas: usize,
    ultima_publica: Option<u64>,
    catalogo: String,
    pub(super) filtrados: usize,
    ausentes: Vec<String>,
}

pub(super) async fn prepara(
    raiz: &Path,
    carpeta: &Path,
    dir: &Path,
    publicos: &mut Publicos,
    c: &corrida::Lectura,
    fin: u64,
) -> Resultado<Mercado> {
    let (primera, ultima) = (c.desde / HORA, c.hasta / HORA);
    // En invierno se empieza a la una UTC. La hora de antes no se publica hasta mañana, y el programa la vio: sale de la cinta.
    let grabada = primera / 24 * 24;
    let inicio = grabada * HORA;
    let rutas: Vec<Tramo> = conversion::inventario(raiz, inicio, fin)?;
    let info = catalogo(raiz, carpeta, inicio)?;
    let grabados = conversion::contratos(&rutas, inicio)?;
    let mut series = Series::antes(publicos, &info, &grabados, primera, ultima).await?;
    let mut abiertas = conversion::previos(&rutas, inicio)?;
    let mut huellas = Vec::new();
    let mut bloqueados = 0;
    let mut cola_anterior = 0;
    for h in grabada..=ultima {
        let sello = conversion::prepara(
            dir,
            &rutas,
            &series.nombres,
            h,
            if h < primera { h * HORA } else { c.desde },
            c.hasta,
            &mut abiertas,
        )?;
        if cola_anterior + sello.prefijo > 30 {
            return Err("grabación rota entre dos horas".into());
        }
        cola_anterior = sello.sufijo;
        series.completa(dir, h, &sello.resumen)?;
        huellas.push(sello.archivos);
        bloqueados += sello.malos;
    }
    if !abiertas.is_empty() {
        return Err("la grabación termina desconectada".into());
    }
    let validos: Vec<_> = series
        .presentes
        .iter()
        .map(|p| *p > huellas.len() * 1800)
        .collect();
    let filtrados = validos.iter().filter(|&&v| !v).count();
    let elegido = if filtrados > 0 {
        if validos.len() - filtrados < 15 {
            return Err("libro sin cobertura suficiente".into());
        }
        let destino = dir.join("seleccion");
        for (h, archivos) in (grabada..=ultima).zip(&mut huellas) {
            *archivos = conversion::selecciona(dir, &destino, h, &validos, archivos)?;
        }
        series.retiene(&validos);
        destino
    } else {
        dir.to_owned()
    };
    let ausentes: Vec<_> = grabados
        .iter()
        .filter(|s| !series.nombres.contains(s))
        .cloned()
        .collect();
    if let Some(s) = c.volumen.keys().find(|s| !series.nombres.contains(s)) {
        return Err(format!("contrato ejecutado sin cobertura: {s}").into());
    }
    if let Some(s) = c.inicial.keys().find(|s| !series.nombres.contains(s)) {
        return Err(format!("posición inicial sin cobertura: {s}").into());
    }
    series.paga(c)?;
    let huella = series.guarda(&elegido, c.desde, c.hasta, &huellas)?;
    Ok(Mercado {
        huella,
        bloqueados,
        filtrados,
        ausentes,
        contratos: series.nombres.len(),
        horas: huellas.len(),
        ultima_publica: series.ultima_publica,
        catalogo: firma(&info)?,
    })
}

/// Un contrato y dos horas de fotos: último trato, mínimo y máximo de cada segundo. Lo que queda de cierre, máximo y mínimo.
#[cfg(test)]
/// `publicadas`: cuántas de las dos ya estaban publicadas.
pub(super) fn dos_horas(
    dir: &Path,
    publicadas: u64,
    foto: impl Fn(usize) -> [f32; 3],
) -> Resultado<Vec<[f64; 3]>> {
    let h0 = 48;
    let mut s = Series {
        h0,
        grabada: h0,
        horas: 2,
        t0: h0 * HORA,
        minutos: 120,
        nombres: vec!["X".into()],
        velas: vec![[f64::NAN; 8]; 2],
        precios: vec![[f32::NAN; 2]; 120],
        reglas: Value::Null,
        presentes: vec![0],
        ultima_publica: Some(h0 - 1 + publicadas),
    };
    for nombre in ["libro", "indice"] {
        fs::create_dir_all(dir.join(nombre))?;
    }
    for k in 0..2 {
        let h = h0 + k as u64;
        let libro = (0..3600).flat_map(|t| {
            let [ultimo, min, max] = foto(k * 3600 + t);
            [99., 101., ultimo, min, max]
        });
        let libro: Vec<u8> = libro.flat_map(f32::to_le_bytes).collect();
        fs::write(dir.join(format!("libro/{h}.bin")), libro)?;
        let indice = [100_f32; 3600].iter().flat_map(|x| x.to_le_bytes());
        fs::write(
            dir.join(format!("indice/{h}.bin")),
            indice.collect::<Vec<_>>(),
        )?;
        s.completa(dir, h, &[[0; 3]])?;
    }
    Ok(s.velas.iter().map(|v| [v[0], v[1], v[2]]).collect())
}
