//! Del repartidor firmado a un grupo completo del Director.
use super::*;
use quantum_engine::cartera_viva::Repartidor;
use std::sync::Arc;

#[derive(Deserialize, Serialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Origen {
    Cinta,
    Cuenta,
}

#[derive(Deserialize)]
struct Fuente {
    origen_de_verdad: Origen,
}

#[derive(Serialize, Deserialize, Clone)]
pub(super) struct Fila {
    pub(super) regla: String,
    pub(super) patrimonio: f64,
    pub(super) decisiones: u64,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Sesion {
    libro_sha256: String,
    origen_de_verdad: Origen,
    parte: f64,
    operada: Option<String>,
    de_verdad: Option<f64>,
    pub(super) filas: Vec<Fila>,
    pub(super) calculadas: u64,
    pub(super) reutilizadas: u64,
    sello: String,
}

pub(super) struct Plan {
    pub(super) original: Arc<Repartidor>,
    pub(super) escalon: f64,
    libro: String,
    origen: Origen,
    parte: f64,
    titular: usize,
    reglas: Vec<(String, Arc<Repartidor>)>,
}

impl Plan {
    pub(super) fn lee(
        ruta: &Path,
        config: &Path,
        o: &corrida::Opciones,
        c: &corrida::Lectura,
    ) -> Resultado<Self> {
        if fs::metadata(ruta)?.len() > 64 * 1024 * 1024 {
            return Err("libro demasiado grande".into());
        }
        let datos = fs::read(ruta)?;
        let origen = lee_json::<Fuente>(config)
            .map_err(|_| "CONFIGURACION requiere origen_de_verdad igual a cinta o cuenta")?
            .origen_de_verdad;
        if o.origen
            != (match origen {
                Origen::Cuenta => "cuenta",
                Origen::Cinta => "cinta",
            })
        {
            return Err("cambió el origen al preparar la sesión".into());
        }
        let mut original = o.repartidor()?.ok_or("falta la regla operada firmada")?;
        let publicada = original.origen_noche();
        let saldo = publicada.as_ref().map_or(c.dinero, |p| p.0);
        let (quita, candidatas, mut escalon) = dirige::candidatas(&datos, saldo)?;
        let textos: Vec<_> = candidatas.iter().map(|r| r.1.as_str()).collect();
        let (parte, titular, ensayos) = Arc::get_mut(&mut original)
            .ok_or("repartidor ya en uso")?
            .ensayos(
                c.dinero,
                (c.desde, c.hasta),
                &quita,
                &textos,
                o.texto("BOLSA_CADA_PRECIO") == Some("1"),
            )?;
        if let Some((umbral, id)) = publicada {
            if !original.es_unica() || umbral != escalon || candidatas[titular].0 != id {
                return Err("titular o escalón de origen incorrecto".into());
            }
            escalon = 0.;
        }
        let reglas = candidatas.into_iter().map(|r| r.0).zip(ensayos).collect();
        Ok(Self {
            original,
            escalon,
            libro: sha256_hex(&datos),
            origen,
            parte,
            titular,
            reglas,
        })
    }

    pub(super) fn compara(
        &self,
        c: &corrida::Lectura,
        s: &Simulacion,
        mut una: impl FnMut(&Arc<Repartidor>) -> Resultado<(f64, u64)>,
    ) -> Resultado<Sesion> {
        // El inventario heredado no escala con la parte elegida hoy.
        if !c.inicial.is_empty()
            && self.origen == Origen::Cuenta
            && self.parte > 0.
            && (self.parte != 1. || !self.original.es_unica())
        {
            return Err("inventario heredado: use cinta o compare sin libro".into());
        }
        let mut filas = Vec::new();
        let mut de_verdad = None;
        let mut operada = None;
        let primera = std::iter::once(self.titular);
        for i in primera.chain((0..self.reglas.len()).filter(|&i| i != self.titular)) {
            let (regla, r) = &self.reglas[i];
            // Una pasada con exposición parcial o con saltos de escalón no es el ensayo a tamaño entero.
            let (patrimonio, decisiones) =
                if i == self.titular && self.parte == 1. && self.original.es_unica() {
                    (s.patrimonio, s.decisiones)
                } else {
                    una(r).map_err(|e| format!("regla {regla}: {e}"))?
                };
            let sim = (patrimonio / c.dinero).ln();
            if !sim.is_finite() || decisiones == 0 {
                return Err(format!("ensayo incompleto de {regla}").into());
            }
            if i == self.titular && self.parte > 0. {
                operada = Some(regla.clone());
                if self.origen == Origen::Cuenta {
                    let expuesto = c.dinero * self.parte;
                    let real = ((expuesto + (c.final_real - c.dinero)) / expuesto).ln();
                    if !real.is_finite() {
                        return Err("cuenta sin rendimiento logarítmico válido".into());
                    }
                    de_verdad = Some(real);
                }
            }
            filas.push(Fila {
                regla: regla.clone(),
                patrimonio,
                decisiones,
            });
        }
        let (calculadas, reutilizadas) = self.original.recuento_notas();
        let mut sesion = Sesion {
            libro_sha256: self.libro.clone(),
            origen_de_verdad: self.origen,
            parte: self.parte,
            operada,
            de_verdad,
            filas,
            calculadas,
            reutilizadas,
            sello: String::new(),
        };
        sesion.sello = sesion.firma(&s.identidad)?;
        Ok(sesion)
    }
}

impl Sesion {
    fn firma(&self, id: &Identidad) -> Resultado<String> {
        firma(&(
            id,
            &self.libro_sha256,
            self.origen_de_verdad,
            self.parte,
            &self.operada,
            self.de_verdad,
            &self.filas,
        ))
    }

    pub(super) fn comprueba(&self, id: &Identidad) -> Resultado<()> {
        if self.filas.is_empty() || self.sello != self.firma(id)? {
            return Err("sesión incompleta o alterada en el diario".into());
        }
        Ok(())
    }

    pub(super) fn coteja(&self, ruta: &Path, config: &Path) -> Resultado<()> {
        if huella(ruta)? != self.libro_sha256 {
            return Err("cambió el libro".into());
        }
        if lee_json::<Fuente>(config)?.origen_de_verdad != self.origen_de_verdad {
            return Err("cambió el origen del resultado observado".into());
        }
        Ok(())
    }

    fn grupo(&self, p: &Par) -> String {
        let saldo = p.lectura.dinero;
        let fecha = &p.simulacion.identidad.noche;
        let mut grupo = String::new();
        let origen = match self.origen_de_verdad {
            Origen::Cuenta => "cuenta",
            Origen::Cinta => "cinta",
        };
        for f in &self.filas {
            let real = self
                .de_verdad
                .filter(|_| self.operada.as_ref() == Some(&f.regla))
                .map(|x| x.to_string())
                .unwrap_or_default();
            let sim = (f.patrimonio / saldo).ln();
            grupo.push_str(&format!(
                "{fecha};noche;{saldo};{};{};{real};{sim};{origen}\n",
                self.parte, f.regla
            ));
        }
        grupo
    }
}

pub(super) fn tabla(raiz: &Path) -> Resultado<String> {
    let ruta = raiz.join("SESIONES.csv");
    if !ruta.try_exists()? {
        return Ok(String::new());
    }
    if fs::metadata(&ruta)?.len() > 32 * 1024 * 1024 {
        return Err("SESIONES.csv demasiado grande".into());
    }
    Ok(fs::read_to_string(ruta)?)
}

// El diario se confirma primero. Si se corta entre archivos, repetir recupera la tabla.
pub(super) fn publica(raiz: &Path, apuntes: &[Apunte]) -> Resultado<()> {
    let mut grupos = BTreeMap::new();
    for p in apuntes
        .iter()
        .filter(|a| a.estado == "aceptada")
        .filter_map(|a| a.par.as_ref())
    {
        if let Some(s) = &p.sesion {
            let dia = &p.simulacion.identidad.noche;
            grupos.insert((dia.clone(), "noche".to_owned()), s.grupo(p));
        }
    }
    let ruta = raiz.join("SESIONES.csv");
    let anterior = tabla(raiz)?;
    // Los cierres y las noches que no son de este diario pertenecen a otro productor.
    if !anterior.is_empty() {
        let mut lineas = anterior.trim_start_matches('\u{feff}').lines();
        if lineas.next() != Some(dirige::CABECERA) {
            return Err("cabecera de SESIONES.csv desconocida".into());
        }
        let propias: BTreeSet<_> = apuntes
            .iter()
            .filter(|a| a.par.as_ref().is_some_and(|p| p.sesion.is_some()))
            .map(|a| (a.noche.clone(), "noche".to_owned()))
            .collect();
        for linea in lineas {
            let mut campos = linea.split(';');
            let clave = (
                campos.next().unwrap_or("").to_owned(),
                campos.next().unwrap_or("").to_owned(),
            );
            if !propias.contains(&clave) {
                if campos.count() != 6 || !matches!(clave.1.as_str(), "noche" | "cierre") {
                    return Err("fila ajena incompleta en SESIONES.csv".into());
                }
                let grupo = grupos.entry(clave).or_default();
                grupo.push_str(linea);
                grupo.push('\n');
            }
        }
    }
    let mut csv = format!("{}\n", dirige::CABECERA);
    for grupo in grupos.into_values() {
        csv.push_str(&grupo);
    }
    if anterior != csv {
        disco::escribe(&ruta, csv.as_bytes())?;
    }
    Ok(())
}
