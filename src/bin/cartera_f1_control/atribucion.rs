use super::{EstadoSombra, ObservacionCartera, RevisionCarteraF1, numero};
use execution_engine::colateral_index::CatalogoColateral;
use execution_engine::income_evidence::IngresosAgotados;
use std::collections::BTreeMap;

type Cuenta = (u64, u64);

#[derive(Default)]
pub(super) struct Ingresos {
    cuentas: BTreeMap<Cuenta, Cobertura>,
}

#[derive(Default)]
struct Cobertura {
    rangos: Vec<(u64, u64)>,
    flujos: BTreeMap<u64, Flujo>,
    conflicto: bool,
}

#[derive(PartialEq)]
struct Flujo {
    activo: String,
    tipo: String,
    simbolo: String,
    operacion: String,
    marca: u64,
    importe: f64,
}

impl Ingresos {
    pub(super) fn observar(
        &mut self,
        era: u64,
        sesion: u64,
        income: IngresosAgotados,
    ) -> (&'static str, u64) {
        let Some((desde, hasta, validado)) = income.intervalo_observado() else {
            return ("sin_intervalo", 0);
        };
        let cuenta = self.cuentas.entry((era, sesion)).or_default();
        if !validado || !income.sin_identidad.is_empty() || hasta < desde {
            cuenta.conflicto = true;
            return ("cuarentena", 0);
        }
        cuenta.rangos.push((desde, hasta));
        cuenta.rangos.sort_unstable();
        let mut unidos: Vec<(u64, u64)> = Vec::new();
        for (desde, hasta) in cuenta.rangos.drain(..) {
            if let Some((_, fin)) = unidos
                .last_mut()
                .filter(|(_, fin)| desde <= fin.saturating_add(1))
            {
                *fin = (*fin).max(hasta);
            } else {
                unidos.push((desde, hasta));
            }
        }
        cuenta.rangos = unidos;
        let mut duplicados = 0;
        for e in income
            .entries
            .into_iter()
            .filter(|e| risk_engine::drawdown::es_flujo_externo(&e.income_type))
        {
            if e.tran_id == 0 || !e.income.is_finite() || !(desde..=hasta).contains(&e.time) {
                cuenta.conflicto = true;
                continue;
            }
            let flujo = Flujo {
                activo: e.asset,
                tipo: e.income_type,
                simbolo: e.symbol,
                operacion: e.trade_id,
                marca: e.time,
                importe: e.income,
            };
            if let Some(prev) = cuenta.flujos.get(&e.tran_id) {
                duplicados += u64::from(prev == &flujo);
                cuenta.conflicto |= prev != &flujo;
            } else {
                cuenta.flujos.insert(e.tran_id, flujo);
            }
        }
        (
            if cuenta.conflicto {
                "conflicto"
            } else {
                "observado"
            },
            duplicados,
        )
    }
}

impl Cobertura {
    fn flujo(
        &self,
        activo: &str,
        anterior: Option<u64>,
        actual: Option<u64>,
        saldo_cambia: bool,
    ) -> Option<f64> {
        if self.conflicto {
            return None;
        }
        if anterior == actual {
            return (!saldo_cambia).then_some(0.0);
        }
        let (anterior, actual) = (anterior?, actual?);
        if actual < anterior
            || !self
                .rangos
                .iter()
                .any(|&(a, b)| a <= anterior && actual <= b)
        {
            return None;
        }
        Some(
            self.flujos
                .values()
                .filter(|f| f.activo == activo && anterior < f.marca && f.marca <= actual)
                .map(|f| f.importe)
                .sum(),
        )
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Activo {
    saldo: f64,
    upnl: f64,
    fx: Option<f64>,
    marca: Option<u64>,
}

pub(super) struct Foto {
    seq: u64,
    revision: RevisionCarteraF1,
    origen: u64,
    eq: f64,
    bruta: f64,
    activos: BTreeMap<String, Activo>,
}

impl Foto {
    pub(super) fn tomar(
        seq: u64,
        revision: RevisionCarteraF1,
        origen: u64,
        obs: &ObservacionCartera,
        cat: &CatalogoColateral,
        pulso: std::time::Instant,
    ) -> Option<Self> {
        let eq = obs.equity?;
        let mut bruta = 0.0;
        let mut activos = BTreeMap::new();
        for a in &obs.activos {
            bruta += a.valor_usdt?;
            let fx = a
                .precio_efectivo
                .or_else(|| cat.precio_efectivo_control(&a.activo, 1.0, pulso));
            if !(a.saldo.is_finite() && a.upnl.is_finite()) {
                return None;
            }
            activos.insert(
                a.activo.clone(),
                Activo {
                    saldo: a.saldo,
                    upnl: a.upnl,
                    fx,
                    marca: a.marca_ms,
                },
            );
        }
        (eq.is_finite() && bruta.is_finite()).then_some(Self {
            seq,
            revision,
            origen,
            eq,
            bruta,
            activos,
        })
    }

    fn cuenta(&self) -> Cuenta {
        (self.revision.era, self.revision.sesion)
    }
}

#[derive(Clone, Copy, Default)]
struct Acumulados {
    pasos: u64,
    trading: f64,
    reval: f64,
    flujo: f64,
    suma_abs: f64,
}

impl Acumulados {
    fn paso(mut self, a: &Foto, b: &Foto, coverage: Option<&Cobertura>) -> Option<Self> {
        if a.seq >= b.seq || !a.activos.keys().eq(b.activos.keys()) {
            return None;
        }
        let mut cambio = false;
        for (nombre, prev) in &a.activos {
            let cur = b.activos.get(nombre)?;
            let cambio_saldo = cur.saldo != prev.saldo;
            let flujo = if cur.marca == prev.marca && !cambio_saldo {
                0.0
            } else {
                coverage?.flujo(nombre, prev.marca, cur.marca, cambio_saldo)?
            };
            let inerte =
                cur.saldo == 0.0 && prev.saldo == 0.0 && cur.upnl == 0.0 && prev.upnl == 0.0;
            if !cambio_saldo
                && cur.upnl == prev.upnl
                && (inerte || cur.fx == prev.fx)
                && flujo == 0.0
            {
                continue;
            }
            let (prev_fx, cur_fx) = prev.fx.zip(cur.fx)?;
            cambio = true;
            let trading = ((cur.saldo - prev.saldo) - flujo) * prev_fx;
            let upnl = (cur.upnl - prev.upnl) * prev_fx;
            let reval = (cur.saldo + cur.upnl) * (cur_fx - prev_fx);
            let flujo = flujo * prev_fx;
            self.trading += trading + upnl;
            self.reval += reval;
            self.flujo += flujo;
            self.suma_abs += [
                prev.saldo * prev_fx,
                prev.upnl * prev_fx,
                cur.saldo * cur_fx,
                cur.upnl * cur_fx,
                trading,
                upnl,
                reval,
                flujo,
            ]
            .into_iter()
            .map(f64::abs)
            .sum::<f64>();
        }
        self.pasos += u64::from(cambio);
        [self.trading, self.reval, self.flujo, self.suma_abs]
            .into_iter()
            .all(f64::is_finite)
            .then_some(self)
    }
}

pub(super) fn cerrar(
    estado: &mut EstadoSombra<impl FnMut(String)>,
    fotos: Vec<Foto>,
    ingresos: Ingresos,
    fotos_ausentes: BTreeMap<Cuenta, u64>,
    cola_incompleta: bool,
) {
    let mut origen = None;
    let mut anterior = None;
    let mut libro = Err("sin_foto");
    for foto in &fotos {
        let cobertura = ingresos.cuentas.get(&foto.cuenta());
        if origen.is_none_or(|base: &Foto| base.origen != foto.origen) {
            origen = Some(foto);
            anterior = None;
            libro = match cobertura {
                _ if cola_incompleta => Err("cola_incompleta"),
                Some(c) if c.conflicto => Err("ingreso_conflictivo"),
                Some(c) if !c.rangos.is_empty() => Ok(Acumulados::default()),
                _ => Err("sin_ingresos"),
            };
        }
        if fotos_ausentes
            .get(&foto.cuenta())
            .is_some_and(|seq| *seq < foto.seq)
        {
            libro = Err("foto_anterior_ausente");
        }
        if let Some(previa) = anterior {
            libro =
                libro.and_then(|a| a.paso(previa, foto, cobertura).ok_or("tramo_sin_evidencia"));
        }
        anterior = Some(foto);
        let (seq, rev) = (foto.seq, foto.revision.orden);
        let llave = format!("seq={seq} rev={rev}");
        if let (Some(base), Ok(a)) = (origen, libro) {
            let (pasos, origen) = (a.pasos, foto.origen);
            let suma = a.trading + a.reval + a.flujo;
            let tol = 2.0 * f64::EPSILON * a.suma_abs;
            estado.linea(
                "cierre",
                format!("{llave} origen={origen} pasos={pasos} cobertura=completa"),
            );
            estado.linea(
                "residuo",
                format!(
                    "{llave} tol={} r={} pub={}",
                    numero(Some(tol)),
                    numero(Some(foto.bruta - base.bruta - suma)),
                    numero(Some(foto.eq - base.eq - suma)),
                ),
            );
            estado.linea(
                "libro",
                format!(
                    "{llave} trading={} reval={} flujo={}",
                    numero(Some(a.trading)),
                    numero(Some(a.reval)),
                    numero(Some(a.flujo))
                ),
            );
        } else {
            let causa = libro.err().unwrap_or("sin_foto");
            estado.linea(
                "cierre",
                format!("{llave} cobertura=pendiente causa={causa}"),
            );
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::time::Instant;

    fn foto(seq: u64, saldo: f64, fx: f64, marca: u64) -> Foto {
        Foto {
            seq,
            revision: RevisionCarteraF1 {
                orden: seq,
                era: 1,
                sesion: 1,
                socket: 1,
                mono: Instant::now(),
            },
            origen: 1,
            eq: saldo * fx,
            bruta: saldo * fx,
            activos: BTreeMap::from([(
                "BTC".into(),
                Activo {
                    saldo,
                    upnl: 0.0,
                    fx: Some(fx),
                    marca: Some(marca),
                },
            )]),
        }
    }

    #[test]
    fn flujo_tardio_se_imputa_una_vez_al_intervalo_y_fx_originales() {
        let a = foto(1, 100.0, 1.0, 100);
        let b = foto(2, 120.0, 1.0, 200);
        let c = foto(3, 120.0, 2.0, 300);
        let mut cobertura = Cobertura::default();
        assert!(
            Acumulados::default()
                .paso(&a, &b, Some(&cobertura))
                .is_none()
        );
        cobertura.rangos.push((100, 300));
        cobertura.flujos.insert(
            8,
            Flujo {
                activo: "BTC".into(),
                tipo: "TRANSFER".into(),
                simbolo: String::new(),
                operacion: String::new(),
                marca: 200,
                importe: 20.0,
            },
        );
        let paso = Acumulados::default()
            .paso(&a, &b, Some(&cobertura))
            .unwrap();
        assert_eq!(paso.trading, 0.0);
        assert_eq!(paso.flujo, 20.0);
        let paso = paso.paso(&b, &c, Some(&cobertura)).unwrap();
        assert_eq!(paso.flujo, 20.0);
        assert_eq!(paso.trading, 0.0);
        assert_eq!(paso.reval, 120.0);
    }
}
