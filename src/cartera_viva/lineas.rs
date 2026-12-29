use super::*;
#[derive(Default)]
struct Envios {
    aceptadas: u64,
    dudosas: u64,
    turno: u64,
    rechazos: BTreeMap<i64, u64>,
}
#[derive(Default)]
struct Hora {
    pico: f64,
    descubierto: f64,
    segundos: u64,
    racha: u64,
    hueco: u64,
    incompleta: bool,
    envios: [Envios; 2],
}
#[derive(Default)]
struct Dinero {
    realizado: f64,
    comisiones: f64,
    pagos: f64,
    perdido: bool,
    operaciones: i64,
}
#[derive(Default)]
pub(super) struct Acta {
    inicio: u64,
    ultimo: u64,
    desde: u64,
    motores: usize,
    hora: Hora,
    continuo: u64,
    partes: [(u64, f64, f64, f64); 2],
    inicial: Option<(f64, f64)>,
    cierre: Option<(f64, f64)>,
    dinero: Dinero,
    canal: bool,
    /// La última vez que se miró la cuenta no contestó: lo que se apunte de ella es de antes.
    muda: bool,
    #[cfg(test)]
    ultimo_cuadre: Option<bool>,
}
impl Acta {
    pub(super) fn iniciar(&mut self, t: u64, dos: bool) {
        if self.motores != 0 {
            return;
        }
        self.motores = 1 + usize::from(dos);
        self.inicio = t;
        self.ultimo = t;
        self.desde = t;
    }
    fn medir(&mut self, t: u64) {
        let mut capital = f64::INFINITY;
        let (mut bruto, mut libre) = (0., 0.);
        for &(lectura, c, b, d) in &self.partes[..self.motores] {
            if lectura == 0 {
                self.hora.incompleta |= t > self.ultimo;
                return;
            }
            self.hora.hueco = self.hora.hueco.max(t.saturating_sub(lectura));
            capital = capital.min(c);
            bruto += b;
            libre += d;
        }
        let lapso = t - self.ultimo;
        self.hora.pico = self.hora.pico.max(bruto / capital);
        self.hora.descubierto = self.hora.descubierto.max(libre);
        if libre > 0. {
            self.hora.segundos += lapso
        }
        self.continuo = if libre > 2. * capital {
            self.continuo + lapso
        } else {
            0
        };
        self.hora.racha = self.hora.racha.max(self.continuo);
    }
    pub(super) fn avanzar(&mut self, t: u64, fin: bool) {
        if self.motores == 0 {
            return;
        }
        if fin && t <= self.inicio {
            if self.inicio > self.desde {
                self.cerrar(self.inicio)
            }
            return;
        }
        let t = t.max(self.ultimo);
        loop {
            let corte = (self.inicio / HORA_MS + 1) * HORA_MS;
            let hasta = t.min(corte);
            self.medir(hasta);
            self.ultimo = hasta;
            if hasta < corte && !fin {
                break;
            }
            let a = self.inicio;
            let h = std::mem::take(&mut self.hora);
            println!("TRAMO {a} {hasta} veces={:.10} descubierto={:.8} segundos={} racha={} hueco={} completo={}",h.pico,h.descubierto,h.segundos as f64/1000.,h.racha as f64/1000.,h.hueco as f64/1000.,!h.incompleta);
            for (motor, e) in ["Seis", "Bolsa"].iter().zip(h.envios).take(self.motores) {
                let n = e.aceptadas + e.dudosas + e.rechazos.values().sum::<u64>();
                println!("ENVIOS {a} {hasta} motor={motor} mandadas={n} aceptadas={} rechazadas={:?} dudosas={} sin_turno={}",e.aceptadas,e.rechazos,e.dudosas,e.turno);
            }
            self.inicio = hasta;
            if (fin && hasta == t) || [0, 5 * HORA_MS].contains(&(hasta % MS_POR_DIA_UTC)) {
                self.cerrar(hasta)
            }
            if hasta == t {
                break;
            }
        }
    }
    fn cuadra(&self, d: &Dinero, falta: f64) -> bool {
        self.canal && !self.muda && !d.perdido && d.operaciones == 0 && falta.abs() <= 0.01
    }
    fn cerrar(&mut self, t: u64) {
        let d = std::mem::take(&mut self.dinero);
        let a = std::mem::replace(&mut self.desde, t);
        if let (Some((i, p)), Some((f, u))) = (self.inicial, self.cierre) {
            let falta = i + d.realizado - d.comisiones - d.pagos + u - p - f;
            let bien = self.cuadra(&d, falta);
            #[cfg(test)]
            {
                self.ultimo_cuadre = Some(bien);
            }
            println!("CIERRE {a} {t} inicial={i:.8} realizado={:.8} comisiones={:.8} pagos={:.8} previo={p:.8} abierto={u:.8} final={f:.8} falta={falta:.8} completo={bien}",d.realizado,d.comisiones,d.pagos);
        } else {
            println!("CIERRE {a} {t} completo=false")
        }
        self.inicial = self.cierre;
        self.canal = false;
    }
    pub(super) fn corte(&mut self) {
        self.dinero.perdido = true;
        self.canal = false
    }
    pub(super) fn aviso(&mut self, v: &Value) {
        let Some(t) = v["T"].as_u64() else {
            self.corte();
            return;
        };
        if t < self.desde || t > self.ultimo.saturating_add(MS_POR_DIA_UTC) {
            self.corte();
            return;
        }
        self.avanzar(t, false);
        let d = &mut self.dinero;
        let o = &v["o"];
        if v["e"] == "ORDER_TRADE_UPDATE" {
            if o["x"] != "TRADE" {
                return;
            }
            let (Ok(r), Ok(n)) = (numero(&o["rp"]), numero(&o["n"])) else {
                d.perdido = true;
                return;
            };
            d.perdido |= n != 0. && o["N"] != "USDT" && o["N"] != "USDC";
            d.realizado += r;
            d.comisiones += n;
            d.operaciones += 1;
        } else {
            let a = &v["a"];
            if a["m"] == "ORDER" {
                d.operaciones -= 1;
                return;
            }
            let Some(filas) = a["B"]
                .as_array()
                .filter(|f| !f.is_empty() && a["m"] == "FUNDING_FEE")
            else {
                d.perdido = true;
                return;
            };
            for f in filas {
                if f["a"] != "USDT" && f["a"] != "USDC" {
                    d.perdido = true
                }
                if let Ok(x) = numero(&f["bc"]) {
                    d.pagos -= x
                } else {
                    d.perdido = true
                }
            }
        }
    }
    pub(super) fn acuse(&mut self, t: u64, j: usize, r: &Resultado<Respuesta>) {
        self.avanzar(t, false);
        let e = &mut self.hora.envios[j];
        match r {
            Ok(Respuesta::SinTurno) => e.turno += 1,
            Ok(Respuesta::Corregida) => *e.rechazos.entry(-1021).or_default() += 1,
            Ok(Respuesta::Rechazada(k)) => *e.rechazos.entry(*k).or_default() += 1,
            Ok(Respuesta::Parte { .. } | Respuesta::EnLibro(..)) => e.aceptadas += 1,
            _ => e.dudosas += 1,
        }
    }
}
impl Comun {
    pub(super) fn muestra(&mut self, t: u64, j: usize, foto: Option<&Cuenta>, privado: bool) {
        let principal = j + 1 == self.acta.motores;
        // Si no contesta, el día que se cierre ahora no cuadra. Que vuelva a contestar sólo vale de ahí en adelante.
        if principal && foto.is_none() {
            self.acta.muda = true;
        }
        self.acta.avanzar(t, false);
        let Some(c) = foto else { return };
        if principal {
            self.acta.muda = true;
        }
        let (mut bruto, mut libre) = (0., 0.);
        if c.dobles || !c.patrimonio.is_finite() || c.patrimonio <= 0. {
            self.acta.hora.incompleta = true;
            return;
        }
        for (s, &q) in &c.posiciones {
            let Some(p) = self.marca(s, t).or_else(|| c.marcas.get(s).copied()) else {
                self.acta.hora.incompleta = true;
                return;
            };
            bruto += q.abs() * p;
            if !self.cubierta(s, q, t) {
                libre += q.abs() * p
            }
        }
        let a = &mut self.acta;
        a.partes[j] = (a.ultimo, c.patrimonio, bruto, libre);
        if j + 1 == a.motores {
            a.muda = false;
            a.canal |= privado;
            a.cierre = Some((c.patrimonio, c.flotante));
            a.inicial = a.inicial.or(a.cierre);
        }
        a.medir(a.ultimo);
    }
}
#[cfg(test)]
mod pruebas {
    use super::*;
    #[test]
    fn con_la_cuenta_muda_el_dia_no_cuadra() {
        let mut estado = Comun::default();
        let c = Cuenta {
            patrimonio: 50.,
            ..Default::default()
        };
        estado.acta.iniciar(1000, true);
        for (j, foto, cuadra) in [
            (0, Some(&c), false),
            (1, Some(&c), true),
            (0, None, true),
            (1, None, false),
            (0, Some(&c), false),
            (1, Some(&c), true),
        ] {
            estado.muestra(2000, j, foto, true);
            assert_eq!(estado.acta.cuadra(&Dinero::default(), 0.), cuadra);
        }
    }
    #[test]
    fn recuperar_despues_no_certifica_ayer() {
        for corte in [MS_POR_DIA_UTC, 5 * HORA_MS] {
            for (antes, ahora) in [(false, true), (true, false), (true, true)] {
                let mut e = Comun::default();
                let c = Cuenta {
                    patrimonio: 50.,
                    ..Default::default()
                };
                e.acta.iniciar(corte - 3000, true);
                e.muestra(corte - 3000, 1, Some(&c), true);
                e.muestra(corte - 1000, 1, antes.then_some(&c), true);
                e.muestra(corte + 1, 1, ahora.then_some(&c), true);
                assert_eq!(e.acta.ultimo_cuadre, Some(antes && ahora));
                assert_eq!(e.acta.muda, !ahora);
            }
        }
    }
    #[test]
    fn descubre_el_pico_entre_dos_horas() {
        let mut estado = Comun::default();
        let mut c = Cuenta {
            patrimonio: 50.,
            ..Default::default()
        };
        estado.acta.iniciar(1000, false);
        estado.muestra(1000, 0, Some(&c), true);
        c.posiciones.insert("A".into(), 3.);
        c.marcas.insert("A".into(), 50.);
        estado.muestra(2000, 0, Some(&c), true);
        c.posiciones.clear();
        estado.muestra(63001, 0, Some(&c), true);
        estado.muestra(3500000, 0, Some(&c), true);
        assert_eq!(estado.acta.hora.pico, 3.);
        assert_eq!(estado.acta.hora.racha, 61001);
        assert_eq!(estado.acta.hora.segundos, 61001);
    }
    #[test]
    fn concilia_avisos_y_detecta_un_corte() {
        let mut a = Acta::default();
        a.iniciar(1000, false);
        a.aviso(&serde_json::json!({"T":2000,"e":"ORDER_TRADE_UPDATE","o":{"x":"TRADE","rp":"3","n":"0.25","N":"USDT"}}));
        assert_ne!(a.dinero.operaciones, 0);
        a.aviso(&serde_json::json!({"T":2000,"e":"ACCOUNT_UPDATE","a":{"m":"ORDER"}}));
        a.aviso(&serde_json::json!({"T":3000,"e":"ACCOUNT_UPDATE","a":{"m":"FUNDING_FEE","B":[{"a":"USDT","bc":"-0.15"}]}}));
        assert_eq!(a.dinero.operaciones, 0);
        assert_eq!(
            (100.0_f64 * (50. + a.dinero.realizado - a.dinero.comisiones - a.dinero.pagos + 1.))
                .round(),
            5360.
        );
        a.corte();
        assert!(a.dinero.perdido);
    }
    #[test]
    fn mantiene_racha_al_cambiar_la_hora_y_separa_los_envios() {
        let mut e = Comun::default();
        let mut c = Cuenta {
            patrimonio: 50.,
            ..Default::default()
        };
        c.posiciones.insert("A".into(), 1.);
        c.marcas.insert("A".into(), 101.);
        e.acta.iniciar(HORA_MS - 30000, false);
        e.muestra(HORA_MS - 30000, 0, Some(&c), true);
        e.muestra(HORA_MS + 30001, 0, Some(&c), true);
        assert_eq!(e.acta.hora.racha, 60001);
        assert_eq!(e.acta.hora.segundos, 30001);
        let t = HORA_MS + 31000;
        e.acta.acuse(t, 0, &Ok(Respuesta::Rechazada(-5022)));
        e.acta.acuse(t, 1, &Ok(Respuesta::SinTurno));
        assert_eq!(e.acta.hora.envios[0].rechazos[&-5022], 1);
        assert_eq!(e.acta.hora.envios[1].turno, 1);
    }
}
