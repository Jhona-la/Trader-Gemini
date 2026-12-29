use super::*;
/// Se mira la cuenta cada minuto como mucho: se perdona una lectura perdida, no dos seguidas.
const CALLADA_MS: u64 = 150_000;
/// Lo que se espera a una cuenta que cuadre con lo que ha llegado, y lo que puede llegar tarde un aviso.
const MARGEN_MS: u64 = 5 * MINUTO_MS;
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
    /// Incluye avisos que se compensan y los de importe cero.
    avisos: u64,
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
    // Por motor, incluso al cambiar de hora. Dos pérdidas inutilizan la última exposición.
    perdidas: [u8; 2],
    #[cfg(test)]
    tramos: Vec<(u64, u64, Hora)>,
    inicial: Option<(f64, f64)>,
    cierre: Option<(f64, f64)>,
    dinero: Dinero,
    canal: bool,
    /// La última vez que se miró la cuenta no contestó: lo que se apunte de ella es de antes.
    muda: bool,
    /// Ha pasado la hora de cerrar el día y falta una cuenta que lo cierre.
    toca: Option<u64>,
    /// El pulso que agotó el plazo no sirve de partida al siguiente periodo.
    vencio: Option<u64>,
    ultimo_cierre: Option<u64>,
    /// Alguna cuenta ha cuadrado ya con la de partida.
    firme: bool,
    #[cfg(test)]
    ultimo_cuadre: Option<bool>,
    #[cfg(test)]
    cierres_prueba: Vec<String>,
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
        let lapso = t - self.ultimo;
        let mut cubierto = lapso;
        let mut capital = f64::INFINITY;
        let (mut bruto, mut libre) = (0., 0.);
        let mut simultaneas = true;
        for (j, &(lectura, c, b, d)) in self.partes[..self.motores].iter().enumerate() {
            // También interesa el hueco del otro motor cuando éste perdió su exposición.
            if lectura != 0 && lapso > 0 {
                self.hora.hueco = self.hora.hueco.max(t.saturating_sub(lectura));
            }
            if lectura == 0 || self.perdidas[j] >= 2 {
                cubierto = 0;
                simultaneas = false;
                continue;
            }
            simultaneas &= lectura == t;
            let vence = lectura.saturating_add(CALLADA_MS);
            cubierto = cubierto.min(vence.saturating_sub(self.ultimo));
            capital = capital.min(c);
            bruto += b;
            libre += d;
        }
        // En el mismo instante, no mezclar la foto nueva de uno con la anterior del otro.
        if cubierto > 0 || simultaneas {
            self.hora.pico = self.hora.pico.max(bruto / capital);
            self.hora.descubierto = self.hora.descubierto.max(libre);
        }
        if cubierto > 0 {
            if libre > 0. {
                self.hora.segundos += cubierto
            }
            self.continuo = if libre > 2. * capital {
                self.continuo + cubierto
            } else {
                0
            };
            self.hora.racha = self.hora.racha.max(self.continuo);
        }
        // Una exposición sólo acredita la racha hasta el primer vencimiento.
        if cubierto < lapso {
            self.hora.incompleta = true;
            self.continuo = 0;
        }
    }
    pub(super) fn avanzar(&mut self, t: u64, fin: bool) {
        if self.motores == 0 {
            return;
        }
        let t = t.max(self.ultimo);
        if fin && t <= self.inicio {
            if self.inicio > self.desde || self.hay_novedades() {
                self.cerrar(self.inicio, self.toca.is_none())
            }
            return;
        }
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
            for (motor, e) in ["Seis", "Bolsa"].iter().zip(&h.envios).take(self.motores) {
                let n = e.aceptadas + e.dudosas + e.rechazos.values().sum::<u64>();
                println!("ENVIOS {a} {hasta} motor={motor} mandadas={n} aceptadas={} rechazadas={:?} dudosas={} sin_turno={}",e.aceptadas,e.rechazos,e.dudosas,e.turno);
            }
            #[cfg(test)]
            {
                self.tramos.push((a, hasta, h));
            }
            self.inicio = hasta;
            if [0, 5 * HORA_MS].contains(&(hasta % MS_POR_DIA_UTC)) {
                self.toca.get_or_insert(hasta);
            }
            if fin && hasta == t && (self.ultimo_cierre != Some(hasta) || self.hay_novedades()) {
                // Si aún falta una cuenta del nuevo periodo, la de antes no certifica el corte.
                self.cerrar(hasta, self.toca.is_none())
            }
            if hasta == t {
                break;
            }
        }
        // Se avanza por muestras, avisos y acuses, siempre antes de contabilizar el pulso.
        self.vence(self.ultimo);
    }
    fn hay_movimientos(&self) -> bool {
        self.dinero.avisos != 0 || self.dinero.perdido
    }
    fn hay_novedades(&self) -> bool {
        self.hay_movimientos()
            || (self.inicial.is_some() && (self.muda || self.inicial != self.cierre))
    }
    /// Lo que falta para que el dinero cuadre, y si cuadra de verdad.
    fn cuadra(&self) -> Option<(f64, bool)> {
        let ((i, p), (f, u), d) = (self.inicial?, self.cierre?, &self.dinero);
        let falta = i + d.realizado - d.comisiones - d.pagos + u - p - f;
        let entero = self.canal && !self.muda && !d.perdido && d.operaciones == 0;
        Some((falta, entero && falta.abs() <= 0.01))
    }
    /// Contesta la cuenta principal. El día no se corta por la hora de cada aviso, sino por lo que había llegado: lo cierra la
    /// primera de después que cuadra, y lo que llegue más tarde cuenta en el siguiente.
    fn mira(&mut self, t: u64, foto: (f64, f64), privado: bool) {
        if self.vencio == Some(t) {
            return;
        }
        self.muda = false;
        self.canal |= privado;
        self.cierre = Some(foto);
        if self.cuadra().is_some_and(|(_, bien)| bien) {
            self.firme = true;
            if self.toca.is_some() {
                self.cerrar(t, true);
                self.canal = privado;
            }
        } else if !self.firme {
            // Lo que llegó antes de tener de dónde partir puede venir ya dentro: se parte de ésta, hasta que otra cuadre con ella
            // Antes de adoptar una nueva base, documentar también los movimientos no conciliados.
            if self.toca.is_some() || self.hay_movimientos() {
                self.cerrar(t, false);
            }
            (self.desde, self.inicial, self.canal) = (t, Some(foto), privado);
            self.dinero = Dinero::default();
        }
    }
    /// Si en cinco minutos ninguna cuadra, o ninguna contesta, se dice y se vuelve a empezar.
    fn vence(&mut self, t: u64) {
        if self.toca.is_some_and(|corte| t >= corte + MARGEN_MS) {
            self.cerrar(t, false);
            self.vencio = Some(t);
        }
    }
    fn cerrar(&mut self, t: u64, vale: bool) {
        self.ultimo_cierre = Some(t);
        let cuadra = self.cuadra();
        self.toca = None;
        let d = std::mem::take(&mut self.dinero);
        let a = std::mem::replace(&mut self.desde, t);
        let bien = vale && cuadra.is_some_and(|(_, bien)| bien);
        #[cfg(test)]
        {
            self.ultimo_cuadre = Some(bien);
        }
        let linea = match (self.inicial, self.cierre, cuadra) {
            (Some((i, p)), Some((f, u)), Some((falta, _))) => format!(
                "CIERRE {a} {t} inicial={i:.8} realizado={:.8} comisiones={:.8} pagos={:.8} previo={p:.8} abierto={u:.8} final={f:.8} falta={falta:.8} completo={bien}",
                d.realizado, d.comisiones, d.pagos
            ),
            _ => format!(
                "CIERRE {a} {t} sin_base={} realizado={:.8} comisiones={:.8} pagos={:.8} operaciones={} avisos={} perdido={} completo=false",
                self.inicial.is_none(),
                d.realizado,
                d.comisiones,
                d.pagos,
                d.operaciones,
                d.avisos,
                d.perdido
            ),
        };
        println!("{linea}");
        #[cfg(test)]
        self.cierres_prueba.push(linea);
        // Una cuenta que no cuadra no vale para empezar el siguiente: lo que cambió antes sería de hoy
        (self.inicial, self.firme) = (self.cierre.filter(|_| bien), bien);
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
        if t + MARGEN_MS < self.desde || t > self.ultimo.saturating_add(MS_POR_DIA_UTC) {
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
            d.avisos += 1;
            d.realizado += r;
            d.comisiones += n;
            d.operaciones += 1;
        } else {
            d.avisos += 1;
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
        // Si no contesta, lo último que se sabe de ella no cierra el día: lo cerrará la próxima que conteste.
        if principal && foto.is_none() {
            self.acta.muda = true;
        }
        self.acta.avanzar(t, false);
        self.apunta(j, foto, privado);
        self.acta.vence(self.acta.ultimo);
    }
    fn apunta(&mut self, j: usize, foto: Option<&Cuenta>, privado: bool) {
        let (principal, t) = (j + 1 == self.acta.motores, self.acta.ultimo);
        let Some(c) = foto else {
            let n = &mut self.acta.perdidas[j];
            *n = n.saturating_add(1);
            self.acta.hora.incompleta |= *n >= 2;
            return;
        };
        if principal {
            self.acta.muda = true;
        }
        let (mut bruto, mut libre) = (0., 0.);
        if c.dobles || !c.patrimonio.is_finite() || c.patrimonio <= 0. {
            self.acta.perdidas[j] = 2;
            self.acta.hora.incompleta = true;
            return;
        }
        for (s, &q) in &c.posiciones {
            let Some(p) = self
                .marca(s, t)
                .or_else(|| c.marcas.get(s).copied())
                .filter(|p| p.is_finite() && *p > 0.)
            else {
                self.acta.perdidas[j] = 2;
                self.acta.hora.incompleta = true;
                return;
            };
            bruto += q.abs() * p;
            if !self.cubierta(s, q, t) {
                libre += q.abs() * p
            }
        }
        let a = &mut self.acta;
        a.perdidas[j] = 0;
        a.partes[j] = (a.ultimo, c.patrimonio, bruto, libre);
        if principal {
            a.mira(t, (c.patrimonio, c.flotante), privado);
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
            let bien = estado.acta.cuadra().is_some_and(|(_, bien)| bien);
            assert_eq!(bien, cuadra);
        }
    }
    fn llena(t: u64, gana: &str) -> [Value; 2] {
        let o = serde_json::json!({"x":"TRADE","rp":gana,"n":"0","N":"USDT"});
        [
            serde_json::json!({"T":t,"e":"ORDER_TRADE_UPDATE","o":o}),
            serde_json::json!({"T":t,"e":"ACCOUNT_UPDATE","a":{"m":"ORDER"}}),
        ]
    }
    fn con(patrimonio: f64) -> Cuenta {
        Cuenta {
            patrimonio,
            ..Default::default()
        }
    }
    /// Una cuenta de 50 que ya ha cuadrado una vez, tres segundos antes de ese corte.
    fn firme(corte: u64) -> Comun {
        let mut e = Comun::default();
        e.acta.iniciar(corte - 4000, true);
        e.muestra(corte - 4000, 1, Some(&con(50.)), true);
        e.muestra(corte - 3000, 1, Some(&con(50.)), true);
        assert!(e.acta.firme);
        e
    }
    #[test]
    fn el_plazo_del_dia_vence_antes_de_la_foto_que_cuadra() {
        for corte in [MS_POR_DIA_UTC, 5 * HORA_MS] {
            for espera in [MARGEN_MS - 1, MARGEN_MS, MARGEN_MS + 1] {
                let mut e = firme(corte);
                let t = corte + espera;
                e.muestra(corte + 1, 1, None, true);
                e.muestra(t, 1, Some(&con(50.)), true);
                let a_tiempo = espera < MARGEN_MS;
                assert_eq!(e.acta.ultimo_cuadre, Some(a_tiempo));
                assert_eq!(e.acta.firme, a_tiempo);
                assert_eq!(e.acta.inicial, a_tiempo.then_some((50., 0.)));
                assert_eq!(e.acta.toca, None);
                e.acta.ultimo_cuadre = None;
                e.acta.avanzar(t, true);
                assert_eq!(e.acta.ultimo_cuadre, None);
            }
        }
    }
    #[test]
    fn una_foto_auxiliar_no_certifica_el_corte_al_terminar() {
        for corte in [MS_POR_DIA_UTC, 5 * HORA_MS] {
            for (espera, fin) in [(0, 0), (MINUTO_MS, MINUTO_MS + 1000)] {
                let mut e = firme(corte);
                e.muestra(corte + espera, 0, Some(&con(50.)), true);
                assert_eq!(e.acta.toca, Some(corte));
                e.acta.avanzar(corte + fin, true);
                assert_eq!(e.acta.ultimo_cuadre, Some(false));
                assert_eq!(e.acta.inicial, None);
            }
        }
    }
    #[test]
    fn aunque_solo_lleguen_avisos_o_acuses_el_cierre_vence() {
        let corte = MS_POR_DIA_UTC;
        let t = corte + MARGEN_MS;
        for aviso in [true, false] {
            let mut e = firme(corte);
            if aviso {
                for v in llena(t, "2") {
                    e.acta.aviso(&v);
                }
                assert_eq!(e.acta.dinero.realizado, 2.);
                assert_eq!(e.acta.dinero.operaciones, 0);
            } else {
                e.acta.acuse(t, 1, &Ok(Respuesta::SinTurno));
            }
            assert_eq!(e.acta.ultimo_cuadre, Some(false));
            e.muestra(t, 1, Some(&con(52.)), true);
            assert_eq!(e.acta.inicial, None);
            e.muestra(t + 1, 1, Some(&con(52.)), true);
            assert_eq!(e.acta.inicial, Some((52., 0.)));
            assert!(!e.acta.firme);
            e.muestra(t + 2, 1, Some(&con(52.)), true);
            assert!(e.acta.firme);
        }
    }
    #[test]
    fn terminar_sin_corte_pendiente_conserva_el_cuadre() {
        let corte = MS_POR_DIA_UTC;
        let mut e = firme(corte);
        e.acta.avanzar(corte - 1000, true);
        assert_eq!(e.acta.ultimo_cuadre, Some(true));
    }
    #[test]
    fn un_par_sin_base_se_desglosa_antes_de_reanclar_o_terminar() {
        for corte in [MS_POR_DIA_UTC, 5 * HORA_MS] {
            let t = corte + MARGEN_MS;
            for fin in [true, false] {
                let mut e = firme(corte);
                for v in llena(t, "2") {
                    e.acta.aviso(&v);
                }
                e.muestra(t, 1, Some(&con(52.)), true);
                assert_eq!(e.acta.cierres_prueba.len(), 1);
                let hasta = if fin { t } else { t + 1 };
                if fin {
                    e.acta.avanzar(hasta, true);
                } else {
                    e.muestra(hasta, 1, Some(&con(52.)), true);
                    assert_eq!(e.acta.inicial, Some((52., 0.)));
                    assert!(!e.acta.firme);
                }
                let serie = &e.acta.cierres_prueba;
                assert_eq!(serie.len(), 2);
                assert_eq!(
                    serie[0],
                    format!(
                        "CIERRE {} {t} inicial=50.00000000 realizado=0.00000000 comisiones=0.00000000 pagos=0.00000000 previo=0.00000000 abierto=0.00000000 final=50.00000000 falta=0.00000000 completo=false",
                        corte - 4000
                    )
                );
                assert_eq!(
                    serie[1],
                    format!(
                        "CIERRE {t} {hasta} sin_base=true realizado=2.00000000 comisiones=0.00000000 pagos=0.00000000 operaciones=0 avisos=2 perdido=false completo=false"
                    )
                );
                assert_eq!(e.acta.dinero.avisos, 0);
                if !fin {
                    e.muestra(t + 2, 1, Some(&con(52.)), true);
                    assert!(e.acta.firme);
                    assert_eq!(e.acta.cierres_prueba.len(), 2);
                }
            }
        }
    }
    #[test]
    fn al_final_se_distingue_una_foto_distinta_en_el_mismo_instante() {
        let corte = MS_POR_DIA_UTC;
        for t in [corte, corte + 1] {
            for (saldo, cambio) in [(49., true), (50., false)] {
                let mut e = firme(corte);
                e.muestra(t, 1, Some(&con(50.)), true);
                e.muestra(t, 1, Some(&con(saldo)), true);
                e.acta.avanzar(t, true);
                let serie = &e.acta.cierres_prueba;
                assert!(serie[0].ends_with("final=50.00000000 falta=0.00000000 completo=true"));
                if cambio {
                    assert_eq!(serie.len(), 2);
                    assert_eq!(
                        serie[1],
                        format!(
                            "CIERRE {t} {t} inicial=50.00000000 realizado=0.00000000 comisiones=0.00000000 pagos=0.00000000 previo=0.00000000 abierto=0.00000000 final=49.00000000 falta=1.00000000 completo=false"
                        )
                    );
                } else {
                    assert_eq!(serie.len(), 1);
                }
            }
        }
    }
    #[test]
    fn antes_del_limite_el_par_se_concilia_una_sola_vez() {
        let corte = 5 * HORA_MS;
        let t = corte + MARGEN_MS - 1;
        let mut e = firme(corte);
        for v in llena(t, "2") {
            e.acta.aviso(&v);
        }
        e.muestra(t, 1, Some(&con(52.)), true);
        e.acta.avanzar(t, true);
        let serie = &e.acta.cierres_prueba;
        assert_eq!(serie.len(), 1);
        assert!(serie[0].contains("realizado=2.00000000"));
        assert!(serie[0].ends_with("final=52.00000000 falta=0.00000000 completo=true"));
    }
    #[test]
    fn incluso_un_par_de_importe_cero_deja_constancia_sin_base() {
        let corte = MS_POR_DIA_UTC;
        let t = corte + MARGEN_MS;
        let mut e = firme(corte);
        for v in llena(t, "0") {
            e.acta.aviso(&v);
        }
        e.acta.avanzar(t, true);
        let serie = &e.acta.cierres_prueba;
        assert_eq!(serie.len(), 2);
        assert!(serie[1].contains("sin_base=true realizado=0.00000000"));
        assert!(serie[1].ends_with("operaciones=0 avisos=2 perdido=false completo=false"));
    }
    /// El día se cierra con la primera cuenta de después que cuadra, no con la última de antes ni a la hora en punto.
    #[test]
    fn el_dia_se_cierra_con_lo_que_habia_llegado() {
        for corte in [MS_POR_DIA_UTC, 5 * HORA_MS] {
            let mut e = firme(corte);
            // Se llena algo antes de la hora: la cuenta de antes no lo sabe y la que no contesta tampoco cierra nada
            let avisa = |e: &mut Comun, t, gana| {
                llena(t, gana).iter().for_each(|v| e.acta.aviso(v));
            };
            avisa(&mut e, corte - 100, "2");
            e.muestra(corte + 1, 1, None, true);
            assert_eq!((e.acta.ultimo_cuadre, e.acta.toca), (None, Some(corte)));
            // Una cuenta que aún no lo trae tampoco vale; la siguiente, sí
            e.muestra(corte + 2, 1, Some(&con(50.)), true);
            assert_eq!(e.acta.ultimo_cuadre, None);
            e.muestra(corte + 1000, 1, Some(&con(52.)), true);
            assert_eq!(e.acta.ultimo_cuadre.take(), Some(true));
            assert_eq!((e.acta.toca, e.acta.desde), (None, corte + 1000));
            assert_eq!(e.acta.inicial, Some((52., 0.)));
            // Uno de antes de la hora que llega tarde cuenta en el día nuevo, y no lo estropea
            avisa(&mut e, corte - 50, "3");
            e.muestra(corte + 2000, 1, Some(&con(55.)), true);
            assert!(e.acta.cuadra().is_some_and(|(_, bien)| bien));
            // Uno de hace media hora no se puede dar por bueno
            avisa(&mut e, corte - 30 * MINUTO_MS, "0");
            assert!(e.acta.dinero.perdido);
        }
    }
    /// A los cinco minutos se dice que no, tanto si las cuentas no cuadran como si no contesta ninguna, y aunque el motor que la
    /// lee se haya parado. Lo que cambió hasta entonces no se le apunta al día siguiente.
    #[test]
    fn si_ninguna_cuenta_cuadra_se_dice_a_los_cinco_minutos() {
        let corte = MS_POR_DIA_UTC;
        for (motor, foto) in [(1, Some(con(49.))), (1, None), (0, Some(con(50.)))] {
            let mut e = firme(corte);
            for (t, dice) in [(1, None), (299_999, None), (300_000, Some(false))] {
                e.muestra(corte + t, motor, foto.as_ref(), true);
                assert_eq!(e.acta.ultimo_cuadre, dice, "{motor} {t}");
            }
            assert_eq!((e.acta.toca, e.acta.inicial), (None, None));
            for t in [301_000, 302_000] {
                e.muestra(corte + t, 1, Some(&con(99.)), true);
                assert_eq!(e.acta.inicial, Some((99., 0.)));
                assert_eq!(e.acta.desde, corte + 301_000);
            }
            assert!(e.acta.firme);
        }
    }
    /// Lo que se llena mientras se arranca llega antes de la primera cuenta, o después de una que ya lo traía.
    #[test]
    fn se_parte_de_una_cuenta_que_cuadra() {
        let mut e = Comun::default();
        e.acta.iniciar(1000, false);
        let avisa = |e: &mut Comun, t| llena(t, "2").iter().for_each(|v| e.acta.aviso(v));
        avisa(&mut e, 1100);
        e.muestra(2000, 0, Some(&con(52.)), true);
        assert_eq!(e.acta.dinero.realizado, 0.);
        avisa(&mut e, 1900);
        e.muestra(3000, 0, Some(&con(52.)), true);
        assert_eq!((e.acta.firme, e.acta.desde), (false, 3000));
        e.muestra(4000, 0, Some(&con(52.)), true);
        assert_eq!((e.acta.firme, e.acta.desde), (true, 3000));
        // Desde ahí, lo que no cuadra ya no se perdona
        avisa(&mut e, 4100);
        e.muestra(5000, 0, Some(&con(52.)), true);
        assert_eq!((e.acta.firme, e.acta.desde), (true, 3000));
        e.acta.avanzar(6000, true);
        assert_eq!(e.acta.ultimo_cuadre, Some(false));
    }
    /// Lo que llevaba la cuenta la última vez que contestó no vale para el resto de la hora.
    #[test]
    fn sin_leer_la_cuenta_la_hora_no_esta_completa() {
        for (t, falta) in [(121_000, false), (151_000, false), (151_001, true)] {
            let mut e = Comun::default();
            e.acta.iniciar(1000, false);
            e.muestra(1000, 0, Some(&con(50.)), true);
            e.muestra(t, 0, None, true);
            assert_eq!(e.acta.hora.incompleta, falta, "{t}");
            if falta {
                e.muestra(t + 1, 0, Some(&con(50.)), true);
                assert!(e.acta.hora.incompleta);
            }
        }
    }
    #[test]
    fn una_perdida_se_perdona_dos_se_notan_en_el_tramo_emitido() {
        let h = HORA_MS;
        for doble in [false, true] {
            let mut e = Comun::default();
            let c = con(50.);
            e.acta.iniciar(h - 121_000, true);
            for j in 0..2 {
                e.muestra(h - 121_000, j, Some(&c), true);
            }
            e.muestra(h - 61_000, 0, None, true);
            e.muestra(h - 61_000, 1, Some(&c), true);
            e.muestra(h - 1_000, 0, (!doble).then_some(&c), true);
            e.muestra(h - 1_000, 1, None, true);
            e.muestra(h + 59_000, 0, Some(&c), true);
            assert_eq!(
                e.acta.tramos.last().map(|(_, _, v)| !v.incompleta),
                Some(!doble)
            );
            assert_eq!(e.acta.hora.incompleta, doble);
        }
    }
    #[test]
    fn el_instante_del_corte_pertenece_a_la_hora_nueva() {
        let h = HORA_MS;
        for (segunda, recupera, anterior, nueva) in [
            (h - 1, h, false, true),
            (h - 1, h - 1, false, true),
            (h, h + 1, true, false),
        ] {
            let mut e = Comun::default();
            e.acta.iniciar(h - 121_000, false);
            e.muestra(h - 121_000, 0, Some(&con(50.)), true);
            e.muestra(h - 61_000, 0, None, true);
            e.muestra(segunda, 0, None, true);
            e.muestra(recupera, 0, Some(&con(50.)), true);
            e.acta.avanzar(h + 2, false);
            assert_eq!(
                e.acta.tramos.last().map(|(_, _, v)| !v.incompleta),
                Some(anterior)
            );
            assert_eq!(!e.acta.hora.incompleta, nueva);
        }
    }
    #[test]
    fn la_exposicion_invalida_no_se_arrastra_como_cero() {
        let h = HORA_MS;
        for precio in [
            None,
            Some(0.),
            Some(-1.),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            let mut e = Comun::default();
            let mut c = con(50.);
            e.acta.iniciar(h - 61_000, false);
            e.muestra(h - 61_000, 0, Some(&c), true);
            c.posiciones.insert("A".into(), 2.);
            if let Some(p) = precio {
                c.marcas.insert("A".into(), p);
            }
            e.muestra(h - 1_000, 0, Some(&c), true);
            e.muestra(h + 59_000, 0, Some(&con(50.)), true);
            assert_eq!(
                e.acta.tramos.last().map(|(_, _, v)| !v.incompleta),
                Some(false)
            );
            assert!(e.acta.hora.incompleta);
            assert_eq!(e.acta.perdidas[0], 0);
        }
    }
    #[test]
    fn el_hueco_del_otro_motor_se_mide_y_la_racha_exige_continuidad() {
        let h = HORA_MS;
        let mut libre = con(50.);
        libre.posiciones.insert("A".into(), 3.);
        libre.marcas.insert("A".into(), 50.);
        for corte in [false, true] {
            for orden in [[0, 1], [1, 0]] {
                let mut e = Comun::default();
                e.acta.iniciar(h - 60_000, true);
                let fotos = [libre.clone(), con(50.)];
                for j in orden {
                    e.muestra(h - 60_000, j, Some(&fotos[j]), true);
                }
                e.muestra(h - 40_000, 0, Some(&libre), true);
                let mut dudosa = libre.clone();
                dudosa.dobles = corte;
                e.muestra(h - 20_000, 0, Some(&dudosa), true);
                for j in orden {
                    e.muestra(h, j, Some(&fotos[j]), true);
                }
                e.acta.avanzar(h + 1000, true);
                assert_eq!(e.acta.tramos.len(), 2);
                let (a, b, anterior) = &e.acta.tramos[0];
                assert_eq!((*a, *b, anterior.hueco), (h - 60_000, h, 60_000));
                assert_eq!(anterior.incompleta, corte);
                assert_eq!(anterior.segundos, if corte { 40_000 } else { 60_000 });
                let (a, b, nueva) = &e.acta.tramos[1];
                assert_eq!((*a, *b, nueva.hueco), (h, h + 1000, 1000));
                assert!(!nueva.incompleta);
                assert_eq!(nueva.segundos, 1000);
                assert_eq!(nueva.racha, if corte { 1000 } else { 61_000 });
                assert_eq!((nueva.pico, nueva.descubierto), (3., 150.));
            }
        }
    }
    #[test]
    fn ninguna_foto_caducada_contamina_el_instante_de_recuperacion() {
        let h = HORA_MS;
        for orden in [[0, 1], [1, 0]] {
            for demora in [0, 1] {
                let mut e = Comun::default();
                let c = con(50.);
                e.acta.iniciar(h - 180_000, true);
                for j in 0..2 {
                    e.muestra(h - 180_000, j, Some(&c), true);
                }
                for t in [h - 120_000, h - 60_000] {
                    e.muestra(t, 0, Some(&c), true);
                    e.muestra(t, 1, None, true);
                }
                for j in orden {
                    e.muestra(h + demora, j, Some(&c), true);
                }
                e.acta.avanzar(h + 1000, true);
                assert_eq!(e.acta.tramos.len(), 2);
                let anterior = &e.acta.tramos[0].2;
                let nueva = &e.acta.tramos[1].2;
                assert_eq!((anterior.hueco, anterior.incompleta), (180_000, true));
                assert_eq!(nueva.incompleta, demora > 0);
                assert_eq!(nueva.hueco, if demora == 0 { 1000 } else { 180_001 });
            }
        }
    }
    #[test]
    fn el_vencimiento_solo_acredita_el_prefijo_cubierto() {
        let mut e = Comun::default();
        let mut c = con(50.);
        c.posiciones.insert("A".into(), 3.);
        c.marcas.insert("A".into(), 50.);
        e.acta.iniciar(1000, false);
        e.muestra(1000, 0, Some(&c), true);
        e.muestra(151_001, 0, Some(&c), true);
        assert!(e.acta.hora.incompleta);
        assert_eq!(e.acta.continuo, 0);
        assert_eq!(e.acta.hora.racha, 150_000);
        assert_eq!(e.acta.hora.segundos, 150_000);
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
