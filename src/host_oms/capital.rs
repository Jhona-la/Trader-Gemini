//! Una foto por conciliación. El historial agotado llega más despacio que las fotos.
use super::{OmsSession, OrderExecutor, SessionToken, SnapshotStatus};
use audit_engine::state_validator::{Movimientos, StateValidator};
use execution_engine::{
    income_evidence::IngresosAgotados, order_types::IncomeEntry, puente_cuenta::PuenteCuenta,
};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};
use telemetry_server::telemetry_log;

pub(super) struct Conciliacion {
    puente: Weak<PuenteCuenta>,
    libro: Mutex<Libro>,
    /// Un descuadre firme detiene las entradas. Si no, sólo se escribe.
    congela: bool,
}

/// La financiación puede tardar diez minutos en salir en el historial. Un corte se juzga cuando el historial
/// ya va un cuarto de hora por delante: así ni se avisa sin motivo ni se da por saldado un cargo que falta.
const ASIENTO_MS: u64 = 15 * 60_000;
/// Entre un corte y el siguiente. Dos seguidos sin cuadrar son dos fotos distintas, no dos de la misma.
const ENTRE_CORTES_MS: u64 = 5 * 60_000;

// Binance sólo garantiza la unicidad de tranId dentro de cada incomeType.
type Flujos = HashMap<(String, u64), f64>;

/// `Default` no espera nada: es el de las pruebas.
#[derive(Default)]
struct Libro {
    asiento: u64,
    entre_cortes: u64,
    era: u64,
    base: Option<(u64, f64)>,
    ultimo: u64,
    aplicados: Flujos,
    pendientes: VecDeque<(u64, Option<(f64, u64)>)>,
    validador: StateValidator,
    /// Un descuadre firme se quedó sin explicar al cambiar de base. Lo suelta quien reinicia el motor.
    sin_explicar: bool,
}

// /income ya deduplica las ejecuciones. Para aportes y retiradas manda (incomeType, tranId),
// incluso si la fila reaparece con distinto símbolo. El PnL de esta fuente es bruto.
fn movimientos(
    filas: &[IncomeEntry],
    desde: u64,
    hasta: u64,
    marca: u64,
    aplicados: &Flujos,
) -> Result<(Movimientos, Flujos), &'static str> {
    let mut caja = Movimientos::default();
    let mut externos = HashMap::new();
    // Una comisión pagada en BNB sale del saldo en BNB: aquí sólo se cuadra el de USDT.
    let de_usdt = |f: &&IncomeEntry| f.asset == "USDT" && f.time > desde && f.time <= hasta;
    for f in filas.iter().filter(de_usdt) {
        if f.tran_id == 0 || !f.income.is_finite() {
            return Err("identidad o importe");
        }
        if f.time > marca {
            return Err("saldo anterior al movimiento");
        }
        match f.income_type.as_str() {
            "REALIZED_PNL" => caja.realizado += f.income,
            "FUNDING_FEE" => caja.financiacion += f.income,
            // El cargo de una liquidación y las devoluciones también son dinero que sale o entra por operar.
            "COMMISSION"
            | "COMMISSION_REBATE"
            | "API_REBATE"
            | "REFERRAL_KICKBACK"
            | "FEE_RETURN"
            | "POSITION_LIMIT_INCREASE_FEE"
            | "INSURANCE_CLEAR" => {
                caja.comisiones += super::signed_commission_cost(f.income).ok_or("comisión")?
            }
            // Para el saldo USDT, los cambios de activo y los premios también son
            // entradas o salidas de caja independientes del resultado de la estrategia.
            tipo if risk_engine::drawdown::es_flujo_externo(tipo)
                || matches!(
                    tipo,
                    "AUTO_EXCHANGE"
                        | "CONTEST_REWARD"
                        | "WELCOME_BONUS"
                        | "STRATEGY_UMFUTURES_TRANSFER"
                ) =>
            {
                let clave = (f.income_type.clone(), f.tran_id);
                if let Some(previo) = aplicados
                    .get(&clave)
                    .copied()
                    .or_else(|| externos.insert(clave, f.income))
                {
                    if previo != f.income {
                        return Err("tranId contradictorio");
                    }
                } else if f.income >= 0.0 {
                    caja.ingresos += f.income;
                } else {
                    caja.retiradas -= f.income;
                }
            }
            _ => return Err("clase de movimiento desconocida"),
        }
    }
    Ok((caja, externos))
}

impl Libro {
    fn nuevo() -> Self {
        Self {
            asiento: ASIENTO_MS,
            entre_cortes: ENTRE_CORTES_MS,
            ..Self::default()
        }
    }

    fn corte(&mut self, era: u64, fin: u64, foto: Option<(f64, u64)>) {
        if era != self.era {
            // En la misma cuenta una reconexión no salda una diferencia.
            self.era = era;
            self.pendientes.clear();
            self.validador.sin_dato();
        }
        if fin <= self.ultimo {
            telemetry_log!("[PARIDAD] N/D: corte repetido o atrasado {fin}");
            return;
        }
        let hueco = matches!(self.pendientes.back(), Some((_, None)));
        let pronto = !hueco && fin < self.ultimo.saturating_add(self.entre_cortes);
        if self.base.is_some() && (pronto || hueco && foto.is_none()) {
            return;
        }
        if hueco {
            self.pendientes.pop_back(); // la foto que faltaba ocupa su sitio, con su hora
        }
        self.ultimo = fin;
        if self.base.is_none() {
            self.base = foto.map(|(saldo, marca)| (fin.max(marca), saldo));
            if let Some((ms, saldo)) = self.base {
                telemetry_log!("[PARIDAD] era={era} base USDT={saldo} corte={ms}");
            } else {
                telemetry_log!("[PARIDAD] era={era} N/D: falta saldo inicial USDT con marca");
            }
            return;
        }
        // Ochenta minutos de cortes: el asiento, más varias pasadas del historial que fallen.
        if self.pendientes.len() >= 16 {
            self.pendientes.pop_front();
            self.validador.sin_dato();
            telemetry_log!("[PARIDAD] N/D: historial retrasado, corte descartado");
        }
        self.pendientes.push_back((fin, foto));
        telemetry_log!(
            "[PARIDAD] era={era} corte={fin} saldo/marca={foto:?} pendiente de historial"
        );
    }

    fn resolver(&mut self, tramo: Option<(u64, u64, bool)>, filas: &[IncomeEntry]) {
        // Sin historial esta vez, los cortes esperan a la siguiente.
        let Some((desde, hasta, limpia)) = tramo else {
            return;
        };
        while let Some(&(fin, foto)) = self.pendientes.front() {
            if hasta < fin.saturating_add(self.asiento) {
                break;
            }
            self.pendientes.pop_front();
            let Some((inicio, inicial)) = self.base else {
                break;
            };
            let resultado = (|| {
                let (saldo, marca) = foto.ok_or("foto OMS o saldo USDT sin marca")?;
                if !limpia {
                    return Err("cuarentena en el historial");
                }
                if desde > inicio.saturating_add(1) {
                    // El historial ya no llega a la base y no va a volver: se parte de esta foto. Si faltaba
                    // dinero, sigue faltando aunque desde aquí cuadre todo.
                    self.base = Some((fin.max(marca), saldo));
                    self.sin_explicar |= self.validador.congelado();
                    return Err("el historial no cubre desde la base, base nueva");
                }
                if fin <= inicio || marca > fin {
                    return Err("fuera de orden");
                }
                let (caja, nuevos) = movimientos(filas, inicio, fin, marca, &self.aplicados)?;
                let cuadre = self.validador.conciliar(inicial, saldo, Ok(caja))?;
                // Un descuadre no se convierte en el saldo de partida del próximo corte.
                if cuadre.diferencia.abs() <= 0.01 {
                    self.aplicados.extend(nuevos);
                    self.base = Some((fin, cuadre.esperado));
                }
                Ok((saldo, caja, cuadre))
            })();
            match resultado {
                Ok((saldo, caja, cuadre)) => {
                    telemetry_log!(
                        "[PARIDAD] era={} USDT ({inicio},{fin}] inicial={inicial} {caja:?} saldo={saldo} esperado={:.8} diferencia={:+.8} descuadre_firme={}",
                        self.era, cuadre.esperado, cuadre.diferencia, self.validador.congelado()
                    );
                    if cuadre.diferencia.abs() > 0.01 {
                        break; // el siguiente corte se juzga con otra descarga, no con ésta
                    }
                }
                Err(falta) => {
                    self.validador.sin_dato();
                    telemetry_log!("[PARIDAD] era={} corte={fin} N/D: {falta}", self.era);
                }
            }
        }
    }
}

impl OmsSession {
    pub fn vincular_capital(&self, puente: &Arc<PuenteCuenta>, inicio: u64, congela: bool) {
        let _ = self.capital.set(Conciliacion {
            puente: Arc::downgrade(puente),
            libro: Mutex::new(Libro::nuevo()),
            congela,
        });
        self.cortar_capital(&self.snapshot_token(), SnapshotStatus::Ready, Some(inicio));
    }

    /// Bajo el mutex del relevo, después de soltar la puerta de publicación.
    pub fn reiniciar_capital_por_cambio_de_cuenta(&self) {
        if let Some(c) = self.capital.get() {
            let mut libro = c.libro.lock().unwrap_or_else(|p| p.into_inner());
            *libro = Libro::nuevo();
            self.state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .aumentos_congelados = false;
        }
    }

    pub(super) fn cortar_capital(
        &self,
        token: &SessionToken,
        estado: SnapshotStatus,
        inicio: Option<u64>,
    ) {
        let Some(c) = self.capital.get() else { return };
        if estado == SnapshotStatus::Stale || token.executor().is_paper_trading() {
            return;
        }
        let Some(puente) = c.puente.upgrade() else {
            return;
        };
        let era = puente.era();
        let foto = puente
            .saldo_usdt_de_sesion(token.generation(), inicio.is_some())
            .filter(|(e, _, _)| *e == era && estado == SnapshotStatus::Ready)
            .map(|(_, saldo, marca)| (saldo, marca));
        let fin = inicio.unwrap_or_else(|| token.executor().get_synced_timestamp());
        let mut libro = c.libro.lock().unwrap_or_else(|p| p.into_inner());
        let actual = self.snapshot_token();
        if actual.generation() == token.generation()
            && Arc::ptr_eq(actual.executor(), token.executor())
        {
            libro.corte(era, fin, foto);
        }
    }

    pub fn conciliar_capital(
        &self,
        era: u64,
        ejecutor: &Arc<OrderExecutor>,
        lectura: Option<&IngresosAgotados>,
    ) {
        let Some(c) = self.capital.get() else { return };
        let Some(ticket) = c.puente.upgrade().and_then(|p| p.ticket_de_era(era)) else {
            return;
        };
        let mut libro = c.libro.lock().unwrap_or_else(|p| p.into_inner());
        if libro.era != era || !Arc::ptr_eq(ejecutor, &self.executors.load_full()) {
            return;
        }
        let tramo = lectura.and_then(IngresosAgotados::intervalo_observado);
        libro.resolver(tramo, lectura.map_or(&[], |l| l.entries.as_slice()));
        let mut estado = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if estado.generation == ticket.sesion()
            && Arc::ptr_eq(ejecutor, &self.executors.load_full())
        {
            estado.aumentos_congelados =
                c.congela && (libro.sin_explicar || libro.validador.congelado());
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn fila(id: u64, tipo: &str, importe: f64) -> IncomeEntry {
        IncomeEntry {
            asset: "USDT".into(),
            income_type: tipo.into(),
            income: importe,
            tran_id: id,
            time: 15,
            ..Default::default()
        }
    }

    fn libro() -> Libro {
        let mut libro = Libro::default();
        libro.corte(1, 10, Some((50.0, 9)));
        libro
    }

    #[test]
    fn capital_conversiones_premios_y_traspasos_no_son_pnl() {
        for tipo in [
            "AUTO_EXCHANGE",
            "CONTEST_REWARD",
            "WELCOME_BONUS",
            "CROSS_COLLATERAL_TRANSFER",
            "COIN_SWAP_DEPOSIT",
            "COIN_SWAP_WITHDRAW",
            "STRATEGY_UMFUTURES_TRANSFER",
        ] {
            let abono = fila(7, tipo, 2.0);
            let filas = [
                abono.clone(),
                abono,
                fila(8, tipo, -1.0),
                fila(7, "TRANSFER", 3.0),
            ];
            let (c, _) = movimientos(&filas, 10, 20, 19, &HashMap::new()).unwrap();
            assert_eq!((c.ingresos, c.retiradas), (5.0, 1.0), "{tipo}");
            assert_eq!(
                (c.realizado, c.financiacion, c.comisiones),
                (0.0, 0.0, 0.0),
                "{tipo}"
            );
        }
        // El abono de BFUSD se recibe en Spot. Esta cuenta USD-M no opera opciones.
        for tipo in [
            "BFUSD_REWARD",
            "OPTIONS_PREMIUM_FEE",
            "OPTIONS_SETTLE_PROFIT",
        ] {
            assert!(movimientos(&[fila(1, tipo, 1.0)], 10, 20, 19, &HashMap::new()).is_err());
        }
    }

    #[test]
    fn capital_ingreso_no_es_ganancia_ni_se_duplica() {
        let ingreso = fila(7, "TRANSFER", 20.0);
        let (caja, aplicados) =
            movimientos(&[ingreso.clone(), ingreso], 10, 20, 19, &HashMap::new()).unwrap();
        assert_eq!(caja.ingresos, 20.0);
        let mut repetido = fila(7, "TRANSFER", 20.0);
        repetido.time = 25;
        assert_eq!(
            movimientos(&[repetido], 20, 30, 29, &aplicados)
                .unwrap()
                .0
                .ingresos,
            0.0
        );
        assert_eq!(caja.realizado, 0.0); // Incluso si el total de caja siguiera cuadrando.
        let conflicto = fila(7, "TRANSFER", -20.0);
        assert!(movimientos(&[conflicto], 10, 20, 19, &aplicados).is_err());
    }

    #[test]
    fn capital_bruto_funding_comisiones_y_retirada() {
        let mut filas = vec![
            fila(1, "TRANSFER", 20.0),
            fila(2, "REALIZED_PNL", -1.9),
            fila(3, "FUNDING_FEE", 0.1),
            fila(4, "COMMISSION", -0.2),
            fila(5, "COMMISSION", -0.1), // apertura aún viva
        ];
        let mut libro = libro();
        libro.corte(1, 20, Some((67.90, 19)));
        libro.resolver(Some((1, 20, true)), &filas);
        assert_eq!(libro.base, Some((20, 67.90)));
        let mut retiro = fila(6, "TRANSFER", -5.0);
        retiro.time = 25;
        filas.push(retiro);
        libro.corte(1, 30, Some((62.90, 29)));
        libro.resolver(Some((1, 30, true)), &filas);
        assert_eq!(libro.base, Some((30, 62.90)));
        assert!(!libro.validador.congelado());
    }

    #[test]
    fn capital_una_liquidacion_se_cuenta_y_el_bnb_no_estorba() {
        let mut bnb = fila(3, "COMMISSION", -0.01);
        bnb.asset = "BNB".into();
        let filas = [
            fila(1, "INSURANCE_CLEAR", -0.5),
            fila(2, "COMMISSION_REBATE", 0.1),
            fila(5, "REFERRAL_KICKBACK", 1.0),
            bnb,
        ];
        let mut libro = libro();
        libro.corte(1, 20, Some((50.6, 19)));
        libro.resolver(Some((1, 20, true)), &filas);
        assert_eq!(libro.base, Some((20, 50.6)));
        assert!(!libro.validador.congelado());
        // Una clase que no conoce sigue sin adivinarse.
        assert!(movimientos(&[fila(4, "RARA", 1.0)], 10, 20, 19, &Default::default()).is_err());
    }

    #[test]
    fn capital_dos_cortes_no_dos_lecturas_del_mismo_y_cargo_tardio() {
        let mut libro = libro();
        libro.corte(1, 20, Some((49.98, 19)));
        libro.resolver(Some((1, 20, true)), &[]);
        libro.corte(1, 20, Some((49.98, 19)));
        libro.resolver(Some((1, 20, true)), &[]);
        assert!(!libro.validador.congelado());
        assert_eq!(libro.base, Some((10, 50.0)));
        libro.corte(1, 30, Some((49.98, 19)));
        libro.resolver(Some((1, 30, true)), &[]);
        assert!(libro.validador.congelado());
        libro.corte(1, 40, None);
        libro.resolver(None, &[]);
        assert!(libro.validador.congelado());
        libro.corte(1, 50, Some((49.98, 19)));
        libro.resolver(Some((1, 50, true)), &[fila(9, "COMMISSION", -0.02)]);
        assert!(!libro.validador.congelado());
    }

    /// Una financiación de 0,05 cobrada al minuto y que el historial no enseña hasta diez minutos después.
    #[test]
    fn capital_un_cargo_que_tarda_diez_minutos_no_es_un_descuadre() {
        const M: u64 = 60_000;
        let mut libro = Libro::nuevo();
        libro.corte(1, M, Some((100.0, M)));
        let mut cargo = fila(1, "FUNDING_FEE", -0.05);
        cargo.time = 2 * M;
        for minuto in 3..=60 {
            // El saldo lo trae desde el primer corte; el historial, desde el minuto doce.
            libro.corte(1, minuto * M, Some((99.95, minuto * M)));
            let filas = if minuto >= 12 {
                vec![cargo.clone()]
            } else {
                vec![]
            };
            libro.resolver(Some((1, minuto * M, true)), &filas);
            assert!(!libro.validador.congelado(), "minuto {minuto}");
        }
        let (fin, saldo) = libro.base.unwrap();
        assert!(
            fin >= 40 * M && (saldo - 99.95).abs() < 1e-9,
            "{fin} {saldo}"
        );
        // Una pérdida que el historial no explica nunca sí queda firme, con dos cortes.
        for minuto in 61..=120 {
            libro.corte(1, minuto * M, Some((99.90, minuto * M)));
            libro.resolver(Some((1, minuto * M, true)), &[cargo.clone()]);
        }
        assert!(libro.validador.congelado());
    }

    #[test]
    fn capital_espera_cobertura_y_no_mezcla_eras() {
        let mut libro = libro();
        libro.corte(1, 20, Some((49.98, 19)));
        libro.corte(1, 30, Some((49.98, 19)));
        libro.resolver(Some((1, 25, true)), &[]);
        assert!(!libro.validador.congelado());
        libro.resolver(Some((1, 30, true)), &[]);
        assert!(libro.validador.congelado());
        libro.corte(1, 35, Some((50.0, 34)));
        libro.corte(2, 40, Some((49.98, 39)));
        assert_eq!(libro.pendientes.len(), 1);
        libro.resolver(Some((1, 40, true)), &[]);
        assert!(libro.validador.congelado());
        assert_eq!(libro.base, Some((10, 50.0)));
        libro.corte(2, 50, Some((50.0, 49)));
        libro.resolver(Some((1, 50, true)), &[]);
        assert!(!libro.validador.congelado());
    }

    #[test]
    fn capital_huecos_cuarentena_y_saldo_atrasado_no_certifican() {
        let mut libro = libro();
        libro.corte(1, 20, Some((70.0, 19)));
        libro.resolver(Some((1, 20, false)), &[]);
        assert_eq!(
            libro.base,
            Some((10, 50.0)),
            "en cuarentena no se mueve la base"
        );
        assert!(!libro.validador.congelado());
        let ingreso = fila(1, "TRANSFER", 20.0);
        assert!(movimientos(&[ingreso], 10, 20, 14, &HashMap::new()).is_err());
        assert!(movimientos(&[fila(0, "TRANSFER", 20.0)], 10, 20, 19, &HashMap::new()).is_err());
        assert!(movimientos(&[fila(2, "OTRO", 2.0)], 10, 20, 19, &HashMap::new()).is_err());
    }

    /// Cincuenta minutos sin historial: cuando vuelve, empieza más tarde que la base. Antes no se volvía a
    /// comprobar nada y nadie lo decía.
    #[test]
    fn capital_si_el_historial_ya_no_llega_a_la_base_se_empieza_de_nuevo() {
        let mut libro = libro();
        libro.corte(1, 20, Some((49.98, 19)));
        libro.resolver(Some((12, 20, true)), &[]);
        assert_eq!(libro.base, Some((20, 49.98)));
        libro.corte(1, 30, Some((49.98, 29)));
        libro.resolver(Some((12, 30, true)), &[]);
        assert_eq!(libro.base, Some((30, 49.98)));
        // Pero un descuadre firme no se borra así: sólo lo borra una cuenta que cuadre.
        for fin in [40, 50] {
            libro.corte(1, fin, Some((49.0, fin - 1)));
            libro.resolver(Some((12, fin, true)), &[]);
        }
        assert!(libro.validador.congelado());
        libro.corte(1, 60, Some((49.0, 59)));
        libro.resolver(Some((45, 60, true)), &[]);
        assert_eq!(libro.base, Some((60, 49.0)));
        assert!(libro.validador.congelado());
        // Desde la base nueva cuadra, pero el dólar que falta sigue sin explicar.
        libro.corte(1, 70, Some((49.0, 69)));
        libro.resolver(Some((45, 70, true)), &[]);
        assert!(!libro.validador.congelado() && libro.sin_explicar);
    }

    #[test]
    fn capital_una_foto_que_falta_cede_su_sitio_a_la_siguiente() {
        const M: u64 = 60_000;
        let mut libro = Libro::nuevo();
        libro.corte(1, M, Some((100.0, M)));
        // Bloqueada justo cada cinco minutos y buena en los otros cuatro.
        for minuto in 2..=60 {
            let foto = (minuto % 5 != 1).then_some((99.0, minuto * M));
            libro.corte(1, minuto * M, foto);
            libro.resolver(Some((1, minuto * M, true)), &[]);
        }
        assert!(
            libro.validador.congelado(),
            "una pérdida de un dólar que nadie explica"
        );
    }

    /// Dos cortes atrasados y una sola descarga: el segundo espera a la siguiente.
    #[test]
    fn capital_una_descarga_no_confirma_dos_cortes() {
        let mut libro = libro();
        libro.corte(1, 20, Some((49.0, 19)));
        libro.corte(1, 30, Some((49.0, 29)));
        libro.resolver(Some((1, 30, true)), &[]);
        assert!(!libro.validador.congelado());
        libro.resolver(Some((1, 31, true)), &[]);
        assert!(libro.validador.congelado());
    }

    #[test]
    fn capital_oms_usa_saldo_y_retiene_entrada_hasta_la_frontera() {
        oms_con_descuadre(true);
    }

    #[test]
    fn capital_sin_la_bandera_el_descuadre_solo_se_escribe() {
        oms_con_descuadre(false);
    }

    fn oms_con_descuadre(congela: bool) {
        use execution_engine::income_evidence::{IncomeCoverage, IncomeWindow};
        use execution_engine::puente_cuenta::{DatoPosicion, LecturaCuenta, PosicionRest};
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut ex = OrderExecutor::new(String::new(), String::new(), true);
        ex.set_paper_trading(false);
        let oms = OmsSession::new(
            Arc::new(arc_swap::ArcSwap::from(Arc::new(ex))),
            Arc::new(AtomicBool::new(false)),
        );
        let token = oms.snapshot_token();
        let puente = Arc::new(PuenteCuenta::new());
        let foto = |saldo, ms| LecturaCuenta {
            saldo,
            tiempo_saldo_ms: Some(ms),
            rechazo_arranque: None,
            upnl_del_activo: Some(8.0),
            posiciones: Some(HashMap::from([(
                ("BTCUSDT".into(), "LONG".into()),
                PosicionRest {
                    dato: DatoPosicion::Abierta {
                        cantidad: 1.0,
                        upnl: 8.0,
                    },
                    tiempo_ms: Some(ms),
                },
            )])),
        };
        let obs = puente
            .observar_rest(puente.ticket(), &foto(50.0, 9))
            .unwrap();
        assert_eq!(obs.equity, 58.0);
        assert_eq!(puente.saldo_usdt_de_sesion(0, false), Some((1, 50.0, 9)));
        assert_eq!(puente.saldo_usdt_de_sesion(1, false), None);
        oms.vincular_capital(&puente, 10, congela);
        puente
            .observar_rest(puente.ticket(), &foto(49.98, 19))
            .unwrap();
        // Entre los dos cortes buenos, uno a los dos minutos que no cuenta.
        for minuto in [5, 7, 10] {
            oms.cortar_capital(&token, SnapshotStatus::Ready, Some(10 + minuto * 60_000));
        }
        let ingresos = IncomeWindow {
            start_ms: 1,
            end_ms: 10 + 25 * 60_000,
            pages_read: 1,
            coverage: IncomeCoverage::PageExhausted,
            entries: vec![],
            quarantined: vec![],
            exact_duplicates_dropped: 0,
            transport_error: None,
        }
        .into_ingresos_agotados()
        .unwrap();
        oms.conciliar_capital(2, token.executor(), Some(&ingresos));
        assert!(!oms.state.lock().unwrap().aumentos_congelados);
        for _ in 0..2 {
            oms.conciliar_capital(1, token.executor(), Some(&ingresos)); // un corte por descarga
        }
        let arena = quantum_arena::GlobalArena::build_in_own_stack(50.0);
        assert!(oms
            .capital
            .get()
            .unwrap()
            .libro
            .lock()
            .unwrap()
            .validador
            .congelado());
        for rc in [
            oms.check_entry(&token, &arena),
            oms.entrega_vigente(&token, &arena, None),
        ] {
            let retenida = rc.is_err_and(|e| e.contains("descuadre de capital"));
            assert_eq!(retenida, congela);
        }
        assert!(!arena.kill_switch_active.load(Ordering::Acquire));
        oms.reiniciar_capital_por_cambio_de_cuenta();
        assert!(!oms.state.lock().unwrap().aumentos_congelados);
        assert!(oms
            .capital
            .get()
            .unwrap()
            .libro
            .lock()
            .unwrap()
            .base
            .is_none());
    }
}
