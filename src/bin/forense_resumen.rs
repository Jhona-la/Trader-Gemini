use god_engine_core::close_accounting::LocalCloseAccounting;
use quantum_arena::position::PositionSnapshot;
use std::collections::BTreeMap;
use std::io::{self, Write};

#[derive(Clone, Copy)]
pub(super) struct Cierre {
    pub(super) es_long: bool,
    pub(super) motivo: u8,
    pub(super) neto: f64,
    pub(super) bruto: f64,
    pub(super) fee_entrada: f64,
    pub(super) fee_salida: f64,
}

pub(super) fn nombre_motivo(codigo: u8) -> &'static str {
    // Codigos de salida del nucleo en GodEngineCore::process_tick_dual.
    match codigo {
        1 => "TP",
        2 => "SL",
        3 | 4 => "TRAIL",
        5 => "ZOMBIE",
        6 => "TOXIC",
        7 => "DECAY",
        8 => "HARVEST",
        _ => "OTHER",
    }
}

const CSV_ENCABEZADO: &str = concat!(
    "genoma,simbolo,ts_entrada,ts_salida,duracion_ms,lado,rama,",
    "precio_entrada,precio_salida,qty,tp_precio,sl_precio,tp_pct,sl_pct,",
    "mfe_pct,mae_pct,motivo_salida,bruto,fee_entrada,fee_salida,neto,",
    "liquidez_entrada,liquidez_salida",
);
const NO_DISPONIBLE: &str = "N/D";
const PUNTOS_POR_UNIDAD: f64 = 100.0;

pub(super) struct AperturaCsv {
    pub(super) generacion: u64,
    ts: u64,
    precio: f64,
    tp: Option<f64>,
    sl: Option<f64>,
    rama: Option<usize>,
    extremos: Option<(f64, f64)>,
}

impl AperturaCsv {
    pub(super) fn nueva(posicion: PositionSnapshot, rama: Option<usize>) -> Self {
        Self {
            generacion: posicion.generation,
            ts: posicion.entry_time_ms,
            precio: posicion.entry_price,
            tp: precio_valido(posicion.tp_price).then_some(posicion.tp_price),
            sl: precio_valido(posicion.sl_price).then_some(posicion.sl_price),
            rama: rama.or_else(|| {
                (posicion.diario_rama != u8::MAX).then_some(usize::from(posicion.diario_rama))
            }),
            extremos: None,
        }
    }

    pub(super) fn observar(&mut self, precio: f64) {
        if precio_valido(precio) {
            self.extremos = Some(match self.extremos {
                Some((minimo, maximo)) => (minimo.min(precio), maximo.max(precio)),
                None => (self.precio.min(precio), self.precio.max(precio)),
            });
        }
    }

    fn distancia_pct(&self, precio: f64) -> f64 {
        ((precio - self.precio) / self.precio).abs() * PUNTOS_POR_UNIDAD
    }

    fn excursiones_pct(&self, es_long: bool) -> (Option<f64>, Option<f64>) {
        let Some((minimo, maximo)) = self.extremos else {
            return (None, None);
        };
        let (favorable, adverso) = if es_long {
            (maximo, minimo)
        } else {
            (minimo, maximo)
        };
        (
            Some(self.distancia_pct(favorable)),
            Some(self.distancia_pct(adverso)),
        )
    }
}

fn precio_valido(precio: f64) -> bool {
    precio.is_finite() && precio > 0.0
}

fn csv_opcional<T: ToString>(valor: Option<T>) -> String {
    valor.map_or_else(|| NO_DISPONIBLE.into(), |valor| valor.to_string())
}

fn escribir_texto_csv(salida: &mut impl Write, valor: &str) -> io::Result<()> {
    if valor.contains([',', '"', '\r', '\n']) {
        write!(salida, "\"{}\"", valor.replace('"', "\"\""))
    } else {
        salida.write_all(valor.as_bytes())
    }
}

pub(super) struct CsvOperaciones<W> {
    salida: W,
    genoma: String,
    simbolo: String,
}

impl<W: Write> CsvOperaciones<W> {
    pub(super) fn nuevo(mut salida: W, genoma: String, simbolo: String) -> io::Result<Self> {
        writeln!(salida, "{CSV_ENCABEZADO}")?;
        Ok(Self {
            salida,
            genoma,
            simbolo,
        })
    }

    pub(super) fn registrar(
        &mut self,
        apertura: &AperturaCsv,
        recibo: LocalCloseAccounting,
        cierre: Cierre,
        salida_maker: Option<bool>,
    ) -> io::Result<()> {
        let (mfe, mae) = apertura.excursiones_pct(cierre.es_long);
        let liquidez_salida = match salida_maker {
            Some(true) => "maker",
            Some(false) => "taker",
            None => NO_DISPONIBLE,
        };
        // El forense usa la entrada de mercado del nucleo.
        let liquidez_entrada = "taker";
        let motivo = match cierre.motivo {
            3 => "TRAIL_HIT",
            4 => "FORCE_TRAIL",
            _ => nombre_motivo(cierre.motivo),
        };
        escribir_texto_csv(&mut self.salida, &self.genoma)?;
        self.salida.write_all(b",")?;
        escribir_texto_csv(&mut self.salida, &self.simbolo)?;
        writeln!(
            self.salida,
            concat!(
                ",{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},",
                "{},{},{},{},{},{}",
            ),
            apertura.ts,
            recibo.event_time_ms,
            recibo.event_time_ms.saturating_sub(apertura.ts),
            if cierre.es_long { "LONG" } else { "SHORT" },
            csv_opcional(apertura.rama),
            recibo.entry_price,
            recibo.exit_price,
            recibo.quantity,
            csv_opcional(apertura.tp),
            csv_opcional(apertura.sl),
            csv_opcional(apertura.tp.map(|tp| apertura.distancia_pct(tp))),
            csv_opcional(apertura.sl.map(|sl| apertura.distancia_pct(sl))),
            csv_opcional(mfe),
            csv_opcional(mae),
            motivo,
            cierre.bruto,
            cierre.fee_entrada,
            cierre.fee_salida,
            cierre.neto,
            liquidez_entrada,
            liquidez_salida,
        )
    }

    pub(super) fn terminar(&mut self) -> io::Result<()> {
        self.salida.flush()
    }
}

#[derive(Clone, Copy, Default, serde::Serialize)]
pub(super) struct ResumenSalida {
    pub(super) count: usize,
    pub(super) net_pnl: f64,
}

#[derive(Default, serde::Serialize)]
pub(super) struct Resumen {
    pub(super) net_pnl: f64,
    pub(super) gross_pnl: f64,
    pub(super) fees_total: f64,
    pub(super) fees_entry: f64,
    pub(super) fees_exit: f64,
    pub(super) trades_long: usize,
    pub(super) trades_short: usize,
    pub(super) net_long: f64,
    pub(super) net_short: f64,
    pub(super) wins: usize,
    pub(super) losses: usize,
    pub(super) avg_win: f64,
    pub(super) avg_loss: f64,
    pub(super) profit_factor: Option<f64>,
    pub(super) expectancy_per_trade: f64,
    pub(super) exits: BTreeMap<&'static str, ResumenSalida>,
    #[serde(skip)]
    pub(super) gross_wins: usize,
    #[serde(skip)]
    pub(super) long_wins: usize,
    #[serde(skip)]
    pub(super) short_wins: usize,
}

impl Resumen {
    pub(super) fn salidas_por(&self, motivo: &str) -> usize {
        self.exits.get(motivo).map_or(0, |salida| salida.count)
    }
}

fn media(suma: f64, cantidad: usize) -> f64 {
    if cantidad == 0 {
        0.0
    } else {
        suma / cantidad as f64
    }
}

pub(super) fn resumir(cierres: &[Cierre]) -> Resumen {
    let mut resumen = Resumen {
        exits: [
            "TP", "SL", "TRAIL", "ZOMBIE", "TOXIC", "DECAY", "HARVEST", "OTHER",
        ]
        .into_iter()
        .map(|motivo| (motivo, ResumenSalida::default()))
        .collect(),
        ..Resumen::default()
    };
    let mut ganancias = 0.0;
    let mut perdidas = 0.0;

    for cierre in cierres {
        let neto = cierre.neto;
        let gana = neto > 0.0;
        resumen.net_pnl += neto;
        resumen.gross_pnl += cierre.bruto;
        resumen.fees_entry += cierre.fee_entrada;
        resumen.fees_exit += cierre.fee_salida;
        resumen.gross_wins += (cierre.bruto > 0.0) as usize;

        if cierre.es_long {
            resumen.trades_long += 1;
            resumen.net_long += neto;
            resumen.long_wins += gana as usize;
        } else {
            resumen.trades_short += 1;
            resumen.net_short += neto;
            resumen.short_wins += gana as usize;
        }

        if gana {
            resumen.wins += 1;
            ganancias += neto;
        } else if neto < 0.0 {
            resumen.losses += 1;
            perdidas += neto;
        }

        let salida = resumen
            .exits
            .entry(nombre_motivo(cierre.motivo))
            .or_default();
        salida.count += 1;
        salida.net_pnl += neto;
    }

    resumen.fees_total = resumen.fees_entry + resumen.fees_exit;
    resumen.avg_win = media(ganancias, resumen.wins);
    resumen.avg_loss = media(perdidas, resumen.losses);
    resumen.profit_factor = (resumen.losses > 0).then(|| ganancias / perdidas.abs());
    resumen.expectancy_per_trade = media(resumen.net_pnl, cierres.len());
    resumen
}

#[cfg(test)]
mod tests {
    use super::{resumir, AperturaCsv, Cierre, CsvOperaciones};
    use god_engine_core::close_accounting::LocalCloseAccounting;
    use std::io::{self, Write};

    const GENOMA_PRUEBA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const CSV_EJEMPLO: &str = concat!(
        "genoma,simbolo,ts_entrada,ts_salida,duracion_ms,lado,rama,",
        "precio_entrada,precio_salida,qty,tp_precio,sl_precio,tp_pct,sl_pct,",
        "mfe_pct,mae_pct,motivo_salida,bruto,fee_entrada,fee_salida,neto,",
        "liquidez_entrada,liquidez_salida\n",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad,",
        "BTCUSDT,1000,1600,600,LONG,22,100,105,2,105,95,5,5,6,2,TP,10,0.125,0.375,9.5,taker,maker\n",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad,",
        "BTCUSDT,1700,2300,600,SHORT,23,100,104,2,95,104,5,4,4,5,SL,-8,0.25,0.5,-8.75,taker,taker\n",
    );

    fn recibo(cierre: Cierre, event_time_ms: u64, exit_price: f64) -> LocalCloseAccounting {
        LocalCloseAccounting {
            event_time_ms,
            quantity: 2.0,
            entry_price: 100.0,
            exit_price,
            gross_pnl: cierre.bruto,
            entry_fee: cierre.fee_entrada,
            exit_fee: cierre.fee_salida,
        }
    }

    #[test]
    fn csv_filas_encabezado_y_net_pnl() -> Result<(), Box<dyn std::error::Error>> {
        let mut bytes = Vec::new();
        let mut csv = CsvOperaciones::nuevo(&mut bytes, GENOMA_PRUEBA.into(), "BTCUSDT".into())?;
        let mut long = AperturaCsv {
            generacion: 1,
            ts: 1000,
            precio: 100.0,
            tp: Some(105.0),
            sl: Some(95.0),
            rama: Some(22),
            extremos: None,
        };
        long.observar(98.0);
        long.observar(106.0);
        let mut short = AperturaCsv {
            generacion: 3,
            ts: 1700,
            precio: 100.0,
            tp: Some(95.0),
            sl: Some(104.0),
            rama: Some(23),
            extremos: None,
        };
        short.observar(96.0);
        short.observar(105.0);

        let tp = cierre(true, 1, 10.0, (0.125, 0.375));
        let sl = cierre(false, 2, -8.0, (0.25, 0.5));
        csv.registrar(&long, recibo(tp, 1600, 105.0), tp, Some(true))?;
        csv.registrar(&short, recibo(sl, 2300, 104.0), sl, Some(false))?;
        csv.terminar()?;

        let texto = std::str::from_utf8(&bytes)?;
        assert_eq!(texto, CSV_EJEMPLO);
        let mut lineas = texto.lines();
        let indice_neto = lineas
            .next()
            .and_then(|encabezado| encabezado.split(',').position(|campo| campo == "neto"))
            .ok_or("CSV sin columna neto")?;
        let mut suma = 0.0_f64;
        for linea in lineas {
            suma += linea
                .split(',')
                .nth(indice_neto)
                .ok_or("Fila sin neto")?
                .parse::<f64>()?;
        }
        assert_eq!(suma.to_bits(), resumir(&[tp, sl]).net_pnl.to_bits());
        Ok(())
    }

    #[test]
    fn csv_escapa_texto_y_admite_datos_no_disponibles() -> io::Result<()> {
        let mut bytes = Vec::new();
        let mut csv = CsvOperaciones::nuevo(&mut bytes, "hash".into(), "A,\"B\"\nC".into())?;
        let mut apertura = AperturaCsv {
            generacion: 1,
            ts: 1000,
            precio: 100.0,
            tp: None,
            sl: None,
            rama: None,
            extremos: None,
        };
        apertura.observar(f64::NAN);
        let salida = cierre(true, 3, 0.0, (0.0, 0.0));
        csv.registrar(&apertura, recibo(salida, 1000, 100.0), salida, None)?;
        csv.terminar()?;
        assert!(bytes.ends_with(
            b"hash,\"A,\"\"B\"\"\nC\",1000,1000,0,LONG,N/D,100,100,2,N/D,N/D,N/D,N/D,N/D,N/D,TRAIL_HIT,0,0,0,0,taker,N/D\n"
        ));
        Ok(())
    }

    #[test]
    fn csv_propaga_error_del_flush() -> io::Result<()> {
        struct FallaAlVaciar;

        impl Write for FallaAlVaciar {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                Ok(bytes.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("fallo de escritura"))
            }
        }

        let buffer = io::BufWriter::new(FallaAlVaciar);
        let mut csv = CsvOperaciones::nuevo(buffer, "hash".into(), "BTCUSDT".into())?;
        assert!(csv.terminar().is_err());
        Ok(())
    }

    fn cierre(es_long: bool, motivo: u8, bruto: f64, fees: (f64, f64)) -> Cierre {
        let (fee_entrada, fee_salida) = fees;
        Cierre {
            es_long,
            motivo,
            neto: bruto - fee_salida - fee_entrada,
            bruto,
            fee_entrada,
            fee_salida,
        }
    }

    #[test]
    fn sin_cierres() {
        let resumen = resumir(&[]);
        assert_eq!(resumen.net_pnl, 0.0);
        assert_eq!(resumen.gross_pnl, 0.0);
        assert_eq!(resumen.fees_total, 0.0);
        assert_eq!(resumen.expectancy_per_trade, 0.0);
        assert_eq!((resumen.wins, resumen.losses), (0, 0));
        assert_eq!(resumen.profit_factor, None);
        assert!(resumen
            .exits
            .values()
            .all(|salida| salida.count == 0 && salida.net_pnl == 0.0));
    }

    #[test]
    fn solo_ganancias_factor_nulo() {
        let resumen = resumir(&[
            cierre(true, 1, 8.5, (0.125, 0.375)),
            cierre(false, 8, 4.5, (0.25, 0.25)),
        ]);
        assert_eq!((resumen.wins, resumen.losses), (2, 0));
        assert_eq!(resumen.avg_win, 6.0);
        assert_eq!(resumen.avg_loss, 0.0);
        assert_eq!(resumen.profit_factor, None);
        assert_eq!(resumen.expectancy_per_trade, resumen.avg_win);
    }

    #[test]
    fn mezcla_direcciones_y_motivos() {
        let resumen = resumir(&[
            cierre(true, 1, 8.5, (0.125, 0.375)),
            cierre(false, 2, -1.25, (0.25, 0.5)),
            cierre(false, 4, 0.5, (0.25, 0.25)),
            cierre(true, 3, -0.5, (0.25, 0.25)),
        ]);
        assert_eq!((resumen.trades_long, resumen.trades_short), (2, 2));
        assert_eq!((resumen.net_long, resumen.net_short), (7.0, -2.0));
        assert_eq!((resumen.wins, resumen.losses), (1, 2));
        assert_eq!(resumen.avg_win, 8.0);
        assert_eq!(resumen.avg_loss, -1.5);
        assert_eq!(resumen.profit_factor, Some(8.0 / 3.0));
        assert_eq!(resumen.expectancy_per_trade, 1.25);
        assert_eq!(resumen.salidas_por("TP"), 1);
        assert_eq!(resumen.salidas_por("SL"), 1);
        assert_eq!(resumen.salidas_por("TRAIL"), 2);
        assert_eq!(
            resumen.exits.get("TRAIL").map(|salida| salida.net_pnl),
            Some(-1.0)
        );
    }

    #[test]
    fn cuadra_bruto_menos_ambas_comisiones() {
        let resumen = resumir(&[
            cierre(true, 1, 8.5, (0.125, 0.375)),
            cierre(false, 2, -1.25, (0.25, 0.5)),
        ]);
        assert_eq!(resumen.fees_entry, 0.375);
        assert_eq!(resumen.fees_exit, 0.875);
        assert_eq!(resumen.fees_total, 1.25);
        assert_eq!(
            (resumen.gross_pnl - resumen.fees_total).to_bits(),
            resumen.net_pnl.to_bits()
        );
    }
}
