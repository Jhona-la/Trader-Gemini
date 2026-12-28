use reqwest::blocking::Client;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use zip::ZipArchive;

const ARCHIVO_PUBLICO: &str = "data.binance.vision";

// El repaso comparte este origen y no permite redirecciones a otra autoridad.
#[cfg(feature = "repaso-noche")]
pub(crate) fn cliente_diario() -> Result<reqwest::Client, Box<dyn std::error::Error>> {
    use std::net::ToSocketAddrs;
    // Resolver en el hilo actual evita arrancar un trabajador de Tokio para el DNS.
    let ips: Vec<_> = (ARCHIVO_PUBLICO, 443).to_socket_addrs()?.collect();
    if ips.is_empty() {
        return Err("sin dirección del archivo público".into());
    }
    Ok(reqwest::Client::builder()
        .no_proxy()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(60))
        .resolve_to_addrs(ARCHIVO_PUBLICO, &ips)
        .build()?)
}

#[cfg(feature = "repaso-noche")]
pub(crate) async fn zip_diario(
    cliente: &reqwest::Client,
    camino: &str,
) -> reqwest::Result<reqwest::Response> {
    cliente
        .get(format!(
            "https://{ARCHIVO_PUBLICO}/data/futures/um/daily/{camino}"
        ))
        .send()
        .await
}

const SYMBOLS: &[&str] = &[
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "DOTUSDT",
    "DOGEUSDT",
    "LINKUSDT",
    "TRXUSDT",
    "LTCUSDT",
    "BCHUSDT",
    "ATOMUSDT",
    "UNIUSDT",
    "XMRUSDT",
    "ETCUSDT",
    "FILUSDT",
    "ICPUSDT",
    "VETUSDT",
    "NEARUSDT",
    "AAVEUSDT",
    "ALGOUSDT",
    "EGLDUSDT",
    "SANDUSDT",
    "THETAUSDT",
    "AXSUSDT",
    "MANAUSDT",
    "XLMUSDT",
    "GALAUSDT",
    "FTMUSDT",
    "RUNEUSDT",
    "WAVESUSDT",
    "ZECUSDT",
    "DASHUSDT",
    "ENJUSDT",
    "BATUSDT",
    "ZILUSDT",
    "COMPUSDT",
    "SNXUSDT",
];

const MONTHS: &[&str] = &[
    "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05",
];

fn main() {
    // R2.2 — MODO AGGTRADES: `binance_vision_sync --aggtrades` descarga los
    // aggTrades oficiales (trades REALES con is_buyer_maker) y produce
    // {symbol}_ticks.bin con magic REAL (TGMTICK1) — la única fuente de
    // certificación sin artefactos de síntesis. OBI agrupado por buckets
    // volumétricos (no ±1 por trade).
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--aggtrades") {
        aggtrades_main();
        return;
    }

    println!("============================================================");
    println!("🌐 BINANCE VISION INSTITUTIONAL DOWNLOADER (Top 40 Assets)");
    println!("============================================================");

    let client = Client::new();
    let data_dir = Path::new("data/vision");
    if let Err(e) = std::fs::create_dir_all(data_dir) {
        println!("❌ Failed to create data/vision directory: {}", e);
        return;
    }

    for symbol in SYMBOLS {
        println!("🚀 Iniciando descarga para {}", symbol);

        let out_file_path = data_dir.join(format!("{}_6M.csv", symbol));
        let mut out_file = match File::create(&out_file_path) {
            Ok(f) => f,
            Err(e) => {
                println!("❌ Failed to create {}: {}", out_file_path.display(), e);
                continue;
            }
        };

        // CSV Header (Binance Vision Format)
        if let Err(e) = writeln!(out_file, "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore") {
            println!("❌ Failed to write header: {}", e);
            continue;
        }

        for month in MONTHS {
            let url = format!(
                "https://data.binance.vision/data/futures/um/monthly/klines/{}/1m/{}-1m-{}.zip",
                symbol, symbol, month
            );

            let zip_path = data_dir.join(format!("{}-{}.zip", symbol, month));

            println!("   📥 Descargando: {}", url);
            let mut resp = match client.get(&url).send() {
                Ok(r) => {
                    if !r.status().is_success() {
                        println!("   ❌ HTTP Error {} for {}", r.status(), url);
                        continue;
                    }
                    r
                }
                Err(e) => {
                    println!("   ❌ Reqwest Error: {}", e);
                    continue;
                }
            };

            let mut dest = match File::create(&zip_path) {
                Ok(f) => f,
                Err(e) => {
                    println!("   ❌ Failed to create zip file {:?}: {}", zip_path, e);
                    continue;
                }
            };
            if let Err(e) = resp.copy_to(&mut dest) {
                println!("   ❌ Failed to write zip contents: {}", e);
                continue;
            }

            // Unzip the file and append to CSV
            if let Ok(zip_file) = File::open(&zip_path) {
                if let Ok(mut archive) = ZipArchive::new(zip_file) {
                    if archive.len() > 0 {
                        if let Ok(mut file) = archive.by_index(0) {
                            let mut content = String::new();
                            if file.read_to_string(&mut content).is_ok() {
                                // FIX #553: Filtrar cabeceras intermedias duplicadas en archivos mensuales
                                for line in content.lines() {
                                    if line.starts_with("open_time") || line.is_empty() {
                                        continue;
                                    }
                                    let _ = writeln!(out_file, "{}", line);
                                }
                            }
                        }
                    }
                } else {
                    println!("   ❌ Error reading ZIP: {:?}", zip_path);
                }
            }

            // Eliminar zip temporal
            let _ = std::fs::remove_file(&zip_path);
        }

        println!("✅ {} completado y ensamblado.", symbol);
    }
}

// ===================== R2.2: AGGTRADES =====================

#[repr(C)]
struct BinTick {
    timestamp: u64,
    bid_price: f64,
    ask_price: f64,
    bid_qty: f64,
    ask_qty: f64,
}

/// Parsea los CSVs dentro de un zip de aggTrades a ticks (mismo esquema
/// S-01/R2.2/N-09 que el modo mensual). Reutilizado por mensual y diario.
fn parse_aggtrades_zip(bytes: &[u8], ticks: &mut Vec<BinTick>) -> bool {
    let Ok(mut archive) = zip::ZipArchive::new(std::io::Cursor::new(bytes)) else {
        return false;
    };
    for i in 0..archive.len() {
        let mut file = match archive.by_index(i) {
            Ok(f) => f,
            Err(_) => continue,
        };
        let mut content = String::new();
        if std::io::Read::read_to_string(&mut file, &mut content).is_err() {
            continue;
        }
        for line in content.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() < 7 {
                continue;
            }
            // S-01 — cols[5] es transact_time (cols[4] es last_trade_id).
            let (Ok(price), Ok(qty), Ok(ts), Ok(is_maker)) = (
                cols[1].parse::<f64>(),
                cols[2].parse::<f64>(),
                cols[5].parse::<u64>(),
                cols[6].parse::<bool>(),
            ) else {
                continue;
            };
            if !price.is_finite() || price <= 0.0 || !qty.is_finite() || qty <= 0.0 {
                continue;
            }
            // R2.2/N-09: OBI agrupado — bucket de volumen con mezcla base.
            let base_depth = (qty * 0.25).max(0.1);
            let (bq, aq) = if is_maker {
                (base_depth, qty + base_depth)
            } else {
                (qty + base_depth, base_depth)
            };
            // D-723 (DÉCIMA OLA · auditoría integral): EL SUELO DEL SEMI-SPREAD
            // ES RELATIVO, NO UN IMPORTE EN DÓLARES.
            //
            // `max(0,01)` domina en cuanto el precio baja de 200 $: a 20 $ da
            // 10 pb, a 2 $ 100 pb, a 0,45 $ un 4,4 % y a 0,05 $ un 40 %. El tape
            // que este binario etiqueta como REAL alimenta el entrenamiento y la
            // promoción de los modelos de todo el roster —VET, ZIL, GALA, ALGO,
            // SAND, XLM, ADA…—, de modo que el gate que decide si un modelo se
            // promueve veía un libro con un spread inventado de hasta el 40 %.
            // El suelo físico del spread es medio tick del instrumento; sin
            // registro de símbolos en este binario, la cota relativa (1 pb) ya es
            // el mínimo razonable y no depende del precio del activo.
            let half = price * 0.00005;
            ticks.push(BinTick {
                timestamp: ts,
                bid_price: price - half,
                ask_price: price + half,
                bid_qty: bq,
                ask_qty: aq,
            });
        }
    }
    true
}

/// B3.17 — descarga los zips DIARIOS oficiales del rango [from, to]
/// (YYYY-MM-DD, inclusivo) y escribe UN {SYM}_ticks_REAL.bin. Avanza la
/// fecha con aritmética civil simple (sin deps): días canónicos de 86400s
/// son suficientes para iterar calendario UTC.
fn daily_aggtrades(client: &Client, symbol: &str, from: &str, to: &str) {
    let to_days = |s: &str| -> Option<i64> {
        let mut it = s.split('-');
        let y: i64 = it.next()?.parse().ok()?;
        let m: i64 = it.next()?.parse().ok()?;
        let d: i64 = it.next()?.parse().ok()?;
        let yy = if m <= 2 { y - 1 } else { y };
        let era = if yy >= 0 { yy } else { yy - 399 } / 400;
        let yoe = yy - era * 400;
        let mp = (m + 9) % 12;
        let doy = (153 * mp + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        Some(era * 146_097 + doe - 719_468)
    };
    let (Some(d0), Some(d1)) = (to_days(from), to_days(to)) else {
        println!("❌ fechas inválidas (usar YYYY-MM-DD): {from}..{to}");
        return;
    };
    if d1 < d0 || d1 - d0 > 45 {
        println!("❌ rango inválido o >45 días: {from}..{to}");
        return;
    }
    let mut ticks: Vec<BinTick> = Vec::new();
    for offset in 0..=(d1 - d0) {
        // d0/d1 son días desde EPOCH (1970-01-01 = 0); el inverso Hinnant
        // trabaja sobre z = epoch_days + 719_468 (UNA sola vez — el bug del
        // doble offset producía fechas del año 3996).
        let z = d0 + offset + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = if m <= 2 { y + 1 } else { y };
        let date = format!("{y:04}-{m:02}-{d:02}");
        let url = format!(
            "https://{ARCHIVO_PUBLICO}/data/futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{date}.zip"
        );
        println!("⬇️  {date}");
        match client.get(&url).send().and_then(|r| r.bytes()) {
            Ok(b) => {
                let b = b.to_vec();
                if !parse_aggtrades_zip(&b, &mut ticks) {
                    println!("   ⚠️ {date}: zip inválido (¿no publicado?) — omitido");
                }
            }
            Err(e) => println!("   ⚠️ {date}: {e} — omitido"),
        }
    }
    write_ticks(symbol, ticks);
}

/// Ordena y persiste el bin TGMTICK1 final (compartido mensual/diario).
fn write_ticks(symbol: &str, mut ticks: Vec<BinTick>) {
    // D-724 (DÉCIMA OLA · auditoría integral): EL TIMESTAMP NO ES UNA IDENTIDAD.
    //
    // En un tape real de aggTrades varios trades comparten el mismo milisegundo
    // —medido sobre el fichero de ETHUSDT: 94 315 milisegundos distintos en los
    // primeros 200 000 registros, es decir un 53 % de ticks eliminados— y
    // `dedup_by_key` conservaba uno arbitrario de cada racha, porque
    // `sort_unstable` no preserva el orden de llegada. El precio de cada
    // milisegundo dejaba de ser el del burst y el modo mensual, que NO
    // deduplica, divergía del diario: dos ficheros «reales» distintos para el
    // mismo mercado, y el OOS del mes vivo se medía sobre el mutilado.
    //
    // Se ordena de forma ESTABLE (conserva el orden de llegada dentro del ms) y
    // no se deduplica: la deduplicación real exigiría el `aggTrade_id`, que hoy
    // no se persiste.
    ticks.sort_by_key(|t| t.timestamp);
    println!("✅ {} ticks reales de aggTrades", ticks.len());
    let out = Path::new("data").join(format!("{}_ticks_REAL.bin", symbol));
    let mut f = match std::fs::File::create(&out) {
        Ok(f) => f,
        Err(e) => {
            println!("❌ {}: {}", out.display(), e);
            return;
        }
    };
    use std::io::Write;
    if f.write_all(b"TGMTICK1").is_err() {
        return;
    }
    let blen = ticks.len() * std::mem::size_of::<BinTick>();
    let bslice = unsafe { std::slice::from_raw_parts(ticks.as_ptr() as *const u8, blen) };
    if f.write_all(bslice).is_ok() {
        println!(
            "💾 {} ({} bytes, magic TGMTICK1 REAL)",
            out.display(),
            blen + 8
        );
    }
}

fn aggtrades_main() {
    println!("============================================================");
    println!("📡 AGGTRADES DOWNLOADER -> TICKS REALES (magic TGMTICK1)");
    println!("============================================================");
    let client = Client::new();
    let data_dir = Path::new("data/vision");
    let _ = std::fs::create_dir_all(data_dir);

    // B3.17 — MODO DIARIO: `--daily SYM YYYY-MM-DD YYYY-MM-DD` descarga los
    // zips diarios oficiales del rango (inclusive) y produce UN
    // {SYM}_ticks_REAL.bin concatenado. Permite OOS del mes VIVO antes de
    // que Binance publique el mensual (septiembre a mitad de mes).
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--daily") {
        let pos = args.iter().position(|a| a == "--daily").unwrap();
        let symbol = args
            .get(pos + 1)
            .cloned()
            .unwrap_or_else(|| "BTCUSDT".into());
        let from = args
            .get(pos + 2)
            .cloned()
            .unwrap_or_else(|| "2026-09-01".into());
        let to = args.get(pos + 3).cloned().unwrap_or_else(|| from.clone());
        daily_aggtrades(&client, &symbol, &from, &to);
        return;
    }

    // Un símbolo, un mes por defecto (args: [symbol] [month])
    let symbol = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "BTCUSDT".to_string());
    let month = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| "2026-05".to_string());

    let url = format!(
        "https://data.binance.vision/data/futures/um/monthly/aggTrades/{}/{}-aggTrades-{}.zip",
        symbol, symbol, month
    );
    let zip_path = data_dir.join(format!("{}-{}-agg.zip", symbol, month));
    println!("⬇️  {}", url);
    let bytes = match client.get(&url).send().and_then(|r| r.bytes()) {
        Ok(b) => b.to_vec(),
        Err(e) => {
            println!("❌ descarga falló: {}", e);
            return;
        }
    };
    if let Err(e) = std::fs::write(&zip_path, &bytes) {
        println!("❌ escritura zip: {}", e);
        return;
    }

    // Descomprimir y parsear CSV: aggTrade_id,price,qty,first_trade_id,last_trade_id,transact_time,is_buyer_maker
    let mut ticks: Vec<BinTick> = Vec::new();
    match zip::ZipArchive::new(std::io::Cursor::new(&bytes)) {
        Ok(mut archive) => {
            for i in 0..archive.len() {
                let mut file = match archive.by_index(i) {
                    Ok(f) => f,
                    Err(_) => continue,
                };
                let mut content = String::new();
                if std::io::Read::read_to_string(&mut file, &mut content).is_err() {
                    continue;
                }
                for line in content.lines().skip(1) {
                    let cols: Vec<&str> = line.split(',').collect();
                    if cols.len() < 7 {
                        continue;
                    }
                    // S-01 — FIX COLUMNA TIMESTAMP: cols[4] es last_trade_id,
                    // NO transact_time (que es cols[5]). Antes: trade-ID
                    // monótono como tiempo — sort disfrazaba el bug y toda
                    // duración/interpolación temporal quedaba corrupta.
                    let (Ok(price), Ok(qty), Ok(ts), Ok(is_maker)) = (
                        cols[1].parse::<f64>(),
                        cols[2].parse::<f64>(),
                        cols[5].parse::<u64>(),
                        cols[6].parse::<bool>(),
                    ) else {
                        continue;
                    };
                    if !price.is_finite() || price <= 0.0 || !qty.is_finite() || qty <= 0.0 {
                        continue;
                    }

                    // R2.2/N-09: OBI agrupado — bucket de volumen con mezcla
                    // base para evitar OBI=±1 por trade. is_buyer_maker=true
                    // => el agresor vendió (volumen vendedor).
                    let base_depth = (qty * 0.25).max(0.1);
                    let (bq, aq) = if is_maker {
                        (base_depth, qty + base_depth)
                    } else {
                        (qty + base_depth, base_depth)
                    };
                    // Spread mínimo modelado (aggTrades no traen book):
                    // 1 tick del activo ~ 0.1 bps, piso 0.5 bps.
                    // D-723 (DÉCIMA OLA · auditoría integral): EL SUELO DEL SEMI-SPREAD
                    // ES RELATIVO, NO UN IMPORTE EN DÓLARES.
                    //
                    // `max(0,01)` domina en cuanto el precio baja de 200 $: a 20 $ da
                    // 10 pb, a 2 $ 100 pb, a 0,45 $ un 4,4 % y a 0,05 $ un 40 %. El tape
                    // que este binario etiqueta como REAL alimenta el entrenamiento y la
                    // promoción de los modelos de todo el roster —VET, ZIL, GALA, ALGO,
                    // SAND, XLM, ADA…—, de modo que el gate que decide si un modelo se
                    // promueve veía un libro con un spread inventado de hasta el 40 %.
                    // El suelo físico del spread es medio tick del instrumento; sin
                    // registro de símbolos en este binario, la cota relativa (1 pb) ya es
                    // el mínimo razonable y no depende del precio del activo.
                    let half = price * 0.00005;
                    ticks.push(BinTick {
                        timestamp: ts,
                        bid_price: price - half,
                        ask_price: price + half,
                        bid_qty: bq,
                        ask_qty: aq,
                    });
                }
            }
        }
        Err(e) => {
            println!("❌ zip: {}", e);
            return;
        }
    }

    ticks.sort_unstable_by_key(|t| t.timestamp);
    println!("✅ {} ticks reales de aggTrades", ticks.len());

    let out = Path::new("data").join(format!("{}_ticks_REAL.bin", symbol));
    let mut f = match std::fs::File::create(&out) {
        Ok(f) => f,
        Err(e) => {
            println!("❌ {}: {}", out.display(), e);
            return;
        }
    };
    use std::io::Write;
    if f.write_all(b"TGMTICK1").is_err() {
        return;
    }
    let blen = ticks.len() * std::mem::size_of::<BinTick>();
    let bslice = unsafe { std::slice::from_raw_parts(ticks.as_ptr() as *const u8, blen) };
    if f.write_all(bslice).is_ok() {
        println!(
            "💾 {} ({} bytes, magic TGMTICK1 REAL)",
            out.display(),
            blen + 8
        );
    }
}
