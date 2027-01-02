//! Lleva la cartera de los seis modelos en Testnet: decide cada cuatro horas con los precios de verdad y
//! manda las órdenes a Testnet.
//!
//! cartera_seis MODELOS --mirar
//! cartera_seis --escuchar SEGUNDOS
//! cartera_seis MODELOS ESTADO ALTO [PATRIMONIO]
//! --mirar enseña lo que haría ahora mismo: sin claves, sin cuenta y sin órdenes. --escuchar oye los precios un rato y dice
//! cuántos llegan y con cuánto retraso, también sin nada de eso.
//! MODELOS es cartera_seis.bin; ESTADO, el diario del programa; ALTO, un archivo que no existe: cuando
//! aparece, cierra todo y termina. PATRIMONIO son los USDT con los que se empieza el día si ya está
//! empezado; sin él no abre nada hasta la medianoche UTC. Sólo arranca con TG_CARTERA_SEIS=1.
//! TG_CARTERA_FRENO (0.05 a 0.50) sustituye el umbral diario. Por encima de 0.10 siempre afloja el freno.
//! Con 0.20 admite perder el 20 % antes de cerrar. Por defecto admite el 5 % por unidad de tamaño, hasta el 10 %.
//! Con TG_CARTERA_HASTA (milisegundos UTC) cierra todo a esa hora. Con TG_CARTERA_RELEVO=1 entrega
//! las posiciones al siguiente. ALTO y HASTA=1 siempre cierran.
//! TG_CARTERA_TAMANO, de 1 a 5, multiplica las posiciones. Si el dinero no da para cien monedas, usa menos.
//! Con TG_CARTERA_BOLSA=1 lleva a la vez los contratos de bolsa mientras la bolsa está cerrada, con su propio
//! diario junto a ESTADO (PREREGISTRO_BOLSA_CERRADA.md). TG_CARTERA_BOLSA_TAMANO, de 1 a 8, es su tamaño si no es el mismo:
//! hasta 10 con TG_CARTERA_BOLSA_EN_UNO.
//! TG_CARTERA_BOLSA_APRENDIDO es el archivo con lo aprendido de los cierres pasados (PREREGISTRO_APRENDER_CON_SITIOS.md) y
//! TG_CARTERA_BOLSA_APRENDIDO_SHA256 su huella: si no es ésa, o si falta una de las dos, no arranca. Sin ninguna, van
//! con la fórmula. TG_CARTERA_BOLSA_CADA son los segundos entre una decisión y otra: 15, 20, 30 o 60, que es lo de siempre.
//! TG_CARTERA_BOLSA_SEMANA y TG_CARTERA_BOLSA_SEMANA_SHA256, lo mismo con lo aprendido de los días de entre semana
//! (PREREGISTRO_EL_PRECIO_DE_LA_ACCION_DE_VERDAD.md): sin ellas, con la bolsa abierta no se lleva ningún contrato de bolsa.
//! TG_CARTERA_BOLSA_SEMANA_CADA, los segundos entre decisiones con la bolsa abierta: 60 si no se dice, que es como se midió. Con
//! 1, 5 o 10, los precios se escuchan en cuanto salen en vez de preguntarse.
//! Con 1 se escuchan también cuenta y libros de ejecución. Si falta un canal, se decide cada 5 s.
//! TG_CARTERA_MUEVE=1 permite cambiar la misma orden GTX con PUT. Sin ella se sigue quitando y poniendo.
//! TG_CARTERA_BOLSA_EN_UNO, de 0.05 a 1.2: cada contrato de bolsa lleva lo suyo, según lo que quitaría su peor salto, sin
//! pasar de esas veces la cuenta (PREREGISTRO_CADA_CONTRATO_LO_SUYO_ENTRE_SEMANA.md). Sin ella, todos llevan lo mismo.
//! TG_CARTERA_BOLSA_CADA_PRECIO=1 despierta el reparto entre decisiones, sólo con EN_UNO y la bolsa abierta.
//! TG_CARTERA_BOLSA_PIERDE, de 0.01 a 0.2, la parte de la cuenta que se puede llevar ese salto: 0.09 si no se dice
//! (PREREGISTRO_HASTA_DONDE_ARRIESGAR_ENTRE_SEMANA.md).
//! TG_CARTERA_BOLSA_SUELTA, de 0.02 a 0.2: con la bolsa cerrada, la parte de la cuenta que se puede llevar en una hora que todo se
//! mueva a la vez. Cuanto más se mueve el conjunto, menos se deja inclinar la cartera, y lo que sobra se suelta cruzando.
//! TG_CARTERA_BOLSA_SEMANA_DOLARES, de 10 en adelante: con la bolsa abierta, lo más que se pone en un contrato, en dólares. Lo
//! que se gana entre semana está en contratos pequeños, y con órdenes grandes se pierde (PREREGISTRO_CUANTO_DINERO_CABE.md).
//! TG_CARTERA_BOLSA_DELANTE=1: entre semana, las órdenes de bolsa se ponen un escalón por delante del mejor precio si hay sitio
//! (PREREGISTRO_UN_ESCALON_POR_DELANTE.md).
//! TG_CARTERA_BOLSA_CONTRATOS, de 10 a 40, en cuántos contratos de bolsa se tienen órdenes a la vez. Binance no deja abrir a
//! quien pone muchas en muchos: sin ella, 35 con la bolsa cerrada, y entre semana 33, 28 o 25 según se decida cada 60, 15
//! o 5 segundos. A un segundo el máximo es 20 (PREREGISTRO_LAS_ORDENES_QUE_DEJA_PONER_BINANCE.md).
//! TG_CARTERA_BOLSA_JUNTOS, de 10 a 49, en cuántos contratos de bolsa se tiene posición a la vez, contando los que están
//! entrando. Binance se guarda dejar en sólo cerrar a la cuenta que tenga posición u orden en 50 o más. Los de las monedas no se
//! cuentan aquí. Con lo que se lleva no se hace nada: no entra uno nuevo hasta que se vaya otro.
//! TG_CARTERA_BOLSA_QUITA son los contratos de bolsa que esta vez no se operan, separados por comas: los de las acciones que
//! se parten o se juntan esos días.
//! TG_CARTERA_BOLSA_SEMANA_QUITA son los contratos en los que no se abre con la bolsa abierta, separados por comas: los que no
//! pagan según lo que dejaron las noches anteriores (PREREGISTRO_LOS_QUE_NO_PAGAN.md). Con la bolsa cerrada se operan igual.
//! TG_CARTERA_BOLSA_SEMANA_REGLA y TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256, un JSON con la regla que manda con la bolsa abierta
//! según el dinero que haya, y con los contratos que no pagan (PREREGISTRO_EL_REPARTIDOR.md). Con ella no se admiten
//! TG_CARTERA_BOLSA_SEMANA_DOLARES ni TG_CARTERA_BOLSA_SEMANA_QUITA. Sin ella, la de siempre.
//! TG_CARTERA_BOLSA_RESULTADOS y TG_CARTERA_BOLSA_RESULTADOS_SHA256, un JSON con las horas en que cada empresa puede dar
//! resultados, {"JPMUSDT": [[desde, hasta]]} en milisegundos UTC. Entre semana no se lleva nada suyo desde media hora antes
//! (PREREGISTRO_LOS_RESULTADOS_DE_LAS_EMPRESAS.md). Un rato con `true` detrás es cuando abre su bolsa, si es de Asia: desde
//! media hora antes no se abre nada suyo, y lo que se lleva se queda (PREREGISTRO_CUANDO_ABRE_ASIA.md). Sin ellas se opera
//! como cualquier otro día.
//! TG_CARTERA_BOLSA_APERTURAS y TG_CARTERA_BOLSA_APERTURAS_SHA256, un JSON con lo que se espera de cada acción de Asia al abrir
//! su bolsa: {"SAMSUNGUSDT": {"propio": -0.329, "otro": ["EWYUSDT", 0.5005], "antes": 120, "sesiones": [[cerró, abre]]}}. Desde
//! `antes` minutos antes de abrir manda eso, y no su nota de siempre (PREREGISTRO_LO_QUE_SE_ESPERA_AL_ABRIR.md).
//! TG_CARTERA_BOLSA_PARADA=1 deja en Binance una parada por cada posición de bolsa y un temporizador que quita sus órdenes si
//! el programa calla dos minutos. Lo abierto queda protegido aunque se apague el PC. Sin ella no se pide nada de eso.
//! TG_CARTERA_RECOGE, hasta 60, son los minutos antes de HASTA en los que ya no entra nada y lo que hay sale esperando en
//! el libro, menos las parejas. Sin ella se cruza todo a la hora.
//! TG_CARTERA_PAREJAS, de 0 a 5, son las veces el capital que lleva además en parejas: la misma moneda vendida en un
//! contrato y comprada en el otro (PREREGISTRO_GEMELOS.md). Sin ella, ninguna.
//! TG_CARTERA_VELAS es un archivo donde quedan las velas ya bajadas: la corrida siguiente, o la que arranca después de
//! mirar, sólo pide las nuevas. Sin ella se baja todo cada vez, siete u ocho minutos.
//! Con TG_MONEDAS_BOT y TG_PARTE_CAPITAL, PATRIMONIO sigue siendo el total de la cuenta.
//! Seis sólo opera y cierra sus contratos aptos. La cuenta ya debe estar en modo de dos lados.
use quantum_engine::cartera_viva::{
    aperturas, aprendido, de_semana, ejecutar, escuchar, familias, mirar, opciones, repartidor,
    resultados, Cambios, Configuracion, TESTNET,
};
use risk_engine::perdida_diaria::dia_utc;
use std::path::Path;
use strategy_core::cartera_seis::Seis;

const CLAVES: [(&str, &str); 3] = [
    ("BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_SECRET_KEY"),
    ("BINANCE_DEMO_API_KEY", "BINANCE_DEMO_SECRET_KEY"),
    ("TESTNET_API_KEY", "TESTNET_SECRET_KEY"),
];

fn motor() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())
}

fn leer(modelos: &str) -> Result<Seis, String> {
    let bytes = std::fs::read(modelos).map_err(|e| format!("{modelos}: {e}"))?;
    Seis::lee(&bytes).ok_or_else(|| "los modelos están dañados o son de otra versión".into())
}

/// Un número del entorno, si está.
fn numero<T: std::str::FromStr>(clave: &str) -> Result<Option<T>, String> {
    let x = std::env::var(clave).ok().map(|x| x.parse());
    x.transpose()
        .map_err(|_| format!("{clave} no es un número"))
}

fn arrancar() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [orden, segundos] = args.as_slice() {
        if orden == "--escuchar" {
            let segundos = segundos.parse().map_err(|_| "¿cuántos segundos?")?;
            return motor()?.block_on(escuchar(segundos));
        }
    }
    let mut cambia = None;
    opciones(std::env::vars_os().inspect(|(n, v)| {
        if n.to_string_lossy()
            .eq_ignore_ascii_case("TG_CARTERA_CAMBIA")
            && !v.is_empty()
        {
            cambia = Some(Cambios::nuevo(Path::new(v).to_owned()));
        }
    }))?;
    let bolsa = std::env::var("TG_CARTERA_BOLSA").as_deref() == Ok("1");
    let parejas = numero("TG_CARTERA_PAREJAS")?.unwrap_or(0.0);
    let pide = |clave| std::env::var_os(clave).filter(|_| bolsa);
    let sabe = aprendido(
        pide("TG_CARTERA_BOLSA_APRENDIDO"),
        pide("TG_CARTERA_BOLSA_APRENDIDO_SHA256"),
    )?;
    let semana = de_semana(
        pide("TG_CARTERA_BOLSA_SEMANA"),
        pide("TG_CARTERA_BOLSA_SEMANA_SHA256"),
    )?;
    let resultados = resultados(
        pide("TG_CARTERA_BOLSA_RESULTADOS"),
        pide("TG_CARTERA_BOLSA_RESULTADOS_SHA256"),
    )?;
    let aperturas = aperturas(
        pide("TG_CARTERA_BOLSA_APERTURAS"),
        pide("TG_CARTERA_BOLSA_APERTURAS_SHA256"),
    )?;
    let en_uno = numero("TG_CARTERA_BOLSA_EN_UNO")?;
    let familias = familias(
        pide("TG_CARTERA_BOLSA_FAMILIAS"),
        pide("TG_CARTERA_BOLSA_FAMILIAS_SHA256"),
        en_uno,
    )?;
    let cada_bolsa = numero("TG_CARTERA_BOLSA_CADA")?;
    let quita = std::env::var("TG_CARTERA_BOLSA_QUITA").ok();
    let quita_semana = std::env::var("TG_CARTERA_BOLSA_SEMANA_QUITA").ok();
    let repartidor = repartidor(
        pide("TG_CARTERA_BOLSA_SEMANA_REGLA"),
        pide("TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256"),
    )?;
    let velas = std::env::var_os("TG_CARTERA_VELAS").filter(|r| !r.is_empty());
    let velas = velas.as_deref().map(Path::new);
    if let [modelos, orden] = args.as_slice() {
        if orden == "--mirar" {
            let seis = leer(modelos)?;
            let (sabe, semana) = (sabe.as_ref(), semana.as_ref());
            let grupos = familias.as_ref().zip(en_uno);
            let mira = mirar(
                &seis, bolsa, parejas, sabe, semana, cada_bolsa, velas, grupos,
            );
            return motor()?.block_on(mira);
        }
    }
    if std::env::var("TG_CARTERA_SEIS").as_deref() != Ok("1") {
        return Err("apagada: falta TG_CARTERA_SEIS=1".into());
    }
    let [modelos, estado, alto, resto @ ..] = args.as_slice() else {
        return Err("cartera_seis MODELOS ESTADO ALTO [PATRIMONIO]".into());
    };
    let seis = leer(modelos)?;
    let referencia = match resto.first() {
        None => None,
        Some(x) => {
            let usdt = x.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0);
            let ahora = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|e| e.to_string())?;
            Some((
                dia_utc(ahora.as_millis() as u64),
                usdt.ok_or("el patrimonio no es una cantidad")?,
            ))
        }
    };
    let (clave, secreto) = CLAVES
        .iter()
        .find_map(|(c, s)| Some((std::env::var(c).ok()?, std::env::var(s).ok()?)))
        .ok_or("no hay una pareja de claves de Testnet")?;
    let hasta = match std::env::var("TG_CARTERA_HASTA") {
        Ok(x) => Some(x.parse().map_err(|_| "TG_CARTERA_HASTA no es una hora")?),
        Err(_) => None,
    };
    let config = Configuracion {
        activa: true,
        cambia: cambia.as_ref(),
        base: TESTNET,
        estado: Path::new(estado),
        alto: Path::new(alto),
        hasta,
        // Sin hora todavía, puede llegar en un cambio
        relevo: hasta.is_none_or(|h| h > 1)
            && std::env::var("TG_CARTERA_RELEVO").as_deref() == Ok("1"),
        referencia,
        tamano: numero("TG_CARTERA_TAMANO")?.unwrap_or(1.0),
        tope: numero("TG_CARTERA_TOPE")?,
        freno: numero("TG_CARTERA_FRENO")?,
        suelo: numero("TG_CARTERA_SUELO")?,
        bolsa,
        tamano_bolsa: numero("TG_CARTERA_BOLSA_TAMANO")?,
        aprendido: sabe.as_ref(),
        semana: semana.as_ref(),
        cada_bolsa,
        cada_semana: numero("TG_CARTERA_BOLSA_SEMANA_CADA")?,
        en_uno,
        familias: familias.as_ref(),
        cada_precio: std::env::var("TG_CARTERA_BOLSA_CADA_PRECIO").as_deref() == Ok("1"),
        pierde_bolsa: numero("TG_CARTERA_BOLSA_PIERDE")?,
        suelta_bolsa: numero("TG_CARTERA_BOLSA_SUELTA")?,
        dolares_semana: numero("TG_CARTERA_BOLSA_SEMANA_DOLARES")?,
        delante_bolsa: std::env::var("TG_CARTERA_BOLSA_DELANTE").as_deref() == Ok("1"),
        contratos_bolsa: numero("TG_CARTERA_BOLSA_CONTRATOS")?,
        juntos_bolsa: numero("TG_CARTERA_BOLSA_JUNTOS")?,
        quita_bolsa: quita.as_deref(),
        quita_semana: quita_semana.as_deref(),
        repartidor: repartidor.as_ref(),
        resultados: resultados.as_ref(),
        aperturas: aperturas.as_ref(),
        recoge: numero("TG_CARTERA_RECOGE")?.unwrap_or(0),
        parejas,
        velas,
    };
    let aviso = motor()?.block_on(ejecutar(config, &seis, &clave, &secreto))?;
    if let Some(fin) = aviso.as_ref().filter(|s| s.starts_with("RELEVO ")) {
        println!("FIN {fin}");
        return Ok(());
    }
    println!(
        "{}",
        despedida(execution_engine::reparto::activo(), aviso.as_deref())
    );
    Ok(())
}

fn despedida(compartida: bool, aviso: Option<&str>) -> String {
    match aviso {
        Some(e) => format!("FIN sin comprobar la cuenta. AVISO: {e}"),
        None if compartida => "FIN cartera Seis a cero".into(),
        None => "FIN cuenta a cero".into(),
    }
}

#[test]
fn un_aviso_no_certifica_que_la_cuenta_este_vacia() {
    assert_eq!(despedida(false, None), "FIN cuenta a cero");
    assert_eq!(despedida(true, None), "FIN cartera Seis a cero");
    for compartida in [true, false] {
        let aviso = despedida(compartida, Some("sin contratos de bolsa"));
        assert_eq!(
            aviso,
            "FIN sin comprobar la cuenta. AVISO: sin contratos de bolsa"
        );
    }
}

/// 0: dijo FIN. 1: puede quedar algo abierto y hay que volver a entrar a cerrarlo. 2: no lo hay, porque el
/// diario se escribe antes de la primera orden y no existe.
fn main() {
    if let Err(e) = arrancar() {
        eprintln!("cartera_seis: {e}");
        let diario = std::env::args_os().nth(2);
        let hubo = diario.is_none_or(|d| !matches!(Path::new(&d).try_exists(), Ok(false)));
        std::process::exit(if hubo { 1 } else { 2 });
    }
}
