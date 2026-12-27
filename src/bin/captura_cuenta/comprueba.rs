//! Adaptador de captura. No admite ni una base ni rutas por línea de órdenes.
use super::*;
use quantum_engine::cartera_viva::comprobacion::{comprobar, Fuente, Lectura};

struct SoloLectura {
    cliente: BinanceClient,
    par: Credenciales,
}

impl Fuente for SoloLectura {
    async fn get(&mut self, ruta: &'static str, firma: Option<&str>) -> Lectura {
        let url = format!("{}{ruta}", self.cliente.get_base_url());
        let Some(parametros) = firma else {
            return Ok((Default::default(), publica(&url).await?));
        };
        // La reserva incluye esta lectura del reloj, también cuando no hay símbolo.
        let hora = self
            .cliente
            .fetch_server_time()
            .await
            .map_err(|_| "Sin reloj.")?;
        let mut consulta = parametros.to_owned();
        if !consulta.is_empty() {
            consulta.push('&');
        }
        consulta.push_str(&format!("recvWindow={RECV_WINDOW_MS}&timestamp={hora}"));
        let firma = firmar(&consulta, &self.par.secreto)?;
        let (uso, cuerpo) = self
            .cliente
            .get_payload(&format!("{url}?{consulta}&signature={firma}"))
            .await
            .map_err(|_| "Falló el GET.")?;
        filtrar_salida(&cuerpo, &[&self.par.llave, &self.par.secreto, &firma])?;
        Ok((uso, cuerpo))
    }
}

fn dedicada(huella: &str, entorno: &impl Fn(&str) -> Option<String>) -> bool {
    entorno("TG_CUENTA_DEDICADA_SHA256").as_deref() == Some(huella)
        && entorno("TG_MONEDAS_BOT").is_none()
        && entorno("TG_PARTE_CAPITAL").is_none()
}

pub(super) async fn ejecutar(
    salida: &Path,
    entorno: &impl Fn(&str) -> Option<String>,
    cliente: BinanceClient,
    par: Credenciales,
) -> Resultado<()> {
    let mut fuente = SoloLectura { cliente, par };
    let huella = format!("{:x}", Sha256::digest(fuente.par.llave.as_bytes()));
    let alta = entorno("TG_APERTURA_FUTUROS_UTC");
    let apartados = entorno("TG_CARTERA_BOLSA_QUITA").unwrap_or_default();
    let hoja = comprobar(
        &mut fuente,
        &huella[..6],
        dedicada(&huella, entorno),
        alta.as_deref(),
        &apartados,
    )
    .await;
    let nombre = format!("cuenta_{}", Utc::now().format("%Y%m%d_%H%M"));
    let texto = hoja.markdown();
    let json = serde_json::to_string_pretty(&hoja).map_err(|_| "No se pudo preparar la hoja.")?;
    let privados = [
        fuente.par.llave.as_str(),
        fuente.par.secreto.as_str(),
        huella.as_str(),
    ];
    filtrar_salida(&json, &privados)?;
    if privados.iter().any(|p| texto.contains(*p)) {
        return Err("Hoja descartada por privacidad.");
    }
    // El lanzador recibe el JSON sólo después de la hoja. Nunca se pisa otra del mismo minuto.
    escribir_nuevo(&salida.join(format!("{nombre}.md")), texto.as_bytes())?;
    escribir_seguro(salida, &format!("{nombre}.json"), &json)?;
    if hoja.lista {
        Ok(())
    } else {
        Err("NO LISTA. Revise las líneas MAL de la hoja.")
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn orden_sin_base_ni_filtro() {
        let leer = |args: &[&str]| argumentos_de(args.iter().map(|s| std::ffi::OsString::from(*s)));
        assert!(matches!(
            leer(&["comprueba", "--salida", "x"]),
            Ok((Comando::Comprueba, _))
        ));
        assert!(leer(&["comprueba", "--base", "otra", "--salida", "x"]).is_err());
        assert!(leer(&["comprueba", "BTCUSDT", "--salida", "x"]).is_err());
        assert!(conexion_testnet(&Comando::Comprueba, &|_| None).is_err());
    }

    #[test]
    fn seis_caracteres_no_autorizan_una_cuenta() {
        let h = "a".repeat(64);
        let fijada = |k: &str| (k == "TG_CUENTA_DEDICADA_SHA256").then(|| h.clone());
        assert!(dedicada(&h, &fijada));
        assert!(!dedicada(&h, &|_| None));
        assert!(!dedicada(&format!("aaaaaa{}", "b".repeat(58)), &fijada));
        for reparto in ["TG_MONEDAS_BOT", "TG_PARTE_CAPITAL"] {
            assert!(!dedicada(&h, &|k| fijada(k)
                .or_else(|| (k == reparto).then(|| "1".into()))));
        }
    }
}
