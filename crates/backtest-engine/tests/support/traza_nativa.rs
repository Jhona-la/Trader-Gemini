//! La traza y los contadores de rechazos son del proceso completo.
pub fn ejecutada_en_hijo(nombre: &str) -> bool {
    let marca = format!("traza nativa de {nombre}");
    if std::env::var("TG_PRUEBA_TRAZA").as_deref() == Ok(nombre) {
        println!("{marca}");
        return false;
    }
    let salida = std::process::Command::new(std::env::current_exe().expect("binario de pruebas"))
        .args(["--exact", nombre, "--include-ignored", "--nocapture"])
        .env("TG_PRUEBA_TRAZA", nombre)
        .env("TG_TRACE_NATIVO", "1")
        .output()
        .expect("ejecutar con traza");
    let texto = String::from_utf8_lossy(&salida.stdout);
    print!("{texto}");
    eprint!("{}", String::from_utf8_lossy(&salida.stderr));
    // Un filtro que no encontró la prueba también sale con código cero.
    assert!(
        salida.status.success() && texto.contains(&marca),
        "{nombre}"
    );
    true
}
