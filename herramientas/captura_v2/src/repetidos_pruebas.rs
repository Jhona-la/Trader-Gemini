//! Pruebas de lo que se guarda una sola vez, con archivos de verdad.

use super::*;
use std::{collections::HashSet, sync::atomic::AtomicU32};

struct Mesa(PathBuf);

impl Mesa {
    fn nueva(nombre: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "repetidos_{}_{}_{}_{nombre}",
            std::process::id(),
            ahora_ms(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(p.join("disco")).unwrap();
        Self(p)
    }

    fn pon(&self, ruta: &str, texto: &str) -> PathBuf {
        let p = self.0.join(ruta);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, texto.repeat(5000)).unwrap();
        p
    }

    fn reglas(&self) -> (Reglas, Regla) {
        let d = |x: &str| self.0.join(x).display().to_string();
        let r = Reglas::de(&json!({
            "raices": [d("")], "carpeta": d("disco"), "cintas": [], "tope_cintas_gb": 1,
            "reserva_gb": 1, "solo_grabar_gb": 2, "trabajo_gb": 3, "comodo_gb": 4, "dias_aviso": 1,
            "foto_cada_h": 1,
            "repetidos": {"donde": [d("salidas"), d("integrador")], "salvo": [d("salidas/no")],
                          "sin_tocar_d": 14, "unir": true},
        }))
        .unwrap();
        let g = r.repetidos.clone().unwrap();
        (r, g)
    }

    /// Como si hoy fuera dentro de tantos días.
    fn une(&self, dias: u64, de_verdad: bool) -> Union {
        let (r, g) = self.reglas();
        unir(&r, &g, en(dias), de_verdad, None).unwrap()
    }

    fn libro(&self) -> Vec<Value> {
        let mut v = Vec::new();
        for e in fs::read_dir(self.0.join("disco")).unwrap() {
            let p = e.unwrap().path();
            if p.to_string_lossy().ends_with(".jsonl.zst") {
                let t = zstd::decode_all(File::open(p).unwrap()).unwrap();
                v.extend(
                    String::from_utf8(t)
                        .unwrap()
                        .lines()
                        .map(|l| serde_json::from_str(l).unwrap()),
                );
            }
        }
        v
    }
}

impl Drop for Mesa {
    fn drop(&mut self) {
        // Windows no borra lo de sólo lectura sin quitárselo antes.
        let mut pila = vec![self.0.clone()];
        while let Some(d) = pila.pop() {
            for e in fs::read_dir(d).into_iter().flatten().flatten() {
                match e.file_type() {
                    Ok(t) if t.is_dir() => pila.push(e.path()),
                    Ok(t) if t.is_file() => drop(solo_lectura(&e.path(), false)),
                    _ => {}
                }
            }
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn en(dias: u64) -> SystemTime {
    SystemTime::now() + Duration::from_secs(dias * 86_400)
}

fn id(p: &Path) -> (u64, u64) {
    identidad(p).unwrap().0
}

fn sola(p: &Path) -> bool {
    fs::metadata(p).unwrap().permissions().readonly()
}

#[test]
fn lo_identico_ocupa_una_vez_y_sigue_en_su_sitio() {
    let m = Mesa::nueva("une");
    let a = m.pon("salidas/uno/src/executor.rs", "igual");
    let b = m.pon("salidas/dos/src/executor.rs", "igual");
    let c = m.pon("integrador/tres/otro_nombre.txt", "igual");
    let d = m.pon("integrador/tres/distinto.txt", "iguaL");
    let e = m.pon("integrador/tres/solo.txt", "no hay otro como este");
    let resto = m.0.join("salidas/uno/src").join(NUEVO);
    fs::hard_link(&e, &resto).unwrap();
    let dir = c.parent().unwrap();
    pon_fecha(dir, SystemTime::now() - Duration::from_secs(9000)).unwrap();
    let fecha = fs::metadata(dir).unwrap().modified().unwrap();

    // Mirar no cambia nada, y dice lo mismo que después se libera.
    let u = m.une(15, false);
    assert_eq!((u.lotes, u.mirados, u.archivos, u.se_quedan), (3, 5, 2, 0));
    assert!(id(&a) != id(&b) && m.libro().is_empty() && resto.exists());
    let v = m.une(15, true);
    assert_eq!((v.archivos, v.bytes), (u.archivos, u.bytes));
    assert!(v.bytes >= 2 * 25_000 && v.por_raiz.values().sum::<u64>() == v.bytes);

    assert!(id(&a) == id(&b) && id(&b) == id(&c) && !resto.exists());
    for p in [&a, &b, &c] {
        assert_eq!(fs::read_to_string(p).unwrap(), "igual".repeat(5000));
        assert!(sola(p), "escribir encima de uno los cambiaría todos");
    }
    assert!(id(&d) != id(&a) && !sola(&d) && !sola(&e));
    assert_eq!(fs::read_to_string(&d).unwrap(), "iguaL".repeat(5000));
    assert_eq!(fs::metadata(dir).unwrap().modified().unwrap(), fecha);

    // El libro dice qué se unió con qué, y las fechas de antes.
    let l = m.libro();
    assert_eq!(l.len(), 2);
    assert!(l.iter().all(|x| x["bytes"] == 25_000
        && x["escrito_utc_ms"].as_u64() > Some(1)
        && x["sha256"].as_str().unwrap().len() == 32));

    // Otra vez ya no hay nada que hacer.
    assert_eq!(m.une(15, true).archivos, 0);
    // Borrar o sustituir uno, quitándole antes el sólo lectura, no toca a los demás.
    borra(&b).unwrap();
    let nuevo = m.pon("aparte", "otra cosa");
    solo_lectura(&c, false).unwrap();
    fs::rename(nuevo, &c).unwrap();
    assert_eq!(fs::read_to_string(&a).unwrap(), "igual".repeat(5000));
}

#[test]
fn una_carpeta_con_algo_reciente_no_se_toca() {
    let m = Mesa::nueva("abierta");
    let a = m.pon("salidas/vieja/x.txt", "igual");
    let b = m.pon("salidas/viva/hondo/x.txt", "igual");
    let c = m.pon("salidas/otra/x.txt", "igual");
    m.pon("salidas/viva/hondo/mas/hoy.txt", "recien");
    let f = File::options()
        .write(true)
        .open(m.0.join("salidas/viva/hondo/mas/hoy.txt"))
        .unwrap();
    f.set_modified(en(14)).unwrap();
    // Con trece días todavía no hay ninguna cerrada.
    let u = m.une(13, true);
    assert_eq!((u.lotes, u.archivos), (0, 0));
    let u = m.une(15, true);
    assert_eq!((u.lotes, u.archivos), (2, 1));
    assert!(id(&a) == id(&c) && id(&b) != id(&a) && !sola(&b));
}

/// El caso que debe fallar: se comparan, y antes de unirlos alguien guarda encima de uno de los dos.
#[test]
fn lo_que_se_guarda_mientras_se_miraba_no_se_pisa() {
    for cambia in ["uno", "dos", ""] {
        let m = Mesa::nueva("carrera");
        let [a, b] = ["uno", "dos"].map(|l| m.pon(&format!("salidas/{l}/x.txt"), "igual"));
        let mut c = Cerradas::default();
        for l in ["uno", "dos"] {
            c.lote(m.0.join("salidas").join(l), en(15), &[]);
        }
        let f = [0, 1].map(|i| {
            Ficha::de(
                &c,
                Nombre {
                    i,
                    id: id(&c.ruta(i)),
                },
            )
            .unwrap()
        });
        if !cambia.is_empty() {
            // Como guarda un editor: otro archivo con ese nombre, del mismo tamaño y con la misma fecha
            let (p, nuevo) = (
                m.0.join("salidas").join(cambia).join("x.txt"),
                m.0.join("n"),
            );
            fs::write(&nuevo, "nuevo".repeat(5000)).unwrap();
            pon_fecha(&nuevo, fs::metadata(&p).unwrap().modified().unwrap()).unwrap();
            fs::rename(&nuevo, p).unwrap();
        }
        let quietos = || Some([f[0].quieto(&c.archivos[0])?, f[1].quieto(&c.archivos[1])?]);
        assert_eq!(une(&a, &b, quietos).is_ok(), cambia.is_empty());
        assert_eq!(id(&a) == id(&b), cambia.is_empty());
        let queda = |p: &Path| fs::read_to_string(p).unwrap().starts_with("nuevo");
        assert_eq!([queda(&a), queda(&b)], [cambia == "uno", cambia == "dos"]);
        assert!(!b.with_file_name(NUEVO).exists() && !sola(&b));
    }
}

/// El caso que debe fallar: mirarlos y soltarlos antes de cambiar el nombre deja sitio para que alguien escriba.
#[test]
fn siguen_abiertos_hasta_que_el_nombre_ha_cambiado() {
    struct Suelta<'a>(&'a Path, &'a Path, &'a std::cell::Cell<bool>);
    impl Drop for Suelta<'_> {
        fn drop(&mut self) {
            self.2.set(id(self.0) == id(self.1));
        }
    }
    let m = Mesa::nueva("abiertos");
    let [a, b, c] = ["uno", "dos", "tres"].map(|l| m.pon(&format!("salidas/{l}/x.txt"), "igual"));
    let unidos = std::cell::Cell::new(false);
    une(&a, &b, || Some(Suelta(&a, &b, &unidos))).unwrap();
    assert!(unidos.get(), "se soltaron antes");
    let quietos = || {
        let v = [abre_quieto(&a).ok()?, abre_quieto(&c).ok()?];
        let escribe = |p: &Path| File::options().append(true).open(p).is_ok();
        assert!(cfg!(not(windows)) || !escribe(&a) && !escribe(&c));
        Some(v)
    };
    une(&a, &c, quietos).unwrap();
    assert_eq!(id(&a), id(&c));
}

#[test]
fn hay_archivos_que_no_se_unen_nunca() {
    let m = Mesa::nueva("nunca");
    for l in ["uno", "dos"] {
        m.pon(&format!("salidas/{l}/estado.sqlite"), "igual");
        m.pon(&format!("salidas/{l}/.git/logs/HEAD"), "igual");
        m.pon(&format!("salidas/{l}/.git/objects/pack/a.pack"), "paquete");
        m.pon(&format!("salidas/no/{l}/x.txt"), "igual");
        fs::write(m.0.join(format!("salidas/{l}/corto.txt")), "igual").unwrap();
    }
    m.pon("salidas/suelto.txt", "igual");
    // La carpeta que se mira puede ser el propio repositorio.
    m.pon("integrador/.git/index", "igual");
    m.pon("integrador/.git/logs/HEAD", "igual");
    m.pon("integrador/.git/objects/pack/a.pack", "paquete");
    let u = m.une(15, true);
    // Sólo los objetos de git, que git no reescribe.
    assert_eq!(u.archivos, 2);
    let p = |l: &str| m.0.join(format!("salidas/{l}/.git/objects/pack/a.pack"));
    assert_eq!(id(&p("uno")), id(&p("dos")));
}

#[test]
fn respeta_salvo_al_entrar_en_los_objetos_de_git() {
    let m = Mesa::nueva("objetos");
    let objeto = m.pon("integrador/.git/objects/uno", "igual");
    let dir = objeto.parent().unwrap();
    let mut c = Cerradas::default();
    c.lote(dir.parent().unwrap().into(), en(15), &[clave(dir)]);
    assert_eq!(c.mirados, 0);
    assert!(c.archivos.is_empty());
    #[cfg(unix)]
    {
        let git = m.0.join("otro/.git");
        fs::create_dir_all(&git).unwrap();
        std::os::unix::fs::symlink(dir, git.join("objects")).unwrap();
        c.lote(git, en(15), &[]);
        assert_eq!(c.mirados, 0);
    }
}

#[test]
#[cfg(unix)]
fn no_entra_en_enlaces_ni_cuenta_dos_veces_lo_ya_unido() {
    let m = Mesa::nueva("enlaces");
    let a = m.pon("salidas/uno/x.txt", "igual");
    let b = m.0.join("salidas/uno/y.txt");
    fs::hard_link(&a, &b).unwrap();
    let c = m.pon("salidas/dos/x.txt", "igual");
    let fuera = m.pon("fuera/x.txt", "igual");
    std::os::unix::fs::symlink(m.0.join("fuera"), m.0.join("salidas/dos/enlace")).unwrap();
    let u = m.une(15, true);
    assert_eq!(id(&a), id(&c));
    assert_ne!(id(&fuera), id(&a));
    // a y b ya eran el mismo: sea quien sea el que se queda, se libera uno.
    let uno = ocupa(&a, &fs::metadata(&a).unwrap());
    assert_eq!(u.bytes, uno, "{u:?}");
}

/// El caso que debe fallar: el permiso es del archivo y no del nombre, y al unir uno de sus nombres se le quita al otro, que
/// está donde no se mira. Lo vio el revisor de GitHub.
#[test]
fn el_que_tiene_otro_nombre_fuera_se_queda_como_esta() {
    for fijo in [false, true] {
        let m = Mesa::nueva("fuera");
        let [a, b, c] =
            ["uno", "dos", "tres"].map(|l| m.pon(&format!("salidas/{l}/x.txt"), "igual"));
        let fuera = m.0.join("fuera.txt");
        fs::hard_link(&b, &fuera).unwrap();
        solo_lectura(&b, fijo).unwrap();
        let u = m.une(15, true);
        assert_eq!((u.archivos, u.se_quedan), (1, 1));
        assert!(id(&a) == id(&c) && id(&b) == id(&fuera) && id(&a) != id(&b));
        assert!(sola(&fuera) == fijo && sola(&a));
    }
}

#[test]
fn de_lo_ya_unido_se_lee_un_nombre_y_se_unen_todos() {
    let m = Mesa::nueva("nombres");
    let mut p: Vec<_> = ["a", "b", "c"]
        .map(|d| m.pon(&format!("salidas/{d}/x.txt"), "igual"))
        .into();
    assert_eq!(m.une(16, true).archivos, 2);
    p.push(m.pon("salidas/d/x.txt", "igual"));
    // Que la copia suelta sea posterior aun si el reloj redondea las fechas.
    pon_fecha(&p[3], en(1)).unwrap();
    let mut c = Cerradas::default();
    for x in &p {
        c.lote(x.parent().unwrap().into(), en(16), &[]);
    }
    let todos = [0, 1, 2, 3];
    let indices = |n: &[Nombre]| n.iter().map(|x| x.i).collect::<Vec<_>>();
    let mut v: Vec<_> = por_archivo(&c, None).iter().map(|n| indices(n)).collect();
    v.sort();
    assert_eq!(v, [vec![0, 1, 2], vec![3]]);
    let g = iguales(&c, None);
    assert!(g.len() == 1 && indices(&g[0].0) == todos);
    assert_eq!(m.une(16, true).archivos, 1);
    assert!(p.iter().all(|x| id(x) == id(&p[0])));
    // Con todo unido no hay nada que leer entero ni que unir.
    assert!(por_archivo(&c, None).is_empty());
    assert!(iguales(&c, None).is_empty());
}

#[test]
fn un_nombre_sustituido_no_presta_ni_hereda_la_huella() {
    let m = Mesa::nueva("sustituido");
    let a = m.pon("salidas/uno/x.txt", "igual");
    let b = a.with_file_name("otro.txt");
    fs::hard_link(&a, &b).unwrap();
    let mut c = Cerradas::default();
    c.lote(a.parent().unwrap().into(), en(15), &[]);
    let otra = m.pon("salidas/dos/x.txt", "igual");
    c.lote(otra.parent().unwrap().into(), en(15), &[]);
    let grupos = por_archivo(&c, None);
    assert_eq!(grupos.len(), 2);
    let nombres = grupos.iter().find(|g| g.len() == 2).unwrap();
    // Mismo tamaño y fecha. La ruta que representa a los dos apunta ahora a otros bytes.
    let primero = nombres[0];
    let ruta = c.ruta(primero.i);
    let nuevo = m.pon("nuevo.txt", "nuevo");
    pon_fecha(&nuevo, c.archivos[primero.i].escrito).unwrap();
    fs::rename(nuevo, &ruta).unwrap();
    assert!(huella(&ruta, primero.id, PRINCIPIO).is_none());
    assert!(Ficha::de(&c, primero).is_none());
    assert!(Ficha::de(&c, nombres[1]).is_some());
    assert_eq!(fs::read_to_string(ruta).unwrap(), "nuevo".repeat(5000));
}

#[test]
fn al_agrupar_no_cambia_el_permiso_de_un_nombre_excluido() {
    let m = Mesa::nueva("excluido");
    let a = m.pon("salidas/uno/x.txt", "igual");
    let b = a.with_file_name("tambien.txt");
    fs::hard_link(&a, &b).unwrap();
    let fuera = m.0.join("salidas/no/x.txt");
    fs::create_dir_all(fuera.parent().unwrap()).unwrap();
    fs::hard_link(&a, &fuera).unwrap();
    let otro = m.pon("salidas/dos/x.txt", "igual");
    let antes = id(&a);
    for ejecutar in [false, true] {
        let u = m.une(15, ejecutar);
        assert_eq!((u.archivos, u.bytes, u.se_quedan), (0, 0, 2));
        assert!(id(&otro) != antes && !sola(&otro));
        for p in [&a, &b, &fuera] {
            assert_eq!(id(p), antes);
            assert!(!sola(p));
        }
        assert!(m.libro().is_empty());
    }
}

#[test]
fn al_llegar_al_tope_de_nombres_empieza_otro() {
    let m = Mesa::nueva("tope");
    let v: Vec<_> = (0..10)
        .map(|i| m.pon(&format!("salidas/l{i}/x.txt"), "igual"))
        .collect();
    let u = m.une(15, true);
    let ids: HashSet<_> = v.iter().map(|p| id(p)).collect();
    // Con cuatro nombres por archivo, diez son tres archivos.
    assert_eq!((ids.len(), u.archivos), (3, 7));
}

#[test]
fn lo_grande_solo_se_une_si_es_igual_hasta_el_final() {
    let m = Mesa::nueva("grande");
    let mut t = "x".repeat(3 << 20);
    let a = m.0.join("salidas/a/g.bin");
    let b = m.0.join("salidas/b/g.bin");
    let c = m.0.join("salidas/c/g.bin");
    for p in [&a, &b, &c] {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
    }
    fs::write(&a, &t).unwrap();
    fs::write(&b, &t).unwrap();
    t.replace_range(t.len() - 1.., "y");
    fs::write(&c, &t).unwrap();
    let u = m.une(15, true);
    assert_eq!(u.archivos, 1);
    assert!(id(&a) == id(&b) && id(&c) != id(&a));
    assert!(fs::read_to_string(&c).unwrap().ends_with('y'));
}

#[test]
fn si_no_se_puede_unir_todo_sigue_como_estaba() {
    let m = Mesa::nueva("falla");
    let a = m.pon("salidas/uno/x.txt", "igual");
    let b = m.0.join("salidas/dos/x.txt");
    assert!(une(&a, &b, || Some(())).is_err(), "la carpeta no existe");
    let b = m.pon("salidas/dos/x.txt", "otro");
    let falta = m.0.join("salidas/uno/no_existe");
    assert!(une(&falta, &b, || Some(())).is_err());
    assert_eq!(fs::read_to_string(&b).unwrap(), "otro".repeat(5000));
    assert_eq!(fs::read_dir(b.parent().unwrap()).unwrap().count(), 1);
    // Un sobrante de una vez anterior no estorba, y lo de sólo lectura también se une.
    fs::write(b.with_file_name(".uno~"), "resto").unwrap();
    solo_lectura(&b, true).unwrap();
    une(&a, &b, || Some(())).unwrap();
    assert_eq!(id(&a), id(&b));
    assert_eq!(fs::read_dir(b.parent().unwrap()).unwrap().count(), 1);
}

#[test]
fn borrar_un_nombre_no_les_quita_el_solo_lectura_a_los_demas() {
    let m = Mesa::nueva("resto");
    let a = m.pon("salidas/uno/x.txt", "igual");
    let otro = m.pon("salidas/dos/y.txt", "otro");
    let resto = otro.with_file_name(NUEVO);
    fs::hard_link(&a, &resto).unwrap();
    solo_lectura(&a, true).unwrap();
    // No se puede borrar: en Windows lo tiene alguien, y en los demás la carpeta no deja (al que manda en todo, sí)
    #[cfg(windows)]
    let abierto = {
        use std::os::windows::fs::OpenOptionsExt;
        File::options().read(true).share_mode(1).open(&resto)
    };
    #[cfg(unix)]
    solo_lectura(resto.parent().unwrap(), true).unwrap();
    let borrado = borra(&resto);
    #[cfg(windows)]
    drop(abierto);
    #[cfg(unix)]
    fs::set_permissions(
        resto.parent().unwrap(),
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .unwrap();
    assert_eq!(borrado.is_err(), resto.exists());
    assert!(sola(&a));
    if borrado.is_err() {
        borra(&resto).unwrap();
    }
    assert!(sola(&a) && !resto.exists());
}

#[test]
fn el_vigilante_lo_hace_solo_una_vez_a_la_semana() {
    let m = Mesa::nueva("solo");
    let a = m.pon("salidas/uno/x.txt", "igual");
    let b = m.pon("salidas/dos/x.txt", "igual");
    let hace_20 = SystemTime::now() - Duration::from_secs(20 * 86_400);
    for p in [&a, &b] {
        let t = fs::FileTimes::new().set_modified(hace_20);
        #[cfg(windows)]
        let t = std::os::windows::fs::FileTimesExt::set_created(t, hace_20);
        let f = File::options().write(true).open(p).unwrap();
        f.set_times(t).unwrap();
        pon_fecha(p.parent().unwrap(), hace_20).unwrap();
    }
    let (r, _) = m.reglas();
    let mut v = Vigia::sigue(r, None);
    let ahora = ahora_ms();
    v.une_repetidos(ahora).unwrap();
    while !v.uniendo.as_ref().unwrap().is_finished() {
        thread::sleep(Duration::from_millis(5));
    }
    v.une_repetidos(ahora).unwrap();
    assert!(v.uniendo.is_none(), "hasta dentro de una semana no vuelve");
    assert_eq!(v.unido["archivos"], 1);
    assert_eq!(id(&a), id(&b));
    v.une_repetidos(ahora + 8 * 24 * HORA).unwrap();
    assert!(v.uniendo.is_some());
    v.uniendo.take().unwrap().join().unwrap().unwrap();
}

#[test]
fn salvo_tambien_protege_un_nombre_suelto() {
    let m = Mesa::nueva("sueltos");
    let a = m.pon("salidas/uno/guarda.bin", "igual");
    let b = m.pon("salidas/uno/libre.bin", "igual");
    let c = m.pon("salidas/dos/otro.bin", "igual");
    let temporal = m.pon("salidas/tres/.uno~", "reservado");
    let (r, mut g) = m.reglas();
    g.salvo.extend([clave(&a), clave(&temporal)]);
    let antes = id(&a);
    for ejecutar in [false, true] {
        let u = unir(&r, &g, en(15), ejecutar, None).unwrap();
        assert_eq!(u.archivos, 1);
        assert_eq!(id(&a), antes);
        assert!(!sola(&a) && temporal.exists());
        assert_eq!(id(&b) == id(&c), ejecutar);
        assert_ne!(id(&b), antes);
    }
}

#[test]
fn si_la_raiz_es_git_solo_entran_los_objetos() {
    let m = Mesa::nueva("raiz_git");
    let a = m.pon("repo/.git/objects/uno", "igual");
    let b = m.pon("repo/.git/objects/dos", "igual");
    let fuera = m.pon("repo/.git/logs/HEAD", "igual");
    let (r, mut g) = m.reglas();
    g.donde = vec![m.0.join("repo/.git")];
    let u = unir(&r, &g, en(15), true, None).unwrap();
    assert_eq!((u.mirados, u.archivos), (2, 1));
    assert_eq!(id(&a), id(&b));
    assert_ne!(id(&a), id(&fuera));
    assert!(!sola(&fuera));
}

#[cfg(unix)]
#[test]
fn no_sigue_un_enlace_en_la_propia_raiz() {
    let m = Mesa::nueva("raiz_enlace");
    let a = m.pon("fuera/uno/x.txt", "igual");
    let b = m.pon("fuera/dos/x.txt", "igual");
    std::os::unix::fs::symlink(m.0.join("fuera"), m.0.join("salidas")).unwrap();
    let u = m.une(15, true);
    assert_eq!((u.mirados, u.archivos), (0, 0));
    assert_ne!(id(&a), id(&b));
    assert!(!sola(&a) && !sola(&b));
}
