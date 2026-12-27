//! `println!` y `eprintln!` que no tumban el programa.
//!
//! Los de la biblioteca estándar entran en pánico si la salida se rompe: la cerró quien los
//! abrió, o se llenó el disco adonde iba. A un programa sin ventana nadie le lee la salida,
//! y no puede morir por un mensaje. Va delante de los demás módulos: con `#[macro_use]`
//! estos nombres valen desde su línea hacia abajo.

macro_rules! println {
    ($($que:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stdout(), $($que)*);
    }};
}

macro_rules! eprintln {
    ($($que:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($que)*);
    }};
}
