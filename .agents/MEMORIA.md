# MEMORIA DEL PROYECTO — Trader Gemini (estado vivo, versión corta)

> Este archivo lo importan `CLAUDE.md` y `AGENTS.md` en **cada** llamada de cada agente.
> Límite duro: **menos de 30 KB**. La historia completa NO va aquí: va a
> `.agents/memoria_archivo/` (ver índice al final). Al cerrar una ola, escribe aquí sólo
> lo que cambia el estado vigente (3 a 6 líneas) y el detalle en tu entrada de
> `AGENT_SYNC.md` o en el archivo histórico del mes.
>
> Reescrito por el integrador el 2026-11-10 (tarea 1 del encargo del operador). El
> contenido anterior (1.297.833 bytes, 11.671 líneas, SHA256
> `1184474E20D5080E9EFEA70AF3089FF750872B4DD3E80B2CF565E81A2F2FAB53`) está íntegro,
> sin cambiar una línea, en los 8 trozos del índice; su concatenación en orden
> reproduce ese SHA256.

## 1. Meta

- Objetivo único (regla `growth_over_wr` de `.agents/AGENTS.md`): crecimiento neto del
  capital real de la wallet del entorno (Demo o Producción) con interés compuesto. **No
  hace falta WR del 100 %.** La duplicación cada 72 h es una **meta** que exige
  evidencia OOS después de fees, funding y slippage; no es un rendimiento certificado
  ni una razón para forzar apalancamiento.
- Método: universo multivariante, continuo, temporal y espectral; una posición, un
  horizonte continuo (τ medida); fail-closed ante datos ausentes (`N/D`, nunca `0.0`
  inventado).

## 2. Estado actual (2026-12-25)

El tablero de cada día está en el PC: `Desktop/PC-Turbo/coordinador/PENDIENTES.md`. Aquí, sólo
lo que un agente necesita para no repetir trabajo.

- **Producción: NO-GO.** Testnet: la corrida F1 del 24 de diciembre salió bien salvo la
  recuperación tras un corte con una posición abierta (103 s; el límite son 30), arreglada en el
  PR 265. Se repite el 25 a las 17:30, con reserva el 26. F2 y F3, sin empezar. **No se compila
  en el PC hasta el 26.**
- **No hay genoma aceptado.** En julio, tres de los cuatro medidos ganan antes de comisiones y
  ninguno después: gen2 +4,19 y −1,98; A +2,87 y −2,60; B +0,48 y −4,26; gen5 −0,79 y −7,06
  (USDT sobre 1.655,85).
- **La única ventaja demostrada es la cartera de los modelos** (en main desde el 25, PR 266; programa
  aparte, `cartera_seis`; sólo arranca con `TG_CARTERA_SEIS=1` y sólo manda órdenes a Testnet, donde
  opera desde el 24 a las 22:00). Con seis modelos, en 29 meses que no vio, gana +17,2 % al año con t de 2,5. El último año, +9 % con acciones
  y +12 % sólo con monedas, t de 0,9 y 1,2: no se distingue de la suerte. Pide de 500 a 600 USDT de
  dinero por palanca: con 50 no cabe. Desde la versión 6 lleva además tres redes neuronales de diez
  arranques: en el diseño ganan a los seis en +5,1 % al año, t de 2,5. Se cuenta con la mitad.
- **Los modelos de la cartera se reentrenan cada trimestre** con `seis_reentrena CARPETA AAAA-MM-DD
  SALIDA`: baja el archivo público de Binance, no usa claves y no opera. No se entrenan a mano.
- **Doblar cada 72 horas no sale de nada de lo medido.** Con esa cartera haría falta multiplicarla
  por 687, y el 73 % de los caminos se arruina en los tres primeros días.
- Apagado por defecto y pendiente de F2: previsión del movimiento (`TG_SIGMA_PREVISTA=1`,
  PR 264) y consenso de las voces (`TG_CONSENSO=voces`, PR 262). Los paquetes del 25 (PR 271) y del 26
  de diciembre traen ocho variables más: están en sus descripciones.

### Probado y cerrado: no se repite sin algo nuevo

- Los 81 algoritmos dormidos como señal de dirección, y los 14 que parecían sumar algo.
- La cartera diaria v1, la cartera de la prima y exigir a cada entrada un recorrido de varias
  veces su coste.
- En la cartera, 25 ideas con la regla escrita antes; ha pasado una, las redes. No sumaron: velas de un
  minuto, contado, residuos de factores, oferta en circulación, recién listadas, interés abierto (pasó
  el diseño y falló la reserva), repartos por covarianza, moverse menos, dar menos peso a lo viejo y
  aprender a ordenar.
- Entrar en el bot con órdenes que esperan: 38 de 38 se rechazaron o se llenaron en contra.
- El oscilador y el rebote de 5 minutos, con órdenes que esperan y comisión 0: 16 variantes, todas
  pierden (`docs/apoyo-nube-20261224/RESULTADO_VUELTA.md`).
- Cobrar la diferencia de financiación entre el contrato en USDT y el de USDC de la misma moneda:
  existe y pasa su reserva (t de 2,1), pero son +0,4 % al año y menos de un USDT con 50
  (`docs/apoyo-nube-20261224/RESULTADO_PAREJA.md`).

### Lo que cuesta operar, por lado y en una orden pequeña

| Forma | USDT | USDC |
| --- | --- | --- |
| Cruzar | 6,3 a 6,8 pb | 5,5 a 6,0 pb |
| Esperar con el oscilador (`orden_cartera.rs`), 40 contratos | 3,6 a 3,7 pb | 2,0 a 2,2 pb |
| Lo mismo en los nueve con más dinero, con el sesgo del método sumado | 3,6 pb | 1,4 pb |

Una señal de minutos que espere en los dos lados tiene que ganar **más de 3 pb por operación en
USDC, o más de 7 en USDT**, y es un mínimo: las que siguen al libro se llenan peor justo cuando
aciertan. Se simula cada llenado (`docs/apoyo-nube-20261224/programas/vuelta.c`), no se resta una
media. La comisión 0 de USDC no tiene fecha de fin: hay que leer `commissionRate` cada día
(`docs/apoyo-nube-20261224/RESULTADO_USDC.md`). El bot todavía no admite esos contratos.

## 3. Decisiones vigentes (no reabrir sin evidencia nueva)

### Proceso y concurrencia (detalle en `.agents/AGENTS.md`)
- Varias sesiones editan en paralelo. Índice privado
  `GIT_INDEX_FILE=.git/index_[agent_id]`; `git add` sólo de tus archivos.
  Prohibidos `git add -A`, `git reset --hard`, checkouts forzados, `git stash`,
  `git clean`. No tocar índices, locks, worktrees ni procesos ajenos.
- Escribir primero en `.agent_tx/staging/[agent_id]/[ruta]`, comparar el Before con el
  archivo vivo y reemplazar de forma atómica; si cambió, reconciliar.
- Fusionar con `git merge-tree --write-tree`, diff contra **cada** padre y
  `--all-targets` antes de commitear: un auto-merge limpio no es un merge correcto
  (2026-09-25: Swing/Scalping y F-009 pasaron sin marcas de conflicto).
- `refs/heads/main` se avanza por CAS con el SHA anterior esperado. Sin push sin
  permiso del operador. Commits atómicos con prefijo de bloque.
- El mandato 9bdf (§§2,22,32) sustituye los topes de RAM/SSD anteriores. Compilar
  y probar SOLO por `scripts/cargo_semaforo.sh`, conforme a REGLAS_DE_TRABAJO.md:15
  (decisión del coordinador 14 nov 16:55, FA-063); el semáforo lleva la guarda de
  disco (DISCO-BAJO). Un único `target/` compartido; prohibidos targets
  alternativos. Worktrees: no retirar ajenos ni por inactividad.
- `god_engine.exe`: verificar dueño, PID y StartTime antes de detener; relanzar con
  `-RedirectStandardOutput`; log rotado con `TG_LOG_FILE=logs/demo_vNN.log` y stdout a
  `logs/demo_vNN.stdout.log` (nunca el mismo archivo).

### Motor (las que más se rompen al editar; historia en el archivo 06)
- **D-743 `puertas_del_continuo`**: una sola función con las cuatro puertas
  (viabilidad, invariante bayesiano D-472, ponderación ML F-009, vetos CVD/muro L2)
  para `fast_intent` y `slow_intent`. Cualquier cambio a las puertas va ahí.
- **D-745 / U-ERR-5**: una posición, un horizonte. `PositionHorizon` sólo tiene
  `Continuous`; el horizonte real es `Position::entry_tau_ms`. No reintroducir
  Swing/Scalping.
- **D-742**: el espectro temporal no opina con escalas τ no observadas.
- **D-753 + paridad**: `train_forest` reproduce el tape por
  `GodEngineCore::process_event` y exige paridad 48D con tolerancia cero contra
  `build_54d_tensor`.
- **D-752/D-756**: convicción por rama = cota de Wilson de su propio historial, sin
  literales.
- Riesgo: Kelly micro sin piso ficticio (se rechaza lo que no cabe en el tope de
  ruina), `min_notional` publicado del símbolo, correlación = Pearson real con signo.
- Evidencia financiera: gross no finito ⇒ `N/D`, nunca coerción a `0.0` seguida de
  restar fees (defecto de `causal_attribution.rs` reproducido por Sol 2026-11-09).
- Perfiles: `[profile.dev]` y `[profile.test]` con `debug = 0` y `strip = "symbols"`
  (mandato del operador 2026-10-22). No forzar `debug = 2`.

## 4. Cómo compilar y probar

### Windows (PC del operador, entorno principal)
- Toolchain fijado: `nightly-2026-06-30` (`rust-toolchain.toml`; lo comprueba
  `crates/quantum-arena/tests/toolchain_pin_contract.rs`). Target
  `x86_64-pc-windows-msvc`, enlazador `rust-lld`, `sccache`, `checksum-freshness`
  (contrato `rb_h2_frescura_por_contenido_contract.rs`).
- Revisión de tipos: `cargo check -p <crate>` POR EL SEMÁFORO
  (`bash scripts/cargo_semaforo.sh check -p <crate>`); el workspace entero y
  los builds en release quedan para el integrador, conforme a
  REGLAS_DE_TRABAJO.md:15 (FA-063).
- Pruebas de un crate: `bash scripts/cargo_semaforo.sh test -p <crate> --locked`
  (REGLAS_DE_TRABAJO.md:15, FA-063). Las CI usan
  `cargo +nightly-2026-06-30 test <paquetes> --locked -- --test-threads=1`
  (`.github/workflows/unit-suites.yml`, `replay-contracts.yml`): esa invocación
  es de CI, no un comando de agentes.
- No definir `RUSTFLAGS` de entorno: `build_loop.ps1` y `run_sim_5.ps1` lo rechazan; la
  configuración compartida está en `.cargo/config.toml` (dueño: integrador).
- Pruebas Python de scripts: `python -m unittest discover -s scripts/tests`.
- Una compilación pesada por agente a la vez (24 GB de RAM para 4 a 6 agentes).

### Linux (sesiones cloud)
- `os-guardian` es sólo-Windows; `cargo check` nativo en Linux falla también en main.
- Preparar la sesión: `rustup target add x86_64-pc-windows-gnu` e instalar `gcc-mingw-w64-x86-64` (prerrequisitos del comando siguiente).
- `bash scripts/cargo_semaforo.sh check --target x86_64-pc-windows-gnu -p <paquete>`
  (por módulo; el workspace queda para el integrador; REGLAS_DE_TRABAJO.md:15, FA-063)
- Tests: `wine64` y `CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUNNER=/usr/lib/wine/wine64
  WINEDEBUG=-all`, luego `bash scripts/cargo_semaforo.sh test --target
  x86_64-pc-windows-gnu -p <crate> --lib` (FA-063).
- Demo desde la nube: los hosts de Binance dan 403 y no hay claves; la demo se corre
  en el PC local salvo que el operador habilite red y variables `USE_TESTNET=true`,
  `BINANCE_TESTNET_API_KEY`, `BINANCE_TESTNET_SECRET_KEY`.

## 5. Mapa de áreas (encargo del operador, 2026-11-10)

| Agente | Área | Crates / archivos |
| --- | --- | --- |
| Sol (WorkBuddy) | Evidencia financiera (M1) | telemetry-server, telemetry-engine, audit-engine, flight-recorder |
| Codex QRA | Ejecución y paridad (M2) | execution-engine, risk-engine, `tests/host_oms_contract.rs` |
| AGY (Antigravity) | Señales y estrategias (sus olas) | signal-engine, strategy-core, feature-engine, dark-alpha-engine |
| Codex RB (DeepSeek Harness) | Datos y OOS | data-ingest, data-pipeline, storage-engine, backtest-engine |
| Integrador (Claude Code) | Integración e infraestructura | `Cargo.toml`, `Cargo.lock`, `.cargo/`, `.github/`, `scripts/`, `AGENT_SYNC.md`, `.agents/MEMORIA.md` |
| Claude (Cowork) | Coordinación | plan "Gestión de agentes de Trader Gemini" |

Crates sin dueño explícito en el encargo (`os-guardian`, `quantum-arena`,
`evolution-engine`, `god-engine-core`, `graph-architecture`, `omniscient-registry`,
`metacortex-engine`, `src/`): coordinar en `AGENT_SYNC.md` antes de tocarlos.

## 6. Archivos grandes: no leer enteros

`AGENT_SYNC_ARCHIVO.md`, `.agents/memoria_archivo/*`, `INFORME_FORENSE_MAESTRO.md`,
`FORENSIC_INTELLIGENCE_AUDIT.md`, `ATLAS_ANALITICO.md`: buscar con `rg -n` y leer sólo
el trozo necesario. No importarlos con `@` desde `CLAUDE.md`/`AGENTS.md`.

## 7. Índice del archivo histórico (`.agents/memoria_archivo/`)

Trozos contiguos del `MEMORIA.md` anterior, en su orden original (que no es
cronológico: las entradas nuevas se escribían arriba y algunas se añadían al final).
Líneas = líneas del archivo original.

| # | Archivo | Líneas | Bytes | Contenido |
| --- | --- | --- | --- | --- |
| 01 | [MEMORIA_01_2026-11-02_a_2026-11-10.md](memoria_archivo/MEMORIA_01_2026-11-02_a_2026-11-10.md) | 1-88 | 19.553 | Kimi V42 (CAS de código, limpieza de ramas, pila F1-049/F1-053), V35 F2A/F3/F4, corte Codex 11-02 |
| 02 | [MEMORIA_02_2026-10-19_a_2026-10-30.md](memoria_archivo/MEMORIA_02_2026-10-19_a_2026-10-30.md) | 89-2378 | 277.289 | Codex QRA T1/V3r2, Kimi V33/V34, Zero-Wait, censo C-F7b (Línea C), AGY Ω164-Ω220 |
| 03 | [MEMORIA_03_2026-10-15_a_2026-10-19.md](memoria_archivo/MEMORIA_03_2026-10-15_a_2026-10-19.md) | 2379-4068 | 232.645 | Codex RB (RET-45, RB-H1), AGY Ω125-Ω168, Línea C C-F5/C-F6/C-F7, BASE15 |
| 04 | [MEMORIA_04_2026-10-10_a_2026-10-14.md](memoria_archivo/MEMORIA_04_2026-10-10_a_2026-10-14.md) | 4069-6621 | 268.568 | AGY Ω61-Ω124 (desacoplamientos, CI) |
| 05 | [MEMORIA_05_2026-10-02_a_2026-10-09.md](memoria_archivo/MEMORIA_05_2026-10-02_a_2026-10-09.md) | 6622-9437 | 264.008 | AGY Ω10-Ω60, Qoder R7 (fichas de auditoría) |
| 06 | [MEMORIA_06_2026-09-25_a_2026-09-30.md](memoria_archivo/MEMORIA_06_2026-09-25_a_2026-09-30.md) | 9438-10806 | 107.043 | Olas 1-7, integración PR #4 «espectro predictivo» (decisiones D-742…D-757, cómo compilar desde Linux, hallazgos abiertos), Codex 09-28/09-30 |
| 07 | [MEMORIA_07_2026-10-01_a_2026-10-21.md](memoria_archivo/MEMORIA_07_2026-10-01_a_2026-10-21.md) | 10807-11556 | 112.889 | Olas 8-9, R4, B15, ROOT, AGY Ω178-Ω198, F7 |
| 08 | [MEMORIA_08_2026-11-04_a_2026-11-05.md](memoria_archivo/MEMORIA_08_2026-11-04_a_2026-11-05.md) | 11557-11671 | 15.838 | Kimi V35 R13A/R14A, V37 I-13 y backoff, V38 |
| — | [ORIGIN_2026-11-10_codex_rb_y_agy.md](memoria_archivo/ORIGIN_2026-11-10_codex_rb_y_agy.md) | (origin/main) | 13.283 | Codex RB RB-N1, RB-V1a/b/c, RB-E2; AGY olas 30 y 31. Llegó por origin/main después del corte; no entra en la unión de `MEMORIA_0*` |

`COORDINACION_CODEX_2026-09-28.md` (1,76 MB, buzón append-only) sigue en la raíz porque
se escribió el 2026-11-10 (AGY Ola 32, Kimi V42, GLM-222); se moverá a esta carpeta cuando
lleve más de 24 h sin cambios. El registro cerrado de `AGENT_SYNC.md` está en
`AGENT_SYNC_ARCHIVO.md` (raíz).

Para reconstruir el original (bytes LF, sin BOM), concatenar en orden 01…08:
`cat .agents/memoria_archivo/MEMORIA_0*.md > MEMORIA_original.md`.
