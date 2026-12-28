# Opciones de la cartera (cartera_seis)

Para quien configura una corrida. Cada fila sale del código, no del nombre. "Si no se pone" es lo que hace el programa sin esa opción.

Un nombre que empiece por TG_CARTERA_ y no esté aquí, o un interruptor que no diga 1, 0 o nada, y el programa no arranca (src/cartera_viva/opciones.rs). scripts/tests/test_opciones.py mira que esta página diga todas las que lee el código. Lo escribió Devin el 27 de diciembre de 2026.

## Cuánto se arriesga

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_TAMANO | Multiplica las posiciones de los modelos, de 1 a 5 veces el capital | 1.0 | Número de 1 a 5 | No numérico o fuera de rango: no arranca |
| TG_CARTERA_TOPE | Tope de veces el capital entre los dos motores; con él Binance cuenta las órdenes de los dos juntas | Sin tope: cada motor cuenta las suyas | Número de 1 a 20 | Fuera de rango: no arranca |
| TG_CARTERA_PAREJAS | Veces el capital en parejas (misma moneda vendida en un contrato y comprada en el otro) | 0: ninguna | 0.1 a 5, o 0 | Fuera de rango o con reparto de cuenta: no arranca |
| TG_CARTERA_BOLSA_TAMANO | Tamaño propio de los contratos de bolsa | El de TG_CARTERA_TAMANO | 1 a 8; hasta 14 sólo con TG_CARTERA_BOLSA_EN_UNO | Fuera de rango: no arranca |
| TG_CARTERA_BOLSA_EN_UNO | Cada contrato de bolsa lleva lo suyo según su peor salto | Apagado: todos llevan lo mismo | 0.05 a 1.2 | Fuera de rango: no arranca |
| TG_CARTERA_BOLSA_PIERDE | Parte de la cuenta que se puede llevar ese salto | 0.09 | 0.05 a 0.2, sólo con EN_UNO | Sin EN_UNO o fuera de rango: no arranca |
| TG_CARTERA_BOLSA_SEMANA_DOLARES | Lo más que se pone en un contrato con la bolsa abierta, en dólares | Sin tope en dólares | 10 o más, sólo con EN_UNO | Menor de 10 o sin EN_UNO: no arranca |
| TG_MONEDAS_BOT | Contratos USDT que son del bot; la cartera no los toca | Sin reparto: cuenta entera | Lista USDT por comas, con TG_PARTE_CAPITAL | Sola o mal formada: no arranca |
| TG_PARTE_CAPITAL | Fracción del patrimonio que es del bot | Cuenta entera para la cartera | Número entre 0 y 1, admite coma | Sola, 0, 1 o no finita: no arranca |

## Qué se opera

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_SEIS | Interruptor general: sin el valor 1 no arranca | Apagada | Sólo `1` | Otro valor: no arranca (avisa) |
| TG_CARTERA_BOLSA | Enciende los contratos de bolsa: siempre con la bolsa cerrada, y de lunes a viernes si hay TG_CARTERA_BOLSA_SEMANA | Apagada | `1` enciende | Otra cosa: no arranca |
| TG_CARTERA_BOLSA_APRENDIDO | Archivo con lo aprendido de los cierres pasados | Fórmula | Ruta + TG_CARTERA_BOLSA_APRENDIDO_SHA256 | Huella mala o archivo dañado: no arranca |
| TG_CARTERA_BOLSA_APRENDIDO_SHA256 | Huella exigida de ese archivo | Ninguna | SHA-256 de 64 hex | Distinta o sin archivo: no arranca |
| TG_CARTERA_BOLSA_SEMANA | Archivo con lo aprendido de los días de entre semana | Sin bolsa abierta no opera bolsa | Ruta + TG_CARTERA_BOLSA_SEMANA_SHA256 | Igual que APRENDIDO |
| TG_CARTERA_BOLSA_SEMANA_SHA256 | Huella exigida de ese archivo | Ninguna | SHA-256 de 64 hex | Igual que APRENDIDO_SHA256 |
| TG_CARTERA_BOLSA_RESULTADOS | JSON con las horas de resultados de cada empresa, y con las de apertura de las bolsas de Asia, en las que sólo se deja de comprar | Opera como cualquier día | Ruta + TG_CARTERA_BOLSA_RESULTADOS_SHA256 | JSON dañado: no arranca |
| TG_CARTERA_BOLSA_RESULTADOS_SHA256 | Huella exigida del calendario | Ninguna | SHA-256 de 64 hex | Igual que APRENDIDO_SHA256 |
| TG_CARTERA_BOLSA_APERTURAS | JSON con lo que se espera de cada acción de Asia al abrir su bolsa, según lo que ha pasado en el mundo desde que cerró | Manda su nota de siempre | Ruta + TG_CARTERA_BOLSA_APERTURAS_SHA256 | JSON dañado: no arranca |
| TG_CARTERA_BOLSA_APERTURAS_SHA256 | Huella exigida de ese archivo | Ninguna | SHA-256 de 64 hex | Igual que APRENDIDO_SHA256 |
| TG_CARTERA_BOLSA_FAMILIAS | Tope común al abrir o completar, en ambos repartos por riesgo. JSON `{"familias":[{"nombre":"X","motivo":"misma acción","miembros":[["AUSDT",1],["BUSDT",-1]]}]}`. −1 indica inverso | Sólo topes individuales | Ruta + TG_CARTERA_BOLSA_FAMILIAS_SHA256 | Sin EN_UNO, grupo de menos de dos, contrato repetido, signo o archivo inválido impiden arrancar |
| TG_CARTERA_BOLSA_FAMILIAS_SHA256 | Huella del archivo de familias | Ninguna | SHA-256 en 64 hexadecimales minúsculos | Distinta o sin archivo impide arrancar |
| TG_CARTERA_BOLSA_QUITA | Contratos de bolsa que esta vez no se operan | Ninguno | SIMBOLOUSDT por comas | Mal escrito: no arranca (sólo con bolsa) |
| TG_CARTERA_BOLSA_SEMANA_QUITA | Contratos en los que no se abre con la bolsa abierta, porque ahí no pagan. Lo que ya se lleva se sigue llevando, y al abrir su bolsa manda el calendario de aperturas. Con la bolsa cerrada se operan igual | Se abre en todos | Lista USDT por comas | Mal formada: no arranca |

## Cada cuánto se decide

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_BOLSA_CADA | Segundos entre decisiones con la bolsa cerrada | 60 s | 5, 10, 15, 20, 30 o 60 (1 aborta) | Fuera de lista: no arranca |
| TG_CARTERA_BOLSA_SEMANA_CADA | Segundos entre decisiones con la bolsa abierta | 60 s | 1, 5, 10, 15, 20, 30 o 60 | Fuera de lista: no arranca |
| TG_CARTERA_BOLSA_CADA_PRECIO | Despierta el reparto entre decisiones | Apagado | `1` | Sin EN_UNO, bolsa o semana: no hace nada y no avisa |

## Protecciones y cierres

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_BOLSA_PARADA | Parada en Binance por cada posición de bolsa y temporizador si el programa calla | Off | `1` | Otro valor: no arranca |
| TG_CARTERA_BOLSA_VUELVE | Minutos de espera tras el freno del día antes de volver a entrar, una vez al día | Sin espera extra | Entero de 15 a 240, sólo con bolsa | Fuera de rango o no numérico: no arranca. El 27 de diciembre no pasó su examen: no se usa |
| TG_CARTERA_MUEVE | Cambia la misma orden GTX con PUT en vez de quitar y poner | Off | `1` | Otro valor: no arranca |
| TG_CARTERA_HASTA | Hora UTC en milisegundos en la que cierra todo y termina | Sin cierre solo | u64 en ms | No numérico: no arranca; hora pasada: vacía al arrancar |
| TG_CARTERA_RELEVO | Con HASTA mayor que 1 omite RECOGE y entrega tras comprobar órdenes, paradas y temporizadores. Tras 120 s de lecturas seguidas cierra solo lo descubierto de bolsa. El entrante acepta reducciones, impide reabrir esos contratos de bolsa durante la sesión y cierra lo excluido por TG_CARTERA_BOLSA_QUITA. Una posición nueva, mayor o invertida, ALTO o HASTA=1 fuerzan el cierre de todo | Cierre habitual al vencer | `0`, `1` o vacío | Otro valor impide arrancar |
| TG_CARTERA_RECOGE | Minutos antes de HASTA en que ya no entra nada | 0: a la hora se cruza todo | 0 a 60 | Más de 60: no arranca |
| TG_CARTERA_BOLSA_CONTRATOS | En cuántos contratos de bolsa hay órdenes a la vez | Según el ritmo: 35 cerrada, 20/25/28/33 abierta | 10 a 40 | Fuera de rango: no arranca |
| TG_CARTERA_BOLSA_DELANTE | Con la bolsa abierta, orden un escalón por delante del mejor precio | Off | `1` | Sin bolsa abierta no hace nada |

## Archivos y salidas

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_CAMBIA | Lee cada 5 s un JSON con `numero`, `desde` UTC (Z o ms) y `entorno` parcial. Sólo HASTA, QUITA, SEMANA_QUITA, EN_UNO, PIERDE, SEMANA_DOLARES y los cinco pares de archivo y SHA256. Vacío quita la opción. HASTA sólo futura y fuera de la última hora anterior | No sondea | Ruta, puede no existir | CAMBIO NO conserva la versión vigente. Si al volver de una caída no puede leer lo que ya había tomado, no arranca y el lanzador lo cierra todo |
| TG_CARTERA_VELAS | Archivo donde quedan las velas bajadas para la corrida siguiente | Baja todo cada vez | Ruta escribible, distinta de estado y alto | Ruta con otra cosa: no la pisa; avisa y baja todo |
| TG_CARTERA_VIGIA | La pone el lanzador para sí mismo; el programa no la mira | Nada | | |
| TG_DIRECCION_SEIS | Archivo donde se publica la línea JSON del objetivo | No publica | Ruta escribible | Si tiene otra cosa avisa y no pisa |

## Del simulador (no gobiernan la corrida real)

Las TG_SIMULA_* y TG_ABIERTA_SABE/TG_ABIERTA_VOLCADO sólo las lee `src/cartera_viva/simula.rs` y una prueba. Si aparecen en el entorno de la corrida real no cambian nada.
