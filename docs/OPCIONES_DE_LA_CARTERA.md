# Opciones de la cartera (cartera_seis)

Para quien configura una corrida. Cada fila sale del código, no del nombre. "Si no se pone" es lo que hace el programa sin esa opción.

Un nombre que empiece por TG_CARTERA_ y no esté aquí, o un interruptor que no diga 1, 0 o nada, y el programa no arranca (src/cartera_viva/opciones.rs). scripts/tests/test_opciones.py mira que esta página diga todas las que lee el código. Lo escribió Devin el 27 de diciembre de 2026.

## Cuánto se arriesga

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_TAMANO | Multiplica las posiciones de los modelos, de 1 a 5 veces el capital | 1.0 | Número de 1 a 5 | No numérico o fuera de rango: no arranca |
| TG_CARTERA_TOPE | Tope de veces el capital entre los dos motores; con él Binance cuenta las órdenes de los dos juntas. Manda también sobre las reglas con `garantia`: reparten sabiendo que no pueden pasar de ahí | Sin tope: cada motor cuenta las suyas | Número de 1 a 20 | Fuera de rango: no arranca |
| TG_CARTERA_EMPRESAS | Sólo permite abrir los contratos de empresas enumerados que el catálogo clasifica como EQUITY de Bolsa en USDT. Las salidas siguen libres | Ausente, sin restricción adicional | Símbolos USDT separados por comas. Requiere Bolsa dedicada, sin parejas y TOPE de 1 a 14 | Lista vacía, mal escrita o configuración incompatible impide arrancar |
| TG_CARTERA_CALENDARIO | Con EMPRESAS, la plaza, el huso y los días de cada empresa, y si se retira, se divide o se suspende | No se entra en ninguna; salir se puede siempre | JSON con cada contrato: `plaza`, `huso`, `hasta` (ms), `dias` y `unidad`, que es `[baseAsset, contractSize, quantityPrecision, stepSize]` tal como lo dice Binance; si hace falta, `baja_ms`, `division_ms` o `suspension_ms` | Con menos de diez días por delante, con otra unidad o con un dato contradictorio, en esa empresa no se entra |
| TG_CARTERA_CALENDARIO_SHA256 | La huella del archivo anterior | Como si no hubiera calendario | SHA-256 en hexadecimal | Si no coincide, como si no hubiera calendario |
| TG_CARTERA_CESTA | Sólo para la hoja de la cuenta: la cartera que se va a llevar, para ver si aguanta el salto | Con EMPRESAS, no hay LISTA; sin ella, se prueban los casos de la hoja | JSON: `[["AAAUSDT",20,1],["BBBUSDT",-15,0.8]]`, con lo que se lleva en dólares y su sensibilidad | No hay LISTA |
| TG_CARTERA_SALTO | Sólo para la hoja de la cuenta: el salto en contra que tiene que aguantar el lado más cargado | 0,075 | Entre 0 y 1, en tanto por uno | No hay LISTA |
| TG_CARTERA_PAREJAS | Veces el capital en parejas (misma moneda vendida en un contrato y comprada en el otro) | 0: ninguna | 0.1 a 5, o 0 | Fuera de rango o con reparto de cuenta: no arranca |
| TG_CARTERA_BOLSA_TAMANO | Tamaño propio de los contratos de bolsa | El de TG_CARTERA_TAMANO | 1 a 8; hasta 14 sólo con TG_CARTERA_BOLSA_EN_UNO | Fuera de rango: no arranca |
| TG_CARTERA_BOLSA_EN_UNO | Cada contrato de bolsa lleva lo suyo según su peor salto | Apagado: todos llevan lo mismo | 0.05 a 1.2 | Fuera de rango: no arranca |
| TG_CARTERA_BOLSA_PIERDE | Parte de la cuenta que se puede llevar ese salto | 0.09 | 0.01 a 0.2, sólo con EN_UNO | Sin EN_UNO o fuera de rango: no arranca |
| TG_CARTERA_BOLSA_SUELTA | Con la bolsa cerrada, parte de la cuenta que se puede llevar en una hora que todo se mueva a la vez. Cuanto más se mueve el conjunto, menos se deja inclinar la cartera, y lo que sobra a un lado sale cruzando | Off: sólo el tope de siempre a la inclinación, y se sale esperando | 0.02 a 0.2, sólo con EN_UNO | Sin EN_UNO o fuera de rango: no arranca |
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
| TG_CARTERA_BOLSA_SEMANA_REGLA | JSON con la regla que manda con la bolsa abierta según el dinero que haya: `{"quita":["AUSDT"],"reglas":[{"dolares":400,"parte":[0.05,60,1500],"aguanta":120,"gana":40},{"desde":700,"nota":14}]}`. Si lleva `cierres`, también con la bolsa cerrada. Cómo se escribe, en los apartados de abajo | La de siempre, con SEMANA_DOLARES y SEMANA_QUITA si se dan | Ruta + TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256 | Una cifra que no vale, una regla que falta, SEMANA_DOLARES o SEMANA_QUITA a la vez, o sin EN_UNO: no arranca |
| TG_CARTERA_BOLSA_SEMANA_REGLA_SHA256 | Huella del archivo de la regla | Ninguna | SHA-256 en 64 hexadecimales minúsculos | Distinta o sin archivo impide arrancar |

## Cada cuánto se decide

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_BOLSA_CADA | Segundos entre decisiones con la bolsa cerrada | 60 s | 5, 10, 15, 20, 30 o 60 (1 aborta) | Fuera de lista: no arranca |
| TG_CARTERA_BOLSA_SEMANA_CADA | Segundos entre decisiones con la bolsa abierta | 60 s | 1, 5, 10, 15, 20, 30 o 60 | Fuera de lista: no arranca |
| TG_CARTERA_BOLSA_CADA_PRECIO | Despierta el reparto entre decisiones | Apagado | `1` | Sin EN_UNO, bolsa o semana: no hace nada y no avisa |

## Protecciones y cierres

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_BOLSA_PARADA | Parada en Binance por cada posición de bolsa, y temporizador mientras no la hay: al vencer, Binance quita también las paradas | Off | `1` | Otro valor: no arranca |
| TG_CARTERA_A_OSCURAS | Lo que puede quedar sin parada si se apaga todo, en veces la cuenta: lo que espera en el libro más lo ya lleno cuya parada no ha confirmado Binance. Con menos de veinte contratos, el temporizador baja a 60 segundos. Con la parada confirmada no hay temporizador | Sin tope aparte, y 120 segundos | Un número mayor que cero, con TOPE. En 66 días de simulación, 2 no cuesta nada | No numérico, cero o sin TOPE: no arranca |
| TG_CARTERA_FRENO | Lo que puede perder la cuenta en el día antes de cerrarlo todo, en partes de como empezó | 0,05 por cada vez el tamaño, y 0,10 como mucho | De 0.05 a 0.5 | Fuera de rango o no numérico: no arranca |
| TG_CARTERA_SUELO | Los dólares de la cuenta por debajo de los que se cierra todo y no se vuelve a abrir: ni otro día, ni arrancando otra vez con el mismo diario. Hacen falta dos lecturas seguidas, la segunda preguntando a Binance, y vale para los dos motores. Pide TOPE. Un relevo a una versión anterior a ésta no lo recuerda: no se hace | Sin suelo | Dólares, 1 como poco | Menos de 1 o no numérico: no arranca |
| TG_CARTERA_ENSAYO | Un archivo donde se apunta lo que sobra de 50 dólares al estrenar la cuenta. Desde entonces todo se hace como si sólo hubiera lo demás: tamaño, hoja, freno, suelo y lo que puede quedar a oscuras. Para ensayar en Testnet la cuenta de 50. El mismo para la hoja | Cuenta entera | Ruta, con carpeta y diario nuevos | Con un diario de antes, de otra cuenta, con reparto o con menos de 50 dólares: no arranca. Una vez empezado, manda lo que dice el diario |
| TG_CARTERA_BOLSA_VUELVE | Minutos de espera tras el freno del día antes de volver a entrar, una vez al día | Sin espera extra | Entero de 15 a 240, sólo con bolsa | Fuera de rango o no numérico: no arranca. El 27 de diciembre no pasó su examen: no se usa |
| TG_CARTERA_MUEVE | Cambia la misma orden GTX con PUT en vez de quitar y poner | Off | `1` | Otro valor: no arranca |
| TG_CARTERA_HASTA | Hora UTC en milisegundos en la que cierra todo y termina | Sin cierre solo | u64 en ms | No numérico: no arranca; hora pasada: vacía al arrancar |
| TG_CARTERA_RELEVO | Con HASTA mayor que 1 omite RECOGE y entrega tras comprobar órdenes, paradas y temporizadores. Tras 120 s de lecturas seguidas cierra solo lo descubierto de bolsa. El entrante acepta reducciones, impide reabrir esos contratos de bolsa durante la sesión y cierra lo excluido por TG_CARTERA_BOLSA_QUITA. Una posición nueva, mayor o invertida, ALTO o HASTA=1 fuerzan el cierre de todo | Cierre habitual al vencer | `0`, `1` o vacío | Otro valor impide arrancar |
| TG_CARTERA_RECOGE | Minutos antes de HASTA en que ya no entra nada | 0: a la hora se cruza todo | 0 a 60 | Más de 60: no arranca |
| TG_CARTERA_BOLSA_CONTRATOS | En cuántos contratos de bolsa hay órdenes a la vez | Según el ritmo: 35 cerrada, 20/25/28/33 abierta | 10 a 40 | Fuera de rango: no arranca |
| TG_CARTERA_BOLSA_JUNTOS | En cuántos contratos de bolsa hay posición a la vez, contando los que están entrando. Binance se guarda dejar en sólo cerrar a la cuenta con posición u orden en 50 o más. No cuenta las monedas | Sin límite | 10 a 49 | Fuera de rango: no arranca |
| TG_CARTERA_BOLSA_DELANTE | Con la bolsa abierta, orden un escalón por delante del mejor precio | Off | `1` | Sin bolsa abierta no hace nada |

## Archivos y salidas

| Opción | Para qué sirve | Si no se pone | Valores que admite | Si se pone mal |
|---|---|---|---|---|
| TG_CARTERA_CAMBIA | Lee cada 5 s un JSON con `numero`, `desde` UTC (Z o ms) y `entorno` parcial. Sólo HASTA, QUITA, SEMANA_QUITA, EN_UNO, PIERDE, SEMANA_DOLARES y los seis pares de archivo y SHA256. Vacío quita la opción. HASTA sólo futura y fuera de la última hora anterior | No sondea | Ruta, puede no existir | CAMBIO NO conserva la versión vigente. Si al volver de una caída no puede leer lo que ya había tomado, no arranca y el lanzador lo cierra todo |
| TG_CARTERA_VELAS | Archivo donde quedan las velas bajadas para la corrida siguiente | Baja todo cada vez | Ruta escribible, distinta de estado y alto | Ruta con otra cosa: no la pisa; avisa y baja todo |
| TG_CARTERA_VIGIA | La pone el lanzador para sí mismo; el programa no la mira | Nada | | |
| TG_DIRECCION_SEIS | Archivo donde se publica la línea JSON del objetivo | No publica | Ruta escribible | Si tiene otra cosa avisa y no pisa |

## La regla de entre semana (SEMANA_REGLA)

El archivo lleva `quita`, los contratos en los que no se abre con la bolsa abierta, y `reglas`, de menos a más dinero. Manda la última
cuyo `desde` no pasa de lo que hay en la cuenta, y para cambiar de una a otra hay que apartarse un 10 % de ese dinero. Lo que una
regla no dice va como siempre.

También puede llevar `pone`, las dos partes de la cuenta con las que se trabaja: con la bolsa abierta y con ella cerrada. Con
`"pone":[0.5,1]` entre semana se hace todo como si sólo hubiera la mitad del dinero, también elegir qué regla manda. Con 0 no se
abre nada, y lo que haya se va soltando como siempre. Cada una, 0 o de 0,005 a 1; si no se dice, `[1,1]`. Con 6.500 dólares en
Testnet, `[0.0077,1]` ensaya entre semana una cuenta de 50. El freno del día mira siempre la cuenta entera. Y `caduca`, la hora
en milisegundos desde la que se pone la mitad de lo que diga `pone`: para que quien escriba el archivo cada noche tenga que
seguir haciéndolo.

`"monedas":2000`, al lado de `reglas`: los modelos de monedas no abren mientras la cuenta tenga menos de esos dólares. Con poco
dinero, el mínimo de cada contrato no deja repartir entre cien y lo que sale ya no es lo que se ha medido: con 50 dólares quedan
cuatro monedas, que se parecen 0,10 a la cartera entera; con 1.000, 55 y 0,88; con 2.000, 80 y 0,97. Lo que lleven lo siguen
soltando. Si no se dice, abren siempre. Cambia con el programa en marcha, como el resto del archivo.

| Campo | Qué es | Si no se dice | Valores que admite |
|---|---|---|---|
| desde | Dólares en la cuenta desde los que manda | 0 | La primera, 0. Las demás, cada vez más |
| trabaja | El dinero que trabaja como mucho, en dólares: con más, lo que se pone en total, lo que cabe en cada contrato y cada orden salen como si sólo hubiera ése. El resto espera, y sigue siendo garantía: el margen y lo que ocupe otro motor se miran en la cuenta entera. No cuenta la noche en que la bolsa vuelve de un fin de semana o una fiesta, de ocho de la tarde a siete de la mañana de Nueva York: ahí trabaja todo. El escalón se elige con el dinero entero, y el freno del día mira la cuenta entera | Trabaja todo | De lo que diga `desde`, y 50 como poco, a mil millones |
| veces | Lo que se pone entre todos, en veces la cuenta. Nunca más que lo que digan las opciones | Lo de las opciones | De 1 a 20 |
| en_uno | Lo más que se pone en un contrato, en partes de la cuenta. Lo que ya se lleva no se recorta al pasar a una regla con menos, y lo mismo con `pierde` y `dolares` | TG_CARTERA_BOLSA_EN_UNO | De 0,05 a 2 |
| pierde | La parte de la cuenta que se puede llevar su peor salto | TG_CARTERA_BOLSA_PIERDE | De 0,01 a 0,5 |
| dolares | Lo más que se pone en un contrato, en dólares | Sin tope | 10 o más |
| suyo | De lo que se negocia de un contrato al día, la parte que se lleva como mucho | 0,002 | De 0,0005 a 0,05 |
| parte | Lo más que se añade a un contrato en cada decisión: parte de la cuenta, dólares como poco y dólares como mucho | De una vez | [de 0 a 1, 10 o más, lo segundo o más] |
| suelta | Cuántas de esas partes se sueltan en cada decisión de lo que ya no se quiere. Cada trozo es de diez dólares o de dos lotes como poco | Entero | 0, o de 0,2 a 20 con `parte` |
| nota | Puntos básicos que hacen falta para entrar o completar | 6 | De 6 a 100 |
| senal | Minutos que tiene que llevar dando señal del mismo lado, con huecos de diez como mucho | 0 | De 0 a 240 |
| antes | Minutos antes de que abra Nueva York en que ya no se entra. Con 0 se entra hasta que suena la campana | 30 | De 0 a 570 |
| tras | Minutos desde que abre Nueva York en que tampoco se entra. Al abrir la nota no acierta, y dos horas después sí | Con `aversion`, 120. Sin ella, hasta que cierra | De 0 a 390, con `aversion` |
| aguanta | Minutos que se aguanta lo que se lleva. Después sale cuando la nota deja de ir a favor | 60 | De 15 a 600 |
| contra | Puntos básicos en contra con los que no se aguanta más | 6 | De 6 a 100 |
| completa | Lo que tiene que faltarle a uno para completarlo, en partes de su tope | 0,25 | De 0,02 a 0,9 |
| gana | Lo que se lleva espera a venderse a estos puntos básicos más `por_nota` veces la nota, o sólo a éstos si no hay nota o hay una noticia. Con 0 no se pone a la venta, y no cuenta entre los contratos con orden | 10 | 0, o de 5 a 1.000 |
| por_nota | Cuántas veces la nota se le suma a `gana` | 2 | De 0 a 10 |
| inclina | Lo más que se inclina hacia un lado lo que se lleva, en partes de lo que se pone entre todos. Se mira con todo lo que le falta a cada contrato, no con la parte de esa decisión | 0,30 | De 0,05 a 0,5 |
| lado | Lo más que se lleva hacia un mismo lado, en veces la cuenta y contando lo que se mueve cada contrato cuando se mueven todos. Es lo que salva la cuenta si todo salta a la vez | Sin tope | De 1 a 14 |
| cruza | La entrada que, descontado lo que cuesta de más no esperar, promete estos puntos básicos o más, no espera en el libro: en cada decisión coge lo que haya al otro lado, hasta el último precio al que aún compensa y hasta estos dólares (el doble en los que negocian diez millones al día o más, y nunca más de lo que ese contrato negocia en un minuto). Lo demás espera como siempre. Paga la comisión de cruzar | Todo espera | [de 4 a 200, de 10 a 1.000] |
| con_ella | Con Nueva York abierta no entra nada. Con esto, de once de la mañana a tres de la tarde de allí entra la que promete más de estos puntos básicos | No entra nada hasta que cierra | 5 a 200 |
| aversion | Cuánto llevar de cada contrato sale de mirarlos todos a la vez, y la palanca, de sumarlos: es lo que pesa el riesgo contra la ganancia. De lo demás sólo cuentan `veces`, `en_uno`, `pierde`, `dolares`, `suyo`, `antes`, `tras`, `inclina` y `lado`; no hay minutos que aguantar ni venta con ganancia puesta, y entran también los más negociados. | Cada contrato por su lado | De 5 a 1.000, sin `parte` ni `cruza` |
| garantia | El total no se queda en TAMANO ni en `veces`: lo ponen el riesgo y la garantía que pide Binance, que ocupa esta parte de la cuenta, y una décima más como mucho, sin pasar de 0,95. El programa pone en cada contrato la palanca más alta que deja Binance para lo que se puede llevar de él. `veces` dice qué parte de esa cartera se lleva: con 14 va entera | El total no pasa de `veces`, y cada contrato sigue con la palanca que tenga | De 0,5 a 0,9, con `aversion` |
| coste | Cuánto se cree de lo aprendido sobre lo que cuesta de verdad comprar o vender cada contrato en ese momento. Una orden que espera se llena cuando el precio viene hacia ella, y entonces cumple mucho menos de lo que prometía la nota. Hace falta un archivo SEMANA aprendido con `--sitio`. Lo que mejor ha ido, 0,75 | 0: algo fijo y algo de lo que se mueve cada uno, igual para comprar que para vender | De 0 a 1, con `aversion` |
| sigue | Cuánto se cree de que lo de cada contrato siga en la hora que viene: lo que ha hecho su acción en las dos últimas horas y lo que han hecho los contratos parecidos en la última, aparte de lo que han hecho todos | 0: nada | De 0 a 1, con `aversion` |

## La regla con la bolsa cerrada (`cierres`, en el mismo archivo)

Los fines de semana y los festivos manda otra lista, `cierres`, escrita igual: de menos a más dinero, la primera desde 0, y con el
mismo 10 % para cambiar de una a otra. Lo que una regla no dice va como digan las opciones, y sin `cierres` va todo como digan ellas.
Los contratos de Asia que abren el domingo siguen con su regla; de aquí sólo toman `veces`.

| Campo | Qué es | Si no se dice | Valores que admite |
|---|---|---|---|
| desde | Dólares en la cuenta desde los que manda | 0 | La primera, 0. Las demás, cada vez más |
| veces | Lo que se pone entre todos, en veces la cuenta. Nunca más que lo que digan las opciones | Lo de las opciones | De 1 a 20 |
| margen | Cuánto más apartado que uno de dentro tiene que estar uno de fuera para quitarle el sitio, en desviaciones | 0,15 con menos de 1.000 dólares y 0,20 desde ahí | De 0,05 a 1 |
| en_uno | Lo más que se pone en un contrato, en partes de la cuenta | TG_CARTERA_BOLSA_EN_UNO | De 0,05 a 1,2 |
| pierde | La parte de la cuenta que se puede llevar su peor salto | TG_CARTERA_BOLSA_PIERDE | De 0,01 a 0,2 |
| suyo | De lo que se negocia de un contrato al día, la parte que se lleva como mucho | 0,002 | De 0,0005 a 0,05 |
| inclina | Lo más que se inclina hacia un lado lo que se lleva, en partes de lo que se pone entre todos | 0,30 | De 0,05 a 0,6 |
| entra | Lo más que se añade a un contrato en cada decisión: parte de la cuenta, dólares como poco y dólares como mucho | De una vez | [de 0 a 1, 10 o más, lo segundo o más] |
| sale | Lo más que se suelta de un contrato en cada decisión de lo que ya no se quiere, escrito igual | Entero | [de 0 a 1, 10 o más, lo segundo o más] |
| aversion | Cuánto llevar de cada contrato sale de mirarlos todos a la vez, y la palanca, de sumarlos. Es lo que pesa el riesgo contra la ganancia: cuanto más alta, menos se mueve la cuenta. `veces` pasa a ser lo más que se pone, y `margen` no cuenta. Hacen falta SUELTA y APRENDIDO | Se llena el total con lo que más convence | De 5 a 1.000 |
| garantia | El total no se queda en `veces`: lo ponen el riesgo y la garantía que pide Binance, que ocupa esta parte de la cuenta, y una décima más como mucho, sin pasar de 0,95. El programa pone en cada contrato la palanca más alta que deja Binance para lo que se puede llevar de él. `veces` dice qué parte de esa cartera se lleva: con 14 va entera | El total no pasa de `veces`, y cada contrato sigue con la palanca que tenga en la cuenta | De 0,5 a 0,9, con `aversion` |

Al empezar y cada vez que cambia, el programa dice con qué regla va: `BOLSA CERRADA 1798326000000 CON 6550 DOLARES {…}`. `repasa_cierre` la lee de ahí
para volver a operar el cierre igual, y también la acepta suelta en un archivo (`--simula … REGLA.json`).

## Del simulador (no gobiernan la corrida real)

Las TG_SIMULA_* y TG_ABIERTA_SABE/TG_ABIERTA_VOLCADO sólo las lee `src/cartera_viva/simula.rs` y una prueba. Si aparecen en el entorno de la corrida real no cambian nada.
