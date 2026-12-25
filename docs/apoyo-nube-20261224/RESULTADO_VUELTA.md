# Con el coste de los contratos en USDC, ¿alguna señal de minutos gana dinero?

Apoyo de Claude en la nube, 24 de diciembre de 2026, 21:43 Bogotá. Escrito antes de bajar septiembre y octubre y antes de probar ninguna señal.

**Por qué.** El proyecto ya midió que las señales de minutos ganan de 3 a 4 pb brutos y que operar en USDT cuesta de 7 a 10 la ida y vuelta. En los contratos en USDC con más dinero, esperar cuesta menos de 1 pb por lado (RESULTADO_USDC.md, noviembre). Con 50 dólares no cabe la cartera de cien monedas, pero sí una posición en una moneda.

**No se inventa ninguna señal.** Se usan dos que el proyecto ya tiene medidas:

- **O**, el oscilador del bot: distancia a la media de 21 minutos (QuantumOscillatorEngine con sus valores de hoy).
- **R**, el rebote de 5 minutos: menos el movimiento de los últimos 300 segundos, entre su desviación esperada con la volatilidad de los últimos 10 minutos.

Las dos se calculan con el gemelo en USDT, que es donde se forma el precio.

**Cómo opera.** Una posición como mucho por moneda. Se mira cada segundo.

1. Entra cuando la señal pasa de un listón. La orden espera al mejor precio propio del contrato en USDC, se recoloca cada segundo y se retira si la señal cae por debajo de la mitad del listón o a los 5 minutos. Nunca cruza para entrar.
2. Sale de una de cuatro formas: a los 5, 15 o 60 minutos, o cuando la señal cambia de signo (con tope de 60 minutos). La salida también espera al mejor precio, hasta 10 minutos, y después cruza.
3. Una orden que espera sólo se llena si una operación real la atraviesa, igual que en PREREGISTRO_USDC.md. La orden puesta con lo visto en un segundo vale desde el siguiente.
4. Comisión: 0 esperando y 4 pb cruzando. Para comparar, lo mismo en el contrato USDT con 2 y 5.

**Variantes, todas: 16.** Dos señales, dos listones (O: 0,5 y 0,8; R: 1,5 y 2,5 desviaciones) y cuatro salidas.

**Monedas.** Las nueve con más dinero en USDC en noviembre: BTC, ETH, SOL, ZEC, XRP, BNB, DOGE, NEAR y 1000PEPE. No se quita ninguna después.

**Datos.** Diseño: septiembre y octubre de 2026. Reserva: del 1 de noviembre al 23 de diciembre, cerrada para esta pregunta hasta elegir una sola variante.

**Medida.** Cada día, la media de las nueve monedas de la suma de resultados netos en pb sobre el tamaño de la posición. La t se calcula por días.

**Regla.**

- Se elige la variante con la t más alta en el diseño, si pasa de 3 (son 16 intentos) y gana en al menos seis de las nueve monedas.
- Con ésa, y una sola vez, se abre la reserva. **Pasa** si el neto es mayor que 0 con t mayor que 2 y sigue siendo mayor que 0 restando a cada operación 0,5 pb por el sesgo del método.
- Si no pasa, se dice y no se busca otra variante en esa reserva.

**Lo que no prueba.** Que se pueda ejecutar igual en vivo: faltan la demora real desde Colombia, los límites de Binance y que nuestras órdenes no cambien el libro. Si pasa, lo siguiente es verla en papel con precios vivos.

## Añadido el 24 de diciembre a las 21:51 Bogotá, sin haber calculado ninguna señal

1. **La resta por el sesgo del método sube de 0,5 a 1 pb por operación.** El control con libros reales de 2024 dio que mi reconstrucción se queda corta 0,25 pb por lado cuando la orden espera al oscilador y 0,56 cuando sigue siempre al mejor precio. Aquí la entrada se parece a la primera y la salida a la segunda: 0,8, que redondeo a 1. Es más exigente, no menos.
2. **Control C.** Los mismos 22 días de contrato de 2024 con libro público se pasan por este programa con el libro reconstruido y con el real. Si la diferencia media por operación entre los dos pasa de 1 pb, se resta esa diferencia en lugar de 1. Esos días no son ni diseño ni reserva.
3. Se da también el resultado con un segundo más de demora en cada orden, como información.

---

# Resultado: NO PASA. Ninguna de las 16 variantes gana

Escrito el 24 de diciembre de 2026, 22:01 Bogotá. Diseño: septiembre y octubre, 61 días, 9 monedas.

**La regla pedía** una variante con t mayor que 3 y ganancia en seis de las nueve monedas. La mejor pierde 0,52 pb por operación. No se elige ninguna y **la reserva (1 de noviembre a 23 de diciembre) sigue cerrada** para esta pregunta.

| Señal y listón | Salida | Operaciones al día | La señal sola, a precio medio | Neto en USDC | t | Monedas que ganan | Neto en USDT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oscilador 0,5 | cambia de signo | 1681 | +0,11 | −1,69 | −11,36 | 0 de 9 | −5,86 |
| Oscilador 0,5 | 5 min | 2112 | +0,18 | −1,81 | −15,31 | 0 de 9 | −6,25 |
| Oscilador 0,5 | 15 min | 790 | +0,32 | −1,27 | −4,25 | 0 de 9 | −5,79 |
| Oscilador 0,5 | 60 min | 210 | +0,99 | −0,52 | −0,48 | 5 de 9 | −5,33 |
| Oscilador 0,8 | cambia de signo | 1042 | +0,14 | −1,78 | −8,04 | 0 de 9 | −5,91 |
| Oscilador 0,8 | 5 min | 1639 | +0,05 | −1,88 | −14,67 | 0 de 9 | −6,37 |
| Oscilador 0,8 | 15 min | 691 | +0,42 | −1,55 | −5,75 | 0 de 9 | −6,00 |
| Oscilador 0,8 | 60 min | 200 | +0,71 | −0,96 | −0,90 | 2 de 9 | −5,12 |
| Rebote 1,5 | cambia de signo | 1099 | −0,07 | −1,78 | −10,01 | 0 de 9 | −6,20 |
| Rebote 1,5 | 5 min | 1238 | −0,05 | −1,83 | −9,98 | 0 de 9 | −6,34 |
| Rebote 1,5 | 15 min | 631 | +0,54 | −1,30 | −3,48 | 0 de 9 | −5,77 |
| Rebote 1,5 | 60 min | 197 | +0,82 | −1,90 | −1,76 | 1 de 9 | −6,20 |
| Rebote 2,5 | cambia de signo | 321 | −0,11 | −1,74 | −4,69 | 0 de 9 | −6,16 |
| Rebote 2,5 | 5 min | 340 | −0,14 | −1,87 | −5,47 | 0 de 9 | −6,41 |
| Rebote 2,5 | 15 min | 268 | +0,00 | −1,79 | −2,99 | 0 de 9 | −6,36 |
| Rebote 2,5 | 60 min | 137 | +0,79 | −1,07 | −0,72 | 3 de 9 | −5,43 |

Todo en pb por operación, sin restar todavía el pb del sesgo: restándolo, todas quedan peor.

## Por qué pierden, si la comisión es 0

1. **La señal casi no acierta.** A precio medio y sin costes gana entre −0,14 y +0,99 pb, y ninguna cifra se distingue de cero (t menor que 1,6).
2. **Esperar también cuesta.** Quien espera en el libro se llena sobre todo cuando el precio va en su contra. Ida y vuelta, eso quita unos 2 pb aunque la comisión sea 0.

## Control C, con libro real

22 días de contrato de 2024 pasados con el libro reconstruido y con el de verdad: el reconstruido sale 0,81 pb mejor por operación de media. Está por debajo de 1, así que vale la resta de 1 pb ya escrita.

## Lo que sí sirve de aquí

**El listón que tiene que saltar cualquier señal de minutos.** Ida y vuelta con órdenes que esperan, de media en estas nueve monedas y ya con el sesgo sumado: **unos 3 pb en USDC**, contra unos 7 en USDT y 11 cruzando en USDT.

Es un mínimo. Una señal que sigue al libro (desequilibrio, flujo) se llena peor justo cuando acierta, porque el precio se va sin ella. Por eso no basta con restar 3 pb a lo que gane: hay que simular cada llenado, como hace `programas/vuelta.c`. La prueba de las siete voces midió antes de 3 a 4 pb brutos. Si esta noche aguanta con todas las horas, el paso siguiente es pasar esas notas por este simulador, no escribir el soporte de USDC en el bot.
