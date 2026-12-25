# ¿Se puede cobrar la diferencia de financiación entre el contrato en USDT y el de USDC de la misma moneda?

Apoyo de Claude en la nube, 24 de diciembre de 2026, 22:16 Bogotá. Escrito antes de bajar una sola tasa.

**Por qué.** Al proyecto le falta una ventaja que quepa en 50 dólares y no dependa de acertar el precio. Cada moneda grande tiene dos contratos perpetuos en Binance, uno en USDT y otro en USDC, y cada uno paga su propia financiación. Si una es más alta que la otra durante días, se compra el barato y se vende el caro: el precio se anula y queda la diferencia. Es distinto de la cartera de la prima, ya descartada, que sí corría con el precio.

**Datos.** Públicos, de data.binance.vision: tasas de financiación y velas de una hora de los dos contratos de las 42 monedas que han tenido contrato en USDC, también las retiradas (MATIC, IP, PNUT).

**Cómo opera.** Se decide cada 8 horas, a las 0, 8 y 16 UTC, con lo ya cobrado.

1. Diferencia = financiación cobrada en USDT menos en USDC en cada tramo de 8 horas. Señal = su media en los últimos k tramos.
2. Si pasa del listón u, se abre la pareja a favor (se vende el contrato que más paga y se compra el otro, mismo tamaño). Se cierra cuando la señal baja de u/4 o cambia de signo.
3. Precios: el cierre de la hora siguiente a la decisión. Sólo cuentan las financiaciones posteriores.
4. Hasta 10 parejas a la vez, cada una con la décima parte del dinero. Si sobran candidatas, las de mayor señal. Las que están dentro no se cambian por otras.
5. Coste: 6,3 pb al abrir la pareja y 6,3 al cerrarla (2,4 en USDC y 3,9 en USDT, con órdenes que esperan: la media de los 40 contratos en diciembre con su sesgo, RESULTADO_USDC.md). Se da también cruzando: 13 y 13.

**Variantes, todas: 9.** k de 3, 9 y 21 tramos; u de 0,5, 1 y 2 pb por tramo.

**Tramos.** Diseño: del 1 de febrero de 2024 al 31 de diciembre de 2025. Reserva: del 1 de enero al 30 de noviembre de 2026, cerrada hasta elegir una variante.

**Medida.** Resultado diario sobre el dinero de un lado (la suma de las patas compradas a plena ocupación). La t, por días.

**Regla.**

- Se elige la variante con la t más alta en el diseño, si pasa de 3 y gana en tres de los cuatro semestres.
- Con ésa, y una sola vez, se abre la reserva. **Pasa** si el neto es mayor que 0 con t mayor que 2.
- Si pasa pero gana menos del 3 % al año sobre el dinero de un lado, se dice que existe y que no merece programarse.
- Si no pasa, se cierra y no se busca otra variante en esa reserva.

**Lo que no cubre.** Que USDC pierda su paridad, que Binance retire un contrato, que una pata se cumpla y la otra no, y que cambie la comisión. La comisión de hoy no es la de 2024: se usa la de hoy en todo el recorrido porque lo que se decide es si operar ahora.

---

# Resultado

Huella de las reglas de arriba, antes de bajar datos: sha256 `79d1c28c0e61ffe6…5cff91`.

## Diseño (febrero de 2024 a diciembre de 2025), escrito a las 22:19 sin haber leído 2026

39 monedas, 700 días. Todo en % al año sobre el dinero de un lado con las 10 plazas; neto con órdenes que esperan.

| Señal: media de | Listón por tramo | Parejas abiertas de media | Financiación | Precio | Coste | **Neto** | t | Cruzando siempre | Por dinero usado |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 día (k=3) | 0,5 pb | 8,4 | +6,67 | +0,86 | −15,91 | −8,37 | −14,5 | −25,3 | −9,9 |
| 1 día | 1 pb | 5,9 | +5,82 | +0,55 | −11,50 | −5,13 | −10,9 | −17,4 | −8,7 |
| 1 día | 2 pb | 2,0 | +3,15 | −0,02 | −4,10 | −0,97 | −3,0 | −5,3 | −4,9 |
| 3 días (k=9) | 0,5 pb | 8,5 | +5,60 | +0,45 | −6,14 | −0,08 | −0,2 | −6,6 | −0,1 |
| 3 días | 1 pb | 4,8 | +4,28 | +0,35 | −3,70 | +0,94 | 2,7 | −3,0 | +1,9 |
| 3 días | 2 pb | 1,2 | +1,96 | +0,04 | −0,91 | +1,09 | 5,0 | +0,1 | +8,7 |
| 7 días (k=21) | 0,5 pb | 8,2 | +4,69 | +0,19 | −2,75 | +2,13 | 5,0 | −0,8 | +2,6 |
| 7 días | 1 pb | 3,6 | +3,02 | −0,05 | −1,26 | +1,71 | 5,7 | +0,4 | +4,8 |
| **7 días** | **2 pb** | **0,9** | **+1,28** | **+0,02** | **−0,32** | **+0,98** | **6,1** | **+0,6** | **+10,9** |

**Se elige, por la regla, la media de 7 días con listón de 2 pb.** Gana en los cuatro semestres (+0,3, +0,0, +0,7 y +0,8). Dos arreglos del programa hechos antes de elegir y sin leer 2026: una multiplicación por dato ausente que daba «sin valor», y no contar como cobrado un pago que cae en la misma hora en que se abre.

La columna «por dinero usado» es informativa: reparte la ganancia sólo entre las plazas ocupadas. Se dará también en la reserva, sin elegir nada con ella.

## Reserva (enero a noviembre de 2026), abierta una sola vez a las 22:19

Huella de este archivo antes de abrirla: sha256 `c79bd9df2ccb5af7…a44d02`. Media de 7 días y listón de 2 pb, 42 monedas, 334 días.

| | % al año sobre el dinero de un lado | t |
| --- | ---: | ---: |
| Financiación | +0,66 | |
| Precio | +0,08 | |
| Coste | −0,34 | |
| **Neto, lo que se juzga** | **+0,39** | **2,1** |
| Con el coste medido de cada moneda | +0,29 | 1,5 |
| Cruzando siempre | +0,03 | 0,1 |

Gana en los dos semestres. Peor caída, 0,1 %. Peor separación de una pareja, 27 pb. Por dinero usado, +6,1 % al año.

## Veredicto: existe, pero no merece programarse

Pasa la regla por poco (t de 2,1) y se queda muy por debajo del 3 % al año que se pidió para dedicarle trabajo. Casi nunca hay nada que cobrar: de media, 0,6 parejas abiertas de 10 y 25 idas y vueltas en once meses. La diferencia de financiación cayó a la mitad respecto del diseño.

En dinero: con 50 USDT y parejas de 25 por lado serían menos de 1 USDT al año; con palanca 10, unos 9, a cambio de que una pata se cierre sin la otra en un desplome. **Se cierra y no se busca otra variante en estos once meses.**

Puede volver a mirarse si Binance abre bastantes más contratos en USDC o si la financiación vuelve a los niveles de 2024 y 2025. El programa ya está hecho: `programas/pareja.py`.
