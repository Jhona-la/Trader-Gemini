# ¿Sale más barato operar en los contratos que se pagan en USDC?

Apoyo de Claude en la nube, 24 de diciembre de 2026, 21:26 Bogotá. Escrito antes de bajar una sola operación y antes de ver ningún resultado.

**Por qué.** Binance cobra 0 % por esperar y 0,04 % por cruzar en los contratos en USDC. En USDT son 0,02 % y 0,05 % (anuncio oficial del 9 de diciembre de 2025, actualizado el 29 de marzo de 2026, sin fecha de fin). Todas las cuentas del proyecto usan 2 y 5 puntos básicos (pb). La comisión baja seguro; lo que no se sabe es si el libro en USDC, con menos dinero, devuelve esa rebaja en hueco y en llenados malos.

**Datos.** Operaciones agregadas públicas (aggTrades) de data.binance.vision, con su suma de comprobación. Los contratos en USDC vivos en noviembre de 2026 y sus gemelos en USDT. Noviembre de 2026 es el mes de diseño. Del 1 al 23 de diciembre de 2026 es la comprobación: no se abre hasta tener escrito el resultado de noviembre.

**Qué se mide.** Coste por lado de cumplir una orden pequeña (de 5 a 50 dólares), frente al precio medio al decidir. Una decisión cada 5 minutos, comprando y vendiendo. Tres formas, las mismas del proyecto (PREREGISTRO_MINUTO.md y orden_cartera.rs):

1. Cruzar ya.
2. Pegada al mejor precio propio hasta 30 minutos; si no se llena, cruza.
3. Pegada sólo mientras el oscilador acompaña (listón de 0,1 que baja a 0); a los 30 minutos, cruza.

**Cómo se llena una orden que espera.** Sólo si después hay una operación real en ese contrato que la atraviesa: una venta agresiva por debajo de nuestro precio de compra, o una compra agresiva a nuestro precio o menos (al revés para vender). Tocar el precio no basta. Es lo mismo que esperar el último de la cola.

**Sin libro.** El archivo público no trae el mejor precio de compra y venta desde marzo de 2024, así que se reconstruye con las operaciones: la última venta agresiva marca la compra y la última compra agresiva marca la venta, con el hueco habitual de ese contrato. En USDC, entre operación y operación, el precio se mueve con su gemelo en USDT.

**Controles, y qué me haría descartar el método:**

- A. En USDT tiene que salir parecido a lo que el Consejo midió con libro real: 6,8 cruzando, 4,6 pegada y 3,7 con el oscilador. Si alguna de las tres se aparta más de 1 pb, el método no vale y no se saca ninguna conclusión.
- B. En enero, febrero y marzo de 2024 sí hay libro público de los contratos en USDC. Tres días elegidos ya (17 de enero, 14 de febrero y 13 de marzo de 2024): el coste con el libro de verdad y con el reconstruido no puede diferir más de 0,5 pb.

**Qué se decide.** Para cada contrato, ahorro = coste en USDT menos coste en USDC con la misma forma de cumplir. Un contrato en USDC «sirve» si el ahorro medio por día es mayor que 0 con t mayor que 2 en noviembre y sigue siendo mayor que 0 en diciembre. La idea entera pasa si sirve en más de la mitad de los contratos y el ahorro medio de todos es de 1 pb o más en los dos meses.

**Qué no se decide aquí.** Si con ese coste alguna señal gana dinero. Eso es otra prueba, con sus reglas aparte.

---

# Resultado

## Controles, 21:41

- **A, contra el libro real del Consejo** (sus 38 monedas en USDT, del 18 al 30 de noviembre): cruzar 6,44 pb por lado contra 6,80; pegada 4,03 contra 4,60; con el oscilador 3,95 contra 3,66. Ninguna se aparta más de 1 pb. **Pasa.**
- **B, contra el libro público de 2024** (22 contratos-día en USDC): el método da de menos 0,16 pb al cruzar, 0,25 con el oscilador y 0,56 pegada. Cruzar y oscilador pasan. **Pegada no pasa por 0,06 pb y queda fuera del veredicto.** A todo ahorro de abajo ya se le ha restado ese sesgo.

## Noviembre de 2026, escrito antes de bajar diciembre

40 contratos con gemelo, 30 días, una decisión cada 5 minutos por lado.

| Forma | Coste por lado en USDT | En USDC | Ahorro, con el sesgo restado | t por días | Contratos con t mayor que 2 |
| --- | --- | --- | --- | --- | --- |
| Cruzar | 6,32 pb | 5,54 pb | 0,65 pb | 66 | 38 de 40 |
| **Con el oscilador** | **3,63 pb** | **1,95 pb** | **1,47 pb** | **39** | **38 de 40** |

No sirven HYPE y TRX, que casi no se mueven en USDC. En los cinco con más dinero (BTC, ETH, SOL, XRP y BNB) la orden con el oscilador cuesta entre 0,57 y 0,94 pb por lado en USDC, contra 3,0 a 3,3 en USDT.

Huella de este archivo hasta aquí, antes de abrir diciembre: sha256 `e1b3b20c3bb3296a…755d`.

## Diciembre de 2026 (1 al 23), la comprobación

Abierto una sola vez, el 24 de diciembre a las 21:53.

| Forma | Coste por lado en USDT | En USDC | Ahorro, con el sesgo restado | t por días | Días a favor |
| --- | --- | --- | --- | --- | --- |
| Cruzar | 6,72 pb | 6,01 pb | 0,56 pb | 21 | 23 de 23 |
| **Con el oscilador** | **3,70 pb** | **2,24 pb** | **1,28 pb** | **12** | **22 de 23** |

De los 38 contratos que servían en noviembre, 37 siguen ahorrando en diciembre. Cae PNUT: sus dos contratos dejaron de cotizar el 16 de diciembre a las 11:30 UTC, y en los dos últimos días cumplir una orden costó de 70 a 110 pb por lado en USDC, contra 23 a 42 en USDT. Un contrato que se retira hay que soltarlo antes, y el de USDC el primero.

## Veredicto: PASA

- Sirve en 37 de 40 contratos (la regla pedía más de la mitad).
- El ahorro medio es de 1,47 y 1,28 pb por lado (la regla pedía 1 en los dos meses).

Por contrato, en diciembre, con el oscilador (pb por lado, USDT y USDC):

| Contrato | USDT | USDC | Dinero al día en USDC |
| --- | --- | --- | --- |
| BTC | 3,22 | 0,72 | 3 645 M |
| ETH | 3,35 | 0,93 | 2 097 M |
| SOL | 3,75 | 1,24 | 207 M |
| ZEC | 3,10 | 1,46 | 85 M |
| XRP | 3,58 | 1,24 | 63 M |
| BNB | 2,96 | 0,84 | 59 M |
| NEAR | 2,96 | 1,32 | 21 M |
| DOGE | 3,88 | 1,64 | 20 M |
| HYPE | 2,38 | 0,98 | 19 M |
| 1000PEPE | 3,11 | 1,37 | 16 M |

**Lo que no dice.** Que el bot gane. Dice cuánto le cuesta cumplir una orden que espera. La comisión 0 no tiene fecha de fin escrita y Binance ya la ha cambiado al menos cinco veces desde 2024: el programa que la use debe leer `commissionRate` cada día y volver a USDT si deja de ser 0.
