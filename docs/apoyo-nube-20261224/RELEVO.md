# Relevo del apoyo en la nube

24 de diciembre de 2026, 23:50 Bogotá. Lo hizo otro chat de Claude por encargo de Jhonatan, sin tocar el PC, la cuenta ni los trabajos en marcha del Consejo.

## Qué trae esta rama

`apoyo/nube-20261224`, sobre main `21e3a2e3`. No comparte ningún archivo con los PR 266 y 271, y con los dos encima compila y pasa sus pruebas. No entra en el release de la F1.

| Bloque | Qué hace | Cómo se comprobó |
| --- | --- | --- |
| signal-engine, vela que falta | La previsión del movimiento ya no cuenta como hora quieta una vela ausente: la moneda se queda sin previsión. Cierra el P1 del PR 264 | Dos pruebas nuevas que fallan con el código anterior. En noviembre no faltó ninguna vela en 61 monedas del mercado real: es un seguro, sobre todo para Testnet |
| SIGMA, caducidad | La previsión caduca desde que cerró su última vela, no desde que se publica. Tras una espera larga por 429, velas de hace horas pasaban por recientes otros 130 minutos. Cierra el P2 del PR 267 | Prueba nueva |
| risk-engine, 16 bloques | La prueba de sobreajuste admite 16 bloques y no 30: 12.870 repartos en vez de 155 millones. Era la condición para poder conectarla a una compuerta | Prueba nueva |
| MEMORIA y README | Decían lo del 10 de noviembre | Sólo documentos. El integrador es su dueño: que lo corrija a su gusto |
| Tres estudios | Con sus reglas escritas antes, resultados y programas | Sólo documentos |

Con `TG_SIGMA_PREVISTA` apagada, el bot no cambia en nada.

## Qué se midió

**1. Esperar en los contratos en USDC cuesta casi la mitad. Pasa su regla** ([RESULTADO_USDC.md](RESULTADO_USDC.md)). Orden pequeña con el oscilador, por lado: 3,63 pb en USDT y 1,95 en USDC en noviembre; 3,70 y 2,24 del 1 al 23 de diciembre. Sirve en 37 de 40 contratos. Al cruzar se ahorra sólo 0,6 pb.

**2. Con ese coste, el oscilador y el rebote de 5 minutos siguen perdiendo. No pasa** ([RESULTADO_VUELTA.md](RESULTADO_VUELTA.md)). 16 variantes, 9 monedas, septiembre y octubre. La señal sola gana de −0,1 a +1,0 pb, sin distinguirse de cero. Esperar quita unos 2 pb por ida y vuelta aunque la comisión sea 0. La reserva de noviembre y diciembre sigue sin abrir para esa pregunta.

**3. Cobrar la diferencia de financiación entre los dos contratos de la misma moneda pasa por poco y no merece programarse** ([RESULTADO_PAREJA.md](RESULTADO_PAREJA.md)). En 2024 y 2025, +0,98 % al año con t de 6,1; en once meses de 2026, reserva abierta una vez, +0,39 % con t de 2,1. Con 50 USDT es menos de 1 USDT al año.

## Qué cambia en las decisiones

- **Prueba de las voces con todas las horas.** Si a 5 o 15 minutos gana más de 3 pb brutos por operación, el paso siguiente es pasar sus notas por `programas/vuelta.c`, que simula cada llenado. No basta con restar un coste medio: una señal que sigue al libro se llena peor justo cuando acierta. Por debajo de 3 pb no paga ni en USDC.
- **Cartera.** Gira de 150 a 170 veces al año y sólo un tercio de sus monedas tiene contrato en USDC con volumen. Ahorraría menos de un punto al año.
- **Bot actual.** Cruza para entrar, así que ganaría 0,6 pb por lado. No cambia el signo de julio.

Por eso **no se recomienda programar USDC todavía**. Si una señal pasa el listón, hace falta:

1. Admitir el símbolo: `symbols.rs` rechaza lo que no acabe en USDT.
2. Contar los dos saldos como capital. Hoy es sólo el de USDT (`ACTIVO_DE_MARGEN`, `execution_evidence.rs`), así que no vería lo ganado ni lo perdido en USDC.
3. Dar a la contabilidad el cambio de USDC. El PR 271 ya convierte una comisión en otro activo, pero sólo si llega con su cambio; sin él, el cierre no cuenta y la guarda diaria se queda en N/D.
4. Leer `commissionRate` cada día y volver a USDT si esperar deja de costar 0. No hay fecha de fin publicada y ya ha cambiado al menos cinco veces.
5. Soltar un contrato cuando se anuncie su retirada: en los dos últimos días de PNUT, cumplir una orden en USDC costó de 70 a 110 pb por lado. La cartera ya lo hace a tres días.

Testnet tiene 37 contratos en USDC abiertos. Mínimos: 100 en BTC, 20 en ETH y 5 en el resto.

## Dos detalles para sus dueños

- `sombra_f1.rs`, `misma_revision`: igualar sólo el activo de margen no sumará pares. La línea siguiente exige que la ganancia latente sea idéntica, y con una posición abierta cambia a cada momento. Van las dos juntas o ninguna.
- `scripts/seis_exporta.py` abre `juzga.py`, que no está en el repositorio.
