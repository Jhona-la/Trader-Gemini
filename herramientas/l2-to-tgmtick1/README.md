# Conversión de captura L2 a TGMTICK1

Desde una copia de la rama, con la carpeta padre de salida ya creada:

```bash
bash scripts/cargo_semaforo.sh run --locked --manifest-path herramientas/l2-to-tgmtick1/Cargo.toml -p capture-l2-to-ticks -- <RUN_DIR> <NUEVO_DIR_SALIDA> [hour-….manifest.json ...]
```

La selección predeterminada toma los manifiestos sellados visibles al inicio de la ejecución. Los nombres opcionales seleccionan un subconjunto explícito. Cada gzip se comprueba contra el SHA-256, el tamaño, los conteos y el intervalo de recepción del sello. El conversor escribe en una carpeta nueva fuera de la captura y publica el resultado cuando todos los sellos verifican.

Cada mensaje nativo `@depth5` aporta una cotización L1 con su mejor bid y ask positivos y las cantidades en esos niveles. El conversor ordena por `ingest_seq` y escribe `recv_utc_ms` como tiempo. Conserva la primera cotización recibida en cada milisegundo. El manifiesto cuenta las posteriores descartadas, que pueden incluir cambios intramilisegundo.

Cada archivo contiene un tramo ininterrumpido de un símbolo. El manifiesto registra cortes, censura de bordes, hashes de origen y hashes de las cintas. Para usar el resultado en `train_forest`, verifica el manifiesto y pasa un solo tramo por cinta. El umbral de carga de 50 000 filas se aplica por tramo. Juntar tramos permitiría que una etiqueta atravesara un hueco.

Esta representación contiene cantidades cotizadas en el libro. El consumidor que toma las cantidades por volumen ejecutado necesita una cinta de trades. Los lectores que infieren procedencia solo por la cabecera requieren el manifiesto para distinguir esta representación. El manifiesto de conversión describe los datos de entrada. El linaje QS-2 se genera en un entrenamiento posterior.

## Cinta de eventos nativos

`events.jsonl.gz` contiene las líneas exactas de `@depth5`, `@trade`, `@markPrice@1s` y `!forceOrder@arr`, los controles `socket_open`, `socket_gap` y `socket_stop` de `public` y `market`, y los frames sin clasificación de ambas rutas. Cada línea conserva los relojes de recepción, el identificador de conexión, la secuencia de su ruta y el texto original de Binance. Se conserva el orden global `ingest_seq` del capturador, incluidos los eventos del mismo milisegundo y los mensajes recibidos tarde. Los tiempos `E` y `T` pertenecen al exchange. En `markPriceUpdate`, `T` es el siguiente instante de funding y `r` la tasa anunciada.

`native_events` en `TGMTICK1.manifest.json` describe el esquema, tamaño, SHA-256, conteos y límites de la cinta. Los saltos de `ingest_seq` en la proyección pueden corresponder a streams omitidos. Los huecos del archivo de entrada se registran en `archive_gaps` y se aplican antes de `next_observed_ingest_seq`. Los cortes de WebSocket y los frames sin clasificación figuran en la propia cinta. Un consumidor debe cortar los intervalos afectados y excluir de la reanudación los eventos tardíos de la ruta con `recv_utc_ms` anterior a `resume_utc_hour_ms`. Los dos bordes están censurados.

`@depth5` son instantáneas parciales del libro. Esta cinta omite diffs L2 y snapshots REST. `!forceOrder@arr` conserva el feed global muestreado, incluso símbolos fuera de `RUN.symbols` y los campos opcionales de tipo de contrato. El flujo de mark aporta cotizaciones y tasas públicas. Los débitos o créditos realizados de una cuenta se obtienen del ledger de la cuenta.
