# MAPA MAESTRO API BINANCE — USDT-M Futures (F1.0)

> Fuente de verdad para "entendimiento total de la API" (directriz del proyecto).
> Base: `https://fapi.binance.com` · Testnet: `https://testnet.binancefuture.com`
> WS market: `wss://fstream.binance.com` · WS user: `wss://fstream.binance.com/ws/<listenKey>`
> Documentación oficial: developers.binance.com, USDⓈ-M Futures, REST API (antes binance-docs.github.io/apidocs/futures). Siempre verificar contra exchangeInfo en runtime: los límites cambian por cuenta/VIP.
> Pesos de §1 marcados ✔: comprobados el 2026-11-01 en las páginas Trade y Account de esa documentación (fila N22 del censo C-F7b, CL-218).

## 1. Endpoints EN USO (mapeados al código)

| Endpoint | Método | Peso | Uso en el sistema | Código |
|---|---|---|---|---|
| `/fapi/v1/order` | POST | 0 ✔ (y 1 en cada contador de órdenes, 10 s y 1 min) | Crear orden (MARKET/LIMIT/GTX/STOP_MARKET/TP_MARKET/TRAILING) | executor.rs |
| `/fapi/v1/order` | GET | 1 ✔ | Query por origClientOrderId (idempotencia F1.2) | executor.rs query_order |
| `/fapi/v1/order` | DELETE | 1 ✔ | Cancelar orden | executor.rs cancel_order |
| `/fapi/v1/batchOrders` | POST | 5 | OCO simulado (2 POST), ver §4 | executor.rs (a migrar) |
| `/fapi/v1/listenKey` | POST/PUT | 1 | User-data stream (fills en tiempo real); mira y arma el freno 429/418 en el cliente (CL-189), sin cuota (N38) | client.rs + user_data_stream.rs |
| `/fapi/v2/balance` | GET | 5 ✔ | Balance wallet (paridad de capital) | api_client.rs |
| `/fapi/v2/positionRisk` | GET | 5 ✔ | Reconciliación de posiciones | executor.rs fetch_position_risk |
| `/fapi/v2/account` | GET | 5 ✔ | Estado completo de cuenta | fetch_account_balance |
| `/fapi/v1/commissionRate` | GET | 20 ✔ (antes figuraba 1) | Fees reales de LA cuenta (paridad fees); `OmsSession::refresh` lo pide por cada símbolo del universo, ver nota | fetch_commission_rate |
| `/fapi/v1/leverageBracket` | GET | 1 ✔ | [Tramos de la cuenta](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/account), firmado sin símbolo al arrancar y cada 24 h | executor.rs descargar_tramos |
| `/fapi/v1/exchangeInfo` | GET | 1 | tickSize/stepSize/filtros (cacheado exchange_info.json); tras una descarga fallida fuera del freno no sale otra en 60 s (CL-197) | fetch_exchange_info |
| `/fapi/v1/leverage` | POST | 1 ✔ | Leverage por símbolo | set_leverage |
| `/fapi/v1/marginType` | POST | 1 | Cross/Isolated | binance_api.rs |
| `/fapi/v1/time` | GET | 1 | Sync de reloj (NTP offset); el NTP mira y arma el freno (CL-189), el ejecutor lo mira (CL-187) | fetch_server_time |
| `/fapi/v1/klines` | GET | 1-10 | Velas de 1 h y de 1 min. El peso según el límite es 1 hasta 99, 2 hasta 499, 5 hasta 1000 y 10 hasta 1500. Los minutos ceden el turno al historial de 1 h en frío | data-pipeline y cartera_viva/mas.rs |
| `/fapi/v1/aggTrades` | GET | 20 | Histórico real para backtest (F2/F3) | historical.rs |
| `/fapi/v1/algoOrder` | POST | 0 ✔ (y 1 en cada contador de órdenes; el código suponía 1, CL-218) | Piernas TP/SL y trailing (servicio Algo, OCO-F5) | executor.rs place_algo_leg, execute_oco_order |
| `/fapi/v1/algoOrder` | DELETE | 1 ✔ | Cancelar una pierna algo; la hermana tras un fill mira el freno (CL-190), sin cupo (N27) | cancel_algo_order_ids; user_data_stream.rs |
| `/fapi/v1/algoOpenOrders` | DELETE | 1 ✔ | Purga algo de un símbolo | cancel_all_algo_open_orders |
| `/fapi/v1/openAlgoOrders` | GET | 1 con símbolo / 40 sin él ✔ | Protección viva de una posición; sin símbolo, huérfanas | fetch_open_algo_orders_inner |
| `/fapi/v1/allOpenOrders` | DELETE | 1 ✔ | Purga de órdenes normales de un símbolo | cancel_all_symbol_orders, aplanado |
| `/fapi/v1/openOrders` | GET | 1 con símbolo / 40 sin él ✔ | Reconciliación OMS cada 60 s (`OmsSession::refresh`, sin símbolo) | fetch_all_open_orders, fetch_open_orders_inner |
| `/fapi/v1/positionSide/dual` | GET 30 ✔ / POST 1 ✔ (antes figuraba 1 para los dos) | Modo hedge (arranque, OmsSession::refresh cada 60 s, aplanado) | ensure_hedge_mode, fetch_hedge_mode |
| `/fapi/v1/assetIndex` | GET | 1 con símbolo / 10 sin él ✔ (doc oficial USD-M Market Data, consultada 2026-12-02) | Índice de colateral Multi-Assets Mode (CARTERA-1, F1 sombra; HTTP 200 con 27 entradas en Testnet 2026-12-01) | executor.rs obtener_asset_index |
| `/fapi/v3/positionRisk` | GET | 5 ✔ | [Vigilante y ADL](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/trade), sustituye su lectura V2 | executor.rs posiciones_vigilante |
| `/fapi/v1/userTrades` | GET | 5 ✔ (doc oficial USD-M Trade, consultada 2026-12-25) | [Lo comprado y vendido de una moneda](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/trade), con su comisión: lo que costó cada reparto de la cartera, cada cuatro horas y siempre con `symbol` | cartera_viva/apunte.rs |
| `/api/v3/exchangeInfo` | GET | 20 ✔ | [Catálogo al contado](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/general) una vez al día en `https://data-api.binance.vision` | cartera_viva/mas.rs |
| `/api/v3/klines` | GET | 2 ✔ | [Velas de contado](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market) de 1 h en el mismo origen. El contado tiene su propia cuota de 6000 por minuto | cartera_viva/mas.rs |
| `/futures/data/openInterestHist` | GET | 0 ✔ | [Contratos abiertos y valor en dólares](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data). Las tres estadísticas comparten 1000 consultas por IP cada 5 min, con 350 ms entre salidas | cartera_viva/mas.rs |
| `/futures/data/topLongShortPositionRatio` | GET | 0 ✔ | Posiciones largas frente a cortas de los grandes. Se consulta sin clave | cartera_viva/mas.rs |
| `/futures/data/globalLongShortAccountRatio` | GET | 0 ✔ | Cuentas largas frente a cortas de todos. Igual que las otras dos estadísticas, 1 h al arrancar y 5 min en las actualizaciones | cartera_viva/mas.rs |

### Corte F0 de A4: comportamiento instalado frente a candidato

- **Comportamiento instalado:** A4 original en diez rutas, con HEAD local `4d8db9a345bd1a78f3e479b5beba01bd0124fa3e` y `origin/main=9b2cde7c15eba058c67046317c22c1cfbc3f36c2`. `execution_evidence.rs`, `executor.rs` y `symbols.rs` no tienen delta revisado. La llamada autenticada, permisos, firma y JSON reales de `leverageBracket` continúan `unverified`.
- **Candidato revisado no instalado:** siete rutas en `.agent_tx/staging/AGENT-01-live-red/` (`entry_dispatch.rs`, `entry_route_contract.rs`, `f325_min_notional_ioc_open_diagnostics.rs`, `symbol_registry.rs`, `god_engine.rs`, `host_oms.rs` y `tests/host_oms_contract.rs`). La cota taker viva no es reducible por request, toda posición abierta cuenta y `reserved_slot`/`reserved_generation` se retiran del contrato; batches parciales conservan evidencia. Instalación pendiente de gates de memoria.
- **Propiedad y evidencia:** las rutas, hashes y acciones permitidas están en `AGENT_SYNC.md` §0A. Las 498 pruebas y los estados `FUSIONADO`/`CERRADO` son históricos no operativos para este árbol; no certifican el candidato, una llamada real, Demo ni Producción. No se ejecutó purga ni se tocó el lease QRA.

> N5 (CL-179): sólo los pesos de las peticiones críticas son costes del
> ejecutor (`CosteBinance` en binance_api.rs): order POST/GET/DELETE,
> positionRisk de fetch_position_risk, algoOrder POST/DELETE, algoOpenOrders y
> allOpenOrders DELETE, y openAlgoOrders con símbolo. Todos son ya los
> documentados (CL-218): el POST de algoOrder figuraba con peso 1 supuesto, y
> sobrestimar no es gratis en el tramo crítico, porque con el peso en el
> límite frenaba un SL o un TP que el exchange admitía. Las
> lecturas (commissionRate, account, income, openOrders sin símbolo de
> `OmsSession::refresh` cada 60 s, openAlgoOrders sin símbolo, el positionRisk
> de fetch_open_positions —arranque, REST-SYNC y bucle de saldo— y el GET de
> modo del aplanado y el de ensure_hedge_mode y fetch_hedge_mode, CL-187) no
> reservan coste: frenan con el uso por encima del 80 % del límite.
> exchangeInfo y time del ejecutor sólo miran el freno 429/418 (CL-184,
> CL-187); la hora del NTP, el listenKey y la cancelación de la pierna hermana
> del user-data stream lo miran en el cliente (CL-189, CL-190), sin cuota
> (filas N27 y N38 del censo C-F7b).
>
> N22 (CL-218): tres pesos del mapa estaban mal y la documentación los fija en
> commissionRate 20 (figuraba 1), positionSide/dual GET 30 (figuraba 1) e
> income 30 (figuraba 20). Ninguno es un coste del ejecutor, así que
> corregirlos no cambia su cuota; sí cambia cuánto gasta el motor. Cada
> `OmsSession::refresh` (arranque, transiciones y cada 60 s) pide el modo
> (30), una comisión por símbolo del universo (20·N), positionRisk (5) y
> openOrders sin símbolo (40): 75 + 20·N de peso por minuto, más 1 por cada
> intención ausente que consulta (LG-32). Con N = 30 (las ranuras del arena,
> `MAX_COINS`) son 675 de 2 400, el 28 %; el mapa viejo daba 76. Las
> comisiones de una cuenta cambian con su nivel VIP, no cada minuto: guardarlas
> entre refrescos liberaría casi todo ese peso. Queda anotado para el dueño de
> `src/host_oms.rs`.

## 2. Endpoints DISPONIBLES NO explotados (oportunidades F1.10+/F4)

| Endpoint | Peso | Valor estratégico |
|---|---|---|
| `/fapi/v1/openOrders` | 1×símbolo / 40 todos | Cancel-masivo de seguridad; arranque limpio (la lectura ya está en uso, §1) |
| `/fapi/v1/allOrders` | 5 | Historial completo de órdenes (auditoría fills) |
| `/fapi/v1/userTrades` | 5 | Historial de fills CON comisión exacta → Fee Slayer métricas reales |
| `/fapi/v1/income` | 30 ✔ (antes figuraba 20) | PnL, comisiones, funding pagado/cobrado — la VERDAD de "cuánto pagamos" (directiva de informes pre/post fees) |
| `/fapi/v1/fundingRate` + `/fapi/v1/premiumIndex` | 1 | Funding actual y previsto → feature de decisión + costo de carry |
| `/fapi/v1/leverageBracket` | 1 | Caps de leverage/notional por símbolo (input de Kelly bayesiano F4.4) |
| `/fapi/v1/openInterest` | 1 | Interés abierto actual. El historial ya se usa en §1 |
| `/futures/data/topLongShortAccountRatio` etc. | 1 | Flujos retail vs whales (dark alpha) |
| `/fapi/v1/depth` | 2-20 | Libro completo (ya consumido por WS) |
| `/fapi/v1/forceOrders` | 1 | Cancel-ALL con un solo request — kill-switch real (F5.2) |
| `/fapi/v1/multiAssetsMargin` | 1 | Multi-asset margin (optimización capital) |
| `/fapi/v1/positionSide/dual` | GET 30 / POST 1 | Modo hedge — en uso desde F1.11, ver §1 |

## 3. Parámetros avanzados de orden (los que hoy IGNORAMOS)

| Parámetro | Aplica a | Qué hace | Estado |
|---|---|---|---|
| `newClientOrderId` | Todas | Idempotencia + trazabilidad | ✅ F1.2 (UUIDv7) |
| `reduceOnly` | Cierres | La orden SOLO cierra — imposible invertir posición accidentalmente | ⚠️ solo OCO; faltan cierres parciales |
| `workingType` | STOP/TP | MARK_PRICE vs CONTRACT_PRICE para disparo | ❌ sin usar (default CONTRACT_PRICE) |
| `priceProtect` | STOP/TP | No disparar si precio devía >1% de mark (protección wick-hunt) | ❌ sin usar — RECOMENDADO |
| `closePosition` | STOP_MARKET/TP_MARKET | Cierra TODA la posición al disparar (sin qty) | ❌ ideal para SL de emergencia |
| `stopPrice` | STOP* | Precio de disparo | ✅ OCO |
| `activationPrice`+`callbackRate` | TRAILING_STOP_MARKET | Trailing nativo del exchange (cero latencia nuestra) | ✅ execute_exchange_trailing_stop |
| `priceMatch` | LIMIT | Anclar al best bid/ask/opposite (maker perfecto sin race) | ❌ sin usar — CLAVE para Fee Slayer |
| `selfTradePreventionMode` | Todas | Evita self-match (netting scalp↔swing, directiva "no pisarnos") | ❌ sin usar — RECOMENDADO F4.9 |
| `timeInForce=GTX` | LIMIT | Post-only garantizado (maker o nada) | ✅ F1.4 |
| `goodTillDate` | GTD | Expira solo (ordens de paciencia) | ❌ sin usar |

## 4. Gaps de implementación detectados (a cerrar)

1. **OCO es 2 POST separados** → `/fapi/v1/order/cancelReplace` o el par TP/SL con `closePosition=true` reduce el riesgo de pierna huérfana (F1.9a ya mitiga con retry+cancel).
2. **`workingType=MARK_PRICE` + `priceProtect=true`** en SL: los stops deben disparar por mark price (las manipulaciones de last-price no nos cazan). Cambio de 2 parámetros, efecto grande.
3. **`/fapi/v1/income` no se consulta**: sin él, "ROI pre/post fees" es una estimación. Con él, es un hecho (F3.5/F6.3).
4. **Tick/step size hardcodeados 0.001/0.0001** en varias llamadas (maker_chase, OCO) → deben venir de exchangeInfo cacheado (la infra existe: fetch_exchange_info).
5. **`forceOrders` (cancel-all)**: pieza del kill-switch real (F5.2) — aplanar todo con 1 request.

## 5. Rate limits (por defecto; verificar con exchangeInfo de la cuenta)

- Peso IP: 2400/min (headers `X-MBX-USED-WEIGHT-1M`). Órdenes: 300/10s, 1200/min (`X-MBX-ORDER-COUNT-*`).
- 429 = freno (respetar `Retry-After`) → política F1.8: cooldown temporal.
- 418 = IP baneada 2min–3días → freno temporal `RATE_BRAKE` por su ventana (`Retry-After` o 300 s),
  M4-C02; no es un kill-switch y se rearma si el ban persiste.
- WS: 10 mensajes/s por conexión; conexiones: 300/5min por IP.
- **Presupuesto del sistema** (F1.8, M4-C02, N5): cooldown post-429 (`Retry-After` o 60 s) y freno
  temporal (`RATE_BRAKE`) al tercer 429 consecutivo (cooldown + 60 s) o con un 418 (su ventana o
  300 s); ya no es un kill a 3×429. Mientras duran no sale ninguna petición del ejecutor que pase por
  `check_backoff`, salidas incluidas. El freno vive en el cliente (`FrenoExchange`, CL-188) y lo
  comparten sus clones: la hora del NTP y el listenKey lo miran y lo arman con su propio 429/418, una
  sola vez (CL-189), y la cancelación de la pierna hermana del user-data stream sólo lo mira (CL-190).
  El ejecutor que el host publica al terminar el calentamiento hereda del vigente el freno, su
  reloj y el uso del exchange (`OrderExecutor::sucesor_de`, I-13, fila N26): con la misma URL y la
  misma arena comparte los mismos Arc, y los cupos y los clones del anterior que siguen vivos cuentan
  y frenan también al sucesor. Antes estrenaba un freno y un uso a cero. La clave no decide: el peso
  y el 418 son de la IP («The limits on the API are based on the IPs, not the API keys», «General
  Info»), y las órdenes, que son de la cuenta, se sobreestiman con otra clave (lo conservador). El
  kill-switch del vigente cruza siempre el cambio (fila N58), y todo ejecutor lee además el de su
  arena en cada entrada: un latch armado durante el cambio o después también lo frena. Sólo frena
  entradas.
  Siguen fuera los sondeos con su propio cliente HTTP (OI del host, data-pipeline, velas del
  bootloader; filas N29 a N31) y los binarios de operador (fila N32, abajo). Fuera de los frenos, dos tramos de cuota (CL-179): entradas y lecturas
  frenan con el uso por encima del 80 % del límite; las críticas (cierres, protección, el positionRisk de
  fetch_position_risk, cancelaciones, consulta de una orden) pasan mientras
  uso + críticas en vuelo + coste ≤ límite en cada contador en que gastan (CL-181). El uso es el
  máximo de las cabeceras vigentes de cada contador, cada una con su sello (CL-177, CL-180), y una
  crítica registra su cabecera antes de salir del libro en vuelo (CL-182). Desde CL-196 el error de una
  petición firmada lleva la cabecera de su respuesta (`client::ErrorRest`) y el ejecutor la registra
  una sola vez con `registrar_error`, dentro del brazo con el cupo vivo y nunca la de un 429/418 (manda
  su Retry-After). Una crítica que salió y no tuvo respuesta deja su coste como usado hasta que caduca
  la ventana de cada contador (`ErrorRest::sin_respuesta`, `UsoExchange::sin_respuesta`; CL-201), y el
  reintento de una lectura de cuenta se readmite en su tramo con el uso de ahora (`Cupo::readmitir`,
  CL-200). Los errores de red no llevan la URL firmada (CL-202). Un 2xx de una lectura cuyo cuerpo no
  se pudo leer es un error con su cabecera y su causa (CL-203), y el reintento de cuenta sale firmado
  con la hora de ahora, no con la de la primera petición (CL-204). Siguen fuera la cabecera del 2xx de
  las tres rutas sin ejecutor, que sí clasifican su 429/418 (CL-189; fila N38), y los residuos de la
  fila N41.
- **Binarios de operador (fila N32).** `system_health`, `income_report`, `oco_probe`,
  `algo_fetch_probe` y `audit_forensic_backtest` (éste sólo con `FORENSIC_LIVE_FEES=1`, también
  cuando lo lanza `walkforward_evolver`, `WF_PARALLEL` a la vez, 8 por defecto) crean su propio
  `OrderExecutor` en otro proceso: su freno 429/418 y su uso empiezan vacíos y no ven los del motor.
  El peso cuenta para la misma IP y, con las mismas claves, las órdenes para la misma cuenta. Su
  primera petición sale siempre; tras un 429/418 arman su propio freno y no envían más mientras dura
  (oco_probe repite su aplanado, con el barrido, cuando vence; abajo), pero esa petición ya contó
  para el baneo. **Regla: no lanzarlos con un freno vivo del motor.** Los avisos
  `[RATE-LIMIT]` y `[RATE BRAKE]` son `println!`: con `TG_LOG_FILE` están en la salida estándar
  (`logs/demo_vNN.stdout.log`), no en `logs/demo_vNN.log`. Esperar a que pase el `hasta ms` que
  imprimen (época en ms, p. ej. `[DateTimeOffset]::FromUnixTimeMilliseconds(<ms>).LocalDateTime`);
  tras un 418, a que acabe el baneo. Esos avisos sólo cubren el entorno del ejecutor (testnet en la
  demo) y no ven los 429/418 de las filas N29 a N31. `oco_probe` abre una posición real y aplana
  TODAS las posiciones de la cuenta, también las del motor; el barrido del aplanado cancela además las
  órdenes y las órdenes algo de todos los símbolos sin posición, dos veces por corrida (unas dos
  peticiones por símbolo listado). Sólo en una cuenta sin posiciones ni órdenes del motor. Si el freno
  429/418 rechaza su limpieza o la lectura de lo que queda, la repite cuando vence (hasta 300 s de
  espera en total, lo que dura el baneo de un 418 sin Retry-After); si falla por otra causa o quedan
  órdenes del símbolo, lo dice (CL-205, CL-207) y hay que revisar la cuenta a mano. Con `FORENSIC_LIVE_FEES=1` durante un freno, el forense cae a las comisiones VIP0 y su
  FORENSIC_JSON no lo dice, así que `walkforward_evolver` no lo sabe (fila N51). `oi_history_sync` (siempre mainnet; curl sin
  mirar el estado HTTP) y `docs/audit/linea_i/rtt_probe.ps1` (40 GET de la hora por entorno; captura
  el error y sigue) siguen enviando tras un 429/418, y `download_history` (fundingRate de 40 símbolos)
  registra el estado pero pasa al símbolo siguiente (fila N47).

## 6. WebSocket (streams)

- Market: `<symbol>@aggTrade`, `@bookTicker`, `@depth20@100ms`, `@markPrice@1s`, `@kline_1m`.
- User-data (F1.6): `ORDER_TRADE_UPDATE` (fills), `ACCOUNT_UPDATE` (balance/posiciones), `MARGIN_CALL`, `listenKeyExpired` (regenerar clave — handled por reconexión del streamer).
