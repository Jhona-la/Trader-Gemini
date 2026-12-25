A=data/futures/um/monthly/aggTrades
for b in BTC ETH SOL ZEC XRP BNB DOGE NEAR 1000PEPE; do for q in USDC USDT; do for m in 2026-09 2026-10; do echo $A/$b$q/$b$q-aggTrades-$m.zip; done; done; done
