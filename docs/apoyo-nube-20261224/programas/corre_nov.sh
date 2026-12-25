#!/bin/bash
# corre_nov.sh BASE   (par si hay USDC en noviembre; si no, sólo USDT)
b=$1; t0=$(( $(date -u -d 2026-11-01 +%s) * 1000 )); U=zip/${b}USDT-aggTrades-2026-11.zip; C=zip/${b}USDC-aggTrades-2026-11.zip; o=sal_nov/$b.csv
[ -s $o ] && exit 0
if [ -e $C.ok ]; then ./cinta <(unzip -p $U) <(unzip -p $C) $t0 30 $o.tmp && mv $o.tmp $o || echo "FALLO $b"; else ./cinta <(unzip -p $U) - $t0 30 $o.tmp && mv $o.tmp $o || echo "FALLO $b"; fi
