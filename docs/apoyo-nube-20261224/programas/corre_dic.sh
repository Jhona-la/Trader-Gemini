#!/bin/bash
# corre_dic.sh BASE   diciembre (1 al 23), confirmación. PNUT dejó de cotizar el 16 a las 11:30 UTC.
b=$1; n=23; [ $b = PNUT ] && n=16
t0=$(( $(date -u -d 2026-12-01 +%s) * 1000 )); o=sal_dic/$b.csv; [ -s $o ] && exit 0
trae(){ for d in $(seq -w 1 $n); do f=zip/$b$1-aggTrades-2026-12-$d.zip; [ -e $f.ok ] || { echo "FALTA $f" >&2; continue; }; unzip -p $f; done; }
./cinta <(trae USDT) <(trae USDC) $t0 $n $o.tmp && mv $o.tmp $o || echo "FALLO $b"
