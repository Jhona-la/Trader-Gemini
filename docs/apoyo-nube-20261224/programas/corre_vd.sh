#!/bin/bash
# diseño: corre_vd.sh BASE MES DEMORA   (mes 2026-09 o 2026-10; cada mes por separado)
b=$1; m=$2; dem=$3; n=$(date -d "$m-01 +1 month -1 day" +%d); t0=$(( $(date -u -d "$m-01" +%s) * 1000 )); o=sal_vd/$b-$m-$dem.csv; [ -s $o ] && exit 0
./vuelta <(unzip -p zip/${b}USDT-aggTrades-$m.zip) <(unzip -p zip/${b}USDC-aggTrades-$m.zip) $t0 $n $o.tmp $dem && mv $o.tmp $o || echo "FALLO $b $m"
