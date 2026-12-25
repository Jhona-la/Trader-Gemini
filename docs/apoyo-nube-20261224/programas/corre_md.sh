#!/bin/bash
b=$1; m=$2; n=$(date -d "$m-01 +1 month -1 day" +%d); t0=$(( $(date -u -d "$m-01" +%s) * 1000 )); o=sal_md/$b-$m-0.csv; [ -s $o ] && exit 0
./medio <(unzip -p zip/${b}USDT-aggTrades-$m.zip) $t0 $n $o.tmp && mv $o.tmp $o || echo "FALLO $b $m"
