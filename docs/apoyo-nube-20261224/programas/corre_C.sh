#!/bin/bash
s=$1; d=$2; t=${s%USDC}USDT; t0=$(( $(date -u -d "$d" +%s) * 1000 ))
./vuelta <(unzip -p zip/$t-aggTrades-$d.zip) <(unzip -p zip/$s-aggTrades-$d.zip) $t0 1 sal_C/$s-$d.csv 0 <(unzip -p zip/$s-bookTicker-$d.zip) || echo "FALLO $s $d"
