#!/bin/bash
s=$1; d=$2; t=${s%USDC}USDT; t0=$(( $(date -u -d "$d" +%s) * 1000 ))
./cinta <(unzip -p zip/$t-aggTrades-$d.zip) <(unzip -p zip/$s-aggTrades-$d.zip) $t0 1 sal_B/$s-$d.csv <(unzip -p zip/$s-bookTicker-$d.zip) || echo "FALLO $s $d"
