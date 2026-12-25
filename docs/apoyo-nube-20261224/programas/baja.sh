#!/bin/bash
# baja.sh RUTA_EN_EL_ARCHIVO...   baja a ./zip con su suma de comprobación; no repite lo que ya está
mkdir -p zip; for r in "$@"; do f=zip/$(basename $r); [ -s $f ] && [ -e $f.ok ] && continue
 curl -sf -m 900 --retry 3 -o $f https://data.binance.vision/$r && h=$(curl -sf -m 60 --retry 3 https://data.binance.vision/$r.CHECKSUM | cut -d' ' -f1) && [ "$(sha256sum $f | cut -d' ' -f1)" = "$h" ] && touch $f.ok || echo "MAL $r"; done
