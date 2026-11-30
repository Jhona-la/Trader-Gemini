#!/usr/bin/env python3
"""D149 — Calibracion fuera de linea de `p_ganar` contra PnL neto realizado.

Lee el CSV del arnes `repeticion` (columnas
`event,symbol,slot,side,entry_price,quantity,confidence,ts_ms,mark_price,
rama,p_ganar,tp,sl,coste,ev_ex_ante,pnl_neto`), conserva las filas CLOSE con
`pnl_neto` medido y `p_ganar` usable (finita, en (0,1)), y por rama (y global)
calcula:

  - 10 cubetas iguales de p: n, p media predicha, tasa real de pnl_neto > 0.
  - Brier score y ECE (expected calibration error) sobre las cubetas.
  - Regresion logistica de la etiqueta (pnl_neto > 0) sobre logit(p) por
    IRLS (minimos cuadrados iterativamente reponderados, stdlib pura):
    pendiente e intercepto de calibracion.
  - Particion temporal: primeras `--ajuste-frac` del tiempo = ajuste,
    restantes = validacion. Los estadisticos se reportan en ambas.

Sin dependencias externas (solo stdlib). Sin numeros puestos a mano en el
motor: la particion y las cubetas son parametros declarados aqui.

Uso:
    python scripts/calibracion_diario.py diario.csv [--ajuste-frac 0.7]
        [--json salida.json] [--min-n 30]
"""

import argparse
import csv
import json
import math
import sys

N_CUBETAS = 10  # cubetas iguales de p pedidas por el encargo D149
NOMBRES_RAMA = {
    0: "sin_etiqueta",
    1: "tendencial_short",
    2: "pullback_short",
    3: "retirada",
    4: "tendencial_long",
    5: "dip_long",
    6: "sin_productor_visto",
    7: "reversion_media_rango",
    8: "reversion_media_rango",
    9: "reversion_extendida",
    10: "reversion_extendida",
    11: "tensorial_continuo",
    12: "impulso_flujo",
    13: "tendencia_lenta",
    14: "consenso_tensorial",
    15: "resonancia_espectral",
    20: "ml_recentrado",
    21: "espectro_directo",
    22: "tendencia_persistente",
    23: "reversion_antipersistente",
    24: "momento_sin_regimen",
    255: "sin_etiqueta_valida",
}


def nombre_rama(r):
    return NOMBRES_RAMA.get(r, f"rama_{r}")


def f64(v):
    """float o None; los campos vacios del CSV son 'sin medicion'."""
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def leer_cierres(ruta):
    """Devuelve (con_p, sin_p, descartadas): filas CLOSE separadas por si
    traen p_ganar usable. Cada fila: (ts_ms, rama, p, y, pnl)."""
    con_p, sin_p, descartadas = [], [], 0
    with open(ruta, newline="", encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            if fila.get("event") != "CLOSE":
                continue
            pnl = f64(fila.get("pnl_neto"))
            ts = f64(fila.get("ts_ms"))
            if pnl is None or ts is None:
                descartadas += 1
                continue
            p = f64(fila.get("p_ganar"))
            rama_txt = (fila.get("rama") or "").strip()
            rama = int(float(rama_txt)) if rama_txt else 255
            registro = (ts, rama, p, 1.0 if pnl > 0.0 else 0.0, pnl)
            if p is not None and 0.0 < p < 1.0:
                con_p.append(registro)
            else:
                sin_p.append(registro)
    return con_p, sin_p, descartadas


def particion_tiempo(filas, ajuste_frac):
    """Primeras ajuste_frac del tiempo -> ajuste; resto -> validacion."""
    if not filas:
        return [], []
    filas = sorted(filas, key=lambda r: r[0])
    corte = int(len(filas) * ajuste_frac)
    corte = max(1, min(len(filas) - 1, corte)) if len(filas) > 1 else len(filas)
    return filas[:corte], filas[corte:]


def cubetas(filas, n=N_CUBETAS):
    """n, p media, tasa real por cubeta de p; tambien Brier y ECE."""
    brier = 0.0
    cub = [[0, 0.0, 0.0] for _ in range(n)]  # n, suma p, suma y
    for _ts, _r, p, y, _pnl in filas:
        brier += (p - y) ** 2
        idx = min(n - 1, int(p * n))
        cub[idx][0] += 1
        cub[idx][1] += p
        cub[idx][2] += y
    total = len(filas)
    brier = brier / total if total else 0.0
    ece = 0.0
    tabla = []
    for i, (cnt, sp, sy) in enumerate(cub):
        if cnt == 0:
            tabla.append((i, 0, None, None))
            continue
        p_med = sp / cnt
        tasa = sy / cnt
        ece += (cnt / total) * abs(tasa - p_med)
        tabla.append((i, cnt, p_med, tasa))
    return tabla, brier, ece


def logit(p):
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def logistica_irls(filas, iteraciones=50):
    """Regresion logistica y = sigmoid(a + b*logit(p)) por IRLS.

    Devuelve (intercepto a, pendiente b) o None si no hay datos suficientes.
    """
    datos = [(logit(p), y) for _t, _r, p, y, _p in filas]
    if len(datos) < 10 or len({y for _x, y in datos}) < 2:
        return None
    a, b = 0.0, 1.0
    for _ in range(iteraciones):
        # gradiente e hessiana 2x2
        g0 = g1 = 0.0
        h00 = h01 = h11 = 0.0
        for x, y in datos:
            eta = a + b * x
            if eta > 30.0:
                eta = 30.0
            elif eta < -30.0:
                eta = -30.0
            mu = 1.0 / (1.0 + math.exp(-eta))
            w = max(mu * (1.0 - mu), 1e-9)
            r = y - mu
            g0 += r
            g1 += r * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        # resolucion 2x2 con ridge minimo para no dividir por cero
        h00 += 1e-6
        h11 += 1e-6
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            return None
        da = (g0 * h11 - g1 * h01) / det
        db = (h00 * g1 - h01 * g0) / det
        a += da
        b += db
        if abs(da) + abs(db) < 1e-9:
            break
    return a, b


def metricas(filas):
    tabla, brier, ece = cubetas(filas)
    lr = logistica_irls(filas)
    return {
        "n": len(filas),
        "brier": round(brier, 6),
        "ece": round(ece, 6),
        "intercepto": None if lr is None else round(lr[0], 6),
        "pendiente": None if lr is None else round(lr[1], 6),
        "cubetas": [
            {
                "rango": f"[{i / N_CUBETAS:.1f},{(i + 1) / N_CUBETAS:.1f})",
                "n": cnt,
                "p_media": None if cnt == 0 else round(p_med, 6),
                "tasa_real": None if cnt == 0 else round(tasa, 6),
            }
            for i, cnt, p_med, tasa in tabla
        ],
    }


def imprimir(grupo, m):
    print(f"== {grupo} (n={m['n']}) ==")
    if m["n"] == 0:
        print("  sin operaciones con p usable")
        return
    print(
        f"  Brier={m['brier']}  ECE={m['ece']}  "
        f"intercepto={m['intercepto']}  pendiente={m['pendiente']}"
    )
    print("  cubeta        n   p_media  tasa_real")
    for c in m["cubetas"]:
        pm = "-" if c["p_media"] is None else f"{c['p_media']:.4f}"
        tr = "-" if c["tasa_real"] is None else f"{c['tasa_real']:.4f}"
        print(f"  {c['rango']:>15} {c['n']:>5} {pm:>9} {tr:>9}")


def main():
    ap = argparse.ArgumentParser(description="Calibracion p_ganar vs pnl_neto del diario D149")
    ap.add_argument("csv", help="CSV de salida del arnes repeticion")
    ap.add_argument("--ajuste-frac", type=float, default=0.7,
                    help="fraccion temporal para ajuste (defecto 0.7)")
    ap.add_argument("--json", dest="json_out", help="volcar resultados a JSON")
    ap.add_argument("--min-n", type=int, default=30,
                    help="minimo de filas para reportar una rama")
    args = ap.parse_args()

    if not (0.0 < args.ajuste_frac < 1.0):
        ap.error("--ajuste-frac debe estar en (0,1)")

    con_p, sin_p, descartadas = leer_cierres(args.csv)
    print(f"cierres con p usable: {len(con_p)}; sin p usable: {len(sin_p)}; "
          f"descartados (sin pnl/ts): {descartadas}")

    ajuste, validacion = particion_tiempo(con_p, args.ajuste_frac)
    print(f"particion temporal: ajuste n={len(ajuste)}, validacion n={len(validacion)}")

    resultados = {}
    for rotulo, filas in (("AJUSTE", ajuste), ("VALIDACION", validacion)):
        por_rama = {}
        for _ts, rama, _p, _y, _pnl in filas:
            por_rama.setdefault(rama, []).append((_ts, rama, _p, _y, _pnl))
        grupos = {"TODAS": filas}
        for rama in sorted(por_rama):
            if len(por_rama[rama]) >= args.min_n:
                grupos[f"rama {rama} {nombre_rama(rama)}"] = por_rama[rama]
        for nombre, gfilas in sorted(grupos.items()):
            clave = f"{rotulo}/{nombre}"
            m = metricas(gfilas)
            resultados[clave] = m
            imprimir(f"{rotulo} {nombre}", m)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(resultados, fh, indent=2, ensure_ascii=False)
        print(f"JSON escrito en {args.json_out}")


if __name__ == "__main__":
    sys.exit(main())
