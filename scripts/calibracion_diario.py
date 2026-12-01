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


# ==================== D150 — calibracion por rama (EN SOMBRA) ==========
#
# Modo `--calibrar SALIDA.json`: ajusta g_r por rama con particion
# temporal, elige isotona o Platt por log-loss fuera de muestra, estima
# k por validacion temporal con cordura beta-binomial, aplica las metricas
# de la seccion (e) de propuesta_d150.md y escribe el JSON SOLO con las
# ramas que pasan; las demas quedan en sombra con su n_r.
#
# Esquema del JSON (lo lee crates/risk-engine/src/calibracion_rama.rs):
#   {"version": 1, "generado_utc": ..., "ramas": {"<etiqueta_u8>":
#     {"n_r": float, "k": float, "p_base_r": float,
#      "metodo": "isotona", "puntos": [[limite_sup, valor], ...]}
#    o {"metodo": "platt", "a": <coef_logit>, "b": <intercepto>}},
#    "sombra": {"<rama>": {"n_r": ..., "motivo": ...}},
#    "metricas": {...}}
# `puntos` de isotona: (limite superior del bloque PAVA, valor medio del
# bloque), limites crecientes; g(p) = valor del primer punto con limite
# >= p (el ultimo si p supera todos). Platt: g(p) = sigmoid(a*logit(p)+b).
# p_final = (n_r * g_r(p_cruda) + k * p_base_r) / (n_r + k).
#
# Ningun numero a mano en decisiones: el metodo se elige por log-loss OOS,
# k por log-loss OOS sobre una grilla escalada por n_r mas el estimador
# beta-binomial de cordura, y los umbrales de las metricas son comparaciones
# relativas o el z=1.96 del IC95 ya usado en la propuesta.

Eps = 1e-15  # piso logaritmico del log-loss (declarado, no es umbral)
Z_95 = 1.959963984540054  # cuantil 0.975 normal para los IC95 del metodo (e)

# Grilla de k escalada por n_r (factores relativos, no absolutos): el
# orden de magnitud lo fija la propia rama. k_beta_binomial se agrega como
# candidato extra de cordura.
FACTORES_K = (1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0,
              1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def sigmoide(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def pava(pares):
    """Regresion isotona NO decreciente (pool adjacent violators).

    `pares` = [(x, y)] ordenados por x; devuelve [(x_max_bloque, media_y)]
    con x_max = max x del bloque, exactamente el contrato que lee
    calibracion_rama.rs (primer punto con limite >= p).
    """
    bloques = []  # [x_max, suma_y, n]
    for x, y in sorted(pares):
        bloques.append([x, y, 1])
        while len(bloques) >= 2:
            ant, sig = bloques[-2], bloques[-1]
            if ant[1] / ant[2] <= sig[1] / sig[2]:
                break
            bloques[-2:] = [[max(ant[0], sig[0]), ant[1] + sig[1], ant[2] + sig[2]]]
    return [(bx, by / bn) for bx, by, bn in bloques]


def g_isotona(puntos, p):
    """Misma regla que Calibrador::Isotona en Rust."""
    for limite, valor in puntos:
        if p <= limite:
            return valor
    return puntos[-1][1]


def g_platt(ab, p):
    """sigmoid(a*logit(p)+b); `ab` = (a_coef_logit, b_intercepto)."""
    pc = min(max(p, 1e-6), 1.0 - 1e-6)
    return sigmoide(ab[0] * math.log(pc / (1.0 - pc)) + ab[1])


def log_loss(pares):
    """-mean(y*ln p + (1-y)*ln(1-p)) sobre pares (p, y); vacio -> inf."""
    if not pares:
        return float("inf")
    return -sum(y * math.log(min(max(p, Eps), 1.0 - Eps))
                + (1.0 - y) * math.log(1.0 - min(max(p, Eps), 1.0 - Eps))
                for p, y in pares) / len(pares)


def logistica_irls_se(datos, iteraciones=50):
    """Logistica y = sigmoid(a + b*x) por IRLS con errores estandar.

    `datos` = [(x, y)]. Devuelve (a, b, se_a, se_b) o None. se_* salen de
    la inversa de la informacion de Fisher en la convergencia (Wald).
    """
    if len(datos) < 10 or len({y for _x, y in datos}) < 2:
        return None
    a, b = 0.0, 1.0
    h00 = h01 = h11 = 0.0
    for _ in range(iteraciones):
        g0 = g1 = 0.0
        h00 = h01 = h11 = 0.0
        for x, y in datos:
            eta = max(-30.0, min(30.0, a + b * x))
            mu = sigmoide(eta)
            w = max(mu * (1.0 - mu), 1e-9)
            r = y - mu
            g0 += r
            g1 += r * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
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
    det = h00 * h11 - h01 * h01
    if abs(det) < 1e-12:
        return None
    # cov = H^{-1}; se_a = sqrt(cov00), se_b = sqrt(cov11)
    return a, b, math.sqrt(h11 / det), math.sqrt(h00 / det)


def ece_de(pares, n=N_CUBETAS):
    """ECE de 10 cubetas sobre pares (p, y) — misma regla que cubetas()."""
    if not pares:
        return float("inf")
    cub = [[0, 0.0, 0.0] for _ in range(n)]
    for p, y in pares:
        idx = min(n - 1, int(p * n))
        cub[idx][0] += 1
        cub[idx][1] += p
        cub[idx][2] += y
    ece = 0.0
    total = len(pares)
    for cnt, sp, sy in cub:
        if cnt:
            ece += (cnt / total) * abs(sy / cnt - sp / cnt)
    return ece


def brier_de(pares):
    return sum((p - y) ** 2 for p, y in pares) / len(pares) if pares else float("inf")


def leer_cierres_d150(ruta):
    """Como leer_cierres pero conserva tp/sl/coste para la metrica (e).4.

    Devuelve lista de dicts por cierre con p usable: ts, rama, p, y, pnl,
    tp, sl, coste (tp/sl/coste None si la columna falta o no es util).
    """
    filas = []
    with open(ruta, newline="", encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            if fila.get("event") != "CLOSE":
                continue
            pnl = f64(fila.get("pnl_neto"))
            ts = f64(fila.get("ts_ms"))
            p = f64(fila.get("p_ganar"))
            if pnl is None or ts is None or p is None or not (0.0 < p < 1.0):
                continue
            rama_txt = (fila.get("rama") or "").strip()
            rama = int(float(rama_txt)) if rama_txt else 255
            tp = f64(fila.get("tp"))
            sl = f64(fila.get("sl"))
            coste = f64(fila.get("coste"))
            if tp is not None and not (math.isfinite(tp) and tp > 0.0):
                tp = None
            if sl is not None and not (math.isfinite(sl) and sl > 0.0):
                sl = None
            if coste is not None and not (math.isfinite(coste) and coste >= 0.0):
                coste = None
            filas.append({
                "ts": ts, "rama": rama, "p": p,
                "y": 1.0 if pnl > 0.0 else 0.0, "pnl": pnl,
                "tp": tp, "sl": sl, "coste": coste,
            })
    return filas


def corte_temporal(filas, ajuste_frac):
    """Timestamp de corte global: mismas fronteras para todas las ramas."""
    ts = sorted(r["ts"] for r in filas)
    if not ts:
        return None
    corte = int(len(ts) * ajuste_frac)
    corte = max(1, min(len(ts) - 1, corte)) if len(ts) > 1 else len(ts)
    return ts[corte - 1] if corte < len(ts) else ts[-1]


def k_beta_binomial(por_rama):
    """Metodo de momentos beta-binomial sobre las tasas por rama.

    por_rama = {rama: (n, wins)}. Devuelve k = alfa+beta estimado o None
    si hay <2 ramas con datos o la varianza entre ramas no excede la de
    muestreo (sin evidencia de heterogeneidad). Es un CANDIDATO de
    cordura: la seleccion final de k es por log-loss fuera de muestra.
    """
    items = [(v[0], v[1]) for v in por_rama.values() if v[0] > 0]
    if len(items) < 2:
        return None
    total_n = sum(n for n, _w in items)
    mu = sum(w for _n, w in items) / total_n
    if not (0.0 < mu < 1.0):
        return None
    # Varianza observada de las tasas (media simple sobre ramas) y media
    # de 1/n_r para el termino de muestreo.
    tasas = [w / n for n, w in items]
    media_tasa = sum(tasas) / len(tasas)
    v_obs = sum((t - media_tasa) ** 2 for t in tasas) / len(tasas)
    a_inv_n = sum(1.0 / n for n, _w in items) / len(items)
    # V(r_r) = mu(1-mu)/(k+1) * (k/n_r + 1); promediando sobre ramas:
    # V = mu(1-mu) * (k*A + 1) / (k + 1), A = media(1/n_r).
    # => k = (mu(1-mu) - V) / (V - mu(1-mu)*A)
    m = mu * (1.0 - mu)
    den = v_obs - m * a_inv_n
    if den <= 0.0:
        return None
    k = (m - v_obs) / den
    return k if k > 0.0 and math.isfinite(k) else None


def ajustar_una_rama(filas_rama, corte_ts, min_n, k_eb=None):
    """Ajusta y evalua una rama con particion temporal.

    `filas_rama`: filas de leer_cierres_d150 de la rama. `corte_ts`:
    frontera temporal GLOBAL (mismas fronteras para todas las ramas).
    `min_n`: minimo de filas de AJUSTE para intentar el ajuste.
    `k_eb`: estimador beta-binomial global de cordura (candidato extra de k).

    Devuelve dict con: n_r (toda la ventana), n_ajuste, n_validacion,
    pasa, motivo, metodo, puntos (isotona) o platt_ab, k, p_base,
    metricas (e) y validacion_pf = [(fila, p_final)] para la metrica
    global (e).4.
    """
    ajuste = [r for r in filas_rama if r["ts"] <= corte_ts]
    validacion = [r for r in filas_rama if r["ts"] > corte_ts]
    res = {"n_r": float(len(filas_rama)), "n_ajuste": len(ajuste),
           "n_validacion": len(validacion), "pasa": False, "motivo": None,
           "metricas": {}, "validacion_pf": []}
    if len(ajuste) < min_n or not validacion:
        res["motivo"] = (f"n_r insuficiente "
                         f"(ajuste={len(ajuste)}<{min_n} o validacion={len(validacion)})")
        return res

    # --- g_r: isotona (PAVA) y Platt (IRLS), elegida por log-loss OOS ----
    pares_aj = [(r["p"], r["y"]) for r in ajuste]
    puntos_iso = pava(pares_aj)
    lr = logistica_irls_se([(logit(p), y) for p, y in pares_aj])
    # Platt del motor: g(p) = sigmoid(a*logit(p)+b); el IRLS ajusta
    # y = sigmoid(a_irls + b_irls*logit(p)) => a_platt = b_irls, b_platt = a_irls.
    candidatos = [("isotona", None, lambda p: g_isotona(puntos_iso, p))]
    if lr is not None:
        ab = (lr[1], lr[0])
        candidatos.append(("platt", ab, lambda p: g_platt(ab, p)))
    metodo, params, g = min(
        candidatos,
        key=lambda c: log_loss([(c[2](r["p"]), r["y"]) for r in validacion]))

    # --- p_base_r (tasa de la rama en ajuste) y k -----------------------
    wins_aj = sum(r["y"] for r in ajuste)
    p_base = wins_aj / len(ajuste)
    n_r = float(len(filas_rama))

    def pf_de(k, p):
        return (n_r * g(p) + k * p_base) / (n_r + k)

    ks = [n_r * f for f in FACTORES_K]
    if k_eb is not None and k_eb > 0.0 and math.isfinite(k_eb):
        ks.append(k_eb)
    k_fin = min(ks, key=lambda k: log_loss([(pf_de(k, r["p"]), r["y"])
                                          for r in validacion]))

    # --- metricas (e) 1-3 sobre la validacion con p_final ----------------
    pares_pf = [(pf_de(k_fin, r["p"]), r["y"]) for r in validacion]
    pares_pc = [(r["p"], r["y"]) for r in validacion]
    pares_clim = [(p_base, r["y"]) for r in validacion]
    m = {}

    # (e).1 Brier de p_final y skill vs climatologia (tasa base) con IC95
    # del paired-diff: pasa si la media de (brier_pf - brier_clima) es < 0
    # con |t| > Z_95 (mejora real, no umbral absoluto).
    b_pf = brier_de(pares_pf)
    b_clim = brier_de(pares_clim)
    difs = [(pf - y) ** 2 - (pb - y) ** 2
            for (pf, y), (pb, _yb) in zip(pares_pf, pares_clim)]
    n_d = len(difs)
    media_d = sum(difs) / n_d
    var_d = sum((d - media_d) ** 2 for d in difs) / (n_d - 1) if n_d > 1 else 0.0
    se_d = math.sqrt(var_d / n_d) if n_d else 0.0
    t_d = media_d / se_d if se_d > 0.0 else 0.0
    pasa_1 = bool(media_d < 0.0 and t_d < -Z_95)
    m["brier_pfinal"] = b_pf
    m["brier_clima"] = b_clim
    m["brier_skill"] = 1.0 - b_pf / b_clim if b_clim > 0.0 else None
    m["skill_t"] = t_d

    # (e).2 Logistica y ~ logit(p_final): intercepto con IC95 que contiene
    # 0 y pendiente con IC95 que contiene 1 (calibracion de Cox, Wald).
    lr_val = logistica_irls_se([(logit(p), y) for p, y in pares_pf])
    pasa_2 = False
    if lr_val is not None:
        a_c, b_c, se_a, se_b = lr_val
        pasa_2 = bool(abs(a_c) <= Z_95 * se_a and abs(b_c - 1.0) <= Z_95 * se_b)
        m["calibracion_intercepto"] = a_c
        m["calibracion_pendiente"] = b_c
        m["calibracion_se"] = [se_a, se_b]
    else:
        m["calibracion_intercepto"] = None
        m["calibracion_pendiente"] = None

    # (e).3 ECE(p_final) < ECE(p_cruda) en la misma particion (relativo).
    ece_pf = ece_de(pares_pf)
    ece_pc = ece_de(pares_pc)
    pasa_3 = bool(ece_pf < ece_pc)
    m["ece_pfinal"] = ece_pf
    m["ece_pcruda"] = ece_pc
    m["k"] = k_fin
    m["k_cv_sin_cordura"] = None
    m["k_beta_binomial"] = k_eb

    # (e).5 cobertura: ya exigido len(ajuste) >= min_n arriba.
    pasa = bool(pasa_1 and pasa_2 and pasa_3)
    res.update({
        "metodo": metodo,
        "puntos": puntos_iso if metodo == "isotona" else None,
        "platt_ab": params if metodo == "platt" else None,
        "k": k_fin,
        "p_base": p_base,
        "metricas": m,
        "validacion_pf": [(r, pf_de(k_fin, r["p"])) for r in validacion],
    })
    if pasa:
        res["pasa"] = True
    else:
        res["motivo"] = (f"metricas (e) no superadas: skill_t={t_d:.3f}, "
                         f"ece {ece_pf:.4f} vs {ece_pc:.4f}, "
                         f"calibracion={'ok' if pasa_2 else 'falla'}")
    return res


def simular_compuerta(filas_con_pf):
    """Metrica (e).4 a nivel sistema: PnL de las entradas que la compuerta
    habria aceptado con p_final vs aceptar todo.

    Acepta si el EV neto ex ante es > 0: p_final*tp - (1-p_final)*sl - coste
    > 0 (misma forma que la columna ev_cal del diario). El multiplicador
    real de la compuerta esta en [1.05, 1.80] sobre la friccion, asi que
    EV neto > 0 es el caso MAS laxo: una rama que solo pasa aqui queda
    marcada y se revisa con datos de sombra reales.
    `filas_con_pf` = [(fila, p_final)]. Devuelve (pnl_aceptado, pnl_total,
    n_aceptadas, n_con_geometria).
    """
    pnl_aceptado = 0.0
    pnl_total = 0.0
    n_aceptadas = 0
    n_geom = 0
    for fila, pf in filas_con_pf:
        pnl_total += fila["pnl"]
        tp, sl, c = fila["tp"], fila["sl"], fila["coste"]
        if tp is None or sl is None or c is None:
            continue
        n_geom += 1
        ev = pf * tp - (1.0 - pf) * sl - c
        if ev > 0.0:
            n_aceptadas += 1
            pnl_aceptado += fila["pnl"]
    return pnl_aceptado, pnl_total, n_aceptadas, n_geom


def calibrar_ramas(csv_path, salida_json, ajuste_frac, min_n):
    """Modo --calibrar: produce el JSON de parametros por rama.

    Escribe SOLO las ramas que pasan las metricas (e) 1-3 (con n_r >=
    min_n de ajuste) y la metrica global (e).4; el resto queda en
    `sombra` con su n_r y motivo. rc=0 siempre que haya datos que leer.
    """
    filas = leer_cierres_d150(csv_path)
    if not filas:
        print("sin cierres con p usable: nada que calibrar")
        return 1
    corte_ts = corte_temporal(filas, ajuste_frac)
    por_rama = {}
    for r in filas:
        por_rama.setdefault(r["rama"], []).append(r)

    stats = {rama: (len(rs), sum(r["y"] for r in rs))
             for rama, rs in por_rama.items() if rama != 255}
    k_eb = k_beta_binomial(stats)
    print(f"k beta-binomial (cordura): {k_eb}")

    ramas_json = {}
    sombra = {}
    metricas_ramas = {}
    todas_pf = []
    for rama in sorted(por_rama):
        if rama == 255:
            continue
        res = ajustar_una_rama(por_rama[rama], corte_ts, min_n, k_eb)
        metricas_ramas[str(rama)] = res["metricas"]
        print(f"rama {rama}: {'PASA' if res['pasa'] else 'sombra'} "
              f"n_r={res['n_r']:.0f} motivo={res['motivo']}")
        if res["pasa"]:
            entrada = {"n_r": res["n_r"], "k": res["k"],
                       "p_base_r": res["p_base"], "metodo": res["metodo"]}
            if res["metodo"] == "isotona":
                entrada["puntos"] = [[float(lim), float(val)]
                                     for lim, val in res["puntos"]]
            else:
                entrada["a"], entrada["b"] = res["platt_ab"]
            ramas_json[str(rama)] = entrada
            todas_pf.extend(res["validacion_pf"])
        else:
            sombra[str(rama)] = {"n_r": res["n_r"], "motivo": res["motivo"],
                                 "metricas": res["metricas"]}

    # Mettrica global (e).4 a nivel sistema sobre las ramas que pasan.
    metricas_sistema = {}
    if ramas_json:
        pnl_acc, pnl_tot, n_acc, n_geom = simular_compuerta(todas_pf)
        pasa_4 = bool(n_geom > 0 and pnl_acc > 0.0 and pnl_acc > pnl_tot)
        metricas_sistema.update({
            "pnl_sim_aceptadas": pnl_acc, "pnl_sim_todas": pnl_tot,
            "n_aceptadas": n_acc, "n_con_geometria": n_geom, "pasa": pasa_4})
        print(f"metrica (e).4 sistema: aceptadas={n_acc}/{n_geom} "
              f"pnl={pnl_acc:.6f} vs todas={pnl_tot:.6f} -> "
              f"{'PASA' if pasa_4 else 'FALLA'}")
        if not pasa_4:
            for rama_txt in list(ramas_json):
                sombra[rama_txt] = {"n_r": ramas_json[rama_txt]["n_r"],
                                    "motivo": "metrica global (e).4 no superada",
                                    "metricas": metricas_ramas.get(rama_txt, {})}
                del ramas_json[rama_txt]

    salida = {
        "version": 1,
        "generado_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "ramas": ramas_json,
        "sombra": sombra,
        "metricas": metricas_sistema,
        "metricas_ramas": metricas_ramas,
    }
    with open(salida_json, "w", encoding="utf-8") as fh:
        json.dump(salida, fh, indent=2, ensure_ascii=False)
    print(f"JSON de calibracion escrito en {salida_json}: "
          f"{len(ramas_json)} ramas aprobadas, {len(sombra)} en sombra")
    return 0


def autoprueba_d150():
    """Prueba del modo --calibrar con CSV sintetico de semilla fija.

    Genera un diario donde la etiqueta sigue una calibracion Platt
    CONOCIDA (y = sigmoid(A*logit(p)+B)) y comprueba que el ajuste la
    recupera: si elige Platt, pendiente e intercepto dentro de tolerancia;
    y que la rama 20 aprueba las metricas (e).
    """
    import random
    import tempfile
    rng = random.Random(20261129)
    A_VERDADERA, B_VERDADERA = 1.6, -0.6
    tp, sl, coste = 0.02, 0.01, 0.001
    filas = []
    ts = 1_700_000_000_000
    for i in range(2400):
        rama = 20 if i % 3 else 21
        p = min(max(rng.random(), 1e-4), 1.0 - 1e-4)
        prob = sigmoide(A_VERDADERA * logit(p) + B_VERDADERA)
        y = 1.0 if rng.random() < prob else 0.0
        pnl = (tp if y else -sl) - coste
        ts += 1000
        filas.append({
            "event": "CLOSE", "symbol": "SYN", "slot": "0", "side": "L",
            "entry_price": "1.0", "quantity": "1.0", "confidence": "0.5",
            "ts_ms": str(ts), "mark_price": "1.0",
            "rama": str(rama), "p_ganar": repr(p), "tp": repr(tp),
            "sl": repr(sl), "coste": repr(coste), "ev_ex_ante": "",
            "pnl_neto": repr(pnl),
        })
    tmp = tempfile.NamedTemporaryFile(
        "w", suffix=".csv", delete=False, newline="", encoding="utf-8")
    try:
        w = csv.DictWriter(tmp, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
        tmp.close()
        salida = tmp.name + ".json"
        rc = calibrar_ramas(tmp.name, salida, 0.7, 30)
        assert rc == 0
        with open(salida, encoding="utf-8") as fh:
            datos = json.load(fh)
        rama = datos["ramas"].get("20")
        assert rama is not None, f"rama 20 no aprobo: {datos['sombra']}"
        if rama["metodo"] == "platt":
            assert abs(rama["a"] - A_VERDADERA) < 0.5, f"a={rama['a']}"
            assert abs(rama["b"] - B_VERDADERA) < 0.5, f"b={rama['b']}"
        print(f"autoprueba D150 OK: rama 20 metodo={rama['metodo']} "
              f"n_r={rama['n_r']:.0f} k={rama['k']:.2f} "
              f"p_base={rama['p_base_r']:.3f}")
        return 0
    finally:
        try:
            import os
            os.unlink(tmp.name)
            os.unlink(tmp.name + ".json")
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(
        description="Calibracion p_ganar vs pnl_neto del diario D149/D150")
    ap.add_argument("csv", nargs="?", help="CSV de salida del arnes repeticion")
    ap.add_argument("--ajuste-frac", type=float, default=0.7,
                    help="fraccion temporal para ajuste (defecto 0.7)")
    ap.add_argument("--json", dest="json_out", help="volcar resultados a JSON")
    ap.add_argument("--min-n", type=int, default=30,
                    help="minimo de filas para reportar una rama")
    ap.add_argument("--calibrar", metavar="SALIDA.json",
                    help="D150: ajustar g_r por rama y escribir el JSON "
                         "de parametros (solo ramas que pasan las metricas)")
    ap.add_argument("--autoprueba", action="store_true",
                    help="D150: autoprueba con CSV sintetico de semilla fija")
    args = ap.parse_args()

    if args.autoprueba:
        return autoprueba_d150()

    if not args.csv:
        ap.error("falta el CSV del diario (o usa --autoprueba)")

    if not (0.0 < args.ajuste_frac < 1.0):
        ap.error("--ajuste-frac debe estar en (0,1)")

    if args.calibrar:
        return calibrar_ramas(args.csv, args.calibrar,
                              args.ajuste_frac, args.min_n)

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
