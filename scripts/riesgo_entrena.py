# Entrena los pesos de crates/signal-engine/src/riesgo_previsto.rs y dice cuanto aciertan.
#
#   python3 scripts/velas_a_matrices.py MATRICES 2024-07 CARPETA_DE_ZIPS
#   cargo build --release -p signal-engine --example riesgo_medidas
#   python3 scripts/riesgo_entrena.py MATRICES target/release/examples/riesgo_medidas CONOCIDAS.txt
#
# CONOCIDAS.txt: una moneda por linea. Para juzgar, aprende con ellas (jul 2021 a dic 2022) y mide en
# las demas (ene 2023 a jun 2024). Los pesos que imprime al final salen de todas y de todo el tramo.
# Las medidas las calcula el binario, con el mismo codigo que usa el bot.
import json, subprocess, sys, tempfile


def admite(q, real, faltas, h, plazo):
    """La etiqueta cubre de h+1 a h+plazo, ambos incluidos."""
    return q & (real > 1e-4 * plazo**0.5) & (faltas[h + plazo] == faltas[h])


if sys.argv[1:] == ["--prueba-huecos"]:
    from itertools import accumulate
    # Falta la hora 3, pero hay cierre en la 21. Sólo queda el objetivo de una hora.
    faltas = list(accumulate(int(t == 3) for t in range(24)))
    assert [admite(True, 0.02, faltas, 0, h) for h in (1, 5, 20)] == [True, False, False]
    assert not admite(True, 0.01, faltas, 2, 1) and admite(True, 0.04, faltas, 3, 20)
    sys.exit(0)


import numpy as np, pandas as pd

DIR, BINARIO, CONOCIDAS = sys.argv[1:4]
m = json.load(open(f"{DIR}/m.json"))
nm, n, h0 = len(m["L"]), m["n"], m["H0"]
conocida = np.isin(m["L"], open(CONOCIDAS).read().split())
c, hi, lo, qv, pr = (np.load(f"{DIR}/{k}.npy").astype("f8") for k in "c hi lo qv pr".split())
c, hi, lo = (np.where(x > 0, x, np.nan) for x in (c, hi, lo))
# cada 11 horas: recorre todas las horas del dia
hs = np.arange(4320, n - 26, 11)
cierre = pd.to_datetime((hs + h0 + 1) * 3600, unit="s")

with tempfile.TemporaryDirectory(dir=DIR) as t:
    with open(t + "/panel", "wb") as f:
        f.write(np.r_[[nm, n, len(hs), h0], hs].astype("<u8").tobytes())
        for x in (c, hi, lo, qv, pr):
            f.write(x.tobytes())
    subprocess.run([BINARIO, t + "/panel", t + "/medidas"], check=True)
    X = np.fromfile(t + "/medidas", "<f4").reshape(len(hs), nm, -1)

# No enseñar ni medir con una vela ausente, aunque haya datos al final del tramo.
faltas = np.cumsum(~(np.isfinite(c) & np.isfinite(hi) & np.isfinite(lo)), axis=1).T
# varianza de cada hora por su rango (Parkinson) y recorrido de verdad
rango = np.minimum(np.nan_to_num(np.log(hi / lo)) ** 2 / (4 * np.log(2)), 0.5)
s = np.cumsum(np.c_[np.zeros(nm), rango], 1)
lc = np.log(c)
q = pd.DataFrame(np.nan_to_num(qv).T).rolling(720).sum().to_numpy()[hs] / 30 >= 10e6
q &= np.isfinite(X).all(-1) & np.isfinite(c[:, hs + 21]).T
tramo = lambda a, b: ((cierre >= a) & (cierre < b))[:, None]
aprende, mide = tramo("2021-07-01", "2023-01-01"), tramo("2023-01-01", "2024-07-01")


def entrena(filas, y, recorre):
    z = X[filas].astype("f8")
    media, sd = z.mean(0), z.std(0) + 1e-9
    z = np.c_[(z - media) / sd, np.ones(len(z))]
    w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * len(z) * 1e-3, z.T @ y[filas])
    w = np.r_[w[:-1] / sd, w[-1] - (w[:-1] * media / sd).sum()]
    w[-1] += np.log(np.nanstd(recorre[filas] / np.exp(X[filas] @ w[:-1] + w[-1])))
    return w


pesos = []
for horas in (1, 5, 20):
    real = np.sqrt(np.maximum(s[:, hs + 1 + horas] - s[:, hs + 1], 0)).T
    recorre = (lc[:, hs + horas] - lc[:, hs]).T
    recorre[np.abs(recorre) > 0.7] = np.nan
    f = admite(q, real, faltas, hs, horas)
    y = np.log(np.maximum(real, 1e-6))
    juzga = f & mide & ~conocida
    error = lambda p: np.where(juzga, (p - np.where(juzga, p - y, np.nan).mean(where=juzga) - y) ** 2, np.nan)
    explica = lambda e: 100 * (1 - np.nanmean(e) / y[juzga].var())
    w = entrena(f & aprende & conocida, y, recorre)
    prevista = X @ w[:-1] + w[-1]
    propio, sola = error(prevista), {}
    for k in (1, 4, 24):
        pasada = np.log(np.maximum(np.sqrt((s[:, hs + 1] - s[:, hs + 1 - k]) / k).T, 1e-5))
        a = f & aprende & conocida
        sola[k] = error(np.polyval(np.polyfit(pasada[a], y[a], 1), pasada))
    k = min(sola, key=lambda k: np.nanmean(sola[k]))
    d = pd.Series(np.nanmean(sola[k] - propio, 1), cierre).dropna().resample("D").mean().dropna()
    print(
        f"{horas} h: explica {explica(propio):.1f} %; la mejor medida suelta ({k} h), {explica(sola[k]):.1f} %; "
        f"t {d.mean() / (d.std() / len(d) ** 0.5):.1f}, trimestres {(d.resample('QE').mean() > 0).sum()} de 6; "
        f"recorrido entre previsto {np.nanstd((recorre / np.exp(prevista))[juzga]):.2f}"
    )
    pesos.append(entrena(f & (aprende | mide), y, recorre))
for w in pesos:
    print("    [\n        " + ",\n        ".join(repr(float(f"{x:.9g}")) for x in w) + ",\n    ],")
