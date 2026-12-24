# Entrena los pesos de crates/signal-engine/src/riesgo_previsto.rs y dice si los dormidos ayudan.
#
#   python3 scripts/velas_a_matrices.py MATRICES 2024-07 CARPETA_DE_ZIPS
#   cargo build --release -p signal-engine --example riesgo_medidas
#   python3 scripts/riesgo_entrena.py MATRICES target/release/examples/riesgo_medidas
#
# Las medidas las calcula el binario, con el mismo codigo que usa el bot. Imprime los pesos al final.
import json, subprocess, sys, tempfile
import numpy as np, pandas as pd

DIR, BINARIO = sys.argv[1:3]
DORMIDAS = 7
m = json.load(open(f"{DIR}/m.json"))
nm, n, h0 = len(m["L"]), m["n"], m["H0"]
c, hi, lo, qv, tb, v, pr = (np.load(f"{DIR}/{k}.npy").astype("f8") for k in "c hi lo qv tb v pr".split())
nan = lambda x: np.where(x > 0, x, np.nan)
c, hi, lo, v = nan(c), nan(hi), nan(lo), nan(v)
r = np.zeros_like(c)
r[:, 1:] = np.log(c[:, 1:] / c[:, :-1])
r[~(np.abs(r) <= 0.7)] = 0
hs = np.arange(1440, n - 26)
hs = hs[(hs + h0) % 4 == 3]
cierre = pd.to_datetime((hs + h0 + 1) * 3600, unit="s")

with tempfile.TemporaryDirectory() as t:
    with open(t + "/panel", "wb") as f:
        f.write(np.r_[[nm, n, len(hs), h0], hs].astype("<u8").tobytes())
        for x in (c, hi, lo, qv, 2 * np.nan_to_num(tb) / v - 1, pr):
            f.write(x.astype("<f8").tobytes())
    subprocess.run([BINARIO, t + "/panel", t + "/medidas"], check=True)
    X = np.fromfile(t + "/medidas", "<f4").reshape(len(hs), nm, -1).astype("f8")

s = np.cumsum(np.c_[np.zeros(nm), r**2], 1)
fue = np.sqrt((s[:, hs + 25] - s[:, hs + 1]) / 24).T
y = np.log(np.maximum(fue, 1e-5))
q = pd.DataFrame(np.nan_to_num(qv).T).rolling(720).sum().to_numpy()[hs] / 30 >= 10e6
q &= np.isfinite(X).all(-1) & (fue > 1.1e-5)


def entrena(filas, columnas):
    z = X[filas][:, columnas]
    media, sd = z.mean(0), z.std(0) + 1e-9
    z = np.c_[(z - media) / sd, np.ones(len(z))]
    w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * len(z) * 1e-3, z.T @ y[filas])
    pesos = np.zeros(X.shape[-1] + 1)
    pesos[columnas] = w[:-1] / sd
    pesos[-1] = w[-1] - (w[:-1] * media / sd).sum()
    return pesos


def tramo(a, b):
    return q & ((cierre >= a) & (cierre < b))[:, None]


aprende, mide = tramo("2021-07-01", "2023-01-01"), tramo("2023-01-01", "2024-07-01")
todas = np.arange(X.shape[-1])
error = {}
for nombre, columnas in (("sin dormidos", todas[:-DORMIDAS]), ("con dormidos", todas)):
    w = entrena(aprende, columnas)
    error[nombre] = np.where(mide, (X @ w[:-1] + w[-1] - y) ** 2, np.nan)
    print(f"{nombre}: explica {100 * (1 - np.nanmean(error[nombre]) / y[mide].var()):.2f} % de 2023 y 2024")
d = pd.Series(np.nanmean(error["sin dormidos"] - error["con dormidos"], 1), cierre).dropna().resample("D").mean().dropna()
print(f"mejora: t {d.mean() / (d.std() / len(d) ** 0.5):.1f}, trimestres {(d.resample('QE').mean() > 0).sum()} de 6")
print(",\n    ".join(repr(float(f"{x:.9g}")) for x in entrena(aprende | mide, todas)))
