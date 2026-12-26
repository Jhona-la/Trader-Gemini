"""Aprende de los cierres pasados de la bolsa cuánto vuelve cada susto y lo escribe para el programa.

    python3 scripts/aprende_bolsa.py CIERRES HASTA SALIDA.bin

CIERRES es una carpeta con un AAAAMMDD.npz por cierre, con el día en que empieza:
- precio, contratos por minutos: lo último antes de cerrar y, después, lo último de cada minuto del cierre y de la hora
  siguiente. NaN si no se negoció.
- desvio, lo que se mueve cada uno en una hora, según las 336 de antes.
- filtro, (C + 1) a la menos uno, con C lo que se movían juntos en esas horas.
- dinero, dólares al día en la última semana.
- empieza, cuándo cierra la bolsa, en milisegundos.

Mira los cierres hasta HASTA (AAAAMMDD), incluido: para operar en uno, los de antes. El resultado lo lee
`strategy_core::bolsa_cerrada::Aprendido`. Regla: PREREGISTRO_APRENDER_CON_SITIOS.md (Consejo, 26 dic 2026).
"""

import hashlib
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

MINUTO_MS = 60_000
# Se aprende de un minuto de cada diez, y lo que se quiere saber es lo que hará en la hora siguiente
CADA, MIRA = 10, 60


def con_mitad(cada):
    """A los tantos minutos, lo que se movió pesa la mitad: lo que suma ese peso y su escala."""
    queda = 0.5 ** (1 / cada)
    return lambda u: (1 - queda**u) / (1 - queda), (1 - queda * queda) ** 0.5


def ley(u):
    """Lo que suma (1 + u / 5) elevado a -0,3."""
    return 5 / 0.7 * (1 + u / 5.0) ** 0.7


MEMORIAS = [con_mitad(c) for c in (5.0, 15.0, 60.0, 240.0, 480.0)]
MEMORIAS.append((ley, 1 / np.sqrt(5 / 0.4 * ((1 + 2880 / 5) ** 0.4 - 1))))


def medidas(precio, desvio, filtro, dinero, dura):
    """Las doce que mira el programa, con los precios que él tiene: los de tres horas y, antes, uno por hora."""
    logs = np.log(pd.DataFrame(precio[:, : dura + 1].T).ffill().to_numpy().T.astype("f8"))
    minutos = np.arange(0, dura, CADA)
    x = np.zeros((len(precio), len(minutos), 12), "f4")
    for donde, k in enumerate(minutos):
        ahora = k + 1
        primero = max(1, ahora - 180)
        horas = [60 * h for h in range(max(0, k // 60 - 48), k // 60 + 1) if 60 * h < primero]
        t = np.r_[horas, np.arange(primero, ahora + 1)].astype("f8")
        cambios, hace = np.nan_to_num(np.diff(logs[:, t.astype(int)], axis=1)), ahora - t
        pesos = [(s(hace[:-1]) - s(hace[1:])) / (hace[:-1] - hace[1:]) * e for s, e in MEMORIAS]
        movido = cambios @ np.stack(pesos, 1) / (desvio / 60**0.5)[:, None]
        ruido = filtro @ movido
        x[:, donde, :5], x[:, donde, 11] = ruido[:, :5], ruido[:, 5]
        x[:, donde, 5], x[:, donde, 6] = movido[:, 2], movido[:, 4]
    x[:, :, 7], x[:, :, 8] = np.log10(desvio)[:, None], np.log10(dinero)[:, None]
    x[:, :, 9], x[:, :, 10] = minutos / 60.0, (dura - minutos) / 60.0
    return x


def lo_que_hizo(precio, desvio, filtro, dura):
    """Lo que se movió cada uno en la hora siguiente aparte de los demás, saltándose un minuto."""
    logs = pd.DataFrame(np.log(pd.DataFrame(precio.T).ffill().to_numpy())).ffill().bfill().to_numpy().T
    z = np.nan_to_num((np.diff(logs, axis=1) / (desvio / 60**0.5).astype("f4")[:, None]).astype("f4"))
    suma = np.c_[np.zeros((len(z), 1)), np.cumsum(z, 1, dtype="f8")]
    desde = np.arange(0, dura, CADA) + 2
    hasta = np.minimum(desde + MIRA, z.shape[1])
    cambio = (suma[:, hasta] - suma[:, np.minimum(desde, z.shape[1])]) / MIRA**0.5
    return np.clip(filtro.astype("f4") @ cambio.astype("f4"), -5, 5).astype("f4")


def corte(x):
    """El f32 más alto que no pasa del corte."""
    y = np.float32(x)
    return y if float(y) <= x else np.nextafter(y, np.float32(-np.inf))


def escribe(arboles, escala, hasta_ms):
    """Con el signo del ruido: arriba, va a bajar."""
    base = -escala * float(arboles._baseline_prediction.ravel()[0])
    o = b"BOLSA1\0\0" + struct.pack("<IQdI", 12, hasta_ms, base, len(arboles._predictors))
    for (arbol,) in arboles._predictors:
        o += struct.pack("<I", len(arbol.nodes))
        for n in arbol.nodes:
            if n["is_leaf"]:
                o += struct.pack("<B3xffHH", 255, 0, -escala * n["value"], 0, 0)
            else:
                limite = corte(float(n["num_threshold"]))
                o += struct.pack("<B3xffHH", n["feature_idx"], limite, 0, n["left"], n["right"])
    return o


def main(carpeta, ultimo, salida):
    rutas = [r for r in sorted(Path(carpeta).glob("*.npz")) if r.stem <= ultimo]
    assert rutas and rutas[-1].stem == ultimo, "falta el cierre de HASTA"
    xs, ys = [], []
    for ruta in rutas:
        c = np.load(ruta)
        precio, dura = c["precio"], c["precio"].shape[1] - 61
        xs.append(medidas(precio, c["desvio"], c["filtro"], c["dinero"], dura).reshape(-1, 12))
        ys.append(lo_que_hizo(precio, c["desvio"], c["filtro"], dura).ravel())
        hasta_ms = int(c["empieza"]) + (dura + 60) * MINUTO_MS
    x, y = np.concatenate(xs), np.concatenate(ys)
    arboles = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=2000,
        l2_regularization=10.0,
        early_stopping=False,
        random_state=1,
    ).fit(x, y)
    # En la escala del ruido de la fórmula: así valen los mismos umbrales
    escala = x[:, 11].std() / arboles.predict(x[::7]).std()
    datos = escribe(arboles, escala, hasta_ms)
    Path(salida).write_bytes(datos)
    print(len(rutas), "cierres,", len(y), "filas,", f"escala {escala:.4f},", hashlib.sha256(datos).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:4])
