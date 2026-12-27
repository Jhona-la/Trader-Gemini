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
`strategy_core::bolsa_cerrada::Aprendido`. No lo escribe si sus medidas no son las de bolsa_cerrada_ref.py, que son las que
comprueba el programa. Reglas: PREREGISTRO_APRENDER_CON_SITIOS.md y PREREGISTRO_CINCO_OPINIONES.md (Consejo, 26 dic 2026).
"""

import hashlib
import struct
import sys
from pathlib import Path

import bolsa_cerrada_ref as ref
import numpy as np
import pandas as pd

MINUTO_MS = 60_000
# Se aprende de un minuto de cada diez
CADA = 10
# Un cambio mayor entre dos minutos no es un precio
SALTO = 0.5
# Manda la media de cinco bosques, cada uno con dos tercios de los cierres, la mitad de las medidas en cada rama y un plazo:
# los minutos siguientes que se quieren acertar. Lo que se decide cada quince segundos se devuelve antes de una hora
PLAZOS = (5, 10, 15, 30, 60)


def con_mitad(cada):
    """A los tantos minutos, lo que se movió pesa la mitad: lo que suma ese peso y su escala."""
    queda = 0.5 ** (1 / cada)
    return lambda u: (1 - queda**u) / (1 - queda), (1 - queda * queda) ** 0.5


def ley(u):
    """Lo que suma (1 + u / 5) elevado a -0,3."""
    return 5 / 0.7 * (1 + u / 5.0) ** 0.7


MEMORIAS = [con_mitad(c) for c in (5.0, 15.0, 60.0, 240.0, 480.0)]
MEMORIAS.append((ley, 1 / np.sqrt(5 / 0.4 * ((1 + 2880 / 5) ** 0.4 - 1))))


def sin_saltos(precio):
    """Donde hay un salto imposible, lo último bueno, como en el programa."""
    precio = pd.DataFrame(precio.T).ffill().to_numpy(copy=True).T
    for k in range(1, precio.shape[1]):
        salta = np.abs(np.log(precio[:, k] / precio[:, k - 1])) > SALTO
        precio[salta, k] = precio[salta, k - 1]
    return precio


def medidas(precio, desvio, filtro, dinero, dura):
    """Las doce que mira el programa, con los precios que él tiene: los de tres horas y, antes, uno por hora."""
    logs = np.log(sin_saltos(precio[:, : dura + 1]).astype("f8"))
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


def lo_que_hizo(precio, desvio, filtro, dura, mira):
    """Lo que se movió cada uno en los minutos siguientes aparte de los demás, saltándose uno."""
    logs = pd.DataFrame(np.log(sin_saltos(precio).T)).bfill().to_numpy().T
    z = np.nan_to_num((np.diff(logs, axis=1) / (desvio / 60**0.5).astype("f4")[:, None]).astype("f4"))
    suma = np.c_[np.zeros((len(z), 1)), np.cumsum(z, 1, dtype="f8")]
    desde = np.arange(0, dura, CADA) + 2
    hasta = np.minimum(desde + mira, z.shape[1])
    cambio = (suma[:, hasta] - suma[:, np.minimum(desde, z.shape[1])]) / mira**0.5
    return np.clip(filtro.astype("f4") @ cambio.astype("f4"), -5, 5).astype("f4")


def comprueba():
    """En un cierre inventado, con un contrato callado una hora: las medidas, contra la referencia, y lo que se quiere
    acertar, hecho a mano."""
    azar, van = np.random.default_rng(7), 5
    antes = 100 * np.exp(np.cumsum(azar.normal(0, 0.004, (24, ref.HORAS)), 1))
    precio = antes[:, -1:] * np.exp(np.cumsum(azar.normal(0, 0.0006, (24, 72 * 60 + 61)), 1))
    precio[:, 0] = antes[:, -1]
    precio[3, 200:260] = np.nan
    lleno = sin_saltos(precio)
    velas = np.c_[antes, lleno[:, 60 : 60 * van + 1 : 60]][:, -ref.HORAS :]
    vistos = [(m - 60 * van, lleno[:, m]) for m in range(331 - 180, 331 + 1)]
    desvio, juntos, _ = ref.tramos(velas, vistos, van)
    filtro = np.linalg.inv(juntos)
    # El minuto 330 es el que acaba en la columna 331
    x = medidas(precio, desvio, filtro, np.full(24, 24e6), 72 * 60)[:, 330 // CADA]
    if np.abs(x - ref.medidas(velas, vistos, van, 72)).max() > 1e-4:
        sys.exit("las medidas no son las del programa")
    for mira in PLAZOS:
        hizo = filtro @ (np.log(lleno[:, 332 + mira] / lleno[:, 332]) / desvio) * (60 / mira) ** 0.5
        y = lo_que_hizo(precio, desvio, filtro, 72 * 60, mira)[:, 330 // CADA]
        if np.abs(y - hizo).max() > 1e-4 or np.abs(hizo).max() >= 5:
            sys.exit("se aprende de otro plazo")


def corte(x):
    """El f32 más alto que no pasa del corte."""
    y = np.float32(x)
    return y if float(y) <= x else np.nextafter(y, np.float32(-np.inf))


def un_bosque(x, y, cierre, k):
    from sklearn.ensemble import HistGradientBoostingRegressor

    cierres = np.unique(cierre)
    suyos = np.random.default_rng(1000 + k).choice(cierres, max(1, round(len(cierres) * 2 / 3)), replace=False)
    suyas = np.isin(cierre, suyos)
    return HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=2000,
        l2_regularization=10.0,
        early_stopping=False,
        random_state=k,
        max_features=0.5,
    ).fit(x[suyas], y[suyas])


def escribe(bosques, escalas, hasta_ms):
    """La suma de todos, cada uno por su escala, con el signo del ruido: arriba, va a bajar."""
    base = -sum(e * float(b._baseline_prediction.ravel()[0]) for b, e in zip(bosques, escalas))
    arboles = [(arbol, e) for b, e in zip(bosques, escalas) for (arbol,) in b._predictors]
    o = b"BOLSA1\0\0" + struct.pack("<IQdI", 12, hasta_ms, base, len(arboles))
    for arbol, escala in arboles:
        o += struct.pack("<I", len(arbol.nodes))
        for n in arbol.nodes:
            if n["is_leaf"]:
                o += struct.pack("<B3xffHH", 255, 0, -escala * n["value"], 0, 0)
            else:
                limite = corte(float(n["num_threshold"]))
                o += struct.pack("<B3xffHH", n["feature_idx"], limite, 0, n["left"], n["right"])
    return o


def nota(datos, x):
    """Lo que sacaría el programa de lo escrito."""
    (base, cuantos), donde, suma = struct.unpack_from("<dI", datos, 20), 32, 0.0
    for _ in range(cuantos):
        (n,) = struct.unpack_from("<I", datos, donde)
        tipo = [("medida", "u1"), ("_", "V3"), ("corte", "<f4"), ("valor", "<f4"), ("hijos", "<u2", 2)]
        arbol = np.frombuffer(datos, np.dtype(tipo), n, donde + 4)
        donde += 4 + 16 * n
        i = np.zeros(len(x), int)
        while (rama := arbol["medida"][i] != 255).any():
            fila = np.flatnonzero(rama)
            mayor = x[fila, arbol["medida"][i[fila]]] > arbol["corte"][i[fila]]
            i[fila] = arbol["hijos"][i[fila], mayor.astype(int)]
        suma = suma + arbol["valor"][i].astype("f8")
    if donde != len(datos):
        sys.exit("sobran bytes en lo escrito")
    return base + suma


def main(carpeta, ultimo, salida):
    comprueba()
    rutas = [r for r in sorted(Path(carpeta).glob("*.npz")) if r.stem <= ultimo]
    if not rutas or rutas[-1].stem != ultimo:
        sys.exit("falta el cierre de HASTA")
    xs, ys = [], []
    for ruta in rutas:
        c = np.load(ruta)
        precio, dura = c["precio"], c["precio"].shape[1] - 61
        xs.append(medidas(precio, c["desvio"], c["filtro"], c["dinero"], dura).reshape(-1, 12))
        ys.append(np.stack([lo_que_hizo(precio, c["desvio"], c["filtro"], dura, m).ravel() for m in PLAZOS], 1))
        hasta_ms = int(c["empieza"]) + (dura + 60) * MINUTO_MS
    x, y, cierre = np.concatenate(xs), np.concatenate(ys), np.repeat(np.arange(len(ys)), [len(y) for y in ys])
    bosques = [un_bosque(x, y[:, k], cierre, k + 1) for k in range(len(PLAZOS))]
    # Los cinco pesan lo mismo aunque un plazo se mueva más que otro, y la suma va en la escala del ruido de la fórmula: así
    # valen los mismos umbrales
    dicen = [b.predict(x[::7]) for b in bosques]
    escala = x[:, 11].std() / sum(d / d.std() for d in dicen).std()
    escalas = [escala / d.std() for d in dicen]
    datos = escribe(bosques, escalas, hasta_ms)
    # Arriba, va a bajar: lo mismo que dice el ruido
    unos, dice = x[::997], nota(datos, x[::997])
    suma = sum(e * b.predict(unos) for b, e in zip(bosques, escalas))
    if np.abs(dice + suma).max() > 1e-6 or np.corrcoef(dice, unos[:, 11])[0, 1] <= 0:
        sys.exit("lo escrito no dice lo que dicen los árboles")
    Path(salida).write_bytes(datos)
    print(len(rutas), "cierres,", len(y), "filas,", f"escala {escala:.4f},", hashlib.sha256(datos).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:4])
