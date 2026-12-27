"""Aprende de los días de entre semana cuánto se va a mover cada contrato de bolsa, aparte de los demás, y lo escribe para
el programa.

    python3 scripts/aprende_abierta.py DIAS DESDE HASTA SALIDA.bin

DIAS es una carpeta con un AAAA-MM-DD.npz por día (fecha UTC), que hace dias_abierta.py:
- precio e indice, contratos por 2.880 minutos: lo que valían el contrato y su acción al acabar cada minuto, desde las 00:00 de
  la víspera. NaN si no se sabe.
- hueco, contratos por 1.440: la mitad de lo que hay entre lo último vendido y lo último comprado cruzando, al empezar cada
  minuto, en puntos básicos. NaN si no se puede operar.
- medio y luego, contratos por 1.440: el punto medio al empezar cada minuto y quince segundos después.
- desvio, lo que se mueve cada uno en una hora, según las 336 de antes.
- filtro, (C + 0,1) a la menos uno, con C lo que se movían juntos en esas horas.
- comunes, contratos por unos pocos: los movimientos que comparten.
- dinero, dólares al día en la última semana.

Mira los días de DESDE a HASTA, los dos incluidos: para operar en uno, los de antes. El resultado lo lee
`strategy_core::bolsa_abierta::Aprendido`. No lo escribe si sus medidas no son las de bolsa_abierta_ref.py, que son las que
comprueba el programa. De un contrato que cambió de unidad no aprende hasta dos días después. Regla:
PREREGISTRO_EL_PRECIO_DE_LA_ACCION_DE_VERDAD.md (Consejo, 26 dic 2026).
"""

import hashlib
import struct
import sys
from pathlib import Path

import bolsa_abierta_ref as ref
import numpy as np
import pandas as pd
from aprende_bolsa import corte, nota

DIA, MEDIDAS, PLAZOS = 1440, 28, (15, 60)
# De cada día basta una fila de cada ocho: las de un minuto y las del siguiente dicen casi lo mismo
PARTE = 0.12
ARBOLES = 250
COMO = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 1500,
    "lambda_l2": 10.0,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.6,
    "bagging_freq": 1,
    "verbose": -1,
}


def lleno(x):
    return pd.DataFrame(x.T).ffill().to_numpy(dtype="f8").T


def suma(x, n):
    """Lo de los n últimos minutos, en cada minuto."""
    acumula = np.c_[np.zeros((len(x), n)), np.cumsum(x, 1)]
    return acumula[:, n:] - acumula[:, :-n]


def memoria(z, queda):
    try:
        from scipy.signal import lfilter
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        # La misma recurrencia, para comprobar las medidas sólo con NumPy y pandas.
        y = np.empty_like(z)
        y[:, 0] = z[:, 0]
        for k in range(1, z.shape[1]):
            y[:, k] = z[:, k] + queda * y[:, k - 1]
        return y
    return lfilter([1], [1, -queda], z, axis=1)


def medidas(precio, indice, hueco, desvio, filtro, dinero, hora0, son):
    """Las veintiocho que mira el programa, al empezar cada minuto `son` del día. `hora0`, la de Nueva York a las 00:00 UTC.
    NaN en los que ya habían cambiado de unidad."""
    minuto, donde = (desvio / 60**0.5)[:, None], DIA + np.asarray(son) - 1
    p, i = np.log(lleno(precio)), np.log(indice.astype("f8"))
    (suyo, salta), (mueve, salta_indice) = (ref.cambia(np.c_[x[:, :1], x]) for x in (p, i))
    # Suyo::mira necesita un precio anterior a la última hora. Sin él no aporta nada al grupo.
    aislado = ~np.isfinite(p[:, donde - 60]) | np.maximum.accumulate(ref.desdobles(precio, indice), 1)[:, donde]
    otro = aislado | np.maximum.accumulate(salta | salta_indice, 1)[:, donde]
    suyo = np.nan_to_num(suyo)
    z = np.clip(np.nan_to_num(suyo / minuto), -30, 30)
    movido = [z[:, donde]]
    for mitad in (5, 15, 60, 240, 480):
        queda = 0.5 ** (1 / mitad)
        movido.append((memoria(z, queda) * (1 - queda**2) ** 0.5)[:, donde])
    largo = 1 << int(np.ceil(np.log2(2 * z.shape[1])))
    pesan = (1 + np.arange(ref.LARGA) / 5) ** -0.5
    vuelta = np.fft.rfft(z, largo) * np.fft.rfft(pesan[: z.shape[1]], largo)
    movido.append(np.fft.irfft(vuelta, largo)[:, donde] / (pesan**2).sum() ** 0.5)
    for x in movido:
        x[aislado] = 0
    ruido = [filtro @ x for x in movido]

    def corta(x):
        return np.clip(x / minuto, -40, 40)

    separa = p - i
    lejos = []
    for mitad in (10, 60, 240):
        media = pd.DataFrame(separa.T).ewm(halflife=mitad, min_periods=min(mitad, 30)).mean().to_numpy().T
        lejos.append(corta(separa - media)[:, donde])
    unos = np.ones((len(p), len(donde)))
    anda = suma(np.abs(np.nan_to_num(mueve)), 60) / (suma(np.abs(suyo), 60) + 1e-9)
    vivo = np.where(np.isfinite(i), np.clip(anda, 0, 3), np.nan)
    columnas = [
        *(-x for x in ruido[1:]),
        -movido[1],
        -movido[3],
        -ruido[0],
        ruido[0] - movido[0],
        ruido[1] - movido[1],
        hueco[:, son],
        hueco[:, son] / (minuto * 1e4),
        np.log10(dinero)[:, None] * unos,
        minuto * 1e4 * unos,
        suma(np.abs(z), 60)[:, donde] / 60,
        np.where(aislado, 0, suma(np.abs(z), 5)[:, donde]).mean(0) / 5 * unos,
        (hora0 + np.asarray(son) / 60) % 24 * unos,
        *(-x for x in lejos),
        -np.clip(separa[:, donde] * 1e4, -200, 200),
        *(corta(suma(np.nan_to_num(mueve), n) / n**0.5)[:, donde] for n in (1, 5, 15)),
        -corta(suyo - mueve)[:, donde],
        vivo[:, donde],
        -filtro @ np.where(otro, 0, np.nan_to_num(lejos[1])),
    ]
    x = np.stack(columnas, 2).astype("f4")
    x[otro] = np.nan
    return x


def comprueba():
    """En unos precios inventados, lo mismo que la referencia en el último minuto."""
    desvio, filtro = ref.reparto(ref.cerrada.inventa())
    precio, indice = ref.inventa()
    hueco, dinero = np.full((len(precio), DIA), 2.5), np.full(len(precio), 24e6)
    son = [precio.shape[1] - DIA]
    x = medidas(precio, indice, hueco, desvio, filtro, dinero, 20.0, son)[:, 0]
    lejos = np.abs(x - ref.medidas(precio, indice, hueco[:, 0], desvio, filtro, dinero, 21.0)).max(1)
    if np.isfinite(lejos).sum() != len(precio) - 1 or np.nanmax(lejos) > 1e-4:
        sys.exit("las medidas no son las del programa")


def lo_que_hizo(dia, plazo):
    """Lo que se movió cada uno en los `plazo` minutos siguientes, empezando quince segundos después de mirar, aparte de lo que
    comparten y en sus desviaciones."""
    z = np.full(dia["medio"].shape, np.nan)
    anda = np.log(lleno(dia["medio"])[:, plazo:-1] / lleno(dia["luego"])[:, : -plazo - 1])
    # Sólo para las etiquetas se excluye el intervalo que cruzó el cambio de unidad.
    confirma = ref.desdobles(dia["precio"], dia["indice"])
    salta = ~np.isfinite(anda) | (np.abs(anda) > ref.SALTO)
    for c, t in zip(*np.nonzero(confirma[:, DIA + ref.ESPERA :])):
        salta[c, max(0, t - plazo + 1) : t + 1] = True
    z[:, : -plazo - 1] = np.where(salta, 0, anda) / (dia["desvio"] / 60**0.5)[:, None]
    z = (z - dia["comunes"] @ (dia["comunes"].T @ z)) / plazo**0.5
    z[:, : -plazo - 1][salta] = np.nan
    return z


def filas(ruta, azar):
    dia = dict(np.load(ruta))
    hora0 = pd.Timestamp(ruta.stem, tz="UTC").tz_convert("America/New_York").hour
    entra = np.isfinite(dia["hueco"]) & (azar.random(dia["hueco"].shape) < PARTE)
    cuales = [dia[k] for k in ("precio", "indice", "hueco", "desvio", "filtro", "dinero")]
    x = medidas(*cuales, hora0, np.arange(DIA))
    entra &= np.isfinite(x[:, :, 0])
    return x[entra], np.stack([lo_que_hizo(dia, plazo)[entra] for plazo in PLAZOS], 1)


def escribe_bosque(modelo):
    arboles = modelo.dump_model()["tree_info"]
    o = struct.pack("<dI", 0.0, len(arboles))
    for arbol in arboles:
        nodos = []

        def baja(n, nodos=nodos):
            donde = len(nodos)
            nodos.append(None)
            if "split_feature" not in n:
                nodos[donde] = (255, 0, n["leaf_value"], 0, 0)
            else:
                hijos = baja(n["left_child"]), baja(n["right_child"])
                nodos[donde] = (n["split_feature"], corte(n["threshold"]), 0, *hijos)
            return donde

        baja(arbol["tree_structure"])
        o += struct.pack("<I", len(nodos)) + b"".join(struct.pack("<B3xffHH", *n) for n in nodos)
    return o


def main(carpeta, desde, hasta, salida):
    import lightgbm as lgb

    comprueba()
    rutas = [r for r in sorted(Path(carpeta).glob("*.npz")) if desde <= r.stem <= hasta]
    if not rutas or rutas[-1].stem != hasta:
        sys.exit("falta el día de HASTA")
    azar = np.random.default_rng(3)
    x, y = (np.concatenate(t) for t in zip(*(filas(r, azar) for r in rutas), strict=True))
    hasta_ms = int(np.datetime64(hasta, "ms").astype("i8")) + 86_400_000
    datos = b"BOLSA2\0\0" + struct.pack("<IQ", MEDIDAS, hasta_ms)
    unos = x[np.isfinite(x).all(1)][::997]
    for k in range(len(PLAZOS)):
        sirve = np.isfinite(y[:, k])
        modelo = lgb.train(COMO, lgb.Dataset(x[sirve], np.clip(y[sirve, k], -5, 5)), ARBOLES)
        suyo = escribe_bosque(modelo)
        # `nota` lee lo de los cierres, que lleva delante ocho bytes de más
        if np.abs(nota(bytes(20) + suyo, unos) - modelo.predict(unos)).max() > 1e-6:
            sys.exit("lo escrito no dice lo que dicen los árboles")
        datos += suyo
    Path(salida).write_bytes(datos)
    print(len(rutas), "días,", len(x), "filas,", hashlib.sha256(datos).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:5])
