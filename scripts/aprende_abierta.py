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
Con --sitio en ambos guiones, orden, cruce y el 30 % de los dólares por lado, mínimo, máximo y punto medio.
La primera semana sólo enseña. Las siguientes guardan en notas/ lo previsto con los días anteriores.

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


def lee_dia(ruta):
    dia = dict(np.load(ruta))
    hora0 = pd.Timestamp(ruta.stem, tz="UTC").tz_convert("America/New_York").hour
    cuales = [dia[k] for k in ("precio", "indice", "hueco", "desvio", "filtro", "dinero")]
    x = medidas(*cuales, hora0, np.arange(DIA))
    return dia, x, hora0


def filas(ruta, azar):
    dia, x, _ = lee_dia(ruta)
    entra = np.isfinite(dia["hueco"]) & (azar.random(dia["hueco"].shape) < PARTE)
    entra &= np.isfinite(x[:, :, 0])
    return x[entra], np.stack([lo_que_hizo(dia, plazo)[entra] for plazo in PLAZOS], 1)


def cuarto(dia):
    """De la orden a k+15. Sólo se descuenta lo común a partir de k+1."""
    # Sólo en la etiqueta: antes del primer trato el estudio usa el primer medio.
    m = np.log(pd.DataFrame(dia["punto"].T).bfill().to_numpy(dtype="f8").T)
    escala = (dia["desvio"].astype("f4") / 60**0.5 * 1e4).astype("f8")[:, None]
    u, orden, fin = dia["comunes"], dia["orden"], m[:, 1:-15]
    z = np.nan_to_num((m[:, 15:-1] - fin) * 1e4 / escala)
    aparte = z - u @ np.einsum("ij,ik->jk", u, z)
    y = np.full(orden.shape, np.nan, "f4")
    for l, signo in enumerate((1, -1)):
        propio = (fin - np.log(orden[:, :-15, l])) * 1e4 / escala
        y[:, :-15, l] = signo * (aparte + propio) / 15**0.5
    return y


def del_lado(x, i, k, signo):
    filas = x[i, k]
    filas[:, np.r_[0:11, 18:26, 27]] *= signo[:, None]  # Complemento de SIN_LADO.
    return filas


def llenas(dia, x, azar):
    y, v = cuarto(dia), dia["dolares"]
    vale = np.isfinite(dia["hueco"]) & np.isfinite(x[:, :, 0])
    i, k, l = np.nonzero(vale[:, :, None] & (v >= 5) & np.isfinite(y) & (azar.random(v.shape) < .5))
    filas = del_lado(x, i, k, 1 - 2 * l).astype("f2")
    return filas, y[i, k, l].clip(-5, 5), np.minimum(1, v[i, k, l] / 50)


def salidas(dia, corta, larga, hora0):
    """Una orden por nota de entrada. Las que no se llenan conservan NaN."""
    minuto = np.arange(DIA)
    hora = (hora0 + minuto // 60) % 24
    fuera = ((9 <= hora) & (hora < 16)) | (dia["dinero"][:, None] >= 5e7)
    medio = dia["punto"].astype("f8")
    salto = np.abs(np.log(medio[:, 60:-1] / medio[:, :-61])) > 7 * dia["desvio"][:, None]
    noticia = suma(np.pad(salto, ((0, 0), (60, 0))), 360) > 0
    puntos = np.where(noticia, 0, np.nan_to_num(corta + larga))
    puntos[fuera] = puntos[fuera].clip(-6.005, 6.005)
    bien = np.isfinite(dia["hueco"])
    i, k = np.nonzero(bien & (np.abs(puntos) > 6.01) & (minuto < 1380))
    signo = np.sign(puntos[i, k]).astype("f8")
    v = dia["dolares_salida"][i, k, (signo < 0).astype(int)]
    gana, tarda = np.full((2, len(i)), np.nan, "f4")
    for f in np.flatnonzero(v > 0):
        c, inicio, s = i[f], k[f], signo[f]
        entrada = dia["orden"][c, inicio, int(s < 0)]
        extremo = dia["maximo" if s > 0 else "minimo"]
        desde = DIA
        for j in range(inicio + 1, DIA):
            a, b = medio[c, j:j + 2]
            if np.isnan(a + b):
                continue
            favor = puntos[c, j] * s
            sale = j >= 1380 or favor < -6 or (j - inicio >= 60 and favor < 0)
            desde = min(desde, j) if sale else DIA
            cruza = sale and (j - desde >= 30 or j >= DIA - 5)
            if cruza:
                precio = float(dia["cruce"][c, j, int(s < 0)])
                if np.isnan(precio) and j == DIA - 1:
                    precio = a * (1 - s * 5e-4)
            else:
                precio = dia["orden"][c, j, int(s > 0)]
                if not sale:
                    objetivo = a * (1 + s * (2 * max(favor, 0) + 10) * 1e-4)
                    precio = s * max(s * objetivo, s * precio)
                if not (bien[c, j] and s * extremo[c, j] > s * precio * (1 + s * 1e-7)):
                    continue
            if np.isfinite(precio):
                gana[f], tarda[f] = s * (precio / entrada - 1) * 1e4 - 4 * cruza, j - inicio
                break
    return i, k, signo, v, gana, tarda


def hasta_salir(dia, x, corta, larga, hora0):
    i, k, s, v, g, _ = salidas(dia, corta, larga, hora0)
    vale = (v >= 5) & np.isfinite(g) & np.isfinite(x[i, k, 0])
    a, b = corta[i, k], larga[i, k]
    filas = np.c_[del_lado(x, i, k, s), abs(a + b), s * a, s * b].astype("f4")
    return filas[vale], g[vale].clip(-150, 150), np.minimum(1, v[vale] / 50)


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


def plazos(x, y, sitio=True):
    import lightgbm as lgb
    for k in range(len(PLAZOS)):
        sirve = np.isfinite(y[:, k])
        datos = lgb.Dataset(x[sirve], np.clip(y[sirve, k], -5, 5))
        yield lgb.train(dict(COMO, num_threads=2) if sitio else COMO, datos, ARBOLES)


def por_semanas(rutas, x, y, fines):
    carpeta = rutas[0].parent / "notas"
    carpeta.mkdir(exist_ok=True)
    azar, semana, terceros, cuartos = np.random.default_rng(5), None, [], []
    for j, ruta in enumerate(rutas):
        fecha = pd.Timestamp(ruta.stem)
        if fecha.isocalendar()[:2] != semana:
            semana, antes, modelos = fecha.isocalendar()[:2], j, None
        dia, medidas_dia, hora0 = lee_dia(ruta)
        terceros.append(llenas(dia, medidas_dia, azar))
        if not antes:
            continue
        hasta = pd.Timestamp(rutas[antes - 1].stem).value // 10**6 + 86_400_000
        destino = carpeta / ruta.name
        if hasta > fecha.value // 10**6:
            raise ValueError(f"hasta posterior al comienzo de {ruta.stem}")
        if not destino.exists():
            if modelos is None:
                fin = fines[antes - 1]
                modelos = list(plazos(x[:fin], y[:fin]))
            escala = (dia["desvio"] / 60**0.5 * 1e4)[:, None]
            notas = [(m.predict(medidas_dia.reshape(-1, MEDIDAS), num_threads=2).reshape(-1, DIA)
                      * escala * p**0.5).astype("f4") for m, p in zip(modelos, PLAZOS, strict=True)]
            temporal = destino.with_suffix(".tmp.npz")
            np.savez_compressed(temporal, contratos=dia["contratos"], hasta=hasta, cuarto=notas[0], hora=notas[1])
            temporal.replace(destino)
        with np.load(destino) as n:
            if n["hasta"] != hasta or not np.array_equal(n["contratos"], dia["contratos"]):
                raise ValueError(f"hasta o contratos incorrectos en {destino}")
            cuartos.append(hasta_salir(dia, medidas_dia, n["cuarto"], n["hora"], hora0))
    return terceros, cuartos


def main(carpeta, desde, hasta, salida, sitio=False):
    import lightgbm as lgb

    comprueba()
    rutas = [r for r in sorted(Path(carpeta).glob("*.npz")) if desde <= r.stem <= hasta]
    if not rutas or rutas[-1].stem != hasta:
        sys.exit("falta el día de HASTA")
    azar = np.random.default_rng(3)
    bloques = [filas(r, azar) for r in rutas]
    fines = np.cumsum([len(b[0]) for b in bloques])
    x, y = (np.concatenate(t) for t in zip(*bloques, strict=True))
    del bloques
    hasta_ms = int(np.datetime64(hasta, "ms").astype("i8")) + 86_400_000
    datos = (b"BOLSA3\0\0" if sitio else b"BOLSA2\0\0") + struct.pack("<IQ", MEDIDAS, hasta_ms)
    unos = x[np.isfinite(x).all(1)][::997]
    modelos = [(m, unos.copy()) for m in plazos(x, y, sitio)]
    if sitio:
        class Bloque(lgb.Sequence):
            """Ampliar a dobles sólo las filas que pide LightGBM, no los cinco meses."""
            def __init__(self, filas):
                self.filas = filas
            def __len__(self):
                return len(self.filas)
            def __getitem__(self, i):
                return self.filas[i].astype("f8", order="C")

        del unos
        lotes = por_semanas(rutas, x, y, fines)
        del x, y
        for lote, rondas, hojas, minimo in zip(lotes, (250, 200), (31, 15), (1500, 400)):
            if not any(len(b[0]) for b in lote):
                sys.exit("faltan órdenes con etiqueta para aprender el sitio")
            matrices, etiquetas, pesos = zip(*(b for b in lote if len(b[0])))
            muestra = np.concatenate([z[np.isfinite(z).all(1)][::997].copy() for z in matrices]).astype("f4")
            parametros = dict(COMO, num_threads=2, force_col_wise=True, num_leaves=hojas, min_data_in_leaf=minimo)
            conjunto = lgb.Dataset([Bloque(z) for z in matrices], np.concatenate(etiquetas), weight=np.concatenate(pesos))
            modelos.append((lgb.train(parametros, conjunto, rondas), muestra))
    for modelo, unos in modelos:
        suyo = escribe_bosque(modelo)
        # `nota` lee lo de los cierres, que lleva delante ocho bytes de más
        relativo = np.finfo("f4").eps if unos.shape[1] > MEDIDAS else 0
        if not len(unos) or not np.allclose(nota(bytes(20) + suyo, unos), modelo.predict(unos), atol=1e-6, rtol=relativo):
            sys.exit("lo escrito no dice lo que dicen los árboles")
        datos += suyo
    Path(salida).write_bytes(datos)
    print(len(rutas), "días,", fines[-1], "filas,", hashlib.sha256(datos).hexdigest())


if __name__ == "__main__":
    main(*(a for a in sys.argv[1:] if a != "--sitio"), sitio="--sitio" in sys.argv)
