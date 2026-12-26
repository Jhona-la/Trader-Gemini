"""Hace los archivos de los que aprende aprende_abierta.py, uno por día de entre semana, con lo que publica Binance.

    python3 scripts/dias_abierta.py CONTRATOS.json CARPETA DESDE HASTA

CONTRATOS.json es lo que responde /fapi/v1/exchangeInfo. Lo demás sale de data.binance.vision, donde cada día aparece al
siguiente: las velas de una hora de las dos semanas de antes, las de un minuto del contrato y de su índice, y las operaciones
de ese día, una a una. El día que ya está hecho no se repite. Lo que lleva cada archivo lo cuenta aprende_abierta.py.
"""

import io
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import bolsa_abierta_ref as ref
import numpy as np
import pandas as pd
from pandas.tseries import holiday as fiestas

DIA, MINUTO_MS = 1440, 60_000
ANTES, SEMANA, CON_DATO, DINERO = 336, 168, 120, 5e5
# Lo que tarda en llegar la primera orden: lo que se aprende empieza a contar entonces
TARDA_MS = 15_000


class Bolsa(fiestas.AbstractHolidayCalendar):
    """Los días que no abre Nueva York."""

    rules = (
        fiestas.Holiday("Año Nuevo", month=1, day=1, observance=fiestas.sunday_to_monday),
        fiestas.USMartinLutherKingJr,
        fiestas.USPresidentsDay,
        fiestas.GoodFriday,
        fiestas.USMemorialDay,
        fiestas.Holiday("Liberación", month=6, day=19, observance=fiestas.nearest_workday),
        fiestas.Holiday("Independencia", month=7, day=4, observance=fiestas.nearest_workday),
        fiestas.USLaborDay,
        fiestas.USThanksgivingDay,
        fiestas.Holiday("Navidad", month=12, day=25, observance=fiestas.nearest_workday),
    )


def abierta(dia):
    """En cada hora UTC del día, si la bolsa está abierta. Su día empieza a las ocho de la tarde de la víspera."""
    horas = pd.date_range(dia, periods=24, freq="h", tz="UTC").tz_convert("America/New_York").tz_localize(None)
    suyo = (horas + pd.Timedelta(hours=4)).normalize()
    return (suyo.dayofweek < 5) & ~suyo.isin(Bolsa().holidays(suyo[0], suyo[-1]))


def comprueba():
    """Cuántas horas UTC abre unos cuantos días que se saben, con fiestas y con los dos horarios."""
    abren = {"2026-09-14": 24, "2026-11-02": 23, "2026-11-26": 1, "2026-12-25": 1, "2026-04-03": 0, "2026-07-03": 0}
    for dia, horas in abren.items():
        if abierta(pd.Timestamp(dia)).sum() != horas:
            sys.exit(f"el calendario de la bolsa no es el del programa: {dia}")


def trae(clase, simbolo, dia, columnas, vela=None):
    """Las columnas que se piden de un archivo de Binance, o `None` si ese día no lo hay."""
    carpeta, nombre = (f"{simbolo}/{vela}", vela) if vela else (simbolo, clase)
    ruta = f"https://data.binance.vision/data/futures/um/daily/{clase}/{carpeta}/{simbolo}-{nombre}-{dia:%Y-%m-%d}.zip"
    for intento in range(6):
        try:
            with urlopen(ruta, timeout=60) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
                x = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=columnas, low_memory=False)[columnas]
            return x if str(x.iloc[0, 0])[:1].isdigit() else x.iloc[1:]
        except HTTPError as e:
            if e.code == 404:
                return None
        except (URLError, TimeoutError, ConnectionError, zipfile.BadZipFile):
            pass
        time.sleep(1 + intento)
    sys.exit(f"no llega {ruta}")


def en_rejilla(x, desde_ms, cada_ms, n):
    """Lo que trae cada vela en su sitio. NaN donde no la hay."""
    salida = np.full((x.shape[1] - 1, n), np.nan) if x is not None else np.full((2, n), np.nan)
    if x is not None:
        x = x.to_numpy("f8")
        salida[:, ((x[:, 0] - desde_ms) // cada_ms).astype(int)] = x[:, 1:].T
    return salida


@cache
def horas_de(simbolo, dia):
    return en_rejilla(trae("klines", simbolo, dia, [0, 4, 7], "1h"), dia.value // 10**6, 60 * MINUTO_MS, 24)


# Con los de dos días basta
@lru_cache(2048)
def minutos_de(clase, simbolo, dia):
    return en_rejilla(trae(clase, simbolo, dia, [0, 4], "1m"), dia.value // 10**6, MINUTO_MS, DIA)[0].astype("f4")


def cuentan(cierre, dinero):
    """Los que cuentan, como en `Dentro::mira`: cuáles, lo que se mueven en una hora, su dinero y sus cambios."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.diff(np.log(cierre), axis=1)
        r[np.abs(r) > ref.SALTO] = np.nan
    mueve = np.nansum(dinero[:, -SEMANA:], 1) / 7
    lleno = np.nan_to_num(r)
    desvio = lleno.std(1)
    sirve = np.isfinite(r[:, -1]) & (np.isfinite(r).sum(1) >= CON_DATO) & (desvio > 2e-4) & (mueve >= DINERO)
    z = (lleno - lleno.mean(1, keepdims=True))[sirve] / desvio[sirve, None]
    return np.flatnonzero(sirve), desvio[sirve], mueve[sirve], z


def juntos(z):
    """Lo que lleva lo que se ha movido cada uno a lo suyo solo, y los movimientos que comparten: los que pasan de lo que sale
    por casualidad."""
    n = len(z)
    c = z @ z.T / ANTES
    fuerza, mueven = np.linalg.eigh(c)
    son = int((fuerza > (1 + (n / ANTES) ** 0.5) ** 2).sum())
    return np.linalg.inv(c + ref.SUELO * np.eye(n)), mueven[:, -max(1, min(son, n // 3)) :]


def libro(pide):
    """Lo último vendido y lo último comprado cruzando, y lo último, al empezar cada minuto y un poco después."""
    simbolo, dia = pide
    cuando = dia.value // 10**6 + np.arange(DIA) * MINUTO_MS + np.array([[0], [TARDA_MS]])
    x = trae("aggTrades", simbolo, dia, [5, 1, 6])
    if x is None:
        return np.full((3, *cuando.shape), np.nan)
    hora, precio = x[5].to_numpy("i8"), x[1].to_numpy("f8")
    vende = x[6].astype(str).str.lower().to_numpy() == "true"
    orden = np.argsort(hora, kind="stable")

    def ultimo(cuales):
        suyos = orden[cuales[orden]]
        i = np.searchsorted(hora[suyos], cuando)
        return np.where(i > 0, np.r_[np.nan, precio[suyos]][i], np.nan)

    return np.stack([ultimo(vende), ultimo(~vende), ultimo(np.ones(len(hora), bool))])


def un_dia(dia, contratos, hilos, procesos):
    vispera = dia - pd.Timedelta(days=1)
    antes = [dia - pd.Timedelta(days=k) for k in range(ANTES // 24 + 1, 0, -1)]
    horas = np.concatenate([list(hilos.map(lambda s, d=d: horas_de(s, d), contratos)) for d in antes], 2)
    cuales, desvio, dinero, z = cuentan(*(horas[:, j, -ANTES - 1 :] for j in (0, 1)))
    son = [contratos[i] for i in cuales]
    filtro, comunes = juntos(z)

    def dos(clase):
        return np.concatenate([list(hilos.map(lambda s, d=d: minutos_de(clase, s, d), son)) for d in (vispera, dia)], 1)

    compra, venta, ultimo = np.stack(list(procesos.map(libro, [(s, dia) for s in son])), 1)
    bien = venta > compra
    medio = np.where(bien, (compra + venta) / 2, ultimo)
    vale = bien[:, 0] & np.repeat(abierta(dia), 60)
    return {
        "contratos": np.array(son),
        "precio": dos("klines"),
        "indice": dos("indexPriceKlines"),
        "hueco": np.where(vale, (venta - compra)[:, 0] / 2 / medio[:, 0] * 1e4, np.nan).astype("f4"),
        "medio": medio[:, 0].astype("f4"),
        "luego": medio[:, 1].astype("f4"),
        "desvio": desvio,
        "filtro": filtro,
        "comunes": comunes,
        "dinero": dinero,
    }


def main(contratos, carpeta, desde, hasta):
    comprueba()
    info = json.loads(Path(contratos).read_text(encoding="utf-8-sig"))
    de_bolsa = [s for s in info["symbols"] if s["contractType"] == "TRADIFI_PERPETUAL" and s["quoteAsset"] == "USDT"]
    with ThreadPoolExecutor(16) as hilos, ProcessPoolExecutor(2) as procesos:
        for dia in pd.date_range(desde, hasta):
            ruta = Path(carpeta) / f"{dia:%Y-%m-%d}.npz"
            # Los que casi no abren no enseñan nada
            if ruta.exists() or abierta(dia).sum() < 20:
                continue
            hay = [s["symbol"] for s in de_bolsa if s["onboardDate"] < dia.value // 10**6]
            datos = un_dia(dia, hay, hilos, procesos)
            # Con otro nombre hasta que está entero: el que está no se repite
            np.savez_compressed(ruta.with_suffix(".tmp.npz"), **datos)
            ruta.with_suffix(".tmp.npz").replace(ruta)
            print(f"{dia:%Y-%m-%d}", len(datos["contratos"]), "contratos", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
