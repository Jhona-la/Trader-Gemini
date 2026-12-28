"""Hace los archivos del cierre de la bolsa que toca, con lo que publica Binance: de ellos aprende aprende_bolsa.py, y con ellos
lo repite `repasa_cierre`.

    python3 scripts/cierres_bolsa.py CONTRATOS.json CARPETA ULTIMO [OTRA_VEZ]

Busca el primer cierre después de ULTIMO, lo hace y dice cuál es: AAAAMMDD, el día en que empieza en hora universal. Si no hay
ninguno, o Binance no ha publicado todavía su último día, no dice nada. Lo demás sale de data.binance.vision. OTRA_VEZ es un
cierre ya repasado del que hacen falta otra vez los tratos.

CONTRATOS.json es lo que responde /fapi/v1/exchangeInfo. Si no está, o es de hace más de un día, se pide.

- AAAAMMDD.npz, de cada cierre que falte hasta ése. Lo que lleva lo cuenta aprende_bolsa.py.
- AAAAMMDD.pagos, la financiación por contrato hasta el final de la salida: a los cuántos milisegundos del cierre, el tipo y el
  precio de marca, o null si Binance no lo dice.
- AAAAMMDD.tratos, sólo del que toca: lo que se negoció de cada contrato que cuenta, desde que cierra la bolsa hasta una hora
  después de que vuelva. Números seguidos, sin huecos: b"TRATOS1\\0", cuándo cierra en milisegundos (u64), las horas que dura
  (u32) y cuántos contratos (u32). De cada uno, su nombre en 32 letras, el cierre de las 337 horas de antes y su dinero (f64),
  con cuántos decimales van sus precios (u32), cuántas operaciones (u32) y cada una: milisegundos desde que cerró (u32), precio
  sin la coma (u32) y dólares (f32), con signo menos si vendió el que cruzó.
"""

import json
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import dias_abierta as dias
import numpy as np
import pandas as pd
import pagos_bolsa

HORA_MS, MINUTO_MS, DIA_MS = 3_600_000, 60_000, 86_400_000
# El primer cierre del que se aprende
DESDE = pd.Timestamp("2026-08-01")
# Un día acaba de publicarse a las nueve de la mañana del siguiente
PUBLICA = pd.Timedelta(hours=33)
# Al que cuenta y no tiene operaciones se le espera este rato, por si están al caer
ESPERA = pd.Timedelta(days=3)
OPERACION = np.dtype([("ms", "<u4"), ("precio", "<u4"), ("dolares", "<f4")])


def contratos_de(ruta):
    """Los contratos de Binance, como están hoy. Sin red, como estaban."""

    def lee():
        return json.loads(ruta.read_text(encoding="utf-8-sig"))["symbols"]

    try:
        info, es_de = lee(), ruta.stat().st_mtime
    except (OSError, ValueError, LookupError):
        info, es_de = None, 0
    if time.time() - es_de > 86_400:
        try:
            with urlopen("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=60) as r:
                datos = r.read()
            json.loads(datos)["symbols"][0]["contractType"]
            escribe(ruta, lambda f: f.write_bytes(datos))
            info = lee()
        except (OSError, ValueError, LookupError) as e:
            if info is None:
                sys.exit(f"no llegan los contratos de Binance: {e}")
    return [s for s in info if s["contractType"] == "TRADIFI_PERPETUAL" and s["quoteAsset"] == "USDT"]


def escribe(ruta, como):
    """Con otro nombre hasta que está entero."""
    otra = ruta.with_name("nuevo_" + ruta.name)
    como(otra)
    otra.replace(ruta)


def junta(ruta, trozos):
    with ruta.open("wb") as f:
        f.writelines(trozos)


def cierres(ahora):
    """Cuándo cierra y cuándo vuelve la bolsa, en cada cierre que ya está publicado."""
    horas = pd.date_range(DESDE - pd.Timedelta(days=1), ahora.normalize(), freq="D")
    abierta = np.concatenate([dias.abierta(d) for d in horas]).astype(int)
    cambia = horas[0] + pd.to_timedelta(np.flatnonzero(np.diff(abierta)) + 1, unit="h")
    # El último día que hace falta es el de la hora que se tarda en salir
    return [(a, z) for a, z in zip(cambia[::2], cambia[1::2]) if ahora >= z.normalize() + PUBLICA]


def tratos_de(simbolo, empieza, dura):
    """Lo que se negoció en el cierre y en la hora de después: con cuántos decimales van los precios, las operaciones y lo
    último de cada minuto. `None` si falta algún día."""
    trozos = []
    for dia in pd.date_range(empieza.normalize(), empieza + pd.Timedelta(minutes=dura + 59), freq="D"):
        x = dias.trae("aggTrades", simbolo, dia, [5, 1, 2, 6])
        if x is None:
            return None
        ms = x[5].to_numpy("i8") - empieza.value // 10**6
        dentro = (ms >= 0) & (ms < (dura + 60) * MINUTO_MS)
        vende = x[6].astype(str).str.lower().to_numpy() == "true"
        precio = x[1].to_numpy("f8")
        trozos.append(np.stack([ms, precio, np.where(vende, -1, 1) * precio * x[2].to_numpy("f8")])[:, dentro])
    ms, precio, dolares = np.concatenate(trozos, 1)
    orden = np.argsort(ms, kind="stable")
    decimales = 0
    while decimales < 9 and np.abs(precio * 10**decimales - np.round(precio * 10**decimales)).max(initial=0) > 1e-5:
        decimales += 1
    entero = np.round(precio * 10**decimales)
    if entero.max(initial=0) >= 2**32:
        sys.exit(f"{simbolo}: un precio que no cabe")
    filas = np.empty(len(ms), OPERACION)
    filas["ms"], filas["precio"], filas["dolares"] = ms[orden], entero[orden], dolares[orden]
    minutos = np.full(dura + 60, np.nan)
    minutos[filas["ms"] // MINUTO_MS] = precio[orden]
    return decimales, filas, minutos


def un_cierre(empieza, vuelve, contratos, hilos, espera):
    """Lo que lleva cada archivo: con qué se aprende, y a trozos lo que se repite. `None` si hay que esperar a que se publique
    algo; pasada la espera, el contrato al que le falta un día se queda fuera. Nada, si se quedan fuera todos."""
    desde = (empieza - pd.Timedelta(hours=dias.ANTES + 1)).normalize()
    vispera = pd.date_range(desde, empieza - pd.Timedelta(hours=1), freq="D")
    horas = np.concatenate([list(hilos.map(lambda s, d=d: dias.horas_de(s, d), contratos)) for d in vispera], 2)
    acaba = int((empieza - desde) / pd.Timedelta(hours=1))
    cierre, dinero = horas[:, :, acaba - dias.ANTES - 1 : acaba].swapaxes(0, 1)
    cuales, desvio, mueve, z = dias.cuentan(cierre, dinero)
    son, dura = [contratos[i] for i in cuales], int((vuelve - empieza) / pd.Timedelta(minutes=1))
    hizo = list(hilos.map(lambda s: tratos_de(s, empieza, dura), son))
    if espera and any(x is None for x in hizo):
        return None
    # Pasada la espera, el que no tiene algún día no entra: no saber qué hizo no es que se quedara quieto
    hay = [x is not None for x in hizo]
    cuales, desvio, mueve, z = cuales[hay], desvio[hay], mueve[hay], z[hay]
    son, hizo = [contratos[i] for i in cuales], [x for x in hizo if x]
    if not hizo:
        return ()
    cierra = np.int64(empieza.value // 10**6)
    aprende = {
        # Lo último antes de cerrar y, después, lo último de cada minuto
        "precio": np.c_[cierre[cuales, -1], np.stack([minutos for _, _, minutos in hizo])],
        "desvio": desvio,
        "filtro": np.linalg.inv(z @ z.T / dias.ANTES + np.eye(len(son))),
        "dinero": mueve,
        "empieza": cierra,
    }
    repite = [b"TRATOS1\0" + struct.pack("<QII", cierra, dura // 60, len(son))]
    for i, simbolo, (decimales, filas, _) in zip(cuales, son, hizo):
        velas = np.stack([cierre[i], dinero[i]]).astype("<f8")
        repite += [simbolo.encode().ljust(32, b"\0"), velas, struct.pack("<II", decimales, len(filas)), filas]
    return aprende, repite


def main(contratos, carpeta, ultimo, otra_vez=""):
    dias.comprueba()
    contratos, carpeta = contratos_de(Path(contratos)), Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ahora = pd.Timestamp.now("UTC").tz_localize(None)
    pendientes, listo = [], None
    with ThreadPoolExecutor(16) as hilos:
        for empieza, vuelve in cierres(ahora):
            dia = f"{empieza:%Y%m%d}"
            npz, repite, toca = carpeta / f"{dia}.npz", carpeta / f"{dia}.tratos", dia > ultimo
            # De un cierre ya repasado no quedan los tratos. Vuelven para contar lo que se pagó en él
            vuelven = dia == otra_vez
            if not npz.exists() or (toca or vuelven) and not repite.exists():
                hay = [s["symbol"] for s in contratos if s["onboardDate"] < empieza.value // 10**6]
                espera = ahora < vuelve.normalize() + PUBLICA + ESPERA
                hechos = un_cierre(empieza, vuelve, hay, hilos, espera)
                if hechos is None:
                    break
                if not hechos:
                    print(f"{dia}: ningún contrato tiene todos sus días, los cierres de después no esperan", file=sys.stderr)
                    continue
                if toca or vuelven:
                    escribe(repite, lambda f, trozos=hechos[1]: junta(f, trozos))
                if toca or not npz.exists():
                    escribe(npz, lambda f, datos=hechos[0]: np.savez_compressed(f, **datos))
            pagos = carpeta / f"{dia}.pagos"
            if not pagos.exists():
                pendientes.append((pagos, empieza.value // 10**6, vuelve.value // 10**6 + HORA_MS))
            if toca:
                listo = dia
                break
    # Primero el que se va a repasar, después los que ya se hicieron sin financiación.
    if not pagos_bolsa.completa(reversed(pendientes), urlopen, escribe):
        # Saliendo sin decirlo, quien nos llama volvía a preguntar en el acto, y al que no espera Binance le cierra la puerta
        sys.exit("Binance pide que se espere: hasta la próxima vez no se le pregunta nada más")
    if listo:
        print(listo)


if __name__ == "__main__":
    main(*sys.argv[1:5])
