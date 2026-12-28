"""python ticks_a_simula.py GRABACION CARPETA_DIA HORA_UTC_MS HORAS

Lee sólo medias horas cerradas y respeta el orden de monedas.txt. Conserva
libro/HORA.bin (5 columnas) e indice/HORA.bin. La foto del segundo u usa t < u.
cola/HORA.zip contiene cola.bin, little endian: COL1, u32 de contratos y 3600
bytes (1 permite operar). Siguen filas <IHH4d> por ms desde el inicio de la hora,
contrato desde cero, clase, precio y cantidad, precio y cantidad de venta.
Clase 2 = libro. 3 = a ese ms ya han llegado todos los índices de la foto siguiente. En tratos 0 compra y 1 venta agresora, con los dos últimos
campos a cero. Sumar 4 a la clase marca un lote tardío, que se guarda sin ejecutarlo.
"""
from array import array
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import re
import struct
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

HORA = 3_600_000
FILA = struct.Struct("<IHH4d")
MILISEGUNDO = struct.Struct("<I")
NOMBRE = re.compile(r"(libros|indice|tratos)_(\d{8}_\d{4})(?:_(\d+))?\.csv\.gz")


def archivos(raiz):
    ahora = int(time.time() * 1000)
    for ruta in raiz.glob("*.csv.gz"):
        m = NOMBRE.fullmatch(ruta.name)
        if m:
            fecha = datetime.strptime(m[2], "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
            tramo = int(fecha.timestamp()) * 1000
            if tramo + HORA // 2 <= ahora:
                yield tramo, int(m[3] or 0), m[1], ruta


def pulsos(rutas, clase, inicio):
    """El * siguiente resume el retraso de lo recibido desde el * anterior."""
    previo = None
    for tramo, reinicio, tipo, ruta in rutas:
        if tipo != clase or not inicio - 2 * HORA <= tramo <= inicio + HORA:
            continue
        # Para el libro e índice basta el tramo anterior, que incluye una foto.
        if clase != "tratos" and tramo < inicio - HORA // 2:
            continue
        fotos = []
        with gzip.open(ruta) as f:
            for linea in f:
                t, s, *v = linea.rstrip().split(b";")
                t = int(t)
                if s == b"*":
                    sigue = previo is not None and t // 1000 == previo[0] // 1000 + 1
                    if previo is not None:
                        yield (*previo, int(v[1]))
                    # Al rotar se vuelcan otra vez los últimos libros con su T original.
                    if fotos is not None and sigue and not reinicio:
                        fotos = []
                    previo = t, fotos or [], []
                    fotos = None
                    if t >= inicio + HORA + 3000 and clase != "tratos":
                        return
                elif fotos is not None:
                    fotos.append((t, s, v))
                else:
                    previo[2].append((t, s, v))
    if previo is not None:
        yield (*previo, 0)


def aviso(abiertas, ruta):
    (abiertas.add if ruta.endswith(b"-") else abiertas.discard)(ruta[:-1])


def cortes_previos(rutas, desde):
    # El grabador repite los avisos en las tres series. Basta leerlos en la más corta.
    abiertas = set()
    for tramo, _, clase, ruta in rutas:
        if tramo >= desde:
            break
        if clase == "tratos":
            with gzip.open(ruta) as f:
                for linea in f:
                    if b";!;" in linea:
                        aviso(abiertas, linea.rstrip().split(b";")[2])
    return abiertas


def lee(rutas, clase, inicio, malos, abiertas):
    marcas = set()
    for ms, fotos, filas, retraso in pulsos(rutas, clase, inicio):
        seg = (ms - inicio) // 1000
        if 0 <= seg < 3600:
            marcas.add(seg)
        if abiertas or retraso > 2000:
            malos.add(seg)
        for t, s, v in fotos:
            # La foto REST sólo se conoce al arrancar, aunque su T sea anterior. Un trato de entonces ya no llena a nadie.
            yield t, s, v, max(ms, t), clase == "tratos"
        for t, s, v in filas:
            if s == b"!":
                if t < inicio + HORA:
                    malos.add((t - inicio) // 1000)
                    aviso(abiertas, v[0])
            else:
                yield t, s, v, t, retraso > 2000
    malos.update(set(range(3600)) - marcas)


def hora(rutas, monedas, inicio, abiertas):
    n = len(monedas)
    tam = 3600 * n
    libro = array("f", [math.nan]) * (5 * tam)
    indice = array("f", [math.nan]) * tam
    sucesos = [[] for _ in range(3600)]
    previos = {}
    llegan = {}
    malos = set()
    cantidad = 0
    for clase in ("tratos", "libros", "indice"):
        ultimo = array("q", [-1]) * tam
        cortes = abiertas if clase == "tratos" else set()
        for t, s, v, visto, tarde in lee(rutas, clase, inicio, malos, cortes):
            j = monedas.get(s)
            if j is None or t >= inicio + HORA:
                continue
            k = (t - inicio) // 1000 + 1
            # El límite anterior de dos horas sólo rige para las fotos por segundo.
            i = max(k, 0) * n + j if t >= inicio - 2 * HORA else tam
            actualiza = i < tam and t >= ultimo[i]
            ms = visto - inicio
            if clase == "indice":
                # Binance los manda todos juntos, una vez por segundo: basta saber cuándo.
                if 0 <= ms < HORA and not tarde:
                    llegan[ms // 1000] = max(ms, llegan.get(ms // 1000, 0))
                if actualiza:
                    indice[i] = float(v[0])
            elif clase == "libros":
                b, qb, a, qa = map(float, v)
                if actualiza:
                    libro[5*i], libro[5*i+1] = b, a
                if ms < 0:
                    if not tarde and (j not in previos or ms >= previos[j][0]):
                        previos[j] = (ms, b, qb, a, qa)
                elif ms < HORA:
                    sucesos[ms // 1000].append(FILA.pack(ms, j, 2 + 4*tarde, b, qb, a, qa))
            else:
                p, q, venta = float(v[0]), float(v[1]), int(v[2])
                if venta not in (0, 1) or not (0 < q < math.inf and 0 < p < math.inf):
                    raise ValueError((t, s, v))
                if actualiza:
                    libro[5*i+2] = p
                if 0 <= k < 3600:
                    libro[5*i+3] = min(p, libro[5*i+3])
                    libro[5*i+4] = max(p, libro[5*i+4])
                if 0 <= ms < HORA:
                    sucesos[ms // 1000].append(FILA.pack(ms, j, venta + 4*tarde, p, q, 0, 0))
                    cantidad += 1
            if actualiza:
                ultimo[i] = t
        # Continuar la última observación. Los extremos no se arrastran.
        for i in range(n, tam):
            if ultimo[i] < 0:
                if clase == "indice":
                    indice[i] = indice[i-n]
                elif clase == "libros":
                    libro[5*i] = libro[5*(i-n)]
                    libro[5*i+1] = libro[5*(i-n)+1]
                else:
                    libro[5*i+2] = libro[5*(i-n)+2]
    for k in range(0, len(libro), 5):
        if math.isnan(libro[k+2]):
            libro[k+2] = (libro[k] + libro[k+1]) / 2
    for segundo, ms in llegan.items():
        sucesos[segundo].append(FILA.pack(ms, 0, 3, 0, 0, 0, 0))
    # Una hora también se puede empezar a leer sin haber abierto la anterior.
    sucesos[0][:0] = [FILA.pack(0, j, 2, *valores[1:]) for j, valores in previos.items()]
    bien = bytes(s not in malos for s in range(3600))
    return libro, indice, sucesos, bien, cantidad


def convierte(grabacion, destino, inicio, horas):
    if inicio % HORA or horas < 1:
        raise ValueError("Se requiere una hora UTC exacta en ms y un número positivo de horas")
    nombres = (destino / "monedas.txt").read_text(encoding="utf-8-sig").split()
    monedas = {s.encode(): j for j, s in enumerate(nombres)}
    if not monedas or len(monedas) != len(nombres) or len(monedas) > 65536:
        raise ValueError("monedas.txt vacío, repetido o demasiado grande")
    rutas = sorted(archivos(grabacion))
    if not rutas:
        raise ValueError("No hay tramos cerrados")
    eje = destino / "eje.json"
    if eje.exists() and json.loads(eje.read_text(encoding="utf-8-sig")).get("columnas", 3) != 5:
        raise ValueError("eje.json no dice 5 columnas, y este libro las tiene")
    for nombre in ("libro", "indice", "cola"):
        (destino / nombre).mkdir(exist_ok=True)
    abiertas = cortes_previos(rutas, inicio - 2 * HORA)
    for h in range(inicio // HORA, inicio // HORA + horas):
        libro, indice, sucesos, bien, cantidad = hora(rutas, monedas, h * HORA, abiertas)
        for nombre, datos in (("libro", libro), ("indice", indice)):
            if sys.byteorder != "little":
                datos.byteswap()
            with (destino / nombre / f"{h}.bin").open("wb") as f:
                datos.tofile(f)
        ruta = destino / "cola" / f"{h}.zip"
        with ZipFile(ruta, "w", ZIP_DEFLATED, compresslevel=3) as z, z.open("cola.bin", "w") as f:
            f.write(struct.pack("<4sI", b"COL1", len(monedas)) + bien)
            for segundo in sucesos:
                segundo.sort(key=MILISEGUNDO.unpack_from)
                f.write(b"".join(segundo))
        print(h, cantidad, "tratos,", sum(bien), "segundos válidos,", ruta.stat().st_size, "bytes de cola")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    convierte(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
