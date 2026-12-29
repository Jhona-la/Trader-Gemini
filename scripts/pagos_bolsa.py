"""Financiación de los cierres de la bolsa. Una página llena no acredita el último instante."""

import json
import math
import struct
import sys
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote

# Un cierre de dos días trae más de ocho mil pagos, y uno de fiesta dieciséis mil. Con más de doscientos por página Binance
# deja cien peticiones cada cinco minutos: una cada tres segundos. Se espera también antes de la primera, porque quien nos
# llama lo hace varias veces seguidas.
PETICIONES, ESPERA = 200, 3.1


def nombres_de(f):
    sello, _, _, cuantos = struct.unpack("<8sQII", f.read(24))
    if sello != b"TRATOS1\0":
        raise ValueError("no se conocen los contratos del cierre")
    for _ in range(cuantos):
        nombre = f.read(32).rstrip(b"\0").decode()
        f.seek(337 * 16 + 4, 1)
        filas, = struct.unpack("<I", f.read(4))
        f.seek(filas * 12, 1)
        yield nombre


def pagos_de(desde, hasta, pide, ruta=None, contrato=None, previos=None):
    """De cada contrato: a los cuántos milisegundos, la parte que paga el que compró, y a qué precio de marca, si se sabe."""
    inicio, borde, pagos = desde, set(), {}
    while True:
        url = f"https://fapi.binance.com/fapi/v1/fundingRate?startTime={inicio}&endTime={hasta}&limit=1000"
        pagina = pide(url if contrato is None else url + "&symbol=" + quote(contrato, safe=""))
        if not isinstance(pagina, list) or not 0 < len(pagina) <= 1000:
            raise ValueError("página vacía o ilegible")
        vistos, ultimo = set(), inicio
        for fila in pagina:
            nombre, ms, tipo = fila["symbol"], fila["fundingTime"], fila["fundingRate"]
            if not isinstance(nombre, str) or not nombre or type(ms) is not int or not ultimo <= ms <= hasta:
                raise ValueError("contrato u hora incorrectos")
            if isinstance(tipo, bool) or not math.isfinite(float(tipo)):
                raise ValueError("tipo de financiación incorrecto")
            # El precio con el que Binance hace esa cuenta. En los pagos viejos viene vacío
            marca = fila.get("markPrice") or 0
            if marca is True or not 0 <= (marca := float(marca)) < math.inf:
                raise ValueError("precio de marca incorrecto")
            pago = float(tipo), marca or None
            # Por el dividendo de una acción hay un segundo pago en el mismo instante, con otro rateType: se suman
            clave = nombre, ms, fila.get("rateType")
            if clave in vistos or clave in borde and pagos[clave] != pago:
                raise ValueError(f"pago repetido o contradictorio de {nombre} a las {ms}")
            pagos[clave] = pago
            vistos.add(clave)
            ultimo = ms
        if not borde.issubset(vistos):
            raise ValueError("falta parte del último instante de la página anterior")
        if len(pagina) < 1000:
            break
        if ultimo == inicio:
            # El borde puede ocultar otro contrato o un dividendo. Releer todo el
            # intervalo por símbolo, con el mismo presupuesto y el mismo validador.
            if ruta is None or not ruta.exists():
                raise ValueError("la página no avanza y falta la lista de contratos")
            resultado = {}
            with ruta.open("rb") as f:
                for s in nombres_de(f):
                    parcial = pagos_de(desde, hasta, pide, contrato=s, previos=pagos)
                    if set(parcial) != {s}:
                        raise ValueError(f"respuesta ajena a {s}")
                    resultado.update(parcial)
            if not resultado:
                raise ValueError("cierre sin contratos")
            return resultado
        # Sin symbol pueden coincidir cientos de pagos. Volver a pedir el último ms, no saltárselo.
        inicio = ultimo
        borde = {clave for clave in vistos if clave[1] == inicio}
    if previos is not None:
        for clave, valor in previos.items():
            if clave[0] == contrato and pagos.get(clave) != valor:
                raise ValueError(f"la relectura contradice un pago de {contrato}")
    por_contrato = {}
    for (nombre, ms, _), (tipo, marca) in pagos.items():
        filas = por_contrato.setdefault(nombre, [])
        if filas and filas[-1][0] == ms - desde:
            antes = filas[-1][2] or marca
            if marca and marca != antes:
                raise ValueError(f"dos precios de marca de {nombre} a las {ms}")
            filas[-1][1:] = filas[-1][1] + tipo, antes
        else:
            filas.append([ms - desde, tipo, marca])
    return por_contrato


def comprueba(ruta, pagos, duracion):
    """Sólo los nombres de TRATOS1. En un cierre antiguo puede quedar sólo el NPZ."""
    def revisa(nombre, horas, cada=8, individual=True):
        # La unión de varios contratos en un NPZ antiguo no revela su frecuencia.
        if individual:
            hora = 3_600_000
            horario = False
            for a, b in zip(horas, horas[1:] + [duracion]):
                horario |= abs(b - a - hora) <= 1000
                if horario and b - a > hora + 1000:
                    raise ValueError(f"faltan pagos de {nombre}")
        if not horas or any(b - a > cada * 3_600_000 + 1000 for a, b in zip([0] + horas, horas + [duracion])):
            raise ValueError(f"faltan pagos de {nombre}")

    if not ruta.exists():
        revisa("la bolsa", sorted({fila[0] for filas in pagos.values() for fila in filas}), individual=False)
        return
    with ruta.open("rb") as f:
        for nombre in nombres_de(f):
            horas = [fila[0] for fila in pagos.get(nombre, [])]
            revisa(nombre, horas)
            # Sólo desde el primer par de cuatro horas, incluida la cola del cierre.
            cuatro = 4 * 3_600_000
            corto = False
            for a, b in zip(horas, horas[1:] + [duracion]):
                corto |= abs(b - a - cuatro) <= 1000
                if corto and b - a > cuatro + 1000:
                    raise ValueError(f"faltan pagos de {nombre}")


def completa(pendientes, abre, escribe):
    """De mil en mil. Un bloqueo detiene también al programa que pide el día siguiente."""
    turnos = iter(range(PETICIONES))

    def pide(url):
        if next(turnos, None) is None:
            raise ValueError(f"no alcanzaron {PETICIONES} peticiones")
        time.sleep(ESPERA)
        with abre(url, timeout=30) as respuesta:
            return json.load(respuesta)

    for ruta, desde, hasta in pendientes:
        try:
            pagos = pagos_de(desde, hasta, pide, ruta.with_suffix(".tratos"))
            comprueba(ruta.with_suffix(".tratos"), pagos, hasta - desde)
            texto = json.dumps(pagos, allow_nan=False, separators=(",", ":"))
            escribe(ruta, lambda f: f.write_text(texto, encoding="utf-8"))
        except (OSError, HTTPException, ValueError, TypeError, LookupError, OverflowError, struct.error) as e:
            print(f"{ruta.name}: financiación incompleta, no se guarda: {e}", file=sys.stderr)
            if isinstance(e, HTTPError):
                e.close()
                if e.code in (418, 429):
                    return False
            break
    return True
