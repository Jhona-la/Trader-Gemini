"""Repetición local de cierres completos y consecutivos, sin conexión al motor.

python -B scripts/repetir_kelly.py [trade_fills.jsonl] --salida tabla.csv
Sin serie suficiente se generan 1.000 cierres con semilla 7. Un kelly_envelope.json
con alpha, beta y medias no contiene la trayectoria. No acredita cierres reales.
"""
import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

REGLAS = ("lh04", "legado", "min", "encogida")
CAPITALES = (50, 200, 2000)
Z, PRIOR = 1.64, 1.959963984540054 ** 2
PISO, TECHO, PHI = 0.01, 0.55, (1 + math.sqrt(5)) / 2
COMISION, FINANCIACION = 0.0004, 0.0001  # por lado y por operación, respectivamente
PERDIDA_STOP = 0.01 + 2 * COMISION  # estimación al abrir, nunca el disparador del cierre
PASO, MINIMO, APALANCAMIENTO = 0.01, 5.0, 3.0


def acotar(x, menor, mayor):
    return min(mayor, max(menor, x))


def tope_ruina(q):
    racha = acotar(abs(math.log(200) / math.log(acotar(q, 0.01, 0.99))), 3, 200)
    return acotar(1 - 0.05 ** (1 / racha), 0.001, 0.25)


def legado(p, pf, razon, tope, techo=TECHO):
    """kelly_legado.rs con base 0,35, banda espectral neutra y escala continua."""
    if p <= 0:
        return 0.0
    if pf <= 1:
        f = PISO / 4 * acotar(2 * pf - 1, 0, 1) * min(p / 0.05, 1)
        return min(f, tope)
    r = max(0.01, razon)
    supervivencia = acotar(0.35 * p * math.sqrt(r), 0.20, 0.575)
    expansion = acotar(0.5 * (math.log10(r) * PHI + 0.6), 0.475, 0.875)
    t = acotar(math.log2(r / PHI) + 0.5, 0, 1)
    escala = supervivencia + t * t * (3 - 2 * t) * (expansion - supervivencia)
    return min(acotar(p * (1 - 1 / pf) * escala, PISO, techo), tope_ruina(1 - p), tope)


@dataclass
class Historial:
    n: int = 0
    p: float = 0.40
    ganancias: float = 0.0
    perdidas: float = 0.0
    razon: float = 1.0

    def cerrar(self, neto, razon):
        self.p = (self.p * (self.n + PRIOR) + (neto > 0)) / (self.n + 1 + PRIOR)
        self.n += 1
        self.ganancias += max(neto, 0)
        self.perdidas += max(-neto, 0)
        self.razon = razon

    def fracciones(self, techo=TECHO):
        """Solo historial previo. Wilson, PF inferior y ruina como en risk-engine."""
        n, p, g, l = self.n, self.p, self.ganancias, self.perdidas
        if not n:
            return (0.0, PISO / 4, 0.0, None)
        pf = acotar(g / l, 0.1, 10) if l else (5.0 if g else 1.5)
        pf_inf = g / (l + (g + l) / (2 * n)) * math.exp(-Z * math.sqrt(2 / n)) if g + l else 1
        media = (0.5 + n * p) / (1 + n)
        q = 1 - media + Z * math.sqrt(media * (1 - media) / (n + 2))
        tope = tope_ruina(q)
        radio = Z * math.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2))
        inferior = acotar((p + Z ** 2 / (2 * n) - radio) / (1 + Z ** 2 / n), 0, 1)

        def ventaja(factor):
            pago = factor * (1 - p) / p if p > 0 else 0
            return max(0, inferior - (1 - inferior) / pago) if pago > 0 else 0.0

        lh04 = min(0.5 * ventaja(pf), tope, techo)
        vieja = legado(p, pf_inf, self.razon, tope, techo)
        nueva = min(ventaja(pf_inf) * n / (n + Z ** 2 / 4), tope) if n >= 3 else None
        return (lh04, vieja, min(lh04, vieja), nueva)


@dataclass(frozen=True)
class Cierre:
    ts: int
    simbolo: str
    precio: float
    nocional: float  # base de los importes en USD del diario
    neto: float


def simulados():
    azar = random.Random(7)
    for i in range(1000):
        bruto = azar.gauss(0.0015, 0.010)
        yield Cierre(i, "SIM", 100.0, 100.0, 100 * (bruto - 2 * COMISION - FINANCIACION))


def leer(ruta):
    """El neto del diario ya descuenta fees. funding en USD es coste con signo."""
    if ruta.name == "kelly_envelope.json":
        datos = json.loads(ruta.read_text(encoding="utf-8-sig"))
        if not isinstance(datos, dict) or not {"alpha", "beta", "avg_win", "avg_loss"} <= datos.keys():
            raise ValueError("formato de envolvente desconocido")
        return []
    ordenes, finales = {}, {}
    with ruta.open(encoding="utf-8-sig") as archivo:
        for numero, linea in enumerate(archivo, 1):
            if not linea.strip():
                continue
            fila = json.loads(linea)
            if fila.get("kind") == "ENTRY" or fila.get("entry") in (None, 0):
                continue
            if fila.get("sym") in {"FULLUSDT", "TESTUSDT", "REPRO7USDT", "QRAREBATEUSDT"}:
                continue  # datos de los tests de execution-engine
            orden, operacion = fila.get("order_id"), fila.get("trade_id")
            if not all(type(i) is int and i > 0 for i in (orden, operacion)):
                continue
            if not isinstance(fila.get("orden_llena"), bool):
                continue  # Los diarios antiguos no acreditan el final.
            if fila.get("fees") is None and fila.get("net") is None:
                continue  # Sin comisión valorada no se puede completar el total.
            try:
                ts, simbolo = int(fila["ts"]), fila["sym"]
                precio, cantidad = float(fila["entry"]), float(fila["qty"])
                nocional = precio * cantidad
                neto = float(fila["pnl_gross"]) - float(fila["fees"])
                if not math.isclose(neto, float(fila["net"]), abs_tol=1e-9):
                    raise ValueError
                neto -= float(fila.get("funding", nocional * FINANCIACION))
                if not (ts >= 0 and simbolo and precio > 0 and cantidad > 0 and nocional > 0
                        and math.isfinite(nocional) and math.isfinite(neto)):
                    raise ValueError
            except (KeyError, ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"Cierre incompleto o incoherente en la línea {numero}") from error
            clave = (simbolo, orden)
            trozos = ordenes.setdefault(clave, {})
            if operacion in trozos:
                continue
            trozos[operacion] = (cantidad, nocional, neto)
            if fila["orden_llena"]:
                finales[clave] = (ts, fila.get("cantidad_acumulada"))

    cierres = []
    for clave, (ts, total) in finales.items():
        cantidades, nocionales, netos = zip(*ordenes[clave].values())
        cantidad = math.fsum(cantidades)
        if type(total) not in (int, float) or not math.isclose(cantidad, total, rel_tol=1e-12):
            continue  # Falta al menos un trozo valorado.
        nocional = math.fsum(nocionales)
        cierres.append(Cierre(ts, clave[0], nocional / cantidad, nocional, math.fsum(netos)))
    return sorted(cierres, key=lambda c: c.ts)


@dataclass
class Cuenta:
    saldo: float
    pico: float
    caida: float = 0.0
    no_caben: int = 0
    sin_dato: int = 0
    abstenciones: int = 0
    ejecutadas: int = 0

    def abrir(self, f, precio, admitido=math.inf, capital_referencia=None):
        if f is None:
            self.sin_dato += 1
            return 0.0
        if f == 0:
            self.abstenciones += 1
            return 0.0
        # Si los saldos divergen, respetar tanto la fracción al stop como los USD.
        if capital_referencia is not None and 0 < self.saldo < capital_referencia:
            admitido *= self.saldo / capital_referencia
        presupuesto = min(self.saldo * f / PERDIDA_STOP, self.saldo * APALANCAMIENTO, admitido)
        lote = precio * PASO
        lotes = math.floor(presupuesto / lote)
        nocional = lotes * lote
        if nocional > presupuesto:  # ni un ulp por encima de lo admitido
            nocional = (lotes - 1) * lote
        if nocional < MINIMO:
            self.no_caben += 1
            return 0.0
        self.ejecutadas += 1
        return nocional

    def cerrar(self, nocional, retorno):
        self.saldo = max(0.0, self.saldo + nocional * retorno)
        self.pico = max(self.pico, self.saldo)
        self.caida = max(self.caida, 1 - self.saldo / self.pico)


def repetir(cierres, inicial, simulacion):
    cuentas = [Cuenta(inicial, inicial) for _ in REGLAS]
    historias = {}
    for c in cierres:
        h = historias.setdefault(c.simbolo, Historial())
        fracciones = h.fracciones()
        ordenes = [cuenta.abrir(f, c.precio) for cuenta, f in zip(cuentas[:3], fracciones[:3])]
        # En simulación la referencia admitida es LH-04 tras margen y lote.
        admitido = ordenes[0] if simulacion else c.nocional
        capital_referencia = cuentas[0].saldo if simulacion else None
        ordenes.append(cuentas[3].abrir(fracciones[3], c.precio, admitido, capital_referencia))
        for cuenta, nocional in zip(cuentas, ordenes):
            cuenta.cerrar(nocional, c.neto / c.nocional)
        h.cerrar(c.neto, cuentas[0].saldo / inicial)
    return cuentas


def tabla(cierres, salida):
    simulacion = len(cierres) < 100
    if simulacion:
        print(f"{len(cierres)} cierres utilizables. Se usan 1000 simulados, semilla 7.", file=sys.stderr)
        cierres = list(simulados())
    origen = "simulados_semilla_7" if simulacion else "archivo"
    escritor = csv.writer(salida, lineterminator="\n")
    escritor.writerow(("origen", "cierres", "capital_usd", "regla", "crecimiento_log_neto",
                       "caida_max_pct", "no_caben", "sin_dato", "abstenciones", "ejecutadas", "saldo_final_usd"))
    for inicial in CAPITALES:
        for regla, c in zip(REGLAS, repetir(cierres, inicial, simulacion)):
            crecimiento = math.log(c.saldo / inicial) if c.saldo else -math.inf
            escritor.writerow((origen, len(cierres), inicial, regla, f"{crecimiento:.9f}",
                               f"{100 * c.caida:.6f}", c.no_caben, c.sin_dato, c.abstenciones,
                               c.ejecutadas, f"{c.saldo:.6f}"))


if __name__ == "__main__":
    opciones = argparse.ArgumentParser(description=__doc__)
    opciones.add_argument("archivo", nargs="?", type=Path)
    opciones.add_argument("--salida", type=Path, default=Path("tabla.csv"))
    args = opciones.parse_args()
    if args.archivo and args.archivo.resolve() == args.salida.resolve():
        opciones.error("La salida debe ser distinta del archivo de cierres")
    serie = leer(args.archivo) if args.archivo else []
    with args.salida.open("w", encoding="utf-8", newline="") as salida:
        tabla(serie, salida)
