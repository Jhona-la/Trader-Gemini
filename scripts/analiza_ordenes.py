"""Resumen de TG_SIMULA_ORDENES. Todos los tiempos de entrada son milisegundos UTC.

Cada fila corresponde a un turno. El efectivo se valora como en Medidas, con signo por
lado y comisión por ejecución. Un precio futuro ausente nunca se rellena hacia atrás.
"""
import argparse
import os
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


COLUMNAS = (
    "decision_ms,medio_decision,nota,sitio,origen,llegada_ms,id,contrato,lado,accion,tipo,"
    "precio,escalones,delante_usd,hueco,medio_llegada,paso,espera_pb,cruce_pb,cantidad,"
    "llenado,tramos,fin,fin_ms,medio_fin,medio_1m,medio_5m,medio_15m,contra_60,visible_60"
).split(",")
SALIDA = "dimension grupo medida n bloques media ee total ee_total".split()
SEMILLA = 20261227


def exigir(condicion, motivo):
    mal = np.flatnonzero(~np.asarray(condicion, dtype=bool))
    if len(mal):
        raise ValueError(f"orden {mal[0]+1} · {motivo}")


def tramos(d):
    """Comprueba la secuencia y conserva el efectivo de todos los niveles del cruce."""
    columnas = ["tramos", "llegada_ms", "fin_ms", "precio", "tipo", "llenado", "cantidad", "fin"]
    salida = np.zeros((len(d), 4))
    for i, (texto, alta, fin, precio, tipo, lleno, cantidad, motivo) in enumerate(
            d[columnas].itertuples(index=False, name=None)):
        suma = antes = importe = 0.
        inicio = np.nan
        ultimo = alta
        for parte in texto.split("|") if texto else ():
            try:
                ms, q, px = parte.split(":")
                ms, q, px = int(ms), float(q), float(px)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"orden {i+1} · tramo ilegible") from error
            if not (ultimo <= ms <= fin and 0 < q < np.inf and 0 < px < np.inf):
                raise ValueError(f"orden {i+1} · tiempo, precio o cantidad de tramo inválidos")
            if tipo == "limite" and abs(px-precio) > precio*1e-10:
                raise ValueError(f"orden {i+1} · ejecución fuera del límite")
            if suma == 0:
                inicio = (ms-alta)/1000
            ultimo = ms
            suma += q
            importe += q*px
            if ms <= alta+60_000:
                antes += q
        if abs(suma-lleno) > 5e-9 + 1e-12*lleno:
            raise ValueError(f"orden {i+1} · los tramos no suman lo llenado")
        completa = abs(lleno-cantidad) <= 5e-9
        if completa != (motivo == "llena" or tipo == "mercado") or (completa and ultimo != fin):
            raise ValueError(f"orden {i+1} · desenlace y llenado no concuerdan")
        salida[i] = (inicio, (ultimo-alta)/1000 if completa else np.nan,
                     min(antes/cantidad, 1.), importe/suma if suma else precio)
    return salida.T


def leer(archivos):
    """Lee una o más corridas sin fundir los turnos de un mismo identificador."""
    tablas = []
    for archivo in archivos:
        d = pd.read_csv(archivo, keep_default_na=False, na_values=["NaN", ""],
                        dtype={"contrato": str, "id": str, "tramos": str}, encoding="utf-8-sig")
        faltan = set(COLUMNAS).difference(d)
        if faltan:
            raise ValueError("faltan columnas " + ", ".join(sorted(faltan)))
        tablas.append(d[COLUMNAS])
    if not tablas or not any(len(t) for t in tablas):
        raise ValueError("no hay órdenes")
    d = pd.concat(tablas, ignore_index=True)
    d["tramos"] = d.tramos.fillna("")
    texto = {"contrato", "id", "lado", "accion", "tipo", "fin", "tramos", "origen"}
    opcionales = {"nota", "sitio", "delante_usd", "medio_decision", "medio_fin",
                  "medio_1m", "medio_5m", "medio_15m", "contra_60", "visible_60"}
    for c in COLUMNAS:
        if c in texto:
            exigir(d[c].notna(), f"falta {c}")
            continue
        d[c] = pd.to_numeric(d[c], errors="raise")
        exigir(np.isfinite(d[c]) | (d[c].isna() & (c in opcionales)), f"{c} ausente o no finito")
        if c.startswith("medio_") or c in ("precio", "cantidad", "paso", "hueco", "contra_60"):
            exigir(d[c].isna() | (d[c] > 0), f"{c} no positivo")
        if c.endswith("_ms") or c in ("escalones", "hueco"):
            exigir(d[c] % 1 == 0, f"{c} no entero")
    for c in ("delante_usd", "visible_60", "llenado", "espera_pb", "cruce_pb"):
        exigir(d[c].isna() | (d[c] >= 0), f"{c} negativo")
    for c, permitidos in dict(lado=["Compra", "Venta"], accion=["abre", "cierra"],
                              tipo=["limite", "mercado"], origen=["aviso", "reloj"],
                              fin=["llena", "movida", "quitada", "cruzada", "viva"]).items():
        exigir(d[c].isin(permitidos), f"{c} no reconocido")
    exigir((d.decision_ms >= 0) & (d.decision_ms <= d.llegada_ms) & (d.llegada_ms <= d.fin_ms),
           "relojes desordenados")
    exigir((d.tipo != "mercado") | (d.fin == "cruzada"), "mercado sin cruce")
    exigir(d.llenado <= d.cantidad+5e-9, "llenado superior a la cantidad")
    d["primer_s"], d["completa_s"], d["parte_60"], d["ejecucion"] = tramos(d)
    return d


def precio_de_cruce(resto, contra, visible, paso, signo):
    """Como Estado::cruza, cada nivel repite el bloque visible, también en ventas."""
    unidades = np.floor(resto*1e8+.5)
    bloque = np.floor(visible*1e8+.5)
    valido = (bloque > 0) & (unidades > 0) & np.isfinite(contra)
    niveles, pico = np.divmod(unidades, np.where(valido, bloque, 1.))
    distancia = (bloque*niveles*(niveles-1)/2 + pico*niveles) / np.where(valido, unidades, 1.)
    precio = contra+signo*paso*distancia
    return np.where(valido & (precio > 0), precio, np.nan)


def medidas(d, azar=False, semilla=SEMILLA):
    """Precios y comisiones propios de cada fila. Los tres horizontes parten del mismo fin real."""
    def valores(c):
        return d[c].to_numpy(dtype=float)

    signo = np.where(d.lado == "Compra", 1., -1.)
    terminada = (d.fin != "viva").to_numpy()
    limite = (d.tipo == "limite").to_numpy()
    q, precio = valores("cantidad"), valores("precio")
    duracion = (valores("fin_ms")-valores("llegada_ms"))/1000
    completa, primer = valores("completa_s"), valores("primer_s")
    parte = np.where(np.isfinite(completa), 1., valores("llenado")/q)
    antes = valores("parte_60")
    if azar:
        # Se reasigna el historial de ejecución en fracciones, sin trasplantar precios ni USD.
        # La duración viaja con los tramos. No se permutan órdenes de mercado ni observaciones censuradas.
        candidatas = np.flatnonzero(limite & terminada & (duracion > 0))
        orden = np.arange(len(d))
        orden[candidatas] = np.random.default_rng(semilla).permutation(candidatas)
        parte, antes, primer, completa, duracion = (
            x[orden] for x in (parte, antes, primer, completa, duracion))
    llena = parte == 1
    antes = np.where(llena & (completa <= 60), 1., antes)
    cruza = limite & terminada & (duracion >= 60) & (antes < 1.)
    decision = valores("medio_decision")
    ida = signo * (valores("medio_llegada")-decision) * 1e4/decision
    cambio = signo * (valores("medio_fin")-decision) * 1e4/decision

    def con(mascara, x):
        return np.where(mascara, x, np.nan)

    salida = {
        "vivas_pct": 100.*~terminada,
        "llenas_pct": con(terminada, 100.*llena),
        "parciales_pct": con(terminada, 100.*((parte > 0) & ~llena)),
        "sin_trato_pct": con(terminada, 100.*(parte == 0)),
        "llenas_60_pct": con(terminada | (duracion >= 60), 100.*(antes == 1.)),
        "volumen_pct": con(terminada, 100.*parte),
        "cruzarian_pct": con(terminada, 100.*cruza),
        "latencia_ms": valores("llegada_ms")-valores("decision_ms"),
        "primer_s": primer, "completa_s": completa, "hasta_fin_s": con(terminada, duracion),
        "se_fue_llegada_pb": ida, "se_fue_fin_pb": con(terminada, cambio),
        "se_fue_llenas_pb": con(terminada & llena, cambio),
        "se_fue_no_llenas_pb": con(terminada & ~llena, cambio),
    }
    comision = valores("cruce_pb")/1e4
    tarifa = np.where(limite, valores("espera_pb")/1e4, comision)
    pagado = np.where(limite, precio, valores("ejecucion"))
    nominal = precio*q
    resto = q*(1-antes)
    cruce = precio_de_cruce(resto, valores("contra_60"), valores("visible_60"), valores("paso"), signo)
    for minutos in (1, 5, 15):
        plazo = f"{minutos}m"
        medio = con(terminada, valores("medio_"+plazo))
        unidad = signo*(medio-pagado)-pagado*tarifa
        pb = unidad*1e4/pagado
        real = q*parte*unidad
        # Los trozos ejecutados hasta el minuto quedan en ambos caminos. Sustituimos sólo los posteriores.
        alternativo = q*antes*unidad + resto*(signo*(medio-cruce)-cruce*comision)
        alternativo = np.where(cruza, alternativo, real)
        base = con(np.isfinite(alternativo), real)
        delta = alternativo-base
        salida.update({
            f"llenas_{plazo}_pb": con(llena, pb),
            f"no_llenas_{plazo}_pb": con(~llena, pb),
            f"real_{plazo}_pb": real*1e4/nominal,
            f"real_{plazo}_usd": real,
            f"pendiente_{plazo}_usd": con(~llena, q*(1-parte)*unidad),
            f"base_60_{plazo}_usd": base,
            f"cruzar_{plazo}_usd": alternativo,
            f"delta_{plazo}_usd": delta,
            f"delta_{plazo}_pb": delta*1e4/nominal,
        })
    return salida


def dimensiones(d):
    """Los intervalos incluyen la izquierda. La nota se agrupa por magnitud, conservando el signo en el CSV."""
    def cortes(x, limites, nombres, ausente="desconocido"):
        return pd.cut(x, limites, labels=nombres, right=False).astype(object).fillna(ausente)

    yield "total", pd.Series("todas", index=d.index)
    nota = cortes(d.nota.abs(), [0, 6, 10, 15, np.inf],
                  ["[0,6)", "[6,10)", "[10,15)", "15+"], "sin nota")
    yield "nota", nota
    for accion in ("abre", "cierra"):
        yield "nota_"+accion, nota.where((d.accion == accion) & (d.tipo == "limite"))
    yield "hueco", cortes(d.hueco, [1, 3, 8, np.inf], ["1-2", "3-7", "8+"])
    cola = cortes(d.delante_usd, [0, 100, 1000, np.inf], ["(0,100)", "[100,1000)", "1000+"])
    yield "delante_usd", cola.mask(d.delante_usd == 0, "0")
    hora = pd.to_datetime(d.decision_ms, utc=True, unit="ms").dt.floor("h")
    yield "hora_utc", hora.dt.strftime("%Y-%m-%d %H:00")
    for nombre in ("contrato", "accion", "tipo", "origen"):
        yield nombre, d[nombre]


def estadistica(x, bloque, dinero):
    """EE de la media con residuos sumados por contrato × media hora UTC, como en sitio_orden.py."""
    bien = np.isfinite(x)
    y, b = x[bien], bloque[bien]
    n = len(y)
    total = y.sum() if n else np.nan
    media = total/n if n else np.nan
    g = np.count_nonzero(np.bincount(b))
    ee_total = np.nan
    if g >= 2:
        residuos = np.bincount(b, weights=y-media)
        ee_total = np.sqrt(g/(g-1) * np.dot(residuos, residuos))
    ee = ee_total/n if n else np.nan
    return n, g, media, ee, total if dinero else np.nan, ee_total if dinero else np.nan


def ventajas(datos, observaciones, bloques):
    """Diferencia de medias. El mismo bloque puede aportar a las dos bandas de nota."""
    abre = ((datos.accion == "abre") & (datos.tipo == "limite")).to_numpy()
    nota = datos.nota.abs().to_numpy()
    altas, bajas = abre & (nota >= 15), abre & (nota >= 6) & (nota < 10)
    if not (altas.any() and bajas.any()):
        return
    for nombre in ("llenas_pct", "llenas_60_pct", "llenas_1m_pb",
                   "real_1m_pb", "real_5m_pb", "real_15m_pb"):
        x = observaciones[nombre]
        a, b = altas & np.isfinite(x), bajas & np.isfinite(x)
        n = int(a.sum()+b.sum())
        g = len(np.unique(bloques[a | b]))
        diferencia = ee = np.nan
        if a.any() and b.any():
            ma, mb = x[a].mean(), x[b].mean()
            diferencia = ma-mb
            if min(len(np.unique(bloques[a])), len(np.unique(bloques[b]))) >= 2:
                residuos = np.where(a, (x-ma)/a.sum(), 0.) - np.where(b, (x-mb)/b.sum(), 0.)
                por_bloque = np.bincount(bloques, weights=residuos)
                ee = np.sqrt(g/(g-1)*np.dot(por_bloque, por_bloque))
        yield ("ventaja_abre", "15+ menos [6,10)", nombre, n, g, diferencia, ee, np.nan, np.nan)


def resumir(d, azar=False, semilla=SEMILLA):
    observaciones = medidas(d, azar, semilla)
    bloques = d.groupby(["contrato", d.decision_ms//1_800_000], sort=False).ngroup().to_numpy()
    filas = []
    for dimension, etiquetas in dimensiones(d):
        for grupo, indices in etiquetas.groupby(etiquetas, sort=False).indices.items():
            _, codigos = np.unique(bloques[indices], return_inverse=True)
            for nombre, valores in observaciones.items():
                resumen = estadistica(valores[indices], codigos, nombre.endswith("_usd"))
                filas.append((dimension, grupo, nombre, *resumen))
    filas.extend(ventajas(d, observaciones, bloques))
    return pd.DataFrame(filas, columns=SALIDA)


def presentar(tabla):
    """Vista de consola. --salida conserva cada denominador y las estadísticas por separado."""
    def par(fila, total=False):
        x, ee = (fila.total, fila.ee_total) if total else (fila.media, fila.ee)
        if not np.isfinite(x):
            return "—"
        error = f"{ee:.4f}" if np.isfinite(ee) else "—"
        return f"{x:.4f} ± {error}"

    def imprimir(filas, nombres):
        print(pd.DataFrame(filas, columns=nombres).to_string(index=False))

    contraste = tabla.dimension == "ventaja_abre"
    if contraste.any():
        datos = tabla[contraste]
        print(f"Aperturas límite · |nota| {datos.grupo.iloc[0]} · diferencia ± EE")
        imprimir([[f.medida, f.n, f.bloques, par(f)] for f in datos.itertuples()],
                 ["medida", "n", "bloques", "alta − moderada"])
    grupos = [(dim, grupo, datos.set_index("medida")) for (dim, grupo), datos
              in tabla[~contraste].groupby(["dimension", "grupo"], sort=False)]
    print("\nPor cada 100 vidas terminadas · segundos desde la llegada · movimiento favorable positivo")
    filas = []
    for dim, grupo, t in grupos:
        filas.append([dim, grupo, t.at["llenas_pct", "n"],
                      *(par(t.loc[c]) for c in ("llenas_pct", "parciales_pct", "llenas_60_pct", "primer_s",
                                                "completa_s", "se_fue_llegada_pb", "se_fue_fin_pb"))])
    imprimir(filas, ["por", "grupo", "n", "llenas", "parciales", "a 60 s¹", "primer s", "completa s",
                     "ida pb", "al fin pb"])
    print("¹ Incluye también las vivas con al menos 60 s observados. — indica dato o EE no estimable.")
    for plazo in ("1m", "5m", "15m"):
        filas = []
        for dim, grupo, t in grupos:
            filas.append([dim, grupo, t.at[f"real_{plazo}_pb", "n"],
                          *(par(t.loc[f"{c}_{plazo}_pb"]) for c in ("llenas", "no_llenas", "real")),
                          t.at[f"delta_{plazo}_usd", "n"],
                          *(par(t.loc[f"{c}_{plazo}_usd"], True) for c in ("base_60", "cruzar", "delta"))])
        print(f"\n{plazo} desde el fin · neto de comisión · cruce a 60 s desde la llegada")
        imprimir(filas, ["por", "grupo", "n", "llenas pb", "faltantes pb", "por orden pb", "n par",
                         "base USD", "cruce USD", "cambio USD"])


def principal(argumentos=None, entrada=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archivos", nargs="+", help="uno o varios CSV de órdenes, o - para la entrada estándar")
    p.add_argument("--azar", action="store_true", help="permutar historiales de llenado de las órdenes límite")
    p.add_argument("--semilla", type=int, default=SEMILLA, help="semilla para --azar")
    p.add_argument("--salida", help="crear un CSV de métricas con n, bloques y errores (ruta nueva)")
    a = p.parse_args(argumentos)
    try:
        datos = leer([(entrada or sys.stdin) if f == "-" else f for f in a.archivos])
        tabla = resumir(datos, a.azar, a.semilla)
        if a.salida:
            tabla.to_csv(a.salida, mode="x", index=False, encoding="utf-8", na_rep="NaN")
    except (ValueError, OSError) as error:
        p.error(str(error))
    if a.azar:
        print(f"CONTROL AZAR · semilla {a.semilla} · se permutan fracciones y tiempos, no precios")
    print(f"{len(datos)} órdenes · {sum(datos.fin == 'viva')} vivas al corte · {datos.nota.isna().sum()} sin nota")
    presentar(tabla)


if __name__ == "__main__":
    principal()
