"""La regla de crates/strategy-core/src/bolsa_cerrada.rs escrita aparte, con numpy, sobre datos inventados.

Escribe los números que comprueba la prueba `lo_mismo_que_la_referencia`. Reglas: PREREGISTRO_BOLSA_CERRADA.md,
PREREGISTRO_BOLSA_CERRADA_AL_MINUTO.md, PREREGISTRO_EL_FILTRO_DE_WIENER.md, PREREGISTRO_AGUANTAR_HASTA_QUE_ABRE.md,
PREREGISTRO_LOS_CINCUENTA_MAS_APARTADOS.md, PREREGISTRO_TOPE_DE_INCLINACION.md, PREREGISTRO_APRENDER_CON_SITIOS.md y
PREREGISTRO_INCLINADA_SEGUN_LO_QUE_SE_MUEVE_CADA_UNO.md.
"""

from itertools import pairwise

import numpy as np

ANTES, ATRAS, HORAS, CAMBIO, INCLINADA, DE_GOLPE, ORDEN = 336, 48, 433, 0.1, 0.25, 0.30, 0.005


def inventa(contratos=24):
    """Un movimiento común con más o menos fuerza y otro propio, con el mismo azar que la prueba."""
    x, tamano = 25_122_026, 1 << 64

    def azar():
        nonlocal x
        x = (x * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407) % tamano
        return (x >> 33) / 2_147_483_648 - 0.5

    precio = [100.0 + 10 * i for i in range(contratos)]
    cierres = np.zeros((contratos, HORAS))
    for h in range(HORAS):
        comun = 0.01 * azar()
        for i in range(contratos):
            precio[i] *= np.exp(comun * (1 + i / contratos) + 0.004 * (1 + i % 3) * azar())
            cierres[i, h] = precio[i]
    return cierres


def peso_medio(u0, u1, partes=20_000):
    """El de lo que se movió hace entre u0 y u1 minutos, sumando trocitos en vez de con la fórmula."""
    u = u0 + (np.arange(partes) + 0.5) / partes * (u1 - u0)
    return ((1 + u / 5) ** -0.3).mean()


def tramos(cierres, vistos, van):
    """Lo que hace falta para medir un minuto: desviación de cada uno, lo que se mueve junto y los cambios por tramos."""
    c = cierres[:, HORAS - van - ANTES - 1 :]
    r = np.diff(np.log(c))[:, :ANTES]
    desvio = r.std(1)
    z = (r - r.mean(1, keepdims=True)) / desvio[:, None]
    marcas = [(-60 * h, cierres[:, HORAS - 1 - h]) for h in range(min(van, ATRAS), -1, -1)]
    puntos = [m for m in marcas if m[0] < vistos[0][0]] + list(vistos)
    ahora = puntos[-1][0]
    cambios = [(np.log(b[1] / a[1]), ahora - b[0], ahora - a[0]) for a, b in pairwise(puntos)]
    # Lo que a cada uno no le explican los demás: Wiener, con una desviación de ruido propio
    return desvio, z @ z.T / ANTES + np.eye(len(c)), cambios


def con_todos(cierres, van):
    """Lo que se mueve cada uno cuando la media de todos se mueve uno: la recta de sus cambios contra los de la media."""
    r = np.diff(np.log(cierres[:, HORAS - van - ANTES - 1 :]))[:, :ANTES]
    return np.array([np.polyfit(r.mean(0), x, 1)[0] for x in r])


def apartado(cierres, vistos, van):
    """`van`, horas de cierre acabadas. `vistos`, pares de minutos desde la última vela y precios de entonces."""
    desvio, juntos, cambios = tramos(cierres, vistos, van)
    # Dos días de minutos, a mil trocitos por minuto
    entero = np.sqrt(((1 + (np.arange(2_880_000) + 0.5) / 5_000) ** -0.6).sum() / 1_000)
    movido = sum(r * peso_medio(u0, u1) for r, u0, u1 in cambios) / (desvio / np.sqrt(60) * entero)
    return np.linalg.solve(juntos, movido)


def medidas(cierres, vistos, van, dura=72, dinero=1e6):
    """Las doce que miran los árboles. `dura`, las horas del cierre. `dinero`, lo que mueve cada uno a la hora."""
    desvio, juntos, cambios = tramos(cierres, vistos, van)
    movido, ruido = {}, {}
    for mitad in (5, 15, 60, 240, 480):
        minutos = 0.5 ** (np.arange(20_000) / mitad)
        entero = np.sqrt((minutos**2).sum())
        movido[mitad] = sum(r * minutos[u0:u1].mean() for r, u0, u1 in cambios) / (desvio / np.sqrt(60) * entero)
        ruido[mitad] = np.linalg.solve(juntos, movido[mitad])
    lleva = van + (vistos[-1][0] - 1) / 60
    unos = np.ones(len(desvio))
    return np.stack(
        [
            *ruido.values(),
            movido[60],
            movido[480],
            np.log10(desvio),
            np.log10(24 * dinero) * unos,
            lleva * unos,
            (dura - lleva) * unos,
            apartado(cierres, vistos, van),
        ],
        1,
    )


def elige(aparte, lleva, tope, mueve):
    """Los más apartados, tantos como caben. Al que está dentro hay que ganarle el sitio. El lado que ya va muy cargado,
    contando dólares o lo que se mueve cada uno (`mueve`), no abre más. Y si con todas las órdenes que le faltan a un lado
    se fuera a inclinar demasiado, las entradas que menos convencen esperan."""
    cuentas, lados, mano = np.stack([np.ones(len(aparte)), mueve]), -np.sign(aparte), np.sign(lleva)
    cargado = ((cuentas @ lleva)[:, None] * np.copysign(1, cuentas) * lados >= INCLINADA).any(0) & (mano * lados <= 0)
    entra, sigue = np.where(cargado, -np.inf, np.abs(aparte) - CAMBIO), CAMBIO - aparte * mano
    queda = (mano != 0) & (sigue >= entra)
    puntos, lados = np.where(queda, sigue, entra), np.where(queda, mano, lados)
    caben = min(int(1 / tope + 1e-9), len(aparte))
    pesos = np.where((puntos > 0) & (puntos >= np.sort(puntos)[-caben]), lados * tope, 0)
    for cuenta in (lado * c for c in cuentas for lado in (1, -1)):
        while True:
            falta = np.where((pesos * lleva > 0) & (np.abs(pesos - lleva) < ORDEN), 0, pesos - lleva)
            iria = cuenta @ lleva + np.maximum(cuenta * falta, 0).sum()
            nuevas = np.flatnonzero((cuenta * pesos > 0) & (pesos * lleva <= 0))[::-1]
            if iria <= DE_GOLPE + 1e-9 or not len(nuevas):
                break
            pesos[nuevas[puntos[nuevas].argmin()]] = 0
    return pesos


if __name__ == "__main__":
    c = inventa()
    # Con 20 horas de cierre acabadas
    print("con todos", ", ".join(f"{x:.9f}" for x in con_todos(c, 20)[:4]))
    # Los pares han subido un 1 % y los que acaban en cinco han bajado un 0,5 %. Después, los tres primeros vuelven algo
    primero = c[:, -1] * [1.01 if i % 2 == 0 else 0.995 if i % 5 == 0 else 1.0 for i in range(24)]
    ahora = primero * [0.998 if i < 3 else 1.0 for i in range(24)]
    pareja = np.array([0, 0.125, -0.125, 0.06, 0, -0.06] * 4)
    # Sólo el cuarto, comprado con casi un tercio: pasa de la cuarta parte y no se compra nada más
    cargada = np.where(np.arange(24) == 3, 0.3, 0)
    for van, vistos in (
        (0, [(1, primero), (7, ahora)]),
        # Con precios vistos desde antes de la última vela, esa hora ya no hace falta
        (30, [(-90, c[:, -2]), (-10, c[:, -1]), (4, primero), (5, ahora)]),
        (71, [(59, ahora)]),
    ):
        a, m = apartado(c, vistos, van), con_todos(c, van)
        print(van, " ".join(f"{x:.9f}" for x in a[:4]))
        print("   ", ", ".join(f"{x:.9f}" for x in medidas(c, vistos, van)[5]))
        for lleva in (pareja, cargada):
            print("   ", ", ".join(str(int(x)) for x in np.sign(elige(a, lleva, 0.125, m))))
