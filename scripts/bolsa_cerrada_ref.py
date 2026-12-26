"""La regla de crates/strategy-core/src/bolsa_cerrada.rs escrita aparte, con numpy, sobre datos inventados.

Escribe los números que comprueba la prueba `lo_mismo_que_la_referencia`. Reglas: PREREGISTRO_BOLSA_CERRADA.md y
PREREGISTRO_BOLSA_CERRADA_AL_MINUTO.md.
"""

import numpy as np

ANTES, ATRAS, HORAS, OLVIDA, TOPE = 336, 48, 433, 0.5 ** (1 / 8), 0.05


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


def pesos(cierres, ahora, van, quedan, lleva):
    """`van`, horas de cierre acabadas. `quedan`, las que quedan después de la que está en curso. `lleva`, qué parte."""
    quita = max(0, 3 - quedan)
    sobran = max(0, quita - 1)
    van -= sobran
    c = cierres[:, HORAS - sobran - van - ANTES - 1 : HORAS - sobran]
    r = np.diff(np.log(c))
    antes = r[:, :ANTES]
    desvio = antes.std(1)
    z = (antes - antes.mean(1, keepdims=True)) / desvio[:, None]
    n = len(c)
    valores, u = np.linalg.eigh(z @ z.T / ANTES)
    k = min(int((valores > (1 + np.sqrt(n / ANTES)) ** 2).sum()), n // 3)
    u = u[:, n - k :]
    x = (r / desvio[:, None])[:, ANTES:][:, ::-1][:, :ATRAS]
    x = x - u @ (u.T @ x)
    s = (x * OLVIDA ** np.arange(x.shape[1])).sum(1)
    if quita == 0:
        x = np.log(ahora / c[:, -1]) / desvio
        s = s * OLVIDA + x - u @ (u.T @ x)
    s = np.clip(-s * np.sqrt(1 - OLVIDA**2), -3, 3)
    s = s - u @ (u.T @ s)
    w = s / desvio
    tope = max(TOPE, 1.5 / n)
    queda = 0.75 ** (quita - 1 + lleva) if quita else 1.0
    return k, np.clip(w / np.abs(w).sum(), -tope, tope) * queda


if __name__ == "__main__":
    c = inventa()
    # Desde la última vela, los pares han subido un 1 % y los que acaban en cinco han bajado un 0,5 %
    mueve = [1.01 if i % 2 == 0 else 0.995 if i % 5 == 0 else 1.0 for i in range(len(c))]
    for van, quedan, lleva in ((0, 71, 0.25), (30, 41, 0.5), (69, 2, 0.5), (71, 0, 0.5)):
        k, w = pesos(c, c[:, -1] * mueve, van, quedan, lleva)
        print(van, quedan, k, " ".join(f"{x:.12f}" for x in w[:4]), f"{np.abs(w).sum():.12f}")
