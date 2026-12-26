"""La regla de crates/strategy-core/src/bolsa_cerrada.rs escrita aparte, con numpy, sobre datos inventados.

Escribe los números que comprueba la prueba `lo_mismo_que_la_referencia`. Reglas: PREREGISTRO_BOLSA_CERRADA.md,
PREREGISTRO_BOLSA_CERRADA_AL_MINUTO.md, PREREGISTRO_EL_FILTRO_DE_WIENER.md y PREREGISTRO_AGUANTAR_HASTA_QUE_ABRE.md.
"""

import numpy as np

ANTES, ATRAS, HORAS, OLVIDA = 336, 48, 433, 0.5 ** (1 / 8)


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


def pesos(cierres, ahora, van, tope):
    """`van`, horas de cierre acabadas. `tope`, la parte del total que puede llevar un contrato."""
    c = cierres[:, HORAS - van - ANTES - 1 :]
    r = np.diff(np.log(c))
    antes = r[:, :ANTES]
    desvio = antes.std(1)
    z = (antes - antes.mean(1, keepdims=True)) / desvio[:, None]
    n = len(c)
    x = (r / desvio[:, None])[:, ANTES:][:, ::-1][:, :ATRAS]
    movido = (x * OLVIDA ** (1 + np.arange(x.shape[1]))).sum(1) + np.log(ahora / c[:, -1]) / desvio
    # Lo que a cada uno no le explican los demás: Wiener, con una desviación de ruido propio
    w = -np.linalg.solve(z @ z.T / ANTES + np.eye(n), movido) / desvio
    tope = max(tope, 1.5 / n)
    return np.clip(w / np.abs(w).sum(), -tope, tope)


if __name__ == "__main__":
    c = inventa()
    # Desde la última vela, los pares han subido un 1 % y los que acaban en cinco han bajado un 0,5 %
    mueve = [1.01 if i % 2 == 0 else 0.995 if i % 5 == 0 else 1.0 for i in range(len(c))]
    for van, tope in ((0, 0.05), (30, 0.08), (71, 0.05)):
        w = pesos(c, c[:, -1] * mueve, van, tope)
        print(van, tope, " ".join(f"{x:.12f}" for x in w[:4]), f"{np.abs(w).sum():.12f}")
