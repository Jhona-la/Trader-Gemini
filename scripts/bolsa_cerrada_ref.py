"""La regla de crates/strategy-core/src/bolsa_cerrada.rs escrita aparte, con numpy, sobre datos inventados.

Escribe los números que comprueba la prueba `lo_mismo_que_la_referencia`. Regla: PREREGISTRO_BOLSA_CERRADA.md.
"""

import numpy as np

ANTES, ATRAS, HORAS, MEMORIA, PASO, TOPE = 336, 48, 433, 8, 0.25, 0.05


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


def pesos(cierres, van, quedan):
    quita = max(0, 3 - quedan)
    van -= quita
    c = cierres[:, HORAS - quita - van - ANTES - 1 : HORAS - quita]
    r = np.diff(np.log(c))
    antes = r[:, :ANTES]
    desvio = antes.std(1)
    z = (antes - antes.mean(1, keepdims=True)) / desvio[:, None]
    n = len(c)
    valores, u = np.linalg.eigh(z @ z.T / ANTES)
    k = min(int((valores > (1 + np.sqrt(n / ANTES)) ** 2).sum()), n // 3)
    u = u[:, n - k :]
    x = (r / desvio[:, None])[:, ::-1][:, :ATRAS]
    x = x - u @ (u.T @ x)
    recuerda = [
        sum(PASO * (1 - PASO) ** j * 0.5 ** ((a - j) / MEMORIA) for j in range(min(van, a + 1)))
        for a in range(ATRAS)
    ]
    andado = 1 - (1 - PASO) ** van
    s = -(x * recuerda).sum(1) * np.sqrt(1 - 0.25 ** (1 / MEMORIA)) / andado
    s = np.clip(s, -3, 3)
    s = s - u @ (u.T @ s)
    w = s / desvio
    tope = max(TOPE, 1.5 / n)
    return k, np.clip(w / np.abs(w).sum(), -tope, tope) * andado * (1 - PASO) ** quita


if __name__ == "__main__":
    for van, quedan in ((1, 71), (30, 42), (71, 1)):
        k, w = pesos(inventa(), van, quedan)
        print(van, quedan, k, " ".join(f"{x:.12f}" for x in w[:4]), f"{np.abs(w).sum():.12f}")
