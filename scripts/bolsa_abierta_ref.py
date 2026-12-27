"""Lo que mira crates/strategy-core/src/bolsa_abierta.rs, escrito aparte con numpy, sobre datos inventados.

Escribe los números que comprueba la prueba `lo_mismo_que_la_referencia`. Regla:
PREREGISTRO_EL_PRECIO_DE_LA_ACCION_DE_VERDAD.md (Consejo, 26 dic 2026).
"""

import bolsa_cerrada_ref as cerrada
import numpy as np

SUELO, LARGA, SALTO = 0.1, 2880, 0.5
CONTRATOS, MINUTOS = 24, 1500
ESPERA = 10


def inventa():
    """Un movimiento común, otro de la acción y otro sólo del contrato, que se deshace. Con el azar de la otra prueba."""
    x, tamano = 26_122_026, 1 << 64

    def azar():
        nonlocal x
        x = (x * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407) % tamano
        return (x >> 33) / 2_147_483_648 - 0.5

    accion = [100.0 + 10 * i for i in range(CONTRATOS)]
    ruido = [0.0] * CONTRATOS
    precio, indice = np.zeros((2, CONTRATOS, MINUTOS))
    for k in range(MINUTOS):
        comun = 0.001 * azar()
        for i in range(CONTRATOS):
            accion[i] *= np.exp(comun * (1 + i / CONTRATOS) + 0.0005 * (1 + i % 3) * azar())
            ruido[i] = 0.95 * ruido[i] + 0.002 * azar()
            indice[i, k], precio[i, k] = accion[i], accion[i] * np.exp(ruido[i])
    # Uno calló un rato, a otro le falta la acción al principio y otro pegó un salto
    precio[2, 1200:1230] = np.nan
    indice[4, :700] = np.nan
    precio[5, -1] *= 1.05
    # Y otro junta diez acciones en una, y su índice se entera diez minutos después
    precio[7, 1400:] *= 10
    indice[7, 1410:] *= 10
    return precio, indice


def lleno(x):
    """Lo último que hubo. Antes del primer precio sigue sin saberse."""
    x = np.array(x, float)
    return x[np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x)), 0))]


def desdobles(precio, indice):
    """El minuto en que se confirma la fracción, nunca el del salto. Como Fraccion en Rust."""
    p, i = np.log(precio.astype("f8")), np.log(indice.astype("f8"))
    confirma = np.zeros(p.shape, bool)
    for c, k in zip(*np.nonzero(np.abs(np.diff(p)) > 0.3)):
        t, fin = k + 1, k + 1 + ESPERA
        a, b = p[c, t] - p[c, k], i[c, t] - i[c, k]
        razones = np.copysign(np.log([1.4, 1.5, 1.6]), a)
        if fin < p.shape[1] and any(abs(a - r) <= 0.01 and abs(b - r) <= 0.01 for r in razones):
            confirma[c, fin] = all(np.all(np.abs(x[c, t + 1 : fin + 1] - x[c, t]) <= 0.02) for x in (p, i))
    return confirma


def media(x, mitad):
    """Lo de hace `mitad` minutos pesa la mitad, y los huecos no cuentan."""
    if np.isfinite(x).sum() < min(mitad, 30):
        return np.nan
    pesan = 0.5 ** (np.arange(len(x))[::-1] / mitad) * np.isfinite(x)
    return (np.nan_to_num(x) * pesan).sum() / pesan.sum()


def cambia(x):
    """Lo que cambia cada minuto, sin los saltos que no pueden ser de verdad, y en qué minutos los hubo."""
    mueve = np.diff(x, axis=1)
    salta = np.abs(mueve) > SALTO
    return np.where(salta, 0, mueve), salta


def medidas(precio, indice, hueco, desvio, filtro, dinero, hora):
    """Las veintiocho, en un momento. `hueco`, medio hueco del libro en puntos básicos. `hora`, la de Nueva York. De los que
    cambiaron de unidad no valen, pero sí las de los demás."""
    minuto = desvio / 60**0.5
    p, i = np.log([lleno(x) for x in precio]), np.log(indice)
    (suyo, salta), (mueve, salta_indice) = cambia(p), cambia(i)
    aislado = ~np.isfinite(p[:, -61]) | desdobles(precio, indice).any(1)
    suyo = np.nan_to_num(suyo)
    z = np.clip(suyo / minuto[:, None], -30, 30)
    z[aislado] = 0
    hace = np.arange(z.shape[1])[::-1]
    movido = {1: z[:, -1]}
    for mitad in (5, 15, 60, 240, 480):
        movido[mitad] = z @ 0.5 ** (hace / mitad) * (1 - 0.25 ** (1 / mitad)) ** 0.5
    movido["larga"] = z @ (1 + hace / 5) ** -0.5 / ((1 / (1 + np.arange(LARGA) / 5)).sum()) ** 0.5
    ruido = {m: filtro @ x for m, x in movido.items()}

    def corta(x):
        return np.clip(x / minuto, -40, 40)

    separa = p - i
    lejos = [corta(separa[:, -1] - [media(x, mitad) for x in separa]) for mitad in (10, 60, 240)]
    unos = np.ones(len(p))
    x = np.stack(
        [
            *(-ruido[m] for m in (5, 15, 60, 240, 480, "larga")),
            -movido[5],
            -movido[60],
            -ruido[1],
            ruido[1] - movido[1],
            ruido[5] - movido[5],
            hueco,
            hueco / (minuto * 1e4),
            np.log10(dinero),
            minuto * 1e4,
            np.abs(z[:, -60:]).mean(1),
            np.abs(z[:, -5:]).mean() * unos,
            hora * unos,
            *(-x for x in lejos),
            -np.clip(separa[:, -1] * 1e4, -200, 200),
            *(corta(np.nansum(mueve[:, -n:], 1) / n**0.5) for n in (1, 5, 15)),
            -corta(suyo[:, -1] - mueve[:, -1]),
            np.clip(np.nansum(np.abs(mueve[:, -60:]), 1) / (np.abs(suyo[:, -60:]).sum(1) + 1e-9), 0, 3),
            -filtro @ np.where(aislado | (salta | salta_indice).any(1), 0, np.nan_to_num(lejos[1])),
        ],
        1,
    )
    x[aislado] = np.nan
    return x


def reparto(cierres):
    """De las horas de antes: lo que se mueve cada uno, y lo que lleva lo que se ha movido a lo que no explican los demás."""
    r = np.diff(np.log(cierres[:, -cerrada.ANTES - 1 :]))
    desvio = r.std(1)
    z = (r - r.mean(1, keepdims=True)) / desvio[:, None]
    return desvio, np.linalg.inv(z @ z.T / cerrada.ANTES + SUELO * np.eye(len(z)))


if __name__ == "__main__":
    desvio, filtro = reparto(cerrada.inventa())
    # Lunes 14 de septiembre de 2026 a la una de la mañana UTC: las nueve de la noche en Nueva York
    x = medidas(*inventa(), np.full(CONTRATOS, 2.5), desvio, filtro, np.full(CONTRATOS, 24e6), 21.0)
    for i in (0, 2, 5, 23):
        print(i, "[" + ", ".join(f"{v:.6f}" for v in x[i]) + "],")
