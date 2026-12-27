"""Minutos de tres días. Los cierres del minuto k se conocen al empezar k + 1."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aprende_abierta as aprende
import aprende_bolsa
import bolsa_abierta_ref as ref
import dias_abierta

DIA, SALTA = 1440, 120


def tres_dias():
    precio = np.full((5, 3 * DIA), 100.0)
    indice = precio.copy()
    precio[0, : DIA + 1] = np.nan
    empieza = DIA + SALTA
    for x in precio, indice:
        x[1, empieza:] *= 2 / 3
        x[2, empieza : empieza + 11] = np.linspace(135, 117.5, 11)
        x[2, empieza + 11 :] = 117.5
    precio[3, empieza:] *= 1.5
    precio[4] += 0.01 * (np.arange(3 * DIA) % 7)
    return precio, indice


def medidas(precio, indice, son, dia=1):
    tramo = slice((dia - 1) * DIA, (dia + 1) * DIA)
    return aprende.medidas(
        precio[:, tramo], indice[:, tramo], np.full((5, DIA), 2.5), np.full(5, 0.01),
        np.eye(5) + 0.1, np.full(5, 24e6), 20, son,
    )


class EntreSemana(unittest.TestCase):
    def test_comprobaciones_de_los_guiones(self):
        dias_abierta.comprueba()
        aprende_bolsa.comprueba()
        aprende.comprueba()

    def test_las_cero_no_ven_el_precio_de_las_cero_uno(self):
        p, i = tres_dias()
        antes, mas_tarde = medidas(p, i, [0, 62]).transpose(1, 0, 2)
        p[0, DIA + 1] = 101.25
        despues, ya_se_sabe = medidas(p, i, [0, 62]).transpose(1, 0, 2)
        np.testing.assert_array_equal(antes, despues)
        self.assertEqual(antes.tobytes(), despues.tobytes())
        self.assertTrue(np.isnan(antes[0]).all())
        self.assertTrue(np.isfinite(antes[1:]).all())
        self.assertNotEqual(mas_tarde[0, 7], ya_se_sabe[0, 7])

    def test_sin_precio_viejo_no_cuenta_para_nadie(self):
        p, i = tres_dias()
        i[0, :DIA] = np.nan
        p[0, DIA + 59] = 102
        x = medidas(p, i, [60, 61, 62])
        self.assertTrue(np.isnan(x[0, :2]).all())
        self.assertTrue(np.isfinite(x[0, 2]).all())
        p[0] = np.nan
        np.testing.assert_array_equal(x[1:, :2], medidas(p, i, [60, 61])[1:])
        self.assertTrue(np.isnan(ref.lleno(p[0])).all())

    def test_referencia_con_solo_los_cierres_que_ya_llegaron(self):
        p, i = tres_dias()
        i[0, :DIA] *= 0.98
        p[1, DIA + SALTA + 8 :] *= 1.001
        son = [0, 61, 62, SALTA + 10, SALTA + 11, SALTA + 65]
        x = medidas(p, i, son)
        for k, minuto in enumerate(son):
            fin = DIA + minuto
            y = ref.medidas(p[:, :fin], i[:, :fin], np.full(5, 2.5), np.full(5, 0.01),
                            np.eye(5) + 0.1, np.full(5, 24e6), (20 + minuto / 60) % 24)
            np.testing.assert_allclose(x[:, k], y, atol=1e-5)

    def test_desdoble_noticia_y_precio_solo(self):
        p, i = tres_dias()
        x = medidas(p, i, [SALTA, SALTA + 10, SALTA + 11, SALTA + 70, SALTA + 71])
        self.assertTrue(np.isfinite(x[1, :2]).all())
        self.assertTrue(np.isnan(x[1, 2:]).all())
        self.assertTrue(np.isfinite(x[[0, 2, 3, 4]]).all())
        self.assertTrue(np.isnan(medidas(p, i, [0], dia=2)[1]).all())
        # El mismo comienzo con un desenlace distinto no puede cambiar lo ya visto.
        p[1, DIA + SALTA + 10 :] = 85
        y = medidas(p, i, [SALTA, SALTA + 10, SALTA + 11])
        np.testing.assert_array_equal(x[:, :2], y[:, :2])
        self.assertTrue(np.isfinite(y[1]).all())

    def test_los_dos_sentidos_y_los_diez_minutos_enteros(self):
        for razon in (1.5, 2 / 3, 1.4, 1.6):
            p, i = tres_dias()
            t = DIA + SALTA
            for x in p, i:
                x[1, t:] = 100 * razon
            self.assertTrue(np.isnan(medidas(p, i, [SALTA + 11])[1]).all())
            i[1, t + 5] = np.nan
            self.assertTrue(np.isfinite(medidas(p, i, [SALTA + 11])[1]).all())

    def test_hace_falta_la_misma_fraccion_al_mismo_tiempo(self):
        p, i = tres_dias()
        t = DIA + SALTA
        for contrato, accion, retraso in [(1.5, 1.4, 0), (1.5, 1.5, 1), (1.5, 2 / 3, 0), (1.45, 1.45, 0)]:
            p[1, t:] = 100 * contrato
            i[1, t:] = 100
            i[1, t + retraso :] = 100 * accion
            self.assertTrue(np.isfinite(medidas(p, i, [SALTA + 12])[1]).all())

    def test_no_aprende_el_cambio_de_unidad_ni_rellena_la_entrada_del_futuro(self):
        p, i = tres_dias()
        medio = p[:, DIA - 1 : 2 * DIA - 1].copy()
        luego = medio.copy()
        luego[0, :5] = np.nan
        dia = dict(precio=p[:, :2 * DIA], indice=i[:, :2 * DIA], medio=medio, luego=luego,
                   desvio=np.full(5, 0.01), comunes=np.full((5, 1), 1 / np.sqrt(5)))
        for plazo in aprende.PLAZOS:
            y = aprende.lo_que_hizo(dia, plazo)
            self.assertTrue(np.isnan(y[0, :5]).all())
            self.assertTrue(np.isfinite(y[1:, :5]).all())
            self.assertTrue(np.isnan(y[1, SALTA - 1]))
            self.assertTrue(np.isfinite(y[2:, SALTA - 1]).all())

    def test_una_etiqueta_que_termina_al_cierre_tambien_puede_cruzar_el_salto(self):
        p = np.full((2, 2 * DIA), 100.0)
        p[0, -12:] /= 1.5
        medio = p[:, DIA - 1 : -1]
        dia = dict(precio=p, indice=p, medio=medio, luego=medio,
                   desvio=np.full(2, 0.01), comunes=np.ones((2, 1)))
        for plazo in aprende.PLAZOS:
            y = aprende.lo_que_hizo(dia, plazo)
            self.assertTrue(np.isnan(y[0, -plazo - 2]))
            self.assertEqual(y[1, -plazo - 2], 0)


if __name__ == "__main__":
    unittest.main()
