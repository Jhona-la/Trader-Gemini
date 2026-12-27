"""Un contrato al que Binance no le publica un día: mientras se espera no se hace nada, y después se queda fuera."""

import struct
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cierres_bolsa as cb  # noqa: E402

EMPIEZA, VUELVE = pd.Timestamp("2026-12-19 01:00"), pd.Timestamp("2026-12-21 01:00")
DURA = 48 * 60


def horas_de(simbolo, dia):
    azar = np.random.default_rng([ord(simbolo[0]), dia.dayofyear])
    return np.stack([100 * np.exp(np.cumsum(azar.normal(0, 0.01, 24))), np.full(24, 1e9)])


def tratos_de(simbolo, empieza, dura):
    if simbolo == "BUSDT":
        return None
    filas = np.array([(60_000, 10_000, 5.0)], cb.OPERACION)
    minutos = np.full(dura + 60, np.nan)
    minutos[1] = 100.0
    return 2, filas, minutos


class Falta(unittest.TestCase):
    def cierre(self, espera):
        with (
            mock.patch.object(cb.dias, "horas_de", horas_de),
            mock.patch.object(cb, "tratos_de", tratos_de),
            ThreadPoolExecutor(2) as hilos,
        ):
            return cb.un_cierre(EMPIEZA, VUELVE, ["AUSDT", "BUSDT", "CUSDT"], hilos, espera)

    def test_mientras_se_espera_no_se_hace(self):
        self.assertIsNone(self.cierre(True))

    def test_despues_no_entra(self):
        aprende, repite = self.cierre(False)
        self.assertEqual(aprende["precio"].shape, (2, DURA + 61))
        self.assertEqual({len(aprende[k]) for k in ("desvio", "filtro", "dinero")}, {2})
        self.assertEqual(struct.unpack("<QII", repite[0][8:])[2], 2)
        self.assertEqual([x.rstrip(b"\0") for x in repite[1::4]], [b"AUSDT", b"CUSDT"])


if __name__ == "__main__":
    unittest.main()
