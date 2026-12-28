"""Un contrato al que Binance no le publica un día: mientras se espera no se hace nada, y después se queda fuera."""

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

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
    def cierre(self, espera, son=("AUSDT", "BUSDT", "CUSDT")):
        with (
            mock.patch.object(cb.dias, "horas_de", horas_de),
            mock.patch.object(cb, "tratos_de", tratos_de),
            ThreadPoolExecutor(2) as hilos,
        ):
            return cb.un_cierre(EMPIEZA, VUELVE, list(son), hilos, espera)

    def test_mientras_se_espera_no_se_hace(self):
        self.assertIsNone(self.cierre(True))

    def test_despues_no_entra(self):
        aprende, repite = self.cierre(False)
        self.assertEqual(aprende["precio"].shape, (2, DURA + 61))
        self.assertEqual({len(aprende[k]) for k in ("desvio", "filtro", "dinero")}, {2})
        self.assertEqual(struct.unpack("<QII", repite[0][8:])[2], 2)
        self.assertEqual([x.rstrip(b"\0") for x in repite[1::4]], [b"AUSDT", b"CUSDT"])

    def test_si_faltan_todos_se_hace_el_siguiente(self):
        self.assertEqual(self.cierre(False, ["BUSDT"]), ())
        semana = pd.Timedelta(days=7)
        dos = [(EMPIEZA, VUELVE), (EMPIEZA + semana, VUELVE + semana)]
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(cb.dias, "comprueba"),
            mock.patch.object(cb, "contratos_de", lambda _: []),
            mock.patch.object(cb, "cierres", lambda _: dos),
            mock.patch.object(cb, "un_cierre", side_effect=[(), ({"empieza": 1}, [b"x"])]),
            mock.patch.object(cb, "urlopen", side_effect=OSError("sin pagos")),
            mock.patch.object(cb.pagos_bolsa.time, "sleep"),
            contextlib.redirect_stdout(io.StringIO()) as dice,
            contextlib.redirect_stderr(io.StringIO()) as avisa,
        ):
            cb.main("x.json", d, "20261212")
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["20261226.npz", "20261226.tratos"])
        self.assertEqual(dice.getvalue(), "20261226\n")
        self.assertIn("20261219", avisa.getvalue())
        self.assertIn("20261226.pagos", avisa.getvalue())

    def test_los_tratos_de_un_cierre_repasado_vuelven_si_se_piden(self):
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(cb.dias, "comprueba"),
            mock.patch.object(cb, "contratos_de", return_value=[]),
            mock.patch.object(cb, "cierres", return_value=[(EMPIEZA, VUELVE)]),
            mock.patch.object(cb, "un_cierre", return_value=({"empieza": 1}, [b"tratos"])) as hace,
            mock.patch.object(cb, "urlopen", side_effect=OSError("sin pagos")),
            mock.patch.object(cb.pagos_bolsa.time, "sleep"),
            contextlib.redirect_stdout(io.StringIO()) as dice,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            npz = Path(d) / "20261219.npz"
            npz.write_bytes(b"hecho")
            cb.main("x", d, "20261219")
            self.assertFalse(hace.called)
            for _ in range(2):
                cb.main("x", d, "20261219", "20261219")
            self.assertEqual(hace.call_count, 1)
            self.assertEqual(npz.with_suffix(".tratos").read_bytes(), b"tratos")
            self.assertEqual(npz.read_bytes(), b"hecho")
        self.assertEqual(dice.getvalue(), "")

    def test_completa_un_cierre_hecho_sin_tocar_lo_demas(self):
        desde = EMPIEZA.value // 10**6
        hasta = desde + 49 * 3_600_000
        ms = [h * 3_600_000 for h in range(1, 50, 8)]
        filas = [{"symbol": "AUSDT", "fundingTime": desde + t, "fundingRate": "-0.0001"} for t in ms]
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(cb.dias, "comprueba"),
            mock.patch.object(cb, "contratos_de", return_value=[]),
            mock.patch.object(cb, "cierres", return_value=[(EMPIEZA, VUELVE)]),
            mock.patch.object(cb, "un_cierre", side_effect=AssertionError("rehecho")),
            mock.patch.object(cb, "urlopen", return_value=io.BytesIO(json.dumps(filas).encode())) as abre,
            mock.patch.object(cb.pagos_bolsa.time, "sleep"),
            contextlib.redirect_stdout(io.StringIO()) as dice,
        ):
            ruta = Path(d) / "20261219.npz"
            ruta.write_bytes(b"hecho")
            cb.main("x", d, "20261219")
            cb.main("x", d, "20261219")
            self.assertTrue(ruta.with_suffix(".pagos").is_file())
            self.assertEqual(json.loads(ruta.with_suffix(".pagos").read_text()), {"AUSDT": [[t, -0.0001, None] for t in ms]})
            self.assertEqual(ruta.read_bytes(), b"hecho")
            self.assertFalse(ruta.with_suffix(".tratos").exists())
            self.assertEqual(abre.call_count, 1)
            self.assertIn(f"startTime={desde}&endTime={hasta}", abre.call_args.args[0])
            self.assertEqual(dice.getvalue(), "")

    def test_si_binance_pide_que_se_espere_se_acaba_con_error_y_sin_preguntar_mas(self):
        """El caso que debe fallar: salir con un cero callado, y `repasa_cierre` volvía a llamar, y a preguntar, una vez por cada
        cierre sin contar."""
        semana = pd.Timedelta(days=7)
        dos = [(EMPIEZA, VUELVE), (EMPIEZA + semana, VUELVE + semana)]
        for codigo in (418, 429):
            no = HTTPError("https://fapi", codigo, "espera", {}, io.BytesIO())
            with (
                self.subTest(codigo),
                tempfile.TemporaryDirectory() as d,
                mock.patch.object(cb.dias, "comprueba"),
                mock.patch.object(cb, "contratos_de", return_value=[]),
                mock.patch.object(cb, "cierres", return_value=dos),
                mock.patch.object(cb, "un_cierre", return_value=({"empieza": 1}, [b"tratos"])),
                mock.patch.object(cb, "urlopen", side_effect=no) as abre,
                mock.patch.object(cb.pagos_bolsa.time, "sleep"),
                contextlib.redirect_stdout(io.StringIO()) as dice,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as sale:
                    cb.main("x", d, "20261219")
                self.assertNotIn(sale.exception.code, (None, 0))
                self.assertEqual(abre.call_count, 1)
                self.assertEqual(dice.getvalue(), "")
                # Lo que ya se bajó no se pide otra vez cuando se pueda
                self.assertTrue((Path(d) / "20261226.tratos").is_file())


if __name__ == "__main__":
    unittest.main()
