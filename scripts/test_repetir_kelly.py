"""Ejecutar con python -B -m unittest discover -s scripts -p test_repetir_kelly.py."""
import csv
import io
import json
import math
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import repetir_kelly as k


class PruebasKelly(unittest.TestCase):
    def test_racha_perfecta_y_tope_que_oculta_la_diferencia_en_el_legado(self):
        h = k.Historial()
        for _ in range(3):
            h.cerrar(1, 3)
        corta = h.fracciones(techo=0.10)
        for _ in range(297):
            h.cerrar(1, 3)
        larga = h.fracciones(techo=0.10)
        self.assertEqual((corta[1], larga[1]), (0.10, 0.10))
        self.assertLess(corta[3], larga[3])

    def test_sin_dato_es_distinto_de_abstenerse(self):
        h = k.Historial()
        for _ in range(3):
            self.assertIsNone(h.fracciones()[3])
            h.cerrar(-1, 1)
        self.assertEqual(h.fracciones()[3], 0.0)
        cuenta = k.Cuenta(50, 50)
        for f in (None, 0.0, 0.0001):
            cuenta.abrir(f, 100)
        self.assertEqual((cuenta.sin_dato, cuenta.abstenciones, cuenta.no_caben), (1, 1, 1))

    def test_una_racha_no_pasa_a_otra_moneda(self):
        serie = [k.Cierre(i, s, 100, 100, 1) for i, s in enumerate("AAABABBB")]
        cuentas = k.repetir(serie, 200, False)
        self.assertEqual(cuentas[3].sin_dato, 6)

    def test_el_resultado_del_cierre_no_elige_su_propio_tamano(self):
        previas = [k.Cierre(i, "A", 100, 100, 1) for i in range(12)]

        def saldo(neto):
            ultimo = k.Cierre(12, "A", 100, 10, neto)
            return k.repetir(previas + [ultimo], 200, False)[3].saldo

        self.assertAlmostEqual(saldo(1) - saldo(0), 1)
        self.assertAlmostEqual(saldo(0) - saldo(-1), 1)

    def test_lote_minimo_y_tope_admitido(self):
        c = k.Cuenta(50, 50)
        self.assertEqual(c.abrir(0.1, 100, 4.999), 0)
        self.assertEqual(c.abrir(0.1, 100, 5), 5)
        self.assertEqual(c.abrir(0.1, 100, 5.999), 5)
        self.assertEqual(c.abrir(0.1, 100), 150)
        self.assertEqual(c.no_caben, 1)

    def test_no_crece_la_exposicion_aunque_los_saldos_se_separen(self):
        menor, mayor = k.Cuenta(50, 50), k.Cuenta(200, 200)
        self.assertEqual(menor.abrir(0.20, 100, 30, 100), 15)
        self.assertEqual(mayor.abrir(0.20, 100, 30, 100), 30)

    def test_caida_desde_el_maximo_y_ruina_absorbente(self):
        c = k.Cuenta(100, 100)
        c.cerrar(100, 0.2)
        c.cerrar(120, -0.25)
        self.assertAlmostEqual(c.caida, 0.25)
        self.assertAlmostEqual(math.log(c.saldo / 100), math.log(1.2) + math.log(0.75))
        c.cerrar(180, -0.6)
        self.assertEqual((c.caida, c.saldo, c.abrir(0.1, 100)), (1, 0, 0))

    def diario(self, *filas):
        with patch.object(Path, "open", return_value=io.StringIO("\n".join(map(json.dumps, filas)))):
            return k.leer(Path("trade_fills.jsonl"))

    def test_diario_ordenado_sin_duplicar_comision_ni_tomar_tp_como_sl(self):
        fila = dict(ts=2, sym="ETHUSDT", entry=100, qty=2, pnl_gross=2, fees=0.2, net=1.8)
        serie = self.diario({"kind": "ENTRY"}, fila, fila, dict(fila, ts=1, funding=-0.1, stop=150))
        self.assertEqual([c.ts for c in serie], [1, 2])
        self.assertAlmostEqual(serie[0].neto, 1.9)
        self.assertAlmostEqual(serie[1].neto, 1.78)
        self.assertEqual(self.diario(dict(fila, sym="FULLUSDT"), dict(fila, entry=None)), [])
        with self.assertRaises(ValueError):
            self.diario(dict(fila, net=2))

    def test_un_resumen_no_inventa_cierres(self):
        resumen = dict(alpha=201, beta=101, avg_win=2, avg_loss=1)
        with patch.object(Path, "read_text", return_value=json.dumps(resumen)):
            self.assertEqual(k.leer(Path("kelly_envelope.json")), [])

    def test_las_cuatro_reglas_y_los_tres_capitales(self):
        def filas(serie):
            salida = io.StringIO()
            with redirect_stderr(io.StringIO()):
                k.tabla(serie, salida)
            return list(csv.DictReader(io.StringIO(salida.getvalue())))

        resultados = filas([])
        self.assertEqual(resultados, filas(list(k.simulados())[:99]))
        self.assertEqual(len(resultados), 12)
        self.assertEqual({(r["regla"], int(r["capital_usd"])) for r in resultados},
                         {(regla, capital) for regla in k.REGLAS for capital in k.CAPITALES})
        for fila in resultados:
            self.assertEqual(fila["origen"], "simulados_semilla_7")
            total = sum(int(fila[x]) for x in ("sin_dato", "abstenciones", "no_caben", "ejecutadas"))
            self.assertEqual(total, 1000)
            self.assertAlmostEqual(math.exp(float(fila["crecimiento_log_neto"])),
                                   float(fila["saldo_final_usd"]) / int(fila["capital_usd"]), places=7)
        self.assertEqual(filas(list(k.simulados())[:100])[0]["origen"], "archivo")


if __name__ == "__main__":
    unittest.main()
