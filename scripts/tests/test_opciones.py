"""docs/OPCIONES_DE_LA_CARTERA.md y src/cartera_viva/opciones.rs dicen las mismas TG_CARTERA_ que lee el código. De Devin."""
import re
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
PAGINA = RAIZ / "docs/OPCIONES_DE_LA_CARTERA.md"
GUARDA = RAIZ / "src/cartera_viva/opciones.rs"
NOMBRE = re.compile(r"TG_CARTERA_[A-Z0-9_]*[A-Z0-9]")
# La pone el lanzador, no el programa
DEL_LANZADOR = {"TG_CARTERA_VIGIA"}


def leidas():
    """Las que lee el programa: el binario, el motor y su carpeta, sin la guarda ni los comentarios."""
    archivos = [RAIZ / "src/bin/cartera_seis.rs", RAIZ / "src/cartera_viva.rs"]
    archivos += [f for f in (RAIZ / "src/cartera_viva").rglob("*.rs") if f != GUARDA]
    lineas = (x for f in archivos for x in f.read_text(encoding="utf-8").splitlines())
    return {n for x in lineas if not x.lstrip().startswith("//") for n in NOMBRE.findall(x)}


def diferencia(texto):
    dice = set(NOMBRE.findall(texto)) - DEL_LANZADOR
    return sorted(leidas() ^ dice)


class Opciones(unittest.TestCase):
    def test_la_pagina_las_dice_todas(self):
        self.assertEqual(diferencia(PAGINA.read_text(encoding="utf-8")), [])

    def test_la_guarda_las_conoce_todas(self):
        texto = GUARDA.read_text(encoding="utf-8")
        self.assertEqual(diferencia(texto[: texto.index("#[cfg(test)]")]), [])

    def test_relevo_es_interruptor(self):
        texto = GUARDA.read_text(encoding="utf-8")
        interruptores = texto.split("const INTERRUPTORES", 1)[1].split("];", 1)[0]
        self.assertIn("TG_CARTERA_RELEVO", NOMBRE.findall(interruptores))
        self.assertIn("TG_CARTERA_RELEVO", leidas())

    def test_si_falta_o_sobra_una_se_dice_cual(self):
        texto = PAGINA.read_text(encoding="utf-8")
        self.assertEqual(diferencia(texto.replace("BOLSA_VUELVE", "")), ["TG_CARTERA_BOLSA_VUELVE"])
        self.assertEqual(diferencia(texto + "TG_CARTERA_INVENTADA"), ["TG_CARTERA_INVENTADA"])


if __name__ == "__main__":
    unittest.main()
