import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from puerta_lineas_cambiadas import TramoFmt, main


BASE_RUST = 'fn main() {\n    let x=1;\n}\n'
SALIDA_RUSTFMT = 'fn main() {\n    let x = 1;\n}\n'


class PruebasGuardiaFmt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / 'repo'
        self.repo.mkdir()
        self.archivo = self.repo / 'src.rs'
        self.rustfmt = shutil.which('rustfmt')

    def _preparar_git(self, contenido_base, contenido_actual):
        subprocess.run(['git', 'init', '-q'], cwd=self.repo, check=True)
        self.archivo.write_text(contenido_base, encoding='utf-8')
        subprocess.run(['git', 'add', 'src.rs'], cwd=self.repo, check=True)
        subprocess.run(
            ['git', '-c', 'user.name=t', '-c', 'user.email=t@t',
             'commit', '-qm', 'base'],
            cwd=self.repo, check=True,
        )
        self.archivo.write_text(contenido_actual, encoding='utf-8')
        cwd_original = os.getcwd()
        self.addCleanup(os.chdir, cwd_original)
        os.chdir(self.repo)

    def test_acepta_archivo_ya_formateado(self):
        if not self.rustfmt:
            self.skipTest('rustfmt no disponible')
        self._preparar_git(BASE_RUST, SALIDA_RUSTFMT)
        with patch('puerta_lineas_cambiadas.medir_fmt', return_value=([], [])):
            rc = main(['--base', 'HEAD', '--solo', 'fmt'])
        self.assertEqual(rc, 0)
        self.assertEqual(self.archivo.read_text(encoding='utf-8'), SALIDA_RUSTFMT)

    def test_arregla_con_la_salida_real_de_rustfmt(self):
        if not self.rustfmt:
            self.skipTest('rustfmt no disponible')
        self._preparar_git('fn main() {\n}\n', BASE_RUST)
        tramo = TramoFmt('src.rs', 2, 2, '    let x=1;\n', '    let x = 1;\n')
        with patch(
            'puerta_lineas_cambiadas.medir_fmt',
            side_effect=[([tramo], []), ([], [])],
        ):
            rc = main(['--base', 'HEAD', '--solo', 'fmt', '--arreglar'])
        self.assertEqual(rc, 0)
        self.assertEqual(self.archivo.read_text(encoding='utf-8'), SALIDA_RUSTFMT)

    def test_rechaza_candidato_que_difiere_de_rustfmt(self):
        self._preparar_git('fn main() {\n}\n', BASE_RUST)
        tramo = TramoFmt('src.rs', 2, 2, '    let x=1;\n', '    let x = 1;\n')
        candidato = SALIDA_RUSTFMT + 'fn extra() {}\n'
        salida = io.StringIO()
        with patch(
            'puerta_lineas_cambiadas.medir_fmt',
            side_effect=[([tramo], []), ([], [])],
        ), patch(
            'puerta_lineas_cambiadas._rustfmt_stdout',
            side_effect=[SALIDA_RUSTFMT, candidato],
        ), redirect_stdout(salida):
            rc = main(['--base', 'HEAD', '--solo', 'fmt', '--arreglar'])
        self.assertEqual(rc, 2)
        self.assertIn('no coincide con el archivo formateado completo', salida.getvalue())
        self.assertEqual(self.archivo.read_text(encoding='utf-8'), BASE_RUST)

    def test_rechaza_si_rustfmt_falla(self):
        self._preparar_git('fn main() {\n}\n', BASE_RUST)
        tramo = TramoFmt('src.rs', 2, 2, '    let x=1;\n', '    let x = 1;\n')
        salida = io.StringIO()
        with patch(
            'puerta_lineas_cambiadas.medir_fmt',
            side_effect=[([tramo], []), ([], [])],
        ), patch(
            'puerta_lineas_cambiadas._rustfmt_stdout',
            side_effect=RuntimeError('error de prueba'),
        ), redirect_stdout(salida):
            rc = main(['--base', 'HEAD', '--solo', 'fmt', '--arreglar'])
        self.assertEqual(rc, 2)
        self.assertIn('error de prueba', salida.getvalue())
        self.assertEqual(self.archivo.read_text(encoding='utf-8'), BASE_RUST)


if __name__ == '__main__':
    unittest.main()
