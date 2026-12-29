"""El último milisegundo de una página puede pertenecer a varios contratos."""

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pagos_bolsa as pagos  # noqa: E402


def fila(simbolo, ms, tipo="0.0001", **mas):
    return {"symbol": simbolo, "fundingTime": ms, "fundingRate": tipo, **mas}


class Pagos(unittest.TestCase):
    def baja(self, paginas, dias=1):
        self.pedidas = []

        def abre(url, timeout):
            partes = urlsplit(url)
            self.assertEqual((partes.scheme, partes.netloc, partes.path),
                             ("https", "fapi.binance.com", "/fapi/v1/fundingRate"))
            datos = parse_qs(partes.query)
            self.assertEqual(set(datos), {"startTime", "endTime", "limit"})
            self.assertEqual(datos["limit"], ["1000"])
            self.pedidas.append((int(datos["startTime"][0]), int(datos["endTime"][0])))
            pagina = next(respuestas)
            if isinstance(pagina, Exception):
                raise pagina
            return io.BytesIO(json.dumps(pagina).encode())

        respuestas = iter(paginas)
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(pagos.time, "sleep") as espera,
            contextlib.redirect_stderr(io.StringIO()) as aviso,
        ):
            rutas = [Path(d) / f"{i}.pagos" for i in range(dias)]
            peticiones = [(r, 100, 200) for r in rutas]
            self.sigue = pagos.completa(peticiones, abre, lambda ruta, como: como(ruta))
            self.aviso = aviso.getvalue()
            self.esperas = espera.call_args_list
            return [json.loads(r.read_text()) if r.exists() else None for r in rutas]

    def test_repite_el_instante_partido_sin_cobrar_dos_veces(self):
        primera = [fila(str(i), 100) for i in range(999)] + [fila("A", 120)]
        segunda = [fila("A", 120), fila("B", 120, "-0.0002"), fila("A", 200, "0")]
        [datos] = self.baja([primera, segunda])
        self.assertEqual(self.pedidas, [(100, 200), (120, 200)])
        self.assertEqual(self.esperas, [mock.call(pagos.ESPERA)] * 2)
        self.assertEqual(datos["0"], [[0, 0.0001, None]])
        self.assertEqual(datos["A"], [[20, 0.0001, None], [100, 0.0, None]])
        self.assertEqual(datos["B"], [[20, -0.0002, None]])
        self.assertFalse(self.aviso)

    def test_horario_no_admite_ocho_horas_ni_cola_larga(self):
        hora = 3_600_000
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "cierre.tratos"
            ruta.write_bytes(struct.pack("<8sQII32s5392xII", b"TRATOS1\0", 0, 10, 1, b"A", 2, 0))
            serie = [[h * hora, 0., None] for h in (1, 2, 3)]
            pagos.comprueba(ruta, {"A": serie}, 4 * hora + 1000)
            for filas, fin in [(serie + [[11 * hora, 0., None]], 11 * hora), (serie, 4 * hora + 1001)]:
                with self.assertRaisesRegex(ValueError, "A"):
                    pagos.comprueba(ruta, {"A": filas}, fin)

    def test_no_pasa_de_cien_peticiones_cada_cinco_minutos(self):
        # Es lo que deja Binance con más de doscientos por página
        self.assertGreaterEqual(100 * pagos.ESPERA, 300)

    def test_el_precio_de_marca_y_el_pago_del_dividendo(self):
        """El caso que debe fallar: el segundo pago del mismo instante, por el dividendo, tomado por un dato repetido."""
        normal = fila("A", 120, "0.0001", markPrice="50.5", rateType="Regular")
        extra = fila("A", 120, "-0.012", markPrice="50.5", rateType="Special")
        [datos] = self.baja([[normal, extra, fila("A", 160, markPrice=""), fila("B", 160, markPrice="7")]])
        self.assertEqual(datos["B"], [[60, 0.0001, 7.0]])
        [[ms, tipo, marca], otro] = datos["A"]
        self.assertEqual((ms, marca, otro), (20, 50.5, [60, 0.0001, None]))
        self.assertAlmostEqual(tipo, -0.0119)
        otra = {**extra, "markPrice": "51"}
        for mala in ([normal, normal], [normal, otra], *([fila("A", 120, markPrice=m)] for m in ("-1", "inf", True))):
            self.assertEqual(self.baja([mala]), [None])

    def test_no_publica_huecos_duplicados_ni_datos_rotos(self):
        pago = fila("A", 120)
        for pagina in ([], [pago, pago], [pago, fila("A", 120, "-0.01")], [fila("A", 201)],
                       [fila("A", 111, "nan")], [pago, fila("B", 110)], [{}], {"code": -1}):
            with self.subTest(pagina=pagina):
                self.assertEqual(self.baja([pagina]), [None])
                self.assertIn("0.pagos", self.aviso)

    def test_mil_en_un_instante_no_ocultan_otro_contrato(self):
        llena = [fila(str(i), 120) for i in range(1000)]
        def abre(url, timeout):
            consulta = parse_qs(urlsplit(url).query)
            simbolo = consulta.get("symbol")
            pagina = llena if not simbolo else [fila(simbolo[0], 120), fila(simbolo[0], 200)]
            return io.BytesIO(json.dumps(pagina).encode())

        with tempfile.TemporaryDirectory() as d, mock.patch.object(pagos.time, "sleep"):
            ruta = Path(d) / "cierre.pagos"
            ruta.with_suffix(".tratos").write_bytes(struct.pack("<8sQII", b"TRATOS1\0", 0, 1, 2) +
                b"".join(struct.pack("<32s5392xII", s, 2, 0) for s in (b"0", b"1000")))
            pagos.completa([(ruta, 100, 200)], abre, lambda r, escribe: escribe(r))
            self.assertTrue(ruta.exists(), "no se resolvió el instante saturado")
            datos = json.loads(ruta.read_text())
            self.assertEqual(set(datos), {"0", "1000"})
            for serie in datos.values():
                self.assertEqual([p[0] for p in serie], [20, 100])

    def test_corte_sin_avance_o_a_mitad_no_publica(self):
        llena = [fila(str(i), 120) for i in range(1000)]
        for segunda in (llena, [], OSError("corte"), [fila("0", 120, "0.9")]):
            self.assertEqual(self.baja([llena, segunda]), [None])
            self.assertIn("0.pagos", self.aviso)

    def test_no_pide_mas_de_las_que_puede(self):
        paginas = [[fila(str(i), ms) for ms in (100 + k, 101 + k) for i in range(500)] for k in range(9)]
        with mock.patch.object(pagos, "PETICIONES", 8):
            self.assertEqual(self.baja(paginas), [None])
        self.assertEqual((len(self.pedidas), len(self.esperas)), (8, 8))
        self.assertIn("0.pagos", self.aviso)

    def test_un_cierre_de_fiesta_cabe_entero(self):
        paginas = [[fila(str(i), ms) for ms in (100 + k, 101 + k) for i in range(500)] for k in range(16)]
        [datos] = self.baja([*paginas, paginas[-1][500:]])
        self.assertEqual(len(datos["0"]), 17)

    def test_el_bloqueo_para_tambien_el_siguiente_dia(self):
        for codigo in (418, 429):
            error = HTTPError("https://ejemplo.invalid", codigo, "alto", {}, None)
            self.assertEqual(self.baja([error], 2), [None, None])
            self.assertFalse(self.sigue)
            self.assertEqual(len(self.pedidas), 1)
            self.assertIn(str(codigo), self.aviso)

    def test_cambia_de_ocho_a_cuatro(self):
        hora = 3_600_000
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "cierre.tratos"
            ruta.write_bytes(struct.pack("<8sQII32s5392xII", b"TRATOS1\0", 0, 32, 1, b"A", 2, 0))
            serie = [[h * hora, 0., None] for h in (8, 16, 20, 24, 28, 32)]
            pagos.comprueba(ruta, {"A": serie}, 33 * hora)
            del serie[3]
            with self.assertRaisesRegex(ValueError, "A"):
                pagos.comprueba(ruta, {"A": serie}, 33 * hora)

    def test_un_contrato_ausente_o_con_un_hueco_no_es_un_cero(self):
        hora = 3_600_000
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "20261219.tratos"
            con_trato = struct.pack("<32s5392xII12x", b"UNO", 2, 1)
            otro = struct.pack("<32s5392xII", b"DOS", 2, 0)
            ruta.write_bytes(struct.pack("<8sQII", b"TRATOS1\0", 0, 48, 2) + con_trato + otro)
            serie = [[h * hora, 0.0, None] for h in range(1, 50, 8)]
            datos = {"UNO": serie}
            with self.assertRaisesRegex(ValueError, "DOS"):
                pagos.comprueba(ruta, datos, 49 * hora)
            datos["DOS"] = serie[:2] + serie[3:]
            with self.assertRaisesRegex(ValueError, "DOS"):
                pagos.comprueba(ruta, datos, 49 * hora)
            datos["DOS"] = [[h * hora, 0.0, None] for h in range(1, 50, 4) if h != 17]
            with self.assertRaisesRegex(ValueError, "DOS"):
                pagos.comprueba(ruta, datos, 49 * hora)
            datos["DOS"] = serie
            pagos.comprueba(ruta, datos, 49 * hora)
