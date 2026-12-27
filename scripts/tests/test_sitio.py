"""La entrada, los dos desenlaces y lo que cada bosque podía saber."""

import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aprende_abierta as aprende
import dias_abierta as dias


@contextmanager
def en_lugar_de(nombre, falso):
    """Sólo ese módulo. patch.dict(sys.modules) olvidaría también los trozos de numpy que se carguen dentro."""
    suyo = sys.modules.get(nombre)
    sys.modules[nombre] = falso
    try:
        yield
    finally:
        if suyo is None:
            del sys.modules[nombre]
        else:
            sys.modules[nombre] = suyo


class Libro(unittest.TestCase):
    def test_ampliar_un_dia_respeta_el_libro_original_y_el_escalon_de_cada_contrato(self):
        # Sin red ni procesos. Las dos primeras columnas del libro se siguen calculando en doble precisión.
        class Local:
            map = staticmethod(map)

        fecha = pd.Timestamp("2026-10-06")
        inicio = fecha.value // 10**6
        tratos = pd.DataFrame({5: [inicio, inicio + 100, inicio + 62_000],
                               1: [99.99, 100.02, 100.01], 2: [1, 2, 3], 6: [True, False, True]})
        velas = np.stack([np.linspace(100., 101., 24), np.full(24, 1e6)])
        with (patch.object(dias, "trae", return_value=tratos),
              patch.object(dias, "horas_de", return_value=velas),
              patch.object(dias, "minutos_de", return_value=np.full(1440, 100.))):
            args = fecha, ["A", "B"], Local(), Local()
            viejo = dias.un_dia(*args)
            nuevo = dias.un_dia(*args, {"A": .01, "B": .03})
        for campo in viejo:
            self.assertEqual(viejo[campo].tobytes(), nuevo[campo].tobytes(), campo)
        np.testing.assert_allclose(nuevo["orden"][:, 1], [[100, 100.01], [99.99, 100.02]], atol=1e-5)

    def test_no_confunde_el_retraso_de_la_orden_con_el_reloj_de_los_dolares(self):
        # El primer cuarto del minuto 1 tiene 200 vendidos antes de que llegue
        # la orden y 99 después. El trato de las 75.500 ya es del segundo.
        fecha = pd.Timestamp("2026-10-06")
        tratos = pd.DataFrame({
            5: fecha.value // 10**6 + np.array([0, 300, 60499, 60500, 75500, 91000, 120499, 120500]),
            1: [100, 103, 100, 99, 101, 102, 104, 97],
            2: [1, 1, 2, 1, 4, 1, 1, 3],
            6: [True, False, True, True, True, False, False, True],
        })
        with patch.object(dias, "trae", return_value=tratos.iloc[::-1]):
            antiguo = dias.libro(("ALGO", fecha))
            r = dias.libro(("ALGO", fecha), True)
        np.testing.assert_array_equal(antiguo, r[:, :3].reshape(1440, 4, 3)[:, :2].T)
        dia = dias.minutos(r[None], [1])
        np.testing.assert_array_equal(dia["orden"][0, 1], [101, 102])
        np.testing.assert_array_equal(dia["cruce"][0, 1], [99, 102])
        np.testing.assert_allclose(dia["dolares"][0, 1], [89.7, 0])
        self.assertEqual(dia["minimo"][0, 1], 99)
        self.assertEqual(dia["maximo"][0, 1], 104)
        self.assertTrue(np.isnan(dia["cruce"][0, 3]).all())

    def test_tocar_no_es_pasar_y_dos_escalones_no_bastan(self):
        r = np.full((1, 5760, 8), np.nan, "f4")
        r[0, :4, :2] = [100, 102]
        r[0, :4, 3:7] = [[100, 102, 10, 20], [99, 103, 30, 40],
                          [100, 104, 50, 60], [98, 102, 70, 80]]
        r[0, -1, 3:7] = [1, 2, 3, 4]
        dia = dias.minutos(r, [1])
        np.testing.assert_array_equal(dia["orden"][0, 0], [100, 102])
        np.testing.assert_allclose(dia["dolares"][0, 0], [36, 24])
        self.assertTrue(np.isnan(dia["cruce"][0, -1]).all())


def ejemplo(n=1):
    """Desviación por minuto de diez pb y un hueco de dos céntimos."""
    forma = n, 1440
    return dict(orden=np.tile([100., 100.02], (*forma, 1)), punto=np.full((n, 1441), 100.),
                minimo=np.full(forma, np.nan), maximo=np.full(forma, np.nan), hueco=np.ones(forma),
                dolares=np.zeros((*forma, 2)), dolares_salida=np.zeros((*forma, 2)),
                cruce=np.full((*forma, 2), np.nan), dinero=np.full(n, 1e6),
                comunes=np.zeros((n, 1)), desvio=np.full(n, 0.001 * np.sqrt(60)))


class Etiquetas(unittest.TestCase):
    def test_el_movimiento_comun_no_descuenta_lo_del_minuto_de_entrada(self):
        d = ejemplo(2)
        d["comunes"][:, 0] = [1, 0]
        d["punto"][:, 1] = 100 * np.exp(.002)
        d["punto"][:, 15] = 100 * np.exp(.005)
        d["punto"][:, 16] = 99
        d["orden"][:, 0, 1] = 100 * np.exp(.003)
        y = aprende.cuarto(d)
        np.testing.assert_allclose(y[:, 0], np.array([[2, 1], [5, -2]]) / np.sqrt(15), atol=1e-6)
        self.assertTrue(np.isfinite(y[:, -16]).all())
        self.assertTrue(np.isnan(y[:, -15:]).all())

    def test_lado_y_muestreo_del_cuarto(self):
        d = ejemplo()
        x = np.ones((1, 1440, 28), "f4")
        d["dolares"][0, :4] = [[5, 60], [4, 5], [50, 50], [60, 60]]
        d["hueco"][0, 3] = np.nan
        # Semilla 5, primeros ocho sorteos 0,81 0,81 0,52 0,29 0,05 0,38 0,41 0,05.
        z, y, peso = aprende.llenas(d, x, np.random.default_rng(5))
        np.testing.assert_allclose(peso, [.1, 1, 1])
        venta = -np.ones(28)
        venta[[11, 12, 13, 14, 15, 16, 17, 26]] = 1
        np.testing.assert_array_equal(z, [venta, np.ones(28), venta])
        self.assertGreater(y[0], 0)

    def test_ganancia_al_limite_y_al_cruzar_con_espera_reiniciada(self):
        d = ejemplo(2)
        q = np.zeros((2, 1440), "f4")
        q[0, :2] = [7, 5]
        d["maximo"][0, 1] = 100.21
        q[1, :62] = 7
        q[1, 30] = 0
        d["cruce"][1, 31, 1] = 200
        d["cruce"][1, 61, 1] = 99
        d["dolares_salida"][:, 0] = [[5, 0], [0, 25]]
        h = np.zeros_like(q)
        h[1, 0] = -16
        i, k, s, v, g, t = aprende.salidas(d, q, h, 20)
        np.testing.assert_array_equal(s[k == 0], [1, -1])
        np.testing.assert_array_equal(t[k == 0], [1, 61])
        np.testing.assert_allclose(g[k == 0], [20, (1 - 99 / 100.02) * 1e4 - 4])
        self.assertTrue(np.isnan(g[k != 0]).all())
        x = np.ones((2, 1440, 28), "f4")
        z, y, peso = aprende.hasta_salir(d, x, q, h, 20)
        np.testing.assert_allclose(peso, [.1, .5])
        np.testing.assert_array_equal(z[:, -3:], [[7, 7, 0], [9, -7, 16]])
        np.testing.assert_array_equal(z[:, 0], [1, -1])

    def test_horario_tamano_noticia_y_limite_de_entrada(self):
        d = ejemplo(2)
        d["dinero"][1] = 50e6
        q = np.full((2, 1440), 8, "f4")
        q[0, 1] = 6.01
        d["punto"][0, 100:] = 110.
        d["maximo"][0, 100] = 110.12
        d["dolares_salida"][0, 99, 0] = 7
        i, k, _, _, g, _ = aprende.salidas(d, q, q * 0, 20)
        self.assertFalse(i.any())
        self.assertFalse(np.isin([1, 100, 518, 780, 1199, 1380], k).any())
        self.assertTrue(np.isin([99, 519, 779, 1200, 1379], k).all())
        np.testing.assert_allclose(g[k == 99], [1011])
        z, y, peso = aprende.hasta_salir(d, np.ones((2, 1440, 28)), q, q * 0, 20)
        np.testing.assert_array_equal(y, [150])

    def test_una_hora_en_contra_y_ultimo_recurso_sin_cruce(self):
        d = ejemplo()
        q = np.zeros((1, 1440))
        q[0, 0] = q[0, 1379] = 7
        q[0, 1:100] = -1
        d["dolares_salida"][0, [0, 1379], 0] = 5
        d["maximo"][0, [59, 60]] = 100.05
        _, _, _, _, g, t = aprende.salidas(d, q, q * 0, 20)
        np.testing.assert_array_equal(t, [60, 60])
        np.testing.assert_allclose(g, [2, -9])


class Media:
    """Árbol de una hoja ajustado a la media, para probar el recorrido sin LightGBM."""

    Sequence = object

    def __init__(self, valor):
        self.valor = valor

    @staticmethod
    def Dataset(x, label, weight=None, **opciones):
        if isinstance(x, list):
            if sum(map(len, x)) != len(label) or len(label) != len(weight):
                raise ValueError("las medidas deben corresponder a sus etiquetas y pesos")
            for bloque in x:
                np.testing.assert_array_equal(bloque[0], bloque[:2][0])
                if bloque[0].dtype != np.float64:
                    raise ValueError("el muestreo por bloques de LightGBM requiere dobles")
        return np.average(label, weights=weight)

    @staticmethod
    def train(parametros, datos, rondas):
        return Media(datos)

    def predict(self, x, **opciones):
        return np.full(len(x), self.valor)

    def dump_model(self):
        return {"tree_info": [{"tree_structure": {"leaf_value": self.valor}}]}


class Semanas(unittest.TestCase):
    def setUp(self):
        if "TG_PRUEBAS_SITIO" in os.environ:
            self.carpeta = Path(tempfile.mkdtemp(dir=os.environ["TG_PRUEBAS_SITIO"]))
        else:
            temporal = tempfile.TemporaryDirectory()
            self.addCleanup(temporal.cleanup)
            self.carpeta = Path(temporal.name)
        self.rutas = [self.carpeta / (dia + ".npz") for dia in
                      ("2026-12-24", "2026-12-28", "2026-12-29", "2027-01-04")]
        self.notas = [self.carpeta / "notas" / r.name for r in self.rutas]
        self.salida = self.carpeta / "aprendido.bin"
        for j, ruta in enumerate(self.rutas):
            d = ejemplo()
            medio = 100 * np.exp((.0001 if not j else -.0002) * np.arange(1440))[None]
            d.update(contratos=np.array(["ALGO"]), precio=np.full((1, 2880), 100.),
                     indice=np.full((1, 2880), 100.), filtro=np.eye(1), medio=medio, luego=medio)
            d["maximo"][:] = 103
            d["minimo"][:] = 97
            d["dolares"][:] = d["dolares_salida"][:] = 10
            np.savez(ruta, **d)

    def entrena(self, sitio=True):
        with en_lugar_de("lightgbm", Media):
            aprende.main(self.carpeta, self.rutas[0].stem, self.rutas[-1].stem, self.salida, sitio=sitio)
        return self.salida.read_bytes()

    def test_la_semana_entera_aprende_solo_de_las_anteriores_y_no_se_repite(self):
        datos = self.entrena()
        self.assertFalse(self.notas[0].exists())
        for ruta in self.notas[1:3]:
            with np.load(ruta) as n:
                self.assertEqual(n["hasta"], pd.Timestamp("2026-12-25").value // 10**6)
                np.testing.assert_allclose(n["cuarto"], 15, atol=1e-4)
                np.testing.assert_allclose(n["hora"], 60, atol=1e-4)
        with np.load(self.notas[3]) as n:
            self.assertEqual(n["hasta"], pd.Timestamp("2026-12-30").value // 10**6)
            self.assertTrue((n["hora"] < 0).all())
        antes = [r.stat().st_mtime_ns for r in self.notas[1:]]
        self.assertEqual(self.entrena(), datos)
        self.assertEqual(antes, [r.stat().st_mtime_ns for r in self.notas[1:]])

    def test_ningun_dia_se_puntua_con_un_hasta_posterior_a_su_comienzo(self):
        # La nota espía sabe que el día cae. Basta un milisegundo de más.
        ruta = self.notas[1]
        ruta.parent.mkdir()
        d = ejemplo()
        d["dolares_salida"][0, 0] = 10
        d["minimo"][0, 1] = 97
        d["punto"][0, 1:] = 98
        n = np.zeros((1, 1440))
        n[0, 0] = 15
        normal = aprende.salidas(d, n, 4 * n, 19)[4][0]
        espia = aprende.salidas(d, -2 * n, -8 * n, 19)[4][0]
        self.assertLess(normal, 0)
        self.assertGreater(espia, 0)
        hasta = pd.Timestamp(ruta.stem).value // 10**6 + 1
        np.savez(ruta, contratos=np.array(["ALGO"]), hasta=hasta,
                 cuarto=np.full((1, 1440), -30.), hora=np.full((1, 1440), -120.))
        with self.assertRaisesRegex(ValueError, "hasta"):
            self.entrena()
        self.assertFalse(self.salida.exists())

    def test_un_bosque_del_futuro_se_rechaza_antes_de_puntuar(self):
        # La primera semana suministrada tiene datos posteriores a la segunda.
        rutas = self.rutas[::-1]
        x, y = np.ones((4, 28)), np.ones((4, 2))
        with self.assertRaisesRegex(ValueError, "hasta"):
            aprende.por_semanas(rutas, x, y, np.arange(1, 5))
        self.assertFalse(any((self.carpeta / "notas").glob("*.npz")))

    def test_bolsa2_byte_a_byte_y_cuatro_bosques_en_orden(self):
        # Una hoja tiene doce bytes de cabecera de bosque, cuatro de árbol y dieciséis de nodo.
        viejo = self.entrena(False)
        self.assertFalse(self.notas[0].parent.exists())
        hasta = pd.Timestamp("2027-01-05").value // 10**6
        azar = np.random.default_rng(3)
        y = np.concatenate([aprende.filas(r, azar)[1] for r in self.rutas])
        esperado = b"BOLSA2\0\0" + struct.pack("<IQ", 28, hasta)
        for columna in y.T:
            valor = np.mean(columna[np.isfinite(columna)].clip(-5, 5))
            esperado += struct.pack("<dIIB3xffHH", 0., 1, 1, 255, 0., valor, 0, 0)
        self.assertEqual(viejo, esperado)
        nuevo = self.entrena()
        self.assertEqual(nuevo[:len(viejo)], b"BOLSA3" + viejo[6:])
        self.assertEqual(len(nuevo), len(viejo) + 64)
        self.assertLess(abs(struct.unpack_from("<f", nuevo, -40)[0]), 5)
        self.assertGreater(struct.unpack_from("<f", nuevo, -8)[0], 5)

    def test_la_comprobacion_detecta_un_error_en_cada_bosque_nuevo(self):
        escribe = aprende.escribe_bosque
        for numero in (3, 4):
            turno = iter(range(1, 5))

            def altera(modelo):
                b = escribe(modelo)
                return b[:-8] + struct.pack("<f", 999.) + b[-4:] if next(turno) == numero else b

            with patch.object(aprende, "escribe_bosque", altera), self.assertRaises(SystemExit):
                self.entrena()
            self.assertFalse(self.salida.exists())

    def test_la_hoja_en_puntos_basicos_se_redondea_a_float32(self):
        # En 106 pb un único redondeo correcto puede superar 1e-6 pb.
        original = Media.train
        valor = 106.89386608654426

        def entrena(parametros, datos, rondas):
            return Media(valor) if parametros["num_leaves"] == 15 else original(parametros, datos, rondas)

        with patch.object(Media, "train", staticmethod(entrena)):
            datos = self.entrena()
        self.assertEqual(datos[-8:-4], struct.pack("<f", valor))

    @unittest.skipUnless(find_spec("lightgbm"), "requiere el LightGBM del entrenador")
    def test_lightgbm_conserva_el_binario_anterior_y_escribe_cuatro_bosques(self):
        import lightgbm as lgb

        azar = np.random.default_rng(3)
        x, y = (np.concatenate(v) for v in zip(*(aprende.filas(r, azar) for r in self.rutas)))
        hasta = pd.Timestamp("2027-01-05").value // 10**6
        anterior = b"BOLSA2\0\0" + struct.pack("<IQ", 28, hasta)
        args = self.carpeta, self.rutas[0].stem, self.rutas[-1].stem, self.salida
        with patch.dict(aprende.COMO, num_threads=2):
            for columna in y.T:
                vale = np.isfinite(columna)
                datos = lgb.Dataset(x[vale], columna[vale].clip(-5, 5))
                anterior += aprende.escribe_bosque(lgb.train(aprende.COMO, datos, 250))
            aprende.main(*args)
            self.assertEqual(self.salida.read_bytes(), anterior)
            aprende.main(*args, sitio=True)
        nuevo = self.salida.read_bytes()
        self.assertEqual(nuevo[:len(anterior)], b"BOLSA3" + anterior[6:])
        posicion = len(anterior)
        for medidas in (28, 31):
            arboles = struct.unpack_from("<I", nuevo, posicion + 8)[0]
            self.assertGreater(arboles, 0)
            posicion += 12
            for _ in range(arboles):
                nodos = struct.unpack_from("<I", nuevo, posicion)[0]
                posicion += 4
                for _ in range(nodos):
                    self.assertTrue(nuevo[posicion] < medidas or nuevo[posicion] == 255)
                    posicion += 16
        self.assertEqual(posicion, len(nuevo))


@unittest.skipUnless(os.environ.get("TG_ESTUDIO_SITIO"), "ZIP del Consejo opcional")
class Estudio(unittest.TestCase):
    def test_seis_de_octubre_de_2026(self):
        with zipfile.ZipFile(os.environ["TG_ESTUDIO_SITIO"]) as archivo:
            def carga(nombre):
                with np.load(io.BytesIO(archivo.read("dia/" + nombre + ".npz"))) as datos:
                    return dict(datos)

            pasos = json.loads(archivo.read("escalon.json"))
            contratos, m = carga("contratos"), carga("minutos")
            d = dias.minutos(carga("cuartos")["R"], [pasos[s] for s in contratos["nombres"]])
            d.update(desvio=contratos["desvio_hora"], dinero=contratos["dolares_dia"],
                     comunes=contratos["comunes"], hueco=np.where(m["ok"], 1, np.nan))
            q, n, a = carga("cuarto_de_hora"), carga("notas"), carga("hasta_la_salida")
        igual = np.testing.assert_array_equal
        igual(d["minimo"], m["lo"])
        igual(d["maximo"], m["hi"])
        igual(d["cruce"], np.stack([m["P0"], m["P1"]], 2))
        igual(d["orden"], q["precio"])
        igual(d["dolares"], q["dolares"])
        np.testing.assert_allclose(aprende.cuarto(d), q["etiqueta"], rtol=1.2e-7, atol=1e-10)
        salidas = aprende.salidas(d, n["cuarto"], n["hora"], 20)
        for campo, obtenido in zip(("contrato", "minuto", "lado", "dolares", "gana", "tarda"), salidas, strict=True):
            igual(obtenido, a[campo])
        i, k, s = salidas[:3]
        corta, larga = n["cuarto"][i, k], n["hora"][i, k]
        igual(np.c_[abs(corta + larga), s * corta, s * larga].astype("f2"), a["medidas"][:, -3:])


if __name__ == "__main__":
    unittest.main()
