"""Pruebas de analiza_ordenes.py, sin red ni temporales."""
import csv
import io
import math
from pathlib import Path
import re
import sys
import unittest
from collections import defaultdict
from contextlib import redirect_stdout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analiza_ordenes as analisis

RAIZ = Path(__file__).resolve().parents[2]
CABECERA = (
    "decision_ms,medio_decision,nota,sitio,origen,llegada_ms,id,contrato,lado,accion,tipo,"
    "precio,escalones,delante_usd,hueco,medio_llegada,paso,espera_pb,cruce_pb,cantidad,"
    "llenado,tramos,fin,fin_ms,medio_fin,medio_1m,medio_5m,medio_15m,contra_60,visible_60"
)


def muestra():
    """Dos contratos × dos horas × dos mitades × 25. Cada bloque tiene 15 aciertos y 10 fallos."""
    filas, cuentas = [], []
    for contrato, signo in (("ALFA", 1), ("BETA", -1)):
        for hora in (12, 13):
            for mitad in (0, 1):
                alta = (hora + mitad + (signo < 0)) % 2 == 0
                nota = "15+" if alta else "[6,10)"
                grupos = dict(total="todas", nota=nota, nota_abre=nota,
                              hueco="8+" if mitad else "1-2", delante_usd="0" if mitad else "[100,1000)",
                              hora_utc=f"1970-01-01 {hora}:00", contrato=contrato, accion="abre",
                              tipo="limite", origen="aviso" if mitad else "reloj")
                # G gana al límite, N se escapa, M pierde tras llenar tarde, P pierde con media orden.
                for j, clase in enumerate(("GGGMP" if alta else "NNNMP") * 5):
                    llegada = hora * 3_600_000 + mitad * 1_800_000 + 1000 * (j + 1)
                    tramos, fin, cantidad, vida = {
                        "G": (f"{llegada+10000}:2:100", "llena", 2, 10),
                        "M": (f"{llegada+70000}:1:100|{llegada+90000}:1:100", "llena", 2, 90),
                        "P": (f"{llegada+20000}:1:100", "movida", 1, 90),
                        "N": ("", "quitada", 0, 90),
                    }[clase]
                    bien = clase in "GN"
                    sentido = signo if bien else -signo
                    filas.append([llegada-200, 100, signo*(17 if alta else 7), signo*2,
                                  grupos["origen"], llegada, len(filas)+1, contrato,
                                  "Compra" if signo > 0 else "Venta", "abre", "limite", 100,
                                  2 if mitad else 0, 0 if mitad else 200, 8 if mitad else 2,
                                  100+signo*(.02 if mitad else .01), .01, 0, 3.6, 2, cantidad,
                                  tramos, fin, llegada+1000*vida, 100+sentido*.05,
                                  100+sentido*.1, 100+sentido*.2, 100+sentido*.3,
                                  100+signo*.02, 1])
                    cuentas.append((grupos, (contrato, hora, mitad), clase, signo))
    return filas, cuentas


def como_csv(filas):
    salida = io.StringIO()
    salida.write(CABECERA + "\n")
    csv.writer(salida, lineterminator="\n").writerows(filas)
    salida.seek(0)
    return salida


def a_mano(clase, signo, mitad):
    """Valores por patrón. Ningún cálculo usa el lector, los cortes ni el agrupador de la aplicación."""
    llena = clase in "GM"
    bueno = clase in "GN"
    movimiento = 5 if bueno else -5
    datos = dict(vivas_pct=0, llenas_pct=100 if llena else 0, parciales_pct=100 if clase == "P" else 0,
                 sin_trato_pct=100 if clase == "N" else 0, llenas_60_pct=100 if clase == "G" else 0,
                 volumen_pct=dict(G=100, M=100, P=50, N=0)[clase],
                 cruzarian_pct=0 if clase == "G" else 100, latencia_ms=200,
                 primer_s=dict(G=10, M=70, P=20, N=None)[clase], completa_s=dict(G=10, M=90).get(clase),
                 hasta_fin_s=10 if clase == "G" else 90, se_fue_llegada_pb=1+mitad,
                 se_fue_fin_pb=movimiento, se_fue_llenas_pb=movimiento if llena else None,
                 se_fue_no_llenas_pb=None if llena else movimiento)
    for plazo, centavos in (("1m", 10), ("5m", 20), ("15m", 30)):
        # A 100 USD, un centavo por unidad equivale a 1 pb. Cruzar 2 barre 2 niveles,
        # cuesta 5 centavos más 3,6 pb sobre 200,05 (compra) o 199,95 (venta).
        p = centavos if bueno else -centavos
        real = dict(G=2*p, M=2*p, P=p, N=0)[clase] / 100
        delta = dict(G=0, M=-.05-.00036*(200+signo*.05),
                     P=p/100-.02-.00036*(100+signo*.02),
                     N=2*p/100-.05-.00036*(200+signo*.05))[clase]
        datos.update({
            f"llenas_{plazo}_pb": p if llena else None,
            f"no_llenas_{plazo}_pb": None if llena else p,
            f"real_{plazo}_pb": real*50,
            f"real_{plazo}_usd": real,
            f"pendiente_{plazo}_usd": None if llena else (p if clase == "P" else 2*p)/100,
            f"base_60_{plazo}_usd": real,
            f"cruzar_{plazo}_usd": real+delta,
            f"delta_{plazo}_usd": delta,
            f"delta_{plazo}_pb": delta*50,
        })
    return datos


def referencia(cuentas):
    muestras = defaultdict(lambda: defaultdict(list))
    for grupos, bloque, clase, signo in cuentas:
        for nombre, valor in a_mano(clase, signo, bloque[2]).items():
            for dimension, grupo in grupos.items():
                celdas = muestras[dimension, grupo, nombre]
                if valor is not None:
                    celdas[bloque].append(valor)
    for clave, celdas in muestras.items():
        n, g = sum(map(len, celdas.values())), len(celdas)
        total = math.fsum(math.fsum(x) for x in celdas.values()) if n else math.nan
        media = total / n if n else math.nan
        # Suma a mano las desviaciones de cada bloque, ponderadas por su número de observaciones.
        cuadrados = [(math.fsum(x) - len(x)*media)**2 for x in celdas.values()]
        ee_total = math.sqrt(g*sum(cuadrados)/(g-1)) if g > 1 else math.nan
        ee = ee_total/n if n else math.nan
        if not clave[2].endswith("_usd"):
            total = ee_total = math.nan
        yield clave, (n, g, media, ee, total, ee_total)


    # Los cuatro bloques de cada banda repiten exactamente el patrón de su banda.
    for nombre, diferencia, n in [("llenas_pct", 60, 200), ("llenas_60_pct", 60, 200),
                                    ("llenas_1m_pb", 15, 100), ("real_1m_pb", 6, 200),
                                    ("real_5m_pb", 12, 200), ("real_15m_pb", 18, 200)]:
        yield ("ventaja_abre", "15+ menos [6,10)", nombre), (n, 8, diferencia, 0, math.nan, math.nan)


def indice(tabla):
    resultado = tabla.set_index(["dimension", "grupo", "medida"])
    assert resultado.index.is_unique
    return resultado.sort_index()


def seis_vidas():
    """La cabecera y las seis filas que escribe el simulador, tal como están en su prueba."""
    simulador = (RAIZ / "src/cartera_viva/simula.rs").read_text(encoding="utf-8")
    cabecera, = re.findall(r'"(decision_ms,[^"]+)"', simulador)
    lineas = re.findall(r'^\s+"(\d+,[^"]+)",?$', simulador, re.M)
    return cabecera, lineas


class PruebaOrdenes(unittest.TestCase):
    def test_200_cada_medida_cada_grupo_y_su_error(self):
        filas, cuentas = muestra()
        self.assertEqual(len(filas), 200)
        d = analisis.leer([como_csv(filas[:113]), como_csv(filas[113:])])
        obtenido = indice(analisis.resumir(d))
        self.assertEqual(list(obtenido.columns), ["n", "bloques", "media", "ee", "total", "ee_total"])
        esperado = dict(referencia(cuentas))
        self.assertEqual(set(obtenido.index), set(esperado))
        for clave, valores in esperado.items():
            for campo, real, manual in zip(obtenido.columns, obtenido.loc[clave], valores):
                if math.isnan(manual):
                    self.assertTrue(math.isnan(real), (clave, campo, real))
                else:
                    self.assertAlmostEqual(real, manual, places=8, msg=str((clave, campo)))
        self.assertAlmostEqual(obtenido.loc[("total", "todas", "llenas_pct"), "ee"], 30/math.sqrt(7))
        self.assertAlmostEqual(obtenido.loc[("total", "todas", "real_1m_usd"), "total"], 0)
        self.assertAlmostEqual(obtenido.loc[("total", "todas", "delta_1m_usd"), "total"], -6.44)

    def test_azar_rompe_la_ventaja_sin_mover_las_cotizaciones(self):
        d = analisis.leer([como_csv(muestra()[0])])
        original = indice(analisis.resumir(d))
        control = indice(analisis.resumir(d, azar=True))
        self.assertTrue(control.equals(indice(analisis.resumir(d, azar=True))))
        def ventaja(tabla, nombre):
            return (tabla.loc[("nota", "15+", nombre), "media"]
                    - tabla.loc[("nota", "[6,10)", nombre), "media"])
        self.assertEqual(ventaja(original, "llenas_pct"), 60)
        self.assertAlmostEqual(ventaja(original, "llenas_1m_pb"), 15)
        self.assertAlmostEqual(ventaja(original, "real_1m_pb"), 6)
        self.assertLess(abs(ventaja(control, "llenas_pct")), 15)
        self.assertLess(abs(ventaja(control, "llenas_1m_pb")), 5)
        self.assertLess(abs(ventaja(control, "real_1m_pb")), 2.5)
        clave = ("ventaja_abre", "15+ menos [6,10)", "real_1m_pb")
        def hay_ventaja(t):
            return t.loc[clave, "media"] > 1.96*t.loc[clave, "ee"]
        self.assertTrue(hay_ventaja(original))
        self.assertFalse(hay_ventaja(control))
        for nombre in ("llenas_pct", "volumen_pct", "primer_s", "completa_s", "llenas_60_pct"):
            clave = ("total", "todas", nombre)
            self.assertAlmostEqual(original.loc[clave, "media"], control.loc[clave, "media"])
        for nombre in ("se_fue_llegada_pb", "se_fue_fin_pb"):
            self.assertAlmostEqual(ventaja(original, nombre), ventaja(control, nombre))

    def test_lee_las_seis_filas_literales_de_rust(self):
        cabecera, lineas = seis_vidas()
        self.assertEqual(cabecera, CABECERA)
        self.assertEqual(len(lineas), 6)
        self.assertEqual({len(l.split(",")) for l in lineas}, {30})
        d = analisis.leer([io.StringIO("\n".join([cabecera] + lineas))])
        self.assertEqual(d.fin.tolist(), ["llena", "llena", "movida", "quitada", "cruzada", "viva"])
        self.assertEqual(d.sitio.iloc[2], -2)
        t = indice(analisis.resumir(d))
        self.assertAlmostEqual(t.loc[("total", "todas", "vivas_pct"), "media"], 100/6)
        self.assertEqual(t.loc[("total", "todas", "llenas_pct"), "media"], 60)
        self.assertEqual(t.loc[("total", "todas", "llenas_pct"), "n"], 5)
        self.assertAlmostEqual(t.loc[("origen", "aviso", "completa_s"), "media"], .34)
        self.assertAlmostEqual(t.loc[("origen", "aviso", "primer_s"), "media"], .24)
        self.assertTrue(math.isnan(t.loc[("origen", "aviso", "completa_s"), "ee"]))
        self.assertAlmostEqual(t.loc[("tipo", "mercado", "real_1m_usd"), "total"], -15-292.5*.00036)
        self.assertEqual(t.loc[("total", "todas", "cruzarian_pct"), "media"], 0)
        self.assertTrue(math.isnan(t.loc[("delante_usd", "desconocido", "real_15m_usd"), "total"]))

    def test_corte_a_60_hueco_y_censura(self):
        filas, _ = muestra()
        tarde = filas[3].copy()
        # La primera unidad llega exactamente al minuto y la segunda después. Sólo sustituimos la segunda.
        t = tarde[5]
        tarde[21] = f"{t+60000}:1:100|{t+90000}:1:100"
        sin_libro = filas[4].copy()
        sin_libro[-2:] = ["NaN", "NaN"]
        sin_libro[-3] = "NaN"
        censurada = filas[0].copy()
        censurada[20:24] = [0, "", "viva", censurada[5]+100]
        censurada[25:] = ["NaN"]*5
        tabla = indice(analisis.resumir(analisis.leer([como_csv([tarde, sin_libro, censurada])])))
        total = tabla.loc["total", "todas"]
        self.assertEqual(total.loc["llenas_60_pct", "n"], 2)
        self.assertEqual(total.loc["real_1m_usd", "n"], 2)
        self.assertEqual(total.loc["real_15m_usd", "n"], 1)
        self.assertEqual(total.loc["delta_1m_usd", "n"], 1)
        self.assertAlmostEqual(total.loc["delta_1m_usd", "total"], -.02-100.02*.00036)
        self.assertAlmostEqual(total.loc["base_60_1m_usd", "total"], -.2)

    def test_rechaza_un_parcial_incoherente_y_el_csv_incompleto(self):
        filas, _ = muestra()
        for columna, valor in [(20, 1), (21, "7:2:100"), (8, "otro"), (11, 0), (26, -1)]:
            fila = filas[0].copy()
            fila[columna] = valor
            with self.assertRaises(ValueError, msg=str(columna)):
                analisis.leer([como_csv([fila])])
        with self.assertRaises(ValueError):
            analisis.leer([io.StringIO("contrato,fin\nX,llena\n")])

    def test_diferencia_usa_la_covarianza_dentro_del_bloque(self):
        # Dos bloques. Las medias de altas son 10 y 50 pb, las de bajas 0 y 20.
        # Los contrastes de 10 y 30 dan 20 ± 10, no el error de dos muestras independientes.
        filas, _ = muestra()
        cuatro = []
        for i, (nota, medio) in enumerate([(17, 100.1), (-7, 100.), (17, 100.5), (7, 100.2)]):
            fila = filas[0].copy()
            fila[2], fila[6], fila[7], fila[25] = nota, i, "X" if i < 2 else "Y", medio
            cuatro.append(fila)
        t = indice(analisis.resumir(analisis.leer([como_csv(cuatro)])))
        v = t.loc[("ventaja_abre", "15+ menos [6,10)", "real_1m_pb")]
        self.assertEqual((v.n, v.bloques), (4, 2))
        self.assertAlmostEqual(v.media, 20)
        self.assertAlmostEqual(v.ee, 10)

    def test_colas_cortes_y_comision_de_espera(self):
        filas, _ = muestra()
        f = filas[0].copy()
        f[2], f[13], f[14], f[17] = -12, 1000, 3, 2
        otra = filas[1].copy()
        otra[2], otra[13] = "NaN", 99
        t = indice(analisis.resumir(analisis.leer([como_csv([f, otra])])))
        for dim, grupo in [("nota", "[10,15)"), ("delante_usd", "1000+"), ("hueco", "3-7")]:
            self.assertAlmostEqual(t.loc[(dim, grupo, "real_1m_pb"), "media"], 8)
        for dim, grupo in [("nota", "sin nota"), ("delante_usd", "(0,100)")]:
            self.assertAlmostEqual(t.loc[(dim, grupo, "real_1m_pb"), "media"], 10)

    def test_cli_con_azar(self):
        entrada = como_csv(muestra()[0])
        salida = io.StringIO()
        with redirect_stdout(salida):
            analisis.principal(["--azar", "-"], entrada=entrada)
        self.assertIn("AZAR", salida.getvalue())
        self.assertIn("ALFA", salida.getvalue())
        self.assertIn("15+ menos [6,10)", salida.getvalue())
        self.assertIn("15+", salida.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
