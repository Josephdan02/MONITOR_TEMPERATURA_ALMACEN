"""Genera las imagenes de evidencia del proyecto.

Produce en evidencias/:
  panel_principal.png, recepcion_normal.png, almacenamiento_alerta.png,
  despacho_normal.png, comparacion_predicciones.png

Las capturas del panel usan el motor de render real (monitor.py) con
las temperaturas de demostracion del sistema. La captura del tablero
HTML se realiza por separado con el navegador en modo headless.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from configuracion import EVIDENCIAS_DIR, ZONAS, asegurar_dirs
from modelo_temperatura import ModeloTFLite, ejecutar_pruebas
from monitor import ALTO, ANCHO, ZONAS_LAYOUT, dibujar_panel

# Temperaturas de demostracion (ejemplos del enunciado).
DEMO = {"recepcion": 22.5, "almacenamiento": 27.8, "despacho": 23.4}


def construir_estado(modelo):
    """Estado simulado coherente con el motor real."""
    zonas = {}
    for z in ZONAS:
        zid = z["id"]
        t = DEMO[zid]
        prob = modelo.predecir_probabilidad(t)
        em = "ALERTA" if prob >= 0.5 else "NORMAL"
        er = "ALERTA" if t >= 25.0 else "NORMAL"
        zonas[zid] = {
            "id": 0, "zona": zid, "nombre": z["nombre"], "color": z["color"],
            "temperatura": t, "fecha": time.strftime("%Y-%m-%d"),
            "hora": time.strftime("%H:%M:%S"), "probabilidad": round(prob, 4),
            "estado_regla": er, "estado_modelo": em,
            "coincidencia": er == em,
        }
    return {
        "zonas": zonas,
        "estado_modelo": "CARGADO",
        "ultima_lectura": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_lecturas": 0, "total_alertas": 0, "total_discrepancias": 0,
        "ultima_alerta": None,
        "pruebas": ejecutar_pruebas(modelo),
    }


def main():
    asegurar_dirs()
    modelo = ModeloTFLite()
    estado = construir_estado(modelo)
    img = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)

    # Panel principal completo.
    dibujar_panel(img, estado, modo_demo=False, gestor=None,
                  seleccion="recepcion")
    cv2.imwrite(str(EVIDENCIAS_DIR / "panel_principal.png"), img)

    # Recortes por zona.
    nombres = {"recepcion": "recepcion_normal.png",
               "almacenamiento": "almacenamiento_alerta.png",
               "despacho": "despacho_normal.png"}
    for z in ZONAS_LAYOUT:
        x, y, w, h = z["x"] - 10, z["y"] - 10, z["w"] + 20, z["h"] + 20
        recorte = img[y:y + h, x:x + w]
        cv2.imwrite(str(EVIDENCIAS_DIR / nombres[z["id"]]), recorte)

    # Comparacion de predicciones (las cinco pruebas).
    img2 = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    estado2 = dict(estado)
    estado2["pruebas"] = ejecutar_pruebas(modelo)
    dibujar_panel(img2, estado2, gestor=None, seleccion="recepcion",
                  modo_demo=False)
    cv2.imwrite(str(EVIDENCIAS_DIR / "comparacion_predicciones.png"), img2)

    for n in ("panel_principal.png", "recepcion_normal.png",
              "almacenamiento_alerta.png", "despacho_normal.png",
              "comparacion_predicciones.png"):
        p = EVIDENCIAS_DIR / n
        print(f"{n}: {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
