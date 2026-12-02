"""Prueba de integracion: panel renderiza sin errores (headless).

Genera un frame de prueba con el motor simulado y lo guarda como
imagen para verificacion visual, sin abrir ventana interactiva.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from configuracion import EVIDENCIAS_DIR, asegurar_dirs
from monitor import (ALTO, ANCHO, COLORES, MotorMonitoreo, ZONAS_LAYOUT,
                     dibujar_panel)
from modelo_temperatura import ModeloTFLite
from registro import Registro
from sensor_simulado import GestorSensores


def test_panel():
    asegurar_dirs()
    gestor = GestorSensores()
    registro = Registro()
    modelo = ModeloTFLite()
    motor = MotorMonitoreo(gestor, registro, modelo)

    # Procesar una lectura por zona manualmente.
    snap = gestor.snapshot()
    for zid, s in snap.items():
        motor._procesar_zona(zid, s["temperatura"], s["ultima_lectura"])

    img = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    estado = motor.estado()
    dibujar_panel(img, estado, gestor, "recepcion", False)

    # Verificar que el frame tiene contenido (no todo de un solo color).
    assert len(np.unique(img.reshape(-1, 3), axis=0)) > 10

    # Guardar evidencia de prueba.
    ruta = EVIDENCIAS_DIR / "panel_prueba_test.png"
    cv2.imwrite(str(ruta), img)
    assert ruta.exists()
    print(f"Frame de prueba guardado: {ruta}")
    motor.detener()
    print("test_panel: OK")


if __name__ == "__main__":
    test_panel()
