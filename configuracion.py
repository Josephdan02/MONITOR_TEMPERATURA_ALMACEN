"""Configuracion central del Monitor Inteligente de Temperatura.

Define rutas que funcionan tanto en desarrollo (python main.py)
como en el ejecutable generado con PyInstaller (sys.frozen).
"""
import os
import sys
from pathlib import Path

# Directorio base de la aplicacion.
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
    RECURSOS_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR))
    DATOS_DIR = Path(os.environ.get("APPDATA", Path.home())) / "MonitorTemperatura"
else:
    BASE_DIR = Path(__file__).resolve().parent
    RECURSOS_DIR = BASE_DIR
    DATOS_DIR = BASE_DIR / "datos"

# Archivos del modelo (recursos empaquetados, solo lectura).
MODELO_KERAS = RECURSOS_DIR / "modelo.keras"
MODELO_TFLITE = RECURSOS_DIR / "modelo.tflite"

# Tablero HTML (recursos empaquetados).
DASHBOARD_DIR = RECURSOS_DIR / "dashboard"
DASHBOARD_INDEX = DASHBOARD_DIR / "index.html"

# Datos persistentes del usuario.
HISTORIAL_CSV = DATOS_DIR / "historial.csv"
HISTORIAL_JSON = DATOS_DIR / "historial.json"
ESTADO_JSON = DATOS_DIR / "estado.json"
PRUEBAS_JSON = DATOS_DIR / "pruebas.json"
MODELO_INFO_JSON = DATOS_DIR / "modelo_info.json"

# Evidencias: capturas del panel en evidencias/ y las generadas con la
# tecla G en evidencias/capturas/.
EVIDENCIAS_DIR = (DATOS_DIR if getattr(sys, "frozen", False)
                  else BASE_DIR) / "evidencias"
CAPTURAS_DIR = EVIDENCIAS_DIR / "capturas"

# Reportes: exportaciones CSV generadas con la tecla E.
REPORTES_DIR = (DATOS_DIR if getattr(sys, "frozen", False)
                else BASE_DIR) / "reportes"

# Parametros del sistema.
UMBRAL_ALERTA = 25.0          # >= 25.0 -> ALERTA
TEMPERATURA_MIN = 10.0
TEMPERATURA_MAX = 40.0
INTERVALO_LECTURA_SEG = 2.5   # lectura de sensores
PASO_AJUSTE_MANUAL = 0.5
PUERTO_DASHBOARD = 8765

# Zonas del almacen.
ZONAS = [
    {"id": "recepcion", "nombre": "RECEPCION", "color": (0, 200, 255)},
    {"id": "almacenamiento", "nombre": "ALMACENAMIENTO",
     "color": (255, 200, 0)},
    {"id": "despacho", "nombre": "DESPACHO", "color": (200, 100, 255)},
]

COLUMNAS_HISTORIAL = [
    "id", "zona", "temperatura", "fecha", "hora",
    "probabilidad", "estado_regla", "estado_modelo", "coincidencia",
]


def asegurar_dirs():
    """Crea los directorios necesarios para datos y evidencias."""
    DATOS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCIAS_DIR.mkdir(parents=True, exist_ok=True)
    CAPTURAS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTES_DIR.mkdir(parents=True, exist_ok=True)
    return DATOS_DIR
