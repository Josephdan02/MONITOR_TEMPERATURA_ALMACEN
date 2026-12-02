"""Tablero HTML: servidor HTTP local en localhost.

Sirve los archivos estaticos de dashboard/ y dos endpoints JSON:
  /api/estado  -> estado.json (ultima lectura por zona + resumen)
  /api/historial -> historial.csv completo como JSON

Solo escucha en 127.0.0.1; no requiere internet ni servicios externos.
"""
import csv
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from configuracion import (DASHBOARD_DIR, ESTADO_JSON, HISTORIAL_CSV,
                           MODELO_INFO_JSON, PUERTO_DASHBOARD)


def _leer_historial_json():
    if not HISTORIAL_CSV.exists():
        return []
    with open(HISTORIAL_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Manejador(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    def log_message(self, *args):
        pass  # silenciar registro de peticiones

    def _json(self, obj, codigo=200):
        cuerpo = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if self.path == "/api/estado":
            if ESTADO_JSON.exists():
                self._json(json.loads(
                    ESTADO_JSON.read_text(encoding="utf-8")))
            else:
                self._json({"zonas": {}, "resumen": {},
                            "ultimas_alertas": []})
            return
        if self.path == "/api/historial":
            self._json(_leer_historial_json())
            return
        if self.path == "/api/modelo":
            if MODELO_INFO_JSON.exists():
                self._json(json.loads(
                    MODELO_INFO_JSON.read_text(encoding="utf-8")))
            else:
                self._json({})
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        super().do_GET()


class ServidorDashboard:
    """Maneja el ciclo de vida del servidor local."""

    def __init__(self, puerto=PUERTO_DASHBOARD):
        self.puerto = puerto
        self._httpd = None
        self._hilo = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.puerto}/"

    def iniciar(self):
        if self._httpd:
            return
        manejador = partial(Manejador)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.puerto),
                                          manejador)
        self._hilo = threading.Thread(target=self._httpd.serve_forever,
                                      name="dashboard", daemon=True)
        self._hilo.start()

    def detener(self):
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
