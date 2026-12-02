"""Panel de escritorio OpenCV del Monitor Inteligente de Temperatura.

Integra:
  - Tres sensores virtuales independientes (sensor_simulado.py).
  - Clasificador TensorFlow Lite real (modelo_temperatura.py).
  - Registro persistente CSV/JSON (registro.py).
  - Tablero HTML mediante servidor local (dashboard.py).

Un hilo en segundo plano genera lecturas cada INTERVALO_LECTURA_SEG,
ejecuta la inferencia TFLite y persiste los registros, de modo que la
interfaz OpenCV nunca se bloquea.

Controles:
  A  alternar modo automatico / demostracion
  1/2/3  seleccionar zona (Recepcion / Almacenamiento / Despacho)
  W/S  subir / bajar temperatura de la zona seleccionada
  T  ejecutar las cinco pruebas del modelo
  H  abrir el tablero HTML en el navegador
  E  exportar historial a CSV
  G  guardar captura del panel en evidencias/
  Q  cerrar el monitor
"""
import os
import threading
import time
import webbrowser

import cv2
import numpy as np

from configuracion import (CAPTURAS_DIR, INTERVALO_LECTURA_SEG,
                           MODELO_INFO_JSON, PASO_AJUSTE_MANUAL,
                           REPORTES_DIR, UMBRAL_ALERTA, ZONAS,
                           asegurar_dirs)
from modelo_temperatura import (ModeloTFLite, clasificar_regla,
                                ejecutar_pruebas)
from registro import Registro
from sensor_simulado import GestorSensores

ANCHO, ALTO = 1240, 780

COLORES = {
    "fondo": (18, 20, 26),          # BGR
    "panel": (28, 32, 42),
    "borde": (55, 62, 78),
    "texto": (230, 230, 235),
    "gris": (140, 148, 165),
    "verde": (60, 200, 90),
    "rojo": (60, 70, 235),
    "amarillo": (40, 200, 240),
    "azul": (230, 170, 60),
}

COLOR_LED = {
    "NORMAL": (60, 200, 90),
    "ALERTA": (60, 70, 235),
    "SIN_DATOS": (90, 90, 100),
    "DISCREPANCIA": (40, 200, 240),
}


class MotorMonitoreo:
    """Hilo que genera lecturas, ejecuta TFLite y registra."""

    def __init__(self, gestor, registro, modelo):
        self.gestor = gestor
        self.registro = registro
        self.modelo = modelo
        self._lock = threading.Lock()
        self._activo = False
        self._hilo = None
        self._ultimo_tick = 0.0
        self.estado_modelo = "CARGADO"
        self.ultima_lectura_procesada = "-"
        self.total_lecturas = 0
        self.total_alertas = 0
        self.total_discrepancias = 0
        self.zonas_actuales = {}
        self._marcas = {}
        self.ultima_alerta = None
        self._pruebas_resultado = None

    # -- ciclo de vida -------------------------------------------------
    def iniciar(self):
        self._activo = True
        self._hilo = threading.Thread(target=self._bucle,
                                      name="motor-monitoreo", daemon=True)
        self._hilo.start()

    def detener(self):
        self._activo = False
        if self._hilo:
            self._hilo.join(timeout=3)

    # -- procesamiento -------------------------------------------------
    def _procesar_zona(self, zona_id, temperatura, fecha_hora):
        prob = self.modelo.predecir_probabilidad(temperatura)
        estado_modelo = "ALERTA" if prob >= 0.5 else "NORMAL"
        estado_regla = clasificar_regla(temperatura)
        coincide = estado_regla == estado_modelo
        fecha, hora = fecha_hora.split(" ") if " " in fecha_hora \
            else (fecha_hora, "-")
        fila = self.registro.registrar(
            zona=zona_id, temperatura=temperatura,
            probabilidad=prob, estado_regla=estado_regla,
            estado_modelo=estado_modelo)
        fila["fecha"], fila["hora"] = fecha, hora
        with self._lock:
            self.zonas_actuales[zona_id] = {
                **fila,
                "nombre": next(z["nombre"] for z in ZONAS
                               if z["id"] == zona_id),
                "color": next(z["color"] for z in ZONAS
                              if z["id"] == zona_id),
            }
            self.total_lecturas += 1
            if estado_regla == "ALERTA":
                self.total_alertas += 1
                self.ultima_alerta = fila
            if not coincide:
                self.total_discrepancias += 1
        self.ultima_lectura_procesada = fecha_hora
        return fila

    def _bucle(self):
        # Lectura inicial inmediata de las tres zonas.
        snap = self.gestor.snapshot()
        for zid, s in snap.items():
            self._procesar_zona(zid, s["temperatura"],
                                s["ultima_lectura"])
        self.registro.escribir_estado_json()
        while self._activo:
            ahora = time.monotonic()
            if ahora - self._ultimo_tick >= INTERVALO_LECTURA_SEG:
                self._ultimo_tick = ahora
                try:
                    self._tick_lecturas()
                except Exception as e:
                    with self._lock:
                        self.estado_modelo = f"ERROR: {e}"
            time.sleep(0.1)

    def _tick_lecturas(self):
        snap = self.gestor.snapshot()
        nuevas = False
        for zid, s in snap.items():
            marca = self.gestor.sensores[zid].ultima_lectura
            if self._marcas.get(zid) != marca:
                self._marcas[zid] = marca
                self._procesar_zona(zid, s["temperatura"],
                                    s["ultima_lectura"])
                nuevas = True
        if nuevas:
            self.registro.escribir_estado_json({
                "motor": {
                    "estado_modelo": self.estado_modelo,
                    "ultima_actualizacion": self.ultima_lectura_procesada,
                    "modo": self.gestor.modo,
                }
            })

    # -- pruebas -------------------------------------------------------
    def ejecutar_pruebas(self):
        try:
            self._pruebas_resultado = ejecutar_pruebas(self.modelo)
        except Exception as e:
            self._pruebas_resultado = {"error": str(e)}
        return self._pruebas_resultado

    # -- estado para render --------------------------------------------
    def estado(self):
        with self._lock:
            return {
                "zonas": dict(self.zonas_actuales),
                "estado_modelo": self.estado_modelo,
                "ultima_lectura": self.ultima_lectura_procesada,
                "total_lecturas": self.total_lecturas,
                "total_alertas": self.total_alertas,
                "total_discrepancias": self.total_discrepancias,
                "ultima_alerta": self.ultima_alerta,
                "pruebas": self._pruebas_resultado,
            }


# ----------------------------------------------------------------------
# Renderizado OpenCV
# ----------------------------------------------------------------------
def _texto(img, texto, pos, escala=0.6, color=None, grosor=1):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala,
                color or COLORES["texto"], grosor, cv2.LINE_AA)


def _rect(img, p1, p2, color, grosor=1, relleno=None):
    cv2.rectangle(img, p1, p2, relleno or color, -1 if relleno else grosor,
                  cv2.LINE_AA)


def dibujar_tarjeta_zona(img, zona, datos, seleccionada):
    x, y, w, h = zona["x"], zona["y"], zona["w"], zona["h"]
    estado = datos.get("estado_regla", "SIN_DATOS") if datos else "SIN_DATOS"
    coincide = datos.get("coincidencia", True) if datos else True
    color_zona = datos.get("color", COLORES_ZONAS_DEFAULT(zona["id"])) \
        if datos else COLORES_ZONAS_DEFAULT(zona["id"])

    # Tarjeta
    _rect(img, (x, y), (x + w, y + h), COLORES["panel"], 1)
    cv2.rectangle(img, (x, y), (x + w, y + h), COLORES["borde"], 1,
                  cv2.LINE_AA)
    if seleccionada:
        cv2.rectangle(img, (x - 3, y - 3), (x + w + 3, y + h + 3),
                      color_zona, 3, cv2.LINE_AA)

    # LED
    led_color = COLOR_LED["DISCREPANCIA"] if not coincide \
        else COLOR_LED.get(estado, COLOR_LED["SIN_DATOS"])
    cv2.circle(img, (x + w - 34, y + 34), 14, led_color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + w - 34, y + 34), 14,
               COLORES["texto"] if seleccionada else COLORES["borde"],
               2, cv2.LINE_AA)

    _texto(img, zona["nombre"], (x + 18, y + 42), 0.75,
           COLORES["gris"], 1)

    if datos:
        temp = datos.get("temperatura", 0)
        _texto(img, f"{temp:.1f}", (x + 18, y + 105), 1.9,
               COLORES["texto"], 3)
        _texto(img, "C", (x + 18 + int(95 * 1.35), y + 105), 0.7,
               COLORES["gris"], 1)
        estado_color = COLORES["verde"] if estado == "NORMAL" \
            else COLORES["rojo"] if estado == "ALERTA" \
            else COLORES["gris"]
        _texto(img, estado, (x + 18, y + 145), 0.9, estado_color, 2)
        if not coincide:
            _texto(img, "DIFERENCIA REGLA/MODELO", (x + 18, y + 172),
                   0.48, COLORES["amarillo"], 1)
        prob = datos.get("probabilidad")
        _texto(img, f"P(alerta): {prob:.4f}" if prob is not None else "",
               (x + 18, y + 198), 0.5, COLORES["gris"], 1)
        _texto(img, f"Modelo: {datos.get('estado_modelo', '-')} | "
                    f"{datos.get('fecha', '')} {datos.get('hora', '')}",
               (x + 18, y + h - 16), 0.48, COLORES["gris"], 1)
    else:
        _texto(img, "--.-", (x + 18, y + 105), 1.9, COLORES["gris"], 3)
        _texto(img, "SIN DATOS", (x + 18, y + 145), 0.8, COLORES["gris"], 2)


def COLORES_ZONAS_DEFAULT(zid):
    return {"recepcion": (230, 170, 60),
            "almacenamiento": (40, 200, 240),
            "despacho": (200, 110, 245)}.get(zid, COLORES["texto"])


# Indicciones visibles de los controles (seccion "CONTROLES DEL MONITOR").
CONTROLES_PANEL = [
    ("W", "Subir temperatura de la zona seleccionada (activa modo manual)"),
    ("S", "Bajar temperatura de la zona seleccionada (activa modo manual)"),
    ("1", "Seleccionar Recepcion"),
    ("2", "Seleccionar Almacenamiento"),
    ("3", "Seleccionar Despacho"),
    ("A", "Cambiar a modo automatico"),
    ("T", "Ejecutar las cinco pruebas del clasificador"),
    ("H", "Abrir el tablero HTML"),
    ("E", "Exportar historial CSV"),
    ("G", "Guardar captura del monitor"),
    ("Q", "Cerrar el monitor"),
]


def dibujar_controles(img, seleccion, modo_demo):
    """Seccion visible con las teclas, su funcion y el contexto actual."""
    x0, y0, x1, y1 = 24, 304, ANCHO - 24, 480
    _rect(img, (x0, y0), (x1, y1), COLORES["panel"], 1)
    cv2.rectangle(img, (x0, y0), (x1, y1), COLORES["borde"], 1,
                  cv2.LINE_AA)

    _texto(img, "CONTROLES DEL MONITOR", (x0 + 16, y0 + 26), 0.65,
           COLORES["azul"], 2)

    # Contexto: zona seleccionada y modo actual (parte derecha del titulo).
    nombre_sel = next((z["nombre"] for z in ZONAS if z["id"] == seleccion),
                      seleccion.upper())
    modo_txt = "MANUAL" if modo_demo else "AUTOMATICO"
    _texto(img, f"SEL: {nombre_sel}   |   MODO: {modo_txt}",
           (x1 - 320, y0 + 26), 0.55, COLORES["amarillo"], 1)

    # Indicacion breve sobre W/S.
    _texto(img, "W/S modifican la temperatura de la zona seleccionada.",
           (x0 + 16, y0 + 48), 0.5, COLORES["gris"], 1)

    # Dos columnas de controles: 6 filas izquierda, 5 derecha.
    for i, (tecla, desc) in enumerate(CONTROLES_PANEL):
        col, fila = divmod(i, 6)
        bx = x0 + 28 + col * 580
        ry = y0 + 74 + fila * 18
        # Etiqueta de la tecla.
        cv2.rectangle(img, (bx, ry - 21), (bx + 42, ry + 3),
                      COLORES["borde"], 1, cv2.LINE_AA)
        cv2.rectangle(img, (bx + 1, ry - 20), (bx + 41, ry + 2),
                      (45, 50, 65), -1, cv2.LINE_AA)
        _texto(img, tecla, (bx + 15, ry - 4), 0.55,
               COLORES["amarillo"], 2)
        # Descripcion.
        _texto(img, desc, (bx + 54, ry - 3), 0.5, COLORES["texto"], 1)


def dibujar_pruebas(img, pruebas):
    """Muestra las cinco pruebas en el panel inferior izquierdo."""
    if not isinstance(pruebas, list) or not pruebas:
        return
    x0, y0, w, h = 24, 486, 560, 180
    _rect(img, (x0, y0), (x0 + w, y0 + h), COLORES["panel"], 1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COLORES["borde"], 1,
                  cv2.LINE_AA)
    _texto(img, "CINCO PRUEBAS DEL MODELO TFLITE", (x0 + 14, y0 + 24),
           0.55, COLORES["azul"], 1)
    _texto(img, "T(C)  Esperada   P(alerta)  Predicha  Resultado",
           (x0 + 14, y0 + 46), 0.45, COLORES["gris"], 1)
    y = y0 + 68
    for p in pruebas:
        ok = p["coincide"]
        color = COLORES["verde"] if ok else COLORES["amarillo"]
        _texto(img,
               f"{p['numero']}.  {p['temperatura']:>5.1f}   "
               f"{p['esperada']:<9}  {p['probabilidad']:>8.4f}   "
               f"{p['predicha']:<9}  {'OK' if ok else 'DIFERENCIA'}",
               (x0 + 14, y), 0.43, color, 1)
        y += 22


def dibujar_panel(img, estado_motor, gestor, seleccion, modo_demo):
    img[:] = COLORES["fondo"]

    # Encabezado
    _rect(img, (0, 0), (ANCHO, 78), COLORES["panel"], 0)
    _texto(img, "MONITOR INTELIGENTE DE TEMPERATURA", (28, 36), 1.0,
           COLORES["texto"], 2)
    _texto(img, "SISTEMA DE CONTROL DE ALMACEN - TENSORFLOW LITE",
           (28, 66), 0.55, COLORES["gris"], 1)
    _texto(img, time.strftime("%Y-%m-%d   %H:%M:%S"),
           (ANCHO - 250, 40), 0.7, COLORES["azul"], 2)

    # Tarjetas de zona
    for z in ZONAS_LAYOUT:
        zid = z["id"]
        datos = estado_motor["zonas"].get(zid)
        dibujar_tarjeta_zona(img, z, datos, zid == seleccion)

    # Seccion de controles visibles
    dibujar_controles(img, seleccion, modo_demo)

    pruebas = estado_motor.get("pruebas")
    if isinstance(pruebas, list) and pruebas:
        dibujar_pruebas(img, pruebas)
    else:
        # Panel de alertas recientes
        ax, ay, aw, ah = 24, 486, 560, 180
        _rect(img, (ax, ay), (ax + aw, ay + ah), COLORES["panel"], 1)
        _texto(img, "ALERTAS RECIENTES", (ax + 14, ay + 26), 0.65,
               COLORES["rojo"], 2)
        try:
            from configuracion import ESTADO_JSON
            import json
            if ESTADO_JSON.exists():
                datos_json = json.loads(ESTADO_JSON.read_text(
                    encoding="utf-8"))
                alertas = datos_json.get("ultimas_alertas", [])
                if not alertas:
                    _texto(img, "Sin alertas registradas.",
                           (ax + 14, ay + 60), 0.55, COLORES["gris"], 1)
                y = ay + 55
                for a in alertas[:5]:
                    _texto(img,
                           f"{a.get('hora','-')}  "
                           f"{a.get('zona','-').upper():<15} "
                           f"{a.get('temperatura',0):>5.1f} C  "
                           f"P={a.get('probabilidad',0):.3f}",
                           (ax + 14, y), 0.52, COLORES["texto"], 1)
                    y += 26
        except Exception:
            pass

    # Panel de estado / modelo (derecha)
    bx, by, bw, bh = ANCHO - 584, 486, 560, 180
    _rect(img, (bx, by), (bx + bw, by + bh), COLORES["panel"], 1)
    _texto(img, "ESTADO DEL SISTEMA", (bx + 14, by + 26), 0.65,
           COLORES["azul"], 2)
    _texto(img, f"MODELO: TENSORFLOW LITE   |   ESTADO: "
                f"{estado_motor['estado_modelo']}",
           (bx + 14, by + 56), 0.55, COLORES["gris"], 1)
    _texto(img, f"ULTIMA LECTURA: {estado_motor['ultima_lectura']}",
           (bx + 14, by + 82), 0.55, COLORES["gris"], 1)
    _texto(img, f"TOTAL LECTURAS: {estado_motor['total_lecturas']}   |   "
                f"ALERTAS: {estado_motor['total_alertas']}   |   "
                f"DISCREPANCIAS: {estado_motor['total_discrepancias']}",
           (bx + 14, by + 108), 0.55, COLORES["gris"], 1)
    _texto(img, f"MODO: {'MANUAL' if modo_demo else 'AUTOMATICO'}"
                f"   |   UMBRAL: {UMBRAL_ALERTA} C",
           (bx + 14, by + 134), 0.55, COLORES["amarillo"], 1)
    nombre_sel = next((z["nombre"] for z in ZONAS if z["id"] == seleccion),
                      seleccion.upper())
    _texto(img, "ZONA SELECCIONADA: " + nombre_sel,
           (bx + 14, by + 160), 0.55, COLORES["texto"], 1)

    # Ayuda de controles
    _rect(img, (0, ALTO - 20), (ANCHO, ALTO), (12, 14, 18), 0)
    _texto(img,
           "A:modo  1/2/3:zona  W/S:temp  T:pruebas  H:tablero  "
           "E:exportar  G:captura  Q:salir",
           (28, ALTO - 6), 0.55, COLORES["gris"], 1)


DURACION_NOTIFICACION = 3.0  # segundos visible


def notificar(titulo, detalle="", ok=True):
    """Crea una notificacion temporal para mostrar en el panel."""
    return {"titulo": titulo, "detalle": detalle, "ok": ok,
            "hasta": time.monotonic() + DURACION_NOTIFICACION}


def dibujar_notificacion(img, notif):
    """Dibuja el toast de notificacion si sigue vigente."""
    if not notif or time.monotonic() > notif["hasta"]:
        return
    color = COLORES["verde"] if notif["ok"] else COLORES["rojo"]
    x1, y1 = ANCHO - 24, ALTO - 95
    w, h = 560, 62
    x0, y0 = x1 - w, y1 - h
    _rect(img, (x0, y0), (x1, y1), COLORES["panel"], 1)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    # Marca de verificacion / cruz dibujada (Hershey no tiene esos glifos).
    cx, cy = x0 + 26, y0 + h // 2
    if notif["ok"]:
        cv2.polylines(img, [np.array([[cx - 9, cy], [cx - 2, cy + 8],
                                      [cx + 10, cy - 9]],
                                     dtype=np.int32)],
                      True, color, 3, cv2.LINE_AA)
    else:
        cv2.line(img, (cx - 8, cy - 8), (cx + 8, cy + 8), color, 3,
                 cv2.LINE_AA)
        cv2.line(img, (cx - 8, cy + 8), (cx + 8, cy - 8), color, 3,
                 cv2.LINE_AA)
    _texto(img, notif["titulo"], (x0 + 52, y0 + 26), 0.58, color, 2)
    if notif["detalle"]:
        _texto(img, notif["detalle"], (x0 + 52, y0 + 50), 0.45,
               COLORES["gris"], 1)


# Layout de tarjetas (3 columnas arriba).
ZONAS_LAYOUT = [
    {"id": "recepcion", "nombre": "RECEPCION",
     "x": 24, "y": 92, "w": 384, "h": 210},
    {"id": "almacenamiento", "nombre": "ALMACENAMIENTO",
     "x": 428, "y": 92, "w": 384, "h": 210},
    {"id": "despacho", "nombre": "DESPACHO",
     "x": 832, "y": 92, "w": 384, "h": 210},
]
SELECCION_INDEX = [0]


def _marca_tiempo():
    return time.strftime("%Y%m%d_%H%M%S")


def guardar_captura(img):
    """Guarda la captura en evidencias/capturas/. Devuelve (ok, ruta)."""
    asegurar_dirs()
    nombre = f"captura_monitor_{_marca_tiempo()}.png"
    ruta = CAPTURAS_DIR / nombre
    try:
        ok = cv2.imwrite(str(ruta), img) and ruta.exists() \
            and ruta.stat().st_size > 0
    except Exception:
        ok = False
    return ok, (str(ruta) if ok else None)


def exportar_historial(registro):
    """Exporta el historial a reportes/. Devuelve (ok, ruta)."""
    asegurar_dirs()
    destino = REPORTES_DIR / f"reporte_temperatura_{_marca_tiempo()}.csv"
    try:
        registro.exportar_csv(destino)
        ok = destino.exists() and destino.stat().st_size > 0
    except Exception:
        ok = False
    return ok, (str(destino) if ok else None)


def abrir_dashboard(servidor):
    servidor.iniciar()
    webbrowser.open(servidor.url)
    print(f"Tablero HTML: {servidor.url}")


def publicar_info_modelo(modelo):
    import json
    info = modelo.info_modelo()
    MODELO_INFO_JSON.write_text(json.dumps(info, indent=2),
                                 encoding="utf-8")


def ejecutar():
    asegurar_dirs()

    # Recursos
    gestor = GestorSensores()
    registro = Registro()
    servidor = None
    try:
        from dashboard import ServidorDashboard
        servidor = ServidorDashboard()
    except Exception as e:
        print(f"No se pudo iniciar el servidor del tablero: {e}")

    modelo = ModeloTFLite()
    publicar_info_modelo(modelo)

    motor = MotorMonitoreo(gestor, registro, modelo)
    gestor.iniciar()
    motor.iniciar()

    img = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    cv2.namedWindow("Monitor Inteligente de Temperatura",
                    cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Monitor Inteligente de Temperatura", ANCHO, ALTO)

    print("Monitor iniciado. Controles: A modo | 1/2/3 zona | W/S temp | "
          "T pruebas | H tablero | E exportar | G captura | Q salir")

    notif = None
    salir = False
    try:
        while not salir:
            estado = motor.estado()
            modo_demo = gestor.modo == "demostracion"
            dibujar_panel(img, estado, gestor,
                          ZONAS_LAYOUT[SELECCION_INDEX[0]]["id"], modo_demo)
            dibujar_notificacion(img, notif)
            cv2.imshow("Monitor Inteligente de Temperatura", img)

            tecla = cv2.waitKey(50) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):
                salir = True
            elif tecla in (ord("a"), ord("A")):
                gestor.modo = ("demostracion" if gestor.modo == "automatico"
                               else "automatico")
                print(f"Modo: {gestor.modo}")
            elif tecla == ord("1"):
                SELECCION_INDEX[0] = 0
            elif tecla == ord("2"):
                SELECCION_INDEX[0] = 1
            elif tecla == ord("3"):
                SELECCION_INDEX[0] = 2
            elif tecla in (ord("w"), ord("W")):
                zid = ZONAS_LAYOUT[SELECCION_INDEX[0]]["id"]
                gestor.ajustar_zona(zid, PASO_AJUSTE_MANUAL)
                gestor.modo = "demostracion"
                # Procesar de inmediato la nueva temperatura.
                s = gestor.sensores[zid]
                motor._procesar_zona(zid, s.temperatura, s.ultima_lectura)
                registro.escribir_estado_json()
            elif tecla in (ord("s"), ord("S")):
                zid = ZONAS_LAYOUT[SELECCION_INDEX[0]]["id"]
                gestor.ajustar_zona(zid, -PASO_AJUSTE_MANUAL)
                gestor.modo = "demostracion"
                s = gestor.sensores[zid]
                motor._procesar_zona(zid, s.temperatura, s.ultima_lectura)
                registro.escribir_estado_json()
            elif tecla in (ord("t"), ord("T")):
                print("Ejecutando cinco pruebas...")
                res = motor.ejecutar_pruebas()
                motor.estado_modelo = "PRUEBAS OK" \
                    if isinstance(res, list) else "PRUEBAS ERROR"
                # Refrescar estado para que se vea en el panel.
                estado = motor.estado()
            elif tecla in (ord("h"), ord("H")):
                if servidor:
                    abrir_dashboard(servidor)
            elif tecla in (ord("e"), ord("E")):
                ok, ruta = exportar_historial(registro)
                if ok:
                    notif = notificar(
                        "HISTORIAL EXPORTADO CORRECTAMENTE",
                        f"{os.path.basename(ruta)}  ->  {os.path.dirname(ruta)}")
                else:
                    notif = notificar(
                        "ERROR AL EXPORTAR EL HISTORIAL",
                        "No se pudo generar el archivo CSV", ok=False)
            elif tecla in (ord("g"), ord("G")):
                ok, ruta = guardar_captura(img.copy())
                if ok:
                    notif = notificar(
                        "CAPTURA GUARDADA CORRECTAMENTE",
                        f"{os.path.basename(ruta)}  ->  {os.path.dirname(ruta)}")
                else:
                    notif = notificar(
                        "ERROR AL GUARDAR LA CAPTURA",
                        "No se pudo escribir la imagen PNG", ok=False)
    finally:
        motor.detener()
        gestor.detener()
        if servidor:
            servidor.detener()
        registro.escribir_estado_json()
        cv2.destroyAllWindows()
        print("Monitor cerrado correctamente.")


if __name__ == "__main__":
    ejecutar()
