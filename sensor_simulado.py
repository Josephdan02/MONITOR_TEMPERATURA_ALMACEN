"""Sensores virtuales de temperatura para las tres zonas del almacen.

No se usa hardware real: cada zona tiene un sensor simulado que genera
lecturas realistas mediante una caminata aleatoria (random walk) con
deriva lenta y un componente sinusoidal, de modo que las temperaturas
cambian de forma progresiva y observable durante la demostracion.

Modos:
  - automatico: las tres zonas evolucionan solas.
  - demostracion: las temperaturas se fijan manualmente (teclas W/S).
"""
import threading
import time

import numpy as np

from configuracion import (TEMPERATURA_MAX, TEMPERATURA_MIN,
                           INTERVALO_LECTURA_SEG, ZONAS, UMBRAL_ALERTA)


class SensorSimulado:
    """Un sensor virtual de temperatura para una zona."""

    def __init__(self, zona_id, nombre, temperatura_inicial,
                 semilla=None):
        self.zona_id = zona_id
        self.nombre = nombre
        self._lock = threading.Lock()
        self._temp = float(temperatura_inicial)
        self._objetivo = float(temperatura_inicial)
        self._fase = float(np.random.default_rng(semilla).uniform(0, 6.28))
        self._contador = 0
        self._ultima_lectura = self._ahora()
        self._ultimo_tick = time.monotonic()

    @staticmethod
    def _ahora():
        return time.strftime("%Y-%m-%d %H:%M:%S")

    @property
    def temperatura(self):
        with self._lock:
            return self._temp

    @property
    def ultima_lectura(self):
        return self._ultima_lectura

    def fijar_temperatura(self, valor):
        """Modo demostracion: fija la temperatura exacta de la zona."""
        with self._lock:
            self._temp = float(np.clip(valor, TEMPERATURA_MIN,
                                       TEMPERATURA_MAX))
            self._objetivo = self._temp
            self._registrar_lectura()

    def ajustar(self, delta):
        """Sube o baja la temperatura manualmente (paso configurable)."""
        with self._lock:
            self._temp = float(np.clip(self._temp + delta,
                                       TEMPERATURA_MIN, TEMPERATURA_MAX))
            self._objetivo = self._temp
            self._registrar_lectura()

    def _registrar_lectura(self):
        self._ultima_lectura = self._ahora()
        self._ultimo_tick = time.monotonic()

    def actualizar(self):
        """Avanza la simulacion un paso. Devuelve True si hay lectura nueva."""
        ahora = time.monotonic()
        if ahora - self._ultimo_tick < INTERVALO_LECTURA_SEG:
            return False
        with self._lock:
            self._contador += 1
            # El objetivo cambia lentamente (deriva de fondo).
            if self._contador % 8 == 0:
                self._objetivo = float(np.clip(
                    self._objetivo + np.random.uniform(-1.5, 1.5),
                    TEMPERATURA_MIN + 2, TEMPERATURA_MAX - 2))
            # Componente sinusoidal + ruido suave + atraccion al objetivo.
            onda = 0.6 * np.sin(self._contador / 6.0 + self._fase)
            ruido = np.random.uniform(-0.25, 0.25)
            atraccion = (self._objetivo - self._temp) * 0.15
            self._temp = float(np.clip(
                self._temp + atraccion + ruido + onda * 0.05,
                TEMPERATURA_MIN, TEMPERATURA_MAX))
            self._registrar_lectura()
            return True

    def estado_regla(self):
        return "ALERTA" if self.temperatura >= UMBRAL_ALERTA else "NORMAL"


class GestorSensores:
    """Administra los tres sensores virtuales de forma independiente."""

    # Temperaturas iniciales de demostracion (ejemplos, no resultados).
    INICIALES = {"recepcion": 22.5, "almacenamiento": 27.8,
                 "despacho": 23.4}

    def __init__(self):
        self.sensores = {}
        for i, z in enumerate(ZONAS):
            self.sensores[z["id"]] = SensorSimulado(
                z["id"], z["nombre"], self.INICIALES[z["id"]],
                semilla=100 + i)
        self._lock = threading.Lock()
        self._hilo = None
        self._activo = False
        self.modo = "automatico"   # "automatico" | "demostracion"
        self._on_lectura = None   # callback(zona_id, temperatura, timestamp)

    def registrar_callback(self, callback):
        self._on_lectura = callback

    def iniciar(self):
        if self._activo:
            return
        self._activo = True
        self._hilo = threading.Thread(target=self._bucle,
                                      name="sensores", daemon=True)
        self._hilo.start()

    def detener(self):
        self._activo = False
        if self._hilo:
            self._hilo.join(timeout=2)

    def _bucle(self):
        while self._activo:
            if self.modo == "automatico":
                for s in self.sensores.values():
                    if s.actualizar() and self._on_lectura:
                        self._on_lectura(s.zona_id, s.temperatura,
                                         s.ultima_lectura)
            # En modo demostracion las temperaturas quedan fijadas por
            # el operador (teclas W/S); no se genera evolucion automatica.
            time.sleep(0.2)

    # --- Controles de demostracion -------------------------------------
    def fijar_zona(self, zona_id, temperatura):
        self.sensores[zona_id].fijar_temperatura(temperatura)

    def ajustar_zona(self, zona_id, delta):
        self.sensores[zona_id].ajustar(delta)

    def snapshot(self):
        """Devuelve el estado actual de las tres zonas."""
        with self._lock:
            return {
                zid: {
                    "zona_id": s.zona_id,
                    "nombre": s.nombre,
                    "temperatura": round(s.temperatura, 1),
                    "ultima_lectura": s.ultima_lectura,
                    "estado_regla": s.estado_regla(),
                }
                for zid, s in self.sensores.items()
            }
