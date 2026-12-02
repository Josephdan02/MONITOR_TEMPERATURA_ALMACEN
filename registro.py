"""Registro historico persistente de las lecturas de temperatura.

Cada lectura genera un registro con: id, zona, temperatura, fecha,
hora, probabilidad del modelo, estado segun la regla directa, estado
segun TensorFlow Lite y si ambas clasificaciones coinciden.

Persistencia:
  - historial.csv : historial completo (una fila por lectura).
  - estado.json   : ultima lectura por zona + resumen (para el panel
                    y el tablero HTML).
"""
import json
import os
import threading
import time
from datetime import datetime

import pandas as pd

from configuracion import (COLUMNAS_HISTORIAL, ESTADO_JSON,
                           HISTORIAL_CSV, asegurar_dirs)


class Registro:
    def __init__(self, ruta_csv=None):
        asegurar_dirs()
        self.ruta_csv = ruta_csv or HISTORIAL_CSV
        self._lock = threading.Lock()
        self._contador = 0
        self._cargar()

    # ------------------------------------------------------------------
    def _cargar(self):
        if self.ruta_csv.exists() and self.ruta_csv.stat().st_size > 0:
            try:
                self.df = pd.read_csv(self.ruta_csv,
                                      dtype={"zona": str})
                self.df = self.df.reindex(columns=COLUMNAS_HISTORIAL)
            except Exception:
                self.df = pd.DataFrame(columns=COLUMNAS_HISTORIAL)
        else:
            self.df = pd.DataFrame(columns=COLUMNAS_HISTORIAL)
        self._contador = (int(self.df["id"].max())
                          if len(self.df) else 0)

    def _guardar(self):
        self.df.to_csv(self.ruta_csv, index=False)

    # ------------------------------------------------------------------
    def registrar(self, zona, temperatura, probabilidad,
                  estado_regla, estado_modelo):
        """Agrega una lectura y la persiste. Devuelve el registro."""
        ahora = datetime.now()
        coincide = estado_regla == estado_modelo
        with self._lock:
            self._contador += 1
            fila = {
                "id": self._contador,
                "zona": zona,
                "temperatura": round(float(temperatura), 1),
                "fecha": ahora.strftime("%Y-%m-%d"),
                "hora": ahora.strftime("%H:%M:%S"),
                "probabilidad": round(float(probabilidad), 4),
                "estado_regla": estado_regla,
                "estado_modelo": estado_modelo,
                "coincidencia": coincide,
            }
            self.df = pd.concat(
                [self.df, pd.DataFrame([fila])], ignore_index=True)
            self._guardar()
            return fila

    # ------------------------------------------------------------------
    def _snapshot_df(self):
        with self._lock:
            return self.df.copy()

    def ultimo_por_zona(self):
        """Ultima lectura de cada zona."""
        df = self._snapshot_df()
        if df.empty:
            return {}
        return {z: g.iloc[-1].to_dict()
                for z, g in df.groupby("zona")}

    def historial(self, zona=None, solo_alertas=False,
                  solo_discrepancias=False, limite=None):
        """Consulta el historial con filtros opcionales."""
        df = self._snapshot_df()
        if df.empty:
            return []
        if zona:
            df = df[df["zona"] == zona]
        if solo_alertas:
            df = df[df["estado_regla"] == "ALERTA"]
        if solo_discrepancias:
            df = df[df["coincidencia"] == False]  # noqa: E712
        df = df.tail(limite) if limite else df
        return df.to_dict("records")

    def alertas_recientes(self, n=5):
        df = self._snapshot_df()
        if df.empty:
            return []
        return df[df["estado_regla"] == "ALERTA"].tail(n) \
            .to_dict("records")[::-1]

    def estadisticas(self):
        df = self._snapshot_df()
        total = len(df)
        alertas = int((df["estado_regla"] == "ALERTA").sum()) \
            if total else 0
        discrepancias = int((df["coincidencia"] == False).sum()) \
            if total else 0
        return {"total_lecturas": total, "total_alertas": alertas,
                "total_discrepancias": discrepancias,
                "ultima_actualizacion": datetime.now()
                .strftime("%Y-%m-%d %H:%M:%S")}

    def exportar_csv(self, destino):
        df = self._snapshot_df()
        df.to_csv(destino, index=False)
        return str(destino)

    # ------------------------------------------------------------------
    def escribir_estado_json(self, extra=None):
        """Publica estado.json para el tablero HTML y el panel."""
        datos = {
            "zonas": self.ultimo_por_zona(),
            "resumen": self.estadisticas(),
            "ultimas_alertas": self.alertas_recientes(8),
        }
        if extra:
            datos.update(extra)
        tmp = ESTADO_JSON.with_name(
            f"{ESTADO_JSON.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(datos, indent=2,
                                  ensure_ascii=False, default=str),
                       encoding="utf-8")
        for intento in range(5):
            try:
                tmp.replace(ESTADO_JSON)
                break
            except PermissionError:
                if intento == 4:
                    raise
                time.sleep(0.05)
        else:
            tmp.unlink(missing_ok=True)
        return datos
