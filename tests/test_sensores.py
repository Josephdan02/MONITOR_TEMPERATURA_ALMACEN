"""Prueba unitaria: sensores virtuales."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configuracion import TEMPERATURA_MAX, TEMPERATURA_MIN, ZONAS
from sensor_simulado import GestorSensores, SensorSimulado


def test_sensores():
    g = GestorSensores()
    assert len(g.sensores) == 3
    assert set(g.sensores) == {z["id"] for z in ZONAS}

    # Cada sensor produce temperaturas validas e independientes.
    for s in g.sensores.values():
        t = s.temperatura
        assert TEMPERATURA_MIN <= t <= TEMPERATURA_MAX
        assert s.estado_regla() in ("NORMAL", "ALERTA")

    # forzar actualizacion
    for s in g.sensores.values():
        s._ultimo_tick = 0
    assert all(s.actualizar() for s in g.sensores.values())

    # modo demostracion: temperatura fija
    g.fijar_zona("recepcion", 22.5)
    assert g.sensores["recepcion"].temperatura == 22.5
    g.ajustar_zona("recepcion", 0.5)
    assert g.sensores["recepcion"].temperatura == 23.0
    g.ajustar_zona("recepcion", -5)
    assert g.sensores["recepcion"].temperatura == 18.0

    snap = g.snapshot()
    assert len(snap) == 3
    print("test_sensores: OK")


if __name__ == "__main__":
    test_sensores()
