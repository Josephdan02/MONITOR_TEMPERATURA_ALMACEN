"""Prueba unitaria: modelo TensorFlow Lite real y cinco pruebas."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configuracion import MODELO_TFLITE
from modelo_temperatura import (ModeloTFLite, clasificar_regla,
                                ejecutar_pruebas)


def test_modelo():
    assert MODELO_TFLITE.exists()
    assert MODELO_TFLITE.stat().st_size > 0

    m = ModeloTFLite()
    info = m.info_modelo()
    print("Info modelo:", info)

    # Inferencia real: probabilidad en [0,1] y clase correcta.
    for t in (15.0, 25.0, 35.0):
        p = m.predecir_probabilidad(t)
        assert 0.0 <= p <= 1.0
        c = m.predecir_clase(t)
        assert c == int(p >= 0.5)

    # Normalizacion: 10 C -> ~0, 40 C -> ~1 en la entrada.
    from modelo_temperatura import normalizar
    assert abs(normalizar(10.0)) < 1e-6
    assert abs(normalizar(40.0) - 1.0) < 1e-6

    print("test_modelo: OK")


def test_cinco_pruebas():
    m = ModeloTFLite()
    resultados = ejecutar_pruebas(m)
    assert len(resultados) == 5
    for p in resultados:
        print(f"  {p['numero']}. {p['temperatura']}C -> "
              f"P={p['probabilidad']:.4f} {p['predicha']} "
              f"(esp. {p['esperada']}) "
              f"{'OK' if p['coincide'] else 'DIFERENCIA'}")
    # Regla directa
    assert clasificar_regla(20.0) == "NORMAL"
    assert clasificar_regla(24.9) == "NORMAL"
    assert clasificar_regla(25.0) == "ALERTA"
    assert clasificar_regla(40.0) == "ALERTA"
    print("test_cinco_pruebas: OK")


if __name__ == "__main__":
    test_modelo()
    test_cinco_pruebas()
