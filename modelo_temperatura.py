"""Modelo de clasificacion de temperatura con TensorFlow / TFLite.

Regla del ejercicio:
    temperatura <  25.0 C  ->  clase 0  NORMAL
    temperatura >= 25.0 C  ->  clase 1  ALERTA

NOTA IMPORTANTE: en el proyecto anterior la regla era estrictamente
mayor que 25.0; aqui 25.0 ya pertenece a ALERTA, por lo que el modelo
se entrena de nuevo con la regla corregida.

Normalizacion: x_norm = (T - 10) / 30  ->  rango [0, 1].
La MISMA normalizacion se aplica en entrenamiento e inferencia.
"""
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np

from configuracion import MODELO_KERAS, MODELO_TFLITE, UMBRAL_ALERTA

T_MIN, T_MAX = 10.0, 40.0
N_DATOS = 1500
EPOCAS = 60
PRUEBAS = [20.0, 24.9, 25.0, 30.0, 40.0]


def normalizar(temp):
    """Convierte Celsius a la escala de entrada del modelo [0, 1]."""
    return (float(temp) - T_MIN) / (T_MAX - T_MIN)


def generar_datos(n=N_DATOS, semilla=42):
    """Genera datos sinteticos uniformes en [10, 40] C con etiquetas."""
    rng = np.random.default_rng(semilla)
    x = rng.uniform(T_MIN, T_MAX, size=(n, 1)).astype("float32")
    # >= 25.0 -> ALERTA (clase 1)
    y = (x[:, 0] >= UMBRAL_ALERTA).astype("float32")
    x_norm = (x - T_MIN) / (T_MAX - T_MIN)
    return x_norm.astype("float32"), y


def entrenar(epochs=EPOCAS, verbose=1):
    """Entrena la red neuronal binaria y devuelve (modelo, metricas)."""
    import tensorflow as tf
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

    x_norm, y = generar_datos()
    # Barajado y division 80/20.
    rng = np.random.default_rng(7)
    idx = rng.permutation(len(y))
    corte = int(len(y) * 0.8)
    tr, te = idx[:corte], idx[corte:]
    x_tr, y_tr = x_norm[tr], y[tr]
    x_te, y_te = x_norm[te], y[te]

    modelo = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu", input_shape=(1,)),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(optimizer="adam", loss="binary_crossentropy",
                   metrics=["accuracy"])
    historial = modelo.fit(x_tr, y_tr, epochs=epochs, batch_size=32,
                           validation_split=0.1, verbose=verbose)

    metricas = {
        "total_datos": len(y),
        "clase_normal": int(np.sum(y == 0)),
        "clase_alerta": int(np.sum(y == 1)),
        "epochs": epochs,
        "perdida_final": float(historial.history["loss"][-1]),
        "exactitud_train": float(historial.history["accuracy"][-1]),
        "exactitud_val": float(historial.history["val_accuracy"][-1]),
        "exactitud_test": float(modelo.evaluate(x_te, y_te, verbose=0)[1]),
        "x_test": x_te, "y_test": y_te,
    }
    return modelo, metricas


def convertir_a_tflite(modelo):
    """Guarda modelo.keras y modelo.tflite; devuelve tamanos en bytes."""
    import tensorflow as tf
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

    MODELO_KERAS.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(str(MODELO_KERAS))
    conv = tf.lite.TFLiteConverter.from_keras_model(modelo)
    tflite = conv.convert()
    MODELO_TFLITE.write_bytes(tflite)
    return os.path.getsize(MODELO_KERAS), len(tflite)


class ModeloTFLite:
    """Envoltorio del interprete TFLite cargado una sola vez."""

    def __init__(self, ruta_modelo=None):
        import tensorflow as tf
        os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
        ruta_modelo = ruta_modelo or MODELO_TFLITE
        if not os.path.exists(ruta_modelo) or os.path.getsize(ruta_modelo) == 0:
            raise FileNotFoundError(
                f"No existe un modelo valido en {ruta_modelo}. "
                "Ejecute: python modelo_temperatura.py --entrenar")
        self._tf = tf
        self.interprete = tf.lite.Interpreter(model_path=str(ruta_modelo))
        self.interprete.allocate_tensors()
        self.entrada = self.interprete.get_input_details()[0]
        self.salida = self.interprete.get_output_details()[0]

    def predecir_probabilidad(self, temperatura):
        """Devuelve P(alerta) para una temperatura en grados Celsius."""
        x = np.array([[normalizar(temperatura)]], dtype="float32")
        self.interprete.set_tensor(self.entrada["index"], x)
        self.interprete.invoke()
        prob = float(self.interprete.get_tensor(self.salida["index"])[0][0])
        return prob

    def predecir_clase(self, temperatura):
        return int(self.predecir_probabilidad(temperatura) >= 0.5)

    def info_modelo(self):
        """Devuelve metadatos del modelo para la seccion TinyML."""
        tam_tflite = os.path.getsize(MODELO_TFLITE) \
            if os.path.exists(MODELO_TFLITE) else 0
        tam_keras = os.path.getsize(MODELO_KERAS) \
            if os.path.exists(MODELO_KERAS) else 0
        return {
            "tamano_keras": tam_keras,
            "tamano_tflite": tam_tflite,
            "entrada_shape": [int(x) for x in self.entrada["shape"]],
            "entrada_dtype": str(self.entrada["dtype"]),
            "salida_shape": [int(x) for x in self.salida["shape"]],
        }


def clasificar_regla(temperatura):
    """Clasificacion directa por la regla del ejercicio."""
    return "ALERTA" if temperatura >= UMBRAL_ALERTA else "NORMAL"


def ejecutar_pruebas(modelo):
    """Ejecuta las cinco pruebas obligatorias con el TFLite real."""
    resultados = []
    for t in PRUEBAS:
        prob = modelo.predecir_probabilidad(t)
        clase_mod = int(prob >= 0.5)
        clase_esp = int(t >= UMBRAL_ALERTA)
        resultados.append({
            "numero": PRUEBAS.index(t) + 1,
            "temperatura": t,
            "esperada": "ALERTA" if clase_esp else "NORMAL",
            "probabilidad": prob,
            "predicha": "ALERTA" if clase_mod else "NORMAL",
            "coincide": clase_mod == clase_esp,
        })
    return resultados


def main():
    """Entrena, convierte y ejecuta las cinco pruebas."""
    import json
    from configuracion import asegurar_dirs, PRUEBAS_JSON

    asegurar_dirs()
    modelo, metricas = entrenar()
    tam_k, tam_t = convertir_a_tflite(modelo)
    print(f"\nDatos: {metricas['total_datos']} "
          f"(NORMAL={metricas['clase_normal']}, "
          f"ALERTA={metricas['clase_alerta']})")
    print(f"Epocas: {metricas['epochs']} | "
          f"acc_train={metricas['exactitud_train']:.4f} | "
          f"acc_test={metricas['exactitud_test']:.4f} | "
          f"loss={metricas['perdida_final']:.4f}")
    print(f"modelo.keras  : {tam_k} bytes ({tam_k/1024:.1f} KB)")
    print(f"modelo.tflite : {tam_t} bytes ({tam_t/1024:.1f} KB)")

    tfl = ModeloTFLite()
    pruebas = ejecutar_pruebas(tfl)
    print("\n--- CINCO PRUEBAS (TFLite real) ---")
    print(f"{'N':>2} {'T(C)':>6} {'Esperada':>9} {'P(alerta)':>9} "
          f"{'Predicha':>9}  Coincidencia")
    for p in pruebas:
        print(f"{p['numero']:>2} {p['temperatura']:>6.1f} "
              f"{p['esperada']:>9} {p['probabilidad']:>9.4f} "
              f"{p['predicha']:>9}  "
              f"{'OK' if p['coincide'] else 'DIFERENCIA'}")
    PRUEBAS_JSON.write_text(
        json.dumps(pruebas, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"\nResultados guardados en {PRUEBAS_JSON}")
    print("Nota: la red neuronal aprende una aproximacion del umbral; "
          "errores muy cercanos a 25.0 C son posibles y se registran "
          "como discrepancias.")


if __name__ == "__main__":
    import sys
    if "--entrenar" in sys.argv or not MODELO_TFLITE.exists():
        main()
    else:
        print("Modelo ya existe. Use --entrenar para reentrenar.")
