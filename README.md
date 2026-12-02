# Monitor Inteligente de Temperatura para Almacen (3 zonas)

Proyecto academico SENATI: monitor de temperatura de un almacen con tres
zonas (Recepcion, Almacenamiento, Despacho) usando OpenCV para el panel
de escritorio, TensorFlow Lite para la clasificacion y un tablero HTML
para consultar el historial.

## 1. Descripcion del caso

Un almacen necesita conocer la ultima temperatura registrada en cada
zona. El encargado debe identificar que zona presenta alerta, a que hora
ocurrio y que temperatura se registro.

**Regla de clasificacion:**

- Temperatura **< 25.0 C** -> **NORMAL** (clase 0)
- Temperatura **>= 25.0 C** -> **ALERTA** (clase 1)

El sistema compara la regla directa con la prediccion real del modelo
TensorFlow Lite y registra cualquier diferencia (discrepancia).

## 2. Objetivo del sistema

- Simular tres sensores de temperatura independientes en la PC.
- Clasificar cada lectura con un modelo TFLite real (red neuronal).
- Mostrar un panel OpenCV profesional con LEDs, estados, alertas y
  controles visibles.
- Mantener un historial persistente (CSV/JSON) consultable desde un
  tablero HTML local con filtros, graficos y exportacion.
- Ejecutarse directamente con `python app.py`.

## 3. Arquitectura

```
sensor_simulado.py  -> 3 sensores virtuales (random walk + deriva)
        |
        v
modelo_temperatura.py -> ModeloTFLite (interprete cargado 1 vez)
        |                     | regla directa (>=25)
        v                     v
     registro.py  -> historial.csv + estado.json
        |
        +--> monitor.py (panel OpenCV, hilo de lectura)
        +--> dashboard.py (servidor HTTP localhost:8765)
                    -> dashboard/index.html + dashboard.js + styles.css
```

- `configuracion.py`: rutas multiplataforma (funciona en desarrollo y
  dentro del .exe de PyInstaller) y parametros.
- `main.py` / `app.py`: punto de entrada.
- `generar_evidencias.py`: regenera las capturas de `evidencias/`.
- `tests/`: pruebas automatizadas de sensores, modelo, registro y panel.

## 4. Herramientas utilizadas

- Python 3.12 (Windows 11)
- OpenCV 4.12 (`opencv-python`) - panel grafico
- TensorFlow 2.22 / Keras - entrenamiento y `tf.lite.Interpreter`
- NumPy 2.2, pandas 3.1 - datos y persistencia
- HTML5 + CSS3 + JavaScript (sin dependencias externas) - tablero

Versiones exactas en `requirements.txt`.

## 5. Instalacion

```powershell
cd "D:\5 SEMESTRE\MONITOR_TEMPERATURA_ALMACEN"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 6. Ejecucion

La forma principal de iniciar el proyecto es:

```powershell
python app.py
```

Esto abre el panel OpenCV e inicia automaticamente los sensores, el
modelo TFLite, el registro y el servidor del tablero HTML. Para
reentrenar el modelo manualmente:

```powershell
python app.py --entrenar
python modelo_temperatura.py
```

## 7. Funcionamiento del panel OpenCV

- Tres tarjetas (Recepcion, Almacenamiento, Despacho) con temperatura,
  estado NORMAL/ALERTA, LED virtual, probabilidad del modelo, fecha y
  hora.
- Panel de alertas recientes y contadores (lecturas, alertas,
  discrepancias).
- Las lecturas se generan en un hilo cada ~2.5 s; la interfaz se
  actualiza a ~20 fps sin bloquearse.

### Controles

| Tecla | Accion |
|---|---|
| `A` | Alternar modo automatico / demostracion |
| `1` `2` `3` | Seleccionar Recepcion / Almacenamiento / Despacho |
| `W` / `S` | Subir / bajar temperatura de la zona seleccionada |
| `T` | Ejecutar las cinco pruebas del modelo |
| `H` | Abrir el tablero HTML en el navegador |
| `E` | Exportar historial a CSV (muestra notificacion) |
| `G` | Guardar captura del panel en `evidencias/capturas/` |
| `Q` | Cerrar el monitor |

El panel incluye la seccion **CONTROLES DEL MONITOR** con todas las
teclas, la zona seleccionada y el modo actual (AUTOMATICO/MANUAL).
Las acciones E y G muestran una notificacion temporal de exito o error.

## 8. Uso del tablero HTML

- Se abre con la tecla `H` o directamente en
  `http://127.0.0.1:8765/` mientras el monitor este activo.
- Muestra resumen (total lecturas, alertas, discrepancias, ultima
  actualizacion), una tarjeta por zona, grafico temporal con linea de
  umbral en 25.0 C y tabla de historial.
- Filtros: por zona, por estado, solo alertas, solo discrepancias.
- Boton **Exportar CSV** descarga el historial completo.
- Se actualiza automaticamente cada 2 s leyendo `estado.json` y
  `historial.csv` a traves del servidor local (solo `127.0.0.1`, sin
  internet).

## 9. Funcionamiento de los sensores

`_sensor_simulado.py` implementa tres sensores virtuales independientes.
Cada uno evoluciona con una caminata aleatoria (random walk) suave mas
un componente sinusoidal y una deriva lenta del objetivo, dentro del
rango 10-40 C con un decimal de precision. Esto produce variaciones
progresivas y realistas, observables durante la demostracion.

- **Modo automatico**: las tres zonas evolucionan solas.
- **Modo demostracion** (`A`, luego `W`/`S`): el operador fija o ajusta
  la temperatura de la zona seleccionada.

Temperaturas iniciales de demostracion (ejemplos, no resultados de
prueba): Recepcion 22.5 C, Almacenamiento 27.8 C, Despacho 23.4 C.

## 10. Entrenamiento del modelo

`modelo_temperatura.py` genera 1500 temperaturas sinteticas uniformes en
[10, 40] C, etiqueta clase 1 cuando `T >= 25.0` (ALERTA) y clase 0 en
caso contrario, baraja y divide 80/20.

Arquitectura:

```
Entrada (1) -> Dense(16, relu) -> Dense(8, relu) -> Dense(1, sigmoid)
```

- Optimizador Adam, loss `binary_crossentropy`, metrica `accuracy`.
- Normalizacion de entrada: `(T - 10) / 30` -> rango [0, 1]. **La misma
  normalizacion se usa en entrenamiento e inferencia.**
- 60 epocas, batch 32.

Resultados reales de esta ejecucion:

- Datos: 1500 (758 NORMAL / 742 ALERTA)
- exactitud_train = 0.9926, exactitud_test = 1.0000, loss = 0.0515
- `modelo.keras`: 27 765 bytes (27.1 KB)
- `modelo.tflite`: 2 852 bytes (2.8 KB)

## 11. Conversion a TensorFlow Lite

`convertir_a_tflite()` guarda `modelo.keras` y exporta
`modelo.tflite` con `tf.lite.TFLiteConverter`. La clase `ModeloTFLite`
carga el interprete **una sola vez**, asigna tensores, prepara la
entrada normalizada, ejecuta `invoke()` y devuelve la probabilidad de
alerta. No se reentrena ni se recarga el modelo en cada lectura; si el
`.tflite` existe y es valido, se reutiliza.

## 12. Las cinco pruebas

Se ejecutan con el interprete TFLite real (`ejecutar_pruebas`):

| # | Temperatura | Esperada | P(alerta) | Predicha | Resultado |
|---|---|---|---|---|---|
| 1 | 20.0 C | NORMAL | 0.0035 | NORMAL | OK |
| 2 | 24.9 C | NORMAL | 0.4737 | NORMAL | OK |
| 3 | 25.0 C | ALERTA | 0.5019 | ALERTA | OK |
| 4 | 30.0 C | ALERTA | 0.9926 | ALERTA | OK |
| 5 | 40.0 C | ALERTA | 0.9999 | ALERTA | OK |

**Analisis del limite:** a 25.0 C la regla marca ALERTA y el modelo
predijo ALERTA con P=0.5019, muy cerca del umbral 0.5. La red neuronal
aprende una aproximacion suave de la relacion temperatura-clase, no una
regla exacta; por eso puede equivocarse o quedar indecisa en valores
muy cercanos al limite. Esas diferencias se registran como
discrepancias (coincidencia = False) y se muestran en ambar tanto en el
panel como en el tablero.

## 13. Comparacion de clasificaciones

Cada lectura produce dos estados:

- `estado_regla`: comparacion directa `T >= 25.0`.
- `estado_modelo`: `P(alerta) >= 0.5` del TFLite.

Ambos se guardan en `historial.csv`; si difieren, `coincidencia=False`,
se incrementa el contador de discrepancias y el LED de la zona se muestra
en ambar como advertencia.

## 14. Exportacion del historial

- Tecla `E` en el panel: guarda
  `reportes/reporte_temperatura_AAAAMMDD_HHMMSS.csv` y muestra una
  notificacion de confirmacion.
- Boton **Exportar CSV** del tablero HTML: descarga
  `historial_temperatura.csv` con todas las lecturas.
- Columnas: `id, zona, temperatura, fecha, hora, probabilidad,
  estado_regla, estado_modelo, coincidencia`.

## 15. Importancia de TinyML

- **Tamano del modelo:** `modelo.tflite` ocupa 2.8 KB (frente a 27.1 KB
  de `modelo.keras`), lo que facilita su distribucion y almacenamiento en
  dispositivos con recursos limitados.
- **Memoria RAM:** durante la inferencia el modelo necesita memoria para
  cargar tensores, procesar la entrada y almacenar resultados
  intermedios; un modelo pequeno reduce esa huella.
- **Velocidad:** los modelos compactos requieren menos computo, lo que
  facilita ejecutarlos en procesadores de baja capacidad.
- **Consumo energetico:** menos operaciones implican menor consumo, clave
  en dispositivos embebidos.
- **TinyML:** busca ejecutar modelos de ML directamente en
  microcontroladores y sistemas embebidos. **Este proyecto se ejecuta en
  una PC y simula los sensores**: demuestra los principios aplicables a
  TinyML, pero no es una implementacion fisica sobre hardware embebido.

La seccion "TinyML" del tablero muestra los tamanos reales, la forma de
entrada `[1,1]` y el tipo `float32` con normalizacion `(T-10)/30`.

## 16. Organización de archivos generados

- `datos/`: historial persistente (`historial.csv`) y archivos JSON del
  sistema (`estado.json`, `pruebas.json`, `modelo_info.json`).
- `reportes/`: exportaciones CSV generadas con la tecla `E`
  (`reporte_temperatura_AAAAMMDD_HHMMSS.csv`).
- `evidencias/`: capturas fijas del proyecto (panel, zonas, pruebas,
  tablero).
- `evidencias/capturas/`: capturas PNG generadas con la tecla `G`
  (`captura_monitor_AAAAMMDD_HHMMSS.png`). No se sobreescriben.

## 18. Pruebas

```powershell
cd tests
python test_sensores.py
python test_modelo.py
python test_registro.py
python test_dashboard.py
```

Cubren: existencia de las tres zonas, rangos de temperatura, carga del
TFLite, inferencia real, probabilidad en [0,1], las cinco pruebas,
persistencia del registro, filtros, exportacion y render del panel.
