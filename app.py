"""Punto de entrada de la aplicacion.

Uso:
    python app.py            -> abre el panel OpenCV
    python app.py --entrenar -> reentrena el modelo y lo convierte
"""
import sys


def main():
    if "--entrenar" in sys.argv:
        from modelo_temperatura import main as entrenar
        entrenar()
        return
    from monitor import ejecutar
    ejecutar()


if __name__ == "__main__":
    main()
