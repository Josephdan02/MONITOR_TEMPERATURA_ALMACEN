"""Prueba unitaria: registro historico persistente."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registro import Registro


def test_registro():
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "hist.csv"
        r = Registro(ruta_csv=csv_path)

        # Guardar lecturas de las tres zonas.
        r.registrar("recepcion", 22.5, 0.02, "NORMAL", "NORMAL")
        r.registrar("almacenamiento", 27.8, 0.97, "ALERTA", "ALERTA")
        r.registrar("despacho", 23.4, 0.08, "NORMAL", "NORMAL")
        r.registrar("recepcion", 25.1, 0.50, "ALERTA", "NORMAL")  # discrepancia

        assert len(r._snapshot_df()) == 4
        assert csv_path.exists()

        # Consulta por zona.
        rec = r.historial(zona="recepcion")
        assert len(rec) == 2

        # Solo alertas.
        alertas = r.historial(solo_alertas=True)
        assert len(alertas) == 2
        assert all(a["estado_regla"] == "ALERTA" for a in alertas)

        # Solo discrepancias.
        desc = r.historial(solo_discrepancias=True)
        assert len(desc) == 1
        assert desc[0]["zona"] == "recepcion"

        # Ultimo por zona.
        ultimos = r.ultimo_por_zona()
        assert set(ultimos) == {"recepcion", "almacenamiento", "despacho"}
        assert ultimos["recepcion"]["temperatura"] == 25.1

        # Estadisticas.
        est = r.estadisticas()
        assert est["total_lecturas"] == 4
        assert est["total_alertas"] == 2
        assert est["total_discrepancias"] == 1

        # Exportacion CSV.
        dest = Path(td) / "export.csv"
        r.exportar_csv(dest)
        assert dest.exists() and dest.stat().st_size > 0

        # Persistencia: nueva instancia lee el mismo CSV.
        r2 = Registro(ruta_csv=csv_path)
        assert len(r2._snapshot_df()) == 4

        # escribir_estado_json usa ESTADO_JSON global; solo verificar que no falla.
        r.escribir_estado_json()

    print("test_registro: OK")


if __name__ == "__main__":
    test_registro()
