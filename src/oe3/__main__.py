"""Flujo completo del pre-análisis: ``uv run python -m oe3``.

1. Depuración: crudos → data/processed/dataset_horario.parquet, reports/calidad_dataset.md y
   reports/umbrales_calidad.md (ver docs/procedimiento_depuracion.md).
2. Evaluación: validación por origen móvil, matriz comparativa y selección del modelo.
3. Línea base: carga la versión vigente de reports/versiones_lb.csv (la primera vez crea v1)
   y predice con ella, sin reentrenar → data/processed/linea_base.parquet.
4. EnPI diario: reports/enpi_diario.csv.
5. Disparadores de revisión: reports/disparadores.csv, episodios.csv y cusum_diario.csv.
6. Prueba de detección: reports/deteccion.csv y reports/figuras/f_deteccion.png.
7. Suficiencia de datos y análisis de potencia: reports/suficiencia.md y potencia.md.
8. Gráficas, análisis exploratorio (reports/descriptores.csv y variables.md), diagnóstico de
   residuos (reports/residuos.md), curva de aprendizaje e informe:
   reports/figuras/*.png y reports/informe_preanalisis.html.
9. Protocolo: docs/protocolo.md (valores leídos de config.yaml).

Una versión nueva de la línea base solo entra con
``uv run python -m oe3.registry proponer --hasta AAAA-MM-DD --motivo "texto"``.
"""

from oe3 import (
    baseline,
    clean,
    deteccion,
    enpi,
    evaluate,
    informe,
    potencia,
    protocolo,
    suficiencia,
    triggers,
)


def main():
    print("== 1. Depuración")
    clean.main()
    print("== 2. Evaluación y selección del modelo")
    evaluate.main([])
    print("== 3. Línea base (versión vigente)")
    lb, info = baseline.main()
    print("== 4. EnPI diario")
    enpi.main()
    print("== 5. Disparadores de revisión")
    triggers.main(lb, info["sigma_cusum"])
    print("== 6. Prueba de detección")
    deteccion.main(lb, info["sigma_cusum"])
    print("== 7. Suficiencia de datos y análisis de potencia")
    suficiencia.main()
    potencia.main()
    print("== 8. Gráficas e informe")
    salida = informe.main(lb, info)
    print("== 9. Protocolo")
    protocolo.main()
    print(f"\nInforme del pre-análisis: {salida}")


if __name__ == "__main__":
    main()
