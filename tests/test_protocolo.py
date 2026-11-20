"""Protocolo (T43): la tabla de parámetros cubre todo config.yaml y sigue sus valores."""

import copy

from oe3 import protocolo
from oe3.config import cargar_config


def test_cada_clave_de_config_aparece_en_la_tabla_de_parametros():
    cfg = cargar_config()
    md = protocolo.generar(cfg)
    tabla = md[md.index("## 13. Parámetros de config.yaml"):]
    claves = protocolo.aplanar(cfg)
    assert len(claves) > 50
    for clave in claves:
        assert f"| `{clave}` |" in tabla, clave


def test_las_justificaciones_corresponden_a_claves_existentes():
    # una clave mal escrita en JUSTIFICACIONES dejaría su parámetro como "por justificar"
    claves = protocolo.aplanar(cargar_config())
    sobrantes = set(protocolo.JUSTIFICACIONES) - set(claves)
    assert not sobrantes, sobrantes


def test_estados_validos_y_clave_nueva_queda_por_justificar():
    cfg = copy.deepcopy(cargar_config())
    cfg["calidad"]["parametro_nuevo"] = 1
    filas = {f["clave"]: f for f in protocolo.tabla_parametros(cfg)}
    # sesión 10: se agrega el estado "convención del protocolo"
    assert {f["estado"] for f in filas.values()} <= set(protocolo.ESTADOS)
    assert filas["calidad.parametro_nuevo"]["estado"] == protocolo.POR_JUSTIFICAR
    assert "`calidad.parametro_nuevo`" in protocolo.generar(cfg).split("**Por justificar")[1]


def test_el_protocolo_sigue_los_valores_de_config():
    cfg = copy.deepcopy(cargar_config())
    cfg["disparadores"]["horas_min_dia"] = 17
    cfg["seleccion"]["tolerancia_cvrmse_pp"] = 3
    md = protocolo.generar(cfg)
    assert "≥ 17 horas utilizables" in md
    assert "más de 3 puntos" in md


def test_parametros_con_referencia_y_convenciones_sesion10():
    filas = {f["clave"]: f for f in protocolo.tabla_parametros(cargar_config())}
    for clave in ("disparadores.cv_rmse_max_pct", "disparadores.nmbe_max_pct",
                  "disparadores.cusum_k_sigma", "disparadores.cusum_h_sigma",
                  "linea_base.umbral_sigma"):
        assert filas[clave]["estado"] == protocolo.JUSTIFICADO, clave
    for clave in ("validacion.ventana_inicial_dias", "validacion.horizonte_dias",
                  "disparadores.revision_programada_dias"):
        assert filas[clave]["estado"] == protocolo.CONVENCION, clave
    md = protocolo.generar(cargar_config())
    assert "## 14. Referencias" in md and "Montgomery" in md and "Guideline 14" in md
    assert "**Por justificar (0):** ninguno." in md


def test_horario_justificado_por_la_sede_con_su_limitacion():
    # sesión 15: la sede confirmó el horario declarado; encendido y apagado manuales
    filas = {f["clave"]: f for f in protocolo.tabla_parametros(cargar_config())}
    for clave in ("horario.laborable.noche", "horario.laborable.mediodia",
                  "horario.no_laborable.noche", "horario.no_laborable.mediodia"):
        assert filas[clave]["estado"] == protocolo.JUSTIFICADO, clave
        assert "declarado por la sede" in filas[clave]["justificacion"], clave
    md = protocolo.generar(cargar_config())
    limitaciones = md[md.index("## 11. Limitaciones"):md.index("## 12.")]
    assert "Horario de los aires aproximado" in limitaciones
