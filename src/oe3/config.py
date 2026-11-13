"""Carga de config.yaml y rutas del proyecto."""

from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]


def cargar_config(ruta: str | Path | None = None) -> dict:
    """Lee config.yaml (por defecto, el de la raíz del repositorio)."""
    ruta = Path(ruta) if ruta else RAIZ / "config.yaml"
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta_datos(cfg: dict, clave: str) -> Path:
    """Ruta absoluta de una carpeta de datos: 'crudos', 'procesados' o 'externos'."""
    return RAIZ / cfg["datos"][clave]
