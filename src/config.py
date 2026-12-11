"""Wczytywanie konfiguracji i rozwiązywanie ścieżek względem katalogu projektu."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """Ścieżka względna -> względem katalogu projektu; absolutna bez zmian."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
