"""Read the station configuration files in config/."""

from functools import cache
from pathlib import Path

import yaml

from src.utils.paths import CONFIG_DIR


@cache
def load(name: str | Path) -> dict:
    """Return config/<name>.yaml as a dict. The result is cached; treat it as read-only."""
    path = name if isinstance(name, Path) else CONFIG_DIR / f"{name}.yaml"
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a mapping")
    return config
