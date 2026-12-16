"""Load the project configuration (configs/config.yaml)."""

from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("configs/config.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Read the YAML config file and return it as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
