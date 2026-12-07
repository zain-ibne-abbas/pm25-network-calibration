"""Small shared helpers: config loading and project paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as fh:
        return yaml.safe_load(fh)


def p(rel: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    rel = Path(rel)
    return rel if rel.is_absolute() else ROOT / rel
