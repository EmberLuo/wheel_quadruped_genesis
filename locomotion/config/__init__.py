"""YAML configuration with relative base files and nested overrides."""
from pathlib import Path

import yaml


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path) -> dict:
    seen = set()

    def read(path):
        path = path.resolve()
        if path in seen:
            raise ValueError(f'Circular configuration inheritance at {path}')
        seen.add(path)
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError(f'Expected a YAML mapping in {path}')
        if 'base' not in data:
            return data
        parent = data.pop('base')
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError(f'Invalid base configuration in {path}')
        return _merge(read(path.parent / parent), data)

    return read(Path(config_path))
