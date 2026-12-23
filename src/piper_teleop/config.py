"""Configuration: one YAML file, with strict overrides."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT = Path(__file__).with_name("default.yaml")


class ConfigError(ValueError):
    pass


@dataclass
class _Switch:
    """A YAML boolean with the word that was typed, because `off` can also be the name of a mode."""

    value: bool
    word: str


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor(
    "tag:yaml.org,2002:bool", lambda loader, node: _Switch(yaml.SafeLoader.construct_yaml_bool(loader, node), node.value)
)


def _plain(value, like):
    """Resolve switches: to the word where the default is a string, else to the boolean."""
    if isinstance(value, _Switch):
        return value.word if isinstance(like, str) else value.value
    if isinstance(value, list):
        return [_plain(v, like[0] if isinstance(like, list) and like else None) for v in value]
    return value


def _merge(base: dict, extra: dict, path: str = "", strict: bool = True) -> None:
    if not isinstance(extra, dict):
        raise ConfigError(f"'{path.rstrip('.') or 'config'}' is a group of settings; set one of: {', '.join(base)}")
    for key, value in extra.items():
        if key not in base:
            if not strict:
                continue
            raise ConfigError(f"unknown setting '{path}{key}'; choose from: {', '.join(base)}")
        old = base[key]
        if isinstance(old, dict):
            _merge(old, value, f"{path}{key}.", strict)
            continue
        value = _plain(value, old)
        number = isinstance(old, (int, float)) and not isinstance(old, bool)
        same = isinstance(value, (int, float)) and not isinstance(value, bool) if number else type(value) is type(old)
        if not same:
            raise ConfigError(f"'{path}{key}' must be like {old!r}, got {value!r}")
        base[key] = value


def load_config(file: str | None = None, overrides: list[str] = (), strict: bool = True) -> SimpleNamespace:
    """strict=False skips settings this version does not know, for files stored with older recordings."""
    data = yaml.safe_load(DEFAULT.read_text())
    if file:
        try:
            _merge(data, yaml.load(Path(file).read_text(), _Loader) or {}, strict=strict)
        except (OSError, yaml.YAMLError) as e:
            raise ConfigError(f"cannot read {file}: {e}") from e
    for item in overrides:
        dotted, _, raw = item.partition("=")
        nested = yaml.load(raw, _Loader)
        for key in reversed(dotted.split(".")):
            nested = {key: nested}
        _merge(data, nested)
    t = data["timing"]
    if t["physics_hz"] % t["control_hz"] or t["control_hz"] % t["record_hz"]:
        raise ConfigError("timing: physics_hz must be a multiple of control_hz, and control_hz of record_hz")
    cfg = SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in data.items()})
    cfg.raw = data
    return cfg
