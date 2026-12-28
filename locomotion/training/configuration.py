"""Configuration loading helpers for the training stack."""

from __future__ import annotations

import pickle
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import yaml

from ..config import load_config as load_yaml_config


@dataclass
class ConfigBundle:
    """Container grouping all configuration sections required for training."""

    train: Dict[str, Any]
    environment: Dict[str, Any]
    observations: Dict[str, Any]
    reward: Dict[str, Any]
    commands: Dict[str, Any]
    curriculum: Dict[str, Any]
    domain_randomization: Dict[str, Any]
    terrain: Dict[str, Any]

    def as_dict(self) -> Dict[str, Dict[str, Any]]:
        """Return a serialisable view of the configuration bundle."""

        return {
            "train": self.train,
            "environment": self.environment,
            "observations": self.observations,
            "reward": self.reward,
            "commands": self.commands,
            "curriculum": self.curriculum,
            "domain_randomization": self.domain_randomization,
            "terrain": self.terrain,
        }

    def env_kwargs(self) -> Dict[str, Dict[str, Any]]:
        """Return keyword arguments expected by :class:`WheelLeggedEnv`."""

        return {
            "env_cfg": deepcopy(self.environment),
            "obs_cfg": deepcopy(self.observations),
            "reward_cfg": deepcopy(self.reward),
            "command_cfg": deepcopy(self.commands),
            "curriculum_cfg": deepcopy(self.curriculum),
            "domain_rand_cfg": deepcopy(self.domain_randomization),
            "terrain_cfg": deepcopy(self.terrain),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ConfigBundle":
        """Recreate a bundle from a serialised dictionary."""

        expected_keys = {
            "train",
            "environment",
            "observations",
            "reward",
            "commands",
            "curriculum",
            "domain_randomization",
            "terrain",
        }
        missing = expected_keys - payload.keys()
        if missing:
            raise KeyError(
                f"Missing configuration sections: {sorted(missing)}")
        return cls(
            train=deepcopy(payload["train"]),
            environment=deepcopy(payload["environment"]),
            observations=deepcopy(payload["observations"]),
            reward=deepcopy(payload["reward"]),
            commands=deepcopy(payload["commands"]),
            curriculum=deepcopy(payload["curriculum"]),
            domain_randomization=deepcopy(payload["domain_randomization"]),
            terrain=deepcopy(payload["terrain"]),
        )


def _apply_override(config: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    """Apply a dotted-key override onto a nested dictionary."""

    segments = dotted_key.split(".")
    if not segments:
        raise ValueError("Override key must not be empty")

    cursor: MutableMapping[str, Any] = config
    for key in segments[:-1]:
        next_level = cursor.get(key)
        if next_level is None or not isinstance(next_level, MutableMapping):
            next_level = {}
            cursor[key] = next_level
        cursor = next_level  # type: ignore[assignment]
    cursor[segments[-1]] = value


def _parse_overrides(overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Parse command-line override strings into a dictionary."""

    parsed: Dict[str, Any] = {}
    if not overrides:
        return parsed
    for override in overrides:
        if "=" not in override:
            raise ValueError(
                f"Invalid override '{override}'. Expected format 'section.key=value'."
            )
        key, raw_value = override.split("=", 1)
        parsed[key] = yaml.safe_load(raw_value)
    return parsed


def load_config_bundle(
    config_path: str | Path,
    *,
    overrides: Optional[Iterable[str]] = None,
    experiment_name: Optional[str] = None,
    max_iterations: Optional[int] = None,
) -> ConfigBundle:
    """Load configuration files and construct a :class:`ConfigBundle`."""

    raw_cfg = load_yaml_config(config_path)

    # Apply overrides before slicing sections so downstream merges see updated values.
    override_values = _parse_overrides(overrides)
    for dotted_key, value in override_values.items():
        _apply_override(raw_cfg, dotted_key, value)

    train_cfg = deepcopy(raw_cfg.get("train", {}))
    train_cfg.setdefault("init_member_classes", {})
    train_cfg.setdefault("runner_class_name", "OnPolicyRunner")
    runner_cfg = train_cfg.setdefault("runner", {})
    if experiment_name is not None:
        runner_cfg["experiment_name"] = experiment_name
    if max_iterations is not None:
        runner_cfg["max_iterations"] = max_iterations

    environment_cfg = deepcopy(raw_cfg.get("environment", {}))
    observations_cfg = deepcopy(raw_cfg.get("observations", {}))
    reward_cfg = deepcopy(raw_cfg.get("reward", {}))
    commands_cfg = deepcopy(raw_cfg.get("commands", {}))
    curriculum_cfg = deepcopy(raw_cfg.get("curriculum", {}))
    domain_rand_cfg = deepcopy(raw_cfg.get("domain_randomization", {}))
    terrain_cfg = deepcopy(raw_cfg.get("terrain", {}))

    return ConfigBundle(
        train=train_cfg,
        environment=environment_cfg,
        observations=observations_cfg,
        reward=reward_cfg,
        commands=commands_cfg,
        curriculum=curriculum_cfg,
        domain_randomization=domain_rand_cfg,
        terrain=terrain_cfg,
    )


def dump_config_bundle(log_dir: str | Path, bundle: ConfigBundle) -> Path:
    """Persist the configuration bundle for reproducibility."""

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    cfg_path = log_path / "cfgs.pkl"
    with cfg_path.open("wb") as handle:
        pickle.dump(bundle.as_dict(), handle)
    return cfg_path


def load_serialized_bundle(cfg_path: str | Path) -> ConfigBundle:
    """Load a previously persisted configuration bundle."""

    path = Path(cfg_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration snapshot not found: {cfg_path}")
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, ConfigBundle):
        # Backwards compatibility in case legacy runs stored the dataclass directly.
        return ConfigBundle.from_dict(payload.as_dict())
    if isinstance(payload, Mapping):
        return ConfigBundle.from_dict(payload)
    raise TypeError(
        "Unsupported configuration snapshot format: " f"{type(payload)!r}"
    )


__all__ = [
    "ConfigBundle",
    "load_config_bundle",
    "dump_config_bundle",
    "load_serialized_bundle",
]
