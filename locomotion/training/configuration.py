"""Configuration loading helpers for the training stack."""

from __future__ import annotations

import math
import pickle
from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import yaml

from rsl_rl.modules import dream as layout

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

        return {field.name: getattr(self, field.name) for field in fields(self)}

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

        if not isinstance(payload, Mapping):
            raise TypeError('Configuration must be a mapping')
        names = [field.name for field in fields(cls)]
        missing = set(names) - payload.keys()
        if missing:
            raise KeyError(f'Missing configuration sections: {sorted(missing)}')
        for name in names:
            if not isinstance(payload[name], Mapping):
                raise TypeError(f'{name} must be a mapping')
        return cls(**{name: deepcopy(payload[name]) for name in names})

    def validate(self):
        """Check training and saved configurations before allocating a scene."""
        env, obs = self.environment, self.observations
        runner, algorithm = self.train['runner'], self.train['algorithm']
        for section, keys in (
            (runner, ('max_iterations', 'num_steps_per_env', 'save_interval')),
            (algorithm, ('num_learning_epochs', 'num_mini_batches')),
            (env, ('substeps',)),
        ):
            for key in keys:
                if type(section[key]) is not int or section[key] < 1:
                    raise ValueError(f'{key} must be a positive integer')
        for key in ('control_dt', 'episode_length_s', 'resampling_time_s', 'clip_actions'):
            if type(env[key]) not in (int, float) or not math.isfinite(env[key]) or env[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        for section, key in ((env, 'action_filter_alpha'), (self.terrain, 'fraction'),
                             (algorithm, 'gamma'), (algorithm, 'lam')):
            if not 0 <= section[key] <= 1:
                raise ValueError(f'{key} must be in [0, 1]')
        for key in ('action_filter_alpha', 'joint_kp', 'joint_kv', 'wheel_kv', 'hip_action_scale',
                    'joint_action_scale', 'wheel_action_scale'):
            if not math.isfinite(env[key]) or env[key] <= 0:
                raise ValueError(f'{key} must be positive')
        names = env['joint_names']
        if env['num_actions'] != 16 or len(set(names)) != 16 or len(names) != 16:
            raise ValueError('Go2W requires 16 actions and 16 distinct joints')
        if self.commands['num_commands'] != 3:
            raise ValueError('Go2W expects three commands [vx, vy, yaw_rate]')
        for key in ('lin_vel_x_range', 'lin_vel_y_range', 'ang_vel_range'):
            bounds = self.commands[key]
            if len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] > bounds[1]:
                raise ValueError(f'Invalid commands.{key}')
        validate_observations(obs)
        dream = self.train['policy'].get('dream')
        if dream is None:
            raise ValueError('Go2W requires a Dream policy')
        if dream['latent_dim'] < 1 or dream['kl_weight'] < 0:
            raise ValueError('Invalid Dream latent size or KL weight')
        c = self.curriculum
        if (type(c['max_init_level']) is not int or c['max_init_level'] < 0
                or not 0 < c['tracking_threshold'] <= 1 or not 0 < c['speed_step'] <= c['max_speed']
                or not max(map(abs, self.commands['lin_vel_x_range'])) <= c['max_speed']):
            raise ValueError('Invalid Dream curriculum')
        if env.get('random_substep_delay') and env['simulate_action_latency']:
            raise ValueError('Choose either random substep delay or whole-step delay')
        stairs = self.terrain.get('stairs')
        if stairs:
            w, rises = stairs['weights'], stairs['rises']
            if (len(w) != 4 or not all(math.isfinite(x) and x >= 0 for x in w) or not sum(w)
                    or not rises or not all(0 < h <= .3 for h in rises)
                    or any(a >= b for a,b in zip(rises, rises[1:]))
                    or type(stairs['count']) is not int or stairs['count'] < 1
                    or not .1 <= stairs['tread'] <= 1 or self.terrain['vertical_scale'] <= 0):
                raise ValueError('Invalid rough terrain curriculum')


def validate_observations(obs):
    history = obs['history_length']
    if type(history) is not int or history < 0:
        raise ValueError('history_length must be a non-negative integer')
    if (obs['num_slice_obs'] != layout.FRAME or history != layout.HISTORY
            or obs['num_obs'] != layout.OBS_DIM or obs.get('privileged_dim') != layout.CRITIC_DIM):
        raise ValueError(f'Dream requires {layout.HISTORY} prior frames, {layout.OBS_DIM} actor inputs '
                         f'and {layout.CRITIC_DIM} critic inputs')
    if len(obs.get('command_scale', ())) != 3:
        raise ValueError('Dream requires three motion command scales')


def _apply_override(config: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    """Apply a dotted-key override onto a nested dictionary."""

    segments = dotted_key.split(".")
    cursor = config
    for key in segments[:-1]:
        if not isinstance(cursor.get(key), MutableMapping):
            raise KeyError(f"Unknown option {dotted_key}")
        cursor = cursor[key]
    if segments[-1] not in cursor or isinstance(cursor[segments[-1]], MutableMapping):
        raise KeyError(f"Expected an existing leaf option, got {dotted_key}")
    old = cursor[segments[-1]]
    if old is not None and type(value) is not type(old):
        if type(old) is float and type(value) is int:
            value = float(value)
        else:
            raise TypeError(f'{dotted_key} expects {type(old).__name__}, got {type(value).__name__}')
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{dotted_key} must be finite')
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

    bundle = ConfigBundle.from_dict(load_yaml_config(config_path))
    raw_cfg = bundle.as_dict()
    for dotted_key, value in _parse_overrides(overrides).items():
        _apply_override(raw_cfg, dotted_key, value)

    train_cfg = bundle.train
    train_cfg.setdefault("init_member_classes", {})
    train_cfg.setdefault("runner_class_name", "OnPolicyRunner")
    runner_cfg = train_cfg.setdefault("runner", {})
    if experiment_name is not None:
        runner_cfg["experiment_name"] = experiment_name
    if max_iterations is not None:
        runner_cfg["max_iterations"] = max_iterations

    bundle.validate()
    return bundle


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
    bundle = ConfigBundle.from_dict(payload)
    bundle.validate()
    return bundle


__all__ = [
    "ConfigBundle",
    "load_config_bundle",
    "dump_config_bundle",
    "load_serialized_bundle",
]
