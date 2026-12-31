"""Configuration loading helpers for the training stack."""

from __future__ import annotations

import math
import pickle
from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import yaml
import torch

from rsl_rl.modules import dream as layout
from rsl_rl.modules.symmetry import CANONICAL_JOINTS, mirror_action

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

    def validate(self, *, snapshot=False):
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
        fraction = self.commands.get('lateral_fraction', 0.)
        speeds = self.commands.get('lateral_speeds', [])
        lo, hi = self.commands['lin_vel_y_range']
        valid_speeds = (bool(speeds) and all(0 < v <= min(-lo, hi) for v in speeds)
                        and all(a < b for a, b in zip(speeds, speeds[1:])))
        if not 0 <= fraction <= 1 or (fraction and not valid_speeds):
            raise ValueError('Invalid lateral_fraction or lateral_speeds for configured vy range')
        spin, stop, brake = (self.commands.get(k, 0.) for k in
                             ('spin_fraction', 'standstill_fraction', 'spin_to_stop_prob'))
        if (any(type(p) not in (int, float) or not 0 <= p <= 1 for p in (spin, stop, brake))
                or spin + stop >= 1 or spin + stop + fraction > 1
                or (spin and min(-self.commands['ang_vel_range'][0], self.commands['ang_vel_range'][1]) < .25)):
            raise ValueError('Invalid spin, standstill or spin-to-stop command settings')
        if not isinstance(algorithm.get('adaboot', False), bool):
            raise ValueError('Expected boolean adaboot')
        augment = algorithm.get('symmetry_aug', False)
        coef = algorithm.get('symmetry_loss_coef', 0.)
        if type(augment) is not bool or type(coef) not in (int, float) or not math.isfinite(coef) or coef < 0:
            raise ValueError('Expected boolean symmetry_aug and finite nonnegative symmetry_loss_coef')
        if augment or coef > 0:
            if tuple(names) != CANONICAL_JOINTS:
                raise ValueError('Go2W symmetry requires FL, FR, RL, RR in hip, thigh, calf, foot order')
            nominal = torch.tensor([env['default_joint_angles'][name] for name in names], dtype=torch.float32)
            if not torch.equal(nominal, mirror_action(nominal)):
                raise ValueError('Go2W symmetry requires mirrored default joint angles')
        amp = self.train.get('amp')
        if amp is not None:
            if not isinstance(amp, dict) or type(amp.get('enabled')) is not bool:
                raise ValueError('Expected train.amp.enabled boolean')
            if amp['enabled'] and not snapshot:
                from ..amp.dataset import PhysicalAMPDataset
                if (amp.get('expert_source') != PhysicalAMPDataset.source
                        or not isinstance(amp.get('dataset_path'), str) or not amp['dataset_path'].strip()
                        or tuple(names) != CANONICAL_JOINTS or env['control_dt'] != .02
                        or env['foot_link'] != ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']
                        or type(amp.get('symmetry_aug')) is not bool):
                    raise ValueError('Expected canonical Go2W AMP reference and 50 Hz control')
                for key in ('reward_coef', 'rough_weight', 'route_weight', 'grad_penalty_coef', 'disc_lr'):
                    v = amp.get(key)
                    if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                        raise ValueError(f'Invalid AMP {key}')
                if max(amp['rough_weight'], amp['route_weight']) > 1 or not amp['disc_lr']:
                    raise ValueError('Invalid AMP route weight or learning rate')
                dims = amp.get('hidden_dims')
                if (not isinstance(dims, list) or len(dims) != 2 or
                        any(type(n) is not int or n <= 0 for n in dims + [amp.get('num_disc_updates'),
                            amp.get('batch_size'), amp.get('buffer_size')]) or
                        not 32 <= amp['batch_size'] <= amp['buffer_size']):
                    raise ValueError('Invalid AMP network or update sizes')
        validate_observations(obs)
        dream = self.train['policy'].get('dream')
        if dream is None:
            raise ValueError('Go2W requires a Dream policy')
        if not isinstance(dream.get('predict_next', False), bool):
            raise ValueError('Expected boolean dream.predict_next')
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
        if stairs and (not snapshot or 'command_mix' in stairs):
            _validate_grid(self.terrain, c['max_init_level'], valid_speeds)


def _validate_grid(terrain, max_init_level, valid_speeds):
    """Check the physical grid and the command distribution for every family."""
    from ..terrain import ROUTE_START, TRAINING_FAMILIES, training_grid_resolution

    stairs = terrain['stairs']
    training_grid_resolution(terrain['horizontal_scale'], terrain['vertical_scale'])
    w, rises = stairs['weights'], stairs['rises']
    if (len(w) != len(TRAINING_FAMILIES) or not all(math.isfinite(x) and x >= 0 for x in w)
            or not math.isclose(sum(w), 1.) or len(rises) != 12
            or not all(0 < h <= .3 for h in rises)
            or any(a >= b for a, b in zip(rises, rises[1:]))
            or max_init_level >= len(rises)
            or type(stairs['seed']) is not int or stairs['seed'] < 0):
        raise ValueError('Invalid rough terrain curriculum')
    review, explore = stairs['review_fraction'], stairs['explore_fraction']
    if not (0 <= review < 1 and 0 <= explore < 1 - review):
        raise ValueError('Review and exploration must leave room for the current level')
    open_loop = stairs.get('open_loop_fraction', 0.)
    if type(open_loop) not in (int, float) or not math.isfinite(open_loop) or not 0 <= open_loop <= 1:
        raise ValueError('open_loop_fraction must be in [0, 1]')
    mix = stairs['command_mix']
    if set(mix) != set(TRAINING_FAMILIES):
        raise ValueError('Expected one command mix per terrain family')
    for i, family in enumerate(TRAINING_FAMILIES):
        row = mix[family]
        if (len(row) != 4 or not all(0 <= p <= 1 for p in row) or not math.isclose(sum(row), 1.)
                or (i >= ROUTE_START and (row[1] or row[2])) or (row[2] and not valid_speeds)):
            raise ValueError(f'Invalid command mix for {family}')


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

    runner_cfg = bundle.train["runner"]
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
    # Earlier policy snapshots do not need a training grid to run evaluation.
    bundle.validate(snapshot=True)
    return bundle


__all__ = [
    "ConfigBundle",
    "load_config_bundle",
    "dump_config_bundle",
    "load_serialized_bundle",
]
