"""Public Go2W API. Import simulation and training only on demand."""
from importlib import import_module
from importlib.metadata import version

__version__ = version('wheel_quadruped_genesis')
__author__ = 'EmberLuo'
_exports = {
    'WheelLeggedEnv': 'locomotion.wheel_legged_env',
    'OnPolicyRunner': 'rsl_rl.runners',
    'PPO': 'rsl_rl.algorithms',
}
__all__ = list(_exports)


def __getattr__(name):
    if name not in _exports:
        raise AttributeError(name)
    return getattr(import_module(_exports[name]), name)
