"""Training pipeline utilities. Keep MuJoCo-only inference free of Genesis initialization."""
from .cli import parse_args
from .configuration import ConfigBundle, load_config_bundle, dump_config_bundle, load_serialized_bundle
from .logging_utils import setup_logging


def __getattr__(name):
    if name == "EnvFactory":
        from .env_factory import EnvFactory
        return EnvFactory
    if name == "run_training":
        from .workflow import run_training
        return run_training
    raise AttributeError(name)


__all__ = [
    "parse_args", "ConfigBundle", "load_config_bundle", "dump_config_bundle",
    "load_serialized_bundle", "EnvFactory", "setup_logging", "run_training",
]
