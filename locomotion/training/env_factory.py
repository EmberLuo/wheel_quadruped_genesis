"""Factory helpers for constructing the training environment."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..wheel_legged_env import WheelLeggedEnv

from .configuration import ConfigBundle


class EnvFactory:
    """Create fully-configured :class:`WheelLeggedEnv` instances."""

    def __init__(self, bundle: ConfigBundle):
        self._bundle = bundle

    def create_env(
        self,
        *,
        num_envs: int,
        device: str = "cuda:0",
        train_mode: bool = True,
        show_viewer: bool = True,
        num_view: int = 10,
        robot_morphs: str = "urdf",
        extra_env_kwargs: Optional[Dict[str, Any]] = None,
    ) -> WheelLeggedEnv:
        """Instantiate a new :class:`WheelLeggedEnv` using the bundle settings."""

        env_kwargs: Dict[str, Any] = self._bundle.env_kwargs()
        env_kwargs.update(
            num_envs=num_envs,
            device=device,
            train_mode=train_mode,
            show_viewer=show_viewer,
            num_view=num_view,
            robot_morphs=robot_morphs,
        )
        if extra_env_kwargs:
            env_kwargs.update(extra_env_kwargs)
        return WheelLeggedEnv(**env_kwargs)


__all__ = ["EnvFactory"]
