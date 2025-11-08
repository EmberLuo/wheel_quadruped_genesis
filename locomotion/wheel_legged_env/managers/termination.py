"""Episode termination condition handling."""

from __future__ import annotations

from typing import Dict

import torch

from ..registries import termination_registry


class TerminationManager:
    """Evaluate termination conditions and expose diagnostics."""

    def __init__(self, env: "WheelLeggedEnv") -> None:
        self.env = env
        self.grace_period = 0.3
        self.grace_period_steps = int(self.grace_period / env.dt)
        self.timeout_mask = self._zeros()
        self.failure_mask = self._zeros()
        self.condition_masks: Dict[str, torch.Tensor] = {}

    def _zeros(self) -> torch.Tensor:
        return torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)

    def reset_iteration(self) -> None:
        self.timeout_mask = self._zeros()
        self.failure_mask = self._zeros()
        self.condition_masks = {}

    def _beyond_grace_period(self) -> torch.Tensor:
        return self.env.episode_length_buf > self.grace_period_steps

    @termination_registry.register("timeout", cause="timeout")
    def cond_timeout(self):
        return self.env.episode_length_buf > self.env.max_episode_length

    @termination_registry.register("pitch_limit", cause="failure", apply_grace=True)
    def cond_pitch_limit(self):
        threshold = self.env.env_cfg.get("termination_if_pitch_greater_than", 180)
        return torch.abs(self.env.base_euler[:, 1]) > threshold

    @termination_registry.register("roll_limit", cause="failure", apply_grace=True)
    def cond_roll_limit(self):
        threshold = self.env.env_cfg.get("termination_if_roll_greater_than", 180)
        return torch.abs(self.env.base_euler[:, 0]) > threshold

    @termination_registry.register("base_contact", cause="failure", apply_grace=True)
    def cond_base_contact(self):
        if not self.env.env_cfg.get("termination_if_base_contact_plane_than", False):
            return self._zeros()

        mask = self._zeros()
        base_links = getattr(self.env, "base_contact_links", None)
        if base_links is not None:
            for idx in base_links:
                mask |= torch.abs(self.env.connect_force[:, idx, :]).sum(dim=1) > 0
        else:
            foot_and_wheel_links = getattr(self.env, "foot_and_wheel_links", [])
            body_links = [i for i in self.env.reset_links if i not in foot_and_wheel_links]
            for idx in body_links:
                mask |= torch.abs(self.env.connect_force[:, idx, :]).sum(dim=1) > 0
        return mask

    def check_termination(self):
        timeout = self._zeros()
        failure = self._zeros()
        details: Dict[str, torch.Tensor] = {}
        grace_mask = self._beyond_grace_period()

        for name, entry in termination_registry.items():
            fn = getattr(self, entry.attr)
            mask = fn()
            if mask is None:
                continue
            mask = mask.to(device=self.env.device, dtype=torch.bool)
            if entry.meta.get("apply_grace", False):
                mask &= grace_mask
            if entry.meta.get("cause", "failure") == "timeout":
                timeout |= mask
            else:
                failure |= mask
            details[name] = mask

        combined = timeout | failure
        self.env.reset_buf[:] = combined.to(dtype=self.env.reset_buf.dtype)
        self.timeout_mask = timeout
        self.failure_mask = failure
        self.condition_masks = details

        if hasattr(self.env, "extras"):
            term_stats = self.env.extras.setdefault("termination", {})
            term_stats["timeout"] = timeout.float().mean()
            for name, mask in details.items():
                term_stats[name] = mask.float().mean()

        return combined


__all__ = ["TerminationManager"]
