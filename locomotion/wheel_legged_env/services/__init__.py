"""Services that augment training such as rewards and curriculum logic."""

from .rewards import RewardFunctions
from .progression import CurriculumLearning, DomainRandomization

__all__ = ["RewardFunctions", "CurriculumLearning", "DomainRandomization"]
