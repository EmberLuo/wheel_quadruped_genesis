"""wheel_quadruped_genesis - A wheel-quadruped locomotion simulator and reinforcement learning framework"""

from locomotion.wheel_legged_env import WheelLeggedEnv
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.algorithms import PPO

__version__ = '1.0.0'
__author__ = 'EmberLuo'

__all__ = ['WheelLeggedEnv', 'OnPolicyRunner', 'PPO']