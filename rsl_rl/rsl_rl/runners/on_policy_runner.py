# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import time
import math
import os

from torch.utils.tensorboard import SummaryWriter
import torch

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

class OnPolicyRunner:

    def __init__(self,
                 env,
                 train_cfg,
                 log_dir=None,
                 device='cpu'):

        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs
        else:
            num_critic_obs = self.env.num_obs
        if self.cfg['policy_class_name'] != 'ActorCritic':
            raise ValueError('Go2W history, timeout bootstrap and export require ActorCritic')
        actor_critic = ActorCritic(self.env.num_obs, num_critic_obs, self.env.num_actions,
                                   **self.policy_cfg).to(self.device)
        alg_class = {"PPO": PPO}[self.cfg["algorithm_class_name"]]
        self.alg: PPO = alg_class(actor_critic, device=self.device, **self.alg_cfg)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # init storage and model
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [self.env.num_obs], [self.env.num_privileged_obs], [self.env.num_actions])

        # Log
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.restored = False

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len and not self.restored:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.alg.actor_critic.train() # switch to train mode (for dropout for example)

        ep_infos = []
        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            if hasattr(self.env, "reset_iteration"):
                self.env.reset_iteration()
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, privileged_obs, rewards, dones, infos = self.env.step(actions)
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs, critic_obs, rewards, dones = obs.to(self.device), critic_obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(rewards, dones, infos)

                    if 'episode' in infos:
                        ep_infos.append(infos['episode'])
                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)

            mean_value_loss, mean_surrogate_loss = self.alg.update()
            if not (math.isfinite(mean_value_loss) and math.isfinite(mean_surrogate_loss)):
                raise FloatingPointError("Non-finite PPO loss")
            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            self.current_learning_iteration = it + 1
            if self.log_dir and it + 1 < tot_iter and (it + 1) % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)))
            ep_infos.clear()

        self.current_learning_iteration = tot_iter
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f'model_{self.current_learning_iteration}.pt'))
            self.writer.flush()

    def log(self, locs):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        step = locs['it'] + 1
        env = self.env
        vx, yaw = (env.error_sum / env.sample_count).tolist()
        stats = {
            'Loss/value_function': locs['mean_value_loss'],
            'Loss/surrogate': locs['mean_surrogate_loss'],
            'Loss/learning_rate': self.alg.learning_rate,
            'Policy/mean_noise_std': self.alg.actor_critic.std.mean().item(),
            'Perf/total_fps': int(env.sample_count / iteration_time),
            'Perf/collection_time': locs['collection_time'],
            'Perf/learning_time': locs['learn_time'],
            'Curriculum/mean_lin_vel_range': env.command_ranges[:, 0, 1].mean(),
            'Curriculum/mean_ang_vel_range': env.command_ranges[:, 2, 1].mean(),
            'Curriculum/terrain_fraction': env.terrain_buf.float().mean(),
            'Tracking/vx_mae': vx,
            'Tracking/yaw_mae': yaw,
            'Episode/count': env.finished,
        }
        if self.alg.dream_stats is not None:
            for name, value in zip(('velocity', 'reconstruction', 'kl'), self.alg.dream_stats):
                stats['Dream/' + name] = value
            if env.grid:
                for i, name in enumerate(('rough', 'flat', 'mountain', 'pit')):
                    mask = env.tile_type == i
                    stats['Curriculum/' + name + '_level'] = (env.stair_level * mask).sum() / mask.sum().clamp_min(1)
                stats['Curriculum/stair_level'] = (env.stair_level * env.on_stairs).sum() / env.on_stairs.sum().clamp_min(1)
        failure = 'n/a'
        if env.finished:
            episodes = locs['ep_infos']
            for key in episodes[0].keys() - {'count'}:
                total = sum(info[key] * info['count'] for info in episodes)
                stats['Episode/' + key] = total / env.finished
            if getattr(env, 'grid', None):
                for name in ('mountain', 'pit'):
                    share = stats['Episode/' + name + '_fraction']
                    if share > 0:
                        stats['Curriculum/' + name + '_pass_rate'] = stats['Episode/' + name + '_completed'] / share
            failure = f'{env.failures.item() / env.finished:.4f}'
            stats['Train/mean_reward'] = stats['Episode/return']
            stats['Train/mean_episode_length'] = stats['Episode/length']
        for name, value in stats.items():
            self.writer.add_scalar(name, value, step)
        print(f"iteration {step}/{locs['tot_iter']} fps={stats['Perf/total_fps']} "
              f"vx_mae={vx:.4f} yaw_mae={yaw:.4f} episodes={env.finished} fail_rate={failure}", flush=True)

    def save(self, path, infos=None):
        tmp = path + ".tmp"
        torch.save({
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
            'environment': self.env.training_state(),
            'rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state(self.device) if torch.device(self.device).type == 'cuda' else None,
            }, tmp)
        os.replace(tmp, path)

    def load(self, path, load_optimizer=True, *, warm_start=False):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]['lr']
        std = self.alg.actor_critic.std.detach()
        if not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError('Invalid policy standard deviation')
        self.current_learning_iteration = loaded_dict['iter']
        if not warm_start and 'environment' in loaded_dict:
            self.env.restore_training_state(loaded_dict['environment'])
            torch.set_rng_state(loaded_dict['rng'].cpu())
            if loaded_dict['cuda_rng'] is not None:
                torch.cuda.set_rng_state(loaded_dict['cuda_rng'].cpu(), self.device)
            self.restored = True
        else:
            print('Warm start with fresh episodes, curriculum and RNG')
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
