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
    def __init__(self, env, train_cfg, log_dir=None, device='cpu'):
        cfg = train_cfg['runner']
        if cfg['policy_class_name'] != 'ActorCritic' or cfg['algorithm_class_name'] != 'PPO':
            raise ValueError('Go2W training requires ActorCritic and PPO')
        self.device = device
        self.env = env
        critic_dim = env.num_privileged_obs if env.num_privileged_obs is not None else env.num_obs
        net = ActorCritic(env.num_obs, critic_dim, env.num_actions, **train_cfg['policy'])
        amp = None
        self.amp_cfg = train_cfg.get('amp', {})
        if self.amp_cfg.get('enabled'):
            from locomotion.amp.dataset import PhysicalAMPDataset
            from rsl_rl.modules.amp_discriminator import AMPModule
            reference = PhysicalAMPDataset(self.amp_cfg['dataset_path'], env.dt, device)
            if env.grid and env.terrain_buf.all():
                raise ValueError('No flat environments for AMP replay. Increase --num_envs or flat weight.')
            amp = AMPModule(self.amp_cfg, reference, device, train_cfg['seed'])
            env.collect_amp_obs = True
            print('AMP reference:', reference.path, len(reference.transitions), 'pairs',
                  sorted(set(reference.regimes.tolist())), flush=True)
        self.alg = PPO(net, device=device, amp=amp, **train_cfg['algorithm'])
        self.num_steps_per_env = cfg['num_steps_per_env']
        self.save_interval = cfg['save_interval']
        self.alg.init_storage(env.num_envs, self.num_steps_per_env, [env.num_obs],
                              [env.num_privileged_obs], [env.num_actions])
        self.log_dir = log_dir
        self.writer = None
        self.current_learning_iteration = 0
        self.restored = False

    def _observations(self, obs, privileged):
        obs = obs.to(self.device)
        return obs, obs if privileged is None else privileged.to(self.device)

    def _amp_step(self, obs, infos):
        amp, cfg = self.alg.amp, self.amp_cfg
        # All masks and the successor refer to the same transition, before auto-reset.
        pair = torch.cat((obs, infos['amp_next_obs'].to(self.device)), 1)
        route = infos['amp_route_mask'].to(self.device)
        terrain = infos['amp_terrain_mask'].to(self.device)
        flat = ~terrain & ~route
        valid = ~infos['amp_failure'].to(self.device)
        weight = torch.where(route, cfg['route_weight'], torch.where(terrain, cfg['rough_weight'], 1.))
        style = amp.style_reward(pair) * weight * valid
        replay = infos['amp_valid'].to(self.device) & flat & valid
        amp.add_transitions(pair[replay])
        stats = torch.stack((style.sum(), (style * flat).sum(), flat.sum(), replay.sum()))
        return style * cfg['reward_coef'] * self.env.dt, stats

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        env = self.env
        if init_at_random_ep_len and not self.restored:
            env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
        obs, critic_obs = self._observations(env.get_observations(), env.get_privileged_observations())
        self.alg.train_mode()
        amp = self.alg.amp
        if amp is not None:
            amp_obs = env.get_amp_observations().to(self.device)
        final_step = self.current_learning_iteration + num_learning_iterations
        for step in range(self.current_learning_iteration + 1, final_step + 1):
            start = time.perf_counter()
            episodes = []
            styles = []
            if hasattr(env, 'reset_iteration'):
                env.reset_iteration()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, privileged, rewards, dones, infos = env.step(actions)
                    obs, critic_obs = self._observations(obs, privileged)
                    rewards = rewards.to(self.device)
                    if amp is not None:
                        bonus, metrics = self._amp_step(amp_obs, infos)
                        rewards = rewards + bonus
                        styles.append(metrics)
                        amp_obs = env.get_amp_observations().to(self.device)
                    self.alg.process_env_step(rewards, dones.to(self.device), infos, next_obs=obs)
                    if 'episode' in infos:
                        episodes.append(infos['episode'])
                collected = time.perf_counter()
                self.alg.compute_returns(critic_obs)

            value_loss, policy_loss = self.alg.update()
            if styles:
                total, flat_total, flat_count, replay = torch.stack(styles).sum(0).tolist()
                count = self.num_steps_per_env * env.num_envs
                self.alg.amp_stats.update(style_reward=total / count, buffer_size=amp.size,
                                          flat_style_reward=flat_total / max(1, flat_count),
                                          nonflat_style_reward=(total - flat_total) / max(1, count - flat_count),
                                          replay_frac=replay / count)
            if not (math.isfinite(value_loss) and math.isfinite(policy_loss)):
                raise FloatingPointError('Non-finite PPO loss')
            self.current_learning_iteration = step
            if self.log_dir is not None:
                self.log(final_step, episodes, value_loss, policy_loss, collected - start, time.perf_counter() - collected)
                if step == final_step or step % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f'model_{step}.pt'))
        if self.writer is not None:
            self.writer.flush()

    def log(self, final_step, episodes, value_loss, policy_loss, collection_time, learn_time):
        iteration_time = collection_time + learn_time
        step = self.current_learning_iteration
        env = self.env
        vx, vy, yaw = (env.error_sum / env.sample_count).tolist()
        stats = {
            'Loss/value_function': value_loss,
            'Loss/surrogate': policy_loss,
            'Loss/learning_rate': self.alg.learning_rate,
            'Policy/mean_noise_std': self.alg.actor_critic.std.mean().item(),
            'Perf/total_fps': int(env.sample_count / iteration_time),
            'Perf/collection_time': collection_time,
            'Perf/learning_time': learn_time,
            'Curriculum/mean_lin_vel_range': env.command_ranges[:, 0, 1].mean(),
            'Curriculum/mean_ang_vel_range': env.command_ranges[:, 2, 1].mean(),
            'Curriculum/terrain_fraction': env.terrain_buf.float().mean(),
            'Tracking/vx_mae': vx,
            'Tracking/vy_mae': vy,
            'Tracking/yaw_mae': yaw,
            'Episode/count': env.finished,
        }
        stats.update(env.lateral_metrics())
        stats.update({'AMP/' + k: v for k, v in self.alg.amp_stats.items()})
        if getattr(self.alg, 'symmetry_loss', None) is not None:
            stats['Loss/symmetry'] = self.alg.symmetry_loss
        if self.alg.adaboot:
            stats['Dream/p_boot'] = self.alg.p_boot
        if self.alg.dream_stats is not None:
            for name, value in zip(('velocity', 'reconstruction', 'kl'), self.alg.dream_stats):
                stats['Dream/' + name] = value
        if getattr(env, 'grid', None):
            stats.update(env.terrain_metrics())
        failure = 'n/a'
        if env.finished:
            for key in episodes[0].keys() - {'count'}:
                total = sum(info[key] * info['count'] for info in episodes)
                stats['Episode/' + key] = total / env.finished
            failure = f'{env.failures.item() / env.finished:.4f}'
            stats['Train/mean_reward'] = stats['Episode/return']
            stats['Train/mean_episode_length'] = stats['Episode/length']
        for name, value in stats.items():
            self.writer.add_scalar(name, value, step)
        print(f"iteration {step}/{final_step} fps={stats['Perf/total_fps']} "
              f"vx_mae={vx:.4f} vy_mae={vy:.4f} yaw_mae={yaw:.4f} episodes={env.finished} fail_rate={failure}", flush=True)

    def save(self, path, infos=None):
        tmp = path + ".tmp"
        torch.save({
            'model_state_dict': self.alg.actor_critic.state_dict(),
            **({'amp_state_dict': self.alg.amp.state_dict()} if self.alg.amp is not None else {}),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
            'p_boot': self.alg.p_boot,
            'adaboot_metric': 'step_mean',
            'last_returns': self.alg.last_returns if self.alg.adaboot else None,
            'environment': self.env.training_state(),
            'rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state(self.device) if torch.device(self.device).type == 'cuda' else None,
            }, tmp)
        os.replace(tmp, path)

    def load(self, path, load_optimizer=True, *, warm_start=False):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
        if self.alg.amp is not None:
            state = loaded_dict.get('amp_state_dict', {})
            if self.alg.amp.compatible(state):
                self.alg.amp.load_state_dict(state)
            elif warm_start:
                print('Warm start with a fresh AMP discriminator')
            else:
                raise ValueError('AMP resume requires matching 60-D discriminator state. Use --warm-start.')
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]['lr']
        std = self.alg.actor_critic.std.detach()
        if not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError('Invalid policy standard deviation')
        self.current_learning_iteration = loaded_dict['iter']
        if not warm_start and 'environment' in loaded_dict:
            self.alg.p_boot = loaded_dict.get('p_boot', 0.)
            if (self.alg.adaboot and loaded_dict.get('adaboot_metric') == 'step_mean'
                    and loaded_dict.get('last_returns') is not None):
                self.alg.last_returns.copy_(loaded_dict['last_returns'])
            elif self.alg.adaboot:
                self.alg.last_returns.fill_(torch.nan)
            self.env.restore_training_state(loaded_dict['environment'])
            torch.set_rng_state(loaded_dict['rng'].cpu())
            if loaded_dict['cuda_rng'] is not None:
                torch.cuda.set_rng_state(loaded_dict['cuda_rng'].cpu(), self.device)
            self.restored = True
        else:
            print('Warm start with fresh episodes, curriculum and RNG')
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        self.alg.test_mode()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
