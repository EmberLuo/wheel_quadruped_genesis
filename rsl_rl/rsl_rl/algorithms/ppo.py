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

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage
from rsl_rl.modules.dream import DreamActor, FRAME, VELOCITY
from rsl_rl.modules.symmetry import (mirror_action, mirror_dream_privileged, mirror_frame,
                                     mirror_obs, mirror_std_inplace, mirror_velocity)


class PPO:
    actor_critic: ActorCritic

    def __init__(self,
                 actor_critic,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 adaboot=False,
                 symmetry_aug=False,
                 symmetry_loss_coef=0.,
                 amp=None,
                 ):

        self.device = device
        if adaboot and not isinstance(actor_critic.actor, DreamActor):
            raise ValueError('AdaBoot requires DreamActor')
        self.adaboot = adaboot
        self.p_boot = 0.
        self.predict_next = isinstance(actor_critic.actor, DreamActor) and actor_critic.actor.predict_next
        self.symmetry_aug = bool(symmetry_aug)
        self.symmetry_loss_coef = float(symmetry_loss_coef)
        self.symmetry_loss = None
        self.amp = amp
        self.amp_stats = {}
        self.use_symmetry = self.symmetry_aug or self.symmetry_loss_coef > 0
        if self.use_symmetry and (actor_critic.is_recurrent or not isinstance(actor_critic.actor, DreamActor)):
            raise ValueError('Go2W symmetry requires a feed-forward DreamActor')

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        # Auxiliary training inputs follow exactly the same minibatch permutation
        # as the policy. Neither is part of the exported observations.
        shape = (num_transitions_per_env, num_envs)
        if self.adaboot:
            self.use_truth = torch.empty((*shape, 1), dtype=torch.bool, device=self.device)
            self.last_returns = torch.full((num_envs,), torch.nan, device=self.device)
        if self.predict_next:
            self.next_frames = torch.empty((*shape, FRAME), device=self.device)
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        if self.adaboot:
            use_truth = torch.rand((len(obs), 1), device=obs.device) >= self.p_boot
            self.use_truth[self.storage.step].copy_(use_truth)
            source = (critic_obs[:, VELOCITY], use_truth)
            actions = self.actor_critic.act(obs, velocity_source=source)
        else:
            actions = self.actor_critic.act(obs)
        self.transition.actions = actions.detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, next_obs=None):
        if self.adaboot and 'episode_returns' in infos:
            returns = infos['episode_returns'].to(self.device)
            if 'episode_lengths' in infos:
                lengths = infos['episode_lengths'].to(self.device).float().clamp_min(1.)
                returns = returns / lengths
            self.last_returns[dones.flatten().bool()] = returns
        if self.predict_next:
            if next_obs is None:
                raise ValueError('Next-frame prediction requires the observation returned by env.step')
            self.next_frames[self.storage.step].copy_(next_obs[:, -FRAME:])
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Only truncations continue in value space. GAE still stops at every reset.
        if 'time_outs' in infos:
            mask = infos['time_outs'].to(self.device).bool()
            terminal = infos.get('terminal_observations')
            if terminal is not None:
                with torch.no_grad():
                    values = self.actor_critic.evaluate(terminal.to(self.device)).flatten()
                self.transition.rewards[mask] += self.gamma * values
            elif mask.any():
                raise ValueError('Missing pre-reset critic observations for timeout')

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update_bootstrap(self):
        # DreamWaQ Eq. 8. Count each randomized environment once, even if
        # it terminated repeatedly during the rollout.
        returns = self.last_returns[self.last_returns.isfinite()]
        if returns.numel() < 2 or returns.mean() <= 0:
            self.p_boot = 0.
            return
        cv = returns.std(unbiased=False) / returns.mean()
        self.p_boot = (1 - cv.tanh()).item()

    def _mini_batches(self):
        args = self.num_mini_batches, self.num_learning_epochs
        if self.actor_critic.is_recurrent:
            for batch in self.storage.reccurent_mini_batch_generator(*args):
                yield (*batch, None)
        else:
            yield from self.storage.mini_batch_generator(*args, with_indices=True)

    @torch.no_grad()
    def _adapt_learning_rate(self, old_mu, old_sigma):
        mu, sigma = self.actor_critic.action_mean, self.actor_critic.action_std
        kl = (torch.log(sigma / old_sigma + 1.e-5)
              + (old_sigma.square() + (old_mu - mu).square()) / (2. * sigma.square()) - .5)
        kl_mean = kl.sum(-1).mean()
        if kl_mean > self.desired_kl * 2.:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif 0. < kl_mean < self.desired_kl / 2.:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for group in self.optimizer.param_groups:
            group['lr'] = self.learning_rate

    def _value_loss(self, values, old_values, returns):
        if not self.use_clipped_value_loss:
            return (returns - values).square().mean()
        clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
        return torch.max((values - returns).square(), (clipped - returns).square()).mean()

    def _mirrored_surrogate(self, reflected, truth, actions, old_log_prob, advantage):
        # The reflected sample comes from the pushforward of the behavior policy.
        # The signed permutation preserves its log density at the sampled action.
        net = self.actor_critic
        net.update_distribution(reflected, truth)
        log_prob = net.get_actions_log_prob(mirror_action(actions))
        ratio = (log_prob - old_log_prob.squeeze(-1)).clamp(-20., 20.).exp()
        clipped = ratio.clamp(1. - self.clip_param, 1. + self.clip_param)
        surrogate = torch.max(-advantage * ratio, -advantage * clipped)
        # Bound the negative-advantage penalty for strongly biased warm starts.
        return torch.where(advantage < 0, torch.minimum(surrogate, -3. * advantage), surrogate).mean()

    def update(self):
        if self.adaboot:
            self.update_bootstrap()
        net = self.actor_critic
        dream_terms = []
        value_total = policy_total = sym_total = 0.
        for batch in self._mini_batches():
            (obs, critic_obs, actions, old_values, advantages, returns,
             old_log_prob, old_mu, old_sigma, hidden, masks, batch_idx) = batch
            # Replay the velocity choice made during collection, even after p_boot changes.
            if self.adaboot:
                use_truth = self.use_truth.flatten(0, 1)[batch_idx]
                net.update_distribution(obs, (critic_obs[:, VELOCITY], use_truth))
            else:
                net.act(obs, masks=masks, hidden_states=hidden[0])
            log_prob = net.get_actions_log_prob(actions)
            values = net.evaluate(critic_obs, masks=masks, hidden_states=hidden[1])
            if self.desired_kl is not None and self.schedule == 'adaptive':
                self._adapt_learning_rate(old_mu, old_sigma)

            ratio = (log_prob - old_log_prob.squeeze(-1)).exp()
            clipped = ratio.clamp(1. - self.clip_param, 1. + self.clip_param)
            advantage = advantages.squeeze(-1)
            policy_loss = torch.max(-advantage * ratio, -advantage * clipped).mean()
            value_loss = self._value_loss(values, old_values, returns)
            entropy = net.entropy.mean()
            # Only real transitions train the critic and set the adaptive KL rate.
            if self.use_symmetry:
                reflected = mirror_obs(obs)
            if self.symmetry_aug:
                truth = (mirror_velocity(critic_obs[:, VELOCITY]), use_truth) if self.adaboot else None
                mirrored = self._mirrored_surrogate(reflected, truth, actions, old_log_prob, advantage)
                policy_loss = .5 * (policy_loss + mirrored)
                entropy = .5 * (entropy + net.entropy.mean())
            loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            if self.symmetry_loss_coef > 0:
                # Compare the two deployment predictions, without privileged velocity.
                symmetry = nn.functional.mse_loss(net.actor(obs), mirror_action(net.actor(reflected)))
                loss = loss + self.symmetry_loss_coef * symmetry
                sym_total += symmetry.detach()

            if net.auxiliary is not None:
                targets = ()
                if self.predict_next:
                    targets = (self.next_frames.flatten(0, 1)[batch_idx], self.storage.dones.flatten()[batch_idx])
                auxiliary, terms = net.auxiliary(net.actor, obs, critic_obs, *targets)
                if self.symmetry_aug:
                    reflected_targets = (mirror_frame(targets[0]), targets[1]) if self.predict_next else ()
                    other, other_terms = net.auxiliary(net.actor, reflected, mirror_dream_privileged(critic_obs),
                                                       *reflected_targets)
                    auxiliary = .5 * (auxiliary + other)
                    terms = .5 * (terms + other_terms)
                loss = loss + auxiliary
                dream_terms.append(terms)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            with torch.no_grad():
                net.std.clamp_(0.05, 1.5)
                if self.use_symmetry:
                    mirror_std_inplace(net.std)
            value_total += value_loss.item()
            policy_total += policy_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.symmetry_loss = sym_total.item() / num_updates if self.symmetry_loss_coef > 0 else None
        self.dream_stats = torch.stack(dream_terms).mean(0) if dream_terms else None
        self.storage.clear()
        if self.amp is not None:
            self.amp_stats = self.amp.update()
        return value_total / num_updates, policy_total / num_updates
