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
from torch import nn
from torch.distributions import Normal


def _mlp(inputs, hidden, outputs, activation):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), activation))
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(self, num_actor_obs, num_critic_obs, num_actions,
                 actor_hidden_dims=(256, 256, 256), critic_hidden_dims=(256, 256, 256),
                 activation='elu', init_noise_std=1.0, dream=None, **kwargs):
        super().__init__()
        if kwargs:
            print(f"ActorCritic ignoring unexpected arguments: {list(kwargs)}")
        activation = get_activation(activation)
        policy_inputs = num_actor_obs
        if dream is not None:
            from .dream import DreamActor, DreamLoss, FRAME, OBS_DIM
            if num_actor_obs != OBS_DIM:
                raise ValueError(f'Dream expects {OBS_DIM} inputs, got {num_actor_obs}')
            policy_inputs = FRAME + 3 + dream['latent_dim']

        self.actor = _mlp(policy_inputs, actor_hidden_dims, num_actions, activation)
        self.auxiliary = None
        if dream is not None:
            self.actor = DreamActor(self.actor, dream['latent_dim'], dream.get('predict_next', False))
            self.auxiliary = DreamLoss(dream['latent_dim'], dream['kl_weight'])
        self.critic = _mlp(num_critic_obs, critic_hidden_dims, 1, activation)
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations, velocity_source=None):
        if velocity_source is None:
            mean = self.actor(observations)
        else:
            mean = self.actor.with_bootstrap(observations, *velocity_source)
        self.distribution = Normal(mean, self.std.expand_as(mean), validate_args=False)

    def act(self, observations, **kwargs):
        self.update_distribution(observations, kwargs.get('velocity_source'))
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)


def get_activation(act_name):
    activations = {
        'elu': nn.ELU, 'selu': nn.SELU, 'relu': nn.ReLU, 'crelu': nn.ReLU,
        'lrelu': nn.LeakyReLU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid,
    }
    if act_name not in activations:
        raise ValueError(f'Unknown activation: {act_name}')
    return activations[act_name]()
