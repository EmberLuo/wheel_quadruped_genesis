"""Adversarial motion prior trained separately from the deployable actor."""
import torch
from torch import nn

from .symmetry import AMP_LAYOUT, AMP_TRANSITION_DIM, mirror_amp_transition


class RunningMeanStd(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('var', torch.ones(width))
        self.register_buffer('count', torch.tensor(1.))

    @torch.no_grad()
    def update(self, batch):
        var, mean = torch.var_mean(batch, dim=0, unbiased=False)
        delta = mean - self.mean
        self.count.add_(len(batch))
        ratio = len(batch) / self.count
        self.mean.add_(ratio * delta)
        self.var.lerp_(var, ratio).add_(delta.square() * ratio * (1 - ratio))

    def forward(self, x):
        return ((x - self.mean) * torch.rsqrt(self.var + 1.e-5)).clamp(-5, 5)


class AMPDiscriminator(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(AMP_TRANSITION_DIM, hidden[0]), nn.ELU(),
                                   nn.Linear(hidden[0], hidden[1]), nn.ELU())
        self.head = nn.Linear(hidden[1], 1)

    def forward(self, x):
        return self.head(self.trunk(x))


class AMPModule:
    def __init__(self, cfg, reference, device, seed):
        self.cfg, self.reference = cfg, reference
        self.generator = torch.Generator(device=device).manual_seed(seed)
        # Keep the environment and PPO random streams independent of the discriminator.
        with torch.random.fork_rng(devices=[]):
            self.discriminator = AMPDiscriminator(cfg['hidden_dims']).to(device)
        self.normalizer = RunningMeanStd(AMP_TRANSITION_DIM).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.discriminator.trunk.parameters(), 'weight_decay': 1.e-4},
            {'params': self.discriminator.head.parameters(), 'weight_decay': 1.e-2}], lr=cfg['disc_lr'])
        self.buffer = torch.empty(cfg['buffer_size'], AMP_TRANSITION_DIM, device=device)
        self.cursor = self.size = 0

    def state_dict(self):
        # Replay is refilled from fresh rollouts on resume.
        return dict(amp_obs_dim=AMP_TRANSITION_DIM, amp_layout=AMP_LAYOUT,
                    discriminator=self.discriminator.state_dict(), optimizer=self.optimizer.state_dict(),
                    normalizer=self.normalizer.state_dict(), generator=self.generator.get_state())

    @staticmethod
    def compatible(state):
        return state.get('amp_obs_dim') == AMP_TRANSITION_DIM and state.get('amp_layout') == AMP_LAYOUT

    def load_state_dict(self, state):
        if not self.compatible(state):
            raise ValueError('Incompatible AMP state. Use --warm-start for a new discriminator.')
        for key in ('discriminator', 'optimizer', 'normalizer'):
            getattr(self, key).load_state_dict(state[key])
        self.generator.set_state(state['generator'].cpu())
        self.cursor = self.size = 0

    @torch.no_grad()
    def add_transitions(self, transitions):
        if not len(transitions):
            return
        capacity = len(self.buffer)
        transitions = transitions[-capacity:]
        n = len(transitions)
        first = min(capacity - self.cursor, n)
        self.buffer[self.cursor:self.cursor + first].copy_(transitions[:first])
        self.buffer[:n - first].copy_(transitions[first:])
        self.cursor = (self.cursor + n) % capacity
        self.size = min(self.size + n, capacity)

    @torch.no_grad()
    def style_reward(self, transitions):
        def score(x):
            d = self.discriminator(self.normalizer(x)).squeeze(-1)
            return (1 - .25 * (d - 1).square()).clamp(0., 1.)

        reward = score(transitions)
        if self.cfg['symmetry_aug']:
            reward = .5 * (reward + score(mirror_amp_transition(transitions)))
        return reward

    def update(self):
        if not self.size:
            return {}
        n = self.cfg['batch_size']
        stats = []
        for _ in range(self.cfg['num_disc_updates']):
            idx = torch.randint(self.size, (n,), device=self.buffer.device, generator=self.generator)
            batch = torch.cat((self.reference.sample(n, self.generator), self.buffer[idx]))
            if self.cfg['symmetry_aug']:
                flip = torch.rand(2 * n, 1, device=batch.device, generator=self.generator) < .5
                batch = torch.where(flip, mirror_amp_transition(batch), batch)
            self.normalizer.update(batch)
            expert, policy = self.normalizer(batch).chunk(2)
            expert.requires_grad_(True)
            real, fake = self.discriminator(expert), self.discriminator(policy)
            grad = torch.autograd.grad(real.sum(), expert, create_graph=True)[0]
            gp = .5 * self.cfg['grad_penalty_coef'] * grad.square().sum(1).mean()
            loss = .5 * ((real - 1).square().mean() + (fake + 1).square().mean()) + gp
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            stats.append(torch.stack((loss, gp, fake.mean(), real.mean(), (fake < 0).float().mean(),
                                      (real > 0).float().mean())).detach())
        keys = ('disc_loss', 'grad_pen', 'policy_pred', 'expert_pred', 'policy_acc', 'expert_acc')
        return dict(zip(keys, torch.stack(stats).mean(0).tolist()))
