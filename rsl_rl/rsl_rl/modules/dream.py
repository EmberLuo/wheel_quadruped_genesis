"""History-conditioned Go2W actor. Only the posterior means drive the motors."""
import torch
from torch import nn
from torch.nn import functional as F


# Shared Go2W observation layout. History precedes the current frame.
FRAME = 73
HISTORY = 5
HISTORY_DIM = HISTORY * FRAME
OBS_DIM = HISTORY_DIM + FRAME
COMMANDS = slice(6, 9)
CURRENT_COMMANDS = slice(HISTORY_DIM + COMMANDS.start, HISTORY_DIM + COMMANDS.stop)
VELOCITY = slice(FRAME, FRAME + 3)
SCAN_DIM = 17 * 11
CRITIC_DIM = VELOCITY.stop + 17 * 3 + SCAN_DIM + 1  # contacts, terrain, history valid


class DreamActor(nn.Module):
    def __init__(self, policy, latent_dim):
        super().__init__()
        self.history_dim = HISTORY_DIM
        self.encoder = nn.Sequential(nn.Linear(HISTORY_DIM, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
        self.velocity = nn.Linear(64, 3)
        self.context = nn.Linear(64, latent_dim)
        self.policy = policy

    def encode(self, obs):
        # Five prior frames with commands masked, then the current frame.
        return self.encoder(obs[:, :self.history_dim])

    def forward(self, obs):
        h = self.encode(obs)
        features = torch.cat((self.velocity(h), self.context(h), obs[:, self.history_dim:]), dim=1)
        return self.policy(features)


class DreamLoss(nn.Module):
    """Training-only variational reconstruction and body velocity supervision."""
    def __init__(self, latent_dim, kl_weight):
        super().__init__()
        self.kl_weight = kl_weight
        self.log_var = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim + 3, 64), nn.ELU(),
                                     nn.Linear(64, 128), nn.ELU(), nn.Linear(128, FRAME))

    def forward(self, actor, obs, privileged):
        h = actor.encode(obs)
        mu = actor.context(h)
        log_var = self.log_var(h).clamp(-8., 4.)
        sample = mu + torch.randn_like(mu) * torch.exp(.5 * log_var)
        velocity = privileged[:, VELOCITY]
        prediction = self.decoder(torch.cat((sample, velocity), dim=1))
        kl = .5 * (mu.square() + log_var.exp() - 1 - log_var).sum(1)
        target = obs[:, HISTORY_DIM:].clone()
        target[:, COMMANDS] = 0
        recon = F.mse_loss(prediction, target, reduction='none').mean(1)
        speed = F.mse_loss(actor.velocity(h), velocity, reduction='none').mean(1)
        # Last critic feature flags complete histories, including after partial resets.
        valid = privileged[:, -1]
        losses = torch.stack((speed, recon, kl), 1)
        terms = (losses * valid[:, None]).sum(0) / valid.sum().clamp_min(1.)
        return terms[0] + terms[1] + self.kl_weight * terms[2], terms.detach()
