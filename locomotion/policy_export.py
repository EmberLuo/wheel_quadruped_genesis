"""Load PPO checkpoints and verify their TorchScript export."""
import torch
from rsl_rl.modules import ActorCritic


def load_actor(run, ckpt, cfg):
    path = run / f"model_{ckpt}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    n = cfg.observations["num_obs"]
    critic_dim = cfg.observations['privileged_dim']
    net = ActorCritic(n, critic_dim, cfg.environment["num_actions"], **cfg.train["policy"])
    net.load_state_dict(saved["model_state_dict"])
    return net.actor.eval()


def export(run, ckpt, cfg, reuse=False):
    actor = load_actor(run, ckpt, cfg)
    n = cfg.observations["num_obs"]
    target = run / f"policy_{ckpt}.pt"
    if not reuse:
        torch.jit.script(actor).save(str(target))
    exported = torch.jit.load(str(target), map_location='cpu').eval()
    torch.testing.assert_close(exported.state_dict(), actor.state_dict(), atol=0, rtol=0)
    check = torch.randn(16, n)
    with torch.no_grad():
        torch.testing.assert_close(exported(check), actor(check))
    return target
