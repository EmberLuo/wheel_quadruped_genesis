"""Validated pairs of adjacent MuJoCo states, sampled independently of PPO's RNG."""
from pathlib import Path

import numpy as np
import torch

from locomotion.paths import ROOT
from rsl_rl.modules.symmetry import AMP_LAYOUT, AMP_TRANSITION_DIM

DT = .02


class PhysicalAMPDataset:
    source = 'physical_go2w_v1'

    def __init__(self, path, dt, device):
        self.path = ROOT / path
        if not self.path.is_file():
            raise FileNotFoundError(f'{self.path} missing. Run python -m locomotion.amp.record_mujoco first.')
        with np.load(self.path, allow_pickle=False) as data:
            if not {'source', 'layout', 'dt', 'transitions', 'regimes'} <= set(data.files):
                raise ValueError('Missing Go2W AMP metadata or transitions')
            if data['source'].item() != self.source or data['layout'].item() != AMP_LAYOUT:
                raise ValueError('Incompatible Go2W AMP data source or layout')
            if not (abs(dt - DT) < 1e-6 and abs(data['dt'].item() - dt) < 1e-6):
                raise ValueError('Go2W AMP requires 50 Hz physical transitions')
            x, regimes = data['transitions'], data['regimes']
            if (x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != AMP_TRANSITION_DIM
                    or len(x) < 32 or not np.isfinite(x).all()):
                raise ValueError('Expected at least 32 finite float32 Go2W pairs of width 60')
            if regimes.shape != (len(x),) or regimes.dtype.kind != 'U' or not np.all(regimes != ''):
                raise ValueError('Missing regimes for AMP transitions')
            self.regimes = regimes
            self.transitions = torch.from_numpy(x).to(device)
            self.cdf = None
            if 'weights' in data:
                weights = data['weights'].astype(np.float64)
                if (weights.shape != (len(x),) or not np.isfinite(weights).all() or (weights < 0).any()
                        or not 0 < weights.sum() < np.inf):
                    raise ValueError('Invalid AMP sampling weights')
                cdf = weights.cumsum()
                self.cdf = torch.as_tensor(cdf / cdf[-1], dtype=torch.float32, device=device)
                self.cdf[-1] = 1.

    def sample(self, n, generator):
        device = self.transitions.device
        if self.cdf is None:
            idx = torch.randint(len(self.transitions), (n,), device=device, generator=generator)
        else:
            u = torch.rand(n, device=device, generator=generator)
            idx = torch.searchsorted(self.cdf, u, right=True).clamp_max(len(self.transitions) - 1)
        return self.transitions[idx]


def save_clips(out, clips, *, merge=None):
    """Pair within each accepted clip, then give each regime equal total probability."""
    if not clips:
        raise ValueError('No physical clips passed, dataset unchanged')
    pairs, labels, sources = [], [], []
    if merge:
        old = PhysicalAMPDataset(merge, DT, 'cpu')
        pairs.append(old.transitions.numpy())
        labels.extend(old.regimes)
        with np.load(old.path, allow_pickle=False) as data:
            sources.extend(data.get('sources', np.full(len(old.regimes), 'physical')))
    for name, frames, source in clips:
        pairs.append(np.concatenate((frames[:-1], frames[1:]), axis=1))
        labels.extend([name] * (len(frames) - 1))
        sources.extend([source] * (len(frames) - 1))
    x = np.concatenate(pairs).astype(np.float32)
    if len(x) < 32 or x.shape[1] != AMP_TRANSITION_DIM or not np.isfinite(x).all():
        raise ValueError('Invalid or insufficient physical transitions')
    names, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    weights = 1. / (len(names) * counts[ids])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as file:
        np.savez_compressed(file, transitions=x, regimes=labels, sources=sources, weights=weights,
                            dt=DT, source=PhysicalAMPDataset.source, layout=AMP_LAYOUT)
    print(f'{out}: {len(x)} pairs', dict(zip(names.tolist(), counts.tolist())))
