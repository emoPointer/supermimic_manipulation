"""Select per-world impedance commands with the eval100-v2 one-policy-step delay.

`applied_action(action, pending, latency)` selects a dimensionless seven-axis
command before relative TCP deltas are scaled in iiwa_link_0 (metres, radians).
Each flag lasts an episode. One policy step is 50 ms.
"""

import torch

from clab.eval.dynamics import EvalDynamicsCfg, sample


def applied_action(action, pending, latency):
    """Delayed worlds consume the pending raw command at their current measured TCP."""
    return torch.where(latency[..., None], pending, action)


def sample_latency(choices, count):
    """Draw device flags for unseeded resets using fixed-shape tensor operations."""
    if len(choices) == 1:
        return choices.expand(count)
    return choices[torch.randint(len(choices), (count,), device=choices.device)]


def seeded_latency(latency_steps, seeds):
    """Reproduce EVD2 flags when a new explicit episode-seed batch is installed."""
    cfg = EvalDynamicsCfg(latency_steps=latency_steps)
    # EVD2 draws the latency before any object-specific quantities.
    flags = [sample(cfg, seed, ())["latency_steps"] for seed in seeds.tolist()]
    return torch.tensor(flags, device=seeds.device, dtype=torch.bool)
