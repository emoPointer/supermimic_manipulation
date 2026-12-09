"""Record one world-model training loss for every real collection iteration.

Use the project Python and a box reset bank. Run from the checkout root, e.g.
`uv run python tests/learning_gate.py --task box_in_bin --iterations 50 --seed 0
--output runs/compiled` (one command). Repeat with --no-compile for eager
controls. The normal CLI writes the run; an extra loss_curve.json contains the
mean window loss across actual minibatches at each optimizer iteration. The
recorder does not draw samples, change the update schedule or sync at each step.
"""

import argparse
import json
from pathlib import Path

import torch

from clab.algorithms.supermimic.agent import SuperMimicAgent
from clab.cli import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    train.add_arguments(parser)
    args = parser.parse_args()
    updates = []
    device_means = []
    update = SuperMimicAgent.update_world_model
    check = SuperMimicAgent.check_world_model_updates

    def record_update(self, *args, **kwargs):
        metrics = update(self, *args, **kwargs)
        # CUDA graph replay may reuse the address holding this update's value.
        updates.append(metrics["wm_loss"].detach().clone())
        return metrics

    def finish_iteration(self):
        check(self)
        device_means.append(torch.stack(updates).mean())
        updates.clear()
        if len(device_means) % 10 == 0:
            print(f"Recorded model losses for {len(device_means)} iterations", flush=True)

    SuperMimicAgent.update_world_model = record_update
    SuperMimicAgent.check_world_model_updates = finish_iteration
    try:
        report = train.run(args)
    finally:
        SuperMimicAgent.update_world_model = update
        SuperMimicAgent.check_world_model_updates = check
    output = Path(report["checkpoint"]).parent
    losses = torch.stack(device_means).cpu().tolist()
    with (output / "loss_curve.json").open("x") as stream:
        json.dump(losses, stream)
    print(f"Wrote {len(losses)} per-iteration world-model losses to {output / 'loss_curve.json'}")


if __name__ == "__main__":
    main()
