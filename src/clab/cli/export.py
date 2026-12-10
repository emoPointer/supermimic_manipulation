"""Extract a CPU actor from a SuperMimic checkpoint for the real impedance controller.

    clab export policy --checkpoint model.pt --output actor.pt

Requires PyTorch. Writes or replaces the output bundle with weights, observation
dimensions and controller units (metres and radians in iiwa_link_0).
"""

from pathlib import Path


def add_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)


def run(args):
    from clab.rl.export import export_policy

    export_policy(args.checkpoint, args.output)
    print(f"Saved deployment actor to {args.output}")
