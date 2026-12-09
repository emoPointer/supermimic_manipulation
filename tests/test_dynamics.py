"""Pin CLab's seeded per-episode dynamics draws against the upstream reference.

    pytest tests/test_dynamics.py
"""

from clab.eval.dynamics import EvalDynamicsCfg
from clab.eval.dynamics import sample as sample_dynamics


def test_dynamics_samples(reference):
    for task in reference["dynamics"].values():
        for seed, expected in task["samples"].items():
            assert sample_dynamics(EvalDynamicsCfg(), int(seed), tuple(task["objects"])) == expected
