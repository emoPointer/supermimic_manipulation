"""Check device replay gathers and masked normalization on small CPU tensors.

Run `uv run pytest tests/test_supermimic_replay.py`. State values below encode
an integer time/world pair so that reset boundaries and wraparound are observable.
"""

import torch

from clab.algorithms.supermimic.buffer import ReplayBuffer
from clab.algorithms.supermimic.networks import RunningNorm


def test_projected_replay_respects_segments_worlds_and_resets():
    buffer = ReplayBuffer(5, 3, 1, 1, 1, 1, "cpu")
    worlds = torch.arange(3)
    for t in range(14):
        if t == 7:
            buffer.pin(5)
        ids = t * 10 + worlds
        x = ids.float().unsqueeze(-1)
        buffer.add({"s": x, "s1": x + 10, "a": x, "context": x, "obs": x, "reward": x[:, 0],
                    "valid": ids != 102, "terminated": ids == 31, "truncated": ids == 111,
                    "episode_step": (~((ids == 21) | (ids == 112))).long()})
    # Pinned contains steps 2..6, streaming contains steps 9..13.
    torch.manual_seed(37)
    full = buffer.sample_windows(128, 3, env_range=(1, 3))
    torch.manual_seed(37)
    fields = ("s", "s1", "a", "context")
    window = buffer.sample_windows(128, 3, env_range=(1, 3), keys=fields)
    assert "obs" not in window
    for key in (*fields, "done", "mask"):
        torch.testing.assert_close(window[key], full[key], rtol=0, atol=0)
    ids = window["s"].squeeze(-1)
    assert torch.all(ids.diff() == 10) and torch.all(ids % 10 >= 1)
    assert not ((ids[:, 0] <= 62) & (ids[:, -1] >= 90)).any()
    # A native terminal row remains valid, while an invalid physics row is excluded immediately.
    assert (ids == 31).any() and (ids == 102).any() and (ids == 111).any()
    expected = torch.ones(len(ids), dtype=torch.bool)
    for offset in range(3):
        expected &= ids[:, offset] != 102
        assert torch.equal(window["mask"][:, offset].bool(), expected)
        expected &= (ids[:, offset] != 31) & (ids[:, offset] != 111)

    starts = buffer.sample_starts(64, 1.0, keys=("s", "obs"))
    assert set(starts) == {"s", "obs"}
    assert set(starts["s"].flatten().tolist()) == {21, 112}
    for data, *_ in buffer._segments():
        data["episode_step"].fill_(1)
    uniform = buffer.sample_starts(64, 1.0, keys=("s",))["s"].flatten()
    assert ((uniform < 70) | (uniform >= 90)).all() and uniform.unique().numel() > 2


def test_masked_block_moments_match_sequential_updates_and_cutoff():
    x = torch.randn(5, 4, 3, generator=torch.Generator().manual_seed(11))
    valid = torch.tensor([[False] * 4, [True, True, False, False], [True] * 4,
                          [False, True, True, False], [True] * 4])
    x[~valid] = float("nan")
    sequential, batched = (RunningNorm(3, max_count=5) for _ in range(2))
    for row, keep in zip(x, valid, strict=True):
        if keep.any():
            sequential.update(row[keep])
    assert batched.update_masked(x, valid)
    assert batched.count == sequential.count == 6
    torch.testing.assert_close(batched.mean, sequential.mean)
    torch.testing.assert_close(batched.var, sequential.var)
    # An empty block leaves the zero-count initialization (including its unit variance) intact.
    empty = RunningNorm(3)
    assert empty.update_masked(x, torch.zeros_like(valid))
    assert empty.count == 0 and not empty.mean.any() and (empty.var == 1).all()


def test_masked_moments_cast_hinge_increments_before_reduction():
    x = torch.tensor([1e8, 1e8 + 1], dtype=torch.float64).reshape(1, 2, 1)
    block, rows = RunningNorm(1), RunningNorm(1)
    rows.update(x)
    assert block.update_masked(x, torch.ones(1, 2, dtype=torch.bool))
    torch.testing.assert_close(block.mean, rows.mean, atol=0, rtol=0)
    torch.testing.assert_close(block.var, rows.var, atol=0, rtol=0)


def test_norm_restores_legacy_float_count_and_keeps_exact_large_sample_cutoff():
    start, worlds = 199_994_160, 973
    legacy = RunningNorm(1).state_dict()
    legacy["count"] = torch.tensor(start, dtype=torch.float32)
    sequential, batched = RunningNorm(1), RunningNorm(1)
    for norm in (sequential, batched):
        norm.load_state_dict(legacy)
        assert norm.count.dtype == torch.int64 and norm.count.item() == start
    samples = torch.arange(10, dtype=torch.float32)[:, None, None].expand(10, worlds, 1)
    for step in samples:
        sequential.update(step)
    assert batched.update_masked(samples, torch.ones(10, worlds, dtype=torch.bool))
    # Six steps leave the count two below 200M, so the entire seventh step contributes.
    assert sequential.count.item() == batched.count.item() == start + 7 * worlds
    torch.testing.assert_close(sequential.mean, batched.mean)
    torch.testing.assert_close(sequential.var, batched.var)


def test_replay_transition_budget_across_world_counts():
    from clab.algorithms.supermimic.runner import RunConfig
    from clab.algorithms.supermimic.train import with_replay_budget

    run = with_replay_budget(RunConfig(), 2048)
    assert (run.buffer_steps, run.streaming_buffer_steps) == (500, 500)
    restored = with_replay_budget(run, 1024, source_num_envs=2048, buffer_transitions=256_000)
    assert (restored.buffer_steps, restored.streaming_buffer_steps) == (250, 1000)
