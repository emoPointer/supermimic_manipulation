"""Replay fixed-shape world-model, actor and critic updates on fresh samples.

Use `graph.run(fit, batches)` for a world-model update or
`policy_graph.run(actor, critic, start)` for one imagination and critic update.
Sampling and the learning-rate schedule stay outside capture. Samples retain
their task-owned SI coordinates in the robot base frame.
"""

import torch


class WorldModelUpdateGraph:
    """One CUDA graph for forward, backward, gradient clipping and the optimizer."""

    fields = ("s", "a", "context", "s1", "mask")

    def __init__(self, device, learning_rate):
        self.device = device
        self.learning_rate = torch.tensor(learning_rate, device=device, dtype=torch.float32)
        self.stream = torch.cuda.Stream(device=device)
        self.batches = None
        self.graph = None

    def run(self, fit, batches):
        for batch in batches:
            for name in self.fields:
                batch[name].record_stream(self.stream)

        def stage(static):
            if static is not None:
                for target, fresh in zip(static, batches, strict=True):
                    for name in self.fields:
                        target[name].copy_(fresh[name])
            return batches

        return self.run_sampled(fit, stage)

    def run_sampled(self, fit, sample_into):
        """Sample directly into the graph inputs on the update stream.

        On warmup, sample_into(None) returns the first list of window dictionaries.
        From capture onward, sample_into(static_batches) fills those buffers in
        place. The sampler can use the extra replay columns to construct its mask.
        """
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            if self.batches is None:
                fresh = sample_into(None)
                result = fit(fresh)
                self.batches = [{k: torch.empty_like(v) for k, v in b.items()} for b in fresh]
            else:
                sample_into(self.batches)
                if self.graph is None:
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        self.graph, stream=self.stream, capture_error_mode="thread_local"
                    ):
                        self.metrics = fit(self.batches, self.learning_rate)
                self.graph.replay()
                # The runner accumulates per-update metrics for the entire iteration.
                result = self.metrics.clone()
        caller.wait_stream(self.stream)
        result.record_stream(caller)
        return result


class PolicyUpdateGraph:
    """Replay actor and critic on one stream with a host timing boundary between them."""

    def __init__(self, device, learning_rate):
        self.device = device
        self.learning_rate = torch.tensor(learning_rate, device=device, dtype=torch.float32)
        self.stream = torch.cuda.Stream(device=device)
        self.warmed = False
        self.actor_graph = None
        self.critic_graph = None

    def run(self, actor, critic, start, actor_finished=None):
        """Run one update and return detached metrics and validity flags.

        Warmup uses the normal optimizers so the actor step fires its timing hook.
        If capture coincides with a timed update, use the normal steps again: the
        timer synchronizes CUDA, which cannot run inside capture. On replay the
        same hook runs after the actor graph and before the critic graph.
        """
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for value in start.values():
                value.record_stream(self.stream)
            if not self.warmed or (self.actor_graph is None and actor_finished is not None):
                metrics, flags = critic(actor(start))
                self.warmed = True
            else:
                if self.actor_graph is None:
                    self.start = {name: value.clone() for name, value in start.items()}
                    self.actor_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        self.actor_graph, stream=self.stream, capture_error_mode="thread_local"
                    ):
                        rollout = actor(self.start, self.learning_rate)
                    # Ordered, non-concurrent replay lets critic reuse freed actor scratch.
                    self.critic_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        self.critic_graph,
                        pool=self.actor_graph.pool(),
                        stream=self.stream,
                        capture_error_mode="thread_local",
                    ):
                        self.metrics, self.flags = critic(rollout, self.learning_rate)
                else:
                    for name, value in start.items():
                        self.start[name].copy_(value)

                self.actor_graph.replay()
                if actor_finished is not None:
                    actor_finished()
                self.critic_graph.replay()
                metrics = {name: value.clone() for name, value in self.metrics.items()}
                flags = self.flags.clone()
        caller.wait_stream(self.stream)
        for value in metrics.values():
            value.record_stream(caller)
        flags.record_stream(caller)
        return metrics, flags
