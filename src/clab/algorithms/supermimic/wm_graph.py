"""Replay fixed-shape world-model optimization on fresh minibatches.

Use `graph.run(fit, batches)` once per requested update. Replay sampling and the
learning-rate schedule stay outside capture. Windows retain their task-owned SI
coordinates in the robot base frame; optimization metrics are dimensionless.
"""

import torch


class WorldModelUpdateGraph:
    """One CUDA graph for forward, backward, gradient clipping and the optimizer."""

    fields = ("s", "a", "context", "s1", "mask")

    def __init__(self, device, learning_rate):
        self.device = device
        self.learning_rate = torch.tensor(learning_rate, device=device, dtype=torch.float32)
        self.stream = torch.cuda.Stream(device=device)
        self.warmed = False
        self.graph = None

    def run(self, fit, batches):
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            if not self.warmed:
                # This is the first requested update. It initializes the real optimizer
                # moments and warms compiled backward and BLAS on the capture stream.
                result = fit(batches)
                self.warmed = True
            else:
                if self.graph is None:
                    self.batches = [{k: b[k].clone() for k in self.fields} for b in batches]
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=self.stream):
                        self.metrics = fit(self.batches, self.learning_rate)
                else:
                    for static, fresh in zip(self.batches, batches, strict=True):
                        for name, old in static.items():
                            old.copy_(fresh[name])
                self.graph.replay()
                # The runner accumulates per-update metrics for the entire iteration.
                result = self.metrics.clone()
        caller.wait_stream(self.stream)
        result.record_stream(caller)
        return result
