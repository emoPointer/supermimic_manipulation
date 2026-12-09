"""Measure Dynamo compilation and lazy backward time during a SuperMimic training run.

Use `with CompileTiming() as timing:` around the runner. Mark each phase using
`timing.begin("world_model")` and `timing.finish()`. Unit is wall-clock seconds.
No profiling kernels are launched and the simulation stream is left untouched.
"""

from __future__ import annotations

import time

import torch
from torch._dynamo.callback import CallbackTrigger, callback_handler
from torch._guards import CompileId


class CompileTiming:
    def __init__(self):
        self.phase = "startup"
        self.warmed = set()
        self.seconds = 0.0
        self.frames = 0
        self.recompiles = 0
        self.steady_recompiles = 0

    def __enter__(self):
        callback_handler.register_start_callback(self._start)
        callback_handler.register_end_callback(self._end)
        return self

    def __exit__(self, *_):
        callback_handler.remove_start_callback(self._start)
        callback_handler.remove_end_callback(self._end)

    def begin(self, name):
        self.phase = name

    def finish(self):
        self.warmed.add(self.phase)

    def _start(self, args):
        self.started = time.perf_counter()
        if args.callback_trigger is CallbackTrigger.DYNAMO:
            self.frames += 1
            key = CompileId.from_string(args.compile_id)
            if key.frame_compile_id:
                self.recompiles += 1
                self.steady_recompiles += self.phase in self.warmed

    def _end(self, args):
        if args.callback_trigger in (CallbackTrigger.DYNAMO, CallbackTrigger.LAZY_BACKWARD):
            self.seconds += time.perf_counter() - self.started

    def metrics(self):
        return {
            "compiler_wall_seconds": self.seconds,
            "dynamo_compilations": self.frames,
            "dynamo_recompiles": self.recompiles,
            "dynamo_recompiles_after_phase_warmup": self.steady_recompiles,
        }


class DiagnosticTiming:
    """Measure sampled collection checks on their existing stream, without a host barrier."""

    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self.samples = []
        self.cpu_seconds = 0.0

    def measure(self, function, *args):
        if self.stream is not None:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(self.stream)
        begin = time.perf_counter()
        result = function(*args)
        elapsed = time.perf_counter() - begin
        if self.stream is None:
            self.cpu_seconds += elapsed
        else:
            end.record(self.stream)
            self.samples.append((start, end, elapsed))
        return result

    def seconds(self):
        # The iteration's safety-flag transfer has already completed this stream.
        # CPU submission and device execution can overlap inside each sampled check.
        return self.cpu_seconds + sum(
            max(submission, start.elapsed_time(end) * 0.001)
            for start, end, submission in self.samples
        )
