"""CUDA graph segments and native cuSOLVER Jacobian SVD for the KUKA controller.

Training uses `CapturedJacobianSVD(worlds, stream)` inside the FP32 graph. Its
inputs are linear and angular Jacobian rows in the scaled iiwa base frame.
`graph_break(fn, *inputs)` schedules eager operations between captured segments,
including the evaluation controller's FP64 PyTorch SVD. Replay preserves their
order and the static buffers used by each segment.
"""

from __future__ import annotations

import ctypes
import gc
from contextlib import ExitStack
from importlib.resources import files
from weakref import finalize

import torch
import warp as wp

_capture: SegmentedGraph | None = None


def graph_break(fn, *inputs):
    """``fn(*inputs)``, run eagerly between graph segments while a capture is open.

    ``fn`` must return a tuple of tensors computed only from ``inputs``. During a
    capture they become static tensors that every replay overwrites in place.
    """
    if _capture is None:
        return fn(*inputs)
    return _capture.eager(fn, inputs)


def _cusolver_call(func, *args):
    status = func(*args)
    if status:
        raise RuntimeError(f"{func.__name__} returned cuSOLVER status {status}")


class CapturedJacobianSVD:
    """FP32 reduced SVD of the training controller's batched 6-by-7 Jacobian.

    Construct once for the graph's CUDA stream. Call `svd(jacobian)` on that
    stream, then consume the returned tensors before its next call. The graph
    owner retains this instance and its static buffers for the graph lifetime.
    cuSOLVER uses the same sorted Jacobi algorithm and settings as Torch 2.9.1.
    The device checks convergence without Torch's synchronous info copies.
    """

    def __init__(self, worlds, stream):
        lib = ctypes.CDLL(str(files("nvidia.cusolver.lib") / "libcusolver.so.11"))
        handle = ctypes.c_void_p()
        params = ctypes.c_void_p()
        cleanup = ExitStack()
        self.close = finalize(self, cleanup.close)
        _cusolver_call(lib.cusolverDnCreate, ctypes.byref(handle))
        cleanup.callback(lib.cusolverDnDestroy, handle)
        _cusolver_call(lib.cusolverDnSetStream, handle, ctypes.c_void_p(stream.cuda_stream))
        _cusolver_call(lib.cusolverDnCreateGesvdjInfo, ctypes.byref(params))
        cleanup.callback(lib.cusolverDnDestroyGesvdjInfo, params)
        _cusolver_call(
            lib.cusolverDnXgesvdjSetTolerance,
            params,
            ctypes.c_double(torch.finfo(torch.float32).eps),
        )
        _cusolver_call(lib.cusolverDnXgesvdjSetMaxSweeps, params, 400)
        _cusolver_call(lib.cusolverDnXgesvdjSetSortEig, params, 1)

        # cuSOLVER overwrites A and writes full column-major U and V. Return
        # results with the same strides as torch.linalg.svd(full_matrices=False).
        m, n = 6, 7
        opts = dict(dtype=torch.float32, device=stream.device)
        self.matrix = torch.empty((worlds, n, m), **opts).mT
        self.u = torch.empty((worlds, m, m), **opts).mT
        self.s = torch.empty((worlds, m), **opts)
        self.full_vh = torch.empty((worlds, n, n), **opts)
        self.vh = torch.empty((worlds, m, n), **opts)
        self.info = torch.empty(worlds, dtype=torch.int32, device=stream.device)

        def ptr(tensor):
            return ctypes.c_void_p(tensor.data_ptr())

        job_vectors = 1  # CUSOLVER_EIG_MODE_VECTOR
        operands = (
            handle,
            job_vectors,
            m,
            n,
            ptr(self.matrix),
            m,
            ptr(self.s),
            ptr(self.u),
            m,
            ptr(self.full_vh),
            n,
        )
        size = ctypes.c_int()
        _cusolver_call(
            lib.cusolverDnSgesvdjBatched_bufferSize, *operands, ctypes.byref(size), params, worlds
        )
        self.work = torch.empty(size.value, **opts)
        self._solve = lib.cusolverDnSgesvdjBatched
        self._args = (*operands, ptr(self.work), size.value, ptr(self.info), params, worlds)

    def __call__(self, jacobian):
        self.matrix.copy_(jacobian)
        _cusolver_call(self._solve, *self._args)
        self.vh.copy_(self.full_vh[:, :6])
        torch._assert_async(self.info.eq(0).all(), "Impedance Jacobian SVD failed to converge")
        return self.u, self.s, self.vh


class SegmentedGraph:
    """CUDA graphs and eager operations, replayed in order on the current stream.

    Torch kernels, and Warp kernels through an external Warp capture, issued on
    the capture stream are recorded; all segments share one memory pool. Each
    segment is replayed right after it is captured, so the code being captured
    runs once for real and every eager operation sees real inputs.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        # Launch step, forward and reset on Warp's same stream so CUDA reuses
        # their physical graph pages across the policy step and autoreset.
        self.warp_stream = wp.get_stream(str(self.device))
        self.stream = torch.cuda.ExternalStream(self.warp_stream.cuda_stream, device=self.device)
        self.pool = torch.cuda.graph_pool_handle()
        self.steps = []
        self.graphs = 0
        self.eager_ops = 0
        self.reused_graphs = 0
        self._graph = None
        # Warp ties allocations made during a capture to its graph object.
        self._warp_graphs = []

    def run_eagerly(self, body):
        """Run ``body`` uncaptured on the capture stream (warm-up)."""
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with (
            torch.cuda.stream(self.stream),
            wp.ScopedStream(self.warp_stream, sync_enter=False, sync_exit=False),
        ):
            body()
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def capture(self, body):
        global _capture
        if _capture is not None or self.steps:
            raise RuntimeError("SegmentedGraph captures once, one capture at a time")
        torch.cuda.synchronize(self.device)
        gc.collect()
        enabled = gc.isenabled()
        gc.disable()
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with (
                torch.cuda.stream(self.stream),
                wp.ScopedStream(self.warp_stream, sync_enter=False, sync_exit=False),
            ):
                _capture = self
                self._open()
                body()
                self._close()
        except BaseException:
            if self._graph is not None:
                self._abort()
            raise
        finally:
            _capture = None
            if enabled:
                gc.enable()
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def replay(self):
        for step in self.steps:
            step()

    def reuse(self, launch):
        """Insert a previously captured graph at this point, using its existing workspace."""
        if _capture is None:  # Warmup on the same stream as capture.
            launch()
            return
        self._close()
        launch()
        self.steps.append(launch)
        self.reused_graphs += 1
        self._open()

    def eager(self, fn, inputs):
        self._close()
        outputs = tuple(fn(*inputs))

        def run():
            for static, value in zip(outputs, fn(*inputs), strict=True):
                static.copy_(value)

        self.steps.append(run)
        self.eager_ops += 1
        self._open()
        return outputs

    def _open(self):
        self._graph = torch.cuda.CUDAGraph()
        self._graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
        wp.capture_begin(stream=self.warp_stream, external=True)

    def _close(self):
        self._warp_graphs.append(wp.capture_end(stream=self.warp_stream))
        graph, self._graph = self._graph, None
        graph.capture_end()
        graph.replay()
        self.steps.append(graph.replay)
        self.graphs += 1

    def _abort(self):
        graph, self._graph = self._graph, None
        try:
            wp.capture_end(stream=self.warp_stream)
        except RuntimeError:
            pass
        try:
            graph.capture_end()
        except RuntimeError:
            pass


def trim_idle_graph_memory(device):
    """Release idle CUDA graph workspaces before a learning phase on the shared GPU.

    CUDA retains physical backing pages after a graph launch. Trimming frees those
    pages without destroying the graph or its tensors. Replay remaps them on demand.
    """
    from ctypes import CDLL

    with torch.cuda.device(device):
        torch.cuda.synchronize()
        status = CDLL("libcuda.so.1").cuDeviceGraphMemTrim(torch.cuda.current_device())
    if status:
        raise RuntimeError(f"cuDeviceGraphMemTrim failed with CUDA driver status {status}")
