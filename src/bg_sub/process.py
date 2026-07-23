from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import get_args

from smo import SMO

from bg_sub.type_annot import Array, ExecutionMode, Statistic
from bg_sub.arrays import finalize_output, to_float32, prepare_masked_input
from bg_sub.core import build_smo, run_smo
from bg_sub.models import ArrayBatch, FrameJob



def process_frame(job: FrameJob,
                  *,
                  smo: SMO,
                  threshold: float,
                  statistic: Statistic,
                  ) -> Array:
    """
    Process one independent YX frame.

    The provided SMO instance is treated as read-only and may be shared across
    worker threads processing frames with the same spatial shape and SMO
    configuration.
    """
    frame_float, src_dtype = to_float32(job.frame)
    prepared = prepare_masked_input(frame_float, job.mask)
    corrected = run_smo(prepared, smo=smo, threshold=threshold, statistic=statistic)
    return finalize_output(corrected, src_dtype=src_dtype)


def process_batch(batch: ArrayBatch,
                  *,
                  sigma: float | tuple[float, ...],
                  size: int | tuple[int, ...],
                  threshold: float,
                  statistic: Statistic,
                  execution: ExecutionMode = "sequential",
                  max_workers: int | None = None,
                  ) -> list[Array]:
    """
    Process every frame job in one array batch.

    One SMO instance is created for the batch and reused for every frame.
    Since all jobs in an ArrayBatch share the same YX shape, the same SMO
    configuration is valid for the complete batch.

    Args:
        batch:
            Collection of independent YX frame jobs derived from one input
            array.
        sigma:
            Gaussian smoothing parameter used to construct SMO.
        size:
            Averaging-window size used to construct SMO.
        threshold:
            Background decision threshold passed to SMO.
        statistic:
            Statistic used to estimate the background intensity.
        execution:
            Execution strategy. ``"sequential"`` processes frames in the
            calling thread, while ``"thread"`` distributes frames across a
            thread pool.
        max_workers:
            Maximum number of worker threads. If None, ThreadPoolExecutor uses
            its default worker count. Ignored during sequential execution.

    Returns:
        Processed frames in the same order as ``batch.jobs``.
    """
    frame_shape = _get_frame_shape(batch)
    
    smo = build_smo(frame_shape, sigma=sigma, size=size)

    worker = partial(process_frame,
                     smo=smo,
                     threshold=threshold,
                     statistic=statistic,)

    if execution == "sequential" or len(batch.jobs) == 1:
        return [worker(job)
                for job in batch.jobs]
    
    if execution == "thread":
        with ThreadPoolExecutor(max_workers=max_workers,
                                thread_name_prefix="bg-sub",) as executor:
            return list(executor.map(worker,
                                     batch.jobs,))
    
    raise ValueError(f"Unsupported execution mode {execution!r}. Expected {get_args(ExecutionMode)}.")


def _get_frame_shape(batch: ArrayBatch,) -> tuple[int, int]:
    """
    Return the shared YX shape of the jobs in one array batch.
    """
    frame_shape = batch.jobs[0].frame.shape

    return (int(frame_shape[0]), int(frame_shape[1]),)