from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bg_sub.type_annot import Array, BoolArray


@dataclass(frozen=True, slots=True)
class FrameJob:
    """
    One independent two-dimensional background-subtraction task.

    A job contains a single YX image frame and its optional matching mask.
    It is the smallest executable unit in the background-subtraction pipeline
    and can later be processed sequentially, in a thread, or in a worker
    process without knowing anything about the original input structure.
    """
    frame: Array
    mask: BoolArray | None = None


@dataclass(frozen=True, slots=True)
class ArrayBatch:
    """
    Collection of frame jobs derived from one input array.

    All leading dimensions of the source array are flattened into independent
    YX frame jobs. The original shape is retained so that processed frames can
    be reconstructed into the same multidimensional array structure.
    """
    jobs: list[FrameJob]
    original_shape: tuple[int, ...]

    def rebuild(self, frames: Sequence[Array]) -> Array:
        return np.stack(frames, axis=0).reshape(self.original_shape)


@dataclass(frozen=True, slots=True)
class InputBatch:
    """
    Normalized representation of the complete public input.

    An InputBatch contains one ArrayBatch for each top-level input array and
    records whether the user supplied a single ndarray or a sequence. This
    allows processed arrays to be returned using the same outer structure as
    the original call.
    """
    batches: list[ArrayBatch]
    single: bool

    def rebuild(self, outputs: Sequence[Sequence[Array]],) -> Array | list[Array]:
        arrays = [
            batch.rebuild(frames)
            for batch, frames in zip(self.batches, outputs, strict=True)
        ]

        return arrays[0] if self.single else arrays
