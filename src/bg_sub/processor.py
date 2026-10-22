"""Reusable single-plane processing for interactive callers."""

import numpy as np

from bg_sub.arrays import build_input_batch
from bg_sub.core import build_smo
from bg_sub.process import process_frame
from bg_sub.type_annot import Array, BoolArray, Statistic


class BackgroundSubtractor:
    """Reuse one configured SMO instance across independent YX images."""

    def __init__(self, shape: tuple[int, int], *, sigma: float = 0.0, size: int = 7) -> None:
        """Prepare the shape-dependent processor without estimating any background."""
        self.shape = shape
        self._smo = build_smo(shape, sigma=sigma, size=size)

    def process(self, image: Array, *, threshold: float = 0.05,
                statistic: Statistic = np.median, mask: BoolArray | None = None) -> Array:
        """Correct one plane as signed float32 using the batch API's masking rules."""
        if image.ndim != 2 or image.shape != self.shape:
            raise ValueError(f"Expected one YX image of shape {self.shape}, got {image.shape}.")
        batch = build_input_batch(image, mask=mask).batches[0]
        return process_frame(batch.jobs[0], smo=self._smo, threshold=threshold, statistic=statistic)
