from __future__ import annotations

from collections.abc import Callable

import numpy as np
from smo import SMO

from bg_sub.type_annot import Array, MaskedArray, Statistic


def build_smo(shape: tuple[int, ...], *, sigma: float | tuple[float, ...] = 0.0, size: int | tuple[int, ...] = 7,) -> SMO:
    """
    Build an SMO instance for a specific array shape.
    """
    return SMO(shape=shape, sigma=sigma, size=size) # type: ignore[call-arg]


def run_smo(img: Array | MaskedArray, *, smo: SMO, threshold: float = 0.05, statistic: Statistic = np.median) -> Array | MaskedArray:
    """
    Run SMO background correction on one prepared image.
    """
    return smo.bg_corrected(img, threshold=threshold, statistic=statistic)