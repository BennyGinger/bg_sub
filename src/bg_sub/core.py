from __future__ import annotations

import numpy as np
from smo import SMO

from bg_sub.type_annot import Array, MaskedArray, Statistic


def build_smo(shape: tuple[int, ...], *, sigma: float | tuple[float, ...] = 0.0,
              size: int | tuple[int, ...] = 7) -> SMO:
    """Build SMO while rejecting degenerate reference histograms explicitly."""
    windows = size if isinstance(size, tuple) else (size,)
    if all(window == 1 for window in windows):
        raise ValueError("SMO needs a window size of at least 2 pixels; size 1 cannot distinguish "
                         "background from foreground. Try size 3 or larger.")
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            return SMO(shape=shape, sigma=sigma, size=size) # type: ignore[call-arg]
    except FloatingPointError as error:
        raise ValueError("SMO could not build a valid background reference histogram with these "
                         "settings. Try a different window size or a smaller sigma.") from error


def run_smo(img: Array | MaskedArray, *, smo: SMO, threshold: float = 0.05, statistic: Statistic = np.median) -> Array | MaskedArray:
    """
    Run SMO background correction on one prepared image.
    """
    return smo.bg_corrected(img, threshold=threshold, statistic=statistic)
