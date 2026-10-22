from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import numpy as np

from bg_sub.type_annot import Array, ExecutionMode, MaskInput, Statistic
from bg_sub.arrays import build_input_batch
from bg_sub.process import process_batch



@overload
def bg_sub(data: Array,
           *, 
           sigma: float | tuple[float, ...] = 0.0, 
           size: int | tuple[int, ...] = 7, 
           threshold: float = 0.05, 
           statistic: Statistic = np.median, 
           mask: MaskInput | None = None,
           execution: ExecutionMode = "thread",
           max_workers: int | None = None,
           ) -> Array: 
    ...

@overload
def bg_sub(data: Sequence[Array],
           *,
           sigma: float | tuple[float, ...] = 0.0,
           size: int | tuple[int, ...] = 7,
           threshold: float = 0.05,
           statistic: Statistic = np.median,
           mask: MaskInput | None = None,
           execution: ExecutionMode = "thread",
           max_workers: int | None = None,
           ) -> list[Array]:
    ...


def bg_sub(data: Array | Sequence[Array], 
           *, 
           sigma: float | tuple[float, ...] = 0.0, 
           size: int | tuple[int, ...] = 7, 
           threshold: float = 0.05, 
           statistic: Statistic = np.median, 
           mask: MaskInput | None = None,
           execution: ExecutionMode = "thread",
           max_workers: int | None = None,
           ) -> Array | list[Array]:
    """
    Apply SMO background subtraction to one array or a batch of arrays.

    Parameters
    ----------
    data
        One numpy array or a sequence of numpy arrays.
    sigma
        Gaussian smoothing parameter passed to SMO.
    size
        Window size parameter passed to SMO.
    threshold
        Background decision threshold passed to SMO.
    statistic
        Statistic used by SMO to estimate background, typically np.median.
    mask
        Optional boolean mask to exclude pixels from background estimation. Can be:
        - one mask for a single array,
        - one shared mask for all arrays in a batch,
        - or one mask per array in a batch.

        If mask is None and the source dtype is integer, saturated pixels
        equal to the dtype maximum are masked automatically.

    Returns
    -------
    numpy.ndarray or list[numpy.ndarray]
        Background-subtracted float32 array(s), preserving negative and
        fractional corrected values. Masked pixels are returned as zero.

    Notes
    -----
    - Computation is performed internally in float32.
    - Output is always float32; negative values are retained.
    - The final two dimensions of each input array are interpreted as YX and
      all leading dimensions are flattened internally into frame batches.
    """
    input_batch = build_input_batch(data, mask=mask)

    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be at least 1, got {max_workers}.")
    
    outputs = [
        process_batch(
            batch,
            sigma=sigma,
            size=size,
            threshold=threshold,
            statistic=statistic,
            execution=execution,
            max_workers=max_workers,
        )
        for batch in input_batch.batches
    ]

    return input_batch.rebuild(outputs)



if __name__ == "__main__":
    from pathlib import Path
    from tifffile import imread, imwrite
    import time
    
    t0 = time.time()
    path = Path("/media/ben/Analysis/Python/Images/nd2/Run2/c2z25t23v1_nd2_s1/test_output.tif")
    array = imread(path)
    print(f"{array.shape=}, {array.dtype=}")
    
    corrected = bg_sub(array, sigma=0.0, size=7, threshold=0.05, statistic=np.median, execution="thread",)
    if isinstance(corrected, np.ndarray):
        print(f"{corrected.shape=}, {corrected.dtype=}")
    else:
        print(f"{len(corrected)=}, {corrected[0].shape=}, {corrected[0].dtype=}")
    new_path = path.with_name(path.stem + "_bg_sub" + path.suffix)
    imwrite(new_path, corrected)
    print(f"Saved background-subtracted in {time.time() - t0:.2f} seconds.")