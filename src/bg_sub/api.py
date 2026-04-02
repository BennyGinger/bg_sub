from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from bg_sub.type_annot import Array, ArrayInput, MaskInput, Statistic
from bg_sub.arrays import finalize_output, is_array_sequence, normalize_array, prepare_masked_input, resolve_batch_masks, validate_array_sequence, validate_same_shape
from bg_sub.core import build_smo, run_smo


def bg_sub(data: ArrayInput, *, sigma: float | tuple[float, ...] = 0.0, size: int | tuple[int, ...] = 7, threshold: float = 0.05, statistic: Statistic = np.median, mask: MaskInput | None = None) -> Array | list[Array]:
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
        Optional boolean mask, either:
        - one mask for a single array,
        - one shared mask for all arrays in a batch,
        - or one mask per array in a batch.

        If mask is None and the source dtype is integer, saturated pixels
        equal to the dtype maximum are masked automatically.

    Returns
    -------
    numpy.ndarray or list[numpy.ndarray]
        Background-subtracted array(s), clipped to zero and cast back to the
        source dtype.

    Notes
    -----
    - Computation is performed internally in float32.
    - Negative values are clipped to zero before returning.
    - In batch mode, all arrays must share the same shape because one SMO
      instance is reused internally.
    """
    if isinstance(data, np.ndarray):
        single_input = True
        arrays = [data]
    elif is_array_sequence(data):
        single_input = False
        arrays = validate_array_sequence(data)
    else:
        raise TypeError("data must be a numpy.ndarray or a sequence of numpy.ndarray.")

    if single_input and isinstance(mask, Sequence) and not isinstance(mask, np.ndarray):
        raise TypeError("For single-array input, mask must be one array or None.")

    ref_shape = validate_same_shape(arrays)
    resolved_masks = resolve_batch_masks(arrays, mask)
    smo = build_smo(ref_shape, sigma=sigma, size=size)

    outputs: list[Array] = []
    for img, resolved_mask in zip(arrays, resolved_masks, strict=True):
        img_float, src_dtype = normalize_array(img)
        prepared = prepare_masked_input(img_float, resolved_mask)
        corrected = run_smo(prepared, smo=smo, threshold=threshold, statistic=statistic)
        outputs.append(finalize_output(corrected, src_dtype=src_dtype))

    if single_input:
        return outputs[0]

    return outputs





# Manual testing code - not intended for production use
if __name__ == "__main__":
    from tifffile import imread, imwrite
    from pathlib import Path
    from time import time
    
    input_path = Path("/media/ben/Analysis/Python/Images/nd2/Run2_test/control/c2z25t23v1_nd2_s1/fits_array.tif")
    img = imread(input_path)
    print(f"Input shape: {img.shape}, dtype: {img.dtype}")
    
    output_path = input_path.with_name(input_path.stem + "_corrected.tif")
    
    range_len = 2
    stat = np.median
    
    arrays = [img[:,i] for i in range(img.shape[1])]
    print(f"Split into {len(arrays)} arrays, each with shape {arrays[0].shape} and dtype {arrays[0].dtype}.")
    print("------ Starting background subtraction with stack --------")
    t0 = time()
    # stacked = np.zeros_like(img, shape=img.shape, dtype=img.dtype)
    for _ in range(range_len):
        corrected = bg_sub(arrays, sigma=0.0, size=7, threshold=0.05, statistic=stat)
        stacked = np.moveaxis(np.stack(list(corrected)),0,1)
    print(f"Stacked corrected arrays into shape {stacked.shape} with dtype {stacked.dtype}.") # type: ignore[union-attr]
    print(f"Background subtraction completed in {time() - t0:.2f} seconds for stack")
    green = arrays[0]
    red = arrays[1]
    frames_green = [green[i] for i in range(green.shape[0])]
    frames_red = [red[i] for i in range(red.shape[0])]
    # imwrite(output_path, stacked, shape=stacked.shape)
    
    print("------ Starting background subtraction with frames separate channels --------")
    t0 = time()
    for _ in range(range_len):
        corrected_green = bg_sub(frames_green, sigma=0.0, size=7, threshold=0.05, statistic=stat)
        corrected_red = bg_sub(frames_red, sigma=0.0, size=7, threshold=0.05, statistic=stat)
        stacked = np.moveaxis(np.stack([list(corrected_green),list(corrected_red)]),0,1)
    print(f"Stacked corrected frames into shape {stacked.shape} with dtype {stacked.dtype}.") # type: ignore[union-attr]
    print(f"Background subtraction completed in {time() - t0:.2f} seconds for frames")
    frames = frames_green + frames_red
    # imwrite(output_path, stacked, shape=stacked.shape)
    
    print("------ Starting background subtraction with frames all channels --------")
    t0 = time()
    for _ in range(range_len):
        corrected_frames = bg_sub(frames, sigma=0.0, size=7, threshold=0.05, statistic=stat)
        list_len = len(frames)
        coor_green = corrected_frames[:list_len//2]
        coor_red = corrected_frames[list_len//2:]
        coor_all = [coor_green, coor_red]
        stacked = np.moveaxis(np.stack(coor_all),0,1)
    print(f"Stacked corrected frames into shape {stacked.shape} with dtype {stacked.dtype}.") # type: ignore[union-attr]
    print(f"Background subtraction completed in {time() - t0:.2f} seconds for frames all channels")
    imwrite(output_path, stacked, shape=stacked.shape) # type: ignore[call-arg]