from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from bg_sub.models import ArrayBatch, FrameJob, InputBatch
from bg_sub.type_annot import Array, ArrayInput, BoolArray, MaskInput, MaskedArray


def build_input_batch(data: ArrayInput, mask: MaskInput | None = None,) -> InputBatch:
    """
    Build an executable input batch from raw arrays and optional masks.

    The input structure is normalized into one ArrayBatch per top-level array.
    Each array is then divided into independent YX FrameJob objects while
    retaining the information required to reconstruct the original public
    return structure.

    Args:
        data: One NumPy array or a sequence of NumPy arrays.
        mask: Optional boolean mask shared across arrays or one mask per array, to exclude pixels from background estimation. If None, saturated pixels in integer arrays are masked automatically.

    Returns:
        A normalized InputBatch ready for frame-level processing.
    """
    single, arrays = _normalize_arrays(data)
    masks = _normalize_masks(arrays, mask)

    batches = [
        _build_array_batch(array, array_mask)
        for array, array_mask in zip(arrays, masks, strict=True)
    ]

    return InputBatch(
        batches=batches,
        single=single,
    )


def to_float32(img: Array) -> tuple[Array, np.dtype]:
    """
    Convert the input array to float32 for processing and return the
    converted array along with the source dtype.
    """
    return np.asarray(img, dtype=np.float32), img.dtype


def _validate_array(array: Array) -> None:
    if array.ndim < 2:
        raise ValueError(f"Expected an array with at least 2 dimensions, got shape {array.shape}.")
    
    if array.size == 0:
        raise ValueError(f"Empty arrays are not supported, got shape {array.shape}.")
    
    if not (np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)):
        raise TypeError(f"Expected an integer or floating-point array, got dtype {array.dtype}.")


def _normalize_arrays(data: ArrayInput,) -> tuple[bool, list[Array]]:
    if isinstance(data, np.ndarray):
        arrays = [data]
        single = True
    elif isinstance(data, Sequence):
        arrays = list(data)
        single = False
    else:
        raise TypeError("data must be a numpy.ndarray or a sequence of arrays.")

    if not arrays:
        raise ValueError("Input sequence is empty.")

    for array in arrays:
        if not isinstance(array, np.ndarray):
            raise TypeError("All input items must be numpy.ndarray instances.")
        _validate_array(array)

    return single, arrays


def _normalize_masks(arrays: Sequence[Array], mask: MaskInput | None,) -> list[BoolArray | None]:
    if mask is None:
        masks: list[BoolArray | None] = [None] * len(arrays)
    elif isinstance(mask, np.ndarray):
        masks = [mask] * len(arrays)
    elif isinstance(mask, Sequence):
        masks = list(mask)
        if len(masks) != len(arrays):
            raise ValueError(f"Expected {len(arrays)} masks, got {len(masks)}.")
    else:
        raise TypeError("mask must be a numpy.ndarray, a sequence of arrays, or None.")

    return [
        _resolve_mask(array, one_mask)
        for array, one_mask in zip(arrays, masks, strict=True)
    ]


def _resolve_mask(array: Array, mask: BoolArray | None,) -> BoolArray | None:
    """
    Resolve the effective mask for one input array.

    This helper combines any user-provided mask with masks generated
    automatically from the image content.

    Automatic masking depends on the array dtype:

    - Integer arrays:
        Pixels equal to the maximum representable value of an intenger dtype are
        assumed to be saturated and are masked automatically.

    - Floating-point arrays:
        Non-finite values (NaN and ±Inf) are masked automatically to prevent
        them from influencing the background estimation.

    If both an explicit mask and an automatic mask are present, they are
    combined with a logical OR so that a pixel masked by either source remains
    excluded from processing.

    Returns:
        A boolean mask containing every pixel that should be ignored during
        background estimation, or None if no masking is required.
    """
    automatic_mask: BoolArray | None = None
    
    # Generate an automatic mask from the image content when appropriate.
    if np.issubdtype(array.dtype, np.integer):
        # Saturated integer pixels should not contribute to the background.
        potential_mask = np.asarray(array == np.iinfo(cast(Any, array.dtype)).max,
                                    dtype=bool,)
        if potential_mask.any():
            automatic_mask = potential_mask

    elif np.issubdtype(array.dtype, np.floating):
        # Ignore invalid floating-point values during background estimation.
        invalid = ~np.isfinite(array)
        if invalid.any():
            automatic_mask = np.asarray(invalid, dtype=bool)
    
    # No explicit mask: rely solely on the automatically detected mask.
    if mask is None:
        return automatic_mask

    if not isinstance(mask, np.ndarray):
        raise TypeError("All mask items must be numpy.ndarray instances.")

    if mask.shape != array.shape:
        raise ValueError(f"Mask shape {mask.shape} does not match array shape {array.shape}.")

    explicit_mask = np.asarray(mask, dtype=bool)

    # If no automatic mask exists, simply use the explicit one.
    if automatic_mask is None:
        return explicit_mask

    # Otherwise combine both sources of masking.
    return explicit_mask | automatic_mask


def _build_array_batch(array: Array, mask: BoolArray | None,) -> ArrayBatch:
    """
    Convert one input array into an executable batch of frame jobs.

    The background subtraction algorithm always operates on independent
    two-dimensional YX images. This helper therefore transforms an arbitrary
    N-dimensional array into a collection of singleton processing jobs while
    preserving enough information to reconstruct the original array later.

    The final two dimensions are always interpreted as the spatial YX plane.
    Every leading dimension is treated purely as batching and flattened into a
    single frame axis.

    Examples
    --------
    YX
        -> 1 FrameJob

    TYX
        -> T FrameJob objects

    CYX
        -> C FrameJob objects

    TCYX
        -> T * C FrameJob objects

    ABCYX
        -> A * B * C FrameJob objects

    If a mask is provided, it is flattened in the same way so that each
    FrameJob contains the matching image frame and mask.

    The returned ArrayBatch stores:
        - one FrameJob for every independent YX image;
        - the original array shape, allowing processed frames to be rebuilt
          into the original multidimensional structure after execution.
    """
    # Capture the YX dim of the array
    frame_shape = array.shape[-2:]
    # Flatten all leading dimensions into a single frame axis
    frames = array.reshape(-1, *frame_shape)

    if mask is None:
        jobs = [FrameJob(frame=frame) for frame in frames]
    else:
        mask_frames = mask.reshape(-1, *frame_shape)
        jobs = [
            FrameJob(frame=frame, mask=frame_mask)
            for frame, frame_mask in zip(frames, mask_frames, strict=True)
        ]

    return ArrayBatch(
        jobs=jobs,
        original_shape=tuple(array.shape),)


def prepare_masked_input(img_float: Array, mask: BoolArray | None) -> Array | MaskedArray:
    """
    Wrap the float32 image in a MaskedArray if a mask is provided.
    """
    if mask is None:
        return img_float

    return np.ma.MaskedArray(img_float, mask=mask)


def finalize_output(img: Array | MaskedArray, *, src_dtype: np.dtype) -> Array:
    """
    Convert SMO output to a standard ndarray, clip negatives to zero,
    and cast back to the source dtype.
    """
    if np.ma.isMaskedArray(img):
        masked = cast(MaskedArray, img)
        out = np.asarray(masked.filled(0), dtype=np.float32)
    else:
        out = np.asarray(img, dtype=np.float32)

    np.maximum(out, 0, out=out)

    if np.issubdtype(src_dtype, np.integer):
        info = np.iinfo(src_dtype)
        np.minimum(out, info.max, out=out)

    return out.astype(src_dtype, copy=False)