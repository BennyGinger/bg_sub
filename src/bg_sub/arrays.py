from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from bg_sub.type_annot import Array, BoolArray, MaskInput, MaskedArray


def is_array_sequence(data: object) -> bool:
    """
    Return True if data is a non-array sequence of arrays.

    A numpy array itself is not considered a sequence input here.
    """
    return isinstance(data, Sequence) and not isinstance(data, np.ndarray)


def normalize_array(img: Array) -> tuple[Array, np.dtype]:
    """
    Convert the input array to float32 for processing and return the
    converted array along with the source dtype.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected a numpy.ndarray, got {type(img).__name__}.")

    src_dtype = img.dtype
    img_float = np.asarray(img, dtype=np.float32)
    return img_float, src_dtype


def validate_array_sequence(data: Sequence[Array]) -> list[Array]:
    """
    Validate and normalize a sequence of arrays into a list.

    Raises:
        ValueError: If the sequence is empty.
        TypeError: If any element is not a numpy array.
    """
    arrays = list(data)
    if not arrays:
        raise ValueError("Input sequence is empty.")

    for i, arr in enumerate(arrays):
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"All items must be numpy.ndarray instances. Item at index {i} is {type(arr).__name__}.")

    return arrays


def validate_same_shape(arrays: Sequence[Array]) -> tuple[int, ...]:
    """
    Ensure all arrays share the same shape and return that reference shape.
    """
    ref_shape = arrays[0].shape
    for i, arr in enumerate(arrays[1:], start=1):
        if arr.shape != ref_shape:
            raise ValueError(f"All arrays in a batch must share the same shape. Item at index 0 has shape {ref_shape}, item at index {i} has shape {arr.shape}.")
    return ref_shape


def resolve_batch_masks(arrays: Sequence[Array], mask: MaskInput | None) -> list[BoolArray | None]:
    """
    Resolve masks for a sequence of arrays.

    Accepted forms:
        - None
        - one mask shared across all arrays
        - one mask per array
    """
    def resolve_for_one(arr: Array, one_mask: BoolArray | None = None) -> BoolArray | None:
        if one_mask is not None:
            if not isinstance(one_mask, np.ndarray):
                raise TypeError(f"Mask must be a numpy.ndarray, got {type(one_mask).__name__}.")
            if one_mask.shape != arr.shape:
                raise ValueError(f"Mask shape {one_mask.shape} does not match image shape {arr.shape}.")
            return np.asarray(one_mask, dtype=bool)

        if np.issubdtype(arr.dtype, np.integer):
            max_val = np.iinfo(cast(Any, arr.dtype)).max
            auto_mask = arr == max_val
            return np.asarray(auto_mask, dtype=bool)

        return None

    if mask is None:
        return [resolve_for_one(arr) for arr in arrays]

    if isinstance(mask, np.ndarray):
        return [resolve_for_one(arr, one_mask=mask) for arr in arrays]

    masks = list(mask)
    if len(masks) != len(arrays):
        raise ValueError(f"Mask sequence length ({len(masks)}) does not match number of arrays ({len(arrays)}).")

    return [resolve_for_one(arr, one_mask=m) for arr, m in zip(arrays, masks, strict=True)]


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
        out = np.asarray(img.filled(0), dtype=np.float32)
    else:
        out = np.asarray(img, dtype=np.float32)

    np.maximum(out, 0, out=out)

    if np.issubdtype(src_dtype, np.integer):
        info = np.iinfo(src_dtype)
        np.minimum(out, info.max, out=out)

    return out.astype(src_dtype, copy=False)