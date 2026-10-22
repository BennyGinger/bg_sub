from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from bg_sub.arrays import (
    build_input_batch,
    finalize_output,
    prepare_masked_input,
    to_float32,
)
from bg_sub.type_annot import MaskInput


def test_build_input_batch_preserves_single_or_sequence_input() -> None:
    arr = np.array([1, 2, 3])
    arr_list = [np.array([1]), np.array([2])]
    arr_tuple = (np.array([1]), np.array([2]))
    assert build_input_batch(arr.reshape(1, 3)).single is True
    assert build_input_batch([item.reshape(1, 1) for item in arr_list]).single is False
    assert build_input_batch(tuple(item.reshape(1, 1) for item in arr_tuple)).single is False


def test_normalize_array_converts_dtype_and_preserves_shape(img_u16: np.ndarray) -> None:
    norm = to_float32(img_u16)
    assert norm.dtype == np.float32
    assert norm.shape == img_u16.shape
    assert np.allclose(np.asarray(norm), img_u16.astype(np.float32))


def test_normalize_array_rejects_non_ndarray() -> None:
    with pytest.raises(TypeError):
        build_input_batch([1, 2, 3])  # type: ignore[list-item]


def test_validate_array_sequence_rejects_empty() -> None:
    with pytest.raises(ValueError):
        build_input_batch([])


def test_validate_array_sequence_rejects_non_array_items(img_u16: np.ndarray) -> None:
    with pytest.raises(TypeError):
        build_input_batch([img_u16, "not-an-array"])  # type: ignore[list-item]


def test_build_input_batch_returns_one_batch_per_array(img_u16: np.ndarray) -> None:
    data = (img_u16, img_u16.copy())
    result = build_input_batch(data)
    assert len(result.batches) == 2
    assert all(batch.original_shape == img_u16.shape for batch in result.batches)


def test_build_input_batch_accepts_independent_array_shapes() -> None:
    arrays = [np.ones((2, 3)), np.ones((3, 2))]
    result = build_input_batch(arrays)
    assert [batch.original_shape for batch in result.batches] == [
        array.shape for array in arrays]


def test_resolve_batch_masks_none_integer_autosaturation_single_pixel(img_u16: np.ndarray) -> None:
    mask = build_input_batch(img_u16).batches[0].jobs[0].mask
    assert mask is not None
    expected = img_u16 == np.iinfo(np.uint16).max
    np.testing.assert_array_equal(mask, expected)
    assert int(np.count_nonzero(mask)) == 1


def test_resolve_batch_masks_none_float_returns_none(img_float: np.ndarray) -> None:
    assert build_input_batch(img_float).batches[0].jobs[0].mask is None


def test_resolve_batch_masks_shared_mask_applies_to_all_and_casts_to_bool(
    img_batch_same_shape: list[np.ndarray],
) -> None:
    shared_mask_int = np.array(
        [
            [0, 1, 0],
            [2, 0, 0],
        ],
        dtype=np.uint8,
    )

    batches = build_input_batch(
        img_batch_same_shape, mask=cast(MaskInput, shared_mask_int)).batches
    expected = shared_mask_int.astype(bool)

    assert len(batches) == len(img_batch_same_shape)
    for batch in batches:
        mask = batch.jobs[0].mask
        assert mask is not None
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask, expected)


def test_resolve_batch_masks_one_mask_per_array(
    img_batch_same_shape: list[np.ndarray],
    mask_list: list[np.ndarray],
) -> None:
    batches = build_input_batch(img_batch_same_shape, mask=mask_list).batches
    assert len(batches) == 2
    for batch, expected in zip(batches, mask_list, strict=True):
        mask = batch.jobs[0].mask
        assert mask is not None
        np.testing.assert_array_equal(mask, expected)


def test_resolve_batch_masks_raises_on_wrong_mask_length(img_batch_same_shape: list[np.ndarray]) -> None:
    with pytest.raises(ValueError):
        build_input_batch(img_batch_same_shape, mask=[np.zeros((2, 3), dtype=bool)])


def test_resolve_batch_masks_raises_on_wrong_mask_shape(img_u16: np.ndarray) -> None:
    wrong_shape_mask = np.zeros((3, 2), dtype=bool)
    with pytest.raises(ValueError):
        build_input_batch(img_u16, mask=wrong_shape_mask)


def test_resolve_batch_masks_raises_on_non_array_mask(img_u16: np.ndarray) -> None:
    with pytest.raises(TypeError):
        build_input_batch([img_u16], mask=["bad-mask"])  # type: ignore[list-item]


def test_resolve_batch_masks_non_contiguous_view_autosaturation() -> None:
    base = np.arange(16, dtype=np.uint16).reshape(4, 4)
    view = base[:, ::2]
    view[1, 1] = np.iinfo(np.uint16).max
    assert view.flags.c_contiguous is False

    mask = build_input_batch(view).batches[0].jobs[0].mask
    expected = view == np.iinfo(np.uint16).max
    assert mask is not None
    np.testing.assert_array_equal(mask, expected)


def test_prepare_masked_input_returns_plain_ndarray_when_mask_none(img_float: np.ndarray) -> None:
    out = prepare_masked_input(img_float, mask=None)
    assert isinstance(out, np.ndarray)
    assert not np.ma.isMaskedArray(out)
    assert out is img_float


def test_prepare_masked_input_returns_masked_array_with_mask_attached(
    img_float: np.ndarray,
    mask_bool: np.ndarray,
) -> None:
    out = prepare_masked_input(img_float, mask=mask_bool)
    assert isinstance(out, np.ma.MaskedArray)
    np.testing.assert_array_equal(out.mask, mask_bool)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_finalize_output_preserves_signed_values_as_float32(dtype) -> None:
    """Keep negative values and avoid integer clipping or truncation."""
    image = np.array([-5, 10, 30000], dtype=dtype)
    output = finalize_output(image)
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, [-5, 10, 30000])


def test_finalize_output_preserves_fractions_and_values_above_integer_range() -> None:
    """Retain weak fractional residuals and large valid fluorescence values."""
    output = finalize_output(np.array([-3.5, 2.25, 1e9], dtype=np.float64))
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, np.array([-3.5, 2.25, 1e9], dtype=np.float32))


def test_finalize_output_masked_array_fills_masked_with_zero() -> None:
    """Keep existing mask handling while preserving unmasked negative residuals."""
    image = np.ma.MaskedArray(data=[-1.0, -5.0, 9.0], mask=[True, False, True])
    output = finalize_output(image)
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, [0, -5, 0])
