from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from bg_sub.arrays import finalize_output, is_array_sequence, normalize_array, prepare_masked_input, resolve_batch_masks, validate_array_sequence, validate_same_shape
from bg_sub.type_annot import MaskInput


def test_is_array_sequence_detection_behaviors() -> None:
    arr = np.array([1, 2, 3])
    assert is_array_sequence(arr) is False

    arr_list = [np.array([1]), np.array([2])]
    arr_tuple = (np.array([1]), np.array([2]))
    assert is_array_sequence(arr_list) is True
    assert is_array_sequence(arr_tuple) is True

    # Strings are Sequence, so this helper currently treats them as sequence input.
    assert is_array_sequence("abc") is True
    assert is_array_sequence(42) is False
    assert is_array_sequence((x for x in [1, 2, 3])) is False


def test_normalize_array_converts_dtype_and_preserves_shape_and_metadata(img_u16: np.ndarray) -> None:
    norm, src_dtype = normalize_array(img_u16)
    assert norm.dtype == np.float32
    assert src_dtype == img_u16.dtype
    assert norm.shape == img_u16.shape
    assert np.allclose(np.asarray(norm), img_u16.astype(np.float32))


def test_normalize_array_rejects_non_ndarray() -> None:
    with pytest.raises(TypeError):
        normalize_array([1, 2, 3])  # type: ignore[arg-type]


def test_validate_array_sequence_rejects_empty() -> None:
    with pytest.raises(ValueError):
        validate_array_sequence([])


def test_validate_array_sequence_rejects_non_array_items(img_u16: np.ndarray) -> None:
    with pytest.raises(TypeError):
        validate_array_sequence([img_u16, "not-an-array"])  # type: ignore[list-item]


def test_validate_array_sequence_returns_list_for_valid_sequence(img_u16: np.ndarray) -> None:
    data = (img_u16, img_u16.copy())
    out = validate_array_sequence(data)
    assert isinstance(out, list)
    assert len(out) == 2
    assert all(isinstance(x, np.ndarray) for x in out)


def test_validate_same_shape_passes_and_returns_reference_shape(img_batch_same_shape: list[np.ndarray]) -> None:
    ref_shape = validate_same_shape(img_batch_same_shape)
    assert ref_shape == img_batch_same_shape[0].shape


def test_validate_same_shape_raises_on_first_mismatch(img_batch_mixed_shape: list[np.ndarray]) -> None:
    with pytest.raises(ValueError):
        validate_same_shape(img_batch_mixed_shape)


def test_validate_same_shape_singleton_batch() -> None:
    arr = np.zeros((2, 2), dtype=np.uint8)
    assert validate_same_shape([arr]) == (2, 2)


def test_resolve_batch_masks_none_integer_autosaturation_single_pixel(img_u16: np.ndarray) -> None:
    masks = resolve_batch_masks([img_u16], mask=None)
    assert len(masks) == 1
    assert masks[0] is not None
    expected = img_u16 == np.iinfo(np.uint16).max
    np.testing.assert_array_equal(masks[0], expected)
    assert int(np.count_nonzero(masks[0])) == 1


def test_resolve_batch_masks_none_float_returns_none(img_float: np.ndarray) -> None:
    masks = resolve_batch_masks([img_float], mask=None)
    assert masks == [None]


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

    masks = resolve_batch_masks(img_batch_same_shape, mask=cast(MaskInput, shared_mask_int))
    expected = shared_mask_int.astype(bool)

    assert len(masks) == len(img_batch_same_shape)
    for m in masks:
        assert m is not None
        assert m.dtype == bool
        np.testing.assert_array_equal(m, expected)


def test_resolve_batch_masks_one_mask_per_array(
    img_batch_same_shape: list[np.ndarray],
    mask_list: list[np.ndarray],
) -> None:
    masks = resolve_batch_masks(img_batch_same_shape, mask=mask_list)
    assert len(masks) == 2
    np.testing.assert_array_equal(masks[0], mask_list[0])
    np.testing.assert_array_equal(masks[1], mask_list[1])


def test_resolve_batch_masks_raises_on_wrong_mask_length(img_batch_same_shape: list[np.ndarray]) -> None:
    with pytest.raises(ValueError):
        resolve_batch_masks(img_batch_same_shape, mask=[np.zeros((2, 3), dtype=bool)])


def test_resolve_batch_masks_raises_on_wrong_mask_shape(img_u16: np.ndarray) -> None:
    wrong_shape_mask = np.zeros((3, 2), dtype=bool)
    with pytest.raises(ValueError):
        resolve_batch_masks([img_u16], mask=wrong_shape_mask)


def test_resolve_batch_masks_raises_on_non_array_mask(img_u16: np.ndarray) -> None:
    with pytest.raises(TypeError):
        resolve_batch_masks([img_u16], mask=["bad-mask"])  # type: ignore[list-item]


def test_resolve_batch_masks_non_contiguous_view_autosaturation() -> None:
    base = np.arange(16, dtype=np.uint16).reshape(4, 4)
    view = base[:, ::2]
    view[1, 1] = np.iinfo(np.uint16).max
    assert view.flags.c_contiguous is False

    masks = resolve_batch_masks([view], mask=None)
    expected = view == np.iinfo(np.uint16).max
    np.testing.assert_array_equal(masks[0], expected)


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
    assert np.ma.isMaskedArray(out)
    np.testing.assert_array_equal(out.mask, mask_bool)


def test_finalize_output_integer_path_clips_negatives_and_caps_max() -> None:
    img = np.array([-5.0, 10.0, 1e9], dtype=np.float32)
    out = finalize_output(img, src_dtype=np.dtype(np.uint16))
    expected = np.array([0, 10, 65535], dtype=np.uint16)
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, expected)


def test_finalize_output_masked_array_fills_masked_with_zero() -> None:
    img = np.ma.MaskedArray(
        data=np.array([-1.0, 5.0, 9.0], dtype=np.float32),
        mask=np.array([True, False, True], dtype=bool),
    )

    out = finalize_output(img, src_dtype=np.dtype(np.float32))
    expected = np.array([0.0, 5.0, 0.0], dtype=np.float32)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, expected)


def test_finalize_output_float_path_clips_negatives_without_integer_cap() -> None:
    img = np.array([-3.5, 2.25, 1e9], dtype=np.float32)
    out = finalize_output(img, src_dtype=np.dtype(np.float32))
    expected = np.array([0.0, 2.25, 1e9], dtype=np.float32)
    assert out.dtype == np.float32
    assert np.allclose(np.asarray(out), expected)


def test_finalize_output_signed_integer_path() -> None:
    img = np.array([-5.0, 10.0, 1e9], dtype=np.float32)
    out = finalize_output(img, src_dtype=np.dtype(np.int16))
    expected = np.array([0, 10, 32767], dtype=np.int16)
    assert out.dtype == np.int16
    np.testing.assert_array_equal(out, expected)
