from __future__ import annotations

import numpy as np
import pytest

from bg_sub.api import bg_sub


def test_bg_sub_single_array_returns_single_ndarray(img_u16: np.ndarray) -> None:
    out = bg_sub(img_u16, sigma=0.0, size=3)
    assert isinstance(out, np.ndarray)
    assert out.shape == img_u16.shape
    assert out.dtype == img_u16.dtype


def test_bg_sub_single_array_default_call_works(img_u16: np.ndarray) -> None:
    out = bg_sub(img_u16)
    assert isinstance(out, np.ndarray)
    assert out.shape == img_u16.shape
    assert out.dtype == img_u16.dtype


def test_bg_sub_single_array_with_explicit_mask_works(img_u16: np.ndarray, mask_bool: np.ndarray) -> None:
    out = bg_sub(img_u16, sigma=0.0, size=3, mask=mask_bool)
    assert isinstance(out, np.ndarray)
    assert out.shape == img_u16.shape
    assert out.dtype == img_u16.dtype


def test_bg_sub_single_array_mask_sequence_raises_type_error(img_u16: np.ndarray, mask_list: list[np.ndarray]) -> None:
    with pytest.raises(ValueError):
        bg_sub(img_u16, sigma=0.0, size=3, mask=mask_list)


def test_bg_sub_batch_returns_list_same_length_and_preserves_shapes_dtypes(img_batch_same_shape: list[np.ndarray]) -> None:
    out = bg_sub(img_batch_same_shape, sigma=0.0, size=3)
    assert isinstance(out, list)
    assert len(out) == len(img_batch_same_shape)
    for in_arr, out_arr in zip(img_batch_same_shape, out, strict=True):
        assert isinstance(out_arr, np.ndarray)
        assert out_arr.shape == in_arr.shape
        assert out_arr.dtype == in_arr.dtype


def test_bg_sub_batch_mixed_shapes_raise_value_error(img_batch_mixed_shape: list[np.ndarray]) -> None:
    with pytest.raises(ValueError):
        bg_sub(img_batch_mixed_shape, sigma=0.0, size=3)


def test_bg_sub_empty_batch_raises_value_error() -> None:
    with pytest.raises(ValueError):
        bg_sub([], sigma=0.0, size=3)


def test_bg_sub_bad_item_in_batch_raises_type_error(img_u16: np.ndarray) -> None:
    with pytest.raises(TypeError):
        bg_sub([img_u16, "bad-item"], sigma=0.0, size=3)  # type: ignore[list-item]


def test_bg_sub_mask_none_works_for_single_and_batch(img_u16: np.ndarray, img_batch_same_shape: list[np.ndarray]) -> None:
    single_out = bg_sub(img_u16, sigma=0.0, size=3, mask=None)
    batch_out = bg_sub(img_batch_same_shape, sigma=0.0, size=3, mask=None)

    assert isinstance(single_out, np.ndarray)
    assert single_out.shape == img_u16.shape

    assert isinstance(batch_out, list)
    assert len(batch_out) == len(img_batch_same_shape)


def test_bg_sub_batch_shared_mask_works(img_batch_same_shape: list[np.ndarray], mask_bool: np.ndarray) -> None:
    out = bg_sub(img_batch_same_shape, sigma=0.0, size=3, mask=mask_bool)
    assert isinstance(out, list)
    assert len(out) == len(img_batch_same_shape)


def test_bg_sub_batch_per_array_masks_work(img_batch_same_shape: list[np.ndarray], mask_list: list[np.ndarray]) -> None:
    out = bg_sub(img_batch_same_shape, sigma=0.0, size=3, mask=mask_list)
    assert isinstance(out, list)
    assert len(out) == len(mask_list)


def test_bg_sub_batch_wrong_mask_sequence_length_raises(img_batch_same_shape: list[np.ndarray], mask_bool: np.ndarray) -> None:
    with pytest.raises(ValueError):
        bg_sub(img_batch_same_shape, sigma=0.0, size=3, mask=[mask_bool])


def test_bg_sub_batch_wrong_mask_shape_raises(img_batch_same_shape: list[np.ndarray]) -> None:
    wrong_shape = np.zeros((3, 2), dtype=bool)
    with pytest.raises(ValueError):
        bg_sub(img_batch_same_shape, sigma=0.0, size=3, mask=wrong_shape)


def test_bg_sub_scalar_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        bg_sub(42)  # type: ignore[arg-type]


def test_bg_sub_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        bg_sub("abc")  # type: ignore[arg-type]


def test_bg_sub_list_of_python_lists_raises_type_error() -> None:
    with pytest.raises(TypeError):
        bg_sub([[1, 2], [3, 4]])  # type: ignore[arg-type]


def test_bg_sub_tuple_mixed_valid_invalid_items_raises_type_error(img_u16: np.ndarray) -> None:
    with pytest.raises(TypeError):
        bg_sub((img_u16, [1, 2, 3]), sigma=0.0, size=3)  # type: ignore[arg-type]


def test_bg_sub_integer_image_with_one_saturated_pixel_runs(img_u16: np.ndarray) -> None:
    out = bg_sub(img_u16, sigma=0.0, size=3)
    assert isinstance(out, np.ndarray)
    assert out.shape == img_u16.shape
    assert out.dtype == np.uint16


def test_bg_sub_float_image_runs_without_integer_auto_mask_path(img_float: np.ndarray) -> None:
    out = bg_sub(img_float, sigma=0.0, size=3)
    assert isinstance(out, np.ndarray)
    assert out.shape == img_float.shape
    assert out.dtype == img_float.dtype


def test_bg_sub_3d_stack_input_runs_as_single_array(img_u16: np.ndarray) -> None:
    stack = np.stack([img_u16, img_u16], axis=0)
    out = bg_sub(stack, sigma=0.0, size=3)
    assert isinstance(out, np.ndarray)
    assert out.shape == stack.shape
    assert out.dtype == stack.dtype


def test_bg_sub_list_of_2d_frames_runs_as_batch(img_u16: np.ndarray) -> None:
    frames = [img_u16.copy(), img_u16.copy()]
    out = bg_sub(frames, sigma=0.0, size=3)
    assert isinstance(out, list)
    assert len(out) == 2
    assert all(arr.shape == img_u16.shape for arr in out)


def test_bg_sub_stack_and_list_of_frames_both_run_without_asserting_equality(img_u16: np.ndarray) -> None:
    stack = np.stack([img_u16, img_u16], axis=0)
    frames = [stack[i] for i in range(stack.shape[0])]

    out_stack = bg_sub(stack, sigma=0.0, size=3)
    out_frames = bg_sub(frames, sigma=0.0, size=3)

    assert isinstance(out_stack, np.ndarray)
    assert isinstance(out_frames, list)
    assert out_stack.shape == stack.shape
    assert len(out_frames) == len(frames)

@pytest.mark.parametrize(
    "shape",
    [
        (64, 64),
        (5, 64, 64),
        (3, 5, 64, 64),
    ],
)
def test_threaded_matches_sequential(
    shape: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(12345)
    array = rng.integers(
        0,
        4000,
        size=shape,
        dtype=np.uint16,
    )

    sequential = bg_sub(
        array,
        execution="sequential",
    )

    threaded = bg_sub(
        array,
        execution="thread",
        max_workers=4,
    )

    np.testing.assert_array_equal(
        threaded,
        sequential,
    )

def test_threaded_matches_sequential_with_mask() -> None:
    rng = np.random.default_rng(12345)

    array = rng.integers(
        0,
        4000,
        size=(8, 64, 64),
        dtype=np.uint16,
    )

    mask = np.zeros_like(array, dtype=bool)
    mask[:, :5, :5] = True

    sequential = bg_sub(
        array,
        mask=mask,
        execution="sequential",
    )

    threaded = bg_sub(
        array,
        mask=mask,
        execution="thread",
        max_workers=4,
    )

    np.testing.assert_array_equal(
        threaded,
        sequential,
    )
    
def test_invalid_execution_mode_raises() -> None:
    array = np.ones((2, 64, 64), dtype=np.uint16)

    with pytest.raises(
        ValueError,
        match="Unsupported execution mode",
    ):
        bg_sub(
            array,
            execution="invalid",  # type: ignore[arg-type]
        )
