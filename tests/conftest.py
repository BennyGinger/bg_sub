from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def img_u16() -> np.ndarray:
    return np.array(
        [
            [10, 65535, 30],
            [40, 50, 60],
        ],
        dtype=np.uint16,
    )


@pytest.fixture
def img_float() -> np.ndarray:
    return np.array(
        [
            [0.5, 1.5, -2.0],
            [3.0, 4.0, 5.5],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def img_batch_same_shape(img_u16: np.ndarray) -> list[np.ndarray]:
    img_2 = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
        ],
        dtype=np.uint16,
    )
    return [img_u16, img_2]


@pytest.fixture
def img_batch_mixed_shape(img_u16: np.ndarray) -> list[np.ndarray]:
    img_other = np.array([1, 2, 3], dtype=np.uint16)
    return [img_u16, img_other]


@pytest.fixture
def mask_bool(img_u16: np.ndarray) -> np.ndarray:
    mask = np.zeros_like(img_u16, dtype=bool)
    mask[0, 1] = True
    return mask


@pytest.fixture
def mask_list(mask_bool: np.ndarray) -> list[np.ndarray]:
    return [mask_bool, np.logical_not(mask_bool)]
