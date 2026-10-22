from __future__ import annotations

import numpy as np
import pytest
from smo import SMO

from bg_sub.core import build_smo, run_smo


def test_build_smo_returns_smo_instance() -> None:
    smo = build_smo((2, 3))
    assert isinstance(smo, SMO)


def test_build_smo_accepts_2d_shape() -> None:
    smo = build_smo((4, 5), sigma=1.2, size=7)
    assert isinstance(smo, SMO)


def test_build_smo_accepts_3d_shape() -> None:
    smo = build_smo((3, 4, 5), sigma=0.5, size=5)
    assert isinstance(smo, SMO)


def test_build_smo_accepts_tuple_sigma_and_size() -> None:
    smo = build_smo((3, 4, 5), sigma=(0.0, 1.0, 2.0), size=(3, 5, 7))
    assert isinstance(smo, SMO)


@pytest.mark.parametrize("size", [1, (1, 1)])
@pytest.mark.parametrize("sigma", [0.0, 0.5])
def test_degenerate_window_is_rejected_before_histogram_warnings(size, sigma) -> None:
    """Reject the normalized-gradient point distribution instead of returning NaNs."""
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="window size of at least 2"):
            build_smo((128, 128), size=size, sigma=sigma)


def test_invalid_histogram_becomes_a_clear_processing_error(monkeypatch) -> None:
    """Surface histogram normalization failure without silently using invalid values."""
    from bg_sub import core

    def invalid_histogram(**kwargs):
        """Reproduce SciPy's normalization failure under NumPy's error state."""
        return np.divide(1.0, 0.0)

    monkeypatch.setattr(core, "SMO", invalid_histogram)
    with pytest.raises(ValueError, match="valid background reference histogram"):
        core.build_smo((32, 32), size=3)


def test_build_smo_invalid_sigma_tuple_raises() -> None:
    with pytest.raises(Exception):
        build_smo((4, 5), sigma=(1.0, 2.0, 3.0), size=7)


def test_build_smo_invalid_size_tuple_raises() -> None:
    with pytest.raises(Exception):
        build_smo((4, 5), sigma=1.0, size=(3, 5, 7))


def test_run_smo_accepts_ndarray(img_float: np.ndarray) -> None:
    smo = build_smo(img_float.shape, sigma=0.0, size=3)
    out = run_smo(img_float, smo=smo)
    out_arr = np.asarray(out)

    assert out_arr.shape == img_float.shape
    assert isinstance(out, np.ndarray | np.ma.MaskedArray)


def test_run_smo_accepts_masked_array(img_float: np.ndarray) -> None:
    mask = np.zeros_like(img_float, dtype=bool)
    mask[0, 0] = True
    img_masked = np.ma.MaskedArray(img_float, mask=mask)

    smo = build_smo(img_float.shape, sigma=0.0, size=3)
    out = run_smo(img_masked, smo=smo)

    assert np.asarray(out).shape == img_float.shape


def test_run_smo_same_input_same_smo_same_params_is_deterministic(img_float: np.ndarray) -> None:
    smo = build_smo(img_float.shape, sigma=0.5, size=5)

    out1 = run_smo(img_float, smo=smo, threshold=0.05, statistic=np.median)
    out2 = run_smo(img_float, smo=smo, threshold=0.05, statistic=np.median)

    assert np.asarray(out1).shape == np.asarray(out2).shape
    assert np.asarray(out1).dtype == np.asarray(out2).dtype
    assert np.allclose(np.asarray(out1), np.asarray(out2), equal_nan=True)
    if isinstance(out1, np.ma.MaskedArray) and isinstance(out2, np.ma.MaskedArray):
        np.testing.assert_array_equal(out1.mask, out2.mask)
