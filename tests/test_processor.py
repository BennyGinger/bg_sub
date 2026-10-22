"""Reusable previews must follow the same numerical rules as batch processing."""

import numpy as np
import pytest

from bg_sub import BackgroundSubtractor, bg_sub


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("explicit_mask", [False, True])
def test_processor_matches_batch_for_masked_and_invalid_pixels(dtype, explicit_mask):
    """Preserve masking and signed float32 values while reusing SMO."""
    image = np.random.default_rng(1).uniform(10, 200, (32, 32)).astype(dtype)
    image[8:16, 10:18] += 1000
    image[0, 0] = np.iinfo(np.uint16).max if dtype == np.uint16 else np.nan
    mask = np.zeros(image.shape, dtype=bool) if explicit_mask else None
    if mask is not None:
        mask[3, 4] = True
    processor = BackgroundSubtractor((32, 32), sigma=0.5, size=3)
    for statistic in (np.median, np.mean):
        actual = processor.process(image, mask=mask, threshold=0.1, statistic=statistic)
        expected = bg_sub(image, mask=mask, sigma=0.5, size=3,
                          threshold=0.1, statistic=statistic, execution="sequential")
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.float32


def test_processor_reuses_model_and_rejects_other_shapes(monkeypatch):
    """Initialize SMO once while accepting independent same-sized images."""
    from bg_sub import processor as module
    real_build = module.build_smo
    calls = []

    def build(shape, **kwargs):
        """Count actual model construction."""
        calls.append(shape)
        return real_build(shape, **kwargs)

    monkeypatch.setattr(module, "build_smo", build)
    processor = BackgroundSubtractor((32, 32), size=3)
    image = np.random.default_rng(4).integers(100, 400, (32, 32), dtype=np.uint16)
    processor.process(image)
    processor.process(image * 2, threshold=0.2)
    assert calls == [(32, 32)]
    with pytest.raises(ValueError, match="Expected one YX"):
        processor.process(image[:10])
