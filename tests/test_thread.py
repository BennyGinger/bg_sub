from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
import threading

import numpy as np
import pytest
from numpy.typing import NDArray
from smo import SMO


Array = NDArray[np.generic]


def _run_shared_smo(
    smo: SMO,
    image: Array,
    threshold: float,
) -> Array:
    """
    Run one background-correction call and normalize the result for comparison.
    """
    corrected = smo.bg_corrected(
        image,
        threshold=threshold,
        statistic=np.median,
    )

    if np.ma.isMaskedArray(corrected):
        return np.asarray(corrected.filled(0))

    return np.asarray(corrected)


@pytest.mark.parametrize("worker_count", [2, 4, 8, 16])
def test_shared_smo_is_deterministic_across_threads(
    worker_count: int,
) -> None:
    """
    Repeated concurrent calls on one shared SMO instance must produce the same
    results as sequential calls.
    """
    rng = np.random.default_rng(12345)

    frame_shape = (128, 128)
    frame_count = 64
    repetitions = 50
    threshold = 0.05

    frames = [
        rng.integers(
            low=0,
            high=4000,
            size=frame_shape,
            dtype=np.uint16,
        )
        for _ in range(frame_count)
    ]

    shared_smo = SMO(
        shape=frame_shape,
        sigma=0.0,
        size=7,
    )

    expected = [
        _run_shared_smo(
            shared_smo,
            frame,
            threshold,
        )
        for frame in frames
    ]

    for _ in range(repetitions):
        with ThreadPoolExecutor(
            max_workers=worker_count,
        ) as executor:
            actual = list(
                executor.map(
                    _run_shared_smo,
                    repeat(shared_smo),
                    frames,
                    repeat(threshold),
                )
            )

        for index, (expected_frame, actual_frame) in enumerate(
            zip(expected, actual, strict=True)
        ):
            np.testing.assert_array_equal(
                actual_frame,
                expected_frame,
                err_msg=(
                    "Shared SMO produced a different result during concurrent "
                    f"execution for frame {index}, using "
                    f"{worker_count} workers."
                ),
            )
            
def test_shared_smo_with_simultaneous_thread_start() -> None:
    """
    Force multiple threads to call one shared SMO instance simultaneously.
    """
    worker_count = 16
    frame_shape = (128, 128)
    threshold = 0.05

    rng = np.random.default_rng(12345)
    frames = [
        rng.integers(
            low=0,
            high=4000,
            size=frame_shape,
            dtype=np.uint16,
        )
        for _ in range(worker_count)
    ]

    smo = SMO(
        shape=frame_shape,
        sigma=0.0,
        size=7,
    )

    expected = [
        np.asarray(
            smo.bg_corrected(
                frame,
                threshold=threshold,
                statistic=np.median,
            ).filled(0)
        )
        for frame in frames
    ]

    barrier = threading.Barrier(worker_count)

    def run(index: int) -> tuple[int, Array]:
        barrier.wait()

        corrected = smo.bg_corrected(
            frames[index],
            threshold=threshold,
            statistic=np.median,
        )

        return index, np.asarray(corrected.filled(0))

    with ThreadPoolExecutor(
        max_workers=worker_count,
    ) as executor:
        results = list(
            executor.map(
                run,
                range(worker_count),
            )
        )

    results.sort(key=lambda item: item[0])

    for index, (_, actual) in enumerate(results):
        np.testing.assert_array_equal(
            actual,
            expected[index],
            err_msg=(
                "Shared SMO produced a different result when threads "
                f"started simultaneously for frame {index}."
            ),
        )