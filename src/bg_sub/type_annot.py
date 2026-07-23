from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.generic]
BoolArray = NDArray[np.bool_]
MaskedArray = np.ma.MaskedArray

ArrayInput = Array | Sequence[Array]
MaskInput = BoolArray | Sequence[BoolArray]
Statistic = Callable[..., np.ndarray]

ExecutionMode = Literal["sequential", "thread"]