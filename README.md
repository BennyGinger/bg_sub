# bg-sub

`bg-sub` removes smooth, spatially varying background from microscopy images
using the Statistical Mode (SMO) estimator. It accepts NumPy arrays directly,
preserves their shape and dtype, clips negative corrected values to zero, and
can process independent planes concurrently.

The package is intentionally independent of image files and FITS. Applications
choose how images are loaded, then call one function:

```python
from bg_sub import bg_sub

corrected = bg_sub(
    image,
    sigma=0.0,
    size=7,
    threshold=0.05,
    execution="thread",
)
```

All leading dimensions are treated as batches of 2D `YX` planes. A boolean
mask can exclude pixels from background estimation; saturated pixels are
excluded automatically for integer arrays when no mask is supplied. A sequence
of arrays is also accepted, which makes the API useful both inside FITS and in
small standalone analysis scripts.

## Role in FITS

FITS owns channel selection, file metadata, output paths, and experiment state.
It passes the selected image array to `bg_sub`, then restores excluded channels
and saves the corrected artifact.
