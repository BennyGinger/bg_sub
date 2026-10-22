# bg-sub

`bg-sub` estimates and subtracts a background level independently for each
microscopy image plane using the Silver Mountain Operator (SMO). It accepts
NumPy arrays directly, preserves their shape, and always returns signed
`float32` values, retaining negative and fractional residuals. Independent
planes can be processed concurrently. Masked pixels are returned as zero.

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


### Repeated single-plane processing

Interactive callers can retain a configured SMO processor without constructing
one for every frame. Planes are independent; each still estimates its own
background. The same masking and signed `float32` output rules as `bg_sub()`
apply. No zero clipping or conversion back to the input dtype is performed.

```python
from bg_sub import BackgroundSubtractor

processor = BackgroundSubtractor((512, 512), sigma=0.0, size=3)
corrected = processor.process(image, threshold=0.05)
```

Reuse a processor for the same YX shape, sigma and size. Threshold, statistic
and mask may change between calls. Call it sequentially; the FITS tuner uses
one worker at a time.
