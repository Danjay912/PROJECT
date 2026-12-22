import numpy as np


def moving_block_resample(values: np.ndarray, block_length: int, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("values must be a one-dimensional array")
    if len(values) == 0:
        raise ValueError("values must not be empty")
    if block_length <= 0:
        raise ValueError("block_length must be positive")

    n = len(values)
    blocks_needed = int(np.ceil(n / block_length))
    starts = rng.integers(low=0, high=n, size=blocks_needed)

    indices = []
    for start in starts:
        indices.extend(
            (int(start) + offset) % n
            for offset in range(block_length)
        )

    return values[np.asarray(indices[:n], dtype=int)]

