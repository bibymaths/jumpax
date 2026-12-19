"""Negative-distance trajectory MMD (the GeomLoss energy convention)."""

import numpy as np
from scipy.spatial.distance import cdist

# GeomLoss's tensorized energy backend floors squared distances at 1e-8.
GEOMLOSS_TENSORIZED_DISTANCE_FLOOR = 1e-4


def trajectory_mmd(generated, truth, *, block_size=256, distance_floor=0.):
    """Half-energy distance with optional backend-compatible distance flooring."""
    if not np.isfinite(distance_floor) or distance_floor < 0:
        raise ValueError("distance_floor must be finite and nonnegative")
    x, y = np.asarray(generated), np.asarray(truth)
    if x.ndim < 2 or x.shape[1:] != y.shape[1:] or len(x) == 0 or len(y) == 0 or block_size < 1:
        raise ValueError("Expected nonempty trajectory batches on the same time/feature grid")
    x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)

    def mean_distance(left, right):
        total = 0.
        for i in range(0, len(left), block_size):
            for j in range(0, len(right), block_size):
                distance = cdist(left[i:i + block_size], right[j:j + block_size])
                if distance_floor:
                    np.maximum(distance, distance_floor, out=distance)
                total += distance.sum()
        return total / (len(left) * len(right))

    return float(mean_distance(x, y) - (mean_distance(x, x) + mean_distance(y, y)) / 2)
