from __future__ import annotations

import math
import random


def distribute_samples(total_samples: int, worker_count: int) -> list[int]:
    if total_samples <= 0:
        raise ValueError("total_samples must be a positive integer")
    if worker_count <= 0:
        raise ValueError("worker_count must be a positive integer")

    base, remainder = divmod(total_samples, worker_count)
    return [base + (worker < remainder) for worker in range(worker_count)]


def compute_partial_sum(x: float, sample_count: int, seed: int) -> float:
    if not math.isfinite(x):
        raise ValueError("x must be finite")
    if sample_count < 0:
        raise ValueError("sample_count cannot be negative")

    rng = random.Random(seed)
    return sum(math.sin(rng.uniform(0.0, x)) for _ in range(sample_count))


def estimate_integral(x: float, total_sum: float, total_samples: int) -> float:
    if not math.isfinite(x):
        raise ValueError("x must be finite")
    if total_samples <= 0:
        raise ValueError("total_samples must be positive")
    return x * (total_sum / total_samples)
