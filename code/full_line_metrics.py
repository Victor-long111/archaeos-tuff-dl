"""Geological-usability metrics for complete seismic profiles.

Arrays are stored as ``(time_samples, traces)`` and positive samples are 1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class FullLineMetrics:
    top_mae_ms: float
    top_rmse_ms: float
    base_mae_ms: float
    base_rmse_ms: float
    coverage_gt_percent: float
    connectivity: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _longest_contiguous_run(indices: np.ndarray) -> int:
    if indices.size == 0:
        return 0
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    return max(len(run) for run in np.split(indices, breaks))


def calculate_full_line_metrics(
    reference: np.ndarray,
    prediction: np.ndarray,
    *,
    sample_interval_ms: float = 1.0,
) -> FullLineMetrics:
    """Require vertical overlap, with one best interval pair per matched trace."""
    reference, prediction = np.asarray(reference), np.asarray(prediction)
    if reference.ndim != 2 or prediction.shape != reference.shape:
        raise ValueError("Expected matching two-dimensional (time, trace) arrays.")
    if not np.isfinite(sample_interval_ms) or sample_interval_ms <= 0:
        raise ValueError("Expected a positive finite sample interval.")
    if not np.isin(reference, [0, 1, 255]).all() or not np.isin(prediction, [0, 1]).all():
        raise ValueError("Expected binary masks; reference may also contain 255 (ignore).")
    pred = (prediction == 1) & (reference != 255)
    ref = reference == 1
    n_ref = int(ref.any(axis=0).sum())
    matches = np.flatnonzero((ref & pred).any(axis=0))
    if not matches.size:
        # No matched boundaries or longest-run denominator. Do not invent zero errors.
        nan = float("nan")
        return FullLineMetrics(nan, nan, nan, nan, 0.0 if n_ref else nan, nan)

    def spans(trace):
        edges = np.flatnonzero(np.diff(trace.astype(np.int8), prepend=0, append=0))
        return list(zip(edges[::2], edges[1::2]))

    errors = []
    for i in matches:
        candidates = []
        refs = spans(ref[:, i])
        for a, b in spans(pred[:, i]):
            for c, d in refs:
                overlap = min(b, d) - max(a, c)
                if overlap > 0:
                    iou = overlap / (max(b, d) - min(a, c))
                    # Prefer larger overlap, then earlier predicted and reference tops.
                    candidates.append((iou, overlap, -a, -c, a-c, b-d))
        errors.append(max(candidates)[-2:])
    errors = np.asarray(errors, dtype=float) * sample_interval_ms
    mae = np.abs(errors).mean(axis=0)
    rmse = np.sqrt(np.square(errors).mean(axis=0))
    return FullLineMetrics(
        float(mae[0]), float(rmse[0]), float(mae[1]), float(rmse[1]),
        100.0 * matches.size / n_ref,
        _longest_contiguous_run(matches) / matches.size,
    )
