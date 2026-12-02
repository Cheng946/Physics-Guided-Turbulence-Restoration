"""Sequence-cluster percentile bootstrap of the original frame-weighted mean."""
import numpy as np

def confidence_intervals(rows, repeats=5000, seed=3407):
    if repeats < 100:
        raise ValueError("ci_bootstrap must be at least 100")
    groups = {}
    for row in rows:
        groups.setdefault(int(row["dataset_index"]), []).append(row)
    keys = [k for k in ("input_psnr", "output_psnr", "input_ssim", "output_ssim",
                       "input_lpips", "output_lpips") if any(r.get(k) is not None for r in rows)]
    values = []
    counts = []
    for group in groups.values():
        values.append([sum(float(r[k]) for r in group) for k in keys])
        counts.append(len(group))
    sums = np.asarray(values, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    n = len(counts)
    if n == 0:
        raise ValueError("No evaluated sequences")
    # Paired differences use the same resampled sequences as input/output.
    for name, left, right in (("psnr_gain_db", "output_psnr", "input_psnr"),
                              ("ssim_gain", "output_ssim", "input_ssim"),
                              ("lpips_reduction", "input_lpips", "output_lpips")):
        if left in keys and right in keys:
            col = sums[:, keys.index(left)] - sums[:, keys.index(right)]
            sums = np.column_stack((sums, col))
            keys.append(name)
    finite = np.isfinite(sums).all(axis=0)
    estimates = sums.sum(axis=0) / counts.sum()
    boot = np.empty((repeats, len(keys)))
    rng = np.random.default_rng(seed)
    for start in range(0, repeats, 128):
        stop = min(start + 128, repeats)
        ids = rng.integers(0, n, size=(stop-start, n))
        with np.errstate(invalid="ignore"):
            boot[start:stop] = sums[ids].sum(axis=1) / counts[ids].sum(axis=1)[:, None]
    result = {}
    for j, key in enumerate(keys):
        valid = bool(n >= 2 and finite[j])
        bounds = np.percentile(boot[:, j], [2.5, 97.5]) if valid else (None, None)
        result[key] = dict(mean=float(estimates[j]) if np.isfinite(estimates[j]) else None,
                          lower=float(bounds[0]) if valid else None,
                          upper=float(bounds[1]) if valid else None,
                          status="ok" if valid else ("insufficient_sequences" if n < 2 else "nonfinite_values"))
    return dict(level=0.95, method="sequence_cluster_percentile_bootstrap",
                aggregation="frame_weighted_mean", resampling_unit="dataset_index",
                num_sequences=n, bootstrap_repeats=repeats, seed=seed, metrics=result)
