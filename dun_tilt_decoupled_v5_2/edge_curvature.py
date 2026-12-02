import numpy as np
from scipy.ndimage import gaussian_filter

def edge_curvature(gray):
    """Average scale-normalized absolute curvature on strong edges."""
    scores = []
    for sigma in (1.0, 2.0, 4.0):
        gx = gaussian_filter(gray, sigma, order=(0, 1))
        gy = gaussian_filter(gray, sigma, order=(1, 0))
        gxx = gaussian_filter(gray, sigma, order=(0, 2))
        gyy = gaussian_filter(gray, sigma, order=(2, 0))
        gxy = gaussian_filter(gray, sigma, order=(1, 1))
        gradient = np.hypot(gx, gy)
        inner = np.s_[12:-12, 12:-12]
        g = gradient[inner]
        mask = (g >= np.quantile(g, 0.9)) & (sigma * g >= 0.01)
        if not mask.any():
            continue
        numerator = np.abs(gy**2 * gxx - 2 * gx * gy * gxy + gx**2 * gyy)
        curvature = sigma * numerator[inner][mask] / g[mask]**3
        # Trim extreme responses at junctions or near unstable gradients.
        scores.append(float(np.minimum(curvature, np.quantile(curvature, 0.95)).mean()))
    return float(np.mean(scores)) if scores else None

