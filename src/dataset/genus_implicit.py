#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np


def genus2_field(points: np.ndarray, a: float, c_level: float) -> np.ndarray:
    """
    Implicit genus-2 style algebraic surface:
        F(x,y,z) = ((x^2 + y^2 + z^2 + a^2 - 1)^2 - 4a^2(x^2 + y^2)) * (1 + 0.15 z^2)
                   + 0.08 (x^2 - y^2)^2
    level set:
        F(x,y,z) = c_level
    """
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    r2 = x * x + y * y + z * z
    g = (r2 + a * a - 1.0) ** 2 - 4.0 * a * a * (x * x + y * y)
    f = g * (1.0 + 0.15 * z * z) + 0.08 * (x * x - y * y) ** 2
    return f - c_level


def genus2_grad(points: np.ndarray, a: float) -> np.ndarray:
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    r2 = x * x + y * y + z * z
    g = (r2 + a * a - 1.0) ** 2 - 4.0 * a * a * (x * x + y * y)
    dg_dx = 4.0 * x * (r2 + a * a - 1.0) - 8.0 * a * a * x
    dg_dy = 4.0 * y * (r2 + a * a - 1.0) - 8.0 * a * a * y
    dg_dz = 4.0 * z * (r2 + a * a - 1.0)

    # f = g*(1+0.15 z^2) + 0.08 (x^2-y^2)^2
    gx = dg_dx * (1.0 + 0.15 * z * z) + 0.32 * x * (x * x - y * y)
    gy = dg_dy * (1.0 + 0.15 * z * z) - 0.32 * y * (x * x - y * y)
    gz = dg_dz * (1.0 + 0.15 * z * z) + g * (0.3 * z)
    return np.stack([gx, gy, gz], axis=1)


def sample_genus2_implicit(
    n: int,
    seed: int,
    a: float = 2.8,
    c_level: float = 1.0,
    box_radius: float = 3.2,
    band: float = 0.05,
    project_steps: int = 4,
    batch_size: int = 30000,
    axis_normalize: bool = False,
) -> np.ndarray:
    """
    Sample points near the implicit level set and project to the surface
    with a few Newton-like correction steps.
    """
    rng = np.random.default_rng(seed)
    out = []
    need = n
    while need > 0:
        m = max(batch_size, need * 8)
        pts = rng.uniform(-box_radius, box_radius, size=(m, 3)).astype(np.float64)
        f = genus2_field(pts, a=a, c_level=c_level)
        keep = np.abs(f) < band
        cand = pts[keep]
        if cand.size == 0:
            continue
        for _ in range(max(project_steps, 1)):
            fv = genus2_field(cand, a=a, c_level=c_level)
            grad = genus2_grad(cand, a=a)
            g2 = np.sum(grad * grad, axis=1, keepdims=True) + 1e-12
            cand = cand - (fv[:, None] / g2) * grad
        if axis_normalize:
            cand = cand / (np.max(np.abs(cand), axis=0, keepdims=True) + 1e-12)
        take = min(need, cand.shape[0])
        out.append(cand[:take])
        need -= take
    return np.concatenate(out, axis=0)
