#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np


def sample_swissroll(
    n: int,
    D: int,
    seed: int,
    t_min_pi: float = 1.5,
    t_max_pi: float = 4.5,
    h_min: float = -1.0,
    h_max: float = 1.0,
    axis_normalize: bool = False,
) -> np.ndarray:
    if D < 3:
        raise ValueError(f"Swiss roll needs D>=3, got D={D}.")
    if t_min_pi >= t_max_pi:
        raise ValueError("Need t_min_pi < t_max_pi.")
    if h_min >= h_max:
        raise ValueError("Need h_min < h_max.")
    rng = np.random.default_rng(seed)
    t = rng.uniform(t_min_pi * np.pi, t_max_pi * np.pi, size=n)
    h = rng.uniform(h_min, h_max, size=n)
    x3 = np.zeros((n, 3), dtype=np.float64)
    x3[:, 0] = t * np.cos(t)
    x3[:, 1] = h
    x3[:, 2] = t * np.sin(t)
    if axis_normalize:
        x3 /= np.max(np.abs(x3), axis=0, keepdims=True) + 1e-12
    x = np.zeros((n, D), dtype=np.float64)
    x[:, :3] = x3
    return x
