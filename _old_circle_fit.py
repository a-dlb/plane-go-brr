#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 11:07:49 2026

@author: antoinedlbck
"""

    # Reconstruct the circle from its center coordinates (xc, yc) and radius (r)
    theta = np.linspace(-np.pi, np.pi, 1000)
    fitted_circle = (xc + r * np.cos(theta)) + (yc + r * np.sin(theta)) * 1j
    
    # Find the point of the FRF corresponding to the peak on the fitted circle
    idx_k = np.argmin(np.abs(fitted_circle - H_max_k))
    H_max_k = fitted_circle[idx_k]

    # Find the 
    c = xc + yc * 1j
    H_max_a = c + (H_max_k - c) * -1j
    H_max_b = c + (H_max_k - c) * 1j

    idx_a = lb_idx + np.argmin(np.abs(H_max_a - seg))
    idx_b = lb_idx + np.argmin(np.abs(H_max_b - seg))

    f_k = f[peak_idx]
    f_a = f[idx_a]
    f_b = f[idx_b]

    damp_ratio = abs(f_b - f_a)/(2 * f_k) * 1e2 # %
    
    circleFitData = CircleFitData(
        damp_ratio = damp_ratio,
        fitted_circle = fitted_circle,
        lb_idx = lb_idx,
        ub_idx = ub_idx,
        f_a = f_a,
        f_b = f_b,
        H_max_a = H_max_a,
        H_max_b = H_max_b
        )