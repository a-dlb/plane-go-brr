#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 16:50:19 2026

@author: antoinedlbck
"""

from circle_fit import prattSVD
from dataclasses import dataclass
import numpy as np

from constants import HZ_TO_RADS

@dataclass
class CircleFitData:
    """
    Results of a circle fit around a resonance.

    Attributes
    ----------
    damp_ratio : float
        Damping ratio (%)
    fitted_circle : np.ndarray (complex)
        Points of the fitted circle in the complex plane
    lb_idx, ub_idx : int
        Bounds of the considered segment in H (spectral line numbers, from 0)
    idx_a, idx_b : int
        Half-power points in H (spectral line numbers, from 0)
    """
    
    damp_ratio: float
    fitted_circle: np.complex128
    lb_idx: int
    ub_idx: int
    f_a: float
    f_b: float
    H_max_a: np.complex128
    H_max_b: np.complex128

    
def circleFit(f, H, mode, peaks, bandwidth=20):
    """
    Performs the circle fit method around a resonance.

    Parameters
    ----------
    f : np.array (float)
        The frequencies at which H is sampled
    H : np.array (complex)
        The FRF (col. 0 = frequencies, col. 1 = FRF)
    mode : int
        The mode number at which the fitting is performed (starting from 1)
    peaks : np.array (int)
        The resonance peaks (spectral line numbers, from 0)
    bandwidth : int, optional
        The number of spectral lines to consider around the peak is computed
        as N/bandwidth. Default is 100. 

    Returns
    -------
    circleFitData
        Results of the circle fit and useful parameters for the plot, in
        a CircleFitData dataclass for convenience.
    """
    
    N = len(f) # number of spectral lines
    
    # Spectral line number of the considered resonance peak and corresponding H_max_k
    peak_idx = peaks[mode-1]
    H_max_k = H[peak_idx,1]
    
    # Bounds of the FRF segment around the resonance (spectral line numbers)
    delta_idx = int(N/bandwidth)
    lb_idx = max(0, peak_idx - delta_idx)
    ub_idx = min(N, peak_idx + delta_idx)
    
    # Segmentation of the FRF around the resonance
    seg = H[lb_idx:ub_idx, 1] # 1D array, complex
    
    # Build the mobility FRF
    omega = f[lb_idx:ub_idx] * HZ_TO_RADS
    omega_k = f[peak_idx] * HZ_TO_RADS
    seg /= (omega) * 1j
    H_max_k /= (omega_k) * 1j
    
    # Circle fitting by V. Pratt (see circle_fit doc.)
    H_points = np.array([[re, im] 
                         for re, im in zip(seg.real, seg.imag)]) # 2D array (re, im)
    xc, yc, r, _ = prattSVD(H_points)
    
    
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
    
    return circleFitData