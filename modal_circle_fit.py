#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 16:50:19 2026

@author: antoinedlbck
"""

from circle_fit import prattSVD
from dataclasses import dataclass
import numpy as np

from constants import HZ_TO_RADS, RADS_TO_HZ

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
    
    fitted_circle: np.complex128
    seg: np.complex128
    seg_r: np.complex128
    r_idx: int
    lb_idx: int
    ub_idx: int
    f_A: np.array
    f_B: np.array
    zeta: np.array
    zeta_mean: float

    
def circleFit(f, H, mode, peaks, nbPoints=50):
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
    nbPoints : int, optional
        The number of points to consider on each side of the resonance peak. 
        Default is 20. 

    Returns
    -------
    circleFitData
        Results of the circle fit and useful parameters for the plot, in
        a CircleFitData dataclass for convenience.
    """
    
    # Number of spectral lines
    N = len(f)
    
    # Frequency to angular frequency conversion
    omega = f * HZ_TO_RADS
    
    # Spectral line number of the considered resonance peak and corresponding H_max_k
    peak_idx = peaks[mode-1]
    H_max_k = H[peak_idx,1]
    
    # Bounds of the FRF segment around the resonance (spectral line numbers)
    lb_idx = max(0, peak_idx - nbPoints)
    ub_idx = min(N, peak_idx + nbPoints)
    
    # Segmentation of the FRF around the resonance
    seg = H[lb_idx:ub_idx, 1] # 1D array, complex
    
    # Build the mobility FRF
    omega_seg = omega[lb_idx:ub_idx]
    omega_k = omega[peak_idx]
    seg = seg / ((omega_seg) * 1j)
    H_max_k = H_max_k / ((omega_k) * 1j)
    
    # Circle fitting by V. Pratt (see circle_fit doc.)
    H_points = np.array([[re, im] 
                         for re, im in zip(seg.real, seg.imag)]) # 2D array (re, im)
    xc, yc, r, _ = prattSVD(H_points)
    
    theta = np.linspace(-np.pi, np.pi, 1000)
    fitted_circle = (xc + r * np.cos(theta)) + (yc + r * np.sin(theta)) * 1j
    
    # Compute the angles between two successive points ∆\theta (dT)
    dT = np.zeros(len(seg)-1)
    
    for k in range(len(dT)):
        c = abs(seg[k+1] - seg[k])
        dT[k] = 2 * np.asin(c/(2 * r))

    # Find the resonance frequency
    r_idx = np.argmax(dT)
    omega_r = (omega_seg[r_idx] + omega_seg[r_idx + 1])/2 # centered finite difference
    dT_r = dT[r_idx]/2
    theta_rbf = theta[np.argmin(np.abs(fitted_circle - seg[r_idx]))]
    theta_r = np.argmin(np.abs(theta - (theta_rbf + dT_r)))
    seg_r = fitted_circle[theta_r]

    # Compute the damping ratio estimates
    omega_a = omega_seg[:r_idx+1]
    omega_b = omega_seg[r_idx:]
    
    dT_a = np.zeros(len(omega_a))
    for k in range(len(dT_a)):
        c = abs(seg[k] - seg_r)
        dT_a[k] = 2 * np.asin(c/(2 * r))

    dT_b = np.zeros(len(omega_b))
    for k in range(len(dT_b)):
        c = abs(seg[r_idx + k] - seg_r)
        dT_b[k] = 2 * np.asin(c/(2 * r))
    
    Omega_a, Omega_b = np.meshgrid(omega_a, omega_b, indexing='ij')
    DT_a, DT_b = np.meshgrid(dT_a, dT_b, indexing='ij')
    
    zeta = (Omega_b ** 2 - Omega_a ** 2)/(2 * omega_r * (Omega_a * np.tan(DT_a/2) + Omega_b * np.tan(DT_b/2)))
    zeta_mean = np.mean(zeta)
    
    circleFitData = CircleFitData(
        fitted_circle=fitted_circle,
        seg=seg,
        seg_r=seg_r,
        r_idx=r_idx,
        lb_idx=lb_idx,
        ub_idx=ub_idx,
        f_A=omega_a * RADS_TO_HZ,
        f_B=omega_b * RADS_TO_HZ,
        zeta=zeta,
        zeta_mean=zeta_mean
        )
    
    return circleFitData