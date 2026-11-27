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
    c0: complex
        Center of the fitted circle in the complex plane
    r: float
        Radius of the fitted circle
    sigma: float
        Residual error of the fitted circle
    seg: array (complex)
        Considered segment of the FRF around the resonance.
    fitted_r: complex
        Fitted point on the circle corresponding to the resonance 
        in the complex plane
    f_A, f_B : array (float)
        Considered spectral lines under and above the resonance, respectively.
    f_R : float
        Fitted resonance frequency.
    zeta: array (float)
        Damping ratios for every (f_A, f_B) pair
    zeta_mean: float
        Mean value of the damping ratio over the zeta array
    zeta_dev: float
        Standard deviation over the zeta array
    """
    
    c0: np.complex128
    r: float
    seg: np.array
    sigma: float
    fitted_r: np.complex128
    f_A: np.array
    f_B: np.array
    f_R: float
    zeta: np.array
    zeta_mean: float
    zeta_dev: float

    
def circleFit(f, H, mode, peaks, nbPoints=10, nbPointsLU=None):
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
        Default is 10.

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
    
    # Spectral line number of the considered resonance peak
    peak_idx = peaks[mode-1]
    
    # Bounds of the FRF segment around the resonance (spectral line numbers)
    lb_idx = max(0, peak_idx - nbPoints)
    ub_idx = min(N, peak_idx + nbPoints)
    
    
    # Segmentation of the FRF around the resonance
    seg = H[lb_idx:ub_idx, 1] # 1D array, complex
    
    # Build the mobility FRF
    omega_seg = omega[lb_idx:ub_idx]
    seg = seg / ((omega_seg) * 1j)
    
    # Circle fitting by V. Pratt (see circle_fit doc.)
    H_points = np.array([[re, im] 
                         for re, im in zip(seg.real, seg.imag)]) # 2D array (re, im)
    xc, yc, r, sigma = prattSVD(H_points)
    
    ## Compute the angle from the center of the circle c0 to the experimental points
    c0 = xc + 1j * yc
    # Unwrap to avoid the discontinuites (atan2 gives values in ]π;π[)
    # -> unwrap adds 2π at the discontinuities
    theta_p = np.unwrap(np.arctan2(seg.imag - yc, seg.real - xc))
        
    ## Estimation of omega_r by Maia et al. (1997)
    
    # Compute the sweep angle between two sucessive points 
    dT = np.abs(np.diff(theta_p))
    
    # From Maia et al. and Ewins, we know that the resonance
    # is around the maximum sweep
    k_max = int(np.argmax(dT))
    
    # We use Maia et al. (1997), Eqs. (4.165), (4.166), (4.167)
    # to find omega_r (Newton's divided differences formula)
    max_idx = [k_max - 1, k_max, k_max + 1, k_max + 2]
    omega_i = [omega_seg[i] for i in max_idx]
    
    theta_i = [theta_p[i] for i in max_idx]
    
    theta_01 = (theta_i[0] - theta_i[1]) / (omega_i[0] ** 2 - omega_i[1] ** 2)
    theta_12 = (theta_i[1] - theta_i[2]) / (omega_i[1] ** 2 - omega_i[2] ** 2)
    theta_23 = (theta_i[2] - theta_i[3]) / (omega_i[2] ** 2 - omega_i[3] ** 2)
    theta_012 = (theta_01 - theta_12) / (omega_i[0] ** 2 - omega_i[2] ** 2)
    theta_123 = (theta_12 - theta_23) / (omega_i[1] ** 2 - omega_i[3] ** 2)
    theta_0123 = (theta_012 - theta_123) / (omega_i[0] ** 2 - omega_i[3] ** 2)
    
    omega_r = np.sqrt(1/3 * (omega_i[0] ** 2 + omega_i[1] ** 2 + omega_i[2] ** 2 - theta_012 / theta_0123))
    
    # Maia (4.165) gives the corresponding angle on the circle
    theta_r = (theta_i[0] + (omega_r ** 2 - omega_i[0] ** 2) * theta_01
               + (omega_r ** 2 - omega_i[0] ** 2) * (omega_r ** 2 - omega_i[1] ** 2)
               * theta_012 
               + (omega_r ** 2 - omega_i[0] ** 2) * (omega_r ** 2 - omega_i[1] ** 2)
               * (omega_r ** 2 - omega_i[2] ** 2) * theta_0123)
    
    # We find the corresponding point on the fitted circle
    fitted_r = c0 + r * np.exp(1j * theta_r)
    
    # Partition the experimental points into before and after resonance
    idx_a = omega_seg <= omega_r
    idx_b = omega_seg > omega_r
    
    theta_a = theta_p[idx_a]
    theta_b = theta_p[idx_b]
    
    omega_a = omega_seg[idx_a]
    omega_b = omega_seg[idx_b]
    
    # Find the sweep angle between experimental points and resonance
    dT_a = np.abs(theta_a - theta_r)
    dT_b = np.abs(theta_b - theta_r)
    
    # We make a grid of these points to compute the zeta with every pair
    Omega_a, Omega_b = np.meshgrid(omega_a, omega_b, indexing='ij')
    DT_a, DT_b = np.meshgrid(dT_a, dT_b, indexing='ij')
    
    # Zeta from Ewins (2000), (4.24a)
    zeta = (Omega_b**2 - Omega_a**2) / (2 * omega_r * (Omega_a * np.tan(DT_a/2) + Omega_b * np.tan(DT_b/2)))
    
    # According to Maia, we only look at the values on the diagonal of the
    # matched pairs (values that have approx. the same dT)
    zeta_sym = np.diag(zeta[::-1, :])
    zeta_mean = np.mean(zeta_sym)
    zeta_dev = np.std(zeta_sym, ddof=1)
    
    # We pack all the useful data for the main script into our dataclass
    circleFitData = CircleFitData(
        c0=c0,
        r=r,
        sigma=sigma,
        seg=seg,
        fitted_r=fitted_r,
        f_A=omega_a * RADS_TO_HZ,
        f_B=omega_b * RADS_TO_HZ,
        f_R=omega_r * RADS_TO_HZ,
        zeta=zeta,
        zeta_mean=zeta_mean,
        zeta_dev=zeta_dev
        )
    
    return circleFitData