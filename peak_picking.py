#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 11:48:41 2026

@author: antoinedlbck
"""

import numpy as np
from constants import HZ_TO_RADS, RADS_TO_HZ

def _getHalfPowerFreqs(f, H, peak_idx, H_half):
    """
    Obtains the half power frequencies in (rad/s).
    
    Parameters
    ----------
    f : np.array float
        The frequencies at which H is sampled
    H : np.array (complex)
        The FRF (col. 0 = frequencies, col. 1 = FRF)
    peak_idx : int
        The considered resonance peak index in H. 
    H_half : float
        The half power value of |H|.
        
    Returns
    -------
    omega_a, omega_b : float
        The frequency corresponding to the half power points, in (rad/s).   
    """
    
    # Get the magnitude of H
    absH = abs(H[:,1])
    
    # Find the points indices below the half power amplitude H_half, 
    # on the right and the left.
    leftBelowHalf = np.flatnonzero(abs(H[:peak_idx+1,1]) <= H_half)
    rightBelowHalf = np.flatnonzero(abs(H[peak_idx:,1]) <= H_half)
    
    # Take the closest to the half power points (but below).
    leftBelowIdx = leftBelowHalf[-1]
    rightBelowIdx = peak_idx + rightBelowHalf[0]
    
    # Hence, the closest to the half power points (but above) are just shifted.
    leftAboveIdx = leftBelowIdx + 1
    rightAboveIdx = rightBelowIdx - 1
    
    # Interpolate between the two points to get the half power frequencies.
    omega_a = np.interp(H_half,
                        [absH[leftBelowIdx], absH[leftAboveIdx]],
                        [f[leftBelowIdx], f[leftAboveIdx]]) * HZ_TO_RADS

    omega_b = np.interp(H_half,
                        [absH[rightBelowIdx], absH[rightAboveIdx]],
                        [f[rightBelowIdx], f[rightAboveIdx]]) * HZ_TO_RADS
    
    return omega_a, omega_b

def peakPicking(f, H, mode, peaks):
    """
    Performs the peak picking method around a resonance.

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
    
    Returns
    -------
    damp_ratio : float
        The computed damping ratio.
    f_a, f_b : float
        The frequency corresponding to the half power points, in (Hz).
    H_half_k : float
        The half power value of |H|.
    H_max_k : float
        The value of |H| at the resonance.
    
    """
    
    # Max response at the peak
    peak_idx = peaks[mode-1]
    H_max_k = H[peak_idx,1] # g/N
    
    # Half power amplitudes
    H_half_k = abs(H_max_k)/np.sqrt(2)
    
    # Half power frequencies
    omega_a, omega_b = _getHalfPowerFreqs(f, H, peak_idx, H_half_k)
    f_a = omega_a * RADS_TO_HZ
    f_b = omega_b * RADS_TO_HZ
    
    # Frequency bandwidth
    delta_omega = omega_b - omega_a # rad/s
    
    # Quality factor
    omega_k = f[peak_idx] * HZ_TO_RADS
    Q = omega_k/delta_omega
    
    # Damping ratio
    damp_ratio = 1/(2 * Q) # -
    
    return damp_ratio, f_a, f_b, H_half_k, abs(H_max_k)