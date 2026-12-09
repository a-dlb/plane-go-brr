#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 11:48:41 2026

@author: antoinedlbck
"""

import numpy as np
from constants import HZ_TO_RADS, RADS_TO_HZ

def _getHalfPowerFreqs(f, H, peak_idx, H_half):
    
    absH = abs(H[:,1])
    
    leftBelowHalf = np.flatnonzero(abs(H[:peak_idx+1,1]) <= H_half)
    rightBelowHalf = np.flatnonzero(abs(H[peak_idx:,1]) <= H_half)
    
    leftBelowIdx = leftBelowHalf[-1]
    rightBelowIdx = peak_idx + rightBelowHalf[0]
    
    leftAboveIdx = leftBelowIdx + 1
    rightAboveIdx = rightBelowIdx - 1
    
    omega_a = np.interp(H_half,
                        [absH[leftBelowIdx], absH[leftAboveIdx]],
                        [f[leftBelowIdx], f[leftAboveIdx]]) * HZ_TO_RADS

    omega_b = np.interp(H_half,
                        [absH[rightBelowIdx], absH[rightAboveIdx]],
                        [f[rightBelowIdx], f[rightAboveIdx]]) * HZ_TO_RADS
    
    return omega_a, omega_b

def peakPicking(f, H, mode, peaks):
    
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