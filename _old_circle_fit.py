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
    
    
    ###
    
    
    fitted_p = np.zeros(len(seg), dtype=complex)
    theta_p = np.zeros(len(seg))
    
    for k in range(len(seg)):
        xp = seg[k].real
        yp = seg[k].imag
        theta_k = np.atan2(yp - yc, xp - xc)
        idx_p = np.argmin(abs(theta - theta_k))
        fitted_p[k] = fitted_circle[idx_p]
        theta_p[k] = theta[idx_p]
        
    dT = np.zeros(len(seg) - 1)
    
    for k in range(len(dT)):
        dT[k] = abs(theta_p[k+1] - theta_p[k])
        
    r_idx = np.argmax(dT) + 1
    omega_r = (omega_seg[r_idx-1] + omega_seg[r_idx + 1])/2 # centered finite difference
    seg_r = fitted_p[r_idx]
    
    # Compute the damping ratio estimates
    omega_a = omega_seg[:r_idx]   
    omega_b = omega_seg[r_idx+1:]
    
    dT_a = np.zeros(len(omega_a))
    for k in range(len(dT_a)):
        dT_a[k] = abs(theta_p[r_idx] - (theta_p[k] % (2 * np.pi))

    dT_b = np.zeros(len(omega_b))
    for k in range(len(dT_b)):
        dT_b[k] = abs(theta_p[r_idx + k + 1] - theta_p[r_idx])