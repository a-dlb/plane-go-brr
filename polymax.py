#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:27:03 2026

@author: antoinedlbck
"""

import numpy as np
from constants import RADS_TO_HZ, HZ_TO_RADS
from scipy.linalg import null_space

def Omega(k, omega, Delta_t):
    
    return np.exp(1j * k * omega * Delta_t)


def weighting(r, omega, mode="uniform"):
    
    if mode == "uniform":
        return 1
        
    else:
        raise ValueError("mode cannot be {mode}. Try uniform instead")


def polyMAX(f, H_mat, p, weighting_mode):
    """
    H_mat (N_o x N_i)
    f (n_f)
    p model order
    weighting_mode string
    """
    
    n_f, N_o, N_i = np.shape(H_mat)
    H_mat = np.transpose(H_mat, (0, 2, 1)) # (N x N_i x N_o)
    
    Delta_f = f[-1] - f[0] # Hz
    Delta_t = 1/Delta_f # s
    omega = f * HZ_TO_RADS
    
    Omega_vec = np.array([Omega(k, o, Delta_t) for o in omega])
    
    X, Y, R, S, T = [], [], [], [], []
    for r in range(N_o):
        X_r = np.array([(weighting(r, o, mode=weighting_mode) * Omega_vec) 
                        for o in omega])
        X_r = X_r[:, np.newaxis] # n_f * (p+1)
        
        Y_r = []
        for r, o in zip(range(N_i), omega):
            a = -weighting(r, o, mode=weighting_mode) * Omega_vec
            b = H_mat[:, r, :]
            Y_r.append(np.kron(a, b))
            
        Y_r = np.array(Y_r) # n_f * N_o(p+1)
        Y_r = Y_r[:, np.newaxis]
        
        R_r = (X_r.H @ X_r).real # (p+1) x (p+1)
        S_r = (X_r.H @ Y_r).real # (p+1) x N_o(p+1)
        T_r = (Y_r.H @ Y_r).real # N_o(p+1) # N_o(q+1)
        
        X.append(X_r)
        Y.append(Y_r)
        R.append(R_r)
        S.append(S_r)
        T.append(T_r)

    ST_Rinv_S = S.T @ np.linalg.solve(R, S)
    M = 2 * np.sum(T - ST_Rinv_S)
    
    U, s, Vh = np.linalg.svd(M)
    
    alpha = Vh[-1, :]
        
    return
    