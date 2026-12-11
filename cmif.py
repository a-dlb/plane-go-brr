#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 15:40:01 2026

@author: antoinedlbck
"""

import numpy as np

def cmif(H):
    """
    Computes the CMIF from the FRF matrix H(f).

    Parameters
    ----------
    H : np.array
        Matrix of the FRFs, for N spectral lines (N x N_o x N_i)

    Returns
    -------
    np.array
        CMIF diagonal values (N × min(N_o, N_i))
    """
    
    # Dimensions of the FRF_matrix
    N = H.shape[0]
    N_o = H.shape[1]
    N_i = H.shape[2]
    
    # Returns the vector of the singular values for every f (N spectral lines)
    S = np.linalg.svd(H, compute_uv=False) # (N, min(N_i, N_o))
    
    # Since np.linalg.svd returns the singular values as N vectors, 
    # we can compute the CMIF by computing the element-wise product of S by
    # itself, that is S * S with np.arrays.
    # We could also reconstruct Sigma and apply Sigma.T @ Sigma for every N,
    # but it would be wasting time here.
    CMIF = S * S
       
    return CMIF