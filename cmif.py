#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 15:40:01 2026

@author: antoinedlbck
"""

import numpy as np

def cmif(FRF_matrix):
    """
    Computes the CMIF from the FRF matrix H(omega).

    Parameters
    ----------
    FRF_matrix : np.array
        Matrix of the FRFs, for N spectral lines (N x N_o x N_i)

    Returns
    -------
    np.array
        CMIF matrix (N_i x N_i)
    """
    
    # Dimensions of the FRF_matrix
    N = FRF_matrix.shape[0]
    N_o = FRF_matrix.shape[1]
    N_i = FRF_matrix.shape[2]
    
    
    # Returns the vector of the singular values for every f (N spectral lines)
    S = np.linalg.svd(FRF_matrix, compute_uv=False) # (N, min(N_i, N_o))
    
    # Since np.linalg.svd returns the singular values as N vectors, 
    # we can compute the CMIF by computing the element-wise product of S by
    # itself, that is S * S with np.arrays.
    # We could also reconstruct Sigma and apply Sigma.T @ Sigma for every N,
    # but it would be wasting time here.
    CMIF = S * S
       
    return CMIF