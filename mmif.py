#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 20:12:23 2026

@author: antoinedlbck
"""

import numpy as np
import scipy

def mmif(H):
    """
    Computes the MMIF from the FRF matrix H(f).

    Parameters
    ----------
    H : np.array
        Matrix of the FRFs, for N spectral lines (N x N_o x N_i)

    Returns
    -------
    np.array
        MMIF values vector (length N)
    """
    
    # Number of spectral lines
    N = H.shape[0]
    
    # Split the real and imaginary parts
    H_R = H.real
    H_I = H.imag
    
    # Can't transpose with .T since H is (N x N_o x N_i)
    # -> use np.transpose, with axes = (0, 2, 1).
    # axes is the order of the axes given with the initial indices
    H_RT = np.transpose(H_R, (0, 2, 1)) # (N x N_i x N_o)
    H_IT = np.transpose(H_I, (0, 2, 1)) # (N x N_i x N_o)
    
    # @ treats the last two axes (as np.linalg.svd) and loops on the first
    H_RT_H_R = H_RT @ H_R # (N x N_i x N_i)
    H_IT_H_I = H_IT @ H_I # (N x N_i x N_i)
    
    # Matrices of the general eigenvalue problem Av = \lambda Bv 
    # (Rades, 2010)
    A = H_RT_H_R            # (N x N_i x N_i)
    B = H_RT_H_R + H_IT_H_I # (N x N_i x N_i)
    
    # scipy.linalg.eigh can solve the general eigval problem if B is specified
    # We solve for every of the N frequencies, with A[k] and B[k] (N_i x N_i)
    # The value of MMIF is the min. eigval for each freq. (Rades, 2010 and 
    # Williams, 1984)
    MMIF = np.array([min(scipy.linalg.eigh(A[k], B[k], eigvals_only=True)) 
                     for k in range(N)])
    
    return MMIF