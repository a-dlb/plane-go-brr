#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 10:55:29 2026

@author: antoinedlbck
"""

import numpy as np

def getFRFMatrix(N, H_ijs):
    """
    Computes the FRF Matrix as a function of the chosen outputs to include
    (outsToInclude -> H_ijs list)

    Parameters
    ----------
    N : int
        Number of spectral lines.
    H_ijs : list of np.array
        The H_ij to include in the matrix, each of shape (N, 2).
        Column 0 contains the frequencies (from .mat file).
        Column 1 contains the H_ij values (from .mat file).

    Returns
    -------
    np.array
        The FRF matrix, H (N x N_o x N_i).
    """
    
    N_o = len(H_ijs)
    N_i = 1
    
    # H_ij[:,1] is a vector of dimension N
    # np.stack stacks them along a new axis
    # axis = 0 would give (N_o, N)
    # axis = 1 gives (N, N_o).
    # Then, we reshape to get explicitly a 3D array (N, N_o, N_i).
    H = np.stack([H_ij[:,1] for H_ij in H_ijs], axis=1).reshape(N, N_o, N_i) # (N x N_o x N_i)
    
    return H
