#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 17:18:34 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt

from data_reader import dataLab1
from cmif import cmif
from plot_style import getStyle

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


def plotCMIF(f, CMIF):
    """
    Plots the CMIF and returns the figure
    """
    
    fig, ax = plt.subplots()
    
    ax.semilogy(f, CMIF)
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("CMIF amplitude |CMIF| (dB)")
    ax.set_box_aspect(1/3)
    ax.set_xlim(0, 200)
    
    return fig

def main(outsToInclude):
    """
    Plots the CMIF based on the output FRFs to include in the FRF matrix.

    Parameters
    ----------
    outsToInclude : list of int
        Which outputs to include in the FRF matrix, H.
        2, 3 or 4 (the corresponding accelerometer position is indicated
                   in the report).
    """
    
    data = dataLab1()
    
    # dict of all the H_ijs : "j: H_ij"
    # H_ij : Freq. (Hz), H_ij value (g/N)
    H_all = {j: data[f"H1_{j}"] for j in (2, 3, 4)}
    
    # FRF Matrix H(f)
    H_ijs = [H_all[j] for j in outsToInclude]
    
    f = H_ijs[0][:, 0].real # Hz
    N = len(f) # number of spectral lines
    
    H = getFRFMatrix(N, H_ijs)    
    # Compute the CMIF 
    CMIF = cmif(H)
    
    # Plot the CMIF
    with plt.rc_context(getStyle()):
        
        fig = plotCMIF(f, CMIF)
        plt.show()
    
    return


if __name__ == "__main__":
    
    # Choose which outputs to include in the FRF matrix, H.
    outsToInclude = [2, 3, 4]
    
    main(outsToInclude)