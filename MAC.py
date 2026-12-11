#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 14:43:42 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt

def getMAC(psi_x, psi_a):
    """
    Compute the MAC matrix.
    
    Parameters
    ----------
    psi_x : list of np.array
        Experimental mode shapes, one 1D array (N_i) per mode.
    psi_a : list of np.array
        Analytical (NX) mode shapes, one 1D array (N_i) per mode.
    
    Returns
    -------
    np.array
        MAC matrix (N_m x N_m)
    """
    
    # Convert our lists to arrays so that we can process them in a batch
    psi_x = np.array(psi_x).T # (N_i, N_m)
    psi_a = np.array(psi_a).T # (N_i, N_m)
    
    # Numerator = |psi_x.T psi_a| ** 2 = (psi_x.T psi_a) ** 2 -> matrix (N_m x N_m)
    num = np.dot(psi_x.T, psi_a) ** 2
    
    # Denom = (psi_x.T psi_x)(psi_a.T psi_a)
    # We sum on each column since one column = one mode
    # nx = vector of length N_m
    # na = vector of length N_m
    nx = np.sum(psi_x ** 2, axis=0) # (psi_x.T psi_x) = scalar = each component squared and summed
    na = np.sum(psi_a ** 2, axis=0) # (psi_a.T psi_a) = scalar = each component squared and summed
    
    # np.outer -> matrix (N_m x N_m)
    return num / np.outer(nx, na)


def plotMAC(MAC, typeMAC="normal"):
    """
    Plots the MAC matrix and return the figure
    """    
    
    fig, ax = plt.subplots()
    im = ax.imshow(MAC, cmap='Blues', vmin=0, vmax=1, origin='lower')
    
    if typeMAC == "auto":
        label = "AutoMAC"
    else:
        label = "MAC"
        
    fig.colorbar(im, ax=ax, label=label)

    N_x, N_a = MAC.shape
    ax.set_xticks(range(N_a))
    ax.set_xticklabels(range(1, N_a + 1))
    ax.set_yticks(range(N_x))
    ax.set_yticklabels(range(1, N_x + 1))
    
    if typeMAC == "auto":
        ax.set_xlabel("Experimental mode")
        ax.set_ylabel("Experimental mode")
    
    else:
        ax.set_xlabel("NX mode")
        ax.set_ylabel("Experimental mode")
    
    ax.grid(False)

    for i in range(N_x):
        for j in range(N_a):
            ax.text(j, i, f'{MAC[i, j]:.2f}', ha='center', va='center', fontsize=15,
                    color='black' if MAC[i, j] < 0.6 else 'white')
                
    return fig
