#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 17:18:34 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import find_peaks

from data_reader import dataLab1
from cmif import cmif
from mmif import mmif
from plot_style import getStyle
from peak_picking import peakPicking
from modal_circle_fit import circleFit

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


def plotFRF(f, H_all, C_all):
    """
    Plots the FRF and returns the figure
    """
    
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    
    colors = ["tab:purple", "tab:orange", "tab:cyan"]
    
    for k, color in zip((2, 3, 4), colors):
        H = H_all[k]
        C = C_all[k]
        ax1.semilogy(f, abs(H[:,1]), color=color, label=f"Accelerometer {k}")
        ax2.plot(f, abs(C[:,1]), color=color, label=f"Accelerometer {k}")
    
    ax1.set_xlim(0, 200)
    ax1.legend()
    ax1.set_ylabel("Amplitude $|H|$ (g/N)")
    
    ax2.set_xlim(0, 200)
    ax2.set_ylim(0,1)
    ax2.set_ylabel("Coherence $\gamma^2$ (–)")
    ax2.set_xlabel("Frequency (Hz)")
    
    return fig


def plotCMIF(f, CMIF, peaksCMIF):
    """
    Plots the CMIF and returns the figure
    """
    
    fig, ax = plt.subplots()
    
    ax.semilogy(f, CMIF, color="tab:purple")
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("Amplitude |CMIF| (g/N)")
    ax.set_box_aspect(1/3)
    ax.set_xlim(0, 200)
    
    # dmin and dmax are the min and max decades
    dmin, dmax = -6, 2
    ax.set_ylim(10.0**dmin, 10.0**dmax)
    
    ax.scatter(f[peaksCMIF], CMIF[peaksCMIF], color="red", zorder=3)
    
    return fig

def plotMMIF(f, MMIF, troughsMMIF):
    """
    Plots the MMIF and returns the figure
    """
    
    fig, ax = plt.subplots()
    
    ax.plot(f, MMIF, color="tab:cyan")
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("MMIF")
    ax.set_box_aspect(1/3)
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 1)
    
    ax.scatter(f[troughsMMIF], MMIF[troughsMMIF], color="red", zorder=3)
    
    return fig

    
def plotMIF(f, CMIF, MMIF, peaks_selected):
    """
    Plots the MMIF and the CMIF on a twin axis and returns the figure
    """
    
    fig, ax = plt.subplots()
    
    # MMIF
    ax.plot(f, MMIF, color="tab:cyan")
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("MMIF (–)")
    ax.set_box_aspect(1/3)
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 1)
    
    # dmin and dmax are the min and max decades in CMIF
    dmin, dmax = -6, 2
    
    # Number of decades
    n = dmax - dmin
    
    # Set MMIF to vary between 0 and 1 with n ticks so grid matches
    ax.set_yticks(np.linspace(0, 1, n + 1))
    
    # CMIF
    ax2 = ax.twinx()
    ax2.semilogy(f, CMIF, color="tab:purple")
    ax2.set_ylabel("CMIF amplitude |CMIF| (g/N)")
    ax2.grid(False)
    ax2.set_ylim(top=1e2)
    ax2.set_box_aspect(1/3)
    ax2.set_ylim(10.0**dmin, 10.0**dmax)
    
    for fp in f[peaks_selected]:
        ax.axvline(fp, color="red", ls="--")
    
    return fig


def plotCircle(f, H, circleFitData):
    """
    Plots the fitted circle, considered experimental points and 
    identified resonance frequency, and returns the figure.
    """
    
    fig, ax = plt.subplots()
    
    theta = np.linspace(0, 2 * np.pi, 1000)
    c0 = circleFitData.c0
    r = circleFitData.r
    fitted_circle = c0 + r * np.exp(1j * theta)
    
    seg = circleFitData.seg
    fitted_r = circleFitData.fitted_r
    
    ax.scatter(seg.real, seg.imag)
    ax.plot(fitted_circle.real, fitted_circle.imag)
    ax.set_aspect(1)
    ax.scatter(fitted_r.real, fitted_r.imag, color="red", zorder=3)
    ax.plot([0, fitted_r.real], [0, fitted_r.imag], color="red", ls="--")
    
    return fig


def plotZeta(circleFitData):
    """
    Plots the damping ratio as a function of f_A, f_B and returns the figure
    """
    
    zeta = circleFitData.zeta
    f_A = circleFitData.f_A
    f_B = circleFitData.f_B
    
    F_A , F_B = np.meshgrid(f_A, f_B, indexing='ij')
    
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.plot_surface(F_B, F_A, zeta * 1e2, cmap="Blues")
    ax.set_xlabel("Frequency $f_B$ (Hz)", labelpad=60)
    ax.set_ylabel("Frequency $f_A$ (Hz)", labelpad=60)
    ax.set_zlabel("Damping ratio $\zeta$ (–)", labelpad=60)
    
    return fig


def main(outsToInclude, verbose=True, plot=True, export=False):
    """
    Values and plots for Q3

    Parameters
    ----------
    outsToInclude : list of int
        Which outputs to include in the FRF matrix, H.
        2, 3 or 4 (the corresponding accelerometer position is indicated
                   in the report).
    verbose : bool
        Whether or not to read the print()
    plot : bool
        Whether or not to plot.
    export : bool
        Whether or not to export the plots.
    """
    
    if export:
        os.makedirs("Graphs", exist_ok=True) # create the export dir if not existing
    
    data = dataLab1()
    
    # dict of all the H_ijs : "j: H_ij"
    # H_ij : Freq. (Hz), H_ij value (g/N)
    H_all = {j: data[f"H1_{j}"] for j in (2, 3, 4)}
    
    # Same for the coherence function
    C_all = {j: data[f"C1_{j}"] for j in (2, 3, 4)}
    
    # FRF Matrix H(f)
    H_ijs = [H_all[j] for j in outsToInclude]
    
    f = H_ijs[0][:, 0].real # Hz
    N = len(f) # number of spectral lines
        
    H = getFRFMatrix(N, H_ijs)    
    
    # FRF and coherence plots
    if plot:
        
        with plt.rc_context(getStyle(style="Bode")):
            fig = plotFRF(f, H_all, C_all)
        
        if export:
            fig.savefig("Graphs/FRF.pdf", dpi=300)
         
        plt.show()
    
    # Compute the CMIF and find the peaks
    CMIF = cmif(H)
    
    # find_peaks gives the indices (and properties) of the peaks in a given array
    # We plot log10(CMIF) so we search the peaks based on it
    # .flatten() because CMIF is a column vector
    # height = -4 ; visually, peaks are above 10^{-4}
    # prominence ; detailed in the report 
    peaksCMIF, _ = find_peaks(np.log10(CMIF.flatten()), height=-4, prominence=0.5)

    # Remove the peaks corresponding to RBM
    f_min = 10 # Hz
    mask = f[peaksCMIF] >= f_min
    peaksCMIF = peaksCMIF[mask]
    
    if verbose:
        print(f"Number of peaks in CMIF : {len(peaksCMIF)}")
        print(f"Corresponding frequencies (Hz) : \n {f[peaksCMIF]} \n")
    
    # Compute the MMIF and find the troughs
    MMIF = mmif(H)
    
    # -MMIF because we find troughs using find_peaks
    troughsMMIF, _ = find_peaks(-MMIF, prominence=0.6)
    
    # Remove the troughs corresponding to RBM
    f_min = 10 # Hz
    mask = f[troughsMMIF] >= f_min
    troughsMMIF = troughsMMIF[mask]
    
    if verbose:
        print(f"Number of troughs in MMIF : {len(troughsMMIF)}")
        print(f"Corresponding frequencies (Hz) : \n {f[troughsMMIF]} \n")
    
    # Identify the common values
    tol = 5e-1
    peaks_selected = np.array([p for p in peaksCMIF
                               if np.abs(f[troughsMMIF] - f[p]).min() <= tol])
    
    if verbose:
        print(f"Number of commonly identified eigenfreqs : {len(peaks_selected)}")
        print(f"Corresponding frequencies in CMIF (Hz) : \n {f[peaks_selected]} \n")
    
    # Plot the CMIF, MMIF and the superimposition of both
    if plot:
        
        with plt.rc_context(getStyle(style="Bode")):
            
            fig1 = plotCMIF(f, CMIF, peaksCMIF)
            fig2 = plotMMIF(f, MMIF, troughsMMIF)
            fig3 = plotMIF(f, CMIF, MMIF, peaks_selected)
            
            fig1.savefig("Graphs/cmif.pdf", dpi=300, bbox_inches="tight")
            fig2.savefig("Graphs/mmif.pdf", dpi=300, bbox_inches="tight")
            fig3.savefig("Graphs/mif.pdf", dpi=300, bbox_inches="tight")

        plt.show()
    
    
    # Peak picking
    
    mode = 1
    chosenFRF = 2

    damp_ratio = peakPicking(f, H_all[chosenFRF], mode, peaks_selected)
    
    if verbose:
        print(10 * "=" + " Peak-picking method " + 10 * "=" + "\n")
        print(f"  damp_ratio = {(damp_ratio * 1e2):.4f} % \n")


    # Circle fitting
    
    mode = 1
    chosenFRF = 2
    nbPoints = 5
    
    circleFitData = circleFit(f, H_all[chosenFRF], mode, peaks_selected, nbPoints)
    damp_ratio = circleFitData.zeta_mean
    std_dev = circleFitData.zeta_dev
    dev = std_dev/damp_ratio
    
    
    if verbose:
        print(10 * "=" + " Circle-fit method " + 10 * "=" + "\n")
        print(f"  damp_ratio = {(damp_ratio * 1e2):.4f} % \n")
        print(f"  deviation = {(dev * 1e2):.2f} % \n")
    
    if plot:
        
        with plt.rc_context(getStyle()):
            fig1 = plotCircle(f, H_all[chosenFRF], circleFitData)
            fig2 = plotZeta(circleFitData)
        
        if export:
            fig1.savefig("Graphs/CircleFit.pdf", dpi=300)
            fig2.savefig("Graphs/Carpet.pdf", dpi=300)
            
        plt.show()
    
    return


if __name__ == "__main__":
    
    # Choose which outputs to include in the FRF matrix, H.
    outsToInclude = [2, 4]
    
    # if the print() are to be read or not
    verbose = True
    
    # if the graphs have to be plotted or not
    plot = True
    
    # and whether to export the plots or not
    export = True
    
    main(outsToInclude, verbose, plot, export)