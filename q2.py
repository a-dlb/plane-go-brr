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
from getFRFMatrix import getFRFMatrix
from modal_circle_fit import circleFit
from plotsQ2 import (plotFRF, plotCMIF, plotMMIF, plotMIF, plotCircle, 
                     plotZeta, plotImpact, plotPeakPicking)

def main(outsToInclude, verbose=True, plot=True, export=False):
    """
    Values and plots for Q2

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
    
    # Impact, FRF and coherence plots
    if plot:
        
        with plt.rc_context(getStyle(style="Bode")):
            fig = plotFRF(f, H_all, C_all)
        with plt.rc_context(getStyle()):
            fig2, fig3 = plotImpact(data["X1"], data["G1_1"])
        
        if export:
            fig.savefig("Graphs/FRF.pdf", dpi=300)
            fig2.savefig("Graphs/Impact.pdf", dpi=300)
            fig3.savefig("Graphs/ImpactPSD.pdf", dpi=300)
         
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
    tol = 1
    peaks_selected = np.array([p for p in troughsMMIF
                               if np.abs(f[peaksCMIF] - f[p]).min() <= tol])
    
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

    damp_ratio, f_a, f_b, H_half, H_max = peakPicking(f, H_all[chosenFRF], mode, peaks_selected)
    
    if verbose:
        print(10 * "=" + " Peak-picking method " + 10 * "=" + "\n")
        print(f"  damp_ratio = {(damp_ratio * 1e2):.4f} % \n")

    if plot:
        
        with plt.rc_context(getStyle("Bode")):
            colors = ["tab:purple", "tab:orange", "tab:cyan"]
            fig = plotPeakPicking(f, f_a, f_b, H_all[chosenFRF], H_half, colors[chosenFRF])
            
            if export:
                fig.savefig("Graphs/Peak_picking_def.pdf", dpi=300)
                
        plt.show()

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
    export = False
    
    main(outsToInclude, verbose, plot, export)