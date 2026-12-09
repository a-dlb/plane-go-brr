#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 10:54:22 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import find_peaks
from data_reader import dataFirstPeak, dataLab1
from plotsQ2 import plotFRFFirstPeak, plotCircle, plotZeta, plotPeakPicking
from plot_style import getStyle
from peak_picking import peakPicking
from modal_circle_fit import circleFit

def main(verbose=True, plot=True, export=False):

    if export:
        os.makedirs("Graphs", exist_ok=True) # create the export dir if not existing
    
    # Import the two new resolutions and the old one (using dicts)
    res = (800, 3200)
    
    data = {r: dataFirstPeak(r) for r in res}
    data[320] = dataLab1()
    
    H = {r: data[r]["H1_2"] for r in res}
    C = {r: data[r]["C1_2"] for r in res}
    f = {r: H[r][:,0].real for r in res}
    
    f_320 = data[320]["H1_2"][:,0].real
    idx_20Hz = np.argmin(np.abs(f_320 - 20))
    f[320] = f_320[:idx_20Hz+1]
    H[320] = data[320]["H1_2"][:idx_20Hz+1]
    C[320] = data[320]["C1_2"][:idx_20Hz+1]
    
    res = (320, 800, 3200)
    
    # Peaks are identified on the FRF (no CMIF performed, we assume to know where it's gonna
    # be from visual inspection and previous CMIF, MMIF on the whole bandwidth
    peaks = {r: find_peaks(np.log10(abs(H[r][:,1].flatten())), height=np.log10(2), prominence=1)[0] for r in res}
    
    # Plot the FRFs for comparison
    if plot:
            
        with plt.rc_context(getStyle(style="Bode")):
            fig = plotFRFFirstPeak(f, H, C, peaks)
        
        if export:
            fig.savefig("Graphs/FRF_peak1.pdf", dpi=300)
         
        plt.show()
    
    # Perform the circle fit and peak picking (mode has to be 1 here, but it
    # was to fit the previous implementation)
    mode = 1
    
    # nb of points on each side of resonance for each res, in a dict
    nb = [4, 4, 4]
    nbPoints = {r: n for r, n in zip(res, nb)}
    
    for r in res:
        
        # Peak picking
        damp_ratio, f_a, f_b, H_half, H_max = peakPicking(f[r], H[r], mode, peaks[r])
        
        if plot:
            
            colors = ["tab:red", "tab:pink", "tab:purple"]
            colors = {r: colors[i] for (i, r) in enumerate(res)}
            
            with plt.rc_context(getStyle()):
                fig = plotPeakPicking(f[r], f_a, f_b, H[r], H_half, color=colors[r])
                
                if export:
                    fig.savefig(f"Graphs/Peak_picking_res_{r}.pdf", dpi=300)

        # Resonance frequency
        peak_idx = peaks[r][0]
        f_R_pp = f[r][peak_idx]
        
        if verbose:
            print(10 * "=" + f" Peak-picking method (N={r}) " + 10 * "=" + "\n")
            print(f"  f_a, f_b = {f_a:.5f}, {f_b:.5f} (Hz) \n")
            print(f"  |H_max| = {H_max:.2f} (g/N) \n")
            print(f"  |H_half| = {H_half:.2f} (g/N) \n")
            print(f"  damp_ratio = {(damp_ratio * 1e2):.4f} % \n")
            print(f"  f_R = {f_R_pp:.4f} (Hz) \n")
    
        # Circle fit
        circleFitData = circleFit(f[r], H[r], mode, peaks[r], nbPoints=nbPoints[r])
        damp_ratio = circleFitData.zeta_mean
        std_dev = circleFitData.zeta_dev
        dev = std_dev/damp_ratio
        
        # Fitted resonance frequency
        f_R_cf = circleFitData.f_R
        
        if verbose:
            print(10 * "=" + f" Circle-fit method (N={r}) " + 10 * "=" + "\n")
            print(f"  damp_ratio = {(damp_ratio * 1e2):.4f} % \n")
            print(f"  std_dev = {(std_dev * 1e2):4f} % \n")
            print(f"  deviation = {(dev * 1e2):.2f} % of zeta \n")
            print(f"  f_R = {f_R_cf:.4f} (Hz) \n")
        
        if plot:
            
            with plt.rc_context(getStyle()):
                fig1 = plotCircle(f[r], H[r], circleFitData, color=colors[r])
                fig2 = plotZeta(circleFitData)
            
            if export:
                fig1.savefig(f"Graphs/CircleFit_res_{r}.pdf", dpi=300)
                fig2.savefig(f"Graphs/Carpet_res_{r}.pdf", bbox_inches="tight", pad_inches=1)
                
            plt.show()
        
    return


if __name__ == "__main__":
    
    verbose = True
    plot = True
    export = True
    
    main(verbose, plot, export)
    
    