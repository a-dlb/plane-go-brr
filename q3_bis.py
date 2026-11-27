#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 10:54:22 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from data_reader import dataFirstPeak, dataLab1
from plotsQ3 import plotFRFFirstPeak, plotCircle, plotZeta
from plot_style import getStyle
from modal_circle_fit import circleFit

# def main(verbose=True, plot=True, export=False):
verbose=True
plot=True
export=False
if export:
    os.makedirs("Graphs", exist_ok=True) # create the export dir if not existing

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
peaks = {r: find_peaks(np.log10(abs(H[r][:,1].flatten())), height=np.log10(2), prominence=1)[0] for r in res}

if plot:
        
    with plt.rc_context(getStyle(style="Bode")):
        fig = plotFRFFirstPeak(f, H, C, peaks)
    
    if export:
        fig.savefig("Graphs/FRF.pdf", dpi=300)
     
    plt.show()

mode = 1
nb = [(3,3), (3, 3), (3, 3)]
nbPointsLU = {r: n for r, n in zip(res, nb)}
for r in res:

    circleFitData = circleFit(f[r], H[r], mode, peaks[r], nbPoints=5, nbPointsLU=nbPointsLU[r])
    damp_ratio = circleFitData.zeta_mean
    std_dev = circleFitData.zeta_dev
    dev = std_dev/damp_ratio
    
    if verbose:
        print(10 * "=" + " Circle-fit method " + 10 * "=" + "\n")
        print(f"  damp_ratio = {(damp_ratio * 1e2):.4f} % \n")
        print(f"  deviation = {(dev * 1e2):.2f} % \n")
    
    if plot:
        
        with plt.rc_context(getStyle()):
            fig1 = plotCircle(f[r], H[r], circleFitData)
            fig2 = plotZeta(circleFitData)
        
        if export:
            fig1.savefig("Graphs/CircleFit.pdf", dpi=300)
            fig2.savefig("Graphs/Carpet.pdf", dpi=300)
            
        plt.show()
    


# return

# if __name__ == "__main__":
#     main()
    
    