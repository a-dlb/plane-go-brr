#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:11:32 2026

@author: antoinedlbck
"""

import numpy as np
import os
import matplotlib.pyplot as plt

from polymax import stabDiag, identifyModes, chooseOrders, getModeShapes
from plotsQ3 import plotStabDiag
from data_reader import dataLab2
from plot_style import getStyle
from mode_shapes import plotModeShapes
from geometry_points import getPoints, getDirections, exportPsi

def main(verbose=True, plot=True, export=False, export_csv=False):
    """
    Values and plots for Q3

    Parameters
    ----------
    verbose : bool
        Whether or not to read the print()
    plot : bool
        Whether or not to plot.
    export : bool
        Whether or not to export the plots.
    export_csv : bool
        Whether or not to export the psi modes in a .csv file (useful for MAC).
    """    
        
    if export:
        os.makedirs("Graphs", exist_ok=True) # create the export dir if not existing
    
    # H_mat (nf x N_o x N_i)
    
    data = dataLab2()
    js = (2, 3, 4)
    
    f = data[0][f"H1_{js[0]}"][:, 0].real # (n_f)
    
    H_mat = np.stack(
        [np.stack([d[f"H1_{j}"][:, 1] for j in js], axis=1) for d in data],
        axis=2
    ) # (n_f x N_o x N_i)
    
    # Max order and weighting mode of PolyMAX
    # max_order has to be above the expected number of modes (Guillaume et al.)
    # Weighting mode is set to 1 everywhere (uniform) (course notes)
    max_order = 40
    weighting_mode = "uniform"
    
    # Get the poles associated to each of the model orders (ps)
    ps, poles, p_facts = stabDiag(f, H_mat, max_order, weighting_mode)
    
    # Identify the modes using a stability criterion from de Brincker & Ventura
    Delta_x = 0.03 # Hz (allowed difference between two neighbouring orders) (12.23, de Brincker & Ventura)
    Delta_g = 0.3  # Hz (distance between two points to be considered separate modes)
    f_mean, f_std, zeta_mean, zeta_std, p_modes, pf_modes, order_modes = identifyModes(
        f, ps, poles, p_facts, Delta_x, Delta_g)
    
    if verbose:
        print(f"Found modes nb = {len(f_mean)}:")
        print("Frequencies (Hz):")
        print([f"{m:.3f} ± {s:.3f}" for m, s in zip(f_mean, f_std)])
        print("Damping ratios (%):")
        print([f"{m:.4f} ± {s:.4f}" for m, s in zip(zeta_mean, zeta_std)])
        
    if plot:
        
        outputs = (1, 2, 3)
        outputs = np.array(outputs) - 1
        
        inputs = 50
        inputs = np.full_like(outputs, inputs) - 1
        
        FRFs_to_plot = {(r + 1, s + 1): H_mat[:, r, s] for r, s in zip(outputs, inputs)}
        
        with plt.rc_context(getStyle("Bode")):
            fig = plotStabDiag(f, ps, poles, FRFs_to_plot, f_mean)
            fig2 = plotStabDiag(f, ps, poles, FRFs_to_plot, f_mean, f_window=(124, 125))
         
        if export:
            fig.savefig("Graphs/StabDiag.pdf", dpi=300)    
            fig2.savefig("Graphs/StabDiagZoom.pdf", dpi=300)
         
        plt.show()
        
        
    # Obtain the mode shapes
    
    # We chose the poles and l_i to consider
    p_chosen, pf_chosen, orders_chosen = chooseOrders(f_mean, p_modes, pf_modes, order_modes, mode="closest")
    
    # And obtain the mode shapes
    Psi, Z = getModeShapes(f, H_mat, p_chosen, pf_chosen)
    
    if plot:
        
        figs, fig_cbar = plotModeShapes(Psi, Z)

        if export:
            
            # Create the directory if it doesn't exist
            os.makedirs("Graphs/modes", exist_ok=True)
            
            for i, fig in enumerate(figs, start=1):
                fig.savefig(f"Graphs/modes/mode_{i}.pdf")
            
            # Save the colorbar separately
            fig_cbar.savefig("Graphs/modes/colorbar.pdf", bbox_inches="tight", pad_inches=0.02)
        
        plt.show()
                
    # Explicit the location of the points and the subsequent mode components
    # for the MAC, and write them in a .csv
    ins, outs = getPoints()
    dirs = getDirections()
    
    if export_csv:
        exportPsi(Psi, ins, dirs)

    return


if __name__ == "__main__":
    
    verbose = True
    plot = True
    export = False
    export_csv = False
    
    main(verbose, plot, export, export_csv)