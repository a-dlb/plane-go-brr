#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 17:43:37 2026

@author: antoinedlbck
"""

import matplotlib.pyplot as plt
import numpy as np
from itertools import cycle

from constants import RADS_TO_HZ

def plotStabDiag(f, ps, poles, Hs, f_modes, f_window=None):
    """
    Plots the stabilization diagram and returns the figure
    """
    
    if f_window is not None:
        fig, ax = plt.subplots(figsize=(10,10))
    
    else:
        fig, ax = plt.subplots(figsize=(20, 8))
    
    
    for p, poles_p in zip(ps, poles):
        
        # Poles are complex conjugate so we can keep only one pole for each pair, 
        # since the amplitude and real parts are the same for both,
        # and that's all we need in the two following formulas.
        poles_p = poles_p[poles_p.imag > 0]

        # de Brincker & Ventura (5.13)
        f_k = abs(poles_p) * RADS_TO_HZ
        zeta_k = -poles_p.real / abs(poles_p)
        
        # Guillaume et al. : non stable damping modes have a negative damping
        # ratio with PolyMAX
        mask = zeta_k > 0
        
        ax.scatter(f_k[mask], np.full(mask.sum(), p), marker="o", color="k", s=20)
    
    ax.set_ylabel("Model order p")
    ax.set_xlabel("Frequency (Hz)")
    
    if f_window is not None:
        f_lo, f_hi = f_window
        ax.set_xlim(f_lo, f_hi)
    else:
        ax.set_xlim(f.min(), f.max())
    
    ax2 = ax.twinx()
    ax.set_zorder(ax2.get_zorder() + 1) 
    ax.patch.set_visible(False)
    
    colors = ["tab:purple", "tab:orange", "tab:cyan"]
    
    for ((r, s), H), color in zip(Hs.items(), cycle(colors)):
        ax2.semilogy(f, abs(H), label=f"Accel. {r}, exc. at {s}", color=color)
        
    ax2.set_ylabel("Amplitude $|H|$ (g/N)")
    
    for f in f_modes:
        ax.axvline(f, ls="--", color="red")
    
    return fig