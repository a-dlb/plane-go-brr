#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 17:43:37 2026

@author: antoinedlbck
"""

import matplotlib.pyplot as plt
import numpy as np

from constants import RADS_TO_HZ

def plotStabDiag(f, ps, poles):
    
    fig, ax = plt.subplots()
    
    for p, poles_p in zip(ps, poles):
        
        poles_p = poles_p[poles_p.imag > 0]
        
        f_n = np.abs(poles_p) * RADS_TO_HZ
        xi = -poles_p.real / np.abs(poles_p)
        
        mask = xi > 0
        
        ax.scatter(f_n[mask], np.full(mask.sum(), p), marker="x", color="k")
        
    ax.set_xlim(f.min(), f.max())
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Model order p")
    
    return fig