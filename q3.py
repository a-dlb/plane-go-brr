#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:11:32 2026

@author: antoinedlbck
"""

import numpy as np

from polymax import stabDiag
from plotsQ3 import plotStabDiag
from data_reader import dataLab2

def main():
    
    # H_mat nf x N_o x N_i
    
    data = dataLab2()
    js = (2, 3, 4)
    
    f = data[0][f"H1_{js[0]}"][:, 0] # (n_f)
    
    H_mat = np.stack(
        [np.stack([d[f"H1_{j}"][:, 1] for j in js], axis=1) for d in data],
        axis=2
    ) # (n_f x N_o x N_i)
    
    max_order = 60
    weighting_mode = "uniform"
    
    ps, poles = stabDiag(f, H_mat, max_order, weighting_mode)
    
    fig = plotStabDiag(f, ps, poles)
    
    return


if __name__ == "__main__":
    
    main()