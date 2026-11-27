#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 15:13:46 2026

@author: antoinedlbck
"""

def getStyle(style="default"):
    """
    Helper for a consistent plot style.
    Returns a style dict usable in a plt.rc_context().
    """
    
    if style == "default":
        
        style_dict = {
            
        "font.family": "sans-serif", 
        "font.sans-serif": "Tahoma",
        "mathtext.fontset": "dejavuserif",
        "xtick.labelsize": 30,  
        "ytick.labelsize": 30,
        "xtick.major.pad": 20,
        "ytick.major.pad": 20,
        'font.size': 35,
        "figure.figsize": (15, 12),
        "lines.linewidth": 6,
        "axes.labelpad": 15,
        "savefig.format": 'pdf',
        "grid.linewidth": 1,
        "xtick.major.size": 10,
        "ytick.major.size": 10,
        "legend.fontsize": 26,
        "figure.constrained_layout.use": True,
        "lines.markersize": 20,
        "axes.grid": True,
        
        }
        
    elif style == "Bode":
        
        style_dict = {
            
        "font.family": "sans-serif", 
        "font.sans-serif": "Tahoma",
        "mathtext.fontset": "dejavuserif",
        "xtick.labelsize": 18,  
        "ytick.labelsize": 18,
        "xtick.major.pad": 20,
        "ytick.major.pad": 20,
        'font.size': 25,
        "figure.figsize": (15, 12),
        "lines.linewidth": 1.5,
        "axes.labelpad": 15,
        "savefig.format": 'pdf',
        "grid.linewidth": 1,
        "xtick.major.size": 10,
        "ytick.major.size": 10,
        "legend.fontsize": 15,
        "figure.constrained_layout.use": True,
        "lines.markersize": 2,
        "axes.grid": True,
        
        }
    
    return style_dict