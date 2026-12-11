#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 17:01:46 2026

@author: antoinedlbck
"""

import numpy as np
from pymatreader import read_mat

def dataLab1():
    """
    Simple helper to read the matlab file
    """
    
    data = read_mat("Data/data_Lab1.mat")
    
    return data

def dataLab2():
    """
    Simple helper to read the matlab files
    """
    
    n_files = 75
    data = [read_mat(f"Data/data_Lab2/DPsv{i:05d}.mat") for i in range(1, n_files + 1)]
    
    return data

def dataFirstPeak(res=3200):
    """
    Same helper to read the matlab files
        res = 800 or 3200 = nb of spectral lines between 0 and 20 Hz. 
        Default is 3200.
    """
    
    if res == 800:
        data = read_mat("Data/data_FirstPeak_800.mat")
        
    elif res == 3200:
        data = read_mat("Data/data_FirstPeak_3200.mat")
        
    else:
        raise ValueError(f"res must be either 800 or 3200, not {res}")
    
    return data


def dataNX(ver=0):
    """
    Yet another simple helper to read files, but it's the NX .csv this time
       
    Parameters
    ----------
    ver : int
        The version of the NX model. ver=0 is the given model. The model
        update(s) have ver>0.
        Default is 0.
        
    Returns
    -------
    list of np.array
        Array columns are [X Coord, Y Coord, Z Coord, X, Y, Z], one array
        per mode (from 1 to 13), returned in a list.
    """
    
    modes = np.arange(1, 14, 1, dtype=int)
    
    data = []
    for k in modes:
        data.append(np.loadtxt(f'Data/NX_{ver}/mode{k}.csv', delimiter=',', skiprows=1))
    
    return data