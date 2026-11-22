#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 17:01:46 2026

@author: antoinedlbck
"""

from pymatreader import read_mat

def dataLab1():
    """
    Simple helper to read the matlab file
    """
    
    data = read_mat("data_Lab1.mat")
    
    return data

def dataLab2():
    """
    Simple helper to read the matlab file
    """
    
    data = read_mat("data_Lab2.mat")
    
    return data
