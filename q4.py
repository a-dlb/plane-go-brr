#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 16:07:32 2026

@author: antoinedlbck
"""

import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

from geometry_points import getPoints, getDirections
from data_reader import dataNX
from plot_style import getStyle
from MAC import getMAC, plotMAC

def main(verbose=True, plot=True, export=False, no_motor=False):

    ins, outs = getPoints() # Node IDX / (X, Y, Z) (m)
    
    # Convert to (mm) since that's the NX units
    ins[:, 1:4] *= 1e3 # mm
    outs[:, 1:4] *= 1e3 # mm
    
    data = dataNX(ver=0) # (X Coord, Y Coord, Z Coord) (mm) / (X, Y, Z) (-) relative displacement
    
    NX_coords = data[0][:,:3]
    
    # We use cKDTree from scipy to find the closest neighbors to our experimental
    # points in the NX version (see the documentation of scipy).
    
    # We first build the tree for NXCoords
    tree = cKDTree(NX_coords)
    
    # Then we make a query to the tree with our ins as an argument
    # (except their first column since the node idx is also in the array, hence
    # the slicing). This yield the distance to the closest point to dist and the
    # idx of the point in NX_coords.
    dist, idx = tree.query(ins[:, 1:4])
    
    
    # But the experimental model has multiple nodes for the motor, where NX only
    # as one node at which the motor mass is lumped. Therefore, we choose to 
    # associate the 9 nodes of each motor to the corresponding node in the FEM
    # where the mass is lumped.
    # On the FEM: left motor node index = 32361 ; right motor node index = 32229
    # In the lab, left motor nodes = 49, 50, 51, 52, 53, 54, 58, 59, 60
    #             right motor nodes = 43, 44, 45, 46, 47, 48, 55, 56, 57
    
    # Nodes are indexed from 1 in our notation
    left_motor_idx = np.array([49, 50, 51, 52, 53, 54, 58, 59, 60]) - 1
    right_motor_idx = np.array([43, 44, 45, 46, 47, 48, 55, 56, 57]) - 1
    
    # Nodes are indexed from 1 in NX
    left_motor_node = 32361 - 1
    right_motor_node = 32229 - 1
    
    idx[left_motor_idx] = left_motor_node
    idx[right_motor_idx] = right_motor_node
    
    # Distance of each lab point to the NX node it was assigned to
    dist = np.linalg.norm(ins[:, 1:4] - NX_coords[idx], axis=1)
    
    # Now we wanna recover the corresponding NX mode shapes
    N_m = 13
    NX_modes = []
    
    for k in range(N_m):
        NX_modes.append(data[k][idx, 3:])
    
    # And we can also recover the mode shapes in Python from the .csv file we made
    exp_modes = []
    
    for k in range(1, N_m+1):
        exp_modes.append(np.loadtxt(f'Data/Exp_modes/exp_mode{k}.csv', delimiter=',', skiprows=1)[:,1:])
        
    
    # To compare the mode shapes, we must compare the components of the NX mode that were
    # analyzed experimentally ; if we hit a point in the -z direction, we must only use
    # the z displacement in NX. 
    
    # Directions of the impacts in the CSYS of this file (that is the NX CSYS)
    dirs = getDirections() # (N_o x 3) = (75 x 3) (3 for X, Y, Z)
    
    if no_motor:
        # Rows of the impact points we keep (motor points removed)
        motor_idx = np.concatenate((left_motor_idx, right_motor_idx))
        keep = np.ones(len(dirs), dtype=bool)
        keep[motor_idx] = False
    
        exp_modes = [m[keep] for m in exp_modes] # (66 x 3) each
        NX_modes = [m[keep] for m in NX_modes] # (66 x 3) each
        dirs = dirs[keep] # (66 x 3)
    
    # The mask is True where dirs is not 0, that is in the hitting direction
    mask = dirs != 0
    
    # We keep only the components corresponding to the hitting direction
    psi_x = [m[mask] for m in exp_modes] # length N_o = 75
    psi_a = [m[mask] for m in NX_modes] # length N_o = 75
    
    AutoMAC = getMAC(psi_x, psi_x)
    MAC = getMAC(psi_x, psi_a)
    
    if plot:
        
        with plt.rc_context(getStyle()):
            figAuto = plotMAC(AutoMAC, typeMAC="auto")
            fig = plotMAC(MAC)
        
        if export:
            figAuto.savefig("Graphs/AutoMAC.pdf", dpi=300)
            fig.savefig("Graphs/MAC.pdf", dpi=300)
            
        plt.show()
        
    # We do the same with the modified NX model
    data1 = dataNX(ver=1)
    
    NX_coords1 = data1[0][:,:3]
    
    # We use cKDTree from scipy to find the closest neighbors to our experimental
    # points in the NX version (see the documentation of scipy).
    
    # We first build the tree for NXCoords
    tree1 = cKDTree(NX_coords1)
    
    # Then we make a query to the tree with our ins as an argument
    # (except their first column since the node idx is also in the array, hence
    # the slicing). This yield the distance to the closest point to dist and the
    # idx of the point in NX_coords.
    dist1, idx1 = tree1.query(ins[:, 1:4])
    
    # Now we wanna recover the corresponding NX mode shapes
    N_m = 13
    NX_modes1 = []
    
    for k in range(N_m):
        NX_modes1.append(data1[k][idx1, 3:])
        
    # We keep only the components corresponding to the hitting direction
    psi_a1 = [m[mask] for m in NX_modes1] # length N_o = 75

    MAC1 = getMAC(psi_x, psi_a1)
    
    if plot:
        
        with plt.rc_context(getStyle()):
            fig1 = plotMAC(MAC1)
        
        if export:
            fig1.savefig("Graphs/MAC_update.pdf", dpi=300)
            
        plt.show()
    
        return

if __name__ == "__main__":
    
    verbose = True
    plot = True
    export = True
    no_motor = False
    
    main(verbose, plot, export, no_motor)