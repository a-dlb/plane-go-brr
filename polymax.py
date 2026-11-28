#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:27:03 2026

@author: antoinedlbck
"""

import numpy as np
from constants import RADS_TO_HZ, HZ_TO_RADS
from scipy.linalg import null_space

def Omega(k, omega, Delta_t):
    
    return np.exp(1j * k * omega * Delta_t)


def weighting(r, omega, mode="uniform"):
    # r : (N_o x 1), omega : (n_f x 1) -> (N_o x n_f)
    r = np.asarray(r)
    omega = np.asarray(omega)

    if mode == "uniform":
        return np.ones((r.size, omega.size))
        
    else:
        raise ValueError(f"mode cannot be {mode}. Try uniform instead")


def polyMAX(f, H_mat, p, weighting_mode):
    """
    H_mat (n_f x N_o x N_i)
    f (n_f)
    p model order
    weighting_mode string
    """
    
    n_f, N_o, N_i = np.shape(H_mat)
    H_mat = np.transpose(H_mat, (0, 2, 1)) # (n_f x N_i x N_o)
    
    Delta_f = f[-1] - f[0] # Hz
    Delta_t = 1/(2*f[-1]) # s
    omega = f * HZ_TO_RADS
    ks = np.arange(0, p+1, 1)
    rs = np.arange(0, N_i, 1)
    
    Omega_tab = Omega(ks[None, :], omega[:, None], Delta_t) # (n_f x (p+1))
    weighting_vec = weighting(rs, omega, mode=weighting_mode) # (N_i x n_f)
    
    # Build the X_r, store in a 3D-array with the rs in the first dim (N_i)
    X = weighting_vec[:, :, None] * Omega_tab[None, :, :] # (N_i x n_f x (p+1))
    
    # Build the Y_r, store in a 3D-array with the rs in the first dim (N_i)
    A = -weighting_vec[:, :, None] * Omega_tab[None, :, :] # (N_i x n_f x (p+1))
    B = np.transpose(H_mat, (1, 0, 2)) # (N_i x n_f x N_o)
    
    Y = (A[:, :, :, None] * B[:, :, None, :]).reshape(N_i, n_f, -1) # (N_i x n_f x (p+1)N_o)
    
    # Compute the adjoint matrices (H)
    XH = np.conj(np.transpose(X, (0, 2, 1))) # (N_i x (p+1) x n_f)
    YH = np.conj(np.transpose(Y, (0, 2, 1))) # (N_i x N_o(p+1) x n_f)
    
    # Find R_r, S_r and T_r, the minimized cost function matrices
    R_r = (XH @ X).real # (N_i x (p+1) x (p+1))
    S_r = (XH @ Y).real # (N_i x (p+1) x N_o(p+1))
    T_r = (YH @ Y).real # (N_i x N_o(p+1) x N_o(p+1))
    
    S_rT = np.transpose(S_r, (0, 2, 1)) # (N_i x N_o(p+1) x (p+1))
    Rinv_S = np.linalg.solve(R_r, S_r) # (N_i x (p+1) x N_o(p+1))
    
    # Compute the M matrix
    M = 2 * np.sum(T_r - S_rT @ Rinv_S, axis=0) # (N_o(p+1) x N_o(p+1))
    
    # Solve M alpha = 0 in a LS sense, and set alpha_p = I (N_o x N_o) to avoid 
    # the trivial solution alpha = 0
    n = p * N_o
    
    M11 = M[:n, :n] # (pN_o x pN_o)
    M12 = M[:n, n:] # (pN_o x N_o)
    
    # We find the rest of the alphas aside from the alpha_p by solving the
    # partitioned system
    alpha_rest = -np.linalg.solve(M11, M12) # (pN_o x N_o)
    
    # And obtain all the alphas by stacking the obtained alphas over the I matrix
    alpha = np.vstack((alpha_rest, np.eye(N_o))) # (N_o(p+1) x N_o)
    
    # Obtain the blocks in the alpha matrix
    alpha_k = alpha.reshape(p+1, N_o, N_o) # ((p+1) x N_o x N_o)
    
    # Find the companion matrix
    C = np.block([
        [np.zeros(((p-1)*N_o, N_o)), np.eye((p-1)*N_o)],
        [-np.hstack(alpha_k[:p])],
        ]) # (pN_o x pN_o)
    
    # Decompose C in eigvecs, eigvals (poles and modal participation factors)
    C_eigvals, C_eigvecs = np.linalg.eig(C)
    
    # (72): poles are in the form e^(\lambda_i ∆t) ; we want the \lambda_i
    poles = np.log(C_eigvals)/Delta_t
        
    return poles, C_eigvecs


def stabDiag(f, H_mat, max_order, weighting_mode):
    
    ps = np.arange(2, max_order + 1, 2)
    
    poles = []
    for p in ps:
        poles_p, _ = polyMAX(f, H_mat, p, weighting_mode)
        poles.append(poles_p)

    return ps, poles
    