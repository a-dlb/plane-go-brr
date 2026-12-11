#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:27:03 2026

@author: antoinedlbck
"""

import numpy as np
from constants import HZ_TO_RADS, RADS_TO_HZ

def Omega(k, omega, Delta_t):
    """
    Get the Ω_k(omega) from polyMAX.

    Parameters
    ----------
    k : int or np.array (int)
        Index corresponding to the model order.
    omega : float or np.array (float)
        Angular frequency.
    Delta_t : float
        Sampling period (s).

    Returns
    -------
    np.complex128 or np.array (complex)
        Ω_k(omega) from polyMAX (broadcast shape of k and omega)
    """
    
    # Note: since k (1 x (p+1)) and omega (n_f x 1) in the polyMAX() fun.,
    # broadcast shape = (n_f x (p+1))
    
    return np.exp(1j * k * omega * Delta_t)


def weighting(r, omega, mode="uniform"):
    """
    Get the weighting functions from polyMAX.

    Parameters
    ----------
    r : np.array (int)
        Transfer function rows indices.
    omega : np.array (float)
        Angular frequency (size n_f).
    mode : str
        Weighting mode. Default is "uniform".

    Returns
    -------
    np.array (float)
        w_r(omega) from polyMAX (of size r.size x n_f)
    """
    
    # r : (N_i x 1) (see polyMAX below), omega : (n_f x 1) -> (N_i x n_f)
    r = np.asarray(r)
    omega = np.asarray(omega)  

    if mode == "uniform":
        return np.ones((r.size, omega.size))
    
    # Note: this function is here to add different weighting modes to take into
    # account the quality of the measurements at a given frequency.
    # For example, one could use 1/\sqrt(variance(\hat{H}(f))), as described
    # in the master thesis of Miguel Colomo Gonzalez from Chalmers University:
    # "Influence of bolted items on the results and consistency of Modal
    # Analysis".
    # Unfortunately, I didn't have time to test :(
        
    else:
        raise ValueError(f"mode cannot be {mode}. Try uniform instead")


def polyMAX(f, H_mat, p, weighting_mode):
    """
    Perform the polyMAX method on a given set of measured FRFs, with a given
    weighting mode, to obtain the associated poles and modal participation factors.

    Parameters
    ----------
    f : np.array (float)
        Spectral lines.
    H_mat : np.array (3D, complex)
        (n_f x N_o x N_i) array of the FRFs.
    p : int
        Model order.
    weighting_mode : string
        Weighting mode ("uniform"), see weighting() function.

    Returns
    -------
    poles : np.array (complex)
        The p * N_o poles of the system.
    p_facts : np.array (complex)
        The modal participation factors of size ((pN_o) x N_o).
    """
    
    # We transpose the H_matrix because in this case N_i >> N_o
    n_f, N_o, N_i = np.shape(H_mat)
    H_mat = np.transpose(H_mat, (0, 2, 1)) # (n_f x N_i x N_o)
    
    f_s = 512 # Hz
    Delta_t = 1/f_s # s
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
    # (Guillaume et al., "A POLY-REFERENCE IMPLEMENTATION OF THE LEAST-SQUARES
    # COMPLEX FREQUENCY-DOMAIN ESTIMATOR")
    n = p * N_o
    
    M11 = M[:n, :n]  # (pN_o x pN_o)
    M12 = -M[:n, n:] # (pN_o x N_o)
    
    # We find the rest of the alphas aside from the alpha_p by solving the
    # partitioned system
    alpha_rest = np.linalg.solve(M11, M12) # (pN_o x N_o)
    
    # And obtain all the alphas by stacking the obtained alphas over the I matrix
    alpha = np.vstack((alpha_rest, np.eye(N_o))) # (N_o(p+1) x N_o)
    
    # Obtain the blocks in the alpha matrix
    alpha_k = alpha.reshape(p+1, N_o, N_o) # ((p+1) x N_o x N_o)
    
    # Find the companion matrix
    C = np.block([
        [np.zeros(((p-1)*N_o, N_o)), np.eye((p-1)*N_o)],
        [-np.hstack(np.transpose(alpha_k[:p], (0, 2, 1)))],
        ]) # (pN_o x pN_o)
    
    # Decompose C in eigvecs, eigvals
    C_eigvals, C_eigvecs = np.linalg.eig(C)
    
    # Slide (72): poles are in the form e^(\lambda_i ∆t) ; we want the \lambda_i
    poles = np.log(C_eigvals)/Delta_t # (pN_o)
    
    # Modal participation factors are the last N_o rows of C_eigvecs
    # (since H is transposed here) (Peeters et al., 2004)
    p_facts = C_eigvecs[-N_o:,:].T # (pN_o x N_o)
        
    return poles, p_facts


def stabDiag(f, H_mat, max_order, weighting_mode):
    """
    Call polyMAX for order from 2 to max_order (included), with step 2
    and return the corresponding orders, poles, and modal participation factors.

    Parameters
    ----------
    f : np.array (float)
        Spectral lines.
    H_mat : np.array (3D, complex)
        (n_f x N_o x N_i) array of the FRFs.
    max_order : int
        Maximum order to consider.
    weighting_mode : string
        Weighting mode ("uniform"), see weighting() function.

    Returns
    -------
    ps : np.array (int)
        Considered model orders.
    poles : list of np.array (complex)
        The obtained poles for each model (each of size p * N_o).
    p_facts : list of np.array (complex)
        The obtained modal participation factors for each model
        (each of size (p * N_o) x N_o).
    """
    
    ps = np.arange(2, max_order + 1, 2)
    
    poles = []
    p_facts = []
    for p in ps:
        poles_p, p_facts_p = polyMAX(f, H_mat, p, weighting_mode)
        poles.append(poles_p)
        p_facts.append(p_facts_p)

    return ps, poles, p_facts


def identifyModes(f, ps, poles, p_facts, Delta_x, Delta_g, n_min=4):
    """
    Separate the spurious modes from the actual modes, given tolerances
    Delta_x and Delta_g. The tolerances are applied sequentially, from the
    lowest model order to the highest.

    Parameters
    ----------
    f : np.array (float)
        Spectral lines.
    ps : np.array (int)
        Considered model orders.
    poles : list of np.array (complex)
        The poles for each model (each of size p * N_o).
    p_facts : list of np.array (complex)
        The modal participation factors for each model
        (each of size (p * N_o) x N_o).
    Delta_x : float
        Absolute tolerance on the frequency (Hz) to consider the mode stable,
        from one model order to the one below.
    Delta_g : float
        Absolute tolerance on the frequency (Hz) to associate a stable pole to
        an already identified mode: the pole is added to the mode whose current
        mean frequency (over all the model orders gathered so far) is the
        closest, if the distance is under Delta_g, and starts a new mode
        otherwise.
    n_min : int
        The minimum number of poles to label a mode as stable and keep it. 
        Default is 4.

    Returns
    -------
    All the returned values only concern the modes with 10 < f_mean < 199 Hz,
    and that respect the n_min criterion, sorted by increasing f_mean.

    f_mean : np.array (float)
        Array of all the ensemble means of the natural frequencies (for one mode,
        averaging is done on all orders that show the mode).
    f_std : np.array (float)
        Array of all the ensemble standard deviations associated to f_mean.
    zeta_mean : np.array (float)
        Array of all the ensemble means of the damping ratios (for one mode,
        averaging is done on all orders that show the mode) (in %)
    zeta_std : np.array (float)
        Array of all the ensemble standard deviations associated to zeta_mean (in %)
    p_modes_sorted : list of list (complex)
        The poles corresponding to the identified modes.
    pf_modes_sorted : list of list of np.array (complex)
        The modal participation factors associated to the identified modes
        (one list per mode, each array of size N_o).
    order_modes_sorted : list of list (int)
        For each mode, the model orders where it appears.
    """
    
    f_modes = []
    zeta_modes = []
    p_modes = []
    pf_modes = []
    order_modes = []
    f_prev = np.array([])

    # Consider iteratively each order and the associated poles to determine
    # which ones are stable
    for p, poles_p, p_facts_p in zip(ps, poles, p_facts):
        
        # Poles are complex conjugate so we can keep only one pole for each pair, 
        # since the amplitude and real parts are the same for both,
        # and that's all we need in the two following formulas.
        m = poles_p.imag > 0
        poles_p = poles_p[m]
        p_facts_p = p_facts_p[m]

        # de Brincker & Ventura (5.13)
        f_k = abs(poles_p) * RADS_TO_HZ
        zeta_k = -poles_p.real / abs(poles_p)

        # Guillaume et al. : non stable damping modes have a negative damping
        # ratio with PolyMAX
        mask = zeta_k > 0
        f_k = f_k[mask]
        zeta_k = zeta_k[mask]
        poles_p = poles_p[mask]
        p_facts_p = p_facts_p[mask]

        # Identify the stable poles: stable if the neighbouring points abs. variation
        # is under set tolerance Delta_x (de Brincker & Ventura) (12.23)
        
        # Initialize the boolean array 
        # (stable = False if the pole doesn't respect (12.23), True otherwise)
        stable = np.zeros(f_k.shape, dtype=bool)
        
        # If it's not the first iteration (f_prev not empty)
        if f_prev.size > 0:

            # 2D array: distance between every possible pair of poles
            # f_k, f_prev
            dist = np.abs(f_k[:, None] - f_prev[None, :])
            
            # Take the distance to the closest neighbour (dist.min(axis=1)), 
            # axis=1 to obtain the minimum along each line.
            # If it's under the Delta_x tolerance of (12.23), then the pole 
            # can be labelled stable.
            stable = dist.min(axis=1) < Delta_x

        # We then check if the frequency is already in the considered 
        # f_modes (up to a tolerance Delta_g). If it's not, we start a new
        # mode with this value. If it is, we add the value to the existing
        # mode, and the mean and std. dev. are computed at the end.
        for fi, z, po, pf in zip(f_k[stable], zeta_k[stable], poles_p[stable], p_facts_p[stable]):
            
            # We start a new mode if f_modes is empty
            if len(f_modes) == 0:
                f_modes.append([fi])
                zeta_modes.append([z])
                p_modes.append([po])
                pf_modes.append([pf])
                order_modes.append([p])
            
            else:
                # Centers is the current mean frequency of mode g
                centers = np.array([np.mean(g) for g in f_modes])
                
                # dist_c is the distance between the centers and the considered
                # fi at this iteration
                dist_c = np.abs(centers - fi)
                
                # A mode cannot receive two poles from the same model order
                # (otherwise two close modes can get mixed in a single mode)
                # So if mode g has already received a pole from this order
                # (so that p is in the order_modes list of modes g),
                # we set the distance to infinity so that it cannot receive
                # a new pole.
                dist_c[[p in o for o in order_modes]] = np.inf
                
                # The considered frequency f_i should be compared to the closest
                # center
                i = dist_c.argmin()
                
                # New mode if the frequency is not close to one of the already 
                # present frequencies
                if dist_c[i] > Delta_g:
                    f_modes.append([fi])
                    zeta_modes.append([z])
                    p_modes.append([po])
                    pf_modes.append([pf])
                    order_modes.append([p])
                
                # Otherwise add the value to the existing mode
                else:
                    f_modes[i].append(fi)
                    zeta_modes[i].append(z)
                    p_modes[i].append(po)
                    pf_modes[i].append(pf)
                    order_modes[i].append(p)

        # Set the current f_k as the previous one and iterate
        f_prev = f_k

    # Mean and standard deviation of each mode over its stable values
    f_mean = np.array([np.mean(g) for g in f_modes])
    f_std = np.array([np.std(g, ddof=1) if len(g) > 1 else np.nan for g in f_modes])
    zeta_mean = np.array([np.mean(g) for g in zeta_modes])
    zeta_std = np.array([np.std(g, ddof=1) if len(g) > 1 else np.nan for g in zeta_modes])

    # Number of distinct model orders where each mode appears
    n_orders = np.array([len(set(o)) for o in order_modes])

    # Mask the RBM (< 10 Hz), spurious > 199 Hz modes, and the modes that do not have enough points (n_min)
    mask = (f_mean > 10) & (f_mean < 199) & (n_orders >= n_min)
    
    # And sort based on f_mean increasing order
    idx_sort = np.argsort(f_mean[mask])
    
    # Apply the same mask on the poles and participation factors
    idx_kept = np.where(mask)[0]

    p_modes_sorted = []
    pf_modes_sorted = []
    order_modes_sorted = []
    
    # Sort the poles and participation factors
    for i in idx_sort:
        
        original_index = idx_kept[i]
        p_modes_sorted.append(p_modes[original_index])
        pf_modes_sorted.append(pf_modes[original_index])
        order_modes_sorted.append(order_modes[original_index])

    return (f_mean[mask][idx_sort], f_std[mask][idx_sort],
            zeta_mean[mask][idx_sort] * 1e2, zeta_std[mask][idx_sort] * 1e2,
            p_modes_sorted, pf_modes_sorted, order_modes_sorted)


def chooseOrders(f_mean, p_modes, pf_modes, order_modes, mode="lowest"):
    """
    Choose, for each identified mode, the model order from which the pole and
    the modal participation factors are taken.

    Parameters
    ----------
    f_mean : np.array (float)
        Array of the mean natural frequencies of the identified modes.
    p_modes : list of list (complex)
        The poles corresponding to the identified modes (one list per mode).
    pf_modes : list of list of np.array (complex)
        The modal participation factors associated to the identified modes
        (one list per mode, each array of size N_o).
    order_modes : list of list (int)
        For each mode, the model orders where it appears.
    mode : str, optional
        Order selection mode. "lowest" selects the lowest order where each mode
        appears, "closest" selects the order whose pole frequency is the
        closest to f_mean. The default is "lowest".

    Returns
    -------
    poles_chosen : list (complex)
        The pole of each mode, at the chosen order.
    pf_chosen : list of np.array (complex)
        The modal participation factors of each mode (each array of size N_o),
        at the chosen order.
    orders_chosen : list (int)
        The chosen model order for each mode.
    """
    
    if mode == "lowest":
        
        poles_chosen = []
        pf_chosen = []
        orders_chosen = []
        
        for k in range(len(f_mean)):
            orders_k = np.array(order_modes[k])
            j = orders_k.argmin()
        
            poles_chosen.append(p_modes[k][j])
            pf_chosen.append(pf_modes[k][j])
            orders_chosen.append(orders_k[j])
    
    elif mode == "closest":
        
        poles_chosen = []
        pf_chosen = []
        orders_chosen = []
        
        for k in range(len(f_mean)):
            orders_k = np.array(order_modes[k])
            
            # Take the pole whose frequency is the closest to the mean frequency
            f_k = np.abs(np.array(p_modes[k])) * RADS_TO_HZ
            j = np.abs(f_k - f_mean[k]).argmin()
        
            poles_chosen.append(p_modes[k][j])
            pf_chosen.append(pf_modes[k][j])
            orders_chosen.append(orders_k[j])
    
    else:
        raise ValueError(f"Mode can only be 'lowest' or 'closest', not '{mode}'")
        
    return poles_chosen, pf_chosen, orders_chosen


def getModeShapes(f, H_mat, poles, ls):
    """
    Estimate the real mode shapes from the measured FRFs, using the LSFD
    estimator in its accelerance form, given the poles and the modal participation 
    factors from polyMAX.

    Parameters
    ----------
    f : np.array (float)
        Spectral lines (size n_f).
    H_mat : np.array (3D, complex)
        (n_f x N_o x N_i) array of the FRFs.
    poles : list of complex
        The pole of each identified mode (size N_m).
    ls : list of np.array (complex)
        The modal participation factors of each identified mode (N_m arrays of size N_o).

    Returns
    -------
    Psi : np.array (float)
        (N_i x N_m) array of the real mode shapes Psi(k).
    Z : np.array (complex)
        (N_i x N_m) array of the complex mode shapes z(k).
    """
    
    # We want to estimate the mode shapes using the LSFD estimator,
    # in the accelerance form (so we have + LR and - UR * omega^2) and
    # in a least square sense.
    # To do so, we want to put the system in the form Ax=b and solve with np.lstsq
    # This function can perform the solve for b of dimensions (M, K) for every
    # column of b (see doc.), so we can put the system in a matrix AX = B form 
    # for efficiency.
    
    # First we recover the dimensions from the arguments.
    n_f, N_o, N_i = H_mat.shape
    N_m = len(poles)
    
    # And recover omega from f.
    omega = f * HZ_TO_RADS
    
    # Then we broadcast the terms of the LSFD in 2D arrays to conveniently build
    # the matrices A and B.
    jw = 1j * omega[:, None] # (n_f x 1)
    poles = np.asarray(poles)[None, :] # (1 x N_m)
    ls = np.asarray(ls) # (N_m x N_o)
    
    # In the problem AX = B, we have X of size ((2 * N_m + 2 * N_o) x N_i), since
    # we have N_m complex mode shapes v_i as column vectors of length N_i,
    # and their complex conjugates of the same dimensions, thus (2 * N_m) x N_i.
    # We also have LR and UR terms for each element of the FRF matrix, that is
    # 2 * (N_o x N_i).
    
    # Thus, A must be of the shape of the coefficients of the unknowns, that is
    # for each frequency: (N_o x (2 * N_m + 2 * N_o)), with N_o lines for each
    # of the components of one l_i and the (2 * N_m + 2 * N_o) columns
    # corresponding to the (2 * N_m + 2 * N_o) terms on one row of the unknowns.
    # But we must consider the (n_f) frequencies, so we get the size of A:
    # ((n_f * N_o) x (2 * N_m + 2 * N_o)).
    A = np.zeros((n_f * N_o, 2 * N_m + 2 * N_o), dtype=complex)
    
    # And B must be compatible with A@X so B is of size ((n_f * N_o) x N_i).
    # This is the experimental FRF matrix in the LSFD estimator!
    B = np.zeros((n_f * N_o, N_i), dtype=complex)

    # We can thus build these by stacking the "block rows" for each of the
    # N_o. Each "block row" contains n_f rows, so the position of each block row
    # is between s*n_f and (s+1) * n_f.
    # Each column of the block row can then be filled with the corresponding
    # multiplicative coefficients of the unknowns in the LSFD estimator.
    for s in range(N_o):
        
        # The -omega^2 come from the accelerance form of the FRF.
        A[s*n_f:(s+1)*n_f, :N_m] = -omega[:, None]**2 * ls[None, :, s] / (jw - poles) # v_i
        
        # We must recompute the conjugates since they aren't given as arguments. 
        A[s*n_f:(s+1)*n_f, N_m:2*N_m] = -omega[:, None]**2 * np.conj(ls[None, :, s]) / (jw - np.conj(poles)) # v_i*
        
        # The LR coefficients are ones.
        A[s*n_f:(s+1)*n_f, 2*N_m + s] = 1 # LR_s
        
        # The UR coefficients are -omega^2 (accelerance form again).
        A[s*n_f:(s+1)*n_f, 2*N_m + N_o + s] = -omega**2 # UR_s
        
        # B is the experimental FRF matrix in the FRF estimator. By the way we
        # built it to solve the problem, one "block row" is of dimensions n_f x N_i
        # and we have N_o block rows (so the reshaping of the matrix for lstsq is
        # correct since we have the n_f x N_o x N_i elements of the given matrix).
        B[s*n_f:(s+1)*n_f, :] = H_mat[:, s, :] # (n_f, N_i)

    # X is obtained, lstsq also gives the residuals, rank of A and singular values
    # of a, that we pack in *_.
    X, *_ = np.linalg.lstsq(A, B)
    
    # We recover the v_k from X (the N_m first rows, by construction).
    V = X[:N_m, :].T # (N_i, N_m)
    
    # Residues A_rs(k) = v_r(k) l_s(k)
    A_rsk = V[:, None, :] * ls.T[None, :, :] # (N_i x 1 x N_m) * (1 x N_o x N_m) -> (N_i x N_o x N_m)
    
    # Finally, from the residues, we want to recover the real mode shapes.
    # We know that A_rs(k) = z_r(k) z_s(k)/rho_k. We can set rho_k = 1, and
    # know from the course that: 
    #    z_s(k) = sqrt(A_ss(k))
    #    z_r(k) = A_rs(k)/z_s(k)
    # With z(k) of length (N_i)  in our case, we can compute z_s(k) with a given
    # A_ss(k), then recompute z_r(k).
    # based on the above formula.
    omega_0 = np.abs(poles[0, :])

    # z(k) of length N_i, k = 1,...,N_m
    Z = np.zeros((N_i, N_m), dtype=complex)
    Z_scaled = np.zeros((N_i, N_m), dtype=complex)
    
    # Psi will be the real mode shapes
    Psi = np.zeros((N_i, N_m))

    for k in range(N_m):
        
        # Take A_rs for mode k
        A_rs = A_rsk[:, :, k]
        
        # Take the reference s
        # We unfortunately did not take exactly r = s in the lab.
        # So we take s = 0, which corresponds to the first accelerometer,
        # which is close enough (2.5cm) to the first excitation point at the tip of 
        # the wing. This induces slight errors regarding the scale of the mode,
        # but the shape is intact, so the analysis is conducted anyway.
        s = 0

        # Compute all the components of z(k)
        Z[:,k] = A_rs[:, s] / np.sqrt(A_rs[s, s])

        # Scale the eigenmodes to obtain equal real and imaginary parts
        Z_scaled[:, k] = Z[:,k] / np.sqrt(2j * omega_0[k])

        # As stated in Ewins §5.3.2.1: real modes might be rotated by a non-
        # trivial phase angle applied equally to every element. Thus, we have
        # a line on the Argand diagram (so the mode is real), but to extract it
        # we need to rotate the obtained line. 
        # To do so, realise that the z_i = r e^i(theta) -> z_i^2 = r^2 e^i2(theta):
        # we take the square of the mode shape so that we only have half a line, 
        # but by doing so we multiply the angle by 2. 
        # We sum all the components to have a mean orientation of the points 
        # (if they all are aligned, so if the mode is real, we should have
        # them all point in the same direction, so regardless of the norm,
        # the angle should be correct).
        # Then, we take the angle of the obtained complex number.
        phi = 0.5 * np.angle(np.sum(Z_scaled[:, k]**2))
        
        # Get the real mode shapes by taking the real part of the scaled
        # and rotated complex mode shapes
        Psi[:, k] = (Z_scaled[:, k] * np.exp(-1j * phi)).real

    return Psi, Z