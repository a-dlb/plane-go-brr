#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 10:55:00 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt

def plotImpact(X_1, G_11):
    """
    Plots the impact force as a function of time and its PSD and returns the figures
    """
    fig, ax = plt.subplots()
    
    ax.plot(X_1[:,0], X_1[:,1], lw=5, marker="o", markersize=8, color="black")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Force $F$ (N)")
    ax.set_xlim(-0.01, 0.05)
    
    fig2, ax2 = plt.subplots()
    
    ax2.plot(G_11[:,0], G_11[:,1], lw=5, color="black")
    ax2.set_xlabel("Frequency $f$ (Hz)")
    ax2.set_ylabel("PSD $S(f)$ (N$^2$/Hz)")
    ax2.set_xlim(0, 200)
    
    return fig, fig2


def plotFRF(f, H_all, C_all):
    """
    Plots the FRF and returns the figure
    """
    
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    
    colors = ["tab:purple", "tab:orange", "tab:cyan"]
    
    for k, color in zip((2, 3, 4), colors):
        H = H_all[k]
        C = C_all[k]
        ax1.semilogy(f, abs(H[:,1]), color=color, label=f"Accelerometer {k}")
        ax2.plot(f, abs(C[:,1]), color=color, label=f"Accelerometer {k}")
    
    ax1.set_xlim(0, 200)
    ax1.legend()
    ax1.set_ylabel("Amplitude $|H|$ (g/N)")
    
    ax2.set_xlim(0, 200)
    ax2.set_ylim(0,1)
    ax2.set_ylabel("Coherence $\gamma^2$ (–)")
    ax2.set_xlabel("Frequency (Hz)")
    
    return fig


def plotCMIF(f, CMIF, peaksCMIF):
    """
    Plots the CMIF and returns the figure
    """
    
    fig, ax = plt.subplots()
    
    ax.semilogy(f, CMIF, color="tab:purple")
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("Amplitude |CMIF| (g/N)")
    ax.set_box_aspect(1/3)
    ax.set_xlim(0, 200)
    
    # dmin and dmax are the min and max decades
    dmin, dmax = -6, 2
    ax.set_ylim(10.0**dmin, 10.0**dmax)
    
    ax.scatter(f[peaksCMIF], CMIF[peaksCMIF], color="red", s=20, zorder=3)
    
    return fig

def plotMMIF(f, MMIF, troughsMMIF):
    """
    Plots the MMIF and returns the figure
    """
    
    fig, ax = plt.subplots()
    
    ax.plot(f, MMIF, color="tab:cyan")
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("MMIF (-)")
    ax.set_box_aspect(1/3)
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 1)
    
    ax.scatter(f[troughsMMIF], MMIF[troughsMMIF], color="red", s=20, zorder=3)
    
    return fig

    
def plotMIF(f, CMIF, MMIF, peaks_selected):
    """
    Plots the MMIF and the CMIF on a twin axis and returns the figure
    """
    
    fig, ax = plt.subplots()
    
    # MMIF
    ax.plot(f, MMIF, color="tab:cyan")
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("MMIF (–)")
    ax.set_box_aspect(1/3)
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 1)
    
    # dmin and dmax are the min and max decades in CMIF
    dmin, dmax = -6, 2
    
    # Number of decades
    n = dmax - dmin
    
    # Set MMIF to vary between 0 and 1 with n ticks so grid matches
    ax.set_yticks(np.linspace(0, 1, n + 1))
    
    # CMIF
    ax2 = ax.twinx()
    ax2.semilogy(f, CMIF, color="tab:purple")
    ax2.set_ylabel("CMIF amplitude |CMIF| (g/N)$^2$", fontsize=20)
    ax2.grid(False)
    ax2.set_ylim(top=1e2)
    ax2.set_box_aspect(1/3)
    ax2.set_ylim(10.0**dmin, 10.0**dmax)
    
    for fp in f[peaks_selected]:
        ax.axvline(fp, color="red", ls="--")
    
    return fig


def plotPeakPicking(f, f_a, f_b, H, H_half, color="tab:blue"):
    """
    Plots the chosen FRF for the peak picking and the half power points
    obtained by interpolation.
    """
        
    fig, ax = plt.subplots()
    
    ax.plot(f, abs(H[:,1]), color=color, marker="o", markersize=10, lw=4)
    ax.scatter(f_a, H_half, color="tab:red" if color=="tab:blue" else "tab:green"
               , s=100, zorder=3)
    ax.scatter(f_b, H_half, color="tab:red" if color=="tab:blue" else "tab:green"
               , s=100, zorder=3)
    ax.axvline(f_a, ls="--", color="tab:red" if color=="tab:blue" else "tab:green"
               , lw=4)
    ax.axvline(f_b, ls="--", color="tab:red" if color=="tab:blue" else "tab:green"
               , lw=4)
    
    ax.set_xlim(17.75, 18.25)
    ax.set_ylim(0, 15)
    ax.set_ylabel("Amplitude $|H|$ (g/N)")
    ax.set_xlabel("Frequency (Hz)")
    
    return fig


def plotCircle(f, H, circleFitData, color="tab:blue"):
    """
    Plots the fitted circle, considered experimental points and 
    identified resonance frequency, and returns the figure.
    """
    
    fig, ax = plt.subplots()
    
    theta = np.linspace(0, 2 * np.pi, 1000)
    c0 = circleFitData.c0
    r = circleFitData.r
    fitted_circle = c0 + r * np.exp(1j * theta)
    
    seg = circleFitData.seg
    fitted_r = circleFitData.fitted_r
    
    ax.scatter(seg.real, seg.imag, color=color)
    ax.plot(fitted_circle.real, fitted_circle.imag, color=color)
    ax.set_aspect(1)
    ax.scatter(fitted_r.real, fitted_r.imag, color="red" if color=="tab:blue" else "tab:green"
               , zorder=3)
    ax.plot([0, fitted_r.real], [0, fitted_r.imag], color="red" if color=="tab:blue" else "tab:green"
            , ls="--")
    
    return fig


def plotZeta(circleFitData):
    """
    Plots the damping ratio as a function of f_A, f_B and returns the figure
    """
    
    zeta = circleFitData.zeta
    f_A = circleFitData.f_A
    f_B = circleFitData.f_B
    Z = zeta * 1e2 # %
    
    F_A , F_B = np.meshgrid(f_A, f_B, indexing='ij')
    F_A_sym = np.diag(F_A[::-1, :])
    F_B_sym = np.diag(F_B[::-1, :])
    Z_sym   = np.diag(Z[::-1, :])
    
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, layout="none")
    Z = zeta * 1e2
    norm = plt.Normalize(0, 0.25)
    ax.plot_surface(F_B, F_A, Z, cmap="plasma", norm=norm, alpha=0.7)
    ax.plot(F_B_sym, F_A_sym, Z_sym, color="red", linewidth=2.5,
            marker="o", markersize=5, zorder=10)
    ax.scatter(F_B.ravel(), F_A.ravel(), Z.ravel(), color="blue", s=50)
    ax.set_xlabel("Frequency $f_B$ (Hz)", labelpad=50)
    ax.set_ylabel("Frequency $f_A$ (Hz)", labelpad=50)
    ax.set_zlabel("Damping ratio $\zeta$ (–)", labelpad=50)
    ax.tick_params(axis="both", labelsize=25)
    ax.tick_params(axis="z", labelsize=25)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.set_zlim(0, 0.25)
    
    return fig


def plotFRFFirstPeak(f_dict, H_dict, C_dict, peaks):
    """
    Plots the FRF and returns the figure
    """
    
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    
    colors = ["tab:red", "tab:pink", "tab:purple"]
    
    for r, color in zip((320, 800, 3200), colors):
        H = H_dict[r]
        C = C_dict[r]
        f = f_dict[r]
        ax1.semilogy(f, abs(H[:,1]), color=color, label=rf"$N = {r}$", marker="o")
        ax1.scatter(f[peaks[r]], abs(H[peaks[r], 1]), color="blue", zorder=5, s=50, marker='x')
        ax2.plot(f, abs(C[:,1]), color=color, label=rf"$N = {r}$", marker="o")
    
    ax1.set_xlim(17, 19)
    ax1.legend()
    ax1.set_ylabel("Amplitude $|H|$ (g/N)")
    
    ax2.set_xlim(17, 19)
    ax2.set_ylim(0,1)
    ax2.set_ylabel("Coherence $\gamma^2$ (–)")
    ax2.set_xlabel("Frequency (Hz)")
    
    return fig