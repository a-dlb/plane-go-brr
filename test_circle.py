#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 14:51:53 2026

@author: antoinedlbck
"""

from data_reader import dataLab1
from circle_fit import prattSVD
import numpy as np

import matplotlib.pyplot as plt

data = dataLab1()

H_all = {j: data[f"H1_{j}"] for j in (2, 3, 4)}

H = H_all[4]

H_points = np.array([[re, im] for re, im in zip(H[:,1].real, H[:,1].imag)])

idx_k = 288
idx_min = idx_k - 50
idx_max = idx_k + 50

xc, yc, r, sigma = prattSVD(H_points[idx_min:idx_max])

theta = np.linspace(-np.pi, np.pi, 1000)

fitted_circle = (xc + r * np.cos(theta)) + (yc + r * np.sin(theta)) * 1j

plt.scatter(H[idx_min:idx_max,1].real, H[idx_min:idx_max,1].imag)
plt.plot(fitted_circle.real, fitted_circle.imag)
plt.gca().set_aspect("equal")

H_max_k = H[idx_k,1]
circle_idx_k = np.argmin(np.abs(fitted_circle - H_max_k))

H_max_k = fitted_circle[circle_idx_k]
plt.scatter(H_max_k.real, H_max_k.imag, color="red")

c = xc + yc * 1j
H_max_ka = c - (H_max_k - c) * -1j
H_max_kb = c - (H_max_k - c) * 1j
plt.scatter(H_max_ka.real, H_max_ka.imag, color="orange")
plt.scatter(H_max_kb.real, H_max_kb.imag, color="green")

idx_ka = np.argmin(np.abs(H_max_ka - H[:,1]))
idx_kb = np.argmin(np.abs(H_max_kb - H[:,1]))

f = H[:,0].real
f_k = f[idx_k]
f_a = f[idx_ka]
f_b = f[idx_kb]

damp_ratio = abs(f_b - f_a)/(2 * f_k) * 1e2 # %