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

xc, yc, r, sigma = prattSVD(H_points)

def circle(x):

    coeffs = np.array([((yc ** 2 + (xi - xc) ** 2 - r ** 2), -2*yc, 1) for xi in x])
    p = [np.polynomial.Polynomial(coeff) for coeff in coeffs]
    roots = [poly.roots() for poly in p]

    return roots

points = np.linspace(xc-r, xc+r, 10)

fitted_circle = circle(points)

plt.plot(fitted_circle[0], fitted_circle[1])
plt.show()
idx_k = 288
idx_min = 200
idx_max = 350
plt.scatter(H[idx_min:idx_max,1].real, H[idx_min:idx_max,1].imag)
plt.plot()
plt.gca().set_aspect("equal")

