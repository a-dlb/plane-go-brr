#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 18:41:20 2026
"""

# This code has been generated with the help of Claude Sonnet 5.5 (Anthropic),
# on the basis of the data of the NX model and the measured data in the lab,
# to gain time on this tedious rather unimportant task with respect to the 
# understanding of the course itself, that is representing the structure
# geometry in a visual way.

import numpy as np
import matplotlib.pyplot as plt
import os 
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from itertools import product

# Dimensions in m
L_fus, w_fus, h_fus = 1.200, 0.10, 0.15 # fuselage along x, width along y, height along z
wing_span, wing_chord, wing_t = 1.50, 0.10, 1e-12
nose_to_le = 0.35 # nose to wing leading edge
eng_dx, eng_dy, eng_dz = 0.10, 0.05, 0.05 # engine brick
pl_dx, pl_dy, pl_dz = 0.05, 1e-12, 0.055 # engine-wing plate (thickness along y)
pl_y0 = w_fus / 2 + 0.200 # plate distance from the centerline
fin_dx, fin_dy, fin_t = 0.10, 0.20, 1e-12 # rear wings and tail

x_le = L_fus - nose_to_le # wing leading edge
x_wing0 = x_le - wing_chord # wing trailing edge
x_mid = x_wing0 + wing_chord / 2
z_wing_top = -h_fus / 2 # wing placed under the fuselage
z_wing_bot = z_wing_top - wing_t
z_pl0 = z_wing_bot - pl_dz # plates hang below the wing
z_eng0 = z_pl0 - eng_dz # bricks hang below the plates

def box(xa, xb, ya, yb, za, zb):
    lo = np.array([min(xa, xb), min(ya, yb), min(za, zb)])
    hi = np.array([max(xa, xb), max(ya, yb), max(za, zb)])
    return lo, hi - lo # (min corner, size)

elements = {
    'fuselage': box(0, L_fus, -w_fus/2, w_fus/2, -h_fus/2, h_fus/2),
    'wing': box(x_wing0, x_le, -wing_span/2, wing_span/2, z_wing_bot, z_wing_top),
    'tail': box(0, fin_dx, -fin_t/2, fin_t/2, h_fus/2, h_fus/2 + fin_dy),
}

for name, s in (('L', 1), ('R', -1)): # L: y > 0, R: y < 0 (aircraft convention)
    y_c = s * (pl_y0 + pl_dy / 2)
    elements[f'plate_{name}'] = box(x_mid - pl_dx/2, x_mid + pl_dx/2,
                                    y_c - pl_dy/2, y_c + pl_dy/2, z_pl0, z_wing_bot)
    elements[f'engine_{name}'] = box(x_mid - eng_dx/2, x_mid + eng_dx/2,
                                     y_c - eng_dy/2, y_c + eng_dy/2, z_eng0, z_pl0)
    elements[f'rear_wing_{name}'] = box(0, fin_dx, s*w_fus/2, s*(w_fus/2 + fin_dy), -fin_t/2, fin_t/2)

def toGlobal(name, frac):
    # frac (u, v, w) in [0, 1] along x, y, z of the element
    origin, size = elements[name]
    return origin + np.asarray(frac) * size

def toFrac(name, xyz):
    origin, size = elements[name]
    frac = (np.asarray(xyz) - origin) / size
    assert np.all((frac > -1e-9) & (frac < 1 + 1e-9)), f'{xyz} outside {name}'
    return tuple(np.clip(frac, 0, 1))

# ---------------------------------------------------------------- Impact points
# impacts[i] = (element, (u, v, w), direction) is point number i+1
impacts = []

def add(name, xyz, direction):
    impacts.append((name, toFrac(name, xyz), direction))

# 1-28: wing, -z. Odd = trailing edge, even = leading edge
y_right = -0.75 + 0.10 * np.arange(7) # 1-14, starts at the right tip
y_left = 0.10 + 0.10 * np.arange(7) # 15-28, ends 5 cm from the left tip
for y in np.concatenate((y_right, y_left)):
    for x in (x_wing0, x_le):
        add('wing', (x, y, z_wing_top), '-z')

# 29-36: rear wings, -z
for name, y in (('rear_wing_R', -0.20), ('rear_wing_R', -0.10),
                ('rear_wing_L', 0.10), ('rear_wing_L', 0.20)):
    for x in (0, fin_dx):
        add(name, (x, y, fin_t/2), '-z')

# 37-42: tail, -y, from top to bottom
for h in (0.15, 0.10, 0.05): # height above the bottom of the tail
    for x in (0, fin_dx):
        add('tail', (x, fin_t/2, h_fus/2 + h), '-y')

# 43-60: engines. "Right" = aircraft right (y < 0), as for the wings.
# Seen from the front, the aircraft right engine is on the observer's left.
ENG_A, ENG_B = 'engine_R', 'engine_L'

# (u, v, w). Seen from the front: observer's left is v = 0, right is v = 1
side = [(1, 1, 1), (0.5, 1, 0.5), (0, 1, 0)]       # top front -> bottom rear
front = [(1, 0, 1), (1, 0.5, 0.5), (1, 1, 0)]      # top left -> bottom right
bottom = [(1, 0, 0), (0.5, 0.5, 0), (0, 1, 0)]     # left -> right, front -> rear (assumed)

for eng in (ENG_A, ENG_B): # 43-48, then 49-54
    impacts.extend((eng, f, '-y') for f in side)
    impacts.extend((eng, f, '-x') for f in front)
for eng in (ENG_A, ENG_B): # 55-57, then 58-60
    impacts.extend((eng, f, '+z') for f in bottom)

# 61-63: left side of the fuselage, -y ; 64-66: top of the fuselage, -z
x_fus = [L_fus - d for d in (0.10, 0.60, 0.90)]
for x in x_fus:
    add('fuselage', (x, w_fus/2, 0), '-y')
for x in x_fus:
    add('fuselage', (x, 0, h_fus/2), '-z')

# 67-72: wing leading edge, -x, at the y of points 4, 8, 14, 16-18, 22-24, 26-28
def yOf(*numbers):
    return np.mean([toGlobal(*impacts[n - 1][:2])[1] for n in numbers])

for group in ((4,), (8,), (14,), (16, 18), (22, 24), (26, 28)):
    add('wing', (x_le, yOf(*group), z_wing_top - wing_t/2), '-x')

# 73-74: rear wings leading edge (mid span), -x
add('rear_wing_R', (fin_dx, -(w_fus/2 + fin_dy/2), 0), '-x')
add('rear_wing_L', (fin_dx, w_fus/2 + fin_dy/2, 0), '-x')

# 75: tail leading edge, same z as point 40, -x
add('tail', (fin_dx, 0, toGlobal(*impacts[39][:2])[2]), '-x')

assert len(impacts) == 75

# ---------------------------------------------------------------- Accelerometers
p1, p3 = toGlobal(*impacts[0][:2]), toGlobal(*impacts[2][:2])
accels = [
    ('wing', toFrac('wing', (p1 + p3) / 2)),                      # 1: between points 1 and 3
    ('engine_R', (0.5, 0, 0.5)),                                  # 2: face opposite to the side impacts
    ('rear_wing_R', toFrac('rear_wing_R', (fin_dx/2, -0.225, fin_t/2))), # 3
]

# ---------------------------------------------------------------- Plots
COLORS = {'-z': 'limegreen', '+z': 'darkgreen', '-y': 'orange', '-x': 'mediumpurple'}

FACES = [(0,1,3,2), (4,5,7,6), (0,1,5,4), (2,3,7,6), (0,2,6,4), (1,3,7,5)]

def bounds():
    lo = np.min([o for o, _ in elements.values()], axis=0)
    hi = np.max([o + s for o, s in elements.values()], axis=0)
    return lo, hi

def drawBox(ax, name, color='lightsteelblue'):
    origin, size = elements[name]
    corners = np.array([origin + np.array(c) * size for c in product((0, 1), repeat=3)])
    polys = [corners[list(f)] for f in FACES]
    ax.add_collection3d(Poly3DCollection(polys, facecolors=color, edgecolors='k', alpha=0.15, lw=0.5))

def legendHandles():
    items = [(c, f'impact {d}') for d, c in COLORS.items()] + [('red', 'accelerometer')]
    return [Line2D([], [], ls='', marker='o', color=c, label=l) for c, l in items]

def plotStructure(numbers=True):
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(projection='3d')
    for name in elements:
        drawBox(ax, name)

    for i, (name, frac, d) in enumerate(impacts):
        p = toGlobal(name, frac)
        ax.scatter(*p, color=COLORS[d], s=18, depthshade=False)
        if numbers:
            ax.text(*p, str(i + 1), fontsize=6)
    for i, (name, frac) in enumerate(accels):
        p = toGlobal(name, frac)
        ax.scatter(*p, color='red', s=35, marker='s', depthshade=False)
        ax.text(*p, f'A{i + 1}', fontsize=8, color='red')

    lo, hi = bounds()
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo) # true proportions
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.legend(handles=legendHandles())
    plt.show()

def plotViews(numbers=True):
    # (horizontal axis, vertical axis, title) ; 0 = x, 1 = y, 2 = z
    views = [(0, 1, 'Top view (x, y)'), (0, 2, 'Side view (x, z)'), (1, 2, 'Front view (y, z)')]
    labels = ['x', 'y', 'z']
    lo, hi = bounds()

    for a, b, title in views:
        fig, ax = plt.subplots(figsize=(13, 8))
        for name, (origin, size) in elements.items():
            ax.add_patch(Rectangle((origin[a], origin[b]), size[a], size[b],
                                   facecolor='lightsteelblue', edgecolor='k', alpha=0.25, lw=0.8))

        texts = {} # points superposed in this projection share one label
        for i, (name, frac, d) in enumerate(impacts):
            p = toGlobal(name, frac)
            ax.scatter(p[a], p[b], color=COLORS[d], s=20, zorder=3)
            texts.setdefault((round(p[a], 3), round(p[b], 3)), []).append(str(i + 1))
        for i, (name, frac) in enumerate(accels):
            p = toGlobal(name, frac)
            ax.scatter(p[a], p[b], color='red', marker='s', s=35, zorder=4)
            texts.setdefault((round(p[a], 3), round(p[b], 3)), []).append(f'A{i + 1}')
        if numbers:
            for pos, t in texts.items():
                ax.annotate(','.join(t), pos, fontsize=6, xytext=(2, 2), textcoords='offset points')

        ax.set_xlim(lo[a] - 0.05, hi[a] + 0.05)
        ax.set_ylim(lo[b] - 0.05, hi[b] + 0.05)
        ax.set_aspect('equal')
        ax.set_xlabel(labels[a]); ax.set_ylabel(labels[b])
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(handles=legendHandles(), fontsize=7, loc='best')
        plt.tight_layout()
        plt.show()
        
# ---------------------------------------------------------------- Export
def toFuselageFrame(p):
    """Convert a point (x, y, z) from the script frame to the requested frame:
    origin at the rear-bottom-middle of the fuselage, X towards the right wing,
    Y from rear to front (longitudinal), Z upwards."""
    x, y, z = p
    return np.array([-y, x, z + h_fus / 2])

def getPoints():
    """Return (ins, outs), two arrays whose rows are [Index, X, Y, Z] in meters.
    ins  : impact points 1 to 75 (inputs)
    outs : accelerometers 1 to 3 (outputs)
    """
    ins = np.array([[i + 1, *toFuselageFrame(toGlobal(name, frac))]
                    for i, (name, frac, _) in enumerate(impacts)])
    outs = np.array([[i + 1, *toFuselageFrame(toGlobal(name, frac))]
                     for i, (name, frac) in enumerate(accels)])
    return ins, outs

# Impact direction (script frame) -> unit vector in the fuselage frame
# (X: right wing, Y: rear -> front, Z: up). A '-y' impact in the script
# frame points towards +X, a '-x' impact towards -Y, etc.
# Note: this is to change from the coordinate system we used in the lab
# to the coordinate system in NX. 
DIR_VEC = {'-z': (0, 0, -1), '+z': (0, 0, 1), '-y': (1, 0, 0), '-x': (0, -1, 0)}

# We then can give then direction of each displacement depending on the impact direction
# we made in the lab.
def getDirections():
    """Return an (75, 3) array: unit vector of the impact i in the fuselage frame."""
    return np.array([DIR_VEC[d] for _, _, d in impacts], dtype=float)

def exportPsi(Psi, ins, dirs, filename_prefix="Data/Exp_modes/exp_mode"):
    """Export each real mode shape as a CSV [Index, X, Y, Z], one row per impact point."""
    os.makedirs(os.path.dirname(filename_prefix), exist_ok=True)
    for k in range(Psi.shape[1]):
        xyz = Psi[:, k][:, None] * dirs   # (75, 3)
        arr = np.column_stack((ins[:, 0], xyz))
        np.savetxt(f"{filename_prefix}{k+1}.csv", arr, delimiter=',',
                   header='Index,X,Y,Z', comments='')

if __name__ == '__main__':
    plotStructure()
    plotViews()