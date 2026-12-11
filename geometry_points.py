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
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import proj3d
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

# ---------------------------------------------------------------- Frames
# The geometry, the impacts and the accelerometers are defined in the LAB frame
# (x from the tail to the nose, y towards the left wing, z upwards).
# The plots, the exports and the FEM use the FUSELAGE (NX) frame: origin at the
# rear-bottom-middle of the fuselage, X towards the right wing, Y from rear to
# front (longitudinal), Z upwards.
def toFuselageFrame(p):
    """Convert a point (x, y, z) from the lab frame to the fuselage (NX) frame:
    (X, Y, Z) = (-y, x, z + h_fus/2)."""
    x, y, z = p
    return np.array([-y, x, z + h_fus / 2])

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
    # frac (u, v, w) in [0, 1] along x, y, z of the element (lab frame)
    origin, size = elements[name]
    return origin + np.asarray(frac) * size

def toFrac(name, xyz):
    origin, size = elements[name]
    frac = (np.asarray(xyz) - origin) / size
    assert np.all((frac > -1e-9) & (frac < 1 + 1e-9)), f'{xyz} outside {name}'
    return tuple(np.clip(frac, 0, 1))

# ---------------------------------------------------------------- Impact points
# impacts[i] = (element, (u, v, w), direction) is point number i+1
# Directions are given in the lab convention ('-z', '+z', '-y', '-x').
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
# The accelerometers are numbered from ACC_FIRST: accels[i] is accelerometer i + ACC_FIRST
ACC_FIRST = 2

p1, p3 = toGlobal(*impacts[0][:2]), toGlobal(*impacts[2][:2])
accels = [
    ('wing', toFrac('wing', (p1 + p3) / 2)),                      # A2: between points 1 and 3
    ('engine_R', (0.5, 0, 0.5)),                                  # A3: face opposite to the side impacts
    ('rear_wing_R', toFrac('rear_wing_R', (fin_dx/2, -0.225, fin_t/2))), # A4
]

# ---------------------------------------------------------------- Inset of the edge points
# In the lab, the points lying on an edge were not hit exactly on the edge but about
# INSET inside it. This applies to the impacts on the face of the wings and rear wings
# ('-z'), on the face of the tail ('-y') and on every face of the engines: each in-plane
# coordinate lying on an edge (frac = 0 or 1) is moved INSET towards the inside.
# The impacts hitting an edge itself (67-75, '-x') are not moved. This is done after
# the accelerometers and after points 67-72 and 75 have been placed, so that their
# positions still refer to the nominal edge points.
INSET = 0.01 # m

def insetFrac(name, frac, normal):
    """Move each coordinate of frac lying on an edge INSET towards the inside,
    except along the axis normal to the hit face"""
    size = elements[name][1]
    f = np.array(frac, dtype=float)
    for c in range(3):
        if c == normal:
            continue
        if f[c] < 1e-9:
            f[c] += INSET / size[c]
        elif f[c] > 1 - 1e-9:
            f[c] -= INSET / size[c]
    return tuple(f)

def insetEdgePoints():
    for i, (name, frac, d) in enumerate(impacts):
        on_plate = ((name == 'wing' or name.startswith('rear_wing')) and d == '-z') \
                   or (name == 'tail' and d == '-y')
        if on_plate or name.startswith('engine'):
            impacts[i] = (name, insetFrac(name, frac, 'xyz'.index(d[1])), d) # normal = hit axis

insetEdgePoints()
# Accelerometer A2 is also placed INSET inside the trailing edge (on the upper face, normal z)
accels[0] = ('wing', insetFrac('wing', accels[0][1], 2))

# ---------------------------------------------------------------- Plot settings
# The plots are drawn in the FEM (NX) frame: X towards the right wing, Y from the tail
# to the nose, Z upwards, origin at the rear-bottom-middle of the fuselage.
# The 3D view has the same camera as the lab-frame plots (rotated by 90 degrees because
# the frame is: lab azimuth -50 -> FEM azimuth 40).
TRIMETRIC_VIEW = (25, 40)           # (elevation, azimuth) in degrees
GRAPH_DIR = 'Graphs'

# The keys stay the impact directions of the lab (colors, order); only the names change
COLORS = {'-z': 'limegreen', '+z': 'darkgreen', '-y': 'orange', '-x': 'mediumpurple'}
# Darker shade of each point color for the labels, so that a label is easily linked to its point.
# In a label gathering points of different directions, each number has its own color.
LABEL_COLORS = {'-z': '#1f8a1f', '+z': '#003d00', '-y': '#b35c00', '-x': '#4b2d91'}
# lab '-y' = +X in the FEM frame, lab '-x' = -Y (see DIR_VEC)
DIR_LABELS = {'-z': r'Impact along $-Z$', '+z': r'Impact along $+Z$',
              '-y': r'Impact along $+X$', '-x': r'Impact along $-Y$'}
ACC_COLOR = 'red'
ACC_BOX = dict(boxstyle='round,pad=0.15', fc='white', ec=ACC_COLOR, lw=0.8, alpha=0.9)

FONT_AXIS = 13          # axis labels
FONT_TICKS = 12         # numbers on the axes
FONT_LEGEND = 17
LEGEND_MS = 13          # marker size in the legend
LEGEND_NCOL = {'trimetric_view': 3, 'top_view': 3, 'side_view': 5, 'front_view': 5}
FONT_ACC = 6            # accelerometer labels A2, A3, A4 (3D view)
FONT_ACC_2D = 8    # accelerometer labels A2, A3, A4 (2D views)
ACC_OFFSET_3D = (-18, -14)  # offset (points) of the accelerometer labels in the 3D view,
                            # linked to their point by a thin red line
# Accelerometer labels, left of their point: (offset in points, vertical alignment) per 2D view
ACC_LABEL_POS = {'top_view': ((-5, -5), 'top'), 'side_view': ((-5, -5), 'top'),
                 'front_view': ((-7, 0), 'center')}
FONT_POINTS = {'trimetric_view': 5, 'top_view': 6.5, 'side_view': 8.5, 'front_view': 8.5}

S_POINT = 20            # marker area (pt^2) of a single impact point, 3D view
S_POINT_2D = 34         # same, 2D views
S_ACC = 25              # marker area of the accelerometers, 3D view
S_ACC_2D = 60           # same, 2D views

FACE_ALPHA = 0.2        # transparency of the surfaces (fill only)
LW_EDGE = 0.6           # black contours of the surfaces, same in the 3D and 2D views
# Labels placed below their point instead of above it: (view, smallest point number of the label)
LABELS_BELOW = {('front_view', 61),    # fuselage side, would hit the label of points 33-34
                ('front_view', 55), ('front_view', 56), ('front_view', 58)}  # engine bottoms
LABEL_MERGE = 0.015     # m: points closer than this (e.g. an inset point and the edge point
                        # next to it) share one label, so that their labels do not overlap
LABELS_PER_LINE = 6     # superposed points: numbers per line of their common label
DEPTH_TOL = 1e-4        # m: superposed points whose depth is within DEPTH_TOL of the
                        # foremost one are considered in the foreground too (labelled)

# 2D views, FEM axes: 0 = X, 1 = Y, 2 = Z
# (name, horizontal axis, vertical axis, figure size, invert horizontal, invert vertical,
#  depth = (axis, sign) pointing towards the viewer)
VIEWS_2D = [('top_view',   1, 0, (10, 11),  False, True,  (2, 1)),   # nose on the right, left wing up
            ('side_view',  1, 2, (15, 6.5), False, False, (0, 1)),   # seen from the right wing (+X)
            ('front_view', 0, 2, (16, 6.5), True,  False, (1, 1))]   # seen from the nose, left wing on the right
AXIS_LABELS = ['$X$ (m)', '$Y$ (m)', '$Z$ (m)']

FACES = [(0,1,3,2), (4,5,7,6), (0,1,5,4), (2,3,7,6), (0,2,6,4), (1,3,7,5)]

# ---------------------------------------------------------------- Plot helpers
def femBox(name):
    """(min corner, size) of an element in the FEM frame"""
    o, s = elements[name]
    c1, c2 = toFuselageFrame(o), toFuselageFrame(o + s)
    return np.minimum(c1, c2), np.abs(c2 - c1)

def bounds():
    """Bounding box of the whole structure in the FEM frame"""
    lo = np.min([femBox(n)[0] for n in elements], axis=0)
    hi = np.max([femBox(n)[0] + femBox(n)[1] for n in elements], axis=0)
    return lo, hi

def drawBox(ax, name, color='lightsteelblue'):
    origin, size = femBox(name)
    corners = np.array([origin + np.array(c) * size for c in product((0, 1), repeat=3)])
    polys = [corners[list(f)] for f in FACES]
    # transparency on the fill only, so that the black contours look as in the 2D views
    ax.add_collection3d(Poly3DCollection(polys, facecolors=to_rgba(color, FACE_ALPHA),
                                         edgecolors='k', lw=LW_EDGE))

def selectedImpacts(numbers=None):
    """[(number, position in the FEM frame, direction in the lab convention)]
    of the impacts to draw (all if numbers is None)"""
    numbers = range(1, len(impacts) + 1) if numbers is None else numbers
    return [(n, toFuselageFrame(toGlobal(*impacts[n - 1][:2])), impacts[n - 1][2]) for n in numbers]

def groupByPosition(points, axes, depth=None):
    """
    Group the impacts that coincide once projected on the given axes
    (all three axes for the 3D view). depth: (axis, sign) towards the viewer
    (None for the 3D view). Returns a list of (position, numbers, directions, front),
    each direction listed once, front being the numbers of the points in the
    foreground (the only ones labelled; the hidden ones keep their ring).
    """
    groups = {}
    for n, p, d in points:
        pos = p[list(axes)]
        key = tuple(np.round(pos, 3) + 0.0)
        _, nums, dirs, depths = groups.setdefault(key, (pos, [], [], []))
        nums.append(n)
        depths.append(0.0 if depth is None else depth[1] * p[depth[0]])
        if d not in dirs:
            dirs.append(d)
    out = []
    for pos, nums, dirs, depths in groups.values():
        dirs.sort(key=list(COLORS).index)
        d_max = max(depths)
        front = [n for n, dp in zip(nums, depths) if dp > d_max - DEPTH_TOL]
        out.append((pos, nums, dirs, front))
    return out

def labelClusters(groups):
    """
    Merge the labels of groups lying closer than LABEL_MERGE to each other.
    Only the foreground points of each group are labelled.
    Returns a list of (position, numbers), the position being the mean of the group positions.
    """
    clusters = [] # [anchor, positions, numbers]
    for pos, _, _, nums in groups:
        for c in clusters:
            if np.linalg.norm(pos - c[0]) < LABEL_MERGE:
                c[1].append(pos)
                c[2].extend(nums)
                break
        else:
            clusters.append([pos, [pos], list(nums)])
    return [(np.mean(ps, axis=0), nums) for _, ps, nums in clusters]

def ringSizes(k, s0):
    """
    Marker areas, from the outermost to the innermost, for k superposed impact
    directions: concentric rings, so that every direction stays visible.
    s0: area of a single point.
    """
    return [s0 * (1 + i) ** 2 for i in reversed(range(k))]

def pointLabel(nums):
    """Common label of superposed points, wrapped every LABELS_PER_LINE numbers"""
    s = [str(n) for n in sorted(nums)]
    return '\n'.join(','.join(s[i:i + LABELS_PER_LINE]) for i in range(0, len(s), LABELS_PER_LINE))

def drawLabel(ax, xy, nums, fontsize, left=False, below=False, offset=(3, 3), zorder=4):
    """
    Draw the label of the impacts nums next to xy (2D data coordinates), each number
    in the dark color of its impact direction. left: label on the left of the point
    (right-aligned) ; below: label under the point. offset: (dx, dy) in points.
    """
    nums = sorted(nums)
    colors = [LABEL_COLORS[impacts[n - 1][2]] for n in nums]
    ha, va = ('right' if left else 'left'), ('top' if below else 'bottom')
    xytext = (-offset[0] if left else offset[0], -offset[1] if below else offset[1])
    kw = dict(fontsize=fontsize, ha=ha, va=va, zorder=zorder)
    if len(set(colors)) == 1: # one color: single text, wrapped if long
        ax.annotate(pointLabel(nums), xy, xytext=xytext, textcoords='offset points',
                    color=colors[0], **kw)
        return
    # several colors: one text per number, each chained to the previous one, starting
    # from the point and going outwards (to the left for a right-aligned label)
    parts = [(str(n) + (',' if i < len(nums) - 1 else ''), c)
             for i, (n, c) in enumerate(zip(nums, colors))]
    prev = None
    for text, c in (reversed(parts) if left else parts):
        if prev is None:
            prev = ax.annotate(text, xy, xytext=xytext, textcoords='offset points', color=c, **kw)
        else: # xy as a fraction of the previous text box: its left or right edge
            prev = ax.annotate(text, (0 if left else 1, 1 if below else 0), xycoords=prev,
                               color=c, **kw)

def accLabel(i):
    """Label of the accelerometer accels[i]: A2, A3, A4"""
    return f'A{i + ACC_FIRST}'

def legendHandles(points):
    """Legend entries: the impact directions actually drawn, then the accelerometers"""
    present = {d for _, _, d in points}
    h = [Line2D([], [], ls='', marker='o', ms=LEGEND_MS, mfc=c, mec='k', mew=0.4, label=DIR_LABELS[d])
         for d, c in COLORS.items() if d in present]
    h.append(Line2D([], [], ls='', marker='s', ms=LEGEND_MS, mfc=ACC_COLOR, mec='k', mew=0.6,
                    label='Accelerometer'))
    return h

# Common export frame: the first figure exported for each view (lab2 in __main__)
# defines the axes position and the saved area; the following ones (lab1) reuse them,
# so that all the PDF of a view have the same size and the text keeps the same size
# once included in LaTeX with the same width.
_AX_POS = {}    # view -> axes position (figure fractions)
_FRAMES = {}    # view -> area saved (inches)

def save(fig, tag, view):
    """Export to Graphs/<tag>_<view>.pdf, on the frame shared by all the tags"""
    os.makedirs(GRAPH_DIR, exist_ok=True)
    if view not in _FRAMES:
        fig.canvas.draw()
        _FRAMES[view] = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.1)  # same as 'tight'
    fig.savefig(os.path.join(GRAPH_DIR, f'{tag}_{view}.pdf'), dpi=300,
                bbox_inches=_FRAMES[view])

# ---------------------------------------------------------------- Plots
def plotStructure(tag, numbers=None, labels=True, point_scale=1.0, label_scale=1.0):
    """
    3D (trimetric) view, in the FEM frame. numbers: impact points to draw (all if None).
    point_scale: size factor of the markers (diameter).
    label_scale: size factor of the labels (points, accelerometers, axis labels and ticks).
    """
    view = 'trimetric_view'
    points = selectedImpacts(numbers)
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(projection='3d')
    ax.computed_zorder = False          # keep the drawing order: boxes, outer rings, inner dots, labels
    for name in elements:
        drawBox(ax, name)

    groups = groupByPosition(points, (0, 1, 2))
    for pos, nums, dirs, _ in groups:
        for s, d in zip(ringSizes(len(dirs), S_POINT * point_scale**2), dirs):
            ax.scatter(*pos, s=s, color=COLORS[d], edgecolors='k', linewidths=0.3, depthshade=False)

    lo, hi = bounds()
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)          # true proportions
    ax.view_init(*TRIMETRIC_VIEW)
    proj = ax.get_proj()

    # point labels: placed in the projected plane (after the view is set), so that the
    # numbers of a label can have different colors
    if labels:
        for pos, nums in labelClusters(groups):
            x2, y2, _ = proj3d.proj_transform(*pos, proj)
            drawLabel(ax, (x2, y2), nums, FONT_POINTS[view] * label_scale, offset=(2, 0))

    # accelerometers: label offset from the point (in the projected plane, after the view
    # is set) and linked to it by a thin line, so that it never hides the point
    for i, (name, frac) in enumerate(accels):
        p = toFuselageFrame(toGlobal(name, frac))
        ax.scatter(*p, color=ACC_COLOR, s=S_ACC * point_scale**2, marker='s', edgecolors='k',
                   linewidths=0.6, depthshade=False)
        x2, y2, _ = proj3d.proj_transform(*p, proj)
        ax.annotate(accLabel(i), (x2, y2), xytext=ACC_OFFSET_3D, textcoords='offset points',
                    ha='right', va='top', fontsize=FONT_ACC * label_scale, fontweight='bold',
                    color='k', bbox=ACC_BOX,
                    arrowprops=dict(arrowstyle='-', color=ACC_COLOR, lw=0.8, shrinkA=0, shrinkB=3))
    for axis, lab, nb in ((ax.xaxis, AXIS_LABELS[0], 5), (ax.yaxis, AXIS_LABELS[1], 5),
                          (ax.zaxis, AXIS_LABELS[2], 3)):
        axis.set_major_locator(MaxNLocator(nb))
        axis.set_label_text(lab, fontsize=FONT_AXIS * label_scale)
    # label pads scaled too, so that larger axis labels do not overlap the ticks
    ax.xaxis.labelpad = ax.yaxis.labelpad = 12 * label_scale
    ax.zaxis.labelpad = 6 * label_scale
    ax.tick_params(labelsize=FONT_TICKS * label_scale)
    ax.legend(handles=legendHandles(points), fontsize=FONT_LEGEND, loc='upper center',
              bbox_to_anchor=(0.5, 0.95), ncol=LEGEND_NCOL[view], frameon=False)
    save(fig, tag, view)
    return fig

def plotViews(tag, numbers=None, labels=True, point_scale=1.0, label_scale=1.0):
    """
    Top, side and front views, in the FEM frame. numbers: impact points to draw (all if None).
    point_scale: size factor of the markers (diameter).
    label_scale: size factor of the labels (points, accelerometers, axis labels and ticks).
    """
    points = selectedImpacts(numbers)
    lo, hi = bounds()
    figs = []
    for view, a, b, size, inv_a, inv_b, depth in VIEWS_2D:
        fig, ax = plt.subplots(figsize=size)
        for name in elements:
            origin, sz = femBox(name)
            ax.add_patch(Rectangle((origin[a], origin[b]), sz[a], sz[b],
                                   facecolor=to_rgba('lightsteelblue', FACE_ALPHA),
                                   edgecolor='k', lw=LW_EDGE))

        groups = groupByPosition(points, (a, b), depth=depth)
        for pos, nums, dirs, _ in groups:
            for s, d in zip(ringSizes(len(dirs), S_POINT_2D * point_scale**2), dirs):
                ax.scatter(*pos, s=s, color=COLORS[d], edgecolors='k', linewidths=0.3, zorder=3)
        for pos, nums in (labelClusters(groups) if labels else []):
            # label on the outer side of its element (e.g. trailing edge points to the
            # left, leading edge points to the right), so that neighbours do not collide
            origin, sz = femBox(impacts[nums[0] - 1][0])
            sgn = -1 if inv_a else 1     # "left" is meant on the page, not in data coordinates
            left = sgn * (pos[0] - (origin[a] + sz[a] / 2)) < -1e-6
            below = (view, min(nums)) in LABELS_BELOW
            drawLabel(ax, pos, nums, FONT_POINTS[view] * label_scale, left=left, below=below)

        for i, (name, frac) in enumerate(accels):
            p = toFuselageFrame(toGlobal(name, frac))
            ax.scatter(p[a], p[b], color=ACC_COLOR, marker='s', s=S_ACC_2D * point_scale**2,
                       edgecolors='k', linewidths=0.6, zorder=5)
            offset, va = ACC_LABEL_POS[view]
            ax.annotate(accLabel(i), (p[a], p[b]), xytext=offset, textcoords='offset points',
                        ha='right', va=va, fontsize=FONT_ACC_2D * label_scale,
                        fontweight='bold', color='k',
                        bbox=ACC_BOX, zorder=6)

        ax.set_xlim(lo[a] - 0.05, hi[a] + 0.05)
        ax.set_ylim(lo[b] - 0.05, hi[b] + 0.05)
        if inv_a:
            ax.invert_xaxis()
        if inv_b:
            ax.invert_yaxis()
        ax.set_aspect('equal')
        ax.set_xlabel(AXIS_LABELS[a], fontsize=FONT_AXIS * label_scale)
        ax.set_ylabel(AXIS_LABELS[b], fontsize=FONT_AXIS * label_scale)
        ax.tick_params(labelsize=FONT_TICKS * label_scale)
        ax.grid(alpha=0.3)
        # legend above the plot, so that it never hides a point
        ax.legend(handles=legendHandles(points), fontsize=FONT_LEGEND, loc='lower center',
                  bbox_to_anchor=(0.5, 1.01), ncol=LEGEND_NCOL[view], frameon=False)
        fig.tight_layout()
        # Same axes position as the first tag exported for this view, so that the
        # content (and the text size once in LaTeX) is identical from one tag to the other
        if view in _AX_POS:
            ax.set_position(_AX_POS[view])
        else:
            _AX_POS[view] = ax.get_position().frozen()
        save(fig, tag, view)
        figs.append(fig)
    return figs
        
# ---------------------------------------------------------------- Export
def getPoints():
    """Return (ins, outs), two arrays whose rows are [Index, X, Y, Z] in meters.
    ins  : impact points 1 to 75 (inputs)
    outs : accelerometers ACC_FIRST to ACC_FIRST + 2, i.e. 2 to 4 (outputs)
    """
    ins = np.array([[i + 1, *toFuselageFrame(toGlobal(name, frac))]
                    for i, (name, frac, _) in enumerate(impacts)])
    outs = np.array([[i + ACC_FIRST, *toFuselageFrame(toGlobal(name, frac))]
                     for i, (name, frac) in enumerate(accels)])
    return ins, outs

# Impact direction (lab frame) -> unit vector in the fuselage frame
# (X: right wing, Y: rear -> front, Z: up). A '-y' impact in the lab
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
    # lab2: all the impact points, numbered ; lab1: impact point 26 only, without its
    # number, drawn larger (point and accelerometers). Same accelerometers (always labelled).
    # Both use the same label scale (points, accelerometers, axis labels and ticks).
    # lab2 comes first: it defines the common export frame of each view.
    for tag, numbers, labels, ps, ls in (('lab2', None, True, 1.0, 1.5),
                                         ('lab1', [26], False, 2.0, 1.5)):
        plotStructure(tag, numbers, labels, point_scale=ps, label_scale=ls)
        plotViews(tag, numbers, labels, point_scale=ps, label_scale=ls)
    plt.show()