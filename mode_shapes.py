#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 19:30:50 2026
"""

# This code has been generated with the help of Claude Sonnet 5.5 (Anthropic),
# to gain time on this tedious rather unimportant task with respect to the
# understanding of the course itself, that is plotting the mode shapes in a clear way.

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from matplotlib import cm, colors, colormaps

from geometry_points import elements, impacts, toGlobal, bounds

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
AXIS = {'x': 0, 'y': 1, 'z': 2}
DEFAULT_VIEW = (25, -50)    # cavalier view (elevation, azimuth), in degrees

# Impact directions whose engine faces get a diagonal: sides ('-y') and bottom ('+z').
# The front face ('-x') is left out.
ENGINE_DIAG_DIRECTIONS = ('-y', '+z')

FIG_SIZE = (4.0, 2.0)       # one mode: width, height in inches (2:1, fits a 2 x 4 grid)
CAV_RECT = [0.0, 0.0, 0.68, 1.0]        # cavalier axes, in figure fractions
ARG_RECT = [0.72, 0.20, 0.27, 0.54]     # Argand axes: 0.27*4 in = 0.54*2 in -> square
BOX_ZOOM = 1.6              # zoom of the 3D box inside its axes (too large: gets cut)

# Font sizes
FONT_LABEL = 11             # colorbar label
FONT_TICKS = 10             # colorbar ticks

# Marker sizes
S_COLOR = 4                 # coloured measured points (3D view)
S_ARGAND = 8                # points of the Argand diagram

# Line widths
LW_BLACK = 0.7              # deformed grid, diagonals included

N_LEVELS = 12
CMAP = colormaps['jet'].resampled(N_LEVELS)
NORM = colors.Normalize(-1, 1)


# Zone (inches) in which the cavalier view is fitted: x0, y0, x1, y1 (figure is FIG_SIZE)
CAV_TARGET = (0.02, 0.02, 2.82, 1.98)


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def isFlat(name):
    """Thin plates, whose measured points are all considered in one common plane"""
    return name in ('wing', 'tail') or name.startswith('rear_wing')


def flatten(name, p):
    """Project a point of a thin plate onto its mid-plane (thickness axis = smallest size)"""
    if isFlat(name):
        origin, size = elements[name]
        c = int(np.argmin(size))
        p = np.array(p, dtype=float)
        p[c] = origin[c] + size[c] / 2
    return p


def edges(name):
    """Edges of the bounding box of an element (undeformed reference frame)"""
    origin, size = elements[name]
    c = [origin + np.array([i, j, k]) * size for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    return [(c[a], c[a + s]) for s in (1, 2, 4) for a in range(8) if not a & s]


def measuredGrid():
    """
    Nodes = distinct measured positions. Impacts at the same position (after
    flattening the thin plates onto their mid-plane) share one node, whose
    displacement is the sum of the measured components.
    Links join neighbouring nodes of the same element along x, y or z,
    so that the measured points form a grid of rectangles.
    Returns nodes (n, 3), node_of (impact -> node), links and elem_of (node -> element).
    """
    ref = np.array([flatten(imp[0], toGlobal(*imp[:2])) for imp in impacts])
    nodes, node_of = np.unique(np.round(ref, 3) + 0.0, axis=0, return_inverse=True)
    node_of = node_of.ravel()
    elem_of = [None] * len(nodes)
    for i, (name, _, _) in enumerate(impacts):
        elem_of[node_of[i]] = elem_of[node_of[i]] or name

    links = set()
    for c in range(3):
        others = [a for a in range(3) if a != c]
        groups = {}
        for n, p in enumerate(nodes):
            groups.setdefault((elem_of[n], tuple(p[others])), []).append(n)
        for g in groups.values():
            g = sorted(g, key=lambda n: nodes[n, c])
            links.update((g[i], g[i + 1]) for i in range(len(g) - 1))
    return nodes, node_of, sorted(links), elem_of


def engineDiagonals(node_of):
    """
    Diagonals of the engines: on each face (except the front one), the 3 measured
    points lie along a diagonal of the face, so they are linked one after the other.
    The impacts are listed in order along the diagonal in geometry_points.py.
    """
    diags = set()
    for name in elements:
        if not name.startswith('engine'):
            continue
        for d in ENGINE_DIAG_DIRECTIONS:
            idx = [i for i, (n, _, dd) in enumerate(impacts) if n == name and dd == d]
            for a, b in zip(idx[:-1], idx[1:]):
                if node_of[a] != node_of[b]:
                    diags.add((int(node_of[a]), int(node_of[b])))
    return sorted(diags)


def impactDirections():
    """Unit vector (n_impacts, 3) of the measurement direction of each impact"""
    dirs = np.zeros((len(impacts), 3))
    for i, (_, _, d) in enumerate(impacts):
        dirs[i, AXIS[d[1]]] = 1 if d[0] == '+' else -1
    return dirs


def interpolate(P, v, Q):
    """
    Interpolate the values v known at the in-plane positions P (m, 2) at the positions Q.
    - one known point: constant value;
    - known points aligned on a line: 1D linear interpolation along that line
      (constant beyond the end points), so the new points sit on the same
      displacement line as their neighbours;
    - otherwise: 2D linear interpolation, nearest neighbour outside the convex hull.
    """
    if len(P) == 1:
        return np.full(len(Q), v[0])
    c = P.mean(axis=0)
    _, s, vt = np.linalg.svd(P - c)
    if len(P) < 3 or s[-1] <= 1e-6 * s[0]:
        t = (P - c) @ vt[0]
        order = np.argsort(t)
        return np.interp((Q - c) @ vt[0], t[order], v[order])
    out = LinearNDInterpolator(P, v)(Q)
    nan = np.isnan(out)
    if nan.any():
        out[nan] = NearestNDInterpolator(P, v)(Q[nan])
    return out


class Structure:
    """Undeformed geometry, computed once and shared by all the modes"""

    def __init__(self, amplitude):
        self.nodes, self.node_of, self.links, elem_of = measuredGrid()
        self.diags = engineDiagonals(self.node_of)
        self.dirs = impactDirections()
        self.axis_of = np.argmax(np.abs(self.dirs), axis=1)      # measured axis of each impact

        # Thin plates: nodes of each plate, and the two in-plane axes
        self.flat_groups = []
        for name in elements:
            if isFlat(name):
                idx = np.array([n for n in range(len(self.nodes)) if elem_of[n] == name])
                thickness = int(np.argmin(elements[name][1]))
                plane = [a for a in range(3) if a != thickness]
                if len(idx):
                    self.flat_groups.append((idx, plane))
        self.edge_lines = [e for name in elements for e in edges(name)]
        lo, hi = bounds()
        self.lo, self.hi = lo - amplitude, hi + amplitude
        self.amplitude = amplitude

    def deformed(self, psi):
        """Deformed nodes, segments and measured points for the real mode shape psi"""
        U = np.zeros_like(self.nodes)
        measured = np.zeros(self.nodes.shape, dtype=bool)         # (node, axis) actually measured
        for i in range(len(impacts)):
            U[self.node_of[i]] += psi[i] * self.dirs[i]
            measured[self.node_of[i], self.axis_of[i]] = True

        # Thin plates: a node lacking a component (e.g. measured along x only) gets it
        # interpolated from the neighbouring nodes where it was measured.
        for idx, plane in self.flat_groups:
            P = self.nodes[idx][:, plane]
            for c in range(3):
                known = measured[idx, c]
                if known.any() and not known.all():
                    U[idx[~known], c] = interpolate(P[known], U[idx[known], c], P[~known])

        peak = np.linalg.norm(U, axis=1).max()
        scale = self.amplitude / peak if peak > 0 else 0
        nodes_def = self.nodes + scale * U
        segments = [(nodes_def[a], nodes_def[b]) for a, b in self.links + self.diags]
        points = nodes_def[self.node_of]            # one point per impact
        return segments, points


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def drawStructure(ax, view, struct, def_segments, pts_def, psi_n):
    """Draw the reference frame/grid and the deformed measured grid on a 3D axis"""
    ax.add_collection3d(Line3DCollection(struct.edge_lines, colors='gray',
                                         lw=0.4, linestyles='dotted', alpha=0.6))
    ax.add_collection3d(Line3DCollection(def_segments, colors='k', lw=LW_BLACK))
    ax.scatter(*pts_def.T, c=psi_n, cmap=CMAP, norm=NORM,
               s=S_COLOR, edgecolor='k', linewidths=0.15, depthshade=False)
    ax.set_xlim(struct.lo[0], struct.hi[0])
    ax.set_ylim(struct.lo[1], struct.hi[1])
    ax.set_zlim(struct.lo[2], struct.hi[2])
    ax.set_box_aspect(struct.hi - struct.lo, zoom=BOX_ZOOM)
    ax.view_init(*view)
    ax.set_axis_off()
    # Let the drawing overflow its axes instead of being cut at the border
    for artist in ax.collections:
        artist.set_clip_on(False)


def drawArgand(ax, z, psi_n):
    """Polar Argand diagram of the raw complex mode shape z (true moduli, no radial labels)"""
    r, th = np.abs(z), np.angle(z)
    rmax = 1.05 * r.max()
    for ri, ti in zip(r, th):
        ax.plot([0, ti], [0, ri], color='gray', lw=0.3)
    ax.scatter(th, r, c=psi_n, cmap=CMAP, norm=NORM,
               s=S_ARGAND, edgecolor='k', linewidths=0.2, zorder=3)
    alpha = 0.5 * np.angle(np.sum(z**2))               # rotation axis used for Psi
    for a in (alpha, alpha + np.pi):
        ax.plot([a, a], [0, rmax], 'k--', lw=0.7)
    ax.set_rlim(0, rmax)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.grid(lw=0.3)

def fitAxes(fig, ax, target, fit=None):
    """
    Move and scale a 3D axis so that its drawn content fills target (inches).
    The content is measured on a rendered image (non-white pixels). fit = (s, dx, dy)
    from a previous call is applied as is, to keep the same scale for several modes.
    Returns fit.
    """
    W, H = fig.get_size_inches()
    pos = ax.get_position()
    aw, ah = pos.width * W, pos.height * H
    acx, acy = pos.x0 * W + aw / 2, pos.y0 * H + ah / 2
    tx0, ty0, tx1, ty1 = target

    if fit is None:
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        ink = (img < 250).any(axis=2)
        if not ink.any():
            return None
        rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
        dpi, n_rows = fig.dpi, img.shape[0]
        cx0, cx1 = cols[0] / dpi, (cols[-1] + 1) / dpi
        cy0, cy1 = (n_rows - rows[-1] - 1) / dpi, (n_rows - rows[0]) / dpi
        s = min((tx1 - tx0) / (cx1 - cx0), (ty1 - ty0) / (cy1 - cy0))
        # new centre of the axis, so that the content centre lands on the target centre
        dx = (tx0 + tx1) / 2 - s * ((cx0 + cx1) / 2 - acx) - acx
        dy = (ty0 + ty1) / 2 - s * ((cy0 + cy1) / 2 - acy) - acy
        fit = (s, dx, dy)

    s, dx, dy = fit
    ax.set_position([(acx + dx - s * aw / 2) / W, (acy + dy - s * ah / 2) / H,
                     s * aw / W, s * ah / H])
    return fit

def makeColorbar():
    """Vertical colour legend, in its own figure"""
    fig = plt.figure(figsize=(1.0, 5.0))
    cax = fig.add_axes([0.15, 0.03, 0.25, 0.94])
    cb = fig.colorbar(cm.ScalarMappable(NORM, CMAP), cax=cax, orientation='vertical',
                      ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(labelsize=FONT_TICKS)
    cb.set_label('Normalised displacement', fontsize=FONT_LABEL)
    return fig


def normalise(psi):
    """Mode shape scaled to [-1, 1] (signed)"""
    return psi / (np.max(np.abs(psi)) or 1)


def resolveViews(views, N_m):
    """One cavalier viewpoint (elev, azim) per mode, see plotModeShapes"""
    if views is None:
        return [DEFAULT_VIEW] * N_m
    if isinstance(views, dict):
        return [views.get(k, DEFAULT_VIEW) for k in range(N_m)]
    if len(views) == 2 and np.isscalar(views[0]):
        return [tuple(views)] * N_m
    assert len(views) == N_m, 'views: one (elev, azim) per mode'
    return [tuple(v) for v in views]


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plotModeShapes(Psi, Z, amplitude=0.08, views=None):
    """
    Build one figure per mode (cavalier view + Argand diagram, no title: the
    caption is written in LaTeX) and one figure for the colorbar. Nothing is
    saved or shown. Returns (figs, fig_cbar), e.g. to export them:
        for i, fig in enumerate(figs, 1): fig.savefig(f'Graphs/modes/mode_{i}.pdf')
        fig_cbar.savefig('Graphs/modes/colorbar.pdf', bbox_inches='tight', pad_inches=0.02)

    Psi (75 x N_m): real mode shapes, rows ordered as the impact points
    Z (75 x N_m): raw complex mode shapes (Argand diagram)
    amplitude: largest displacement drawn, in m (visual scaling only)
    views: cavalier viewpoint(s) (elevation, azimuth) in degrees. Either
           - None: default view for every mode,
           - a tuple (elev, azim): same view for every mode,
           - a list of N_m tuples: one view per mode,
           - a dict {k: (elev, azim)}, k = 0-based mode index; modes not
             listed use the default view.
    """
    Psi, Z = np.asarray(Psi), np.asarray(Z)
    assert Psi.shape[0] == len(impacts), 'one row of Psi per impact point'
    assert Z.shape == Psi.shape, 'Z and Psi must have the same shape'
    N_m = Psi.shape[1]
    view_of = resolveViews(views, N_m)
    struct = Structure(amplitude)

    figs = []
    fits = {}                                   # one fit per viewpoint, shared by the modes
    for k in range(N_m):
        psi_n = normalise(Psi[:, k])
        segments, points = struct.deformed(Psi[:, k])

        fig = plt.figure(figsize=FIG_SIZE)
        ax_cav = fig.add_axes([0.0, 0.0, 0.68, 1.0], projection='3d')
        drawStructure(ax_cav, view_of[k], struct, segments, points, psi_n)
        fits[view_of[k]] = fitAxes(fig, ax_cav, CAV_TARGET, fits.get(view_of[k]))

        ax_arg = fig.add_axes(ARG_RECT, projection='polar')
        drawArgand(ax_arg, Z[:, k], psi_n)
        figs.append(fig)

    return figs, makeColorbar()