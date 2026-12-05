"""Plot styling shared by every report figure (light surface, thin marks, recessive axes)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
BASE = "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3, fixed order
MUTED = "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#6aabf1", "#efefef", "#f18a8a", "#c9302f"])


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "text.color": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.labelsize": 8.5, "axes.labelcolor": INK2, "axes.edgecolor": BASE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 100, "savefig.dpi": 220, "figure.constrained_layout.use": True,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.handlelength": 1.4,
    })


def _pt_to_data(ax, pt):
    """Length of `pt` points expressed in data units along x and y (limits and layout must be final)."""
    fig = ax.figure
    px = pt * fig.dpi / 72.0
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return px * abs(x1 - x0) / bb.width, px * abs(y1 - y0) / bb.height


def bars(ax, pos, val, color=BLUE, horizontal=True, thick_pt=11.0, r_pt=3.0, labels=None, label_fmt=None, label_pad_pt=4.0, colors=None):
    """Thin bars from a zero baseline: rounded data end, square at the baseline, optional value at the tip.

    Set axis limits before calling; the figure is drawn once so point sizes convert exactly.
    """
    pos = np.asarray(pos, dtype=float)
    val = np.asarray(val, dtype=float)
    ax.figure.canvas.draw()
    dx, dy = _pt_to_data(ax, 1.0)
    for i, (p, v) in enumerate(zip(pos, val)):
        if not np.isfinite(v) or v == 0:
            continue
        c = colors[i] if colors is not None else color
        s = 1.0 if v > 0 else -1.0
        if horizontal:
            h = thick_pt * dy / 2
            rx, ry = min(r_pt * dx, abs(v)), min(r_pt * dy, h)
            verts = [(0, p - h), (v - s * rx, p - h), (v, p - h), (v, p - h + ry), (v, p + h - ry), (v, p + h), (v - s * rx, p + h), (0, p + h), (0, p - h)]
        else:
            h = thick_pt * dx / 2
            rx, ry = min(r_pt * dx, h), min(r_pt * dy, abs(v))
            verts = [(p - h, 0), (p - h, v - s * ry), (p - h, v), (p - h + rx, v), (p + h - rx, v), (p + h, v), (p + h, v - s * ry), (p + h, 0), (p - h, 0)]
        codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(verts, codes), facecolor=c, edgecolor="none", zorder=3))
        if label_fmt is not None or labels is not None:
            txt = labels[i] if labels is not None else label_fmt(v)
            if horizontal:
                ax.text(v + s * label_pad_pt * dx, p, txt, va="center", ha="left" if s > 0 else "right", fontsize=8, color=INK, zorder=4)
            else:
                ax.text(p, v + s * label_pad_pt * dy, txt, va="bottom" if s > 0 else "top", ha="center", fontsize=8, color=INK, zorder=4)


def cat_axis(ax, labels, horizontal=True):
    """Category axis without gridlines along the category direction."""
    n = len(labels)
    if horizontal:
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels)
        ax.set_ylim(n - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelcolor=INK)
    else:
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, n - 0.4)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelcolor=INK)


def line(ax, x, y, color=BLUE, label=None, markers=True, **kw):
    """2px line; markers carry a surface-coloured ring so they stay legible where they overlap."""
    return ax.plot(x, y, color=color, lw=1.6, marker="o" if markers else None, ms=6.5, mec=SURFACE, mew=1.4, label=label, zorder=3, **kw)


def ref_line(ax, value, text, horizontal=True, loc=0.99):
    """Solid hairline reference with a short text label in secondary ink."""
    if horizontal:
        ax.axhline(value, color=BASE, lw=1.0, zorder=2)
        ax.text(loc, value, " " + text, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5, color=INK2)
    else:
        ax.axvline(value, color=BASE, lw=1.0, zorder=2)
        ax.text(value, loc, " " + text, transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7.5, color=INK2)


def heatmap(ax, table, fmt="{:.0%}", cmap=SEQ_CMAP, vmin=None, vmax=None, cbar_label=None, annotate=True, center_white=None):
    """Annotated matrix with a slim scale legend; 2px surface gaps between cells."""
    a = table.to_numpy(dtype=float)
    vmin = np.nanmin(a) if vmin is None else vmin
    vmax = np.nanmax(a) if vmax is None else vmax
    im = ax.pcolormesh(a, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors=SURFACE, linewidth=1.5)
    ax.set_xticks(np.arange(a.shape[1]) + 0.5)
    ax.set_xticklabels(table.columns)
    ax.set_yticks(np.arange(a.shape[0]) + 0.5)
    ax.set_yticklabels(table.index)
    ax.invert_yaxis()
    ax.grid(False)
    ax.tick_params(labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                if np.isfinite(a[i, j]):
                    frac = (a[i, j] - vmin) / max(vmax - vmin, 1e-12)
                    dark = abs(frac - 0.5) > 0.22 if center_white is None else frac > 0.5
                    if cmap is SEQ_CMAP:
                        dark = frac > 0.45
                    ax.text(j + 0.5, i + 0.5, fmt.format(a[i, j]), ha="center", va="center", fontsize=7.5, color="#ffffff" if dark else INK)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, length=0)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=8, color=INK2)
    return im


def pct(v, digits=0):
    return f"{v * 100:.{digits}f}%"


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
