"""Figures of a trained example: PINN prediction vs reference solution.

    python Evaluation/plotter.py Examples/1D/Wet_Dam_Break
    python Evaluation/plotter.py Examples/2D/Circular_Dam_Break --y 5
    python Evaluation/plotter.py Examples/2D/Dam_Break_exp_hump_Friction --view contours

The script reads predictions.pkl and config.py from the example folder and finds out
whether the example is 1D/2D and whether it has a bed. Views:
    profiles  (1D)  w (or h) and hu along x at three times
    surface   (2D)  3D view of the free surface over the bed, PINN row and reference row
    cross     (2D)  w along a line y = const (or x = const) at four times
    contours  (2D)  top view of h (or w) with dense contour levels
Without --view, a 1D example gives profiles and a 2D example gives surface and cross section.
Each figure is saved as a PDF in the example folder."""

import os
import sys
import pickle
import argparse
import importlib.util

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


REF_COLOR, PINN_COLOR = "#003f5c", "#2f9ed8"          # w: reference solid, PINN dashed
HU_REF_COLOR, HU_PINN_COLOR = "#8c2d04", "#e07a1f"    # hu
BED_FILL, BED_LINE = "#8B4513", "#5a2d0c"             # bed in the line plots
BED_COLOR, BED_EDGE = "#cbb894", "#a89568"            # bed in the 3D view
DRY_THRESHOLD = 1e-3                                  # a cell is dry when h <= 1e-3
SHALLOW_WATER = LinearSegmentedColormap.from_list(
    "shallow_water", [(0.00, "#05203c"), (0.25, "#0b4f73"), (0.50, "#1c7fa8"),
                      (0.72, "#46b3c9"), (0.88, "#9fe3df"), (1.00, "#e8fbf6")])


# ----------------------------------------------------------------------------
# Example data
# ----------------------------------------------------------------------------

class Example:
    """Predictions, reference, grid and bed of one trained example."""

    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.name = os.path.basename(self.folder.rstrip(os.sep))
        for f in ("predictions.pkl", "config.py"):
            if not os.path.exists(os.path.join(self.folder, f)):
                raise FileNotFoundError(f"No {f} in {self.folder}")
        with open(os.path.join(self.folder, "predictions.pkl"), "rb") as f:
            d = pickle.load(f)
        field = lambda k: np.real(np.asarray(d[k]))
        self.h_ref, self.h_pred = field("h_ref"), field("h_pred")
        self.u_ref, self.u_pred = field("u_ref"), field("u_pred")
        self.t = np.asarray(d["t"]).ravel()
        self.x = np.asarray(d["x"]).ravel()
        self.dim = 2 if "y" in d else 1
        if self.dim == 2:
            self.y = np.asarray(d["y"]).ravel()
            self.v_ref, self.v_pred = field("v_ref"), field("v_pred")
        # Predictions of a run with time windows may miss the last time level.
        n = self.h_ref.shape[0]
        for k in ("h_pred", "u_pred") + (("v_pred",) if self.dim == 2 else ()):
            a = getattr(self, k)
            if a.shape[0] < n:
                setattr(self, k, np.concatenate([a, np.repeat(a[-1:], n - a.shape[0], axis=0)]))
        self.b = self._bed()
        self.has_bed = not np.allclose(self.b, self.b.flat[0])

    def _bed(self):
        """Bed elevation b on the grid, from physics.bed_fn of the example's config.py (flat if unset)."""
        sys.path.insert(0, self.folder)
        import jax.numpy as jnp
        spec = importlib.util.spec_from_file_location("config", os.path.join(self.folder, "config.py"))
        config = importlib.util.module_from_spec(spec); spec.loader.exec_module(config)
        bed_fn = getattr(getattr(config.get_config(), "physics", None), "bed_fn", None)
        grid = [self.x] if self.dim == 1 else np.meshgrid(self.x, self.y, indexing="ij")
        b = np.asarray(bed_fn(*map(jnp.asarray, grid))) if callable(bed_fn) else 0.0
        return np.full_like(grid[0], float(b)) if np.ndim(b) == 0 else b

    def nearest(self, times):
        return [int(np.argmin(np.abs(self.t - s))) for s in times]

    def first_middle_last(self):
        t0, tf = self.t.min(), self.t.max()
        return self.nearest([t0, 0.5 * (t0 + tf), tf])

    def out(self, tag):
        return os.path.join(self.folder, f"{self.name}_{tag}.pdf")


# ----------------------------------------------------------------------------
# Common style
# ----------------------------------------------------------------------------

def set_fonts(size, label, title, tick, legend=None, line=None):
    style = {"font.size": size, "axes.labelsize": label, "axes.titlesize": title,
             "xtick.labelsize": tick, "ytick.labelsize": tick, "axes.labelweight": "bold",
             "axes.titleweight": "bold", "font.weight": "bold", "mathtext.fontset": "cm",
             "font.family": "serif"}
    if legend:
        style["legend.fontsize"] = legend
    if line:
        style["axes.linewidth"] = line
    plt.rcParams.update(style)


def bold_ticks(ax):
    labels = ax.get_xticklabels() + ax.get_yticklabels()
    if hasattr(ax, "zaxis"):
        labels += ax.get_zticklabels()
    for lbl in labels:
        lbl.set_fontweight("bold")


def clean_ticks(ax, ndecimals=1, nbins=5, sci_threshold=0.05):
    """Fixed-decimal ticks, scientific notation when the y data are tiny."""
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    ax.xaxis.set_major_formatter(FormatStrFormatter(f"%.{ndecimals}f"))
    lines = ax.get_lines()
    ydata = np.concatenate([np.asarray(l.get_ydata()) for l in lines]) if lines else np.array([0.0])
    ydata = ydata[np.isfinite(ydata)]
    span = float(np.nanmax(ydata) - np.nanmin(ydata)) if ydata.size else 0.0
    largest = float(np.nanmax(np.abs(ydata))) if ydata.size else 0.0
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))
    if span < sci_threshold and largest < sci_threshold:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.1e}"))
    else:
        ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{ndecimals}f"))


def frame(ax, width=2.2):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(width); spine.set_color("black")
    ax.tick_params(width=2.0, length=6, direction="in", top=True, right=True)


def y_stretch_for(x, y, override=None, min_aspect=0.3):
    """Display stretch of y, so a long, thin domain (the laboratory flume) is not a thin strip."""
    if override is not None:
        return float(override)
    return max(1.0, min_aspect / ((y.max() - y.min()) / (x.max() - x.min())))


# The text of each figure is scaled so that, at the width the figure has in the paper,
# axis labels are 10 pt, tick labels 9 pt and legends 7 pt.
TEXTWIDTH_PT = 468.0
LABEL_PT, TICK_PT, LEGEND_PT = 10.0, 9.0, 7.0


def _set_legend_size(lg, size):
    lg._fontsize = size
    lg.prop.set_size(size)
    for t in lg.get_texts():
        t.set_fontsize(size)


def _set_text_sizes(fig, f):
    label, tick = LABEL_PT * f, TICK_PT * f
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None:
            ax.yaxis.label.set_fontsize(label); ax.xaxis.label.set_fontsize(label)
            ax.tick_params(axis="y", labelsize=tick)
            ax.yaxis.get_offset_text().set_fontsize(tick)
            continue
        axes = [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, "zaxis") else [])
        for a in axes:
            a.label.set_fontsize(label)
            for t in a.get_ticklabels():
                t.set_fontsize(tick)
        ax.tick_params(axis="both", labelsize=tick)
        if hasattr(ax, "zaxis"):
            ax.tick_params(axis="z", labelsize=tick)
        for t in (ax.title, ax._left_title, ax._right_title):
            t.set_fontsize(label)
        for t in ax.texts:
            t.set_fontsize(tick)
        for c in ax.get_children():
            if isinstance(c, Legend):
                _set_legend_size(c, LEGEND_PT * f)
        for a in axes:
            a.get_offset_text().set_fontsize(tick)
    for t in fig.texts:
        t.set_fontsize(label)
    for lg in fig.legends:
        _set_legend_size(lg, LEGEND_PT * f)


def _thin_ticks(fig):
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None:
            continue
        if hasattr(ax, "zaxis"):
            for a, n in ((ax.xaxis, 3), (ax.yaxis, 1), (ax.zaxis, 2)):
                a.set_major_locator(MaxNLocator(nbins=n))
                a.set_major_formatter(FormatStrFormatter("%g"))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))


def _one_legend_on_top(fig):
    """Replace the panel legends by one legend above the figure; entries with the same
    label (e.g. Reference for w and for hu) share one entry."""
    order, groups = [], {}
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is None:
            continue
        for h, t in zip(lg.legend_handles, lg.get_texts()):
            if t.get_text() not in groups:
                order.append(t.get_text()); groups[t.get_text()] = []
            groups[t.get_text()].append(h)
        lg.remove()
    if not order:
        return None
    handles = [tuple(groups[l]) if len(groups[l]) > 1 else groups[l][0] for l in order]
    fig.canvas.draw()
    top = max(a.get_tightbbox(fig.canvas.get_renderer()).y1 for a in fig.axes) / fig.bbox.height
    return fig.legend(handles, order, loc="lower center", bbox_to_anchor=(0.5, top), ncol=len(order),
                      frameon=False, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
                      handlelength=3.0, columnspacing=1.6)


def fit_text_to_paper(fig, frac=0.95, legend_on_top=False, relayout=False):
    """frac is the \\includegraphics width as a fraction of \\textwidth; relayout reruns
    tight_layout after each rescaling."""
    _thin_ticks(fig)
    f = 1.0
    for _ in range(3):
        _set_text_sizes(fig, f)
        if relayout:
            fig.tight_layout()
        fig.canvas.draw()
        f = fig.get_tightbbox(fig.canvas.get_renderer()).width * 72.0 / (frac * TEXTWIDTH_PT)
    _set_text_sizes(fig, f)
    if relayout:
        fig.tight_layout()
    if legend_on_top:
        lg = _one_legend_on_top(fig)
        if lg is not None:
            _set_legend_size(lg, LEGEND_PT * f)


def save(fig, path, **kwargs):
    fig.savefig(path, bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)
    print(f"Saved -> {path}")


# ----------------------------------------------------------------------------
# Views
# ----------------------------------------------------------------------------

def profiles(ex):
    """1D: w (or h) in the top row and hu in the bottom row, at the first, middle and last time."""
    set_fonts(17, 26, 22, 15, legend=14, line=2.2)
    b, x = ex.b, ex.x
    top_ref, top_pred = ex.h_ref + b[None, :], ex.h_pred + b[None, :]
    hu_ref, hu_pred = ex.h_ref * ex.u_ref, ex.h_pred * ex.u_pred
    idx = ex.first_middle_last()
    bed_label = r"Bed $\mathbfit{b(x)}$" if ex.has_bed else "Bed (flat)"
    lw = 3.2

    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    fig.patch.set_facecolor("white")
    # One hu scale for all times, so the t = 0 panel is not zoomed onto tiny values.
    hu_all = np.concatenate([hu_ref[idx].ravel(), hu_pred[idx].ravel()])
    hu_lo, hu_hi = float(hu_all.min()), float(hu_all.max())
    hu_pad = 0.05 * (hu_hi - hu_lo)

    for col, k in enumerate(idx):
        a = ax[0, col]
        a.fill_between(x, b, b.min() - 0.05, color=BED_FILL, alpha=0.35, zorder=1, label=bed_label)
        a.plot(x, b, color=BED_LINE, linewidth=2.0, zorder=2)
        a.plot(x, top_ref[k], color=REF_COLOR, linewidth=lw, zorder=3, label="Reference")
        a.plot(x, top_pred[k], color=PINN_COLOR, linewidth=lw, linestyle="--", zorder=4, label="PINN")
        a.set_title(rf"$\mathbfit{{t}} = \mathbf{{{ex.t[k]:.2f}}}$", fontsize=24, fontweight="bold", pad=10)
        y_bottom = b.min() - 0.05
        y_top = max(top_ref[k].max(), top_pred[k].max())
        a.set_ylim(y_bottom, y_top + 0.05 * (y_top - y_bottom))
        clean_ticks(a); bold_ticks(a)

        a = ax[1, col]
        a.plot(x, hu_ref[k], color=HU_REF_COLOR, linewidth=lw, label="Reference")
        a.plot(x, hu_pred[k], color=HU_PINN_COLOR, linewidth=lw, linestyle="--", label="PINN")
        a.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
        a.set_xlabel(r"$\mathbfit{x}$")
        a.set_ylim(hu_lo - hu_pad, hu_hi + hu_pad)
        clean_ticks(a, sci_threshold=0.05 * max(abs(hu_lo), abs(hu_hi)) if col else 0.05)
        if col == 0:
            a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        bold_ticks(a)

    ax[0, 0].set_ylabel(r"$\mathbfit{w}$" if ex.has_bed else r"$\mathbfit{h}$")
    ax[1, 0].set_ylabel(r"$\mathbfit{hu}$")
    for a in ax.ravel():
        frame(a)
    ax[0, 0].legend(handles=[Line2D([0], [0], color=REF_COLOR, lw=lw, label="Reference"),
                             Line2D([0], [0], color=PINN_COLOR, lw=lw, linestyle="--", label="PINN"),
                             Line2D([0], [0], color=BED_FILL, lw=8, alpha=0.35, label=bed_label)],
                    frameon=True, edgecolor="black", facecolor="white", loc="best")
    ax[1, 0].legend(handles=[Line2D([0], [0], color=HU_REF_COLOR, lw=lw, label="Reference"),
                             Line2D([0], [0], color=HU_PINN_COLOR, lw=lw, linestyle="--", label="PINN")],
                    frameon=True, edgecolor="black", facecolor="white", loc="best")
    plt.tight_layout()
    fit_text_to_paper(fig, frac=0.95, legend_on_top=True)
    save(fig, ex.out("profiles"))


def cross(ex, y_at=None, x_at=None, times=None):
    """2D: w along y = y_at (or x = x_at), at four times (default 0, T/4, T/2, T)."""
    set_fonts(17, 22, 22, 16, legend=15, line=2.2)
    if x_at is None and y_at is None:
        y_at = float(0.5 * (ex.y.min() + ex.y.max()))
    w_ref, w_pred = ex.h_ref + ex.b[None], ex.h_pred + ex.b[None]
    if times is None:
        T = float(ex.t.max() - ex.t.min())
        idx = ex.nearest(ex.t.min() + np.array([0.0, 0.25, 0.5, 1.0]) * T)
        labels = ["0", "T/4", "T/2", "T"]
    else:
        idx = ex.nearest(times)
        labels = [f"{ex.t[k]:.3g}" for k in idx]

    if x_at is not None:
        j = int(np.argmin(np.abs(ex.x - x_at)))
        bed, ref, pred, s, s_label, tag = ex.b[j, :], w_ref[:, j, :], w_pred[:, j, :], ex.y, "y", f"x{x_at:g}"
    else:
        j = int(np.argmin(np.abs(ex.y - y_at)))
        bed, ref, pred, s, s_label, tag = ex.b[:, j], w_ref[:, :, j], w_pred[:, :, j], ex.x, "x", f"y{y_at:g}"

    fig, axes = plt.subplots(1, len(idx), figsize=(5.0 * len(idx), 5.4), sharey=True)
    fig.patch.set_facecolor("white")
    for n, (a, k) in enumerate(zip(axes, idx)):
        a.fill_between(s, bed.min() - 0.05, bed, color=BED_FILL, alpha=0.35, label="Bed", zorder=1)
        a.plot(s, bed, color=BED_LINE, linewidth=2.0, zorder=2)
        a.plot(s, ref[k], color=REF_COLOR, linewidth=2.5, label="Reference", zorder=4)
        a.plot(s, pred[k], color=PINN_COLOR, linewidth=2.5, linestyle="--", label="PINN", zorder=4)
        a.set_xlabel(rf"$\mathbfit{{{s_label}}}$", fontsize=26, fontweight="bold")
        if n == 0:
            a.set_ylabel(r"$\mathbfit{w}$", fontsize=26, fontweight="bold")
        a.set_title(rf"$\mathbfit{{t}}=\mathbfit{{{labels[n]}}}$", fontsize=24, fontweight="bold", pad=10)
        a.grid(False); frame(a); bold_ticks(a)
        clean_ticks(a, ndecimals=2)
    lg = axes[0].legend(loc="best", frameon=True, framealpha=1.0, facecolor="white", edgecolor="black",
                        fontsize=15, handletextpad=0.6, borderpad=0.6)
    lg.get_frame().set_linewidth(1.8)
    fig.tight_layout()
    fit_text_to_paper(fig, frac=0.95, legend_on_top=True)
    save(fig, ex.out(f"cross_{tag}".replace(".", "p").replace("-", "m")))


def surface(ex, times=None, cmap=None, elev=25.0, azim=-65.0, y_stretch=None, filled=False, xlim=None):
    """2D: 3D view of w over the bed, PINN row and reference row, at three times.
    filled=True draws the water and the dry bed as one closed solid (laboratory figure)."""
    set_fonts(14, 16, 15, 11)
    cmap = plt.get_cmap(cmap) if cmap else (plt.get_cmap("jet") if filled else SHALLOW_WATER)
    x, y, b = ex.x, ex.y, ex.b
    X, Y = np.meshgrid(x, y, indexing="ij")
    w_pred, w_ref = ex.h_pred + b[None], ex.h_ref + b[None]
    dry_pred, dry_ref = ex.h_pred <= DRY_THRESHOLD, ex.h_ref <= DRY_THRESHOLD
    if filled and elev == 25.0:
        elev = 40.0
    if xlim is not None:
        ix = np.where((x >= xlim[0]) & (x <= xlim[1]))[0]
        x, X, Y, b = x[ix], X[ix], Y[ix], b[ix]
        w_pred, w_ref, dry_pred, dry_ref = w_pred[:, ix], w_ref[:, ix], dry_pred[:, ix], dry_ref[:, ix]
    idx = ex.nearest(times) if times is not None else ex.first_middle_last()

    vmin = float(min(np.nanmin(w_pred[idx]), np.nanmin(w_ref[idx])))
    vmax = float(max(np.nanmax(w_pred[idx]), np.nanmax(w_ref[idx])))
    if filled:
        vmin = 0.0
    zmin, zmax = float(min(b.min(), vmin)), vmax
    x_span = float(x.max() - x.min()) or 1.0
    y_span = (float(y.max() - y.min()) or 1.0) * y_stretch_for(x, y, y_stretch)
    largest = max(x_span, y_span)
    nbins = lambda span: max(3, min(6, int(round(6 * span / largest))))
    x_nbins, y_nbins = nbins(x_span), (3 if y_span < 0.5 * largest else nbins(y_span))

    rows = [("PINN", w_pred, dry_pred), ("Reference", w_ref, dry_ref)]
    fig = plt.figure(figsize=(4.6 * len(idx), 4.7))
    fig.patch.set_facecolor("white")
    mappable, first_axes = None, []
    for r, (_, w, dry_all) in enumerate(rows):
        for c, k in enumerate(idx):
            ax = fig.add_subplot(2, len(idx), r * len(idx) + c + 1, projection="3d")
            if c == 0:
                first_axes.append(ax)
            ax.set_box_aspect((x_span, y_span, 0.35 * largest), zoom=(1.3 if filled else 1.15))
            if filled:
                mappable = _closed_solid(ax, X, Y, b, w[k], dry_all[k], cmap, vmin, vmax, zmin)
            else:
                bed = ax.plot_surface(X, Y, b, color=BED_COLOR, edgecolor=BED_EDGE, linewidth=0.15,
                                      rstride=2, cstride=2, alpha=0.9, shade=True, zorder=1)
                mappable = ax.plot_surface(X, Y, w[k], cmap=cmap, vmin=vmin, vmax=vmax, rstride=1,
                                           cstride=1, linewidth=0, antialiased=True, shade=True, zorder=2)
                for surf in (bed, mappable):  # never cut the surfaces at the panel border
                    surf.set_clip_on(False)
            ax.set_zlim(zmin, zmax)
            ax.set_xmargin(0); ax.set_ymargin(0); ax.set_zmargin(0)
            if not filled:
                ax.set_xlabel(r"$\mathbfit{x}$", labelpad=12, fontsize=18, fontweight="bold")
                ax.set_ylabel(r"$\mathbfit{y}$", labelpad=14, fontsize=18, fontweight="bold")
            ax.set_facecolor("white")
            for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                pane.set_facecolor("white"); pane.set_edgecolor("white")
            ax.grid(False)
            ax.tick_params(pad=2, labelsize=11)
            ax.tick_params(axis="y", pad=6)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=x_nbins, prune=None))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=y_nbins, prune=None))
            ax.zaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
            bold_ticks(ax)
            if filled:
                _wire_box(ax, x, y, zmin, zmax)
            if r == 0:
                ax.set_title(rf"$\mathbfit{{t}} = \mathbf{{{ex.t[k]:.2f}\,s}}$", fontsize=17, fontweight="bold", pad=-18)
            ax.view_init(elev=elev, azim=azim)

    fig.subplots_adjust(left=0.075, right=(0.90 if filled else 0.925), top=1.02, bottom=0.03,
                        wspace=0.05, hspace=0.08)
    for ax, (label, _, _) in zip(first_axes, rows):
        pos = ax.get_position()
        fig.text(pos.x0 - 0.03, 0.5 * (pos.y0 + pos.y1), label, rotation=90, va="center",
                 ha="center", fontsize=15, fontweight="bold")
    cbar = fig.colorbar(mappable, cax=fig.add_axes([0.965, 0.12, 0.015, 0.72]), orientation="vertical")
    cbar.set_label(r"$\mathbfit{w}$", fontsize=20, fontweight="bold", rotation=0, labelpad=14)
    cbar.ax.tick_params(labelsize=12)
    if vmax - vmin < 1e-2:  # nearly flat surface (lake at rest): ticks of w - w0 in a power of ten
        w0 = round(0.5 * (vmax + vmin), 2)
        p10 = int(np.floor(np.log10(max(abs(vmax - w0), abs(vmin - w0)))))
        cbar.locator = MaxNLocator(nbins=5)
        cbar.formatter = FuncFormatter(lambda v, _: f"{(v - w0) / 10 ** p10:g}")
        cbar.update_ticks()
        cbar.set_label(rf"$\mathbfit{{w}}-{w0:g}$  $(\times 10^{{{p10}}})$", fontsize=16,
                       fontweight="bold", rotation=90, labelpad=10)
    for lbl in cbar.ax.get_yticklabels() + cbar.ax.get_xticklabels():
        lbl.set_fontweight("bold")
    fit_text_to_paper(fig, frac=0.95)
    save(fig, ex.out("surface"), pad_inches=(0.6 if filled else 0.25))


def _closed_solid(ax, X, Y, b, w, dry, cmap, vmin, vmax, zmin):
    """Water and dry bed as one surface, closed by side walls on the two visible sides."""
    ax.computed_zorder = False
    norm = plt.Normalize(vmin, vmax)
    bed_rgba = np.array(plt.matplotlib.colors.to_rgba("peru"))
    colors = cmap(norm(w))
    colors[dry] = bed_rgba
    ax.plot_surface(X, Y, w, facecolors=colors, rstride=1, cstride=1, linewidth=0,
                    antialiased=False, shade=False, zorder=1)
    for side in (np.s_[:, 0], np.s_[-1, :]):
        Xs, Ys, bs, ws = X[side], Y[side], b[side], w[side]
        wall = [(Xs[k], Ys[k], bs[k]) for k in range(len(Xs))] + [(Xs[-1], Ys[-1], zmin), (Xs[0], Ys[0], zmin)]
        ax.add_collection3d(Poly3DCollection([wall], facecolors=[bed_rgba], edgecolors=[bed_rgba],
                                             linewidths=0.3, zorder=2))
        quads, cols = [], []
        for k in range(len(Xs) - 1):
            if ws[k] - bs[k] <= 1e-6 and ws[k + 1] - bs[k + 1] <= 1e-6:
                continue
            quads.append([(Xs[k], Ys[k], bs[k]), (Xs[k + 1], Ys[k + 1], bs[k + 1]),
                          (Xs[k + 1], Ys[k + 1], ws[k + 1]), (Xs[k], Ys[k], ws[k])])
            cols.append(cmap(norm(0.5 * (ws[k] + ws[k + 1]))))
        if quads:
            ax.add_collection3d(Poly3DCollection(quads, facecolors=cols, edgecolors=cols,
                                                 linewidths=0.3, zorder=3))
    return ax.scatter([], [], [], c=[], cmap=cmap, vmin=vmin, vmax=vmax)


def _wire_box(ax, x, y, zmin, zmax):
    x0, x1, y0, y1 = float(x.min()), float(x.max()), float(y.min()), float(y.max())
    for z in (zmin, zmax):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [z] * 5, color="0.25", lw=0.7, zorder=10)
    for xx, yy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        ax.plot([xx, xx], [yy, yy], [zmin, zmax], color="0.25", lw=0.7, zorder=10)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.line.set_visible(False)
        a.pane.set_visible(False)


def contours(ex, field="h", cmap="jet", levels=60, lines=True, y_stretch=None):
    """2D: top view of h (or w) with dense contour levels, PINN row and reference row, at
    three times. Dry cells are painted brown."""
    cmap = plt.get_cmap(cmap)
    x, y = ex.x, ex.y
    h_ref, h_pred = ex.h_ref, ex.h_pred
    dry_ref, dry_pred = h_ref <= DRY_THRESHOLD, h_pred <= DRY_THRESHOLD
    label = r"$\mathbfit{h}$"
    if field == "w":
        h_ref, h_pred, label = h_ref + ex.b[None], h_pred + ex.b[None], r"$\mathbfit{w}$"
    idx = ex.first_middle_last()
    vmin, vmax = float(min(h_ref.min(), h_pred.min())), float(max(h_ref.max(), h_pred.max()))
    fill_levels = np.linspace(vmin, vmax, levels)
    line_levels = np.linspace(vmin, vmax, max(levels // 2, 10))
    set_fonts(14, 15, 15, 11)

    ncols, nrows = 3, 2
    left, right, top, bottom, wspace, hspace = 0.10, 0.90, 0.94, 0.08, 0.15, 0.18
    stretch = y_stretch_for(x, y, y_stretch)
    axw = 11.0 * (right - left) / (ncols + (ncols - 1) * wspace)
    axh = axw * stretch * (y.max() - y.min()) / (x.max() - x.min())
    fig_height = float(np.clip((nrows * axh + (nrows - 1) * hspace * axh) / (top - bottom), 4.0, 12.0))
    fig, ax = plt.subplots(nrows, ncols, figsize=(11.0, fig_height), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    X, Y = np.meshgrid(x, y, indexing="ij")
    filled = None
    for r, (row_label, h, dry) in enumerate([("PINN", h_pred, dry_pred), ("Reference", h_ref, dry_ref)]):
        for c, k in enumerate(idx):
            a = ax[r, c]
            a.contourf(X, Y, dry[k].astype(float), levels=[0.5, 1.5], cmap=ListedColormap(["peru"]))
            masked = np.ma.masked_where(dry[k], h[k])
            filled = a.contourf(X, Y, masked, levels=fill_levels, cmap=cmap, vmin=vmin, vmax=vmax)
            if lines:
                a.contour(X, Y, masked, levels=line_levels, colors="black", linewidths=0.25, alpha=0.5)
            a.set_aspect(stretch)
            for lbl in a.get_xticklabels() + a.get_yticklabels():
                lbl.set_fontweight("bold")
            if r == 0:
                a.set_title(rf"$\mathbfit{{t}} = \mathbf{{{ex.t[k]:.2f}}}$", fontsize=15)
            if r == 1:
                a.set_xlabel(r"$\mathbfit{x}$")
        ax[r, 0].set_ylabel(r"$\mathbfit{y}$")
        ax[r, 0].text(-0.38, 0.5, row_label, transform=ax[r, 0].transAxes, rotation=90,
                      va="center", ha="center", fontsize=15, fontweight="bold")
    for a in ax.ravel():
        for spine in a.spines.values():
            spine.set_visible(True); spine.set_linewidth(1.0); spine.set_color("black")
        a.tick_params(width=1.0, direction="out")

    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace)
    cbar = fig.colorbar(filled, cax=fig.add_axes([0.92, 0.10, 0.02, 0.80]))
    cbar.set_label(label, fontsize=16, fontweight="bold", rotation=0, labelpad=12)
    lo, hi = cbar.mappable.norm.vmin, cbar.mappable.norm.vmax
    cbar.set_ticks([v for v in MaxNLocator(nbins=5).tick_values(lo, hi) if lo - 1e-9 <= v <= hi + 1e-9])
    cbar.formatter = FormatStrFormatter("%.2f")
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=11)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontweight("bold")
    fit_text_to_paper(fig, frac=0.95)
    save(fig, ex.out(f"contours_{field}"))


# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Figures of a trained example (see the top of this file).")
    p.add_argument("example", help="example folder with predictions.pkl and config.py")
    p.add_argument("--view", choices=["profiles", "surface", "cross", "contours"],
                   help="default: profiles in 1D, surface and cross in 2D")
    p.add_argument("--times", type=float, nargs="+", help="times to show (nearest stored times)")
    line = p.add_mutually_exclusive_group()
    line.add_argument("--y", type=float, help="cross: the line y = Y (default: middle of the domain)")
    line.add_argument("--x", type=float, help="cross: the line x = X")
    p.add_argument("--field", choices=["h", "w"], default="h", help="contours: water depth or free surface")
    p.add_argument("--cmap", help="colormap of surface or contours")
    p.add_argument("--levels", type=int, default=60, help="contours: number of filled levels")
    p.add_argument("--no-lines", action="store_true", help="contours: no contour lines")
    p.add_argument("--elev", type=float, default=25.0, help="surface: view elevation in degrees")
    p.add_argument("--azim", type=float, default=-65.0, help="surface: view azimuth in degrees")
    p.add_argument("--filled", action="store_true", help="surface: water and dry bed as one closed solid")
    p.add_argument("--xlim", type=float, nargs=2, help="surface: draw only this x-range")
    p.add_argument("--y-stretch", type=float, help="display stretch of y (default: automatic)")
    a = p.parse_args()

    ex = Example(a.example)
    views = [a.view] if a.view else (["profiles"] if ex.dim == 1 else ["surface", "cross"])
    for view in views:
        if (view == "profiles") != (ex.dim == 1):
            raise SystemExit(f"--view {view} is for {'1D' if view == 'profiles' else '2D'} examples")
        if view == "profiles":
            profiles(ex)
        elif view == "cross":
            cross(ex, y_at=a.y, x_at=a.x, times=a.times)
        elif view == "surface":
            surface(ex, times=a.times, cmap=a.cmap, elev=a.elev, azim=a.azim, y_stretch=a.y_stretch,
                    filled=a.filled, xlim=a.xlim)
        else:
            contours(ex, field=a.field, cmap=a.cmap or "jet", levels=a.levels, lines=not a.no_lines,
                     y_stretch=a.y_stretch)


if __name__ == "__main__":
    main()
