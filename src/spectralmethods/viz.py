r"""Built-in visualisations (matplotlib).

Every result container has a ``.plot()`` method that calls the matching function here. All
functions take an optional ``ax`` and return it, so they compose into larger figures.

Plot conventions
----------------
* Certified output (``CompSpecUB``, ``DiscreteSpec``) is drawn in **blue**, with its error
  bound as a disc (complex plane) or error bar (real line).
* Uncertified comparisons (finite section eigenvalues) are drawn in **orange**; finite-section
  eigenvalues that the certified computation cannot confirm ("spectral pollution") in **red**.
* Pseudospectra use a single-hue sequential ramp on :math:`\log_{10}` of the bound on
  :math:`\|R(z,A)\|^{-1}`.
* Essential spectrum is shaded in **aqua**.

Use :func:`style` (a context manager) for the package's matplotlib style in your own figures.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle

__all__ = [
    "COLORS",
    "RESOLVENT_CMAP",
    "style",
    "plot_field",
    "plot_spectrum",
    "plot_pseudospectrum",
    "plot_essential_spectrum",
    "plot_discrete_spectrum",
    "plot_convergence",
    "plot_parameter_sweep",
    "compare_with_finite_section",
    "legend",
]

#: Categorical colours in fixed order (validated colour-blind-safe palette).
COLORS = {
    "certified": "#257de0",  # blue
    "finite_section": "#f47230",  # orange
    "essential": "#00b894",  # aqua
    "highlight": "#f2a600",  # yellow
    "pollution": "#ec4647",  # red
    "exact": "#191919",  # ink: ground truth
}
_INK, _INK2, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

#: Sequential single-hue colormap (dark = small resolvent-norm bound = close to the spectrum).
RESOLVENT_CMAP = LinearSegmentedColormap.from_list(
    "sm_resolvent", ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
)

_STYLE = {
    "axes.edgecolor": _AXIS,
    "axes.labelcolor": _INK2,
    "axes.titlecolor": _INK,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.color": _GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": _INK2,
    "ytick.color": _INK2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
    "figure.dpi": 110,
}


@contextlib.contextmanager
def style() -> Iterator[None]:
    """Context manager applying the package's matplotlib style."""
    with mpl.rc_context(_STYLE):
        yield


def _ax(ax):
    if ax is None:
        with style():
            _, ax = plt.subplots(figsize=(6, 4.5))
    return ax


def legend(ax, **kwargs):
    """Legend below the axes (never on top of the data), skipping empty entries."""
    handles, labels = ax.get_legend_handles_labels()
    keep = [(h, lab) for h, lab in zip(handles, labels, strict=True)
            if lab and not lab.startswith("_") and _has_data(h)]
    if not keep:
        return None
    h, lab = zip(*keep, strict=True)
    opts = dict(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=min(3, len(h)))
    opts.update(kwargs)
    return ax.legend(h, lab, **opts)


def _has_data(handle) -> bool:
    offsets = getattr(handle, "get_offsets", None)
    if offsets is not None:
        return len(offsets()) > 0
    return True


def _finish(ax, xlabel="Re(z)", ylabel="Im(z)", title=None, equal=True):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")
    if equal:
        ax.set_aspect("equal", adjustable="datalim")
    return ax


# ---------------------------------------------------------------------------------------------


def plot_field(field, ax=None, *, log: bool = True, exact=None, title=None, **kwargs):
    r"""Plot a ``DistSpec`` field :math:`\tilde\gamma_n` on its lattice.

    Real lattices give a line plot of :math:`\tilde\gamma_n(x)` (as in Figure 2, left);
    complex lattices a filled contour plot of :math:`\log_{10}\tilde\gamma_n`. ``exact`` marks
    known eigenvalues.
    """
    ax = _ax(ax)
    lat = field.lattice
    with style():
        if lat.is_real:
            vals = field.values[0]
            ax.plot(lat.x, vals, color=COLORS["certified"], label="DistSpec", **kwargs)
            if log:
                ax.set_yscale("log")
            if exact is not None:
                for k, e in enumerate(np.atleast_1d(exact)):
                    ax.axvline(np.real(e), color=COLORS["exact"], ls=":", lw=1,
                               label="exact" if k == 0 else None)
            legend(ax)
            return _finish(ax, "x", r"$\tilde\gamma_n(x)$", title, equal=False)
        vals = np.log10(np.maximum(field.values, 1e-300)) if log else field.values
        cs = ax.contourf(lat.x, lat.y, vals, levels=20, cmap=RESOLVENT_CMAP, **kwargs)
        cb = plt.colorbar(cs, ax=ax)
        cb.set_label(r"$\log_{10}\tilde\gamma_n(z)$" if log else r"$\tilde\gamma_n(z)$")
        return _finish(ax, title=title)


def plot_spectrum(
    result,
    ax=None,
    *,
    show_errors: bool = True,
    finite_section=None,
    exact=None,
    label: str | None = None,
    title: str | None = None,
    max_error_discs: int = 2000,
):
    r"""Plot the output :math:`\Gamma_n(A)` of ``CompSpecUB`` with its error bounds.

    Parameters
    ----------
    result
        A :class:`~spectralmethods.results.SpectrumResult`.
    show_errors
        Draw a disc of radius :math:`E(n,z)` around each point (or error bars on the real
        line); every disc is guaranteed to meet the spectrum.
    finite_section
        Optional finite-section eigenvalues to overlay (orange crosses).
    exact
        Optional known spectrum points (black rings).
    """
    ax = _ax(ax)
    pts, err = result.points, result.errors
    real = result.field is not None and result.field.lattice.is_real
    lab = label or rf"CompSpecUB, $n={result.n}$"
    with style():
        if real:
            y = np.zeros_like(pts.real)
            if show_errors and pts.size:
                ax.errorbar(pts.real, y, xerr=err, fmt="none", ecolor=COLORS["certified"],
                            elinewidth=1, alpha=0.6)
            ax.scatter(pts.real, y, s=14, color=COLORS["certified"], label=lab, zorder=3)
            if finite_section is not None:
                fs = np.real(np.asarray(finite_section))
                ax.scatter(fs, np.full_like(fs, 0.15), marker="x", s=18,
                           color=COLORS["finite_section"], label="finite section")
            if exact is not None:
                ex = np.real(np.atleast_1d(exact))
                ax.scatter(ex, np.full_like(ex, -0.15), s=30, facecolors="none",
                           edgecolors=COLORS["exact"], label="exact")
            ax.set_ylim(-1, 1)
            ax.set_yticks([])
            legend(ax)
            return _finish(ax, "x", "", title or f"error bound {result.error_bound:.2e}",
                           equal=False)
        if show_errors and pts.size:
            k = min(pts.size, max_error_discs)
            order = np.argsort(err)[::-1][:k]
            discs = [Circle((pts[i].real, pts[i].imag), err[i]) for i in order]
            ax.add_collection(PatchCollection(discs, facecolor=COLORS["certified"], alpha=0.12,
                                              edgecolor="none"))
        ax.scatter(pts.real, pts.imag, s=8, color=COLORS["certified"], label=lab, zorder=3)
        if finite_section is not None:
            fs = np.asarray(finite_section)
            ax.scatter(fs.real, fs.imag, marker="x", s=18, color=COLORS["finite_section"],
                       label="finite section", zorder=4)
        if exact is not None:
            ex = np.atleast_1d(exact)
            ax.scatter(ex.real, ex.imag, s=40, facecolors="none", edgecolors=COLORS["exact"],
                       label="exact", zorder=5)
        legend(ax)
        return _finish(ax, title=title or f"error bound {result.error_bound:.2e}")


def plot_pseudospectrum(
    result,
    ax=None,
    *,
    levels: Sequence[float] | None = None,
    eigenvalues=None,
    show_points: bool = False,
    title: str | None = None,
    equal_aspect: bool = True,
):
    r"""Contour plot of the certified bound :math:`\tilde\gamma_n(z)+c_n\ge\|R(z,A)\|^{-1}`.

    The region enclosed by the contour at level :math:`\epsilon` is (on the lattice)
    contained in :math:`\operatorname{Sp}_\epsilon(A)`. ``levels`` defaults to powers of ten
    spanning the computed values; the ``eps`` of the computation is drawn bold.
    """
    ax = _ax(ax)
    lat, F = result.field.lattice, result.field.values
    with style():
        if lat.is_real:
            ax.semilogy(lat.x, F[0], color=COLORS["certified"])
            ax.axhline(result.eps, color=COLORS["highlight"], lw=1.5,
                       label=rf"$\epsilon={result.eps:g}$")
            legend(ax)
            return _finish(ax, "x", r"bound on $\|R(x,A)\|^{-1}$", title, equal=False)
        if levels is None:
            finite = F[np.isfinite(F) & (F > 0)]
            lo = np.floor(np.log10(finite.min())) if finite.size else -3
            hi = np.ceil(np.log10(finite.max())) if finite.size else 0
            levels = 10.0 ** np.arange(lo, hi + 1)
        levels = np.sort(np.asarray(levels, dtype=float))
        logF = np.log10(np.maximum(F, 1e-300))
        cs = ax.contour(lat.x, lat.y, logF, levels=np.log10(levels), cmap=RESOLVENT_CMAP,
                        linewidths=1.2)
        ax.clabel(cs, fmt=lambda v: f"{10**v:.0e}", fontsize=7)
        ax.contour(lat.x, lat.y, logF, levels=[np.log10(result.eps)],
                   colors=COLORS["highlight"], linewidths=2.2)
        if show_points and len(result):
            ax.scatter(result.points.real, result.points.imag, s=2, color=COLORS["certified"],
                       alpha=0.4)
        if eigenvalues is not None:
            ev = np.atleast_1d(eigenvalues)
            ax.scatter(ev.real, ev.imag, marker="x", s=24, color=COLORS["pollution"],
                       label="eigenvalues", zorder=5)
            legend(ax)
        return _finish(
            ax, title=title or rf"$\epsilon$-pseudospectra, $n={result.n}$ "
            rf"(bold: $\epsilon={result.eps:g}$)", equal=equal_aspect
        )


def plot_essential_spectrum(result, ax=None, *, title: str | None = None, y: float = 0.0):
    r"""Shade the squares (intervals on the real line) of :math:`\tilde\Gamma_{n_2,n_1}(A)`."""
    ax = _ax(ax)
    w = result.half_width
    with style():
        if result.real:
            rects = [Rectangle((c.real - w, y - 0.05), 2 * w, 0.1) for c in result.centres]
        else:
            rects = [Rectangle((c.real - w, c.imag - w), 2 * w, 2 * w) for c in result.centres]
        ax.add_collection(PatchCollection(rects, facecolor=COLORS["essential"], alpha=0.35,
                                          edgecolor="none"))
        ax.autoscale_view()
        ax.plot([], [], color=COLORS["essential"], lw=6, alpha=0.35,
                label=rf"$\tilde\Gamma_{{{result.n2},{result.n1}}}$ (essential)")
        legend(ax)
        if result.real:
            ax.set_ylim(-1, 1)
            ax.set_yticks([])
            return _finish(ax, "x", "", title, equal=False)
        return _finish(ax, title=title)


def plot_discrete_spectrum(result, ax=None, *, title: str | None = None):
    """Essential-spectrum enclosure (aqua) with the certified discrete eigenvalues (blue)."""
    ax = _ax(ax)
    if result.essential is not None:
        plot_essential_spectrum(result.essential, ax=ax)
    with style():
        pts = result.points
        if result.essential is not None and result.essential.real:
            ax.errorbar(pts.real, np.zeros(pts.size), xerr=result.errors, fmt="o", ms=5,
                        color=COLORS["certified"], label="discrete spectrum")
        else:
            ax.scatter(pts.real, pts.imag, s=20, color=COLORS["certified"],
                       label="discrete spectrum", zorder=3)
        if result.multiplicities is not None:
            for z, h in zip(pts, result.multiplicities, strict=True):
                ax.annotate(str(int(h)), (z.real, z.imag), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=8, color=_INK2)
        legend(ax)
    return ax if title is None else _finish(ax, title=title, equal=False)


def plot_convergence(
    ns: Sequence[int],
    errors: dict[str, Sequence[float]] | Sequence[float],
    ax=None,
    *,
    ylabel: str = "error bound",
    title: str | None = None,
):
    """Log-log plot of error bounds against truncation size (as in Figure 2, right).

    ``errors`` is a sequence (one curve) or a dict ``label -> sequence`` (several curves).
    """
    ax = _ax(ax)
    series = errors if isinstance(errors, dict) else {"": errors}
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    with style():
        for k, (lab, e) in enumerate(series.items()):
            ax.loglog(ns, e, marker="o", ms=4, color=palette[k % len(palette)],
                      label=lab or None)
        if len(series) > 1 or next(iter(series)):
            ax.legend(loc="best")
        return _finish(ax, "n", ylabel, title, equal=False)


def plot_parameter_sweep(
    params: Sequence[float],
    spectra: Sequence[np.ndarray],
    ax=None,
    *,
    highlight: Sequence[np.ndarray] | None = None,
    labels: tuple[str, str] = ("spectrum", "discrete spectrum"),
    highlight_color: str = COLORS["certified"],
    xlabel: str = "spectral estimate",
    ylabel: str = r"$\alpha$",
    title: str | None = None,
):
    """Spectra of a one-parameter family plotted against the parameter (Figure 5 style).

    ``spectra[k]`` are (real) points for ``params[k]``; ``highlight[k]`` optional points drawn
    on top in blue (e.g. the discrete spectrum).
    """
    ax = _ax(ax)
    with style():
        xs = np.concatenate([np.real(s) for s in spectra]) if spectra else np.zeros(0)
        ys = np.concatenate([np.full(len(s), p) for p, s in zip(params, spectra, strict=True)])
        ax.scatter(xs, ys, s=1, color=_INK2, label=labels[0], rasterized=True)
        if highlight is not None:
            hx = np.concatenate([np.real(s) for s in highlight])
            hy = np.concatenate([np.full(len(s), p) for p, s in zip(params, highlight,
                                                                     strict=True)])
            ax.scatter(hx, hy, s=4, color=highlight_color, label=labels[1])
        legend(ax, markerscale=4)
        return _finish(ax, xlabel, ylabel, title, equal=False)


def compare_with_finite_section(
    A, n: int, result, ax=None, *, tol: float | None = None, title: str | None = None
):
    r"""Overlay finite-section eigenvalues on a ``CompSpecUB`` result and flag pollution.

    A finite-section eigenvalue :math:`\lambda` is flagged as *spectral pollution* if the
    certified bound :math:`E(n,\lambda)` (computed with ``DistSpec``) exceeds ``tol``
    (default: 10x the largest error bound of ``result``). Flagged eigenvalues are drawn as
    red crosses, the others as orange crosses.
    """
    import torch

    from .sci.distspec import DistSpec

    ev = np.asarray(A.finite_section_eigenvalues(n))
    E = DistSpec(A, n).error_bound(torch.as_tensor(ev)).numpy()
    tol = 10 * result.error_bound if tol is None else tol
    polluted = E > tol
    ax = plot_spectrum(result, ax=ax, show_errors=True)
    real = result.field is not None and result.field.lattice.is_real
    with style():
        yv = np.full(ev.shape, 0.15) if real else ev.imag
        ax.scatter(ev.real[~polluted], yv[~polluted], marker="x", s=18,
                   color=COLORS["finite_section"], label="finite section (reliable)", zorder=4)
        ax.scatter(ev.real[polluted], yv[polluted], marker="x", s=24,
                   color=COLORS["pollution"], label="finite section (pollution)", zorder=4)
        legend(ax)
        if title:
            ax.set_title(title, loc="left")
    return ax
