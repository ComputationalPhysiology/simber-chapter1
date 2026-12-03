"""Generate the figures for Chapter 1 (cardiac MPS data analysis).

The figures are sized to their final width in the book (Springer svmult,
text width 332.9 pt) and typeset with LaTeX using the same Times fonts as the
book (newtx), so that the text in the figures matches the text of the book.

Usage (from the repository root):

    python scripts/make_figures.py --download

The raw data are downloaded from Zenodo to ``data`` and the figures are written
to ``figures``. Required packages are listed in ``pyproject.toml``. For text that
matches the book, a LaTeX installation with the ``newtx`` fonts and ``dvipng`` is
required; without it, matplotlib's built-in STIX fonts are used instead.
"""

import argparse
import logging
import shutil
from pathlib import Path

import ap_features as apf
import matplotlib.pyplot as plt
import mps
import mps.analysis
import mps_motion
import numpy as np
from download_data import download_data, is_valid_npy
from mps_motion import direction

logger = logging.getLogger(__name__)

ROOT = Path(__file__).absolute().parent.parent

# Width of the text block in the book, in inches (332.89723 pt / 72.27 pt/in)
TEXTWIDTH = 332.89723 / 72.27

# Frame spacing used when computing velocities from the brightfield recording
SPACING = 2


def set_style() -> None:
    if shutil.which("latex") and shutil.which("dvipng"):
        fonts = {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}",
        }
    else:
        logger.warning("LaTeX not found, falling back to matplotlib's STIX fonts")
        fonts = {
            "text.usetex": False,
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
        }
    plt.rcParams.update(
        {
            **fonts,
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "lines.linewidth": 1.0,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def pct() -> str:
    """Percent sign that works both with and without usetex."""
    return r"\%" if plt.rcParams["text.usetex"] else "%"


def figsize(width_fraction: float, height: float) -> tuple[float, float]:
    """Figure size for a figure included with
    ``width=<width_fraction>\\textwidth``. ``height`` is given in inches."""
    return (width_fraction * TEXTWIDTH, height)


def savefig(fig, outdir: Path, name: str) -> None:
    path = outdir / name
    fig.savefig(path)
    plt.close(fig)
    logger.info(f"Saved {path}")


# ---------------------------------------------------------------------------
# Fluorescence data
# ---------------------------------------------------------------------------


def plot_first_frame(data, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=figsize(1.0, 1.55), layout="constrained")
    im = ax.imshow(data.frames[:, :, 0].T, cmap="plasma")
    ax.set_xlabel("$x$ (pixels)")
    ax.set_ylabel("$y$ (pixels)")
    ax.spines[["top", "right"]].set_visible(True)
    fig.colorbar(
        im, ax=ax, orientation="horizontal", label="Fluorescence intensity", aspect=40
    )
    savefig(fig, outdir, "first_frame.png")


def plot_global_trace(t, F, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=figsize(0.8, 2.0), layout="constrained")
    ax.plot(t, F)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Fluorescence intensity")
    savefig(fig, outdir, "global_trace.png")


def plot_local_averages(data, outdir: Path) -> None:
    loc = mps.analysis.local_averages(
        data.frames,
        times=data.time_stamps,
        N=10,
        background_correction=True,
        parallel=False,
    )
    nx, ny = loc.shape[:2]
    fig, axs = plt.subplots(
        ny,
        nx,
        sharex=True,
        sharey=True,
        figsize=figsize(1.0, 1.9),
        squeeze=False,
    )
    t = data.time_stamps / 1000.0
    for i in range(nx):
        for j in range(ny):
            ax = axs[j, i]
            ax.plot(t, loc[i, j, :], linewidth=0.5)
            ax.set_xticks([0, 5])
    fig.supxlabel("Time (s)", fontsize=8, y=0.0)
    fig.supylabel(r"$\Delta F / F_0$", fontsize=8, x=0.02)
    fig.subplots_adjust(wspace=0.15, hspace=0.25, left=0.11, bottom=0.17)
    savefig(fig, outdir, "local_average.png")


def plot_baseline_correction(trace, outdir: Path) -> None:
    fig, ax = plt.subplots(
        3, 1, sharex=True, figsize=figsize(0.8, 3.4), layout="constrained"
    )
    ax[0].plot(trace.t, trace.original_y, label="Raw signal $F(t)$")
    ax[0].plot(trace.t, trace.background, "--", label="Estimated baseline $B(t)$")
    ax[0].set_ylabel("Intensity")
    ax[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    delta_f = trace.original_y - trace.background
    ax[1].plot(trace.t, delta_f, color="C1")
    ax[1].set_ylabel(r"$\Delta F$")
    ax[2].plot(trace.t, delta_f / trace.background[0], color="C2")
    ax[2].set_ylabel(r"$\Delta F / F_0$")
    ax[2].set_xlabel("Time (ms)")
    fig.align_ylabels(ax)
    savefig(fig, outdir, "baseline_correction.png")


def plot_individual_beats(beats, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=figsize(0.8, 2.0), layout="constrained")
    for beat in beats:
        ax.plot(beat.t, beat.y)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"$\Delta F / F_0$")
    savefig(fig, outdir, "individual_beats.png")


def plot_single_beat(beat, outdir: Path) -> None:
    fig, ax = plt.subplots(
        1, 2, sharey=True, figsize=figsize(1.0, 1.9), layout="constrained"
    )
    ax[0].plot(beat.t, beat.y)
    ax[0].set_title("Original beat")
    ax[1].plot(beat.t - beat.t[0], beat.y)
    ax[1].set_title("Time-shifted beat")
    ax[0].set_ylabel(r"$\Delta F / F_0$")
    for axi in ax:
        axi.set_xlabel("Time (ms)")
        axi.grid(linewidth=0.3)
    savefig(fig, outdir, "single_beat.png")


def plot_ensemble_average(beats, outdir: Path) -> None:
    # Same steps as ap_features.Beats.average_beat (filter, align, interpolate),
    # but also keep the pointwise standard deviation.
    filtered = apf.beat.filter_beats(beats, filters=["apd80", "apd30"], x=1.0)
    aligned = apf.beat.align_beats(filtered, apd_point=50, N=200)
    t_min = max(b.t[0] for b in aligned)
    t_max = min(b.t[-1] for b in aligned)
    t = np.linspace(t_min, t_max, 200)
    ys = np.array([np.interp(t, b.t, b.y) for b in aligned])
    mean, std = ys.mean(axis=0), ys.std(axis=0)

    fig, ax = plt.subplots(figsize=figsize(0.8, 2.0), layout="constrained")
    ax.fill_between(
        t,
        mean - std,
        mean + std,
        alpha=0.3,
        color="C0",
        linewidth=0,
        label=r"$\pm 1$ standard deviation",
    )
    ax.plot(t, mean, color="C0", label=f"Ensemble mean ($n = {len(aligned)}$)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"$\Delta F / F_0$")
    ax.legend(frameon=False)
    savefig(fig, outdir, "ensemble_average.png")
    logger.info(f"Ensemble average computed from {len(aligned)}/{len(beats)} beats")


# ---------------------------------------------------------------------------
# Feature schematic
# ---------------------------------------------------------------------------


def arrow(ax, t1, y1, t2, y2, label="", label_pos=None, **kwargs) -> None:
    ax.annotate(
        "",
        xy=(t1, y1),
        xytext=(t2, y2),
        arrowprops={
            "arrowstyle": "<->",
            "linewidth": 0.6,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 6,
        },
    )
    if label:
        x, y = (
            label_pos if label_pos is not None else (0.5 * (t1 + t2), 0.5 * (y1 + y2))
        )
        ax.text(x, y, label, **kwargs)


def plot_features_schematic(outdir: Path) -> None:
    tstart = 0.05
    time = np.linspace(0, 1, 501)
    y = apf.testing.ca_transient(t=time, tstart=tstart)
    y = (y - y.min()) / (y.max() - y.min())
    i_max = int(np.argmax(y))
    t_max = time[i_max]

    def up(level):
        return np.interp(level, y[: i_max + 1], time[: i_max + 1])

    def down(level):
        return np.interp(level, y[i_max:][::-1], time[i_max:][::-1])

    fig, axs = plt.subplots(
        2, 3, sharex=True, sharey=True, figsize=figsize(1.0, 3.2), layout="constrained"
    )
    ax = axs.flatten()
    for axi in ax:
        axi.plot(time, y, color="C0")
        axi.set_xlim(0, 0.75)
        axi.set_ylim(-0.08, 1.12)
        axi.set_xticks([])
        axi.set_yticks([0, 0.5, 1])
    for axi in axs[:, 0]:
        axi.set_ylabel("Normalized signal")
    for axi in axs[1, :]:
        axi.set_xlabel("Time")

    def repol_markers(axi, x_pos=0.68):
        # Indicate 30% and 80% repolarization from the peak
        axi.axhline(1.0, color="k", linestyle=":", linewidth=0.5)
        arrow(
            axi,
            x_pos - 0.06,
            1.0,
            x_pos - 0.06,
            0.7,
            f"30{pct()}",
            (x_pos - 0.07, 0.83),
            fontsize=7,
            ha="right",
        )
        arrow(
            axi, x_pos, 1.0, x_pos, 0.2, f"80{pct()}", (x_pos + 0.012, 0.58), fontsize=7
        )

    kw = {"fontsize": 8, "ha": "center", "va": "bottom"}

    # Time to peak
    ax[0].plot([t_max, t_max], [0, 1], "k:", linewidth=0.6)
    ax[0].plot([tstart, tstart], [0, 0.4], "k:", linewidth=0.6)
    arrow(
        ax[0],
        tstart,
        0.3,
        t_max,
        0.3,
        "$T_{\\mathrm{peak}}$",
        (0.5 * (tstart + t_max) + 0.1, 0.25),
        fontsize=8,
    )
    ax[0].set_title("Time to peak")

    # APD
    for X, color in [(30, "C3"), (80, "C2")]:
        level = 1 - X / 100
        t1, t2 = up(level), down(level)
        ax[1].plot([t1, t2], [level, level], "o", color=color, markersize=2.5)
        arrow(ax[1], t1, level, t2, level)
        ax[1].text(t2 + 0.02, level, f"APD$_{{{X}}}$", fontsize=8, va="center")
    repol_markers(ax[1])
    ax[1].set_title("Action potential duration")

    # Decay time
    ax[2].plot([t_max, t_max], [0, 1], "k:", linewidth=0.6)
    for p, color in [(30, "C3"), (80, "C2")]:
        level = 1 - p / 100
        t2 = down(level)
        ax[2].plot([t2], [level], "o", color=color, markersize=2.5)
        arrow(ax[2], t_max, level, t2, level)
        ax[2].text(t2 + 0.02, level, f"$\\tau_{{{p}}}$", fontsize=8, va="center")
    repol_markers(ax[2])
    ax[2].set_title("Decay time")

    # Upstroke time
    ax[3].plot([t_max, t_max], [0, 1], "k:", linewidth=0.6)
    for Y, color in [(30, "C3"), (80, "C2")]:
        level = 1 - Y / 100
        t1 = up(level)
        ax[3].plot([t1], [level], "o", color=color, markersize=2.5)
        arrow(ax[3], t1, level, t_max, level)
        ax[3].text(
            t_max + 0.015,
            level,
            f"$t_{{\\mathrm{{up}}}}^{{{Y}}}$",
            fontsize=8,
            va="center",
        )
    repol_markers(ax[3])
    ax[3].set_title("Upstroke time")

    # Triangulation
    t1, t2 = down(0.7), down(0.2)
    ax[4].plot([t1], [0.7], "o", color="C3", markersize=2.5)
    ax[4].plot([t2], [0.2], "o", color="C2", markersize=2.5)
    ax[4].plot([t1, t1], [0.7, 0.2], "k:", linewidth=0.6)
    arrow(
        ax[4], t1, 0.2, t2, 0.2, "Tri$_{30\\text{-}80}$", (0.5 * (t1 + t2), 0.24), **kw
    )
    repol_markers(ax[4])
    ax[4].set_title("Triangulation")

    # Rise time (levels measured from the baseline)
    t1, t2 = up(0.3), up(0.8)
    ax[5].plot([t1], [0.3], "o", color="C3", markersize=2.5)
    ax[5].plot([t2], [0.8], "o", color="C2", markersize=2.5)
    ax[5].plot([t2, t2], [0.8, 0.3], "k:", linewidth=0.6)
    arrow(ax[5], t1, 0.3, t2, 0.3)
    ax[5].text(
        t2 + 0.015, 0.3, "$t_{\\mathrm{rise}}^{30\\text{-}80}$", fontsize=8, va="center"
    )
    ax[5].axhline(0.0, color="k", linestyle=":", linewidth=0.5)
    arrow(
        ax[5], 0.62, 0.0, 0.62, 0.3, f"30{pct()}", (0.61, 0.17), fontsize=7, ha="right"
    )
    arrow(ax[5], 0.68, 0.0, 0.68, 0.8, f"80{pct()}", (0.692, 0.45), fontsize=7)
    ax[5].set_title("Rise time")

    savefig(fig, outdir, "features.png")


# ---------------------------------------------------------------------------
# TPE data
# ---------------------------------------------------------------------------


def plot_tpe(path: Path, outdir: Path) -> None:
    if not (path.is_file() and is_valid_npy(path)):
        logger.warning(f"{path} not found, skipping tpe.png")
        return
    tpe = mps.MPS(path)
    # Bounding boxes (x-range, y-range) of the four microtroughs, in pixels
    rois = [
        ((25, 250), (20, 70)),
        ((25, 250), (80, 140)),
        ((25, 250), (150, 210)),
        ((25, 250), (220, 270)),
    ]
    fig, ax = plt.subplots(figsize=figsize(0.7, 2.6), layout="constrained")
    ax.imshow(tpe.frames[:, :, 0].T, cmap="gray")
    for k, ((x0, x1), (y0, y1)) in enumerate(rois, start=1):
        ax.add_patch(
            plt.Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="r", linewidth=0.8
            )
        )
        ax.text(x0 + 3, y0 + 3, str(k), color="r", fontsize=8, va="top")
    ax.set_xlabel("$x$ (pixels)")
    ax.set_ylabel("$y$ (pixels)")
    ax.spines[["top", "right"]].set_visible(True)
    savefig(fig, outdir, "tpe.png")


# ---------------------------------------------------------------------------
# Brightfield (motion) data
# ---------------------------------------------------------------------------


def compute_motion(motion_data):
    opt_flow = mps_motion.OpticalFlow(motion_data, flow_algorithm="farneback")
    v = opt_flow.get_velocities(spacing=SPACING)
    # Convert from um/ms to um/s
    v_mean = v.norm().mean().compute() * 1000.0
    t_v = motion_data.time_stamps[:-SPACING]
    ref_index = mps_motion.motion_tracking.estimate_referece_image_from_velocity(
        t=t_v, v=v_mean
    )
    reference_frame = motion_data.time_stamps[ref_index]
    u = opt_flow.get_displacements(reference_frame=reference_frame, recompute=True)
    u_norm = u.norm()
    d = direction.analyze_direction(u)
    return {
        "direction": d,
        # Displacement vectors at the time of maximum contraction (um). The
        # stored displacement is scaled by 1 / scale (see FrameSequence).
        "u_peak": np.asarray(u.array[:, :, d.peak_index, :]) * u.scale,
        "t": motion_data.time_stamps,
        "t_v": t_v,
        "v_mean": v_mean,
        "ref_index": ref_index,
        "u_max": u_norm.max().compute(),
        "u_mean": u_norm.mean().compute(),
    }


def plot_mean_velocity(m, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=figsize(0.8, 2.0), layout="constrained")
    ax.plot(m["t_v"], m["v_mean"], label="Mean velocity")
    i = m["ref_index"]
    ax.plot(
        m["t_v"][i],
        m["v_mean"][i],
        "o",
        color="C3",
        markersize=4,
        label="Reference frame",
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Mean velocity ($\mu$m/s)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    savefig(fig, outdir, "mean_velocity.png")


def plot_max_displacement(m, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=figsize(0.9, 1.9), layout="constrained")
    im = ax.imshow(m["u_max"].T, cmap="viridis")
    ax.set_xlabel("$x$ (pixels)")
    ax.set_ylabel("$y$ (pixels)")
    ax.spines[["top", "right"]].set_visible(True)
    fig.colorbar(im, ax=ax, label=r"Maximum displacement ($\mu$m)")
    savefig(fig, outdir, "max_displacement.png")


def plot_mean_displacement(m, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=figsize(0.8, 2.0), layout="constrained")
    ax.plot(m["t"], m["u_mean"])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Mean displacement ($\mu$m)")
    savefig(fig, outdir, "mean_displacement.png")


def plot_motion_features(m, outdir: Path, beat_index: int = 1) -> None:
    # Segment the displacement trace and use the same intervals for velocity,
    # as in mps_motion.stats.compute_features
    u = apf.Beats(
        m["u_mean"],
        m["t"],
        background_correction_method="subtract",
        force_positive=True,
    )
    v = apf.Beats(
        m["v_mean"],
        m["t_v"],
        intervals=u.chopped_data.intervals,
        background_correction_method="subtract",
    )
    ub, vb = u.beats[beat_index], v.beats[beat_index]
    (i_c, i_r), *_ = mps_motion.stats.find_two_peaks(vb.y)
    i_peak = int(np.argmax(ub.y))
    t0, t_end = ub.t[0], ub.t[-1]
    u_max, v_max = ub.y.max(), vb.y.max()

    fig, ax = plt.subplots(2, 1, sharex=True, figsize=figsize(1.0, 3.4))
    fig.subplots_adjust(left=0.1, right=0.6, hspace=0.12, bottom=0.11, top=0.98)

    circle = {"boxstyle": "circle,pad=0.15", "fc": "w", "ec": "k", "linewidth": 0.5}
    num_kw = {"fontsize": 7, "ha": "center", "va": "center", "bbox": circle}

    def num(axi, x, y, label):
        axi.text(x, y, label, **num_kw)

    # Displacement
    ax[0].plot(ub.t, ub.y, color="C0")
    num(ax[0], t0, ub.y[0] + 0.1 * u_max, "1")
    num(ax[0], ub.t[i_peak], u_max * 1.08, "2")
    num(ax[0], t_end, ub.y[-1] + 0.1 * u_max, "3")
    arrow(ax[0], t0, -0.08 * u_max, t_end, -0.08 * u_max)
    num(ax[0], 0.5 * (t0 + t_end), -0.08 * u_max, "4")
    y5 = 0.75 * u_max
    ax[0].plot([ub.t[i_peak]] * 2, [u_max, y5], "k:", linewidth=0.6)
    ax[0].plot([t0, t0], [ub.y[0], y5], "k:", linewidth=0.6)
    arrow(ax[0], t0, y5, ub.t[i_peak], y5)
    num(ax[0], 0.5 * (t0 + ub.t[i_peak]), y5, "5")
    half = ub.y.min() + 0.5 * (u_max - ub.y.min())
    above = np.where(ub.y >= half)[0]
    th1 = np.interp(
        half, ub.y[above[0] - 1 : above[0] + 1], ub.t[above[0] - 1 : above[0] + 1]
    )
    th2 = np.interp(
        half,
        ub.y[above[-1] : above[-1] + 2][::-1],
        ub.t[above[-1] : above[-1] + 2][::-1],
    )
    arrow(ax[0], th1, half, th2, half)
    num(ax[0], 0.5 * (th1 + th2), half, "6")
    ax[0].set_ylim(-0.18 * u_max, 1.2 * u_max)
    ax[0].set_ylabel(r"Displacement ($\mu$m)")

    # Velocity
    ax[1].plot(vb.t, vb.y, color="C0")
    num(ax[1], vb.t[0], vb.y[0] + 0.1 * v_max, "1")
    num(ax[1], vb.t[i_c], vb.y[i_c] + 0.1 * v_max, "7")
    num(ax[1], vb.t[i_r], vb.y[i_r] + 0.1 * v_max, "8")
    for i, ypos, label in [(i_c, 0.85 * vb.y[i_c], "9"), (i_r, 0.3 * v_max, "10")]:
        ax[1].plot([vb.t[i]] * 2, [vb.y[i], ypos], "k:", linewidth=0.6)
        ax[1].plot([vb.t[0]] * 2, [vb.y[0], ypos], "k:", linewidth=0.6)
        arrow(ax[1], vb.t[0], ypos, vb.t[i], ypos)
        num(ax[1], 0.5 * (vb.t[0] + vb.t[i]), ypos, label)
    ax[1].set_ylim(-0.08 * v_max, 1.25 * v_max)
    ax[1].set_ylabel(r"Velocity ($\mu$m/s)")
    ax[1].set_xlabel("Time (ms)")
    fig.align_ylabels(ax)

    legend_u = (
        "1. Start of beat\n"
        "2. Peak twitch amplitude\n"
        "3. End of beat\n"
        "4. Beat duration\n"
        "5. Time to peak twitch amplitude\n"
        "6. Width at half height"
    )
    legend_v = (
        "7. Maximum rise velocity\n"
        "8. Maximum relaxation velocity\n"
        "9. Time to peak contraction velocity\n"
        "10. Time to peak relaxation velocity"
    )
    for axi, text in zip(ax, [legend_u, legend_v]):
        axi.text(
            1.04,
            0.5,
            text,
            transform=axi.transAxes,
            fontsize=7.5,
            va="center",
            linespacing=1.5,
        )
    savefig(fig, outdir, "motion_features.png")


def plot_direction(m, outdir: Path, step: int = 16) -> None:
    """Displacement vectors at maximum contraction and the axial strain."""
    d = m["direction"]
    u_peak = m["u_peak"]
    fig, ax = plt.subplots(
        2,
        1,
        figsize=figsize(1.0, 3.6),
        height_ratios=[1.25, 1.0],
        layout="constrained",
    )

    # The images are shown transposed, as in the other figures, so the
    # horizontal axis is array axis 0 and the vertical axis is array axis 1.
    # Displacement component 0 is along array axis 1 and component 1 along
    # array axis 0 (image convention).
    ax[0].imshow(m["u_max"].T, cmap="gray")
    ax[0].contour(d.mask.T, levels=[0.5], colors="C0", linewidths=0.6)
    rows, cols = np.meshgrid(
        np.arange(0, u_peak.shape[0], step),
        np.arange(0, u_peak.shape[1], step),
        indexing="ij",
    )
    sub = u_peak[::step, ::step]
    inside = d.mask[::step, ::step]
    q = ax[0].quiver(
        rows[inside],
        cols[inside],
        sub[..., 1][inside],
        sub[..., 0][inside],
        color="C1",
        angles="xy",
        scale_units="xy",
        scale=0.15,
        width=0.004,
    )
    ax[0].quiverkey(q, 0.86, 1.06, 2.0, r"2\,$\mu$m", labelpos="E", coordinates="axes")
    # Principal axis through the centroid of the tissue
    a = np.radians(d.angle)
    e = np.array([np.sin(a), np.cos(a)])  # (horizontal, vertical) in the plot
    r0, c0 = np.argwhere(d.mask).mean(axis=0)
    half = 0.5 * u_peak.shape[0]
    ax[0].plot(
        [r0 - half * e[0], r0 + half * e[0]],
        [c0 - half * e[1], c0 + half * e[1]],
        "w--",
        linewidth=0.7,
    )
    ax[0].set_xlim(0, u_peak.shape[0] - 1)
    ax[0].set_ylim(u_peak.shape[1] - 1, 0)
    ax[0].set_xlabel("$x$ (pixels)")
    ax[0].set_ylabel("$y$ (pixels)")
    ax[0].spines[["top", "right"]].set_visible(True)
    ax[0].set_title("(a)", loc="left")

    ax[1].plot(m["t"], 100 * d.axial)
    ax[1].axhline(0, color="k", linewidth=0.4)
    ax[1].set_xlabel("Time (ms)")
    ax[1].set_ylabel(f"Axial strain ({pct()})")
    ax[1].set_title("(b)", loc="left")
    savefig(fig, outdir, "direction.png")

    angle = (180.0 - d.angle) % 180.0 - 90.0
    logger.info(
        f"Principal axis {angle:.1f} degrees from the long axis of the tissue, "
        f"anisotropy {d.anisotropy:.2f}, peak axial strain {100 * d.axial.min():.2f} %"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument(
        "--download", action="store_true", help="Download missing raw data"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.download:
        download_data(args.data_dir)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    set_style()
    outdir = args.output_dir

    # Fluorescence recording
    data = mps.MPS(args.data_dir / "fl_data.npy")
    t = data.time_stamps
    F = data.frames.mean(axis=(0, 1))
    trace = apf.Beats(y=F, t=t, background_correction_method="full")
    beats = trace.beats
    logger.info(f"Found {len(beats)} beats, beat rate {trace.beat_rate:.1f} bpm")

    plot_first_frame(data, outdir)
    plot_global_trace(t, F, outdir)
    plot_local_averages(data, outdir)
    plot_baseline_correction(trace, outdir)
    plot_individual_beats(beats, outdir)
    plot_single_beat(beats[1], outdir)
    plot_ensemble_average(beats, outdir)
    plot_features_schematic(outdir)
    plot_tpe(args.data_dir / "tpe.npy", outdir)

    # Brightfield recording
    motion_data = mps.MPS(args.data_dir / "motion_data.npy")
    logger.info(f"Brightfield pixel size: {motion_data.um_per_pixel} um/pixel")
    m = compute_motion(motion_data)
    plot_mean_velocity(m, outdir)
    plot_max_displacement(m, outdir)
    plot_mean_displacement(m, outdir)
    plot_motion_features(m, outdir)
    plot_direction(m, outdir)


if __name__ == "__main__":
    main()
