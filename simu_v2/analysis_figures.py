"""Reproducible static plots from exported analysis tables; no tracking inputs."""

import csv
import math
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import gaussian_kde  # type: ignore[import-untyped]

from .settings import parse_settings

BLUE = "#0F4D92"
TEAL = "#268379"
GRAY = "#575d62"


def _figure(size: tuple[float, float]) -> Figure:
    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _save(fig: Figure, stem: Path) -> None:
    for suffix in (".png", ".svg"):
        path = stem.with_suffix(suffix)
        with path.open("xb") as file:
            fig.savefig(file, format=suffix[1:], dpi=300, facecolor="white")


def plot_distribution(pairs: Path, summary: Path, stem: Path) -> None:
    with pairs.open(encoding="utf-8", newline="") as stream:
        values = np.array([float(row["D_um2_s"]) for row in csv.DictReader(stream) if row["D_um2_s"]])
    meta = parse_settings(summary.read_bytes())
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Invalid adjacent-pair D")
    theory = float(meta["theoretical_D_um2_s"])
    fig = _figure((6.4, 4.1))
    grid = fig.add_gridspec(2, 1, height_ratios=[13, 1], hspace=.02)
    ax = fig.add_subplot(grid[0])
    strip = fig.add_subplot(grid[1], sharex=ax)
    end = 1.06 * max(theory, float(max(values, default=0)), 1e-6)
    ax.axvline(theory, color=GRAY, ls="--", lw=1.3, label=f"Theory {theory:.3g}")
    if len(values):
        average = float(values.mean())
        ax.axvline(average, color=TEAL, ls=":", lw=1.5, label=f"OverallD {average:.3g}")
        if len(values) >= 2 and float(np.ptp(values)) > 1e-12:
            density = gaussian_kde(values)
            x = np.linspace(0, end, 500)
            ax.plot(x, density(x) + density(-x), color=BLUE, lw=2, label="Reflected KDE")
        else:
            ax.plot(values[:1], [0], "|", color=BLUE, markersize=13, label="Observed value")
        counts, bins = np.histogram(values, bins=36, range=(0, end))
        for a, b, count in zip(bins, bins[1:], counts):
            if count:
                strip.axvspan(a, b, facecolor=BLUE, lw=0, alpha=.18 + .82 * count / counts.max())
    else:
        ax.text(.5, .48, "No estimable adjacent frame pairs", transform=ax.transAxes, ha="center")
    ax.set(title=f"Adjacent-frame diffusion  |  n = {len(values)} frame pairs",
           ylabel="Density", xlim=(0, end))
    ax.tick_params(labelbottom=False)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.legend(frameon=False, fontsize=9)
    strip.set(yticks=[], xlabel=r"$D$ ($\mathrm{\mu m^2\,s^{-1}}$)")
    strip.set_ylabel("Bins", rotation=0, labelpad=19, fontsize=8)
    strip.xaxis.set_major_locator(MaxNLocator(6))
    _save(fig, stem)


def plot_temperature(table: Path, stem: Path) -> None:
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No temperature groups")
    groups = sorted({r["condition_id"] for r in rows})
    fig = _figure((7.1, 3.9 * len(groups)))
    for i, key in enumerate(groups, 1):
        ax = fig.add_subplot(len(groups), 1, i)
        data = sorted((r for r in rows if r["condition_id"] == key), key=lambda r: float(r["temperature_c"]))
        x = [float(r["temperature_c"]) for r in data]
        theory = [float(r["theoretical_D_um2_s"]) for r in data]
        if not all(map(math.isfinite, x + theory)):
            raise ValueError("Invalid temperature or theory")
        ax.plot(x, theory, "--o", color=GRAY, lw=1.25, markersize=3, label="Stokes–Einstein theory")
        y = [float(r["mean_D_um2_s"]) if r["mean_D_um2_s"] else math.nan for r in data]
        ax.plot(x, y, "-o", color=BLUE, lw=1.7, label="Mean across independent motions")
        for row, t, value in zip(data, x, y, strict=True):
            if not math.isfinite(value):
                ax.annotate("n = 0", (t, float(row["theoretical_D_um2_s"])), xytext=(5, -13),
                            textcoords="offset points", fontsize=8)
                continue
            ax.annotate(f"n = {row['independent_n']}", (t, value), xytext=(5, 7),
                        textcoords="offset points", fontsize=8)
            if row["ci_low_um2_s"]:
                ax.errorbar(t, value, yerr=[[value - float(row["ci_low_um2_s"])],
                                          [float(row["ci_high_um2_s"]) - value]], capsize=3, color=BLUE,
                            label="95% Student t interval" if "95% Student t interval" not in
                            ax.get_legend_handles_labels()[1] else "_nolegend_")
        ax.set(title=f"Condition {key[:10]}", xlabel="Temperature (°C)", ylabel=r"$D$ ($\mathrm{\mu m^2\,s^{-1}}$)")
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.legend(frameon=False, fontsize=9)
    _save(fig, stem)
