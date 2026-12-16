"""OverallD and independent exposure-end reference, with reusable exports."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import astuple, dataclass
import math
from pathlib import Path
from typing import Any

from .analysis_artifacts import Movie, finite_positive, product, stage, write_csv, write_json
from .linking import Edge, read_tracks, track_members
from .localization import Point, read_points
from .truth_analysis import _roi, truth_frames

METHOD = "mean_xy_distance_squared_over_pi_frame_interval_nonempty_pairs_equal_weight_v1"
UNIT = "um^2/s"
PAIR_FIELDS = ("start_frame", "end_frame", "start_s", "end_s", "frame_interval_s", "count",
               "mean_xy_um", "D_um2_s", "reason")


@dataclass(frozen=True)
class Pair:
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    frame_interval_s: float
    count: int
    mean_xy_um: float | None
    D_um2_s: float | None
    reason: str | None


def from_distances(distances: Iterable[float], start: int, period: float) -> Pair:
    d = list(distances)
    mean = math.fsum(d) / len(d) if d else None
    return Pair(start, start+1, start*period, (start+1)*period, period, len(d), mean,
                mean**2 / (math.pi * period) if mean is not None else None, None if d else "No eligible pairs")


def observed(points: list[Point], edges: list[Edge], frames: int, period: float, max_step: int) -> list[Pair]:
    finite_positive(period, "Frame interval")
    track_members(points, edges, max_step)
    by_id = {p.id: p for p in points}
    if any(not 0 <= p.frame < frames for p in points):
        raise ValueError("Point frame outside acquisition")
    samples: dict[int, list[float]] = defaultdict(list)
    for e in edges:
        a, b = by_id[e.source_id], by_id[e.target_id]
        if e.frame_step == 1:
            samples[a.frame].append(math.hypot(a.x-b.x, a.y-b.y))
    return [from_distances(samples[i], i, period) for i in range(frames-1)]


def summarize(rows: list[Pair]) -> dict[str, Any]:
    estimates = [r.D_um2_s for r in rows if r.D_um2_s is not None]
    return dict(value=math.fsum(estimates)/len(estimates) if estimates else None,
                nonempty_frame_pairs=len(estimates), frame_pairs=len(rows), sample_pairs=sum(r.count for r in rows),
                unit=UNIT, reason=None if estimates else "No nonempty adjacent frame pairs")


def analyze(movie_dir: Path, effective: Path, linking: Path, out: Path, *,
            motion: Path | None = None, include_truth: bool = False) -> dict[str, Any]:
    from .analysis_figures import plot_distribution

    movie = Movie.open(movie_dir)
    meta = stage(effective, "roi", movie)
    tracks = stage(linking, "linking", movie)
    if tracks["roi_id"] != meta["id"]:
        raise ValueError("Linking and effective points have different ROI sources")
    points = read_points(effective / "points.csv", meta["source"])
    edges = read_tracks(linking, points, tracks)
    s = movie.scene
    rows = observed(points, edges, s.frame_count, s.frame_interval_s, tracks["tracker"]["max_step"])
    theory = movie.manifest["diffusion_um2_s"]
    reference = []
    if include_truth or motion is not None:
        previous: dict[int, Any] = {}
        with truth_frames(movie, _roi(movie, meta), motion) as frames:
            for i, ids, _, end_xyz in frames:
                ends = dict(zip(map(int, ids), end_xyz, strict=True))
                if i:
                    reference.append(from_distances((math.dist(previous[k], ends[k]) for k in sorted(
                        previous.keys() & ends.keys())), i-1, s.frame_interval_s))
                previous = ends
    config = movie.manifest["config"]
    optical = movie.manifest["psf"]
    conditions = dict(medium=s.medium, diameter_nm=s.diameter_nm, concentration_um3=s.fixed_concentration_um3,
                      motion_span_um=list(s.motion_span_um), frames=s.frame_count, exposure_s=s.exposure_s,
                      frame_interval_s=s.frame_interval_s, fov_um=s.fov_um, pixels=s.pixels,
                      particle_intensity=config["particle_intensity"], camera=config["camera"],
                      psf={k: v for k, v in optical.items() if k not in ("source", "calibration")},
                      detector=meta["detector"], roi=meta["roi"],
                      tracker={k: v for k, v in tracks["tracker"].items() if k != "budget"},
                      gate_policy=tracks["tracker"]["budget"]["source"])
    # Automatic distances depend on D(T); an explicit gate is an experimental setting.
    for name in ("link_um", "gap_um"):
        if conditions["gate_policy"][name] == "auto_exposure_average":
            conditions["tracker"].pop(name)
    summary = dict(movie_id=movie.manifest["movie_id"], motion_id=movie.manifest["motion_id"],
                   method=METHOD, unit=UNIT, temperature_c=s.temperature_c, temperature_source="simulation_scene",
                   seed=s.seed, conditions=conditions, theoretical_D_um2_s=theory, observed=summarize(rows),
                   endpoint_reference=summarize(reference) if include_truth or motion is not None else None,
                   truth_status="verified" if include_truth or motion is not None else "not requested",
                   detected_areal_density=meta["density"])
    attrs = dict(source=meta["source"], roi_id=meta["id"], linking_id=tracks["id"],
                 endpoint_truth=include_truth or motion is not None)
    with product(out, "diffusion", attrs) as folder:
        write_csv(folder / "adjacent_pairs.csv", PAIR_FIELDS, map(astuple, rows))
        if include_truth or motion is not None:
            write_csv(folder / "endpoint_pairs.csv", PAIR_FIELDS, map(astuple, reference))
        write_json(folder / "summary.json", summary)
        write_json(folder / "temperature_D.json", summary)
        plot_distribution(folder / "adjacent_pairs.csv", folder / "summary.json", folder / "distribution")
    return stage(out, "diffusion", movie)
