"""Stage-local endpoint eligibility, localization matching and link diagnostics."""

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
import csv
from dataclasses import astuple, dataclass
import math
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import min_weight_full_bipartite_matching  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from .analysis_artifacts import Movie, finite_positive, product, ratio, stage, write_csv, write_json
from .archive import MotionArchive
from .linking import Edge, read_tracks, track_members
from .localization import Point, read_points
from .movie import verify_movie
from .roi import ROI

MATCH_FIELDS = ("frame", "point_id", "particle_id", "distance_um")


@dataclass(frozen=True)
class Match:
    frame: int
    point_id: int
    particle_id: int
    distance_um: float


@contextmanager
def truth_frames(movie: Movie, roi: ROI, motion: Path | None = None) -> Iterator[Iterator[Any]]:
    """Yield only eligible IDs and means/endpoints, after verifying the entire source."""
    verify_movie(movie.folder, motion)
    z = movie.manifest["psf"]
    low, high = float(z["z_min_um"]), float(z["z_max_um"])
    if not -math.inf < low < high < math.inf:
        raise ValueError("Invalid PSF Z support")
    path = motion or Path(movie.manifest["motion_path"])
    with MotionArchive(path) as archive, h5py.File(movie.folder / "exposure.h5", "r") as exposure:
        offsets = exposure["offsets"][:]

        def frames() -> Iterator[Any]:
            for frame in archive:
                i = frame.index
                a, b = offsets[i:i + 2]
                selected = roi.endpoints(frame.start_xyz, frame.end_xyz, low, high)
                means = exposure["mean_xyz_um"][a:b, :2].astype(float)
                yield (i, frame.ids[selected], means[selected] + roi.sample_to_pixel_origin_um,
                       frame.end_xyz[selected, :2])

        yield frames()


def _roi(movie: Movie, data: dict[str, Any]) -> ROI:
    roi = ROI(**data["roi"])
    if (roi.width_um != movie.scene.fov_um or roi.pixel_um != movie.scene.pixel_size_um
            or list(roi.bounds_um) != data["bounds_um"]
            or data["sample_to_pixel_origin_um"] != roi.sample_to_pixel_origin_um):
        raise ValueError("ROI geometry does not match the source movie")
    return roi


def match_frame(ids: Any, xy: Any, points: list[Point], radius_um: float) -> list[Match]:
    finite_positive(radius_um, "Match radius")
    if not len(ids) or not points:
        return []
    order = np.argsort(ids, kind="stable")
    ids, xy = ids[order], xy[order]
    points = sorted(points, key=lambda p: p.id)
    observations = np.asarray([(p.x, p.y) for p in points])
    candidates = cKDTree(observations).sparse_distance_matrix(cKDTree(xy), radius_um, output_type="coo_matrix")
    # Positive nonzero costs preserve zero-distance candidates in sparse storage.
    # One private dummy per detection makes cardinality dominate total distance.
    n = len(points)
    dummy = np.arange(n)
    penalty = min(n, len(ids)) + 2.
    costs = coo_matrix((np.r_[1 + candidates.data / radius_um, np.full(n, penalty)],
                        (np.r_[candidates.row, dummy], np.r_[candidates.col, len(ids) + dummy])),
                       shape=(n, len(ids) + n)).tocsr()
    rows, cols = min_weight_full_bipartite_matching(costs)
    return [Match(points[i].frame, points[i].id, int(ids[j]), math.dist(observations[i], xy[j]))
            for i, j in zip(rows, cols, strict=True) if j < len(ids)]


def localization_metrics(g: int, s: int, matches: list[Match]) -> dict[str, Any]:
    m = len(matches)
    if m > min(g, s):
        raise ValueError("Match count exceeds denominator")
    return dict(G=g, S=s, M=m, xy_rmse_nm=1000 * math.sqrt(
        math.fsum(p.distance_um**2 for p in matches) / m) if m else None,
        rmse_reason=None if m else "No matched points",
        missed=ratio(g-m, g, "No eligible truth"), unmatched=ratio(s-m, s, "No effective detections"),
        recall=ratio(m, g, "No eligible truth"), precision=ratio(m, s, "No effective detections"),
        jaccard=ratio(m, g+s-m, "Truth and detection sets both empty"),
        matching="Maximum cardinality, then minimum total Euclidean XY distance")


def score_points(movie_dir: Path, effective: Path, out: Path, *,
                 radius_um: float = .45, motion: Path | None = None) -> dict[str, Any]:
    finite_positive(radius_um, "Match radius")
    movie = Movie.open(movie_dir)
    meta = stage(effective, "roi", movie)
    roi = _roi(movie, meta)
    grouped: dict[int, list[Point]] = defaultdict(list)
    for p in read_points(effective / "points.csv", meta["source"]):
        if not roi.contains(p.x, p.y):
            raise ValueError("Effective point outside saved ROI")
        grouped[p.frame].append(p)
    rows = []
    matches = []
    with truth_frames(movie, roi, motion) as frames:
        for frame, ids, means, _ in frames:
            found = match_frame(ids, means, grouped[frame], radius_um)
            matches.extend(found)
            rows.append((frame, frame * movie.scene.frame_interval_s, len(ids), len(grouped[frame]), len(found)))
    summary = localization_metrics(sum(r[2] for r in rows), sum(r[3] for r in rows), matches)
    attrs = dict(source=meta["source"], roi_id=meta["id"], radius_um=radius_um,
                 motion_id=movie.manifest["motion_id"], means_sha256=movie.manifest["files"]["exposure.h5"])
    with product(out, "localization-score", attrs) as folder:
        write_csv(folder / "matches.csv", MATCH_FIELDS, map(astuple, matches))
        write_csv(folder / "counts.csv", ("frame", "time_s", "G", "S", "M"), rows)
        write_json(folder / "summary.json", summary)
    return stage(out, "localization-score", movie)


def score_edges(points: list[Point], edges: list[Edge], matches: list[Match], max_step: int
                ) -> tuple[dict[str, Any], list[Any], list[Any]]:
    track_members(points, edges, max_step)
    by_id = {p.id: p for p in points}
    assigned: dict[int, int] = {}
    grouped: dict[int, list[Point]] = defaultdict(list)
    per_frame: set[tuple[int, int]] = set()
    for m in matches:
        if (m.point_id not in by_id or m.point_id in assigned or m.particle_id < 0
                or m.frame != by_id[m.point_id].frame or (m.frame, m.particle_id) in per_frame
                or not 0 <= m.distance_um < math.inf):
            raise ValueError("Invalid localization match reference")
        assigned[m.point_id] = m.particle_id
        grouped[m.particle_id].append(by_id[m.point_id])
        per_frame.add((m.frame, m.particle_id))

    counts = {k: dict(correct=0, wrong=0, undecided=0, expected=0, missed=0) for k in (1, 2)}
    classified = []
    missing = []
    correct = set()
    for e in edges:
        a, b = assigned.get(e.source_id), assigned.get(e.target_id)
        label = "undecided" if a is None or b is None else "correct" if a == b else "wrong"
        counts[e.frame_step][label] += 1
        classified.append((*astuple(e), a, b, label))
        if label == "correct":
            correct.add((e.source_id, e.target_id))
    for particle, group in sorted(grouped.items()):
        series = sorted(group, key=lambda p: p.frame)
        for a_point, b_point in zip(series, series[1:]):
            step = b_point.frame - a_point.frame
            if step > max_step:
                continue
            counts[step]["expected"] += 1
            if (a_point.id, b_point.id) not in correct:
                counts[step]["missed"] += 1
                missing.append((particle, a_point.id, b_point.id, step))

    def rates(c: dict[str, int]) -> dict[str, Any]:
        classified_count = c["correct"] + c["wrong"]
        return dict(**c, wrong_rate=ratio(c["wrong"], classified_count, "No classified links"),
                    undecided_fraction=ratio(c["undecided"], classified_count + c["undecided"], "No links"),
                    missed_rate=ratio(c["missed"], c["expected"], "No expected pairs"))

    total = {k: counts[1][k] + counts[2][k] for k in counts[1]}
    return dict(adjacent=rates(counts[1]), gap=rates(counts[2]), total=rates(total)), classified, missing


def score_links(movie_dir: Path, effective: Path, linking: Path, scoring: Path, out: Path) -> dict[str, Any]:
    movie = Movie.open(movie_dir)
    roi = stage(effective, "roi", movie)
    tracks = stage(linking, "linking", movie)
    score = stage(scoring, "localization-score", movie)
    if tracks["roi_id"] != roi["id"] or score["roi_id"] != roi["id"]:
        raise ValueError("Links, matches and points have different ROI sources")
    points = read_points(effective / "points.csv", roi["source"])
    edges = read_tracks(linking, points, tracks)
    with (scoring / "matches.csv").open(newline="", encoding="utf-8") as stream:
        matches = [Match(int(r["frame"]), int(r["point_id"]), int(r["particle_id"]), float(r["distance_um"]))
                   for r in csv.DictReader(stream)]
    if any(m.distance_um > score["radius_um"] for m in matches):
        raise ValueError("Match exceeds saved radius")
    result, classified, missing = score_edges(points, edges, matches, tracks["tracker"]["max_step"])
    with product(out, "link-score", dict(source=roi["source"], roi_id=roi["id"], linking_id=tracks["id"],
                                         localization_score_id=score["id"])) as folder:
        write_csv(folder / "classified.csv", ("track_id", "source_id", "target_id", "frame_step",
                                               "source_particle_id", "target_particle_id", "class"), classified)
        write_csv(folder / "missing.csv", ("particle_id", "source_id", "target_id", "frame_step"), missing)
        write_json(folder / "summary.json", result)
    return stage(out, "link-score", movie)
