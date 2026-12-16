"""Shared physical ROI for localization filtering and endpoint eligibility."""

import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from .analysis_artifacts import Movie, product, stage, write_json
from .localization import Point, overlay, read_points, spot_mark, write_points


@dataclass(frozen=True)
class ROI:
    width_um: float
    pixel_um: float
    margin_um: float = .5

    def __post_init__(self) -> None:
        if not 0 <= self.margin_um < self.width_um / 2 or not math.isfinite(self.width_um):
            raise ValueError("ROI requires a nonnegative margin and nonempty field")
        if not math.isfinite(self.pixel_um) or not 0 < self.pixel_um <= self.width_um:
            raise ValueError("Invalid image pixel size")

    @property
    def area_um2(self) -> float:
        return (self.width_um - 2 * self.margin_um) ** 2

    @property
    def sample_to_pixel_origin_um(self) -> float:
        return (self.width_um - self.pixel_um) / 2

    @property
    def bounds_um(self) -> tuple[float, float]:
        return self.margin_um - self.pixel_um / 2, (self.width_um - self.pixel_um / 2) - self.margin_um

    def contains(self, x: Any, y: Any) -> Any:
        low, high = self.bounds_um
        return (low <= x) & (x < high) & (low <= y) & (y < high)

    def endpoints(self, start: Any, end: Any, z_min: float, z_max: float) -> Any:
        def inside(xyz: Any) -> Any:
            xy = xyz[:, :2] + self.sample_to_pixel_origin_um
            z = xyz[:, 2]
            return self.contains(xy[:, 0], xy[:, 1]) & (z_min <= z) & (z <= z_max)

        return inside(start) | inside(end)


def density(points: list[Point], roi: ROI, frames: int) -> dict[str, Any]:
    count = sum(p.frame < 100 for p in points) if frames >= 100 else None
    return dict(frames=100, area_um2=roi.area_um2, points=count, unit="1/um^2",
                value=count / (100 * roi.area_um2) if count is not None else None,
                reason="Fewer than 100 acquired frames" if count is None else None)


def filter_roi(movie_dir: Path, detection: Path, out: Path, *, margin_um: float = .5) -> dict[str, Any]:
    movie = Movie.open(movie_dir)
    m = stage(detection, "detection", movie)
    if not m["complete_frames"]:
        raise ValueError("Full movie detection required; preview-only points are not reusable")
    roi = ROI(movie.scene.fov_um, movie.scene.pixel_size_um, margin_um)
    points = read_points(detection / "points.csv", m["source"])
    keep = [p for p in points if roi.contains(p.x, p.y)]
    frames = movie.scene.frame_count
    before = np.bincount([p.frame for p in points], minlength=frames)
    after = np.bincount([p.frame for p in keep], minlength=frames)
    attrs = dict(source=m["source"], detection_id=m["id"], detector=m["detector"], roi=asdict(roi),
                 bounds_um=list(roi.bounds_um), sample_to_pixel_origin_um=roi.sample_to_pixel_origin_um,
                 density=density(keep, roi, frames), concentration_um3=movie.scene.fixed_concentration_um3)
    with product(out, "roi", attrs) as folder:
        write_points(folder / "points.csv", keep)
        write_json(folder / "summary.json", dict(before=len(points), after=len(keep), **attrs))
        with (folder / "counts.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "before", "kept", "excluded"])
            writer.writerows((i, a, b, a - b) for i, (a, b) in enumerate(zip(before, after, strict=True)))
    return stage(out, "roi", movie)


def preview_roi(movie_dir: Path, detection: Path, effective: Path, frame: int, out: Path) -> None:
    movie = Movie.open(movie_dir)
    raw = stage(detection, "detection", movie)
    filtered = stage(effective, "roi", movie)
    if filtered["detection_id"] != raw["id"]:
        raise ValueError("ROI and raw detections have different provenance")
    roi = ROI(**filtered["roi"])
    p = movie.scene.pixel_size_um
    lo = roi.margin_um / p
    side = movie.scene.pixels - 2 * lo
    marks = [f'<rect x="{lo}" y="{lo}" width="{side}" height="{side}" fill="none" '
             'stroke="#ffdc72" stroke-width=".6"/>']
    counts = [0, 0]
    for point in read_points(detection / "points.csv", raw["source"]):
        if point.frame == frame:
            keep = roi.contains(point.x, point.y)
            counts[int(not keep)] += 1
            marks.append(spot_mark(point, p, "#51f2c2" if keep else "#ff897c"))
    with product(out, "roi-preview", dict(source=raw["source"], roi_id=filtered["id"], frame=frame)) as folder:
        overlay(movie, frame, marks, f"Margin {roi.margin_um:g} um | green kept {counts[0]}, red excluded {counts[1]}",
                folder / "preview.svg")
