"""Whole-image TrackMate LoG, stable localization tables and frame overlays."""

import base64
import csv
from dataclasses import astuple, dataclass
from html import escape
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree import ElementTree as ET
import zlib

import numpy as np
import tifffile

from .analysis_artifacts import Movie, finite_positive, product, stage, unused, write_json
from .generator import default_fiji

VERSION = "7.14.0"
POINT_FIELDS = ("point_id", "frame", "x_um", "y_um", "quality")


@dataclass(frozen=True)
class Point:
    id: int
    frame: int
    x: float
    y: float
    quality: float


def write_points(path: Path, points: list[Point]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(POINT_FIELDS)
        writer.writerows(map(astuple, points))


def read_points(path: Path, source: dict[str, Any], start: int = 0, stop: int | None = None) -> list[Point]:
    if stop is None:
        stop = source["frames"]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(POINT_FIELDS):
            raise ValueError("Unexpected point table columns")
        points = [Point(int(row["point_id"]), int(row["frame"]), float(row["x_um"]),
                        float(row["y_um"]), float(row["quality"])) for row in reader]
    validate_points(points, start, stop)
    return points


def validate_points(points: list[Point], start: int, stop: int) -> None:
    if len({p.id for p in points}) != len(points):
        raise ValueError("Duplicate point ID")
    for p in points:
        if p.id < 0 or not start <= p.frame < stop or not all(map(math.isfinite, (p.x, p.y, p.quality))):
            raise ValueError(f"Invalid point: {p}")


def _runtime(fiji: Path) -> tuple[Path, str]:
    jars = fiji / "jars"
    installed = {p.name for p in jars.glob("TrackMate-*.jar")}
    if installed != {f"TrackMate-{VERSION}.jar"}:
        raise ValueError(f"Fiji TrackMate {VERSION} required at {fiji}; found {sorted(installed)}")
    executable = "java.exe" if os.name == "nt" else "java"
    candidates = sorted(fiji.glob(f"java/**/bin/{executable}"))
    if not candidates or not list(jars.glob("*jython*.jar")):
        raise ValueError(f"Fiji bundled Java/Jython not found at {fiji}")
    return candidates[0], os.pathsep.join((str(jars / "*"), str(jars / "bio-formats/*")))


def run_fiji(request: dict[str, Any], output: Path, log: Path, fiji: Path | None, timeout_s: float) -> None:
    finite_positive(timeout_s, "Fiji timeout")
    # The caller reserves the log in the target's parent, never in a partial product.
    with log.open("x", encoding="utf-8") as stream:
        try:
            java, cp = _runtime((fiji or default_fiji()).resolve())
            with TemporaryDirectory(prefix="simuv2-trackmate-") as temp:
                req = Path(temp) / "request.json"
                write_json(req, request)
                cmd = [str(java), "-Xmx2g", "-Djava.awt.headless=true", "-Dpython.cachedir.skip=true",
                       "-cp", cp, "org.python.util.jython", str(Path(__file__).with_name("trackmate_bridge.py")),
                       str(req), str(output.resolve())]
                result = subprocess.run(cmd, cwd=temp, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout_s,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if result.returncode or not output.is_file():
                raise RuntimeError(f"Fiji failed or did not produce XML; see {log}")
        except subprocess.TimeoutExpired as exc:
            stream.write(f"\nFiji timed out after {timeout_s:g} s\n")
            raise RuntimeError(f"Fiji timed out; see {log}") from exc
        except (OSError, ValueError, RuntimeError) as exc:
            stream.write(f"\n{exc}\n")
            raise
    if not any(line.startswith("FINISHED ") and line.split()[-1].lstrip("v") == VERSION
               for line in log.read_text(encoding="utf-8", errors="replace").splitlines()):
        raise RuntimeError(f"Fiji did not complete; see {log}")


def detection_xml(path: Path, request: dict[str, Any]) -> list[Point]:
    root = ET.parse(path).getroot()
    detector = root.find("./Settings/DetectorSettings")
    if (root.tag != "TrackMate" or root.get("version") != VERSION or detector is None
            or detector.get("DETECTOR_NAME") != "LOG_DETECTOR"
            or detector.get("DO_SUBPIXEL_LOCALIZATION") != "true"
            or float(detector.attrib["RADIUS"]) != request["radius_um"]
            or float(detector.attrib["THRESHOLD"]) != request["threshold"]):
        raise ValueError("TrackMate detector settings mismatch")
    spots = root.find("./Model/AllSpots")
    if spots is None:
        raise ValueError("Missing TrackMate spot collection")
    rows = []
    native_ids = set()
    for frame in spots.findall("SpotsInFrame"):
        index = int(frame.attrib["frame"])
        for node in frame.findall("Spot"):
            native = int(node.attrib["ID"])
            if native in native_ids or float(node.attrib["FRAME"]) != index:
                raise ValueError("Invalid native point IDs or frame")
            native_ids.add(native)
            rows.append((index, float(node.attrib["POSITION_X"]), float(node.attrib["POSITION_Y"]),
                         float(node.attrib["QUALITY"]), native))
    if int(spots.attrib["nspots"]) != len(rows):
        raise ValueError("Incomplete TrackMate spot list")
    points = [Point(i, frame, x, y, quality) for i, (frame, x, y, quality, _) in enumerate(sorted(rows))]
    validate_points(points, request["start"], request["stop"])
    return points


def detect(movie_dir: Path, out: Path, *, radius_um: float = .24, threshold: float = 500,
           frame_range: tuple[int, int] | None = None, fiji: Path | None = None,
           timeout_s: float = 300) -> dict[str, Any]:
    finite_positive(radius_um, "LoG radius")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("LoG threshold must be finite and nonnegative")
    movie = Movie.open(movie_dir)
    start, stop = frame_range or (0, movie.scene.frame_count)
    if not 0 <= start < stop <= movie.scene.frame_count:
        raise ValueError("Invalid zero-based half-open frame range")
    unused(out)
    request = {**{k: v for k, v in movie.source().items() if k in ("frames", "pixel_um", "frame_interval_s")},
               "image": str(movie.image), "start": start, "stop": stop, "radius_um": radius_um,
               "threshold": threshold}
    attrs = dict(source=movie.source(), frame_range=[start, stop],
                 complete_frames=[start, stop] == [0, movie.scene.frame_count],
                 detector=dict(name="LoG", version=VERSION, radius_um=radius_um, threshold=threshold,
                               subpixel=True, median=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fiji-", dir=out.parent) as temp:
        # A separate uniquely named log survives failure without reserving the target name.
        from tempfile import mkdtemp

        logs = Path(mkdtemp(prefix=f".{out.name}-logs-", dir=out.parent))
        log = logs / "fiji.log"
        xml = Path(temp) / "detection.xml"
        run_fiji(request, xml, log, fiji, timeout_s)
        try:
            points = detection_xml(xml, request)
            movie.check_image()
        except (ValueError, KeyError, ET.ParseError) as exc:
            raise ValueError(f"Invalid Fiji detection output; see {log}: {exc}") from exc
        with product(out, "detection", attrs) as folder:
            write_points(folder / "points.csv", points)
            (folder / "fiji.log").write_bytes(log.read_bytes())
        log.unlink()
        logs.rmdir()
    return stage(out, "detection", movie)


def _png(image: Any) -> str:
    lo, hi = np.percentile(image, [1, 99.8])
    intensity = np.clip((image.astype(float) - lo) * (255 / max(hi - lo, 1)), 0, 255).astype("u1")

    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    height, width = intensity.shape
    raw = b"".join(b"\0" + row.tobytes() for row in intensity)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def overlay(movie: Movie, frame: int, annotations: list[str], caption: str, path: Path) -> None:
    """One native frame, drawn at eight times scale or at least 640 px for readable text."""
    s = movie.scene
    if not 0 <= frame < s.frame_count:
        raise ValueError("Preview frame is outside the movie")
    with tifffile.TiffFile(movie.image) as tif:
        bmp = _png(tif.pages[frame].asarray())
    side = max(s.pixels, 640)
    footer = 54
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side+footer}">',
             f'<image width="{side}" height="{side}" href="data:image/png;base64,{bmp}"/>',
             f'<g transform="scale({side / s.pixels})">', *annotations, '</g>',
             f'<rect y="{side}" width="{side}" height="{footer}" fill="#172832"/>',
             f'<text x="12" y="{side + 22}" fill="white" font-family="sans-serif" font-size="13">'
             f'{escape(caption)}</text>',
             f'<text x="12" y="{side + 42}" fill="#c4e7e0" font-family="sans-serif" font-size="13">'
             f'Frame {frame} (zero-based) | {s.pixel_size_um:.6g} um/px | ImageJ first pixel center origin</text>',
             '</svg>']
    path.write_text("\n".join(lines), encoding="utf-8")


def spot_mark(p: Point, pixel: float, color: str = "#51f2c2") -> str:
    return (f'<circle cx="{p.x / pixel + .5:.6f}" cy="{p.y / pixel + .5:.6f}" r="2.5"'
            f' fill="none" stroke="{color}" stroke-width=".65"/>')


def preview_detection(movie_dir: Path, detection: Path, frame: int, out: Path) -> None:
    movie = Movie.open(movie_dir)
    m = stage(detection, "detection", movie)
    a, b = m["frame_range"]
    if not a <= frame < b:
        raise ValueError("Frame is not covered by detection")
    points = read_points(detection / "points.csv", m["source"], a, b)
    d = m["detector"]
    caption = f"LoG radius {d['radius_um']:g} um, threshold {d['threshold']:g} | Detected frames [{a}, {b})"
    with product(out, "detection-preview", dict(source=m["source"], detection_id=m["id"], frame=frame)) as folder:
        overlay(movie, frame, [spot_mark(p, movie.scene.pixel_size_um) for p in points if p.frame == frame],
                caption, folder / "preview.svg")
