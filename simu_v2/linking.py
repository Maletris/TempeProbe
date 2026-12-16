"""Independent TrackMate Simple Sparse LAP and validated linear track tables."""

from collections import defaultdict
import csv
from dataclasses import astuple, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any
from xml.etree import ElementTree as ET

from .analysis_artifacts import Movie, product, stage, unused, write_json
from .localization import VERSION, Point, overlay, read_points, run_fiji, spot_mark
from .model import Tracking

EDGE_FIELDS = ("track_id", "source_id", "target_id", "frame_step")


@dataclass(frozen=True)
class Edge:
    track_id: int
    source_id: int
    target_id: int
    frame_step: int


def track_members(points: list[Point], edges: list[Edge], max_step: int) -> dict[int, int]:
    by_id = {p.id: p for p in points}
    if len(by_id) != len(points):
        raise ValueError("Duplicate point ID")
    if type(max_step) is not int or max_step not in (1, 2):
        raise ValueError("Supported maximum frame steps: 1 or 2")
    members: dict[int, int] = {}
    incoming, outgoing = set(), set()
    counts: dict[int, int] = defaultdict(int)
    starts: dict[int, set[int]] = defaultdict(set)
    ends: dict[int, set[int]] = defaultdict(set)
    for e in edges:
        u, v = e.source_id, e.target_id
        if u not in by_id or v not in by_id:
            raise ValueError("Edge has a missing endpoint")
        if not 1 <= e.frame_step <= max_step or e.frame_step != by_id[v].frame - by_id[u].frame:
            raise ValueError("Invalid edge frame step")
        if u in outgoing or v in incoming:
            raise ValueError("Duplicate edge or branching track")
        outgoing.add(u)
        incoming.add(v)
        for i in (u, v):
            if members.setdefault(i, e.track_id) != e.track_id or e.track_id < 0:
                raise ValueError("Inconsistent track ownership")
        counts[e.track_id] += 1
        starts[e.track_id].add(u)
        ends[e.track_id].add(v)
    for track in counts:
        if len(starts[track] - ends[track]) != 1:
            raise ValueError("Disconnected track ID")
    return members


def read_tracks(folder: Path, points: list[Point], data: dict[str, Any]) -> list[Edge]:
    with (folder / "edges.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(EDGE_FIELDS):
            raise ValueError("Invalid edge table columns")
        edges = [Edge(*(int(row[k]) for k in EDGE_FIELDS)) for row in reader]
    members = track_members(points, edges, data["tracker"]["max_step"])
    with (folder / "tracks.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = [(str(p.id), str(p.frame), str(members[p.id]) if p.id in members else "") for p in points]
    if [(row["point_id"], row["frame"], row["track_id"]) for row in rows] != expected:
        raise ValueError("Point and edge ownership disagree")
    return edges


def _read_xml(path: Path, points: list[Point], req: dict[str, Any]) -> tuple[list[Edge], dict[str, Any]]:
    root = ET.parse(path).getroot()
    t = root.find("./Settings/TrackerSettings")
    if root.get("version") != VERSION or t is None or t.get("TRACKER_NAME") != "SIMPLE_SPARSE_LAP_TRACKER":
        raise ValueError("Unexpected native TrackMate tracker or version")
    actual = dict(
        link_um=float(t.find("Linking").attrib["LINKING_MAX_DISTANCE"]),  # type: ignore[union-attr]
        gap_um=float(t.find("GapClosing").attrib["GAP_CLOSING_MAX_DISTANCE"]),  # type: ignore[union-attr]
        max_step=int(t.find("GapClosing").attrib["MAX_FRAME_GAP"]),  # type: ignore[union-attr]
        gap_open=t.find("GapClosing").get("ALLOW_GAP_CLOSING") == "true",  # type: ignore[union-attr]
        splitting=t.find("TrackSplitting").get("ALLOW_TRACK_SPLITTING") == "true",  # type: ignore[union-attr]
        merging=t.find("TrackMerging").get("ALLOW_TRACK_MERGING") == "true",  # type: ignore[union-attr]
    )
    if (any(actual[k] != req[k] for k in ("link_um", "gap_um", "max_step"))
            or actual["gap_open"] != (req["max_step"] > 1) or actual["splitting"] or actual["merging"]):
        raise ValueError("Actual XML tracker gates do not match request")
    native: dict[int, int] = {}
    ids: set[int] = set()
    by_id = {p.id: p for p in points}
    for node in root.findall("./Model/AllSpots/SpotsInFrame/Spot"):
        i, p = int(node.attrib["ID"]), int(node.attrib["name"])
        if i in native or p in ids or p not in by_id:
            raise ValueError("XML point set mismatch")
        row = by_id[p]
        if (int(float(node.attrib["FRAME"])) != row.frame or
                (float(node.attrib["POSITION_X"]), float(node.attrib["POSITION_Y"])) != (row.x, row.y)):
            raise ValueError("XML point frame or coordinate mismatch")
        native[i] = p
        ids.add(p)
    if ids != by_id.keys():
        raise ValueError("XML omitted effective detections")
    tracks = []
    for node in root.findall("./Model/AllTracks/Track"):
        pairs = []
        for edge in node.findall("Edge"):
            a, b = (native[int(edge.attrib[key])] for key in ("SPOT_SOURCE_ID", "SPOT_TARGET_ID"))
            if by_id[a].frame > by_id[b].frame:
                a, b = b, a
            pairs.append((a, b))
        if pairs:
            tracks.append(sorted(pairs))
    edges = [Edge(i, a, b, by_id[b].frame - by_id[a].frame)
             for i, pairs in enumerate(sorted(tracks)) for a, b in pairs]
    track_members(points, edges, req["max_step"])
    return edges, actual


def link(movie_dir: Path, effective: Path, out: Path, *, link_um: float | None = None,
         gap_um: float | None = None, allow_gap: bool = True, fiji: Path | None = None,
         timeout_s: float = 300) -> dict[str, Any]:
    movie = Movie.open(movie_dir)
    m = stage(effective, "roi", movie)
    points = read_points(effective / "points.csv", m["source"])
    budget = Tracking(link_um=link_um, gap_um=gap_um).budget(movie.scene, movie.manifest["diffusion_um2_s"])
    req: dict[str, Any] = dict(points=str((effective / "points.csv").resolve()), frames=movie.scene.frame_count,
               frame_interval_s=movie.scene.frame_interval_s, max_step=2 if allow_gap else 1,
               link_um=budget["link_um"], gap_um=budget["gap_um"])
    unused(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fiji-", dir=out.parent) as temp:
        logs = Path(mkdtemp(prefix=f".{out.name}-logs-", dir=out.parent))
        log = logs / "fiji.log"
        xml = Path(temp) / "trackmate.xml"
        run_fiji(req, xml, log, fiji, timeout_s)
        try:
            edges, actual = _read_xml(xml, points, req)
            if stage(effective, "roi", movie)["id"] != m["id"]:
                raise ValueError("Effective points changed during linking")
        except (ValueError, KeyError, ET.ParseError) as exc:
            raise ValueError(f"Invalid native tracks; see {log}: {exc}") from exc
        members = track_members(points, edges, req["max_step"])
        tracker = dict(name="Simple Sparse LAP", version=VERSION, budget=budget, **actual)
        with product(out, "linking", dict(source=m["source"], roi_id=m["id"], tracker=tracker)) as folder:
            (folder / "trackmate.xml").write_bytes(xml.read_bytes())
            (folder / "fiji.log").write_bytes(log.read_bytes())
            (folder / "points.csv").write_bytes((effective / "points.csv").read_bytes())
            for name, header, rows in (
                ("edges.csv", EDGE_FIELDS, [astuple(e) for e in edges]),
                ("tracks.csv", ("point_id", "frame", "track_id"), [(p.id, p.frame, members.get(p.id, "")) for p in points]),
            ):
                with (folder / name).open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
            write_json(folder / "summary.json", dict(points=len(points), edges=len(edges),
                                                      tracks=len(set(members.values())), tracker=tracker))
        log.unlink()
        logs.rmdir()
    return stage(out, "linking", movie)


def preview_links(movie_dir: Path, effective: Path, linking: Path, frame: int, out: Path) -> None:
    movie = Movie.open(movie_dir)
    roi = stage(effective, "roi", movie)
    tracks = stage(linking, "linking", movie)
    if tracks["roi_id"] != roi["id"]:
        raise ValueError("Linking and effective points have different provenance")
    pts = read_points(effective / "points.csv", roi["source"])
    edges = read_tracks(linking, pts, tracks)
    p = movie.scene.pixel_size_um
    by_id = {spot.id: spot for spot in pts}
    marks = [spot_mark(spot, p) for spot in pts if spot.frame == frame]
    start = frame
    for e in edges:
        a, b = by_id[e.source_id], by_id[e.target_id]
        if b.frame == frame:
            start = min(start, a.frame)
            style = 'stroke="#ffd36c" stroke-dasharray="2 1"' if e.frame_step > 1 else 'stroke="#57dad7"'
            marks.append(f'<line x1="{a.x/p+.5}" y1="{a.y/p+.5}" x2="{b.x/p+.5}" y2="{b.y/p+.5}" '
                         f'{style} stroke-width=".7"/>')
    with product(out, "link-preview", dict(source=roi["source"], linking_id=tracks["id"], frame=frame)) as folder:
        overlay(movie, frame, marks, f"Frames [{start}, {frame + 1}) | solid adjacent, dashed gap",
                folder / "preview.svg")
