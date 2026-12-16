import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile

from simu_v2.analysis_artifacts import Movie, product, stage
from simu_v2.analysis_figures import plot_distribution, plot_temperature
from simu_v2.analysis_pipeline import analyze_all, pipeline
from simu_v2.controller import Experiment, replay_movie
from simu_v2.diffusion import analyze, observed, summarize
from simu_v2.linking import Edge, link, preview_links, read_tracks
from simu_v2.localization import Point, detect, preview_detection, read_points, write_points
from simu_v2.model import Scene
from simu_v2.movie import _hash, _identity
from simu_v2.roi import ROI, density, filter_roi, preview_roi
from simu_v2.temperature import aggregate, summarize_temperature
from simu_v2.truth_analysis import Match, localization_metrics, match_frame, score_edges, score_links, score_points


FIJI = Path(os.environ.get("FIJI_ROOT", "D:/App/fiji-win64/Fiji.app"))
native = pytest.mark.skipif(not (FIJI / "jars/TrackMate-7.14.0.jar").is_file(),
                            reason="Fiji TrackMate 7.14.0 not installed")


@pytest.fixture
def movie_folder(tmp_path):
    import json

    source = tmp_path / "motion"
    Experiment(Scene(frame_count=3, seed=731, fov_um=8, pixels=80, motion_span_um=(12, 12, 6),
                     fixed_concentration_um3=.3)).generate_motion(source)
    stack = np.zeros((5, 9, 9), dtype=np.uint16)
    stack[:, 4, 4] = 5
    stack[:, 3:6, 3:6] += 1
    tifffile.imwrite(tmp_path / "psf.tif", stack, photometric="minisblack")
    cal = tmp_path / "psf.json"
    cal.write_text(json.dumps(dict(stack="psf.tif", dxy_um=.12, dz_um=.5, center_xy=[4, 4],
                                   focus_index=2, index_base=0, z_order="ascending")))
    out = tmp_path / "movie"
    replay_movie(source / "motion.h5", out, measured_psf=cal, brightness_mean=120_000)
    return out


@native
def test_native_detection_does_not_read_truth_and_can_preview_empty_frames(movie_folder, tmp_path):
    movie = Movie.open(movie_folder)
    movie_dir = movie_folder
    (movie_dir / "exposure.h5").unlink()
    out = tmp_path / "spots"
    report = detect(movie_dir, out, threshold=50, fiji=FIJI)
    points = read_points(out / "points.csv", report["source"])
    assert points and report["complete_frames"] and report["detector"]["subpixel"]
    assert [p.id for p in points] == list(range(len(points)))
    preview_detection(movie_dir, out, 1, tmp_path / "preview")
    assert "Detected frames [0, 3)" in (tmp_path / "preview/preview.svg").read_text()
    filter_roi(movie_dir, out, tmp_path / "roi")
    preview_roi(movie_dir, out, tmp_path / "roi", 0, tmp_path / "roi-preview")
    assert stage(tmp_path / "roi", "roi")["density"]["value"] is None
    assert _hash(movie.image) == movie.image_sha


def test_edge_margin_and_density_do_not_round_to_pixels():
    roi = ROI(50, 50 / 417)
    low, high = roi.bounds_um
    assert (low, high) == pytest.approx((.4400479616, 49.4400479616))
    assert roi.contains(low, low) and not roi.contains(high, low) and not roi.contains(low, high)
    assert not roi.contains(np.nextafter(low, -np.inf), low)
    points = [Point(i, i % 100, 10, 10, 0) for i in range(2401)]
    assert density(points + [Point(2401, 100, 10, 10, 0)], roi, 101)["value"] == .01
    assert density(points, roi, 99)["value"] is None
    assert ROI(50, 50 / 417, 0).contains(0, 0)
    with pytest.raises(ValueError):
        ROI(50, 50 / 417, 25)


@pytest.fixture
def known_movie(tmp_path):
    import json

    # Make a normal product to obtain its schema, then replace the test image with
    # known, subpixel Gaussian centers. The native detector sees only the TIFF.
    motion = tmp_path / "empty-motion"
    scene = Scene(frame_count=4, pixels=80, fov_um=8, fixed_concentration_um3=0)
    Experiment(scene).generate_motion(motion)
    out = tmp_path / "known"
    replay_movie(motion / "motion.h5", out, generator=dict(size_xy=33, size_z=9))
    config = out / "config.json"
    meta = json.loads(config.read_bytes())
    y, x = np.indices((80, 80))
    centers = [(24.3, 23.7), (25.4, 23.9), None, (26.6, 24.2)]
    images = np.full((4, 80, 80), 100.)
    for i, center in enumerate(centers):
        if center:
            for cx, cy in (center, (3.1, 52.2)):
                images[i] += 17000 * np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * 1.8**2))
    tifffile.imwrite(out / "movie.tif", images.astype("uint16"), imagej=True, resolution=(10, 10),
                     metadata=dict(axes="TYX", unit="um", finterval=.01, exposure_s=.01, tunit="s",
                                   movie_id=meta["movie_id"]))
    meta["files"]["movie.tif"] = _hash(out / "movie.tif")
    del meta["manifest_sha256"]
    meta["manifest_sha256"] = _identity(meta)
    config.write_text(json.dumps(meta))
    return out


@native
def test_native_coordinates_boundary_partial_preview_and_relink(known_movie, tmp_path):
    image = Movie.open(known_movie)
    detection, effective = tmp_path / "detect", tmp_path / "effective"
    d = detect(known_movie, detection, fiji=FIJI)
    spots = read_points(detection / "points.csv", d["source"])
    assert [s.frame for s in spots if s.x > .5] == [0, 1, 3]
    assert len(spots) == 6
    np.testing.assert_allclose(
        [(s.x, s.y) for s in spots if s.x > .5], [(2.43, 2.37), (2.54, 2.39), (2.66, 2.42)], atol=.012
    )
    preview_detection(known_movie, detection, 2, tmp_path / "empty")
    assert "<circle" not in (tmp_path / "empty/preview.svg").read_text()
    partial = tmp_path / "partial"
    p = detect(known_movie, partial, frame_range=(1, 3), fiji=FIJI)
    assert [s.frame for s in read_points(partial / "points.csv", p["source"], 1, 3)] == [1, 1]
    with pytest.raises(ValueError, match="Full movie"):
        filter_roi(known_movie, partial, effective)
    m = filter_roi(known_movie, detection, effective)
    points = read_points(effective / "points.csv", m["source"])
    assert [p.id for p in points] == [p.id for p in spots if p.x > .5]
    raw_hash = _hash(detection / "points.csv")
    for allowed in (True, False):
        out = tmp_path / str(allowed)
        report = link(known_movie, effective, out, allow_gap=allowed, fiji=FIJI)
        expected = [Edge(0, points[0].id, points[1].id, 1)]
        if allowed:
            expected.append(Edge(0, points[1].id, points[2].id, 2))
        assert read_tracks(out, points, report) == expected
        preview_links(known_movie, effective, out, 3, tmp_path / f"preview-{allowed}")
        assert ("stroke-dasharray" in (tmp_path / f"preview-{allowed}/preview.svg").read_text()) == allowed
    assert image.image_sha == _hash(image.image) and raw_hash == _hash(detection / "points.csv")
    zero = filter_roi(known_movie, detection, tmp_path / "zero", margin_um=0)
    assert read_points(tmp_path / "zero/points.csv", zero["source"]) == spots


@native
def test_empty_and_single_time_point_linkage(movie_folder, tmp_path):
    movie = Movie.open(movie_folder)
    for i, spots in enumerate(([], [Point(1, 0, 2, 2, 100), Point(2, 0, 3, 2, 100)])):
        roi = tmp_path / f"roi-{i}"
        with product(roi, "roi", dict(source=movie.source())) as folder:
            write_points(folder / "points.csv", spots)
        out = tmp_path / f"link-{i}"
        report = link(movie_folder, roi, out, fiji=FIJI)
        assert read_tracks(out, spots, report) == []


def test_fiji_failure_does_not_publish_output_and_keeps_log(movie_folder, tmp_path):
    dest = tmp_path / "detections"
    with pytest.raises(ValueError, match="TrackMate 7.14.0"):
        detect(movie_folder, dest, fiji=tmp_path / "missing")
    assert not dest.exists()
    assert len(list(tmp_path.glob(".*-logs-*/fiji.log"))) == 1


def test_endpoint_eligibility_and_cardinality_before_distance():
    roi = ROI(50, .125)
    a = np.array([[0, 0, 0], [0, 0, 2], [25, 0, 0], [25, 0, 0], [-24.5, 0, -1]])
    b = np.array([[30, 0, 3], [25, 0, 0], [0, 0, 1], [-26, 0, 0], [25, 0, 0]])
    assert roi.endpoints(a, b, -1, 1).tolist() == [True, False, True, False, True]
    ids = np.array([10, 11])
    xy = np.array([[0., 0.], [.4, 0.]])
    pts = [Point(3, 0, .15, 0, 1), Point(4, 0, -.25, 0, 1)]
    matches = match_frame(ids, xy, pts, .3)
    assert [(m.point_id, m.particle_id) for m in matches] == [(3, 11), (4, 10)]
    assert match_frame(ids[::-1], xy[::-1], pts[::-1], .3) == matches
    metrics = localization_metrics(5, 4, [*matches, Match(0, 5, 12, .1)])
    assert metrics["missed"]["value"] == .4
    assert metrics["unmatched"]["value"] == .25
    assert metrics["jaccard"]["value"] == .5
    assert localization_metrics(0, 0, [])["jaccard"]["value"] is None


def test_edge_diagnostics_distinguish_wrong_missed_and_unmatched():
    points = [Point(i, f, 0, 0, 1) for i, f in enumerate([0, 1, 3, 0, 1, 0, 1, 0, 1])]
    links = [Edge(1, 0, 1, 1), Edge(1, 1, 2, 2), Edge(2, 3, 6, 1), Edge(3, 7, 8, 1)]
    matches = [Match(points[i].frame, i, p, 0) for i, p in [(0, 1), (1, 1), (2, 1), (3, 2), (4, 2), (6, 3), (7, 4)]]
    result, classified, missing = score_edges(points, links, matches, 2)
    assert result["total"]["wrong_rate"]["value"] == 1 / 3
    assert result["total"]["undecided_fraction"]["value"] == 1 / 4
    assert result["total"]["missed_rate"]["value"] == 1 / 3
    assert result["gap"]["missed"] == 0 and len(classified) == 4 and missing == [(2, 3, 4, 1)]
    assert score_edges(points, links[:1], matches[:3], 2)[0]["gap"]["missed"] == 1
    assert score_edges(points, links[:1], matches[:3], 1)[0]["gap"]["expected"] == 0
    with pytest.raises(ValueError, match="Disconnected"):
        score_edges(points, [links[0], Edge(1, 3, 4, 1)], matches, 2)


@native
def test_native_movie_truth_and_links_share_only_verified_artifacts(movie_folder, tmp_path):
    spots, effective, tracked, scored = (tmp_path / name for name in ("spots", "roi", "links", "points-score"))
    detect(movie_folder, spots, threshold=50, fiji=FIJI)
    filter_roi(movie_folder, spots, effective)
    link(movie_folder, effective, tracked, fiji=FIJI)
    score_points(movie_folder, effective, scored)
    report = score_links(movie_folder, effective, tracked, scored, tmp_path / "link-score")
    assert report["roi_id"] == stage(effective, "roi")["id"]
    assert (scored / "counts.csv").read_text().count("\n") == 4
    analyze(movie_folder, effective, tracked, tmp_path / "with-truth", include_truth=True)
    (movie_folder / "exposure.h5").unlink()
    with pytest.raises(OSError):
        score_points(movie_folder, effective, tmp_path / "no-score")
    assert not (tmp_path / "no-score").exists()
    analyze(movie_folder, effective, tracked, tmp_path / "without-truth")
    with_truth, without_truth = [json.loads((tmp_path / f"{k}-truth/summary.json").read_bytes())
                                 for k in ("with", "without")]
    assert with_truth["observed"] == without_truth["observed"]
    assert with_truth["endpoint_reference"] and without_truth["endpoint_reference"] is None
    assert (tmp_path / "with-truth/distribution.svg").is_file()


def test_overall_diffusion_pairs_are_equal_weight_not_pooled():
    pts = [Point(i, frame, x, 0, 1) for i, (frame, x) in enumerate([
        (0, 0), (1, 1), (2, 5), (0, 2), (1, 5), (1, 7), (3, 10), (3, 9)])]
    edges = [Edge(0, 0, 1, 1), Edge(0, 1, 2, 1), Edge(1, 3, 4, 1), Edge(2, 5, 6, 2)]
    rows = observed(pts, edges, 4, .01, 2)
    assert [r.count for r in rows] == [2, 1, 0]
    assert [r.mean_xy_um for r in rows] == [2, 4, None]
    assert summarize(rows)["value"] == pytest.approx(10 / (math.pi * .01))
    assert summarize(observed(pts, [], 4, .01, 2))["value"] is None


def _condition_for_temperature():
    return dict(medium="water", diameter_nm=200., concentration_um3=.025, motion_span_um=[100, 100, 40],
                frames=100, exposure_s=.01, frame_interval_s=.01, fov_um=50., pixels=417,
                particle_intensity={"mean": 100000}, camera={"qe": .9}, psf={"model": "GL"},
                detector={"threshold": 500}, roi={"margin_um": .5}, tracker={"max_step": 2}, gate_policy={})


def test_temperature_groups_replays_before_independent_means_and_replots(tmp_path):
    from simu_v2.diffusion import METHOD, UNIT
    from simu_v2.sample import Brightness, Medium, Particle, Sample

    condition = _condition_for_temperature()

    def report(v, m, j, temp=25, c=condition):
        theory = Sample(Medium("water", temp), Particle(200, Brightness()), .025, (100,100,40)).diffusion_um2_s
        return dict(method=METHOD, unit=UNIT, temperature_source="simulation_scene", temperature_c=temp,
                    observed=dict(value=v, unit=UNIT), movie_id=str(j)*64, motion_id=str(m)*64, seed=m,
                    conditions=c, theoretical_D_um2_s=theory)

    entries = [("a", report(2, 1, 1)), ("b", report(4, 1, 2)), ("c", report(5, 2, 3)),
               ("duplicate", report(5, 2, 3)), ("single", report(7, 3, 4, 30)),
               ("empty", report(None, 4, 5, 35)), ("other", report(8, 1, 6, c={**condition, "fov_um": 49.}))]
    rows, audit, _ = aggregate(entries)
    row = next(r for r in rows if r["movies_n"] == 3)
    assert row["independent_n"] == 2 and row["mean_D_um2_s"] == 4
    assert row["ci_low_um2_s"] == pytest.approx(4 - 12.706204736)
    assert next(r for r in rows if r["temperature_c"] == 30)["ci_high_um2_s"] is None
    assert next(r for r in rows if r["temperature_c"] == 35)["mean_D_um2_s"] is None
    assert audit[3]["exclusion"] == "duplicate movie"
    files = []
    for name, data in entries:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        files.append(path)
    out = tmp_path / "temperatures"
    summarize_temperature(files, out)
    plot_temperature(out / "temperature_D.csv", tmp_path / "redrawn")
    assert (tmp_path / "redrawn.png").stat().st_size > 1000


@native
def test_pipeline_resumes_failed_fiji_and_reuses_unaffected_stages(tmp_path):
    config = tmp_path / "settings.json"
    data = dict(scene=dict(frame_count=4, seed=731, fov_um=8, pixels=80, motion_span_um=[12,12,6],
                           fixed_concentration_um3=.3),
                psf=dict(model="Gibson-Lanni", size_xy=65, size_z=9, dxy_nm=40, dz_nm=250),
                particle_intensity={"mean": 150000})
    config.write_text(json.dumps(data))
    runs = tmp_path / "runs"
    out = Path(pipeline(config, runs, None, fiji=FIJI)["suggested_out"])
    assert not runs.exists()
    with pytest.raises(RuntimeError, match="timed out"):
        pipeline(config, runs, out, fiji=FIJI, threshold=50, timeout_s=.01)
    movie = out / "movie_001"
    assert (movie / "exposure.h5").is_file()
    image_sha = _hash(movie / "movie.tif")
    first = pipeline(config, runs, out, resume=True, fiji=FIJI, threshold=50)
    paths = first["products"]
    assert {"detection", "roi", "linking", "localization-score", "link-score", "diffusion", "temperature"} <= paths.keys()
    assert not first["reused"]
    resumed = pipeline(config, runs, out, resume=True, fiji=FIJI, threshold=50, match_um=.35)
    for k in paths:
        assert (paths[k] == resumed["products"][k]) == (k not in ("localization-score", "link-score"))
    changed = analyze_all(movie, out / "analysis", threshold=50, margin_um=.75, link_um=.7, fiji=FIJI)
    assert changed["products"]["detection"] == paths["detection"]
    assert changed["products"]["roi"] != paths["roi"] and changed["products"]["linking"] != paths["linking"]
    assert image_sha == _hash(movie / "movie.tif")
    d = Path(paths["diffusion"])
    plot_distribution(d / "adjacent_pairs.csv", d / "summary.json", tmp_path / "redrawn-distribution")
    assert (tmp_path / "redrawn-distribution.svg").is_file()
    config.write_text(json.dumps({**data, "scene": {**data["scene"], "seed": 700}}))
    with pytest.raises(ValueError, match="acquisition changed"):
        pipeline(config, runs, out, resume=True, fiji=FIJI, threshold=50)
