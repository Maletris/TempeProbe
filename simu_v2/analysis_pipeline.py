"""Run or resume the staged CPU workflow using immutable content-keyed products."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .analysis_artifacts import Movie, stage, unused, write_json
from .archive import MotionArchive
from .controller import render_archive
from .diffusion import analyze
from .exposure import ExposureSampler
from .linking import link, preview_links
from .localization import VERSION, detect, preview_detection
from .movie import _hash, _identity, verify_movie
from .roi import ROI, filter_roi, preview_roi
from .runner import RunPlan
from .settings import parse_settings
from .temperature import summarize_temperature
from .truth_analysis import score_links, score_points


def analyze_all(
    movie_dir: Path, cache: Path, *, radius_um: float = .24, threshold: float = 500, margin_um: float = .5,
    link_um: float | None = None, gap_um: float | None = None, allow_gap: bool = True, match_um: float = .45,
    preview_frame: int = 0, fiji: Path | None = None, truth: bool = True, timeout_s: float = 300,
) -> dict[str, Any]:
    movie = Movie.open(movie_dir)
    if not 0 <= preview_frame < movie.scene.frame_count:
        raise ValueError("Preview frame outside acquisition")
    identity = movie.source()
    products: dict[str, Path] = {}
    reused = []

    def use(kind: str, params: dict[str, Any], run: Callable[[Path], Any],
            expected: dict[str, Any] | None = None, *, from_movie: bool = True) -> dict[str, Any]:
        key = _identity(dict(source=identity, inputs=params, version=1))
        path = cache / (kind + "-" + key[:20])
        if path.exists():
            result = stage(path, kind, movie if from_movie else None)
            reused.append(kind)
        else:
            run(path)
            result = stage(path, kind, movie if from_movie else None)
        if expected and any(result[k] != v for k, v in expected.items()):
            raise ValueError(f"Cached {kind} product has incompatible inputs: {path}")
        products[kind] = path
        return result

    detector = dict(name="LoG", version=VERSION, radius_um=radius_um, threshold=threshold, subpixel=True, median=False)
    a = use("detection", detector, lambda p: detect(movie_dir, p, radius_um=radius_um, threshold=threshold,
                                                    fiji=fiji, timeout_s=timeout_s),
            dict(detector=detector, complete_frames=True))
    expected_roi = asdict(ROI(movie.scene.fov_um, movie.scene.pixel_size_um, margin_um))
    b = use("roi", dict(detection=a["id"], margin_um=margin_um),
            lambda p: filter_roi(movie_dir, products["detection"], p, margin_um=margin_um),
            dict(detection_id=a["id"], roi=expected_roi))
    c = use("linking", dict(roi=b["id"], link_um=link_um, gap_um=gap_um, allow_gap=allow_gap,
                           diffusion=movie.manifest["diffusion_um2_s"], exposure=movie.scene.exposure_s, version=VERSION),
            lambda p: link(movie_dir, products["roi"], p, link_um=link_um,
                           gap_um=gap_um, allow_gap=allow_gap, fiji=fiji, timeout_s=timeout_s),
            dict(roi_id=b["id"]))
    truth_key = {}
    if truth:
        # Cached scores cannot hide missing or changed motion/means files.
        verify_movie(movie_dir)
        truth_key = dict(motion_id=movie.manifest["motion_id"], means_sha=movie.manifest["files"]["exposure.h5"])
        d = use("localization-score", dict(roi=b["id"], match_um=match_um, **truth_key),
                lambda p: score_points(movie_dir, products["roi"], p, radius_um=match_um),
                dict(roi_id=b["id"], radius_um=match_um))
        use("link-score", dict(linking=c["id"], scoring=d["id"]),
            lambda p: score_links(movie_dir, products["roi"], products["linking"],
                                  products["localization-score"], p),
            dict(roi_id=b["id"], linking_id=c["id"], localization_score_id=d["id"]))
    e = use("diffusion", dict(linking=c["id"], truth=truth_key),
            lambda p: analyze(movie_dir, products["roi"], products["linking"], p, include_truth=truth),
            dict(roi_id=b["id"], linking_id=c["id"], endpoint_truth=truth))
    use("temperature", dict(diffusion=e["id"]),
        lambda p: summarize_temperature([products["diffusion"]], p), from_movie=False)
    use("detection-preview", dict(detection=a["id"], frame=preview_frame),
        lambda p: preview_detection(movie_dir, products["detection"], preview_frame, p),
        dict(detection_id=a["id"], frame=preview_frame))
    use("roi-preview", dict(roi=b["id"], frame=preview_frame),
        lambda p: preview_roi(movie_dir, products["detection"], products["roi"], preview_frame, p),
        dict(roi_id=b["id"], frame=preview_frame))
    use("link-preview", dict(linking=c["id"], frame=preview_frame),
        lambda p: preview_links(movie_dir, products["roi"], products["linking"], preview_frame, p),
        dict(linking_id=c["id"], frame=preview_frame))
    return dict(source=identity, products={k: str(v) for k, v in products.items()}, reused=reused)


def pipeline(config: Path, runs: Path, out: Path | None, *, fiji: Path | None = None,
             resume: bool = False, **options: Any) -> dict[str, Any]:
    settings = parse_settings(config.read_bytes())
    if settings.get("mode", "simulate") != "simulate":
        raise ValueError("Pipeline expects a new simulation config (mode=simulate)")
    settings["mode"] = "simulate"
    plan = RunPlan.from_settings(settings, runs, config.parent, fiji_root=fiji)
    if out is None:
        return {"suggested_out": str(plan.destination)}
    out = out.resolve()
    movie = out / "movie_001"
    motion = out / "motion.h5"
    # Analysis options are intentionally not part of the acquisition identity.
    recipe = _identity(dict(acquisition=plan.experiment.settings(), psf=plan.psf_info))
    if resume:
        marker = parse_settings((out / "pipeline.json").read_bytes())
        if marker["recipe"] != recipe:
            raise ValueError("Pipeline acquisition changed; choose a new batch")
        if not motion.is_file():
            raise ValueError("Motion did not complete; choose a new batch to resume from configuration")
        if movie.is_dir():
            verify_movie(movie, motion)
            prior = Movie.open(movie)
            if _identity(dict(acquisition=prior.manifest["config"], psf=prior.manifest["psf"])) != recipe:
                raise ValueError("Existing movie does not belong to pipeline")
    else:
        unused(out)
        result = plan.experiment.generate_motion(out, motion_snapshot=True)
        write_json(out / "pipeline.json", dict(recipe=recipe, config_sha256=_hash(config),
                                               motion_id=result["content_id"]))
        marker = parse_settings((out / "pipeline.json").read_bytes())
    with MotionArchive(motion) as archive:
        if archive.content_id != marker["motion_id"]:
            raise ValueError("Pipeline motion archive identity changed")
        archive.check_compatible(plan.experiment.scene, plan.experiment.sample)
        if not movie.is_dir():
            assert plan.optics is not None
            sampler = ExposureSampler.from_archive(archive, plan.experiment.brightness)
            render_archive(motion, movie, archive, plan.experiment, sampler, plan.optics, plan.psf_info)
    return analyze_all(movie, out / "analysis", fiji=fiji, **options)
