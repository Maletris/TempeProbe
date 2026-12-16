from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .model import EMCCD, Scene, Tracking
from .sample import Brightness, Medium, Particle, Sample, finite
from .settings import parse_settings
from .streams import RandomStreams

if TYPE_CHECKING:
    from .archive import MotionArchive
    from .exposure import ExposureSampler
    from .optics import Optics

Progress = Callable[[str, int, int], None]


def _frames[T](items: Iterable[T], stage: str, total: int, progress: Progress | None) -> Iterator[T]:
    if progress is not None:
        progress(stage, 0, total)
    for i, item in enumerate(items, 1):
        yield item
        if progress is not None:
            progress(stage, i, total)


def _section(source: dict[str, Any], key: str, **overrides: Any) -> dict[str, Any]:
    values = source.get(key, {})
    if not isinstance(values, dict):
        raise ValueError(f"{key} must be a JSON object")
    return {**values, **{k: v for k, v in overrides.items() if v is not None}}


@dataclass(frozen=True)
class Experiment:
    scene: Scene
    brightness: Brightness = Brightness()
    tracking: Tracking = Tracking()
    camera: EMCCD = EMCCD()
    sample: Sample = field(init=False)
    tracking_gate_budget: dict[str, object] = field(init=False)

    def __post_init__(self) -> None:
        scene = self.scene
        sample = Sample(
            Medium(scene.medium, scene.temperature_c), Particle(scene.diameter_nm, self.brightness),
            scene.fixed_concentration_um3, scene.motion_span_um,
        )
        object.__setattr__(self, "sample", sample)
        self.tracking.analysis_side_um(scene)
        object.__setattr__(self, "tracking_gate_budget", self.tracking.budget(scene, sample.diffusion_um2_s))

    @classmethod
    def load(cls, config: Path | dict[str, Any] | None = None, *, brightness_mean: float | None = None,
             background_per_pixel_s: float | None = None,
             brightness_std: float | None = None, edge_margin_um: float | None = None,
             link_um: float | None = None, gap_um: float | None = None,
             **overrides: Any) -> "Experiment":
        source = parse_settings(config.read_bytes()) if isinstance(config, Path) else (config or {})
        if unknown := source.keys() - {"scene", "random_streams", "particle_intensity", "tracking", "camera"}:
            raise ValueError(f"Unknown configuration sections: {', '.join(sorted(unknown))}")
        if "random_streams" in source and source["random_streams"] != RandomStreams.policy():
            raise ValueError("Incompatible random_streams policy; check the algorithm, version and indices")
        scene = _section(source, "scene", **overrides)
        if isinstance(scene.get("motion_span_um"), list):
            scene["motion_span_um"] = tuple(scene["motion_span_um"])
        brightness = _section(source, "particle_intensity", mean=brightness_mean, std=brightness_std)
        if "mean" in brightness and "std" not in brightness:
            brightness["std"] = finite("particle_intensity.mean", brightness["mean"]) * Brightness.relative_std
        tracking = _section(source, "tracking", edge_margin_um=edge_margin_um, link_um=link_um, gap_um=gap_um)
        camera = _section(source, "camera", background_per_pixel_s=background_per_pixel_s)
        # Templates group sensor geometry with the camera; archives retain the original scene layout.
        for key in ("fov_um", "pixels"):
            if key in camera:
                if key in source.get("scene", {}):
                    raise ValueError(f"Specify {key} only once, under camera or scene")
                scene.setdefault(key, camera.pop(key))
        if "background_qe" in camera:
            old_qe = finite("background_qe", camera.pop("background_qe"))
            if old_qe != camera.get("qe", EMCCD.qe):
                raise ValueError("旧配置的 background_qe 与 qe 不同，无法直接复用。请确认后只保留统一的 qe。")
        return cls(Scene(**scene), Brightness(**brightness), Tracking(**tracking), EMCCD(**camera))

    def settings(self) -> dict[str, Any]:
        return {
            "scene": asdict(self.scene),
            "particle_intensity": asdict(self.brightness),
            "tracking": asdict(self.tracking),
            "camera": asdict(self.camera),
            "random_streams": RandomStreams.policy(),
        }

    def suggest_out(self, runs: Path = Path("runs")) -> Path:
        s = self.scene
        exposure = (Decimal(str(s.exposure_s)) * 1000).normalize()
        temp = Decimal(str(s.temperature_c)).normalize()
        diameter = Decimal(str(s.diameter_nm)).normalize()
        stem = f"{date.today().isoformat()}_{temp:f}C_{s.medium}_{exposure:f}ms_{diameter:f}nm"
        base = runs / stem
        candidate = base
        index = 2
        while candidate.exists() or candidate.is_symlink():
            candidate = base.with_name(f"{stem}_{index:02d}")
            index += 1
        return candidate

    def prepare_batch(self, out: Path, *, motion_snapshot: bool = False) -> Path:
        """An explicitly confirmed destination is never silently renamed."""
        snapshot = json.dumps(self.settings(), indent=2, allow_nan=False) + "\n"
        try:
            out.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"Output already exists: {out}") from exc
        config = out / ("motion_config.json" if motion_snapshot else "config.json")
        pending = config.with_suffix(".json.tmp")
        with pending.open("x", encoding="utf-8") as stream:
            stream.write(snapshot)
        pending.rename(config)
        return config

    def generate_motion(self, out: Path, *, motion_snapshot: bool = False,
                        progress: Progress | None = None) -> dict[str, object]:
        from .archive import write_motion
        from .motion import motion_frames

        self.prepare_batch(out, motion_snapshot=motion_snapshot)
        path = out / "motion.h5"
        frames = _frames(motion_frames(self.scene, self.sample), "motion", self.scene.frame_count, progress)
        content_id = write_motion(path, self.scene, self.sample, frames)
        return {"archive": str(path), "content_id": content_id, "frames": self.scene.frame_count}


def inspect_motion(path: Path, frame: int | None = None, particle_id: int | None = None) -> dict[str, Any]:
    import numpy as np

    from .archive import MotionArchive
    from .motion import motion_statistics

    if particle_id is not None and (frame is None or particle_id < 0):
        raise ValueError("A nonnegative --particle-id requires --frame")
    with MotionArchive(path) as archive:
        meta = archive.metadata
        result: dict[str, Any] = {"content_id": archive.content_id, "metadata": meta}
        if frame is None:
            selected = iter(archive)
        else:
            record = archive[frame]
            selected = iter([record])
            result.update(frame=frame, start_s=record.start_s, end_s=record.end_s)
            if particle_id is not None:
                index = record.particle_row(particle_id)
                result["particle"] = {
                    "id": particle_id, "start_xyz_um": record.start_xyz[index].tolist(),
                    "end_xyz_um": record.end_xyz[index].tolist(),
                }
        statistics = motion_statistics(
            selected, np.asarray(meta["motion_span_um"]), meta["concentration_um3"]
        )
        statistics["theoretical_exposure_variance_um2"] = 2 * meta["diffusion_um2_s"] * meta["exposure_s"]
        result["statistics"] = statistics
        result["verified_frames"] = len(archive) if frame is None else 1
        return result


def _replay_inputs(
    path: Path, archive: "MotionArchive", config: Path | None, *,
    settings: dict[str, Any] | None = None, **overrides: Any,
) -> tuple[Experiment, "ExposureSampler", Path | None]:
    from .exposure import ExposureSampler

    if config is None:
        for name in ("motion_config.json", "config.json"):
            if path.with_name(name).is_file():
                config = path.with_name(name)
                break
    if config is None:
        for key, value in archive.motion_settings().items():
            overrides.setdefault(key, value)
    experiment = Experiment.load(config if settings is None else settings, **overrides)
    archive.check_compatible(experiment.scene, experiment.sample)
    return experiment, ExposureSampler.from_archive(archive, experiment.brightness), config


def inspect_exposure(
    path: Path, frame: int | None = None, particle_id: int | None = None, *,
    config: Path | None = None, brightness_mean: float | None = None, brightness_std: float | None = None,
) -> dict[str, Any]:
    """Check exposure means only; the archive owns the motion, timing and seed."""
    import numpy as np

    from .archive import MotionArchive

    if particle_id is not None and (frame is None or particle_id < 0):
        raise ValueError("A nonnegative --particle-id requires --frame")
    with MotionArchive(path) as archive:
        experiment, sampler, config = _replay_inputs(
            path, archive, config, brightness_mean=brightness_mean, brightness_std=brightness_std,
        )
        result: dict[str, Any] = {
            "motion_id": archive.content_id, "seed": sampler.streams.seed,
            "exposure_s": sampler.exposure_s, "diffusion_um2_s": sampler.diffusion_um2_s,
            "particle_intensity": asdict(experiment.brightness),
            "brightness_config": str(config) if config else None,
            "frames": len(archive) if frame is None else 1,
        }
        records = nodes = zero = 0
        squared = np.zeros(3)
        for motion in (archive if frame is None else [archive[frame]]):
            row = motion.particle_row(particle_id) if particle_id is not None else None
            summary = sampler.means(motion)
            records += len(summary.ids)
            nodes += int(summary.counts.sum())
            zero += summary.zero_nodes
            midpoint = (motion.start_xyz + motion.end_xyz) * .5
            squared += np.sum((summary.mean_xyz_um - midpoint) ** 2, axis=0)
            if frame is not None:
                result.update(frame=frame, start_s=motion.start_s, end_s=motion.end_s)
            if row is not None and particle_id is not None:
                result["particle"] = {
                    "id": particle_id, "rate_per_s": sampler.rate(particle_id),
                    "node_count": int(summary.counts[row]),
                    "start_xyz_um": motion.start_xyz[row].tolist(), "end_xyz_um": motion.end_xyz[row].tolist(),
                    "mean_xyz_um": summary.mean_xyz_um[row].tolist(),
                }
        result.update(records=records, node_count=nodes, zero_node_records=zero,
                      mean_nodes_per_record=nodes / records if records else None,
                      mean_to_midpoint_rms_um=np.sqrt(squared / records).tolist() if records else None)
        return result


def _optical_inputs(
    path: Path, archive: "MotionArchive", config: Path | None, psf_nm: float | None,
    psf_dir: Path | None, measured_psf: Path | None, generator: dict[str, Any] | None, **overrides: Any,
) -> tuple[Experiment, "ExposureSampler", "Optics", dict[str, Any]]:
    from .optics import Optics
    from .psf import load_psf

    settings = parse_settings(config.read_bytes()) if config is not None else None
    prior_psf = None
    if settings is not None and "format" in settings:
        from .movie import check_recipe

        check_recipe(settings)
        if settings["motion_id"] != archive.content_id:
            raise ValueError("Movie motion_id does not match the archive")
        if psf_nm is None and measured_psf is None and generator is None:
            if psf_dir is not None:
                raise ValueError("With a movie configuration, --psf-dir requires explicit --psf-nm")
            prior_psf = settings["psf"]
            if prior_psf["kind"] == "measured":
                measured_psf = Path(prior_psf["calibration"])
            elif prior_psf["kind"] == "psfgenerator":
                generator = prior_psf["settings"]
            else:
                raise ValueError("Legacy PSF recipe: select --psf-model or --measured-psf explicitly")
        elif settings["psf"]["kind"] == "psfgenerator" and psf_dir is None and measured_psf is None:
            generator = {**settings["psf"]["settings"], **(generator or {})}
        settings = settings["config"]
    experiment, sampler, _ = _replay_inputs(path, archive, config, settings=settings, **overrides)
    psf, info = load_psf(psf_nm, psf_dir, measured_psf, generator=generator)
    if prior_psf is not None and prior_psf != info:
        raise ValueError("PSF source or calibration changed; specify a new PSF explicitly")
    optics = Optics.from_scene(experiment.scene, psf)
    optics.region.check_coverage(archive.metadata["motion_span_um"])
    return experiment, sampler, optics, info


def inspect_optics(
    path: Path, frame: int | None = None, *, config: Path | None = None,
    psf_nm: float | None = None, psf_dir: Path | None = None, measured_psf: Path | None = None,
    generator: dict[str, Any] | None = None,
    brightness_mean: float | None = None, brightness_std: float | None = None,
    fov_um: float | None = None, pixels: int | None = None, pixel_um: float | None = None,
    edge_margin_um: float | None = None, with_camera: bool = False, background_per_pixel_s: float | None = None,
) -> dict[str, Any]:
    """Inspect one optical budget per frame, without storing photon positions."""
    from .archive import MotionArchive

    with MotionArchive(path) as archive:
        experiment, sampler, optics, info = _optical_inputs(
            path, archive, config, psf_nm, psf_dir, measured_psf, generator,
            brightness_mean=brightness_mean, brightness_std=brightness_std,
            fov_um=fov_um, pixels=pixels, pixel_um=pixel_um, edge_margin_um=edge_margin_um,
            background_per_pixel_s=background_per_pixel_s,
        )
        budgets: list[dict[str, Any]] = []
        for record in (archive if frame is None else [archive[frame]]):
            if with_camera:
                from .imaging import capture

                budgets.append(capture(record, sampler, optics, experiment.camera).budget)
            else:
                _, budget = optics.expose(record, sampler)
                budgets.append(asdict(budget))
        return {
            "motion_id": archive.content_id, "seed": sampler.streams.seed,
            "exposure_s": sampler.exposure_s, "particle_intensity": asdict(sampler.brightness),
            "camera": {**asdict(optics.camera), "pixel_um": optics.camera.pixel_um,
                       "center_xyz_um": [0, 0, 0]},
            "candidate": asdict(optics.region),
            "readout": asdict(experiment.camera) if with_camera else None,
            "psf": info,
            "budgets": budgets,
        }


def replay_movie(
    path: Path, out: Path | None, *, config: Path | None = None, motion_id: str | None = None,
    psf_nm: float | None = None, psf_dir: Path | None = None, measured_psf: Path | None = None,
    generator: dict[str, Any] | None = None,
    brightness_mean: float | None = None, brightness_std: float | None = None,
    background_per_pixel_s: float | None = None, fov_um: float | None = None,
    pixels: int | None = None, pixel_um: float | None = None, edge_margin_um: float | None = None,
) -> dict[str, Any]:
    """Preview with out=None; otherwise render a new directory from immutable endpoints."""
    from .archive import MotionArchive
    if path.suffix.lower() == ".npz":
        raise ValueError("Legacy NPZ is not a motion endpoint archive")
    with MotionArchive(path) as archive:
        if motion_id is not None and motion_id != archive.content_id:
            raise ValueError("Requested motion_id does not match the archive")
        experiment, sampler, optics, info = _optical_inputs(
            path, archive, config, psf_nm, psf_dir, measured_psf, generator,
            brightness_mean=brightness_mean, brightness_std=brightness_std,
            background_per_pixel_s=background_per_pixel_s, fov_um=fov_um, pixels=pixels,
            pixel_um=pixel_um, edge_margin_um=edge_margin_um,
        )
        if out is None:
            return {"suggested_out": str(experiment.suggest_out()), "motion_id": archive.content_id}
        return render_archive(path, out, archive, experiment, sampler, optics, info)


def render_archive(
    path: Path, out: Path, archive: "MotionArchive", experiment: Experiment,
    sampler: "ExposureSampler", optics: "Optics", info: dict[str, Any], progress: Progress | None = None,
) -> dict[str, Any]:
    """Render the already validated inputs shared by both launchers."""
    from .imaging import capture
    from .movie import write_movie

    scene = experiment.scene
    recipe = {
        "motion_id": archive.content_id, "motion_path": str(path.resolve()),
        "config": experiment.settings(), "diffusion_um2_s": sampler.diffusion_um2_s,
        "psf": info, "candidate": asdict(optics.region),
        "geometry": {
            "center_xyz_um": [0, 0, 0], "pixel_um": scene.pixel_size_um,
            "first_pixel_center_um": (scene.pixel_size_um - scene.fov_um) / 2,
            "analysis_side_um": experiment.tracking.analysis_side_um(scene),
            "coordinates": "sample_center_xyz_um; X columns, Y rows; XY [lo,hi), Z inclusive",
        },
        "algorithms": {
            "version": 1, "exposure": "Poisson events, joint XYZ bridge, trapezoids without residual",
            "eligibility": "either complete endpoint", "psf": "finite radial inverse CDF; reject outside Z",
            "camera": "binomial signal QE; Poisson background/dark/CIC; Gamma EM; Gaussian read noise",
            "pixels": "PCG64 pixel=0 plus row-major word offset", "quantization": "nearest even, uint16 clip",
        },
        "units": {"length": "um", "time": "s", "brightness": "photons/particle/s",
                  "background": "photons/pixel/s", "image": "ADU", "diffusion": "um^2/s"},
    }
    frames = (capture(record, sampler, optics, experiment.camera) for record in archive)
    return write_movie(out, scene, recipe, _frames(frames, "movie", scene.frame_count, progress))
