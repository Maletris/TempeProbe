from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

from .model import Scene, Tracking
from .sample import Brightness, Medium, Particle, Sample
from .streams import RandomStreams


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate configuration field: {key}")
        fields[key] = value
    return fields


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
    def load(cls, config: Path | None = None, *, brightness_mean: float | None = None,
             brightness_std: float | None = None, edge_margin_um: float | None = None,
             link_um: float | None = None, gap_um: float | None = None,
             **overrides: Any) -> "Experiment":
        source = {} if config is None else json.loads(
            config.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields
        )
        if not isinstance(source, dict):
            raise ValueError("Expected a JSON object with a scene section")
        if unknown := source.keys() - {"scene", "random_streams", "particle_intensity", "tracking"}:
            raise ValueError(f"Unknown configuration sections: {', '.join(sorted(unknown))}")
        if "random_streams" in source and source["random_streams"] != RandomStreams.policy():
            raise ValueError("Incompatible random_streams policy; check the algorithm, version and indices")
        scene = _section(source, "scene", **overrides)
        if isinstance(scene.get("motion_span_um"), list):
            scene["motion_span_um"] = tuple(scene["motion_span_um"])
        brightness = _section(source, "particle_intensity", mean=brightness_mean, std=brightness_std)
        tracking = _section(source, "tracking", edge_margin_um=edge_margin_um, link_um=link_um, gap_um=gap_um)
        return cls(Scene(**scene), Brightness(**brightness), Tracking(**tracking))

    def settings(self) -> dict[str, Any]:
        return {
            "scene": asdict(self.scene),
            "particle_intensity": asdict(self.brightness),
            "tracking": asdict(self.tracking),
            "random_streams": RandomStreams.policy(),
        }

    def suggest_out(self) -> Path:
        s = self.scene
        exposure = (Decimal(str(s.exposure_s)) * 1000).normalize()
        temp = Decimal(str(s.temperature_c)).normalize()
        diameter = Decimal(str(s.diameter_nm)).normalize()
        stem = f"{date.today().isoformat()}_{temp:f}C_{s.medium}_{exposure:f}ms_{diameter:f}nm"
        base = Path("runs") / stem
        candidate = base
        index = 2
        while candidate.exists() or candidate.is_symlink():
            candidate = base.with_name(f"{stem}_{index:02d}")
            index += 1
        return candidate

    def prepare_batch(self, out: Path) -> Path:
        """An explicitly confirmed destination is never silently renamed."""
        snapshot = json.dumps(self.settings(), indent=2, allow_nan=False) + "\n"
        try:
            out.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"Output already exists: {out}") from exc
        config = out / "config.json"
        pending = out / "config.json.tmp"
        with pending.open("x", encoding="utf-8") as stream:
            stream.write(snapshot)
        pending.rename(config)
        return config

    def generate_motion(self, out: Path) -> dict[str, object]:
        from .archive import write_motion
        from .motion import motion_frames

        self.prepare_batch(out)
        path = out / "motion.h5"
        frames = motion_frames(self.scene, self.sample)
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
                index = int(np.searchsorted(record.ids, particle_id))
                if index == len(record.ids) or record.ids[index] != particle_id:
                    raise ValueError(f"Particle {particle_id} absent in frame {frame}")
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


def inspect_exposure(
    path: Path, frame: int | None = None, particle_id: int | None = None, *,
    config: Path | None = None, brightness_mean: float | None = None, brightness_std: float | None = None,
) -> dict[str, Any]:
    """Check exposure means only; the archive owns the motion, timing and seed."""
    import numpy as np

    from .archive import MotionArchive
    from .exposure import ExposureSampler

    if particle_id is not None and (frame is None or particle_id < 0):
        raise ValueError("A nonnegative --particle-id requires --frame")
    if config is None and path.with_name("config.json").is_file():
        config = path.with_name("config.json")
    experiment = Experiment.load(config, brightness_mean=brightness_mean, brightness_std=brightness_std)
    with MotionArchive(path) as archive:
        meta = archive.metadata
        if config is not None:
            scene = experiment.scene
            for name in ("seed", "frame_count", "exposure_s", "frame_interval_s", "medium",
                         "temperature_c", "diameter_nm", "motion_span_um"):
                saved = tuple(meta[name]) if name == "motion_span_um" else meta[name]
                if saved != getattr(scene, name):
                    raise ValueError(f"Motion archive and config disagree: {name}")
            if meta["concentration_um3"] != experiment.sample.concentration_um3:
                raise ValueError("Motion archive and config disagree: concentration_um3")
        sampler = ExposureSampler.from_archive(archive, experiment.brightness)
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
            summary = sampler.means(motion)
            records += len(summary.ids)
            nodes += int(summary.counts.sum())
            zero += summary.zero_nodes
            midpoint = (motion.start_xyz + motion.end_xyz) * .5
            squared += np.sum((summary.mean_xyz_um - midpoint) ** 2, axis=0)
            if frame is not None:
                result.update(frame=frame, start_s=motion.start_s, end_s=motion.end_s)
            if particle_id is not None:
                row = int(summary.ids.searchsorted(particle_id))
                if row == len(summary.ids) or summary.ids[row] != particle_id:
                    raise ValueError(f"Particle {particle_id} absent in frame {frame}")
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
