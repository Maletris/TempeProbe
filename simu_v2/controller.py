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
