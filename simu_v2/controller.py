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
