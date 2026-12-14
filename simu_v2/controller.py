from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

from .model import Scene
from .streams import RandomStreams


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate configuration field: {key}")
        fields[key] = value
    return fields


@dataclass(frozen=True)
class Experiment:
    scene: Scene

    @classmethod
    def load(cls, config: Path | None = None, **overrides: Any) -> "Experiment":
        source = {} if config is None else json.loads(
            config.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields
        )
        if not isinstance(source, dict):
            raise ValueError("Expected a JSON object with a scene section")
        if unknown := source.keys() - {"scene", "random_streams"}:
            raise ValueError(f"Unknown configuration sections: {', '.join(sorted(unknown))}")
        if "random_streams" in source and source["random_streams"] != RandomStreams.policy():
            raise ValueError("Incompatible random_streams policy; check the algorithm, version and indices")
        scene = source.get("scene", {})
        if not isinstance(scene, dict):
            raise ValueError("scene must be a JSON object")
        return cls(Scene(**{**scene, **{k: v for k, v in overrides.items() if v is not None}}))

    def settings(self) -> dict[str, Any]:
        return {"scene": asdict(self.scene), "random_streams": RandomStreams.policy()}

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
