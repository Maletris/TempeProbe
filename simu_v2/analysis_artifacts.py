"""Immutable, content-addressed inputs and products for staged analysis."""

from collections.abc import Iterator
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from .movie import _hash, _identity, _peak_rss, check_recipe
from .model import Scene
from .settings import parse_settings


@dataclass(frozen=True)
class Movie:
    folder: Path
    manifest: dict[str, Any]
    scene: Scene

    @classmethod
    def open(cls, folder: Path) -> "Movie":
        folder = folder.resolve()
        manifest = parse_settings((folder / "config.json").read_bytes())
        check_recipe(manifest)
        result = cls(folder, manifest, Scene(**manifest["config"]["scene"]))
        result.check_image()
        return result

    @property
    def image(self) -> Path:
        return self.folder / "movie.tif"

    @property
    def image_sha(self) -> str:
        return str(self.manifest["files"]["movie.tif"])

    def check_image(self) -> None:
        if _hash(self.image) != self.image_sha:
            raise ValueError("Movie TIFF checksum mismatch")

    def source(self) -> dict[str, Any]:
        return dict(movie_id=self.manifest["movie_id"], image_sha256=self.image_sha,
                    frames=self.scene.frame_count, pixels=self.scene.pixels,
                    pixel_um=self.scene.pixel_size_um, frame_interval_s=self.scene.frame_interval_s,
                    coordinate_system="first_pixel_center_xy_um")


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, header: Any, rows: Any) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def unused(out: Path) -> None:
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")


@contextmanager
def product(out: Path, kind: str, attributes: dict[str, Any]) -> Iterator[Path]:
    """Publish only after all writers and validations succeed."""
    unused(out)
    if any((parent / "stage.json").is_file() for parent in out.resolve().parents):
        raise ValueError("Cannot write inside an existing analysis stage")
    out.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with TemporaryDirectory(dir=out.parent, prefix=".analysis-") as directory:
        pending = Path(directory) / "pending"
        pending.mkdir()
        yield pending
        source = {"kind": kind, "version": 1, **attributes}
        source["files"] = {f.name: _hash(f) for f in sorted(pending.iterdir()) if f.is_file()
                           and f.suffix != ".log"}
        source["id"] = _identity(source)
        source["elapsed_s"] = perf_counter() - started
        source["peak_rss_bytes"] = _peak_rss()
        write_json(pending / "stage.json", source)
        unused(out)
        pending.rename(out)


def stage(folder: Path, kind: str, movie: Movie | None = None) -> dict[str, Any]:
    data = parse_settings((folder / "stage.json").read_bytes())
    if data.get("kind") != kind or data.get("version") != 1:
        raise ValueError(f"Expected completed {kind} stage: {folder}")
    if data.get("id") != _identity({k: v for k, v in data.items() if k not in ("id", "elapsed_s", "peak_rss_bytes")}):
        raise ValueError(f"Invalid stage identity: {folder}")
    if movie is not None and data["source"] != movie.source():
        raise ValueError(f"Movie source mismatch: {folder}")
    for name, digest in data["files"].items():
        if Path(name).name != name or _hash(folder / name) != digest:
            raise ValueError(f"Stage file mismatch: {name}")
    return data


def ratio(numerator: int, denominator: int, empty: str) -> dict[str, Any]:
    return dict(numerator=numerator, denominator=denominator,
                value=numerator / denominator if denominator else None,
                reason=None if denominator else empty)


def finite_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
