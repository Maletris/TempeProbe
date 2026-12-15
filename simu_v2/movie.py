"""Publish a calibrated ImageJ time stack and matching full-window exposure means."""

from collections.abc import Iterable, Iterator
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray
import scipy  # type: ignore[import-untyped]
import tifffile

from .archive import MotionArchive
from .imaging import CameraFrame
from .model import Scene
from .settings import parse_settings


FORMAT = "simu-v2-movie-1"
MEANS_FORMAT = "simu-v2-exposure-1"
FILES = ("movie.tif", "exposure.h5")


def _peak_rss() -> int:
    if sys.platform == "win32":
        import ctypes as ct

        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak_working_set", ct.c_size_t), ("remaining", ct.c_size_t * 7)]

        counters = Counters()
        counters.size = ct.sizeof(counters)
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(counters), counters.size):
            raise ct.WinError()
        return int(counters.peak_working_set)
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == "darwin" else 1024)


def _hash(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _identity(recipe: dict[str, Any]) -> str:
    encoded = json.dumps(recipe, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def _movie_id(recipe: dict[str, Any]) -> str:
    # Analysis settings are audited in the manifest, never embedded into raw sensor data.
    inputs = dict(recipe)
    inputs["config"] = {k: v for k, v in recipe.get("config", {}).items() if k != "tracking"}
    inputs["geometry"] = {k: v for k, v in recipe.get("geometry", {}).items() if k != "analysis_side_um"}
    return _identity(inputs)


def _stack(folder: Path, scene: Scene, frames: Iterable[CameraFrame],
           manifest: dict[str, Any]) -> list[dict[str, int | float]]:
    budgets = []
    shape = (scene.frame_count, scene.pixels, scene.pixels)
    if math.prod(shape) * 2 >= 3_900_000_000:
        raise ValueError("Movie too large for classic ImageJ TIFF")
    with h5py.File(folder / "exposure.h5", "x") as means:
        means.attrs.update(format=MEANS_FORMAT, motion_id=manifest["motion_id"], movie_id=manifest["movie_id"],
                           coordinate_system="sample_center_xyz_um")
        ids = means.create_dataset("particle_id", (0,), maxshape=(None,), dtype="<i8", fletcher32=True)
        xyz = means.create_dataset("mean_xyz_um", (0, 3), maxshape=(None, 3), dtype="<f4", fletcher32=True)
        offsets = np.zeros(scene.frame_count + 1, dtype="<i8")

        def images() -> Iterator[NDArray[np.uint16]]:
            for i, item in enumerate(frames):
                row = item.means
                if i >= scene.frame_count or row.index != i or item.budget["frame"] != i:
                    raise ValueError(f"Unexpected camera frame {i}")
                start = int(offsets[i])
                stop = start + len(row.ids)
                ids.resize(stop, axis=0)
                xyz.resize(stop, axis=0)
                ids[start:stop] = row.ids
                xyz[start:stop] = row.mean_xyz_um.astype("<f4")
                offsets[i + 1] = stop
                budgets.append(item.budget)
                yield item.sensor.image

        with tifffile.TiffWriter(folder / "movie.tif", imagej=True) as tif:
            tif.write(images(), shape=shape, dtype=np.uint16, photometric="minisblack",
                      resolution=(1 / scene.pixel_size_um, 1 / scene.pixel_size_um),
                      metadata={"axes": "TYX", "unit": "um", "finterval": scene.frame_interval_s,
                                "tunit": "s", "exposure_s": scene.exposure_s, "movie_id": manifest["movie_id"]})
        if len(budgets) != scene.frame_count:
            raise ValueError("Incomplete camera frame sequence")
        means["offsets"] = offsets
    return budgets


def write_movie(out: Path, scene: Scene, recipe: dict[str, Any], frames: Iterable[CameraFrame]) -> dict[str, Any]:
    """Only a complete, closed set of files is renamed to the requested directory."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output already exists: {out}")
    started = perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".replay-") as temp:
        folder = Path(temp) / "pending"
        folder.mkdir()
        manifest = {
            **recipe, "format": FORMAT, "movie_id": _movie_id(recipe),
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "h5py": h5py.__version__, "tifffile": tifffile.__version__},
        }
        manifest["budgets"] = _stack(folder, scene, frames, manifest)
        manifest["files"] = {name: _hash(folder / name) for name in FILES}
        manifest["metrics"] = {"frames": scene.frame_count, "elapsed_s": perf_counter() - started,
                               "peak_rss_bytes": _peak_rss()}
        manifest["state"] = "complete"
        manifest["manifest_sha256"] = _identity(manifest)
        (folder / "config.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Output already exists: {out}")
        folder.rename(out)
    return {"directory": str(out), "motion_id": recipe["motion_id"], "movie_id": manifest["movie_id"],
            **manifest["metrics"]}


def check_recipe(manifest: dict[str, Any]) -> None:
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT or manifest.get("state") != "complete":
        raise ValueError("Incomplete or unsupported movie")
    if _identity({k: v for k, v in manifest.items() if k != "manifest_sha256"}) != manifest.get("manifest_sha256"):
        raise ValueError("Movie manifest checksum mismatch")
    excluded = {"format", "movie_id", "environment", "budgets", "files", "metrics", "state", "manifest_sha256"}
    recipe = {k: v for k, v in manifest.items() if k not in excluded}
    if _movie_id(recipe) != manifest["movie_id"]:
        raise ValueError("Movie configuration identity mismatch")


def verify_movie(folder: Path, motion: Path | None = None) -> dict[str, Any]:
    """Check the published pairing, calibration and row identity without resampling."""
    manifest = parse_settings((folder / "config.json").read_bytes())
    check_recipe(manifest)
    for name in FILES:
        if _hash(folder / name) != manifest["files"][name]:
            raise ValueError(f"Movie checksum mismatch: {name}")
    scene = Scene(**manifest["config"]["scene"])
    n = scene.frame_count
    if len(manifest["budgets"]) != n or manifest["metrics"]["frames"] != n:
        raise ValueError("Movie frame count mismatch")
    with tifffile.TiffFile(folder / "movie.tif") as tif:
        meta = tif.imagej_metadata or {}
        if (len(tif.pages) != n or meta.get("movie_id") != manifest["movie_id"]
                or meta.get("frames", 1) != n or meta.get("unit") != "um" or meta.get("tunit") != "s"
                or meta.get("finterval") != scene.frame_interval_s or meta.get("exposure_s") != scene.exposure_s
                or tif.pages[0].shape != (scene.pixels, scene.pixels) or tif.pages[0].dtype != np.uint16):
            raise ValueError("Movie TIFF calibration or identity mismatch")
        page = tif.pages[0]
        if not isinstance(page, tifffile.TiffPage):
            raise ValueError("Missing first TIFF page")
        for key in ("XResolution", "YResolution"):
            numerator, denominator = page.tags[key].value
            if not math.isclose(denominator / numerator, scene.pixel_size_um, rel_tol=1e-7):
                raise ValueError(f"Movie pixel scale mismatch: {key}")
    with MotionArchive(motion or Path(manifest["motion_path"])) as archive, h5py.File(folder / "exposure.h5") as h:
        if (archive.content_id != manifest["motion_id"] or len(archive) != n
                or h.attrs["format"] != MEANS_FORMAT or h.attrs["motion_id"] != archive.content_id
                or h.attrs["movie_id"] != manifest["movie_id"]):
            raise ValueError("Motion or exposure identity mismatch")
        offsets = h["offsets"][:]
        if (h.attrs["coordinate_system"] != "sample_center_xyz_um" or h["particle_id"].dtype != np.int64
                or h["mean_xyz_um"].dtype != np.float32 or offsets.dtype != np.int64
                or offsets.shape != (n + 1,) or offsets[0] != 0 or h["particle_id"].shape != (offsets[-1],)
                or h["mean_xyz_um"].shape != (offsets[-1], 3)):
            raise ValueError("Invalid exposure index")
        for i, record in enumerate(archive):
            a, b = offsets[i:i + 2]
            if (b - a != len(record.ids) or not np.array_equal(record.ids, h["particle_id"][a:b])
                    or not np.isfinite(h["mean_xyz_um"][a:b]).all()):
                raise ValueError(f"Exposure row mismatch at frame {i}")
    return {"movie_id": manifest["movie_id"], "motion_id": manifest["motion_id"], "frames": n}
