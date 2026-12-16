"""Read-only, indexed motion archives. Hash physics and data, not HDF5 layout."""

from collections.abc import Iterable, Iterator
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np

from .model import Scene
from .motion import MotionFrame, times
from .sample import Sample
from .streams import STREAM_VERSION


FORMAT = "simu-v2-motion-1"
COORDINATES = "sample_center_xyz_um"
ROW_TYPES = {"particle_id": "<i8", "start_xyz": "<f4", "end_xyz": "<f4"}


def _metadata(scene: Scene, sample: Sample) -> dict[str, Any]:
    return {
        "format": FORMAT, "coordinate_system": COORDINATES,
        "frame_count": scene.frame_count, "frame_interval_s": float(scene.frame_interval_s),
        "exposure_s": float(scene.exposure_s), "seed": scene.seed,
        "medium": sample.medium.name, "temperature_c": float(sample.medium.temperature_c),
        "viscosity_pa_s": sample.medium.viscosity_pa_s, "viscosity_source": sample.medium.model.source,
        "diameter_nm": float(sample.particle.diameter_nm), "diffusion_um2_s": sample.diffusion_um2_s,
        "concentration_um3": float(sample.concentration_um3),
        "motion_span_um": list(map(float, sample.motion_span_um)),
        "rng": "PCG64", "stream_version": STREAM_VERSION,
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "h5py": h5py.__version__, "hdf5": h5py.version.hdf5_version,
        },
        "sampling": "open; first arrival at distinct exposure starts and ends; either endpoint inside",
    }


def _digest(*parts: Any) -> bytes:
    digest = sha256()
    for part in parts:
        digest.update(part)
    return digest.digest()


def write_motion(path: Path, scene: Scene, sample: Sample, frames: Iterable[MotionFrame]) -> str:
    """Stream a complete trajectory to a new file, returning its content identifier."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Motion archive already exists: {path}")
    n = scene.frame_count
    meta = json.dumps(_metadata(scene, sample), allow_nan=False, sort_keys=True)
    offsets = np.zeros(n + 1, dtype="<i8")
    clock = np.array([times(i, scene.frame_interval_s, scene.exposure_s) for i in range(n)], dtype="<f8")
    _check_times(clock, scene.frame_interval_s, scene.exposure_s)
    half = np.asarray(sample.motion_span_um, dtype=float) / 2
    checksums = np.empty((n, 32), dtype="u1")
    with TemporaryDirectory(dir=path.parent, prefix=".motion-") as temp:
        staged = Path(temp) / path.name
        with h5py.File(staged, "x") as h5:
            rows = {}
            for key, dtype in ROW_TYPES.items():
                tail = () if key == "particle_id" else (3,)
                rows[key] = h5.create_dataset(key, (0, *tail), dtype=dtype, maxshape=(None, *tail),
                                              chunks=(8192, *tail), fletcher32=True)
            count = written = 0
            previous = None
            for i, frame in enumerate(frames):
                if i >= n or frame.index != i or (frame.start_s, frame.end_s) != tuple(clock[i]):
                    raise ValueError(f"Unexpected index or times at frame {i}")
                if frame.ids.dtype.kind not in "iu":
                    raise ValueError(f"Non-integer particle IDs at frame {i}")
                arrays = {
                    "particle_id": np.ascontiguousarray(frame.ids, dtype="<i8"),
                    "start_xyz": np.ascontiguousarray(frame.start_xyz, dtype="<f4"),
                    "end_xyz": np.ascontiguousarray(frame.end_xyz, dtype="<f4"),
                }
                _validate_rows(i, arrays["particle_id"], arrays["start_xyz"], arrays["end_xyz"])
                if previous is not None and scene.exposure_s == scene.frame_interval_s:
                    frame.check_continuity(previous, half)
                previous = frame
                stop = count + len(frame.ids)
                for name, data in arrays.items():
                    ds = rows[name]
                    ds.resize(stop, axis=0)
                    if stop > count:
                        ds[count:stop] = data
                offsets[i + 1] = count = stop
                checksums[i] = np.frombuffer(_digest(arrays["particle_id"], arrays["start_xyz"], arrays["end_xyz"]),
                                             dtype="u1")
                written += 1
            if written != n:
                raise ValueError(f"Incomplete motion archive: {written} of {n} frames")
            h5.attrs["metadata"] = meta
            h5["offsets"], h5["times_s"], h5["sha256"] = offsets, clock, checksums
            content_id = _digest(meta.encode(), offsets, clock, checksums).hex()
            h5.attrs["content_id"] = content_id
        # Same filesystem, atomic publication with no replacement of a racing writer.
        os.link(staged, path)
    return content_id


def _validate_rows(i: int, ids: Any, start: Any, end: Any) -> None:
    if ids.ndim != 1 or np.any(ids < 0) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError(f"Invalid or duplicate particle IDs at frame {i}")
    for xyz in (start, end):
        if xyz.shape != (len(ids), 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid XYZ at frame {i}")


def _check_times(clock: Any, period: float, exposure: float) -> None:
    if not 0 < exposure <= period or not np.isfinite(clock).all():
        raise ValueError("Invalid motion timing")
    for i, (start, end) in enumerate(clock):
        if i and period > exposure and start <= clock[i - 1, 1]:
            raise ValueError(f"Positive gap not representable in motion timeline at frame {i}")
        if end <= start or (start, end) != times(i, period, exposure):
            raise ValueError(f"Invalid motion timeline at frame {i}")


class MotionArchive:
    """Open the index read-only and verify each frame before returning it."""

    def __init__(self, path: Path):
        self._file = h5py.File(path, "r")
        try:
            self._load_index()
        except (KeyError, TypeError, AttributeError) as exc:
            self._file.close()
            raise ValueError(f"Incomplete motion archive: {path}") from exc
        except BaseException:
            self._file.close()
            raise

    def _load_index(self) -> None:
        h5 = self._file
        meta = h5.attrs["metadata"]
        self.metadata: dict[str, Any] = json.loads(meta)
        self.content_id = str(h5.attrs["content_id"])
        n = self.metadata["frame_count"]
        if type(n) is not int or n < 1 or self.metadata["coordinate_system"] != COORDINATES:
            raise ValueError("Invalid motion metadata")
        for name, shape, dtype in (
            ("offsets", (n + 1,), "<i8"), ("times_s", (n, 2), "<f8"), ("sha256", (n, 32), "u1")
        ):
            if h5[name].shape != shape or h5[name].dtype != np.dtype(dtype):
                raise ValueError(f"Invalid motion index: {name}")
        self._offsets = h5["offsets"][:]
        self._times = h5["times_s"][:]
        self._checksums = h5["sha256"][:]
        expected = _digest(meta.encode(), self._offsets, self._times, self._checksums).hex()
        if self.metadata["format"] != FORMAT or expected != self.content_id:
            raise ValueError("Invalid motion archive index or format")
        if self._offsets[0] != 0 or np.any(np.diff(self._offsets) < 0):
            raise ValueError("Invalid motion frame offsets")
        _check_times(self._times, self.metadata["frame_interval_s"], self.metadata["exposure_s"])
        count = int(self._offsets[-1])
        for name, dtype in ROW_TYPES.items():
            expected_shape = (count,) if name == "particle_id" else (count, 3)
            if h5[name].shape != expected_shape or h5[name].dtype != np.dtype(dtype):
                raise ValueError(f"Invalid motion data: {name}")

    def __enter__(self) -> "MotionArchive":
        return self

    def __exit__(self, *exc: object) -> None:
        self._file.close()

    def __len__(self) -> int:
        return int(self.metadata["frame_count"])

    def motion_settings(self) -> dict[str, Any]:
        """Scene fields fixed by the archived endpoints, excluding camera geometry."""
        fields = ("seed", "frame_count", "frame_interval_s", "exposure_s", "temperature_c",
                  "medium", "diameter_nm", "motion_span_um")
        return {**{key: self.metadata[key] for key in fields},
                "fixed_concentration_um3": self.metadata["concentration_um3"]}

    def check_compatible(self, scene: Scene, sample: Sample) -> None:
        """Compare motion inputs only, allowing a different camera or brightness."""
        expected = _metadata(scene, sample)
        for name in ("seed", "frame_count", "exposure_s", "frame_interval_s", "medium", "temperature_c",
                     "diameter_nm", "motion_span_um", "concentration_um3"):
            if self.metadata.get(name) != expected[name]:
                raise ValueError(f"Motion archive and config disagree: {name}")
        if not math.isclose(self.metadata["diffusion_um2_s"], sample.diffusion_um2_s, rel_tol=1e-12):
            raise ValueError("Motion archive and config disagree: diffusion_um2_s")

    def __getitem__(self, index: int) -> MotionFrame:
        if not 0 <= index < len(self):
            raise IndexError(f"Frame index must be in [0, {len(self)})")
        start, stop = self._offsets[index:index + 2]
        ids = self._file["particle_id"][start:stop]
        first = self._file["start_xyz"][start:stop]
        last = self._file["end_xyz"][start:stop]
        _validate_rows(index, ids, first, last)
        if _digest(ids, first, last) != self._checksums[index].tobytes():
            raise ValueError(f"Motion checksum mismatch at frame {index}")
        a, b = self._times[index]
        return MotionFrame(index, float(a), float(b), ids, first.astype(float), last.astype(float))

    def __iter__(self) -> Iterator[MotionFrame]:
        for i in range(len(self)):
            yield self[i]
