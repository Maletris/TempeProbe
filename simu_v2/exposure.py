"""Exposure-time positions in sample coordinates, before any optical filtering."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .motion import MotionFrame, XYZ
from .sample import Brightness, finite, positive
from .streams import STREAM_VERSION, RandomStreams, Stream

if TYPE_CHECKING:
    from .archive import MotionArchive

Times = NDArray[np.float64]


@dataclass(frozen=True)
class EndpointRegion:
    side_um: float
    z_min_um: float
    z_max_um: float

    def check_coverage(self, span_um: tuple[float, float, float]) -> None:
        x, y, z = span_um
        # Motion is half-open in Z; both PSF end planes must be represented.
        if min(x, y) < self.side_um or -z / 2 > self.z_min_um or z / 2 <= self.z_max_um:
            raise ValueError(f"Insufficient motion window coverage: {span_um} um for {self}")

    def eligible(self, frame: MotionFrame) -> NDArray[np.bool_]:
        half = self.side_um / 2

        def inside(xyz: XYZ) -> NDArray[np.bool_]:
            xy = xyz[:, :2]
            mask: NDArray[np.bool_] = np.all((xy >= -half) & (xy < half), axis=1)
            mask &= (xyz[:, 2] >= self.z_min_um) & (xyz[:, 2] <= self.z_max_um)
            return mask

        selected: NDArray[np.bool_] = inside(frame.start_xyz) | inside(frame.end_xyz)
        return selected


def _intervals(times_s: Times) -> Times:
    if times_s.ndim != 1 or len(times_s) < 2 or not np.isfinite(times_s).all():
        raise ValueError("Expected finite times including both endpoints")
    dt = np.diff(times_s)
    if times_s[-1] <= times_s[0] or np.any(dt < 0):
        raise ValueError("Expected ordered times over a positive exposure")
    return dt


def bridge_positions(start: XYZ, end: XYZ, times_s: Times, diffusion_um2_s: float,
                     rng: np.random.Generator) -> XYZ:
    """Joint conditional XYZ at all supplied times, including the two fixed endpoints."""
    dt = _intervals(times_s)
    if finite("diffusion_um2_s", diffusion_um2_s) < 0:
        raise ValueError("Negative diffusion coefficient")
    xyz = np.empty((len(times_s), 3), dtype=np.float64)
    xyz[0], xyz[-1] = start, end
    if len(times_s) > 2:
        # Condition one Wiener path on its final displacement, not one draw per position.
        walk = rng.standard_normal((len(dt), 3))
        walk *= np.sqrt(2 * diffusion_um2_s * dt)[:, None]
        np.cumsum(walk, axis=0, out=walk)
        fraction = (times_s[1:-1] - times_s[0]) / (times_s[-1] - times_s[0])
        xyz[1:-1] = start + walk[:-1] + fraction[:, None] * (end - start - walk[-1])
    return xyz


def time_average(times_s: Times, xyz_um: XYZ) -> XYZ:
    """Trapezoidal time average; both exposure endpoints are included."""
    if times_s.ndim != 1 or len(times_s) < 2 or xyz_um.shape != (len(times_s), 3):
        raise ValueError("Expected at least two timed XYZ positions")
    dt = _intervals(times_s)
    duration = times_s[-1] - times_s[0]
    if len(times_s) == 2:
        mean: XYZ = (xyz_um[0] + xyz_um[1]) * .5
    else:
        mean = dt @ (xyz_um[:-1] + xyz_um[1:]) / (2 * duration)
    return mean


@dataclass(frozen=True)
class ParticleExposure:
    """One particle's temporary emission events; times relative to exposure start."""
    frame_index: int
    particle_id: int
    rate_per_s: float
    times_s: Times
    xyz_um: XYZ
    mean_xyz_um: XYZ


@dataclass(frozen=True)
class ExposureFrame:
    index: int
    ids: NDArray[np.int64]
    mean_xyz_um: XYZ
    counts: NDArray[np.int64]

    @property
    def zero_nodes(self) -> int:
        return int(np.count_nonzero(self.counts == 0))


@dataclass(frozen=True)
class ExposureSampler:
    streams: RandomStreams
    brightness: Brightness
    exposure_s: float
    diffusion_um2_s: float

    def __post_init__(self) -> None:
        positive("exposure_s", self.exposure_s)
        positive("diffusion_um2_s", self.diffusion_um2_s)

    @classmethod
    def from_archive(cls, archive: "MotionArchive", brightness: Brightness) -> "ExposureSampler":
        meta = archive.metadata
        if meta["stream_version"] != STREAM_VERSION or meta["rng"] != RandomStreams.policy()["algorithm"]:
            raise ValueError("Incompatible motion random stream policy")
        return cls(RandomStreams(meta["seed"]), brightness, meta["exposure_s"], meta["diffusion_um2_s"])

    def rate(self, particle_id: int) -> float:
        """Recreate the same truncated draw for this ID without caching prior frames."""
        rng = self.streams.generator(Stream.BRIGHTNESS, particle_id=particle_id)
        while True:
            value = rng.normal(self.brightness.mean, self.brightness.std)
            if value >= 0:
                return finite("particle brightness", value)

    def events(self, frame: MotionFrame) -> Iterator[ParticleExposure]:
        # Absolute frame timestamps lose precision when subtracted late in a movie.
        if not math.isclose(frame.end_s - frame.start_s, self.exposure_s,
                            abs_tol=2 * math.ulp(frame.end_s)):
            raise ValueError(f"Exposure duration mismatch at frame {frame.index}")
        for key, start, end in zip(frame.ids, frame.start_xyz, frame.end_xyz, strict=True):
            pid = int(key)
            rate = self.rate(pid)
            count = self.streams.generator(Stream.PHOTON_COUNT, frame=frame.index, particle_id=pid)
            n = int(count.poisson(rate * self.exposure_s))
            times = np.empty(n + 2)
            times[0], times[-1] = 0, self.exposure_s
            if n:
                clock = self.streams.generator(Stream.EMISSION_TIME, frame=frame.index, particle_id=pid)
                times[1:-1] = clock.random(n) * self.exposure_s
                times[1:-1].sort()
            rng = self.streams.generator(Stream.BRIDGE, frame=frame.index, particle_id=pid)
            xyz = bridge_positions(start, end, times, self.diffusion_um2_s, rng)
            yield ParticleExposure(frame.index, pid, rate, times[1:-1], xyz[1:-1], time_average(times, xyz))

    def means(self, frame: MotionFrame, consume: Callable[[ParticleExposure], None] | None = None) -> ExposureFrame:
        """Compute every row, optionally passing its same events downstream before release."""
        means = np.empty((len(frame.ids), 3))
        counts = np.empty(len(frame.ids), dtype=np.int64)
        for row, item in enumerate(self.events(frame)):
            means[row] = item.mean_xyz_um
            counts[row] = len(item.times_s)
            if consume is not None:
                consume(item)
        return ExposureFrame(frame.index, frame.ids, means, counts)
