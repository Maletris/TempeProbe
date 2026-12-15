"""Three-dimensional free diffusion at distinct exposure endpoints."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from .model import Scene
from .sample import Sample
from .streams import RandomStreams, Stream

XYZ = NDArray[np.float64]


@dataclass(frozen=True)
class MotionFrame:
    index: int
    start_s: float
    end_s: float
    ids: NDArray[np.int64]
    start_xyz: XYZ
    end_xyz: XYZ

    def particle_row(self, particle_id: int) -> int:
        """Locate an ID in an archive frame (ascending stable IDs)."""
        index = int(self.ids.searchsorted(particle_id))
        if index == len(self.ids) or self.ids[index] != particle_id:
            raise ValueError(f"Particle {particle_id} absent in frame {self.index}")
        return index

    def check_continuity(self, previous: "MotionFrame", half: XYZ) -> None:
        """Check the shared instant before reducing coordinates to float32."""
        before = previous.ids[_inside(previous.end_xyz, half)]
        after = self.ids[_inside(self.start_xyz, half)]
        _, left, right = np.intersect1d(previous.ids, self.ids, return_indices=True)
        if not np.array_equal(before, after) or not np.array_equal(previous.end_xyz[left], self.start_xyz[right]):
            raise ValueError(f"Broken endpoint continuity at frame {self.index}")


def motion_statistics(frames: Iterable[MotionFrame], span_um: XYZ, concentration: float) -> dict[str, object]:
    """Use all starts inside the window, including exits, to avoid survival bias."""
    half = span_um / 2
    starts = ends = records = frame_count = 0
    total = np.zeros(3)
    squared = np.zeros(3)
    gap_samples = 0
    gap_total = np.zeros(3)
    gap_squared = np.zeros(3)
    prior = None
    for frame in frames:
        frame_count += 1
        records += len(frame.ids)
        inside = _inside(frame.start_xyz, half)
        starts += int(inside.sum())
        ends += int(_inside(frame.end_xyz, half).sum())
        displacement = frame.end_xyz[inside] - frame.start_xyz[inside]
        total += displacement.sum(axis=0)
        squared += (displacement ** 2).sum(axis=0)
        if prior is not None and frame.start_s > prior.end_s:
            _, left, right = np.intersect1d(prior.ids, frame.ids, assume_unique=True, return_indices=True)
            gap = frame.start_xyz[right] - prior.end_xyz[left]
            gap_samples += len(gap)
            gap_total += gap.sum(axis=0)
            gap_squared += (gap ** 2).sum(axis=0)
        prior = frame
    return {
        "records": records,
        "expected_particles": concentration * math.prod(span_um),
        "mean_start_count": starts / frame_count,
        "mean_end_count": ends / frame_count,
        "displacements": starts,
        "mean_displacement_um": (total / starts).tolist() if starts else None,
        "displacement_variance_um2": (squared / starts - (total / starts)**2).tolist() if starts else None,
        "gap_samples": gap_samples,
        "gap_variance_um2": (
            (gap_squared / gap_samples - (gap_total / gap_samples)**2).tolist() if gap_samples else None
        ),
    }


def _inside(xyz: XYZ, half: XYZ) -> NDArray[np.bool_]:
    mask: NDArray[np.bool_] = np.all((-half <= xyz) & (xyz < half), axis=1)
    return mask


def _first_arrivals(
    streams: RandomStreams, previous_sigmas_um: list[float], sigma_um: float,
    span: XYZ, concentration: float,
) -> tuple[XYZ, XYZ]:
    """Return (previous, current) for particles first inside at this endpoint."""
    half = span / 2
    endpoint = len(previous_sigmas_um) + 1
    batches = []
    for face in range(6):
        axis, side = divmod(face, 2)
        rng = streams.generator(Stream.FIRST_ARRIVAL, endpoint=endpoint, face=face)
        area = math.prod(np.delete(span, axis))
        # Integrating uniform starting density over a positive normal jump L
        # weights its density by L: Rayleigh jump, uniform crossing fraction.
        count = rng.poisson(concentration * area * sigma_um / math.sqrt(2 * math.pi))
        if not count:
            continue
        length = rng.rayleigh(sigma_um, count)
        depth = length * rng.random(count)
        keep = depth < span[axis]
        length, depth = length[keep], depth[keep]
        sign = 1 if side else -1
        end = rng.random((len(depth), 3)) * span - half
        end[:, axis] = sign * (half[axis] - depth)
        prior = end + sigma_um * rng.standard_normal(end.shape)
        prior[:, axis] = end[:, axis] + sign * length
        # A corner entry can be proposed from more than one face.
        outside_axes = np.count_nonzero((prior < -half) | (prior >= half), axis=1)
        keep = (rng.random(len(prior)) * outside_axes < 1) & (outside_axes > 0) & _inside(end, half)
        prior, end = prior[keep], end[keep]
        # Reverse the actual sequence of unequal steps. Any earlier visit
        # belongs to a particle already simulated, even if currently outside.
        walk = prior
        for sigma in reversed(previous_sigmas_um):
            if not len(walk):
                break
            walk = walk + sigma * rng.standard_normal(walk.shape)
            keep = ~_inside(walk, half)
            walk, prior, end = walk[keep], prior[keep], end[keep]
        batches.append((prior, end))
    if not batches:
        return np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate([p for p, _ in batches]), np.concatenate([q for _, q in batches])


def _advance(
    start: XYZ, streams: RandomStreams, previous_sigmas_um: list[float], sigma_um: float,
    span: XYZ, concentration: float,
) -> tuple[XYZ, XYZ]:
    end = np.empty_like(start)
    for i in range(len(start)):
        rng = streams.generator(Stream.MOTION, endpoint=len(previous_sigmas_um) + 1, particle_id=i)
        end[i] = start[i] + sigma_um * rng.standard_normal(3)
    prior, arrivals = _first_arrivals(streams, previous_sigmas_um, sigma_um, span, concentration)
    previous_sigmas_um.append(sigma_um)
    return np.concatenate((start, prior)), np.concatenate((end, arrivals))


def times(index: int, period: float, exposure: float) -> tuple[float, float]:
    start = index * period
    return start, (index + 1) * period if exposure == period else start + exposure


def motion_frames(scene: Scene, sample: Sample) -> Iterator[MotionFrame]:
    """Coordinates stay in sample space. Row numbers of the live state are persistent IDs."""
    streams = RandomStreams(scene.seed)
    span = np.asarray(sample.motion_span_um, dtype=np.float64)
    half = span / 2
    n = int(streams.generator(Stream.INITIAL_COUNT).poisson(sample.expected_particles))
    current = np.empty((n, 3))
    for i in range(n):
        current[i] = streams.generator(Stream.INITIAL_POSITION, particle_id=i).random(3)
    current = current * span - half
    previous_sigmas_um: list[float] = []
    exposure_sigma_um = math.sqrt(2 * sample.diffusion_um2_s * scene.exposure_s)
    gap_sigma_um = math.sqrt(2 * sample.diffusion_um2_s * (scene.frame_interval_s - scene.exposure_s))
    for frame in range(scene.frame_count):
        start_s, end_s = times(frame, scene.frame_interval_s, scene.exposure_s)
        if frame and gap_sigma_um:
            _, current = _advance(current, streams, previous_sigmas_um, gap_sigma_um, span, sample.concentration_um3)
        start, current = _advance(current, streams, previous_sigmas_um, exposure_sigma_um, span, sample.concentration_um3)
        ids = np.flatnonzero(_inside(start, half) | _inside(current, half)).astype(np.int64)
        yield MotionFrame(frame, start_s, end_s, ids, start[ids], current[ids])
