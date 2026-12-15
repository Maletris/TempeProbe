"""One frame's coupled optical and sensor results, without archive I/O."""

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from .camera import PhotonCounter, Readout, readout
from .exposure import ExposureFrame, ExposureSampler
from .model import EMCCD
from .motion import MotionFrame
from .optics import Optics


@dataclass(frozen=True)
class CameraFrame:
    means: ExposureFrame
    photons: NDArray[np.int64]
    sensor: Readout
    budget: dict[str, int | float]


def capture(motion: MotionFrame, sampler: ExposureSampler, optics: Optics, camera: EMCCD) -> CameraFrame:
    counter = PhotonCounter(optics.camera)
    means, optical = optics.expose(motion, sampler, consume=lambda pid, xy: counter.add(xy))
    in_frame = int(counter.counts.sum())
    if in_frame + counter.outside != optical.retained:
        raise ArithmeticError(f"Sensor budget mismatch at frame {motion.index}")
    sensor = readout(counter.counts, camera, sampler.exposure_s, sampler.streams, frame=motion.index)
    budget = {
        **asdict(optical), "outside_xy": counter.outside, "in_frame": in_frame,
        "zero_node_records": means.zero_nodes, "signal_e": int(sensor.signal_e.sum()),
        "input_e": int(sensor.input_e.sum()), "image_sum_adu": int(sensor.image.sum()),
        "mean_adu_before_rounding": float(sensor.adu.mean()), "std_adu_before_rounding": float(sensor.adu.std()),
    }
    return CameraFrame(means, counter.counts, sensor, budget)
