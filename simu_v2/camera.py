"""Sensor binning and electron-domain EMCCD readout."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaincinv, ndtri, pdtr  # type: ignore[import-untyped]
from scipy.stats import binom, poisson  # type: ignore[import-untyped]

from .model import CameraField, EMCCD
from .sample import positive
from .streams import RandomStreams, Stream


class PhotonCounter:
    def __init__(self, camera: CameraField):
        self.counts = np.zeros((camera.pixels, camera.pixels), dtype=np.int64)
        self.outside = 0
        self._half = camera.fov_um / 2
        self._edges = (np.arange(1, camera.pixels) - camera.pixels / 2) * camera.pixel_um

    def add(self, xy_um: NDArray[np.float64]) -> None:
        if xy_um.ndim != 2 or xy_um.shape[1] != 2 or not np.isfinite(xy_um).all():
            raise ValueError("Expected finite N x 2 sensor coordinates in um")
        inside = np.all((-self._half <= xy_um) & (xy_um < self._half), axis=1)
        self.outside += len(inside) - int(inside.sum())
        x, y = np.searchsorted(self._edges, xy_um[inside], side="right").T
        np.add.at(self.counts, (y, x), 1)


@dataclass(frozen=True)
class Readout:
    signal_e: NDArray[np.int64]
    input_e: NDArray[np.int64]
    adu: NDArray[np.float64]
    image: NDArray[np.uint16]


def _poisson_counts(u: NDArray[np.float64], mean: float) -> NDArray[np.int64]:
    # The mean is shared by all pixels. Keep a bounded lookup and invert any remaining tail.
    if not np.isfinite(mean) or mean > 2**52:
        raise ValueError("Invalid Poisson electron mean")
    if mean > 4096:
        return np.asarray(poisson.ppf(u, mean), dtype=np.int64)
    cdf = pdtr(np.arange(int(mean + 12 * np.sqrt(mean)) + 32), mean)
    counts = np.asarray(np.searchsorted(cdf, u), dtype=np.int64)
    tail = counts == len(cdf)
    if tail.any():
        counts[tail] = poisson.ppf(u[tail], mean)
    return counts


def readout(photons: NDArray[np.int64], camera: EMCCD, exposure_s: float, streams: RandomStreams,
            *, frame: int, first_pixel: int = 0) -> Readout:
    """Read a full sensor or contiguous row-major block, with one quantile per process/pixel."""
    positive("exposure_s", exposure_s)
    if photons.ndim != 2 or photons.dtype.kind not in "iu" or np.any(photons < 0):
        raise ValueError("Expected nonnegative integer photon counts")

    def uniform(process: Stream) -> NDArray[np.float64]:
        u = streams.pixel_uniforms(process, frame, first_pixel, photons.size)
        # Inverse distributions require an open lower endpoint.
        u[u == 0] = 2.**-54
        return u.reshape(photons.shape)

    # Emission already supplied shot noise. QE thins those photons exactly once.
    signal = np.zeros_like(photons, dtype=np.int64)
    if camera.qe == 1:
        signal[:] = photons
    elif camera.qe:
        lit = photons > 0
        signal[lit] = binom.ppf(uniform(Stream.QE)[lit], photons[lit], camera.qe)
    electrons = signal.copy()
    for process, mean in (
        (Stream.BACKGROUND, camera.background_per_pixel_s * exposure_s * camera.background_qe),
        (Stream.DARK_CURRENT, camera.dark_e_per_pixel_s * exposure_s),
        (Stream.CIC, camera.cic_e_per_pixel_frame),
    ):
        if mean:
            electrons += _poisson_counts(uniform(process), mean)
    output = electrons.astype(np.float64)
    if camera.em_gain > 1:
        mask = electrons > 0
        output[mask] = camera.em_gain * gammaincinv(electrons[mask], uniform(Stream.EM_GAIN)[mask])
    if camera.read_noise_e:
        output += camera.read_noise_e * ndtri(uniform(Stream.READ_NOISE))
    adu = output / camera.output_e_per_adu + camera.bias_adu
    if not np.isfinite(adu).all():
        raise ArithmeticError("Nonfinite EMCCD output")
    image = np.clip(np.rint(adu), 0, 65535).astype(np.uint16)
    return Readout(signal, electrons, adu, image)
