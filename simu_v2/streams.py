"""Versioned random streams addressed by physical identity, never by loop order."""

from dataclasses import dataclass
from enum import Enum, unique
from numbers import Integral
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import Generator
    from numpy.typing import NDArray


STREAM_VERSION = 1


@unique
class Stream(Enum):
    INITIAL_COUNT = (1, ())
    INITIAL_POSITION = (2, ("particle_id",))
    FIRST_ARRIVAL = (3, ("endpoint", "face"))
    MOTION = (4, ("endpoint", "particle_id"))
    BRIGHTNESS = (5, ("particle_id",))
    PHOTON_COUNT = (6, ("frame", "particle_id"))
    EMISSION_TIME = (7, ("frame", "particle_id"))
    BRIDGE = (8, ("frame", "particle_id"))
    PSF_RETENTION = (9, ("frame", "particle_id", "event"))
    PSF_RADIUS = (10, ("frame", "particle_id", "event"))
    PSF_ANGLE = (11, ("frame", "particle_id", "event"))
    QE = (12, ("frame", "pixel"))
    BACKGROUND = (13, ("frame", "pixel"))
    DARK_CURRENT = (14, ("frame", "pixel"))
    CIC = (15, ("frame", "pixel"))
    EM_GAIN = (16, ("frame", "pixel"))
    READ_NOISE = (17, ("frame", "pixel"))

    def __init__(self, code: int, keys: tuple[str, ...]) -> None:
        self.code = code
        self.keys = keys


@dataclass(frozen=True)
class RandomStreams:
    seed: int

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

    @staticmethod
    def policy() -> dict[str, object]:
        return {
            "algorithm": "PCG64",
            "version": STREAM_VERSION,
            "processes": {
                p.name.lower(): {"code": p.code, "keys": list(p.keys)} for p in Stream
            },
        }

    def generator(self, process: Stream, **indices: int) -> "Generator":
        """Restart this key's sequence. Keep the returned generator for successive draws."""
        from numpy.random import Generator, PCG64, SeedSequence

        if indices.keys() != set(process.keys):
            raise ValueError(f"{process.name} requires exactly these indices: {process.keys}")
        key = [STREAM_VERSION, process.code]
        for name in process.keys:
            value = indices[name]
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 2**64:
                raise ValueError(f"{name} must be an unsigned 64-bit integer")
            # Fixed-width words keep adjacent indices distinct even for large IDs.
            key.extend((int(value) & 0xFFFFFFFF, int(value) >> 32))
        return Generator(PCG64(SeedSequence(self.seed, spawn_key=tuple(key))))

    def psf_uniforms(self, process: Stream, frame: int, particle_id: int,
                     first_event: int, count: int) -> "NDArray[np.float64]":
        """One PCG64 word per original event, addressed before optical filtering."""
        rng = self.generator(process, frame=frame, particle_id=particle_id, event=0)
        return self._uniforms(rng, first_event, count)

    def pixel_uniforms(self, process: Stream, frame: int, first_pixel: int,
                       count: int) -> "NDArray[np.float64]":
        rng = self.generator(process, frame=frame, pixel=0)
        return self._uniforms(rng, first_pixel, count)

    @staticmethod
    def _uniforms(rng: "Generator", first: int, count: int) -> "NDArray[np.float64]":
        from numpy.random import PCG64

        if type(first) is not int or not 0 <= first < 2**64 or count < 0 or first + count > 2**64:
            raise ValueError("Invalid random stream offset or count")
        if first:
            assert isinstance(rng.bit_generator, PCG64)
            rng.bit_generator.advance(first)
        return rng.random(count)
