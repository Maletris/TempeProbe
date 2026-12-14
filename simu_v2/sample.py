"""Bulk-liquid properties in SI; sample dimensions and diffusion in micrometres."""

from collections.abc import Callable
from dataclasses import dataclass
import math


def finite(name: str, value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def positive(name: str, value: float) -> float:
    if finite(name, value) <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _water(t: float) -> float:
    return 1e-6 * sum(a * math.pow(t / 300, b) for a, b in (
        (280.68, -1.9), (511.45, -7.7), (61.131, -19.6), (0.45903, -40.0),
    ))


def _cyclohexane(t: float) -> float:
    return 7.25730e-8 * math.exp(5978.95 / t - 1.50055e6 / t**2 + 1.65200e8 / t**3)


@dataclass(frozen=True)
class Viscosity:
    range_c: tuple[float, float]
    source: str
    calculate_pa_s: Callable[[float], float]


VISCOSITY = {
    "water": Viscosity((-20, 110), "IAPWS SR6-08 Eq. 7, 0.1 MPa", _water),
    "cyclohexane": Viscosity((7, 75), "10.1007/s10765-024-03453-w Eq. 1, low pressure", _cyclohexane),
}


@dataclass(frozen=True)
class Medium:
    name: str
    temperature_c: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or self.name not in VISCOSITY:
            raise ValueError("medium must be water or cyclohexane")
        lo, hi = self.model.range_c
        if not lo <= finite("temperature_c", self.temperature_c) <= hi:
            raise ValueError(f"{self.name} temperature_c must be in [{lo}, {hi}] C")

    @property
    def model(self) -> Viscosity:
        return VISCOSITY[self.name]

    @property
    def temperature_k(self) -> float:
        return self.temperature_c + 273.15

    @property
    def viscosity_pa_s(self) -> float:
        return self.model.calculate_pa_s(self.temperature_k)


@dataclass(frozen=True)
class Brightness:
    distribution: str = "gaussian"
    mean: float = 100_000
    std: float = 1_000

    def __post_init__(self) -> None:
        if self.distribution != "gaussian":
            raise ValueError("particle_intensity.distribution must be gaussian")
        if finite("particle_intensity.mean", self.mean) < 0:
            raise ValueError("particle_intensity.mean must be nonnegative")
        positive("particle_intensity.std", self.std)


@dataclass(frozen=True)
class Particle:
    diameter_nm: float
    brightness: Brightness

    def __post_init__(self) -> None:
        positive("diameter_nm", self.diameter_nm)


@dataclass(frozen=True)
class Sample:
    medium: Medium
    particle: Particle
    concentration_um3: float
    motion_span_um: tuple[float, float, float]

    def __post_init__(self) -> None:
        if finite("fixed_concentration_um3", self.concentration_um3) < 0:
            raise ValueError("fixed_concentration_um3 must be nonnegative")
        span = self.motion_span_um
        if not isinstance(span, (list, tuple)) or len(span) != 3:
            raise ValueError("motion_span_um requires three XYZ dimensions")
        for side in span:
            positive("motion_span_um", side)
        object.__setattr__(self, "motion_span_um", tuple(span))
        positive("motion volume", math.prod(span))
        finite("expected_particles", self.expected_particles)
        positive("theoretical_D_um2_s", self.diffusion_um2_s)

    @property
    def diffusion_um2_s(self) -> float:
        # nm to m in the denominator, then m^2/s to um^2/s.
        drag_per_m = 3 * math.pi * self.medium.viscosity_pa_s
        return 1.380649e-23 * self.medium.temperature_k * 1e21 / drag_per_m / self.particle.diameter_nm

    @property
    def expected_particles(self) -> float:
        return self.concentration_um3 * math.prod(self.motion_span_um)
