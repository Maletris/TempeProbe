from dataclasses import dataclass
from decimal import Decimal
import math


@dataclass(frozen=True)
class Scene:
    frame_count: int = 1000
    exposure_s: float = 0.01
    frame_interval_s: float = 0.01
    seed: int = 20261207
    temperature_c: float = 25.0
    medium: str = "water"
    diameter_nm: float = 200.0

    def __post_init__(self) -> None:
        if type(self.frame_count) is not int or self.frame_count < 1:
            raise ValueError("frame_count must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.medium not in ("water", "cyclohexane"):
            raise ValueError("medium must be water or cyclohexane")
        for key in ("exposure_s", "frame_interval_s", "temperature_c", "diameter_nm"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        if not 0 < self.exposure_s <= self.frame_interval_s:
            raise ValueError("Require 0 < exposure_s <= frame_interval_s")
        if self.temperature_c <= -273.15 or self.diameter_nm <= 0:
            raise ValueError("Require temperature above absolute zero and positive diameter_nm")
        if not math.isfinite(self.duration_s) or not math.isfinite(self.dead_time_ms):
            raise ValueError("Total duration and exposure gap must be finite")

    @property
    def duration_s(self) -> float:
        return float((self.frame_count - 1) * Decimal(str(self.frame_interval_s)) + Decimal(str(self.exposure_s)))

    @property
    def dead_time_ms(self) -> float:
        return float((Decimal(str(self.frame_interval_s)) - Decimal(str(self.exposure_s))) * 1000)
