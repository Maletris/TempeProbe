from dataclasses import dataclass
from decimal import Decimal
import math

from .sample import finite, positive


@dataclass(frozen=True)
class Scene:
    frame_count: int = 1000
    exposure_s: float = 0.01
    frame_interval_s: float = 0.01
    seed: int = 20261207
    temperature_c: float = 25.0
    medium: str = "water"
    diameter_nm: float = 200.0
    fixed_concentration_um3: float = 0.025
    motion_span_um: tuple[float, float, float] = (100, 100, 40)
    fov_um: float = 50.0
    pixels: int = 417
    pixel_um: float | None = None

    def __post_init__(self) -> None:
        if type(self.frame_count) is not int or self.frame_count < 1:
            raise ValueError("frame_count must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        finite("exposure_s", self.exposure_s)
        finite("frame_interval_s", self.frame_interval_s)
        if not 0 < self.exposure_s <= self.frame_interval_s:
            raise ValueError("Require 0 < exposure_s <= frame_interval_s")
        if not math.isfinite(self.duration_s) or not math.isfinite(self.dead_time_ms):
            raise ValueError("Total duration and exposure gap must be finite")
        if type(self.pixels) is not int or self.pixels <= 0:
            raise ValueError("pixels must be a positive integer")
        positive("fov_um", self.fov_um)
        positive("pixel size", self.pixel_size_um)
        if self.pixel_um is not None and not math.isclose(
            positive("pixel_um", self.pixel_um), self.pixel_size_um, rel_tol=1e-9
        ):
            raise ValueError("pixel_um must agree with fov_um / pixels")

    @property
    def pixel_size_um(self) -> float:
        return self.camera.pixel_um

    @property
    def camera(self) -> "CameraField":
        return CameraField(self.fov_um, self.pixels)

    @property
    def duration_s(self) -> float:
        return float((self.frame_count - 1) * Decimal(str(self.frame_interval_s)) + Decimal(str(self.exposure_s)))

    @property
    def dead_time_ms(self) -> float:
        return float((Decimal(str(self.frame_interval_s)) - Decimal(str(self.exposure_s))) * 1000)


@dataclass(frozen=True)
class CameraField:
    """Square sensor centred on the sample origin, before any analysis margin."""
    fov_um: float
    pixels: int

    @property
    def pixel_um(self) -> float:
        return self.fov_um / self.pixels


@dataclass(frozen=True)
class EMCCD:
    qe: float = .9
    background_qe: float = .9
    background_per_pixel_s: float = 500
    dark_e_per_pixel_s: float = .00025
    cic_e_per_pixel_frame: float = .005
    em_gain: float = 100
    read_noise_e: float = 50
    output_e_per_adu: float = 5
    bias_adu: float = 500

    def __post_init__(self) -> None:
        for key in ("qe", "background_qe"):
            if not 0 <= finite(key, getattr(self, key)) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        for key in ("background_per_pixel_s", "dark_e_per_pixel_s", "cic_e_per_pixel_frame", "read_noise_e"):
            if finite(key, getattr(self, key)) < 0:
                raise ValueError(f"{key} must be nonnegative")
        if finite("em_gain", self.em_gain) < 1:
            raise ValueError("em_gain must be at least one")
        positive("output_e_per_adu", self.output_e_per_adu)
        finite("bias_adu", self.bias_adu)


@dataclass(frozen=True)
class Tracking:
    edge_margin_um: float = 0.5
    radius_um: float = 0.24
    threshold: float = 500.0
    link_um: float | None = None
    gap_um: float | None = None

    def __post_init__(self) -> None:
        positive("radius_um", self.radius_um)
        positive("threshold", self.threshold)
        if self.link_um is not None:
            positive("link_um", self.link_um)
        if self.gap_um is not None:
            positive("gap_um", self.gap_um)

    def analysis_side_um(self, scene: Scene) -> float:
        if not 0 <= finite("edge_margin_um", self.edge_margin_um) < scene.fov_um / 2:
            raise ValueError("edge_margin_um must be nonnegative and leave a nonempty analysis region")
        return scene.fov_um - 2 * self.edge_margin_um

    def budget(self, scene: Scene, diffusion_um2_s: float) -> dict[str, object]:
        """Provisional displacement coverage under uniform exposure, not link accuracy."""
        percentile, xy_rmse_um = 0.99, 0.029
        steps = {"link_um": 1, "gap_um": 2}
        automatic = {}
        sources = {}
        effective: dict[str, object] = {}
        for name, step in steps.items():
            effective_time = step * scene.frame_interval_s - scene.exposure_s / 3
            scale = 4 * diffusion_um2_s * effective_time + 2 * xy_rmse_um**2
            automatic[name] = positive(name, math.sqrt(-math.log1p(-percentile) * scale))
            override = getattr(self, name)
            sources[name] = "auto_exposure_average" if override is None else "specified"
            effective[name] = automatic[name] if override is None else override
        return {
            **effective,
            "automatic_um": automatic,
            "source": sources,
            "frame_step": steps,
            "auto_percentile": percentile,
            "assumed_xy_rmse_um": xy_rmse_um,
            "theoretical_D_um2_s": diffusion_um2_s,
            "exposure_s": scene.exposure_s,
            "frame_interval_s": scene.frame_interval_s,
            "validated": False,
        }
