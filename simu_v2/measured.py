"""Convert a calibrated grayscale ZYX TIFF to the common radial PSF table."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import tifffile

from .psf import RadialPSF
from .sample import finite, positive
from .settings import parse_settings


@dataclass(frozen=True)
class Calibration:
    stack: str
    dxy_um: float
    dz_um: float
    center_xy: list[float]
    focus_index: int
    index_base: int
    z_order: str
    background_adu: float = 0
    retention: list[float] | None = None

    def __post_init__(self) -> None:
        positive("dxy_um", self.dxy_um)
        positive("dz_um", self.dz_um)
        finite("background_adu", self.background_adu)
        if not isinstance(self.stack, str) or not self.stack:
            raise ValueError("Expected a TIFF stack path")
        if type(self.index_base) is not int or self.index_base not in (0, 1):
            raise ValueError("index_base must be 0 or 1")
        if type(self.focus_index) is not int or self.z_order not in ("ascending", "descending"):
            raise ValueError("Expected integer focus_index and ascending or descending z_order")
        if not isinstance(self.center_xy, list) or len(self.center_xy) != 2:
            raise ValueError("Expected center_xy in pixel coordinates")
        for coordinate in self.center_xy:
            finite("center_xy", coordinate)


def _check_scale(tif: tifffile.TiffFile, c: Calibration) -> None:
    """Only compare embedded lengths with known units, not unitless TIFF defaults."""
    def check(axis: str, value: float, unit: str) -> None:
        scales = {"um": 1., "micron": 1., "micrometer": 1., "nm": .001, "mm": 1000.,
                  "cm": 10000., "m": 1e6, "inch": 25400.}
        key = unit.lower().replace("\xb5", "u").replace("\u03bc", "u")
        expected = c.dz_um if axis == "Z" else c.dxy_um
        if key not in scales or not math.isclose(value * scales[key], expected, rel_tol=1e-6):
            raise ValueError(f"PSF scale conflict on {axis}: TIFF {value} {unit}, calibration {expected} um")

    if tif.ome_metadata:
        pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        if pixels is not None:
            for axis in "XYZ":
                name = "PhysicalSize" + axis
                if name in pixels.attrib:
                    check(axis, float(pixels.attrib[name]), pixels.get(name + "Unit", "um"))
    metadata = tif.imagej_metadata or {}
    unit = metadata.get("unit")
    if unit and unit not in ("pixel", "pixels") and "spacing" in metadata:
        check("Z", float(metadata["spacing"]), unit)
    page = tif.pages[0]
    if not isinstance(page, tifffile.TiffPage):
        raise ValueError("Missing PSF TIFF page")
    unit_tag = page.tags.get("ResolutionUnit")
    if unit_tag is not None and int(unit_tag.value) in (2, 3):
        unit = "inch" if int(unit_tag.value) == 2 else "cm"
    if unit and unit not in ("pixel", "pixels"):
        for axis in "XY":
            tag = page.tags.get(axis + "Resolution")
            if tag is not None:
                numerator, denominator = tag.value
                if numerator <= 0 or denominator <= 0:
                    raise ValueError("Invalid embedded TIFF scale")
                check(axis, denominator / numerator, unit)


def load_measured(config: Path) -> tuple[RadialPSF, dict[str, Any]]:
    calibration = config.read_bytes()
    settings = parse_settings(calibration)
    try:
        c = Calibration(**settings)
    except TypeError as exc:
        raise ValueError(f"Invalid PSF calibration: {exc}") from exc
    path = (config.parent / c.stack).resolve()
    raw = path.read_bytes()
    with tifffile.TiffFile(BytesIO(raw)) as tif:
        if len(tif.series) != 1 or tif.series[0].axes not in ("ZYX", "QYX", "IYX"):
            raise ValueError("Expected a single grayscale ZYX stack")
        _check_scale(tif, c)
        data = tif.asarray()
    if data.dtype.kind not in "iuf" or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("Expected at least two finite real PSF planes")
    n, height, width = data.shape
    cx, cy = (v - c.index_base for v in c.center_xy)
    focus = c.focus_index - c.index_base
    limit = min(cx, cy, width - 1 - cx, height - 1 - cy)
    if limit <= 0 or not 0 <= focus < n:
        raise ValueError("PSF centre or focal plane outside the usable stack")
    support = positive("support_um", limit * c.dxy_um)
    direction = 1 if c.z_order == "ascending" else -1
    z = (np.arange(n) - focus) * (direction * c.dz_um)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite PSF Z scale")
    retention = np.ones(n)
    if c.retention is not None:
        if not isinstance(c.retention, list) or len(c.retention) != n or not all(
            0 <= finite("retention", p) <= 1 for p in c.retention
        ):
            raise ValueError("Expected one retention probability per original plane")
        retention = np.asarray(c.retention, dtype=float)

    # Each pixel already measures integrated energy. Never multiply by circumference.
    y, x = np.ogrid[:height, :width]
    r = np.hypot(x - cx, y - cy)
    inside = r <= limit
    radii, groups = np.unique(r[inside] * c.dxy_um, return_inverse=True)
    probability = np.linspace(0., 1., 4097)
    inverse = np.empty((len(probability), n))
    losses, energies = [], []
    for i, plane in enumerate(data[::direction]):
        signal = np.maximum(plane.astype(float) - c.background_adu, 0.)
        total = positive("plane energy", float(signal.sum()))
        weights = np.bincount(groups, weights=signal[inside])
        nonzero = weights > 0
        kept = positive("energy in PSF support", float(weights.sum()))
        cdf = np.cumsum(weights[nonzero])
        cdf /= cdf[-1]
        inverse[:, i] = radii[nonzero][np.searchsorted(cdf, probability)]
        energies.append(kept)
        losses.append(max(0., 1 - kept / total))
    psf = RadialPSF(z[::direction], probability, inverse, retention[::direction],
                    str(path), sha256(raw).hexdigest(), support)
    info = {
        "calibration": str(config.resolve()), "calibration_sha256": sha256(calibration).hexdigest(),
        "settings": settings, "background_adu": c.background_adu, "correction": "max(ADU - background, 0)",
        "angular_model": "isotropic; angular asymmetry discarded", "plane_order": "ascending z",
        "retention_mode": "assumed_one" if c.retention is None else "calibrated",
        "z_um": psf.z_um.tolist(), "retention": psf.retention.tolist(),
        "kept_energy_adu": energies, "crop_loss": losses,
        "radius_p10_p50_p90_um": psf.radii(np.array([.1, .5, .9]), psf.z_um[:, None]).tolist(),
    }
    return psf, info
