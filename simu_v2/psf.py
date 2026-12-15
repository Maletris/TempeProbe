"""Radial PSF data in micrometres and the SMeagol MAT file adapter."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import zlib

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator  # type: ignore[import-untyped]
from scipy.io import loadmat  # type: ignore[import-untyped]
from scipy.io.matlab import MatReadError  # type: ignore[import-untyped]

from .psf_tables import DEFAULT_PSF_NM, TABLES


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RadialPSF:
    z_um: FloatArray
    probability: FloatArray
    radius_um: FloatArray
    retention: FloatArray
    source: str
    sha256: str
    _inverse: RegularGridInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Linear interpolation is bounded by the four neighbouring tabulated radii.
        grid = RegularGridInterpolator((self.probability, self.z_um), self.radius_um, bounds_error=True)
        object.__setattr__(self, "_inverse", grid)

    def radii(self, u: FloatArray, z_um: FloatArray) -> FloatArray:
        return np.asarray(self._inverse((u, z_um)), dtype=np.float64)

    @property
    def support_um(self) -> float:
        return float(self.radius_um.max())

    @property
    def radial_reversals(self) -> int:
        return int(np.count_nonzero(np.diff(self.radius_um, axis=0) < 0))


def load_numerical(wavelength_nm: int = DEFAULT_PSF_NM, directory: Path | None = None) -> RadialPSF:
    if wavelength_nm not in TABLES:
        raise ValueError(f"Expected a numerical PSF wavelength in {tuple(TABLES)} nm")
    table = TABLES[wavelength_nm]
    if directory is None:
        root = Path(os.environ.get("SMEAGOL_ROOT", "D:/Inbox/SMeagol_mat-master/SMeagol_mat-master"))
        directory = root / "components" / "PSFdata"
    path = (directory / table.filename).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing numerical PSF {path}; set SMEAGOL_ROOT or --psf-dir")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    try:
        data = loadmat(BytesIO(raw))
    except (MatReadError, ValueError, TypeError, IndexError, OSError, NotImplementedError, zlib.error) as exc:
        raise ValueError(f"Invalid PSF MAT file {path}: {exc}") from exc

    # The original four-field format defines z and R_uz in nm, without a unit tag.
    for key in ("unit", "units", "z_unit", "radius_unit"):
        if key in data and np.asarray(data[key]).tolist() != ["nm"]:
            raise ValueError(f"Expected nm for PSF {key}")
    fields = ("z", "u", "R_uz", "PfiniteR")
    if missing := set(fields) - data.keys():
        raise ValueError(f"Missing PSF fields: {', '.join(sorted(missing))}")
    arrays = []
    for key in fields:
        a = np.asarray(data[key])
        if a.ndim != 2 or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"Expected finite real PSF {key}")
        if key != "R_uz":
            if 1 not in a.shape or a.size < 2:
                raise ValueError(f"Expected a PSF vector for {key}")
            a = a.ravel()
        arrays.append(a.astype(np.float64))
    z, u, radius, retention = arrays
    if radius.shape != (len(u), len(z)) or retention.shape != z.shape:
        raise ValueError("Incompatible PSF dimensions: R_uz must be (len(u), len(z)), PfiniteR follows z")
    if np.any(np.diff(z) <= 0) or np.any(np.diff(u) <= 0) or u[0] != 0 or u[-1] != 1:
        raise ValueError("Expected increasing PSF z and probability axis u spanning [0, 1]")
    if np.any((retention < 0) | (retention > 1)):
        raise ValueError("Expected PSF PfiniteR in [0, 1]")
    if np.any(radius < 0) or np.any(radius[-1] <= 0) or np.any(radius > radius[-1]):
        raise ValueError("Invalid PSF radial support")
    psf = RadialPSF(z / 1000, u, radius / 1000, retention, str(path), digest)
    # Preserve the original tables' small near-focus reversals, never silently smooth them.
    if digest != table.original_sha256 and psf.radial_reversals:
        raise ValueError("Nonmonotone R_uz in an unrecognized numerical PSF")
    return psf
