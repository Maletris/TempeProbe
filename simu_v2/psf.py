"""Shared radial sampler inputs for PSFGenerator and measured stacks."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any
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
    aperture_um: float | None = None
    _inverse: RegularGridInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Linear interpolation is bounded by the four neighbouring tabulated radii.
        grid = RegularGridInterpolator((self.probability, self.z_um), self.radius_um, bounds_error=True)
        object.__setattr__(self, "_inverse", grid)

    def radii(self, u: FloatArray, z_um: FloatArray) -> FloatArray:
        return np.asarray(self._inverse((u, z_um)), dtype=np.float64)

    @property
    def support_um(self) -> float:
        return float(self.radius_um.max()) if self.aperture_um is None else self.aperture_um

    @property
    def radial_reversals(self) -> int:
        return int(np.count_nonzero(np.diff(self.radius_um, axis=0) < 0))


def load_numerical(wavelength_nm: float = DEFAULT_PSF_NM, directory: Path | None = None) -> RadialPSF:
    if directory is None:
        from .generator import load_generated

        return load_generated({"wavelength_nm": wavelength_nm})[0]
    if wavelength_nm not in TABLES:
        raise ValueError(f"Expected a legacy MAT wavelength in {tuple(TABLES)} nm")
    table = TABLES[wavelength_nm]
    path = (directory / table.filename).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing legacy PSF {path}; check --psf-dir")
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


def load_psf(psf_nm: float | None = None, psf_dir: Path | None = None,
             measured_psf: Path | None = None, *,
             generator: dict[str, Any] | None = None,
             fiji_root: Path | None = None) -> tuple[RadialPSF, dict[str, Any]]:
    if measured_psf is not None:
        from .measured import load_measured

        if psf_nm is not None or psf_dir is not None or generator is not None:
            raise ValueError("Choose either a measured or a numerical PSF")
        psf, info = load_measured(measured_psf)
        info.update(kind="measured", source_unit="um")
    elif psf_dir is not None:
        if generator is not None:
            raise ValueError("PSFGenerator cannot be combined with legacy --psf-dir")
        nm = DEFAULT_PSF_NM if psf_nm is None else psf_nm
        psf = load_numerical(nm, psf_dir)
        info = dict(kind="numerical", wavelength_nm=nm, na=TABLES[nm].na, source_unit="nm")
    else:
        from .generator import load_generated

        params = dict(generator or {})
        if psf_nm is not None:
            params["wavelength_nm"] = psf_nm
        psf, info = load_generated(params, fiji_root=fiji_root)
    info.update(
        source=psf.source, sha256=psf.sha256, support_um=psf.support_um,
        z_min_um=float(psf.z_um[0]), z_max_um=float(psf.z_um[-1]),
        z_layers=len(psf.z_um), probability_samples=len(psf.probability),
        radial_reversals=psf.radial_reversals, interpolation="linear",
        event_index="PCG64 event=0 plus original event word offset",
    )
    return psf, info
