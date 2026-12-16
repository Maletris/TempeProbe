"""EPFL PSF Generator (Fiji) -> finite, radial photon landing distributions."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray
import tifffile

from .psf import RadialPSF
from .sample import finite, positive


MODELS = {"Gibson-Lanni": "GL", "Richards-Wolf": "RW", "Born-Wolf": "BW"}

# Runs under Fiji's bundled Jython, not CPython. Reject any silent GUI default.
_BRIDGE = """
import sys
import PSFGenerator
from ij.io import FileSaver
from java.lang import System
image = PSFGenerator.computeImagePlus(sys.argv[1])
if image is None or image.getTitle() != 'PSF ' + sys.argv[3] or image.getBitDepth() != 32:
    raise ValueError('Unexpected PSFGenerator model or bit depth')
if not FileSaver(image).saveAsTiffStack(sys.argv[2]):
    raise IOError('PSFGenerator stack export failed')
System.exit(0)
"""


@dataclass(frozen=True)
class GeneratorSettings:
    model: str = "Gibson-Lanni"
    wavelength_nm: float = 584
    na: float = 1.4
    immersion_ri: float = 1.515
    sample_ri: float = 1.333
    immersion_thickness_um: float = 150
    particle_depth_nm: float = 0
    size_xy: int = 257
    size_z: int = 255
    dxy_nm: float = 40
    dz_nm: float = 50

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or self.code not in MODELS.values():
            raise ValueError(f"Unknown PSFGenerator model: choose {', '.join(MODELS)}")
        for name in ("wavelength_nm", "na", "immersion_ri", "sample_ri", "immersion_thickness_um",
                     "dxy_nm", "dz_nm"):
            positive(name, getattr(self, name))
        if self.na >= self.immersion_ri:
            raise ValueError("PSFGenerator requires na < immersion_ri")
        if finite("particle_depth_nm", self.particle_depth_nm) < 0:
            raise ValueError("particle_depth_nm must be nonnegative")
        for size in (self.size_xy, self.size_z):
            if type(size) is not int or size < 5 or size % 2 == 0:
                raise ValueError("Use odd PSFGenerator dimensions >= 5 for a central voxel")

    @property
    def code(self) -> str:
        return MODELS.get(self.model, self.model)

    def properties(self) -> dict[str, str | float]:
        options: dict[str, str | float] = {
            "PSF-shortname": self.code, "NX": self.size_xy, "NY": self.size_xy, "NZ": self.size_z,
            "ResLateral": self.dxy_nm, "ResAxial": self.dz_nm, "Lambda": self.wavelength_nm,
            "NA": self.na, "Type": "32-bits", "Scale": "Linear",
            f"psf-{self.code}-NI": self.immersion_ri, f"psf-{self.code}-accuracy": "Good",
        }
        if self.code == "GL":
            options.update({"psf-GL-NS": self.sample_ri, "psf-GL-TI": self.immersion_thickness_um,
                            "psf-GL-ZPos": self.particle_depth_nm})
        return options


def default_fiji() -> Path:
    return Path(os.environ.get("FIJI_ROOT", "D:/App/fiji-win64/Fiji.app")).resolve()


def fiji_tools(root: Path) -> tuple[Path, Path]:
    plugin = root / "plugins" / "PSF_Generator.jar"
    if not plugin.is_file():
        raise FileNotFoundError(f"Missing PSFGenerator plugin: {plugin}; set FIJI_ROOT")
    java_name = "java.exe" if os.name == "nt" else "java"
    java = sorted(root.glob(f"java/*/*/jre/bin/{java_name}")) or sorted(root.glob(f"java/*/*/bin/{java_name}"))
    if not java or not list((root / "jars").glob("jython*.jar")):
        raise FileNotFoundError(f"Expected Fiji with bundled Java and Jython under {root}")
    return java[0], plugin


def _generate(c: GeneratorSettings, fiji_root: Path | None) -> tuple[NDArray[np.float32], Path, str]:
    root = fiji_root.resolve() if fiji_root else default_fiji()
    java, plugin = fiji_tools(root)
    plugin_digest = sha256(plugin.read_bytes()).hexdigest()
    classpath = os.pathsep.join((str(root / "jars/*"), str(plugin)))
    with TemporaryDirectory(prefix="simu-psf-") as temp:
        config = Path(temp) / "psf.txt"
        stack = Path(temp) / "psf.tif"
        config.write_text("".join(f"{k}={v}\n" for k, v in c.properties().items()), encoding="ascii")
        command = [
            str(java), "-Djava.awt.headless=true", "-Dpython.cachedir.skip=true",
            "-cp", classpath, "org.python.util.jython", "-c", _BRIDGE, str(config), str(stack), c.code,
        ]
        try:
            process = subprocess.run(command, cwd=temp, capture_output=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"PSFGenerator {c.code} timed out after 180 s") from exc
        if process.returncode or not stack.is_file():
            error = (process.stdout + process.stderr).decode("utf-8", errors="replace")
            raise ValueError(f"PSFGenerator {c.code} failed: {error[-1200:]}")
        raw = tifffile.imread(stack)
    if raw.shape != (c.size_z, c.size_xy, c.size_xy) or raw.dtype != np.float32:
        raise ValueError(f"PSFGenerator returned unexpected stack {raw.shape}, {raw.dtype}")
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("PSFGenerator returned negative or nonfinite intensity")
    return raw, plugin, plugin_digest


def radial_table(stack: NDArray[np.float32], c: GeneratorSettings, source: str) -> RadialPSF:
    """Invert the distribution of energy within the largest fully sampled disk."""
    mid = c.size_xy // 2
    y, x = np.ogrid[-mid:mid + 1, -mid:mid + 1]
    r2 = x * x + y * y
    inside = r2 <= mid * mid
    shells, indices = np.unique(r2[inside], return_inverse=True)
    # A voxel already carries integrated energy. Interpolate inside each shell by area.
    edges = np.r_[0., (shells[1:] + shells[:-1]) / 2, mid * mid]
    u = np.linspace(0., 1., 4097)
    inverse = np.empty((len(u), c.size_z))
    energy = np.empty(c.size_z)
    for i, plane in enumerate(stack):
        mass = np.bincount(indices, weights=plane[inside])
        cumulative = np.r_[0., np.cumsum(mass)]
        energy[i] = positive("PSFGenerator plane energy", float(cumulative[-1]))
        inverse[:, i] = np.sqrt(np.interp(u, cumulative / energy[i], edges)) * c.dxy_nm / 1000
    # A relative finite-support probability, not a calibrated collection efficiency.
    retention = energy / energy.max()
    z = (np.arange(c.size_z) - c.size_z // 2) * c.dz_nm / 1000
    digest = sha256(np.ascontiguousarray(stack, dtype="<f4").tobytes()).hexdigest()
    return RadialPSF(z, u, inverse, retention, source, digest, mid * c.dxy_nm / 1000)


def load_generated(settings: dict[str, Any], *, fiji_root: Path | None = None) -> tuple[RadialPSF, dict[str, Any]]:
    try:
        c = GeneratorSettings(**settings)
    except TypeError as exc:
        raise ValueError(f"Invalid PSFGenerator settings: {exc}") from exc
    stack, plugin, plugin_digest = _generate(c, fiji_root)
    psf = radial_table(stack, c, str(plugin))
    return psf, {
        "kind": "psfgenerator", "model": c.model, "plugin_model": c.code,
        "wavelength_nm": c.wavelength_nm, "na": c.na, "source_unit": "nm",
        "settings": asdict(c), "plugin_properties": c.properties(), "plugin_sha256": plugin_digest,
        "retention_mode": "disk_energy_over_max_disk_energy", "retention": psf.retention.tolist(),
        "z_um": psf.z_um.tolist(), "radius_p10_p50_p90_um": psf.radii(
            np.array([.1, .5, .9]), psf.z_um[:, None]).tolist(),
    }
