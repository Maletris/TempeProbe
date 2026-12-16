"""Legacy MAT identifiers, only for explicitly selected historical data."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NumericalTable:
    filename: str
    na: float
    original_sha256: str


DEFAULT_PSF_NM = 584
TABLES: dict[float, NumericalTable] = {
    584: NumericalTable("numericalPSF_GibsonLanni_584nm_NA14.mat", 1.4,
                        "92fb1839f9b6f59ec0bd8888105a1021af8919b11d25f28a589d1f629ae24d6a"),
    680: NumericalTable("numericalPSF_GibsonLanni_680nm_NA149.mat", 1.49,
                        "392634394b8df584e1f17dd5bc35d750362d1f0c04102ddc110837c8f9ea6308"),
}
