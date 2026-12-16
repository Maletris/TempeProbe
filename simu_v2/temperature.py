"""Pool film observations by independent motion and then by temperature."""

from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from scipy.stats import t as student_t  # type: ignore[import-untyped]

from .analysis_artifacts import product, stage, write_csv, write_json
from .diffusion import METHOD, UNIT
from .movie import _identity
from .sample import Medium, Particle, Brightness, Sample
from .settings import parse_settings

FIELDS = ("condition_id", "temperature_c", "independent_n", "movies_n", "mean_D_um2_s",
          "ci_low_um2_s", "ci_high_um2_s", "theoretical_D_um2_s", "reason")


def _validate(data: dict[str, Any]) -> None:
    if data["unit"] != UNIT or data["observed"]["unit"] != UNIT or data["method"] != METHOD:
        raise ValueError("Incompatible estimator or D unit")
    if data["temperature_source"] != "simulation_scene":
        raise ValueError("Unsupported temperature source")
    for k in ("movie_id", "motion_id"):
        v = data[k]
        if not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError(f"Invalid {k}")
    c = data["conditions"]
    required = {"medium", "diameter_nm", "concentration_um3", "motion_span_um", "frames", "exposure_s",
                "frame_interval_s", "fov_um", "pixels", "particle_intensity", "camera", "psf", "detector",
                "roi", "tracker", "gate_policy"}
    if not required <= c.keys():
        raise ValueError("Missing physical, imaging or analysis conditions")
    expected = Sample(Medium(c["medium"], data["temperature_c"]), Particle(c["diameter_nm"], Brightness()),
                      c["concentration_um3"], tuple(c["motion_span_um"])).diffusion_um2_s
    if not math.isclose(expected, data["theoretical_D_um2_s"], rel_tol=1e-10):
        raise ValueError("Theoretical D disagrees with input conditions")
    value = data["observed"]["value"]
    if value is not None and (type(value) not in (float, int) or not 0 <= value < math.inf):
        raise ValueError("Invalid observed D")


def aggregate(reports: list[tuple[str, dict[str, Any]]]
              ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    groups: dict[tuple[str, float], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    conditions: dict[str, dict[str, Any]] = {}
    theory = {}
    seen: dict[tuple[str, str], Any] = {}
    motions: dict[str, tuple[Any, ...]] = {}
    audit: list[dict[str, Any]] = []
    for source, data in reports:
        _validate(data)
        condition = data["conditions"]
        key = _identity(condition)
        temp = data["temperature_c"]
        motion = data["motion_id"]
        fingerprint = (temp, data["seed"], *(condition[k] for k in (
            "medium", "diameter_nm", "concentration_um3", "motion_span_um", "frames", "exposure_s", "frame_interval_s")))
        if motions.setdefault(motion, fingerprint) != fingerprint:
            raise ValueError("Motion identity attached to conflicting physical conditions")
        conditions[key] = condition
        group = (key, temp)
        theory[group] = data["theoretical_D_um2_s"]
        series = groups[group][motion]
        film = data["movie_id"]
        value = data["observed"]["value"]
        entry = dict(source=source, movie_id=film, motion_id=motion, temperature_c=temp,
                     condition_id=key, D_um2_s=value, exclusion=None)
        entry_key = (key, film)
        if entry_key in seen:
            if seen[entry_key] != (motion, temp, value):
                raise ValueError("Conflicting results for the same movie and condition")
            entry["exclusion"] = "duplicate movie"
        else:
            seen[entry_key] = (motion, temp, value)
            if value is None:
                entry["exclusion"] = data["observed"].get("reason") or "no observed D"
            else:
                series.append(value)
        audit.append(entry)
    rows = []
    for (key, temp), motions_here in sorted(groups.items()):
        values = [mean(ds) for _, ds in sorted(motions_here.items()) if ds]
        n = len(values)
        average = mean(values) if n else None
        lo = hi = None
        if average is not None and n >= 2:
            margin = float(student_t.ppf(.975, n-1)) * stdev(values) / math.sqrt(n)
            lo, hi = average - margin, average + margin
        rows.append(dict(condition_id=key, temperature_c=temp, independent_n=n,
                         movies_n=sum(len(ds) for ds in motions_here.values()), mean_D_um2_s=average,
                         ci_low_um2_s=lo, ci_high_um2_s=hi, theoretical_D_um2_s=theory[key, temp],
                         reason=None if n >= 2 else "one independent motion" if n else "no observed D"))
    return rows, audit, conditions


def summarize_temperature(inputs: list[Path], out: Path) -> dict[str, Any]:
    from .analysis_figures import plot_temperature

    reports = []
    for path in inputs:
        if path.is_dir():
            stage(path, "diffusion")
            path = path / "temperature_D.json"
        reports.append((str(path.resolve()), parse_settings(path.read_bytes())))
    if not reports:
        raise ValueError("At least one input report is required")
    rows, audit, conditions = aggregate(reports)
    attrs = dict(method=METHOD, unit=UNIT, interval="Two-sided 95% Student t, independent motion means")
    with product(out, "temperature", attrs) as folder:
        write_csv(folder / "temperature_D.csv", FIELDS, ([row[k] for k in FIELDS] for row in rows))
        write_json(folder / "sources.json", audit)
        write_json(folder / "conditions.json", conditions)
        write_json(folder / "summary.json", dict(rows=rows, **attrs))
        plot_temperature(folder / "temperature_D.csv", folder / "temperature_D")
    return stage(out, "temperature")
