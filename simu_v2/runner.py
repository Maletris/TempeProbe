"""Plan a configuration-driven experiment without writing until confirmation."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from .archive import MotionArchive
from .controller import Experiment, Progress, render_archive
from .exposure import ExposureSampler
from .optics import Optics
from .psf import load_psf
from .settings import parse_settings


def _select_motion(runs: Path, batch: str) -> Path:
    if not isinstance(batch, str) or not batch or Path(batch).name != batch or batch in (".", ".."):
        raise ValueError("replay_batch must be 'latest' or a batch folder name under runs")
    if batch == "latest":
        files = [p for p in runs.glob("*/motion.h5") if p.is_file()]
        if not files:
            raise ValueError(f"No motion.h5 under {runs}; run simulate or motion first")
        path = max(files, key=lambda p: (p.stat().st_mtime_ns, p.parent.name))
    else:
        path = runs / batch / "motion.h5"
    if not path.is_file() or path.resolve().parent.parent != runs.resolve() or path.is_symlink():
        raise ValueError(f"Expected a motion archive inside runs: {path}")
    return path


def _next_movie(batch: Path) -> Path:
    numbers = [int(m[1]) for p in batch.iterdir()
               if (m := re.fullmatch(r"movie_([0-9]+)", p.name, re.IGNORECASE))]
    return batch / f"movie_{max(numbers, default=0) + 1:03d}"


def _psf_path(config_dir: Path, value: Any) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a PSF path or null")
    return (config_dir / value).resolve()


@dataclass(frozen=True)
class RunPlan:
    mode: str
    experiment: Experiment
    motion: Path
    motion_id: str | None
    movie: Path | None
    optics: Optics | None
    psf_info: dict[str, Any]

    @classmethod
    def load(cls, config: Path, runs: Path) -> "RunPlan":
        return cls.from_settings(parse_settings(config.read_bytes()), runs, config.parent)

    @classmethod
    def from_settings(cls, source: dict[str, Any], runs: Path, config_dir: Path, *,
                      fiji_root: Path | None = None) -> "RunPlan":
        settings = source.copy()
        settings.pop("$schema", None)
        mode = settings.pop("mode", None)
        if mode not in ("simulate", "motion", "replay", "preview"):
            raise ValueError("mode 可选 simulate（新建轨迹和影片）、motion（只生成轨迹）、"
                             "replay（复用轨迹生成影片）、preview（只预览）")
        batch = settings.pop("replay_batch", "latest")
        psf = settings.pop("psf", {})
        if not isinstance(psf, dict):
            raise ValueError("psf must be a JSON object")
        motion_id = None
        movie: Path | None
        if mode == "replay":
            motion = _select_motion(runs, batch)
            with MotionArchive(motion) as archive:
                experiment = Experiment.load(settings, **archive.motion_settings())
                archive.check_compatible(experiment.scene, experiment.sample)
                motion_id = archive.content_id
            movie = _next_movie(motion.parent)
        else:
            experiment = Experiment.load(settings)
            folder = experiment.suggest_out(runs)
            motion = folder / "motion.h5"
            movie = None if mode == "motion" else folder / "movie_001"

        optics = None
        info: dict[str, Any] = {}
        if movie is not None:
            psf = psf.copy()
            measured = _psf_path(config_dir, psf.pop("measured", None))
            if measured is not None and psf:
                raise ValueError("Use either psf.measured or PSFGenerator parameters, not both")
            table, info = load_psf(measured_psf=measured, generator=None if measured else psf, fiji_root=fiji_root)
            optics = Optics.from_scene(experiment.scene, table)
            optics.region.check_coverage(experiment.sample.motion_span_um)
        return cls(mode, experiment, motion, motion_id, movie, optics, info)

    @property
    def destination(self) -> Path:
        if self.mode == "replay" and self.movie is not None:
            return self.movie
        return self.motion.parent

    def execute(self, progress: Progress | None = None) -> None:
        """Use exactly the paths, input identity and optical data shown at confirmation."""
        if self.mode == "preview":
            raise ValueError("Preview is read-only")
        if self.destination.exists() or self.destination.is_symlink():
            raise FileExistsError(f"Output already exists: {self.destination}")
        expected = self.motion_id
        if self.mode != "replay":
            result = self.experiment.generate_motion(self.motion.parent, motion_snapshot=True, progress=progress)
            expected = str(result["content_id"])
        if self.movie is None or self.optics is None:
            return
        with MotionArchive(self.motion) as archive:
            if archive.content_id != expected:
                raise ValueError("Motion archive changed after preview; check the source and run again")
            archive.check_compatible(self.experiment.scene, self.experiment.sample)
            sampler = ExposureSampler.from_archive(archive, self.experiment.brightness)
            render_archive(self.motion, self.movie, archive, self.experiment, sampler, self.optics, self.psf_info,
                           progress=progress)
