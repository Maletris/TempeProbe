"""Translate the desktop form and archived snapshots into standard run settings."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .archive import MotionArchive
from .controller import Experiment
from .generator import GeneratorSettings, MODELS, default_fiji
from .model import EMCCD, Scene, Tracking
from .movie import check_recipe
from .sample import Brightness, VISCOSITY
from .settings import parse_settings


MEDIA = {"纯水": "water", "环己烷": "cyclohexane"}
MODES = {"新建仿真": "simulate", "仅生成轨迹": "motion", "轨迹重放": "replay"}
MOTION_KEYS = ("temperature_c", "medium", "diameter_nm", "concentration_um3", "frame_count",
               "exposure_s", "frame_interval_s", "x", "y", "z")
PSF_KEYS = ("model", "wavelength_nm", "size_z", "dz_nm")
SPREAD = Brightness.relative_std


class RecentFolders:
    """Keep workspace-local folder choices outside experiment data and configuration."""

    def __init__(self, project: Path):
        key = sha256(str(project.resolve()).encode()).hexdigest()[:16]
        home = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".config"))
        self.file = home / "TempeProbe" / f"folders-{key}.json"
        self.folders: dict[str, list[Path]] = {"configs": [], "runs": []}
        self.fiji = default_fiji()
        try:
            data = parse_settings(self.file.read_bytes())
            if isinstance(data.get("fiji"), str) and Path(data["fiji"]).is_absolute():
                self.fiji = Path(data["fiji"])
            for name in self.folders:
                if isinstance(data.get(name), list):
                    self.folders[name] = [Path(p) for p in data[name] if isinstance(p, str)
                                          and Path(p).is_absolute() and Path(p).is_dir()][:6]
        except (OSError, ValueError):
            pass

    def remember(self, name: str, folder: Path) -> None:
        if name == "fiji":
            self.fiji = folder
        else:
            self.folders[name] = [folder, *(p for p in self.folders[name] if p != folder)][:6]
        data: dict[str, Any] = {k: list(map(str, paths)) for k, paths in self.folders.items()}
        data["fiji"] = str(self.fiji)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def templates(folder: Path) -> list[Path]:
    return sorted((p for p in folder.glob("*.json") if p.is_file() and not p.name.endswith(".schema.json")),
                  key=lambda p: p.name.casefold())


def batches(runs: Path) -> list[Path]:
    return sorted((p.parent for p in runs.glob("*/motion.h5") if p.is_file() and not p.is_symlink()
                   and p.resolve().parent.parent == runs.resolve()),
                  key=lambda p: ((p / "motion.h5").stat().st_mtime_ns, p.name), reverse=True)


def movies(batch: Path) -> list[Path]:
    return sorted(p for p in batch.iterdir() if p.is_dir() and not p.name.startswith(".")
                  and all((p / name).is_file() for name in ("config.json", "movie.tif", "exposure.h5")))


def motion_values(batch: Path) -> dict[str, Any]:
    with MotionArchive(batch / "motion.h5") as archive:
        return archive.motion_settings()


def read_template(path: Path) -> dict[str, Any]:
    raw = parse_settings(path.read_bytes())
    if "format" in raw:
        check_recipe(raw)
        info = raw["psf"]
        if info["kind"] == "psfgenerator":
            psf = info["settings"]
        elif info["kind"] == "measured":
            psf = {"measured": info["calibration"]}
        elif info["kind"] == "numerical":
            psf = {"model": "Gibson-Lanni", "wavelength_nm": info["wavelength_nm"], "na": info["na"]}
        else:
            raise ValueError("无法识别历史影片的 PSF 类型。")
        raw = {**raw["config"], "psf": psf, "mode": "simulate"}
    if not any(k in raw for k in ("scene", "camera", "psf", "particle_intensity", "mode")):
        raise ValueError("请选择仿真实验配置文件。")
    raw.pop("$schema", None)
    mode = raw.pop("mode", "simulate")
    batch = raw.pop("replay_batch", "latest")
    psf = raw.pop("psf", {})
    if mode not in (*MODES.values(), "preview") or not isinstance(psf, dict) or not isinstance(batch, str):
        raise ValueError("配置中的运行模式、轨迹批次或 PSF 格式无效。")
    if psf.get("measured"):
        if len(psf) != 1:
            raise ValueError("实测 PSF 和生成模型不能同时设置。")
        psf = {"measured": str((path.parent / psf["measured"]).resolve())}
    else:
        psf.pop("measured", None)
        g = GeneratorSettings(**psf)
        psf = asdict(g)
        psf["model"] = next(name for name, code in MODELS.items() if code == g.code)
    exp = Experiment.load(raw)
    return {**exp.settings(), "psf": psf, "mode": mode, "replay_batch": batch}


def form_values(template: dict[str, Any]) -> dict[str, str]:
    scene = template["scene"]
    camera = template["camera"]
    psf = template["psf"]
    result = {key: scene[key] for key in ("temperature_c", "diameter_nm", "frame_count",
                                         "exposure_s", "frame_interval_s")}
    result["medium"] = next(name for name, code in MEDIA.items() if code == scene["medium"])
    result.update(zip(("x", "y", "z"), scene["motion_span_um"], strict=True))
    result.update(concentration_um3=scene["fixed_concentration_um3"], fov_um=scene["fov_um"],
                  mean=template["particle_intensity"]["mean"], background=camera["background_per_pixel_s"])
    for key in PSF_KEYS:
        result[key] = psf.get(key, getattr(GeneratorSettings, key))
    if "measured" in psf:
        result["model"] = "实测 Z 栈"
    return {key: str(value) for key, value in result.items()}


def build_settings(template: dict[str, Any], fields: dict[str, str], mode: str,
                   batch: Path | None, measured: Path | None) -> dict[str, Any]:
    """Keep advanced settings, but only editable form values may replace them."""
    def number(key: str, label: str, *, integer: bool = False, allow_zero: bool = False) -> float:
        try:
            value = int(fields[key]) if integer else float(fields[key])
        except ValueError as exc:
            raise ValueError(f"{label}须填写{'整数' if integer else '数值'}。") from exc
        if not math.isfinite(value) or (key != "temperature_c" and (value < 0 or (not allow_zero and not value))):
            raise ValueError(f"{label}超出有效范围。")
        return value

    result = deepcopy(template)
    result["mode"] = mode
    result.pop("replay_batch", None)
    scene = result["scene"]
    if mode == "replay":
        if batch is None:
            raise ValueError("请在实验列表中选择要重放的运动批次。")
        scene.update(motion_values(batch))
        result["replay_batch"] = batch.name
    else:
        medium = MEDIA[fields["medium"]]
        temperature = number("temperature_c", "温度")
        lo, hi = VISCOSITY[medium].range_c
        if not lo <= temperature <= hi:
            raise ValueError(f"{fields['medium']}温度范围为 {lo:g} 至 {hi:g} °C。")
        scene.update(medium=medium, temperature_c=temperature, diameter_nm=number("diameter_nm", "粒径"),
                     fixed_concentration_um3=number("concentration_um3", "体积浓度", allow_zero=True),
                     frame_count=number("frame_count", "帧数", integer=True),
                     exposure_s=number("exposure_s", "曝光时间"),
                     frame_interval_s=number("frame_interval_s", "帧周期"),
                     motion_span_um=[number(k, f"运动窗口 {k.upper()}") for k in ("x", "y", "z")])
        if scene["exposure_s"] > scene["frame_interval_s"]:
            raise ValueError("曝光时间不能超过帧周期。")
    if mode != "motion":
        scene.update(fov_um=number("fov_um", "相机视野"), pixel_um=None)
        mean = number("mean", "颗粒亮度")
        result["particle_intensity"] = {"mean": mean, "std": mean * SPREAD}
        result["camera"]["background_per_pixel_s"] = number("background", "背景", allow_zero=True)
        if fields["model"] == "实测 Z 栈":
            if not measured or not measured.is_file():
                raise ValueError("请选择实测 PSF 的标定 JSON。")
            result["psf"] = {"measured": str(measured.resolve())}
        else:
            psf = result["psf"]
            psf.pop("measured", None)
            layers = number("size_z", "Z 层数", integer=True)
            if layers < 5 or layers % 2 == 0:
                raise ValueError("Z 层数须为不小于 5 的奇数，中央层为焦面。")
            psf.update(model=fields["model"], wavelength_nm=number("wavelength_nm", "发射波长"),
                       size_z=layers, dz_nm=number("dz_nm", "Z 层间距"))
            g = GeneratorSettings(**psf)
            side = scene["fov_um"] + (g.size_xy - 1) * g.dxy_nm / 1000
            depth = (g.size_z - 1) * g.dz_nm / 1000
            if min(scene["motion_span_um"][:2]) < side or scene["motion_span_um"][2] <= depth:
                raise ValueError(f"运动窗口 X、Y 须各 ≥ {side:g} µm，Z 须 > {depth:g} µm。")
    Experiment.load({k: v for k, v in result.items() if k not in ("mode", "replay_batch", "psf")})
    return result


def _compact(settings: dict[str, Any]) -> dict[str, Any]:
    """Save the editable fields and non-default overrides, never the runtime stream map."""
    result = deepcopy(settings)
    result.pop("random_streams", None)
    scene = result["scene"]
    result["camera"].update(fov_um=scene.pop("fov_um"), pixels=scene.pop("pixels"))
    result["particle_intensity"].pop("distribution", None)
    if result["particle_intensity"]["std"] == result["particle_intensity"]["mean"] * SPREAD:
        result["particle_intensity"].pop("std")
    for section, defaults, always_keep in (
        ("scene", asdict(Scene()), {"temperature_c", "medium", "diameter_nm", "fixed_concentration_um3",
                                    "frame_count", "exposure_s", "frame_interval_s", "motion_span_um"}),
        ("camera", asdict(EMCCD()), {"background_per_pixel_s"}),
        ("tracking", asdict(Tracking()), set()),
        ("psf", asdict(GeneratorSettings()), set(PSF_KEYS)),
    ):
        for key, value in defaults.items():
            if key not in always_keep and result[section].get(key) == value:
                result[section].pop(key, None)
    if not result["tracking"]:
        del result["tracking"]
    return result


def save_template(path: Path, settings: dict[str, Any], runs: Path) -> None:
    if path.suffix.lower() != ".json" or path.name.endswith(".schema.json"):
        raise ValueError("请使用普通 .json 配置文件名。")
    if path.resolve().is_relative_to(runs.resolve()) or (path.parent / "motion.h5").exists() or (
        path.parent / "exposure.h5"
    ).exists():
        raise ValueError("不能把配置写入实验结果目录，请另存到配置文件夹。")
    data = json.dumps(_compact(settings), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temp: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
            temp = Path(f.name)
            f.write(data)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
