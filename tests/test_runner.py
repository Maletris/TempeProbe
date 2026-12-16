import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from simu_v2.controller import Experiment, inspect_exposure
from simu_v2.model import Scene
from simu_v2.movie import verify_movie
from simu_v2.runner import RunPlan


ROOT = Path(__file__).resolve().parents[1]


def test_minimal_template_and_full_snapshot_agree(tmp_path):
    config = tmp_path / "minimal.json"
    config.write_text(json.dumps({"mode": "motion", "scene": {"frame_count": 10},
                                  "camera": {"fov_um": 50, "pixels": 417}}))
    compact = RunPlan.load(config, tmp_path)
    assert compact.experiment == Experiment(Scene(frame_count=10))
    config.write_text(json.dumps({"mode": "motion", **compact.experiment.settings()}))
    assert RunPlan.load(config, tmp_path).experiment == compact.experiment


def test_camera_geometry_accepts_old_layout_but_not_duplicate_fields():
    old = Experiment.load({"scene": {"fov_um": 20, "pixels": 100}})
    new = Experiment.load({"camera": {"fov_um": 20, "pixels": 100}})
    assert old == new
    assert new.scene.pixel_size_um == .2
    with pytest.raises(ValueError, match="fov_um"):
        Experiment.load({"scene": {"fov_um": 20}, "camera": {"fov_um": 40}})


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    configs = folder / "configs"
    configs.mkdir(parents=True)
    shutil.copyfile(ROOT / "run.py", folder / "run.py")
    template = {"mode": "simulate", "scene": {}, "camera": {}, "particle_intensity": {}}
    template["scene"].update(frame_count=2, motion_span_um=[8, 8, 6],
                             fixed_concentration_um3=.1, seed=12)
    template["camera"].update(fov_um=4, pixels=16)
    template["psf"] = {"measured": "cal.json"}
    (configs / "default.json").write_text(json.dumps(template))
    tifffile.imwrite(configs / "stack.tif", np.ones((3, 5, 5)), photometric="minisblack")
    for name, step in [("cal", .25), ("other", .2)]:
        (configs / f"{name}.json").write_text(json.dumps(dict(
            stack="stack.tif", dxy_um=step, dz_um=1, center_xy=[2, 2], focus_index=1,
            index_base=0, z_order="ascending")))
    return folder


def launch(project, *args, answer=""):
    return subprocess.run(
        [sys.executable, "-B", str(project / "run.py"), *args], cwd=project.parent,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"},
        input=answer, capture_output=True, encoding="utf-8", timeout=30,
    )


def test_one_confirmation_for_simulation_and_numbered_replays(project):
    runs = project / "runs"
    config = project / "configs/default.json"
    suggestion = launch(project, "--suggest-out")
    assert suggestion.returncode == 0, suggestion.stderr
    batch = Path(suggestion.stdout.strip())
    assert batch.parent == runs
    preview = launch(project, "--preview")
    assert preview.returncode == 0, preview.stderr
    assert "相机视野：4 × 4 µm  16 × 16 px  250.00 nm/px" in preview.stdout
    assert "运动窗口" not in preview.stdout and "偏置" not in preview.stdout
    assert launch(project, answer="no\n").returncode == 0
    assert launch(project).returncode != 0
    assert not runs.exists() and not (project.parent / "runs").exists()
    result = launch(project, answer="\n")
    assert result.returncode == 0, result.stderr
    assert {p.name for p in batch.iterdir()} == {"motion.h5", "motion_config.json", "movie_001"}
    assert verify_movie(batch / "movie_001")["frames"] == 2
    assert inspect_exposure(batch / "motion.h5")["brightness_config"] == str(batch / "motion_config.json")
    assert RunPlan.load(config, runs).destination.name == batch.name + "_02"
    original = {p: p.read_bytes() for p in batch.rglob("*") if p.is_file()}
    settings = json.loads(config.read_bytes())
    settings["mode"] = "replay"
    settings["scene"].update(seed=77, frame_count=19, diameter_nm=320, exposure_s=.002)
    settings["psf"]["measured"] = "other.json"
    settings["camera"].update(pixels=24, em_gain=25, background_per_pixel_s=940)
    settings["particle_intensity"]["mean"] = 9000
    config.write_text(json.dumps(settings))
    replay = launch(project, answer="\n")
    assert replay.returncode == 0, replay.stderr
    assert verify_movie(batch / "movie_002")["frames"] == 2
    saved = json.loads((batch / "movie_002/config.json").read_bytes())
    assert saved["psf"]["support_um"] == .4
    assert saved["config"]["camera"]["em_gain"] == 25
    assert saved["config"]["camera"]["background_per_pixel_s"] == 940
    assert saved["config"]["camera"]["qe"] == .9
    assert "background_qe" not in saved["config"]["camera"]
    assert saved["config"]["particle_intensity"]["mean"] == 9000
    scene = saved["config"]["scene"]
    assert (scene["seed"], scene["diameter_nm"], scene["exposure_s"], scene["pixels"]) == (12, 200, .01, 24)
    assert RunPlan.load(config, runs).destination == batch / "movie_003"
    assert all(p.read_bytes() == raw for p, raw in original.items())


def test_replay_by_batch_name_handles_old_layout_gaps_and_conflicts(project):
    runs = project / "runs"
    config = project / "configs/default.json"
    settings = json.loads(config.read_bytes())
    exp = Experiment.load({"scene": settings["scene"]})
    batch = runs / "old"
    exp.generate_motion(batch)
    (batch / "movie_584nm").mkdir()
    (batch / "movie_009").mkdir()
    exp.generate_motion(runs / "new")
    settings.update(mode="replay", replay_batch="old")
    config.write_text(json.dumps(settings))
    plan = RunPlan.load(config, runs)
    assert plan.destination == batch / "movie_010"
    plan.destination.mkdir()
    with pytest.raises(FileExistsError):
        plan.execute()
    assert not list(plan.destination.iterdir())
    settings["replay_batch"] = "../old"
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="replay_batch"):
        RunPlan.load(config, runs)


def test_motion_only_and_invalid_preflight_never_publish_movies(project):
    runs = project / "runs"
    config = project / "configs/default.json"
    settings = json.loads(config.read_bytes())
    settings["psf"]["measured"] = "missing-PSF.json"
    config.write_text(json.dumps(settings))
    with pytest.raises(FileNotFoundError, match="PSF"):
        RunPlan.load(config, runs)
    assert not runs.exists()
    settings.update(mode="motion")
    config.write_text(json.dumps(settings))
    plan = RunPlan.load(config, runs)
    plan.execute()
    assert {p.name for p in plan.destination.iterdir()} == {"motion_config.json", "motion.h5"}
    settings.update(mode="replay", psf={"measured": "cal.json"})
    config.write_text(json.dumps(settings))
    replay = RunPlan.load(config, runs)
    assert replay.destination == plan.destination / "movie_001"
    replay.execute()
    assert verify_movie(replay.destination)["frames"] == 2
