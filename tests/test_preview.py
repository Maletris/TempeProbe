import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def cli(folder: Path, *args: str, no_packages: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", *(["-S"] if no_packages else []), "-m", "simu_v2", *args],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        text=True, capture_output=True, timeout=30,
    )


def test_default_preview_is_read_only(tmp_path):
    result = cli(tmp_path, "--preview")
    assert result.returncode == 0, result.stderr
    preview = json.loads(result.stdout)
    scene = preview["config"]["scene"]
    assert scene["frame_count"] == 1000
    assert scene["exposure_s"] == scene["frame_interval_s"] == 0.01
    assert scene["seed"] == 20261207
    assert preview["timing"] == {"duration_s": 10, "dead_time_ms": 0}
    assert Path(preview["suggested_out"]).name.endswith("_25C_water_10ms_200nm")
    assert not list(tmp_path.iterdir())


def test_help_and_actionable_preflight_without_installed_dependencies(tmp_path):
    assert cli(tmp_path, "--help", no_packages=True).returncode == 0
    result = cli(tmp_path, "--preview", no_packages=True)
    assert result.returncode != 0
    assert "h5py" in result.stderr and "numpy" in result.stderr
    assert "Traceback" not in result.stderr
    assert not list(tmp_path.iterdir())


def test_config_then_cli_overrides_cover_actual_observation_window(tmp_path):
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps({"scene": {
        "seed": 342, "frame_count": 20, "temperature_c": 28.35, "exposure_s": 0.005,
        "frame_interval_s": 0.051175,
    }}), encoding="utf-8-sig")
    args = ["--config", str(config), "--frames", "3", "--exposure-ms", "50", "--seed", "0"]
    result = cli(tmp_path, *args)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["config"]["scene"]["seed"] == 0
    assert data["config"]["scene"]["frame_count"] == 3
    assert data["timing"] == {"dead_time_ms": 1.175, "duration_s": 0.15235}
    assert data["suggested_out"].endswith("_28.35C_water_50ms_200nm")
    suggestion = cli(tmp_path, *args, "--suggest-out")
    assert suggestion.stdout.strip() == data["suggested_out"]
    assert list(tmp_path.iterdir()) == [config]


@pytest.mark.parametrize("args", [
    ("--exposure-ms", "0"), ("--frame-interval-ms", "-5"), ("--exposure-ms", "11"),
    ("--frame-interval-ms", "NaN"), ("--exposure-ms", "inf"), ("--exposure-ms", "invalid"),
    ("--frames", "0"), ("--frames", "1.5"), ("--seed", "-1"), ("--temperature-c", "nan"),
    ("--medium", "../other"), ("--diameter-nm", "0"),
])
def test_invalid_suggestion_cannot_produce_a_path(tmp_path, args):
    result = cli(tmp_path, "--suggest-out", *args)
    assert result.returncode == 2
    assert not result.stdout and "Traceback" not in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("scene", [
    {"frame_count": True}, {"exposure_s": "0.01"}, {"seed": False},
    {"seed": None}, {"frame_count": 2.0}, {"exposure_s": float("inf")},
    {"frame_count": 4, "frame_interval_s": 1e308}, {"unknown_key": 1},
])
def test_invalid_json_scene_never_writes(tmp_path, scene):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"scene": scene}))
    result = cli(tmp_path, "--config", str(path))
    assert result.returncode == 2
    assert not result.stdout and "Traceback" not in result.stderr
    assert list(tmp_path.iterdir()) == [path]


def test_confirmed_batch_uses_preview_settings_and_never_reuses_a_path(tmp_path):
    args = ["--frames", "1", "--exposure-ms", "2.375", "--frame-interval-ms", "8", "--seed", "42"]
    data = json.loads(cli(tmp_path, *args, "--preview").stdout)
    assert data["timing"] == {"dead_time_ms": 5.625, "duration_s": 0.002375}
    target = tmp_path / data["suggested_out"]
    assert not target.exists()
    assert target.name.endswith("_25C_water_2.375ms_200nm")
    result = cli(tmp_path, *args, "--out", str(target))
    assert result.returncode == 0, result.stderr
    config = target / "config.json"
    assert list(target.iterdir()) == [config]
    saved = config.read_bytes()
    assert json.loads(saved) == data["config"]
    assert json.loads(cli(tmp_path, "--config", str(config)).stdout)["config"] == data["config"]
    conflict = cli(tmp_path, "--out", str(target))
    assert conflict.returncode == 2 and "already exists" in conflict.stderr
    assert config.read_bytes() == saved
    target.with_name(target.name + "_02").touch()
    again = cli(tmp_path, *args, "--suggest-out")
    assert Path(again.stdout.strip()).name == target.name + "_03"
    assert not (tmp_path / again.stdout.strip()).exists()


def test_preview_audits_random_policy_and_rejects_unknown_versions(tmp_path):
    result = cli(tmp_path, "--seed", "123")
    config = json.loads(result.stdout)["config"]
    policy = config["random_streams"]
    assert config["scene"]["seed"] == 123
    assert (policy["algorithm"], policy["version"]) == ("PCG64", 1)
    streams = policy["processes"]
    assert len(streams) == len({s["code"] for s in streams.values()}) == 17
    assert streams["brightness"]["keys"] == ["particle_id"]
    assert streams["psf_radius"]["keys"] == ["frame", "particle_id", "event"]
    assert streams["qe"]["keys"] == ["frame", "pixel"]
    policy["version"] = 99
    bad = tmp_path / "future.json"
    bad.write_text(json.dumps(config))
    result = cli(tmp_path, "--config", str(bad), "--out", "invalid")
    assert result.returncode == 2 and "random_streams" in result.stderr
    assert not (tmp_path / "invalid").exists()


def test_batch_confirmation_requires_unambiguous_input(tmp_path):
    config = tmp_path / "duplicate.json"
    config.write_text('{"scene":{"seed":1,"seed":2}}')
    duplicate = cli(tmp_path, "--config", str(config), "--out", "duplicate")
    abbreviated = cli(tmp_path, "--ou", "abbreviated")
    assert duplicate.returncode == 2 and "seed" in duplicate.stderr
    assert abbreviated.returncode == 2
    assert list(tmp_path.iterdir()) == [config]
