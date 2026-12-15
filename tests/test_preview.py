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


@pytest.mark.parametrize("medium,temp,diameter,limits,viscosity,diffusion", [
    ("water", 25, 200, [-20, 110], 0.00088999677, 2.453740),
    ("water", 25, 100, [-20, 110], 0.00088999677, 4.907480),
    ("cyclohexane", 25, 200, [7, 75], 0.00088282705, 2.473668),
    ("cyclohexane", 35, 100, [7, 75], 0.00075206757, 6.002297),
])
def test_sample_reference_points(tmp_path, medium, temp, diameter, limits, viscosity, diffusion):
    result = cli(tmp_path, "--medium", medium, "--temperature-c", str(temp), "--diameter-nm", str(diameter))
    assert result.returncode == 0, result.stderr
    sample = json.loads(result.stdout)["sample"]
    assert sample["temperature_k"] == pytest.approx(temp + 273.15)
    assert sample["viscosity_range_c"] == limits
    assert sample["viscosity_pa_s"] == pytest.approx(viscosity, rel=1e-6)
    assert sample["theoretical_D_um2_s"] == pytest.approx(diffusion, rel=1e-6)
    assert sample["expected_particles"] == 10_000
    assert not list(tmp_path.iterdir())


def test_sample_changes_count_without_changing_diffusion(tmp_path):
    config = tmp_path / "sample.json"
    config.write_text(json.dumps({
        "scene": {"fixed_concentration_um3": 0.1, "motion_span_um": [20, 30, 40]},
        "particle_intensity": {"mean": 50000, "std": 300},
    }))
    result = cli(tmp_path, "--config", str(config))
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["sample"]["expected_particles"] == 2400
    assert data["sample"]["theoretical_D_um2_s"] == pytest.approx(2.45374)
    assert data["config"]["particle_intensity"] == {"distribution": "gaussian", "mean": 50000, "std": 300}
    dark = cli(tmp_path, "--config", str(config), "--concentration-um3", "0",
               "--motion-span-um", "10", "15", "20", "--brightness-mean", "90000", "--brightness-std", "400")
    changed = json.loads(dark.stdout)
    assert changed["sample"]["expected_particles"] == 0
    assert changed["config"]["scene"]["motion_span_um"] == [10, 15, 20]
    assert changed["config"]["particle_intensity"] == {"distribution": "gaussian", "mean": 90000, "std": 400}
    assert changed["sample"]["theoretical_D_um2_s"] == data["sample"]["theoretical_D_um2_s"]


@pytest.mark.parametrize("config", [
    {"scene": {"temperature_c": -20.01}}, {"scene": {"temperature_c": 110.01}},
    {"scene": {"medium": "cyclohexane", "temperature_c": 6.99}},
    {"scene": {"medium": "cyclohexane", "temperature_c": 75.01}},
    {"scene": {"motion_span_um": [100, 100, 0]}}, {"scene": {"motion_span_um": [1, 2]}},
    {"scene": {"motion_span_um": [1e200, 1e200, 1]}}, {"scene": {"fixed_concentration_um3": -1}},
    {"scene": {"fixed_concentration_um3": True}}, {"scene": {"diameter_nm": 5e-324}},
    {"scene": {"target_detected_density_um2": 1}}, {"density_lookup": {}},
    {"camera": {"target_snr": 10}}, {"particle_intensity": {"distribution": "uniform"}},
    {"particle_intensity": {"std": 0}}, {"particle_intensity": {"std": -1}},
    {"particle_intensity": {"mean": -1}}, {"particle_intensity": {"std": float("nan")}},
])
def test_reject_invalid_sample_before_creating_batch(tmp_path, config):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    result = cli(tmp_path, "--config", str(path), "--out", "bad")
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert list(tmp_path.iterdir()) == [path]


def test_centered_camera_and_analysis_margin_do_not_resize_the_sample(tmp_path):
    default = json.loads(cli(tmp_path).stdout)
    assert default["geometry"]["pixel_um"] == pytest.approx(0.11990407673860912)
    assert default["geometry"]["center_xyz_um"] == [0, 0, 0]
    assert default["geometry"]["analysis_side_um"] == 49
    assert default["config"]["scene"]["motion_span_um"] == [100, 100, 40]
    assert default["config"]["particle_intensity"] == {"distribution": "gaussian", "mean": 100000, "std": 1000}
    changed = cli(tmp_path, "--pixels", "192", "--fov-um", "23.04", "--pixel-um", ".12",
                  "--edge-margin-um", "1")
    assert changed.returncode == 0, changed.stderr
    data = json.loads(changed.stdout)
    assert data["geometry"]["analysis_side_um"] == pytest.approx(21.04)
    assert data["geometry"]["pixel_um"] == pytest.approx(.12)
    assert data["sample"] == default["sample"]
    assert data["config"]["scene"]["motion_span_um"] == [100, 100, 40]


@pytest.mark.parametrize("args", [
    ("--pixels", "0"), ("--fov-um", "nan"), ("--pixel-um", "0.12"),
    ("--edge-margin-um", "-0.1"), ("--edge-margin-um", "25"),
    ("--snr", "20"), ("--target-detected-density-um2", "1"),
])
def test_invalid_geometry_or_legacy_input_cannot_prepare_output(tmp_path, args):
    result = cli(tmp_path, *args, "--out", "invalid")
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("exposure,period,link,gap", [
    ("10", "10", 0.55594631, 0.87239436),
    ("50", "51.175", 1.25200136, 1.96992257),
])
def test_readonly_gate_budget_uses_period_and_exposure(tmp_path, exposure, period, link, gap):
    args = ["--exposure-ms", exposure, "--frame-interval-ms", period]
    result = cli(tmp_path, "--suggest-gates", *args)
    assert result.returncode == 0, result.stderr
    gates = json.loads(result.stdout)
    assert gates == json.loads(cli(tmp_path, *args).stdout)["tracking_gate_budget"]
    assert gates["auto_percentile"] == .99 and gates["assumed_xy_rmse_um"] == .029
    assert gates["frame_step"] == {"link_um": 1, "gap_um": 2}
    assert gates["link_um"] == pytest.approx(link)
    assert gates["gap_um"] == pytest.approx(gap)
    assert gates["source"] == {"link_um": "auto_exposure_average", "gap_um": "auto_exposure_average"}
    assert gates["validated"] is False
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name,other", [("link_um", "gap_um"), ("gap_um", "link_um")])
def test_manual_override_keeps_other_gate_and_detector_settings(tmp_path, name, other):
    path = tmp_path / "detector.json"
    path.write_text(json.dumps({"tracking": {"radius_um": 0.27, "threshold": 620, name: 1.2}}))
    args = ["--config", str(path)]
    prior = json.loads(cli(tmp_path, *args).stdout)
    flag = "--" + name.replace("_", "-")
    changed = json.loads(cli(tmp_path, *args, flag, "0.75").stdout)
    gates = changed["tracking_gate_budget"]
    assert prior["tracking_gate_budget"][name] == 1.2
    assert gates[name] == 0.75 and gates["source"][name] == "specified"
    assert gates[other] == prior["tracking_gate_budget"][other]
    assert gates["source"][other] == "auto_exposure_average"
    assert gates["automatic_um"] == prior["tracking_gate_budget"]["automatic_um"]
    assert changed["config"]["tracking"]["radius_um"] == 0.27
    assert changed["config"]["tracking"]["threshold"] == 620
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("tracking", [
    {"link_um": False}, {"gap_um": 0}, {"radius_um": -1}, {"threshold": float("inf")},
])
def test_invalid_tracking_never_publishes_configuration(tmp_path, tracking):
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"tracking": tracking}))
    result = cli(tmp_path, "--config", str(config), "--out", "invalid")
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("medium,temperature", [
    ("water", "-20"), ("water", "110"), ("cyclohexane", "7"), ("cyclohexane", "75"),
])
def test_viscosity_limits_are_inclusive(tmp_path, medium, temperature):
    result = cli(tmp_path, "--medium", medium, "--temperature-c", temperature)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["sample"]["viscosity_pa_s"] > 0


def test_nondefault_sample_roundtrip_preserves_input_and_automatic_gate(tmp_path):
    args = ["--motion-span-um", "90", "80", "40", "--concentration-um3", ".015",
            "--brightness-std", "2800", "--medium", "cyclohexane", "--link-um", ".81",
            "--edge-margin-um", "0", "--pixels", "500", "--pixel-um", ".1"]
    result = cli(tmp_path, *args, "--out", "test")
    assert result.returncode == 0, result.stderr
    config = tmp_path / "test" / "config.json"
    saved = json.loads(config.read_bytes())
    assert saved["tracking"]["gap_um"] is None
    data = json.loads(cli(tmp_path, "--config", str(config)).stdout)
    assert data["config"] == saved
    assert data["geometry"]["analysis_side_um"] == 50
    assert data["sample"]["expected_particles"] == 4320
    assert data["tracking_gate_budget"]["source"] == {"link_um": "specified", "gap_um": "auto_exposure_average"}


def test_motion_cli_roundtrip_with_no_camera_or_fiji(tmp_path):
    args = ["--frames", "4", "--motion-span-um", "5", "6", "7", "--concentration-um3", ".5"]
    suggestion = cli(tmp_path, "--suggest-out", *args)
    assert suggestion.returncode == 0 and not list(tmp_path.iterdir())
    destination = tmp_path / suggestion.stdout.strip()
    generate = cli(tmp_path, "--generate-motion", "--out", str(destination), *args)
    assert generate.returncode == 0, generate.stderr
    assert {p.name for p in destination.iterdir()} == {"config.json", "motion.h5"}
    path = destination / "motion.h5"
    saved = path.read_bytes()
    report = cli(tmp_path, "--inspect-motion", str(path))
    assert report.returncode == 0, report.stderr
    summary = json.loads(report.stdout)
    assert summary["verified_frames"] == 4
    assert summary["content_id"] == json.loads(generate.stdout)["content_id"]
    assert summary["statistics"]["expected_particles"] == 105
    assert len(summary["statistics"]["displacement_variance_um2"]) == 3
    query = ["--inspect-motion", str(path), "--frame", "0", "--particle-id", "0"]
    record = json.loads(cli(tmp_path, *query).stdout)
    assert record["verified_frames"] == 1
    assert record["frame"] == 0 and record["particle"]["id"] == 0
    assert len(record["particle"]["start_xyz_um"]) == len(record["particle"]["end_xyz_um"]) == 3
    assert cli(tmp_path, *query, "--seed", "35").returncode == 2
    assert cli(tmp_path, "--inspect-motion", str(path), "--frame", "4").returncode == 2
    assert cli(tmp_path, "--generate-motion", "--out", str(destination), *args).returncode == 2
    assert path.read_bytes() == saved


@pytest.mark.parametrize("args", [
    ["--generate-motion"], ["--frame", "0"], ["--particle-id", "1"],
    ["--generate-motion", "--preview", "--out", "bad"],
])
def test_motion_requires_explicit_unambiguous_action(tmp_path, args):
    result = cli(tmp_path, *args)
    assert result.returncode == 2 and not list(tmp_path.iterdir())


def test_exposure_check_uses_saved_brightness_and_motion_without_writing(tmp_path):
    generate = cli(tmp_path, "--generate-motion", "--out", "tiny", "--seed", "15", "--frames", "3",
                   "--motion-span-um", "4", "5", "6", "--concentration-um3", "0.3",
                   "--brightness-mean", "0", "--brightness-std", "1e-8")
    assert generate.returncode == 0, generate.stderr
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    args = ["--inspect-exposure", "tiny/motion.h5"]
    result = cli(tmp_path, *args)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["motion_id"] == json.loads(generate.stdout)["content_id"]
    assert report["frames"] == 3 and report["node_count"] == 0
    assert report["zero_node_records"] == report["records"] > 0
    assert report["mean_to_midpoint_rms_um"] == [0, 0, 0]
    assert report["seed"] == 15 and report["particle_intensity"]["std"] == 1e-8
    single = ["--frame", "0", "--particle-id", "0"]
    detail = json.loads(cli(tmp_path, *args, *single).stdout)
    p = detail["particle"]
    assert p["id"] == 0 and p["node_count"] == 0
    assert p["mean_xyz_um"] == [(a+b)/2 for a, b in zip(p["start_xyz_um"], p["end_xyz_um"], strict=True)]
    bright = json.loads(cli(tmp_path, *args, *single, "--brightness-mean", "100000").stdout)
    assert bright["particle"]["node_count"] > 0
    assert bright["particle"]["start_xyz_um"] == p["start_xyz_um"]
    assert bright["particle"]["mean_xyz_um"] != p["mean_xyz_um"]
    assert all(offset > 0 for offset in bright["mean_to_midpoint_rms_um"])
    assert cli(tmp_path, *args, "--exposure-ms", "50").returncode == 2
    assert cli(tmp_path, *args, "--out", "bad").returncode == 2
    assert cli(tmp_path, *args, "--particle-id", "0").returncode == 2
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_exposure_check_rejects_wrong_config_and_reports_empty_window(tmp_path):
    result = cli(tmp_path, "--generate-motion", "--out", "dark", "--concentration-um3", "0", "--frames", "2")
    assert result.returncode == 0, result.stderr
    args = ["--inspect-exposure", "dark/motion.h5"]
    summary = json.loads(cli(tmp_path, *args).stdout)
    assert summary["mean_to_midpoint_rms_um"] is None
    assert summary["mean_nodes_per_record"] is None and summary["records"] == 0
    assert cli(tmp_path, *args, "--frame", "0", "--particle-id", "0").returncode == 2
    mismatch = tmp_path / "other.json"
    saved = json.loads((tmp_path / "dark" / "config.json").read_bytes())
    saved["scene"]["seed"] += 1
    mismatch.write_text(json.dumps(saved))
    bad = cli(tmp_path, *args, "--config", str(mismatch))
    assert bad.returncode == 2 and "seed" in bad.stderr


def test_optics_cli_checks_coverage_and_reports_read_only_frame_budgets(tmp_path):
    from scipy.io import savemat

    name = "numericalPSF_GibsonLanni_680nm_NA149.mat"
    savemat(tmp_path / name, dict(z=[-1500, 1500], u=[0, 1], PfiniteR=[.5, .5],
                                 R_uz=[[0, 0], [500, 500]]))
    args = ["--frames", "2", "--motion-span-um", "6", "6", "4", "--concentration-um3", "1",
            "--fov-um", "4", "--brightness-mean", "3000"]
    generated = cli(tmp_path, "--generate-motion", "--out", "short", *args)
    assert generated.returncode == 0, generated.stderr
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    inspect = ["--inspect-optics", "short/motion.h5", "--psf-nm", "680", "--psf-dir", "."]
    result = cli(tmp_path, *inspect)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["motion_id"] == json.loads(generated.stdout)["content_id"]
    assert report["psf"]["na"] == 1.49 and report["psf"]["support_um"] == .5
    assert report["candidate"]["side_um"] == 5
    assert report["camera"]["pixel_um"] == 4 / 417
    assert [b["frame"] for b in report["budgets"]] == [0, 1]
    for b in report["budgets"]:
        assert b["nodes"] == b["ineligible_nodes"] + b["outside_z"] + b["rejected_radius"] + b["retained"]
        assert b["retained"] > 0 and b["ineligible_nodes"] > 0
    single = cli(tmp_path, *inspect, "--edge-margin-um", "0", "--frame", "1")
    assert json.loads(single.stdout)["budgets"] == report["budgets"][1:]
    bad = cli(tmp_path, *inspect, "--fov-um", "5.1")
    assert bad.returncode == 2 and "coverage" in bad.stderr
    for extra in (["--seed", "2"], ["--out", "bad"], ["--frame", "2"]):
        assert cli(tmp_path, *inspect, *extra).returncode == 2
    assert cli(tmp_path, "--psf-nm", "680").returncode == 2
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_measured_calibration_preview_and_optical_replay(tmp_path):
    import numpy as np
    import tifffile

    tifffile.imwrite(tmp_path / "cal.tif", np.ones((3, 5, 5)), photometric="minisblack")
    spec = dict(stack="cal.tif", center_xy=[2, 2], focus_index=1, index_base=0,
                z_order="ascending", dxy_um=.1, dz_um=.4)
    (tmp_path / "psf.json").write_text(json.dumps(spec))
    flags = ["--measured-psf", "psf.json"]
    preview = cli(tmp_path, "--inspect-psf", *flags)
    assert preview.returncode == 0, preview.stderr
    psf = json.loads(preview.stdout)
    assert psf["retention_mode"] == "assumed_one" and psf["crop_loss"] == [.48] * 3
    assert cli(tmp_path, "--inspect-psf", *flags, "--psf-nm", "584").returncode == 2
    assert cli(tmp_path, "--generate-motion", "--frames", "2", "--fov-um", "4",
               "--motion-span-um", "6", "6", "4", "--concentration-um3", "1", "--out", "a").returncode == 0
    report = json.loads(cli(tmp_path, "--inspect-optics", "a/motion.h5", *flags).stdout)
    assert report["psf"] == psf
    assert report["candidate"] == {"side_um": 4.4, "z_min_um": -.4, "z_max_um": .4}
    assert all(b["retained"] > 0 and b["rejected_radius"] == 0 for b in report["budgets"])


def test_camera_cli_ideal_counts_and_background_are_independent(tmp_path):
    from scipy.io import savemat

    savemat(tmp_path / "numericalPSF_GibsonLanni_584nm_NA14.mat",
            dict(z=[-1500, 1500], u=[0, 1], PfiniteR=[1, 1], R_uz=[[0, 0], [500, 500]]))
    (tmp_path / "ideal.json").write_text(json.dumps({"camera": dict(
        qe=1, em_gain=1, output_e_per_adu=1, bias_adu=0, read_noise_e=0, background_per_pixel_s=0,
        dark_e_per_pixel_s=0, cic_e_per_pixel_frame=0)}))
    result = cli(tmp_path, "--config", "ideal.json", "--generate-motion", "--out", "b",
                 "--motion-span-um", "6", "6", "4", "--fov-um", "4", "--pixels", "16",
                 "--concentration-um3", "1", "--frames", "1")
    assert result.returncode == 0, result.stderr
    flags = ["--inspect-camera", "b/motion.h5", "--psf-dir", ".", "--frame", "0"]
    result = cli(tmp_path, *flags)
    assert result.returncode == 0, result.stderr
    ideal = json.loads(result.stdout)["budgets"][0]
    bright = json.loads(cli(tmp_path, *flags, "--background-per-pixel-s", "5000").stdout)["budgets"][0]
    assert ideal["retained"] == ideal["in_frame"] + ideal["outside_xy"]
    assert ideal["in_frame"] == ideal["signal_e"] == ideal["image_sum_adu"] > 0
    assert bright["signal_e"] == ideal["signal_e"] and bright["image_sum_adu"] > ideal["image_sum_adu"]
    assert cli(tmp_path, *flags, "--out", "bad").returncode == 2


def test_cli_requires_explicit_movie_destination_and_verifies_delivery(tmp_path):
    from scipy.io import savemat

    savemat(tmp_path / "numericalPSF_GibsonLanni_680nm_NA149.mat",
            dict(z=[-1000, 1000], u=[0, 1], PfiniteR=[1, 1], R_uz=[[0, 0], [500, 500]]))
    generated = cli(tmp_path, "--generate-motion", "--out", "source", "--frames", "2",
                    "--concentration-um3", ".1", "--motion-span-um", "8", "8", "6",
                    "--pixels", "16", "--fov-um", "4")
    assert generated.returncode == 0, generated.stderr
    motion_id = json.loads(generated.stdout)["content_id"]
    flags = ["--replay", "source/motion.h5", "--motion-id", motion_id, "--psf-dir", ".",
             "--psf-nm", "680", "--background-per-pixel-s", "7"]
    preview = cli(tmp_path, *flags, "--suggest-out")
    assert preview.returncode == 0, preview.stderr
    out = tmp_path / preview.stdout.strip()
    assert not out.exists() and not out.parent.exists()
    for extra in ([], ["--seed", "1", "--out", str(out)], ["--frame", "0", "--out", str(out)],
                  ["--suggest-out", "--out", str(out)], ["--inspect-psf", "--out", str(out)]):
        assert cli(tmp_path, *flags, *extra).returncode == 2
        assert not out.exists()
    result = cli(tmp_path, *flags, "--out", str(out))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["motion_id"] == motion_id
    verify = cli(tmp_path, "--verify-movie", str(out))
    assert verify.returncode == 0, verify.stderr
    assert json.loads(verify.stdout)["frames"] == 2
    assert cli(tmp_path, *flags, "--out", str(out)).returncode == 2
    assert cli(tmp_path, "--verify-movie", str(out), "--out", "bad").returncode == 2
    assert not (tmp_path / "bad").exists()
