import json
import os
from pathlib import Path

import numpy as np
import pytest

from simu_v2.controller import Experiment, replay_movie
from simu_v2.generator import GeneratorSettings, radial_table
from simu_v2.model import Scene
from simu_v2.movie import verify_movie
from simu_v2.optics import Optics
from simu_v2.psf import load_psf
from simu_v2.runner import RunPlan
from simu_v2.streams import RandomStreams


ROOT = Path(__file__).resolve().parents[1]
FIJI = Path(os.environ.get("FIJI_ROOT", "D:/App/fiji-win64/Fiji.app"))
requires_fiji = pytest.mark.skipif(
    not (FIJI / "plugins/PSF_Generator.jar").is_file(), reason="PSFGenerator plugin not installed",
)
SMALL = dict(wavelength_nm=611, na=1.3, size_xy=65, size_z=11, dxy_nm=40, dz_nm=100)


def test_default_template_selects_a_generator_not_a_file():
    psf = json.loads((ROOT / "configs/default.json").read_bytes())["psf"]
    assert psf["model"] == "Gibson-Lanni"
    assert "directory" not in psf and "na" in psf


def test_finite_disk_probability_and_radius_are_separate():
    c = GeneratorSettings(size_xy=5, size_z=5, dxy_nm=100, dz_nm=200)
    # Nine units inside the first two shells, four at the outer radius.
    stack = np.ones((5, 5, 5), dtype=np.float32)
    stack[0] *= .25
    stack[1] *= .5
    stack[:, 0, 0] = 1000  # outside the disk; never available to the sampler
    psf = radial_table(stack, c, "synthetic")
    np.testing.assert_array_equal(psf.retention, [.25, .5, 1, 1, 1])
    np.testing.assert_array_equal(psf.radius_um[:, 0], psf.radius_um[:, 2])
    assert psf.support_um == .2 and psf.radial_reversals == 0
    xyz = np.tile([0., 0., -.2], (120_000, 1))
    hits = Optics.from_scene(Scene(), psf).propagate(xyz, RandomStreams(731), frame=0, particle_id=1)
    assert len(hits.xy_um) / len(xyz) == pytest.approx(.5, abs=.006)
    radii = np.linalg.norm(hits.xy_um, axis=1)
    assert np.mean(radii < .1 * np.sqrt(3)) == pytest.approx(9 / 13, abs=.012)
    assert np.max(radii) <= .2


def test_missing_generator_does_not_silently_choose_other_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("FIJI_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="PSFGenerator"):
        load_psf()


@requires_fiji
def test_real_plugin_models_and_conditional_sampling(tmp_path, monkeypatch):
    monkeypatch.setenv("SMEAGOL_ROOT", str(tmp_path / "not-installed"))
    digests = set()
    for model, code in [("Gibson-Lanni", "GL"), ("Born-Wolf", "BW"), ("Richards-Wolf", "RW")]:
        psf, info = load_psf(generator={**SMALL, "model": model})
        assert info["kind"] == "psfgenerator" and info["plugin_model"] == code
        assert info["wavelength_nm"] == 611 and info["na"] == 1.3
        assert info["radial_reversals"] == 0
        assert psf.support_um == 1.28
        assert psf.z_um[[0, 5, -1]].tolist() == [-.5, 0, .5]
        assert np.all((psf.retention > 0) & (psf.retention <= 1))
        assert psf.retention.max() == 1
        assert psf.radius_um[2048, 5] < psf.radius_um[2048, -1]
        digests.add(psf.sha256)
        # Independent retention, radial quantiles and azimuth, 120k events at +0.5 um.
        optics = Optics.from_scene(Scene(), psf)
        n = 120_000
        xyz = np.tile([0., 0., .5], (n, 1))
        hits = optics.propagate(xyz, RandomStreams(731), frame=0, particle_id=1)
        m = len(hits.xy_um)
        assert hits.outside_z == 0 and hits.rejected_radius + m == n
        assert m / n == pytest.approx(psf.retention[-1], abs=.006)
        radius = np.linalg.norm(hits.xy_um, axis=1)
        assert radius.max() <= psf.support_um + 1e-12
        np.testing.assert_allclose(np.quantile(radius, [.1, .5, .9]),
                                   info["radius_p10_p50_p90_um"][-1], atol=.015)
        angles = np.arctan2(hits.xy_um[:, 1], hits.xy_um[:, 0])
        bins = np.histogram(angles, bins=16, range=(-np.pi, np.pi))[0]
        assert max(abs(bins - m / 16)) < 6 * np.sqrt(m * 15 / 256)
    assert len(digests) == 3


@requires_fiji
def test_launcher_and_manifest_replay_use_same_generated_psf(tmp_path):
    settings = Experiment(Scene(frame_count=2, motion_span_um=(8, 8, 6), fov_um=4,
                                pixels=16, fixed_concentration_um3=.2)).settings()
    settings.update(mode="simulate", psf={**SMALL, "model": "RW"})
    path = tmp_path / "test.json"
    path.write_text(json.dumps(settings))
    plan = RunPlan.load(path, tmp_path / "runs")
    plan.execute()
    first = verify_movie(plan.movie)
    recipe = plan.movie / "config.json"
    assert json.loads(recipe.read_bytes())["psf"]["plugin_model"] == "RW"
    second = replay_movie(plan.motion, tmp_path / "repeat", config=recipe)
    assert first["movie_id"] == second["movie_id"]
    assert (plan.movie / "movie.tif").read_bytes() == (tmp_path / "repeat/movie.tif").read_bytes()


@pytest.mark.parametrize("changes", [
    {"model": "unknown"}, {"na": 1.8}, {"size_xy": 32}, {"size_z": 6},
    {"wavelength_nm": 0}, {"dz_nm": np.nan}, {"dxy_nm": -1}, {"immersion_ri": 0},
])
def test_invalid_generator_inputs_never_fall_back_to_tables(changes):
    with pytest.raises(ValueError):
        load_psf(generator={**SMALL, **changes})
