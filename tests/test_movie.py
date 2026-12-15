from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np
import pytest
from scipy.io import savemat
import tifffile

from simu_v2.archive import MotionArchive
from simu_v2.controller import Experiment, replay_movie
from simu_v2.exposure import ExposureSampler
from simu_v2.model import Scene
from simu_v2.movie import verify_movie, write_movie


@pytest.fixture
def source(tmp_path):
    exp = Experiment(Scene(seed=731, frame_count=3, exposure_s=.01, frame_interval_s=.012,
                           fov_um=4, pixels=32, motion_span_um=(8, 8, 6), fixed_concentration_um3=.3))
    exp.generate_motion(tmp_path / "motion")
    savemat(tmp_path / "numericalPSF_GibsonLanni_584nm_NA14.mat",
            dict(z=[-1500, 1500], u=[0, .5, 1], PfiniteR=[.7, 1], R_uz=[[0, 0], [200, 100], [500, 500]]))
    tifffile.imwrite(tmp_path / "bead.tif", np.ones((61, 5, 5)), photometric="minisblack")
    (tmp_path / "cal.json").write_text(json.dumps(dict(
        stack="bead.tif", dxy_um=.1, dz_um=.05, center_xy=[3, 3], focus_index=31,
        index_base=1, z_order="ascending")))
    return tmp_path / "motion" / "motion.h5"


def test_movie_is_paired_with_all_archived_rows_and_calibrated_time_stack(source, tmp_path):
    out = tmp_path / "first"
    before = sha256(source.read_bytes()).hexdigest()
    report = replay_movie(source, out, psf_dir=tmp_path)
    assert {p.name for p in out.iterdir()} == {"config.json", "movie.tif", "exposure.h5"}
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["state"] == "complete" and report["movie_id"] == config["movie_id"]
    assert config["config"]["random_streams"]["version"] == 1 and config["config"]["scene"]["seed"] == 731
    assert config["metrics"]["peak_rss_bytes"] > 0 and config["metrics"]["elapsed_s"] > 0
    assert config["psf"]["kind"] == "numerical" and len(config["psf"]["sha256"]) == 64
    assert sum(b["in_frame"] for b in config["budgets"]) > 0
    with tifffile.TiffFile(out / "movie.tif") as tif:
        assert tif.is_imagej and tif.series[0].axes == "TYX" and tif.series[0].shape == (3, 32, 32)
        assert tif.series[0].dtype == np.uint16
        assert tif.imagej_metadata["finterval"] == .012 and tif.imagej_metadata["exposure_s"] == .01
        assert tif.imagej_metadata["unit"] == "um"
        assert tif.pages[0].tags["XResolution"].value == (8, 1)
    with MotionArchive(source) as archive, h5py.File(out / "exposure.h5") as means:
        assert config["motion_id"] == archive.content_id == means.attrs["motion_id"]
        assert config["movie_id"] == means.attrs["movie_id"]
        assert set(means) == {"offsets", "particle_id", "mean_xyz_um"}
        assert means["mean_xyz_um"].dtype == np.float32 and means["particle_id"].dtype == np.int64
        sampler = ExposureSampler.from_archive(archive, Experiment.load(source.with_name("config.json")).brightness)
        for i, record in enumerate(archive):
            a, b = means["offsets"][i:i + 2]
            np.testing.assert_array_equal(means["particle_id"][a:b], record.ids)
            expected = sampler.means(record).mean_xyz_um.astype(np.float32)
            np.testing.assert_array_equal(means["mean_xyz_um"][a:b], expected)
    assert sha256(source.read_bytes()).hexdigest() == before
    assert verify_movie(out)["frames"] == 3


def test_replays_share_endpoints_not_movie_products(source, tmp_path):
    original = source.read_bytes()
    manifests, stacks, averages = {}, {}, {}
    for name, options in [
        ("base", {}), ("copy", {}), ("margin", {"edge_margin_um": 0}),
        ("background", {"background_per_pixel_s": 6000}),
        ("brightness", {"brightness_mean": 25_000}), ("measured", {"measured_psf": tmp_path / "cal.json"}),
    ]:
        out = tmp_path / name
        if "measured_psf" not in options:
            options["psf_dir"] = tmp_path
        replay_movie(source, out, **options)
        assert verify_movie(out, source)["frames"] == 3
        manifests[name] = json.loads((out / "config.json").read_text())
        stacks[name] = tifffile.imread(out / "movie.tif")
        with h5py.File(out / "exposure.h5") as f:
            averages[name] = f["mean_xyz_um"][:]
    assert source.read_bytes() == original
    assert manifests["base"]["movie_id"] == manifests["copy"]["movie_id"]
    assert manifests["base"]["budgets"] == manifests["copy"]["budgets"]
    assert manifests["measured"]["psf"]["retention_mode"] == "assumed_one"
    for name in ("copy", "margin", "background", "measured"):
        np.testing.assert_array_equal(averages["base"], averages[name])
    for name in ("copy", "margin"):
        np.testing.assert_array_equal(stacks["base"], stacks[name])
        assert (tmp_path / "base/movie.tif").read_bytes() == (tmp_path / name / "movie.tif").read_bytes()
    assert not np.array_equal(averages["base"], averages["brightness"])
    for name in ("background", "brightness", "measured"):
        assert not np.array_equal(stacks["base"], stacks[name])
    for a, b in zip(manifests["base"]["budgets"], manifests["background"]["budgets"], strict=True):
        assert a["signal_e"] == b["signal_e"] and a["in_frame"] == b["in_frame"]
    shutil.copyfile(tmp_path / "measured/exposure.h5", tmp_path / "copy/exposure.h5")
    with pytest.raises(ValueError, match="checksum"):
        verify_movie(tmp_path / "copy")
    assert verify_movie(tmp_path / "base")["frames"] == 3


def test_reject_incompatible_or_corrupt_motion_before_publication(source, tmp_path):
    out = tmp_path / "bad"
    for options, error in [
        ({"motion_id": "0" * 64}, "motion_id"), ({"fov_um": 8}, "coverage"),
        ({"pixel_um": .2}, "pixel_um"),
    ]:
        with pytest.raises(ValueError, match=error):
            replay_movie(source, out, psf_dir=tmp_path, **options)
        assert not out.exists()
    config = json.loads(source.with_name("config.json").read_text())
    for key, value in [("temperature_c", 26), ("frame_count", 2), ("frame_interval_s", .013),
                       ("seed", 22), ("exposure_s", .005), ("diameter_nm", 300)]:
        changed = tmp_path / "other.json"
        changed.write_text(json.dumps({**config, "scene": {**config["scene"], key: value}}))
        with pytest.raises(ValueError, match=key):
            replay_movie(source, out, psf_dir=tmp_path, config=changed)
        assert not out.exists()
    with pytest.raises(ValueError, match="NPZ"):
        replay_movie(tmp_path / "legacy.npz", out)
    with h5py.File(source, "r+") as h:
        h["end_xyz"][-1, 0] = 99
    with pytest.raises(ValueError, match="checksum"):
        replay_movie(source, out, psf_dir=tmp_path)
    assert not out.exists()


def test_interruption_after_one_frame_and_refusal_to_overwrite(source, tmp_path):
    from simu_v2.imaging import capture
    from simu_v2.optics import Optics
    from simu_v2.psf import load_numerical

    exp = Experiment.load(source.with_name("config.json"))
    out = tmp_path / "interrupted"
    with MotionArchive(source) as archive:
        sampler = ExposureSampler.from_archive(archive, exp.brightness)
        optics = Optics.from_scene(exp.scene, load_numerical(584, tmp_path))

        def interrupted():
            yield capture(archive[0], sampler, optics, exp.camera)
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            write_movie(out, exp.scene, {"motion_id": archive.content_id}, interrupted())
    assert not out.exists() and not list(tmp_path.glob(".replay-*"))
    replay_movie(source, out, psf_dir=tmp_path)
    check = verify_movie(out)
    with pytest.raises(FileExistsError):
        replay_movie(source, out, psf_dir=tmp_path)
    assert verify_movie(out) == check


def test_movie_config_reuses_calibration_and_pins_motion_and_stack(source, tmp_path):
    out = tmp_path / "one"
    replay_movie(source, out, measured_psf=tmp_path / "cal.json", brightness_mean=17000)
    recipe = out / "config.json"
    again = replay_movie(source, tmp_path / "two", config=recipe)
    assert again["movie_id"] == verify_movie(out)["movie_id"]
    with pytest.raises(ValueError, match="psf-dir"):
        replay_movie(source, tmp_path / "bad", config=recipe, psf_dir=tmp_path)
    other = Experiment(Scene(seed=2, frame_count=1, fixed_concentration_um3=0))
    other.generate_motion(tmp_path / "other")
    with pytest.raises(ValueError, match="motion_id"):
        replay_movie(tmp_path / "other/motion.h5", tmp_path / "bad", config=recipe)
    tifffile.imwrite(tmp_path / "bead.tif", np.full((61, 5, 5), 2.), photometric="minisblack")
    with pytest.raises(ValueError, match="PSF"):
        replay_movie(source, tmp_path / "bad", config=recipe)
    assert not (tmp_path / "bad").exists()


def test_changed_budget_or_tiff_cannot_pass_verification(source, tmp_path):
    out = tmp_path / "result"
    replay_movie(source, out, psf_dir=tmp_path)
    path = out / "config.json"
    original = path.read_bytes()
    manifest = json.loads(original)
    manifest["budgets"][0]["in_frame"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        verify_movie(out)
    path.write_bytes(original)
    with (out / "movie.tif").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="movie.tif"):
        verify_movie(out)


def test_single_frame_no_particles_and_no_companion_config(tmp_path):
    source = tmp_path / "standalone.h5"
    exp = Experiment(Scene(frame_count=1, fixed_concentration_um3=0, seed=21, pixels=16))
    exp.generate_motion(tmp_path / "empty")
    shutil.copyfile(tmp_path / "empty/motion.h5", source)
    savemat(tmp_path / "numericalPSF_GibsonLanni_584nm_NA14.mat",
            dict(z=[-1000, 1000], u=[0, 1], PfiniteR=[1, 1], R_uz=[[0, 0], [500, 500]]))
    out = tmp_path / "dark"
    replay_movie(source, out, psf_dir=tmp_path, pixels=16)
    assert verify_movie(out)["frames"] == 1
    with h5py.File(out / "exposure.h5") as means:
        assert means["mean_xyz_um"].shape == (0, 3)
        assert means["offsets"][:].tolist() == [0, 0]
    assert tifffile.imread(out / "movie.tif").std() > 0


def test_real_fiji_reads_time_axis_and_scale(source, tmp_path):
    fiji = Path(os.environ.get("FIJI_ROOT", "D:/App/fiji-win64/Fiji.app"))
    java = list(fiji.glob("java/*/*/jre/bin/java.exe"))
    if not java:
        pytest.skip("Fiji with bundled Java unavailable")
    out = tmp_path / "fiji"
    replay_movie(source, out, measured_psf=tmp_path / "cal.json")
    script = (
        "import sys; from ij import IJ; im=IJ.openImage(sys.argv[1]); c=im.getCalibration(); "
        "print('FIJI_READ', IJ.getVersion(), im.getBitDepth(), im.getNFrames(), im.getNSlices(), "
        "c.pixelWidth, c.pixelHeight, c.frameInterval, c.getUnit()); "
        "assert im.getBitDepth()==16 and im.getNFrames()==3 and im.getNSlices()==1; "
        "assert abs(c.pixelWidth-.125)<1e-7 and abs(c.pixelHeight-.125)<1e-7; "
        "assert abs(c.frameInterval-.012)<1e-9 and c.getUnit() in ('um',u'\\xb5m')"
    )
    result = subprocess.run([str(java[0]), "-Djava.awt.headless=true", "-Dpython.cachedir.skip=true",
                             "-cp", str(fiji / "jars/*"), "org.python.util.jython", "-c", script,
                             str(out / "movie.tif")], capture_output=True, timeout=60)
    print(result.stdout)
    assert result.returncode == 0 and b"FIJI_READ" in result.stdout, result.stderr
