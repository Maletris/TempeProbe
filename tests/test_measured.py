import json
from hashlib import sha256

import numpy as np
import pytest
import tifffile

from simu_v2.measured import load_measured
from simu_v2.model import Scene
from simu_v2.optics import Optics
from simu_v2.streams import RandomStreams


def calibration(folder, stack=None, **overrides):
    if stack is None:
        stack = np.full((3, 5, 5), 10., dtype=float)
        stack[:, 2, 2] += [1, 2, 3]
        stack[:, 2, 3] += [3, 2, 1]
        stack[:, 0, 0] += 4
        stack[:, 4, 4] = 8
    tifffile.imwrite(folder / "raw.tif", stack, photometric="minisblack")
    source = dict(stack="raw.tif", dxy_um=.1, dz_um=.05, z_order="ascending",
                  center_xy=[3, 3], focus_index=1, index_base=1, background_adu=10)
    path = folder / "calibration.json"
    path.write_text(json.dumps({**source, **overrides}), encoding="utf-8")
    return path


def test_energy_is_not_weighted_again_by_circumference(tmp_path):
    psf, info = load_measured(calibration(tmp_path))
    np.testing.assert_allclose(psf.z_um, [0, .05, .10])
    assert psf.sha256 == sha256((tmp_path / "raw.tif").read_bytes()).hexdigest()
    assert psf.support_um == .2 and psf.radial_reversals == 0
    assert info["retention_mode"] == "assumed_one"
    assert info["crop_loss"] == [.5, .5, .5]
    assert info["kept_energy_adu"] == [4, 4, 4]
    np.testing.assert_array_equal(psf.retention, [1, 1, 1])
    xyz = np.zeros((40_000, 3))
    result = Optics.from_scene(Scene(), psf).propagate(xyz, RandomStreams(731), frame=0, particle_id=0)
    radii = np.linalg.norm(result.xy_um, axis=1)
    assert np.mean(radii < .05) == pytest.approx(.25, abs=.015)
    assert radii.max() <= .1000001


def test_descending_stack_and_retention_follow_original_plane_order(tmp_path):
    psf, info = load_measured(calibration(tmp_path, center_xy=[2, 2], focus_index=0,
                                         index_base=0, z_order="descending", retention=[1, .5, 0]))
    np.testing.assert_allclose(psf.z_um, [-.1, -.05, 0])
    np.testing.assert_array_equal(psf.retention, [0, .5, 1])
    assert info["retention_mode"] == "calibrated"
    np.testing.assert_allclose(psf.radii(np.full(3, .6), np.array([-.1, -.075, -.05])), [0, .05, .1])
    xyz = np.zeros((20_000, 3))
    xyz[:, 2] = -.025
    xyz[:4, 2] = [-.11, -.1, 0, .001]
    result = Optics.from_scene(Scene(), psf).propagate(xyz, RandomStreams(1), frame=1, particle_id=0)
    assert result.outside_z == 2
    assert len(result.xy_um) / len(xyz) == pytest.approx(.75, abs=.02)
    assert np.max(np.linalg.norm(result.xy_um, axis=1)) <= psf.support_um


def test_61_plane_focus_and_boundaries(tmp_path):
    path = calibration(tmp_path, np.full((61, 5, 5), 11), focus_index=31)
    psf, _ = load_measured(path)
    assert psf.z_um[[0, 30, 60]].tolist() == [-1.5, 0, 1.5]
    xyz = np.array([[0., 0, z] for z in [-1.501, -1.5, 1.5, 1.501]])
    hits = Optics.from_scene(Scene(), psf).propagate(xyz, RandomStreams(2), frame=1, particle_id=3)
    assert hits.outside_z == len(hits.xy_um) == 2


@pytest.mark.parametrize("changes", [
    {"center_xy": [0, 3]}, {"center_xy": [1, 3]}, {"center_xy": [3, 6]},
    {"index_base": 2}, {"focus_index": 1.5}, {"focus_index": 4}, {"z_order": "unknown"},
    {"dxy_um": 0}, {"dz_um": None}, {"dz_um": np.inf}, {"retention": [.1, .5]},
    {"retention": [0, -1, 2]}, {"retention": [0, np.nan, 1]}, {"background_adu": 99},
])
def test_invalid_stack_calibration_is_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        load_measured(calibration(tmp_path, **changes))


@pytest.mark.parametrize("value", [np.nan, 0])
def test_bad_plane_is_rejected_even_if_other_planes_have_signal(tmp_path, value):
    data = np.full((3, 5, 5), 11.)
    data[1] = value
    with pytest.raises(ValueError):
        load_measured(calibration(tmp_path, data))


def test_embedded_imagej_and_ome_scales_must_agree_with_external_calibration(tmp_path):
    path = calibration(tmp_path)
    data = np.full((3, 5, 5), 11, dtype=np.uint16)
    for spacing, resolution in ((.5, (10, 10)), (.05, (10, 20)), (.05, (10, 10))):
        tifffile.imwrite(tmp_path / "raw.tif", data, imagej=True, resolution=resolution,
                         metadata={"axes": "ZYX", "unit": "um", "spacing": spacing})
        if spacing == .05 and resolution == (10, 10):
            assert load_measured(path)[0].support_um == .2
        else:
            with pytest.raises(ValueError, match="scale"):
                load_measured(path)
    for step in (50, 500):
        tifffile.imwrite(tmp_path / "raw.tif", data, ome=True, photometric="minisblack",
                         metadata={"axes": "ZYX", "PhysicalSizeZ": step, "PhysicalSizeZUnit": "nm"})
        if step == 50:
            assert load_measured(path)[0].z_um[-1] == .1
        else:
            with pytest.raises(ValueError, match="scale"):
                load_measured(path)


def test_duplicate_calibration_fields_rejected(tmp_path):
    path = calibration(tmp_path)
    path.write_text('{"dz_um": 0.5,' + path.read_text()[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        load_measured(path)
