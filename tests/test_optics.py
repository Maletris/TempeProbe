from hashlib import sha256

import numpy as np
import pytest
from scipy.io import savemat

from simu_v2.archive import MotionArchive, write_motion
from simu_v2.controller import Experiment
from simu_v2.exposure import ExposureSampler
from simu_v2.model import Scene
from simu_v2.motion import MotionFrame
from simu_v2.optics import Optics
from simu_v2.psf import load_numerical
from simu_v2.streams import RandomStreams


def table(tmp_path, **changes):
    path = tmp_path / "numericalPSF_GibsonLanni_584nm_NA14.mat"
    values = dict(z=[-1000, 0, 2000], u=[0, .5, 1], PfiniteR=[0, .5, 1],
                  R_uz=[[0, 0, 0], [100, 200, 300], [500, 500, 500]])
    savemat(path, {**values, **changes})
    return path


def test_mat_adapter_converts_lengths_once_and_identifies_the_exact_bytes(tmp_path):
    path = table(tmp_path)
    psf = load_numerical(584, tmp_path)
    assert psf.source == str(path.resolve())
    assert psf.sha256 == sha256(path.read_bytes()).hexdigest()
    assert psf.support_um == .5
    np.testing.assert_array_equal(psf.z_um, [-1, 0, 2])
    np.testing.assert_array_equal(psf.radius_um[1], [.1, .2, .3])
    np.testing.assert_array_equal(psf.retention, [0, .5, 1])


@pytest.mark.parametrize("changes", [
    {"z": [0, 0, 1]}, {"z": [1, 0, -1]}, {"z": [0, np.inf, 2]},
    {"u": [0, .4, .9]}, {"u": [0, 1, 1]}, {"u": [0, np.nan, 1]},
    {"PfiniteR": [-.1, 0, 1]}, {"PfiniteR": [0, .5, 1.1]}, {"PfiniteR": [0, 1]},
    {"R_uz": np.ones((4, 3))}, {"R_uz": np.zeros((3, 3))},
    {"R_uz": -np.ones((3, 3))}, {"R_uz": np.eye(3)}, {"units": "um"},
])
def test_reject_bad_numerical_tables(tmp_path, changes):
    table(tmp_path, **changes)
    with pytest.raises(ValueError):
        load_numerical(584, tmp_path)


def test_missing_or_incomplete_table_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match="584nm"):
        load_numerical(584, tmp_path)
    savemat(table(tmp_path), {"z": [0, 1]})
    with pytest.raises(ValueError, match="R_uz"):
        load_numerical(584, tmp_path)
    table(tmp_path).write_bytes(b"")
    with pytest.raises(ValueError, match="Invalid PSF MAT file .*584nm"):
        load_numerical(584, tmp_path)


def test_complete_endpoint_eligibility_and_asymmetric_z_coverage(tmp_path):
    table(tmp_path)
    optics = Optics.from_scene(Scene(fov_um=4, pixels=32), load_numerical(584, tmp_path))
    assert optics.camera.pixel_um == .125
    assert optics.region.side_um == 5
    inside, outside = [0, 0, 0], [0, 0, 2.1]
    start = np.array([inside, inside, outside, outside, [0, 0, 3], [-2.5, -2.5, -1],
                      [0, 2.5, 0], [2.5, 0, 0], [0, 0, 2], [-3, 0, 0]])
    end = np.array([inside, outside, inside, outside, [3, 0, 0], outside,
                    outside, outside, outside, [3, 0, 0]])
    frame = MotionFrame(0, 0, .01, np.arange(len(start)), start, end)
    assert optics.region.eligible(frame).tolist() == [
        True, True, True, False, False, True, False, False, True, False,
    ]
    optics.region.check_coverage((5, 5, 4.001))
    for span in ((4.999, 5, 5), (5, 4.999, 5), (5, 5, 3.999), (5, 5, 4)):
        with pytest.raises(ValueError, match="coverage"):
            optics.region.check_coverage(span)
    table(tmp_path, z=[-2000, 0, 1000])
    other = Optics.from_scene(Scene(fov_um=4), load_numerical(584, tmp_path))
    other.region.check_coverage((5, 5, 4))  # negative boundary is included


def test_z_cutoff_interpolation_and_unscreened_event_index(tmp_path):
    table(tmp_path, PfiniteR=[1, 1, 1])
    optics = Optics.from_scene(Scene(), load_numerical(584, tmp_path))
    xyz = np.array([[0., 0, -1.001], [0, 0, -1], [0, 0, 2], [0, 0, 2.001],
                    [40, 0, 1], [0, 0, 1]])
    rng = RandomStreams(71)
    all_events = optics.propagate(xyz, rng, frame=2, particle_id=13)
    assert (all_events.outside_z, all_events.rejected_radius) == (2, 0)
    assert all_events.xy_um.shape == (4, 2)
    assert all_events.xy_um[2, 0] > 39.5  # do not crop before the camera
    tail = optics.propagate(xyz[4:], rng, frame=2, particle_id=13, first_event=4)
    np.testing.assert_array_equal(tail.xy_um, all_events.xy_um[2:])
    xyz[:4, 2] = 0
    changed = optics.propagate(xyz, rng, frame=2, particle_id=13)
    np.testing.assert_array_equal(changed.xy_um[4:], tail.xy_um)
    table(tmp_path, PfiniteR=[0, 0, 0])
    dark = Optics.from_scene(Scene(), load_numerical(584, tmp_path))
    assert dark.propagate(xyz, rng, frame=2, particle_id=13).rejected_radius == 6


@pytest.mark.parametrize("nm,support,p,quantiles,reversals", [
    (584, 5.12, .50476963, [1.267845, 3.140126, 4.668833], 52),
    (680, 2.495, .17291112, [.715619, 1.703688, 2.331742], 3),
])
def test_original_tables_at_last_layer(nm, support, p, quantiles, reversals):
    try:
        psf = load_numerical(nm)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    optics = Optics.from_scene(Scene(), psf)
    assert psf.support_um == support and psf.radial_reversals == reversals
    assert optics.region.side_um == 50 + 2 * support
    assert (optics.region.z_min_um, optics.region.z_max_um) == (-6.35, 6.35)
    # Independent reference quantiles in um from the original last MAT column.
    # Six binomial standard errors for retention, six for each CDF ordinate and angle.
    n = 120_000
    xyz = np.tile([0., 0., 6.35], (n, 1))
    result = optics.propagate(xyz, RandomStreams(731), frame=0, particle_id=1)
    m = len(result.xy_um)
    assert result.outside_z == 0 and m + result.rejected_radius == n
    assert abs(m / n - p) < 6 * np.sqrt(p * (1 - p) / n)
    radius = np.linalg.norm(result.xy_um, axis=1)
    assert radius.max() <= support
    for q, reference in zip([.1, .5, .9], quantiles, strict=True):
        assert abs(np.mean(radius <= reference) - q) < 6 * np.sqrt(q * (1 - q) / m)
    angles = np.arctan2(result.xy_um[:, 1], result.xy_um[:, 0])
    bins = np.histogram(angles, bins=16, range=(-np.pi, np.pi))[0]
    assert max(abs(bins - m / 16)) < 6 * np.sqrt(m * 15 / 256)


def test_between_planes_retention_and_conditional_median(tmp_path):
    table(tmp_path)
    optics = Optics.from_scene(Scene(), load_numerical(584, tmp_path))
    xyz = np.tile([0., 0., 1.], (40_000, 1))
    sample = optics.propagate(xyz, RandomStreams(732), frame=0, particle_id=1)
    radii = np.linalg.norm(sample.xy_um, axis=1)
    assert len(radii) / len(xyz) == pytest.approx(.75, abs=.015)
    assert np.median(radii) == pytest.approx(.25, abs=.01)
    assert radii.max() <= .5


def test_archived_crossings_preserve_means_and_balance_all_events(tmp_path):
    table(tmp_path, PfiniteR=[1, 1, 1])
    exp = Experiment(Scene(frame_count=1, fov_um=4, motion_span_um=(10, 10, 10)))
    path = tmp_path / "motion.h5"
    # 7 crosses the image but has no eligible endpoint; 8 leaves after starting
    # inside; 9 emits just outside the sensor and some of its photons enter.
    start = np.array([[-3., 0, 0], [0, 0, 0], [2.01, 0, 0], [0, 0, 3]])
    end = np.array([[3., 0, 0], [4, 0, 0], [2.01, 0, 0], [0, 0, 0]])
    frame = MotionFrame(0, 0, .01, np.arange(7, 11), start, end)
    write_motion(path, exp.scene, exp.sample, [frame])
    with MotionArchive(path) as archive:
        sampler = ExposureSampler.from_archive(archive, exp.brightness)
        motion = archive[0]
        baseline = sampler.means(motion)
        optics = Optics.from_scene(exp.scene, load_numerical(584, tmp_path))
        received = {}
        means, budget = optics.expose(motion, sampler, consume=received.__setitem__)
        np.testing.assert_array_equal(means.mean_xyz_um, baseline.mean_xyz_um)
        assert set(received) == {8, 9, 10}
        assert abs(means.mean_xyz_um[0, 0]) < 2
        assert len(received[8]) == means.counts[1] and np.any(received[8][:, 0] > 3)
        assert np.any(received[9][:, 0] < 2)
        assert budget.outside_z > 0 and budget.rejected_radius == 0
        assert budget.ineligible_nodes == means.counts[0]
        assert budget.retained == sum(map(len, received.values()))
        assert budget.nodes == budget.ineligible_nodes + budget.outside_z + budget.retained
        assert budget.eligible_particles == 3 and budget.particles == 4
        table(tmp_path, PfiniteR=[0, 0, 0])
        other = Optics.from_scene(exp.scene, load_numerical(584, tmp_path))
        changed, dark = other.expose(motion, sampler)
        np.testing.assert_array_equal(changed.mean_xyz_um, baseline.mean_xyz_um)
        assert dark.retained == 0 and dark.rejected_radius == budget.retained
