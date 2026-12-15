import gc
from dataclasses import replace
from hashlib import sha256
import weakref

import numpy as np
import pytest

from simu_v2.archive import MotionArchive, write_motion
from simu_v2.controller import Experiment, inspect_exposure
from simu_v2.exposure import ExposureSampler, bridge_positions, time_average
from simu_v2.model import Scene
from simu_v2.motion import MotionFrame
from simu_v2.sample import Brightness
from simu_v2.streams import RandomStreams


def test_irregular_average_uses_both_ends_and_all_intervals():
    times = np.array([0, .002, .01])
    xyz = np.array([[0., 1., 2.], [2., 1., 4.], [0., 1., 10.]])
    np.testing.assert_allclose(time_average(times, xyz), [1, 1, 6.2])
    np.testing.assert_array_equal(time_average(times[::2], xyz[::2]), [0, 1, 6])
    with pytest.raises(ValueError):
        time_average(times[::-1], xyz)


def test_joint_bridge_has_conditional_variance_and_time_correlation():
    # D=2, T=1: at t=.25 and .5 the covariance is .5, variances .75 and 1.
    # 12,000 paths: allow >4 standard errors for both means and covariances.
    rng = np.random.default_rng(731)
    times = np.array([0., .25, .5, 1.])
    a, b = np.array([1., 2., 3.]), np.array([5., -2., 3.])
    paths = np.stack([bridge_positions(a, b, times, 2, rng) for _ in range(12_000)])
    assert np.all(paths[:, 0] == a) and np.all(paths[:, -1] == b)
    np.testing.assert_allclose(paths.mean(axis=0)[1:3], [[2, 1, 3], [3, 0, 3]], atol=.045)
    for axis in range(3):
        cov = np.cov(paths[:, 1:3, axis].T)
        np.testing.assert_allclose(cov, [[.75, .5], [.5, 1]], atol=.065)
    np.testing.assert_allclose(np.corrcoef(paths[:, 2].T), np.eye(3), atol=.045)


def test_coincident_nodes_and_zero_diffusion():
    rng = np.random.default_rng(1)
    a = np.array([2., 1., 3.])
    t = np.array([0., .001, .001, .003])
    xyz = bridge_positions(a, a, t, 2, rng)
    np.testing.assert_array_equal(xyz[1], xyz[2])
    assert np.all(bridge_positions(a, a, t, 0, rng) == a)
    with pytest.raises(ValueError):
        bridge_positions(a, a, t[::-1], 1, rng)


def frame(ids, index=2):
    # XYZ are deliberately independent of row order and outside many camera fields.
    start = np.tile([40., 35., -15.], (len(ids), 1))
    return MotionFrame(index, index * .1, index * .1 + .01, np.array(ids, dtype=np.int64), start, start + .2)


def test_brightness_is_truncated_not_rescaled_and_survives_reentry():
    sampler = ExposureSampler(RandomStreams(17), Brightness(mean=0, std=1000), .01, 2.)
    rates = np.array([sampler.rate(i) for i in range(6000)])
    assert rates.min() >= 0
    assert rates.mean() == pytest.approx(797.885, abs=40)
    assert rates.std() == pytest.approx(602.81, abs=35)
    a = next(sampler.events(frame([17])))
    b = next(sampler.events(frame([17], index=100)))
    assert a.rate_per_s == b.rate_per_s == rates[17]


def test_event_stream_is_stable_by_id_across_reordering_selection_and_chunks():
    sampler = ExposureSampler(RandomStreams(71), Brightness(), .01, 2.45)
    ids = [0, 12, 2**34, 3]
    expected = {item.particle_id: item for item in sampler.events(frame(ids))}
    for chunk in ([3, 0], [2**34]):
        for item in sampler.events(frame(chunk)):
            reference = expected[item.particle_id]
            np.testing.assert_array_equal(item.times_s, reference.times_s)
            np.testing.assert_array_equal(item.xyz_um, reference.xyz_um)
            np.testing.assert_array_equal(item.mean_xyz_um, reference.mean_xyz_um)
            assert item.frame_index == 2
            assert np.all(np.diff(item.times_s) >= 0)
            assert item.times_s[0] >= 0 and item.times_s[-1] < .01
            assert item.xyz_um.shape == (len(item.times_s), 3)
            # Mean includes the known ends, but downstream optical events exclude them.
            t = np.r_[0., item.times_s, .01]
            xyz = np.vstack(([40, 35, -15], item.xyz_um, [40.2, 35.2, -14.8]))
            np.testing.assert_allclose(item.mean_xyz_um, np.trapz(xyz, t, axis=0) / .01)
    other = next(sampler.events(frame([0], index=3)))
    assert other.rate_per_s == expected[0].rate_per_s
    assert not np.array_equal(other.times_s, expected[0].times_s)


def test_poisson_counts_and_uniform_times_use_exposure_not_frame_period():
    sampler = ExposureSampler(RandomStreams(492), Brightness(mean=2000, std=.01), .01, 2.)
    counts, histogram = [], np.zeros(5)
    for item in sampler.events(frame(range(3000))):
        counts.append(len(item.times_s))
        histogram += np.histogram(item.times_s, bins=5, range=(0, .01))[0]
    assert np.mean(counts) == pytest.approx(20., abs=.45)
    assert np.var(counts) == pytest.approx(20., abs=2.8)
    np.testing.assert_allclose(histogram / histogram.sum(), .2, atol=.01)


def test_archive_means_share_transient_events_without_retaining_paths(tmp_path):
    exp = Experiment(Scene(frame_count=4, motion_span_um=(9, 8, 6), fov_um=2,
                           fixed_concentration_um3=.1, seed=919))
    exp.generate_motion(tmp_path / "batch")
    path = tmp_path / "batch" / "motion.h5"
    original = sha256(path.read_bytes()).digest()
    with MotionArchive(path) as archive:
        sampler = ExposureSampler.from_archive(archive, exp.brightness)
        assert sampler.streams.seed == 919
        assert sampler.diffusion_um2_s == exp.sample.diffusion_um2_s
        assert sampler.exposure_s == .01
        outside = 0
        refs = []
        for motion in archive:
            observed = {}

            def consume(item):
                refs.append(weakref.ref(item.xyz_um))
                observed[item.particle_id] = (len(item.times_s), item.mean_xyz_um.copy())

            summary = sampler.means(motion, consume)
            assert summary.index == motion.index
            np.testing.assert_array_equal(summary.ids, motion.ids)
            assert summary.mean_xyz_um.dtype == np.float64
            assert summary.mean_xyz_um.shape == (len(motion.ids), 3)
            for j, pid in enumerate(summary.ids):
                count, xyz = observed[pid]
                np.testing.assert_array_equal(summary.mean_xyz_um[j], xyz)
                assert summary.counts[j] == count
            outside += np.count_nonzero(np.abs(summary.mean_xyz_um[:, 0]) > 1)
            replay = sampler.means(motion)
            np.testing.assert_array_equal(replay.mean_xyz_um, summary.mean_xyz_um)
            gc.collect()
            assert not any(ref() is not None for ref in refs)
        assert outside > 0
    assert sha256(path.read_bytes()).digest() == original
    assert sorted(p.name for p in path.parent.iterdir()) == ["config.json", "motion.h5"]


def test_zero_nodes_keep_all_particles_including_empty_frames():
    sampler = ExposureSampler(RandomStreams(83), Brightness(mean=0, std=1e-8), .01, 2.)
    record = frame([3, 7, 21])
    summary = sampler.means(record)
    assert summary.zero_nodes == 3
    np.testing.assert_array_equal(summary.mean_xyz_um, (record.start_xyz + record.end_xyz) / 2)
    empty = sampler.means(frame([]))
    assert empty.zero_nodes == 0 and empty.mean_xyz_um.shape == (0, 3)
    with pytest.raises(ValueError, match="duration"):
        sampler.means(MotionFrame(0, 0, .1, record.ids, record.start_xyz, record.end_xyz))


def test_exposure_rejects_incompatible_diffusion_even_for_same_medium(tmp_path):
    # An archive from a different viscosity fit can share the same input settings.
    from simu_v2.sample import Medium

    class OtherFit(Medium):
        @property
        def viscosity_pa_s(self):
            return .001

    exp = Experiment(Scene(frame_count=1, fixed_concentration_um3=0))
    folder = tmp_path / "incompatible"
    exp.prepare_batch(folder)
    sample = replace(exp.sample, medium=OtherFit("water", 25))
    path = folder / "motion.h5"
    write_motion(path, exp.scene, sample, [frame([], index=0)])
    with pytest.raises(ValueError, match="diffusion_um2_s"):
        inspect_exposure(path)
