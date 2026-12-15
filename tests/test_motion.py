from dataclasses import replace

import numpy as np
import pytest

from simu_v2.controller import Experiment
from simu_v2.model import Scene
from simu_v2.motion import motion_frames


def inside(xyz, span):
    half = np.asarray(span) / 2
    return np.all((-half <= xyz) & (xyz < half), axis=1)


def test_centered_uniform_initial_state_and_free_displacements():
    # Expected N=10,000. Five Poisson SD; variance tolerance > 5 standard errors.
    exp = Experiment(Scene(frame_count=2, seed=731))
    a, b = motion_frames(exp.scene, exp.sample)
    started = inside(a.start_xyz, exp.sample.motion_span_um)
    assert abs(started.sum() - 10_000) < 500
    scaled = a.start_xyz[started] / exp.sample.motion_span_um
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=.016)
    np.testing.assert_allclose(scaled.var(axis=0), 1/12, rtol=.06)
    delta = (a.end_xyz - a.start_xyz)[started]
    assert delta.dtype == np.float64
    np.testing.assert_allclose(delta.mean(axis=0), 0, atol=.012)
    np.testing.assert_allclose(delta.var(axis=0), .0490748, rtol=.08)
    np.testing.assert_allclose(np.corrcoef(delta.T), np.eye(3), atol=.055)
    for frame in (a, b):
        assert np.all(np.diff(frame.ids) > 0)
        assert frame.start_xyz.shape == frame.end_xyz.shape == (len(frame.ids), 3)
    assert a.end_s == b.start_s == .01
    assert b.end_s == .02


def test_endpoint_stream_independent_of_camera_and_preview():
    scene = Scene(frame_count=3, motion_span_um=(8, 9, 10), fixed_concentration_um3=.2)
    other = replace(scene, fov_um=3, pixels=8)
    streams = (motion_frames(s, Experiment(s).sample) for s in (scene, other))
    for a, b in zip(*streams, strict=True):
        np.testing.assert_array_equal(a.ids, b.ids)
        np.testing.assert_array_equal(a.start_xyz, b.start_xyz)
        np.testing.assert_array_equal(a.end_xyz, b.end_xyz)


def test_continuous_exposures_share_the_same_population_and_returning_ids():
    scene = Scene(frame_count=25, motion_span_um=(4, 5, 3), fixed_concentration_um3=2,
                  frame_interval_s=.05, exposure_s=.05)
    frames = list(motion_frames(scene, Experiment(scene).sample))
    seen, departed = set(), set()
    arrivals = returns = exits = 0
    for k, frame in enumerate(frames):
        before = inside(frame.start_xyz, scene.motion_span_um)
        after = inside(frame.end_xyz, scene.motion_span_um)
        assert (before | after).all()
        assert len(np.unique(frame.ids)) == len(frame.ids)
        if k:
            previous = frames[k - 1]
            prior = inside(previous.end_xyz, scene.motion_span_um)
            np.testing.assert_array_equal(frame.ids[before], previous.ids[prior])
            np.testing.assert_array_equal(frame.start_xyz[before], previous.end_xyz[prior])
            assert frame.start_s == previous.end_s
        entering = set(frame.ids[~before & after])
        arrivals += len(entering - seen)
        returns += len(entering & departed)
        exits += np.count_nonzero(before & ~after)
        departed.update(frame.ids[before & ~after])
        seen.update(frame.ids)
    assert arrivals > 0 and exits > 0 and returns > 0


def test_dead_time_continues_diffusion_and_allows_arrivals_at_start():
    scene = Scene(frame_count=2, seed=998, frame_interval_s=.051175, exposure_s=.05)
    a, b = motion_frames(scene, Experiment(scene).sample)
    assert b.start_s - a.end_s == pytest.approx(.001175)
    assert set(b.ids[inside(b.start_xyz, scene.motion_span_um)]) - set(a.ids)
    # Avoid conditioning on still being inside after the gap: use a deep interior cohort.
    mask = np.all(np.abs(a.end_xyz) < [47, 47, 17], axis=1)
    _, i, j = np.intersect1d(a.ids[mask], b.ids, return_indices=True)
    gap = b.start_xyz[j] - a.end_xyz[mask][i]
    assert len(gap) > 6000
    np.testing.assert_allclose(gap.var(axis=0), .00576629, rtol=.10)


@pytest.mark.parametrize("interval", [.03, .05])
def test_open_window_counts_remain_stationary(interval):
    # 8 independent runs, expected occupancy 60 per endpoint. Allow 5 SE of
    # the final Poisson counts, without treating adjacent frames as independent.
    counts = []
    for seed in range(8):
        scene = Scene(frame_count=40, motion_span_um=(3, 4, 5), fixed_concentration_um3=1,
                      exposure_s=.03, frame_interval_s=interval, seed=seed)
        for last in motion_frames(scene, Experiment(scene).sample):
            pass
        counts.append([inside(x, scene.motion_span_um).sum() for x in (last.start_xyz, last.end_xyz)])
    np.testing.assert_allclose(np.mean(counts, axis=0), 60, atol=5 * np.sqrt(60 / 8))
