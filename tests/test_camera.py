from dataclasses import replace

import numpy as np
import pytest

from simu_v2.camera import PhotonCounter, readout
from simu_v2.controller import Experiment
from simu_v2.model import CameraField, EMCCD
from simu_v2.streams import RandomStreams


def test_half_open_sensor_and_yx_pixel_counts():
    counter = PhotonCounter(CameraField(4, 4))
    counter.add(np.array([[-2, -2], [-1, -1.5], [-1, -1.5], [0, 1], [1.5, 0],
                          [2, 0], [0, 2], [-2.0001, 0], [1.999999, 1.999999]]))
    np.testing.assert_array_equal(counter.counts, [[1, 2, 0, 0], [0, 0, 0, 0],
                                                   [0, 0, 0, 1], [0, 0, 1, 1]])
    assert counter.outside == 3
    counter.add(np.empty((0, 2)))
    counter.add(np.array([[0., 0.]]))
    assert counter.counts.sum() == 7 and counter.counts[2, 2] == 1
    odd = PhotonCounter(CameraField(50, 417))
    half_pixel = 25 / 417
    odd.add(np.array([[-half_pixel, 0], [half_pixel, 0], [np.nextafter(25., 0), 0]]))
    assert odd.counts[208, [208, 209, 416]].tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        odd.add(np.array([[np.nan, 0.]]))


IDEAL = EMCCD(qe=1, background_per_pixel_s=0, dark_e_per_pixel_s=0, cic_e_per_pixel_frame=0,
              em_gain=1, read_noise_e=0, output_e_per_adu=1, bias_adu=0)


def test_no_second_poisson_zero_input_and_quantization():
    photons = np.array([[0, 1, 3, 5, 1_000_000]], dtype=np.int64)
    streams = RandomStreams(77)
    ideal = readout(photons, IDEAL, .01, streams, frame=3)
    np.testing.assert_array_equal(ideal.signal_e, photons)
    np.testing.assert_array_equal(ideal.adu, photons)
    assert ideal.image.dtype == np.uint16
    assert ideal.image.tolist() == [[0, 1, 3, 5, 65535]]
    scaled = readout(photons, replace(IDEAL, output_e_per_adu=2, bias_adu=-1), .01, streams, frame=3)
    assert scaled.image.tolist() == [[0, 0, 0, 2, 65535]]
    no_signal = readout(photons, replace(IDEAL, qe=0, em_gain=100), .01, streams, frame=3)
    assert not no_signal.image.any() and not no_signal.input_e.any()


def test_dark_current_and_cic_are_not_thinned_and_only_dark_scales_with_time():
    photons = np.zeros((200, 200), dtype=np.int64)
    streams = RandomStreams(29)
    dark = replace(IDEAL, qe=0, background_per_pixel_s=1000,
                   dark_e_per_pixel_s=100, cic_e_per_pixel_frame=2)
    for t, expected in ((.01, 3), (.02, 4)):
        result = readout(photons, dark, t, streams, frame=4)
        assert result.input_e.mean() == pytest.approx(expected, abs=.06)
        assert result.input_e.var() == pytest.approx(expected, abs=.16)


def test_one_qe_converts_both_signal_and_background_once():
    photons = np.full((200, 200), 20, dtype=np.int64)
    for qe in (0., .25, 1.):
        camera = replace(IDEAL, qe=qe, background_per_pixel_s=1000)
        result = readout(photons, camera, .01, RandomStreams(731), frame=0)
        assert result.signal_e.mean() == pytest.approx(20 * qe, abs=.08)
        assert (result.input_e - result.signal_e).mean() == pytest.approx(10 * qe, abs=.1)


def test_old_qe_pair_is_read_only_when_unambiguous():
    exp = Experiment.load({"camera": {"qe": .7, "background_qe": .7}})
    assert exp.camera.qe == .7 and "background_qe" not in exp.settings()["camera"]
    with pytest.raises(ValueError, match="background_qe"):
        Experiment.load({"camera": {"qe": .7, "background_qe": .9}})


def test_default_empty_field_before_rounding():
    # 262,144 pixels: 6 SE of the mean is .714 ADU. Allow 1 ADU for the
    # sample SD (compound Poisson + exponential EM multiplication is skewed).
    zeros = np.zeros((512, 512), dtype=np.int64)
    result = readout(zeros, EMCCD(), .01, RandomStreams(731), frame=0)
    assert result.adu.mean() == pytest.approx(590.10005, abs=.72)
    assert result.adu.std() == pytest.approx(60.86, abs=1)


@pytest.mark.parametrize("mean", [.0000025, .005, 4.5, 120, 5000])
def test_fixed_rate_background_matches_poisson_quantiles(mean):
    from scipy.stats import poisson
    from simu_v2.streams import Stream

    streams = RandomStreams(793)
    sample = readout(np.zeros((10, 100), dtype=np.int64),
                     replace(IDEAL, background_per_pixel_s=mean), 1, streams, frame=4)
    reference = poisson.ppf(streams.pixel_uniforms(Stream.BACKGROUND, 4, 0, 1000), mean)
    np.testing.assert_array_equal(sample.input_e.ravel(), reference)


def test_pixel_processes_are_stable_across_batches_and_unrelated_changes():
    photons = np.arange(80, dtype=np.int64).reshape(8, 10)
    streams = RandomStreams(13)
    whole = readout(photons, EMCCD(), .01, streams, frame=3)
    for first, stop in [(5, 8), (0, 1), (1, 5)]:
        part = readout(photons[first:stop], EMCCD(), .01, streams, frame=3, first_pixel=10 * first)
        np.testing.assert_array_equal(part.adu, whole.adu[first:stop])
    changed = readout(photons, EMCCD(background_per_pixel_s=0), .01, streams, frame=3)
    np.testing.assert_array_equal(changed.signal_e, whole.signal_e)
    assert not np.array_equal(changed.adu, whole.adu)
    assert not np.array_equal(whole.image, readout(photons, EMCCD(), .01, streams, frame=4).image)
    photons[0, 0] = 9000
    other = readout(photons, EMCCD(), .01, streams, frame=3)
    np.testing.assert_array_equal(other.adu.ravel()[1:], whole.adu.ravel()[1:])


@pytest.mark.parametrize("kwargs", [
    {"qe": -1}, {"qe": 1.1}, {"qe": True}, {"background_per_pixel_s": -1},
    {"dark_e_per_pixel_s": -1}, {"cic_e_per_pixel_frame": -1}, {"em_gain": .5},
    {"read_noise_e": -1}, {"bias_adu": np.nan}, {"output_e_per_adu": 0},
])
def test_invalid_camera_parameters(kwargs):
    with pytest.raises(ValueError):
        EMCCD(**kwargs)
