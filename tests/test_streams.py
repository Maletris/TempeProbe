import numpy as np
import pytest

from simu_v2.streams import RandomStreams, Stream


def test_version_one_bridge_replay_vector():
    # Reference: PCG64, seed 20261207, v1 bridge, frame 7, particle 3.
    rng = RandomStreams(20261207).generator(Stream.BRIDGE, frame=7, particle_id=3)
    assert rng.bit_generator.random_raw(3).tolist() == [
        9945035759015575331, 1727075270546190151, 3929416430523140385,
    ]


def test_bridge_for_a_particle_is_independent_of_order_chunks_and_other_processes():
    streams = RandomStreams(20261207)

    def bridges(groups):
        result = {}
        for group in groups:
            for particle in group:
                rng = streams.generator(Stream.BRIDGE, frame=7, particle_id=particle)
                result[particle] = rng.normal(size=(12, 3))
        return result

    original = bridges([[1, 2, 3, 4]])
    streams.generator(Stream.READ_NOISE, frame=7, pixel=10).normal(size=123)
    streams.generator(Stream.PHOTON_COUNT, particle_id=3, frame=7).poisson(1000)
    changed = bridges([[4], [3, 1]])
    for particle in changed:
        np.testing.assert_array_equal(original[particle], changed[particle])


def test_keys_do_not_alias_across_processes_seeds_frames_or_wide_ids():
    def sample(seed=0, process=Stream.BRIDGE, frame=1, particle=0):
        return RandomStreams(seed).generator(process, particle_id=particle, frame=frame).bytes(24)

    assert len({sample(), sample(seed=1), sample(frame=0), sample(particle=1),
                sample(particle=2**32), sample(process=Stream.EMISSION_TIME)}) == 6
    assert sample() == RandomStreams(0).generator(Stream.BRIDGE, frame=1, particle_id=0).bytes(24)


@pytest.mark.parametrize("keys", [
    {}, {"particle_id": 1, "frame": 3}, {"particle_id": -1},
    {"particle_id": 2**64}, {"particle_id": True}, {"pixel": 0},
])
def test_brightness_is_keyed_only_by_stable_particle_identity(keys):
    with pytest.raises(ValueError):
        RandomStreams(0).generator(Stream.BRIGHTNESS, **keys)


def test_event_and_pixel_keys_survive_reordering_and_unrelated_draws():
    streams = RandomStreams(7)
    original = {p: streams.generator(Stream.QE, frame=0, pixel=p).bytes(16) for p in range(8)}
    for pixel in (7, 3, 0):
        streams.generator(Stream.BACKGROUND, frame=0, pixel=pixel).poisson(100)
        assert streams.generator(Stream.QE, pixel=np.int64(pixel), frame=0).bytes(16) == original[pixel]
    events = [streams.generator(Stream.PSF_RADIUS, frame=2, particle_id=1, event=i).bytes(16)
              for i in (0, 1, 2**32)]
    assert len(set(events)) == 3
    assert events[1] == streams.generator(Stream.PSF_RADIUS, event=1, frame=2, particle_id=1).bytes(16)
