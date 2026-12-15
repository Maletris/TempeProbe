from dataclasses import replace
from hashlib import sha256

import h5py
import numpy as np
import pytest

from simu_v2.archive import MotionArchive, write_motion
from simu_v2.controller import Experiment, inspect_motion
from simu_v2.model import Scene
from simu_v2.motion import motion_frames


def experiment(**settings):
    return Experiment(Scene(frame_count=5, motion_span_um=(8, 10, 12),
                            exposure_s=.05, frame_interval_s=.051175, **settings))


@pytest.mark.parametrize("concentration", [0, .2])
def test_read_only_roundtrip_by_frame_and_stream(tmp_path, concentration):
    exp = experiment(fixed_concentration_um3=concentration)
    path = tmp_path / "motion.h5"
    frames = list(motion_frames(exp.scene, exp.sample))
    write_motion(path, exp.scene, exp.sample, iter(frames))
    before = sha256(path.read_bytes()).digest()
    with MotionArchive(path) as archive:
        assert len(archive) == 5
        assert archive.metadata["seed"] == 20261207
        assert archive.metadata["motion_span_um"] == [8, 10, 12]
        assert archive.metadata["coordinate_system"] == "sample_center_xyz_um"
        assert archive.metadata["diffusion_um2_s"] == exp.sample.diffusion_um2_s
        assert archive.metadata["environment"]["numpy"] == np.__version__
        assert archive.metadata["environment"]["h5py"] == h5py.__version__
        assert archive.metadata["environment"]["python"]
        assert len(archive.content_id) == 64
        assert archive[4].index == 4
        with pytest.raises(IndexError):
            archive[5]
        for actual, expected in zip(archive, frames, strict=True):
            assert (actual.index, actual.start_s, actual.end_s) == (expected.index, expected.start_s, expected.end_s)
            np.testing.assert_array_equal(actual.ids, expected.ids)
            np.testing.assert_array_equal(actual.start_xyz, expected.start_xyz.astype("f4"))
            np.testing.assert_array_equal(actual.end_xyz, expected.end_xyz.astype("f4"))
            assert actual.start_xyz.dtype == actual.end_xyz.dtype == np.float64
            assert bool(len(actual.ids)) == bool(concentration)
    with h5py.File(path, "r") as h5:
        assert h5["particle_id"].dtype.kind in "iu"
        assert h5["start_xyz"].dtype == h5["end_xyz"].dtype == np.float32
        assert h5["times_s"].dtype == np.float64
        assert h5["offsets"][-1] == len(h5["particle_id"]) == sum(len(f.ids) for f in frames)
    with pytest.raises(FileExistsError):
        write_motion(path, exp.scene, exp.sample, iter(frames))
    assert before == sha256(path.read_bytes()).digest()


def test_motion_content_identity_ignores_imaging_inputs(tmp_path):
    ids = []
    for index, exp in enumerate([experiment(), experiment(fov_um=10, pixels=64), experiment(seed=4)]):
        path = tmp_path / f"{index}.h5"
        write_motion(path, exp.scene, exp.sample, motion_frames(exp.scene, exp.sample))
        with MotionArchive(path) as archive:
            ids.append(archive.content_id)
    assert ids[0] == ids[1] != ids[2]


@pytest.mark.parametrize("fault", ["short", "interrupted", "duplicate", "time", "id_type", "nonfinite"])
def test_failed_stream_never_publishes(tmp_path, fault):
    exp = experiment(fixed_concentration_um3=.1)
    path = tmp_path / "motion.h5"

    def damaged():
        for frame in motion_frames(exp.scene, exp.sample):
            if frame.index == 2:
                if fault == "short":
                    return
                if fault == "interrupted":
                    raise KeyboardInterrupt
                if fault == "duplicate":
                    frame.ids[1] = frame.ids[0]
                if fault == "time":
                    frame = replace(frame, start_s=-1)
                if fault == "id_type":
                    frame = replace(frame, ids=frame.ids.astype(float) + .1)
                if fault == "nonfinite":
                    frame.start_xyz[0, 1] = np.nan
            yield frame

    with pytest.raises(KeyboardInterrupt if fault == "interrupted" else ValueError):
        write_motion(path, exp.scene, exp.sample, damaged())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", ["duplicate", "time", "coordinate", "extra_row", "no_hash", "truncated"])
def test_corruption_detected_on_read(tmp_path, fault):
    exp = experiment(fixed_concentration_um3=.1)
    path = tmp_path / "motion.h5"
    write_motion(path, exp.scene, exp.sample, motion_frames(exp.scene, exp.sample))
    with h5py.File(path, "r+") as h5:
        if fault == "duplicate":
            h5["particle_id"][1] = h5["particle_id"][0]
        if fault == "time":
            h5["times_s"][2, 0] = 0
        if fault == "coordinate":
            h5["end_xyz"][-1, 1] += .01
        if fault == "extra_row":
            h5["start_xyz"].resize(len(h5["start_xyz"]) + 1, axis=0)
        if fault == "no_hash":
            del h5.attrs["content_id"]
    if fault == "truncated":
        with path.open("r+b") as stream:
            stream.truncate(256)
    with pytest.raises((ValueError, OSError)):
        with MotionArchive(path) as archive:
            list(archive)


def test_report_empty_frames_without_fake_displacements(tmp_path):
    exp = experiment(fixed_concentration_um3=0)
    exp.generate_motion(tmp_path / "empty")
    path = tmp_path / "empty" / "motion.h5"
    stats = inspect_motion(path)["statistics"]
    assert stats["records"] == stats["displacements"] == 0
    assert stats["mean_displacement_um"] is None and stats["displacement_variance_um2"] is None
    assert stats["gap_samples"] == 0 and stats["gap_variance_um2"] is None
    with pytest.raises(ValueError, match="absent"):
        inspect_motion(path, 0, 1)


def test_archive_gap_statistics_and_equal_time_continuity(tmp_path):
    exp = experiment(fixed_concentration_um3=1)
    exp.generate_motion(tmp_path / "gap")
    report = inspect_motion(tmp_path / "gap" / "motion.h5")
    stats = report["statistics"]
    assert stats["gap_samples"] > 3000
    # Matched endpoints only: a diagnostic, not a population diffusion estimate.
    np.testing.assert_allclose(stats["gap_variance_um2"], .00576629, rtol=.15)
    assert stats["theoretical_exposure_variance_um2"] == pytest.approx(.245374, rel=1e-5)
    continuous = Experiment(replace(exp.scene, frame_interval_s=.05))
    frames = list(motion_frames(continuous.scene, continuous.sample))
    common = np.intersect1d(frames[0].ids, frames[1].ids)
    frames[1].start_xyz[frames[1].ids == common[0], 0] += .5
    with pytest.raises(ValueError, match="continuity"):
        write_motion(tmp_path / "broken.h5", continuous.scene, continuous.sample, iter(frames))


@pytest.mark.parametrize("change", ["missing", "new"])
def test_shared_endpoint_requires_the_same_in_window_ids(tmp_path, change):
    exp = Experiment(Scene(frame_count=2, motion_span_um=(8, 10, 12), fixed_concentration_um3=.2))
    first, last = motion_frames(exp.scene, exp.sample)
    if change == "missing":
        keep = np.any(np.abs(last.start_xyz) >= [4, 5, 6], axis=1)
        last = replace(last, ids=last.ids[keep], start_xyz=last.start_xyz[keep], end_xyz=last.end_xyz[keep])
    else:
        last = replace(last, ids=np.append(last.ids, 100000),
                       start_xyz=np.vstack([last.start_xyz, np.zeros(3)]),
                       end_xyz=np.vstack([last.end_xyz, np.zeros(3)]))
    with pytest.raises(ValueError, match="continuity"):
        write_motion(tmp_path / "broken.h5", exp.scene, exp.sample, [first, last])
    assert not list(tmp_path.iterdir())


def test_positive_gap_must_remain_representable_in_saved_timeline(tmp_path):
    exp = Experiment(Scene(frame_count=20, exposure_s=.01, frame_interval_s=.010000000000000002,
                           fixed_concentration_um3=0))
    with pytest.raises(ValueError, match="timeline"):
        exp.generate_motion(tmp_path / "invalid")
    assert not (tmp_path / "invalid" / "motion.h5").exists()
