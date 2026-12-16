from concurrent.futures import CancelledError
import json
import os
import sys
import time

import h5py
import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog
import qfluentwidgets as q

from simu_v2.desktop import Desktop
from simu_v2.movie import verify_movie
from simu_v2.runner import RunPlan
from simu_v2.workspace import (MOTION_KEYS, RecentFolders, batches, build_settings, form_values, movies, read_template,
                               save_template, templates)


@pytest.fixture(scope="module")
def qt():
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    return app


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    configs = tmp_path / "configs"
    configs.mkdir()
    data = {
        "mode": "simulate",
        "scene": {"frame_count": 3, "motion_span_um": [8, 8, 6], "fixed_concentration_um3": .2,
                  "seed": 711, "pixels": 24, "fov_um": 4},
        "psf": {"model": "GL", "na": 1.3, "size_z": 11, "size_xy": 33},
        "camera": {"qe": .8, "background_qe": .8, "em_gain": 30},
    }
    (configs / "default.json").write_text(json.dumps(data))
    (configs / "run.schema.json").write_text("{}")
    tifffile.imwrite(tmp_path / "stack.tif", np.ones((5, 5, 5)), photometric="minisblack")
    (tmp_path / "cal.json").write_text(json.dumps(dict(stack="stack.tif", center_xy=[2, 2], focus_index=2,
                                                       index_base=0, z_order="ascending", dxy_um=.1, dz_um=.5)))
    return tmp_path


def test_recent_folders_persist_separately_and_ignore_missing_directories(project):
    recent = RecentFolders(project)
    recent.remember("configs", project / "configs")
    recent.remember("runs", project / "missing")
    recent.remember("runs", project)
    recent.remember("runs", project)
    assert RecentFolders(project).folders == {"configs": [project / "configs"], "runs": [project]}


def test_form_save_and_roundtrip_preserves_calibration_and_derived_std(project):
    configs = project / "configs"
    assert [f.name for f in templates(configs)] == ["default.json"]
    source = read_template(configs / "default.json")
    fields = form_values(source)
    fields.update(mean="73500", background="700", model="Richards-Wolf", size_z="61",
                  x="11", y="12", z="13", exposure_s=".004", frame_interval_s=".007")
    result = build_settings(source, fields, "simulate", None, None)
    path = configs / "custom.json"
    save_template(path, result, project / "runs")
    data = json.loads(path.read_bytes())
    assert data["particle_intensity"] == {"mean": 73500}
    assert data["scene"]["motion_span_um"] == [11, 12, 13]
    assert "distribution" not in data["particle_intensity"] and "random_streams" not in data
    assert "background_qe" not in data["camera"]
    assert data["camera"]["fov_um"] == 4 and data["camera"]["background_per_pixel_s"] == 700
    assert data["psf"]["dz_nm"] == 50
    loaded = read_template(path)
    assert loaded["particle_intensity"]["std"] == 735
    assert loaded["psf"]["na"] == 1.3
    assert loaded["camera"]["qe"] == .8 and loaded["scene"]["seed"] == 711
    assert loaded["psf"]["model"] == "Richards-Wolf"
    assert loaded["scene"]["frame_interval_s"] == .007
    with pytest.raises(ValueError, match="结果目录"):
        save_template(project / "runs/config.json", result, project / "runs")


@pytest.mark.parametrize("field,value", [
    ("frame_count", "3.5"), ("exposure_s", ".02"), ("frame_interval_s", "0"),
    ("size_z", "12"), ("size_z", "3"), ("x", "2"), ("z", ".1"),
    ("mean", "0"), ("background", "-.3"), ("temperature_c", "nan"), ("wavelength_nm", "-12"),
])
def test_invalid_editor_values_fail_before_any_output(project, field, value):
    source = read_template(project / "configs/default.json")
    with pytest.raises(ValueError):
        build_settings(source, {**form_values(source), field: value}, "simulate", None, None)
    assert not (project / "runs").exists()


def test_cancel_mid_movie_retains_complete_motion_and_never_publishes_partial_movie(project):
    source = read_template(project / "configs/default.json")
    fields = {**form_values(source), "model": "实测 Z 栈"}
    params = build_settings(source, fields, "simulate", None, project / "cal.json")
    plan = RunPlan.from_settings(params, project / "runs", project)
    stages = []

    def stop(stage, index, total):
        stages.append((stage, index, total))
        if stage == "movie" and index == 1:
            raise CancelledError

    with pytest.raises(CancelledError):
        plan.execute(stop)
    assert ("motion", 3, 3) in stages
    assert plan.motion.is_file() and not plan.movie.exists()
    assert batches(project / "runs") == [plan.motion.parent]
    assert not movies(plan.motion.parent)


def wait_for_job(app, qt):
    deadline = time.monotonic() + 20
    while app.busy and time.monotonic() < deadline:
        qt.processEvents()
        time.sleep(.01)
    qt.processEvents()
    assert not app.busy


def test_desktop_runs_with_confirmation_and_replays_selected_folder(project, monkeypatch, qt):
    errors, prompts = [], []
    app = Desktop(project)
    monkeypatch.setattr(app, "error", errors.append)
    monkeypatch.setattr(app, "confirm", lambda title, text, *args: prompts.append(text) or True)
    app.show()
    editor = app.editor

    def run():
        QTest.mouseClick(app.start, Qt.MouseButton.LeftButton)
        wait_for_job(app, qt)
        assert not errors and not app.busy

    try:
        qt.processEvents()
        assert isinstance(editor.segments, q.SegmentedWidget)
        assert isinstance(editor.fields["model"], q.ComboBox)
        assert isinstance(editor.fields["dz_nm"], q.LineEdit)
        assert editor.values()["dz_nm"] == "50"
        editor.fields["mean"].setText("81000")
        assert "810" in editor.sigma.text()
        editor.fields["model"].setCurrentText("实测 Z 栈")
        assert editor.calibration.isVisible() and not editor.fields["size_z"].isVisible()
        editor.set_calibration(project / "cal.json")
        run()
        batch = batches(app.runs)[0]
        assert app.history.currentItem().text(0) == "movie_001"
        assert verify_movie(batch / "movie_001")["frames"] == 3
        editor.fields["frame_count"].setText("11")
        QTest.mouseClick(editor.segments.widget("replay"), Qt.MouseButton.LeftButton)
        assert all(not editor.fields[k].isEnabled() for k in MOTION_KEYS)
        assert editor.values()["frame_count"] == "3"
        editor.fields["background"].setText("3000")
        run()
        assert len(prompts) == 2 and "movie_002" in prompts[1]
        assert verify_movie(batch / "movie_002")["frames"] == 3
        assert read_template(batch / "movie_002/config.json")["camera"]["background_per_pixel_s"] == 3000
        with h5py.File(batch / "movie_001/exposure.h5") as a, h5py.File(batch / "movie_002/exposure.h5") as b:
            np.testing.assert_array_equal(a["mean_xyz_um"][:], b["mean_xyz_um"][:])
        editor.segments.widget("simulate").click()
        assert editor.values()["frame_count"] == "11"
        assert all(editor.fields[k].isEnabled() for k in MOTION_KEYS)
    finally:
        app.close()


def test_qt_settings_persist_and_templates_roundtrip(project, qt, monkeypatch):
    errors = []
    app = Desktop(project)
    monkeypatch.setattr(app, "error", errors.append)
    monkeypatch.setattr(app, "confirm", lambda *args: True)
    app.show()
    app.settings_btn.click()
    assert app.pages.currentIndex() == 1
    runs = project / "new output"
    configs = project / "custom"
    for path in (runs, configs):
        path.mkdir()
    app.choose_folder("configs", configs)
    app.choose_folder("runs", runs)
    app.choose_folder("fiji", project)
    assert len(errors) == 1 and "PSFGenerator" in str(errors.pop())
    assert app.paths["runs"].text() == str(runs)
    app.settings_btn.click()
    assert app.pages.currentIndex() == 0
    path = configs / "default.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    app.editor.fields["mean"].setText("80000")
    app.save(True)
    assert path.is_file() and not errors
    app.close()
    again = Desktop(project)
    assert again.configs == configs and again.runs == runs
    assert again.editor.values()["mean"] == "80000.0"
    assert again.config_tree.currentItem().text(0) == "default.json"
    again.close()


def test_qt_fiji_selection_is_persisted_and_applied_without_changing_environment(project, qt, monkeypatch):
    app = Desktop(project)
    errors = []
    monkeypatch.setattr(app, "error", errors.append)
    monkeypatch.setattr(app, "confirm", lambda *args: True)
    original = os.environ.get("FIJI_ROOT")
    fiji = project / "Fiji.app"
    for file in ("plugins/PSF_Generator.jar", "jars/jython.jar",
                 "java/platform/jdk/bin/" + ("java.exe" if os.name == "nt" else "java")):
        path = fiji / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    app.choose_folder("fiji", fiji)
    assert not errors and RecentFolders(project).fiji == fiji
    (fiji / "plugins/PSF_Generator.jar").unlink()
    app.start.click()
    wait_for_job(app, qt)
    assert len(errors) == 1 and str(fiji) in str(errors[0])
    assert app.start.isEnabled() and app.editor.isEnabled()
    assert os.environ.get("FIJI_ROOT") == original
    assert not app.runs.exists()
    app.close()


def test_confirmation_dialog_and_cancel_do_not_publish(project, qt, monkeypatch):
    app = Desktop(project)
    app.show()
    qt.processEvents()
    app.editor.segments.widget("motion").click()
    assert app.editor.mode == "motion" and not app.editor.fields["model"].isEnabled()
    seen = []

    def decline():
        box = next((d for d in app.findChildren(q.MessageBox) if d.isVisible()), None)
        if box is None:
            QTimer.singleShot(20, decline)
        else:
            seen.append(box.yesButton.text())
            QTimer.singleShot(300, box.cancelButton.click)

    QTimer.singleShot(20, decline)
    app.start.click()
    wait_for_job(app, qt)
    assert seen == ["开始"] and not app.runs.exists()
    assert app.status.text() == "已取消"
    app.start.click()
    app.start.click()
    wait_for_job(app, qt)
    assert not app.runs.exists()
    monkeypatch.setattr(app, "confirm", lambda *args: True)
    app.close()
