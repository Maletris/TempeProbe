"""Fluent experiment form. Scientific validation stays in the workspace and models."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from pathlib import Path
from typing import Any

from PySide6.QtCore import QLocale, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator, QPixmap
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout,
                               QWidget)
import qfluentwidgets as q  # type: ignore[import-untyped]

from .generator import MODELS
from .workspace import MEDIA, MODES, MOTION_KEYS, PSF_KEYS, SPREAD


ICONS = Path(__file__).with_name("icons")


def text(value: str, role: str = "body") -> QLabel:
    label = QLabel(value)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setObjectName(role)
    return label


def line() -> QWidget:
    widget = QWidget()
    widget.setObjectName("divider")
    widget.setFixedHeight(1)
    return widget


class Editor(QWidget):
    changed = Signal()
    chooseCalibration = Signal()
    modeRequested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.fields: dict[str, Any] = {}
        self.cells: dict[str, QWidget] = {}
        self.mode = "simulate"
        self.pixels = 417
        self.measured: Path | None = None
        self.layout_box = QVBoxLayout(self)
        self.layout_box.setContentsMargins(28, 20, 28, 20)
        self.layout_box.setSpacing(0)
        top = QHBoxLayout()
        top.addWidget(text("实验参数", "title"))
        self.filename = text("", "muted")
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addSpacing(6)
        top.addWidget(self.filename, 1)
        self.segments = q.SegmentedWidget()
        self.segments.setFixedWidth(340)
        for title, key in MODES.items():
            self.segments.addItem(key, title)
        self.segments.setCurrentItem("simulate")
        self.segments.currentItemChanged.connect(self.modeRequested.emit)
        top.addWidget(self.segments)
        self.layout_box.addLayout(top)
        self.source = text("", "accent")
        self.source.setWordWrap(True)
        self.source.hide()
        self.layout_box.addWidget(self.source)
        self.layout_box.addSpacing(15)

        metrics = QWidget()
        metrics.setObjectName("metrics")
        grid = QGridLayout(metrics)
        grid.setContentsMargins(18, 10, 18, 10)
        grid.setVerticalSpacing(3)
        self.metrics: list[QLabel] = []
        for i, name in enumerate(("预计粒子数", "采集时长", "像素标尺", "PSF 深度")):
            grid.setColumnStretch(i, 1)
            grid.addWidget(text(name, "muted"), 0, i)
            label = text("", "metric")
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.metrics.append(label)
            grid.addWidget(label, 1, i)
        self.layout_box.addWidget(metrics)

        self._section("样品与运动", "flask-conical")
        row = self._row(4)
        self._field(row, 0, "medium", "介质", choices=list(MEDIA))
        self._field(row, 1, "temperature_c", "温度", "°C")
        self._field(row, 2, "diameter_nm", "粒子直径", "nm")
        self._field(row, 3, "concentration_um3", "体积浓度", "个/µm³")
        row = self._row(3)
        for i, key in enumerate(("x", "y", "z")):
            self._field(row, i, key, f"运动范围 {key.upper()}", "µm")

        self._section("采集与视野", "clock-3")
        row = self._row(4)
        self._field(row, 0, "frame_count", "帧数", "帧")
        self._field(row, 1, "exposure_s", "曝光时间", "s")
        self._field(row, 2, "frame_interval_s", "帧周期", "s")
        self._field(row, 3, "fov_um", "相机视野边长", "µm")

        self._section("点扩散函数  PSF", "aperture")
        row = self._row(4)
        self._field(row, 0, "model", "模型", choices=[*MODELS, "实测 Z 栈"])
        self._field(row, 1, "wavelength_nm", "发射波长", "nm")
        self._field(row, 2, "size_z", "Z 栈层数", "层")
        self._field(row, 3, "dz_nm", "Z 层间距", "nm")
        self.calibration = q.PushButton(q.FluentIcon.FOLDER, "选择标定文件")
        self.calibration.clicked.connect(self.chooseCalibration.emit)
        self.calibration.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.layout_box.addWidget(self.calibration)
        self.calibration.hide()

        self._section("发光与相机", "camera")
        row = self._row(3)
        self._field(row, 0, "mean", "颗粒平均亮度", "光子/粒子/s")
        spread = QVBoxLayout()
        spread.setSpacing(5)
        spread.addWidget(text(f"亮度标准差  ·  自动 {SPREAD:.0%}", "muted"))
        self.sigma = text("", "accent")
        self.sigma.setMinimumHeight(33)
        spread.addWidget(self.sigma)
        row.addLayout(spread, 0, 1)
        self._field(row, 2, "background", "相机背景", "光子/像素/s")
        self.layout_box.addStretch(1)
        for key, widget in self.fields.items():
            signal = widget.currentTextChanged if key in ("model", "medium") else widget.textChanged
            signal.connect(self._edited)

    def _section(self, title: str, icon: str) -> None:
        self.layout_box.addSpacing(18)
        row = QHBoxLayout()
        row.setSpacing(8)
        image = QLabel()
        image.setPixmap(QPixmap(str(ICONS / f"{icon}.png")))
        row.addWidget(image)
        row.addWidget(text(title, "section"))
        row.addSpacing(5)
        row.addWidget(line(), 1)
        self.layout_box.addLayout(row)

    def _row(self, columns: int) -> QGridLayout:
        self.layout_box.addSpacing(9)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        for i in range(columns):
            grid.setColumnStretch(i, 1)
        self.layout_box.addLayout(grid)
        return grid

    def _field(self, row: QGridLayout, column: int, key: str, title: str, unit: str = "",
               choices: list[str] | None = None) -> None:
        cell = QWidget()
        self.cells[key] = cell
        col = QVBoxLayout(cell)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(5)
        heading = QHBoxLayout()
        heading.addWidget(text(title))
        heading.addStretch()
        if unit:
            heading.addWidget(text(unit, "unit"))
        col.addLayout(heading)
        if choices:
            widget = q.ComboBox()
            widget.addItems(choices)
        else:
            widget = q.LineEdit()
            validator = QIntValidator(widget) if key in ("frame_count", "size_z") else QDoubleValidator(widget)
            locale = QLocale.c()
            locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
            validator.setLocale(locale)
            widget.setValidator(validator)
        widget.setObjectName(key)
        widget.setAccessibleName(title)
        widget.setMinimumWidth(75)
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.fields[key] = widget
        col.addWidget(widget)
        row.addWidget(cell, 0, column)

    def values(self) -> dict[str, str]:
        return {k: widget.currentText() if k in ("model", "medium") else widget.text()
                for k, widget in self.fields.items()}

    def populate(self, values: dict[str, str]) -> None:
        for key, value in values.items():
            field = self.fields[key]
            with QSignalBlocker(field):
                if key in ("medium", "model"):
                    field.setCurrentText(value)
                else:
                    field.setText(value)
        self._edited()

    def set_mode(self, mode: str, batch: Path | None) -> None:
        self.mode = mode
        with QSignalBlocker(self.segments):
            self.segments.setCurrentItem(mode)
        self.source.setText(f"轨迹来源：{batch.name}  ·  运动参数已锁定" if batch else "")
        self.source.setVisible(batch is not None)
        for key, widget in self.fields.items():
            locked = (mode == "replay" and key in MOTION_KEYS) or (mode == "motion" and key not in MOTION_KEYS)
            widget.setEnabled(not locked)
        self.calibration.setEnabled(mode != "motion")
        self._edited()

    def set_calibration(self, path: Path | None) -> None:
        self.measured = path
        self.calibration.setText(path.name if path else "选择标定 JSON")
        self.calibration.setToolTip(str(path) if path else "选择实测 Z 栈的标定 JSON")
        self.changed.emit()

    def _edited(self) -> None:
        fields = self.values()
        measured = fields["model"] == "实测 Z 栈"
        self.calibration.setVisible(measured)
        for key in PSF_KEYS[1:]:
            self.cells[key].setVisible(not measured)

        def num(key: str) -> float:
            value = float(fields[key])
            if not isfinite(value) or value < 0:
                raise ValueError
            return value

        def display(label: QLabel, calculate: Callable[[], str]) -> None:
            try:
                value = calculate()
            except (ArithmeticError, ValueError):
                value = "..."
            label.setText(value)
            label.setToolTip(value)

        display(self.metrics[0], lambda: f"{num('x') * num('y') * num('z') * num('concentration_um3'):,.0f} 个")
        display(self.metrics[1], lambda: f"{(num('frame_count')-1)*num('frame_interval_s')+num('exposure_s'):g} s")
        display(self.metrics[2], lambda: f"{num('fov_um') * 1000 / self.pixels:.2f} nm/px")
        display(self.metrics[3], lambda: "实测标定" if measured else
                f"±{(num('size_z') - 1) * num('dz_nm') / 2000:g} µm")
        display(self.sigma, lambda: f"{num('mean') * SPREAD:,.6g} 光子/粒子/s")
        if self.mode == "motion":
            for item in (*self.metrics[2:], self.sigma):
                item.setText("—")
        self.changed.emit()
