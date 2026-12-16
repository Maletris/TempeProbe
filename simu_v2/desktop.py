"""PySide6 / Fluent desktop shell for the CPU simulation controller."""

from __future__ import annotations

from concurrent.futures import CancelledError
from copy import deepcopy
from functools import partial
from pathlib import Path
import sys
from typing import Any, Callable

from PySide6.QtCore import QLocale, QSignalBlocker, QSize, Qt, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QCloseEvent, QDesktopServices, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
                               QSizePolicy, QSplitter, QStackedWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)
import qfluentwidgets as q  # type: ignore[import-untyped]

from .controller import Experiment
from .generator import default_fiji, fiji_tools
from .model import Scene
from .qt_editor import Editor, ICONS, line, text
from .runner import RunPlan
from .settings import parse_settings
from .workspace import (MOTION_KEYS, RecentFolders, batches, build_settings, form_values,
                        motion_values, movies, read_template, save_template, templates)

F = q.FluentIcon
ROLE = Qt.ItemDataRole.UserRole
RUN_LABELS = {"simulate": "开始仿真", "motion": "生成轨迹", "replay": "开始重放"}
ERRORS = (OSError, ValueError, KeyError, TypeError, ArithmeticError)
STYLE = """
QWidget#shell, QWidget#form { background: #fafbfc; }
QWidget#rail { background: #f0f3f6; }
QWidget#header, QWidget#footer { background: white; }
QWidget#divider, QSplitter::handle { background: #dce3e8; }
QLabel { font: 14px "Microsoft YaHei UI"; color: #243740; background: transparent; }
QLabel#title { font: 600 21px "Microsoft YaHei UI"; color: #142b35; }
QLabel#brand { font: 700 20px "Segoe UI"; color: #142b35; }
QLabel#section { font: 600 15px "Microsoft YaHei UI"; color: #132e39; }
QLabel#muted, QLabel#unit { color: #596c79; font-size: 12px; }
QLabel#accent { color: #006e68; font-weight: 600; }
QLabel#metric { color: #075e5b; font: 600 17px "Microsoft YaHei UI"; }
QLabel#mark { background: #087b73; border-radius: 7px; padding: 6px; }
QWidget#metrics { background: #e4f3ef; border-radius: 7px; }
QScrollArea { border: none; background: transparent; }
"""


class Job(QThread):
    """A single phase of a run. Confirmation stays on the main thread between phases."""

    progress = Signal(str, int, int)

    def __init__(self, work: Callable[[], RunPlan] | RunPlan, parent: QWidget):
        super().__init__(parent)
        self.work = work
        self.result: RunPlan | None = None
        self.error: Exception | None = None

    def report(self, stage: str, index: int, total: int) -> None:
        if self.isInterruptionRequested():
            raise CancelledError
        self.progress.emit(stage, index, total)

    def run(self) -> None:
        try:
            if isinstance(self.work, RunPlan):
                self.work.execute(self.report)
                self.result = self.work
            else:
                self.result = self.work()
        except Exception as exc:
            self.error = exc


def _row(parent: QWidget, name: str, horizontal: int, vertical: int) -> QHBoxLayout:
    parent.setObjectName(name)
    layout = QHBoxLayout(parent)
    layout.setContentsMargins(horizontal, vertical, horizontal, vertical)
    layout.setSpacing(8)
    return layout


def _button(icon: Any, title: str, fn: Callable[[], Any], *, tool: bool = False) -> Any:
    button = q.TransparentToolButton(icon) if tool else q.TransparentPushButton(icon, title)
    button.setToolTip(title)
    button.setAccessibleName(title)
    button.clicked.connect(lambda: fn())
    return button


class Desktop(QMainWindow):
    def __init__(self, project: Path):
        super().__init__()
        self.project = project.resolve()
        self.recent = RecentFolders(self.project)
        self.configs = (self.recent.folders["configs"] or [self.project / "configs"])[0]
        self.runs = (self.recent.folders["runs"] or [self.project / "runs"])[0]
        self.current = self.configs / "default.json"
        self.selected: Path | None = None
        self.batch: Path | None = None
        self.previous_motion: dict[str, str] = {}
        self.saved_state: tuple[Any, ...] | None = None
        self.job: Job | None = None
        self.folder_popup: Any = None
        self.cancel_requested = False
        self.closing = False
        self.template: dict[str, Any] = {**Experiment(Scene(frame_count=10)).settings(), "psf": {}}
        self.setWindowTitle("TempeProbe  ·  单颗粒仿真")
        self.setWindowIcon(QIcon(str(ICONS / "microscope.png")))
        self.setMinimumSize(950, 570)
        screen = self.screen().availableGeometry()
        self.resize(min(1250, screen.width() - 48), min(865, screen.height() - 72))
        self.move(screen.center() - self.rect().center())
        self.setStyleSheet(STYLE)
        shell = QWidget()
        shell.setObjectName("shell")
        self.setCentralWidget(shell)
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._header())
        layout.addWidget(line())
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.split = QSplitter()
        self.split.setHandleWidth(1)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self._sidebar())
        self.editor = Editor()
        self.editor.setObjectName("form")
        self.editor.modeRequested.connect(self.set_mode)
        self.editor.changed.connect(self._title)
        self.editor.chooseCalibration.connect(self.choose_calibration)
        scroll = q.ScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.editor)
        self.split.addWidget(scroll)
        self.split.setSizes([320, 930])
        self.split.setStretchFactor(1, 1)
        self.pages.addWidget(self.split)
        self.pages.addWidget(self._preferences())
        self.progress = q.ProgressBar(useAni=False)
        self.progress.setCustomBackgroundColor("#dce5e9", "#dce5e9")
        self.progress.setFixedHeight(3)
        layout.addWidget(self.progress)
        self.footer = self._footer()
        layout.addWidget(self.footer)
        shortcuts: dict[str, Callable[[], None]] = {
            "Ctrl+O": self.open_config, "Ctrl+S": self.save,
            "Ctrl+Shift+S": partial(self.save, True), "F5": self.refresh,
        }
        for keys, fn in shortcuts.items():
            QShortcut(QKeySequence(keys), self, fn)
        self.editor.populate(form_values(self.template))
        self.refresh()
        if not self.current.is_file() or not self.load(self.current):
            self.current = self.configs / "untitled.json"
            self._mark_saved()

    @property
    def busy(self) -> bool:
        return self.job is not None

    def _header(self) -> QWidget:
        self.header = QWidget()
        row = _row(self.header, "header", 21, 11)
        mark = text("", "mark")
        mark.setPixmap(QIcon(str(ICONS / "microscope.png")).pixmap(25, 25))
        row.addWidget(mark)
        row.addWidget(text("TempeProbe", "brand"))
        row.addSpacing(8)
        row.addWidget(text("单颗粒仿真", "muted"))
        row.addStretch()
        self.file_tools = QWidget()
        tools = _row(self.file_tools, "tools", 0, 0)
        tools.addWidget(_button(F.FOLDER, "打开配置", self.open_config))
        tools.addWidget(_button(F.SAVE, "保存配置", self.save))
        tools.addWidget(_button(F.SAVE_AS, "另存为", partial(self.save, True)))
        row.addWidget(self.file_tools)
        self.settings_btn = _button(F.SETTING, "软件设置", self.toggle_settings)
        row.addWidget(self.settings_btn)
        return self.header

    def _footer(self) -> QWidget:
        panel = QWidget()
        row = _row(panel, "footer", 22, 12)
        block = QVBoxLayout()
        block.setSpacing(3)
        self.status = text("就绪", "accent")
        self.location = text("", "muted")
        for label in (self.status, self.location):
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            block.addWidget(label)
        row.addLayout(block, 1)
        self.output = _button(F.FOLDER_ADD, "输出目录", lambda: self.folder_menu("runs", self.output))
        row.addWidget(self.output)
        self.start = q.PrimaryPushButton(F.PLAY_SOLID, "开始仿真")
        self.start.setMinimumSize(142, 40)
        self.start.clicked.connect(self.run)
        row.addWidget(self.start)
        return panel

    def _sidebar(self) -> QWidget:
        rail = QWidget()
        rail.setObjectName("rail")
        rail.setMinimumWidth(230)
        rail.setMaximumWidth(550)
        body = QVBoxLayout(rail)
        body.setContentsMargins(12, 14, 12, 12)
        body.setSpacing(8)
        self.config_tree = q.TreeWidget()
        self.history = q.TreeWidget()
        self.config_tree.setRootIsDecorated(False)
        self.config_tree.setMaximumHeight(168)
        self.config_tree.itemClicked.connect(self._pick_config)
        self.config_tree.itemActivated.connect(self._pick_config)
        self.history.currentItemChanged.connect(self._pick_result)
        self.history.itemDoubleClicked.connect(lambda *_: self.load_result())
        self.history.setExpandsOnDoubleClick(False)
        self.config_folder = _button(F.FOLDER, "切换配置目录",
                                     lambda: self.folder_menu("configs", self.config_folder), tool=True)
        for title, tree, tool in (
            ("配置文件", self.config_tree, self.config_folder),
            ("实验记录", self.history, _button(F.SYNC, "刷新列表", self.refresh, tool=True)),
        ):
            head = QHBoxLayout()
            head.addSpacing(6)
            head.addWidget(text(title, "section"))
            head.addStretch()
            head.addWidget(tool)
            body.addLayout(head)
            tree.setHeaderHidden(True)
            tree.setIndentation(18)
            tree.setIconSize(QSize(16, 16))
            tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
            tree.setMinimumHeight(70)
            tree.setBorderVisible(False)
            body.addWidget(tree, 1 if tree is self.config_tree else 3)
            body.addWidget(line())
        self.detail = text("", "muted")
        self.detail.setWordWrap(True)
        self.detail.setMaximumHeight(65)
        self.detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        body.addWidget(self.detail)
        actions = QHBoxLayout()
        self.load_btn = _button(F.DOWNLOAD, "载入参数", self.load_result)
        self.reveal_btn = _button(F.FOLDER, "打开文件夹", self.reveal)
        actions.addWidget(self.load_btn)
        actions.addWidget(self.reveal_btn)
        body.addLayout(actions)
        return rail

    def _preferences(self) -> QWidget:
        page = QWidget()
        body = QVBoxLayout(page)
        body.setContentsMargins(36, 28, 36, 28)
        body.setSpacing(15)
        body.addWidget(text("软件设置", "title"))
        self.paths: dict[str, QLabel] = {}
        for key, title, icon in (("fiji", "Fiji 安装目录", F.APPLICATION),
                                 ("configs", "默认配置目录", F.DOCUMENT), ("runs", "实验输出目录", F.FOLDER)):
            body.addWidget(line())
            row = QHBoxLayout()
            block = QVBoxLayout()
            block.addWidget(text(title, "section"))
            path = self.paths[key] = text("", "muted")
            path.setWordWrap(True)
            path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            block.addWidget(path)
            row.addLayout(block, 1)
            row.addWidget(_button(F.ROTATE, "恢复默认", partial(self.restore_folder, key), tool=True))
            change = q.PushButton(icon, "选择文件夹")
            change.clicked.connect(lambda checked=False, k=key: self.choose_folder(k))
            row.addWidget(change)
            body.addLayout(row)
        self.fiji_status = text("", "muted")
        self.fiji_status.setWordWrap(True)
        body.addWidget(self.fiji_status)
        body.addStretch()
        return page

    def toggle_settings(self) -> None:
        if self.busy:
            return
        show = self.pages.currentIndex() == 0
        self.pages.setCurrentIndex(int(show))
        self.file_tools.setHidden(show)
        self.footer.setHidden(show)
        self.progress.setHidden(show)
        self.settings_btn.setIcon(F.RETURN if show else F.SETTING)
        self.settings_btn.setText("返回实验" if show else "软件设置")
        self.settings_btn.setToolTip(self.settings_btn.text())
        self._paths()

    def _paths(self) -> None:
        for kind, path in [("configs", self.configs), ("runs", self.runs), ("fiji", self.recent.fiji)]:
            self.paths[kind].setText(str(path))
        self.location.setText(f"输出目录  ·  {self.runs}")
        self.location.setToolTip(str(self.runs))
        self.config_folder.setToolTip(f"切换配置目录\n{self.configs}")
        try:
            fiji_tools(self.recent.fiji)
            self.fiji_status.setText("已找到 Fiji、Java、Jython 和 PSF Generator 插件")
        except OSError:
            self.fiji_status.setText("Fiji 组件不完整，请选择含 Java、Jython 和 PSF Generator 插件的 Fiji.app。")

    def confirm(self, title: str, content: str, accept: str = "确定") -> bool:
        box = q.MessageBox(title, content, self)
        box.yesButton.setText(accept)
        box.cancelButton.setText("取消")
        accepted = bool(box.exec())
        box.deleteLater()
        return accepted

    def error(self, reason: Exception) -> None:
        self.status.setText("操作未完成")
        box = q.MessageBox("操作未完成", str(reason), self)
        box.yesButton.setText("关闭")
        box.cancelButton.hide()
        box.exec()
        box.deleteLater()

    def folder_menu(self, kind: str, button: QWidget) -> None:
        if self.folder_popup is not None:
            self.folder_popup.deleteLater()
        menu = q.RoundMenu(parent=self)
        self.folder_popup = menu
        menu.addAction(q.Action(F.FOLDER_ADD, "选择文件夹…", triggered=lambda: self.choose_folder(kind)))
        menu.addSeparator()
        menu.addAction(q.Action(F.HOME, "项目默认目录", triggered=lambda: self.restore_folder(kind)))
        for path in self.recent.folders[kind]:
            if path != self.project / kind:
                action = q.Action(F.FOLDER, str(path))
                action.triggered.connect(lambda checked=False, p=path: self.choose_folder(kind, p))
                menu.addAction(action)
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def restore_folder(self, kind: str) -> None:
        self.choose_folder(kind, default_fiji() if kind == "fiji" else self.project / kind)

    def choose_folder(self, kind: str, folder: Path | None = None) -> None:
        if self.busy:
            return
        if folder is None:
            name = QFileDialog.getExistingDirectory(self, "选择文件夹", self.paths[kind].text())
            if not name:
                return
            folder = Path(name)
        try:
            if kind == "fiji":
                fiji_tools(folder)
            elif kind == "runs" and folder != self.runs:
                if self.editor.mode == "replay":
                    self.set_mode("simulate")
                self.runs, self.selected = folder, None
            elif kind == "configs":
                self.configs = folder
            self.recent.remember(kind, folder)
            self.refresh()
        except ERRORS as exc:
            self.error(exc)

    def refresh(self) -> None:
        if self.busy:
            return
        self._paths()
        with QSignalBlocker(self.config_tree), QSignalBlocker(self.history):
            self.config_tree.clear()
            self.history.clear()
            for path in templates(self.configs):
                item = self._item(self.config_tree, path, F.DOCUMENT)
                if path == self.current:
                    self.config_tree.setCurrentItem(item)
            for folder in batches(self.runs):
                parent = self._item(self.history, folder, F.FOLDER)
                for movie in movies(folder):
                    self._item(parent, movie, F.MOVIE)
                parent.setExpanded(True)
            self._select(self.history, self.selected)
        self._result_label()
        if self.batch and not self.selected:
            self.set_mode("simulate")

    @staticmethod
    def _item(parent: Any, path: Path, icon: Any) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [path.name])
        item.setData(0, ROLE, str(path))
        item.setIcon(0, icon.icon())
        item.setToolTip(0, str(path))
        return item

    @staticmethod
    def _select(tree: Any, path: Path | None) -> None:
        with QSignalBlocker(tree):
            if path:
                flags = Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive
                for item in tree.findItems(path.name, flags, 0):
                    if item.data(0, ROLE) == str(path):
                        tree.setCurrentItem(item)
                        tree.scrollToItem(item)
                        return
            tree.setCurrentItem(None)

    def _pick_config(self, item: QTreeWidgetItem, column: int) -> None:
        path = Path(item.data(column, ROLE))
        if not self.busy and path != self.current and not self.load(path):
            self._select(self.config_tree, self.current)

    def _result_label(self) -> None:
        item = self.history.currentItem()
        self.selected = Path(item.data(0, ROLE)) if item is not None else None
        if self.selected:
            self.detail.setText("\n".join(self.selected.relative_to(self.runs).parts))
        else:
            self.detail.setText("尚未选择实验" if self.history.topLevelItemCount() else "暂无实验记录")
        self.load_btn.setEnabled(self.selected is not None)
        self.reveal_btn.setEnabled(self.selected is not None)

    def _pick_result(self) -> None:
        self._result_label()
        if self.editor.mode == "replay" and self.selected:
            self.set_mode("replay")

    def reveal(self) -> None:
        if self.selected and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.selected))):
            self.error(OSError(f"无法打开文件夹：{self.selected}"))

    def choose_calibration(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "实测 PSF 标定", str(self.configs), "JSON (*.json)")
        if name:
            self.editor.set_calibration(Path(name))

    def open_config(self) -> None:
        if self.busy or self.pages.currentIndex():
            return
        name, _ = QFileDialog.getOpenFileName(self, "打开仿真配置", str(self.configs), "JSON (*.json)")
        if name and self.load(Path(name)) and self.configs == self.current.parent:
            self.recent.remember("configs", self.configs)

    def load_result(self) -> None:
        if self.busy or not self.selected:
            return
        path = self.selected / "motion_config.json"
        self.load(path if path.is_file() else self.selected / "config.json")

    def _form_state(self) -> tuple[Any, ...]:
        return (self.editor.mode, self.batch, self.editor.measured, *self.editor.values().values())

    def _title(self) -> None:
        dirty = self.saved_state is not None and self.saved_state != self._form_state()
        self.editor.filename.setText(self.current.name + ("  •" if dirty else ""))
        self.editor.filename.setToolTip(str(self.current))

    def _mark_saved(self) -> None:
        self.saved_state = self._form_state()
        self._title()

    def _discard(self) -> bool:
        return (self.saved_state is None or self.saved_state == self._form_state()
                or self.confirm("配置未保存", "放弃当前未保存的参数修改？", "放弃修改"))

    def load(self, path: Path) -> bool:
        if self.busy:
            return False
        try:
            template = read_template(path)
            if not self._discard():
                return False
            if path.name == "config.json" and parse_settings(path.read_bytes()).get("psf", {}).get("kind") == "numerical":
                if not self.confirm("历史 PSF", "原片使用旧 MAT 表。将按原波长和 NA 用 PSFGenerator "
                                    "重新生成 Gibson-Lanni 光学模型。", "载入"):
                    return False
            source = None
            if template["mode"] == "replay":
                name = template["replay_batch"]
                source = next((p for p in batches(self.runs) if name == "latest" or p.name == name), None)
                if source is None:
                    raise ValueError(f"未找到要重放的运动批次：{name}")
                motion_values(source)
            values = form_values(template)
        except ERRORS as exc:
            self.error(exc)
            return False
        self.current, self.template = path, template
        self.previous_motion.clear()
        self.batch = None
        self.editor.set_mode("simulate", None)
        self.editor.pixels = template["scene"]["pixels"]
        self.editor.set_calibration(Path(template["psf"]["measured"]) if "measured" in template["psf"] else None)
        self.editor.populate(values)
        if source:
            self.selected = source
        if not path.resolve().is_relative_to(self.runs.resolve()):
            self.configs = path.parent
        self.refresh()
        self.set_mode("replay" if source else "motion" if template["mode"] == "motion" else "simulate")
        self.status.setText("就绪")
        self._mark_saved()
        return True

    def settings(self) -> dict[str, Any]:
        return build_settings(self.template, self.editor.values(), self.editor.mode, self.batch, self.editor.measured)

    def save(self, new: bool = False) -> None:
        if self.busy or self.pages.currentIndex():
            return
        try:
            settings = self.settings()
            path = self.current
            if new or path.is_relative_to(self.runs) or path.name in ("config.json", "motion_config.json"):
                filename, _ = QFileDialog.getSaveFileName(self, "另存实验配置", str(self.configs), "JSON (*.json)")
                if not filename:
                    return
                path = Path(filename)
                if not path.suffix:
                    path = path.with_suffix(".json")
            elif path.exists() and not self.confirm("保存配置", f"更新 {path.name}？", "保存"):
                return
            save_template(path, settings, self.runs)
            self.current, self.configs = path, path.parent
            self._mark_saved()
            self.recent.remember("configs", self.configs)
            self.refresh()
            self.status.setText(f"已保存：{path.name}")
        except ERRORS as exc:
            self.error(exc)

    def set_mode(self, mode: str) -> None:
        if self.busy:
            return
        batch = None
        if mode == "replay":
            try:
                if self.selected is None:
                    folders = batches(self.runs)
                    if not folders:
                        raise ValueError("该目录没有运动档，请先新建仿真或更换输出目录。")
                    self.selected = folders[0]
                    self._select(self.history, self.selected)
                    self._result_label()
                if self.selected is None:
                    raise ValueError("请刷新实验记录后选择轨迹。")
                batch = self.selected if self.selected.parent == self.runs else self.selected.parent
                source = deepcopy(self.template)
                source["scene"].update(motion_values(batch))
                values = form_values(source)
            except ERRORS as exc:
                self.editor.set_mode(self.editor.mode, self.batch)
                if self.batch:
                    self._select(self.history, self.batch)
                    self._result_label()
                self.error(exc)
                return
            if not self.previous_motion:
                before = self.editor.values()
                self.previous_motion = {key: before[key] for key in MOTION_KEYS}
            self.editor.populate({key: values[key] for key in MOTION_KEYS})
        elif self.previous_motion:
            self.editor.populate(self.previous_motion)
            self.previous_motion.clear()
        self.batch = batch
        self.editor.set_mode(mode, batch)
        self.start.setText(RUN_LABELS[mode])

    def _launch(self, task: Job, callback: Callable[[], None]) -> None:
        self.job = task
        task.finished.connect(callback)
        task.finished.connect(task.deleteLater)
        task.progress.connect(self._progress)
        task.start()

    def run(self) -> None:
        if self.job:
            self.cancel_requested = True
            self.job.requestInterruption()
            self.start.setEnabled(False)
            self.status.setText("正在取消，等待当前计算结束…")
            return
        try:
            settings = self.settings()
        except ERRORS as exc:
            self.error(exc)
            return
        self.split.setEnabled(False)
        self.cancel_requested = False
        self.header.setEnabled(False)
        self.output.setEnabled(False)
        self.start.setText("取消任务")
        self.start.setIcon(F.CANCEL)
        self.progress.setValue(0)
        self.status.setText("正在校验运动参数…" if self.editor.mode == "motion" else "正在准备 PSF…")
        prepare = partial(RunPlan.from_settings, settings, self.runs, self.current.parent, fiji_root=self.recent.fiji)
        self._launch(Job(prepare, self), self._prepared)

    @Slot()
    def _prepared(self) -> None:
        assert self.job is not None
        if self.cancel_requested:
            self._finish("已取消")
            return
        if self.job.error:
            self._finish("准备失败", self.job.error)
            return
        plan = self.job.result
        assert plan is not None
        prompt = f"运动档：{plan.motion}\n"
        if plan.movie:
            prompt += f"影片目录：{plan.movie}\n"
        scene = plan.experiment.scene
        prompt += f"\n{scene.frame_count} 帧，曝光 {scene.exposure_s:g} s，帧周期 {scene.frame_interval_s:g} s"
        if not self.confirm("确认运行", prompt, "开始"):
            self._finish("已取消")
            return

        self.status.setText("正在启动…")
        self._launch(Job(plan, self), self._completed)

    @Slot(str, int, int)
    def _progress(self, stage: str, index: int, total: int) -> None:
        if not self.cancel_requested:
            title = "生成运动轨迹" if stage == "motion" else "生成影片"
            self.status.setText(f"{title}   {index} / {total} 帧")
            self.progress.setValue(round(100 * index / total))

    @Slot()
    def _completed(self) -> None:
        assert self.job is not None
        if isinstance(self.job.error, CancelledError):
            self._finish("任务已取消")
        elif self.job.error:
            self._finish("运行失败", self.job.error)
        else:
            plan = self.job.result
            assert plan is not None
            self.selected = plan.movie or plan.motion.parent
            self._finish(f"已完成：{self.selected.name}", done=True)

    def _finish(self, result: str, error: Exception | None = None, *, done: bool = False) -> None:
        self.job = None
        self.progress.setValue(100 if done else 0)
        self.split.setEnabled(True)
        self.header.setEnabled(True)
        self.output.setEnabled(True)
        self.start.setEnabled(True)
        self.start.setIcon(F.PLAY_SOLID)
        self.start.setText(RUN_LABELS[self.editor.mode])
        self.status.setText(result)
        self.refresh()
        if error:
            self.error(error)
        if self.closing:
            self.closing = False
            self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.busy:
            event.ignore()
            if self.closing:
                return
            if self.confirm("任务仍在运行", "取消任务并在当前计算结束后退出？", "取消并退出"):
                # The nested dialog event loop may already have finished the job.
                if self.busy:
                    self.closing = True
                    self.run()
                elif self._discard():
                    event.accept()
        elif self._discard():
            event.accept()
        else:
            event.ignore()


def main(project: Path) -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("TempeProbe")
    translator = q.FluentTranslator(QLocale(QLocale.Language.Chinese))
    app.installTranslator(translator)
    q.setTheme(q.Theme.LIGHT, save=False)
    q.setThemeColor("#087b73", save=False)
    window = Desktop(project)
    window.show()
    sys.exit(app.exec())
