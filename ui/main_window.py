"""Main PyQt5 desktop window for the Sonic Advanced application."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.data_loader import load_sonic_file
from core.monopole_dipole import (
    build_windows,
    depth_bounds,
    extract_velocity_from_spr4,
    extract_velocity_improved,
    get_frame_analysis,
    get_semblance_data,
    nearest_depth_index,
    resolve_window_data,
)
from core.plotting import (
    create_placeholder_figure,
    plot_semblance_figure,
    plot_velocity_comparison_figure,
    plot_velocity_picking_figure,
    plot_waveform_figure,
    plot_window_at_depth,
)
from ui.plot_canvas import PlotCanvas
from utils.messages import workflow_description


WORKFLOWS = [
    "Monopole / Dipole",
    "Cross Dipole",
    "Cycle Skipping",
    "Outlier Detection",
    "Prediction",
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Sonic Advanced")
        self.resize(1440, 920)

        self.data: dict | None = None
        self.selected_file: str | None = None
        self._depth_values: np.ndarray | None = None

        self._build_ui()
        self._connect_signals()
        self._show_placeholder_message()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        nav_panel = QFrame()
        nav_panel.setObjectName("navPanel")
        nav_layout = QVBoxLayout(nav_panel)
        nav_layout.setContentsMargins(12, 12, 12, 12)
        nav_layout.setSpacing(10)

        nav_title = QLabel("Workflows")
        nav_title.setObjectName("panelTitle")
        nav_layout.addWidget(nav_title)

        self.workflow_combo = QComboBox()
        self.workflow_combo.addItems(WORKFLOWS)
        nav_layout.addWidget(self.workflow_combo)
        nav_layout.addStretch(1)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_monopole_page())
        for name in WORKFLOWS[1:]:
            self.stack.addWidget(self._build_placeholder_page(name))

        root_layout.addWidget(nav_panel, 0)
        root_layout.addWidget(self.stack, 1)

        self.setCentralWidget(root)
        self.setStyleSheet(
            """
            QMainWindow { background: #f3f5f7; }
            QFrame#navPanel, QFrame#panel {
                background: white;
                border: 1px solid #d8dde3;
                border-radius: 10px;
            }
            QLabel#title {
                font-size: 24px;
                font-weight: 700;
                color: #152033;
            }
            QLabel#subtitle, QLabel#statusLabel {
                color: #516074;
                font-size: 12px;
            }
            QLabel#panelTitle {
                font-size: 15px;
                font-weight: 600;
                color: #152033;
            }
            QPushButton {
                background: #0b6e4f;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 9px 14px;
                font-weight: 600;
            }
            QPushButton:hover { background: #095a40; }
            QComboBox, QTextEdit {
                border: 1px solid #c7d0da;
                border-radius: 8px;
                padding: 6px;
                background: white;
            }
            """
        )

    def _build_monopole_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        scroll_layout.setSpacing(12)

        header_panel = QFrame()
        header_panel.setObjectName("panel")
        header_layout = QVBoxLayout(header_panel)
        self.title_label = QLabel("Monopole / Dipole Sonic (Isotropic)")
        self.title_label.setObjectName("title")
        self.description_label = QLabel(workflow_description())
        self.description_label.setObjectName("subtitle")
        self.description_label.setWordWrap(True)
        header_layout.addWidget(self.title_label)
        header_layout.addWidget(self.description_label)
        scroll_layout.addWidget(header_panel)

        control_panel = QFrame()
        control_panel.setObjectName("panel")
        control_layout = QVBoxLayout(control_panel)
        control_title = QLabel("Controls")
        control_title.setObjectName("panelTitle")
        control_layout.addWidget(control_title)

        file_row = QHBoxLayout()
        self.open_button = QPushButton("Open Data File")
        self.selected_file_label = QLabel("Selected file: None")
        self.selected_file_label.setObjectName("statusLabel")
        self.selected_file_label.setWordWrap(True)
        file_row.addWidget(self.open_button)
        file_row.addWidget(self.selected_file_label, 1)
        control_layout.addLayout(file_row)

        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("Frame"))
        self.frame_combo = QComboBox()
        self.frame_combo.setEnabled(False)
        frame_row.addWidget(self.frame_combo, 1)
        frame_row.addWidget(QLabel("Wave Mode"))
        self.semblance_combo = QComboBox()
        self.semblance_combo.addItems(["Compressional (SPR4)", "Shear (SPR2)"])
        self.semblance_combo.setEnabled(False)
        frame_row.addWidget(self.semblance_combo, 1)
        control_layout.addLayout(frame_row)

        depth_row = QHBoxLayout()
        depth_row.addWidget(QLabel("Depth"))
        self.depth_slider = QSlider(Qt.Horizontal)
        self.depth_slider.setEnabled(False)
        self.depth_slider.setMinimum(0)
        self.depth_slider.setMaximum(0)
        depth_row.addWidget(self.depth_slider, 1)
        self.depth_value_label = QLabel("N/A")
        depth_row.addWidget(self.depth_value_label)
        control_layout.addLayout(depth_row)

        self.wave_window_checkbox = QCheckBox("Show wave windows")
        self.wave_window_checkbox.setEnabled(False)
        control_layout.addWidget(self.wave_window_checkbox)

        self.status_box = QTextEdit()
        self.status_box.setReadOnly(True)
        self.status_box.setFixedHeight(72)
        control_layout.addWidget(self.status_box)
        scroll_layout.addWidget(control_panel)

        chart_row_top = QHBoxLayout()
        self.semblance_canvas = PlotCanvas()
        self.waveform_canvas = PlotCanvas()
        chart_row_top.addWidget(self.semblance_canvas, 1)
        chart_row_top.addWidget(self.waveform_canvas, 1)
        scroll_layout.addLayout(chart_row_top)

        chart_row_bottom = QHBoxLayout()
        self.window_canvas = PlotCanvas()
        self.velocity_canvas = PlotCanvas()
        self.comparison_canvas = PlotCanvas()
        chart_row_bottom.addWidget(self.window_canvas, 1)
        chart_row_bottom.addWidget(self.velocity_canvas, 1)
        chart_row_bottom.addWidget(self.comparison_canvas, 1)
        scroll_layout.addLayout(chart_row_bottom)

        scroll_layout.addStretch(1)
        scroll_area.setWidget(scroll_content)
        layout.addWidget(scroll_area)
        return page

    def _build_placeholder_page(self, workflow_name: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        panel = QFrame()
        panel.setObjectName("panel")
        panel_layout = QVBoxLayout(panel)

        title = QLabel(workflow_name)
        title.setObjectName("title")
        body = QLabel(f"{workflow_name} has been moved into the desktop shell and is ready for future implementation.")
        body.setWordWrap(True)
        body.setObjectName("subtitle")

        panel_layout.addWidget(title)
        panel_layout.addWidget(body)
        panel_layout.addStretch(1)
        layout.addWidget(panel)
        return page

    def _connect_signals(self) -> None:
        self.workflow_combo.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.open_button.clicked.connect(self._open_file_dialog)
        self.frame_combo.currentIndexChanged.connect(self._on_frame_changed)
        self.depth_slider.valueChanged.connect(self._on_depth_changed)
        self.semblance_combo.currentIndexChanged.connect(self._refresh_visuals)
        self.wave_window_checkbox.toggled.connect(self._refresh_visuals)

    def _show_placeholder_message(self) -> None:
        placeholder = create_placeholder_figure("Open a supported sonic data file to begin.")
        self.semblance_canvas.set_figure(placeholder)
        self.waveform_canvas.set_figure(create_placeholder_figure("Waveform plot will appear here."))
        self.window_canvas.set_figure(create_placeholder_figure("Wave windowing plot will appear here."))
        self.velocity_canvas.set_figure(create_placeholder_figure("Velocity picking plot will appear here."))
        self.comparison_canvas.set_figure(create_placeholder_figure("Velocity comparison plot will appear here."))
        self.status_box.setPlainText("Select a .dlis, .las, or .bin file to load the workflow.")

    def _open_file_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open sonic data file",
            "",
            "Sonic Data (*.dlis *.las *.bin);;All Files (*)",
        )
        if not file_path:
            return

        try:
            self.data = load_sonic_file(file_path)
        except Exception as exc:
            self.data = None
            self._show_error(f"Failed to load file:\n{exc}")
            return

        self.selected_file = file_path
        self.selected_file_label.setText(f"Selected file: {Path(file_path).name}")
        self._populate_frames()

    def _populate_frames(self) -> None:
        if self.data is None:
            return

        frame_names = self.data.get("frame_names", [])
        self.frame_combo.blockSignals(True)
        self.frame_combo.clear()
        self.frame_combo.addItems(frame_names)
        self.frame_combo.blockSignals(False)

        enabled = bool(frame_names)
        self.frame_combo.setEnabled(enabled)
        self.semblance_combo.setEnabled(enabled)
        self.wave_window_checkbox.setEnabled(enabled)

        if not frame_names:
            self.status_box.setPlainText("No frames found in this file.")
            return

        analysis = get_frame_analysis(self.data, frame_names[0])
        if analysis.depth is None:
            self.status_box.setPlainText("Missing depth data.")
            self.depth_slider.setEnabled(False)
            return

        depth_min, depth_max, depth_mid = depth_bounds(analysis.depth)
        self._depth_values = analysis.depth
        self.depth_slider.setEnabled(True)
        self.depth_slider.blockSignals(True)
        self.depth_slider.setMinimum(0)
        self.depth_slider.setMaximum(len(analysis.depth) - 1)
        self.depth_slider.setValue(nearest_depth_index(analysis.depth, depth_mid))
        self.depth_slider.blockSignals(False)
        self.depth_value_label.setText(f"{depth_mid:.2f}")
        self.status_box.setPlainText(
            f"Loaded {len(frame_names)} frame(s).\n"
            f"Depth range: {depth_min:.2f} to {depth_max:.2f}"
        )
        self._on_frame_changed()

    def _on_frame_changed(self) -> None:
        if self.data is None or self.frame_combo.count() == 0:
            return

        selected_frame = self.frame_combo.currentText()
        analysis = get_frame_analysis(self.data, selected_frame)

        if analysis.depth is None or len(analysis.depth) == 0:
            self.depth_slider.setEnabled(False)
            self.status_box.setPlainText("Missing depth data.")
            return

        previous_depth = None
        if self._depth_values is not None and len(self._depth_values) > 0:
            previous_index = min(self.depth_slider.value(), len(self._depth_values) - 1)
            previous_depth = float(self._depth_values[previous_index])

        self._depth_values = analysis.depth
        target_depth = previous_depth if previous_depth is not None else float(analysis.depth[len(analysis.depth) // 2])
        target_index = nearest_depth_index(analysis.depth, target_depth)

        self.depth_slider.setEnabled(True)
        self.depth_slider.blockSignals(True)
        self.depth_slider.setMinimum(0)
        self.depth_slider.setMaximum(len(analysis.depth) - 1)
        self.depth_slider.setValue(target_index)
        self.depth_slider.blockSignals(False)
        self.depth_value_label.setText(f"{float(analysis.depth[target_index]):.2f}")

        self._refresh_visuals()

    def _on_depth_changed(self, slider_index: int) -> None:
        if self._depth_values is None or len(self._depth_values) == 0:
            self.depth_value_label.setText("N/A")
            return

        slider_index = max(0, min(slider_index, len(self._depth_values) - 1))
        self.depth_value_label.setText(f"{float(self._depth_values[slider_index]):.2f}")
        self._refresh_visuals()

    def _refresh_visuals(self) -> None:
        if self.data is None or self.frame_combo.count() == 0:
            return

        selected_frame = self.frame_combo.currentText()
        analysis = get_frame_analysis(self.data, selected_frame)

        if analysis.depth is None:
            self.status_box.setPlainText("Missing depth data.")
            return

        self._depth_values = analysis.depth
        self.depth_slider.blockSignals(True)
        self.depth_slider.setMaximum(len(analysis.depth) - 1)
        self.depth_slider.blockSignals(False)
        depth_index = self.depth_slider.value()
        if depth_index >= len(analysis.depth):
            depth_index = len(analysis.depth) - 1
            self.depth_slider.blockSignals(True)
            self.depth_slider.setValue(depth_index)
            self.depth_slider.blockSignals(False)

        selected_depth = float(analysis.depth[depth_index])
        self.depth_value_label.setText(f"{selected_depth:.2f}")

        self._update_semblance_plot(analysis, self.semblance_combo.currentText())
        self._update_waveform_plot(analysis.waveform, depth_index, selected_depth)
        self._update_window_plot(selected_frame, selected_depth)
        self._update_velocity_plots(analysis)

    def _update_semblance_plot(self, analysis, semblance_label: str) -> None:
        selected_spr, slowness_axis, error_message = get_semblance_data(
            analysis.depth,
            analysis.spr2,
            analysis.spr4,
            analysis.slowness,
            semblance_label,
        )
        if error_message:
            self.semblance_canvas.set_figure(create_placeholder_figure(error_message))
            return

        self.semblance_canvas.set_figure(
            plot_semblance_figure(analysis.depth, selected_spr, slowness_axis)
        )

    def _update_waveform_plot(
        self,
        waveform: np.ndarray | None,
        depth_index: int,
        selected_depth: float,
    ) -> None:
        if waveform is None:
            self.waveform_canvas.set_figure(create_placeholder_figure("PWF2 missing"))
            return

        wf_depth = waveform[depth_index]
        self.waveform_canvas.set_figure(
            plot_waveform_figure(wf_depth, title=f"PWF2 at Depth = {selected_depth:.2f}")
        )

    def _update_window_plot(self, selected_frame: str, selected_depth: float) -> None:
        if not self.wave_window_checkbox.isChecked():
            self.window_canvas.set_figure(create_placeholder_figure("Enable 'Show wave windows' to display this panel."))
            return

        window_data = resolve_window_data(self.data, selected_frame)
        if window_data is None:
            self.window_canvas.set_figure(create_placeholder_figure("Windowing data is not available."))
            return

        if any(window_data.get(key) is None for key in ("depth", "pwf2", "t1r2", "t2r2")):
            self.window_canvas.set_figure(create_placeholder_figure("Windowing data is incomplete."))
            return

        window_depth = np.asarray(window_data["depth"])
        pwf2 = np.asarray(window_data["pwf2"])
        window_index = nearest_depth_index(window_depth, selected_depth)

        try:
            windows = build_windows(window_data)
        except ValueError as exc:
            self.window_canvas.set_figure(create_placeholder_figure(str(exc)))
            return

        self.window_canvas.set_figure(
            plot_window_at_depth(
                pwf2[window_index],
                float(window_depth[window_index] * 0.00254),
                windows,
            )
        )

    def _update_velocity_plots(self, analysis) -> None:
        if analysis.spr4 is None:
            self.velocity_canvas.set_figure(create_placeholder_figure("SPR4 not available for velocity picking"))
            self.comparison_canvas.set_figure(create_placeholder_figure("DTCO/DTSM or SPR4 not available for comparison"))
            return

        vp, vs = extract_velocity_from_spr4(analysis.depth, analysis.spr4)
        self.velocity_canvas.set_figure(
            plot_velocity_picking_figure(analysis.depth, vp, vs)
        )

        if any(value is None for value in (analysis.dtco, analysis.dtsm)):
            self.comparison_canvas.set_figure(
                create_placeholder_figure("DTCO/DTSM or SPR4 not available for comparison")
            )
            return

        vp_tool = 1e6 / analysis.dtco
        vs_tool = 1e6 / analysis.dtsm
        vp_spr, vs_spr = extract_velocity_improved(analysis.spr4, analysis.dtco, analysis.dtsm)
        self.comparison_canvas.set_figure(
            plot_velocity_comparison_figure(analysis.depth, vp_tool, vs_tool, vp_spr, vs_spr)
        )

    def _show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Error", message)
        self.status_box.setPlainText(message.replace("\n", " "))
