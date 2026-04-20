"""Reusable matplotlib canvas widget for PyQt5."""

from __future__ import annotations

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg

from core.plotting import create_placeholder_figure


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None):
        self._figure = create_placeholder_figure("Awaiting data.")
        super().__init__(self._figure)
        self.setParent(parent)

    def set_figure(self, figure) -> None:
        self._figure = figure
        self.figure = figure
        self.draw_idle()
