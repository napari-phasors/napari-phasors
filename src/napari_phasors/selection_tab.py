import contextlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Wedge
from napari.layers import Labels
from napari.utils import DirectLabelColormap
from phasorpy.cluster import phasor_cluster_gmm, phasor_cluster_kmeans
from phasorpy.cursor import (
    mask_from_circular_cursor,
    mask_from_elliptic_cursor,
    mask_from_polar_cursor,
)
from qtpy.QtCore import QPointF, QSize, Qt, Signal
from qtpy.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QValidator,
)
from qtpy.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QToggleSwitch

from ._canvas import (
    DEFAULT_BRUSH_SIZE_PX,
    DEFAULT_MANUAL_COLORS,
    _make_selector_icon,
)
from ._utils import (
    CollapsibleSection,
    CurrentPageStackedWidget,
    StatisticsTableWidget,
    active_selection_region,
    analysis_layer_name,
    analysis_section_stylesheet,
    batched_layer_updates,
    colormap_to_dict,
    make_section,
    make_slider_spin_row,
    make_trash_button,
    set_layer_visible,
    setup_primary_button,
    split_analysis_layer_name,
    write_rows_to_csv,
)

#: Default outline of the cursors drawn on the phasor plot.
DEFAULT_CURSOR_OUTLINE_WIDTH = 2.0
DEFAULT_CURSOR_OUTLINE_ALPHA = 1.0


def _make_eye_icon(color, size=18, crossed=False):
    """Return a simple grey eye-outline ``QIcon`` drawn in ``color``.

    The eye is an almond outline with a small pupil, stroked (not filled).
    When ``crossed`` is True a diagonal slash is drawn across it (the
    standard "hidden" eye), keeping the same colour as the plain eye.
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidthF(1.4)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    margin = size * 0.14
    mid_y = size / 2.0
    path = QPainterPath()
    path.moveTo(margin, mid_y)
    path.quadTo(size / 2.0, margin, size - margin, mid_y)  # upper lid
    path.quadTo(size / 2.0, size - margin, margin, mid_y)  # lower lid
    painter.drawPath(path)

    pupil_r = size * 0.16
    painter.drawEllipse(QPointF(size / 2.0, mid_y), pupil_r, pupil_r)

    if crossed:
        painter.drawLine(
            QPointF(margin, size - margin),
            QPointF(size - margin, margin),
        )

    painter.end()
    return QIcon(pixmap)


ROW_STYLE = (
    "QFrame#cursorRow {"
    "  border: 1px solid rgba(128, 128, 128, 0.35);"
    "  border-radius: 4px;"
    "}"
    'QFrame#cursorRow[selected="true"] {'
    "  border: 1px solid rgba(108, 158, 217, 0.9);"
    "  background-color: rgba(108, 158, 217, 0.12);"
    "}"
)


class ColorButton(QPushButton):
    """A button that displays a color and opens a color dialog when clicked."""

    color_changed = Signal(QColor)
    """Signal emitted with the new QColor when the color is changed."""

    def __init__(self, color=None, parent=None):
        """Initialize the ColorButton."""
        super().__init__(parent)
        self._color = color or QColor(255, 0, 0)
        self.setFixedSize(25, 25)
        self._update_style()
        self.clicked.connect(self._on_clicked)

    def _update_style(self):
        """Update the button style to show the current color."""
        self.setStyleSheet(
            f"background-color: {self._color.name()}; "
            f"border: 1px solid #555; border-radius: 3px;"
        )

    def _on_clicked(self):
        """Open a color dialog when clicked."""
        color = QColorDialog.getColor(self._color, self, "Select Color")
        if color.isValid():
            self._color = color
            self._update_style()
            self.color_changed.emit(color)

    def color(self):
        """Return the current color."""
        return self._color

    def set_color(self, color):
        """Set the current color."""
        self._color = color
        self._update_style()


class ClickableFrame(QFrame):
    """A ``QFrame`` that emits ``clicked`` when pressed with the left button."""

    clicked = Signal()

    def mousePressEvent(self, event):
        """Emit ``clicked`` for left-button presses, then defer to the base."""
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


def selection_statistics_row(name, description, color, layer, count, total):
    """Return one row of the Selection Statistics table.

    ``total`` is the number of valid pixels of ``layer``, so ``% Pixels``
    is the share of that layer alone rather than of every layer pooled.
    """
    return {
        "Selection": name,
        "Description": description,
        "Color": color.name(),
        "Layer": layer,
        "Pixels": int(count),
        "% Pixels": 100.0 * count / total if total else float("nan"),
    }


def _publish_selection_statistics(parent_widget):
    """Show the active selection mode's rows in the statistics table."""
    selection_tab = getattr(parent_widget, "selection_tab", None)
    if selection_tab is not None:
        selection_tab.refresh_statistics_table()


class SelectionStatisticsWidget(QWidget):
    """Statistics page listing each selection's pixels layer by layer.

    The Selection tab pools every selected layer into one count per
    cursor, cluster or manual class; this table splits those counts into
    one row per (selection, layer), with the selection's description and
    color alongside.
    """

    COLUMNS = [
        "Selection",
        "Description",
        "Color",
        "Layer",
        "Pixels",
        "% Pixels",
    ]

    def __init__(self, parent=None):
        """Build the table and its CSV export button."""
        super().__init__(parent)
        self.setMinimumWidth(300)
        self.rows = []

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(2)

        self.section = CollapsibleSection(
            "Selection Statistics per Layer",
            initially_collapsed=False,
            text_color="white",
        )
        self.table = StatisticsTableWidget()
        self.table.setColumnCount(len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setColumnWidth(1, 220)
        self.section.add_widget(self.table)
        main_layout.addWidget(self.section)

        self.export_csv_button = QPushButton("Export Table as CSV")
        self.export_csv_button.setMinimumWidth(140)
        self.export_csv_button.setEnabled(False)
        self.export_csv_button.clicked.connect(self._export_csv)
        main_layout.addWidget(self.export_csv_button)

        main_layout.addStretch()

    def update_rows(self, rows):
        """Show *rows*, as built by :func:`selection_statistics_row`."""
        self.rows = list(rows)
        self.table.setRowCount(len(self.rows))
        for index, row in enumerate(self.rows):
            for col, column in enumerate(self.COLUMNS):
                value = row[column]
                if column in StatisticsTableWidget.COUNT_COLUMNS:
                    value = StatisticsTableWidget.format_statistic(
                        column, value
                    )
                item = QTableWidgetItem(str(value))
                if column == "Color":
                    item.setBackground(QColor(row["Color"]))
                self.table.setItem(index, col, item)
        self.export_csv_button.setEnabled(bool(self.rows))

    def _export_csv(self):
        """Write the rows shown to a CSV file chosen by the user."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Selection Statistics as CSV", "", "CSV Files (*.csv)"
        )
        if not file_path:
            return
        if not file_path.endswith(".csv"):
            file_path += ".csv"
        write_rows_to_csv(file_path, self.rows, float_format="{:.4f}")


class SelectionWidget(QWidget):
    """
    Widget for interactive phasor selection using the cursor in napari.

    Provides:
      - A dropdown to manage and select manual or custom selection IDs
      - Manual selection mode for free-form selection
      - Circular cursor selection mode for defining circular ROIs

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    parent : QWidget, optional
        The parent widget (typically the main PlotterWidget).

    Notes
    -----
    This widget is designed to be used as a tab within the main PlotterWidget.

    """

    def __init__(self, viewer, parent=None):
        """Initialize the SelectionWidget."""
        super().__init__()
        self.parent_widget = parent
        self.viewer = viewer
        #: Per-layer rows of the manual classes for the statistics table.
        self.manual_statistics_rows = []

        # Main layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setStyleSheet(analysis_section_stylesheet())

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        layout.addWidget(scroll_area)

        content = QWidget()
        scroll_area.setWidget(content)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # Selection mode combobox at the top: a bold label + the combobox on a
        # single borderless row (no section title).
        mode_box = QWidget()
        mode_box.setLayout(QVBoxLayout())
        mode_box.layout().setContentsMargins(0, 0, 0, 0)
        mode_layout = QHBoxLayout()
        mode_label = QLabel("Selection Mode:")
        mode_label.setStyleSheet("font-weight: 600;")
        mode_layout.addWidget(mode_label)
        self.selection_mode_combobox = QComboBox()
        self.selection_mode_combobox.addItems(
            [
                "Cursor Selection",
                "Automatic Clustering",
                "Manual Selection",
            ]
        )
        mode_layout.addWidget(self.selection_mode_combobox, 1)
        mode_box.layout().addLayout(mode_layout)
        content_layout.addWidget(mode_box)

        # Stacked widget to switch between modes
        self.stacked_widget = CurrentPageStackedWidget()
        content_layout.addWidget(self.stacked_widget)

        # === Manual Selection Mode Widget ===
        self.manual_selection_widget = QWidget()
        manual_layout = QVBoxLayout(self.manual_selection_widget)
        manual_layout.setContentsMargins(0, 0, 0, 0)

        # Build the manual-selection controls programmatically.
        self.selection_input_widget = self._build_selection_input_widget()
        manual_layout.addWidget(self.selection_input_widget)

        # Add default items to the selection id combobox
        self.selection_input_widget.phasor_selection_id_combobox.addItem(
            "None"
        )
        self.selection_input_widget.phasor_selection_id_combobox.addItem(
            "MANUAL SELECTION #1"
        )

        # Initialize the current selection id to match the default
        self._current_selection_id = "None"
        self.selection_id = "None"
        self._phasors_selected_layer = None

        # Connect to signals for user-initiated selection changes only.
        # Use activated (user clicks dropdown) + editingFinished (user
        # types in line edit).  Do NOT use currentIndexChanged — it fires
        # on programmatic changes too, causing duplicate callbacks.
        self.selection_input_widget.phasor_selection_id_combobox.activated.connect(
            self.on_selection_id_changed
        )
        if hasattr(
            self.selection_input_widget.phasor_selection_id_combobox,
            "lineEdit",
        ):
            line_edit = (
                self.selection_input_widget.phasor_selection_id_combobox.lineEdit()
            )
            if line_edit:
                line_edit.editingFinished.connect(self.on_selection_id_changed)

        # Manual selections state and default Selection 1
        self._manual_selections = []
        self._selected_class_id = 1
        self._add_manual_selection(1)

        # Connect drawing selector signals if canvas_widget is available
        if (
            self.parent_widget is not None
            and hasattr(self.parent_widget, "canvas_widget")
            and self.parent_widget.canvas_widget is not None
            and hasattr(
                self.parent_widget.canvas_widget, "selector_changed_signal"
            )
        ):
            self.parent_widget.canvas_widget.selector_changed_signal.connect(
                self._sync_tool_buttons
            )

        # === Cursor Selection Mode Widget (index 0) ===
        self.cursor_selection_widget = CursorSelectionWidget(
            viewer, self.parent_widget
        )
        self.stacked_widget.addWidget(self.cursor_selection_widget)

        # === Automatic Clustering Mode Widget (index 1) ===
        self.automatic_clustering_widget = AutomaticClusteringWidget(
            viewer, self.parent_widget
        )
        self.stacked_widget.addWidget(self.automatic_clustering_widget)

        # === Manual Selection Mode Widget (index 2) ===
        self.stacked_widget.addWidget(self.manual_selection_widget)

        # The run row of whichever mode is showing, pinned under the scroll
        # area rather than scrolling away with the mode's own settings.
        self._run_row_stack = CurrentPageStackedWidget()
        self._run_row_stack.addWidget(self.cursor_selection_widget.run_row)
        self._run_row_stack.addWidget(self.automatic_clustering_widget.run_row)
        # Manual selection has no analysis to run.
        self._run_row_stack.addWidget(QWidget())
        # A stacked widget grows into whatever space is going; this one is a
        # single row of buttons, so it is pinned to its own height and the
        # scroll area above it keeps the rest.
        self._run_row_stack.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Fixed
        )
        layout.addWidget(self._run_row_stack)
        layout.setStretch(0, 1)
        self._sync_run_row(0)

        # Connect mode change
        self.selection_mode_combobox.currentIndexChanged.connect(
            self._on_selection_mode_changed
        )

    EYE_COLOR = "white"

    def _build_selection_input_widget(self):
        """Build the manual-selection controls programmatically.

        Creates a scroll area with:
          - Phasor Selection ID dropdown and refresh button
          - Drawing Tools toolbar (Lasso, Ellipse, Rectangle, Brush,
            Eraser) plus the brush size slider
          - Selections list with color picker, stats, visibility, delete,
            and an "+ Add Selection" button.
        """
        widget = QWidget()
        outer = QVBoxLayout(widget)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea()
        scroll_area.setMinimumHeight(130)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)

        contents = QWidget()
        contents.setObjectName("scrollAreaWidgetContents")
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # 1. Phasor Selection ID section
        id_box, id_box_layout = make_section("Phasor Selection ID")
        id_row = QHBoxLayout()
        id_row.setContentsMargins(0, 0, 0, 0)
        id_row.setSpacing(4)
        widget.phasor_selection_id_combobox = QComboBox()
        widget.phasor_selection_id_combobox.setEditable(True)
        widget.phasor_selection_id_combobox.setToolTip(
            "Choose or type new text to edit different selection layers."
        )
        id_row.addWidget(widget.phasor_selection_id_combobox, 1)

        self.refresh_selection_button = QPushButton()
        self.refresh_selection_button.setIcon(
            self.refresh_selection_button.style().standardIcon(
                QStyle.SP_BrowserReload
            )
        )
        self.refresh_selection_button.setMaximumWidth(35)
        self.refresh_selection_button.setToolTip(
            "Refresh phasor selection layers."
        )
        self.refresh_selection_button.clicked.connect(
            self._on_refresh_selection_clicked
        )
        id_row.addWidget(self.refresh_selection_button)
        id_box_layout.addLayout(id_row)
        layout.addWidget(id_box)

        # 2. Drawing Tools section
        tools_box, tools_layout = make_section("Drawing Tools")
        tools_row = QHBoxLayout()
        tools_row.setContentsMargins(0, 0, 0, 0)
        tools_row.setSpacing(6)

        self.selection_tool_buttons = {}
        for name, shape, tooltip in [
            (
                "LASSO",
                "lasso",
                "Lasso selection tool: draw free-form region on phasor plot",
            ),
            (
                "ELLIPSE",
                "ellipse",
                "Ellipse selection tool: click & drag ellipse, right-click to apply",
            ),
            (
                "RECTANGLE",
                "rectangle",
                "Rectangle selection tool: click & drag rectangle, right-click to apply",
            ),
            (
                "BRUSH",
                "brush",
                (
                    "Brush tool: click & drag to paint the selected class "
                    "onto the phasor plot"
                ),
            ),
            (
                "ERASER",
                "eraser",
                (
                    "Eraser tool: click & drag to clear the selection "
                    "under the cursor"
                ),
            ),
        ]:
            btn = QToolButton()
            btn.setCheckable(True)
            btn.setIcon(_make_selector_icon(shape))
            btn.setIconSize(QSize(20, 20))
            btn.setFixedSize(28, 28)
            btn.setToolTip(tooltip)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(
                "QToolButton {"
                "  border: 1px solid rgba(128, 128, 128, 0.35);"
                "  border-radius: 4px;"
                "  padding: 2px;"
                "  background: transparent;"
                "}"
                "QToolButton:hover {"
                "  border: 1px solid rgba(128, 128, 128, 0.6);"
                "  background-color: rgba(128, 128, 128, 0.15);"
                "}"
                "QToolButton:checked {"
                "  border: 1px solid rgba(0, 193, 140, 0.9);"
                "  background-color: rgba(0, 193, 140, 0.25);"
                "}"
            )
            btn.clicked.connect(
                lambda checked, n=name: self._on_tool_btn_clicked(n)
            )
            tools_row.addWidget(btn)
            self.selection_tool_buttons[name] = btn

        tools_row.addStretch()
        tools_layout.addLayout(tools_row)

        # Brush size, only meaningful while a painting tool is active.
        self.brush_size_row = QWidget()
        brush_row = QHBoxLayout(self.brush_size_row)
        brush_row.setContentsMargins(0, 0, 0, 0)
        brush_row.setSpacing(6)
        brush_row.addWidget(QLabel("Size:"))
        self.brush_size_slider = QSlider(Qt.Horizontal)
        self.brush_size_slider.setMinimum(2)
        self.brush_size_slider.setMaximum(64)
        self.brush_size_slider.setValue(int(DEFAULT_BRUSH_SIZE_PX))
        self.brush_size_slider.setToolTip(
            "Diameter of the brush and eraser, in screen pixels."
        )
        self.brush_size_slider.valueChanged.connect(
            self._on_brush_size_changed
        )
        brush_row.addWidget(self.brush_size_slider, 1)
        self.brush_size_value_label = QLabel(
            f"{int(DEFAULT_BRUSH_SIZE_PX)} px"
        )
        self.brush_size_value_label.setMinimumWidth(38)
        self.brush_size_value_label.setAlignment(
            Qt.AlignRight | Qt.AlignVCenter
        )
        brush_row.addWidget(self.brush_size_value_label)
        self.brush_size_row.setVisible(False)
        tools_layout.addWidget(self.brush_size_row)

        layout.addWidget(tools_box)

        # 3. Selections section
        selections_box, selections_box_layout = make_section("Selections")

        self._manual_rows_container = QWidget()
        self._manual_rows_layout = QVBoxLayout(self._manual_rows_container)
        self._manual_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._manual_rows_layout.setSpacing(4)
        selections_box_layout.addWidget(self._manual_rows_container)

        self.add_manual_selection_button = QPushButton("+ Add Selection")
        self.add_manual_selection_button.setToolTip(
            "Add a new selection class."
        )
        self.add_manual_selection_button.clicked.connect(
            lambda: self._add_manual_selection()
        )
        selections_box_layout.addWidget(self.add_manual_selection_button)
        layout.addWidget(selections_box)

        # Hints
        hints = [
            "• Select a drawing tool and draw on the phasor plot.",
            "• Right-click to apply rectangular or elliptical selections.",
            "• Brush paints and eraser clears while you drag.",
            "• Click a selection row to draw with that class.",
        ]
        hints_label = QLabel("\n".join(hints))
        hints_label.setStyleSheet("color: gray; font-size: 11px;")
        hints_label.setWordWrap(True)
        layout.addWidget(hints_label)

        layout.addStretch()
        scroll_area.setWidget(contents)
        outer.addWidget(scroll_area)
        return widget

    def _on_tool_btn_clicked(self, name: str):
        """Handle drawing tool button click in the Manual Selection tab."""
        btn = self.selection_tool_buttons.get(name)
        checked = btn is not None and btn.isChecked()
        self._update_brush_size_visibility(name if checked else "")
        if (
            self.parent_widget is None
            or not hasattr(self.parent_widget, "canvas_widget")
            or self.parent_widget.canvas_widget is None
        ):
            return
        cw = self.parent_widget.canvas_widget
        if checked and name.upper() == "BRUSH":
            brush = cw.selectors.get("BRUSH")
            if brush is not None and hasattr(brush, "color"):
                curr_sel = next(
                    (
                        s
                        for s in self._manual_selections
                        if s.get("class_id") == self._selected_class_id
                    ),
                    None,
                )
                if curr_sel and "color" in curr_sel:
                    brush.color = curr_sel["color"]
        cw.active_selector = name if checked else None

    def _update_brush_size_visibility(self, active_name: str):
        """Show the size slider only while a painting tool is active."""
        row = getattr(self, "brush_size_row", None)
        if row is not None:
            row.setVisible((active_name or "").upper() in ("BRUSH", "ERASER"))

    def _on_brush_size_changed(self, value: int):
        """Propagate the size slider to the canvas brush and eraser."""
        self.brush_size_value_label.setText(f"{int(value)} px")
        cw = getattr(self.parent_widget, "canvas_widget", None)
        if cw is not None and hasattr(cw, "brush_size"):
            cw.brush_size = float(value)

    def _sync_tool_buttons(self, active_name: str):
        """Synchronize tab drawing tool buttons with canvas active selector."""
        active_upper = (active_name or "").upper()
        for name, btn in getattr(self, "selection_tool_buttons", {}).items():
            is_active = name == active_upper
            if btn.isChecked() != is_active:
                btn.blockSignals(True)
                btn.setChecked(is_active)
                btn.blockSignals(False)
        self._update_brush_size_visibility(active_upper)
        if active_upper == "BRUSH":
            cw = getattr(self.parent_widget, "canvas_widget", None)
            if cw is not None:
                brush = cw.selectors.get("BRUSH")
                if brush is not None and hasattr(brush, "color"):
                    curr_sel = next(
                        (
                            s
                            for s in self._manual_selections
                            if s.get("class_id") == self._selected_class_id
                        ),
                        None,
                    )
                    if curr_sel and "color" in curr_sel:
                        brush.color = curr_sel["color"]

    def _add_manual_selection(self, class_id=None, color=None, visible=True):
        """Add a new manual selection class row."""
        if class_id is None:
            existing_ids = {s["class_id"] for s in self._manual_selections}
            class_id = 1
            while class_id in existing_ids:
                class_id += 1

        if color is None:
            color = DEFAULT_MANUAL_COLORS[
                (class_id - 1) % len(DEFAULT_MANUAL_COLORS)
            ]

        selection = {
            "class_id": class_id,
            "color": color,
            "visible": visible,
        }
        self._build_manual_row(selection)
        self._manual_selections.append(selection)
        self._select_manual_row(selection)
        self._update_manual_colormaps()
        self._update_manual_selection_statistics()
        return selection

    def _build_manual_row(self, selection):
        """Construct a compact list row for a manual selection class."""
        frame = ClickableFrame()
        frame.setObjectName("cursorRow")
        frame.setStyleSheet(ROW_STYLE)
        frame.setToolTip(
            f"Click to select Selection {selection['class_id']} and draw with this class."
        )
        frame.setCursor(Qt.PointingHandCursor)
        row_layout = QHBoxLayout(frame)
        row_layout.setContentsMargins(6, 2, 4, 2)
        row_layout.setSpacing(6)

        number_label = QLabel(f"Selection {selection['class_id']}")
        number_label.setStyleSheet("font-weight: 600;")

        color_button = ColorButton(selection["color"])
        color_button.setToolTip("Color of this selection class.")

        count_label = QLabel("-")
        count_label.setAlignment(Qt.AlignCenter)
        count_label.setMinimumWidth(45)
        count_label.setToolTip("Number of pixels inside this selection class.")

        percentage_label = QLabel("-")
        percentage_label.setAlignment(Qt.AlignCenter)
        percentage_label.setMinimumWidth(40)
        percentage_label.setToolTip(
            "Percentage of valid pixels inside this selection class."
        )

        n_label = QLabel("n:")
        n_label.setToolTip("Number of pixels inside this selection class.")
        pct_label = QLabel("%:")
        pct_label.setToolTip(
            "Percentage of valid pixels inside this selection class."
        )

        visibility_button = QPushButton()
        visibility_button.setFixedSize(25, 25)
        visibility_button.setIconSize(QSize(18, 18))

        remove_button = make_trash_button(
            f"Remove Selection {selection['class_id']} and clear its pixels.",
            size=25,
        )

        row_layout.addWidget(number_label)
        row_layout.addWidget(color_button)
        row_layout.addStretch()
        row_layout.addWidget(n_label)
        row_layout.addWidget(count_label)
        row_layout.addWidget(pct_label)
        row_layout.addWidget(percentage_label)
        row_layout.addWidget(visibility_button)
        row_layout.addWidget(remove_button)

        selection.update(
            {
                "row": frame,
                "number_label": number_label,
                "color_button": color_button,
                "count_label": count_label,
                "percentage_label": percentage_label,
                "visibility_button": visibility_button,
                "remove_button": remove_button,
            }
        )

        self._manual_rows_layout.addWidget(frame)
        self._update_manual_visibility_button(selection)

        # Wire signals
        frame.clicked.connect(lambda s=selection: self._select_manual_row(s))
        color_button.color_changed.connect(
            lambda col, s=selection: self._on_manual_color_changed(s, col)
        )
        visibility_button.clicked.connect(
            lambda _=False, s=selection: self._toggle_manual_visibility(s)
        )
        remove_button.clicked.connect(
            lambda _=False, s=selection: self._remove_manual_selection(s)
        )

    def _select_manual_row(self, selection):
        """Select a manual selection row and set it as the active drawing class."""
        if selection is not None and selection not in self._manual_selections:
            return
        self._selected_class_id = selection["class_id"] if selection else 1
        for s in self._manual_selections:
            selected = s is selection
            row = s["row"]
            if row.property("selected") != selected:
                row.setProperty("selected", selected)
                row.style().unpolish(row)
                row.style().polish(row)

        if (
            self.parent_widget is not None
            and hasattr(self.parent_widget, "canvas_widget")
            and self.parent_widget.canvas_widget is not None
        ):
            cw = self.parent_widget.canvas_widget
            for sel in cw.selectors.values():
                sel.class_value = self._selected_class_id
            brush = cw.selectors.get("BRUSH")
            if brush is not None and hasattr(brush, "color"):
                color = selection.get("color") if selection else None
                if color is not None:
                    brush.color = color
            if hasattr(cw, "class_spinbox"):
                cw.class_spinbox.value = self._selected_class_id

    def _on_manual_color_changed(self, selection, new_color):
        """Handle color change from ColorButton."""
        selection["color"] = new_color
        self._update_manual_colormaps()
        if (
            selection.get("class_id") == self._selected_class_id
            and self.parent_widget is not None
            and hasattr(self.parent_widget, "canvas_widget")
            and self.parent_widget.canvas_widget is not None
        ):
            cw = self.parent_widget.canvas_widget
            brush = cw.selectors.get("BRUSH")
            if brush is not None and hasattr(brush, "color"):
                brush.color = new_color

    def _toggle_manual_visibility(self, selection):
        """Toggle show/hide state of a manual selection class."""
        selection["visible"] = not selection.get("visible", True)
        self._update_manual_visibility_button(selection)
        self._update_manual_colormaps()
        self._update_manual_selection_statistics()

    def _update_manual_visibility_button(self, selection):
        """Update eye icon and tooltip according to visibility."""
        btn = selection["visibility_button"]
        is_visible = selection.get("visible", True)
        btn.setIcon(_make_eye_icon(self.EYE_COLOR, crossed=not is_visible))
        if is_visible:
            btn.setToolTip(
                f"Selection {selection['class_id']} is visible. Click to hide."
            )
        else:
            btn.setToolTip(
                f"Selection {selection['class_id']} is hidden. Click to show."
            )

    def _remove_manual_selection(self, selection):
        """Remove a manual selection class and reset its pixels in layers."""
        class_id = selection["class_id"]
        selected_layers = self._get_selected_layers()
        for layer in selected_layers:
            if (
                "settings" in layer.metadata
                and "selections" in layer.metadata["settings"]
                and "manual_selections"
                in layer.metadata["settings"]["selections"]
                and self.selection_id
                in layer.metadata["settings"]["selections"][
                    "manual_selections"
                ]
            ):
                s_map = layer.metadata["settings"]["selections"][
                    "manual_selections"
                ][self.selection_id]
                s_map[s_map == class_id] = 0

        self.update_phasors_layer()

        if self.is_manual_selection_mode():
            self.update_phasor_plot_with_selection_id(self.selection_id)

        selection["row"].setParent(None)
        selection["row"].deleteLater()
        if selection in self._manual_selections:
            self._manual_selections.remove(selection)

        if not self._manual_selections:
            self._add_manual_selection(class_id=1)
        else:
            if self._selected_class_id == class_id:
                self._select_manual_row(self._manual_selections[0])

        self._update_manual_colormaps()
        self._update_manual_selection_statistics()

    def _update_manual_colormaps(self):
        """Synchronize custom colors and visibility to canvas artists and napari labels."""
        if not self._manual_selections:
            return

        max_id = max(
            (s["class_id"] for s in self._manual_selections), default=1
        )
        rgba_list = [(0.0, 0.0, 0.0, 0.0)] * (max_id + 1)
        color_dict = {None: (0.0, 0.0, 0.0, 0.0), 0: (0.0, 0.0, 0.0, 0.0)}

        for sel in self._manual_selections:
            cid = sel["class_id"]
            c = sel["color"]
            if sel.get("visible", True):
                rgba = (c.redF(), c.greenF(), c.blueF(), 1.0)
            else:
                rgba = (0.0, 0.0, 0.0, 0.0)
            if cid < len(rgba_list):
                rgba_list[cid] = rgba
            color_dict[cid] = rgba

        overlay_cmap = ListedColormap(
            rgba_list, name="manual_selection_overlay"
        )

        if (
            self.parent_widget is not None
            and hasattr(self.parent_widget, "canvas_widget")
            and self.parent_widget.canvas_widget is not None
        ):
            cw = self.parent_widget.canvas_widget
            if "HISTOGRAM2D" in cw.artists:
                cw.artists["HISTOGRAM2D"].overlay_colormap = overlay_cmap
            if "SCATTER" in cw.artists:
                cw.artists["SCATTER"].overlay_colormap = overlay_cmap
            if hasattr(cw, "figure") and hasattr(cw.figure, "canvas"):
                cw.figure.canvas.draw_idle()

        # Update colormap on existing labels layers
        if self.selection_id:
            for layer in self._get_selected_layers():
                layer_name = analysis_layer_name(self.selection_id, layer.name)
                sel_layer = self._find_phasors_layer_by_name(layer_name)
                if sel_layer is not None:
                    sel_layer.colormap = DirectLabelColormap(
                        color_dict=color_dict, name="manual_selection_colors"
                    )

    def _update_manual_selection_statistics(self):
        """Update count and percentage labels and the per-layer table rows."""
        self.manual_statistics_rows = []
        selected_layers = self._get_selected_layers()
        harmonic = self.parent_widget.harmonic if self.parent_widget else 1

        # (name, selection map or None, valid pixels) of each layer with
        # phasor data at this harmonic.
        layers = []
        for layer in selected_layers if self.selection_id else []:
            g, s = CursorSelectionWidget._layer_harmonic_arrays(
                layer, harmonic
            )
            if g is None:
                continue
            selection_map = (
                layer.metadata.get("settings", {})
                .get("selections", {})
                .get("manual_selections", {})
                .get(self.selection_id)
            )
            valid = int(np.sum(self._frame_valid_mask(g, s)))
            layers.append((layer.name, selection_map, valid))
        total_valid_pixels = sum(layer[2] for layer in layers)

        for sel in self._manual_selections:
            if total_valid_pixels == 0 or not sel.get("visible", True):
                sel["count_label"].setText("-")
                sel["percentage_label"].setText("-")
                continue

            class_id = sel["class_id"]
            count = 0
            for name, selection_map, valid in layers:
                layer_count = (
                    0
                    if selection_map is None
                    else int(np.sum(selection_map == class_id))
                )
                count += layer_count
                self.manual_statistics_rows.append(
                    selection_statistics_row(
                        f"Selection {class_id}",
                        f"Manual: {self.selection_id}",
                        sel["color"],
                        name,
                        layer_count,
                        valid,
                    )
                )
            sel["count_label"].setText(str(count))
            sel["percentage_label"].setText(
                f"{count / total_valid_pixels * 100:.1f}"
            )
        _publish_selection_statistics(self.parent_widget)

    def _sync_manual_selections_from_layer(self):
        """Sync manual selection list with classes found in active layer."""
        selected_layers = self._get_selected_layers()
        if not selected_layers or not self.selection_id:
            return

        layer_classes = set()
        for layer in selected_layers:
            if (
                "settings" in layer.metadata
                and "selections" in layer.metadata["settings"]
                and "manual_selections"
                in layer.metadata["settings"]["selections"]
                and self.selection_id
                in layer.metadata["settings"]["selections"][
                    "manual_selections"
                ]
            ):
                s_map = layer.metadata["settings"]["selections"][
                    "manual_selections"
                ][self.selection_id]
                unique_vals = np.unique(s_map)
                layer_classes.update(unique_vals[unique_vals > 0].tolist())

        existing_ids = {s["class_id"] for s in self._manual_selections}
        for cid in sorted(layer_classes):
            if cid not in existing_ids:
                self._add_manual_selection(class_id=int(cid))

    def on_harmonic_changed(self):
        """Callback when harmonic spinbox is changed."""
        # Only update cursor visibility for the currently active mode
        current_mode = self.selection_mode_combobox.currentIndex()
        if current_mode == 0:  # Cursor Selection mode
            self.cursor_selection_widget.on_harmonic_changed()
        elif current_mode == 1:  # Automatic Clustering mode
            self.automatic_clustering_widget.on_harmonic_changed()

    def clear_artists(self):
        """Clear (remove) all artists created by this widget."""
        # Clear artists from all sub-widgets
        if hasattr(self, "cursor_selection_widget"):
            self.cursor_selection_widget.clear_all_patches()
        if hasattr(self, "automatic_clustering_widget"):
            self.automatic_clustering_widget.clear_all_patches()
        if self.parent_widget is not None and hasattr(
            self.parent_widget, "_clear_manual_selection_coloring"
        ):
            self.parent_widget._clear_manual_selection_coloring()

    def is_manual_selection_mode(self):
        """Check if manual selection mode is currently active."""
        return (
            self.selection_mode_combobox.currentIndex() == 2
        )  # Manual is index 2

    def _manage_labels_layer_visibility(self, show_manual):
        """Manage visibility of labels layers based on selection mode.

        Parameters
        ----------
        show_manual : bool
            If True, show manual selection layers and hide circular cursor layer.
            If False, show circular cursor layer and hide manual selection layers.
        """
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            layer = self._get_current_layer()
            selected_layers = [layer] if layer is not None else []
        if not selected_layers:
            return

        selected_layer_names = {lyr.name for lyr in selected_layers}

        with batched_layer_updates(self.viewer):
            for viewer_layer in self.viewer.layers:
                if not isinstance(viewer_layer, Labels):
                    continue
                if not hasattr(viewer_layer, "metadata"):
                    continue

                # Check metadata tags to identify layer type
                if "napari_phasors_selection_type" in viewer_layer.metadata:
                    selection_type = viewer_layer.metadata[
                        "napari_phasors_selection_type"
                    ]
                    source_layer = viewer_layer.metadata.get(
                        "napari_phasors_source_layer"
                    )

                    # Only manage layers belonging to the selected image layers
                    if source_layer in selected_layer_names:
                        if (
                            selection_type == "cursor_selection"
                            or selection_type == "automatic_clustering"
                        ):
                            set_layer_visible(viewer_layer, not show_manual)
                        elif selection_type == "manual":
                            if show_manual:
                                if (
                                    self.selection_id
                                    and self.selection_id != "None"
                                ):
                                    set_layer_visible(
                                        viewer_layer,
                                        split_analysis_layer_name(
                                            viewer_layer.name
                                        )[1]
                                        == self.selection_id,
                                    )
                                else:
                                    set_layer_visible(viewer_layer, True)
                            else:
                                set_layer_visible(viewer_layer, False)
                    else:
                        set_layer_visible(viewer_layer, False)

    def _set_labels_layer_visibility(self, visible):
        """Toggle the visibility of all selection layers for the active tab."""
        if not visible:
            with batched_layer_updates(self.viewer):
                for viewer_layer in self.viewer.layers:
                    if not isinstance(viewer_layer, Labels) or not hasattr(
                        viewer_layer, "metadata"
                    ):
                        continue
                    if (
                        "napari_phasors_selection_type"
                        in viewer_layer.metadata
                    ):
                        set_layer_visible(viewer_layer, False)
        else:
            self._manage_labels_layer_visibility(
                show_manual=self.is_manual_selection_mode()
            )

    def _sync_run_row(self, index):
        """Show the pinned run row belonging to the mode at *index*."""
        self._run_row_stack.setCurrentIndex(index)
        # Manual selection has nothing to run, so the row takes no space.
        self._run_row_stack.setVisible(index != 2)

    def _on_selection_mode_changed(self, index):
        """Handle selection mode change."""
        self.stacked_widget.setCurrentIndex(index)
        self._sync_run_row(index)

        if index == 2:  # Manual selection mode
            self.cursor_selection_widget.clear_all_patches()
            self.automatic_clustering_widget.clear_all_patches()
            if self.parent_widget is not None:
                self.parent_widget._set_selection_visibility(True)
            self._manage_labels_layer_visibility(show_manual=True)
            self.update_phasor_plot_with_selection_id(self.selection_id)
            self._sync_manual_selections_from_layer()
            self._update_manual_colormaps()
            self._update_manual_selection_statistics()
        elif index == 1:  # Automatic clustering mode
            # Deactivate any active selection tools before hiding toolbar
            if self.parent_widget is not None:
                self.parent_widget.canvas_widget._on_escape(None)
            self.cursor_selection_widget.clear_all_patches()
            self.automatic_clustering_widget.redraw_all_patches()
            if self.parent_widget is not None:
                self.parent_widget._set_selection_visibility(False)
                if hasattr(
                    self.parent_widget, "_clear_manual_selection_coloring"
                ):
                    self.parent_widget._clear_manual_selection_coloring()
                self.parent_widget.plot(selection_id_data=None)
            self._manage_labels_layer_visibility(show_manual=False)
        else:  # Cursor selection mode (index 0)
            # Deactivate any active selection tools before hiding toolbar
            if self.parent_widget is not None:
                self.parent_widget.canvas_widget._on_escape(None)
            self.cursor_selection_widget.redraw_all_patches()
            self.automatic_clustering_widget.clear_all_patches()
            if self.parent_widget is not None:
                self.parent_widget._set_selection_visibility(False)
                if hasattr(
                    self.parent_widget, "_clear_manual_selection_coloring"
                ):
                    self.parent_widget._clear_manual_selection_coloring()
                self.parent_widget.plot(selection_id_data=None)
            self._manage_labels_layer_visibility(show_manual=False)
        self.refresh_statistics_table()

    def refresh_statistics_table(self):
        """Show the active mode's per-layer rows in the statistics table."""
        widget = getattr(
            self.parent_widget, "selection_statistics_widget", None
        )
        if widget is None:
            return
        widget.update_rows(
            (
                self.cursor_selection_widget.statistics_rows,
                self.automatic_clustering_widget.statistics_rows,
                self.manual_statistics_rows,
            )[self.selection_mode_combobox.currentIndex()]
        )

    @property
    def selection_id(self):
        """Gets or sets the selection id from the phasor selection id combobox."""
        if (
            self.selection_input_widget.phasor_selection_id_combobox.count()
            == 0
        ):
            return None
        else:
            current_text = (
                self.selection_input_widget.phasor_selection_id_combobox.currentText()
            )
            return (
                None
                if current_text == "None" or current_text == ""
                else current_text
            )

    @selection_id.setter
    def selection_id(self, new_selection_id: str):
        """Sets the selection id from the phasor selection id combobox."""
        if new_selection_id is None or new_selection_id == "":
            new_selection_id = "None"

        if new_selection_id not in [
            self.selection_input_widget.phasor_selection_id_combobox.itemText(
                i
            )
            for i in range(
                self.selection_input_widget.phasor_selection_id_combobox.count()
            )
        ]:
            self.selection_input_widget.phasor_selection_id_combobox.addItem(
                new_selection_id
            )
        self.selection_input_widget.phasor_selection_id_combobox.setCurrentText(
            new_selection_id
        )
        self._current_selection_id = new_selection_id

    def _get_current_layer(self):
        """Helper to get the currently selected image layer."""
        layer_name = (
            self.parent_widget.image_layer_with_phasor_features_combobox.currentText()
        )
        if not layer_name or layer_name not in self.viewer.layers:
            return None
        return self.viewer.layers[layer_name]

    def _get_selected_layers(self):
        """Get all currently selected layers."""
        if self.parent_widget is None:
            return []
        return self.parent_widget.get_selected_layers()

    def _get_primary_layer_name(self):
        """Get the name of the primary (first selected) layer."""
        if self.parent_widget is None:
            return None
        return self.parent_widget.get_primary_layer_name()

    def _find_phasors_layer_by_name(self, layer_name):
        """Find a phasors layer by name in the viewer."""
        for layer in self.viewer.layers:
            if layer.name == layer_name:
                return layer
        return None

    def _on_show_color_overlay(self, visible: bool):
        """Slot to show/hide the current phasors_selected_layer(s)."""
        if self.selection_id is None or self.selection_id == "":
            return

        selected_layers = self._get_selected_layers()
        with batched_layer_updates(self.viewer):
            for layer in selected_layers:
                selection_layer_name = analysis_layer_name(
                    self.selection_id, layer.name
                )
                selection_layer = self._find_phasors_layer_by_name(
                    selection_layer_name
                )
                if selection_layer is not None:
                    set_layer_visible(selection_layer, visible)

    def _connect_show_overlay_signal(self):
        """Ensure show_color_overlay_signal is connected only to the current layer's visibility."""
        with contextlib.suppress(TypeError, RuntimeError):
            self.parent_widget.canvas_widget.show_color_overlay_signal.disconnect(
                self._on_show_color_overlay
            )
        self.parent_widget.canvas_widget.show_color_overlay_signal.connect(
            self._on_show_color_overlay
        )

    def _on_refresh_selection_clicked(self):
        """Callback when refresh button is clicked."""
        self.update_phasors_layer()

    def on_selection_id_changed(self):
        """Callback function when the selection id combobox is changed."""
        raw_combobox_text = (
            self.selection_input_widget.phasor_selection_id_combobox.currentText()
        )

        if raw_combobox_text == "":
            self.selection_id = ""

        new_selection_id = self.selection_id
        new_selection_id_for_comparison = (
            "None" if new_selection_id is None else new_selection_id
        )

        if self._current_selection_id != new_selection_id_for_comparison:
            # Set flag to prevent manual_selection_changed from firing
            self._switching_selection_id = True

            self._current_selection_id = new_selection_id_for_comparison

            self._connect_show_overlay_signal()

            processed_selection_id = new_selection_id

            if not getattr(self, "_processing_initial_selection", False):
                self.update_phasor_plot_with_selection_id(
                    processed_selection_id
                )
                self._sync_manual_selections_from_layer()
                self._update_manual_colormaps()
                self._update_manual_selection_statistics()

            self._switching_selection_id = False

    def _on_image_layer_changed(self):
        """Callback when the image layer changes - restores cursors from metadata."""
        self.cursor_selection_widget._on_image_layer_changed()
        self.automatic_clustering_widget._refresh_apply_button_if_ready()
        self._sync_manual_selections_from_layer()
        self._update_manual_colormaps()
        self._update_manual_selection_statistics()

    def update_phasor_plot_with_selection_id(self, selection_id):
        """Update the phasor plot with the selected ID and show/hide label layers."""
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return

        # Prevent this from running during plot updates
        if getattr(self.parent_widget, "_updating_plot", False):
            return

        if selection_id is None or selection_id == "":
            with batched_layer_updates(self.viewer):
                for layer in selected_layers:
                    for i in range(
                        self.selection_input_widget.phasor_selection_id_combobox.count()
                    ):
                        sel_id = self.selection_input_widget.phasor_selection_id_combobox.itemText(
                            i
                        )
                        if sel_id != "None":
                            selection_layer_name = analysis_layer_name(
                                sel_id, layer.name
                            )
                            existing_layer = self._find_phasors_layer_by_name(
                                selection_layer_name
                            )
                            if existing_layer is not None:
                                set_layer_visible(existing_layer, False)

            self.parent_widget.plot(selection_id_data=None)
            return

        # Hide other selections for all layers
        with batched_layer_updates(self.viewer):
            for layer in selected_layers:
                for i in range(
                    self.selection_input_widget.phasor_selection_id_combobox.count()
                ):
                    sel_id = self.selection_input_widget.phasor_selection_id_combobox.itemText(
                        i
                    )
                    if sel_id != "None" and sel_id != selection_id:
                        other_layer_name = analysis_layer_name(
                            sel_id, layer.name
                        )
                        other_layer = self._find_phasors_layer_by_name(
                            other_layer_name
                        )
                        if other_layer is not None:
                            set_layer_visible(other_layer, False)

            # Show current selection for all layers
            need_to_create = False
            for layer in selected_layers:
                selection_layer_name = analysis_layer_name(
                    selection_id, layer.name
                )
                selection_layer = self._find_phasors_layer_by_name(
                    selection_layer_name
                )
                if selection_layer is None:
                    need_to_create = True
                else:
                    set_layer_visible(selection_layer, True)

            if need_to_create:
                self.create_phasors_selected_layer()

        # Collect selection data from all selected layers for the phasor plot
        all_selection_data = []
        for layer in selected_layers:
            if (
                "settings" in layer.metadata
                and "selections" in layer.metadata["settings"]
                and "manual_selections"
                in layer.metadata["settings"]["selections"]
                and selection_id
                in layer.metadata["settings"]["selections"][
                    "manual_selections"
                ]
            ):
                selection_map = layer.metadata["settings"]["selections"][
                    "manual_selections"
                ][selection_id]
            else:
                spatial_shape = layer.data.shape
                selection_map = np.zeros(spatial_shape, dtype=np.uint32)

            # Get valid pixels for this layer
            g_array = layer.metadata.get("G")
            s_array = layer.metadata.get("S")
            harmonics_array = layer.metadata.get("harmonics")

            if g_array is not None and s_array is not None:
                # Extract correct harmonic if arrays are 3D
                if harmonics_array is not None:
                    harmonics_array = np.atleast_1d(harmonics_array)
                    target_harmonic = self.parent_widget.harmonic
                    try:
                        harmonic_idx = int(
                            np.where(harmonics_array == target_harmonic)[0][0]
                        )
                    except (IndexError, ValueError):
                        continue
                else:
                    harmonic_idx = 0

                if g_array.ndim > layer.data.ndim:
                    g = g_array[harmonic_idx]
                    s = s_array[harmonic_idx]
                else:
                    g = g_array
                    s = s_array

                valid = self._frame_valid_mask(g, s)
                selection_data = selection_map.ravel()[valid]
                all_selection_data.append(selection_data)

        if all_selection_data:
            # Concatenate all selection data from all layers
            combined_selection_data = np.concatenate(all_selection_data)
            self.parent_widget.plot(selection_id_data=combined_selection_data)
        else:
            self.parent_widget.plot(selection_id_data=None)

    def _get_next_available_selection_id(self):
        """Get the next available manual selection ID."""
        combobox_selections = [
            self.selection_input_widget.phasor_selection_id_combobox.itemText(
                i
            )
            for i in range(
                self.selection_input_widget.phasor_selection_id_combobox.count()
            )
        ]

        # Use primary layer for checking used selections
        selected_layers = self._get_selected_layers()
        used_selections = set()
        if selected_layers:
            primary_layer = selected_layers[0]
            if (
                "settings" in primary_layer.metadata
                and "selections" in primary_layer.metadata["settings"]
                and "manual_selections"
                in primary_layer.metadata["settings"]["selections"]
            ):
                used_selections = set(
                    primary_layer.metadata["settings"]["selections"][
                        "manual_selections"
                    ].keys()
                )

        counter = 1
        while True:
            candidate_name = f"MANUAL SELECTION #{counter}"
            if (
                candidate_name in combobox_selections
                and candidate_name not in used_selections
            ) or candidate_name not in combobox_selections:
                return candidate_name
            counter += 1

    def _frame_context(self):
        """Return the plotter's time-lapse frame context, if available."""
        return getattr(self.parent_widget, "frame_context", None)

    def _frame_valid_mask(self, g, s):
        """Return the flat finite-sample mask used by the phasor plot.

        In per-frame mode this is restricted to the displayed frame, exactly
        as :meth:`PlotterWidget.get_merged_features` does, so the selection
        array stays aligned with the plotted points.
        """
        valid = np.isfinite(g.ravel()) & np.isfinite(s.ravel())
        frame_context = self._frame_context()
        if frame_context is None:
            return valid
        return frame_context.filter_valid(valid, g.shape)

    def _extend_selection_to_all_frames(
        self, selection_map_flat, g, s, layer_selection
    ):
        """Apply the region drawn in the phasor plot to every frame.

        Only relevant in per-frame mode: the class value the user just
        assigned is written to every pixel of the stack whose phasor
        coordinates fall inside the drawn shape. In pooled mode (or when the
        drawn geometry could not be captured, e.g. a selection restored from
        metadata) this is a no-op and the current frame keeps whatever
        :meth:`manual_selection_changed` already wrote.

        Parameters
        ----------
        selection_map_flat : np.ndarray
            Flat view of the layer's selection map; modified in place.
        g, s : np.ndarray
            Phasor coordinates of the layer at the current harmonic.
        layer_selection : np.ndarray or None
            Per-point class values just applied to the current frame, or None
            when the selection was cleared.
        """
        frame_context = self._frame_context()
        if frame_context is None or not frame_context.is_per_frame:
            return
        if layer_selection is None:
            return

        # The eraser writes zeros, so an all-zero selection is a real
        # edit for it while it means "nothing drawn" for every other tool.
        selector = getattr(
            self.parent_widget.canvas_widget, "active_selector", None
        )
        erasing = bool(getattr(selector, "is_eraser", False))
        if not erasing and not np.any(layer_selection):
            return

        region_contains = active_selection_region(
            self.parent_widget.canvas_widget
        )
        if region_contains is None:
            return

        g_flat = g.ravel()
        s_flat = s.ravel()
        finite = np.isfinite(g_flat) & np.isfinite(s_flat)
        if not np.any(finite):
            return

        inside = region_contains(
            np.column_stack((g_flat[finite], s_flat[finite]))
        )
        if inside is None or not np.any(inside):
            return

        class_value = getattr(selector, "paint_value", None)
        if class_value is None:
            class_value = int(np.max(layer_selection))
        target = np.flatnonzero(finite)[inside]
        selection_map_flat[target] = class_value

    def manual_selection_changed(self, manual_selection):
        """Update the manual selection in the layer metadata."""
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return

        if getattr(self.parent_widget, "_updating_plot", False):
            return

        if getattr(self, "_switching_selection_id", False):
            return

        if (
            manual_selection is None
            or np.isscalar(manual_selection)
            or not isinstance(manual_selection, (np.ndarray, list, tuple))
        ):
            return

        current_combobox_text = (
            self.selection_input_widget.phasor_selection_id_combobox.currentText()
        )

        if current_combobox_text == "None":
            if manual_selection is None or not np.any(manual_selection):
                return

            new_selection_id = self._get_next_available_selection_id()

            self._processing_initial_selection = True
            self._initial_manual_selection = manual_selection

            self._current_selection_id = new_selection_id
            self.selection_id = new_selection_id

        selection_to_use = manual_selection
        if (
            hasattr(self, "_processing_initial_selection")
            and self._processing_initial_selection
        ):
            selection_to_use = self._initial_manual_selection
            self._processing_initial_selection = False
            delattr(self, "_initial_manual_selection")

        # The manual_selection array corresponds to merged/concatenated data from all layers
        # We need to split it back to individual layers based on valid pixel counts
        if (
            selection_to_use is not None
            and not np.isscalar(selection_to_use)
            and isinstance(selection_to_use, (np.ndarray, list, tuple))
        ):
            # Calculate how many valid pixels each layer contributes
            layer_valid_counts = []
            for layer in selected_layers:
                g_array = layer.metadata.get("G")
                s_array = layer.metadata.get("S")
                harmonics_array = layer.metadata.get("harmonics")

                if g_array is not None and s_array is not None:
                    # Extract correct harmonic if arrays are 3D
                    if harmonics_array is not None:
                        harmonics_array = np.atleast_1d(harmonics_array)
                        target_harmonic = self.parent_widget.harmonic
                        try:
                            harmonic_idx = int(
                                np.where(harmonics_array == target_harmonic)[
                                    0
                                ][0]
                            )
                        except (IndexError, ValueError):
                            layer_valid_counts.append(0)
                            continue
                    else:
                        harmonic_idx = 0

                    if g_array.ndim > layer.data.ndim:
                        g = g_array[harmonic_idx]
                        s = s_array[harmonic_idx]
                    else:
                        g = g_array
                        s = s_array

                    valid = self._frame_valid_mask(g, s)
                    layer_valid_counts.append(np.sum(valid))
                else:
                    layer_valid_counts.append(0)

            # Split the selection array based on valid counts
            selection_splits = []
            start_idx = 0
            for count in layer_valid_counts:
                if count > 0:
                    selection_splits.append(
                        selection_to_use[start_idx : start_idx + count]
                    )
                    start_idx += count
                else:
                    selection_splits.append(None)
        else:
            selection_splits = [None] * len(selected_layers)

        # Apply selection to all selected layers
        for layer, layer_selection in zip(
            selected_layers, selection_splits, strict=False
        ):
            if (
                "settings" in layer.metadata
                and "selections" in layer.metadata["settings"]
                and "manual_selections"
                in layer.metadata["settings"]["selections"]
                and self.selection_id
                in layer.metadata["settings"]["selections"][
                    "manual_selections"
                ]
            ):
                selection_map = layer.metadata["settings"]["selections"][
                    "manual_selections"
                ][self.selection_id].copy()
            else:
                # Get spatial shape for this specific layer
                spatial_shape = layer.data.shape
                selection_map = np.zeros(spatial_shape, dtype=np.uint32)

            selection_map_flat = selection_map.ravel()

            # Get valid pixels mask for this specific layer
            g_array = layer.metadata.get("G")
            s_array = layer.metadata.get("S")
            harmonics_array = layer.metadata.get("harmonics")

            if g_array is None or s_array is None:
                continue

            # Extract correct harmonic if arrays are 3D
            if harmonics_array is not None:
                harmonics_array = np.atleast_1d(harmonics_array)
                target_harmonic = self.parent_widget.harmonic
                try:
                    harmonic_idx = int(
                        np.where(harmonics_array == target_harmonic)[0][0]
                    )
                except (IndexError, ValueError):
                    continue
            else:
                harmonic_idx = 0

            if g_array.ndim > layer.data.ndim:
                g = g_array[harmonic_idx]
                s = s_array[harmonic_idx]
            else:
                g = g_array
                s = s_array

            valid_pixels_mask = self._frame_valid_mask(g, s)

            if layer_selection is None:
                selection_map_flat[valid_pixels_mask] = 0
            else:
                selection_map_flat[valid_pixels_mask] = layer_selection

            # A region drawn in the phasor plot is a region in G/S space, so
            # it applies to the whole acquisition even when only one frame is
            # displayed. Replay the drawn shape against every timepoint.
            self._extend_selection_to_all_frames(
                selection_map_flat, g, s, layer_selection
            )

            if "settings" not in layer.metadata:
                layer.metadata["settings"] = {}
            if "selections" not in layer.metadata["settings"]:
                layer.metadata["settings"]["selections"] = {}
            if (
                "manual_selections"
                not in layer.metadata["settings"]["selections"]
            ):
                layer.metadata["settings"]["selections"][
                    "manual_selections"
                ] = {}

            layer.metadata["settings"]["selections"]["manual_selections"][
                self.selection_id
            ] = selection_map.copy()

        self.update_phasors_layer()
        self._sync_manual_selections_from_layer()
        self._update_manual_colormaps()
        self._update_manual_selection_statistics()

    def create_phasors_selected_layer(self):
        """Create the phasors selected layer for all selected layers."""
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return
        if self.selection_id is None or self.selection_id == "":
            return

        color_dict = {None: (0.0, 0.0, 0.0, 0.0), 0: (0.0, 0.0, 0.0, 0.0)}
        if (
            self.parent_widget is not None
            and hasattr(self.parent_widget, "_colormap")
            and self.parent_widget._colormap is not None
        ):
            color_dict.update(
                colormap_to_dict(
                    self.parent_widget._colormap,
                    getattr(self.parent_widget._colormap, "N", 256),
                    exclude_first=True,
                )
            )

        if hasattr(self, "_manual_selections") and self._manual_selections:
            for sel in self._manual_selections:
                cid = sel["class_id"]
                c = sel["color"]
                if sel.get("visible", True):
                    color_dict[cid] = (c.redF(), c.greenF(), c.blueF(), 1.0)
                else:
                    color_dict[cid] = (0.0, 0.0, 0.0, 0.0)

        # Create selection layer for each selected layer, with one
        # scene-graph rebuild for all of them.
        with batched_layer_updates(self.viewer):
            for layer in selected_layers:
                spatial_shape = layer.data.shape

                # Get selection map from metadata if it exists, otherwise create empty
                if (
                    "settings" in layer.metadata
                    and "selections" in layer.metadata["settings"]
                    and "manual_selections"
                    in layer.metadata["settings"]["selections"]
                    and self.selection_id
                    in layer.metadata["settings"]["selections"][
                        "manual_selections"
                    ]
                ):
                    selection_map = layer.metadata["settings"]["selections"][
                        "manual_selections"
                    ][self.selection_id].copy()
                else:
                    selection_map = np.zeros(spatial_shape, dtype=np.uint32)

                layer_name = analysis_layer_name(self.selection_id, layer.name)

                # Check if layer already exists, skip if it does
                existing_layer = self._find_phasors_layer_by_name(layer_name)
                if existing_layer is not None:
                    continue

                phasors_selected_layer = Labels(
                    selection_map,
                    name=layer_name,
                    scale=layer.scale,
                    units=layer.units,
                    colormap=DirectLabelColormap(
                        color_dict=color_dict, name="manual_selection_colors"
                    ),
                    metadata={
                        "napari_phasors_selection_type": "manual",
                        "napari_phasors_source_layer": layer.name,
                    },
                )

                self.viewer.add_layer(phasors_selected_layer)

        self._connect_show_overlay_signal()

    def update_phasors_layer(self):
        """Update the existing phasors layer data without recreating it."""
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return

        # Check if any layers need to be created
        need_creation = False
        for layer in selected_layers:
            selection_layer_name = analysis_layer_name(
                self.selection_id, layer.name
            )
            if self._find_phasors_layer_by_name(selection_layer_name) is None:
                need_creation = True
                break

        # Create layers if needed
        if need_creation:
            self.create_phasors_selected_layer()

        # Update layer for each selected layer
        for layer in selected_layers:
            selection_layer_name = analysis_layer_name(
                self.selection_id, layer.name
            )
            existing_phasors_selected_layer = self._find_phasors_layer_by_name(
                selection_layer_name
            )

            if existing_phasors_selected_layer is None:
                continue

            if self.selection_id is None or self.selection_id == "":
                existing_phasors_selected_layer.data = np.zeros_like(
                    existing_phasors_selected_layer.data
                )
            else:
                # Update the layer with the selection map from metadata
                if (
                    "settings" in layer.metadata
                    and "selections" in layer.metadata["settings"]
                    and "manual_selections"
                    in layer.metadata["settings"]["selections"]
                    and self.selection_id
                    in layer.metadata["settings"]["selections"][
                        "manual_selections"
                    ]
                ):
                    selection_map = layer.metadata["settings"]["selections"][
                        "manual_selections"
                    ][self.selection_id]
                    existing_phasors_selected_layer.data = selection_map

    def _recreate_manual_selection_layer(self, selection_id, selection_map):
        """Recreate a manual selection labels layer from metadata."""
        layer = self._get_current_layer()
        if layer is None:
            return

        layer_name = analysis_layer_name(selection_id, layer.name)

        if self._find_phasors_layer_by_name(layer_name):
            return

        color_dict = {None: (0.0, 0.0, 0.0, 0.0), 0: (0.0, 0.0, 0.0, 0.0)}
        if (
            self.parent_widget is not None
            and hasattr(self.parent_widget, "_colormap")
            and self.parent_widget._colormap is not None
        ):
            color_dict.update(
                colormap_to_dict(
                    self.parent_widget._colormap,
                    getattr(self.parent_widget._colormap, "N", 256),
                    exclude_first=True,
                )
            )

        if hasattr(self, "_manual_selections") and self._manual_selections:
            for sel in self._manual_selections:
                cid = sel["class_id"]
                c = sel["color"]
                if sel.get("visible", True):
                    color_dict[cid] = (c.redF(), c.greenF(), c.blueF(), 1.0)
                else:
                    color_dict[cid] = (0.0, 0.0, 0.0, 0.0)

        phasors_selected_layer = Labels(
            selection_map,
            name=layer_name,
            scale=layer.scale,
            units=layer.units,
            colormap=DirectLabelColormap(
                color_dict=color_dict, name="manual_selection_colors"
            ),
            visible=False,
            metadata={
                "napari_phasors_selection_type": "manual",
                "napari_phasors_source_layer": layer.name,
            },
        )

        self.viewer.add_layer(phasors_selected_layer)


class AutomaticClusteringWidget(QWidget):
    """
    Widget for automatic clustering selection in phasor plots.

    This widget provides controls for automatic clustering using either
    Gaussian Mixture Models (GMM) or k-means from phasorpy.

    GMM clusters are elliptical regions, so a pixel is assigned to the
    ellipse that contains it. K-means partitions the phasor coordinates,
    assigning every valid pixel to the cluster with the nearest centroid.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    parent_widget : QWidget
        The parent PlotterWidget.
    """

    DEFAULT_COLORS = [
        QColor(int(r * 255), int(g * 255), int(b * 255))
        for r, g, b, _ in [plt.get_cmap("Set1")(i) for i in range(9)]
    ]

    METHOD_GMM = "gmm"
    METHOD_KMEANS = "kmeans"
    #: (combobox text, method key), in combobox order.
    METHODS = [
        ("GMM (Gaussian Mixture Model)", METHOD_GMM),
        ("K-means", METHOD_KMEANS),
    ]

    #: (combobox text, scikit-learn value) of the advanced option choices.
    GMM_COVARIANCE_TYPES = [
        ("Full", "full"),
        ("Tied", "tied"),
        ("Diagonal", "diag"),
        ("Spherical", "spherical"),
    ]
    GMM_INIT_METHODS = [
        ("K-means", "kmeans"),
        ("K-means++", "k-means++"),
        ("Random", "random"),
        ("Random from data", "random_from_data"),
    ]
    KMEANS_INIT_METHODS = [
        ("K-means++", "k-means++"),
        ("Random", "random"),
    ]

    #: (combobox text, matplotlib marker) of the centroid markers.
    CENTROID_MARKERS = [
        ("Circle", "o"),
        ("Square", "s"),
        ("Diamond", "D"),
        ("Triangle", "^"),
        ("Hexagon", "h"),
        ("Star", "*"),
        ("Plus", "P"),
        ("Cross", "X"),
    ]
    DEFAULT_CENTROID_STYLE = {
        "marker": "o",
        "size": 10.0,
        "edge_width": 1.5,
        "edge_color": "#000000",
    }

    def __init__(self, viewer, parent_widget):
        """Initialize the AutomaticClusteringWidget."""
        super().__init__()
        self.viewer = viewer
        self.parent_widget = parent_widget

        # Store cluster data: list of dicts with cluster info (one per cluster)
        self._clusters = []
        #: Per-layer rows of the statistics table.
        self.statistics_rows = []
        self._ellipse_patches = []
        self._centroid_artists = []
        self._phasors_selected_layer = None
        # Store label layers per image layer
        self._label_layers = {}  # {image_layer_name: labels_layer}
        # Per-pixel cluster ids (0 = no cluster) per image layer, as shown
        # in the labels layers; also used to colour the phasor plot.
        self._cluster_maps = {}  # {image_layer_name: np.ndarray}
        # Method the current clusters were computed with.
        self._cluster_method = None
        self.centroid_style = dict(self.DEFAULT_CENTROID_STYLE)
        self.centroid_style_dialog = None

        self._setup_ui()

    def _setup_ui(self):
        """Set up the user interface."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 5, 0, 0)
        self.setStyleSheet(analysis_section_stylesheet())

        # Clustering parameters section
        params_box, params_box_layout = make_section("Clustering parameters")

        # Clustering method selection
        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("Clustering Method:"))
        self.clustering_method_combobox = QComboBox()
        self.clustering_method_combobox.addItems(
            [text for text, _ in self.METHODS]
        )
        self.clustering_method_combobox.setToolTip(
            "GMM fits one ellipse per cluster; pixels outside every ellipse "
            "stay unassigned.\nK-means assigns every pixel to the cluster "
            "with the nearest centroid."
        )
        self.clustering_method_combobox.currentIndexChanged.connect(
            self._refresh_apply_button_if_ready
        )
        method_layout.addWidget(self.clustering_method_combobox, 1)
        params_box_layout.addLayout(method_layout)

        # Number of clusters selection
        clusters_layout = QHBoxLayout()
        clusters_layout.addWidget(QLabel("Number of Clusters:"))
        self.num_clusters_spinbox = QSpinBox()
        self.num_clusters_spinbox.setRange(2, 100)
        self.num_clusters_spinbox.setValue(2)
        clusters_layout.addWidget(self.num_clusters_spinbox, 1)
        params_box_layout.addLayout(clusters_layout)
        params_box_layout.addWidget(self._make_advanced_options())
        layout.addWidget(params_box)

        # Display options section
        display_box, display_box_layout = make_section("Display settings")
        self.color_plot_toggle = QToggleSwitch("Color phasor plot by cluster")
        self.color_plot_toggle.setChecked(True)
        self.color_plot_toggle.setToolTip(
            "Paint the histogram bins, scatter points or contours of the "
            "phasor plot with the color of the cluster they belong to."
        )
        self.color_plot_toggle.toggled.connect(
            self.refresh_phasor_plot_coloring
        )
        display_box_layout.addWidget(self.color_plot_toggle)

        self.show_centroids_toggle = QToggleSwitch("Show centroids")
        self.show_centroids_toggle.setChecked(True)
        self.show_centroids_toggle.setToolTip(
            "Mark the center of each cluster on the phasor plot."
        )
        self.show_centroids_toggle.toggled.connect(self._on_show_centroids)
        display_box_layout.addWidget(self.show_centroids_toggle)

        buttons_row = QHBoxLayout()
        self.centroid_style_button = QPushButton("Edit Centroid Style...")
        self.centroid_style_button.setToolTip(
            "Edit the marker, size and edge of the centroids in the phasor "
            "plot."
        )
        self.centroid_style_button.clicked.connect(
            self._open_centroid_style_dialog
        )
        buttons_row.addWidget(self.centroid_style_button)
        buttons_row.addStretch()
        display_box_layout.addLayout(buttons_row)
        layout.addWidget(display_box)

        # Apply clustering button (validated)
        self.apply_button = QPushButton("Apply Clustering")
        self._refresh_apply_button = setup_primary_button(
            self.apply_button,
            self._clustering_validation,
            self._apply_clustering,
            ready_tooltip="Run automatic clustering on the selected layer(s).",
        )
        # Pinned under the tab's scroll area, beside nothing -- this mode has
        # no autoupdate of its own.
        self.run_row = QWidget()
        run_row_layout = QHBoxLayout(self.run_row)
        run_row_layout.setContentsMargins(0, 0, 0, 0)
        run_row_layout.addWidget(self.apply_button, 1)

        # Table for clusters
        self.cluster_table = QTableWidget()
        self.cluster_table.setColumnCount(8)
        self.cluster_table.setHorizontalHeaderLabels(
            [
                "G",
                "S",
                "Major Radius",
                "Minor Radius",
                "Color",
                "Count",
                "%",
                "",
            ]
        )
        self.cluster_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        self.cluster_table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.Fixed
        )
        self.cluster_table.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.Fixed
        )
        self.cluster_table.horizontalHeader().setSectionResizeMode(
            6, QHeaderView.Fixed
        )
        self.cluster_table.horizontalHeader().setSectionResizeMode(
            7, QHeaderView.Fixed
        )
        self.cluster_table.setColumnWidth(4, 40)
        self.cluster_table.setColumnWidth(5, 70)
        self.cluster_table.setColumnWidth(6, 60)
        self.cluster_table.setColumnWidth(7, 40)
        self.cluster_table.verticalHeader().setVisible(False)
        # The table should grow to show every row instead of scrolling
        # internally — the outer tab scroll area handles scrolling instead.
        self.cluster_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.cluster_table.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        self._update_cluster_table_height()
        layout.addWidget(self.cluster_table)

        # Clear button
        self.clear_button = QPushButton("Clear Clusters")
        self.clear_button.setEnabled(False)
        self.clear_button.clicked.connect(self._clear_clusters)
        layout.addWidget(self.clear_button)

        layout.addStretch()

    def _make_advanced_options(self):
        """Return the collapsed section with the optional clustering
        arguments; rows that do not apply to the picked method are hidden."""
        form = self._advanced_options_form = QFormLayout()
        form.setContentsMargins(0, 4, 0, 0)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        # (field, methods) of every row, to show only the rows of the
        # picked method.
        self._option_rows = []

        def add_row(text, field, tooltip, methods):
            label = QLabel(text)
            for widget in (label, field):
                widget.setToolTip(tooltip)
            form.addRow(label, field)
            self._option_rows.append((field, methods))
            return field

        def combobox(choices):
            box = QComboBox()
            box.addItems([text for text, _ in choices])
            return box

        both = (self.METHOD_GMM, self.METHOD_KMEANS)
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setRange(0.5, 5.0)
        self.sigma_spinbox.setSingleStep(0.1)
        self.sigma_spinbox.setValue(2.0)
        add_row(
            "Ellipse size (sigma):",
            self.sigma_spinbox,
            "Radii of the cluster ellipses, in standard deviations. Pixels "
            "outside every ellipse stay unassigned.\nThe default 2 covers "
            "about 98% of a cluster.",
            (self.METHOD_GMM,),
        )
        self.covariance_combobox = add_row(
            "Covariance type:",
            combobox(self.GMM_COVARIANCE_TYPES),
            "Shape of the clusters: Full fits any ellipse, Tied gives every "
            "cluster the same ellipse,\nDiagonal keeps the ellipse axes "
            "along G and S, and Spherical fits circles.",
            (self.METHOD_GMM,),
        )
        self.gmm_init_combobox = add_row(
            "Initialization:",
            combobox(self.GMM_INIT_METHODS),
            "How the starting clusters are chosen.",
            (self.METHOD_GMM,),
        )
        self.kmeans_init_combobox = add_row(
            "Initialization:",
            combobox(self.KMEANS_INIT_METHODS),
            "How the starting centroids are chosen. K-means++ spreads them "
            "out and usually converges faster.",
            (self.METHOD_KMEANS,),
        )
        # 0 leaves the choice to scikit-learn.
        self.n_init_spinbox = QSpinBox()
        self.n_init_spinbox.setRange(0, 100)
        self.n_init_spinbox.setSpecialValueText("Auto")
        add_row(
            "Initializations:",
            self.n_init_spinbox,
            "Number of runs from different starting points; the best run "
            "is kept.\nMore runs are slower but less likely to end in a poor "
            "solution. Auto uses scikit-learn's default.",
            both,
        )
        self.max_iter_spinbox = QSpinBox()
        self.max_iter_spinbox.setRange(0, 100000)
        self.max_iter_spinbox.setSingleStep(50)
        self.max_iter_spinbox.setSpecialValueText("Default")
        add_row(
            "Max iterations:",
            self.max_iter_spinbox,
            "Maximum number of iterations of each run. Default uses "
            "scikit-learn's default (100 for GMM, 300 for k-means).",
            both,
        )
        self.random_seed_spinbox = QSpinBox()
        self.random_seed_spinbox.setRange(0, 2**31 - 1)
        add_row(
            "Random seed:",
            self.random_seed_spinbox,
            "Seed of the random starting points. The same seed and settings "
            "give the same clusters.",
            both,
        )

        container = QWidget()
        container.setLayout(form)
        self.advanced_options_section = CollapsibleSection(
            "Advanced options", text_color="#c7c7c7"
        )
        self.advanced_options_section.add_widget(container)
        self.clustering_method_combobox.currentIndexChanged.connect(
            self._update_method_options
        )
        self._update_method_options()
        return self.advanced_options_section

    def _update_method_options(self, _index=None):
        """Show only the advanced options of the picked method."""
        method = self._selected_method()
        for field, methods in self._option_rows:
            # Hiding the row, not just its widgets, also drops its spacing.
            self._advanced_options_form.setRowVisible(field, method in methods)

    def _clustering_kwargs(self, method):
        """Return the optional arguments of the phasorpy function of
        *method*, as set in the advanced options."""
        kwargs = {"random_state": self.random_seed_spinbox.value()}
        for key, spinbox in (
            ("n_init", self.n_init_spinbox),
            ("max_iter", self.max_iter_spinbox),
        ):
            if spinbox.value():
                kwargs[key] = spinbox.value()
        if method == self.METHOD_KMEANS:
            index = self.kmeans_init_combobox.currentIndex()
            kwargs["init"] = self.KMEANS_INIT_METHODS[index][1]
        else:
            kwargs["sigma"] = self.sigma_spinbox.value()
            index = self.covariance_combobox.currentIndex()
            kwargs["covariance_type"] = self.GMM_COVARIANCE_TYPES[index][1]
            index = self.gmm_init_combobox.currentIndex()
            kwargs["init_params"] = self.GMM_INIT_METHODS[index][1]
        return kwargs

    def _selected_method(self):
        """Return the method key picked in the method combobox."""
        index = max(self.clustering_method_combobox.currentIndex(), 0)
        return self.METHODS[index][1]

    def _is_kmeans(self):
        """Return whether the current clusters were computed with k-means."""
        return self._cluster_method == self.METHOD_KMEANS

    def _apply_clustering(self):
        """Apply automatic clustering using the selected method."""
        if self.parent_widget is None:
            return

        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return

        # Clear previous clusters
        self._clear_clusters(clear_patches_only=True)

        n_clusters = self.num_clusters_spinbox.value()
        method = self._selected_method()
        harmonic = self.parent_widget.harmonic

        # Step 1: Collect g, s data from all selected layers
        layer_data = []  # (layer, g, s) for each layer with phasor data
        for layer in selected_layers:
            g, s = CursorSelectionWidget._layer_harmonic_arrays(
                layer, harmonic
            )
            if g is None:
                continue
            layer_data.append((layer, g, s))

        if not layer_data:
            return

        # Step 2: Merge all g, s data from all layers, so every layer is
        # clustered with the same cluster parameters.
        g_merged = np.concatenate([g.ravel() for _, g, _ in layer_data])
        s_merged = np.concatenate([s.ravel() for _, _, s in layer_data])

        # Step 3: Cluster the merged data and label each layer, with one
        # scene-graph rebuild for the labels of every layer.
        try:
            with batched_layer_updates(self.viewer):
                if method == self.METHOD_KMEANS:
                    self._apply_kmeans(
                        layer_data, g_merged, s_merged, n_clusters, harmonic
                    )
                else:
                    self._apply_gmm(
                        layer_data, g_merged, s_merged, n_clusters, harmonic
                    )
        except Exception as e:  # noqa: BLE001
            print(f"Error applying clustering: {e}")
            import traceback

            traceback.print_exc()
            self._clear_clusters()
            return

        # Enable clear button
        self.clear_button.setEnabled(True)

        # Update statistics
        self._update_cluster_statistics()

        self._draw_centroids()
        self.refresh_phasor_plot_coloring()

        # Redraw canvas
        self.parent_widget.canvas_widget.canvas.draw_idle()

    def _new_cluster(self, index, g, s, harmonic, **params):
        """Return the stored description of the cluster at *index*."""
        return {
            "g": g,
            "s": s,
            "color": self.DEFAULT_COLORS[index % len(self.DEFAULT_COLORS)],
            "harmonic": harmonic,
            **params,
        }

    def _apply_gmm(self, layer_data, g_merged, s_merged, n_clusters, harmonic):
        """Fit GMM ellipses and label each layer's pixels inside them."""
        center_real, center_imag, radius, radius_minor, angle = (
            phasor_cluster_gmm(
                g_merged,
                s_merged,
                clusters=n_clusters,
                **self._clustering_kwargs(self.METHOD_GMM),
            )
        )

        self._cluster_method = self.METHOD_GMM
        self._clusters = [
            self._new_cluster(
                i,
                center_real[i],
                center_imag[i],
                harmonic,
                radius=radius[i],
                radius_minor=radius_minor[i],
                angle=angle[i],
            )
            for i in range(n_clusters)
        ]

        # Draw ellipses for the clusters (only once, not per layer)
        self._draw_cluster_ellipses(
            center_real,
            center_imag,
            radius,
            radius_minor,
            angle,
            harmonic,
        )
        self._populate_cluster_table()

        # Apply the same cluster parameters to each layer
        for layer, g, s in layer_data:
            selection_map = np.zeros(g.shape, dtype=np.uint32)
            for idx, cluster in enumerate(self._clusters):
                mask = mask_from_elliptic_cursor(
                    g,
                    s,
                    cluster["g"],
                    cluster["s"],
                    radius=cluster["radius"],
                    radius_minor=cluster["radius_minor"],
                    angle=cluster["angle"],
                )
                selection_map[mask] = idx + 1
            self._create_or_update_labels_layer(layer, selection_map)

    def _apply_kmeans(
        self, layer_data, g_merged, s_merged, n_clusters, harmonic
    ):
        """Partition the phasors with k-means and label each layer."""
        # phasorpy only skips NaN coordinates; infinities would reach
        # scikit-learn and make it fail, so treat them as missing too.
        finite = np.isfinite(g_merged) & np.isfinite(s_merged)
        center_real, center_imag, labels = phasor_cluster_kmeans(
            np.where(finite, g_merged, np.nan),
            np.where(finite, s_merged, np.nan),
            clusters=n_clusters,
            **self._clustering_kwargs(self.METHOD_KMEANS),
        )

        self._cluster_method = self.METHOD_KMEANS
        self._clusters = [
            self._new_cluster(i, center_real[i], center_imag[i], harmonic)
            for i in range(n_clusters)
        ]
        self._populate_cluster_table()

        # Labels are -1 for missing coordinates; shift so 0 means "none"
        # and cluster i is labelled i + 1, as for GMM.
        cluster_ids = (labels.astype(np.int64) + 1).astype(np.uint32)
        offset = 0
        for layer, g, _ in layer_data:
            selection_map = cluster_ids[offset : offset + g.size].reshape(
                g.shape
            )
            offset += g.size
            self._create_or_update_labels_layer(layer, selection_map)

    def _update_cluster_table_height(self):
        """Resize the table to exactly fit its header and rows.

        The table's own vertical scrollbar is disabled (see ``_setup_ui``) so
        it never scrolls internally; instead it reports a fixed height that
        fits all rows, and the enclosing tab's scroll area scrolls the whole
        table into view.
        """
        self.cluster_table.resizeRowsToContents()
        header_height = self.cluster_table.horizontalHeader().height()
        rows_height = sum(
            self.cluster_table.rowHeight(row)
            for row in range(self.cluster_table.rowCount())
        )
        frame = 2 * self.cluster_table.frameWidth()
        self.cluster_table.setFixedHeight(header_height + rows_height + frame)

    def _populate_cluster_table(self):
        """Populate the table with cluster information."""
        self.cluster_table.setRowCount(0)
        # K-means clusters are not ellipses, so they have no radii.
        self.cluster_table.setColumnHidden(2, self._is_kmeans())
        self.cluster_table.setColumnHidden(3, self._is_kmeans())

        for cluster_idx, cluster in enumerate(self._clusters):
            table_row = self.cluster_table.rowCount()
            self.cluster_table.insertRow(table_row)

            # G label (read-only)
            g_label = QLabel(f"{cluster['g']:.3f}")
            g_label.setAlignment(Qt.AlignCenter)
            self.cluster_table.setCellWidget(table_row, 0, g_label)

            # S label (read-only)
            s_label = QLabel(f"{cluster['s']:.3f}")
            s_label.setAlignment(Qt.AlignCenter)
            self.cluster_table.setCellWidget(table_row, 1, s_label)

            # Major and minor radius labels (read-only)
            for column, key in ((2, "radius"), (3, "radius_minor")):
                value = cluster.get(key)
                radius_label = QLabel("-" if value is None else f"{value:.3f}")
                radius_label.setAlignment(Qt.AlignCenter)
                self.cluster_table.setCellWidget(
                    table_row, column, radius_label
                )

            # Color button (editable)
            color_button = ColorButton(cluster["color"])
            color_button.color_changed.connect(
                lambda c, idx=cluster_idx: self._on_cluster_color_changed(
                    idx, c
                )
            )
            self.cluster_table.setCellWidget(table_row, 4, color_button)

            # Count label
            count_label = QLabel("-")
            count_label.setAlignment(Qt.AlignCenter)
            self.cluster_table.setCellWidget(table_row, 5, count_label)

            # Percentage label
            percentage_label = QLabel("-")
            percentage_label.setAlignment(Qt.AlignCenter)
            self.cluster_table.setCellWidget(table_row, 6, percentage_label)

            # Remove button
            remove_button = make_trash_button("Remove this cluster.", size=25)
            remove_button.clicked.connect(
                lambda _, idx=cluster_idx: self._remove_cluster(idx)
            )
            self.cluster_table.setCellWidget(table_row, 7, remove_button)

        self._update_cluster_table_height()

    def _on_cluster_color_changed(self, cluster_idx, new_color):
        """Handle color change for a cluster."""
        if cluster_idx < 0 or cluster_idx >= len(self._clusters):
            return

        # Update cluster color
        self._clusters[cluster_idx]["color"] = new_color

        # Redraw ellipse with new color
        self._redraw_cluster_ellipse(cluster_idx)

        # Update all labels layers with new color
        self._update_all_labels_layer_colors()

        self._draw_centroids()
        self.refresh_phasor_plot_coloring()

        # Redraw canvas
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _redraw_cluster_ellipse(self, cluster_idx):
        """Redraw a specific cluster ellipse with updated color."""
        if cluster_idx < 0 or cluster_idx >= len(self._clusters):
            return
        if cluster_idx >= len(self._ellipse_patches):
            return

        cluster = self._clusters[cluster_idx]
        patch = self._ellipse_patches[cluster_idx]

        # Update patch color
        color = cluster["color"]
        color_rgb = (color.redF(), color.greenF(), color.blueF())
        patch.set_edgecolor(color_rgb)

    def _remove_cluster(self, cluster_idx):
        """Remove a specific cluster."""
        if cluster_idx < 0 or cluster_idx >= len(self._clusters):
            return

        # Remove ellipse patch
        if cluster_idx < len(self._ellipse_patches):
            with contextlib.suppress(ValueError):
                self._ellipse_patches[cluster_idx].remove()
            self._ellipse_patches.pop(cluster_idx)

        # Remove cluster data
        self._clusters.pop(cluster_idx)
        if self._is_kmeans():
            # K-means labels cannot be recomputed from cluster geometry:
            # unassign the removed cluster's pixels and shift the ids of
            # the clusters after it down by one.
            removed_id = cluster_idx + 1
            for selection_map in self._cluster_maps.values():
                selection_map[selection_map == removed_id] = 0
                selection_map[selection_map > removed_id] -= 1

        # Rebuild table
        self._populate_cluster_table()

        # Reapply clustering to all layers with remaining clusters
        if self._clusters:
            self._reapply_clustering_to_layers()
            self._update_cluster_statistics()
            self._draw_centroids()
            self.refresh_phasor_plot_coloring()
        else:
            # If no clusters left, clear everything
            self._clear_clusters()

        # Redraw canvas
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _reapply_clustering_to_layers(self):
        """Reapply clustering to all selected layers using current cluster parameters."""
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return

        if self._is_kmeans():
            # The stored per-pixel assignments are the k-means result.
            for layer in selected_layers:
                selection_map = self._cluster_maps.get(layer.name)
                if selection_map is not None:
                    self._create_or_update_labels_layer(layer, selection_map)
            return

        current_harmonic = self.parent_widget.harmonic

        with batched_layer_updates(self.viewer):
            for layer in selected_layers:
                g_array = layer.metadata.get("G")
                s_array = layer.metadata.get("S")

                if g_array is None or s_array is None:
                    continue

                # Extract correct harmonic if arrays are 3D
                if g_array.ndim > layer.data.ndim:
                    harmonics_array = layer.metadata.get("harmonics")
                    if harmonics_array is not None:
                        harmonics_array = np.atleast_1d(harmonics_array)
                        try:
                            matches = harmonics_array == current_harmonic
                            harmonic_idx = int(np.where(matches)[0][0])
                        except (IndexError, ValueError):
                            continue
                    else:
                        harmonic_idx = 0
                    g = g_array[harmonic_idx]
                    s = s_array[harmonic_idx]
                else:
                    g = g_array
                    s = s_array

                spatial_shape = layer.data.shape

                # Create selection map
                selection_map = np.zeros(spatial_shape, dtype=np.uint32)

                # Apply each cluster
                for idx, cluster in enumerate(self._clusters):
                    if cluster.get("harmonic", 1) != current_harmonic:
                        continue
                    mask = mask_from_elliptic_cursor(
                        g,
                        s,
                        cluster["g"],
                        cluster["s"],
                        radius=cluster["radius"],
                        radius_minor=cluster["radius_minor"],
                        angle=cluster["angle"],
                    )
                    selection_map[mask] = idx + 1

                # Update labels layer
                self._create_or_update_labels_layer(layer, selection_map)

    def _update_cluster_statistics(self):
        """Update the cluster table counts and the per-layer table rows."""
        if self.parent_widget is None:
            return

        self.statistics_rows = []
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            _publish_selection_statistics(self.parent_widget)
            return

        if self._is_kmeans():
            self._update_kmeans_statistics(selected_layers)
            _publish_selection_statistics(self.parent_widget)
            return

        current_harmonic = self.parent_widget.harmonic

        # (name, g, s, valid pixels) of each layer with this harmonic.
        layers = []
        for layer in selected_layers:
            g, s = CursorSelectionWidget._layer_harmonic_arrays(
                layer, current_harmonic
            )
            if g is None:
                continue
            valid = int(np.sum(np.isfinite(g) & np.isfinite(s)))
            layers.append((layer.name, g, s, valid))
        total_valid_pixels = sum(layer[3] for layer in layers)

        # {cluster index: [pixels in each layer]}
        layer_counts = {}
        if total_valid_pixels:
            for cluster_idx, cluster in enumerate(self._clusters):
                if cluster.get("harmonic", 1) != current_harmonic:
                    continue
                layer_counts[cluster_idx] = [
                    int(
                        np.sum(
                            mask_from_elliptic_cursor(
                                g,
                                s,
                                cluster["g"],
                                cluster["s"],
                                radius=cluster["radius"],
                                radius_minor=cluster["radius_minor"],
                                angle=cluster["angle"],
                            )
                        )
                    )
                    for _, g, s, _ in layers
                ]
        self._set_cluster_statistics(layer_counts, layers)
        _publish_selection_statistics(self.parent_widget)

    def _set_cluster_statistics(self, layer_counts, layers):
        """Fill the cluster table counts and the per-layer table rows.

        ``layer_counts`` maps a cluster index to its pixel count in each of
        ``layers``, a list of ``(name, ..., valid pixels)`` tuples whose
        last item is the layer's valid pixel count.
        """
        total_valid_pixels = sum(layer[-1] for layer in layers)
        for table_row in range(
            min(self.cluster_table.rowCount(), len(self._clusters))
        ):
            count_label = self.cluster_table.cellWidget(table_row, 5)
            percentage_label = self.cluster_table.cellWidget(table_row, 6)
            if total_valid_pixels == 0:
                count_label.setText("-")
                percentage_label.setText("-")
                continue
            counts = layer_counts.get(table_row, [])
            count = sum(counts)
            count_label.setText(str(count))
            percentage_label.setText(f"{count / total_valid_pixels * 100:.1f}")
            cluster = self._clusters[table_row]
            description = f"G={cluster['g']:.3f}, S={cluster['s']:.3f}"
            if self._is_kmeans():
                description = f"K-means centroid: {description}"
            else:
                description = (
                    f"GMM ellipse: {description}, radii="
                    f"{cluster['radius']:.3f}/{cluster['radius_minor']:.3f}"
                )
            # A cluster of another harmonic has no counts, hence no rows.
            for layer, layer_count in zip(layers, counts, strict=False):
                self.statistics_rows.append(
                    selection_statistics_row(
                        f"Cluster {table_row + 1}",
                        description,
                        cluster["color"],
                        layer[0],
                        layer_count,
                        layer[-1],
                    )
                )

    def _update_kmeans_statistics(self, selected_layers):
        """Fill the statistics from the k-means labels.

        Percentages are relative to every valid pixel at the clustering
        harmonic, so they keep adding up to what is left after a cluster
        is removed instead of being renormalised.
        """
        if not self._clusters:
            return
        harmonic = self._clusters[0]["harmonic"]
        n_ids = len(self._clusters) + 1
        layers = []
        per_layer = []
        for layer in selected_layers:
            selection_map = self._cluster_maps.get(layer.name)
            g, s = CursorSelectionWidget._layer_harmonic_arrays(
                layer, harmonic
            )
            if (
                selection_map is None
                or g is None
                or g.shape != selection_map.shape
            ):
                continue
            layers.append(
                (
                    layer.name,
                    int(np.count_nonzero(np.isfinite(g) & np.isfinite(s))),
                )
            )
            per_layer.append(
                np.bincount(selection_map.ravel(), minlength=n_ids)[:n_ids]
            )
        layer_counts = {
            index: [int(counts[index + 1]) for counts in per_layer]
            for index in range(len(self._clusters))
        }
        self._set_cluster_statistics(layer_counts, layers)

    def _draw_centroids(self):
        """Draw a marker on each cluster center, if centroids are shown."""
        self._clear_centroids()
        if self.parent_widget is None or not (
            self.show_centroids_toggle.isChecked()
        ):
            return

        ax = self.parent_widget.canvas_widget.axes
        current_harmonic = self.parent_widget.harmonic
        for cluster in self._clusters:
            if cluster.get("harmonic", 1) != current_harmonic:
                continue
            color = cluster["color"]
            style = self.centroid_style
            # Added as a bare line (not ``ax.plot``) so the marker never
            # rescales the phasor plot axes.
            marker = Line2D(
                [cluster["g"]],
                [cluster["s"]],
                linestyle="none",
                marker=style["marker"],
                markersize=style["size"],
                markerfacecolor=(color.redF(), color.greenF(), color.blueF()),
                markeredgecolor=style["edge_color"],
                markeredgewidth=style["edge_width"],
                zorder=6,
            )
            ax.add_line(marker)
            self._centroid_artists.append(marker)

    def _clear_centroids(self):
        """Remove the centroid markers from the phasor plot."""
        for marker in self._centroid_artists:
            with contextlib.suppress(ValueError):
                marker.remove()
        self._centroid_artists.clear()

    def _on_show_centroids(self, _checked=None):
        """Show or hide the centroid markers after the toggle changes."""
        self._draw_centroids()
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _open_centroid_style_dialog(self):
        """Open the dialog editing the style of the centroid markers."""
        if (
            self.centroid_style_dialog is not None
            and self.centroid_style_dialog.isVisible()
        ):
            self.centroid_style_dialog.raise_()
            self.centroid_style_dialog.activateWindow()
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Centroid Style")
        dialog.setMinimumWidth(360)
        vbox = QVBoxLayout(dialog)
        style = self.centroid_style

        marker_row = QHBoxLayout()
        marker_row.addWidget(QLabel("Marker:"))
        self.centroid_marker_combobox = QComboBox()
        markers = [marker for _, marker in self.CENTROID_MARKERS]
        self.centroid_marker_combobox.addItems(
            [text for text, _ in self.CENTROID_MARKERS]
        )
        self.centroid_marker_combobox.setCurrentIndex(
            markers.index(style["marker"])
        )
        self.centroid_marker_combobox.currentIndexChanged.connect(
            lambda index: self._set_centroid_style("marker", markers[index])
        )
        marker_row.addWidget(self.centroid_marker_combobox, 1)
        vbox.addLayout(marker_row)

        size_row, _, self.centroid_size_spin = make_slider_spin_row(
            "Size:",
            2.0,
            30.0,
            style["size"],
            1,
            lambda value: self._set_centroid_style("size", value),
            step=0.5,
        )
        vbox.addLayout(size_row)
        edge_row, _, self.centroid_edge_width_spin = make_slider_spin_row(
            "Edge width:",
            0.0,
            5.0,
            style["edge_width"],
            1,
            lambda value: self._set_centroid_style("edge_width", value),
        )
        vbox.addLayout(edge_row)

        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Edge color:"))
        self.centroid_edge_color_button = ColorButton(
            QColor(style["edge_color"])
        )
        self.centroid_edge_color_button.color_changed.connect(
            lambda color: self._set_centroid_style("edge_color", color.name())
        )
        color_row.addWidget(self.centroid_edge_color_button)
        color_row.addStretch()
        vbox.addLayout(color_row)

        buttons_layout = QHBoxLayout()
        self.centroid_style_reset_button = QPushButton("Reset")
        self.centroid_style_reset_button.setToolTip(
            "Restore the default centroid style."
        )
        self.centroid_style_reset_button.clicked.connect(
            self._reset_centroid_style
        )
        buttons_layout.addWidget(self.centroid_style_reset_button)
        buttons_layout.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.close)
        buttons_layout.addWidget(close_button)
        vbox.addLayout(buttons_layout)

        self.centroid_style_dialog = dialog
        dialog.show()

    def _reset_centroid_style(self):
        """Restore the default centroid style."""
        default = self.DEFAULT_CENTROID_STYLE
        # The controls drive the style through their value handlers.
        markers = [marker for _, marker in self.CENTROID_MARKERS]
        self.centroid_marker_combobox.setCurrentIndex(
            markers.index(default["marker"])
        )
        self.centroid_size_spin.setValue(default["size"])
        self.centroid_edge_width_spin.setValue(default["edge_width"])
        self.centroid_edge_color_button.set_color(
            QColor(default["edge_color"])
        )
        self._set_centroid_style("edge_color", default["edge_color"])

    def _set_centroid_style(self, key, value):
        """Change one property of the centroid markers and redraw them.

        Markers hidden by another mode or tab stay hidden; they take the
        new style when they are drawn again.
        """
        self.centroid_style[key] = value
        if self._centroid_artists:
            self._on_show_centroids()

    def _clustering_mode_active(self):
        """Return whether this mode is what the Selection tab shows."""
        plotter = self.parent_widget
        selection_tab = getattr(plotter, "selection_tab", None)
        if selection_tab is None:
            return False
        tab_widget = getattr(plotter, "tab_widget", None)
        return (
            tab_widget is not None
            and tab_widget.currentWidget() is selection_tab
            and selection_tab.selection_mode_combobox.currentIndex() == 1
        )

    def phasor_plot_selection_data(self):
        """Return the per-point cluster ids to colour the phasor plot with.

        Returns
        -------
        tuple or None
            ``(cluster_ids, colors)``: one cluster id per plotted point (0 =
            no cluster), in the same order as
            :meth:`PlotterWidget.get_merged_features`, and the RGBA colour
            of each cluster id starting at 1. ``None`` when the plot should
            not be coloured by cluster.
        """
        if (
            not self._clusters
            or not self._cluster_maps
            or not self.color_plot_toggle.isChecked()
            or not self._clustering_mode_active()
        ):
            return None

        plotter = self.parent_widget
        harmonic = plotter.harmonic
        if self._clusters[0].get("harmonic", 1) != harmonic:
            return None

        all_ids = []
        for layer in self._get_selected_layers():
            g, s = CursorSelectionWidget._layer_harmonic_arrays(
                layer, harmonic
            )
            if g is None:
                continue
            # Mirror ``get_merged_features`` so the ids line up with the
            # plotted points.
            valid = ~np.isnan(g.ravel()) & ~np.isnan(s.ravel())
            valid = plotter.frame_context.filter_valid(valid, g.shape)
            selection_map = self._cluster_maps.get(layer.name)
            if selection_map is None or selection_map.shape != g.shape:
                all_ids.append(np.zeros(np.count_nonzero(valid), np.uint32))
            else:
                all_ids.append(selection_map.ravel()[valid])

        if not all_ids:
            return None
        colors = [
            (c.redF(), c.greenF(), c.blueF(), 1.0)
            for c in (cluster["color"] for cluster in self._clusters)
        ]
        return np.concatenate(all_ids), colors

    def refresh_phasor_plot_coloring(self, _checked=None):
        """Replot so the phasor plot picks up the current cluster colours.

        The plotter asks :meth:`phasor_plot_selection_data` for the colours
        on every replot, so this also removes them once they no longer
        apply (toggle off, clusters cleared, another mode or tab shown).
        """
        plotter = self.parent_widget
        if plotter is None or not plotter.has_phasor_data():
            return
        if not self._clusters and not plotter._cluster_coloring_active:
            return
        plotter.plot()

    def release_phasor_plot_coloring(self):
        """Remove the cluster colours if they are on the phasor plot."""
        plotter = self.parent_widget
        if plotter is not None and plotter._cluster_coloring_active:
            plotter.plot()

    def _draw_cluster_ellipses(
        self,
        center_real,
        center_imag,
        radius,
        radius_minor,
        angle,
        harmonic=None,
    ):
        """Draw ellipses representing the clusters on the phasor plot."""
        if self.parent_widget is None:
            return

        # Only draw if no harmonic specified or if it matches current harmonic
        if harmonic is not None and harmonic != self.parent_widget.harmonic:
            return

        ax = self.parent_widget.canvas_widget.axes

        n_clusters = len(center_real)
        for i in range(n_clusters):
            # Get color for this cluster
            color_idx = i % len(self.DEFAULT_COLORS)
            color = self.DEFAULT_COLORS[color_idx]
            color_rgb = (color.redF(), color.greenF(), color.blueF())

            # Use parameters directly from phasor_cluster_gmm
            # Width and height are 2 * radius (major and minor)
            width = 2 * radius[i]
            height = 2 * radius_minor[i]
            # Use angle directly from phasorpy
            angle_degrees = np.degrees(angle[i])

            # Create ellipse patch (non-pickable, so not draggable)
            ellipse = Ellipse(
                xy=(center_real[i], center_imag[i]),
                width=width,
                height=height,
                angle=angle_degrees,
                edgecolor=color_rgb,
                facecolor="none",
                linewidth=2,
                alpha=1,
                picker=False,  # Not pickable, so not draggable
                # transform=ax.transData
            )

            ax.add_patch(ellipse)
            self._ellipse_patches.append(ellipse)

    def _clear_clusters(self, clear_patches_only=False):
        """Clear all clusters and their visual representations."""
        # Remove ellipse patches from canvas
        for patch in self._ellipse_patches:
            with contextlib.suppress(ValueError):
                patch.remove()

        self._ellipse_patches.clear()

        if not clear_patches_only:
            # Clear table
            self.cluster_table.setRowCount(0)
            self._update_cluster_table_height()

            # Remove all labels layers
            self._clear_all_labels_layers()

            self._clusters.clear()
            self._cluster_method = None
            self._label_layers.clear()
            self.clear_button.setEnabled(False)
            self._clear_centroids()
            self.release_phasor_plot_coloring()
            self.statistics_rows = []
            _publish_selection_statistics(self.parent_widget)

        # Redraw canvas
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _clear_all_labels_layers(self):
        """Remove all cluster selection labels layers."""
        with batched_layer_updates(self.viewer):
            for _layer_name, labels_layer in list(self._label_layers.items()):
                try:
                    if labels_layer in self.viewer.layers:
                        self.viewer.layers.remove(labels_layer)
                except (ValueError, KeyError):
                    pass
        self._label_layers.clear()
        self._cluster_maps.clear()

    def clear_all_patches(self):
        """Clear all patches from the canvas (called when switching modes)."""
        for patch in self._ellipse_patches:
            with contextlib.suppress(ValueError):
                patch.remove()
        self._ellipse_patches.clear()
        self._clear_centroids()

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def redraw_all_patches(self):
        """Redraw all patches on the canvas (called when switching back to clustering mode)."""
        # Clear existing patches first
        self.clear_all_patches()

        # Redraw ellipses for all clusters
        if self.parent_widget is None:
            return

        ax = self.parent_widget.canvas_widget.axes
        current_harmonic = self.parent_widget.harmonic

        for cluster in self._clusters:
            # Only draw if harmonic matches; k-means clusters have no ellipse
            if (
                cluster.get("harmonic", 1) != current_harmonic
                or "radius" not in cluster
            ):
                continue

            color = cluster["color"]
            color_rgb = (color.redF(), color.greenF(), color.blueF())

            width = 2 * cluster["radius"]
            height = 2 * cluster["radius_minor"]
            angle_degrees = np.degrees(cluster["angle"])

            ellipse = Ellipse(
                xy=(cluster["g"], cluster["s"]),
                width=width,
                height=height,
                angle=angle_degrees,
                edgecolor=color_rgb,
                facecolor="none",
                linewidth=2,
                alpha=1,
                picker=False,
            )

            ax.add_patch(ellipse)
            self._ellipse_patches.append(ellipse)

        self._draw_centroids()
        self.parent_widget.canvas_widget.canvas.draw_idle()

    def on_harmonic_changed(self):
        """Called when the harmonic selection changes. Redraws cluster ellipses to show only those matching the current harmonic."""
        self.redraw_all_patches()
        if self._clusters:
            self._update_cluster_statistics()

    def _create_or_update_labels_layer(self, image_layer, selection_map):
        """Create or update the labels layer for the cluster selection."""
        layer_name = analysis_layer_name("Cluster Selection", image_layer.name)
        self._cluster_maps[image_layer.name] = selection_map

        color_dict = {None: (0, 0, 0, 0)}
        for idx, cluster in enumerate(self._clusters):
            color = cluster["color"]
            color_dict[idx + 1] = (
                color.redF(),
                color.greenF(),
                color.blueF(),
                1.0,
            )

        existing_layer = self._label_layers.get(image_layer.name)

        if existing_layer is not None and existing_layer in self.viewer.layers:
            existing_layer.data = selection_map
            existing_layer.colormap = DirectLabelColormap(
                color_dict=color_dict, name="cluster_colors"
            )
            set_layer_visible(existing_layer, True)
        else:
            labels_layer = Labels(
                selection_map,
                name=layer_name,
                scale=image_layer.scale,
                units=image_layer.units,
                colormap=DirectLabelColormap(
                    color_dict=color_dict, name="cluster_colors"
                ),
                metadata={
                    "napari_phasors_selection_type": "automatic_clustering",
                    "napari_phasors_source_layer": image_layer.name,
                },
            )
            labels_layer = self.viewer.add_layer(labels_layer)
            self._label_layers[image_layer.name] = labels_layer

    def _update_all_labels_layer_colors(self):
        """Update colors in all labels layers after color changes."""
        color_dict = {None: (0, 0, 0, 0)}
        for idx, cluster in enumerate(self._clusters):
            color = cluster["color"]
            color_dict[idx + 1] = (
                color.redF(),
                color.greenF(),
                color.blueF(),
                1.0,
            )

        for _layer_name, labels_layer in self._label_layers.items():
            if labels_layer in self.viewer.layers:
                labels_layer.colormap = DirectLabelColormap(
                    color_dict=color_dict, name="cluster_colors"
                )

    def _get_selected_layers(self):
        """Get all currently selected layers."""
        if self.parent_widget is None:
            return []
        return self.parent_widget.get_selected_layers()

    def _clustering_validation(self):
        """Return ``None`` if clustering can run, else the missing-input msg."""
        if self.parent_widget is None or not self._get_selected_layers():
            return "Select at least one image layer with phasor features."
        return None

    def _refresh_apply_button_if_ready(self):
        """Re-evaluate the Apply button state if it has been wired up."""
        refresh = getattr(self, "_refresh_apply_button", None)
        if refresh is not None:
            refresh()

    def _on_image_layer_changed(self):
        """Callback when image layer changes - clear clusters."""
        self._clear_clusters()
        self._refresh_apply_button_if_ready()


class MixedValueSpinBox(QDoubleSpinBox):
    """Spin box that can show a dash for "the selected cursors disagree".

    While mixed it displays :attr:`MIXED_TEXT` instead of a number and
    keeps quiet about the value it happens to hold — that value belongs to
    one cursor, and reporting it would push it onto all the others. Typing
    a value (committed with Enter or by leaving the field) or stepping with
    the arrows resolves the state.

    The resolved value arrives as :attr:`valueCommitted` rather than
    ``valueChanged``, because the value a user types into a mixed field is
    often the one the box already holds — which ``valueChanged`` would not
    report.
    """

    #: Emitted when the user resolves a mixed field, even when the number
    #: itself did not change.
    valueCommitted = Signal(float)

    #: Shown in place of a number while the selected cursors disagree.
    MIXED_TEXT = "—"

    def __init__(self, *args, **kwargs):
        """Build a spin box that starts in the ordinary (numeric) state."""
        super().__init__(*args, **kwargs)
        self._mixed = False
        self._edited_while_mixed = False
        self.lineEdit().textEdited.connect(self._on_text_edited)
        self.editingFinished.connect(self._on_editing_finished)

    def isMixed(self):
        """Return whether the dash is being shown instead of a value."""
        return self._mixed

    def setMixed(self, mixed=True):
        """Show (``True``) or stop showing the "values differ" dash."""
        if self._mixed == mixed:
            return
        self._mixed = mixed
        self._edited_while_mixed = False
        # Interpreting each keystroke rewrites the field from the current
        # value, which would replace the dash - and then whatever the user
        # is halfway through typing - so only track the keyboard once a
        # real number is on display.
        self.setKeyboardTracking(not mixed)
        self.lineEdit().setText(
            self.prefix() + self.textFromValue(self.value()) + self.suffix()
        )

    def textFromValue(self, value):
        """Render *value*, or the dash while mixed."""
        if self._mixed:
            return self.MIXED_TEXT
        return super().textFromValue(value)

    def valueFromText(self, text):
        """Read *text*, treating the dash as "unchanged"."""
        if text.strip() == self.MIXED_TEXT:
            return self.value()
        return super().valueFromText(text)

    def validate(self, text, pos):
        """Accept the dash, so it can be shown in the line edit."""
        if text.strip() == self.MIXED_TEXT:
            return (QValidator.Acceptable, text, pos)
        return super().validate(text, pos)

    def setValue(self, value):
        """Assign *value*, which also resolves a mixed field.

        Only reached from Python: Qt's own interpretation of what is being
        typed goes through the base class, so it cannot clear the dash by
        itself.
        """
        self.setMixed(False)
        super().setValue(value)

    def stepBy(self, steps):
        """Step the value, committing it when that resolves a mixed field."""
        super().stepBy(steps)
        if self._mixed:
            self._commit()

    def focusInEvent(self, event):
        """Start each visit to the field with no pending edit."""
        self._edited_while_mixed = False
        super().focusInEvent(event)

    def _on_text_edited(self, _text):
        """Note that the user is typing into a mixed field."""
        self._edited_while_mixed = self._mixed

    def _on_editing_finished(self):
        """Commit on Enter or focus-out, but only after a real edit."""
        if self._edited_while_mixed:
            self._commit()

    def _commit(self):
        """Leave the mixed state and announce the resolved value."""
        self._edited_while_mixed = False
        value = self.value()
        self.setMixed(False)
        self.valueCommitted.emit(value)


class CursorSelectionWidget(QWidget):
    """
    Unified widget for cursor-based selection in phasor plots.

    Uses a master/detail layout: a compact list of cursor rows (color,
    shape, pixel statistics, visibility and remove controls) and a single
    "Selected Cursor" editor below it showing the selected cursor's
    parameters. Clicking a row — or dragging a cursor on the plot — selects
    it. The shape-specific parameter fields are shown or hidden dynamically
    based on the chosen shape. All cursors (regardless of shape) contribute
    to a single combined ``<image> [Cursor Selection]`` labels layer.

    Parameters
    ----------
    viewer : napari.Viewer
        The napari viewer instance.
    parent_widget : QWidget
        The parent PlotterWidget.
    """

    DEFAULT_COLORS = [
        QColor(int(r * 255), int(g * 255), int(b * 255))
        for r, g, b, _ in [plt.get_cmap("Set1")(i) for i in range(9)]
    ]

    #: Spin box holding each editable cursor parameter, in the order the
    #: editor lays them out.
    PARAM_SPINS = {
        'g': 'g_spin',
        's': 's_spin',
        'radius': 'radius_spin',
        'radius_minor': 'radius_minor_spin',
        'angle': 'angle_spin',
        'phase_min': 'phase_min_spin',
        'phase_max': 'phase_max_spin',
        'modulation_min': 'mod_min_spin',
        'modulation_max': 'mod_max_spin',
    }
    CURSOR_PARAMS_BY_TYPE = {
        'circular': {'g', 's', 'radius'},
        'elliptic': {'g', 's', 'radius', 'radius_minor', 'angle'},
        'polar': {
            'phase_min',
            'phase_max',
            'modulation_min',
            'modulation_max',
        },
    }
    #: Shown on a parameter that a batch edit will write to every selected
    #: cursor, and on one that only some of them have.
    BATCH_TOOLTIP = "Batch edit: modifies all selected cursors."
    UNSHARED_TOOLTIP = (
        "Disabled: parameter not shared across all selected cursors."
    )

    @classmethod
    def _shared_params(cls, cursors):
        """Return the set of parameter names shared by all ``cursors``."""
        if not cursors:
            return set()
        param_sets = [
            cls.CURSOR_PARAMS_BY_TYPE.get(c['type'], set()) for c in cursors
        ]
        return set.intersection(*param_sets)

    @property
    def _selected_cursor(self):
        """Return the primary / last selected cursor, or None."""
        return self._selected_cursors[-1] if self._selected_cursors else None

    def __init__(self, viewer, parent_widget):
        """Initialize the CursorSelectionWidget."""
        super().__init__()
        self.viewer = viewer
        self.parent_widget = parent_widget

        # Each cursor is a dict carrying both its data and its row widgets.
        self._cursors = []
        #: Per-layer rows of the statistics table.
        self.statistics_rows = []
        self._selected_cursors = []
        self._last_clicked_cursor = None
        self._phasors_selected_layer = None

        # Outline style shared by every cursor patch.
        self.cursor_outline_width = DEFAULT_CURSOR_OUTLINE_WIDTH
        self.cursor_outline_alpha = DEFAULT_CURSOR_OUTLINE_ALPHA
        self.cursor_style_dialog = None

        # Dragging state
        self._dragging_cursor = None
        self._drag_offset = (0, 0)
        self._drag_mode = None
        self._drag_start_angle = 0.0
        self._drag_start_cursor_angle = 0.0
        self._polar_edge = None

        # Autoupdate state (not stored in metadata)
        self._autoupdate_enabled = False
        # Whether a selection has been computed at least once. Visibility
        # toggles keep the selection in sync while this is True, even if the
        # selection layer was momentarily removed (e.g. all cursors hidden).
        self._selection_active = False

        self._setup_ui()
        self._connect_drag_events()

    # ------------------------------------------------------------------ UI
    def _setup_ui(self):
        """Set up the user interface."""
        self.setStyleSheet(analysis_section_stylesheet())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 5, 0, 0)

        # Cursors section ----------------------------------------------------
        cursors_box, cursors_box_layout = make_section("Cursors")

        # Container holding one QFrame per cursor row.
        self._rows_container = QWidget()
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        cursors_box_layout.addWidget(self._rows_container)

        # "Add Cursor" button, full width.
        self.add_cursor_button = QPushButton("+ Add Cursor")
        self.add_cursor_button.setToolTip(
            "Add a new cursor row (defaults to a circular cursor)."
        )
        self.add_cursor_button.clicked.connect(lambda: self._add_cursor())
        cursors_box_layout.addWidget(self.add_cursor_button)
        layout.addWidget(cursors_box)

        # Editor for the selected cursor's parameters.
        self._editor_box, editor_layout = make_section("Selected Cursor")
        self._details_stack = CurrentPageStackedWidget()
        editor_layout.addWidget(self._details_stack)
        self._editor_box.setVisible(False)
        layout.addWidget(self._editor_box)

        # Display settings section.
        display_box, display_box_layout = make_section("Display settings")
        buttons_row = QHBoxLayout()
        self.cursor_style_button = QPushButton("Edit Cursor Style...")
        self.cursor_style_button.setToolTip(
            "Edit the width and transparency of the cursor outlines in the "
            "phasor plot."
        )
        self.cursor_style_button.clicked.connect(
            self._open_cursor_style_dialog
        )
        buttons_row.addWidget(self.cursor_style_button)
        buttons_row.addStretch()
        display_box_layout.addLayout(buttons_row)
        layout.addWidget(display_box)

        # Prominent "Calculate" button — the primary action of the tab.
        self.calculate_button = QPushButton("Calculate Selection")
        self.calculate_button.setToolTip(
            "Compute the selection from the current (visible) cursors."
        )
        self.calculate_button.setMinimumHeight(34)
        self._refresh_calculate_button = setup_primary_button(
            self.calculate_button,
            self._cursor_validation,
            self._on_calculate_clicked,
            ready_tooltip="Compute the selection from the current cursors.",
        )
        # Autoupdate toggle.
        self.autoupdate_checkbox = QWidget()
        autoupdate_layout = QHBoxLayout(self.autoupdate_checkbox)
        autoupdate_layout.setContentsMargins(0, 0, 0, 0)
        self.autoupdate_check = QToggleSwitch("Autoupdate")
        self.autoupdate_check.onColor = QColor("#27ae60")  # Nice Green
        self.autoupdate_check.setChecked(False)
        self.autoupdate_check.setToolTip(
            "Recompute the selection automatically whenever a cursor changes."
        )
        self.autoupdate_check.toggled.connect(self._on_autoupdate_changed)
        autoupdate_layout.addWidget(self.autoupdate_check)

        # The button and the switch beside it are not part of the scrolling
        # content: the tab pins them under it, where they stay reachable
        # however many cursors are listed above.
        self.run_row = QWidget()
        run_row_layout = QHBoxLayout(self.run_row)
        run_row_layout.setContentsMargins(0, 0, 0, 0)
        run_row_layout.setSpacing(8)
        run_row_layout.addWidget(self.calculate_button, 1)
        run_row_layout.addWidget(self.autoupdate_checkbox)

        layout.addStretch()

    def _open_cursor_style_dialog(self):
        """Open the dialog editing the cursor outline style."""
        if (
            self.cursor_style_dialog is not None
            and self.cursor_style_dialog.isVisible()
        ):
            self.cursor_style_dialog.raise_()
            self.cursor_style_dialog.activateWindow()
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Cursor Style")
        dialog.setMinimumWidth(360)
        vbox = QVBoxLayout(dialog)

        (
            width_row,
            self.cursor_width_slider,
            self.cursor_width_spin,
        ) = make_slider_spin_row(
            "Outline width:",
            0.5,
            10.0,
            self.cursor_outline_width,
            1,
            self._on_cursor_outline_width_changed,
            step=0.5,
        )
        vbox.addLayout(width_row)

        (
            transparency_row,
            self.cursor_transparency_slider,
            self.cursor_transparency_spin,
        ) = make_slider_spin_row(
            "Transparency:",
            0.0,
            1.0,
            1.0 - self.cursor_outline_alpha,
            2,
            self._on_cursor_outline_transparency_changed,
        )
        vbox.addLayout(transparency_row)

        buttons_layout = QHBoxLayout()
        self.cursor_style_reset_button = QPushButton("Reset")
        self.cursor_style_reset_button.setToolTip(
            "Restore the default cursor outline style."
        )
        self.cursor_style_reset_button.clicked.connect(
            self._reset_cursor_style
        )
        buttons_layout.addWidget(self.cursor_style_reset_button)
        buttons_layout.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.close)
        buttons_layout.addWidget(close_button)
        vbox.addLayout(buttons_layout)

        self.cursor_style_dialog = dialog
        dialog.show()

    def _reset_cursor_style(self):
        """Restore the default cursor outline style."""
        # The spinboxes drive their sliders and the value handlers.
        self.cursor_width_spin.setValue(DEFAULT_CURSOR_OUTLINE_WIDTH)
        self.cursor_transparency_spin.setValue(
            1.0 - DEFAULT_CURSOR_OUTLINE_ALPHA
        )
        self.cursor_outline_width = DEFAULT_CURSOR_OUTLINE_WIDTH
        self.cursor_outline_alpha = DEFAULT_CURSOR_OUTLINE_ALPHA
        self._apply_cursor_outline_style()

    def _on_cursor_outline_width_changed(self, value):
        """Apply a new outline width to every cursor patch."""
        self.cursor_outline_width = float(value)
        self._apply_cursor_outline_style()

    def _on_cursor_outline_transparency_changed(self, value):
        """Apply a new outline transparency (0 = opaque) to every cursor."""
        self.cursor_outline_alpha = round(1.0 - float(value), 10)
        self._apply_cursor_outline_style()

    def _apply_cursor_outline_style(self):
        """Restyle the cursor patches on display without recreating them."""
        for cursor in self._cursors:
            patch = cursor.get("patch")
            if patch is None:
                continue
            color = cursor["color"]
            patch.set_linewidth(self.cursor_outline_width)
            patch.set_edgecolor(self._cursor_edge_rgba(color))
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _cursor_edge_rgba(self, color):
        """Return the outline RGBA of a cursor of QColor *color*."""
        return (
            color.redF(),
            color.greenF(),
            color.blueF(),
            self.cursor_outline_alpha,
        )

    def _get_next_color(self):
        """Get the next color from the palette based on current harmonic cursors."""
        if self.parent_widget is None:
            index = 0
        else:
            current_harmonic = self.parent_widget.harmonic
            current_harmonic_count = sum(
                1
                for c in self._cursors
                if c.get("harmonic", 1) == current_harmonic
            )
            index = current_harmonic_count % len(self.DEFAULT_COLORS)
        return self.DEFAULT_COLORS[index]

    def _get_last_radius(self):
        """Get the radius from the last cursor with one, or a default."""
        for cursor in reversed(self._cursors):
            if "radius" in cursor and cursor["radius"] is not None:
                return cursor["radius"]
        return 0.05

    def _axes_center(self):
        """Return the current axes center (g, s), or (0.5, 0.5) as fallback."""
        if (
            self.parent_widget is not None
            and hasattr(self.parent_widget, "canvas_widget")
            and self.parent_widget.canvas_widget is not None
            and hasattr(self.parent_widget.canvas_widget, "axes")
            and self.parent_widget.canvas_widget.axes is not None
        ):
            xlim = self.parent_widget.canvas_widget.axes.get_xlim()
            ylim = self.parent_widget.canvas_widget.axes.get_ylim()
            return (xlim[0] + xlim[1]) / 2.0, (ylim[0] + ylim[1]) / 2.0
        return 0.5, 0.5

    SPINBOX_CHROME = 46

    UNIFORM_SPIN_REF = "-360.0"

    @classmethod
    def _make_spinbox(cls, low, high, value, decimals, step, width_ref=None):
        """Return a ``QDoubleSpinBox`` sized to fit its widest expected value.

        ``width_ref`` overrides the string used to measure the fixed width,
        so related spinboxes can be aligned on a common reference.
        """
        spin = MixedValueSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        if width_ref is None:
            width_ref = max(
                f"{low:.{decimals}f}", f"{high:.{decimals}f}", key=len
            )
        text_width = spin.fontMetrics().horizontalAdvance(width_ref)
        width = max(70, text_width + cls.SPINBOX_CHROME)
        spin.setStyleSheet(f"min-width: {width}px; max-width: {width + 12}px;")
        spin.setMinimumWidth(width)
        return spin

    def _add_cursor(
        self,
        cursor_type="circular",
        g=None,
        s=None,
        radius=None,
        radius_minor=None,
        angle=None,
        phase_min=None,
        phase_max=None,
        modulation_min=None,
        modulation_max=None,
        color=None,
        visible=True,
    ):
        """Add a new cursor row.

        ``cursor_type`` is one of ``"circular"``, ``"elliptic"`` or
        ``"polar"``. Unspecified parameters are filled with sensible
        defaults derived from the current axes so switching shape later
        always has valid values.
        """
        # Tolerate being called as a Qt slot (clicked sends a bool).
        if isinstance(cursor_type, bool):
            cursor_type = "circular"

        center_g, center_s = self._axes_center()

        if g is None:
            g = center_g
        if s is None:
            s = center_s
        g = max(-1.5, min(1.5, g))
        s = max(-1.5, min(1.5, s))

        if radius is None:
            radius = (
                0.1 if cursor_type == "elliptic" else self._get_last_radius()
            )
        if radius_minor is None:
            radius_minor = 0.05
        if angle is None:
            angle = 0.0

        if (
            phase_min is None
            or phase_max is None
            or modulation_min is None
            or modulation_max is None
        ):
            center_phase_deg = np.rad2deg(np.arctan2(center_s, center_g))
            if phase_min is None:
                phase_min = center_phase_deg - 10.0
            if phase_max is None:
                phase_max = center_phase_deg + 10.0
            # A fixed modulation band keeps both edges well inside the
            # universal circle, where they are easy to grab and drag.
            if modulation_min is None:
                modulation_min = 0.2
            if modulation_max is None:
                modulation_max = 0.5

        modulation_min = max(0.0, min(1.0, modulation_min))
        modulation_max = max(0.0, min(1.0, modulation_max))
        if modulation_min > modulation_max:
            modulation_min, modulation_max = modulation_max, modulation_min
        if abs(modulation_max - modulation_min) < 1e-5:
            if abs(modulation_max - 1.0) < 1e-5:
                modulation_min = 0.99
            else:
                modulation_max = modulation_min + 0.01

        if color is None:
            color = self._get_next_color()

        cursor = {
            "type": cursor_type,
            "g": g,
            "s": s,
            "radius": radius,
            "radius_minor": radius_minor,
            "angle": angle,
            "phase_min": phase_min,
            "phase_max": phase_max,
            "modulation_min": modulation_min,
            "modulation_max": modulation_max,
            "color": color,
            "patch": None,
            "visible": bool(visible),
            "harmonic": (
                self.parent_widget.harmonic if self.parent_widget else 1
            ),
        }

        self._build_row(cursor)
        self._cursors.append(cursor)

        self._update_row_visibility()
        self._select_cursor(cursor)
        self._update_cursor_patch(cursor)
        self._refresh_calculate_button_if_ready()

        if self._autoupdate_enabled:
            self._apply_selection()
        else:
            self._update_cursor_statistics()

    ROW_STYLE = (
        "QFrame#cursorRow {"
        "  border: 1px solid rgba(128, 128, 128, 0.35);"
        "  border-radius: 4px;"
        "}"
        'QFrame#cursorRow[selected="true"] {'
        "  border: 1px solid rgba(108, 158, 217, 0.9);"
        "  background-color: rgba(108, 158, 217, 0.12);"
        "}"
    )

    def _build_row(self, cursor):
        """Construct a compact list row plus an editor page for ``cursor``.

        The row shows identity, statistics and actions; the parameter
        fields live on a separate page of ``self._details_stack`` that is
        shown only while this cursor is selected. Widget refs are stored
        on ``cursor``.
        """

        def _labeled(layout, text, widget, tooltip):
            """Add a ``text`` label + ``widget`` to ``layout``, sharing tooltip."""
            label = QLabel(text)
            label.setToolTip(tooltip)
            widget.setToolTip(tooltip)
            layout.addWidget(label)
            layout.addWidget(widget)

        frame = ClickableFrame()
        frame.setObjectName("cursorRow")
        frame.setStyleSheet(self.ROW_STYLE)
        frame.setToolTip("Click to select this cursor and edit it below.")
        frame.setCursor(Qt.PointingHandCursor)
        row_layout = QHBoxLayout(frame)
        row_layout.setContentsMargins(6, 2, 4, 2)
        row_layout.setSpacing(4)

        number_label = QLabel("")

        type_combo = QComboBox()
        type_combo.addItem("Circular", "circular")
        type_combo.addItem("Elliptical", "elliptic")
        type_combo.addItem("Polar", "polar")
        type_combo.setCurrentIndex(type_combo.findData(cursor["type"]))
        type_combo.setToolTip(
            "Cursor shape: a circular, elliptical or polar (wedge) region "
            "of the phasor plot."
        )

        color_button = ColorButton(cursor["color"])
        color_button.setToolTip(
            "Color of this cursor's region in the selection overlay."
        )

        ref = self.UNIFORM_SPIN_REF

        def _grid_label(text, spin, tooltip):
            """QLabel sharing ``tooltip`` with its spin, for a grid cell."""
            lbl = QLabel(text)
            lbl.setToolTip(tooltip)
            spin.setToolTip(tooltip)
            return lbl

        g_spin = self._make_spinbox(-1.5, 1.5, cursor["g"], 2, 0.01, ref)
        s_spin = self._make_spinbox(-1.5, 1.5, cursor["s"], 2, 0.01, ref)
        radius_spin = self._make_spinbox(
            0.001, 1.0, cursor["radius"], 3, 0.01, ref
        )
        radius_minor_spin = self._make_spinbox(
            0.001, 1.0, cursor["radius_minor"], 3, 0.01, ref
        )
        angle_spin = self._make_spinbox(
            -360.0, 360.0, cursor["angle"], 1, 1.0, ref
        )

        radius_label = _grid_label(
            "Radius:",
            radius_spin,
            "Radius of the circular cursor, or the major-axis radius of the "
            "elliptical cursor.",
        )
        radius_minor_label = _grid_label(
            "rₘ:",
            radius_minor_spin,
            "Minor-axis radius of the elliptical cursor.",
        )

        center_widget = QWidget()
        ce_grid = QGridLayout(center_widget)
        ce_grid.setContentsMargins(0, 0, 0, 0)
        ce_grid.setHorizontalSpacing(4)
        ce_grid.setVerticalSpacing(2)
        ce_grid.addWidget(
            _grid_label(
                "Center G:",
                g_spin,
                "G coordinate (horizontal axis) of the cursor center.",
            ),
            0,
            0,
        )
        ce_grid.addWidget(g_spin, 0, 1)
        ce_grid.addWidget(
            _grid_label(
                "S:",
                s_spin,
                "S coordinate (vertical axis) of the cursor center.",
            ),
            0,
            2,
        )
        ce_grid.addWidget(s_spin, 0, 3)
        ce_grid.addWidget(radius_minor_label, 1, 2)
        ce_grid.addWidget(radius_minor_spin, 1, 3)
        ce_grid.setColumnStretch(6, 1)

        elliptic_widget = QWidget()
        elliptic_line = QHBoxLayout(elliptic_widget)
        elliptic_line.setContentsMargins(0, 0, 0, 0)
        elliptic_line.setSpacing(2)
        _labeled(
            elliptic_line,
            "Angle (°):",
            angle_spin,
            "Rotation angle of the elliptical cursor, in degrees.",
        )
        ce_grid.addWidget(elliptic_widget, 1, 4, 1, 2)

        phase_min_spin = self._make_spinbox(
            -360.0, 360.0, cursor["phase_min"], 1, 1.0, ref
        )
        phase_max_spin = self._make_spinbox(
            -360.0, 360.0, cursor["phase_max"], 1, 1.0, ref
        )
        mod_min_spin = self._make_spinbox(
            0.0, 1.0, cursor["modulation_min"], 2, 0.01, ref
        )
        mod_max_spin = self._make_spinbox(
            0.0, 1.0, cursor["modulation_max"], 2, 0.01, ref
        )
        polar_widget = QWidget()
        polar_grid = QGridLayout(polar_widget)
        polar_grid.setContentsMargins(0, 0, 0, 0)
        polar_grid.setHorizontalSpacing(4)
        polar_grid.setVerticalSpacing(2)
        polar_grid.addWidget(
            _grid_label(
                "Phase (°):",
                phase_min_spin,
                "Lower phase bound of the polar cursor, in degrees.",
            ),
            0,
            0,
        )
        polar_grid.addWidget(phase_min_spin, 0, 1)
        polar_grid.addWidget(
            _grid_label(
                "to",
                phase_max_spin,
                "Upper phase bound of the polar cursor, in degrees.",
            ),
            0,
            2,
        )
        polar_grid.addWidget(phase_max_spin, 0, 3)
        polar_grid.addWidget(
            _grid_label(
                "Modulation:",
                mod_min_spin,
                "Lower modulation (radial distance) bound of the polar "
                "cursor.",
            ),
            1,
            0,
        )
        polar_grid.addWidget(mod_min_spin, 1, 1)
        polar_grid.addWidget(
            _grid_label(
                "to",
                mod_max_spin,
                "Upper modulation (radial distance) bound of the polar "
                "cursor.",
            ),
            1,
            2,
        )
        polar_grid.addWidget(mod_max_spin, 1, 3)
        polar_grid.setColumnStretch(4, 1)

        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(2)
        detail_layout.addWidget(center_widget)
        detail_layout.addWidget(polar_widget)

        count_label = QLabel("-")
        count_label.setAlignment(Qt.AlignCenter)
        count_label.setMinimumWidth(45)
        count_label.setToolTip("Number of pixels inside this cursor's region.")
        percentage_label = QLabel("-")
        percentage_label.setAlignment(Qt.AlignCenter)
        percentage_label.setMinimumWidth(40)
        percentage_label.setToolTip(
            "Percentage of valid pixels inside this cursor's region."
        )

        n_label = QLabel("n:")
        n_label.setToolTip("Number of pixels inside this cursor's region.")
        pct_label = QLabel("%:")
        pct_label.setToolTip(
            "Percentage of valid pixels inside this cursor's region."
        )

        visibility_button = QPushButton()
        visibility_button.setFixedSize(25, 25)
        visibility_button.setIconSize(QSize(18, 18))

        remove_button = make_trash_button("Remove this cursor.", size=25)

        row_layout.addWidget(number_label)
        row_layout.addWidget(color_button)
        row_layout.addWidget(type_combo)
        row_layout.addStretch()
        row_layout.addWidget(n_label)
        row_layout.addWidget(count_label)
        row_layout.addWidget(pct_label)
        row_layout.addWidget(percentage_label)
        row_layout.addWidget(visibility_button)
        row_layout.addWidget(remove_button)

        cursor.update(
            {
                "row": frame,
                "detail": detail,
                "number_label": number_label,
                "type_combo": type_combo,
                "color_button": color_button,
                "center_widget": center_widget,
                "ce_grid": ce_grid,
                "g_spin": g_spin,
                "s_spin": s_spin,
                "radius_label": radius_label,
                "radius_spin": radius_spin,
                "radius_minor_label": radius_minor_label,
                "radius_minor_spin": radius_minor_spin,
                "elliptic_widget": elliptic_widget,
                "angle_spin": angle_spin,
                "polar_widget": polar_widget,
                "phase_min_spin": phase_min_spin,
                "phase_max_spin": phase_max_spin,
                "mod_min_spin": mod_min_spin,
                "mod_max_spin": mod_max_spin,
                "count_label": count_label,
                "percentage_label": percentage_label,
                "visibility_button": visibility_button,
                "remove_button": remove_button,
            }
        )

        self._rows_layout.addWidget(frame)
        self._details_stack.addWidget(detail)
        self._apply_type_visibility(cursor)
        self._update_visibility_button(cursor)

        for lbl in (
            number_label,
            n_label,
            count_label,
            pct_label,
            percentage_label,
        ):
            lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        frame.clicked.connect(
            lambda c=cursor, f=frame: self._on_row_clicked(c, f)
        )
        type_combo.activated.connect(
            lambda _=0, c=cursor: self._select_cursor(c)
        )
        type_combo.currentIndexChanged.connect(
            lambda _=0, c=cursor: self._on_cursor_type_changed(c)
        )
        for param, spin_key in self.PARAM_SPINS.items():
            spin = cursor[spin_key]
            spin.valueChanged.connect(
                lambda val, c=cursor, p=param: self._on_param_changed(
                    c, p, val
                )
            )

            spin.valueCommitted.connect(
                lambda val, c=cursor, p=param: self._on_param_changed(
                    c, p, val
                )
            )
        color_button.color_changed.connect(
            lambda _c, c=cursor: self._on_cursor_color_changed(c)
        )
        visibility_button.clicked.connect(
            lambda _=False, c=cursor: self._on_cursor_visibility_toggled(c)
        )
        remove_button.clicked.connect(
            lambda _=False, c=cursor: self._remove_cursor(c)
        )

    # The eye outline and slash are always drawn white; visibility is
    # conveyed by the slash, not by colour.
    EYE_COLOR = "white"

    def _update_visibility_button(self, cursor):
        """Update the eye icon and tooltip from the ``visible`` state."""
        button = cursor["visibility_button"]
        if cursor["visible"]:
            button.setToolTip(
                "Cursor is shown and included in the selection. "
                "Click to hide it."
            )
        else:
            button.setToolTip(
                "Cursor is hidden and excluded from the selection. "
                "Click to show it."
            )
        crossed = not cursor["visible"]
        button.setIcon(_make_eye_icon(self.EYE_COLOR, crossed=crossed))
        button.setProperty("eyeCrossed", crossed)

    def _on_cursor_visibility_toggled(self, cursor):
        """Toggle a cursor's visibility, recomputing the selection."""
        if cursor not in self._cursors:
            return
        cursor["visible"] = not cursor["visible"]
        self._update_visibility_button(cursor)
        self._update_cursor_patch(cursor)

        if self._autoupdate_enabled or self._selection_active:
            self._apply_selection()
        else:
            self._update_cursor_statistics()

    def _apply_type_visibility(self, cursor):
        """Show/hide (and re-place) the shape-specific fields for a cursor."""
        cursor_type = cursor["type"]
        grid = cursor["ce_grid"]
        radius_label = cursor["radius_label"]
        radius = cursor["radius_spin"]

        grid.removeWidget(radius_label)
        grid.removeWidget(radius)
        if cursor_type == "elliptic":
            grid.addWidget(radius_label, 1, 0)
            grid.addWidget(radius, 1, 1)
        else:  # circular (shown on row 0) or polar (added then hidden)
            grid.addWidget(radius_label, 0, 4)
            grid.addWidget(radius, 0, 5)

        show_center = cursor_type != "polar"
        show_elliptic = cursor_type == "elliptic"
        cursor["center_widget"].setVisible(show_center)
        radius_label.setVisible(show_center)
        radius.setVisible(show_center)
        cursor["radius_minor_label"].setVisible(show_elliptic)
        cursor["radius_minor_spin"].setVisible(show_elliptic)
        cursor["elliptic_widget"].setVisible(show_elliptic)
        cursor["polar_widget"].setVisible(cursor_type == "polar")

    def _on_row_clicked(self, cursor, frame=None):
        """Handle clicking a cursor row with potential modifier keys."""
        modifiers = QApplication.keyboardModifiers()
        if (
            frame is not None
            and getattr(frame, '_last_modifiers', Qt.NoModifier)
            != Qt.NoModifier
        ):
            modifiers = modifiers | frame._last_modifiers
        self._select_cursor(cursor, modifiers=modifiers)

    def _select_cursor(self, cursor, modifiers=None):
        """Show editor and highlight row(s) for ``cursor`` (or multi-selection).

        If ``modifiers`` contains ``Qt.ShiftModifier``, a range of cursors is selected.
        If ``modifiers`` contains ``Qt.ControlModifier`` or ``Qt.MetaModifier``,
        the cursor's selection state is toggled.
        Passing ``None`` hides the editor (no cursors on this harmonic).
        """
        if cursor is not None and cursor not in self._cursors:
            return

        if cursor is None:
            self._selected_cursors = []
            self._last_clicked_cursor = None
            self._update_row_selection_highlights()
            self._editor_box.setVisible(False)
            return

        current_visible = self._current_harmonic_cursors()

        if (
            modifiers
            and bool(modifiers & Qt.ShiftModifier)
            and self._last_clicked_cursor in current_visible
            and cursor in current_visible
        ):
            idx_start = current_visible.index(self._last_clicked_cursor)
            idx_end = current_visible.index(cursor)
            step = 1 if idx_start <= idx_end else -1
            self._selected_cursors = current_visible[
                idx_start : idx_end + step : step
            ]
        elif modifiers and bool(
            modifiers & (Qt.ControlModifier | Qt.MetaModifier)
        ):
            if cursor in self._selected_cursors:
                self._selected_cursors.remove(cursor)

                if self._last_clicked_cursor is cursor:
                    self._last_clicked_cursor = (
                        self._selected_cursors[-1]
                        if self._selected_cursors
                        else None
                    )
            else:
                self._selected_cursors.append(cursor)
                self._last_clicked_cursor = cursor
        else:
            self._selected_cursors = [cursor]
            self._last_clicked_cursor = cursor

        self._update_row_selection_highlights()
        self._update_editor_for_selection()

    def _update_row_selection_highlights(self):
        """Update the visual selected state on each cursor's row frame."""
        for c in self._cursors:
            selected = c in self._selected_cursors
            row = c["row"]
            if row.property("selected") != selected:
                row.setProperty("selected", selected)
                row.style().unpolish(row)
                row.style().polish(row)

    def _update_editor_for_selection(self):
        """Configure the details editor based on currently selected cursors."""
        if not self._selected_cursors:
            self._editor_box.setVisible(False)
            return

        self._editor_box.setVisible(True)

        if len(self._selected_cursors) == 1:
            cursor = self._selected_cursors[0]
            self._details_stack.setCurrentWidget(cursor['detail'])
            self._enable_cursor_controls(cursor, enable_all=True)
            self._update_mixed_indicators(cursor)
            self._refresh_editor_title()
            return

        active = None
        for c in reversed(self._selected_cursors):
            if c['type'] == 'elliptic':
                active = c
                break
        if active is None:
            active = self._selected_cursors[-1]

        self._details_stack.setCurrentWidget(active['detail'])
        shared = self._shared_params(self._selected_cursors)
        self._enable_cursor_controls(active, shared_params=shared)
        self._update_mixed_indicators(active, shared)
        self._refresh_editor_title()

    def _update_mixed_indicators(self, cursor, shared_params=()):
        """Dash out shared parameters the selected cursors disagree on.

        The editor shows one cursor's fields, so without this a parameter
        that differs across the selection would display a single cursor's
        value as if it spoke for all of them.
        """
        for param, spin_key in self.PARAM_SPINS.items():
            spin = cursor[spin_key]
            if param not in shared_params or len(self._selected_cursors) < 2:
                spin.setMixed(False)
                continue

            decimals = spin.decimals()
            values = {
                round(other[param], decimals)
                for other in self._selected_cursors
            }
            spin.setMixed(len(values) > 1)

    def _enable_cursor_controls(
        self, cursor, enable_all=False, shared_params=None
    ):
        """Enable or disable editor parameter inputs based on shared parameters."""
        if shared_params is None:
            shared_params = set()

        param_widgets = {
            'g': [cursor['g_spin']],
            's': [cursor['s_spin']],
            'radius': [cursor['radius_label'], cursor['radius_spin']],
            'radius_minor': [
                cursor['radius_minor_label'],
                cursor['radius_minor_spin'],
            ],
            'angle': [cursor['elliptic_widget'], cursor['angle_spin']],
            'phase_min': [cursor['phase_min_spin']],
            'phase_max': [cursor['phase_max_spin']],
            'modulation_min': [cursor['mod_min_spin']],
            'modulation_max': [cursor['mod_max_spin']],
        }

        for param, widgets in param_widgets.items():
            is_enabled = enable_all or (param in shared_params)
            for w in widgets:
                w.setEnabled(is_enabled)

                base_tip = w.property("base_tooltip")
                if base_tip is None:
                    base_tip = w.toolTip()
                    w.setProperty("base_tooltip", base_tip)
                if enable_all:
                    w.setToolTip(base_tip)
                elif is_enabled:
                    w.setToolTip(self.BATCH_TOOLTIP)
                else:
                    w.setToolTip(self.UNSHARED_TOOLTIP)

    def _refresh_editor_title(self):
        """Sync the editor box title with the selected cursor(s)."""
        if len(self._selected_cursors) == 1:
            cursor = self._selected_cursors[0]
            number = cursor["number_label"].text().rstrip(".")
            shape = cursor["type_combo"].currentText()
            self._editor_box.setTitle(f"Cursor {number} — {shape}")
        else:
            numbers = ", ".join(
                c["number_label"].text().rstrip(".")
                for c in self._selected_cursors
            )
            types = {c["type"] for c in self._selected_cursors}
            shared = self._shared_params(self._selected_cursors)
            if not shared:
                self._editor_box.setTitle(
                    f"Cursors {numbers} — No shared parameters"
                )
            elif len(types) == 1:
                shape = self._selected_cursors[0]["type_combo"].currentText()
                self._editor_box.setTitle(
                    f"Cursors {numbers} — {shape} (Batch)"
                )
            else:
                self._editor_box.setTitle(
                    f"Cursors {numbers} — Shared Parameters (Batch)"
                )

    def _resolve_cursor(self, cursor_or_idx):
        """Accept either a cursor dict or its index in ``self._cursors``."""
        if isinstance(cursor_or_idx, dict):
            return cursor_or_idx
        if 0 <= cursor_or_idx < len(self._cursors):
            return self._cursors[cursor_or_idx]
        return None

    def _update_row_visibility(self):
        """Show only rows belonging to the current harmonic and renumber."""
        current_harmonic = (
            self.parent_widget.harmonic if self.parent_widget else 1
        )
        number = 1
        for cursor in self._cursors:
            visible = cursor.get("harmonic", 1) == current_harmonic
            cursor["row"].setVisible(visible)
            if visible:
                cursor["number_label"].setText(f"{number}.")
                number += 1

        harmonic_cursors = self._current_harmonic_cursors()
        self._selected_cursors = [
            c for c in self._selected_cursors if c in harmonic_cursors
        ]
        if not self._selected_cursors:
            self._select_cursor(
                harmonic_cursors[0] if harmonic_cursors else None
            )
        else:
            self._update_row_selection_highlights()
            self._update_editor_for_selection()

    def _current_harmonic_cursors(self):
        """Return the cursors belonging to the harmonic on display."""
        current_harmonic = (
            self.parent_widget.harmonic if self.parent_widget else 1
        )
        return [
            c
            for c in self._cursors
            if c.get("harmonic", 1) == current_harmonic
        ]

    def _on_cursor_type_changed(self, cursor):
        """Handle the shape combobox changing for a cursor."""
        cursor["type"] = cursor["type_combo"].currentData()
        self._apply_type_visibility(cursor)
        if cursor in self._selected_cursors:
            self._update_editor_for_selection()
        self._update_cursor_patch(cursor)
        if self._dragging_cursor is None:
            if self._autoupdate_enabled:
                self._apply_selection()
            else:
                self._update_cursor_statistics()

    def _sync_cursor_from_widgets(self, cursor):
        """Read all field values from the row widgets into the cursor data."""
        cursor["g"] = cursor["g_spin"].value()
        cursor["s"] = cursor["s_spin"].value()
        cursor["radius"] = cursor["radius_spin"].value()
        cursor["radius_minor"] = cursor["radius_minor_spin"].value()
        cursor["angle"] = cursor["angle_spin"].value()
        cursor["phase_min"] = cursor["phase_min_spin"].value()
        cursor["phase_max"] = cursor["phase_max_spin"].value()
        cursor["modulation_min"] = cursor["mod_min_spin"].value()
        cursor["modulation_max"] = cursor["mod_max_spin"].value()
        cursor["color"] = cursor["color_button"].color()

    def _on_param_changed(self, cursor, param, value):
        """Handle any parameter field change for a cursor."""
        if cursor not in self._cursors:
            return
        if cursor[self.PARAM_SPINS[param]].isMixed():

            return
        cursor[param] = value
        self._update_cursor_patch(cursor)

        if (
            len(self._selected_cursors) > 1
            and cursor in self._selected_cursors
            and param in self._shared_params(self._selected_cursors)
        ):
            spin_key = self.PARAM_SPINS[param]
            for other in self._selected_cursors:
                if other is cursor:
                    continue
                spin = other[spin_key]
                spin.blockSignals(True)
                spin.setValue(value)

                other[param] = spin.value()
                spin.blockSignals(False)
                self._update_cursor_patch(other)

        if self._dragging_cursor is None:
            if self._autoupdate_enabled:
                self._apply_selection()
            else:
                self._update_cursor_statistics()

    def _on_cursor_changed(self, cursor):
        """Handle any field change for a cursor row."""
        if cursor not in self._cursors:
            return
        self._sync_cursor_from_widgets(cursor)
        self._update_cursor_patch(cursor)
        if self._dragging_cursor is None:
            if self._autoupdate_enabled:
                self._apply_selection()
            else:
                self._update_cursor_statistics()

    def _on_cursor_color_changed(self, cursor):
        """Recolor a cursor's patch and its region in the labels layer."""
        if cursor not in self._cursors:
            return
        self._sync_cursor_from_widgets(cursor)
        self._update_cursor_patch(cursor)

        if self._autoupdate_enabled or self._selection_active:
            self._apply_selection()

    def _remove_cursor(self, cursor_or_idx):
        """Remove a cursor row."""
        cursor = self._resolve_cursor(cursor_or_idx)
        if cursor is None or cursor not in self._cursors:
            return

        if cursor.get("patch") is not None:
            with contextlib.suppress(ValueError):
                cursor["patch"].remove()
            cursor["patch"] = None

        cursor["row"].setParent(None)
        cursor["row"].deleteLater()
        self._details_stack.removeWidget(cursor["detail"])
        cursor["detail"].deleteLater()
        was_selected = cursor in self._selected_cursors
        self._cursors.remove(cursor)
        if was_selected:
            self._selected_cursors.remove(cursor)
            if self._last_clicked_cursor is cursor:
                self._last_clicked_cursor = (
                    self._selected_cursors[-1]
                    if self._selected_cursors
                    else None
                )

        self._update_row_visibility()
        if was_selected:
            if not self._selected_cursors:
                harmonic_cursors = self._current_harmonic_cursors()
                self._select_cursor(
                    harmonic_cursors[-1] if harmonic_cursors else None
                )
            else:
                self._update_row_selection_highlights()
                self._update_editor_for_selection()
        self._refresh_calculate_button_if_ready()

        if not self._cursors:
            self._remove_selection_layer()
            self._selection_active = False
            self._update_cursor_statistics()
        elif self._autoupdate_enabled:
            self._apply_selection()
        else:
            self._update_cursor_statistics()

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _clear_all_cursors(self):
        """Clear all cursors."""
        for cursor in self._cursors:
            if cursor.get("patch") is not None:
                with contextlib.suppress(ValueError):
                    cursor["patch"].remove()
            cursor["row"].setParent(None)
            cursor["row"].deleteLater()
            self._details_stack.removeWidget(cursor["detail"])
            cursor["detail"].deleteLater()
        self._cursors.clear()
        self._select_cursor(None)
        self._remove_selection_layer()
        self._selection_active = False
        self._update_cursor_statistics()
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _update_cursor_patch(self, cursor_or_idx):
        """Update or create the matplotlib patch for a cursor."""
        cursor = self._resolve_cursor(cursor_or_idx)
        if cursor is None or self.parent_widget is None:
            return

        current_harmonic = self.parent_widget.harmonic
        cursor_harmonic = cursor.get("harmonic", 1)

        if cursor.get("patch") is not None:
            with contextlib.suppress(ValueError):
                cursor["patch"].remove()
            cursor["patch"] = None

        # Hidden cursors and cursors of a different harmonic draw no patch.
        if cursor_harmonic != current_harmonic or not cursor.get(
            "visible", True
        ):
            self.parent_widget.canvas_widget.canvas.draw_idle()
            return

        ax = self.parent_widget.canvas_widget.axes
        color = cursor["color"]
        edge_rgba = self._cursor_edge_rgba(color)

        if cursor["type"] == "circular":
            patch = Circle(
                (cursor["g"], cursor["s"]),
                cursor["radius"],
                fill=False,
                edgecolor=edge_rgba,
                linewidth=self.cursor_outline_width,
                zorder=10,
                picker=True,
            )
        elif cursor["type"] == "elliptic":
            patch = Ellipse(
                xy=(cursor["g"], cursor["s"]),
                width=2 * cursor["radius"],
                height=2 * cursor["radius_minor"],
                angle=cursor["angle"],
                facecolor="none",
                edgecolor=edge_rgba,
                linewidth=self.cursor_outline_width,
                zorder=10,
                picker=True,
            )
        else:  # polar
            r = cursor["modulation_max"]
            width = cursor["modulation_max"] - cursor["modulation_min"]
            if width <= 0:
                width = 0.001
            patch = Wedge(
                (0, 0),
                r,
                cursor["phase_min"],
                cursor["phase_max"],
                width=width,
                fill=False,
                edgecolor=edge_rgba,
                linewidth=self.cursor_outline_width,
                zorder=10,
                picker=True,
            )

        cursor["patch"] = ax.add_patch(patch)
        self.parent_widget.canvas_widget.canvas.draw_idle()

    def clear_all_patches(self):
        """Clear all patches from the canvas (called when switching modes)."""
        for cursor in self._cursors:
            if cursor.get("patch") is not None:
                with contextlib.suppress(ValueError):
                    cursor["patch"].remove()
                cursor["patch"] = None
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def redraw_all_patches(self):
        """Redraw all patches on the canvas (called when re-entering mode)."""
        for cursor in self._cursors:
            self._update_cursor_patch(cursor)

    def on_harmonic_changed(self):
        """Handle harmonic change - show rows/patches for current harmonic."""
        if self.parent_widget is None:
            return
        self._update_row_visibility()
        for cursor in self._cursors:
            self._update_cursor_patch(cursor)
        if self._autoupdate_enabled:
            self._apply_selection()
        else:
            self._update_cursor_statistics()

    def _get_current_layer(self):
        """Helper to get the currently selected image layer."""
        if self.parent_widget is None:
            return None
        layer_name = (
            self.parent_widget.image_layer_with_phasor_features_combobox.currentText()
        )
        if not layer_name or layer_name not in self.viewer.layers:
            return None
        return self.viewer.layers[layer_name]

    def _get_selected_layers(self):
        """Get all currently selected layers."""
        if self.parent_widget is None:
            return []
        return self.parent_widget.get_selected_layers()

    def _cursor_validation(self):
        """Return ``None`` if a selection can be computed, else the missing msg."""
        if self.parent_widget is None or not self._get_selected_layers():
            return "Select at least one image layer with phasor features."
        if not self._cursors:
            return "Add at least one cursor."
        return None

    def _refresh_calculate_button_if_ready(self):
        """Re-evaluate the Calculate button state if it has been wired up."""
        refresh = getattr(self, "_refresh_calculate_button", None)
        if refresh is not None:
            refresh()

    def _on_calculate_clicked(self):
        """Handle Calculate button click."""
        if self._cursors:
            self._apply_selection()

    def _on_autoupdate_changed(self, checked):
        """Handle Autoupdate toggle state change."""
        self._autoupdate_enabled = self.autoupdate_check.isChecked()
        self.calculate_button.setEnabled(not self._autoupdate_enabled)
        if self._autoupdate_enabled and self._cursors:
            self._apply_selection()

    def _remove_selection_layer(self):
        """Remove the combined cursor selection layer if it exists."""
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return
        with batched_layer_updates(self.viewer):
            for layer in selected_layers:
                layer_name = analysis_layer_name(
                    "Cursor Selection", layer.name
                )
                for viewer_layer in list(self.viewer.layers):
                    if viewer_layer.name == layer_name:
                        self.viewer.layers.remove(viewer_layer)
                        break
        self._phasors_selected_layer = None

    @staticmethod
    def _layer_harmonic_arrays(layer, target_harmonic):
        """Return (g, s) arrays for ``target_harmonic`` or (None, None)."""
        g_array = layer.metadata.get("G")
        s_array = layer.metadata.get("S")
        if g_array is None or s_array is None:
            return None, None
        harmonics_array = layer.metadata.get("harmonics")
        if harmonics_array is not None:
            harmonics_array = np.atleast_1d(harmonics_array)
            try:
                harmonic_idx = int(
                    np.where(harmonics_array == target_harmonic)[0][0]
                )
            except (IndexError, ValueError):
                return None, None
        else:
            harmonic_idx = 0
        if g_array.ndim > layer.data.ndim:
            return g_array[harmonic_idx], s_array[harmonic_idx]
        return g_array, s_array

    @staticmethod
    def _cursor_mask(cursor, g, s):
        """Return the boolean mask of pixels inside a single cursor."""
        if cursor["type"] == "circular":
            return mask_from_circular_cursor(
                g, s, [cursor["g"]], [cursor["s"]], radius=[cursor["radius"]]
            )[0]
        if cursor["type"] == "elliptic":
            return mask_from_elliptic_cursor(
                g,
                s,
                cursor["g"],
                cursor["s"],
                radius=cursor["radius"],
                radius_minor=cursor["radius_minor"],
                angle=np.deg2rad(cursor["angle"]),
            )
        return mask_from_polar_cursor(
            g,
            s,
            np.deg2rad(cursor["phase_min"]),
            np.deg2rad(cursor["phase_max"]),
            cursor["modulation_min"],
            cursor["modulation_max"],
        )

    def _cursor_metadata_params(self, cursor):
        """Return the metadata dict (per-shape) for a cursor."""
        color = cursor["color"]
        color_tuple = (
            color.red(),
            color.green(),
            color.blue(),
            color.alpha(),
        )
        visible = bool(cursor.get("visible", True))
        if cursor["type"] == "circular":
            return {
                "g": cursor["g"],
                "s": cursor["s"],
                "radius": cursor["radius"],
                "color": color_tuple,
                "visible": visible,
            }
        if cursor["type"] == "elliptic":
            return {
                "g": cursor["g"],
                "s": cursor["s"],
                "radius": cursor["radius"],
                "radius_minor": cursor["radius_minor"],
                "angle": cursor["angle"],
                "color": color_tuple,
                "visible": visible,
            }
        return {
            "phase_min": cursor["phase_min"],
            "phase_max": cursor["phase_max"],
            "modulation_min": cursor["modulation_min"],
            "modulation_max": cursor["modulation_max"],
            "color": color_tuple,
            "visible": visible,
        }

    def _apply_selection(self):
        """Apply all current-harmonic cursors to a single labels layer."""
        if not self._cursors or self.parent_widget is None:
            return

        selected_layers = self._get_selected_layers()
        if not selected_layers:
            return

        # A selection has now been computed; visibility toggles will keep it
        # in sync from here on.
        self._selection_active = True

        current_harmonic = self.parent_widget.harmonic
        current_harmonic_cursors = self._current_harmonic_cursors()

        # Partition cursors by shape for backward-compatible metadata.
        circular_params, elliptical_params, polar_params = [], [], []
        for cursor in current_harmonic_cursors:
            params = self._cursor_metadata_params(cursor)
            if cursor["type"] == "circular":
                circular_params.append(params)
            elif cursor["type"] == "elliptic":
                elliptical_params.append(params)
            else:
                polar_params.append(params)

        for layer in selected_layers:
            if "settings" not in layer.metadata:
                layer.metadata["settings"] = {}
            if "selections" not in layer.metadata["settings"]:
                layer.metadata["settings"]["selections"] = {}
            selections = layer.metadata["settings"]["selections"]
            selections["circular_cursors"] = circular_params
            selections["elliptical_cursors"] = elliptical_params
            selections["polar_cursors"] = polar_params

        # Only visible cursors contribute to the selection (and to the
        # label-id / color mapping); hidden cursors behave as if absent.
        visible_cursors = [
            c for c in current_harmonic_cursors if c.get("visible", True)
        ]

        if not visible_cursors:
            self._remove_selection_layer()
            self._update_cursor_statistics()
            return

        # One scene-graph rebuild for the labels of every layer.
        with batched_layer_updates(self.viewer):
            for layer in selected_layers:
                g, s = self._layer_harmonic_arrays(layer, current_harmonic)
                if g is None:
                    continue
                selection_map = np.zeros(layer.data.shape, dtype=np.uint32)
                for idx, cursor in enumerate(visible_cursors):
                    mask = self._cursor_mask(cursor, g, s)
                    selection_map[mask] = idx + 1
                self._create_or_update_labels_layer(
                    layer, selection_map, visible_cursors
                )

        self._update_cursor_statistics()

    def _update_cursor_statistics(self):
        """Update each row's pooled counts and the per-layer table rows."""
        if self.parent_widget is None:
            return
        self.statistics_rows = []
        selected_layers = self._get_selected_layers()
        if not selected_layers:
            _publish_selection_statistics(self.parent_widget)
            return

        current_harmonic = self.parent_widget.harmonic
        current_harmonic_cursors = self._current_harmonic_cursors()

        # (name, g, s, valid pixels) of each layer with this harmonic.
        layers = []
        for layer in selected_layers:
            g, s = self._layer_harmonic_arrays(layer, current_harmonic)
            if g is None:
                continue
            valid = int(np.sum(np.isfinite(g) & np.isfinite(s)))
            layers.append((layer.name, g, s, valid))
        total_valid_pixels = sum(layer[3] for layer in layers)

        for number, cursor in enumerate(current_harmonic_cursors, start=1):
            # Hidden cursors are excluded from the selection, so report no
            # statistics for them.
            if total_valid_pixels == 0 or not cursor.get("visible", True):
                cursor["count_label"].setText("-")
                cursor["percentage_label"].setText("-")
                continue
            description = self._cursor_description(cursor)
            count = 0
            for name, g, s, valid in layers:
                layer_count = int(np.sum(self._cursor_mask(cursor, g, s)))
                count += layer_count
                self.statistics_rows.append(
                    selection_statistics_row(
                        f"Cursor {number}",
                        description,
                        cursor["color"],
                        name,
                        layer_count,
                        valid,
                    )
                )
            percentage = count / total_valid_pixels * 100
            cursor["count_label"].setText(str(count))
            cursor["percentage_label"].setText(f"{percentage:.1f}")
        _publish_selection_statistics(self.parent_widget)

    @staticmethod
    def _cursor_description(cursor):
        """Return the cursor's shape and parameters as one line of text."""
        if cursor["type"] == "circular":
            return (
                f"Circular: G={cursor['g']:.3f}, S={cursor['s']:.3f}, "
                f"radius={cursor['radius']:.3f}"
            )
        if cursor["type"] == "elliptic":
            return (
                f"Elliptical: G={cursor['g']:.3f}, S={cursor['s']:.3f}, "
                f"radii={cursor['radius']:.3f}/{cursor['radius_minor']:.3f}, "
                f"angle={cursor['angle']:.1f}°"
            )
        return (
            f"Polar: phase {cursor['phase_min']:.1f}° to "
            f"{cursor['phase_max']:.1f}°, modulation "
            f"{cursor['modulation_min']:.3f} to {cursor['modulation_max']:.3f}"
        )

    def _create_or_update_labels_layer(
        self, image_layer, selection_map, cursors_list
    ):
        """Create or update the combined cursor selection labels layer."""
        layer_name = analysis_layer_name("Cursor Selection", image_layer.name)

        color_dict = {None: (0, 0, 0, 0)}
        for idx, cursor in enumerate(cursors_list):
            color = cursor["color"]
            color_dict[idx + 1] = (
                color.redF(),
                color.greenF(),
                color.blueF(),
                1.0,
            )

        existing_layer = None
        for viewer_layer in self.viewer.layers:
            if viewer_layer.name == layer_name:
                existing_layer = viewer_layer
                break

        if existing_layer is not None:
            existing_layer.data = selection_map
            existing_layer.colormap = DirectLabelColormap(
                color_dict=color_dict, name="cursor_selection_colors"
            )
            set_layer_visible(existing_layer, True)
            self._phasors_selected_layer = existing_layer
        else:
            labels_layer = Labels(
                selection_map,
                name=layer_name,
                scale=image_layer.scale,
                units=image_layer.units,
                colormap=DirectLabelColormap(
                    color_dict=color_dict, name="cursor_selection_colors"
                ),
                metadata={
                    "napari_phasors_selection_type": "cursor_selection",
                    "napari_phasors_source_layer": image_layer.name,
                },
            )
            self._phasors_selected_layer = self.viewer.add_layer(labels_layer)

    def _on_image_layer_changed(self):
        """Restore cursors from the new image layer's metadata."""
        for cursor in self._cursors:
            if cursor.get("patch") is not None:
                with contextlib.suppress(ValueError):
                    cursor["patch"].remove()
                cursor["patch"] = None
            cursor["row"].setParent(None)
            cursor["row"].deleteLater()
        self._cursors.clear()
        self._selection_active = False
        self._refresh_calculate_button_if_ready()

        selected_layers = self._get_selected_layers()
        if not selected_layers:
            self._update_cursor_statistics()
            return
        primary_layer = selected_layers[0]
        selections = primary_layer.metadata.get("settings", {}).get(
            "selections", {}
        )

        # Suppress selection application while restoring rows.
        original_apply = self._apply_selection
        self._apply_selection = lambda *a, **k: None
        try:
            for params in selections.get("circular_cursors", []) or []:
                self._add_cursor(
                    cursor_type="circular",
                    g=params["g"],
                    s=params["s"],
                    radius=params["radius"],
                    color=QColor(*params["color"]),
                    visible=params.get("visible", True),
                )
            for params in selections.get("elliptical_cursors", []) or []:
                self._add_cursor(
                    cursor_type="elliptic",
                    g=params["g"],
                    s=params["s"],
                    radius=params["radius"],
                    radius_minor=params["radius_minor"],
                    angle=params["angle"],
                    color=QColor(*params["color"]),
                    visible=params.get("visible", True),
                )
            for params in selections.get("polar_cursors", []) or []:
                self._add_cursor(
                    cursor_type="polar",
                    phase_min=params["phase_min"],
                    phase_max=params["phase_max"],
                    modulation_min=params["modulation_min"],
                    modulation_max=params["modulation_max"],
                    color=QColor(*params["color"]),
                    visible=params.get("visible", True),
                )
        finally:
            self._apply_selection = original_apply
        self._update_cursor_statistics()

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _connect_drag_events(self):
        """Connect matplotlib events for dragging cursors."""
        if self.parent_widget is None:
            return
        canvas = self.parent_widget.canvas_widget.canvas
        canvas.mpl_connect("pick_event", self._on_pick)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("button_release_event", self._on_release)
        canvas.mpl_connect("key_press_event", self._update_hover_cursor)
        canvas.mpl_connect("key_release_event", self._update_hover_cursor)

    def _on_pick(self, event):
        """Handle pick event when clicking on a cursor patch."""
        if event.artist is None:
            return
        for cursor in self._cursors:
            if cursor.get("patch") == event.artist:
                self._dragging_cursor = cursor
                # Editing on the plot selects the cursor, so its parameters
                # are shown in the editor while dragging.
                self._select_cursor(cursor)
                click_pos = (event.mouseevent.xdata, event.mouseevent.ydata)
                modifiers = QApplication.keyboardModifiers()
                is_shift = bool(modifiers & Qt.ShiftModifier)
                if cursor["type"] == "polar":
                    # Polar cursors are not translated; instead the nearest
                    # edge (a phase or modulation bound) is dragged.
                    self._drag_mode = "polar_edge"
                    self._polar_edge = self._closest_polar_edge(
                        cursor, click_pos
                    )
                elif cursor["type"] == "elliptic" and is_shift:
                    self._drag_mode = "rotate"
                    if click_pos[0] is not None and click_pos[1] is not None:
                        dy = click_pos[1] - cursor["s"]
                        dx = click_pos[0] - cursor["g"]
                        self._drag_start_angle = np.degrees(np.arctan2(dy, dx))
                        self._drag_start_cursor_angle = cursor["angle"]
                else:
                    self._drag_mode = "translate"
                    if click_pos[0] is not None and click_pos[1] is not None:
                        self._drag_offset = (
                            cursor["g"] - click_pos[0],
                            cursor["s"] - click_pos[1],
                        )
                break

    @staticmethod
    def _closest_polar_edge(cursor, click_pos):
        """Return which polar boundary is nearest to ``click_pos``.

        One of ``'phase_min'``, ``'phase_max'``, ``'modulation_min'`` or
        ``'modulation_max'``. Returns ``None`` if the click is invalid.
        """
        g, s = click_pos
        if g is None or s is None:
            return None
        r = float(np.hypot(g, s))
        theta = float(np.degrees(np.arctan2(s, g)))

        def angle_diff(a, b):
            return abs(((a - b + 180.0) % 360.0) - 180.0)

        # Distances (in data units) to each of the four boundaries.
        d_inner = abs(r - cursor["modulation_min"])
        d_outer = abs(r - cursor["modulation_max"])
        radial = max(r, 1e-6)
        d_pmin = np.radians(angle_diff(theta, cursor["phase_min"])) * radial
        d_pmax = np.radians(angle_diff(theta, cursor["phase_max"])) * radial

        edges = {
            "modulation_min": d_inner,
            "modulation_max": d_outer,
            "phase_min": d_pmin,
            "phase_max": d_pmax,
        }
        return min(edges, key=edges.get)

    def _update_hover_cursor(self, event):
        """Change the mouse cursor based on hover/interaction."""
        if self._dragging_cursor is not None:
            return
        tab = getattr(self.parent_widget, "selection_tab", None)
        if (
            tab is not None
            and hasattr(tab, "selection_mode_combobox")
            and tab.selection_mode_combobox.currentIndex() != 0
        ):
            return
        cw = getattr(self.parent_widget, "canvas_widget", None)
        if cw is not None and getattr(cw, "active_selector", None) is not None:
            return
        if hasattr(self, "isVisible") and not self.isVisible():
            return
        canvas = self.parent_widget.canvas_widget.canvas
        is_hovering = False
        hovered = None
        if (
            getattr(event, "inaxes", None) is not None
            and getattr(event, "xdata", None) is not None
        ):
            for cursor in self._cursors:
                patch = cursor.get("patch")
                if patch is not None and patch.axes == event.inaxes:
                    contains, _ = patch.contains(event)
                    if contains:
                        is_hovering = True
                        hovered = cursor
                        break
        if is_hovering:
            modifiers = QApplication.keyboardModifiers()
            is_shift = bool(modifiers & Qt.ShiftModifier)
            if hovered["type"] == "elliptic" and is_shift:
                canvas.setCursor(Qt.CrossCursor)
            else:
                canvas.setCursor(Qt.SizeAllCursor)
        else:
            canvas.setCursor(Qt.ArrowCursor)

    def _on_motion(self, event):
        """Handle mouse motion to drag a cursor."""
        self._update_hover_cursor(event)

        cursor = self._dragging_cursor
        if cursor is None or cursor not in self._cursors:
            return
        if event.xdata is None or event.ydata is None:
            return

        if self._drag_mode == "polar_edge" and cursor["type"] == "polar":
            self._drag_polar_edge(cursor, event.xdata, event.ydata)
        elif self._drag_mode == "rotate" and cursor["type"] == "elliptic":
            dy = event.ydata - cursor["s"]
            dx = event.xdata - cursor["g"]
            current_angle = np.degrees(np.arctan2(dy, dx))
            angle_diff = current_angle - self._drag_start_angle
            new_angle = (self._drag_start_cursor_angle + angle_diff) % 360.0
            cursor["angle"] = new_angle
            if cursor.get("patch") is not None:
                cursor["patch"].set_angle(new_angle)
            cursor["angle_spin"].blockSignals(True)
            cursor["angle_spin"].setValue(new_angle)
            cursor["angle_spin"].blockSignals(False)
        else:  # translate
            new_g = event.xdata + self._drag_offset[0]
            new_s = event.ydata + self._drag_offset[1]
            cursor["g"] = new_g
            cursor["s"] = new_s
            patch = cursor.get("patch")
            if patch is not None:
                if cursor["type"] == "circular":
                    patch.center = (new_g, new_s)
                else:
                    patch.set_center((new_g, new_s))
            for key, val in (("g_spin", new_g), ("s_spin", new_s)):
                cursor[key].blockSignals(True)
                cursor[key].setValue(val)
                cursor[key].blockSignals(False)

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _drag_polar_edge(self, cursor, x, y):
        """Move the picked polar boundary to the pointer position."""
        edge = getattr(self, "_polar_edge", None)
        if edge is None:
            return
        r = float(np.hypot(x, y))
        theta = float(np.degrees(np.arctan2(y, x)))

        if edge == "phase_min":
            cursor["phase_min"] = theta
            spin, value = cursor["phase_min_spin"], theta
        elif edge == "phase_max":
            cursor["phase_max"] = theta
            spin, value = cursor["phase_max_spin"], theta
        elif edge == "modulation_min":
            value = min(max(0.0, min(1.0, r)), cursor["modulation_max"])
            cursor["modulation_min"] = value
            spin = cursor["mod_min_spin"]
        else:  # modulation_max
            value = max(max(0.0, min(1.0, r)), cursor["modulation_min"])
            cursor["modulation_max"] = value
            spin = cursor["mod_max_spin"]

        spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(False)
        self._update_cursor_patch(cursor)

    def _on_release(self, event):
        """Handle mouse release to finish dragging and update selection."""
        if self._dragging_cursor is not None:
            if self._autoupdate_enabled:
                self._apply_selection()
            else:
                self._update_cursor_statistics()
            self._dragging_cursor = None
            self._drag_mode = None
            self._drag_offset = (0, 0)
            if self.parent_widget is not None:
                cw = getattr(self.parent_widget, "canvas_widget", None)
                if (
                    cw is not None
                    and getattr(cw, "active_selector", None) is not None
                ):
                    cw.canvas.setCursor(cw.active_selector.cursor())
                elif cw is not None:
                    cw.canvas.setCursor(Qt.ArrowCursor)

    def closeEvent(self, event):
        """Clean up signal connections before closing."""
        if hasattr(self, "parent_widget") and self.parent_widget:
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                self.parent_widget.canvas_widget.show_color_overlay_signal.disconnect()
        event.accept()


def draw_selection_overlay(ax, cursors, mode="cursor", settings=None):
    """Stateless function to draw selection cursors on a matplotlib axes."""
    from matplotlib.patches import CirclePolygon, Ellipse, Wedge

    if mode == "cluster":
        # Cluster regions are data-dependent, so no static cursors to overlay
        return

    for cursor in cursors:
        cursor_type = cursor.get("type", "circular")

        # Color parsing
        color_val = cursor.get("color", "#ff0000")
        if hasattr(color_val, "redF"):  # QColor
            color = (
                color_val.redF(),
                color_val.greenF(),
                color_val.blueF(),
                1.0,
            )
        elif isinstance(color_val, str) and color_val.startswith("#"):
            color = color_val
        else:
            color = color_val

        if cursor_type == "circular":
            patch = CirclePolygon(
                (cursor["g"], cursor["s"]),
                radius=cursor["radius"],
                resolution=64,
                edgecolor=color,
                facecolor="none",
                linewidth=2,
                zorder=10,
            )
            ax.add_patch(patch)
        elif cursor_type == "elliptic":
            patch = Ellipse(
                (cursor["g"], cursor["s"]),
                width=cursor["radius"] * 2,
                height=cursor["radius_minor"] * 2,
                angle=cursor.get("angle", 0),
                edgecolor=color,
                facecolor="none",
                linewidth=2,
                zorder=10,
            )
            ax.add_patch(patch)
        elif cursor_type == "polar":
            r = cursor["modulation_max"]
            width = cursor["modulation_max"] - cursor["modulation_min"]
            if width <= 0:
                width = 0.001
            patch = Wedge(
                (0, 0),
                r,
                cursor["phase_min"],
                cursor["phase_max"],
                width=width,
                fill=False,
                edgecolor=color,
                linewidth=2,
                zorder=10,
            )
            ax.add_patch(patch)
