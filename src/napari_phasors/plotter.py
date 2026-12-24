import contextlib
import copy
import math
import warnings
import weakref
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.colorbar import Colorbar
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.transforms import Bbox
from napari.layers import Image, Labels, Shapes
from napari.utils import notifications
from phasorpy.lifetime import phasor_from_lifetime
from phasorpy.phasor import phasor_center as _phasor_center
from phasorpy.phasor import phasor_to_polar
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtGui import QColor, QFontMetrics
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QStyleOptionButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from superqt import QToggleSwitch

from ._binning import histogram2d
from ._canvas import PhasorCanvasWidget as CanvasWidget
from ._mapping_filters import get_filters as get_mapping_filters
from ._mapping_filters import rebuild_layer_from_filters
from ._parallel import (
    BANDS,
    ITEMS,
    available_memory,
    default_workers,
    memory_budget_enabled,
    memory_fraction,
    parallel_bands_enabled,
    parallel_items_enabled,
    set_memory_budget_enabled,
    set_memory_fraction,
    set_parallel_bands_enabled,
    set_parallel_items_enabled,
)
from ._settings_store import (
    ANALYSIS_SETTINGS_KEYS,
    LayerSettingsStore,
    format_layer_list,
    settings_equal,
)
from ._timelapse import CURRENT as FRAME_MODE_CURRENT
from ._timelapse import POOLED as FRAME_MODE_POOLED
from ._timelapse import (
    AnimationExportDialog,
    FrameContext,
    TimelapseControlBar,
    combine_frames,
    export_animation,
    figure_to_rgb,
)
from ._update_check import maybe_check_for_update
from ._utils import (
    CheckableComboBox,
    CollapsibleSection,
    ExclusiveGroupRowsMixin,
    HistogramDockWidget,
    HistogramWidget,
    StatisticsDockWidget,
    StatisticsTableWidget,
    analysis_section_stylesheet,
    apply_filter_and_threshold,
    apply_filter_and_threshold_to_layers,
    available_colormap_names,
    batched_layer_updates,
    build_group_styles_from_layer_metadata,
    build_groups_from_layer_metadata,
    confirm_unassigned_layers,
    make_experimental_warning,
    make_section,
    make_solid_contour_cmap,
    normalize_rgb,
    parse_component_analysis_label,
    phasor_layer_base_name,
    phasor_storage_dtype,
    populate_colormap_combobox,
    rank_mask_candidates,
    read_ome_tiff_settings,
    resolve_colormap_by_name,
    save_groups_to_layer_metadata,
    set_grid_enabled,
    set_layer_visible,
    set_phasor_storage_dtype,
    split_analysis_layer_name,
    split_items_by_group,
    unassigned_layer_labels,
    update_frequency_in_metadata,
    validate_harmonics_for_wavelet,
    write_rows_to_csv,
)
from .calibration_tab import CalibrationWidget
from .components_tab import ComponentsWidget
from .filter_tab import FilterWidget
from .fret_tab import FretWidget
from .parameters_tab import PARAMETER_LAYER_TAG, ParametersWidget
from .phasor_mapping_tab import PhasorMappingWidget
from .selection_tab import SelectionStatisticsWidget, SelectionWidget


class _SameArrays:
    """Cache-key part equal only while it names the very same G/S arrays.

    A layer whose G or S array was replaced (or removed) no longer matches,
    so the phasor caches recompute without anyone invalidating them. Weak
    references keep the caches from holding replaced arrays alive, and
    from mistaking a new array that reuses a freed one's ``id`` for it.
    """

    __slots__ = ("_refs",)

    def __init__(self, layers):
        self._refs = tuple(
            None if array is None else weakref.ref(array)
            for layer in layers
            for array in (layer.metadata.get("G"), layer.metadata.get("S"))
        )

    def __eq__(self, other):
        return (
            isinstance(other, _SameArrays)
            and len(self._refs) == len(other._refs)
            and all(
                a is b or (a is not None and b is not None and a() is b())
                for a, b in zip(self._refs, other._refs, strict=True)
            )
        )

    __hash__ = None


def _apply_label_colors_to_combo(combo, labels_layer, unique_labels):
    """Set foreground color and light background on each item in *combo*.

    Colors are derived from *labels_layer* for each positive label value in
    *unique_labels*.  A semi-transparent light background is added so the
    colored text stays readable against napari's dark theme.
    """
    bg = QColor(160, 160, 160, 160)
    for i, lbl in enumerate(lbl for lbl in unique_labels if lbl > 0):
        rgba = labels_layer.get_color(lbl)
        if rgba is None:
            continue
        r, g, b = (int(c * 255) for c in rgba[:3])
        item = combo.model().item(i)
        if item is None:
            continue
        item.setForeground(QColor(r, g, b))
        item.setBackground(bg)
        font = item.font()
        font.setBold(True)
        item.setFont(font)


class MaskAssignmentDialog(QDialog):
    """Dialog to assign a mask layer to each selected image layer.

    Parameters
    ----------
    image_layer_names : list of str
        Names of the selected image layers.
    mask_layer_names : list of str
        Names of available mask layers (Labels/Shapes).
    current_assignments : dict, optional
        Current mapping of image layer name -> mask layer name.
    current_invert_assignments : dict, optional
        Current mapping of image layer name -> bool (invert).
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        image_layer_names,
        mask_layers=None,
        current_assignments=None,
        current_invert_assignments=None,
        current_label_assignments=None,
        parent=None,
        mask_layer_names=None,
    ):
        """Build a mask assignment row per image layer, pre-filled from
        the current assignments."""
        super().__init__(parent)
        self.setWindowTitle("Assign Mask Layers")
        self.setMinimumWidth(560)

        self._user_resized = False

        if current_assignments is None:
            current_assignments = {}
        if current_invert_assignments is None:
            current_invert_assignments = {}
        if current_label_assignments is None:
            current_label_assignments = {}

        self._mask_layers = {}
        if mask_layers is not None:
            self._mask_layers = {layer.name: layer for layer in mask_layers}
        elif mask_layer_names is not None:
            # Backward-compat: callers that pass only names get plain objects.
            # These won't be napari Labels instances, so label-filtering UI
            # won't appear — pass mask_layers for full functionality.
            class _NameOnlyLayer:
                def __init__(self, name):
                    self.name = name

            self._mask_layers = {
                name: _NameOnlyLayer(name) for name in mask_layer_names
            }

        layout = QVBoxLayout(self)

        top_header_layout = QHBoxLayout()
        top_header_layout.addWidget(
            QLabel("Assign a mask layer to each image layer:")
        )
        top_header_layout.addStretch()

        self.invert_all_check = QCheckBox("Invert All")
        self.invert_all_check.setToolTip("Invert all assigned masks.")
        self.invert_all_check.clicked.connect(self._on_invert_all_clicked)
        top_header_layout.addWidget(self.invert_all_check)

        layout.addLayout(top_header_layout)

        # Scrollable form for assignments
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_widget = QWidget()
        form_layout = QFormLayout(form_widget)
        form_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self._scroll = scroll
        self._form_widget = form_widget

        self._combos = {}  # image_layer_name -> QComboBox
        self._invert_checks = {}  # image_layer_name -> QCheckBox
        self._label_combos = {}  # image_layer_name -> CheckableComboBox
        mask_options = ["None"] + list(self._mask_layers.keys())

        for name in image_layer_names:
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)

            combo = QComboBox()
            combo.addItems(mask_options)
            current = current_assignments.get(name, "None")
            if current in mask_options:
                combo.setCurrentText(current)
            else:
                combo.setCurrentText("None")
            self._combos[name] = combo
            row_layout.addWidget(combo, 1)

            # Container for the label combobox and its All/None links
            label_container = QWidget()
            label_container_layout = QHBoxLayout(label_container)
            label_container_layout.setContentsMargins(0, 0, 0, 0)
            label_container_layout.setSpacing(5)

            label_combo = CheckableComboBox(
                placeholder="All Labels",
                enable_primary_layer=False,
                unit="labels",
                no_selection_text="No labels",
                show_select_all_buttons=True,
            )
            label_combo.setToolTip("Select specific labels for the mask.")
            self._label_combos[name] = label_combo
            label_container_layout.addWidget(label_combo, 1)

            # Segmented check-all / uncheck-all buttons
            label_container_layout.addWidget(label_combo.select_all_buttons)

            label_container.setVisible(False)
            label_combo.setVisible(False)
            row_layout.addWidget(label_container, 1)

            invert_check = QCheckBox("Invert")
            invert_check.setChecked(
                current_invert_assignments.get(name, False)
            )
            invert_check.setEnabled(current != "None")
            invert_check.toggled.connect(self._sync_invert_all_check)
            self._invert_checks[name] = invert_check
            row_layout.addWidget(invert_check)

            # Function to update UI based on selected mask layer
            def _on_mask_changed(
                text,
                name=name,
                cb=invert_check,
                lc=label_combo,
                container=label_container,
            ):
                cb.setEnabled(text != "None")
                if text == "None":
                    cb.setChecked(False)
                layer = self._mask_layers.get(text)
                if isinstance(layer, Labels):
                    container.setVisible(True)
                    lc.setVisible(True)
                    lc.blockSignals(True)
                    lc.clear()
                    unique_labels = np.unique(layer.data)
                    valid_labels = [
                        str(lbl) for lbl in unique_labels if lbl > 0
                    ]
                    lc.addItems(valid_labels)
                    _apply_label_colors_to_combo(lc, layer, unique_labels)
                    # Restore previous selection if applicable
                    if text == current_assignments.get(name, "None"):
                        prev_labels = current_label_assignments.get(name)
                        if prev_labels is None:
                            lc.selectAll()
                        else:
                            lc.setCheckedItems(
                                [str(lbl) for lbl in prev_labels]
                            )
                    else:
                        lc.selectAll()  # Default to all labels checked
                    lc.blockSignals(False)
                else:
                    container.setVisible(False)
                    lc.setVisible(False)
                self._sync_invert_all_check()
                self._fit_width_to_content()

            combo.currentTextChanged.connect(_on_mask_changed)
            combo.currentTextChanged.connect(self._sync_apply_all_combo)
            # Initialize label combobox state
            _on_mask_changed(combo.currentText())

            form_layout.addRow(QLabel(name), row_widget)

        scroll.setWidget(form_widget)
        layout.addWidget(scroll)

        # Apply same mask to all
        apply_all_layout = QHBoxLayout()
        apply_all_layout.addWidget(QLabel("Set all to:"))
        self._apply_all_combo = QComboBox()
        apply_all_options = ["Select ..."] + mask_options
        self._apply_all_combo.addItems(apply_all_options)
        # Default to the common mask if all selected layers share one;
        # otherwise (including when layers have differing masks) show the
        # placeholder rather than any stale value.
        self._sync_apply_all_combo()

        self._apply_all_combo.currentTextChanged.connect(
            self._on_apply_all_changed
        )
        apply_all_layout.addWidget(self._apply_all_combo, 1)

        self.auto_assign_button = QPushButton("Auto-assign")
        self.auto_assign_button.setToolTip(
            "Automatically match mask layers to image layers by name."
        )
        self.auto_assign_button.setEnabled(bool(self._mask_layers))
        self.auto_assign_button.clicked.connect(self._on_auto_assign)
        apply_all_layout.addWidget(self.auto_assign_button)

        self._sync_invert_all_check()

        layout.addLayout(apply_all_layout)

        # OK / Cancel
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _fit_width_to_content(self):
        """Widen the dialog so every row is fully visible.

        The width is capped at the available screen width. It is skipped
        once the user has resized the dialog by hand.
        """
        if self._user_resized or not self.isVisible():
            return
        self._form_widget.layout().activate()
        margins = self.layout().contentsMargins()
        extra = (
            self._scroll.frameWidth() * 2
            + self._scroll.verticalScrollBar().sizeHint().width()
            + margins.left()
            + margins.right()
        )
        wanted = max(
            self.minimumWidth(), self._form_widget.sizeHint().width() + extra
        )
        screen = self.screen()
        if screen is not None:
            frame = self.frameGeometry().width() - self.width()
            wanted = min(wanted, screen.availableGeometry().width() - frame)
        if wanted != self.width():
            self.resize(wanted, self.height())
            screen = self.screen()
            if screen is not None:
                geo = self.frameGeometry()
                avail = screen.availableGeometry()
                if geo.right() > avail.right() or geo.left() < avail.left():
                    geo.moveLeft(
                        max(avail.left(), avail.right() - geo.width())
                    )
                    self.move(geo.topLeft())

    def showEvent(self, event):
        """Fit the width to the content when first shown."""
        super().showEvent(event)
        self._fit_width_to_content()
        # Combo boxes settle on their final size once shown; fit again.
        QTimer.singleShot(0, self._fit_width_to_content)

    def resizeEvent(self, event):
        """Stop auto-fitting once the window system resizes the dialog."""
        super().resizeEvent(event)
        if event.spontaneous():
            self._user_resized = True

    def _on_auto_assign(self):
        """Pair each image layer with the best matching mask layer by name.

        Layers with no name match are left untouched rather than given a
        near-miss mask, and the result is reported so a partial match is
        not mistaken for a complete one.
        """
        if not self._mask_layers:
            return
        mask_names = list(self._mask_layers.keys())
        assigned = 0
        for image_name, combo in self._combos.items():
            candidates = rank_mask_candidates(
                image_name, mask_names, strip_directory=False
            )
            if candidates:
                combo.setCurrentText(candidates[0])
                assigned += 1

    def _on_apply_all_changed(self, text):
        """Auto-set all per-layer combos when a mask is selected."""
        self._apply_to_all()

    def _apply_to_all(self):
        """Set all combos to the same mask layer."""
        mask = self._apply_all_combo.currentText()
        if mask == "Select ...":
            return
        for combo in self._combos.values():
            combo.setCurrentText(mask)

    def _sync_apply_all_combo(self, *_):
        """Reflect the shared per-layer mask (or lack thereof) in "Set all to"."""
        values = {combo.currentText() for combo in self._combos.values()}
        common = next(iter(values)) if len(values) == 1 else "Select ..."
        if self._apply_all_combo.currentText() != common:
            self._apply_all_combo.blockSignals(True)
            self._apply_all_combo.setCurrentText(common)
            self._apply_all_combo.blockSignals(False)

    def _on_invert_all_clicked(self, checked):
        """Toggle all enabled per-layer invert checkboxes."""
        for cb in self._invert_checks.values():
            if cb.isEnabled():
                cb.setChecked(checked)

    def _sync_invert_all_check(self, *_):
        """Update 'Invert All' state based on enabled individual invert checkboxes."""
        if not hasattr(self, "invert_all_check"):
            return
        enabled_cbs = [
            cb for cb in self._invert_checks.values() if cb.isEnabled()
        ]
        if not enabled_cbs:
            self.invert_all_check.setEnabled(False)
            self.invert_all_check.blockSignals(True)
            self.invert_all_check.setChecked(False)
            self.invert_all_check.blockSignals(False)
            return

        self.invert_all_check.setEnabled(True)
        all_checked = all(cb.isChecked() for cb in enabled_cbs)
        self.invert_all_check.blockSignals(True)
        self.invert_all_check.setChecked(all_checked)
        self.invert_all_check.blockSignals(False)

    def get_assignments(self):
        """Return the mask assignments as a dict.

        Returns
        -------
        dict
            Mapping of image layer name -> mask layer name.
        """
        return {
            name: combo.currentText() for name, combo in self._combos.items()
        }

    def get_invert_assignments(self):
        """Return the invert assignments as a dict.

        Returns
        -------
        dict
            Mapping of image layer name -> bool (invert flag).
        """
        return {
            name: cb.isChecked() for name, cb in self._invert_checks.items()
        }

    def get_label_assignments(self):
        """Return the label assignments as a dict.

        Returns
        -------
        dict
            Mapping of image layer name -> list of selected labels.
        """
        assignments = {}
        for name, combo in self._label_combos.items():
            if not combo.isHidden():
                checked = [int(lbl) for lbl in combo.checkedItems()]
                all_count = combo.model().rowCount()
                # Normalize: if all labels are checked, store None (= "all labels")
                assignments[name] = (
                    None if len(checked) == all_count else checked
                )
        return assignments


class _ListWidgetCompatWrapper:
    """Compatibility wrapper to provide combobox-like API for the checkable combobox.

    This allows existing code that calls .currentText() to continue working
    by returning the primary (first) selected layer name.
    """

    def __init__(self, plotter_widget):
        """Wrap *plotter_widget* so its primary layer reads like a combobox."""
        self._plotter = plotter_widget

    def currentText(self):
        """Return the primary selected layer name."""
        return self._plotter.get_primary_layer_name()

    def setCurrentText(self, text):
        """Select a layer by name (clears other selections)."""
        combo = self._plotter.image_layers_checkable_combobox
        combo.setCheckedItems([text])

    @property
    def currentIndexChanged(self):
        """Return the selectionChanged signal for compatibility."""
        return self._plotter.image_layers_checkable_combobox.selectionChanged

    @property
    def currentTextChanged(self):
        """Return the selectionChanged signal for compatibility.

        Note: This is emitted on selection changes, not strictly on text edit.
        """
        return self._plotter.image_layers_checkable_combobox.selectionChanged


class ContourLayerSettingsDialog(ExclusiveGroupRowsMixin, QDialog):
    """Dialog for contour multi-layer display and grouping settings."""

    DISPLAY_MODES = ("Merged", "Individual layers", "Grouped")
    COLOR_MODES = ("Colormap", "Solid Color")
    MAX_GROUPS = 10

    def __init__(
        self,
        *,
        display_mode="Merged",
        merged_colormap="jet",
        merged_style="colormap",
        merged_color=None,
        show_legend=True,
        grouped_color_mode="Use colormap",
        layer_labels=None,
        group_assignments=None,
        layer_colors=None,
        group_colors=None,
        group_names=None,
        layer_styles=None,
        group_styles=None,
        available_colormaps=None,
        groups_only=False,
        parent=None,
    ):
        """Build the dialog with its controls set to the given settings."""
        super().__init__(parent)
        # ``groups_only`` hides the merged/grouped mode selector (and the
        # merged + per-layer sections) and locks the dialog to Grouped mode, so
        # callers that pick the mode elsewhere only configure the groups.
        self._groups_only = groups_only
        self.setWindowTitle(
            "Configure Groups" if groups_only else "Contour Layer Settings"
        )
        self.setMinimumWidth(720)

        self._layer_labels = list(layer_labels or [])
        self._group_row_data = []
        self._available_colormaps = list(available_colormaps or [])
        if not self._available_colormaps:
            self._available_colormaps = available_colormap_names()

        group_assignments = dict(group_assignments or {})
        layer_colors = dict(layer_colors or {})
        group_colors = dict(group_colors or {})
        group_names = dict(group_names or {})
        layer_styles = dict(layer_styles or {})
        group_styles = dict(group_styles or {})

        root = QVBoxLayout(self)

        # Display mode
        mode_layout = QHBoxLayout()
        self._mode_label = QLabel("Multi-layer display mode:")
        mode_layout.addWidget(self._mode_label)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(self.DISPLAY_MODES))
        self.mode_combo.setCurrentText(
            "Grouped" if groups_only else display_mode
        )
        mode_layout.addWidget(self.mode_combo)
        root.addLayout(mode_layout)
        if groups_only:
            self._mode_label.setVisible(False)
            self.mode_combo.setVisible(False)

        default_tab10 = plt.cm.tab10.colors

        # Merged mode style
        self._merged_colormap_layout = QHBoxLayout()
        self._merged_colormap_label = QLabel("Merged contour colormap:")
        self._merged_colormap_combo = QComboBox()
        self._populate_colormap_combobox(
            self._merged_colormap_combo, selected=merged_colormap
        )
        if merged_style == "solid":
            self._merged_colormap_combo.setCurrentIndex(0)
        self._merged_colormap_combo.currentTextChanged.connect(
            self._on_merged_colormap_changed
        )
        self._merged_color_btn = QPushButton()
        self._merged_color_btn.setFixedSize(24, 24)
        if merged_color is None:
            merged_color = default_tab10[0]
        self._set_btn_color(self._merged_color_btn, merged_color)
        self._merged_color_btn.clicked.connect(
            lambda checked=False, b=self._merged_color_btn: self._pick_color(b)
        )
        self._merged_colormap_layout.addWidget(self._merged_colormap_label)
        self._merged_colormap_layout.addWidget(self._merged_colormap_combo)
        self._merged_colormap_layout.addWidget(self._merged_color_btn)
        root.addLayout(self._merged_colormap_layout)

        self._show_legend_checkbox = QToggleSwitch("Show legend")
        self._show_legend_checkbox.onColor = QColor("#27ae60")  # Nice Green
        self._show_legend_checkbox.setChecked(bool(show_legend))
        root.addWidget(self._show_legend_checkbox)

        # Track the current style mode (colormap or solid)
        self._current_merged_style = merged_style

        # Per-layer colors section
        self._layer_section = QWidget()
        layer_section_layout = QVBoxLayout(self._layer_section)
        layer_section_layout.setContentsMargins(0, 0, 0, 0)
        layer_section_layout.addWidget(QLabel("Individual layer styles:"))
        self._layer_color_buttons = {}
        self._layer_style_widgets = {}
        for i, label in enumerate(self._layer_labels):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))

            cmap_combo = QComboBox()
            self._populate_colormap_combobox(
                cmap_combo, selected=merged_colormap
            )
            cmap_combo.currentTextChanged.connect(
                lambda text, layer_name=label, combo=cmap_combo, btn=None: self._on_layer_colormap_changed(
                    layer_name, text, combo
                )
            )
            row.addWidget(cmap_combo)

            btn = QPushButton()
            btn.setFixedSize(24, 24)
            color = layer_colors.get(
                label, default_tab10[i % len(default_tab10)]
            )
            self._set_btn_color(btn, color)
            btn.clicked.connect(
                lambda checked=False, b=btn: self._pick_color(b)
            )
            row.addWidget(btn)
            row.addStretch(1)
            layer_section_layout.addLayout(row)

            row_style = dict(layer_styles.get(label, {}))
            row_cmap = row_style.get("colormap", merged_colormap)
            if row_cmap in self._available_colormaps:
                cmap_combo.setCurrentText(row_cmap)
            elif row_style.get("mode") == "solid":
                cmap_combo.setCurrentIndex(0)

            self._layer_color_buttons[label] = btn
            self._layer_style_widgets[label] = {
                "cmap_combo": cmap_combo,
                "color_btn": btn,
            }

        root.addWidget(self._layer_section)

        # Group section
        self._group_section = QWidget()
        group_layout = QVBoxLayout(self._group_section)
        group_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.addWidget(QLabel("Grouped styles:"))

        self._group_rows_widget = QWidget()
        self._group_rows_layout = QVBoxLayout(self._group_rows_widget)
        self._group_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._group_rows_layout.setSpacing(4)
        group_layout.addWidget(self._group_rows_widget)

        if group_assignments and self._layer_labels:
            # Only layers with an explicit assignment are pre-checked; a
            # layer missing from ``group_assignments`` belongs to no group
            # and must not be silently ticked into the first one.
            grouped = {}
            for name in self._layer_labels:
                gid = group_assignments.get(name)
                if gid is None:
                    continue
                grouped.setdefault(int(gid), []).append(name)
            # Keep rows for groups configured by name/colour/style even when
            # they currently hold no layer.
            configured = set(grouped)
            configured.update(int(g) for g in (group_names or {}))
            configured.update(int(g) for g in (group_colors or {}))
            configured.update(int(g) for g in (group_styles or {}))
            for gid in sorted(configured):
                self._add_group_row(
                    name=group_names.get(gid, f"Group {gid}"),
                    color=group_colors.get(
                        gid, default_tab10[(gid - 1) % len(default_tab10)]
                    ),
                    checked_layers=grouped.get(gid, []),
                    style=group_styles.get(gid, {}).get(
                        "mode",
                        (
                            "solid"
                            if grouped_color_mode == "Use custom colors"
                            else "colormap"
                        ),
                    ),
                    colormap_name=group_styles.get(gid, {}).get(
                        "colormap", merged_colormap
                    ),
                )
        elif self._layer_labels:
            self._add_group_row(
                name="Group 1",
                checked_layers=list(self._layer_labels),
                style=(
                    "solid"
                    if grouped_color_mode == "Use custom colors"
                    else "colormap"
                ),
                colormap_name=merged_colormap,
            )

        # A layer belongs to at most one group, so hide the ones already
        # claimed from every other row's dropdown.
        self._sync_group_exclusivity()

        add_group_btn = QPushButton("+ Add Group")
        add_group_btn.setMaximumWidth(120)
        add_group_btn.clicked.connect(self._on_add_group)
        group_layout.addWidget(add_group_btn)
        root.addWidget(self._group_section)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.mode_combo.currentTextChanged.connect(self._update_ui_for_mode)
        self._update_ui_for_mode(self.mode_combo.currentText())

    @staticmethod
    def _set_btn_color(btn, color):
        """Store *color* (an RGB triple in 0-1) on *btn* and restyle it."""
        r, g, b = color[:3]
        btn._color = (float(r), float(g), float(b))
        btn.setStyleSheet(
            f"background-color: rgb({int(r*255)}, {int(g*255)}, {int(b*255)});"
        )

    def _pick_color(self, btn):
        """Prompt for a colour and apply it to *btn* if one was chosen."""
        from qtpy.QtWidgets import QColorDialog

        r, g, b = btn._color
        initial = QColorDialog().currentColor()
        initial.setRgbF(r, g, b)
        chosen = QColorDialog.getColor(initial, self)
        if chosen.isValid():
            self._set_btn_color(btn, chosen.getRgbF()[:3])

    def _on_merged_colormap_changed(self, text):
        """Handle colormap selection in merged mode, including 'Select color...'."""
        if text == "Select color...":
            self._pick_color(self._merged_color_btn)
            self._current_merged_style = "solid"
            self._merged_colormap_combo.blockSignals(True)
            self._merged_colormap_combo.setCurrentIndex(0)
            self._merged_colormap_combo.blockSignals(False)
        else:
            self._current_merged_style = "colormap"
        self._update_custom_color_visibility()

    def _on_layer_colormap_changed(self, layer_name, text, combo):
        """Handle colormap selection for individual layers, including 'Select color...'."""
        if text == "Select color...":
            btn = self._layer_color_buttons.get(layer_name)
            if btn:
                self._pick_color(btn)
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self._update_custom_color_visibility()

    def _on_group_colormap_changed(self, group_idx, text, combo):
        """Handle colormap selection for groups, including 'Select color...'."""
        if text == "Select color...":
            if group_idx < len(self._group_row_data):
                btn = self._group_row_data[group_idx]["color_btn"]
                self._pick_color(btn)
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self._update_custom_color_visibility()

    def _update_ui_for_mode(self, mode):
        """Show only the controls that apply to the *mode* display mode."""
        is_individual = mode == "Individual layers"
        is_grouped = mode == "Grouped"
        is_merged = mode == "Merged"
        self._merged_colormap_label.setVisible(is_merged)
        self._merged_colormap_combo.setVisible(is_merged)
        self._layer_section.setVisible(is_individual)
        self._group_section.setVisible(is_grouped)
        self._update_custom_color_visibility()

    def _update_custom_color_visibility(self):
        """Show each colour button only where "Select color..." is chosen."""
        mode = self.mode_combo.currentText()
        is_individual = mode == "Individual layers"
        is_grouped = mode == "Grouped"
        is_merged = mode == "Merged"

        self._merged_color_btn.setVisible(
            is_merged
            and self._merged_colormap_combo.currentText() == "Select color..."
        )

        for layer_name in self._layer_labels:
            self._update_layer_style_row(layer_name, visible=is_individual)

        for row_data in self._group_row_data:
            cmap_combo = row_data["cmap_combo"]
            color_btn = row_data["color_btn"]
            cmap_combo.setVisible(is_grouped)
            color_btn.setVisible(
                is_grouped and cmap_combo.currentText() == "Select color..."
            )

    def _update_layer_style_row(self, layer_name, visible=True):
        """Set the visibility of *layer_name*'s colormap and colour controls."""
        row = self._layer_style_widgets.get(layer_name)
        if row is None:
            return
        row["cmap_combo"].setVisible(visible)
        row["color_btn"].setVisible(
            visible and row["cmap_combo"].currentText() == "Select color..."
        )

    def _populate_colormap_combobox(self, combo, selected=None):
        """Fill *combo* with the available colormaps plus "Select color..."."""
        populate_colormap_combobox(
            combo,
            include_select_color=True,
            selected=selected,
            available_colormaps=self._available_colormaps,
        )

    def _add_group_row(
        self,
        name="Group",
        color=None,
        checked_layers=None,
        style="colormap",
        colormap_name="jet",
    ):
        """Append a group row, defaulting to the next unused tab10 colour."""
        default_tab10 = plt.cm.tab10.colors
        idx = len(self._group_row_data)
        if color is None:
            color = default_tab10[idx % len(default_tab10)]

        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)

        name_edit = QLineEdit(name)
        name_edit.setMaximumWidth(120)
        row_layout.addWidget(name_edit)

        cmap_combo = QComboBox()
        self._populate_colormap_combobox(cmap_combo, selected=colormap_name)
        if style == "solid":
            cmap_combo.setCurrentIndex(0)
        cmap_combo.currentTextChanged.connect(
            lambda text, idx=idx, combo=cmap_combo: self._on_group_colormap_changed(
                idx, text, combo
            )
        )
        row_layout.addWidget(cmap_combo)

        color_btn = QPushButton()
        color_btn.setFixedSize(24, 24)
        self._set_btn_color(color_btn, color)
        color_btn.clicked.connect(
            lambda checked=False, b=color_btn: self._pick_color(b)
        )
        row_layout.addWidget(color_btn)

        layer_combo = CheckableComboBox(
            placeholder="Select layers...",
            parent=self,
            enable_primary_layer=False,
        )
        layer_combo.addItems(self._layer_labels)
        if checked_layers:
            layer_combo.setCheckedItems(checked_layers)
        else:
            # Explicitly call _update_display_text to show placeholder
            layer_combo._update_display_text()
        layer_combo.selectionChanged.connect(self._sync_group_exclusivity)
        row_layout.addWidget(layer_combo, 1)

        remove_btn = QPushButton("-")
        remove_btn.setFixedSize(24, 24)
        remove_btn.setToolTip("Remove this group")
        remove_btn.clicked.connect(lambda: self._on_remove_group(row_widget))
        row_layout.addWidget(remove_btn)

        self._group_rows_layout.addWidget(row_widget)
        self._group_row_data.append(
            {
                "container": row_widget,
                "name_edit": name_edit,
                "cmap_combo": cmap_combo,
                "color_btn": color_btn,
                "layer_combo": layer_combo,
            }
        )
        self._update_custom_color_visibility()

    def _on_add_group(self):
        """Add a new auto-named group row, up to ``MAX_GROUPS``."""
        if len(self._group_row_data) >= self.MAX_GROUPS:
            return
        self._add_group_row(name=f"Group {len(self._group_row_data) + 1}")
        self._sync_group_exclusivity()

    def _on_remove_group(self, row_widget):
        """Remove *row_widget*'s group, keeping at least one group present."""
        if len(self._group_row_data) <= 1:
            return
        idx = None
        for i, data in enumerate(self._group_row_data):
            if data["container"] is row_widget:
                idx = i
                break
        if idx is None:
            return
        row = self._group_row_data.pop(idx)
        row["container"].setParent(None)
        # Its layers are free again for the remaining groups.
        self._sync_group_exclusivity()

    def get_display_mode(self):
        """Return the selected display mode name."""
        return self.mode_combo.currentText()

    def get_individual_color_mode(self):
        """Return the colouring mode used for individual layers."""
        # Always use colormap mode (style selector removed)
        return "Use colormap"

    def get_grouped_color_mode(self):
        """Return the colouring mode used for groups."""
        # Always use colormap mode (style selector removed)
        return "Use colormap"

    def get_merged_colormap(self):
        """Return the colormap name chosen for merged display."""
        return self._merged_colormap_combo.currentText()

    def get_merged_style(self):
        """Return the style ("solid" or "colormap") for merged display."""
        return self._current_merged_style

    def get_merged_color(self):
        """Return the solid colour chosen for merged display."""
        return self._merged_color_btn._color

    def get_show_legend(self):
        """Return whether the legend should be drawn."""
        return self._show_legend_checkbox.isChecked()

    def get_layer_styles(self):
        """Return ``{layer_name: {mode, colormap, color}}`` for every layer."""
        styles = {}
        for name, row in self._layer_style_widgets.items():
            selected = row["cmap_combo"].currentText()
            is_solid = selected == "Select color..."
            styles[name] = {
                "mode": "solid" if is_solid else "colormap",
                "colormap": selected,
                "color": row["color_btn"]._color,
            }
        return styles

    def get_group_styles(self):
        """Return ``{group_id: {mode, colormap, color}}`` for every group."""
        styles = {}
        for gid, row in enumerate(self._group_row_data, start=1):
            selected = row["cmap_combo"].currentText()
            is_solid = selected == "Select color..."
            styles[gid] = {
                "mode": "solid" if is_solid else "colormap",
                "colormap": selected,
                "color": row["color_btn"]._color,
            }
        return styles

    def get_layer_colors(self):
        """Return ``{layer_name: color}`` for every layer."""
        return {
            name: style["color"]
            for name, style in self.get_layer_styles().items()
        }

    def get_group_assignments(self):
        """Return ``{layer_name: group_id}`` for every grouped layer.

        Only layers actually checked in a group row appear here; an
        unchecked layer is left out entirely (see
        :meth:`get_unassigned_layers`) instead of falling back to group 1.
        """
        assignments = {}
        for gid, row in enumerate(self._group_row_data, start=1):
            for layer_name in row["layer_combo"].checkedItems():
                assignments[layer_name] = gid
        return assignments

    def get_unassigned_layers(self):
        """Return the layers not checked in any group row."""
        return unassigned_layer_labels(
            self._layer_labels, self.get_group_assignments()
        )

    def accept(self):
        """Confirm the dialog, warning about layers left out of every group.

        A layer the user forgot to tick belongs to no group and draws no
        contour, so ask before closing rather than dropping it unnoticed.
        """
        if self.mode_combo.currentText() == "Grouped" and (
            not confirm_unassigned_layers(
                self, self.get_unassigned_layers(), "contour plot"
            )
        ):
            return
        super().accept()

    def get_group_names(self):
        """Return ``{group_id: name}``, falling back to "Group N" if unnamed."""
        names = {}
        for gid, row in enumerate(self._group_row_data, start=1):
            text = row["name_edit"].text().strip()
            names[gid] = text if text else f"Group {gid}"
        return names

    def get_group_colors(self):
        """Return ``{group_id: color}`` for every group."""
        return {
            gid: style["color"]
            for gid, style in self.get_group_styles().items()
        }


class PhasorCenterLayerSettingsDialog(ExclusiveGroupRowsMixin, QDialog):
    """Dialog for phasor center multi-layer display and grouping settings.

    Similar to ContourLayerSettingsDialog but uses only solid color pickers
    (no colormap option). Allows configuring how phasor centers are displayed
    when multiple layers are selected.

    Parameters
    ----------
    display_mode : str
        Current display mode: 'Merged', 'Individual layers', or 'Grouped'.
    center_method : str
        Center method: 'mean' or 'median'.
    marker_size : int
        Marker size for center dots.
    alpha : float
        Opacity for center dots; shown in the dialog as its complement,
        transparency.
    merged_color : tuple
        RGB color tuple for merged mode.
    layer_labels : list of str
        Names of the selected layers.
    layer_colors : dict
        Per-layer color assignments.
    group_assignments : dict
        Layer-to-group mapping.
    group_colors : dict
        Per-group color assignments.
    group_names : dict
        Per-group display names.
    parent : QWidget, optional
        Parent widget.
    """

    DISPLAY_MODES = ("Merged", "Individual layers", "Grouped")
    MAX_GROUPS = 10

    def __init__(
        self,
        *,
        display_mode="Merged",
        center_method="mean",
        marker_size=50,
        alpha=1.0,
        merged_color=None,
        layer_labels=None,
        layer_colors=None,
        group_assignments=None,
        group_colors=None,
        group_names=None,
        parent=None,
    ):
        """Build the dialog with its controls set to the given settings.

        With one layer or fewer the grouping controls are dropped, leaving a
        plain per-layer settings dialog.
        """
        super().__init__(parent)
        self._layer_labels = list(layer_labels or [])
        single_layer = len(self._layer_labels) <= 1

        if single_layer:
            self.setWindowTitle("Phasor Center Settings")
        else:
            self.setWindowTitle("Phasor Center Settings (Multi-Layer)")
        self.setMinimumWidth(680)

        self._group_row_data = []

        layer_colors = dict(layer_colors or {})
        group_assignments = dict(group_assignments or {})
        group_colors = dict(group_colors or {})
        group_names = dict(group_names or {})

        default_tab10 = plt.cm.tab10.colors

        root = QVBoxLayout(self)

        # Display mode — only meaningful when multiple layers are selected
        self._mode_container = QWidget()
        mode_layout = QHBoxLayout(self._mode_container)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.addWidget(QLabel("Multi-layer display mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(self.DISPLAY_MODES))
        self.mode_combo.setCurrentText(display_mode)
        mode_layout.addWidget(self.mode_combo)
        root.addWidget(self._mode_container)
        self._mode_container.setVisible(not single_layer)

        # Center method
        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("Center method:"))
        self._method_combo = QComboBox()
        self._method_combo.addItems(["mean", "median"])
        self._method_combo.setCurrentText(center_method)
        method_layout.addWidget(self._method_combo)
        root.addLayout(method_layout)

        # Marker size
        size_layout = QHBoxLayout()
        size_layout.addWidget(QLabel("Marker size:"))
        self._size_spinbox = QSpinBox()
        self._size_spinbox.setRange(1, 1000)
        self._size_spinbox.setValue(marker_size)
        size_layout.addWidget(self._size_spinbox)
        root.addLayout(size_layout)

        # Transparency (stored as its complement, alpha)
        transparency_layout = QHBoxLayout()
        transparency_layout.addWidget(QLabel("Transparency:"))
        self._transparency_spinbox = QDoubleSpinBox()
        self._transparency_spinbox.setRange(0.0, 0.99)
        self._transparency_spinbox.setSingleStep(0.1)
        self._transparency_spinbox.setValue(1.0 - alpha)
        transparency_layout.addWidget(self._transparency_spinbox)
        root.addLayout(transparency_layout)

        # Merged mode color (label differs for single vs multi layer)
        merged_color_layout = QHBoxLayout()
        _color_label_text = (
            "Center color:" if single_layer else "Merged center color:"
        )
        self._merged_color_label = QLabel(_color_label_text)
        merged_color_layout.addWidget(self._merged_color_label)
        self._merged_color_btn = QPushButton()
        self._merged_color_btn.setFixedSize(24, 24)
        if merged_color is None:
            merged_color = (1.0, 0.0, 0.0)
        self._set_btn_color(self._merged_color_btn, merged_color)
        self._merged_color_btn.clicked.connect(
            lambda checked=False, b=self._merged_color_btn: self._pick_color(b)
        )
        merged_color_layout.addWidget(self._merged_color_btn)
        merged_color_layout.addStretch(1)
        root.addLayout(merged_color_layout)

        # Per-layer colors section
        self._layer_section = QWidget()
        layer_section_layout = QVBoxLayout(self._layer_section)
        layer_section_layout.setContentsMargins(0, 0, 0, 0)
        layer_section_layout.addWidget(QLabel("Individual layer colors:"))
        self._layer_color_buttons = {}
        for i, label in enumerate(self._layer_labels):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            btn = QPushButton()
            btn.setFixedSize(24, 24)
            color = layer_colors.get(
                label, default_tab10[i % len(default_tab10)]
            )
            self._set_btn_color(btn, color)
            btn.clicked.connect(
                lambda checked=False, b=btn: self._pick_color(b)
            )
            row.addWidget(btn)
            row.addStretch(1)
            layer_section_layout.addLayout(row)
            self._layer_color_buttons[label] = btn
        root.addWidget(self._layer_section)

        # Group section
        self._group_section = QWidget()
        group_layout = QVBoxLayout(self._group_section)
        group_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.addWidget(QLabel("Grouped colors:"))

        self._group_rows_widget = QWidget()
        self._group_rows_layout = QVBoxLayout(self._group_rows_widget)
        self._group_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._group_rows_layout.setSpacing(4)
        group_layout.addWidget(self._group_rows_widget)

        if group_assignments and self._layer_labels:
            # Only layers with an explicit assignment are pre-checked; a
            # layer missing from ``group_assignments`` belongs to no group
            # and must not be silently ticked into the first one.
            grouped = {}
            for name in self._layer_labels:
                gid = group_assignments.get(name)
                if gid is None:
                    continue
                grouped.setdefault(int(gid), []).append(name)
            # Keep rows for groups configured by name/colour even when they
            # currently hold no layer.
            configured = set(grouped)
            configured.update(int(g) for g in (group_names or {}))
            configured.update(int(g) for g in (group_colors or {}))
            for gid in sorted(configured):
                self._add_group_row(
                    name=group_names.get(gid, f"Group {gid}"),
                    color=group_colors.get(
                        gid, default_tab10[(gid - 1) % len(default_tab10)]
                    ),
                    checked_layers=grouped.get(gid, []),
                )
        elif self._layer_labels:
            self._add_group_row(
                name="Group 1",
                checked_layers=list(self._layer_labels),
            )

        # A layer belongs to at most one group, so hide the ones already
        # claimed from every other row's dropdown.
        self._sync_group_exclusivity()

        add_group_btn = QPushButton("+ Add Group")
        add_group_btn.setMaximumWidth(120)
        add_group_btn.clicked.connect(self._on_add_group)
        group_layout.addWidget(add_group_btn)
        root.addWidget(self._group_section)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.mode_combo.currentTextChanged.connect(self._update_ui_for_mode)
        self._update_ui_for_mode(self.mode_combo.currentText())

    @staticmethod
    def _set_btn_color(btn, color):
        """Store *color* (an RGB triple in 0-1) on *btn* and restyle it."""
        r, g, b = color[:3]
        btn._color = (float(r), float(g), float(b))
        btn.setStyleSheet(
            f"background-color: rgb({int(r*255)}, {int(g*255)}, {int(b*255)});"
        )

    def _pick_color(self, btn):
        """Prompt for a colour and apply it to *btn* if one was chosen."""
        from qtpy.QtWidgets import QColorDialog

        r, g, b = btn._color
        initial = QColorDialog().currentColor()
        initial.setRgbF(r, g, b)
        chosen = QColorDialog.getColor(initial, self)
        if chosen.isValid():
            self._set_btn_color(btn, chosen.getRgbF()[:3])

    def _update_ui_for_mode(self, mode):
        """Show only the controls that apply to the *mode* display mode."""
        is_individual = mode == "Individual layers"
        is_grouped = mode == "Grouped"
        is_merged = mode == "Merged"
        self._merged_color_label.setVisible(is_merged)
        self._merged_color_btn.setVisible(is_merged)
        self._layer_section.setVisible(is_individual)
        self._group_section.setVisible(is_grouped)

    def _add_group_row(self, name="Group", color=None, checked_layers=None):
        """Append a group row, defaulting to the next unused tab10 colour."""
        default_tab10 = plt.cm.tab10.colors
        idx = len(self._group_row_data)
        if color is None:
            color = default_tab10[idx % len(default_tab10)]

        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)

        name_edit = QLineEdit(name)
        name_edit.setMaximumWidth(120)
        row_layout.addWidget(name_edit)

        color_btn = QPushButton()
        color_btn.setFixedSize(24, 24)
        self._set_btn_color(color_btn, color)
        color_btn.clicked.connect(
            lambda checked=False, b=color_btn: self._pick_color(b)
        )
        row_layout.addWidget(color_btn)

        layer_combo = CheckableComboBox(
            placeholder="Select layers...",
            parent=self,
            enable_primary_layer=False,
        )
        layer_combo.addItems(self._layer_labels)
        if checked_layers:
            layer_combo.setCheckedItems(checked_layers)
        else:
            layer_combo._update_display_text()
        layer_combo.selectionChanged.connect(self._sync_group_exclusivity)
        row_layout.addWidget(layer_combo, 1)

        remove_btn = QPushButton("-")
        remove_btn.setFixedSize(24, 24)
        remove_btn.setToolTip("Remove this group")
        remove_btn.clicked.connect(lambda: self._on_remove_group(row_widget))
        row_layout.addWidget(remove_btn)

        self._group_rows_layout.addWidget(row_widget)
        self._group_row_data.append(
            {
                "container": row_widget,
                "name_edit": name_edit,
                "color_btn": color_btn,
                "layer_combo": layer_combo,
            }
        )

    def _on_add_group(self):
        """Add a new auto-named group row, up to ``MAX_GROUPS``."""
        if len(self._group_row_data) >= self.MAX_GROUPS:
            return
        self._add_group_row(name=f"Group {len(self._group_row_data) + 1}")
        self._sync_group_exclusivity()

    def _on_remove_group(self, row_widget):
        """Remove *row_widget*'s group, keeping at least one group present."""
        if len(self._group_row_data) <= 1:
            return
        idx = None
        for i, data in enumerate(self._group_row_data):
            if data["container"] is row_widget:
                idx = i
                break
        if idx is None:
            return
        row = self._group_row_data.pop(idx)
        row["container"].setParent(None)
        # Its layers are free again for the remaining groups.
        self._sync_group_exclusivity()

    def get_display_mode(self):
        """Return the selected display mode name."""
        return self.mode_combo.currentText()

    def get_center_method(self):
        """Return the selected phasor center method name."""
        return self._method_combo.currentText()

    def get_marker_size(self):
        """Return the marker size for the phasor center markers."""
        return self._size_spinbox.value()

    def get_alpha(self):
        """Return the opacity for the phasor center markers.

        The dialog asks for *transparency*; the plot needs its complement.
        """
        return round(1.0 - self._transparency_spinbox.value(), 10)

    def get_merged_color(self):
        """Return the solid colour chosen for merged display."""
        return self._merged_color_btn._color

    def get_layer_colors(self):
        """Return ``{layer_name: color}`` for every layer."""
        return {
            name: btn._color for name, btn in self._layer_color_buttons.items()
        }

    def get_group_assignments(self):
        """Return ``{layer_name: group_id}`` for every grouped layer.

        Only layers actually checked in a group row appear here; an
        unchecked layer is left out entirely (see
        :meth:`get_unassigned_layers`) instead of falling back to group 1.
        """
        assignments = {}
        for gid, row in enumerate(self._group_row_data, start=1):
            for layer_name in row["layer_combo"].checkedItems():
                assignments[layer_name] = gid
        return assignments

    def get_unassigned_layers(self):
        """Return the layers not checked in any group row."""
        return unassigned_layer_labels(
            self._layer_labels, self.get_group_assignments()
        )

    def accept(self):
        """Confirm the dialog, warning about layers left out of every group.

        An unticked layer contributes to no pooled centre, so ask before
        closing rather than dropping it from the plot unnoticed.
        """
        if self.mode_combo.currentText() == "Grouped" and (
            not confirm_unassigned_layers(
                self, self.get_unassigned_layers(), "phasor centers"
            )
        ):
            return
        super().accept()

    def get_group_names(self):
        """Return ``{group_id: name}``, falling back to "Group N" if unnamed."""
        names = {}
        for gid, row in enumerate(self._group_row_data, start=1):
            text = row["name_edit"].text().strip()
            names[gid] = text if text else f"Group {gid}"
        return names

    def get_group_colors(self):
        """Return ``{group_id: color}`` for every group."""
        return {
            gid: row["color_btn"]._color
            for gid, row in enumerate(self._group_row_data, start=1)
        }


class PhasorCenterStatisticsWidget(QWidget):
    """Statistics widget showing phasor center G, S, Phase, and Modulation.

    Displays computed phasor center coordinates in a table, replacing the
    empty statistics placeholder when the Plot Settings tab is active and
    phasor centers are enabled.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget.
    """

    COLUMNS = ["Name", "G (center)", "S (center)", "Phase (°)", "Modulation"]

    def __init__(self, parent=None):
        """Build the layer and group phasor center statistics tables."""
        super().__init__(parent)
        self.setMinimumWidth(300)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(2)

        self.layer_stats_section = CollapsibleSection(
            "Layer Centers", initially_collapsed=False, text_color="white"
        )
        self._layer_table = StatisticsTableWidget()
        self._layer_table.set_columns(self.COLUMNS)
        self.layer_stats_section.add_widget(self._layer_table)
        main_layout.addWidget(self.layer_stats_section)

        self.group_stats_section = CollapsibleSection(
            "Group Centers", initially_collapsed=False, text_color="white"
        )
        self._group_table = StatisticsTableWidget()
        self._group_table.set_columns(self.COLUMNS)
        self.group_stats_section.add_widget(self._group_table)
        main_layout.addWidget(self.group_stats_section)
        self.group_stats_section.setVisible(False)

        self.export_csv_button = QPushButton("Export Centers as CSV")
        self.export_csv_button.setMinimumWidth(140)
        self.export_csv_button.setEnabled(False)
        self.export_csv_button.setToolTip(
            "Export the phasor centers. For a time-lapse you can export one "
            "row per timepoint."
        )
        main_layout.addWidget(self.export_csv_button)

        main_layout.addStretch()

    def update_centers(self, centers):
        """Update the layer centers table.

        Parameters
        ----------
        centers : dict
            ``{name: (g, s, phase_deg, modulation)}`` mapping.
        """
        self._update_table(self._layer_table, centers)
        self.layer_stats_section.setVisible(bool(centers))
        self.export_csv_button.setEnabled(bool(centers))

    def update_group_centers(self, centers):
        """Update the group centers table.

        Parameters
        ----------
        centers : dict
            ``{name: (g, s, phase_deg, modulation)}`` mapping.
        """
        self._update_table(self._group_table, centers)
        self.group_stats_section.setVisible(bool(centers))

    def _update_table(self, table, centers):
        """Populate a table widget with center data.

        Parameters
        ----------
        table : StatisticsTableWidget
            The table to populate.
        centers : dict
            ``{name: (g, s, phase_deg, modulation)}`` mapping.
        """
        from qtpy.QtWidgets import QTableWidgetItem

        table.setRowCount(len(centers))
        for row, (name, (g, s, phase_deg, mod)) in enumerate(centers.items()):
            table.setItem(row, 0, QTableWidgetItem(str(name)))
            table.setItem(row, 1, QTableWidgetItem(f"{float(g):.6f}"))
            table.setItem(row, 2, QTableWidgetItem(f"{float(s):.6f}"))
            table.setItem(row, 3, QTableWidgetItem(f"{float(phase_deg):.4f}"))
            table.setItem(row, 4, QTableWidgetItem(f"{float(mod):.6f}"))


class PlotterWidget(QWidget):
    """A widget for plotting phasor features.

    This widget contains a fixed canvas widget at the top for plotting phasor features
    and a tabbed interface below with different analysis tools.

    Parameters
    ----------
    napari_viewer : napari.Viewer
        The napari viewer object.

    Attributes
    ----------
    viewer : napari.Viewer
        The napari viewer object.
    canvas_widget : biaplotter.plotter.CanvasWidget
        The canvas widget for plotting phasor features (fixed at the top).
    image_layer_with_phasor_features_listwidget : QListWidget
        The list widget for selecting multiple image layers with phasor features.
    image_layers_checkable_combobox : CheckableComboBox
        The dropdown combobox for selecting multiple image layers with phasor features.
        Supports multi-selection via checkboxes for merged plotting.
    harmonic_spinbox : QSpinBox
        The spinbox for selecting the harmonic.
    tab_widget : QTabWidget
        The tab widget containing different analysis tools.
    settings_tab : QWidget
        The Settings tab containing the main plotting controls.
    selection_tab : QWidget
        The selection tab for cursor-based analysis.
    components_tab : QWidget
        The Components tab for component analysis.
    phasor_mapping_tab : QWidget
        The Phasor Mapping tab for phasor mapping analysis.
    fret_tab : QWidget
        The FRET tab for FRET analysis.
    plotter_inputs_widget : QWidget
        The main plotter inputs widget (in Settings tab). The widget contains:

        - semi_circle_checkbox : QToggleSwitch
          The toggle for the display of the semi-circle plot.
        - white_background_checkbox : QToggleSwitch
          The toggle for the white background in the plot.
        - plot_type_combobox : QComboBox
          The combobox for selecting the plot type.
        - colormap_combobox : QComboBox
          The combobox for selecting the histogram colormap.
        - number_of_bins_spinbox : QSpinBox
          The spinbox for selecting the number of bins in the histogram.
        - log_scale_checkbox : QToggleSwitch
          The toggle for selecting the log scale in the histogram.
        - phasor_center_checkbox : QToggleSwitch
          The toggle for plotting phasor centers.

    """

    PLOT_TYPE_DISPLAY_NAMES = {
        'HISTOGRAM2D': "Density Plot (2D Histogram)",
        'SCATTER': "Dot Plot (Scatter)",
        'CONTOUR': "Contour Plot",
        'NONE': "None",
    }
    PLOT_TYPE_KEYS = {v: k for k, v in PLOT_TYPE_DISPLAY_NAMES.items()}

    # Pixel bands the figure reserves around the axes for the y-label +
    # colorbar (horizontal) and the x-label (vertical). Used to size the
    # canvas so the aspect-locked plot fills the container tightly. See
    # :meth:`_canvas_size_for_ratio`.
    _CANVAS_H_OVERHEAD = 150
    _CANVAS_V_OVERHEAD = 55

    #: Stand-in for "unlimited" height when asking for the canvas size a
    #: given width allows, ignoring the height currently available.
    _UNBOUNDED_HEIGHT = 1_000_000

    #: Qt's ``QWIDGETSIZE_MAX``, i.e. "no maximum height set".
    _NO_HEIGHT_LIMIT = 16_777_215

    #: Uniform margin (px) around the content of every analysis tab page.
    _TAB_PAGE_MARGIN = 6

    #: Strip (px) kept above the analysis tab bar. napari's stylesheet draws
    #: tabs with a 1 px border and rounded top corners that ``QTabBar`` does
    #: not reserve room for in its height hint, so a bar sitting flush under
    #: the dock title bar renders visibly clipped along its top edge.
    _TAB_BAR_TOP_MARGIN = 4

    #: Fallback strip (px) kept above the plotter's own content when the
    #: hosting dock's title bar cannot be measured. napari's
    #: ``QtCustomTitleBar.sizeHint`` hard-codes a height of 20 px while the
    #: bar actually lays out taller, and ``QDockWidget`` puts the content at
    #: the size-hint height -- so the bar you drag the panel by is painted
    #: over the first few rows of whatever sits flush at the top. Here that
    #: is the matplotlib toolbar, whose pan and zoom glyphs lost their tops.
    _TITLE_BAR_OVERLAP_FALLBACK = 6

    #: Analysis tabs that own an "Autoupdate" toggle.
    _AUTOUPDATE_TABS = ('phasor_mapping_tab', 'components_tab', 'fret_tab')

    def __init__(self, napari_viewer):
        """Initialize the PlotterWidget."""
        super().__init__()
        self._is_closing = False
        #: Last QDockWidget seen hosting this widget (see ``changeEvent``).
        self._plotter_dock_ref = None
        self.viewer = napari_viewer
        #: Whether selecting several layers switches napari's grid mode on
        #: (the "Grid view" switch of the Performance settings).
        self._auto_grid_view = True
        #: Unsaved per-layer edits and per-analysis commits of the settings
        #: stored in ``layer.metadata['settings']`` (see ``_settings_store``).
        self.settings_store = LayerSettingsStore(
            on_change=self._refresh_settings_notes
        )

        # Unobtrusive, throttled check for a newer release (see module docs).
        maybe_check_for_update(parent=self)

        self.setWindowTitle("Phasor Plot")
        self.setObjectName("Phasor Plot")

        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.layout().setSpacing(2)

        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        # Initialize data attributes
        # Whether the plot currently shows no layer at all.
        self._showing_no_layer = False
        self._g_array = None
        self._s_array = None
        self._g_original_array = None
        self._s_original_array = None
        self._harmonics_array = None
        self._phasor_layer_ndim = None

        # Cache for histogram properties to avoid redundant updates
        self._last_histogram_bins = None
        self._last_histogram_colormap = None
        self._last_histogram_colormap_object = (
            None  # Store the actual colormap object
        )
        self._last_histogram_norm = None
        self._last_histogram_color_indices = None
        self._last_scatter_color_indices = None

        # Automatic clustering colours the phasor plot by cluster: the
        # overlay colormaps it replaced (restored once it stops) and the
        # colour of each cluster id for the contour plot.
        self._cluster_coloring_active = False
        self._cluster_saved_overlay_colormaps = {}
        self._selection_contour_colors = None

        # Bin grid and count range shared by every time-lapse frame, so the
        # 2D histogram's colours and colorbar stay put while stepping.
        self._frame_histogram_cache = None
        self._frame_histogram_cache_key = None

        # Cleared only on fresh layer load.
        self._user_axes_limits = None

        # Create top widget for canvas
        self.canvas_container = QWidget()
        self.canvas_container.setLayout(QVBoxLayout())
        self.canvas_container.layout().setContentsMargins(0, 0, 0, 0)
        self.canvas_container.layout().setSpacing(0)
        self.canvas_container.layout().setAlignment(Qt.AlignCenter)
        self.canvas_container.installEventFilter(self)
        self.layout().addWidget(
            self.canvas_container, 1
        )  # stretch factor 1 to prioritize canvas

        # Load canvas widget (fixed at the top)
        self.canvas_widget = CanvasWidget(
            napari_viewer, highlight_enabled=False
        )
        self.canvas_widget.axes.set_aspect(1, adjustable='box')
        self.canvas_widget.setMinimumSize(0, 0)
        self.canvas_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        self.set_axes_labels()
        self.canvas_container.layout().addWidget(self.canvas_widget)

        # Monkey-patch toolbar save_figure to export with black text/spines
        self._patch_toolbar_save()

        # Patch toolbar zoom/pan release to capture user-set limits
        self._patch_toolbar_limits()

        # Connect scroll wheel zoom on the phasor plot
        self.canvas_widget.canvas.mpl_connect(
            "scroll_event", self._on_scroll_zoom
        )

        # Create bottom widget for controls
        self.controls_container = QWidget()
        self.controls_container.setLayout(QVBoxLayout())
        # Keep only a small top margin so the controls sit close beneath the
        # phasor plot (the plot already reserves its own x-label band).
        self.controls_container.layout().setContentsMargins(10, 2, 10, 10)
        self.controls_container.layout().setSpacing(3)
        self.controls_container.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Maximum
        )
        self.controls_container.installEventFilter(self)
        self.layout().addWidget(
            self.controls_container, 0
        )  # stretch factor 0 to keep fixed size

        # Add checkable combobox for multi-layer selection
        image_layer_layout = QHBoxLayout()
        image_layer_layout.setContentsMargins(0, 0, 0, 0)  # Remove margins
        image_layer_layout.setSpacing(5)  # Reduce spacing between widgets
        image_layer_label = QLabel("Phasor Layers:")
        image_layer_label.setStyleSheet("font-weight: bold;")
        image_layer_layout.addWidget(image_layer_label)
        self.image_layers_checkable_combobox = CheckableComboBox(
            show_select_all_buttons=True
        )
        self.image_layers_checkable_combobox.setToolTip(
            "Select one or more layers to plot. Check multiple layers to merge their phasor data.\n"
            "Click 'Set as primary' next to a layer name to change the primary layer.\n"
            "The primary layer is used for settings and analysis."
        )
        # Highlight the primary layer selector with a blue outline and give it
        # a little extra height so it stands out as the main control.
        self.image_layers_checkable_combobox.setStyleSheet(
            "QComboBox {"
            "  border: 2px solid #1E90FF;"
            "  border-radius: 4px;"
            "  min-height: 26px;"
            "  padding: 2px 6px;"
            "}"
        )
        image_layer_layout.addWidget(self.image_layers_checkable_combobox, 1)

        # Segmented check-all / uncheck-all buttons for bulk selection
        image_layer_layout.addWidget(
            self.image_layers_checkable_combobox.select_all_buttons
        )

        image_layer_widget = QWidget()
        image_layer_widget.setLayout(image_layer_layout)
        self.controls_container.layout().addWidget(image_layer_widget)

        # Create a horizontal box for harmonic and mask controls
        harmonics_and_mask_container = QHBoxLayout()
        harmonics_and_mask_container.setContentsMargins(
            0, 0, 0, 0
        )  # Remove margins
        harmonics_and_mask_container.setSpacing(
            5
        )  # Reduce spacing between widgets
        # Harmonic label and spinbox (left side)
        self.harmonic_label = QLabel("Harmonic:")
        harmonics_and_mask_container.addWidget(self.harmonic_label)
        self.harmonic_spinbox = QSpinBox()
        self.harmonic_spinbox.setMinimum(1)
        self.harmonic_spinbox.setValue(1)
        # A small integer needs no more than this; the width it gives up
        # goes to the mask summary, which has words to fit.
        self.harmonic_spinbox.setMaximumWidth(50)
        harmonics_and_mask_container.addWidget(self.harmonic_spinbox, 0)

        # Per-layer mask assignments: {image_layer_name: mask_layer_name}
        self._mask_assignments = {}
        self._mask_restored_ids = set()
        # Per-layer invert state: {image_layer_name: bool}
        self._mask_invert_assignments = {}
        # Per-layer mask labels assignments: {image_layer_name: list[int]}
        self._mask_label_assignments = {}

        # Cache for get_merged_features() — avoids re-extracting phasor
        # data when only visual parameters (bins, colormap, etc.) change.
        self._features_cache = None
        self._features_cache_key = None
        # The part of the merged features each layer fills, and the merged
        # features stacked into the ``(N, 2)`` array the artists plot.
        self._features_layer_slices = {}
        self._features_points = None

        # Track layer ids whose name/data events we've already wired up so
        # ``reset_layer_choices`` doesn't reconnect every layer on every
        # layer add/remove (which is O(N) per add → O(N²) overall during
        # bulk loads).
        self._connected_layer_ids = set()

        # Mask summary button. It states the whole mask in words and opens
        # the editor: the popover below for a single selected layer, the
        # per-layer assignment dialog for several. One control for any
        # selection count, so the row never reshapes itself.
        self.mask_button_label = QLabel("Mask:")
        harmonics_and_mask_container.addWidget(self.mask_button_label)
        self.mask_summary_button = QPushButton("None")
        # Enough room for a mask name plus one qualifier before eliding;
        # the row squeezes the harmonic spinbox rather than this.
        self.mask_summary_button.setMinimumWidth(130)
        self.mask_summary_button.clicked.connect(self._open_mask_editor)
        # Watch for resizes so the summary can be elided to fit (see
        # ``_elide_mask_summary``) rather than clipped mid-word.
        self.mask_summary_button.installEventFilter(self)
        harmonics_and_mask_container.addWidget(self.mask_summary_button, 1)
        self._mask_summary_full_text = "None"

        # --- mask editor popover contents ---------------------------------
        # These live in the popover, not in the row, so each one gets the
        # full width of the editor instead of a slice of a 340px dock.
        self.mask_layer_label = QLabel("Mask layer")
        self.mask_layer_combobox = QComboBox()
        self.mask_layer_combobox.setToolTip(
            "Create or select a Labels or Shapes layer with a "
            "mask to restrict analysis to specific regions. "
            "Selecting 'None' will disable masking."
        )
        self.mask_layer_combobox.addItem("None")

        self.mask_labels_label = QLabel("Labels")

        # Mask labels container (combobox and its select all/none buttons)
        self.mask_labels_container = QWidget()
        mask_labels_layout = QHBoxLayout(self.mask_labels_container)
        mask_labels_layout.setContentsMargins(0, 0, 0, 0)
        mask_labels_layout.setSpacing(5)

        self.mask_labels_combobox = CheckableComboBox(
            placeholder="All Labels",
            enable_primary_layer=False,
            unit="labels",
            no_selection_text="No labels",
            show_select_all_buttons=True,
        )
        self.mask_labels_combobox.setToolTip(
            "Select specific labels to use as the mask. If none are selected, all are used."
        )
        self.mask_labels_combobox.selectionChanged.connect(
            self._on_mask_labels_changed
        )
        mask_labels_layout.addWidget(self.mask_labels_combobox, 1)

        # Segmented check-all / uncheck-all buttons
        self.mask_labels_select_buttons = (
            self.mask_labels_combobox.select_all_buttons
        )
        mask_labels_layout.addWidget(self.mask_labels_select_buttons)

        # Invert mask checkbox
        self.mask_invert_checkbox = QCheckBox("Invert mask")
        self.mask_invert_checkbox.setToolTip(
            "Invert the mask: exclude pixels inside the mask "
            "instead of those outside."
        )
        self.mask_invert_checkbox.setEnabled(False)
        self.mask_invert_checkbox.toggled.connect(self._on_mask_invert_changed)

        self._build_mask_editor_popover()
        self._set_mask_labels_visible(False)

        self.controls_container.layout().addLayout(
            harmonics_and_mask_container
        )

        # Time-lapse controls: pooled vs per-frame display, frame slider,
        # playback and animation export. The bar hides itself when the
        # selected layers have no non-spatial axis, so 2D data is unaffected.
        self.frame_context = FrameContext(
            self.viewer, self.get_selected_layers, parent=self
        )
        self.timelapse_bar = TimelapseControlBar(self.frame_context)
        self.timelapse_bar.exportRequested.connect(
            self._on_export_animation_clicked
        )
        self.frame_context.frameChanged.connect(self._on_frame_changed)
        self.frame_context.modeChanged.connect(self._on_frame_mode_changed)
        self.frame_context.axisChanged.connect(self._on_frame_axis_changed)
        self.controls_container.layout().addWidget(self.timelapse_bar)

        # Dynamic buttons to re-open closed dock widgets
        dock_buttons_layout = QHBoxLayout()
        dock_buttons_layout.setContentsMargins(0, 0, 0, 0)
        dock_buttons_layout.setSpacing(5)

        self.show_analysis_button = QPushButton("Show Analysis Tabs")
        self.show_analysis_button.setToolTip(
            "Re-open the Phasor Analysis dock"
        )
        self.show_analysis_button.setVisible(False)
        self.show_analysis_button.clicked.connect(self._show_analysis_dock)
        dock_buttons_layout.addWidget(self.show_analysis_button)

        self.show_histogram_button = QPushButton("Show Histogram")
        self.show_histogram_button.setToolTip("Re-open the Histogram dock")
        self.show_histogram_button.setVisible(False)
        self.show_histogram_button.clicked.connect(self._show_histogram_dock)
        dock_buttons_layout.addWidget(self.show_histogram_button)

        self.show_statistics_button = QPushButton("Show Statistics Table")
        self.show_statistics_button.setToolTip("Re-open the Statistics dock")
        self.show_statistics_button.setVisible(False)
        self.show_statistics_button.clicked.connect(self._show_statistics_dock)
        dock_buttons_layout.addWidget(self.show_statistics_button)

        self._dock_buttons_widget = QWidget()
        self._dock_buttons_widget.setLayout(dock_buttons_layout)
        self._dock_buttons_widget.setVisible(False)
        self.controls_container.layout().addWidget(self._dock_buttons_widget)

        # Timer that polls dock visibility — reliable for both the hide and
        # close-X buttons (the latter destroys the dock without emitting signals).
        self._dock_check_timer = QTimer(self)
        self._dock_check_timer.timeout.connect(self._check_dock_visibility)
        self._dock_check_timer.start(500)

        # Create tab widget
        self.tab_widget = QTabWidget()

        # Create a separate widget for the tabs to allow independent docking.
        # No side or bottom margin, so every pixel of the dock goes to the
        # tabs (see ``_compact_analysis_tab_margins``); only a thin strip on
        # top for the tab bar (see ``_TAB_BAR_TOP_MARGIN``).
        self.analysis_widget = QWidget()
        self.analysis_widget.setLayout(QVBoxLayout())
        self.analysis_widget.layout().setContentsMargins(
            0, self._TAB_BAR_TOP_MARGIN, 0, 0
        )
        self.analysis_widget.layout().addWidget(self.tab_widget)

        # Create a shared histogram container using a QStackedWidget.
        # Page 0 is an empty placeholder; pages 1-3 hold
        # Lifetime / FRET / Components histogram dock widgets.
        self._histogram_stack = QStackedWidget()
        # Empty placeholder page: a HistogramWidget with no data (buttons disabled)
        self._histogram_empty_widget = HistogramWidget()
        self._histogram_stack.addWidget(
            self._histogram_empty_widget
        )  # index 0
        self._histogram_stack.setCurrentIndex(0)

        # Statistics stacked widget (mirrors the histogram stack structure)
        self._statistics_stack = QStackedWidget()
        # Empty placeholder page: a StatisticsDockWidget driven by a dummy HistogramWidget
        self._stats_empty_hist_widget = HistogramWidget()
        self._statistics_empty_widget = StatisticsDockWidget(
            self._stats_empty_hist_widget
        )
        self._statistics_stack.addWidget(
            self._statistics_empty_widget
        )  # index 0
        self._statistics_stack.setCurrentIndex(0)

        # Wrapper for the statistics dock
        self.statistics_container = QWidget()
        self.statistics_container.setLayout(QVBoxLayout())
        self.statistics_container.layout().setContentsMargins(0, 0, 0, 0)
        self._statistics_title_label = QLabel("Statistics")
        self._statistics_title_label.setStyleSheet(
            "font-weight: bold; font-size: 13px; padding: 4px 0px;"
        )
        self._statistics_title_label.setAlignment(Qt.AlignCenter)
        self.statistics_container.layout().addWidget(
            self._statistics_title_label
        )
        self.statistics_container.layout().addWidget(self._statistics_stack)
        self.statistics_container.setMinimumWidth(300)

        # Wrapper so the dock widget gets a nice title
        self.histogram_container = QWidget()
        self.histogram_container.setLayout(QVBoxLayout())
        self.histogram_container.layout().setContentsMargins(0, 0, 0, 0)
        # Dynamic title label that updates based on the active tab
        self._histogram_title_label = QLabel("Histogram")
        self._histogram_title_label.setStyleSheet(
            "font-weight: bold; font-size: 13px; padding: 4px 0px;"
        )
        self._histogram_title_label.setAlignment(Qt.AlignCenter)
        self.histogram_container.layout().addWidget(
            self._histogram_title_label
        )
        self.histogram_container.layout().addWidget(self._histogram_stack)
        # Prevent the histogram from being shrunk below a usable size
        self.histogram_container.setMinimumWidth(350)

        # Add the analysis widget to the viewer with a delay to ensure
        # correct dock ordering. Use owned timers so teardown can cancel them.
        self._analysis_dock_init_timer = QTimer(self)
        self._analysis_dock_init_timer.setSingleShot(True)
        self._analysis_dock_init_timer.timeout.connect(
            self._add_analysis_dock_widget
        )

        self._dock_resize_timer = QTimer(self)
        self._dock_resize_timer.setSingleShot(True)
        self._dock_resize_timer.timeout.connect(self._resize_initial_docks)

        self._analysis_dock_init_timer.start(20)

        # Keep controls at their natural height and expand the canvas to the
        # largest square that fits in the remaining space.
        self._resize_canvas_to_available_space()

        # Add a flag to prevent recursive calls
        self._updating_plot = False
        self._updating_settings = False

        # Debounce timers for expensive operations
        self._layer_selection_timer = QTimer(self)
        self._layer_selection_timer.setSingleShot(True)
        self._layer_selection_timer.setInterval(300)  # 300ms delay
        self._layer_selection_timer.timeout.connect(
            self._process_layer_selection_change
        )

        self._bins_timer = QTimer(self)
        self._bins_timer.setSingleShot(True)
        self._bins_timer.setInterval(500)  # 500ms delay
        self._bins_timer.timeout.connect(self._process_bins_change)

        self._resize_canvas_timer = QTimer(self)
        self._resize_canvas_timer.setSingleShot(True)
        self._resize_canvas_timer.setInterval(0)
        self._resize_canvas_timer.timeout.connect(
            self._resize_canvas_to_available_space
        )

        # Last height limit handed to Qt, and a deferred re-split so the dock
        # heights follow a change to it (see _claim_useful_height).
        self._last_height_limit_state = None
        self._claim_height_timer = QTimer(self)
        self._claim_height_timer.setSingleShot(True)
        self._claim_height_timer.setInterval(0)
        self._claim_height_timer.timeout.connect(self._claim_useful_height)

        # Create Settings tab
        self.settings_tab = QWidget()
        self.settings_tab.setLayout(QVBoxLayout())
        self.settings_tab.setStyleSheet(analysis_section_stylesheet())
        self.tab_widget.addTab(self.settings_tab, "Plot Settings")

        # Import buttons at the top of the Plot Settings tab: a bold label and
        # both buttons on a single borderless row (no section title).
        import_box = QWidget()
        import_box.setLayout(QHBoxLayout())
        import_box.layout().setContentsMargins(0, 0, 0, 0)
        import_box.layout().setSpacing(5)

        import_label = QLabel("Load and Apply Settings from:")
        import_label.setStyleSheet("font-weight: 600;")
        import_box.layout().addWidget(import_label)

        self.import_from_layer_button = QPushButton("Layer")
        import_box.layout().addWidget(self.import_from_layer_button)

        self.import_from_file_button = QPushButton("OME-TIFF File")
        import_box.layout().addWidget(self.import_from_file_button)

        import_box.layout().addStretch(1)

        self._import_settings_box = import_box

        # Build the plotter inputs widget (formerly loaded from a .ui file)
        self.plotter_inputs_widget = self._build_plotter_inputs_widget()
        # Set toggle colors
        for attr in [
            'semi_circle_checkbox',
            'white_background_checkbox',
            'log_scale_checkbox',
        ]:
            getattr(self.plotter_inputs_widget, attr).onColor = QColor(
                "#27ae60"
            )
        self.settings_tab.layout().addWidget(self.plotter_inputs_widget)
        self.setMinimumSize(300, 400)

        # Create other tabs
        self._create_calibration_tab()
        self._create_filter_tab()
        self._create_selection_tab()
        self._create_components_tab()
        self._create_phasor_mapping_tab()
        self._create_fret_tab()
        self._create_parameters_tab()
        self._compact_analysis_tab_margins()

        # Connected last, so it runs after every tab has re-read its own
        # per-harmonic state: an autoupdate must see the new harmonic's
        # components, not the previous one's.
        self.harmonic_spinbox.valueChanged.connect(
            self._on_harmonic_changed_autoupdate
        )

        # Connect napari signals when new layer is inseted or removed
        self.viewer.layers.events.inserted.connect(self.reset_layer_choices)
        self.viewer.layers.events.removed.connect(self.reset_layer_choices)

        # Set contour single-layer defaults before wiring UI signals.
        # Combo-box population can emit callbacks during initialization.
        self._histogram_style = "colormap"
        self._histogram_colormap_name = "jet"
        self._histogram_color = (0.1216, 0.4667, 0.7059)
        self._single_contour_style = "colormap"
        self._single_contour_colormap = "jet"
        self._single_contour_color = (0.1216, 0.4667, 0.7059)
        self._preserve_plot_type_on_restore = False

        # Connect callbacks
        # When primary layer changes, update all tab UIs (but don't run analyses)
        self.image_layers_checkable_combobox.primaryLayerChanged.connect(
            self._on_primary_layer_changed
        )
        # When selection changes, only update the plot
        self.image_layers_checkable_combobox.selectionChanged.connect(
            self._on_selection_changed
        )
        # Update mask UI mode when selection changes (combobox vs button)
        self.image_layers_checkable_combobox.selectionChanged.connect(
            self._update_mask_ui_mode
        )
        # Update all frequency widgets from layer metadata if primary layer changes
        self.image_layers_checkable_combobox.primaryLayerChanged.connect(
            self._sync_frequency_inputs_from_metadata
        )
        # Update mask when mask layer selection changes
        self.mask_layer_combobox.currentTextChanged.connect(
            self._on_mask_layer_changed
        )
        self.plotter_inputs_widget.semi_circle_checkbox.toggled.connect(
            self._on_semi_circle_changed
        )
        self.harmonic_spinbox.valueChanged.connect(self._on_harmonic_changed)
        self.plotter_inputs_widget.plot_type_combobox.currentIndexChanged.connect(
            self._on_plot_type_changed
        )
        self.plotter_inputs_widget.colormap_combobox.currentIndexChanged.connect(
            self._on_colormap_changed
        )
        self.plotter_inputs_widget.number_of_bins_spinbox.valueChanged.connect(
            self._on_bins_changed
        )
        self.plotter_inputs_widget.log_scale_checkbox.toggled.connect(
            self._on_log_scale_changed
        )
        self.plotter_inputs_widget.white_background_checkbox.toggled.connect(
            self._on_white_background_changed
        )
        piw_tick_size = self.plotter_inputs_widget.lifetime_tick_size_spinbox
        piw_tick_size.valueChanged.connect(self._on_lifetime_tick_size_changed)

        self.plotter_inputs_widget.marker_size_spinbox.valueChanged.connect(
            self._on_marker_size_changed
        )
        self.plotter_inputs_widget.marker_color_button.clicked.connect(
            self._on_marker_color_clicked
        )
        marker_transparency_spinbox = (
            self.plotter_inputs_widget.marker_transparency_spinbox
        )
        marker_transparency_spinbox.valueChanged.connect(
            self._on_marker_transparency_changed
        )
        self.plotter_inputs_widget.contour_levels_spinbox.valueChanged.connect(
            self._on_contour_levels_changed
        )
        self.plotter_inputs_widget.contour_linewidth_spinbox.valueChanged.connect(
            self._on_contour_linewidth_changed
        )

        contour_settings_parent = self.plotter_inputs_widget.findChild(
            QWidget, "scrollAreaWidgetContents"
        )
        contour_settings_layout = contour_settings_parent.layout()

        self.plotter_inputs_widget.colormap_combobox.setParent(None)
        self._colormap_row_widget = QWidget()
        self._colormap_row_layout = QHBoxLayout(self._colormap_row_widget)
        self._colormap_row_layout.setContentsMargins(0, 0, 0, 0)
        self._colormap_row_layout.setSpacing(4)
        self._colormap_row_layout.addWidget(
            self.plotter_inputs_widget.colormap_combobox, 1
        )
        self.plotter_inputs_widget.contour_single_color_button = QPushButton()
        combo_h = (
            self.plotter_inputs_widget.colormap_combobox.sizeHint().height()
        )
        self.plotter_inputs_widget.contour_single_color_button.setFixedSize(
            combo_h, combo_h
        )
        self.plotter_inputs_widget.contour_single_color_button.setToolTip(
            "Choose solid contour color"
        )
        self.plotter_inputs_widget.contour_single_color_button.clicked.connect(
            self._on_single_contour_color_clicked
        )
        self.plotter_inputs_widget.contour_single_color_button.setVisible(
            False
        )
        self._colormap_row_layout.addWidget(
            self.plotter_inputs_widget.contour_single_color_button
        )
        self._colormap_row_widget.setMinimumHeight(combo_h)
        self._colormap_row_widget.setMaximumHeight(combo_h)
        contour_settings_layout.addWidget(self._colormap_row_widget, 3, 1)

        contour_row = 3
        widgets_to_shift = []
        for i in range(contour_settings_layout.count()):
            item = contour_settings_layout.itemAt(i)
            widget = item.widget()
            if widget is None:
                continue
            row, col, row_span, col_span = (
                contour_settings_layout.getItemPosition(i)
            )
            if row >= contour_row:
                widgets_to_shift.append((widget, row, col, row_span, col_span))

        # Shift bottom-up to avoid overlap while re-inserting.
        for widget, row, col, row_span, col_span in sorted(
            widgets_to_shift, key=lambda x: x[1], reverse=True
        ):
            contour_settings_layout.removeWidget(widget)
            contour_settings_layout.addWidget(
                widget,
                row + 1,
                col,
                row_span,
                col_span,
            )

        self.plotter_inputs_widget.label_contour_layer_settings = QLabel(
            "Multi-layer contour display:"
        )
        self.plotter_inputs_widget.contour_layer_settings_button = QPushButton(
            "Configure Multi-Layer Display..."
        )
        self.plotter_inputs_widget.contour_layer_settings_button.clicked.connect(
            self._on_contour_layer_settings_clicked
        )
        contour_settings_layout.addWidget(
            self.plotter_inputs_widget.label_contour_layer_settings,
            contour_row,
            0,
        )
        contour_settings_layout.addWidget(
            self.plotter_inputs_widget.contour_layer_settings_button,
            contour_row,
            1,
        )
        self._plotter_settings_layout = contour_settings_layout

        # Phasor center controls
        self.plotter_inputs_widget.label_phasor_center = QLabel(
            "Plot phasor centers:"
        )
        self.plotter_inputs_widget.phasor_center_checkbox = QToggleSwitch()
        self.plotter_inputs_widget.phasor_center_checkbox.setChecked(False)
        self.plotter_inputs_widget.phasor_center_checkbox.onColor = QColor(
            "#27ae60"
        )
        self.plotter_inputs_widget.phasor_center_checkbox.toggled.connect(
            self._on_phasor_center_toggled
        )

        self.plotter_inputs_widget.pc_configure_button = QPushButton(
            "Configure center display..."
        )
        self.plotter_inputs_widget.pc_configure_button.clicked.connect(
            self._on_phasor_center_configure_clicked
        )
        self.plotter_inputs_widget.pc_configure_button.setVisible(False)

        pc_base_row = 20
        contour_settings_layout.addWidget(
            self.plotter_inputs_widget.label_phasor_center,
            pc_base_row,
            0,
        )
        # Container for Toggle and Configure button
        pc_controls_container = QWidget()
        pc_controls_layout = QHBoxLayout(pc_controls_container)
        pc_controls_layout.setContentsMargins(0, 0, 0, 0)
        pc_controls_layout.setSpacing(10)
        pc_controls_layout.addWidget(
            self.plotter_inputs_widget.phasor_center_checkbox
        )
        pc_controls_layout.addWidget(
            self.plotter_inputs_widget.pc_configure_button
        )
        pc_controls_layout.addStretch(1)

        contour_settings_layout.addWidget(
            pc_controls_container,
            pc_base_row,
            1,
        )
        self._pc_controls_container = pc_controls_container

        # Reorganize the flat settings grid into titled section boxes.
        self._organize_plot_settings_sections()

        self.import_from_layer_button.clicked.connect(
            self._import_settings_from_layer
        )
        self.import_from_file_button.clicked.connect(
            self._import_settings_from_file
        )

        # Populate plot type combobox with display names
        self.plotter_inputs_widget.plot_type_combobox.addItems(
            list(self.PLOT_TYPE_DISPLAY_NAMES.values())
        )

        # Populate colormap combobox with swatches.
        self._populate_main_colormap_combobox(
            selected=self._single_contour_colormap,
        )
        self.histogram_colormap = "jet"

        # Initialize attributes
        self.polar_plot_artist_list = []
        self.semi_circle_plot_artist_list = []
        self._contour_collections = []
        self._contour_display_mode = "Merged"
        self._contour_layer_colors = {}
        self._contour_group_assignments = {}
        self._contour_group_colors = {}
        self._contour_group_names = {}
        self._contour_multi_layer_colormap = "jet"
        self._contour_merged_style = "colormap"
        self._contour_merged_color = (0.1216, 0.4667, 0.7059)
        self._contour_layer_styles = {}
        self._contour_group_styles = {}
        self._contour_show_legend = False

        # Phasor center state
        self._phasor_center_enabled = False
        self._phasor_center_method = "mean"
        self._phasor_center_color = (1.0, 0.0, 0.0)
        self._phasor_center_size = 50
        self._phasor_center_alpha = 1
        self._phasor_center_display_mode = "Merged"
        self._phasor_center_layer_colors = {}
        self._phasor_center_group_assignments = {}
        self._phasor_center_group_colors = {}
        self._phasor_center_group_names = {}
        self._phasor_center_artists = []

        # Last set of layers each grouped plot warned about, so a redraw of
        # the same selection does not repeat the notification.
        self._warned_unassigned = {}

        self.toggle_semi_circle = (
            True  # default: semicircle shown (toggle OFF)
        )
        self.colorbar = None
        self.mapping_colorbar = None
        self.mapping_cax = None
        self._colormap = self.canvas_widget.artists[
            'HISTOGRAM2D'
        ].overlay_colormap
        self._histogram_colormap = self.canvas_widget.artists[
            'HISTOGRAM2D'
        ].histogram_colormap

        # Start with the histogram2d plot type
        self.plot_type = 'HISTOGRAM2D'
        self._current_plot_type = 'HISTOGRAM2D'

        # Initialize the dynamic UI elements
        self._on_plot_type_changed()
        self._update_contour_controls_visibility()
        self._update_scatter_colormap()

        # Connect only the initial active artist
        self._connect_active_artist_signals()
        self._connect_selector_signals()
        self.canvas_widget.show_color_overlay_signal.connect(
            self._enforce_axes_aspect
        )

        # Set the initial plot
        self._redefine_axes_limits()
        self._update_plot_bg_color()

        # Populate labels layer combobox
        self.reset_layer_choices()

        # Connect tab change signal
        self.tab_widget.currentChanged.connect(self._on_tab_changed)
        self._set_selection_visibility(False)

        # Phasor center statistics widget
        self._phasor_center_stats_widget = PhasorCenterStatisticsWidget()
        self._phasor_center_stats_page_idx = self._statistics_stack.addWidget(
            self._phasor_center_stats_widget
        )
        self._phasor_center_stats_widget.export_csv_button.clicked.connect(
            self._export_phasor_center_statistics
        )

        # Per-layer statistics of the Selection tab's cursors, clusters
        # and manual classes.
        self.selection_statistics_widget = SelectionStatisticsWidget()
        self._selection_stats_page_idx = self._statistics_stack.addWidget(
            self.selection_statistics_widget
        )

        # Initialize phasor center UI visibility
        self._update_phasor_center_controls_visibility()

    def _compact_analysis_tab_margins(self):
        """Trim the stacked layout margins around the analysis tab pages.

        Each tab page gets its top-level layout margins from the platform
        style (20 px left/right and bottom on macOS), and those stack with the
        margins of the dock's own wrapper widget and of any container the tab
        puts around its scroll area. Together they ate well over 100 px of the
        dock's height and width, so tabs scrolled while the dock still had
        room to show everything. Replace them with one small uniform margin so
        the tab content uses the full height available.
        """
        margin = self._TAB_PAGE_MARGIN
        for index in range(self.tab_widget.count()):
            page = self.tab_widget.widget(index)
            layout = page.layout() if page is not None else None
            if layout is not None:
                layout.setContentsMargins(margin, margin, margin, margin)

    def _restore_expanding_dock_policies(self):
        """Re-assert vertical growth on the widgets napari puts in docks.

        ``QtViewerDockWidget`` (napari >= 0.9) overwrites the vertical size
        policy of every widget handed to ``add_dock_widget`` with
        ``QSizePolicy.Maximum``. That policy has no *grow* flag, so Qt caps
        the dock at the widget's size hint: the plotter and the analysis
        tabs froze at their initial height and neither the window nor the
        dock separators could make them any taller. Setting the policy back
        to ``Expanding`` lets them use the height the viewer gives them.
        Cheap and idempotent - ``setSizePolicy`` is a no-op when unchanged -
        so it is safe to call again whenever a dock is re-added.
        """
        for widget in (
            self,
            getattr(self, 'analysis_widget', None),
            getattr(self, 'histogram_container', None),
            getattr(self, 'statistics_container', None),
        ):
            if widget is None:
                continue
            with contextlib.suppress(RuntimeError):
                widget.setSizePolicy(
                    QSizePolicy.Preferred, QSizePolicy.Expanding
                )

    def _title_bar_overlap(self):
        """Return how far the hosting dock's title bar reaches into content.

        ``QDockWidget`` lays the content out below the title bar's *size
        hint*, but napari's title bar reports a hard-coded 20 px while
        rendering as tall as its buttons and margins need. The difference is
        painted over the top of the content, so it is the strip that has to
        be kept clear. Returns 0 when the plotter is not docked (a floating
        or bare widget has no bar over it).
        """
        dock = self._find_plotter_dock()
        if dock is None:
            return 0
        title_bar = dock.titleBarWidget()
        if title_bar is None:
            return 0
        try:
            hinted = title_bar.sizeHint().height()
            actual = title_bar.height()
        except RuntimeError:
            return self._TITLE_BAR_OVERLAP_FALLBACK
        if hinted <= 0 or actual <= 0:
            return self._TITLE_BAR_OVERLAP_FALLBACK
        return max(0, actual - hinted)

    def _reserve_title_bar_overlap(self):
        """Keep the dock's title bar from covering the top of the toolbar.

        Idempotent, and re-applied whenever the dock state is refreshed: the
        overlap changes when the panel floats, is re-docked, or the theme
        changes the title bar's button metrics.
        """
        layout = self.layout()
        if layout is None:
            return
        overlap = self._title_bar_overlap()
        margins = layout.contentsMargins()
        if margins.top() != overlap:
            layout.setContentsMargins(
                margins.left(), overlap, margins.right(), margins.bottom()
            )

    def _add_analysis_dock_widget(self):
        """Add the analysis widget and histogram container to the viewer.

        The analysis tabs dock in the right area, stacked below the plotter,
        so the left (layer list) and right (plotter/analysis) columns run the
        full height of the viewer. The histogram and statistics share the
        bottom area, which is confined to the central column between them.
        """
        if (
            hasattr(self.viewer, 'window')
            and self.viewer.window is not None
            and hasattr(self.viewer.window, '_qt_window')
        ):
            self._assign_bottom_corners_to_side_docks()

            self._analysis_dock = self.viewer.window.add_dock_widget(
                self.analysis_widget,
                name="Phasor Analysis",
                area="right",
            )
            self._split_analysis_below_plotter()

            # Histogram and statistics share the bottom (central) column.
            self._histogram_dock = self.viewer.window.add_dock_widget(
                self.histogram_container,
                name="Histogram",
                area="bottom",
            )

            self._statistics_dock = self.viewer.window.add_dock_widget(
                self.statistics_container,
                name="Statistics",
                area="bottom",
            )
            self._docks_initialized = True

            self._restore_expanding_dock_policies()
            self._reserve_title_bar_overlap()
            self._enforce_bottom_dock_layout()

            # Defer resizeDocks so it runs after Qt has applied the splits.
            self._dock_resize_timer.start(200)

    def _assign_bottom_corners_to_side_docks(self):
        """Let the left/right dock areas own the bottom corners.

        By default the bottom dock area spans the full window width, so a
        bottom-docked histogram sits under the layer list. Handing the bottom
        corners to the left and right dock areas keeps the layer list (left)
        and plotter/analysis (right) columns full height and confines the
        bottom area to the central column.
        """
        with contextlib.suppress(AttributeError, RuntimeError):
            qt_window = self.viewer.window._qt_window
            # Remember the viewer's original corner ownership once, so it can
            # be restored when this widget closes (the change is viewer-wide).
            if not hasattr(self, '_original_bottom_corners'):
                self._original_bottom_corners = {
                    Qt.BottomLeftCorner: qt_window.corner(Qt.BottomLeftCorner),
                    Qt.BottomRightCorner: qt_window.corner(
                        Qt.BottomRightCorner
                    ),
                }
            qt_window.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)
            qt_window.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)

    def _restore_bottom_corners(self):
        """Restore the viewer's original bottom-corner ownership.

        Undoes :meth:`_assign_bottom_corners_to_side_docks` so closing this
        widget does not leave the (viewer-wide) corner reassignment in place.
        """
        corners = getattr(self, '_original_bottom_corners', None)
        if not corners:
            return
        with contextlib.suppress(AttributeError, RuntimeError):
            qt_window = self.viewer.window._qt_window
            for corner, area in corners.items():
                qt_window.setCorner(corner, area)

    def _find_plotter_dock(self):
        """Return the QDockWidget that hosts this plotter, or ``None``."""
        widget = self
        while widget is not None:
            parent = widget.parent()
            if isinstance(parent, QDockWidget):
                return parent
            widget = parent
        return None

    def _track_plotter_dock(self):
        """Remember the hosting dock, so its removal can be recognised.

        Returns the dock currently hosting this widget (``None`` when it is
        not docked). ``_plotter_dock_ref`` keeps the *last* dock seen, which
        is what tells :meth:`changeEvent` that a widget which is suddenly
        unparented used to be docked.
        """
        dock = self._find_plotter_dock()
        if dock is not None:
            self._plotter_dock_ref = dock
        return dock

    def changeEvent(self, event):
        """Close this widget when napari removes it from its dock.

        Every destructive path — the dock's 'close X' button (napari wires
        it to ``destroyOnClose``) and any direct
        ``window.remove_dock_widget`` call — reparents this widget out of
        its dock, so a ``ParentChange`` with no dock left above us means the
        plotter is being closed and its companion docks should go with it.

        The dock's *hide* button is deliberately not covered: napari wires
        that to ``QDockWidget.close()``, which only hides the panel (it stays
        re-openable, with its state, from the Plugins menu), so treating it
        as a close would throw the user's cursors and settings away.
        """
        if event.type() == QEvent.ParentChange:
            docked = self._track_plotter_dock()
            if (
                docked is None
                and self._plotter_dock_ref is not None
                and not self._is_closing
            ):
                self.close()
            elif docked is not None:
                # Newly docked: reserve the strip the title bar draws over
                # straight away rather than waiting for the visibility poll.
                self._reserve_title_bar_overlap()
        super().changeEvent(event)

    def _split_analysis_below_plotter(self):
        """Stack the analysis dock directly beneath the plotter dock."""
        plotter_dock = self._find_plotter_dock()
        if plotter_dock is None or not hasattr(self, '_analysis_dock'):
            return
        with contextlib.suppress(AttributeError, RuntimeError):
            qt_window = self.viewer.window._qt_window
            qt_window.splitDockWidget(
                plotter_dock,
                self._analysis_dock,
                Qt.Vertical,
            )

    def _resize_initial_docks(self):
        """Resize docks after delayed split has been applied."""
        if not getattr(self, '_docks_initialized', False):
            return
        with contextlib.suppress(AttributeError, RuntimeError):
            qt_window = self.viewer.window._qt_window
            # Width of the right column (plotter/analysis).
            qt_window.resizeDocks(
                [self._analysis_dock],
                [600],
                Qt.Horizontal,
            )
            # Give the analysis tabs a taller default height so their controls
            # are visible without scrolling. The plotter and analysis docks
            # share the right column's vertical split.
            plotter_dock = self._find_plotter_dock()
            if plotter_dock is not None:
                qt_window.resizeDocks(
                    [plotter_dock, self._analysis_dock],
                    [500, 400],
                    Qt.Vertical,
                )
            # Height of the bottom (central) histogram/statistics area.
            # Request 1 px so Qt clamps it to the dock's minimum height,
            # keeping the histogram as short as allowed by default.
            qt_window.resizeDocks(
                [self._histogram_dock],
                [1],
                Qt.Vertical,
            )

    def _tabify_histogram_and_statistics_docks(self):
        """Tabify the histogram and statistics docks in the bottom area."""
        if not hasattr(self, '_histogram_dock') or not hasattr(
            self, '_statistics_dock'
        ):
            return
        with contextlib.suppress(AttributeError, RuntimeError):
            qt_window = self.viewer.window._qt_window
            qt_window.tabifyDockWidget(
                self._histogram_dock,
                self._statistics_dock,
            )
            self._histogram_dock.raise_()

    def _enforce_bottom_dock_layout(self):
        """Tabify histogram/statistics in the bottom (central) column.

        The analysis dock lives in the right area, so the bottom area only
        needs the histogram and statistics tabified together.
        """
        if not all(
            hasattr(self, name)
            for name in ('_histogram_dock', '_statistics_dock')
        ):
            return
        self._tabify_histogram_and_statistics_docks()

    def eventFilter(self, obj, event):
        """Recompute canvas size when relevant containers resize/show."""
        watched = {
            getattr(self, 'canvas_container', None),
            getattr(self, 'controls_container', None),
        }
        if obj in watched and event.type() in {QEvent.Resize, QEvent.Show}:
            self._resize_canvas_timer.start()
        elif obj is getattr(
            self, 'mask_summary_button', None
        ) and event.type() in {QEvent.Resize, QEvent.Show}:
            # Refit on show too: the first summary is set before the row has
            # been laid out, when the button has no meaningful width yet.
            self._elide_mask_summary()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        """Keep canvas tightly fitted to available space on widget resize."""
        super().resizeEvent(event)
        self._resize_canvas_to_available_space()

    def _get_canvas_target_ratio(self):
        """Return desired canvas width/height ratio from current axes limits."""
        if not hasattr(self, 'canvas_widget') or self.canvas_widget is None:
            return 1.0

        try:
            x0, x1 = self.canvas_widget.axes.get_xlim()
            y0, y1 = self.canvas_widget.axes.get_ylim()
            x_span = abs(float(x1) - float(x0))
            y_span = abs(float(y1) - float(y0))
            if x_span > 0 and y_span > 0:
                return max(0.1, min(10.0, x_span / y_span))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass

        # Fallbacks matching the default limits for semicircle/full-circle views.
        return 1.5 if self.toggle_semi_circle else 1.0

    def _resize_canvas_to_available_space(self):
        """Resize canvas to the largest rectangle fitting the top container."""
        if not hasattr(self, 'canvas_container') or not hasattr(
            self, 'canvas_widget'
        ):
            return
        available_w = self.canvas_container.width()
        available_h = self.canvas_container.height()
        if available_w <= 0 or available_h <= 0:
            return

        ratio = self._get_canvas_target_ratio()
        target_w, target_h = self._canvas_size_for_ratio(
            ratio, available_w, available_h
        )

        target_w = max(int(round(target_w)), 1)
        target_h = max(int(round(target_h)), 1)

        if (
            self.canvas_widget.width() != target_w
            or self.canvas_widget.height() != target_h
        ):
            self.canvas_widget.setFixedSize(target_w, target_h)

        self._update_text_sizes_for_canvas(min(target_w, target_h))
        self._update_useful_height_limit(available_w)

    def _spare_height_can_be_reused(self):
        """Return whether another dock can take the height we cannot use.

        Only the analysis tabs stacked under a docked plotter can absorb it.
        When the plotter floats, or the tabs are closed or moved elsewhere,
        keep the widget free to grow so its window stays resizable.
        """
        analysis_dock = getattr(self, '_analysis_dock', None)
        plotter_dock = self._find_plotter_dock()
        if analysis_dock is None or plotter_dock is None:
            return False
        try:
            if plotter_dock.isFloating() or analysis_dock.isFloating():
                return False
            # ``isHidden`` rather than ``isVisible``: it is true only when
            # the dock itself was closed, not merely because the viewer
            # window has not been shown yet (as in tests).
            if analysis_dock.isHidden():
                return False
            qt_window = self.viewer.window._qt_window
            area = qt_window.dockWidgetArea(plotter_dock)
            return area == qt_window.dockWidgetArea(
                analysis_dock
            ) and area in (
                Qt.LeftDockWidgetArea,
                Qt.RightDockWidgetArea,
            )
        except (AttributeError, RuntimeError):
            return False

    def _update_useful_height_limit(self, available_w):
        """Cap our height at the tallest the plot can actually use.

        The canvas keeps the plot's aspect ratio, so once it is as wide as
        the panel allows, extra height cannot make the plot any bigger - it
        only adds a blank band. Reporting the useful height as our maximum
        hands that space to the analysis tabs below instead. The limit
        tracks the width, so widening the panel immediately allows a taller
        plot again.
        """
        if not self._spare_height_can_be_reused():
            self._last_height_limit_state = None
            if self.maximumHeight() != self._NO_HEIGHT_LIMIT:
                self.setMaximumHeight(self._NO_HEIGHT_LIMIT)
            return

        _natural_w, natural_h = self._canvas_size_for_ratio(
            self._get_canvas_target_ratio(),
            available_w,
            self._UNBOUNDED_HEIGHT,
        )
        margins = self.layout().contentsMargins()
        chrome = (
            self.controls_container.sizeHint().height()
            + max(self.layout().spacing(), 0)
            + margins.top()
            + margins.bottom()
        )
        limit = max(int(round(natural_h)) + chrome, self.minimumHeight())
        if self.maximumHeight() != limit:
            self.setMaximumHeight(limit)

        # The limit depends only on the panel width and the plot's aspect
        # ratio, never on the height we happen to have. So a change to it -
        # a resized column, a semicircle/full-plot switch, a zoom - is the
        # one moment the plot may be entitled to more height than it has.
        # Claim it then, and only then, so a separator the user dragged
        # themselves is never pushed back.
        if limit != self._last_height_limit_state:
            self._last_height_limit_state = limit
            self._claim_height_timer.start()

    def _claim_useful_height(self):
        """Take the height the plot can use, leaving the rest to the tabs.

        Called when the useful height changed - a resized column, a
        semicircle/full-plot switch, a zoom. The plot may now be entitled to
        more height than the current split gives it, and Qt will not grow a
        dock on its own. The maximum set by
        :meth:`_update_useful_height_limit` keeps it from taking more.
        """
        if not self._spare_height_can_be_reused():
            return
        plotter_dock = self._find_plotter_dock()
        with contextlib.suppress(AttributeError, RuntimeError):
            # Height the dock needs to give the widget its full limit.
            dock_chrome = max(plotter_dock.height() - self.height(), 0)
            wanted = self.maximumHeight() + dock_chrome
            if wanted <= plotter_dock.height():
                return  # Already as tall as the plot can use.
            shared = plotter_dock.height() + self._analysis_dock.height()
            self.viewer.window._qt_window.resizeDocks(
                [plotter_dock, self._analysis_dock],
                [wanted, max(shared - wanted, 1)],
                Qt.Vertical,
            )

    def _canvas_size_for_ratio(self, ratio, available_w, available_h):
        """Return the (width, height) for the canvas widget.

        ``ratio`` is the axes data aspect (width / height). The canvas widget
        wraps the matplotlib figure - which also carries the axis labels and
        the colorbar - plus the toolbar. Sizing the canvas to the raw data
        aspect ignores that the horizontal overhead (y-label + colorbar) is
        much larger than the vertical overhead (x-label). For the full
        (square) plot that left wide empty bands above and below the axes.

        Instead, size the canvas so the aspect-locked axes fills the tight
        dimension and the figure wraps it, accounting for the pixel overhead
        around the axes. ``h_over`` (y-label + colorbar) is measured live - it
        is reliable because the plot is horizontally constrained. ``v_over``
        (x-label band) is estimated from the plot height, avoiding the
        inflated value measured when the axes is centered in an over-tall
        figure. Falls back to a plain aspect-fit before the figure is drawn.
        """

        def _fit(r):
            if available_w / available_h >= r:
                th = available_h
                tw = th * r
            else:
                tw = available_w
                th = tw / r
            return tw, th

        try:
            canvas = self.canvas_widget.canvas
            fig_w = float(canvas.width())
            fig_h = float(canvas.height())
            if fig_w <= 0 or fig_h <= 0:
                return _fit(ratio)

            # Widget chrome (figure border + toolbar), stable and measured live.
            border_w = max(float(self.canvas_widget.width()) - fig_w, 0)
            toolbar_h = max(float(self.canvas_widget.height()) - fig_h, 0)
            # Overhead the figure reserves around the axes for labels and the
            # colorbar. These are treated as constants rather than measured
            # from the current draw: an aspect-locked axes that is limited by
            # one dimension gets *inflated* margins on the other, so feeding
            # the live margin back into the size would spiral the plot smaller
            # each pass. Values are the minimal (non-inflated) pixel bands
            # observed for the y-label + colorbar (horizontal) and the x-label
            # (vertical).
            h_over = self._CANVAS_H_OVERHEAD
            v_over = self._CANVAS_V_OVERHEAD

            # Largest axes height fitting both dims while preserving aspect.
            axes_h_target = min(
                (available_w - border_w - h_over) / ratio,
                available_h - toolbar_h - v_over,
            )
            if axes_h_target <= 0:
                return _fit(ratio)

            axes_w_target = axes_h_target * ratio
            target_w = min(axes_w_target + h_over + border_w, available_w)
            target_h = min(axes_h_target + v_over + toolbar_h, available_h)
            return target_w, target_h
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return _fit(ratio)

    @staticmethod
    def _compute_font_size(side):
        """Return a font size scaled linearly with canvas side length.

        The mapping is anchored so that a 300 px canvas → 7 pt and an
        800 px canvas → 14 pt, clamped to [6, 18].
        """
        fs = 7.0 + (side - 300) * (14.0 - 7.0) / (800.0 - 300.0)
        return max(6.0, min(18.0, fs))

    def _update_text_sizes_for_canvas(self, side):
        """Update all matplotlib text sizes proportionally to canvas *side* (px).

        Covers: axis labels, axis tick labels, semicircle lifetime tick labels,
        and colorbar label + tick labels.
        """
        if not hasattr(self, 'canvas_widget'):
            return

        fs = self._compute_font_size(side)

        # --- Axis labels & tick labels ---
        for artist_name in ('SCATTER', 'HISTOGRAM2D'):
            artist = self.canvas_widget.artists.get(artist_name)
            if artist is None:
                continue
            ax = artist.ax
            ax.xaxis.label.set_size(fs)
            ax.yaxis.label.set_size(fs)
            ax.tick_params(axis='both', which='both', labelsize=fs)

        # --- Semicircle lifetime tick labels ---
        tick_scale = self._lifetime_tick_size()
        for artist in getattr(self, 'semi_circle_plot_artist_list', []):
            if hasattr(artist, 'set_fontsize'):
                artist.set_fontsize(fs * 0.75 * tick_scale)

        # --- Colorbar label & tick labels ---
        if getattr(self, 'colorbar', None) is not None:
            self.colorbar.ax.yaxis.label.set_size(fs)
            self.colorbar.ax.tick_params(axis='y', which='both', labelsize=fs)
            for tick_label in self.colorbar.ax.get_yticklabels():
                tick_label.set_fontsize(fs)

        if getattr(self, 'mapping_colorbar', None) is not None:
            self.mapping_colorbar.ax.yaxis.label.set_size(fs)
            self.mapping_colorbar.ax.tick_params(
                axis='y', which='both', labelsize=fs
            )
            for tick_label in self.mapping_colorbar.ax.get_yticklabels():
                tick_label.set_fontsize(fs)

        self.canvas_widget.figure.canvas.draw_idle()

    def get_selected_layer_names(self):
        """Get the names of all selected (checked) layers.

        Returns
        -------
        list of str
            List of checked layer names.
        """
        return self.image_layers_checkable_combobox.checkedItems()

    def get_primary_layer_name(self):
        """Get the name of the primary selected layer.

        The primary layer is used for metadata operations and analysis.
        This is determined by the CheckableComboBox's primary layer tracking.

        Returns
        -------
        str
            Name of the primary selected layer, or empty string if none.
        """
        return self.image_layers_checkable_combobox.getPrimaryLayer()

    def get_selected_layers(self):
        """Get all selected layer objects.

        Returns
        -------
        list of napari.layers.Image
            List of selected Image layer objects.
        """
        selected_names = self.get_selected_layer_names()
        return [
            self.viewer.layers[name]
            for name in selected_names
            if name in self.viewer.layers
        ]

    def get_primary_layer(self):
        """Get the primary (first) selected layer object.

        Returns
        -------
        napari.layers.Image or None
            The primary selected layer, or None if none selected.
        """
        primary_name = self.get_primary_layer_name()
        if primary_name and primary_name in self.viewer.layers:
            return self.viewer.layers[primary_name]
        return None

    # Backward compatibility property
    @property
    def image_layer_with_phasor_features_combobox(self):
        """Backward compatibility property.

        Returns a wrapper object that provides currentText() for
        compatibility with code that still uses the old combobox API.
        """
        return _ListWidgetCompatWrapper(self)

    # ------------------------------------------------------------------
    # Analysis settings (see ``_settings_store``)
    # ------------------------------------------------------------------

    def layer_settings(self, layer):
        """Return *layer*'s settings with its unsaved edits applied.

        This is what the tabs restore their widgets from, so edits made while
        a layer was primary come back when it is primary again. Read-only:
        edits go through :meth:`stage_setting` or the settings store.
        """
        return self.settings_store.effective(layer)

    def stage_setting(self, key, value, layer=None):
        """Keep *value* as an unsaved edit of *key* on the primary layer.

        Nothing reaches the metadata until the analysis owning *key* runs
        and commits it with :meth:`commit_analysis_settings`.
        """
        layer = self.get_primary_layer() if layer is None else layer
        if layer is not None:
            self.settings_store.set_draft(layer, key, value)

    def commit_analysis_settings(self, values, layers=None, merge=None):
        """Store an analysis' *values* in every layer it ran on.

        Parameters
        ----------
        values : dict
            Top-level settings keys and the values to store.
        layers : list of napari.layers.Image, optional
            Layers the analysis ran on; defaults to the selected layers.
        merge : dict, optional
            Per-key ``rule(old, new)`` keeping parts of the stored value
            (entries of harmonics the run did not use).
        """
        layers = self.get_selected_layers() if layers is None else layers
        layers = [layer for layer in layers if layer is not None]
        if layers:
            self.settings_store.commit(layers, values, merge)

    def pending_settings_values(self, group, layer=None):
        """Return the *group* settings a run would store, from the primary."""
        layer = self.get_primary_layer() if layer is None else layer
        if layer is None:
            return {}
        settings = self.layer_settings(layer)
        return {
            key: settings[key]
            for key in ANALYSIS_SETTINGS_KEYS[group]
            if key in settings
        }

    @staticmethod
    def _as_frequency(value):
        """Return *value* as a valid frequency (MHz), or ``None``."""
        try:
            frequency = float(value)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(frequency) or frequency <= 0:
            return None
        return frequency

    def layer_frequency(self, layer, entered):
        """Return the frequency (MHz) *layer* is analysed with.

        The primary layer uses the *entered* frequency (the one shown in the
        tabs). Any other layer keeps the frequency stored with it, since it
        describes how that layer was acquired, and only falls back to the
        entered one when it has none.
        """
        entered = self._as_frequency(entered)
        if layer is self.get_primary_layer() and entered is not None:
            return entered
        stored = self._as_frequency(
            self.settings_store.committed(layer).get('frequency')
        )
        return stored if stored is not None else entered

    def commit_frequency(self, layers, entered):
        """Store the frequencies a frequency-dependent run used.

        The primary layer stores the *entered* frequency, and so does every
        layer that had none; a frequency already stored with another layer
        is kept (it was analysed with it, see :meth:`layer_frequency`).
        """
        entered = self._as_frequency(entered)
        if entered is None:
            return
        primary = self.get_primary_layer()
        for layer in layers:
            stored = self._as_frequency(
                self.settings_store.committed(layer).get('frequency')
            )
            if layer is primary or stored is None:
                update_frequency_in_metadata(layer, entered)
        self.settings_store.discard_drafts(layers, ['frequency'])

    def frequency_note_messages(self, entered, layers=None):
        """Return cautions about the frequencies of the selected layers.

        Names the non-primary layers whose stored frequency differs from the
        *entered* one (each is analysed with its own) and those without a
        frequency (they will store the entered one).
        """
        entered = self._as_frequency(entered)
        if entered is None:
            return []
        primary = self.get_primary_layer()
        layers = self.get_selected_layers() if layers is None else layers
        differing, missing = [], []
        for layer in layers:
            if layer is primary:
                continue
            stored = self._as_frequency(
                self.settings_store.committed(layer).get('frequency')
            )
            if stored is None:
                missing.append(layer.name)
            elif not settings_equal(stored, entered):
                differing.append(f"{layer.name} ({stored:g} MHz)")
        messages = []
        if differing:
            messages.append(
                f"The frequency stored in {format_layer_list(differing)} "
                f"differs from {entered:g} MHz; each layer is analysed with "
                "its own frequency."
            )
        if missing:
            messages.append(
                f"No frequency is stored in {format_layer_list(missing)}; "
                f"{entered:g} MHz will be stored with them."
            )
        return messages

    def _refresh_settings_notes(self):
        """Update the notes about the layers' frequencies, per tab."""
        if getattr(self, '_is_closing', False) or getattr(
            self, '_refreshing_settings_notes', False
        ):
            return
        self._refreshing_settings_notes = True
        try:
            for tab_name in (
                'calibration_tab',
                'phasor_mapping_tab',
                'fret_tab',
            ):
                tab = getattr(self, tab_name, None)
                refresh = getattr(tab, '_refresh_settings_note', None)
                if refresh is not None:
                    with contextlib.suppress(RuntimeError):
                        refresh()
        finally:
            self._refreshing_settings_notes = False

    def _get_default_plot_settings(self):
        """Get default settings dictionary for plot parameters."""

        default_harmonic = 1
        layer_name = (
            self.image_layer_with_phasor_features_combobox.currentText()
        )
        if layer_name:
            try:
                layer_metadata = self.viewer.layers[layer_name].metadata
                if "harmonics" in layer_metadata:
                    harmonics = layer_metadata["harmonics"]
                    if harmonics is not None:
                        default_harmonic = int(np.min(harmonics))
            except (KeyError, AttributeError, ValueError):
                pass

        return {
            'harmonic': default_harmonic,
            'semi_circle': self.toggle_semi_circle,
            'lifetime_tick_size': 1.0,
            'white_background': self.white_background,
            'plot_type': self.plot_type,
            'colormap': self.histogram_colormap,
            'histogram_style': self._histogram_style,
            'histogram_color': self._histogram_color,
            'number_of_bins': self.histogram_bins,
            'log_scale': self.histogram_log_scale,
            'marker_size': 50,
            'marker_alpha': 0.5,
            'marker_color': '#1f77b4',
            'contour_levels': 7,
            'contour_linewidth': 1.5,
            'contour_display_mode': "Merged",
            'contour_layer_colors': {},
            'contour_group_assignments': {},
            'contour_group_colors': {},
            'contour_group_names': {},
            'contour_multi_layer_colormap': self.histogram_colormap,
            'contour_merged_style': 'colormap',
            'contour_merged_color': (0.1216, 0.4667, 0.7059),
            'contour_layer_styles': {},
            'contour_group_styles': {},
            'contour_show_legend': False,
            'contour_single_style': 'colormap',
            'contour_single_colormap': self.histogram_colormap,
            'contour_single_color': (0.1216, 0.4667, 0.7059),
            'phasor_center_enabled': False,
            'phasor_center_method': 'mean',
            'phasor_center_color': (1.0, 0.0, 0.0),
            'phasor_center_size': 50,
            'phasor_center_alpha': 1,
            'phasor_center_display_mode': 'Merged',
            'phasor_center_layer_colors': {},
            'phasor_center_group_assignments': {},
            'phasor_center_group_colors': {},
            'phasor_center_group_names': {},
            'timelapse_mode': FRAME_MODE_POOLED,
            'timelapse_axis': 0,
        }

    def _current_plot_settings(self):
        """Return the plot settings shown right now, keyed like the metadata."""
        piw = self.plotter_inputs_widget
        current = {
            'harmonic': self.harmonic,
            'semi_circle': self.toggle_semi_circle,
            'lifetime_tick_size': piw.lifetime_tick_size_spinbox.value(),
            'white_background': self.white_background,
            'plot_type': self.plot_type,
            'colormap': self._histogram_colormap_name,
            'histogram_style': self._histogram_style,
            'histogram_color': self._histogram_color,
            'number_of_bins': self.histogram_bins,
            'log_scale': self.histogram_log_scale,
            'marker_size': piw.marker_size_spinbox.value(),
            'marker_alpha': 1.0 - piw.marker_transparency_spinbox.value(),
            'marker_color': getattr(self, '_marker_color', '#1f77b4'),
            'contour_levels': piw.contour_levels_spinbox.value(),
            'contour_linewidth': piw.contour_linewidth_spinbox.value(),
            'contour_single_style': self._single_contour_style,
            'contour_single_colormap': self._single_contour_colormap,
            'contour_single_color': self._single_contour_color,
            'timelapse_mode': self.frame_context.mode,
            'timelapse_axis': self.frame_context.axis,
        }
        for key in ANALYSIS_SETTINGS_KEYS['settings_tab']:
            if key not in current:
                current[key] = getattr(self, f'_{key}', None)
        return current

    def _fill_missing_plot_settings(self, layers):
        """Store the plot settings shown in *layers* that have none stored.

        Plotting a layer is the plot's "run", so a layer plotted without
        stored plot settings gets the ones it was plotted with. Stored values
        are never replaced here -- only a change of a plot setting does that.
        """
        current = None
        for layer in layers:
            settings = layer.metadata.setdefault('settings', {})
            missing = [
                key
                for key in ANALYSIS_SETTINGS_KEYS['settings_tab']
                if key not in settings
            ]
            if not missing:
                continue
            if current is None:
                current = self._current_plot_settings()
            for key in missing:
                settings[key] = copy.deepcopy(current[key])

    def _initialize_plot_settings_in_metadata(self, layer):
        """Store the shown plot settings in *layer* where it has none."""
        self._fill_missing_plot_settings([layer])

    def _update_setting_in_metadata(self, key, value):
        """Store a changed plot setting in every selected layer.

        The plot redraws every selected layer as soon as a setting changes,
        so the change is committed to all of them right away.
        """
        if self._updating_settings:
            return
        self.commit_analysis_settings({key: value})

    def _restore_stored_mask(self, image_layer):
        """Assign *image_layer*'s stored mask to a mask layer and return it.

        Reuses the Labels/Shapes layer that matches the stored mask, else
        creates one (the stored shapes when the mask came from a Shapes
        layer, else its pixels). The layer's own invert flag and label
        selection are re-applied, not the controls' reset defaults. Returns
        ``None`` when the layer has no stored mask.
        """
        if 'mask' not in image_layer.metadata:
            return None
        layer_name = image_layer.name
        matching_mask_layer_name = None
        for mask_l in self.viewer.layers:
            if not isinstance(mask_l, (Labels, Shapes)):
                continue
            if isinstance(mask_l, Shapes):
                mask_data = mask_l.to_labels(
                    labels_shape=image_layer.data.shape
                )
            else:
                mask_data = mask_l.data
            if np.array_equal(mask_data, image_layer.metadata['mask']):
                matching_mask_layer_name = mask_l.name
                break
        if matching_mask_layer_name is None:
            matching_mask_layer_name = f"Restored Mask: {layer_name}"
            shapes = image_layer.metadata.get('mask_shapes')
            if shapes:
                self.viewer.add_shapes(
                    list(shapes['data']),
                    shape_type=list(shapes['shape_type']),
                    name=matching_mask_layer_name,
                    scale=image_layer.scale,
                    units=image_layer.units,
                )
            else:
                self.viewer.add_labels(
                    image_layer.metadata['mask'],
                    name=matching_mask_layer_name,
                    scale=image_layer.scale,
                    units=image_layer.units,
                )
            # Added while the layer choices are reset (a file opened with a
            # stored mask), so not listed yet.
            if self.mask_layer_combobox.findText(matching_mask_layer_name) < 0:
                self.mask_layer_combobox.addItem(matching_mask_layer_name)
        self._mask_assignments[layer_name] = matching_mask_layer_name
        self._mask_invert_assignments[layer_name] = bool(
            image_layer.metadata.get('mask_invert', False)
        )
        self._mask_label_assignments[layer_name] = image_layer.metadata.get(
            'mask_labels'
        )
        return matching_mask_layer_name

    def _restore_plot_settings_from_metadata(self):
        """Restore all settings from the current layer's metadata."""
        layer_name = (
            self.image_layer_with_phasor_features_combobox.currentText()
        )
        if not layer_name:
            return

        image_layer = self.viewer.layers[layer_name]

        self._updating_settings = True
        try:
            # Every selected layer with a stored mask gets its mask layer
            # and assignments back, not just the primary one.
            for selected_layer in self.get_selected_layers():
                if selected_layer is not image_layer:
                    self._restore_stored_mask(selected_layer)
            if 'mask' in image_layer.metadata:
                matching_mask_layer_name = self._restore_stored_mask(
                    image_layer
                )
                invert = self._mask_invert_assignments[layer_name]
                self.mask_invert_checkbox.blockSignals(True)
                self.mask_invert_checkbox.setChecked(invert)
                self.mask_invert_checkbox.blockSignals(False)
                # With several layers selected each keeps its own mask,
                # invert and labels; the editor change must not re-apply the
                # primary layer's mask (with the checkbox's stale invert) to
                # all of them.
                multi_selection = len(self.get_selected_layer_names()) > 1
                self.mask_layer_combobox.blockSignals(multi_selection)
                try:
                    self.mask_layer_combobox.setCurrentText(
                        matching_mask_layer_name
                    )
                finally:
                    self.mask_layer_combobox.blockSignals(False)

            # Keys the layer has no value for show their defaults.
            settings = {
                **self._get_default_plot_settings(),
                **(image_layer.metadata.get('settings') or {}),
            }

            # Restore harmonic
            if 'harmonic' in settings:
                self.harmonic_spinbox.setValue(settings['harmonic'])

            # Restore the time-lapse display mode / frame axis. The frame
            # index itself is intentionally not persisted — it always comes
            # from the napari dims slider.
            if 'timelapse_axis' in settings:
                with contextlib.suppress(TypeError, ValueError):
                    self.frame_context.axis = int(settings['timelapse_axis'])
            if 'timelapse_mode' in settings:
                self.frame_context.mode = (
                    FRAME_MODE_CURRENT
                    if settings['timelapse_mode'] == FRAME_MODE_CURRENT
                    else FRAME_MODE_POOLED
                )

            # Only restore if explicitly set in metadata
            if 'white_background' in settings:
                self.plotter_inputs_widget.white_background_checkbox.setChecked(
                    settings['white_background']
                )
                # Update axes labels and plot background immediately
                self.set_axes_labels()
                self._update_plot_bg_color()

            # Only restore if explicitly set in metadata
            if 'semi_circle' in settings:
                # Use the setter to properly update the display
                self.toggle_semi_circle = settings['semi_circle']

            if 'lifetime_tick_size' in settings:
                piw = self.plotter_inputs_widget
                piw.lifetime_tick_size_spinbox.setValue(
                    settings['lifetime_tick_size']
                )

            # Only restore if explicitly set in metadata
            if (
                'plot_type' in settings
                and not self._preserve_plot_type_on_restore
            ):
                plot_type_key = settings['plot_type']
                # Map old metadata keys to display names if needed
                display_name = self.PLOT_TYPE_DISPLAY_NAMES.get(
                    plot_type_key, plot_type_key
                )
                self.plotter_inputs_widget.plot_type_combobox.setCurrentText(
                    display_name
                )

            # Only restore if explicitly set in metadata
            if 'colormap' in settings:
                self.plotter_inputs_widget.colormap_combobox.setCurrentText(
                    settings['colormap']
                )

            # Only restore if explicitly set in metadata
            if 'number_of_bins' in settings:
                self.plotter_inputs_widget.number_of_bins_spinbox.setValue(
                    settings['number_of_bins']
                )

            # Only restore if explicitly set in metadata
            if 'log_scale' in settings:
                self.plotter_inputs_widget.log_scale_checkbox.setChecked(
                    settings['log_scale']
                )

            if 'marker_size' in settings:
                self.plotter_inputs_widget.marker_size_spinbox.setValue(
                    settings['marker_size']
                )

            if 'marker_alpha' in settings:
                piw = self.plotter_inputs_widget
                piw.marker_transparency_spinbox.setValue(
                    1.0 - settings['marker_alpha']
                )

            if 'contour_levels' in settings:
                self.plotter_inputs_widget.contour_levels_spinbox.setValue(
                    settings['contour_levels']
                )

            if 'contour_linewidth' in settings:
                self.plotter_inputs_widget.contour_linewidth_spinbox.setValue(
                    settings['contour_linewidth']
                )

            self._contour_display_mode = settings.get(
                'contour_display_mode', "Merged"
            )
            self._contour_layer_colors = settings.get(
                'contour_layer_colors', {}
            )
            self._contour_group_assignments = settings.get(
                'contour_group_assignments', {}
            )
            self._contour_group_colors = settings.get(
                'contour_group_colors', {}
            )
            self._contour_group_names = settings.get('contour_group_names', {})
            self._contour_multi_layer_colormap = settings.get(
                'contour_multi_layer_colormap',
                settings.get('colormap', self.histogram_colormap),
            )
            self._contour_merged_style = settings.get(
                'contour_merged_style', 'colormap'
            )
            self._contour_merged_color = tuple(
                settings.get('contour_merged_color', (0.1216, 0.4667, 0.7059))
            )
            self._contour_layer_styles = settings.get(
                'contour_layer_styles',
                {},
            )
            self._contour_group_styles = settings.get(
                'contour_group_styles',
                {},
            )
            self._contour_show_legend = bool(
                settings.get('contour_show_legend', False)
            )
            self._single_contour_style = settings.get(
                'contour_single_style', 'colormap'
            )
            self._single_contour_colormap = settings.get(
                'contour_single_colormap', settings.get('colormap', 'jet')
            )
            self._single_contour_color = tuple(
                settings.get('contour_single_color', (0.1216, 0.4667, 0.7059))
            )
            self._histogram_colormap_name = settings.get('colormap', 'jet')
            self._histogram_style = settings.get('histogram_style', 'colormap')
            self._histogram_color = tuple(
                settings.get('histogram_color', (0.1216, 0.4667, 0.7059))
            )
            self._update_single_contour_color_button()

            # Backward compatibility: convert legacy color settings to styles.
            if not self._contour_layer_styles:
                default_mode = 'colormap'
                self._contour_layer_styles = {
                    name: {
                        'mode': default_mode,
                        'colormap': self._contour_multi_layer_colormap,
                        'color': tuple(color),
                    }
                    for name, color in (
                        self._contour_layer_colors or {}
                    ).items()
                }

            if not self._contour_group_styles:
                default_mode = 'colormap'
                self._contour_group_styles = {
                    int(gid): {
                        'mode': default_mode,
                        'colormap': self._contour_multi_layer_colormap,
                        'color': tuple(color),
                    }
                    for gid, color in (
                        self._contour_group_colors or {}
                    ).items()
                }

            if 'marker_color' in settings:
                color = settings['marker_color']
                self._marker_color = color
                self.plotter_inputs_widget.marker_color_button.setStyleSheet(
                    f"background-color: {color};"
                )
                self._update_scatter_colormap()

            self._refresh_main_colormap_control_for_mode()

            # Phasor center settings
            self._phasor_center_enabled = settings.get(
                'phasor_center_enabled', False
            )
            self._phasor_center_method = settings.get(
                'phasor_center_method', 'mean'
            )
            self._phasor_center_color = tuple(
                settings.get('phasor_center_color', (1.0, 0.0, 0.0))
            )
            self._phasor_center_size = settings.get('phasor_center_size', 50)
            self._phasor_center_alpha = settings.get('phasor_center_alpha', 1)
            self._phasor_center_display_mode = settings.get(
                'phasor_center_display_mode', 'Merged'
            )
            self._phasor_center_layer_colors = settings.get(
                'phasor_center_layer_colors', {}
            )
            self._phasor_center_group_assignments = settings.get(
                'phasor_center_group_assignments', {}
            )
            self._phasor_center_group_colors = settings.get(
                'phasor_center_group_colors', {}
            )
            self._phasor_center_group_names = settings.get(
                'phasor_center_group_names', {}
            )

            # Restore phasor center UI state
            self.plotter_inputs_widget.phasor_center_checkbox.blockSignals(
                True
            )
            self.plotter_inputs_widget.phasor_center_checkbox.setChecked(
                self._phasor_center_enabled
            )
            self.plotter_inputs_widget.phasor_center_checkbox.blockSignals(
                False
            )
            # Update UI visibility
            self._update_phasor_center_controls_visibility()

        finally:
            self._updating_settings = False

    def _show_import_dialog(
        self,
        default_checked=None,
        source_settings=None,
        mask_available=False,
    ):
        """Show a dialog to select which analyses to import/apply.

        Parameters
        ----------
        default_checked : list, optional
            List of tab keys that should be checked by default
        source_settings : dict, optional
            Settings dictionary from source layer/file to determine which tabs to show
        mask_available : bool, optional
            If True, show a "Masking" toggle so the user can choose whether to
            copy the source's mask (the assigned mask layer) onto the target
            layers. When checked, ``"masking"`` is included in the returned list.
        """
        dialog = QDialog(self)
        dialog.setWindowTitle("Select Analyses to Import")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Select which analyses to import and apply:"))

        # Frequency checkbox (always show if frequency exists in settings)
        frequency_cb = None
        if source_settings is not None and "frequency" in source_settings:
            frequency_cb = QToggleSwitch("Frequency")
            frequency_cb.onColor = QColor("#27ae60")  # Nice Green
            frequency_cb.setChecked(
                default_checked is None
                or "frequency"
                in (
                    default_checked
                    if isinstance(default_checked, list)
                    else []
                )
            )
            layout.addWidget(frequency_cb)

            line = QFrame()
            line.setFrameShape(QFrame.HLine)
            line.setFrameShadow(QFrame.Sunken)
            layout.addWidget(line)

        # Map tab display names to their metadata keys
        tab_mapping = [
            ("Plot Settings", "settings_tab", None),
            ("Calibration", "calibration_tab", "calibrated"),
            (
                "Filter",
                "filter_tab",
                ["threshold", "filter"],
            ),
            (
                "Phasor Mapping",
                "phasor_mapping_tab",
                ["phasor_mapping", "lifetime"],
            ),
            ("FRET", "fret_tab", "fret"),
            ("Components", "components_tab", "component_analysis"),
            ("Parameters", "parameters_tab", "derived_parameters"),
            ("Selection", "selection_tab", "selections"),
        ]

        checkboxes = {}

        for label, attr, settings_key in tab_mapping:
            # Determine if this tab should be shown
            show_tab = False
            if source_settings is None or settings_key is None:
                show_tab = True
            elif isinstance(settings_key, list):
                show_tab = any(key in source_settings for key in settings_key)
            else:
                show_tab = settings_key in source_settings

            if show_tab:
                cb = QToggleSwitch(label)
                cb.onColor = QColor("#27ae60")  # Nice Green
                cb.setChecked(
                    default_checked is None
                    or attr
                    in (
                        default_checked
                        if isinstance(default_checked, list)
                        else []
                    )
                )
                layout.addWidget(cb)
                checkboxes[attr] = cb

        # Masking toggle: lets the user copy the source's assigned mask layer
        # onto the target layers. Only offered when the source actually has a
        # mask (e.g. layer-to-layer import); masks are not stored in OME-TIFFs.
        masking_cb = None
        if mask_available:
            line = QFrame()
            line.setFrameShape(QFrame.HLine)
            line.setFrameShadow(QFrame.Sunken)
            layout.addWidget(line)

            masking_cb = QToggleSwitch("Masking")
            masking_cb.onColor = QColor("#27ae60")  # Nice Green
            masking_cb.setToolTip(
                "Copy the mask (assigned mask layer) from the source onto the "
                "selected layers."
            )
            masking_cb.setChecked(
                default_checked is None
                or "masking"
                in (
                    default_checked
                    if isinstance(default_checked, list)
                    else []
                )
            )
            layout.addWidget(masking_cb)

        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        layout.addWidget(button_box)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)

        dialog.setLayout(layout)
        if dialog.exec() == QDialog.Accepted:
            selected = [
                attr for attr, cb in checkboxes.items() if cb.isChecked()
            ]
            if frequency_cb is not None and frequency_cb.isChecked():
                selected.insert(0, "frequency")
            if masking_cb is not None and masking_cb.isChecked():
                selected.append("masking")
            return selected
        return []

    def _restore_all_tab_analyses(self, selected_tabs=None):
        """Restore UI values for selected tabs from metadata.

        This only restores UI state (input fields, sliders, visual elements
        on the plot) but does NOT run any analyses. The user must click
        the respective run/apply/calculate buttons to execute analyses.
        """
        if selected_tabs is None:
            selected_tabs = [
                "settings_tab",
                "calibration_tab",
                "filter_tab",
                "phasor_mapping_tab",
                "fret_tab",
                "components_tab",
                "parameters_tab",
                "selection_tab",
            ]

        # Backward compatibility: legacy selections may still use "lifetime_tab".
        if (
            "lifetime_tab" in selected_tabs
            and "phasor_mapping_tab" not in selected_tabs
        ):
            selected_tabs = [*selected_tabs, "phasor_mapping_tab"]

        # Restore plot settings first if selected
        if "settings_tab" in selected_tabs:
            self._restore_plot_settings_from_metadata()

        if "calibration_tab" in selected_tabs and hasattr(
            self, 'calibration_tab'
        ):
            self.calibration_tab._on_image_layer_changed()
        if "filter_tab" in selected_tabs and hasattr(self, 'filter_tab'):
            self.filter_tab._on_image_layer_changed()
        if "components_tab" in selected_tabs and hasattr(
            self, 'components_tab'
        ):
            self.components_tab._on_image_layer_changed()
        if "phasor_mapping_tab" in selected_tabs and hasattr(
            self, 'phasor_mapping_tab'
        ):
            self.phasor_mapping_tab._on_image_layer_changed()
        if "fret_tab" in selected_tabs and hasattr(self, 'fret_tab'):
            self.fret_tab._on_image_layer_changed()
        if "selection_tab" in selected_tabs and hasattr(self, 'selection_tab'):
            self.selection_tab._on_image_layer_changed()
        if "parameters_tab" in selected_tabs and hasattr(
            self, 'parameters_tab'
        ):
            self.parameters_tab._on_image_layer_changed()

        current_tab_index = self.tab_widget.currentIndex()
        self._on_tab_changed(current_tab_index)

    def _apply_calibration_if_needed(self):
        """Apply calibration transformation if needed to all selected layers."""
        selected_layers = self.get_selected_layers()
        if not selected_layers:
            return
        with self.calibration_tab.refreshing_once():
            for layer in selected_layers:
                settings = layer.metadata.get("settings", {})
                if (
                    settings.get("calibrated", False)
                    and "calibration_phase" in settings
                    and "calibration_modulation" in settings
                    and not layer.metadata.get("calibration_applied", False)
                ):
                    phi_zero = settings["calibration_phase"]
                    mod_zero = settings["calibration_modulation"]
                    self.calibration_tab._apply_phasor_transformation(
                        layer.name, phi_zero, mod_zero
                    )
                    layer.metadata["calibration_applied"] = True

    def _get_import_settings_groups(self):
        """Return the settings keys controlled by each importable tab."""
        return copy.deepcopy(ANALYSIS_SETTINGS_KEYS)

    def _imported_settings_keys(self, selected_tabs):
        """Return every settings key an import of *selected_tabs* replaces."""
        groups = self._get_import_settings_groups()
        keys = [key for tab in selected_tabs for key in groups.get(tab, [])]
        if "frequency" in selected_tabs:
            keys.append("frequency")
        return keys

    def _merge_imported_settings(
        self, current_settings, source_settings, selected_tabs
    ):
        """Merge only the settings groups selected for import."""
        merged_settings = copy.deepcopy(current_settings or {})
        source_settings = source_settings or {}

        for tab_name, keys in self._get_import_settings_groups().items():
            if tab_name not in selected_tabs:
                continue

            for key in keys:
                merged_settings.pop(key, None)

            for key in keys:
                if key in source_settings:
                    merged_settings[key] = copy.deepcopy(source_settings[key])

        return merged_settings

    def _prepare_layer_for_import(self, layer, selected_tabs):
        """Prepare the target layer before applying imported analyses."""
        settings = layer.metadata.get("settings", {})

        if "calibration_tab" in selected_tabs and settings.get(
            "calibrated", False
        ):
            self.calibration_tab._uncalibrate_layer(layer.name)

        if "calibration_tab" in selected_tabs:
            layer.metadata.pop("calibration_applied", None)

    def _apply_imported_filter_if_needed(self, layer):
        """Apply imported filter and threshold settings to a layer."""
        settings = layer.metadata.get("settings", {})
        filter_settings = settings.get("filter") or {}
        filter_method = filter_settings.get("method")
        harmonics = (
            layer.metadata.get("harmonics")
            if filter_method == "wavelet"
            else None
        )

        apply_filter_and_threshold(
            layer,
            threshold=settings.get("threshold"),
            threshold_upper=settings.get("threshold_upper"),
            threshold_method=settings.get("threshold_method"),
            filter_method=filter_method,
            size=filter_settings.get("size"),
            repeat=filter_settings.get("repeat"),
            sigma=filter_settings.get("sigma"),
            levels=filter_settings.get("levels"),
            harmonics=harmonics,
        )

    def _apply_imported_analyses(self, layers, selected_tabs):
        """Apply imported analysis settings that affect layer data.

        Parameters
        ----------
        layers : list of napari.layers.Image or napari.layers.Image
            The target layer(s) to apply analyses to.
        selected_tabs : list of str
            The tabs whose analyses should be applied.
        """
        # Support both single layer and list of layers for backward compat
        if not isinstance(layers, list):
            layers = [layers]

        if "calibration_tab" in selected_tabs:
            self._apply_calibration_if_needed()

        if "filter_tab" in selected_tabs:
            for layer in layers:
                self._apply_imported_filter_if_needed(layer)
            self.refresh_phasor_data()
        elif "phasor_mapping_tab" in selected_tabs:
            # The imported stack still has to reach the arrays; without the
            # Filter tab in the selection nothing else rebuilds them.
            for layer in layers:
                rebuild_layer_from_filters(
                    layer,
                    filter_params=self._filter_params_from_settings(layer),
                )
            self.refresh_phasor_data()

    def _import_settings_from_layer(self):
        """Import all settings and analyses from another layer, with selection dialog."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Import Settings from Layer")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Select layer to import settings from:"))

        layer_combo = QComboBox()
        available_layers = [
            layer.name
            for layer in self.viewer.layers
            if isinstance(layer, Image)
            and all(
                key in layer.metadata
                for key in ["G", "S", "G_original", "S_original"]
            )
        ]
        layer_combo.addItems(available_layers)
        layout.addWidget(layer_combo)

        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        layout.addWidget(button_box)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        dialog.setLayout(layout)

        if dialog.exec() == QDialog.Accepted and layer_combo.currentText():
            source_layer_name = layer_combo.currentText()
            source_layer = self.viewer.layers[source_layer_name]

            source_settings = source_layer.metadata.get('settings', {}).copy()

            selected_tabs = self._show_import_dialog(
                source_settings=source_settings,
                mask_available='mask' in source_layer.metadata,
            )
            if selected_tabs:
                self._copy_metadata_from_layer(
                    source_layer_name, selected_tabs
                )

    def _import_settings_from_file(self):
        """Import settings from an OME-TIFF file, with selection dialog."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select OME-TIFF file",
            "",
            "OME-TIFF Files (*.ome.tif *.ome.tiff);;All Files (*)",
        )
        if not file_path:
            return
        try:
            settings = read_ome_tiff_settings(file_path)
            if settings:
                selected_tabs = self._show_import_dialog(
                    source_settings=settings
                )
                if selected_tabs:
                    self._apply_imported_settings(settings, selected_tabs)
                    notifications.show_info(
                        f"Settings imported from {Path(file_path).name}"
                    )
            else:
                notifications.WarningNotification(
                    "No valid napari-phasors settings found in file"
                )
        except Exception as e:  # noqa: BLE001
            notifications.WarningNotification(
                f"Failed to import from file: {str(e)}"
            )

    def _copy_metadata_from_layer(self, source_layer_name, selected_tabs):
        """Copy metadata from source layer to all selected layers and apply selected analyses."""
        try:
            source_layer = self.viewer.layers[source_layer_name]
            selected_layers = self.get_selected_layers()
            if not selected_layers:
                notifications.WarningNotification("No layer selected")
                return

            source_settings = copy.deepcopy(
                source_layer.metadata.get('settings', {})
            )

            copy_masking = "masking" in selected_tabs
            selected_analysis_tabs = [
                tab
                for tab in selected_tabs
                if tab not in ("frequency", "masking")
            ]

            # The analyses re-run on every layer share one scene-graph
            # rebuild.
            with batched_layer_updates(self.viewer):
                for target_layer in selected_layers:
                    current_settings = copy.deepcopy(
                        target_layer.metadata.get('settings', {})
                    )

                    self._prepare_layer_for_import(
                        target_layer, selected_analysis_tabs
                    )

                    target_layer.metadata['settings'] = (
                        self._merge_imported_settings(
                            current_settings,
                            source_settings,
                            selected_analysis_tabs,
                        )
                    )

                    if (
                        "frequency" in selected_tabs
                        and 'frequency' in source_settings
                    ):
                        freq_val = source_settings['frequency']
                        update_frequency_in_metadata(target_layer, freq_val)

                    if copy_masking:
                        self._copy_mask_from_layer(source_layer, target_layer)

                # The imported values replace any unsaved edits of the same tabs.
                self.settings_store.discard_drafts(
                    selected_layers,
                    self._imported_settings_keys(selected_tabs),
                )

                if copy_masking:
                    # Sync the mask combobox / invert / labels controls from the
                    # freshly-set assignments. Doing this before the settings
                    # restore below makes that restore's mask handling a no-op, so
                    # it can't re-apply the mask with a stale invert/label state.
                    self._update_mask_ui_mode()

                if (
                    "frequency" in selected_tabs
                    and 'frequency' in source_settings
                ):
                    self._broadcast_frequency_value_across_tabs(
                        str(source_settings['frequency'])
                    )

                self._apply_imported_analyses(
                    selected_layers, selected_analysis_tabs
                )

                self._restore_plot_settings_from_metadata()
                self._restore_all_tab_analyses(selected_tabs)
                self.plot()
            layer_names = ", ".join([layer.name for layer in selected_layers])
            notifications.show_info(
                f"Settings and analyses imported from {source_layer_name} to {layer_names}"
            )
        except Exception as e:  # noqa: BLE001
            notifications.WarningNotification(
                f"Failed to import settings: {str(e)}"
            )

    def _apply_imported_settings(self, settings, selected_tabs):
        """Apply the *selected_tabs* portions of *settings* to every selected layer."""
        selected_layers = self.get_selected_layers()
        if not selected_layers:
            notifications.WarningNotification("No layer selected")
            return

        selected_analysis_tabs = [
            tab for tab in selected_tabs if tab != "frequency"
        ]

        # The analyses re-run on every layer share one scene-graph rebuild.
        with batched_layer_updates(self.viewer):
            for target_layer in selected_layers:
                current_settings = copy.deepcopy(
                    target_layer.metadata.get('settings', {})
                )

                self._prepare_layer_for_import(
                    target_layer, selected_analysis_tabs
                )

                target_layer.metadata['settings'] = (
                    self._merge_imported_settings(
                        current_settings,
                        settings,
                        selected_analysis_tabs,
                    )
                )

                if 'frequency' in selected_tabs and 'frequency' in settings:
                    update_frequency_in_metadata(
                        target_layer, settings['frequency']
                    )

            # The imported values replace any unsaved edits of the same tabs.
            self.settings_store.discard_drafts(
                selected_layers, self._imported_settings_keys(selected_tabs)
            )

            if 'frequency' in selected_tabs and 'frequency' in settings:
                self._broadcast_frequency_value_across_tabs(
                    str(settings['frequency'])
                )

            self._apply_imported_analyses(
                selected_layers, selected_analysis_tabs
            )

            self._restore_plot_settings_from_metadata()
            self._restore_all_tab_analyses(selected_tabs)
            self.plot()

    def _on_tab_changed(self, index):
        """Handle tab change events to show/hide tab-specific lines."""
        current_tab = self.tab_widget.widget(index)

        # Run deferred tab updates BEFORE visibility changes
        # to avoid stale state being briefly visible.
        self._run_deferred_tab_update(current_tab)

        if hasattr(self, 'phasor_mapping_tab'):
            self.phasor_mapping_tab.on_tab_visibility_changed(
                current_tab == self.phasor_mapping_tab
            )

        self._hide_all_tab_artists()

        self._show_tab_artists(current_tab)

        # Show/hide histogram dock widgets based on active tab
        self._update_histogram_dock_visibility(current_tab)

        # Update filter histogram if switching to filter tab and it needs updating
        if hasattr(self, 'filter_tab') and current_tab == self.filter_tab:
            self.filter_tab._update_histogram_if_needed()

        self.canvas_widget.figure.canvas.draw_idle()

    def _run_deferred_tab_update(self, current_tab):
        """Run deferred _on_image_layer_changed for the given tab.

        A deferred update can still be pending when the primary layer has
        already been removed (the tab-change event is delivered after the
        removal, e.g. during teardown). The restore paths look the layer up
        by name, so skip the update entirely rather than let each of them
        raise ``KeyError``.
        """
        if self._is_closing:
            return
        layer_name = self.get_primary_layer_name()
        if layer_name and layer_name not in self.viewer.layers:
            return

        deferrable_tabs = []
        for attr in (
            'phasor_mapping_tab',
            'components_tab',
            'fret_tab',
        ):
            tab = getattr(self, attr, None)
            if tab is not None:
                deferrable_tabs.append(tab)

        for tab in deferrable_tabs:
            if tab is current_tab and getattr(tab, '_needs_update', False):
                if hasattr(tab, '_restore_on_layer_change'):
                    tab._restore_on_layer_change()
                else:
                    tab._on_image_layer_changed()
                tab._needs_update = False
                self.request_analysis_autoupdates(tabs=[tab])

    def _hide_all_tab_artists(self):
        """Hide all tab-specific artists."""
        if hasattr(self, 'selection_tab'):
            # Deactivate any active selection tools before hiding toolbar
            if hasattr(self, 'canvas_widget'):
                self.canvas_widget._on_escape(None)
            self._set_selection_visibility(False)
            self._set_selection_cursors_visibility(False)
            self.selection_tab._set_labels_layer_visibility(False)
        if hasattr(self, 'components_tab'):
            self._set_components_visibility(False)
        if hasattr(self, 'fret_tab'):
            self._set_fret_visibility(False)

    def _clear_all_tab_artists(self):
        """Clear (remove) all tab-specific artists."""
        if hasattr(self, 'selection_tab'):
            # Deactivate any active selection tools before clearing
            if hasattr(self, 'canvas_widget'):
                self.canvas_widget._on_escape(None)
            self.selection_tab.clear_artists()
            self._clear_manual_selection_coloring()
        if hasattr(self, 'components_tab'):
            self.components_tab.clear_artists()
        if hasattr(self, 'fret_tab'):
            self.fret_tab.clear_artists()
        if hasattr(self, 'filter_tab'):
            self.filter_tab._clear_histogram()
        self._clear_phasor_center_artists()

    def _show_tab_artists(self, current_tab):
        """Show artists for the specified tab."""
        if current_tab == getattr(self, 'selection_tab', None):
            self.selection_tab._set_labels_layer_visibility(True)
            # Only show toolbar if manual selection mode is active
            if hasattr(self.selection_tab, 'is_manual_selection_mode'):
                is_manual = self.selection_tab.is_manual_selection_mode()
                self._set_selection_visibility(is_manual)
            else:
                self._set_selection_visibility(True)
            self._set_selection_cursors_visibility(True)
        elif current_tab == getattr(self, 'components_tab', None):
            self._set_components_visibility(True)
        elif current_tab == getattr(self, 'fret_tab', None):
            self._set_fret_visibility(True)

    def _clear_manual_selection_coloring(self):
        """Remove manual selection coloring from the phasor plot."""
        if hasattr(self, 'canvas_widget'):
            cw = self.canvas_widget
            old_updating = getattr(self, '_updating_plot', False)
            self._updating_plot = True
            try:
                for artist in getattr(cw, 'artists', {}).values():
                    if hasattr(artist, 'color_indices'):
                        current_ci = getattr(artist, '_color_indices', None)
                        if current_ci is not None:
                            if isinstance(current_ci, (int, np.integer)):
                                if current_ci != 0:
                                    artist.color_indices = 0
                            else:
                                artist.color_indices = 0
                self._last_histogram_color_indices = None
                self._last_scatter_color_indices = None
            finally:
                self._updating_plot = old_updating
            if hasattr(cw, 'figure') and hasattr(cw.figure, 'canvas'):
                cw.figure.canvas.draw_idle()

    def _set_selection_visibility(self, visible):
        """Set visibility of selection toolbar."""
        if hasattr(self, 'selection_tab'):
            layout = getattr(
                self.canvas_widget, 'selection_tools_layout', None
            )
            if layout is not None:
                for i in range(layout.count()):
                    item = layout.itemAt(i)
                    widget = item.widget()
                    if widget is not None:
                        widget.setVisible(visible)

    def _set_selection_cursors_visibility(self, visible):
        """Set visibility of cursor patches based on current selection mode."""
        if hasattr(self, 'selection_tab'):
            mode_idx = (
                self.selection_tab.selection_mode_combobox.currentIndex()
            )
            w_cursor = self.selection_tab.cursor_selection_widget
            w_auto = self.selection_tab.automatic_clustering_widget

            if visible:
                if mode_idx == 0:
                    w_cursor.redraw_all_patches()
                elif mode_idx == 1:
                    w_auto.redraw_all_patches()
                    w_auto.refresh_phasor_plot_coloring()
                elif mode_idx == 2:
                    if hasattr(self.selection_tab, '_update_manual_colormaps'):
                        self.selection_tab._update_manual_colormaps()
                    self.selection_tab.update_phasor_plot_with_selection_id(
                        self.selection_tab.selection_id
                    )
            else:
                w_cursor.clear_all_patches()
                w_auto.clear_all_patches()
                self._clear_manual_selection_coloring()
                w_auto.release_phasor_plot_coloring()

    def _set_components_visibility(self, visible):
        """Set visibility of components tab artists."""
        if hasattr(self, 'components_tab'):
            self.components_tab.set_artists_visible(visible)

    def _set_fret_visibility(self, visible):
        """Set visibility of FRET tab artists."""
        if hasattr(self, 'fret_tab'):
            self.fret_tab.set_artists_visible(visible)

    def _update_histogram_dock_visibility(self, current_tab):
        """Switch the shared histogram and statistics stacks to the active tab.

        For tabs without a histogram (Plot Settings, Calibration, Filter,
        Selection) the empty histogram page is shown; the Selection tab
        still gets its own statistics page, listing every selection's pixels
        layer by layer.
        """
        if current_tab == getattr(self, 'phasor_mapping_tab', None):
            hist_idx = getattr(self, '_phasor_map_hist_page_idx', 0)
            stats_idx = getattr(self, '_phasor_map_stats_page_idx', 0)
            output_display = "Lifetime"
            with contextlib.suppress(AttributeError, RuntimeError):
                output_display = (
                    self.phasor_mapping_tab.get_selected_output_display_name()
                )
            hist_title = f"{output_display} Histogram"
            stats_title = f"{output_display} Statistics"
        elif current_tab == getattr(self, 'fret_tab', None):
            hist_idx = getattr(self, '_fret_hist_page_idx', 0)
            stats_idx = getattr(self, '_fret_stats_page_idx', 0)
            hist_title = "FRET Histogram"
            stats_title = "FRET Statistics"
        elif current_tab == getattr(self, 'components_tab', None):
            hist_idx = getattr(self, '_components_hist_page_idx', 0)
            stats_idx = getattr(self, '_components_stats_page_idx', 0)
            hist_title = "Components Histogram"
            stats_title = "Components Statistics"
        elif current_tab == getattr(self, 'selection_tab', None):
            hist_idx = 0
            stats_idx = self._selection_stats_page_idx
            hist_title = "Histogram"
            stats_title = "Selection Statistics"
            current_tab.refresh_statistics_table()
        elif current_tab == getattr(self, 'parameters_tab', None):
            hist_idx = self._parameters_hist_page_idx
            stats_idx = self._parameters_stats_page_idx
            hist_title = "Parameters Histogram"
            stats_title = "Parameters Statistics"
        else:
            hist_idx = 0
            if (
                current_tab is self.settings_tab
                and self._phasor_center_enabled
            ):
                stats_idx = self._phasor_center_stats_page_idx
                stats_title = "Phasor Center Statistics"
            else:
                stats_idx = 0
                stats_title = "Statistics"
            hist_title = "Histogram"
        self._histogram_stack.setCurrentIndex(hist_idx)
        self._statistics_stack.setCurrentIndex(stats_idx)
        if hasattr(self, '_histogram_title_label'):
            self._histogram_title_label.setText(hist_title)
        if hasattr(self, '_statistics_title_label'):
            self._statistics_title_label.setText(stats_title)

    def _check_dock_visibility(self):
        """Poll dock state and show/hide the re-open buttons accordingly.

        Runs every 500 ms via a QTimer so it correctly detects both the
        'hide' button (which emits visibilityChanged) and the 'close X'
        button (which destroys the dock without emitting any signal).
        """
        if self._plotter_dock_ref is None:
            self._track_plotter_dock()

        if not getattr(self, '_docks_initialized', False):
            return

        def _is_hidden(attr):
            try:
                return not getattr(self, attr).isVisible()
            except (AttributeError, RuntimeError):
                return True

        # napari re-applies its Maximum vertical policy every time a widget
        # is docked, so re-assert ours here (no-op when already correct).
        self._restore_expanding_dock_policies()
        # The title bar's reach over the content changes with float/dock and
        # with the theme, so the strip reserved for it is re-measured too.
        self._reserve_title_bar_overlap()

        analysis_hidden = _is_hidden('_analysis_dock')
        histogram_hidden = _is_hidden('_histogram_dock')
        statistics_hidden = _is_hidden('_statistics_dock')

        self.show_analysis_button.setVisible(analysis_hidden)
        self.show_histogram_button.setVisible(histogram_hidden)
        self.show_statistics_button.setVisible(statistics_hidden)
        self._dock_buttons_widget.setVisible(
            analysis_hidden or histogram_hidden or statistics_hidden
        )

    def _show_statistics_dock(self):
        """Make the statistics dock visible, re-adding it if closed."""
        if not hasattr(self, '_statistics_dock'):
            return
        try:
            self._statistics_dock.setVisible(True)
        except RuntimeError:
            self._statistics_dock = self.viewer.window.add_dock_widget(
                self.statistics_container,
                name="Statistics",
                area="bottom",
            )
        self._enforce_bottom_dock_layout()
        with contextlib.suppress(AttributeError, RuntimeError):
            self._statistics_dock.raise_()

    def _show_analysis_dock(self):
        """Make the analysis dock widget visible, re-adding it if it was closed."""
        if not hasattr(self, '_analysis_dock'):
            return
        try:
            self._analysis_dock.setVisible(True)
        except RuntimeError:
            self._analysis_dock = self.viewer.window.add_dock_widget(
                self.analysis_widget,
                name="Phasor Analysis",
                area="right",
            )
            self._split_analysis_below_plotter()
        self._enforce_bottom_dock_layout()
        with contextlib.suppress(AttributeError, RuntimeError):
            self._analysis_dock.raise_()

    def _show_histogram_dock(self):
        """Make the histogram dock visible, re-adding it if closed."""
        if not hasattr(self, '_histogram_dock'):
            return
        try:
            self._histogram_dock.setVisible(True)
        except RuntimeError:
            self._histogram_dock = self.viewer.window.add_dock_widget(
                self.histogram_container,
                name="Histogram",
                area="bottom",
            )
        self._enforce_bottom_dock_layout()
        with contextlib.suppress(AttributeError, RuntimeError):
            self._histogram_dock.raise_()

    def _on_semi_circle_changed(self, checked):
        """Callback for semi circle checkbox change.

        The toggle is a 'Full Polar Plot' toggle: ON means full circle,
        OFF (default) means semicircle. Internally `toggle_semi_circle`
        still means 'semicircle is active', so we invert the checkbox state.
        """
        # toggle_semi_circle==True means semicircle; checked==True means full circle
        semicircle_active = not bool(checked)
        self._update_setting_in_metadata('semi_circle', semicircle_active)
        if not self._updating_settings:
            # Clear user zoom so _redefine_axes_limits computes correct
            # default limits for the new mode and updates the toolbar home.
            self._user_axes_limits = None
            self.toggle_semi_circle = semicircle_active

    def _on_harmonic_changed(self, value):
        """Callback for harmonic spinbox change."""
        self._invalidate_features_cache()
        self._update_setting_in_metadata('harmonic', value)
        if not self._updating_settings:
            self.refresh_current_plot()
            self._update_plot_elements()
        if hasattr(self, 'selection_tab'):
            self.selection_tab.on_harmonic_changed()

    def _on_harmonic_changed_autoupdate(self, _value):
        """Re-run the analyses that follow the harmonic, once tabs caught up."""
        if not self._updating_settings:
            self.request_analysis_autoupdates()

    # ------------------------------------------------------------------
    # Time-lapse (frame) handling
    # ------------------------------------------------------------------

    def _refresh_timelapse_controls(self):
        """Rebuild the time-lapse bar for the current layer selection."""
        bar = getattr(self, 'timelapse_bar', None)
        if bar is None:
            return
        with contextlib.suppress(RuntimeError):
            bar.refresh()

    def _replot_for_frame_state(self):
        """Redraw the phasor plot and dependent tabs for the frame state.

        The merged-features cache is keyed on the frame state, so it expires
        on its own here — invalidating explicitly would also throw away the
        per-frame histogram range, which is frame-independent and expensive
        to recompute.

        Skipped while settings are being restored from layer metadata — the
        restore path replots once at the end.
        """
        if getattr(self, '_updating_settings', False):
            return
        self.refresh_current_plot()
        self._update_plot_elements()
        self._refresh_frame_dependent_tabs()

    def _on_frame_changed(self, _index):
        """Replot everything that depends on the current time-lapse frame."""
        if self._is_closing or not self.frame_context.is_per_frame:
            return
        self._replot_for_frame_state()

    def _on_frame_mode_changed(self, mode):
        """Handle switching between pooled and per-frame display."""
        if self._is_closing:
            return
        self._update_setting_in_metadata('timelapse_mode', mode)
        self._refresh_timelapse_controls()
        self._replot_for_frame_state()

    def _on_frame_axis_changed(self, axis):
        """Handle a change of which axis is stepped through."""
        if self._is_closing:
            return
        self._update_setting_in_metadata('timelapse_axis', int(axis))
        if self.frame_context.is_per_frame:
            self._replot_for_frame_state()

    def _refresh_frame_dependent_tabs(self):
        """Re-feed the 1-D histogram of every analysis tab that holds data.

        The histogram, and therefore the statistics table it drives, is
        rebuilt from per-layer arrays sliced by the frame context. Refreshing
        only the *focused* tab would leave a stale histogram on screen
        whenever the dock still shows one tab's results while another tab is
        selected, so every populated tab is refreshed. Each tab's
        ``refresh_for_frame_change`` returns immediately when it has no
        analysis results, and re-feeding is only a re-bin of arrays already
        in memory, so this stays cheap during playback.
        """
        for tab_attr in (
            'phasor_mapping_tab',
            'components_tab',
            'fret_tab',
            'parameters_tab',
        ):
            tab = getattr(self, tab_attr, None)
            if tab is None or not hasattr(tab, 'refresh_for_frame_change'):
                continue
            with contextlib.suppress(AttributeError, RuntimeError, ValueError):
                tab.refresh_for_frame_change()

    def refresh_filter_tabs(self, source=None):
        """Re-read the shared metric filter stack in every tab that lists it.

        The stack is one object, but each tab lists its own share of it:
        the Phasor Mapping tab its lifetimes, phases and modulations, the
        FRET tab its efficiencies and the Components tab its fractions. A
        criterion added in one of them changes what the other two should be
        showing, so they are told to re-read it rather than left to catch up
        on their next layer change.

        Parameters
        ----------
        source : QWidget, optional
            The tab that made the change; it has already refreshed itself.
        """
        for tab_attr in ('phasor_mapping_tab', 'fret_tab', 'components_tab'):
            tab = getattr(self, tab_attr, None)
            if tab is None or tab is source:
                continue
            # Re-reading the stack is all that is asked for here: a tab
            # that can do that without re-measuring its cards' ranges
            # against the image says so, and is spared the median filter.
            sync = getattr(tab, '_sync_filter_stack', None) or getattr(
                tab, '_sync_filter_ui', None
            )
            if sync is None:
                continue
            with contextlib.suppress(AttributeError, RuntimeError, ValueError):
                sync()

    def _active_histogram_widget(self):
        """Return the histogram widget of the visible tab, if it has data."""
        current_tab = self.tab_widget.currentWidget()
        for tab_attr in (
            'phasor_mapping_tab',
            'components_tab',
            'fret_tab',
            'parameters_tab',
        ):
            tab = getattr(self, tab_attr, None)
            if tab is not None and tab is current_tab:
                histogram = getattr(tab, 'histogram_widget', None)
                if histogram is not None and getattr(
                    histogram, '_datasets', None
                ):
                    return histogram
        return None

    def _on_export_animation_clicked(self):
        """Render the time-lapse to an animated GIF."""
        ctx = self.frame_context
        if not ctx.is_per_frame or ctx.n_frames < 2:
            notifications.show_info(
                "Switch the Frames control to 'Current timepoint' on a "
                "multi-frame layer to export an animation."
            )
            return

        histogram = self._active_histogram_widget()
        dialog = AnimationExportDialog(
            ctx.n_frames,
            histogram is not None,
            parent=self,
        )
        if dialog.exec_() != QDialog.Accepted:
            return

        options = dialog.get_options()
        if not options["include_phasor"] and not options["include_histogram"]:
            notifications.show_warning("Select at least one figure to export.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Animation", "", "GIF Files (*.gif)"
        )
        if not file_path:
            return
        if not file_path.lower().endswith('.gif'):
            file_path += '.gif'

        frames = self._render_animation_frames(options, histogram)
        if export_animation(file_path, frames, options["fps"]):
            notifications.show_info(f"Animation saved to {file_path}")

    def _render_animation_frames(self, options, histogram):
        """Render one RGB image per requested frame.

        The current frame is restored afterwards so exporting never leaves
        the viewer on a different timepoint.
        """
        ctx = self.frame_context
        original_index = ctx.index
        images = []
        try:
            for frame in options["frames"]:
                if frame < 0 or frame >= ctx.n_frames:
                    continue
                if ctx.index == frame:
                    # The index setter is a no-op when the value is
                    # unchanged, so redraw explicitly for the frame we
                    # happened to start on.
                    self._on_frame_changed(frame)
                else:
                    ctx.index = frame
                QApplication.processEvents()

                parts = []
                if options["include_phasor"]:
                    parts.append(figure_to_rgb(self.canvas_widget.figure))
                if options["include_histogram"] and histogram is not None:
                    parts.append(figure_to_rgb(histogram.fig))

                combined = combine_frames(parts)
                if combined is not None:
                    images.append(combined)
        finally:
            ctx.index = original_index
            QApplication.processEvents()
        return images

    def _on_plot_type_changed(self):
        """Callback for plot type change."""
        new_plot_type_display = (
            self.plotter_inputs_widget.plot_type_combobox.currentText()
        )
        new_plot_type = self.PLOT_TYPE_KEYS.get(
            new_plot_type_display, 'HISTOGRAM2D'
        )
        self._update_setting_in_metadata('plot_type', new_plot_type)

        is_scatter = new_plot_type == 'SCATTER'
        is_contour = new_plot_type == 'CONTOUR'
        is_none = new_plot_type == 'NONE'

        # Histogram/Contour/None shared elements
        self.plotter_inputs_widget.label_3.setVisible(
            not is_scatter and not is_none
        )
        self._colormap_row_widget.setVisible(not is_scatter and not is_none)
        self.plotter_inputs_widget.label_4.setVisible(
            not is_scatter and not is_none
        )
        self.plotter_inputs_widget.number_of_bins_spinbox.setVisible(
            not is_scatter and not is_none
        )
        show_log_controls = (
            (not is_scatter) and (not is_contour) and (not is_none)
        )
        self.plotter_inputs_widget.label_7.setVisible(show_log_controls)
        self.plotter_inputs_widget.log_scale_checkbox.setVisible(
            show_log_controls
        )

        # Scatter plot elements
        self.plotter_inputs_widget.label_marker_size.setVisible(is_scatter)
        self.plotter_inputs_widget.marker_size_spinbox.setVisible(is_scatter)
        self.plotter_inputs_widget.label_marker_color.setVisible(is_scatter)
        self.plotter_inputs_widget.marker_color_button.setVisible(is_scatter)
        self.plotter_inputs_widget.label_marker_transparency.setVisible(
            is_scatter
        )
        self.plotter_inputs_widget.marker_transparency_spinbox.setVisible(
            is_scatter
        )

        # Contour plot elements
        self.plotter_inputs_widget.label_contour_levels.setVisible(is_contour)
        self.plotter_inputs_widget.contour_levels_spinbox.setVisible(
            is_contour
        )
        self.plotter_inputs_widget.label_contour_linewidth.setVisible(
            is_contour
        )
        self.plotter_inputs_widget.contour_linewidth_spinbox.setVisible(
            is_contour
        )
        self.plotter_inputs_widget.label_contour_layer_settings.setVisible(
            is_contour
        )
        self.plotter_inputs_widget.contour_layer_settings_button.setVisible(
            is_contour
        )

        self._update_contour_controls_visibility()
        self._refresh_main_colormap_control_for_mode()

        if not self._updating_settings:
            old_plot_type = getattr(self, '_current_plot_type', None)
            if new_plot_type != old_plot_type:
                self._current_plot_type = new_plot_type
                self._connect_active_artist_signals()
                self.switch_plot_type(new_plot_type)

    def _on_lifetime_tick_size_changed(self, value):
        """Callback when the semicircle lifetime label size is changed."""
        self._update_setting_in_metadata('lifetime_tick_size', float(value))
        if self.toggle_semi_circle:
            self._update_semi_circle_plot(self.canvas_widget.axes)
            self.canvas_widget.figure.canvas.draw_idle()

    def _lifetime_tick_size(self):
        """Return the scale of the semicircle lifetime tick labels."""
        piw = getattr(self, 'plotter_inputs_widget', None)
        if piw is None:
            return 1.0
        return piw.lifetime_tick_size_spinbox.value()

    def _update_lifetime_tick_size_visibility(self):
        """Show the tick size control only when ticks can be drawn."""
        piw = self.plotter_inputs_widget
        visible = bool(
            self.toggle_semi_circle
            and self._get_frequency_from_layer() is not None
        )
        piw.label_lifetime_tick_size.setVisible(visible)
        piw.lifetime_tick_size_spinbox.setVisible(visible)

    def _on_marker_size_changed(self, value):
        """Callback when the scatter marker size spinbox is changed."""
        self._update_setting_in_metadata('marker_size', value)
        if not self._updating_settings and self.plot_type == 'SCATTER':
            self.canvas_widget.artists['SCATTER'].size = value
            self.canvas_widget.figure.canvas.draw_idle()

    def _on_marker_transparency_changed(self, value):
        """Callback when the scatter marker transparency spinbox is changed.

        The control is expressed as transparency (0 = opaque) to match the
        rest of the plugin; the stored setting stays the matplotlib alpha.
        """
        alpha = round(1.0 - float(value), 10)
        self._update_setting_in_metadata('marker_alpha', alpha)
        if not self._updating_settings and self.plot_type == 'SCATTER':
            self.canvas_widget.artists['SCATTER'].alpha = alpha
            self.canvas_widget.figure.canvas.draw_idle()

    def _on_contour_levels_changed(self, value):
        """Callback when the contour levels spinbox is changed."""
        self._update_setting_in_metadata('contour_levels', value)
        if not self._updating_settings and self.plot_type == 'CONTOUR':
            self.plot()

    def _on_contour_linewidth_changed(self, value):
        """Callback when the contour line width spinbox is changed."""
        self._update_setting_in_metadata('contour_linewidth', value)
        if not self._updating_settings and self.plot_type == 'CONTOUR':
            self.plot()

    def _on_contour_layer_settings_clicked(self):
        """Open the contour layer settings dialog and apply the result.

        The dialog only applies to multi-layer plots, so a single selection
        shows an explanatory notification instead.
        """
        selected_names = self.get_selected_layer_names()
        if len(selected_names) <= 1:
            notifications.show_info(
                "Contour layer settings are used when multiple layers are selected."
            )
            return

        current_layer_colors = {
            k: tuple(v)
            for k, v in (self._contour_layer_colors or {}).items()
            if k in selected_names
        }
        current_assignments = {
            k: int(v)
            for k, v in (self._contour_group_assignments or {}).items()
            if k in selected_names
        }
        current_group_colors = {
            int(k): tuple(v)
            for k, v in (self._contour_group_colors or {}).items()
        }
        current_group_names = {
            int(k): str(v)
            for k, v in (self._contour_group_names or {}).items()
        }
        current_layer_styles = {
            k: dict(v)
            for k, v in (self._contour_layer_styles or {}).items()
            if k in selected_names
        }
        current_group_styles = {
            int(k): dict(v)
            for k, v in (self._contour_group_styles or {}).items()
        }

        # Per-layer group metadata is the shared source of truth: a grouping
        # made in a histogram tab (or restored from a saved file) shows up
        # here, and vice versa.
        if selected_names:
            meta_a, meta_n, meta_c, meta_s = (
                build_group_styles_from_layer_metadata(
                    self.viewer, selected_names
                )
            )
            if meta_a:
                current_assignments = meta_a
                current_group_names = meta_n
                current_group_colors = meta_c
                current_group_styles = meta_s

        merged_colormap = self._contour_multi_layer_colormap
        if not merged_colormap:
            merged_colormap = (
                self.plotter_inputs_widget.colormap_combobox.currentText()
            )

        dialog = ContourLayerSettingsDialog(
            display_mode=self._contour_display_mode,
            merged_colormap=merged_colormap,
            merged_style=self._contour_merged_style,
            merged_color=self._contour_merged_color,
            show_legend=self._contour_show_legend,
            layer_labels=selected_names,
            group_assignments=current_assignments,
            layer_colors=current_layer_colors,
            group_colors=current_group_colors,
            group_names=current_group_names,
            layer_styles=current_layer_styles,
            group_styles=current_group_styles,
            available_colormaps=available_colormap_names(),
            parent=self,
        )

        if dialog.exec() != QDialog.Accepted:
            return

        self._contour_display_mode = dialog.get_display_mode()
        self._contour_multi_layer_colormap = dialog.get_merged_colormap()
        self._contour_merged_style = dialog.get_merged_style()
        self._contour_merged_color = dialog.get_merged_color()
        self._contour_show_legend = dialog.get_show_legend()
        self._contour_layer_styles = dialog.get_layer_styles()
        self._contour_group_styles = dialog.get_group_styles()
        self._contour_layer_colors = dialog.get_layer_colors()
        self._contour_group_assignments = dialog.get_group_assignments()
        self._contour_group_colors = dialog.get_group_colors()
        self._contour_group_names = dialog.get_group_names()

        self._update_setting_in_metadata(
            'contour_display_mode', self._contour_display_mode
        )
        self._update_setting_in_metadata(
            'contour_multi_layer_colormap', self._contour_multi_layer_colormap
        )
        self._update_setting_in_metadata(
            'contour_merged_style', self._contour_merged_style
        )
        self._update_setting_in_metadata(
            'contour_merged_color', self._contour_merged_color
        )
        self._update_setting_in_metadata(
            'contour_layer_colors', self._contour_layer_colors
        )
        self._update_setting_in_metadata(
            'contour_group_assignments', self._contour_group_assignments
        )
        self._update_setting_in_metadata(
            'contour_group_colors', self._contour_group_colors
        )
        self._update_setting_in_metadata(
            'contour_group_names', self._contour_group_names
        )
        self._update_setting_in_metadata(
            'contour_layer_styles', self._contour_layer_styles
        )
        self._update_setting_in_metadata(
            'contour_group_styles', self._contour_group_styles
        )
        self._update_setting_in_metadata(
            'contour_show_legend', self._contour_show_legend
        )

        # Also persist groups to each individual layer for cross-analysis restore
        if self._contour_group_assignments:
            save_groups_to_layer_metadata(
                self.viewer,
                selected_names,
                self._contour_group_assignments,
                self._contour_group_names,
                self._contour_group_colors,
                group_styles=self._contour_group_styles,
            )

        if self.plot_type == 'CONTOUR':
            self.plot()

    # --- Phasor center callbacks and calculation ---

    def _on_phasor_center_toggled(self, state):
        """Handle the 'Plot phasor centers' checkbox toggle."""
        self._phasor_center_enabled = bool(state)
        self._update_setting_in_metadata(
            'phasor_center_enabled', self._phasor_center_enabled
        )
        self._update_phasor_center_controls_visibility()
        if self._phasor_center_enabled:
            self._update_phasor_centers()
        else:
            self._clear_phasor_center_artists()
            self._phasor_center_stats_widget.update_centers({})
            self._phasor_center_stats_widget.update_group_centers({})
            self.canvas_widget.figure.canvas.draw_idle()
        # Switch statistics/histogram stack if we're on the settings tab
        current_tab = self.tab_widget.currentWidget()
        if current_tab is self.settings_tab:
            self._update_histogram_dock_visibility(current_tab)
            # When turning centers on, raise the statistics dock so the
            # table tab becomes visible automatically
            if self._phasor_center_enabled:
                with contextlib.suppress(AttributeError, RuntimeError):
                    self._statistics_dock.raise_()

    def _on_phasor_center_configure_clicked(self):
        """Open the PhasorCenterLayerSettingsDialog to configure all settings."""
        selected_names = self.get_selected_layer_names()
        if not selected_names:
            notifications.show_info("Select at least one layer.")
            return

        current_layer_colors = {
            k: tuple(v)
            for k, v in (self._phasor_center_layer_colors or {}).items()
            if k in selected_names
        }
        current_assignments = {
            k: int(v)
            for k, v in (self._phasor_center_group_assignments or {}).items()
            if k in selected_names
        }
        current_group_colors = {
            int(k): tuple(v)
            for k, v in (self._phasor_center_group_colors or {}).items()
        }
        current_group_names = {
            int(k): str(v)
            for k, v in (self._phasor_center_group_names or {}).items()
        }

        # Per-layer group metadata is the shared source of truth: a grouping
        # made in a histogram tab (or in the contour dialog) shows up here,
        # and vice versa.
        if selected_names:
            meta_a, meta_n, meta_c = build_groups_from_layer_metadata(
                self.viewer, selected_names
            )
            if meta_a:
                current_assignments = meta_a
                current_group_names = meta_n
                current_group_colors = meta_c

        dialog = PhasorCenterLayerSettingsDialog(
            display_mode=self._phasor_center_display_mode,
            center_method=self._phasor_center_method,
            marker_size=self._phasor_center_size,
            alpha=self._phasor_center_alpha,
            merged_color=self._phasor_center_color,
            layer_labels=selected_names,
            layer_colors=current_layer_colors,
            group_assignments=current_assignments,
            group_colors=current_group_colors,
            group_names=current_group_names,
            parent=self,
        )

        if dialog.exec() != QDialog.Accepted:
            return

        self._phasor_center_display_mode = dialog.get_display_mode()
        self._phasor_center_method = dialog.get_center_method()
        self._phasor_center_size = dialog.get_marker_size()
        self._phasor_center_alpha = dialog.get_alpha()
        self._phasor_center_color = dialog.get_merged_color()
        self._phasor_center_layer_colors = dialog.get_layer_colors()
        self._phasor_center_group_assignments = dialog.get_group_assignments()
        self._phasor_center_group_colors = dialog.get_group_colors()
        self._phasor_center_group_names = dialog.get_group_names()

        # Save all to primary layer metadata
        for key in (
            'phasor_center_display_mode',
            'phasor_center_method',
            'phasor_center_size',
            'phasor_center_alpha',
            'phasor_center_color',
            'phasor_center_layer_colors',
            'phasor_center_group_assignments',
            'phasor_center_group_colors',
            'phasor_center_group_names',
        ):
            self._update_setting_in_metadata(key, getattr(self, f'_{key}'))

        # Also persist groups to each individual layer for cross-analysis restore
        if self._phasor_center_group_assignments:
            save_groups_to_layer_metadata(
                self.viewer,
                selected_names,
                self._phasor_center_group_assignments,
                self._phasor_center_group_names,
                self._phasor_center_group_colors,
            )

        if self._phasor_center_enabled:
            self._update_phasor_centers()

    # Remaining methods for phasor center callbacks have been removed as settings are now in the dialog.

    def _update_phasor_center_controls_visibility(self):
        """Show/hide configure button based on toggle state."""
        enabled = self._phasor_center_enabled
        self.plotter_inputs_widget.pc_configure_button.setVisible(enabled)

    def _clear_phasor_center_statistics(self):
        """Empty the phasor center statistics tables and redraw the canvas.

        Tolerates being called before the statistics dock exists, which
        happens while the widget is still being built.
        """
        stats_widget = getattr(self, '_phasor_center_stats_widget', None)
        if stats_widget is not None:
            with contextlib.suppress(RuntimeError):
                stats_widget.update_centers({})
                stats_widget.update_group_centers({})
        with contextlib.suppress(AttributeError, RuntimeError):
            self.canvas_widget.figure.canvas.draw_idle()

    def _clear_phasor_center_artists(self):
        """Remove all phasor center artists from the axes."""
        for artist in self._phasor_center_artists:
            with contextlib.suppress(Exception):
                artist.remove()
        self._phasor_center_artists.clear()

    def _get_layer_phasor_arrays(self, layer):
        """Return the unflattened ``(intensity, G, S)`` arrays for one layer.

        The G/S arrays are reduced to the currently selected harmonic and
        keep the layer's own shape, so callers can slice them along a
        time-lapse axis themselves.

        Returns
        -------
        tuple or None
            ``(mean, g, s)`` arrays, or None when the layer has no phasor
            data for the current harmonic.
        """
        g_array = layer.metadata.get("G")
        s_array = layer.metadata.get("S")
        harmonics = layer.metadata.get("harmonics")

        if g_array is None or s_array is None:
            return None

        if harmonics is not None:
            harmonics = np.atleast_1d(harmonics)
            target = self.harmonic
            try:
                idx = int(np.where(harmonics == target)[0][0])
            except (IndexError, ValueError):
                return None
            if g_array.ndim > layer.data.ndim:
                g = g_array[idx]
                s = s_array[idx]
            else:
                g = g_array
                s = s_array
        else:
            g = g_array
            s = s_array

        return layer.data, g, s

    def _get_layer_phasor_samples(self, layer):
        """Return flattened (intensity, G, S) arrays for one layer.

        In per-frame mode only the samples of the displayed timepoint are
        returned, so phasor centers summarise what is on screen.
        """
        arrays = self._get_layer_phasor_arrays(layer)
        if arrays is None:
            return None
        mean_data, g, s = arrays

        mean_flat = mean_data.ravel()
        g_flat = g.ravel()
        s_flat = s.ravel()

        frame_mask = self.frame_context.flat_frame_mask(g.shape)
        if frame_mask is not None and frame_mask.shape == g_flat.shape:
            mean_flat = mean_flat[frame_mask]
            g_flat = g_flat[frame_mask]
            s_flat = s_flat[frame_mask]

        return mean_flat, g_flat, s_flat

    def _compute_center_from_samples(self, mean_flat, g_flat, s_flat):
        """Compute (g, s) center from flattened sample arrays."""
        try:
            _mean_c, g_c, s_c = _phasor_center(
                mean_flat,
                g_flat,
                s_flat,
                method=self._phasor_center_method,
            )
            return float(g_c), float(s_c)
        except Exception:  # noqa: BLE001
            return None

    def _compute_single_center(self, layer):
        """Compute phasor center for a single layer.

        Parameters
        ----------
        layer : napari.layers.Image
            Layer with phasor metadata.

        Returns
        -------
        tuple or None
            (g_center, s_center) scalars, or None on failure.
        """
        samples = self._get_layer_phasor_samples(layer)
        if samples is None:
            return None
        mean_flat, g_flat, s_flat = samples
        return self._compute_center_from_samples(mean_flat, g_flat, s_flat)

    def _center_row(self, frame, name, center):
        """Build one CSV row from a ``(g, s)`` phasor center."""
        g_center, s_center = center
        phase, modulation = phasor_to_polar(
            np.array([g_center]), np.array([s_center])
        )
        return {
            "Frame": frame,
            "Name": name,
            "G (center)": g_center,
            "S (center)": s_center,
            "Phase (deg)": float(np.degrees(phase[0])),
            "Modulation": float(modulation[0]),
        }

    def _phasor_center_statistics_rows(self, per_frame):
        """Compute phasor-center rows for every selected layer.

        Parameters
        ----------
        per_frame : bool
            When True, emit one row per timepoint per layer; otherwise one
            pooled row per layer.

        Returns
        -------
        list of dict
            Rows ready to be written to CSV.
        """
        rows = []
        for layer in self.get_selected_layers():
            arrays = self._get_layer_phasor_arrays(layer)
            if arrays is None:
                continue
            mean_data, g, s = arrays

            axis = None
            if per_frame:
                candidate = self.frame_context.axis
                if (
                    g.ndim >= 3
                    and 0 <= candidate < g.ndim - 2
                    and g.shape[candidate] > 1
                ):
                    axis = candidate

            if axis is None:
                center = self._compute_center_from_samples(
                    mean_data.ravel(), g.ravel(), s.ravel()
                )
                if center is not None:
                    rows.append(self._center_row(0, layer.name, center))
                continue

            for frame in range(g.shape[axis]):
                center = self._compute_center_from_samples(
                    np.take(mean_data, frame, axis=axis).ravel(),
                    np.take(g, frame, axis=axis).ravel(),
                    np.take(s, frame, axis=axis).ravel(),
                )
                if center is not None:
                    rows.append(self._center_row(frame, layer.name, center))

        rows.sort(key=lambda row: (row["Frame"], str(row["Name"])))
        return rows

    def _export_phasor_center_statistics(self):
        """Export phasor centers as CSV, pooled or one row per timepoint."""
        per_frame = False
        if self.frame_context.available_axes():
            menu = QMenu(self)
            pooled_action = menu.addAction("All timepoints pooled")
            per_frame_action = menu.addAction("Per timepoint")
            button = self._phasor_center_stats_widget.export_csv_button
            chosen = menu.exec_(button.mapToGlobal(button.rect().bottomLeft()))
            if chosen is None:
                return
            per_frame = chosen is per_frame_action
            del pooled_action

        rows = self._phasor_center_statistics_rows(per_frame)
        if not rows:
            notifications.show_warning("No phasor centers to export.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Phasor Centers as CSV", "", "CSV Files (*.csv)"
        )
        if not file_path:
            return
        if not file_path.endswith('.csv'):
            file_path += '.csv'

        write_rows_to_csv(file_path, rows)
        notifications.show_info(f"Phasor centers saved to {file_path}")

    def _warn_unassigned_layers(self, what, unassigned):
        """Notify once about layers excluded from *what* for having no group.

        Grouped plots skip layers with no group assignment instead of
        silently folding them into the first group, so the user is told
        which layers dropped out. The warning is repeated only when the set
        of excluded layers changes, since plots redraw constantly.

        Parameters
        ----------
        what : str
            Name of the grouped output, e.g. ``"contour plot"``.
        unassigned : list of str
            Layer names left out of every group.
        """
        key = tuple(sorted(unassigned))
        if not key:
            self._warned_unassigned.pop(what, None)
            return
        if self._warned_unassigned.get(what) == key:
            return
        self._warned_unassigned[what] = key
        notifications.show_warning(
            f"Not assigned to any group, excluded from the {what}: "
            + ", ".join(key)
        )

    def _pooled_phasor_center(self, layer_samples, layer_centers):
        """Return the ``(g, s)`` center of the pooled samples of some layers.

        Parameters
        ----------
        layer_samples : dict
            ``{layer name: (mean, g, s)}`` flattened samples to pool.
        layer_centers : dict
            ``{layer name: (g, s)}`` centers computed so far. The center of a
            single layer is taken from here instead of computed again.
        """
        if len(layer_samples) == 1:
            center = layer_centers.get(next(iter(layer_samples)))
            if center is not None:
                return center

        pooled_mean, pooled_g, pooled_s = (
            np.concatenate(arrays)
            for arrays in zip(*layer_samples.values(), strict=True)
        )
        center = self._compute_center_from_samples(
            pooled_mean, pooled_g, pooled_s
        )
        if center is not None:
            return center
        return float(np.nanmean(pooled_g)), float(np.nanmean(pooled_s))

    def _update_phasor_centers(self):
        """Recompute the phasor center dots for the current selection.

        Called on every plot refresh — including when centers are disabled or
        nothing is selected — so a dot never outlives the layers it was
        computed from. A group whose layers have all been unchecked in
        *Phasor Layers* therefore loses its dot and its statistics row.
        """
        self._clear_phasor_center_artists()

        if not self._phasor_center_enabled or not self.has_phasor_data():
            self._clear_phasor_center_statistics()
            return

        ax = self.canvas_widget.axes
        selected_layers = self.get_selected_layers()
        if not selected_layers:
            self._clear_phasor_center_statistics()
            return

        has_multiple = len(selected_layers) > 1
        display_mode = (
            self._phasor_center_display_mode if has_multiple else "Merged"
        )

        layer_centers = {}
        layer_samples = {}
        for layer in selected_layers:
            samples = self._get_layer_phasor_samples(layer)
            if samples is None:
                continue
            layer_samples[layer.name] = samples
            if display_mode == "Merged" and layer_centers:
                # Merged mode only draws the center of the pooled layers; the
                # first one is enough to know that there is something to pool.
                continue
            result = self._compute_center_from_samples(*samples)
            if result is not None:
                layer_centers[layer.name] = result

        if not layer_centers:
            self._clear_phasor_center_statistics()
            return

        default_tab10 = plt.cm.tab10.colors
        zorder = 10  # Above other plot elements

        stats_layer = {}
        stats_group = {}

        if display_mode == "Merged":
            gc, sc = self._pooled_phasor_center(layer_samples, layer_centers)

            color = self._phasor_center_color
            artist = ax.scatter(
                [gc],
                [sc],
                s=self._phasor_center_size,
                c=[color],
                alpha=self._phasor_center_alpha,
                zorder=zorder,
                marker='o',
                edgecolors='none',
                linewidths=0,
            )
            self._phasor_center_artists.append(artist)

            phase, mod = phasor_to_polar(np.array([gc]), np.array([sc]))
            stat_name = "Merged" if has_multiple else selected_layers[0].name
            stats_layer[stat_name] = (
                gc,
                sc,
                float(np.degrees(phase[0])),
                float(mod[0]),
            )

        elif display_mode == "Individual layers":
            for i, (name, (gc, sc)) in enumerate(layer_centers.items()):
                color = self._phasor_center_layer_colors.get(
                    name, default_tab10[i % len(default_tab10)][:3]
                )
                artist = ax.scatter(
                    [gc],
                    [sc],
                    s=self._phasor_center_size,
                    c=[color],
                    alpha=self._phasor_center_alpha,
                    zorder=zorder,
                    marker='o',
                    edgecolors='none',
                    linewidths=0,
                )
                self._phasor_center_artists.append(artist)
                phase, mod = phasor_to_polar(np.array([gc]), np.array([sc]))
                stats_layer[name] = (
                    gc,
                    sc,
                    float(np.degrees(phase[0])),
                    float(mod[0]),
                )

        elif display_mode == "Grouped":
            # Layers with no assignment take part in no group: pooling them
            # into group 1 would silently shift its centre.
            grouped_items, unassigned = split_items_by_group(
                layer_centers, self._phasor_center_group_assignments
            )
            grouped = {
                int(gid): [name for name, _ in members]
                for gid, members in grouped_items.items()
            }
            self._warn_unassigned_layers("phasor centers", unassigned)

            for gid in sorted(grouped):
                group_label = self._phasor_center_group_names.get(
                    gid, f"Group {gid}"
                )
                color = self._phasor_center_group_colors.get(
                    gid, default_tab10[(gid - 1) % len(default_tab10)][:3]
                )
                member_samples = {
                    name: layer_samples[name]
                    for name in grouped[gid]
                    if name in layer_samples
                }
                if not member_samples:
                    continue
                gc, sc = self._pooled_phasor_center(
                    member_samples, layer_centers
                )

                artist = ax.scatter(
                    [gc],
                    [sc],
                    s=self._phasor_center_size,
                    c=[color],
                    alpha=self._phasor_center_alpha,
                    zorder=zorder,
                    marker='o',
                    edgecolors='none',
                    linewidths=0,
                )
                self._phasor_center_artists.append(artist)
                phase, mod = phasor_to_polar(np.array([gc]), np.array([sc]))
                stats_group[group_label] = (
                    gc,
                    sc,
                    float(np.degrees(phase[0])),
                    float(mod[0]),
                )

            # Also compute per-layer stats for the layer table
            for name, (gc, sc) in layer_centers.items():
                phase, mod = phasor_to_polar(np.array([gc]), np.array([sc]))
                stats_layer[name] = (
                    gc,
                    sc,
                    float(np.degrees(phase[0])),
                    float(mod[0]),
                )

        # Update statistics widget
        self._phasor_center_stats_widget.update_centers(stats_layer)
        self._phasor_center_stats_widget.update_group_centers(stats_group)

        self.canvas_widget.figure.canvas.draw_idle()

    def _update_single_contour_color_button(self):
        """Restyle the solid-colour button to match the active plot's colour."""
        if self.plot_type == 'HISTOGRAM2D':
            rgb = self._normalize_rgb(self._histogram_color)
        else:
            rgb = self._normalize_rgb(self._single_contour_color)
        self.plotter_inputs_widget.contour_single_color_button.setStyleSheet(
            "background-color: rgb("
            f"{int(rgb[0] * 255)}, {int(rgb[1] * 255)}, {int(rgb[2] * 255)}"
            ");"
        )

    def _populate_main_colormap_combobox(
        self, include_select_color=True, selected=None
    ):
        """Fill the main colormap combobox, optionally with "Select color..."."""
        populate_colormap_combobox(
            self.plotter_inputs_widget.colormap_combobox,
            include_select_color=include_select_color,
            selected=selected,
        )

    def _refresh_main_colormap_control_for_mode(self):
        """Re-sync the colormap combobox and colour button to the plot type.

        A solid colour is only offered for 2D histograms and single-layer
        contours; multi-layer contours are always colormapped.
        """
        is_histogram = self.plot_type == 'HISTOGRAM2D'
        is_contour = self.plot_type == 'CONTOUR'
        single_layer = not self._has_multiple_selected_layers()
        is_contour_single = is_contour and single_layer

        include_select_color = is_histogram or is_contour_single
        if is_histogram and self._histogram_style == 'solid':
            selected = "Select color..."
        elif is_histogram:
            selected = self._histogram_colormap_name
        elif is_contour_single and self._single_contour_style == 'solid':
            selected = "Select color..."
        elif is_contour_single:
            selected = self._single_contour_colormap
        else:
            selected = self.histogram_colormap

        self._populate_main_colormap_combobox(
            include_select_color=include_select_color,
            selected=selected,
        )

        self.plotter_inputs_widget.contour_single_color_button.setVisible(
            (is_histogram and self._histogram_style == 'solid')
            or (is_contour_single and self._single_contour_style == 'solid')
        )
        self._update_single_contour_color_button()

    def _on_single_contour_color_clicked(self):
        """Prompt for a solid colour and apply it to the active plot type."""
        from qtpy.QtWidgets import QColorDialog

        color = QColorDialog.getColor(parent=self)
        if not color.isValid():
            return

        if self.plot_type == 'HISTOGRAM2D':
            self._histogram_style = 'solid'
            self._histogram_color = color.getRgbF()[:3]
            self._update_setting_in_metadata(
                'histogram_style', self._histogram_style
            )
            self._update_setting_in_metadata(
                'histogram_color', self._histogram_color
            )
        else:
            self._single_contour_style = 'solid'
            self._single_contour_color = color.getRgbF()[:3]
            self._update_setting_in_metadata(
                'contour_single_style', self._single_contour_style
            )
            self._update_setting_in_metadata(
                'contour_single_color', self._single_contour_color
            )

        self._update_single_contour_color_button()

        if self.plot_type in ('CONTOUR', 'HISTOGRAM2D'):
            self.plot()

    def _has_multiple_selected_layers(self):
        """Return whether more than one layer is currently selected."""
        return len(self.get_selected_layer_names()) > 1

    def _update_contour_controls_visibility(self):
        """Show only the plot controls that apply to the active plot type."""
        if self._is_closing or not self._has_plot_type_controls():
            return
        plot_type = self.plot_type
        is_scatter = plot_type == 'SCATTER'
        is_contour = plot_type == 'CONTOUR'
        is_none = plot_type == 'NONE'
        has_multiple = self._has_multiple_selected_layers()

        show_colormap = (
            (not is_scatter)
            and (not is_none)
            and not (is_contour and has_multiple)
        )
        self.plotter_inputs_widget.label_3.setVisible(show_colormap)
        self._colormap_row_widget.setVisible(show_colormap)

        show_multi_layer_contour_controls = is_contour and has_multiple
        self._reflow_plot_settings_rows(show_multi_layer_contour_controls)
        self.plotter_inputs_widget.label_contour_layer_settings.setVisible(
            show_multi_layer_contour_controls
        )
        self.plotter_inputs_widget.contour_layer_settings_button.setVisible(
            show_multi_layer_contour_controls
        )
        self._refresh_main_colormap_control_for_mode()

        # Update phasor center controls for current layer count
        if hasattr(self, '_phasor_center_enabled'):
            self._update_phasor_center_controls_visibility()

    def _build_plotter_inputs_widget(self):
        """Build the plot-settings input controls programmatically.

        Reproduces the former ``plotter_inputs_widget.ui``: a scroll area whose
        content widget is named ``scrollAreaWidgetContents`` holding a grid of
        the plot-appearance controls. All the children the rest of the class
        relies on are exposed as attributes with their original names.
        ``_organize_plot_settings_sections`` later regroups this grid into
        titled section boxes.
        """
        widget = QWidget()
        outer = QGridLayout(widget)
        # The tab page already provides the margin; a second one here would
        # only shrink the scroll area (see ``_compact_analysis_tab_margins``).
        outer.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea()
        scroll_area.setMinimumHeight(120)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        contents = QWidget()
        contents.setObjectName("scrollAreaWidgetContents")
        grid = QGridLayout(contents)

        widget.label_5 = QLabel("Full Polar Plot (Spectral Phasor)")
        widget.label_5.setWordWrap(True)
        widget.semi_circle_checkbox = QToggleSwitch()

        widget.label_lifetime_tick_size = QLabel("Lifetime Tick Size:")
        widget.lifetime_tick_size_spinbox = QDoubleSpinBox()
        widget.lifetime_tick_size_spinbox.setMinimum(0.25)
        widget.lifetime_tick_size_spinbox.setMaximum(4.0)
        widget.lifetime_tick_size_spinbox.setSingleStep(0.25)
        widget.lifetime_tick_size_spinbox.setValue(1.0)
        widget.lifetime_tick_size_spinbox.setKeyboardTracking(False)
        tick_size_tooltip = (
            "Scale of the lifetime labels (numbers) of the semicircle ticks. "
            "Shown when the layer has a frequency."
        )
        widget.label_lifetime_tick_size.setToolTip(tick_size_tooltip)
        widget.lifetime_tick_size_spinbox.setToolTip(tick_size_tooltip)

        widget.label_6 = QLabel("White Background:")
        widget.white_background_checkbox = QToggleSwitch()
        widget.white_background_checkbox.setChecked(True)

        widget.label_2 = QLabel("Plot Type:")
        widget.plot_type_combobox = QComboBox()
        widget.plot_type_combobox.setMinimumContentsLength(10)
        widget.plot_type_combobox.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon
        )

        widget.label_3 = QLabel("Colormap:")
        widget.colormap_combobox = QComboBox()

        widget.label_4 = QLabel("Number of bins:")
        widget.number_of_bins_spinbox = QSpinBox()
        widget.number_of_bins_spinbox.setMinimum(1)
        widget.number_of_bins_spinbox.setMaximum(10000)
        widget.number_of_bins_spinbox.setValue(150)

        widget.label_7 = QLabel("Colors in Log Scale:")
        widget.log_scale_checkbox = QToggleSwitch()

        widget.label_marker_size = QLabel("Marker Size:")
        widget.marker_size_spinbox = QSpinBox()
        widget.marker_size_spinbox.setMinimum(1)
        widget.marker_size_spinbox.setMaximum(1000)
        widget.marker_size_spinbox.setValue(50)
        widget.marker_size_spinbox.setKeyboardTracking(False)

        widget.label_marker_color = QLabel("Marker Color:")
        widget.marker_color_button = QPushButton()
        widget.marker_color_button.setMinimumSize(20, 20)
        widget.marker_color_button.setMaximumSize(20, 20)
        widget.marker_color_button.setStyleSheet("background-color: #1f77b4;")

        widget.label_marker_transparency = QLabel("Transparency:")
        widget.marker_transparency_spinbox = QDoubleSpinBox()
        widget.marker_transparency_spinbox.setMinimum(0.0)
        widget.marker_transparency_spinbox.setMaximum(0.99)
        widget.marker_transparency_spinbox.setSingleStep(0.1)
        widget.marker_transparency_spinbox.setValue(0.5)
        widget.marker_transparency_spinbox.setKeyboardTracking(False)

        widget.label_contour_levels = QLabel("Levels:")
        widget.contour_levels_spinbox = QSpinBox()
        widget.contour_levels_spinbox.setMinimum(1)
        widget.contour_levels_spinbox.setMaximum(100)
        widget.contour_levels_spinbox.setValue(10)

        widget.label_contour_linewidth = QLabel("Linewidth:")
        widget.contour_linewidth_spinbox = QDoubleSpinBox()
        widget.contour_linewidth_spinbox.setMinimum(0.1)
        widget.contour_linewidth_spinbox.setMaximum(10.0)
        widget.contour_linewidth_spinbox.setSingleStep(0.5)
        widget.contour_linewidth_spinbox.setValue(1.0)

        rows = [
            (widget.label_5, widget.semi_circle_checkbox),
            (
                widget.label_lifetime_tick_size,
                widget.lifetime_tick_size_spinbox,
            ),
            (widget.label_6, widget.white_background_checkbox),
            (widget.label_2, widget.plot_type_combobox),
            (widget.label_3, widget.colormap_combobox),
            (widget.label_4, widget.number_of_bins_spinbox),
            (widget.label_7, widget.log_scale_checkbox),
            (widget.label_marker_size, widget.marker_size_spinbox),
            (widget.label_marker_color, widget.marker_color_button),
            (
                widget.label_marker_transparency,
                widget.marker_transparency_spinbox,
            ),
            (widget.label_contour_levels, widget.contour_levels_spinbox),
            (widget.label_contour_linewidth, widget.contour_linewidth_spinbox),
        ]
        for row, (label, field) in enumerate(rows):
            grid.addWidget(label, row, 0)
            grid.addWidget(field, row, 1)

        scroll_area.setWidget(contents)
        outer.addWidget(scroll_area, 0, 0)
        return widget

    def _organize_plot_settings_sections(self):
        """Group the flat Plot Settings grid into titled section boxes.

        The plot-settings controls are loaded from a single ``QGridLayout``
        and rearranged at runtime by :meth:`_reflow_plot_settings_rows`. Here
        we split them into three titled :class:`QGroupBox` sections — "Plot
        type & background", "Appearance" and "Phasor centers" — to match the
        other analysis tabs, and place them below the "Load and apply
        settings" section so all sections scroll together. The Appearance
        grid becomes the reflow target (``_plotter_settings_layout``); its
        reflowable rows keep their original row indices (3-10) so the reflow
        logic is unchanged. The empty leading rows collapse to zero height.
        """
        piw = self.plotter_inputs_widget
        contents = piw.findChild(QWidget, "scrollAreaWidgetContents")
        old_grid = contents.layout()

        # Detach every item from the original grid; the widgets stay parented
        # to ``contents`` until re-added to a section box below.
        while old_grid.count():
            old_grid.takeAt(0)

        type_box, _ = make_section("Plot type & background")
        type_grid = QGridLayout()
        type_box.layout().addLayout(type_grid)
        for row, (label, field) in enumerate(
            [
                (piw.label_5, piw.semi_circle_checkbox),
                (piw.label_lifetime_tick_size, piw.lifetime_tick_size_spinbox),
                (piw.label_6, piw.white_background_checkbox),
                (piw.label_2, piw.plot_type_combobox),
            ]
        ):
            type_grid.addWidget(label, row, 0)
            type_grid.addWidget(field, row, 1)

        appearance_box, _ = make_section("Appearance")
        appearance_grid = QGridLayout()
        appearance_box.layout().addLayout(appearance_grid)
        self._plotter_settings_layout = appearance_grid
        appearance_rows = [
            (piw.label_3, self._colormap_row_widget, 3),
            (piw.label_4, piw.number_of_bins_spinbox, 4),
            (piw.label_7, piw.log_scale_checkbox, 5),
            (piw.label_marker_size, piw.marker_size_spinbox, 6),
            (piw.label_marker_color, piw.marker_color_button, 7),
            (
                piw.label_marker_transparency,
                piw.marker_transparency_spinbox,
                8,
            ),
            (piw.label_contour_levels, piw.contour_levels_spinbox, 9),
            (piw.label_contour_linewidth, piw.contour_linewidth_spinbox, 10),
        ]
        for label, field, row in appearance_rows:
            appearance_grid.addWidget(label, row, 0)
            appearance_grid.addWidget(field, row, 1)
        # Parked off-screen until shown by the reflow for multi-layer contours.
        appearance_grid.addWidget(piw.label_contour_layer_settings, 99, 0)
        appearance_grid.addWidget(piw.contour_layer_settings_button, 99, 1)

        pc_box, _ = make_section("Phasor centers")
        pc_grid = QGridLayout()
        pc_box.layout().addLayout(pc_grid)
        pc_grid.addWidget(piw.label_phasor_center, 0, 0)
        pc_grid.addWidget(self._pc_controls_container, 0, 1)

        performance_box = self._build_performance_section()

        # Replace the now-empty original grid with a vertical stack of boxes.
        QWidget().setLayout(old_grid)
        sections_layout = QVBoxLayout(contents)
        sections_layout.setContentsMargins(0, 0, 0, 0)
        sections_layout.addWidget(self._import_settings_box)
        sections_layout.addWidget(type_box)
        sections_layout.addWidget(appearance_box)
        sections_layout.addWidget(pc_box)
        sections_layout.addWidget(performance_box)
        sections_layout.addStretch(1)

    def _build_performance_section(self):
        """Return the "Performance" section box for the Plot Settings tab.

        Every control here is plugin-wide and applies from the next operation
        onwards; anything already running finishes under the setting it
        started with. The whole section is marked experimental, with the same
        warning triangle napari puts on its own experimental controls.

        The two parallelism switches cover the two different shapes the work
        comes in, and they are separate because they cost different things.

        *Parallel images* fans out over whole items: the files of a stack
        being read, the layers of a multi-layer filter or export, the images
        of a batch run. Each worker holds one whole item, so this is the
        switch that multiplies peak memory by the worker count. Turn it off
        when a stack read runs the machine out of RAM.

        *Parallel regions* splits a *single* image into horizontal bands and
        gives each band its own thread. The array is resident either way and
        only the halo rows are recomputed, so memory barely moves -- but it
        is the only thing that speeds up the case of one very large image.
        Turn it off to reproduce a single-threaded timing.

        Neither changes the numbers: the split points were chosen so each
        piece of work is independent of the others, and the banded results
        are bit-identical to the unsplit call.

        *Memory budget* is the share of currently free RAM that concurrent
        work is allowed to occupy. It is what sizes the pools that hold whole
        images: how many files a stack read decodes at once, how many layers
        an export writes at once, how many batch files are decoded ahead of
        being written out. Lower it when a large stack runs the machine out
        of memory; raise it on a machine with headroom to spare and nothing
        else running.

        *Phasor precision* is the one control here that changes the numbers
        rather than just the schedule, which is why it is a separate choice
        and not folded into the memory budget. Storing ``G`` and ``S`` as
        float32 halves what every open image costs, resident and transient
        alike, at about seven significant digits instead of sixteen -- far
        below photon noise, but not bit-identical.

        *Grid view* switches napari's grid mode on whenever more than one
        layer is selected. napari redraws its grid at a cost that grows
        steeply with the number of visible layers (seconds per selection
        change with a few dozen), so it can be turned off to overlay the
        selected layers instead.
        """
        box, layout = make_section("Performance")

        layout.addWidget(self._build_experimental_warning())

        grid = QGridLayout()
        layout.addLayout(grid)

        self.parallel_items_label = QLabel("Parallel images:")
        self.parallel_items_checkbox = QToggleSwitch()
        self.parallel_items_checkbox.setChecked(parallel_items_enabled())
        self.parallel_items_checkbox.setToolTip(
            "Process several layers, files or images at the same time. Each "
            "worker holds one whole image, so this is what multiplies peak "
            "memory; turn it off if a large stack runs out of RAM."
        )
        self.parallel_items_checkbox.toggled.connect(
            self._on_parallel_items_toggled
        )
        grid.addWidget(self.parallel_items_label, 0, 0)
        grid.addWidget(self.parallel_items_checkbox, 0, 1)

        self.parallel_bands_label = QLabel("Parallel regions:")
        self.parallel_bands_checkbox = QToggleSwitch()
        self.parallel_bands_checkbox.setChecked(parallel_bands_enabled())
        self.parallel_bands_checkbox.setToolTip(
            "Split one large image into horizontal bands and process them at "
            "the same time. Costs almost no extra memory, and is the only "
            "thing that speeds up a single very large image."
        )
        self.parallel_bands_checkbox.toggled.connect(
            self._on_parallel_bands_toggled
        )
        grid.addWidget(self.parallel_bands_label, 1, 0)
        grid.addWidget(self.parallel_bands_checkbox, 1, 1)

        self.memory_budget_label = QLabel("Memory budget:")
        self.memory_budget_checkbox = QToggleSwitch()
        self.memory_budget_checkbox.setChecked(memory_budget_enabled())
        self.memory_budget_checkbox.setToolTip(
            "Cap concurrent work and workers based on available RAM. "
            "Disable to process without memory budget limits."
        )
        self.memory_budget_spinbox = QSpinBox()
        self.memory_budget_spinbox.setRange(5, 95)
        self.memory_budget_spinbox.setSuffix("% of free RAM")
        self.memory_budget_spinbox.setValue(round(memory_fraction() * 100))
        self.memory_budget_spinbox.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        self.memory_budget_spinbox.setStyleSheet(
            "QSpinBox { min-width: 150px; }"
        )
        self.memory_budget_spinbox.setMinimumWidth(170)
        self.memory_budget_spinbox.setToolTip(
            "Share of free memory that concurrent work may occupy. Lower "
            "this if reading a large stack runs out of memory."
        )
        self.memory_budget_spinbox.setEnabled(
            self.memory_budget_checkbox.isChecked()
        )
        self.memory_budget_checkbox.toggled.connect(
            self._on_memory_budget_toggled
        )
        self.memory_budget_spinbox.valueChanged.connect(
            self._on_memory_budget_changed
        )

        memory_budget_container = QWidget()
        memory_budget_container.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed
        )
        memory_budget_layout = QHBoxLayout(memory_budget_container)
        memory_budget_layout.setContentsMargins(0, 0, 0, 0)
        memory_budget_layout.addWidget(self.memory_budget_checkbox)
        memory_budget_layout.addWidget(self.memory_budget_spinbox, 1)

        grid.addWidget(self.memory_budget_label, 2, 0)
        grid.addWidget(memory_budget_container, 2, 1)

        self.phasor_precision_label = QLabel("Phasor precision:")
        self.phasor_precision_combobox = QComboBox()
        self.phasor_precision_combobox.addItem("As read", "native")
        self.phasor_precision_combobox.addItem(
            "float32 (half memory)", "float32"
        )
        self.phasor_precision_combobox.setCurrentIndex(
            self.phasor_precision_combobox.findData(phasor_storage_dtype())
        )
        self.phasor_precision_combobox.setToolTip(
            "Precision new layers store their phasor arrays at. float32 "
            "halves the memory an open image costs, at about seven "
            "significant digits instead of sixteen. Applies to images "
            "opened from now on."
        )
        self.phasor_precision_combobox.currentIndexChanged.connect(
            self._on_phasor_precision_changed
        )
        grid.addWidget(self.phasor_precision_label, 3, 0)
        grid.addWidget(self.phasor_precision_combobox, 3, 1)

        self.auto_grid_label = QLabel("Grid view:")
        self.auto_grid_checkbox = QToggleSwitch()
        self.auto_grid_checkbox.setChecked(self._auto_grid_view)
        self.auto_grid_checkbox.setToolTip(
            "Show the selected layers side by side in napari's grid when "
            "more than one is selected. With many layers napari redraws the "
            "grid slowly; turn this off to overlay them instead and leave "
            "grid mode to napari's own button."
        )
        self.auto_grid_checkbox.toggled.connect(self._on_auto_grid_toggled)
        grid.addWidget(self.auto_grid_label, 4, 0)
        grid.addWidget(self.auto_grid_checkbox, 4, 1)

        self.parallel_processing_hint = QLabel()
        self.parallel_processing_hint.setWordWrap(True)
        self.parallel_processing_hint.setStyleSheet("color: gray;")
        layout.addWidget(self.parallel_processing_hint)

        self._update_parallel_processing_hint()
        return box

    def _build_experimental_warning(self):
        """Return the "Experimental" banner for the Performance section.

        Built by :func:`~napari_phasors._utils.make_experimental_warning` so
        this banner and the one on the tile layout dialog are the same
        marker, in the same theme colour, drawn from napari's own
        ``warning.svg``.
        """
        banner = make_experimental_warning(
            "Parallel processing is new. Results are identical to running "
            "sequentially, but if you hit a crash, a hang or an out-of-memory "
            "error, switch these off and report it."
        )
        self.experimental_warning_icon = banner.icon_label
        self.experimental_warning_label = banner.text_label
        return banner

    def _on_auto_grid_toggled(self, checked):
        """Switch the automatic grid view for multi-layer selections.

        Turning it off also leaves grid mode, which this switch had turned
        on; from then on grid mode is napari's own button to set. Turning it
        on applies it to the current selection straight away.
        """
        self._auto_grid_view = bool(checked)
        if self._auto_grid_view:
            self._update_grid_view(self.get_selected_layers())
        else:
            set_grid_enabled(self.viewer, False)

    def _on_parallel_items_toggled(self, checked):
        """Switch fan-out over separate layers, files and images on or off.

        Applies from the next operation onwards; anything already running
        finishes with the setting it started under.
        """
        set_parallel_items_enabled(checked)
        self._update_parallel_processing_hint()

    def _on_parallel_bands_toggled(self, checked):
        """Switch splitting a single image across threads on or off.

        Applies from the next operation onwards; anything already running
        finishes with the setting it started under.
        """
        set_parallel_bands_enabled(checked)
        self._update_parallel_processing_hint()

    def _on_memory_budget_toggled(self, checked):
        """Switch memory budget capping on or off."""
        set_memory_budget_enabled(checked)
        self.memory_budget_spinbox.setEnabled(checked)
        self._update_parallel_processing_hint()

    def _on_memory_budget_changed(self, percent):
        """Set the share of free memory concurrent work may occupy."""
        set_memory_fraction(percent / 100.0)
        self._update_parallel_processing_hint()

    def _on_phasor_precision_changed(self, _index):
        """Set the precision newly opened layers store phasor arrays at.

        Images already open keep the precision they were read with; nothing
        is converted behind the user's back.
        """
        set_phasor_storage_dtype(
            self.phasor_precision_combobox.currentData() or "native"
        )
        self._update_parallel_processing_hint()

    def _update_parallel_processing_hint(self):
        """Describe what the performance controls are currently doing.

        Each switch gets its own clause, because "off" means something
        different for each: with images off the memory budget stops mattering
        (nothing holds more than one image at a time), while with regions off
        a single large image simply takes as long as it takes.
        """
        hint = getattr(self, 'parallel_processing_hint', None)
        if hint is None:
            return

        items_on = parallel_items_enabled()
        bands_on = parallel_bands_enabled()
        precision = (
            " New images are stored as float32, halving what each one costs."
            if phasor_storage_dtype() == "float32"
            else ""
        )

        if not items_on and not bands_on:
            hint.setText(
                "Everything runs sequentially on one thread. Slower on large "
                "images, but uses the least memory and leaves the rest of "
                "the machine free." + precision
            )
            return

        parts = []
        if items_on:
            if memory_budget_enabled():
                free = available_memory()
                budget = (
                    f"{free * memory_fraction() / 2 ** 30:.1f} GB of the "
                    f"{free / 2 ** 30:.1f} GB free right now"
                    if free
                    else f"{round(memory_fraction() * 100)}% of free memory"
                )
                parts.append(
                    f"Up to {default_workers(scope=ITEMS)} layers, files or "
                    f"images are processed at once, sized to fit {budget}."
                )
            else:
                parts.append(
                    f"Up to {default_workers(scope=ITEMS)} layers, files or "
                    f"images are processed at once."
                )
        else:
            parts.append(
                "Layers, files and images are processed one at a time, which "
                "uses the least memory."
            )
        if bands_on:
            parts.append(
                f"A single large image is split across up to "
                f"{default_workers(scope=BANDS)} threads."
            )
        else:
            parts.append(
                "A single image is processed in one piece, on one thread."
            )
        parts.append("Results are identical to running sequentially.")
        hint.setText(" ".join(parts) + precision)

    def _reflow_plot_settings_rows(self, show_multi_layer_contour_controls):
        """Reposition rows to avoid empty spacing when contour row is hidden."""
        layout = getattr(self, '_plotter_settings_layout', None)
        if layout is None:
            return

        if show_multi_layer_contour_controls:
            layout.addWidget(
                self.plotter_inputs_widget.label_contour_layer_settings, 3, 0
            )
            layout.addWidget(
                self.plotter_inputs_widget.contour_layer_settings_button, 3, 1
            )
        else:
            # Keep out of visible rows so histogram/scatter rows stay compact.
            layout.addWidget(
                self.plotter_inputs_widget.label_contour_layer_settings, 99, 0
            )
            layout.addWidget(
                self.plotter_inputs_widget.contour_layer_settings_button, 99, 1
            )

        row_shift = 1 if show_multi_layer_contour_controls else 0
        row_pairs = [
            (self.plotter_inputs_widget.label_3, self._colormap_row_widget, 3),
            (
                self.plotter_inputs_widget.label_4,
                self.plotter_inputs_widget.number_of_bins_spinbox,
                4,
            ),
            (
                self.plotter_inputs_widget.label_7,
                self.plotter_inputs_widget.log_scale_checkbox,
                5,
            ),
            (
                self.plotter_inputs_widget.label_marker_size,
                self.plotter_inputs_widget.marker_size_spinbox,
                6,
            ),
            (
                self.plotter_inputs_widget.label_marker_color,
                self.plotter_inputs_widget.marker_color_button,
                7,
            ),
            (
                self.plotter_inputs_widget.label_marker_transparency,
                self.plotter_inputs_widget.marker_transparency_spinbox,
                8,
            ),
            (
                self.plotter_inputs_widget.label_contour_levels,
                self.plotter_inputs_widget.contour_levels_spinbox,
                9,
            ),
            (
                self.plotter_inputs_widget.label_contour_linewidth,
                self.plotter_inputs_widget.contour_linewidth_spinbox,
                10,
            ),
        ]
        for left_widget, right_widget, base_row in row_pairs:
            target_row = base_row + row_shift
            layout.addWidget(left_widget, target_row, 0)
            layout.addWidget(right_widget, target_row, 1)

    def _on_marker_color_clicked(self):
        """Prompt for a colour and apply it to the scatter markers."""
        from qtpy.QtWidgets import QColorDialog

        color = QColorDialog.getColor(parent=self)
        if color.isValid():
            hex_color = color.name()
            self.plotter_inputs_widget.marker_color_button.setStyleSheet(
                f"background-color: {hex_color};"
            )
            self._marker_color = hex_color
            self._update_setting_in_metadata('marker_color', hex_color)
            if not self._updating_settings:
                self._update_scatter_colormap()

    def _update_scatter_colormap(self):
        """Recolour the scatter artist to the current single marker colour."""
        current_color = getattr(self, '_marker_color', '#1f77b4')

        new_cmap = ListedColormap([current_color])

        if hasattr(self, 'canvas_widget') and self.canvas_widget is not None:
            scatter_artist = self.canvas_widget.artists.get('SCATTER')
            if scatter_artist is not None:
                scatter_artist.color = current_color
                if (
                    not hasattr(self, '_last_scatter_color_indices')
                    or self._last_scatter_color_indices is None
                    or (
                        isinstance(
                            self._last_scatter_color_indices,
                            (int, np.integer),
                        )
                        and self._last_scatter_color_indices == 0
                    )
                ):
                    scatter_artist.overlay_colormap = new_cmap
                scatter_artist._colorize(scatter_artist.color_indices)
            if hasattr(self.canvas_widget, 'figure') and hasattr(
                self.canvas_widget.figure, 'canvas'
            ):
                self.canvas_widget.figure.canvas.draw_idle()

    def _on_colormap_changed(self):
        """Callback for colormap change."""
        colormap = self.plotter_inputs_widget.colormap_combobox.currentText()
        if self.plot_type == 'HISTOGRAM2D':
            if colormap == "Select color...":
                self._histogram_style = 'solid'
                self._update_setting_in_metadata(
                    'histogram_style', self._histogram_style
                )
                self.plotter_inputs_widget.contour_single_color_button.setVisible(
                    True
                )
                self._update_single_contour_color_button()
            else:
                self._histogram_style = 'colormap'
                self._histogram_colormap_name = colormap
                self._update_setting_in_metadata(
                    'histogram_style', self._histogram_style
                )
                self._update_setting_in_metadata(
                    'colormap', self._histogram_colormap_name
                )
                self.plotter_inputs_widget.contour_single_color_button.setVisible(
                    False
                )

            if not self._updating_settings:
                self.refresh_current_plot()
            return

        if (
            self.plot_type == 'CONTOUR'
            and not self._has_multiple_selected_layers()
        ):
            if colormap == "Select color...":
                self._single_contour_style = 'solid'
                self._update_setting_in_metadata(
                    'contour_single_style', self._single_contour_style
                )
                self.plotter_inputs_widget.contour_single_color_button.setVisible(
                    True
                )
                self._update_single_contour_color_button()
            else:
                self._single_contour_style = 'colormap'
                self._single_contour_colormap = colormap
                self._update_setting_in_metadata(
                    'contour_single_style', self._single_contour_style
                )
                self._update_setting_in_metadata(
                    'contour_single_colormap', self._single_contour_colormap
                )
                self.plotter_inputs_widget.contour_single_color_button.setVisible(
                    False
                )

            if not self._updating_settings:
                self.refresh_current_plot()
            return

        self._update_setting_in_metadata('colormap', colormap)
        if not self._updating_settings and (
            self.plot_type == 'HISTOGRAM2D' or self.plot_type == 'CONTOUR'
        ):
            self.refresh_current_plot()

    def _on_bins_changed(self, value):
        """Callback for bins change.

        Debounced to avoid excessive updates while user is still adjusting.
        The actual processing happens in _process_bins_change.
        """
        self._update_setting_in_metadata('number_of_bins', value)
        if not self._updating_settings:
            # Start/restart timer - will fire after user stops changing value
            self._bins_timer.stop()
            self._bins_timer.start()

    def _process_bins_change(self):
        """Process bins change after debounce timer expires."""
        if self._is_closing or not self._has_plot_type_controls():
            return
        self.refresh_current_plot()

    def _refresh_plot_safely_for_log_scale(self):
        """Refresh plot while suppressing known log-normalization warning.

        The warning can also be emitted during transitions when toggling
        log scale off (artist state updates happen within a refresh cycle),
        so we filter it unconditionally for this refresh path.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Log normalization applied to color indices*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Attempt to set non-positive ylim on a log-scaled axis will be ignored*",
                category=UserWarning,
            )
            self.refresh_current_plot()

    def _on_log_scale_changed(self, checked):
        """Callback for log scale change."""
        self._update_setting_in_metadata('log_scale', bool(checked))
        if not self._updating_settings and self.plot_type == 'HISTOGRAM2D':
            self._refresh_plot_safely_for_log_scale()

    def _on_white_background_changed(self, checked):
        """Callback for white background checkbox change."""
        self._update_setting_in_metadata('white_background', bool(checked))
        if not self._updating_settings:
            self.plotter_inputs_widget.white_background_checkbox.setChecked(
                bool(checked)
            )
            self.set_axes_labels()
            self._update_plot_bg_color()

            if self.toggle_semi_circle:
                self._update_semi_circle_plot(self.canvas_widget.axes)
            else:
                self._update_polar_plot(self.canvas_widget.axes, visible=True)

            self.canvas_widget.figure.canvas.draw_idle()
            self._refresh_plot_safely_for_log_scale()

    def on_white_background_changed(self):
        """Callback function when the white background checkbox is toggled."""
        self.set_axes_labels()
        if self.toggle_semi_circle:
            self._update_semi_circle_plot(self.canvas_widget.axes)
        else:
            self._update_polar_plot(self.canvas_widget.axes, visible=True)
        self.canvas_widget.figure.canvas.draw_idle()

        self._refresh_plot_safely_for_log_scale()

    @property
    def white_background(self):
        """Gets the white background value from the white background checkbox.

        Returns
        -------
        bool
            The white background value.
        """
        return self.plotter_inputs_widget.white_background_checkbox.isChecked()

    @white_background.setter
    def white_background(self, value: bool):
        """Sets the white background value from the white background checkbox."""
        self.plotter_inputs_widget.white_background_checkbox.setChecked(value)
        self.set_axes_labels()
        self._refresh_plot_safely_for_log_scale()

    def _create_calibration_tab(self):
        """Create the Calibration tab."""
        self.calibration_tab = CalibrationWidget(self.viewer, parent=self)
        self.tab_widget.addTab(self.calibration_tab, "Calibration")
        self.calibration_tab.calibration_widget.frequency_input.editingFinished.connect(
            lambda: self._broadcast_frequency_value_across_tabs(
                self.calibration_tab.calibration_widget.frequency_input.text()
            )
        )

    def _create_filter_tab(self):
        """Create the Filtering and Thresholding tab."""
        self.filter_tab = FilterWidget(self.viewer, parent=self)
        self.tab_widget.addTab(self.filter_tab, "Filter")

    def _create_selection_tab(self):
        """Create the Cursor selection tab."""
        self.selection_tab = SelectionWidget(self.viewer, parent=self)
        self.tab_widget.addTab(self.selection_tab, "Selection")

    def _create_components_tab(self):
        """Create the Components tab."""
        self.components_tab = ComponentsWidget(self.viewer, parent=self)
        self.tab_widget.addTab(self.components_tab, "Components")

        # Wrap the histogram in a HistogramDockWidget and add to shared stack
        self.components_histogram_dock_widget = HistogramDockWidget(
            self.components_tab.histogram_widget,
            title="Components Histogram & Statistics",
        )

        # Which components are plotted is chosen with the "Show in histogram
        # and statistics" toggle on each component card in the Components tab.
        self._components_hist_page_idx = self._histogram_stack.addWidget(
            self.components_histogram_dock_widget
        )

        # Create the matching statistics dock and link it
        self.components_statistics_dock_widget = StatisticsDockWidget(
            self.components_tab.histogram_widget,
            title="Components Statistics",
        )

        self._components_stats_page_idx = self._statistics_stack.addWidget(
            self.components_statistics_dock_widget
        )
        self.components_histogram_dock_widget.link_statistics_dock(
            self.components_statistics_dock_widget
        )

    def _create_phasor_mapping_tab(self):
        """Create the Phasor Mapping tab."""
        self.phasor_mapping_tab = PhasorMappingWidget(self.viewer, parent=self)
        self.tab_widget.addTab(self.phasor_mapping_tab, "Phasor Mapping")

        # Wrap the histogram in a HistogramDockWidget and add to shared stack
        self.phasor_map_histogram_dock_widget = HistogramDockWidget(
            self.phasor_mapping_tab.histogram_widget,
            title="Output Histogram & Statistics",
        )

        self._phasor_map_hist_page_idx = self._histogram_stack.addWidget(
            self.phasor_map_histogram_dock_widget
        )

        # Create the matching statistics dock and link it
        self.phasor_map_statistics_dock_widget = StatisticsDockWidget(
            self.phasor_mapping_tab.histogram_widget,
            title="Output Statistics",
        )
        self._phasor_map_stats_page_idx = self._statistics_stack.addWidget(
            self.phasor_map_statistics_dock_widget
        )
        self.phasor_map_histogram_dock_widget.link_statistics_dock(
            self.phasor_map_statistics_dock_widget
        )
        self.phasor_mapping_tab.frequency_input.editingFinished.connect(
            lambda: self._broadcast_frequency_value_across_tabs(
                self.phasor_mapping_tab.frequency_input.text()
            )
        )
        self.phasor_mapping_tab.outputTypeChanged.connect(
            lambda _: self._update_histogram_dock_visibility(
                self.tab_widget.currentWidget()
            )
        )

    def _create_fret_tab(self):
        """Create the FRET tab."""
        self.fret_tab = FretWidget(self.viewer, parent=self)
        self.tab_widget.addTab(self.fret_tab, "FRET")

        # Wrap the histogram in a HistogramDockWidget and add to shared stack
        self.fret_histogram_dock_widget = HistogramDockWidget(
            self.fret_tab.histogram_widget,
            title="FRET Histogram & Statistics",
        )
        self._fret_hist_page_idx = self._histogram_stack.addWidget(
            self.fret_histogram_dock_widget
        )

        # Create the matching statistics dock and link it
        self.fret_statistics_dock_widget = StatisticsDockWidget(
            self.fret_tab.histogram_widget,
            title="FRET Statistics",
        )
        self._fret_stats_page_idx = self._statistics_stack.addWidget(
            self.fret_statistics_dock_widget
        )
        self.fret_histogram_dock_widget.link_statistics_dock(
            self.fret_statistics_dock_widget
        )

        self.fret_tab.frequency_input.editingFinished.connect(
            lambda: self._broadcast_frequency_value_across_tabs(
                self.fret_tab.frequency_input.text()
            )
        )
        self.harmonic_spinbox.valueChanged.connect(
            self.fret_tab._on_harmonic_changed
        )

    def _create_parameters_tab(self):
        """Create the Parameters tab, with its histogram and statistics."""
        self.parameters_tab = ParametersWidget(self.viewer, parent=self)
        self.tab_widget.addTab(self.parameters_tab, "Parameters")
        self.parameters_histogram_dock_widget = HistogramDockWidget(
            self.parameters_tab.histogram_widget,
            title="Parameters Histogram & Statistics",
        )
        self._parameters_hist_page_idx = self._histogram_stack.addWidget(
            self.parameters_histogram_dock_widget
        )
        self.parameters_statistics_dock_widget = StatisticsDockWidget(
            self.parameters_tab.histogram_widget,
            title="Parameters Statistics",
        )
        self._parameters_stats_page_idx = self._statistics_stack.addWidget(
            self.parameters_statistics_dock_widget
        )
        self.parameters_histogram_dock_widget.link_statistics_dock(
            self.parameters_statistics_dock_widget
        )

    @property
    def harmonic(self):
        """Gets or sets the harmonic value from the harmonic spinbox.

        Returns
        -------
        int
            The harmonic value.
        """
        return self.harmonic_spinbox.value()

    @harmonic.setter
    def harmonic(self, value: int):
        """Sets the harmonic value from the harmonic spinbox."""
        if value < 1:
            notifications.WarningNotification(
                "Harmonic value should be greater than 0. Setting to 1."
            )
            value = 1
        self.harmonic_spinbox.setValue(value)

    @property
    def toggle_semi_circle(self):
        """Gets whether the semicircle (not full circle) is being displayed.

        The UI toggle is a 'Full Polar Plot' toggle (ON = full circle,
        OFF = semicircle). Internally, True means 'semicircle is active',
        so we invert the checkbox state.

        Returns
        -------
        bool
            True if the semicircle is displayed, False if the full circle.
        """
        return not self.plotter_inputs_widget.semi_circle_checkbox.isChecked()

    @toggle_semi_circle.setter
    def toggle_semi_circle(self, value: bool):
        """Sets whether the semicircle (True) or full circle (False) is shown.

        The UI toggle is inverted: checkbox ON = full circle (value=False),
        checkbox OFF = semicircle (value=True).
        """
        # Invert: checkbox ON means full circle (not semicircle)
        self.plotter_inputs_widget.semi_circle_checkbox.setChecked(not value)
        if value:
            self._update_polar_plot(self.canvas_widget.axes, visible=False)
            self._update_semi_circle_plot(self.canvas_widget.axes)
        else:
            self._update_semi_circle_plot(
                self.canvas_widget.axes, visible=False
            )
            self._update_polar_plot(self.canvas_widget.axes)
        self._enforce_axes_aspect()

    def on_toggle_semi_circle(self, state):
        """Callback function when the semi circle checkbox is toggled.

        This function updates the `toggle_semi_circle` attribute with the
        checked status of the checkbox. And it displays either the universal
        semi-circle or the full polar plot in the canvas widget.

        """
        self.toggle_semi_circle = state

    def _update_polar_plot(self, ax, visible=True, alpha=0.5):
        """Generate the polar plot in the canvas widget."""
        line_color = 'black' if self.white_background else 'white'

        if len(self.polar_plot_artist_list) > 0:
            for artist in self.polar_plot_artist_list:
                artist.set_visible(visible)
                artist.set_alpha(alpha)
                artist.set_color(line_color)
        else:
            self.polar_plot_artist_list.append(
                ax.add_line(
                    Line2D(
                        [-1, 1],
                        [0, 0],
                        linestyle="-",
                        linewidth=1,
                        color=line_color,
                        visible=visible,
                        alpha=alpha,
                    )
                )
            )
            self.polar_plot_artist_list.append(
                ax.add_line(
                    Line2D(
                        [0, 0],
                        [-1, 1],
                        linestyle="-",
                        linewidth=1,
                        color=line_color,
                        visible=visible,
                        alpha=alpha,
                    )
                )
            )
            circle = Circle(
                (0, 0),
                1,
                fill=False,
                color=line_color,
                visible=visible,
                alpha=alpha,
            )
            self.polar_plot_artist_list.append(ax.add_patch(circle))
            for r in (1 / 3, 2 / 3):
                circle = Circle(
                    (0, 0),
                    r,
                    fill=False,
                    color=line_color,
                    visible=visible,
                    alpha=alpha,
                )
                self.polar_plot_artist_list.append(ax.add_patch(circle))
            for a in (3, 6):
                x = math.cos(math.pi / a)
                y = math.sin(math.pi / a)
                self.polar_plot_artist_list.append(
                    ax.add_line(
                        Line2D(
                            [-x, x],
                            [-y, y],
                            linestyle=":",
                            linewidth=0.5,
                            color=line_color,
                            visible=visible,
                            alpha=alpha,
                        )
                    )
                )
                self.polar_plot_artist_list.append(
                    ax.add_line(
                        Line2D(
                            [-x, x],
                            [y, -y],
                            linestyle=":",
                            linewidth=0.5,
                            color=line_color,
                            visible=visible,
                            alpha=alpha,
                        )
                    )
                )
        return ax

    def _update_semi_circle_plot(self, ax, visible=True, alpha=0.5, zorder=3):
        """Generate FLIM universal semi-circle plot."""
        line_color = 'black' if self.white_background else 'white'

        if len(self.semi_circle_plot_artist_list) > 0:
            for artist in self.semi_circle_plot_artist_list:
                artist.remove()
            self.semi_circle_plot_artist_list.clear()

        if visible:
            angles = np.linspace(0, np.pi, 180)
            x = (np.cos(angles) + 1) / 2
            y = np.sin(angles) / 2
            self.semi_circle_plot_artist_list.append(
                ax.plot(
                    x,
                    y,
                    color=line_color,
                    alpha=alpha,
                    visible=visible,
                    zorder=zorder,
                )[0]
            )

            self._add_lifetime_ticks_to_semicircle(ax, visible, alpha, zorder)

        self._update_lifetime_tick_size_visibility()
        return ax

    def _add_lifetime_ticks_to_semicircle(
        self, ax, visible=True, alpha=0.5, zorder=3
    ):
        """Add lifetime ticks to the semicircle plot based on frequency."""
        frequency = self._get_frequency_from_layer()
        if frequency is None:
            return

        effective_frequency = frequency * self.harmonic

        tick_color = 'black' if self.white_background else 'darkgray'
        tick_scale = self._lifetime_tick_size()

        lifetimes = [0.0]

        # Add powers of 2 that result in S coordinates >= 0.18
        for t in range(-8, 32):
            lifetime_val = 2**t
            try:
                g_pos, s_pos = phasor_from_lifetime(
                    effective_frequency, lifetime_val
                )
                if s_pos >= 0.18:
                    lifetimes.append(lifetime_val)
            except Exception:  # noqa: BLE001
                continue

        for _i, lifetime in enumerate(lifetimes):
            if lifetime == 0:
                g_pos, s_pos = 1.0, 0.0
            else:
                g_pos, s_pos = phasor_from_lifetime(
                    effective_frequency, lifetime
                )

            center_x, center_y = 0.5, 0.0
            dx = g_pos - center_x
            dy = s_pos - center_y
            length = np.sqrt(dx**2 + dy**2)
            if length > 0:
                dx_norm = dx / length
                dy_norm = dy / length
            else:
                dx_norm = 1.0
                dy_norm = 0.0

            tick_length = 0.03
            tick_start_x = g_pos
            tick_start_y = s_pos
            tick_end_x = g_pos + tick_length * dx_norm
            tick_end_y = s_pos + tick_length * dy_norm

            tick_line = ax.plot(
                [tick_start_x, tick_end_x],
                [tick_start_y, tick_end_y],
                color=tick_color,
                linewidth=1.5,
                alpha=alpha,
                visible=visible,
                zorder=zorder + 1,
                clip_on=True,
            )[0]
            tick_line.set_clip_path(ax.patch)
            self.semi_circle_plot_artist_list.append(tick_line)

            label_text = "0" if lifetime == 0 else f"{lifetime:g}"

            label_offset = 0.08
            label_x = g_pos + label_offset * dx_norm
            label_y = s_pos + label_offset * dy_norm

            text_color = tick_color

            side = (
                self.canvas_widget.width()
                if hasattr(self, 'canvas_widget')
                else 300
            )
            label_fontsize = self._compute_font_size(side) * 0.75 * tick_scale
            label = ax.text(
                label_x,
                label_y,
                label_text,
                fontsize=label_fontsize,
                ha='center',
                va='center',
                color=text_color,
                alpha=alpha,
                visible=visible,
                zorder=zorder + 1,
                clip_on=True,
            )
            label.set_clip_path(ax.patch)
            self.semi_circle_plot_artist_list.append(label)

    def _get_frequency_from_layer(self):
        """Get the primary layer's frequency, including an unsaved edit."""
        layer_name = (
            self.image_layer_with_phasor_features_combobox.currentText()
        )
        if layer_name == "" or layer_name not in self.viewer.layers:
            return None
        layer = self.viewer.layers[layer_name]
        frequency = self.settings_store.get(layer, "frequency")
        if frequency is None:
            return None
        try:
            return float(frequency)
        except (ValueError, TypeError):
            return None

    def _sync_frequency_inputs_from_metadata(self):
        """Sync frequency and reference lifetime inputs with metadata."""
        layer_name = (
            self.image_layer_with_phasor_features_combobox.currentText()
        )
        if not layer_name or layer_name not in self.viewer.layers:
            self._broadcast_frequency_value_across_tabs("")
            self._set_calibration_lifetime_from_metadata("")
            return

        layer = self.viewer.layers[layer_name]
        frequency = self._as_frequency(
            self.settings_store.get(layer, 'frequency')
        )
        reference_lifetime = self.settings_store.get(
            layer, 'reference_lifetime_ns'
        )

        if frequency is not None:
            self._broadcast_frequency_value_across_tabs(str(frequency))
        else:
            self._broadcast_frequency_value_across_tabs("")

        if reference_lifetime is not None:
            self._set_calibration_lifetime_from_metadata(
                str(reference_lifetime)
            )
        else:
            self._set_calibration_lifetime_from_metadata("")

    def _set_calibration_lifetime_from_metadata(self, value):
        """Set Calibration tab reference lifetime without feedback loops."""
        field = (
            self.calibration_tab.calibration_widget.lifetime_line_edit_widget
        )
        field.blockSignals(True)
        field.setText(value)
        field.blockSignals(False)
        if hasattr(self.calibration_tab, '_refresh_calibrate_button'):
            self.calibration_tab._refresh_calibrate_button()

    def _broadcast_frequency_value_across_tabs(self, value):
        """
        Broadcast the frequency value to all relevant input fields and update semicircle.
        """
        frequency = None
        if value and value.strip():
            try:
                frequency = float(value)
            except (TypeError, ValueError):
                return
            if not np.isfinite(frequency) or frequency <= 0:
                return

        self.calibration_tab.calibration_widget.frequency_input.blockSignals(
            True
        )
        self.phasor_mapping_tab.frequency_input.blockSignals(True)
        self.fret_tab.frequency_input.blockSignals(True)

        if frequency is not None:
            # An unsaved edit of the primary layer: it is stored when an
            # analysis that needs it runs (see ``commit_frequency``).
            self.stage_setting('frequency', frequency)

        self.calibration_tab.calibration_widget.frequency_input.setText(value)
        self.phasor_mapping_tab.frequency_input.setText(value)
        self.fret_tab.frequency_input.setText(value)

        self.calibration_tab.calibration_widget.frequency_input.blockSignals(
            False
        )
        self.phasor_mapping_tab.frequency_input.blockSignals(False)
        self.fret_tab.frequency_input.blockSignals(False)

        self.components_tab._update_lifetime_inputs_visibility()

        if self.toggle_semi_circle:
            self._update_semi_circle_plot(self.canvas_widget.axes)
            self.canvas_widget.figure.canvas.draw_idle()

    def _redefine_axes_limits(self, ensure_full_circle_displayed=True):
        """
        Redefine axes limits based on the data plotted in the canvas widget.

        Parameters
        ----------
        ensure_full_circle_displayed : bool, optional
            Whether to ensure the full circle is displayed in the canvas widget.
            By default True.
        """
        if self._user_axes_limits is not None:
            xlim, ylim = self._user_axes_limits
            self.canvas_widget.axes.set_xlim(xlim)
            self.canvas_widget.axes.set_ylim(ylim)
            self.canvas_widget.figure.canvas.draw_idle()
            return
        if self.toggle_semi_circle:
            self.canvas_widget.axes.set_xlim([-0.1, 1.1])
            self.canvas_widget.axes.set_ylim([-0.1, 0.7])

            if (
                hasattr(self.canvas_widget, 'toolbar')
                and self.canvas_widget.toolbar
            ):
                self.canvas_widget.toolbar.update()
                self.canvas_widget.toolbar.push_current()

            self.canvas_widget.figure.canvas.draw_idle()
            return

        circle_plot_limits = [-1, 1, -1, 1]  # xmin, xmax, ymin, ymax
        active_hist = None
        if (
            self.plot_type == 'CONTOUR'
            and 'CONTOUR' in self.canvas_widget.artists
            and self.canvas_widget.artists['CONTOUR'].histogram is not None
        ):
            active_hist = self.canvas_widget.artists['CONTOUR'].histogram
        elif (
            'HISTOGRAM2D' in self.canvas_widget.artists
            and self.canvas_widget.artists['HISTOGRAM2D'].histogram is not None
        ):
            active_hist = self.canvas_widget.artists['HISTOGRAM2D'].histogram
        elif (
            'CONTOUR' in self.canvas_widget.artists
            and self.canvas_widget.artists['CONTOUR'].histogram is not None
        ):
            active_hist = self.canvas_widget.artists['CONTOUR'].histogram

        if active_hist is not None:
            x_edges = active_hist[1]
            y_edges = active_hist[2]
            plotted_data_limits = [
                x_edges[0],
                x_edges[-1],
                y_edges[0],
                y_edges[-1],
            ]
        else:
            plotted_data_limits = circle_plot_limits
        if not ensure_full_circle_displayed:
            circle_plot_limits = plotted_data_limits

        x_range = np.amax(
            [plotted_data_limits[1], circle_plot_limits[1]]
        ) - np.amin([plotted_data_limits[0], circle_plot_limits[0]])
        y_range = np.amax(
            [plotted_data_limits[3], circle_plot_limits[3]]
        ) - np.amin([plotted_data_limits[2], circle_plot_limits[2]])
        xlim_0 = (
            np.amin([plotted_data_limits[0], circle_plot_limits[0]])
            - 0.1 * x_range
        )
        xlim_1 = (
            np.amax([plotted_data_limits[1], circle_plot_limits[1]])
            + 0.1 * x_range
        )
        ylim_0 = (
            np.amin([plotted_data_limits[2], circle_plot_limits[2]])
            - 0.1 * y_range
        )
        ylim_1 = (
            np.amax([plotted_data_limits[3], circle_plot_limits[3]])
            + 0.1 * y_range
        )

        self.canvas_widget.axes.set_ylim([ylim_0, ylim_1])
        self.canvas_widget.axes.set_xlim([xlim_0, xlim_1])

        if (
            hasattr(self.canvas_widget, 'toolbar')
            and self.canvas_widget.toolbar
        ):
            self.canvas_widget.toolbar.update()
            self.canvas_widget.toolbar.push_current()

        self.canvas_widget.figure.canvas.draw_idle()

    def _update_plot_bg_color(self, color=None):
        """Change the background color of the canvas widget.

        Parameters
        ----------
        color : str, optional
            The color to set the background, by default None.
            If None, the background will be set based on the white_background
            checkbox state.
        """
        if color is None:
            color = "white" if self.white_background else "none"

        if color == "none":
            self.canvas_widget.axes.set_facecolor('none')
            self.canvas_widget.figure.patch.set_facecolor('none')
        else:
            self.canvas_widget.axes.set_facecolor(color)
            self.canvas_widget.figure.patch.set_facecolor('none')

        self.canvas_widget.figure.canvas.draw_idle()

    @property
    def plot_type(self):
        """Gets or sets the plot type from the plot type combobox.

        Returns
        -------
        str
            The plot type.
        """
        return self._get_plot_type_safe()

    @plot_type.setter
    def plot_type(self, value):
        """Sets the plot type from the plot type combobox."""
        if self._is_closing or not self._has_plot_type_controls():
            return
        display_name = self.PLOT_TYPE_DISPLAY_NAMES.get(value, value)
        self.plotter_inputs_widget.plot_type_combobox.setCurrentText(
            display_name
        )

    def _has_plot_type_controls(self):
        """Return True if the plot-type controls are valid Qt objects."""
        try:
            combo = self.plotter_inputs_widget.plot_type_combobox
            combo.currentText()
            return True
        except (AttributeError, RuntimeError):
            return False

    def _get_plot_type_safe(self, default='HISTOGRAM2D'):
        """Safely read plot type while controls may be tearing down."""
        try:
            text = self.plotter_inputs_widget.plot_type_combobox.currentText()
            return self.PLOT_TYPE_KEYS.get(text, text)
        except (AttributeError, RuntimeError):
            return getattr(self, '_current_plot_type', default)

    @property
    def histogram_colormap(self):
        """Gets or sets the histogram colormap from the colormap combobox.

        Returns
        -------
        str
            The colormap name.
        """
        value = self.plotter_inputs_widget.colormap_combobox.currentText()
        if value == "Select color...":
            if self.plot_type == 'HISTOGRAM2D':
                return self._histogram_colormap_name
            return self._single_contour_colormap
        return value

    @histogram_colormap.setter
    def histogram_colormap(self, colormap: str):
        """Sets the histogram colormap from the colormap combobox."""
        if resolve_colormap_by_name(colormap) is None:
            notifications.WarningNotification(
                f"{colormap} is not a valid colormap. Setting to default colormap."
            )
            colormap = self._histogram_colormap.name
        self._histogram_colormap_name = colormap
        self.plotter_inputs_widget.colormap_combobox.setCurrentText(colormap)

    @property
    def histogram_bins(self):
        """Gets the histogram bins from the histogram bins spinbox.

        Returns
        -------
        int
            The histogram bins value.
        """
        return self.plotter_inputs_widget.number_of_bins_spinbox.value()

    @histogram_bins.setter
    def histogram_bins(self, value: int):
        """Sets the histogram bins from the histogram bins spinbox."""
        if value < 2:
            notifications.WarningNotification(
                "Number of bins should be greater than 1. Setting to 10."
            )
            value = 10
        self.plotter_inputs_widget.number_of_bins_spinbox.setValue(value)

    @property
    def histogram_log_scale(self):
        """Gets the histogram log scale from the histogram log scale checkbox.

        Returns
        -------
        bool
            The histogram log scale value.
        """
        return self.plotter_inputs_widget.log_scale_checkbox.isChecked()

    @histogram_log_scale.setter
    def histogram_log_scale(self, value: bool):
        """Sets the histogram log scale from the histogram log scale checkbox."""
        self.plotter_inputs_widget.log_scale_checkbox.setChecked(value)

    @property
    def _contour_collections(self) -> list[Any]:
        """Return active contour collections, delegating to CONTOUR artist if present."""
        contour_artist = getattr(
            getattr(self, "canvas_widget", None), "artists", {}
        ).get("CONTOUR")
        if contour_artist is not None:
            return contour_artist._contour_collections
        return getattr(self, "_contour_collections_storage", [])

    @_contour_collections.setter
    def _contour_collections(self, value: list[Any]):
        self._contour_collections_storage = value
        contour_artist = getattr(
            getattr(self, "canvas_widget", None), "artists", {}
        ).get("CONTOUR")
        if contour_artist is not None and not value:
            contour_artist._contour_collections.clear()

    def _enforce_axes_aspect(self):
        """Ensure the axes aspect is set to 'box' after artist redraws."""
        self._redefine_axes_limits()
        self.canvas_widget.axes.set_aspect(1, adjustable='box')
        self._resize_canvas_to_available_space()
        self.canvas_widget.figure.canvas.draw_idle()

    def _connect_selector_signals(self):
        """Connect selection applied signal from all selectors to enforce axes aspect and track selection."""
        for selector in self.canvas_widget.selectors.values():
            selector.selection_applied_signal.connect(
                self._on_selector_applied
            )

    def _on_selector_applied(self, color_indices):
        """Track color indices applied by canvas selectors and enforce aspect."""
        if self.plot_type == 'HISTOGRAM2D':
            self._last_histogram_color_indices = color_indices
        elif self.plot_type == 'SCATTER':
            self._last_scatter_color_indices = color_indices
        elif self.plot_type == 'CONTOUR':
            self._last_contour_color_indices = color_indices
        self._enforce_axes_aspect()

    def _connect_active_artist_signals(self):
        """Connect signals for the currently active artist only."""
        self._disconnect_all_artist_signals()

        if self.plot_type == 'HISTOGRAM2D':
            self.canvas_widget.artists[
                'HISTOGRAM2D'
            ].color_indices_changed_signal.connect(
                self.selection_tab.manual_selection_changed
            )
        elif self.plot_type == 'SCATTER':
            self.canvas_widget.artists[
                'SCATTER'
            ].color_indices_changed_signal.connect(
                self.selection_tab.manual_selection_changed
            )
        elif (
            self.plot_type == 'CONTOUR'
            and 'CONTOUR' in self.canvas_widget.artists
        ):
            self.canvas_widget.artists[
                'CONTOUR'
            ].color_indices_changed_signal.connect(
                self.selection_tab.manual_selection_changed
            )

    def _disconnect_all_artist_signals(self):
        """Disconnect all artist signals to prevent conflicts."""
        for key in ('SCATTER', 'HISTOGRAM2D', 'CONTOUR'):
            artist = getattr(
                getattr(self, 'canvas_widget', None), 'artists', {}
            ).get(key)
            if artist is not None:
                with contextlib.suppress(TypeError, AttributeError):
                    artist.color_indices_changed_signal.disconnect(
                        self.selection_tab.manual_selection_changed
                    )

    def _notify_tabs_of_renamed_layers(self, renamed_images: dict):
        """Notify all tabs and histogram widgets that image layers were renamed."""
        for old_name, new_name in renamed_images.items():
            # Notify Phasor Mapping Tab
            if hasattr(self, 'phasor_mapping_tab') and self.phasor_mapping_tab:
                if hasattr(self.phasor_mapping_tab, 'rename_layer'):
                    self.phasor_mapping_tab.rename_layer(old_name, new_name)
                if hasattr(
                    self.phasor_mapping_tab, 'histogram_widget'
                ) and hasattr(
                    self.phasor_mapping_tab.histogram_widget, 'rename_dataset'
                ):
                    self.phasor_mapping_tab.histogram_widget.rename_dataset(
                        old_name, new_name
                    )

            # Notify Components Tab
            if hasattr(self, 'components_tab') and self.components_tab:
                if hasattr(self.components_tab, 'rename_layer'):
                    self.components_tab.rename_layer(old_name, new_name)
                if hasattr(
                    self.components_tab, 'histogram_widget'
                ) and hasattr(
                    self.components_tab.histogram_widget, 'rename_dataset'
                ):
                    self.components_tab.histogram_widget.rename_dataset(
                        old_name, new_name
                    )

            # Notify FRET Tab
            if hasattr(self, 'fret_tab') and self.fret_tab:
                if hasattr(self.fret_tab, 'rename_layer'):
                    self.fret_tab.rename_layer(old_name, new_name)
                if hasattr(self.fret_tab, 'histogram_widget') and hasattr(
                    self.fret_tab.histogram_widget, 'rename_dataset'
                ):
                    self.fret_tab.histogram_widget.rename_dataset(
                        old_name, new_name
                    )

            if hasattr(self, 'parameters_tab'):
                self.parameters_tab.rename_layer(old_name, new_name)

            # Notify Filter Tab
            if (
                hasattr(self, 'filter_tab')
                and self.filter_tab
                and hasattr(self.filter_tab, 'histogram_widget')
                and hasattr(self.filter_tab.histogram_widget, 'rename_dataset')
            ):
                self.filter_tab.histogram_widget.rename_dataset(
                    old_name, new_name
                )

    def reset_layer_choices(self):
        """Reset the image layer checkable combobox choices."""
        if getattr(self, '_resetting_layer_choices', False):
            return

        self._resetting_layer_choices = True
        n_layers = len(self.viewer.layers)

        try:
            # Store current selection
            previously_selected = self.get_selected_layer_names()
            previous_primary = self.get_primary_layer_name()
            previous_output_inventory = getattr(
                self, '_analysis_output_inventory', ()
            )
            mask_layer_combobox_current_text = (
                self.mask_layer_combobox.currentText()
            )

            self.image_layers_checkable_combobox.blockSignals(True)
            self.mask_layer_combobox.blockSignals(True)

            self.image_layers_checkable_combobox.clear()
            self.mask_layer_combobox.clear()

            layer_names = [
                layer.name
                for layer in self.viewer.layers
                if isinstance(layer, Image)
                and "G" in layer.metadata
                and "S" in layer.metadata
                and "G_original" in layer.metadata
                and "S_original" in layer.metadata
            ]
            image_layers_by_id = {
                id(layer): layer.name
                for layer in self.viewer.layers
                if isinstance(layer, Image)
            }
            mask_layer_names = [
                layer.name
                for layer in self.viewer.layers
                if isinstance(layer, (Labels, Shapes))
            ]
            mask_layers_by_id = {
                id(layer): layer.name
                for layer in self.viewer.layers
                if isinstance(layer, (Labels, Shapes))
            }

            # If image layers were renamed, update selections and notify tabs
            old_image_layers_by_id = getattr(self, '_image_layers_by_id', {})
            # Only phasor source images: renaming an analysis output (which
            # the tabs do themselves when a component is renamed) is not a
            # source rename.
            phasor_layer_ids = {
                id(layer)
                for layer in self.viewer.layers
                if isinstance(layer, Image)
                and "G" in layer.metadata
                and "S" in layer.metadata
                and "G_original" in layer.metadata
                and "S_original" in layer.metadata
            }
            renamed_images = {
                old_name: new_name
                for layer_id, new_name in image_layers_by_id.items()
                if layer_id in phasor_layer_ids
                and layer_id in old_image_layers_by_id
                and (old_name := old_image_layers_by_id[layer_id]) != new_name
            }
            if renamed_images:
                previously_selected = [
                    renamed_images.get(name, name)
                    for name in previously_selected
                ]
                previous_primary = renamed_images.get(
                    previous_primary, previous_primary
                )
                self._mask_assignments = {
                    renamed_images.get(
                        image_layer_name, image_layer_name
                    ): mask_name
                    for image_layer_name, mask_name in self._mask_assignments.items()
                }
                self._mask_invert_assignments = {
                    renamed_images.get(
                        image_layer_name, image_layer_name
                    ): invert
                    for image_layer_name, invert in self._mask_invert_assignments.items()
                }
                self._notify_tabs_of_renamed_layers(renamed_images)
            self._image_layers_by_id = image_layers_by_id
            current_output_inventory = tuple(
                (id(layer), layer.name)
                for layer in self.viewer.layers
                if self._is_analysis_output_layer(layer)
            )
            self._analysis_output_inventory = current_output_inventory

            # If mask layers were renamed, keep combobox and assignments synced
            # by matching layer object identity across updates.
            old_mask_layers_by_id = getattr(self, '_mask_layers_by_id', {})
            renamed_masks = {
                old_mask_layers_by_id[layer_id]: new_name
                for layer_id, new_name in mask_layers_by_id.items()
                if layer_id in old_mask_layers_by_id
                and old_mask_layers_by_id[layer_id] != new_name
            }
            self._mask_layers_by_id = mask_layers_by_id

            if mask_layer_combobox_current_text in renamed_masks:
                mask_layer_combobox_current_text = renamed_masks[
                    mask_layer_combobox_current_text
                ]

            if renamed_masks:
                self._mask_assignments = {
                    image_layer_name: renamed_masks.get(mask_name, mask_name)
                    for image_layer_name, mask_name in self._mask_assignments.items()
                }

            # Add items to the checkable combobox
            for name in layer_names:
                # Check if this layer was previously selected
                checked = name in previously_selected
                self.image_layers_checkable_combobox.addItem(name, checked)

            explicitly_empty = getattr(
                self, '_explicit_empty_layer_selection', False
            )
            if (
                not previously_selected
                and layer_names
                and not explicitly_empty
            ):
                self.image_layers_checkable_combobox.setCheckedItems(
                    [layer_names[0]]
                )
            elif previous_primary in previously_selected:
                self.image_layers_checkable_combobox.setPrimaryLayer(
                    previous_primary
                )

            self.mask_layer_combobox.addItems(["None"] + mask_layer_names)

            # Check if a mask in use was deleted: the one the selector shows,
            # or one assigned per layer through the assignment dialog.
            mask_layer_was_deleted = (
                mask_layer_combobox_current_text != "None"
                and mask_layer_combobox_current_text not in mask_layer_names
            ) or any(
                mask_name not in mask_layer_names
                for mask_name in self._mask_assignments.values()
            )

            if mask_layer_combobox_current_text in mask_layer_names:
                self.mask_layer_combobox.setCurrentText(
                    mask_layer_combobox_current_text
                )

            # Clean up mask assignments for deleted mask layers or removed image layers
            current_selected = (
                self.image_layers_checkable_combobox.checkedItems()
            )
            self._mask_assignments = {
                k: v
                for k, v in self._mask_assignments.items()
                if k in current_selected and v in mask_layer_names
            }
            self._mask_invert_assignments = {
                k: v
                for k, v in self._mask_invert_assignments.items()
                if k in self._mask_assignments
            }

            self.image_layers_checkable_combobox.blockSignals(False)
            self.mask_layer_combobox.blockSignals(False)

            # Update display text after unblocking signals
            self.image_layers_checkable_combobox._update_display_text()

            # Update mask UI mode (combobox vs button)
            self._update_mask_ui_mode()
            self._update_contour_controls_visibility()

            # If mask layer was deleted, trigger the cleanup
            if mask_layer_was_deleted:
                # Re-apply current mask assignments (deleted ones already removed above)
                selected_layers = self.get_selected_layers()
                if selected_layers and len(current_selected) > 1:
                    # Multi-layer mode: re-apply per-layer assignments
                    all_assignments = {
                        name: self._mask_assignments.get(name, "None")
                        for name in current_selected
                    }
                    self._apply_mask_assignments(all_assignments)
                else:
                    self._on_mask_layer_changed("None")

            # Connect layer name change events for layers we haven't
            # wired up yet. Tracking by ``id(layer)`` avoids the O(N) per
            # add reconnection that previously made bulk layer loads
            # quadratic. We also drop ids of layers that have been
            # removed so the set doesn't grow unbounded.
            current_layer_ids = {
                id(layer)
                for layer in self.viewer.layers
                if isinstance(layer, (Image, Labels, Shapes))
            }
            self._connected_layer_ids.intersection_update(current_layer_ids)

            for layer in self.viewer.layers:
                layer_id = id(layer)
                if layer_id in self._connected_layer_ids:
                    continue
                if isinstance(layer, Image):
                    layer.events.name.connect(self.reset_layer_choices)
                    self._connected_layer_ids.add(layer_id)
                elif isinstance(layer, (Shapes, Labels)):
                    layer.events.name.connect(self.reset_layer_choices)
                    if isinstance(layer, Shapes):
                        layer.events.data.connect(self._on_mask_data_changed)
                    elif isinstance(layer, Labels):
                        layer.events.paint.connect(self._on_mask_data_changed)
                        layer.events.set_data.connect(
                            self._on_mask_data_changed
                        )
                    self._connected_layer_ids.add(layer_id)

            self._mask_layers_by_id = mask_layers_by_id

            # The Components tab lists the layers a concentration reference
            # can be measured on.
            components_tab = getattr(self, 'components_tab', None)
            if components_tab is not None:
                components_tab._refresh_reference_layer_choices()

            new_selected = self.get_selected_layer_names()
            new_primary = self.get_primary_layer_name()
            if (
                new_selected != previously_selected
                or new_primary != previous_primary
                or (not previously_selected and new_selected)
            ):
                self.on_image_layer_changed()
                self._sync_frequency_inputs_from_metadata()
            elif current_output_inventory != previous_output_inventory:
                self._notify_analysis_tabs_layer_selection_changed()

        finally:
            self._resetting_layer_choices = False
        if len(self.viewer.layers) != n_layers:
            # A layer added meanwhile (a restored mask) skipped this reset.
            self.reset_layer_choices()
        self._restore_stored_masks()

    def _restore_stored_masks(self):
        """Restore and apply the mask stored in each newly added layer.

        Opening files with stored masks adds every layer at once but only
        selects the first, so the plotter's selection handling would restore
        just that one. Each layer is handled once, the first time it is seen.
        """
        phasor_layers = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, Image)
            and all(
                key in layer.metadata
                for key in ("G", "S", "G_original", "S_original")
            )
        ]
        self._mask_restored_ids.intersection_update(
            id(layer) for layer in phasor_layers
        )
        for layer in phasor_layers:
            if id(layer) in self._mask_restored_ids:
                continue
            self._mask_restored_ids.add(id(layer))
            if 'mask' not in layer.metadata:
                continue
            invert = bool(layer.metadata.get('mask_invert', False))
            labels = layer.metadata.get('mask_labels')
            # The primary layer was already assigned while it was selected.
            mask_name = self._mask_assignments.get(
                layer.name
            ) or self._restore_stored_mask(layer)
            self._apply_mask_to_phasor_data(
                self.viewer.layers[mask_name],
                layer,
                invert=invert,
                labels=labels,
            )

    @staticmethod
    def _is_analysis_output_layer(layer):
        """Return whether an image layer is an analysis-derived output."""
        if not isinstance(layer, Image):
            return False
        if any(
            key in layer.metadata
            for key in (
                'phasor_component_fraction',
                'phasor_mapping_output',
                'phasor_fret_output',
                PARAMETER_LAYER_TAG,
            )
        ):
            return True
        analysis = split_analysis_layer_name(layer.name)[1]
        return (
            parse_component_analysis_label(analysis) is not None
            or analysis == "FRET efficiency"
            or analysis
            in (
                "Phase",
                "Modulation",
                "Apparent Phase Lifetime",
                "Apparent Modulation Lifetime",
                "Normal Lifetime",
            )
        )

    def on_image_layer_changed(self):
        """Handle changes to the image layer with phasor features.

        When multiple layers are selected, the primary (first) layer is used
        for metadata operations and analysis, while all selected layers
        contribute to the merged plot.

        This is the full handler used for initial load and layer list updates.
        For incremental changes, use _on_primary_layer_changed or
        _on_selection_changed.
        """
        if getattr(self, "_in_on_image_layer_changed", False):
            return
        self._in_on_image_layer_changed = True
        try:
            layer_name = self.get_primary_layer_name()
            # Every tab's layer changes share one scene-graph rebuild.
            with batched_layer_updates(self.viewer):
                self._apply_layer_data(
                    layer_name,
                    reset_zoom=True,
                    sync_frequency=True,
                )
        finally:
            self._in_on_image_layer_changed = False

    def _on_primary_layer_changed(self, new_primary_name):
        """Handle changes to the primary layer only.

        Updates tab UIs to reflect the new primary layer's settings,
        but does NOT automatically run analyses, only restores UI state.

        Parameters
        ----------
        new_primary_name : str
            The name of the new primary layer.
        """
        if getattr(self, "_in_on_primary_layer_changed", False):
            return
        self._in_on_primary_layer_changed = True
        try:
            with batched_layer_updates(self.viewer):
                self._apply_layer_data(
                    new_primary_name,
                    reset_zoom=False,
                    sync_frequency=False,
                )
        finally:
            self._in_on_primary_layer_changed = False

    def _apply_layer_data(
        self, layer_name, *, reset_zoom=False, sync_frequency=False
    ):
        """Shared logic for loading layer data and updating all tabs.

        Parameters
        ----------
        layer_name : str
            Name of the primary layer (empty string means no layer).
        reset_zoom : bool
            If True, reset user-defined zoom to auto-fit new data.
        sync_frequency : bool
            If True, synchronise frequency inputs from metadata.
        """
        selected_layers = self.get_selected_layers()
        self._update_grid_view(selected_layers)

        # Invalidate features cache — layer data changed.
        self._invalidate_features_cache()

        if not layer_name:
            if self._showing_no_layer:
                # Already torn down: the selection was emptied through the
                # combobox and a caller re-applies it.
                return
            self._showing_no_layer = True
            self._g_array = None
            self._s_array = None
            self._g_original_array = None
            self._s_original_array = None
            self._harmonics_array = None
            self._phasor_layer_ndim = None
            self._refresh_timelapse_controls()
            for artist in self.canvas_widget.artists.values():
                artist._remove_artists()
                # ``_remove_artists`` empties ``_mpl_artists`` but leaves
                # ``_color_indices`` populated. biaplotter's ``_colorize``
                # (invoked when the active artist is later switched) then
                # indexes into the now-empty ``_mpl_artists`` and raises
                # ``KeyError``. Clear the stale indices to restore the
                # invariant that an artist with no mpl artists has none.
                artist._color_indices = None
            self._last_histogram_color_indices = None
            self._last_scatter_color_indices = None
            self._remove_colorbar()
            self._clear_all_tab_artists()
            for tab_name in (
                'phasor_mapping_tab',
                'components_tab',
                'fret_tab',
            ):
                tab = getattr(self, tab_name, None)
                if tab is not None:
                    tab._teardown_on_layer_change()
                    tab._restore_on_layer_change()
            self._notify_analysis_tabs_layer_selection_changed()
            self.set_axes_labels()
            self._update_plot_bg_color()
            if self.toggle_semi_circle:
                self._update_semi_circle_plot(self.canvas_widget.axes)
            else:
                self._update_polar_plot(self.canvas_widget.axes)
            self._redefine_axes_limits()
            self.canvas_widget.figure.canvas.draw_idle()
            return

        self._showing_no_layer = False
        layer = self.viewer.layers[layer_name]
        layer_metadata = layer.metadata

        if reset_zoom:
            self._user_axes_limits = None

        self._g_array = layer_metadata.get("G")
        self._s_array = layer_metadata.get("S")
        self._g_original_array = layer_metadata.get("G_original")
        self._s_original_array = layer_metadata.get("S_original")
        self._harmonics_array = layer_metadata.get("harmonics")
        self._phasor_layer_ndim = layer.data.ndim

        self._update_harmonic_bounds(selected_layers)

        # Reset masks
        self._mask_assignments.clear()
        self._mask_invert_assignments.clear()
        self.mask_layer_combobox.blockSignals(True)
        self.mask_layer_combobox.setCurrentText("None")
        self.mask_layer_combobox.blockSignals(False)
        self.mask_invert_checkbox.setChecked(False)
        self.mask_invert_checkbox.setEnabled(False)
        self._update_mask_ui_mode()
        self._update_contour_controls_visibility()

        self._restore_plot_settings_from_metadata()
        self._fill_missing_plot_settings(selected_layers)
        self._refresh_timelapse_controls()

        if sync_frequency:
            self._sync_frequency_inputs_from_metadata()

        if hasattr(self, 'filter_tab'):
            self.filter_tab._on_image_layer_changed()

        if hasattr(self, 'calibration_tab'):
            self.calibration_tab._on_image_layer_changed()

        current_tab = self.tab_widget.currentWidget()

        if hasattr(self, 'selection_tab'):
            self.selection_tab._on_image_layer_changed()

        if hasattr(self, 'phasor_mapping_tab'):
            self.phasor_mapping_tab._teardown_on_layer_change()
            if current_tab is self.phasor_mapping_tab:
                self.phasor_mapping_tab._restore_on_layer_change()
            else:
                self.phasor_mapping_tab._needs_update = True

        if hasattr(self, 'components_tab'):
            self.components_tab._teardown_on_layer_change()
            if current_tab is self.components_tab:
                self.components_tab._restore_on_layer_change()
            else:
                self.components_tab._needs_update = True

        if hasattr(self, 'fret_tab'):
            self.fret_tab._teardown_on_layer_change()
            if current_tab is self.fret_tab:
                self.fret_tab._restore_on_layer_change()
            else:
                self.fret_tab._needs_update = True

        if hasattr(self, 'parameters_tab'):
            self.parameters_tab._on_image_layer_changed()

        self._notify_analysis_tabs_layer_selection_changed()

        # Only the visible tab was restored above; the others were torn down
        # and would autoupdate from stale widget state. They catch up from
        # ``_on_tab_changed`` when the user brings them forward.
        self.request_analysis_autoupdates(tabs=[current_tab])

        self.plot()

        current_tab_index = self.tab_widget.currentIndex()
        self._on_tab_changed(current_tab_index)
        self._refresh_settings_notes()

    def _notify_analysis_tabs_layer_selection_changed(self):
        """Refresh analysis tabs after the source-layer selection changes."""
        for tab_name in (
            'components_tab',
            'phasor_mapping_tab',
            'fret_tab',
            'parameters_tab',
        ):
            tab = getattr(self, tab_name, None)
            callback = getattr(tab, 'on_layer_selection_changed', None)
            if callback is not None:
                callback()

    def _on_selection_changed(self):
        """Handle changes to layer selection (adding/removing layers).

        Debounced to avoid excessive updates while user is still selecting.
        The actual processing happens in _process_layer_selection_change.
        """
        if self._is_closing or not self._has_plot_type_controls():
            return
        self._explicit_empty_layer_selection = bool(
            self.image_layers_checkable_combobox.allItems()
        ) and not bool(self.image_layers_checkable_combobox.checkedItems())
        self._preserve_plot_type_on_restore = self.plot_type == 'CONTOUR'
        self._update_contour_controls_visibility()
        self._layer_selection_timer.stop()
        self._layer_selection_timer.start()

    def _process_layer_selection_change(self):
        """Process layer selection change after debounce timer expires.

        Only updates the phasor plot. Tab UIs are not updated unless
        the primary layer changed (which triggers _on_primary_layer_changed).
        """
        if self._is_closing or not self._has_plot_type_controls():
            return
        if getattr(self, "_in_on_selection_changed", False):
            return
        self._in_on_selection_changed = True
        try:
            # Every tab's layer changes share one scene-graph rebuild.
            with batched_layer_updates(self.viewer):
                selected_layers = self.get_selected_layers()
                self._update_grid_view(selected_layers)
                self._update_contour_controls_visibility()
                self._refresh_timelapse_controls()

                self._notify_analysis_tabs_layer_selection_changed()

                layer_name = self.get_primary_layer_name()
                if not layer_name:
                    if self.plot_type == 'CONTOUR':
                        self._clear_contour_plot()
                        self.canvas_widget.figure.canvas.draw_idle()
                    # No layer is selected, so no center can be: drop the dots
                    # instead of returning before the plot would refresh them.
                    self._update_phasor_centers()
                    return

                self._update_harmonic_bounds(selected_layers)

                if self._user_axes_limits is None and self.has_phasor_data():
                    ax = self.canvas_widget.axes
                    self._user_axes_limits = (ax.get_xlim(), ax.get_ylim())

                self._fill_missing_plot_settings(selected_layers)
                self.plot()
                self._refresh_settings_notes()

        finally:
            self._in_on_selection_changed = False
            self._preserve_plot_type_on_restore = False

    def _update_grid_view(self, selected_layers):
        """Update napari grid view and layer visibility for the selection.

        When multiple layers are selected, enables grid mode; otherwise
        disables it. With the "Grid view" switch off, grid mode is left to
        napari's own button. In every case the napari viewer visibility is
        synced to the selection via
        :meth:`_update_layer_visibility_for_selection` so that only the
        selected intensity layers and their associated analysis layers are
        shown.

        Parameters
        ----------
        selected_layers : list of napari.layers.Image
            List of currently selected layers.
        """
        selected_names = {layer.name for layer in selected_layers}

        # One scene-graph rebuild for the grid switch and every visibility
        # change, instead of one per layer (each walks the whole grid).
        with batched_layer_updates(self.viewer):
            if self._auto_grid_view:
                set_grid_enabled(self.viewer, len(selected_layers) > 1)
            self._update_layer_visibility_for_selection(selected_names)

    def _is_phasor_intensity_layer(self, layer):
        """Return True if ``layer`` is an intensity layer with phasor data."""
        return (
            isinstance(layer, Image)
            and "G" in layer.metadata
            and "S" in layer.metadata
            and "G_original" in layer.metadata
            and "S_original" in layer.metadata
        )

    def _update_layer_visibility_for_selection(self, selected_names):
        """Sync napari layer visibility to the phasor plot selection.

        Shows the selected intensity layers and every analysis layer
        derived from them (components, lifetime, FRET, selections, masks,
        etc.), and hides the non-selected intensity layers together with
        their derived analysis layers.

        Association is determined by napari-phasors' layer naming
        convention: analysis layers are named ``"<intensity layer name without
        [Phasor]> [<analysis>]"``. Layers that are not associated with any phasor
        intensity layer (e.g. unrelated reference layers) are left
        untouched. Redundant writes to ``layer.visible`` are skipped so
        napari does not emit unnecessary redraw events, and the changes are
        batched into a single scene-graph rebuild.

        Parameters
        ----------
        selected_names : set of str
            Names of the currently selected intensity layers.
        """
        intensity_name_set = {
            layer.name
            for layer in self.viewer.layers
            if self._is_phasor_intensity_layer(layer)
        }
        intensity_by_base = {
            phasor_layer_base_name(name): name
            for name in sorted(intensity_name_set)
        }

        def associated_intensity_name(layer_name):
            """Return the intensity layer this layer derives from, or None."""
            base, analysis = split_analysis_layer_name(layer_name)
            if analysis is None:
                return None
            return intensity_by_base.get(base)

        with batched_layer_updates(self.viewer):
            for layer in self.viewer.layers:
                if layer.name in intensity_name_set:
                    desired_visible = layer.name in selected_names
                else:
                    associated = associated_intensity_name(layer.name)
                    if associated is None:
                        # Unrelated layer; leave its visibility untouched.
                        continue
                    desired_visible = associated in selected_names
                set_layer_visible(layer, desired_visible)

    def _get_common_harmonics(self, layers):
        """Get the intersection of harmonics available in all layers.

        Parameters
        ----------
        layers : list of napari.layers.Image
            List of image layers to check.

        Returns
        -------
        np.ndarray or None
            Array of common harmonic values, or None if no common harmonics.
        """
        if not layers:
            return None

        common = None
        for layer in layers:
            harmonics = layer.metadata.get("harmonics")
            if harmonics is None:
                continue
            harmonics = np.atleast_1d(harmonics)
            if common is None:
                common = set(harmonics.tolist())
            else:
                common = common.intersection(set(harmonics.tolist()))

        if common is None or len(common) == 0:
            return None
        return np.array(sorted(common))

    def _update_harmonic_bounds(self, selected_layers):
        """Set harmonic bounds for the current single or multi-layer selection."""
        if not selected_layers:
            return
        if len(selected_layers) > 1:
            harmonics = self._get_common_harmonics(selected_layers)
        else:
            harmonics = selected_layers[0].metadata.get("harmonics")
        if harmonics is None:
            return
        harmonics = np.atleast_1d(harmonics)
        if harmonics.size == 0:
            return
        self.harmonic_spinbox.setRange(
            int(np.min(harmonics)), int(np.max(harmonics))
        )

    @staticmethod
    def _has_filter_or_threshold_settings(layer):
        """Return whether *layer* has a filter or threshold worth reapplying.

        A layer can carry a filter without a threshold (or the other way
        around), and a threshold can consist of an upper bound only, so every
        setting has to be checked independently.
        """
        settings = layer.metadata.get('settings') or {}
        filter_settings = settings.get('filter') or {}
        if filter_settings.get('method') is not None:
            return True
        if settings.get('threshold') is not None:
            return True
        if settings.get('threshold_upper') is not None:
            return True
        if get_mapping_filters(layer):
            return True
        threshold_method = settings.get('threshold_method')
        return threshold_method not in (None, "None")

    @staticmethod
    def _filter_params_from_settings(layer):
        """Build filter/threshold parameters from *layer*'s own settings.

        The Filter tab widgets only ever hold the primary layer's values, so
        they cannot be used to restore a selection of layers that were
        filtered differently (e.g. several files read back from OME-TIFF).
        """
        settings = layer.metadata.get('settings') or {}
        filter_settings = settings.get('filter') or {}
        method = filter_settings.get('method')
        size = repeat = sigma = levels = harmonics = None

        if method == 'median':
            size = int(filter_settings.get('size', 3))
            repeat = int(filter_settings.get('repeat', 1))
            if repeat <= 0:
                method = None
        elif method == 'wavelet':
            harmonics = layer.metadata.get('harmonics')
            if harmonics is not None and validate_harmonics_for_wavelet(
                harmonics
            ):
                sigma = float(filter_settings.get('sigma', 2.0))
                levels = int(filter_settings.get('levels', 1))
            else:
                method = None
                harmonics = None
        elif method is not None:
            method = None

        return {
            'threshold': settings.get('threshold'),
            'threshold_upper': settings.get('threshold_upper'),
            'threshold_method': settings.get('threshold_method'),
            'filter_method': method,
            'size': size,
            'repeat': repeat,
            'sigma': sigma,
            'levels': levels,
            'harmonics': harmonics,
        }

    def _reapply_filter_and_threshold(self, selected_layers):
        """Reapply the stored filter/threshold after a mask change.

        Masking restores the original phasor data first, which also undoes any
        filter and threshold the user had applied, so they have to be applied
        again on top of the mask. Each layer is restored from its *own*
        settings, so layers filtered differently keep their own processing.
        """
        self.filter_tab._on_image_layer_changed()
        if not selected_layers:
            return

        layer_params = [
            (layer, self._filter_params_from_settings(layer))
            for layer in selected_layers
            if self._has_filter_or_threshold_settings(layer)
        ]
        if not layer_params:
            return

        errors = apply_filter_and_threshold_to_layers(layer_params)
        failed = [
            (layer.name, error)
            for (layer, _), error in zip(layer_params, errors, strict=True)
            if isinstance(error, BaseException)
        ]
        if failed:
            details = "\n".join(
                f"  \u2022 {name}: {error}" for name, error in failed
            )
            notifications.show_error(
                f"Could not filter {len(failed)} layer(s):\n{details}"
            )

        # The metric filter stack is not reapplied here: it is part of
        # ``compute_filter_and_threshold``, which every layer above just went
        # through. ``_has_filter_or_threshold_settings`` counts a stack as a
        # reason to rebuild, so a layer whose only processing is a metric
        # filter is in the list too.
        self.refresh_phasor_data()

    def _restore_original_phasor_data(self, image_layer):
        """Restore original G, S, and image data from backups.

        Parameters
        ----------
        image_layer : napari.layers.Image
            The image layer to restore data for.
        """
        image_layer.metadata['G'] = image_layer.metadata['G_original']
        image_layer.metadata['S'] = image_layer.metadata['S_original']
        image_layer.data = image_layer.metadata["original_mean"].copy()
        self._invalidate_features_cache()

    def _apply_mask_to_phasor_data(
        self, mask_layer, image_layer, invert=False, labels=None
    ):
        """Apply mask to phasor data by setting values outside mask to NaN.

        Parameters
        ----------
        mask_layer : napari.layers.Labels or napari.layers.Shapes
            The mask layer to apply.
        image_layer : napari.layers.Image
            The image layer to store mask metadata.
        invert : bool
            If True, invert the mask so pixels inside the mask
            are excluded instead of those outside.
        labels : list of int, optional
            Labels whose pixels are considered valid (non-NaN). ``None``
            means all non-zero pixels are valid. An empty list means no
            masking is applied (all pixels shown).
        """
        if isinstance(mask_layer, Shapes) and len(mask_layer.data) > 0:
            mask_data = mask_layer.to_labels(
                labels_shape=image_layer.data.shape
            )
        elif isinstance(mask_layer, Labels):
            if not invert and not mask_layer.data.any():
                return
            mask_data = mask_layer.data
        else:
            return

        self._apply_mask_array_to_phasor_data(
            mask_data, image_layer, invert=invert, labels=labels
        )
        if isinstance(mask_layer, Shapes):
            # Kept so an OME-TIFF export can restore the editable shapes.
            image_layer.metadata['mask_shapes'] = {
                'data': [np.asarray(v).copy() for v in mask_layer.data],
                'shape_type': list(mask_layer.shape_type),
            }

    def _apply_mask_array_to_phasor_data(
        self, mask_data, image_layer, invert=False, labels=None
    ):
        """Apply a mask *array* to phasor data, setting outside pixels to NaN.

        Stores the mask (and its invert/labels selection) in the image layer's
        metadata and masks ``image_layer.data`` together with the ``G``/``S``
        phasor coordinates. This is the array-based core shared by
        :meth:`_apply_mask_to_phasor_data` and by mask copying between layers.

        Parameters
        ----------
        mask_data : numpy.ndarray
            2-D label array matching ``image_layer.data`` (a pixel is inside
            the mask when its value is non-zero / in ``labels``).
        image_layer : napari.layers.Image
            The image layer to store mask metadata on and mask.
        invert : bool
            If True, invert the mask so pixels inside the mask are excluded.
        labels : list of int, optional
            Labels whose pixels are considered valid. ``None`` means all
            non-zero pixels are valid; an empty list means no masking.
        """
        mask_data = np.asarray(mask_data)
        image_layer.metadata['mask'] = mask_data.copy()
        image_layer.metadata['mask_invert'] = invert
        # Only a Shapes mask has vertices; it sets them again after this.
        # Removing a mask removes 'mask', which makes them unused.
        image_layer.metadata.pop('mask_shapes', None)
        if labels is not None:
            image_layer.metadata['mask_labels'] = labels
        elif 'mask_labels' in image_layer.metadata:
            del image_layer.metadata['mask_labels']

        if labels is not None:
            if len(labels) > 0:
                if invert:
                    mask_invalid = np.isin(mask_data, labels)
                else:
                    mask_invalid = ~np.isin(mask_data, labels)
            else:
                # No labels selected -> display data as if it was without a mask
                mask_invalid = np.zeros(mask_data.shape, dtype=bool)
        else:
            # No label selection (labels is None): all non-zero pixels are valid
            mask_invalid = mask_data > 0 if invert else mask_data <= 0

        image_layer.data = np.where(mask_invalid, np.nan, image_layer.data)

        g_array = image_layer.metadata['G']
        s_array = image_layer.metadata['S']

        if g_array.ndim > image_layer.data.ndim:
            mask_invalid_expanded = mask_invalid[np.newaxis, ...]
            image_layer.metadata['G'] = np.where(
                mask_invalid_expanded, np.nan, g_array
            )
            image_layer.metadata['S'] = np.where(
                mask_invalid_expanded, np.nan, s_array
            )
        else:
            image_layer.metadata['G'] = np.where(mask_invalid, np.nan, g_array)
            image_layer.metadata['S'] = np.where(mask_invalid, np.nan, s_array)

        self._invalidate_features_cache()

    def _copy_mask_from_layer(self, source_layer, target_layer):
        """Copy the mask of ``source_layer`` onto ``target_layer`` and apply it.

        Mirrors assigning the source's mask *layer* to the target: the mask
        layer the source used is re-applied to the target (re-rasterizing it to
        the target's own shape), and the invert / label selection is carried
        over. Copying the mask layer rather than the source's rasterized array
        is what lets a Shapes mask — or any mask shared by differently sized
        images — be applied correctly to the target.

        If the source has no mask, any mask on the target is removed so the
        target ends up matching the (unmasked) source.

        Returns
        -------
        bool
            True if a mask was copied, False otherwise.
        """
        if 'mask' not in source_layer.metadata:
            # Source is unmasked: clear any mask currently on the target.
            self._restore_original_phasor_data(target_layer)
            for key in ('mask', 'mask_invert', 'mask_labels'):
                target_layer.metadata.pop(key, None)
            self._mask_assignments.pop(target_layer.name, None)
            self._mask_invert_assignments.pop(target_layer.name, None)
            self._mask_label_assignments.pop(target_layer.name, None)
            return False

        source_mask = np.asarray(source_layer.metadata['mask'])
        invert = bool(source_layer.metadata.get('mask_invert', False))
        labels = source_layer.metadata.get('mask_labels', None)

        # Identify the mask *layer* the source used (by matching its stored,
        # source-shaped mask). Re-applying that layer re-rasterizes it to the
        # target's shape, so Shapes masks and differently sized targets work.
        mask_layer = self._find_mask_layer_for(source_mask, source_layer)

        self._restore_original_phasor_data(target_layer)

        if mask_layer is not None:
            if isinstance(
                mask_layer, Labels
            ) and mask_layer.data.shape != tuple(target_layer.data.shape):
                notifications.WarningNotification(
                    f"Mask layer '{mask_layer.name}' "
                    f"{tuple(mask_layer.data.shape)} does not match layer "
                    f"'{target_layer.name}' {tuple(target_layer.data.shape)}; "
                    "mask not copied to this layer."
                )
                return False
            self._apply_mask_to_phasor_data(
                mask_layer, target_layer, invert=invert, labels=labels
            )
            mask_layer_name = mask_layer.name
        else:
            # No matching mask layer in the viewer (e.g. it was deleted): fall
            # back to the source's raster, which only fits a same-shaped target.
            if source_mask.shape != tuple(target_layer.data.shape):
                notifications.WarningNotification(
                    f"Source mask {source_mask.shape} does not match layer "
                    f"'{target_layer.name}' {tuple(target_layer.data.shape)} "
                    "and its mask layer is unavailable; mask not copied."
                )
                return False
            self._apply_mask_array_to_phasor_data(
                source_mask, target_layer, invert=invert, labels=labels
            )
            mask_layer_name = self._create_mask_layer_from_array(
                source_mask, target_layer
            )

        self._mask_assignments[target_layer.name] = mask_layer_name
        self._mask_invert_assignments[target_layer.name] = invert
        self._mask_label_assignments[target_layer.name] = labels
        return True

    def _find_mask_layer_for(self, mask_data, reference_layer):
        """Return the viewer mask layer whose pixels equal ``mask_data``.

        ``mask_data`` is the mask as stored on ``reference_layer`` (rasterized
        at that layer's shape), so Shapes candidates are rasterized to the same
        shape for comparison. Returns the matching ``Labels``/``Shapes`` layer,
        or ``None`` if no layer matches.
        """
        mask_data = np.asarray(mask_data)
        for mask_l in self.viewer.layers:
            if not isinstance(mask_l, (Labels, Shapes)):
                continue
            if isinstance(mask_l, Shapes):
                if len(mask_l.data) == 0:
                    continue
                existing = mask_l.to_labels(
                    labels_shape=reference_layer.data.shape
                )
            else:
                existing = mask_l.data
            if np.array_equal(existing, mask_data):
                return mask_l
        return None

    def _create_mask_layer_from_array(self, mask_data, reference_layer):
        """Add a Labels layer from ``mask_data`` and return its name."""
        name = f"Restored Mask: {reference_layer.name}"
        self.viewer.add_labels(
            np.asarray(mask_data).copy(),
            name=name,
            scale=reference_layer.scale,
            units=reference_layer.units,
        )
        return name

    def _build_mask_editor_popover(self):
        """Build the popover that holds the single-layer mask controls."""
        self.mask_editor_popover = QWidget(self, Qt.Popup)
        layout = QVBoxLayout(self.mask_editor_popover)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(self.mask_layer_label)
        layout.addWidget(self.mask_layer_combobox)
        layout.addWidget(self.mask_labels_label)
        layout.addWidget(self.mask_labels_container)
        layout.addWidget(self.mask_invert_checkbox)

    def _open_mask_editor(self):
        """Open the mask editor for the current selection.

        One selected layer (or none) edits that layer's mask in the
        popover; several open the per-layer assignment dialog.
        """
        if len(self.get_selected_layer_names()) > 1:
            self._open_mask_assignment_dialog()
        else:
            self._show_mask_editor_popover()

    def _show_mask_editor_popover(self):
        """Show the mask editor popover under the summary button."""
        popover = self.mask_editor_popover
        popover.setMinimumWidth(
            max(self.mask_summary_button.width(), popover.sizeHint().width())
        )
        popover.adjustSize()
        below_button = self.mask_summary_button.rect().bottomLeft()
        popover.move(self.mask_summary_button.mapToGlobal(below_button))
        popover.show()

    def _set_mask_labels_visible(self, visible):
        """Set the visibility of the mask labels combobox and its container."""
        self.mask_labels_label.setVisible(visible)
        self.mask_labels_container.setVisible(visible)
        self.mask_labels_combobox.setVisible(visible)

    def _on_mask_layer_changed(self, text, update_labels_list=True):
        """Handle changes to the mask layer combo box (single-layer mode)."""
        selected_layers = self.get_selected_layers()
        if not selected_layers:
            return

        # Update invert checkbox state and labels combobox
        if text == "None":
            self.mask_invert_checkbox.setChecked(False)
            self.mask_invert_checkbox.setEnabled(False)
            self._set_mask_labels_visible(False)
        else:
            self.mask_invert_checkbox.setEnabled(True)
            layer = self.viewer.layers[text]
            if isinstance(layer, Labels):
                self._set_mask_labels_visible(True)
                if update_labels_list:
                    self.mask_labels_combobox.blockSignals(True)
                    self.mask_labels_combobox.clear()
                    unique_labels = np.unique(layer.data)
                    valid_labels = [
                        str(lbl) for lbl in unique_labels if lbl > 0
                    ]
                    self.mask_labels_combobox.addItems(valid_labels)
                    _apply_label_colors_to_combo(
                        self.mask_labels_combobox, layer, unique_labels
                    )
                    # Keep previously selected labels if applicable
                    current_labels = None
                    for image_layer in selected_layers:
                        if (
                            self._mask_assignments.get(image_layer.name)
                            == text
                        ):
                            current_labels = self._mask_label_assignments.get(
                                image_layer.name, None
                            )
                            break
                    if current_labels is None:
                        # No specific labels stored — default to all checked
                        self.mask_labels_combobox.selectAll()
                    else:
                        self.mask_labels_combobox.setCheckedItems(
                            [str(lbl) for lbl in current_labels]
                        )
                    self.mask_labels_combobox.blockSignals(False)
            else:
                self._set_mask_labels_visible(False)

        invert = self.mask_invert_checkbox.isChecked()
        if not self.mask_labels_combobox.isHidden():
            checked = [
                int(lbl) for lbl in self.mask_labels_combobox.checkedItems()
            ]
            all_count = self.mask_labels_combobox.model().rowCount()
            # Normalize: all checked == "All Labels" == None
            labels = None if len(checked) == all_count else checked
        else:
            # Non-Labels mask (e.g. Shapes): no label filtering
            labels = None

        # In single-layer mode, apply the same mask to all selected
        # layers and update the assignments dict accordingly
        for image_layer in selected_layers:
            self._restore_original_phasor_data(image_layer)

            if text == "None":
                if 'mask' in image_layer.metadata:
                    del image_layer.metadata['mask']
                if 'mask_invert' in image_layer.metadata:
                    del image_layer.metadata['mask_invert']
                if 'mask_labels' in image_layer.metadata:
                    del image_layer.metadata['mask_labels']
                self._mask_assignments.pop(image_layer.name, None)
                self._mask_invert_assignments.pop(image_layer.name, None)
                self._mask_label_assignments.pop(image_layer.name, None)
            else:
                mask_layer = self.viewer.layers[text]
                self._apply_mask_to_phasor_data(
                    mask_layer, image_layer, invert=invert, labels=labels
                )
                self._mask_assignments[image_layer.name] = text
                self._mask_invert_assignments[image_layer.name] = invert
                self._mask_label_assignments[image_layer.name] = labels

        if hasattr(self, 'filter_tab'):
            self._reapply_filter_and_threshold(selected_layers)

        self._update_mask_summary_text()
        self.plot()

    def _on_mask_data_changed(self, event):
        """Handle changes to the mask layer data."""
        if getattr(self, '_in_mask_update', False):
            return
        self._in_mask_update = True
        try:
            self._on_mask_data_changed_inner(event)
        finally:
            self._in_mask_update = False

    def _on_mask_data_changed_inner(self, event):
        """Inner handler for mask data changes."""
        mask_name = event.source.name

        selected_layers = self.get_selected_layers()
        if not selected_layers:
            return

        if len(selected_layers) <= 1:
            if self.mask_layer_combobox.currentText() != mask_name:
                return
            affected_layers = selected_layers
        else:
            affected_layers = [
                layer
                for layer in selected_layers
                if self._mask_assignments.get(layer.name) == mask_name
            ]
            if not affected_layers:
                return

        mask_layer = event.source

        if len(selected_layers) <= 1 and isinstance(mask_layer, Labels):
            self._refresh_mask_labels_combobox(mask_layer)

        for image_layer in affected_layers:
            invert = self._mask_invert_assignments.get(image_layer.name, False)
            labels = self._mask_label_assignments.get(image_layer.name, None)
            self._restore_original_phasor_data(image_layer)
            self._apply_mask_to_phasor_data(
                mask_layer, image_layer, invert=invert, labels=labels
            )

        if hasattr(self, 'filter_tab'):
            self._reapply_filter_and_threshold(selected_layers)

        self.refresh_current_plot()

    def _refresh_mask_labels_combobox(self, layer):
        """Repopulate mask_labels_combobox if the label set in *layer* changed.

        Preserves the user's checked selection where possible: items that were
        checked and still exist in the new label set remain checked; brand-new
        labels are added unchecked unless all labels are newly checked, in which
        case selectAll is called to keep the "All Labels" default.
        """
        unique_labels = np.unique(layer.data)
        new_valid = [str(lbl) for lbl in unique_labels if lbl > 0]
        if new_valid == self.mask_labels_combobox.allItems():
            return
        previously_checked = set(self.mask_labels_combobox.checkedItems())
        self.mask_labels_combobox.blockSignals(True)
        self.mask_labels_combobox.clear()
        self.mask_labels_combobox.addItems(new_valid)
        _apply_label_colors_to_combo(
            self.mask_labels_combobox, layer, unique_labels
        )
        still_checked = [lbl for lbl in new_valid if lbl in previously_checked]
        if not still_checked or set(still_checked) == set(new_valid):
            self.mask_labels_combobox.selectAll()
        else:
            self.mask_labels_combobox.setCheckedItems(still_checked)
        self.mask_labels_combobox.blockSignals(False)

        # The label set changed, so the checked selection above may differ
        # from what was stored before (e.g. "all" -> a subset, or vice
        # versa). Resync _mask_label_assignments so the filter the caller
        # applies right after matches what the combobox now shows.
        checked = [
            int(lbl) for lbl in self.mask_labels_combobox.checkedItems()
        ]
        all_count = self.mask_labels_combobox.model().rowCount()
        labels = None if len(checked) == all_count else checked
        for image_layer in self.get_selected_layers():
            self._mask_label_assignments[image_layer.name] = labels

    def _on_mask_invert_changed(self, checked):
        """Handle invert checkbox state change."""
        text = self.mask_layer_combobox.currentText()
        if text == "None":
            return
        self._on_mask_layer_changed(text, update_labels_list=False)

    def _on_mask_labels_changed(self):
        """Handle mask labels checkbox selection change."""
        text = self.mask_layer_combobox.currentText()
        if text == "None":
            return
        self._on_mask_layer_changed(text, update_labels_list=False)

    def _update_mask_ui_mode(self):
        """Sync the mask editor and summary button with the selection.

        The row itself no longer changes shape with the selection count;
        only the summary text and which editor the button opens do.
        """
        selected = self.get_selected_layer_names()
        # Sync the editor with the single selected layer's assignment
        if len(selected) == 1:
            assigned_mask = self._mask_assignments.get(selected[0])
            available_masks = {
                self.mask_layer_combobox.itemText(i)
                for i in range(self.mask_layer_combobox.count())
            }
            if assigned_mask in available_masks:
                current_mask = assigned_mask
            elif self.mask_layer_combobox.currentText() in available_masks:
                current_mask = self.mask_layer_combobox.currentText()
            else:
                current_mask = "None"
            self.mask_layer_combobox.blockSignals(True)
            self.mask_layer_combobox.setCurrentText(current_mask)
            self.mask_layer_combobox.blockSignals(False)
            # Sync invert checkbox and labels
            invert = self._mask_invert_assignments.get(selected[0], False)
            self.mask_invert_checkbox.setChecked(invert)
            self.mask_invert_checkbox.setEnabled(current_mask != "None")

            if (
                current_mask != "None"
                and current_mask in self.viewer.layers
                and isinstance(self.viewer.layers[current_mask], Labels)
            ):
                self._set_mask_labels_visible(True)
                self.mask_labels_combobox.blockSignals(True)
                self.mask_labels_combobox.clear()
                layer = self.viewer.layers[current_mask]
                unique_labels = np.unique(layer.data)
                valid_labels = [str(lbl) for lbl in unique_labels if lbl > 0]
                self.mask_labels_combobox.addItems(valid_labels)
                labels = self._mask_label_assignments.get(selected[0], None)
                if labels is None:
                    # No specific labels stored — default to all checked
                    self.mask_labels_combobox.selectAll()
                else:
                    self.mask_labels_combobox.setCheckedItems(
                        [str(lbl) for lbl in labels]
                    )
                self.mask_labels_combobox.blockSignals(False)
            else:
                self._set_mask_labels_visible(False)

        self._update_mask_summary_text()

    def _mask_summary_for_selection(self):
        """Return (summary, tooltip) describing the current mask state."""
        selected = self.get_selected_layer_names()
        if len(selected) > 1:
            assigned = [
                name
                for name in selected
                if self._mask_assignments.get(name, "None") != "None"
            ]
            # The "Mask:" caption beside the button already supplies the
            # noun, so the summary only has to carry the count.
            summary = (
                f"{len(assigned)} of {len(selected)} layers"
                if assigned
                else "None"
            )
            return summary, (
                f"{len(assigned)} of {len(selected)} selected layers masked. "
                "Click to assign a mask to each one."
            )

        mask = self.mask_layer_combobox.currentText()
        if mask == "None":
            return (
                "None",
                "No mask. Click to restrict the analysis to a region.",
            )

        # Only mention labels when they actually narrow the mask; "all of
        # them" is the same mask as "no label filter" and just adds noise.
        parts = [mask]
        checked = self.mask_labels_combobox.checkedItems()
        total = len(self.mask_labels_combobox.allItems())
        if total and 0 < len(checked) < total:
            noun = "label" if len(checked) == 1 else "labels"
            parts.append(f"{len(checked)} {noun}")
        if self.mask_invert_checkbox.isChecked():
            parts.append("inverted")
        summary = " \u00b7 ".join(parts)
        return summary, f"Masked by {summary}. Click to edit."

    def _update_mask_summary_text(self):
        """Refresh the mask summary button's text and tooltip."""
        summary, tooltip = self._mask_summary_for_selection()
        self._mask_summary_full_text = summary
        self.mask_summary_button.setToolTip(tooltip)
        self._elide_mask_summary()

    def _elide_mask_summary(self):
        """Fit the summary to the button, eliding the tail if needed.

        The head identifies the mask ("cells", "2 of 3"); the tail only
        qualifies it, so the tail is what can be dropped. The full text
        stays available in the tooltip.
        """
        button = self.mask_summary_button
        # Ask the style for the button's real text area rather than
        # guessing at its frame and padding, which the napari theme sets.
        option = QStyleOptionButton()
        option.initFrom(button)
        available = max(
            0,
            button.style()
            .subElementRect(QStyle.SE_PushButtonContents, option, button)
            .width(),
        )
        metrics = QFontMetrics(button.font())
        button.setText(
            metrics.elidedText(
                self._mask_summary_full_text, Qt.ElideRight, available
            )
            if available
            else self._mask_summary_full_text
        )

    def _open_mask_assignment_dialog(self):
        """Open the mask assignment dialog for multi-layer mode."""
        selected_names = self.get_selected_layer_names()
        if not selected_names:
            return

        mask_layers = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, (Labels, Shapes))
        ]

        dialog = MaskAssignmentDialog(
            image_layer_names=selected_names,
            mask_layers=mask_layers,
            current_assignments=self._mask_assignments,
            current_invert_assignments=(self._mask_invert_assignments),
            current_label_assignments=self._mask_label_assignments,
            parent=self,
        )

        if dialog.exec() == QDialog.Accepted:
            new_assignments = dialog.get_assignments()
            new_invert = dialog.get_invert_assignments()
            new_labels = dialog.get_label_assignments()
            self._apply_mask_assignments(
                new_assignments,
                invert_assignments=new_invert,
                label_assignments=new_labels,
            )

    def _apply_mask_assignments(
        self, assignments, invert_assignments=None, label_assignments=None
    ):
        """Apply per-layer mask assignments.

        Parameters
        ----------
        assignments : dict
            Mapping of image layer name -> mask layer name
            (or "None").
        invert_assignments : dict, optional
            Mapping of image layer name -> bool (invert flag).
        label_assignments : dict, optional
            Mapping of image layer name -> list of labels.
        """
        if invert_assignments is None:
            invert_assignments = {}
        if label_assignments is None:
            label_assignments = {}

        self._mask_assignments = {
            k: v for k, v in assignments.items() if v != "None"
        }
        self._mask_invert_assignments = {
            k: invert_assignments.get(k, False) for k in self._mask_assignments
        }
        self._mask_label_assignments = {
            k: label_assignments.get(k) for k in self._mask_assignments
        }

        selected_layers = self.get_selected_layers()
        for image_layer in selected_layers:
            self._restore_original_phasor_data(image_layer)
            mask_name = assignments.get(image_layer.name, "None")

            if mask_name == "None":
                if 'mask' in image_layer.metadata:
                    del image_layer.metadata['mask']
                if 'mask_invert' in image_layer.metadata:
                    del image_layer.metadata['mask_invert']
                if 'mask_labels' in image_layer.metadata:
                    del image_layer.metadata['mask_labels']
            else:
                invert = invert_assignments.get(image_layer.name, False)
                labels = label_assignments.get(image_layer.name)
                mask_layer = self.viewer.layers[mask_name]
                self._apply_mask_to_phasor_data(
                    mask_layer, image_layer, invert=invert, labels=labels
                )

        if hasattr(self, 'filter_tab'):
            self._reapply_filter_and_threshold(selected_layers)

        self._update_mask_summary_text()
        self.plot()

    def get_mask_for_layer(self, layer_name):
        """Get the mask layer name assigned to a specific image layer.

        Parameters
        ----------
        layer_name : str
            Name of the image layer.

        Returns
        -------
        str
            Name of the assigned mask layer, or "None".
        """
        selected = self.get_selected_layer_names()
        if len(selected) <= 1:
            return self.mask_layer_combobox.currentText()
        return self._mask_assignments.get(layer_name, "None")

    def refresh_phasor_data(self):
        """Reload phasor data from the current layer metadata and replot.

        Needed after editing a layer's G/S arrays in place; arrays that were
        replaced are picked up by the next plot anyway.
        """
        layer_name = (
            self.image_layer_with_phasor_features_combobox.currentText()
        )
        if not layer_name or layer_name not in self.viewer.layers:
            return

        layer = self.viewer.layers[layer_name]
        layer_metadata = layer.metadata

        self._g_array = layer_metadata.get("G")
        self._s_array = layer_metadata.get("S")
        self._g_original_array = layer_metadata.get("G_original")
        self._s_original_array = layer_metadata.get("S_original")
        self._harmonics_array = layer_metadata.get("harmonics")
        self._phasor_layer_ndim = layer.data.ndim

        if self._harmonics_array is not None:
            self._harmonics_array = np.atleast_1d(self._harmonics_array)

        # Invalidate features cache — layer data has been updated
        # (e.g. by filter/threshold), so the cached features are stale.
        self._invalidate_features_cache()

        self.plot()

        # Notify deferred tabs that data has changed and they need to update.
        # When a deferrable tab is currently visible, restore it immediately so
        # the user sees fresh state. Otherwise, mark it for restore on tab
        # switch.
        current_tab = self.tab_widget.currentWidget()
        for tab_attr in ['phasor_mapping_tab', 'components_tab', 'fret_tab']:
            if hasattr(self, tab_attr):
                tab = getattr(self, tab_attr)
                if tab is None:
                    continue
                if tab is current_tab and hasattr(
                    tab, '_restore_on_layer_change'
                ):
                    tab._restore_on_layer_change()
                elif hasattr(tab, '_needs_update'):
                    tab._needs_update = True

        # The phasor data itself changed (a filter, a threshold, or a
        # calibration): every tab's inputs are still valid, so any of them
        # with Autoupdate on recomputes against the new data.
        self.request_analysis_autoupdates()

    def request_analysis_autoupdates(self, tabs=None):
        """Re-run the analyses whose Autoupdate toggle is on.

        Called for the events an analysis result depends on but that happen
        outside its own tab: the filter or calibration tab rewriting the
        phasor data, a new harmonic, or a different layer selection. ``tabs``
        restricts the request to specific tab instances; by default every
        tab holding a toggle is asked.

        Returns the list of tabs that actually recomputed.
        """
        updated = []
        for attr in self._AUTOUPDATE_TABS:
            tab = getattr(self, attr, None)
            if tab is None or (tabs is not None and tab not in tabs):
                continue
            request = getattr(tab, 'request_autoupdate', None)
            if request is not None and request():
                updated.append(tab)
        return updated

    def has_phasor_data(self):
        """Check if valid phasor data is loaded.

        Returns True if the primary layer has phasor data, or if any
        selected layer has valid G/S arrays.

        Returns
        -------
        bool
            True if phasor data is available, False otherwise.
        """
        if (
            self._g_array is not None
            and self._s_array is not None
            and self._harmonics_array is not None
        ):
            return True

        selected_layers = self.get_selected_layers()
        for layer in selected_layers:
            if (
                layer.metadata.get("G") is not None
                and layer.metadata.get("S") is not None
            ):
                return True

        return False

    def get_harmonic_index(self, harmonic=None):
        """Return index of harmonic in loaded harmonics array.

        Parameters
        ----------
        harmonic : int, optional
            Harmonic number to look up. Defaults to current widget harmonic.

        Returns
        -------
        int | None
            Index into the harmonic axis of G/S arrays, or None if not found.
        """
        if not self.has_phasor_data():
            return None

        target = self.harmonic if harmonic is None else int(harmonic)
        harmonics = np.atleast_1d(self._harmonics_array)
        try:
            return int(np.where(harmonics == target)[0][0])
        except Exception:  # noqa: BLE001
            return None

    def get_phasor_spatial_shape(self):
        """Return spatial (Y, X[, ...]) shape of loaded phasor arrays."""
        if not self.has_phasor_data():
            return None

        shape = self._g_array.shape
        if (
            self._harmonics_array is not None
            and self._g_array.ndim > self._phasor_layer_ndim
        ):
            return shape[1:]
        return shape

    def get_masked_gs(
        self,
        harmonic=None,
        *,
        flat=False,
        return_valid_mask=False,
    ):
        """Get masked phasor G/S arrays for a harmonic.

        Masking convention: invalid pixels are represented as NaN in G/S.

        Parameters
        ----------
        harmonic : int, optional
            Harmonic number. Defaults to current widget harmonic.
        flat : bool
            If True, return 1D arrays (raveled). Otherwise return 2D arrays.
        return_valid_mask : bool
            If True, also return a boolean mask where both G and S are valid.

        Returns
        -------
        (g, s) or (g, s, valid)
            g and s are numpy arrays; valid is a boolean array of same shape.
            Returns (None, None[, None]) if data is unavailable.
        """
        if not self.has_phasor_data():
            if return_valid_mask:
                return None, None, None
            return None, None

        harmonic_idx = self.get_harmonic_index(harmonic)
        if harmonic_idx is None:
            if return_valid_mask:
                return None, None, None
            return None, None

        if (
            self._harmonics_array is not None
            and self._g_array.ndim > self._phasor_layer_ndim
        ):
            g = self._g_array[harmonic_idx]
            s = self._s_array[harmonic_idx]
        else:
            g = self._g_array
            s = self._s_array

        valid = (~np.isnan(g)) & (~np.isnan(s))

        if flat:
            g = g.ravel()
            s = s.ravel()
            valid = valid.ravel()

        if return_valid_mask:
            return g, s, valid
        return g, s

    def _iter_layer_gs_arrays(self):
        """Yield ``(g, s, frame_axis)`` for every selected layer.

        ``frame_axis`` is None for layers with no stack axis (a plain 2-D
        layer selected alongside a stack), which contribute all their samples
        to every frame — matching what :meth:`get_merged_features` does.
        """
        for layer in self.get_selected_layers():
            arrays = self._get_layer_phasor_arrays(layer)
            if arrays is None:
                continue
            _mean, g, s = arrays
            yield g, s, self.frame_context.axis_for_shape(g.shape)

    @staticmethod
    def _finite_gs(g, s):
        """Return the flattened, finite ``(g, s)`` pairs of two arrays."""
        g_flat = g.ravel()
        s_flat = s.ravel()
        valid = np.isfinite(g_flat) & np.isfinite(s_flat)
        return g_flat[valid], s_flat[valid]

    @staticmethod
    def _extremes(values):
        """Return the lowest and highest of *values*, or none if empty."""
        if values.size == 0:
            return values
        return np.array([values.min(), values.max()])

    def _frame_histogram_reference(self):
        """Bin edges and count range shared by every frame of the stack.

        Left to itself, the 2D histogram re-bins and re-normalises on each
        frame, so a given colour — and the colorbar beside it — stands for a
        different number of pixels at every timepoint. Deriving one bin grid
        and one count range from the whole acquisition (across every selected
        layer) keeps frames directly comparable, which is the point of
        stepping through them.

        The result is cached; it only depends on the selected layers and
        their G/S arrays, the harmonic, the bin count and the frame axis.

        Returns
        -------
        dict or None
            ``{"bins": [x_edges, y_edges], "vmin": float, "vmax": float}``,
            or None when pooled or when there is nothing to compute.
        """
        ctx = self.frame_context
        if not ctx.is_per_frame:
            return None

        selected_layers = self.get_selected_layers()
        if not selected_layers:
            return None

        cache_key = (
            tuple(layer.name for layer in selected_layers),
            self.harmonic,
            self.histogram_bins,
            ctx.axis,
            ctx.n_frames,
            _SameArrays(selected_layers),
        )
        if self._frame_histogram_cache_key == cache_key:
            return self._frame_histogram_cache

        per_layer = list(self._iter_layer_gs_arrays())
        if not per_layer:
            return None

        extremes_g = []
        extremes_s = []
        for g, s, _axis in per_layer:
            layer_g, layer_s = self._finite_gs(g, s)
            extremes_g.append(self._extremes(layer_g))
            extremes_s.append(self._extremes(layer_s))

        extremes_g = np.concatenate(extremes_g)
        extremes_s = np.concatenate(extremes_s)
        if extremes_g.size == 0:
            return None

        # Bin over the pooled cloud so the grid matches what "All timepoints"
        # would draw, and stays put while stepping through frames. The edges
        # only depend on the extent of the cloud, so its extreme values stand
        # in for all of its samples.
        _counts, x_edges, y_edges = histogram2d(
            extremes_g, extremes_s, bins=self.histogram_bins
        )

        cmin = 1
        vmax = 0.0
        for frame in range(max(1, ctx.n_frames)):
            frame_g = []
            frame_s = []
            for g, s, axis in per_layer:
                if axis is None:
                    layer_g, layer_s = self._finite_gs(g, s)
                else:
                    index = min(frame, g.shape[axis] - 1)
                    layer_g, layer_s = self._finite_gs(
                        np.take(g, index, axis=axis),
                        np.take(s, index, axis=axis),
                    )
                frame_g.append(layer_g)
                frame_s.append(layer_s)

            frame_g = np.concatenate(frame_g)
            frame_s = np.concatenate(frame_s)
            if frame_g.size == 0:
                continue

            counts, _, _ = histogram2d(
                frame_g, frame_s, bins=[x_edges, y_edges]
            )
            visible = counts[counts >= cmin]
            if visible.size:
                vmax = max(vmax, float(visible.max()))

        if vmax <= 0:
            return None

        reference = {
            "bins": [x_edges, y_edges],
            "vmin": float(cmin),
            "vmax": vmax,
        }
        self._frame_histogram_cache_key = cache_key
        self._frame_histogram_cache = reference
        return reference

    def _invalidate_frame_histogram_cache(self):
        """Drop the cached per-frame bin grid and count range."""
        self._frame_histogram_cache = None
        self._frame_histogram_cache_key = None

    def _invalidate_features_cache(self):
        """Invalidate the merged-features cache.

        Replacing a layer's G/S arrays is noticed without it (the caches are
        keyed on the arrays themselves); call this when they are edited in
        place, as :meth:`refresh_phasor_data` does.
        """
        self._features_cache = None
        self._features_cache_key = None
        self._features_points = None
        self._invalidate_frame_histogram_cache()

    def get_features(self):
        """Get the G and S features for the selected harmonic.

        Merges data from all selected layers for combined plotting.

        Returns
        -------
        x_data : np.ndarray
            The G feature data (merged from all selected layers).
        y_data : np.ndarray
            The S feature data (merged from all selected layers).
        """
        return self.get_merged_features()

    def get_merged_features(self):
        """Get merged G and S features from all selected layers.

        Combines phasor data from all selected layers into single arrays
        for unified plotting. Each layer's data is extracted at the current
        harmonic and merged together.

        Results are cached and reused while the selected layers, their G/S
        arrays and the harmonic are unchanged (e.g. when only visual
        parameters like bins or colormap are modified).

        Returns
        -------
        tuple or None
            (g_merged, s_merged) arrays, or None if no valid data.
        """
        selected_layers = self.get_selected_layers()
        if not selected_layers:
            return None

        cache_key = (
            tuple(layer.name for layer in selected_layers),
            self.harmonic,
            _SameArrays(selected_layers),
            self.frame_context.state_key(),
        )
        if (
            self._features_cache is not None
            and self._features_cache_key == cache_key
        ):
            return self._features_cache

        all_g = []
        all_s = []
        layer_slices = {}
        n_merged = 0

        for layer in selected_layers:
            g_array = layer.metadata.get("G")
            s_array = layer.metadata.get("S")
            harmonics_array = layer.metadata.get("harmonics")

            if g_array is None or s_array is None:
                continue

            if harmonics_array is not None:
                harmonics_array = np.atleast_1d(harmonics_array)
                target_harmonic = self.harmonic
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

            g_flat = g.ravel()
            s_flat = s.ravel()
            valid = (~np.isnan(g_flat)) & (~np.isnan(s_flat))
            valid = self.frame_context.filter_valid(valid, g.shape)

            all_g.append(g_flat[valid])
            all_s.append(s_flat[valid])
            n_valid = len(all_g[-1])
            if n_valid:
                layer_slices[layer.name] = slice(n_merged, n_merged + n_valid)
                n_merged += n_valid

        self._features_layer_slices = layer_slices
        if not all_g:
            self._features_cache = None
            self._features_cache_key = cache_key
            return None

        # Selecting the valid samples already copied them, so the samples of a
        # single layer need no second copy.
        g_merged = np.concatenate(all_g) if len(all_g) > 1 else all_g[0]
        s_merged = np.concatenate(all_s) if len(all_s) > 1 else all_s[0]

        if len(g_merged) == 0:
            self._features_cache = None
            self._features_cache_key = cache_key
            return None

        result = (g_merged, s_merged)
        self._features_cache = result
        self._features_cache_key = cache_key
        return result

    def _stack_features(self, x_data, y_data):
        """Return ``x_data`` and ``y_data`` as the columns of one array.

        The same array is returned while the merged features are unchanged,
        which lets the histogram artist recognize points it has already
        binned.
        """
        features = self._features_cache
        if (
            features is None
            or x_data is not features[0]
            or y_data is not features[1]
        ):
            return np.column_stack((x_data, y_data))
        if (
            self._features_points is None
            or self._features_points[0] is not features
        ):
            self._features_points = (features, np.column_stack(features))
        return self._features_points[1]

    def _on_scroll_zoom(self, event):
        """Zoom the phasor plot axes centered on the mouse cursor.

        Scrolling up zooms in; scrolling down zooms out.
        """
        ax = self.canvas_widget.axes
        if event.inaxes is not ax:
            return

        ZOOM_FACTOR = 1.15  # zoom step (>1 means 15% range change per notch)
        scale = 1.0 / ZOOM_FACTOR if event.step > 0 else ZOOM_FACTOR

        x_mouse, y_mouse = event.xdata, event.ydata
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()

        # Push current view to toolbar history before zooming
        # This allows the Home button to restore the original view
        if (
            hasattr(self.canvas_widget, 'toolbar')
            and self.canvas_widget.toolbar
        ):
            self.canvas_widget.toolbar.push_current()

        # New limits centered on mouse position
        new_x_min = x_mouse - (x_mouse - x_min) * scale
        new_x_max = x_mouse + (x_max - x_mouse) * scale
        new_y_min = y_mouse - (y_mouse - y_min) * scale
        new_y_max = y_mouse + (y_max - y_mouse) * scale

        ax.set_xlim(new_x_min, new_x_max)
        ax.set_ylim(new_y_min, new_y_max)
        self._user_axes_limits = (ax.get_xlim(), ax.get_ylim())
        self.canvas_widget.canvas.draw_idle()

    def _patch_toolbar_limits(self):
        """Patch toolbar release_zoom, release_pan, and home to manage user limits."""
        toolbar = getattr(self.canvas_widget, 'toolbar', None)
        if toolbar is None:
            return

        plotter = self
        _original_release_zoom = getattr(toolbar, 'release_zoom', None)
        _original_release_pan = getattr(toolbar, 'release_pan', None)
        _original_home = getattr(toolbar, 'home', None)

        if _original_release_zoom is not None:

            def _release_zoom_patched(event):
                _original_release_zoom(event)
                ax = plotter.canvas_widget.axes
                plotter._user_axes_limits = (ax.get_xlim(), ax.get_ylim())

            toolbar.release_zoom = _release_zoom_patched

        if _original_release_pan is not None:

            def _release_pan_patched(event):
                _original_release_pan(event)
                ax = plotter.canvas_widget.axes
                plotter._user_axes_limits = (ax.get_xlim(), ax.get_ylim())

            toolbar.release_pan = _release_pan_patched

        def _reset_user_limits_to_home(*args, **kwargs):
            # Clear user-defined limits so _redefine_axes_limits recomputes
            # the correct default for the current mode (semi-circle vs full
            # circle). This must persist so later replots (e.g. colormap
            # changes) don't restore the stale zoom stored in
            # _user_axes_limits.
            plotter._user_axes_limits = None
            # Re-apply the correct default limits for the current mode.
            plotter._redefine_axes_limits()

        # Matplotlib's Qt toolbar wires the Home button to the *bound*
        # ``home`` method captured at toolbar construction time, so simply
        # reassigning ``toolbar.home`` here would never run. Connect an extra
        # slot to the Home QAction's ``triggered`` signal instead; Qt fires
        # slots in connection order, so the original ``home`` (which resets
        # the view) runs first, then our handler clears the stored zoom.
        home_action = getattr(toolbar, '_actions', {}).get('home')
        if home_action is not None:
            home_action.triggered.connect(_reset_user_limits_to_home)
        elif _original_home is not None:

            def _home_patched(*args, **kwargs):
                _original_home(*args, **kwargs)
                _reset_user_limits_to_home()

            toolbar.home = _home_patched

    def _patch_toolbar_save(self):
        """Monkey-patch figure.savefig to use black colors for export.

        Colors are swapped to black immediately before the file is written
        and restored right after, so the Qt event loop cannot reset them
        while the file-save dialog is open.
        """
        fig = self.canvas_widget.figure
        _original_savefig = fig.savefig
        plotter = self  # prevent closure over 'self' name collisions

        def _savefig_with_black(*args, **kwargs):
            saved = plotter._capture_plot_colors()
            plotter._apply_plot_colors("black")
            try:
                _original_savefig(*args, **kwargs)
            finally:
                plotter._apply_plot_colors_from_saved(saved)

        fig.savefig = _savefig_with_black

    def _capture_plot_colors(self):
        """Snapshot current colors of all plot elements.

        Returns a dict that can be passed to ``_apply_plot_colors_from_saved``.
        """
        saved = {"axes": [], "colorbar": None}

        for key in ("HISTOGRAM2D", "SCATTER", "CONTOUR"):
            artist = self.canvas_widget.artists.get(key)
            if artist is None:
                continue
            ax = artist.ax
            state = {
                "ax": ax,
                "xlabel_color": ax.xaxis.label.get_color(),
                "ylabel_color": ax.yaxis.label.get_color(),
                "title_color": ax.title.get_color(),
                "spine_colors": {
                    name: sp.get_edgecolor() for name, sp in ax.spines.items()
                },
                "xticklabel_colors": [
                    t.get_color() for t in ax.get_xticklabels()
                ],
                "yticklabel_colors": [
                    t.get_color() for t in ax.get_yticklabels()
                ],
                "xtick_colors": [
                    t.get_markeredgecolor() for t in ax.xaxis.get_ticklines()
                ],
                "ytick_colors": [
                    t.get_markeredgecolor() for t in ax.yaxis.get_ticklines()
                ],
            }
            saved["axes"].append(state)

        if self.colorbar is not None:
            cb_ax = self.colorbar.ax
            saved["colorbar"] = {
                "ylabel_color": cb_ax.yaxis.label.get_color(),
                "outline_color": self.colorbar.outline.get_edgecolor(),
                "ticklabel_colors": [
                    t.get_color() for t in cb_ax.get_yticklabels()
                ],
                "tick_colors": [
                    t.get_markeredgecolor()
                    for t in cb_ax.yaxis.get_ticklines()
                ],
            }

        saved["semi_circle"] = []
        for artist in self.semi_circle_plot_artist_list:
            if isinstance(artist, Patch):
                saved["semi_circle"].append(
                    ("edgecolor", artist.get_edgecolor())
                )
            else:
                saved["semi_circle"].append(("color", artist.get_color()))

        saved["polar"] = []
        for artist in self.polar_plot_artist_list:
            if isinstance(artist, Patch):
                saved["polar"].append(("edgecolor", artist.get_edgecolor()))
            else:
                saved["polar"].append(("color", artist.get_color()))

        return saved

    def _apply_plot_colors(self, color):
        """Set spines, labels, ticks, and colorbar elements to *color*."""
        for key in ("HISTOGRAM2D", "SCATTER", "CONTOUR"):
            artist = self.canvas_widget.artists.get(key)
            if artist is None:
                continue
            ax = artist.ax
            ax.xaxis.label.set_color(color)
            ax.yaxis.label.set_color(color)
            ax.title.set_color(color)
            ax.tick_params(colors=color, which="both")
            for sp in ax.spines.values():
                sp.set_edgecolor(color)

        if self.colorbar is not None:
            self.set_colorbar_style(color=color)
        if (
            hasattr(self, 'mapping_colorbar')
            and self.mapping_colorbar is not None
        ):
            self.set_colorbar_style(color=color, is_mapping=True)

        if not self.white_background:
            for artist in self.semi_circle_plot_artist_list:
                if isinstance(artist, Patch):
                    artist.set_edgecolor(color)
                else:
                    artist.set_color(color)
            for artist in self.polar_plot_artist_list:
                if isinstance(artist, Patch):
                    artist.set_edgecolor(color)
                else:
                    artist.set_color(color)

    def _apply_plot_colors_from_saved(self, saved):
        """Restore plot element colors from a snapshot dict."""
        for state in saved["axes"]:
            ax = state["ax"]
            ax.xaxis.label.set_color(state["xlabel_color"])
            ax.yaxis.label.set_color(state["ylabel_color"])
            ax.title.set_color(state["title_color"])
            for name, sp in ax.spines.items():
                sp.set_edgecolor(state["spine_colors"][name])
            for t, c in zip(
                ax.get_xticklabels(), state["xticklabel_colors"], strict=False
            ):
                t.set_color(c)
            for t, c in zip(
                ax.get_yticklabels(), state["yticklabel_colors"], strict=False
            ):
                t.set_color(c)
            for t, c in zip(
                ax.xaxis.get_ticklines(), state["xtick_colors"], strict=False
            ):
                t.set_markeredgecolor(c)
            for t, c in zip(
                ax.yaxis.get_ticklines(), state["ytick_colors"], strict=False
            ):
                t.set_markeredgecolor(c)

        if saved["colorbar"] is not None and self.colorbar is not None:
            cb = saved["colorbar"]
            self.colorbar.ax.yaxis.label.set_color(cb["ylabel_color"])
            self.colorbar.outline.set_edgecolor(cb["outline_color"])
            for t, c in zip(
                self.colorbar.ax.get_yticklabels(),
                cb["ticklabel_colors"],
                strict=False,
            ):
                t.set_color(c)
            for t, c in zip(
                self.colorbar.ax.yaxis.get_ticklines(),
                cb["tick_colors"],
                strict=False,
            ):
                t.set_markeredgecolor(c)

        for artist, (attr_type, saved_color) in zip(
            self.semi_circle_plot_artist_list,
            saved.get("semi_circle", []),
            strict=False,
        ):
            if attr_type == "edgecolor":
                artist.set_edgecolor(saved_color)
            else:
                artist.set_color(saved_color)

        for artist, (attr_type, saved_color) in zip(
            self.polar_plot_artist_list, saved.get("polar", []), strict=False
        ):
            if attr_type == "edgecolor":
                artist.set_edgecolor(saved_color)
            else:
                artist.set_color(saved_color)

        self.canvas_widget.figure.canvas.draw_idle()

    def set_axes_labels(self):
        """Set the axes labels in the canvas widget."""
        text_color = "white"
        side = getattr(self.canvas_widget, 'width', lambda: 300)()
        fs = self._compute_font_size(side)

        self.canvas_widget.artists['SCATTER'].ax.set_xlabel(
            "G", color=text_color, fontweight='bold', fontsize=fs
        )
        self.canvas_widget.artists['SCATTER'].ax.set_ylabel(
            "S", color=text_color, fontweight='bold', fontsize=fs
        )
        self.canvas_widget.artists['HISTOGRAM2D'].ax.set_xlabel(
            "G", color=text_color, fontweight='bold', fontsize=fs
        )
        self.canvas_widget.artists['HISTOGRAM2D'].ax.set_ylabel(
            "S", color=text_color, fontweight='bold', fontsize=fs
        )

        self.canvas_widget.artists['SCATTER'].ax.tick_params(
            colors=text_color, which='both', labelsize=fs
        )
        self.canvas_widget.artists['HISTOGRAM2D'].ax.tick_params(
            colors=text_color, which='both', labelsize=fs
        )

        for spine in self.canvas_widget.artists['SCATTER'].ax.spines.values():
            spine.set_color(text_color)
        for spine in self.canvas_widget.artists[
            'HISTOGRAM2D'
        ].ax.spines.values():
            spine.set_color(text_color)

    def _update_scatter_plot(self, x_data, y_data, selection_id_data=None):
        """Update the scatter plot with new data."""
        if len(x_data) == 0 or len(y_data) == 0:
            return

        self.canvas_widget.artists['SCATTER'].data = self._stack_features(
            x_data, y_data
        )

        # Setting data resets size and alpha to their default values, so the
        # user's chosen size, transparency and color are re-applied here.
        self.canvas_widget.artists['SCATTER'].size = (
            self.plotter_inputs_widget.marker_size_spinbox.value()
        )
        self.canvas_widget.artists['SCATTER'].alpha = 1.0 - (
            self.plotter_inputs_widget.marker_transparency_spinbox.value()
        )
        self.canvas_widget.artists['SCATTER'].color = getattr(
            self, '_marker_color', '#1f77b4'
        )

        # Only update color_indices if changed
        target_color_indices = (
            selection_id_data if selection_id_data is not None else 0
        )
        if isinstance(target_color_indices, np.ndarray):
            target_color_indices = target_color_indices.astype(int)
        else:
            target_color_indices = int(target_color_indices)

        # For arrays, use array_equal; for scalars, use direct comparison
        indices_changed = False
        if isinstance(target_color_indices, np.ndarray):
            if (
                self._last_scatter_color_indices is None
                or not isinstance(self._last_scatter_color_indices, np.ndarray)
                or not np.array_equal(
                    self._last_scatter_color_indices, target_color_indices
                )
            ):
                indices_changed = True
        else:
            # target_color_indices is a scalar
            if (
                self._last_scatter_color_indices is None
                or isinstance(self._last_scatter_color_indices, np.ndarray)
                or self._last_scatter_color_indices != target_color_indices
            ):
                indices_changed = True

        if indices_changed:
            self.canvas_widget.artists['SCATTER'].color_indices = (
                target_color_indices
            )
            self._last_scatter_color_indices = target_color_indices

    def _update_histogram_plot(self, x_data, y_data, selection_id_data=None):
        """Update the histogram plot with new data."""
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Log normalization applied to color indices*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="Attempt to set non-positive ylim on a log-scaled axis will be ignored*",
                category=UserWarning,
            )
            plot_data = self._stack_features(x_data, y_data)
            histogram_artist = self.canvas_widget.artists['HISTOGRAM2D']

            # In per-frame mode pin the bin grid and the colour scale to the
            # whole acquisition, so a colour means the same pixel count on
            # every frame instead of being rescaled frame by frame.
            frame_reference = self._frame_histogram_reference()
            if frame_reference is None:
                histogram_artist._napari_phasors_fixed_counts_range = None
                bins_value = self.histogram_bins
                bins_key = ('count', self.histogram_bins)
            else:
                histogram_artist._napari_phasors_fixed_counts_range = (
                    frame_reference["vmin"],
                    frame_reference["vmax"],
                )
                bins_value = frame_reference["bins"]
                x_edges, y_edges = bins_value
                bins_key = (
                    'edges',
                    len(x_edges),
                    len(y_edges),
                    float(x_edges[0]),
                    float(x_edges[-1]),
                    float(y_edges[0]),
                    float(y_edges[-1]),
                )

            with histogram_artist.deferred_refresh():
                if histogram_artist.data is not plot_data:
                    histogram_artist.data = plot_data
                else:
                    # The points are already binned, but the range of the
                    # colour scale set above may have changed.
                    histogram_artist._request_refresh()
                histogram_artist.cmin = 1

                if self._last_histogram_bins != bins_key:
                    histogram_artist.bins = bins_value
                    self._last_histogram_bins = bins_key

                selected_histogram_colormap = self._apply_histogram_colors(
                    histogram_artist
                )

            target_color_indices = (
                selection_id_data if selection_id_data is not None else 0
            )

            indices_changed = False
            if isinstance(target_color_indices, np.ndarray):
                if (
                    self._last_histogram_color_indices is None
                    or not isinstance(
                        self._last_histogram_color_indices, np.ndarray
                    )
                    or not np.array_equal(
                        self._last_histogram_color_indices,
                        target_color_indices,
                    )
                ):
                    indices_changed = True
            else:
                if (
                    self._last_histogram_color_indices is None
                    or isinstance(
                        self._last_histogram_color_indices, np.ndarray
                    )
                    or self._last_histogram_color_indices
                    != target_color_indices
                ):
                    indices_changed = True

            if indices_changed:
                histogram_artist.color_indices = target_color_indices
                self._last_histogram_color_indices = target_color_indices

            self._update_colorbar(selected_histogram_colormap)

    def _apply_histogram_colors(self, histogram_artist):
        """Set the artist's colormap and scale, returning the colormap."""
        histogram_is_solid = self._histogram_style == 'solid'
        if histogram_is_solid:
            cache_key = f"solid:{tuple(self._histogram_color)}"
        else:
            cache_key = self.histogram_colormap

        if self._last_histogram_colormap != cache_key:
            if histogram_is_solid:
                colormap = self._make_solid_contour_cmap(
                    "histogram_solid", self._histogram_color
                )
            else:
                colormap = resolve_colormap_by_name(self.histogram_colormap)
            histogram_artist.histogram_colormap = colormap
            self._last_histogram_colormap = cache_key
            self._last_histogram_colormap_object = colormap

        current_norm = "log" if self.histogram_log_scale else "linear"
        if self._last_histogram_norm != current_norm:
            histogram_artist.histogram_color_normalization_method = (
                current_norm
            )
            self._last_histogram_norm = current_norm

        return self._last_histogram_colormap_object

    def _clear_contour_plot(self):
        """Clear all contour collections from the plot."""
        contour_artist = getattr(
            getattr(self, "canvas_widget", None), "artists", {}
        ).get("CONTOUR")
        if contour_artist is not None:
            contour_artist._remove_artists()
        else:
            # Fallback cleanup for older or mock contexts
            for c in getattr(self, "_contour_collections", []):
                with contextlib.suppress(Exception):
                    c.remove()
                with contextlib.suppress(Exception):
                    if hasattr(c, "collections"):
                        for col in c.collections:
                            col.remove()
            ax = getattr(getattr(self, "canvas_widget", None), "axes", None)
            if ax is not None:
                for artist in list(ax.collections):
                    if artist.get_label() == "contour_plot_element":
                        with contextlib.suppress(Exception):
                            artist.remove()
                legend = ax.get_legend()
                if legend is not None:
                    with contextlib.suppress(Exception):
                        legend.remove()

        self._contour_collections = []
        self._remove_colorbar()

    def _resolve_contour_colormap(self):
        """Resolve selected colormap to a Matplotlib colormap object."""
        cmap_name = self.plotter_inputs_widget.colormap_combobox.currentText()
        if self._has_multiple_selected_layers():
            cmap_name = (
                self._contour_multi_layer_colormap
                or self.plotter_inputs_widget.colormap_combobox.currentText()
            )
            if cmap_name == "Select color...":
                # Sentinel entry for solid style; keep a valid fallback colormap.
                cmap_name = "jet"
        elif cmap_name == "Select color...":
            cmap_name = self._single_contour_colormap or "jet"

        return resolve_colormap_by_name(cmap_name)

    def _get_selected_layer_feature_map(self):
        """Return valid flattened G/S data for each selected layer."""
        features = self.get_merged_features()
        if features is None:
            return {}
        g_merged, s_merged = features
        return {
            name: (g_merged[part], s_merged[part])
            for name, part in self._features_layer_slices.items()
        }

    def _compute_contour_histogram(
        self, x_data, y_data, bins, range_xlim, range_ylim
    ):
        """Return ``(counts, x_centers, y_centers)`` for the contour plot.

        Empty bins become NaN so they are left undrawn; counts are kept in
        count-space because the log scaling is applied by ``contour()``.
        """
        h, xedges, yedges = histogram2d(
            x_data, y_data, bins=bins, range=[range_xlim, range_ylim]
        )
        xcenters = xedges[:-1] + ((xedges[1] - xedges[0]) / 2.0)
        ycenters = yedges[:-1] + ((yedges[1] - yedges[0]) / 2.0)

        # Keep histogram in count-space; log handling is applied at contour() via norm='log'.
        h = h.astype(float)
        h[h <= 0] = np.nan

        return h, xcenters, ycenters

    @staticmethod
    def _normalize_rgb(color):
        """Return *color* as an RGB triple of 0-1 floats."""
        return normalize_rgb(color)

    def _make_solid_contour_cmap(self, name, target_color):
        """Create a gradient ramp for solid contour style.

        Delegates to the shared :func:`napari_phasors._utils.
        make_solid_contour_cmap` so the interactive contour plot and the batch
        analysis contour export render identically.
        """
        return make_solid_contour_cmap(name, target_color)

    def _sample_colors_from_cmap(self, cmap, n_colors):
        """Return *n_colors* evenly spaced colours sampled from *cmap*."""
        if n_colors <= 1:
            return [cmap(0.6)]
        return [cmap(i / max(n_colors - 1, 1)) for i in range(n_colors)]

    def _update_contour_plot(self, x_data, y_data, selection_id_data=None):
        """Update or create the contour plot."""
        contour_artist = getattr(
            getattr(self, "canvas_widget", None), "artists", {}
        ).get("CONTOUR")
        if contour_artist is None:
            return

        levels = self.plotter_inputs_widget.contour_levels_spinbox.value()
        linewidths = (
            self.plotter_inputs_widget.contour_linewidth_spinbox.value()
        )
        use_log_norm = True
        cmap = self._resolve_contour_colormap()
        if cmap is None:
            return

        bins = self.plotter_inputs_widget.number_of_bins_spinbox.value()

        range_xlim = self.canvas_widget.axes.get_xlim()
        range_ylim = self.canvas_widget.axes.get_ylim()

        # Calculate aspect maintaining bins similar to histogram
        aspect = (range_xlim[1] - range_xlim[0]) / max(
            range_ylim[1] - range_ylim[0], 1e-6
        )
        if aspect > 1:
            bins_xy = (bins, max(int(bins / aspect), 1))
        else:
            bins_xy = (max(int(bins * aspect), 1), bins)

        with contour_artist.deferred_refresh():
            contour_artist.bins = bins_xy
            contour_artist.levels = levels
            contour_artist.linewidths = linewidths
            contour_artist.log_norm = use_log_norm
            self._set_contour_data(
                contour_artist, x_data, y_data, selection_id_data, cmap
            )
        self._contour_collections = list(contour_artist._contour_collections)

    def _set_contour_data(
        self, contour_artist, x_data, y_data, selection_id_data, cmap
    ):
        """Hand the points to the contour artist, one series per curve set."""
        layer_data = self._get_selected_layer_feature_map()
        has_multiple_layers = len(layer_data) > 1
        display_mode = (
            self._contour_display_mode if has_multiple_layers else "Merged"
        )

        if self._render_contour_by_class(
            x_data, y_data, selection_id_data, cmap
        ):
            return

        if display_mode == "Merged" or not has_multiple_layers:
            merged_cmap = cmap
            if has_multiple_layers:
                if self._contour_merged_style == "solid":
                    merged_cmap = self._make_solid_contour_cmap(
                        "merged_solid",
                        self._contour_merged_color,
                    )
                else:
                    resolved = resolve_colormap_by_name(
                        self._contour_multi_layer_colormap
                    )
                    if resolved is not None:
                        merged_cmap = resolved
            else:
                if self._single_contour_style == "solid":
                    merged_cmap = self._make_solid_contour_cmap(
                        "single_solid",
                        self._single_contour_color,
                    )
                else:
                    single_name = (
                        self._single_contour_colormap
                        or self.plotter_inputs_widget.colormap_combobox.currentText()
                    )
                    resolved = resolve_colormap_by_name(single_name)
                    if resolved is not None:
                        merged_cmap = resolved

            contour_artist.colormap = merged_cmap
            contour_artist.data = self._stack_features(x_data, y_data)
            legend = self.canvas_widget.axes.get_legend()
            if legend is not None:
                with contextlib.suppress(Exception):
                    legend.remove()
            return

        # Multi-series (Individual layers or Grouped): remove colorbar
        self._remove_colorbar()

        if display_mode == "Individual layers":
            items = list(layer_data.items())
            default_colors = self._sample_colors_from_cmap(cmap, len(items))
            grouped_dict = {}
            styles_dict = {}
            group_names = {}
            for idx, (name, (lx, ly)) in enumerate(items):
                grouped_dict[name] = (lx, ly)
                group_names[name] = name
                style = dict(self._contour_layer_styles.get(name, {}))
                style_mode = style.get("mode")
                if style_mode not in ("colormap", "solid"):
                    style_mode = "colormap"
                if style_mode == "colormap":
                    style_cmap_name = style.get(
                        "colormap", self._contour_multi_layer_colormap
                    )
                    styles_dict[name] = {
                        "mode": "colormap",
                        "colormap": style_cmap_name,
                    }
                else:
                    custom = style.get(
                        "color", self._contour_layer_colors.get(name)
                    )
                    if custom is None:
                        custom = default_colors[idx]
                    styles_dict[name] = {"mode": "solid", "color": custom}

            contour_artist.colormap = cmap
            contour_artist.set_grouped_data(
                grouped_dict=grouped_dict,
                styles_dict=styles_dict,
                group_names=group_names,
                show_legend=self._contour_show_legend,
            )
            return

        # Grouped mode
        grouped_items, unassigned = split_items_by_group(
            layer_data, self._contour_group_assignments
        )
        grouped_data = {
            int(gid): [(name, lx, ly) for name, (lx, ly) in members]
            for gid, members in grouped_items.items()
        }
        self._warn_unassigned_layers("contour plot", unassigned)
        group_ids = sorted(grouped_data)
        default_colors = self._sample_colors_from_cmap(cmap, len(group_ids))
        grouped_dict = {}
        styles_dict = {}
        group_names = {}
        for idx, gid in enumerate(group_ids):
            members = grouped_data[gid]
            if not members:
                continue
            gx_all = np.concatenate([gx for _, gx, _ in members])
            gy_all = np.concatenate([gy for _, _, gy in members])
            grouped_dict[int(gid)] = (gx_all, gy_all)
            label = self._contour_group_names.get(int(gid), f"Group {gid}")
            group_names[int(gid)] = label
            style = dict(self._contour_group_styles.get(int(gid), {}))
            style_mode = style.get("mode")
            if style_mode not in ("colormap", "solid"):
                style_mode = "colormap"
            if style_mode == "colormap":
                style_cmap_name = style.get(
                    "colormap", self._contour_multi_layer_colormap
                )
                styles_dict[int(gid)] = {
                    "mode": "colormap",
                    "colormap": style_cmap_name,
                }
            else:
                custom = style.get(
                    "color", self._contour_group_colors.get(int(gid))
                )
                if custom is None:
                    custom = default_colors[idx]
                styles_dict[int(gid)] = {"mode": "solid", "color": custom}

        contour_artist.colormap = cmap
        contour_artist.set_grouped_data(
            grouped_dict=grouped_dict,
            styles_dict=styles_dict,
            group_names=group_names,
            show_legend=self._contour_show_legend,
        )

    def _render_contour_by_class(
        self, x_data, y_data, selection_id_data, cmap
    ):
        """Draw one solid-coloured contour set per selection class.

        Used while automatic clustering colours the phasor plot: each
        cluster's points get contours in the cluster's colour, and points in
        no cluster keep ``cmap``. Returns whether it drew.
        """
        colors = self._selection_contour_colors
        if (
            not colors
            or not isinstance(selection_id_data, np.ndarray)
            or len(selection_id_data) != len(x_data)
        ):
            return False

        self._remove_colorbar()
        x_data = np.asarray(x_data)
        y_data = np.asarray(y_data)
        grouped_dict = {}
        styles_dict = {}
        unassigned = selection_id_data == 0
        if np.any(unassigned):
            grouped_dict[0] = (x_data[unassigned], y_data[unassigned])
            styles_dict[0] = {'mode': 'colormap'}
        for class_id, color in colors.items():
            in_class = selection_id_data == class_id
            if np.any(in_class):
                grouped_dict[class_id] = (x_data[in_class], y_data[in_class])
                styles_dict[class_id] = {'mode': 'solid', 'color': color}

        contour_artist = self.canvas_widget.artists['CONTOUR']
        contour_artist.colormap = cmap
        contour_artist.set_grouped_data(
            grouped_dict=grouped_dict,
            styles_dict=styles_dict,
            show_legend=False,
        )
        return True

    def _update_colorbar(self, colormap=None, mappable=None, label=None):
        """Update or create colorbar for the current plot."""
        self._remove_colorbar()

        # Determine which axes to use for inset
        ax = self.canvas_widget.axes
        self.cax = ax.inset_axes([1.05, 0, 0.05, 1])
        self.cax.set_axes_locator(self._colorbar_locator(ax))

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Attempt to set non-positive ylim on a log-scaled axis will be ignored*",
                category=UserWarning,
            )
            if mappable is not None:
                # Use a specific formatter that allows non-decade log labels for contour levels
                fmt = None

                is_log = False
                if (
                    getattr(mappable, 'norm', None) == 'log'
                    or getattr(mappable, 'norm', None)
                    and isinstance(mappable.norm, LogNorm)
                ):
                    is_log = True

                if is_log:
                    fmt = ticker.LogFormatterSciNotation(labelOnlyBase=False)
                    # If norm='log' was passed to contour, the norm's vmin/vmax might be None (or it might just be the string 'log'),
                    # which makes Colorbar draw an empty box. We set them explicitly from the evaluated levels on the mappable.
                    if getattr(mappable, 'norm', None) == 'log':
                        levels = getattr(mappable, 'levels', [])
                        valid_levels = [lv for lv in levels if lv > 0]
                        if valid_levels:
                            mappable.norm = LogNorm(
                                vmin=min(valid_levels), vmax=max(valid_levels)
                            )
                    elif (
                        getattr(mappable.norm, 'vmin', None) is None
                        or getattr(mappable.norm, 'vmax', None) is None
                    ):
                        levels = getattr(mappable, 'levels', [])
                        valid_levels = [lv for lv in levels if lv > 0]
                        if valid_levels:
                            mappable.norm.vmin = min(valid_levels)
                            mappable.norm.vmax = max(valid_levels)

                self.colorbar = Colorbar(
                    ax=self.cax, mappable=mappable, format=fmt
                )
            elif self.plot_type == 'HISTOGRAM2D' and colormap is not None:
                artist = self.canvas_widget.artists['HISTOGRAM2D']
                norm = artist._get_normalization(
                    artist.histogram[0], is_overlay=False
                )
                self.colorbar = Colorbar(ax=self.cax, cmap=colormap, norm=norm)

        if self.colorbar is not None:
            self.set_colorbar_style(
                color=(
                    "white"
                    if self.plotter_inputs_widget.white_background_checkbox.isChecked()
                    else "black"
                ),
                label=label,
            )

    def _update_mapping_colorbar(self, mappable=None, label=None):
        """Update or create a secondary colorbar for mapping overlays."""
        self._remove_mapping_colorbar()

        if mappable is None:
            return

        ax = self.canvas_widget.axes
        try:
            # Same size as the density colorbar, placed just past its labels.
            self.mapping_cax = ax.inset_axes([1.35, 0, 0.05, 1])
            self.mapping_cax.set_axes_locator(
                self._colorbar_locator(ax, after=lambda: self.cax)
            )
            self.mapping_colorbar = self.canvas_widget.figure.colorbar(
                mappable, cax=self.mapping_cax, orientation='vertical'
            )

            # 1. Scale all text first
            side = getattr(self.canvas_widget, 'width', lambda: 300)()
            self._update_text_sizes_for_canvas(side)

            # 2. Then apply specific style and label to the mapping bar
            self.set_colorbar_style(
                color=(
                    "white"
                    if self.plotter_inputs_widget.white_background_checkbox.isChecked()
                    else "black"
                ),
                label=label,
                is_mapping=True,
            )

            self.canvas_widget.figure.canvas.draw_idle()
        except ValueError:
            self._remove_mapping_colorbar()

    #: Gap (pt) between a colorbar and whatever sits to its left.
    _COLORBAR_GAP_PT = 8

    @classmethod
    def _colorbar_locator(cls, ax, after=None):
        """Return an axes locator that places a colorbar right of *ax*.

        The colorbar keeps the height of the plot and 5 % of its width, and
        sits a fixed ``_COLORBAR_GAP_PT`` past the plot, or past the ticks and
        label of the colorbar returned by *after* when that one is shown.
        Fixed gaps, unlike offsets in axes fractions, do not grow and shrink
        with the plot, so the layout engine can reserve room for them in one
        pass instead of pushing the outer colorbar's labels off the figure.
        """

        def locate(cax, renderer):
            fig = ax.figure
            ax.apply_aspect()
            pos = ax.get_position(original=False)
            fig_w = fig.bbox.width
            gap = cls._COLORBAR_GAP_PT * fig.dpi / 72 / fig_w
            x0 = pos.x1 + gap
            left_bar = after() if after is not None else None
            if left_bar is not None and left_bar.get_visible():
                x0 = left_bar.get_tightbbox(renderer).x1 / fig_w + gap
            return Bbox.from_bounds(x0, pos.y0, 0.05 * pos.width, pos.height)

        return locate

    def _remove_colorbar(self):
        """Remove colorbar if it exists."""
        if self.colorbar is not None:
            with contextlib.suppress(Exception):
                self.colorbar.remove()
            self.colorbar = None
        if hasattr(self, 'cax') and self.cax is not None:
            with contextlib.suppress(Exception):
                self.cax.remove()
            self.cax = None

    def _remove_mapping_colorbar(self):
        """Remove mapping colorbar if it exists."""
        if (
            hasattr(self, 'mapping_colorbar')
            and self.mapping_colorbar is not None
        ):
            with contextlib.suppress(Exception):
                self.mapping_colorbar.remove()
            self.mapping_colorbar = None
        if hasattr(self, 'mapping_cax') and self.mapping_cax is not None:
            with contextlib.suppress(Exception):
                self.mapping_cax.remove()
            self.mapping_cax = None
        if hasattr(self, 'canvas_widget') and self.canvas_widget is not None:
            self.canvas_widget.figure.canvas.draw_idle()

    def _update_plot_elements(self):
        """Update common plot elements like semicircle, axes, etc."""
        if self.toggle_semi_circle:
            self._update_semi_circle_plot(self.canvas_widget.axes)

        self._enforce_axes_aspect()
        self._update_plot_bg_color()

        # Always refresh the phasor centers, even when they are switched off:
        # the dots drawn for a previous selection have to be cleared, not left
        # behind. ``_update_phasor_centers`` no-ops beyond that clean-up when
        # centers are disabled.
        self._update_phasor_centers()

    def plot(self, x_data=None, y_data=None, selection_id_data=None):
        """Plot the selected phasor features efficiently."""
        if not self.has_phasor_data():
            if self.plot_type == 'CONTOUR':
                self._clear_contour_plot()
                self.canvas_widget.figure.canvas.draw_idle()
            return

        if getattr(self, '_updating_plot', False):
            return

        self._updating_plot = True

        try:
            if x_data is None or y_data is None:
                features = self.get_features()
                if features is None:
                    self._blank_plot_for_empty_frame()
                    return
                x_data, y_data = features

            if len(x_data) == 0 or len(y_data) == 0:
                self._blank_plot_for_empty_frame()
                return

            self._unblank_plot_after_empty_frame()
            self._set_active_artist_and_plot(
                self.plot_type, x_data, y_data, selection_id_data
            )

            if (
                hasattr(self, 'phasor_mapping_tab')
                and selection_id_data is None
                and self.tab_widget.currentWidget() is self.phasor_mapping_tab
            ):
                self.phasor_mapping_tab.reapply_if_active()

            # If the user has set a custom zoom, always restore it after
            # plotting — biaplotter resets the axes limits in its data setter.
            if self._user_axes_limits is not None:
                xlim, ylim = self._user_axes_limits
                self.canvas_widget.axes.set_xlim(xlim)
                self.canvas_widget.axes.set_ylim(ylim)
                self.canvas_widget.figure.canvas.draw_idle()
        finally:
            self._updating_plot = False

    def _blank_plot_for_empty_frame(self):
        """Blank the phasor plot when the displayed frame has no samples.

        Only applies in per-frame mode. Without it, a frame that is entirely
        masked or thresholded out would keep showing the previous frame's
        cloud while stepping or playing through a time-lapse.
        """
        if not self.frame_context.is_per_frame:
            return
        for artist in getattr(self.canvas_widget, 'artists', {}).values():
            if hasattr(artist, 'visible'):
                artist.visible = False
        self._clear_contour_plot()
        self._frame_plot_blanked = True
        self.canvas_widget.figure.canvas.draw_idle()

    def _unblank_plot_after_empty_frame(self):
        """Re-show the artist hidden by a previous empty frame."""
        if not getattr(self, '_frame_plot_blanked', False):
            return
        self._frame_plot_blanked = False
        active = getattr(self.canvas_widget, 'active_artist', None)
        for artist in getattr(self.canvas_widget, 'artists', {}).values():
            if hasattr(artist, 'visible'):
                artist.visible = artist is active

    def refresh_current_plot(self):
        """Refresh the current plot with existing data."""
        self.plot()

    def switch_plot_type(self, new_plot_type):
        """Switch between plot types efficiently."""
        self._connect_active_artist_signals()

        features = self.get_features()
        if features is not None:
            x_data, y_data = features
            self._set_active_artist_and_plot(
                new_plot_type, x_data, y_data, selection_id_data=None
            )

            if hasattr(
                self, 'selection_tab'
            ) and self.selection_tab.selection_id not in [None, "None", ""]:
                self.selection_tab.update_phasor_plot_with_selection_id(
                    self.selection_tab.selection_id
                )

    def _set_active_artist_and_plot(
        self, plot_type, x_data, y_data, selection_id_data=None
    ):
        """Set the active artist and update only the relevant plot."""
        if len(x_data) == 0 or len(y_data) == 0:
            return

        cluster_ids = self._cluster_coloring_selection_data()
        if selection_id_data is None:
            selection_id_data = cluster_ids

        old_updating = getattr(self, '_updating_plot', False)
        self._updating_plot = True
        try:
            if plot_type != self.plot_type:
                self.plotter_inputs_widget.plot_type_combobox.blockSignals(
                    True
                )
                display_name = self.PLOT_TYPE_DISPLAY_NAMES.get(
                    plot_type, plot_type
                )
                self.plotter_inputs_widget.plot_type_combobox.setCurrentText(
                    display_name
                )
                self.plotter_inputs_widget.plot_type_combobox.blockSignals(
                    False
                )
                self._connect_active_artist_signals()

            current_active = getattr(self.canvas_widget, 'active_artist', None)

            if plot_type != 'CONTOUR':
                # Hide contour items when switching away (including to NONE)
                self._clear_contour_plot()
                self.canvas_widget.figure.canvas.draw_idle()

            if plot_type == 'HISTOGRAM2D':
                self._update_histogram_plot(x_data, y_data, selection_id_data)
            elif plot_type == 'SCATTER':
                self._remove_colorbar()
                self._update_scatter_plot(x_data, y_data, selection_id_data)
            elif plot_type == 'CONTOUR':
                self._update_contour_plot(x_data, y_data, selection_id_data)
            elif plot_type == 'NONE':
                self._remove_colorbar()

            if plot_type in getattr(self.canvas_widget, 'artists', {}):
                if current_active != plot_type:
                    self.canvas_widget.active_artist = plot_type
            else:
                self.canvas_widget.active_artist = None

            if plot_type not in getattr(self.canvas_widget, 'artists', {}):
                return

            self._update_plot_elements()
        finally:
            self._updating_plot = old_updating

    def _cluster_coloring_selection_data(self):
        """Return per-point cluster ids when the plot is coloured by cluster.

        Asks the automatic clustering mode of the Selection tab for its
        cluster ids and, when it has some, points the histogram and scatter
        overlay colormaps (and the contour colours) at the cluster colours.
        Otherwise the overlay colormaps it replaced are restored and ``None``
        is returned.
        """
        selection_tab = getattr(self, 'selection_tab', None)
        result = None
        if selection_tab is not None:
            result = (
                selection_tab.automatic_clustering_widget.phasor_plot_selection_data()
            )

        artists = getattr(self.canvas_widget, 'artists', {})
        overlay_artists = [
            artists[name]
            for name in ('HISTOGRAM2D', 'SCATTER')
            if name in artists
        ]

        if result is None:
            self._selection_contour_colors = None
            if self._cluster_coloring_active:
                for artist in overlay_artists:
                    saved = self._cluster_saved_overlay_colormaps.get(
                        id(artist)
                    )
                    if saved is not None:
                        artist.overlay_colormap = saved
                self._cluster_saved_overlay_colormaps = {}
                self._cluster_coloring_active = False
            return None

        cluster_ids, colors = result
        if not self._cluster_coloring_active:
            self._cluster_saved_overlay_colormaps = {
                id(artist): artist.overlay_colormap
                for artist in overlay_artists
            }
            self._cluster_coloring_active = True
        overlay_cmap = ListedColormap(
            [(0.0, 0.0, 0.0, 0.0)] + list(colors),
            name='cluster_overlay',
        )
        for artist in overlay_artists:
            artist.overlay_colormap = overlay_cmap
        self._selection_contour_colors = {
            cluster_id: color[:3]
            for cluster_id, color in enumerate(colors, start=1)
        }
        return cluster_ids

    def set_colorbar_style(self, color="white", label=None, is_mapping=False):
        """Set the colorbar style in the canvas widget."""
        cb = self.mapping_colorbar if is_mapping else self.colorbar
        if cb is None:
            return

        side = getattr(self.canvas_widget, 'width', lambda: 300)()
        fs = self._compute_font_size(side)

        # Color the ticks and their labels (both major and minor for log scale)
        cb.ax.yaxis.set_tick_params(
            color=color, labelcolor=color, which='both'
        )
        cb.ax.tick_params(
            axis='y', colors=color, which='both', labelsize=fs, pad=3
        )

        # Color the bounding box (outline)
        cb.outline.set_edgecolor(color)

        # Ensure all spines are colored
        for spine in cb.ax.spines.values():
            spine.set_edgecolor(color)

        # Set the label with correct color and scaled font size
        if label is None:
            label = "Log10(Count)" if isinstance(cb.norm, LogNorm) else "Count"
        cb.ax.yaxis.set_label_position('right')
        cb.set_label(label, color=color, fontsize=fs, labelpad=5)
        cb.ax.yaxis.label.set_visible(True)

        # Force update of tick labels (sometimes needed for older matplotlib)
        for tick_label in cb.ax.get_yticklabels():
            tick_label.set_color(color)
            tick_label.set_fontsize(fs)

    def closeEvent(self, event):
        """Clean up signal connections and child widgets before closing."""
        self._is_closing = True

        # Stop background timers first.
        with contextlib.suppress(AttributeError):
            self._dock_check_timer.stop()
        with contextlib.suppress(AttributeError):
            self._analysis_dock_init_timer.stop()
        with contextlib.suppress(AttributeError):
            self._dock_resize_timer.stop()
        with contextlib.suppress(AttributeError):
            self._layer_selection_timer.stop()
        with contextlib.suppress(AttributeError):
            self._bins_timer.stop()
        with contextlib.suppress(AttributeError):
            self._resize_canvas_timer.stop()
        with contextlib.suppress(AttributeError):
            self._claim_height_timer.stop()
        with contextlib.suppress(AttributeError, RuntimeError):
            self.frame_context.disconnect_viewer()

        # Disconnect timer callbacks to avoid queued invocations during teardown.
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self._dock_check_timer.timeout.disconnect(
                self._check_dock_visibility
            )
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self._analysis_dock_init_timer.timeout.disconnect(
                self._add_analysis_dock_widget
            )
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self._dock_resize_timer.timeout.disconnect(
                self._resize_initial_docks
            )
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self._layer_selection_timer.timeout.disconnect(
                self._process_layer_selection_change
            )
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self._bins_timer.timeout.disconnect(self._process_bins_change)
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self._claim_height_timer.timeout.disconnect(
                self._claim_useful_height
            )

        # Disconnect viewer layer events owned by this widget.
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self.viewer.layers.events.inserted.disconnect(
                self.reset_layer_choices
            )
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            self.viewer.layers.events.removed.disconnect(
                self.reset_layer_choices
            )

        # Disconnect the per-layer event handlers that
        # ``reset_layer_choices`` connected. Without this, those
        # callbacks keep references to this (closing) PlotterWidget,
        # and napari teardown can crash when those events fire on a
        # half-destroyed widget — observed as a segmentation fault in
        # _vispy/canvas.py under PySide6 + Python 3.14.
        for layer in list(self.viewer.layers):
            if isinstance(layer, Image):
                with contextlib.suppress(
                    TypeError, ValueError, AttributeError, RuntimeError
                ):
                    layer.events.name.disconnect(self.reset_layer_choices)
            if isinstance(layer, (Shapes, Labels)):
                with contextlib.suppress(
                    TypeError, ValueError, AttributeError, RuntimeError
                ):
                    layer.events.name.disconnect(self.reset_layer_choices)
            if isinstance(layer, Shapes):
                with contextlib.suppress(
                    TypeError, ValueError, AttributeError, RuntimeError
                ):
                    layer.events.data.disconnect(self._on_mask_data_changed)
            if isinstance(layer, Labels):
                with contextlib.suppress(
                    TypeError, ValueError, AttributeError, RuntimeError
                ):
                    layer.events.paint.disconnect(self._on_mask_data_changed)
                with contextlib.suppress(
                    TypeError, ValueError, AttributeError, RuntimeError
                ):
                    layer.events.set_data.disconnect(
                        self._on_mask_data_changed
                    )
        self._connected_layer_ids.clear()

        # Disconnect combobox-driven callbacks.
        combo = getattr(self, 'image_layers_checkable_combobox', None)
        if combo is not None:
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                combo.primaryLayerChanged.disconnect(
                    self._on_primary_layer_changed
                )
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                combo.selectionChanged.disconnect(self._on_selection_changed)
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                combo.selectionChanged.disconnect(self._update_mask_ui_mode)
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                combo.primaryLayerChanged.disconnect(
                    self._sync_frequency_inputs_from_metadata
                )

        # Destroying the tab widget removes its pages one by one, and each
        # removal emits ``currentChanged``; left connected, that re-ran the
        # tab-switch handler (and the analysis redraws behind it) on tabs
        # that were already being deleted.
        with contextlib.suppress(TypeError, RuntimeError, AttributeError):
            self.tab_widget.currentChanged.disconnect(self._on_tab_changed)

        # Ensure child tabs run their own cleanup.
        for tab_name in (
            'calibration_tab',
            'filter_tab',
            'selection_tab',
            'components_tab',
            'phasor_mapping_tab',
            'fret_tab',
        ):
            tab = getattr(self, tab_name, None)
            if tab is not None:
                with contextlib.suppress(Exception):
                    tab.close()

        # Undo the viewer-wide bottom-corner reassignment made when docking.
        self._restore_bottom_corners()

        # Remove the dock widgets this widget added to the napari window.
        # They wrap our (now closing) child containers; if left registered,
        # napari's own window teardown later tries to delete a dock whose
        # inner widget has already been reparented/deleted, which double-frees
        # under PySide6 and segfaults the xdist worker at end-of-file teardown.
        window = getattr(self.viewer, 'window', None)
        for dock_attr in (
            '_analysis_dock',
            '_histogram_dock',
            '_statistics_dock',
        ):
            dock = getattr(self, dock_attr, None)
            if dock is not None:
                with contextlib.suppress(
                    Exception  # noqa: BLE001 - teardown best-effort
                ):
                    dock.close()
                if window is not None:
                    with contextlib.suppress(
                        Exception  # noqa: BLE001 - teardown best-effort
                    ):
                        window.remove_dock_widget(dock)
                setattr(self, dock_attr, None)

        # Take the dock down too, so closing the plotter widget itself (not
        # just its dock) leaves no empty panel behind. Deliberately resolved
        # from the live parent chain rather than ``_plotter_dock_ref``: when
        # this close came from ``changeEvent`` the widget is already
        # unparented, meaning napari is mid-``remove_dock_widget`` and
        # calling it again here would re-enter its teardown.
        plotter_dock = self._find_plotter_dock()
        if plotter_dock is not None:
            with contextlib.suppress(
                Exception  # noqa: BLE001 - teardown best-effort
            ):
                plotter_dock.close()
            if window is not None:
                with contextlib.suppress(
                    Exception  # noqa: BLE001 - teardown best-effort
                ):
                    window.remove_dock_widget(plotter_dock)
        self._plotter_dock_ref = None

        super().closeEvent(event)
