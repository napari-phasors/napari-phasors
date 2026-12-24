"""
This module contains utility functions used by other modules.

"""

import contextlib
import functools
import io
import os
import re
import warnings
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Polygon as MplPolygon
from napari.layers import Image, Labels
from napari.utils import progress as _napari_progress
from napari.utils.colormaps import AVAILABLE_COLORMAPS
from phasorpy.filter import phasor_filter_pawflim, phasor_threshold
from qtpy.QtCore import (
    QEvent,
    QLineF,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from qtpy.QtGui import (
    QColor,
    QCursor,
    QDoubleValidator,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QStandardItem,
    QStandardItemModel,
)
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionButton,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from superqt import QRangeSlider, QToggleSwitch

from ._mapping_filters import apply_layer_filters
from ._parallel import parallel_filter_median

#: Precisions the phasor arrays may be stored at. ``"native"`` keeps whatever
#: phasorpy produced, which is float64 for the integer signals most raw
#: formats decode to. ``"float32"`` halves the memory every layer occupies.
PHASOR_STORAGE_DTYPES = ("native", "float32")

_phasor_storage_dtype = "native"


def phasor_storage_dtype():
    """Return the precision new phasor layers are stored at."""
    return _phasor_storage_dtype


def set_phasor_storage_dtype(name):
    """Set the precision new phasor layers are stored at.

    A layer holds six full-size arrays -- the intensity twice, and ``G``,
    ``S`` and their unfiltered originals -- so the storage precision is the
    single largest lever on how much memory an open image costs. Halving it
    halves both the resident layer and every transient copy a filter makes.

    Unlike the parallel-processing switch, this one *does* change the
    numbers: phasor coordinates lie in [-1, 1], where float32 carries about
    seven significant digits against float64's sixteen. That is far below
    photon noise in any real acquisition, but it is not bit-identical, so it
    is off by default and applies only to layers read after it is set.

    Parameters
    ----------
    name : str
        One of :data:`PHASOR_STORAGE_DTYPES`.

    Raises
    ------
    ValueError
        If *name* is not one of the supported precisions.
    """
    global _phasor_storage_dtype
    if name not in PHASOR_STORAGE_DTYPES:
        msg = (
            f"unknown phasor storage precision {name!r}; "
            f"expected one of {PHASOR_STORAGE_DTYPES}"
        )
        raise ValueError(msg)
    _phasor_storage_dtype = name


def cast_phasor_storage(*arrays):
    """Return *arrays* at the configured storage precision.

    Integer arrays are left alone -- only the floating-point phasor
    coordinates and intensities are downcast -- and an array already at the
    target precision is returned unchanged rather than copied.

    Parameters
    ----------
    *arrays : array-like or None
        Arrays to cast. ``None`` entries pass straight through, so callers
        can hand over optional metadata without checking first.

    Returns
    -------
    tuple
        One entry per input, in order.
    """
    if _phasor_storage_dtype == "native":
        return arrays

    target = np.dtype(_phasor_storage_dtype)

    def cast(array):
        if array is None:
            return None
        array = np.asarray(array)
        if not np.issubdtype(array.dtype, np.floating):
            return array
        if array.dtype == target or array.dtype.itemsize <= target.itemsize:
            return array
        return array.astype(target)

    return tuple(cast(array) for array in arrays)


def analysis_section_stylesheet():
    """Return the shared stylesheet for titled analysis-tab section boxes.

    Mirrors the Batch Analysis widget's cohesive look: ``QGroupBox`` sections
    get a titled, rounded frame. Uses ``rgba`` so the look stays consistent in
    both the light and dark napari themes.
    """
    return (
        "QGroupBox {"
        "  font-weight: 600;"
        "  border: 1px solid rgba(128, 128, 128, 0.35);"
        "  border-radius: 6px;"
        "  margin-top: 10px;"
        "  padding: 8px 6px 6px 6px;"
        "}"
        "QGroupBox::title {"
        "  subcontrol-origin: margin;"
        "  subcontrol-position: top left;"
        "  left: 8px;"
        "  padding: 0 4px;"
        "}"
    )


#: Look of a card's trash button: flat, red on hover.
TRASH_BUTTON_STYLE = (
    "QPushButton#trashButton { background: transparent; border: none;"
    " border-radius: 3px; padding: 0px; }"
    "QPushButton#trashButton:hover { background: rgba(255, 85, 85, 0.18); }"
)


def make_trash_icon(color="#9a9a9a", size=16):
    """Return a trash-can outline ``QIcon`` drawn in *color*."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidthF(1.3)
    painter.setPen(pen)
    unit = size / 16.0
    painter.drawLine(
        QPointF(2.5 * unit, 4 * unit), QPointF(13.5 * unit, 4 * unit)
    )
    painter.drawRect(QRectF(6 * unit, 2 * unit, 4 * unit, 2 * unit))
    painter.drawRoundedRect(
        QRectF(4 * unit, 4 * unit, 8 * unit, 10 * unit), unit, unit
    )
    for x in (6.7, 9.3):
        painter.drawLine(
            QPointF(x * unit, 6.5 * unit), QPointF(x * unit, 11.5 * unit)
        )
    painter.end()
    return QIcon(pixmap)


def make_trash_button(tooltip, size=22):
    """Return a flat trash-icon button that removes a card or row."""
    from qtpy.QtWidgets import QPushButton

    button = QPushButton()
    button.setObjectName("trashButton")
    button.setIcon(make_trash_icon())
    button.setIconSize(QSize(size - 6, size - 6))
    button.setFixedSize(size, size)
    button.setStyleSheet(TRASH_BUTTON_STYLE)
    button.setCursor(Qt.PointingHandCursor)
    button.setToolTip(tooltip)
    return button


def make_section(title):
    """Return ``(box, layout)`` for a titled section group inside a tab."""
    box = QGroupBox(title)
    layout = QVBoxLayout(box)
    return box, layout


def make_slider_spin_row(
    label, minv, maxv, value, decimals, on_value, *, step=None, tooltip=None
):
    """Return ``(row, slider, spin)``: a labelled slider and spinbox in sync.

    ``on_value`` is called with the float value whenever either control
    changes, so the value can be dragged or typed.
    """
    factor = 10**decimals
    row = QHBoxLayout()
    lbl = QLabel(label)
    row.addWidget(lbl)

    slider = QSlider(Qt.Horizontal)
    slider.setRange(int(round(minv * factor)), int(round(maxv * factor)))
    slider.setValue(int(round(value * factor)))

    spin = QDoubleSpinBox()
    spin.setDecimals(decimals)
    spin.setRange(minv, maxv)
    spin.setSingleStep(step if step is not None else 1.0 / factor)
    spin.setValue(value)
    spin.setMaximumWidth(85)

    if tooltip:
        for w in (lbl, slider, spin):
            w.setToolTip(tooltip)

    syncing = [False]

    def on_slider(iv):
        if syncing[0]:
            return
        syncing[0] = True
        try:
            spin.setValue(iv / factor)
        finally:
            syncing[0] = False
        on_value(iv / factor)

    def on_spin(val):
        if syncing[0]:
            return
        syncing[0] = True
        try:
            slider.setValue(int(round(val * factor)))
        finally:
            syncing[0] = False
        on_value(val)

    slider.valueChanged.connect(on_slider)
    spin.valueChanged.connect(on_spin)

    row.addWidget(slider)
    row.addWidget(spin)
    return row, slider, spin


#: Fallback for :func:`theme_warning_color`, matching the amber napari's own
#: themes use, so the text next to the warning triangle stays legible even if
#: the theme cannot be resolved.
_FALLBACK_WARNING_COLOR = "#e3b617"


def theme_warning_color():
    """Return the current napari theme's warning colour as a hex string.

    Read from the theme rather than hard-coded so the "Experimental" text
    matches the triangle beside it, which napari's stylesheet recolours with
    this same value.
    """
    try:
        from napari.settings import get_settings
        from napari.utils.theme import get_theme

        return get_theme(get_settings().appearance.theme).warning.as_hex()
    except Exception:  # noqa: BLE001 - a missing/renamed theme must not
        # take the widget that asked down with it.
        return _FALLBACK_WARNING_COLOR


#: Logical size, in pixels, to render the "Experimental" warning triangle at.
#: napari's stylesheet pins ``#error_label`` to an 18 px box with 2 px of
#: padding, so 14 px is the content area the label actually has. Drawing
#: larger than this clips the triangle into an unrecognisable wedge, because
#: the pixmap is painted inside that content rect.
WARNING_ICON_SIZE = 14


def warning_pixmap(size=WARNING_ICON_SIZE):
    """Return napari's warning triangle as a pixmap, or ``None``.

    Rendered from napari's own ``warning.svg`` in the theme's warning colour,
    which is exactly what napari's stylesheet does for the ``error_label``
    object name -- so the two agree pixel for pixel and the marker is the one
    napari uses for its own experimental controls.

    ``size`` is a *logical* size. ``QIcon.pixmap`` already does the high-DPI
    work: it renders denser pixels and tags the result with their device
    pixel ratio, so the pixmap keeps the requested logical size. Pre-scaling
    the request, or re-stamping the ratio afterwards, doubles the triangle
    and it then overflows the box the stylesheet gives the label.
    """
    try:
        from napari._qt.qt_resources import QColoredSVGIcon

        icon = QColoredSVGIcon.from_resources("warning").colored(
            theme_warning_color()
        )
    except Exception:  # noqa: BLE001 - a missing resource must not take the
        # widget that asked down with it; the label just stays empty.
        return None
    return icon.pixmap(size, size)


def make_experimental_warning(tooltip, parent=None):
    """Return an "Experimental" banner row marking a feature as unproven.

    The marker is napari's own: ``warning.svg`` -- the triangle with the
    exclamation mark -- in the current theme's warning colour, which is what
    napari puts on its own experimental controls. The icon label carries the
    ``error_label`` object name napari's stylesheet targets *and* renders
    that same resource itself, so it looks right whether or not the
    stylesheet reaches this widget. Reusing napari's icon rather than
    shipping our own keeps every banner identical in every theme.

    Parameters
    ----------
    tooltip : str
        Shown on both the triangle and the text. Say what is unproven and
        what to do about it, not just that the feature is new.
    parent : QWidget, optional
        Parent widget.

    Returns
    -------
    QWidget
        A row holding the triangle and the word "Experimental", left
        aligned. The two labels are exposed as ``icon_label`` and
        ``text_label`` so a caller can keep its own references to them.
    """
    widget = QWidget(parent)
    row = QHBoxLayout(widget)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)

    icon_label = QLabel()
    icon_label.setObjectName("error_label")
    icon_label.setToolTip(tooltip)
    # napari's stylesheet targets ``#error_label`` with ``image: url(...)``,
    # but Qt paints the stylesheet's ``image`` in addition to any pixmap set
    # on the QLabel. When both are active, Qt renders two slightly misaligned
    # triangles, creating a double-triangle visual artifact that fills in the
    # exclamation mark cutout. Suppressing the stylesheet's duplicate image
    # allows the single rendered pixmap to display cleanly with its
    # exclamation mark intact, while retaining the geometry rules of
    # ``#error_label``.
    icon_label.setStyleSheet("image: none;")
    icon_label.setAlignment(Qt.AlignCenter)
    pixmap = warning_pixmap()
    if pixmap is not None:
        icon_label.setPixmap(pixmap)

    text_label = QLabel("Experimental")
    text_label.setToolTip(tooltip)
    text_label.setStyleSheet(f"color: {theme_warning_color()};")

    row.addWidget(icon_label)
    row.addWidget(text_label)
    row.addStretch(1)

    widget.icon_label = icon_label
    widget.text_label = text_label
    return widget


class CurrentPageStackedWidget(QStackedWidget):
    """A ``QStackedWidget`` that sizes itself to the visible page only.

    The default ``QStackedWidget`` reports a size hint wide enough for its
    *widest* page even while that page is hidden, which stops a parent
    layout (e.g. a ``QFormLayout`` field column) from shrinking below a page
    the user cannot currently see. This subclass reports the current page's
    size instead, so hidden pages no longer set a floor on the container's
    width.
    """

    def __init__(self, parent=None):
        """Build the stack and re-query geometry whenever the page changes."""
        super().__init__(parent)
        self.currentChanged.connect(lambda _index: self.updateGeometry())

    def sizeHint(self):
        """Return the visible page's size hint, ignoring hidden pages."""
        widget = self.currentWidget()
        return widget.sizeHint() if widget is not None else super().sizeHint()

    def minimumSizeHint(self):
        """Return the visible page's minimum size hint, ignoring hidden pages."""
        widget = self.currentWidget()
        return (
            widget.minimumSizeHint()
            if widget is not None
            else super().minimumSizeHint()
        )


# Green-outlined "ready" look for a tab's primary action button. ``#27ae60``
# matches the green used for toggles elsewhere in the UI.
_PRIMARY_BUTTON_READY_QSS = (
    "QPushButton {"
    "  border: 2px solid #27ae60;"
    "  border-radius: 6px;"
    "  padding: 6px 12px;"
    "  font-weight: 600;"
    "}"
    "QPushButton:hover { background: rgba(39, 174, 96, 0.12); }"
    "QPushButton:pressed { background: rgba(39, 174, 96, 0.25); }"
    "QPushButton:disabled {"
    "  border-color: rgba(39, 174, 96, 0.35);"
    "  color: gray;"
    "}"
)

# Greyed-out "blocked" look used when required parameters are missing. The
# button stays clickable so a tooltip can explain what is missing.
_PRIMARY_BUTTON_BLOCKED_QSS = (
    "QPushButton {"
    "  border: 2px solid rgba(128, 128, 128, 0.5);"
    "  border-radius: 6px;"
    "  padding: 6px 12px;"
    "  font-weight: 600;"
    "  color: gray;"
    "}"
)


#: Text colour of the notes cautioning about the layers' settings.
SETTINGS_NOTE_COLOR = "#e67e22"


def create_settings_note_label(parent=None):
    """Return a hidden, word-wrapped label for settings cautions.

    Tabs place it next to their run button and fill it through
    :func:`set_settings_note`, e.g. with the frequencies stored in the other
    selected layers.
    """
    label = QLabel(parent)
    label.setObjectName("settings_note")
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {SETTINGS_NOTE_COLOR};")
    label.setHidden(True)
    return label


def set_settings_note(label, messages):
    """Show *messages* (empty ones skipped) in *label*, or hide it."""
    messages = [message for message in messages if message]
    label.setText("\n".join(f"⚠ {message}" for message in messages))
    # An unparented label would pop up as its own window.
    if label.parentWidget() is not None:
        label.setHidden(not messages)


def emphasize_primary_button(button):
    """Style ``button`` as a tab's prominent primary action (green outline).

    Used for the single Run/Apply button of each analysis tab so it stands out
    from secondary controls.
    """
    button.setStyleSheet(_PRIMARY_BUTTON_READY_QSS)
    return button


def setup_primary_button(button, validator, run_callback, ready_tooltip=""):
    """Wire ``button`` as a *validated* primary action.

    ``validator()`` returns ``None`` when the action can run, otherwise a short
    message naming the first missing required parameter. The button shows the
    green "ready" outline when runnable and a greyed-out look while blocked.
    The button stays clickable while blocked: clicking it then pops a tooltip
    with the reason (and re-evaluates) instead of running ``run_callback``.

    Returns a ``refresh`` callable that re-evaluates the validator and updates
    the button's look and tooltip; call it whenever the relevant inputs change
    (e.g. from a layer-selection change or an input field's ``textChanged``).
    """

    def refresh():
        reason = validator()
        if reason:
            button.setStyleSheet(_PRIMARY_BUTTON_BLOCKED_QSS)
            button.setToolTip(reason)
        else:
            button.setStyleSheet(_PRIMARY_BUTTON_READY_QSS)
            button.setToolTip(ready_tooltip)

    def _on_clicked():
        reason = validator()
        refresh()
        if reason:
            QToolTip.showText(QCursor.pos(), reason, button)
            return
        run_callback()

    button.clicked.connect(_on_clicked)
    refresh()
    return refresh


class AutoUpdateMixin:
    """Adds an "Autoupdate" toggle that re-runs a tab's analysis on change.

    Analysis tabs normally recompute only when their primary button is
    clicked. A tab mixing this in calls :meth:`_build_autoupdate_toggle` to
    create the switch, and then :meth:`request_autoupdate` from every place
    that changes something the result depends on -- its own inputs, and the
    external events the parent plotter forwards (a filter or calibration that
    rewrote the phasor data, a new harmonic, a different layer selection).

    The analysis only re-runs while the toggle is on *and* the tab's validator
    reports that the inputs are complete, so a half-filled form never triggers
    a run. Re-entrancy is blocked: an analysis writes layers and metadata,
    which fires the very signals that requested it.
    """

    #: Class-level defaults so ``request_autoupdate`` is safe to call on a tab
    #: that has not built its toggle yet (e.g. during ``__init__``).
    _autoupdate_enabled = False
    _autoupdate_running = False
    _autoupdate_validator = None
    _autoupdate_action = None
    _autoupdate_run_button = None

    def _build_autoupdate_toggle(self, run_button, validator, action, tooltip):
        """Create the "Autoupdate" switch and return the widget holding it.

        ``run_button`` is the tab's primary button; it is disabled while
        autoupdate is on, since the analysis then runs on its own.
        """
        self._autoupdate_validator = validator
        self._autoupdate_action = action
        self._autoupdate_run_button = run_button

        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        self.autoupdate_check = QToggleSwitch("Autoupdate")
        self.autoupdate_check.onColor = QColor("#27ae60")  # Nice Green
        self.autoupdate_check.setChecked(False)
        self.autoupdate_check.setToolTip(tooltip)
        self.autoupdate_check.toggled.connect(self._on_autoupdate_toggled)
        row.addWidget(self.autoupdate_check)
        self.autoupdate_container = container
        return container

    def _build_run_row(self, run_button, validator, action, tooltip):
        """Return the row a tab pins under its scroll area.

        The tab's primary button, with the "Autoupdate" switch beside it on
        the right. Kept outside the scrolling content so the action that
        runs the analysis is where it can be reached without scrolling,
        whatever the tab's settings are doing above it.
        """
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(run_button, 1)
        row.addWidget(
            self._build_autoupdate_toggle(
                run_button, validator, action, tooltip
            )
        )
        return container

    def _on_autoupdate_toggled(self, checked):
        """Handle the Autoupdate switch changing state."""
        self._autoupdate_enabled = bool(checked)
        if self._autoupdate_run_button is not None:
            self._autoupdate_run_button.setEnabled(
                not self._autoupdate_enabled
            )
        if self._autoupdate_enabled:
            self.request_autoupdate()

    def autoupdate_enabled(self):
        """Return whether the tab re-runs its analysis automatically."""
        return bool(self._autoupdate_enabled)

    def request_autoupdate(self):
        """Re-run the analysis if autoupdate is on and the inputs are valid.

        Returns ``True`` when the analysis actually ran.
        """
        if not self._autoupdate_enabled or self._autoupdate_running:
            return False
        if self._autoupdate_action is None:
            return False
        if (
            self._autoupdate_validator is not None
            and self._autoupdate_validator() is not None
        ):
            return False
        self._autoupdate_running = True
        try:
            self._autoupdate_action()
        finally:
            self._autoupdate_running = False
        return True


def _check_state_value(state):
    """Return the integer value of a Qt check-state.

    In PyQt5 ``Qt.Checked`` is already an int; in PyQt6 it is a
    ``Qt.CheckState`` enum member whose integer value is in ``.value``.
    This helper normalises both cases so comparisons work with either
    binding. Items without a check state (e.g. the non-checkable
    "All"/"None" header rows) yield ``None`` from
    ``index.data(Qt.CheckStateRole)`` and are treated as unchecked.
    """
    if state is None:
        return 0
    return state.value if hasattr(state, 'value') else int(state)


def resolve_colormap_by_name(cmap_name):
    """Resolve colormap name to a Matplotlib colormap object."""
    if (
        cmap_name == "Select color..."
        or cmap_name is None
        or not isinstance(cmap_name, str)
    ):
        return None

    from matplotlib.colors import LinearSegmentedColormap
    from napari.utils import colormaps as napari_colormaps

    if cmap_name in napari_colormaps.ALL_COLORMAPS:
        napari_cmap = napari_colormaps.ALL_COLORMAPS[cmap_name]
        return LinearSegmentedColormap.from_list(cmap_name, napari_cmap.colors)

    try:
        return plt.get_cmap(cmap_name)
    except (ValueError, TypeError):
        return None


# Phasor-mapping output quantities that are lifetimes and therefore require a
# laser frequency to compute. Shared by the Phasor Mapping tab and the batch
# analysis pipeline so the two never disagree on which outputs need a frequency.
LIFETIME_OUTPUT_TYPES = frozenset(
    {
        "Apparent Phase Lifetime",
        "Apparent Modulation Lifetime",
        "Normal Lifetime",
    }
)


def required_component_harmonics(num_components):
    """Return the minimum number of harmonics an N-component analysis needs.

    A single harmonic provides two independent coordinates (G and S), which —
    together with the unit-sum constraint — supports up to 3 components. Each
    additional harmonic adds two more coordinates, so ``n`` components need
    ``ceil((n - 1) / 2)`` harmonics (at least 2 once more than 3 components are
    used). Shared by the interactive Components tab and the batch analysis
    pipeline so both agree on the requirement.
    """
    if num_components <= 3:
        return 1
    return max(2, int(np.ceil((num_components - 1) / 2)))


def normalize_rgb(color):
    """Return an RGB tuple in the 0–1 range from a color spec, or ``None``.

    Accepts ``None`` (returns ``None``), a Matplotlib color string, or an
    array-like of 3+ channels (scaled down from 0–255 when any value exceeds
    1). Shared by the Plotter and the batch analysis contour rendering.
    """
    if color is None:
        return None
    if isinstance(color, str):
        from matplotlib.colors import to_rgb

        return to_rgb(color)
    arr = np.asarray(color, dtype=float)
    if arr.max(initial=0) > 1.0:
        arr = arr / 255.0
    return tuple(arr[:3])


def make_solid_contour_cmap(name, target_color):
    """Build a solid-color contour colormap ramp.

    Blends the target color with white at the low end (50%) so low-density
    contours stay visible instead of washing out to gray, while preserving the
    hue. Shared by the Plotter and the batch analysis contour rendering.
    """
    target = np.asarray(normalize_rgb(target_color), dtype=float)
    low_color = np.clip(target + (1.0 - target) * 0.5, 0.0, 1.0)
    return LinearSegmentedColormap.from_list(
        name, [tuple(low_color), tuple(target)]
    )


def colormap_max_color(cmap_name):
    """Return the RGB at the top of *cmap_name*, or None if unresolvable.

    Dialogs that only offer solid colours use it to show a group that was
    given a colormap elsewhere in a matching colour, so the same group looks
    the same wherever it is configured.
    """
    cmap = resolve_colormap_by_name(cmap_name)
    if cmap is None:
        return None
    return tuple(float(channel) for channel in cmap(1.0)[:3])


def group_style_mode(style, default='solid'):
    """Return ``"colormap"`` or ``"solid"`` from a group style dict.

    Group styles reach this module under two spellings: the contour dialog
    and its renderer use ``"mode"``, while the copy persisted in layer
    metadata uses ``"style"``. Read either so a style survives the round trip.
    """
    if not isinstance(style, dict):
        return default
    mode = style.get('mode', style.get('style'))
    return mode if mode in ('colormap', 'solid') else default


class PopoutWindowMixin:
    """Mixin that turns a napari dock-widget contribution into a standalone window.

    napari always wraps a widget contribution in a ``QDockWidget``. Recent napari
    versions re-dock such widgets when dragged and can leave them stuck
    un-undockable. To behave like a separate, non-dockable window instead, a
    widget can inherit this mixin (before ``QWidget``) and expose a ``self.viewer``
    attribute. On first show the widget detaches from the dock and is re-shown as
    an independent top-level window owned by napari's main window (kept alive and
    closed together with napari).

    Subclasses may override the class attributes:

    ``_popout_title``
        Window title (defaults to the existing title).
    ``_popout_max_width``
        Upper bound on the window width, so wide content (e.g. many tabs) never
        overflows small displays.
    ``_popout_min_width``
        Lower bound on the *initial* window width, for content whose natural
        width hint is narrower than is comfortable to work in. This only sets
        the size the window opens at; the widget's ``minimumWidth`` still
        governs how far the user can shrink it afterwards.
    ``_popout_height``
        Fixed window height. Leave ``None`` to use the widget's natural height
        (appropriate for compact, non-scrolling widgets); set a value for tall,
        scroll-area-based widgets whose natural height hint is unreliable.
    """

    _popout_title = None
    _popout_max_width = 540
    _popout_min_width = 360
    _popout_height = None

    def showEvent(self, event):
        """Schedule the one-time pop-out to a window on first show."""
        super().showEvent(event)
        if not getattr(self, "_floated", False):
            self._floated = True
            # Defer so napari finishes wiring up the dock before we remove it.
            # Parent the timer to self (single-shot) so Qt cancels it when the
            # widget is destroyed; a bare ``QTimer.singleShot(0, self.method)``
            # is orphaned and can fire into a freed C++ object during teardown
            # (a PySide6 segfault).
            self._popout_timer = QTimer(self)
            self._popout_timer.setSingleShot(True)
            self._popout_timer.timeout.connect(self._popout_to_window)
            self._popout_timer.start(0)

    def _popout_to_window(self):
        """Detach from the napari dock and become a separate top-level window."""
        from qtpy.QtWidgets import QApplication

        viewer = getattr(self, "viewer", None)
        window = getattr(viewer, "window", None)
        main_window = getattr(window, "_qt_window", None)

        # Remove the QDockWidget wrapper napari created. ``remove_dock_widget``
        # also reparents this widget out of the dock (``setParent(None)``).
        if window is not None:
            try:
                window.remove_dock_widget(self)
            except (LookupError, AttributeError, RuntimeError):
                self._detach_from_dock_parent()
        else:
            self._detach_from_dock_parent()

        # Reparent onto napari's main window with the ``Window`` flag: an
        # independent top-level window (never dockable) kept alive by, and closed
        # together with, napari. Fall back to a parentless window if needed.
        if main_window is not None:
            self.setParent(main_window, Qt.Window)
        else:
            self.setParent(None)
            self.setWindowFlags(Qt.Window)
        if self._popout_title:
            self.setWindowTitle(self._popout_title)

        # Size to fit the content but stay comfortably inside the screen so it
        # never spills off smaller displays.
        screen = QApplication.primaryScreen().availableGeometry()
        max_width = min(self._popout_max_width, screen.width() - 80)
        width = max(
            self._popout_min_width, min(self.sizeHint().width(), max_width)
        )
        # The minimum is a comfort floor, not a guarantee: never let it push the
        # window past what the screen allows.
        width = min(width, max_width)
        if self._popout_height:
            height = min(self._popout_height, screen.height() - 120)
        else:
            height = min(self.sizeHint().height(), screen.height() - 120)
        height = max(300, height)
        self.resize(width, height)
        self.move(
            screen.center().x() - width // 2,
            screen.center().y() - height // 2,
        )
        self.show()
        self.raise_()
        self.activateWindow()

    def _detach_from_dock_parent(self):
        """Fallback: unparent this widget from its enclosing ``QDockWidget``."""
        from qtpy.QtWidgets import QDockWidget

        parent = self.parent()
        while parent is not None:
            if isinstance(parent, QDockWidget):
                parent.setWidget(None)
                self.setParent(None)
                parent.setParent(None)
                parent.deleteLater()
                break
            parent = parent.parent()


EXTRA_MATPLOTLIB_COLORMAPS = (
    'jet',
    'nipy_spectral',
    'ocean',
    'gnuplot2',
    'gnuplot',
    'rainbow',
    'brg',
    'summer',
    'winter',
    'spring',
    'autumn',
    'cool',
)


def register_extra_colormaps() -> None:
    """Make extra matplotlib colormaps selectable in napari's layer controls.

    Napari's built-in colormap dropdown does not ship these matplotlib
    colormaps by default, so this registers them globally the first time it
    is called, making them available for any image or labels layer, not only
    ones created by this plugin.
    """
    from napari.utils.colormaps import AVAILABLE_COLORMAPS
    from napari.utils.colormaps import Colormap as NapariColormap

    for name in EXTRA_MATPLOTLIB_COLORMAPS:
        if name in AVAILABLE_COLORMAPS:
            continue
        colors = plt.get_cmap(name)(np.linspace(0, 1, 256))
        colormap = NapariColormap(colors=colors, name=name, display_name=name)
        if hasattr(AVAILABLE_COLORMAPS, "add_colormap_if_missing"):
            AVAILABLE_COLORMAPS.add_colormap_if_missing(colormap)
        else:
            AVAILABLE_COLORMAPS[name] = colormap


def available_colormap_names() -> list:
    """Names of all colormaps offered in this plugin's colormap comboboxes.

    Extends napari's built-in colormap list with the extra matplotlib
    colormaps registered by :func:`register_extra_colormaps`, so widgets that
    list colormaps (e.g. the histogram 2D colormap, phasor mapping, plotter
    contours) also offer them.
    """
    from napari.utils import colormaps as napari_colormaps

    names = list(napari_colormaps.ALL_COLORMAPS.keys())
    names.extend(
        name
        for name in EXTRA_MATPLOTLIB_COLORMAPS
        if name not in napari_colormaps.ALL_COLORMAPS
    )
    return names


def create_napari_colormap_from_qcolor(color: QColor, name: str = "custom"):
    """Create a napari Colormap ramp from black to the given QColor."""
    from napari.utils import colormaps as napari_colormaps

    r, g, b, a = color.getRgbF()
    rgba = np.array([[0.0, 0.0, 0.0, a], [r, g, b, a]], dtype=np.float32)
    return napari_colormaps.Colormap(colors=rgba, name=name)


def create_mpl_colormap_from_qcolor(color: QColor, name: str = "custom"):
    """Create a Matplotlib colormap ramp from black to the given QColor."""
    return LinearSegmentedColormap.from_list(
        name, [(0.0, 0.0, 0.0), color.name()]
    )


def resolve_napari_layer_colormap(
    cmap_name,
    *,
    custom_color: QColor | None = None,
    sentinel: str = "Select color...",
):
    """Resolve combobox selection to a napari layer-compatible colormap.

    Returns either a valid colormap name string or a napari Colormap object.
    """
    if cmap_name != sentinel:
        return cmap_name
    if custom_color is None:
        return None
    return create_napari_colormap_from_qcolor(custom_color)


#: The colormaps napari (and matplotlib, which it falls back to) knows
#: before any layer registers its own. A layer's colormap is registered
#: under its name as soon as it is used, so only these names are sure to be
#: found again in another session.
BUILTIN_COLORMAP_NAMES = frozenset(AVAILABLE_COLORMAPS) | frozenset(
    plt.colormaps()
)


def layer_colormap_to_settings(colormap, gamma=None) -> dict:
    """Return a JSON-friendly description of a layer's colormap.

    Both the name and the colours are kept: the name restores a built-in
    colormap exactly, and the colours rebuild a custom one (a picked solid
    colour, say) in a session where that name means nothing.

    Parameters
    ----------
    colormap : napari.utils.colormaps.Colormap
        The layer's colormap.
    gamma : float, optional
        The layer's gamma, stored alongside when given.

    Returns
    -------
    dict
        ``{"colormap_name", "colormap_colors", "gamma"}``.
    """
    colors = getattr(colormap, "colors", None)
    return {
        "colormap_name": getattr(colormap, "name", None),
        "colormap_colors": (
            np.asarray(colors, dtype=float).tolist()
            if colors is not None
            else None
        ),
        "gamma": None if gamma is None else float(gamma),
    }


def layer_colormap_from_settings(entry):
    """Return a layer colormap stored by :func:`layer_colormap_to_settings`.

    A name that napari already knows with the same colours comes back as that
    name, so the layer shows the familiar entry in its colormap menu. Anything
    else is rebuilt from the stored colours. Returns None when *entry* holds
    nothing usable.
    """
    if not isinstance(entry, dict):
        return None
    from napari.utils.colormaps import AVAILABLE_COLORMAPS, Colormap

    name = entry.get("colormap_name")
    colors = entry.get("colormap_colors")
    known = AVAILABLE_COLORMAPS.get(name) if isinstance(name, str) else None
    if colors is None:
        return name if known is not None else None
    colors = np.asarray(colors, dtype=float)
    if (
        colors.ndim != 2
        or colors.shape[0] < 2
        or colors.shape[1] not in (3, 4)
    ):
        return name if known is not None else None
    if known is not None:
        known_colors = np.asarray(known.colors, dtype=float)
        if known_colors.shape == colors.shape and np.allclose(
            known_colors, colors
        ):
            return name
    return Colormap(colors=colors, name=name or "custom")


#: Rendered colormap icons, keyed by size and by the colours they show.
#: Building one samples the colormap once per pixel column, and the combo
#: boxes that show them are repopulated whenever the layer list changes, so
#: the same few dozen icons would otherwise be redrawn hundreds of times in
#: a single edit.
_COLORMAP_ICON_CACHE = {}
#: How many icons to keep before starting over, so a session that keeps
#: defining colormaps cannot grow the cache without bound.
_COLORMAP_ICON_CACHE_MAX = 512


def _colormap_icon_key(cmap_name, width, height):
    """Return a cache key identifying the icon *cmap_name* would render to.

    A napari colormap is keyed by its colours rather than by its name: the
    registry is writable, so a name can come back meaning something else,
    and an icon that no longer matches its layer is worse than a redraw.
    Matplotlib's registered colormaps do not change under their name.
    """
    from napari.utils import colormaps as napari_colormaps

    napari_cmap = napari_colormaps.ALL_COLORMAPS.get(cmap_name)
    colors = None
    if napari_cmap is not None:
        with contextlib.suppress(TypeError, ValueError):
            colors = np.asarray(napari_cmap.colors, dtype=float).tobytes()
    return (width, height, cmap_name, colors)


def create_colormap_icon(cmap_name, width=25, height=10):
    """Create a QIcon representing the colormap."""
    key = None
    if isinstance(cmap_name, str):
        key = _colormap_icon_key(cmap_name, width, height)
        cached = _COLORMAP_ICON_CACHE.get(key)
        if cached is not None:
            return cached

    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.transparent)

    cmap = resolve_colormap_by_name(cmap_name)
    if cmap is None:
        return QIcon(pixmap)

    painter = QPainter(pixmap)
    try:
        for x in range(width):
            rgba = cmap(x / max(width - 1, 1))
            painter.setPen(
                QColor(
                    int(max(0, min(255, rgba[0] * 255))),
                    int(max(0, min(255, rgba[1] * 255))),
                    int(max(0, min(255, rgba[2] * 255))),
                    255,
                )
            )
            painter.drawLine(x, 0, x, height - 1)
    finally:
        painter.end()

    icon = QIcon(pixmap)
    if key is not None:
        if len(_COLORMAP_ICON_CACHE) >= _COLORMAP_ICON_CACHE_MAX:
            _COLORMAP_ICON_CACHE.clear()
        _COLORMAP_ICON_CACHE[key] = icon
    return icon


def populate_colormap_combobox(
    combo, include_select_color=True, selected=None, available_colormaps=None
):
    """Populate a QComboBox with colormap names and icons."""
    if available_colormaps is None:
        available_colormaps = available_colormap_names()

    was_blocked = combo.blockSignals(True)
    try:
        combo.setIconSize(QSize(25, 10))
        # Ensure the dropdown list has consistent, spacious row heights
        if not hasattr(combo, "_colormap_delegate_set"):
            combo.view().setItemDelegate(_ColormapDelegate(combo))
            combo._colormap_delegate_set = True
        combo.clear()
        if include_select_color:
            combo.addItem("Select color...")

        for cmap_name in available_colormaps:
            combo.addItem(create_colormap_icon(cmap_name), cmap_name)

        if selected is not None:
            combo.setCurrentText(selected)
        elif combo.count() > 0:
            combo.setCurrentIndex(0)
    finally:
        combo.blockSignals(was_blocked)


if TYPE_CHECKING:
    import napari


class ColormapLegendProxy:
    """Proxy handle for drawing colormap lines in legend entries.

    Parameters
    ----------
    cmap : matplotlib.colors.Colormap
        Colormap used to render the legend line.
    linewidth : float
        Line width for the legend sample.
    style : {"full", "categorical"}
        "full" draws a continuous gradient.
        "categorical" draws discrete color blocks/segments.
    n_colors : int
        Number of color segments used in categorical mode.
    """

    def __init__(self, cmap, linewidth, style="full", n_colors=6):
        """Store the colormap and line style used to draw the legend entry."""
        self.cmap = cmap
        self.linewidth = linewidth
        self.style = style
        self.n_colors = max(int(n_colors), 2)


class ColormapLegendHandler(HandlerBase):
    """Legend handler that renders continuous or categorical colormap lines."""

    def create_artists(
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        """Return the artists drawing *orig_handle*'s colormap sample line.

        Renders discrete blocks for a "categorical" handle and a continuous
        gradient otherwise.
        """
        y = ydescent + (height * 0.5)

        if getattr(orig_handle, "style", "full") == "categorical":
            n_segments = max(int(getattr(orig_handle, "n_colors", 6)), 2)
            x_edges = np.linspace(xdescent, xdescent + width, n_segments + 1)
            segments = [
                ((x_edges[i], y), (x_edges[i + 1], y))
                for i in range(n_segments)
            ]
            color_positions = np.linspace(0.0, 1.0, n_segments)
            colors = [orig_handle.cmap(p) for p in color_positions]
            collection = LineCollection(
                segments,
                colors=colors,
                linewidths=orig_handle.linewidth,
                transform=trans,
            )
            return [collection]

        n_segments = 24
        x = np.linspace(xdescent, xdescent + width, n_segments)
        segments = [((x[i], y), (x[i + 1], y)) for i in range(n_segments - 1)]
        collection = LineCollection(
            segments,
            cmap=orig_handle.cmap,
            linewidths=orig_handle.linewidth,
            transform=trans,
        )
        collection.set_array(np.linspace(0.0, 1.0, n_segments - 1))
        return [collection]


def show_activity_progress(desc="Processing...", total=0, **kwargs):
    """Create a napari progress bar that shows in the activity dock.

    For operations running on the main thread (like file readers), the
    progress bar appears as animated blue dots in the status bar. For
    widget operations that call ``QApplication.processEvents()`` between
    steps, the full progress bar is visible in the activity dock.

    Parameters
    ----------
    desc : str
        Description shown in the progress bar.
    total : int
        Number of steps. Use 0 for indeterminate.

    Returns
    -------
    progress
        A napari progress bar instance.
    """
    app = QApplication.instance()
    # napari's progress bar is a Qt object with a timer; creating it off the
    # GUI thread (e.g. from a batch worker thread) is unsafe and emits
    # "Cannot set parent / Timers cannot be started from another thread"
    # warnings. Return a no-op progress in that case.
    if app is not None and QThread.currentThread() != app.thread():
        return _NullProgress()
    pbr = _napari_progress(desc=desc, total=total, **kwargs)
    # Force the UI to process the new progress bar
    if app:
        app.processEvents()
    return pbr


class _NullProgress:
    """No-op stand-in for ``napari.utils.progress`` (used off the GUI thread).

    Implements the subset of the progress API used by the readers so callers
    work unchanged when no progress bar can be shown.
    """

    def update(self, *args, **kwargs):
        """Accept a progress update and discard it."""

    def set_description(self, *args, **kwargs):
        """Accept a description change and discard it."""

    def increment(self, *args, **kwargs):
        """Accept a progress increment and discard it."""

    def close(self):
        """Close the progress bar; a no-op here."""

    def __enter__(self):
        """Enter the context manager, returning this no-op progress bar."""
        return self

    def __exit__(self, *exc):
        """Exit the context manager without suppressing exceptions."""
        return False

    def __iter__(self):
        """Return an empty iterator, matching the wrapped progress API."""
        return iter(())


def threshold_otsu(data, nbins=256):
    """Calculate Otsu's threshold for the given data.

    Otsu's method finds the threshold that minimizes the weighted
    within-class variance, which is equivalent to maximizing the
    between-class variance.

    Parameters
    ----------
    data : np.ndarray
        1D array of values (NaN values should be removed beforehand).
    nbins : int, optional
        Number of histogram bins. Default is 256.

    Returns
    -------
    float
        The optimal threshold value.

    References
    ----------
    .. [1] Otsu, N., "A Threshold Selection Method from Gray-Level
           Histograms", IEEE Transactions on Systems, Man, and
           Cybernetics, vol. 9, no. 1, pp. 62-66, 1979.
    """
    data = np.asarray(data, dtype=float).ravel()

    if data.size == 0:
        return 0.0

    min_val, max_val = data.min(), data.max()
    if min_val == max_val:
        return float(min_val)

    counts, bin_edges = np.histogram(
        data, bins=nbins, range=(min_val, max_val)
    )
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    # Class probabilities and means for all possible thresholds
    weight1 = np.cumsum(counts)
    weight2 = np.cumsum(counts[::-1])[::-1]

    # Avoid division by zero
    mean1 = np.cumsum(counts * bin_centers) / np.maximum(weight1, 1)
    mean2 = np.cumsum((counts * bin_centers)[::-1])[::-1] / np.maximum(
        weight2, 1
    )

    # Between-class variance
    variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2

    idx = np.argmax(variance)
    return float(bin_centers[idx])


def threshold_li(data, initial_guess=None, tolerance=None):
    """Calculate Li's minimum cross-entropy threshold.

    Li's iterative method [Li1993]_ [Li1998]_ finds the threshold that minimizes the
    cross-entropy between the foreground and background distributions.

    This implementation matches scikit-image's ``threshold_li`` by
    shifting the data so that the minimum is zero before iterating,
    then adding the shift back to the final threshold.

    Parameters
    ----------
    data : np.ndarray
        1D array of values (NaN values should be removed beforehand).
    initial_guess : float, optional
        Starting threshold. If None, uses the mean of the data.
    tolerance : float, optional
        Convergence tolerance. If None, uses half the smallest
        difference between unique values.

    Returns
    -------
    float
        The optimal threshold value.

    References
    ----------
    .. [Li1993] Li, C.H. and Lee, C.K., "Minimum Cross Entropy Thresholding",
           Pattern Recognition, vol. 26, no. 4, pp. 617-625, 1993.
    .. [Li1998] Li, C.H. and Tam, P.K.S., "An Iterative Algorithm for Minimum
           Cross Entropy Thresholding", Pattern Recognition Letters,
           vol. 19, no. 8, pp. 771-776, 1998.
    """
    data = np.asarray(data, dtype=float).ravel()

    if data.size == 0:
        return 0.0

    min_val, max_val = data.min(), data.max()
    if min_val == max_val:
        return float(min_val)

    # Shift data so that minimum is 0 (Li's method requires positive values
    # and the shift affects the threshold due to the logarithm).
    image_min = float(min_val)
    data = data - image_min

    if tolerance is None:
        sorted_unique = np.unique(data)
        if len(sorted_unique) > 1:
            diffs = np.diff(sorted_unique)
            tolerance = diffs[diffs > 0].min() / 2.0
        else:
            return float(min_val)

    # Initialise with the convention used by scikit-image:
    # t_next holds the *candidate* threshold, t_curr the *previous* one.
    if initial_guess is None:
        t_next = float(np.mean(data))
    else:
        t_next = float(initial_guess) - image_min

    t_curr = -2 * tolerance  # ensure first iteration always runs

    while abs(t_next - t_curr) > tolerance:
        t_curr = t_next
        foreground = data > t_curr
        mean_fore = np.mean(data[foreground])
        mean_back = np.mean(data[~foreground])

        if mean_back == 0.0:
            break

        t_next = (mean_back - mean_fore) / (
            np.log(mean_back) - np.log(mean_fore)
        )

    return float(t_next + image_min)


def threshold_yen(data, nbins=256):
    """Calculate Yen's threshold.

    Yen's method [Yen1995]_ maximizes the correlation between the original and
    thresholded images in terms of their entropy.

    Parameters
    ----------
    data : np.ndarray
        1D array of values (NaN values should be removed beforehand).
    nbins : int, optional
        Number of histogram bins. Default is 256.

    Returns
    -------
    float
        The optimal threshold value.

    References
    ----------
    .. [Yen1995] Yen, J.C., Chang, F.J., and Chang, S., "A New Criterion for
           Automatic Multilevel Thresholding", IEEE Transactions on Image
           Processing, vol. 4, no. 3, pp. 370-378, 1995.
    """
    data = np.asarray(data, dtype=float).ravel()

    if data.size == 0:
        return 0.0

    min_val, max_val = data.min(), data.max()
    if min_val == max_val:
        return float(min_val)

    counts, bin_edges = np.histogram(
        data, bins=nbins, range=(min_val, max_val)
    )
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    # Normalize to probabilities
    total = counts.sum()
    if total == 0:
        return float(min_val)

    pmf = counts.astype(float) / total

    # Cumulative sums
    P1 = np.cumsum(pmf)  # P(class 1)
    P1_sq = np.cumsum(pmf**2)  # sum of p_i^2 for class 1
    P2_sq = np.cumsum(pmf[::-1] ** 2)[::-1]  # sum of p_j^2 for class 2

    # Yen's criterion (Eq. 4 in [Yen1995]):
    #   crit = log( (P1*(1-P1))^2 / (P1_sq * P2_sq) )
    crit = np.log(
        ((P1_sq[:-1] * P2_sq[1:]) ** -1) * (P1[:-1] * (1.0 - P1[:-1])) ** 2
    )

    idx = np.argmax(crit)
    return float(bin_centers[idx])


def validate_harmonics_for_wavelet(harmonics):
    """Validate that harmonics have their double or half correspondent.

    Parameters
    ----------
    harmonics : array-like
        Array of harmonic values

    Returns
    -------
    bool
        True if harmonics are valid for wavelet filtering, False otherwise
    """
    harmonics = np.atleast_1d(harmonics)

    for harmonic in harmonics:
        # Check if double or half exists
        has_double = (harmonic * 2) in harmonics
        has_half = (harmonic / 2) in harmonics

        if not (has_double or has_half):
            return False

    return True


def _layer_mask_invalid(layer: Image):
    """Return the boolean "outside the mask" array for *layer*, or ``None``.

    Honours the label selection (``mask_labels``) and ``mask_invert`` stored
    alongside the mask. ``None`` means the layer carries no mask.
    """
    if 'mask' not in layer.metadata:
        return None
    mask = layer.metadata['mask']
    mask_labels = layer.metadata.get('mask_labels')
    invert = layer.metadata.get('mask_invert', False)
    # Build mask_invalid respecting label-specific selection
    if mask_labels is not None:
        if len(mask_labels) > 0:
            # Only the selected labels are valid
            if invert:
                return np.isin(mask, mask_labels)
            return ~np.isin(mask, mask_labels)
        # No labels selected -> display data as if it was without a mask
        return np.zeros(mask.shape, dtype=bool)
    # No label selection: all non-zero pixels are valid
    return mask <= 0 if not invert else mask > 0


def _mask_phasor_arrays(layer: Image, mean, real, imag, harmonics):
    """Set the pixels outside *layer*'s mask to NaN in the given arrays."""
    mask_invalid = _layer_mask_invalid(layer)
    if mask_invalid is None:
        return mean, real, imag

    mean = np.where(mask_invalid, np.nan, mean)
    if real.ndim > mean.ndim:
        for h in range(len(harmonics)):
            real[h] = np.where(mask_invalid, np.nan, real[h])
            imag[h] = np.where(mask_invalid, np.nan, imag[h])
    else:
        real = np.where(mask_invalid, np.nan, real)
        imag = np.where(mask_invalid, np.nan, imag)
    return mean, real, imag


def _extract_phasor_arrays_from_layer(
    layer: Image, harmonics: np.ndarray = None, apply_mask: bool = True
):
    """Extract phasor arrays from layer metadata.

    Parameters
    ----------
    layer : napari.layers.Image
        Napari image layer with phasor features.
    harmonics : np.ndarray, optional
        Harmonic values. If None, will be extracted from layer.
    apply_mask : bool, optional
        Whether to NaN out the pixels outside the layer's mask. Pass ``False``
        to get the unmasked arrays and mask them yourself *after* filtering
        (see :func:`compute_filter_and_threshold`).

    Returns
    -------
    tuple
        (mean, real, imag, harmonics) arrays
    """
    mean = layer.metadata['original_mean'].copy()

    if harmonics is None:
        harmonics = layer.metadata.get('harmonics')

    harmonics = np.atleast_1d(harmonics)

    real = layer.metadata['G_original'].copy()
    imag = layer.metadata['S_original'].copy()

    if apply_mask:
        mean, real, imag = _mask_phasor_arrays(
            layer, mean, real, imag, harmonics
        )

    return mean, real, imag, harmonics


def _apply_filter_and_threshold_to_phasor_arrays(
    mean: np.ndarray,
    real: np.ndarray,
    imag: np.ndarray,
    harmonics: np.ndarray,
    *,
    threshold: float = None,
    threshold_upper: float = None,
    filter_method: str = None,
    size: int = None,
    repeat: int = None,
    sigma: float = None,
    levels: int = None,
):
    """Apply filter and threshold to phasor arrays.

    Parameters
    ----------
    mean : np.ndarray
        Mean intensity array.
    real : np.ndarray
        Real part of phasor (G).
    imag : np.ndarray
        Imaginary part of phasor (S).
    harmonics : np.ndarray
        Harmonic values.
    threshold : float, optional
        Lower threshold value for the mean value to be applied to G and S.
        If None, no lower threshold is applied.
    threshold_upper : float, optional
        Upper threshold value for the mean value to be applied to G and S.
        If None, no upper threshold is applied.
    filter_method : str, optional
        Filter method. Options are 'median' or 'wavelet'.
        If None, no filter is applied.
    size : int, optional
        Size of the median filter. Only used if filter_method is 'median'.
    repeat : int, optional
        Number of times to apply the median filter. Only used if filter_method is 'median'.
    sigma : float, optional
        Sigma parameter for wavelet filter. Only used if filter_method is 'wavelet'.
    levels : int, optional
        Number of levels for wavelet filter. Only used if filter_method is 'wavelet'.

    Returns
    -------
    tuple
        (mean, real, imag) filtered and thresholded arrays
    """
    if filter_method == "median" and repeat is not None and repeat > 0:
        # Filter each XY slice independently. For ndim>2, all leading axes are
        # treated as slice/index axes and therefore skipped by the median filter.
        skip_axis = tuple(range(mean.ndim - 2)) if mean.ndim > 2 else None
        # Median filtering is by far the most expensive thing the filter tab
        # does, and it re-runs on every slider move. ``parallel_filter_median``
        # splits large images into row bands with enough halo to stay
        # bit-identical to the unsplit call; small ones go straight through.
        mean, real, imag = parallel_filter_median(
            mean,
            real,
            imag,
            repeat=repeat,
            size=size if size is not None else 3,
            skip_axis=skip_axis,
        )
    elif filter_method == "wavelet" and validate_harmonics_for_wavelet(
        harmonics
    ):
        mean, real, imag = phasor_filter_pawflim(
            mean,
            real,
            imag,
            sigma=sigma if sigma is not None else 1.0,
            levels=levels if levels is not None else 3,
            harmonic=harmonics,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean, real, imag = phasor_threshold(
            mean, real, imag, mean_min=threshold, mean_max=threshold_upper
        )

    return mean, real, imag


def apply_filter_and_threshold(
    layer: Image,
    /,
    *,
    threshold: float = None,
    threshold_upper: float = None,
    threshold_method: str = None,
    filter_method: str = None,
    size: int = None,
    repeat: int = None,
    sigma: float = None,
    levels: int = None,
    harmonics: np.ndarray = None,
):
    """Apply filter to an image layer.

    Parameters
    ----------
    layer : napari.layers.Image
        Napari image layer with phasor features.
    threshold : float, optional
        Lower threshold value for the mean value to be applied to G and S.
        If None, no lower threshold is applied.
    threshold_upper : float, optional
        Upper threshold value for the mean value to be applied to G and S.
        If None, no upper threshold is applied.
    threshold_method : str, optional
        Threshold method used. If None, no threshold method is saved.
    filter_method : str, optional
        Filter method. Options are 'median' or 'wavelet'.
        If None, no filter is applied.
    size : int, optional
        Size of the median filter. Only used if filter_method is 'median'.
    repeat : int, optional
        Number of times to apply the median filter. Only used if filter_method is 'median'.
    sigma : float, optional
        Sigma parameter for wavelet filter. Only used if filter_method is 'wavelet'.
    levels : int, optional
        Number of levels for wavelet filter. Only used if filter_method is 'wavelet'.
    harmonics : np.ndarray, optional
        Harmonic values for wavelet filter. If None, will be extracted from layer.

    """
    arrays = compute_filter_and_threshold(
        layer,
        threshold=threshold,
        threshold_upper=threshold_upper,
        filter_method=filter_method,
        size=size,
        repeat=repeat,
        sigma=sigma,
        levels=levels,
        harmonics=harmonics,
    )
    assign_filter_and_threshold(
        layer,
        arrays,
        threshold=threshold,
        threshold_upper=threshold_upper,
        threshold_method=threshold_method,
        filter_method=filter_method,
        size=size,
        repeat=repeat,
        sigma=sigma,
        levels=levels,
    )
    return


def compute_filter_and_threshold(
    layer: Image,
    /,
    *,
    threshold: float = None,
    threshold_upper: float = None,
    filter_method: str = None,
    size: int = None,
    repeat: int = None,
    sigma: float = None,
    levels: int = None,
    harmonics: np.ndarray = None,
    apply_mapping_filters: bool = True,
):
    """Compute a layer's filtered and thresholded phasor arrays.

    The array half of :func:`apply_filter_and_threshold`. It only reads the
    layer's metadata dict and returns fresh arrays, touching no Qt or napari
    state, so it is safe to run in a worker thread. Pair it with
    :func:`assign_filter_and_threshold` on the main thread.

    Parameters
    ----------
    layer : napari.layers.Image
        Napari image layer with phasor features.
    threshold, threshold_upper, filter_method, size, repeat, sigma, levels : optional
        As in :func:`apply_filter_and_threshold`.
    harmonics : np.ndarray, optional
        Harmonic values. Read from the layer when None.
    apply_mapping_filters : bool, optional
        Also apply the layer's metric filter stack (see
        :mod:`napari_phasors._mapping_filters`). On by default so that every
        path which rebuilds the phasor arrays from the originals -- an
        intensity threshold, a mask edit, an imported analysis -- reproduces
        the metric filters instead of dropping them. Pass ``False`` to obtain
        the unfiltered baseline the metrics themselves are measured on.

    Returns
    -------
    tuple
        ``(mean, real, imag)`` arrays.
    """
    # The mask is applied *after* filtering: a mask restricts which pixels are
    # shown, it must not change the phasor coordinates of the pixels it keeps.
    # Masking first would filter every kept pixel against NaN neighbours, which
    # moves it away from the position it had when it was selected (a phasor
    # cursor selection is scattered, so nearly all of its pixels border NaN).
    mean, real, imag, harmonics = _extract_phasor_arrays_from_layer(
        layer, harmonics, apply_mask=False
    )

    mean, real, imag = _apply_filter_and_threshold_to_phasor_arrays(
        mean,
        real,
        imag,
        harmonics,
        threshold=threshold,
        threshold_upper=threshold_upper,
        filter_method=filter_method,
        size=size,
        repeat=repeat,
        sigma=sigma,
        levels=levels,
    )

    mean, real, imag = _mask_phasor_arrays(layer, mean, real, imag, harmonics)

    if apply_mapping_filters:
        mean, real, imag = apply_layer_filters(
            layer, (mean, real, imag), harmonics=harmonics
        )

    return mean, real, imag


def assign_filter_and_threshold(
    layer: Image,
    arrays,
    /,
    *,
    threshold: float = None,
    threshold_upper: float = None,
    threshold_method: str = None,
    filter_method: str = None,
    size: int = None,
    repeat: int = None,
    sigma: float = None,
    levels: int = None,
):
    """Write computed phasor arrays and their settings back into a layer.

    The napari half of :func:`apply_filter_and_threshold`: it mutates the
    layer and refreshes it, so it must run on the main thread.

    Parameters
    ----------
    layer : napari.layers.Image
        Layer to update.
    arrays : tuple
        ``(mean, real, imag)`` as returned by
        :func:`compute_filter_and_threshold`.
    threshold, threshold_upper, threshold_method, filter_method, size, repeat, sigma, levels : optional
        Settings to record in the layer metadata.
    """
    mean, real, imag = arrays

    layer.metadata['G'] = real
    layer.metadata['S'] = imag
    layer.data = mean

    if "settings" not in layer.metadata:
        layer.metadata["settings"] = {}

    # Only save filter settings if a filter was actually applied
    if filter_method is not None:
        layer.metadata["settings"]["filter"] = {}
        layer.metadata["settings"]["filter"]["method"] = filter_method

        if filter_method == "median":
            if size is not None:
                layer.metadata["settings"]["filter"]["size"] = size
            if repeat is not None:
                layer.metadata["settings"]["filter"]["repeat"] = repeat
        elif filter_method == "wavelet":
            if sigma is not None:
                layer.metadata["settings"]["filter"]["sigma"] = sigma
            if levels is not None:
                layer.metadata["settings"]["filter"]["levels"] = levels

    layer.metadata["settings"]["threshold"] = threshold
    layer.metadata["settings"]["threshold_upper"] = threshold_upper
    layer.metadata["settings"]["threshold_method"] = threshold_method
    layer.refresh()


def apply_filter_and_threshold_to_layers(
    layer_params, workers=None, progress=None
):
    """Filter and threshold several layers, computing them concurrently.

    Each layer's filtering is independent and spends its time inside
    phasorpy's Cython kernels, which release the GIL, so the computations run
    in a thread pool while the layer updates happen in order on the calling
    thread.

    Parameters
    ----------
    layer_params : sequence of tuple
        ``(layer, params)`` pairs, where *params* is the keyword dict for
        :func:`compute_filter_and_threshold`. Per-layer parameters are
        supported because settings such as the wavelet harmonics differ from
        one layer to the next.
    workers : int, optional
        Thread count. Defaults to one per core, capped.
    progress : callable, optional
        Called with each index as its computation finishes.

    Returns
    -------
    list
        One entry per layer: ``None`` on success, or the exception raised
        while computing that layer.
    """
    from ._parallel import parallel_compute_apply

    pairs = list(layer_params)
    if not pairs:
        return []

    def compute(pair):
        layer, params = pair
        return compute_filter_and_threshold(
            layer,
            threshold=params.get("threshold"),
            threshold_upper=params.get("threshold_upper"),
            filter_method=params.get("filter_method"),
            size=params.get("size"),
            repeat=params.get("repeat"),
            sigma=params.get("sigma"),
            levels=params.get("levels"),
            harmonics=params.get("harmonics"),
        )

    def apply(pair, arrays):
        layer, params = pair
        assign_filter_and_threshold(
            layer,
            arrays,
            threshold=params.get("threshold"),
            threshold_upper=params.get("threshold_upper"),
            threshold_method=params.get("threshold_method"),
            filter_method=params.get("filter_method"),
            size=params.get("size"),
            repeat=params.get("repeat"),
            sigma=params.get("sigma"),
            levels=params.get("levels"),
        )
        return None

    return parallel_compute_apply(
        pairs,
        compute,
        apply,
        workers=workers,
        progress=progress,
        on_error="collect",
    )


def colormap_to_dict(colormap, num_colors=10, exclude_first=True):
    """
    Converts a matplotlib colormap into a dictionary of RGBA colors.

    Parameters
    ----------
    colormap : matplotlib.colors.Colormap
        The colormap to convert.
    num_colors : int, optional
        The number of colors in the colormap, by default 10.
    exclude_first : bool, optional
        Whether to exclude the first color in the colormap, by default True.

    Returns
    -------
    color_dict: dict
        A dictionary with keys as positive integers and values as RGBA colors.
    """
    color_dict = {}
    start = 0
    if exclude_first:
        start = 1
    for i in range(start, num_colors + start):
        pos = i / (num_colors - 1)
        color = colormap(pos)
        color_dict[i + 1 - start] = color
    color_dict[None] = (0, 0, 0, 0)
    return color_dict


def update_frequency_in_metadata(
    image_layer: "napari.layers.Image",
    frequency: float,
):
    """Update the frequency in the layer metadata."""
    if "settings" not in image_layer.metadata:
        image_layer.metadata["settings"] = {}
    image_layer.metadata["settings"]["frequency"] = frequency


def _get_layer_group_entry(layer):
    """Return the ``group`` dict for *layer*, or ``None`` if absent.

    Reads from ``layer.metadata['settings']['group']`` (the location that
    survives OME-TIFF round-trips) and falls back to the top-level
    ``layer.metadata['group']`` key for backward compatibility with layers
    that were tagged before this convention was established.
    """
    g = layer.metadata.get('settings', {}).get('group')
    if g:
        return g
    return layer.metadata.get('group')


def format_phasor_layer_name(
    stem: str,
    channel_label: Any = None,
    *,
    is_stack: bool = False,
    is_mosaic: bool = False,
) -> str:
    """Format a consistent napari layer name for phasor intensity images.

    Follows the convention:
    - Single channel: ``'<stem> Intensity [Phasor]'``
    - Multi-channel: ``'<stem> Intensity: Channel <channel_label> [Phasor]'``
    - Stack: ``'<stem> Stack Intensity [Phasor]'``
    - Mosaic: ``'<stem> Mosaic Intensity [Phasor]'``

    Parameters
    ----------
    stem : str
        Base filename or directory stem without extension.
    channel_label : Any, optional
        Channel index or label. If provided and non-empty, appends
        ``': Channel <channel_label>'``.
    is_stack : bool, optional
        Whether the layer is a z/t-stack.
    is_mosaic : bool, optional
        Whether the layer is a stitched mosaic.

    Returns
    -------
    str
        Formatted layer name.
    """
    qualifiers = []
    if is_mosaic:
        qualifiers.append("Mosaic")
    if is_stack:
        qualifiers.append("Stack")
    qualifier_str = f"{' '.join(qualifiers)} " if qualifiers else ""
    name = f"{stem} {qualifier_str}Intensity"
    if channel_label is not None and str(channel_label).strip() != "":
        name = f"{name}: Channel {channel_label}"
    return f"{name} [Phasor]"


def set_layer_visible(layer, visible) -> bool:
    """Set ``layer.visible``, skipping the write when it would not change it.

    napari's ``visible`` setter has no equality check: every write refreshes
    the layer (when showing it) and rebuilds the canvas scene graph. In grid
    mode one rebuild walks every grid cell, so with many layers a redundant
    write costs a significant fraction of a second. Inside
    :func:`batched_layer_updates` a real change joins the block's single
    rebuild.

    Parameters
    ----------
    layer : napari.layers.Layer
        Layer to show or hide.
    visible : bool
        The visibility wanted.

    Returns
    -------
    bool
        True if the visibility changed.
    """
    visible = bool(visible)
    if layer.visible == visible:
        return False
    for batch in _LAYER_BATCHES.values():
        if layer in batch.layers:
            batch.start()
    layer.visible = visible
    return True


def set_grid_enabled(viewer, enabled) -> bool:
    """Switch napari's grid mode, skipping the write when already set.

    Like a layer change, switching the grid rebuilds the scene graph, so
    inside :func:`batched_layer_updates` it joins the block's single rebuild.

    Returns
    -------
    bool
        True if the grid mode changed.
    """
    enabled = bool(enabled)
    grid = viewer.grid
    if grid.enabled == enabled:
        return False
    batch = _LAYER_BATCHES.get(id(getattr(viewer, "layers", None)))
    if batch is not None:
        batch.start()
    grid.enabled = enabled
    return True


# Layer-list events emitted right before a layer is added, removed or moved.
_LAYER_LIST_PRE_EVENTS = ("inserting", "removing", "moving")


class _LayerBatch:
    """The outermost :func:`batched_layer_updates` block of a layer list."""

    def __init__(self, layers):
        self.layers = layers
        self.started = False

    def start(self, event=None):
        """Pause napari's scene-graph rebuilds until the block ends."""
        if not self.started:
            self.started = True
            self.layers.events.begin_batch()


# Open blocks, keyed by ``id`` of their layer list.
_LAYER_BATCHES: dict[int, _LayerBatch] = {}


@contextlib.contextmanager
def batched_layer_updates(viewer):
    """Rebuild the canvas scene graph at most once for a block of changes.

    Adding, removing or showing/hiding a layer, or switching grid mode, makes
    napari rebuild the scene graph. In grid mode a rebuild walks every grid
    cell for every layer, so its cost grows steeply with the number of
    visible layers, and doing one per layer makes bulk changes very slow.

    napari pauses the rebuilds between the layer list's ``begin_batch`` and
    ``end_batch`` events and does a single one at the end. The pause starts
    right before the block's first change (a layer added, removed or moved,
    or a change through :func:`set_layer_visible` or
    :func:`set_grid_enabled`), so a block that changes nothing structural,
    such as one only replacing layer data, costs no rebuild at all. Nested
    blocks join the outermost one.

    Parameters
    ----------
    viewer : napari.Viewer or napari.components.ViewerModel or None
        Viewer whose layers change. Without a layer list emitting the batch
        events, the block runs unbatched.
    """
    layers = getattr(viewer, "layers", None)
    events = getattr(layers, "events", None)
    names = ("begin_batch", "end_batch", *_LAYER_LIST_PRE_EVENTS)
    key = id(layers)
    if (
        events is None
        or not all(hasattr(events, name) for name in names)
        or key in _LAYER_BATCHES
    ):
        yield
        return
    batch = _LayerBatch(layers)
    _LAYER_BATCHES[key] = batch
    for name in _LAYER_LIST_PRE_EVENTS:
        getattr(events, name).connect(batch.start)
    try:
        yield
    finally:
        for name in _LAYER_LIST_PRE_EVENTS:
            with contextlib.suppress(TypeError, ValueError, RuntimeError):
                getattr(events, name).disconnect(batch.start)
        del _LAYER_BATCHES[key]
        if batch.started:
            events.end_batch()


_PHASOR_TAG_RE = re.compile(r"\s*\[Phasor\](?P<dup>\s*\[\d+\])?$")
_ANALYSIS_TAG_RE = re.compile(
    r"^(?P<base>.*?)\s*\[(?P<label>[^\[\]]+)\](?P<dup>\s*\[\d+\])?$"
)


def _source_base_name(source_name: str) -> tuple[str, str]:
    """Return ``(base, duplicate_suffix)`` of a phasor layer name.

    The ``[Phasor]`` tag goes, and so do the word ``Intensity`` and the
    ``:`` before a channel that :func:`format_phasor_layer_name` adds, so
    ``"s Intensity: Channel 0 [Phasor]"`` has base ``"s Channel 0"``. A
    name without the tag (a renamed layer) is kept as it is.
    """
    match = _PHASOR_TAG_RE.search(source_name)
    if match is None:
        return source_name, ""
    base = re.sub(r" Intensity(?=:|$)", "", source_name[: match.start()])
    return base.replace(":", ""), match.group("dup") or ""


def analysis_layer_name(analysis: str, source_name: str) -> str:
    """Return the name of a layer derived from a phasor layer by an analysis.

    The analysis goes in the trailing square brackets, in place of the
    ``[Phasor]`` tag of the source layer, so
    ``analysis_layer_name("FRET efficiency", "s Intensity [Phasor]")`` is
    ``"s [FRET efficiency]"`` (see :func:`phasor_layer_base_name`). A source
    that carries no ``[Phasor]`` tag (a renamed layer) simply gets the tag
    appended.

    Parameters
    ----------
    analysis : str
        Analysis label, e.g. ``"FRET efficiency"`` or
        ``"(Linear Projection) Donor"``.
    source_name : str
        Name of the phasor layer the result was computed from.

    Returns
    -------
    str
        Name of the derived layer.
    """
    base, dup = _source_base_name(source_name)
    return f"{base} [{analysis}]{dup}"


def split_analysis_layer_name(name: str) -> tuple[str, str | None]:
    """Split a derived layer name into its source base name and analysis.

    Inverse of :func:`analysis_layer_name`: the base is the source layer's
    name without its trailing ``[Phasor]``, so it can be compared with
    :func:`phasor_layer_base_name` of a candidate source layer.

    Returns
    -------
    tuple of (str, str or None)
        ``(base, analysis)``, or ``(name, None)`` when *name* has no
        trailing bracketed label.
    """
    match = _ANALYSIS_TAG_RE.match(name)
    if match is None:
        return name, None
    return match.group("base") + (match.group("dup") or ""), match.group(
        "label"
    )


_COMPONENT_LABEL_RE = re.compile(
    r"^\((?P<method>Linear Projection|Component Fit)\) (?P<name>.+)$"
)


def component_analysis_label(component_name: str, fit: bool = False) -> str:
    """Return the bracket label of a component-analysis fraction layer.

    ``component_analysis_label("Donor")`` is
    ``"(Linear Projection) Donor"`` and, with ``fit=True``,
    ``"(Component Fit) Donor"``. The component name is kept because a fit
    yields one layer per component, and the method keeps the two methods'
    layers apart.
    """
    method = "Component Fit" if fit else "Linear Projection"
    return f"({method}) {component_name}"


def parse_component_analysis_label(label: str | None):
    """Return ``(method, component_name)`` or None if not a match."""
    match = _COMPONENT_LABEL_RE.match(label or "")
    if match is None:
        return None
    return match.group("method"), match.group("name")


_CONCENTRATION_LABEL_RE = re.compile(
    r"^\(Absolute Concentration\) (?P<name>.+)$"
)


def concentration_analysis_label(component_name: str) -> str:
    """Return the bracket label of an absolute-concentration layer.

    ``concentration_analysis_label("Free")`` is
    ``"(Absolute Concentration) Free"``; the summed map uses ``"Total"``.
    """
    return f"(Absolute Concentration) {component_name}"


def parse_concentration_analysis_label(label: str | None) -> str | None:
    """Return the component name of a concentration label, else None."""
    match = _CONCENTRATION_LABEL_RE.match(label or "")
    return None if match is None else match.group("name")


def is_component_fit_label(label: str | None) -> bool:
    """Whether *label* is a component *fit* label (vs linear projection)."""
    match = _COMPONENT_LABEL_RE.match(label or "")
    return match is not None and match.group("method") == "Component Fit"


def phasor_layer_base_name(name: str) -> str:
    """Return the base that :func:`analysis_layer_name` gives *name*.

    That is *name* without its trailing ``[Phasor]`` tag and the
    ``Intensity`` word and ``:`` that come with it, if it has the tag.
    """
    base, dup = _source_base_name(name)
    return base + dup


_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\[\]\x00-\x1f]')


def layer_file_stem(layer_name: str) -> str:
    """Return a file name stem for a layer, safe on every platform.

    A trailing ``[<analysis>]`` tag becomes ``" - <analysis>"``, then the
    characters Windows does not allow in file names (where ``:`` silently
    writes to a hidden stream and leaves an empty file) and any other square
    brackets are dropped, so ``"s Channel 0 [FRET efficiency]"`` gives
    ``"s Channel 0 - FRET efficiency"``.
    """
    base, label = split_analysis_layer_name(layer_name)
    stem = layer_name if label is None else f"{base} - {label}"
    stem = _INVALID_FILENAME_CHARS_RE.sub("", stem)
    return " ".join(stem.split()).rstrip(". ") or "layer"


def extract_channel_label(
    layer_name: str | None = None,
    metadata: dict | None = None,
) -> str | None:
    """Extract channel label from metadata settings or a layer name.

    Parameters
    ----------
    layer_name : str, optional
        Layer name, potentially ending with ``': Channel <label> [Phasor]'``.
    metadata : dict, optional
        Layer metadata dict, potentially containing ``settings['channel']``.

    Returns
    -------
    str or None
        The extracted channel label as a string, or None if not found.
    """
    if metadata and isinstance(metadata, dict):
        settings = metadata.get("settings")
        if isinstance(settings, dict) and "channel" in settings:
            ch = settings["channel"]
            if ch is not None:
                return str(ch)
    if layer_name:
        match = re.search(
            r":\s*Channel\s+([^:\[]+?)(?:\s*\[Phasor\])?(?:\s*\[\d+\])?$",
            layer_name,
        )
        if match:
            return match.group(1).strip()
    return None


def extract_channel_suffix(layer_name: str | None) -> str:
    """Extract channel suffix (e.g. ``': Channel 0'``) from a layer name.

    Returns an empty string if no channel suffix is present.
    """
    if not layer_name:
        return ""
    match = re.search(
        r"(:\s*Channel\s+[^:\[]+?)(?:\s*\[Phasor\])?(?:\s*\[\d+\])?$",
        layer_name,
    )
    return match.group(1) if match else ""


def name_match_stem(value, strip_directory=True):
    """Return the comparable stem of a file path or layer name.

    Drops any directory part, the extension, and any further compound
    suffix, so ``"sample.ome.tif"``, ``"sample.tif Intensity [Phasor]"`` and
    ``"sample"`` all compare as ``"sample"``.

    Parameters
    ----------
    value : str
        File path or layer name.
    strip_directory : bool, optional
        Take the basename first. True for file paths; False for napari
        layer names, which may legitimately contain a ``/``.

    Returns
    -------
    str
        Lower-cased stem, possibly empty.
    """
    if strip_directory:
        value = os.path.basename(value)
    stem = os.path.splitext(value)[0].split(".")[0]
    stem = re.sub(
        r"\s*(?:Intensity.*?\[Phasor\]|\[Phasor\]\s*Intensity|Intensity\s*Image).*$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return stem.lower()


def rank_mask_candidates(target, candidates, strip_directory=True):
    """Return the *candidates* whose name pairs with *target*, best first.

    Only exact and substring stem matches are returned: pairing masks by
    name is only useful when it is right, and a looser (fuzzy) rule
    silently pairs sibling names such as ``sample_control`` with
    ``sample_treated_mask``. Anything that does not match is left out
    entirely, so callers can tell "no candidate" from "a weak candidate"
    and leave the choice to the user.

    Parameters
    ----------
    target : str
        File path or layer name to find masks for.
    candidates : iterable of str
        Mask file paths or mask layer names.
    strip_directory : bool, optional
        Passed to :func:`name_match_stem` for both sides.

    Returns
    -------
    list of str
        Matching candidates, best match first; empty when none match.
    """
    target_stem = name_match_stem(target, strip_directory)
    if not target_stem:
        return []
    scored = []
    for candidate in candidates:
        stem = name_match_stem(candidate, strip_directory)
        if not stem:
            continue
        if stem == target_stem:
            score = 0
        elif target_stem in stem or stem in target_stem:
            # Closest in length wins: "s1_mask" beats "s1_mask_edited".
            score = 1 + abs(len(stem) - len(target_stem))
        else:
            continue
        scored.append((score, candidate))
    # Name is the tie-breaker, so the ranking is stable and predictable.
    scored.sort(key=lambda item: (item[0], item[1]))
    return [candidate for _score, candidate in scored]


def build_groups_from_layer_metadata(viewer, layer_names):
    """Build group assignment dicts from per-layer ``settings['group']`` metadata.

    Each layer carries ``layer.metadata['settings']['group']`` with keys
    ``name`` (str), ``color`` (RGB 3-tuple of 0–1 floats), and optionally
    ``colormap``/``style`` (written by the contour dialog).  Because group
    data lives inside the ``settings`` dict it is automatically included when
    the layer is saved as OME-TIFF and restored when the file is re-opened.

    This function reconstructs the ``(assignments, names, colors)`` triple
    expected by ``HistogramSettingsDialog`` and
    ``PhasorCenterLayerSettingsDialog`` from those individual entries.

    Parameters
    ----------
    viewer : napari.Viewer
    layer_names : list of str

    Returns
    -------
    assignments : dict {layer_name: gid}
    names : dict {gid: str}
    colors : dict {gid: tuple}
    """
    name_to_gid = {}
    assignments = {}
    names = {}
    colors = {}
    next_gid = 1

    for layer_name in layer_names:
        try:
            layer = viewer.layers[layer_name]
        except KeyError:
            continue
        g = _get_layer_group_entry(layer)
        if not g or not g.get('name'):
            continue
        gname = g['name']
        gcolor = g.get('color')
        if gname not in name_to_gid:
            name_to_gid[gname] = next_gid
            names[next_gid] = gname
            if gcolor is not None:
                colors[next_gid] = tuple(gcolor)
            next_gid += 1
        assignments[layer_name] = name_to_gid[gname]

    return assignments, names, colors


def build_group_styles_from_layer_metadata(viewer, layer_names):
    """Like :func:`build_groups_from_layer_metadata` but also returns
    ``group_styles`` for ``ContourLayerSettingsDialog``.

    Returns
    -------
    assignments, names, colors, styles : dicts
        ``styles`` maps ``{gid: {'style': str, 'colormap': str, 'color': tuple}}``.
    """
    name_to_gid = {}
    assignments = {}
    names = {}
    colors = {}
    styles = {}
    next_gid = 1

    for layer_name in layer_names:
        try:
            layer = viewer.layers[layer_name]
        except KeyError:
            continue
        g = _get_layer_group_entry(layer)
        if not g or not g.get('name'):
            continue
        gname = g['name']
        gcolor = g.get('color')
        gcmap = g.get('colormap')
        gstyle = g.get('style', 'colormap' if gcmap else 'solid')
        if gname not in name_to_gid:
            name_to_gid[gname] = next_gid
            names[next_gid] = gname
            c = tuple(gcolor) if gcolor is not None else (1.0, 0.0, 0.0)
            colors[next_gid] = c
            styles[next_gid] = {
                # Both spellings: the contour dialog and its renderer read
                # ``mode``, older persisted styles say ``style``.
                'style': gstyle,
                'mode': gstyle,
                'colormap': gcmap or 'jet',
                'color': c,
            }
            next_gid += 1
        assignments[layer_name] = name_to_gid[gname]

    return assignments, names, colors, styles


def _colors_match(first, second, tolerance=1e-3):
    """Return True when two RGB colours are the same within *tolerance*."""
    if first is None or second is None:
        return False
    first = np.asarray(normalize_rgb(first), dtype=float)[:3]
    second = np.asarray(normalize_rgb(second), dtype=float)[:3]
    return bool(np.allclose(first, second, atol=tolerance))


def save_groups_to_layer_metadata(
    viewer,
    layer_names,
    group_assignments,
    group_names,
    group_colors,
    group_styles=None,
):
    """Write group assignments back to each layer's ``settings['group']`` entry.

    Storing the group inside the ``settings`` dict (rather than at the
    top level of ``metadata``) means the information is automatically
    serialised into the ``napari_phasors_settings`` JSON block when the layer
    is exported as OME-TIFF and restored when the file is re-opened.

    Any grouped-mode dialog (histogram, phasor center, contour) that calls
    :func:`build_groups_from_layer_metadata` will therefore find the previous
    grouping pre-populated without the user having to re-enter it.

    Parameters
    ----------
    viewer : napari.Viewer
    layer_names : list of str
    group_assignments : dict {layer_name: gid}
    group_names : dict {gid: str}
    group_colors : dict {gid: tuple}
    group_styles : dict {gid: dict}, optional
        Contour-specific style data with keys ``style``, ``colormap``,
        ``color``.  When provided the ``colormap`` and ``style`` keys are
        also persisted so the contour dialog can restore them.  When it is
        omitted — as it is for every caller that does not draw contours —
        any style already stored for a group of the same name is carried
        over, so grouping edited from the histogram does not silently reset
        the contour styling.
    """
    for layer_name in layer_names:
        try:
            layer = viewer.layers[layer_name]
        except KeyError:
            continue
        if 'settings' not in layer.metadata:
            layer.metadata['settings'] = {}
        gid = group_assignments.get(layer_name)
        if gid is None:
            layer.metadata['settings'].pop('group', None)
            continue
        gname = group_names.get(gid, f'Group {gid}')
        gcolor = group_colors.get(gid)
        group_data = {
            'name': gname,
            'color': list(gcolor) if gcolor is not None else None,
        }
        if group_styles:
            style_data = group_styles.get(gid, {})
            gstyle = group_style_mode(style_data)
            group_data['style'] = gstyle
            if gstyle == 'colormap':
                colormap_name = style_data.get('colormap', 'jet')
                group_data['colormap'] = colormap_name
                # Dialogs that only offer solid colours read ``color``, so
                # store the top of the colormap: the group then shows up
                # there in the colour it is actually drawn with.
                max_color = colormap_max_color(colormap_name)
                if max_color is not None:
                    group_data['color'] = list(max_color)
        else:
            # A caller that does not draw contours keeps whatever contour
            # styling the group already had — unless the colour it is saving
            # is no longer the colormap's, which means the user picked a new
            # one and the contour should be regenerated from it.
            existing = _get_layer_group_entry(layer) or {}
            existing_cmap = existing.get('colormap')
            if existing.get('name') == gname and (
                group_style_mode(existing) == 'solid'
                or gcolor is None
                or _colors_match(gcolor, colormap_max_color(existing_cmap))
            ):
                for key in ('style', 'colormap'):
                    if key in existing:
                        group_data[key] = existing[key]
        layer.metadata['settings']['group'] = group_data


def split_items_by_group(items, group_assignments):
    """Split ``{label: value}`` into per-group members and unassigned labels.

    Layers with no entry in *group_assignments* are returned separately
    rather than being folded into the first group: an unassigned layer must
    never contribute silently to another group's mean, SD or statistics.

    Parameters
    ----------
    items : dict
        ``{label: value}`` where *value* is any per-layer payload.
    group_assignments : dict
        ``{label: gid}``; labels missing from it are treated as unassigned.

    Returns
    -------
    groups : dict {gid: list of (label, value)}
    unassigned : list of str
        Labels with no group, in the order they appear in *items*.
    """
    groups = {}
    unassigned = []
    for label, value in items.items():
        gid = group_assignments.get(label)
        if gid is None:
            unassigned.append(label)
            continue
        groups.setdefault(gid, []).append((label, value))
    return groups, unassigned


def confirm_unassigned_layers(parent, unassigned, what="plot and statistics"):
    """Ask the user what to do with layers that belong to no group.

    Grouped-mode dialogs only assign the layers the user actually ticked.
    A layer left out takes part in no group and is dropped from the output,
    so it must never disappear without the user being told.

    Parameters
    ----------
    parent : QWidget
        Dialog the message box belongs to.
    unassigned : list of str
        Layer names with no group. An empty list confirms immediately.
    what : str, optional
        Name of the output the layers are excluded from, used in the message.

    Returns
    -------
    bool
        ``True`` to go ahead and exclude them, ``False`` to keep the
        settings dialog open so the user can fix the assignment.
    """
    if not unassigned:
        return True
    listed = "\n".join(f"  \u2022 {name}" for name in unassigned)
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle("Layers without a group")
    box.setText(
        f"{len(unassigned)} layer(s) are not assigned to any group and "
        f"will be excluded from the grouped {what}:"
    )
    box.setInformativeText(listed)
    back_btn = box.addButton("Go back", QMessageBox.RejectRole)
    box.addButton("Exclude them", QMessageBox.AcceptRole)
    box.setDefaultButton(back_btn)
    box.exec()
    return box.clickedButton() is not back_btn


def unassigned_layer_labels(layer_labels, group_assignments):
    """Return the *layer_labels* missing from *group_assignments*, in order."""
    return [label for label in layer_labels if label not in group_assignments]


#: Joins a dataset name and the mask label it was split into, giving names
#: like ``"Lifetime: cells.tif - label 3"``.
MASK_LABEL_SEPARATOR = " \u2013 "


def mask_label_split_name(label, value):
    """Return the dataset name for mask label *value* of *label*."""
    return f"{label}{MASK_LABEL_SEPARATOR}label {value}"


def mask_label_values(metadata):
    """Return the mask label values a masked layer is analysed with.

    Parameters
    ----------
    metadata : dict
        ``metadata`` of an analysed image layer, as written by the mask
        controls of the Phasor Plot widget.

    Returns
    -------
    list of int
        The positive label values the mask restricts the analysis to, in
        ascending order. Empty when the layer carries no mask that describes
        one region per label: no mask at all, an inverted one (whose analysed
        pixels are the complement of the labels, not one region each), or one
        with no label selected, which the plugin treats as no masking.
    """
    mask = metadata.get('mask') if metadata else None
    if mask is None or metadata.get('mask_invert', False):
        return []
    selected = metadata.get('mask_labels')
    # ``None`` means every label of the mask is analysed; the plugin
    # normalises "all ticked" to it (see PlotterWidget._on_mask_layer_changed).
    values = (
        np.unique(np.asarray(mask))
        if selected is None
        else np.atleast_1d(np.asarray(list(selected)))
    )
    return sorted({int(value) for value in values.ravel() if value > 0})


def find_labels_layer_for_mask(viewer, mask):
    """Return the Labels layer whose data is *mask*, or None.

    A layer stores the mask it was analysed with as a plain array; matching
    it back to a layer is what lets the per-label curves be drawn in the
    colours napari paints those labels with.
    """
    mask = np.asarray(mask)
    for layer in getattr(viewer, "layers", []):
        if not isinstance(layer, Labels):
            continue
        data = np.asarray(layer.data)
        if data.shape == mask.shape and np.array_equal(data, mask):
            return layer
    return None


def split_data_by_mask_labels(data, mask, values, keep_shape=False):
    """Split *data* into the pixels of each mask label.

    Parameters
    ----------
    data : np.ndarray
        Array shaped like the analysed layer.
    mask : np.ndarray
        Label array of the same shape, as stored in the layer metadata.
    values : iterable of int
        Label values to extract; empty ones are skipped.
    keep_shape : bool, optional
        Return arrays shaped like *data* with every other label set to NaN,
        instead of a flat array of the label's pixels. Needed by callers
        that go on to slice the result along a frame axis.

    Returns
    -------
    dict
        ``{label_value: np.ndarray}``, empty when *mask* does not line up
        with *data*.
    """
    data = np.asarray(data)
    mask = np.asarray(mask)
    if mask.shape != data.shape:
        return {}
    parts = {}
    for value in values:
        selected = mask == value
        if not selected.any():
            continue
        parts[value] = (
            np.where(selected, data, np.nan) if keep_shape else data[selected]
        )
    return parts


class _ColormapDelegate(QStyledItemDelegate):
    """Custom delegate to ensure colormap icons have vertical spacing in dropdowns."""

    def sizeHint(self, option, index):
        """Return the item size, heightened to fit the colormap icon."""
        size = super().sizeHint(option, index)
        # Ensure a minimum height of 18 to comfortably fit the icon
        return QSize(size.width(), 18)


class _PrimaryLayerDelegate(QStyledItemDelegate):
    """Custom delegate that renders items with a "Set as primary" action or
    a "Primary layer" indicator on the right side of each row."""

    # Use a plain int rather than Qt.UserRole + 100 to avoid psygnal
    # inspecting Qt enum values as type hints.
    PRIMARY_ROLE = int(Qt.UserRole) + 100

    def __init__(self, parent=None, enable_primary_layer=True):
        """Build the delegate and its underlined/italic action fonts.

        Set ``enable_primary_layer`` to False to render plain rows without
        the primary-layer action or indicator.
        """
        super().__init__(parent)
        self._action_font = QFont()
        self._action_font.setUnderline(True)
        self._label_font = QFont()
        self._label_font.setItalic(True)
        self._hovered_index = None
        self._enable_primary_layer = enable_primary_layer

    def sizeHint(self, option, index):
        """Return the item size, heightened to fit the primary-layer action."""
        base = super().sizeHint(option, index)
        width = base.width()
        is_header = index.data(self.PRIMARY_ROLE + 1) is not None
        if self._enable_primary_layer and not is_header:
            fm_primary = QFontMetrics(self._label_font)
            fm_action = QFontMetrics(self._action_font)
            extra_label_width = (
                max(
                    fm_primary.horizontalAdvance("Primary layer"),
                    fm_action.horizontalAdvance("Set as primary"),
                )
                + 18
            )
            width += extra_label_width
        return QSize(width, max(base.height(), 24))

    def paint(self, painter, option, index):
        """Draw the item plus its primary-layer action or indicator."""
        painter.save()

        self.initStyleOption(option, index)
        style = option.widget.style() if option.widget else QComboBox().style()
        style.drawPrimitive(
            QStyle.PE_PanelItemViewItem, option, painter, option.widget
        )

        rect = option.rect
        is_primary = index.data(self.PRIMARY_ROLE)

        check_state = index.data(Qt.CheckStateRole)
        cb_option = QStyleOptionButton()
        cb_size = 16
        cb_margin = 4
        cb_option.rect = QRect(
            rect.left() + cb_margin,
            rect.top() + (rect.height() - cb_size) // 2,
            cb_size,
            cb_size,
        )
        is_checked = _check_state_value(check_state) == _check_state_value(
            Qt.Checked
        )
        item_color = index.data(Qt.ForegroundRole)
        if hasattr(item_color, "color"):
            item_color = item_color.color()

        if isinstance(item_color, QColor) and item_color.isValid():
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing, True)
            if is_checked:
                painter.setBrush(item_color)
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(cb_option.rect, 3, 3)

                painter.setPen(
                    QPen(Qt.white, 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                )
                painter.drawLine(
                    cb_option.rect.left() + 4,
                    cb_option.rect.top() + 8,
                    cb_option.rect.left() + 7,
                    cb_option.rect.top() + 11,
                )
                painter.drawLine(
                    cb_option.rect.left() + 7,
                    cb_option.rect.top() + 11,
                    cb_option.rect.left() + 12,
                    cb_option.rect.top() + 4,
                )
            else:
                light_color = QColor(item_color)
                light_color.setAlpha(100)
                painter.setBrush(light_color)
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(cb_option.rect, 3, 3)
            painter.restore()
        else:
            if is_checked:
                cb_option.state = QStyle.State_On | QStyle.State_Enabled
            else:
                cb_option.state = QStyle.State_Off | QStyle.State_Enabled
            style.drawControl(QStyle.CE_CheckBox, cb_option, painter)

        text_left = rect.left() + cb_margin + cb_size + cb_margin

        right_margin = 8
        label_text = None
        label_color = None

        is_hovered = (
            index.row() == getattr(self._hovered_index, 'row', lambda: -1)()
            if self._hovered_index
            else False
        )

        if self._enable_primary_layer:
            if is_primary:
                label_text = "Primary layer"
                painter.setFont(self._label_font)
                label_color = QColor(255, 100, 100)
            elif is_hovered:
                if _check_state_value(check_state) == _check_state_value(
                    Qt.Checked
                ):
                    label_text = "Set as primary"
                    painter.setFont(self._action_font)
                    label_color = QColor(180, 180, 220)

        label_rect = QRect()
        if label_text:
            fm_label = QFontMetrics(painter.font())
            label_width = fm_label.horizontalAdvance(label_text) + 4
            label_rect = QRect(
                rect.right() - label_width - right_margin,
                rect.top(),
                label_width,
                rect.height(),
            )
            painter.setPen(QPen(label_color))
            painter.drawText(
                label_rect, Qt.AlignVCenter | Qt.AlignRight, label_text
            )
        else:
            label_rect = QRect(rect.right(), rect.top(), 0, rect.height())

        name = index.data(Qt.DisplayRole) or ""
        text_right = label_rect.left() - 6
        available = text_right - text_left
        painter.setFont(option.font)
        fm_name = QFontMetrics(option.font)
        elided = fm_name.elidedText(name, Qt.ElideRight, max(available, 30))

        if option.state & QStyle.State_Selected:
            painter.setPen(QPen(option.palette.highlightedText().color()))
        else:
            painter.setPen(QPen(option.palette.text().color()))

        name_rect = QRect(text_left, rect.top(), available, rect.height())
        painter.drawText(name_rect, Qt.AlignVCenter | Qt.AlignLeft, elided)

        painter.restore()

    def labelRect(self, option, index):
        """Return the QRect of the right-side label for hit testing."""
        if not self._enable_primary_layer:
            return QRect()

        rect = option.rect
        is_primary = index.data(self.PRIMARY_ROLE)

        label_text = None
        font = None

        if is_primary:
            label_text = "Primary layer"
            font = self._label_font
        else:
            check_state = index.data(Qt.CheckStateRole)
            is_hovered = (
                index.row()
                == getattr(self._hovered_index, 'row', lambda: -1)()
                if self._hovered_index
                else False
            )
            if is_hovered and _check_state_value(
                check_state
            ) == _check_state_value(Qt.Checked):
                label_text = "Set as primary"
                font = self._action_font

        if not label_text:
            return QRect()

        fm = QFontMetrics(font)
        label_width = fm.horizontalAdvance(label_text) + 4
        right_margin = 8
        return QRect(
            rect.right() - label_width - right_margin,
            rect.top(),
            label_width,
            rect.height(),
        )


class CheckableComboBox(QComboBox):
    """A ComboBox with checkable items for multi-selection.

    Displays selected items and emits selectionChanged signal when items
    are checked/unchecked.  The *primary* layer (used for metadata and
    settings) can be set by clicking "Set as primary" next to any
    checked item in the dropdown.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget.
    enable_primary_layer : bool, optional
        Whether to enable primary layer functionality (default: True).
    show_select_all_buttons : bool, optional
        When True, build :attr:`select_all_buttons`, a compact segmented
        pair of buttons that check or uncheck every item. The widget is
        not placed for you: add it to the layout next to the combobox
        (default: False).
    """

    selectionChanged = Signal()
    """Signal emitted when the selection of layers changes."""

    primaryLayerChanged = Signal(str)
    """Signal emitted with the name of the new primary (main) layer."""

    def __init__(
        self,
        parent=None,
        enable_primary_layer=True,
        placeholder="Select Layers...",
        unit="layers",
        no_selection_text=None,
        show_checked_list=False,
        show_select_all_buttons=False,
    ):
        """Build the combobox and its checkable item model.

        ``placeholder`` is shown while nothing is checked, ``unit`` names the
        items in the summary text (e.g. "3 layers"), and ``no_selection_text``
        overrides the empty-selection label.
        """
        super().__init__(parent)
        self.setModel(QStandardItemModel(self))
        self.setEditable(True)
        self.lineEdit().setReadOnly(True)
        self._placeholder_text = placeholder
        self._unit = unit
        self._no_selection_text = no_selection_text
        # When True the line edit lists the checked items verbatim (e.g.
        # "PNG, CSV") instead of the primary/count/"all" summary. Suited to
        # small fixed option sets where every state should read literally.
        self._show_checked_list = show_checked_list
        # Items kept in the model but not offered in the dropdown.
        self._hidden_items = set()
        self.lineEdit().setPlaceholderText(self._placeholder_text)

        self._enable_primary_layer = enable_primary_layer

        # Custom delegate with "Set as primary" support
        self._delegate = _PrimaryLayerDelegate(self, enable_primary_layer)
        self.setItemDelegate(self._delegate)

        # Track primary layer name
        self._primary_layer_name = ""

        # Connect model signals
        self.model().dataChanged.connect(self._on_data_changed)

        # Track if we're inside the popup
        self._popup_visible = False

        # Track the last known primary for change detection
        self._last_emitted_primary = ""

        # Track star icon action for multi-selection display
        self._star_action = None

        # Make the line edit clickable to open popup
        self.lineEdit().installEventFilter(self)
        # Prevent cursor positioning in line edit
        self.lineEdit().setFocusPolicy(Qt.NoFocus)

        # Install event filter on view to handle item clicks and hover
        self.view().viewport().installEventFilter(self)
        self.view().setMouseTracking(True)

        # Optional segmented "check all / uncheck all" buttons
        self._select_all_buttons = None
        if show_select_all_buttons:
            self._build_select_all_buttons()

    # ------------------------------------------------------------------
    # Select all / none buttons
    # ------------------------------------------------------------------

    @property
    def select_all_buttons(self):
        """Segmented check-all/uncheck-all widget, or None if not enabled.

        Built when the combobox is constructed with
        ``show_select_all_buttons=True``. The caller owns the placement:
        add it to the same row as the combobox.
        """
        return self._select_all_buttons

    # Both marks are drawn inside an identical square so the two buttons
    # read as a matched pair. Green says "fill the selection", red says
    # "empty it"; a disabled button drops to gray so colour only ever means
    # "this action would do something".
    _SELECT_ALL_COLOR = "#2f9e44"
    _SELECT_NONE_COLOR = "#e03131"
    _SELECT_DISABLED_COLOR = "#878787"
    _ICON_SIZE = 16

    @classmethod
    def _make_box_icon(cls, mark, color):
        """Return a two-mode icon: *color* when enabled, gray when not."""
        icon = QIcon()
        icon.addPixmap(cls._draw_box_pixmap(mark, color), QIcon.Normal)
        icon.addPixmap(
            cls._draw_box_pixmap(mark, cls._SELECT_DISABLED_COLOR),
            QIcon.Disabled,
        )
        return icon

    @classmethod
    def _draw_box_pixmap(cls, mark, color, scale=None):
        """Draw a square outline with a check or a cross inside it.

        Drawn rather than taken from a glyph: the ballot-box characters
        render at different sizes in whatever font each platform falls
        back to, which made the two buttons visibly mismatched.

        The artwork is rendered at the screen's own pixel ratio so it
        stays crisp on a retina display without being drawn oversized on
        a 1x one. The scaling is applied to the painter and the device
        pixel ratio is only attached afterwards: a QPainter already
        multiplies by a paint device's ratio, so setting it up front and
        scaling as well would draw everything at twice its size, and not
        every Qt build makes the ratio stick on a pixmap anyway.
        """
        if scale is None:
            app = QApplication.instance()
            scale = int(round(app.devicePixelRatio())) if app else 1
            scale = max(1, scale)
        size = cls._ICON_SIZE
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.scale(scale, scale)
            pen = QPen(QColor(color))
            pen.setWidthF(1.4)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawRoundedRect(
                QRectF(1.2, 1.2, size - 2.4, size - 2.4), 2.5, 2.5
            )
            if mark == "check":
                painter.drawPolyline(
                    QPolygonF(
                        [
                            QPointF(4.4, 8.3),
                            QPointF(6.8, 10.9),
                            QPointF(11.6, 5.3),
                        ]
                    )
                )
            else:
                painter.drawLine(QLineF(5.4, 5.4, 10.6, 10.6))
                painter.drawLine(QLineF(10.6, 5.4, 5.4, 10.6))
        finally:
            painter.end()

        # Attach the ratio now that nothing else will paint on it. Where a
        # Qt build ignores this the pixmap simply stays a 1x image and the
        # button scales it down to its icon size, which still looks right.
        pixmap.setDevicePixelRatio(scale)
        return pixmap

    def _build_select_all_buttons(self):
        """Create the segmented check-all / uncheck-all button pair."""
        container = QWidget()
        container.setObjectName("selectAllButtons")
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._select_all_button = QToolButton()
        self._select_all_button.setObjectName("selectAllButton")
        self._select_all_button.setIcon(
            self._make_box_icon("check", self._SELECT_ALL_COLOR)
        )
        self._select_none_button = QToolButton()
        self._select_none_button.setObjectName("selectNoneButton")
        self._select_none_button.setIcon(
            self._make_box_icon("cross", self._SELECT_NONE_COLOR)
        )

        for button in (self._select_all_button, self._select_none_button):
            button.setFixedSize(22, 22)
            button.setIconSize(QSize(self._ICON_SIZE, self._ICON_SIZE))
            button.setAutoRaise(True)
            button.setFocusPolicy(Qt.NoFocus)
            layout.addWidget(button)

        # Segmented look: one border around the pair, a hairline between
        # them. Translucent grays rather than palette() roles: napari themes
        # the app through a stylesheet and leaves QPalette at the light
        # default, so palette(midlight) would paint a near-white block on a
        # dark theme. A gray wash lightens a dark background and darkens a
        # light one, so it reads as a hover in either.
        container.setStyleSheet(
            "QWidget#selectAllButtons {"
            "  border: 1px solid rgba(135, 135, 135, 0.6);"
            "  border-radius: 4px;"
            "}"
            "QWidget#selectAllButtons QToolButton {"
            "  border: none;"
            "  border-radius: 0px;"
            "  background: transparent;"
            "  padding: 0px;"
            "}"
            "QWidget#selectAllButtons QToolButton:hover:enabled {"
            "  background: rgba(135, 135, 135, 0.25);"
            "}"
            "QWidget#selectAllButtons QToolButton:pressed:enabled {"
            "  background: rgba(135, 135, 135, 0.45);"
            "}"
            "QWidget#selectAllButtons QToolButton#selectNoneButton {"
            "  border-left: 1px solid rgba(135, 135, 135, 0.6);"
            "}"
        )

        self._select_all_button.clicked.connect(self.selectAll)
        self._select_none_button.clicked.connect(self.deselectAll)

        self._select_all_buttons = container
        self._sync_select_all_buttons()

    def _sync_select_all_buttons(self):
        """Enable each button only when it would change the selection."""
        if getattr(self, "_select_all_buttons", None) is None:
            return
        total = self.model().rowCount()
        checked = len(self.checkedItems())
        self._select_all_button.setEnabled(total > 0 and checked < total)
        self._select_none_button.setEnabled(checked > 0)
        state = f"{checked} of {total} selected"
        self._select_all_button.setToolTip(
            f"Select all {self._unit} ({state})"
        )
        self._select_none_button.setToolTip(
            f"Deselect all {self._unit} ({state})"
        )

    def selectAll(self):
        """Check all items (emits one selectionChanged)."""
        already_blocked = self.signalsBlocked()
        if not already_blocked:
            self.blockSignals(True)
        for i in range(self.model().rowCount()):
            self.model().item(i).setCheckState(Qt.Checked)
        if not already_blocked:
            self.blockSignals(False)
            self._refresh_primary_and_notify()
        else:
            # Signals are blocked by caller — still update the display
            self._update_display_text()

    def deselectAll(self):
        """Uncheck all items (emits one selectionChanged)."""
        already_blocked = self.signalsBlocked()
        if not already_blocked:
            self.blockSignals(True)
        for i in range(self.model().rowCount()):
            self.model().item(i).setCheckState(Qt.Unchecked)
        if not already_blocked:
            self.blockSignals(False)
            self._refresh_primary_and_notify()
        else:
            # Signals are blocked by caller — still update the display
            self._update_display_text()

    def eventFilter(self, obj, event):
        """Filter events to make line edit clickable and handle item clicks."""
        if obj == self.lineEdit():
            if event.type() == QEvent.MouseButtonRelease:
                if not self.view().isVisible():
                    self.showPopup()
                return True
            elif event.type() == QEvent.MouseButtonPress:
                return True
        elif obj == self.view().viewport():
            if event.type() == QEvent.MouseMove:
                index = self.view().indexAt(event.pos())
                old_hover = self._delegate._hovered_index
                self._delegate._hovered_index = (
                    index if index.isValid() else None
                )
                if old_hover != self._delegate._hovered_index:
                    self.view().viewport().update()
                return False
            elif event.type() == QEvent.MouseButtonRelease:
                index = self.view().indexAt(event.pos())
                if index.isValid():
                    vis_rect = self.view().visualRect(index)
                    option = QStyleOptionViewItem()
                    option.rect = vis_rect
                    label_rect = self._delegate.labelRect(option, index)

                    if (
                        self._enable_primary_layer
                        and label_rect.contains(event.pos())
                        and not label_rect.isEmpty()
                    ):
                        is_primary = index.data(
                            _PrimaryLayerDelegate.PRIMARY_ROLE
                        )
                        if not is_primary:
                            item = self.model().itemFromIndex(index)
                            if item:
                                if item.checkState() != Qt.Checked:
                                    item.setCheckState(Qt.Checked)
                                self._set_primary_by_name(item.text())
                        return True
                    else:
                        item = self.model().itemFromIndex(index)
                        if item:
                            current_state = item.checkState()
                            new_state = (
                                Qt.Unchecked
                                if current_state == Qt.Checked
                                else Qt.Checked
                            )
                            item.setCheckState(new_state)
                        return True
            elif event.type() == QEvent.Leave:
                if self._delegate._hovered_index is not None:
                    self._delegate._hovered_index = None
                    self.view().viewport().update()
        return super().eventFilter(obj, event)

    def addItem(self, text, checked=False):
        """Add a checkable item to the combobox."""
        item = QStandardItem(text)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
        item.setData(
            Qt.Checked if checked else Qt.Unchecked, Qt.CheckStateRole
        )
        item.setData(False, _PrimaryLayerDelegate.PRIMARY_ROLE)
        # Always append after any header rows
        self.model().appendRow(item)
        if checked and not self._primary_layer_name:
            self._set_primary_by_name(text, emit=False)
        self._update_display_text()

    def addItems(self, texts):
        """Add multiple items to the combobox."""
        for text in texts:
            self.addItem(text)

    def clear(self):
        """Clear all items."""
        # Row visibility lives on the view, keyed by row index, so drop it
        # before the model shrinks or a stale flag would hide a new item.
        view = self.view()
        for i in range(self.model().rowCount()):
            view.setRowHidden(i, False)
        self.model().clear()
        self._hidden_items = set()
        self._primary_layer_name = ""
        self._last_emitted_primary = ""
        self._update_display_text()

    def checkedItems(self):
        """Return list of checked item texts in list order (top to bottom)."""
        checked = []
        for i in range(self.model().rowCount()):
            item = self.model().item(i)
            if item and item.checkState() == Qt.Checked:
                checked.append(item.text())
        return checked

    def allItems(self):
        """Return list of all item texts in list order."""
        return [
            self.model().item(i).text()
            for i in range(self.model().rowCount())
            if self.model().item(i)
        ]

    def setHiddenItems(self, texts):
        """Hide the named items from the dropdown, showing all the others.

        The items stay in the model (so check states and row order survive);
        they are simply not offered in the list. Used to keep an option that
        already belongs elsewhere — a layer assigned to another group, say —
        out of this dropdown.

        Parameters
        ----------
        texts : iterable of str
            Item texts to hide. Pass an empty iterable to show everything.
        """
        hidden = set(texts)
        self._hidden_items = hidden
        view = self.view()
        for i in range(self.model().rowCount()):
            item = self.model().item(i)
            if item is not None:
                view.setRowHidden(i, item.text() in hidden)

    def hiddenItems(self):
        """Return the set of item texts currently hidden from the dropdown."""
        return set(self._hidden_items)

    def visibleItems(self):
        """Return the item texts offered in the dropdown, in list order."""
        return [
            text for text in self.allItems() if text not in self._hidden_items
        ]

    def getPrimaryLayer(self):
        """Return the name of the primary layer."""
        checked = self.checkedItems()
        if self._primary_layer_name not in checked:
            self._primary_layer_name = checked[0] if checked else ""
            self._sync_primary_role()
        return self._primary_layer_name

    def setPrimaryLayer(self, name):
        """Set the primary layer by name.

        The layer must already be checked.
        """
        checked = self.checkedItems()
        if name in checked:
            self._set_primary_by_name(name)

    def setCheckedItems(self, texts):
        """Set which items are checked by their text."""
        # Check if signals are already blocked by parent
        signals_were_blocked = self.signalsBlocked()

        if not signals_were_blocked:
            self.blockSignals(True)

        for i in range(self.model().rowCount()):
            item = self.model().item(i)
            if item.text() in texts:
                item.setCheckState(Qt.Checked)
            else:
                item.setCheckState(Qt.Unchecked)

        if not signals_were_blocked:
            self.blockSignals(False)

        if texts and self._primary_layer_name not in texts:
            self._primary_layer_name = texts[0]
        elif not texts:
            self._primary_layer_name = ""
        self._sync_primary_role()

        # Only emit signals if they weren't blocked by parent
        if not signals_were_blocked:
            self._refresh_primary_and_notify()
        else:
            self._mark_primary_announced()

    def _mark_primary_announced(self):
        """Record a primary set while the parent blocks the signals.

        The parent announces that change itself, so it must neither be
        announced again on the next refresh nor hide the next real change
        (unchecking the last layer would otherwise go unnoticed).
        """
        self._last_emitted_primary = self._primary_layer_name

    def _set_primary_by_name(self, name, emit=True):
        """Set the primary layer and update role data on all items."""
        old = self._primary_layer_name
        self._primary_layer_name = name
        self._sync_primary_role()
        self._update_display_text()
        if self.signalsBlocked():
            self._mark_primary_announced()
        elif emit and old != name:
            self._last_emitted_primary = name
            self.primaryLayerChanged.emit(name)

    def _sync_primary_role(self):
        """Update the PRIMARY_ROLE on every item to match _primary_layer_name."""
        model = self.model()
        for i in range(model.rowCount()):
            item = model.item(i)
            if item:
                item.setData(
                    item.text() == self._primary_layer_name,
                    _PrimaryLayerDelegate.PRIMARY_ROLE,
                )

    def _on_data_changed(self, topLeft, bottomRight, roles):
        """Handle item check state changes."""
        # In PyQt6, roles is a list of ints; Qt.CheckStateRole is an enum.
        # Normalize both sides to int for cross-binding compatibility.
        check_state_role_int = int(Qt.CheckStateRole)
        if any(int(r) == check_state_role_int for r in roles):
            self._refresh_primary_and_notify()

    def _refresh_primary_and_notify(self):
        """Recalculate primary, emit appropriate signals."""
        checked = self.checkedItems()
        old_primary = self._last_emitted_primary

        if self._primary_layer_name not in checked:
            self._primary_layer_name = checked[0] if checked else ""
        elif not self._primary_layer_name and checked:
            self._primary_layer_name = checked[0]

        self._sync_primary_role()
        self._update_display_text()

        new_primary = self._primary_layer_name
        if not self.signalsBlocked():
            if old_primary != new_primary:
                self._last_emitted_primary = new_primary
                self.primaryLayerChanged.emit(new_primary)
            self.selectionChanged.emit()

    def _create_star_icon(self):
        """Create a star icon for the line edit using Qt rendering."""
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor(255, 200, 0)))  # Gold color
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignCenter, "★")
        painter.end()
        return QIcon(pixmap)

    def _update_display_text(self):
        """Update the display text to show primary layer and selection count."""
        self._sync_select_all_buttons()
        checked = self.checkedItems()
        line_edit = self.lineEdit()

        if self._star_action:
            line_edit.removeAction(self._star_action)
            self._star_action = None

        if self._show_checked_list:
            if checked:
                line_edit.setText(", ".join(checked))
            elif self._no_selection_text is not None:
                line_edit.setText(self._no_selection_text)
            else:
                line_edit.setText("")
                line_edit.setPlaceholderText(self._placeholder_text)
            return

        all_count = self.model().rowCount()
        if not checked:
            if self._no_selection_text is not None:
                line_edit.setText(self._no_selection_text)
            else:
                line_edit.setText("")
                line_edit.setPlaceholderText(self._placeholder_text)
        elif (
            not self._enable_primary_layer
            and all_count > 0
            and len(checked) == all_count
        ):
            # All items checked — show placeholder (e.g. "All Labels")
            line_edit.setText("")
            line_edit.setPlaceholderText(self._placeholder_text)
        elif len(checked) == 1:
            line_edit.setText(checked[0])
        else:
            if self._enable_primary_layer:
                star_icon = self._create_star_icon()
                self._star_action = line_edit.addAction(
                    star_icon, QLineEdit.LeadingPosition
                )
                primary = self._primary_layer_name or checked[0]
                others = len(checked) - 1
                suffix = "selected layer" if others == 1 else "selected layers"
                line_edit.setText(f"{primary}  + {others} {suffix}")
            else:
                # Without primary layer, show count with the configured unit
                line_edit.setText(f"{len(checked)} {self._unit} selected")

    def showPopup(self):
        """Show the popup and track visibility.

        Ensures the popup dropdown list is wide enough to display the full
        width of all items (checkboxes, labels, primary action if enabled,
        and scrollbars) even when the dock widget or combobox is narrow.
        """
        self._popup_visible = True

        view = self.view()
        max_col_w = max(view.sizeHintForColumn(0), 0)

        scrollbar = view.verticalScrollBar()
        scrollbar_w = (
            scrollbar.sizeHint().width()
            if scrollbar is not None and scrollbar.sizeHint().width() > 0
            else self.style().pixelMetric(
                QStyle.PM_ScrollBarExtent, None, self
            )
        )
        frame_w = view.frameWidth() * 2
        content_w = max_col_w + scrollbar_w + frame_w + 10

        min_popup_width = max(self.width(), content_w, 150)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            min_popup_width = min(
                min_popup_width, screen.availableGeometry().width()
            )

        view.setMinimumWidth(min_popup_width)
        super().showPopup()

        popup_win = view.window()
        if popup_win is not None and popup_win.width() < min_popup_width:
            popup_win.resize(min_popup_width, popup_win.height())

    def hidePopup(self):
        """Hide the popup and clear hover state."""
        self._popup_visible = False
        self._delegate._hovered_index = None
        super().hidePopup()

    def itemCheckState(self, index):
        """Get the check state of item at index."""
        item = self.model().item(index)
        return item.checkState() if item else Qt.Unchecked

    def setItemCheckState(self, index, state):
        """Set the check state of item at index."""
        item = self.model().item(index)
        if item:
            item.setCheckState(state)


class ExclusiveGroupRowsMixin:
    """Keeps every layer in at most one group row of a settings dialog.

    Grouped-mode dialogs list the same layers in one checkable combobox per
    group. Without this, a layer could be ticked in several groups at once
    and would end up counted twice — or silently resolved to a single group
    the user never picked. The mixin removes a layer from every *other*
    group's dropdown as soon as one group claims it, so the exclusivity is
    visible rather than enforced after the fact.

    Hosts must provide ``self._group_row_data``: a list of dicts with a
    ``"layer_combo"`` :class:`CheckableComboBox`. Call
    :meth:`_sync_group_exclusivity` after building, adding or removing a
    row, and connect each combobox's ``selectionChanged`` to it.
    """

    def _sync_group_exclusivity(self) -> None:
        """Offer each layer only in the group row that currently claims it."""
        if getattr(self, "_syncing_group_rows", False):
            return
        self._syncing_group_rows = True
        try:
            # First row to claim a layer keeps it; interactively this never
            # ties, since a claimed layer is hidden from the other rows.
            owner = {}
            for index, row in enumerate(self._group_row_data):
                for label in row["layer_combo"].checkedItems():
                    owner.setdefault(label, index)

            for index, row in enumerate(self._group_row_data):
                combo = row["layer_combo"]
                taken = [
                    label
                    for label, owner_index in owner.items()
                    if owner_index != index
                ]
                # Drop a stale duplicate claim before hiding the layer here,
                # so what the dropdown shows matches what the row reports.
                duplicates = [
                    label for label in combo.checkedItems() if label in taken
                ]
                if duplicates:
                    combo.setCheckedItems(
                        [
                            label
                            for label in combo.checkedItems()
                            if label not in duplicates
                        ]
                    )
                combo.setHiddenItems(taken)
        finally:
            self._syncing_group_rows = False


LEGEND_POSITIONS = {
    "inside": (
        ("Upper right", "upper right"),
        ("Upper left", "upper left"),
        ("Lower right", "lower right"),
        ("Lower left", "lower left"),
        ("Center right", "center right"),
        ("Center left", "center left"),
        ("Upper center", "upper center"),
        ("Lower center", "lower center"),
        ("Center", "center"),
        ("Best", "best"),
    ),
    "outside": (
        ("Right", "right"),
        ("Top", "top"),
        ("Bottom", "bottom"),
    ),
}

_OUTSIDE_LEGEND_LOCS = {
    "right": "outside right center",
    "top": "outside upper center",
    "bottom": "outside lower center",
}


def default_legend_position(placement: str) -> str:
    """Return the position a legend takes by default for *placement*."""
    return LEGEND_POSITIONS[placement][0][1]


def normalize_legend_location(placement, position) -> tuple:
    """Return a valid ``(placement, position)`` pair.

    Stored or copied settings can name a placement or a position that no
    longer exists (or belongs to the other placement); anything unusable
    falls back to the default rather than failing to draw the legend.
    """
    if placement not in LEGEND_POSITIONS:
        placement = "inside"
    if position not in [key for _label, key in LEGEND_POSITIONS[placement]]:
        position = default_legend_position(placement)
    return placement, position


class HistogramSettingsDialog(ExclusiveGroupRowsMixin, QDialog):
    """Dialog for histogram visualization settings.

    Provides controls for:
    - Display mode: Merged / Individual layers / Grouped.
    - Splitting the masked layers into one curve per mask label.
    - Toggling SD shading (for Merged and Grouped modes).
    - Normalising every curve to its own maximum.
    - Logarithmic y axis.
    - Number of histogram bins.
    - Central-tendency vertical line (Mean / Median / Center of mass).
    - Show / hide legend, and place it inside or outside the plot.
    - Per-layer colour selection (Individual layers mode).
    - Curve colouring and per-series colours when several quantities are
      merged into one curve each (Merged mode).
    - Group assignment and per-group colour (Grouped mode).

    Parameters
    ----------
    display_mode : str
        Initial display mode.
    show_sd : bool
        Initial state of the *Show standard deviation* checkbox.
    normalize : bool
        Initial state of the *Normalize to maximum* checkbox.
    central_tendency : str
        Initial central-tendency line selection.
    show_legend : bool
        Initial state of the *Show legend* checkbox.
    legend_placement : {"inside", "outside"}, optional
        Whether the legend is drawn inside or outside the axes.
    legend_position : str, optional
        Initial legend position, one of :data:`LEGEND_POSITIONS` for the
        placement. Falls back to the placement's default when it is not.
    log_scale : bool, optional
        Initial state of the *Logarithmic y axis* checkbox.
    bins : int, optional
        Initial number of histogram bins.
    split_mask_labels : bool, optional
        Initial state of the *Separate mask labels* checkbox.
    split_mask_labels_available : bool, optional
        Whether that checkbox is shown at all. It only means something when
        the analysed layers are masked with several labels.
    fill_opacity : float, optional
        Initial opacity (0-1) of the area under the curves.
    layer_labels : list of str, optional
        Dataset names offered per-curve colours in *Individual layers* mode.
    group_labels : list of str, optional
        Names offered for group assignment, defaulting to *layer_labels*.
        They can differ: a tab that plots several quantities per acquisition
        groups the acquisitions, not each of the curves derived from them.
    group_assignments : dict, optional
        ``{group_label: group_int}`` initial group assignments.
    layer_colors : dict, optional
        ``{label: (r, g, b)}`` initial per-layer colours (0-1 floats).
    series_labels : list of str, optional
        Names of the series merged into one curve each. When given, Merged
        mode offers a colouring choice and one colour per series.
    series_colors : dict, optional
        ``{series_name: (r, g, b)}`` initial per-series colours.
    series_style : str, optional
        ``"colormap"`` to draw each series in its layers' colormap, or
        ``"solid"`` for one flat colour per series.
    group_colors : dict, optional
        ``{group_id: (r, g, b)}`` initial per-group colours (0-1 floats).
    group_names : dict, optional
        ``{group_id: str}`` initial per-group display names.
    parent : QWidget, optional
        Parent widget.
    """

    DISPLAY_MODES = ("Merged", "Individual layers", "Grouped")
    CENTRAL_TENDENCY_OPTIONS = (
        "None",
        "Center of mass",
        "Mean",
        "Median",
    )
    MAX_GROUPS = 6
    MIN_BINS = 5
    MAX_BINS = 2000

    def __init__(
        self,
        display_mode: str = "Merged",
        show_sd: bool = False,
        normalize: bool = False,
        central_tendency: str = "None",
        show_legend: bool = False,
        legend_placement: str = "inside",
        legend_position: str = "upper right",
        log_scale: bool = False,
        bins: int = 150,
        split_mask_labels: bool = False,
        split_mask_labels_available: bool = False,
        fill_opacity: float = 0.5,
        layer_labels: list = None,
        group_labels: list = None,
        group_assignments: dict = None,
        layer_colors: dict = None,
        series_labels: list = None,
        series_colors: dict = None,
        series_style: str = "colormap",
        group_colors: dict = None,
        group_names: dict = None,
        parent: QWidget = None,
    ):
        """Build the dialog with its controls set to the given settings."""
        super().__init__(parent)
        self.setWindowTitle("Histogram Settings")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)

        # --- Display mode ---
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Display mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(self.DISPLAY_MODES))
        self.mode_combo.setCurrentText(display_mode)
        mode_layout.addWidget(self.mode_combo)
        mode_layout.addStretch()
        layout.addLayout(mode_layout)

        # --- Number of bins ---
        bins_layout = QHBoxLayout()
        bins_layout.addWidget(QLabel("Number of bins:"))
        self.bins_spinbox = QSpinBox()
        self.bins_spinbox.setRange(self.MIN_BINS, self.MAX_BINS)
        self.bins_spinbox.setValue(
            int(np.clip(int(bins), self.MIN_BINS, self.MAX_BINS))
        )
        self.bins_spinbox.setToolTip(
            "How many bins the value range is divided into. The statistics "
            "that depend on the bins (center of mass) follow the same choice."
        )
        bins_layout.addWidget(self.bins_spinbox)
        bins_layout.addStretch()
        layout.addLayout(bins_layout)

        # --- Central tendency ---
        ct_layout = QHBoxLayout()
        ct_layout.addWidget(QLabel("Show Center of Mass, Mean or Median:"))
        self.central_tendency_combo = QComboBox()
        self.central_tendency_combo.addItems(
            list(self.CENTRAL_TENDENCY_OPTIONS)
        )
        self.central_tendency_combo.setCurrentText(central_tendency)
        ct_layout.addWidget(self.central_tendency_combo)
        ct_layout.addStretch()
        layout.addLayout(ct_layout)

        # --- Separate mask labels ---
        self.split_labels_checkbox = QCheckBox("Separate mask labels")
        self.split_labels_checkbox.setToolTip(
            "Analyse each label of the mask on its own: one curve per label "
            "in the histogram and one row per label in the statistics table, "
            "instead of one per layer. Shown when the analysed layers are "
            "masked with more than one label."
        )
        self.split_labels_checkbox.setChecked(split_mask_labels)
        self.split_labels_checkbox.setVisible(split_mask_labels_available)
        self.split_labels_checkbox.toggled.connect(
            self._on_split_labels_toggled
        )
        layout.addWidget(self.split_labels_checkbox)

        # --- Show SD ---
        self.sd_checkbox = QCheckBox("Show standard deviation")
        self.sd_checkbox.setChecked(show_sd)
        layout.addWidget(self.sd_checkbox)

        # --- Fill area under the curve ---
        self.fill_checkbox = QCheckBox("Fill area under the curve")
        self.fill_checkbox.setToolTip(
            "Colour the area under each curve. Available when no standard "
            "deviation band is drawn, for instance with a single layer."
        )
        self.fill_checkbox.setChecked(True)
        layout.addWidget(self.fill_checkbox)

        fill_opacity_layout = QHBoxLayout()
        fill_opacity_layout.setContentsMargins(20, 0, 0, 0)
        self._fill_opacity_label = QLabel("Fill opacity:")
        fill_opacity_layout.addWidget(self._fill_opacity_label)
        self.fill_opacity_spinbox = QSpinBox()
        self.fill_opacity_spinbox.setRange(0, 100)
        self.fill_opacity_spinbox.setSingleStep(5)
        self.fill_opacity_spinbox.setSuffix(" %")
        self.fill_opacity_spinbox.setValue(int(round(fill_opacity * 100)))
        fill_opacity_layout.addWidget(self.fill_opacity_spinbox)
        fill_opacity_layout.addStretch()
        layout.addLayout(fill_opacity_layout)
        self.fill_checkbox.toggled.connect(
            lambda _checked: self._update_ui_for_mode(
                self.mode_combo.currentText()
            )
        )

        # --- Normalise to maximum ---
        self.normalize_checkbox = QCheckBox("Normalize to maximum")
        self.normalize_checkbox.setToolTip(
            "Scale every curve so its highest point is 1. Distributions "
            "with very different pixel counts can then be compared in the "
            "same plot."
        )
        self.normalize_checkbox.setChecked(normalize)
        layout.addWidget(self.normalize_checkbox)

        # --- Logarithmic y axis ---
        self.log_scale_checkbox = QCheckBox("Logarithmic y axis")
        self.log_scale_checkbox.setToolTip(
            "Show the y axis on a logarithmic scale, so sparse tails stay "
            "visible next to a tall peak. Empty bins are drawn on the zero "
            "baseline instead of leaving gaps in the curve."
        )
        self.log_scale_checkbox.setChecked(log_scale)
        layout.addWidget(self.log_scale_checkbox)

        # --- White background ---
        self.white_bg_checkbox = QCheckBox("White background")
        self.white_bg_checkbox.setChecked(False)
        layout.addWidget(self.white_bg_checkbox)

        # --- Smooth curves ---
        self.smooth_checkbox = QCheckBox("Smooth curves")
        self.smooth_checkbox.setChecked(True)
        layout.addWidget(self.smooth_checkbox)

        # --- Show legend ---
        self.legend_checkbox = QCheckBox("Show legend")
        self.legend_checkbox.setChecked(show_legend)
        layout.addWidget(self.legend_checkbox)

        legend_placement, legend_position = normalize_legend_location(
            legend_placement, legend_position
        )
        legend_layout = QHBoxLayout()
        legend_layout.setContentsMargins(20, 0, 0, 0)
        self._legend_location_label = QLabel("Legend location:")
        legend_layout.addWidget(self._legend_location_label)
        self.legend_placement_combo = QComboBox()
        self.legend_placement_combo.addItem("Inside plot", "inside")
        self.legend_placement_combo.addItem("Outside plot", "outside")
        self.legend_placement_combo.setToolTip(
            "Draw the legend over the plot, or next to it where it never "
            "hides a curve."
        )
        self.legend_placement_combo.setCurrentIndex(
            self.legend_placement_combo.findData(legend_placement)
        )
        legend_layout.addWidget(self.legend_placement_combo)
        self.legend_position_combo = QComboBox()
        self._fill_legend_positions(legend_position)
        legend_layout.addWidget(self.legend_position_combo)
        legend_layout.addStretch()
        layout.addLayout(legend_layout)
        self.legend_placement_combo.currentIndexChanged.connect(
            lambda _index: self._fill_legend_positions()
        )
        self.legend_checkbox.toggled.connect(self._update_legend_controls)
        # SD pools source layers, not the curves derived from each of them
        self._sd_layer_count = len(group_labels or layer_labels or [])
        self.sd_checkbox.toggled.connect(
            lambda _checked: self._update_ui_for_mode(
                self.mode_combo.currentText()
            )
        )

        # --- Layer colours (Individual layers mode) ---
        default_tab10 = plt.cm.tab10.colors

        self._layer_section = QWidget()
        layer_sec_layout = QVBoxLayout(self._layer_section)
        layer_sec_layout.setContentsMargins(0, 0, 0, 0)
        layer_sec_layout.addWidget(QLabel("Layer colours:"))
        self._layer_color_buttons = {}
        if layer_labels:
            for idx, label in enumerate(layer_labels):
                row = QHBoxLayout()
                name_lbl = QLabel(label)
                row.addWidget(name_lbl)
                if layer_colors and label in layer_colors:
                    color = layer_colors[label]
                else:
                    color = default_tab10[idx % len(default_tab10)][:3]
                btn = QPushButton()
                btn.setFixedSize(24, 24)
                self._set_btn_color(btn, color)
                btn.clicked.connect(lambda checked, b=btn: self._pick_color(b))
                row.addWidget(btn)
                layer_sec_layout.addLayout(row)
                self._layer_color_buttons[label] = btn
        layout.addWidget(self._layer_section)

        # --- Series colours (Merged mode with several quantities) ---
        self._series_section = QWidget()
        series_layout = QVBoxLayout(self._series_section)
        series_layout.setContentsMargins(0, 0, 0, 0)

        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Curve colours:"))
        self.series_style_combo = QComboBox()
        self.series_style_combo.addItem("Layer colormap", "colormap")
        self.series_style_combo.addItem("Solid colours", "solid")
        self.series_style_combo.setToolTip(
            "Draw each curve as a gradient in the colormap of its own layers, "
            "or in one flat colour. Solid colours read better when the "
            "colormaps are reversals of each other, as they are for the two "
            "components of a Linear Projection."
        )
        index = self.series_style_combo.findData(series_style)
        self.series_style_combo.setCurrentIndex(max(index, 0))
        style_row.addWidget(self.series_style_combo)
        style_row.addStretch()
        series_layout.addLayout(style_row)

        # The colour buttons only matter for solid colours
        self._series_colors_widget = QWidget()
        series_colors_layout = QVBoxLayout(self._series_colors_widget)
        series_colors_layout.setContentsMargins(0, 0, 0, 0)
        series_layout.addWidget(self._series_colors_widget)
        self._series_color_buttons = {}
        if series_labels:
            for idx, label in enumerate(series_labels):
                row = QHBoxLayout()
                name_lbl = QLabel(label)
                row.addWidget(name_lbl)
                if series_colors and label in series_colors:
                    color = series_colors[label]
                else:
                    color = default_tab10[idx % len(default_tab10)][:3]
                btn = QPushButton()
                btn.setFixedSize(24, 24)
                self._set_btn_color(btn, color)
                btn.clicked.connect(lambda checked, b=btn: self._pick_color(b))
                row.addWidget(btn)
                series_colors_layout.addLayout(row)
                self._series_color_buttons[label] = btn
        self.series_style_combo.currentIndexChanged.connect(
            lambda _index: self._update_series_colors_visibility()
        )
        self._update_series_colors_visibility()
        layout.addWidget(self._series_section)

        # --- Group section (Grouped mode) ---
        self._group_section = QWidget()
        group_layout = QVBoxLayout(self._group_section)
        group_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.addWidget(QLabel("Groups:"))

        # Scroll area to hold group rows
        self._group_rows_widget = QWidget()
        self._group_rows_layout = QVBoxLayout(self._group_rows_widget)
        self._group_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._group_rows_layout.setSpacing(4)
        group_layout.addWidget(self._group_rows_widget)

        # Store group row data: list of dicts with keys:
        #   'container', 'name_edit', 'color_btn', 'layer_combo'
        self._group_row_data = []
        self._layer_labels = layer_labels or []
        # What the group rows offer; the histogram groups source layers, which
        # are not always the datasets it draws.
        self._group_labels = (
            list(group_labels) if group_labels else list(self._layer_labels)
        )

        # Populate groups from existing assignments
        if group_assignments and self._group_labels:
            # Infer groups from assignments and keep explicitly configured
            # groups (name/color) even if currently empty.
            groups_seen = {}
            for label, gid in group_assignments.items():
                groups_seen.setdefault(gid, []).append(label)

            configured_groups = set(groups_seen.keys())
            if group_names:
                configured_groups.update(group_names.keys())
            if group_colors:
                configured_groups.update(group_colors.keys())

            for gid in sorted(configured_groups):
                default_c = default_tab10[(gid - 1) % len(default_tab10)][:3]
                gc = (
                    group_colors[gid]
                    if group_colors and gid in group_colors
                    else default_c
                )
                gname = (
                    group_names.get(gid, f"Group {gid}")
                    if group_names
                    else f"Group {gid}"
                )
                self._add_group_row(
                    name=gname,
                    color=gc,
                    checked_layers=groups_seen.get(gid, []),
                )
        else:
            # Start with one empty group
            gc = default_tab10[0][:3]
            self._add_group_row(
                name="Group 1",
                color=gc,
                checked_layers=[],
            )

        # A layer belongs to at most one group, so hide the ones already
        # claimed from every other row's dropdown.
        self._sync_group_exclusivity()

        # Add group button
        add_group_btn = QPushButton("+ Add Group")
        add_group_btn.setMaximumWidth(120)
        add_group_btn.clicked.connect(self._on_add_group)
        group_layout.addWidget(add_group_btn)

        layout.addWidget(self._group_section)

        # Show / hide sections based on mode
        self._update_ui_for_mode(display_mode)
        self.mode_combo.currentTextChanged.connect(self._update_ui_for_mode)

        # --- OK / Cancel ---
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("OK")
        cancel_btn = QPushButton("Cancel")
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _set_btn_color(btn, color):
        """Set a button's background from an (r, g, b) 0-1 float tuple."""
        r = int(color[0] * 255)
        g = int(color[1] * 255)
        b = int(color[2] * 255)
        btn.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); border: 1px solid grey;"
        )
        btn._color = tuple(color[:3])

    def _pick_color(self, btn):
        """Open a colour picker for *btn*."""
        cur = btn._color
        initial = QColor.fromRgbF(cur[0], cur[1], cur[2])
        chosen = QColorDialog.getColor(initial, self)
        if chosen.isValid():
            rgb = (chosen.redF(), chosen.greenF(), chosen.blueF())
            self._set_btn_color(btn, rgb)

    def _on_split_labels_toggled(self, checked: bool) -> None:
        """Move to *Individual layers* when the per-label split is enabled.

        Separating the labels exists to tell them apart, which one merged
        curve cannot show. The mode stays a free choice; this only picks the
        useful default when the split is switched on from *Merged*.
        """
        if checked and self.mode_combo.currentText() == "Merged":
            self.mode_combo.setCurrentText("Individual layers")

    def _update_ui_for_mode(self, mode: str) -> None:
        """Show/hide controls depending on the selected mode."""
        is_grouped = mode == "Grouped"
        is_individual = mode == "Individual layers"
        self._group_section.setVisible(is_grouped)
        self._layer_section.setVisible(is_individual)
        # Series colours only drive the Merged curves; the other modes colour
        # by layer or by group.
        self._series_section.setVisible(
            bool(self._series_color_buttons)
            and not is_grouped
            and not is_individual
        )
        # SD needs several layers to pool, and only applies to Merged / Grouped
        sd_available = not is_individual and self._sd_layer_count > 1
        self.sd_checkbox.setEnabled(sd_available)
        # The fill stands in for the SD band on a single merged curve
        fill_available = not (sd_available and self.sd_checkbox.isChecked())
        self.fill_checkbox.setEnabled(fill_available)
        fill_opacity_enabled = (
            fill_available and self.fill_checkbox.isChecked()
        )
        self._fill_opacity_label.setEnabled(fill_opacity_enabled)
        self.fill_opacity_spinbox.setEnabled(fill_opacity_enabled)
        # Merged draws a legend only when it shows several series at once
        self.legend_checkbox.setEnabled(
            is_individual or is_grouped or bool(self._series_color_buttons)
        )
        self._update_legend_controls()
        self._fit_height()

    def _fit_height(self) -> None:
        """Resize the dialog's height to the sections now showing."""
        if not self.isVisible():
            return
        self.layout().activate()
        height = self.sizeHint().height()
        screen = self.screen()
        if screen is not None:
            height = min(height, screen.availableGeometry().height())
        self.resize(self.width(), height)

    def showEvent(self, event) -> None:
        """Widen the dialog to fit the full layer names, up to the screen."""
        super().showEvent(event)
        screen = self.screen()
        if screen is None:
            return
        limit = int(screen.availableGeometry().width() * 0.9)
        wanted = min(max(self.sizeHint().width(), self.width()), limit)
        if wanted > self.width():
            self.resize(wanted, self.height())

    def _update_series_colors_visibility(self) -> None:
        """Show the per-series colour buttons only for solid colours."""
        self._series_colors_widget.setVisible(
            self.series_style_combo.currentData() == "solid"
        )
        self._fit_height()

    def _update_legend_controls(self, *_args) -> None:
        """Enable the legend location controls only while a legend is shown."""
        enabled = (
            self.legend_checkbox.isEnabled()
            and self.legend_checkbox.isChecked()
        )
        self._legend_location_label.setEnabled(enabled)
        self.legend_placement_combo.setEnabled(enabled)
        self.legend_position_combo.setEnabled(enabled)

    def _fill_legend_positions(self, selected: str = None) -> None:
        """List the positions of the chosen placement, keeping *selected*.

        Without *selected* the current position is kept when the new
        placement offers it, and the placement's default is used otherwise.
        """
        placement = self.legend_placement_combo.currentData()
        if selected is None:
            selected = self.legend_position_combo.currentData()
        self.legend_position_combo.clear()
        for label, key in LEGEND_POSITIONS[placement]:
            self.legend_position_combo.addItem(label, key)
        index = self.legend_position_combo.findData(selected)
        self.legend_position_combo.setCurrentIndex(max(index, 0))

    # ------------------------------------------------------------------
    # Group row management
    # ------------------------------------------------------------------

    def _add_group_row(
        self,
        name: str = "Group",
        color=None,
        checked_layers: list = None,
    ) -> None:
        """Add a new group row to the group section.

        Parameters
        ----------
        name : str
            Default name for the group.
        color : tuple, optional
            (r, g, b) colour in 0-1 floats. If None, auto-assigned.
        checked_layers : list, optional
            Layer names to pre-check.
        """
        default_tab10 = plt.cm.tab10.colors
        idx = len(self._group_row_data)
        if color is None:
            color = default_tab10[idx % len(default_tab10)][:3]

        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)

        # Name edit
        name_edit = QLineEdit(name)
        name_edit.setMaximumWidth(120)
        name_edit.setPlaceholderText("Name")
        row_layout.addWidget(name_edit)

        # Color button
        color_btn = QPushButton()
        color_btn.setFixedSize(24, 24)
        self._set_btn_color(color_btn, color)
        color_btn.clicked.connect(
            lambda checked, b=color_btn: self._pick_color(b)
        )
        row_layout.addWidget(color_btn)

        # Checkable combobox for layer selection
        layer_combo = CheckableComboBox(
            placeholder="Select layers...", parent=self
        )
        layer_combo.addItems(self._group_labels)
        if checked_layers:
            layer_combo.setCheckedItems(checked_layers)
        layer_combo.selectionChanged.connect(self._sync_group_exclusivity)
        row_layout.addWidget(layer_combo, 1)

        # Remove button
        remove_btn = QPushButton("\u2212")  # minus sign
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

    def _on_add_group(self) -> None:
        """Slot for the *Add Group* button."""
        idx = len(self._group_row_data) + 1
        self._add_group_row(name=f"Group {idx}")
        self._sync_group_exclusivity()

    def _on_remove_group(self, row_widget: QWidget) -> None:
        """Remove a group row by its container widget."""
        if len(self._group_row_data) <= 1:
            return  # always keep at least one group
        for i, data in enumerate(self._group_row_data):
            if data["container"] is row_widget:
                self._group_rows_layout.removeWidget(row_widget)
                row_widget.deleteLater()
                self._group_row_data.pop(i)
                # Its layers are free again for the remaining groups.
                self._sync_group_exclusivity()
                break

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_unassigned_layers(self) -> list:
        """Return the layers not checked in any group row.

        These layers take part in no group: they are excluded from the
        grouped curves and statistics rather than being folded into the
        first group.
        """
        return unassigned_layer_labels(
            self._group_labels, self.get_group_assignments()
        )

    def accept(self) -> None:
        """Confirm the dialog, warning about layers left out of every group.

        In *Grouped* mode a layer that the user forgot to tick belongs to no
        group and is dropped from the plot and the statistics. Ask before
        closing instead of letting it disappear unnoticed.
        """
        if self.mode_combo.currentText() == "Grouped" and (
            not confirm_unassigned_layers(
                self, self.get_unassigned_layers(), "histogram and statistics"
            )
        ):
            return
        super().accept()

    def get_legend_placement(self) -> str:
        """Return ``"inside"`` or ``"outside"`` for the legend."""
        return self.legend_placement_combo.currentData()

    def get_legend_position(self) -> str:
        """Return the legend position key for the chosen placement."""
        return self.legend_position_combo.currentData()

    def get_series_style(self) -> str:
        """Return ``"colormap"`` or ``"solid"`` for the merged curves."""
        return self.series_style_combo.currentData()

    def get_series_colors(self) -> dict:
        """Return ``{series_name: (r, g, b)}`` from the colour buttons."""
        return {
            label: btn._color
            for label, btn in self._series_color_buttons.items()
        }

    def get_group_assignments(self) -> dict:
        """Return ``{label: group_int}`` from the dialog.

        Groups are numbered starting from 1 in the order they appear.
        Only layers actually checked in a group row appear in the result;
        an unchecked layer is left out entirely (see
        :meth:`get_unassigned_layers`) instead of falling back to group 1.
        A layer belongs to at most one group: once claimed it is hidden
        from every other row (see :class:`ExclusiveGroupRowsMixin`).
        """
        assignments = {}
        for gid_zero, row in enumerate(self._group_row_data):
            gid = gid_zero + 1
            for layer in row["layer_combo"].checkedItems():
                assignments[layer] = gid
        return assignments

    def get_group_names(self) -> dict:
        """Return ``{group_id: str}`` from the dialog."""
        return {
            i + 1: row["name_edit"].text() or f"Group {i + 1}"
            for i, row in enumerate(self._group_row_data)
        }

    def get_layer_colors(self) -> dict:
        """Return ``{label: (r, g, b)}`` from the dialog."""
        return {
            label: btn._color
            for label, btn in self._layer_color_buttons.items()
        }

    def get_group_colors(self) -> dict:
        """Return ``{group_id: (r, g, b)}`` from the dialog."""
        return {
            i + 1: row["color_btn"]._color
            for i, row in enumerate(self._group_row_data)
        }


class HistogramExportDialog(QDialog):
    """Choose how to export a histogram, with a preview of the result.

    The dialog picks the file format (PNG, SVG, JPG or CSV) and, for the
    image formats, the aspect ratio, size (in cm, inches or pixels), DPI,
    text and tick sizes, background and legend location. The preview is the
    histogram drawn with those choices, so what it shows is what is saved.
    The choices only apply to the exported file, not to the plot on screen.
    It only collects them; :class:`HistogramWidget` writes the file.

    Parameters
    ----------
    histogram : HistogramWidget
        Histogram to export. It draws the preview and supplies the aspect
        ratio, background and legend location of the plot as currently shown.
    options : dict, optional
        Choices to start from, as returned by :meth:`options` on an earlier
        export. Unknown or invalid entries are ignored.
    parent : QWidget, optional
        Parent widget.
    """

    FORMATS = (
        ("PNG image", "png"),
        ("SVG vector image", "svg"),
        ("JPG image", "jpg"),
        ("CSV data", "csv"),
    )

    ASPECT_RATIOS = (
        ("As shown", None),
        ("Square (1:1)", 1.0),
        ("4:3", 4 / 3),
        ("3:2", 3 / 2),
        ("16:9", 16 / 9),
        ("2:1", 2.0),
        ("Custom", "custom"),
    )

    UNITS = ("cm", "in", "px")
    _INCHES_PER_UNIT = {"cm": 1 / 2.54, "in": 1.0}

    _SIZE_SPEC = {
        "cm": (0.5, 200.0, 1, 0.5, 12.0),
        "in": (0.5, 200.0, 1, 0.5, 5.0),
        "px": (50, 20000, 0, 50, 1500),
    }
    MIN_DPI = 50
    MAX_DPI = 1200
    MIN_FONT_SIZE = 1.0
    MAX_FONT_SIZE = 72.0

    MAX_PIXELS = 100_000_000
    PREVIEW_SIZE = (480, 300)

    MIN_PREVIEW_DPI = 30

    def __init__(self, histogram, options: dict = None, parent=None):
        """Build the controls, starting from *options* when given."""
        super().__init__(parent)
        self.setWindowTitle("Save Histogram")
        self._histogram = histogram
        options = options or {}

        layout = QVBoxLayout(self)

        format_row = QHBoxLayout()
        format_row.addWidget(QLabel("Format:"))
        self.format_combo = QComboBox()
        for label, key in self.FORMATS:
            self.format_combo.addItem(label, key)
        format_row.addWidget(self.format_combo)
        format_row.addStretch()
        layout.addLayout(format_row)

        self._image_options = QWidget()
        image_layout = QVBoxLayout(self._image_options)
        image_layout.setContentsMargins(0, 0, 0, 0)

        aspect_row = QHBoxLayout()
        aspect_row.addWidget(QLabel("Aspect ratio:"))
        self.aspect_combo = QComboBox()
        for label, ratio in self.ASPECT_RATIOS:
            self.aspect_combo.addItem(label, ratio)
        aspect_row.addWidget(self.aspect_combo)
        aspect_row.addStretch()
        image_layout.addLayout(aspect_row)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Width:"))
        self.width_spin = QDoubleSpinBox()
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QLabel("Height:"))
        self.height_spin = QDoubleSpinBox()
        size_row.addWidget(self.height_spin)
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(list(self.UNITS))
        size_row.addWidget(self.unit_combo)
        size_row.addStretch()
        for spin in (self.width_spin, self.height_spin):
            # Typing a size would otherwise redraw the preview on every digit.
            spin.setKeyboardTracking(False)
        image_layout.addLayout(size_row)

        dpi_row = QHBoxLayout()
        dpi_row.addWidget(QLabel("DPI:"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(self.MIN_DPI, self.MAX_DPI)
        self.dpi_spin.setValue(300)
        self.dpi_spin.setKeyboardTracking(False)
        self.dpi_spin.setToolTip(
            "Pixels per inch of the saved image. An SVG is drawn with "
            "vector graphics; the DPI only sets the resolution of the "
            "parts that are raster images, such as gradient fills. With the "
            "size in pixels, the DPI sets the physical size instead."
        )
        dpi_row.addWidget(self.dpi_spin)
        dpi_row.addStretch()
        image_layout.addLayout(dpi_row)

        self.size_label = QLabel()
        image_layout.addWidget(self.size_label)

        text_row = QHBoxLayout()
        text_row.addWidget(QLabel("Text size:"))
        self.text_size_spin = self._make_font_spinbox(
            histogram._label_fontsize,
            "Size in points of the axis labels. The legend is drawn one "
            "point smaller.",
        )
        text_row.addWidget(self.text_size_spin)
        text_row.addWidget(QLabel("Tick size:"))
        self.tick_size_spin = self._make_font_spinbox(
            histogram._tick_fontsize,
            "Size in points of the numbers along the axes.",
        )
        text_row.addWidget(self.tick_size_spin)
        text_row.addWidget(QLabel("pt"))
        text_row.addStretch()
        image_layout.addLayout(text_row)

        self.white_bg_checkbox = QCheckBox("White background")
        self.white_bg_checkbox.setChecked(histogram._white_background)
        self.white_bg_checkbox.setToolTip(
            "Fill the background with white instead of leaving it "
            "transparent. A JPG is always white."
        )
        image_layout.addWidget(self.white_bg_checkbox)

        legend_row = QHBoxLayout()
        self._legend_label = QLabel("Legend location:")
        legend_row.addWidget(self._legend_label)
        self.legend_placement_combo = QComboBox()
        self.legend_placement_combo.addItem("Inside plot", "inside")
        self.legend_placement_combo.addItem("Outside plot", "outside")
        placement, position = normalize_legend_location(
            histogram._legend_placement, histogram._legend_position
        )
        self.legend_placement_combo.setCurrentIndex(
            self.legend_placement_combo.findData(placement)
        )
        legend_row.addWidget(self.legend_placement_combo)
        self.legend_position_combo = QComboBox()
        self._fill_legend_positions(position)
        legend_row.addWidget(self.legend_position_combo)
        legend_row.addStretch()
        image_layout.addLayout(legend_row)
        self._has_legend = histogram.has_legend()
        if not self._has_legend:
            no_legend = (
                "The histogram shows no legend. Turn on Show legend in the "
                "Histogram Settings; it is drawn in the Individual layers and "
                "Grouped display modes, or when several quantities are "
                "merged."
            )
            for widget in (
                self._legend_label,
                self.legend_placement_combo,
                self.legend_position_combo,
            ):
                widget.setEnabled(False)
                widget.setToolTip(no_legend)
        layout.addWidget(self._image_options)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFixedSize(*self.PREVIEW_SIZE)
        self.preview_label.setStyleSheet("background-color: #d9d9d9;")
        layout.addWidget(self.preview_label, 0, Qt.AlignCenter)
        self.preview_note = QLabel()
        self.preview_note.setWordWrap(True)
        self.preview_note.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(self.preview_note)

        buttons = QHBoxLayout()
        self.save_button = QPushButton("Save…")
        self.save_button.setDefault(True)
        cancel_button = QPushButton("Cancel")
        self.save_button.clicked.connect(self.accept)
        cancel_button.clicked.connect(self.reject)
        buttons.addStretch()
        buttons.addWidget(self.save_button)
        buttons.addWidget(cancel_button)
        layout.addLayout(buttons)

        self._apply_options(options)

        self._unit = self.unit_combo.currentText()
        self.format_combo.currentIndexChanged.connect(self._refresh)
        self.aspect_combo.currentIndexChanged.connect(self._refresh)
        self.width_spin.valueChanged.connect(self._refresh)
        self.height_spin.valueChanged.connect(self._refresh)
        self.dpi_spin.valueChanged.connect(self._refresh)
        self.text_size_spin.valueChanged.connect(self._refresh)
        self.tick_size_spin.valueChanged.connect(self._refresh)
        self.white_bg_checkbox.toggled.connect(self._refresh)
        self.legend_position_combo.currentIndexChanged.connect(self._refresh)
        self.legend_placement_combo.currentIndexChanged.connect(
            self._on_legend_placement_changed
        )
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        self._refresh()

    def _make_font_spinbox(self, value: float, tooltip: str):
        """Return a spinbox for a text size in points, committed on Enter."""
        spin = QDoubleSpinBox()
        spin.setRange(self.MIN_FONT_SIZE, self.MAX_FONT_SIZE)
        spin.setDecimals(1)
        spin.setSingleStep(0.5)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        spin.setToolTip(tooltip)
        return spin

    def _fill_legend_positions(self, selected: str = None) -> None:
        """List the positions of the chosen placement, keeping *selected*."""
        placement = self.legend_placement_combo.currentData()
        if selected is None:
            selected = self.legend_position_combo.currentData()
        self.legend_position_combo.clear()
        for label, key in LEGEND_POSITIONS[placement]:
            self.legend_position_combo.addItem(label, key)
        index = self.legend_position_combo.findData(selected)
        self.legend_position_combo.setCurrentIndex(max(index, 0))

    def _on_legend_placement_changed(self, _index: int) -> None:
        """Offer the positions of the new placement, then refresh."""
        self.legend_position_combo.blockSignals(True)
        self._fill_legend_positions()
        self.legend_position_combo.blockSignals(False)
        self._refresh()

    def _configure_size_spinboxes(self, unit: str) -> None:
        """Set the range and precision of the size boxes for *unit*."""
        minimum, maximum, decimals, step, _default = self._SIZE_SPEC[unit]
        for spin in (self.width_spin, self.height_spin):
            spin.blockSignals(True)
            spin.setDecimals(decimals)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.blockSignals(False)

    def _apply_options(self, options: dict) -> None:
        """Set the controls from *options*, ignoring anything invalid."""
        self.format_combo.setCurrentIndex(
            max(self.format_combo.findData(options.get("format")), 0)
        )
        for combo, key in (
            (self.aspect_combo, "aspect"),
            (self.unit_combo, "unit"),
        ):
            index = combo.findText(options.get(key, ""), Qt.MatchExactly)
            combo.setCurrentIndex(max(index, 0))
        unit = self.unit_combo.currentText()
        self._configure_size_spinboxes(unit)
        default_width = self._SIZE_SPEC[unit][4]
        self.width_spin.setValue(
            _number_or(options.get("width"), default_width)
        )
        self.height_spin.setValue(
            _number_or(options.get("height"), self.width_spin.value() / 2)
        )
        self.dpi_spin.setValue(int(_number_or(options.get("dpi"), 300)))
        for spin, key in (
            (self.text_size_spin, "text_size"),
            (self.tick_size_spin, "tick_size"),
        ):
            spin.setValue(_number_or(options.get(key), spin.value()))

    def export_format(self) -> str:
        """Return the chosen format: ``png``, ``svg``, ``jpg`` or ``csv``."""
        return self.format_combo.currentData()

    def dpi(self) -> int:
        """Return the chosen resolution, in dots per inch."""
        return self.dpi_spin.value()

    def _inches_per_unit(self, unit: str = None) -> float:
        """Return how many inches one *unit* of size is (at the current DPI)."""
        unit = unit or self.unit_combo.currentText()
        if unit == "px":
            return 1 / self.dpi()
        return self._INCHES_PER_UNIT[unit]

    def _aspect_ratio(self):
        """Return width / height, or ``"custom"`` when the height is free."""
        ratio = self.aspect_combo.currentData()
        if ratio is None:
            width, height = self._histogram.fig.get_size_inches()
            return width / max(height, 1e-6)
        return ratio

    def size_inches(self) -> tuple:
        """Return the ``(width, height)`` of the export, in inches."""
        inches = self._inches_per_unit()
        width = self.width_spin.value() * inches
        ratio = self._aspect_ratio()
        if ratio == "custom":
            return width, self.height_spin.value() * inches
        return width, width / ratio

    def size_pixels(self) -> tuple:
        """Return the ``(width, height)`` of the export, in pixels."""
        width, height = self.size_inches()
        return round(width * self.dpi()), round(height * self.dpi())

    def is_opaque(self) -> bool:
        """Whether the background is filled: white chosen, or a JPG."""
        return self.white_bg_checkbox.isChecked() or self.export_format() == (
            "jpg"
        )

    def style(self) -> dict:
        """Return the export-only appearance chosen in the dialog."""
        return {
            "white_background": self.white_bg_checkbox.isChecked(),
            "text_size": self.text_size_spin.value(),
            "tick_size": self.tick_size_spin.value(),
            "legend_location": (
                self.legend_placement_combo.currentData(),
                self.legend_position_combo.currentData(),
            ),
        }

    def options(self) -> dict:
        """Return the choices worth keeping for the next export.

        The background and legend location are not among them: they start
        from the histogram's own settings every time.
        """
        return {
            "format": self.export_format(),
            "aspect": self.aspect_combo.currentText(),
            "unit": self.unit_combo.currentText(),
            "width": self.width_spin.value(),
            "height": self.height_spin.value(),
            "dpi": self.dpi(),
            "text_size": self.text_size_spin.value(),
            "tick_size": self.tick_size_spin.value(),
        }

    def _on_unit_changed(self, _index: int) -> None:
        """Keep the physical size when the unit changes, then refresh."""
        old_inches = self._inches_per_unit(self._unit)
        self._unit = self.unit_combo.currentText()
        scale = old_inches / self._inches_per_unit(self._unit)
        widths = (self.width_spin.value(), self.height_spin.value())
        self._configure_size_spinboxes(self._unit)
        for spin, value in zip(
            (self.width_spin, self.height_spin), widths, strict=True
        ):
            spin.blockSignals(True)
            spin.setValue(value * scale)
            spin.blockSignals(False)
        self._refresh()

    def _refresh(self, *_args) -> None:
        """Bring the controls, size label and preview up to date."""
        is_image = self.export_format() != "csv"
        self._image_options.setVisible(is_image)
        self.preview_label.setVisible(is_image)
        if not is_image:
            self.preview_note.setText(
                "The bin centers and counts are saved as a table; there is "
                "no image to size."
            )
            self.save_button.setEnabled(True)
            return

        custom = self.aspect_combo.currentData() == "custom"
        self.height_spin.setEnabled(custom)
        if not custom:
            width, height = self.size_inches()
            self.height_spin.blockSignals(True)
            self.height_spin.setValue(height / self._inches_per_unit())
            self.height_spin.blockSignals(False)

        width_px, height_px = self.size_pixels()
        too_large = width_px * height_px > self.MAX_PIXELS
        if too_large:
            self.size_label.setText(
                f"{width_px} × {height_px} px is too large: reduce the size "
                "or the DPI."
            )
        elif self.export_format() == "svg":
            width_in, height_in = self.size_inches()
            self.size_label.setText(
                f"{width_in * 2.54:.1f} × {height_in * 2.54:.1f} cm "
                "(vector graphics)"
            )
        else:
            self.size_label.setText(f"{width_px} × {height_px} px")
        self.save_button.setEnabled(not too_large)
        self._update_preview()

    def _update_preview(self) -> None:
        """Draw the histogram at the export size, scaled to fit the preview."""
        width_in, height_in = self.size_inches()
        max_width, max_height = self.PREVIEW_SIZE
        preview_dpi = max(
            min(max_width / width_in, max_height / height_in),
            self.MIN_PREVIEW_DPI,
        )
        buffer = io.BytesIO()
        self._histogram._export_figure(
            buffer,
            "png",
            width_in,
            height_in,
            preview_dpi,
            opaque=self.is_opaque(),
            style=self.style(),
        )
        pixmap = QPixmap()
        pixmap.loadFromData(buffer.getvalue())
        if pixmap.width() > max_width or pixmap.height() > max_height:
            pixmap = pixmap.scaled(
                max_width,
                max_height,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        self.preview_label.setPixmap(pixmap)


def _number_or(value, default: float) -> float:
    """Return *value* as a float when it is a usable number, else *default*."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def finite_bounds(arrays):
    """Return the ``(low, high)`` finite values of some arrays.

    Parameters
    ----------
    arrays : iterable of array-like
        Arrays of any shape, taken together.

    Returns
    -------
    tuple of float or None
        ``None`` when no array holds a finite value.
    """
    extremes = []
    for array in arrays:
        values = np.asarray(array)
        values = values[np.isfinite(values)]
        if values.size:
            extremes.append((float(values.min()), float(values.max())))
    if not extremes:
        return None
    lows, highs = zip(*extremes, strict=True)
    return min(lows), max(highs)


def draws_histogram_once(method):
    """Redraw a tab's histogram at most once during a call of *method*.

    Decorates the methods of the analysis tabs that change several things
    about their ``histogram_widget``; see
    :meth:`HistogramWidget.deferred_update`.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        histogram_widget = getattr(self, 'histogram_widget', None)
        if histogram_widget is None:
            return method(self, *args, **kwargs)
        with histogram_widget.deferred_update():
            return method(self, *args, **kwargs)

    return wrapper


class HistogramWidget(QWidget):
    """Reusable 1D histogram widget with colormap-synced colored bars.

    This widget wraps a Matplotlib figure that renders a 1D histogram
    with bars colored according to a given colormap and contrast limits.
    It is designed to be embedded in any tab that needs to display a
    histogram of scalar data (e.g. lifetime, concentration, FRET efficiency).

    When ``range_slider_enabled`` is ``True`` the widget also displays a
    range slider together with min / max line-edits that allow the user
    to clip the displayed / stored data.  The ``rangeChanged`` signal is
    emitted whenever the effective range changes (min, max as floats).

    Parameters
    ----------
    xlabel : str, optional
        Label for the x-axis, by default ``"Value"``.
    ylabel : str, optional
        Label for the y-axis, by default ``"Pixel count"``.
    bins : int, optional
        Number of histogram bins, by default 150. Changed at runtime from
        the settings dialog or :meth:`set_bins`.
    default_colormap_name : str, optional
        Name of the Matplotlib colormap to use as fallback when no explicit
        colormap colors are provided, by default ``"plasma"``.
    canvas_height : int, optional
        Minimum pixel height of the canvas, by default 220. The canvas grows
        beyond this to fill the available vertical space.
    range_slider_enabled : bool, optional
        If ``True``, show a range slider with min / max edits above the
        histogram plot, by default ``False``.
    range_label_prefix : str, optional
        Prefix for the range label, e.g. ``"Lifetime range (ns)"``.
        Only used when ``range_slider_enabled`` is ``True``.
    range_factor : int, optional
        Multiplicative factor to convert float range values to integer
        slider positions, by default 1000.
    exclude_nonpositive : bool, optional
        If ``True``, values ``<= 0`` are removed before histogramming.
        If ``False`` (default), only NaN/Inf values are removed.
    normalize : bool, optional
        If ``True``, every curve is divided by its own maximum so
        distributions with different pixel counts share one y scale.
        Toggled at runtime from the settings dialog, by default ``False``.
    viewer : napari.Viewer, optional
        Napari viewer instance used to look up layer metadata for restoring
        group assignments across analyses.  When provided, grouped-mode
        settings are automatically populated from and persisted to each
        layer's ``metadata['group']`` entry.
    parent : QWidget, optional
        Parent widget.
    """

    DEFAULT_LABEL_FONTSIZE = 6
    DEFAULT_TICK_FONTSIZE = 7
    DEFAULT_LEGEND_FONTSIZE = 5

    rangeChanged = Signal(float, float)
    """Signal emitted with (min, max) values whenever the effective range changes."""

    dataChanged = Signal()
    """Signal emitted whenever the underlying data or display settings change."""

    def __init__(
        self,
        xlabel: str = "Value",
        ylabel: str = "Pixel count",
        bins: int = 150,
        default_colormap_name: str = "plasma",
        canvas_height: int = 180,
        range_slider_enabled: bool = False,
        range_label_prefix: str = "Range",
        range_factor: int = 1000,
        exclude_nonpositive: bool = False,
        normalize: bool = False,
        viewer=None,
        parent: QWidget = None,
    ):
        """Build the histogram canvas, optional range slider and controls."""
        super().__init__(parent)
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.bins = bins
        self.default_colormap_name = default_colormap_name
        self._exclude_nonpositive = exclude_nonpositive
        self._viewer = viewer

        # Histogram state
        self.counts = None
        self.bin_edges = None
        self.bin_centers = None

        # Multi-layer state
        self._datasets = {}  # {label: valid_1d_array}
        # {label: source image layer name}; grouping is stored on the source
        # layer so every tab and the plot settings share one set of groups.
        self._dataset_sources = {}
        # {dataset label or source layer: pixels it was drawn from}; see
        # :meth:`set_dataset_totals`.
        self._dataset_totals = {}
        # {series name or None: "in 0.2 - 0.8"}; see :meth:`set_series_ranges`.
        self._series_ranges = {}
        # {label: series name} plus optional per-series colors. A series is a
        # family of datasets that may be pooled together in Merged mode (e.g.
        # every layer analysed for one component); datasets of different
        # series are never merged into a single curve.
        self._dataset_series = {}
        self._series_colors = {}
        self._series_colormaps = {}
        # How the per-series curves are coloured: in each series' own layer
        # colormap, or in one solid colour each. Mirrored colormaps (the two
        # components of a Linear Projection) read as noise, so a tab can ask
        # for solid by default; an explicit choice in the dialog wins.
        self._series_style = "colormap"
        self._series_style_explicit = False
        self._series_color_overrides = {}
        self._counts_per_dataset = {}  # {label: counts on common bins}
        self._previous_dataset_count = (
            0  # Track transitions for auto-enabling SD
        )

        # The datasets exactly as the analysis tab handed them over, kept so
        # the per-mask-label split can be re-applied when the user toggles it
        # without the tab having to feed the data again.
        self._input_datasets = {}
        self._input_single = False
        # Mask-label split: whether it is on, {split label: (source dataset,
        # mask label value)} for what is currently drawn, and the colour
        # napari paints each of those labels with.
        self._split_by_mask_labels = False
        self._split_labels = {}
        self._mask_label_colors = {}

        # Colormap state (set externally)
        self.colormap_colors = None  # Nx4 array of RGBA colors
        self.contrast_limits = None  # [vmin, vmax]
        self.gamma = 1.0  # power-law gamma applied to the colormap

        # Raw pooled data (for central tendency computation)
        self._raw_valid_data = None

        # Draws and ``dataChanged`` signals held back by
        # :meth:`deferred_update` until its block ends.
        self._update_depth = 0
        self._render_due = False
        self._data_changed_due = False

        # Full (un-sliced) per-layer arrays plus the time-lapse frame context
        # they were sliced with. Set by the analysis tabs via
        # :meth:`set_frame_source`; used only to export per-timepoint
        # statistics, never to render.
        self._frame_context = None
        self._frame_source_datasets = {}
        # Lazily computed split of the above; see :meth:`frame_source_datasets`.
        self._frame_source_split = None

        # Display settings
        self._display_mode = (
            "Merged"  # "Merged", "Individual layers", "Grouped"
        )
        self._show_sd = False
        self._normalize = normalize
        # {source layer name: group_int}; a layer's group applies to every
        # dataset derived from it (see :meth:`set_dataset_sources`).
        self._group_assignments = {}
        self._group_names = {}  # {group_id: str}
        self._central_tendency = "None"
        self._show_legend = True
        self._legend_placement = "inside"
        self._legend_position = default_legend_position("inside")
        self._label_fontsize = self.DEFAULT_LABEL_FONTSIZE
        self._tick_fontsize = self.DEFAULT_TICK_FONTSIZE
        self._legend_fontsize = self.DEFAULT_LEGEND_FONTSIZE
        self._layer_colors = {}  # {label: (r,g,b)}
        self._group_colors = {}  # {group_id: (r,g,b)}
        self._white_background = False
        self._smooth_curves = True
        self._fill_area = True
        self._fill_alpha = 0.5
        self._log_scale = False
        self._export_options = None

        # Range slider state
        self._range_slider_enabled = range_slider_enabled
        self._range_label_prefix = range_label_prefix
        self.range_factor = range_factor
        self._slider_being_dragged = False

        # Build UI
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Optional range slider section: label, min/max edits and the range
        # slider all share a single row.
        if self._range_slider_enabled:
            range_row = QHBoxLayout()

            self.range_label = QLabel(f"{self._range_label_prefix}:")
            range_row.addWidget(self.range_label)

            self.range_min_edit = QLineEdit("0.0")
            self.range_max_edit = QLineEdit("100.0")
            self.range_min_edit.setValidator(QDoubleValidator())
            self.range_max_edit.setValidator(QDoubleValidator())
            self.range_min_edit.setMaximumWidth(60)
            self.range_max_edit.setMaximumWidth(60)
            range_row.addWidget(QLabel("Min:"))
            range_row.addWidget(self.range_min_edit)
            range_row.addWidget(QLabel("Max:"))
            range_row.addWidget(self.range_max_edit)

            self.range_slider = QRangeSlider(Qt.Orientation.Horizontal)
            self.range_slider.setRange(0, 100)
            self.range_slider.setValue((0, 100))
            self.range_slider.setBarMovesAllHandles(False)

            self.range_slider.valueChanged.connect(self._on_range_label_update)
            self.range_slider.sliderPressed.connect(self._on_slider_pressed)
            self.range_slider.sliderReleased.connect(self._on_slider_released)
            range_row.addWidget(self.range_slider, 1)

            layout.addLayout(range_row)

            self.range_min_edit.editingFinished.connect(
                self._on_range_min_edit
            )
            self.range_max_edit.editingFinished.connect(
                self._on_range_max_edit
            )

        # Matplotlib canvas
        self.fig = Figure(figsize=(8, 4), constrained_layout=True)
        self.ax = self.fig.add_subplot(111)
        self._style_axes()
        # Whether the axes hold nothing but styling, so clearing them again
        # (as every tab does when it resets) can skip ``ax.clear()``.
        self._axes_blank = True

        canvas = FigureCanvas(self.fig)
        # Let the canvas grow with the window instead of staying a fixed
        # height; ``canvas_height`` becomes a lower bound so it never collapses.
        canvas.setMinimumHeight(canvas_height)
        canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(canvas, 1)

        # Settings and export controls in one row
        controls_layout = QHBoxLayout()

        self._settings_button = QPushButton("Histogram Settings…")
        self._settings_button.setMaximumWidth(150)
        self._settings_button.clicked.connect(self._open_settings_dialog)
        controls_layout.addWidget(self._settings_button)

        controls_layout.addStretch()

        self.save_button = QPushButton("Save Histogram…")
        self.save_button.setMinimumWidth(180)
        self.save_button.clicked.connect(self._open_export_dialog)
        controls_layout.addWidget(self.save_button)

        layout.addLayout(controls_layout)

        # Buttons are disabled until data is loaded
        self._settings_button.setEnabled(False)
        self.save_button.setEnabled(False)

    @contextlib.contextmanager
    def deferred_update(self):
        """Draw and announce the changes made in a block once, at its end.

        Every method that changes the data or the display redraws the
        histogram, and every change of the data makes the statistics dock
        recompute its tables. An analysis tab making several such changes in
        a row only needs the last of those results. Blocks may be nested; the
        outermost one does the update.
        """
        self._update_depth += 1
        try:
            yield
        finally:
            self._update_depth -= 1
            if self._update_depth == 0:
                if self._render_due:
                    self._render()
                if self._data_changed_due:
                    self._emit_data_changed()

    def _emit_data_changed(self) -> None:
        """Emit ``dataChanged``, or note it down in a deferred update."""
        self._data_changed_due = self._update_depth > 0
        if not self._data_changed_due:
            self.dataChanged.emit()

    def _filter_valid_values(self, data: np.ndarray) -> np.ndarray:
        """Return finite values, optionally excluding non-positive entries."""
        flat = np.asarray(data, dtype=float).ravel()
        valid = flat[np.isfinite(flat)]
        if self._exclude_nonpositive:
            valid = valid[valid > 0]
        return valid

    def set_range(
        self,
        min_val: float,
        max_val: float,
        *,
        slider_min: float = None,
        slider_max: float = None,
    ) -> None:
        """Programmatically set the range slider position.

        Parameters
        ----------
        min_val : float
            Minimum value.
        max_val : float
            Maximum value.
        slider_min : float, optional
            If given, update the slider's minimum to
            ``int(slider_min * range_factor)``.
        slider_max : float, optional
            If given, also update the slider's maximum to
            ``int(slider_max * range_factor)``.
        """
        if not self._range_slider_enabled:
            return
        slider_min_i = self.range_slider.minimum()
        slider_max_i = self.range_slider.maximum()

        if slider_min is not None:
            slider_min_i = int(slider_min * self.range_factor)
        if slider_max is not None:
            slider_max_i = int(slider_max * self.range_factor)

        if slider_max_i <= slider_min_i:
            slider_max_i = slider_min_i + 1

        if slider_min is not None or slider_max is not None:
            self.range_slider.setRange(slider_min_i, slider_max_i)

        slider_min_i = self.range_slider.minimum()
        slider_max_i = self.range_slider.maximum()

        min_s = int(min_val * self.range_factor)
        max_s = int(max_val * self.range_factor)
        min_s = max(slider_min_i, min(min_s, slider_max_i))
        max_s = max(slider_min_i, min(max_s, slider_max_i))
        if max_s <= min_s:
            max_s = min(slider_max_i, min_s + 1)
            if max_s <= min_s:
                min_s = max(slider_min_i, max_s - 1)

        self.range_slider.setValue((min_s, max_s))
        min_out = min_s / self.range_factor
        max_out = max_s / self.range_factor
        self.range_min_edit.setText(f"{min_out:.2f}")
        self.range_max_edit.setText(f"{max_out:.2f}")

    def get_range(self) -> tuple:
        """Return ``(min_float, max_float)`` from the slider."""
        if not self._range_slider_enabled:
            return (0.0, 0.0)
        lo, hi = self.range_slider.value()
        return lo / self.range_factor, hi / self.range_factor

    def _on_range_label_update(self, value):
        """Update edits while dragging (no heavy work)."""
        lo, hi = value
        lo_f = lo / self.range_factor
        hi_f = hi / self.range_factor
        self.range_min_edit.setText(f"{lo_f:.2f}")
        self.range_max_edit.setText(f"{hi_f:.2f}")

    def _on_slider_pressed(self):
        """Flag the range slider as being dragged, suppressing range updates."""
        self._slider_being_dragged = True

    def _on_slider_released(self):
        """Clear the dragging flag and emit the range settled on."""
        self._slider_being_dragged = False
        lo, hi = self.range_slider.value()
        self.rangeChanged.emit(lo / self.range_factor, hi / self.range_factor)

    def _on_range_min_edit(self):
        """Apply the typed minimum to the slider, keeping it below the maximum."""
        if not self._range_slider_enabled:
            return
        try:
            lo = float(self.range_min_edit.text())
            hi = float(self.range_max_edit.text())
        except ValueError:
            return
        if lo >= hi:
            hi = lo + 0.01

        slider_min_i = self.range_slider.minimum()
        slider_max_i = self.range_slider.maximum()
        lo_s = int(lo * self.range_factor)
        hi_s = int(hi * self.range_factor)
        lo_s = max(slider_min_i, min(lo_s, slider_max_i))
        hi_s = max(slider_min_i, min(hi_s, slider_max_i))
        if hi_s <= lo_s:
            hi_s = min(slider_max_i, lo_s + 1)
            if hi_s <= lo_s:
                lo_s = max(slider_min_i, hi_s - 1)

        self.range_slider.setValue((lo_s, hi_s))
        lo_out, hi_out = self.get_range()
        self.rangeChanged.emit(lo_out, hi_out)

    def _on_range_max_edit(self):
        """Apply the typed maximum to the slider, keeping it above the minimum."""
        if not self._range_slider_enabled:
            return
        try:
            lo = float(self.range_min_edit.text())
            hi = float(self.range_max_edit.text())
        except ValueError:
            return
        if hi <= lo:
            lo = hi - 0.01 if hi > 0.01 else 0.0

        slider_min_i = self.range_slider.minimum()
        slider_max_i = self.range_slider.maximum()
        lo_s = int(lo * self.range_factor)
        hi_s = int(hi * self.range_factor)
        lo_s = max(slider_min_i, min(lo_s, slider_max_i))
        hi_s = max(slider_min_i, min(hi_s, slider_max_i))
        if hi_s <= lo_s:
            lo_s = max(slider_min_i, hi_s - 1)

        self.range_slider.setValue((lo_s, hi_s))
        lo_out, hi_out = self.get_range()
        self.rangeChanged.emit(lo_out, hi_out)

    def _open_export_dialog(self):
        """Ask how to export the histogram, then save it.

        The dialog picks the format (PNG, SVG, JPG or CSV) and, for images,
        the aspect ratio, size and DPI, with a preview of the result.
        """
        dlg = HistogramExportDialog(
            self, options=self._export_options, parent=self
        )
        if dlg.exec() != QDialog.Accepted:
            return
        self._export_options = dlg.options()
        fmt = dlg.export_format()
        if fmt == "csv":
            self._save_histogram_csv()
        else:
            width_in, height_in = dlg.size_inches()
            self._save_histogram_image(
                fmt, width_in, height_in, dlg.dpi(), style=dlg.style()
            )

    _IMAGE_SUFFIXES = {
        "png": (".png",),
        "svg": (".svg",),
        "jpg": (".jpg", ".jpeg"),
    }

    def _save_histogram_image(
        self,
        fmt: str,
        width_in: float,
        height_in: float,
        dpi: int,
        style: dict = None,
    ) -> None:
        """Ask for a file and save the histogram as a PNG, SVG or JPG image.

        Parameters
        ----------
        fmt : {"png", "svg", "jpg"}
            Image format.
        width_in, height_in : float
            Size of the exported figure, in inches.
        dpi : int
            Resolution of raster output (and of the rasterised parts of an
            SVG).
        style : dict, optional
            Export-only appearance, see :meth:`_export_style`.
        """
        label = fmt.upper()
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            f"Save Histogram as {label}",
            "",
            f"{label} Files (*.{fmt})",
        )
        if not file_path:
            return

        suffixes = self._IMAGE_SUFFIXES[fmt]
        if not file_path.lower().endswith(suffixes):
            file_path += suffixes[0]

        self._export_figure(
            file_path, fmt, width_in, height_in, dpi, style=style
        )

    def has_legend(self) -> bool:
        """Whether a legend is currently drawn, inside or outside the plot."""
        return self.ax.get_legend() is not None or bool(self.fig.legends)

    def _export_is_opaque(self, fmt: str) -> bool:
        """Whether the exported background is filled rather than transparent.

        It follows the *White background* setting, except for JPG, which has
        no transparency.
        """
        return self._white_background or fmt == "jpg"

    @contextlib.contextmanager
    def _export_style(self, style: dict = None):
        """Draw with an export-only appearance, then put the plot back.

        Parameters
        ----------
        style : dict, optional
            Any of ``white_background`` (bool), ``text_size`` (pt, axis
            labels and legend), ``tick_size`` (pt, tick labels) and
            ``legend_location`` (``(placement, position)``). The legend is
            one point smaller than ``text_size``. Missing keys
            keep the on-screen setting.
        """
        style = style or {}
        keys = (
            "_white_background",
            "_label_fontsize",
            "_tick_fontsize",
            "_legend_fontsize",
            "_legend_placement",
            "_legend_position",
        )
        saved = {key: getattr(self, key) for key in keys}
        if "white_background" in style:
            self._white_background = bool(style["white_background"])
        if "text_size" in style:
            self._label_fontsize = style["text_size"]
            # The legend keeps its usual place below the axis labels in size.
            self._legend_fontsize = max(
                style["text_size"]
                - (self.DEFAULT_LABEL_FONTSIZE - self.DEFAULT_LEGEND_FONTSIZE),
                1,
            )
        if "tick_size" in style:
            self._tick_fontsize = style["tick_size"]
        if "legend_location" in style:
            self._legend_placement, self._legend_position = (
                normalize_legend_location(*style["legend_location"])
            )
        changed = any(getattr(self, key) != saved[key] for key in keys)
        try:
            if changed:
                self._render()
            yield
        finally:
            for key, value in saved.items():
                setattr(self, key, value)
            if changed:
                self._render()

    def _export_figure(
        self,
        target,
        fmt: str,
        width_in: float,
        height_in: float,
        dpi: int,
        opaque: bool = None,
        style: dict = None,
    ) -> None:
        """Draw the histogram at export size and save it to *target*.

        The figure is restyled for export and resized to ``width_in`` by
        ``height_in`` inches, then put back as it was, so the on-screen plot
        is untouched. Constrained layout refits the axes to the new size, so
        labels and legend stay inside the image. Raster images are sized to
        a whole number of pixels, since matplotlib truncates a fractional
        one.

        Parameters
        ----------
        target : str or file-like
            Path or binary buffer to write to.
        fmt : {"png", "svg", "jpg"}
            Image format.
        width_in, height_in : float
            Size of the exported figure, in inches.
        dpi : int
            Resolution of raster output.
        opaque : bool, optional
            Force a filled (``True``) or transparent (``False``) background;
            by default see :meth:`_export_is_opaque`.
        style : dict, optional
            Export-only appearance, see :meth:`_export_style`.
        """
        if fmt != "svg":
            # A quarter pixel of slack survives both truncation and rounding.
            width_in = (round(width_in * dpi) + 0.25) / dpi
            height_in = (round(height_in * dpi) + 0.25) / dpi
        original_size = self.fig.get_size_inches().copy()
        with self._export_style(style):
            if opaque is None:
                opaque = self._export_is_opaque(fmt)
            self._style_axes(export_mode=True)
            if opaque:
                # ``_style_axes`` leaves the figure patch transparent unless
                # the white background is on.
                self.fig.patch.set_facecolor('white')
                self.fig.patch.set_alpha(1)
            self.fig.set_size_inches(width_in, height_in, forward=False)
            try:
                self.fig.savefig(
                    target,
                    format="jpeg" if fmt == "jpg" else fmt,
                    dpi=dpi,
                    transparent=not opaque,
                    facecolor='white' if opaque else 'none',
                    **(
                        {"pil_kwargs": {"quality": 95}} if fmt == "jpg" else {}
                    ),
                )
            finally:
                self.fig.set_size_inches(*original_size, forward=False)
                self._style_axes(export_mode=False)
                self.fig.canvas.draw_idle()

    def _save_histogram_csv(self):
        """Save the histogram data as a CSV file.

        With *Normalize to maximum* enabled the exported curves are scaled
        the way they are drawn — each one divided by its own peak — and the
        column headers say so. The scaling is computed from the raw binned
        counts written here, not from the smoothed display curve, so the
        exported peak is 1 by construction.
        """
        if self.counts is None or self.bin_centers is None:
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Histogram as CSV",
            "",
            "CSV Files (*.csv)",
        )

        if not file_path:
            return

        if not file_path.endswith('.csv'):
            file_path += '.csv'

        import csv

        try:
            with open(file_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                n_datasets = len(self._counts_per_dataset)
                prefix = 'Normalized ' if self._normalize else ''

                if self._display_mode == "Individual layers":
                    # Export individual counts per dataset aligned on the same bins
                    header = ['Bin Center'] + [
                        f"{prefix}{label}"
                        for label in self._counts_per_dataset
                    ]
                    writer.writerow(header)
                    scaled = {
                        label: counts * self._display_scale(counts)
                        for label, counts in self._counts_per_dataset.items()
                    }
                    for i in range(len(self.bin_centers)):
                        row = [self.bin_centers[i]]
                        for label in scaled:
                            row.append(scaled[label][i])
                        writer.writerow(row)

                elif self._display_mode == "Grouped":
                    # Export grouped means and stdevs, one column pair per
                    # group and series exactly as they are drawn. Layers left
                    # out of every group are excluded rather than folded into
                    # the first group.
                    curves, _unassigned = self._grouped_series_curves(
                        self._counts_per_dataset
                    )
                    series_order = list(
                        self._series_members(self._counts_per_dataset)
                    )
                    multiple_series = len(series_order) > 1

                    header = ['Bin Center']
                    group_stats = []

                    for group_id, series_name, members in curves:
                        curve_label = self._grouped_curve_label(
                            group_id, series_name, multiple_series
                        )
                        header.append(f"{curve_label} {prefix}Mean")
                        if len(members) > 1:
                            header.append(f"{curve_label} {prefix}Std")

                        all_counts = np.array(
                            [c for _, c in members], dtype=float
                        )
                        mean_c = np.mean(all_counts, axis=0)
                        std_c = (
                            np.std(all_counts, axis=0, ddof=1)
                            if len(members) > 1
                            else None
                        )
                        scale = self._display_scale(mean_c)
                        mean_c = mean_c * scale
                        if std_c is not None:
                            std_c = std_c * scale
                        group_stats.append((mean_c, std_c))

                    writer.writerow(header)

                    for i in range(len(self.bin_centers)):
                        row = [self.bin_centers[i]]
                        for mean_c, std_c in group_stats:
                            row.append(mean_c[i])
                            if std_c is not None:
                                row.append(std_c[i])
                        writer.writerow(row)

                else:
                    # Merged mode
                    series = self._series_members(self._counts_per_dataset)
                    if len(series) > 1:
                        # One merged curve per series: pool layers, not series.
                        header = ['Bin Center']
                        series_stats = {}
                        for name, members in series.items():
                            header.append(f"{name} {prefix}Mean")
                            if len(members) > 1:
                                header.append(f"{name} {prefix}Std")
                            all_counts = np.array(
                                [c for _, c in members], dtype=float
                            )
                            mean_c = np.mean(all_counts, axis=0)
                            std_c = (
                                np.std(all_counts, axis=0, ddof=1)
                                if len(members) > 1
                                else None
                            )
                            scale = self._display_scale(mean_c)
                            mean_c = mean_c * scale
                            if std_c is not None:
                                std_c = std_c * scale
                            series_stats[name] = (mean_c, std_c)

                        writer.writerow(header)
                        for i in range(len(self.bin_centers)):
                            row = [self.bin_centers[i]]
                            for mean_c, std_c in series_stats.values():
                                row.append(mean_c[i])
                                if std_c is not None:
                                    row.append(std_c[i])
                            writer.writerow(row)
                    elif n_datasets > 1:
                        all_counts = np.array(
                            list(self._counts_per_dataset.values()),
                            dtype=float,
                        )
                        mean_counts = np.mean(all_counts, axis=0)
                        std_counts = np.std(all_counts, axis=0, ddof=1)
                        scale = self._display_scale(mean_counts)
                        mean_counts = mean_counts * scale
                        std_counts = std_counts * scale

                        writer.writerow(
                            [
                                'Bin Center',
                                f'{prefix}Mean Counts',
                                f'{prefix}Std Counts',
                            ]
                        )
                        for i in range(len(self.bin_centers)):
                            writer.writerow(
                                [
                                    self.bin_centers[i],
                                    mean_counts[i],
                                    std_counts[i],
                                ]
                            )
                    else:
                        counts = self.counts.astype(float)
                        counts = counts * self._display_scale(counts)
                        writer.writerow(['Bin Center', f'{prefix}Counts'])
                        for i in range(len(self.bin_centers)):
                            writer.writerow([self.bin_centers[i], counts[i]])
        except (OSError, csv.Error) as e:
            from napari.utils.notifications import show_error

            show_error(f"Error saving CSV: {str(e)}")

    def set_dataset_sources(self, sources: dict) -> None:
        """Record the source image layer each dataset was derived from.

        Grouping is a property of the acquisition, not of one analysis, so it
        is stored on the source layer rather than on the derived layer that
        happens to be plotted. Telling the histogram which layer each dataset
        came from is what lets the Components, FRET and Phasor Mapping
        histograms — and the grouped modes of the Plot Settings tab — all show
        the same groups.

        Parameters
        ----------
        sources : dict
            ``{dataset_label: source_layer_name}``. Labels left out fall back
            to being their own source.
        """
        self._dataset_sources = dict(sources or {})

    def set_dataset_totals(self, totals: dict) -> None:
        """Say how many pixels each dataset was drawn from.

        The statistics table reports how many pixels a row holds and what
        share of its layer that is. The count it holds is in the data; what
        it is a share *of* is not, because the pixels a filter removed are
        simply not there any more. A tab that filters its data records the
        unfiltered counts here so the share can be worked out.

        Parameters
        ----------
        totals : dict
            ``{dataset label or source layer name: pixel count}``. Keying by
            source layer is usually what is wanted: every quantity derived
            from one layer is a share of that same layer.
        """
        self._dataset_totals = dict(totals or {})

    def set_series_ranges(self, ranges: dict) -> None:
        """Say what range each quantity's pixels were counted over.

        The statistics table heads its pixel columns with it, so a count
        reads as "pixels in 0.2 - 0.8" rather than a bare number whose
        meaning depends on a filter the table does not show.

        Parameters
        ----------
        ranges : dict
            ``{series name or None: "in 0.2 - 0.8"}``. A quantity left out
            keeps a plain "Pixels" heading.
        """
        self._series_ranges = dict(ranges or {})

    def series_ranges(self) -> dict:
        """Return the ranges the pixel counts were taken over."""
        return dict(self._series_ranges)

    def dataset_total(self, label):
        """Return the reference pixel count for *label*, or ``None``.

        A label with no count of its own falls back to its source layer's,
        so a tab need only record one count per analysed layer.
        """
        if label in self._dataset_totals:
            return self._dataset_totals[label]
        return self._dataset_totals.get(self._source_for(label))

    def _pooled_total(self, labels):
        """Return the reference count of *labels* pooled, or ``None``.

        Each source is counted once -- two quantities derived from one layer
        share its pixels -- and a single unknown makes the whole sum
        unknown, since a partial denominator would overstate the share.
        """
        totals = {}
        for label in labels:
            total = self.dataset_total(label)
            if total is None:
                return None
            totals[self._source_for(label)] = total
        return sum(totals.values()) if totals else None

    def statistics_totals(self):
        """Return ``{dataset label: reference count}`` for the plain table."""
        return {
            label: total
            for label in self._datasets
            if (total := self.dataset_total(label)) is not None
        }

    def series_statistics_totals(self):
        """Return ``{row: {series: reference count}}`` for the wide table."""
        rows = {}
        for label in self._datasets:
            total = self.dataset_total(label)
            if total is None:
                continue
            rows.setdefault(self.statistics_row_name(label), {})[
                self._dataset_series.get(label)
            ] = total
        return rows

    def grouped_series_statistics_totals(self):
        """Return ``{group: {series: reference count}}`` for the wide table."""
        curves, _unassigned = self._grouped_series_curves(self._datasets)
        rows = {}
        for group_id, series_name, members in curves:
            total = self._pooled_total([label for label, _ in members])
            if total is None:
                continue
            label = self._group_names.get(group_id, f"Group {group_id}")
            rows.setdefault(label, {})[series_name] = total
        return rows

    def grouped_dataset_totals(self):
        """Return ``{curve label: reference count}``, one per drawn curve."""
        curves, _unassigned = self._grouped_series_curves(self._datasets)
        multiple_series = len(self._series_members(self._datasets)) > 1
        totals = {}
        for group_id, series_name, members in curves:
            total = self._pooled_total([label for label, _ in members])
            if total is None:
                continue
            totals[
                self._grouped_curve_label(
                    group_id, series_name, multiple_series
                )
            ] = total
        return totals

    def set_dataset_series(
        self, series: dict, colors: dict = None, colormaps: dict = None
    ) -> None:
        """Group datasets into series that Merged mode may pool together.

        Merging exists to average replicates, not to blend quantities that
        mean different things. When a tab plots more than one quantity at once
        — the Components tab drawing several component fractions, say — it
        names the series each dataset belongs to here, and Merged mode then
        draws one curve per series, each pooling only its own layers.

        Parameters
        ----------
        series : dict
            ``{dataset_label: series_name}``. Labels left out share a single
            unnamed series, which reproduces the plain merged curve.
        colors : dict, optional
            ``{series_name: color}`` used for the per-series curves. Any
            series without one falls back to the default color cycle.
        colormaps : dict, optional
            ``{series_name: (colormap_colors, contrast_limits, gamma)}``.
            A series with a colormap has its curve drawn as a gradient in
            that colormap — the one its own layers are displayed with —
            rather than in a flat color.
        """
        self._dataset_series = dict(series or {})
        self._series_colors = dict(colors or {})
        self._series_colormaps = dict(colormaps or {})

    def set_series_colormaps(self, colormaps: dict) -> None:
        """Update the per-series colormaps and re-draw.

        Separate from :meth:`set_dataset_series` so a tab can follow a layer
        whose colormap, contrast limits or gamma changed without recomputing
        any histogram.

        Parameters
        ----------
        colormaps : dict
            ``{series_name: (colormap_colors, contrast_limits, gamma)}``.
        """
        self._series_colormaps = dict(colormaps or {})
        if self.counts is not None:
            self._render()

    def _series_members(self, items: dict) -> dict:
        """Return ``{series_name: [(label, value)]}`` for *items*.

        Datasets with no series share the ``None`` key, so a widget that never
        calls :meth:`set_dataset_series` always sees exactly one series.
        """
        grouped = {}
        for label, value in items.items():
            grouped.setdefault(self._dataset_series.get(label), []).append(
                (label, value)
            )
        return grouped

    def set_default_series_style(self, style: str) -> None:
        """Set how per-series curves are coloured, unless the user chose.

        Tabs call this to propose the sensible default for what they are
        plotting — solid colours when the series' colormaps are reversals of
        one another and a gradient would only confuse. A choice made in the
        settings dialog is never overridden.

        Parameters
        ----------
        style : {"colormap", "solid"}
        """
        if self._series_style_explicit or style == self._series_style:
            return
        self._series_style = style
        if self.counts is not None:
            self._render()

    def _series_color(self, name, index):
        """Return the color for series *name*, falling back to the cycle.

        A colour picked in the settings dialog wins over the one the tab
        proposed, which in turn wins over the default cycle.
        """
        default_colors = plt.cm.tab10.colors
        if name in self._series_color_overrides:
            return self._series_color_overrides[name]
        return self._series_colors.get(
            name, default_colors[index % len(default_colors)][:3]
        )

    def clear_series_color_override(self, name) -> None:
        """Drop the colour picked in the settings dialog for series *name*.

        Tabs call this when the colour they propose for a series was just
        changed, so the latest choice is the one drawn. It does not redraw:
        the tab sends the new colours next, which does.
        """
        self._series_color_overrides.pop(name, None)

    def _series_names(self) -> list:
        """Return the series names currently drawn, in dataset order."""
        return [
            name
            for name in self._series_members(self._datasets)
            if name is not None
        ]

    def _series_cmap_and_norm(self, name):
        """Return ``(cmap, norm)`` for series *name*, or None if it has none."""
        entry = self._series_colormaps.get(name)
        if not entry:
            return None
        colors, contrast_limits, gamma = entry
        if colors is None or contrast_limits is None:
            return None
        vmin, vmax = float(contrast_limits[0]), float(contrast_limits[1])
        if vmax <= vmin:
            return None
        cmap = LinearSegmentedColormap.from_list("series_cmap", colors)
        gamma = gamma or 1.0
        norm = (
            PowerNorm(gamma, vmin=vmin, vmax=vmax)
            if gamma != 1.0
            else plt.Normalize(vmin=vmin, vmax=vmax)
        )
        return cmap, norm

    def _source_for(self, label: str) -> str:
        """Return the source layer name behind *label* (the label itself by
        default)."""
        return self._dataset_sources.get(label, label)

    def _group_source_names(self) -> list:
        """Return the layers that can be grouped, in dataset order.

        Grouping applies to the analysed layers behind the plot, so several
        curves derived from the same acquisition — one per component, say —
        contribute a single entry.
        """
        sources = []
        for label in self._datasets:
            source = self._source_for(label)
            if source not in sources:
                sources.append(source)
        return sources

    def _group_state_from_metadata(self, sources):
        """Return ``(assignments, names, colors)`` read from the source layers.

        Assignments come back keyed by source layer, the same key the Plot
        Settings dialogs use.
        """
        if self._viewer is None or not sources:
            return {}, {}, {}
        return build_groups_from_layer_metadata(self._viewer, sources)

    def _group_state_for_dialog(self, sources):
        """Return the group state to open the settings dialog with.

        The layer metadata wins, so a grouping made in another tab or in the
        Plot Settings tab shows up here. Layers the metadata says nothing
        about keep the group they have in this widget, matched by group name
        so the two sources of truth cannot end up with clashing ids.
        """
        meta_assignments, meta_names, meta_colors = (
            self._group_state_from_metadata(sources)
        )
        if not meta_assignments:
            return (
                dict(self._group_assignments),
                dict(self._group_names),
                dict(self._group_colors),
            )

        assignments = dict(meta_assignments)
        names = dict(meta_names)
        colors = dict(meta_colors)
        name_to_gid = {name: gid for gid, name in names.items()}

        for source in sources or []:
            if source in assignments:
                continue
            local_gid = self._group_assignments.get(source)
            if local_gid is None:
                continue
            group_name = self._group_names.get(local_gid, f"Group {local_gid}")
            gid = name_to_gid.get(group_name)
            if gid is None:
                gid = max(names, default=0) + 1
                names[gid] = group_name
                if local_gid in self._group_colors:
                    colors[gid] = self._group_colors[local_gid]
                name_to_gid[group_name] = gid
            assignments[source] = gid

        return assignments, names, colors

    def _save_groups_to_sources(self, sources) -> None:
        """Persist the current grouping onto the grouped layers themselves."""
        if self._viewer is None or not sources:
            return

        assignments = {
            source: self._group_assignments[source]
            for source in sources
            if source in self._group_assignments
        }
        save_groups_to_layer_metadata(
            self._viewer,
            list(sources),
            assignments,
            self._group_names,
            self._group_colors,
        )

    def _open_settings_dialog(self):
        """Open the histogram settings dialog."""
        layer_labels = list(self._datasets.keys()) if self._datasets else None
        # Offer every drawn curve its current colour, so a mask label starts
        # from the colour napari gives it rather than the default cycle.
        layer_colors = {
            label: self._dataset_color(label, index)
            for index, label in enumerate(layer_labels or [])
        }
        # Curves get their own colours, but groups are assigned to the layers
        # behind them: with several components on screen the group rows still
        # list the analysed layers, not one entry per component.
        group_labels = self._group_source_names()

        group_assignments, group_names, group_colors = (
            self._group_state_for_dialog(group_labels)
        )

        series_labels = self._series_names()
        series_colors = {
            name: self._series_color(name, index)
            for index, name in enumerate(series_labels)
        }

        dlg = HistogramSettingsDialog(
            display_mode=self._display_mode,
            show_sd=self._show_sd,
            normalize=self._normalize,
            central_tendency=self._central_tendency,
            show_legend=self._show_legend,
            legend_placement=self._legend_placement,
            legend_position=self._legend_position,
            split_mask_labels=self._split_by_mask_labels,
            split_mask_labels_available=self.mask_label_split_available(),
            layer_labels=layer_labels,
            group_labels=group_labels,
            series_labels=series_labels if len(series_labels) > 1 else None,
            series_colors=series_colors,
            series_style=self._series_style,
            group_assignments=group_assignments,
            layer_colors=layer_colors,
            group_colors=group_colors,
            group_names=group_names,
            log_scale=self._log_scale,
            bins=self.bins,
            parent=self,
        )
        dlg.white_bg_checkbox.setChecked(self._white_background)
        dlg.smooth_checkbox.setChecked(self._smooth_curves)
        dlg.fill_checkbox.setChecked(self._fill_area)
        dlg.fill_opacity_spinbox.setValue(int(round(self._fill_alpha * 100)))

        if dlg.exec() == QDialog.Accepted:
            split_changed = (
                dlg.split_labels_checkbox.isChecked()
                != self._split_by_mask_labels
            )
            bins_changed = dlg.bins_spinbox.value() != self.bins
            self._split_by_mask_labels = dlg.split_labels_checkbox.isChecked()
            self.bins = dlg.bins_spinbox.value()
            self._log_scale = dlg.log_scale_checkbox.isChecked()
            self._display_mode = dlg.mode_combo.currentText()
            self._show_sd = dlg.sd_checkbox.isChecked()
            self._normalize = dlg.normalize_checkbox.isChecked()
            self._central_tendency = dlg.central_tendency_combo.currentText()
            self._show_legend = dlg.legend_checkbox.isChecked()
            self._white_background = dlg.white_bg_checkbox.isChecked()
            self._smooth_curves = dlg.smooth_checkbox.isChecked()
            self._fill_area = dlg.fill_checkbox.isChecked()
            self._fill_alpha = dlg.fill_opacity_spinbox.value() / 100
            self._legend_placement = dlg.get_legend_placement()
            self._legend_position = dlg.get_legend_position()
            if dlg._group_row_data:
                self._group_assignments = dlg.get_group_assignments()
                self._group_colors = dlg.get_group_colors()
                self._group_names = dlg.get_group_names()
                self._save_groups_to_sources(group_labels)
            if dlg._layer_color_buttons:
                self._layer_colors = dlg.get_layer_colors()
            if dlg._series_color_buttons:
                # Only a colour the user changed becomes an override; the
                # others keep following the colour the tab proposes.
                for name, color in dlg.get_series_colors().items():
                    if not np.allclose(
                        color, series_colors.get(name, color)[:3], atol=1e-3
                    ):
                        self._series_color_overrides[name] = color
                self._series_style = dlg.get_series_style()
                self._series_style_explicit = True
            if split_changed or bins_changed:
                # Splitting changes which datasets exist and new bins change
                # every count, so the histogram has to be recomputed rather
                # than only re-drawn.
                self._ingest(auto_sd=False)
                return
            if self.counts is not None:
                self._render()
            self._emit_data_changed()

    # ------------------------------------------------------------------
    # Mask-label split
    # ------------------------------------------------------------------

    @property
    def split_by_mask_labels(self) -> bool:
        """Whether each mask label is analysed as its own dataset."""
        return self._split_by_mask_labels

    @split_by_mask_labels.setter
    def split_by_mask_labels(self, value: bool):
        """Toggle the per-label split and re-histogram the stored data."""
        value = bool(value)
        if value == self._split_by_mask_labels:
            return
        self._split_by_mask_labels = value
        if self._input_datasets:
            self._ingest(auto_sd=False)

    def mask_label_split_available(self) -> bool:
        """True when the analysed layers carry a mask with several labels.

        The split is only offered then: with one label (or none) it would
        just rename the layer's own curve.
        """
        if self._viewer is None or not self._input_datasets:
            return False
        sources = {self._source_for(label) for label in self._input_datasets}
        return any(
            len(self._mask_split_values(source)) > 1 for source in sources
        )

    def mask_label_split_active(self) -> bool:
        """True when the drawn datasets are one per mask label."""
        return bool(self._split_labels)

    def _source_metadata(self, source):
        """Return the metadata of the analysed layer *source*, or ``{}``."""
        if self._viewer is None:
            return {}
        try:
            layer = self._viewer.layers[source]
        except (
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            return {}
        return getattr(layer, "metadata", None) or {}

    def _mask_split_values(self, source):
        """Return the mask labels *source* is analysed with.

        Cheap enough to call on every update: it only reads the metadata the
        mask controls left on the layer.
        """
        return mask_label_values(self._source_metadata(source))

    def _mask_split_info(self, source):
        """Return ``(mask, values, colors)`` for *source*, or None.

        None means the layer is not masked in a way that describes one
        region per label (see :func:`mask_label_values`).
        """
        metadata = self._source_metadata(source)
        values = mask_label_values(metadata)
        if len(values) < 2:
            return None
        mask = np.asarray(metadata['mask'])
        mask_layer = find_labels_layer_for_mask(self._viewer, mask)
        colors = {}
        if mask_layer is not None:
            for value in values:
                rgba = mask_layer.get_color(value)
                if rgba is not None:
                    colors[value] = tuple(float(c) for c in rgba[:3])
        return mask, values, colors

    def _align_mask(self, mask, shape):
        """Return *mask* matching *shape*, or None when it cannot.

        In per-frame time-lapse mode the tabs feed one frame at a time while
        the mask always covers the whole layer, so it is sliced the same way
        before the two are compared pixel by pixel.
        """
        mask = np.asarray(mask)
        shape = tuple(shape)
        if mask.shape == shape:
            return mask
        context = self._frame_context
        if context is not None and context.is_per_frame:
            sliced = np.asarray(context.slice_array(mask))
            if sliced.shape == shape:
                return sliced
        return None

    def _forget_split_labels(self) -> None:
        """Drop the bookkeeping left by the previous split."""
        for name in self._split_labels:
            self._dataset_sources.pop(name, None)
            self._dataset_series.pop(name, None)
            self._mask_label_colors.pop(name, None)
        self._split_labels = {}
        self._frame_source_split = None

    def _split_datasets(self, datasets, *, keep_shape=False, record=False):
        """Return *datasets* expanded into one entry per mask label.

        A dataset whose source layer carries no per-label mask — or whose
        array does not line up with that mask — is passed through whole, so
        a selection mixing masked and unmasked layers keeps them all.

        Parameters
        ----------
        datasets : dict
            ``{label: np.ndarray}`` as handed over by the analysis tab.
        keep_shape : bool, optional
            Return arrays shaped like the layer, with the pixels of the
            other labels set to NaN, instead of the label's pixels alone.
        record : bool, optional
            Remember what each split came from, and mirror the split onto
            the dataset sources, series and label colours so that grouping,
            per-quantity series and colouring follow the new names.

        Returns
        -------
        dict
            ``{label: np.ndarray}`` with one entry per mask label of every
            dataset that could be split.
        """
        if record:
            self._forget_split_labels()
        if not self._split_by_mask_labels:
            return dict(datasets)

        expanded = {}
        split_labels = {}
        info_cache = {}
        for label, data in datasets.items():
            source = self._source_for(label)
            if source not in info_cache:
                info_cache[source] = self._mask_split_info(source)
            info = info_cache[source]
            parts = {}
            if info is not None:
                mask = self._align_mask(info[0], np.shape(data))
                if mask is not None:
                    parts = split_data_by_mask_labels(
                        data, mask, info[1], keep_shape=keep_shape
                    )
            if not parts:
                expanded[label] = data
                continue
            for value, part in parts.items():
                name = mask_label_split_name(label, value)
                expanded[name] = part
                split_labels[name] = (label, value)
                if not record:
                    continue
                self._dataset_sources[name] = source
                if label in self._dataset_series:
                    self._dataset_series[name] = self._dataset_series[label]
                if value in info[2]:
                    self._mask_label_colors[name] = info[2][value]
        if record:
            self._split_labels = split_labels
        return expanded

    def frame_source_datasets(self) -> dict:
        """Return the un-sliced arrays behind the plot, one per drawn curve.

        Mirrors what is on screen: with the mask labels separated, each
        layer's array is split into one array per label so the per-timepoint
        statistics and their CSV list the same rows as the histogram. Those
        arrays keep the layer's shape — the other labels are NaN — because
        the caller slices them frame by frame. They are computed on demand
        and cached, since a stack split many ways is a lot of memory to hold
        for a table that may never be opened.
        """
        if not self._split_labels or not self._frame_source_datasets:
            return self._frame_source_datasets
        if self._frame_source_split is None:
            self._frame_source_split = self._split_datasets(
                self._frame_source_datasets, keep_shape=True
            )
        return self._frame_source_split

    def set_frame_source(self, frame_context, datasets) -> None:
        """Record the un-sliced per-layer arrays behind the displayed data.

        The analysis tabs call this just before feeding the histogram so the
        statistics dock can export per-timepoint numbers without having to
        recompute the analysis. It never affects what is rendered.

        Parameters
        ----------
        frame_context : napari_phasors._timelapse.FrameContext or None
            Context used to slice the data, or None when the plugin has no
            time-lapse context (e.g. in headless batch analysis).
        datasets : dict
            ``{label: np.ndarray}`` of full arrays shaped like the layer data.
        """
        self._frame_context = frame_context
        self._frame_source_datasets = dict(datasets or {})
        self._frame_source_split = None

    def has_frame_source(self) -> bool:
        """Return True when per-timepoint statistics can be exported."""
        context = self._frame_context
        if context is None or not self._frame_source_datasets:
            return False
        return bool(context.available_axes())

    def update_data(self, data: np.ndarray, label: str = "Layer") -> None:
        """Compute histogram from *data* and render.

        NaN/Inf values are always excluded. Non-positive values are
        excluded only when ``exclude_nonpositive=True`` was passed to
        the constructor. This is the single-dataset entry point;
        multi-layer features are disabled — unless the layer is masked and
        its labels are being separated, which turns the one dataset into one
        per label and takes the multi-layer route.

        Parameters
        ----------
        data : np.ndarray
            Scalar data array (any shape – will be flattened internally).
        label : str, optional
            Name shown for this dataset (e.g. in the statistics Name
            column). Defaults to ``"Layer"``; callers should pass the
            analyzed image layer's name so it matches the multi-layer view.
        """
        self._input_datasets = {label: data}
        self._input_single = True
        self._ingest()

    def update_multi_data(self, datasets: dict) -> None:
        """Compute histograms from multiple datasets and render.

        Each dataset (one per layer) is stored individually so that
        *Individual layers*, *Grouped*, and *Merged + SD* display modes
        can operate on per-layer counts.

        Parameters
        ----------
        datasets : dict
            ``{label: np.ndarray}`` mapping layer names to their scalar
            data arrays.  Arrays will be flattened and filtered.
        """
        self._input_datasets = dict(datasets)
        self._input_single = False
        self._ingest()

    def _ingest(self, *, auto_sd: bool = True) -> None:
        """Histogram the stored datasets, separating mask labels first.

        Both entry points funnel through here so a single layer split into
        several mask labels is drawn exactly like several layers, and so
        toggling the split re-runs the computation without the analysis tab
        having to feed the data again.

        Parameters
        ----------
        auto_sd : bool, optional
            Whether going from one curve to several may switch SD shading
            on. False when re-running after a settings change, where the
            user has just said what they want.
        """
        datasets = self._split_datasets(self._input_datasets, record=True)
        if self._input_single and len(datasets) <= 1:
            label, data = next(iter(datasets.items()), ("Layer", np.array([])))
            self._ingest_single(data, label)
        else:
            self._ingest_multi(datasets, auto_sd=auto_sd)

    def _ingest_single(self, data: np.ndarray, label: str) -> None:
        """Histogram one dataset, with the multi-layer features disabled."""
        valid = self._filter_valid_values(data)

        if len(valid) == 0:
            self._clear_histogram_data(clear_frame_source=False)
            self.show()
            return

        self._datasets = {label: valid}
        self._raw_valid_data = valid
        self._previous_dataset_count = 0

        hist_range = self.get_range() if self._range_slider_enabled else None
        self.counts, self.bin_edges = np.histogram(
            valid, bins=self.bins, range=hist_range
        )
        self.bin_centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2

        self._counts_per_dataset = {label: self.counts}

        self._render()
        self._settings_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.show()
        self._emit_data_changed()

    def _ingest_multi(self, datasets: dict, *, auto_sd: bool = True) -> None:
        """Histogram several datasets on one set of common bins."""
        self._datasets = {}
        for label, data in datasets.items():
            valid = self._filter_valid_values(data)
            if len(valid) > 0:
                self._datasets[label] = valid

        if not self._datasets:
            self._clear_histogram_data(clear_frame_source=False)
            self.show()
            return

        all_valid = np.concatenate(list(self._datasets.values()))
        self._raw_valid_data = all_valid
        hist_range = self.get_range() if self._range_slider_enabled else None
        self.counts, self.bin_edges = np.histogram(
            all_valid, bins=self.bins, range=hist_range
        )
        self.bin_centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2

        self._counts_per_dataset = {}
        for label, valid in self._datasets.items():
            counts, _ = np.histogram(valid, bins=self.bin_edges)
            self._counts_per_dataset[label] = counts

        current_count = len(self._datasets)
        if auto_sd and current_count > 1 and self._previous_dataset_count <= 1:
            self._show_sd = True
        self._previous_dataset_count = current_count

        self._render()
        self._settings_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.show()
        self._emit_data_changed()

    def rename_dataset(self, old_name: str, new_name: str) -> None:
        """Handle renaming of a dataset to preserve colors and groupings."""
        if old_name in self._input_datasets:
            self._input_datasets = {
                (new_name if key == old_name else key): value
                for key, value in self._input_datasets.items()
            }
        split_renames = {
            name: mask_label_split_name(new_name, value)
            for name, (base, value) in self._split_labels.items()
            if base == old_name
        }
        if split_renames:
            # The per-label names embed the dataset name, so they all move
            # with it; re-splitting under the new one keeps the colours and
            # groups the remap has just carried over.
            self.remap_dataset_keys({old_name: new_name, **split_renames})
            self._ingest(auto_sd=False)
            return
        if old_name in self._datasets:
            self._datasets[new_name] = self._datasets.pop(old_name)
        if old_name in self._counts_per_dataset:
            self._counts_per_dataset[new_name] = self._counts_per_dataset.pop(
                old_name
            )
        if old_name in self._layer_colors:
            self._layer_colors[new_name] = self._layer_colors.pop(old_name)
        if old_name in self._group_assignments:
            self._group_assignments[new_name] = self._group_assignments.pop(
                old_name
            )
        if old_name in self._frame_source_datasets:
            self._frame_source_datasets[new_name] = (
                self._frame_source_datasets.pop(old_name)
            )
        if old_name in self._dataset_sources:
            self._dataset_sources[new_name] = self._dataset_sources.pop(
                old_name
            )
        if old_name in self._dataset_series:
            self._dataset_series[new_name] = self._dataset_series.pop(old_name)

        if self._datasets:
            self._render()
            self.fig.canvas.draw_idle()
            self._emit_data_changed()

    def remap_dataset_keys(self, old_to_new: dict) -> None:
        """Migrate persisted grouping/color state to new dataset labels.

        Group assignments and per-layer colors are keyed by dataset label. When
        the caller re-feeds the *same* underlying datasets under different
        labels (e.g. the components tab relabelling fraction data when the
        selected component changes), those persisted mappings would otherwise
        no longer match and the datasets would drop out of every group.

        This copies the existing ``_group_assignments`` and ``_layer_colors``
        entries from each old label to its new label. It does not re-render;
        call the appropriate ``update_*_data`` method afterwards.

        Parameters
        ----------
        old_to_new : dict
            ``{old_label: new_label}`` mapping for datasets that persist across
            the relabel.
        """
        new_group_assignments = dict(self._group_assignments)
        new_layer_colors = dict(self._layer_colors)
        new_frame_source_datasets = dict(self._frame_source_datasets)
        new_dataset_sources = dict(self._dataset_sources)
        new_dataset_series = dict(self._dataset_series)
        for old_label, new_label in old_to_new.items():
            if old_label == new_label:
                continue
            if old_label in new_dataset_sources:
                new_dataset_sources[new_label] = new_dataset_sources.pop(
                    old_label
                )
            if old_label in new_dataset_series:
                new_dataset_series[new_label] = new_dataset_series.pop(
                    old_label
                )
            if old_label in self._group_assignments:
                new_group_assignments[new_label] = self._group_assignments[
                    old_label
                ]
            if old_label in self._layer_colors:
                new_layer_colors[new_label] = self._layer_colors[old_label]
            if old_label in new_frame_source_datasets:
                new_frame_source_datasets[new_label] = (
                    new_frame_source_datasets.pop(old_label)
                )
        self._group_assignments = new_group_assignments
        self._layer_colors = new_layer_colors
        self._frame_source_datasets = new_frame_source_datasets
        self._dataset_sources = new_dataset_sources
        self._dataset_series = new_dataset_series

    def update_colormap(
        self,
        colormap_colors: np.ndarray = None,
        contrast_limits: list = None,
        gamma: float = None,
    ) -> None:
        """Update the colormap / contrast limits and re-render.

        Parameters
        ----------
        colormap_colors : np.ndarray, optional
            Nx4 RGBA array that defines the colormap.
        contrast_limits : list, optional
            ``[vmin, vmax]`` for the normalisation.
        gamma : float, optional
            Power-law gamma applied to the colormap, matching napari's
            layer ``gamma``. When ``None`` the current gamma is kept.
        """
        self.colormap_colors = colormap_colors
        self.contrast_limits = contrast_limits
        if gamma is not None:
            self.gamma = gamma
        if self.counts is not None:
            self._render()

    def _clear_histogram_data(self, *, clear_frame_source):
        """Reset histogram state, optionally discarding time-lapse sources."""
        self.counts = None
        self.bin_edges = None
        self.bin_centers = None
        self._datasets = {}
        self._counts_per_dataset = {}
        self._raw_valid_data = None
        self._previous_dataset_count = 0
        self._input_datasets = {}
        self._render_due = False
        self._forget_split_labels()
        if clear_frame_source:
            self._frame_context = None
            self._frame_source_datasets = {}
        if not self._axes_blank:
            self._clear_figure_legends()
            self.ax.clear()
            self._axes_blank = True
        self._style_axes()
        self.fig.canvas.draw_idle()
        self._settings_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self._emit_data_changed()

    def clear(self) -> None:
        """Clear histogram data, including any time-lapse source."""
        self._clear_histogram_data(clear_frame_source=True)

    @property
    def display_mode(self) -> str:
        """Current display mode."""
        return self._display_mode

    @display_mode.setter
    def display_mode(self, value: str):
        """Set the display mode and re-render if data is loaded."""
        self._display_mode = value
        if self.counts is not None:
            self._render()

    @property
    def show_sd(self) -> bool:
        """Whether SD shading is enabled."""
        return self._show_sd

    @show_sd.setter
    def show_sd(self, value: bool):
        """Toggle SD shading and re-render if data is loaded."""
        self._show_sd = value
        if self.counts is not None:
            self._render()

    @property
    def normalize(self) -> bool:
        """Whether each curve is scaled to its own maximum."""
        return self._normalize

    @normalize.setter
    def normalize(self, value: bool):
        """Toggle max-normalisation and re-render if data is loaded."""
        self._normalize = bool(value)
        if self.counts is not None:
            self._render()

    @property
    def log_scale(self) -> bool:
        """Whether the y axis is drawn on a logarithmic scale."""
        return self._log_scale

    @log_scale.setter
    def log_scale(self, value: bool):
        """Toggle the logarithmic y axis and re-render if data is loaded."""
        self._log_scale = bool(value)
        if self.counts is not None:
            self._render()

    def set_bins(self, bins: int) -> None:
        """Use *bins* histogram bins, re-histogramming the stored data."""
        bins = int(bins)
        if bins < 1:
            raise ValueError(f"bins must be positive, got {bins}")
        if bins == self.bins:
            return
        self.bins = bins
        if self._input_datasets:
            self._ingest(auto_sd=False)

    @property
    def white_background(self) -> bool:
        """Whether white background is enabled."""
        return self._white_background

    @white_background.setter
    def white_background(self, value: bool):
        """Toggle the white background, restyle the axes and re-render."""
        self._white_background = value
        self._style_axes()
        if self.counts is not None:
            self._render()
        self._emit_data_changed()

    def _style_axes(self, export_mode: bool = False) -> None:
        """Apply consistent styling to the axes and figure.

        Parameters
        ----------
        export_mode : bool, optional
            If True, use black colors suitable for export, by default False.
        """
        if export_mode:
            if self._white_background:
                self.ax.patch.set_facecolor('white')
                self.ax.patch.set_alpha(1)
                self.fig.patch.set_facecolor('white')
                self.fig.patch.set_alpha(1)
            else:
                self.ax.patch.set_alpha(0)
                self.fig.patch.set_alpha(0)
            color = 'black'
        else:
            if self._white_background:
                self.ax.patch.set_facecolor('white')
                self.ax.patch.set_alpha(1)
                self.fig.patch.set_facecolor('white')
                self.fig.patch.set_alpha(1)
            else:
                # self.ax.patch.set_facecolor("#828A99")
                self.ax.patch.set_alpha(0)
                self.fig.patch.set_alpha(0)
            color = 'grey'

        for spine in self.ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1)
        ylabel = (
            f"{self.ylabel} (normalized)" if self._normalize else self.ylabel
        )
        self.ax.set_ylabel(ylabel, fontsize=self._label_fontsize, color=color)
        self.ax.set_xlabel(
            self.xlabel, fontsize=self._label_fontsize, color=color
        )

        if self._range_slider_enabled:
            lo, hi = self.get_range()
            self.ax.set_xlim(lo, hi)
        elif self.bin_centers is not None and len(self.bin_centers) > 1:
            self.ax.set_xlim(
                float(self.bin_centers[0]), float(self.bin_centers[-1])
            )
        for which in ("major", "minor"):
            self.ax.tick_params(
                axis="x",
                which=which,
                labelsize=self._tick_fontsize,
                colors=color,
            )
            self.ax.tick_params(
                axis="y",
                which=which,
                labelsize=self._tick_fontsize,
                colors=color,
            )

    def _draw_legend(self) -> None:
        """Draw the legend of the plotted curves where the user placed it.

        Inside the plot it is an axes legend at the chosen corner or edge.
        Outside it is a figure legend beside, above or below the axes, which
        constrained layout makes room for (it would not for an axes legend
        anchored outside the axes).
        """
        handles, labels = self.ax.get_legend_handles_labels()
        if not handles:
            return
        handles = [
            (
                ColormapLegendProxy(h._legend_cmap, h.get_linewidths()[0])
                if hasattr(h, "_legend_cmap")
                else h
            )
            for h in handles
        ]
        handler_map = {ColormapLegendProxy: ColormapLegendHandler()}
        placement, position = normalize_legend_location(
            self._legend_placement, self._legend_position
        )
        if placement == "inside":
            self.ax.legend(
                handles,
                labels,
                fontsize=self._legend_fontsize,
                loc=position,
                handler_map=handler_map,
            )
        else:
            self.fig.legend(
                handles,
                labels,
                fontsize=self._legend_fontsize,
                loc=_OUTSIDE_LEGEND_LOCS[position],
                ncol=1 if position == "right" else min(len(handles), 4),
                handler_map=handler_map,
            )

    def _clear_figure_legends(self) -> None:
        """Remove outside legends, which ``Axes.clear`` leaves on the figure."""
        for legend in list(self.fig.legends):
            legend.remove()

    def _get_cmap_and_norm(self):
        """Return (cmap, norm) from current colormap state."""
        if self.colormap_colors is None or self.contrast_limits is None:
            cmap = plt.get_cmap(self.default_colormap_name)
            vmin = np.min(self.bin_centers) if len(self.bin_centers) > 0 else 0
            vmax = np.max(self.bin_centers) if len(self.bin_centers) > 0 else 1
        else:
            cmap = LinearSegmentedColormap.from_list(
                "custom_cmap", self.colormap_colors
            )
            vmin = self.contrast_limits[0]
            vmax = self.contrast_limits[1]

        gamma = getattr(self, "gamma", 1.0) or 1.0
        if gamma != 1.0 and vmax > vmin:
            # Reproduce napari's rendering: normalise to the contrast limits,
            # then apply the layer gamma as a power law.
            norm = PowerNorm(gamma, vmin=vmin, vmax=vmax)
        else:
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
        return cmap, norm

    def _smooth_curve(self, y, sigma=2, upsample=5):
        """Return (x_fine, y_fine) with Gaussian-smoothed, upsampled data.

        Parameters
        ----------
        y : np.ndarray
            Y-values corresponding to ``self.bin_centers``.
        sigma : float
            Gaussian smoothing sigma (in bins).
        upsample : int
            Upsampling factor for the output grid.

        Returns
        -------
        x_fine : np.ndarray
        y_fine : np.ndarray
        """
        if self._smooth_curves:
            y_smooth = scipy.ndimage.gaussian_filter1d(
                y.astype(float), sigma=sigma
            )
            x_fine = np.linspace(
                self.bin_centers[0],
                self.bin_centers[-1],
                len(self.bin_centers) * upsample,
            )
            y_fine = np.interp(x_fine, self.bin_centers, y_smooth)
        else:
            x_fine = self.bin_centers
            y_fine = y.astype(float)
        return x_fine, y_fine

    def _display_scale(self, reference) -> float:
        """Return the factor that maps *reference* onto the displayed y axis.

        With *Normalize to maximum* enabled every curve is divided by its own
        peak, so distributions whose pixel counts differ by orders of
        magnitude can be compared in one plot. The factor is computed once
        per curve and applied to its SD band as well, which keeps the band's
        width relative to the curve.
        """
        if not self._normalize:
            return 1.0
        reference = np.asarray(reference, dtype=float)
        peak = float(np.max(reference)) if reference.size else 0.0
        return 1.0 / peak if peak > 0 else 1.0

    @staticmethod
    def _compute_central_tendency(
        data: np.ndarray,
        method: str,
        bin_centers: np.ndarray = None,
        bin_edges: np.ndarray = None,
    ):
        """Return a scalar central-tendency value.

        Parameters
        ----------
        data : np.ndarray
            1-D array of valid values.
        method : str
            ``"Mean"``, ``"Median"``, or ``"Center of mass"``.
        bin_centers, bin_edges : np.ndarray, optional
            Needed only for ``"Center of mass"``.
        """
        if data is None or len(data) == 0:
            return None
        if method == "Mean":
            return float(np.mean(data))
        if method == "Median":
            return float(np.median(data))
        if method == "Center of mass":
            if bin_centers is None or bin_edges is None:
                return float(np.mean(data))
            counts, _ = np.histogram(data, bins=bin_edges)
            if counts.sum() == 0:
                return None
            return float(np.average(bin_centers, weights=counts))
        return None

    def _draw_central_tendency_lines(self) -> None:
        """Draw vertical lines at the selected central-tendency statistic."""
        choice = self._central_tendency
        if choice == "None":
            return

        n_datasets = len(self._counts_per_dataset)

        if n_datasets > 1 and self._display_mode == "Individual layers":
            for idx, (label, valid) in enumerate(self._datasets.items()):
                color = self._dataset_color(label, idx)
                val = self._compute_central_tendency(
                    valid, choice, self.bin_centers, self.bin_edges
                )
                if val is not None:
                    self.ax.axvline(
                        val, color=color, ls="--", lw=2, alpha=0.85
                    )
        elif n_datasets > 1 and self._display_mode == "Grouped":
            curves, _unassigned = self._grouped_series_curves(self._datasets)
            for gid, _series_name, members in curves:
                color = self._group_color(gid)
                pooled = np.concatenate([v for _, v in members])
                val = self._compute_central_tendency(
                    pooled, choice, self.bin_centers, self.bin_edges
                )
                if val is not None:
                    self.ax.axvline(
                        val, color=color, ls="--", lw=2, alpha=0.85
                    )
        elif n_datasets > 1 and len(self._series_members(self._datasets)) > 1:
            # Merged mode with several series: one line per merged curve.
            for index, (name, members) in enumerate(
                self._series_members(self._datasets).items()
            ):
                color = self._series_color(name, index)
                pooled = np.concatenate([v for _, v in members])
                val = self._compute_central_tendency(
                    pooled, choice, self.bin_centers, self.bin_edges
                )
                if val is not None:
                    self.ax.axvline(
                        val, color=color, ls="--", lw=2, alpha=0.85
                    )
        else:
            if self._raw_valid_data is not None:
                if (
                    choice == "Center of mass"
                    and self.counts is not None
                    and self.bin_centers is not None
                    and np.sum(self.counts) > 0
                ):
                    # Compute the centre of mass from the raw, unsmoothed
                    # stored histogram (``self.counts``) so it is independent of
                    # any curve smoothing applied only for display.
                    val = float(
                        np.average(self.bin_centers, weights=self.counts)
                    )
                else:
                    val = self._compute_central_tendency(
                        self._raw_valid_data,
                        choice,
                        self.bin_centers,
                        self.bin_edges,
                    )
                if val is not None:
                    self.ax.axvline(
                        val, color="white", ls="--", lw=2, alpha=0.85
                    )

    def _render(self) -> None:
        """Re-draw the histogram using the active display mode."""
        self._render_due = self._update_depth > 0
        if self._render_due:
            return
        self._clear_figure_legends()
        self.ax.clear()
        self._axes_blank = False

        n_datasets = len(self._counts_per_dataset)

        if n_datasets >= 1:
            if self._display_mode == "Individual layers":
                self._render_individual()
            elif self._display_mode == "Grouped":
                self._render_grouped()
            else:
                self._render_merged()
        else:
            self._render_bars()

        self._draw_central_tendency_lines()
        if self._log_scale:
            self._apply_log_scale()
        self._style_axes()
        self.fig.canvas.draw_idle()

    def _log_linear_threshold(self) -> float:
        """Return the smallest non-zero value a curve can take on screen.

        Counts are integers, so the smallest non-zero bin is one pixel; a
        merged curve averages up to one count per dataset, and normalising
        divides by the tallest peak. Below this value nothing but the empty
        bins remain, so the log axis turns linear there and zero sits on the
        baseline instead of at minus infinity.
        """
        arrays = [
            np.asarray(counts, dtype=float)
            for counts in self._counts_per_dataset.values()
        ]
        if not arrays and self.counts is not None:
            arrays = [np.asarray(self.counts, dtype=float)]
        if not any(np.any(counts > 0) for counts in arrays):
            return 1.0
        threshold = 1.0 / len(arrays)
        if self._normalize:
            peak = max(float(np.max(counts)) for counts in arrays)
            if peak > 0:
                threshold /= peak
        return threshold

    def _apply_log_scale(self) -> None:
        """Put the y axis on a log scale that keeps empty bins at zero.

        A plain log axis cannot show zero: empty bins would drop out and
        leave gaps in the curves and fills. A symmetric-log axis is
        logarithmic above the smallest real count and linear below it, so an
        empty bin is drawn on the zero baseline.
        """
        _bottom, top = self.ax.get_ylim()
        self.ax.set_yscale(
            "symlog", linthresh=self._log_linear_threshold(), linscale=0.5
        )
        # Autoscaling may leave a small negative margin, which a symlog axis
        # would show as a spurious negative decade.
        self.ax.set_ylim(0, max(top, 0) * 1.5 or 1.0)

    def _render_bars(self) -> None:
        """Render the standard colormap-colored bar histogram."""
        cmap, norm = self._get_cmap_and_norm()
        x = self.bin_centers
        y = self.counts.astype(float)
        y = y * self._display_scale(y)
        self._fill_gradient(x, y, np.zeros_like(y), cmap, norm, alpha=0.7)

    def _fill_gradient(
        self,
        x: np.ndarray,
        y_upper: np.ndarray,
        y_lower: np.ndarray,
        cmap,
        norm,
        *,
        alpha: float = 0.8,
    ) -> None:
        """Fill between *y_lower* and *y_upper* with a smooth colormap gradient.

        Uses a single ``imshow`` call clipped to a polygon, which is
        dramatically faster than hundreds of individual ``fill_between``
        calls and produces a perfectly seamless gradient.
        """
        if len(x) < 2:
            return

        y_max = float(np.max(y_upper))
        y_min = float(np.min(y_lower))
        if y_max <= y_min:
            y_max = y_min + 1

        n_pixels = 256
        lo, hi = (
            self.get_range()
            if self._range_slider_enabled
            else (float(self.bin_centers[0]), float(self.bin_centers[-1]))
        )
        gradient_values = np.linspace(lo, hi, n_pixels).reshape(1, -1)
        extent = [lo, hi, y_min, y_max * 1.02]

        im = self.ax.imshow(
            gradient_values,
            aspect="auto",
            extent=extent,
            origin="lower",
            cmap=cmap,
            norm=norm,
            alpha=alpha,
            interpolation="bilinear",
        )

        verts_x = np.concatenate([x, x[::-1]])
        verts_y = np.concatenate([y_upper, y_lower[::-1]])
        verts = np.column_stack([verts_x, verts_y])
        clip_poly = MplPolygon(verts, closed=True, transform=self.ax.transData)
        im.set_clip_path(clip_poly)

        self.ax.set_ylim(0, y_max * 1.05)

    def _draw_gradient_line(
        self,
        x: np.ndarray,
        y: np.ndarray,
        cmap,
        norm,
        *,
        linewidth: float = 2,
        label: str = None,
    ) -> None:
        """Draw a line colored by a smooth colormap gradient.

        Uses a ``LineCollection`` for efficient per-segment coloring. Passing
        *label* makes the line appear in the legend.
        """
        from matplotlib.collections import LineCollection

        if len(x) < 2:
            return
        points = np.column_stack([x, y]).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        colors = cmap(norm(x[:-1]))
        lc = LineCollection(segments, colors=colors, linewidths=linewidth)
        if label is not None:
            lc.set_label(label)
            # The legend shows the whole colormap, not just one of its colors
            lc._legend_cmap = cmap
        self.ax.add_collection(lc)
        # A LineCollection does not take part in autoscaling, so make sure the
        # curve it draws is inside the view.
        self.ax.update_datalim(np.column_stack([x, y]))
        self.ax.autoscale_view()

    def _label_group_assignments(self, labels) -> dict:
        """Return ``{dataset_label: gid}`` from the source-keyed grouping.

        Groups are assigned to the analysed layers, not to the individual
        curves derived from them, so every dataset of a grouped layer — each
        component fraction of one image, say — inherits that layer's group.
        """
        assignments = {}
        for label in labels:
            gid = self._group_assignments.get(self._source_for(label))
            if gid is not None:
                assignments[label] = gid
        return assignments

    def _grouped_series_curves(self, items: dict):
        """Return ``([(gid, series_name, members)], unassigned)`` for *items*.

        One entry per group and series: a group pools its layers, never two
        series.
        """
        groups, unassigned = split_items_by_group(
            items, self._label_group_assignments(items)
        )
        curves = []
        for group_id in sorted(groups):
            members = dict(groups[group_id])
            for series_name, series_members in self._series_members(
                members
            ).items():
                curves.append((group_id, series_name, series_members))
        return curves, unassigned

    def statistics_quantity_label(self):
        """Return the name of the quantity the statistics describe.

        Used to label the statistics columns, so a table (or its CSV) says
        what was measured — ``"FRET efficiency"``, ``"Lifetime (ns)"``,
        ``"Component 1"`` — instead of a bare ``Mean``. Returns None when
        several quantities share the table: their names are then on the rows,
        and one column cannot stand for all of them.
        """
        names = self._series_names()
        if len(names) == 1:
            return names[0]
        if names:
            return None
        return self.xlabel or None

    def statistics_row_name(self, label):
        """Return the statistics row *label* belongs to.

        Rows are the analysed layers, so the curves of several quantities
        derived from one layer share a row. Separated mask labels are the
        exception: they are different regions of the layer, so each keeps
        its own row.
        """
        source = self._source_for(label)
        split = self._split_labels.get(label)
        if split is None:
            return source
        return mask_label_split_name(source, split[1])

    def series_statistics_datasets(self):
        """Return ``({layer: {series: values}}, series_names)`` for the table.

        Used when several quantities are plotted at once: the table then shows
        one row per analysed layer and one column block per quantity, instead
        of one row per layer and quantity. Returns ``(None, [])`` when a single
        quantity is on screen, where the simple layout already says everything.
        """
        names = self._series_names()
        if len(names) < 2:
            return None, []
        rows = {}
        for label, values in self._datasets.items():
            rows.setdefault(self.statistics_row_name(label), {})[
                self._dataset_series.get(label)
            ] = values
        return rows, names

    def grouped_series_statistics_datasets(self):
        """Return ``({group: {series: pooled}}, series_names)``.

        The grouped counterpart of :meth:`series_statistics_datasets`: one row
        per group, one column block per quantity.
        """
        names = self._series_names()
        if len(names) < 2:
            return None, []
        curves, _unassigned = self._grouped_series_curves(self._datasets)
        rows = {}
        for group_id, series_name, members in curves:
            label = self._group_names.get(group_id, f"Group {group_id}")
            rows.setdefault(label, {})[series_name] = np.concatenate(
                [values for _, values in members]
            )
        return rows, names

    def grouped_dataset_statistics(self) -> dict:
        """Return ``{curve_label: pooled_values}``, one entry per drawn curve.

        Mirrors what Grouped mode plots, so the statistics table never pools
        two series into one row either.
        """
        curves, _unassigned = self._grouped_series_curves(self._datasets)
        multiple_series = len(self._series_members(self._datasets)) > 1
        pooled = {}
        for group_id, series_name, members in curves:
            label = self._grouped_curve_label(
                group_id, series_name, multiple_series
            )
            pooled[label] = np.concatenate([values for _, values in members])
        return pooled

    def _dataset_color(self, label, index):
        """Return the colour of one dataset's curve.

        A colour picked in the settings dialog wins; a dataset that is one
        label of a mask otherwise takes the colour napari paints that label
        with, so the curves and the labels layer read as the same thing.
        Everything else falls back to the default colour cycle.
        """
        default_colors = plt.cm.tab10.colors
        fallback = self._mask_label_colors.get(
            label, default_colors[index % len(default_colors)][:3]
        )
        return self._layer_colors.get(label, fallback)

    def _group_color(self, group_id):
        """Return the color of *group_id*, falling back to the cycle."""
        default_colors = plt.cm.tab10.colors
        return self._group_colors.get(
            group_id, default_colors[(group_id - 1) % len(default_colors)][:3]
        )

    @staticmethod
    def _series_linestyle(series_name, series_order):
        """Return the line style telling *series_name* apart within a group."""
        styles = ("-", "--", ":", "-.")
        try:
            index = series_order.index(series_name)
        except ValueError:
            index = 0
        return styles[index % len(styles)]

    def _grouped_curve_label(self, group_id, series_name, multiple_series):
        """Return the legend label for one grouped curve."""
        group_label = self._group_names.get(group_id, f"Group {group_id}")
        if multiple_series and series_name is not None:
            return f"{group_label} \u2013 {series_name}"
        return group_label

    def _render_merged(self) -> None:
        """Render merged histogram with optional SD shading.

        Layers are pooled, series are not: when the datasets belong to several
        series (see :meth:`set_dataset_series`) each one gets its own curve
        averaging only its own layers. A single series keeps the classic
        colormap-gradient curve, drawn with ``imshow`` plus polygon clipping
        for a seamless fill and a ``LineCollection`` for the outline.
        """
        series = self._series_members(self._counts_per_dataset)
        if len(series) > 1:
            self._render_merged_series(series)
            return

        cmap, norm = self._get_cmap_and_norm()
        n = len(self._counts_per_dataset)

        if self._show_sd and n > 1:
            all_counts = np.array(
                list(self._counts_per_dataset.values()), dtype=float
            )
            mean_counts = np.mean(all_counts, axis=0)
            std_counts = np.std(all_counts, axis=0, ddof=1)
            lower = np.maximum(mean_counts - std_counts, 0)
            upper = mean_counts + std_counts

            x_fine, mean_fine = self._smooth_curve(mean_counts)
            _, lower_fine = self._smooth_curve(lower)
            _, upper_fine = self._smooth_curve(upper)

            scale = self._display_scale(mean_fine)
            mean_fine = mean_fine * scale
            lower_fine = lower_fine * scale
            upper_fine = upper_fine * scale

            self._fill_gradient(
                x_fine, upper_fine, lower_fine, cmap, norm, alpha=0.35
            )
            self._draw_gradient_line(
                x_fine, mean_fine, cmap, norm, linewidth=2
            )
        else:
            if n > 1:
                all_counts = np.array(
                    list(self._counts_per_dataset.values()), dtype=float
                )
                mean_counts = np.mean(all_counts, axis=0)
            else:
                mean_counts = list(self._counts_per_dataset.values())[0]

            x_fine, mean_fine = self._smooth_curve(mean_counts)
            mean_fine = mean_fine * self._display_scale(mean_fine)

            if self._fill_area:
                self._fill_gradient(
                    x_fine,
                    mean_fine,
                    np.zeros_like(mean_fine),
                    cmap,
                    norm,
                    alpha=self._fill_alpha,
                )
            self._draw_gradient_line(
                x_fine, mean_fine, cmap, norm, linewidth=2
            )
            if not self._fill_area:
                self.ax.set_xlim(float(x_fine[0]), float(x_fine[-1]))
                self.ax.set_ylim(0, float(np.max(mean_fine)) * 1.05)

    def _fill_under_curve(self, x, y, color=None, cmap=None, norm=None):
        """Colour the area under a curve when the fill option is on."""
        if not self._fill_area:
            return
        if cmap is not None:
            self._fill_gradient(
                x, y, np.zeros_like(y), cmap, norm, alpha=self._fill_alpha
            )
        else:
            self.ax.fill_between(
                x, 0, y, color=color, alpha=self._fill_alpha, linewidth=0
            )

    def _render_merged_series(self, series: dict) -> None:
        """Draw one merged curve per series, each pooling only its own layers.

        Parameters
        ----------
        series : dict
            ``{series_name: [(label, counts)]}`` from :meth:`_series_members`.
        """
        for index, (name, members) in enumerate(series.items()):
            color = self._series_color(name, index)
            all_counts = np.array([c for _, c in members], dtype=float)
            mean_counts = np.mean(all_counts, axis=0)

            x_fine, mean_fine = self._smooth_curve(mean_counts)
            scale = self._display_scale(mean_fine)
            mean_fine = mean_fine * scale

            # Draw the outline in the series' own colormap when it has one and
            # the user has not asked for solid colours, so the curve is colored
            # like the layers it summarises.
            series_cmap = (
                self._series_cmap_and_norm(name)
                if self._series_style == "colormap"
                else None
            )
            has_band = self._show_sd and len(members) > 1
            if series_cmap is not None:
                cmap, norm = series_cmap
                if not has_band:
                    self._fill_under_curve(
                        x_fine, mean_fine, cmap=cmap, norm=norm
                    )
                self._draw_gradient_line(
                    x_fine,
                    mean_fine,
                    cmap,
                    norm,
                    linewidth=2,
                    label=str(name),
                )
            else:
                if not has_band:
                    self._fill_under_curve(x_fine, mean_fine, color=color)
                self.ax.plot(
                    x_fine,
                    mean_fine,
                    color=color,
                    linewidth=2,
                    label=str(name),
                )

            if self._show_sd and len(members) > 1:
                std_counts = np.std(all_counts, axis=0, ddof=1)
                lower = np.maximum(mean_counts - std_counts, 0)
                upper = mean_counts + std_counts
                _, lower_fine = self._smooth_curve(lower)
                _, upper_fine = self._smooth_curve(upper)
                self.ax.fill_between(
                    x_fine,
                    lower_fine * scale,
                    upper_fine * scale,
                    color=color,
                    alpha=0.25,
                    linewidth=0,
                )

        if self._show_legend:
            self._draw_legend()

    def _render_individual(self) -> None:
        """Render each dataset as a smooth outline."""
        for idx, (label, counts) in enumerate(
            self._counts_per_dataset.items()
        ):
            color = self._dataset_color(label, idx)
            x_fine, y_fine = self._smooth_curve(counts)
            y_fine = y_fine * self._display_scale(y_fine)
            self._fill_under_curve(x_fine, y_fine, color=color)
            self.ax.plot(
                x_fine,
                y_fine,
                color=color,
                linewidth=2,
                label=label,
            )
        if self._show_legend and self._counts_per_dataset:
            self._draw_legend()

    def _render_grouped(self) -> None:
        """Render grouped histograms with smooth curves and optional SD.

        A group pools the layers assigned to it, but never two series: with
        several series on screen each group contributes one curve per series,
        colored by the group and dashed differently per series, so both the
        group and the quantity stay readable.
        """
        curves, _unassigned = self._grouped_series_curves(
            self._counts_per_dataset
        )
        series_order = list(self._series_members(self._counts_per_dataset))
        multiple_series = len(series_order) > 1

        for group_id, series_name, members in curves:
            color = self._group_color(group_id)
            all_counts = np.array([c for _, c in members], dtype=float)
            mean_counts = np.mean(all_counts, axis=0)

            x_fine, mean_fine = self._smooth_curve(mean_counts)
            scale = self._display_scale(mean_fine)
            mean_fine = mean_fine * scale
            if not (self._show_sd and len(members) > 1):
                self._fill_under_curve(x_fine, mean_fine, color=color)
            self.ax.plot(
                x_fine,
                mean_fine,
                color=color,
                linewidth=2,
                linestyle=self._series_linestyle(series_name, series_order),
                label=self._grouped_curve_label(
                    group_id, series_name, multiple_series
                ),
            )

            if self._show_sd and len(members) > 1:
                std_counts = np.std(all_counts, axis=0, ddof=1)
                lower = np.maximum(mean_counts - std_counts, 0)
                upper = mean_counts + std_counts
                _, lower_fine = self._smooth_curve(lower)
                _, upper_fine = self._smooth_curve(upper)
                lower_fine = lower_fine * scale
                upper_fine = upper_fine * scale
                self.ax.fill_between(
                    x_fine,
                    lower_fine,
                    upper_fine,
                    color=color,
                    alpha=0.25,
                    linewidth=0,
                )

        if self._show_legend and curves:
            self._draw_legend()


class CollapsibleSection(QWidget):
    """A collapsible section with a clickable header and hideable content.

    Parameters
    ----------
    title : str
        Header text displayed on the toggle button.
    initially_collapsed : bool, optional
        Whether the content starts hidden, by default ``True``.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        title="Section",
        initially_collapsed=True,
        text_color="grey",
        parent=None,
    ):
        """Build the section header and its collapsible content area."""
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        # Clickable header with disclosure triangle
        self._toggle_button = QPushButton()
        self._toggle_button.setStyleSheet(
            f"QPushButton {{ text-align: left; border: none; padding: 4px; "
            f"font-weight: bold; color: {text_color}; }}"
        )
        self._toggle_button.setCheckable(True)
        self._toggle_button.setChecked(not initially_collapsed)
        self._toggle_button.clicked.connect(self._on_toggle)
        layout.addWidget(self._toggle_button)

        # Content area
        self._content = QWidget()
        self._content.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setAlignment(Qt.AlignTop)
        layout.addWidget(self._content)

        self._title = title
        self._update_button_text()
        self._content.setVisible(not initially_collapsed)

    def _update_button_text(self):
        """Update the button text with a disclosure triangle."""
        arrow = "\u25bc" if self._toggle_button.isChecked() else "\u25b6"
        self._toggle_button.setText(f"{arrow} {self._title}")

    def _on_toggle(self):
        """Toggle content visibility when the header is clicked."""
        self._content.setVisible(self._toggle_button.isChecked())
        self._update_button_text()

    def set_title(self, title):
        """Change the section header text."""
        if title == self._title:
            return
        self._title = title
        self._update_button_text()

    def add_widget(self, widget):
        """Add a widget to the collapsible content area."""
        self._content_layout.addWidget(widget)

    def set_content_visible(self, visible):
        """Programmatically expand or collapse the section."""
        self._toggle_button.setChecked(visible)
        self._content.setVisible(visible)
        self._update_button_text()


def write_rows_to_csv(file_path, rows, float_format="{:.6f}"):
    """Write a list of uniform dict rows to a CSV file.

    Column order follows the keys of the first row.

    Parameters
    ----------
    file_path : str
        Destination path.
    rows : list of dict
        Rows to write; must share the same keys.
    float_format : str, optional
        Format applied to float values, by default six decimals.
    """
    import csv

    if not rows:
        return

    headers = list(rows[0].keys())
    with open(file_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in rows:
            writer.writerow(
                [
                    (
                        float_format.format(row[header])
                        if isinstance(row[header], float)
                        else row[header]
                    )
                    for header in headers
                ]
            )


def patch_biaplotter_capture_selection_geometry():
    """Deprecated no-op. Retained for backwards compatibility."""
    return


def patch_biaplotter_fixed_histogram_range():
    """Deprecated no-op. Retained for backwards compatibility."""
    return


def active_selection_region(canvas_widget):
    """Return a predicate for the region last drawn on *canvas_widget*.

    Parameters
    ----------
    canvas_widget : napari_phasors._canvas.PhasorCanvasWidget
        Canvas whose active selector should be inspected.

    Returns
    -------
    callable or None
        A function mapping an ``(N, 2)`` array of ``(G, S)`` points to a
        boolean mask of the points inside the drawn region, or None when no
        region has been drawn (or the geometry could not be captured).
    """
    if hasattr(canvas_widget, "active_selection_region"):
        fn = canvas_widget.active_selection_region()
        if fn is not None:
            return fn

    selector = getattr(canvas_widget, "active_selector", None)
    recorded = getattr(selector, "_napari_phasors_region", None)
    if recorded is None:
        return None
    original_on_select, args = recorded

    def region_contains(points):
        """Return a boolean mask of *points* inside the drawn region."""
        points = np.asarray(points, dtype=float)
        mask = np.zeros(len(points), dtype=bool)
        if len(points) == 0:
            return mask
        previous_data = selector._data
        try:
            selector._data = points
            indices = original_on_select(selector, *args)
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        finally:
            selector._data = previous_data
        if indices is None:
            return mask
        indices = np.asarray(indices, dtype=int)
        if indices.size:
            mask[indices] = True
        return mask

    return region_contains


def compute_dataset_statistics(
    data, bin_centers=None, bin_edges=None, reference_count=None
):
    """Summarise a scalar dataset the way the statistics table displays it.

    Shared by :class:`StatisticsTableWidget` and the CSV exporters so the
    exported numbers can never drift from the ones on screen.

    Parameters
    ----------
    data : np.ndarray
        Scalar data of any shape; flattened internally. NaN and infinite
        values are discarded.
    bin_centers : np.ndarray, optional
        Bin centres used for the centre-of-mass computation.
    bin_edges : np.ndarray, optional
        Bin edges used for the centre-of-mass computation. When either
        binning argument is missing, the centre of mass falls back to the
        mean.
    reference_count : int, optional
        Pixels the dataset is a subset of -- what the layer held before a
        filter narrowed it down. It is the denominator of ``"% Pixels"``,
        which is NaN without it, since "a percentage of what?" has no
        answer the data itself can supply.

    Returns
    -------
    dict
        Keys ``"Center of Mass"``, ``"Mean"``, ``"Median"``, ``"Std Dev"``,
        ``"Pixels"`` and ``"% Pixels"``, all floats (NaN when there is no
        valid data, ``"Pixels"`` excepted -- an empty dataset really does
        hold zero pixels).
    """
    flat = np.asarray(data).ravel()
    valid = flat[np.isfinite(flat)]
    count = int(len(valid))

    if reference_count:
        share = 100.0 * count / float(reference_count)
    else:
        share = float("nan")

    if count == 0:
        nan = float("nan")
        return {
            "Center of Mass": nan,
            "Mean": nan,
            "Median": nan,
            "Std Dev": nan,
            "Pixels": 0,
            "% Pixels": 0.0 if reference_count else nan,
        }

    mean_val = float(np.mean(valid))
    median_val = float(np.median(valid))
    std_val = float(np.std(valid))

    if bin_centers is not None and bin_edges is not None:
        counts, _ = np.histogram(valid, bins=bin_edges)
        if counts.sum() > 0:
            com_val = float(np.average(bin_centers, weights=counts))
        else:
            com_val = float("nan")
    else:
        com_val = mean_val

    return {
        "Center of Mass": com_val,
        "Mean": mean_val,
        "Median": median_val,
        "Std Dev": std_val,
        "Pixels": count,
        "% Pixels": share,
    }


def pooled_histogram_bins(datasets, bins, hist_range=None):
    """Return ``(bin_centers, bin_edges)`` spanning every dataset pooled.

    Per-frame statistics are only comparable to each other if every frame is
    binned identically, so the centre-of-mass column uses bins derived from
    the whole acquisition rather than from the frame currently displayed.

    Parameters
    ----------
    datasets : dict
        ``{label: np.ndarray}`` of the full (un-sliced) arrays.
    bins : int
        Number of bins to use.
    hist_range : tuple, optional
        ``(min, max)`` range the histogram is clipped to by its range
        slider. Passing it keeps the per-frame centre of mass on the same
        convention as the pooled row, which bins over that same range.

    Returns
    -------
    tuple
        ``(bin_centers, bin_edges)``, or ``(None, None)`` when there is no
        finite data to bin.
    """
    values = []
    for data in datasets.values():
        flat = np.asarray(data, dtype=float).ravel()
        values.append(flat[np.isfinite(flat)])

    if not values:
        return None, None

    pooled = np.concatenate(values)
    if pooled.size == 0:
        return None, None

    edges = np.histogram_bin_edges(pooled, bins=bins, range=hist_range)
    return (edges[:-1] + edges[1:]) / 2, edges


class StatisticsTableWidget(QTableWidget):
    """Table showing statistics (Mean, Median, Center of Mass, Std Dev).

    Each row corresponds to a named dataset (layer or group).

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget.
    """

    COLUMNS = [
        "Name",
        "Center of Mass",
        "Mean",
        "Median",
        "Std Dev",
        "Pixels",
        "% Pixels",
    ]
    #: Columns that count pixels rather than measure the quantity. They are
    #: formatted as a whole number and a percentage, and a percentage with
    #: nothing to be a percentage *of* is shown as a dash.
    COUNT_COLUMNS = ("Pixels", "% Pixels")
    #: The word each count column is headed with once the range it counted
    #: over is known; see :meth:`set_range_labels`.
    COUNT_COLUMN_STEMS = {"Pixels": "Pixels", "% Pixels": "%"}
    #: Column layout used when one row is shown per time-lapse frame.
    FRAME_COLUMNS = ["Frame", *COLUMNS]
    #: Minimum starting width per column; anything unlisted uses
    #: :data:`DEFAULT_COLUMN_WIDTH`. Names are the widest content, frames
    #: the narrowest, and the last column stretches over the remainder.
    #: A column whose header text needs more room starts that much wider,
    #: so no header is cut off.
    COLUMN_WIDTHS = {
        "Name": 140,
        "Layer": 140,
        "Description": 220,
        "Frame": 60,
        "Pixels": 80,
        "% Pixels": 80,
    }
    #: Minimum starting width for the numeric statistic columns.
    DEFAULT_COLUMN_WIDTH = 70
    #: Background of the row for the frame currently on screen.
    CURRENT_FRAME_COLOR = QColor(74, 111, 165, 120)

    def __init__(self, parent=None):
        """Build the read-only statistics table with its fixed columns."""
        super().__init__(parent)
        # Name of the quantity summarised, prefixed onto the statistic
        # columns so a table or its export says what was measured.
        self._quantity_label = None
        # {quantity: "in 0.2 - 0.8"} naming the range each quantity's pixels
        # were counted over; see :meth:`set_range_labels`.
        self._range_labels = {}
        # Whether the pixel count columns are listed; see
        # :meth:`set_show_counts`.
        self._show_counts = True
        #: Widths the user set by dragging, keyed by column name so they
        #: survive the switch between ``COLUMNS`` and ``FRAME_COLUMNS``.
        self._user_column_widths = {}
        #: Guard so our own ``setColumnWidth`` calls are not mistaken for
        #: a user drag in :meth:`_on_section_resized`.
        self._applying_column_widths = False
        self.setColumnCount(len(self.COLUMNS))
        self.setHorizontalHeaderLabels(self.COLUMNS)
        header = self.horizontalHeader()
        # Interactive (not Stretch) so columns can be resized by dragging;
        # the last section still stretches, so the table keeps filling the
        # dock instead of leaving a gap or forcing a horizontal scrollbar.
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        header.sectionResized.connect(self._on_section_resized)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionMode(QTableWidget.ExtendedSelection)
        self.setSelectionBehavior(QTableWidget.SelectItems)
        self.verticalHeader().setVisible(False)
        self.setMaximumHeight(200)
        self.setStyleSheet(
            "QTableWidget { background: transparent; color: grey; "
            "gridline-color: #555; }"
            "QHeaderView::section { background: transparent; color: grey; "
            "border: 1px solid #555; font-size: 10px; }"
            "QTableWidget::item:selected { background: #4a6fa5; color: white; }"
        )
        # After the style sheet, whose header font and border set how wide
        # a header needs to be.
        self._apply_column_widths()
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

    @classmethod
    def format_statistic(cls, column, value):
        """Return the text one statistic is shown as.

        A pixel count is a whole number and a share is a percentage, while a
        measurement of the quantity keeps four decimals. A share with no
        reference to measure against is drawn as a dash: ``nan`` there would
        read as "no data" when the data is fine and only the denominator is
        missing.
        """
        if column == "Pixels":
            return "" if value is None else f"{int(value)}"
        if column == "% Pixels":
            if value is None or not np.isfinite(value):
                return "—"
            return f"{value:.1f}%"
        if value is None:
            return ""
        return f"{value:.4f}"

    def keyPressEvent(self, event):
        """Handle Ctrl+C / Ctrl+A keyboard shortcuts."""
        if event.modifiers() == Qt.ControlModifier:
            if event.key() == Qt.Key_C:
                self._copy_selection()
                return
            if event.key() == Qt.Key_A:
                self.selectAll()
                return
        super().keyPressEvent(event)

    def _copy_selection(self, include_headers=False):
        """Copy selected cells (or entire table if nothing selected) to clipboard."""
        selected = self.selectedItems()
        if not selected:
            rows = range(self.rowCount())
            cols = range(self.columnCount())
            sel_indices = {(r, c) for r in rows for c in cols}
        else:
            sel_indices = {(item.row(), item.column()) for item in selected}

        if not sel_indices:
            return

        min_row = min(r for r, c in sel_indices)
        max_row = max(r for r, c in sel_indices)
        min_col = min(c for r, c in sel_indices)
        max_col = max(c for r, c in sel_indices)

        lines = []
        if include_headers:
            headers = [
                self.horizontalHeaderItem(c).text()
                for c in range(min_col, max_col + 1)
            ]
            lines.append("\t".join(headers))

        for row in range(min_row, max_row + 1):
            row_data = []
            for col in range(min_col, max_col + 1):
                if (row, col) in sel_indices:
                    item = self.item(row, col)
                    row_data.append(item.text() if item else "")
                else:
                    row_data.append("")
            lines.append("\t".join(row_data))

        QApplication.clipboard().setText("\n".join(lines))

    def _show_context_menu(self, pos):
        """Show right-click context menu."""
        menu = QMenu(self)
        copy_action = menu.addAction("Copy")
        copy_with_headers_action = menu.addAction("Copy with Headers")
        menu.addSeparator()
        select_all_action = menu.addAction("Select All")

        action = menu.exec(self.viewport().mapToGlobal(pos))
        if action == copy_action:
            self._copy_selection(include_headers=False)
        elif action == copy_with_headers_action:
            self._copy_selection(include_headers=True)
        elif action == select_all_action:
            self.selectAll()

    def update_statistics(
        self, datasets, bin_centers=None, bin_edges=None, totals=None
    ):
        """Update table rows from a ``{name: 1-D array}`` mapping.

        Parameters
        ----------
        datasets : dict
            ``{label: np.ndarray}`` mapping names to data arrays.
        bin_centers : np.ndarray, optional
            Bin centres for center-of-mass computation.
        bin_edges : np.ndarray, optional
            Bin edges for center-of-mass computation.
        totals : dict, optional
            ``{label: pixel count}`` the rows are a subset of, i.e. the
            denominator of the ``% Pixels`` column. A row with no entry
            shows a dash there.
        """
        totals = totals or {}
        self._apply_columns(["Name", *self._stat_columns()])
        self.setRowCount(len(datasets))
        for row, (name, data) in enumerate(datasets.items()):
            stats = compute_dataset_statistics(
                data, bin_centers, bin_edges, totals.get(name)
            )

            self.setItem(row, 0, QTableWidgetItem(str(name)))
            for col, column_name in enumerate(self._stat_columns(), start=1):
                self.setItem(
                    row,
                    col,
                    QTableWidgetItem(
                        self.format_statistic(column_name, stats[column_name])
                    ),
                )

    def set_show_counts(self, show):
        """List the pixel count columns, or leave them out.

        They count the pixels inside a filter, so with no filter there is
        nothing for them to say.
        """
        self._show_counts = bool(show)

    def _stat_columns(self):
        """Return the statistic columns currently listed after the name."""
        return [
            column
            for column in self.COLUMNS[1:]
            if self._show_counts or column not in self.COUNT_COLUMNS
        ]

    def set_range_labels(self, labels):
        """Name the range each quantity's pixels were counted over.

        ``{quantity name or None: "in 0.2 - 0.8"}``. A pixel count means
        nothing without the range it counted, so the range goes in the
        header next to it -- where the CSV export picks it up too, which a
        tooltip would not.
        """
        self._range_labels = dict(labels or {})

    def _count_column_label(self, column, quantity=None):
        """Return a count column's header, naming the range it counted over."""
        if column not in self.COUNT_COLUMNS:
            return column
        scope = self._range_labels.get(quantity, self._range_labels.get(None))
        if not scope:
            return column
        return f"{self.COUNT_COLUMN_STEMS[column]} {scope}"

    def set_quantity_label(self, label):
        """Name the quantity summarised, or None to keep generic columns.

        The statistic columns are shown as ``"<quantity> Mean"`` and so on,
        which carries into the CSV export since that reads the live headers.
        """
        self._quantity_label = label or None

    def _display_headers(self, columns):
        """Return *columns* with the quantity prefixed onto the statistics."""
        quantity = self._quantity_label
        headers = []
        for column in columns:
            if column in ("Name", "Frame"):
                headers.append(column)
                continue
            named = self._count_column_label(column, quantity)
            headers.append(f"{quantity} {named}" if quantity else named)
        return headers

    def update_series_statistics(
        self,
        rows,
        series_names,
        bin_centers=None,
        bin_edges=None,
        totals=None,
    ):
        """Show one row per name and one column block per quantity.

        Parameters
        ----------
        rows : dict
            ``{row_label: {series_name: np.ndarray}}``. A row without data for
            a series leaves those cells empty.
        series_names : list of str
            Quantities to lay out, in column order.
        bin_centers, bin_edges : np.ndarray, optional
            Binning used for the centre of mass.
        totals : dict, optional
            ``{row_label: {series_name: pixel count}}`` the cells are a
            subset of, i.e. the denominator of each ``% Pixels`` cell.
        """
        totals = totals or {}
        columns = ["Name"] + [
            f"{series} {self._count_column_label(column, series)}"
            for series in series_names
            for column in self._stat_columns()
        ]
        self._apply_columns(columns)
        self.setRowCount(len(rows))

        for row, (name, per_series) in enumerate(rows.items()):
            self.setItem(row, 0, QTableWidgetItem(str(name)))
            col = 1
            row_totals = totals.get(name) or {}
            for series in series_names:
                data = per_series.get(series)
                stats = (
                    compute_dataset_statistics(
                        data,
                        bin_centers,
                        bin_edges,
                        row_totals.get(series),
                    )
                    if data is not None
                    else None
                )
                for column_name in self._stat_columns():
                    text = (
                        self.format_statistic(column_name, stats[column_name])
                        if stats is not None
                        else ""
                    )
                    self.setItem(row, col, QTableWidgetItem(text))
                    col += 1

    def set_columns(self, columns):
        """Lay the table out with fixed *columns*, sized to fit their headers.

        For tables that list their own columns rather than statistics.
        """
        self._apply_columns(columns)

    def _apply_columns(self, columns):
        """Switch the table to *columns*, leaving it alone if already set."""
        headers = self._display_headers(columns)
        current = [
            (
                self.horizontalHeaderItem(index).text()
                if self.horizontalHeaderItem(index) is not None
                else ""
            )
            for index in range(self.columnCount())
        ]
        if current == headers:
            return
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels(headers)
        # Widths are positional, so without this the width of (say) "Name"
        # would be inherited by "Frame" when the layout changes.
        self._apply_column_widths()

    def _on_section_resized(self, index, _old_width, new_width):
        """Remember a width the user set by dragging the header."""
        if self._applying_column_widths:
            return
        # The last section is sized by ``setStretchLastSection``; its
        # "resizes" are just the table following the dock width.
        if index == self.columnCount() - 1:
            return
        item = self.horizontalHeaderItem(index)
        if item is not None:
            self._user_column_widths[item.text()] = new_width

    def _apply_column_widths(self):
        """Size every column, preferring a width the user chose.

        Otherwise a column is as wide as its header text needs, and never
        narrower than its entry in :data:`COLUMN_WIDTHS`.
        """
        header = self.horizontalHeader()
        self._applying_column_widths = True
        try:
            for index in range(self.columnCount()):
                item = self.horizontalHeaderItem(index)
                name = item.text() if item is not None else ""
                width = self._user_column_widths.get(name)
                if width is None:
                    width = max(
                        self.COLUMN_WIDTHS.get(
                            name, self.DEFAULT_COLUMN_WIDTH
                        ),
                        header.sectionSizeHint(index),
                    )
                self.setColumnWidth(index, width)
        finally:
            self._applying_column_widths = False

    def update_frame_statistics(self, rows, current_frame=None):
        """Show one row per time-lapse frame, highlighting the current one.

        Parameters
        ----------
        rows : list of dict
            Rows as produced by
            :func:`napari_phasors._timelapse.build_frame_statistics_rows`,
            each with a ``"Frame"`` and ``"Name"`` key plus the statistic
            columns.
        current_frame : int, optional
            Frame displayed in the viewer; its row is highlighted and
            scrolled into view.
        """
        self._apply_columns(["Frame", "Name", *self._stat_columns()])
        self.setRowCount(len(rows))

        highlight_row = None
        for row_index, row in enumerate(rows):
            is_current = (
                current_frame is not None and row["Frame"] == current_frame
            )
            if is_current and highlight_row is None:
                highlight_row = row_index

            values = [str(row["Frame"]), str(row["Name"])]
            values += [
                self.format_statistic(column, row.get(column))
                for column in self._stat_columns()
            ]

            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if is_current:
                    item.setBackground(self.CURRENT_FRAME_COLOR)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.setItem(row_index, col, item)

        if highlight_row is not None:
            self.scrollToItem(
                self.item(highlight_row, 0),
                QAbstractItemView.PositionAtCenter,
            )

    def update_group_statistics(
        self,
        datasets,
        group_assignments,
        group_names=None,
        bin_centers=None,
        bin_edges=None,
        totals=None,
    ):
        """Update table rows with per-group pooled statistics.

        Parameters
        ----------
        datasets : dict
            ``{label: np.ndarray}`` mapping layer names to data arrays.
        group_assignments : dict
            ``{label: group_int}`` mapping layer names to group IDs.
        group_names : dict, optional
            ``{group_int: str}`` mapping group IDs to display names.
        bin_centers : np.ndarray, optional
            Bin centres for center-of-mass computation.
        bin_edges : np.ndarray, optional
            Bin edges for center-of-mass computation.
        """
        if group_names is None:
            group_names = {}
        # Layers with no group assignment are left out entirely; pooling them
        # into the first group would silently corrupt its statistics.
        groups, _unassigned = split_items_by_group(datasets, group_assignments)

        totals = totals or {}
        pooled_datasets = {}
        pooled_totals = {}
        for gid in sorted(groups):
            pooled = np.concatenate([data for _, data in groups[gid]])
            name = group_names.get(gid, f"Group {gid}")
            pooled_datasets[name] = pooled
            # A group is the sum of its layers, so its reference count is
            # too -- but only when every member contributes one, since a
            # partial sum would quietly inflate the share.
            members = [totals.get(label) for label, _ in groups[gid]]
            if members and all(count is not None for count in members):
                pooled_totals[name] = sum(members)

        self.update_statistics(
            pooled_datasets, bin_centers, bin_edges, pooled_totals
        )


class HistogramDockWidget(QWidget):
    """Dockable container that wraps a :class:`HistogramWidget`.

    Statistics tables live in a separate :class:`StatisticsDockWidget`
    linked via :meth:`link_statistics_dock`.

    Parameters
    ----------
    histogram_widget : HistogramWidget
        The histogram widget to wrap.
    title : str, optional
        Human-readable title, by default ``"Histogram"``.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        histogram_widget: "HistogramWidget",
        title: str = "Histogram",
        parent: QWidget = None,
    ):
        """Wrap *histogram_widget* in a dockable container titled *title*."""
        super().__init__(parent)
        self._title = title
        self.histogram_widget = histogram_widget
        self._stats_dock = None

        self.setMinimumHeight(250)
        self.setMinimumWidth(300)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        layout.addWidget(histogram_widget, 1)

    def link_statistics_dock(self, stats_dock_widget):
        """Link a StatisticsDockWidget to delegate CSV export.

        Parameters
        ----------
        stats_dock_widget : StatisticsDockWidget
            The statistics widget for this histogram.
        """
        self._stats_dock = stats_dock_widget


class StatisticsDockWidget(QWidget):
    """Standalone dockable statistics table widget.

    Wraps Layer Statistics and Group Statistics collapsible sections,
    driven by data from a linked :class:`HistogramWidget`.

    Parameters
    ----------
    histogram_widget : HistogramWidget
        The histogram widget whose data drives the tables.
    title : str, optional
        Human-readable title, by default ``"Statistics"``.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        histogram_widget: "HistogramWidget",
        title: str = "Statistics",
        parent: QWidget = None,
    ):
        """Build the layer and group statistics tables for *histogram_widget*."""
        super().__init__(parent)
        self._title = title
        self.histogram_widget = histogram_widget

        self.setMinimumWidth(300)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(2)

        self.layer_stats_section = CollapsibleSection(
            "Layer Statistics", initially_collapsed=False, text_color="white"
        )
        self.layer_stats_table = StatisticsTableWidget()
        self.layer_stats_section.add_widget(self.layer_stats_table)
        main_layout.addWidget(self.layer_stats_section)

        self.group_stats_section = CollapsibleSection(
            "Group Statistics", initially_collapsed=False, text_color="white"
        )
        self.group_stats_table = StatisticsTableWidget()
        self.group_stats_section.add_widget(self.group_stats_table)
        main_layout.addWidget(self.group_stats_section)
        self.group_stats_section.setVisible(False)

        # Mirror of the histogram's per-label split. The table is where one
        # row per masked region is most often wanted, so the option is
        # offered here as well as in the histogram settings; both drive the
        # same state on the histogram widget.
        self.split_labels_checkbox = QCheckBox("Separate mask labels")
        self.split_labels_checkbox.setToolTip(
            "Show one row per label of the mask instead of one per layer. "
            "Shown when the analysed layers are masked with more than one "
            "label. The histogram follows, drawing one curve per label."
        )
        self.split_labels_checkbox.setVisible(False)
        self.split_labels_checkbox.toggled.connect(
            self._on_split_labels_toggled
        )
        main_layout.addWidget(self.split_labels_checkbox)

        self.export_csv_button = QPushButton("Export Table as CSV")
        self.export_csv_button.setMinimumWidth(140)
        self.export_csv_button.setEnabled(False)
        self.export_csv_button.clicked.connect(self._export_table_csv_impl)
        main_layout.addWidget(self.export_csv_button)

        main_layout.addStretch()

        histogram_widget.dataChanged.connect(self._update_statistics)

    def _on_split_labels_toggled(self, checked):
        """Separate the mask labels in the histogram that drives the table."""
        self.histogram_widget.split_by_mask_labels = checked

    def _sync_split_labels_checkbox(self):
        """Offer the split only while the analysed layers are masked."""
        hw = self.histogram_widget
        self.split_labels_checkbox.setVisible(hw.mask_label_split_available())
        if self.split_labels_checkbox.isChecked() != hw.split_by_mask_labels:
            self.split_labels_checkbox.blockSignals(True)
            self.split_labels_checkbox.setChecked(hw.split_by_mask_labels)
            self.split_labels_checkbox.blockSignals(False)

    def _shows_per_frame_rows(self):
        """True when the table should list one row per time-lapse frame."""
        hw = self.histogram_widget
        context = hw._frame_context
        return (
            context is not None
            and context.is_per_frame
            and hw.has_frame_source()
        )

    def _pooled_bins(self):
        """Bins spanning the whole acquisition, matching the histogram's."""
        hw = self.histogram_widget
        hist_range = hw.get_range() if hw._range_slider_enabled else None
        return pooled_histogram_bins(
            hw.frame_source_datasets(), hw.bins, hist_range
        )

    def _frame_statistics_rows(self):
        """Return per-frame rows plus the bins they were computed with."""
        from ._timelapse import build_frame_statistics_rows

        hw = self.histogram_widget
        bin_centers, bin_edges = self._pooled_bins()
        rows = build_frame_statistics_rows(
            hw.frame_source_datasets(),
            hw._frame_context,
            bin_edges,
            bin_centers,
        )
        return rows, bin_centers, bin_edges

    def _update_statistics(self):
        """Recompute the statistics tables from the histogram's data."""
        hw = self.histogram_widget
        self._sync_split_labels_checkbox()

        # Say what was measured in the column headers rather than leaving a
        # bare "Mean" that could be a lifetime, a fraction or an efficiency.
        quantity = hw.statistics_quantity_label()
        ranges = hw.series_ranges()
        for table in (self.layer_stats_table, self.group_stats_table):
            table.set_quantity_label(quantity)
            table.set_range_labels(ranges)
            # Counting the pixels inside a filter needs a filter.
            table.set_show_counts(bool(ranges))

        if self._shows_per_frame_rows():
            rows, _centers, _edges = self._frame_statistics_rows()
            if rows:
                self.layer_stats_table.update_frame_statistics(
                    rows, hw._frame_context.index
                )
                self.layer_stats_section.set_title("Statistics per Frame")
                self.layer_stats_section.setVisible(True)
                # Group statistics stay a pooled, per-layer concept.
                self.group_stats_section.setVisible(False)
                self.export_csv_button.setEnabled(True)
                return

        # With the mask labels separated the rows are regions of a layer,
        # not the layers themselves.
        self.layer_stats_section.set_title(
            "Label Statistics"
            if hw.mask_label_split_active()
            else "Layer Statistics"
        )

        has_multi = bool(hw._datasets)
        has_single = (
            hw._raw_valid_data is not None and len(hw._raw_valid_data) > 0
        )

        if has_multi:
            # With several quantities on screen the table widens instead of
            # repeating a row per quantity: one row per layer, one column
            # block per quantity.
            series_rows, series_names = hw.series_statistics_datasets()
            if series_rows:
                self.layer_stats_table.update_series_statistics(
                    series_rows,
                    series_names,
                    hw.bin_centers,
                    hw.bin_edges,
                    hw.series_statistics_totals(),
                )
            else:
                self.layer_stats_table.update_statistics(
                    hw._datasets,
                    hw.bin_centers,
                    hw.bin_edges,
                    hw.statistics_totals(),
                )
            self.layer_stats_section.setVisible(True)

            if hw._display_mode == "Grouped" and hw._group_assignments:
                # Groups pool their layers, never two series into one number.
                grouped_rows, series_names = (
                    hw.grouped_series_statistics_datasets()
                )
                if grouped_rows:
                    self.group_stats_table.update_series_statistics(
                        grouped_rows,
                        series_names,
                        hw.bin_centers,
                        hw.bin_edges,
                        hw.grouped_series_statistics_totals(),
                    )
                else:
                    self.group_stats_table.update_statistics(
                        hw.grouped_dataset_statistics(),
                        hw.bin_centers,
                        hw.bin_edges,
                        hw.grouped_dataset_totals(),
                    )
                self.group_stats_section.setVisible(True)
            else:
                self.group_stats_section.setVisible(False)
        elif has_single:
            pooled = hw._pooled_total(hw._datasets)
            self.layer_stats_table.update_statistics(
                {"Data": hw._raw_valid_data},
                hw.bin_centers,
                hw.bin_edges,
                {"Data": pooled} if pooled is not None else None,
            )
            self.layer_stats_section.setVisible(True)
            self.group_stats_section.setVisible(False)
        else:
            self.layer_stats_table.setRowCount(0)
            self.group_stats_table.setRowCount(0)
            self.layer_stats_section.setVisible(False)
            self.group_stats_section.setVisible(False)

        self.export_csv_button.setEnabled(has_multi or has_single)

    def _export_table_csv_impl(self):
        """Export the statistics to CSV, offering per-timepoint for stacks.

        For plain 2D data this writes the tables exactly as displayed. For a
        time-lapse the user is asked whether to export the current view, the
        whole acquisition pooled, or one row per timepoint.
        """
        export_mode = "current"
        if self.histogram_widget.has_frame_source():
            menu = QMenu(self)
            current_action = menu.addAction("Current view")
            pooled_action = menu.addAction("All timepoints pooled")
            per_frame_action = menu.addAction("Per timepoint")
            chosen = menu.exec_(
                self.export_csv_button.mapToGlobal(
                    self.export_csv_button.rect().bottomLeft()
                )
            )
            if chosen is None:
                return
            if chosen is pooled_action:
                export_mode = "pooled"
            elif chosen is per_frame_action:
                export_mode = "per_frame"
            del current_action

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Statistics as CSV",
            "",
            "CSV Files (*.csv)",
        )

        if not file_path:
            return

        if not file_path.endswith('.csv'):
            file_path += '.csv'

        if export_mode != "current":
            self._write_frame_statistics_to_csv(file_path, export_mode)
            return

        if self.layer_stats_section.isVisible():
            self._write_table_to_csv(self.layer_stats_table, file_path)

        if self.group_stats_section.isVisible():
            group_file = file_path.replace('.csv', '_groups.csv')
            self._write_table_to_csv(self.group_stats_table, group_file)

    def _write_frame_statistics_to_csv(self, file_path, export_mode):
        """Write pooled or per-timepoint statistics for the whole stack.

        Parameters
        ----------
        file_path : str
            Destination path.
        export_mode : {"pooled", "per_frame"}
            Whether to summarise the whole acquisition in one row per layer
            or to emit one row per timepoint per layer.
        """
        hw = self.histogram_widget
        datasets = hw.frame_source_datasets()
        # Bin over the whole acquisition so every frame's centre of mass is
        # computed on the same bins, matching the on-screen per-frame table.
        bin_centers, bin_edges = self._pooled_bins()

        if export_mode == "per_frame":
            rows, bin_centers, bin_edges = self._frame_statistics_rows()
        else:
            rows = [
                {
                    "Frame": "all",
                    "Name": name,
                    **compute_dataset_statistics(
                        data,
                        bin_centers=bin_centers,
                        bin_edges=bin_edges,
                        reference_count=hw.dataset_total(name),
                    ),
                }
                for name, data in datasets.items()
            ]

        # Match the on-screen headers, which name the quantity measured.
        quantity = hw.statistics_quantity_label()
        if quantity:
            rows = [
                {
                    (
                        key
                        if key in ("Frame", "Name")
                        else f"{quantity} {key}"
                    ): value
                    for key, value in row.items()
                }
                for row in rows
            ]

        write_rows_to_csv(file_path, rows, float_format="{:.4f}")

    def _write_table_to_csv(self, table: QTableWidget, file_path: str):
        """Write a QTableWidget to a CSV file.

        Parameters
        ----------
        table : QTableWidget
            The table widget to export.
        file_path : str
            Path to the output CSV file.
        """
        import csv

        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            headers = []
            for col in range(table.columnCount()):
                headers.append(table.horizontalHeaderItem(col).text())
            writer.writerow(headers)

            for row in range(table.rowCount()):
                row_data = []
                for col in range(table.columnCount()):
                    item = table.item(row, col)
                    row_data.append(item.text() if item else '')
                writer.writerow(row_data)


def natural_sort_key(path):
    """Generate a sort key for natural (human-friendly) ordering.

    Splits the basename into text and numeric parts so that e.g.
    ``img2.tif`` sorts before ``img10.tif``.

    Parameters
    ----------
    path : str
        File path.

    Returns
    -------
    list
        A list of strings and integers used as a sort key.
    """
    import re

    basename = os.path.basename(path)
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r'(\d+)', basename)
    ]


class FileOrderDialog(QDialog):
    """Dialog that lets the user review and reorder a list of files.

    The files are shown in a drag-and-drop list (internal move). The user can
    also use *Move Up* / *Move Down* buttons for keyboard-friendly control.
    Pressing *OK* returns the reordered list via :meth:`get_ordered_paths`.

    Parameters
    ----------
    file_paths : list of str
        The initial (auto-sorted) list of file paths.
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(
        self,
        file_paths,
        parent=None,
        initial_z_spacing=None,
        estimated_shape=None,
    ):
        """Build the reorderable file list for the given *file_paths*."""
        super().__init__(parent)
        self.setWindowTitle("Reorder Files for 3D Stack")
        self.setMinimumWidth(680)
        self.setMinimumHeight(400)

        self._paths = list(file_paths)
        self._estimated_shape = estimated_shape

        layout = QVBoxLayout(self)

        info_label = QLabel(
            "Files will be stacked in the order shown below "
            "(top = first slice). Drag and drop to reorder."
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.file_list.setDragEnabled(True)
        self.file_list.setAcceptDrops(True)
        self.file_list.viewport().setAcceptDrops(True)
        self.file_list.setDropIndicatorShown(True)
        self.file_list.setDragDropMode(QAbstractItemView.InternalMove)
        self.file_list.setDefaultDropAction(Qt.MoveAction)
        self._populate_list()
        layout.addWidget(self.file_list)

        shape_text = (
            str(tuple(self._estimated_shape))
            if self._estimated_shape is not None
            else "Unavailable"
        )
        self.shape_label = QLabel(f"Estimated output shape: {shape_text}")
        self.shape_label.setToolTip(
            "Estimated layer shape after reading. This can vary with reader "
            "options selected later."
        )
        layout.addWidget(self.shape_label)

        # Default axis labels
        def_labels = []
        if self._estimated_shape is not None:
            ndim = len(self._estimated_shape)
            if ndim == 2:
                def_labels = ["Y", "X"]
            elif ndim == 3:
                def_labels = ["Z", "Y", "X"]
            elif ndim == 4:
                def_labels = ["T", "Z", "Y", "X"]
            else:
                def_labels = [f"Axis {i}" for i in range(ndim)]

        labels_layout = QHBoxLayout()
        labels_layout.addWidget(QLabel("Axis labels (comma separated):"))
        self.axis_labels_edit = QLineEdit()
        self.axis_labels_edit.setText(
            ", ".join(def_labels) if def_labels else ""
        )
        self.axis_labels_edit.setToolTip(
            "Comma-separated labels for each axis."
        )
        labels_layout.addWidget(self.axis_labels_edit)
        labels_layout.addStretch()
        layout.addLayout(labels_layout)

        spacing_layout = QHBoxLayout()
        spacing_layout.addWidget(QLabel("Z spacing between slices (um):"))
        self.z_spacing_edit = QLineEdit()
        self.z_spacing_edit.setValidator(QDoubleValidator(0.0, 1e12, 8))
        self.z_spacing_edit.setToolTip(
            "Spacing for the first (Z) axis in micrometers (um). "
        )
        default_spacing = (
            1.0 if initial_z_spacing is None else initial_z_spacing
        )
        self.z_spacing_edit.setText(str(default_spacing))
        spacing_layout.addWidget(self.z_spacing_edit)
        spacing_layout.addStretch()
        layout.addLayout(spacing_layout)

        btn_layout = QHBoxLayout()

        self.move_up_btn = QPushButton("▲ Move Up")
        self.move_up_btn.clicked.connect(self._move_up)
        btn_layout.addWidget(self.move_up_btn)

        self.move_down_btn = QPushButton("▼ Move Down")
        self.move_down_btn.clicked.connect(self._move_down)
        btn_layout.addWidget(self.move_down_btn)

        btn_layout.addStretch()

        self.ok_btn = QPushButton("OK")
        self.ok_btn.clicked.connect(self.accept)
        btn_layout.addWidget(self.ok_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.cancel_btn)

        layout.addLayout(btn_layout)

    def _populate_list(self):
        """Fill the list widget with the current path order."""
        self.file_list.clear()
        for path in self._paths:
            item = QListWidgetItem(os.path.basename(path))
            item.setToolTip(path)
            item.setData(Qt.UserRole, path)
            item.setFlags(
                Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsDragEnabled
            )
            self.file_list.addItem(item)

    def _sync_paths_from_list(self):
        """Update internal path list from current list order."""
        ordered = []
        for row in range(self.file_list.count()):
            item = self.file_list.item(row)
            if item is None:
                continue
            path = item.data(Qt.UserRole) or item.toolTip()
            if path:
                ordered.append(path)
        self._paths = ordered

    def _move_up(self):
        """Move the selected file up by one position."""
        row = self.file_list.currentRow()
        if row <= 0:
            return
        item = self.file_list.takeItem(row)
        self.file_list.insertItem(row - 1, item)
        self.file_list.setCurrentRow(row - 1)
        self._sync_paths_from_list()

    def _move_down(self):
        """Move the selected file down by one position."""
        row = self.file_list.currentRow()
        if row < 0 or row >= self.file_list.count() - 1:
            return
        item = self.file_list.takeItem(row)
        self.file_list.insertItem(row + 1, item)
        self.file_list.setCurrentRow(row + 1)
        self._sync_paths_from_list()

    def get_ordered_paths(self):
        """Return the paths in the user-specified order.

        Returns
        -------
        list of str
            Ordered file paths.
        """
        self._sync_paths_from_list()
        return list(self._paths)

    def get_axis_order(self):
        """Axis reordering is not configurable in this dialog."""
        return None

    def get_axis_labels(self):
        """Return the axis labels entered by the user."""
        if not hasattr(self, 'axis_labels_edit'):
            return None
        text = self.axis_labels_edit.text().strip()
        if not text:
            return None
        return [lbl.strip() for lbl in text.split(",") if lbl.strip()]

    def get_z_spacing(self):
        """Return the Z spacing entered by the user."""
        text = self.z_spacing_edit.text().strip()
        try:
            value = float(text)
        except ValueError:
            return 1.0
        return value if value > 0 else 1.0


class TileLayoutDialog(QDialog):
    """Dialog to describe how a set of files tiles a larger image.

    The layout can come from three sources, offered in order of reliability:
    stage positions recorded in the files, indices encoded in the file names,
    or a manual specification. The manual mode is the one that covers
    partially filled mosaics, where each row holds a different number of
    tiles (``5, 7, 9, 9, 7, 5`` for a roughly circular sample, say); short
    rows are positioned according to the chosen alignment.

    A live map of the resulting arrangement is drawn so an incorrect
    traversal order or start corner is caught before the tiles are read.

    A mosaic may also be held entirely in one file, with its tiles stored
    along a dedicated dimension such as the mosaic axis of a Zeiss CZI. Pass
    the candidate axes as *tile_axes* and the dialog offers a choice of which
    one holds the tiles.

    Parameters
    ----------
    file_paths : list of str
        Tile paths, in acquisition order.
    parent : QWidget, optional
        Parent widget.
    tile_shape : tuple of int, optional
        ``(height, width)`` of a single tile, if already known.
    tile_axes : dict, optional
        Maps each axis that could hold tiles inside a file to its size, as
        returned by :func:`~napari_phasors._reader.probe_tile_axes`.
    tile_positions : sequence of tuple, optional
        Exact ``(y, x)`` pixel position of each tile, when the file records
        them. Offered as a layout source and selected by default, since
        measured positions beat any description of the arrangement.
    """

    def __init__(
        self,
        file_paths,
        parent=None,
        tile_shape=None,
        tile_axes=None,
        tile_positions=None,
    ):
        """Build the layout controls and the arrangement preview."""
        super().__init__(parent)
        self.setWindowTitle("Tile Layout")
        self.setMinimumWidth(620)

        self._paths = list(file_paths)
        self._base_tile_shape = tuple(tile_shape) if tile_shape else (0, 0)
        self._tile_shape = self._base_tile_shape
        self._tile_axes = dict(tile_axes or {})
        self._base_positions = (
            [tuple(position) for position in tile_positions]
            if tile_positions is not None
            else None
        )
        self._positions = list(self._base_positions or [])
        self._geometry = None

        layout = QVBoxLayout(self)

        layout.addWidget(
            make_experimental_warning(
                "Tiled mosaic stitching is new. Check the arrangement in the "
                "preview before stitching, and if a mosaic comes out "
                "misaligned, blended wrongly or runs out of memory, report it."
            )
        )

        info = QLabel(
            f"{len(self._paths)} file(s) selected. Describe how they tile "
            "the image. Rows may hold different numbers of tiles."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self._add_tile_axis_row(layout)
        self._add_binning_row(layout)

        source_layout = QHBoxLayout()
        source_layout.addWidget(QLabel("Layout from: "))
        self.source_combo = QComboBox()
        if self._base_positions is not None:
            self.source_combo.addItem(
                "Tile positions recorded in the file", "positions"
            )
        self.source_combo.addItem("Rows (manual)", "rows")
        self.source_combo.addItem("File names", "names")
        self.source_combo.addItem("Stage positions in files", "stage")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        source_layout.addWidget(self.source_combo)
        source_layout.addStretch()
        layout.addLayout(source_layout)

        # --- Manual rows -------------------------------------------------
        self.rows_widget = QWidget()
        rows_layout = QVBoxLayout(self.rows_widget)
        rows_layout.setContentsMargins(0, 0, 0, 0)

        spec_layout = QHBoxLayout()
        spec_layout.addWidget(QLabel("Tiles per row: "))
        self.rows_edit = QLineEdit()
        self.rows_edit.setPlaceholderText("e.g. 5, 7, 9, 9, 7, 5  or  3x9")
        self.rows_edit.setText(self._default_rows_spec())
        self.rows_edit.setToolTip(
            "Number of tiles in each row, separated by commas. "
            "'3x9' is shorthand for three rows of nine."
        )
        self.rows_edit.editingFinished.connect(self._refresh)
        spec_layout.addWidget(self.rows_edit)
        rows_layout.addLayout(spec_layout)

        options_layout = QHBoxLayout()
        options_layout.addWidget(QLabel("Order: "))
        self.traversal_combo = QComboBox()
        self.traversal_combo.addItems(["Raster", "Snake"])
        self.traversal_combo.setToolTip(
            "Raster restarts each row on the same side. Snake alternates "
            "direction, as most stage controllers do."
        )
        self.traversal_combo.currentIndexChanged.connect(self._refresh)
        options_layout.addWidget(self.traversal_combo)

        options_layout.addWidget(QLabel("Start: "))
        self.corner_combo = QComboBox()
        self.corner_combo.addItems(
            ["Top-left", "Top-right", "Bottom-left", "Bottom-right"]
        )
        self.corner_combo.currentIndexChanged.connect(self._refresh)
        options_layout.addWidget(self.corner_combo)

        options_layout.addWidget(QLabel("Short rows: "))
        self.alignment_combo = QComboBox()
        self.alignment_combo.addItems(["Center", "Left", "Right"])
        self.alignment_combo.setToolTip(
            "Where rows with fewer tiles sit relative to the longest row."
        )
        self.alignment_combo.currentIndexChanged.connect(self._refresh)
        options_layout.addWidget(self.alignment_combo)
        options_layout.addStretch()
        rows_layout.addLayout(options_layout)
        layout.addWidget(self.rows_widget)

        # --- File name pattern -------------------------------------------
        self.pattern_widget = QWidget()
        pattern_layout = QHBoxLayout(self.pattern_widget)
        pattern_layout.setContentsMargins(0, 0, 0, 0)
        pattern_layout.addWidget(QLabel("Pattern: "))
        self.pattern_edit = QLineEdit()
        self.pattern_edit.setText(r"(?P<row>\d+)\D+(?P<col>\d+)")
        self.pattern_edit.setToolTip(
            "Regular expression matched against each file name. Must define "
            "'row' and 'col' groups, or a single 'index' group."
        )
        self.pattern_edit.editingFinished.connect(self._refresh)
        pattern_layout.addWidget(self.pattern_edit)
        layout.addWidget(self.pattern_widget)
        self.pattern_widget.hide()

        # --- Overlap ------------------------------------------------------
        overlap_layout = QHBoxLayout()
        overlap_layout.addWidget(QLabel("Overlap Y (%): "))
        self.overlap_y_edit = QLineEdit("10")
        self.overlap_y_edit.setFixedWidth(60)
        self.overlap_y_edit.setValidator(QDoubleValidator(0.0, 90.0, 3))
        self.overlap_y_edit.editingFinished.connect(self._refresh)
        overlap_layout.addWidget(self.overlap_y_edit)

        overlap_layout.addWidget(QLabel("Overlap X (%): "))
        self.overlap_x_edit = QLineEdit("10")
        self.overlap_x_edit.setFixedWidth(60)
        self.overlap_x_edit.setValidator(QDoubleValidator(0.0, 90.0, 3))
        self.overlap_x_edit.editingFinished.connect(self._refresh)
        overlap_layout.addWidget(self.overlap_x_edit)

        overlap_layout.addWidget(QLabel("Blending: "))
        self.blend_combo = QComboBox()
        self.blend_combo.addItems(["Feather", "Average", "Sum counts"])
        self.blend_combo.setToolTip(
            "How intensity is combined where tiles overlap. Feather "
            "cross-fades for a seamless image; sum keeps the total photon "
            "counts. Phasor coordinates are the same either way."
        )
        overlap_layout.addWidget(self.blend_combo)
        overlap_layout.addStretch()
        layout.addLayout(overlap_layout)

        note = QLabel(
            "The overlap can be re-tuned, or estimated from the data, after "
            "the tiles have been read."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: grey;")
        layout.addWidget(note)

        # --- Preview ------------------------------------------------------
        self.preview = TileLayoutPreview()
        layout.addWidget(self.preview)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self.ok_btn = QPushButton("OK")
        self.ok_btn.clicked.connect(self.accept)
        btn_layout.addWidget(self.ok_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)

        self._refresh()

    def _add_tile_axis_row(self, layout):
        """Add the selector for the axis holding the tiles inside each file."""
        self.tile_axis_combo = None
        if not self._tile_axes:
            return

        from ._reader import describe_tile_axis

        row = QHBoxLayout()
        row.addWidget(QLabel("Tiles inside each file: "))

        self.tile_axis_combo = QComboBox()
        self.tile_axis_combo.addItem("One tile per file", None)
        for axis, size in self._tile_axes.items():
            self.tile_axis_combo.addItem(
                f"{describe_tile_axis(axis)} - {size} tiles", axis
            )
        # A file that carries a tile dimension almost always means the mosaic
        # lives inside it, so start on the most likely axis rather than
        # ignoring it.
        self.tile_axis_combo.setCurrentIndex(1)
        self.tile_axis_combo.setToolTip(
            "Dimension along which a single file stores its tiles, for "
            "example the mosaic axis of a CZI. Choose 'One tile per file' "
            "when each selected file holds one tile."
        )
        self.tile_axis_combo.currentIndexChanged.connect(
            self._on_tile_axis_changed
        )
        row.addWidget(self.tile_axis_combo)
        row.addStretch()
        layout.addLayout(row)

    def _add_binning_row(self, layout):
        """Add the spatial binning selector for large mosaics."""
        self.binning_combo = None
        if not self._base_tile_shape[0] or self._base_positions is None:
            return

        row = QHBoxLayout()
        row.addWidget(QLabel("Binning: "))
        self.binning_combo = QComboBox()
        for factor in (1, 2, 4, 8, 16):
            self.binning_combo.addItem(
                "None" if factor == 1 else f"{factor} x {factor}", factor
            )
        self.binning_combo.setToolTip(
            "Sum square blocks of pixels while reading. Binning adds photons "
            "together, so the phasor of a binned pixel is the "
            "photon-weighted phasor of the pixels it covers, and it cuts the "
            "memory a mosaic needs by the square of the factor."
        )
        row.addWidget(self.binning_combo)

        self.memory_label = QLabel("")
        self.memory_label.setStyleSheet("color: grey;")
        row.addWidget(self.memory_label)
        row.addStretch()
        layout.addLayout(row)

        # Start at a factor that keeps the stitched image manageable, rather
        # than at a setting that would try to allocate tens of gigabytes.
        # Set the value before connecting, since the rest of the dialog the
        # refresh needs does not exist yet.
        self.binning_combo.setCurrentIndex(
            self.binning_combo.findData(self._suggested_binning())
        )
        self._apply_binning()
        self.binning_combo.currentIndexChanged.connect(
            self._on_binning_changed
        )

    def _suggested_binning(self, budget_bytes=512 * 1024 * 1024):
        """Return the smallest binning whose canvas fits in *budget_bytes*.

        Sized against one float32 plane of the stitched canvas; blending
        needs several of those at once, so this stays conservative.
        """
        if self._base_positions is None or not self._base_tile_shape[0]:
            return 1
        for factor in (1, 2, 4, 8, 16):
            height, width = self._canvas_for_binning(factor)
            if height * width * 4 <= budget_bytes:
                return factor
        return 16

    def _canvas_for_binning(self, factor):
        """Return the stitched canvas size for a binning factor."""
        height = self._base_tile_shape[0] // factor
        width = self._base_tile_shape[1] // factor
        return (
            max(y // factor for y, _ in self._base_positions) + height,
            max(x // factor for _, x in self._base_positions) + width,
        )

    def get_binning(self):
        """Return the selected binning factor."""
        if self.binning_combo is None:
            return 1
        return int(self.binning_combo.currentData() or 1)

    def _apply_binning(self):
        """Rescale the tile size and positions to the current binning."""
        factor = self.get_binning()
        if self._base_positions is None:
            return
        self._tile_shape = (
            self._base_tile_shape[0] // factor,
            self._base_tile_shape[1] // factor,
        )
        self._positions = [
            (y // factor, x // factor) for y, x in self._base_positions
        ]
        if getattr(self, "memory_label", None) is not None:
            height, width = self._canvas_for_binning(factor)
            self.memory_label.setText(
                f"{height} x {width} px, "
                f"{height * width * 4 / (1024 ** 3):.2f} GB per plane"
            )

    def _on_binning_changed(self):
        """Rescale the layout after the binning factor changed."""
        self._apply_binning()
        self._refresh()

    def _on_tile_axis_changed(self):
        """Re-derive the tile count and refresh the layout."""
        self.rows_edit.setText(self._default_rows_spec())
        self._refresh()

    def get_tile_axis(self):
        """Return the selected tile axis, or ``None`` for one tile per file."""
        if self.tile_axis_combo is None:
            return None
        return self.tile_axis_combo.currentData()

    def _sources(self):
        """Return the tiles the current settings describe."""
        from ._stitching import TileSource

        axis = self.get_tile_axis()
        if axis is None:
            return [TileSource(path) for path in self._paths]

        count = int(self._tile_axes.get(axis, 1))
        return [
            TileSource(path, index)
            for path in self._paths
            for index in range(count)
        ]

    def _default_rows_spec(self):
        """Guess a square-ish arrangement to pre-fill the row specification."""
        count = len(self._sources())
        if count < 1:
            return ""
        side = int(round(count**0.5))
        # ``candidate`` walks down to 1, which divides every count, so the
        # loop always returns: a prime count simply becomes a single row.
        for candidate in range(side, 0, -1):
            if count % candidate == 0:
                rows, columns = candidate, count // candidate
                return f"{rows}x{columns}"

    def _on_source_changed(self, index):
        """Show the controls belonging to the selected layout source."""
        source = self.source_combo.currentData()
        self.rows_widget.setVisible(source == "rows")
        self.pattern_widget.setVisible(source == "names")
        self._refresh()

    def _overlaps(self):
        """Return the overlap fractions currently entered."""

        def _fraction(edit):
            try:
                return min(max(float(edit.text()) / 100.0, 0.0), 0.9)
            except ValueError:
                return 0.0

        return _fraction(self.overlap_y_edit), _fraction(self.overlap_x_edit)

    def _blend_mode(self):
        """Return the blend mode key for the current combobox selection."""
        return ("feather", "average", "sum")[self.blend_combo.currentIndex()]

    def _build_geometry(self):
        """Build the geometry for the current settings, or raise ValueError."""
        from ._stitching import (
            layout_from_filenames,
            layout_from_positions,
            layout_from_rows,
            layout_from_stage_positions,
        )

        overlap_y, overlap_x = self._overlaps()
        blend_mode = self._blend_mode()
        source = self.source_combo.currentData()
        tiles = self._sources()

        if source == "positions":
            if len(self._positions) != len(tiles):
                raise ValueError(
                    f"The file records {len(self._positions)} position(s) "
                    f"but {len(tiles)} tile(s) are selected. Choose the "
                    "matching tile axis, or another layout source."
                )
            return layout_from_positions(
                tiles,
                self._positions,
                tile_shape=self._tile_shape,
                blend_mode=blend_mode,
            )

        if source == "stage":
            geometry = layout_from_stage_positions(
                tiles,
                tile_shape=self._tile_shape,
                blend_mode=blend_mode,
            )
            if geometry is None:
                raise ValueError(
                    "Stage positions could not be read. Only OME-TIFF files "
                    "record them, one position per file; use another source."
                )
            return geometry

        row_kwargs = {
            "tiles_per_row": self.rows_edit.text(),
            "traversal": ("raster", "snake")[
                self.traversal_combo.currentIndex()
            ],
            "start_corner": (
                "top-left",
                "top-right",
                "bottom-left",
                "bottom-right",
            )[self.corner_combo.currentIndex()],
            "alignment": ("center", "left", "right")[
                self.alignment_combo.currentIndex()
            ],
        }

        if source == "names":
            return layout_from_filenames(
                tiles,
                pattern=self.pattern_edit.text(),
                tile_shape=self._tile_shape,
                overlap_y=overlap_y,
                overlap_x=overlap_x,
                blend_mode=blend_mode,
                **row_kwargs,
            )

        return layout_from_rows(
            tiles,
            tile_shape=self._tile_shape,
            overlap_y=overlap_y,
            overlap_x=overlap_x,
            blend_mode=blend_mode,
            **row_kwargs,
        )

    def _refresh(self):
        """Rebuild the geometry and redraw the preview."""
        try:
            self._geometry = self._build_geometry()
        except ValueError as error:
            self._geometry = None
            self.preview.set_geometry(None)
            self.status_label.setText(str(error))
            self.status_label.setStyleSheet("color: #d97b7b;")
            self.ok_btn.setEnabled(False)
            return

        # A layout built from recorded positions determines the overlap, so
        # show what was measured instead of leaving a stale typed value.
        if self.source_combo.currentData() == "positions":
            self.overlap_y_edit.setText(
                f"{self._geometry.overlap_y * 100:.2f}"
            )
            self.overlap_x_edit.setText(
                f"{self._geometry.overlap_x * 100:.2f}"
            )
        self.overlap_y_edit.setEnabled(
            self.source_combo.currentData() != "positions"
        )
        self.overlap_x_edit.setEnabled(
            self.source_combo.currentData() != "positions"
        )

        self.preview.set_geometry(self._geometry)
        placements = self._geometry.placements
        rows = len({placement.row for placement in placements})
        columns = len({placement.col for placement in placements})
        n_files = len({placement.path for placement in placements})
        source = (
            f"{len(placements)} tile(s)"
            if n_files == len(placements)
            else f"{len(placements)} tile(s) from {n_files} file(s)"
        )
        message = f"{source} in {rows} row(s), {columns} column position(s)."
        if self._tile_shape[0] and self._tile_shape[1]:
            canvas = self._geometry.canvas_shape()
            message += f" Stitched size: {canvas[0]} x {canvas[1]} px."
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color: grey;")
        self.ok_btn.setEnabled(True)

    def get_geometry(self):
        """Return the :class:`~napari_phasors._stitching.TileGeometry` built.

        Returns
        -------
        TileGeometry or None
            ``None`` if the current settings are invalid.
        """
        return self._geometry

    def get_ordered_paths(self):
        """Return the tile paths in placement order, with repeats."""
        if self._geometry is None:
            return list(self._paths)
        return self._geometry.paths

    def get_sources(self):
        """Return the tiles in placement order.

        Returns
        -------
        list of TileSource
            One entry per tile. A single multi-tile file yields several
            entries that share a path and differ by index.
        """
        if self._geometry is None:
            return self._sources()
        return self._geometry.sources


class TileLayoutPreview(QWidget):
    """Small map of a mosaic layout, drawn from a ``TileGeometry``.

    Each tile is drawn as a rectangle at its computed position and labelled
    with its position in the acquisition order, so an incorrect traversal or
    start corner is obvious at a glance.
    """

    def __init__(self, parent=None):
        """Create an empty preview."""
        super().__init__(parent)
        self._geometry = None
        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_geometry(self, geometry):
        """Set the geometry to draw, or ``None`` to clear the preview."""
        self._geometry = geometry
        self.update()

    def paintEvent(self, event):
        """Draw the tile rectangles scaled to fit the widget."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self._geometry is None or not self._geometry.placements:
            painter.setPen(QPen(QColor("#8a8a8a")))
            painter.drawText(
                self.rect(), Qt.AlignCenter, "No layout to preview"
            )
            painter.end()
            return

        geometry = self._geometry
        # The tile size is unknown until the files are read, so preview with
        # a nominal tile and let the overlap set the spacing.
        height, width = geometry.tile_shape
        if not height or not width:
            height = width = 100
            geometry = replace(geometry, tile_shape=(height, width))

        origins = geometry.origins()
        canvas_height, canvas_width = geometry.canvas_shape()
        if not canvas_height or not canvas_width:
            painter.end()
            return

        margin = 10
        scale = min(
            (self.width() - 2 * margin) / canvas_width,
            (self.height() - 2 * margin) / canvas_height,
        )
        offset_x = (self.width() - canvas_width * scale) / 2
        offset_y = (self.height() - canvas_height * scale) / 2

        font = painter.font()
        font.setPointSizeF(max(6.0, min(11.0, height * scale / 3.5)))
        painter.setFont(font)

        for index, (origin_y, origin_x) in enumerate(origins):
            rect = QRect(
                int(offset_x + origin_x * scale),
                int(offset_y + origin_y * scale),
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            )
            painter.setBrush(QColor(90, 140, 200, 60))
            painter.setPen(QPen(QColor("#5a8cc8"), 1))
            painter.drawRect(rect)
            painter.setPen(QPen(QColor("#c7c7c7")))
            painter.drawText(rect, Qt.AlignCenter, str(index + 1))

        painter.end()


def read_ome_tiff_settings(file_path):
    """Read the napari-phasors settings bundle from an OME-TIFF file.

    Extracts the frequency and any persisted ``napari_phasors_settings``
    stored in the OME description of a phasor OME-TIFF, returning them as a
    flat settings dictionary (the same structure stored under a layer's
    ``metadata['settings']``).

    Parameters
    ----------
    file_path : str
        Path to an OME-TIFF file written by napari-phasors.

    Returns
    -------
    dict
        Settings dictionary. Empty if the file contains no recognizable
        napari-phasors settings.
    """
    import html
    import json

    from phasorpy import io

    _, _, _, attrs = io.phasor_from_ometiff(file_path, harmonic='all')
    settings = {}
    if "frequency" in attrs:
        settings["frequency"] = attrs["frequency"]
    if "description" in attrs:
        try:
            description_str = html.unescape(attrs["description"])
            description = json.loads(description_str)
            if "napari_phasors_settings" in description:
                napari_phasors_settings = json.loads(
                    description["napari_phasors_settings"]
                )
                for key, value in napari_phasors_settings.items():
                    settings[key] = value
                # Expose the file's harmonics alongside the real settings so a
                # copied calibration can be matched to targets by harmonic.
                # Only added when napari-phasors settings exist, so a file
                # with no settings still reads back as empty.
                if attrs.get("harmonic") is not None:
                    settings.setdefault("harmonics", attrs["harmonic"])
        except (json.JSONDecodeError, KeyError):
            pass
    return settings


#: Citation for the reference fluorophore lifetimes returned by
#: :func:`reference_lifetimes`.
REFERENCE_LIFETIMES_SOURCE = (
    "ISS, Inc. — Lifetime Data of Selected Fluorophores. "
    "https://iss.com/resources#lifetime-data-of-selected-fluorophores"
)

#: Known fluorescence lifetimes of common calibration reference fluorophores,
#: as ``(name, lifetime_ns, solvent)`` tuples. Only fluorophores with a
#: well-defined single lifetime value are included. Values are taken from
#: :data:`REFERENCE_LIFETIMES_SOURCE`.
_REFERENCE_LIFETIMES = (
    ("ATTO 565", 3.4, "Water"),
    ("ATTO 655", 3.6, "Water"),
    ("Acridine Orange", 2.0, "PB pH 7.8"),
    ("Alexa Fluor 488", 4.1, "PB pH 7.4"),
    ("Alexa Fluor 546", 4.0, "PB pH 7.4"),
    ("Alexa Fluor 633", 3.2, "Water"),
    ("Alexa Fluor 647", 1.0, "Water"),
    ("Alexa Fluor 680", 1.2, "PB pH 7.5"),
    ("BODIPY FL", 5.7, "Methanol"),
    ("BODIPY TR-X", 5.4, "Methanol"),
    ("Coumarin 6", 2.5, "Ethanol"),
    ("CY3", 0.3, "PBS"),
    ("CY3.5", 0.5, "PBS"),
    ("CY3B", 2.8, "PBS"),
    ("CY5", 1.0, "PBS"),
    ("CY5.5", 1.0, "PBS"),
    ("DAPI", 0.16, "TRIS/EDTA"),
    ("DAPI + ssDNA", 1.88, "TRIS/EDTA"),
    ("DAPI + dsDNA", 2.20, "TRIS/EDTA"),
    ("Ethidium Bromide - no DNA", 1.6, "TRIS/EDTA"),
    ("Ethidium Bromide + ssDNA", 25.1, "TRIS/EDTA"),
    ("Ethidium Bromide + dsDNA", 28.3, "TRIS/EDTA"),
    ("FITC", 4.1, "PB pH 7.8"),
    ("Fluorescein", 4.0, "PB pH 7.5"),
    ("GFP", 3.2, "Buffer pH 8"),
    ("HPTS", 5.4, "PB pH 7.8"),
    ("Hoechst 33258 - no DNA", 0.2, "TRIS/EDTA"),
    ("Hoechst 33258 + ssDNA", 1.22, "TRIS/EDTA"),
    ("Hoechst 33258 + dsDNA", 1.94, "TRIS/EDTA"),
    ("Hoechst 33342 - no DNA", 0.35, "TRIS/EDTA"),
    ("Hoechst 33342 + ssDNA", 1.05, "TRIS/EDTA"),
    ("Hoechst 33342 + dsDNA", 2.21, "TRIS/EDTA"),
    ("Indocyanine Green", 0.52, "Water"),
    ("Lucifer Yellow", 5.7, "Water"),
    ("Oregon Green 488", 4.1, "Buffer pH 9"),
    ("Oregon Green 500", 2.18, "Buffer pH 2"),
    ("Prodan", 1.41, "Water"),
    ("Rhodamine 101", 4.32, "Water"),
    ("Rhodamine 110", 4.0, "Water"),
    ("Rhodamine 6G", 4.08, "Water"),
    ("Rhodamine B", 1.68, "Water"),
    ("Ru(bpy)2(dcpby)[PF6]2", 375.0, "Buffer pH 7"),
    ("Ru(bpy)3[PF6]2", 600.0, "Water"),
    ("SeTau-380-NHS", 32.5, "Water"),
    ("SeTau-404-NHS", 9.3, "Water"),
    ("SeTau-405-NHS", 9.3, "Water"),
    ("SeTau-425-NHS", 26.2, "Water"),
    ("Texas Red", 4.2, "Water"),
    ("TOTO-1", 2.2, "Water"),
    ("YOYO-1 no DNA", 2.1, "TRIS/EDTA"),
    ("YOYO-1 + ssDNA", 1.67, "TRIS/EDTA"),
    ("YOYO-1 + dsDNA", 2.3, "TRIS/EDTA"),
)


def reference_lifetimes():
    """Return known lifetimes of common calibration reference fluorophores.

    These values can be used as the ``reference_lifetime`` when calibrating a
    FLIM measurement against a homogeneous solution of a fluorophore with a
    known fluorescence lifetime. Only fluorophores with a well-defined single
    lifetime value are included.

    Data source
    -----------
    ISS, Inc. "Lifetime Data of Selected Fluorophores."
    https://iss.com/resources#lifetime-data-of-selected-fluorophores

    Returns
    -------
    list of dict
        One entry per fluorophore, sorted alphabetically by name, each with
        keys ``name`` (str), ``lifetime`` (float, ns) and ``solvent`` (str,
        the solution the reference is prepared in).
    """
    return [
        {"name": name, "lifetime": lifetime, "solvent": solvent}
        for name, lifetime, solvent in _REFERENCE_LIFETIMES
    ]


def compute_calibration_parameters(
    calibration_layer, frequency, reference_lifetime
):
    """Compute phase and modulation calibration parameters from a reference.

    Mirrors the calculation performed interactively by
    :class:`~napari_phasors.calibration_tab.CalibrationWidget`, but operates
    purely on layer metadata so it can be reused headlessly (e.g. batch
    processing).

    Parameters
    ----------
    calibration_layer : napari.layers.Image
        Reference layer with phasor metadata (``original_mean``,
        ``G_original``, ``S_original``, ``harmonics``).
    frequency : float
        Laser/modulation frequency in MHz.
    reference_lifetime : float
        Known lifetime of the calibration reference, in nanoseconds.

    Returns
    -------
    tuple of numpy.ndarray
        ``(phi_zero, mod_zero)`` correction parameters.
    """
    from phasorpy.lifetime import (
        phasor_from_lifetime,
        polar_from_reference_phasor,
    )
    from phasorpy.phasor import phasor_center

    metadata = calibration_layer.metadata
    calibration_mean = metadata["original_mean"]
    calibration_g = metadata["G_original"]
    calibration_s = metadata["S_original"]
    harmonics = metadata.get("harmonics")

    _, measured_re, measured_im = phasor_center(
        calibration_mean, calibration_g, calibration_s
    )

    harmonics_array = np.atleast_1d(harmonics)
    known_re, known_im = phasor_from_lifetime(
        frequency * harmonics_array, reference_lifetime
    )
    phi_zero, mod_zero = polar_from_reference_phasor(
        measured_re, measured_im, known_re, known_im
    )
    return phi_zero, mod_zero


def _normalize_harmonics(values):
    """Return ``values`` as a flat list of plain ints (best effort).

    Harmonics read from metadata are often numpy integers; converting to
    Python ints keeps dict lookups and user-facing messages clean (``2``
    rather than ``np.int64(2)``).
    """
    result = []
    for value in np.ravel(np.atleast_1d(values)):
        try:
            result.append(int(value))
        except (TypeError, ValueError):
            result.append(value)
    return result


def apply_calibration_correction(
    layer, phi_zero, mod_zero, calibration_harmonics=None
):
    """Apply a phasor calibration correction to a layer in place.

    Applies the polar correction ``(phi_zero, mod_zero)`` to both the
    original and current phasor coordinates of ``layer`` and records the
    calibration parameters in ``layer.metadata['settings']``.

    Parameters
    ----------
    layer : napari.layers.Image
        Layer with phasor metadata to calibrate.
    phi_zero : float or numpy.ndarray
        Phase correction parameter (per harmonic).
    mod_zero : float or numpy.ndarray
        Modulation correction parameter (per harmonic).
    calibration_harmonics : sequence of int, optional
        The harmonic each ``phi_zero`` / ``mod_zero`` value corresponds to.
        When given, the correction is matched to the layer's harmonics *by
        value*: only the calibration for the harmonics the layer actually has
        is applied (e.g. a ``[1, 2]`` calibration applied to a single-harmonic
        ``[1]`` file uses just the harmonic-1 correction). A :class:`ValueError`
        is raised if the layer needs a harmonic the calibration does not cover.
        When ``None`` (calibration harmonics unknown), the values are treated
        positionally and must match the layer's harmonic count.
    """
    from phasorpy.phasor import phasor_transform

    metadata = layer.metadata
    harmonics = _normalize_harmonics(metadata.get("harmonics"))
    g_original = metadata["G_original"]
    s_original = metadata["S_original"]
    g_current = metadata["G"]
    s_current = metadata["S"]

    if np.ndim(phi_zero) > 0:
        phi_arr = np.ravel(np.asarray(phi_zero, dtype=float))
        mod_arr = np.ravel(np.asarray(mod_zero, dtype=float))

        cal_harmonics = None
        if calibration_harmonics is not None:
            cal_harmonics = _normalize_harmonics(calibration_harmonics)
            # Ignore inconsistent labels and fall back to positional matching.
            if len(cal_harmonics) != len(phi_arr):
                cal_harmonics = None

        if cal_harmonics is not None:
            # Match by harmonic value: keep only the calibration for the
            # harmonics this file actually has, and error if any file harmonic
            # is not covered by the calibration.
            phi_map = dict(zip(cal_harmonics, phi_arr, strict=True))
            mod_map = dict(zip(cal_harmonics, mod_arr, strict=True))
            missing = [h for h in harmonics if h not in phi_map]
            if missing:
                raise ValueError(
                    f"the calibration does not include harmonic(s) {missing} "
                    f"needed by this file (calibration covers harmonics "
                    f"{cal_harmonics}). Recompute or copy a calibration that "
                    "includes these harmonics."
                )
            phi_sel = np.array([phi_map[h] for h in harmonics], dtype=float)
            mod_sel = np.array([mod_map[h] for h in harmonics], dtype=float)
        else:
            # Calibration harmonics unknown: require a positional 1:1 match so
            # a genuine mismatch is reported instead of silently misaligning.
            if len(phi_arr) != len(harmonics):
                raise ValueError(
                    f"calibration has {len(phi_arr)} harmonic(s) but this "
                    f"file has {len(harmonics)} ({harmonics}). Use the same "
                    "harmonics for the calibration reference and the files "
                    "being processed (the 'Harmonics' field), or "
                    "recompute/copy the calibration for these harmonics."
                )
            phi_sel = phi_arr
            mod_sel = mod_arr

        if g_original.ndim > 1:
            spatial_dims = g_original.ndim - 1
            expand_shape = (slice(None),) + (None,) * spatial_dims
            phi_expanded = phi_sel[expand_shape]
            mod_expanded = mod_sel[expand_shape]
        else:
            phi_expanded = phi_sel
            mod_expanded = mod_sel
        stored_phase = phi_sel.tolist()
        stored_modulation = mod_sel.tolist()
    else:
        phi_expanded = phi_zero
        mod_expanded = mod_zero
        stored_phase = float(phi_zero)
        stored_modulation = float(mod_zero)

    real_original, imag_original = phasor_transform(
        g_original, s_original, phi_expanded, mod_expanded
    )
    real, imag = phasor_transform(
        g_current, s_current, phi_expanded, mod_expanded
    )

    metadata["G_original"] = real_original
    metadata["S_original"] = imag_original
    metadata["G"] = real
    metadata["S"] = imag

    settings = metadata.setdefault("settings", {})
    settings["calibration_phase"] = stored_phase
    settings["calibration_modulation"] = stored_modulation
    settings["calibrated"] = True
