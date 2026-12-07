import ast
import contextlib
import copy
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import (
    LinearSegmentedColormap,
    ListedColormap,
    PowerNorm,
)
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.transforms import Affine2D
from napari.layers import Image, Labels
from napari.utils import DirectLabelColormap
from napari.utils.colormaps import (
    Colormap,
    ensure_colormap,
)
from napari.utils.notifications import show_error, show_info, show_warning
from phasorpy.component import (
    phasor_component_concentration,
    phasor_component_fit,
    phasor_component_fraction,
)
from phasorpy.lifetime import (
    phasor_from_lifetime,
    phasor_semicircle_intersect,
    phasor_to_normal_lifetime,
)
from phasorpy.phasor import phasor_center
from qtpy.QtCore import QRectF, Qt, QTimer
from qtpy.QtGui import QColor, QKeySequence, QPainter, QShortcut
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ._mapping_filters import (
    COMPONENT_FRACTION,
    EXCLUDE,
    ComponentFilterList,
    MetricContext,
    baseline_arrays,
    combined_mask,
    compute_metric,
    filter_display_name,
    get_filters,
    has_component_positions,
    kept_fraction,
    normalize_filters,
    range_mask,
    rebuild_layer_from_filters,
    select_harmonic,
    serialize_filter_applies,
    set_filters,
)
from ._parallel import parallel_map, parallel_rowwise
from ._settings_store import replace_keyed_entries, settings_equal
from ._timelapse import slice_datasets
from ._utils import (
    BUILTIN_COLORMAP_NAMES,
    AutoUpdateMixin,
    CheckableComboBox,
    HistogramWidget,
    analysis_layer_name,
    analysis_section_stylesheet,
    batched_layer_updates,
    component_analysis_label,
    concentration_analysis_label,
    is_component_fit_label,
    make_section,
    parse_component_analysis_label,
    parse_concentration_analysis_label,
    phasor_layer_base_name,
    required_component_harmonics,
    set_layer_visible,
    setup_primary_button,
    split_analysis_layer_name,
)
from .selection_tab import ClickableFrame

if TYPE_CHECKING:
    import napari

COMPONENT_CARD_STYLE = (
    "QFrame#componentCard, QFrame#componentRow {"
    "  border: 1px solid rgba(128, 128, 128, 0.3);"
    "  border-radius: 4px;"
    "  background-color: rgba(255, 255, 255, 0.02);"
    "}"
    "QFrame#componentCard:hover, QFrame#componentRow:hover {"
    "  border: 1px solid rgba(128, 128, 128, 0.55);"
    "}"
    'QFrame#componentCard[selected="true"], QFrame#componentRow[selected="true"] {'
    "  border: 1px solid rgba(30, 144, 255, 0.85);"
    "  background-color: rgba(30, 144, 255, 0.06);"
    "}"
    "QFrame#componentCard QLineEdit {"
    "  font-weight: 600;"
    "}"
    "QPushButton#componentRemoveBtn {"
    "  background: transparent;"
    "  border: none;"
    "  color: rgba(200, 200, 200, 0.7);"
    "  font-size: 15px;"
    "  font-weight: bold;"
    "  padding: 0px;"
    "  border-radius: 3px;"
    "}"
    "QPushButton#componentRemoveBtn:hover {"
    "  color: #ff5555;"
    "  background: rgba(255, 85, 85, 0.15);"
    "}"
    "QPushButton#componentRemoveBtn:disabled {"
    "  color: rgba(128, 128, 128, 0.25);"
    "}"
)

# Tooltips for the per-card "Show in histogram and statistics" toggle.
HISTOGRAM_TOGGLE_TOOLTIP = (
    "Show this component's fraction data in the histogram and statistics "
    "docks. Check several components to compare them in one plot."
)
HISTOGRAM_TOGGLE_DISABLED_TOOLTIP = (
    "Run a component analysis to plot this component's fraction data in "
    "the histogram and statistics docks."
)

#: One labels layer per component, painting the pixels that component's own
#: fraction filter keeps.
LABELS_PER_COMPONENT = "One layer per component"
#: A single labels layer naming each surviving pixel's dominant component.
LABELS_DOMINANT = "Single layer, dominant component"
#: The two labels layouts, in menu order.
LABELS_MODES = (LABELS_PER_COMPONENT, LABELS_DOMINANT)
#: Metadata key tagging a labels layer this tab owns, so it is found again
#: after the user has renamed it.
COMPONENT_LABELS_TAG = 'phasor_component_labels'
#: What the swatch on a component card offers.
COMPONENT_COLOR_TOOLTIP = (
    "Colour of this component: the tint of its fraction filter card and the "
    "colour of the pixels it paints in a labels layer.\n"
    "Click to choose another one."
)

#: Analysis method turning a two-component mixture into absolute
#: concentrations, calibrated on a solution of one of the components.
ABSOLUTE_CONCENTRATION = "Absolute Concentration"
#: Series name (and layer name prefix) of the summed concentration of both
#: components.
TOTAL_CONCENTRATION = "Total"
#: Units offered for a reference concentration; any other text can be typed.
CONCENTRATION_UNITS = ("mM", "µM", "nM", "M")
#: Reference-solution entry meaning its intensity and phasor are typed in.
MANUAL_REFERENCE = "Manual values"
#: Default colormap of the total-concentration layers; each component's
#: concentration uses that component's own colormap.
TOTAL_CONCENTRATION_COLORMAP = "viridis"
#: Default colormap of a derived parameter's layers.
PARAMETER_COLORMAP = "turbo"
#: numpy functions a derived parameter's formula may call.
PARAMETER_FUNCTIONS = {
    name: getattr(np, name)
    for name in ('abs', 'sqrt', 'exp', 'log', 'log10', 'minimum', 'maximum')
}
#: Formulas of the Presets menu, as ``(menu text, name, formula)``. They are
#: written with fraction variables; in an absolute concentration they are
#: offered with concentration ones.
PARAMETER_PRESETS = (
    ("Ratio: f1 / f2", "Ratio", "f1 / f2"),
    ("Share of the second: f2 / (f1 + f2)", "Share", "f2 / (f1 + f2)"),
    ("Intensity weighted: f1 * I", "Weighted", "f1 * I"),
)
#: Syntax a formula may use: arithmetic on numbers, variables and calls.
_PARAMETER_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _as_hex(color):
    """Return *color* as a ``#rrggbb`` string, or ``None`` if unusable."""
    if color is None:
        return None
    try:
        return mcolors.to_hex(color)
    except (ValueError, TypeError):
        return None


def _stored_colormap(colormap):
    """Return the ``(name, colors)`` a fraction layer's colormap is stored as.

    A colormap is stored by name only when that name is sure to mean the
    same colours in another session; otherwise by its colours.
    """
    name = getattr(colormap, 'name', 'custom')
    if name in BUILTIN_COLORMAP_NAMES:
        return name, None
    return None, np.asarray(colormap.colors).tolist()


def _colormap_from_stored(entry, layer_name):
    """Return the colormap stored in *entry*, or ``None`` if there is none.

    ``None`` leaves the fraction layer *layer_name* with the analysis's
    default colormap. So does a name napari cannot find, with a warning:
    older versions stored some custom colormaps by a name only the session
    that used it knew.
    """
    colors = entry.get('colormap_colors')
    if colors is not None:
        return Colormap(
            colors=np.asarray(colors),
            name=entry.get('colormap_name') or 'custom',
        )
    name = entry.get('colormap_name')
    if not name:
        return None
    try:
        ensure_colormap(name)
    except KeyError:
        show_warning(
            f"Colormap '{name}' stored for '{layer_name}' is not available "
            "in this session; the default colormap is shown instead."
        )
        return None
    return name


def _params_token(value):
    """Return *value* as something a cache can be keyed by.

    The parameters are plain settings -- numbers, strings, positions read
    back as lists or as arrays -- so they only have to be made hashable,
    dicts included.
    """
    if isinstance(value, dict):
        return tuple(
            sorted(
                (str(key), _params_token(item)) for key, item in value.items()
            )
        )
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(_params_token(item) for item in value)
    return value


def _label_color_dict(indices, colors):
    """Return the ``{label: RGBA}`` colour map of a labels layer.

    Components keep the label ``index + 1`` whichever layout is drawn, so a
    component is the same colour in the per-component layers and in the
    combined one. Unlabelled pixels are transparent rather than black, so
    the image underneath stays visible.
    """
    color_dict = {None: (0.0, 0.0, 0.0, 0.0)}
    fallback = plt.cm.tab10.colors
    for position, index in enumerate(indices):
        color = colors.get(index)
        if color is None:
            color = fallback[position % len(fallback)]
        color_dict[index + 1] = tuple(float(v) for v in mcolors.to_rgba(color))
    return color_dict


def component_label_map(index, keep, measurable):
    """Return the labels map painting one component's kept pixels.

    Parameters
    ----------
    index : int
        Zero-based component index; the label painted is ``index + 1``, so
        the value is stable no matter which components are being drawn.
    keep : np.ndarray
        Boolean map of the pixels this component's criterion keeps.
    measurable : np.ndarray
        Boolean map of the pixels that carry data at all.

    Returns
    -------
    np.ndarray
        ``uint16`` label map; 0 everywhere the component is not kept.
    """
    labels = np.zeros(np.shape(measurable), dtype=np.uint16)
    labels[measurable & keep] = index + 1
    return labels


def dominant_component_label_map(fractions, keep, measurable):
    """Return the labels map naming each kept pixel's dominant component.

    A pixel is labelled only when *every* criterion keeps it -- the same
    pixels that still carry phasor coordinates -- and takes the label of the
    component it holds the most of.

    Parameters
    ----------
    fractions : dict
        ``{component_index: fraction map}``. A component with no fraction
        map cannot win a pixel and is simply left out.
    keep : dict
        ``{component_index: boolean map}`` of the pixels each component's own
        criterion keeps.
    measurable : np.ndarray
        Boolean map of the pixels that carry data at all.

    Returns
    -------
    np.ndarray
        ``uint16`` label map; 0 where no component wins the pixel.
    """
    indices = sorted(
        index for index, data in fractions.items() if data is not None
    )
    labels = np.zeros(np.shape(measurable), dtype=np.uint16)
    if not indices:
        return labels

    kept = np.array(measurable, dtype=bool)
    for index in keep:
        kept = kept & keep[index]
    if not kept.any():
        return labels

    stacked = np.stack(
        [np.asarray(fractions[i], dtype=float) for i in indices]
    )
    # A pixel with no fraction for a component cannot be won by it, but must
    # not drag the whole pixel down either: -inf loses every comparison.
    with np.errstate(invalid='ignore'):
        stacked = np.where(np.isfinite(stacked), stacked, -np.inf)
    winner = np.argmax(stacked, axis=0)
    # Every fraction missing means nothing to name the pixel after.
    undecided = ~np.isfinite(stacked).any(axis=0)
    lookup = np.array([index + 1 for index in indices], dtype=np.uint16)
    labels[kept] = lookup[winner[kept]]
    labels[undecided] = 0
    return labels


def _fit_components(mean, real, imag, component_g, component_s):
    """Fit component fractions, splitting a large image across threads.

    ``phasor_component_fit`` solves each pixel independently, so running it
    on row bands concurrently gives the same answer as one call over the
    whole image. Images too small to be worth splitting go straight through.
    """
    return parallel_rowwise(
        lambda m, r, i: phasor_component_fit(
            m, r, i, component_g, component_s
        ),
        mean,
        real,
        imag,
    )


def _finite_or_nan(values):
    """Return *values* with every non-finite entry replaced by NaN, in place.

    The model divides by the distance between the calibrated component and
    a point derived from each pixel, which vanishes for some phasors. An
    infinite concentration is not a measurement, and it would also stretch
    every display range to nothing.
    """
    values = np.asarray(values, dtype=float)
    values[~np.isfinite(values)] = np.nan
    return values


def component_concentrations(
    mean,
    real,
    imag,
    component_real,
    component_imag,
    reference,
    reference_concentration,
    brightness_ratio=None,
):
    """Return absolute concentrations of a two-component mixture per pixel.

    Wraps :func:`phasorpy.component.phasor_component_concentration`: the
    first component is the calibrated one, whose pure solution at
    *reference_concentration* was measured as *reference*. The model is
    evaluated pixel by pixel, so large images are split into row bands on
    threads with a bit-identical result.

    Parameters
    ----------
    mean, real, imag : np.ndarray
        Intensity and phasor coordinates of the sample, one harmonic.
    component_real, component_imag : sequence of float
        ``(calibrated, other)`` component coordinates.
    reference : tuple of float
        ``(mean, real, imag)`` of the calibration solution.
    reference_concentration : float
        Known concentration of the calibration solution; the results share
        its units.
    brightness_ratio : float, optional
        Molecular brightness of the other component relative to the
        calibrated one. When given, the other component's concentration and
        the total are returned as well.

    Returns
    -------
    tuple
        ``(first, second, total)``; ``second`` and ``total`` are ``None``
        without *brightness_ratio*. Non-finite values are NaN.

    Raises
    ------
    ValueError
        When phasorpy rejects the model inputs (equal component G, a
        non-positive reference, a degenerate calibration line, ...).
    """
    reference_mean, reference_real, reference_imag = reference

    def kernel(m, r, i):
        with np.errstate(divide='ignore', invalid='ignore'):
            result = phasor_component_concentration(
                m,
                r,
                i,
                component_real,
                component_imag,
                reference_mean,
                reference_real,
                reference_imag,
                reference_concentration,
                brightness_ratio=brightness_ratio,
            )
        if brightness_ratio is None:
            return _finite_or_nan(result)
        first, second = (_finite_or_nan(values) for values in result)
        return first, second, first + second

    result = parallel_rowwise(kernel, mean, real, imag)
    if brightness_ratio is None:
        return result, None, None
    return result


def parameter_analysis_label(name):
    """Return the bracket label of a derived parameter's layer."""
    return f"(Parameter) {name}"


def parse_parameter_analysis_label(label):
    """Return the parameter name of a parameter label, else ``None``."""
    prefix = parameter_analysis_label("")
    if label and label.startswith(prefix) and len(label) > len(prefix):
        return label[len(prefix) :]
    return None


def compile_parameter(expression, names):
    """Compile a derived parameter's formula, or raise ``ValueError``.

    Only arithmetic on numbers, the variables in *names* and the functions
    of :data:`PARAMETER_FUNCTIONS` is accepted, so evaluating the result
    cannot run anything else. Numbers are made floats, so a power of large
    integers overflows at once instead of computing a huge integer.
    """
    try:
        tree = ast.parse(expression.strip(), mode='eval')
    except SyntaxError:
        raise ValueError("The formula is not valid.") from None
    for node in ast.walk(tree):
        if not isinstance(node, _PARAMETER_NODES):
            raise ValueError("Only + - * / ** and functions are allowed.")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in PARAMETER_FUNCTIONS
            or node.keywords
        ):
            raise ValueError(
                "Functions allowed: " + ", ".join(PARAMETER_FUNCTIONS) + "."
            )
        if isinstance(node, ast.Name) and not (
            node.id in names or node.id in PARAMETER_FUNCTIONS
        ):
            raise ValueError(f"Unknown variable '{node.id}'.")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(
                node.value, int | float
            ):
                raise ValueError("Only numbers can be written as constants.")
            node.value = float(node.value)
    return compile(tree, '<parameter>', 'eval')


def evaluate_parameter(code, variables, shape):
    """Return the map of a compiled formula on *variables*' arrays.

    Pixels where the result is not finite (a division by zero, the log of
    a negative number) are ``NaN``, so they are left out of the histogram
    and the statistics as filtered pixels are.
    """
    namespace = {'__builtins__': {}, **PARAMETER_FUNCTIONS, **variables}
    with np.errstate(all='ignore'):
        values = np.asarray(eval(code, namespace), dtype=float)  # noqa: S307
    values = np.broadcast_to(values, shape).copy()
    values[~np.isfinite(values)] = np.nan
    return values


def harmonic_plane(layer, harmonic):
    """Return *layer*'s ``(real, imag)`` phasor plane at *harmonic*.

    Returns ``(None, None)`` when the layer has no phasor data or never
    computed that harmonic, rather than silently falling back to another
    one: a concentration is only meaningful at the harmonic its components
    and reference were placed at.
    """
    g_array = layer.metadata.get('G')
    s_array = layer.metadata.get('S')
    if g_array is None or s_array is None:
        return None, None
    g_array = np.asarray(g_array)
    s_array = np.asarray(s_array)
    if g_array.ndim <= np.ndim(layer.data):
        return g_array, s_array
    harmonics = layer.metadata.get('harmonics')
    if harmonics is None:
        return None, None
    match = np.where(np.atleast_1d(harmonics) == harmonic)[0]
    if match.size == 0 or match[0] >= g_array.shape[0]:
        return None, None
    return g_array[match[0]], s_array[match[0]]


def phasor_reference_from_layer(layer, harmonic):
    """Return the calibration solution's ``(mean, real, imag)`` from *layer*.

    The mean intensity and phasor center of the layer's current (filtered,
    thresholded, calibrated) data at *harmonic*, which is how the reference
    of an absolute concentration is measured. Returns ``None`` when the
    layer has no usable phasor data there.
    """
    real, imag = harmonic_plane(layer, harmonic)
    if real is None:
        return None
    mean = np.asarray(layer.data, dtype=float)
    if mean.shape != np.shape(real):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        values = tuple(float(v) for v in phasor_center(mean, real, imag))
    if not all(np.isfinite(values)) or values[0] <= 0:
        return None
    return values


@dataclass
class ComponentState:
    idx: int
    dot: any = None
    text: any = None
    name_edit: QLineEdit | None = None
    lifetime_edit: QLineEdit | None = None
    g_edit: QLineEdit | None = None
    s_edit: QLineEdit | None = None
    select_button: QPushButton | None = None
    number_label: QLabel | None = None
    text_offset: tuple[float, float] = (0.02, 0.02)
    label: str = "Component"
    # Layer names last used to compute the phasor center for this component.
    phasor_center_layers: list[str] = field(default_factory=list)
    card_frame: any = None
    row_frame: any = None
    name_label: QLabel | None = None
    coords_label: QLabel | None = None
    remove_button: QPushButton | None = None
    color_button: QPushButton | None = None
    detail_widget: QWidget | None = None
    histogram_checkbox: QCheckBox | None = None
    ui_elements: dict = field(default_factory=dict)


class ColorActionWidget(QLabel):
    """A menu entry drawn in *color* that triggers *action* when clicked.

    Accepts the colour as a ``QColor``, an RGB(A) sequence in either 0-1 or
    0-255 range, or any value with a usable string form.
    """

    def __init__(self, text, color, action, parent=None):
        """Build the label for *action*, styled in *color*."""
        super().__init__(text, parent)
        self.action = action

        # Determine CSS color representation
        css_color = "black"
        if color is not None:
            if hasattr(color, 'name'):
                css_color = color.name()
            elif hasattr(color, 'getRgb'):
                r, g, b, a = color.getRgb()
                css_color = f"rgba({r}, {g}, {b}, {a/255.0})"
            elif (
                isinstance(color, (tuple, list, np.ndarray))
                and len(color) >= 3
            ):
                if all(
                    isinstance(c, (float, np.float32, np.float64))
                    for c in color[:3]
                ) and any(c <= 1.0 for c in color[:3]):
                    r, g, b = [int(c * 255) for c in color[:3]]
                    a = float(color[3]) if len(color) > 3 else 1.0
                    css_color = f"rgba({r}, {g}, {b}, {a})"
                else:
                    r, g, b = color[:3]
                    a = float(color[3]) if len(color) > 3 else 255.0
                    css_color = f"rgba({r}, {g}, {b}, {a/255.0})"
            else:
                css_color = str(color)

        self.setStyleSheet(f"""
            QLabel {{
                color: {css_color};
                font-weight: bold;
                padding: 6px 20px;
                background-color: transparent;
                font-size: 11px;
            }}
            QLabel:hover {{
                background-color: #3b82f6;
                color: white;
            }}
        """)
        self.setMouseTracking(True)

    def mouseReleaseEvent(self, event):
        """Trigger the action on left-click and close the enclosing menu."""
        if event.button() == Qt.LeftButton:
            self.action.trigger()
            parent = self.parent()
            while parent:
                if isinstance(parent, QMenu):
                    parent.close()
                    break
                parent = parent.parent()


class CenterFillSlider(QSlider):
    """Horizontal slider whose colored fill originates from the center (0).

    A standard :class:`QSlider` fills its groove from the minimum edge to the
    handle, which is misleading for a signed value centered at zero. This
    subclass paints the fill from the zero position to the handle instead, so
    dragging left of centre reads as negative and right as positive.
    """

    fill_color = QColor("#3b82f6")

    def __init__(self, *args, **kwargs):
        """Build the slider and neutralise Qt's default groove fill."""
        super().__init__(*args, **kwargs)
        # Neutralise the default directional groove fill so only the
        # centre-anchored fill drawn below is visible.
        self.setStyleSheet("""
            QSlider::groove:horizontal {
                height: 4px;
                background: #c7ccd4;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal,
            QSlider::add-page:horizontal {
                background: #c7ccd4;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                width: 12px;
                margin: -5px 0;
                border-radius: 6px;
                background: #6b7280;
            }
            """)

    def paintEvent(self, event):
        """Draw the slider, then the fill spanning zero to the handle."""
        super().paintEvent(event)
        span = self.maximum() - self.minimum()
        if span == 0:
            return

        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self
        )
        handle = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self
        )

        handle_w = handle.width()
        available = groove.width() - handle_w
        zero_pos = self.style().sliderPositionFromValue(
            self.minimum(), self.maximum(), 0, available, opt.upsideDown
        )
        zero_x = groove.x() + handle_w / 2.0 + zero_pos
        handle_x = handle.center().x()

        groove_thickness = 4.0
        center_y = groove.y() + groove.height() / 2.0
        left = min(zero_x, handle_x)
        right = max(zero_x, handle_x)
        rect = QRectF(
            left,
            center_y - groove_thickness / 2.0,
            max(0.0, right - left),
            groove_thickness,
        )

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(rect, self.fill_color)
        painter.end()


class PhasorCenterSelectionDialog(QDialog):
    """Dialog to choose which image layers a phasor center is computed from."""

    def __init__(self, layers, parent=None, preselected=None):
        """Build the dialog offering *layers*, checking *preselected* ones.

        Nothing is checked by default, so a component with no prior
        selection starts empty.
        """
        super().__init__(parent)
        self.setWindowTitle("Select Phasor Center Layers")
        self.setMinimumWidth(520)
        self.resize(520, 150)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(12)

        info_label = QLabel(
            "Select the image layer(s) to calculate the phasor center from:"
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("font-size: 11px; color: #555555;")
        layout.addWidget(info_label)

        self.layer_combo = CheckableComboBox(
            placeholder="Select layers...",
            parent=self,
            enable_primary_layer=False,
        )
        self.layer_combo.addItems(layers)

        if preselected:
            checked = [name for name in preselected if name in layers]
            if checked:
                self.layer_combo.setCheckedItems(checked)

        layout.addWidget(self.layer_combo)

        layout.addSpacing(4)

        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        layout.addWidget(button_box)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        self.setLayout(layout)

    def get_selected_layers(self):
        """Return the names of the layers the user checked."""
        return self.layer_combo.checkedItems()


class ComponentsWidget(AutoUpdateMixin, QWidget):
    """Widget to perform component analysis on phasor coordinates."""

    def __init__(self, viewer: "napari.viewer.Viewer", parent=None):
        """Build the component analysis tab for *viewer*."""
        super().__init__()
        self.viewer = viewer
        self.parent_widget = parent

        self.current_image_layer_name = None

        # Replace individual attributes with list
        self.components: list[ComponentState] = []

        # Keep fractions / line attributes
        self.component_line = None
        self.component_polygon = None
        self.fraction_layers = []
        self.comp1_fractions_layer = None
        self.fractions_colormap = None
        self.colormap_contrast_limits = None
        self.fractions_gamma = 1.0
        self.component_colors = [
            'magenta',
            'cyan',
            'yellow',
            'blue',
            'red',
            'green',
            'orange',
            'purple',
            'dodgerblue',
        ]
        self.component_colormap_names = [
            'magenta',
            'cyan',
            'yellow',
            'blue',
            'red',
            'green',
            'bop orange',
            'bop purple',
            'bop blue',
        ]

        # Style state
        self.label_fontsize = 10
        self.label_bold = False
        self.label_italic = False
        self.label_color = 'black'

        # Analysis type
        self.analysis_type = "Linear Projection"

        # Current harmonic
        self.current_harmonic = 1

        # Line settings
        self.show_colormap_line = True
        self.show_component_dots = True
        self.line_offset = 0.0
        self.line_width = 3.0
        self.line_alpha = 1
        self.default_component_color = 'dimgray'

        # Fraction histogram overlay settings
        self.show_fraction_histogram = False
        self.histogram_overlay_height = 0.3
        self.histogram_offset = 0.0
        self.histogram_alpha = 0.75
        self.component_histogram = None

        # Flag to prevent clearing lifetime when updating from lifetime
        self._updating_from_lifetime = False
        self._updating_settings = False  # Flag to prevent recursive updates
        self._needs_update = False  # Deferred update flag
        # Guard against recursion while mirroring slider <-> spinbox pairs.
        self._syncing_slider_spin = False
        # Component names whose fraction distribution is shown in the
        # histogram and statistics docks, in the order they were checked. The
        # first one drives the plot gradient and the range slider.
        self._histogram_components = []
        # Component names that currently have fraction data to show, i.e. the
        # ones whose card toggle is enabled.
        self._available_histogram_components = []
        # Guard to avoid recursion while pushing the selection back onto the
        # per-card toggles.
        self._syncing_component_toggles = False

        # Flag to track if analysis was attempted
        self._analysis_attempted = False

        # Set while this tab rewrites the phasor arrays from the filter
        # stack, so the autoupdate machinery does not re-enter the analysis.
        self._applying_mapping_filter = False
        #: Whether a selection refresh was postponed while applying a stack.
        self._deferred_selection_refresh = False
        # Pixels per analysed layer that a fraction filter is a share of,
        # i.e. the denominator of the "%" statistics column. Reading it
        # re-derives the baseline arrays, so it is cached until a sync says
        # something upstream of it moved.
        self._reference_pixel_counts = {}
        #: ``{layer name: (token, originals, arrays)}`` -- the baseline a
        #: refresh measures on, kept so a burst of refreshes re-derives it
        #: once instead of once per card.
        self._baseline_cache = {}
        #: ``{layer name: (mean, token, maps)}`` -- the fraction maps behind
        #: the cards, kept for the same reason: one component fit serves the
        #: bounds, the statistics and the labels layers together.
        self._fraction_map_cache = {}
        #: ``{layer name: (mean, MetricContext)}`` -- the memo that makes one
        #: component fit serve every criterion measured on those arrays.
        self._metric_context_cache = {}
        #: Frees the three caches above once they stop being asked for.
        self._derived_cache_timer = QTimer(self)
        self._derived_cache_timer.setSingleShot(True)
        self._derived_cache_timer.setInterval(2000)
        self._derived_cache_timer.timeout.connect(self._expire_derived_arrays)
        # Labels layers this tab created, keyed by
        # ``(image layer name, component index or None)``.
        self._component_label_layers = {}
        #: ``{component index: '#rrggbb'}`` chosen by the user, overriding
        #: the colour the component is drawn in on the phasor plot.
        self._component_label_colors = {}
        #: Set while a card colour is applied to a fraction layer, so the
        #: colormap change it causes does not undo the card colour.
        self._applying_card_colormap = False
        # Guards against re-entering the filter sync, and against pruning a
        # criterion while the component list is halfway through a removal.
        self._syncing_filter_ui = False
        self._removing_component = False
        # Absolute concentration: a guard set while the section is filled
        # from a layer's settings so that filling it is not taken for an
        # edit.
        self._restoring_concentration = False
        #: Rows of the derived parameters, each a dict of its widgets.
        self._parameter_rows = []

        # Dialog / event flags
        self.plot_dialog = None
        self.style_dialog = None
        self.drag_events_connected = False

        # Drag state
        self.dragging_component_idx = None
        self.dragging_label_idx = None

        # Select listeners state
        self._active_select_cid = None
        self._active_select_key_cid = None
        self._active_select_shortcut = None
        self._active_select_idx = None
        self._active_select_original_text = "Select"
        self._selected_component = None

        self.setup_ui()
        self._update_lifetime_inputs_visibility()
        self._update_analysis_options()
        self.parent_widget.harmonic_spinbox.valueChanged.connect(
            self._on_harmonic_changed
        )

    def setup_ui(self):
        """Set up the user interface for the components widget."""
        # Root layout for this widget
        root_layout = QVBoxLayout()
        self.setStyleSheet(analysis_section_stylesheet())

        # Scroll area
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        root_layout.addWidget(scroll_area)

        # Content widget inside scroll area
        content_widget = QWidget()
        scroll_area.setWidget(content_widget)

        # Previous main layout becomes content_layout
        layout = QVBoxLayout()
        content_widget.setLayout(layout)

        # Analysis method row: a bold label + the method combobox on a single
        # borderless row (no section title).
        analysis_box = QWidget()
        analysis_box.setLayout(QVBoxLayout())
        analysis_box.layout().setContentsMargins(0, 0, 0, 0)
        analysis_layout = QHBoxLayout()
        analysis_method_label = QLabel("Analysis Method:")
        analysis_method_label.setStyleSheet("font-weight: 600;")
        analysis_layout.addWidget(analysis_method_label)
        self.analysis_type_combo = QComboBox()
        self.analysis_type_combo.currentTextChanged.connect(
            self._on_analysis_type_changed
        )
        self.analysis_type_combo.setToolTip(
            "Select the method of component analysis to perform."
        )
        analysis_layout.addWidget(self.analysis_type_combo)
        analysis_layout.addStretch()
        analysis_box.layout().addLayout(analysis_layout)
        layout.addWidget(analysis_box)

        # Components section
        components_box, components_box_layout = make_section("Components")

        # Components info label
        self.components_info_label = QLabel()
        self.components_info_label.setTextFormat(Qt.RichText)
        self.components_info_label.setStyleSheet(
            "font-weight: bold; margin-top: 10px;"
        )
        self.components_info_label.setToolTip(
            "Change the harmonic spinbox number above to view components at different harmonics."
        )
        self._refresh_components_info_label()
        components_box_layout.addWidget(self.components_info_label)

        # Container holding one QFrame per component row
        self._rows_container = QWidget()
        self.components_layout = QVBoxLayout(self._rows_container)
        self.components_layout.setContentsMargins(0, 0, 0, 0)
        self.components_layout.setSpacing(6)
        components_box_layout.addWidget(self._rows_container)

        # "+ Add Component" button, full width
        self.add_component_btn = QPushButton("+ Add Component")
        self.add_component_btn.clicked.connect(self._add_component)
        self.add_component_btn.setToolTip("Add a new component.")
        components_box_layout.addWidget(self.add_component_btn)

        # Hints
        hint_label = QLabel(
            "• Click 'Select' or click and drag component dots on the plot."
        )
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet(
            "color: rgba(128, 128, 128, 0.7); font-size: 11px;"
        )
        components_box_layout.addWidget(hint_label)

        layout.addWidget(components_box)

        # Initialize with 2 components
        for i in range(2):
            self._add_component_ui(i)

        # Move the visibility update to AFTER components are created
        self._update_lifetime_inputs_visibility()

        # Select the first component by default
        self._select_component_item(0)

        # Calibration inputs of an absolute concentration, only shown while
        # that method is selected.
        layout.addWidget(self._build_concentration_section())
        layout.addWidget(self._build_parameters_section())

        # Calculate button (validated: greyed out until components are set)
        self.calculate_button = QPushButton("Run Component Analysis")
        self.calculate_button.setMinimumHeight(34)
        self._refresh_run_button = setup_primary_button(
            self.calculate_button,
            self._components_validation,
            self._run_analysis,
            ready_tooltip="Run the selected analysis method on the defined "
            "components.",
        )
        # Pinned under the scroll area, so it is reachable whatever the
        # settings above it are doing.
        root_layout.addWidget(
            self._build_run_row(
                self.calculate_button,
                self._components_validation,
                self._run_analysis,
                "Re-run the component analysis automatically whenever the "
                "components, the harmonic, the layer selection, or the "
                "filtered/calibrated phasor data change.",
            )
        )

        # Fraction filter section
        filter_box, filter_box_layout = make_section("Fraction filters")
        self.filter_box = filter_box

        self.filter_intro_label = QLabel(
            "Keep only the pixels whose fraction of a component falls inside "
            "(or outside) of a range."
        )
        self.filter_intro_label.setWordWrap(True)
        self.filter_intro_label.setToolTip(
            "The fraction a filter tests is recomputed from the component "
            "positions frozen into it, so a criterion keeps meaning the same "
            "thing after the components on screen have moved. Criteria "
            "combine as conditions: a pixel survives only when every one of "
            "them keeps it, here and in the Phasor Mapping and FRET tabs."
        )
        filter_box_layout.addWidget(self.filter_intro_label)

        self.filter_list = ComponentFilterList()
        self.filter_list.set_params_provider(self._component_filter_params)
        self.filter_list.set_harmonic_provider(self._current_harmonic)
        self.filter_list.set_bounds_provider(self._component_fraction_bounds)
        self.filter_list.filtersChanged.connect(self._on_filters_changed)
        filter_box_layout.addWidget(self.filter_list)

        labels_row = QHBoxLayout()
        self.create_labels_checkbox = QCheckBox("Labels layer")
        self.create_labels_checkbox.setToolTip(
            "Paint the pixels the filters keep into a labels layer, in the "
            "components' own colours. The layer follows the filters as they "
            "are edited; the swatch on each card picks that component's "
            "colour."
        )
        self.create_labels_checkbox.toggled.connect(
            self._on_create_labels_toggled
        )
        labels_row.addWidget(self.create_labels_checkbox)

        self.labels_mode_combobox = QComboBox()
        self.labels_mode_combobox.addItems(LABELS_MODES)
        self.labels_mode_combobox.setToolTip(
            f"{LABELS_PER_COMPONENT}: one layer per component, painting the "
            "pixels that component's own range keeps.\n"
            f"{LABELS_DOMINANT}: one layer for all of them, where every "
            "surviving pixel takes the label of the component it holds the "
            "most of."
        )
        self.labels_mode_combobox.setEnabled(False)
        self.labels_mode_combobox.currentTextChanged.connect(
            self._on_labels_mode_changed
        )
        labels_row.addWidget(self.labels_mode_combobox, 1)
        filter_box_layout.addLayout(labels_row)

        layout.addWidget(filter_box)

        # Display settings section
        display_box, display_box_layout = make_section("Display settings")

        buttons_row = QHBoxLayout()
        self.plot_settings_btn = QPushButton("Edit Line Layout...")
        self.plot_settings_btn.clicked.connect(self._open_plot_settings_dialog)
        self.plot_settings_btn.setToolTip(
            "Edit the layout of the line(s) between components."
        )
        buttons_row.addWidget(self.plot_settings_btn)

        # Label style button
        self.label_style_btn = QPushButton("Edit Component Name Layout...")
        self.label_style_btn.clicked.connect(self._open_label_style_dialog)
        self.label_style_btn.setToolTip(
            "Edit the layout of the component name labels in the plot."
        )
        buttons_row.addWidget(self.label_style_btn)

        buttons_row.addStretch()
        display_box_layout.addLayout(buttons_row)
        layout.addWidget(display_box)

        # NOTE: The widget is created here but NOT added to this tab's layout.
        # PlotterWidget wraps it in a HistogramDockWidget and docks it separately.
        self.histogram_widget = HistogramWidget(
            xlabel="Fraction",
            ylabel="Pixel count",
            bins=150,
            default_colormap_name="jet",
            range_slider_enabled=True,
            range_label_prefix="Fraction range",
            range_factor=1000,
            viewer=self.viewer,
            parent=self,
        )
        self.histogram_widget.rangeChanged.connect(
            self._on_fraction_range_changed
        )

        # Hints matching Selections tab
        hints = [
            "• Click a component row or on the plot to select and edit it.",
            "• Use the Select button to place components from cursors or plot clicks.",
            "• Drag components directly on the phasor plot to reposition them.",
        ]
        hints_label = QLabel("\n".join(hints))
        hints_label.setStyleSheet("color: gray; font-size: 11px;")
        hints_label.setWordWrap(True)
        layout.addWidget(hints_label)

        layout.addStretch()
        self.setLayout(root_layout)

        # Update component visibility and button states
        self._update_component_visibility()
        self._update_button_states()

    def _build_concentration_section(self):
        """Build the calibration inputs of an absolute concentration.

        The model needs a solution of one of the two components (the
        *calibrated* one) at a known concentration: its mean intensity and
        phasor, measured from a layer or typed in, set the scale that turns
        each pixel's intensity into a concentration. The section is hidden
        unless *Absolute Concentration* is the analysis method.
        """
        box, box_layout = make_section("Concentration calibration")
        self.concentration_box = box

        intro = QLabel(
            "Turns each pixel's intensity into an absolute concentration, "
            "calibrated on a solution of one component at a known "
            "concentration, measured with the same instrument settings as "
            "the samples."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(
            "color: rgba(128, 128, 128, 0.9); font-size: 11px;"
        )
        box_layout.addWidget(intro)

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)

        grid.addWidget(QLabel("Calibrated component:"), 0, 0)
        self.calibrated_component_combo = QComboBox()
        self.calibrated_component_combo.setToolTip(
            "The component whose pure solution was measured as the "
            "reference (for NADH, free NADH). Its concentration is always "
            "computed."
        )
        grid.addWidget(self.calibrated_component_combo, 0, 1)

        grid.addWidget(QLabel("Reference solution:"), 1, 0)
        self.reference_source_combo = QComboBox()
        self.reference_source_combo.addItem(MANUAL_REFERENCE)
        self.reference_source_combo.setToolTip(
            "Layer of the calibration solution: its mean intensity and "
            "phasor center at the current harmonic are the reference, "
            "measured again at every run. Acquire it with the same "
            "instrument settings as the samples and process it the same way "
            "(calibration, filter and threshold).\n"
            f"Choose '{MANUAL_REFERENCE}' to type them in."
        )
        grid.addWidget(self.reference_source_combo, 1, 1)

        self._reference_edits = {}
        self._reference_exact = {}
        grid.addWidget(QLabel("Intensity:"), 2, 0)
        mean_edit = QLineEdit()
        mean_edit.setPlaceholderText("Mean intensity")
        mean_edit.setToolTip(
            "Mean fluorescence intensity of the calibration solution, in "
            "the same units as the samples' intensity."
        )
        self._reference_edits['mean'] = mean_edit
        grid.addWidget(mean_edit, 2, 1)

        grid.addWidget(QLabel("Phasor:"), 3, 0)
        phasor_row = QHBoxLayout()
        for key, label, placeholder in (
            ('g', "G:", "Real"),
            ('s', "S:", "Imaginary"),
        ):
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            edit.setToolTip(
                "Phasor coordinate of the calibration solution at the "
                "current harmonic."
            )
            phasor_row.addWidget(QLabel(label))
            phasor_row.addWidget(edit, 1)
            self._reference_edits[key] = edit
        grid.addLayout(phasor_row, 3, 1)
        self.reference_mean_edit = self._reference_edits['mean']
        self.reference_g_edit = self._reference_edits['g']
        self.reference_s_edit = self._reference_edits['s']

        grid.addWidget(QLabel("Concentration:"), 4, 0)
        concentration_row = QHBoxLayout()
        self.reference_concentration_edit = QLineEdit("1")
        self.reference_concentration_edit.setToolTip(
            "Known concentration of the calibration solution. The results "
            "are in the same units."
        )
        concentration_row.addWidget(self.reference_concentration_edit, 1)
        self.concentration_units_combo = QComboBox()
        self.concentration_units_combo.setEditable(True)
        self.concentration_units_combo.addItems(CONCENTRATION_UNITS)
        self.concentration_units_combo.setToolTip(
            "Unit of the reference concentration, used to label the "
            "results. Type another one if it is not listed."
        )
        concentration_row.addWidget(self.concentration_units_combo)
        grid.addLayout(concentration_row, 4, 1)
        box_layout.addLayout(grid)

        self.second_component_checkbox = QCheckBox()
        self.second_component_checkbox.setToolTip(
            "Also compute the concentration of the other component, and the "
            "total of both. Needs the brightness ratio of the two."
        )
        box_layout.addWidget(self.second_component_checkbox)

        ratio_row = QHBoxLayout()
        ratio_row.setContentsMargins(20, 0, 0, 0)
        self.brightness_ratio_label = QLabel("Brightness ratio:")
        ratio_row.addWidget(self.brightness_ratio_label)
        self.brightness_ratio_edit = QLineEdit("1")
        ratio_row.addWidget(self.brightness_ratio_edit, 1)
        box_layout.addLayout(ratio_row)

        self.total_histogram_checkbox = QCheckBox(
            "Show total in histogram and statistics"
        )
        self.total_histogram_checkbox.setEnabled(False)
        self.total_histogram_checkbox.setToolTip(
            "Plot the total concentration of each analysed image in the "
            "histogram and statistics docks, next to the components checked "
            "on their cards."
        )
        box_layout.addWidget(self.total_histogram_checkbox)

        self.reference_note = QLabel()
        self.reference_note.setWordWrap(True)
        self.reference_note.setStyleSheet(
            "color: rgba(128, 128, 128, 0.9); font-size: 11px;"
        )
        self.reference_note.setVisible(False)
        box_layout.addWidget(self.reference_note)

        self._refresh_concentration_names()
        self._set_brightness_ratio_enabled(False)
        self._set_reference_editable(True)

        self.calibrated_component_combo.currentIndexChanged.connect(
            self._on_calibrated_component_changed
        )
        self.reference_source_combo.currentIndexChanged.connect(
            self._on_reference_source_changed
        )
        for edit in (
            *self._reference_edits.values(),
            self.reference_concentration_edit,
            self.brightness_ratio_edit,
        ):
            edit.textChanged.connect(
                lambda _=None: self._refresh_run_button_if_ready()
            )
            edit.editingFinished.connect(
                self._on_concentration_setting_changed
            )
        # An editable combobox reports every keystroke as a text change, so
        # only a finished edit or a pick from the list counts.
        self.concentration_units_combo.activated.connect(
            lambda _=None: self._on_concentration_setting_changed()
        )
        self.concentration_units_combo.lineEdit().editingFinished.connect(
            self._on_concentration_setting_changed
        )
        self.second_component_checkbox.toggled.connect(
            self._on_second_component_toggled
        )
        self.total_histogram_checkbox.toggled.connect(
            self._on_total_histogram_toggled
        )

        box.setVisible(False)
        return box

    def _select_component_item(self, idx_or_comp):
        """Highlight card for the selected component."""
        if isinstance(idx_or_comp, int):
            if idx_or_comp < 0 or idx_or_comp >= len(self.components):
                comp = None
            else:
                comp = self.components[idx_or_comp]
        else:
            comp = idx_or_comp

        if comp is not None and comp not in self.components:
            return

        self._selected_component = comp

        for c in self.components:
            if c is not None:
                frame = getattr(c, 'card_frame', None) or getattr(
                    c, 'row_frame', None
                )
                if frame is not None:
                    selected = c is comp
                    frame.setProperty("selected", selected)
                    frame.style().unpolish(frame)
                    frame.style().polish(frame)

    def _refresh_editor_title(self):
        """No-op kept for backward compatibility."""

    def _update_row_coords_label(self, idx: int):
        """No-op kept for backward compatibility."""

    def _update_all_row_coords_labels(self):
        """No-op kept for backward compatibility."""

    def _add_component_ui(self, idx):
        """Add inline two-line card UI elements for a component."""
        card_frame = ClickableFrame(self._rows_container)
        card_frame.setObjectName("componentCard")
        card_frame.setStyleSheet(COMPONENT_CARD_STYLE)
        card_frame.setCursor(Qt.PointingHandCursor)

        card_layout = QVBoxLayout(card_frame)
        card_layout.setContentsMargins(8, 6, 8, 6)
        card_layout.setSpacing(4)

        # 1. Top row: Number, Name (expanding), Select button, Remove button
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(6)

        number_label = QLabel(f"{idx + 1}.")
        number_label.setStyleSheet("font-weight: 600;")
        number_label.setMinimumWidth(18)
        row1.addWidget(number_label)

        name_edit = QLineEdit()
        name_edit.setPlaceholderText("Component name (optional)")
        name_edit.setToolTip("Enter a name for this component (optional).")
        row1.addWidget(name_edit, 1)

        select_button = QPushButton("Select")
        select_button.setMaximumWidth(70)
        select_button.setToolTip(
            "Click here to choose how to select the component location (on plot, from cursor, or auto intersect)."
        )
        menu = QMenu(self)
        select_button.setMenu(menu)
        row1.addWidget(select_button)

        remove_button = QPushButton("×")
        remove_button.setObjectName("componentRemoveBtn")
        remove_button.setFixedSize(22, 22)
        remove_button.setToolTip(f"Remove Component {idx + 1}.")
        row1.addWidget(remove_button)

        card_layout.addLayout(row1)

        # 2. Bottom row: G, S, lifetime
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)

        row2.addWidget(QLabel("G:"))
        g_edit = QLineEdit()
        g_edit.setPlaceholderText("Real")
        g_edit.setMaximumWidth(90)
        g_edit.setToolTip("Edit the G (real) coordinate of the component.")
        row2.addWidget(g_edit)

        row2.addWidget(QLabel("S:"))
        s_edit = QLineEdit()
        s_edit.setPlaceholderText("Imaginary")
        s_edit.setMaximumWidth(90)
        s_edit.setToolTip(
            "Edit the S (imaginary) coordinate of the component."
        )
        row2.addWidget(s_edit)

        lifetime_label = QLabel("τ:")
        lifetime_edit = QLineEdit()
        lifetime_edit.setPlaceholderText("Lifetime (ns)")
        lifetime_edit.setMaximumWidth(85)
        lifetime_edit.setToolTip("Edit the lifetime (in ns) of the component.")
        row2.addWidget(lifetime_label)
        row2.addWidget(lifetime_edit)
        row2.addStretch()

        # The colour this component is drawn in, and painted with wherever
        # else it appears: its filter card and its labels layer.
        color_button = QPushButton()
        color_button.setObjectName("componentColorBtn")
        color_button.setFixedSize(18, 18)
        color_button.setCursor(Qt.PointingHandCursor)
        color_button.setToolTip(COMPONENT_COLOR_TOOLTIP)
        color_button.setVisible(False)
        row2.addWidget(color_button)

        card_layout.addLayout(row2)

        # 3. Histogram / statistics toggle row
        row3 = QHBoxLayout()
        row3.setContentsMargins(0, 0, 0, 0)
        row3.setSpacing(6)

        histogram_checkbox = QCheckBox("Show in histogram and statistics")
        histogram_checkbox.setEnabled(False)
        histogram_checkbox.setToolTip(HISTOGRAM_TOGGLE_DISABLED_TOOLTIP)
        row3.addWidget(histogram_checkbox)
        row3.addStretch()

        card_layout.addLayout(row3)

        self.components_layout.addWidget(card_frame)

        # 3. Component state
        comp = ComponentState(
            idx=idx,
            name_edit=name_edit,
            lifetime_edit=lifetime_edit,
            g_edit=g_edit,
            s_edit=s_edit,
            select_button=select_button,
            number_label=number_label,
            label=f"Component {idx + 1}",
            text_offset=(0.02, 0.02),
            card_frame=card_frame,
            row_frame=card_frame,
            remove_button=remove_button,
            color_button=color_button,
            histogram_checkbox=histogram_checkbox,
            ui_elements={
                'comp_layout': row2,
                'card_layout': card_layout,
                'lifetime_label': lifetime_label,
                'histogram_layout': row3,
            },
        )

        while len(self.components) <= idx:
            self.components.append(None)
        self.components[idx] = comp

        # Connect signals
        menu.aboutToShow.connect(
            lambda c=comp, m=menu: self._populate_select_menu(c.idx, m)
        )
        card_frame.clicked.connect(
            lambda c=comp: self._select_component_item(c)
        )
        remove_button.clicked.connect(
            lambda _, c=comp: self._remove_component(c.idx)
        )
        color_button.clicked.connect(
            lambda _, c=comp: self._pick_component_color(c.idx)
        )
        # Only the card's own labels follow every keystroke; renaming layers,
        # metadata and the histogram is deferred to Enter / focus-out so a
        # rename does not re-render the plot once per typed letter.
        name_edit.textChanged.connect(
            lambda _, c=comp: self._on_component_name_edited(c.idx)
        )
        name_edit.editingFinished.connect(
            lambda c=comp: self._on_component_name_changed(c.idx)
        )
        name_edit.cursorPositionChanged.connect(
            lambda *_, c=comp: self._select_component_item(c)
        )
        g_edit.editingFinished.connect(
            lambda c=comp: self._on_component_coords_changed(c.idx)
        )
        g_edit.textChanged.connect(
            lambda _, c=comp: self._update_component_input_styling(c.idx)
        )
        g_edit.textChanged.connect(
            lambda _=None: self._refresh_run_button_if_ready()
        )
        g_edit.cursorPositionChanged.connect(
            lambda *_, c=comp: self._select_component_item(c)
        )
        s_edit.editingFinished.connect(
            lambda c=comp: self._on_component_coords_changed(c.idx)
        )
        s_edit.textChanged.connect(
            lambda _, c=comp: self._update_component_input_styling(c.idx)
        )
        s_edit.textChanged.connect(
            lambda _=None: self._refresh_run_button_if_ready()
        )
        s_edit.cursorPositionChanged.connect(
            lambda *_, c=comp: self._select_component_item(c)
        )
        lifetime_edit.editingFinished.connect(
            lambda c=comp: self._on_lifetime_edited(c.idx)
        )
        lifetime_edit.cursorPositionChanged.connect(
            lambda *_, c=comp: self._select_component_item(c)
        )
        histogram_checkbox.toggled.connect(
            lambda checked, c=comp: self._on_component_histogram_toggled(
                c.idx, checked
            )
        )

        self._sync_component_histogram_toggles()

    def _auto_place_component_by_index(self, idx):
        """Auto-place Component idx on the universal circle based on the previous component and the data center."""
        if idx <= 0 or idx >= len(self.components):
            return

        comp_prev = self.components[idx - 1]
        comp_curr = self.components[idx]
        if comp_prev is None or comp_curr is None:
            return

        # Get previous component's position
        try:
            prev_real = float(comp_prev.g_edit.text())
            prev_imag = float(comp_prev.s_edit.text())
        except ValueError:
            show_warning(
                f"Component {idx} must be set first to auto-place Component {idx + 1}."
            )
            return

        if self.parent_widget is None:
            return

        # Get frequency
        try:
            frequency = self.parent_widget._get_frequency_from_layer()
            if frequency is None:
                show_warning(
                    f"Frequency must be set to auto-place Component {idx + 1}."
                )
                return
            current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
            frequency = frequency * current_harmonic
        except (AttributeError, TypeError):
            show_warning(
                f"Frequency must be set to auto-place Component {idx + 1}."
            )
            return

        # Get data for center calculation
        layer_name = self.parent_widget.get_primary_layer_name()
        if not layer_name or layer_name not in self.viewer.layers:
            show_warning("No active layer found.")
            return

        layer = self.viewer.layers[layer_name]
        g_array = layer.metadata.get("G")
        s_array = layer.metadata.get("S")
        harmonics = layer.metadata.get("harmonics")
        mean = layer.metadata.get("original_mean")

        if g_array is None or s_array is None or harmonics is None:
            show_warning(
                "Active layer must have phasor data (G, S, harmonics) to calculate the center."
            )
            return

        harmonics = np.atleast_1d(harmonics)
        harmonic_idx = np.where(harmonics == current_harmonic)[0]
        if len(harmonic_idx) == 0:
            show_warning(
                f"Harmonic {current_harmonic} not found in the layer data."
            )
            return
        harmonic_idx = harmonic_idx[0]

        if g_array.ndim > layer.data.ndim:
            real = g_array[harmonic_idx]
            imag = s_array[harmonic_idx]
        else:
            real = g_array
            imag = s_array

        try:
            _, center_real, center_imag = phasor_center(mean, real, imag)
        except (ValueError, TypeError) as e:
            show_error(f"Error calculating phasor center: {e}")
            return

        # Intersect with the semicircle
        try:
            _, _, bound_real, bound_imag = phasor_semicircle_intersect(
                prev_real, prev_imag, center_real, center_imag
            )

            # The intersection returns arrays, we extract the float
            if np.ndim(bound_real) > 0:
                bound_real = float(np.array(bound_real).ravel()[0])
            if np.ndim(bound_imag) > 0:
                bound_imag = float(np.array(bound_imag).ravel()[0])

        except (ValueError, TypeError) as e:
            show_error(f"Error calculating intersection: {e}")
            return

        # Calculate lifetime
        try:
            lifetime_bound = phasor_to_normal_lifetime(
                bound_real, bound_imag, frequency=frequency
            )
            if np.ndim(lifetime_bound) > 0:
                lifetime_bound = float(np.array(lifetime_bound).ravel()[0])
        except (ValueError, TypeError):
            lifetime_bound = None

        # Set Component idx's position
        self._updating_from_lifetime = True
        try:
            comp_curr.g_edit.setText(f"{bound_real:.3f}")
            comp_curr.s_edit.setText(f"{bound_imag:.3f}")

            if (
                lifetime_bound is not None
                and comp_curr.lifetime_edit is not None
            ):
                comp_curr.lifetime_edit.setText(f"{lifetime_bound:.3f}")

            self._on_component_coords_changed(idx)
            self._update_component_lifetime(
                idx, current_harmonic, lifetime_bound
            )
        finally:
            self._updating_from_lifetime = False

    def _select_from_phasor_center(self, idx):
        """Open a dialog to select layer(s) and compute their pooled phasor center."""
        if self.parent_widget is None:
            return

        available_layers = [
            layer.name
            for layer in self.viewer.layers
            if isinstance(layer, Image)
            and "G" in layer.metadata
            and "S" in layer.metadata
            and "G_original" in layer.metadata
            and "S_original" in layer.metadata
        ]

        if not available_layers:
            show_warning("No active layers with phasor data found.")
            return

        comp = self.components[idx]
        preselected = [
            name
            for name in (comp.phasor_center_layers or [])
            if name in available_layers
        ]

        dialog = PhasorCenterSelectionDialog(
            available_layers, parent=self, preselected=preselected
        )
        if dialog.exec() == QDialog.Accepted:
            selected_layer_names = dialog.get_selected_layers()
            if not selected_layer_names:
                show_warning("No layers selected.")
                return

            # Remember the selection for this component so reopening the
            # dialog restores it.
            comp.phasor_center_layers = list(selected_layer_names)
            self._update_component_phasor_center_layers(
                idx, comp.phasor_center_layers
            )

            pooled_mean_list = []
            pooled_g_list = []
            pooled_s_list = []

            for name in selected_layer_names:
                layer = self.viewer.layers[name]
                samples = self.parent_widget._get_layer_phasor_samples(layer)
                if samples is not None:
                    mean_flat, g_flat, s_flat = samples
                    pooled_mean_list.append(mean_flat)
                    pooled_g_list.append(g_flat)
                    pooled_s_list.append(s_flat)

            if not pooled_mean_list:
                show_warning(
                    "Failed to retrieve phasor samples from selected layers."
                )
                return

            pooled_mean = np.concatenate(pooled_mean_list)
            pooled_g = np.concatenate(pooled_g_list)
            pooled_s = np.concatenate(pooled_s_list)

            center = self.parent_widget._compute_center_from_samples(
                pooled_mean, pooled_g, pooled_s
            )
            if center is not None:
                g_c, s_c = center
                self._set_component_coords_from_menu(idx, g_c, s_c)
            else:
                show_error(
                    "Failed to compute phasor center for selected layer(s)."
                )

    def _add_component(self):
        """Add a new component (up to maximum allowed based on harmonics)."""
        total_count = len([c for c in self.components if c is not None])
        max_components = self._get_max_components()

        if total_count >= max_components:
            self._update_button_states()
            return

        self._add_component_ui(total_count)
        self._select_component_item(total_count)
        self._update_component_visibility()
        self._update_analysis_options()
        self._update_button_states()

        if self.parent_widget is not None:
            self._update_lifetime_inputs_visibility()

        self._sync_filter_ui()
        self.request_autoupdate()

    def _remove_component(self, idx=None):
        """Remove a component, then drop the criterion it was filtered by.

        The removal itself fires callbacks that re-read the layer's settings,
        which still list the component until the very last step, so the
        filter stack is only consistent once it has finished.
        """
        self._removing_component = True
        try:
            self._remove_component_impl(idx)
        finally:
            self._removing_component = False
        self._sync_filter_ui()

    def _remove_component_impl(self, idx=None):
        """Remove a component (by default, the last one)."""
        if len(self.components) <= 2:
            self._update_button_states()
            return

        if idx is None:
            idx = len(self.components) - 1
        elif isinstance(idx, ComponentState):
            idx = self.components.index(idx)

        if idx < 0 or idx >= len(self.components):
            return

        comp = self.components[idx]
        was_selected = self._selected_component is comp
        # The components below the removed one shift up by one, so a colour
        # the user picked has to shift with them or it would end up on
        # somebody else's card.
        self._component_label_colors = {
            (index - 1 if index > idx else index): color
            for index, color in self._component_label_colors.items()
            if index != idx
        }

        if comp is not None:
            if comp.dot is not None:
                with contextlib.suppress(ValueError, AttributeError):
                    comp.dot.remove()
            if comp.text is not None:
                with contextlib.suppress(ValueError, AttributeError):
                    comp.text.remove()

            frame = getattr(comp, 'card_frame', None) or getattr(
                comp, 'row_frame', None
            )
            if frame is not None:
                self.components_layout.removeWidget(frame)
                frame.deleteLater()
            elif (
                hasattr(comp, 'ui_elements')
                and 'comp_layout' in comp.ui_elements
            ):
                comp_layout = comp.ui_elements['comp_layout']
                while comp_layout.count():
                    item = comp_layout.takeAt(0)
                    if item.widget():
                        item.widget().deleteLater()
                self.components_layout.removeItem(comp_layout)

        self.components.pop(idx)

        self._update_component_numbering()

        if was_selected:
            new_sel_idx = min(idx, len(self.components) - 1)
            self._select_component_item(new_sel_idx)
        else:
            self._select_component_item(self._selected_component)

        if len(self.components) == 2:
            self._update_analysis_options()

            index = self.analysis_type_combo.findText("Linear Projection")
            if index >= 0:
                self.analysis_type_combo.setCurrentIndex(index)

        if self.component_line is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_line.remove()
            self.component_line = None

        if self.component_polygon is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_polygon.remove()
            self.component_polygon = None

        self._remove_histogram_overlay()

        self._update_component_visibility()
        self._update_analysis_options()
        self._update_button_states()

        if self._analysis_attempted:
            self._update_all_component_styling()

        self.draw_line_between_components()

        if self.parent_widget is not None and hasattr(
            self.parent_widget, '_get_frequency_from_layer'
        ):
            self._update_lifetime_inputs_visibility()

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

        self._remove_component_from_settings(idx)

        self.request_autoupdate()

    def _remove_component_from_settings(self, idx=None):
        """Remove a component from the settings in metadata and reindex."""
        if self._updating_settings:
            return

        layer = self._current_layer()
        settings = self._edit_component_settings(layer, create=False)
        if settings is None:
            return

        if 'components' in settings and len(settings['components']) > 0:
            if idx is None or idx >= len(self.components):
                max_idx_str = max(settings['components'].keys(), key=int)
                if max_idx_str in settings['components']:
                    del settings['components'][max_idx_str]
            else:
                old_comps = settings['components']
                new_comps = {}
                new_i = 0
                for i_str in sorted(old_comps.keys(), key=int):
                    if int(i_str) == idx:
                        continue
                    new_comps[str(new_i)] = old_comps[i_str]
                    new_i += 1
                settings['components'] = new_comps
        self._component_settings_edited(layer)

    def _get_max_components(self):
        """Get maximum number of components based on available harmonics."""
        if self.parent_widget is None:
            return 3

        try:
            available_harmonics = self._get_available_harmonics()
            num_harmonics = len(available_harmonics)
            if num_harmonics == 0:
                return 3

            return 2 * num_harmonics + 1
        except Exception:  # noqa: BLE001
            return 3

    def _components_validation(self):
        """Return ``None`` if the analysis can run, else the missing-input msg."""
        if not self.parent_widget.get_selected_layers():
            return "Select at least one image layer with phasor features."
        comps = [c for c in self.components if c is not None]
        if not comps:
            return "Add at least two components."
        for comp in comps:
            g_text = comp.g_edit.text().strip() if comp.g_edit else ""
            s_text = comp.s_edit.text().strip() if comp.s_edit else ""
            if not g_text or not s_text:
                return "Enter G and S coordinates for every component."
            try:
                float(g_text)
                float(s_text)
            except ValueError:
                return "Component coordinates must be valid numbers."
        if self._is_concentration():
            return self._concentration_problem()
        return None

    def _refresh_run_button_if_ready(self):
        """Re-evaluate the Run button state if it has been wired up."""
        refresh = getattr(self, '_refresh_run_button', None)
        if refresh is not None:
            refresh()

    def _update_button_states(self):
        """Update the enabled/disabled state of add/remove component buttons."""
        total_count = len([c for c in self.components if c is not None])
        max_components = self._get_max_components()

        self.add_component_btn.setEnabled(total_count < max_components)

        for comp in self.components:
            if (
                comp is not None
                and getattr(comp, 'remove_button', None) is not None
            ):
                comp.remove_button.setEnabled(total_count > 2)
                if total_count <= 2:
                    comp.remove_button.setToolTip(
                        "At least two components are required."
                    )
                else:
                    comp.remove_button.setToolTip(
                        f"Remove Component {comp.idx + 1}."
                    )

        self._refresh_run_button_if_ready()

    def _clear_components(self):
        """Clear all component visualizations and input fields."""
        for comp in self.components:
            if comp.dot is not None:
                with contextlib.suppress(ValueError, AttributeError):
                    comp.dot.remove()
                comp.dot = None

            if comp.text is not None:
                with contextlib.suppress(ValueError, AttributeError):
                    comp.text.remove()
                comp.text = None

            comp.g_edit.clear()
            comp.s_edit.clear()
            comp.name_edit.clear()
            if comp.lifetime_edit is not None:
                comp.lifetime_edit.clear()
            if getattr(comp, 'coords_label', None) is not None:
                comp.coords_label.setText("G: -, S: -")
            if getattr(comp, 'name_label', None) is not None:
                comp.name_label.setText(f"Component {comp.idx + 1}")

        if self.component_line is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_line.remove()
            self.component_line = None

        if self.component_polygon is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_polygon.remove()
            self.component_polygon = None

        self._remove_histogram_overlay()

        self._update_components_setting_in_metadata('components', {})

        self._refresh_editor_title()

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _update_component_numbering(self):
        """Update the numbering labels for all components."""
        for i, comp in enumerate(self.components):
            if comp is not None:
                comp.idx = i
                comp.label = f"Component {i + 1}"
                if comp.number_label is not None:
                    comp.number_label.setText(f"{i + 1}.")
                if getattr(comp, 'name_label', None) is not None:
                    name = (
                        comp.name_edit.text().strip() if comp.name_edit else ""
                    )
                    comp.name_label.setText(
                        name if name else f"Component {i + 1}"
                    )
                if getattr(comp, 'remove_button', None) is not None:
                    comp.remove_button.setToolTip(f"Remove Component {i + 1}.")
        # Renumbering changes the default display names, so the card toggles
        # have to be re-matched against the components that have data.
        self._sync_component_histogram_toggles()
        self._refresh_editor_title()
        self._refresh_concentration_names()
        self._refresh_parameter_rows()

    def _get_default_components_settings(self):
        """Get default settings dictionary for components parameters."""
        return {
            'analysis_type': 'Linear Projection',
            'components': {},
            # NOTE: keys here must match the ones written by
            # ``_on_plot_setting_changed`` / ``_pick_label_color`` and read by
            # the restore methods, otherwise edits are persisted under one key
            # but restored from another (and never re-applied).
            'two_component_line_settings': {
                'show_colormap_line': True,
                'show_component_dots': True,
                'line_offset': 0.0,
                'line_width': 3.0,
                'line_alpha': 1.0,
                'default_component_color': 'dimgray',
                'show_fraction_histogram': False,
                'histogram_overlay_height': 0.3,
                'histogram_offset': 0.0,
                'histogram_alpha': 0.75,
            },
            'two_components_label_settings': {
                'fontsize': 10,
                'bold': False,
                'italic': False,
                'color': 'black',
            },
        }

    def _restore_line_and_label_settings(self, settings):
        """Restore the two-component line / histogram-overlay and label styles.

        User edits are persisted under ``two_component_line_settings`` and
        ``two_components_label_settings`` (see ``_on_plot_setting_changed`` and
        ``_pick_label_color``). Older metadata used ``line_settings`` /
        ``label_settings``, so fall back to those for backward compatibility.
        """
        line_settings = (
            settings.get('two_component_line_settings')
            or settings.get('line_settings')
            or {}
        )
        if line_settings:
            self.show_colormap_line = line_settings.get(
                'show_colormap_line', True
            )
            self.show_component_dots = line_settings.get(
                'show_component_dots', True
            )
            self.line_offset = line_settings.get('line_offset', 0.0)
            self.line_width = line_settings.get('line_width', 3.0)
            self.line_alpha = line_settings.get('line_alpha', 1.0)
            self.default_component_color = line_settings.get(
                'default_component_color', 'dimgray'
            )
            self.show_fraction_histogram = line_settings.get(
                'show_fraction_histogram', False
            )
            self.histogram_overlay_height = line_settings.get(
                'histogram_overlay_height', 0.3
            )
            self.histogram_offset = line_settings.get('histogram_offset', 0.0)
            self.histogram_alpha = line_settings.get('histogram_alpha', 0.75)

        label_settings = (
            settings.get('two_components_label_settings')
            or settings.get('label_settings')
            or {}
        )
        if label_settings:
            self.label_fontsize = label_settings.get('fontsize', 10)
            self.label_bold = label_settings.get('bold', False)
            self.label_italic = label_settings.get('italic', False)
            self.label_color = label_settings.get('color', 'black')

    # ------------------------------------------------------------------
    # Settings: the tab shows (and edits) the primary layer's settings,
    # unsaved until the analysis runs and stores them in every selected
    # layer (see ``_settings_store``).
    # ------------------------------------------------------------------

    def _settings_store(self):
        """Return the parent's per-layer settings store, if it has one."""
        return getattr(self.parent_widget, 'settings_store', None)

    def _is_primary(self, layer):
        """Return whether *layer* is the primary selected layer."""
        return (
            self.parent_widget is not None
            and layer is not None
            and layer is self.parent_widget.get_primary_layer()
        )

    def _current_layer(self):
        """Return the layer the tab shows, or ``None``."""
        name = self.current_image_layer_name
        if not name or name not in self.viewer.layers:
            return None
        return self.viewer.layers[name]

    def _read_component_settings(self, layer):
        """Return *layer*'s component settings (read-only), or ``None``.

        The primary layer's include the edits not stored yet, which is what
        the tab shows; any other layer's are what its last run stored.
        """
        if layer is None:
            return None
        store = self._settings_store()
        if store is not None and self._is_primary(layer):
            settings = store.effective(layer)
        else:
            settings = layer.metadata.get('settings') or {}
        block = settings.get('component_analysis')
        return block if isinstance(block, dict) else None

    def _edit_component_settings(self, layer, create=True):
        """Return the component settings to edit in place for *layer*.

        Edits of the primary layer go to its unsaved draft, so they only
        reach the metadata when the analysis runs; call
        :meth:`_component_settings_edited` once done. Returns ``None`` when
        *layer* has none and ``create`` is False.
        """
        if layer is None:
            return None
        store = self._settings_store()
        if store is not None and self._is_primary(layer):
            if not create and self._read_component_settings(layer) is None:
                return None
            return store.draft_block(
                layer,
                'component_analysis',
                self._get_default_components_settings,
            )
        settings = layer.metadata.get('settings')
        block = (
            settings.get('component_analysis')
            if isinstance(settings, dict)
            else None
        )
        if not isinstance(block, dict):
            if not create:
                return None
            block = self._get_default_components_settings()
            layer.metadata.setdefault('settings', {})[
                'component_analysis'
            ] = block
        return block

    def _component_settings_edited(self, layer):
        """Finish an edit made through :meth:`_edit_component_settings`."""
        store = self._settings_store()
        if store is not None and layer is not None:
            store.settle_draft(layer, 'component_analysis')

    def _analysed_component_layers(self):
        """Return the selected layers the analysis stored settings in."""
        if self.parent_widget is None:
            return []
        return [
            layer
            for layer in self.parent_widget.get_selected_layers()
            if isinstance(
                (layer.metadata.get('settings') or {}).get(
                    'component_analysis'
                ),
                dict,
            )
        ]

    @staticmethod
    def _components_merge_rule(harmonics):
        """Return how a run for *harmonics* merges into stored settings.

        The run's components replace the stored ones, but each keeps the
        coordinates stored for harmonics the run did not use, and so does
        the reference phasor of an absolute concentration.
        """

        def merge(old, new):
            if not isinstance(new, dict):
                return new
            merged = copy.deepcopy(new)
            old_components = (old or {}).get('components') or {}
            for idx, component in (merged.get('components') or {}).items():
                old_component = old_components.get(str(idx))
                if not isinstance(component, dict) or not isinstance(
                    old_component, dict
                ):
                    continue
                component['gs_harmonics'] = replace_keyed_entries(
                    old_component.get('gs_harmonics') or {},
                    component.get('gs_harmonics') or {},
                    harmonics,
                )
            old_concentration = (old or {}).get('concentration')
            concentration = merged.get('concentration')
            if isinstance(concentration, dict) and isinstance(
                old_concentration, dict
            ):
                concentration['reference_gs_harmonics'] = (
                    replace_keyed_entries(
                        old_concentration.get('reference_gs_harmonics') or {},
                        concentration.get('reference_gs_harmonics') or {},
                        harmonics,
                    )
                )
            return merged

        return merge

    def _update_components_setting_in_metadata(self, key_path, value):
        """Keep an edited component setting as the primary's unsaved one."""
        layer_name = self.parent_widget.get_primary_layer_name()
        if not layer_name or layer_name not in self.viewer.layers:
            return

        layer = self.viewer.layers[layer_name]

        keys = key_path.split('.')
        settings = self._edit_component_settings(layer)
        for key in keys[:-1]:
            if key not in settings:
                settings[key] = {}
            settings = settings[key]
        settings[keys[-1]] = value
        self._component_settings_edited(layer)

    def _restore_components_ui_only_from_metadata(self):
        """Restore component UI values and visual dots from metadata without running analysis.

        This restores input fields (names, G/S coordinates, lifetimes), component
        dots on the plot, and draws lines between components, but does NOT run
        the analysis (no fraction layers are created). The user must click
        the run button to execute the analysis.
        """

        layer_name = self.parent_widget.get_primary_layer_name()

        if not layer_name or layer_name not in self.viewer.layers:
            return

        layer = self.viewer.layers[layer_name]

        # Includes the unsaved edits made while the layer was primary.
        settings = self._read_component_settings(layer)
        if settings is None:
            return

        self._updating_settings = True
        try:
            self._clear_components_display()

            if 'analysis_type' in settings:
                self.analysis_type = settings['analysis_type']
                if hasattr(self, 'analysis_type_combo'):
                    index = self.analysis_type_combo.findText(
                        self.analysis_type
                    )
                    if index >= 0:
                        self.analysis_type_combo.setCurrentIndex(index)

            if 'last_analysis_harmonic' in settings:
                last_harmonic = settings['last_analysis_harmonic']
                if hasattr(self.parent_widget, 'harmonic_spinbox'):
                    self.parent_widget.harmonic_spinbox.setValue(last_harmonic)
                current_harmonic = last_harmonic
            else:
                current_harmonic = getattr(self.parent_widget, 'harmonic', 1)

            current_harmonic_key = str(current_harmonic)

            if 'components' in settings and isinstance(
                settings['components'], dict
            ):
                if settings['components']:
                    max_idx = max(int(k) for k in settings['components'])
                else:
                    max_idx = -1

                while len(self.components) < max_idx + 1:
                    self._add_component_ui(len(self.components))

                while (
                    len(self.components) > max_idx + 1
                    and len(self.components) > 2
                ):
                    last_idx = len(self.components) - 1
                    comp = self.components[last_idx]

                    if comp is not None:
                        if comp.dot is not None:
                            comp.dot.remove()
                            comp.dot = None
                        if comp.text is not None:
                            comp.text.remove()
                            comp.text = None

                        frame = getattr(comp, 'card_frame', None) or getattr(
                            comp, 'row_frame', None
                        )
                        if frame is not None:
                            self.components_layout.removeWidget(frame)
                            frame.deleteLater()
                        elif hasattr(comp, 'ui_elements'):
                            comp_layout = comp.ui_elements.get('comp_layout')
                            if comp_layout is not None:
                                while comp_layout.count():
                                    item = comp_layout.takeAt(0)
                                    if item.widget():
                                        item.widget().deleteLater()
                                self.components_layout.removeItem(comp_layout)

                    self.components.pop()

                for idx_str, comp_data in settings['components'].items():
                    idx = int(idx_str)

                    if (
                        idx >= len(self.components)
                        or self.components[idx] is None
                    ):
                        continue

                    comp = self.components[idx]
                    name = comp_data.get('name', '')

                    if name:
                        comp.name_edit.setText(name)

                    comp.phasor_center_layers = list(
                        comp_data.get('phasor_center_layers', [])
                    )

                    gs_harmonics = comp_data.get('gs_harmonics', {})

                    if current_harmonic_key in gs_harmonics:
                        harmonic_data = gs_harmonics[current_harmonic_key]

                        g = harmonic_data.get('g')
                        s = harmonic_data.get('s')
                        lifetime = harmonic_data.get('lifetime')

                        if g is not None:
                            comp.g_edit.setText(f"{g:.3f}")
                        if s is not None:
                            comp.s_edit.setText(f"{s:.3f}")
                        if (
                            lifetime is not None
                            and comp.lifetime_edit is not None
                        ):
                            comp.lifetime_edit.setText(str(lifetime))

                        if g is not None and s is not None:
                            self._create_component_at_coordinates(idx, g, s)

            self._restore_line_and_label_settings(settings)
            self._restore_concentration_ui(settings, current_harmonic)
            self._restore_parameters_ui(settings)

            # Draw visual elements (lines between components) but do NOT
            # run analysis or create fraction layers.
            components_created = [
                c
                for c in self.components
                if c is not None and c.dot is not None
            ]

            if len(components_created) >= 2:
                self.draw_line_between_components()

            self._update_button_states()
            self._update_component_visibility()
            self._update_all_row_coords_labels()
            self._update_component_numbering()
            if self.components:
                self._select_component_item(0)

        except Exception as e:  # noqa: BLE001
            show_error(
                f"Error restoring component settings from metadata: {str(e)}"
            )
        finally:
            self._updating_settings = False

    def _restore_and_recreate_components_from_metadata(self):
        """Restore all components settings, recreate visual elements, and run analysis from metadata."""

        layer_name = self.parent_widget.get_primary_layer_name()

        if not layer_name or layer_name not in self.viewer.layers:
            return

        layer = self.viewer.layers[layer_name]

        # Includes the unsaved edits made while the layer was primary.
        settings = self._read_component_settings(layer)
        if settings is None:
            return

        self._updating_settings = True
        try:
            self._clear_components_display()

            if 'analysis_type' in settings:
                self.analysis_type = settings['analysis_type']
                if hasattr(self, 'analysis_type_combo'):
                    index = self.analysis_type_combo.findText(
                        self.analysis_type
                    )
                    if index >= 0:
                        self.analysis_type_combo.setCurrentIndex(index)

            if 'last_analysis_harmonic' in settings:
                last_harmonic = settings['last_analysis_harmonic']
                if hasattr(self.parent_widget, 'harmonic_spinbox'):
                    self.parent_widget.harmonic_spinbox.setValue(last_harmonic)
                current_harmonic = last_harmonic
            else:
                current_harmonic = getattr(self.parent_widget, 'harmonic', 1)

            current_harmonic_key = str(current_harmonic)

            if 'components' in settings and isinstance(
                settings['components'], dict
            ):
                if settings['components']:
                    max_idx = max(int(k) for k in settings['components'])
                else:
                    max_idx = -1

                while len(self.components) < max_idx + 1:
                    self._add_component_ui(len(self.components))

                while (
                    len(self.components) > max_idx + 1
                    and len(self.components) > 2
                ):
                    last_idx = len(self.components) - 1
                    comp = self.components[last_idx]

                    if comp is not None:
                        if comp.dot is not None:
                            comp.dot.remove()
                            comp.dot = None
                        if comp.text is not None:
                            comp.text.remove()
                            comp.text = None

                        frame = getattr(comp, 'card_frame', None) or getattr(
                            comp, 'row_frame', None
                        )
                        if frame is not None:
                            self.components_layout.removeWidget(frame)
                            frame.deleteLater()
                        elif hasattr(comp, 'ui_elements'):
                            comp_layout = comp.ui_elements.get('comp_layout')
                            if comp_layout is not None:
                                while comp_layout.count():
                                    item = comp_layout.takeAt(0)
                                    if item.widget():
                                        item.widget().deleteLater()
                                self.components_layout.removeItem(comp_layout)

                    self.components.pop()

                for idx_str, comp_data in settings['components'].items():
                    idx = int(idx_str)

                    if (
                        idx >= len(self.components)
                        or self.components[idx] is None
                    ):
                        continue

                    comp = self.components[idx]
                    name = comp_data.get('name', '')

                    if name:
                        comp.name_edit.setText(name)

                    comp.phasor_center_layers = list(
                        comp_data.get('phasor_center_layers', [])
                    )

                    gs_harmonics = comp_data.get('gs_harmonics', {})

                    if current_harmonic_key in gs_harmonics:
                        harmonic_data = gs_harmonics[current_harmonic_key]

                        g = harmonic_data.get('g')
                        s = harmonic_data.get('s')
                        lifetime = harmonic_data.get('lifetime')

                        if g is not None:
                            comp.g_edit.setText(f"{g:.3f}")
                        if s is not None:
                            comp.s_edit.setText(f"{s:.3f}")
                        if (
                            lifetime is not None
                            and comp.lifetime_edit is not None
                        ):
                            comp.lifetime_edit.setText(str(lifetime))

                        if g is not None and s is not None:
                            self._create_component_at_coordinates(idx, g, s)

            self._restore_line_and_label_settings(settings)
            self._restore_concentration_ui(settings, current_harmonic)
            self._restore_parameters_ui(settings)

            components_created = [
                c
                for c in self.components
                if c is not None and c.dot is not None
            ]

            if len(components_created) >= 2:
                analysis_type = settings.get(
                    'analysis_type', 'Linear Projection'
                )

                if (
                    analysis_type
                    in ('Linear Projection', ABSOLUTE_CONCENTRATION)
                    and len(components_created) == 2
                ) or (
                    analysis_type == 'Component Fit'
                    and len(components_created) >= 2
                ):

                    if (
                        analysis_type == 'Component Fit'
                        and len(components_created) > 2
                    ):
                        required_harmonics = self._get_required_harmonics(
                            len(components_created)
                        )

                        harmonics_in_metadata = set()
                        for comp_data in settings['components'].values():
                            gs_harmonics = comp_data.get('gs_harmonics', {})
                            for harmonic_key in gs_harmonics:
                                harmonics_in_metadata.add(int(harmonic_key))

                        if len(harmonics_in_metadata) >= required_harmonics:
                            self._run_analysis()
                            self._restore_fraction_layer_colormaps(
                                settings, current_harmonic_key
                            )

                    else:
                        self._run_analysis()
                        self._restore_fraction_layer_colormaps(
                            settings, current_harmonic_key
                        )

            else:
                if len(components_created) >= 2:
                    self.draw_line_between_components()

            self._update_button_states()
            self._update_component_visibility()
            self._update_all_row_coords_labels()
            self._update_component_numbering()
            if self.components:
                self._select_component_item(0)

        except Exception as e:  # noqa: BLE001
            show_error(
                f"Error restoring component settings from metadata: {str(e)}"
            )
        finally:
            self._updating_settings = False

    def _restore_fraction_layer_colormaps(self, settings, harmonic_key):
        """Restore colormap settings for fraction layers after analysis."""
        if not settings.get('components'):
            return

        for idx_str, comp_data in settings['components'].items():
            idx = int(idx_str)

            gs_harmonics = comp_data.get('gs_harmonics', {})
            if harmonic_key not in gs_harmonics:
                continue

            harmonic_data = gs_harmonics[harmonic_key]

            colormap_name = harmonic_data.get('colormap_name')
            colormap_colors = harmonic_data.get('colormap_colors')
            contrast_limits = harmonic_data.get('contrast_limits')
            gamma = harmonic_data.get('gamma')

            if not (colormap_name or colormap_colors):
                continue

            comp_name = comp_data.get('name') or f"Component {idx + 1}"

            fraction_layer = self._find_fraction_layer_in_viewer(
                comp_name, self.current_image_layer_name
            )

            if fraction_layer is None:
                continue

            with contextlib.suppress(Exception):
                fraction_layer.events.colormap.disconnect(
                    self._on_colormap_changed
                )
                fraction_layer.events.gamma.disconnect(
                    self._on_colormap_changed
                )

            try:
                if colormap_colors is not None:
                    colors = (
                        np.array(colormap_colors)
                        if isinstance(colormap_colors, list)
                        else colormap_colors
                    )
                    from napari.utils.colormaps import Colormap

                    custom_colormap = Colormap(
                        colors=colors, name=colormap_name or "custom"
                    )
                    fraction_layer.colormap = custom_colormap
                elif colormap_name:
                    fraction_layer.colormap = colormap_name

                if contrast_limits:
                    fraction_layer.contrast_limits = tuple(contrast_limits)

                if gamma is not None:
                    fraction_layer.gamma = gamma

            finally:
                fraction_layer.events.colormap.connect(
                    self._on_colormap_changed
                )
                fraction_layer.events.gamma.connect(self._on_colormap_changed)

        if (
            len(settings.get('components', {})) == 2
            and self.analysis_type == "Linear Projection"
        ) and self.comp1_fractions_layer is not None:
            self.fractions_colormap = (
                self.comp1_fractions_layer.colormap.colors
            )
            self.colormap_contrast_limits = (
                self.comp1_fractions_layer.contrast_limits
            )
            self.fractions_gamma = self.comp1_fractions_layer.gamma

        self._update_component_colors()
        self.draw_line_between_components()

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _make_slider_spin_row(
        self,
        label,
        minv,
        maxv,
        value,
        decimals,
        on_value,
        *,
        center_fill=False,
        tooltip=None,
        step=None,
    ):
        """Build a labelled slider + spinbox pair kept in sync.

        ``on_value`` is invoked with the float value whenever either the slider
        or the spinbox changes. The value can therefore be dragged or typed
        directly. Returns ``(row_layout, slider, spin)``.
        """
        factor = 10**decimals
        row = QHBoxLayout()
        lbl = QLabel(label)
        row.addWidget(lbl)

        slider = (
            CenterFillSlider(Qt.Horizontal)
            if center_fill
            else QSlider(Qt.Horizontal)
        )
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

        def on_slider(iv):
            if self._syncing_slider_spin:
                return
            self._syncing_slider_spin = True
            try:
                spin.setValue(iv / factor)
            finally:
                self._syncing_slider_spin = False
            on_value(iv / factor)

        def on_spin(val):
            if self._syncing_slider_spin:
                return
            self._syncing_slider_spin = True
            try:
                slider.setValue(int(round(val * factor)))
            finally:
                self._syncing_slider_spin = False
            on_value(val)

        slider.valueChanged.connect(on_slider)
        spin.valueChanged.connect(on_spin)

        row.addWidget(slider)
        row.addWidget(spin)
        return row, slider, spin

    def _open_plot_settings_dialog(self):
        """Open dialog to edit line and fraction-histogram overlay settings."""
        if self.plot_dialog is not None and self.plot_dialog.isVisible():
            self.plot_dialog.raise_()
            self.plot_dialog.activateWindow()
            return

        self.plot_dialog = QDialog(self)
        self.plot_dialog.setWindowTitle("Component Line & Histogram Settings")
        self.plot_dialog.setMinimumWidth(460)
        vbox = QVBoxLayout(self.plot_dialog)

        # Top row: display checkboxes side by side.
        checks_row = QHBoxLayout()
        self.show_dots_checkbox = QCheckBox("Show component positions")
        self.show_dots_checkbox.setChecked(self.show_component_dots)
        self.show_dots_checkbox.stateChanged.connect(
            self._on_plot_setting_changed
        )
        checks_row.addWidget(self.show_dots_checkbox)
        checks_row.addStretch()
        vbox.addLayout(checks_row)

        # --- Line group -----------------------------------------------------
        line_group = QGroupBox("Line")
        line_layout = QVBoxLayout(line_group)

        self.colormap_line_checkbox = QCheckBox("Overlay colormap")
        self.colormap_line_checkbox.setChecked(self.show_colormap_line)
        self.colormap_line_checkbox.stateChanged.connect(
            self._on_plot_setting_changed
        )
        line_layout.addWidget(self.colormap_line_checkbox)

        width_row, self.line_width_slider, self.line_width_spin = (
            self._make_slider_spin_row(
                "Width:",
                0.5,
                20.0,
                self.line_width,
                1,
                self._on_line_width_changed,
                step=0.5,
            )
        )
        (
            line_transp_row,
            self.line_transparency_slider,
            self.line_transparency_spin,
        ) = self._make_slider_spin_row(
            "Transparency:",
            0.0,
            1.0,
            1.0 - self.line_alpha,
            2,
            self._on_line_transparency_changed,
        )
        top_line_row = QHBoxLayout()
        top_line_row.addLayout(width_row)
        top_line_row.addSpacing(12)
        top_line_row.addLayout(line_transp_row)
        line_layout.addLayout(top_line_row)

        offset_row, self.line_offset_slider, self.line_offset_spin = (
            self._make_slider_spin_row(
                "Offset:",
                -1.0,
                1.0,
                self.line_offset,
                3,
                self._on_line_offset_changed,
                center_fill=True,
                tooltip="Shift the line perpendicular to its direction.",
            )
        )
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Default color:"))
        self.color_button = QPushButton()
        self.color_button.setMaximumWidth(80)
        self.color_button.setStyleSheet(
            f"background-color: {self.default_component_color}; "
            "border: 1px solid black;"
        )
        self.color_button.clicked.connect(self._on_color_button_clicked)
        color_row.addWidget(self.color_button)
        color_row.addStretch()

        bottom_line_row = QHBoxLayout()
        bottom_line_row.addLayout(offset_row)
        bottom_line_row.addSpacing(12)
        bottom_line_row.addLayout(color_row)
        line_layout.addLayout(bottom_line_row)
        vbox.addWidget(line_group)

        # --- Fraction histogram group --------------------------------------
        hist_group = QGroupBox("Fraction histogram overlay")
        hist_layout = QVBoxLayout(hist_group)

        self.fraction_histogram_checkbox = QCheckBox(
            "Overlay fraction histogram"
        )
        self.fraction_histogram_checkbox.setChecked(
            self.show_fraction_histogram
        )
        self.fraction_histogram_checkbox.setToolTip(
            "Overlay the histogram of the first component's fraction on top "
            "of the line joining the components, colored with the line's "
            "colormap. Available for a two-component Linear Projection."
        )
        self.fraction_histogram_checkbox.stateChanged.connect(
            self._on_plot_setting_changed
        )
        hist_layout.addWidget(self.fraction_histogram_checkbox)

        (
            height_row,
            self.histogram_height_slider,
            self.histogram_height_spin,
        ) = self._make_slider_spin_row(
            "Height:",
            0.05,
            1.0,
            self.histogram_overlay_height,
            2,
            self._on_histogram_height_changed,
        )
        (
            hist_transp_row,
            self.histogram_transparency_slider,
            self.histogram_transparency_spin,
        ) = self._make_slider_spin_row(
            "Transparency:",
            0.0,
            1.0,
            1.0 - self.histogram_alpha,
            2,
            self._on_histogram_transparency_changed,
        )
        top_hist_row = QHBoxLayout()
        top_hist_row.addLayout(height_row)
        top_hist_row.addSpacing(12)
        top_hist_row.addLayout(hist_transp_row)
        hist_layout.addLayout(top_hist_row)

        (
            hist_offset_row,
            self.histogram_offset_slider,
            self.histogram_offset_spin,
        ) = self._make_slider_spin_row(
            "Offset:",
            -1.0,
            1.0,
            self.histogram_offset,
            3,
            self._on_histogram_offset_changed,
            center_fill=True,
            tooltip="Shift the histogram relative to the line. Positive keeps "
            "it on one side; negative flips it to the other side. The "
            "magnitude is the distance from the line.",
        )
        hist_layout.addLayout(hist_offset_row)

        # The fraction histogram overlay is only meaningful for a two-component
        # Linear Projection. Disable the whole group in Component Fit mode so
        # its controls cannot be edited when they have no effect.
        histogram_available = self.analysis_type == "Linear Projection"
        hist_group.setEnabled(histogram_available)
        if not histogram_available:
            hist_group.setToolTip(
                "Fraction histogram overlay is only available in "
                "two-component Linear Projection mode."
            )
        vbox.addWidget(hist_group)

        # Buttons
        buttons_layout = QHBoxLayout()
        reset_button = QPushButton("Reset")
        reset_button.clicked.connect(self._reset_plot_settings)
        buttons_layout.addWidget(reset_button)
        buttons_layout.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.plot_dialog.close)
        buttons_layout.addWidget(close_button)
        vbox.addLayout(buttons_layout)

        self.plot_dialog.show()

    def _on_color_button_clicked(self):
        """Handle color button click to open color dialog."""
        color = QColorDialog.getColor()
        if color.isValid():
            self.default_component_color = color.name()

            self.color_button.setStyleSheet(
                f"background-color: {self.default_component_color}; border: 1px solid black;"
            )

            self._update_components_setting_in_metadata(
                'two_component_line_settings.default_component_color',
                self.default_component_color,
            )
            self._on_plot_setting_changed()

    def _update_analysis_options(self):
        """Update available analysis options based on number of components."""
        num_components = len(self.components)
        current_selection = self.analysis_type_combo.currentText()

        self.analysis_type_combo.clear()

        if num_components == 2:
            # An absolute concentration models a two-component mixture.
            self.analysis_type_combo.addItems(
                [
                    "Linear Projection",
                    "Component Fit",
                    ABSOLUTE_CONCENTRATION,
                ]
            )
        else:
            self.analysis_type_combo.addItems(["Component Fit"])

        index = self.analysis_type_combo.findText(current_selection)
        if index >= 0:
            self.analysis_type_combo.setCurrentIndex(index)

        self.analysis_type = self.analysis_type_combo.currentText()

    def _on_analysis_type_changed(self, analysis_type):
        """Handle analysis type change."""
        # Refilling the combobox passes through an empty selection first.
        if not analysis_type:
            return
        was_concentration = self._is_concentration()
        self.analysis_type = analysis_type

        if analysis_type == "Linear Projection":
            self.calculate_button.setText("Display Component Fraction Images")
        elif analysis_type == ABSOLUTE_CONCENTRATION:
            self.calculate_button.setText("Calculate Absolute Concentrations")
        else:
            self.calculate_button.setText("Run Multi-Component Analysis")

        self._update_concentration_visibility()
        self._refresh_parameter_rows()
        self.draw_line_between_components()
        if was_concentration != self._is_concentration():
            # Fractions and concentrations are different quantities: the
            # histogram, its axis and the layers it follows all switch over.
            self._configure_histogram_for_mode()
            self.on_layer_selection_changed()
        else:
            # A linear projection only has the first two components'
            # fractions, so switching method can leave a criterion without
            # a component.
            self._sync_filter_ui()
        self._refresh_run_button_if_ready()
        self.request_autoupdate()

    def _on_harmonic_changed(self, new_harmonic):
        """Handle harmonic changes - store current components and restore for new harmonic."""
        self._clear_components_display()
        self.current_harmonic = new_harmonic

        self._refresh_components_info_label()
        self._restore_components_for_harmonic(new_harmonic)
        if self._is_concentration():
            # The reference phasor belongs to a harmonic, as the
            # components' positions do.
            self._restore_reference_for_harmonic(new_harmonic)
        self._update_component_visibility()

        if self._analysis_attempted:
            self._update_all_component_styling()

        if self.parent_widget is not None:
            self._update_lifetime_inputs_visibility()

    def _refresh_components_info_label(self):
        """Update the components info label with colored harmonic text."""
        self.components_info_label.setText(
            f"Components at <span style='color: #00FFFF;'>harmonic {self.current_harmonic}</span>"
        )

    def _get_required_harmonics(self, num_components):
        """Minimum number of harmonics required for ``num_components``.

        Delegates to the shared :func:`napari_phasors._utils.
        required_component_harmonics` so the interactive tab and the batch
        analysis pipeline stay in agreement.
        """
        return required_component_harmonics(num_components)

    def _clear_components_display(self):
        """Clear component display without removing from storage."""
        for comp in self.components:
            if comp is not None:
                if comp.dot is not None:
                    comp.dot.remove()
                    comp.dot = None
                if comp.text is not None:
                    comp.text.remove()
                    comp.text = None

                comp.g_edit.clear()
                comp.s_edit.clear()

        if (
            hasattr(self, 'component_polygon')
            and self.component_polygon is not None
        ):
            with contextlib.suppress(ValueError, AttributeError):
                self.component_polygon.remove()
            self.component_polygon = None

        if self.component_line is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_line.remove()
            self.component_line = None

        self._remove_histogram_overlay()

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _restore_components_for_harmonic(self, harmonic):
        """Restore component states for a specific harmonic."""
        if not self.current_image_layer_name:
            return

        try:
            layer = self.viewer.layers[self.current_image_layer_name]
        except KeyError:
            self.current_image_layer_name = None
            return

        settings = self._read_component_settings(layer)
        if settings is None:
            return

        components_data = settings.get('components', {})
        harmonic_key = str(harmonic)

        components_with_data = set()
        # A chosen labels colour belongs to the component, not to a harmonic,
        # so it is restored whether or not this harmonic has coordinates.
        restored_colors = {}

        for idx_str, comp_data in components_data.items():
            idx = int(idx_str)

            if idx >= len(self.components) or self.components[idx] is None:
                continue

            stored_color = _as_hex(comp_data.get('label_color'))
            if stored_color:
                restored_colors[idx] = stored_color

            comp = self.components[idx]
            gs_harmonics = comp_data.get('gs_harmonics', {})

            if harmonic_key not in gs_harmonics:
                comp.g_edit.clear()
                comp.s_edit.clear()
                if comp.lifetime_edit is not None:
                    comp.lifetime_edit.clear()
                continue

            harmonic_data = gs_harmonics[harmonic_key]
            g = harmonic_data.get('g')
            s = harmonic_data.get('s')

            if g is None or s is None:
                comp.g_edit.clear()
                comp.s_edit.clear()
                if comp.lifetime_edit is not None:
                    comp.lifetime_edit.clear()
                continue

            components_with_data.add(idx)

            comp.g_edit.setText(f"{g:.3f}")
            comp.s_edit.setText(f"{s:.3f}")

            stored_name = comp_data.get('name', '')
            current_name = comp.name_edit.text().strip()
            if stored_name and (
                not current_name or current_name.startswith("Component ")
            ):
                comp.name_edit.setText(stored_name)

            lifetime = harmonic_data.get('lifetime')
            if lifetime is not None and comp.lifetime_edit is not None:
                comp.lifetime_edit.setText(str(lifetime))
            elif comp.lifetime_edit is not None:
                comp.lifetime_edit.clear()

            self._create_component_at_coordinates(idx, g, s)

        self._component_label_colors = restored_colors

        for comp in self.components:
            if comp is not None and comp.idx not in components_with_data:
                comp.g_edit.clear()
                comp.s_edit.clear()
                if comp.lifetime_edit is not None:
                    comp.lifetime_edit.clear()

                if comp.dot is not None:
                    comp.dot.remove()
                    comp.dot = None
                if comp.text is not None:
                    comp.text.remove()
                    comp.text = None

        self.draw_line_between_components()
        self._update_component_colors()
        self._update_all_row_coords_labels()
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _open_label_style_dialog(self):
        """Open dialog to edit label style settings."""
        if self.style_dialog is not None and self.style_dialog.isVisible():
            self.style_dialog.raise_()
            self.style_dialog.activateWindow()
            return

        self.style_dialog = QDialog(self)
        self.style_dialog.setWindowTitle("Component Label Style")
        vbox = QVBoxLayout(self.style_dialog)

        row = QHBoxLayout()
        row.addWidget(QLabel("Size:"))
        self.fontsize_spin = QSpinBox()
        self.fontsize_spin.setRange(6, 72)
        self.fontsize_spin.setValue(self.label_fontsize)
        self.fontsize_spin.valueChanged.connect(self._on_label_style_changed)
        row.addWidget(self.fontsize_spin)

        self.bold_checkbox = QCheckBox("Bold")
        self.bold_checkbox.setChecked(self.label_bold)
        self.bold_checkbox.stateChanged.connect(self._on_label_style_changed)
        row.addWidget(self.bold_checkbox)

        self.italic_checkbox = QCheckBox("Italic")
        self.italic_checkbox.setChecked(self.label_italic)
        self.italic_checkbox.stateChanged.connect(self._on_label_style_changed)
        row.addWidget(self.italic_checkbox)

        self.color_button = QPushButton("Color")
        self.color_button.clicked.connect(self._pick_label_color)
        row.addWidget(self.color_button)

        row.addStretch()
        vbox.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.style_dialog.close)
        vbox.addWidget(buttons)

        self.style_dialog.show()

    def _reset_plot_settings(self):
        """Reset all plot settings to their default values."""
        default_show_colormap_line = True
        default_show_component_dots = True
        default_line_offset = 0.0
        default_line_width = 3.0
        default_line_alpha = 1
        default_component_color = 'dimgray'

        default_show_fraction_histogram = False
        default_histogram_overlay_height = 0.3
        default_histogram_offset = 0.0
        default_histogram_alpha = 0.75

        self.show_colormap_line = default_show_colormap_line
        self.show_component_dots = default_show_component_dots
        self.line_offset = default_line_offset
        self.line_width = default_line_width
        self.line_alpha = default_line_alpha
        self.default_component_color = default_component_color
        self.show_fraction_histogram = default_show_fraction_histogram
        self.histogram_overlay_height = default_histogram_overlay_height
        self.histogram_offset = default_histogram_offset
        self.histogram_alpha = default_histogram_alpha

        self.colormap_line_checkbox.setChecked(default_show_colormap_line)
        self.show_dots_checkbox.setChecked(default_show_component_dots)

        if hasattr(self, 'fraction_histogram_checkbox'):
            self.fraction_histogram_checkbox.setChecked(
                default_show_fraction_histogram
            )

        # Updating the spinboxes cascades to the linked sliders and their
        # value handlers, so this both refreshes the UI and re-applies state.
        for attr, val in (
            ('line_offset_spin', default_line_offset),
            ('line_width_spin', default_line_width),
            ('line_transparency_spin', 1.0 - default_line_alpha),
            ('histogram_height_spin', default_histogram_overlay_height),
            ('histogram_offset_spin', default_histogram_offset),
            ('histogram_transparency_spin', 1.0 - default_histogram_alpha),
        ):
            spin = getattr(self, attr, None)
            if spin is not None:
                spin.setValue(val)

        if hasattr(self, 'color_button'):
            self.color_button.setStyleSheet(
                f"background-color: {default_component_color}; border: 1px solid black;"
            )

        for comp in self.components:
            if comp.dot is not None:
                comp.dot.set_alpha(default_line_alpha)

        components_tab_is_active = (
            self.parent_widget is not None
            and getattr(self.parent_widget, "tab_widget", None) is not None
            and self.parent_widget.tab_widget.currentWidget()
            is self.parent_widget.components_tab
        )
        self.set_artists_visible(components_tab_is_active)

        self.draw_line_between_components()
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def get_all_artists(self):
        """Get all matplotlib artists."""
        artists = []
        for comp in self.components:
            if comp is not None:
                if comp.dot is not None:
                    artists.append(comp.dot)
                if comp.text is not None:
                    artists.append(comp.text)
        if self.component_line is not None:
            artists.append(self.component_line)
        if self.component_polygon is not None:
            artists.append(self.component_polygon)
        if self.component_histogram is not None:
            hist_artists = self.component_histogram
            if not isinstance(hist_artists, (list, tuple)):
                hist_artists = [hist_artists]
            artists.extend(hist_artists)
        return artists

    def set_artists_visible(self, visible):
        """Set visibility of all artists created by this widget."""
        for comp in self.components:
            if comp is not None:
                if comp.dot is not None:
                    comp.dot.set_visible(visible and self.show_component_dots)
                if comp.text is not None:
                    comp.text.set_visible(visible)
        if self.component_line is not None:
            self.component_line.set_visible(visible)
        if self.component_polygon is not None:
            self.component_polygon.set_visible(visible)
        if self.component_histogram is not None:
            hist_artists = self.component_histogram
            if not isinstance(hist_artists, (list, tuple)):
                hist_artists = [hist_artists]
            for artist in hist_artists:
                artist.set_visible(visible)

    def clear_artists(self):
        """Clear (remove) all artists created by this widget."""
        self._clear_components()

    def _on_plot_setting_changed(self):
        """Handle changes to plot settings from dialog."""
        if hasattr(self, 'colormap_line_checkbox'):
            self.show_colormap_line = self.colormap_line_checkbox.isChecked()
            self._update_components_setting_in_metadata(
                'two_component_line_settings.show_colormap_line',
                self.show_colormap_line,
            )

        if hasattr(self, 'show_dots_checkbox'):
            self.show_component_dots = self.show_dots_checkbox.isChecked()
            self._update_components_setting_in_metadata(
                'two_component_line_settings.show_component_dots',
                self.show_component_dots,
            )

        if hasattr(self, 'fraction_histogram_checkbox'):
            self.show_fraction_histogram = (
                self.fraction_histogram_checkbox.isChecked()
            )
            self._update_components_setting_in_metadata(
                'two_component_line_settings.show_fraction_histogram',
                self.show_fraction_histogram,
            )

        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]

        if (
            len(active_components) == 2
            and self.show_colormap_line
            and self.fractions_colormap is not None
        ) or len(active_components) > 2:
            self._update_component_colors()
        else:
            for comp in self.components:
                if comp.dot is not None:
                    comp.dot.set_color(
                        self._dot_color(comp.idx, self.default_component_color)
                    )

        components_tab_is_active = (
            self.parent_widget is not None
            and getattr(self.parent_widget, "tab_widget", None) is not None
            and self.parent_widget.tab_widget.currentWidget()
            is self.parent_widget.components_tab
        )
        self.set_artists_visible(components_tab_is_active)

        self.draw_line_between_components()
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _on_line_offset_changed(self, value):
        """Handle changes to line offset (float, data units)."""
        self.line_offset = float(value)
        self._update_components_setting_in_metadata(
            'two_component_line_settings.line_offset', self.line_offset
        )
        self.draw_line_between_components()
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _on_histogram_height_changed(self, value):
        """Handle changes to the fraction histogram overlay height (float)."""
        self.histogram_overlay_height = float(value)
        self._update_components_setting_in_metadata(
            'two_component_line_settings.histogram_overlay_height',
            self.histogram_overlay_height,
        )
        if self.show_fraction_histogram:
            self.draw_line_between_components()
            if self.parent_widget is not None:
                self.parent_widget.canvas_widget.canvas.draw_idle()

    def _on_histogram_offset_changed(self, value):
        """Handle changes to the fraction histogram overlay offset (float)."""
        self.histogram_offset = float(value)
        self._update_components_setting_in_metadata(
            'two_component_line_settings.histogram_offset',
            self.histogram_offset,
        )
        if self.show_fraction_histogram:
            self.draw_line_between_components()
            if self.parent_widget is not None:
                self.parent_widget.canvas_widget.canvas.draw_idle()

    def _on_histogram_transparency_changed(self, value):
        """Handle changes to the histogram transparency (0=opaque, 1=clear)."""
        self.histogram_alpha = 1.0 - float(value)
        self._update_components_setting_in_metadata(
            'two_component_line_settings.histogram_alpha',
            self.histogram_alpha,
        )
        if self.show_fraction_histogram:
            self.draw_line_between_components()
            if self.parent_widget is not None:
                self.parent_widget.canvas_widget.canvas.draw_idle()

    def _on_line_width_changed(self, value):
        """Handle changes to line width (float)."""
        self.line_width = float(value)
        self._update_components_setting_in_metadata(
            'two_component_line_settings.line_width', self.line_width
        )

        if isinstance(self.component_line, LineCollection):
            with contextlib.suppress(Exception):
                self.component_line.set_linewidths([self.line_width])

            if self.parent_widget is not None:
                self.parent_widget.canvas_widget.canvas.draw_idle()
        else:
            self.draw_line_between_components()
            if self.parent_widget is not None:
                self.parent_widget.canvas_widget.canvas.draw_idle()

    def _on_line_transparency_changed(self, value):
        """Handle changes to line transparency (0=opaque, 1=clear)."""
        self.line_alpha = 1.0 - float(value)
        self._update_components_setting_in_metadata(
            'two_component_line_settings.line_alpha', self.line_alpha
        )

        if self.component_line is not None and hasattr(
            self.component_line, 'set_alpha'
        ):
            self.component_line.set_alpha(self.line_alpha)

        for comp in self.components:
            if comp.dot is not None:
                comp.dot.set_alpha(self.line_alpha)

        self.draw_line_between_components()
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _pick_label_color(self):
        """Open color dialog to pick label color."""
        color = QColorDialog.getColor()
        if color.isValid():
            self.label_color = color.name()
            self._update_components_setting_in_metadata(
                'two_components_label_settings.color', self.label_color
            )
            self._apply_styles_to_labels()

    def _on_label_style_changed(self):
        """Handle changes to label style settings."""
        self.label_fontsize = self.fontsize_spin.value()
        self.label_bold = self.bold_checkbox.isChecked()
        self.label_italic = self.italic_checkbox.isChecked()
        self._update_components_setting_in_metadata(
            'two_components_label_settings.fontsize', self.label_fontsize
        )
        self._update_components_setting_in_metadata(
            'two_components_label_settings.bold', self.label_bold
        )
        self._update_components_setting_in_metadata(
            'two_components_label_settings.italic', self.label_italic
        )
        self._apply_styles_to_labels()

    def _apply_styles_to_labels(self):
        """Apply current style settings to all component labels."""
        weight = 'bold' if self.label_bold else 'normal'
        style = 'italic' if self.label_italic else 'normal'
        for comp in self.components:
            if comp.text is not None:
                comp.text.set_fontsize(self.label_fontsize)
                comp.text.set_fontweight(weight)
                comp.text.set_fontstyle(style)
                comp.text.set_color(self.label_color)
        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def _update_lifetime_inputs_visibility(self):
        """Show/hide lifetime inputs depending on frequency availability."""
        has_freq = False

        try:
            has_freq = (
                self.parent_widget is not None
                and hasattr(self.parent_widget, '_get_frequency_from_layer')
                and self.parent_widget._get_frequency_from_layer() is not None
            )
        except (AttributeError, TypeError):
            has_freq = False

        for _i, comp in enumerate(self.components):
            if comp is not None and (
                hasattr(comp, 'ui_elements')
                and 'lifetime_label' in comp.ui_elements
            ):
                comp.ui_elements['lifetime_label'].setVisible(has_freq)

                if comp.lifetime_edit is not None:
                    comp.lifetime_edit.setVisible(has_freq)

                    from qtpy.QtWidgets import QSizePolicy

                    if has_freq:
                        comp.lifetime_edit.setSizePolicy(
                            QSizePolicy.Expanding, QSizePolicy.Fixed
                        )
                        comp.ui_elements['lifetime_label'].setSizePolicy(
                            QSizePolicy.Fixed, QSizePolicy.Fixed
                        )
                    else:
                        comp.lifetime_edit.setSizePolicy(
                            QSizePolicy.Ignored, QSizePolicy.Ignored
                        )
                        comp.ui_elements['lifetime_label'].setSizePolicy(
                            QSizePolicy.Ignored, QSizePolicy.Ignored
                        )

        # A component follows its lifetime (and so the frequency) only when
        # it has no position yet or the lifetime was typed in. A pinned
        # component keeps its coordinates: the lifetime shown for a point
        # inside the semicircle is its projection onto it, so placing from it
        # would pull the component onto the semicircle.
        if has_freq:
            harmonic = getattr(self.parent_widget, 'harmonic', 1)
            for i, comp in enumerate(self.components):
                if (
                    comp is not None
                    and (
                        comp.dot is None
                        or self._is_placed_from_lifetime(i, harmonic)
                    )
                    and comp.lifetime_edit is not None
                    and comp.lifetime_edit.text().strip()
                ):
                    self._update_component_from_lifetime(i)

    def _update_component_input_styling(self, idx: int):
        """Update the styling of component input fields based on their state."""
        if idx >= len(self.components) or self.components[idx] is None:
            return

        if not self._analysis_attempted:
            return

        comp = self.components[idx]

        has_g_value = comp.g_edit.text().strip() != ""
        has_s_value = comp.s_edit.text().strip() != ""

        if has_g_value and has_s_value:
            comp.g_edit.setStyleSheet("")
            comp.s_edit.setStyleSheet("")
        else:
            if self._should_highlight_missing_components():
                comp.g_edit.setStyleSheet(
                    "background-color: #330000; border: 2px solid #cc0000;"
                )
                comp.s_edit.setStyleSheet(
                    "background-color: #330000; border: 2px solid #cc0000;"
                )
            else:
                comp.g_edit.setStyleSheet("")
                comp.s_edit.setStyleSheet("")

    def _should_highlight_missing_components(self):
        """Check if we should highlight missing component locations."""
        num_total_components = len(
            [c for c in self.components if c is not None]
        )

        if num_total_components < 2:
            return False

        required_harmonics = self._get_required_harmonics(num_total_components)

        if required_harmonics <= 1:
            return False

        harmonics_with_components = self._get_harmonics_with_components()

        return len(harmonics_with_components) < required_harmonics

    def _update_all_component_styling(self):
        """Update styling for all component input fields."""
        for comp in self.components:
            if comp is not None:
                self._update_component_input_styling(comp.idx)
        self._refresh_component_color_buttons()

    def _is_placed_from_lifetime(self, idx: int, harmonic: int) -> bool:
        """Return whether component *idx* was placed by typing its lifetime."""
        block = self._read_component_settings(self._current_layer()) or {}
        entry = (
            (block.get('components') or {})
            .get(str(idx), {})
            .get('gs_harmonics', {})
            .get(str(harmonic), {})
        )
        return bool(entry.get('from_lifetime'))

    def _on_lifetime_edited(self, idx: int):
        """Place component *idx* from a lifetime the user typed.

        Qt also reports leaving the box as a finished edit, which would
        snap a pinned component onto the semicircle from the lifetime shown
        for it, so only a changed text is applied.
        """
        edit = self.components[idx].lifetime_edit
        if not edit.isModified():
            return
        edit.setModified(False)
        self._update_component_from_lifetime(idx)

    def _update_component_from_lifetime(self, idx: int):
        """Update component G/S coordinates based on lifetime input for all available harmonics."""
        comp = self.components[idx]
        txt = comp.lifetime_edit.text().strip()

        if not txt:
            return

        try:
            lifetime = float(txt)
        except ValueError:
            return

        freq = self.parent_widget._get_frequency_from_layer()
        if freq is None:
            return

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        available_harmonics = self._get_available_harmonics()
        if not available_harmonics:
            # The layer does not report its harmonics, either because none is
            # selected or because its format carries no harmonic metadata.
            # The lifetime still defines a position on the universal circle
            # for the harmonic on display, so place the component there
            # instead of dropping the input.
            available_harmonics = [current_harmonic]

        self._updating_from_lifetime = True
        try:
            for harmonic in available_harmonics:
                re, im = phasor_from_lifetime(freq * harmonic, lifetime)
                # Always plain floats: they are stored in the layer settings,
                # which are serialised to JSON on export.
                re = float(np.asarray(re).ravel()[0])
                im = float(np.asarray(im).ravel()[0])

                self._update_component_gs_coords(idx, harmonic, re, im)
                self._update_component_lifetime(
                    idx, harmonic, lifetime, from_lifetime=True
                )

                if harmonic == current_harmonic:
                    # The text boxes show three decimals, but the component is
                    # placed from the exact coordinates so it lands on the
                    # universal circle instead of up to ~5e-4 off it.
                    comp.g_edit.setText(f"{re:.3f}")
                    comp.s_edit.setText(f"{im:.3f}")
                    self._apply_component_coords(idx, re, im)
        finally:
            self._updating_from_lifetime = False

        # ``_apply_component_coords`` only moves the artist; a plain
        # ``draw_idle`` can restore a blit background that still holds the dot
        # at its old position. Force a full draw, as every other path that
        # moves a component does.
        self._redraw(force=True)

    def _get_lifetime_from_coords(self, x, y, harmonic):
        """Calculate normal lifetime from coordinates x, y at a given harmonic."""
        if self.parent_widget is None:
            return None
        try:
            freq = self.parent_widget._get_frequency_from_layer()
            if freq is None:
                return None
            frequency = freq * harmonic
            lifetime = phasor_to_normal_lifetime(x, y, frequency=frequency)
            if np.ndim(lifetime) > 0:
                lifetime = float(np.array(lifetime).ravel()[0])
            if np.isfinite(lifetime):
                return lifetime
        except (ValueError, TypeError, AttributeError):
            pass
        return None

    def _populate_select_menu(self, idx, menu):
        """Dynamically populate the select button menu with available cursor/intersect options."""
        menu.clear()

        # 1. Option: Select on plot
        select_plot_action = menu.addAction("Select on plot")
        select_plot_action.triggered.connect(
            lambda: self._select_component(idx)
        )

        # 2. Option: Select from phasor center
        select_center_action = menu.addAction(
            "Select from layer(s) phasor center"
        )
        select_center_action.triggered.connect(
            lambda _, curr_idx=idx: self._select_from_phasor_center(curr_idx)
        )

        # 3. Option: Select from cursor center (submenu)
        cursor_menu = menu.addMenu("Select from cursor center")

        # Gather all available cursors from SelectionWidget
        cursors_added = False
        selection_tab = getattr(self.parent_widget, 'selection_tab', None)
        if selection_tab is not None:
            # A. Cursor-selection cursors (circular / elliptical / polar)
            cursor_widget = getattr(
                selection_tab, 'cursor_selection_widget', None
            )
            if cursor_widget and hasattr(cursor_widget, '_cursors'):
                type_labels = {
                    'circular': 'Circular',
                    'elliptic': 'Elliptical',
                    'polar': 'Polar',
                }
                for i, cursor in enumerate(cursor_widget._cursors):
                    harmonic = cursor.get('harmonic', 1)
                    color = cursor.get('color')
                    cursor_type = cursor.get('type', 'circular')
                    if cursor_type == 'polar':
                        phase_min = cursor.get('phase_min')
                        phase_max = cursor.get('phase_max')
                        mod_min = cursor.get('modulation_min')
                        mod_max = cursor.get('modulation_max')
                        if any(
                            v is None
                            for v in [phase_min, phase_max, mod_min, mod_max]
                        ):
                            continue
                        phase_center = (phase_min + phase_max) / 2.0
                        mod_center = (mod_min + mod_max) / 2.0
                        g = mod_center * np.cos(np.deg2rad(phase_center))
                        s = mod_center * np.sin(np.deg2rad(phase_center))
                    else:
                        g = cursor.get('g')
                        s = cursor.get('s')
                        if g is None or s is None:
                            continue
                    label = type_labels.get(cursor_type, 'Cursor')
                    name = f"{label} {i + 1} (H{harmonic})"
                    text = f"{name}: G={g:.3f}, S={s:.3f}"
                    action = QWidgetAction(cursor_menu)
                    action.setText(text)
                    action_widget = ColorActionWidget(
                        text, color, action, cursor_menu
                    )
                    action.setDefaultWidget(action_widget)
                    action.triggered.connect(
                        lambda _, g_val=g, s_val=s: self._set_component_coords_from_menu(
                            idx, g_val, s_val
                        )
                    )
                    cursor_menu.addAction(action)
                    cursors_added = True

            # D. GMM Clusters
            cluster_widget = getattr(
                selection_tab, 'automatic_clustering_widget', None
            )
            if cluster_widget and hasattr(cluster_widget, '_clusters'):
                for i, cluster in enumerate(cluster_widget._clusters):
                    g = cluster.get('g')
                    s = cluster.get('s')
                    harmonic = cluster.get('harmonic', 1)
                    color = cluster.get('color')
                    if g is not None and s is not None:
                        name = f"Cluster {i + 1} (H{harmonic})"
                        text = f"{name}: G={g:.3f}, S={s:.3f}"
                        action = QWidgetAction(cursor_menu)
                        action.setText(text)
                        action_widget = ColorActionWidget(
                            text, color, action, cursor_menu
                        )
                        action.setDefaultWidget(action_widget)
                        action.triggered.connect(
                            lambda _, g_val=g, s_val=s: self._set_component_coords_from_menu(
                                idx, g_val, s_val
                            )
                        )
                        cursor_menu.addAction(action)
                        cursors_added = True

        if not cursors_added:
            empty_action = cursor_menu.addAction("No active cursors")
            empty_action.setEnabled(False)

        # 4. Option: Auto intersect (For all components except the first one)
        if idx > 0:
            auto_action = menu.addAction("Auto intersect semicircle")
            auto_action.triggered.connect(
                lambda _, curr_idx=idx: self._auto_place_component_by_index(
                    curr_idx
                )
            )

    def _set_component_coords_from_menu(self, idx, g, s):
        """Set component coordinates from a selection option, including lifetime calculation."""
        comp = self.components[idx]
        if comp is None:
            return

        comp.g_edit.setText(f"{g:.3f}")
        comp.s_edit.setText(f"{s:.3f}")

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        lifetime = self._get_lifetime_from_coords(g, s, current_harmonic)

        self._updating_from_lifetime = True
        try:
            if comp.lifetime_edit is not None:
                if lifetime is not None:
                    comp.lifetime_edit.setText(f"{lifetime:.3f}")
                else:
                    comp.lifetime_edit.clear()

            self._on_component_coords_changed(idx)
            self._update_component_lifetime(idx, current_harmonic, lifetime)
        finally:
            self._updating_from_lifetime = False

        self._redraw(force=True)

    def _on_component_coords_changed(self, idx: int):
        """Handle changes to component G/S coordinates from text inputs."""
        comp = self.components[idx]
        try:
            x = float(comp.g_edit.text())
            y = float(comp.s_edit.text())
        except ValueError:
            return

        self._apply_component_coords(idx, x, y)

    def _apply_component_coords(self, idx: int, x: float, y: float):
        """Move a component to ``(x, y)`` and store it for the current harmonic.

        Kept separate from :meth:`_on_component_coords_changed` so callers that
        already hold exact coordinates -- such as the lifetime input, whose
        position is analytically on the universal circle -- can place the
        component without going through the G/S text boxes, which are rounded
        to three decimals for display and would nudge the component off the
        circle.
        """
        comp = self.components[idx]
        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        self._update_component_gs_coords(idx, current_harmonic, x, y)

        if comp.lifetime_edit is not None and not self._updating_from_lifetime:
            comp.lifetime_edit.clear()
            self._update_component_lifetime(idx, current_harmonic, None)

        if comp.dot is not None:
            comp.dot.set_data([x], [y])
            if comp.text is not None:
                ox, oy = comp.text_offset
                comp.text.set_position((x + ox, y + oy))
            self.draw_line_between_components()
        else:
            self._create_component_at_coordinates(idx, x, y)

        # Placing a component for the first time is what gives it a fraction
        # to be filtered on, so the card list follows the plot.
        self._sync_filter_ui()
        self.request_autoupdate()

    def _on_component_name_edited(self, idx: int):
        """Follow every keystroke in the name field, cheaply.

        Only this card's own labels are updated. Everything a rename implies
        for the rest of the plugin — layer names, metadata, the phasor plot
        label and the histogram/statistics series — waits for the edit to be
        committed in :meth:`_on_component_name_changed`, so typing a name does
        not trigger a full re-render per letter.
        """
        comp = self.components[idx]
        name = comp.name_edit.text().strip()
        if getattr(comp, 'name_label', None) is not None:
            comp.name_label.setText(name if name else f"Component {idx + 1}")
        self._refresh_editor_title()
        self._refresh_concentration_names()
        self._refresh_parameter_rows()

    def _on_component_name_changed(self, idx: int):
        """Apply a committed component name (Enter pressed or focus lost)."""
        comp = self.components[idx]
        name = comp.name_edit.text().strip()

        self._on_component_name_edited(idx)

        old_name = None
        if not self._updating_settings and self.current_image_layer_name:
            # Check if layer still exists (defensive check for cleanup/teardown)
            if self.current_image_layer_name not in self.viewer.layers:
                return
            layer = self.viewer.layers[self.current_image_layer_name]
            settings = self._read_component_settings(layer)
            if settings is not None:
                entry = settings.get('components', {}).get(str(idx))
                if isinstance(entry, dict):
                    old_name = entry.get('name')

            renamed = old_name != name
            if renamed:
                self._update_fraction_layer_names(idx, old_name, name)

            self._update_component_name(idx, name)

            if renamed:
                self._propagate_component_name(idx, old_name, name)
                # After the metadata carries the new name, so the selector is
                # repopulated from the names the rest of the tab now reports.
                self._refresh_histogram_after_rename(idx, old_name, name)
                self._persist_component_filter_names()
                self._sync_filter_ui()
                self._rename_label_layers_for_component(idx)

        if comp.dot is None:
            return

        prev_pos = None
        if comp.text is not None:
            prev_pos = comp.text.get_position()
            comp.text.remove()
            comp.text = None

        if name:
            dx, dy = comp.dot.get_data()
            if prev_pos is None:
                ox, oy = comp.text_offset
                base_x, base_y = dx[0] + ox, dy[0] + oy
            else:
                base_x, base_y = prev_pos
                comp.text_offset = (base_x - dx[0], base_y - dy[0])
            ax = self.parent_widget.canvas_widget.figure.gca()
            comp.text = ax.text(
                base_x,
                base_y,
                name,
                fontsize=self.label_fontsize,
                fontweight='bold' if self.label_bold else 'normal',
                fontstyle='italic' if self.label_italic else 'normal',
                color=self.label_color,
                picker=True,
            )

        self.parent_widget.canvas_widget.canvas.draw_idle()

    def _propagate_component_name(self, idx: int, old_name: str, name: str):
        """Give every analysed image the same name for this component.

        One analysis runs on all the selected images at once, so a component's
        name belongs to the analysis rather than to the primary image. Linear
        Projection fraction layers carry the name in their layer name, while
        Component Fit layers read it from their own source image's settings —
        both have to follow the rename, or the other images keep reporting the
        old name and the histogram offers it as a separate component.
        """
        old_display = old_name or f"Component {idx + 1}"
        new_display = name or f"Component {idx + 1}"
        stored_name = name if name else None

        for layer in list(self.viewer.layers):
            if not isinstance(layer, Image):
                continue

            # Component Fit: the display name lives in the source's settings.
            tag = layer.metadata.get('phasor_component_fraction')
            if isinstance(tag, dict) and tag.get('component_index') == idx:
                source = tag.get('source_layer')
                if source and source in self.viewer.layers:
                    source_layer = self.viewer.layers[source]
                    components = (
                        source_layer.metadata.get('settings', {})
                        .get('component_analysis', {})
                        .get('components', {})
                    )
                    entry = components.get(str(idx))
                    if isinstance(entry, dict):
                        # Renaming an existing output: stored right away.
                        store = self._settings_store()
                        if store is not None:
                            store.update_committed(
                                [source_layer],
                                'component_analysis',
                                ('components', str(idx), 'name'),
                                stored_name,
                            )
                        else:
                            entry['name'] = stored_name
                # A concentration map is named after its component, unless
                # the user renamed it.
                if tag.get('analysis_type') == ABSOLUTE_CONCENTRATION:
                    new_layer_name = analysis_layer_name(
                        concentration_analysis_label(new_display), source
                    )
                    if (
                        layer.name
                        == analysis_layer_name(
                            concentration_analysis_label(old_display), source
                        )
                        and new_layer_name not in self.viewer.layers
                    ):
                        layer.name = new_layer_name
                continue

            # Linear Projection: the display name is part of the layer name.
            # The primary image's layer is renamed by
            # :meth:`_update_fraction_layer_names`, which also refreshes
            # ``comp1_fractions_layer``.
            base, label = split_analysis_layer_name(layer.name)
            parsed = parse_component_analysis_label(label)
            if parsed is None or parsed[1] != old_display:
                continue
            if base == phasor_layer_base_name(self.current_image_layer_name):
                continue
            new_layer_name = analysis_layer_name(
                component_analysis_label(
                    new_display, is_component_fit_label(label)
                ),
                self._source_layer_name_for_base(base),
            )
            if new_layer_name not in self.viewer.layers:
                layer.name = new_layer_name

    def _refresh_histogram_after_rename(
        self, idx: int, old_name: str, new_name: str
    ):
        """Follow a component rename in the selector, plot and statistics.

        The component name is the histogram's series name and the statistics
        table's column prefix, so renaming one has to repopulate the selector
        (carrying the checked components across the new name), redraw the
        curves and relabel the columns.
        """
        if not hasattr(self, '_histogram_components'):
            return
        old_display = old_name or f"Component {idx + 1}"
        new_display = new_name or f"Component {idx + 1}"
        if old_display == new_display:
            return

        self._update_histogram_component_toggles(
            renamed={old_display: new_display}
        )
        self._sync_fraction_layer_visibility()
        self.update_component_histogram()

    def _update_fraction_layer_names(
        self, idx: int, old_name: str, new_name: str
    ):
        """Update the names of the fraction layers when component names change."""
        if not self.current_image_layer_name:
            return

        # Only handle comp1 layer (idx == 0) for two-component linear projection
        # Component fit creates individual fraction layers per component
        if idx > 0 and self.analysis_type == "Linear Projection":
            return

        old_display_name = old_name if old_name else f"Component {idx + 1}"
        new_display_name = new_name if new_name else f"Component {idx + 1}"

        source = self.current_image_layer_name
        fit = self.analysis_type != "Linear Projection"
        layer_obj = self._find_fraction_layer_in_viewer(
            old_display_name, source, fit=fit
        )
        if layer_obj is None and old_name:
            # The layer may still carry the default "Component N" name.
            layer_obj = self._find_fraction_layer_in_viewer(
                f"Component {idx + 1}", source, fit=fit
            )
        if layer_obj is None:
            return

        new_layer_name = analysis_layer_name(
            component_analysis_label(new_display_name, fit), source
        )
        if new_layer_name == layer_obj.name or (
            new_layer_name in self.viewer.layers
        ):
            return
        layer_obj.name = new_layer_name
        if idx == 0:
            self.comp1_fractions_layer = layer_obj

    def _create_component_at_coordinates(self, idx: int, x: float, y: float):
        """Create a component dot and label at specified coordinates."""
        if self.parent_widget is None:
            return
        comp = self.components[idx]

        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]

        active_count_after = len(active_components) + 1

        try:
            colors = self._get_component_colors_for_count(active_count_after)

            if len(colors) > idx:
                color = colors[idx]
            else:
                color = self.component_colors[idx % len(self.component_colors)]

        except Exception:  # noqa: BLE001
            color = self.component_colors[idx % len(self.component_colors)]
        color = self._dot_color(idx, color)

        ax = self.parent_widget.canvas_widget.figure.gca()
        comp.dot = ax.plot(
            x,
            y,
            'o',
            color=color,
            markersize=8,
            label=comp.label,
            alpha=self.line_alpha,
            markeredgewidth=0,
            zorder=11,
        )[0]
        name = comp.name_edit.text().strip()
        if name:
            ox, oy = comp.text_offset
            comp.text = ax.text(
                x + ox,
                y + oy,
                name,
                fontsize=self.label_fontsize,
                fontweight='bold' if self.label_bold else 'normal',
                fontstyle='italic' if self.label_italic else 'normal',
                color=self.label_color,
                picker=True,
                zorder=12,
            )
        self._make_components_draggable()
        self.parent_widget.canvas_widget.canvas.draw_idle()
        self.draw_line_between_components()

    def _get_component_coords_for_harmonic(self, harmonic):
        """Get component coordinates for a specific harmonic from metadata."""
        component_g = []
        component_s = []
        component_names = []

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)

        if harmonic == current_harmonic:
            for comp in self.components:
                if comp is not None and comp.dot is not None:
                    x_data, y_data = comp.dot.get_data()
                    component_g.append(x_data[0])
                    component_s.append(y_data[0])
                    name = comp.name_edit.text().strip()
                    if not name:
                        name = comp.label
                    component_names.append(name)
        else:
            if not self.current_image_layer_name:
                return component_g, component_s, component_names

            # Check if layer still exists (defensive check for cleanup/teardown)
            if self.current_image_layer_name not in self.viewer.layers:
                return component_g, component_s, component_names

            layer = self.viewer.layers[self.current_image_layer_name]
            settings = self._read_component_settings(layer)
            if settings is None:
                return component_g, component_s, component_names

            components_data = settings.get('components', {})
            harmonic_key = str(harmonic)

            sorted_indices = sorted([int(k) for k in components_data])

            for idx in sorted_indices:
                idx_str = str(idx)
                comp_data = components_data[idx_str]
                gs_harmonics = comp_data.get('gs_harmonics', {})

                if harmonic_key in gs_harmonics:
                    harmonic_data = gs_harmonics[harmonic_key]
                    g = harmonic_data.get('g')
                    s = harmonic_data.get('s')

                    if g is not None and s is not None:
                        component_g.append(g)
                        component_s.append(s)

                        name = comp_data.get('name', '')
                        if not name:
                            name = f"Component {idx + 1}"
                        component_names.append(name)

        return component_g, component_s, component_names

    def _update_component_visibility(self):
        """Update visibility of component controls."""
        for _, comp in enumerate(self.components):
            if comp is not None and hasattr(comp, 'ui_elements'):
                comp_layout = comp.ui_elements['comp_layout']
                for j in range(comp_layout.count()):
                    item = comp_layout.itemAt(j)
                    if item.widget():
                        item.widget().setVisible(True)

    def _select_component(self, idx):
        """Prepare for selecting a component by clicking on the plot."""
        if self.parent_widget is None:
            return

        # If there's an active select listener, disconnect it first
        self._cancel_active_selection()

        comp = self.components[idx]
        if comp is None:
            return

        if comp.dot is not None:
            comp.dot.set_visible(False)
        if comp.text is not None:
            comp.text.set_visible(False)
        if self.component_line is not None:
            self.component_line.set_visible(False)
        self._redraw(force=True)

        original_text = "Select"
        comp.select_button.setText("Click on plot...")
        comp.select_button.setEnabled(False)

        # Store original text and idx so we can restore them later
        self._active_select_original_text = original_text
        self._active_select_idx = idx

        # Connect click event
        self._active_select_cid = (
            self.parent_widget.canvas_widget.canvas.mpl_connect(
                'button_press_event', self._handle_component_selection_event
            )
        )

        # Connect key press event (Esc key)
        self._active_select_key_cid = (
            self.parent_widget.canvas_widget.canvas.mpl_connect(
                'key_press_event', self._handle_select_key_press_event
            )
        )

        # Connect Escape key shortcut at Qt level so it cancels even if canvas does not have focus
        self._active_select_shortcut = QShortcut(
            QKeySequence(Qt.Key_Escape), self
        )
        self._active_select_shortcut.activated.connect(
            self._cancel_active_selection
        )

        # Focus the canvas so key_press_event has a chance of working as well
        with contextlib.suppress(Exception):
            self.parent_widget.canvas_widget.canvas.setFocus()

    def _handle_select_key_press_event(self, event):
        """Handle key press events during component selection on plot."""
        if event.key == 'escape':
            self._cancel_active_selection()

    def _cancel_active_selection(self):
        """Cancel the active plot selection and restore button states."""
        if self.parent_widget is None:
            return

        if self._active_select_cid is not None:
            with contextlib.suppress(Exception):
                self.parent_widget.canvas_widget.canvas.mpl_disconnect(
                    self._active_select_cid
                )
            self._active_select_cid = None

        if self._active_select_key_cid is not None:
            with contextlib.suppress(Exception):
                self.parent_widget.canvas_widget.canvas.mpl_disconnect(
                    self._active_select_key_cid
                )
            self._active_select_key_cid = None

        if getattr(self, '_active_select_shortcut', None) is not None:
            self._active_select_shortcut.setEnabled(False)
            self._active_select_shortcut.setParent(None)
            self._active_select_shortcut = None

        if getattr(self, '_active_select_idx', None) is not None:
            idx = self._active_select_idx
            comp = self.components[idx]
            if comp is not None:
                comp.select_button.setText(
                    getattr(self, '_active_select_original_text', "Select")
                )
                comp.select_button.setEnabled(True)

                if comp.dot is not None:
                    comp.dot.set_visible(self.show_component_dots)
                    if comp.text is not None:
                        comp.text.set_visible(True)
                self.draw_line_between_components()
                self._redraw(force=True)

            self._active_select_idx = None

    def _handle_component_selection_event(self, event):
        """Wrapper event handler for clicking on the plot to select a component."""
        if not event.inaxes:
            return

        idx = getattr(self, '_active_select_idx', None)
        if idx is None:
            return

        x, y = event.xdata, event.ydata
        comp = self.components[idx]
        if comp is None:
            return

        # Disable listeners first
        cid = self._active_select_cid
        key_cid = self._active_select_key_cid
        shortcut = getattr(self, '_active_select_shortcut', None)
        original_text = getattr(self, '_active_select_original_text', "Select")

        self._active_select_cid = None
        self._active_select_key_cid = None
        self._active_select_shortcut = None
        self._active_select_idx = None

        if cid is not None:
            with contextlib.suppress(Exception):
                self.parent_widget.canvas_widget.canvas.mpl_disconnect(cid)
        if key_cid is not None:
            with contextlib.suppress(Exception):
                self.parent_widget.canvas_widget.canvas.mpl_disconnect(key_cid)
        if shortcut is not None:
            shortcut.setEnabled(False)
            shortcut.setParent(None)

        # Set values
        comp.g_edit.setText(f"{x:.3f}")
        comp.s_edit.setText(f"{y:.3f}")

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        lifetime = self._get_lifetime_from_coords(x, y, current_harmonic)

        if comp.lifetime_edit is not None:
            if lifetime is not None:
                comp.lifetime_edit.setText(f"{lifetime:.3f}")
            else:
                comp.lifetime_edit.clear()

        self._update_component_gs_coords(idx, current_harmonic, x, y)
        self._update_component_lifetime(idx, current_harmonic, lifetime)

        was_new_location = comp.dot is None

        if comp.dot is None:
            self._create_component_at_coordinates(idx, x, y)
        else:
            comp.dot.set_data([x], [y])
            comp.dot.set_visible(self.show_component_dots)
            comp.dot.set_markeredgewidth(0)
            name = comp.name_edit.text().strip()
            if name:
                if comp.text is None:
                    ax = self.parent_widget.canvas_widget.figure.gca()
                    ox, oy = comp.text_offset
                    comp.text = ax.text(
                        x + ox,
                        y + oy,
                        name,
                        fontsize=self.label_fontsize,
                        fontweight='bold' if self.label_bold else 'normal',
                        fontstyle=(
                            'italic' if self.label_italic else 'normal'
                        ),
                        color=self.label_color,
                        picker=True,
                    )
                else:
                    ox, oy = comp.text_offset
                    comp.text.set_position((x + ox, y + oy))
                    comp.text.set_visible(True)

            self.draw_line_between_components()

        comp.select_button.setText(original_text)
        comp.select_button.setEnabled(True)

        if self._analysis_attempted:
            self._update_all_component_styling()

        self._redraw(force=True)

        if was_new_location:
            self._activate_next_unselected_component()

    def _activate_next_unselected_component(self):
        """Automatically activate the next component that doesn't have a location set."""
        visible_components = [c for c in self.components if c is not None]

        for comp in visible_components:
            if comp.dot is None:
                self._select_component(comp.idx)
                return

    def _get_default_colormap_max_colors(self, num_components):
        """Get the maximum value colors from the colormaps for components."""
        colors = []
        for i in range(num_components):
            colormap_name = self.component_colormap_names[
                i % len(self.component_colormap_names)
            ]

            try:
                cmap = plt.get_cmap(colormap_name)
                max_color_rgba = cmap(1.0)
                max_color_hex = mcolors.to_hex(max_color_rgba)
                colors.append(max_color_hex)
            except Exception:  # noqa: BLE001
                colors.append(
                    self.component_colors[i % len(self.component_colors)]
                )

        return colors

    def _get_component_colors_for_count(self, num_components):
        """Get colors for a specific number of components (used for out-of-order selection)."""
        if not self.show_colormap_line:
            return [self.default_component_color] * max(
                num_components, len(self.components)
            )

        if num_components == 2:
            # Only use fractions colormap for Linear Projection mode
            if (
                self.analysis_type == "Linear Projection"
                and hasattr(self, 'fractions_colormap')
                and self.fractions_colormap is not None
            ):
                if (
                    hasattr(self, 'colormap_contrast_limits')
                    and self.colormap_contrast_limits is not None
                ):
                    vmin, vmax = self.colormap_contrast_limits
                else:
                    vmin, vmax = 0, 1

                if vmax > vmin:
                    component1_idx = int(
                        ((1.0 - vmin) / (vmax - vmin))
                        * (len(self.fractions_colormap) - 1)
                    )
                    component2_idx = int(
                        ((0.0 - vmin) / (vmax - vmin))
                        * (len(self.fractions_colormap) - 1)
                    )

                    component1_idx = max(
                        0,
                        min(len(self.fractions_colormap) - 1, component1_idx),
                    )
                    component2_idx = max(
                        0,
                        min(len(self.fractions_colormap) - 1, component2_idx),
                    )

                    component1_color = self.fractions_colormap[component1_idx]
                    component2_color = self.fractions_colormap[component2_idx]
                else:
                    component1_color = self.fractions_colormap[-1]
                    component2_color = self.fractions_colormap[0]

                return [component1_color, component2_color]
            else:
                # For Component Fit mode, extract colors from actual fraction layers if they exist
                if len(self.fraction_layers) >= 2:
                    colors = []
                    for i in range(2):
                        if i < len(self.fraction_layers):
                            layer = self.fraction_layers[i]
                            try:
                                cmap = layer.colormap
                                colormap_name = str(cmap)

                                if 'green' in colormap_name.lower():
                                    colors.append('green')
                                else:
                                    if callable(cmap):
                                        max_color = cmap(1.0)
                                    elif (
                                        hasattr(cmap, 'colors')
                                        and cmap.colors is not None
                                    ):
                                        max_color = cmap.colors[-1]
                                    else:
                                        mpl_cmap = plt.get_cmap(str(cmap))
                                        max_color = mpl_cmap(1.0)
                                    colors.append(max_color)
                            except Exception:  # noqa: BLE001
                                default_colors = (
                                    self._get_default_colormap_max_colors(2)
                                )
                                if i < len(default_colors):
                                    colors.append(default_colors[i])
                                else:
                                    colors.append(
                                        self.component_colors[
                                            i % len(self.component_colors)
                                        ]
                                    )
                        else:
                            default_colors = (
                                self._get_default_colormap_max_colors(2)
                            )
                            if i < len(default_colors):
                                colors.append(default_colors[i])
                            else:
                                colors.append(
                                    self.component_colors[
                                        i % len(self.component_colors)
                                    ]
                                )
                    return colors
                else:
                    return self._get_default_colormap_max_colors(2)

        elif num_components > 2 and len(self.fraction_layers) > 0:
            colors = []

            max_idx = max(len(self.components), num_components)

            for i in range(max_idx):
                if i < len(self.fraction_layers):
                    layer = self.fraction_layers[i]
                    try:
                        cmap = layer.colormap
                        colormap_name = str(cmap)

                        if 'green' in colormap_name.lower():
                            colors.append('green')
                        else:
                            if callable(cmap):

                                max_color = cmap(1.0)
                            elif (
                                hasattr(cmap, 'colors')
                                and cmap.colors is not None
                            ):
                                max_color = cmap.colors[-1]
                            else:
                                mpl_cmap = plt.get_cmap(str(cmap))
                                max_color = mpl_cmap(1.0)
                            colors.append(max_color)
                    except Exception:  # noqa: BLE001
                        default_colors = self._get_default_colormap_max_colors(
                            max_idx
                        )
                        if i < len(default_colors):
                            colors.append(default_colors[i])
                        else:
                            colors.append(
                                self.component_colors[
                                    i % len(self.component_colors)
                                ]
                            )
                else:
                    default_colors = self._get_default_colormap_max_colors(
                        max_idx
                    )
                    if i < len(default_colors):
                        colors.append(default_colors[i])
                    else:
                        colors.append(
                            self.component_colors[
                                i % len(self.component_colors)
                            ]
                        )
            return colors
        else:
            max_idx = max(len(self.components), num_components, 1)
            return self._get_default_colormap_max_colors(max_idx)

    def _update_component_colors(self):
        """Update the colors of the component dots to match colormap ends."""
        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]

        if len(active_components) == 0:
            return

        colors = self._get_component_colors_for_count(len(active_components))

        if len(active_components) == 2:
            comp_indices = [c.idx for c in active_components]
            comp_indices.sort()

            for i, comp_idx in enumerate(comp_indices):
                if (
                    comp_idx < len(self.components)
                    and self.components[comp_idx].dot is not None
                    and i < len(colors)
                ):
                    self.components[comp_idx].dot.set_color(
                        self._dot_color(comp_idx, colors[i])
                    )
        else:
            for comp in self.components:
                if (
                    comp is not None
                    and comp.dot is not None
                    and comp.idx < len(colors)
                ):
                    comp.dot.set_color(
                        self._dot_color(comp.idx, colors[comp.idx])
                    )

        if self.parent_widget is not None:
            self.parent_widget.canvas_widget.canvas.draw_idle()

    def draw_line_between_components(self):
        """Draw a line between for two components, or polygon for 3+ components."""
        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]

        if len(active_components) < 2:
            return

        if self.component_line is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_line.remove()
            self.component_line = None

        if self.component_polygon is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_polygon.remove()
            self.component_polygon = None

        self._remove_histogram_overlay()

        try:
            if len(active_components) >= 3:
                self._update_polygon()
                components_tab_is_active = (
                    self.parent_widget is not None
                    and getattr(self.parent_widget, "tab_widget", None)
                    is not None
                    and self.parent_widget.tab_widget.currentWidget()
                    is self.parent_widget.components_tab
                )
                self.set_artists_visible(components_tab_is_active)
                return

            if not all(c.dot is not None for c in self.components[:2]):
                return

            x1_data, y1_data = self.components[0].dot.get_data()
            x2_data, y2_data = self.components[1].dot.get_data()
            ox1, oy1 = x1_data[0], y1_data[0]
            ox2, oy2 = x2_data[0], y2_data[0]

            if self.line_offset != 0.0:
                vx = ox2 - ox1
                vy = oy2 - oy1
                length = np.hypot(vx, vy)
                if length > 0:
                    nx = -vy / length
                    ny = vx / length
                    ox1 += nx * self.line_offset
                    oy1 += ny * self.line_offset
                    ox2 += nx * self.line_offset
                    oy2 += ny * self.line_offset

            ax = self.parent_widget.canvas_widget.figure.gca()

            use_colormap = (
                self.analysis_type == "Linear Projection"
                and self.show_colormap_line
                and self.comp1_fractions_layer is not None
                and self.fractions_colormap is not None
            )

            if use_colormap:
                self._draw_colormap_line(ax, ox1, oy1, ox2, oy2)
                self._update_component_colors()
                if hasattr(self.component_line, "set_capstyle"):
                    with contextlib.suppress(Exception):
                        self.component_line.set_capstyle('butt')

                if hasattr(self.component_line, 'set_zorder'):
                    with contextlib.suppress(Exception):
                        self.component_line.set_zorder(10)
            else:
                self.component_line = ax.plot(
                    [ox1, ox2],
                    [oy1, oy2],
                    color=self.default_component_color,
                    linewidth=self.line_width,
                    alpha=self.line_alpha,
                    zorder=10,
                )[0]
                if hasattr(self.component_line, "set_solid_capstyle"):
                    with contextlib.suppress(Exception):
                        self.component_line.set_solid_capstyle('butt')

                self._update_component_colors()

            if (
                self.show_fraction_histogram
                and self.analysis_type == "Linear Projection"
                and self.comp1_fractions_layer is not None
                and self.fractions_colormap is not None
            ):
                self._draw_fraction_histogram_overlay(ax, ox1, oy1, ox2, oy2)

            self.parent_widget.canvas_widget.canvas.draw_idle()

            components_tab_is_active = (
                self.parent_widget is not None
                and getattr(self.parent_widget, "tab_widget", None) is not None
                and self.parent_widget.tab_widget.currentWidget()
                is self.parent_widget.components_tab
            )
            self.set_artists_visible(components_tab_is_active)

        except Exception as e:  # noqa: BLE001
            show_error(f"Error drawing line/polygon: {str(e)}")

    def _draw_colormap_line(self, ax, x1, y1, x2, y2):
        """Draw a colormap bar between two components."""
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        if length == 0:
            return

        t_values = np.linspace(0, 1, 500)
        trajectory_real = x1 + t_values * dx
        trajectory_imag = y1 + t_values * dy

        density_factor = 2
        num_segments = min(
            len(trajectory_real) * density_factor, len(trajectory_real) - 1
        )

        if self.fractions_colormap is not None:
            if len(self.fractions_colormap) <= 32:
                colormap = LinearSegmentedColormap.from_list(
                    "fractions_interp", self.fractions_colormap, N=256
                )
            else:
                colormap = ListedColormap(self.fractions_colormap)
        else:
            colormap = plt.cm.jet

        if (
            hasattr(self, 'colormap_contrast_limits')
            and self.colormap_contrast_limits is not None
        ):
            vmin, vmax = self.colormap_contrast_limits
        elif self.comp1_fractions_layer is not None:
            vmin, vmax = self.comp1_fractions_layer.contrast_limits
        else:
            vmin, vmax = 0, 1

        segments = []
        colors = []

        for i in range(num_segments):
            start_idx = int(i * (len(trajectory_real) - 1) / num_segments)
            end_idx = int((i + 1) * (len(trajectory_real) - 1) / num_segments)

            end_idx = min(end_idx, len(trajectory_real) - 1)

            if i > 0:
                start_idx = max(0, start_idx - 1)

            segment = [
                (trajectory_real[start_idx], trajectory_imag[start_idx]),
                (trajectory_real[end_idx], trajectory_imag[end_idx]),
            ]
            segments.append(segment)

            t = (
                start_idx / (len(trajectory_real) - 1)
                if len(trajectory_real) > 1
                else 0
            )
            fraction_value = 1.0 - t
            colors.append(fraction_value)

        lc = LineCollection(
            segments, cmap=colormap, linewidths=self.line_width
        )
        lc.set_array(np.array(colors))
        gamma = getattr(self, 'fractions_gamma', 1.0) or 1.0
        if gamma != 1.0 and vmax > vmin:
            # Match the fraction layer's gamma so the phasor-plot gradient
            # reads the same as the image and the histogram.
            lc.set_norm(PowerNorm(gamma, vmin=vmin, vmax=vmax))
        else:
            lc.set_clim(vmin, vmax)
        lc.set_alpha(self.line_alpha)

        if hasattr(lc, "set_capstyle"):
            with contextlib.suppress(Exception):
                lc.set_capstyle('butt')
        self.component_line = ax.add_collection(lc)

    def _remove_histogram_overlay(self):
        """Remove the fraction histogram overlay artists, if present."""
        if self.component_histogram is None:
            return
        artists = self.component_histogram
        if not isinstance(artists, (list, tuple)):
            artists = [artists]
        for artist in artists:
            with contextlib.suppress(ValueError, AttributeError):
                artist.remove()
        self.component_histogram = None

    def _get_first_component_fraction_values(self):
        """Return the pooled first-component fraction values for the histogram.

        Pools the current (possibly range-clipped) fraction data across every
        image layer analyzed for the first component so the overlay tracks the
        histogram widget's range slider, matching the merged fraction histogram.
        """
        comp1_name = None
        if self.components and self.components[0] is not None:
            comp1_name = self.components[0].name_edit.text().strip()
        if not comp1_name:
            comp1_name = "Component 1"

        layers = self._get_fraction_layers_for_component(comp1_name)
        arrays = []
        for fl in layers.values():
            arrays.append(np.asarray(fl.data, dtype=float).ravel())

        if not arrays and self.comp1_fractions_layer is not None:
            arrays.append(
                np.asarray(
                    self.comp1_fractions_layer.data, dtype=float
                ).ravel()
            )

        if not arrays:
            return np.empty(0)

        pooled = np.concatenate(arrays)
        return pooled[np.isfinite(pooled)]

    def _draw_fraction_histogram_overlay(self, ax, x1, y1, x2, y2):
        """Overlay the first component's fraction histogram on the line.

        Delegates to the shared, stateless
        :func:`draw_fraction_histogram_overlay` so the interactive plot and the
        batch-analysis export render identically.
        """
        if self.comp1_fractions_layer is None:
            return

        values = self._get_first_component_fraction_values()
        artists = draw_fraction_histogram_overlay(
            ax,
            x1,
            y1,
            x2,
            y2,
            values,
            self.fractions_colormap,
            height=self.histogram_overlay_height,
            offset=self.histogram_offset,
            alpha=self.histogram_alpha,
            contrast_limits=self.colormap_contrast_limits,
            gamma=getattr(self, 'fractions_gamma', 1.0),
        )
        if artists:
            self.component_histogram = artists

    def _update_polygon(self):
        """Update polygon for multi-component visualization."""
        if self.component_polygon is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_polygon.remove()
            self.component_polygon = None

        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]
        if len(active_components) < 3:
            return

        if self.parent_widget is None:
            return

        ax = self.parent_widget.canvas_widget.figure.gca()

        coords = []
        for comp in active_components:
            x_data, y_data = comp.dot.get_data()
            coords.append([x_data[0], y_data[0]])

        coords = np.array(coords)

        polygon = plt.Polygon(
            coords,
            fill=False,
            edgecolor=self.default_component_color,
            linewidth=self.line_width,
            alpha=self.line_alpha,
            zorder=10,
        )
        self.component_polygon = ax.add_patch(polygon)
        self.parent_widget.canvas_widget.canvas.draw_idle()

    def _on_colormap_changed(self, event):
        """Handle changes to colormap of any fraction layer (linear projection or component fit)."""
        layer = event.source

        # Prevent recursion when we're updating linked layers
        if getattr(self, '_updating_linked_layers', False):
            return

        if self._cardless_series(layer) is not None:
            self._on_cardless_display_changed(layer)
            return

        comp_idx = self._find_component_index_for_layer(layer)
        if comp_idx is None:
            return

        # The phasor-plot line/overlay gradient tracks the FIRST component's
        # colormap. With multiple analyzed images there is one fraction layer
        # per image, so update the gradient for ANY first-component layer -- not
        # only the specific one stored in ``comp1_fractions_layer`` (which would
        # otherwise leave the line stale when a different image's layer changes).
        if comp_idx == 0:
            self.fractions_colormap = layer.colormap.colors
            self.colormap_contrast_limits = layer.contrast_limits
            self.fractions_gamma = layer.gamma

        colormap_name, colormap_colors = _stored_colormap(layer.colormap)
        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        self._update_component_colormap(
            comp_idx,
            current_harmonic,
            colormap_name,
            colormap_colors,
            tuple(layer.contrast_limits),
        )

        # Sync colormap / gamma to all other layers belonging to the same
        # component so the derived layers of every analyzed image stay in step.
        self._sync_component_layers_colormap(comp_idx, layer.colormap)
        self._sync_component_layers_gamma(comp_idx, layer.gamma)

        # Whichever was changed last sets a component's colour: the colormap
        # replaces a colour picked on the card. A Linear Projection's one
        # colormap colours both of its components.
        recoloured = (
            [0, 1]
            if self.analysis_type == "Linear Projection" and comp_idx == 0
            else [comp_idx]
        )
        for index in recoloured:
            if self._applying_card_colormap:
                break
            if self._component_label_colors.pop(index, None) is not None:
                self._update_component_label_color(index, None)
            self._clear_histogram_color_override(index)

        self._update_component_colors()
        self._refresh_component_color_buttons()
        self._sync_filter_ui()
        self._update_label_layers()
        self.draw_line_between_components()

        # Refresh histogram if the changed layer is the currently displayed one
        selected_component = self._primary_histogram_component()

        comp = self.components[comp_idx]
        changed_component = (
            comp.name_edit.text().strip() or f"Component {comp_idx + 1}"
        )

        if (
            selected_component == changed_component
            and hasattr(self, 'histogram_widget')
            and self.histogram_widget is not None
        ):
            self.histogram_widget.update_colormap(
                colormap_colors=layer.colormap.colors,
                contrast_limits=list(layer.contrast_limits),
                gamma=layer.gamma,
            )
        else:
            self._refresh_second_component_colormap(
                comp_idx, selected_component, layer
            )

        # Any checked component's curve is drawn in that component's colormap,
        # so follow the change even when it is not the primary one.
        self._refresh_histogram_series_colormaps()

    def _on_contrast_limits_changed(self, event):
        """Handle changes to contrast limits of any fraction layer."""
        layer = event.source

        # Prevent recursion when we're updating linked layers
        if getattr(self, '_updating_linked_layers', False):
            return

        if self._cardless_series(layer) is not None:
            self._on_cardless_display_changed(layer)
            return

        comp_idx = self._find_component_index_for_layer(layer)
        if comp_idx is None:
            return

        # Keep the line gradient's contrast in sync for any first-component
        # fraction layer, not just the one stored in ``comp1_fractions_layer``.
        if comp_idx == 0:
            self.colormap_contrast_limits = layer.contrast_limits

        contrast_limits = layer.contrast_limits
        if hasattr(contrast_limits, 'tolist') or isinstance(
            contrast_limits, np.ndarray
        ):
            contrast_limits = contrast_limits.tolist()
        else:
            contrast_limits = list(contrast_limits)

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)

        if not self._updating_settings and self.current_image_layer_name:
            # Check if layer still exists (defensive check for cleanup/teardown)
            if self.current_image_layer_name not in self.viewer.layers:
                return

            layer_obj = self.viewer.layers[self.current_image_layer_name]
            settings = self._read_component_settings(layer_obj) or {}
            idx_str = str(comp_idx)
            harmonic_key = str(current_harmonic)

            if idx_str in settings.get(
                'components', {}
            ) and harmonic_key in settings['components'][idx_str].get(
                'gs_harmonics', {}
            ):

                harmonic_data = settings['components'][idx_str][
                    'gs_harmonics'
                ][harmonic_key]
                existing_colormap_name = harmonic_data.get('colormap_name')
                existing_colormap_colors = harmonic_data.get('colormap_colors')

                self._update_component_colormap(
                    comp_idx,
                    current_harmonic,
                    existing_colormap_name,
                    existing_colormap_colors,
                    tuple(contrast_limits),
                )

        self._sync_component_layers_contrast_limits(
            comp_idx, layer.contrast_limits
        )

        self.draw_line_between_components()

        # Refresh histogram only when the changed layer belongs to the
        # currently selected histogram component.
        selected_component = self._primary_histogram_component()

        comp = self.components[comp_idx]
        changed_component = (
            comp.name_edit.text().strip() or f"Component {comp_idx + 1}"
        )

        if (
            selected_component == changed_component
            and hasattr(self, 'histogram_widget')
            and self.histogram_widget is not None
        ):
            self.histogram_widget.update_colormap(
                colormap_colors=layer.colormap.colors,
                contrast_limits=contrast_limits,
                gamma=layer.gamma,
            )
        else:
            self._refresh_second_component_colormap(
                comp_idx, selected_component, layer
            )

        # Any checked component's curve is drawn in that component's colormap,
        # so follow the change even when it is not the primary one.
        self._refresh_histogram_series_colormaps()

    def _refresh_second_component_colormap(
        self, comp_idx, selected_component, layer
    ):
        """Refresh the histogram colormap when the second component is shown.

        In Linear Projection the second component is displayed using the first
        component's layer with an inverted fraction. When the first component's
        colormap or contrast limits change, mirror that change (reversed) onto
        the histogram if the second component is the active selection.
        """
        if (
            not hasattr(self, 'histogram_widget')
            or self.histogram_widget is None
        ):
            return

        name1, name2 = self._linear_projection_component_names()
        if name1 is None or comp_idx != 0 or selected_component != name2:
            return

        limits = list(layer.contrast_limits)
        self.histogram_widget.update_colormap(
            colormap_colors=np.asarray(layer.colormap.colors)[::-1],
            contrast_limits=[1.0 - limits[1], 1.0 - limits[0]],
            gamma=layer.gamma,
        )

    def _find_component_index_for_layer(self, layer):
        """Find which component index a layer belongs to based on its name."""
        # A concentration map says whose it is in its tag; the total belongs
        # to no component.
        tag = self._concentration_tag(layer)
        if tag is not None:
            return tag.get('component_index')

        layer_name = layer.name

        for i, comp in enumerate(self.components):
            if comp is not None:
                name = comp.name_edit.text().strip() or f"Component {i + 1}"

                # Check if layer name matches pattern for this component
                # Pattern: "{source_layer} [({method}) {name}]"
                parsed = self._parse_fraction_layer_name(layer_name)
                if parsed is not None and parsed[1] == name:
                    return i

        return None

    def _get_all_layers_for_component(self, comp_idx):
        """Get all fraction layers in the viewer belonging to a specific component for the current analysis mode."""
        if (
            comp_idx >= len(self.components)
            or self.components[comp_idx] is None
        ):
            return []

        if self._is_concentration():
            return [
                layer
                for layer in self.viewer.layers
                if (self._concentration_tag(layer) or {}).get(
                    'component_index', -1
                )
                == comp_idx
            ]

        comp = self.components[comp_idx]
        name = comp.name_edit.text().strip() or f"Component {comp_idx + 1}"

        matching_layers = []
        for layer in self.viewer.layers:
            parsed = self._parse_fraction_layer_name(layer.name)
            if (
                parsed is not None
                and parsed[1] == name
                and self._layer_matches_analysis_type(layer)
            ):
                matching_layers.append(layer)

        return matching_layers

    def _sync_component_layers_colormap(self, comp_idx, colormap):
        """Sync colormap across all layers belonging to the same component."""
        if getattr(self, '_updating_linked_layers', False):
            return

        try:
            self._updating_linked_layers = True
            layers_to_update = self._get_all_layers_for_component(comp_idx)

            for layer in layers_to_update:
                if layer.colormap != colormap:
                    layer.colormap = colormap
        finally:
            self._updating_linked_layers = False

    def _sync_component_layers_contrast_limits(
        self, comp_idx, contrast_limits
    ):
        """Sync contrast limits across all layers belonging to the same component."""
        if getattr(self, '_updating_linked_layers', False):
            return

        try:
            self._updating_linked_layers = True
            layers_to_update = self._get_all_layers_for_component(comp_idx)

            for layer in layers_to_update:
                if layer.contrast_limits != contrast_limits:
                    layer.contrast_limits = contrast_limits
        finally:
            self._updating_linked_layers = False

    def _sync_component_layers_gamma(self, comp_idx, gamma):
        """Sync gamma across all layers belonging to the same component."""
        if getattr(self, '_updating_linked_layers', False):
            return

        try:
            self._updating_linked_layers = True
            layers_to_update = self._get_all_layers_for_component(comp_idx)

            for layer in layers_to_update:
                if layer.gamma != gamma:
                    layer.gamma = gamma
        finally:
            self._updating_linked_layers = False

    def _make_components_draggable(self):
        """Enable dragging of components and labels."""
        if self.drag_events_connected:
            return

        if self.parent_widget is None:
            return

        canvas = self.parent_widget.canvas_widget.canvas
        canvas.mpl_connect('button_press_event', self._on_press)
        canvas.mpl_connect('motion_notify_event', self._on_motion)
        canvas.mpl_connect('button_release_event', self._on_release)
        self.drag_events_connected = True

    def _on_press(self, event):
        """Handle press events for dragging components and labels."""
        if event.inaxes is None:
            return

        components_tab_is_active = (
            self.parent_widget is not None
            and getattr(self.parent_widget, "tab_widget", None) is not None
            and self.parent_widget.tab_widget.currentWidget()
            is self.parent_widget.components_tab
        )
        if not components_tab_is_active:
            return

        for comp in self.components:
            if comp.text is not None and comp.text.contains(event)[0]:
                if (
                    self.parent_widget.canvas_widget.toolbar.mode
                    == 'zoom rect'
                ):
                    with contextlib.suppress(Exception):
                        self.parent_widget.canvas_widget.toolbar.release_zoom(
                            event
                        )
                if self.parent_widget.canvas_widget.toolbar.mode == 'pan/zoom':
                    with contextlib.suppress(Exception):
                        self.parent_widget.canvas_widget.toolbar.release_pan(
                            event
                        )
                self.parent_widget.canvas_widget._on_escape(None)
                self._select_component_item(comp.idx)
                self.dragging_label_idx = comp.idx
                return
        for comp in self.components:
            if comp.dot is not None and comp.dot.contains(event)[0]:
                if (
                    self.parent_widget.canvas_widget.toolbar.mode
                    == 'zoom rect'
                ):
                    with contextlib.suppress(Exception):
                        self.parent_widget.canvas_widget.toolbar.release_zoom(
                            event
                        )
                if self.parent_widget.canvas_widget.toolbar.mode == 'pan/zoom':
                    with contextlib.suppress(Exception):
                        self.parent_widget.canvas_widget.toolbar.release_pan(
                            event
                        )
                self.parent_widget.canvas_widget._on_escape(None)
                self._select_component_item(comp.idx)
                self.dragging_component_idx = comp.idx
                return

    def _on_motion(self, event):
        """Handle dragging of components and labels."""
        if event.inaxes is None:
            return
        if self.dragging_label_idx is not None:
            comp = self.components[self.dragging_label_idx]
            if comp.text is not None and comp.dot is not None:
                x, y = event.xdata, event.ydata
                comp.text.set_position((x, y))
                dx, dy = comp.dot.get_data()
                comp.text_offset = (x - dx[0], y - dy[0])
                self.parent_widget.canvas_widget.canvas.draw_idle()
            return
        if self.dragging_component_idx is None:
            return
        comp = self.components[self.dragging_component_idx]
        if comp.dot is None:
            return
        x, y = event.xdata, event.ydata
        comp.dot.set_data([x], [y])
        comp.g_edit.setText(f"{x:.3f}")
        comp.s_edit.setText(f"{y:.3f}")

        if comp.lifetime_edit is not None:
            comp.lifetime_edit.clear()

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        lifetime = self._get_lifetime_from_coords(x, y, current_harmonic)

        if comp.lifetime_edit is not None:
            if lifetime is not None:
                comp.lifetime_edit.setText(f"{lifetime:.3f}")
            else:
                comp.lifetime_edit.clear()

        self._update_component_gs_coords(
            self.dragging_component_idx, current_harmonic, x, y
        )
        self._update_component_lifetime(
            self.dragging_component_idx, current_harmonic, lifetime
        )

        if comp.text is not None:
            ox, oy = comp.text_offset
            comp.text.set_position((x + ox, y + oy))
        self._update_row_coords_label(self.dragging_component_idx)
        self.draw_line_between_components()

    def _on_release(self, event):
        """Handle release of components and labels."""
        dragged_component = self.dragging_component_idx is not None
        self.dragging_component_idx = None
        self.dragging_label_idx = None
        if dragged_component:
            # Autoupdate waits for the drop: re-running on every mouse-move
            # would recompute the fractions dozens of times per drag.
            self.request_autoupdate()

    def _redraw(self, force=False):
        """Redraw the canvas. Use force=True to avoid stale blit artifacts."""
        if self.parent_widget is None:
            return
        canvas = self.parent_widget.canvas_widget.canvas
        if force and hasattr(canvas, "draw"):
            canvas.draw()
        else:
            canvas.draw_idle()

    def _get_harmonics_with_components(self):
        """Get list of harmonics that have component data from metadata."""
        harmonics = set()

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]
        if len(active_components) > 0:
            harmonics.add(current_harmonic)

        if self.current_image_layer_name:
            # Check if layer still exists (defensive check for cleanup/teardown)
            if self.current_image_layer_name not in self.viewer.layers:
                return sorted(harmonics)

            layer = self.viewer.layers[self.current_image_layer_name]
            settings = self._read_component_settings(layer)
            if settings is not None:
                components_data = settings.get('components', {})

                for comp_data in components_data.values():
                    gs_harmonics = comp_data.get('gs_harmonics', {})
                    for harmonic_str in gs_harmonics:
                        harmonics.add(int(harmonic_str))

        return sorted(harmonics)

    def _get_available_harmonics(self):
        """Get available harmonics from the phasor data."""
        if not self.current_image_layer_name:
            return []

        # Check if layer still exists (defensive check for cleanup/teardown)
        if self.current_image_layer_name not in self.viewer.layers:
            return []

        layer = self.viewer.layers[self.current_image_layer_name]
        harmonics = layer.metadata.get('harmonics')

        if harmonics is None:
            return []

        return sorted(np.atleast_1d(harmonics).tolist())

    def _get_next_harmonic(self, current_harmonic, available_harmonics):
        """Get the next available harmonic after the current one."""
        for harmonic in available_harmonics:
            if harmonic > current_harmonic:
                return harmonic
        return None

    def _find_and_reconnect_layer(
        self, expected_name, component_name, layer_name, idx
    ):
        """Find and reconnect to an existing fraction layer by various naming conventions."""
        if expected_name in self.viewer.layers:
            if idx == 0:
                self.comp1_fractions_layer = self.viewer.layers[expected_name]
                self.comp1_fractions_layer.events.colormap.connect(
                    self._on_colormap_changed
                )
                self.comp1_fractions_layer.events.contrast_limits.connect(
                    self._on_contrast_limits_changed
                )
                self.comp1_fractions_layer.events.gamma.connect(
                    self._on_colormap_changed
                )
        else:
            for candidate in (f"Component {idx + 1}", component_name):
                layer_obj = self._find_fraction_layer_in_viewer(
                    candidate, layer_name, fit=False
                )
                if layer_obj is not None:
                    layer_obj.name = expected_name

                    if idx == 0:
                        self.comp1_fractions_layer = layer_obj
                        self.comp1_fractions_layer.events.colormap.connect(
                            self._on_colormap_changed
                        )
                        self.comp1_fractions_layer.events.contrast_limits.connect(
                            self._on_contrast_limits_changed
                        )
                        self.comp1_fractions_layer.events.gamma.connect(
                            self._on_colormap_changed
                        )
                    break

    def _reconnect_existing_fraction_layers(self, layer_name):
        """Reconnect to existing fraction layers if they exist."""
        layer = self.viewer.layers[layer_name]

        comp1_name = "Component 1"

        settings = self._read_component_settings(layer)
        if (
            settings is not None
            and 'components' in settings
            and len(settings['components']) > 0
            and '0' in settings['components']
        ):
            comp1_name = (
                settings['components']['0'].get('name') or "Component 1"
            )

        comp1_fractions_layer_name = self._fraction_layer_name(
            comp1_name, layer_name, fit=False
        )

        self._find_and_reconnect_layer(
            comp1_fractions_layer_name, comp1_name, layer_name, 0
        )

        if self.comp1_fractions_layer is not None:
            self.fractions_colormap = (
                self.comp1_fractions_layer.colormap.colors
            )
            self.colormap_contrast_limits = (
                self.comp1_fractions_layer.contrast_limits
            )

    def _on_image_layer_changed(self):
        """Callback whenever the image layer with phasor features changes."""
        self._teardown_on_layer_change()
        self._restore_on_layer_change()
        self._refresh_run_button_if_ready()
        # A different layer means different baselines and, possibly, a
        # different stored stack.
        self._invalidate_pixel_counts()
        self._sync_filter_ui()
        self._update_label_layers()

    def _teardown_on_layer_change(self):
        """Immediate cleanup: remove artists and disconnect signals."""
        self.current_image_layer_name = (
            self.parent_widget.get_primary_layer_name()
        )

        for comp in self.components:
            if comp is not None:
                if comp.dot is not None:
                    comp.dot.remove()
                    comp.dot = None
                if comp.text is not None:
                    comp.text.remove()
                    comp.text = None

        if self.component_line is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_line.remove()
            self.component_line = None

        if self.component_polygon is not None:
            with contextlib.suppress(ValueError, AttributeError):
                self.component_polygon.remove()
            self.component_polygon = None

        if self.comp1_fractions_layer is not None:
            try:
                self.comp1_fractions_layer.events.colormap.disconnect(
                    self._on_colormap_changed
                )
                self.comp1_fractions_layer.events.contrast_limits.disconnect(
                    self._on_contrast_limits_changed
                )
                self.comp1_fractions_layer.events.gamma.disconnect(
                    self._on_colormap_changed
                )
            except Exception:  # noqa: BLE001
                pass

        self.comp1_fractions_layer = None
        self.fractions_colormap = None
        self.colormap_contrast_limits = None
        self.fractions_gamma = 1.0

    def _restore_on_layer_change(self):
        """Deferred restore: update UI state from metadata."""
        self._needs_update = False

        self._update_lifetime_inputs_visibility()

        layer_name = self.parent_widget.get_primary_layer_name()
        if layer_name and layer_name in self.viewer.layers:
            self._reconnect_existing_fraction_layers(layer_name)

            self._restore_components_ui_only_from_metadata()

        else:
            self._updating_settings = True
            try:
                for comp in self.components:
                    if comp is not None:
                        comp.g_edit.clear()
                        comp.s_edit.clear()
                        comp.name_edit.clear()
                        if comp.lifetime_edit is not None:
                            comp.lifetime_edit.clear()
            finally:
                self._updating_settings = False

    def _ensure_component_metadata(self, idx: int, harmonic: int = None):
        """Ensure component metadata structure exists and return component data dict."""
        if self._updating_settings or not self.current_image_layer_name:
            return None

        # Check if layer still exists (defensive check for cleanup/teardown)
        if self.current_image_layer_name not in self.viewer.layers:
            return None

        layer = self.viewer.layers[self.current_image_layer_name]
        settings = self._edit_component_settings(layer)
        settings.setdefault('components', {})
        idx_str = str(idx)

        if idx_str not in settings['components']:
            comp = self.components[idx]
            settings['components'][idx_str] = {
                'idx': idx,
                'name': comp.name_edit.text().strip() or None,
                'gs_harmonics': {},
            }

        if harmonic is not None:
            harmonic_key = str(harmonic)
            if (
                harmonic_key
                not in settings['components'][idx_str]['gs_harmonics']
            ):
                settings['components'][idx_str]['gs_harmonics'][
                    harmonic_key
                ] = {}

        return settings['components'][idx_str]

    def _update_component_gs_coords(
        self, idx: int, harmonic: int, g: float, s: float
    ):
        """Update component G/S coordinates for a specific harmonic."""
        comp_data = self._ensure_component_metadata(idx, harmonic)
        if comp_data is None:
            return

        harmonic_key = str(harmonic)
        comp_data['gs_harmonics'][harmonic_key]['g'] = g
        comp_data['gs_harmonics'][harmonic_key]['s'] = s
        self._component_settings_edited(self._current_layer())

    def _update_component_lifetime(
        self,
        idx: int,
        harmonic: int,
        lifetime: float,
        from_lifetime: bool = False,
    ):
        """Update component lifetime for a specific harmonic.

        ``from_lifetime`` marks a component placed by typing its lifetime,
        which then moves with the frequency. Otherwise the lifetime only
        describes where the component was pinned.
        """
        comp_data = self._ensure_component_metadata(idx, harmonic)
        if comp_data is None:
            return

        entry = comp_data['gs_harmonics'][str(harmonic)]
        entry['lifetime'] = lifetime
        if from_lifetime:
            entry['from_lifetime'] = True
        else:
            entry.pop('from_lifetime', None)
        self._component_settings_edited(self._current_layer())

    def _update_component_name(self, idx: int, name: str):
        """Update component name."""
        comp_data = self._ensure_component_metadata(idx)
        if comp_data is None:
            return

        comp_data['name'] = name if name else None
        self._component_settings_edited(self._current_layer())

    def _update_component_phasor_center_layers(
        self, idx: int, layer_names: list[str]
    ):
        """Persist the layers used to compute this component's phasor center."""
        comp_data = self._ensure_component_metadata(idx)
        if comp_data is None:
            return

        comp_data['phasor_center_layers'] = list(layer_names)
        self._component_settings_edited(self._current_layer())

    def _update_component_colormap(
        self,
        idx: int,
        harmonic: int,
        colormap_name: str,
        colormap_colors: list,
        contrast_limits: tuple,
    ):
        """Update component colormap settings for a specific harmonic.

        The colormap belongs to fraction layers that already exist, so it is
        stored right away in every layer the analysis ran on.
        """
        entry = {
            'colormap_name': colormap_name,
            'colormap_colors': colormap_colors,
            'contrast_limits': (
                list(contrast_limits) if contrast_limits else None
            ),
            'analysis_type': self.analysis_type,  # Store which analysis type saved this
        }
        store = self._settings_store()
        analysed_layers = self._analysed_component_layers()
        if (
            store is not None
            and analysed_layers
            and not self._updating_settings
        ):
            for key, value in entry.items():
                store.update_committed(
                    analysed_layers,
                    'component_analysis',
                    (
                        'components',
                        str(idx),
                        'gs_harmonics',
                        str(harmonic),
                        key,
                    ),
                    value,
                )
            return

        comp_data = self._ensure_component_metadata(idx, harmonic)
        if comp_data is None:
            return

        harmonic_key = str(harmonic)
        comp_data['gs_harmonics'][harmonic_key].update(entry)
        self._component_settings_edited(self._current_layer())

    # ------------------------------------------------ absolute concentration

    @staticmethod
    def _format_reference_value(value):
        """Return how a reference value is shown in its field."""
        return f"{float(value):.6g}"

    @staticmethod
    def _positive_field(edit):
        """Return *edit*'s text as a positive finite number, or ``None``."""
        try:
            value = float(edit.text().strip())
        except ValueError:
            return None
        if not np.isfinite(value) or value <= 0:
            return None
        return value

    def _is_concentration(self):
        """Return whether absolute concentration is the analysis method."""
        return self.analysis_type == ABSOLUTE_CONCENTRATION

    def _fraction_method(self):
        """Return the method a fraction filter measures its fraction with.

        An absolute concentration models a two-component mixture, so the
        fraction of either component is the two components' linear
        projection.
        """
        if self._is_concentration():
            return "Linear Projection"
        return self.analysis_type

    def _components_tab_is_active(self):
        """Return whether this tab is the one the plotter shows."""
        parent = self.parent_widget
        return (
            parent is not None
            and getattr(parent, "tab_widget", None) is not None
            and parent.tab_widget.currentWidget() is self
        )

    def _component_position(self, idx):
        """Return component *idx*'s exact ``(g, s)`` on the plot, or ``None``."""
        comp = self.components[idx]
        if comp is None or comp.dot is None:
            return None
        x_data, y_data = comp.dot.get_data()
        return float(x_data[0]), float(y_data[0])

    def _calibrated_index(self):
        """Return the index (0 or 1) of the calibrated component."""
        return 1 if self.calibrated_component_combo.currentIndex() == 1 else 0

    def _concentration_units(self):
        """Return the unit the concentrations are expressed in."""
        return self.concentration_units_combo.currentText().strip()

    def _refresh_concentration_names(self):
        """Name the two components in the section's choices and labels."""
        combo = self.calibrated_component_combo
        names = [self._component_display_name(index) for index in (0, 1)]
        for index, name in enumerate(names):
            if index < combo.count():
                combo.setItemText(index, name)
            else:
                combo.addItem(name)
        calibrated = names[self._calibrated_index()]
        other = names[1 - self._calibrated_index()]
        self.second_component_checkbox.setText(
            f"Also compute {other} and total concentrations"
        )
        tooltip = (
            f"Molecular brightness of {other} relative to {calibrated}. "
            "Bound NADH, for instance, is about 3 to 5 times brighter than "
            "free NADH; 1 treats both as equally bright."
        )
        self.brightness_ratio_label.setToolTip(tooltip)
        self.brightness_ratio_edit.setToolTip(tooltip)

    def _set_brightness_ratio_enabled(self, enabled):
        """Enable the brightness ratio only when it is used."""
        self.brightness_ratio_label.setEnabled(enabled)
        self.brightness_ratio_edit.setEnabled(enabled)

    def _set_reference_editable(self, editable):
        """Let the reference be typed in, or show it as measured on a layer."""
        for edit in self._reference_edits.values():
            edit.setReadOnly(not editable)
            edit.setStyleSheet(
                "" if editable else "color: rgba(128, 128, 128, 0.95);"
            )

    def _set_reference_note(self, text):
        """Show *text* under the section, or hide the note when empty."""
        self.reference_note.setText(text or "")
        self.reference_note.setVisible(bool(text))

    def _uses_reference_layer(self):
        """Return whether the reference is measured on a layer."""
        return self.reference_source_combo.currentIndex() > 0

    def _reference_layer(self):
        """Return the reference-solution layer chosen, or ``None`` if the
        entry names a layer that is no longer open."""
        name = self.reference_source_combo.currentText()
        if name in self.viewer.layers:
            return self.viewer.layers[name]
        return None

    def _set_reference_field(self, key, value):
        """Show *value* in the reference field *key*, remembering it exactly.

        The field shows six significant digits; the exact value is what the
        analysis uses and stores for as long as the text is not edited.
        """
        edit = self._reference_edits[key]
        if value is None:
            self._reference_exact.pop(key, None)
            edit.setText("")
            return
        self._reference_exact[key] = float(value)
        edit.setText(self._format_reference_value(value))

    def _reference_field(self, key):
        """Return the value of the reference field *key*, or ``None``."""
        text = self._reference_edits[key].text().strip()
        exact = self._reference_exact.get(key)
        if exact is not None and text == self._format_reference_value(exact):
            return exact
        try:
            value = float(text)
        except ValueError:
            return None
        return value if np.isfinite(value) else None

    def _reference_values(self):
        """Return the reference solution's ``(mean, real, imag)``, or ``None``."""
        values = tuple(
            self._reference_field(key) for key in ('mean', 'g', 's')
        )
        if any(value is None for value in values):
            return None
        return values

    def _load_reference_from_layer(self, harmonic=None):
        """Measure the reference solution on its layer.

        Fills the fields with the layer's mean intensity and phasor center
        at *harmonic* (the current one by default) and returns whether it
        could be measured; if not, the fields are emptied and the note says
        why.
        """
        harmonic = self._current_harmonic() if harmonic is None else harmonic
        layer = self._reference_layer()
        values = (
            None
            if layer is None
            else phasor_reference_from_layer(layer, harmonic)
        )
        if values is None:
            for key in self._reference_edits:
                self._set_reference_field(key, None)
            self._set_reference_note(
                "No usable phasor data in "
                f"{self.reference_source_combo.currentText()} at harmonic "
                f"{harmonic}."
            )
            return False
        for key, value in zip(('mean', 'g', 's'), values, strict=True):
            self._set_reference_field(key, value)
        self._set_reference_note("")
        return True

    def _refresh_reference_layer_choices(self):
        """List the layers a reference solution can be measured on.

        Called whenever the viewer's layers change. A reference layer that
        disappears leaves its last measurement behind as manual values, so
        the analysis can still run and be reproduced.
        """
        combo = self.reference_source_combo
        names = [MANUAL_REFERENCE] + [
            layer.name
            for layer in self.viewer.layers
            if isinstance(layer, Image)
            and 'G' in layer.metadata
            and 'S' in layer.metadata
        ]
        if [combo.itemText(i) for i in range(combo.count())] == names:
            return
        current = combo.currentText()
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItems(names)
            combo.setCurrentIndex(max(combo.findText(current), 0))
        finally:
            combo.blockSignals(False)
        if combo.currentText() != current:
            self._set_reference_editable(True)
            self._set_reference_note(
                f"{current} was removed: its intensity and phasor are kept "
                "as manual values."
            )
            self._on_concentration_setting_changed()

    def _rename_reference_layer(self, old_name, new_name):
        """Keep a renamed reference-solution layer the reference.

        The name is also what the settings record, stored and unsaved
        alike, so they keep pointing at the layer rather than at a name
        that no longer exists.
        """
        combo = self.reference_source_combo
        index = combo.findText(old_name)
        if index > 0 and combo.findText(new_name) < 0:
            combo.setItemText(index, new_name)
        store = self._settings_store()
        for layer in self.viewer.layers:
            settings = layer.metadata.get('settings') or {}
            block = (settings.get('component_analysis') or {}).get(
                'concentration'
            )
            if isinstance(block, dict) and block.get('reference_layer') == (
                old_name
            ):
                block['reference_layer'] = new_name
            if store is None or not store.has_draft(
                layer, ['component_analysis']
            ):
                continue
            draft = store.draft_block(layer, 'component_analysis')
            block = draft.get('concentration')
            if isinstance(block, dict) and block.get('reference_layer') == (
                old_name
            ):
                block['reference_layer'] = new_name
                store.settle_draft(layer, 'component_analysis')

    def _restore_reference_for_harmonic(self, harmonic, block=None):
        """Show the reference phasor at *harmonic*: measured, or as stored.

        The phasor of the reference depends on the harmonic just like the
        component positions do, so typed values are kept per harmonic.
        """
        if self._uses_reference_layer():
            self._load_reference_from_layer(harmonic)
            return
        if block is None:
            settings = self._read_component_settings(self._current_layer())
            block = (settings or {}).get('concentration') or {}
        entry = (block.get('reference_gs_harmonics') or {}).get(
            str(harmonic)
        ) or {}
        self._set_reference_field('g', entry.get('g'))
        self._set_reference_field('s', entry.get('s'))

    def _collect_concentration_settings(self, harmonic=None):
        """Return the section's inputs as the ``concentration`` settings.

        The reference phasor is stored per harmonic, like the component
        coordinates; the entries of the other harmonics are carried over
        from the layer's settings.
        """
        harmonic = self._current_harmonic() if harmonic is None else harmonic
        settings = self._read_component_settings(self._current_layer())
        block = (settings or {}).get('concentration') or {}
        per_harmonic = copy.deepcopy(block.get('reference_gs_harmonics') or {})
        g = self._reference_field('g')
        s = self._reference_field('s')
        if g is None or s is None:
            per_harmonic.pop(str(harmonic), None)
        else:
            per_harmonic[str(harmonic)] = {'g': g, 's': s}
        collected = {
            'calibrated_component': self._calibrated_index(),
            'reference_layer': (
                self.reference_source_combo.currentText()
                if self._uses_reference_layer()
                else None
            ),
            'reference_mean': self._reference_field('mean'),
            'reference_gs_harmonics': per_harmonic,
            'reference_concentration': self._positive_field(
                self.reference_concentration_edit
            ),
            'units': self._concentration_units(),
            'second_component': self.second_component_checkbox.isChecked(),
            'brightness_ratio': self._positive_field(
                self.brightness_ratio_edit
            ),
        }
        if isinstance(block.get('total_display'), dict):
            collected['total_display'] = copy.deepcopy(block['total_display'])
        return collected

    def _stage_concentration_settings(self):
        """Keep the section's inputs as the primary layer's unsaved settings.

        Nothing is staged while the components are being restored from a
        layer's settings: showing settings must never change them.
        """
        if self._updating_settings:
            return
        self._update_components_setting_in_metadata(
            'concentration', self._collect_concentration_settings()
        )

    def _restore_concentration_ui(self, settings, harmonic):
        """Fill the section from the ``concentration`` block of *settings*.

        A reference layer that is no longer open is replaced by the values
        stored with the analysis, so reopening a saved layer reproduces it.
        The section is left alone when *settings* has no block, keeping
        whatever is being typed for a new analysis.
        """
        block = (settings or {}).get('concentration')
        if not isinstance(block, dict):
            return
        self._restoring_concentration = True
        try:
            self.calibrated_component_combo.setCurrentIndex(
                1 if block.get('calibrated_component') == 1 else 0
            )
            concentration = block.get('reference_concentration')
            self.reference_concentration_edit.setText(
                "" if concentration is None else f"{float(concentration):g}"
            )
            self.concentration_units_combo.setCurrentText(
                block.get('units') or ""
            )
            second = bool(block.get('second_component'))
            self.second_component_checkbox.setChecked(second)
            self._set_brightness_ratio_enabled(second)
            ratio = block.get('brightness_ratio')
            if ratio is not None:
                self.brightness_ratio_edit.setText(f"{float(ratio):g}")

            self._refresh_reference_layer_choices()
            name = block.get('reference_layer')
            index = self.reference_source_combo.findText(name) if name else -1
            self.reference_source_combo.setCurrentIndex(max(index, 0))
            self._set_reference_editable(index <= 0)
            if index > 0:
                self._load_reference_from_layer(harmonic)
            else:
                self._set_reference_field('mean', block.get('reference_mean'))
                self._restore_reference_for_harmonic(harmonic, block)
                self._set_reference_note(
                    f"{name} is not open: the intensity and phasor stored "
                    "with the analysis are used."
                    if name
                    else ""
                )
            self._refresh_concentration_names()
        finally:
            self._restoring_concentration = False

    def _on_concentration_setting_changed(self):
        """Keep an edited input and follow it in the run."""
        if self._restoring_concentration:
            return
        self._stage_concentration_settings()
        self._refresh_run_button_if_ready()
        self.request_autoupdate()

    def _on_calibrated_component_changed(self, _index=None):
        """Rename the section's labels after the newly calibrated component."""
        self._refresh_concentration_names()
        self._on_concentration_setting_changed()

    def _on_reference_source_changed(self, _index=None):
        """Measure the reference on the chosen layer, or let it be typed in."""
        from_layer = self._uses_reference_layer()
        self._set_reference_editable(not from_layer)
        if from_layer:
            self._load_reference_from_layer()
        else:
            self._set_reference_note("")
        self._on_concentration_setting_changed()

    def _on_second_component_toggled(self, checked):
        """Enable the brightness ratio together with the second component."""
        self._set_brightness_ratio_enabled(checked)
        self._on_concentration_setting_changed()

    def _update_concentration_visibility(self):
        """Show the calibration inputs only while they are used."""
        active = self._is_concentration()
        self.concentration_box.setVisible(active)
        # The model takes exactly two components.
        self.add_component_btn.setVisible(not active)
        if active:
            self._refresh_reference_layer_choices()
            self._refresh_concentration_names()
            # The harmonic may have changed while another method was shown.
            self._restore_reference_for_harmonic(self._current_harmonic())

    def _concentration_problem(self):
        """Return why an absolute concentration cannot run yet, or ``None``."""
        positions = [self._component_position(index) for index in (0, 1)]
        if None not in positions and positions[0][0] == positions[1][0]:
            return (
                "The two components need different G coordinates for an "
                "absolute concentration."
            )
        values = self._reference_values()
        if values is None:
            if self._uses_reference_layer():
                return (
                    "No usable phasor data in "
                    f"{self.reference_source_combo.currentText()} at "
                    f"harmonic {self._current_harmonic()}: choose another "
                    "reference solution or type its values in."
                )
            return (
                "Choose the reference solution's layer, or enter its "
                "intensity, G and S."
            )
        if values[0] <= 0:
            return "The reference intensity must be a positive number."
        if self._positive_field(self.reference_concentration_edit) is None:
            return "Enter the reference concentration as a positive number."
        if (
            self.second_component_checkbox.isChecked()
            and self._positive_field(self.brightness_ratio_edit) is None
        ):
            return "Enter the brightness ratio as a positive number."
        return None

    def _concentration_parameters(self):
        """Return what an absolute-concentration run needs, from the tab.

        The components are ordered calibrated first, as the model expects.
        ``calibration`` gathers what scales the maps: a run that changes it
        measures their display ranges again instead of keeping them.
        """
        calibrated = self._calibrated_index()
        order = (calibrated, 1 - calibrated)
        positions = [self._component_position(index) for index in order]
        reference = self._reference_values()
        concentration = self._positive_field(self.reference_concentration_edit)
        if None in positions or reference is None or concentration is None:
            return None
        ratio = (
            self._positive_field(self.brightness_ratio_edit)
            if self.second_component_checkbox.isChecked()
            else None
        )
        units = self._concentration_units()
        return {
            'indices': order,
            'names': [self._component_display_name(index) for index in order],
            'component_real': [position[0] for position in positions],
            'component_imag': [position[1] for position in positions],
            'reference': reference,
            'reference_concentration': concentration,
            'brightness_ratio': ratio,
            'units': units,
            'calibration': {
                'reference': list(reference),
                'reference_concentration': concentration,
                'brightness_ratio': ratio,
                'units': units,
            },
        }

    @staticmethod
    def _compute_layer_concentrations(layer, params, harmonic):
        """Return one layer's ``(first, second, total)`` maps, or ``None``.

        Pure array work on the layer's current intensity and phasor data,
        safe to run in a worker thread. *harmonic* is passed in because the
        parent's harmonic is a Qt spinbox read.
        """
        real, imag = harmonic_plane(layer, harmonic)
        if real is None:
            return None
        mean = np.asarray(layer.data)
        if mean.shape != np.shape(real):
            return None
        return component_concentrations(
            mean,
            real,
            imag,
            params['component_real'],
            params['component_imag'],
            params['reference'],
            params['reference_concentration'],
            params['brightness_ratio'],
        )

    def _run_concentration(self):
        """Compute absolute concentrations on every selected layer.

        The maps are computed in a thread pool, one layer per task (a lone
        layer is split into row bands instead); the napari layers showing
        them are created or updated on this thread.
        """
        selected_layers = self.parent_widget.get_selected_layers()
        if not selected_layers:
            return
        params = self._concentration_parameters()
        if params is None:
            return
        harmonic = getattr(self.parent_widget, 'harmonic', 1)
        results = parallel_map(
            lambda layer: self._compute_layer_concentrations(
                layer, params, harmonic
            ),
            selected_layers,
            on_error="collect",
        )

        by_index = {}
        for layer, result in zip(selected_layers, results, strict=True):
            if isinstance(result, BaseException):
                show_error(
                    f"Absolute concentration failed for {layer.name}: "
                    f"{result}"
                )
                continue
            if result is None:
                show_warning(
                    f"{layer.name} has no phasor data at harmonic "
                    f"{harmonic}."
                )
                continue
            shown = self._show_concentration_layers(
                layer, params, harmonic, result
            )
            by_index = {
                output.metadata['phasor_component_fraction'][
                    'component_index'
                ]: output
                for output in shown
            }

        # The dots take the top colour of their concentration colormaps, as
        # a fit's dots take their fractions'.
        self.fraction_layers = (
            [by_index[0], by_index[1]]
            if 0 in by_index and 1 in by_index
            else []
        )
        self._update_component_colors()
        self.draw_line_between_components()

    def _show_concentration_layers(self, source, params, harmonic, result):
        """Show one image's concentration maps and return their layers.

        Maps of a previous run that this one no longer makes (the second
        component was switched off) are removed.
        """
        first, second, total = result
        outputs = [(params['indices'][0], params['names'][0], first)]
        if second is not None:
            outputs.append((params['indices'][1], params['names'][1], second))
            outputs.append((None, TOTAL_CONCENTRATION, total))
        settings = (source.metadata.get('settings') or {}).get(
            'component_analysis'
        )
        shown = [
            self._put_concentration_layer(
                source, index, name, data, params, harmonic, settings
            )
            for index, name, data in outputs
        ]
        for existing in list(self.viewer.layers):
            tag = self._concentration_tag(existing)
            if (
                tag is not None
                and tag.get('source_layer') == source.name
                and not any(existing is layer for layer in shown)
            ):
                with contextlib.suppress(KeyError, ValueError):
                    self.viewer.layers.remove(existing)
        return shown

    def _find_concentration_layer(self, source_name, index):
        """Return *source_name*'s concentration layer for *index*.

        *index* is a component index, or ``None`` for the total. Matched on
        the layer's tag, so a layer the user renamed is still updated in
        place rather than duplicated.
        """
        for layer in self.viewer.layers:
            tag = self._concentration_tag(layer)
            if (
                tag is not None
                and tag.get('source_layer') == source_name
                and tag.get('component_index', -1) == index
            ):
                return layer
        return None

    @staticmethod
    def _value_limits(values):
        """Return the ``(low, high)`` display range of a concentration map."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            low = float(np.nanmin(values)) if np.size(values) else np.nan
            high = float(np.nanmax(values)) if np.size(values) else np.nan
        if not (np.isfinite(low) and np.isfinite(high)):
            return 0.0, 1.0
        if high <= low:
            high = low + max(abs(low) * 0.01, 1e-6)
        return low, high

    def _layer_display_entry(self, layer):
        """Return how *layer* is displayed, as stored in the settings.

        A colormap is stored by name only when that name is sure to mean
        the same colours in another session; otherwise by its colours.
        """
        name = getattr(layer.colormap, 'name', 'custom')
        standard = name in BUILTIN_COLORMAP_NAMES
        return {
            'colormap_name': name if standard else None,
            'colormap_colors': (
                None
                if standard
                else np.asarray(layer.colormap.colors).tolist()
            ),
            'contrast_limits': [float(v) for v in layer.contrast_limits],
            'gamma': float(layer.gamma),
        }

    @staticmethod
    def _concentration_display(settings, index, harmonic):
        """Return the stored display of a concentration map, or ``None``."""
        if not isinstance(settings, dict):
            return None
        if index is None:
            entry = (settings.get('concentration') or {}).get('total_display')
        else:
            entry = (
                ((settings.get('components') or {}).get(str(index)) or {})
                .get('gs_harmonics', {})
                .get(str(harmonic))
            )
        if (
            not isinstance(entry, dict)
            or entry.get('analysis_type') != ABSOLUTE_CONCENTRATION
        ):
            return None
        return entry

    def _store_concentration_display(
        self, settings, index, harmonic, layer, calibration
    ):
        """Store how a concentration map is displayed with the analysis."""
        if self._updating_settings or not isinstance(settings, dict):
            return
        entry = self._layer_display_entry(layer)
        entry['analysis_type'] = ABSOLUTE_CONCENTRATION
        entry['calibration'] = copy.deepcopy(calibration)
        if index is None:
            block = settings.get('concentration')
            if isinstance(block, dict):
                block['total_display'] = entry
            return
        component = (settings.get('components') or {}).get(str(index))
        if isinstance(component, dict):
            component.setdefault('gs_harmonics', {}).setdefault(
                str(harmonic), {}
            ).update(entry)

    def _put_concentration_layer(
        self, source, index, name, data, params, harmonic, settings
    ):
        """Create or update one concentration map of *source*; return it.

        An existing map is updated in place, keeping its place in the layer
        list, its name if the user renamed it, and how it is displayed. Its
        display range is only measured again when the calibration changed,
        since that rescales every value.
        """
        tag = {
            'source_layer': source.name,
            'component_index': index,
            'total': index is None,
            'harmonic': int(harmonic),
            'analysis_type': ABSOLUTE_CONCENTRATION,
            'units': params['units'],
            'calibration': copy.deepcopy(params['calibration']),
        }
        default_name = analysis_layer_name(
            concentration_analysis_label(name), source.name
        )
        limits = self._value_limits(data)
        layer = self._find_concentration_layer(source.name, index)

        if layer is not None:
            previous = layer.metadata.get('phasor_component_fraction') or {}
            rescaled = not settings_equal(
                previous.get('calibration'), tag['calibration']
            )
            self._updating_linked_layers = True
            try:
                layer.data = data
                layer.metadata['fraction_data_original'] = data
                layer.metadata['phasor_component_fraction'] = tag
                if rescaled:
                    layer.contrast_limits_range = limits
                    layer.contrast_limits = limits
                else:
                    low, high = layer.contrast_limits_range
                    layer.contrast_limits_range = (
                        min(low, limits[0]),
                        max(high, limits[1]),
                    )
                # A layer renamed by hand keeps its name; one still named
                # after its component follows a renamed component.
                base, label = split_analysis_layer_name(layer.name)
                if (
                    parse_concentration_analysis_label(label) is not None
                    and base == split_analysis_layer_name(default_name)[0]
                    and layer.name != default_name
                    and default_name not in self.viewer.layers
                ):
                    layer.name = default_name
            finally:
                self._updating_linked_layers = False
        else:
            stored = self._concentration_display(settings, index, harmonic)
            colormap = (
                TOTAL_CONCENTRATION_COLORMAP
                if index is None
                else self.component_colormap_names[
                    index % len(self.component_colormap_names)
                ]
            )
            gamma = None
            if stored is not None:
                if stored.get('colormap_colors') is not None:
                    colormap = Colormap(
                        colors=np.asarray(stored['colormap_colors']),
                        name=stored.get('colormap_name') or "saved_custom",
                    )
                elif stored.get('colormap_name'):
                    colormap = stored['colormap_name']
                gamma = stored.get('gamma')
                if stored.get('contrast_limits') and settings_equal(
                    stored.get('calibration'), tag['calibration']
                ):
                    limits = tuple(stored['contrast_limits'])
            with contextlib.suppress(KeyError, ValueError):
                self.viewer.layers.remove(self.viewer.layers[default_name])
            layer = self.viewer.add_image(
                data,
                name=default_name,
                scale=source.scale,
                units=source.units,
                colormap=colormap,
                contrast_limits=limits,
            )
            if gamma is not None:
                layer.gamma = gamma
            layer.metadata['fraction_data_original'] = data
            layer.metadata['phasor_component_fraction'] = tag

        # Connecting a handler that is connected already is a no-op.
        layer.events.colormap.connect(self._on_colormap_changed)
        layer.events.contrast_limits.connect(self._on_contrast_limits_changed)
        layer.events.gamma.connect(self._on_colormap_changed)
        self._store_concentration_display(
            settings, index, harmonic, layer, tag['calibration']
        )
        return layer

    @staticmethod
    def _concentration_tag(layer):
        """Return *layer*'s tag if it is a concentration map, else ``None``."""
        if not isinstance(layer, Image):
            return None
        tag = layer.metadata.get('phasor_component_fraction')
        if (
            isinstance(tag, dict)
            and tag.get('analysis_type') == ABSOLUTE_CONCENTRATION
            and not tag.get('parameter')
        ):
            return tag
        return None

    def _is_total_concentration_layer(self, layer):
        """Return whether *layer* shows a total concentration."""
        return bool((self._concentration_tag(layer) or {}).get('total'))

    def _cardless_series(self, layer):
        """Return the series of a layer with no component card, or ``None``.

        That is the total of an absolute concentration, or a derived
        parameter.
        """
        tag = self._parameter_tag(layer)
        if tag is not None:
            return tag['parameter']
        if self._is_total_concentration_layer(layer):
            return TOTAL_CONCENTRATION
        return None

    def _on_cardless_display_changed(self, layer):
        """Follow a total or parameter map's display on the others.

        Neither belongs to a component card, so their display is kept in
        its own entry of the analysis settings.
        """
        series = self._cardless_series(layer)
        self._updating_linked_layers = True
        try:
            for other in self.viewer.layers:
                if other is layer or not isinstance(other, Image):
                    continue
                if self._cardless_series(other) != series:
                    continue
                if other.colormap != layer.colormap:
                    other.colormap = layer.colormap
                if other.gamma != layer.gamma:
                    other.gamma = layer.gamma
                if not np.allclose(
                    other.contrast_limits, layer.contrast_limits
                ):
                    other.contrast_limits = layer.contrast_limits
        finally:
            self._updating_linked_layers = False

        store = self._settings_store()
        analysed = self._analysed_component_layers()
        entry = self._layer_display_entry(layer)
        path = ('concentration', 'total_display')
        parameter = self._parameter_tag(layer)
        if parameter is not None:
            # Its display range only fits the formula it was set for.
            entry['expression'] = parameter.get('expression')
            path = ('parameter_display', series)
        if store is not None and analysed and not self._updating_settings:
            for key, value in entry.items():
                store.update_committed(
                    analysed, 'component_analysis', (*path, key), value
                )
        if self._primary_histogram_component() == series:
            self.histogram_widget.update_colormap(
                colormap_colors=layer.colormap.colors,
                contrast_limits=list(layer.contrast_limits),
                gamma=layer.gamma,
            )
        self._refresh_histogram_series_colormaps()

    def _on_total_histogram_toggled(self, checked):
        """Add or drop the total from the plotted selection."""
        if self._syncing_component_toggles:
            return
        self._toggle_histogram_component(TOTAL_CONCENTRATION, checked)

    def _configure_histogram_for_mode(self, units=None, parameter=None):
        """Label the histogram's axis and range slider with what it shows."""
        histogram = self.histogram_widget
        if parameter:
            xlabel = parameter
            prefix = f"{parameter} range"
        elif self._is_concentration():
            units = self._concentration_units() if units is None else units
            suffix = f" ({units})" if units else ""
            xlabel = f"Concentration{suffix}"
            prefix = f"Concentration range{suffix}"
        else:
            xlabel = "Fraction"
            prefix = "Fraction range"
            histogram.range_factor = 1000
        histogram.xlabel = xlabel
        histogram._range_label_prefix = prefix
        histogram.range_label.setText(f"{prefix}:")

    def _histogram_range_factor(self, low, high, parameter=False):
        """Return the range slider's resolution for values in ``[low, high]``.

        The slider stores ``value * factor`` in a 32-bit integer. Fractions
        keep the fixed factor of 1000; a concentration can be in any unit,
        so its factor is picked to give about a million steps up to its
        largest magnitude, as is a derived *parameter*'s.
        """
        if not (parameter or self._is_concentration()):
            return 1000
        magnitude = max(abs(low), abs(high))
        if not np.isfinite(magnitude) or magnitude <= 0:
            return 1000
        return float(10.0 ** np.floor(np.log10(1e6 / magnitude)))

    def _build_parameters_section(self):
        """Build the rows of derived parameters.

        A derived parameter is a formula on the component maps of the run
        and the mean intensity, shown as a layer of its own on every
        analysed image and plotted like a component.
        """
        box, box_layout = make_section("Derived parameters")
        self.parameters_box = box

        self.parameter_variables_label = QLabel()
        self.parameter_variables_label.setWordWrap(True)
        self.parameter_variables_label.setStyleSheet(
            "color: rgba(128, 128, 128, 0.9); font-size: 11px;"
        )
        self.parameter_variables_label.setToolTip(
            "Formulas use + - * / ** and the functions "
            + ", ".join(PARAMETER_FUNCTIONS)
            + ". Pixels where a formula has no finite value (a division by "
            "zero) are left out, as filtered pixels are."
        )
        box_layout.addWidget(self.parameter_variables_label)

        self._parameter_rows_layout = QVBoxLayout()
        self._parameter_rows_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.addLayout(self._parameter_rows_layout)

        buttons = QHBoxLayout()
        self.add_parameter_btn = QPushButton("+ Add parameter")
        self.add_parameter_btn.setToolTip(
            "Add a formula computed on every analysed image."
        )
        self.add_parameter_btn.clicked.connect(
            lambda: self._add_parameter_row()
        )
        buttons.addWidget(self.add_parameter_btn)
        self.parameter_presets_btn = QPushButton("Presets")
        presets = QMenu(self.parameter_presets_btn)
        for text, name, formula in PARAMETER_PRESETS:
            presets.addAction(
                text,
                lambda n=name, f=formula: self._add_preset_parameter(n, f),
            )
        self.parameter_presets_btn.setMenu(presets)
        buttons.addWidget(self.parameter_presets_btn)
        buttons.addStretch()
        box_layout.addLayout(buttons)

        self._refresh_parameter_rows()
        return box

    def _add_parameter_row(self, name="", formula=""):
        """Add a row for a parameter and return it."""
        row = {
            'widget': QWidget(),
            'name_edit': QLineEdit(name),
            'formula_edit': QLineEdit(formula),
            'histogram_checkbox': QCheckBox(),
            'remove_button': QPushButton("✕"),
        }
        line = QHBoxLayout(row['widget'])
        line.setContentsMargins(0, 0, 0, 0)
        row['name_edit'].setPlaceholderText("Name")
        row['name_edit'].setMaximumWidth(110)
        row['formula_edit'].setPlaceholderText(self._parameter_placeholder())
        row['histogram_checkbox'].setEnabled(False)
        row['histogram_checkbox'].setToolTip(
            "Plot this parameter in the histogram and statistics docks. "
            "It is plotted alone: its values are not fractions."
        )
        row['remove_button'].setFixedWidth(28)
        row['remove_button'].setToolTip("Remove this parameter.")
        line.addWidget(row['name_edit'])
        line.addWidget(QLabel("="))
        line.addWidget(row['formula_edit'], 1)
        line.addWidget(row['histogram_checkbox'])
        line.addWidget(row['remove_button'])
        self._parameter_rows_layout.addWidget(row['widget'])
        self._parameter_rows.append(row)

        row['name_edit'].editingFinished.connect(self._on_parameters_edited)
        row['formula_edit'].editingFinished.connect(self._on_parameters_edited)
        row['histogram_checkbox'].toggled.connect(
            lambda checked, r=row: self._on_parameter_histogram_toggled(
                r, checked
            )
        )
        row['remove_button'].clicked.connect(
            lambda _=False, r=row: self._remove_parameter_row(r)
        )
        self._refresh_parameter_rows()
        return row

    def _add_preset_parameter(self, name, formula):
        """Add a preset formula, written in the current method's variables."""
        prefix = self._parameter_prefix()
        taken = {entry['name'] for entry in self._parameters()}
        unique, n = name, 2
        while unique in taken:
            unique, n = f"{name} {n}", n + 1
        self._add_parameter_row(unique, formula.replace('f', prefix))
        self._on_parameters_edited()

    def _remove_parameter_row(self, row):
        """Remove a parameter and the layers that show it."""
        self._parameter_rows.remove(row)
        row['widget'].setParent(None)
        row['widget'].deleteLater()
        self._on_parameters_edited()

    def _parameter_prefix(self):
        """Return the letter of the component map variables."""
        return 'c' if self._is_concentration() else 'f'

    def _parameter_placeholder(self):
        """Return an example formula in the current method's variables."""
        prefix = self._parameter_prefix()
        return f"e.g. {prefix}1 / {prefix}2"

    def _parameter_symbols(self):
        """Return ``{variable: component index}`` of the components."""
        prefix = self._parameter_prefix()
        return {
            f"{prefix}{index + 1}": index
            for index, comp in enumerate(self.components)
            if comp is not None
        }

    def _parameters(self):
        """Return the parameters of the rows, as ``{'name', 'expression'}``."""
        return [
            {
                'name': row['name_edit'].text().strip(),
                'expression': row['formula_edit'].text().strip(),
            }
            for row in self._parameter_rows
            if row['name_edit'].text().strip()
            or row['formula_edit'].text().strip()
        ]

    def _parameter_names(self):
        """Return the names of the parameters of the rows."""
        return [entry['name'] for entry in self._parameters()]

    def _parameter_problem(self, entry, others):
        """Return why *entry* cannot be computed, or ``None``.

        *others* are the names of the parameters before it, which it may
        not repeat.
        """
        name = entry['name']
        components = {
            self._component_display_name(index)
            for index in self._parameter_symbols().values()
        }
        if not name:
            return "Give the parameter a name."
        if name in others or name in components or name == TOTAL_CONCENTRATION:
            return f"'{name}' is already the name of a series."
        try:
            compile_parameter(
                entry['expression'], [*self._parameter_symbols(), 'I']
            )
        except ValueError as error:
            return str(error)
        return None

    def _refresh_parameter_rows(self):
        """List the variables and mark the rows that cannot be computed."""
        legend = [
            f"{symbol} = {self._component_display_name(index)}"
            for symbol, index in self._parameter_symbols().items()
        ]
        legend.append("I = mean intensity")
        self.parameter_variables_label.setText(
            "Formulas on the component "
            + ("concentrations" if self._is_concentration() else "fractions")
            + " and the intensity: "
            + ", ".join(legend)
        )
        names = []
        for row in self._parameter_rows:
            entry = {
                'name': row['name_edit'].text().strip(),
                'expression': row['formula_edit'].text().strip(),
            }
            problem = (
                self._parameter_problem(entry, names)
                if entry['name'] or entry['expression']
                else None
            )
            names.append(entry['name'])
            edit = row['formula_edit']
            edit.setPlaceholderText(self._parameter_placeholder())
            edit.setStyleSheet(
                "border: 2px solid #cc0000;" if problem is not None else ""
            )
            edit.setToolTip(problem or "")

    def _on_parameters_edited(self):
        """Keep the edited parameters and show them on analysed images."""
        self._refresh_parameter_rows()
        if self._updating_settings:
            return
        self._update_components_setting_in_metadata(
            'parameters', self._parameters()
        )
        if not self._analysis_attempted:
            return
        with batched_layer_updates(self.viewer):
            self._run_parameters()
        self.on_layer_selection_changed()

    def _on_parameter_histogram_toggled(self, row, checked):
        """Add or drop a parameter from the plotted selection."""
        if self._syncing_component_toggles:
            return
        self._toggle_histogram_component(
            row['name_edit'].text().strip(), checked
        )

    def _restore_parameters_ui(self, settings):
        """Fill the rows from the ``parameters`` of *settings*.

        The rows are left alone when *settings* has none, keeping whatever
        is being typed for a new analysis.
        """
        parameters = (settings or {}).get('parameters')
        if not isinstance(parameters, list):
            return
        for row in list(self._parameter_rows):
            self._parameter_rows.remove(row)
            row['widget'].setParent(None)
            row['widget'].deleteLater()
        for entry in parameters:
            if isinstance(entry, dict):
                self._add_parameter_row(
                    entry.get('name') or "", entry.get('expression') or ""
                )

    def _parameter_inputs(self, source):
        """Return the variables of *source*'s formulas, as arrays.

        The component maps are those of the run, before the histogram's
        range clipped them. The second Linear Projection component has no
        layer of its own: its map is one minus the first's.
        """
        variables = {'I': np.asarray(source.data, dtype=float)}
        for symbol, index in self._parameter_symbols().items():
            layers_map, invert = self._resolve_histogram_component(
                self._component_display_name(index)
            )
            layer = layers_map.get(source.name)
            if layer is None:
                continue
            values = np.asarray(
                layer.metadata.get('fraction_data_original', layer.data),
                dtype=float,
            )
            variables[symbol] = 1.0 - values if invert else values
        return variables

    def _run_parameters(self):
        """Compute the parameters on every selected image and show them.

        Parameters that cannot be computed are skipped, and the layers of
        parameters that are gone are removed. The parameters are stored
        with the analysis of the images they were computed on.
        """
        parameters = []
        for entry in self._parameters():
            if self._parameter_problem(entry, [p['name'] for p in parameters]):
                continue
            entry = dict(entry)
            entry['code'] = compile_parameter(
                entry['expression'], [*self._parameter_symbols(), 'I']
            )
            parameters.append(entry)

        missing = set()
        for source in self.parent_widget.get_selected_layers():
            variables = self._parameter_inputs(source)
            settings = (source.metadata.get('settings') or {}).get(
                'component_analysis'
            )
            shown = []
            for entry in parameters:
                try:
                    data = evaluate_parameter(
                        entry['code'], variables, np.shape(variables['I'])
                    )
                except NameError as error:
                    missing.add(f"{entry['name']}: {error.name}")
                    continue
                except (TypeError, ValueError) as error:
                    missing.add(f"{entry['name']}: {error}")
                    continue
                shown.append(
                    self._put_parameter_layer(source, entry, data, settings)
                )
            for existing in list(self.viewer.layers):
                tag = self._parameter_tag(existing)
                if (
                    tag is not None
                    and tag.get('source_layer') == source.name
                    and not any(existing is layer for layer in shown)
                ):
                    with contextlib.suppress(KeyError, ValueError):
                        self.viewer.layers.remove(existing)

        stored = [
            {'name': p['name'], 'expression': p['expression']}
            for p in self._parameters()
        ]
        store = self._settings_store()
        analysed = self._analysed_component_layers()
        if store is not None and analysed and not self._updating_settings:
            store.update_committed(
                analysed, 'component_analysis', ('parameters',), stored
            )
        for message in sorted(missing):
            show_warning(f"Derived parameter not computed. {message}")

    def _put_parameter_layer(self, source, entry, data, settings):
        """Create or update the layer of one parameter of *source*.

        Like a concentration map, an existing layer is updated in place,
        keeping its name and display; its display range is measured again
        when the formula changed.
        """
        name = entry['name']
        tag = {
            'source_layer': source.name,
            'component_index': None,
            'analysis_type': self.analysis_type,
            'parameter': name,
            'expression': entry['expression'],
        }
        limits = self._value_limits(data)
        layer = next(
            (
                existing
                for existing in self.viewer.layers
                if (self._parameter_tag(existing) or {}).get('source_layer')
                == source.name
                and self._parameter_tag(existing).get('parameter') == name
            ),
            None,
        )
        default_name = analysis_layer_name(
            parameter_analysis_label(name), source.name
        )
        if layer is not None:
            previous = self._parameter_tag(layer)
            self._updating_linked_layers = True
            try:
                layer.data = data
                layer.metadata['fraction_data_original'] = data
                layer.metadata['phasor_component_fraction'] = tag
                if previous.get('expression') != entry['expression']:
                    layer.contrast_limits_range = limits
                    layer.contrast_limits = limits
                else:
                    low, high = layer.contrast_limits_range
                    layer.contrast_limits_range = (
                        min(low, limits[0]),
                        max(high, limits[1]),
                    )
            finally:
                self._updating_linked_layers = False
        else:
            stored = ((settings or {}).get('parameter_display') or {}).get(
                name
            )
            colormap = PARAMETER_COLORMAP
            gamma = None
            if isinstance(stored, dict):
                colormap = (
                    _colormap_from_stored(stored, default_name)
                    or PARAMETER_COLORMAP
                )
                gamma = stored.get('gamma')
                if (
                    stored.get('contrast_limits')
                    and stored.get('expression') == entry['expression']
                ):
                    limits = tuple(stored['contrast_limits'])
            with contextlib.suppress(KeyError, ValueError):
                self.viewer.layers.remove(self.viewer.layers[default_name])
            layer = self.viewer.add_image(
                data,
                name=default_name,
                scale=source.scale,
                units=source.units,
                colormap=colormap,
                contrast_limits=limits,
            )
            if gamma is not None:
                layer.gamma = gamma
            layer.metadata['fraction_data_original'] = data
            layer.metadata['phasor_component_fraction'] = tag

        # Connecting a handler that is connected already is a no-op.
        layer.events.colormap.connect(self._on_colormap_changed)
        layer.events.contrast_limits.connect(self._on_contrast_limits_changed)
        layer.events.gamma.connect(self._on_colormap_changed)
        return layer

    @staticmethod
    def _parameter_tag(layer):
        """Return *layer*'s tag if it shows a derived parameter."""
        if not isinstance(layer, Image):
            return None
        tag = layer.metadata.get('phasor_component_fraction')
        if isinstance(tag, dict) and tag.get('parameter'):
            return tag
        return None

    def _current_harmonic(self):
        """Return the harmonic a new criterion should be measured on."""
        return getattr(self.parent_widget, 'harmonic', 1) or 1

    def _filter_layers(self):
        """Return the layers the filter stack is written to."""
        if self.parent_widget is None:
            return []
        try:
            return list(self.parent_widget.get_selected_layers())
        except (AttributeError, RuntimeError):
            return []

    def _primary_filter_layer(self):
        """Return the layer whose criteria the cards show, or ``None``."""
        layers = self._filter_layers()
        return layers[0] if layers else None

    def _layer_filter_params(self, layer):
        """Return *layer*'s own intensity filter/threshold parameters."""
        if self.parent_widget is None:
            return {}
        return self.parent_widget._filter_params_from_settings(layer)

    def _baseline_for(self, layer):
        """Return *layer*'s phasor arrays before any metric filter.

        The intensity threshold, the median/wavelet filter and the mask are
        applied; the criteria are not. Every criterion is measured against
        these arrays, which is what keeps the stack a set of independent
        conditions rather than a chain where each one only sees the leftovers
        of the last.

        ``(None, None, None)`` for a layer whose phasor data cannot be
        re-derived: this is reached from plain UI refreshes, so a layer that
        is not analysable has to read as "nothing to measure" rather than
        raise out of the redraw that asked.
        """
        params = self._layer_filter_params(layer)
        # Re-deriving the baseline re-runs the median filter over the whole
        # image, and a single edit refreshes the cards, the bounds, the
        # statistics and the labels layers in turn. They all measure the
        # same arrays, so the work is done once and handed to each of them.
        originals = (
            layer.metadata.get('original_mean'),
            layer.metadata.get('G_original'),
            layer.metadata.get('S_original'),
            layer.metadata.get('mask'),
        )
        # The mask is applied to the baseline too, so a mask edit has to
        # invalidate it as surely as a change of threshold does.
        token = (
            _params_token(params),
            _params_token(layer.metadata.get('mask_labels')),
            bool(layer.metadata.get('mask_invert', False)),
        )
        cached = self._baseline_cache.get(layer.name)
        if cached is not None:
            cached_token, cached_originals, arrays = cached
            # Identity, not equality: the arrays are replaced wholesale when
            # the data behind them is rewritten (a calibration, a reload),
            # and comparing them element by element would cost more than
            # re-deriving the baseline.
            if cached_token == token and all(
                current is stored
                for current, stored in zip(
                    originals, cached_originals, strict=False
                )
            ):
                return arrays
        try:
            arrays = baseline_arrays(layer, params)
        except Exception:  # noqa: BLE001 - see docstring
            return None, None, None
        self._baseline_cache[layer.name] = (token, originals, arrays)
        self._schedule_derived_cache_expiry()
        return arrays

    def _schedule_derived_cache_expiry(self):
        """Drop the derived arrays once the user has stopped editing.

        The caches exist to stop an edit re-deriving the same arrays a dozen
        times, not to remember them: they hold a full copy of every selected
        image's phasor arrays. But a slider dragged across its range is one
        edit after another over arrays none of them changes, so expiring
        them the moment control goes back to the event loop made every step
        of the drag re-run the median filter over every selected image. The
        timer is restarted on each use instead, so the arrays live as long
        as they keep being asked for and are released shortly after.
        """
        self._derived_cache_timer.start()

    def _expire_derived_arrays(self):
        """Forget the baselines, contexts and fraction maps measured so far."""
        # Applying a stack adds and removes layers, which pumps the event
        # loop, so this can land in the middle of the very interaction the
        # caches are there for. Wait for it to finish instead.
        if self._applying_mapping_filter:
            self._derived_cache_timer.start()
            return
        self._derived_cache_timer.stop()
        self._baseline_cache.clear()
        self._fraction_map_cache.clear()
        self._metric_context_cache.clear()

    def _context_for(self, layer, arrays=None):
        """Return the measuring context shared by everything on *layer*.

        A :class:`MetricContext` memoises the component fit behind a
        fraction, so every criterion measured through the same one costs a
        single fit. Keeping it alive between refreshes is what stops a card
        edit from re-fitting the image once per criterion, once for the
        bounds and once more for the labels layers.
        """
        mean, real, imag = (
            arrays if arrays is not None else self._baseline_for(layer)
        )
        if mean is None:
            return None
        cached = self._metric_context_cache.get(layer.name)
        if cached is not None and cached[0] is mean:
            return cached[1]
        context = MetricContext(
            mean, real, imag, layer.metadata.get('harmonics')
        )
        self._metric_context_cache[layer.name] = (mean, context)
        return context

    def _measurable_mask(self, layer, arrays=None):
        """Return the pixels that survive everything *but* the fractions.

        The intensity threshold, the median filter and the mask, plus the
        criteria the Phasor Mapping and FRET tabs own. This is what a
        fraction filter is a share of, and the set of pixels a labels layer
        may paint: a pixel those steps already removed has no phasor
        coordinates left to belong to a component.
        """
        mean, real, imag = (
            arrays if arrays is not None else self._baseline_for(layer)
        )
        if mean is None:
            return None
        measurable = np.isfinite(mean)
        others = [
            f for f in get_filters(layer) if f['metric'] != COMPONENT_FRACTION
        ]
        other_mask = combined_mask(
            others,
            mean,
            real,
            imag,
            layer.metadata.get('harmonics'),
            context=self._context_for(layer, (mean, real, imag)),
        )
        if other_mask is not None:
            measurable = measurable & ~other_mask
        return measurable

    def _active_component_indices(self):
        """Return the indices of the components placed on the plot."""
        return sorted(
            comp.idx
            for comp in self.components
            if comp is not None and comp.dot is not None
        )

    def _component_filter_colors(self):
        """Return ``{component index: colour}`` for cards and labels layers.

        The colours the components are drawn in on the phasor plot, so a
        card, a label and a dot read as the same component. Greying the dots
        (the "Show colormap line" switch) must not collapse every label to
        one colour though, so the per-component palette stands in there, and
        a colour the user picked wins over both.
        """
        active = self._active_component_indices()
        if not active:
            return {}
        if self.show_colormap_line:
            colors = self._get_component_colors_for_count(len(active))
            if len(active) == 2:
                return self._with_color_overrides(
                    {
                        index: colors[position]
                        for position, index in enumerate(active)
                        if position < len(colors)
                    }
                )
            return self._with_color_overrides(
                {
                    index: colors[index]
                    for index in active
                    if index < len(colors)
                }
            )
        palette = self._get_default_colormap_max_colors(max(active) + 1)
        return self._with_color_overrides(
            {index: palette[index] for index in active if index < len(palette)}
        )

    def _dot_color(self, idx, fallback):
        """Return the colour component *idx*'s dot is drawn in.

        The colour the user picked for it, if they picked one; otherwise
        whatever the colormap or the default palette would give it. The dot,
        the filter card and the labels layer are the same component, so they
        are the same colour.
        """
        return self._component_label_colors.get(idx, fallback)

    def _with_color_overrides(self, colors):
        """Return *colors* with the colours the user picked substituted in.

        A component's filter card and its labels layer are drawn in the
        colour it has on the phasor plot, so the three read as one thing --
        until the user picks a colour for it, which then stays put however
        the plot's colormap changes.
        """
        for index, override in self._component_label_colors.items():
            if index in colors:
                colors[index] = override
        return colors

    def _filterable_components(self):
        """Return ``[(index, name, colour)]`` for components with a fraction.

        A linear projection only ever produces the first two components'
        fractions, so only those two can be filtered on; a fit produces one
        per component.
        """
        active = self._active_component_indices()
        if len(active) < 2:
            return []
        if self._fraction_method() == "Linear Projection":
            active = active[:2]
        colors = self._component_filter_colors()
        return [
            (
                index,
                self._component_display_name(index),
                _as_hex(colors.get(index)),
            )
            for index in active
        ]

    def _component_filter_params(self, index):
        """Return the component definition to freeze into a criterion.

        A criterion has to stay reproducible from what it stores, so it
        carries the component positions and the harmonics they were taken
        on rather than reading them back off the tab. Without them (the
        components are not placed yet, or a fit is missing a harmonic) only
        the identifying keys are returned and the criterion stays
        unevaluable until the analysis can run.
        """
        params = {
            'component_index': int(index),
            'component_name': self._component_display_name(index),
            'analysis_type': self._fraction_method(),
        }
        harmonic = self._current_harmonic()
        active = self._active_component_indices()

        if self._fraction_method() == "Linear Projection":
            if index not in active[:2]:
                return params
            coords_g, coords_s, _names = (
                self._get_component_coords_for_harmonic(harmonic)
            )
            if len(coords_g) < 2:
                return params
            params['component_real'] = [float(v) for v in coords_g[:2]]
            params['component_imag'] = [float(v) for v in coords_s[:2]]
            params['harmonics'] = [int(harmonic)]
            return params

        count = len(active)
        if count < 2 or index not in active:
            return params
        required = self._get_required_harmonics(count)
        if required <= 1:
            coords_g, coords_s, _names = (
                self._get_component_coords_for_harmonic(harmonic)
            )
            if len(coords_g) != count:
                return params
            params['component_real'] = [float(v) for v in coords_g]
            params['component_imag'] = [float(v) for v in coords_s]
            params['harmonics'] = [int(harmonic)]
            return params

        harmonics = sorted(self._get_harmonics_with_components())[:required]
        if len(harmonics) < required:
            return params
        component_real = []
        component_imag = []
        for value in harmonics:
            coords_g, coords_s, _names = (
                self._get_component_coords_for_harmonic(value)
            )
            if len(coords_g) != count:
                return params
            component_real.append([float(v) for v in coords_g])
            component_imag.append([float(v) for v in coords_s])
        params['component_real'] = component_real
        params['component_imag'] = component_imag
        params['harmonics'] = [int(value) for value in harmonics]
        return params

    @staticmethod
    def _own_filters(filters):
        """Return the fraction criteria of *filters*; this tab edits no others."""
        return [f for f in filters if f['metric'] == COMPONENT_FRACTION]

    def _has_analysed_fractions(self):
        """Return whether the latest run produced fractions to filter on.

        A filter tests the fraction the analysis computed, so until a run
        has computed one there is nothing to test. Measured from the
        fraction layers that run created for the layer whose criteria the
        cards show.
        """
        layer = self._primary_filter_layer()
        if layer is None:
            return False
        for _index, name, _color in self._filterable_components():
            layers_map, _invert = self._resolve_histogram_component(name)
            if layer.name in layers_map:
                return True
        return False

    def _filter_enable_blocked_reason(self):
        """Return why a fraction filter cannot be switched on, else ``None``."""
        if not self._filter_layers():
            return "Select at least one image layer with phasor features."
        components = self._filterable_components()
        if not components:
            return (
                "Place at least two components before filtering on their "
                "fractions."
            )
        index = components[0][0]
        if not has_component_positions(self._component_filter_params(index)):
            return (
                "Define the component positions on every harmonic the fit "
                "needs before filtering on a fraction."
            )
        if not self._has_analysed_fractions():
            return (
                "Run the component analysis before filtering on a fraction: "
                "a filter tests the fractions it computed."
            )
        return None

    def _refresh_filter_enable_state(self):
        """Explain on the cards themselves when a filter cannot be used yet."""
        self.filter_list.set_enable_blocked(
            self._filter_enable_blocked_reason()
        )

    def _sync_filter_ui(self):
        """Show the components and the criteria stored on the primary layer.

        A criterion whose component is gone has no card left to account for
        the pixels it hides, so it is dropped and the pixels come back. That
        rewrites the layer, which syncs again, hence the guard.
        """
        if self._syncing_filter_ui:
            return
        self._syncing_filter_ui = True
        try:
            orphaned = self._refresh_filter_cards()
        finally:
            self._syncing_filter_ui = False
        if orphaned:
            self._apply_filter_stack()

    def _refresh_filter_cards(self):
        """Redraw the cards; return whether a criterion lost its component."""
        components = self._filterable_components()
        self.filter_list.set_components(components)
        self._refresh_component_color_buttons()
        layer = self._primary_filter_layer()
        if layer is None:
            self.filter_list.set_filters([])
            self.filter_list.set_filter_stats({}, "")
            self._refresh_filter_enable_state()
            return False
        stored = self._own_filters(get_filters(layer))
        self.filter_list.set_filters(stored)
        self._refresh_filter_bounds()
        self._refresh_filter_stats()
        self._refresh_filter_enable_state()
        # Only worth acting on while there are components at all: a layer
        # whose components have not been restored yet, or one caught halfway
        # through a removal, must keep the stack it was saved with.
        return (
            bool(components)
            and not self._removing_component
            and len(self.filter_list.filters()) != len(stored)
        )

    def _component_fraction_bounds(self, index, maps=None):
        """Return the ``(low, high)`` data range of a component's fraction.

        A linear projection's fractions sit in ``[0, 1]``, but a component
        fit solves an unconstrained system and routinely lands outside it, so
        the range a card offers is measured rather than assumed. Measured on
        the *unfiltered* baseline, so a filter can never shrink the range the
        next edit is offered.
        """
        layer = self._primary_filter_layer()
        if layer is None:
            return None
        if maps is None:
            maps = self._component_fraction_maps(layer)
        values = maps.get(index)
        if values is None:
            return None
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return None
        return float(finite.min()), float(finite.max())

    def _refresh_filter_bounds(self, maps=None):
        """Widen each card's slider to the full range of its own fraction."""
        layer = self._primary_filter_layer()
        components = self.filter_list.components()
        if layer is None or not components:
            return
        if maps is None:
            maps = self._component_fraction_maps(layer)
        for index, _name, _color in components:
            bounds = self._component_fraction_bounds(index, maps=maps)
            if bounds is not None:
                self.filter_list.set_component_bounds(index, *bounds)

    def _refresh_filter_stats(self):
        """Report what each criterion, and the whole list, keeps."""
        filters = self.filter_list.filters()
        layer = self._primary_filter_layer()
        if layer is None or not filters:
            self.filter_list.set_filter_stats({}, "")
            return
        mean, real, imag = self._baseline_for(layer)
        harmonics = layer.metadata.get('harmonics')
        # One context for the whole refresh, and the same one the bounds and
        # the labels layers measure through: the fit behind the fractions
        # runs once, not once per criterion and again for the total.
        context = self._context_for(layer, (mean, real, imag))
        stats = {}
        for entry in filters:
            single = dict(entry, enabled=True)
            mask = combined_mask(
                [single], mean, real, imag, harmonics, context=context
            )
            prefix = "" if entry['enabled'] else "off · "
            stats[entry['id']] = (
                f"{prefix}keeps {kept_fraction(mask, mean):.1%} of the pixels"
            )
        total_mask = combined_mask(
            filters, mean, real, imag, harmonics, context=context
        )
        active = sum(1 for f in filters if f['enabled'])
        kept = kept_fraction(total_mask, mean)
        # Kept short so it fits the dock on one line; the sentence it stands
        # for is the tooltip.
        summary = f"{active} of {len(filters)} on · {kept:.1%} kept"
        detail = (
            f"{active} of {len(filters)} fraction filters are active, and "
            f"together they keep {kept:.1%} of the measured pixels of "
            f"{layer.name}."
        )
        self.filter_list.set_filter_stats(stats, summary, detail=detail)

    def _on_filters_changed(self, filters):
        """Persist the edited criteria and rebuild everything downstream."""
        self._apply_filter_stack(filters)

    @serialize_filter_applies
    def _apply_filter_stack(self, filters=None, layers=None):
        """Write *filters* to *layers* and re-derive their phasor data.

        Everything on screen -- the phasor plot, the fraction maps, the
        histogram, the statistics table and the labels layers -- is derived
        from the layer's G/S arrays, so rebuilding those from the stack is
        the only step needed to keep all of them in sync.
        """
        if self.parent_widget is None:
            return
        layers = self._filter_layers() if layers is None else list(layers)
        if not layers:
            return
        if filters is None:
            filters = self.filter_list.filters()
        own = self._own_filters(normalize_filters(filters))
        # Rebuilding re-derives the baseline, which the threshold may have
        # moved since it was last counted.
        self._invalidate_pixel_counts()

        problems = []
        self._applying_mapping_filter = True
        try:
            for layer in layers:
                # The other tabs' criteria are not shown here, but they are
                # part of the same stack and must survive untouched.
                others = [
                    f
                    for f in get_filters(layer)
                    if f['metric'] != COMPONENT_FRACTION
                ]
                stored = set_filters(layer, others + own)
                # The baseline this is rebuilt from is the one the cards,
                # the statistics and the labels layers are measured on, so
                # it is derived once per layer and shared with them.
                arrays = self._baseline_for(layer)
                rebuild_layer_from_filters(
                    layer,
                    stored,
                    filter_params=self._layer_filter_params(layer),
                    on_error=problems.append,
                    arrays=arrays if arrays[0] is not None else None,
                    context=self._context_for(layer, arrays),
                )
            self.parent_widget.refresh_phasor_data()
            self._recalculate_after_filter_change()
        finally:
            self._applying_mapping_filter = False

        # Everything the replaced fraction layers asked for while the stack
        # was being applied, answered once now that it is.
        if self._deferred_selection_refresh:
            self.on_layer_selection_changed()
        self._sync_filter_ui()
        self._update_label_layers()
        self.parent_widget.refresh_filter_tabs(self)
        for message in dict.fromkeys(problems):
            show_warning(message)

    def _recalculate_after_filter_change(self):
        """Re-derive the fraction maps so they match the new stack."""
        if self._analysis_attempted and self._components_validation() is None:
            self._run_analysis()
        else:
            self.update_component_histogram()

    def _refresh_component_filter_params(self):
        """Point every criterion at the components that were just analysed.

        The fraction a filter tests and the fraction the user sees have to be
        the same number, so moving or renaming a component moves its filter
        with it. Returns whether anything changed.
        """
        if self._applying_mapping_filter:
            return False
        if not self.filter_list.refresh_params():
            return False
        self._apply_filter_stack()
        return True

    def _persist_component_filter_names(self):
        """Carry a component rename into the criteria stored on every layer.

        Only the name changes, so the phasor arrays do not have to be
        rebuilt -- but the Phasor Mapping tab lists these criteria too and
        must not go on naming them after a component that no longer exists.
        """
        names = {
            index: name
            for index, name, _color in self._filterable_components()
        }
        if not names:
            return
        for layer in self._filter_layers():
            updated = []
            changed = False
            for entry in get_filters(layer):
                index = entry['params'].get('component_index')
                if (
                    entry['metric'] == COMPONENT_FRACTION
                    and index in names
                    and entry['params'].get('component_name') != names[index]
                ):
                    entry = dict(
                        entry,
                        params=dict(
                            entry['params'], component_name=names[index]
                        ),
                    )
                    changed = True
                updated.append(entry)
            if changed:
                set_filters(layer, updated)

    def _rename_label_layers_for_image(self, old_name, new_name):
        """Follow a renamed source image with its labels layers."""
        moved = {}
        for key, layer in list(self._component_label_layers.items()):
            image_name, index = key
            if image_name != old_name:
                continue
            del self._component_label_layers[key]
            moved[(new_name, index)] = layer
            if layer not in self.viewer.layers:
                continue
            tag = layer.metadata.get(COMPONENT_LABELS_TAG)
            if isinstance(tag, dict):
                tag['source_layer'] = new_name
            name = self._label_layer_name(new_name, index)
            if name != layer.name and name not in self.viewer.layers:
                layer.name = name
        self._component_label_layers.update(moved)

    def _rename_label_layers_for_component(self, idx):
        """Rename the labels layers of the component that was just renamed."""
        for (image_name, index), layer in self._component_label_layers.items():
            if index != idx or layer not in self.viewer.layers:
                continue
            name = self._label_layer_name(image_name, index)
            if name != layer.name and name not in self.viewer.layers:
                layer.name = name

    def _reference_pixel_count(self, layer):
        """Return the pixels a fraction filter on *layer* is a share of.

        Everything the intensity threshold, the median filter, the mask and
        the other tabs' criteria left behind -- not the pixels of the frame.
        A pixel those steps already removed was never a candidate, so
        counting it in the denominator would make every filter look worse
        than it is.

        Measured once per analysis run and held until the next one: the
        fractions a row counts were computed from the arrays as they stood
        then, so what they are a share of has to be measured on those same
        arrays. A denominator that moved on ahead of them would read as more
        than 100% of a layer.
        """
        cached = self._reference_pixel_counts.get(layer.name)
        if cached is not None:
            return cached
        measurable = self._measurable_mask(layer)
        if measurable is None:
            return None
        count = int(measurable.sum())
        self._reference_pixel_counts[layer.name] = count
        return count

    def _invalidate_pixel_counts(self):
        """Forget the pixel counts a fraction filter is a share of.

        The count is the only derived value with nothing to validate itself
        against: it is measured through the *other* tabs' criteria, which
        leave no trace in the arrays it was counted from. The baselines, the
        contexts and the fraction maps are each keyed by what they were
        derived from and drop themselves when that moves, so throwing them
        out here would only re-run the median filter over every selected
        image for nothing -- which is the whole cost of dragging a card's
        slider.
        """
        self._reference_pixel_counts.clear()

    def _series_range_labels(self):
        """Return ``{component name: "in 0.2 - 0.8"}`` for the active filters.

        The statistics table heads its pixel columns with this, so a count
        says which pixels it counted instead of leaving the reader to guess
        at the filter behind it. A component with no filter of its own is
        left out and keeps a plain "Pixels" heading.
        """
        layer = self._primary_filter_layer()
        if layer is None:
            return {}
        labels = {}
        for entry in get_filters(layer):
            if entry['metric'] != COMPONENT_FRACTION or not entry['enabled']:
                continue
            name = filter_display_name(entry)
            scope = "outside" if entry['mode'] == EXCLUDE else "in"
            labels[name] = f"{scope} {entry['min']:g} – {entry['max']:g}"
        return labels

    def _reference_pixel_totals(self, sources):
        """Return ``{image layer: pixels the fractions are a share of}``."""
        totals = {}
        for image_name in set(sources.values()):
            if image_name not in self.viewer.layers:
                continue
            count = self._reference_pixel_count(self.viewer.layers[image_name])
            if count is not None:
                totals[image_name] = count
        return totals

    def _on_create_labels_toggled(self, checked):
        """Create or remove the labels layers when the toggle is switched."""
        self.labels_mode_combobox.setEnabled(checked)
        self._update_label_layers()

    def _on_labels_mode_changed(self, _mode):
        """Rebuild the labels layers in the newly chosen layout."""
        if self.create_labels_checkbox.isChecked():
            self._update_label_layers()

    def _pick_component_color(self, index):
        """Let the user choose the colour of one component.

        Split out from the dialog call so a test can choose a colour without
        a modal dialog standing in the way.
        """
        current = _as_hex(self._component_filter_colors().get(index))
        picked = QColorDialog.getColor(
            QColor(current) if current else QColor(),
            self,
            "Component colour",
        )
        if picked.isValid():
            self._on_component_color_changed(index, picked.name())

    def _refresh_component_color_buttons(self):
        """Paint each card's colour swatch.

        A component with no position yet is drawn in no colour, so it has no
        swatch to show either.
        """
        colors = self._component_filter_colors()
        for comp in self.components:
            if comp is None or comp.color_button is None:
                continue
            color = _as_hex(colors.get(comp.idx))
            comp.color_button.setVisible(bool(color))
            if color:
                comp.color_button.setStyleSheet(
                    "border: 1px solid rgba(255, 255, 255, 0.45);"
                    " border-radius: 3px;"
                    f" background-color: {color};"
                )

    def _on_component_color_changed(self, index, color):
        """Adopt the colour the user picked for one component.

        The choice is remembered on the layer, so it survives a reload
        rather than being re-picked every session, and the card and the
        labels layer are repainted together so they never disagree. It
        stands until the component's fraction colormap is changed.
        """
        index = int(index)
        hex_color = _as_hex(color)
        if hex_color is None or (
            self._component_label_colors.get(index) == hex_color
        ):
            return
        self._component_label_colors[index] = hex_color
        self._update_component_label_color(index, hex_color)
        self._clear_histogram_color_override(index)
        self._apply_card_colormap(index)
        self._update_component_colors()
        self._refresh_component_color_buttons()
        self._sync_filter_ui()
        self._update_label_layers()
        self._refresh_histogram_series_colormaps()

    def _card_colormap(self, index):
        """Return the fraction colormap that shows component *index*'s colour.

        A component fit gives each component a layer, drawn from black to
        the colour picked on its card. A Linear Projection has one layer for
        both components, so its colormap runs from the second component's
        colour to the first's; an end with no picked colour keeps the colour
        it has.
        """
        picked = self._component_label_colors
        if self.analysis_type != "Linear Projection":
            color = picked[index]
            name = f"black to {color}"
            stops = [(0.0, 0.0, 0.0, 1.0), mcolors.to_rgba(color)]
        else:
            if index > 1:
                return None
            layers = self._get_all_layers_for_component(0)
            current = np.asarray(layers[0].colormap.colors)
            ends = []
            # The second component sits at fraction 0, the first at 1.
            for comp_idx, end in ((1, 0), (0, -1)):
                if comp_idx in picked:
                    ends.append(mcolors.to_rgba(picked[comp_idx]))
                else:
                    ends.append(tuple(current[end]))
            name = f"{mcolors.to_hex(ends[0])} to {mcolors.to_hex(ends[1])}"
            stops = ends
        return Colormap(colors=np.asarray(stops, dtype=float), name=name)

    def _apply_card_colormap(self, index):
        """Draw component *index*'s fraction layers in its card colour.

        Does nothing before the analysis has made the layers, or when they
        already show that colour.
        """
        layer_idx = 0 if self.analysis_type == "Linear Projection" else index
        layers = self._get_all_layers_for_component(layer_idx)
        if not layers:
            return
        colormap = self._card_colormap(index)
        if colormap is None:
            return
        current = layers[0].colormap
        if current.colors.shape == colormap.colors.shape and np.allclose(
            current.colors, colormap.colors
        ):
            return
        self._applying_card_colormap = True
        try:
            # The colormap handler follows it on the component's other
            # layers and stores it with the component's settings.
            layers[0].colormap = colormap
        finally:
            self._applying_card_colormap = False

    def _clear_histogram_color_override(self, index):
        """Let component *index*'s histogram curve follow its new colour.

        A colour picked for the curve in the Histogram Settings dialog
        would otherwise keep winning over the card and the colormap.
        """
        histogram = getattr(self, 'histogram_widget', None)
        if histogram is not None:
            histogram.clear_series_color_override(
                self._component_display_name(index)
            )

    def _update_component_label_color(self, idx: int, color):
        """Persist one component's chosen labels colour on the current layer."""
        comp_data = self._ensure_component_metadata(idx)
        if comp_data is None:
            return
        if color:
            comp_data['label_color'] = color
        else:
            comp_data.pop('label_color', None)
        self._component_settings_edited(self._current_layer())

    def _component_fraction_maps(self, layer, arrays=None):
        """Return ``{component index: fraction map}`` on *layer*'s baseline.

        Measured on the arrays every criterion is measured against, so a
        labels layer shows the pixels a card says it keeps rather than the
        pixels the other cards happened to leave behind.
        """
        mean, real, imag = (
            arrays if arrays is not None else self._baseline_for(layer)
        )
        if mean is None:
            return {}
        components = self._filterable_components()
        # A component fit is the most expensive thing a card edit sets off,
        # and the bounds, the statistics and the labels layers all want the
        # same fractions. They are keyed by the arrays they were measured on
        # and by the components they were measured from, so they are reused
        # only while both are still the ones on screen.
        token = (
            self._fraction_method(),
            _params_token(
                {
                    index: self._component_filter_params(index)
                    for index, _name, _color in components
                }
            ),
        )
        cached = self._fraction_map_cache.get(layer.name)
        if cached is not None:
            cached_mean, cached_token, cached_maps = cached
            if cached_mean is mean and cached_token == token:
                return dict(cached_maps)
        harmonics = layer.metadata.get('harmonics')
        context = self._context_for(layer, (mean, real, imag))
        maps = {}
        for index, _name, _color in components:
            params = self._component_filter_params(index)
            if not has_component_positions(params):
                continue
            harmonic = int(
                (params.get('harmonics') or [self._current_harmonic()])[0]
            )
            plane_real, plane_imag = select_harmonic(
                real, imag, harmonics, harmonic, mean.ndim
            )
            values = compute_metric(
                COMPONENT_FRACTION,
                plane_real,
                plane_imag,
                harmonic=harmonic,
                params=params,
                context=context,
            )
            if values is not None and np.shape(values) == mean.shape:
                maps[index] = np.asarray(values, dtype=float)
        self._fraction_map_cache[layer.name] = (mean, token, maps)
        self._schedule_derived_cache_expiry()
        return dict(maps)

    def _component_label_maps(self, layer, mode):
        """Return ``{key: (label map, colour dict)}`` for one image layer.

        The key is the component index, or ``None`` for the single combined
        layer. Pixels hidden by the *other* tabs' criteria are excluded as
        well: a pixel with no phasor coordinates left cannot be labelled as
        belonging to anything.
        """
        arrays = self._baseline_for(layer)
        mean = arrays[0]
        if mean is None:
            return {}
        fractions = self._component_fraction_maps(layer, arrays)
        if not fractions:
            return {}

        measurable = self._measurable_mask(layer, arrays)
        if measurable is None:
            return {}

        stored = get_filters(layer)
        own = {
            f['params'].get('component_index'): f
            for f in stored
            if f['metric'] == COMPONENT_FRACTION and f['enabled']
        }
        keep = {}
        for index, values in fractions.items():
            entry = own.get(index)
            if entry is None:
                keep[index] = np.ones(mean.shape, dtype=bool)
            else:
                keep[index] = ~range_mask(
                    values, entry['min'], entry['max'], entry['mode']
                )

        colors = self._component_filter_colors()
        if mode == LABELS_DOMINANT:
            data = dominant_component_label_map(fractions, keep, measurable)
            return {None: (data, _label_color_dict(sorted(fractions), colors))}
        return {
            index: (
                component_label_map(index, keep[index], measurable),
                _label_color_dict([index], colors),
            )
            for index in sorted(fractions)
        }

    def _label_layer_name(self, image_name, index):
        """Return the name of one labels layer."""
        if index is None:
            return analysis_layer_name("Dominant component", image_name)
        return analysis_layer_name(
            f"{self._component_display_name(index)} filtered", image_name
        )

    def _update_label_layers(self):
        """Create, refresh or drop the labels layers for the current filters."""
        if not self.create_labels_checkbox.isChecked():
            self._remove_label_layers()
            return
        mode = self.labels_mode_combobox.currentText()
        wanted = {}
        for layer in self._filter_layers():
            for index, (data, colors) in self._component_label_maps(
                layer, mode
            ).items():
                wanted[(layer.name, index)] = (layer, data, colors)

        with batched_layer_updates(self.viewer):
            for key in list(self._component_label_layers):
                if key not in wanted:
                    self._remove_label_layer(key)
            for key, (source, data, colors) in wanted.items():
                self._apply_label_layer(key, source, data, colors)

    def _apply_label_layer(self, key, source, data, colors):
        """Add or update the labels layer for one component of one image."""
        colormap = DirectLabelColormap(
            color_dict=colors, name="component_filter_colors"
        )
        existing = self._component_label_layers.get(key)
        if existing is not None and existing in self.viewer.layers:
            existing.data = data
            existing.colormap = colormap
            return
        name = self._label_layer_name(*key)
        with contextlib.suppress(KeyError, ValueError):
            self.viewer.layers.remove(self.viewer.layers[name])
        labels_layer = Labels(
            data,
            name=name,
            scale=source.scale,
            units=source.units,
            colormap=colormap,
            metadata={
                COMPONENT_LABELS_TAG: {
                    'source_layer': source.name,
                    'component_index': key[1],
                }
            },
        )
        self._component_label_layers[key] = self.viewer.add_layer(labels_layer)

    def _remove_label_layer(self, key):
        """Remove one labels layer and forget it."""
        layer = self._component_label_layers.pop(key, None)
        if layer is not None:
            with contextlib.suppress(KeyError, ValueError):
                self.viewer.layers.remove(layer)

    def _remove_label_layers(self):
        """Remove every labels layer this tab created."""
        with batched_layer_updates(self.viewer):
            for key in list(self._component_label_layers):
                self._remove_label_layer(key)

    def _run_analysis(self):
        """Run the selected analysis and store its parameters in all selected layers."""
        self._analysis_attempted = True
        self._update_all_component_styling()

        if self._is_concentration():
            # Measured again, so a reference layer processed since it was
            # picked counts as it is now.
            if self._uses_reference_layer():
                self._load_reference_from_layer()
            problem = self._concentration_problem()
            if problem is not None:
                show_warning(problem)
                return

        selected_layers = self.parent_widget.get_selected_layers()
        if not self._updating_settings and selected_layers:
            self._commit_components_settings(selected_layers)

        self._invalidate_pixel_counts()
        # The output layers of every selected layer share one scene-graph
        # rebuild.
        with batched_layer_updates(self.viewer):
            if self.analysis_type == "Linear Projection":
                self._run_linear_projection()
            elif self._is_concentration():
                self._run_concentration()
            else:
                self._run_component_fit()
            self._run_parameters()

            # A colour picked on a card before the layers existed colours them
            # now.
            for index in list(self._component_label_colors):
                self._apply_card_colormap(index)

            self.on_layer_selection_changed()

            # Re-running the analysis is also where a criterion catches up
            # with components that have moved since it was made. Skipped while
            # the filter stack is being applied, since that is what re-ran the
            # analysis in the first place.
            if not self._applying_mapping_filter:
                self._refresh_component_filter_params()
                self._sync_filter_ui()
                self._update_label_layers()

    def _commit_components_settings(self, layers):
        """Store the analysis about to run in every layer in *layers*.

        The component locations on display complete the primary layer's
        settings (with its unsaved edits), which then replace the stored
        settings of all *layers*. Coordinates of harmonics the run does not
        use are kept, unless the fit combines several harmonics.
        """
        primary = self.parent_widget.get_primary_layer()
        if primary not in layers:
            primary = layers[0]
        settings = self._edit_component_settings(primary)
        settings.setdefault('components', {})

        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        settings['last_analysis_harmonic'] = current_harmonic

        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]

        for comp in active_components:
            idx = comp.idx
            idx_str = str(idx)
            name = comp.name_edit.text().strip()

            if idx_str not in settings['components']:
                settings['components'][idx_str] = {
                    'idx': idx,
                    'name': name if name else None,
                    'gs_harmonics': {},
                }
            else:
                if name:
                    settings['components'][idx_str]['name'] = name

            comp_data = settings['components'][idx_str]

            chosen_color = self._component_label_colors.get(idx)
            if chosen_color:
                comp_data['label_color'] = chosen_color
            else:
                comp_data.pop('label_color', None)

            if 'gs_harmonics' not in comp_data:
                comp_data['gs_harmonics'] = {}

            try:
                x_data, y_data = comp.dot.get_data()
                g_val = x_data[0]
                s_val = y_data[0]
            except (ValueError, IndexError):
                continue

            harmonic_key = str(current_harmonic)
            if harmonic_key not in comp_data['gs_harmonics']:
                comp_data['gs_harmonics'][harmonic_key] = {}

            comp_data['gs_harmonics'][harmonic_key]['g'] = g_val
            comp_data['gs_harmonics'][harmonic_key]['s'] = s_val

            if comp.lifetime_edit is not None:
                lifetime_text = comp.lifetime_edit.text().strip()
                if lifetime_text:
                    try:
                        lifetime_val = float(lifetime_text)
                        comp_data['gs_harmonics'][harmonic_key][
                            'lifetime'
                        ] = lifetime_val
                    except ValueError:
                        comp_data['gs_harmonics'][harmonic_key][
                            'lifetime'
                        ] = None
            else:
                comp_data['gs_harmonics'][harmonic_key]['lifetime'] = None

        settings['analysis_type'] = self.analysis_type
        if self._is_concentration():
            # The reference as measured for this run, so the layers can be
            # reanalysed without the reference layer.
            settings['concentration'] = self._collect_concentration_settings(
                current_harmonic
            )

        block = copy.deepcopy(settings)
        if self._settings_store() is None:
            for layer in layers:
                layer.metadata.setdefault('settings', {})[
                    'component_analysis'
                ] = copy.deepcopy(block)
            return

        # A fit over several harmonics links their coordinates: the run
        # replaces all of them. Otherwise only the run harmonic's.
        linked_harmonics = (
            self.analysis_type != "Linear Projection"
            and self._get_required_harmonics(len(active_components)) > 1
        )
        merge = (
            None
            if linked_harmonics
            else {
                'component_analysis': self._components_merge_rule(
                    [current_harmonic]
                )
            }
        )
        self.parent_widget.commit_analysis_settings(
            {'component_analysis': block}, layers=layers, merge=merge
        )

    def _run_linear_projection(self):
        """Run linear projection for 2-component analysis on all selected layers."""
        selected_layers = self.parent_widget.get_selected_layers()
        if not selected_layers:
            return
        if not all(c.dot is not None for c in self.components[:2]):
            return

        c1, c2 = self.components[:2]
        component_real = (c1.dot.get_data()[0][0], c2.dot.get_data()[0][0])
        component_imag = (c1.dot.get_data()[1][0], c2.dot.get_data()[1][0])

        # The fraction maps are independent per layer and are the expensive
        # part, so they are all computed up front in a thread pool. Creating
        # the napari layers that display them stays on this thread.
        harmonic = getattr(self.parent_widget, 'harmonic', 1)
        fractions = parallel_map(
            lambda layer: self._compute_linear_projection_fraction(
                layer, component_real, component_imag, harmonic
            ),
            selected_layers,
            on_error="collect",
        )

        for layer, fraction in zip(selected_layers, fractions, strict=True):
            if isinstance(fraction, BaseException):
                show_error(
                    f"Linear projection failed for {layer.name}: {fraction}"
                )
                continue
            if fraction is None:
                continue
            self._run_linear_projection_for_layer(
                layer, component_real, component_imag, c1, fraction
            )

    def _compute_linear_projection_fraction(
        self, layer, component_real, component_imag, harmonic
    ):
        """Return a layer's component-1 fraction map, or ``None``.

        Pure array work: it reads the layer's metadata and returns a fresh
        array without touching Qt or napari state, so it is safe to run in a
        worker thread. *harmonic* is passed in rather than read from the
        parent widget because that read hits a Qt spinbox, which must happen
        on the main thread.
        """
        g_array = layer.metadata.get('G')
        s_array = layer.metadata.get('S')
        harmonics = layer.metadata.get('harmonics')

        if g_array is None or s_array is None:
            return None

        if harmonics is not None:
            try:
                harmonics_array = np.atleast_1d(harmonics)
                harmonic_idx = np.where(harmonics_array == harmonic)[0][0]
                if g_array.ndim == layer.data.ndim + 1:
                    real = g_array[harmonic_idx]
                    imag = s_array[harmonic_idx]
                else:
                    real = g_array
                    imag = s_array
            except IndexError:
                return None
        else:
            real = g_array
            imag = s_array

        return phasor_component_fraction(
            real, imag, component_real, component_imag
        )

    def _run_linear_projection_for_layer(
        self, layer, component_real, component_imag, c1, fraction=None
    ):
        """Run linear projection for a single layer.

        *fraction* is the precomputed fraction map from
        :meth:`_compute_linear_projection_fraction`. When it is ``None`` the
        map is computed here, so this stays usable as a standalone
        single-layer entry point.
        """
        if fraction is None:
            fraction = self._compute_linear_projection_fraction(
                layer,
                component_real,
                component_imag,
                getattr(self.parent_widget, 'harmonic', 1),
            )
            if fraction is None:
                return

        fraction_comp1 = fraction

        comp1_name = c1.name_edit.text().strip() or "Component 1"
        comp1_fractions_layer_name = self._fraction_layer_name(
            comp1_name, layer.name, fit=False
        )

        settings = layer.metadata.get('settings', {}).get(
            'component_analysis', {}
        )
        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)
        harmonic_key = str(current_harmonic)

        comp1_colormap = None
        comp1_gamma = None
        valid_fraction = fraction_comp1[np.isfinite(fraction_comp1)]
        if valid_fraction.size > 0:
            frac_min = float(np.min(valid_fraction))
            frac_max = float(np.max(valid_fraction))
            if frac_max <= frac_min:
                frac_max = frac_min + 0.01
            contrast_limits = (frac_min, frac_max)
        else:
            contrast_limits = (0, 1)

        # If the fraction layer is already displayed (the user clicked the
        # button again), preserve its current colormap, contrast limits and
        # gamma. This takes precedence over the stored defaults so manual
        # display tweaks - including colormaps propagated from other analyzed
        # images - survive a re-display.
        if comp1_fractions_layer_name in self.viewer.layers:
            existing_layer = self.viewer.layers[comp1_fractions_layer_name]
            comp1_colormap = existing_layer.colormap
            contrast_limits = existing_layer.contrast_limits
            comp1_gamma = existing_layer.gamma

        if comp1_colormap is None and '0' in settings.get('components', {}):
            comp_data = settings['components']['0']
            if harmonic_key in comp_data.get('gs_harmonics', {}):
                harmonic_data = comp_data['gs_harmonics'][harmonic_key]

                saved_analysis_type = harmonic_data.get('analysis_type')
                if saved_analysis_type == 'Linear Projection':
                    comp1_colormap = _colormap_from_stored(
                        harmonic_data, comp1_fractions_layer_name
                    )
                    if harmonic_data.get('contrast_limits'):
                        contrast_limits = tuple(
                            harmonic_data['contrast_limits']
                        )
                    if harmonic_data.get('gamma') is not None:
                        comp1_gamma = harmonic_data['gamma']

        if comp1_colormap is None:
            comp1_colormap = 'jet'

        if comp1_fractions_layer_name in self.viewer.layers:
            self.viewer.layers.remove(
                self.viewer.layers[comp1_fractions_layer_name]
            )

        comp1_selected_fractions_layer = Image(
            fraction_comp1,
            name=comp1_fractions_layer_name,
            scale=layer.scale,
            units=layer.units,
            colormap=comp1_colormap,
            contrast_limits=contrast_limits,
        )

        self.comp1_fractions_layer = self.viewer.add_layer(
            comp1_selected_fractions_layer
        )
        if comp1_gamma is not None:
            self.comp1_fractions_layer.gamma = comp1_gamma
        self.comp1_fractions_layer.metadata['fraction_data_original'] = (
            fraction_comp1.copy()
        )

        self.fractions_colormap = self.comp1_fractions_layer.colormap.colors
        self.colormap_contrast_limits = (
            self.comp1_fractions_layer.contrast_limits
        )

        if not self._updating_settings and self.current_image_layer_name:
            colormap_name, colormap_colors = _stored_colormap(
                self.comp1_fractions_layer.colormap
            )

            if '0' in settings['components']:
                comp_data = settings['components']['0']
                if harmonic_key not in comp_data['gs_harmonics']:
                    comp_data['gs_harmonics'][harmonic_key] = {}

                comp_data['gs_harmonics'][harmonic_key][
                    'colormap_name'
                ] = colormap_name
                comp_data['gs_harmonics'][harmonic_key][
                    'colormap_colors'
                ] = colormap_colors
                comp_data['gs_harmonics'][harmonic_key]['contrast_limits'] = (
                    list(self.comp1_fractions_layer.contrast_limits)
                )
                comp_data['gs_harmonics'][harmonic_key][
                    'gamma'
                ] = self.comp1_fractions_layer.gamma

        self.comp1_fractions_layer.events.colormap.connect(
            self._on_colormap_changed
        )
        self.comp1_fractions_layer.events.contrast_limits.connect(
            self._on_contrast_limits_changed
        )
        self.comp1_fractions_layer.events.gamma.connect(
            self._on_colormap_changed
        )

        self._update_component_colors()
        self.draw_line_between_components()

    def _fraction_layer_name(self, component_name, source_name, fit=None):
        """Return the default name of a component's fraction layer.

        The analysis goes in the trailing brackets, e.g.
        ``"<image> [(Linear Projection) Donor]"``. ``fit`` picks the
        method (default: the current one).
        """
        if fit is None:
            fit = self.analysis_type != "Linear Projection"
        return analysis_layer_name(
            component_analysis_label(component_name, fit),
            source_name,
        )

    @staticmethod
    def _parse_fraction_layer_name(layer_name):
        """Return ``(source_base, component_name)`` for a fraction layer name.

        ``source_base`` is the analysed layer's name without its ``[Phasor]``
        tag (see :func:`phasor_layer_base_name`). Returns None if
        *layer_name* is not a component-analysis layer name.
        """
        base, label = split_analysis_layer_name(layer_name)
        parsed = parse_component_analysis_label(label)
        if parsed is None:
            return None
        return base, parsed[1]

    def _is_fraction_layer_of(self, layer_name, component_name, source_name):
        """Whether *layer_name* is the default layer of a component/source."""
        parsed = self._parse_fraction_layer_name(layer_name)
        return parsed == (
            phasor_layer_base_name(source_name),
            component_name,
        )

    @staticmethod
    def _is_default_fit_name(layer_name, source_name):
        """Whether *layer_name* is a default Component Fit name of a source."""
        base, label = split_analysis_layer_name(layer_name)
        return is_component_fit_label(
            label
        ) and base == phasor_layer_base_name(source_name)

    def _find_fraction_layer_in_viewer(
        self, component_name, source_name, fit=None
    ):
        """Return the default-named fraction layer of a component, if any.

        ``fit`` restricts the search to Component Fit (True) or Linear
        Projection (False) layers; None accepts either.
        """
        for lyr in self.viewer.layers:
            if not self._is_fraction_layer_of(
                lyr.name, component_name, source_name
            ):
                continue
            if fit is not None and fit != is_component_fit_label(
                split_analysis_layer_name(lyr.name)[1]
            ):
                continue
            return lyr
        return None

    def _source_layer_name_for_base(self, base):
        """Return the name of the phasor layer whose base name is *base*."""
        for lyr in self.viewer.layers:
            if (
                isinstance(lyr, Image)
                and "G" in lyr.metadata
                and phasor_layer_base_name(lyr.name) == base
            ):
                return lyr.name
        return base

    def _find_component_fraction_layer(
        self, source_layer_name, component_index, fallback_name
    ):
        """Return the existing Component Fit fraction layer for a component.

        Matches on the ``phasor_component_fraction`` metadata tag (source
        image + component index) so a layer the user renamed manually is still
        recognised on the next run and updated in place rather than duplicated.
        Falls back to the default-name lookup for layers created before the
        tag existed.

        Parameters
        ----------
        source_layer_name : str
            Name of the analysed image layer.
        component_index : int
            Zero-based component index.
        fallback_name : str
            Default ``"<component> fraction: <image>"`` name to match when no
            tagged layer is found.

        Returns
        -------
        napari.layers.Image or None
        """
        for lyr in self.viewer.layers:
            if not isinstance(lyr, Image):
                continue
            tag = lyr.metadata.get('phasor_component_fraction')
            if (
                isinstance(tag, dict)
                and tag.get('analysis_type') == 'Component Fit'
                and tag.get('source_layer') == source_layer_name
                and tag.get('component_index') == component_index
            ):
                return lyr
        if fallback_name in self.viewer.layers:
            return self.viewer.layers[fallback_name]
        return None

    def _run_component_fit(self):
        """Run multi-component analysis using phasor_component_fit on all selected layers."""
        selected_layers = self.parent_widget.get_selected_layers()
        if not selected_layers:
            return

        active_components = [
            c for c in self.components if c is not None and c.dot is not None
        ]
        if len(active_components) < 2:
            return

        num_components = len(active_components)
        current_harmonic = getattr(self.parent_widget, 'harmonic', 1)

        required_harmonics = self._get_required_harmonics(num_components)

        if required_harmonics > 1:
            available_harmonics = self._get_available_harmonics()
            if len(available_harmonics) < required_harmonics:
                show_warning(
                    f"{num_components}-component analysis requires at least "
                    f"{required_harmonics} harmonics in the data"
                )
                return

        # Preparing the inputs reads component positions out of the UI, so it
        # stays on this thread. Only the fits, which are the expensive part
        # and release the GIL, are farmed out to the pool.
        prepared = [
            self._prepare_component_fit(
                layer, num_components, current_harmonic, required_harmonics
            )
            for layer in selected_layers
        ]

        fittable = [
            (layer, inputs)
            for layer, inputs in zip(selected_layers, prepared, strict=True)
            if inputs is not None
        ]
        if not fittable:
            return

        fits = parallel_map(
            lambda item: _fit_components(*item[1][:5]),
            fittable,
            on_error="collect",
        )

        for (layer, inputs), fractions in zip(fittable, fits, strict=True):
            if isinstance(fractions, BaseException):
                show_error(f"Analysis failed: {str(fractions)}")
                continue
            self._run_component_fit_for_layer(
                layer,
                num_components,
                current_harmonic,
                required_harmonics,
                precomputed=(fractions, inputs[5]),
            )

    def _prepare_component_fit(
        self, layer, num_components, current_harmonic, required_harmonics
    ):
        """Resolve one layer's inputs for ``phasor_component_fit``.

        Reads the component positions from the UI and slices the layer's
        phasor arrays down to the harmonics the fit needs. Returns
        ``None`` when the fit cannot run, having already reported why.

        Returns
        -------
        tuple or None
            ``(mean, real, imag, component_g, component_s,
            component_names)``.
        """
        if required_harmonics > 1:
            available_harmonics = self._get_available_harmonics()
            harmonics_with_components = self._get_harmonics_with_components()
            if len(harmonics_with_components) < required_harmonics:

                next_harmonic = self._get_next_harmonic(
                    current_harmonic, available_harmonics
                )
                if next_harmonic is not None:
                    self.parent_widget.harmonic = next_harmonic

                    if hasattr(self.parent_widget, 'harmonic_spinbox'):
                        self.parent_widget.harmonic_spinbox.setValue(
                            next_harmonic
                        )
                    show_info(
                        f"For {num_components}-component analysis, please "
                        "select component locations in harmonic "
                        f"{next_harmonic} as well"
                    )
                    return
                else:
                    show_info(
                        f"{num_components}-component analysis requires"
                        " component locations in at least "
                        f"{required_harmonics} harmonics"
                    )
                    return

            if len(harmonics_with_components) > required_harmonics:
                harmonics_with_components = harmonics_with_components[
                    :required_harmonics
                ]

        g_array = layer.metadata.get('G')
        s_array = layer.metadata.get('S')
        harmonics = layer.metadata.get('harmonics')
        mean = layer.metadata.get('original_mean')

        if harmonics is not None:
            harmonics = np.atleast_1d(harmonics)

        if required_harmonics == 1:
            component_g, component_s, component_names = (
                self._get_component_coords_for_harmonic(current_harmonic)
            )
            if not component_g:
                show_warning(
                    f"No components found for harmonic {current_harmonic}"
                )
                return

            if harmonics is not None:
                try:
                    harmonic_idx = np.where(harmonics == current_harmonic)[0][
                        0
                    ]
                    if g_array.ndim == layer.data.ndim + 1:
                        real = g_array[harmonic_idx]
                        imag = s_array[harmonic_idx]
                    else:
                        real = g_array
                        imag = s_array
                except IndexError:
                    return
            else:
                real = g_array
                imag = s_array

        else:
            harmonics_with_components = sorted(
                self._get_harmonics_with_components()
            )

            if len(harmonics_with_components) > required_harmonics:
                harmonics_with_components = harmonics_with_components[
                    :required_harmonics
                ]

            component_counts = []
            for harmonic in harmonics_with_components:
                g_coords, s_coords, names = (
                    self._get_component_coords_for_harmonic(harmonic)
                )
                component_counts.append(len(g_coords))

            if not all(count == num_components for count in component_counts):
                show_error(
                    f"All harmonics must have exactly {num_components} "
                    f"component locations. Found: {component_counts} "
                    f"components in harmonics {harmonics_with_components}."
                )
                return

            component_g = []
            component_s = []
            component_names = []

            for harmonic in harmonics_with_components:
                g_coords, s_coords, names = (
                    self._get_component_coords_for_harmonic(harmonic)
                )
                component_g.append(g_coords)
                component_s.append(s_coords)
                if not component_names:
                    component_names = [
                        name.split('_H')[0] if '_H' in name else name
                        for name in names
                    ]

            real_list = []
            imag_list = []

            for harmonic in harmonics_with_components:
                try:
                    harmonic_idx = np.where(harmonics == harmonic)[0][0]
                    if g_array.ndim == layer.data.ndim + 1:
                        real_list.append(g_array[harmonic_idx])
                        imag_list.append(s_array[harmonic_idx])
                    else:
                        real_list.append(g_array)
                        imag_list.append(s_array)
                except IndexError:
                    continue

            real = np.stack(real_list, axis=0)
            imag = np.stack(imag_list, axis=0)

        return mean, real, imag, component_g, component_s, component_names

    def _run_component_fit_for_layer(
        self,
        layer,
        num_components,
        current_harmonic,
        required_harmonics,
        precomputed=None,
    ):
        """Run component fit analysis for a single layer.

        *precomputed* is the ``(fractions, component_names)`` pair from
        :meth:`_run_component_fit`, which fits every selected layer in
        parallel. When it is ``None`` this layer is prepared and fitted
        here, so the method still works on its own.
        """
        if precomputed is not None:
            fractions, component_names = precomputed
        else:
            prepared = self._prepare_component_fit(
                layer, num_components, current_harmonic, required_harmonics
            )
            if prepared is None:
                return
            mean, real, imag, component_g, component_s, component_names = (
                prepared
            )
            try:
                fractions = _fit_components(
                    mean, real, imag, component_g, component_s
                )
            except Exception as e:  # noqa: BLE001
                show_error(f"Analysis failed: {str(e)}")
                return

        try:
            settings = layer.metadata['settings']['component_analysis']
            harmonic_key = str(current_harmonic)

            self.fraction_layers.clear()

            for i, (fraction, name) in enumerate(
                zip(fractions, component_names, strict=False)
            ):
                default_name = self._fraction_layer_name(
                    name, layer.name, fit=True
                )

                # Locate a previous fraction layer for this component, matching
                # on metadata so a manually renamed layer is still recognised.
                existing_layer = self._find_component_fraction_layer(
                    layer.name, i, default_name
                )
                # Keep the user's custom name if they renamed the layer;
                # otherwise use (and keep updating to) the default name so
                # renaming a component still relabels its layer.
                if (
                    existing_layer is not None
                    and not self._is_default_fit_name(
                        existing_layer.name, layer.name
                    )
                ):
                    fraction_layer_name = existing_layer.name
                else:
                    fraction_layer_name = default_name

                colormap = None
                gamma = None
                valid_fraction = fraction[np.isfinite(fraction)]
                if valid_fraction.size > 0:
                    frac_min = float(np.min(valid_fraction))
                    frac_max = float(np.max(valid_fraction))
                    if frac_max <= frac_min:
                        frac_max = frac_min + 0.01
                    contrast_limits = (frac_min, frac_max)
                else:
                    contrast_limits = (0, 1)
                idx_str = str(i)

                # If the fraction layer already exists (the user clicked the
                # button again), preserve its current colormap, contrast limits
                # and gamma. This takes precedence over the stored defaults so
                # manual display tweaks - including colormaps propagated from
                # other analyzed images - survive a re-display.
                if existing_layer is not None:
                    colormap = existing_layer.colormap
                    contrast_limits = existing_layer.contrast_limits
                    gamma = existing_layer.gamma

                if colormap is None and (
                    not self._updating_settings
                    and idx_str in settings.get('components', {})
                    and harmonic_key
                    in settings['components'][idx_str].get('gs_harmonics', {})
                ):

                    harmonic_data = settings['components'][idx_str][
                        'gs_harmonics'
                    ][harmonic_key]

                    saved_analysis_type = harmonic_data.get('analysis_type')
                    if saved_analysis_type == 'Component Fit':
                        colormap = _colormap_from_stored(
                            harmonic_data, fraction_layer_name
                        )
                        if harmonic_data.get('contrast_limits'):
                            contrast_limits = tuple(
                                harmonic_data['contrast_limits']
                            )
                        if harmonic_data.get('gamma') is not None:
                            gamma = harmonic_data['gamma']

                if colormap is None:
                    if i < len(self.component_colormap_names):
                        colormap = self.component_colormap_names[i]
                    else:
                        colormap = 'viridis'

                # Remove the previous layer for this component (found via
                # metadata, so a rename does not leave a duplicate) and any
                # layer already occupying the target name.
                if existing_layer is not None:
                    with contextlib.suppress(ValueError):
                        self.viewer.layers.remove(existing_layer)
                with contextlib.suppress(KeyError):
                    self.viewer.layers.remove(
                        self.viewer.layers[fraction_layer_name]
                    )
                new_layer = self.viewer.add_image(
                    fraction,
                    name=fraction_layer_name,
                    scale=layer.scale,
                    units=layer.units,
                    colormap=colormap,
                )
                new_layer.metadata['fraction_data_original'] = fraction.copy()
                # Tag the layer so it can be recognised on the next run even if
                # the user renames it manually.
                new_layer.metadata['phasor_component_fraction'] = {
                    'source_layer': layer.name,
                    'component_index': i,
                    'harmonic': current_harmonic,
                    'analysis_type': 'Component Fit',
                }

                new_layer.contrast_limits = contrast_limits
                if gamma is not None:
                    new_layer.gamma = gamma

                self.fraction_layers.append(new_layer)
                new_layer.events.colormap.connect(self._on_colormap_changed)
                new_layer.events.contrast_limits.connect(
                    self._on_contrast_limits_changed
                )
                new_layer.events.gamma.connect(self._on_colormap_changed)

                if (
                    not self._updating_settings
                    and idx_str in settings['components']
                ):
                    comp_data = settings['components'][idx_str]
                    if harmonic_key not in comp_data['gs_harmonics']:
                        comp_data['gs_harmonics'][harmonic_key] = {}

                    colormap_name, colormap_colors = _stored_colormap(
                        new_layer.colormap
                    )
                    comp_data['gs_harmonics'][harmonic_key][
                        'colormap_name'
                    ] = colormap_name
                    comp_data['gs_harmonics'][harmonic_key][
                        'colormap_colors'
                    ] = colormap_colors
                    comp_data['gs_harmonics'][harmonic_key][
                        'contrast_limits'
                    ] = list(new_layer.contrast_limits)
                    comp_data['gs_harmonics'][harmonic_key][
                        'gamma'
                    ] = new_layer.gamma

            # Remove any leftover fraction layers from a previous run of this
            # image that were not recreated this time (e.g. the component count
            # was reduced, or names changed between runs). A layer belongs to
            # this image's component fit if it carries the metadata tag or, for
            # older untagged layers, matches the default name suffix. Keep the
            # layers we just created (compared by identity so custom-named ones
            # survive).
            for existing in list(self.viewer.layers):
                if not isinstance(existing, Image):
                    continue
                if existing in self.fraction_layers:
                    continue
                tag = existing.metadata.get('phasor_component_fraction')
                belongs = (
                    isinstance(tag, dict)
                    and tag.get('analysis_type') == 'Component Fit'
                    and tag.get('source_layer') == layer.name
                ) or self._is_default_fit_name(existing.name, layer.name)
                if belongs:
                    with contextlib.suppress(KeyError, ValueError):
                        self.viewer.layers.remove(existing)

            self._update_component_colors()

        except Exception as e:  # noqa: BLE001
            show_error(f"Analysis failed: {str(e)}")

    def rename_layer(self, old_name: str, new_name: str):
        """Rename derived layers when base layer is renamed."""
        # A rename is not a layer change, so nothing else updates the name
        # the tab reads its settings through.
        if (
            self.current_image_layer_name == old_name
            and new_name in self.viewer.layers
        ):
            self.current_image_layer_name = new_name
        for layer in self.viewer.layers:
            if not isinstance(layer, Image):
                continue
            base, label = split_analysis_layer_name(layer.name)
            concentration = parse_concentration_analysis_label(label)
            if (
                parse_component_analysis_label(label) is not None
                or concentration is not None
                or self._parameter_tag(layer) is not None
            ) and base == phasor_layer_base_name(old_name):
                layer.name = analysis_layer_name(label, new_name)
            # Keep the identifying metadata tag in sync too. Matched by tag
            # (not name) so fraction layers the user renamed manually still
            # follow their source image.
            tag = layer.metadata.get('phasor_component_fraction')
            if isinstance(tag, dict) and tag.get('source_layer') == old_name:
                tag['source_layer'] = new_name

        # Keep each component's remembered phasor-center selection in sync so a
        # renamed layer stays selected instead of being dropped.
        for comp in self.components:
            if comp is None or not comp.phasor_center_layers:
                continue
            if old_name in comp.phasor_center_layers:
                comp.phasor_center_layers = [
                    new_name if n == old_name else n
                    for n in comp.phasor_center_layers
                ]
                self._update_component_phasor_center_layers(
                    comp.idx, comp.phasor_center_layers
                )

        self._rename_reference_layer(old_name, new_name)

        # Refresh the histogram/statistics component selectors so a renamed
        # fraction layer keeps its component listed (discovery is metadata
        # aware). The current selection is preserved by name.
        self._update_histogram_component_toggles()

        self._rename_label_layers_for_image(old_name, new_name)
        # The cached pixel count is keyed by layer name.
        self._reference_pixel_counts.pop(old_name, None)

    def _component_display_name_from_tag(self, tag):
        """Return a component's display name from its fraction-layer tag.

        Uses the custom name stored in the source image's component settings,
        falling back to the default ``"Component <n>"`` label. This lets the
        histogram combobox recognise component-fit fraction layers even when
        the user has renamed them manually (the tag survives the rename).
        """
        if not isinstance(tag, dict):
            return None
        if tag.get('parameter'):
            return tag['parameter']
        if tag.get('total'):
            return TOTAL_CONCENTRATION
        idx = tag.get('component_index')
        source = tag.get('source_layer')
        if source and source in self.viewer.layers:
            settings = (
                self.viewer.layers[source]
                .metadata.get('settings', {})
                .get('component_analysis', {})
            )
            comp = settings.get('components', {}).get(str(idx))
            if isinstance(comp, dict) and comp.get('name'):
                return comp['name']
        if isinstance(idx, int):
            return f"Component {idx + 1}"
        return None

    def _layer_matches_analysis_type(self, layer):
        """Return True if ``layer`` is a fraction layer of the current method.

        Component Fit layers carry the ``phasor_component_fraction`` tag and
        use ``"<image> [(Component Fit) <comp>]"`` names; Linear Projection
        layers are untagged and use ``"<image> [(Linear Projection) <comp>]"``.
        Filtering by the active ``analysis_type`` keeps the histogram selector
        showing only the current method's components, even when stale layers
        from the other method are still present in the viewer. Absolute
        concentration maps are always tagged.
        """
        tag = layer.metadata.get('phasor_component_fraction')
        if isinstance(tag, dict):
            return (
                tag.get('analysis_type', 'Component Fit') == self.analysis_type
            )
        label = split_analysis_layer_name(layer.name)[1]
        if self.analysis_type == ABSOLUTE_CONCENTRATION:
            return parse_concentration_analysis_label(label) is not None
        if self.analysis_type == "Component Fit":
            return is_component_fit_label(label)
        if self.analysis_type == "Linear Projection":
            return parse_component_analysis_label(
                label
            ) is not None and not is_component_fit_label(label)
        return False

    def _get_selected_image_layer_names(self) -> set:
        """Get the names of the image layers currently selected in the plotter.

        Returns
        -------
        set of str
            Names of the layers checked in the "phasor layers" combobox. An
            empty set if no layer is selected or the parent widget is gone.
        """
        if self.parent_widget is None:
            return set()
        try:
            return {
                layer.name
                for layer in self.parent_widget.get_selected_layers()
            }
        except (AttributeError, RuntimeError):
            return set()

    def _fraction_layer_source_image(self, layer):
        """Return the image layer name a fraction layer was computed from.

        Component-fit layers carry the source in their
        ``phasor_component_fraction`` tag (so manually renamed layers are still
        resolved); otherwise it is parsed from the layer name.

        Returns
        -------
        str or None
            The source image layer name, or None if ``layer`` is not a
            fraction layer.
        """
        tag = layer.metadata.get('phasor_component_fraction')
        if isinstance(tag, dict) and tag.get('source_layer'):
            return tag['source_layer']
        parsed = self._parse_fraction_layer_name(layer.name)
        if parsed is not None:
            return self._source_layer_name_for_base(parsed[0])
        return None

    def _get_fraction_layers_for_component(self, component_name):
        """Get the fraction layers of the selected images for a component.

        Searches the viewer for fraction layers matching the component name,
        restricted to the current analysis method and to the image layers
        currently checked in the "phasor layers" combobox, so the histogram
        always matches the active selection. Component-fit layers are matched
        first by their ``phasor_component_fraction`` metadata tag (so manually
        renamed layers are still found), then by name pattern.

        Parameters
        ----------
        component_name : str
            The component display name to search for.

        Returns
        -------
        dict
            ``{image_layer_name: napari.layers.Image}`` mapping each source
            image layer name to its fraction layer.
        """
        selected_names = self._get_selected_image_layer_names()
        result = {}
        # Linear projection: "<comp_name> fractions: <layer_name>"
        # Component fit:     "<comp_name> fraction: <layer_name>"
        for layer in self.viewer.layers:
            if not isinstance(layer, Image):
                continue
            if not self._layer_matches_analysis_type(layer):
                continue
            tag = layer.metadata.get('phasor_component_fraction')
            if (
                isinstance(tag, dict)
                and (
                    tag.get('analysis_type')
                    in ('Component Fit', ABSOLUTE_CONCENTRATION)
                    or tag.get('parameter')
                )
                and self._component_display_name_from_tag(tag)
                == component_name
            ):
                source = tag.get('source_layer')
                if source:
                    if source in selected_names:
                        result[source] = layer
                    continue
            parsed = self._parse_fraction_layer_name(layer.name)
            if parsed is not None and parsed[1] == component_name:
                img_layer_name = self._source_layer_name_for_base(parsed[0])
                if img_layer_name in selected_names:
                    result[img_layer_name] = layer
        return result

    def _get_component_names_from_fraction_layers(self):
        """Discover unique component names from fraction layers in the viewer.

        Only fraction layers belonging to the currently selected image layers
        are considered. Uses custom names from metadata if available, otherwise
        falls back to names extracted from layer names.

        Returns
        -------
        list of str
            Unique component names found in the viewer's fraction layers.
        """
        selected_names = self._get_selected_image_layer_names()
        layer_based_names = {}
        for layer in self.viewer.layers:
            if not isinstance(layer, Image):
                continue
            # Only surface components of the current analysis method, so stale
            # layers from the other method are not offered in the combobox.
            if not self._layer_matches_analysis_type(layer):
                continue
            source = self._fraction_layer_source_image(layer)
            if source is None or source not in selected_names:
                continue
            # Component-fit layers carry an identifying tag: resolve their
            # display name from it so a manually renamed layer still surfaces
            # its component in the combobox.
            tag = layer.metadata.get('phasor_component_fraction')
            if isinstance(tag, dict) and (
                tag.get('analysis_type')
                in ('Component Fit', ABSOLUTE_CONCENTRATION)
                or tag.get('parameter')
            ):
                display = self._component_display_name_from_tag(tag)
                if display is not None:
                    layer_based_names[display] = display
                continue
            parsed = self._parse_fraction_layer_name(layer.name)
            if parsed is not None:
                comp_name = parsed[1]
                if comp_name.startswith("Component "):
                    try:
                        comp_idx = int(comp_name.split(" ")[1]) - 1
                        layer_based_names[comp_idx] = comp_name
                    except (ValueError, IndexError):
                        layer_based_names[comp_name] = comp_name
                else:
                    layer_based_names[comp_name] = comp_name

        if not layer_based_names:
            return []

        layer_name = (
            self.parent_widget.get_primary_layer_name()
            if self.parent_widget
            else None
        )
        if layer_name and layer_name in self.viewer.layers:
            layer = self.viewer.layers[layer_name]
            settings = self._read_component_settings(layer) or {}
            components_data = settings.get('components', {})

            for idx_str, comp_data in components_data.items():
                try:
                    idx = int(idx_str)
                    custom_name = comp_data.get('name')
                    if custom_name and idx in layer_based_names:
                        del layer_based_names[idx]
                        layer_based_names[custom_name] = custom_name
                except (ValueError, KeyError):
                    continue

        seen = set()
        result = []
        for name in layer_based_names.values():
            if name not in seen:
                seen.add(name)
                result.append(name)
        return result

    def _linear_projection_component_names(self):
        """First/second component display names for Linear Projection mode.

        In Linear Projection only the first component gets a fraction layer.
        The second component's fraction is ``1 - first`` and can be displayed
        in the histogram without creating an extra layer.

        Returns
        -------
        tuple of (str or None, str or None)
            ``(name1, name2)`` when applicable, otherwise ``(None, None)``.
        """
        if self.analysis_type != "Linear Projection":
            return None, None
        if len(self.components) < 2:
            return None, None
        c1, c2 = self.components[0], self.components[1]
        if c1 is None or c2 is None:
            return None, None
        name1 = c1.name_edit.text().strip() or "Component 1"
        name2 = c2.name_edit.text().strip() or "Component 2"
        if name1 == name2:
            return None, None
        return name1, name2

    def _resolve_histogram_component(self, selected_text):
        """Resolve a combobox entry to its fraction layers and an invert flag.

        Most entries map directly to fraction layers in the viewer. In Linear
        Projection mode the second component has no layer of its own; its
        fraction is ``1 - first_component_fraction``. In that case the
        underlying first-component layers are returned together with
        ``invert=True`` so the displayed values, colormap and contrast limits
        are inverted.

        Returns
        -------
        tuple of (dict, bool)
            ``({image_layer_name: Image}, invert)``.
        """
        fraction_layers_map = self._get_fraction_layers_for_component(
            selected_text
        )
        if fraction_layers_map:
            return fraction_layers_map, False

        name1, name2 = self._linear_projection_component_names()
        if name2 is not None and selected_text == name2:
            comp1_layers = self._get_fraction_layers_for_component(name1)
            if comp1_layers:
                return comp1_layers, True

        return {}, False

    def _label_fraction_datasets(
        self, data_by_image, fraction_layers_map, selected_text, invert
    ):
        """Label per-image fraction data after the analysis (fraction) layer.

        Parameters
        ----------
        data_by_image : dict
            ``{image_layer_name: np.ndarray}`` fraction data per source image
            (already inverted for the Linear Projection second component).
        fraction_layers_map : dict
            ``{image_layer_name: napari.layers.Image}`` underlying fraction
            layers.
        selected_text : str
            The component display name selected in the combobox.
        invert : bool
            True when showing the Linear Projection second component, whose
            fraction is ``1 - first`` and has no layer of its own. In that
            case a virtual ``"<image> [(Linear Projection) <component>]"`` label is
            built, since the underlying layer belongs to the first component.

        Returns
        -------
        dict
            ``{analysis_layer_name: np.ndarray}``. The arrays keep the shape
            of the source layer — :class:`HistogramWidget` flattens them
            itself, and preserving the shape is what lets a time-lapse be
            sliced per frame.
        """
        labeled = {}
        for img_name, data in data_by_image.items():
            label = self._histogram_label_for_image(
                img_name, fraction_layers_map, selected_text, invert
            )
            labeled[label] = np.asarray(data, dtype=float)
        return labeled

    def _histogram_label_for_image(
        self, img_name, fraction_layers_map, selected_text, invert
    ):
        """Return the histogram dataset label used for ``img_name``.

        Mirrors the labelling in :meth:`_label_fraction_datasets` so callers
        can build an ``{image: label}`` mapping without the data arrays.
        """
        if invert:
            return self._fraction_layer_name(
                selected_text, img_name, fit=False
            )
        fl = fraction_layers_map.get(img_name)
        return fl.name if fl is not None else img_name

    def _resolve_selected_components(self):
        """Return the checked components that actually have fraction data.

        Returns
        -------
        list of tuple
            ``[(component_name, {image_layer_name: Image}, invert)]`` in the
            order the components are checked. The first entry is the one whose
            colormap drives the plot gradient and the range slider.
        """
        resolved = []
        for comp_name in self._selected_histogram_components():
            layers_map, invert = self._resolve_histogram_component(comp_name)
            if layers_map:
                resolved.append((comp_name, layers_map, invert))
        return resolved

    def _apply_histogram_group_remap(self, resolved):
        """Carry histogram grouping/colors across a component change.

        The histogram widget keys its group assignments and per-layer colors by
        dataset label. Switching the selected component relabels every dataset
        (e.g. ``"img [(Linear Projection) Component 1]"`` -> ``"img
        [(Linear Projection) Component 2]"``), which would otherwise orphan those mappings and collapse every
        dataset into the default group in Grouped mode. Remap the persisted
        state from the previously displayed labels to the new ones, keyed by the
        component and its source image, before feeding the new data.

        Parameters
        ----------
        resolved : list of tuple
            As returned by :meth:`_resolve_selected_components`.
        """
        key_to_label = {}
        for comp_name, layers_map, invert in resolved:
            for img_name in layers_map:
                key_to_label[(comp_name, img_name)] = (
                    self._histogram_label_for_image(
                        img_name, layers_map, comp_name, invert
                    )
                )

        previous = getattr(self, '_histogram_label_by_key', None)
        if previous:
            old_to_new = {
                previous[key]: label
                for key, label in key_to_label.items()
                if key in previous and previous[key] != label
            }
            if old_to_new:
                self.histogram_widget.remap_dataset_keys(old_to_new)
        self._histogram_label_by_key = key_to_label

    def _feed_histogram_datasets(self, resolved, data_by_component):
        """Label, slice and hand the per-component fraction data to the plot.

        Parameters
        ----------
        resolved : list of tuple
            As returned by :meth:`_resolve_selected_components`.
        data_by_component : dict
            ``{component_name: {image_layer_name: np.ndarray}}`` fraction data,
            already inverted where the component requires it.
        """
        per_layer = {}
        sources = {}
        series = {}
        series_colors = {}
        series_colormaps = {}
        for comp_name, layers_map, invert in resolved:
            labeled = self._label_fraction_datasets(
                data_by_component.get(comp_name, {}),
                layers_map,
                comp_name,
                invert,
            )
            per_layer.update(labeled)
            for img_name in data_by_component.get(comp_name, {}):
                label = self._histogram_label_for_image(
                    img_name, layers_map, comp_name, invert
                )
                sources[label] = img_name
                series[label] = comp_name
            series_colors[comp_name] = self._component_curve_color(
                comp_name, layers_map, invert
            )
            series_colormaps[comp_name] = self._component_colormap(
                layers_map, invert
            )

        if not per_layer:
            self.histogram_widget.clear()
            return

        # Groups belong to the analysed image, not to one component's fraction
        # layer, so every component of an image lands in the same group and
        # the grouping is shared with the other tabs.
        self.histogram_widget.set_dataset_sources(sources)
        # The denominator of the "% Pixels" column: how much of each analysed
        # layer was measurable before the fraction filters ran.
        self.histogram_widget.set_dataset_totals(
            self._reference_pixel_totals(sources)
        )
        self.histogram_widget.set_series_ranges(self._series_range_labels())
        # Merged mode pools the layers of a component, never two components:
        # the average of two different fractions describes neither. Each
        # component's curve is drawn in its own layer colormap.
        self.histogram_widget.set_dataset_series(
            series, colors=series_colors, colormaps=series_colormaps
        )
        self.histogram_widget.set_default_series_style(
            self._default_series_style(resolved)
        )
        self._histogram_series = series

        per_layer = self._slice_datasets_for_frame(per_layer)
        if len(per_layer) > 1:
            self.histogram_widget.update_multi_data(per_layer)
        else:
            label, data = next(iter(per_layer.items()))
            self.histogram_widget.update_data(data, label=label)

    def _component_display_name(self, idx: int) -> str:
        """Return the display name of the component card at *idx*.

        This is the user-entered name when there is one, and the default
        ``"Component <n>"`` label otherwise. It is the name fraction layers,
        histogram series and statistics columns are keyed by.
        """
        if idx < 0 or idx >= len(self.components):
            return ""
        comp = self.components[idx]
        if comp is None:
            return ""
        name = comp.name_edit.text().strip() if comp.name_edit else ""
        return name or f"Component {idx + 1}"

    def _update_histogram_component_toggles(self, renamed=None):
        """Refresh which component cards can be shown, and which are.

        Each component card carries a "Show in histogram and statistics"
        toggle. It is enabled only for components that actually have fraction
        data, and the checked ones are plotted together in the histogram and
        listed in the statistics table. The components the user had checked
        stay checked as long as they still exist; when none of them do, the
        first available component is checked so the histogram is never left
        blank.

        Parameters
        ----------
        renamed : dict, optional
            ``{old_name: new_name}`` applied to the checked components, so a
            component renamed in the tab keeps its place in the selection.
        """
        checked = list(self._histogram_components)
        if renamed:
            checked = [renamed.get(name, name) for name in checked]

        comp_names = list(self._get_component_names_from_fraction_layers())

        # Linear Projection creates only the first component's fraction layer,
        # but the second component's fraction (1 - first) can also be shown.
        name1, name2 = self._linear_projection_component_names()
        if (
            name2 is not None
            and self._get_fraction_layers_for_component(name1)
            and name2 not in comp_names
        ):
            comp_names.append(name2)

        still_checked = [name for name in checked if name in comp_names]
        if not still_checked and comp_names:
            still_checked = comp_names[:1]

        self._available_histogram_components = comp_names
        self._histogram_components = still_checked
        self._sync_component_histogram_toggles()

    def _sync_component_histogram_toggles(self):
        """Push the current selection back onto the component card toggles.

        A card whose component has no fraction data yet keeps a disabled,
        unchecked toggle. Signals are suppressed so the programmatic update
        does not look like a user click.
        """
        if getattr(self, '_syncing_component_toggles', False):
            return
        self._syncing_component_toggles = True
        try:
            for idx, comp in enumerate(self.components):
                checkbox = (
                    getattr(comp, 'histogram_checkbox', None)
                    if comp is not None
                    else None
                )
                if checkbox is None:
                    continue
                name = self._component_display_name(idx)
                available = name in self._available_histogram_components
                checkbox.setEnabled(available)
                checkbox.setChecked(
                    available and name in self._histogram_components
                )
                checkbox.setToolTip(
                    HISTOGRAM_TOGGLE_TOOLTIP
                    if available
                    else HISTOGRAM_TOGGLE_DISABLED_TOOLTIP
                )
            # The total of an absolute concentration has no card of its own.
            total = getattr(self, 'total_histogram_checkbox', None)
            if total is not None:
                available = (
                    TOTAL_CONCENTRATION in self._available_histogram_components
                )
                total.setEnabled(available)
                total.setChecked(
                    available
                    and TOTAL_CONCENTRATION in self._histogram_components
                )
            for row in self._parameter_rows:
                name = row['name_edit'].text().strip()
                available = name in self._available_histogram_components
                row['histogram_checkbox'].setEnabled(available)
                row['histogram_checkbox'].setChecked(
                    available and name in self._histogram_components
                )
        finally:
            self._syncing_component_toggles = False

    def _on_component_histogram_toggled(self, idx: int, checked: bool):
        """Add or drop the component at *idx* from the plotted selection."""
        if self._syncing_component_toggles:
            return
        self._toggle_histogram_component(
            self._component_display_name(idx), checked
        )

    def _toggle_histogram_component(self, name, checked):
        """Add or drop the series *name* from the plotted selection."""
        # A component with no fraction data has nothing to plot: its toggle is
        # disabled, so only a programmatic call can land here.
        if not name or name not in self._available_histogram_components:
            return
        selected = list(self._histogram_components)
        if checked:
            if name in selected:
                return
            # Parameters are not fractions: they do not share the axis with
            # the components.
            parameters = self._parameter_names()
            selected = [
                other
                for other in selected
                if (other in parameters) == (name in parameters)
            ]
            selected.append(name)
        else:
            if name not in selected:
                return
            selected = [other for other in selected if other != name]
        self._histogram_components = selected
        # Unticks the cards a parameter took the plot from, and back.
        self._sync_component_histogram_toggles()
        self._on_histogram_component_changed()

    def _on_histogram_component_changed(self):
        """Handle a change of the components checked for the histogram."""
        # Show the fraction layers of the components now plotted, hide the rest.
        self._sync_fraction_layer_visibility()
        self.update_component_histogram()

    def _selected_histogram_components(self):
        """Return the component names checked for histogram/statistics."""
        return list(self._histogram_components)

    def _primary_histogram_component(self):
        """Return the first checked component, or ``""`` when none is.

        This is the component whose colormap drives the histogram gradient
        and the range slider.
        """
        if not self._histogram_components:
            return ""
        return self._histogram_components[0]

    def _sync_fraction_layer_visibility(self):
        """Match fraction layer visibility to what the histogram is showing.

        A fraction layer is visible when its source image is checked in
        *Phasor Layers* and its component is checked in the histogram's
        component selector, so the image on screen always shows the
        distributions being plotted. Layers are hidden rather than removed, so
        re-checking either restores them immediately. No-op writes are skipped
        to avoid redundant napari redraw events.

        While no component is checked (before an analysis has produced any)
        the component filter is not applied, leaving the selection in *Phasor
        Layers* in sole charge.
        """
        selected_names = self._get_selected_image_layer_names()
        resolved = self._resolve_selected_components()
        shown_layer_ids = {
            id(fl)
            for _name, layers_map, _inv in resolved
            for fl in layers_map.values()
        }
        filter_by_component = bool(self._selected_histogram_components())
        self._updating_linked_layers = True
        try:
            with batched_layer_updates(self.viewer):
                for layer in self.viewer.layers:
                    if not isinstance(layer, Image):
                        continue
                    source = self._fraction_layer_source_image(layer)
                    if source is None:
                        continue
                    desired_visible = source in selected_names
                    if filter_by_component:
                        desired_visible = (
                            desired_visible and id(layer) in shown_layer_ids
                        )
                    set_layer_visible(layer, desired_visible)
        finally:
            self._updating_linked_layers = False

    def on_layer_selection_changed(self):
        """Refresh the fraction histogram after the layer selection changed.

        Called by the parent plotter whenever phasor layers are checked or
        unchecked, so the histogram, statistics and fraction layer visibility
        always follow the current selection.

        Applying a filter stack replaces the fraction layers, and every one
        of them arriving or leaving is a selection change, so this would run
        a dozen times over a single edit and redraw the histogram for each.
        It is a refresh of what is on screen, so the calls collapse into the
        one that runs when the edit is finished.
        """
        if self._applying_mapping_filter:
            self._deferred_selection_refresh = True
            return
        self._deferred_selection_refresh = False
        self._update_histogram_component_toggles()
        self._sync_fraction_layer_visibility()
        self.update_component_histogram()
        self._sync_filter_ui()

    def _component_colormap(self, layers_map, invert):
        """Return ``(colors, contrast_limits, gamma)`` for one component.

        The second Linear Projection component has no layer of its own: its
        fraction is ``1 - first``, so the first component's colormap and
        contrast limits are reversed to keep the colors consistent with the
        component line gradient in the phasor plot.
        """
        layer = next(iter(layers_map.values()))
        colors = layer.colormap.colors
        limits = list(layer.contrast_limits)
        if invert:
            colors = np.asarray(colors)[::-1]
            limits = [1.0 - limits[1], 1.0 - limits[0]]
        return colors, limits, layer.gamma

    def _active_fraction_limits(self, resolved):
        """Return the union of the contrast limits of every checked component.

        The range slider acts on one shared fraction scale, so its handles
        have to span what all the checked components and all their layers are
        currently displaying — clipping to the first component's limits would
        cut the others off.

        Returns
        -------
        tuple of float or None
            ``(min, max)``, or None when no layer has usable limits.
        """
        lows = []
        highs = []
        for _comp_name, layers_map, invert in resolved:
            for fl in layers_map.values():
                low, high = (float(v) for v in fl.contrast_limits)
                if invert:
                    low, high = 1.0 - high, 1.0 - low
                lows.append(low)
                highs.append(high)
        if not lows:
            return None
        return min(lows), max(highs)

    @staticmethod
    def _default_series_style(resolved):
        """Return how the component curves should be coloured by default.

        Linear Projection's second component is the first one inverted, so
        their colormaps are mirror images: drawn as gradients the two curves
        run in opposite directions and read as noise. Propose solid colours
        whenever such a mirrored pair is on screen, and the layer colormaps —
        which are distinct per component — otherwise. The choice is only a
        default: the Histogram Settings dialog overrides it.
        """
        if len(resolved) > 1 and any(
            invert for _name, _layers, invert in resolved
        ):
            return "solid"
        return "colormap"

    def _refresh_histogram_series_colormaps(self):
        """Re-send the component colormaps after a layer's colormap changed.

        Keeps each curve drawn in the colormap its own fraction layer is
        displayed with — including contrast limits and gamma — without
        recomputing any histogram.
        """
        histogram = getattr(self, 'histogram_widget', None)
        if histogram is None or not getattr(self, '_histogram_series', None):
            return

        colormaps = {}
        colors = {}
        for (
            comp_name,
            layers_map,
            invert,
        ) in self._resolve_selected_components():
            colormaps[comp_name] = self._component_colormap(layers_map, invert)
            colors[comp_name] = self._component_curve_color(
                comp_name, layers_map, invert
            )
        if not colormaps:
            return
        histogram.set_dataset_series(
            self._histogram_series, colors=colors, colormaps=colormaps
        )
        histogram.set_series_colormaps(colormaps)

    def _component_curve_color(self, comp_name, layers_map, invert):
        """Return the color standing for a component in the histogram.

        The colour picked on the component's card, if there is one, so the
        curve matches its dot and card. Otherwise the end of the component's
        own fraction colormap, the color its pixels are drawn with in the
        image. The inverted (Linear Projection second) component reads the
        colormap from the other end, matching its reversed fraction scale.
        """
        for index in self._component_label_colors:
            if self._component_display_name(index) == comp_name:
                return mcolors.to_rgb(self._component_label_colors[index])
        layer = next(iter(layers_map.values()))
        colors = np.asarray(layer.colormap.colors)
        if colors.size == 0:
            return None
        return tuple(colors[0][:3] if invert else colors[-1][:3])

    def _on_fraction_range_changed(self, min_val, max_val):
        """Handle range slider changes on the fraction histogram.

        Clips the fraction layers of every checked component to the specified
        range and refreshes the histogram accordingly. A layer already clipped
        for an earlier component is left alone: the Linear Projection second
        component shares the first one's layer, and clipping it twice (once
        per component, with mirrored bounds) would fight with itself.
        """
        resolved = self._resolve_selected_components()
        if not resolved:
            return

        clipped_by_component = {}
        clipped_layers = set()
        self._updating_linked_layers = True
        try:
            for comp_name, layers_map, invert in resolved:
                # When the second component is displayed, the slider acts on
                # its fraction (1 - first). Clipping it to [min_val, max_val]
                # is equivalent to clipping the underlying first-component
                # layer to [1-max, 1-min].
                if invert:
                    layer_min, layer_max = 1.0 - max_val, 1.0 - min_val
                else:
                    layer_min, layer_max = min_val, max_val

                component_data = {}
                for img_name, fl in layers_map.items():
                    if id(fl) in clipped_layers:
                        clipped = np.asarray(fl.data, dtype=float)
                    else:
                        # Use original (unclipped) values when available so
                        # expanding the slider range can restore previous data.
                        original = fl.metadata.get(
                            'fraction_data_original', fl.data
                        )
                        clipped = np.clip(original, layer_min, layer_max)
                        fl.data = clipped
                        clipped_layers.add(id(fl))

                        current_limits = np.asarray(
                            fl.contrast_limits, dtype=float
                        )
                        target_limits = np.asarray(
                            [layer_min, layer_max], dtype=float
                        )
                        if not np.allclose(current_limits, target_limits):
                            fl.contrast_limits = [layer_min, layer_max]

                    component_data[img_name] = (
                        1.0 - clipped if invert else clipped
                    )
                clipped_by_component[comp_name] = component_data
        finally:
            self._updating_linked_layers = False

        # The phasor-plot line gradient is always expressed in first-component
        # fraction space, so keep ``colormap_contrast_limits`` in that space.
        _primary_name, primary_layers, primary_invert = resolved[0]
        if self._parameter_tag(next(iter(primary_layers.values()))):
            pass
        elif primary_invert:
            self.colormap_contrast_limits = [1.0 - max_val, 1.0 - min_val]
        else:
            self.colormap_contrast_limits = [min_val, max_val]
        colormap_colors, _limits, gamma = self._component_colormap(
            primary_layers, primary_invert
        )
        self.histogram_widget.update_colormap(
            colormap_colors=colormap_colors,
            contrast_limits=[min_val, max_val],
            gamma=gamma,
        )

        # Feed the histogram one dataset per selected layer and component
        # (labelled after the analysis fraction layer, as in the FRET tab) so
        # the Merged / Individual layers / Grouped display modes and per-row
        # statistics all work.
        self._apply_histogram_group_remap(resolved)
        self._feed_histogram_datasets(resolved, clipped_by_component)

        self.draw_line_between_components()

    def update_component_histogram(self):
        """Update the histogram with the fraction data of the checked components.

        Several components can be checked at once; each one contributes its own
        dataset per analysed image, so their distributions are drawn together.
        The first checked component drives the colormap gradient and the range
        slider, which act on a single fraction scale shared by all of them.
        """
        resolved = self._resolve_selected_components()
        if not resolved:
            self._configure_histogram_for_mode()
            # Keep the empty axes on screen — spines, labels and all — the way
            # every other tab's histogram looks before an analysis has run,
            # rather than collapsing the dock to nothing.
            self.histogram_widget.clear()
            self.histogram_widget.show()
            return

        _primary_name, primary_layers, primary_invert = resolved[0]
        # Concentrations are labelled in the units they were computed in,
        # which the maps carry, not in whatever is typed in the tab now.
        primary_tag = (
            next(iter(primary_layers.values())).metadata.get(
                'phasor_component_fraction'
            )
            or {}
        )
        parameter = primary_tag.get('parameter')
        self._configure_histogram_for_mode(primary_tag.get('units'), parameter)
        colormap_colors, contrast_limits, gamma = self._component_colormap(
            primary_layers, primary_invert
        )

        self.histogram_widget.update_colormap(
            colormap_colors=colormap_colors,
            contrast_limits=contrast_limits,
            gamma=gamma,
        )

        # Ensure the range slider uses the full original data extent of every
        # checked component. Without this, the default slider span (0..100 with
        # factor=1000) limits the max to 0.1 and causes max values to snap.
        original_arrays = []
        for _comp_name, layers_map, invert in resolved:
            for fl in layers_map.values():
                original = fl.metadata.get('fraction_data_original', fl.data)
                valid = np.asarray(original, dtype=float)
                if invert:
                    valid = 1.0 - valid
                valid = valid[np.isfinite(valid)]
                if valid.size > 0:
                    original_arrays.append(valid)

        if original_arrays:
            pooled = np.concatenate(original_arrays)
            data_min = float(np.min(pooled))
            data_max = float(np.max(pooled))
            if data_max <= data_min:
                data_max = data_min + 0.01

            # Keep the current active display range, but take it from every
            # checked component and layer rather than from the first one, so
            # the handles never cut off a distribution that is on screen.
            active_limits = self._active_fraction_limits(resolved)
            range_min, range_max = active_limits or (data_min, data_max)
            range_min = max(data_min, min(range_min, data_max))
            range_max = max(data_min, min(range_max, data_max))
            if range_max <= range_min:
                range_min = data_min
                range_max = data_max

            # ``colormap_contrast_limits`` drives the phasor-plot line gradient,
            # which is always expressed in first-component fraction space. A
            # parameter is not on that line.
            if parameter:
                pass
            elif primary_invert:
                self.colormap_contrast_limits = [
                    1.0 - range_max,
                    1.0 - range_min,
                ]
            else:
                self.colormap_contrast_limits = [range_min, range_max]
            self.histogram_widget.update_colormap(
                colormap_colors=colormap_colors,
                contrast_limits=[range_min, range_max],
                gamma=gamma,
            )

            self.histogram_widget.range_factor = self._histogram_range_factor(
                data_min, data_max, bool(parameter)
            )
            self.histogram_widget.set_range(
                range_min,
                range_max,
                slider_min=data_min,
                slider_max=data_max,
            )

        # Feed the histogram one dataset per selected layer and component
        # (labelled after the analysis fraction layer - e.g. "Component 2
        # fraction: <image>" - as in the FRET tab) so the Merged / Individual
        # layers / Grouped display modes and per-row statistics all work.
        raw_by_component = {}
        for comp_name, layers_map, invert in resolved:
            raw_by_component[comp_name] = {
                img_name: (
                    1.0 - np.asarray(fl.data, dtype=float)
                    if invert
                    else np.asarray(fl.data, dtype=float)
                )
                for img_name, fl in layers_map.items()
            }
        self._apply_histogram_group_remap(resolved)
        # In per-frame mode only the displayed timepoint is summarised; the
        # slider bounds above stay pooled so they don't jump while playing.
        self._feed_histogram_datasets(resolved, raw_by_component)

        self.histogram_widget.show()

    def _frame_context(self):
        """Return the plotter's time-lapse frame context, if available."""
        return getattr(self.parent_widget, 'frame_context', None)

    def _slice_datasets_for_frame(self, datasets):
        """Restrict per-layer datasets to the displayed time-lapse frame.

        The un-sliced arrays are handed to the histogram widget as well, so
        the statistics dock can export per-timepoint numbers.
        """
        frame_context = self._frame_context()
        self.histogram_widget.set_frame_source(frame_context, datasets)
        return slice_datasets(frame_context, datasets)

    def refresh_for_frame_change(self):
        """Re-feed the histogram after the displayed frame changed."""
        if not self._primary_histogram_component():
            return
        self.update_component_histogram()

    def closeEvent(self, event):
        """Clean up signal connections before closing."""
        # The labels layers are the user's now: forget them rather than
        # deleting results they may still be looking at.
        self._component_label_layers.clear()
        # Disconnect parent widget signal if present
        if hasattr(self, 'parent_widget') and self.parent_widget:
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                self.parent_widget.harmonic_spinbox.valueChanged.disconnect(
                    self._on_harmonic_changed
                )

        event.accept()


def draw_fraction_histogram_overlay(
    ax,
    x1,
    y1,
    x2,
    y2,
    values,
    fractions_colormap,
    *,
    height=0.3,
    offset=0.0,
    alpha=0.75,
    bins=150,
    contrast_limits=None,
    gamma=1.0,
):
    """Draw the first-component fraction histogram along the component line.

    Stateless helper shared by the interactive Components tab and the batch
    export so both render identically. The histogram of ``values`` (the
    first-component fraction) uses the line joining the two components as its
    baseline and rises perpendicular to it; the area under the curve is filled
    with a seamless colormap gradient (a single ``imshow`` clipped to the curve
    polygon and transformed into the line's frame).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes hosting the phasor plot.
    x1, y1, x2, y2 : float
        Endpoints of the (possibly offset) component line: component 1 at
        ``(x1, y1)``, component 2 at ``(x2, y2)``.
    values : array-like
        First-component fraction values (any shape); flattened and filtered.
    fractions_colormap : array-like or None
        Nx4 RGBA color ramp for the gradient (falls back to ``jet``).
    height : float
        Peak histogram height as a fraction of the line length.
    offset : float
        Signed perpendicular offset of the histogram relative to the line.
        Positive keeps it on the "up" side; negative flips it to the other side.
    alpha : float
        Opacity of the gradient fill.
    bins : int
        Number of histogram bins.
    contrast_limits : sequence of float, optional
        ``(vmin, vmax)`` in first-component fraction space used to normalize the
        gradient. When given, the gradient tracks the fraction layer's contrast
        limits / range slider; otherwise it falls back to the data extent.

    Returns
    -------
    list of matplotlib artists, or ``None`` if nothing was drawn.
    """
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None

    counts, bin_edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    if counts.max() == 0:
        return None
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Smooth the curve for a clean profile, matching the histogram widget.
    counts = counts.astype(float)
    with contextlib.suppress(Exception):
        import scipy.ndimage

        counts = scipy.ndimage.gaussian_filter1d(counts, sigma=2)
    peak = counts.max()
    if peak <= 0:
        return None

    # Geometry of the (possibly offset) component line.
    dx = x2 - x1
    dy = y2 - y1
    length = np.hypot(dx, dy)
    if length == 0:
        return None
    ux, uy = dx / length, dy / length
    # Base normal, pointing "up" on screen for a consistent orientation.
    nx, ny = -uy, ux
    if ny < 0:
        nx, ny = -nx, -ny

    # Signed histogram offset relative to the line: positive keeps the
    # histogram on the "up" side, negative flips it to the other side. The
    # magnitude displaces the baseline from the line by that distance.
    rise_sign = -1.0 if offset < 0 else 1.0
    rdx, rdy = rise_sign * nx, rise_sign * ny
    origin_x = x1 + offset * nx
    origin_y = y1 + offset * ny

    max_height = height * length
    heights = counts / peak * max_height
    v_max = float(np.max(heights))
    if v_max <= 0:
        return None

    # Colormap consistent with the component line.
    if fractions_colormap is not None and len(fractions_colormap) > 0:
        if len(fractions_colormap) <= 32:
            cmap = LinearSegmentedColormap.from_list(
                "fractions_interp", fractions_colormap, N=256
            )
        else:
            cmap = ListedColormap(fractions_colormap)
    else:
        cmap = plt.cm.jet

    # Normalize the gradient to the fraction layer's contrast limits (or range
    # slider) when provided, so the overlay tracks those controls. Fall back to
    # the full data extent otherwise.
    if contrast_limits is not None:
        vmin = float(contrast_limits[0])
        vmax = float(contrast_limits[1])
    else:
        vmin = float(np.min(values))
        vmax = float(np.max(values))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    gamma = gamma or 1.0
    if gamma != 1.0:
        norm = PowerNorm(gamma, vmin=vmin, vmax=vmax)
    else:
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

    alpha = min(1.0, max(0.0, alpha))

    # Local (u, v) frame: u runs along the line (u=0 at component 1,
    # u=length at component 2), v rises perpendicular. A point (u, v) maps to
    # data coordinates via ``origin + u*along + v*rise``.
    local_to_data = Affine2D(
        matrix=np.array(
            [
                [ux, rdx, origin_x],
                [uy, rdy, origin_y],
                [0.0, 0.0, 1.0],
            ]
        )
    )
    transform = local_to_data + ax.transData

    # Gradient image varying along u (fraction 1 at component 1 -> 0 at
    # component 2). Preserve the plot's view limits, which ``imshow`` would
    # otherwise try to rescale.
    prev_xlim = ax.get_xlim()
    prev_ylim = ax.get_ylim()
    gradient = np.linspace(1.0, 0.0, 256).reshape(1, -1)
    im = ax.imshow(
        gradient,
        aspect="auto",
        extent=[0.0, length, 0.0, v_max],
        origin="lower",
        cmap=cmap,
        norm=norm,
        alpha=alpha,
        interpolation="bilinear",
        zorder=11,
    )
    im.set_transform(transform)
    ax.set_xlim(prev_xlim)
    ax.set_ylim(prev_ylim)

    # Clip the gradient to the area under the (smoothed) histogram curve.
    u_curve = (1.0 - bin_centers) * length
    clip_verts = np.column_stack(
        [
            np.concatenate([u_curve, u_curve[::-1]]),
            np.concatenate([heights, np.zeros_like(heights)]),
        ]
    )
    clip_poly = MplPolygon(clip_verts, closed=True, transform=transform)
    im.set_clip_path(clip_poly)

    return [im]


def draw_components_overlay(
    ax,
    reals,
    imags,
    names=None,
    colors=None,
    analysis_type="Linear Projection",
    settings=None,
):
    """Stateless function to draw components and their connecting lines or polygons on a matplotlib axes."""
    import contextlib

    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.colors import (
        LinearSegmentedColormap,
        ListedColormap,
        PowerNorm,
    )
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    if settings is None:
        settings = {}

    line_offset = settings.get("line_offset", 0.0)
    line_width = settings.get("line_width", 2)
    line_alpha = settings.get("line_alpha", 1.0)
    show_colormap_line = settings.get("show_colormap_line", False)
    fractions_colormap = settings.get("fractions_colormap")
    colormap_contrast_limits = settings.get("colormap_contrast_limits", (0, 1))
    colormap_gamma = settings.get("colormap_gamma", 1.0) or 1.0
    label_fontsize = settings.get("label_fontsize", 10)
    label_fontweight = settings.get("label_fontweight", "normal")
    label_fontstyle = settings.get("label_fontstyle", "normal")
    # When set, labels use this color instead of the per-component dot color.
    label_color = settings.get("label_color")
    show_dots = settings.get("show_dots", True)
    show_labels = settings.get("show_labels", True)
    default_component_color = settings.get(
        "default_component_color", "dimgray"
    )
    component_colors = settings.get(
        "component_colors",
        [
            "#e6194B",
            "#3cb44b",
            "#ffe119",
            "#4363d8",
            "#f58231",
            "#911eb4",
            "#42d4f4",
            "#f032e6",
            "#bfef45",
            "#fabed4",
            "#469990",
            "#dcbeff",
            "#9A6324",
            "#fffac8",
            "#800000",
            "#aaffc3",
            "#808000",
            "#ffd8b1",
            "#000075",
            "#a9a9a9",
        ],
    )

    if names is None:
        names = [f"Component {i+1}" for i in range(len(reals))]
    if colors is None:
        colors = [
            component_colors[i % len(component_colors)]
            for i in range(len(reals))
        ]

    num_components = len(reals)

    # 1. Draw lines or polygons first (so they are under the dots)
    if num_components == 2:
        ox1, oy1 = reals[0], imags[0]
        ox2, oy2 = reals[1], imags[1]

        if line_offset != 0.0:
            vx = ox2 - ox1
            vy = oy2 - oy1
            length = np.hypot(vx, vy)
            if length > 0:
                nx = -vy / length
                ny = vx / length
                ox1 += nx * line_offset
                oy1 += ny * line_offset
                ox2 += nx * line_offset
                oy2 += ny * line_offset

        use_colormap = (
            analysis_type == "Linear Projection"
            and show_colormap_line
            and fractions_colormap is not None
        )
        if use_colormap:
            dx = ox2 - ox1
            dy = oy2 - oy1
            length = np.hypot(dx, dy)
            if length > 0:
                t_values = np.linspace(0, 1, 500)
                trajectory_real = ox1 + t_values * dx
                trajectory_imag = oy1 + t_values * dy

                density_factor = 2
                num_segments = min(
                    len(trajectory_real) * density_factor,
                    len(trajectory_real) - 1,
                )

                if len(fractions_colormap) <= 32:
                    colormap = LinearSegmentedColormap.from_list(
                        "fractions_interp", fractions_colormap, N=256
                    )
                else:
                    colormap = ListedColormap(fractions_colormap)

                vmin, vmax = (
                    colormap_contrast_limits
                    if colormap_contrast_limits
                    else (0, 1)
                )
                segments = []
                segment_colors = []

                for i in range(num_segments):
                    start_idx = int(
                        i * (len(trajectory_real) - 1) / num_segments
                    )
                    end_idx = int(
                        (i + 1) * (len(trajectory_real) - 1) / num_segments
                    )
                    end_idx = min(end_idx, len(trajectory_real) - 1)
                    if i > 0:
                        start_idx = max(0, start_idx - 1)

                    segments.append(
                        [
                            (
                                trajectory_real[start_idx],
                                trajectory_imag[start_idx],
                            ),
                            (
                                trajectory_real[end_idx],
                                trajectory_imag[end_idx],
                            ),
                        ]
                    )

                    t = (
                        start_idx / (len(trajectory_real) - 1)
                        if len(trajectory_real) > 1
                        else 0
                    )
                    segment_colors.append(1.0 - t)

                lc = LineCollection(
                    segments, cmap=colormap, linewidths=line_width, zorder=10
                )
                lc.set_array(np.array(segment_colors))
                if colormap_gamma != 1.0 and vmax > vmin:
                    lc.set_norm(
                        PowerNorm(colormap_gamma, vmin=vmin, vmax=vmax)
                    )
                else:
                    lc.set_clim(vmin, vmax)
                lc.set_alpha(line_alpha)
                with contextlib.suppress(Exception):
                    lc.set_capstyle('butt')
                ax.add_collection(lc)
        else:
            line = ax.plot(
                [ox1, ox2],
                [oy1, oy2],
                color=default_component_color,
                linewidth=line_width,
                alpha=line_alpha,
                zorder=10,
            )[0]
            with contextlib.suppress(Exception):
                line.set_solid_capstyle('butt')

        # Optional first-component fraction histogram overlaid on the line,
        # matching the interactive Components tab.
        fraction_data = settings.get("fraction_data")
        if (
            analysis_type == "Linear Projection"
            and settings.get("show_fraction_histogram")
            and fraction_data is not None
            and fractions_colormap is not None
        ):
            draw_fraction_histogram_overlay(
                ax,
                ox1,
                oy1,
                ox2,
                oy2,
                fraction_data,
                fractions_colormap,
                height=settings.get("histogram_overlay_height", 0.3),
                offset=settings.get("histogram_offset", 0.0),
                alpha=settings.get("histogram_alpha", 0.75),
                contrast_limits=colormap_contrast_limits,
                gamma=colormap_gamma,
            )

    elif num_components >= 3:
        vertices = [(reals[i], imags[i]) for i in range(num_components)]
        vertices.append((reals[0], imags[0]))
        codes = (
            [Path.MOVETO]
            + [Path.LINETO] * (num_components - 1)
            + [Path.CLOSEPOLY]
        )
        path = Path(vertices, codes)
        patch = PathPatch(
            path,
            facecolor="lightgray",
            edgecolor=default_component_color,
            alpha=0.3 * line_alpha,
            linewidth=line_width,
            zorder=9,
        )
        ax.add_patch(patch)

    # 2. Draw dots and labels on top
    for i in range(num_components):
        real, imag = reals[i], imags[i]
        color = colors[i] if i < len(colors) else default_component_color
        name = names[i] if i < len(names) else f"C{i+1}"

        if show_dots:
            ax.plot(
                [real],
                [imag],
                marker='o',
                markersize=8,
                color=color,
                zorder=11,
            )
        if show_labels and name:
            ax.text(
                real,
                imag,
                f" {name}",
                verticalalignment='bottom',
                horizontalalignment='left',
                color=label_color or color,
                fontsize=label_fontsize,
                fontweight=label_fontweight,
                fontstyle=label_fontstyle,
                zorder=12,
            )
