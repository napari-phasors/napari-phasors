"""Derived parameters: formulas on the outputs of the other analysis tabs.

A parameter combines, pixel by pixel, the maps the Components, Phasor
Mapping and FRET tabs made from an image, and its mean intensity, into a
map of its own. Formulas are built from chips: variables, operators and
numbers that can be dragged into place, reordered and dragged out again.
"""

import ast
import contextlib
import keyword
import re

import numpy as np
from napari.layers import Image
from qtpy.QtCore import QMimeData, QSize, Qt, QTimer
from qtpy.QtGui import QColor, QDrag, QPainter, QPen
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ._timelapse import slice_datasets
from ._utils import (
    AutoUpdateMixin,
    HistogramWidget,
    analysis_layer_name,
    analysis_section_stylesheet,
    batched_layer_updates,
    make_section,
    make_trash_button,
    setup_primary_button,
    split_analysis_layer_name,
)
from .components_tab import (
    ABSOLUTE_CONCENTRATION,
    COMPONENT_CARD_STYLE,
    _colormap_from_stored,
    _stored_colormap,
)
from .selection_tab import ClickableFrame

#: Settings key the parameters are stored under, in every analysed layer.
PARAMETERS_SETTINGS_KEY = 'derived_parameters'
#: Metadata key tagging a parameter's layer with its source and formula.
PARAMETER_LAYER_TAG = 'phasor_derived_parameter'
#: Default colormap of a parameter's layers.
PARAMETER_COLORMAP = "turbo"
#: Name of the mean intensity variable.
INTENSITY_LABEL = "Mean intensity"
#: Functions a formula may call, with the chip text that stands for them.
PARAMETER_FUNCTIONS = {
    name: getattr(np, name) for name in ('sqrt', 'log', 'log10', 'exp', 'abs')
}
#: Chip text of operators and functions, by their code in a formula.
OPERATOR_TEXT = {
    '+': '+',
    '-': '−',
    '*': '×',
    '/': '÷',
    '**': '^',
    '(': '(',
    ')': ')',
    'sqrt(': '√(',
    'log(': 'ln(',
    'log10(': 'log₁₀(',
    'exp(': 'exp(',
    'abs(': 'abs(',
}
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
_TOKEN_RE = re.compile(
    r"\s*(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?"
    r"|[^\W\d]\w*\(?|\*\*|[-+*/()])"
)
#: Mime type of a chip being dragged.
CHIP_MIME = 'application/x-napari-phasors-chip'
_VARIABLE_COLOR = QColor(127, 119, 221, 70)
_OPERATOR_COLOR = QColor(128, 128, 128, 55)
_UNKNOWN_COLOR = QColor(226, 75, 74, 90)


def parameter_analysis_label(name):
    """Return the bracket label of a parameter's layer."""
    return f"(Parameter) {name}"


def parse_parameter_analysis_label(label):
    """Return the parameter name of a parameter label, else ``None``."""
    prefix = parameter_analysis_label("")
    if label and label.startswith(prefix) and len(label) > len(prefix):
        return label[len(prefix) :]
    return None


def variable_identifier(label):
    """Return the name a formula uses for the variable *label*.

    ``"Free NADH fraction"`` is ``Free_NADH_fraction``. A name that is not
    a valid identifier on its own, or is a function's, gets a ``v_``.
    """
    name = re.sub(r"\W+", "_", label).strip("_")
    if (
        not name
        or name[0].isdigit()
        or keyword.iskeyword(name)
        or name in PARAMETER_FUNCTIONS
    ):
        name = f"v_{name}"
    return name


def compile_parameter(expression, names):
    """Compile a parameter's formula, or raise ``ValueError``.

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
            or len(node.args) != 1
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


def tokenize_formula(expression):
    """Split a stored formula into its chips' codes.

    A function name keeps its opening parenthesis, as its chip does.
    Text the chips cannot stand for raises ``ValueError``.
    """
    tokens, position = [], 0
    expression = expression.rstrip()
    while position < len(expression):
        match = _TOKEN_RE.match(expression, position)
        if match is None:
            raise ValueError("The formula is not valid.")
        tokens.append(match.group(1))
        position = match.end()
    return tokens


def formula_problem(tokens):
    """Return ``(index, message)`` of a chip sequence's first mistake.

    ``None`` when the chips make a complete formula. *index* is the chip
    the mistake is on, or ``len(tokens)`` when something is missing at the
    end.
    """
    if not tokens:
        return 0, "Add variables and operators to the formula."
    depth, previous = 0, 'start'
    for index, code in enumerate(tokens):
        if code.endswith('('):
            kind = 'open'
        elif code == ')':
            kind = 'close'
        elif code in OPERATOR_TEXT:
            kind = 'operator'
        else:
            kind = 'value'
        after_value = previous in ('value', 'close')
        if kind in ('value', 'open') and after_value:
            return index, "An operator is missing between two values."
        if kind == 'operator' and not after_value and code != '-':
            return index, "An operator needs a value before it."
        if kind == 'close' and depth == 0:
            return index, "This ')' has no '(' to close."
        if kind == 'close' and not after_value:
            return index, "A ')' needs a value before it."
        depth += kind == 'open'
        depth -= kind == 'close'
        previous = kind
    if previous not in ('value', 'close'):
        return len(tokens) - 1, "The formula ends with an operator."
    if depth:
        return len(tokens), f"{depth} parenthesis left open."
    return None


def _number_text(code):
    """Return *code* if it is a number, else ``None``."""
    try:
        float(code)
    except ValueError:
        return None
    return code


class _ChipDelegate(QStyledItemDelegate):
    """Paint a chip as a rounded tag in its own colour."""

    def paint(self, painter, option, index):
        """Draw the chip, outlined when it is selected."""
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        rect = option.rect.adjusted(1, 1, -1, -1)
        selected = bool(option.state & QStyle.State_Selected)
        painter.setPen(
            QPen(option.palette.highlight().color(), 1.5)
            if selected
            else Qt.NoPen
        )
        painter.setBrush(index.data(Qt.BackgroundRole))
        painter.drawRoundedRect(rect, 5, 5)
        painter.setPen(option.palette.text().color())
        painter.drawText(rect, Qt.AlignCenter, index.data())
        painter.restore()


class ChipList(QListWidget):
    """A wrapping row of chips that can be dragged.

    The palette only gives chips away; the formula row also takes them,
    reorders its own and drops the ones dragged out of it.
    """

    def __init__(self, editable, parent=None):
        """Create a chip row; *editable* makes it the formula row."""
        super().__init__(parent)
        self.editable = editable
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QListView.Adjust)
        self.setSpacing(3)
        self.setMovement(QListView.Static)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setItemDelegate(_ChipDelegate(self))
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(editable)
        self.setDragDropMode(
            QAbstractItemView.DragDrop
            if editable
            else QAbstractItemView.DragOnly
        )
        # The formula is a dashed box chips are dropped in; the palette
        # has no frame.
        self.setStyleSheet(
            "QListWidget { background: transparent;"
            + (
                " border: 1px dashed rgba(128, 128, 128, 0.7);"
                " border-radius: 4px; }"
                if editable
                else " border: none; }"
            )
        )
        #: Shown in the empty formula.
        self.placeholder = ""
        #: Called with ``(row, code)`` or ``(row, from_row)`` on a drop.
        self.on_insert = None
        self.on_move = None
        self.on_remove = None
        self._dropped_inside = False
        #: Row a dragged chip would be dropped at, marked while dragging.
        self.marker_row = None

    def add_chip(self, text, code, color, tooltip=""):
        """Append a chip showing *text* for the formula *code*."""
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, code)
        item.setBackground(color)
        item.setToolTip(tooltip)
        item.setSizeHint(
            QSize(self.fontMetrics().horizontalAdvance(text) + 16, 24)
        )
        self.addItem(item)
        return item

    def fit_height(self):
        """Grow or shrink to show every row of chips."""
        self.doItemsLayout()
        bottom = 28
        for row in range(self.count()):
            bottom = max(bottom, self.visualItemRect(self.item(row)).bottom())
        self.setFixedHeight(bottom + 8)

    def resizeEvent(self, event):
        """Rewrap the chips to the new width."""
        super().resizeEvent(event)
        self.fit_height()

    def showEvent(self, event):
        """Fit the chips once they can be laid out."""
        super().showEvent(event)
        self.fit_height()

    def startDrag(self, supported_actions):
        """Drag the current chip; one dragged out of the formula goes."""
        item = self.currentItem()
        if item is None:
            return
        mime = QMimeData()
        payload = (
            f"move:{self.row(item)}"
            if self.editable
            else f"insert:{item.data(Qt.UserRole)}"
        )
        mime.setData(CHIP_MIME, payload.encode())
        drag = QDrag(self)
        drag.setMimeData(mime)
        self._dropped_inside = False
        self._exec_drag(drag)
        if self.editable and not self._dropped_inside and self.on_remove:
            self.on_remove(self.row(item))

    @staticmethod
    def _exec_drag(drag):
        """Run *drag* (replaced in tests, where a drag cannot be done)."""
        drag.exec(Qt.MoveAction | Qt.CopyAction)

    def dragEnterEvent(self, event):
        """Accept chips, and mark where one would land."""
        if not event.mimeData().hasFormat(CHIP_MIME):
            event.ignore()
            return
        event.acceptProposedAction()
        row = self.drop_row(event.pos())
        if row != self.marker_row:
            self.marker_row = row
            self.viewport().update()

    dragMoveEvent = dragEnterEvent

    def dragLeaveEvent(self, event):
        """Stop marking a drop place once the chip leaves the formula."""
        self.marker_row = None
        self.viewport().update()
        super().dragLeaveEvent(event)

    def marker_line(self):
        """Return the ``(x, top, bottom)`` of the drop marker, or ``None``."""
        if self.marker_row is None:
            return None
        if self.count() == 0:
            return 4, 4, 26
        if self.marker_row < self.count():
            rect = self.visualItemRect(self.item(self.marker_row))
            return rect.left() - 2, rect.top(), rect.bottom()
        rect = self.visualItemRect(self.item(self.count() - 1))
        return rect.right() + 2, rect.top(), rect.bottom()

    def paintEvent(self, event):
        """Draw the chips, the empty formula's hint and the drop marker."""
        super().paintEvent(event)
        line = self.marker_line()
        if line is None and (self.count() or not self.placeholder):
            return
        painter = QPainter(self.viewport())
        if self.count() == 0 and self.placeholder:
            painter.setPen(QColor(128, 128, 128))
            painter.drawText(
                self.viewport().rect(), Qt.AlignCenter, self.placeholder
            )
        if line is not None:
            x, top, bottom = line
            painter.setPen(QPen(QColor(30, 144, 255), 2))
            painter.drawLine(x, top, x, bottom)
        painter.end()

    def drop_row(self, position):
        """Return the row a chip dropped at *position* goes to."""
        item = self.itemAt(position)
        if item is None:
            return self.count()
        rect = self.visualItemRect(item)
        row = self.row(item)
        return row + 1 if position.x() > rect.center().x() else row

    def dropEvent(self, event):
        """Insert a palette chip, or move one of this row's chips."""
        payload = bytes(event.mimeData().data(CHIP_MIME)).decode()
        action, _, value = payload.partition(':')
        row = self.drop_row(event.pos())
        self.marker_row = None
        self._dropped_inside = True
        if action == 'move' and self.on_move:
            self.on_move(int(value), row)
        elif action == 'insert' and self.on_insert:
            self.on_insert(row, value)
        event.acceptProposedAction()

    def keyPressEvent(self, event):
        """Delete or Backspace removes the selected chip."""
        if (
            self.editable
            and event.key() in (Qt.Key_Delete, Qt.Key_Backspace)
            and self.currentRow() >= 0
            and self.on_remove
        ):
            self.on_remove(self.currentRow())
            return
        super().keyPressEvent(event)


class ParametersWidget(AutoUpdateMixin, QWidget):
    """Tab of the derived parameters of the analysed images."""

    def __init__(self, viewer, parent=None):
        """Build the tab for *viewer*, inside the plotter *parent*."""
        super().__init__()
        self.viewer = viewer
        self.parent_widget = parent
        #: The parameters, each ``{'name', 'expression', 'show', 'display'}``.
        self.parameters = []
        self._cards = []
        self._selected = None
        self._computing = False
        self._restoring = False
        self._updating_linked_layers = False
        #: ``{variable: label}`` of the variables offered by the palette.
        self._labels = {}
        #: ``{parameter name: problem}`` met when it was last computed.
        self._run_problems = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.recompute)
        self.setup_ui()
        self.histogram_widget = HistogramWidget(
            xlabel="Value",
            ylabel="Pixel count",
            bins=150,
            default_colormap_name=PARAMETER_COLORMAP,
            range_slider_enabled=True,
            range_label_prefix="Range",
            range_factor=1000,
            viewer=self.viewer,
            parent=self,
        )
        self.histogram_widget.rangeChanged.connect(self._on_range_changed)
        self.viewer.layers.events.inserted.connect(self._schedule)
        self.viewer.layers.events.removed.connect(self._schedule)

    # ------------------------------------------------------------------ UI

    def setup_ui(self):
        """Build the parameter cards and the formula builder."""
        root = QVBoxLayout(self)
        self.setStyleSheet(analysis_section_stylesheet())
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        root.addWidget(scroll)
        # Pinned under the scroll area, like every analysis tab's run button.
        self.calculate_button = QPushButton("Calculate Parameters")
        self.calculate_button.setMinimumHeight(34)
        self._refresh_run_button = setup_primary_button(
            self.calculate_button,
            self.calculation_problem,
            self.calculate,
            ready_tooltip="Compute every edited parameter on the selected "
            "images.",
        )
        root.addWidget(
            self._build_run_row(
                self.calculate_button,
                self.calculation_problem,
                self.calculate,
                "Compute a parameter as soon as its name or formula is "
                "edited into a valid one.",
            )
        )
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        box, box_layout = make_section("Parameters")
        intro = QLabel(
            "Formulas combining, pixel by pixel, the outputs of the "
            "Components, Phasor Mapping and FRET tabs and the mean "
            "intensity. Each parameter is a layer on every selected image."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: gray; font-size: 11px;")
        box_layout.addWidget(intro)
        self._cards_layout = QVBoxLayout()
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.addLayout(self._cards_layout)
        self.add_parameter_btn = QPushButton("+ Add parameter")
        self.add_parameter_btn.clicked.connect(lambda: self.add_parameter())
        box_layout.addWidget(self.add_parameter_btn)
        layout.addWidget(box)

        self.formula_box, formula_layout = make_section("Formula")
        self.formula_chips = ChipList(editable=True)
        self.formula_chips.placeholder = (
            "Click or drag variables and operators here"
        )
        self.formula_chips.setToolTip(
            "Drag chips to reorder them, or out of the formula to remove "
            "them. Delete removes the selected chip."
        )
        self.formula_chips.on_insert = self._insert_chip
        self.formula_chips.on_move = self._move_chip
        self.formula_chips.on_remove = self._remove_chip
        formula_layout.addWidget(self.formula_chips)
        self.formula_status = QLabel()
        self.formula_status.setWordWrap(True)
        formula_layout.addWidget(self.formula_status)

        self._palettes = {}
        for group in ("Components", "Phasor Mapping", "FRET", "Intensity"):
            label = QLabel(group)
            label.setStyleSheet("color: gray; font-size: 11px;")
            palette = ChipList(editable=False)
            palette.itemClicked.connect(self._append_palette_chip)
            formula_layout.addWidget(label)
            formula_layout.addWidget(palette)
            self._palettes[group] = (label, palette)
        operators_label = QLabel("Operators and numbers")
        operators_label.setStyleSheet("color: gray; font-size: 11px;")
        formula_layout.addWidget(operators_label)
        self.operator_palette = ChipList(editable=False)
        for code, text in OPERATOR_TEXT.items():
            self.operator_palette.add_chip(text, code, _OPERATOR_COLOR)
        self.operator_palette.add_chip("123…", "number", _OPERATOR_COLOR)
        self.operator_palette.itemClicked.connect(self._append_palette_chip)
        formula_layout.addWidget(self.operator_palette)
        hint = QLabel(
            "Click a chip to add it at the end of the formula, or drag it to "
            "the place it goes."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray; font-size: 11px;")
        formula_layout.addWidget(hint)
        layout.addWidget(self.formula_box)
        layout.addStretch()
        self._refresh_palette()
        self._show_formula()

    def _make_card(self, index):
        """Add the card of the parameter at *index*."""
        frame = ClickableFrame()
        frame.setObjectName("componentCard")
        frame.setStyleSheet(COMPONENT_CARD_STYLE)
        frame.setCursor(Qt.PointingHandCursor)
        card_layout = QVBoxLayout(frame)
        card_layout.setContentsMargins(8, 6, 8, 6)
        card_layout.setSpacing(4)

        top = QHBoxLayout()
        number = QLabel()
        number.setStyleSheet("font-weight: 600;")
        number.setMinimumWidth(18)
        top.addWidget(number)
        name_edit = QLineEdit()
        name_edit.setPlaceholderText("Parameter name")
        top.addWidget(name_edit, 1)
        remove_button = make_trash_button(
            "Remove this parameter and its layers."
        )
        top.addWidget(remove_button)
        card_layout.addLayout(top)

        equation = QLabel()
        equation.setWordWrap(True)
        card_layout.addWidget(equation)
        checkbox = QCheckBox("Show in histogram and statistics")
        card_layout.addWidget(checkbox)
        self._cards_layout.addWidget(frame)

        card = {
            'frame': frame,
            'number': number,
            'name_edit': name_edit,
            'equation': equation,
            'checkbox': checkbox,
            'remove_button': remove_button,
        }
        self._cards.append(card)
        frame.clicked.connect(lambda c=card: self.select(self._cards.index(c)))
        name_edit.cursorPositionChanged.connect(
            lambda *_, c=card: self._select_if_other(self._cards.index(c))
        )
        remove_button.clicked.connect(
            lambda _=False, c=card: self.remove_parameter(self._cards.index(c))
        )
        name_edit.textEdited.connect(lambda _=None: self._refresh_apply())
        name_edit.editingFinished.connect(self.request_autoupdate)
        checkbox.toggled.connect(
            lambda checked, c=card: self._set_shown(
                self._cards.index(c), checked
            )
        )

    def _rebuild_cards(self):
        """Make one card per parameter, in order."""
        for card in self._cards:
            card['frame'].setParent(None)
            card['frame'].deleteLater()
        self._cards = []
        for index in range(len(self.parameters)):
            self._make_card(index)
        self._refresh_cards()

    def _refresh_cards(self):
        """Show each parameter's name, equation and state on its card."""
        for index, (entry, card) in enumerate(
            zip(self.parameters, self._cards, strict=True)
        ):
            card['number'].setText(f"{index + 1}.")
            problem = (
                self._problem(entry['expression'], entry['name'])
                if entry['expression']
                else None
            )
            text = self.readable(entry['expression']) or "No formula yet"
            note = problem or (
                "Not computed yet: click Calculate Parameters."
                if self._pending(index)
                else ""
            )
            card['equation'].setText(
                f"= {text}" + (f"\n{note}" if note else "")
            )
            card['equation'].setStyleSheet(
                "color: #cc0000;"
                if problem
                else "color: #e67e22;" if note else "color: gray;"
            )
            card['checkbox'].blockSignals(True)
            card['checkbox'].setChecked(bool(entry.get('show')))
            card['checkbox'].blockSignals(False)
            card['frame'].setProperty(
                'selected', 'true' if index == self._selected else 'false'
            )
            card['frame'].style().unpolish(card['frame'])
            card['frame'].style().polish(card['frame'])

    def _refresh_palette(self):
        """List the variables of the selected images, by the tab of origin."""
        groups = {}
        for source in self._sources():
            for name, (label, group, _data) in self._variables(source).items():
                groups.setdefault(group, {})[name] = label
        self._labels = {
            name: label
            for found in groups.values()
            for name, label in found.items()
        }
        for group, (label, palette) in self._palettes.items():
            found = groups.get(group, {})
            palette.clear()
            for name, text in found.items():
                palette.add_chip(
                    text, name, _VARIABLE_COLOR, f"In formulas: {name}"
                )
            palette.fit_height()
            label.setVisible(bool(found))
            palette.setVisible(bool(found))
        self.operator_palette.fit_height()

    def _show_formula(self):
        """Show the selected parameter's draft formula as chips."""
        entry = self._entry()
        self.formula_box.setVisible(entry is not None)
        if entry is None:
            return
        tokens = self._tokens(entry)
        problem = formula_problem(tokens)
        bad = problem[0] if problem else -1
        self.formula_chips.clear()
        for index, code in enumerate(tokens):
            text, color = self._chip_look(code)
            if index == bad:
                color = _UNKNOWN_COLOR
            self.formula_chips.add_chip(text, code, color, code)
        self.formula_chips.fit_height()
        self._refresh_apply()

    def _draft(self, entry):
        """Return the formula being edited for *entry*."""
        return entry.get('draft', entry['expression'])

    def _draft_name(self, index=None):
        """Return the name typed on the card at *index* (default: selected)."""
        index = self._selected if index is None else index
        return self._cards[index]['name_edit'].text().strip()

    def _pending(self, index):
        """Return whether the card at *index* has edits not applied yet."""
        entry = self.parameters[index]
        # A parameter never computed is waiting even before it is edited.
        return (
            not entry['name']
            or self._draft(entry) != entry['expression']
            or self._draft_name(index) != entry['name']
        )

    def _edit_problem(self, index):
        """Return why the edits of the card at *index* cannot be computed."""
        entry = self.parameters[index]
        name = self._draft_name(index)
        if not name:
            return "Give the parameter a name."
        if any(
            self._draft_name(other) == name
            for other in range(len(self.parameters))
            if other != index
        ):
            return f"'{name}' is the name of another parameter."
        return self._problem(self._draft(entry))

    def calculation_problem(self):
        """Return why the edited parameters cannot be computed, or ``None``."""
        if not self.parameters:
            return "Add a parameter first."
        for index in range(len(self.parameters)):
            if not self._pending(index):
                continue
            problem = self._edit_problem(index)
            if problem is not None:
                label = self._draft_name(index) or f"Parameter {index + 1}"
                return f"{label}: {problem}"
        return None

    def _refresh_apply(self):
        """Show the selected formula's mistake, and the run button's state."""
        self._refresh_run_button()
        entry = self._entry()
        if entry is None:
            return
        name = self._draft_name()
        self.formula_box.setTitle(f"Formula of {name or 'the new parameter'}")
        problem = self._edit_problem(self._selected)
        self.formula_status.setVisible(problem is not None)
        self.formula_status.setText(problem or "")
        # An empty formula is not a mistake yet.
        self.formula_status.setStyleSheet(
            "color: #cc0000;" if self._draft(entry) else "color: gray;"
        )

    def _chip_look(self, code):
        """Return the text and colour of the chip standing for *code*."""
        if code in OPERATOR_TEXT or _number_text(code) is not None:
            return OPERATOR_TEXT.get(code, code), _OPERATOR_COLOR
        if code in self._labels:
            return self._labels[code], _VARIABLE_COLOR
        return code, _UNKNOWN_COLOR

    def readable(self, expression):
        """Return *expression* written with the variables' labels."""
        try:
            tokens = tokenize_formula(expression)
        except ValueError:
            return expression
        return " ".join(self._chip_look(code)[0] for code in tokens)

    # ------------------------------------------------------------- editing

    def _entry(self, index=None):
        """Return the parameter at *index* (default: the selected one)."""
        index = self._selected if index is None else index
        if index is None or not 0 <= index < len(self.parameters):
            return None
        return self.parameters[index]

    def _tokens(self, entry):
        """Return the chips' codes of *entry*'s draft formula."""
        try:
            return tokenize_formula(self._draft(entry))
        except ValueError:
            return []

    def _problem(self, expression, name=None):
        """Return why *expression* cannot be computed, or ``None``.

        *name* adds what went wrong when the parameter of that name was
        last computed.
        """
        try:
            tokens = tokenize_formula(expression)
        except ValueError as error:
            return str(error)
        problem = formula_problem(tokens)
        if problem is not None:
            return problem[1]
        try:
            compile_parameter(expression, list(self._labels))
        except ValueError as error:
            return str(error)
        return self._run_problems.get(name)

    def add_parameter(self):
        """Add an empty parameter, select it and return it.

        It is computed once it has a name and a formula, by Calculate
        Parameters (or as soon as it is valid, with Autoupdate on).
        """
        entry = {'name': "", 'expression': "", 'show': False}
        self.parameters.append(entry)
        self._make_card(len(self.parameters) - 1)
        self.select(len(self.parameters) - 1)
        self._cards[-1]['name_edit'].setFocus()
        return entry

    def calculate(self):
        """Compute every parameter with its edited name and formula."""
        if self.calculation_problem() is not None:
            return
        for index, entry in enumerate(self.parameters):
            entry['name'] = self._draft_name(index)
            entry['expression'] = entry.pop('draft', entry['expression'])
        self.recompute()

    def remove_parameter(self, index):
        """Remove the parameter at *index* and its layers."""
        self.parameters.pop(index)
        card = self._cards.pop(index)
        card['frame'].setParent(None)
        card['frame'].deleteLater()
        if self._selected == index:
            self._selected = None
        elif self._selected is not None and self._selected > index:
            self._selected -= 1
        self._refresh_cards()
        self._show_formula()
        self.recompute()

    def select(self, index):
        """Edit the formula of the parameter at *index*."""
        self._selected = index
        self._refresh_cards()
        self._show_formula()

    def _select_if_other(self, index):
        """Select the card whose name is being edited."""
        if index != self._selected:
            self.select(index)

    def _set_shown(self, index, checked):
        """Plot or stop plotting a parameter."""
        self.parameters[index]['show'] = bool(checked)
        self._store()
        self.update_histogram()

    def _set_tokens(self, tokens):
        """Make *tokens* the selected parameter's draft formula."""
        entry = self._entry()
        entry['draft'] = " ".join(tokens)
        self._show_formula()
        self._refresh_cards()
        self.request_autoupdate()

    def _insert_chip(self, row, code):
        """Insert the chip *code* at *row* of the formula."""
        if code == 'number':
            text, accepted = QInputDialog.getText(self, "Number", "Value:")
            code = _number_text(text.strip()) if accepted else None
            if code is None:
                return
        tokens = self._tokens(self._entry())
        tokens.insert(row, code)
        self._set_tokens(tokens)

    def _move_chip(self, source, row):
        """Move the formula's chip at *source* to *row*."""
        tokens = self._tokens(self._entry())
        code = tokens.pop(source)
        tokens.insert(row - 1 if source < row else row, code)
        self._set_tokens(tokens)

    def _remove_chip(self, row):
        """Remove the formula's chip at *row*."""
        tokens = self._tokens(self._entry())
        tokens.pop(row)
        self._set_tokens(tokens)

    def _append_palette_chip(self, item):
        """Add a clicked palette chip at the end of the formula."""
        self._insert_chip(
            len(self._tokens(self._entry())), item.data(Qt.UserRole)
        )

    # ---------------------------------------------------------- variables

    def _sources(self):
        """Return the selected image layers."""
        if self.parent_widget is None:
            return []
        return list(self.parent_widget.get_selected_layers())

    def _variables(self, source):
        """Return ``{name: (label, tab, values)}`` of *source*'s outputs.

        The values are the outputs as computed, before any histogram range
        clipped them. Every output is watched, so a parameter follows a
        re-run of the analysis it uses.
        """
        found = {}

        def add(label, group, layer, values):
            values = np.asarray(values, dtype=float)
            if values.shape != np.shape(source.data):
                return
            found[variable_identifier(label)] = (label, group, values)
            if layer is not None:
                # Connecting a handler that is connected already is a no-op.
                layer.events.data.connect(self._schedule)

        components = getattr(self.parent_widget, 'components_tab', None)
        if components is not None:
            names = list(
                components._get_component_names_from_fraction_layers()
            )
            _first, second = components._linear_projection_component_names()
            if second is not None and second not in names:
                names.append(second)
            for name in names:
                layers, invert = components._resolve_histogram_component(name)
                layer = layers.get(source.name)
                if layer is None:
                    continue
                tag = layer.metadata.get('phasor_component_fraction') or {}
                kind = (
                    "concentration"
                    if tag.get('analysis_type') == ABSOLUTE_CONCENTRATION
                    else "fraction"
                )
                values = np.asarray(
                    layer.metadata.get('fraction_data_original', layer.data),
                    dtype=float,
                )
                add(
                    f"{name} {kind}",
                    "Components",
                    layer,
                    1.0 - values if invert else values,
                )
        for layer in self.viewer.layers:
            if not isinstance(layer, Image):
                continue
            mapping = layer.metadata.get('phasor_mapping_output')
            fret = layer.metadata.get('phasor_fret_output')
            if isinstance(mapping, dict) and (
                mapping.get('source_layer') == source.name
            ):
                add(
                    mapping.get('output_type'),
                    "Phasor Mapping",
                    layer,
                    layer.metadata.get('mapping_data_original', layer.data),
                )
            elif isinstance(fret, dict) and (
                fret.get('source_layer') == source.name
            ):
                add(
                    "FRET efficiency",
                    "FRET",
                    layer,
                    layer.metadata.get('fret_data_original', layer.data),
                )
        add(INTENSITY_LABEL, "Intensity", None, source.data)
        return found

    # ------------------------------------------------------------- compute

    def _schedule(self, _event=None):
        """Compute again shortly, once a burst of changes is over."""
        if not self._computing:
            self._timer.start()

    def recompute(self):
        """Compute every parameter on every selected image and show it.

        A parameter that cannot be computed on an image (it uses an output
        that image does not have) keeps no layer there, and its card says
        why. Layers of parameters that are gone are removed.
        """
        if self._computing:
            return
        self._computing = True
        try:
            self._refresh_palette()
            self._run_problems = {}
            sources = self._sources()
            shown = set()
            with batched_layer_updates(self.viewer):
                for source in sources:
                    variables = {
                        name: values
                        for name, (_l, _g, values) in self._variables(
                            source
                        ).items()
                    }
                    for entry in self.parameters:
                        if (
                            not entry['name']
                            or self._problem(entry['expression']) is not None
                        ):
                            continue
                        code = compile_parameter(
                            entry['expression'], list(self._labels)
                        )
                        try:
                            data = evaluate_parameter(
                                code, variables, np.shape(source.data)
                            )
                        except NameError as error:
                            self._run_problems[entry['name']] = (
                                f"{source.name} has no "
                                f"{self._labels.get(error.name, error.name)}."
                            )
                            continue
                        except (TypeError, ValueError) as error:
                            self._run_problems[entry['name']] = str(error)
                            continue
                        shown.add(id(self._put_layer(source, entry, data)))
                names = {source.name for source in sources}
                for layer in list(self.viewer.layers):
                    tag = layer.metadata.get(PARAMETER_LAYER_TAG)
                    if (
                        isinstance(tag, dict)
                        and tag.get('source_layer') in names
                        and id(layer) not in shown
                    ):
                        self.viewer.layers.remove(layer)
            self._store()
            self._refresh_cards()
            self._refresh_apply()
            self.update_histogram()
        finally:
            self._computing = False

    def _find_layer(self, source_name, name):
        """Return *source_name*'s layer of the parameter *name*, if any."""
        for layer in self.viewer.layers:
            tag = layer.metadata.get(PARAMETER_LAYER_TAG)
            if (
                isinstance(tag, dict)
                and tag.get('source_layer') == source_name
                and tag.get('name') == name
            ):
                return layer
        return None

    @staticmethod
    def _robust_limits(values):
        """Return a display range leaving out the extreme pixels.

        A ratio explodes where its divisor is close to zero, and a few such
        pixels would otherwise make every other one look the same.
        """
        valid = values[np.isfinite(values)]
        if valid.size == 0:
            return 0.0, 1.0
        low, high = np.percentile(valid, (0.5, 99.5))
        if high <= low:
            high = low + max(abs(low) * 0.01, 1e-6)
        return float(low), float(high)

    def _put_layer(self, source, entry, data):
        """Create or update *source*'s layer of the parameter *entry*."""
        tag = {
            'source_layer': source.name,
            'name': entry['name'],
            'expression': entry['expression'],
        }
        layer = self._find_layer(source.name, entry['name'])
        if layer is not None:
            previous = layer.metadata.get(PARAMETER_LAYER_TAG) or {}
            self._updating_linked_layers = True
            try:
                layer.data = data
                if previous.get('expression') != entry['expression']:
                    limits = self._robust_limits(data)
                    layer.contrast_limits_range = limits
                    layer.contrast_limits = limits
            finally:
                self._updating_linked_layers = False
        else:
            name = analysis_layer_name(
                parameter_analysis_label(entry['name']), source.name
            )
            display = entry.get('display') or {}
            colormap = (
                _colormap_from_stored(display, name) or PARAMETER_COLORMAP
            )
            limits = self._robust_limits(data)
            if (
                display.get('contrast_limits')
                and display.get('expression') == entry['expression']
            ):
                limits = tuple(display['contrast_limits'])
            with contextlib.suppress(KeyError, ValueError):
                self.viewer.layers.remove(self.viewer.layers[name])
            layer = self.viewer.add_image(
                data,
                name=name,
                scale=source.scale,
                units=source.units,
                colormap=colormap,
                contrast_limits=limits,
            )
            if display.get('gamma') is not None:
                layer.gamma = display['gamma']
            layer.events.colormap.connect(self._on_display_changed)
            layer.events.contrast_limits.connect(self._on_display_changed)
            layer.events.gamma.connect(self._on_display_changed)
        layer.metadata[PARAMETER_LAYER_TAG] = tag
        layer.metadata['parameter_data_original'] = data
        return layer

    def _on_display_changed(self, event):
        """Share a parameter layer's display with its other layers."""
        if not self._updating_linked_layers:
            self._share_display(event.source)
            self.update_histogram()

    def _share_display(self, layer):
        """Give *layer*'s display to its parameter's other layers, and keep it."""
        tag = layer.metadata.get(PARAMETER_LAYER_TAG) or {}
        entry = next(
            (e for e in self.parameters if e['name'] == tag.get('name')),
            None,
        )
        if entry is None:
            return
        self._updating_linked_layers = True
        try:
            for other in self.viewer.layers:
                other_tag = other.metadata.get(PARAMETER_LAYER_TAG) or {}
                if other is layer or other_tag.get('name') != entry['name']:
                    continue
                other.colormap = layer.colormap
                other.gamma = layer.gamma
                other.contrast_limits = layer.contrast_limits
        finally:
            self._updating_linked_layers = False
        colormap_name, colormap_colors = _stored_colormap(layer.colormap)
        entry['display'] = {
            'colormap_name': colormap_name,
            'colormap_colors': colormap_colors,
            'contrast_limits': [float(v) for v in layer.contrast_limits],
            'gamma': float(layer.gamma),
            'expression': entry['expression'],
        }
        self._store()

    # ------------------------------------------------------------ settings

    def _store(self):
        """Keep the parameters in the settings of every selected image."""
        if self._restoring or self.parent_widget is None:
            return
        # Images never given a parameter are left without the key.
        sources = [
            source
            for source in self._sources()
            if self.parameters
            or PARAMETERS_SETTINGS_KEY
            in (source.metadata.get('settings') or {})
        ]
        if sources:
            self.parent_widget.commit_analysis_settings(
                {
                    PARAMETERS_SETTINGS_KEY: {
                        'parameters': [
                            {k: v for k, v in e.items() if k != 'draft'}
                            for e in self.parameters
                            if e['name']
                        ]
                    }
                },
                layers=sources,
            )

    def _on_image_layer_changed(self):
        """Show the parameters stored with the primary image."""
        layer = (
            self.parent_widget.get_primary_layer()
            if self.parent_widget is not None
            else None
        )
        block = ((layer.metadata.get('settings') or {}) if layer else {}).get(
            PARAMETERS_SETTINGS_KEY
        ) or {}
        stored = block.get('parameters')
        if not isinstance(stored, list):
            return
        self._restoring = True
        try:
            self.parameters = [
                {
                    'name': str(e.get('name') or f"Parameter {i + 1}"),
                    'expression': str(e.get('expression') or ""),
                    'show': bool(e.get('show')),
                    **({'display': e['display']} if e.get('display') else {}),
                }
                for i, e in enumerate(stored)
                if isinstance(e, dict)
            ]
            self._selected = 0 if self.parameters else None
            self._rebuild_cards()
            self._show_formula()
        finally:
            self._restoring = False
        self._schedule()

    def on_layer_selection_changed(self):
        """Compute the parameters on the images now selected."""
        self._schedule()

    def rename_layer(self, old_name, new_name):
        """Follow a renamed source image."""
        for layer in self.viewer.layers:
            tag = layer.metadata.get(PARAMETER_LAYER_TAG)
            if isinstance(tag, dict) and tag.get('source_layer') == old_name:
                old_layer_name = layer.name
                tag['source_layer'] = new_name
                layer.name = analysis_layer_name(
                    split_analysis_layer_name(layer.name)[1], new_name
                )
                self.histogram_widget.rename_dataset(
                    old_layer_name, layer.name
                )

    # ----------------------------------------------------------- histogram

    def _shown_layers(self):
        """Return ``[(entry, {source name: layer})]`` of plotted parameters."""
        sources = {source.name for source in self._sources()}
        shown = []
        for entry in self.parameters:
            if not entry.get('show'):
                continue
            layers = {}
            for layer in self.viewer.layers:
                tag = layer.metadata.get(PARAMETER_LAYER_TAG) or {}
                if tag.get('name') == entry['name'] and (
                    tag.get('source_layer') in sources
                ):
                    layers[tag['source_layer']] = layer
            if layers:
                shown.append((entry, layers))
        return shown

    def update_histogram(self, update_bounds=True):
        """Plot the checked parameters of the selected images."""
        histogram = self.histogram_widget
        shown = self._shown_layers()
        if not shown:
            histogram.xlabel = "Value"
            histogram.clear()
            histogram.show()
            return
        per_layer, sources, series, colormaps = {}, {}, {}, {}
        for entry, layers in shown:
            for source, layer in layers.items():
                per_layer[layer.name] = np.asarray(layer.data, dtype=float)
                sources[layer.name] = source
                series[layer.name] = entry['name']
            first = next(iter(layers.values()))
            colormaps[entry['name']] = (
                first.colormap.colors,
                list(first.contrast_limits),
                first.gamma,
            )
        primary = next(iter(shown[0][1].values()))
        histogram.xlabel = shown[0][0]['name'] if len(shown) == 1 else "Value"
        histogram._range_label_prefix = f"{histogram.xlabel} range"
        histogram.range_label.setText(f"{histogram.xlabel} range:")
        if update_bounds:
            pooled = np.concatenate([d.ravel() for d in per_layer.values()])
            pooled = pooled[np.isfinite(pooled)]
            if pooled.size:
                low, high = float(pooled.min()), float(pooled.max())
                if high <= low:
                    high = low + 0.01
                magnitude = max(abs(low), abs(high))
                histogram.range_factor = float(
                    10.0 ** np.floor(np.log10(1e6 / magnitude))
                )
                limits = primary.contrast_limits
                histogram.set_range(
                    max(low, limits[0]),
                    min(high, limits[1]),
                    slider_min=low,
                    slider_max=high,
                )
        histogram.update_colormap(
            colormap_colors=primary.colormap.colors,
            contrast_limits=list(primary.contrast_limits),
            gamma=primary.gamma,
        )
        histogram.set_dataset_sources(sources)
        histogram.set_dataset_series(series, colormaps=colormaps)
        frame_context = getattr(self.parent_widget, 'frame_context', None)
        histogram.set_frame_source(frame_context, per_layer)
        per_layer = slice_datasets(frame_context, per_layer)
        if len(per_layer) > 1:
            histogram.update_multi_data(per_layer)
        else:
            label, data = next(iter(per_layer.items()))
            histogram.update_data(data, label=label)
        histogram.show()

    def _on_range_changed(self, low, high):
        """Show the plotted parameters' layers over the slider's range."""
        for _entry, layers in self._shown_layers():
            first = next(iter(layers.values()))
            self._updating_linked_layers = True
            try:
                first.contrast_limits = [low, high]
            finally:
                self._updating_linked_layers = False
            self._share_display(first)
        self.update_histogram(update_bounds=False)

    def refresh_for_frame_change(self):
        """Re-feed the histogram after the displayed frame changed."""
        if self._shown_layers():
            self.update_histogram(update_bounds=False)
