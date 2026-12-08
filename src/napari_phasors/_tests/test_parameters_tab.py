from unittest.mock import patch

import numpy as np
import pytest
from napari.layers import Image
from qtpy.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt
from qtpy.QtGui import QDragLeaveEvent, QDropEvent, QKeyEvent

from napari_phasors._tests.test_components_tab import (
    _setup_components,
    _setup_linear_projection,
)
from napari_phasors._utils import analysis_layer_name
from napari_phasors.parameters_tab import (
    CHIP_MIME,
    PARAMETER_LAYER_TAG,
    PARAMETERS_SETTINGS_KEY,
    ChipList,
    compile_parameter,
    evaluate_parameter,
    formula_problem,
    parse_parameter_analysis_label,
    tokenize_formula,
    variable_identifier,
)

RATIO = ["Component_1_fraction", "/", "Component_2_fraction"]


def _pname(layer, name):
    """Name of *layer*'s layer of the parameter *name*."""
    return analysis_layer_name(f"(Parameter) {name}", layer.name)


def _type_chips(tab, codes):
    """Add *codes* at the end of the selected parameter's formula."""
    for code in codes:
        tab._insert_chip(len(tab._tokens(tab._entry())), code)


def _name(card, name):
    """Type *name* on a parameter card, as the user does."""
    card['name_edit'].setText(name)
    card['name_edit'].textEdited.emit(name)


def _new_parameter(tab, name, codes):
    """Add, name, write and apply a parameter; return it."""
    entry = tab.add_parameter()
    _name(tab._cards[-1], name)
    _type_chips(tab, codes)
    tab.calculate()
    return entry


def _drop(chips, payload, position):
    """Drop a chip with *payload* on *chips* at *position*."""
    mime = QMimeData()
    mime.setData(CHIP_MIME, payload.encode())
    event = QDropEvent(
        QPointF(position),
        Qt.MoveAction,
        mime,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    chips.dropEvent(event)


def _tab_with_projection(make_viewer_model):
    """Return a plotter whose image has a Linear Projection run."""
    viewer, layer, parent, comp = _setup_components(make_viewer_model)
    _setup_linear_projection(comp)
    tab = parent.parameters_tab
    parent.tab_widget.setCurrentWidget(tab)
    tab.recompute()
    return viewer, layer, parent, tab


def test_formula_helpers():
    """Formulas are compiled safely, split into chips and checked."""
    names = ['f1', 'f2']
    f1 = np.array([0.25, 0.5, 1.0])
    f2 = np.array([0.75, 0.5, 0.0])
    code = compile_parameter("sqrt(f1) / f2 + -2 ** 1", names)
    values = evaluate_parameter(code, {'f1': f1, 'f2': f2}, f1.shape)
    np.testing.assert_allclose(
        values[:2], [0.5 / 0.75 - 2, 0.5**0.5 / 0.5 - 2]
    )
    assert np.isnan(values[2])
    np.testing.assert_array_equal(
        evaluate_parameter(compile_parameter("3", names), {}, (2, 2)),
        np.full((2, 2), 3.0),
    )
    with pytest.raises(OverflowError):
        evaluate_parameter(compile_parameter("10 ** 10 ** 10", names), {}, ())
    for formula, message in (
        ("f1 +", "not valid"),
        ("f3 / f1", "Unknown variable 'f3'"),
        ("f1.real", "Only"),
        ("__import__('os')", "Functions allowed"),
        ("sum(f1)", "Functions allowed"),
        ("sqrt(f1, f2)", "Functions allowed"),
        ("f1 * True", "Only numbers"),
    ):
        with pytest.raises(ValueError, match=message):
            compile_parameter(formula, names)

    assert variable_identifier("Free NADH fraction") == "Free_NADH_fraction"
    assert variable_identifier("FRET efficiency") == "FRET_efficiency"
    assert variable_identifier("1st") == "v_1st"
    assert variable_identifier("sqrt") == "v_sqrt"
    assert variable_identifier("lambda") == "v_lambda"
    assert parse_parameter_analysis_label("(Parameter) Ratio") == "Ratio"
    assert parse_parameter_analysis_label("(Parameter) ") is None
    assert parse_parameter_analysis_label(None) is None

    assert tokenize_formula("sqrt(a_1)/(b+2.5e3)**-1 ") == [
        "sqrt(",
        "a_1",
        ")",
        "/",
        "(",
        "b",
        "+",
        "2.5e3",
        ")",
        "**",
        "-",
        "1",
    ]
    with pytest.raises(ValueError):
        tokenize_formula("a % b")
    for tokens, index, message in (
        ([], 0, "Add variables"),
        (["a", "b"], 1, "missing between"),
        (["*", "a"], 0, "needs a value before"),
        ([")"], 0, "no '('"),
        (["(", ")"], 1, "needs a value before"),
        (["a", "+"], 1, "ends with"),
        (["(", "a"], 2, "left open"),
    ):
        problem = formula_problem(tokens)
        assert problem[0] == index and message in problem[1]
    assert formula_problem(["-", "a", "*", "(", "b", ")"]) is None


def test_parameters_tab_builds_and_computes_formulas(make_viewer_model, qtbot):
    """Chips build a formula on the outputs of every tab; its layer, card,
    histogram and stored settings follow the edits."""
    viewer, layer, parent, tab = _tab_with_projection(make_viewer_model)
    assert parent.tab_widget.tabText(parent.tab_widget.indexOf(tab)) == (
        "Parameters"
    )
    assert parent._histogram_stack.currentIndex() == (
        parent._parameters_hist_page_idx
    )
    assert not tab.formula_box.isVisibleTo(tab)
    # Nothing is stored in an image never given a parameter.
    assert PARAMETERS_SETTINGS_KEY not in layer.metadata['settings']

    # Outputs of the other tabs are variables too.
    phase = np.full(layer.data.shape, 30.0)
    viewer.add_layer(
        Image(
            np.zeros(layer.data.shape),
            name="phase",
            metadata={
                'phasor_mapping_output': {
                    'source_layer': layer.name,
                    'output_type': 'Phase',
                },
                'mapping_data_original': phase,
            },
        )
    )
    viewer.add_layer(
        Image(
            np.full(layer.data.shape, 0.5),
            name="fret",
            metadata={'phasor_fret_output': {'source_layer': layer.name}},
        )
    )
    viewer.add_layer(
        Image(
            np.zeros((2, 2)),
            name="odd",
            metadata={'phasor_fret_output': {'source_layer': layer.name}},
        )
    )
    tab.recompute()
    assert tab._labels == {
        'Component_1_fraction': "Component 1 fraction",
        'Component_2_fraction': "Component 2 fraction",
        'Phase': "Phase",
        'FRET_efficiency': "FRET efficiency",
        'Mean_intensity': "Mean intensity",
    }
    palettes = {
        group: [palette.item(i).text() for i in range(palette.count())]
        for group, (_label, palette) in tab._palettes.items()
    }
    assert palettes["Phasor Mapping"] == ["Phase"]
    assert palettes["FRET"] == ["FRET efficiency"]

    # A new parameter starts empty, and nothing is computed until the
    # pinned run button is clicked.
    assert tab.calculation_problem() == "Add a parameter first."
    assert tab.calculate_button.toolTip() == "Add a parameter first."
    entry = tab.add_parameter()
    card = tab._cards[0]
    assert entry == {'name': "", 'expression': "", 'show': False}
    assert card['name_edit'].placeholderText() == "Parameter name"
    assert tab.formula_box.isVisibleTo(tab)
    assert tab.formula_box.title() == "Formula of the new parameter"
    assert tab.formula_status.text() == "Give the parameter a name."
    assert "gray" in tab.formula_status.styleSheet()
    assert tab.calculation_problem() == (
        "Parameter 1: Give the parameter a name."
    )
    _name(card, "Ratio")
    assert tab.formula_box.title() == "Formula of Ratio"
    assert tab.formula_status.text() == (
        "Add variables and operators to the formula."
    )
    # The empty formula is a dashed box saying what goes in it.
    assert "dashed" in tab.formula_chips.styleSheet()
    assert "dashed" not in tab.operator_palette.styleSheet()
    assert tab.formula_chips.placeholder.startswith("Click or drag")
    tab.formula_chips.grab()
    _type_chips(tab, RATIO)
    assert entry['expression'] == ""
    assert _pname(layer, "Ratio") not in viewer.layers
    assert not tab.formula_status.isVisibleTo(tab)
    assert "click Calculate Parameters" in card['equation'].text()
    assert tab.calculation_problem() is None
    tab.calculate_button.click()
    assert entry['expression'] == "Component_1_fraction / Component_2_fraction"
    assert "Calculate" not in card['equation'].text()
    assert card['equation'].text() == (
        "= Component 1 fraction ÷ Component 2 fraction"
    )
    ratio = viewer.layers[_pname(layer, "Ratio")]
    f1 = viewer.layers[
        analysis_layer_name("(Linear Projection) Component 1", layer.name)
    ].metadata['fraction_data_original']
    with np.errstate(all='ignore'):
        want = f1 / (1.0 - f1)
    want[~np.isfinite(want)] = np.nan
    np.testing.assert_allclose(ratio.data, want, equal_nan=True)
    assert ratio.colormap.name == "turbo"
    assert parent._is_analysis_output_layer(ratio)
    # The display range leaves the extreme pixels out.
    valid = want[np.isfinite(want)]
    assert ratio.contrast_limits[1] == pytest.approx(
        np.percentile(valid, 99.5)
    )
    assert layer.metadata['settings'][PARAMETERS_SETTINGS_KEY] == {
        'parameters': [
            {
                'name': "Ratio",
                'expression': "Component_1_fraction / Component_2_fraction",
                'show': False,
            }
        ]
    }

    # An invalid edit marks its chip and cannot be applied; the computed
    # layer stays as it was.
    _type_chips(tab, ["*", "Phase", "+"])
    assert tab.formula_status.text() == "The formula ends with an operator."
    assert tab.calculation_problem() == (
        "Ratio: The formula ends with an operator."
    )
    tab.calculate_button.click()
    tab.calculate()
    assert viewer.layers[_pname(layer, "Ratio")] is ratio
    with patch(
        "napari_phasors.parameters_tab.QInputDialog.getText",
        return_value=("2", True),
    ):
        # One click on a palette chip adds it at the end.
        tab.operator_palette.itemClicked.emit(
            tab.operator_palette.item(tab.operator_palette.count() - 1)
        )
    with patch(
        "napari_phasors.parameters_tab.QInputDialog.getText",
        return_value=("two", True),
    ):
        _type_chips(tab, ["number"])
    _type_chips(tab, ["*", "FRET_efficiency"])
    tab.calculate()
    assert viewer.layers[_pname(layer, "Ratio")] is ratio
    np.testing.assert_allclose(
        ratio.data, want * 30.0 + 2 * 0.5, equal_nan=True
    )

    # Chips are moved, dropped in and removed.
    chips = tab.formula_chips
    _drop(chips, "move:0", QPoint(-5, -5))
    assert tab._tokens(entry)[-1] == "Component_1_fraction"
    _drop(
        chips,
        "insert:(",
        chips.visualItemRect(chips.item(0)).topLeft() + QPoint(2, 2),
    )
    assert tab._tokens(entry)[0] == "("
    chips.setCurrentRow(0)
    chips.keyPressEvent(
        QKeyEvent(QEvent.KeyPress, Qt.Key_Delete, Qt.NoModifier)
    )
    assert tab._tokens(entry)[0] == "/"
    chips.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_A, Qt.NoModifier))
    first = chips.visualItemRect(chips.item(0))
    assert chips.drop_row(first.center() + QPoint(5, 0)) == 1
    assert chips.drop_row(QPoint(first.left() + 1, first.center().y())) == 0
    # A chip dragged out of the formula leaves it; one dropped back stays.
    count = len(tab._tokens(entry))
    chips.setCurrentRow(0)
    with patch.object(ChipList, "_exec_drag"):
        chips.startDrag(Qt.MoveAction)
    assert len(tab._tokens(entry)) == count - 1

    def drop_inside(_drag):
        chips._dropped_inside = True

    chips.setCurrentRow(0)
    with patch.object(ChipList, "_exec_drag", side_effect=drop_inside):
        chips.startDrag(Qt.MoveAction)
    assert len(tab._tokens(entry)) == count - 1
    palette = tab._palettes["Intensity"][1]
    palette.setCurrentRow(0)
    with patch.object(ChipList, "_exec_drag"):
        palette.startDrag(Qt.CopyAction)
    chips.setCurrentRow(-1)
    chips.startDrag(Qt.MoveAction)

    # A dragged chip is marked where it would land, until it leaves.
    mime = QMimeData()
    mime.setData(CHIP_MIME, b"move:0")
    first = chips.visualItemRect(chips.item(0))
    accepted = QDropEvent(
        QPointF(first.left() + 1, first.center().y()),
        Qt.MoveAction,
        mime,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    chips.dragEnterEvent(accepted)
    assert accepted.isAccepted()
    assert chips.marker_row == 0
    assert chips.marker_line() == (
        first.left() - 2,
        first.top(),
        first.bottom(),
    )
    chips.grab()
    chips.marker_row = chips.count()
    last = chips.visualItemRect(chips.item(chips.count() - 1))
    assert chips.marker_line()[0] == last.right() + 2
    chips.dragLeaveEvent(QDragLeaveEvent())
    assert chips.marker_row is None and chips.marker_line() is None
    chips.grab()
    empty_chips = ChipList(editable=True)
    empty_chips.marker_row = 0
    assert empty_chips.marker_line() == (4, 4, 26)
    empty = QMimeData()
    other = QDropEvent(
        QPointF(1, 1), Qt.MoveAction, empty, Qt.LeftButton, Qt.NoModifier
    )
    chips.dragEnterEvent(other)
    assert not other.isAccepted()

    # A formula with text the chips cannot show, or an unknown output.
    entry['draft'] = "Phase % 2"
    tab._show_formula()
    assert tab.formula_status.text() == "The formula is not valid."
    assert tab.readable("Phase % 2") == "Phase % 2"
    entry['draft'] = "Unknown_output"
    tab._show_formula()
    assert "Unknown variable" in tab.formula_status.text()
    entry['draft'] = "Phase / 3"
    tab.calculate()
    np.testing.assert_allclose(ratio.data, 10.0)
    # An applied formula measures its range again; a constant or empty map
    # still gets one.
    tab._insert_chip(0, "-")
    tab.calculate()
    assert ratio.contrast_limits[0] == pytest.approx(-10.0)
    tab._cards[0]['checkbox'].setChecked(True)
    for expression in ("Mean_intensity / 0", "2"):
        entry['draft'] = expression
        tab.calculate()
    assert ratio.contrast_limits[1] > ratio.contrast_limits[0]
    # Restoring every tab restores the parameters too.
    parent._restore_all_tab_analyses(["parameters_tab"])


def test_parameters_tab_cards_histogram_and_settings(make_viewer_model, qtbot):
    """Cards are edited by clicking them and removed with their trash
    button; displays are shared and stored, and the parameters are
    restored with the image."""
    viewer, layer, parent, tab = _tab_with_projection(make_viewer_model)
    second = Image(
        np.asarray(layer.data) * 2,
        name="second Intensity [Phasor]",
        metadata=dict(layer.metadata),
    )
    second.metadata['settings'] = {'frequency': 80.0}
    viewer.add_layer(second)
    parent.image_layers_checkable_combobox.setCheckedItems(
        [layer.name, second.name]
    )
    parent._layer_selection_timer.stop()
    parent._process_layer_selection_change()
    tab.recompute()

    ratio = _new_parameter(tab, "Ratio", ["Mean_intensity", "*", "2"])
    double = _new_parameter(tab, "Double", ["Mean_intensity"])
    assert tab._selected == 1
    assert tab._cards[1]['remove_button'].objectName() == "trashButton"
    assert not tab._cards[1]['remove_button'].icon().isNull()
    # A formula using an output one of the images lacks tells which.
    _type_chips(tab, ["*", "Component_1_fraction"])
    tab.calculate()
    assert "has no Component 1 fraction" in tab._cards[1]['equation'].text()
    tab._remove_chip(2)
    tab._remove_chip(1)
    tab.calculate()

    # Clicking a card edits it; a name is applied with the formula, and
    # must be unique and not empty.
    tab._cards[0]['frame'].clicked.emit()
    assert tab._selected == 0
    assert tab.formula_box.title() == "Formula of Ratio"
    card = tab._cards[1]
    card['name_edit'].setCursorPosition(0)
    card['name_edit'].setCursorPosition(1)
    assert tab._selected == 1
    for typed, problem in (("", "Give"), ("Ratio", "another parameter")):
        _name(card, typed)
        assert problem in tab.formula_status.text()
        assert problem in tab.calculation_problem()
    _name(card, "Intensity")
    assert double['name'] == "Double"
    tab.calculate()
    assert double['name'] == "Intensity"
    assert tab.formula_box.title() == "Formula of Intensity"
    assert _pname(layer, "Double") not in viewer.layers
    assert _pname(second, "Intensity") in viewer.layers
    tab.add_parameter()
    tab.remove_parameter(2)
    assert tab._selected is None

    # With Autoupdate on, a valid edit is computed at once, and the run
    # button steps aside.
    tab.autoupdate_check.setChecked(True)
    assert not tab.calculate_button.isEnabled()
    tab.select(1)
    _type_chips(tab, ["*", "3"])
    np.testing.assert_allclose(
        viewer.layers[_pname(layer, "Intensity")].data,
        3 * np.asarray(layer.data),
        equal_nan=True,
    )
    _name(tab._cards[1], "Triple")
    tab._cards[1]['name_edit'].editingFinished.emit()
    assert _pname(layer, "Triple") in viewer.layers
    _name(tab._cards[1], "Intensity")
    tab._cards[1]['name_edit'].editingFinished.emit()
    tab._remove_chip(2)
    tab._remove_chip(1)
    tab.autoupdate_check.setChecked(False)

    # Plotting: one parameter names the axis, several share "Value".
    histogram = tab.histogram_widget
    tab._cards[0]['checkbox'].setChecked(True)
    assert ratio['show']
    assert histogram.xlabel == "Ratio"
    assert histogram.range_label.text() == "Ratio range:"
    assert set(histogram._datasets) == {
        _pname(layer, "Ratio"),
        _pname(second, "Ratio"),
    }
    tab._cards[1]['checkbox'].setChecked(True)
    assert histogram.xlabel == "Value"
    tab._cards[1]['checkbox'].setChecked(False)
    tab.refresh_for_frame_change()

    # The range slider and a layer's display are shared and stored.
    tab._on_range_changed(1.0, 50.0)
    first = viewer.layers[_pname(layer, "Ratio")]
    other = viewer.layers[_pname(second, "Ratio")]
    assert list(other.contrast_limits) == [1.0, 50.0]
    first.colormap = "magma"
    assert other.colormap.name == "magma"
    stored = layer.metadata['settings'][PARAMETERS_SETTINGS_KEY]
    display = stored['parameters'][0]['display']
    assert display['colormap_name'] == "magma"
    assert display['contrast_limits'] == [1.0, 50.0]
    first.metadata[PARAMETER_LAYER_TAG]['name'] = "Gone"
    tab._on_display_changed(type('Event', (), {'source': first})())
    first.metadata[PARAMETER_LAYER_TAG]['name'] = "Ratio"
    # A new layer takes the stored display back.
    viewer.layers.remove(first)
    tab.recompute()
    first = viewer.layers[_pname(layer, "Ratio")]
    assert first.colormap.name == "magma"
    assert list(first.contrast_limits) == [1.0, 50.0]

    # A re-run of an analysis it uses computes the parameter again.
    tab.select(1)
    _type_chips(tab, ["*", "Phase"])
    viewer.add_layer(
        Image(
            np.ones(layer.data.shape),
            name="phase",
            metadata={
                'phasor_mapping_output': {
                    'source_layer': layer.name,
                    'output_type': 'Phase',
                }
            },
        )
    )
    qtbot.waitUntil(lambda: 'Phase' in tab._labels, timeout=2000)
    tab.calculate()
    viewer.layers["phase"].data = np.full(layer.data.shape, 3.0)
    qtbot.waitUntil(
        lambda: np.allclose(
            viewer.layers[_pname(layer, "Intensity")].data,
            3.0 * np.asarray(layer.data),
            equal_nan=True,
        ),
        timeout=2000,
    )

    # Removing a parameter removes its layers.
    tab.select(0)
    tab._cards[1]['remove_button'].click()
    assert _pname(layer, "Intensity") not in viewer.layers
    assert tab._selected == 0

    # The parameters follow a renamed image.
    layer.name = "Renamed Intensity [Phasor]"
    assert first.name == _pname(layer, "Ratio")
    assert first.metadata[PARAMETER_LAYER_TAG]['source_layer'] == layer.name

    # Showing another image's settings restores its parameters.
    second.metadata['settings'][PARAMETERS_SETTINGS_KEY] = {
        'parameters': [
            {'name': "Back", 'expression': "Mean_intensity", 'show': True},
            "junk",
        ]
    }
    with patch.object(parent, 'get_primary_layer', return_value=second):
        tab._on_image_layer_changed()
    assert [e['name'] for e in tab.parameters] == ["Back"]
    assert tab._cards[0]['checkbox'].isChecked()
    with patch.object(parent, 'get_primary_layer', return_value=None):
        tab._on_image_layer_changed()
    assert [e['name'] for e in tab.parameters] == ["Back"]
    tab.on_layer_selection_changed()
    qtbot.waitUntil(lambda: _pname(second, "Back") in viewer.layers)
    tab.select(0)
    tab.remove_parameter(0)
    assert tab._selected is None
    assert not tab.formula_box.isVisibleTo(tab)
    tab.update_histogram()
    assert histogram.xlabel == "Value"


def test_phasor_mapping_keeps_unclipped_outputs(make_viewer_model, qtbot):
    """A mapping output keeps its values before the range clipped them."""
    viewer, layer, parent, _comp = _setup_components(make_viewer_model)
    mapping = parent.phasor_mapping_tab
    mapping.output_mode_combobox.setCurrentText("Phase")
    mapping._on_calculate_lifetime_clicked()
    output = viewer.layers["FLIM data [Phase]"]
    assert output.metadata['mapping_data_original'].shape == output.data.shape
    mapping._on_calculate_lifetime_clicked()
    tab = parent.parameters_tab
    tab.recompute()
    assert 'Phase' in tab._labels
