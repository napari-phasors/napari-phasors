"""Tests for the Batch Analysis widget."""

import csv
import os
from unittest.mock import patch

import numpy as np
import pytest
from napari.layers import Image
from phasorpy.cluster import phasor_cluster_kmeans
from qtpy.QtWidgets import QDoubleSpinBox

from napari_phasors._batch_analysis import (
    BatchAnalysisWidget,
    BatchPipeline,
    BatchReadOptionsWidget,
    CopySettingsDialog,
    _apply_component_fraction,
    _apply_fret,
    _apply_image_mask,
    _apply_phasor_mapping,
    _apply_selection,
    _cursor_rgba,
    _load_mask_array,
    _make_output_image,
    _reversed_colormap,
    _select_harmonic_arrays,
    _selection_statistics,
    _store_plot_settings,
    apply_pipeline,
    default_component_label_style,
    default_group_config,
    match_extension,
    parse_harmonics,
    scan_folder,
    supported_extensions,
)
from napari_phasors._reader import napari_get_reader
from napari_phasors._synthetic_generator import (
    make_intensity_layer_with_phasors,
    make_raw_flim_data,
)
from napari_phasors._utils import (
    analysis_layer_name,
    apply_filter_and_threshold,
    concentration_analysis_label,
    read_ome_tiff_settings,
)
from napari_phasors._writer import write_ome_tiff
from napari_phasors.components_tab import (
    ABSOLUTE_CONCENTRATION,
    MANUAL_REFERENCE,
    harmonic_plane,
    phasor_reference_from_layer,
)


@pytest.fixture(autouse=True)
def _low_export_dpi(monkeypatch):
    """Render batch exports at the lowest DPI the widget offers.

    These tests check which files a run writes, not their resolution, and
    rasterising and PNG-encoding the plots at the 300 DPI default was most
    of this module's run time.
    """
    original_init = BatchAnalysisWidget.__init__

    def init_with_low_dpi(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.export_dpi_combo.setCurrentIndex(0)

    monkeypatch.setattr(BatchAnalysisWidget, "__init__", init_with_low_dpi)


def _make_phasor_layer(name="FLIM data", harmonic=None):
    raw = make_raw_flim_data(time_constants=[0.1, 1, 10])
    return make_intensity_layer_with_phasors(raw, harmonic=harmonic, name=name)


def _select_plot_type(combo, key):
    """Select a phasor-plot type combobox entry by its canonical key.

    The combobox shows friendly labels ("Density Plot (2D Histogram)", ...)
    while storing the canonical key ("Histogram", "Scatter", "Contour",
    "None") as the item's userData.
    """
    combo.setCurrentIndex(combo.findData(key))


# -- Pure helpers ----------------------------------------------------------


def test_supported_extensions_orders_specific_first():
    exts = supported_extensions()
    assert ".ome.tif" in exts
    assert ".fbd" in exts
    # Longer extensions sort before shorter ones.
    assert exts.index(".ome.tif") < exts.index(".tif")


def test_match_extension_prefers_longest_suffix():
    assert match_extension("image.ome.tif") == ".ome.tif"
    assert match_extension("image.tif") == ".tif"
    assert match_extension("data.fbd") == ".fbd"
    assert match_extension("notes.txt") is None


def test_parse_harmonics():
    assert parse_harmonics("1, 2") == [1, 2]
    assert parse_harmonics("3") == [3]
    assert parse_harmonics("all") == "all"
    assert parse_harmonics("") is None


def test_scan_folder_respects_recursion(tmp_path):
    (tmp_path / "a.ome.tif").write_bytes(b"x")
    (tmp_path / "b.fbd").write_bytes(b"x")
    (tmp_path / "ignore.txt").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.ome.tif").write_bytes(b"x")

    flat = scan_folder(str(tmp_path), recursive=False)
    assert set(flat) == {".ome.tif", ".fbd"}
    assert len(flat[".ome.tif"]) == 1

    deep = scan_folder(str(tmp_path), recursive=True)
    assert len(deep[".ome.tif"]) == 2


def test_mask_phasor_arrays_same_ndim():
    """Test _mask_phasor_arrays when array has same ndim as data."""
    layer = Image(np.zeros((2, 2)), name="test")
    layer.metadata["G"] = np.ones((2, 2))
    layer.metadata["S"] = np.ones((2, 2))
    from napari_phasors._batch_analysis import _apply_image_mask

    mask_invalid = np.array([[True, False], [False, True]])
    # invert=False means mask > 0 is kept, mask <= 0 is invalid.
    # mask_invalid being boolean: True is kept, False is invalid.
    _apply_image_mask(layer, mask_invalid)
    assert np.isnan(layer.metadata["G"][0, 1])
    assert layer.metadata["G"][0, 0] == 1.0


def test_select_harmonic_arrays_missing_gs():
    """Test _select_harmonic_arrays when G or S is missing."""
    layer = Image(np.zeros((2, 2)), name="test")
    layer.metadata["G"] = np.ones((2, 2))
    layer.metadata["S"] = None
    real, imag = _select_harmonic_arrays(layer, 1)
    assert real is None
    assert imag is None


# -- Widget behaviour ------------------------------------------------------


def test_format_combobox_populated(qtbot, make_viewer_model, tmp_path):
    (tmp_path / "a.ome.tif").write_bytes(b"x")
    (tmp_path / "b.ome.tif").write_bytes(b"x")
    (tmp_path / "c.fbd").write_bytes(b"x")

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    widget._input_folder = str(tmp_path)
    widget._rescan()

    labels = [
        widget.format_combobox.itemText(i)
        for i in range(widget.format_combobox.count())
    ]
    assert any("(2 files)" in label for label in labels)
    assert widget.format_combobox.count() == 2


def test_layer_events_refresh_reference_combo_via_bound_method(
    qtbot, make_viewer_model
):
    """``viewer.layers.events`` are connected to a bound method (not a
    lambda) so ``closeEvent`` can disconnect them; this exercises that the
    connection actually refreshes the UI on insert/remove after
    construction (not just the initial population call in ``__init__``).
    """
    viewer = make_viewer_model()
    widget = BatchAnalysisWidget(viewer)
    qtbot.addWidget(widget)

    assert widget.calib_reference_combo.count() == 0

    layer = _make_phasor_layer(name="new_layer")
    viewer.add_layer(layer)

    labels = [
        widget.calib_reference_combo.itemText(i)
        for i in range(widget.calib_reference_combo.count())
    ]
    assert layer.name in labels

    viewer.layers.remove(layer)
    assert widget.calib_reference_combo.count() == 0


def test_get_reader_options_with_dynamic_kwargs(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    widget.read_options_widget.set_extension(".fbd")
    options = widget.read_options_widget.get_reader_options()
    assert options == {"frame": -1, "keepdims": False, "channel": None}

    widget.read_options_widget._add_kwarg_row("laser_factor", "2.5")
    options = widget.read_options_widget.get_reader_options()
    assert options["laser_factor"] == 2.5


# -- Pipeline --------------------------------------------------------------


def test_apply_pipeline_filter_matches_direct_call():
    layer = _make_phasor_layer()
    reference = _make_phasor_layer()

    filter_kwargs = {
        "filter_method": "median",
        "size": 3,
        "repeat": 1,
        "threshold_method": "manual",
        "threshold": 1.0,
    }
    pipeline = BatchPipeline(filter=filter_kwargs)
    apply_pipeline(layer, pipeline)

    apply_filter_and_threshold(reference, **filter_kwargs)

    np.testing.assert_array_equal(layer.data, reference.data)
    np.testing.assert_array_equal(layer.metadata["G"], reference.metadata["G"])


def test_apply_settings_to_ui_from_layer(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    settings = {
        "filter": {"method": "median", "size": 5, "repeat": 2},
        "threshold": 1.0,
        "threshold_method": "manual",
    }
    widget._apply_settings_to_ui(settings)

    assert widget.filter_group.isChecked()
    assert widget.filter_method_combo.currentText() == "Median"
    assert widget.median_size_spin.value() == 5
    assert widget.median_repeat_spin.value() == 2
    assert widget.threshold_method_combo.currentText() == "Manual"
    assert widget.threshold_min_spin.value() == 1.0

    pipeline = widget.build_pipeline([1, 2])
    assert pipeline.filter is not None
    assert pipeline.filter["filter_method"] == "median"
    assert pipeline.filter["size"] == 5
    assert pipeline.filter["repeat"] == 2

    # The resolved pipeline matches a direct filter call.
    target = _make_phasor_layer()
    reference = _make_phasor_layer()
    apply_pipeline(target, pipeline)
    apply_filter_and_threshold(
        reference,
        filter_method="median",
        size=5,
        repeat=2,
        threshold=1.0,
        threshold_method="manual",
    )
    np.testing.assert_array_equal(
        target.metadata["G"], reference.metadata["G"]
    )


def test_calibration_same_for_all(qtbot, make_viewer_model):
    viewer = make_viewer_model()
    reference = _make_phasor_layer(name="calibration")
    viewer.add_layer(reference)

    widget = BatchAnalysisWidget(viewer)
    qtbot.addWidget(widget)
    widget.calibration_group.setChecked(True)
    idx = widget.calib_source_combo.findData("same")
    widget.calib_source_combo.setCurrentIndex(idx)
    widget.calib_reference_combo.setCurrentText(reference.name)
    widget.calib_frequency_spin.setText("80.0")
    widget.calib_lifetime_spin.setValue(2.0)

    calibration_map = widget._resolve_calibration_map([1, 2])
    assert "*" in calibration_map
    assert "phi_zero" in calibration_map["*"]

    target = _make_phasor_layer()
    before = target.metadata["G"].copy()
    pipeline = widget.build_pipeline([1, 2])
    pipeline.calibration = widget._calibration_for(
        "any.ome.tif", calibration_map
    )
    apply_pipeline(target, pipeline)
    assert target.metadata["settings"]["calibrated"] is True
    assert not np.array_equal(before, target.metadata["G"])


def _make_single_harmonic_layer():
    from napari.layers import Image

    layer = Image(np.zeros((4, 4)), name="single_harmonic")
    layer.metadata.update(
        {
            "harmonics": [1],
            "G_original": np.full((1, 4, 4), 0.5),
            "S_original": np.full((1, 4, 4), 0.3),
            "G": np.full((1, 4, 4), 0.5),
            "S": np.full((1, 4, 4), 0.3),
        }
    )
    return layer


def test_apply_calibration_correction_reports_harmonic_mismatch():
    """A calibration with a different harmonic count fails with a clear error.

    Regression: previously this surfaced as a cryptic numpy broadcasting error
    ("operands could not be broadcast together with shapes ...").
    """
    from napari_phasors._utils import apply_calibration_correction

    layer = _make_single_harmonic_layer()
    with pytest.raises(ValueError, match=r"calibration has 2 harmonic"):
        apply_calibration_correction(
            layer, np.array([0.1, 0.2]), np.array([1.0, 1.1])
        )


def test_apply_calibration_correction_single_harmonic_array():
    """A matching single-harmonic (length-1) calibration array applies cleanly."""
    from napari_phasors._utils import apply_calibration_correction

    layer = _make_single_harmonic_layer()
    apply_calibration_correction(layer, np.array([0.1]), np.array([1.0]))
    assert layer.metadata["settings"]["calibrated"] is True
    assert layer.metadata["G"].shape == (1, 4, 4)


def _make_two_harmonic_layer():
    from napari.layers import Image

    layer = Image(np.zeros((4, 4)), name="two_harmonic")
    layer.metadata.update(
        {
            "harmonics": [1, 2],
            "G_original": np.full((2, 4, 4), 0.5),
            "S_original": np.full((2, 4, 4), 0.3),
            "G": np.full((2, 4, 4), 0.5),
            "S": np.full((2, 4, 4), 0.3),
        }
    )
    return layer


def test_apply_calibration_uses_matching_harmonic_subset():
    """A [1, 2] calibration applied to a [1] file uses only harmonic 1."""
    from napari_phasors._utils import apply_calibration_correction

    layer = _make_single_harmonic_layer()
    apply_calibration_correction(
        layer,
        np.array([0.1, 0.9]),
        np.array([1.0, 2.0]),
        calibration_harmonics=[1, 2],
    )
    assert layer.metadata["settings"]["calibrated"] is True
    # Only the harmonic-1 correction is kept/stored, not the harmonic-2 one.
    assert layer.metadata["settings"]["calibration_phase"] == [0.1]
    assert layer.metadata["settings"]["calibration_modulation"] == [1.0]
    assert layer.metadata["G"].shape == (1, 4, 4)


def test_normalize_harmonics_keeps_non_convertible_values():
    """Values that can't become plain ints are kept as-is instead of raising."""
    from napari_phasors._utils import _normalize_harmonics

    assert _normalize_harmonics([1, 2]) == [1, 2]
    assert all(isinstance(v, int) for v in _normalize_harmonics([1, 2]))
    # A non-numeric value hits the except branch and is passed through.
    assert _normalize_harmonics(["a"]) == ["a"]


def test_apply_calibration_falls_back_to_positional_when_harmonics_mismatch():
    """A calibration_harmonics list of the wrong length is ignored.

    When the number of calibration_harmonics labels doesn't match the number
    of phi_zero/mod_zero values, the labels are untrustworthy, so the
    correction falls back to positional matching instead.
    """
    from napari_phasors._utils import apply_calibration_correction

    layer = _make_two_harmonic_layer()
    # 3 harmonic labels but only 2 calibration values: labels are dropped and
    # the 2 values are matched positionally against the layer's 2 harmonics.
    apply_calibration_correction(
        layer,
        np.array([0.1, 0.2]),
        np.array([1.0, 1.1]),
        calibration_harmonics=[1, 2, 3],
    )
    assert layer.metadata["settings"]["calibrated"] is True
    assert layer.metadata["settings"]["calibration_phase"] == [0.1, 0.2]


def test_apply_calibration_scalar_single_harmonic():
    """A scalar (non-array) phi_zero/mod_zero calibrates a single-harmonic layer."""
    from napari_phasors._utils import apply_calibration_correction

    layer = _make_single_harmonic_layer()
    apply_calibration_correction(layer, 0.1, 1.0)
    assert layer.metadata["settings"]["calibrated"] is True
    assert layer.metadata["settings"]["calibration_phase"] == 0.1
    assert layer.metadata["settings"]["calibration_modulation"] == 1.0


def test_apply_calibration_multi_harmonic_without_spatial_dims():
    """Multi-harmonic calibration on a layer whose G/S have no spatial dims."""
    from napari.layers import Image

    from napari_phasors._utils import apply_calibration_correction

    layer = Image(np.zeros((4, 4)), name="no_spatial_dims")
    layer.metadata.update(
        {
            "harmonics": [1, 2],
            "G_original": np.array([0.5, 0.6]),
            "S_original": np.array([0.3, 0.4]),
            "G": np.array([0.5, 0.6]),
            "S": np.array([0.3, 0.4]),
        }
    )
    apply_calibration_correction(
        layer, np.array([0.1, 0.2]), np.array([1.0, 1.1])
    )
    assert layer.metadata["settings"]["calibrated"] is True
    assert layer.metadata["G"].shape == (2,)


def test_apply_calibration_errors_on_uncovered_harmonic():
    """A file needing a harmonic the calibration lacks raises a clear error."""
    from napari_phasors._utils import apply_calibration_correction

    layer = _make_two_harmonic_layer()
    with pytest.raises(
        ValueError, match=r"does not include harmonic\(s\) \[2\]"
    ):
        apply_calibration_correction(
            layer,
            np.array([0.1]),
            np.array([1.0]),
            calibration_harmonics=[1],
        )


def test_calibration_per_subfolder(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    (in_root / "cond1").mkdir(parents=True)
    (in_root / "cond2").mkdir(parents=True)
    write_ome_tiff(
        str(in_root / "cond1" / "a.ome.tif"), _make_phasor_layer(name="a")
    )
    write_ome_tiff(
        str(in_root / "cond2" / "b.ome.tif"), _make_phasor_layer(name="b")
    )
    # References live outside the scanned tree (not treated as input).
    refs = tmp_path / "refs"
    refs.mkdir()
    ref1 = refs / "ref1.ome.tif"
    ref2 = refs / "ref2.ome.tif"
    write_ome_tiff(str(ref1), _make_phasor_layer(name="r1"))
    write_ome_tiff(str(ref2), _make_phasor_layer(name="r2"))

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget.subfolders_checkbox.setChecked(True)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)

    widget.calibration_group.setChecked(True)
    src = widget.calib_source_combo.findData("subfolder")
    widget.calib_source_combo.setCurrentIndex(src)
    widget.calib_frequency_spin.setText("80.0")
    widget.calib_lifetime_spin.setValue(2.0)

    assert set(widget._subfolder_ref_edits) == {"cond1", "cond2"}
    widget._subfolder_ref_edits["cond1"].setText(str(ref1))
    widget._subfolder_ref_edits["cond2"].setText(str(ref2))

    calibration_map = widget._resolve_calibration_map([1, 2])
    assert set(calibration_map) == {"cond1", "cond2"}
    assert "phi_zero" in calibration_map["cond1"]

    # Files are matched to their own subfolder's calibration.
    p1 = widget._calibration_for(
        str(in_root / "cond1" / "a.ome.tif"), calibration_map
    )
    p2 = widget._calibration_for(
        str(in_root / "cond2" / "b.ome.tif"), calibration_map
    )
    assert p1 is calibration_map["cond1"]
    assert p2 is calibration_map["cond2"]


def test_collect_components_linear_then_fit(qtbot, make_viewer_model):
    viewer = make_viewer_model()
    reference = _make_phasor_layer(name="reference", harmonic=[1, 2])
    viewer.add_layer(reference)
    widget = BatchAnalysisWidget(viewer)
    qtbot.addWidget(widget)
    widget.components_group.setChecked(True)

    # Two components default -> Linear Projection available.
    widget.analysis_type_combo.setCurrentText("Linear Projection")
    components = widget.build_pipeline([1, 2]).components
    assert components["analysis_type"] == "linear"
    assert len(components["names"]) == 2

    # Absolute concentration: its inputs show only for that method, and
    # follow the component names and the calibrated component.
    assert widget.concentration_box.isHidden()
    assert [
        widget.analysis_type_combo.itemText(i)
        for i in range(widget.analysis_type_combo.count())
    ] == ["Linear Projection", "Component Fit", ABSOLUTE_CONCENTRATION]
    assert "Absolute Concentration" in widget.components_note.text()
    widget.analysis_type_combo.setCurrentText(ABSOLUTE_CONCENTRATION)
    assert not widget.concentration_box.isHidden()
    assert [
        widget.concentration_calibrated_combo.itemText(i)
        for i in range(widget.concentration_calibrated_combo.count())
    ] == ["Component 1", "Component 2"]
    assert "Component 2" in widget.concentration_second_checkbox.text()
    widget._component_rows[1]["name"].setText("Bound")
    assert widget.concentration_calibrated_combo.itemText(1) == "Bound"
    assert "Bound" in widget.concentration_second_checkbox.text()
    widget.concentration_calibrated_combo.setCurrentIndex(1)
    assert "Component 1" in widget.concentration_second_checkbox.text()
    widget.concentration_calibrated_combo.setCurrentIndex(0)
    assert not widget.concentration_ratio_edit.isEnabled()
    widget.concentration_second_checkbox.setChecked(True)
    assert widget.concentration_ratio_edit.isEnabled()
    widget.concentration_second_checkbox.setChecked(False)

    # A reference measured on a layer is read when the batch is set up.
    _concentration_ready(widget, reference)
    measured = phasor_reference_from_layer(reference, 1)
    assert widget.concentration_mean_edit.isReadOnly()
    assert widget.concentration_mean_edit.text() == f"{measured[0]:.6g}"
    config = widget.build_pipeline([1, 2]).components
    assert config["analysis_type"] == "concentration"
    assert config["names"] == ["Free", "Bound"]
    assert config["concentration"] == {
        "calibrated_component": 0,
        "reference": list(measured),
        "reference_layer": reference.name,
        "reference_concentration": 1.0,
        "units": "mM",
        "brightness_ratio": None,
    }
    widget.concentration_second_checkbox.setChecked(True)
    widget.concentration_ratio_edit.setText("0")
    with pytest.raises(ValueError, match="brightness ratio"):
        widget.build_pipeline([1, 2])
    widget.concentration_ratio_edit.setText("2.5")
    assert (
        widget.build_pipeline([1, 2]).components["concentration"][
            "brightness_ratio"
        ]
        == 2.5
    )
    widget.concentration_value_edit.setText("-1")
    with pytest.raises(ValueError, match="reference concentration"):
        widget.build_pipeline([1, 2])
    widget.concentration_value_edit.setText("1")
    # The model needs the two components apart along G.
    widget._component_rows[1]["g"].setText(str(_CONC_COMPONENTS[0][0]))
    widget._store_component_coord(widget._component_rows[1])
    with pytest.raises(ValueError, match="different G"):
        widget.build_pipeline([1, 2])
    widget._component_rows[1]["g"].setText(str(_CONC_COMPONENTS[1][0]))
    widget._store_component_coord(widget._component_rows[1])
    # A reference without data at the harmonic, or no longer open, is named.
    with pytest.raises(ValueError, match="No usable phasor data"):
        widget._collect_concentration(5)
    widget.concentration_reference_combo.addItem("closed layer")
    widget.concentration_reference_combo.setCurrentText("closed layer")
    assert "No usable phasor data in closed layer" in (
        widget.concentration_note.text()
    )
    with pytest.raises(ValueError, match="no longer open"):
        widget._collect_concentration(1)

    # Typed reference phasors are kept per harmonic, like the components.
    _concentration_ready(widget)
    with pytest.raises(ValueError, match="intensity, G and S at harmonic 1"):
        widget.build_pipeline([1, 2])
    widget.concentration_mean_edit.setText("-4")
    widget.concentration_g_edit.setText("0.8")
    widget.concentration_s_edit.setText("0.3")
    widget._store_concentration_reference()
    with pytest.raises(ValueError, match="intensity must be positive"):
        widget.build_pipeline([1, 2])
    widget.concentration_mean_edit.setText("4")
    assert widget.build_pipeline([1, 2]).components["concentration"][
        "reference"
    ] == [4.0, 0.8, 0.3]
    widget.components_harmonic_spin.setValue(2)
    assert widget.concentration_g_edit.text() == ""
    widget.concentration_g_edit.setText("0.6")
    widget.concentration_s_edit.setText("0.35")
    for row, (g, s) in zip(
        widget._component_rows, ((0.7, 0.4), (0.1, 0.25)), strict=True
    ):
        row["g"].setText(str(g))
        row["s"].setText(str(s))
    config = widget.build_pipeline([1, 2]).components
    assert config["harmonic"] == 2
    assert config["concentration"]["reference"] == [4.0, 0.6, 0.35]
    widget.components_harmonic_spin.setValue(1)
    assert widget.concentration_g_edit.text() == "0.8"
    assert widget._concentration_reference_coords == {
        1: (0.8, 0.3),
        2: (0.6, 0.35),
    }

    # A reference layer that goes leaves its measurement as typed values.
    _concentration_ready(widget, reference)
    measured = phasor_reference_from_layer(reference, 1)
    viewer.layers.remove(reference)
    assert widget.concentration_reference_combo.currentText() == (
        MANUAL_REFERENCE
    )
    assert not widget.concentration_mean_edit.isReadOnly()
    config = widget.build_pipeline([1]).components
    assert config["concentration"]["reference"] == pytest.approx(
        list(measured), rel=1e-5
    )
    assert config["concentration"]["reference_layer"] is None

    # Adding a third component forces the Component Fit path, even from a
    # Linear Projection.
    widget.analysis_type_combo.setCurrentText("Linear Projection")
    widget._add_component_row("Third", 0.5, 0.5)
    assert widget.analysis_type_combo.currentText() == "Component Fit"
    assert widget.concentration_box.isHidden()
    components = widget.build_pipeline([1, 2]).components
    assert components["analysis_type"] == "fit"
    assert len(components["component_real"]) == 3
    assert components["removed_component"] is None

    # A Linear Projection of the three removes the one chosen.
    assert widget.removed_component_box.isHidden()
    widget.analysis_type_combo.setCurrentText("Linear Projection")
    assert not widget.removed_component_box.isHidden()
    assert widget.removed_component_combo.currentIndex() == 2
    widget.removed_component_combo.setCurrentIndex(0)
    widget._component_rows[2]["name"].setText("Lipid")
    assert widget.removed_component_combo.itemText(2) == "Lipid"
    widget._component_rows[1]["colormap"].setCurrentText("magma")
    components = widget.build_pipeline([1, 2]).components
    assert components["analysis_type"] == "linear"
    assert components["removed_component"] == 0
    # The overlay uses the measured component's colormap.
    from napari_phasors._batch_analysis import _colormap_color_list

    assert components["fractions_colormap"] == _colormap_color_list("magma")


def test_n_component_fit_pipeline():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        components={
            "analysis_type": "fit",
            "names": ["A", "B", "C"],
            "component_real": [0.1, 0.5, 0.8],
            "component_imag": [0.2, 0.4, 0.3],
            "harmonic": 1,
        }
    )
    extra_layers = apply_pipeline(layer, pipeline)
    assert len(extra_layers) == 3
    assert [lyr.name for lyr in extra_layers] == [
        f"FLIM data [(Component Fit) {name}]" for name in "ABC"
    ]


def test_required_component_harmonics():
    from napari_phasors._batch_analysis import required_component_harmonics

    assert required_component_harmonics(2) == 1
    assert required_component_harmonics(3) == 1
    assert required_component_harmonics(4) == 2
    assert required_component_harmonics(5) == 2
    assert required_component_harmonics(6) == 3
    assert required_component_harmonics(7) == 3


def test_multiharmonic_component_fit_pipeline():
    """A >3-component fit stacks per-harmonic locations and component arrays."""
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        components={
            "analysis_type": "fit",
            "names": ["A", "B", "C", "D"],
            "harmonics": [1, 2],
            "component_real": [
                [0.1, 0.4, 0.7, 0.9],
                [0.05, 0.2, 0.4, 0.6],
            ],
            "component_imag": [
                [0.2, 0.4, 0.3, 0.1],
                [0.1, 0.25, 0.3, 0.2],
            ],
            "harmonic": 1,
        }
    )
    extra_layers = apply_pipeline(layer, pipeline)
    assert len(extra_layers) == 4
    assert all(
        "(Component Fit)" in lyr.name and lyr.name.startswith("FLIM data [")
        for lyr in extra_layers
    )


def test_collect_components_multiharmonic(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.components_group.setChecked(True)

    # Four components -> requires two harmonics of locations.
    widget._add_component_row("C", 0.7, 0.3)
    widget._add_component_row("D", 0.9, 0.1)
    for i, (g, s) in enumerate(
        [(0.1, 0.2), (0.4, 0.4), (0.7, 0.3), (0.9, 0.1)]
    ):
        widget._component_rows[i]["g"].setText(str(g))
        widget._component_rows[i]["s"].setText(str(s))
        widget._store_component_coord(widget._component_rows[i])

    # Only harmonic 1 provided -> collecting raises a clear error.
    with pytest.raises(ValueError, match="requires component locations"):
        widget.build_pipeline([1, 2])

    # Provide harmonic-2 locations via the harmonic selector.
    widget.components_harmonic_spin.setValue(2)
    assert widget._component_current_harmonic == 2
    for i, (g, s) in enumerate(
        [(0.05, 0.1), (0.2, 0.25), (0.4, 0.3), (0.6, 0.2)]
    ):
        widget._component_rows[i]["g"].setText(str(g))
        widget._component_rows[i]["s"].setText(str(s))
        widget._store_component_coord(widget._component_rows[i])

    components = widget.build_pipeline([1, 2]).components
    assert components["analysis_type"] == "fit"
    assert components["harmonics"] == [1, 2]
    assert np.array(components["component_real"]).shape == (2, 4)
    assert np.array(components["component_imag"]).shape == (2, 4)

    # Switching back to harmonic 1 restores its stored locations in the fields.
    widget.components_harmonic_spin.setValue(1)
    assert widget._component_rows[0]["g"].text() == "0.1"


def test_phasor_mapping_pipeline():
    for output_type in (
        "Apparent Phase Lifetime",
        "Normal Lifetime",
        "Phase",
        "Modulation",
    ):
        layer = _make_phasor_layer(harmonic=[1, 2])
        pipeline = BatchPipeline(
            mapping={
                "output_type": output_type,
                "frequency": 80.0,
                "harmonic": 1,
            }
        )
        extra_layers = apply_pipeline(layer, pipeline)
        assert len(extra_layers) == 1
        assert extra_layers[0].name == f"FLIM data [{output_type}]"
        assert extra_layers[0].data.shape == layer.data.shape


def test_fret_pipeline():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        fret={
            "donor_lifetime": 2.0,
            "frequency": 80.0,
            "harmonic": 1,
            "donor_background": 0.1,
            "donor_fretting": 1.0,
            "background_real": 0.0,
            "background_imag": 0.0,
        }
    )
    extra_layers = apply_pipeline(layer, pipeline)
    assert len(extra_layers) == 1
    assert extra_layers[0].name == "FLIM data [FRET efficiency]"
    finite = extra_layers[0].data[np.isfinite(extra_layers[0].data)]
    assert np.all((finite >= 0) & (finite <= 1))


def test_selection_pipeline():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        selection={
            "harmonic": 1,
            "cursors": [
                {"g": 0.5, "s": 0.4, "radius": 0.5},
                {"g": 0.1, "s": 0.2, "radius": 0.5},
            ],
        }
    )
    extra_layers = apply_pipeline(layer, pipeline)
    assert len(extra_layers) == 1
    selection = extra_layers[0]
    assert selection.name == "FLIM data [Cursor selection]"
    assert selection.data.shape == layer.data.shape
    # Labels are 0 (unselected) plus one id per cursor that matched.
    assert set(np.unique(selection.data)).issubset({0, 1, 2})


def test_selection_statistics_manual():
    """Manual cursor stats give per-cursor pixel counts and percentages."""
    layer = _make_phasor_layer(harmonic=[1, 2])
    selection = {
        "harmonic": 1,
        "mode": "manual",
        "cursors": [
            # A huge cursor capturing every finite pixel, plus a tiny one.
            {"type": "circular", "g": 0.5, "s": 0.25, "radius": 10.0},
            {"type": "circular", "g": 0.0, "s": 0.0, "radius": 0.001},
        ],
    }
    selection_map = _apply_selection(layer, selection)[0].data
    rows = _selection_statistics(layer, selection, selection_map)
    assert len(rows) == 2
    assert rows[0]["region"] == "Cursor 1"
    assert rows[0]["percent"] > 99.0  # captures essentially all valid pixels
    assert rows[1]["count"] == 0


def test_selection_statistics_cluster():
    """Cluster stats sum to 100% of the valid pixels across clusters, for
    GMM (the default method) and k-means."""
    layer = _make_phasor_layer(harmonic=[1, 2])
    selection = {
        "harmonic": 1,
        "mode": "cluster",
        "cluster": {"clusters": 2, "sigma": 2.0},
    }
    selection_map = _apply_selection(layer, selection)[0].data
    rows = _selection_statistics(layer, selection, selection_map)
    assert rows
    assert all(row["type"] == "cluster" for row in rows)
    assert abs(sum(row["percent"] for row in rows) - 100.0) < 1e-6
    # GMM is seeded, so a rerun gives the same clusters.
    rerun = _apply_selection(layer, selection)[0].data
    np.testing.assert_array_equal(rerun, selection_map)

    # K-means labels every valid pixel with phasorpy's label, shifted by one,
    # and leaves infinite coordinates unassigned.
    real = layer.metadata["G"][0]
    imag = layer.metadata["S"][0]
    real.flat[0] = np.inf
    selection["cluster"] = {"method": "kmeans", "clusters": 3}
    selection_map = _apply_selection(layer, selection)[0].data
    finite = np.isfinite(real) & np.isfinite(imag)
    _, _, labels = phasor_cluster_kmeans(
        np.where(finite, real, np.nan),
        np.where(finite, imag, np.nan),
        clusters=3,
        random_state=0,
    )
    np.testing.assert_array_equal(selection_map, labels.astype(int) + 1)
    assert selection_map.flat[0] == 0
    assert np.all(selection_map[finite] >= 1)
    rows = _selection_statistics(layer, selection, selection_map)
    assert [row["region"] for row in rows] == [
        "Cluster 1",
        "Cluster 2",
        "Cluster 3",
    ]
    assert abs(sum(row["percent"] for row in rows) - 100.0) < 1e-6


def test_selection_stats_csv_export(qtbot, make_viewer_model, tmp_path):
    """Enabling selection stats writes one CSV with per-cursor rows."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1, 2]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)
    widget.selection_group.setChecked(True)
    widget._add_cursor_row(0.3, 0.3, 0.1)  # two cursors total
    widget.selection_stats_checkbox.setChecked(True)
    # Selection stats alone are a valid output to run.
    assert widget._has_extra_outputs()

    widget.run_batch()

    csv_path = (
        out_root
        / "Combined analysis"
        / "Statistics"
        / "selection_statistics.csv"
    )
    assert csv_path.exists()
    with open(csv_path, newline="") as handle:
        rows = list(csv.reader(handle))
    # Header + (2 files x 2 cursors) rows.
    assert len(rows) == 1 + 4
    assert rows[0][:3] == ["File", "Region", "Type"]


def test_phasor_export_toggle_overlay_label(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    assert (
        widget.components_plot_toggle.text()
        == "Export Phasor Plot with Components Overlay (PNG)"
    )
    assert "Selection Overlay" in widget.selection_plot_toggle.text()
    # The base phasor plot is governed by the individual / combined export
    # checkboxes (both on by default), not a separate master toggle.
    assert widget.plot_individual_checkbox.isChecked()
    assert widget.plot_combined_checkbox.isChecked()


def test_component_labels_hidden_by_default():
    assert default_component_label_style()["show_labels"] is False


def test_collect_selection(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.selection_group.setChecked(True)
    widget.selection_harmonic_spin.setValue(2)
    widget._add_cursor_row(0.3, 0.3, 0.1)

    selection = widget.build_pipeline([1, 2]).selection
    assert selection["harmonic"] == 2
    assert selection["mode"] == "manual"
    assert len(selection["cursors"]) == 2
    cursor = selection["cursors"][1]
    assert cursor["type"] == "circular"
    assert (cursor["g"], cursor["s"], cursor["radius"]) == (0.3, 0.3, 0.1)
    assert "color" in cursor


def test_selection_elliptic_and_polar_pipeline():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        selection={
            "harmonic": 1,
            "cursors": [
                {
                    "type": "elliptic",
                    "g": 0.4,
                    "s": 0.3,
                    "radius": 0.6,
                    "radius_minor": 0.3,
                    "angle": 0.0,
                },
                {
                    "type": "polar",
                    "phase_min": 0.0,
                    "phase_max": 2.0,
                    "modulation_min": 0.0,
                    "modulation_max": 1.0,
                },
            ],
        }
    )
    extra_layers = apply_pipeline(layer, pipeline)
    assert len(extra_layers) == 1
    assert extra_layers[0].data.shape == layer.data.shape
    assert set(np.unique(extra_layers[0].data)).issubset({0, 1, 2})


def test_collect_selection_cursor_types(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.selection_group.setChecked(True)
    widget._cursor_rows[0]["type"].setCurrentText("Elliptic")
    widget._add_cursor_row()
    widget._cursor_rows[1]["type"].setCurrentText("Polar")

    cursors = widget.build_pipeline([1, 2]).selection["cursors"]
    assert cursors[0]["type"] == "elliptic"
    assert "radius_minor" in cursors[0] and "angle" in cursors[0]
    assert cursors[1]["type"] == "polar"
    assert "phase_min" in cursors[1] and "modulation_max" in cursors[1]


def test_component_lifetime_sets_gs(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.components_group.setChecked(True)
    widget.components_frequency_spin.setText("80.0")
    widget.components_harmonic_spin.setValue(1)
    row = widget._component_rows[0]
    row["lifetime"].setText("4.0")
    widget._on_component_lifetime_edited(row)
    # phasor_from_lifetime(80, 4) lands inside the universal semicircle.
    assert 0.0 < float(row["g"].text()) < 1.0
    assert 0.0 < float(row["s"].text()) < 0.6


def test_filter_param_visibility(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.filter_method_combo.setCurrentText("Median")
    assert not widget.median_filter_widget.isHidden()
    assert widget.wavelet_filter_widget.isHidden()
    widget.filter_method_combo.setCurrentText("Wavelet (binlet pawFLIM)")
    assert widget.median_filter_widget.isHidden()
    assert not widget.wavelet_filter_widget.isHidden()
    widget.threshold_method_combo.setCurrentText("Manual")
    assert not widget.threshold_manual_widget.isHidden()
    widget.threshold_method_combo.setCurrentText("Otsu")
    assert widget.threshold_manual_widget.isHidden()


def test_collect_mapping_and_fret(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Normal Lifetime", "Phase"])
    widget.mapping_frequency_spin.setText("40.0")
    widget.mapping_harmonic_spin.setValue(2)

    widget.fret_group.setChecked(True)
    widget.fret_donor_lifetime_spin.setValue(3.5)

    pipeline = widget.build_pipeline([1, 2])
    assert pipeline.mapping["output_types"] == ["Normal Lifetime", "Phase"]
    assert pipeline.mapping["frequency"] == 40.0
    assert pipeline.mapping["harmonic"] == 2
    assert "colormap" in pipeline.mapping
    assert pipeline.fret["donor_lifetime"] == 3.5
    assert pipeline.fret["harmonic"] == 1


# -- Round 6: mapping multi-output / mesh, streaming, threading -------------


def test_mapping_multi_output_pipeline():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        mapping={
            "output_types": [
                "Apparent Phase Lifetime",
                "Phase",
                "Modulation",
            ],
            "frequency": 80.0,
            "harmonic": 1,
        }
    )
    out = apply_pipeline(layer, pipeline)
    names = [lyr.name for lyr in out]
    assert len(out) == 3
    assert any(n.endswith("[Phase]") for n in names)
    assert any(n.endswith("[Modulation]") for n in names)


def test_mapping_mesh_plot_jobs(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.mapping_group.setChecked(True)
    widget.mapping_plot_toggle.setChecked(True)
    widget.mapping_color_by_combo.setCurrentText("Phase")
    widget.mapping_mesh_phase_checkbox.setChecked(True)
    widget.mapping_mesh_mod_checkbox.setChecked(True)

    jobs = widget._collect_plot_jobs(widget.build_pipeline([1, 2]))
    suffixes = [job["suffix"] for job in jobs]
    assert "mapping_phasor" in suffixes
    assert "mapping_phasor_phase_mesh" in suffixes
    assert "mapping_phasor_modulation_mesh" in suffixes


def test_mapping_mesh_ranges_collected(qtbot, make_viewer_model):
    """Customizable phase/modulation ranges flow into the mesh plot jobs."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.mapping_group.setChecked(True)
    widget.mapping_plot_toggle.setChecked(True)
    # Manual ranges (Auto off) flow through verbatim.
    widget.mapping_range_auto_checkbox.setChecked(False)
    widget.mapping_mesh_phase_checkbox.setChecked(True)
    widget.mapping_phase_min_spin.setValue(0.2)
    widget.mapping_phase_max_spin.setValue(1.1)
    widget.mapping_mod_min_spin.setValue(0.3)
    widget.mapping_mod_max_spin.setValue(0.9)
    widget.mapping_mesh_clip_checkbox.setChecked(False)

    mapping = widget._collect_mapping()
    assert mapping["mesh_phase_range"] == (0.2, 1.1)
    assert mapping["mesh_modulation_range"] == (0.3, 0.9)
    assert mapping["mesh_clip_semicircle"] is False

    jobs = widget._collect_plot_jobs(widget.build_pipeline([1, 2]))
    mesh_jobs = [j for j in jobs if j["overlay"] and j["overlay"].get("mesh")]
    assert mesh_jobs
    for job in mesh_jobs:
        assert job["overlay"]["mesh_phase_range"] == (0.2, 1.1)
        assert job["overlay"]["mesh_modulation_range"] == (0.3, 0.9)
        assert job["overlay"]["mesh_clip_semicircle"] is False


def test_mapping_lifetime_mesh_plot_jobs(qtbot, make_viewer_model):
    """Checked lifetime meshes become mesh plot jobs with their range."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.mapping_group.setChecked(True)
    widget.mapping_plot_toggle.setChecked(True)
    widget.mapping_range_auto_checkbox.setChecked(False)
    assert widget.mapping_lifetime_min_spin.isEnabled()
    widget.mapping_mesh_lifetime_checkboxes["Normal Lifetime"].setChecked(True)
    widget.mapping_lifetime_min_spin.setValue(1.5)
    widget.mapping_lifetime_max_spin.setValue(4.0)
    widget.mapping_frequency_spin.setText("80")
    widget.mapping_harmonic_spin.setValue(1)

    mapping = widget._collect_mapping()
    assert "Normal Lifetime" in mapping["meshes"]
    assert mapping["mesh_lifetime_ranges"] == {"Normal Lifetime": (1.5, 4.0)}

    jobs = widget._collect_plot_jobs(widget.build_pipeline([1, 2]))
    job = next(
        j for j in jobs if j["suffix"] == "mapping_phasor_normal_lifetime_mesh"
    )
    overlay = job["overlay"]
    assert overlay["mesh"] == "Normal Lifetime"
    assert overlay["mesh_frequency"] == 80.0
    assert overlay["mesh_lifetime_ranges"] == {"Normal Lifetime": (1.5, 4.0)}

    # Without a frequency there is no lifetime to draw, so no mesh plot.
    widget.mapping_frequency_spin.setText("")
    jobs = widget._collect_plot_jobs(widget.build_pipeline([1, 2]))
    assert "mapping_phasor_normal_lifetime_mesh" not in [
        j["suffix"] for j in jobs
    ]


def test_lifetime_mesh_uses_each_plots_harmonic():
    """A harmonic-n plot draws its lifetime mesh at n times the frequency."""
    import matplotlib

    matplotlib.use("Agg")
    from phasorpy.plot import PhasorPlot

    from napari_phasors._batch_analysis import (
        _draw_mapping_overlay_mesh,
        _overlay_for_harmonic,
    )

    overlay = {
        "kind": "mapping",
        "mesh": "Apparent Phase Lifetime",
        "mesh_frequency": 80.0,
        "mesh_harmonic": 1,
        "mesh_lifetime_ranges": {"Apparent Phase Lifetime": (1.0, 3.0)},
        "mesh_phase_range": (0.0, 0.2),
        "mesh_modulation_range": (0.0, 0.5),
    }
    assert _overlay_for_harmonic(overlay, 2)["mesh_harmonic"] == 2
    assert overlay["mesh_harmonic"] == 1  # the job's overlay is untouched
    assert _overlay_for_harmonic(None, 2) is None

    plot = PhasorPlot()
    with patch("napari_phasors.phasor_mapping_tab.draw_phasor_mesh") as draw:
        _draw_mapping_overlay_mesh(
            plot, _overlay_for_harmonic(overlay, 2), {}, dpi=72
        )
    kwargs = draw.call_args.kwargs
    assert kwargs["frequency"] == 160.0
    assert kwargs["lifetime_range"] == (1.0, 3.0)
    # A lifetime mesh is restricted by its lifetime range alone.
    assert kwargs["phase_range"] is None
    assert kwargs["modulation_range"] is None

    # No frequency: nothing is drawn.
    with patch("napari_phasors.phasor_mapping_tab.draw_phasor_mesh") as draw:
        _draw_mapping_overlay_mesh(
            plot, {**overlay, "mesh_frequency": 0}, {}, dpi=72
        )
    draw.assert_not_called()


def test_lifetime_mesh_phasor_plot_png(tmp_path):
    """A phasor plot with a lifetime mesh overlay renders to a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    from napari_phasors._batch_analysis import _save_phasor_plot_png

    rng = np.random.default_rng(0)
    real = rng.uniform(0.3, 0.8, 200)
    imag = rng.uniform(0.2, 0.45, 200)
    path = tmp_path / "mesh.png"
    _save_phasor_plot_png(
        real,
        imag,
        {"semi_circle": True, "plot_type": "Scatter"},
        {
            "kind": "mapping",
            "color_by": "None",
            "mesh": "Apparent Modulation Lifetime",
            "mesh_frequency": 80.0,
            "mesh_harmonic": 1,
            "mesh_lifetime_ranges": {
                "Apparent Modulation Lifetime": (1.0, 4.0)
            },
        },
        str(path),
        dpi=72,
    )
    assert path.exists() and path.stat().st_size > 0


def test_draw_phasor_mesh_keeps_square_aspect():
    """The shared mesh helper restores a 1:1 data aspect (no distortion)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from napari_phasors.phasor_mapping_tab import draw_phasor_mesh

    fig, ax = plt.subplots()
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 0.7)
    image = draw_phasor_mesh(
        ax,
        "Phase",
        semicircle=True,
        phase_range=(0.0, 1.0),
        modulation_range=(0.2, 1.0),
        clip_semicircle=True,
    )
    assert image is not None
    assert ax.get_aspect() == 1.0
    plt.close(fig)


def test_progress_is_noop_off_main_thread(qtbot):
    import threading

    from napari_phasors._utils import _NullProgress, show_activity_progress

    result = {}

    def worker():
        result["pbr"] = show_activity_progress("x", total=1)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    # Off the GUI thread a no-op progress is returned (no Qt objects created),
    # so batch worker threads don't trigger Qt timer/parent warnings.
    assert isinstance(result["pbr"], _NullProgress)


def test_threaded_run_processes_all_files(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b", "c"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1, 2]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)
    widget.threads_spin.setValue(3)
    widget.suffix_edit.setText("_analyzed")

    widget.run_batch()

    assert len(list(out_root.rglob("*_analyzed.ome.tif"))) == 3
    assert "3/3 files processed" in widget.status_label.text()


def test_streaming_aggregation_outputs(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"),
        _make_phasor_layer(name="a", harmonic=[1, 2]),
    )
    write_ome_tiff(
        str(in_root / "b.ome.tif"),
        _make_phasor_layer(name="b", harmonic=[1, 2]),
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget.streaming_checkbox.setChecked(True)
    widget._group_config = {
        "mode": "Merged",
        "assignments": {},
        "group_names": {},
        "group_colors": {},
        "show_sd": False,
        "central_tendency": "None",
        "show_legend": True,
    }
    _select_plot_type(widget._plot_combined_controls["type"], "Contour")
    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Normal Lifetime"])
    widget.mapping_export_controls["stats"].setChecked(True)

    widget.run_batch()

    # Streaming combined contour (disk-backed) per harmonic.
    assert (
        out_root
        / "Combined analysis"
        / "Phasor Plots"
        / "combined_contour_H1.png"
    ).exists()
    # Grouped statistics computed exactly from the spilled data.
    grouped_csvs = list(
        out_root.rglob("phasor_mapping_grouped_statistics.csv")
    )
    assert grouped_csvs
    with open(grouped_csvs[0], newline="") as handle:
        rows = list(csv.reader(handle))
    # Header + at least one group row with a positive pixel count.
    assert len(rows) >= 2
    assert int(rows[1][-1]) > 0


def _run_grouped_stats(widget_factory, tmp_path, streaming):
    """Run a small grouped mapping batch and return the stats CSV rows."""
    in_root = tmp_path / ("in_s" if streaming else "in_x")
    in_root.mkdir()
    out_root = tmp_path / ("out_s" if streaming else "out_x")
    out_root.mkdir()
    for name in ("a", "b", "c"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1, 2]),
        )
    widget = widget_factory()
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)
    widget.streaming_checkbox.setChecked(streaming)
    widget._group_config = {
        "mode": "Grouped",
        "assignments": {"a.ome.tif": 1, "b.ome.tif": 1, "c.ome.tif": 2},
        "group_names": {1: "A", 2: "B"},
        "group_colors": {1: "#ff0000", 2: "#0000ff"},
        "show_sd": False,
        "central_tendency": "None",
        "show_legend": True,
    }
    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Normal Lifetime"])
    widget.mapping_export_controls["stats"].setChecked(True)
    widget.run_batch()
    csv_path = next(
        iter(out_root.rglob("phasor_mapping_grouped_statistics.csv"))
    )
    with open(csv_path, newline="") as handle:
        rows = list(csv.reader(handle))
    return {(r[0], r[1]): tuple(r[2:]) for r in rows[1:]}


def test_streaming_matches_exact_stats(qtbot, make_viewer_model, tmp_path):
    def factory():
        widget = BatchAnalysisWidget(make_viewer_model())
        qtbot.addWidget(widget)
        return widget

    exact = _run_grouped_stats(factory, tmp_path, streaming=False)
    streamed = _run_grouped_stats(factory, tmp_path, streaming=True)
    # Streaming spills to disk but computes stats on the full exact data, so
    # mean/median/std/center-of-mass/pixel-count match exactly.
    assert exact == streamed
    assert exact  # non-empty


def test_grouped_histogram_export_with_sd(qtbot, make_viewer_model, tmp_path):
    """Grouped histogram export writes a PNG per analysis output with SD on."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b", "c"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1, 2]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)
    # Two files in group 1, one in group 2, SD shading on.
    widget._group_config = {
        "mode": "Grouped",
        "assignments": {"a.ome.tif": 1, "b.ome.tif": 1, "c.ome.tif": 2},
        "group_names": {1: "A", 2: "B"},
        "group_colors": {1: "#ff0000", 2: "#0000ff"},
        "show_sd": True,
        "central_tendency": "None",
        "show_legend": True,
        "white_background": False,
        "smooth_curves": True,
    }
    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Normal Lifetime"])
    widget.mapping_export_controls["histogram"].setCheckedItems(["PNG", "CSV"])

    widget.run_batch()

    pngs = list(out_root.rglob("*_grouped_histogram.png"))
    assert pngs
    assert all(p.stat().st_size > 0 for p in pngs)


def test_collect_plot_settings(qtbot, make_viewer_model, tmp_path):
    (tmp_path / "a.ome.tif").write_bytes(b"x")
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(tmp_path)
    widget._rescan()
    widget._export_folder = str(tmp_path)

    # A phasor plot alone makes a run valid even without a layer export.
    widget.export_ometiff_checkbox.setChecked(False)
    widget.plot_white_bg_checkbox.setChecked(True)
    widget.plot_colormap_combo.setCurrentText("viridis")
    _select_plot_type(widget.plot_type_combo, "Contour")
    widget.plot_center_checkbox.setChecked(True)
    widget._update_run_enabled()
    assert widget.run_button.isEnabled()
    assert widget._run_validation() is None

    plot_settings = widget._collect_plot_settings()
    assert plot_settings["white_background"] is True
    assert plot_settings["colormap"] == "viridis"
    assert plot_settings["plot_type"] == "Contour"
    assert plot_settings["show_center"] is True
    # The shared zoom settings ride along on the display dict.
    assert plot_settings["zoom"]["export"] is False


def test_store_plot_settings():
    layer = _make_phasor_layer()
    _store_plot_settings(
        layer,
        {
            "semi_circle": False,
            "log_scale": True,
            "white_background": True,
            "colormap": "viridis",
        },
    )
    settings = layer.metadata["settings"]
    assert settings["semi_circle"] is False
    assert settings["log_scale"] is True
    assert settings["white_background"] is True
    assert settings["colormap"] == "viridis"


def test_run_batch_plot_settings_and_centers(
    qtbot, make_viewer_model, tmp_path
):
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"),
        _make_phasor_layer(name="a", harmonic=[1, 2]),
    )
    write_ome_tiff(
        str(in_root / "b.ome.tif"),
        _make_phasor_layer(name="b", harmonic=[1, 2]),
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)
    widget.suffix_edit.setText("_analyzed")

    widget.plot_white_bg_checkbox.setChecked(True)
    widget.plot_colormap_combo.setCurrentText("viridis")
    widget.plot_centers_checkbox.setChecked(True)

    widget.run_batch()

    # Phasor centers CSV: header + 2 files x 2 harmonics.
    centers_csv = out_root / "Phasor Centers" / "phasor_centers.csv"
    assert centers_csv.exists()
    with open(centers_csv, newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["File", "Harmonic", "Center G", "Center S"]
    assert len(rows) == 1 + 2 * 2

    # One phasor-plot PNG per file per harmonic.
    plots = list(out_root.rglob("*_phasor_plot_H*.png"))
    assert len(plots) == 4

    # Plot settings persisted into the exported OME-TIFF.
    persisted = read_ome_tiff_settings(
        str(out_root / "OME-TIFF" / "a_analyzed.ome.tif")
    )
    assert persisted["white_background"] is True
    assert persisted["colormap"] == "viridis"


def test_run_batch_exports_phasor_plots(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"),
        _make_phasor_layer(name="a", harmonic=[1, 2]),
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)

    # Base phasor plot from Plot Settings (individual export on by default).
    # Components phasor plot (with component overlay).
    widget.components_group.setChecked(True)
    widget.components_plot_toggle.setChecked(True)

    widget.run_batch()

    plots = {p.name for p in out_root.rglob("*.png")}
    # One PNG per harmonic (data has harmonics 1 and 2).
    assert any("_phasor_plot_H1.png" in name for name in plots)
    assert any("_phasor_plot_H2.png" in name for name in plots)
    assert any("_components_phasor_H1.png" in name for name in plots)


# -- Round 4: colormaps, clustering, per-tab exports -----------------------


def test_mapping_colormap_and_contrast():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        mapping={
            "output_type": "Normal Lifetime",
            "frequency": 80.0,
            "harmonic": 1,
            "colormap": "viridis",
            "contrast_limits": (0.0, 5.0),
        }
    )
    out = apply_pipeline(layer, pipeline)[0]
    assert out.colormap.name == "viridis"
    assert tuple(out.contrast_limits) == (0.0, 5.0)


def test_component_colormaps():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        components={
            "analysis_type": "fit",
            "names": ["A", "B", "C"],
            "component_real": [0.1, 0.5, 0.8],
            "component_imag": [0.2, 0.4, 0.3],
            "colormaps": ["magma", "viridis", "turbo"],
            "contrast_limits": None,
            "harmonic": 1,
        }
    )
    layers = apply_pipeline(layer, pipeline)
    assert [lyr.colormap.name for lyr in layers] == [
        "magma",
        "viridis",
        "turbo",
    ]


def test_selection_cluster_pipeline():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        selection={
            "harmonic": 1,
            "mode": "cluster",
            "cursors": [],
            "cluster": {"clusters": 2, "sigma": 2.0},
        }
    )
    extra_layers = apply_pipeline(layer, pipeline)
    assert len(extra_layers) == 1
    assert extra_layers[0].name == "FLIM data [Cluster selection]"
    assert extra_layers[0].data.shape == layer.data.shape


def test_collect_cursor_color(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.selection_group.setChecked(True)
    cursors = widget.build_pipeline([1, 2]).selection["cursors"]
    assert cursors[0]["color"].startswith("#")


def test_collect_selection_cluster_mode(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.selection_group.setChecked(True)
    idx = widget.selection_mode_combo.findData("cluster")
    widget.selection_mode_combo.setCurrentIndex(idx)
    widget.cluster_count_spin.setValue(3)
    selection = widget.build_pipeline([1, 2]).selection
    assert selection["mode"] == "cluster"
    assert selection["cluster"]["clusters"] == 3
    assert selection["cluster"]["method"] == "gmm"
    assert not widget.cluster_sigma_spin.isHidden()

    # Sigma only applies to GMM.
    widget.cluster_method_combo.setCurrentText("K-means")
    assert widget.cluster_sigma_spin.isHidden()
    assert widget.build_pipeline([1, 2]).selection["cluster"]["method"] == (
        "kmeans"
    )


def test_per_tab_exports_end_to_end(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(str(in_root / "a.ome.tif"), _make_phasor_layer(name="a"))

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget.mapping_group.setChecked(True)
    widget.mapping_export_controls["stats"].setChecked(True)
    widget.mapping_export_controls["histogram"].setCheckedItems(["PNG", "CSV"])

    widget.run_batch()

    assert list(out_root.rglob("phasor_mapping_statistics.csv"))
    assert list(out_root.rglob("*_histogram.png"))
    assert list(out_root.rglob("*_histogram.csv"))


# -- Round 5: grouping / aggregate outputs ---------------------------------


def test_group_for_modes(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    # Default Merged: everything is one group.
    assert (
        widget._group_for("a.ome.tif")[0] == widget._group_for("b.ome.tif")[0]
    )

    widget._group_config = {
        "mode": "Grouped",
        "assignments": {"a.ome.tif": 1, "b.ome.tif": 2},
        "group_names": {1: "Ctrl", 2: "Treated"},
        "group_colors": {1: "#ff0000", 2: "#0000ff"},
        "show_sd": False,
        "central_tendency": "None",
        "show_legend": True,
    }
    assert widget._group_for("a.ome.tif") == (1, "Ctrl", "#ff0000")
    assert widget._group_for("b.ome.tif") == (2, "Treated", "#0000ff")
    # A file assigned to no group joins none, rather than falling into
    # group 1 and corrupting its combined output.
    assert widget._group_for("c.ome.tif") == (None, None, None)


def test_warn_unassigned_files_before_grouped_run(
    qtbot, make_viewer_model, monkeypatch
):
    """A grouped run names the scanned files that belong to no group."""
    import napari_phasors._batch_analysis as batch_mod

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    warnings = []
    monkeypatch.setattr(
        batch_mod, "show_warning", lambda msg: warnings.append(msg)
    )

    files = ["/data/a.ome.tif", "/data/b.ome.tif", "/data/new.ome.tif"]

    # Merged mode says nothing.
    widget._group_config = {"mode": "Merged"}
    widget._warn_unassigned_files(files)
    assert warnings == []

    widget._group_config = {
        "mode": "Grouped",
        "assignments": {"a.ome.tif": 1, "b.ome.tif": 2},
    }
    widget._warn_unassigned_files(files)
    assert len(warnings) == 1
    assert "new.ome.tif" in warnings[0]

    # Nothing to report once every file has a group.
    warnings.clear()
    widget._group_config["assignments"]["new.ome.tif"] = 1
    widget._warn_unassigned_files(files)
    assert warnings == []

    # Grouped mode with nothing assigned at all names every file.
    widget._group_config = {"mode": "Grouped", "assignments": {}}
    widget._warn_unassigned_files(files)
    assert len(warnings) == 1
    assert "a.ome.tif" in warnings[0]


def test_contour_key_styles_grouped(qtbot, make_viewer_model):
    """Grouped contour styles map each group id to its dialog style."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._group_config.update(
        {
            "mode": "Grouped",
            "contour_group_styles": {
                1: {"mode": "colormap", "colormap": "viridis"},
                2: {"mode": "solid", "color": (1.0, 0.0, 0.0)},
            },
        }
    )
    # items are (key, real, imag); the key is the group id in Grouped mode.
    items = [(1, [0.1], [0.2]), (2, [0.3], [0.4])]
    styles = widget._contour_key_styles(items)
    assert styles[1]["colormap"] == "viridis"
    assert styles[2]["mode"] == "solid"


def test_contour_key_styles_merged(qtbot, make_viewer_model):
    """Merged mode applies the single merged contour style to its key."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._group_config.update(
        {
            "mode": "Merged",
            "contour_merged_style": "colormap",
            "contour_merged_colormap": "magma",
        }
    )
    styles = widget._contour_key_styles([(0, [0.1], [0.2])])
    assert styles[0]["colormap"] == "magma"


def test_run_batch_grouped_outputs(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"),
        _make_phasor_layer(name="a", harmonic=[1, 2]),
    )
    write_ome_tiff(
        str(in_root / "b.ome.tif"),
        _make_phasor_layer(name="b", harmonic=[1, 2]),
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget._group_config = {
        "mode": "Grouped",
        "assignments": {"a.ome.tif": 1, "b.ome.tif": 2},
        "group_names": {1: "Ctrl", 2: "Treated"},
        "group_colors": {1: "#ff0000", 2: "#0000ff"},
        "show_sd": True,
        "central_tendency": "Mean",
        "show_legend": True,
    }
    _select_plot_type(widget._plot_combined_controls["type"], "Contour")
    widget.plot_center_checkbox.setChecked(True)
    widget.mapping_group.setChecked(True)
    widget.mapping_export_controls["histogram"].setCheckedItems(["PNG", "CSV"])
    widget.mapping_export_controls["stats"].setChecked(True)

    widget.run_batch()

    # Combined per-group contour, one per harmonic; the phasor center is drawn
    # onto the contour plot itself rather than a separate centers PNG.
    combined_dir = out_root / "Combined analysis" / "Phasor Plots"
    assert (combined_dir / "combined_contour_H1.png").exists()
    assert (combined_dir / "combined_contour_H2.png").exists()
    assert not (combined_dir / "combined_phasor_centers_H1.png").exists()
    # Grouped histogram + grouped statistics (one row per group).
    assert list(out_root.rglob("phasor_mapping_*_grouped_histogram.png"))
    grouped_csvs = list(
        out_root.rglob("phasor_mapping_grouped_statistics.csv")
    )
    assert grouped_csvs
    with open(grouped_csvs[0], newline="") as handle:
        rows = list(csv.reader(handle))
    groups = {row[1] for row in rows[1:]}
    assert groups == {"Ctrl", "Treated"}


def test_group_config_persisted_and_restored(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    layer = _make_phasor_layer()
    _store_plot_settings(
        layer,
        {
            "semi_circle": True,
            "log_scale": False,
            "white_background": False,
            "colormap": "turbo",
        },
        {
            "mode": "Grouped",
            "assignments": {"a.ome.tif": 2},
            "group_names": {2: "Treated"},
            "group_colors": {2: "#0000ff"},
            "show_sd": True,
            "central_tendency": "Median",
            "show_legend": False,
        },
    )
    stored = layer.metadata["settings"]
    assert "batch_group_config" in stored

    widget._apply_settings_to_ui(stored)
    assert widget._group_config["mode"] == "Grouped"
    assert widget._group_config["group_names"][2] == "Treated"
    assert widget._group_config["central_tendency"] == "Median"


# -- Round 7: image-file masking ------------------------------------------


def test_apply_image_mask():
    layer = _make_phasor_layer(harmonic=[1, 2])
    mask = np.zeros(layer.data.shape, dtype=np.uint8)
    mask[0, :] = 255  # keep first row, exclude the rest

    _apply_image_mask(layer, mask, invert=False)

    assert not np.isnan(layer.data[0]).any()
    assert np.isnan(layer.data[1]).all()
    # G/S (harmonics, *spatial) are masked on every harmonic.
    assert np.isnan(layer.metadata["G"][:, 1, :]).all()
    assert not np.isnan(layer.metadata["G"][:, 0, :]).any()
    assert layer.metadata["mask_invert"] is False


def test_apply_image_mask_invert():
    layer = _make_phasor_layer(harmonic=[1, 2])
    mask = np.zeros(layer.data.shape, dtype=np.uint8)
    mask[0, :] = 1
    _apply_image_mask(layer, mask, invert=True)
    # Inverted: pixels inside the mask (row 0) are excluded instead.
    assert np.isnan(layer.data[0]).all()
    assert not np.isnan(layer.data[1]).any()


def test_apply_image_mask_shape_mismatch():
    layer = _make_phasor_layer(harmonic=[1, 2])
    bad = np.ones((3, 3), dtype=np.uint8)
    try:
        _apply_image_mask(layer, bad)
    except ValueError as exc:
        assert "shape" in str(exc)
    else:
        raise AssertionError("expected ValueError for shape mismatch")


def test_mask_pipeline():
    layer = _make_phasor_layer(harmonic=[1, 2])
    mask = np.zeros(layer.data.shape, dtype=np.uint8)
    mask[0, :] = 1
    pipeline = BatchPipeline(mask={"array": mask, "invert": False})
    apply_pipeline(layer, pipeline)
    assert np.isnan(layer.data[1]).all()


def test_mask_name_matching(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    masks = tmp_path / "masks"
    masks.mkdir()
    for name in ("ABC", "XYZ"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1, 2]),
        )
    (masks / "ABC_mask.png").write_bytes(b"")
    (masks / "mask_XYZ.png").write_bytes(b"")
    (masks / "unrelated.png").write_bytes(b"")

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.masks_group.setChecked(True)
    widget._mask_folders = [str(masks)]
    widget._scan_mask_files()

    chosen = {
        os.path.basename(path): os.path.basename(row["combo"].currentData())
        for path, row in widget._mask_rows.items()
    }
    assert chosen["ABC.ome.tif"] == "ABC_mask.png"
    assert chosen["XYZ.ome.tif"] == "mask_XYZ.png"


def test_run_batch_with_masks(qtbot, make_viewer_model, tmp_path):
    import imageio.v3 as iio

    in_root = tmp_path / "in"
    in_root.mkdir()
    masks = tmp_path / "masks"
    masks.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()

    layer = _make_phasor_layer(name="ABC", harmonic=[1, 2])
    write_ome_tiff(str(in_root / "ABC.ome.tif"), layer)
    mask = np.zeros(layer.data.shape, dtype=np.uint8)
    mask[0, :] = 255
    iio.imwrite(str(masks / "ABC_mask.png"), mask)

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1, 2")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)
    widget.suffix_edit.setText("_analyzed")
    widget.masks_group.setChecked(True)
    widget._mask_folders = [str(masks)]
    widget._scan_mask_files()

    widget.run_batch()

    out = out_root / "OME-TIFF" / "ABC_analyzed.ome.tif"
    assert out.exists()
    reader = napari_get_reader(str(out))
    result = reader(str(out))
    g_array = result[0][1]["metadata"]["G"]
    # Excluded row is NaN; kept row is finite.
    assert np.isnan(g_array[:, 1, :]).all()
    assert not np.isnan(g_array[:, 0, :]).any()


def test_derive_output_path_preserve_and_flatten(
    qtbot, make_viewer_model, tmp_path
):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    in_root = tmp_path / "in"
    out_root = tmp_path / "out"
    (in_root / "cond1").mkdir(parents=True)
    src = str(in_root / "cond1" / "sample.ome.tif")
    widget._input_folder = str(in_root)
    widget._export_folder = str(out_root)

    preserved = widget._derive_output_path(
        src, ".ome.tif", "_analyzed", preserve=True
    )
    assert preserved.endswith(os.path.join("cond1", "sample_analyzed"))

    flat = widget._derive_output_path(
        src, ".ome.tif", "_analyzed", preserve=False
    )
    assert os.path.dirname(flat) == str(out_root)
    assert flat.endswith("sample_analyzed")


# -- End to end ------------------------------------------------------------


def test_run_batch_end_to_end(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    sub = in_root / "cond1"
    sub.mkdir(parents=True)
    out_root = tmp_path / "out"
    out_root.mkdir()

    # Two phasor OME-TIFF inputs, one nested in a subfolder.
    layer_a = _make_phasor_layer(name="a")
    write_ome_tiff(str(in_root / "a.ome.tif"), layer_a)
    layer_b = _make_phasor_layer(name="b")
    write_ome_tiff(str(sub / "b.ome.tif"), layer_b)

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    widget._input_folder = str(in_root)
    widget.subfolders_checkbox.setChecked(True)
    widget._rescan()
    # Select the OME-TIFF format.
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)

    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)
    widget.export_csv_checkbox.setChecked(True)
    widget.export_image_checkbox.setChecked(False)
    widget.suffix_edit.setText("_analyzed")

    widget.filter_group.setChecked(True)
    widget.filter_method_combo.setCurrentText("Median")
    widget.threshold_method_combo.setCurrentText("Manual")

    widget.run_batch()

    # Outputs preserve the subfolder tree and original names + suffix.
    out_a = out_root / "OME-TIFF" / "a_analyzed.ome.tif"
    out_b = out_root / "OME-TIFF" / "cond1" / "b_analyzed.ome.tif"
    assert out_a.exists()
    assert out_b.exists()
    assert (out_root / "CSV" / "a_analyzed.csv").exists()

    # Re-readable via the normal reader.
    reader = napari_get_reader(str(out_a))
    assert reader is not None
    result = reader(str(out_a))
    assert result and "G" in result[0][1]["metadata"]


def test_run_batch_exports_extra_layers(qtbot, make_viewer_model, tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(str(in_root / "a.ome.tif"), _make_phasor_layer(name="a"))

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)

    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)
    widget.export_csv_checkbox.setChecked(False)
    widget.export_image_checkbox.setChecked(False)
    widget.suffix_edit.setText("_analyzed")

    # Mapping and selection both produce extra exported layers, and so do
    # parameters computed on the mapping's outputs.
    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Normal Lifetime"])
    widget.selection_group.setChecked(True)
    widget.parameters_group.setChecked(True)
    widget.parameters_edit.setPlainText("Rate = 1 / Normal_Lifetime")
    widget.parameters_export_controls["stats"].setChecked(True)

    widget.run_batch()

    # The colormapped mapping image is exported as PNG (per-tab default) into
    # its analysis subfolder; the main layer and selection labels are OME-TIFF.
    ome_files = [p.name for p in out_root.rglob("*.ome.tif")]
    assert any(name.startswith("a_analyzed") for name in ome_files)
    mapping_images = list(
        (
            out_root
            / "Phasor Mapping"
            / "Individual image analysis"
            / "Images"
        ).glob("*.png")
    )
    assert mapping_images
    assert list((out_root / "Parameters").rglob("*Rate*.png"))
    assert list((out_root / "Parameters").rglob("*.csv"))


# -- Round 5: component overlay style + export modes -----------------------


def test_collect_components_includes_overlay_style(qtbot, make_viewer_model):
    """_collect_components carries line/label style and a colormap ramp."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget.components_group.setChecked(True)
    # Customize the overlay style state (as the dialogs would).
    widget._component_line_style["line_width"] = 5.0
    widget._component_line_style["show_colormap_line"] = True
    widget._component_label_style["bold"] = True
    widget._component_rows[0]["colormap"].setCurrentText("viridis")

    components = widget.build_pipeline([1, 2]).components
    assert components["line_style"]["line_width"] == 5.0
    assert components["label_style"]["bold"] is True
    # The colormap ramp drives the colormap line / dot colors.
    assert components["fractions_colormap"] is not None
    assert len(components["fractions_colormap"]) > 1


def test_component_dot_colors_linear_uses_colormap_ends():
    """2-component Linear Projection dots take the colormap-end colors."""
    from napari_phasors._batch_analysis import (
        _colormap_color_list,
        _component_dot_colors,
    )

    ramp = _colormap_color_list("viridis")
    colors = _component_dot_colors(
        "Linear Projection",
        ["viridis", "viridis"],
        ramp,
        (0.0, 1.0),
        True,
        "dimgray",
    )
    assert len(colors) == 2
    # Component 1 maps to fraction 1.0 (ramp end), component 2 to 0.0 (start).
    assert colors[0] == ramp[-1]
    assert colors[1] == ramp[0]

    # With one of three removed, the other two take the ends.
    colors = _component_dot_colors(
        "Linear Projection",
        ["viridis"] * 3,
        ramp,
        (0.0, 1.0),
        True,
        "dimgray",
        removed=1,
    )
    assert colors == [ramp[-1], "dimgray", ramp[0]]


def test_component_dot_colors_default_when_no_colormap_line():
    """With the overlay colormap off, all dots use the default color."""
    from napari_phasors._batch_analysis import _component_dot_colors

    colors = _component_dot_colors(
        "Linear Projection",
        ["viridis", "magma"],
        None,
        (0.0, 1.0),
        False,
        "dimgray",
    )
    assert colors == ["dimgray", "dimgray"]


def test_run_batch_components_plot_with_style(
    qtbot, make_viewer_model, tmp_path
):
    """End-to-end: a styled component overlay renders without error."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"), _make_phasor_layer(name="a", harmonic=[1])
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget.components_group.setChecked(True)
    widget.components_plot_toggle.setChecked(True)
    # Colormap line on with a custom width.
    widget._component_line_style["show_colormap_line"] = True
    widget._component_line_style["line_width"] = 4.0
    widget._component_rows[0]["g"].setText("0.8")
    widget._component_rows[0]["s"].setText("0.3")
    widget._component_rows[1]["g"].setText("0.2")
    widget._component_rows[1]["s"].setText("0.3")

    widget.run_batch()

    plots = {p.name for p in out_root.rglob("*.png")}
    assert any("_components_phasor_H1.png" in name for name in plots)


def test_default_component_line_style_has_histogram_keys():
    """The batch line style exposes the fraction histogram overlay controls."""
    from napari_phasors._batch_analysis import default_component_line_style

    style = default_component_line_style()
    assert style["show_fraction_histogram"] is False
    assert style["histogram_overlay_height"] == 0.3
    assert style["histogram_offset"] == 0.0
    assert style["histogram_alpha"] == 0.75


def test_components_overlay_injects_fraction_data():
    """Fraction data is computed and attached only for linear projections with
    the histogram overlay enabled."""
    rng = np.random.default_rng(0)
    real = rng.uniform(0.2, 0.8, 500)
    imag = rng.uniform(0.1, 0.5, 500)
    base = {
        "kind": "components",
        "components": {
            "analysis_type": "linear",
            "component_real": [0.2, 0.8],
            "component_imag": [0.1, 0.5],
            "line_style": {"show_fraction_histogram": True},
        },
    }
    out = BatchAnalysisWidget._components_overlay_with_fraction_data(
        base, real, imag
    )
    assert "fraction_data" in out
    assert out["fraction_data"].shape == real.shape
    # The original overlay is not mutated.
    assert "fraction_data" not in base

    # Disabled overlay -> unchanged (no fraction data attached).
    base["components"]["line_style"]["show_fraction_histogram"] = False
    assert (
        "fraction_data"
        not in BatchAnalysisWidget._components_overlay_with_fraction_data(
            base, real, imag
        )
    )


def test_draw_fraction_histogram_overlay_shared_helper():
    """The shared overlay helper draws a single gradient image artist."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.image import AxesImage

    from napari_phasors.components_tab import (
        draw_fraction_histogram_overlay,
    )

    fig, ax = plt.subplots()
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 0.7)
    rng = np.random.default_rng(1)
    values = np.clip(rng.normal(0.4, 0.15, 5000), 0, 1)
    ramp = plt.get_cmap("jet")(np.linspace(0, 1, 256))

    artists = draw_fraction_histogram_overlay(
        ax, 0.2, 0.1, 0.8, 0.5, values, ramp, height=0.3
    )
    assert artists is not None
    assert len(artists) == 1
    assert isinstance(artists[0], AxesImage)

    # Empty data draws nothing.
    assert (
        draw_fraction_histogram_overlay(
            ax, 0.2, 0.1, 0.8, 0.5, np.array([]), ramp
        )
        is None
    )
    plt.close(fig)


def test_run_batch_components_plot_with_fraction_histogram(
    qtbot, make_viewer_model, tmp_path
):
    """End-to-end: the fraction histogram overlay renders in a batch export."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"), _make_phasor_layer(name="a", harmonic=[1])
    )

    viewer = make_viewer_model()
    reference = _make_phasor_layer(name="reference", harmonic=[1, 2])
    viewer.add_layer(reference)
    widget = BatchAnalysisWidget(viewer)
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget.components_group.setChecked(True)
    widget.components_plot_toggle.setChecked(True)
    widget._component_line_style["show_colormap_line"] = True
    widget._component_line_style["show_fraction_histogram"] = True
    widget._component_line_style["histogram_overlay_height"] = 0.4
    widget._component_rows[0]["g"].setText("0.8")
    widget._component_rows[0]["s"].setText("0.3")
    widget._component_rows[1]["g"].setText("0.2")
    widget._component_rows[1]["s"].setText("0.3")

    widget.run_batch()

    plots = {p.name for p in out_root.rglob("*.png")}
    assert any("_components_phasor_H1.png" in name for name in plots)

    # Absolute concentration: maps, histograms with units, statistics and
    # plots, for two files.
    write_ome_tiff(
        str(in_root / "b.ome.tif"), _make_phasor_layer(name="b", harmonic=[1])
    )
    widget._rescan()
    _concentration_ready(widget, reference)
    widget.concentration_second_checkbox.setChecked(True)
    widget.concentration_ratio_edit.setText("2")
    widget.plot_combined_checkbox.setChecked(True)
    controls = widget.components_export_controls
    controls["stats"].setChecked(True)
    controls["histogram"].setCheckedItems(["PNG"])
    widget.run_batch()
    files = {path.name for path in out_root.rglob("*") if path.is_file()}
    for label in ("Free", "Bound", "Total"):
        assert f"a_{label}_concentration.png" in files
        assert f"a_{label}_concentration_histogram.png" in files
        assert (
            f"components_{label}_concentration_grouped_histogram.png" in files
        )
    assert widget._output_axis_labels == {
        "Free concentration": "Free concentration (mM)",
        "Bound concentration": "Bound concentration (mM)",
        "Total concentration": "Total concentration (mM)",
    }
    with open(next(out_root.rglob("components_statistics.csv"))) as handle:
        rows = list(csv.DictReader(handle))
    assert {row["Output"] for row in rows} == {
        "Free concentration",
        "Bound concentration",
        "Total concentration",
    }
    assert len({row["File"] for row in rows}) == 2


def test_combined_merged_histogram_exported(
    qtbot, make_viewer_model, tmp_path
):
    """Histogram plot type with Combined on pools all files into one PNG."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    _select_plot_type(widget._plot_combined_controls["type"], "Histogram")
    widget.plot_combined_checkbox.setChecked(True)
    widget._group_config["mode"] = "Merged"

    widget.run_batch()

    assert (
        out_root
        / "Combined analysis"
        / "Phasor Plots"
        / "combined_phasor_H1.png"
    ).exists()


def test_individual_checkbox_gates_per_file_plots(
    qtbot, make_viewer_model, tmp_path
):
    """Unchecking Individual suppresses the per-file base phasor plots."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"), _make_phasor_layer(name="a", harmonic=[1])
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    _select_plot_type(widget._plot_combined_controls["type"], "Histogram")
    widget.plot_individual_checkbox.setChecked(False)
    widget.plot_combined_checkbox.setChecked(True)

    widget.run_batch()

    per_file = list(out_root.rglob("*_phasor_plot_H*.png"))
    assert per_file == []
    # Combined output is still produced.
    assert (
        out_root
        / "Combined analysis"
        / "Phasor Plots"
        / "combined_phasor_H1.png"
    ).exists()


def test_combined_contour_grouped_with_styles(
    qtbot, make_viewer_model, tmp_path
):
    """Contour + Grouped + per-group styles renders a combined contour PNG."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    _select_plot_type(widget._plot_combined_controls["type"], "Contour")
    widget.plot_combined_checkbox.setChecked(True)
    widget._group_config.update(
        {
            "mode": "Grouped",
            "assignments": {"a.ome.tif": 1, "b.ome.tif": 2},
            "group_names": {1: "A", 2: "B"},
            "contour_group_styles": {
                1: {"mode": "colormap", "colormap": "viridis"},
                2: {"mode": "solid", "color": (1.0, 0.0, 0.0)},
            },
        }
    )

    widget.run_batch()

    assert (
        out_root
        / "Combined analysis"
        / "Phasor Plots"
        / "combined_contour_H1.png"
    ).exists()


def test_open_plot_group_dialog_round_trips_groups(
    qtbot, make_viewer_model, tmp_path, monkeypatch
):
    """The Configure Groups dialog persists assignments + legend into config."""
    from qtpy.QtWidgets import QDialog

    import napari_phasors.plotter as plotter_mod

    write_ome_tiff(str(tmp_path / "a.ome.tif"), _make_phasor_layer(name="a"))
    write_ome_tiff(str(tmp_path / "b.ome.tif"), _make_phasor_layer(name="b"))

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(tmp_path)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    # Two groups must be assigned before opening, since the groups-only dialog
    # builds its rows from the existing assignments.
    widget._group_config["assignments"] = {
        "a.ome.tif": 1,
        "b.ome.tif": 2,
    }

    # Drive the dialog non-interactively: it opens locked to Grouped mode.
    def fake_exec(self):
        self._show_legend_checkbox.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(
        plotter_mod.ContourLayerSettingsDialog, "exec", fake_exec
    )
    widget._open_plot_group_dialog()

    assert widget._group_config["mode"] == "Grouped"
    assert set(widget._group_config["assignments"].values()) == {1, 2}
    assert widget._group_config["show_legend"] is False
    # Per-group contour styling is captured for the renderer.
    assert "contour_group_styles" in widget._group_config


def test_histogram_settings_dialog_stores_the_legend_location(
    qtbot, make_viewer_model, tmp_path, monkeypatch
):
    """The histogram settings dialog keeps where the legend was placed."""
    from qtpy.QtWidgets import QDialog

    from napari_phasors._utils import HistogramSettingsDialog

    write_ome_tiff(str(tmp_path / "a.ome.tif"), _make_phasor_layer(name="a"))

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(tmp_path)
    widget._rescan()
    widget.format_combobox.setCurrentIndex(
        widget.format_combobox.findData(".ome.tif")
    )
    assert widget._group_config["legend_placement"] == "inside"
    assert widget._group_config["legend_position"] == "upper right"

    opened_on = []

    def fake_exec(self):
        opened_on.append(
            (self.get_legend_placement(), self.get_legend_position())
        )
        self.legend_placement_combo.setCurrentIndex(
            self.legend_placement_combo.findData("outside")
        )
        self.legend_position_combo.setCurrentIndex(
            self.legend_position_combo.findData("bottom")
        )
        return QDialog.Accepted

    monkeypatch.setattr(HistogramSettingsDialog, "exec", fake_exec)
    widget._open_group_dialog()

    assert widget._group_config["legend_placement"] == "outside"
    assert widget._group_config["legend_position"] == "bottom"

    # Reopening starts from the stored choice.
    widget._open_group_dialog()
    assert opened_on == [("inside", "upper right"), ("outside", "bottom")]


def test_group_config_legend_location_survives_copy_settings(
    qtbot, make_viewer_model
):
    """The legend location is stored with the layer and restored from it."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    layer = _make_phasor_layer()
    plot_settings = {
        "semi_circle": True,
        "log_scale": False,
        "white_background": False,
        "colormap": "turbo",
    }

    config = default_group_config()
    config.update(legend_placement="outside", legend_position="top")
    _store_plot_settings(layer, plot_settings, config)
    stored = layer.metadata["settings"]["batch_group_config"]
    assert stored["legend_placement"] == "outside"
    assert stored["legend_position"] == "top"

    widget._apply_settings_to_ui(layer.metadata["settings"])
    assert widget._group_config["legend_placement"] == "outside"
    assert widget._group_config["legend_position"] == "top"

    # Settings saved before the option existed use the default location.
    _store_plot_settings(layer, plot_settings, {"mode": "Merged"})
    del layer.metadata["settings"]["batch_group_config"]["show_legend"]
    widget._apply_settings_to_ui(layer.metadata["settings"])
    assert widget._group_config["legend_placement"] == "inside"
    assert widget._group_config["legend_position"] == "upper right"


def test_export_histogram_places_the_legend(qtbot):
    """Batch histograms are drawn with the configured legend location."""
    from napari_phasors._batch_analysis import (
        _new_export_histogram,
        default_group_config,
    )

    config = default_group_config()
    hw = _new_export_histogram(config, "Lifetime")
    assert (hw._legend_placement, hw._legend_position) == (
        "inside",
        "upper right",
    )

    config.update(legend_placement="outside", legend_position="bottom")
    hw = _new_export_histogram(config, "Lifetime")
    assert (hw._legend_placement, hw._legend_position) == (
        "outside",
        "bottom",
    )

    # A location that no longer exists falls back rather than failing.
    config.update(legend_placement="outside", legend_position="lower left")
    hw = _new_export_histogram(config, "Lifetime")
    assert (hw._legend_placement, hw._legend_position) == ("outside", "right")


# -- Round 6: clean export names + per-tab combined phasor plots -----------


def test_analysis_histogram_filename_no_duplication(
    qtbot, make_viewer_model, tmp_path
):
    """Histogram files are named <stem>_<label>_histogram with no repetition."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "sample one.ome.tif"),
        _make_phasor_layer(name="sample one", harmonic=[1]),
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.suffix_edit.setText("")
    widget.export_ometiff_checkbox.setChecked(False)

    widget.components_group.setChecked(True)
    widget._component_rows[0]["g"].setText("0.8")
    widget._component_rows[0]["s"].setText("0.3")
    widget._component_rows[1]["g"].setText("0.2")
    widget._component_rows[1]["s"].setText("0.3")
    widget.components_export_controls["histogram"].setCheckedItems(
        ["PNG", "CSV"]
    )

    widget.run_batch()

    hist_csvs = list(out_root.rglob("*_histogram.csv"))
    names = {p.name for p in hist_csvs}
    # Clean: source stem (kept verbatim) once, the safe-ified analysis label,
    # then _histogram. The label's spaces become underscores; the file stem is
    # left untouched. Directory iteration order isn't guaranteed across
    # filesystems, so check set membership rather than indexing into the
    # glob result.
    assert "sample one_Component_1_fraction_histogram.csv" in names
    # No leftover layer-name duplication.
    for name in names:
        assert "Intensity" not in name
        assert name.count("sample one") == 1


def test_combined_components_phasor_merged(qtbot, make_viewer_model, tmp_path):
    """Components phasor plot can be exported combined (merged) across files."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    # Components phasor plot enabled; base Plot Settings tab left disabled.
    widget.components_group.setChecked(True)
    widget.components_plot_toggle.setChecked(True)
    widget.plot_individual_checkbox.setChecked(True)
    widget.plot_combined_checkbox.setChecked(True)
    widget._group_config["mode"] = "Merged"

    widget.run_batch()

    combined = list(out_root.rglob("combined_components_phasor_H1.png"))
    assert combined, "expected a merged combined components phasor plot"
    # Individual per-file plots are also produced (exclude the combined one).
    per_file = [
        p
        for p in out_root.rglob("*_components_phasor_H1.png")
        if not p.name.startswith("combined_")
    ]
    assert {p.name for p in per_file} == {
        "a_components_phasor_H1.png",
        "b_components_phasor_H1.png",
    }


def test_combined_components_phasor_grouped(
    qtbot, make_viewer_model, tmp_path
):
    """Grouped mode yields one combined components plot per group."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b", "c"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget.components_group.setChecked(True)
    widget.components_plot_toggle.setChecked(True)
    widget.plot_individual_checkbox.setChecked(False)  # combined only
    widget.plot_combined_checkbox.setChecked(True)
    widget._group_config.update(
        {
            "mode": "Grouped",
            "assignments": {
                "a.ome.tif": 1,
                "b.ome.tif": 1,
                "c.ome.tif": 2,
            },
            "group_names": {1: "GroupA", 2: "GroupB"},
        }
    )

    widget.run_batch()

    files = {
        p.name for p in out_root.rglob("combined_components_phasor_*.png")
    }
    assert any("GroupA" in name for name in files)
    assert any("GroupB" in name for name in files)
    # Individual was off, so no per-file component plots.
    assert not list(out_root.rglob("a_components_phasor_H1.png"))


def test_apply_selection_settings_populates_cursors(qtbot, make_viewer_model):
    """Manual cursors stored by the Selection tab are loaded into the UI."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    # Structure exactly as the interactive Selection tab persists it under
    # metadata["settings"]["selections"].
    settings = {
        "selections": {
            "circular_cursors": [
                {"g": 0.4, "s": 0.3, "radius": 0.05, "color": [255, 0, 0, 255]}
            ],
            "elliptical_cursors": [
                {
                    "g": 0.6,
                    "s": 0.2,
                    "radius": 0.08,
                    "radius_minor": 0.04,
                    "angle": 30.0,
                    "color": [0, 255, 0, 255],
                }
            ],
            "polar_cursors": [
                {
                    "phase_min": 0.1,
                    "phase_max": 0.9,
                    "modulation_min": 0.2,
                    "modulation_max": 0.8,
                    "color": [0, 0, 255, 255],
                }
            ],
        }
    }

    widget._apply_settings_to_ui(settings)

    assert widget.selection_group.isChecked()
    assert widget.selection_mode_combo.currentData() == "manual"
    rows = widget._cursor_rows
    assert len(rows) == 3

    circ, elli, pol = rows
    assert circ["type"].currentData() == "circular"
    assert float(circ["g"].text()) == 0.4
    assert float(circ["s"].text()) == 0.3
    assert circ["radius"].value() == 0.05
    assert circ["color"].color().getRgb() == (255, 0, 0, 255)

    assert elli["type"].currentData() == "elliptic"
    assert elli["radius_minor"].value() == 0.04
    assert elli["angle"].value() == 30.0

    assert pol["type"].currentData() == "polar"
    assert pol["phase_min"].value() == 0.1
    assert pol["mod_max"].value() == 0.8

    # The loaded cursors collect back into a runnable selection pipeline.
    selection = widget._collect_selection()
    types = [c["type"] for c in selection["cursors"]]
    assert types == ["circular", "elliptic", "polar"]


def test_collect_plot_settings_individual_vs_combined(
    qtbot, make_viewer_model
):
    """Individual and combined plots are styled independently."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    _select_plot_type(widget._plot_individual_controls["type"], "Histogram")
    widget._plot_individual_controls["bins"].setValue(123)
    _select_plot_type(widget._plot_combined_controls["type"], "Contour")
    widget._plot_combined_controls["levels"].setValue(11)

    individual = widget._collect_plot_settings("individual")
    combined = widget._collect_plot_settings("combined")

    assert individual["plot_type"] == "Histogram"
    assert individual["bins"] == 123
    assert combined["plot_type"] == "Contour"
    assert combined["contour_levels"] == 11
    # The default (no-arg) collection is the individual mode.
    assert widget._collect_plot_settings()["plot_type"] == "Histogram"


def test_collect_zoom_settings(qtbot, make_viewer_model):
    """The zoom controls produce a shared zoom dict on both modes."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    widget.plot_zoom_checkbox.setChecked(True)
    widget.plot_zoom_rect_checkbox.setChecked(True)
    widget.plot_zoom_xmin.setValue(0.1)
    widget.plot_zoom_xmax.setValue(0.7)
    widget.plot_zoom_ymin.setValue(0.05)
    widget.plot_zoom_ymax.setValue(0.5)

    zoom = widget._collect_zoom_settings()
    assert zoom["export"] is True
    assert zoom["rectangle"] is True
    assert zoom["xmin"] == 0.1
    assert zoom["xmax"] == 0.7
    assert zoom["ymin"] == 0.05
    assert zoom["ymax"] == 0.5
    # The same zoom dict rides along on the collected display settings.
    assert widget._collect_plot_settings("combined")["zoom"]["export"] is True


def test_run_batch_exports_zoomed_section(qtbot, make_viewer_model, tmp_path):
    """Enabling zoom writes a '_zoom' PNG alongside each full phasor plot."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"),
        _make_phasor_layer(name="a", harmonic=[1]),
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    # Individual only, with a zoomed crop and the rectangle on the full plot.
    widget.plot_individual_checkbox.setChecked(True)
    widget.plot_combined_checkbox.setChecked(False)
    widget.plot_zoom_checkbox.setChecked(True)
    widget.plot_zoom_rect_checkbox.setChecked(True)
    widget.plot_zoom_xmin.setValue(0.2)
    widget.plot_zoom_xmax.setValue(0.8)
    widget.plot_zoom_ymin.setValue(0.1)
    widget.plot_zoom_ymax.setValue(0.5)

    widget.run_batch()

    individual_dir = out_root / "Individual image analysis" / "Phasor Plots"
    full = individual_dir / "a_phasor_plot_H1.png"
    zoom = individual_dir / "a_phasor_plot_H1_zoom.png"
    assert full.exists()
    assert zoom.exists()


# -- Auto ranges / global contrast / subfolder structure -------------------


def test_auto_mapping_ranges_uses_all_files(
    qtbot, make_viewer_model, tmp_path
):
    """The mapping Auto button pools every file's phasor data for the range."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget.mapping_harmonic_spin.setValue(1)

    coords = widget._gather_all_phasor_coords(1)
    assert coords is not None
    g, s = coords
    assert g.size > 0 and s.size > 0

    # Pooled lifetime ranges, one per checked lifetime mesh.
    widget.mapping_frequency_spin.setText("80")
    _, _, lifetime_ranges = widget._resolve_mesh_ranges(
        ["Apparent Phase Lifetime", "Normal Lifetime"]
    )
    assert set(lifetime_ranges) == {
        "Apparent Phase Lifetime",
        "Normal Lifetime",
    }
    for low, high in lifetime_ranges.values():
        assert 0.0 <= low <= high <= 25.0  # capped at two 80 MHz periods

    # The Auto button must not raise (regression: it used self.layer_combo).
    widget.mapping_mesh_lifetime_checkboxes["Normal Lifetime"].setChecked(True)
    widget._auto_mapping_ranges()
    assert (
        widget.mapping_lifetime_max_spin.value()
        >= widget.mapping_lifetime_min_spin.value()
    )
    assert widget.mapping_lifetime_max_spin.value() == pytest.approx(
        lifetime_ranges["Normal Lifetime"][1], abs=0.01
    )
    assert (
        widget.mapping_phase_max_spin.value()
        >= widget.mapping_phase_min_spin.value()
    )
    assert (
        widget.mapping_mod_max_spin.value()
        >= widget.mapping_mod_min_spin.value()
    )


def test_global_contrast_shared_across_files(
    qtbot, make_viewer_model, tmp_path
):
    """Auto contrast pools a single range applied to every exported image."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)
    widget.export_image_checkbox.setChecked(True)

    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Phase"])
    widget.mapping_harmonic_spin.setValue(1)
    # Auto contrast is the default; ensure it.
    assert widget.mapping_contrast["auto"].isChecked()

    widget.run_batch()

    # A shared range was computed for the Phase output and is non-degenerate.
    assert "Phase" in widget._global_contrast
    lo, hi = widget._global_contrast["Phase"]
    assert hi > lo


def test_export_subfolder_structure(qtbot, make_viewer_model, tmp_path):
    """Exports are organized into typed subfolders per output and tab."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)
    widget.export_csv_checkbox.setChecked(True)
    widget.export_image_checkbox.setChecked(True)

    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Normal Lifetime"])
    widget.mapping_frequency_spin.setText("80")
    widget.mapping_harmonic_spin.setValue(1)
    widget.mapping_export_controls["histogram"].setCheckedItems(["PNG", "CSV"])
    widget.mapping_export_controls["stats"].setChecked(True)

    widget.plot_individual_checkbox.setChecked(True)
    widget.plot_combined_checkbox.setChecked(True)
    widget.plot_centers_checkbox.setChecked(True)

    widget.run_batch()

    expected = [
        out_root / "OME-TIFF",
        out_root / "CSV",
        out_root / "Intensity Images",
        out_root / "Individual image analysis" / "Phasor Plots",
        out_root / "Combined analysis" / "Phasor Plots",
        out_root / "Phasor Centers" / "phasor_centers.csv",
        out_root / "Phasor Mapping" / "Combined analysis" / "Statistics",
        out_root / "Phasor Mapping" / "Individual image analysis" / "Images",
        out_root
        / "Phasor Mapping"
        / "Individual image analysis"
        / "Histograms"
        / "PNG",
        out_root
        / "Phasor Mapping"
        / "Individual image analysis"
        / "Histograms"
        / "CSV",
    ]
    for path in expected:
        assert path.exists(), f"missing {path}"


def test_mapping_range_auto_checkbox_disables_fields(qtbot, make_viewer_model):
    """The mesh-range Auto checkbox disables the manual range spinboxes."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    # Enable the tab so the section body (and its fields) are interactive.
    widget.mapping_group.setChecked(True)

    # Auto is on by default -> manual fields disabled.
    assert widget.mapping_range_auto_checkbox.isChecked()
    assert not widget.mapping_phase_min_spin.isEnabled()
    assert not widget.mapping_mod_max_spin.isEnabled()

    widget.mapping_range_auto_checkbox.setChecked(False)
    assert widget.mapping_phase_min_spin.isEnabled()
    assert widget.mapping_mod_max_spin.isEnabled()


def test_analysis_runs_once_per_file(
    qtbot, make_viewer_model, tmp_path, monkeypatch
):
    """The component analysis is computed once per file (no double pass)."""
    import napari_phasors._batch_analysis as batch_mod

    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    calls = {"n": 0}
    original = batch_mod._apply_component_fraction

    def counting(layer, components):
        calls["n"] += 1
        return original(layer, components)

    monkeypatch.setattr(batch_mod, "_apply_component_fraction", counting)

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)
    widget.export_image_checkbox.setChecked(True)

    widget.components_group.setChecked(True)
    widget._component_rows[0]["g"].setText("0.8")
    widget._component_rows[0]["s"].setText("0.3")
    widget._component_rows[1]["g"].setText("0.2")
    widget._component_rows[1]["s"].setText("0.3")
    widget.components_export_controls["histogram"].setCheckedItems(
        ["PNG", "CSV"]
    )
    widget.components_export_controls["stats"].setChecked(True)

    widget.run_batch()

    # Exactly one analysis call per file (via apply_pipeline), not 2x/3x.
    assert calls["n"] == 2
    # Deferred per-file fraction images were written for both files.
    images = list(
        (
            out_root
            / "Component Analysis"
            / "Individual image analysis"
            / "Images"
        ).glob("*.png")
    )
    assert len(images) >= 2
    # The shared range was computed once and applied.
    assert widget._global_contrast
    # The deferral temp dir is cleaned up.
    assert widget._deferred_dir is None or not os.path.exists(
        widget._deferred_dir
    )


def test_histogram_csv_respects_value_range(tmp_path):
    """A value_range bounds the histogram CSV to the chosen range limits."""
    from napari_phasors._batch_analysis import _save_histogram_csv

    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    path = tmp_path / "h.csv"
    _save_histogram_csv(values, 4, str(path), value_range=(1.0, 3.0))

    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    centers = [float(r[0]) for r in rows[1:]]
    counts = [int(r[1]) for r in rows[1:]]
    # All bin centers fall inside the requested range...
    assert min(centers) >= 1.0 and max(centers) <= 3.0
    # ...and only the three in-range values (1, 2, 3) are counted.
    assert sum(counts) == 3


def test_compute_stats_center_of_mass_from_raw_histogram():
    """Batch statistics compute the center of mass from the raw histogram."""
    from napari_phasors._batch_analysis import _compute_stats

    rng = np.random.default_rng(1)
    data = np.concatenate(
        [rng.normal(2.0, 0.3, 5000), rng.normal(5.0, 0.5, 1500)]
    )
    bins = 100
    stats = _compute_stats(data, bins)

    counts, edges = np.histogram(data, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    expected_com = float(np.average(centers, weights=counts))

    assert np.isclose(stats["com"], expected_com)
    assert stats["n"] == data.size
    # Mean is the raw arithmetic mean (unbinned), distinct from the binned COM.
    assert np.isclose(stats["mean"], float(np.mean(data)))


def test_output_controls_unified(qtbot, make_viewer_model):
    """Each analysis tab exposes one Outputs section with format comboboxes."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    controls = widget.mapping_export_controls
    # Image + histogram formats are checkable comboboxes; image defaults PNG.
    assert controls["image"].checkedItems() == ["PNG"]
    assert controls["histogram"].checkedItems() == []
    # The phasor-plot toggle lives inside the unified section.
    assert widget.mapping_plot_toggle is controls["plot"]


def test_per_tab_image_format_csv_only(qtbot, make_viewer_model, tmp_path):
    """Selecting CSV-only exports the analysis image as CSV, not PNG."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    write_ome_tiff(
        str(in_root / "a.ome.tif"), _make_phasor_layer(name="a", harmonic=[1])
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Phase"])
    widget.mapping_harmonic_spin.setValue(1)
    widget.mapping_export_controls["image"].setCheckedItems(["CSV"])

    widget.run_batch()

    img_dir = out_root / "Phasor Mapping" / "Individual image analysis"
    assert list((img_dir / "CSV").glob("*.csv"))
    # No colormapped PNG image was written.
    assert not (img_dir / "Images").exists()


def test_format_combobox_display_text(qtbot, make_viewer_model):
    """The PNG/CSV format combobox lists the selected formats literally."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    combo = widget.mapping_export_controls["image"]

    combo.setCheckedItems(["PNG", "CSV"])
    assert combo.lineEdit().text() == "PNG, CSV"
    combo.setCheckedItems(["CSV"])
    assert combo.lineEdit().text() == "CSV"
    combo.setCheckedItems([])
    assert combo.lineEdit().text() == "None"


def test_groups_only_dialog_hides_mode(qtbot):
    """The groups-only contour dialog hides the mode selector (Grouped)."""
    from napari_phasors.plotter import ContourLayerSettingsDialog

    dialog = ContourLayerSettingsDialog(
        groups_only=True,
        layer_labels=["a", "b"],
        group_assignments={"a": 1, "b": 2},
    )
    qtbot.addWidget(dialog)
    assert dialog.mode_combo.currentText() == "Grouped"
    # The mode selector and its label are hidden in groups-only mode.
    assert not dialog.mode_combo.isVisibleTo(dialog)
    assert not dialog._mode_label.isVisibleTo(dialog)
    # The grouped section (colored checkable-combobox rows) is shown.
    assert dialog._group_section.isVisibleTo(dialog)


def test_linear_projection_exports_both_fractions():
    """Linear Projection yields both component fractions (second = 1 - first)."""
    layer = _make_phasor_layer(harmonic=[1])
    config = {
        "analysis_type": "linear",
        "names": ["A", "B"],
        "colormaps": ["turbo", "viridis"],
        "component_real": [0.8, 0.2],
        "component_imag": [0.3, 0.3],
        "harmonic": 1,
        "contrast_limits": None,
    }
    outputs = _apply_component_fraction(layer, config)
    assert len(outputs) == 2
    assert [o.name for o in outputs] == [
        "FLIM data [(Linear Projection) A]",
        "FLIM data [(Linear Projection) B]",
    ]
    first = np.asarray(outputs[0].data)
    second = np.asarray(outputs[1].data)
    finite = np.isfinite(first) & np.isfinite(second)
    np.testing.assert_allclose(second[finite], 1.0 - first[finite])

    # Three components with the first removed export the other two.
    config.update(
        names=["Z", "A", "B"],
        colormaps=["gray", "turbo", "viridis"],
        component_real=[0.5, 0.8, 0.2],
        component_imag=[0.1, 0.3, 0.3],
        removed_component=0,
    )
    outputs = _apply_component_fraction(layer, config)
    assert [o.name for o in outputs] == [
        "FLIM data [(Linear Projection) A]",
        "FLIM data [(Linear Projection) B]",
    ]


def test_combined_all_groups_plot_exported(qtbot, make_viewer_model, tmp_path):
    """Grouped combined export writes per-group AND an all-groups plot."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    _select_plot_type(widget._plot_combined_controls["type"], "Histogram")
    widget.plot_combined_checkbox.setChecked(True)
    widget._group_config.update(
        {
            "mode": "Grouped",
            "assignments": {"a.ome.tif": 1, "b.ome.tif": 2},
            "group_names": {1: "G1", 2: "G2"},
        }
    )

    widget.run_batch()

    combined = out_root / "Combined analysis" / "Phasor Plots"
    assert (combined / "combined_phasor_all_groups_H1.png").exists()
    # Per-group plots are still exported alongside the all-groups plot.
    per_group = [
        p
        for p in combined.glob("combined_phasor_*_H1.png")
        if "all_groups" not in p.name
    ]
    assert per_group


def test_combined_colormap_hidden_for_grouped_contour(
    qtbot, make_viewer_model
):
    """The combined colormap is hidden for a grouped contour (per-group cmap)."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    cmap = widget._plot_combined_controls["colormap"]

    _select_plot_type(widget._plot_combined_controls["type"], "Contour")
    widget.plot_combined_mode_combo.setCurrentText("Merged")
    assert not cmap.isHidden()  # merged contour uses the combined colormap

    widget.plot_combined_mode_combo.setCurrentText("Grouped")
    assert cmap.isHidden()  # grouped: per-group colors instead

    # Scatter never shows the colormap regardless of grouping.
    _select_plot_type(widget._plot_combined_controls["type"], "Scatter")
    assert cmap.isHidden()


def test_tab_combined_contour_all_groups_exported(
    qtbot, make_viewer_model, tmp_path
):
    """Analysis-overlay combined contour exports per-group AND all-groups."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget.harmonics_edit.setText("1")
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    widget.mapping_group.setChecked(True)
    widget.mapping_output_combo.setCheckedItems(["Phase"])
    widget.mapping_harmonic_spin.setValue(1)
    widget.mapping_plot_toggle.setChecked(True)

    widget.plot_combined_checkbox.setChecked(True)
    _select_plot_type(widget._plot_combined_controls["type"], "Contour")
    widget._group_config.update(
        {
            "mode": "Grouped",
            "assignments": {"a.ome.tif": 1, "b.ome.tif": 2},
            "group_names": {1: "G1", 2: "G2"},
        }
    )

    widget.run_batch()

    combined = (
        out_root / "Phasor Mapping" / "Combined analysis" / "Phasor Plots"
    )
    assert (combined / "combined_mapping_phasor_all_groups_H1.png").exists()
    per_group = [
        p
        for p in combined.glob("combined_mapping_phasor_*_H1.png")
        if "all_groups" not in p.name
    ]
    assert per_group


def test_streaming_histogram_keeps_per_file_for_sd(tmp_path):
    """Streaming mode reloads per-file arrays so the SD band can be drawn."""
    from napari_phasors._batch_analysis import _SpillStore

    store = _SpillStore(str(tmp_path / "spill"))
    m0 = ("phasor_mapping", "Phase", 1, 0)
    m1 = ("phasor_mapping", "Phase", 1, 1)
    store.append(m0, np.array([1.0, 2.0, 3.0]))
    store.append(m1, np.array([4.0, 5.0, 6.0]))
    aggregate = {"hist_store": store}
    groups = {1: [m0, m1]}

    items = list(
        BatchAnalysisWidget._hist_group_items(
            aggregate, "phasor_mapping", "Phase", groups, streaming=True
        )
    )
    assert len(items) == 1
    key, file_arrays = items[0]
    assert key == 1
    # Two separate per-file arrays (not one pooled array) -> SD band possible.
    assert len(file_arrays) == 2
    assert sorted(np.concatenate(file_arrays)) == [1, 2, 3, 4, 5, 6]


def test_selection_labels_use_cursor_colors():
    """Selection label images are colored with the cursor colors."""
    layer = _make_phasor_layer(harmonic=[1])
    selection = {
        "harmonic": 1,
        "mode": "manual",
        "cursors": [
            {
                "type": "circular",
                "g": 0.5,
                "s": 0.3,
                "radius": 0.1,
                "color": "#ff0000",
            },
            {
                "type": "circular",
                "g": 0.3,
                "s": 0.3,
                "radius": 0.1,
                "color": "#00ff00",
            },
        ],
    }
    outputs = _apply_selection(layer, selection)
    assert len(outputs) == 1
    color_dict = outputs[0].colormap.color_dict
    assert tuple(round(c, 3) for c in color_dict[1][:3]) == (1.0, 0.0, 0.0)
    assert tuple(round(c, 3) for c in color_dict[2][:3]) == (0.0, 1.0, 0.0)
    assert tuple(color_dict[None]) == (0.0, 0.0, 0.0, 0.0)


def test_linear_second_colormap_is_reversed_first():
    """Linear Projection's 2nd component colormap is the reversed 1st."""
    layer = _make_phasor_layer(harmonic=[1])
    config = {
        "analysis_type": "linear",
        "names": ["A", "B"],
        "colormaps": ["turbo", "viridis"],
        "component_real": [0.8, 0.2],
        "component_imag": [0.3, 0.3],
        "harmonic": 1,
        "contrast_limits": None,
    }
    outputs = _apply_component_fraction(layer, config)
    first = np.asarray(outputs[0].colormap.colors)
    second = np.asarray(outputs[1].colormap.colors)
    np.testing.assert_allclose(second, first[::-1])


def test_export_colorbar_checkbox_default_on(qtbot, make_viewer_model):
    """The analysis-image colorbar checkbox defaults to on."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    assert widget.export_colorbar_checkbox.isChecked()


def test_suffix_edit_empty_by_default_with_hint(qtbot, make_viewer_model):
    """The filename suffix field starts empty and shows placeholder hint text."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    assert widget.suffix_edit.text() == ""
    assert widget.suffix_edit.placeholderText() != ""


# -- Pure-helper edge cases ------------------------------------------------


def _plain_layer(shape=(4, 4)):
    """An Image layer with no phasor metadata."""
    return Image(np.zeros(shape, dtype=float), name="plain")


def test_scan_folder_missing_folder_returns_empty():
    # Non-recursive scan of a non-existent directory swallows the OSError.
    assert scan_folder("/this/path/does/not/exist", recursive=False) == {}


def test_parse_harmonics_skips_empty_parts():
    assert parse_harmonics("1,,2") == [1, 2]
    assert parse_harmonics(" , ") is None


def test_load_mask_array_npy_and_multichannel(tmp_path):
    # An RGB .npy mask is read and reduced to 2-D (any channel non-zero).
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[1, 1, 0] = 255
    rgb[2, 2, 2] = 10
    path = tmp_path / "mask.npy"
    np.save(path, rgb)
    mask = _load_mask_array(str(path))
    assert mask.shape == (4, 4)
    assert mask[1, 1] and mask[2, 2]
    assert not mask[0, 0]


def test_apply_image_mask_skips_missing_coords():
    # Layer with intensity data but no G/S metadata: masking still applies to
    # the image data and skips the absent coordinate arrays.
    layer = _plain_layer()
    layer.data = np.ones((4, 4))
    mask = np.zeros((4, 4))
    mask[0, 0] = 1
    _apply_image_mask(layer, mask)
    assert np.isnan(layer.data[1, 1])
    assert layer.data[0, 0] == 1
    assert "G" not in layer.metadata


def test_select_harmonic_arrays_without_metadata():
    assert _select_harmonic_arrays(_plain_layer(), 1) == (None, None)


def test_select_harmonic_arrays_falls_back_without_harmonics():
    layer = _plain_layer((2, 3))
    layer.metadata["G"] = np.ones((2, 3))
    layer.metadata["S"] = np.zeros((2, 3))
    real, imag = _select_harmonic_arrays(layer, 1)
    assert np.array_equal(real, np.ones((2, 3)))
    assert np.array_equal(imag, np.zeros((2, 3)))


def test_select_harmonic_arrays_single_layout_ignores_harmonic():
    # A single-harmonic layout is returned as is, whatever is requested.
    layer = _make_phasor_layer(harmonic=1)
    g_array = layer.metadata["G"]
    assert g_array.ndim == layer.data.ndim
    real, _ = _select_harmonic_arrays(layer, 3)
    assert real is g_array


def test_select_harmonic_arrays_picks_requested_plane():
    layer = _make_phasor_layer(harmonic=[1, 2])
    real, imag = _select_harmonic_arrays(layer, 2)
    assert real.shape == layer.data.shape
    assert np.array_equal(real, layer.metadata["G"][1], equal_nan=True)
    assert np.array_equal(imag, layer.metadata["S"][1], equal_nan=True)


def test_select_harmonic_arrays_missing_harmonic_returns_none():
    layer = _make_phasor_layer(harmonic=[1, 2])
    assert layer.metadata["G"].ndim == layer.data.ndim + 1
    assert _select_harmonic_arrays(layer, 3) == (None, None)


def test_select_harmonic_arrays_stack_without_matching_plane():
    layer = _plain_layer((2, 3))
    layer.metadata["G"] = np.ones((2, 2, 3))
    layer.metadata["S"] = np.zeros((2, 2, 3))
    # Stacked planes with no harmonics to index them by.
    assert _select_harmonic_arrays(layer, 1) == (None, None)
    # Harmonics listing more entries than the stack holds planes.
    layer.metadata["harmonics"] = [1, 2, 3]
    assert _select_harmonic_arrays(layer, 3) == (None, None)
    real, _ = _select_harmonic_arrays(layer, 2)
    assert real.shape == (2, 3)


def test_apply_analyses_skip_file_missing_harmonic():
    # The file only holds harmonics 1 and 2; every per-file analysis asked
    # for harmonic 3 skips it rather than computing on the whole stack.
    layer = _make_phasor_layer(harmonic=[1, 2])
    linear = {
        "analysis_type": "linear",
        "names": ["A", "B"],
        "component_real": [0.1, 0.8],
        "component_imag": [0.2, 0.3],
        "harmonic": 3,
    }
    assert _apply_component_fraction(layer, linear) == []
    fit = dict(
        linear,
        analysis_type="fit",
        names=["A", "B", "C"],
        component_real=[0.1, 0.5, 0.8],
        component_imag=[0.2, 0.4, 0.3],
    )
    assert _apply_component_fraction(layer, fit) == []
    multi_fit = {
        "analysis_type": "fit",
        "names": ["A", "B", "C", "D"],
        "harmonics": [1, 3],
        "component_real": [[0.1, 0.4, 0.7, 0.9], [0.05, 0.2, 0.4, 0.6]],
        "component_imag": [[0.2, 0.4, 0.3, 0.1], [0.1, 0.25, 0.3, 0.2]],
        "harmonic": 1,
    }
    assert _apply_component_fraction(layer, multi_fit) == []
    mapping = {"output_type": "Phase", "frequency": 80.0, "harmonic": 3}
    assert _apply_phasor_mapping(layer, mapping) == []
    fret = {
        "donor_lifetime": 2.0,
        "frequency": 80.0,
        "harmonic": 3,
        "donor_background": 0.1,
        "donor_fretting": 1.0,
        "background_real": 0.0,
        "background_imag": 0.0,
    }
    assert _apply_fret(layer, fret) == []
    selection = {
        "harmonic": 3,
        "mode": "manual",
        "cursors": [{"type": "circular", "g": 0.5, "s": 0.25, "radius": 1}],
    }
    assert _apply_selection(layer, selection) == []
    assert _selection_statistics(layer, selection, None) == []


def test_apply_pipeline_file_missing_harmonic_yields_no_outputs():
    layer = _make_phasor_layer(harmonic=[1, 2])
    pipeline = BatchPipeline(
        mapping={"output_type": "Phase", "frequency": 80.0, "harmonic": 3},
        components={
            "analysis_type": "linear",
            "names": ["A", "B"],
            "component_real": [0.1, 0.8],
            "component_imag": [0.2, 0.3],
            "harmonic": 3,
        },
    )
    assert apply_pipeline(layer, pipeline) == []


def test_apply_component_fraction_no_data_returns_empty():
    dummy = np.zeros((1, 2))
    base = {
        "names": ["A", "B"],
        "component_real": dummy,
        "component_imag": dummy,
        "analysis_type": "linear",
        "harmonic": 1,
    }
    # Linear, single harmonic, layer lacks phasor coordinates.
    assert _apply_component_fraction(_plain_layer(), base) == []
    # Multi-harmonic path also bails out when a harmonic has no data.
    multi = dict(base, harmonics=[1, 2])
    assert _apply_component_fraction(_plain_layer(), multi) == []

    # Absolute concentration: one image per quantity, as the tab makes them.
    from napari_phasors.components_tab import component_concentrations

    layer = _make_phasor_layer(name="a", harmonic=[1, 2])
    real, imag = harmonic_plane(layer, 1)
    outputs = _apply_component_fraction(
        layer, _concentration_config(ratio=2.0, calibrated=1, units="µM")
    )
    assert [image.name for image in outputs] == [
        analysis_layer_name(concentration_analysis_label(name), layer.name)
        for name in ("Bound", "Free", "Total")
    ]
    want = component_concentrations(
        np.asarray(layer.data),
        real,
        imag,
        [_CONC_COMPONENTS[1][0], _CONC_COMPONENTS[0][0]],
        [_CONC_COMPONENTS[1][1], _CONC_COMPONENTS[0][1]],
        (5.0, 0.8, 0.28),
        2.0,
        2.0,
    )
    for image, values in zip(outputs, want, strict=True):
        np.testing.assert_array_equal(image.data, values)
    assert outputs[0].metadata["axis_label"] == "Bound concentration (µM)"
    assert outputs[0].colormap.name == "cyan"
    assert outputs[2].colormap.name == "viridis"
    only = _apply_component_fraction(layer, _concentration_config(units=""))
    assert [image.name for image in only] == [
        analysis_layer_name(concentration_analysis_label("Free"), layer.name)
    ]
    assert only[0].metadata["axis_label"] == "Free concentration"
    # Through the whole pipeline too.
    extra = apply_pipeline(
        _make_phasor_layer(name="b", harmonic=[1]),
        BatchPipeline(components=_concentration_config(ratio=1.0)),
    )
    assert len(extra) == 3
    # A harmonic the file lacks, or a mismatched intensity, yields nothing.
    missing = _concentration_config()
    missing["harmonic"] = 7
    assert _apply_component_fraction(layer, missing) == []
    odd = Image(
        np.ones((3, 3)),
        metadata={"G": np.zeros((4, 4)), "S": np.zeros((4, 4))},
    )
    assert _apply_component_fraction(odd, _concentration_config()) == []


def test_apply_component_fraction_fit_without_mean():
    layer = _make_phasor_layer()
    layer.metadata.pop("original_mean", None)
    dummy = np.zeros((1, 3))
    comp = {
        "names": ["A", "B", "C"],
        "component_real": dummy,
        "component_imag": dummy,
        "analysis_type": "fit",
        "harmonic": 1,
    }
    assert _apply_component_fraction(layer, comp) == []


def test_reversed_colormap_variants():
    # Empty name returns it unchanged.
    assert _reversed_colormap("") == ""
    assert _reversed_colormap(None) is None
    # A real colormap is reversed.
    reversed_cmap = _reversed_colormap("viridis")
    assert reversed_cmap != "viridis"
    assert hasattr(reversed_cmap, "colors")
    # An invalid name falls back to the original string.
    assert (
        _reversed_colormap("not_a_real_colormap_xyz")
        == "not_a_real_colormap_xyz"
    )


def test_make_output_image_ignores_degenerate_contrast():
    img = _make_output_image(
        np.ones((2, 2)), "out", contrast_limits=(1.0, 1.0)
    )
    assert "contrast_limits" not in (img.metadata or {})


def test_apply_mapping_fret_selection_no_data_return_empty():
    layer = _plain_layer()
    assert _apply_phasor_mapping(layer, {"harmonic": 1}) == []
    assert (
        _apply_fret(
            layer,
            {
                "harmonic": 1,
                "frequency": 80.0,
                "donor_lifetime": 4.0,
                "donor_background": 0.0,
                "background_real": 0.0,
                "background_imag": 0.0,
                "donor_fretting": 1.0,
            },
        )
        == []
    )
    assert _apply_selection(layer, {"harmonic": 1, "cursors": []}) == []


def test_selection_statistics_no_data_returns_empty():
    layer = _plain_layer()
    assert _selection_statistics(layer, {"harmonic": 1}, None) == []


def test_cursor_rgba_color_and_palette_fallback():
    # Explicit color is parsed.
    red = _cursor_rgba("#ff0000", 0)
    assert red[:3] == (1.0, 0.0, 0.0)
    # None falls back to the default palette cycling by index.
    fallback = _cursor_rgba(None, 0)
    assert len(fallback) == 4
    # A custom palette is honored.
    custom = _cursor_rgba(None, 0, palette=["#00ff00"])
    assert custom[:3] == (0.0, 1.0, 0.0)


def test_batch_read_options_rows_and_typed_params(qtbot, monkeypatch):
    widget = BatchReadOptionsWidget()
    qtbot.addWidget(widget)

    # .lif exercises int_or_none (with a value) and str typed params.
    widget.set_extension(".lif")
    image_widget = widget._param_widgets["image"][0]
    image_widget.setText("2")
    dim_widget = widget._param_widgets["dim"][0]
    dim_widget.setText("λ")

    # Add two dynamic kwarg rows, then remove the first.
    widget._add_kwarg_row("alpha", "[1, 2]")
    widget._add_kwarg_row("beta", "not-a-literal")
    assert len(widget._kwargs_rows) == 2
    widget._remove_kwarg_row(widget._kwargs_rows[0])
    assert len(widget._kwargs_rows) == 1

    options = widget.get_reader_options()
    assert options["image"] == 2
    assert options["dim"] == "λ"
    # The literal is eval'd, the non-literal stays a string.
    assert options["beta"] == "not-a-literal"

    # .json exercises the str_or_none branch left at its default (None).
    widget.set_extension(".json")
    assert widget.get_reader_options()["dtype"] is None


def test_copy_settings_dialog_selection(qtbot, monkeypatch):
    dialog = CopySettingsDialog(["Layer A", "Layer B"])
    qtbot.addWidget(dialog)

    # Selecting a layer reports the layer and no file.
    dialog.layer_combo.setCurrentIndex(dialog.layer_combo.findData("Layer B"))
    assert dialog.selected_layer() == "Layer B"
    assert dialog.selected_file() == ""

    # Browsing to a file records it and resets the layer combo.
    monkeypatch.setattr(
        "napari_phasors._batch_analysis.QFileDialog.getOpenFileName",
        lambda *a, **k: ("/tmp/settings.ome.tif", ""),
    )
    dialog._browse()
    assert dialog.selected_file() == "/tmp/settings.ome.tif"
    assert dialog.selected_layer() is None

    # Re-selecting a layer clears the chosen file.
    dialog.layer_combo.setCurrentIndex(dialog.layer_combo.findData("Layer A"))
    assert dialog.selected_file() == ""


# -- Stateless overlay / draw helpers (shared with batch export) -----------


def _agg_axes():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    return plt, fig, ax


def test_draw_components_overlay_two_with_colormap_line():
    from napari_phasors.components_tab import draw_components_overlay

    plt, fig, ax = _agg_axes()
    # Linear projection with a colormap gradient line (<=32 interpolated stops).
    draw_components_overlay(
        ax,
        [0.2, 0.8],
        [0.3, 0.4],
        names=["A", "B"],
        analysis_type="Linear Projection",
        settings={
            "show_colormap_line": True,
            "fractions_colormap": ["#000000", "#ffffff"],
            "line_offset": 0.05,
        },
    )
    # A >32 list takes the ListedColormap branch instead.
    draw_components_overlay(
        ax,
        [0.2, 0.8],
        [0.3, 0.4],
        settings={
            "show_colormap_line": True,
            "fractions_colormap": [f"C{i % 10}" for i in range(40)],
        },
    )
    assert ax.collections
    plt.close(fig)


def test_draw_components_overlay_gamma_uses_power_norm():
    """A non-unity export gamma renders the gradient line through a PowerNorm."""
    from matplotlib.colors import PowerNorm

    from napari_phasors.components_tab import draw_components_overlay

    plt, fig, ax = _agg_axes()

    # Gamma of 1.0 keeps a plain linear normalisation.
    draw_components_overlay(
        ax,
        [0.2, 0.8],
        [0.3, 0.4],
        analysis_type="Linear Projection",
        settings={
            "show_colormap_line": True,
            "fractions_colormap": ["#000000", "#ffffff"],
            "colormap_contrast_limits": (0.0, 1.0),
            "colormap_gamma": 1.0,
        },
    )
    assert not isinstance(ax.collections[-1].norm, PowerNorm)

    # A non-unity gamma switches the gradient line to a matching PowerNorm.
    draw_components_overlay(
        ax,
        [0.2, 0.8],
        [0.3, 0.4],
        analysis_type="Linear Projection",
        settings={
            "show_colormap_line": True,
            "fractions_colormap": ["#000000", "#ffffff"],
            "colormap_contrast_limits": (0.0, 1.0),
            "colormap_gamma": 0.4,
        },
    )
    norm = ax.collections[-1].norm
    assert isinstance(norm, PowerNorm)
    assert norm.gamma == 0.4
    plt.close(fig)


def test_default_component_line_style_exposes_colormap_gamma():
    """The batch line style exposes the colormap gamma control (default 1.0)."""
    from napari_phasors._batch_analysis import default_component_line_style

    assert default_component_line_style()["colormap_gamma"] == 1.0


def test_apply_component_settings_copies_line_and_overlay_style(
    qtbot, make_viewer_model
):
    """Copying settings applies the persisted line / histogram overlay style.

    Regression: the exported phasor plot ignored the interactively configured
    line and fraction-histogram overlay because ``_apply_component_settings_to_ui``
    only read the component coordinates, not ``two_component_line_settings``.
    """
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    settings = {
        "component_analysis": {
            "components": {
                "0": {
                    "name": "C1",
                    "gs_harmonics": {"1": {"g": 0.2, "s": 0.3}},
                },
                "1": {
                    "name": "C2",
                    "gs_harmonics": {"1": {"g": 0.7, "s": 0.4}},
                },
            },
            "two_component_line_settings": {
                "show_colormap_line": True,
                "show_component_dots": False,
                "line_offset": 0.09,
                "line_width": 5.5,
                "line_alpha": 0.7,
                "default_component_color": "#abcdef",
                "show_fraction_histogram": True,
                "histogram_overlay_height": 0.44,
                "histogram_offset": -0.2,
                "histogram_alpha": 0.6,
            },
            "two_components_label_settings": {
                "fontsize": 18,
                "bold": True,
                "italic": True,
                "color": "red",
            },
        }
    }

    widget._apply_settings_to_ui(settings)

    style = widget._component_line_style
    assert style["show_component_dots"] is False
    assert style["line_offset"] == 0.09
    assert style["line_width"] == 5.5
    assert style["line_alpha"] == 0.7
    assert style["default_component_color"] == "#abcdef"
    assert style["show_fraction_histogram"] is True
    assert style["histogram_overlay_height"] == 0.44
    assert style["histogram_offset"] == -0.2
    assert style["histogram_alpha"] == 0.6

    label_style = widget._component_label_style
    assert label_style["fontsize"] == 18
    assert label_style["bold"] is True
    assert label_style["italic"] is True
    assert label_style["color"] == "red"


def test_apply_component_settings_restores_linear_projection_type(
    qtbot, make_viewer_model
):
    """Copying a Linear Projection keeps the exported colormap line / histogram.

    Regression: rebuilding the component rows dropped the analysis type back to
    "Component Fit", so ``_collect_components`` produced a "fit" config and
    ``draw_components_overlay`` skipped the (Linear-Projection-only) colormap
    line and fraction-histogram overlay even with their checkboxes on.
    """
    viewer = make_viewer_model()
    reference = _make_phasor_layer(name="reference", harmonic=[1, 2])
    viewer.add_layer(reference)
    widget = BatchAnalysisWidget(viewer)
    qtbot.addWidget(widget)

    settings = {
        "component_analysis": {
            "analysis_type": "Linear Projection",
            "components": {
                "0": {
                    "name": "A",
                    "gs_harmonics": {"1": {"g": 0.8, "s": 0.3}},
                },
                "1": {
                    "name": "B",
                    "gs_harmonics": {"1": {"g": 0.2, "s": 0.3}},
                },
            },
            "two_component_line_settings": {
                "show_colormap_line": True,
                "show_fraction_histogram": True,
            },
        }
    }

    widget._apply_settings_to_ui(settings)

    assert widget.analysis_type_combo.currentText() == "Linear Projection"
    config = widget.build_pipeline([1]).components
    assert config["analysis_type"] == "linear"

    # A three-component projection brings back the component it removed.
    analysis = settings["component_analysis"]
    analysis["components"]["2"] = {
        "name": "C",
        "gs_harmonics": {"1": {"g": 0.5, "s": 0.1}},
    }
    analysis["removed_component"] = 1
    widget._apply_settings_to_ui(settings)
    config = widget.build_pipeline([1]).components
    assert (config["analysis_type"], config["removed_component"]) == (
        "linear",
        1,
    )

    # Copied settings of an absolute concentration reproduce the analysis, at
    # the harmonic it ran at.
    def concentration_settings(reference_layer):
        return {
            "component_analysis": {
                "analysis_type": ABSOLUTE_CONCENTRATION,
                "last_analysis_harmonic": 2,
                "components": {
                    "0": {
                        "name": "Free",
                        "gs_harmonics": {
                            "1": {"g": 0.9, "s": 0.25},
                            "2": {"g": 0.7, "s": 0.4},
                        },
                    },
                    "1": {
                        "name": "Bound",
                        "gs_harmonics": {
                            "1": {"g": 0.25, "s": 0.43},
                            "2": {"g": 0.1, "s": 0.25},
                        },
                    },
                },
                "concentration": {
                    "calibrated_component": 1,
                    "reference_layer": reference_layer,
                    "reference_mean": 3.25,
                    "reference_gs_harmonics": {
                        "1": {"g": 0.8, "s": 0.3},
                        "2": {"g": 0.6, "s": 0.35},
                        "3": {"g": None, "s": None},
                    },
                    "reference_concentration": 250.0,
                    "units": "µM",
                    "second_component": True,
                    "brightness_ratio": 3.0,
                },
            }
        }

    widget._apply_settings_to_ui(concentration_settings("closed layer"))
    assert widget.components_group.isChecked()
    assert widget.analysis_type_combo.currentText() == ABSOLUTE_CONCENTRATION
    assert not widget.concentration_box.isHidden()
    assert widget.components_harmonic_spin.value() == 2
    assert widget.concentration_calibrated_combo.currentIndex() == 1
    assert widget.concentration_reference_combo.currentText() == (
        MANUAL_REFERENCE
    )
    assert widget.concentration_mean_edit.text() == "3.25"
    assert widget.concentration_g_edit.text() == "0.6"
    assert widget.concentration_value_edit.text() == "250"
    assert widget.concentration_units_combo.currentText() == "µM"
    assert widget.concentration_second_checkbox.isChecked()
    assert widget.concentration_ratio_edit.text() == "3"
    config = widget.build_pipeline([1, 2]).components
    assert config["harmonic"] == 2
    assert config["concentration"]["reference"] == [3.25, 0.6, 0.35]
    assert config["concentration"]["calibrated_component"] == 1
    # A reference layer that is open here is measured again.
    widget._apply_settings_to_ui(concentration_settings(reference.name))
    assert widget.concentration_reference_combo.currentText() == (
        reference.name
    )
    assert widget.concentration_mean_edit.isReadOnly()
    config = widget.build_pipeline([1, 2]).components
    assert config["concentration"]["reference"] == list(
        phasor_reference_from_layer(reference, 2)
    )


def test_pipeline_step_annotates_error_with_step_name():
    """A failing step is re-raised with the analysis (tab) name for context."""
    from napari_phasors._batch_analysis import _pipeline_step

    with pytest.raises(RuntimeError, match=r"Components failed: boom"):
        with _pipeline_step("Components"):
            raise ValueError("boom")


def test_apply_pipeline_reports_which_step_failed(monkeypatch):
    """``apply_pipeline`` surfaces which enabled step raised, not a bare error."""
    from napari_phasors import _batch_analysis as ba

    pipeline = ba.BatchPipeline(fret={"donor_lifetime": 3.0})

    def boom(*args, **kwargs):
        raise ValueError("kaboom")

    monkeypatch.setattr(ba, "_apply_fret", boom)

    with pytest.raises(RuntimeError, match=r"FRET failed: kaboom"):
        ba.apply_pipeline(object(), pipeline)


def test_draw_components_overlay_plain_line_and_polygon():
    from napari_phasors.components_tab import draw_components_overlay

    plt, fig, ax = _agg_axes()
    # Two components, no colormap -> a plain connecting line.
    draw_components_overlay(ax, [0.1, 0.9], [0.2, 0.5])
    # Three components -> a closed polygon patch, with hidden dots/labels.
    draw_components_overlay(
        ax,
        [0.1, 0.9, 0.5],
        [0.2, 0.5, 0.8],
        settings={"show_dots": False, "show_labels": False},
    )
    assert ax.patches
    plt.close(fig)

    # A Linear Projection removing one of three fills the triangle with the
    # fraction colormap, or only outlines it without one.
    projected = {"removed_component": 0, "show_colormap_line": True}
    plt, fig, ax = _agg_axes()
    draw_components_overlay(
        ax,
        [0.1, 0.9, 0.5],
        [0.2, 0.5, 0.8],
        settings={
            **projected,
            "fractions_colormap": ["blue", "red"],
            "projection_fill_alpha": 0.7,
        },
    )
    assert not ax.patches
    assert ax.images[0].get_alpha() == 0.7
    # With the fill switched off, only the outline is drawn.
    draw_components_overlay(
        ax,
        [0.1, 0.9, 0.5],
        [0.2, 0.5, 0.8],
        settings={
            **projected,
            "fractions_colormap": ["blue", "red"],
            "show_projection_fill": False,
        },
    )
    assert len(ax.images) == 1 and ax.patches
    ax.patches[0].remove()
    draw_components_overlay(
        ax,
        [0.1, 0.9, 0.5],
        [0.2, 0.5, 0.8],
        settings={**projected, "colormap_gamma": 0.5},
    )
    assert ax.patches
    plt.close(fig)

    # Absolute concentration draws the components, not the reference.
    from types import SimpleNamespace

    from napari_phasors._batch_analysis import _add_phasor_overlay

    config = _concentration_config(ratio=2.0)
    config["line_style"] = {"show_colormap_line": True}
    config["label_style"] = {"show_labels": True}
    plt, fig, ax = _agg_axes()
    _add_phasor_overlay(
        SimpleNamespace(ax=ax), {"kind": "components", "components": config}
    )
    assert not any(line.get_marker() == "*" for line in ax.lines)
    assert not any("Reference" in text.get_text() for text in ax.texts)
    plt.close(fig)


def test_draw_selection_overlay_cursor_types_and_cluster():
    from napari_phasors.selection_tab import draw_selection_overlay

    plt, fig, ax = _agg_axes()
    # Cluster mode draws no static cursors (early return).
    assert draw_selection_overlay(ax, [], mode="cluster") is None
    cursors = [
        {
            "type": "circular",
            "g": 0.3,
            "s": 0.3,
            "radius": 0.1,
            "color": "#ff0000",
        },
        {
            "type": "elliptic",
            "g": 0.5,
            "s": 0.4,
            "radius": 0.1,
            "radius_minor": 0.05,
            "angle": 30,
            "color": (1.0, 0.0, 0.0, 1.0),
        },
        {
            "type": "polar",
            "phase_min": 10,
            "phase_max": 40,
            "modulation_min": 0.6,
            "modulation_max": 0.6,
            "color": "green",
        },
    ]
    draw_selection_overlay(ax, cursors, mode="cursor")
    assert len(ax.patches) == 3
    plt.close(fig)


def test_draw_fret_trajectory_overlay_modes():
    import numpy as np

    from napari_phasors.fret_tab import draw_fret_trajectory_overlay

    plt, fig, ax = _agg_axes()
    real = np.linspace(0.9, 0.1, 200)
    imag = np.linspace(0.1, 0.4, 200)
    eff = np.linspace(0, 1, 200)
    # Colormap mode, interpolated list (<=32).
    draw_fret_trajectory_overlay(
        ax, real, imag, eff, settings={"fret_colormap": ["#000000", "#ffffff"]}
    )
    # Colormap mode, large list -> ListedColormap.
    draw_fret_trajectory_overlay(
        ax,
        real,
        imag,
        eff,
        settings={"fret_colormap": [f"C{i % 10}" for i in range(40)]},
    )
    # Colormap mode, non-list colormap -> default turbo.
    draw_fret_trajectory_overlay(
        ax, real, imag, eff, settings={"fret_colormap": "turbo"}
    )
    # Plain (no colormap) mode draws a single gray line.
    draw_fret_trajectory_overlay(
        ax, real, imag, eff, settings={"use_colormap": False}
    )
    assert ax.collections or ax.lines
    assert len(ax.patches) >= 2  # donor + background dots each call
    plt.close(fig)


def test_draw_phasor_mesh_full_quadrant_and_modulation():
    from napari_phasors.phasor_mapping_tab import draw_phasor_mesh

    plt, fig, ax = _agg_axes()
    # Non-semicircle geometry (full quadrant) with the Modulation field and a
    # supplied modulation range -> exercises the wrap + range branches.
    image = draw_phasor_mesh(
        ax,
        "Modulation",
        semicircle=False,
        modulation_range=(0.2, 0.9),
        colormap="viridis",
    )
    assert image is not None
    # Unknown colormap name falls back to viridis; no range -> auto vmin/vmax.
    image2 = draw_phasor_mesh(
        ax, "Modulation", semicircle=True, colormap="not_a_real_cmap_xyz"
    )
    assert image2 is not None
    plt.close(fig)


def test_normalize_rgb_and_solid_contour_cmap():

    from napari_phasors._utils import make_solid_contour_cmap, normalize_rgb

    assert normalize_rgb(None) is None
    # Matplotlib color string.
    assert normalize_rgb("red") == pytest.approx((1.0, 0.0, 0.0))
    # 0-255 array is scaled into 0-1.
    assert normalize_rgb([255, 0, 0]) == pytest.approx((1.0, 0.0, 0.0))
    # Already-normalized array is passed through.
    assert normalize_rgb([0.5, 0.25, 0.0]) == pytest.approx((0.5, 0.25, 0.0))
    cmap = make_solid_contour_cmap("solid", "#ff0000")
    # Low end is blended toward white, high end is the target color.
    assert cmap(1.0)[:3] == pytest.approx((1.0, 0.0, 0.0))
    assert cmap(0.0)[0] > cmap(0.0)[1]  # still reddish at the low end


def test_null_progress_supports_progress_api():
    from napari_phasors._utils import _NullProgress

    with _NullProgress() as prog:
        prog.update(1)
        prog.set_description("x")
        prog.increment()
        assert list(prog) == []
        prog.close()


# -- Copy-settings -> UI population (all analysis tabs) --------------------


def test_apply_settings_to_ui_populates_all_tabs(qtbot, make_viewer_model):
    """A full settings dict drives calibration, filter, components, mapping,
    FRET and selection tabs in one pass."""

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    settings = {
        "frequency": [80.0],
        "calibrated": True,
        "calibration_phase": 0.1,
        "calibration_modulation": 0.9,
        # Wavelet branch + upper threshold (median is covered elsewhere).
        "filter": {"method": "wavelet", "sigma": 2.5, "levels": 3},
        "threshold_method": "otsu",
        "threshold": 0.5,
        "threshold_upper": 9.0,
        "component_analysis": {
            "components": {
                "0": {
                    "name": "C1",
                    "gs_harmonics": {
                        "1": {"g": 0.2, "s": 0.3},
                        "2": {"g": 0.15, "s": 0.25},
                    },
                },
                "1": {
                    "name": "C2",
                    "gs_harmonics": {
                        "1": {"g": 0.7, "s": 0.4},
                        "2": {"g": 0.6, "s": 0.35},
                    },
                },
            }
        },
        "lifetime": {"lifetime_type": "Apparent Phase Lifetime"},
        "fret_analysis": {
            "donor_lifetime": 3.5,
            "donor_background": 0.1,
            "donor_fretting": 0.8,
            "background_real": 0.05,
            "background_imag": 0.02,
        },
        "selections": {
            "circular_cursors": [
                {"g": 0.3, "s": 0.3, "radius": 0.1, "color": [255, 0, 0, 255]}
            ],
            "elliptical_cursors": [
                {
                    "g": 0.5,
                    "s": 0.4,
                    "radius": 0.1,
                    "radius_minor": 0.05,
                    "angle": 30.0,
                    "color": "#00ff00",
                }
            ],
            "polar_cursors": [
                {
                    "phase_min": 10.0,
                    "phase_max": 40.0,
                    "modulation_min": 0.5,
                    "modulation_max": 0.8,
                }
            ],
        },
        "semi_circle": True,
        "log_scale": True,
        "bins": 128,
        "batch_group_config": {
            "mode": "Grouped",
            "assignments": {"a.ome.tif": 1},
            "group_names": {"1": "G1"},
            "group_colors": {"1": "#123456"},
        },
    }
    widget._apply_settings_to_ui(settings)

    assert widget.calibration_group.isChecked()
    assert widget._copied_calibration is not None
    assert widget.filter_group.isChecked()
    assert (
        widget.filter_method_combo.currentText() == "Wavelet (binlet pawFLIM)"
    )
    assert widget.wavelet_sigma_spin.value() == 2.5
    assert widget.wavelet_levels_spin.value() == 3
    assert widget.threshold_max_spin.value() == 9.0
    assert widget.components_group.isChecked()
    assert len(widget._component_rows) == 2
    assert widget.fret_group.isChecked()
    assert widget.fret_donor_lifetime_spin.value() == 3.5
    assert widget.fret_background_spin.value() == 0.1
    assert widget.fret_fretting_spin.value() == 0.8
    assert widget.mapping_group.isChecked()
    assert widget.selection_group.isChecked()
    assert len(widget._cursor_rows) == 3
    assert widget._group_config["mode"] == "Grouped"
    assert widget._group_config["group_names"] == {1: "G1"}
    assert widget.calib_frequency_spin.text() == "80.0"


def test_apply_settings_to_ui_ignores_empty_and_bad_frequency(
    qtbot, make_viewer_model
):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    # Empty settings is a no-op.
    widget._apply_settings_to_ui({})
    widget._apply_settings_to_ui(None)
    # A non-numeric frequency is swallowed, and a single component is ignored.
    widget._apply_settings_to_ui(
        {
            "frequency": "not-a-number",
            "component_analysis": {
                "components": {
                    "0": {"gs_harmonics": {"1": {"g": 0.1, "s": 0.2}}}
                }
            },
        }
    )
    assert not widget.components_group.isChecked()


def test_component_style_dialogs_apply_on_accept(
    qtbot, make_viewer_model, monkeypatch
):
    from qtpy.QtWidgets import QDialog

    import napari_phasors._batch_analysis as ba

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    monkeypatch.setattr(ba.QDialog, "exec", lambda self: QDialog.Accepted)
    widget._open_component_line_style_dialog()
    widget._open_component_label_style_dialog()
    # Accepting writes the (default) values back into the style dicts.
    assert "line_width" in widget._component_line_style
    assert "fontsize" in widget._component_label_style
    assert widget._component_line_style["show_projection_fill"] is True
    assert widget._component_line_style[
        "projection_fill_alpha"
    ] == pytest.approx(0.4)

    # A rejected dialog leaves the styles untouched.
    before = dict(widget._component_line_style)
    monkeypatch.setattr(ba.QDialog, "exec", lambda self: QDialog.Rejected)
    widget._open_component_line_style_dialog()
    assert widget._component_line_style == before


def test_remove_component_and_cursor_rows(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    # Components start with two rows; a third can be added then removed.
    widget._add_component_row("Extra", 0.4, 0.4)
    assert len(widget._component_rows) == 3
    widget._remove_component_row(widget._component_rows[-1])
    assert len(widget._component_rows) == 2
    # The minimum of two rows cannot be removed.
    widget._remove_component_row(widget._component_rows[-1])
    assert len(widget._component_rows) == 2

    # Cursor rows can be added and removed freely.
    widget._add_cursor_row()
    widget._add_cursor_row()
    n = len(widget._cursor_rows)
    widget._remove_cursor_row(widget._cursor_rows[-1])
    assert len(widget._cursor_rows) == n - 1


def test_has_extra_outputs_branches(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    def _reset():
        widget.plot_individual_checkbox.setChecked(False)
        widget.plot_combined_checkbox.setChecked(False)
        for g in (
            widget.components_group,
            widget.mapping_group,
            widget.fret_group,
            widget.selection_group,
        ):
            g.setChecked(False)

    _reset()
    assert widget._has_extra_outputs() is False

    # A combined phasor plot counts as an extra output.
    widget.plot_combined_checkbox.setChecked(True)
    assert widget._has_extra_outputs() is True

    # A per-tab plot toggle counts when its group is enabled.
    _reset()
    widget.components_group.setChecked(True)
    widget.components_plot_toggle.setChecked(True)
    assert widget._has_extra_outputs() is True

    # Selection statistics count even without a plot.
    _reset()
    widget.selection_group.setChecked(True)
    widget.selection_plot_toggle.setChecked(False)
    widget.selection_stats_checkbox.setChecked(True)
    assert widget._has_extra_outputs() is True

    # A per-tab stats export counts.
    _reset()
    widget.mapping_group.setChecked(True)
    widget.mapping_plot_toggle.setChecked(False)
    widget.mapping_export_controls["stats"].setChecked(True)
    assert widget._has_extra_outputs() is True


def test_collect_filter_kwargs_wavelet_and_manual(qtbot, make_viewer_model):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    widget.filter_method_combo.setCurrentText("Wavelet (binlet pawFLIM)")
    widget.wavelet_sigma_spin.setValue(1.5)
    widget.wavelet_levels_spin.setValue(4)
    widget.threshold_method_combo.setCurrentText("Manual")
    widget.threshold_min_spin.setValue(0.5)
    widget.threshold_max_spin.setValue(5.0)

    kwargs = widget._collect_filter_kwargs()
    assert kwargs["filter_method"] == "wavelet"
    assert kwargs["sigma"] == 1.5
    assert kwargs["levels"] == 4
    assert kwargs["threshold_method"] == "manual"
    assert kwargs["threshold"] == 0.5
    assert kwargs["threshold_upper"] == 5.0


def test_masked_signal_mean_applies_mask():
    """The masked mean averages only the pixels kept by the mask."""
    from napari_phasors._batch_analysis import _masked_signal_mean

    full = np.zeros((3, 2, 2))
    full[:, 0, 0] = [1, 2, 3]
    full[:, 0, 1] = [10, 20, 30]
    full[:, 1, 0] = [100, 200, 300]
    full[:, 1, 1] = [1000, 2000, 3000]

    mask = {"array": np.array([[1, 0], [0, 0]]), "invert": False}
    assert np.allclose(_masked_signal_mean(full, 0, mask), [1, 2, 3])

    # No mask -> mean over every pixel.
    expected_all = np.mean(
        [[1, 10, 100, 1000], [2, 20, 200, 2000], [3, 30, 300, 3000]], axis=1
    )
    assert np.allclose(_masked_signal_mean(full, 0, None), expected_all)

    # Invert keeps the three pixels outside the mask.
    inv = {"array": np.array([[1, 0], [0, 0]]), "invert": True}
    expected_inv = np.mean(
        [[10, 100, 1000], [20, 200, 2000], [30, 300, 3000]], axis=1
    )
    assert np.allclose(_masked_signal_mean(full, 0, inv), expected_inv)

    # A mismatched mask shape falls back to averaging every pixel.
    bad = {"array": np.ones((3, 3)), "invert": False}
    assert np.allclose(_masked_signal_mean(full, 0, bad), expected_all)


def test_signal_export_ometiff_outputs(qtbot, make_viewer_model, tmp_path):
    """OME-TIFFs written by napari-phasors export individual + combined signals."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    for name in ("a", "b"):
        write_ome_tiff(
            str(in_root / f"{name}.ome.tif"),
            _make_phasor_layer(name=name, harmonic=[1, 2]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)

    assert widget._signal_available is True
    widget.signal_group.setChecked(True)
    widget.signal_individual_checkbox.setChecked(True)
    widget.signal_combined_checkbox.setChecked(True)

    widget.run_batch()

    individual = list(
        (out_root / "Individual image analysis" / "Signal Plots").rglob(
            "*_signal.png"
        )
    )
    assert len(individual) == 2
    combined = (
        out_root / "Combined analysis" / "Signal Plots" / "combined_signal.png"
    )
    assert combined.exists()
    assert "2/2 files processed" in widget.status_label.text()


def test_signal_export_unavailable_for_third_party_ometiff(
    qtbot, make_viewer_model, tmp_path
):
    """An OME-TIFF without a stored signal locks the signal tab."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    layer = _make_phasor_layer(name="ext", harmonic=[1, 2])
    del layer.metadata["summed_signal"]  # emulate a file written elsewhere
    write_ome_tiff(str(in_root / "ext.ome.tif"), layer)

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)

    assert widget._signal_available is False
    assert "unavailable" in widget._signal_status.text().lower()
    assert widget._signal_export_requested() is False


def test_signal_export_raw_tif(qtbot, make_viewer_model, tmp_path):
    """Raw files retain the per-pixel signal and export individual plots."""
    import tifffile

    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    raw = make_raw_flim_data(
        n_time_bins=16, shape=(4, 4), time_constants=[0.1, 1, 10]
    ).astype(np.float32)
    # minisblack: tifffile would otherwise store a 4-wide array as RGBA.
    tifffile.imwrite(str(in_root / "raw_a.tif"), raw, photometric="minisblack")
    tifffile.imwrite(str(in_root / "raw_b.tif"), raw, photometric="minisblack")

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(False)
    widget.harmonics_edit.setText("1")

    assert widget._signal_available is True
    widget.signal_group.setChecked(True)
    widget.signal_individual_checkbox.setChecked(True)

    widget.run_batch()

    individual = list(
        (out_root / "Individual image analysis" / "Signal Plots").rglob(
            "*_signal.png"
        )
    )
    assert len(individual) == 2


def _fake_channel_results(profiles_by_channel):
    """Build a batch ``results`` list emulating one file's per-channel layers."""
    results = []
    for channel, profile in profiles_by_channel:
        layer = Image(
            np.zeros((2, 2)),
            name=f"f Intensity: Channel {channel} [Phasor]",
            metadata={
                "settings": {"channel": channel},
                "_signal_profile": np.asarray(profile, dtype=float),
            },
        )
        results.append((layer, []))
    return results


def _signal_export_widget(make_viewer_model, qtbot, out_root, channel_mode):
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._export_folder = str(out_root)
    widget._signal_export_cfg = {
        "individual": True,
        "combined": True,
        "png": True,
        "csv": False,
        "normalize": "none",
        "channel_mode": channel_mode,
        "color": "#1f77b4",
        "white_background": True,
        "legend": True,
    }
    widget._signal_combined = {}
    return widget


def test_signal_export_channels_separate(qtbot, make_viewer_model, tmp_path):
    out_root = tmp_path / "out"
    out_root.mkdir()
    widget = _signal_export_widget(
        make_viewer_model, qtbot, out_root, "separate"
    )
    for name in ("a", "b"):
        widget._emit_signal_outputs(
            f"{name}.tif",
            _fake_channel_results([(0, [1, 2, 3, 4]), (1, [4, 3, 2, 1])]),
            ".tif",
            "",
            False,
        )
    widget._write_signal_combined()

    ind = out_root / "Individual image analysis" / "Signal Plots"
    assert (ind / "a_Channel_0_signal.png").exists()
    assert (ind / "a_Channel_1_signal.png").exists()
    assert not (ind / "a_signal.png").exists()
    comb = out_root / "Combined analysis" / "Signal Plots"
    assert (comb / "combined_signal_Channel_0.png").exists()
    assert (comb / "combined_signal_Channel_1.png").exists()
    assert not (comb / "combined_signal.png").exists()


def test_signal_export_channels_together(qtbot, make_viewer_model, tmp_path):
    out_root = tmp_path / "out"
    out_root.mkdir()
    widget = _signal_export_widget(
        make_viewer_model, qtbot, out_root, "together"
    )
    for name in ("a", "b"):
        widget._emit_signal_outputs(
            f"{name}.tif",
            _fake_channel_results([(0, [1, 2, 3, 4]), (1, [4, 3, 2, 1])]),
            ".tif",
            "",
            False,
        )
    widget._write_signal_combined()

    ind = out_root / "Individual image analysis" / "Signal Plots"
    assert (ind / "a_signal.png").exists()  # channels overlaid in one figure
    assert not (ind / "a_Channel_0_signal.png").exists()
    comb = out_root / "Combined analysis" / "Signal Plots"
    assert (comb / "combined_signal.png").exists()  # one overlaid figure
    assert not (comb / "combined_signal_Channel_0.png").exists()


def test_signal_export_csv_only(qtbot, make_viewer_model, tmp_path):
    """CSV-only export writes signal data as CSV and no PNG."""
    out_root = tmp_path / "out"
    out_root.mkdir()
    widget = _signal_export_widget(
        make_viewer_model, qtbot, out_root, "together"
    )
    widget._signal_export_cfg["png"] = False
    widget._signal_export_cfg["csv"] = True
    for name in ("a", "b"):
        widget._emit_signal_outputs(
            f"{name}.tif",
            _fake_channel_results([(0, [1, 2, 3, 4])]),
            ".tif",
            "",
            False,
        )
    widget._write_signal_combined()

    ind = out_root / "Individual image analysis" / "Signal Plots"
    assert (ind / "a_signal.csv").exists()
    assert not (ind / "a_signal.png").exists()
    comb = out_root / "Combined analysis" / "Signal Plots"
    combined_csv = comb / "combined_signal.csv"
    assert combined_csv.exists()
    assert not (comb / "combined_signal.png").exists()
    # Header carries the bin column plus a mean/std pair for the single group.
    header = combined_csv.read_text().splitlines()[0].split(",")
    assert header[0] == "bin"
    assert any("mean" in h for h in header)
    assert any("std" in h for h in header)


# -- Copy settings dialog wiring --------------------------------------------


def test_on_copy_settings_shows_error_when_file_read_fails(
    qtbot, make_viewer_model, monkeypatch
):
    """A file chosen in the Copy Settings dialog that fails to parse
    surfaces the read error via ``show_error`` (rather than raising)."""
    from qtpy.QtWidgets import QDialog

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    class _FakeCopyDialog:
        def __init__(self, layer_names, parent=None):
            pass

        def exec_(self):
            return QDialog.Accepted

        def selected_file(self):
            return "/tmp/bad_settings.ome.tif"

        def selected_layer(self):
            return None

    monkeypatch.setattr(
        "napari_phasors._batch_analysis.CopySettingsDialog", _FakeCopyDialog
    )

    def _raise(path):
        raise ValueError("bad tiff")

    monkeypatch.setattr(
        "napari_phasors._batch_analysis.read_ome_tiff_settings", _raise
    )

    with patch("napari_phasors._batch_analysis.show_error") as mock_show_error:
        widget._on_copy_settings()

    mock_show_error.assert_called_once_with(
        "Could not read settings: bad tiff"
    )


def test_on_copy_settings_from_layer_includes_harmonics(
    qtbot, make_viewer_model, monkeypatch
):
    """Copying from a layer (no file chosen) folds the layer's harmonics
    into the settings dict passed on to the UI."""
    from qtpy.QtWidgets import QDialog

    viewer = make_viewer_model()
    widget = BatchAnalysisWidget(viewer)
    qtbot.addWidget(widget)

    layer = _make_phasor_layer(name="Source", harmonic=[1, 2])
    viewer.add_layer(layer)
    assert layer.metadata.get("harmonics") is not None

    class _FakeCopyDialog:
        def __init__(self, layer_names, parent=None):
            pass

        def exec_(self):
            return QDialog.Accepted

        def selected_file(self):
            return ""

        def selected_layer(self):
            return layer.name

    monkeypatch.setattr(
        "napari_phasors._batch_analysis.CopySettingsDialog", _FakeCopyDialog
    )

    captured = {}

    def _fake_apply(settings):
        captured["settings"] = settings

    monkeypatch.setattr(widget, "_apply_settings_to_ui", _fake_apply)

    widget._on_copy_settings()

    assert captured["settings"]["harmonics"] == layer.metadata["harmonics"]


# -- End-of-batch summary reporting -----------------------------------------


def test_run_batch_reports_failed_files_via_show_error(
    qtbot, make_viewer_model, tmp_path, monkeypatch
):
    """A file that errors during read/compute is collected into ``failed``
    and reported (with its name and error message) via ``show_error`` in the
    end-of-batch summary, alongside the successfully processed count."""
    in_root = tmp_path / "in"
    in_root.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()

    write_ome_tiff(
        str(in_root / "good.ome.tif"), _make_phasor_layer(name="good")
    )
    write_ome_tiff(
        str(in_root / "bad.ome.tif"), _make_phasor_layer(name="bad")
    )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._input_folder = str(in_root)
    widget._rescan()
    idx = widget.format_combobox.findData(".ome.tif")
    widget.format_combobox.setCurrentIndex(idx)
    widget._export_folder = str(out_root)
    widget.export_ometiff_checkbox.setChecked(True)

    original = BatchAnalysisWidget._read_compute_file

    def flaky_read_compute(self, path, *args, **kwargs):
        if os.path.basename(path) == "bad.ome.tif":
            raise RuntimeError("boom")
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(
        BatchAnalysisWidget, "_read_compute_file", flaky_read_compute
    )

    with patch("napari_phasors._batch_analysis.show_error") as mock_show_error:
        widget.run_batch()

    mock_show_error.assert_called_once()
    message = mock_show_error.call_args[0][0]
    assert "Batch complete: 1/2 files processed." in message
    assert "1 failed." in message
    assert "bad.ome.tif: boom" in message
    assert (out_root / "OME-TIFF" / "good.ome.tif").exists()


# -- Component-fraction overlay edge cases ----------------------------------


def test_components_overlay_returns_original_when_component_coords_missing():
    """No component_real/component_imag in the overlay leaves it unchanged."""
    real = np.array([0.3, 0.5])
    imag = np.array([0.2, 0.4])
    overlay = {
        "kind": "components",
        "components": {
            "analysis_type": "linear",
            "line_style": {"show_fraction_histogram": True},
        },
    }
    out = BatchAnalysisWidget._components_overlay_with_fraction_data(
        overlay, real, imag
    )
    assert out is overlay
    assert "fraction_data" not in out


def test_components_overlay_squeezes_multi_dim_component_arrays():
    """A ``(1, N)``-shaped component real/imag pair (as produced by some
    component-fit paths) is squeezed to 1-D before the fraction is computed."""
    rng = np.random.default_rng(1)
    real = rng.uniform(0.2, 0.8, 200)
    imag = rng.uniform(0.1, 0.5, 200)
    overlay = {
        "kind": "components",
        "components": {
            "analysis_type": "linear",
            "component_real": [[0.2, 0.8]],
            "component_imag": [[0.1, 0.5]],
            "line_style": {"show_fraction_histogram": True},
        },
    }
    out = BatchAnalysisWidget._components_overlay_with_fraction_data(
        overlay, real, imag
    )
    assert out["fraction_data"].shape == real.shape
    assert np.asarray(out["fraction_data"], dtype=float).dtype == np.float64


def test_components_overlay_returns_original_when_fraction_computation_fails(
    monkeypatch,
):
    """If ``linear_projection_fraction`` raises, the overlay is returned
    unchanged instead of propagating the exception."""
    import napari_phasors._batch_analysis as ba

    real = np.array([0.3, 0.5])
    imag = np.array([0.2, 0.4])
    overlay = {
        "kind": "components",
        "components": {
            "analysis_type": "linear",
            "component_real": [0.2, 0.8],
            "component_imag": [0.1, 0.5],
            "line_style": {"show_fraction_histogram": True},
        },
    }

    def _raise(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(ba, "linear_projection_fraction", _raise)

    out = ba.BatchAnalysisWidget._components_overlay_with_fraction_data(
        overlay, real, imag
    )

    assert out is overlay
    assert "fraction_data" not in out


# -- Mapping-overlay coloring (Phase / Modulation) --------------------------


def test_save_phasor_plot_png_colors_by_modulation(tmp_path, monkeypatch):
    """A mapping overlay with ``color_by == "Modulation"`` colors the exported
    plot by the modulation metric (not phase)."""
    from phasorpy.phasor import phasor_to_polar

    import napari_phasors._batch_analysis as ba

    rng = np.random.default_rng(2)
    real = rng.uniform(-0.4, 0.9, 300)
    imag = rng.uniform(-0.4, 0.9, 300)

    captured = {}

    def _fake_color_plot_by_metric(
        plot, real_, imag_, metric, cmap, display, plot_type, value_range=None
    ):
        captured["metric"] = metric

    monkeypatch.setattr(
        ba, "_color_plot_by_metric", _fake_color_plot_by_metric
    )

    display = {"plot_type": "Scatter", "semi_circle": True}
    overlay = {"kind": "mapping", "color_by": "Modulation"}

    ba._save_phasor_plot_png(
        real, imag, display, overlay, str(tmp_path / "out.png")
    )

    _, expected_modulation = phasor_to_polar(real, imag)
    assert "metric" in captured
    np.testing.assert_allclose(captured["metric"], expected_modulation)


class _FakeMetricAx:
    """Minimal stand-in for ``PhasorPlot.ax`` that records ``scatter`` kwargs."""

    def scatter(self, *args, **kwargs):
        self.kwargs = kwargs


class _FakeMetricPlot:
    def __init__(self):
        self.ax = _FakeMetricAx()


def test_color_plot_by_metric_resolves_default_colormap_when_cmap_is_none():
    """A ``None`` colormap resolves to the "jet" default rather than being
    passed through as-is."""
    import napari_phasors._batch_analysis as ba

    plot = _FakeMetricPlot()
    real = np.array([0.1, 0.2, 0.3])
    imag = np.array([0.1, 0.2, 0.3])
    metric = np.array([10.0, 20.0, 30.0])

    ba._color_plot_by_metric(plot, real, imag, metric, None, {}, "Scatter")

    assert plot.ax.kwargs["cmap"] is not None


def test_color_plot_by_metric_falls_back_to_jet_when_resolution_fails(
    monkeypatch,
):
    """If resolving the requested colormap name returns ``None``, the
    function falls back to resolving "jet" instead of leaving ``cmap=None``."""
    import napari_phasors._batch_analysis as ba

    real_resolve = ba.resolve_colormap_by_name
    calls = {"n": 0}

    def flaky_resolve(name):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return real_resolve(name)

    monkeypatch.setattr(ba, "resolve_colormap_by_name", flaky_resolve)

    plot = _FakeMetricPlot()
    real = np.array([0.1, 0.2, 0.3])
    imag = np.array([0.1, 0.2, 0.3])
    metric = np.array([10.0, 20.0, 30.0])

    ba._color_plot_by_metric(
        plot, real, imag, metric, "viridis", {}, "Scatter"
    )

    assert calls["n"] == 2
    assert plot.ax.kwargs["cmap"] is not None


def test_batch_files_in_flight_is_bounded_by_the_workers(tmp_path):
    """Twice the worker count keeps the pool fed without queueing the batch."""
    from napari_phasors._batch_analysis import _batch_files_in_flight

    files = []
    for index in range(20):
        path = tmp_path / f"{index}.bin"
        path.write_bytes(b"x" * 1024)
        files.append(str(path))

    assert _batch_files_in_flight(files, 1) == 2
    assert _batch_files_in_flight(files, 4) == 8
    # Never zero, whatever is passed in.
    assert _batch_files_in_flight(files, 0) == 1


def test_batch_files_in_flight_drops_when_memory_is_tight(
    tmp_path, monkeypatch
):
    """A machine that cannot hold 2N decoded files decodes fewer at once."""
    from napari_phasors import _batch_analysis, _parallel
    from napari_phasors._batch_analysis import _batch_files_in_flight

    path = tmp_path / "big.bin"
    path.write_bytes(b"x" * 4096)
    files = [str(path)] * 8

    monkeypatch.setattr(_batch_analysis, "items_for_memory", lambda *a, **k: 3)
    assert _batch_files_in_flight(files, 8) == 3
    # A cap looser than the structural bound leaves it alone.
    monkeypatch.setattr(
        _batch_analysis, "items_for_memory", lambda *a, **k: 999
    )
    assert _batch_files_in_flight(files, 2) == 4
    # No reading at all means no cap.
    monkeypatch.setattr(
        _batch_analysis, "items_for_memory", lambda *a, **k: None
    )
    assert _batch_files_in_flight(files, 2) == 4
    assert _parallel.memory_fraction() > 0


def test_batch_files_in_flight_ignores_unreadable_paths(tmp_path):
    """A path that cannot be stat'ed contributes nothing rather than raising."""
    from napari_phasors._batch_analysis import _batch_files_in_flight

    assert _batch_files_in_flight([str(tmp_path / "missing.bin")], 2) == 4


def test_transparency_controls_are_stored_as_alpha(qtbot, make_viewer_model):
    """The batch dialogs ask for transparency and store its complement.

    The exported plots are drawn with matplotlib, whose ``alpha`` is opacity,
    so every transparency control is inverted on the way into the settings.
    """
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    widget.mapping_mesh_transparency_spin.setValue(0.25)
    assert widget._collect_mapping()["mesh_alpha"] == pytest.approx(0.75)

    controls = widget._plot_combined_controls
    controls["marker_transparency"].setValue(0.4)
    settings = widget._collect_plot_settings(mode="combined")
    assert settings["marker_alpha"] == pytest.approx(0.6)


def test_component_line_transparency_is_stored_as_alpha(
    qtbot, make_viewer_model, monkeypatch
):
    """The line style dialog's transparency round-trips through ``line_alpha``."""
    from qtpy.QtWidgets import QDialog

    import napari_phasors._batch_analysis as ba

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    widget._component_line_style["line_alpha"] = 0.4

    seen = {}

    def _accept(dialog):
        # The spinbox shows transparency, i.e. the complement of the stored
        # alpha; nudge it and confirm the inverse lands back in the style.
        spin = dialog.findChildren(QDoubleSpinBox)
        seen["values"] = [s.value() for s in spin]
        return QDialog.Accepted

    monkeypatch.setattr(ba.QDialog, "exec", _accept)
    widget._open_component_line_style_dialog()

    assert pytest.approx(0.6) in seen["values"]
    assert widget._component_line_style["line_alpha"] == pytest.approx(0.4)


def test_export_histogram_honours_log_scale_and_bins(qtbot, tmp_path):
    """Batch histograms follow the log-scale and bin choices."""
    from napari_phasors._batch_analysis import (
        _new_export_histogram,
        _save_histogram_png,
        default_group_config,
    )

    config = default_group_config()
    assert config["log_scale"] is False
    assert config["bins"] == 150

    config.update(log_scale=True, bins=40)
    hw = _new_export_histogram(config, "Lifetime")
    hw.update_data(np.random.default_rng(0).normal(size=500))
    assert len(hw.counts) == 40
    assert hw.ax.get_yscale() == "symlog"

    path = tmp_path / "hist.png"
    _save_histogram_png(
        np.random.default_rng(1).normal(size=500),
        30,
        str(path),
        "Lifetime",
        log_scale=True,
    )
    assert path.exists()


# -- Absolute concentration helpers ------------------------------------------
# The scenarios are sections of the tests above, one widget for each of them.

#: Positions of the two components the concentration sections place.
_CONC_COMPONENTS = ((0.9, 0.25), (0.25, 0.43))


def _concentration_ready(widget, reference_layer=None):
    """Set *widget* up for a two-component absolute concentration.

    Places and names the components and measures the reference solution on
    *reference_layer*; without one the reference is typed in, from empty.
    """
    widget.components_group.setChecked(True)
    widget.analysis_type_combo.setCurrentText(ABSOLUTE_CONCENTRATION)
    for row, name, (g, s) in zip(
        widget._component_rows,
        ("Free", "Bound"),
        _CONC_COMPONENTS,
        strict=True,
    ):
        row["name"].setText(name)
        row["g"].setText(str(g))
        row["s"].setText(str(s))
        widget._store_component_coord(row)
    if reference_layer is not None:
        widget.concentration_reference_combo.setCurrentText(
            reference_layer.name
        )
    else:
        widget.concentration_reference_combo.setCurrentText(MANUAL_REFERENCE)
        for edit in (
            widget.concentration_mean_edit,
            widget.concentration_g_edit,
            widget.concentration_s_edit,
        ):
            edit.setText("")
        widget._store_concentration_reference()


def _concentration_config(ratio=None, calibrated=0, units="mM"):
    """Return a batch components config for an absolute concentration."""
    return {
        "analysis_type": "concentration",
        "names": ["Free", "Bound"],
        "colormaps": ["magenta", "cyan"],
        "component_real": [_CONC_COMPONENTS[0][0], _CONC_COMPONENTS[1][0]],
        "component_imag": [_CONC_COMPONENTS[0][1], _CONC_COMPONENTS[1][1]],
        "harmonic": 1,
        "concentration": {
            "calibrated_component": calibrated,
            "reference": [5.0, 0.8, 0.28],
            "reference_layer": None,
            "reference_concentration": 2.0,
            "units": units,
            "brightness_ratio": ratio,
        },
    }


@pytest.mark.parametrize(
    ("layer_name", "tab", "label"),
    [
        ("img [(Linear Projection) Donor]", "components", "Donor fraction"),
        ("img [(Component Fit) A]", "components", "A fraction"),
        (
            "img [(Absolute Concentration) Free]",
            "components",
            "Free concentration",
        ),
        ("img [Apparent Phase Lifetime]", "phasor_mapping", None),
        ("img [Phase]", "phasor_mapping", None),
        ("img [FRET efficiency]", "fret", None),
        ("img [Cursor selection]", "selection", None),
        ("img [Cluster selection]", "selection", None),
        ("img [Phasor]", None, "Phasor"),
        ("img [(Parameter) Ratio]", "parameters", "Ratio"),
    ],
)
def test_batch_output_layer_classification(layer_name, tab, label):
    """The analysis tab and file label come from the bracketed analysis."""
    assert BatchAnalysisWidget._subfolder_for_layer(None, layer_name) == tab
    expected = label or layer_name[layer_name.index("[") + 1 : -1]
    assert BatchAnalysisWidget._clean_layer_name(None, layer_name) == expected


def test_run_button_is_blocked_with_a_reason_until_configured(
    make_viewer_model, qtbot, tmp_path
):
    """The run button explains what is missing instead of being disabled."""
    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)

    reason = widget._run_validation()
    assert reason == "Select an input folder containing supported files."
    assert widget.run_button.toolTip() == reason

    widget._input_folder = str(tmp_path)
    widget._export_folder = None
    widget._update_run_enabled()
    assert widget.run_button.toolTip() == widget._run_validation()


def test_derived_parameters_pipeline_and_settings(qtbot, make_viewer_model):
    """Parameters use every earlier step's outputs, are checked when the
    batch is set up and are copied from a layer's settings."""
    from napari_phasors._batch_analysis import _apply_parameters

    layer = _make_phasor_layer(name="a", harmonic=[1])
    pipeline = BatchPipeline(
        components={
            "analysis_type": "linear",
            "names": ["Free", "Bound"],
            "component_real": [0.2, 0.8],
            "component_imag": [0.1, 0.5],
            "harmonic": 1,
        },
        mapping={"output_types": ["Phase"], "frequency": 80.0, "harmonic": 1},
        parameters=[
            {
                "name": "Ratio",
                "expression": "Free_fraction / Bound_fraction * Phase",
            },
            {"name": "Twice", "expression": "2 * Mean_intensity"},
        ],
    )
    free, bound, phase, ratio, twice = apply_pipeline(layer, pipeline)
    assert ratio.name == analysis_layer_name("(Parameter) Ratio", layer.name)
    assert ratio.colormap.name == "turbo"
    with np.errstate(all="ignore"):
        want = free.data / bound.data * phase.data
    want[~np.isfinite(want)] = np.nan
    np.testing.assert_allclose(ratio.data, want, equal_nan=True)
    np.testing.assert_allclose(twice.data, 2 * np.asarray(layer.data))
    odd = Image(np.ones((2, 2)), name="odd [Phase]")
    assert _apply_parameters(layer, [], [odd]) == []
    with pytest.raises(RuntimeError, match="Parameters failed.*'Phase'"):
        apply_pipeline(
            layer,
            BatchPipeline(parameters=[{"name": "P", "expression": "Phase"}]),
        )

    widget = BatchAnalysisWidget(make_viewer_model())
    qtbot.addWidget(widget)
    assert widget.build_pipeline([1]).parameters is None
    widget.parameters_group.setChecked(True)
    widget.parameters_edit.setPlainText("Ratio = Free_fraction / x\n\n B=1 ")
    assert widget.build_pipeline([1]).parameters == [
        {"name": "Ratio", "expression": "Free_fraction / x"},
        {"name": "B", "expression": "1"},
    ]
    for text, message in (
        ("", "at least one"),
        ("f1 / f2", "line 1: Write it as"),
        ("R = a\nR = b", "line 2: 'R' is already"),
        ("R = a +", "not valid"),
    ):
        widget.parameters_edit.setPlainText(text)
        with pytest.raises(ValueError, match=message):
            widget.build_pipeline([1])

    widget.parameters_group.setChecked(False)
    widget._apply_settings_to_ui({"derived_parameters": {"parameters": []}})
    assert not widget.parameters_group.isChecked()
    widget._apply_settings_to_ui(
        {
            "derived_parameters": {
                "parameters": [
                    {"name": "Ratio", "expression": "a / b"},
                    {"name": "Empty", "expression": ""},
                    "junk",
                ]
            }
        }
    )
    assert widget.parameters_group.isChecked()
    assert widget.parameters_edit.toPlainText() == "Ratio = a / b"
