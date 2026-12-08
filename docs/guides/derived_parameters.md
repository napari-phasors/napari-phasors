# Derived Parameters

The **Parameters** tab combines the results of the other analysis tabs into
new quantities, pixel by pixel. A derived parameter is a formula, such as the
ratio of two component fractions, a fraction weighted by the intensity, or
the FRET efficiency divided by a lifetime. It becomes an image layer of its
own on every selected image, and it can be plotted in the histogram and
statistics table like any other analysis output.

## Overview

A parameter is computed from the outputs that already exist for an image, so
run the analyses it needs first:

| Tab | Variables it provides |
|---|---|
| **Components** | The fraction of each component (`<name> fraction`). With Absolute Concentration, the concentration of each component (`<name> concentration`) and `Total concentration`. |
| **Phasor Mapping** | Each computed output: `Phase`, `Modulation`, `Apparent Phase Lifetime`, `Apparent Modulation Lifetime`, `Normal Lifetime`. |
| **FRET** | `FRET efficiency`. |
| Any image | `Mean intensity`, always available. |

Only the outputs of the current Components analysis method are offered. In a
Linear Projection only the first component has a layer of its own, and the
second component's fraction is one minus the first, as in the Components
histogram.

The values used are the outputs as they were computed, before any histogram
range slider clipped them for display.

## Workflow

1. **Run the analyses** the formula needs in the Components, Phasor Mapping
   and FRET tabs.
2. **Open the Parameters tab** and click **+ Add parameter**. A new, empty
   card is added and selected.
3. **Name it** in the card's name field.
4. **Build the formula** in the **Formula** box below the cards (see
   {ref}`building-a-formula`).
5. **Click Calculate Parameters**, pinned at the bottom of the tab. Every
   parameter with new edits is computed on the selected images, and a layer
   named `<image> [(Parameter) <name>]` is added for each.

```{tip}
Enable the **Autoupdate** toggle next to **Calculate Parameters** to compute a
parameter as soon as its edit is valid: when the formula changes, or when you
press Enter in (or leave) its name field. While it is on, the button is
disabled.
```

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/derived-parameters.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/derived-parameters.mp4" type="video/mp4">
</video>

## Parameter cards

Each parameter has a card, styled like the component cards:

| Element | Description |
|---|---|
| **Number and name** | The name is used in the layer name, the histogram and the statistics table. It must be unique. |
| **Trash button** | Removes the parameter and its layers. |
| **Equation** | The formula last computed, written with the variables' names, for example `= Free NADH fraction ÷ Bound NADH fraction`. It turns red with the reason when the parameter could not be computed, and shows *Not computed yet* in orange while it has edits that were not computed. |
| **Show in histogram and statistics** | Plots the parameter in the Parameters histogram and statistics docks. |

Click a card, or its name field, to edit that parameter in the **Formula**
box.

(building-a-formula)=
## Building a formula

The **Formula** box is a dashed area where the formula is built from chips.
Below it, a palette lists the variables of the selected images, grouped by the
tab that made them, followed by the operators and functions.

- **Click a chip** in the palette to add it at the end of the formula.
- **Drag a chip** from the palette to put it at a specific place. A blue line
  shows where it will land.
- **Drag a chip inside the formula** to move it.
- **Drag a chip out of the formula**, or select it and press Delete or
  Backspace, to remove it.
- **Click the `123…` chip** to type a number.

The operators are `+`, `−`, `×`, `÷`, `^` (power) and parentheses. The
functions are `√` (square root), `ln` (natural logarithm), `log₁₀`, `exp` and
`abs`; each one opens a parenthesis that must be closed.

The formula is checked as it is built. The first misplaced chip turns red, and
a line under the formula says what is wrong, for example *An operator is
missing between two values* or *1 parenthesis left open*. **Calculate
Parameters** stays clickable while something is wrong: clicking it shows
which parameter cannot be computed yet and why.

## Results

- **Layers**: each parameter is a layer per selected image, in the `turbo`
  colormap by default. Its display range starts at the 0.5th to 99.5th
  percentile of the values, so that a few extreme pixels (for example where
  the divisor of a ratio is close to zero) do not make every other pixel
  look the same. Changing the colormap, contrast or gamma of one of a
  parameter's layers changes all of them.
- **Pixels without a value**: where the formula has no finite result (a
  division by zero, the logarithm of a negative number), the pixel is left
  empty, and it is left out of the histogram and statistics like a filtered
  pixel.
- **Missing outputs**: if one of the selected images lacks an output the
  formula uses, the parameter has no layer on that image, and its card names
  the missing output.
- **Updates**: once computed, a parameter is computed again when an output it
  uses is recomputed, added or removed, and when the selection in **Phasor
  Layers** changes.
- **Histogram and statistics**: the checked parameters are plotted in the
  Parameters histogram and statistics docks. With one parameter checked, the
  axis and the range slider are named after it. The range slider sets the
  display range of the plotted parameters' layers. See
  {doc}`histogram_statistics`.
- **Saving**: the parameters, and how their layers are displayed, are stored
  in the settings of the analysed images. They are saved with the image when
  it is exported to OME-TIFF, and shown again when that image becomes the
  primary layer.

## Batch analysis

Derived parameters can also be computed on every file of a folder from the
**Parameters** tab of the batch analysis widget, where each parameter is
written as a `name = formula` line. See {doc}`batch_analysis`.
