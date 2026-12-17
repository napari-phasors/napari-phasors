# Histogram and Statistics Table

The **Histogram** and **Statistics Table** panels in napari-phasors provide quantitative analysis for a variety of workflows, including:

- **Component analysis**
- **Phasor mapping** (lifetime, phase, modulation)
- **FRET analysis**

For component-analysis-specific setup and interpretation, see {doc}`component_analysis`.

The statistics table can also display phasor center data for each layer or group.

## Histogram

After running an analysis (component, mapping, or FRET), a **Histogram** dock panel opens automatically below the Phasor Plot widget. It shows the distribution of the computed metric values (e.g., lifetime, phase, modulation, or component fraction) across all valid pixels of all selected layers.

The Component, Phasor Mapping, and FRET histograms update when the **Phasor
Layers** selection changes. Outputs from unchecked source layers are removed
from the histogram and statistics table until their source is selected again.

### Histogram display modes

The histogram can be shown in three modes, switched in the **Histogram
Settings** dialog:

#### Merged

All selected layers' data are pooled and shown as a single curve. Merging
pools *layers*, never different quantities: when a tab plots more than one at
a time — the Components tab with several components checked — each one keeps
its own curve, pooling only its own layers.

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/histogram%20merged.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/histogram%20merged.mp4" type="video/mp4">
</video>

#### Individual layers

Each selected layer is shown as a separate curve, allowing direct comparison.

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/histogram%20individual.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/histogram%20individual.mp4" type="video/mp4">
</video>

#### Grouped

Layers can be assigned to custom groups, and each group's data is pooled and shown as a separate curve. Groups are assigned to the analysed layers — the ones listed in *Phasor Layers* — so a layer's group covers every curve derived from it. When a tab plots more than one quantity per layer, each group contributes one curve per quantity (same group colour, different dash pattern) rather than blending them.

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/histogram%20grouped.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/histogram%20grouped.mp4" type="video/mp4">
</video>

#### Groups are shared across tabs

Groups are stored on the analysed image layer itself, not on the derived output
layer, so a grouping made in one place is the grouping everywhere: the
Component, Phasor Mapping, FRET and Parameters histograms, the grouped
statistics, and the grouped contour and phasor-center modes of the **Plot
Settings** tab all show the same groups. Because the group lives in the layer's settings it is also
written to the OME-TIFF when the layer is saved, and comes back when the file
is re-opened.

#### Group colours and colormaps

Groups keep the same identity across dialogs that offer different styling. A
group given a colormap in the **Contour Layer Settings** dialog shows up in the
solid-colour dialogs (histogram, phasor centers) in that colormap's top colour,
and a group created with a solid colour there is drawn by the contour plot as a
ramp generated from that colour. Picking a new solid colour for a group that had
a colormap replaces the colormap with a ramp from the new colour; leaving the
colour alone keeps the colormap.

### Separating mask labels

When the analysed layers are masked with a labels layer (see {doc}`mask`) and
more than one label is selected, each label can be analysed on its own instead
of all of them together. Tick **Separate mask labels**, either in the
**Histogram Settings** dialog or below the statistics table — both drive the
same setting — and every masked layer contributes one dataset per label:

- the histogram draws a separate outline for each label, exactly as
  *Individual layers* does for whole layers (switching the option on from
  *Merged* selects that mode for you, since one merged curve cannot tell the
  labels apart);
- the statistics table shows one row per label, named
  `<layer> – label <n>`, and its header changes to *Label Statistics*;
- each curve is drawn in the colour napari paints that label with, so the
  plot and the labels layer read as the same thing. The colour can still be
  overridden per curve in the settings dialog.

The option only appears when it applies: a layer with a single label selected,
an inverted mask (whose analysed region is the complement of the labels, not
one region per label) or no mask at all has nothing to separate. Layers in the
selection that are not masked keep their single curve alongside the per-label
ones.

Grouping is unaffected: groups belong to the analysed layer, so every label of
a layer stays in that layer's group. Exports follow the display — the histogram
CSV writes one column of counts per label, and the statistics CSV one row per
label, including the per-timepoint rows of a time-lapse.

### Histogram features

- **Range slider**: Drag the handles to clip the display/contrast limits of the colormapped image in real time.
- **Show standard deviation**: Shades the ±1 SD band around the merged or group curve.
- **Normalize to maximum**: Divides every curve by its own peak so it reaches 1. Distributions whose pixel counts differ by orders of magnitude can then be compared in the same plot; the y axis is labelled *(normalized)* and the CSV export is scaled the same way.
- **Logarithmic y axis**: Draws the counts on a log scale so sparse tails stay visible next to a tall peak. Empty bins are drawn on the zero baseline rather than leaving gaps in the curves.
- **Number of bins**: How many bins the value range is divided into. Changing it recomputes the histogram, its CSV export and the bin-based statistics (center of mass).
- **Show Center of Mass, Mean or Median**: Overlays a vertical line at the *Center of mass*, *Mean*, or *Median*.
- **Show legend**: Toggles the curve legend. **Legend location** places it *inside* the plot at a corner or edge (upper right by default), or *outside*, to the right of, above or below the plot, where it never covers a curve.
- **White background**: Switches to a white plot background for figures.
- **Smooth curves**: Applies Gaussian smoothing to improve curve readability.
- **Layer/group colours**: Picker for per-layer or per-group histogram colours.
- **Curve colours**: In Merged mode with several quantities on screen, draws each curve either as a gradient in its own layers' colormap or in a solid colour, with a colour picker per curve.
- **Save Histogram**: Opens a dialog to export the histogram as a **PNG**, **SVG** or **JPG** image, or as a **CSV** of the underlying bin centers and counts (per layer or per group, depending on the current display mode). For the image formats the dialog sets the **aspect ratio** (as shown, square, 4:3, 3:2, 16:9, 2:1 or custom), the **size** (width and height in cm, inches or directly in pixels) and the **DPI**. It also sets the **text size** (axis labels and legend) and **tick size**, a **white background** and the **legend location** (inside the plot or outside it, when the histogram shows a legend). These choices apply to the saved file only, not to the plot on screen. A preview shows the histogram exactly as it will be saved.

## Statistics Table

The **Statistics** dock panel, linked to the histogram, displays per-layer (and optionally per-group) descriptive statistics for the currently displayed metric. The table can show statistics for:

- Lifetime, phase, or modulation (phasor mapping)
- Component fractions (component analysis)
- FRET efficiency or related metrics (FRET analysis)
- Phasor center coordinates (if enabled)
- Pixel counts and percentages of each cursor, cluster or manual selection in each layer, while the **Selection** tab is active (see {doc}`phasor_selection`)

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/table.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/table.mp4" type="video/mp4">
</video>

### Table columns

| Column | Description |
|--------|-------------|
| Name | Layer, mask label or group name |
| Center of Mass | Histogram-weighted center |
| Mean | Arithmetic mean |
| Median | 50th percentile |
| Std Dev | Standard deviation |
| Pixels *(in range)* | How many pixels the row summarises. Once a filter is on, the header names the range too — *Component 1 Pixels in 0.2 – 0.8* |
| % Pixels *(in range)* | What share of the still-valid pixels of the layer those are |
| (Phasor Center) | Center-of-mass coordinate in phasor space (if shown) |

The statistic columns name the quantity they summarise — *FRET efficiency
Mean*, *Lifetime (ns) Center of Mass*, *Component 1 Median* — so a table, and
the CSV exported from it, says what was measured. When several quantities are
plotted at once (two components, say) the table widens rather than repeating
rows: one row per analysed layer, or per group, and one column block per
quantity — *Component 1 Center of Mass … Component 2 Center of Mass …*.
Renaming a component in the Components tab relabels its curve and its columns
straight away.

The **Pixels** and **% Pixels** columns report the amount of valid data for each row alongside the active range. A pixel count is always displayed. To ensure context, the column header dynamically updates to include the active range as soon as a filter is applied—for example, *Component 1 Pixels in 0.2 – 0.8*, or *outside 0.2 – 0.8* when using an excluded range.

The denominator for the percentage calculation includes only the pixels that were **still valid** when the analysis ran—specifically, those retained after applying the intensity threshold, median filter, image mask, and any active criteria from the **Phasor Mapping** and **FRET** tabs. Group rows display the sum of pixel counts for the pooled layers.

Each column starts wide enough to show its whole header; drag the edge of a header to resize a column, and the width is kept while the table updates. Right-clicking on the table provides **Copy**, **Copy with Headers**, and **Select All** options. The entire table can also be exported to CSV via the **Export Table as CSV** button.

For time-lapse data the histogram follows the timepoint shown in the viewer,
and the table switches to one row per timepoint with the displayed frame
highlighted. The export button additionally offers *All timepoints pooled* and
*Per timepoint*. See {doc}`timelapse`.

## Example usage

1. Run any supported analysis (component, mapping, or FRET).
2. View the histogram and statistics table for all selected layers.
3. Switch between merged, individual, or grouped display modes as needed.
4. Export the histogram or statistics for publication or further analysis.
