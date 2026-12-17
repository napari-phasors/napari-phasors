# ROI Selection in the Phasor Plot


The **Selection** tab provides several modes for identifying regions of interest (ROIs) in the phasor plot and mapping the corresponding pixels back to the intensity image. The main selection modes are:

- **Cursor selection** (circular, polar, elliptical)
- **Automatic clustering** (GMM or k-means)
- **Manual selection** (freeform shapes)

Below, each mode is described in detail.

---

## Cursor selection

Define one or more cursors on the phasor plot to select regions of interest. Each cursor can be:

- Positioned and reshaped directly on the plot: circular and elliptical cursors are repositioned by clicking and dragging their body; polar cursors have no single body to drag; instead, click near any of its four edges (the two phase bounds or the two modulation bounds) and drag to move that edge independently
- Switched between **Circular**, **Polar (Sector)**, and **Elliptical** modes
- Configured with specific coordinates and other parameters in the table

All cursors are combined into one `[Cursor Selection]` labels layer per image layer, with each cursor's pixels color-coded as its cursor. Each cursor's row shows how many pixels it selects and what percentage of the valid pixels those are, pooled over every selected layer. The **Statistics** dock splits these numbers by layer (see *Statistics per layer* below).

> [!TIP]
> Enable the **Autoupdate** toggle to automatically recompute the selection (and any dependent analysis) whenever a cursor changes, instead of clicking **Calculate Selection** each time.

Click **Edit Cursor Style...** in the **Display settings** section to adjust the **Outline width** and **Transparency** (0 = opaque) of the cursor outlines drawn on the phasor plot. The style applies to every cursor and only changes how the cursors look, not the selection they make. **Reset** restores the default style.

### Circular cursors

**Circular cursors** select a circular region in phasor space, defined by:

- **Center G, S** — the coordinate of the circle's center, set by dragging the cursor on the plot or typed directly
- **Radius** — the circle's radius, set with the **Radius** field in the table

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/circular%20cursor.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/circular%20cursor.mp4" type="video/mp4">
</video>

### Polar cursors

**Polar cursors** select an annular wedge of phasor space, bounded by:

- **Phase (min / max)** — the lower and upper angular bounds, in degrees
- **Modulation (min / max)** — the lower and upper radial bounds (0 to 1)

Each of these four bounds is one edge of the wedge, and can be dragged directly in the phasor plot: click closest to the edge you want to move (whichever phase or modulation bound is nearest to the click) and drag it to a new position. The bounds can also be set numerically in the table.

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/polar%20cursor.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/polar%20cursor.mp4" type="video/mp4">
</video>

### Elliptical cursors

**Elliptical cursors** allow defining arbitrary stretching and rotation for specific phasor component analysis, defined by:

- **Center G, S** — the coordinate of the ellipse's center, set by dragging the cursor on the plot or typed directly
- **Radius** — the major-axis radius
- **rₘ** — the minor-axis radius
- **Angle** — the rotation of the major axis, in degrees

> [!TIP]
> To rotate (shift the angle of) an elliptical cursor, hold the **Shift** key and click-and-drag on the cursor.

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/elliptical%20cursor.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/elliptical%20cursor.mp4" type="video/mp4">
</video>

---

## Automatic clustering

Cluster phasors automatically with one of two methods, picked in the **Clustering Method** list:

- **GMM (Gaussian Mixture Model)** fits one ellipse per cluster. Pixels inside an ellipse belong to that cluster; pixels outside every ellipse stay unassigned.
- **K-means** partitions the phasor coordinates, assigning every valid pixel to the cluster with the nearest centroid.

Set the **Number of Clusters** and click **Apply Clustering**. The result is mapped back to the image as a labels layer where each pixel carries the label of its cluster. The table lists each cluster's center, pixel count and percentage; use its **Color** button to recolor a cluster (on the phasor plot and in the labels layer) and **×** to remove one.

**Advanced options**, collapsed by default, tune the fit. Only the options of the picked method are shown:

- **Ellipse size (sigma)** (GMM): the radii of the ellipses, in standard deviations.
- **Covariance type** (GMM): **Full** fits any ellipse, **Tied** gives every cluster the same ellipse, **Diagonal** keeps the ellipse axes along G and S, and **Spherical** fits circles.
- **Initialization**: how the starting clusters are chosen.
- **Initializations**: the number of runs from different starting points; the best run is kept. **Auto** uses scikit-learn's default.
- **Max iterations**: the maximum number of iterations of each run. **Default** uses scikit-learn's default.
- **Random seed**: the same seed and settings give the same clusters.

The **Display settings** section has two toggles:

- **Color phasor plot by cluster** paints each histogram bin, scatter point or contour with the color of its cluster.
- **Show centroids** marks the center of each cluster on the phasor plot.

Click **Edit Centroid Style...** to change the **Marker**, **Size**, **Edge width** and **Edge color** of the centroids. **Reset** restores the default style.

Each GMM ellipse is centered on the fitted Gaussian's mean, with its major/minor radii scaled from the eigenvalues of the fitted covariance by the **Ellipse size (sigma)** option. At the default sigma = 2, each ellipse is a **~98.2% confidence ellipse** of its cluster's distribution (i.e., about 98.2% of the pixels belonging to that Gaussian component are expected to fall inside the drawn ellipse.)

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/automatic%20clustering.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/automatic%20clustering.mp4" type="video/mp4">
</video>

---

## Manual selection


Use the top toolbar tools (from matplotlib) to draw circular, square, or freehand ROIs directly on the phasor plot. To select different regions, change the class (which also changes the color). To remove a class assigned in the phasor plot, assign class 0 to that region.

For circular and square selectors, once the shape is drawn, right-click to accept and apply the selection. You can use different manual selection IDs to compare multiple selections. Each selection creates a labels layer with the selected regions.

The **Drawing Tools** row of the Manual Selection panel also offers a **brush** and an **eraser**. Both paint continuously while you drag across the phasor plot: the brush assigns the currently selected class, the eraser clears whatever class is under the cursor. Selecting either one reveals a **Size** slider that sets the diameter of both tools in screen pixels, and the mouse cursor shows that footprint as you move over the plot. What gets painted follows the plot type: in histogram plots whole bins are painted, so the overlay always matches the bin under the cursor, while scatter plots are painted point by point. The layers and statistics are updated once you release the mouse button, so a long stroke stays responsive.

<video width="100%" autoplay loop muted playsinline poster="https://github.com/napari-phasors/napari-phasors-data/raw/main/gifs/manual%20selections.gif">
  <source src="https://github.com/napari-phasors/napari-phasors-data/raw/main/videos/manual%20selections.mp4" type="video/mp4">
</video>

---

## Statistics per layer

The pixel counts and percentages shown in the cursor rows, the cluster table and the manual selection rows pool every selected layer together. While the **Selection** tab is active, the **Statistics** dock (titled *Selection Statistics*) lists the same numbers separately for each layer: one row per selection and layer, for the selection mode on display.

| Column | Description |
|--------|-------------|
| Layer | The image layer the row counts pixels in |
| Selection | The cursor, cluster or manual class, numbered as in the Selection tab (*Cursor 1*, *Cluster 2*, *Selection 1*) |
| Description | Its shape and parameters, for example *Circular: G=0.500, S=0.300, radius=0.100*, *GMM ellipse: ...*, *K-means centroid: ...* or the manual selection ID |
| Color | Its color, as a hex code over a swatch of that color |
| Pixels | Pixels of that layer inside the selection |
| % Pixels | Their share of that layer's valid pixels at the current harmonic (for k-means, the harmonic it was clustered at) |

The **Pixels** of one selection add up, across its rows, to the count shown in the Selection tab. Hidden cursors and manual classes, and cursors or GMM clusters of another harmonic, are left out of the table. The table updates with every change to a selection, and switching the selection mode switches the table with it. Right-click for **Copy** and **Copy with Headers**, or use **Export Table as CSV** to save the rows.
