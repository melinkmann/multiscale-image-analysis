# Multi-sample support for MIA: implementation plan

Status: draft 5. Phase 0 done (branch `multisample/phase0`, see [`prototypes/`](../prototypes/README.md) and section 5). Phase 1 written, not yet compiled (branch `multisample/phase1`, see section 5 and [`multi-sample-checklist.md`](multi-sample-checklist.md)). Written against upstream commit `bd84814`.

## 1. Goals

1. **Load several samples at once.** A sample is one specimen, such as one tissue section. Samples can differ in image size, pixel count and channel list.
2. **Measure each sample with several techniques.** For example LA-ICP-MS and micro-XRF on the same section. Each technique is aligned onto the sample's pixel grid, and all techniques are available for every sample.
3. **See selected samples together in every view.** Pick samples from a list; all views show them at the same time. Drawing a segment in any sample updates all views at once.
4. **Overlay samples in the plots.** Spectra, histograms and boxplots per sample and per segment, in one plot.
5. **Project sample A into the embedding of sample B.** Train an embedding on B only, place A's pixels into it, and measure where A's data falls. This works with one technique or several combined.
6. **Reusable settings.** Every dialog starts with the values used last time, and settings can be saved as named methods and reapplied.

Expected size: up to about 3 samples, each up to 2 million pixels and 200–500 channels per technique.

## 2. Decisions

| Question | Decision |
|---|---|
| Same channels in every sample? | No. A channel alignment step matches channels by name and by number with a tolerance, and lets you correct matches by hand. |
| Segments shared across samples? | Yes. A segment ("Tumour") has one name and colour in all samples. Each sample has its own pixel assignments. |
| Normalization when projecting A into B | Both, as an option: use B's statistics, or normalise each sample by its own. |
| Several techniques per sample? | Yes, routinely. Techniques are part of the core design, not a later add-on. |
| Large data | Sample data lives in files on the local SSD and is memory-mapped instead of loaded fully into RAM. Results are cached to disk. |
| Disk space | Will be freed as needed; not a design constraint. |
| Windows or tabs | Neither: one window, a sample list, and every view shows all selected samples together. |
| Settings | Last-used values are remembered per dialog; named presets ("methods") can be saved and loaded as JSON. |

## 3. Relevant findings in the current code

| Area | Current behaviour | Consequence |
|---|---|---|
| Loading datasets (`main.cpp`, local class `Project`) | Extra datasets are treated as extra techniques (modalities) of the same sample: same pixel count, shared segmentation, one window each. | Different samples can't be loaded. The idea of techniques sharing pixel rows and one segmentation carries over to the new design. |
| Spatial alignment (`dataset_alignment_dialog.cpp`) | Manual affine alignment from three point pairs, then resampling (nearest neighbour or bilinear) onto the reference grid. The transform is used once and not saved. | Reusable per sample and technique; the transform needs to be saved so alignment isn't redone each session. |
| Multimodal embedding | The embedding creator already combines channels from several techniques, with a weight per technique. | Reused for projection with several techniques. |
| `Database` and viewers | Each viewer gets one `Database&` (one dataset); 172 references in 15 files. | Viewers only know one dataset. Rewriting all of them is the expensive path; see section 4. |
| Data in memory (`tensor.hpp`, `dataset.hpp`) | Each dataset is one matrix in RAM, pixel by pixel (all channels of pixel 1, then pixel 2, …), in its original number type. | 3 samples × 2 M pixels × 500 channels × 4 bytes ≈ 12 GB. This machine has 32 GB of RAM. |
| `Matrix::from_pointer` | Frees the pointer when the matrix is destroyed. | Can't wrap a memory-mapped file yet; needs a non-owning variant. |
| Index arithmetic | Some code computes `element_index * channel_count()` in 32-bit integers. | Silently wrong once pixels × channels exceed about 4.3 billion (for example 6 M pixels × 750 channels). Needs an audit. |
| Segment statistics (`Dataset::segmentation_statistics`) | Recomputed from scratch, over all pixels and channels, after every segmentation change. | Each lasso stroke would scan about 12 GB. Needs incremental updates. |
| Embedding creator (Python in `embedding_creator.cpp`) | Copies the selected pixels and channels into one float32 array in RAM, then fits. The batching code for UMAP exists but is switched off. | Up to another 12 GB in RAM. Needs batching. |
| Saved embedding model | Normalization statistics and final scaling are discarded; with UMAP plus PCA preprocessing the PCA step is overwritten (`model = PCA(...)`, later `model = umap.UMAP(...)`); channels are saved only as indices. | The saved model can't place new data. t-SNE can't place new data at all. |
| Spectrum viewer | Already draws imported spectra (name, colour, values) on top of segment spectra. | Starting point for overlays. |
| Settings | Nothing is remembered between sessions. The embedding creator can save and load its channel selection as `.txt`. | Settings storage has to be built. |

## 4. Core design: one project dataset, many samples

The key idea is to present **all loaded samples to the existing views as one combined dataset**, instead of teaching every view to handle a list of datasets.

- **Combined data on one canvas, one table per technique.** All samples are placed side by side on one image, the *canvas*: an automatic grid (√n samples per row, adjustable), with a small gap between samples. Each technique stores data for every canvas pixel, so to MIA's viewers a technique looks like one large image. Every technique's table has the same rows (canvas pixels), because each technique is aligned onto its sample's pixel grid. Columns are that technique's *project channels* from the channel alignment.

  ```text
  canvas (LA-ICP-MS)                 canvas (XRF)
  ┌─────────┐ ┌───────────┐          ┌─────────┐ ┌───────────┐
  │ sample 1│ │ sample 2  │          │ sample 1│ │ sample 2  │
  └─────────┘ └───────────┘          └─────────┘ └───────────┘
  ┌───────┐                          ┌───────┐
  │sample3│   gaps: missing          │░░░░░░░│ <- not measured: missing
  └───────┘                          └───────┘
           └── same pixels, one shared segmentation ──┘
  ```

  (Changed in Phase 1 from stacking the samples' pixels one after the other. On a canvas the image viewer, lasso, features and colour maps work unchanged, because they all assume one image. The cost is the gap pixels, which hold NaN and are skipped; with the automatic grid they are typically 10–30 % of the canvas.)
- **Missing values.** A channel a sample lacks, or a technique not measured for a sample, is stored as "missing" (NaN). Pixels that fall outside a technique's measured area after alignment are missing too. MIA already uses NaN for missing values at import, but statistics and plots will need to skip it rather than fill it in.
- **Samples are pixel ranges.** Each sample knows where its pixels start and end in the tables, plus its own width, height, name and colour. For each technique it also stores the source file, the spatial alignment (affine transform and resampling method) and the channel matching.
- **Reference grid per sample.** One technique defines each sample's pixel grid, usually the one with the finest resolution; the others are resampled onto it. The choice can differ per sample.
- **Selection is visibility.** The sample list decides which samples the views show. Unselected samples keep their data and segments.
- **Shared segments come free.** One segmentation covers all pixels of all samples and all techniques, so a segment has one name and colour everywhere, while each pixel belongs to exactly one sample.
- **Most viewers work almost unchanged**, because each technique looks like one dataset with the shared segmentation, which is how MIA's multimodal feature already works. Viewers gain a sample dimension where it matters (image layout, grouping in plots) and a technique selector where channels are shown.

### 4.1 Data on disk

- On import, each sample's measurement is aligned, resampled and converted once into the project's **data store**: one float32 `.npy` file per technique in the project folder, covering the whole canvas, in project channel order, with NaN for missing channels, unmeasured pixels and the gaps between samples. (Phase 0 chose one file per sample and technique so that adding a sample never rewrites the others. With the canvas of Phase 1 that is no longer possible: a new sample changes the canvas size, so the technique files are rebuilt, copying the existing samples into their new places. This takes about as long as copying the data once, for example a minute for 12 GB on an SSD, and only happens when samples, techniques or channels are added or removed.)
- A project that has not been saved keeps its data in memory, as MIA did before. Adding a second sample asks for a project folder first.
- `.npy` is self-describing (shape, number type, layout flag), opens in Python with `numpy.load(path, mmap_mode="r")`, and has a short text header that C++ can read and write without a library.
- The file is **memory-mapped**: the operating system loads the parts in use into RAM and drops them when RAM is needed elsewhere. If everything fits in RAM it is as fast as today; if not, it slows down instead of crashing.
- MIA's embedded Python opens the same file with `numpy.memmap`, so no copy is made when passing data to Python.
- **Layout: pixel by pixel** (all channels of pixel 1, then pixel 2, …), as MIA stores data today. Decided by the Phase 0 benchmark on a 2 M pixel × 500 channel sample (4 GB) on this machine's SSD, "cold" meaning not in RAM:

  | Operation | Pixel layout, cold / warm | Channel layout, cold / warm |
  |---|---|---|
  | One channel image | 3.6 s / 0.02 s | 0.02 s / 0.003 s |
  | 1,000 single-pixel spectra (hovering) | 0.3 s / 0.004 s | 16.8 s / 0.03 s |
  | Mean spectrum of a 50,000 pixel region (lasso) | 0.3 s / 0.04 s | 3.2 s / 0.12 s |
  | Pass over all pixels (statistics, PCA) | 3.9 s / 1.2 s | 14.2 s / 1.0 s |
  | 100,000 random pixels (UMAP subsample) | 6.2 s / 0.06 s | 17.3 s / 0.5 s |

  The channel layout is only better for channel images, and it is much worse for everything else when data is not in RAM. The pixel layout's one weak spot, a channel image from cold data (3.6 s), is softened by caching computed feature images (8 MB each at full size). No second copy is kept; this can be revisited if browsing channels turns out slow in practice.
- The segmentation is saved in the project folder (`segmentation.mia`). Caching other computed results (statistics, features, embeddings) there is left for later.
- **Space:** about 4 GB per full-size sample and technique (2 M pixels × 500 channels). Three samples with two techniques of that size need about 24 GB, which is more than fits comfortably in this machine's 32 GB of RAM next to other programs, so the cold timings above are the realistic ones for whole-project passes. A technique with fewer channels needs proportionally less. Projects should live on a local SSD, not a network drive such as Y:, because memory-mapping over the network is slow.

### 4.2 Channel alignment

Channels are matched separately for each technique: LA-ICP-MS channels across samples, then XRF channels across samples. A dialog builds each technique's project channel list when samples differ:

1. **Automatic matching**, in this order:
   - Exact name.
   - Normalised name: case, spaces, punctuation and isotope notation (`56Fe`, `Fe56`, `Fe-56`, `[56Fe]+`).
   - Number with tolerance: absolute (±0.01) or relative (ppm) for m/z values.
2. **Conflicts are flagged**, for example two channels matching the same project channel.
3. **A table to review and correct:** one row per project channel, one column per sample, a drop-down per cell, or "missing".
4. **Saved as a template** for later projects, as part of the settings system.

### 4.3 Spatial alignment of techniques

- Per sample, each extra technique is aligned onto the reference grid with the existing dialog (three point pairs, affine transform, nearest-neighbour or bilinear resampling).
- The transform is saved in the project file, so it can be reopened, checked and corrected without starting over. It is stored as a 3×3 matrix from technique pixels to reference pixels, with pixel centres at whole numbers. (The current dialog keeps it in screen-rectangle coordinates, where pixel corners are at whole numbers; Phase 1 converts.)
- Reference pixels outside the technique's image become missing (NaN). The current dialog fills them with 0 or repeats the edge pixel, which would look like measured data.
- Optional later: suggest an initial alignment automatically from a channel visible in both techniques, for the user to confirm.

### 4.3a Particle lists (data without an image)

A table without x/y columns (one row per particle, for example single-particle ICP-MS) becomes a
sample too, so it can be overlaid with other samples and projected like an image sample:

- The particles are laid out row by row as an about square block (particle *i* is element *i*); the
  elements after the last particle are missing (NaN). The block's positions have no spatial
  meaning, so the image view of a particle sample is only a way to select and colour particles.
- The sample stores its particle count (`"particles"` in the project file; absent for images).
- Gap filling runs before the list becomes a block, so the image-only "Local Median" stays
  unavailable for particle data.
- Another technique of a particle sample must be a particle list with the same number of rows, in
  the same particle order. It is mapped one to one; the spatial alignment dialog is not shown.
  An image technique cannot be added to a particle sample, nor a particle list to an image sample.

### 4.4 Views with several samples and techniques

- **Technique selector:** the spectrum viewer shows one technique's channels at a time (their x-axes differ, for example m/z versus keV), with a switch between techniques. Features, such as a channel image, can come from any technique and are labelled with it.
- **Image viewer:** selected samples side by side on one canvas (automatic grid, adjustable), each labelled with its name. Shared colour range by default, per-sample range as an option. Lasso selection works on any sample; zoom and pan move all samples together.
- **Linked highlighting:** hovering a pixel highlights it in the embedding and shows its spectrum, whichever sample it belongs to.
- **Plots:** a "Group by" option: *Segment* (as today), *Sample*, or *Sample × Segment*. Pixel counts are normalised to percent where samples differ in size.
- **Clustering** (K-means, HDBSCAN, Leiden) can run on all selected samples together, which gives segments that mean the same thing in every sample, and on several techniques combined.

### 4.5 Settings and methods

- A small settings store saves each dialog's values as JSON in the user's app-data folder and fills them in next time.
- **Presets:** each dialog gets "Save as…" and "Load…" for named presets.
- **Methods:** a method bundles channel alignment, features, embedding settings, clustering settings and display settings, and can be applied to a new project.
- Each saved result (embedding, segmentation) records the settings that produced it.

## 5. Phases

### Phase 0: Python only, can start now

1. **Test data generator:** 2–3 samples with known clusters, different image sizes, differing channel names (`56Fe` vs `Fe56`, m/z with small offsets), missing channels and a known intensity shift. Each sample gets a second technique with a coarser resolution and a known shift and rotation, to test alignment. Plus one full-size sample (2 M pixels × 500 channels) for speed tests.
2. **Channel matching prototype:** the matching rules from 4.2, with tests.
3. **Embedding pipeline prototype:** `fit` on one set of pixels, `transform` on another, storing everything needed (channel names, log transform, normalization statistics, PCA, UMAP, final scaling). Works in batches from a memory-mapped file. Checked by projecting the training data into itself.
4. **Projection analysis prototype:** label transfer and the out-of-distribution score (Phase 4).
5. **Storage benchmark:** time single-channel images, single-pixel spectra and full passes for both layouts on the SSD, with and without enough RAM.

Done when: the tests pass, and the benchmark decides the layout.

**Result:** done. 52 tests pass; the UMAP test is skipped until `umap-learn` is installed. Findings:

- The pipeline reproduces MIA's current PCA embedding (all normalisation options, two techniques with weights) while reading in batches, and projecting B into itself reproduces B exactly.
- The channel matching aligns the three test samples' differing notations (`56Fe`, `Fe56`, `[56Fe]+`, bare m/z values; `Fe Ka`, `Fe-Ka`, `FeKa`, `Fe K-beta`) with no conflicts. As Ka and Pb La (0.007 keV apart) stay separate because their names differ.
- Label transfer from B recovers A's and C's known segments (over 97 %, in practice 100 % on this data).
- The out-of-distribution score needed a residual term (see Phase 4); with it, all of A's "Foreign" pixels are flagged at 1 % false alarms.
- Sample C's 1.5× intensity shift makes it look unusual under B's statistics and normal under its own, which confirms that both normalisation options are needed.
- Storage: pixel layout, one `.npy` file per sample and technique (4.1).

### Phase 1: foundation

1. Move `Project` out of `main.cpp` into its own files, with no behaviour change. Replace the global `EmbeddingCreator::database_registry`.
2. Settings store and presets (4.5). Every later dialog uses it.
3. Data store (4.1): non-owning memory-mapped `Matrix`, 64-bit index audit, import into the store, `numpy.memmap` access from Python.
4. `Sample`, techniques and the combined project dataset (section 4).
5. Import flow: add a sample, then add its techniques; pick the reference grid; align each extra technique (4.3).
6. Channel alignment dialog, per technique (4.2).
7. Project file (`.miaproj`): samples, techniques, names, colours, alignment transforms, channel matching, segmentation and cache locations.

Done when: 3 test samples with two techniques each and differing channel names load into one project, are saved, and reopen with their alignments; a single-sample project behaves as before.

**Result:** written, not yet compiled or run (Visual Studio and Qt were not installed yet). New files:

- `project.hpp/.cpp`: samples, techniques, measurements, the canvas data stores, rebuilding them when samples, techniques or channels change, `.miaproj` save and open.
- `project_window.hpp/.cpp`: main window with the sample list (visibility, rename, colour, remove) and one tab per technique; File and Samples menus. Replaces the `Project` class in `main.cpp`.
- `sample_layout.hpp/.cpp`: where each sample sits on the canvas; per-pixel sample index.
- `data_store.hpp/.cpp`: memory-mapped float32 `.npy` matrices (Win32 file mapping); `Matrix` gained a non-owning mode that keeps the mapping alive. The header format was checked byte for byte against NumPy.
- `channel_alignment.hpp/.cpp`, `channel_alignment_dialog.hpp/.cpp`: C++ port of the Phase 0 channel matching, and the review dialog.
- `settings.hpp/.cpp`: settings store (last values, presets, methods) and `DialogSettings`, which remembers any dialog's values through its form layouts.

Changes to existing code: statistics, features, colour maps and histograms skip missing values (NaN), which also helps single datasets with missing values; 32-bit offset overflow fixed in baseline correction and derivative; `Segmentation::assign`; the alignment dialog reports its transform and can leave resampling to the caller; a shared segmentation no longer gains five extra segments for every dataset; the importer remembers its folder and reports the chosen file.

Not done in Phase 1: re-aligning a measurement after import (the transform is saved, the dialog can show it, but there is no menu entry yet); keeping features, colour maps and embeddings when samples are added (views are reset after any change that rebuilds the stores).

### Phase 2: views with several samples

1. Sample list panel: name, colour, visible, add, remove, rename; techniques listed under each sample.
2. Image viewer canvas with several samples and lasso selection across them (4.4).
3. Technique selector in the spectrum viewer; features from any technique (4.4).
4. Incremental segment statistics, per technique: per-segment sums and counts are updated only for changed pixels; minimum and maximum are recomputed in the background.
5. Long computations run in the background with progress, so the window stays responsive.
6. Clustering across selected samples and techniques.

Done when: drawing a segment in sample 2 updates spectrum, histogram and boxplot without a noticeable pause on full-size data.

**Result:** written, not yet compiled or run with Qt. The statistics core has its own test, compiled with MSVC and passing (`tests/grouped_statistics_test.cpp`).

- Image viewer: each sample outlined in its colour and labelled; hidden samples are blanked with a dashed outline; hovering and the lasso skip gaps and hidden samples; the info box shows the sample and the position within it; the crosshair stays inside the sample; "Reset View" fits the visible samples.
- `Segmentation::Editor` records which elements changed and emits `segment_numbers_edited` with them before `segment_numbers_changed`.
- `grouped_statistics.hpp`: running sums, counts and extremes per group and channel. Elements can move between groups; an extreme is only recomputed when the last element holding it leaves the group (each group counts how many elements hold its minimum and maximum).
- `segment_statistics.hpp/.cpp`: statistics per segment and sample, updated from the edits, so a lasso stroke costs time in proportion to the pixels it changes rather than the whole dataset. Large edits (over a quarter of the pixels), loading, removing segments and new intensities recompute everything, in up to 8 threads. `Dataset::segmentation_statistics` now returns the visible samples' statistics; `Dataset::segment_statistics` gives them per segment and sample for Phase 3.
- Visible samples only: spectrum, histogram and boxplot, clustering (K-means, HDBSCAN; hidden samples end up unassigned; Leiden asks to show all samples), "Propagate", and the embedding lasso.
- Clustering on the dataset leaves out pixels with missing values in the selected channels (gaps, channels a sample lacks) and says how many; before, NaN made scikit-learn fail.
- Spectrum viewer: channels without values are gaps in the line instead of jumps to ±10^308.

Not done in Phase 2:

- Item 3: the spectrum viewer has no technique switch; each technique keeps its own tab, and hovering links them. Features from another technique (for example an XRF channel image in the LA-ICP-MS tab) are not possible yet.
- Item 5: long computations still block the window. The incremental statistics remove the main pause while drawing; clustering, embeddings and full statistics recomputations still run in the foreground.
- Item 6, techniques combined: clustering runs on one technique at a time.
- The embedding viewer still draws points of hidden samples and of gaps; Phase 4 changes which pixels an embedding contains.

### Phase 3: overlays

1. "Group by" option in spectrum, histogram and boxplot viewers (4.4).
2. Spectrum viewer: one line per group; colour by segment and line style by sample, or the reverse; legend.
3. Histogram: shared bin edges, percent instead of counts, outlines instead of stacked bars.
4. Boxplot: grouped boxes.
5. CSV export of every plot's numbers, for final figures in Python.

Done when: the known intensity shift in the test samples is visible in all three plots, and the exported numbers match a NumPy calculation.

**Result:** written, not yet compiled or run with Qt. The NumPy check of the exports exists and is tested (`prototypes/mia_multisample/check_exports.py`, `tests/test_check_exports.py`).

- `element_grouping.hpp/.cpp`: `ElementGrouping` splits the pixels of the visible samples into groups: by segment (as before; unassigned pixels left out), by sample (all of its pixels), or by segment and sample. Empty groups are left out. One grouping is shared by all technique tabs of a project, and the choice is remembered. It also provides the "Group By" menu and the legend all three viewers use.
- With segment and sample, colour shows one and line style (solid, dashed, dotted, …) the other; "Colour by Sample, Line Style by Segment" swaps them.
- Spectrum viewer: one line per group, legend; export and segment similarity per group. `SegmentStatistics::combined` merges the per-segment-and-sample statistics, so no extra pass over the data.
- Histogram: counts per group with the bin edges shared by all groups; "Outlines Instead of Stacked Bars"; "Percent of Each Group" (each group's bins add up to 100 %, drawn as outlines). The grey bars of all pixels count visible samples only.
- Boxplot: one box per group; the first box covers all pixels of the visible samples (before, it covered the whole dataset).
- CSV exports write exactly what the plot shows, one row per group, with the group's colour; histograms say whether the numbers are counts or percent.
- Spectrum similarity (Euclidean, cosine) uses only the channels both spectra have; with all channels present the result is unchanged.

Not done in Phase 3: a separate colour or line style choice per plot (the grouping is shared); legends cannot be moved; the per-sample colour range in the image viewer (section 4.4) is still shared.

### Phase 4: projection

1. Embedding creator stores the full pipeline from Phase 0 in the `.mia` file under a new file version, including the techniques used and their weights. Older files still load but can't be used for projection.
2. New options: **Train on** (samples, segments) and **Project** (samples), plus the normalization choice: B's statistics or each sample's own. Projected samples need the same techniques and channels as the training sample; if any are missing, MIA lists them and stops.
3. Large data: PCA in batches, UMAP fitted on a random subsample (for example 100,000–300,000 pixels) and applied to the rest in batches. t-SNE is limited to small data and can't project.
4. Display: projected points drawn as their own layer over the training points. Colour by sample, segment or false-colouring; option to grey out the training sample; point size and visibility per layer. Hovering and lasso work on projected points too, so "all A pixels that land in B's tumour cluster" can be seen in A's image.
5. Measure where A sits:
   - **Label transfer:** each A pixel gets the segment of its nearest B pixels, reusing the code behind "Segmentation > Propagate". Gives a table of the fraction of A per B segment.
   - **Out-of-distribution score:** distance from each A pixel to its nearest B pixels, before embedding. UMAP places every new point somewhere even when it resembles nothing in B; this score marks those pixels. It becomes a feature, so it can be shown as an image or histogram. Computed on B's principal components plus the distance from B's component space (Phase 0 finding: without that residual term, pixels whose distinguishing elements barely vary in B were partly missed, 77 % found instead of 100 %).
6. A joint embedding (training on A and B together) comes for free from step 2.

Done when: projecting B into its own embedding reproduces B's coordinates (exactly for PCA, closely for UMAP), and test sample A lands on B's matching clusters with the expected fractions.

**Result:** written, not yet compiled or run with Qt. The computation is Python and is tested: `resources/python/mia_embedding.py` with `prototypes/tests/test_mia_embedding.py` (20 tests; UMAP and t-SNE are replaced by stand-ins because umap-learn is not installed here).

- `mia_embedding.py` replaces the Python code that was embedded in `embedding_creator.cpp`. It reads the selected channels and features in batches straight from the memory-mapped stores, leaves out pixels with a missing value, and keeps everything needed to place new pixels in a plain dict (log transform, normalization statistics, group weights, principal components, UMAP model, centre and scale, settings, provenance). Without samples it gives the same PCA result as the old code (tested against a NumPy copy of it).
- PCA is exact, from a covariance matrix accumulated in batches. UMAP is fitted on at most "Fit on at Most" pixels (default 200,000; 0 for no limit) and places the rest with `transform`. t-SNE trains only and can't project.
- Normalization scope "Training Pixels" uses the statistics of the training pixels for everyone; "Each Sample Separately" gives every sample its own statistics (from its training pixels, or from its projected pixels if it has none).
- If a projected sample lacks values for a channel the model uses, MIA names the sample and the channels and stops. If a technique, channel or feature of a stored model is not open, MIA lists what is missing.
- Embedding creator: "Train on" and "Project" sample lists, "Pixels" (all, or the training filter) and "Statistics", shown with several samples only. The embedding is kept in memory (no more re-reading the file it just wrote).
- New `.mia` format ("Embedding2", version 1): indices, coordinates, a layer per point (training or projected), the settings as JSON and optionally the model. Old `.mia` and `.csv` files still load; CSV export adds a `layer` column.
- Embedding viewer: training points first, projected points drawn on top. Colour by segment, false-colouring or sample (with a legend); "Projected Points" menu to hide either layer, grey out the training points and set the projected point size. Hidden samples' points are not drawn; hover and lasso work on the drawn points only.
- Embedding menu: Export, Settings (shows the recorded settings), Project Samples (places more samples into the current embedding, leaving out pixels already in it), Transfer Segments to Projected Pixels, Out-of-Distribution Score.
- Label transfer: the most common segment of the k nearest training pixels (in the principal components plus the residual term), not the Propagate code. Unassigned training pixels count as a label of their own. Applies to unassigned or all projected pixels of visible samples, or to none; reports the fractions per sample (CSV in the details) and adds the feature "Segment Transfer Agreement".
- Out-of-distribution score: mean distance to the k nearest training pixels divided by the typical such distance among training pixels (about 1 = like the training data). Added as a feature; the report gives each sample's share above the 99th percentile of the training pixels.
- Leiden segmentation (`segmentation_creator.cpp`) accepts the new model.
- Fixed on the way: false-colouring mode uploaded stale segment numbers, so a lasso could undo segment changes made elsewhere; t-SNE ignored its random state; Min-Max normalization divided by zero for constant channels.

Not done in Phase 4: a point size for training points separate from the existing one; t-SNE is not limited in size; the Python stand-ins don't prove that real UMAP's `transform` reproduces its fitted points closely enough (to check with umap-learn installed).

### Phase 5: methods

Bundle settings into methods (4.5), apply a method to a new project, and record provenance in saved results.

**Result:** written, not yet compiled or run with Qt.

- The embedding creator, segmentation creator and "Replace Missing Values" dialog open with the values used last and have a "Presets" button (save the current values under a name, fill in saved ones, delete). Segment and feature choices (such as "Filter") are not remembered, because they differ between projects; neither are channel selections, file paths or sample lists.
- **Methods** menu: "Save Current Settings as Method..." bundles the values used last of every dialog with the channel alignment options, alignment resampling, plot grouping and histogram display. "Apply Method" makes a method's values the values used last, so dialogs opened afterwards and projects opened or samples added afterwards use them. "Export Method" and "Import Method..." share a method as a `.miamethod.json` file. "Delete Method".
- **Provenance:** every accepted dialog that remembers values is also recorded in the open project's history (time, dialog, visible samples, all values), saved in `project.miaproj` under `"history"`; "Methods > Project History..." shows it. Embeddings additionally carry their full settings and model (Phase 4, "Embedding > Settings").

Not done in Phase 5: the other dialogs (sample arrangement, dataset alignment, import) don't remember values beyond what they already did; the history is not shown per segmentation, only for the whole project; applying a method does not change an open project's plot grouping until it is reopened.

## 6. Testing

- Python logic (channel matching, pipeline, projection) gets pytest tests in Phase 0.
- C++ changes are tested by hand in the app with the test samples, using a short checklist per phase. The repository has no automated C++ tests.
- Speed is checked on the full-size test sample at the end of Phases 1 and 2.
- Particle lists (4.3a), by hand: a new project from a table without x/y columns; a second
  particle sample; a second technique with the same row count (accepted, no alignment dialog) and
  with a different row count or an image (refused); "Local Median" unavailable in gap filling;
  save, reopen, and the sample tooltip shows the particle count.
- Building needs Visual Studio 2026 and Qt 6.9.1, or a GitHub Actions workflow.

## 7. Order and branches

| Phase | Depends on | Size | Needs VS |
|---|---|---|---|
| 0: Python prototypes, test data, benchmark | nothing | small–medium | no |
| 1: foundation | 0 | large | yes |
| 2: views with several samples | 1 | large | yes |
| 3: overlays | 2 | medium | yes |
| 4: projection | 0, 1 (best after 2) | medium | yes |
| 5: methods | 1 | small | yes |

- One branch and one pull request per phase, into the fork's `master`.
- New code goes in new files where possible, to keep merging upstream updates easy. The upstream project is still active.

## 8. Risks and remaining questions

- **Speed on full-size data** is the main risk. The Phase 0 benchmark answers it before the large C++ work starts.
- **Image viewer canvas** with several samples is the largest change to an existing view (29 references to its database).
- **Manual alignment effort:** with several samples and techniques, aligning by hand gets repetitive. Saving transforms helps; automatic suggestions (4.3) are optional later work.
- **Resampling onto the reference grid** changes the coarser technique's values (interpolation). The original files stay untouched, and the resampling method is recorded in the project file.
