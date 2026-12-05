# Multi-sample: test checklist

Manual checks for each phase of [`multi-sample-plan.md`](multi-sample-plan.md), with the synthetic
samples from `prototypes/`:

```powershell
cd prototypes
py -m mia_multisample.testdata ..\datasets\multisample-test
```

This writes `Sample_A_LA-ICP-MS.csv`, `Sample_A_XRF.csv`, … and `ground_truth.json` (channel
identities, the known intensity factor of sample C, the true XRF transforms) to
`datasets/multisample-test`.

## Phase 1: foundation

Single dataset, as before:

- [ ] Start MIA. The import dialog opens as before. Pick `Sample_B_LA-ICP-MS.csv`, keep the
      sample name, technique "LA-ICP-MS". One tab "LA-ICP-MS" with the usual viewers appears; the
      sample list shows "Sample_B_LA-ICP-MS".
- [ ] Draw a segment, look at the spectrum, histogram and boxplot: same behaviour as before.
- [ ] Spectrum viewer > Dataset > Import (experimental), or Samples > Add Technique to Selected
      Sample: pick `Sample_B_XRF.csv`, technique "XRF". The alignment dialog opens (XRF has half
      the resolution). Place the three points, right-click > Confirm Alignment. A second tab "XRF"
      appears; hovering a pixel in one tab highlights it in the other. Pixels outside the XRF
      image are transparent, not black.

Several samples:

- [ ] Samples > Add Sample: MIA asks for a project folder first (choose an empty one), then for
      the file. Add `Sample_A_LA-ICP-MS.csv`. The channel review opens because A lacks B's 103Rh;
      every other channel is matched by normalised name (A writes `56Fe`, B `Fe56`). OK. The canvas
      now shows B and A side by side, the gap between them transparent. Segments drawn before are
      still in place.
- [ ] Add `Sample_C_LA-ICP-MS.csv`. The review opens: C lacks 75As, 78Se and writes some channels
      as bare m/z values. The bare values are matched by position; the missing channels are listed.
      OK.
- [ ] Add the XRF files of A and C to their samples (select the sample, Samples > Add Technique).
      For C the review lists "Br Ka" as missing.
- [ ] Untick a sample in the list: nothing breaks (what hiding does is checked under Phase 2).
- [ ] Rename a sample and change its colour (right-click).
- [ ] File > Save Project, close MIA, start it, cancel the import dialog, File > Open Project:
      the project reopens with all samples, both techniques, the segments and the names.
- [ ] In Python: `numpy.load("<project>/technique_0_<n>.npy", mmap_mode="r")` has shape
      (canvas pixels, channels) and NaN in the gaps.
- [ ] Remove a sample: the canvas shrinks, the other samples keep their segments.
- [ ] `%LOCALAPPDATA%\multiscale-image-analysis\settings.json` exists and remembers the import
      folder.

## Phase 2: views with several samples

With the project from Phase 1 (samples A, B, C):

- [ ] The image viewer shows each sample outlined in its colour with its name above it. Hovering a
      gap shows nothing; hovering a pixel shows the sample name and x/y within that sample, and the
      crosshair stays inside that sample. Right-click > Reset View fits all visible samples.
- [ ] Untick sample B: B turns into a dashed outline labelled "(hidden)". The spectrum, histogram
      and boxplot change to A and C only. Tick it again: they change back.
- [ ] With B hidden, draw a lasso across A, B and C: only A and C pixels join the segment. The
      lasso in the embedding viewer also leaves B's pixels alone.
- [ ] Draw and erase segments quickly in a large sample: the spectrum follows without a pause
      (the console shows `SegmentStatistics::compute` only once, not after every stroke).
- [ ] Spectrum viewer, statistics "Minimum" and "Maximum": still correct after erasing part of a
      segment (compare with the values exported via the spectrum viewer's export before and after).
- [ ] In the LA-ICP-MS tab, draw a segment only in sample C: channels C lacks (75As, 78Se) are
      gaps in the segment's line, not spikes.
- [ ] Segmentation > Create, K-means on the dataset, all channels, with B hidden: A and C get
      clusters, B stays unassigned. MIA reports how many pixels were left out because of missing
      channels (those of C, which lacks 75As and 78Se); deselect those two channels and run again:
      nothing is reported.
- [ ] Leiden with a hidden sample: MIA asks to show all samples first.
- [ ] Remove a segment, merge two segments, import a segmentation: spectrum and boxplot stay correct.

Statistics core, without Qt (from a Developer Command Prompt):

```powershell
cd tests
cl /nologo /std:c++20 /EHsc /O2 /I..\source grouped_statistics_test.cpp
.\grouped_statistics_test.exe
```

## Phase 3: overlays

With samples A, B, C and a few segments drawn in each. Sample C was generated with a known
intensity factor (see `ground_truth.json`).

- [ ] Right-click the spectrum viewer > Group By > Sample: one line per visible sample in its
      colour, and a legend. C's line is shifted by the known factor. The histogram and boxplot
      (same tab and the other technique's tab) switch to samples as well.
- [ ] Group By > Sample x Segment: lines coloured by segment, dashed or dotted by sample. Group By >
      "Colour by Sample, Line Style by Segment" swaps them. Hide a sample: its lines disappear.
- [ ] Histogram: "Outlines Instead of Stacked Bars" draws one outline per group; "Percent of Each
      Group" scales each group to 100 %, so A and C can be compared despite different sizes.
      Hovering shows every group's value in the bin.
- [ ] Boxplot: one box per group; hovering shows the group's name. The first box covers all visible
      pixels.
- [ ] Group By > Segment: the plots look as they did before Phase 3.
- [ ] A single-sample project: Group By is greyed out and the plots are by segment.
- [ ] Restart MIA: the grouping and the histogram display options are remembered.
- [ ] Exports match NumPy. With Group By > Sample and every sample visible, export spectra
      (Spectra > Export), and with a single-channel feature (for example 56Fe) the histogram and the
      boxplot, then:

```powershell
cd prototypes
py -m mia_multisample.check_exports <project folder> --technique LA-ICP-MS --spectra <spectra.csv>
py -m mia_multisample.check_exports <project folder> --technique LA-ICP-MS --channel 56Fe --histogram <histogram.csv> --boxplot <boxplot.csv>
```

      Every line says "ok". (Quartiles are not compared: MIA and NumPy define them slightly
      differently.)

## Phase 4: projection

With samples A, B, C (LA-ICP-MS and XRF). Draw B's segments Matrix, Inclusion and Vessel by
hand or lasso in B's image; A additionally has "Foreign" pixels that B lacks, and C has 1.5× the
LA-ICP-MS signal (see `ground_truth.json`). The computation itself is tested without Qt:

```powershell
cd prototypes
py -m unittest discover -s tests
```

- [ ] Embedding > Create: "Train on", "Project", "Pixels" and "Statistics" appear only with
      several samples. Train on B, project A and C, PCA, Z-score, Statistics "Training Pixels",
      export the model. B's points are drawn first, A's and C's on top.
- [ ] Coloring > Sample: points in the sample colours, legend top left. Hide C in the sample list:
      its points disappear (and come back).
- [ ] Projected Points menu: hide training, hide projected, grey out training, projected point
      size. Screenshot (clipboard and file) shows the same layers.
- [ ] Hover a projected point: the pixel is highlighted in A's image. Lasso around a cluster that
      contains A's points: A's pixels join the segment.
- [ ] A's Matrix, Inclusion and Vessel pixels land on B's matching clusters; A's Foreign pixels lie
      apart or on top of something unrelated.
- [ ] Embedding > Settings shows the settings and the training and projection records.
- [ ] Embedding > Transfer Segments (Unassigned Projected Pixels): the fractions per sample roughly
      match the true class shares of A and C; A's and C's unassigned pixels get B's segments; the
      feature "Segment Transfer Agreement" appears. "None (Fractions Only)" changes no segments.
- [ ] Embedding > Out-of-Distribution Score: the feature appears; in A's image the Foreign pixels
      stand out. With Statistics "Training Pixels" C is mostly above 1 (about 1.3), with "Each
      Sample Separately" about 1.
- [ ] Create again with only B, then Project Samples > A: the same picture as training and
      projecting in one go. Pixels already in the embedding are left out.
- [ ] Export the embedding as `.mia` with the model, import it again: Project Samples is still
      available. As `.csv`: the file has a `layer` column; after import Project Samples is greyed
      out.
- [ ] An embedding saved by the original MIA loads; Project Samples is greyed out with a tooltip.
- [ ] UMAP with "Fit on at Most" 5,000: Embedding > Settings shows `"fit_pixels": 5000` under
      "training"; Leiden segmentation on that embedding still works.
- [ ] t-SNE with samples to project: MIA refuses with a message.
- [ ] A projected sample without values for a selected channel (for example an XRF channel only
      B has): MIA names the sample and the channels and creates nothing.
- [ ] Two techniques at once with weights: the "Modality Contributions" dialog shows one row per
      technique and selection type; a total weight of 0 is refused.

## Phase 5: methods

- [ ] Segmentation > Create with K-means, 7 clusters: reopen the dialog, it shows K-means and 7.
      The "Filter" segment is not remembered.
- [ ] Embedding > Create with UMAP, 30 neighbours: reopen, the values are back. The channel
      selection and the file path are not.
- [ ] Presets in the embedding creator: "Save as..." "fast", change values, choose "fast": the
      values return. Delete "fast".
- [ ] Methods > Save Current Settings as Method... "Test". Change the segmentation settings, then
      Methods > Apply Method > Test: the segmentation dialog shows the method's values again.
- [ ] Methods > Export Method > Test writes `Test.miamethod.json`; Import Method... with that file
      under another name; importing any other JSON file is refused.
- [ ] Methods > Project History... lists the segmentation and embedding just made, with time,
      visible samples and values. Save, close and reopen the project: the history is still there.
- [ ] A project saved before Phase 5 opens; its history is empty.
