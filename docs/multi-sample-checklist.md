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
