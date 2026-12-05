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
- [ ] Untick a sample in the list: nothing breaks (hiding takes effect in the views in Phase 2).
- [ ] Rename a sample and change its colour (right-click).
- [ ] File > Save Project, close MIA, start it, cancel the import dialog, File > Open Project:
      the project reopens with all samples, both techniques, the segments and the names.
- [ ] In Python: `numpy.load("<project>/technique_0_<n>.npy", mmap_mode="r")` has shape
      (canvas pixels, channels) and NaN in the gaps.
- [ ] Remove a sample: the canvas shrinks, the other samples keep their segments.
- [ ] `%LOCALAPPDATA%\multiscale-image-analysis\settings.json` exists and remembers the import
      folder.
