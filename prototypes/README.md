# Multi-sample prototypes (Phase 0)

Python prototypes for the multi-sample plan in [`docs/multi-sample-plan.md`](../docs/multi-sample-plan.md).
They define the behaviour the C++ code in later phases must match, and the test data to check it with.
The prototypes themselves are not used by MIA. The embedding pipeline MIA runs since Phase 4 is
[`resources/python/mia_embedding.py`](../resources/python/mia_embedding.py), tested by
`tests/test_mia_embedding.py` (with stand-ins for UMAP and t-SNE).

| Module | What it does | Plan section |
|---|---|---|
| `mia_multisample/channel_matching.py` | Matches channels across samples: exact name, normalised name (`56Fe` = `Fe56` = `[56Fe]+`, `Fe Ka` = `Fe-Ka` = `FeKa`), position with absolute or ppm tolerance. Conflicts, warnings, manual corrections, templates. | 4.2 |
| `mia_multisample/spatial.py` | Affine transform from point pairs; resampling a technique onto the sample's reference grid, NaN where not measured. | 4.3 |
| `mia_multisample/storage.py` | One memory-mapped `.npy` file per sample and technique, in pixel or channel layout; `CombinedTable` stacks all samples of one technique. | 4.1 |
| `mia_multisample/assemble.py` | Import flow: channel alignment, resampling and writing into the combined tables. | Phase 1 |
| `mia_multisample/pipeline.py` | Embedding pipeline with separate `fit` and `transform`, batched, storing everything needed to place new pixels. Reproduces MIA's current PCA results. | Phase 4 |
| `mia_multisample/projection.py` | Label transfer and out-of-distribution score. | Phase 4 |
| `../resources/python/mia_embedding.py` | The pipeline MIA uses: batched PCA, UMAP on a subsample, per-sample statistics, projection, label transfer, out-of-distribution score. Tested by `tests/test_mia_embedding.py`. | Phase 4 |
| `mia_multisample/check_exports.py` | Checks MIA's spectrum, histogram and boxplot CSV exports (grouped by sample) against NumPy, from a saved project's stores. | Phase 3 |
| `mia_multisample/testdata.py` | Synthetic samples A, B, C with LA-ICP-MS and XRF, known segments, differing channel names, a known intensity shift and known XRF transforms. | Phase 0 |
| `benchmarks/storage_benchmark.py` | Times pixel versus channel layout on a full-size sample. | 4.1 |

## Running

Needs Python 3.13 with NumPy and SciPy. UMAP tests also need `umap-learn` and are skipped without it.

```powershell
cd prototypes
py -m unittest discover -s tests
```

They are plain `unittest` tests, so pytest can run them as well.

Write the synthetic samples as CSV files that MIA's generic table importer reads:

```powershell
py -m mia_multisample.testdata ..\datasets\multisample-test
```

This writes `Sample_A_LA-ICP-MS.csv`, `Sample_A_XRF.csv` and so on, the true segments as `.npy`, and
`ground_truth.json` with the channel identities, intensity factors and XRF transforms. `datasets/` is
ignored by git.

Run the storage benchmark (writes and deletes 2 × 4 GB in `datasets/benchmark`; use a local SSD):

```powershell
py benchmarks\storage_benchmark.py
```

## Findings so far

- **The current MIA embedding is reproduced.** `EmbeddingPipeline` with PCA matches a direct copy
  of MIA's in-memory code for every normalisation option and for two techniques with weights,
  while reading data in batches.
- **Projecting B into itself reproduces B exactly** with PCA, in both normalisation scopes.
- **The out-of-distribution score needs a residual term.** Computed only on B's principal
  components, it found 77 % of the "Foreign" pixels that only sample A has; their distinguishing
  elements barely vary in B and so are mostly outside B's components. Adding the distance from
  B's component space as one more feature finds 100 %, with 1 % false alarms.
- **Normalisation scope matters for shifted samples.** Sample C (1.5× signal) looks unusual
  under B's statistics (median out-of-distribution score 1.27) and normal under its own (0.96).
- **Pixel layout wins.** On 2 M pixels × 500 channels, the channel layout is only faster for
  single-channel images, and up to 60 times slower for spectra, lasso regions and full passes when
  the data is not in RAM. Timings are in `benchmarks/storage_benchmark_results.json` and section
  4.1 of the plan. (The script's final "sequential read" figure varied between runs and isn't used.)
